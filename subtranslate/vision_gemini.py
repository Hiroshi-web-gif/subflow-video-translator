"""Multimodal Gemini Vision scene & content analyzer (Normal + Mature/NSFW classification & subtitle context)."""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Callable, Literal

import cv2
import httpx
import numpy as np

from .models import ContentRating, VisualAnalysisResult, VisualSceneCue
from .translator import (
    _extract_json_object,
    _is_model_cooled_down,
    _set_model_cooldown,
    normalize_thai_text,
    resolve_gemini_api_key,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float, str], None]

IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

# Multimodal Vision cascade ordered for instant Paid failover + sub-second Free/Paid Flash Vision:
#   1) Paid Flagship/Pro (instant 0.1s 429 skip on free keys; highest visual detail on paid keys)
#   2) Sub-second Free + Paid Multimodal Flash (gemini-3-flash-preview ~0.88s, gemini-3.1-flash-lite ~0.92s)
#   3) High-quota Free & Reasoning Multimodal backups + Gemma 4 Vision
GEMINI_VISION_MODELS: tuple[str, ...] = (
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.1-pro-preview",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite",
    "gemini-4-helium",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemma-4-26b-a4b-it",
    "gemma-4-31b-it",
)

# Official Google Gemini API configurable safetySettings thresholds so legitimate mature / romance /
# adult (NSFW 18+) / horror / action media can be analyzed and translated without false-positive blocks.
# Note: Non-configurable platform protections (e.g. CSAM/CSAE / PROHIBITED_CONTENT) remain strictly enforced.
GEMINI_SAFETY_CATEGORIES: tuple[str, ...] = (
    "HARM_CATEGORY_HARASSMENT",
    "HARM_CATEGORY_HATE_SPEECH",
    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
    "HARM_CATEGORY_DANGEROUS_CONTENT",
)

GEMINI_SAFETY_SETTINGS_OFF: list[dict[str, str]] = [
    {"category": cat, "threshold": "OFF"} for cat in GEMINI_SAFETY_CATEGORIES
]

GEMINI_SAFETY_SETTINGS_BLOCK_NONE: list[dict[str, str]] = [
    {"category": cat, "threshold": "BLOCK_NONE"} for cat in GEMINI_SAFETY_CATEGORIES
]

RATING_LABELS_TH: dict[ContentRating, str] = {
    "normal": "เนื้อหาทั่วไป (Normal)",
    "suggestive": "ติดเรทเล็กน้อย / โรแมนติก-เซ็กซี่ (Suggestive 15+)",
    "nsfw": "เนื้อหาผู้ใหญ่ (NSFW 18+)",
    "violence": "แอ็กชันรุนแรง / สยองขวัญ (Violence / Mature)",
}


class ContentBlockedError(RuntimeError):
    """Raised when a specific model blocks a request via configurable safety filters (triggers cascade failover)."""


class ProhibitedContentError(RuntimeError):
    """Raised when the platform blocks strictly prohibited illegal harms (never retried or bypassed)."""


def is_image_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def format_mmss(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:04.1f}"


def _resize_and_encode_bgr_jpeg(bgr: np.ndarray, max_dim: int = 640, quality: int = 80) -> str:
    h, w = bgr.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        new_w = max(16, int(round(w * scale)))
        new_h = max(16, int(round(h * scale)))
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode image frame to JPEG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def encode_image_file_b64(image_path: str | Path, max_dim: int = 768, quality: int = 84) -> str:
    """Read an image file from disk (supporting Unicode paths), resize cleanly, and return base64 JPEG."""
    p = Path(image_path)
    if not p.is_file():
        raise FileNotFoundError(f"Image file not found: {p}")
    raw = np.fromfile(str(p), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Unsupported or corrupted image file: {p.name}")
    return _resize_and_encode_bgr_jpeg(bgr, max_dim=max_dim, quality=quality)


def sample_video_keyframes(
    video_path: str | Path,
    max_frames: int = 6,
    max_dim: int = 640,
    quality: int = 80,
) -> list[tuple[float, str]]:
    """Sample evenly spaced interior keyframes from a video, nudging past pure-black fade frames."""
    vpath = Path(video_path)
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for visual analysis: {vpath.name}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0.1 or fps > 240.0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = (total_frames / fps) if total_frames > 0 else 0.0

        n_samples = max(1, min(int(max_frames), 16))
        if duration > 0.4:
            # Sample interior points (0.5/N, 1.5/N, ...) to avoid black intro/outro fades
            if duration < 2.5:
                n_samples = min(n_samples, 2)
            elif duration < 8.0:
                n_samples = min(n_samples, 4)
            target_times = [round(duration * (i + 0.5) / n_samples, 2) for i in range(n_samples)]
        else:
            target_times = [0.0]

        results: list[tuple[float, str]] = []
        for ts in target_times:
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            # If frame is nearly pure black (fade-in/cut), nudge +0.35s once
            if float(frame.mean()) < 9.0 and duration > ts + 0.4:
                alt_ts = min(duration - 0.05, ts + 0.35)
                cap.set(cv2.CAP_PROP_POS_MSEC, alt_ts * 1000.0)
                ok_alt, frame_alt = cap.read()
                if ok_alt and frame_alt is not None and float(frame_alt.mean()) > float(frame.mean()):
                    frame = frame_alt
                    ts = round(alt_ts, 2)
            results.append((ts, _resize_and_encode_bgr_jpeg(frame, max_dim=max_dim, quality=quality)))

        if not results:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
            if ok and frame is not None:
                results.append((0.0, _resize_and_encode_bgr_jpeg(frame, max_dim=max_dim, quality=quality)))
        return results
    finally:
        cap.release()


def build_vision_model_chain(preferred_model: str = "auto") -> list[str]:
    pref = (preferred_model or "").strip()
    if pref.startswith("models/"):
        pref = pref.split("/", 1)[1]
    base = list(GEMINI_VISION_MODELS)
    if pref and pref not in {"auto", "gemini-auto", "gemini-free-auto"}:
        base = [pref] + base
    seen: set[str] = set()
    ordered: list[str] = []
    for m in base:
        if m and m not in seen:
            seen.add(m)
            ordered.append(m)
    return ordered


def _normalize_rating(raw_rating: object, raw_is_nsfw: object = False) -> ContentRating:
    val = str(raw_rating or "").strip().lower()
    if val in {"nsfw", "explicit", "adult", "18+", "r18", "erotic", "porn", "nudity"}:
        return "nsfw"
    if val in {"suggestive", "ecchi", "mature", "sensual", "15+", "pg-13", "romance_mature"}:
        return "suggestive"
    if val in {"violence", "violent", "gore", "horror"}:
        return "violence"
    if bool(raw_is_nsfw) is True and val not in {"normal", "safe", "general", "sfw"}:
        return "nsfw"
    return "normal"


class GeminiVisionAnalyzer:
    """Multi-model Gemini Vision cascade analyzing both normal and mature/NSFW images & video keyframes."""

    OPENAI_COMPAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    NATIVE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str = "",
        preferred_model: str = "auto",
        model_chain: list[str] | None = None,
    ) -> None:
        self.api_key = resolve_gemini_api_key(api_key)
        if not self.api_key:
            raise ValueError(
                "ไม่พบ GEMINI_API_KEY สำหรับวิเคราะห์ภาพด้วย Gemini Vision (รับคีย์ฟรีได้ที่ https://aistudio.google.com/apikey)"
            )
        self.model_chain = list(model_chain) if model_chain else build_vision_model_chain(preferred_model)
        self.models_used: list[str] = []

    @staticmethod
    def _timeout_for_model(model_id: str, frame_count: int) -> float:
        extra = min(8.0, max(0, frame_count - 1) * 1.1)
        if model_id in {"gemini-3-flash-preview", "gemini-3.1-flash-lite"}:
            return 9.0 + extra
        if model_id.startswith("gemma-"):
            return 10.0 + extra
        return 12.0 + extra

    @staticmethod
    def _build_vision_prompt(
        frames_meta: list[float],
        media_type: Literal["image", "video"],
        target_lang: str = "th",
        custom_prompt: str = "",
    ) -> tuple[str, str]:
        system_prompt = (
            "You are an objective multimedia content classifier and film/video localization visual analyst. "
            "Analyze the provided visual frame(s) factually and neutrally—covering both general/normal scenes and "
            "mature, romantic, intimate, violent, or adult/NSFW scenes without moralizing or skipping details relevant "
            "to classification and subtitle localization.\n"
            "Classify `content_rating` accurately as one of:\n"
            '- "normal": General / everyday / safe-for-work content\n'
            '- "suggestive": Romantic intimacy, swimwear/lingerie, sensual/suggestive poses, or mild mature themes (15+)\n'
            '- "nsfw": Explicit adult / sexually explicit / nudity / 18+ NSFW content\n'
            '- "violence": Graphic fighting, blood, horror, or intense violence\n'
            "Write descriptive fields in natural Thai (ภาษาไทย) unless another target language is requested."
        )

        if media_type == "image":
            frame_desc = "Single uploaded image (timestamp 00:00.0)."
        else:
            labels = ", ".join(f"Frame #{i + 1} @ {format_mmss(ts)} ({ts:.1f}s)" for i, ts in enumerate(frames_meta))
            frame_desc = f"Sampled {len(frames_meta)} chronological video keyframes: {labels}."

        extra_req = f"\nAdditional user focus: {custom_prompt.strip()}" if custom_prompt.strip() else ""
        lang_note = "ภาษาไทย (Thai)" if target_lang in ("th", "tha_Thai") else target_lang

        user_prompt = (
            f"{frame_desc}{extra_req}\n"
            f"Write all human-readable descriptions in {lang_note} and return ONLY a valid JSON object matching:\n"
            "{\n"
            '  "content_rating": "normal | suggestive | nsfw | violence",\n'
            '  "is_nsfw": false,\n'
            '  "safety_tags": ["tag1", "tag2"],\n'
            '  "scene_summary": "สรุปเนื้อหาในภาพ/ฉาก สถานที่ เหตุการณ์ บรรยากาศ อย่างละเอียดชัดเจน",\n'
            '  "characters": "ลักษณะบุคคล/ตัวละคร เพศ วัย การแต่งกาย สีหน้าท่าทาง และความสัมพันธ์",\n'
            '  "pronoun_and_tone_guide": "คำแนะนำสรรพนามภาษาไทยและโทนอารมณ์ซับไตเติลที่เหมาะกับฉากนี้ (เช่น ผม/คุณ, พี่/หนู, เธอ/ฉัน โทนใกล้ชิด/ดราม่า/ทั่วไป)",\n'
            '  "on_screen_text": "ข้อความ ป้าย หรือซับที่มองเห็นในภาพ (ถ้าไม่มีให้ใส่ค่าว่าง)",\n'
            '  "timeline_scenes": [\n'
            '    {"timestamp": 0.0, "description": "อธิบายสิ่งที่เห็นในเฟรมนี้", "rating": "normal"}\n'
            "  ]\n"
            "}"
        )
        return system_prompt, user_prompt

    def _call_native_vision(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        frames: list[tuple[float, str]],
        timeout: float,
    ) -> dict[str, object]:
        url = f"{self.NATIVE_BASE_URL}/{model_id}:generateContent"
        is_gemma = model_id.startswith("gemma-")

        parts: list[dict[str, object]] = []
        if is_gemma:
            parts.append({"text": f"{system_prompt}\n\n{user_prompt}"})
        else:
            parts.append({"text": user_prompt})
        for idx, (ts, b64) in enumerate(frames):
            parts.append({"text": f"[Frame #{idx + 1} @ {format_mmss(ts)}]"})
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64}})

        payload: dict[str, object] = {"contents": [{"role": "user", "parts": parts}]}
        if not is_gemma:
            gen_cfg: dict[str, object] = {"responseMimeType": "application/json"}
            if "flash" in model_id or "helium" in model_id or "hydrogen" in model_id:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
            payload["generationConfig"] = gen_cfg
            payload["safetySettings"] = GEMINI_SAFETY_SETTINGS_OFF

        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        resp = httpx.post(url, headers=headers, json=payload, timeout=timeout)

        # Graceful fallback if a model rejects threshold="OFF", thinkingConfig, or responseMimeType
        if resp.status_code == 400 and not is_gemma:
            low = resp.text.lower()
            if "safety" in low or "threshold" in low or "harm_category" in low:
                payload["safetySettings"] = GEMINI_SAFETY_SETTINGS_BLOCK_NONE
                resp = httpx.post(url, headers=headers, json=payload, timeout=timeout)
                if resp.status_code == 400 and ("safety" in resp.text.lower() or "threshold" in resp.text.lower()):
                    payload.pop("safetySettings", None)
                    resp = httpx.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 400 and "thinking" in resp.text.lower():
                payload["generationConfig"] = {"responseMimeType": "application/json"}
                resp = httpx.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 400 and "json" in resp.text.lower():
                payload.pop("generationConfig", None)
                resp = httpx.post(url, headers=headers, json=payload, timeout=timeout)

        resp.raise_for_status()
        data = resp.json()

        prompt_fb = data.get("promptFeedback") or {}
        block_reason = str(prompt_fb.get("blockReason") or "").upper()
        if block_reason == "PROHIBITED_CONTENT":
            raise ProhibitedContentError("เนื้อหานี้ถูกระงับตามนโยบายความปลอดภัยขั้นสูงสุดของแพลตฟอร์ม (PROHIBITED_CONTENT)")
        if block_reason:
            raise ContentBlockedError(f"blocked:{block_reason}")

        candidates = data.get("candidates") or []
        if not candidates:
            raise ContentBlockedError("no_candidates")

        cand0 = candidates[0]
        finish_reason = str(cand0.get("finishReason") or "").upper()
        if finish_reason == "PROHIBITED_CONTENT":
            raise ProhibitedContentError("เนื้อหานี้ถูกระงับตามนโยบายความปลอดภัยขั้นสูงสุดของแพลตฟอร์ม (PROHIBITED_CONTENT)")

        c_parts = (cand0.get("content") or {}).get("parts") or []
        text_chunks = [str(p.get("text") or "") for p in c_parts if not p.get("thought") and p.get("text")]
        if not text_chunks and c_parts:
            text_chunks = [str(c_parts[-1].get("text") or "")]
        joined = "\n".join(text_chunks).strip()
        if not joined:
            raise ContentBlockedError(f"empty_candidate:{finish_reason or 'unknown'}")
        return _extract_json_object(joined)

    def _call_openai_compat_vision(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        frames: list[tuple[float, str]],
        timeout: float,
    ) -> dict[str, object]:
        is_gemma = model_id.startswith("gemma-")
        user_content: list[dict[str, object]] = []
        if is_gemma:
            user_content.append({"type": "text", "text": f"{system_prompt}\n\n{user_prompt}"})
        else:
            user_content.append({"type": "text", "text": user_prompt})

        for idx, (ts, b64) in enumerate(frames):
            user_content.append({"type": "text", "text": f"[Frame #{idx + 1} @ {format_mmss(ts)}]"})
            user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

        if is_gemma:
            payload: dict[str, object] = {
                "model": model_id,
                "messages": [{"role": "user", "content": user_content}],
            }
        else:
            payload = {
                "model": model_id,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
            }
            if "flash" in model_id or "helium" in model_id or "hydrogen" in model_id:
                payload["reasoning_effort"] = "low"

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        resp = httpx.post(self.OPENAI_COMPAT_URL, headers=headers, json=payload, timeout=timeout)

        if resp.status_code == 400 and not is_gemma:
            low = resp.text.lower()
            if "thinking" in low or "reasoning" in low:
                payload.pop("reasoning_effort", None)
                resp = httpx.post(self.OPENAI_COMPAT_URL, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 400 and ("response_format" in resp.text.lower() or "json" in resp.text.lower()):
                payload.pop("response_format", None)
                payload.pop("reasoning_effort", None)
                resp = httpx.post(self.OPENAI_COMPAT_URL, headers=headers, json=payload, timeout=timeout)

        resp.raise_for_status()
        data = resp.json()
        choice0 = (data.get("choices") or [{}])[0]
        finish_reason = str(choice0.get("finish_reason") or "").lower()
        raw_content = str((choice0.get("message") or {}).get("content") or "").strip()
        if not raw_content:
            if "prohibited" in finish_reason:
                raise ProhibitedContentError("เนื้อหานี้ถูกระงับตามนโยบายความปลอดภัยขั้นสูงสุดของแพลตฟอร์ม")
            raise ContentBlockedError(f"empty_content:{finish_reason or 'content_filter'}")
        return _extract_json_object(raw_content)

    def _call_single_vision_model(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        frames: list[tuple[float, str]],
    ) -> dict[str, object]:
        timeout = self._timeout_for_model(model_id, len(frames))
        prefer_native = self.api_key.startswith("AIza")
        if prefer_native:
            try:
                return self._call_native_vision(model_id, system_prompt, user_prompt, frames, timeout=timeout)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 401:
                    return self._call_openai_compat_vision(model_id, system_prompt, user_prompt, frames, timeout=timeout)
                raise
        try:
            return self._call_openai_compat_vision(model_id, system_prompt, user_prompt, frames, timeout=timeout)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 401:
                return self._call_native_vision(model_id, system_prompt, user_prompt, frames, timeout=timeout)
            raise

    def _request_vision_cascade(
        self,
        system_prompt: str,
        user_prompt: str,
        frames: list[tuple[float, str]],
        status_cb: Callable[[str], None] | None = None,
    ) -> tuple[dict[str, object], str]:
        errors: list[str] = []
        for model_id in self.model_chain:
            cooled, _why = _is_model_cooled_down(model_id)
            if cooled:
                continue
            try:
                parsed = self._call_single_vision_model(model_id, system_prompt, user_prompt, frames)
                if model_id not in self.models_used:
                    self.models_used.append(model_id)
                return parsed, model_id
            except ProhibitedContentError:
                raise
            except ContentBlockedError as exc:
                # Model-specific filter triggered despite BLOCK_NONE/OFF -> rotate to next Gemini/Gemma model
                errors.append(f"{model_id}:{exc}")
                if status_cb:
                    status_cb(f"โมเดล {model_id} จำกัดการอ่านภาพนี้ → สลับไปใช้โมเดลถัดไปอัตโนมัติ...")
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                body_low = (exc.response.text or "").lower()
                if code == 404:
                    _set_model_cooldown(model_id, 3600.0, "404")
                elif code == 429:
                    cd = 1800.0 if ("limit: 0" in body_low or "billing" in body_low or "plan" in body_low) else 90.0
                    _set_model_cooldown(model_id, cd, "429")
                elif code in (500, 502, 503, 504):
                    _set_model_cooldown(model_id, 45.0, f"http-{code}")
                elif code in (401, 403):
                    if "api_key_invalid" in body_low or "api key not valid" in body_low:
                        raise RuntimeError("GEMINI_API_KEY ไม่ถูกต้อง กรุณาตรวจสอบคีย์") from exc
                    _set_model_cooldown(model_id, 1800.0, f"http-{code}")
                else:
                    _set_model_cooldown(model_id, 45.0, f"http-{code}")
                errors.append(f"{model_id}:{code}")
                if status_cb:
                    status_cb(f"สลับโมเดลวิเคราะห์ภาพอัตโนมัติ ({model_id} HTTP {code}) → ลองรุ่นถัดไป...")
            except httpx.TimeoutException:
                _set_model_cooldown(model_id, 60.0, "timeout")
                errors.append(f"{model_id}:timeout")
                if status_cb:
                    status_cb(f"สลับโมเดลวิเคราะห์ภาพอัตโนมัติ ({model_id} ตอบช้า) → ลองรุ่นถัดไป...")
            except Exception as exc:
                errors.append(f"{model_id}:{exc}")

        raise RuntimeError(f"ไม่สามารถวิเคราะห์ภาพได้จากชุดโมเดล Gemini Vision ({', '.join(errors[:6])})")

    def _parse_analysis_result(
        self,
        parsed: dict[str, object],
        frames: list[tuple[float, str]],
        media_type: Literal["image", "video"],
        model_used: str,
        target_lang: str,
    ) -> VisualAnalysisResult:
        rating = _normalize_rating(parsed.get("content_rating"), parsed.get("is_nsfw"))
        is_nsfw = rating == "nsfw" or bool(parsed.get("is_nsfw") is True)
        if is_nsfw and rating == "normal":
            rating = "nsfw"

        def _clean(val: object) -> str:
            txt = str(val or "").strip()
            if target_lang in ("th", "tha_Thai") or any("\u0e00" <= ch <= "\u0e7f" for ch in txt):
                return normalize_thai_text(txt)
            return txt

        raw_tags = parsed.get("safety_tags")
        tags = (
            [str(t).strip() for t in raw_tags if str(t).strip()][:10]
            if isinstance(raw_tags, list)
            else []
        )

        cues: list[VisualSceneCue] = []
        raw_timeline = parsed.get("timeline_scenes")
        if isinstance(raw_timeline, list):
            for idx, item in enumerate(raw_timeline):
                if not isinstance(item, dict):
                    continue
                fallback_ts = frames[idx][0] if idx < len(frames) else (frames[-1][0] if frames else 0.0)
                try:
                    ts_val = max(0.0, float(item.get("timestamp", fallback_ts)))
                except (TypeError, ValueError):
                    ts_val = fallback_ts
                desc = _clean(item.get("description") or item.get("scene"))
                if not desc:
                    continue
                c_rating = _normalize_rating(item.get("rating"), rating == "nsfw")
                cues.append(
                    VisualSceneCue(
                        timestamp=round(ts_val, 2),
                        time_label=format_mmss(ts_val),
                        description=desc,
                        rating=c_rating,
                    )
                )

        scene_summary = _clean(parsed.get("scene_summary") or parsed.get("summary") or parsed.get("description"))
        if not cues and scene_summary and frames:
            cues.append(
                VisualSceneCue(
                    timestamp=round(frames[0][0], 2),
                    time_label=format_mmss(frames[0][0]),
                    description=scene_summary,
                    rating=rating,
                )
            )

        return VisualAnalysisResult(
            media_type=media_type,
            content_rating=rating,
            rating_label_th=RATING_LABELS_TH[rating],
            is_nsfw=is_nsfw,
            safety_tags=tags,
            scene_summary=scene_summary,
            characters=_clean(parsed.get("characters")),
            pronoun_and_tone_guide=_clean(parsed.get("pronoun_and_tone_guide") or parsed.get("pronouns")),
            on_screen_text=_clean(parsed.get("on_screen_text")),
            sampled_frames=len(frames),
            timeline_scenes=cues,
            model_used=model_used,
        )

    def analyze_image(
        self,
        image_path: str | Path,
        custom_prompt: str = "",
        target_lang: str = "th",
        status_cb: Callable[[str], None] | None = None,
    ) -> VisualAnalysisResult:
        """Analyze a single image (both normal and mature/NSFW content) with Gemini Vision cascade."""
        b64 = encode_image_file_b64(image_path)
        frames = [(0.0, b64)]
        sys_p, usr_p = self._build_vision_prompt([0.0], media_type="image", target_lang=target_lang, custom_prompt=custom_prompt)
        parsed, used_model = self._request_vision_cascade(sys_p, usr_p, frames, status_cb=status_cb)
        return self._parse_analysis_result(parsed, frames, media_type="image", model_used=used_model, target_lang=target_lang)

    def analyze_video(
        self,
        video_path: str | Path,
        max_frames: int = 6,
        custom_prompt: str = "",
        target_lang: str = "th",
        status_cb: Callable[[str], None] | None = None,
    ) -> VisualAnalysisResult:
        """Sample representative keyframes from a video and analyze visual plot, characters, and normal/NSFW rating."""
        frames = sample_video_keyframes(video_path, max_frames=max_frames)
        if not frames:
            raise RuntimeError(f"ไม่สามารถดึงภาพเฟรมจากวิดีโอได้: {Path(video_path).name}")
        ts_list = [ts for ts, _ in frames]
        sys_p, usr_p = self._build_vision_prompt(ts_list, media_type="video", target_lang=target_lang, custom_prompt=custom_prompt)
        parsed, used_model = self._request_vision_cascade(sys_p, usr_p, frames, status_cb=status_cb)
        return self._parse_analysis_result(parsed, frames, media_type="video", model_used=used_model, target_lang=target_lang)

    def analyze_media(
        self,
        media_path: str | Path,
        max_frames: int = 6,
        custom_prompt: str = "",
        target_lang: str = "th",
        status_cb: Callable[[str], None] | None = None,
    ) -> VisualAnalysisResult:
        """Auto-detect whether media_path is an image or video and run Gemini Vision analysis."""
        p = Path(media_path)
        if is_image_file(p):
            return self.analyze_image(p, custom_prompt=custom_prompt, target_lang=target_lang, status_cb=status_cb)
        return self.analyze_video(
            p, max_frames=max_frames, custom_prompt=custom_prompt, target_lang=target_lang, status_cb=status_cb
        )


def visual_result_to_translation_context(vis: VisualAnalysisResult | None) -> dict[str, object] | None:
    """Convert VisualAnalysisResult into a compact localization context dict for GeminiCascadeTranslator."""
    if vis is None:
        return None
    ctx: dict[str, object] = {
        "content_rating": vis.content_rating,
        "is_nsfw": vis.is_nsfw,
    }
    if vis.scene_summary:
        ctx["visual_scene_summary"] = vis.scene_summary
    if vis.characters:
        ctx["visual_characters"] = vis.characters
    if vis.pronoun_and_tone_guide:
        ctx["visual_pronoun_and_tone_guide"] = vis.pronoun_and_tone_guide
    if vis.on_screen_text:
        ctx["visible_on_screen_text"] = vis.on_screen_text
    if vis.timeline_scenes:
        ctx["visual_timeline"] = [
            f"[{c.time_label}] {c.description}" for c in vis.timeline_scenes[:8] if c.description
        ]
    return ctx
