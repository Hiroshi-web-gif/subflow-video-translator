"""Multimodal Gemini Audio transcription & quiet/hoarse speech gap rescue."""

from __future__ import annotations

import base64
import json
import logging
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

import httpx

from .languages import detect_text_language, normalize_lang_code
from .models import SubtitleSegment
from .segmenter import ensure_non_overlapping
from .translator import (
    _extract_json_object,
    _is_model_cooled_down,
    _set_model_cooldown,
    resolve_gemini_api_key,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float, str], None]

# Audio-capable multimodal Gemini models ordered for fast response + high accuracy (Paid -> Fast High-IQ Free)
GEMINI_AUDIO_MODELS: tuple[str, ...] = (
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.1-pro-preview",
    "gemini-4-hydrogen",
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-4-helium",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-flash-latest",
)

# Dedicated high-sensitivity speech-to-text models (excellent for hoarse/whispered gap slices)
GEMINI_TRANSCRIBE_MODELS: tuple[str, ...] = (
    "gemini-3.5-transcribe",
    "gemini-transcribe-1",
)

_NON_SPEECH_RE = re.compile(
    r"^[\s\[\(\{<]*(?:no[_\s-]*speech|silence|silent|music|bgm|applause|laughter|noise|"
    r"sound\s*effect|inaudible|none|null|n/?a|\.\.\.|…+)[\s\]\)\}>.!?,]*$",
    re.IGNORECASE,
)


def _clean_transcribed_line(text: str) -> str:
    txt = re.sub(r"\s+", " ", (text or "").strip())
    if not txt or _NON_SPEECH_RE.match(txt):
        return ""
    # Strip bracketed stage directions like [music] or (sighs) if they wrap the whole line
    stripped = re.sub(r"^\s*[\[\(][^\]\)]{1,40}[\]\)]\s*$", "", txt).strip()
    if not stripped or _NON_SPEECH_RE.match(stripped):
        return ""
    return stripped


def encode_audio_slice_mp3(
    wav_path: Path,
    start_s: float = 0.0,
    end_s: float | None = None,
    bitrate: str = "32k",
) -> bytes:
    """Encode a WAV file (or time slice) into compact 16kHz mono MP3 bytes for fast multimodal upload."""
    with tempfile.TemporaryDirectory(prefix="subtrans_mp3_") as tmpdir:
        out_mp3 = Path(tmpdir) / "slice.mp3"
        cmd = ["ffmpeg", "-y"]
        if start_s > 0.0:
            cmd += ["-ss", f"{start_s:.3f}"]
        if end_s is not None and end_s > start_s:
            cmd += ["-t", f"{end_s - start_s:.3f}"]
        cmd += [
            "-i",
            str(wav_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            bitrate,
            str(out_mp3),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0 or not out_mp3.exists():
            raise RuntimeError(f"MP3 slice encoding failed: {proc.stderr[-300:]}")
        return out_mp3.read_bytes()


class GeminiAudioTranscriber:
    """Listens directly to enhanced audio via Gemini Multimodal / Transcribe cascade to catch soft & hoarse speech."""

    OPENAI_COMPAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    NATIVE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str = "",
        model_chain: list[str] | None = None,
    ) -> None:
        self.api_key = resolve_gemini_api_key(api_key)
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for Gemini Audio transcription.")
        self.model_chain = list(model_chain or GEMINI_AUDIO_MODELS)
        self.models_used: list[str] = []

    def _timeout_for_model(self, model_id: str, json_mode: bool) -> float:
        if not json_mode:
            return 14.0
        if "flash-lite" in model_id or "3-flash-preview" in model_id:
            return 22.0
        return 16.0

    def _call_native_audio(
        self,
        model_id: str,
        prompt: str,
        audio_b64: str,
        json_mode: bool = True,
        timeout: float = 20.0,
    ) -> str:
        url = f"{self.NATIVE_BASE_URL}/{model_id}:generateContent"
        payload: dict[str, object] = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inlineData": {"mimeType": "audio/mp3", "data": audio_b64}},
                    ],
                }
            ]
        }
        is_gemma = model_id.startswith("gemma-")
        if not is_gemma:
            payload["safetySettings"] = [
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "OFF"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "OFF"},
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "OFF"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "OFF"},
            ]
        if json_mode and not is_gemma:
            gen_cfg: dict[str, object] = {"responseMimeType": "application/json"}
            if "flash" in model_id or "helium" in model_id or "hydrogen" in model_id:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}
            payload["generationConfig"] = gen_cfg

        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        resp = httpx.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code == 400 and not is_gemma:
            low = resp.text.lower()
            if "safety" in low or "threshold" in low or "harm_category" in low:
                payload["safetySettings"] = [
                    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
                ]
                resp = httpx.post(url, headers=headers, json=payload, timeout=timeout)
                if resp.status_code == 400 and ("safety" in resp.text.lower() or "threshold" in resp.text.lower()):
                    payload.pop("safetySettings", None)
                    resp = httpx.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 400 and json_mode and "thinking" in resp.text.lower():
                payload["generationConfig"] = {"responseMimeType": "application/json"}
                resp = httpx.post(url, headers=headers, json=payload, timeout=timeout)
            elif resp.status_code == 400 and json_mode and "json" in resp.text.lower():
                payload.pop("generationConfig", None)
                resp = httpx.post(url, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = (candidates[0].get("content") or {}).get("parts") or []
        chunks = [str(p.get("text") or "") for p in parts if not p.get("thought") and p.get("text")]
        if not chunks and parts:
            chunks = [str(parts[-1].get("text") or "")]
        return "\n".join(chunks).strip()

    def _call_openai_compat_audio(
        self,
        model_id: str,
        prompt: str,
        audio_b64: str,
        json_mode: bool = True,
        timeout: float = 20.0,
    ) -> str:
        payload: dict[str, object] = {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "mp3"}},
                    ],
                }
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
            if "flash" in model_id or "helium" in model_id or "hydrogen" in model_id:
                payload["reasoning_effort"] = "low"

        resp = httpx.post(
            self.OPENAI_COMPAT_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
        if resp.status_code == 400 and json_mode:
            low = resp.text.lower()
            if "thinking" in low or "reasoning" in low:
                payload.pop("reasoning_effort", None)
                resp = httpx.post(
                    self.OPENAI_COMPAT_URL,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=timeout,
                )
            if resp.status_code == 400 and "json" in resp.text.lower():
                payload.pop("response_format", None)
                payload.pop("reasoning_effort", None)
                resp = httpx.post(
                    self.OPENAI_COMPAT_URL,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=timeout,
                )
        resp.raise_for_status()
        data = resp.json()
        raw_content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content")
        return str(raw_content or "").strip()

    def _call_single_audio_model(
        self,
        model_id: str,
        prompt: str,
        audio_b64: str,
        json_mode: bool = True,
    ) -> str:
        timeout = self._timeout_for_model(model_id, json_mode=json_mode)
        prefer_native = self.api_key.startswith("AIza")
        if prefer_native:
            try:
                return self._call_native_audio(model_id, prompt, audio_b64, json_mode=json_mode, timeout=timeout)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 401:
                    return self._call_openai_compat_audio(
                        model_id, prompt, audio_b64, json_mode=json_mode, timeout=timeout
                    )
                raise
        try:
            return self._call_openai_compat_audio(model_id, prompt, audio_b64, json_mode=json_mode, timeout=timeout)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 401:
                return self._call_native_audio(model_id, prompt, audio_b64, json_mode=json_mode, timeout=timeout)
            raise

    def _request_audio_cascade(
        self,
        prompt: str,
        audio_b64: str,
        models: list[str] | None = None,
        json_mode: bool = True,
        status_cb: Callable[[str], None] | None = None,
    ) -> tuple[str, str]:
        chain = models or self.model_chain
        errors: list[str] = []

        for model_id in chain:
            cooled, _why = _is_model_cooled_down(model_id)
            if cooled:
                continue
            try:
                raw = self._call_single_audio_model(model_id, prompt, audio_b64, json_mode=json_mode)
                if model_id not in self.models_used:
                    self.models_used.append(model_id)
                return raw, model_id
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
                        raise RuntimeError("GEMINI_API_KEY ไม่ถูกต้อง") from exc
                    _set_model_cooldown(model_id, 1800.0, f"http-{code}")
                else:
                    _set_model_cooldown(model_id, 60.0, f"http-{code}")
                errors.append(f"{model_id}:{code}")
                if status_cb:
                    status_cb(f"สลับโมเดลฟังเสียงอัตโนมัติ ({model_id} HTTP {code}) → ลองรุ่นถัดไป...")
            except httpx.TimeoutException:
                _set_model_cooldown(model_id, 60.0, "timeout")
                errors.append(f"{model_id}:timeout")
                if status_cb:
                    status_cb(f"สลับโมเดลฟังเสียงอัตโนมัติ ({model_id} ช้าเกินกำหนด) → ลองรุ่นถัดไป...")
            except Exception as exc:
                errors.append(f"{model_id}:{exc}")

        raise RuntimeError(f"Gemini audio models unavailable ({', '.join(errors[:5])})")

    def transcribe_slice_timestamped(
        self,
        wav_path: Path,
        start_s: float,
        end_s: float,
        source_lang: str = "auto",
        status_cb: Callable[[str], None] | None = None,
    ) -> tuple[list[SubtitleSegment], str]:
        """Transcribe an audio slice using multimodal Gemini Audio and return offset-adjusted segments."""
        mp3_bytes = encode_audio_slice_mp3(wav_path, start_s=start_s, end_s=end_s)
        audio_b64 = base64.b64encode(mp3_bytes).decode("ascii")
        slice_dur = max(0.2, end_s - start_s)

        lang_hint = (
            f"The primary spoken language is '{source_lang}'."
            if normalize_lang_code(source_lang) != "auto"
            else "Auto-detect the spoken language(s) accurately."
        )
        prompt = (
            f"Listen extremely carefully to EVERY human spoken word in this {slice_dur:.1f}-second audio clip, "
            "including very quiet, whispered, muffled, emotional, hoarse, or raspy voices even over background music. "
            f"{lang_hint} "
            "Transcribe verbatim in the ORIGINAL spoken language (do NOT translate). "
            "Break into natural subtitle cues with accurate start/end timestamps in seconds relative to 0.0 (clip start). "
            "If there is NO human speech at all (only music/noise/silence), return {\"language\": \"\", \"segments\": []}. "
            'Return ONLY valid JSON: {"language": "iso_code", "segments": [{"start": 0.4, "end": 2.8, "text": "..."}]}'
        )
        raw, _used = self._request_audio_cascade(prompt, audio_b64, json_mode=True, status_cb=status_cb)
        parsed = _extract_json_object(raw)

        det_lang = normalize_lang_code(str(parsed.get("language") or source_lang))
        if det_lang == "auto":
            det_lang = ""

        segs: list[SubtitleSegment] = []
        raw_segs = parsed.get("segments")
        if isinstance(raw_segs, list):
            for item in raw_segs:
                if not isinstance(item, dict):
                    continue
                txt = _clean_transcribed_line(str(item.get("text") or ""))
                if not txt:
                    continue
                try:
                    rel_s = max(0.0, min(slice_dur - 0.05, float(item.get("start", 0.0))))
                    rel_e = max(rel_s + 0.2, min(slice_dur, float(item.get("end", rel_s + 1.5))))
                except (TypeError, ValueError):
                    rel_s, rel_e = 0.0, slice_dur
                seg_lang = det_lang or detect_text_language(txt, hint=source_lang)
                segs.append(
                    SubtitleSegment(
                        id=len(segs) + 1,
                        start=round(start_s + rel_s, 3),
                        end=round(start_s + rel_e, 3),
                        text=txt,
                        source="speech",
                        confidence=0.92,
                        detected_lang=seg_lang,
                    )
                )
        return segs, det_lang

    def rescue_short_gap_transcribe(
        self,
        wav_path: Path,
        start_s: float,
        end_s: float,
        source_lang: str = "auto",
    ) -> SubtitleSegment | None:
        """Use specialized gemini-3.5-transcribe / gemini-transcribe-1 on a short missed vocal gap."""
        mp3_bytes = encode_audio_slice_mp3(wav_path, start_s=start_s, end_s=end_s)
        audio_b64 = base64.b64encode(mp3_bytes).decode("ascii")
        prompt = (
            "Listen carefully to this short audio clip. Transcribe EVERY spoken word verbatim in its original language, "
            "including very quiet, whispered, or hoarse/raspy speech. "
            "If there is NO human speech at all (only silence, music, or background noise), reply ONLY with: [NO_SPEECH]"
        )
        raw, _used = self._request_audio_cascade(
            prompt,
            audio_b64,
            models=list(GEMINI_TRANSCRIBE_MODELS),
            json_mode=False,
        )
        txt = _clean_transcribed_line(raw)
        if not txt:
            return None
        seg_lang = (
            normalize_lang_code(source_lang)
            if normalize_lang_code(source_lang) != "auto"
            else detect_text_language(txt, hint="auto")
        )
        return SubtitleSegment(
            id=1,
            start=round(start_s, 3),
            end=round(end_s, 3),
            text=txt,
            source="speech",
            confidence=0.90,
            detected_lang=seg_lang,
        )

    def transcribe_full_audio(
        self,
        wav_path: Path,
        duration: float,
        source_lang: str = "auto",
        chunk_seconds: float = 150.0,
        progress_cb: ProgressCallback | None = None,
    ) -> tuple[list[SubtitleSegment], str]:
        """Transcribe full enhanced audio via Gemini Multimodal Audio Cascade in <=2.5 min chunks."""
        total_dur = max(0.5, float(duration))
        all_segs: list[SubtitleSegment] = []
        lang_counts: dict[str, int] = {}

        starts: list[float] = []
        t = 0.0
        while t < total_dur:
            starts.append(t)
            t += chunk_seconds

        for idx, s_t in enumerate(starts):
            e_t = min(total_dur, s_t + chunk_seconds)
            if e_t - s_t < 0.25:
                continue
            if progress_cb:
                frac = 0.15 + 0.78 * (idx / max(1, len(starts)))
                progress_cb(
                    "speech",
                    frac,
                    f"กำลังให้ Gemini Audio ฟังเสียงจริงช่วง {s_t:.0f}s–{e_t:.0f}s (จับเสียงเบา/เสียงแหบคมชัด)...",
                )
            chunk_segs, chunk_lang = self.transcribe_slice_timestamped(
                wav_path,
                start_s=s_t,
                end_s=e_t,
                source_lang=source_lang,
                status_cb=(lambda m, f=0.15 + 0.78 * (idx / max(1, len(starts))): progress_cb("speech", f, m))
                if progress_cb
                else None,
            )
            all_segs.extend(chunk_segs)
            if chunk_lang:
                lang_counts[chunk_lang] = lang_counts.get(chunk_lang, 0) + max(1, len(chunk_segs))

        final_segs = ensure_non_overlapping(all_segs, min_duration=0.45, gap=0.03)
        dominant_lang = (
            max(lang_counts.items(), key=lambda kv: kv[1])[0]
            if lang_counts
            else (final_segs[0].detected_lang if final_segs else "en")
        )
        if progress_cb:
            used_str = ", ".join(self.models_used) if self.models_used else "gemini-audio"
            progress_cb(
                "speech",
                1.0,
                f"Gemini Audio ถอดเสียงเสร็จสิ้น ({len(final_segs)} ช่วงเวลา · โมเดล: {used_str})",
            )
        return final_segs, dominant_lang

    def rescue_gaps(
        self,
        wav_path: Path,
        gaps: list[tuple[float, float]],
        source_lang: str = "auto",
        progress_cb: ProgressCallback | None = None,
    ) -> list[SubtitleSegment]:
        """Rescue quiet/hoarse spoken lines inside unsubtitled gaps missed by Whisper."""
        rescued: list[SubtitleSegment] = []
        if not gaps:
            return rescued

        # Cap per-video rescue calls to keep latency snappy (prioritize longest energetic gaps)
        target_gaps = gaps[:12]
        for idx, (g_s, g_e) in enumerate(target_gaps):
            g_dur = g_e - g_s
            if g_dur < 0.8:
                continue
            if progress_cb:
                frac = 0.84 + 0.14 * (idx / max(1, len(target_gaps)))
                progress_cb(
                    "speech",
                    frac,
                    f"กำลังให้ Gemini Audio เก็บตกเสียงเบา/เสียงแหบช่วง {g_s:.1f}s–{g_e:.1f}s ({idx + 1}/{len(target_gaps)})...",
                )
            try:
                if g_dur <= 10.0:
                    # Fast specialized speech-to-text first; fall back to multimodal timestamped if unavailable
                    try:
                        seg = self.rescue_short_gap_transcribe(wav_path, g_s, g_e, source_lang=source_lang)
                        if seg:
                            rescued.append(seg)
                            continue
                    except Exception:
                        pass
                sub_segs, _ = self.transcribe_slice_timestamped(
                    wav_path,
                    start_s=g_s,
                    end_s=g_e,
                    source_lang=source_lang,
                )
                rescued.extend(sub_segs)
            except Exception as exc:
                logger.debug("Gemini gap rescue skipped for %.1f-%.1fs: %s", g_s, g_e, exc)
                # Stop burning calls if API key invalid or all models cooled down
                if "ไม่ถูกต้อง" in str(exc) or "unavailable" in str(exc):
                    break
        return rescued
