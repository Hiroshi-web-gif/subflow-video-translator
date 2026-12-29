"""100% local, quota-free offline translator (NLLB-200 CTranslate2 + optional Ollama + SQLite cache)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
from pathlib import Path
from typing import Callable

import httpx

from .languages import detect_text_language, normalize_lang_code, to_flores_code
from .models import ProcessOptions, SubtitleSegment

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float, str], None]

NLLB_REPOS: dict[str, str] = {
    "nllb-600m": "JustFrederik/nllb-200-distilled-600M-ct2-int8",
    "nllb-1.3b": "entai2965/nllb-200-distilled-1.3B-ctranslate2",
}

CACHE_DIR = Path.home() / ".cache" / "subtranslate"
CACHE_DB = CACHE_DIR / "translations.sqlite3"

_NLLB_LOCK = threading.Lock()
_TOKENIZER_LOCK = threading.Lock()
_NLLB_CACHE: dict[str, tuple[object, object, str]] = {}


def _glossary_hash(glossary: dict[str, str]) -> str:
    if not glossary:
        return ""
    canonical = json.dumps(sorted(glossary.items()), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


class TranslationCache:
    """Persistent SQLite cache so repeated phrases and re-runs are instant and quota-free."""

    def __init__(self, db_path: Path = CACHE_DB) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS translations (
                    cache_key TEXT PRIMARY KEY,
                    engine TEXT NOT NULL,
                    src_lang TEXT NOT NULL,
                    tgt_lang TEXT NOT NULL,
                    source_text TEXT NOT NULL,
                    translated_text TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=10.0)

    def make_key(
        self,
        engine: str,
        model_id: str,
        src_flores: str,
        tgt_flores: str,
        text: str,
        g_hash: str,
    ) -> str:
        payload = f"{engine}|{model_id}|{src_flores}|{tgt_flores}|{g_hash}|{text.strip()}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> str | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT translated_text FROM translations WHERE cache_key = ?", (key,)
            ).fetchone()
            return row[0] if row else None

    def set_many(self, rows: list[tuple[str, str, str, str, str, str]]) -> None:
        if not rows:
            return
        with self._lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO translations
                (cache_key, engine, src_lang, tgt_lang, source_text, translated_text)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )


_DECOMPOSED_SARA_AM_TONE_RE = re.compile(r"\u0e4d([\u0e48-\u0e4b])\u0e32")
_MISORDERED_SARA_AM_TONE_RE = re.compile(r"\u0e33([\u0e48-\u0e4b])")
_DUP_THAI_COMBINING_RE = re.compile(r"([\u0e31\u0e34-\u0e3a\u0e47-\u0e4e])\1+")


def normalize_thai_text(text: str) -> str:
    """Normalize Thai Sara Am (ำ) decomposition and combining mark order to prevent dotted-circle font bugs."""
    if not text:
        return ""
    out = text.replace("\u200b", "")
    # Fix Nikhahit + Tone + Sara Aa -> Tone + Sara Am
    out = _DECOMPOSED_SARA_AM_TONE_RE.sub("\\1\u0e33", out)
    # Fix Nikhahit + Sara Aa -> Sara Am (common NLLB-200 tokenization artifact, e.g. แม่นยํา -> แม่นยำ)
    out = out.replace("\u0e4d\u0e32", "\u0e33")
    # Fix Sara Am + Tone -> Tone + Sara Am
    out = _MISORDERED_SARA_AM_TONE_RE.sub("\\1\u0e33", out)
    # Deduplicate accidental repeated identical combining marks
    out = _DUP_THAI_COMBINING_RE.sub(r"\1", out)
    return re.sub(r"[ \t]+", " ", out).strip()


def _apply_glossary_post(text: str, glossary: dict[str, str], tgt_lang: str = "th") -> str:
    """Replace any preserved untranslated glossary terms and normalize Thai orthography."""
    out = text or ""
    for src_term, tgt_term in sorted(glossary.items(), key=lambda kv: -len(kv[0])):
        s = src_term.strip()
        t = tgt_term.strip()
        if not s or not t:
            continue
        pattern = re.compile(re.escape(s), re.IGNORECASE)
        out = pattern.sub(t, out)
    if tgt_lang in ("th", "tha_Thai") or any("\u0e00" <= ch <= "\u0e7f" for ch in out):
        out = normalize_thai_text(out)
    return out


class NLLB200CT2Translator:
    """Runs Meta NLLB-200 quantized CTranslate2 models on GPU or CPU without PyTorch."""

    def __init__(self, engine: str = "nllb-600m", cpu_threads: int | None = None) -> None:
        if engine not in NLLB_REPOS:
            raise ValueError(f"Unsupported NLLB engine: {engine}")
        self.engine = engine
        self.repo_id = NLLB_REPOS[engine]
        self.cpu_threads = cpu_threads or max(1, min(8, os.cpu_count() or 4))

    def _load(self, force_cpu: bool = False):
        cache_key = f"{self.engine}:cpu" if force_cpu else self.engine
        with _NLLB_LOCK:
            if cache_key in _NLLB_CACHE:
                return _NLLB_CACHE[cache_key]

            import ctranslate2
            from huggingface_hub import snapshot_download
            from transformers import AutoTokenizer
            from .runtime import detect_ct2_device, mark_cuda_unavailable

            logger.info("Resolving offline NLLB model '%s'...", self.repo_id)
            try:
                model_dir = snapshot_download(self.repo_id, local_files_only=True)
            except Exception:
                logger.info("Downloading '%s' once for offline use...", self.repo_id)
                model_dir = snapshot_download(self.repo_id, local_files_only=False)

            if force_cpu:
                device, compute_type = "cpu", "int8"
            else:
                det_dev, _ = detect_ct2_device()
                device = det_dev
                compute_type = "auto" if device == "cuda" else "int8"

            logger.info("Loading NLLB model '%s' on %s (%s)...", self.repo_id, device, compute_type)
            try:
                tr_kwargs: dict[str, object] = {"device": device, "compute_type": compute_type}
                if device == "cpu":
                    tr_kwargs["inter_threads"] = 1
                    tr_kwargs["intra_threads"] = self.cpu_threads
                translator = ctranslate2.Translator(model_dir, **tr_kwargs)
            except Exception as exc:
                if device != "cpu":
                    mark_cuda_unavailable(str(exc))
                    translator = ctranslate2.Translator(
                        model_dir,
                        device="cpu",
                        compute_type="int8",
                        inter_threads=1,
                        intra_threads=self.cpu_threads,
                    )
                else:
                    raise

            try:
                tokenizer = AutoTokenizer.from_pretrained(model_dir, fix_mistral_regex=False)
            except TypeError:
                tokenizer = AutoTokenizer.from_pretrained(model_dir)

            _NLLB_CACHE[cache_key] = (translator, tokenizer, model_dir)
            if force_cpu:
                _NLLB_CACHE[self.engine] = (translator, tokenizer, model_dir)
            return _NLLB_CACHE[cache_key]

    def preload(self) -> str:
        _, _, model_dir = self._load()
        return model_dir

    def translate_texts(
        self,
        texts: list[str],
        src_flores: str,
        tgt_flores: str,
        batch_size: int = 16,
    ) -> list[str]:
        if not texts:
            return []
        if src_flores == tgt_flores:
            return list(texts)

        from .runtime import detect_ct2_device, is_cuda_runtime_error, mark_cuda_unavailable

        dev, _ = detect_ct2_device()
        eff_beam = 4 if dev == "cuda" else 2
        eff_batch = 32 if dev == "cuda" else batch_size
        translator, tokenizer, _ = self._load()

        results: list[str] = []
        for i in range(0, len(texts), eff_batch):
            chunk = texts[i : i + eff_batch]
            token_batches: list[list[str]] = []
            with _TOKENIZER_LOCK:
                tokenizer.src_lang = src_flores
                for text in chunk:
                    encoded = tokenizer.encode(text, truncation=True, max_length=256)
                    tokens = tokenizer.convert_ids_to_tokens(encoded)
                    token_batches.append(tokens)

            batch_kwargs = dict(
                target_prefix=[[tgt_flores]] * len(token_batches),
                beam_size=eff_beam,
                repetition_penalty=1.15,
                max_decoding_length=180,
                batch_type="examples",
            )
            try:
                outputs = translator.translate_batch(token_batches, **batch_kwargs)
            except Exception as exc:
                if is_cuda_runtime_error(exc):
                    mark_cuda_unavailable(str(exc))
                    translator, tokenizer, _ = self._load(force_cpu=True)
                    batch_kwargs["beam_size"] = 2
                    outputs = translator.translate_batch(token_batches, **batch_kwargs)
                else:
                    raise

            with _TOKENIZER_LOCK:
                for out in outputs:
                    hyp_tokens = out.hypotheses[0] if out.hypotheses else []
                    if hyp_tokens and hyp_tokens[0] == tgt_flores:
                        hyp_tokens = hyp_tokens[1:]
                    ids = tokenizer.convert_tokens_to_ids(hyp_tokens)
                    decoded = tokenizer.decode(ids, skip_special_tokens=True).strip()
                    results.append(decoded)
        return results


GEMINI_ENGINES = {"gemini-auto", "gemini-free-auto", "gemini-3.5-flash-lite"}

# Complete ordered cascade: Paid Flagship/Pro -> Fast High-IQ Flash -> High-Quota Free Flash-Lite -> Gemma 4
GEMINI_ALL_MODELS: tuple[str, ...] = (
    # Tier 1: Flagship / Pro (Paid tier — highest literary Thai quality; instant 0.1s skip on 429 for free keys)
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.1-pro-preview",
    # Tier 2: Fast High-Intelligence Flash (Free + Paid — strong Thai drama/dialogue nuance & low latency)
    "gemini-4-hydrogen",
    "gemini-3-flash-preview",
    # Tier 3: High-Quota Free Flash-Lite (500 RPD / 15 RPM — sub-second response)
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    # Tier 4: Extended Reasoning Flash & Pro-Lite backups
    "gemini-4-helium",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-flash-latest",
    # Tier 5: Open Gemma 4 Instruct (separate free quota pool)
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
)

GEMINI_FREE_FIRST_MODELS: tuple[str, ...] = (
    "gemini-4-hydrogen",
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-4-helium",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-flash-latest",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.1-pro-preview",
)

# Per-model cooldown tracker: model_id -> (monotonic_until, reason)
_COOLDOWN_LOCK = threading.Lock()
_GEMINI_COOLDOWN: dict[str, tuple[float, str]] = {}


def _is_model_cooled_down(model_id: str) -> tuple[bool, str]:
    import time

    now = time.monotonic()
    with _COOLDOWN_LOCK:
        entry = _GEMINI_COOLDOWN.get(model_id)
        if not entry:
            return False, ""
        until, reason = entry
        if now < until:
            return True, reason
        _GEMINI_COOLDOWN.pop(model_id, None)
        return False, ""


def _set_model_cooldown(model_id: str, seconds: float, reason: str) -> None:
    import time

    with _COOLDOWN_LOCK:
        _GEMINI_COOLDOWN[model_id] = (time.monotonic() + seconds, reason)


def clear_gemini_cooldowns() -> None:
    """Reset in-memory Gemini model cooldowns (useful for tests or manual key swaps)."""
    with _COOLDOWN_LOCK:
        _GEMINI_COOLDOWN.clear()


def build_gemini_model_chain(
    engine: str = "gemini-auto",
    preferred_model: str = "",
) -> list[str]:
    """Build deduplicated ordered Gemini failover chain based on engine mode and optional preferred model."""
    if engine == "gemini-free-auto":
        base = list(GEMINI_FREE_FIRST_MODELS)
    elif engine == "gemini-3.5-flash-lite":
        base = ["gemini-3.5-flash-lite"] + list(GEMINI_FREE_FIRST_MODELS)
    else:
        base = list(GEMINI_ALL_MODELS)

    pref = (preferred_model or "").strip()
    if pref.startswith("models/"):
        pref = pref.split("/", 1)[1]
    if pref and pref not in {"auto", "gemini-auto", "gemini-free-auto"}:
        base = [pref] + base

    seen: set[str] = set()
    ordered: list[str] = []
    for m in base:
        if m and m not in seen:
            seen.add(m)
            ordered.append(m)
    return ordered


def resolve_gemini_api_key(explicit_key: str = "") -> str:
    """Resolve Gemini API key from explicit option or GEMINI_API_KEY / GOOGLE_API_KEY env vars."""
    key = (explicit_key or "").strip()
    if key:
        return key
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val
    return ""


def check_gemini_available(explicit_key: str = "") -> dict[str, object]:
    """Return whether a Gemini API key is configured and list cascade models."""
    has_key = bool(resolve_gemini_api_key(explicit_key))
    return {
        "available": has_key,
        "default_engine": "gemini-auto",
        "models_count": len(GEMINI_ALL_MODELS),
        "cascade_models": list(GEMINI_ALL_MODELS),
        "free_first_models": list(GEMINI_FREE_FIRST_MODELS),
    }


def _extract_json_object(raw_text: str) -> dict[str, object]:
    """Robustly parse JSON object/array even if wrapped in markdown fences or preamble text."""
    cleaned = str(raw_text or "").strip()
    if not cleaned:
        raise ValueError("Empty JSON translation response")
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, list):
            return {"items": obj}
    except json.JSONDecodeError:
        # Try object extraction first, then array extraction
        m_obj = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m_obj:
            try:
                obj = json.loads(m_obj.group(0))
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
        m_arr = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
        if m_arr:
            try:
                arr = json.loads(m_arr.group(0))
                if isinstance(arr, list):
                    return {"items": arr}
            except json.JSONDecodeError:
                pass
    raise ValueError(f"Could not parse JSON translation response: {cleaned[:200]!r}")


class GeminiCascadeTranslator:
    """Multi-model Gemini Paid+Free cascade with 2-stage whole-clip context & Thai subtitle polishing."""

    OPENAI_COMPAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    NATIVE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        model: str = "auto",
        api_key: str = "",
        engine: str = "gemini-auto",
        model_chain: list[str] | None = None,
    ) -> None:
        self.engine = engine
        self.api_key = resolve_gemini_api_key(api_key)
        if not self.api_key:
            raise ValueError(
                "ไม่พบ GEMINI_API_KEY สำหรับ Gemini (รับคีย์ฟรีได้ที่ https://aistudio.google.com/apikey)"
            )
        self.model_chain = model_chain or build_gemini_model_chain(engine=engine, preferred_model=model)
        self.model = self.model_chain[0] if self.model_chain else "gemini-3.5-flash-lite"
        self.models_used: list[str] = []
        self.story_context: dict[str, object] = {}

    def _timeout_for_call(self, model_id: str, payload_chars: int) -> float:
        base = 12.0 if payload_chars < 1800 else 22.0
        if model_id.startswith("gemma-"):
            return min(15.0, base)
        if "flash-lite" in model_id or "3-flash-preview" in model_id:
            return base + 4.0
        return base

    _SAFETY_OFF = [
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "OFF"},
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "OFF"},
        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "OFF"},
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "OFF"},
    ]
    _SAFETY_BLOCK_NONE = [
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
    ]

    def _call_native_rest(self, model_id: str, system_prompt: str, user_json: str, timeout: float) -> dict[str, object]:
        url = f"{self.NATIVE_BASE_URL}/{model_id}:generateContent"
        is_gemma = model_id.startswith("gemma-")
        if is_gemma:
            payload: dict[str, object] = {
                "contents": [
                    {"role": "user", "parts": [{"text": f"{system_prompt}\n\n{user_json}"}]}
                ],
            }
        else:
            gen_cfg: dict[str, object] = {"responseMimeType": "application/json"}
            if "flash" in model_id or "helium" in model_id or "hydrogen" in model_id:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}
            payload = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_json}]}],
                "generationConfig": gen_cfg,
                "safetySettings": self._SAFETY_OFF,
            }

        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        resp = httpx.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code == 400 and not is_gemma:
            low = resp.text.lower()
            if "safety" in low or "threshold" in low or "harm_category" in low:
                payload["safetySettings"] = self._SAFETY_BLOCK_NONE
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
        block_reason = str((data.get("promptFeedback") or {}).get("blockReason") or "").upper()
        if block_reason == "PROHIBITED_CONTENT":
            raise ValueError("เนื้อหานี้ถูกระงับตามนโยบายความปลอดภัยขั้นสูงสุดของแพลตฟอร์ม (PROHIBITED_CONTENT)")
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini {model_id} returned no candidates ({block_reason or 'blocked'})")
        finish_reason = str(candidates[0].get("finishReason") or "").upper()
        if finish_reason == "PROHIBITED_CONTENT":
            raise ValueError("เนื้อหานี้ถูกระงับตามนโยบายความปลอดภัยขั้นสูงสุดของแพลตฟอร์ม (PROHIBITED_CONTENT)")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text_chunks = [str(p.get("text") or "") for p in parts if not p.get("thought") and p.get("text")]
        if not text_chunks and parts:
            text_chunks = [str(parts[-1].get("text") or "")]
        return _extract_json_object("\n".join(text_chunks))

    def _call_openai_compat_bearer(
        self, model_id: str, system_prompt: str, user_json: str, timeout: float
    ) -> dict[str, object]:
        is_gemma = model_id.startswith("gemma-")
        if is_gemma:
            payload: dict[str, object] = {
                "model": model_id,
                "messages": [{"role": "user", "content": f"{system_prompt}\n\n{user_json}"}],
            }
        else:
            payload = {
                "model": model_id,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_json},
                ],
            }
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
        if resp.status_code == 400 and not is_gemma:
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
            if resp.status_code == 400 and ("response_format" in resp.text.lower() or "json" in resp.text.lower()):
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
        return _extract_json_object(str(raw_content or "{}"))

    def _call_single_model(self, model_id: str, system_prompt: str, user_json: str) -> dict[str, object]:
        timeout = self._timeout_for_call(model_id, len(system_prompt) + len(user_json))
        prefer_native = self.api_key.startswith("AIza")
        if prefer_native:
            try:
                return self._call_native_rest(model_id, system_prompt, user_json, timeout=timeout)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 401:
                    return self._call_openai_compat_bearer(model_id, system_prompt, user_json, timeout=timeout)
                raise
        try:
            return self._call_openai_compat_bearer(model_id, system_prompt, user_json, timeout=timeout)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 401:
                return self._call_native_rest(model_id, system_prompt, user_json, timeout=timeout)
            raise

    def _request_with_cascade(
        self,
        system_prompt: str,
        user_json: str,
        status_cb: Callable[[str], None] | None = None,
    ) -> tuple[dict[str, object], str]:
        """Try every model in self.model_chain; immediately rotate on 429/503/404/timeout."""
        errors: list[str] = []
        skipped_models: list[str] = []

        for model_id in self.model_chain:
            cooled, why = _is_model_cooled_down(model_id)
            if cooled:
                skipped_models.append(f"{model_id}({why})")
                continue

            try:
                parsed = self._call_single_model(model_id, system_prompt, user_json)
                if model_id not in self.models_used:
                    self.models_used.append(model_id)
                return parsed, model_id
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                body_low = (exc.response.text or "").lower()
                if code == 404:
                    _set_model_cooldown(model_id, 3600.0, "404")
                    reason = "ไม่รองรับบนคีย์นี้ (404)"
                elif code == 429:
                    if "limit: 0" in body_low or "billing" in body_low or "plan" in body_low:
                        _set_model_cooldown(model_id, 1800.0, "paid-only/429")
                        reason = "ติดโควต้า/ต้องใช้แพ็กเกจเสียเงิน (429)"
                    else:
                        _set_model_cooldown(model_id, 90.0, "quota-429")
                        reason = "ติดโควต้าชั่วคราว (429)"
                elif code in (500, 502, 503, 504):
                    _set_model_cooldown(model_id, 45.0, f"http-{code}")
                    reason = f"เซิร์ฟเวอร์หนาแน่น ({code})"
                elif code in (401, 403):
                    if "api_key_invalid" in body_low or "api key not valid" in body_low:
                        raise RuntimeError("GEMINI_API_KEY ไม่ถูกต้อง กรุณาตรวจสอบคีย์จาก Google AI Studio") from exc
                    _set_model_cooldown(model_id, 1800.0, f"http-{code}")
                    reason = f"สิทธิ์ไม่รองรับ ({code})"
                else:
                    _set_model_cooldown(model_id, 60.0, f"http-{code}")
                    reason = f"HTTP {code}"

                msg = f"{model_id}: {reason}"
                errors.append(msg)
                logger.info("Gemini cascade rotating past %s", msg)
                if status_cb:
                    status_cb(f"สลับโมเดลอัตโนมัติ ({model_id} {reason}) → กำลังลองรุ่นถัดไป...")
            except httpx.TimeoutException:
                _set_model_cooldown(model_id, 60.0, "timeout")
                msg = f"{model_id}: ตอบสนองช้า (Timeout)"
                errors.append(msg)
                logger.info("Gemini cascade rotating past %s", msg)
                if status_cb:
                    status_cb(f"สลับโมเดลอัตโนมัติ ({model_id} ช้าเกินกำหนด) → กำลังลองรุ่นถัดไป...")
            except Exception as exc:
                errors.append(f"{model_id}: {exc}")
                logger.warning("Gemini cascade error on %s: %s", model_id, exc)
                if status_cb:
                    status_cb(f"สลับโมเดลอัตโนมัติ ({model_id} ผิดพลาด) → กำลังลองรุ่นถัดไป...")

        summary = "; ".join(errors[:5] + skipped_models[:3])
        raise RuntimeError(f"ทุกโมเดลในชุด Gemini ติดโควต้าหรือไม่พร้อมใช้งานชั่วคราว ({summary})")

    def _build_polish_prompt(self, tgt_lang: str, glossary: dict[str, str] | None) -> str:
        glossary_hint = ""
        if glossary:
            pairs = ", ".join(f"{k} => {v}" for k, v in glossary.items())
            glossary_hint = f"\n- คำศัพท์/ชื่อเฉพาะที่ต้องใช้ตรงตามนี้เป๊ะ: {pairs}"

        if tgt_lang in ("th", "tha_Thai"):
            return (
                "คุณคือบรรณาธิการเกลาซับไตเติลภาษาไทยระดับมืออาชีพ (มาตรฐาน Netflix / Viu / WeTV)\n"
                "หน้าที่ของคุณคืออ่าน `story_context` (บริบทเรื่องทั้งหมด, อารมณ์, ความสัมพันธ์, สรรพนาม) "
                "แล้วเกลาคำแปลร่าง (`draft`) เทียบกับต้นฉบับ (`orig`) ให้เป็นซับไตเติลภาษาไทยที่สละสลวยที่สุด:\n"
                "- ใช้ภาษาพูดไทยที่เป็นธรรมชาติ ลื่นหู ตรงอารมณ์ตัวละครและแนวเรื่องใน story_context\n"
                "- กระชับ อ่านทันบนหน้าจอมือถือ ตัดคำฟุ่มเฟือยและเลี่ยงสำนวนแปลทื่อๆ แบบภาษาอังกฤษ/จีน "
                "(เช่น เลี่ยง 'มันคือ...', 'คุณสามารถ...', 'ฉันจะ...', 'ขอบคุณมากสำหรับ...')\n"
                "- รักษาสรรพนาม (เช่น ฉัน/เธอ, ผม/คุณ, พี่/น้อง, ข้า/เจ้า) และคำลงท้าย (ล่ะ/นะ/เหรอ/สิ/เถอะ/ครับ/ค่ะ) ให้สม่ำเสมอทั้งคลิป\n"
                "- เชื่อมประโยคที่ต่อเนื่องกันให้สอดคล้องกับ `previous_polished` (ถ้ามี) และแก้คำผิดเล็กน้อยจากการถอดเสียง/OCR ตามบริบท\n"
                "- ห้ามข้าม ห้ามรวม หรือเปลี่ยนเลข `id` เด็ดขาด ต้องคืนค่าครบทุก `id`"
                f"{glossary_hint}\n"
                'ตอบเป็น JSON Object เท่านั้นในรูปแบบ: {"items": [{"id": 0, "polished": "..."}]}'
            )
        return (
            f"You are a senior subtitle copy-editor for {tgt_lang}. Read `story_context`, `orig`, and `draft`, "
            "then polish every line into natural, idiomatic, concise subtitles consistent in pronouns, register, and flow. "
            "Do NOT merge or skip any IDs."
            f"{glossary_hint}\n"
            'Return ONLY JSON: {"items": [{"id": 0, "polished": "..."}]}'
        )

    def _build_context_and_draft_prompt(self, tgt_lang: str, glossary: dict[str, str] | None) -> str:
        glossary_hint = ""
        if glossary:
            pairs = ", ".join(f"{k} => {v}" for k, v in glossary.items())
            glossary_hint = f"\n- พจนานุกรมที่ผู้ใช้กำหนด: {pairs}"

        if tgt_lang in ("th", "tha_Thai"):
            return (
                "คุณคือนักแปลซับไตเติลวิดีโอมืออาชีพ\n"
                "ขั้นตอนที่ 1: อ่านบทพูดทั้งหมดของคลิปตั้งแต่ต้นจนจบก่อน เพื่อจับใจความรวม แนวคลิป อารมณ์ "
                "ความสัมพันธ์ของตัวละคร และกำหนดสรรพนามภาษาไทยที่เหมาะสมที่สุดไว้ใน `story_context`\n"
                "ขั้นตอนที่ 2: แปลทุกบรรทัดเป็นภาษาไทยตามบริบทเรื่องทั้งหมด (แก้ไขคำพ้องเสียงที่ถอดเสียง/OCR เพี้ยนเล็กน้อยจากบริบทได้) "
                "ใส่ใน `items` โดยห้ามข้ามหรือรวมเลข `id`"
                f"{glossary_hint}\n"
                'ตอบเป็น JSON Object เท่านั้นในรูปแบบ:\n'
                '{"story_context": {"genre": "...", "summary": "...", "pronouns": "...", "tone": "...", "auto_glossary": {}}, '
                '"items": [{"id": 0, "draft": "..."}]}'
            )
        return (
            f"You are a professional subtitle translator into {tgt_lang}. First read the ENTIRE transcript to understand "
            "genre, plot summary, speaker relationships, pronouns, tone, and consistent names (`story_context`). "
            "Then translate every line accurately in context into `items` without skipping or merging any IDs."
            f"{glossary_hint}\n"
            'Return ONLY JSON: {"story_context": {"genre": "...", "summary": "...", "pronouns": "...", "tone": "...", "auto_glossary": {}}, '
            '"items": [{"id": 0, "draft": "..."}]}'
        )

    def _build_whole_clip_analysis_prompt(self, tgt_lang: str, glossary: dict[str, str] | None) -> str:
        glossary_hint = f" User glossary: {json.dumps(glossary, ensure_ascii=False)}." if glossary else ""
        return (
            f"Read the ENTIRE video subtitle script below and produce a concise localization brief for translating into {tgt_lang}. "
            "Identify genre, 2-3 sentence plot/topic summary, character relationships & exact pronoun guidelines, emotional tone, "
            f"and recurring character/entity names (`auto_glossary`).{glossary_hint} "
            'Return ONLY JSON: {"genre": "...", "summary": "...", "pronouns": "...", "tone": "...", "auto_glossary": {}}'
        )

    def _build_batch_draft_and_polish_prompt(self, tgt_lang: str, glossary: dict[str, str] | None) -> str:
        glossary_hint = ""
        if glossary:
            pairs = ", ".join(f"{k} => {v}" for k, v in glossary.items())
            glossary_hint = f"\n- คำศัพท์/ชื่อเฉพาะที่ต้องใช้ตรงเป๊ะ: {pairs}"

        if tgt_lang in ("th", "tha_Thai"):
            return (
                "คุณคือนักแปลและบรรณาธิการเกลาซับไตเติลภาษาไทยมืออาชีพ (Netflix / Viu / WeTV)\n"
                "ใช้ข้อมูล `story_context` (บริบททั้งคลิป), `previous_polished` (บรรทัดก่อนหน้า) และ `upcoming_lines` (บรรทัดถัดไป) "
                "ทำ 2 ขั้นตอนสำหรับทุกบรรทัดใน `items`:\n"
                "1) `draft`: แปลความหมายให้แม่นยำตามบริบท (แก้คำเพี้ยนจากการถอดเสียง/OCR ตามเนื้อเรื่อง)\n"
                "2) `polished`: เกลาคำเป็นภาษาพูดไทยที่สละสลวย กระชับ อ่านลื่น ตรงอารมณ์ รักษาสรรพนามสม่ำเสมอ ไม่แข็งทื่อแบบแปลตรงตัว\n"
                "ห้ามข้ามหรือรวมเลข `id` เด็ดขาด"
                f"{glossary_hint}\n"
                'ตอบเป็น JSON Object เท่านั้น: {"items": [{"id": 0, "draft": "...", "polished": "..."}]}'
            )
        return (
            f"You are an expert subtitle translator and copy-editor for {tgt_lang}. Using `story_context`, "
            "`previous_polished`, and `upcoming_lines`, produce both a contextual `draft` and a natural, concise `polished` "
            "subtitle for every item without skipping or merging IDs."
            f"{glossary_hint}\n"
            'Return ONLY JSON: {"items": [{"id": 0, "draft": "...", "polished": "..."}]}'
        )

    def _extract_item_map(
        self,
        parsed: dict[str, object],
        keys: tuple[str, ...],
        expected_count: int | None = None,
    ) -> dict[int, str]:
        mapping: dict[int, str] = {}
        raw_items = parsed.get("items")
        if not isinstance(raw_items, list):
            for alt_list_key in ("translations", "subtitles", "results", "data", "lines"):
                if isinstance(parsed.get(alt_list_key), list):
                    raw_items = parsed[alt_list_key]
                    break
        if not isinstance(raw_items, list):
            return mapping

        all_keys = tuple(
            dict.fromkeys(
                list(keys)
                + ["polished", "translation", "translated_text", "thai", "draft", "text", "result", "value"]
            )
        )
        allow_positional = expected_count is not None and len(raw_items) == expected_count

        for pos_idx, item in enumerate(raw_items):
            if isinstance(item, str) and allow_positional:
                s_val = item.strip()
                if s_val:
                    mapping[pos_idx] = s_val
                continue
            if not isinstance(item, dict):
                continue

            val = ""
            orig_ref = str(item.get("orig") or item.get("source") or "").strip()
            for k in all_keys:
                cand_raw = item.get(k)
                if cand_raw is None or isinstance(cand_raw, (dict, list)):
                    continue
                cand_str = str(cand_raw).strip()
                if not cand_str:
                    continue
                # Avoid accidentally picking an echoed source field if another field exists
                if k == "text" and orig_ref and cand_str == orig_ref:
                    continue
                val = cand_str
                break

            if not val:
                continue

            if "id" in item:
                try:
                    raw_id = str(item["id"]).strip().lstrip("#")
                    mapping[int(raw_id)] = val
                    continue
                except (TypeError, ValueError):
                    pass
            if allow_positional and pos_idx not in mapping:
                mapping[pos_idx] = val

        # Recover when a model numbered items 1..N instead of 0..N-1
        if (
            expected_count is not None
            and expected_count >= 1
            and 0 not in mapping
            and expected_count in mapping
            and all(1 <= k <= expected_count for k in mapping.keys())
        ):
            mapping = {k - 1: v for k, v in mapping.items()}

        return mapping

    @staticmethod
    def _looks_untranslated(orig: str, cand: str, tgt_lang: str) -> bool:
        o = (orig or "").strip()
        c = (cand or "").strip()
        if not c:
            return bool(o)
        if tgt_lang in ("th", "tha_Thai"):
            has_thai = any("\u0e00" <= ch <= "\u0e7f" for ch in c)
            if has_thai:
                return False
            # Allow short proper nouns/acronyms/numbers (<= 3 letters), flag real sentences left in EN/CJK
            foreign_letters = sum(
                ch.isalpha()
                or ("\u4e00" <= ch <= "\u9fff")
                or ("\u3040" <= ch <= "\u30ff")
                or ("\uac00" <= ch <= "\ud7af")
                for ch in o
            )
            return c == o and foreign_letters >= 4
        return False

    def _recover_missed_lines(
        self,
        originals: list[str],
        candidates: list[str],
        src_lang: str,
        tgt_lang: str,
        glossary: dict[str, str] | None,
    ) -> list[str]:
        missed_indices = [
            i for i, (o, c) in enumerate(zip(originals, candidates)) if self._looks_untranslated(o, c, tgt_lang)
        ]
        if not missed_indices or len(missed_indices) > 20:
            return candidates

        retry_items = [{"id": idx, "text": originals[idx]} for idx in missed_indices]
        payload = {
            "source_language": src_lang,
            "story_context": self.story_context or {"tone": "ภาษาพูดไทยธรรมชาติ กระชับ"},
            "items": retry_items,
        }
        try:
            parsed, _ = self._request_with_cascade(
                self._build_batch_draft_and_polish_prompt(tgt_lang, glossary),
                json.dumps(payload, ensure_ascii=False),
            )
            fix_map = self._extract_item_map(parsed, ("polished", "translation", "draft"), expected_count=None)
            # Also check positional 0..len(missed)-1 if model renumbered retry items
            if not any(idx in fix_map for idx in missed_indices):
                pos_map = self._extract_item_map(
                    parsed, ("polished", "translation", "draft"), expected_count=len(missed_indices)
                )
                for pos, orig_idx in enumerate(missed_indices):
                    if pos in pos_map:
                        fix_map[orig_idx] = pos_map[pos]

            fixed = list(candidates)
            for idx in missed_indices:
                if idx in fix_map and fix_map[idx].strip():
                    fixed[idx] = fix_map[idx].strip()
            return fixed
        except Exception as exc:
            logger.debug("Missed-line recovery skipped: %s", exc)
            return candidates

    def translate_texts(
        self,
        texts: list[str],
        src_lang: str,
        tgt_lang: str,
        glossary: dict[str, str] | None = None,
        batch_size: int = 45,
        timestamps: list[str] | None = None,
        visual_context: dict[str, object] | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> list[str]:
        """Whole-clip context analysis -> contextual translation -> Thai subtitle polishing with multi-model failover."""
        if not texts:
            return []

        n = len(texts)
        merged_glossary = dict(glossary or {})
        vis_ctx = dict(visual_context) if isinstance(visual_context, dict) and visual_context else None
        if vis_ctx and not self.story_context:
            self.story_context = {"visual_scene": vis_ctx}

        def _emit(frac: float, msg: str) -> None:
            if progress_cb:
                progress_cb("translate", frac, msg)

        # Case A: Single-line quick re-translation (still draft + polish in 1 call)
        if n == 1:
            _emit(0.30, "กำลังแปลและเกลาสำนวนด้วยชุดโมเดล Gemini...")
            payload: dict[str, object] = {
                "source_language": src_lang,
                "story_context": self.story_context or {"tone": "ธรรมชาติ กระชับ เหมาะกับซับวิดีโอ"},
                "items": [{"id": 0, "text": texts[0]}],
            }
            if vis_ctx:
                payload["visual_scene_context"] = vis_ctx
            parsed, used_m = self._request_with_cascade(
                self._build_batch_draft_and_polish_prompt(tgt_lang, merged_glossary),
                json.dumps(payload, ensure_ascii=False),
                status_cb=lambda m: _emit(0.45, m),
            )
            mapping = self._extract_item_map(parsed, ("polished", "translation", "draft"), expected_count=1)
            _emit(0.95, f"เกลาคำแปลเสร็จแล้ว (โมเดล: {used_m})")
            return [mapping.get(0, texts[0])]

        # Case B: Short / Medium clip (<= 60 lines — most 1-5 min videos)
        # Dedicated 2-Pass Pipeline:
        #   Pass 1: Read ENTIRE clip (+ visual_scene_context) -> story_context + contextual draft
        #   Pass 2: Senior Thai Copy-Editor reads story_context + ALL lines -> polished Thai subtitles!
        if n <= 60:
            _emit(0.15, f"ขั้นที่ 1/2: กำลังอ่านบริบทคลิปทั้งหมด ({n} บรรทัด) วิเคราะห์ตัวละครและแปลร่าง...")
            items_in = []
            for idx, txt in enumerate(texts):
                entry: dict[str, object] = {"id": idx, "text": txt}
                if timestamps and idx < len(timestamps):
                    entry["time"] = timestamps[idx]
                items_in.append(entry)

            p1_req: dict[str, object] = {"source_language": src_lang, "items": items_in}
            if vis_ctx:
                p1_req["visual_scene_context"] = vis_ctx

            p1_parsed, m1 = self._request_with_cascade(
                self._build_context_and_draft_prompt(tgt_lang, merged_glossary),
                json.dumps(p1_req, ensure_ascii=False),
                status_cb=lambda m: _emit(0.25, m),
            )
            ctx = p1_parsed.get("story_context")
            if isinstance(ctx, dict):
                if vis_ctx:
                    ctx = {**ctx, "visual_scene": vis_ctx}
                self.story_context = ctx
                auto_g = ctx.get("auto_glossary")
                if isinstance(auto_g, dict):
                    for k, v in auto_g.items():
                        ks, vs = str(k).strip(), str(v).strip()
                        if ks and vs and ks not in merged_glossary:
                            merged_glossary[ks] = vs

            draft_map = self._extract_item_map(p1_parsed, ("draft", "translation", "polished"), expected_count=n)
            drafts = [draft_map.get(i, texts[i]) for i in range(n)]

            _emit(0.55, f"ขั้นที่ 2/2: กำลังเกลาสำนวนซับภาษาไทยให้สละสลวยทั้งคลิป (อ่านบริบทแล้วโดย {m1})...")
            polish_items = [
                {"id": i, "orig": texts[i], "draft": drafts[i]}
                for i in range(n)
            ]
            p2_payload = {
                "story_context": self.story_context,
                "items": polish_items,
            }
            try:
                p2_parsed, _m2 = self._request_with_cascade(
                    self._build_polish_prompt(tgt_lang, merged_glossary),
                    json.dumps(p2_payload, ensure_ascii=False),
                    status_cb=lambda m: _emit(0.70, m),
                )
                polish_map = self._extract_item_map(
                    p2_parsed, ("polished", "translation", "draft"), expected_count=n
                )
                polished = [polish_map.get(i, drafts[i]) for i in range(n)]
                polished = self._recover_missed_lines(texts, polished, src_lang, tgt_lang, merged_glossary)
                _emit(0.96, f"เกลาสำนวนทั้งคลิปสำเร็จ! (โมเดลที่ใช้: {', '.join(self.models_used)})")
                return polished
            except Exception as exc:
                logger.warning("Pass 2 polishing skipped (%s); using Pass 1 contextual drafts.", exc)
                return self._recover_missed_lines(texts, drafts, src_lang, tgt_lang, merged_glossary)

        # Case C: Long video (> 60 lines)
        # Pass 1: Read ENTIRE transcript (+ visual_scene_context) to build unified story_context + pronoun sheet
        _emit(0.10, f"ขั้นที่ 1/2: กำลังอ่านบริบทคลิปยาวทั้งหมด ({n} บรรทัด) เพื่อกำหนดโทนและสรรพนาม...")
        sample_step = max(1, n // 240)
        script_preview = [
            f"[{i}] {texts[i]}" for i in range(0, n, sample_step)
        ]
        long_req: dict[str, object] = {"total_lines": n, "script": script_preview}
        if vis_ctx:
            long_req["visual_scene_context"] = vis_ctx
        ctx_parsed, m_ctx = self._request_with_cascade(
            self._build_whole_clip_analysis_prompt(tgt_lang, merged_glossary),
            json.dumps(long_req, ensure_ascii=False),
            status_cb=lambda m: _emit(0.15, m),
        )
        if isinstance(ctx_parsed, dict):
            if vis_ctx:
                ctx_parsed = {**ctx_parsed, "visual_scene": vis_ctx}
            self.story_context = ctx_parsed
            auto_g = ctx_parsed.get("auto_glossary")
            if isinstance(auto_g, dict):
                for k, v in auto_g.items():
                    ks, vs = str(k).strip(), str(v).strip()
                    if ks and vs and ks not in merged_glossary:
                        merged_glossary[ks] = vs

        # Pass 2: Sliding-window batch translate + Thai polish carrying story_context + 4 prev polished + 4 lookahead
        results: list[str] = []
        batch_prompt = self._build_batch_draft_and_polish_prompt(tgt_lang, merged_glossary)
        total_chunks = (n + batch_size - 1) // batch_size

        for chunk_idx, start in enumerate(range(0, n, batch_size)):
            end = min(n, start + batch_size)
            chunk = texts[start:end]
            prev_ctx = [
                {"orig": texts[j], "polished": results[j]}
                for j in range(max(0, start - 4), start)
            ]
            next_ctx = texts[end : min(n, end + 4)]
            chunk_items = []
            for offset, txt in enumerate(chunk):
                entry = {"id": offset, "text": txt}
                if timestamps and (start + offset) < len(timestamps):
                    entry["time"] = timestamps[start + offset]
                chunk_items.append(entry)

            frac = 0.20 + 0.75 * (chunk_idx / max(1, total_chunks))
            _emit(
                frac,
                f"ขั้นที่ 2/2: กำลังแปลและเกลาสำนวนชุดที่ {chunk_idx + 1}/{total_chunks} "
                f"(บรรทัด {start + 1}–{end}/{n} · บริบทจาก {m_ctx})...",
            )
            payload = {
                "story_context": self.story_context,
                "previous_polished": prev_ctx,
                "upcoming_lines": next_ctx,
                "items": chunk_items,
            }
            parsed, _used = self._request_with_cascade(
                batch_prompt,
                json.dumps(payload, ensure_ascii=False),
                status_cb=lambda m, f=frac: _emit(f, m),
            )
            mapping = self._extract_item_map(
                parsed, ("polished", "translation", "draft"), expected_count=len(chunk)
            )
            chunk_out = [mapping.get(offset, orig) for offset, orig in enumerate(chunk)]
            chunk_out = self._recover_missed_lines(chunk, chunk_out, src_lang, tgt_lang, merged_glossary)
            results.extend(chunk_out)

        _emit(0.98, f"เกลาสำนวนครบ {n} บรรทัด! (โมเดลที่ใช้: {', '.join(self.models_used)})")
        return results


# Backwards-compatible alias
GeminiFlashLiteTranslator = GeminiCascadeTranslator


_OLLAMA_CACHE: tuple[float, str, dict[str, object]] | None = None


def check_ollama_available(ollama_url: str = "http://localhost:11434") -> dict[str, object]:
    """Check if a local Ollama daemon is running with a fast 0.35s probe and 20s TTL cache."""
    global _OLLAMA_CACHE
    import time

    now = time.monotonic()
    norm_url = ollama_url.rstrip("/")
    if _OLLAMA_CACHE is not None and _OLLAMA_CACHE[1] == norm_url and (now - _OLLAMA_CACHE[0]) < 20.0:
        return dict(_OLLAMA_CACHE[2])

    res: dict[str, object] = {"available": False, "models": []}
    try:
        resp = httpx.get(f"{norm_url}/api/tags", timeout=0.35)
        if resp.status_code == 200:
            data = resp.json()
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            res = {"available": True, "models": models}
    except Exception:
        pass
    _OLLAMA_CACHE = (now, norm_url, res)
    return dict(res)


class OllamaTranslator:
    """Optional local LLM subtitle translator via Ollama keeping IDs and context coherent."""

    def __init__(self, model: str = "qwen2.5:7b", url: str = "http://localhost:11434") -> None:
        self.model = model
        self.url = url.rstrip("/")

    def translate_texts(
        self,
        texts: list[str],
        src_lang: str,
        tgt_lang: str,
        glossary: dict[str, str] | None = None,
        batch_size: int = 8,
    ) -> list[str]:
        results: list[str] = []
        glossary_hint = ""
        if glossary:
            pairs = ", ".join(f"{k} => {v}" for k, v in glossary.items())
            glossary_hint = f"\nUse this exact glossary: {pairs}."

        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            payload_items = [{"id": idx, "text": t} for idx, t in enumerate(chunk)]
            prompt = (
                f"You are a professional subtitle translator. Translate each item from {src_lang} "
                f"into natural spoken {tgt_lang} suitable for video subtitles. "
                f"Return ONLY a JSON object with key 'items' containing a list of objects "
                f"with exact matching 'id' and 'translation' fields.{glossary_hint}\n"
                f"Input: {json.dumps(payload_items, ensure_ascii=False)}"
            )
            resp = httpx.post(
                f"{self.url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "format": "json",
                },
                timeout=90.0,
            )
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content") or "{}"
            parsed = _extract_json_object(content)
            mapping = {
                int(item["id"]): str(item.get("translation") or item.get("text") or "").strip()
                for item in parsed.get("items", [])
                if isinstance(item, dict) and "id" in item and (item.get("translation") or item.get("text"))
            }
            for idx, orig in enumerate(chunk):
                results.append(mapping.get(idx, orig))
        return results


class SubtitleTranslator:
    """Unified translator supporting Multi-Model Gemini Cascade (context+polish), NLLB-200 CT2, Ollama, & SQLite cache."""

    def __init__(self, cache: TranslationCache | None = None) -> None:
        self.cache = cache or TranslationCache()
        self.last_models_used: list[str] = []
        self.last_story_summary: str = ""

    def translate_segments(
        self,
        segments: list[SubtitleSegment],
        options: ProcessOptions,
        progress_cb: ProgressCallback | None = None,
        use_cache: bool = True,
        context_hint: dict[str, object] | None = None,
    ) -> list[SubtitleSegment]:
        self.last_models_used = []
        self.last_story_summary = ""
        if not segments:
            return []

        if options.translator_engine == "none":
            return [seg.model_copy(update={"translated_text": seg.text}) for seg in segments]

        tgt_norm = normalize_lang_code(options.target_lang)
        if tgt_norm == "auto":
            tgt_norm = "th"
        tgt_flores = to_flores_code(tgt_norm)
        g_hash = _glossary_hash(options.glossary)
        engine = options.translator_engine
        is_gemini = engine in GEMINI_ENGINES

        if is_gemini:
            # Scope Gemini cache by whole-clip + visual-context digest so polished translations match scene & story
            vis_sig = json.dumps(context_hint, ensure_ascii=False, sort_keys=True) if context_hint else ""
            clip_digest = hashlib.sha256(
                ("\n".join(s.text.strip() for s in segments) + "|" + vis_sig).encode("utf-8")
            ).hexdigest()[:10]
            model_id = f"{engine}:{(options.gemini_model or 'auto').strip()}:v3polish:{clip_digest}"
        elif engine == "ollama":
            model_id = options.ollama_model
        else:
            model_id = NLLB_REPOS[engine]

        if progress_cb:
            progress_cb("translate", 0.05, f"กำลังเตรียมระบบแปลภาษา ({engine})...")

        # Resolve source language per segment and check SQLite cache
        pending_by_src: dict[str, list[tuple[int, str, str]]] = {}
        pending_ordered: list[tuple[int, str, str, str, str]] = []
        updated = [seg.model_copy() for seg in segments]
        cache_rows: list[tuple[str, str, str, str, str, str]] = []

        for idx, seg in enumerate(updated):
            src_text = seg.text.strip()
            if not src_text:
                seg.translated_text = ""
                continue

            if normalize_lang_code(options.source_lang) != "auto":
                seg_lang = normalize_lang_code(options.source_lang)
            else:
                seg_lang = detect_text_language(src_text, hint=seg.detected_lang or "auto")
            seg.detected_lang = seg_lang
            src_flores = to_flores_code(seg_lang, sample_text=src_text)

            if src_flores == tgt_flores:
                seg.translated_text = _apply_glossary_post(src_text, options.glossary, tgt_lang=tgt_norm)
                continue

            c_key = self.cache.make_key(engine, model_id, src_flores, tgt_flores, src_text, g_hash)
            if use_cache:
                cached = self.cache.get(c_key)
                if cached is not None:
                    seg.translated_text = _apply_glossary_post(cached, options.glossary, tgt_lang=tgt_norm)
                    continue

            ts_label = f"{seg.start:.1f}-{seg.end:.1f}s"
            pending_by_src.setdefault(src_flores, []).append((idx, src_text, c_key))
            pending_ordered.append((idx, src_text, c_key, src_flores, ts_label))

        total_pending = len(pending_ordered)
        done_pending = 0

        if is_gemini and total_pending > 0:
            try:
                gem = GeminiCascadeTranslator(
                    model=options.gemini_model,
                    api_key=options.gemini_api_key,
                    engine=engine,
                )
                if context_hint:
                    gem.story_context = dict(context_hint)
                elif total_pending < len(updated):
                    # Provide surrounding already-translated lines as story context for partial/edited re-runs
                    sample_neighbors = [
                        {"orig": s.text, "thai": s.translated_text}
                        for s in updated[:20]
                        if s.translated_text and s.translated_text != s.text
                    ]
                    if sample_neighbors:
                        gem.story_context = {
                            "tone": "ให้สอดคล้องกับสรรพนามและสำนวนของบรรทัดอื่นในคลิปเดียวกัน",
                            "existing_clip_lines": sample_neighbors[:10],
                        }
                texts_all = [it[1] for it in pending_ordered]
                ts_all = [it[4] for it in pending_ordered]
                src_summary = ",".join(sorted({it[3] for it in pending_ordered}))
                translated_all = gem.translate_texts(
                    texts_all,
                    src_lang=src_summary,
                    tgt_lang=tgt_norm,
                    glossary=options.glossary,
                    timestamps=ts_all,
                    visual_context=context_hint,
                    progress_cb=progress_cb,
                )
                self.last_models_used = list(gem.models_used)
                if isinstance(gem.story_context, dict):
                    genre = str(gem.story_context.get("genre") or "").strip()
                    summary = str(gem.story_context.get("summary") or "").strip()
                    self.last_story_summary = f"{genre}: {summary}".strip(": ")

                for (seg_idx, src_text, c_key, src_flores, _), tr_text in zip(pending_ordered, translated_all):
                    final_tr = _apply_glossary_post(tr_text, options.glossary, tgt_lang=tgt_norm).strip()
                    updated[seg_idx].translated_text = final_tr
                    cache_rows.append((c_key, engine, src_flores, tgt_flores, src_text, final_tr))
            except Exception as exc:
                logger.warning(
                    "All Gemini models unavailable or quota exhausted (%s); falling back to offline NLLB-200 600M.",
                    exc,
                )
                if progress_cb:
                    progress_cb(
                        "translate",
                        0.30,
                        f"ทุกโมเดล Gemini ไม่พร้อมใช้งานชั่วคราว — สลับใช้ NLLB-200 ออฟไลน์สำรองอัตโนมัติ ({exc})",
                    )
                self.last_models_used = ["nllb-600m (offline fallback)"]
                nllb = NLLB200CT2Translator(engine="nllb-600m")
                for src_flores, items in pending_by_src.items():
                    texts = [it[1] for it in items]
                    translated_list = nllb.translate_texts(texts, src_flores=src_flores, tgt_flores=tgt_flores)
                    for (seg_idx, src_text, _), tr_text in zip(items, translated_list):
                        final_tr = _apply_glossary_post(tr_text, options.glossary, tgt_lang=tgt_norm).strip()
                        updated[seg_idx].translated_text = final_tr
        elif engine in NLLB_REPOS:
            self.last_models_used = [engine]
            nllb = NLLB200CT2Translator(engine=engine)
            for src_flores, items in pending_by_src.items():
                texts = [it[1] for it in items]
                translated_list = nllb.translate_texts(texts, src_flores=src_flores, tgt_flores=tgt_flores)
                for (seg_idx, src_text, c_key), tr_text in zip(items, translated_list):
                    final_tr = _apply_glossary_post(tr_text, options.glossary, tgt_lang=tgt_norm).strip()
                    updated[seg_idx].translated_text = final_tr
                    cache_rows.append((c_key, engine, src_flores, tgt_flores, src_text, final_tr))
                    done_pending += 1
                    if progress_cb and total_pending:
                        frac = min(0.98, 0.1 + 0.88 * (done_pending / total_pending))
                        progress_cb(
                            "translate",
                            frac,
                            f"กำลังแปลเป็นภาษาไทย {done_pending}/{total_pending} ประโยค ({src_flores} -> {tgt_flores})",
                        )
        elif engine == "ollama":
            self.last_models_used = [f"ollama:{options.ollama_model}"]
            ol = OllamaTranslator(model=options.ollama_model, url=options.ollama_url)
            for src_flores, items in pending_by_src.items():
                texts = [it[1] for it in items]
                translated_list = ol.translate_texts(
                    texts,
                    src_lang=src_flores,
                    tgt_lang=tgt_flores,
                    glossary=options.glossary,
                )
                for (seg_idx, src_text, c_key), tr_text in zip(items, translated_list):
                    final_tr = _apply_glossary_post(tr_text, options.glossary, tgt_lang=tgt_norm).strip()
                    updated[seg_idx].translated_text = final_tr
                    cache_rows.append((c_key, engine, src_flores, tgt_flores, src_text, final_tr))
                    done_pending += 1
                    if progress_cb and total_pending:
                        frac = min(0.98, 0.1 + 0.88 * (done_pending / total_pending))
                        progress_cb("translate", frac, f"แปลด้วย Ollama {done_pending}/{total_pending}")

        if cache_rows:
            self.cache.set_many(cache_rows)

        if progress_cb:
            used_tag = f" · โมเดล: {', '.join(self.last_models_used)}" if self.last_models_used else ""
            progress_cb("translate", 1.0, f"แปลและเกลาภาษาเสร็จสิ้น ({len(updated)} บรรทัด{used_tag})")
        return updated
