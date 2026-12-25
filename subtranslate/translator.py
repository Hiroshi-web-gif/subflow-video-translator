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


def _apply_glossary_post(text: str, glossary: dict[str, str]) -> str:
    """Replace any preserved untranslated glossary terms in target output."""
    out = text
    for src_term, tgt_term in sorted(glossary.items(), key=lambda kv: -len(kv[0])):
        s = src_term.strip()
        t = tgt_term.strip()
        if not s or not t:
            continue
        pattern = re.compile(re.escape(s), re.IGNORECASE)
        out = pattern.sub(t, out)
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
    """Return whether a Gemini API key is configured in the environment or request."""
    has_key = bool(resolve_gemini_api_key(explicit_key))
    return {
        "available": has_key,
        "default_model": "gemini-3.5-flash-lite",
        "free_tier_rpd": 500,
        "free_tier_rpm": 15,
    }


def _extract_json_object(raw_text: str) -> dict[str, object]:
    """Robustly parse JSON object even if wrapped in markdown fences."""
    cleaned = (raw_text or "").strip()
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
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
    raise ValueError(f"Could not parse JSON translation response: {cleaned[:200]!r}")


class GeminiFlashLiteTranslator:
    """Ultra-fast Free Tier Gemini 3.5 Flash-Lite translator (batches 80+ cues per call to preserve RPM/RPD)."""

    OPENAI_COMPAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    NATIVE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        api_key: str = "",
    ) -> None:
        self.model = (model or "gemini-3.5-flash-lite").strip()
        if self.model.startswith("models/"):
            self.model = self.model.split("/", 1)[1]
        self.api_key = resolve_gemini_api_key(api_key)
        if not self.api_key:
            raise ValueError(
                "ไม่พบ GEMINI_API_KEY สำหรับ Gemini 3.5 Flash-Lite (รับคีย์ฟรีได้ที่ https://aistudio.google.com/apikey)"
            )

    def _call_native_rest(self, system_prompt: str, user_json: str) -> dict[str, object]:
        url = f"{self.NATIVE_BASE_URL}/{self.model}:generateContent"
        payload: dict[str, object] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_json}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingLevel": "MINIMAL"},
            },
        }
        resp = httpx.post(
            url,
            headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
            json=payload,
            timeout=90.0,
        )
        if resp.status_code == 400 and "thinking" in resp.text.lower():
            # Fallback if model alias doesn't accept thinkingLevel enum
            payload["generationConfig"] = {"responseMimeType": "application/json"}
            resp = httpx.post(
                url,
                headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                json=payload,
                timeout=90.0,
            )
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {data}")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text_chunks = [p.get("text", "") for p in parts if not p.get("thought") and p.get("text")]
        if not text_chunks and parts:
            text_chunks = [parts[-1].get("text", "")]
        return _extract_json_object("\n".join(text_chunks))

    def _call_openai_compat_bearer(self, system_prompt: str, user_json: str) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": self.model,
            "reasoning_effort": "low",
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_json},
            ],
        }
        resp = httpx.post(
            self.OPENAI_COMPAT_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=90.0,
        )
        if resp.status_code == 400 and "reasoning_effort" in resp.text.lower():
            payload.pop("reasoning_effort", None)
            resp = httpx.post(
                self.OPENAI_COMPAT_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=90.0,
            )
        resp.raise_for_status()
        data = resp.json()
        content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "{}")
        return _extract_json_object(content)

    def _request_chunk(self, system_prompt: str, user_json: str) -> dict[str, object]:
        import time

        # Standard AI Studio API keys start with "AIza"; OAuth / proxy tokens use Bearer
        prefer_native = self.api_key.startswith("AIza")
        last_exc: Exception | None = None

        for attempt in range(3):
            try:
                if prefer_native:
                    try:
                        return self._call_native_rest(system_prompt, user_json)
                    except httpx.HTTPStatusError as exc:
                        if exc.response.status_code in (400, 401, 403):
                            return self._call_openai_compat_bearer(system_prompt, user_json)
                        raise
                else:
                    try:
                        return self._call_openai_compat_bearer(system_prompt, user_json)
                    except httpx.HTTPStatusError as exc:
                        if exc.response.status_code in (400, 401, 403):
                            return self._call_native_rest(system_prompt, user_json)
                        raise
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if exc.response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    wait_s = 4.2 * (attempt + 1)
                    logger.warning(
                        "Gemini %s HTTP %s; waiting %.1fs to stay within Free Tier RPM...",
                        self.model,
                        exc.response.status_code,
                        wait_s,
                    )
                    time.sleep(wait_s)
                    continue
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"Gemini translation failed: {last_exc}")

    def translate_texts(
        self,
        texts: list[str],
        src_lang: str,
        tgt_lang: str,
        glossary: dict[str, str] | None = None,
        batch_size: int = 80,
    ) -> list[str]:
        import time

        if not texts:
            return []

        glossary_hint = ""
        if glossary:
            pairs = ", ".join(f"{k} => {v}" for k, v in glossary.items())
            glossary_hint = f" Use this exact glossary for terminology/names: {pairs}."

        tgt_desc = "natural, conversational spoken Thai (ภาษาไทยสำหรับซับไตเติลวิดีโอ อ่านลื่นเป็นธรรมชาติ กระชับตรงจังหวะพูด)" if tgt_lang in ("th", "tha_Thai") else tgt_lang
        system_prompt = (
            f"You are an expert video subtitle translator. Translate every subtitle line into {tgt_desc}. "
            "Keep full story context across consecutive lines so pronouns, gender particles, and tone stay consistent. "
            "Do NOT merge or skip any IDs. Return ONLY a valid JSON object of the form "
            '{"items": [{"id": 0, "translation": "..."}]}.' + glossary_hint
        )

        results: list[str] = []
        total_chunks = (len(texts) + batch_size - 1) // batch_size
        for chunk_idx, start in enumerate(range(0, len(texts), batch_size)):
            if chunk_idx > 0 and total_chunks > 1:
                # Pace multi-batch videos gently (~4.1s) so 15 RPM Free Tier never hits 429
                time.sleep(4.1)
            chunk = texts[start : start + batch_size]
            payload_obj = {
                "source_language": src_lang,
                "target_language": tgt_lang,
                "items": [{"id": idx, "text": t} for idx, t in enumerate(chunk)],
            }
            parsed = self._request_chunk(system_prompt, json.dumps(payload_obj, ensure_ascii=False))
            mapping: dict[int, str] = {}
            for item in parsed.get("items", []):  # type: ignore[union-attr]
                if isinstance(item, dict) and "id" in item and "translation" in item:
                    try:
                        mapping[int(item["id"])] = str(item["translation"]).strip()
                    except (TypeError, ValueError):
                        pass
            for idx, orig in enumerate(chunk):
                results.append(mapping.get(idx, orig))
        return results


def check_ollama_available(ollama_url: str = "http://localhost:11434") -> dict[str, object]:
    """Check if a local Ollama daemon is running and list available local models."""
    try:
        resp = httpx.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=1.5)
        if resp.status_code == 200:
            data = resp.json()
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            return {"available": True, "models": models}
    except Exception:
        pass
    return {"available": False, "models": []}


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
            content = resp.json().get("message", {}).get("content", "{}")
            parsed = json.loads(content)
            mapping = {
                int(item["id"]): str(item["translation"]).strip()
                for item in parsed.get("items", [])
                if "id" in item and "translation" in item
            }
            for idx, orig in enumerate(chunk):
                results.append(mapping.get(idx, orig))
        return results


class SubtitleTranslator:
    """Unified translator supporting Gemini 3.5 Flash-Lite (Free Tier), NLLB-200 CT2, Ollama, caching, & glossary."""

    def __init__(self, cache: TranslationCache | None = None) -> None:
        self.cache = cache or TranslationCache()

    def translate_segments(
        self,
        segments: list[SubtitleSegment],
        options: ProcessOptions,
        progress_cb: ProgressCallback | None = None,
        use_cache: bool = True,
    ) -> list[SubtitleSegment]:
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
        if engine == "gemini-3.5-flash-lite":
            model_id = (options.gemini_model or "gemini-3.5-flash-lite").strip()
        elif engine == "ollama":
            model_id = options.ollama_model
        else:
            model_id = NLLB_REPOS[engine]

        if progress_cb:
            progress_cb("translate", 0.05, f"กำลังเตรียมโมเดลแปลภาษา ({engine})...")

        # Resolve source language per segment and check SQLite cache
        pending_by_src: dict[str, list[tuple[int, str, str]]] = {}
        pending_ordered: list[tuple[int, str, str, str]] = []
        updated = [seg.model_copy() for seg in segments]
        cache_rows: list[tuple[str, str, str, str, str, str]] = []

        for idx, seg in enumerate(updated):
            src_text = seg.text.strip()
            if not src_text:
                seg.translated_text = ""
                continue

            # Prefer explicit user source_lang; else per-segment detected language
            if normalize_lang_code(options.source_lang) != "auto":
                seg_lang = normalize_lang_code(options.source_lang)
            else:
                seg_lang = detect_text_language(src_text, hint=seg.detected_lang or "auto")
            seg.detected_lang = seg_lang
            src_flores = to_flores_code(seg_lang, sample_text=src_text)

            if src_flores == tgt_flores:
                seg.translated_text = _apply_glossary_post(src_text, options.glossary)
                continue

            c_key = self.cache.make_key(engine, model_id, src_flores, tgt_flores, src_text, g_hash)
            if use_cache:
                cached = self.cache.get(c_key)
                if cached is not None:
                    seg.translated_text = cached
                    continue

            pending_by_src.setdefault(src_flores, []).append((idx, src_text, c_key))
            pending_ordered.append((idx, src_text, c_key, src_flores))

        total_pending = len(pending_ordered)
        done_pending = 0

        if engine == "gemini-3.5-flash-lite" and total_pending > 0:
            try:
                gem = GeminiFlashLiteTranslator(
                    model=model_id,
                    api_key=options.gemini_api_key,
                )
                if progress_cb:
                    progress_cb(
                        "translate",
                        0.20,
                        f"กำลังแปลด้วย Gemini 3.5 Flash-Lite รวดเดียว {total_pending} ประโยค (ประหยัดโควต้าสูงสุด)...",
                    )
                # Send all chronological lines together (even mixed languages!) in 1 batch call
                texts_all = [it[1] for it in pending_ordered]
                src_summary = ",".join(sorted({it[3] for it in pending_ordered}))
                translated_all = gem.translate_texts(
                    texts_all,
                    src_lang=src_summary,
                    tgt_lang=tgt_norm,
                    glossary=options.glossary,
                )
                for (seg_idx, src_text, c_key, src_flores), tr_text in zip(pending_ordered, translated_all):
                    final_tr = _apply_glossary_post(tr_text, options.glossary).strip()
                    updated[seg_idx].translated_text = final_tr
                    cache_rows.append((c_key, engine, src_flores, tgt_flores, src_text, final_tr))
            except Exception as exc:
                # Zero-downtime safety net: if API key is missing or daily Free Tier quota is exhausted,
                # automatically fall back to local offline NLLB-200 600M so translation never fails!
                logger.warning(
                    "Gemini 3.5 Flash-Lite unavailable or quota reached (%s); falling back to offline NLLB-200 600M.",
                    exc,
                )
                if progress_cb:
                    progress_cb(
                        "translate",
                        0.25,
                        f"สลับใช้โมเดลออฟไลน์สำรองอัตโนมัติ (NLLB-200) เนื่องจาก: {exc}",
                    )
                nllb = NLLB200CT2Translator(engine="nllb-600m")
                for src_flores, items in pending_by_src.items():
                    texts = [it[1] for it in items]
                    translated_list = nllb.translate_texts(texts, src_flores=src_flores, tgt_flores=tgt_flores)
                    for (seg_idx, src_text, _), tr_text in zip(items, translated_list):
                        final_tr = _apply_glossary_post(tr_text, options.glossary).strip()
                        updated[seg_idx].translated_text = final_tr
        elif engine in NLLB_REPOS:
            nllb = NLLB200CT2Translator(engine=engine)
            for src_flores, items in pending_by_src.items():
                texts = [it[1] for it in items]
                translated_list = nllb.translate_texts(texts, src_flores=src_flores, tgt_flores=tgt_flores)
                for (seg_idx, src_text, c_key), tr_text in zip(items, translated_list):
                    final_tr = _apply_glossary_post(tr_text, options.glossary).strip()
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
                    final_tr = _apply_glossary_post(tr_text, options.glossary).strip()
                    updated[seg_idx].translated_text = final_tr
                    cache_rows.append((c_key, engine, src_flores, tgt_flores, src_text, final_tr))
                    done_pending += 1
                    if progress_cb and total_pending:
                        frac = min(0.98, 0.1 + 0.88 * (done_pending / total_pending))
                        progress_cb("translate", frac, f"แปลด้วย Ollama {done_pending}/{total_pending}")

        if cache_rows:
            self.cache.set_many(cache_rows)

        if progress_cb:
            progress_cb("translate", 1.0, f"แปลภาษาเสร็จสิ้น ({len(updated)} บรรทัด)")
        return updated
