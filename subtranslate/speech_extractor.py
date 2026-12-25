"""Offline Speech-to-Text extractor using Faster-Whisper (CTranslate2) + Silero VAD."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Callable

from .languages import normalize_lang_code, to_whisper_lang
from .models import ProcessOptions, SubtitleSegment, WordTiming
from .runtime import detect_ct2_device, is_cuda_runtime_error, mark_cuda_unavailable
from .segmenter import resegment_words

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float, str], None]

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str, str], object] = {}


def has_audio_stream(video_path: str | Path) -> bool:
    """Return True if the media file contains at least one audio stream."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=15)
        return bool(out.strip())
    except Exception:
        return False


VOCAL_ENHANCE_FILTER = (
    "highpass=f=80,lowpass=f=7600,"
    "afftdn=nf=-25,"
    "acompressor=threshold=0.03:ratio=3.0:attack=8:release=180:makeup=1.8,"
    "dynaudnorm=f=150:g=9:p=0.90:m=12.0:t=0.0014:b=1"
)

_WHISPER_HALLUCINATION_RE = re.compile(
    r"^(?:thanks?\s+for\s+watching[.!]?|thank\s+you(?:\s+for\s+watching)?[.!]?|subscribe[.!]?|"
    r"subtitles?\s+by.*|amara\.org|mbc.*|sbs.*|kbs.*|"
    r"คุณ|ขอบคุณ(?:ครับ|ค่ะ|มาก)?|โปรดติดตาม(?:ตอนต่อไป)?|"
    r"字幕.*|谢谢观看|感谢收看|请订阅|ご視聴ありがとうございました|チャンネル登録.*)[\s.!?,。！？]*$",
    re.IGNORECASE,
)


def extract_audio_wav(
    video_path: str | Path,
    output_wav: str | Path,
    vocal_enhance: bool = True,
) -> bool:
    """Extract clean 16kHz mono PCM WAV with noise-gated dynamic vocal boost for quiet/hoarse speech."""
    if vocal_enhance:
        cmd_enh = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-af",
            VOCAL_ENHANCE_FILTER,
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ]
        proc = subprocess.run(cmd_enh, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if proc.returncode == 0 and Path(output_wav).exists() and Path(output_wav).stat().st_size > 100:
            return True
        logger.debug("Vocal-enhance FFmpeg filter fallback to raw PCM: %s", proc.stderr[-250:])

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        logger.warning("Audio extraction failed for %s: %s", video_path, proc.stderr[-300:])
        return False
    return Path(output_wav).exists() and Path(output_wav).stat().st_size > 100


def _load_wav_float32(wav_path: Path):
    """Load 16kHz mono PCM s16le WAV into normalized float32 numpy array."""
    import wave
    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return audio


def _is_boundary_echo(candidate: SubtitleSegment, existing: list[SubtitleSegment]) -> bool:
    """Detect trailing 1-word Whisper boundary echoes (e.g. 'video.' right after '...video subtitle studio.')."""
    cand_clean = re.sub(r"[^\w\u0e00-\u0e7f\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+", " ", candidate.text.lower()).strip()
    if not cand_clean:
        return True
    cand_tokens = cand_clean.split()
    if len(cand_tokens) > 2 or (candidate.end - candidate.start) > 1.35:
        return False

    for seg in existing:
        # Check immediately preceding or overlapping segment within 0.55s
        if -0.25 <= (candidate.start - seg.end) <= 0.55 or (seg.start <= candidate.start <= seg.end):
            prev_clean = re.sub(
                r"[^\w\u0e00-\u0e7f\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+", " ", seg.text.lower()
            ).strip()
            if cand_clean and cand_clean in prev_clean and candidate.confidence < 0.80:
                return True
    return False


def find_energetic_uncovered_gaps(
    segments: list[SubtitleSegment],
    audio_array,
    sample_rate: int = 16000,
    min_gap_sec: float = 1.2,
    min_rms: float = 0.012,
) -> list[tuple[float, float]]:
    """Pinpoint exact unsubtitled human-speech sub-intervals inside gaps using adaptive SNR + Silero VAD."""
    import numpy as np

    total_dur = len(audio_array) / float(sample_rate)
    if total_dur < min_gap_sec:
        return []

    ordered = sorted(segments, key=lambda s: (s.start, s.end))
    raw_gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for seg in ordered:
        if seg.start - cursor >= min_gap_sec:
            raw_gaps.append((cursor, seg.start))
        cursor = max(cursor, seg.end)
    if total_dur - cursor >= min_gap_sec:
        raw_gaps.append((cursor, total_dur))
    if not raw_gaps:
        return []

    # Estimate adaptive ambient noise floor from 20th-percentile 0.2s frame RMS across the clip
    win = max(1, int(0.20 * sample_rate))
    n_frames = len(audio_array) // win
    if n_frames >= 4:
        framed = audio_array[: n_frames * win].reshape(n_frames, win)
        frame_rms = np.sqrt(np.mean(framed * framed, axis=1))
        noise_floor = float(np.percentile(frame_rms, 20))
    else:
        noise_floor = 0.0
    eff_min_rms = max(min_rms, min(0.06, noise_floor * 1.85 + 0.004))

    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
        has_silero = True
    except Exception:
        has_silero = False

    localized: list[tuple[float, float]] = []
    for g_s, g_e in raw_gaps:
        # Leave tiny 0.08s guard margin away from adjacent already-transcribed words
        inner_s = g_s + (0.08 if g_s > 0.0 else 0.0)
        inner_e = g_e - (0.08 if g_e < total_dur else 0.0)
        if inner_e - inner_s < 0.75:
            continue

        i1 = max(0, int(inner_s * sample_rate))
        i2 = min(len(audio_array), int(inner_e * sample_rate))
        sl = audio_array[i1:i2]
        if sl.size < int(0.5 * sample_rate):
            continue

        # Check peak 0.25s window RMS against adaptive noise floor
        w25 = max(1, int(0.25 * sample_rate))
        step = max(1, w25 // 2)
        window_rms = [
            float(np.sqrt(np.mean(sl[p : p + w25] * sl[p : p + w25])))
            for p in range(0, max(1, len(sl) - w25 + 1), step)
        ]
        max_rms = max(window_rms) if window_rms else 0.0
        if max_rms < eff_min_rms:
            continue

        # Use Silero VAD on locally boosted slice to isolate true human speech islands & reject steady hiss/hum
        if has_silero:
            peak = float(np.max(np.abs(sl)))
            boosted = np.clip(sl * min(7.0, 0.85 / max(1e-4, peak)), -1.0, 1.0).astype(np.float32)
            vad_chunks = get_speech_timestamps(
                boosted,
                vad_options=VadOptions(
                    threshold=0.15,
                    neg_threshold=0.09,
                    min_speech_duration_ms=160,
                    min_silence_duration_ms=480,
                    speech_pad_ms=280,
                ),
                sampling_rate=sample_rate,
            )
            for ch in vad_chunks:
                sub_s = max(g_s, inner_s + ch["start"] / float(sample_rate))
                sub_e = min(g_e, inner_s + ch["end"] / float(sample_rate))
                if sub_e - sub_s >= 0.55:
                    if localized and sub_s - localized[-1][1] <= 0.45:
                        localized[-1] = (localized[-1][0], round(sub_e, 3))
                    else:
                        localized.append((round(sub_s, 3), round(sub_e, 3)))
        else:
            localized.append((round(g_s, 3), round(g_e, 3)))

    # Sort by start time cleanly
    return sorted(localized, key=lambda pair: pair[0])


class SpeechExtractor:
    """Extracts word-level timestamped subtitles with vocal boost, quiet-gap rescue, and optional Gemini Audio."""

    def __init__(self, cpu_threads: int | None = None) -> None:
        self.cpu_threads = cpu_threads or max(1, min(8, os.cpu_count() or 4))

    def _get_model(
        self,
        model_size: str,
        compute_type: str | None = None,
        force_cpu: bool = False,
    ):
        model_size = self.resolve_model_size(model_size)
        if force_cpu:
            device, eff_compute = "cpu", "int8"
        else:
            device, auto_compute = detect_ct2_device()
            eff_compute = compute_type or auto_compute
        key = (model_size, device, eff_compute)
        with _MODEL_LOCK:
            if key not in _MODEL_CACHE:
                from faster_whisper import WhisperModel

                logger.info(
                    "Loading Faster-Whisper model '%s' on %s (%s)...",
                    model_size,
                    device,
                    eff_compute,
                )
                try:
                    kwargs: dict[str, object] = {"device": device, "compute_type": eff_compute}
                    if device == "cpu":
                        kwargs["cpu_threads"] = self.cpu_threads
                    _MODEL_CACHE[key] = WhisperModel(model_size, **kwargs)
                except Exception as exc:
                    if device != "cpu":
                        mark_cuda_unavailable(str(exc))
                        cpu_key = (model_size, "cpu", "int8")
                        if cpu_key not in _MODEL_CACHE:
                            _MODEL_CACHE[cpu_key] = WhisperModel(
                                model_size,
                                device="cpu",
                                compute_type="int8",
                                cpu_threads=self.cpu_threads,
                            )
                        return _MODEL_CACHE[cpu_key]
                    raise
            return _MODEL_CACHE[key]

    def preload(self, model_size: str = "base") -> None:
        """Download and initialize the Whisper model ahead of time."""
        self._get_model(model_size)

    def _transcribe_with_fallback(
        self,
        audio_array,
        whisper_lang: str | None,
        model_size: str,
        vad_filter: bool = True,
    ):
        from dataclasses import dataclass
        import numpy as np

        @dataclass
        class _MappedWord:
            word: str
            start: float
            end: float
            probability: float

        @dataclass
        class _MappedSegment:
            start: float
            end: float
            text: str
            words: list[_MappedWord]
            no_speech_prob: float
            avg_logprob: float

        sr = 16000
        orig_dur = len(audio_array) / float(sr)
        spans: list[tuple[float, float, float, float]] | None = None
        decode_audio = audio_array

        if vad_filter:
            try:
                from faster_whisper.vad import VadOptions, get_speech_timestamps

                chunks = get_speech_timestamps(
                    audio_array,
                    vad_options=VadOptions(
                        threshold=0.25,
                        neg_threshold=0.15,
                        min_speech_duration_ms=140,
                        min_silence_duration_ms=520,
                        speech_pad_ms=340,
                    ),
                    sampling_rate=sr,
                )
                if not chunks:
                    return [], None

                # Stitch speech chunks with 0.75s pure digital silence between them
                # (prevents faster-whisper's 0ms butt-splice from bleeding words across long pauses!)
                pad_samples = int(0.75 * sr)
                parts: list[np.ndarray] = []
                spans = []
                cursor = 0
                for ch in chunks:
                    s_i = max(0, int(ch["start"]))
                    e_i = min(len(audio_array), int(ch["end"]))
                    if e_i <= s_i:
                        continue
                    seg_len = e_i - s_i
                    parts.append(audio_array[s_i:e_i])
                    spans.append((cursor / float(sr), (cursor + seg_len) / float(sr), s_i / float(sr), e_i / float(sr)))
                    cursor += seg_len
                    parts.append(np.zeros(pad_samples, dtype=np.float32))
                    cursor += pad_samples

                if not spans:
                    return [], None
                decode_audio = np.concatenate(parts)
            except Exception as exc:
                logger.debug("Custom padded VAD stitcher fallback to built-in VAD: %s", exc)
                spans = None

        device, _ = detect_ct2_device()
        model = self._get_model(model_size)
        beam = 5 if device == "cuda" else 3
        use_builtin_vad = bool(vad_filter and spans is None)
        kwargs: dict[str, object] = dict(
            language=whisper_lang,
            beam_size=beam,
            best_of=beam,
            word_timestamps=True,
            vad_filter=use_builtin_vad,
            no_speech_threshold=0.75,
            log_prob_threshold=-1.35,
            compression_ratio_threshold=2.45,
            condition_on_previous_text=False,
        )
        if use_builtin_vad:
            kwargs["vad_parameters"] = dict(
                threshold=0.25,
                neg_threshold=0.15,
                min_speech_duration_ms=140,
                min_silence_duration_ms=520,
                speech_pad_ms=340,
            )

        try:
            segments_gen, info = model.transcribe(decode_audio, **kwargs)
            raw_list = list(segments_gen)
        except Exception as exc:
            if is_cuda_runtime_error(exc):
                mark_cuda_unavailable(str(exc))
                cpu_model = self._get_model(model_size, force_cpu=True)
                kwargs["beam_size"] = 2
                kwargs["best_of"] = 2
                segments_gen, info = cpu_model.transcribe(decode_audio, **kwargs)
                raw_list = list(segments_gen)
            else:
                raise

        if spans is None:
            return raw_list, info

        def _map_t(t_val: float) -> float:
            assert spans is not None
            for st_s, st_e, or_s, _or_e in spans:
                if t_val <= st_e + 0.375:
                    clamped = max(0.0, min(st_e - st_s, t_val - st_s))
                    return round(min(orig_dur, or_s + clamped), 3)
            return round(min(orig_dur, spans[-1][3]), 3)

        mapped_list: list[_MappedSegment] = []
        for rs in raw_list:
            m_words: list[_MappedWord] = []
            for w in getattr(rs, "words", None) or []:
                ws = _map_t(float(w.start))
                we = max(ws + 0.02, _map_t(float(w.end)))
                m_words.append(
                    _MappedWord(
                        word=w.word or "",
                        start=round(ws, 3),
                        end=round(we, 3),
                        probability=float(getattr(w, "probability", 1.0) or 1.0),
                    )
                )
            ms = m_words[0].start if m_words else _map_t(float(rs.start))
            me = m_words[-1].end if m_words else max(ms + 0.05, _map_t(float(rs.end)))
            mapped_list.append(
                _MappedSegment(
                    start=round(ms, 3),
                    end=round(me, 3),
                    text=rs.text or "",
                    words=m_words,
                    no_speech_prob=float(getattr(rs, "no_speech_prob", 0.0) or 0.0),
                    avg_logprob=float(getattr(rs, "avg_logprob", -0.3) or -0.3),
                )
            )
        return mapped_list, info

    def _rescue_gaps_local_whisper(
        self,
        audio_array,
        gaps: list[tuple[float, float]],
        whisper_lang: str | None,
        detected_lang: str,
        model_size: str,
        options: ProcessOptions,
        existing_segments: list[SubtitleSegment],
        sample_rate: int = 16000,
    ) -> list[SubtitleSegment]:
        """Re-scan localized quiet/hoarse speech islands with vad_filter=False, peak boost & word re-segmentation."""
        import numpy as np

        rescued: list[SubtitleSegment] = []
        # Prioritize up to 12 speech islands (sorted chronologically)
        for g_s, g_e in gaps[:12]:
            pad_s = max(0.0, g_s - 0.12)
            pad_e = min(len(audio_array) / float(sample_rate), g_e + 0.18)
            i1 = int(pad_s * sample_rate)
            i2 = int(pad_e * sample_rate)
            sl = audio_array[i1:i2]
            if sl.size < int(0.45 * sample_rate):
                continue
            peak = float(np.max(np.abs(sl)))
            if peak < 1e-4:
                continue
            boosted = np.clip(sl * min(6.5, 0.88 / peak), -1.0, 1.0).astype(np.float32)
            try:
                raw_segs, _ = self._transcribe_with_fallback(
                    boosted,
                    whisper_lang=whisper_lang,
                    model_size=model_size,
                    vad_filter=False,
                )
            except Exception as exc:
                logger.debug("Local gap rescue failed on %.1f-%.1fs: %s", g_s, g_e, exc)
                continue

            gap_words: list[WordTiming] = []
            gap_fallbacks: list[SubtitleSegment] = []
            for rs in raw_segs:
                txt = (rs.text or "").strip()
                if not txt or len(txt) < 2 or _WHISPER_HALLUCINATION_RE.match(txt):
                    continue
                nsp = float(getattr(rs, "no_speech_prob", 0.0) or 0.0)
                avg_lp = float(getattr(rs, "avg_logprob", -0.5) or -0.5)
                if nsp > 0.80 or (nsp > 0.62 and avg_lp < -1.15):
                    continue
                rs_words = getattr(rs, "words", None) or []
                if rs_words:
                    for w in rs_words:
                        wt = w.word or ""
                        if not wt.strip():
                            continue
                        ws = round(max(g_s, pad_s + float(w.start)), 3)
                        we = round(min(pad_e, max(ws + 0.03, pad_s + float(w.end))), 3)
                        wp = float(getattr(w, "probability", 0.8) or 0.8)
                        gap_words.append(WordTiming(word=wt, start=ws, end=we, probability=round(wp, 3)))
                else:
                    abs_s = round(max(g_s, pad_s + float(rs.start)), 3)
                    abs_e = round(min(g_e, max(abs_s + 0.25, pad_s + float(rs.end))), 3)
                    gap_fallbacks.append(
                        SubtitleSegment(
                            id=1,
                            start=abs_s,
                            end=abs_e,
                            text=txt,
                            source="speech",
                            confidence=round(max(0.35, 1.0 - nsp), 3),
                            detected_lang=detected_lang,
                        )
                    )

            cand_segs: list[SubtitleSegment] = []
            if gap_words:
                cand_segs.extend(
                    resegment_words(
                        gap_words,
                        lang=detected_lang,
                        max_duration=options.max_segment_duration,
                        min_duration=min(0.5, options.min_segment_duration),
                        pause_split=0.45,
                        source="speech",
                    )
                )
            cand_segs.extend(gap_fallbacks)
            for cseg in cand_segs:
                if not _WHISPER_HALLUCINATION_RE.match(cseg.text.strip()) and not _is_boundary_echo(
                    cseg, existing_segments + rescued
                ):
                    rescued.append(cseg)
        return rescued

    @staticmethod
    def resolve_model_size(model_size: str) -> str:
        """Resolve 'auto' to fast 'small' on CUDA GPU and 'base' on CPU (avoids 1.6GB download stall)."""
        if (model_size or "").strip().lower() in ("", "auto"):
            dev, _ = detect_ct2_device()
            return "small" if dev == "cuda" else "base"
        return model_size

    def extract(
        self,
        video_path: str | Path,
        options: ProcessOptions,
        duration: float = 0.0,
        progress_cb: ProgressCallback | None = None,
    ) -> tuple[list[SubtitleSegment], str]:
        """Run vocal-enhanced speech extraction with sensitive VAD, quiet-gap rescue, & optional Gemini Audio."""
        from .segmenter import ensure_non_overlapping
        from .translator import resolve_gemini_api_key

        self.last_models_used: list[str] = []

        if not has_audio_stream(video_path):
            if progress_cb:
                progress_cb("speech", 1.0, "ไม่พบเสียงพูดในวิดีโอ ข้ามขั้นตอนถอดเสียง")
            return [], ""

        eff_whisper = self.resolve_model_size(options.whisper_model)
        enh_tag = " + ขยายเสียงพูดเบา/เสียงแหบ" if options.vocal_enhance else ""
        if progress_cb:
            progress_cb(
                "speech",
                0.05,
                f"กำลังสกัดเสียง{enh_tag} และเตรียมโมเดล ({options.speech_engine} / {eff_whisper})...",
            )

        with tempfile.TemporaryDirectory(prefix="subtrans_audio_") as tmpdir:
            wav_path = Path(tmpdir) / "audio.wav"
            if not extract_audio_wav(video_path, wav_path, vocal_enhance=options.vocal_enhance):
                return [], ""

            audio_array = _load_wav_float32(wav_path)
            if audio_array.size == 0:
                return [], ""

            total_dur = max(0.1, duration or (audio_array.size / 16000.0))
            gemini_key = resolve_gemini_api_key(options.gemini_api_key)

            # Mode 1: Pure Gemini Multimodal Audio (listens directly to enhanced audio — best for hoarse/whispered/BGM)
            if options.speech_engine == "gemini-audio" and gemini_key:
                try:
                    from .audio_gemini import GeminiAudioTranscriber

                    ga = GeminiAudioTranscriber(api_key=gemini_key)
                    segs, det_lang = ga.transcribe_full_audio(
                        wav_path,
                        duration=total_dur,
                        source_lang=options.source_lang,
                        progress_cb=progress_cb,
                    )
                    if segs:
                        self.last_models_used = list(ga.models_used) or ["gemini-audio"]
                        return segs, det_lang
                except Exception as exc:
                    logger.warning("Gemini Audio full transcription failed (%s); falling back to Whisper.", exc)
                    if progress_cb:
                        progress_cb("speech", 0.15, f"สลับใช้ Faster-Whisper สำรองอัตโนมัติ ({exc})...")

            # Mode 2: Enhanced Faster-Whisper (Sensitive VAD + Silero Speech-Island Rescue + optional Gemini Audio Rescue)
            whisper_lang = to_whisper_lang(options.source_lang)
            self.last_models_used = [f"whisper:{eff_whisper}"]

            if progress_cb:
                progress_cb("speech", 0.15, f"กำลังถอดเสียงพูดและจับเวลาคำต่อคำ ({eff_whisper}{enh_tag})...")

            segments_gen, info = self._transcribe_with_fallback(
                audio_array, whisper_lang, eff_whisper, vad_filter=True
            )

            detected_lang = normalize_lang_code(getattr(info, "language", "") or options.source_lang)
            if detected_lang == "auto":
                detected_lang = "en"
            total_dur = max(total_dur, float(getattr(info, "duration", 0.0) or 0.0))

            all_words: list[WordTiming] = []
            fallback_segments: list[SubtitleSegment] = []

            for raw_seg in segments_gen:
                seg_text = (raw_seg.text or "").strip()
                if not seg_text or _WHISPER_HALLUCINATION_RE.match(seg_text):
                    continue
                nsp = float(getattr(raw_seg, "no_speech_prob", 0.0) or 0.0)
                avg_lp = float(getattr(raw_seg, "avg_logprob", -0.3) or -0.3)
                if nsp > 0.85 and avg_lp < -1.1:
                    continue
                seg_words = getattr(raw_seg, "words", None) or []
                if seg_words:
                    for w in seg_words:
                        w_text = w.word or ""
                        if not w_text.strip():
                            continue
                        w_start = max(0.0, float(w.start))
                        w_end = max(w_start + 0.02, float(w.end))
                        w_prob = float(getattr(w, "probability", 1.0) or 1.0)
                        all_words.append(
                            WordTiming(
                                word=w_text,
                                start=round(w_start, 3),
                                end=round(w_end, 3),
                                probability=round(w_prob, 3),
                            )
                        )
                else:
                    fallback_segments.append(
                        SubtitleSegment(
                            id=len(fallback_segments) + 1,
                            start=round(max(0.0, float(raw_seg.start)), 3),
                            end=round(max(float(raw_seg.start) + 0.1, float(raw_seg.end)), 3),
                            text=seg_text,
                            source="speech",
                            detected_lang=detected_lang,
                        )
                    )

                if progress_cb:
                    frac = min(0.74, 0.15 + 0.58 * (float(raw_seg.end) / max(0.1, total_dur)))
                    progress_cb("speech", frac, f"ถอดเสียงแล้วถึง {raw_seg.end:.1f}s / {total_dur:.1f}s")

            if all_words:
                raw_result = resegment_words(
                    all_words,
                    lang=detected_lang,
                    max_duration=options.max_segment_duration,
                    min_duration=options.min_segment_duration,
                    pause_split=0.45,
                    source="speech",
                )
                # Filter any 1-word low-confidence boundary echo cues
                deduped: list[SubtitleSegment] = []
                for cseg in raw_result:
                    if not _WHISPER_HALLUCINATION_RE.match(cseg.text.strip()) and not _is_boundary_echo(cseg, deduped):
                        deduped.append(cseg)
                result = deduped
                if fallback_segments:
                    result = ensure_non_overlapping(
                        result + fallback_segments,
                        min_duration=options.min_segment_duration,
                    )
                else:
                    result = ensure_non_overlapping(result, min_duration=options.min_segment_duration)
            else:
                result = fallback_segments

            # Pass 2 (Local Offline Speech-Island Rescue): catch whispered/hoarse lines primary VAD missed
            energetic_gaps = find_energetic_uncovered_gaps(result, audio_array, min_gap_sec=1.2, min_rms=0.012)
            if energetic_gaps:
                if progress_cb:
                    progress_cb(
                        "speech",
                        0.78,
                        f"พบ {len(energetic_gaps)} ช่วงที่มีเสียงพูดเบา/เสียงแหบ — กำลังเก็บตกคำพูดเพิ่มเติม...",
                    )
                local_rescued = self._rescue_gaps_local_whisper(
                    audio_array,
                    energetic_gaps,
                    whisper_lang=whisper_lang,
                    detected_lang=detected_lang,
                    model_size=eff_whisper,
                    options=options,
                    existing_segments=result,
                )
                if local_rescued:
                    result = ensure_non_overlapping(
                        result + local_rescued,
                        min_duration=min(0.45, options.min_segment_duration),
                        gap=0.03,
                    )

            # Pass 3 (Whisper + Gemini Multimodal Audio Rescue): let Gemini listen directly to any remaining speech islands!
            if options.speech_engine in ("whisper+gemini", "gemini-audio") and gemini_key:
                remaining_gaps = find_energetic_uncovered_gaps(result, audio_array, min_gap_sec=1.2, min_rms=0.010)
                if remaining_gaps:
                    try:
                        from .audio_gemini import GeminiAudioTranscriber

                        ga = GeminiAudioTranscriber(api_key=gemini_key)
                        gem_rescued = ga.rescue_gaps(
                            wav_path,
                            remaining_gaps,
                            source_lang=options.source_lang if options.source_lang != "auto" else detected_lang,
                            progress_cb=progress_cb,
                        )
                        clean_gem = [
                            g for g in gem_rescued if not _is_boundary_echo(g, result)
                        ]
                        if clean_gem:
                            for m in ga.models_used:
                                if m not in self.last_models_used:
                                    self.last_models_used.append(m)
                            result = ensure_non_overlapping(
                                result + clean_gem,
                                min_duration=min(0.45, options.min_segment_duration),
                                gap=0.03,
                            )
                            if progress_cb:
                                progress_cb(
                                    "speech",
                                    0.98,
                                    f"Gemini Audio เก็บตกเสียงเบา/เสียงแหบเพิ่มอีก {len(clean_gem)} ช่วง ({', '.join(ga.models_used)})",
                                )
                    except Exception as exc:
                        logger.debug("Gemini gap rescue skipped: %s", exc)

        if progress_cb:
            progress_cb("speech", 1.0, f"ถอดเสียงพูดเสร็จสิ้น ({len(result)} ช่วงเวลา)")
        return result, detected_lang
