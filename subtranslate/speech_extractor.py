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
    "highpass=f=75,lowpass=f=7600,"
    "afftdn=nf=-25,"
    "speechnorm=e=12.5:r=0.0005:l=1,"
    "dynaudnorm=f=150:g=15:p=0.90:m=18:s=10"
)

_WHISPER_HALLUCINATION_RE = re.compile(
    r"^(?:thanks?\s+for\s+watching[.!]?|thank\s+you[.!]?|subscribe[.!]?|subtitles?\s+by.*|amara\.org|mbc.*|คุณ|ขอบคุณ(?:ครับ|ค่ะ)?|โปรดติดตาม|字幕.*|谢谢观看|ご視聴ありがとうございました)[\s.!?,。！？]*$",
    re.IGNORECASE,
)


def extract_audio_wav(
    video_path: str | Path,
    output_wav: str | Path,
    vocal_enhance: bool = True,
) -> bool:
    """Extract clean 16kHz mono PCM WAV with dynamic vocal boost for quiet/hoarse speech."""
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
    """Load 16kHz mono PCM s16le WAV into normalized float32 numpy array (bypasses PyAV version mismatches)."""
    import wave
    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return audio


def find_energetic_uncovered_gaps(
    segments: list[SubtitleSegment],
    audio_array,
    sample_rate: int = 16000,
    min_gap_sec: float = 1.6,
    min_rms: float = 0.012,
) -> list[tuple[float, float]]:
    """Find unsubtitled intervals >= min_gap_sec that still contain vocal-level acoustic energy."""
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

    energetic: list[tuple[float, float]] = []
    for g_s, g_e in raw_gaps:
        i1 = max(0, int(g_s * sample_rate))
        i2 = min(len(audio_array), int(g_e * sample_rate))
        if i2 - i1 < int(0.4 * sample_rate):
            continue
        sl = audio_array[i1:i2]
        # Compute peak 0.25s window RMS inside the gap so brief whispered words inside a longer gap trigger rescue
        win = int(0.25 * sample_rate)
        step = max(1, win // 2)
        max_rms = 0.0
        for pos in range(0, max(1, len(sl) - win + 1), step):
            chunk = sl[pos : pos + win]
            rms = float(np.sqrt(np.mean(chunk * chunk)))
            if rms > max_rms:
                max_rms = rms
        if max_rms >= min_rms:
            energetic.append((round(g_s, 3), round(g_e, 3)))
    return energetic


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
        device, _ = detect_ct2_device()
        model = self._get_model(model_size)
        beam = 5 if device == "cuda" else 2
        kwargs: dict[str, object] = dict(
            language=whisper_lang,
            beam_size=beam,
            best_of=beam,
            word_timestamps=True,
            vad_filter=vad_filter,
            no_speech_threshold=0.78,
            log_prob_threshold=-1.5,
            compression_ratio_threshold=2.6,
            condition_on_previous_text=False,
        )
        if vad_filter:
            kwargs["vad_parameters"] = dict(
                threshold=0.22,
                min_speech_duration_ms=120,
                min_silence_duration_ms=480,
                speech_pad_ms=260,
            )
            kwargs["hallucination_silence_threshold"] = 1.5
        try:
            segments_gen, info = model.transcribe(audio_array, **kwargs)
            return list(segments_gen), info
        except Exception as exc:
            # Handle missing libcudnn / libcublas during lazy CUDA kernel execution
            if is_cuda_runtime_error(exc):
                mark_cuda_unavailable(str(exc))
                cpu_model = self._get_model(model_size, force_cpu=True)
                kwargs["beam_size"] = 2
                kwargs["best_of"] = 2
                segments_gen, info = cpu_model.transcribe(audio_array, **kwargs)
                return list(segments_gen), info
            raise

    def _rescue_gaps_local_whisper(
        self,
        audio_array,
        gaps: list[tuple[float, float]],
        whisper_lang: str | None,
        detected_lang: str,
        model_size: str,
        sample_rate: int = 16000,
    ) -> list[SubtitleSegment]:
        """Re-scan energetic quiet/hoarse gaps with vad_filter=False and peak boost locally."""
        import numpy as np

        rescued: list[SubtitleSegment] = []
        # Limit to longest 10 gaps to keep runtime fast
        for g_s, g_e in gaps[:10]:
            pad_s = max(0.0, g_s - 0.15)
            pad_e = min(len(audio_array) / float(sample_rate), g_e + 0.15)
            i1 = int(pad_s * sample_rate)
            i2 = int(pad_e * sample_rate)
            sl = audio_array[i1:i2]
            if sl.size < int(0.4 * sample_rate):
                continue
            peak = float(np.max(np.abs(sl)))
            if peak < 1e-4:
                continue
            boosted = np.clip(sl * min(6.0, 0.88 / peak), -1.0, 1.0).astype(np.float32)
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

            for rs in raw_segs:
                txt = (rs.text or "").strip()
                if not txt or len(txt) < 2:
                    continue
                if _WHISPER_HALLUCINATION_RE.match(txt):
                    continue
                nsp = float(getattr(rs, "no_speech_prob", 0.0) or 0.0)
                if nsp > 0.82:
                    continue
                abs_s = round(max(g_s, pad_s + float(rs.start)), 3)
                abs_e = round(min(g_e, pad_s + float(rs.end)), 3)
                if abs_e - abs_s < 0.20:
                    abs_e = round(min(g_e, abs_s + 0.5), 3)
                rescued.append(
                    SubtitleSegment(
                        id=len(rescued) + 1,
                        start=abs_s,
                        end=abs_e,
                        text=txt,
                        source="speech",
                        confidence=round(max(0.3, 1.0 - nsp), 3),
                        detected_lang=detected_lang,
                    )
                )
        return rescued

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

        if not has_audio_stream(video_path):
            if progress_cb:
                progress_cb("speech", 1.0, "ไม่พบเสียงพูดในวิดีโอ ข้ามขั้นตอนถอดเสียง")
            return [], ""

        enh_tag = " + ขยายเสียงพูดเบา/เสียงแหบ" if options.vocal_enhance else ""
        if progress_cb:
            progress_cb(
                "speech",
                0.05,
                f"กำลังสกัดเสียง{enh_tag} และเตรียมโมเดล ({options.speech_engine} / {options.whisper_model})...",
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
                        return segs, det_lang
                except Exception as exc:
                    logger.warning("Gemini Audio full transcription failed (%s); falling back to Whisper.", exc)
                    if progress_cb:
                        progress_cb("speech", 0.15, f"สลับใช้ Faster-Whisper สำรองอัตโนมัติ ({exc})...")

            # Mode 2: Enhanced Faster-Whisper (Sensitive VAD 0.22 + Quiet-Gap Rescue + optional Gemini Audio Rescue)
            whisper_lang = to_whisper_lang(options.source_lang)

            if progress_cb:
                progress_cb("speech", 0.15, f"กำลังถอดเสียงพูดและจับเวลาคำต่อคำ ({options.whisper_model}{enh_tag})...")

            segments_gen, info = self._transcribe_with_fallback(
                audio_array, whisper_lang, options.whisper_model, vad_filter=True
            )

            detected_lang = normalize_lang_code(getattr(info, "language", "") or options.source_lang)
            if detected_lang == "auto":
                detected_lang = "en"
            total_dur = max(total_dur, float(getattr(info, "duration", 0.0) or 0.0))

            all_words: list[WordTiming] = []
            fallback_segments: list[SubtitleSegment] = []

            for raw_seg in segments_gen:
                seg_text = (raw_seg.text or "").strip()
                if not seg_text:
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
                result = resegment_words(
                    all_words,
                    lang=detected_lang,
                    max_duration=options.max_segment_duration,
                    min_duration=options.min_segment_duration,
                    pause_split=0.45,
                    source="speech",
                )
                if fallback_segments:
                    result = ensure_non_overlapping(
                        result + fallback_segments,
                        min_duration=options.min_segment_duration,
                    )
            else:
                result = fallback_segments

            # Pass 2 (Local Offline Quiet-Gap Rescue): catch whispered/hoarse lines Silero VAD skipped
            energetic_gaps = find_energetic_uncovered_gaps(result, audio_array, min_gap_sec=1.8, min_rms=0.015)
            if energetic_gaps:
                if progress_cb:
                    progress_cb(
                        "speech",
                        0.78,
                        f"พบ {len(energetic_gaps)} ช่วงที่มีเสียงเบา/เสียงแหบ — กำลังเก็บตกคำพูดเพิ่มเติม...",
                    )
                local_rescued = self._rescue_gaps_local_whisper(
                    audio_array,
                    energetic_gaps,
                    whisper_lang=whisper_lang,
                    detected_lang=detected_lang,
                    model_size=options.whisper_model,
                )
                if local_rescued:
                    result = ensure_non_overlapping(
                        result + local_rescued,
                        min_duration=min(0.45, options.min_segment_duration),
                        gap=0.03,
                    )

            # Pass 3 (Whisper + Gemini Multimodal Audio Rescue): let Gemini listen directly to any remaining energetic gaps!
            if options.speech_engine == "whisper+gemini" and gemini_key:
                remaining_gaps = find_energetic_uncovered_gaps(result, audio_array, min_gap_sec=1.6, min_rms=0.012)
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
                        if gem_rescued:
                            result = ensure_non_overlapping(
                                result + gem_rescued,
                                min_duration=min(0.45, options.min_segment_duration),
                                gap=0.03,
                            )
                            if progress_cb:
                                progress_cb(
                                    "speech",
                                    0.98,
                                    f"Gemini Audio เก็บตกเสียงเบา/เสียงแหบเพิ่มอีก {len(gem_rescued)} ช่วง ({', '.join(ga.models_used)})",
                                )
                    except Exception as exc:
                        logger.debug("Gemini gap rescue skipped: %s", exc)

        if progress_cb:
            progress_cb("speech", 1.0, f"ถอดเสียงพูดเสร็จสิ้น ({len(result)} ช่วงเวลา)")
        return result, detected_lang
