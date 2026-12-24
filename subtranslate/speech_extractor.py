"""Offline Speech-to-Text extractor using Faster-Whisper (CTranslate2) + Silero VAD."""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Callable

from .languages import normalize_lang_code, to_whisper_lang
from .models import ProcessOptions, SubtitleSegment, WordTiming
from .runtime import detect_ct2_device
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


def extract_audio_wav(video_path: str | Path, output_wav: str | Path) -> bool:
    """Extract clean 16kHz mono PCM WAV via FFmpeg for reliable Whisper decoding."""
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


class SpeechExtractor:
    """Extracts word-level timestamped subtitles from video audio tracks offline."""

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
                        logger.warning(
                            "CUDA Whisper init failed (%s); falling back to CPU int8.",
                            exc,
                        )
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

    def _transcribe_with_fallback(self, audio_array, whisper_lang: str | None, model_size: str):
        model = self._get_model(model_size)
        kwargs = dict(
            language=whisper_lang,
            beam_size=5,
            best_of=5,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters=dict(
                min_silence_duration_ms=320,
                speech_pad_ms=120,
            ),
            condition_on_previous_text=False,
        )
        try:
            segments_gen, info = model.transcribe(audio_array, **kwargs)
            return list(segments_gen), info
        except RuntimeError as exc:
            # Handle missing libcudnn / libcublas during lazy CUDA kernel execution
            if "cuda" in str(exc).lower() or "cudnn" in str(exc).lower() or "cublas" in str(exc).lower():
                logger.warning("CUDA Whisper runtime failed (%s); retrying on CPU int8.", exc)
                cpu_model = self._get_model(model_size, force_cpu=True)
                segments_gen, info = cpu_model.transcribe(audio_array, **kwargs)
                return list(segments_gen), info
            raise

    def extract(
        self,
        video_path: str | Path,
        options: ProcessOptions,
        duration: float = 0.0,
        progress_cb: ProgressCallback | None = None,
    ) -> tuple[list[SubtitleSegment], str]:
        """Run VAD + word-timestamp Whisper transcription and re-segment into crisp cues."""
        if not has_audio_stream(video_path):
            if progress_cb:
                progress_cb("speech", 1.0, "ไม่พบเสียงพูดในวิดีโอ ข้ามขั้นตอนถอดเสียง")
            return [], ""

        if progress_cb:
            progress_cb("speech", 0.05, f"กำลังเตรียมไฟล์เสียงและโหลดโมเดลเสียง ({options.whisper_model})...")

        with tempfile.TemporaryDirectory(prefix="subtrans_audio_") as tmpdir:
            wav_path = Path(tmpdir) / "audio.wav"
            if not extract_audio_wav(video_path, wav_path):
                return [], ""

            audio_array = _load_wav_float32(wav_path)
            if audio_array.size == 0:
                return [], ""

            whisper_lang = to_whisper_lang(options.source_lang)

            if progress_cb:
                progress_cb("speech", 0.15, "กำลังถอดเสียงพูดและจับเวลาคำต่อคำ...")

            segments_gen, info = self._transcribe_with_fallback(
                audio_array, whisper_lang, options.whisper_model
            )

            detected_lang = normalize_lang_code(getattr(info, "language", "") or options.source_lang)
            if detected_lang == "auto":
                detected_lang = "en"
            total_dur = max(0.1, duration or float(getattr(info, "duration", 0.0) or 1.0))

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
                    frac = min(0.95, 0.15 + 0.8 * (float(raw_seg.end) / total_dur))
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
            # If any segment lacked word timing, include them cleanly sorted
            if fallback_segments:
                from .segmenter import ensure_non_overlapping

                result = ensure_non_overlapping(
                    result + fallback_segments,
                    min_duration=options.min_segment_duration,
                )
        else:
            result = fallback_segments

        if progress_cb:
            progress_cb("speech", 1.0, f"ถอดเสียงพูดเสร็จสิ้น ({len(result)} ช่วงเวลา)")
        return result, detected_lang
