"""Hybrid extractor fusing Speech-to-Text dialogue with non-overlapping Hardsub OCR captions."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from .models import ProcessOptions, SubtitleSegment
from .ocr_extractor import HardsubOCRExtractor
from .segmenter import ensure_non_overlapping
from .speech_extractor import SpeechExtractor, has_audio_stream

ProgressCallback = Callable[[str, float, str], None]


def _overlap_ratio(a: SubtitleSegment, b: SubtitleSegment) -> float:
    inter = min(a.end, b.end) - max(a.start, b.start)
    if inter <= 0:
        return 0.0
    min_dur = max(0.05, min(a.end - a.start, b.end - b.start))
    return inter / min_dur


class HybridExtractor:
    """Combines Whisper speech timestamps with unique on-screen OCR captions."""

    def __init__(self) -> None:
        self.speech = SpeechExtractor()
        self.ocr = HardsubOCRExtractor()
        self.last_speech_models_used: list[str] = []

    def extract(
        self,
        video_path: str | Path,
        options: ProcessOptions,
        duration: float = 0.0,
        progress_cb: ProgressCallback | None = None,
    ) -> tuple[list[SubtitleSegment], str]:
        speech_segs: list[SubtitleSegment] = []
        speech_lang = ""
        self.last_speech_models_used = []
        audio_present = has_audio_stream(video_path)

        if audio_present:
            def _sp_cb(stage: str, frac: float, msg: str) -> None:
                if progress_cb:
                    progress_cb("speech", frac * 0.5, msg)

            speech_segs, speech_lang = self.speech.extract(
                video_path, options, duration=duration, progress_cb=_sp_cb
            )
            self.last_speech_models_used = list(getattr(self.speech, "last_models_used", []))

        def _ocr_cb(stage: str, frac: float, msg: str) -> None:
            if progress_cb:
                base = 0.5 if audio_present else 0.0
                scale = 0.5 if audio_present else 1.0
                progress_cb("ocr", base + frac * scale, msg)

        # When speech segments exist, only scan OCR inside non-speech gaps!
        # Any OCR cue overlapping speech >= 30% would be discarded below anyway,
        # so skipping speech-covered timestamps cuts Hybrid OCR runtime by 60-90%.
        skip_ranges: list[tuple[float, float]] = []
        if speech_segs:
            for s_seg in speech_segs:
                s_in = round(s_seg.start + 0.15, 3)
                e_in = round(s_seg.end - 0.15, 3)
                if e_in > s_in:
                    skip_ranges.append((s_in, e_in))

        ocr_segs, ocr_lang = self.ocr.extract(
            video_path,
            options,
            progress_cb=_ocr_cb,
            skip_ranges=skip_ranges if skip_ranges else None,
        )

        if not speech_segs:
            return ocr_segs, ocr_lang or speech_lang
        if not ocr_segs:
            return speech_segs, speech_lang

        # Keep speech segments as backbone; add OCR segments that don't strongly overlap speech
        # (e.g., silent title cards, narrative captions, on-screen messages).
        merged: list[SubtitleSegment] = list(speech_segs)
        added_ocr = 0
        for o_seg in ocr_segs:
            max_ov = max((_overlap_ratio(o_seg, s_seg) for s_seg in speech_segs), default=0.0)
            if max_ov < 0.30:
                merged.append(o_seg.model_copy(update={"source": "ocr"}))
                added_ocr += 1

        final_segs = ensure_non_overlapping(
            merged, min_duration=options.min_segment_duration, gap=0.03
        )
        dominant_lang = speech_lang or ocr_lang
        if progress_cb:
            progress_cb(
                "hybrid",
                1.0,
                f"ผสานเสียง ({len(speech_segs)}) + ซับภาพเพิ่มเติม ({added_ocr}) สำเร็จ รวม {len(final_segs)} ช่วง",
            )
        return final_segs, dominant_lang
