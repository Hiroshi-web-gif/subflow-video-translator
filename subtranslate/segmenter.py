"""Precision timestamp utilities, speech word re-segmentation, and OCR flicker merging."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from .languages import CJK_OR_NO_SPACE_LANGS
from .models import SubtitleSegment, WordTiming

STRONG_PUNCT = set(".?!。？！")
CLAUSE_PUNCT = set(",;:，、；：—–")


def format_srt_time(seconds: float) -> str:
    """Format seconds as SRT timestamp HH:MM:SS,mmm."""
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def format_vtt_time(seconds: float) -> str:
    """Format seconds as WebVTT timestamp HH:MM:SS.mmm."""
    return format_srt_time(seconds).replace(",", ".")


def format_ass_time(seconds: float) -> str:
    """Format seconds as ASS timestamp H:MM:SS.cc (centiseconds)."""
    total_cs = max(0, int(round(seconds * 100)))
    hours, rem = divmod(total_cs, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours:d}:{minutes:02d}:{secs:02d}.{cs:02d}"


def parse_timestamp(value: str | float | int) -> float:
    """Parse numeric seconds or HH:MM:SS(.|,)mmm into float seconds."""
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    raw = str(value).strip()
    if not raw:
        return 0.0
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    norm = raw.replace(",", ".")
    parts = norm.split(":")
    if len(parts) == 3:
        h, m, s = float(parts[0]), float(parts[1]), float(parts[2])
        return max(0.0, h * 3600.0 + m * 60.0 + s)
    if len(parts) == 2:
        m, s = float(parts[0]), float(parts[1])
        return max(0.0, m * 60.0 + s)
    raise ValueError(f"Unrecognized timestamp format: {value!r}")


def _join_words(words: list[WordTiming], no_space: bool) -> str:
    if not words:
        return ""
    if no_space:
        parts: list[str] = []
        for w in words:
            raw = w.word
            tok = raw.strip()
            if not tok:
                continue
            has_leading_space = raw != raw.lstrip()
            adjacent_ascii = (
                bool(parts)
                and parts[-1][-1].isascii()
                and parts[-1][-1].isalnum()
                and tok[0].isascii()
                and tok[0].isalnum()
            )
            if parts and (has_leading_space or adjacent_ascii):
                parts.append(" " + tok)
            else:
                parts.append(tok)
        text = "".join(parts)
    else:
        chunks: list[str] = []
        for w in words:
            tok = w.word
            if not tok:
                continue
            if not chunks:
                chunks.append(tok.strip())
            elif tok.startswith(" "):
                chunks.append(tok)
            else:
                # Faster-whisper typically prefixes space-separated words with leading space.
                # Attach bare punctuation directly; otherwise insert a space.
                stripped = tok.strip()
                if stripped and stripped[0] in ".,?!:;)]}'\"%":
                    chunks.append(stripped)
                else:
                    chunks.append(" " + stripped)
        text = "".join(chunks)
    return re.sub(r"\s+", " ", text).strip()


def _normalize_text_for_match(text: str) -> str:
    t = text.strip().lower()
    t = re.sub(r"[\s\u3000]+", "", t)
    t = re.sub(r"[.,!?;:'\"`~^*_+=\-–—।|·•()\[\]{}<>《》「」『』，。！？；：、]", "", t)
    return t


def resegment_words(
    words: list[WordTiming],
    lang: str = "en",
    max_duration: float = 5.5,
    min_duration: float = 0.65,
    pause_split: float = 0.45,
    max_chars: int | None = None,
    source: str = "speech",
    start_id: int = 1,
) -> list[SubtitleSegment]:
    """Group word-level timestamps into crisp, non-overlapping subtitle cues."""
    valid_words = [w for w in words if w.word and w.word.strip()]
    if not valid_words:
        return []

    base_lang = (lang or "en").lower().split("-")[0]
    no_space = base_lang in CJK_OR_NO_SPACE_LANGS
    char_limit = max_chars if max_chars is not None else (28 if no_space else 52)

    groups: list[list[WordTiming]] = []
    cur: list[WordTiming] = []

    for idx, w in enumerate(valid_words):
        if not cur:
            cur.append(w)
            continue

        prev = cur[-1]
        gap = max(0.0, w.start - prev.end)
        projected_text = _join_words(cur + [w], no_space)
        projected_dur = w.end - cur[0].start
        prev_stripped = prev.word.strip()
        prev_last_char = prev_stripped[-1] if prev_stripped else ""

        should_split = False
        if gap >= pause_split:
            should_split = True
        elif prev_last_char in STRONG_PUNCT:
            should_split = True
        elif prev_last_char in CLAUSE_PUNCT and (
            len(_join_words(cur, no_space)) >= int(char_limit * 0.55) or gap >= 0.25
        ):
            should_split = True
        elif projected_dur > max_duration and len(cur) >= 1:
            should_split = True
        elif len(projected_text) > char_limit and len(cur) >= 1:
            should_split = True

        if should_split:
            groups.append(cur)
            cur = [w]
        else:
            cur.append(w)

    if cur:
        groups.append(cur)

    segments: list[SubtitleSegment] = []
    for i, grp in enumerate(groups):
        text = _join_words(grp, no_space)
        if not text:
            continue
        start = max(0.0, float(grp[0].start))
        end = max(start + 0.1, float(grp[-1].end))
        probs = [w.probability for w in grp if w.probability is not None]
        conf = round(sum(probs) / len(probs), 3) if probs else 1.0
        segments.append(
            SubtitleSegment(
                id=start_id + len(segments),
                start=round(start, 3),
                end=round(end, 3),
                text=text,
                source=source,  # type: ignore[arg-type]
                confidence=conf,
                detected_lang=lang or "",
                words=grp,
            )
        )

    return ensure_non_overlapping(segments, min_duration=min_duration, gap=0.04)


def ensure_non_overlapping(
    segments: list[SubtitleSegment],
    min_duration: float = 0.65,
    gap: float = 0.04,
) -> list[SubtitleSegment]:
    """Ensure sequential segment IDs, minimum readable duration, and zero overlaps."""
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: (s.start, s.end))
    result: list[SubtitleSegment] = []

    for i, seg in enumerate(ordered):
        start = max(0.0, round(seg.start, 3))
        end = max(start + 0.1, round(seg.end, 3))
        next_start = ordered[i + 1].start if i + 1 < len(ordered) else None

        # Extend very short cues up to min_duration if space allows before next cue
        if end - start < min_duration:
            target_end = start + min_duration
            if next_start is not None:
                max_allowed = max(start + 0.1, next_start - gap)
                end = min(target_end, max_allowed)
            else:
                end = target_end

        # Clamp if current segment overlaps next segment
        if next_start is not None and end > next_start - gap:
            clamped = next_start - gap
            if clamped > start + 0.08:
                end = clamped
            else:
                # Tightly packed cues: split boundary at midpoint
                end = max(start + 0.05, next_start - 0.005)

        if result and start < result[-1].end + 0.001:
            start = result[-1].end + 0.005
            if end <= start:
                end = start + 0.05

        seg_copy = seg.model_copy(
            update={
                "id": len(result) + 1,
                "start": round(start, 3),
                "end": round(end, 3),
            }
        )
        result.append(seg_copy)
    return result


def shift_segments(segments: list[SubtitleSegment], offset_ms: float) -> list[SubtitleSegment]:
    """Shift all segment timestamps by offset_ms (positive = later, negative = earlier)."""
    delta = offset_ms / 1000.0
    shifted: list[SubtitleSegment] = []
    for i, seg in enumerate(segments):
        new_start = max(0.0, seg.start + delta)
        new_end = max(new_start + 0.05, seg.end + delta)
        shifted_words = [
            w.model_copy(
                update={
                    "start": round(max(0.0, w.start + delta), 3),
                    "end": round(max(0.0, w.end + delta), 3),
                }
            )
            for w in seg.words
        ]
        shifted.append(
            seg.model_copy(
                update={
                    "id": i + 1,
                    "start": round(new_start, 3),
                    "end": round(new_end, 3),
                    "words": shifted_words,
                }
            )
        )
    return shifted


@dataclass
class RawOCRWindow:
    """Raw subtitle observation covering [start, end] from hardsub frame scanning."""

    start: float
    end: float
    text: str
    confidence: float
    detected_lang: str = ""


def merge_adjacent_similar_ocr(
    raw_windows: list[RawOCRWindow],
    similarity_threshold: float = 0.80,
    min_duration: float = 0.20,
    max_gap: float = 0.28,
) -> list[SubtitleSegment]:
    """Merge consecutive noisy/fading OCR windows belonging to the same subtitle line."""
    cleaned = [w for w in raw_windows if w.text and w.text.strip()]
    if not cleaned:
        return []

    clusters: list[list[RawOCRWindow]] = [[cleaned[0]]]
    for win in cleaned[1:]:
        prev_cluster = clusters[-1]
        rep = max(prev_cluster, key=lambda x: (len(x.text.strip()), x.confidence))
        gap = win.start - prev_cluster[-1].end

        norm_a = _normalize_text_for_match(rep.text)
        norm_b = _normalize_text_for_match(win.text)

        same = False
        if gap <= max_gap:
            if norm_a == norm_b and norm_a:
                same = True
            elif norm_a and norm_b:
                sim = difflib.SequenceMatcher(None, norm_a, norm_b).ratio()
                # Also handle fade-in substring (e.g., partial 1-frame prefix/suffix)
                is_sub = (
                    (len(norm_a) >= 2 and norm_a in norm_b)
                    or (len(norm_b) >= 2 and norm_b in norm_a)
                ) and min(len(norm_a), len(norm_b)) / max(len(norm_a), len(norm_b)) >= 0.6
                if sim >= similarity_threshold or is_sub:
                    same = True

        if same:
            prev_cluster.append(win)
        else:
            clusters.append([win])

    segments: list[SubtitleSegment] = []
    for cluster in clusters:
        start = cluster[0].start
        end = cluster[-1].end
        duration = end - start

        # Pick the best text weighted by total occurrence duration * confidence
        score_by_text: dict[str, float] = {}
        conf_by_text: dict[str, list[float]] = {}
        lang_by_text: dict[str, str] = {}
        for item in cluster:
            txt = re.sub(r"\s+", " ", item.text).strip()
            dur = max(0.05, item.end - item.start)
            score_by_text[txt] = score_by_text.get(txt, 0.0) + dur * max(0.2, item.confidence)
            conf_by_text.setdefault(txt, []).append(item.confidence)
            if item.detected_lang:
                lang_by_text[txt] = item.detected_lang

        best_text = max(score_by_text.items(), key=lambda kv: kv[1])[0]
        avg_conf = round(sum(conf_by_text[best_text]) / len(conf_by_text[best_text]), 3)

        # Discard brief flash artifacts (e.g. scene cut edges or single-character flicker)
        norm_len = len(_normalize_text_for_match(best_text))
        if duration < min_duration and (norm_len < 2 or avg_conf < 0.72):
            continue
        if norm_len == 0:
            continue

        segments.append(
            SubtitleSegment(
                id=len(segments) + 1,
                start=round(max(0.0, start), 3),
                end=round(max(start + 0.05, end), 3),
                text=best_text,
                source="ocr",
                confidence=avg_conf,
                detected_lang=lang_by_text.get(best_text, ""),
            )
        )

    return ensure_non_overlapping(segments, min_duration=min_duration, gap=0.02)
