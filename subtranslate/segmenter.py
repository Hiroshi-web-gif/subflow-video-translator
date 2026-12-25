"""Precision timestamp utilities, speech word re-segmentation, and OCR flicker merging."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
import unicodedata

from .languages import CJK_OR_NO_SPACE_LANGS
from .models import SubtitleSegment, WordTiming

STRONG_PUNCT = set(".?!。？！")
CLAUSE_PUNCT = set(",;:，、；：—–")

# Thai characters that CANNOT start a new line (combining marks, trailing vowels, tonal/karan marks, signos)
_THAI_NO_BREAK_BEFORE = set(
    "\u0e2f\u0e30\u0e31\u0e32\u0e33\u0e34\u0e35\u0e36\u0e37\u0e38\u0e39\u0e3a"
    "\u0e45\u0e46\u0e47\u0e48\u0e49\u0e4a\u0e4b\u0e4c\u0e4d\u0e4e"
    ".,!?;:)]}”’»、。，！？；：％%"
)
# Thai leading vowels & opening brackets that CANNOT end a line
_THAI_NO_BREAK_AFTER = set("\u0e40\u0e41\u0e42\u0e43\u0e44([{“‘«")

# Common Thai clause/phrase boundary starters for natural subtitle line breaks
_THAI_CLAUSE_STARTERS = (
    "ทั้งที่",
    "ตั้งแต่",
    "เพราะว่า",
    "เพื่อที่จะ",
    "ไม่อย่างนั้น",
    "ในเมื่อ",
    "หลังจาก",
    "ก่อนที่",
    "ตอนที่",
    "เวลาที่",
    "เพราะ",
    "แต่ว่า",
    "หรือว่า",
    "เหมือนกับ",
    "เกี่ยวกับ",
    "สำหรับ",
    "จนกว่า",
    "แม้ว่า",
    "ถ้าหาก",
    "และ",
    "แต่",
    "หรือ",
    "เพื่อ",
    "เมื่อ",
    "ถ้า",
    "จน",
    "โดย",
    "จาก",
    "กับ",
    "ของ",
    "ใน",
    "ให้",
    "ว่า",
    "ซึ่ง",
)


def visual_text_len(text: str) -> int:
    """Count horizontal base characters (ignoring zero-width Thai/Unicode combining marks)."""
    count = 0
    for ch in text or "":
        if unicodedata.combining(ch) or ("\u0e34" <= ch <= "\u0e3a") or ("\u0e47" <= ch <= "\u0e4e") or ch == "\u0e31":
            continue
        count += 1
    return count


def _is_safe_break_index(text: str, idx: int) -> bool:
    """Return True if splitting `text[:idx]` and `text[idx:]` does not tear apart a Thai syllable or ASCII word."""
    n = len(text)
    if idx <= 0 or idx >= n:
        return False
    prev_ch = text[idx - 1]
    curr_ch = text[idx]

    if prev_ch == " " or curr_ch == " ":
        return True
    if curr_ch in _THAI_NO_BREAK_BEFORE or unicodedata.combining(curr_ch):
        return False
    if prev_ch in _THAI_NO_BREAK_AFTER:
        return False

    # Never split inside an ASCII word/number
    if prev_ch.isascii() and curr_ch.isascii() and prev_ch.isalnum() and curr_ch.isalnum():
        return False

    # Never split right before a consonant carrying Thanthakhat/Karan (e.g. ตร์, น์, ษ์)
    look = idx + 1
    while look < n and (("\u0e34" <= text[look] <= "\u0e3a") or ("\u0e48" <= text[look] <= "\u0e4b")):
        look += 1
    if look < n and text[look] == "\u0e4c":
        return False

    # Never split right before the mandatory final consonant of Mai Han-Akat (ั) or Mai Tai Khu (็), e.g. กัน, เป็น, เด็ก
    back = idx - 1
    while back >= 0 and ("\u0e48" <= text[back] <= "\u0e4b"):
        back -= 1
    if back >= 0 and text[back] in ("\u0e31", "\u0e47"):
        return False

    return True


def _wrap_single_paragraph(line: str, max_visual_chars: int) -> list[str]:
    clean = re.sub(r"[ \t]+", " ", (line or "").strip())
    total_vis = visual_text_len(clean)
    if total_vis <= max_visual_chars or len(clean) <= 4:
        return [clean] if clean else []

    # Target balanced chunks (e.g. 60 chars with max 30 -> target ~30, not 30 + 30 uneven)
    num_lines = max(2, (total_vis + max_visual_chars - 1) // max_visual_chars)
    target_vis = max(10, int(round(total_vis / num_lines)))

    # Precompute cumulative visual character count at each string index
    cum_vis = [0] * (len(clean) + 1)
    for i, ch in enumerate(clean):
        is_comb = (
            bool(unicodedata.combining(ch))
            or ("\u0e34" <= ch <= "\u0e3a")
            or ("\u0e47" <= ch <= "\u0e4e")
            or ch == "\u0e31"
        )
        cum_vis[i + 1] = cum_vis[i] + (0 if is_comb else 1)

    out_lines: list[str] = []
    start_idx = 0
    remaining_lines = num_lines

    while start_idx < len(clean):
        rem_vis = cum_vis[-1] - cum_vis[start_idx]
        if rem_vis <= max_visual_chars or remaining_lines <= 1:
            tail = clean[start_idx:].strip()
            if tail:
                if visual_text_len(tail) > int(max_visual_chars * 1.22) and len(out_lines) < 3:
                    # One extra safe split if tail is still significantly wider than allowed
                    remaining_lines = 2
                else:
                    out_lines.append(tail)
                    break

        rem_target = max(8, int(round(rem_vis / max(2, remaining_lines))))
        min_vis = max(6, int(rem_target * 0.55))
        max_vis = min(max_visual_chars, max(rem_target + 6, int(max_visual_chars * 0.98)))

        best_idx = -1
        best_score = -1e9

        for idx in range(start_idx + 1, len(clean)):
            seg_vis = cum_vis[idx] - cum_vis[start_idx]
            if seg_vis < min_vis:
                continue
            if seg_vis > max_vis + 4:
                break
            if not _is_safe_break_index(clean, idx):
                continue

            dist_penalty = abs(seg_vis - rem_target) * 1.5
            if seg_vis > max_visual_chars:
                dist_penalty += (seg_vis - max_visual_chars) * 8.0

            bonus = 0.0
            prev_ch = clean[idx - 1]
            curr_ch = clean[idx]
            if prev_ch == " " or curr_ch == " ":
                bonus = 24.0
            elif prev_ch in CLAUSE_PUNCT or prev_ch in STRONG_PUNCT:
                bonus = 22.0
            elif any(clean.startswith(w, idx) for w in _THAI_CLAUSE_STARTERS):
                bonus = 16.0
            elif curr_ch in "\u0e40\u0e41\u0e42\u0e43\u0e44":
                # Leading Thai vowel (เ แ โ ไ ใ) is always a crisp new syllable start
                bonus = 9.0
            elif prev_ch in "\u0e30\u0e32\u0e33\u0e46":
                # After ะ า ำ ๆ is almost always a clean syllable end
                bonus = 7.0

            score = bonus - dist_penalty
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx <= start_idx:
            # Hard fallback: pick the nearest safe break <= max_visual_chars
            for idx in range(start_idx + 1, len(clean)):
                if cum_vis[idx] - cum_vis[start_idx] >= min(rem_target, max_visual_chars) and _is_safe_break_index(
                    clean, idx
                ):
                    best_idx = idx
                    break
            if best_idx <= start_idx:
                out_lines.append(clean[start_idx:].strip())
                break

        piece = clean[start_idx:best_idx].strip()
        if piece:
            out_lines.append(piece)
        start_idx = best_idx
        while start_idx < len(clean) and clean[start_idx] == " ":
            start_idx += 1
        remaining_lines -= 1

    return out_lines


def wrap_subtitle_lines(text: str, max_visual_chars: int = 38) -> str:
    """Wrap space-free Thai, CJK, and Latin subtitles into balanced readable lines without clipping."""
    if not text:
        return ""
    wrapped_paragraphs: list[str] = []
    for raw_line in text.splitlines():
        s = raw_line.strip()
        if not s:
            continue
        wrapped_paragraphs.extend(_wrap_single_paragraph(s, max_visual_chars=max_visual_chars))
    return "\n".join(wrapped_paragraphs)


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
    """Group word-level timestamps into crisp, balanced, non-overlapping subtitle cues."""
    valid_words = [w for w in words if w.word and w.word.strip()]
    if not valid_words:
        return []

    base_lang = (lang or "en").lower().split("-")[0]
    no_space = base_lang in CJK_OR_NO_SPACE_LANGS
    default_limit = 34 if base_lang in ("th", "lo", "km", "my") else (28 if no_space else 54)
    char_limit = max_chars if max_chars is not None else default_limit

    groups: list[list[WordTiming]] = []
    cur: list[WordTiming] = []
    n_words = len(valid_words)

    for idx, w in enumerate(valid_words):
        if not cur:
            cur.append(w)
            continue

        prev = cur[-1]
        gap = max(0.0, w.start - prev.end)
        projected_text = _join_words(cur + [w], no_space)
        projected_vis_len = visual_text_len(projected_text)
        projected_dur = w.end - cur[0].start
        prev_stripped = prev.word.strip()
        prev_last_char = prev_stripped[-1] if prev_stripped else ""

        hard_split = gap >= pause_split or prev_last_char in STRONG_PUNCT
        clause_split = prev_last_char in CLAUSE_PUNCT and (
            visual_text_len(_join_words(cur, no_space)) >= int(char_limit * 0.55) or gap >= 0.25
        )
        soft_length_split = (projected_dur > max_duration or projected_vis_len > char_limit) and len(cur) >= 1

        # Prevent leaving a 1-word orphan stub right before a pause, strong punctuation, or end-of-clip!
        if soft_length_split and not hard_split and not clause_split:
            w_str = w.word.strip()
            next_is_break = (
                idx == n_words - 1
                or (w_str and w_str[-1] in STRONG_PUNCT)
                or (valid_words[idx + 1].start - w.end >= pause_split)
            )
            if next_is_break and projected_dur <= max_duration + 1.5 and projected_vis_len <= int(char_limit * 1.26):
                soft_length_split = False

        if hard_split or clause_split or soft_length_split:
            groups.append(cur)
            cur = [w]
        else:
            cur.append(w)

    if cur:
        groups.append(cur)

    # Post-pass: rebalance or absorb tiny 1-word trailing orphan groups when immediately adjacent (<0.25s)
    balanced: list[list[WordTiming]] = []
    for grp in groups:
        if (
            balanced
            and len(grp) == 1
            and visual_text_len(grp[0].word.strip()) <= 8
            and (grp[0].start - balanced[-1][-1].end) < 0.25
        ):
            prev_grp = balanced[-1]
            prev_last = prev_grp[-1].word.strip()
            if not (prev_last and prev_last[-1] in STRONG_PUNCT):
                if (grp[0].end - prev_grp[0].start) <= max_duration + 1.4:
                    prev_grp.append(grp[0])
                    continue
                if len(prev_grp) >= 4:
                    # Shift last word from prev_grp into grp so neither cue is a 1-word stub
                    moved = prev_grp.pop()
                    grp = [moved, grp[0]]
        balanced.append(grp)

    segments: list[SubtitleSegment] = []
    for grp in balanced:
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
