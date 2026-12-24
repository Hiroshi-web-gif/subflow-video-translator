"""Unit tests for offline language detection, FLORES-200 mapping, and timestamp segmentation."""

from __future__ import annotations

import pytest

from subtranslate.languages import detect_text_language, to_flores_code, to_tesseract_lang
from subtranslate.models import SubtitleSegment, WordTiming
from subtranslate.segmenter import (
    RawOCRWindow,
    ensure_non_overlapping,
    format_ass_time,
    format_srt_time,
    format_vtt_time,
    merge_adjacent_similar_ocr,
    parse_timestamp,
    resegment_words,
    shift_segments,
)


@pytest.mark.parametrize(
    "text,expected_iso,expected_flores",
    [
        ("Hello, welcome to the video studio.", "en", "eng_Latn"),
        ("欢迎来到离线视频字幕工作室", "zh", "zho_Hans"),
        ("這個視頻翻譯功能非常準確", "zh-tw", "zho_Hant"),
        ("おはようございます、今日もいい天気ですね", "ja", "jpn_Jpan"),
        ("안녕하세요, 반갑습니다", "ko", "kor_Hang"),
        ("Bonjour, comment allez-vous aujourd'hui ?", "fr", "fra_Latn"),
        ("Bienvenue à l'hôtel, vous êtes prêt ?", "fr", "fra_Latn"),
        ("Você não sabe o que aconteceu hoje.", "pt", "por_Latn"),
        ("Hola, bienvenidos al canal", "es", "spa_Latn"),
        ("Привет, добро пожаловать", "ru", "rus_Cyrl"),
        ("Xin chào, rất vui được gặp bạn", "vi", "vie_Latn"),
        ("مرحبا بكم في القناة", "ar", "arb_Arab"),
        ("नमस्ते, आपका स्वागत है", "hi", "hin_Deva"),
        ("สวัสดีครับ ยินดีต้อนรับ", "th", "tha_Thai"),
    ],
)
def test_detect_language_and_flores(text: str, expected_iso: str, expected_flores: str) -> None:
    detected = detect_text_language(text)
    assert detected == expected_iso
    assert to_flores_code(detected, text) == expected_flores


def test_tesseract_lang_mapping() -> None:
    assert "jpn" in to_tesseract_lang("ja")
    assert "kor" in to_tesseract_lang("ko")
    assert "chi_sim" in to_tesseract_lang("zh")
    assert "tha" in to_tesseract_lang("th")
    assert "rus" in to_tesseract_lang("ru")


def test_timestamp_formatting_and_parsing() -> None:
    assert format_srt_time(3661.234) == "01:01:01,234"
    assert format_vtt_time(3661.234) == "01:01:01.234"
    assert format_ass_time(3661.23) == "1:01:01.23"
    assert abs(parse_timestamp("01:01:01,234") - 3661.234) < 1e-4
    assert abs(parse_timestamp("02:05.500") - 125.5) < 1e-4
    assert abs(parse_timestamp(12.34) - 12.34) < 1e-4


def test_resegment_words_splits_on_punctuation_and_pause() -> None:
    words = [
        WordTiming(word="Hello", start=0.2, end=0.5),
        WordTiming(word=" world.", start=0.52, end=0.95),
        # Silence gap of 0.7s
        WordTiming(word="How", start=1.65, end=1.85),
        WordTiming(word=" are", start=1.86, end=2.0),
        WordTiming(word=" you?", start=2.01, end=2.35),
    ]
    segs = resegment_words(words, lang="en", max_duration=5.0, min_duration=0.6, pause_split=0.45)
    assert len(segs) == 2
    assert segs[0].text == "Hello world."
    assert segs[1].text == "How are you?"
    assert segs[0].end < segs[1].start
    assert segs[1].end - segs[1].start >= 0.6


def test_ensure_non_overlapping_and_shift() -> None:
    raw = [
        SubtitleSegment(id=1, start=1.0, end=3.5, text="First"),
        SubtitleSegment(id=2, start=3.0, end=4.8, text="Second"),
    ]
    clean = ensure_non_overlapping(raw, min_duration=0.4, gap=0.04)
    assert clean[0].end <= clean[1].start
    shifted = shift_segments(clean, 500)
    assert abs(shifted[0].start - 1.5) < 1e-3


def test_merge_adjacent_similar_ocr_eliminates_flicker() -> None:
    windows = [
        RawOCRWindow(start=0.50, end=0.65, text="欢迎来到工作室", confidence=0.75, detected_lang="zh"),
        RawOCRWindow(start=0.66, end=2.40, text="欢迎来到工作室", confidence=0.97, detected_lang="zh"),
        RawOCRWindow(start=2.41, end=2.55, text="欢迎来到工作", confidence=0.68, detected_lang="zh"),
        RawOCRWindow(start=3.10, end=4.80, text="第二个字幕", confidence=0.96, detected_lang="zh"),
    ]
    merged = merge_adjacent_similar_ocr(windows, similarity_threshold=0.80, min_duration=0.20)
    assert len(merged) == 2
    assert merged[0].text == "欢迎来到工作室"
    assert abs(merged[0].start - 0.50) < 0.05
    assert abs(merged[0].end - 2.55) < 0.05
    assert merged[1].text == "第二个字幕"


def test_resegment_no_space_preserves_ascii_spaces() -> None:
    words = [
        WordTiming(word="ใช้", start=0.1, end=0.3),
        WordTiming(word=" API", start=0.31, end=0.55),
        WordTiming(word=" quota", start=0.56, end=0.85),
        WordTiming(word="ฟรี", start=0.86, end=1.15),
    ]
    segs = resegment_words(words, lang="th")
    assert len(segs) == 1
    assert segs[0].text == "ใช้ API quotaฟรี"

