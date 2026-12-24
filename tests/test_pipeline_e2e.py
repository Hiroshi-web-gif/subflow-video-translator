"""End-to-end tests covering real offline NLLB-200 Thai translation, OCR timing, Speech, Hybrid, FFmpeg burn, FastAPI, and CLI batch."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import generate_demo_video as demo_gen
from subtranslate.cli import main as cli_main
from subtranslate.exporter import burn_subtitles_to_video
from subtranslate.models import ProcessOptions, ROI, SubtitleSegment
from subtranslate.ocr_extractor import HardsubOCRExtractor
from subtranslate.pipeline import probe_video, process_video
from subtranslate.server import app
from subtranslate.translator import NLLB200CT2Translator, SubtitleTranslator

THAI_CHAR_RE = re.compile(r"[\u0e00-\u0e7f]")


@pytest.fixture(scope="session")
def demo_video(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[dict]]:
    out_dir = tmp_path_factory.mktemp("demo")
    mp4 = out_dir / "demo_multilingual.mp4"
    gt = out_dir / "ground_truth.json"
    demo_gen.generate_demo_video(mp4, gt)
    return mp4, json.loads(gt.read_text(encoding="utf-8"))


def test_offline_nllb_multilingual_to_thai() -> None:
    """Verify real offline CTranslate2 NLLB-200 translates EN/ZH/JA/KO into Thai script."""
    samples = [
        ("en", "Welcome to our free offline subtitle studio."),
        ("zh", "每个时间轴都精准捕捉且无配额限制"),
        ("ja", "こんにちは、今日もよろしくお願いします。"),
        ("ko", "안녕하세요, 자막 번역 테스트입니다."),
    ]
    tr = SubtitleTranslator()
    opts = ProcessOptions(source_lang="auto", target_lang="th", translator_engine="nllb-600m")
    segs = [
        SubtitleSegment(id=i + 1, start=i * 2.0, end=(i + 1) * 2.0, text=txt)
        for i, (_, txt) in enumerate(samples)
    ]
    translated = tr.translate_segments(segs, opts, use_cache=False)
    assert len(translated) == len(samples)
    for (expected_lang, orig), seg in zip(samples, translated):
        assert seg.detected_lang == expected_lang, f"Expected {expected_lang} for {orig}, got {seg.detected_lang}"
        assert seg.translated_text.strip(), f"Empty translation for {orig}"
        assert THAI_CHAR_RE.search(seg.translated_text), f"No Thai chars in {seg.translated_text!r}"
        print(f"  [{expected_lang} -> th] {orig}  =>  {seg.translated_text}")


def test_hardsub_ocr_timestamp_accuracy(demo_video: tuple[Path, list[dict]]) -> None:
    """Assert OCR extractor hits ground-truth timestamps within +/-0.35s and translates to Thai."""
    mp4, gt = demo_video
    opts = ProcessOptions(
        mode="ocr",
        source_lang="zh",
        target_lang="th",
        roi=ROI(x1=0.05, y1=0.72, x2=0.95, y2=0.96),
        ocr_fps=10.0,
    )
    segs, det_lang = HardsubOCRExtractor().extract(mp4, opts)
    assert len(segs) == len(gt), f"Expected {len(gt)} hardsub cues, got {len(segs)}: {segs}"
    assert det_lang == "zh"

    for exp, got in zip(gt, segs):
        assert abs(got.start - exp["start"]) <= 0.35, f"Start drift: got={got.start}, exp={exp['start']}"
        assert abs(got.end - exp["end"]) <= 0.35, f"End drift: got={got.end}, exp={exp['end']}"
        assert len(got.text) >= 4
        print(f"  [OCR] {got.start:.3f}s-{got.end:.3f}s (gt {exp['start']:.2f}-{exp['end']:.2f}): {got.text}")

    # Also verify translation + bilingual burn-in MP4
    proj, written = process_video(
        mp4,
        options=opts,
        output_dir=mp4.parent / "ocr_out",
        formats=("srt", "vtt", "ass", "json"),
        burn_video=True,
        variant="bilingual",
    )
    assert all(THAI_CHAR_RE.search(s.translated_text) for s in proj.segments)
    burned_mp4 = next(p for p in written if p.suffix == ".mp4")
    assert burned_mp4.exists() and burned_mp4.stat().st_size > 20_000
    meta = probe_video(burned_mp4)
    assert meta["width"] == 1280 and meta["height"] == 720
    assert abs(float(meta["duration"]) - demo_gen.TOTAL_DURATION) < 0.8


def test_speech_and_hybrid_pipeline(demo_video: tuple[Path, list[dict]]) -> None:
    """Test Whisper speech extraction (when audio has speech) and hybrid fusion end-to-end."""
    mp4, _ = demo_video
    opts_hybrid = ProcessOptions(
        mode="hybrid",
        source_lang="auto",
        target_lang="th",
        whisper_model="base",
        translator_engine="nllb-600m",
        roi=ROI(x1=0.05, y1=0.72, x2=0.95, y2=0.96),
        ocr_fps=10.0,
    )
    proj, written = process_video(
        mp4,
        options=opts_hybrid,
        output_dir=mp4.parent / "hybrid_out",
        formats=("srt", "vtt", "json"),
        burn_video=False,
    )
    assert len(proj.segments) >= 3
    assert any(THAI_CHAR_RE.search(s.translated_text) for s in proj.segments)
    srt_text = next(p for p in written if p.suffix == ".srt").read_text(encoding="utf-8")
    assert "-->" in srt_text
    assert THAI_CHAR_RE.search(srt_text)
    print(f"  [Hybrid] {len(proj.segments)} cues, detected={proj.detected_lang}")
    for s in proj.segments:
        print(f"    [{s.source}] {s.start:.2f}-{s.end:.2f} | {s.text} => {s.translated_text}")


def test_cli_batch_directory_processing(demo_video: tuple[Path, list[dict]], tmp_path: Path) -> None:
    """Test resumable batch CLI over a folder containing a video."""
    mp4, _ = demo_video
    in_dir = tmp_path / "batch_in"
    out_dir = tmp_path / "batch_out"
    in_dir.mkdir()
    shutil.copy2(mp4, in_dir / "clip_01.mp4")

    rc = cli_main([
        "process",
        str(in_dir),
        "-o",
        str(out_dir),
        "--mode",
        "ocr",
        "--source-lang",
        "zh",
        "--roi",
        "0.05,0.72,0.95,0.96",
        "--formats",
        "srt,vtt,ass",
    ])
    assert rc == 0
    assert (out_dir / "clip_01.th.srt").exists()
    assert (out_dir / "clip_01.th.vtt").exists()
    assert (out_dir / "clip_01.th.ass").exists()
    # Second run with --skip-existing must succeed quickly
    rc2 = cli_main([
        "process",
        str(in_dir),
        "-o",
        str(out_dir),
        "--skip-existing",
    ])
    assert rc2 == 0


def test_fastapi_endpoints_and_range_streaming(demo_video: tuple[Path, list[dict]]) -> None:
    """Verify Web UI API: health, capabilities, upload, byte-range 206, process, edit, export."""
    mp4, _ = demo_video
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_caps = client.get("/api/capabilities")
    assert r_caps.status_code == 200
    assert len(r_caps.json()["languages"]) >= 30
    assert r_caps.json()["default_thai_font"]

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "SubFlow Studio" in r_html.text

    with mp4.open("rb") as f:
        r_up = client.post("/api/upload", files={"file": ("sample.mp4", f, "video/mp4")})
    assert r_up.status_code == 200
    pid = r_up.json()["project_id"]

    # Byte-range video streaming check (required for HTML5 <video> seeking)
    r_vid = client.get(f"/api/projects/{pid}/video", headers={"Range": "bytes=0-1023"})
    assert r_vid.status_code == 206
    assert len(r_vid.content) == 1024

    # Trigger OCR processing
    r_proc = client.post(
        f"/api/projects/{pid}/process",
        json={
            "mode": "ocr",
            "source_lang": "zh",
            "target_lang": "th",
            "roi": {"x1": 0.05, "y1": 0.72, "x2": 0.95, "y2": 0.96},
            "ocr_fps": 10.0,
        },
    )
    assert r_proc.status_code == 200

    # Poll until completed (max 90s)
    deadline = time.time() + 90
    st = {}
    while time.time() < deadline:
        st = client.get(f"/api/projects/{pid}/status").json()
        if st["state"] in ("completed", "error"):
            break
        time.sleep(0.5)
    assert st.get("state") == "completed", f"Job failed: {st}"

    proj = client.get(f"/api/projects/{pid}").json()
    assert len(proj["segments"]) >= 3
    assert THAI_CHAR_RE.search(proj["segments"][0]["translated_text"])

    # Edit first segment and verify persistence
    proj["segments"][0]["translated_text"] = "ทดสอบแก้ไขคำแปลภาษาไทย"
    r_save = client.put(f"/api/projects/{pid}/segments", json={"segments": proj["segments"]})
    assert r_save.status_code == 200
    assert r_save.json()["segments"][0]["translated_text"] == "ทดสอบแก้ไขคำแปลภาษาไทย"

    # Export SRT/VTT/ASS/JSON
    for fmt in ("srt", "vtt", "ass", "json"):
        r_exp = client.get(f"/api/projects/{pid}/export?format={fmt}&variant=bilingual")
        assert r_exp.status_code == 200
        assert "ทดสอบแก้ไขคำแปลภาษาไทย" in r_exp.text
