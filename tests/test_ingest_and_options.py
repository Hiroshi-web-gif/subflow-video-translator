"""Unit tests for aspect-ratio auto-ROI, SSRF-safe URL normalization, opaque ASS box, and Colab notebook syntax."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from subtranslate.exporter import render_ass
from subtranslate.ingest import auto_roi_for_aspect, normalize_video_url
from subtranslate.models import SubtitleProject, SubtitleSegment


def test_auto_roi_vertical_vs_horizontal() -> None:
    roi_v = auto_roi_for_aspect(720, 1280)
    assert roi_v.y1 == pytest.approx(0.62)
    assert roi_v.y2 == pytest.approx(0.90)

    roi_h = auto_roi_for_aspect(1280, 720)
    assert roi_h.y1 == pytest.approx(0.72)
    assert roi_h.y2 == pytest.approx(0.98)


def test_normalize_video_url_gdrive_and_direct() -> None:
    gd_view = "https://drive.google.com/file/d/1AbCdEfGhIjKlMnOpQrSt/view?usp=sharing"
    assert normalize_video_url(gd_view) == (
        "https://drive.usercontent.google.com/download?id=1AbCdEfGhIjKlMnOpQrSt&export=download&confirm=t"
    )
    gd_open = "https://drive.google.com/open?id=1AbCdEfGhIjKlMnOpQrSt"
    assert "id=1AbCdEfGhIjKlMnOpQrSt" in normalize_video_url(gd_open)

    direct = "https://example.com/videos/sample.mp4"
    assert normalize_video_url(direct) == direct


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.com/video.mp4",
        "http://localhost:8080/api/health",
        "http://127.0.0.1:8080/video.mp4",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal.mp4",
        "http://192.168.1.10/cam.mp4",
        "https://user:pass@example.com/video.mp4",
    ],
)
def test_normalize_video_url_blocks_ssrf_and_invalid_schemes(bad_url: str) -> None:
    with pytest.raises(ValueError):
        normalize_video_url(bad_url)


def test_render_ass_opaque_box_uses_border_style_3() -> None:
    proj = SubtitleProject(
        project_id="test01",
        video_filename="clip.mp4",
        video_path="/tmp/clip.mp4",
        width=720,
        height=1280,
        segments=[
            SubtitleSegment(id=1, start=0.5, end=2.5, text="你好世界", translated_text="สวัสดีชาวโลก")
        ],
    )
    ass_default = render_ass(proj, variant="translated", opaque_box=False)
    ass_opaque = render_ass(proj, variant="translated", opaque_box=True)

    # BorderStyle is column 16 in Style: line (0-indexed 15)
    def _border_style(ass_text: str) -> str:
        for line in ass_text.splitlines():
            if line.startswith("Style: Default,"):
                return line.split(",")[15]
        raise AssertionError("Style: Default line missing")

    assert _border_style(ass_default) == "1"
    assert _border_style(ass_opaque) == "3"
    assert "สวัสดีชาวโลก" in ass_opaque


def test_colab_notebook_valid_nbformat_and_python_syntax() -> None:
    nb_path = Path(__file__).resolve().parent.parent / "SubFlow_Colab_Mobile.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    assert len(code_cells) == 3

    for idx, cell in enumerate(code_cells, start=1):
        assert cell.get("metadata", {}).get("cellView") == "form"
        src_lines = [
            ln for ln in cell["source"] if not ln.lstrip().startswith(("!", "%"))
        ]
        src = "".join(src_lines)
        ast.parse(src, filename=f"colab_cell_{idx}.py")


def test_requirements_and_pyproject_python313_compatible() -> None:
    root = Path(__file__).resolve().parent.parent
    reqs = (root / "requirements.txt").read_text(encoding="utf-8")
    pyproj = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert "rapidocr-onnxruntime" not in reqs
    assert "rapidocr-onnxruntime" not in pyproj
    assert "rapidocr>=3.0.0" in reqs
    assert "rapidocr>=3.0.0" in pyproj
    assert "onnxruntime>=1.19.0" in reqs


def test_server_project_id_validation_and_runtime_device() -> None:
    from fastapi.testclient import TestClient
    from subtranslate.runtime import detect_ct2_device
    from subtranslate.server import app

    dev, ctype = detect_ct2_device()
    assert dev in {"cpu", "cuda"}
    assert ctype in {"int8", "float16", "auto"}

    client = TestClient(app)
    r_bad = client.get("/api/projects/bad$id!")
    assert r_bad.status_code == 400


def test_colab_notebook_guards_importer_cache_poisoning(tmp_path: Path) -> None:
    import importlib
    import sys

    nb_path = Path(__file__).resolve().parent.parent / "SubFlow_Colab_Mobile.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c.get("cell_type") == "code"]
    assert "sys.path_importer_cache.clear()" in code_cells[0]
    assert "importlib.invalidate_caches()" in code_cells[0]
    assert "sys.path_importer_cache.clear()" in code_cells[1]

    # Simulate pre-clone sys.path poisoning and verify cache flush recovers import
    fake_repo = str(tmp_path / "late_cloned_repo")
    pkg_name = "dummy_colab_pkg_99"
    sys.path.insert(0, fake_repo)
    try:
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(pkg_name)
        assert sys.path_importer_cache.get(fake_repo) is None

        pkg_dir = Path(fake_repo) / pkg_name
        pkg_dir.mkdir(parents=True)
        (pkg_dir / "__init__.py").write_text("VALUE = 42\n", encoding="utf-8")

        sys.path_importer_cache.clear()
        importlib.invalidate_caches()
        mod = importlib.import_module(pkg_name)
        assert mod.VALUE == 42
    finally:
        while fake_repo in sys.path:
            sys.path.remove(fake_repo)
        sys.modules.pop(pkg_name, None)
        sys.path_importer_cache.pop(fake_repo, None)


def test_server_unicode_thai_filename_export_and_empty_upload() -> None:
    from fastapi.testclient import TestClient
    from subtranslate.server import _PROJECTS, _STATE_LOCK, app

    client = TestClient(app)

    # 0-byte upload must return 400 cleanly
    r_empty = client.post("/api/upload", files={"file": ("empty.mp4", b"", "video/mp4")})
    assert r_empty.status_code == 400

    # Non-ASCII Thai filename must not crash Starlette Latin-1 header encoding on /export
    pid = "thaiexp01"
    proj = SubtitleProject(
        project_id=pid,
        video_filename="คลิปละครสั้น_ตอนที่1.mp4",
        video_path="/tmp/fake.mp4",
        segments=[SubtitleSegment(id=1, start=0.2, end=1.8, text="你好", translated_text="สวัสดี")],
    )
    with _STATE_LOCK:
        _PROJECTS[pid] = proj
    try:
        r_exp = client.get(f"/api/projects/{pid}/export?format=srt&variant=translated")
        assert r_exp.status_code == 200
        cd = r_exp.headers.get("content-disposition", "")
        assert "filename*=UTF-8''" in cd
        assert "สวัสดี" in r_exp.text
    finally:
        with _STATE_LOCK:
            _PROJECTS.pop(pid, None)


def test_probe_video_swaps_dimensions_on_rotation_metadata(tmp_path: Path) -> None:
    import subprocess
    from subtranslate.pipeline import probe_video

    base_mp4 = tmp_path / "base_landscape.mp4"
    rot_mp4 = tmp_path / "portrait_rotated.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:d=0.4:r=10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(base_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-display_rotation:v:0",
            "90",
            "-i",
            str(base_mp4),
            "-c",
            "copy",
            str(rot_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    meta = probe_video(rot_mp4)
    assert int(meta["height"]) > int(meta["width"])
    assert (int(meta["width"]), int(meta["height"])) == (180, 320)


def test_ocr_stroke_signature_ignores_moving_background_and_skip_ranges() -> None:
    import cv2
    import numpy as np
    from subtranslate.ocr_extractor import (
        _compute_signature,
        _has_subtitle_strokes,
        _is_in_skip_ranges,
        _signature_diff,
    )

    # Two completely different moving-background frames with NO subtitle strokes
    bg1 = np.zeros((220, 640, 3), dtype=np.uint8)
    bg2 = np.zeros((220, 640, 3), dtype=np.uint8)
    cv2.rectangle(bg1, (40, 20), (260, 200), (90, 140, 180), -1)
    cv2.circle(bg2, (460, 110), 85, (150, 95, 130), -1)

    sig_bg1 = _compute_signature(bg1)
    sig_bg2 = _compute_signature(bg2)
    assert not _has_subtitle_strokes(sig_bg1)
    assert not _has_subtitle_strokes(sig_bg2)
    assert _signature_diff(sig_bg1, sig_bg2) == 0.0

    # Same hardsub text drawn over two different backgrounds must stay below diff_threshold (0.20)
    sub1 = bg1.copy()
    sub2 = bg2.copy()
    for canvas in (sub1, sub2):
        cv2.putText(canvas, "Hello World 123", (80, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 7, cv2.LINE_AA)
        cv2.putText(canvas, "Hello World 123", (80, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)

    sig_s1 = _compute_signature(sub1)
    sig_s2 = _compute_signature(sub2)
    assert _has_subtitle_strokes(sig_s1)
    assert _signature_diff(sig_s1, sig_s2) < 0.20
    assert _signature_diff(sig_bg1, sig_s1) > 0.50

    assert _is_in_skip_ranges(2.5, [(1.0, 3.5), (5.0, 8.0)])
    assert not _is_in_skip_ranges(4.2, [(1.0, 3.5), (5.0, 8.0)])


def test_gemini_auto_cascade_failover_and_whole_clip_polish(tmp_path: Path) -> None:
    import os
    import httpx
    from subtranslate.exporter import render_json
    from subtranslate.models import ProcessOptions
    from subtranslate.server import _sanitize_project_secrets
    from subtranslate.translator import (
        GEMINI_ALL_MODELS,
        GeminiCascadeTranslator,
        SubtitleTranslator,
        TranslationCache,
        build_gemini_model_chain,
        clear_gemini_cooldowns,
        resolve_gemini_api_key,
    )

    # 1. Verify model chain ordering includes paid flagship -> flash -> free flash-lite -> gemma
    chain_all = build_gemini_model_chain("gemini-auto")
    assert len(chain_all) == len(GEMINI_ALL_MODELS)
    assert chain_all[0] == "gemini-4-neon"
    assert "gemini-3.5-flash-lite" in chain_all
    assert "gemma-4-31b-it" in chain_all

    # 2. Verify API keys are strictly stripped from saved/exported project JSON
    proj_with_secret = SubtitleProject(
        project_id="sec001",
        video_filename="drama.mp4",
        video_path="/tmp/drama.mp4",
        options=ProcessOptions(translator_engine="gemini-auto", gemini_api_key="AIzaFakeTestSecretKey"),
    )
    sanitized = _sanitize_project_secrets(proj_with_secret)
    assert sanitized.options.gemini_api_key == ""
    assert "AIzaFakeTestSecretKey" not in render_json(proj_with_secret)

    # 3. Deterministic unit test: simulate 429 quota -> 503 overload -> 200 OK cascade failover!
    clear_gemini_cooldowns()
    gem_mock = GeminiCascadeTranslator(
        api_key="AIzaDummyKeyForUnitTest",
        model_chain=["mock-paid-429", "mock-busy-503", "mock-working-free"],
    )
    tried: list[str] = []

    def fake_single(model_id: str, sys_p: str, usr_j: str) -> dict[str, object]:
        tried.append(model_id)
        req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/test")
        if model_id == "mock-paid-429":
            resp = httpx.Response(429, request=req, text='{"error":{"message":"You exceeded your current quota, check billing"}}')
            raise httpx.HTTPStatusError("429", request=req, response=resp)
        if model_id == "mock-busy-503":
            resp = httpx.Response(503, request=req, text='{"error":{"message":"high demand"}}')
            raise httpx.HTTPStatusError("503", request=req, response=resp)
        return {"items": [{"id": 0, "polished": "ทดสอบเกลาคำสำเร็จ"}]}

    gem_mock._call_single_model = fake_single  # type: ignore[method-assign]
    out_mock = gem_mock.translate_texts(["Hello test"], src_lang="en", tgt_lang="th")
    assert tried == ["mock-paid-429", "mock-busy-503", "mock-working-free"]
    assert out_mock == ["ทดสอบเกลาคำสำเร็จ"]
    assert gem_mock.models_used == ["mock-working-free"]
    clear_gemini_cooldowns()

    # 4. Live end-to-end test: real Paid->Free cascade + 2-pass whole-clip context & Thai polishing!
    if resolve_gemini_api_key():
        cache = TranslationCache(db_path=tmp_path / "gem_cache.sqlite3")
        tr = SubtitleTranslator(cache=cache)
        segs = [
            SubtitleSegment(id=1, start=0.5, end=2.5, text="你别装傻了，你心里最清楚。"),
            SubtitleSegment(id=2, start=2.8, end=5.0, text="三年前那件事，根本不是意外。"),
            SubtitleSegment(id=3, start=5.3, end=7.8, text="Welcome back to SubFlow Studio!"),
        ]
        opts = ProcessOptions(
            translator_engine="gemini-auto",
            target_lang="th",
            glossary={"SubFlow": "ซับโฟลว์"},
        )
        out = tr.translate_segments(segs, opts, use_cache=False)
        assert len(out) == 3
        assert tr.last_models_used, "Expected at least one Gemini model to succeed in cascade"
        assert tr.last_story_summary, "Expected Pass 1 whole-clip story summary to be populated"
        assert any("\u0e00" <= ch <= "\u0e7f" for ch in out[0].translated_text)
        assert any("\u0e00" <= ch <= "\u0e7f" for ch in out[1].translated_text)
        assert "ซับโฟลว์" in out[2].translated_text

    # 5. Graceful offline NLLB fallback when Gemini key is absent
    old_gem = os.environ.pop("GEMINI_API_KEY", None)
    old_goog = os.environ.pop("GOOGLE_API_KEY", None)
    try:
        cache_fb = TranslationCache(db_path=tmp_path / "fb_cache.sqlite3")
        tr_fb = SubtitleTranslator(cache=cache_fb)
        segs_fb = [SubtitleSegment(id=1, start=0.0, end=1.5, text="Hello world")]
        opts_fb = ProcessOptions(translator_engine="gemini-auto", gemini_api_key="")
        out_fb = tr_fb.translate_segments(segs_fb, opts_fb, use_cache=False)
        assert out_fb[0].translated_text
        assert any("\u0e00" <= ch <= "\u0e7f" for ch in out_fb[0].translated_text)
    finally:
        if old_gem is not None:
            os.environ["GEMINI_API_KEY"] = old_gem
        if old_goog is not None:
            os.environ["GOOGLE_API_KEY"] = old_goog


def test_quiet_raspy_vocal_enhancement_and_gap_rescue(tmp_path: Path) -> None:
    import subprocess
    from subtranslate.audio_gemini import GeminiAudioTranscriber, encode_audio_slice_mp3
    from subtranslate.models import ProcessOptions
    from subtranslate.speech_extractor import (
        SpeechExtractor,
        _load_wav_float32,
        extract_audio_wav,
        find_energetic_uncovered_gaps,
    )
    from subtranslate.translator import clear_gemini_cooldowns, resolve_gemini_api_key

    demo_mp4 = Path(__file__).resolve().parent.parent / "data" / "demo" / "demo_multilingual.mp4"
    if not demo_mp4.exists():
        import sys
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parent.parent / "scripts" / "generate_demo_video.py")],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    assert demo_mp4.exists(), f"Expected demo video at {demo_mp4}"

    # Build a degraded test video where the middle speech (4.2s..8.0s) is attenuated by -26 dB with noise
    degraded_mp4 = tmp_path / "quiet_raspy_demo.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(demo_mp4),
            "-filter_complex",
            (
                "[0:a]volume='if(between(t,4.2,8.0),0.05,1.0)':eval=frame[v];"
                "anoisesrc=color=pink:amplitude=0.008:d=12[n];"
                "[v][n]amix=inputs=2:duration=first[aout]"
            ),
            "-map",
            "0:v",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            str(degraded_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # 1. Verify vocal enhancement + sensitive VAD + local rescue captures the -26 dB middle speech
    extractor = SpeechExtractor()
    opts_offline = ProcessOptions(
        mode="speech",
        speech_engine="whisper",
        vocal_enhance=True,
        whisper_model="base",
        source_lang="en",
    )
    segs, detected_lang = extractor.extract(degraded_mp4, opts_offline)
    assert detected_lang == "en"
    middle_hits = [s for s in segs if s.end > 4.3 and s.start < 8.1 and len(s.text.strip()) >= 4]
    assert middle_hits, f"Expected quiet -26 dB middle dialogue to be recovered, got: {segs}"

    # 2. Verify energetic gap detector flags uncovered spoken regions and ignores pure silence
    enhanced_wav = tmp_path / "enhanced.wav"
    extract_audio_wav(degraded_mp4, enhanced_wav, vocal_enhance=True)
    enhanced_audio = _load_wav_float32(enhanced_wav)
    fake_covered = [
        SubtitleSegment(id=1, start=0.0, end=3.8, text="first"),
        SubtitleSegment(id=2, start=8.5, end=12.0, text="last"),
    ]
    gaps = find_energetic_uncovered_gaps(fake_covered, enhanced_audio, min_gap_sec=1.5)
    assert any(g[0] <= 5.0 and g[1] >= 7.0 for g in gaps), f"Expected energetic gap around 4.2..8.0s, got {gaps}"

    silent_wav = tmp_path / "silent.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono",
            "-t",
            "6",
            "-acodec",
            "pcm_s16le",
            str(silent_wav),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    silent_audio = _load_wav_float32(silent_wav)
    assert find_energetic_uncovered_gaps([], silent_audio) == []

    # 3. Verify compact MP3 slicing for multimodal Gemini Audio
    mp3_bytes = encode_audio_slice_mp3(enhanced_wav, 4.0, 8.2)
    assert 2000 < len(mp3_bytes) < 100_000

    # 4. Live Gemini Audio test (specialized transcribe + multimodal gap rescue)
    if resolve_gemini_api_key():
        clear_gemini_cooldowns()
        gem_audio = GeminiAudioTranscriber()
        rescued = gem_audio.rescue_gaps(enhanced_wav, [(4.1, 8.2)], source_lang="en")
        assert rescued, "Expected Gemini Audio / Transcribe to rescue quiet -26 dB gap"
        assert gem_audio.models_used
        joined_rescued = " ".join(s.text.lower() for s in rescued)
        assert any(w in joined_rescued for w in ("subtitles", "thai", "quota", "api", "accurate", "local")), (
            f"Unexpected rescued transcript: {joined_rescued}"
        )





