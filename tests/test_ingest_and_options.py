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
