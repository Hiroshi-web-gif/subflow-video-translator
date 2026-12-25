"""Subtitle exporters (.srt, .vtt, .ass, .json) and FFmpeg Thai hardsub video burner."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

from .models import ExportVariant, SubtitleProject, SubtitleSegment
from .segmenter import format_ass_time, format_srt_time, format_vtt_time, wrap_subtitle_lines

logger = logging.getLogger(__name__)

_PREFERRED_THAI_FONTS = [
    "Noto Sans Thai",
    "Noto Looped Thai",
    "Waree",
    "Loma",
    "Garuda",
    "Kinnari",
    "Umpush",
    "FreeSerif",
]


_THAI_FONT_CACHE: list[str] | None = None


def detect_thai_fonts() -> list[str]:
    """List Thai-capable fonts installed on the system via fontconfig (cached per process)."""
    global _THAI_FONT_CACHE
    if _THAI_FONT_CACHE is not None:
        return list(_THAI_FONT_CACHE)
    try:
        out = subprocess.check_output(
            ["fc-list", ":lang=th", "family"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except Exception:
        return []
    found: set[str] = set()
    for line in out.splitlines():
        for fam in line.split(","):
            name = fam.strip()
            if name:
                found.add(name)
    # Put preferred clean sans-serif Thai fonts first
    ordered = [f for f in _PREFERRED_THAI_FONTS if f in found]
    for f in sorted(found):
        if f not in ordered:
            ordered.append(f)
    if ordered:
        _THAI_FONT_CACHE = ordered
    return list(ordered)


def pick_default_thai_font() -> str:
    fonts = detect_thai_fonts()
    return fonts[0] if fonts else "Noto Sans Thai"


def _max_line_chars_for_project(project: SubtitleProject) -> int:
    width = max(320, int(project.width or 1280))
    height = max(240, int(project.height or 720))
    # Portrait 9:16 mobile clips are narrow horizontally -> 26 visual chars/line prevents any edge clipping
    if height > width:
        return 26
    return 42


def _segment_text_for_variant(
    seg: SubtitleSegment,
    variant: ExportVariant,
    max_line_chars: int | None = None,
) -> str:
    orig = (seg.text or "").strip()
    trans = (seg.translated_text or "").strip()
    if max_line_chars:
        if trans:
            trans = wrap_subtitle_lines(trans, max_visual_chars=max_line_chars)
        if orig:
            orig = wrap_subtitle_lines(orig, max_visual_chars=max_line_chars + 6)
    if variant == "original":
        return orig or trans
    if variant == "bilingual":
        if trans and orig and trans != orig:
            return f"{trans}\n{orig}"
        return trans or orig
    return trans or orig


def render_srt(project: SubtitleProject, variant: ExportVariant = "translated") -> str:
    max_chars = _max_line_chars_for_project(project)
    lines: list[str] = []
    for idx, seg in enumerate(project.segments, start=1):
        txt = _segment_text_for_variant(seg, variant, max_line_chars=max_chars)
        if not txt:
            continue
        lines.append(str(idx))
        lines.append(f"{format_srt_time(seg.start)} --> {format_srt_time(seg.end)}")
        lines.append(txt)
        lines.append("")
    return "\n".join(lines).strip() + "\n" if lines else ""


def render_vtt(project: SubtitleProject, variant: ExportVariant = "translated") -> str:
    max_chars = _max_line_chars_for_project(project)
    lines: list[str] = ["WEBVTT", ""]
    for idx, seg in enumerate(project.segments, start=1):
        txt = _segment_text_for_variant(seg, variant, max_line_chars=max_chars)
        if not txt:
            continue
        lines.append(str(idx))
        lines.append(f"{format_vtt_time(seg.start)} --> {format_vtt_time(seg.end)}")
        lines.append(txt)
        lines.append("")
    return "\n".join(lines)


def _ass_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", "\\N")


def render_ass(
    project: SubtitleProject,
    variant: ExportVariant = "translated",
    font_name: str | None = None,
    font_size: int | None = None,
    margin_v: int | None = None,
    opaque_box: bool = False,
) -> str:
    """Render styled ASS subtitles tuned for Thai diacritics & safe wrapping on 16:9 and 9:16 videos."""
    width = max(320, int(project.width or 1280))
    height = max(240, int(project.height or 720))
    is_portrait = height > width
    chosen_font = font_name or pick_default_thai_font()

    # Scale cleanly relative to shorter side so vertical 9:16 & landscape 16:9 never clip horizontally
    short_side = min(width, height)
    size_factor = 0.050 if is_portrait else 0.058
    primary_size = font_size or max(22, int(round(short_side * size_factor)))
    secondary_size = max(16, int(round(primary_size * 0.68)))
    v_margin = margin_v if margin_v is not None else max(28, int(round(height * (0.085 if is_portrait else 0.065))))
    h_margin = max(24, int(round(width * 0.055)))
    outline = max(2, int(round(primary_size * 0.07)))
    shadow = max(1, int(round(primary_size * 0.03)))
    max_chars = _max_line_chars_for_project(project)

    if opaque_box:
        border_style = 3
        outline_colour = "&H20141210"
        back_colour = "&H20141210"
        primary_outline = max(7, int(round(primary_size * 0.20)))
        secondary_outline = max(5, int(round(secondary_size * 0.18)))
        eff_shadow = 0
    else:
        border_style = 1
        outline_colour = "&H00121418"
        back_colour = "&H80000000"
        primary_outline = outline
        secondary_outline = max(1, outline - 1)
        eff_shadow = shadow

    header = f"""[Script Info]
Title: {project.video_filename}
ScriptType: v4.00+
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
PlayResX: {width}
PlayResY: {height}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{chosen_font},{primary_size},&H00FFFFFF,&H0000FFFF,{outline_colour},{back_colour},1,0,0,0,100,100,0,0,{border_style},{primary_outline},{eff_shadow},2,{h_margin},{h_margin},{v_margin},1
Style: BilingualOrig,{chosen_font},{secondary_size},&H00CBD5E1,&H0000FFFF,{outline_colour},{back_colour},0,0,0,0,100,100,0,0,{border_style},{secondary_outline},{eff_shadow},2,{h_margin},{h_margin},{v_margin},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    for seg in project.segments:
        s_time = format_ass_time(seg.start)
        e_time = format_ass_time(seg.end)
        orig = (seg.text or "").strip()
        trans = (seg.translated_text or "").strip()

        if variant == "bilingual" and trans and orig and trans != orig:
            wrapped_tr = wrap_subtitle_lines(trans, max_visual_chars=max_chars)
            wrapped_or = wrap_subtitle_lines(orig, max_visual_chars=max_chars + 8)
            payload = (
                f"{_ass_escape(wrapped_tr)}\\N"
                f"{{\\rBilingualOrig}}{_ass_escape(wrapped_or)}"
            )
        else:
            body = _segment_text_for_variant(seg, variant, max_line_chars=max_chars)
            if not body:
                continue
            payload = _ass_escape(body)
        events.append(f"Dialogue: 0,{s_time},{e_time},Default,,0,0,0,,{payload}")

    return header + "\n".join(events) + "\n"


def render_json(project: SubtitleProject) -> str:
    data = project.model_dump()
    if isinstance(data.get("options"), dict) and "gemini_api_key" in data["options"]:
        data["options"]["gemini_api_key"] = ""
    return json.dumps(data, ensure_ascii=False, indent=2)


def export_srt(project: SubtitleProject, path: str | Path, variant: ExportVariant = "translated") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_srt(project, variant), encoding="utf-8")
    return p


def export_vtt(project: SubtitleProject, path: str | Path, variant: ExportVariant = "translated") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_vtt(project, variant), encoding="utf-8")
    return p


def export_ass(
    project: SubtitleProject,
    path: str | Path,
    variant: ExportVariant = "translated",
    font_name: str | None = None,
    opaque_box: bool = False,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        render_ass(project, variant=variant, font_name=font_name, opaque_box=opaque_box),
        encoding="utf-8",
    )
    return p


def export_json(project: SubtitleProject, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_json(project), encoding="utf-8")
    return p


def burn_subtitles_to_video(
    video_path: str | Path,
    project: SubtitleProject,
    output_mp4_path: str | Path,
    variant: ExportVariant = "translated",
    font_name: str | None = None,
    opaque_box: bool = False,
) -> Path:
    """Burn styled ASS Thai/bilingual subtitles into an H.264 MP4 using FFmpeg libass."""
    src = Path(video_path).resolve()
    dst = Path(output_mp4_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="subtrans_burn_") as tmpdir:
        tmp = Path(tmpdir)
        ass_file = tmp / "sub.ass"
        ass_file.write_text(
            render_ass(project, variant=variant, font_name=font_name, opaque_box=opaque_box),
            encoding="utf-8",
        )

        # Explicit -map 0:v:0 -map 0:a? drops QuickTime tmcd/data tracks so iPhone .MOV files mux cleanly
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-vf",
            "ass=sub.ass",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(tmp / "out.mp4"),
        ]
        proc = subprocess.run(cmd, cwd=str(tmp), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0:
            # Retry re-encoding audio to AAC in case container audio codec (e.g. Opus/PCM) isn't MP4-compatible
            cmd_retry = [
                "ffmpeg",
                "-y",
                "-i",
                str(src),
                "-map",
                "0:v:0",
                "-map",
                "0:a?",
                "-vf",
                "ass=sub.ass",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "22",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                str(tmp / "out.mp4"),
            ]
            proc = subprocess.run(
                cmd_retry, cwd=str(tmp), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
            )
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg hardsub burn failed: {proc.stderr[-600:]}")

        out_tmp = tmp / "out.mp4"
        if not out_tmp.exists() or out_tmp.stat().st_size == 0:
            raise RuntimeError("FFmpeg produced an empty burned video file.")
        shutil.move(str(out_tmp), str(dst))

    return dst
