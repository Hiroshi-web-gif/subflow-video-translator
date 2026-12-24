"""Generate a realistic multilingual demo MP4 with spoken English audio & crisp burned-in hardsubs."""

from __future__ import annotations

import asyncio
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Ground-truth subtitle segments for quantitative timestamp verification
DEMO_SEGMENTS = [
    {
        "start": 0.60,
        "end": 3.80,
        "spoken_en": "Welcome to our offline video subtitle studio.",
        "hardsub": "欢迎来到离线视频字幕工作室",
        "scene_bg": (20, 32, 48),
        "accent": (245, 166, 35),
        "title": "Scene 01 — Studio Intro",
    },
    {
        "start": 4.40,
        "end": 7.80,
        "spoken_en": "Every timestamp is captured accurately without any API quota.",
        "hardsub": "每个时间轴都精准捕捉且无配额限制",
        "scene_bg": (24, 38, 36),
        "accent": (52, 201, 152),
        "title": "Scene 02 — Precision Sync",
    },
    {
        "start": 8.40,
        "end": 11.50,
        "spoken_en": "All languages are translated smoothly into Thai right on your machine.",
        "hardsub": "所有语言都会流畅翻译成泰语字幕",
        "scene_bg": (38, 28, 22),
        "accent": (235, 152, 52),
        "title": "Scene 03 — Local Thai AI",
    },
]

TOTAL_DURATION = 12.2


def _find_cjk_font() -> str | None:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    try:
        out = subprocess.check_output(
            ["fc-list", ":lang=zh", "file"], stderr=subprocess.DEVNULL, text=True, timeout=5
        )
        for line in out.splitlines():
            p = line.split(":", 1)[0].strip()
            if p and Path(p).exists():
                return p
    except Exception:
        pass
    return None


def _find_latin_font() -> str | None:
    for c in [
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if Path(c).exists():
            return c
    return None


async def _try_edge_tts(text: str, out_mp3: Path, voice: str = "en-US-AriaNeural") -> bool:
    try:
        import edge_tts

        comm = edge_tts.Communicate(text, voice=voice)
        await comm.save(str(out_mp3))
        return out_mp3.exists() and out_mp3.stat().st_size > 200
    except Exception:
        return False


def _render_frame(
    width: int,
    height: int,
    t: float,
    latin_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    cjk_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    small_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    include_hardsub: bool = True,
) -> Image.Image:
    # Select scene styling
    active_seg = None
    for seg in DEMO_SEGMENTS:
        if seg["start"] <= t < seg["end"]:
            active_seg = seg
            break
    if active_seg is not None:
        bg = active_seg["scene_bg"]
        accent = active_seg["accent"]
        title = active_seg["title"]
    else:
        bg = (16, 18, 24)
        accent = (120, 130, 145)
        title = "SubFlow Offline Test Reel"

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    # Subtle ambient visual stripe so the video feels alive
    bar_x = int((t / TOTAL_DURATION) * width)
    draw.rectangle([(0, 0), (width, 6)], fill=(38, 42, 52))
    draw.rectangle([(0, 0), (bar_x, 6)], fill=accent)

    # Subtle geometric decoration in upper canvas (never inside bottom subtitle ROI)
    cx = int(width * 0.5)
    cy = int(height * 0.36)
    pulse = 18 * ((t * 1.6) % 1.0)
    draw.ellipse(
        [(cx - 90 - pulse, cy - 90 - pulse), (cx + 90 + pulse, cy + 90 + pulse)],
        outline=accent,
        width=3,
    )
    draw.ellipse([(cx - 56, cy - 56), (cx + 56, cy + 56)], fill=(25, 29, 38), outline=accent, width=2)

    # Scene title and live clock above subtitle area
    bbox_t = draw.textbbox((0, 0), title, font=latin_font)
    tw = bbox_t[2] - bbox_t[0]
    draw.text(((width - tw) // 2, int(height * 0.14)), title, font=latin_font, fill=(242, 240, 232))

    clock = f"{t:05.2f}s / {TOTAL_DURATION:05.2f}s"
    bbox_c = draw.textbbox((0, 0), clock, font=small_font)
    cw = bbox_c[2] - bbox_c[0]
    draw.text(((width - cw) // 2, int(height * 0.34)), clock, font=small_font, fill=accent)

    # Burned-in crisp hardsub inside standard lower ROI (y ~ 0.78..0.92)
    if include_hardsub and active_seg is not None:
        sub_text = active_seg["hardsub"]
        bbox_s = draw.textbbox((0, 0), sub_text, font=cjk_font)
        sw = bbox_s[2] - bbox_s[0]
        sh = bbox_s[3] - bbox_s[1]
        sx = (width - sw) // 2
        sy = int(height * 0.80)
        pad_x, pad_y = 26, 12
        draw.rounded_rectangle(
            [(sx - pad_x, sy - pad_y), (sx + sw + pad_x, sy + sh + pad_y + 6)],
            radius=10,
            fill=(10, 12, 16),
        )
        draw.text((sx, sy), sub_text, font=cjk_font, fill=(255, 255, 255))

    return img


def generate_demo_video(
    output_mp4: str | Path,
    ground_truth_json: str | Path | None = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 24,
    include_hardsub: bool = True,
    with_speech: bool = True,
) -> Path:
    """Create a real 12.2s MP4 with spoken English dialogue + Chinese burned-in hardsubs."""
    out_path = Path(output_mp4).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cjk_font_path = _find_cjk_font()
    latin_font_path = _find_latin_font()
    cjk_font = ImageFont.truetype(cjk_font_path, 44) if cjk_font_path else ImageFont.load_default()
    latin_font = ImageFont.truetype(latin_font_path, 38) if latin_font_path else ImageFont.load_default()
    small_font = ImageFont.truetype(latin_font_path, 26) if latin_font_path else ImageFont.load_default()

    with tempfile.TemporaryDirectory(prefix="subtrans_demo_") as tmpdir:
        tmp = Path(tmpdir)
        frames_dir = tmp / "frames"
        frames_dir.mkdir()

        total_frames = int(round(TOTAL_DURATION * fps))
        for i in range(total_frames):
            t = i / fps
            img = _render_frame(
                width, height, t, latin_font, cjk_font, small_font, include_hardsub=include_hardsub
            )
            img.save(frames_dir / f"frame_{i:04d}.png")

        # Synthesize timed spoken audio segments (edge-tts when online, soft tone fallback otherwise)
        audio_inputs: list[tuple[float, Path]] = []
        if with_speech:
            for idx, seg in enumerate(DEMO_SEGMENTS):
                mp3 = tmp / f"seg_{idx}.mp3"
                ok = False
                try:
                    ok = asyncio.run(asyncio.wait_for(_try_edge_tts(seg["spoken_en"], mp3), timeout=15.0))
                except Exception:
                    ok = False
                if ok:
                    audio_inputs.append((seg["start"], mp3))

        if audio_inputs:
            cmd = [
                "ffmpeg",
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(frames_dir / "frame_%04d.png"),
            ]
            for _, mp3 in audio_inputs:
                cmd += ["-i", str(mp3)]

            # Delay each spoken clip to exact ground-truth start time (milliseconds) and mix
            filter_parts: list[str] = []
            mix_labels: list[str] = []
            for idx, (st, _) in enumerate(audio_inputs, start=1):
                delay_ms = int(round(st * 1000))
                lbl = f"a{idx}"
                filter_parts.append(
                    f"[{idx}:a]adelay={delay_ms}|{delay_ms},apad=whole_dur={TOTAL_DURATION}[{lbl}]"
                )
                mix_labels.append(f"[{lbl}]")
            filter_complex = (
                ";".join(filter_parts)
                + f";{''.join(mix_labels)}amix=inputs={len(audio_inputs)}:normalize=0[aout]"
            )
            cmd += [
                "-filter_complex",
                filter_complex,
                "-map",
                "0:v",
                "-map",
                "[aout]",
                "-t",
                str(TOTAL_DURATION),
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
                str(out_path),
            ]
        else:
            # Silent video track (useful when testing pure OCR or offline environments without TTS)
            cmd = [
                "ffmpeg",
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(frames_dir / "frame_%04d.png"),
                "-f",
                "lavfi",
                "-t",
                str(TOTAL_DURATION),
                "-i",
                "anullsrc=r=16000:cl=mono",
                "-shortest",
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
                "-movflags",
                "+faststart",
                str(out_path),
            ]

        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Demo video FFmpeg error: {proc.stderr[-500:]}")

    if ground_truth_json:
        gt_path = Path(ground_truth_json)
        gt_path.parent.mkdir(parents=True, exist_ok=True)
        gt_path.write_text(json.dumps(DEMO_SEGMENTS, ensure_ascii=False, indent=2), encoding="utf-8")

    return out_path


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent / "data" / "demo"
    out = generate_demo_video(base / "demo_multilingual.mp4", base / "ground_truth.json")
    print(f"Generated demo video at: {out}")
