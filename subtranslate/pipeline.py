"""End-to-end video probing, extraction, offline translation, and batch directory pipeline."""

from __future__ import annotations

import json
import logging
import subprocess
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import cv2

from .exporter import burn_subtitles_to_video, export_ass, export_json, export_srt, export_vtt
from .hybrid_extractor import HybridExtractor
from .models import ExportVariant, ProcessOptions, SubtitleProject
from .ocr_extractor import HardsubOCRExtractor
from .speech_extractor import SpeechExtractor, has_audio_stream
from .translator import SubtitleTranslator

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float, str], None]

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ts", ".flv"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def probe_video(video_path: str | Path) -> dict[str, object]:
    """Probe duration, resolution, fps, and audio track presence via ffprobe + OpenCV."""
    path = Path(video_path)
    duration = 0.0
    width = 1280
    height = 720
    fps = 30.0
    audio_present = has_audio_stream(path)

    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=20,
        )
        data = json.loads(out)
        fmt_dur = data.get("format", {}).get("duration")
        if fmt_dur:
            duration = float(fmt_dur)
        for st in data.get("streams", []):
            if st.get("codec_type") == "video":
                width = int(st.get("width") or width)
                height = int(st.get("height") or height)
                rotation = 0
                rot_tag = (st.get("tags") or {}).get("rotate")
                if rot_tag is not None:
                    try:
                        rotation = int(round(float(rot_tag)))
                    except (TypeError, ValueError):
                        rotation = 0
                if rotation == 0:
                    for sd in st.get("side_data_list") or []:
                        if "rotation" in sd:
                            try:
                                rotation = int(round(float(sd["rotation"])))
                                break
                            except (TypeError, ValueError):
                                pass
                if abs(rotation) % 180 == 90:
                    width, height = height, width
                r_fps = st.get("r_frame_rate") or st.get("avg_frame_rate") or "30/1"
                if "/" in r_fps:
                    num, den = r_fps.split("/", 1)
                    if float(den) > 0:
                        fps = float(num) / float(den)
                else:
                    fps = float(r_fps)
                break
    except Exception as exc:
        logger.debug("ffprobe fallback to OpenCV for %s: %s", path, exc)
        cap = cv2.VideoCapture(str(path))
        if cap.isOpened():
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or width)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or height)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
            frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if fps > 0 and frames > 0:
                duration = frames / fps
            cap.release()

    return {
        "duration": round(max(0.0, duration), 3),
        "width": max(1, width),
        "height": max(1, height),
        "fps": round(fps if 1.0 <= fps <= 240.0 else 30.0, 3),
        "has_audio": audio_present,
    }


def extract_and_translate(
    project: SubtitleProject,
    options: ProcessOptions,
    progress_cb: ProgressCallback | None = None,
) -> SubtitleProject:
    """Run extraction (speech/ocr/hybrid) and offline translation onto an existing project."""
    vpath = Path(project.video_path)
    if not vpath.exists():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    def _emit(stage: str, pct: float, msg: str) -> None:
        if progress_cb:
            progress_cb(stage, max(0.0, min(100.0, round(pct, 1))), msg)

    _emit("prepare", 3.0, "กำลังตรวจสอบข้อมูลวิดีโอ...")
    meta = probe_video(vpath)
    duration = float(meta["duration"])

    # Phase 0: Optional Gemini Vision frame analysis (normal + mature/NSFW classification & scene context)
    visual_result = None
    vision_model_used = ""
    visual_ctx_hint = None
    from .translator import resolve_gemini_api_key
    from .vision_gemini import GeminiVisionAnalyzer, visual_result_to_translation_context

    active_gem_key = resolve_gemini_api_key(options.gemini_api_key)
    if options.visual_analysis and active_gem_key:
        try:
            _emit("vision", 4.5, "กำลังวิเคราะห์เนื้อหาในภาพและฉาก (ปกติ / NSFW) ด้วย Gemini Vision...")
            vis_analyzer = GeminiVisionAnalyzer(
                api_key=active_gem_key,
                preferred_model=options.gemini_model,
            )
            visual_result = vis_analyzer.analyze_video(
                vpath,
                max_frames=options.vision_max_frames,
                target_lang=options.target_lang,
                status_cb=lambda m: _emit("vision", 7.0, m),
            )
            vision_model_used = visual_result.model_used
            visual_ctx_hint = visual_result_to_translation_context(visual_result)
            _emit(
                "vision",
                9.5,
                f"วิเคราะห์ภาพสำเร็จ ({visual_result.rating_label_th} · โมเดล: {vision_model_used})",
            )
        except Exception as exc:
            logger.warning("Gemini Vision frame analysis skipped (%s); continuing with audio/OCR.", exc)
            _emit("vision", 9.0, f"ข้ามการวิเคราะห์ภาพชั่วคราว ({exc})")

    # Phase 1: extraction (10% -> 64%)
    def _ext_cb(stage: str, frac: float, msg: str) -> None:
        _emit(stage, 10.0 + frac * 54.0, msg)

    speech_model_used = ""
    if options.mode == "speech":
        sp_ext = SpeechExtractor()
        segments, det_lang = sp_ext.extract(
            vpath, options, duration=duration, progress_cb=_ext_cb
        )
        speech_model_used = ", ".join(getattr(sp_ext, "last_models_used", []))
        if not segments:
            _emit("ocr", 45.0, "ไม่พบเสียงพูดในคลิป — กำลังสแกนซับฝังบนภาพ (OCR) สำรองอัตโนมัติ...")
            segments, det_lang = HardsubOCRExtractor().extract(vpath, options, progress_cb=_ext_cb)
            if segments:
                speech_model_used = "ocr-fallback"
    elif options.mode == "ocr":
        segments, det_lang = HardsubOCRExtractor().extract(vpath, options, progress_cb=_ext_cb)
        speech_model_used = "ocr"
    else:
        hy_ext = HybridExtractor()
        segments, det_lang = hy_ext.extract(
            vpath, options, duration=duration, progress_cb=_ext_cb
        )
        speech_model_used = ", ".join(hy_ext.last_speech_models_used) or ("ocr" if segments else "")

    # Phase 2: translation + whole-clip context polishing (65% -> 96%)
    translator_model_used = ""
    story_summary = ""
    if segments:
        def _tr_cb(stage: str, frac: float, msg: str) -> None:
            _emit(stage, 65.0 + frac * 31.0, msg)

        tr = SubtitleTranslator()
        segments = tr.translate_segments(
            segments,
            options,
            progress_cb=_tr_cb,
            context_hint=visual_ctx_hint,
        )
        translator_model_used = ", ".join(tr.last_models_used)
        story_summary = tr.last_story_summary
    else:
        _emit("translate", 96.0, "ไม่พบข้อความซับไตเติลในช่วงที่เลือก")

    if not story_summary and visual_result and visual_result.scene_summary:
        story_summary = f"[{visual_result.rating_label_th}] {visual_result.scene_summary}"

    updated = project.model_copy(
        update={
            "duration": duration,
            "width": int(meta["width"]),
            "height": int(meta["height"]),
            "fps": float(meta["fps"]),
            "has_audio": bool(meta["has_audio"]),
            "detected_lang": det_lang or (segments[0].detected_lang if segments else ""),
            "target_lang": options.target_lang,
            "mode": options.mode,
            "segments": segments,
            "options": options,
            "burned_video_path": None,
            "speech_model_used": speech_model_used,
            "translator_model_used": translator_model_used,
            "vision_model_used": vision_model_used,
            "story_summary": story_summary,
            "visual_analysis": visual_result,
            "updated_at": _now_iso(),
        }
    )
    _emit("done", 100.0, f"เสร็จสมบูรณ์! พบ {len(segments)} ช่วงเวลา")
    return updated


def process_video(
    video_path: str | Path,
    options: ProcessOptions | None = None,
    output_dir: str | Path | None = None,
    formats: Iterable[str] = ("srt", "vtt", "json"),
    burn_video: bool = False,
    variant: ExportVariant = "translated",
    progress_cb: ProgressCallback | None = None,
) -> tuple[SubtitleProject, list[Path]]:
    """Run full pipeline on one video file and write requested export artifacts."""
    vpath = Path(video_path).resolve()
    opts = options or ProcessOptions()
    if opts.bilingual and variant == "translated":
        variant = "bilingual"

    meta = probe_video(vpath)
    proj = SubtitleProject(
        project_id=uuid.uuid4().hex[:10],
        video_filename=vpath.name,
        video_path=str(vpath),
        duration=float(meta["duration"]),
        width=int(meta["width"]),
        height=int(meta["height"]),
        fps=float(meta["fps"]),
        has_audio=bool(meta["has_audio"]),
        target_lang=opts.target_lang,
        mode=opts.mode,
        options=opts,
        created_at=_now_iso(),
        updated_at=_now_iso(),
    )

    proj = extract_and_translate(proj, opts, progress_cb=progress_cb)

    out_dir = Path(output_dir).resolve() if output_dir else vpath.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = vpath.stem
    suffix = f".{opts.target_lang}" if variant != "original" else ".orig"
    if variant == "bilingual":
        suffix = f".bi_{opts.target_lang}"

    written: list[Path] = []
    for fmt in formats:
        f = fmt.lower().strip().lstrip(".")
        if f == "srt":
            written.append(export_srt(proj, out_dir / f"{stem}{suffix}.srt", variant=variant))
        elif f == "vtt":
            written.append(export_vtt(proj, out_dir / f"{stem}{suffix}.vtt", variant=variant))
        elif f == "ass":
            written.append(
                export_ass(
                    proj,
                    out_dir / f"{stem}{suffix}.ass",
                    variant=variant,
                    opaque_box=opts.opaque_box,
                )
            )
        elif f == "json":
            written.append(export_json(proj, out_dir / f"{stem}{suffix}.json"))

    if burn_video:
        if progress_cb:
            progress_cb("burn", 97.0, "กำลังฝังซับไตเติลภาษาไทยลงในวิดีโอ...")
        burned = out_dir / f"{stem}{suffix}.mp4"
        burn_subtitles_to_video(
            vpath, proj, burned, variant=variant, opaque_box=opts.opaque_box
        )
        proj = proj.model_copy(update={"burned_video_path": str(burned)})
        written.append(burned)

    return proj, written


@dataclass
class BatchItemResult:
    video_path: Path
    status: str  # ok | skipped | error
    segments: int = 0
    detected_lang: str = ""
    outputs: list[Path] | None = None
    error: str = ""


def discover_videos(input_path: str | Path) -> list[Path]:
    p = Path(input_path).resolve()
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted(
            f for f in p.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
        )
    raise FileNotFoundError(f"Input path does not exist: {p}")


def process_batch(
    input_path: str | Path,
    options: ProcessOptions | None = None,
    output_dir: str | Path | None = None,
    formats: Iterable[str] = ("srt", "vtt", "json"),
    burn_video: bool = False,
    variant: ExportVariant = "translated",
    skip_existing: bool = False,
    progress_cb: Callable[[Path, str, float, str], None] | None = None,
) -> list[BatchItemResult]:
    """Process a single video or directory of videos with per-file error isolation."""
    opts = options or ProcessOptions()
    videos = discover_videos(input_path)
    results: list[BatchItemResult] = []
    effective_variant: ExportVariant = "bilingual" if (opts.bilingual and variant == "translated") else variant
    suffix = f".{opts.target_lang}" if effective_variant != "original" else ".orig"
    if effective_variant == "bilingual":
        suffix = f".bi_{opts.target_lang}"

    for vpath in videos:
        target_dir = Path(output_dir).resolve() if output_dir else vpath.parent
        sentinel = target_dir / f"{vpath.stem}{suffix}.srt"
        if skip_existing and sentinel.exists():
            results.append(BatchItemResult(video_path=vpath, status="skipped", outputs=[sentinel]))
            continue

        try:
            def _cb(stage: str, pct: float, msg: str, vp: Path = vpath) -> None:
                if progress_cb:
                    progress_cb(vp, stage, pct, msg)

            proj, written = process_video(
                vpath,
                options=opts,
                output_dir=target_dir,
                formats=formats,
                burn_video=burn_video,
                variant=effective_variant,
                progress_cb=_cb,
            )
            results.append(
                BatchItemResult(
                    video_path=vpath,
                    status="ok",
                    segments=len(proj.segments),
                    detected_lang=proj.detected_lang,
                    outputs=written,
                )
            )
        except Exception as exc:
            logger.exception("Failed processing %s", vpath)
            results.append(BatchItemResult(video_path=vpath, status="error", error=str(exc)))
    return results
