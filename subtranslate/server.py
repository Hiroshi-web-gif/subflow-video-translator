"""FastAPI server for the interactive SubFlow Video Subtitle Translation Studio."""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .exporter import (
    burn_subtitles_to_video,
    detect_thai_fonts,
    pick_default_thai_font,
    render_ass,
    render_json,
    render_srt,
    render_vtt,
)
from .ingest import auto_roi_for_aspect, download_video_from_url
from .languages import SUPPORTED_LANGUAGES
from .models import (
    ExportVariant,
    JobStatus,
    ProcessOptions,
    SubtitleProject,
    SubtitleSegment,
    VisualAnalysisResult,
)
from .pipeline import VIDEO_EXTENSIONS, extract_and_translate, probe_video
from .runtime import detect_ct2_device
from .segmenter import ensure_non_overlapping, shift_segments
from . import __version__
from .translator import (
    NLLB_REPOS,
    SubtitleTranslator,
    check_gemini_available,
    check_ollama_available,
)
from .vision_gemini import (
    GEMINI_VISION_MODELS,
    IMAGE_EXTENSIONS,
    GeminiVisionAnalyzer,
    ProhibitedContentError,
    visual_result_to_translation_context,
)

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
WEB_DIR = Path(__file__).resolve().parent / "web"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="SubFlow — Video Subtitle Studio", version=__version__)

# Thread pool for CPU-intensive extraction/translation/FFmpeg jobs
_EXECUTOR = ThreadPoolExecutor(max_workers=2)
_STATE_LOCK = threading.Lock()
_PROJECTS: dict[str, SubtitleProject] = {}
_JOBS: dict[str, JobStatus] = {}
_PROJECT_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,32}$")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _project_dir(project_id: str) -> Path:
    if not _PROJECT_ID_RE.fullmatch(project_id or ""):
        raise HTTPException(status_code=400, detail="Invalid project ID")
    return UPLOADS_DIR / project_id


def _project_json_path(project_id: str) -> Path:
    return _project_dir(project_id) / "project.json"


def _sanitize_project_secrets(project: SubtitleProject) -> SubtitleProject:
    """Never persist or return raw API keys inside project payloads."""
    if project.options and project.options.gemini_api_key:
        clean_opts = project.options.model_copy(update={"gemini_api_key": ""})
        return project.model_copy(update={"options": clean_opts})
    return project


def _save_project(project: SubtitleProject) -> SubtitleProject:
    clean_proj = _sanitize_project_secrets(project)
    pdir = _project_dir(clean_proj.project_id)
    pdir.mkdir(parents=True, exist_ok=True)
    _project_json_path(clean_proj.project_id).write_text(
        json.dumps(clean_proj.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with _STATE_LOCK:
        _PROJECTS[clean_proj.project_id] = clean_proj
    return clean_proj


def _load_project(project_id: str) -> SubtitleProject:
    _project_dir(project_id)  # validate project_id format
    with _STATE_LOCK:
        if project_id in _PROJECTS:
            return _PROJECTS[project_id]
    pjson = _project_json_path(project_id)
    if not pjson.exists():
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found")
    data = json.loads(pjson.read_text(encoding="utf-8"))
    proj = _sanitize_project_secrets(SubtitleProject.model_validate(data))
    with _STATE_LOCK:
        _PROJECTS[project_id] = proj
    return proj


def _set_job(project_id: str, status: JobStatus) -> None:
    with _STATE_LOCK:
        _JOBS[project_id] = status


def _get_job(project_id: str) -> JobStatus:
    with _STATE_LOCK:
        return _JOBS.get(project_id, JobStatus())


class SaveSegmentsRequest(BaseModel):
    segments: list[SubtitleSegment]
    auto_sort: bool = True
    shift_ms: float | None = None


class RetranslateRequest(BaseModel):
    segment_id: int | None = None
    source_lang: str | None = None
    target_lang: str = "th"
    translator_engine: Literal[
        "gemini-auto",
        "gemini-free-auto",
        "gemini-3.5-flash-lite",
        "nllb-600m",
        "nllb-1.3b",
        "ollama",
        "none",
    ] = "gemini-auto"
    gemini_model: str = "auto"
    gemini_api_key: str = ""
    ollama_model: str = "qwen2.5:7b"
    ollama_url: str = "http://localhost:11434"
    glossary: dict[str, str] | None = None


class BurnRequest(BaseModel):
    variant: ExportVariant = "translated"
    font_name: str | None = None
    opaque_box: bool = False


class ImportUrlRequest(BaseModel):
    url: str


@app.get("/api/health")
def api_health() -> dict[str, object]:
    return {"status": "ok", "version": __version__}


@app.get("/api/capabilities")
def api_capabilities() -> dict[str, object]:
    gemini = check_gemini_available()
    ollama = check_ollama_available()
    fonts = detect_thai_fonts()
    device, compute_type = detect_ct2_device()
    return {
        "languages": SUPPORTED_LANGUAGES,
        "whisper_models": ["auto", "tiny", "base", "small", "medium", "large-v3-turbo", "large-v3"],
        "speech_engines": [
            {
                "id": "whisper+gemini",
                "label": "Whisper + Gemini Audio เก็บตกเสียงเบา/เสียงแหบ (แนะนำสูงสุด)",
            },
            {
                "id": "gemini-audio",
                "label": "Gemini Audio ฟังเสียงจริงทั้งคลิป (สุดยอดสำหรับเสียงแหบ/กระซิบ/เพลงกลบ)",
            },
            {
                "id": "whisper",
                "label": "Faster-Whisper ออฟไลน์ + ขยายเสียงพูด (ฟรี 100% ไม่ใช้คีย์)",
            },
        ],
        "translators": [
            {
                "id": "gemini-auto",
                "label": "Gemini Auto (แนะนำสูงสุด · ลองทุกรุ่นเสียเงิน→ฟรี อ่านทั้งคลิป+เกลาคำ สลับอัตโนมัติเมื่อติดโควต้า)",
                "available": True,
                "key_configured": bool(gemini["available"]),
                "models_count": gemini["models_count"],
            },
            {
                "id": "gemini-free-auto",
                "label": "Gemini Free Auto (เน้นรุ่นฟรีทุกตัว → อ่านทั้งคลิป+เกลาคำ สลับอัตโนมัติเมื่อติดโควต้า)",
                "available": True,
                "key_configured": bool(gemini["available"]),
            },
            {
                "id": "gemini-3.5-flash-lite",
                "label": "Gemini 3.5 Flash-Lite (เริ่มรุ่นประหยัดโควต้า → สลับรุ่นอื่นอัตโนมัติถ้าติดโควต้า)",
                "available": True,
                "key_configured": bool(gemini["available"]),
                "model": "gemini-3.5-flash-lite",
            },
            {
                "id": "nllb-600m",
                "label": "NLLB-200 600M (ฟรีออฟไลน์ 100% ไม่ต้องใช้คีย์)",
                "available": True,
                "repo": NLLB_REPOS["nllb-600m"],
            },
            {
                "id": "nllb-1.3b",
                "label": "NLLB-200 1.3B (ออฟไลน์ละเอียดขึ้น · ใช้ RAM เพิ่ม)",
                "available": True,
                "repo": NLLB_REPOS["nllb-1.3b"],
            },
            {
                "id": "ollama",
                "label": "Ollama Local LLM (เชื่อมต่อเครื่องของคุณ)",
                "available": bool(ollama["available"]),
                "models": ollama["models"],
            },
            {
                "id": "none",
                "label": "ไม่แปล (เก็บข้อความต้นฉบับและ Time Stamp)",
                "available": True,
            },
        ],
        "gemini": gemini,
        "vision_models": ["auto", *GEMINI_VISION_MODELS],
        "ollama": ollama,
        "device_info": {"device": device, "compute_type": compute_type},
        "thai_fonts": fonts[:12],
        "default_thai_font": pick_default_thai_font(),
    }


@app.get("/api/projects")
def api_list_projects() -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    for pjson in sorted(UPLOADS_DIR.glob("*/project.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            proj = SubtitleProject.model_validate_json(pjson.read_text(encoding="utf-8"))
            items.append(
                {
                    "project_id": proj.project_id,
                    "video_filename": proj.video_filename,
                    "duration": proj.duration,
                    "detected_lang": proj.detected_lang,
                    "segment_count": len(proj.segments),
                    "mode": proj.mode,
                    "updated_at": proj.updated_at,
                }
            )
        except Exception:
            continue
    return items[:25]


def _build_project_from_file(project_id: str, vpath: Path, filename: str, ocr_fps: float = 5.0) -> SubtitleProject:
    meta = probe_video(vpath)
    width = int(meta["width"])
    height = int(meta["height"])
    now = _now_iso()
    auto_roi = auto_roi_for_aspect(width, height)
    has_gem = bool(check_gemini_available()["available"])
    default_tr = "gemini-auto" if has_gem else "nllb-600m"
    default_sp = "whisper+gemini" if has_gem else "whisper"
    project = SubtitleProject(
        project_id=project_id,
        video_filename=filename,
        video_path=str(vpath),
        duration=float(meta["duration"]),
        width=width,
        height=height,
        fps=float(meta["fps"]),
        has_audio=bool(meta["has_audio"]),
        target_lang="th",
        mode="hybrid",
        options=ProcessOptions(
            roi=auto_roi,
            speech_engine=default_sp,
            vocal_enhance=True,
            whisper_model="auto",
            translator_engine=default_tr,
            ocr_fps=ocr_fps,
        ),
        created_at=now,
        updated_at=now,
    )
    _save_project(project)
    _set_job(project_id, JobStatus(state="idle", message="พร้อมเริ่มจับเวลาและแปลซับ"))
    return project


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)) -> SubtitleProject:
    filename = Path(file.filename or "video.mp4").name
    suffix = Path(filename).suffix.lower() or ".mp4"
    project_id = uuid.uuid4().hex[:10]
    pdir = _project_dir(project_id)
    pdir.mkdir(parents=True, exist_ok=True)
    vpath = pdir / f"source{suffix}"

    with vpath.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    if not vpath.exists() or vpath.stat().st_size == 0:
        shutil.rmtree(pdir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="ไฟล์วิดีโอที่อัปโหลดว่างเปล่า")

    return _build_project_from_file(project_id, vpath, filename)


@app.post("/api/import-url")
def api_import_url(body: ImportUrlRequest) -> SubtitleProject:
    url = (body.url or "").strip()
    if not url:
        raise HTTPException(status_code=400, detail="กรุณาระบุลิงก์วิดีโอ")
    project_id = uuid.uuid4().hex[:10]
    pdir = _project_dir(project_id)
    try:
        vpath, filename = download_video_from_url(url, pdir)
    except ValueError as exc:
        shutil.rmtree(pdir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        shutil.rmtree(pdir, ignore_errors=True)
        raise HTTPException(status_code=502, detail=f"ไม่สามารถดาวน์โหลดวิดีโอจากลิงก์ได้: {exc}") from exc
    return _build_project_from_file(project_id, vpath, filename)


@app.post("/api/demo")
def api_create_demo() -> SubtitleProject:
    """Create or reuse a realistic multilingual demo video (English speech + Chinese hardsub)."""
    import importlib.util

    demo_script = ROOT_DIR / "scripts" / "generate_demo_video.py"
    demo_cache = DATA_DIR / "demo" / "demo_multilingual.mp4"
    if not demo_cache.exists() or demo_cache.stat().st_size < 10_000:
        spec = importlib.util.spec_from_file_location("generate_demo_video", str(demo_script))
        if spec is None or spec.loader is None:
            raise HTTPException(status_code=500, detail="Demo generator script missing")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.generate_demo_video(demo_cache, DATA_DIR / "demo" / "ground_truth.json")

    project_id = uuid.uuid4().hex[:10]
    pdir = _project_dir(project_id)
    pdir.mkdir(parents=True, exist_ok=True)
    vpath = pdir / "source.mp4"
    shutil.copy2(demo_cache, vpath)

    project = _build_project_from_file(project_id, vpath, "demo_multilingual.mp4", ocr_fps=10.0)
    _set_job(project_id, JobStatus(state="idle", message="โหลดวิดีโอตัวอย่างเรียบร้อย กดเริ่มประมวลผลได้ทันที"))
    return project


@app.get("/api/projects/{project_id}")
def api_get_project(project_id: str) -> SubtitleProject:
    return _load_project(project_id)


@app.get("/api/projects/{project_id}/video")
def api_get_video(project_id: str) -> FileResponse:
    proj = _load_project(project_id)
    vpath = Path(proj.video_path)
    if not vpath.exists():
        raise HTTPException(status_code=404, detail="Video file missing")
    return FileResponse(path=str(vpath), filename=proj.video_filename)


@app.get("/api/projects/{project_id}/status")
def api_get_status(project_id: str) -> JobStatus:
    _load_project(project_id)
    return _get_job(project_id)


@app.post("/api/projects/{project_id}/process")
def api_process_project(project_id: str, options: ProcessOptions) -> JobStatus:
    project = _load_project(project_id)
    if _get_job(project_id).state in ("queued", "running"):
        raise HTTPException(status_code=409, detail="โปรเจคนี้กำลังประมวลผลอยู่ กรุณารอสักครู่")
    status = JobStatus(state="queued", stage="queue", progress=1.0, message="กำลังเข้าคิวประมวลผล...")
    _set_job(project_id, status)

    def _run() -> None:
        try:
            _set_job(project_id, JobStatus(state="running", stage="start", progress=2.0, message="เริ่มต้นทำงาน..."))

            def _cb(stage: str, pct: float, msg: str) -> None:
                _set_job(
                    project_id,
                    JobStatus(state="running", stage=stage, progress=pct, message=msg),
                )

            updated = extract_and_translate(project, options, progress_cb=_cb)
            _save_project(updated)
            _set_job(
                project_id,
                JobStatus(
                    state="completed",
                    stage="done",
                    progress=100.0,
                    message=f"สำเร็จ! จับได้ {len(updated.segments)} ช่วงเวลาและแปลเรียบร้อย",
                ),
            )
        except Exception as exc:
            logger.exception("Processing failed for project %s", project_id)
            _set_job(
                project_id,
                JobStatus(
                    state="error",
                    stage="error",
                    progress=0.0,
                    message="เกิดข้อผิดพลาดระหว่างประมวลผล",
                    error=str(exc),
                ),
            )

    _EXECUTOR.submit(_run)
    return status


@app.put("/api/projects/{project_id}/segments")
def api_save_segments(project_id: str, body: SaveSegmentsRequest) -> SubtitleProject:
    project = _load_project(project_id)
    segs = body.segments
    if body.shift_ms is not None and body.shift_ms != 0:
        segs = shift_segments(segs, body.shift_ms)
    if body.auto_sort:
        segs = ensure_non_overlapping(segs, min_duration=0.10, gap=0.01)
    else:
        segs = [s.model_copy(update={"id": i + 1}) for i, s in enumerate(segs)]

    updated = project.model_copy(
        update={"segments": segs, "burned_video_path": None, "updated_at": _now_iso()}
    )
    _save_project(updated)
    return updated


@app.post("/api/projects/{project_id}/retranslate")
def api_retranslate(project_id: str, body: RetranslateRequest) -> SubtitleProject:
    project = _load_project(project_id)
    eff_glossary = body.glossary if body.glossary is not None else project.options.glossary
    opts = project.options.model_copy(
        update={
            "source_lang": body.source_lang or project.options.source_lang,
            "target_lang": body.target_lang,
            "translator_engine": body.translator_engine,
            "gemini_model": body.gemini_model or "auto",
            "gemini_api_key": body.gemini_api_key,
            "ollama_model": body.ollama_model,
            "ollama_url": body.ollama_url,
            "glossary": eff_glossary,
        }
    )
    translator = SubtitleTranslator()
    vis_ctx = visual_result_to_translation_context(project.visual_analysis)
    if body.segment_id is not None:
        ctx_hint: dict[str, object] = dict(vis_ctx or {})
        if project.story_summary:
            ctx_hint["summary"] = project.story_summary
        neighbors = [
            {"id": s.id, "orig": s.text, "thai": s.translated_text}
            for s in project.segments
            if s.id != body.segment_id and abs(s.id - body.segment_id) <= 3 and s.translated_text
        ]
        if neighbors:
            ctx_hint["surrounding_lines"] = neighbors

        new_segs: list[SubtitleSegment] = []
        for seg in project.segments:
            if seg.id == body.segment_id:
                tr = translator.translate_segments(
                    [seg], opts, use_cache=False, context_hint=ctx_hint or None
                )[0]
                new_segs.append(tr)
            else:
                new_segs.append(seg)
    else:
        new_segs = translator.translate_segments(project.segments, opts, use_cache=False, context_hint=vis_ctx)

    updated = project.model_copy(
        update={
            "segments": new_segs,
            "target_lang": opts.target_lang,
            "options": opts.model_copy(update={"gemini_api_key": ""}),
            "burned_video_path": None,
            "translator_model_used": ", ".join(translator.last_models_used) or project.translator_model_used,
            "story_summary": translator.last_story_summary or project.story_summary,
            "updated_at": _now_iso(),
        }
    )
    return _save_project(updated)


class ProjectVisionRequest(BaseModel):
    gemini_api_key: str = ""
    gemini_model: str = "auto"
    max_frames: int = 6
    custom_prompt: str = ""
    target_lang: str = "th"


@app.post("/api/projects/{project_id}/analyze-vision")
def api_project_analyze_vision(project_id: str, body: ProjectVisionRequest) -> SubtitleProject:
    project = _load_project(project_id)
    vpath = Path(project.video_path)
    if not vpath.is_file():
        raise HTTPException(status_code=404, detail="ไม่พบไฟล์วิดีโอของโปรเจค")
    try:
        analyzer = GeminiVisionAnalyzer(
            api_key=body.gemini_api_key,
            preferred_model=body.gemini_model or "auto",
        )
        vis = analyzer.analyze_video(
            vpath,
            max_frames=max(1, min(16, int(body.max_frames or 6))),
            custom_prompt=body.custom_prompt,
            target_lang=body.target_lang or project.target_lang or "th",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ProhibitedContentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"วิเคราะห์ภาพไม่สำเร็จ: {exc}") from exc

    summary = project.story_summary or (f"[{vis.rating_label_th}] {vis.scene_summary}" if vis.scene_summary else "")
    updated = project.model_copy(
        update={
            "visual_analysis": vis,
            "vision_model_used": vis.model_used,
            "story_summary": summary,
            "updated_at": _now_iso(),
        }
    )
    return _save_project(updated)


@app.post("/api/vision/analyze")
async def api_vision_analyze_upload(
    file: UploadFile = File(...),
    gemini_api_key: str = Form(""),
    gemini_model: str = Form("auto"),
    max_frames: int = Form(6),
    custom_prompt: str = Form(""),
    target_lang: str = Form("th"),
) -> VisualAnalysisResult:
    import tempfile

    orig_name = Path(file.filename or "upload.jpg").name
    ext = Path(orig_name).suffix.lower()
    allowed_exts = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"รองรับเฉพาะไฟล์รูปภาพ ({', '.join(sorted(IMAGE_EXTENSIONS))}) หรือวิดีโอ ({', '.join(sorted(VIDEO_EXTENSIONS))})",
        )

    with tempfile.TemporaryDirectory(prefix="subflow_vis_up_") as tmpdir:
        dst = Path(tmpdir) / f"media{ext}"
        total_bytes = 0
        max_bytes = 350 * 1024 * 1024
        with dst.open("wb") as fp:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(status_code=413, detail="ไฟล์มีขนาดใหญ่เกิน 350 MB")
                fp.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="ไฟล์ว่างเปล่า (0 bytes)")

        try:
            analyzer = GeminiVisionAnalyzer(
                api_key=gemini_api_key,
                preferred_model=gemini_model or "auto",
            )
            return analyzer.analyze_media(
                dst,
                max_frames=max(1, min(16, int(max_frames or 6))),
                custom_prompt=custom_prompt,
                target_lang=target_lang or "th",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ProhibitedContentError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"วิเคราะห์ภาพไม่สำเร็จ: {exc}") from exc


@app.get("/api/projects/{project_id}/export")
def api_export(
    project_id: str,
    format: Literal["srt", "vtt", "ass", "json"] = Query("srt"),
    variant: ExportVariant = Query("translated"),
    opaque_box: bool | None = Query(None),
) -> Response:
    project = _load_project(project_id)
    stem = Path(project.video_filename).stem
    tag = f"bi_{project.target_lang}" if variant == "bilingual" else (
        "orig" if variant == "original" else project.target_lang
    )
    eff_opaque = project.options.opaque_box if opaque_box is None else opaque_box
    if format == "srt":
        content = render_srt(project, variant=variant)
        media = "application/x-subrip; charset=utf-8"
    elif format == "vtt":
        content = render_vtt(project, variant=variant)
        media = "text/vtt; charset=utf-8"
    elif format == "ass":
        content = render_ass(project, variant=variant, opaque_box=eff_opaque)
        media = "text/plain; charset=utf-8"
    else:
        content = render_json(project)
        media = "application/json; charset=utf-8"

    from urllib.parse import quote

    filename = f"{stem}.{tag}.{format}"
    ascii_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("._") or "subtitles"
    ascii_filename = f"{ascii_stem}.{tag}.{format}"
    if filename.isascii():
        disposition = f'attachment; filename="{ascii_filename}"'
    else:
        disposition = f"attachment; filename=\"{ascii_filename}\"; filename*=UTF-8''{quote(filename)}"
    return Response(
        content=content.encode("utf-8"),
        media_type=media,
        headers={"Content-Disposition": disposition},
    )


@app.post("/api/projects/{project_id}/burn")
def api_burn_video(project_id: str, body: BurnRequest) -> JobStatus:
    project = _load_project(project_id)
    if not project.segments:
        raise HTTPException(status_code=400, detail="No subtitle segments to burn")
    if _get_job(project_id).state in ("queued", "running"):
        raise HTTPException(status_code=409, detail="โปรเจคนี้กำลังประมวลผลอยู่ กรุณารอสักครู่")

    status = JobStatus(state="queued", stage="burn", progress=10.0, message="เตรียมฝังซับไตเติลลงวิดีโอ...")
    _set_job(project_id, status)

    def _run_burn() -> None:
        try:
            _set_job(
                project_id,
                JobStatus(state="running", stage="burn", progress=45.0, message="กำลังเรนเดอร์ซับภาษาไทยลงไฟล์ MP4..."),
            )
            box_tag = "_box" if body.opaque_box else ""
            out_mp4 = _project_dir(project_id) / f"burned_{body.variant}{box_tag}.mp4"
            burn_subtitles_to_video(
                project.video_path,
                project,
                out_mp4,
                variant=body.variant,
                font_name=body.font_name,
                opaque_box=body.opaque_box,
            )
            updated_opts = project.options.model_copy(update={"opaque_box": body.opaque_box})
            updated = project.model_copy(
                update={
                    "burned_video_path": str(out_mp4),
                    "options": updated_opts,
                    "updated_at": _now_iso(),
                }
            )
            _save_project(updated)
            _set_job(
                project_id,
                JobStatus(
                    state="completed",
                    stage="burn_done",
                    progress=100.0,
                    message="ฝังซับไตเติลภาษาไทยลงวิดีโอเรียบร้อย พร้อมดาวน์โหลด!",
                ),
            )
        except Exception as exc:
            logger.exception("Hardsub burn failed for %s", project_id)
            _set_job(
                project_id,
                JobStatus(
                    state="error",
                    stage="burn_error",
                    progress=0.0,
                    message="ฝังซับลงวิดีโอไม่สำเร็จ",
                    error=str(exc),
                ),
            )

    _EXECUTOR.submit(_run_burn)
    return status


@app.get("/api/projects/{project_id}/burned-video")
def api_get_burned_video(project_id: str) -> FileResponse:
    project = _load_project(project_id)
    if not project.burned_video_path or not Path(project.burned_video_path).exists():
        raise HTTPException(status_code=404, detail="Burned video not ready yet")
    stem = Path(project.video_filename).stem
    lang_tag = (project.target_lang or "th").strip() or "th"
    return FileResponse(
        path=project.burned_video_path,
        media_type="video/mp4",
        filename=f"{stem}.{lang_tag}_subbed.mp4",
    )


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    idx = WEB_DIR / "index.html"
    if not idx.exists():
        return HTMLResponse("<h1>SubFlow UI assets not found</h1>", status_code=404)
    return HTMLResponse(idx.read_text(encoding="utf-8"))
