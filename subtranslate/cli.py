"""Command-line interface for quota-free offline video timestamp extraction & Thai translation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .ingest import auto_roi_for_aspect, download_video_from_url, is_http_url
from .models import ProcessOptions, ROI
from .pipeline import discover_videos, probe_video, process_batch, process_video
from .speech_extractor import SpeechExtractor
from .translator import NLLB200CT2Translator


def _load_glossary(path_str: str | None) -> dict[str, str]:
    if not path_str:
        return {}
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Glossary file not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _parse_roi(value: str) -> ROI:
    parts = [float(x.strip()) for x in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("ROI must be 4 normalized floats: x1,y1,x2,y2 (e.g. 0.04,0.72,0.96,0.98)")
    return ROI(x1=parts[0], y1=parts[1], x2=parts[2], y2=parts[3])


def cmd_process(args: argparse.Namespace) -> int:
    import tempfile

    glossary = _load_glossary(args.glossary)
    roi = args.roi or ROI()
    input_target = args.input
    temp_dir_ctx = None

    if is_http_url(input_target):
        out_base = Path(args.output_dir).resolve() if args.output_dir else Path.cwd() / "data" / "outputs"
        temp_dir_ctx = tempfile.TemporaryDirectory(prefix="subtrans_url_")
        print(f"Downloading video from URL: {input_target} ...", flush=True)
        dl_path, disp_name = download_video_from_url(input_target, Path(temp_dir_ctx.name))
        named_path = Path(temp_dir_ctx.name) / Path(disp_name).name
        if dl_path != named_path:
            dl_path.rename(named_path)
            dl_path = named_path
        print(f"  -> Saved as: {dl_path.name}", flush=True)
        input_target = str(dl_path)
        args.output_dir = str(out_base)

    try:
        if args.roi is None and Path(input_target).is_file():
            meta = probe_video(input_target)
            roi = auto_roi_for_aspect(int(meta["width"]), int(meta["height"]))

        options = ProcessOptions(
            mode=args.mode,
            source_lang=args.source_lang,
            target_lang=args.target_lang,
            speech_engine=args.speech_engine,
            vocal_enhance=not args.no_vocal_enhance,
            whisper_model=args.whisper_model,
            translator_engine=args.translator,
            gemini_model=args.gemini_model,
            visual_analysis=not args.no_visual_analysis,
            vision_max_frames=args.vision_frames,
            ollama_model=args.ollama_model,
            ollama_url=args.ollama_url,
            roi=roi,
            ocr_fps=args.ocr_fps,
            ocr_engine=args.ocr_engine,
            bilingual=args.bilingual,
            opaque_box=args.opaque_box,
            glossary=glossary,
        )
        formats = [f.strip() for f in args.formats.split(",") if f.strip()]
        variant = "bilingual" if args.bilingual else args.variant

        last_line = {"msg": ""}

        def _progress(vp: Path, stage: str, pct: float, msg: str) -> None:
            line = f"[{vp.name}] {pct:5.1f}% ({stage}) {msg}"
            if line != last_line["msg"]:
                print(line, flush=True)
                last_line["msg"] = line

        results = process_batch(
            input_target,
            options=options,
            output_dir=args.output_dir,
            formats=formats,
            burn_video=args.burn_video,
            variant=variant,
            skip_existing=args.skip_existing,
            progress_cb=_progress,
        )
    finally:
        if temp_dir_ctx is not None:
            temp_dir_ctx.cleanup()

    print("\n=== Summary ===")
    errors = 0
    for r in results:
        if r.status == "ok":
            outs = ", ".join(p.name for p in (r.outputs or []))
            print(f"  OK      {r.video_path.name} | {r.segments} segments | lang={r.detected_lang or 'auto'} | {outs}")
        elif r.status == "skipped":
            print(f"  SKIPPED {r.video_path.name} (output already exists)")
        else:
            errors += 1
            print(f"  ERROR   {r.video_path.name}: {r.error}")
    return 1 if errors else 0


def cmd_inbox(args: argparse.Namespace) -> int:
    inbox_dir = Path(args.inbox_dir).resolve()
    if not inbox_dir.exists():
        print(f"Inbox folder does not exist yet: {inbox_dir}")
        return 0
    videos = discover_videos(inbox_dir)
    if not videos:
        print(f"No video files found in: {inbox_dir}")
        return 0

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    errors = 0

    for vp in videos:
        try:
            meta = probe_video(vp)
            roi = auto_roi_for_aspect(int(meta["width"]), int(meta["height"]))
            opts = ProcessOptions(
                mode=args.mode,
                source_lang=args.source_lang,
                target_lang=args.target_lang,
                speech_engine=args.speech_engine,
                vocal_enhance=not args.no_vocal_enhance,
                whisper_model=args.whisper_model,
                translator_engine=args.translator,
                visual_analysis=not args.no_visual_analysis,
                roi=roi,
                bilingual=args.bilingual,
                opaque_box=args.opaque_box,
            )

            def _cb(stage: str, pct: float, msg: str, name: str = vp.name) -> None:
                print(f"[{name}] {pct:5.1f}% ({stage}) {msg}", flush=True)

            proj, written = process_video(
                vp,
                options=opts,
                output_dir=out_dir,
                formats=("srt", "vtt", "ass", "json"),
                burn_video=args.burn_video,
                variant="bilingual" if args.bilingual else "translated",
                progress_cb=_cb,
            )
            print(
                f"OK {vp.name} -> {len(proj.segments)} cues ({proj.detected_lang}) | "
                + ", ".join(str(p) for p in written)
            )
        except Exception as exc:
            errors += 1
            print(f"ERROR {vp.name}: {exc}")
    return 1 if errors else 0


def cmd_vision(args: argparse.Namespace) -> int:
    import tempfile
    from .vision_gemini import GeminiVisionAnalyzer

    target = args.input
    temp_dir_ctx = None
    try:
        if is_http_url(target):
            temp_dir_ctx = tempfile.TemporaryDirectory(prefix="subtrans_vis_")
            print(f"Downloading media from URL: {target} ...", flush=True)
            dl_path, _ = download_video_from_url(target, Path(temp_dir_ctx.name))
            target = str(dl_path)

        analyzer = GeminiVisionAnalyzer(preferred_model=args.gemini_model)
        result = analyzer.analyze_media(
            target,
            max_frames=args.frames,
            custom_prompt=args.prompt or "",
            target_lang=args.target_lang,
            status_cb=lambda m: print(f"  [vision] {m}", flush=True),
        )
        print(f"\n=== Gemini Vision Analysis ({result.model_used}) ===")
        print(f"ระดับเนื้อหา : {result.rating_label_th} (NSFW={result.is_nsfw})")
        if result.safety_tags:
            print(f"แท็กเนื้อหา  : {', '.join(result.safety_tags)}")
        if result.scene_summary:
            print(f"สรุปภาพ/ฉาก  : {result.scene_summary}")
        if result.characters:
            print(f"ตัวละคร/บุคคล: {result.characters}")
        if result.pronoun_and_tone_guide:
            print(f"สรรพนาม/โทน  : {result.pronoun_and_tone_guide}")
        if result.on_screen_text:
            print(f"ข้อความในภาพ : {result.on_screen_text}")
        if result.timeline_scenes:
            print("\nลำดับภาพตามช่วงเวลา:")
            for cue in result.timeline_scenes:
                print(f"  [{cue.time_label} | {cue.rating}] {cue.description}")

        if args.json_out:
            out_p = Path(args.json_out).resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(
                json.dumps(result.model_dump(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"\nSaved JSON report to: {out_p}")
        return 0
    finally:
        if temp_dir_ctx is not None:
            temp_dir_ctx.cleanup()


def cmd_models(args: argparse.Namespace) -> int:
    from .runtime import detect_ct2_device

    dev, ctype = detect_ct2_device()
    print(f"Detected runtime compute device: {dev.upper()} ({ctype})", flush=True)
    if args.whisper_model != "skip":
        eff_whisper = SpeechExtractor.resolve_model_size(args.whisper_model)
        print(f"Pre-downloading Faster-Whisper model: {eff_whisper} ...", flush=True)
        SpeechExtractor().preload(eff_whisper)
        print("  -> Faster-Whisper ready.", flush=True)
    else:
        print("  -> Skipping Whisper pre-download (will load on demand).", flush=True)

    if args.translator in {"gemini-auto", "gemini-free-auto", "gemini-3.5-flash-lite"}:
        from .translator import check_gemini_available

        info = check_gemini_available()
        if info["available"]:
            print(
                f"  -> Gemini Auto-Cascade ready ({info['models_count']} models configured).",
                flush=True,
            )
        else:
            print(
                "  -> Gemini Auto-Cascade selected (paste GEMINI_API_KEY in Step 2; offline NLLB-200 fallback loads automatically only if needed).",
                flush=True,
            )
    elif args.translator != "none" and args.translator != "ollama":
        print(f"Pre-downloading offline NLLB-200 CTranslate2 model: {args.translator} ...", flush=True)
        tr = NLLB200CT2Translator(args.translator)
        model_dir = tr.preload()
        print(f"  -> Cached at: {model_dir}", flush=True)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "subtranslate.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    from .translator import resolve_gemini_api_key

    parser = argparse.ArgumentParser(
        prog="subtranslate",
        description="Video timestamp extractor, Gemini Vision normal/NSFW scene analyzer, & Thai subtitle studio.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    has_gem = bool(resolve_gemini_api_key())
    tr_choices = ["gemini-auto", "gemini-free-auto", "gemini-3.5-flash-lite", "nllb-600m", "nllb-1.3b", "ollama", "none"]
    wh_choices = ["auto", "tiny", "base", "small", "medium", "large-v3-turbo", "large-v3"]
    sp_choices = ["whisper", "whisper+gemini", "gemini-audio"]

    p_proc = sub.add_parser("process", help="Extract & translate subtitles for a video, URL, or folder batch")
    p_proc.add_argument("input", help="Path to a video file, directory, or http(s) video/Drive URL")
    p_proc.add_argument("-o", "--output-dir", default=None, help="Output directory (defaults to input folder)")
    p_proc.add_argument("--mode", choices=["speech", "ocr", "hybrid"], default="hybrid")
    p_proc.add_argument("--source-lang", default="auto", help="ISO language code or 'auto'")
    p_proc.add_argument("--target-lang", default="th", help="Target ISO language code (default: th)")
    p_proc.add_argument("--speech-engine", choices=sp_choices, default="whisper+gemini" if has_gem else "whisper")
    p_proc.add_argument("--no-vocal-enhance", action="store_true", help="Disable dynamic quiet/hoarse vocal enhancement")
    p_proc.add_argument("--whisper-model", choices=wh_choices, default="auto")
    p_proc.add_argument("--translator", choices=tr_choices, default="gemini-auto" if has_gem else "nllb-600m")
    p_proc.add_argument("--gemini-model", default="auto", help="Optional starting Gemini model ID (default: auto cascade)")
    p_proc.add_argument("--no-visual-analysis", action="store_true", help="Disable Gemini Vision normal/NSFW scene analysis")
    p_proc.add_argument("--vision-frames", type=int, default=6, help="Max video keyframes for Gemini Vision (default: 6)")
    p_proc.add_argument("--ollama-model", default="qwen2.5:7b")
    p_proc.add_argument("--ollama-url", default="http://localhost:11434")
    p_proc.add_argument("--roi", type=_parse_roi, default=None, help="Hardsub OCR normalized ROI x1,y1,x2,y2 (auto if omitted)")
    p_proc.add_argument("--ocr-fps", type=float, default=5.0, help="OCR sampling FPS (default: 5)")
    p_proc.add_argument("--ocr-engine", choices=["auto", "rapidocr", "tesseract"], default="auto")
    p_proc.add_argument("--formats", default="srt,vtt,ass,json", help="Comma-separated export formats")
    p_proc.add_argument("--variant", choices=["translated", "bilingual", "original"], default="translated")
    p_proc.add_argument("--bilingual", action="store_true", help="Output bilingual target+original subtitles")
    p_proc.add_argument("--opaque-box", action="store_true", help="Add dark opaque box behind Thai subtitles to cover foreign hardsubs")
    p_proc.add_argument("--burn-video", action="store_true", help="Burn styled Thai subtitles into .mp4")
    p_proc.add_argument("--glossary", default=None, help="Optional JSON mapping custom terms to Thai")
    p_proc.add_argument("--skip-existing", action="store_true", help="Skip videos whose .srt output already exists")
    p_proc.set_defaults(func=cmd_process)

    p_inb = sub.add_parser("inbox", help="Auto-process uploaded videos from an inbox directory")
    p_inb.add_argument("--inbox-dir", default="/home/antigravity/upload")
    p_inb.add_argument("-o", "--output-dir", default="/home/antigravity/video-sub-translator/data/outputs/inbox")
    p_inb.add_argument("--mode", choices=["speech", "ocr", "hybrid"], default="hybrid")
    p_inb.add_argument("--source-lang", default="auto")
    p_inb.add_argument("--target-lang", default="th")
    p_inb.add_argument("--speech-engine", choices=sp_choices, default="whisper+gemini" if has_gem else "whisper")
    p_inb.add_argument("--no-vocal-enhance", action="store_true")
    p_inb.add_argument("--whisper-model", choices=wh_choices, default="auto")
    p_inb.add_argument("--translator", choices=tr_choices, default="gemini-auto" if has_gem else "nllb-600m")
    p_inb.add_argument("--no-visual-analysis", action="store_true")
    p_inb.add_argument("--bilingual", action="store_true")
    p_inb.add_argument("--opaque-box", action="store_true")
    p_inb.add_argument("--burn-video", action="store_true", default=True)
    p_inb.set_defaults(func=cmd_inbox)

    p_vis = sub.add_parser("vision", help="Analyze an image or video (both normal and NSFW content) with Gemini Vision")
    p_vis.add_argument("input", help="Path to an image (.jpg/.png/.webp), video (.mp4/.mov/.mkv), or http(s) URL")
    p_vis.add_argument("--frames", type=int, default=6, help="Max keyframes to sample if input is a video (default: 6)")
    p_vis.add_argument("--gemini-model", default="auto", help="Preferred Gemini Vision model ID (default: auto cascade)")
    p_vis.add_argument("--target-lang", default="th", help="Language for visual report (default: th)")
    p_vis.add_argument("--prompt", default="", help="Optional extra question or focus for Gemini Vision")
    p_vis.add_argument("--json-out", default=None, help="Optional file path to save structured JSON analysis")
    p_vis.set_defaults(func=cmd_vision)

    p_mod = sub.add_parser("models", help="Download and smoke-test offline / Gemini models")
    p_mod.add_argument("--whisper", dest="whisper_model", choices=["skip"] + wh_choices, default="base")
    p_mod.add_argument(
        "--translator",
        choices=["gemini-auto", "gemini-free-auto", "gemini-3.5-flash-lite", "nllb-600m", "nllb-1.3b", "none"],
        default="gemini-auto",
    )
    p_mod.set_defaults(func=cmd_models)

    p_srv = sub.add_parser("serve", help="Start interactive Web UI Studio server")
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--reload", action="store_true")
    p_srv.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
