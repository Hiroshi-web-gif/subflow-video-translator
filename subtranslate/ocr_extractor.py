"""Offline burned-in hardsub OCR extractor with adaptive change detection & bisection timing."""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .languages import (
    RAPIDOCR_NATIVE_LANGS,
    detect_text_language,
    normalize_lang_code,
    to_tesseract_lang,
)
from .models import ProcessOptions, SubtitleSegment
from .segmenter import RawOCRWindow, merge_adjacent_similar_ocr

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float, str], None]

_RAPID_LOCK = threading.Lock()
_RAPID_INSTANCE = None


def _silence_rapidocr_loggers() -> None:
    for name in list(logging.Logger.manager.loggerDict.keys()):
        if "rapidocr" in name.lower():
            logging.getLogger(name).setLevel(logging.ERROR)


def _get_rapidocr():
    """Initialize RapidOCR v3+ (PP-OCRv4 mobile + max-side cap + CUDA if available) with legacy fallback."""
    global _RAPID_INSTANCE
    with _RAPID_LOCK:
        if _RAPID_INSTANCE is None:
            try:
                import os
                import onnxruntime as ort
                from rapidocr import ModelType, OCRVersion, RapidOCR

                use_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
                cpu_threads = max(2, min(8, os.cpu_count() or 4))
                params: dict[str, object] = {
                    "Global.log_level": "error",
                    "Global.use_cls": False,
                    "EngineConfig.onnxruntime.use_cuda": use_cuda,
                    "EngineConfig.onnxruntime.intra_op_num_threads": cpu_threads,
                    "Det.ocr_version": OCRVersion.PPOCRV4,
                    "Det.model_type": ModelType.MOBILE,
                    "Det.limit_type": "max",
                    "Det.limit_side_len": 560,
                    "Rec.ocr_version": OCRVersion.PPOCRV4,
                    "Rec.model_type": ModelType.MOBILE,
                }
                logger.info("Initializing RapidOCR v3 (PP-OCRv4 mobile, cuda=%s)...", use_cuda)
                _RAPID_INSTANCE = RapidOCR(params=params)
                _silence_rapidocr_loggers()
            except ImportError:
                from rapidocr_onnxruntime import RapidOCR as LegacyRapidOCR

                logger.info("Initializing legacy RapidOCR ONNX engine...")
                _RAPID_INSTANCE = LegacyRapidOCR()
        return _RAPID_INSTANCE


def _rapidocr_detect_boxes(engine, roi_bgr: np.ndarray) -> list[list[list[float]]]:
    """Run text-box detection across both RapidOCR v3 objects and legacy v1 tuples."""
    out = engine(roi_bgr, use_det=True, use_cls=False, use_rec=False)
    if out is None:
        return []
    if hasattr(out, "boxes"):
        boxes = out.boxes
        if boxes is None:
            return []
        return boxes.tolist() if hasattr(boxes, "tolist") else list(boxes)
    if isinstance(out, tuple) and len(out) >= 1 and out[0]:
        raw_boxes = out[0]
        return raw_boxes.tolist() if hasattr(raw_boxes, "tolist") else list(raw_boxes)
    return []


def _rapidocr_recognize(engine, roi_bgr: np.ndarray) -> list[tuple[list[list[float]], str, float]]:
    """Run full detection + recognition across both RapidOCR v3 objects and legacy v1 tuples."""
    out = engine(roi_bgr, use_det=True, use_cls=False, use_rec=True)
    if out is None:
        return []
    if hasattr(out, "boxes") and hasattr(out, "txts"):
        if out.boxes is None or out.txts is None:
            return []
        boxes_list = out.boxes.tolist() if hasattr(out.boxes, "tolist") else list(out.boxes)
        scores_list = list(out.scores) if getattr(out, "scores", None) is not None else [1.0] * len(out.txts)
        return [
            (box, str(txt), float(score))
            for box, txt, score in zip(boxes_list, out.txts, scores_list)
        ]
    if isinstance(out, tuple) and len(out) >= 1 and out[0]:
        entries = []
        for item in out[0]:
            box = item[0].tolist() if hasattr(item[0], "tolist") else list(item[0])
            entries.append((box, str(item[1]), float(item[2])))
        return entries
    return []


_MORPH_K7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
_MORPH_K3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))


def _compute_signature(roi_bgr: np.ndarray) -> np.ndarray:
    """Compute a foreground subtitle-stroke signature invariant to moving video backgrounds."""
    if roi_bgr.size == 0:
        return np.zeros(48 * 16, dtype=np.float32)
    h, w = roi_bgr.shape[:2]
    target_w = 240
    target_h = max(36, min(112, int(round(h * (target_w / max(1, w))))))
    small = cv2.resize(roi_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # TopHat + BlackHat isolate thin high-contrast glyph strokes paired with outlines/shadows
    # while rejecting moving actors, clothes, walls, and camera pans!
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, _MORPH_K7)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, _MORPH_K7)
    paired = cv2.min(cv2.dilate(tophat, _MORPH_K3), cv2.dilate(blackhat, _MORPH_K3))

    # Also capture bright un-outlined glyphs inside dark translucent pill boxes
    pill_bright = np.where((tophat >= 48) & (gray >= 185), tophat, 0).astype(np.uint8)
    pill_dark = np.where((blackhat >= 48) & (gray <= 70), blackhat, 0).astype(np.uint8)
    combined = cv2.max(paired, cv2.max(pill_bright, pill_dark))

    _, mask = cv2.threshold(combined, 24, 255, cv2.THRESH_BINARY)
    grid = cv2.resize(mask, (48, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return grid.flatten()


def _has_subtitle_strokes(sig: np.ndarray) -> bool:
    """Return True when the morphological stroke signature contains enough glyph energy."""
    return float(np.sum(sig)) >= 1.15


def _signature_diff(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Normalized L1 distance across active glyph stroke cells (0.0 when both lack subtitles)."""
    if sig_a.shape != sig_b.shape or sig_a.size == 0:
        return 1.0
    union = float(np.sum(np.maximum(sig_a, sig_b)))
    if union < 1.15:
        return 0.0
    return float(np.sum(np.abs(sig_a - sig_b))) / max(4.5, union)


def _has_text_like_edges(roi_bgr: np.ndarray) -> bool:
    """Fast check to skip blank or background-only ROI frames before calling neural OCR."""
    if roi_bgr.size == 0:
        return False
    sig = _compute_signature(roi_bgr)
    return _has_subtitle_strokes(sig)


def _crop_box(roi_bgr: np.ndarray, box: list[list[float]], pad: int = 8) -> np.ndarray:
    """Crop detected polygon bounding box with padding and upscale for crisp LSTM OCR."""
    h, w = roi_bgr.shape[:2]
    xs = [pt[0] for pt in box]
    ys = [pt[1] for pt in box]
    x1 = max(0, int(min(xs)) - pad)
    y1 = max(0, int(min(ys)) - pad)
    x2 = min(w, int(max(xs)) + pad)
    y2 = min(h, int(max(ys)) + pad)
    crop = roi_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return crop
    scale = 2.0 if crop.shape[0] < 64 else 1.5
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def _prepare_for_tesseract(crop_bgr: np.ndarray) -> np.ndarray:
    """Enhance white/yellow hardsub contrast on dark or busy video backgrounds."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_median = float(np.median(border)) if border.size else 128.0
    if bg_median < 130.0:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        out = cv2.bitwise_not(binary)
    else:
        _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.copyMakeBorder(out, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)


def _clean_ocr_text(text: str) -> str:
    txt = (text or "").replace("\r", " ").replace("\n", " ")
    txt = re.sub(r"\s+", " ", txt).strip()
    # Reject pure punctuation/symbol noise artifacts (e.g. "|", "_", "--", "...")
    if txt and not any(
        ch.isalnum()
        or ("\u0e00" <= ch <= "\u0e7f")
        or ("\u4e00" <= ch <= "\u9fff")
        or ("\u3040" <= ch <= "\u30ff")
        or ("\uac00" <= ch <= "\ud7af")
        for ch in txt
    ):
        return ""
    return txt


def _read_roi_text(
    roi_bgr: np.ndarray,
    source_lang: str,
    ocr_engine: str = "auto",
    sig: np.ndarray | None = None,
) -> tuple[str, float]:
    """Recognize subtitle text inside an ROI using RapidOCR and/or Tesseract."""
    if roi_bgr.size == 0:
        return "", 0.0
    if sig is not None:
        if not _has_subtitle_strokes(sig):
            return "", 0.0
    elif not _has_text_like_edges(roi_bgr):
        return "", 0.0

    norm_lang = normalize_lang_code(source_lang)
    use_tess_rec = ocr_engine == "tesseract" or (
        ocr_engine == "auto" and norm_lang != "auto" and norm_lang not in RAPIDOCR_NATIVE_LANGS
    )

    if use_tess_rec:
        import pytesseract

        tess_lang = to_tesseract_lang(norm_lang if norm_lang != "auto" else "en")
        boxes: list[list[list[float]]] = []
        if ocr_engine == "auto":
            try:
                engine = _get_rapidocr()
                boxes = _rapidocr_detect_boxes(engine, roi_bgr)
            except Exception as exc:
                logger.debug("RapidOCR det fallback to full ROI: %s", exc)

        if boxes:
            boxes = sorted(boxes, key=lambda b: (round(min(p[1] for p in b) / 14), min(p[0] for p in b)))
            parts: list[str] = []
            confs: list[float] = []
            for box in boxes:
                crop = _crop_box(roi_bgr, box)
                if crop.size == 0:
                    continue
                prep = _prepare_for_tesseract(crop)
                data = pytesseract.image_to_data(
                    prep,
                    lang=tess_lang,
                    config="--psm 7 --oem 3",
                    output_type=pytesseract.Output.DICT,
                )
                words = []
                box_confs = []
                for w, c in zip(data.get("text", []), data.get("conf", [])):
                    ws = (w or "").strip()
                    try:
                        cf = float(c)
                    except ValueError:
                        cf = -1.0
                    if ws and cf >= 40.0:
                        words.append(ws)
                        box_confs.append(cf / 100.0)
                if words:
                    joiner = "" if norm_lang in {"ja", "zh", "zh-tw", "zh-hk", "zh-hant", "th"} else " "
                    parts.append(joiner.join(words))
                    confs.append(sum(box_confs) / len(box_confs))
            if parts:
                return _clean_ocr_text(" ".join(parts)), round(sum(confs) / len(confs), 3)
            return "", 0.0

        scale = 2.0 if roi_bgr.shape[0] < 100 else 1.5
        upscaled = cv2.resize(roi_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        prep = _prepare_for_tesseract(upscaled)
        data = pytesseract.image_to_data(
            prep,
            lang=tess_lang,
            config="--psm 6 --oem 3",
            output_type=pytesseract.Output.DICT,
        )
        words = []
        confs = []
        for w, c in zip(data.get("text", []), data.get("conf", [])):
            ws = (w or "").strip()
            try:
                cf = float(c)
            except ValueError:
                cf = -1.0
            if ws and cf >= 45.0:
                words.append(ws)
                confs.append(cf / 100.0)
        if words:
            joiner = "" if norm_lang in {"ja", "zh", "zh-tw", "zh-hk", "zh-hant", "th"} else " "
            return _clean_ocr_text(joiner.join(words)), round(sum(confs) / len(confs), 3)
        return "", 0.0

    # Default RapidOCR PP-OCRv4 mobile (ultra fast + sharp CJK & English accuracy)
    engine = _get_rapidocr()
    entries = _rapidocr_recognize(engine, roi_bgr)
    if not entries:
        return "", 0.0

    items = []
    for box, text, score in entries:
        txt = _clean_ocr_text(text)
        if not txt or score < 0.58:
            continue
        top_y = min(p[1] for p in box)
        left_x = min(p[0] for p in box)
        items.append((round(top_y / 14), left_x, txt, score))

    if not items:
        return "", 0.0

    items.sort(key=lambda x: (x[0], x[1]))
    combined = " ".join(it[2] for it in items)
    avg_score = round(sum(it[3] for it in items) / len(items), 3)
    return _clean_ocr_text(combined), avg_score


def _is_in_skip_ranges(t_sec: float, skip_ranges: list[tuple[float, float]]) -> bool:
    for s, e in skip_ranges:
        if s <= t_sec <= e:
            return True
    return False


class HardsubOCRExtractor:
    """Extracts burned-in on-screen subtitles with precise change-bisected timestamps."""

    def __init__(self, diff_threshold: float = 0.20) -> None:
        self.diff_threshold = diff_threshold

    def _read_roi_at_frame(
        self,
        cap: cv2.VideoCapture,
        frame_idx: int,
        width: int,
        height: int,
        roi_pixels: tuple[int, int, int, int],
    ) -> np.ndarray | None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            return None
        px1, py1, px2, py2 = roi_pixels
        crop = frame[py1:py2, px1:px2]
        return crop if crop.size > 0 else None

    def _bisect_change_frame(
        self,
        cap: cv2.VideoCapture,
        prev_idx: int,
        curr_idx: int,
        prev_sig: np.ndarray,
        width: int,
        height: int,
        roi_pixels: tuple[int, int, int, int],
    ) -> int:
        """Binary-search between prev_idx and curr_idx to pinpoint exact transition frame."""
        lo, hi = prev_idx, curr_idx
        while hi - lo > 1:
            mid = (lo + hi) // 2
            roi = self._read_roi_at_frame(cap, mid, width, height, roi_pixels)
            if roi is None:
                break
            mid_sig = _compute_signature(roi)
            if _signature_diff(prev_sig, mid_sig) >= self.diff_threshold:
                hi = mid
            else:
                lo = mid
        return hi

    def extract(
        self,
        video_path: str | Path,
        options: ProcessOptions,
        progress_cb: ProgressCallback | None = None,
        skip_ranges: list[tuple[float, float]] | None = None,
    ) -> tuple[list[SubtitleSegment], str]:
        """Scan video ROI for burned-in subtitles and return deduplicated segments."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video for OCR: {video_path}")

        active_skip_ranges = skip_ranges or []

        try:
            video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if video_fps <= 0 or video_fps > 240:
                video_fps = 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
            duration = (total_frames / video_fps) if total_frames > 0 else 0.0

            roi_pixels = options.roi.to_pixels(width, height)
            sample_fps = min(video_fps, max(2.0, options.ocr_fps))
            step = max(1, int(round(video_fps / sample_fps)))

            if progress_cb:
                progress_cb(
                    "ocr",
                    0.05,
                    f"กำลังสแกนซับฝังภาพแบบความเร็วสูง (~{video_fps / step:.1f} fps, ROI {options.roi.y1:.2f}-{options.roi.y2:.2f})...",
                )

            raw_windows: list[RawOCRWindow] = []
            prev_idx = -1
            prev_sig: np.ndarray | None = None
            active_text = ""
            active_conf = 0.0
            active_lang = ""
            active_start_idx = 0

            frame_idx = 0
            px1, py1, px2, py2 = roi_pixels
            dims_synced = False
            ocr_calls = 0

            sampled_states: list[tuple[int, int, str, float, str]] = []
            change_points: list[tuple[int, np.ndarray]] = []

            while True:
                # Fast packet advance via cap.grab() on non-sampled frames (skips full RGB/BGR conversion)
                if dims_synced and (frame_idx % step != 0):
                    if not cap.grab():
                        break
                    frame_idx += 1
                    continue

                # In Hybrid mode, skip OCR entirely during timestamps already covered by speech dialogue!
                if dims_synced and active_skip_ranges and _is_in_skip_ranges(frame_idx / video_fps, active_skip_ranges):
                    if not cap.grab():
                        break
                    if prev_idx >= 0 and active_text:
                        sampled_states.append(
                            (active_start_idx, frame_idx, active_text, active_conf, active_lang)
                        )
                        active_text = ""
                        active_conf = 0.0
                        active_lang = ""
                    prev_sig = None
                    prev_idx = frame_idx
                    frame_idx += 1
                    continue

                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if not dims_synced and frame.ndim >= 2:
                    fh, fw = frame.shape[:2]
                    if fw > 0 and fh > 0 and (fw != width or fh != height):
                        width, height = fw, fh
                        roi_pixels = options.roi.to_pixels(width, height)
                        px1, py1, px2, py2 = roi_pixels
                    dims_synced = True

                if frame_idx % step == 0:
                    roi = frame[py1:py2, px1:px2]
                    sig = _compute_signature(roi)
                    changed = prev_sig is None or _signature_diff(prev_sig, sig) >= self.diff_threshold
                    if changed:
                        if _has_subtitle_strokes(sig):
                            text, conf = _read_roi_text(roi, options.source_lang, options.ocr_engine, sig=sig)
                            ocr_calls += 1
                        else:
                            text, conf = "", 0.0
                        det_lang = (
                            detect_text_language(text, hint=options.source_lang) if text else ""
                        )
                        if prev_sig is not None:
                            change_points.append((frame_idx, prev_sig))

                        if prev_idx >= 0 and active_text:
                            sampled_states.append(
                                (active_start_idx, frame_idx, active_text, active_conf, active_lang)
                            )
                        active_text = text
                        active_conf = conf
                        active_lang = det_lang
                        active_start_idx = frame_idx
                        prev_sig = sig
                    prev_idx = frame_idx

                    if progress_cb and total_frames > 0 and (frame_idx % (step * 12) == 0):
                        frac = min(0.85, 0.05 + 0.80 * (frame_idx / total_frames))
                        t_now = frame_idx / video_fps
                        progress_cb(
                            "ocr",
                            frac,
                            f"สแกนซับภาพถึง {t_now:.1f}s / {duration:.1f}s (อ่านข้อความจริง {ocr_calls} ครั้ง)",
                        )
                frame_idx += 1

            final_frame = max(frame_idx, prev_idx + 1)
            if active_text:
                sampled_states.append((active_start_idx, final_frame, active_text, active_conf, active_lang))

            if step > 1 and sampled_states:
                if progress_cb:
                    progress_cb("ocr", 0.90, "กำลังปรับความแม่นยำ Time Stamp ระดับเฟรม...")
                boundary_cache: dict[int, int] = {}
                cp_map = {f_idx: sig for f_idx, sig in change_points}

                for s_idx, e_idx, text, conf, det_lang in sampled_states:
                    if s_idx > 0 and s_idx in cp_map and s_idx not in boundary_cache:
                        exact_s = self._bisect_change_frame(
                            cap,
                            max(0, s_idx - step),
                            s_idx,
                            cp_map[s_idx],
                            width,
                            height,
                            roi_pixels,
                        )
                        boundary_cache[s_idx] = exact_s
                    if e_idx < final_frame and e_idx in cp_map and e_idx not in boundary_cache:
                        exact_e = self._bisect_change_frame(
                            cap,
                            max(0, e_idx - step),
                            e_idx,
                            cp_map[e_idx],
                            width,
                            height,
                            roi_pixels,
                        )
                        boundary_cache[e_idx] = exact_e

                    refined_s = boundary_cache.get(s_idx, s_idx) / video_fps
                    refined_e = boundary_cache.get(e_idx, e_idx) / video_fps
                    if refined_e <= refined_s:
                        refined_e = refined_s + (1.0 / video_fps)
                    raw_windows.append(
                        RawOCRWindow(
                            start=round(refined_s, 3),
                            end=round(refined_e, 3),
                            text=text,
                            confidence=conf,
                            detected_lang=det_lang,
                        )
                    )
            else:
                for s_idx, e_idx, text, conf, det_lang in sampled_states:
                    raw_windows.append(
                        RawOCRWindow(
                            start=round(s_idx / video_fps, 3),
                            end=round(e_idx / video_fps, 3),
                            text=text,
                            confidence=conf,
                            detected_lang=det_lang,
                        )
                    )
        finally:
            cap.release()

        segments = merge_adjacent_similar_ocr(
            raw_windows,
            similarity_threshold=0.80,
            min_duration=0.20,
            max_gap=0.32,
        )

        lang_counts: dict[str, int] = {}
        for seg in segments:
            if seg.detected_lang:
                lang_counts[seg.detected_lang] = lang_counts.get(seg.detected_lang, 0) + 1
        dominant_lang = max(lang_counts.items(), key=lambda kv: kv[1])[0] if lang_counts else ""

        if progress_cb:
            progress_cb(
                "ocr",
                1.0,
                f"จับซับฝังภาพเสร็จสิ้น ({len(segments)} ช่วงเวลา, อ่าน OCR เพียง {ocr_calls} ครั้ง)",
            )
        return segments, dominant_lang
