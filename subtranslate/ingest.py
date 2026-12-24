"""Multi-source video ingestion helpers: aspect-ratio auto-ROI, safe URL normalization, and downloads."""

from __future__ import annotations

import ipaddress
import re
import shutil
import socket
import subprocess
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx

from .models import ROI

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ts", ".flv"}
DEFAULT_MAX_BYTES = 524_288_000  # 500 MiB

_GDRIVE_FILE_RE = re.compile(r"/file/d/([a-zA-Z0-9_-]{10,})")
_GDRIVE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{10,}$")


def auto_roi_for_aspect(width: int, height: int) -> ROI:
    """Select sensible default hardsub OCR region for vertical (9:16) vs landscape (16:9) videos."""
    if height > width:
        # Vertical short dramas / TikTok / Reels commonly place subtitles higher above UI buttons
        return ROI(x1=0.05, y1=0.62, x2=0.95, y2=0.90)
    return ROI(x1=0.04, y1=0.72, x2=0.96, y2=0.98)


def is_http_url(value: str) -> bool:
    raw = (value or "").strip().lower()
    return raw.startswith("http://") or raw.startswith("https://")


def _check_safe_host(hostname: str) -> None:
    if not hostname:
        raise ValueError("URL must include a valid hostname.")
    low = hostname.strip().lower().rstrip(".")
    if low == "localhost" or low.endswith(".localhost") or low.endswith(".local"):
        raise ValueError(f"Blocked loopback or local hostname: {hostname}")

    # Direct IP literal check
    try:
        ip = ipaddress.ip_address(low.strip("[]"))
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise ValueError(f"Blocked private or non-routable IP address: {hostname}")
        return
    except ValueError as exc:
        if "Blocked private" in str(exc):
            raise

    # DNS resolution check (prevent DNS pointing to internal addresses)
    try:
        infos = socket.getaddrinfo(low, None)
    except socket.gaierror:
        # Allow offline unit tests with well-known public domains? No — callers check network at download time.
        # Still block obvious bad schemes/hosts above.
        return
    for info in infos:
        addr = info[4][0]
        try:
            ip = ipaddress.ip_address(addr)
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
                or ip.is_unspecified
            ):
                raise ValueError(f"Hostname {hostname!r} resolves to blocked address {addr}")
        except ValueError as exc:
            if "resolves to blocked address" in str(exc):
                raise


def normalize_video_url(url: str) -> str:
    """Validate an HTTP(S) video URL (blocking SSRF targets) and convert Google Drive share links."""
    raw = (url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError("Only http:// and https:// video URLs are supported.")
    if parsed.username or parsed.password:
        raise ValueError("Embedded credentials in URLs are not allowed.")

    _check_safe_host(parsed.hostname or "")

    host = (parsed.hostname or "").lower()
    if host in {"drive.google.com", "docs.google.com"}:
        file_id = None
        m = _GDRIVE_FILE_RE.search(parsed.path)
        if m:
            file_id = m.group(1)
        else:
            qs = parse_qs(parsed.query)
            cand = qs.get("id", [None])[0]
            if cand and _GDRIVE_ID_RE.match(cand):
                file_id = cand
        if file_id:
            return f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"

    return raw


def _is_direct_video_url(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host == "drive.usercontent.google.com":
        return True
    suffix = Path(parsed.path).suffix.lower()
    return suffix in VIDEO_EXTENSIONS


def _safe_filename_from_url(url: str, fallback: str = "imported_video.mp4") -> str:
    parsed = urlparse(url)
    name = Path(parsed.path).name
    if not name or "." not in name:
        return fallback
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("._")
    if not cleaned:
        return fallback
    ext = Path(cleaned).suffix.lower()
    if ext not in VIDEO_EXTENSIONS:
        return fallback
    return cleaned


def download_video_from_url(
    url: str,
    dest_dir: Path,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> tuple[Path, str]:
    """Download a video from a direct URL, Google Drive share link, or streaming page (via yt-dlp)."""
    clean_url = normalize_video_url(url)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    yt_dlp = shutil.which("yt-dlp")
    if yt_dlp and not _is_direct_video_url(clean_url):
        import uuid

        unique_stem = f"source_{uuid.uuid4().hex[:8]}"
        out_tmpl = str(dest_dir / f"{unique_stem}.%(ext)s")
        cmd = [
            yt_dlp,
            "--no-playlist",
            "--force-overwrites",
            "--max-filesize",
            f"{max(1, max_bytes // (1024 * 1024))}m",
            "-f",
            "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b",
            "--merge-output-format",
            "mp4",
            "-o",
            out_tmpl,
            clean_url,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
        if proc.returncode != 0:
            for leftover in dest_dir.glob(f"{unique_stem}.*"):
                leftover.unlink(missing_ok=True)
            raise RuntimeError(f"yt-dlp download failed: {proc.stderr[-500:]}")
        candidates = sorted(
            f for f in dest_dir.glob(f"{unique_stem}.*") if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
        )
        if not candidates:
            raise RuntimeError("yt-dlp finished without saving a video file.")
        chosen = candidates[0]
        return chosen, chosen.name

    # Direct HTTP(S) streaming download with size guard
    display_name = _safe_filename_from_url(clean_url)
    ext = Path(display_name).suffix.lower() or ".mp4"
    target = dest_dir / f"source{ext}"
    total = 0

    with httpx.stream("GET", clean_url, follow_redirects=True, timeout=120.0) as resp:
        # Verify final redirected URL is also safe against SSRF
        normalize_video_url(str(resp.url))
        resp.raise_for_status()
        cl = resp.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > max_bytes:
            raise ValueError(f"Video exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).")

        ctype = (resp.headers.get("content-type") or "").lower()
        if "text/html" in ctype:
            raise ValueError(
                "ลิงก์นี้ส่งกลับเป็นหน้าเว็บ (อาจติดสิทธิ์ส่วนตัวของ Google Drive หรือต้องใช้ yt-dlp)"
            )

        cd = resp.headers.get("content-disposition") or ""
        m_cd = re.search(r'filename="?([^";]+)"?', cd)
        if m_cd:
            cand = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(m_cd.group(1)).name).strip("._")
            if cand and Path(cand).suffix.lower() in VIDEO_EXTENSIONS:
                display_name = cand

        with target.open("wb") as out:
            for chunk in resp.iter_bytes(chunk_size=1024 * 128):
                total += len(chunk)
                if total > max_bytes:
                    target.unlink(missing_ok=True)
                    raise ValueError(f"Video exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).")
                out.write(chunk)

    if total < 1024:
        target.unlink(missing_ok=True)
        raise ValueError("Downloaded file is too small to be a valid video.")

    # Quick ffprobe sanity check
    try:
        from .pipeline import probe_video

        meta = probe_video(target)
        if float(meta.get("duration", 0)) <= 0:
            raise ValueError("Downloaded file has invalid duration.")
    except Exception as exc:
        target.unlink(missing_ok=True)
        raise ValueError(f"Downloaded file is not a playable video: {exc}") from exc

    return target, display_name
