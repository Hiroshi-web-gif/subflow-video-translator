"""Runtime device detection and CUDA shared-library preloading for Colab / Linux GPUs."""

from __future__ import annotations

import ctypes
import logging
import os
import site
import sys
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

_CUDA_INIT_LOCK = threading.Lock()
_CUDA_LIBS_CHECKED = False
_CUDA_BROKEN = False
_DISCOVERED_CUDA_DIRS: list[str] = []
_HW_GPU_CACHE: bool | None = None
_CT2_DEVICE_CACHE: tuple[str, bool, tuple[str, str]] | None = None


def has_nvidia_gpu_hardware() -> bool:
    """Fast <0.1ms check for an attached NVIDIA GPU without spawning nvidia-smi or importing heavy packages."""
    global _HW_GPU_CACHE
    if _HW_GPU_CACHE is not None:
        return _HW_GPU_CACHE

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip().lower()
    if vis in {"-1", "none", "void"}:
        _HW_GPU_CACHE = False
        return False

    # Linux / Google Colab container device nodes (instant stat syscall)
    if (
        Path("/dev/nvidia0").exists()
        or Path("/dev/nvidiactl").exists()
        or Path("/proc/driver/nvidia/version").exists()
    ):
        _HW_GPU_CACHE = True
        return True

    # Fallback check for non-standard container mounts via lightweight driver stub
    for driver_so in ("libcuda.so.1", "libcuda.so"):
        try:
            ctypes.CDLL(driver_so)
            _HW_GPU_CACHE = True
            return True
        except OSError:
            continue

    _HW_GPU_CACHE = False
    return False


def ensure_cuda_runtime_paths() -> list[str]:
    """Discover nvidia/*/lib and torch/lib directories and preload core cuBLAS/cuDNN dispatchers when GPU exists."""
    global _CUDA_LIBS_CHECKED
    if not has_nvidia_gpu_hardware():
        return []

    with _CUDA_INIT_LOCK:
        if _CUDA_LIBS_CHECKED:
            return list(_DISCOVERED_CUDA_DIRS)
        _CUDA_LIBS_CHECKED = True

        search_roots: list[Path] = []
        raw_roots = list(sys.path) + site.getsitepackages()
        try:
            raw_roots.append(site.getusersitepackages())
        except Exception:
            pass
        for p in raw_roots:
            if p:
                hp = Path(p)
                if hp.is_dir():
                    search_roots.append(hp)
        for sys_dir in ("/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"):
            sp = Path(sys_dir)
            if sp.is_dir():
                _DISCOVERED_CUDA_DIRS.append(str(sp))

        seen = set(_DISCOVERED_CUDA_DIRS)
        candidate_dirs: list[Path] = []
        for root in search_roots:
            torch_lib = root / "torch" / "lib"
            if torch_lib.is_dir() and str(torch_lib) not in seen:
                seen.add(str(torch_lib))
                _DISCOVERED_CUDA_DIRS.insert(0, str(torch_lib))
                candidate_dirs.append(torch_lib)
            nvidia_root = root / "nvidia"
            if nvidia_root.is_dir():
                for sub in sorted(nvidia_root.glob("*/lib")):
                    if sub.is_dir() and str(sub) not in seen:
                        seen.add(str(sub))
                        _DISCOVERED_CUDA_DIRS.insert(0, str(sub))
                        candidate_dirs.append(sub)

        if _DISCOVERED_CUDA_DIRS:
            cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
            cur_parts = [x for x in cur_ld.split(":") if x]
            merged = [d for d in _DISCOVERED_CUDA_DIRS if d not in cur_parts] + cur_parts
            os.environ["LD_LIBRARY_PATH"] = ":".join(merged)

        # Only preload top-level dispatchers once per unique realpath (skip 700MB sub-engines & duplicate symlinks)
        patterns = (
            "libcublas.so*",
            "libcublasLt.so*",
            "libcudnn.so*",
        )
        loaded_realpaths: set[Path] = set()
        for dpath in candidate_dirs:
            for pat in patterns:
                for so_file in sorted(dpath.glob(pat)):
                    if not so_file.is_file():
                        continue
                    real_so = so_file.resolve()
                    if real_so in loaded_realpaths:
                        continue
                    try:
                        ctypes.CDLL(str(real_so), mode=ctypes.RTLD_GLOBAL)
                        loaded_realpaths.add(real_so)
                    except OSError:
                        pass

        return list(_DISCOVERED_CUDA_DIRS)


def mark_cuda_unavailable(reason: str = "") -> None:
    """Disable further CUDA attempts in this process after a lazy cuBLAS/cuDNN runtime failure."""
    global _CUDA_BROKEN, _CT2_DEVICE_CACHE
    with _CUDA_INIT_LOCK:
        if not _CUDA_BROKEN:
            _CUDA_BROKEN = True
            _CT2_DEVICE_CACHE = None
            logger.warning("Disabling CUDA for remaining CTranslate2 calls (%s); using CPU int8.", reason)


def is_cuda_runtime_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("cuda", "cudnn", "cublas", "nvrtc", "curand", "cufft"))


def detect_ct2_device() -> tuple[str, str]:
    """Return cached (device, compute_type) for CTranslate2 in <0.1ms when no GPU or already probed."""
    global _CT2_DEVICE_CACHE
    forced = os.environ.get("SUBTRANSLATE_DEVICE", "").strip().lower()
    if forced == "cpu" or _CUDA_BROKEN:
        return "cpu", "int8"

    if _CT2_DEVICE_CACHE is not None and _CT2_DEVICE_CACHE[0] == forced and _CT2_DEVICE_CACHE[1] == _CUDA_BROKEN:
        return _CT2_DEVICE_CACHE[2]

    if not has_nvidia_gpu_hardware():
        res = ("cpu", "int8")
        _CT2_DEVICE_CACHE = (forced, _CUDA_BROKEN, res)
        return res

    ensure_cuda_runtime_paths()
    res = ("cpu", "int8")
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            res = ("cuda", "float16")
    except Exception as exc:
        logger.debug("CUDA device probe fell back to CPU: %s", exc)

    _CT2_DEVICE_CACHE = (forced, _CUDA_BROKEN, res)
    return res
