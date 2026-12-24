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


def ensure_cuda_runtime_paths() -> list[str]:
    """Discover nvidia/*/lib and torch/lib directories and preload cuBLAS/cuDNN for CTranslate2."""
    global _CUDA_LIBS_CHECKED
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

        # Preload shared libraries into current process global symbol table if present
        patterns = (
            "libcublas.so*",
            "libcublasLt.so*",
            "libcudnn.so*",
            "libcudnn_ops*.so*",
            "libcudnn_cnn*.so*",
        )
        for dpath in candidate_dirs:
            for pat in patterns:
                for so_file in sorted(dpath.glob(pat)):
                    if so_file.is_file():
                        try:
                            ctypes.CDLL(str(so_file), mode=ctypes.RTLD_GLOBAL)
                        except OSError:
                            pass

        return list(_DISCOVERED_CUDA_DIRS)


def mark_cuda_unavailable(reason: str = "") -> None:
    """Disable further CUDA attempts in this process after a lazy cuBLAS/cuDNN runtime failure."""
    global _CUDA_BROKEN
    with _CUDA_INIT_LOCK:
        if not _CUDA_BROKEN:
            _CUDA_BROKEN = True
            logger.warning("Disabling CUDA for remaining CTranslate2 calls (%s); using CPU int8.", reason)


def is_cuda_runtime_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("cuda", "cudnn", "cublas", "nvrtc", "curand", "cufft"))


def detect_ct2_device() -> tuple[str, str]:
    """Return (device, compute_type) for CTranslate2, honoring SUBTRANSLATE_DEVICE override."""
    forced = os.environ.get("SUBTRANSLATE_DEVICE", "").strip().lower()
    if forced == "cpu" or _CUDA_BROKEN:
        return "cpu", "int8"

    ensure_cuda_runtime_paths()
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception as exc:
        logger.debug("CUDA device probe fell back to CPU: %s", exc)
    return "cpu", "int8"
