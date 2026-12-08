"""Environment utilities: seeding, GPU/memory reporting, OOM recovery, versions."""

from __future__ import annotations

import contextlib
import gc
import importlib
import logging
import os
import platform
import random
import sys
import time
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

import numpy as np
import torch

logger = logging.getLogger("jspace")
T = TypeVar("T")


def setup_logging(level: int = logging.INFO) -> None:
    """Configure readable logging for the notebook (idempotent)."""
    root = logging.getLogger()
    if not any(getattr(h, "_jspace", False) for h in root.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s | %(message)s", "%H:%M:%S"))
        handler._jspace = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    root.setLevel(level)
    for name in ("jspace", "jlens"):
        logging.getLogger(name).setLevel(level)


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (CPU + CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def is_kaggle() -> bool:
    """True when running inside a Kaggle kernel."""
    return "KAGGLE_KERNEL_RUN_TYPE" in os.environ or os.path.isdir("/kaggle/working")


def resolve_device(spec: str) -> torch.device:
    """Map ``"auto"`` to ``cuda:0`` (if available) else ``cpu``."""
    if spec == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def gpu_report() -> list[dict[str, Any]]:
    """Per-GPU name / total / free / allocated memory in GiB."""
    out = []
    if not torch.cuda.is_available():
        return out
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        out.append({
            "index": i,
            "name": torch.cuda.get_device_name(i),
            "capability": ".".join(map(str, torch.cuda.get_device_capability(i))),
            "total_gib": round(total / 2**30, 2),
            "free_gib": round(free / 2**30, 2),
            "allocated_gib": round(torch.cuda.memory_allocated(i) / 2**30, 2),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated(i) / 2**30, 2),
        })
    return out


def mem_str(device: torch.device | None = None) -> str:
    """One-line memory summary for logs."""
    if device is not None and device.type == "cuda":
        i = device.index or 0
        free, total = torch.cuda.mem_get_info(i)
        return (f"cuda:{i} alloc={torch.cuda.memory_allocated(i)/2**30:.2f}GiB "
                f"peak={torch.cuda.max_memory_allocated(i)/2**30:.2f}GiB free={free/2**30:.2f}/{total/2**30:.1f}GiB")
    try:
        import psutil  # type: ignore
        vm = psutil.virtual_memory()
        return f"cpu RAM used={vm.used/2**30:.1f}GiB avail={vm.available/2**30:.1f}GiB"
    except Exception:
        return "cpu"


def free_memory() -> None:
    """Run GC and release cached CUDA blocks."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_oom(exc: BaseException) -> bool:
    """True for CUDA out-of-memory errors (both the typed and the legacy form)."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


@contextlib.contextmanager
def measure(label: str, device: torch.device | None = None, sink: dict | None = None) -> Iterator[dict]:
    """Context manager recording wall time and peak CUDA memory of a block."""
    rec: dict[str, Any] = {"label": label}
    if device is not None and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    try:
        yield rec
    finally:
        rec["seconds"] = time.perf_counter() - t0
        if device is not None and device.type == "cuda":
            rec["peak_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
        if sink is not None:
            sink[label] = rec
        logger.info("[%s] %.1fs %s", label, rec["seconds"],
                    f"peak={rec.get('peak_gib', 0):.2f}GiB" if "peak_gib" in rec else "")


def retry_on_oom(fn: Callable[..., T], *args: Any, on_oom: Callable[[int], bool] | None = None,
                 max_retries: int = 4, **kwargs: Any) -> T:
    """Call ``fn``; on CUDA OOM free memory, call ``on_oom(attempt)`` and retry.

    ``on_oom`` should shrink the workload (e.g. halve a batch size) and return
    ``False`` if no further reduction is possible, which re-raises the error.
    """
    for attempt in range(max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except BaseException as exc:  # noqa: BLE001
            if not is_oom(exc) or attempt == max_retries:
                raise
            logger.warning("CUDA OOM (attempt %d): %s", attempt + 1, str(exc).splitlines()[0])
            free_memory()
            if on_oom is not None and not on_oom(attempt):
                raise
    raise RuntimeError("unreachable")


def software_versions() -> dict[str, str]:
    """Versions of the interpreter and key packages."""
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ("torch", "transformers", "datasets", "numpy", "pandas", "scipy", "matplotlib",
                "huggingface_hub", "safetensors", "jlens"):
        try:
            m = importlib.import_module(mod)
            out[mod] = getattr(m, "__version__", "installed")
        except Exception:
            out[mod] = "missing"
    out["cuda"] = str(torch.version.cuda)
    out["cudnn"] = str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else "n/a"
    return out


class ETA:
    """Throughput-based time estimate from measured per-item durations."""

    def __init__(self, total: int) -> None:
        self.total = total
        self.durations: list[float] = []

    def update(self, seconds: float) -> None:
        self.durations.append(seconds)

    def remaining_seconds(self, done: int) -> float:
        if not self.durations:
            return float("nan")
        recent = self.durations[-5:]
        return (self.total - done) * float(np.median(recent))

    def fmt(self, done: int) -> str:
        rem = self.remaining_seconds(done)
        if rem != rem:  # nan
            return "ETA n/a"
        return f"ETA {rem/60:.1f} min ({float(np.median(self.durations[-5:])):.1f}s/item)"
