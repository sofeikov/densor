"""Device selection, VRAM/RAM constants, and hardware probe helpers for workers."""

from __future__ import annotations

import re
import subprocess
import sys
from typing import Any

import torch

from ..enums import (
    Backend,
)
from ..logging_utils import get_logger
from ..protocol import (
    FP8_DTYPES,
)

logger = get_logger(__name__)

_MPS_UNSUPPORTED_DTYPES: frozenset[torch.dtype] = frozenset({torch.float64}) | FP8_DTYPES


DEFAULT_CUDA_VRAM_HIGH_WATER: float = 0.85


DEFAULT_CUDA_VRAM_RESERVE: int = 384 * 1024 * 1024


DEFAULT_CUDA_RAM_FRACTION: float = 0.75


def _is_oom_error(exc: BaseException) -> bool:
    """Return whether ``exc`` represents a PyTorch/CUDA/MPS out-of-memory error.

    Args:
        exc: Raised exception instance.

    Returns:
        ``True`` if ``exc`` is ``torch.OutOfMemoryError`` or an OOM ``RuntimeError``.
    """
    oom_cls = getattr(torch, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "out of memory" in msg or "oom" in msg
    return False


def _select_device(requested: Backend | str) -> torch.device:
    """Resolve a requested device string into a concrete :class:`torch.device`.

    Args:
        requested: Device specification string (``"auto"``, ``"cpu"``, ``"mps"``,
            or ``"cuda:N"``).

    Returns:
        Selected PyTorch execution device.
    """
    if requested != Backend.AUTO:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device(f"{Backend.CUDA}:0")
    if torch.backends.mps.is_available():
        return torch.device(Backend.MPS)
    return torch.device(Backend.CPU)


def _query_nvidia_smi() -> dict[str, Any] | None:
    """Query local NVIDIA GPU name, memory usage, and utilization via ``nvidia-smi``.

    Returns:
        Dictionary with ``smi_name``, ``smi_used_bytes``, ``smi_total_bytes``,
        and ``util_gpu`` keys, or ``None`` if ``nvidia-smi`` is unavailable.
    """
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        if not out:
            return None
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 4:
            return {
                "smi_name": parts[0],
                "smi_used_bytes": int(parts[1]) * 1024 * 1024,
                "smi_total_bytes": int(parts[2]) * 1024 * 1024,
                "util_gpu": int(parts[3]),
            }
    except Exception:
        return None
    return None


def _query_ioreg_gpu() -> dict[str, int]:
    """Query Apple Silicon ``IOAccelerator`` GPU memory and utilization stats.

    Returns:
        Dictionary containing optional ``ioreg_in_use``, ``ioreg_alloc``, and
        ``util_gpu`` integer telemetry values.
    """
    info: dict[str, int] = {}
    try:
        out = subprocess.check_output(
            ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
            text=True,
            timeout=2.0,
        )
        m_in_use = re.search(r'"In use system memory"=(\d+)', out)
        m_alloc = re.search(r'"Alloc system memory"=(\d+)', out)
        m_util = re.search(r'"Device Utilization %"=(\d+)', out)
        if m_in_use:
            info["ioreg_in_use"] = int(m_in_use.group(1))
        if m_alloc:
            info["ioreg_alloc"] = int(m_alloc.group(1))
        if m_util:
            info["util_gpu"] = int(m_util.group(1))
    except Exception:
        pass
    return info


def _get_mac_chip_name() -> str:
    """Return a human-readable Apple Silicon GPU display name using ``sysctl``.

    Returns:
        Formatted chip name suffixed with ``"(MPS)"``.
    """
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
            timeout=1.0,
        ).strip()
        if out:
            return f"{out} (MPS)"
    except Exception:
        pass
    return "Apple Silicon GPU (MPS)"


def _query_host_ram() -> tuple[int, int]:
    """Return ``(used_bytes, total_bytes)`` of host RAM using stdlib-only OS probes.

    Returns:
        Tuple of ``(used_bytes, total_bytes)``, or ``(0, 0)`` if probing fails.
    """
    try:
        if sys.platform == "darwin":
            total_b = int(
                subprocess.check_output(
                    ["sysctl", "-n", "hw.memsize"],
                    text=True,
                    timeout=1.0,
                ).strip()
            )
            page_size = int(
                subprocess.check_output(
                    ["sysctl", "-n", "hw.pagesize"],
                    text=True,
                    timeout=1.0,
                ).strip()
            )
            vm_out = subprocess.check_output(["vm_stat"], text=True, timeout=1.0)
            pages: dict[str, int] = {}
            for line in vm_out.splitlines():
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                m = re.search(r"(\d+)", v)
                if m:
                    pages[k.strip()] = int(m.group(1))
            used_pages = (
                pages.get("Pages active", 0)
                + pages.get("Pages wired down", 0)
                + pages.get("Pages occupied by compressor", 0)
            )
            used_b = min(max(used_pages * page_size, 0), total_b)
            return used_b, total_b

        if sys.platform.startswith("linux"):
            meminfo: dict[str, int] = {}
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if ":" not in line:
                        continue
                    k, v = line.split(":", 1)
                    m = re.search(r"(\d+)", v)
                    if m:
                        meminfo[k.strip()] = int(m.group(1)) * 1024
            total_b = meminfo.get("MemTotal", 0)
            if total_b <= 0:
                return 0, 0
            if "MemAvailable" in meminfo:
                avail_b = meminfo["MemAvailable"]
            else:
                avail_b = (
                    meminfo.get("MemFree", 0)
                    + meminfo.get("Buffers", 0)
                    + meminfo.get("Cached", 0)
                )
            used_b = min(max(total_b - avail_b, 0), total_b)
            return used_b, total_b
    except Exception:
        pass
    return 0, 0

