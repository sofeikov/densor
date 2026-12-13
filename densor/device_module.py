"""PyTorch device module interface for ``torch.densor``."""

from __future__ import annotations

from typing import Any

from .logging_utils import ensure_logging, get_logger
from .runtime import RUNTIME

logger = get_logger(__name__)


def is_available() -> bool:
    """Return whether the ``densor`` backend is available.

    Returns:
        Always ``True`` once ``densor`` is imported.
    """
    return True


def is_initialized() -> bool:
    """Return whether the global Densor runtime has connected to a cluster.

    Returns:
        ``True`` if ``RUNTIME._cluster`` is initialized, otherwise ``False``.
    """
    return RUNTIME._cluster is not None


def device_count() -> int:
    """Return the number of virtual Densor devices exposed to PyTorch.

    Returns:
        Always ``1`` (representing unified virtual device ``densor:0``).
    """
    return 1


def current_device() -> int:
    """Return the active virtual Densor device index.

    Returns:
        Current virtual device index (always ``0``).
    """
    return RUNTIME._current_device


def set_device(device: Any) -> None:
    """Select the active virtual Densor device.

    Args:
        device: Device index or ``torch.device``-like object with ``index``.

    Raises:
        ValueError: If ``device`` resolves to an index other than ``0``.
    """
    idx = int(getattr(device, "index", device) or 0)
    if idx != 0:
        raise ValueError(f"densor exposes a single unified virtual device (densor:0), got {device}")
    RUNTIME._current_device = idx


def synchronize(device: Any = None) -> None:
    """Flush pending frees and synchronize all cluster GPU workers.

    Args:
        device: Optional target device specification forwarded to ``RUNTIME.synchronize``.
    """
    RUNTIME.synchronize(device)


def empty_cache() -> None:
    """Release unused cached GPU allocator memory on all cluster workers."""
    RUNTIME.empty_cache()


def memory_allocated(device: Any = None) -> int:
    """Return total allocated shard bytes across all connected workers.

    Args:
        device: Optional target device specification forwarded to ``RUNTIME.memory_allocated``.

    Returns:
        Total allocated bytes across the unified cluster pool.
    """
    return RUNTIME.memory_allocated(device)


def memory_reserved(device: Any = None) -> int:
    """Return total reserved memory bytes tracked for the virtual device.

    Args:
        device: Optional target device specification forwarded to ``RUNTIME.memory_allocated``.

    Returns:
        Total reserved bytes across the unified cluster pool.
    """
    return RUNTIME.memory_allocated(device)


def cluster_info() -> list[dict[str, Any]]:
    """Return live VRAM and shard telemetry dictionaries for all connected workers.

    Returns:
        List of per-worker telemetry dictionaries from ``RUNTIME.cluster_info()``.
    """
    return RUNTIME.cluster_info()


def total_vram() -> int:
    """Return aggregate Tier-0 VRAM capacity in bytes across all workers.

    Returns:
        Sum of ``total_vram`` across all nodes returned by :func:`cluster_info`.
    """
    return sum(int(w["total_vram"]) for w in cluster_info())


def format_status() -> str:
    """Format unified virtual GPU VRAM status and per-node breakdown.

    Returns:
        Multi-line human-readable status summary string.
    """
    infos = cluster_info()
    total_b = sum(i["total_vram"] for i in infos)
    used_b = sum(i["used_vram"] for i in infos)
    lines = [
        f"Densor Unified Device (densor:0): {used_b / (1024**2):.1f} MiB / {total_b / (1024**2):.1f} MiB across {len(infos)} nodes"
    ]
    for idx, i in enumerate(infos):
        lines.append(
            f"  [{idx}] {i['name']} ({i['backend'].upper()} - {i['device_name']}): "
            f"used={i['used_vram'] / (1024**2):.1f} MiB / total={i['total_vram'] / (1024**2):.1f} MiB, "
            f"torch_alloc={i['torch_allocated'] / (1024**2):.1f} MiB, shards={i['num_shards']}"
        )
    return "\n".join(lines)


def print_status() -> None:
    """Log unified virtual GPU VRAM status across all connected nodes at ``INFO`` level."""
    ensure_logging()
    for line in format_status().splitlines():
        logger.info("%s", line)


def _is_in_bad_fork() -> bool:
    """Return whether the process is inside an unsafe post-fork state.

    Returns:
        Always ``False`` for Densor's TCP-backed virtual device.
    """
    return False


def manual_seed(seed: int) -> None:
    """No-op PyTorch device-module hook for setting the current device RNG seed.

    Args:
        seed: Requested random seed value.
    """
    del seed


def manual_seed_all(seed: int) -> None:
    """No-op PyTorch device-module hook for setting all device RNG seeds.

    Args:
        seed: Requested random seed value.
    """
    del seed
