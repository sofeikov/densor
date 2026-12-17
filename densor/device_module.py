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
    """Format unified virtual GPU VRAM and Tier-1 RAM status with per-node breakdown.

    Returns:
        Multi-line human-readable status summary string.
    """
    infos = cluster_info()
    total_b = sum(int(i["total_vram"]) for i in infos)
    used_b = sum(int(i["used_vram"]) for i in infos)
    tier0_total = sum(int(i.get("tier0_total", i["total_vram"])) for i in infos)
    tier0_used = sum(int(i.get("tier0_used", i["used_vram"])) for i in infos)
    tier1_total = sum(int(i.get("tier1_total", 0)) for i in infos)
    tier1_used = sum(int(i.get("tier1_used", 0)) for i in infos)
    tier2_total = sum(int(i.get("tier2_total", 0)) for i in infos)
    tier2_used = sum(int(i.get("tier2_used", 0)) for i in infos)
    mib = 1024**2
    has_tier1 = tier1_total > 0 or tier1_used > 0 or any(int(i.get("evictions", 0)) > 0 for i in infos)
    has_tier2 = tier2_total > 0 or tier2_used > 0 or any(bool(i.get("tier2_enabled", False)) for i in infos)

    if has_tier1 or has_tier2:
        pool_used = tier0_used + tier1_used + tier2_used
        pool_total = tier0_total + tier1_total + tier2_total
        tier2_frag = (
            f", Tier-2={tier2_used / mib:.1f}/{tier2_total / mib:.1f} MiB" if has_tier2 else ""
        )
        header = (
            f"Densor Unified Device (densor:0): {pool_used / mib:.1f} MiB / {pool_total / mib:.1f} MiB "
            f"(Tier-0={tier0_used / mib:.1f}/{tier0_total / mib:.1f} MiB, "
            f"Tier-1={tier1_used / mib:.1f}/{tier1_total / mib:.1f} MiB{tier2_frag}) across {len(infos)} nodes"
        )
    else:
        header = (
            f"Densor Unified Device (densor:0): {used_b / mib:.1f} MiB / {total_b / mib:.1f} MiB "
            f"across {len(infos)} nodes"
        )

    lines = [header]
    for idx, i in enumerate(infos):
        line = (
            f"  [{idx}] {i['name']} ({i['backend'].upper()} - {i['device_name']}): "
            f"used={i['used_vram'] / mib:.1f} MiB / total={i['total_vram'] / mib:.1f} MiB, "
            f"torch_alloc={i['torch_allocated'] / mib:.1f} MiB, shards={i['num_shards']}"
        )
        t1_tot = int(i.get("tier1_total", 0))
        t1_use = int(i.get("tier1_used", 0))
        t2_tot = int(i.get("tier2_total", 0))
        t2_use = int(i.get("tier2_used", 0))
        ev = int(i.get("evictions", 0))
        if t1_tot > 0 or t1_use > 0 or ev > 0 or t2_tot > 0 or t2_use > 0 or bool(i.get("tier2_enabled", False)):
            t0_tot = int(i.get("tier0_total", i["total_vram"]))
            t0_use = int(i.get("tier0_used", i["used_vram"]))
            line += (
                f", tier0={t0_use / mib:.1f}/{t0_tot / mib:.1f} MiB, "
                f"tier1={t1_use / mib:.1f}/{t1_tot / mib:.1f} MiB, evictions={ev}"
            )
            if t2_tot > 0 or t2_use > 0 or bool(i.get("tier2_enabled", False)):
                line += f", tier2={t2_use / mib:.1f}/{t2_tot / mib:.1f} MiB"
        lines.append(line)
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
