"""PyTorch device module interface for ``torch.densor``."""

from __future__ import annotations

import copy
from typing import Any

import torch

from .enums import WorkerStatus
from .logging_utils import ensure_logging, get_logger
from .protocol import dtype_to_name
from .runtime import RUNTIME

logger = get_logger(__name__)

_TORCH_DEEPCOPY: Any = None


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
    """Return aggregate Tier-0 VRAM capacity in bytes across online workers.

    Returns:
        Sum of ``total_vram`` across all online/local nodes returned by :func:`cluster_info`.
    """
    return sum(
        int(w.get("total_vram", 0))
        for w in cluster_info()
        if w.get("status", WorkerStatus.ONLINE) in (WorkerStatus.ONLINE, WorkerStatus.LOCAL)
    )


def format_status() -> str:
    """Format unified virtual GPU VRAM and Tier-1 RAM status with per-node breakdown.

    Returns:
        Multi-line human-readable status summary string.
    """
    infos = cluster_info()
    online = [
        i
        for i in infos
        if i.get("status", WorkerStatus.ONLINE) in (WorkerStatus.ONLINE, WorkerStatus.LOCAL)
    ]
    degraded_count = len(infos) - len(online)
    total_b = sum(int(i.get("total_vram", 0)) for i in online)
    used_b = sum(int(i.get("used_vram", 0)) for i in online)
    tier0_total = sum(int(i.get("tier0_total", i.get("total_vram", 0))) for i in online)
    tier0_used = sum(int(i.get("tier0_used", i.get("used_vram", 0))) for i in online)
    tier1_total = sum(int(i.get("tier1_total", 0)) for i in online)
    tier1_used = sum(int(i.get("tier1_used", 0)) for i in online)
    tier2_total = sum(int(i.get("tier2_total", 0)) for i in online)
    tier2_used = sum(int(i.get("tier2_used", 0)) for i in online)
    mib = 1024**2
    has_tier1 = tier1_total > 0 or tier1_used > 0 or any(int(i.get("evictions", 0)) > 0 for i in online)
    has_tier2 = tier2_total > 0 or tier2_used > 0 or any(bool(i.get("tier2_enabled", False)) for i in online)
    node_label = (
        f"{len(online)}/{len(infos)} nodes online (DEGRADED)"
        if degraded_count > 0
        else f"{len(infos)} nodes"
    )

    if has_tier1 or has_tier2:
        pool_used = tier0_used + tier1_used + tier2_used
        pool_total = tier0_total + tier1_total + tier2_total
        tier2_frag = (
            f", Tier-2={tier2_used / mib:.1f}/{tier2_total / mib:.1f} MiB" if has_tier2 else ""
        )
        header = (
            f"Densor Unified Device (densor:0): {pool_used / mib:.1f} MiB / {pool_total / mib:.1f} MiB "
            f"(Tier-0={tier0_used / mib:.1f}/{tier0_total / mib:.1f} MiB, "
            f"Tier-1={tier1_used / mib:.1f}/{tier1_total / mib:.1f} MiB{tier2_frag}) across {node_label}"
        )
    else:
        header = (
            f"Densor Unified Device (densor:0): {used_b / mib:.1f} MiB / {total_b / mib:.1f} MiB "
            f"across {node_label}"
        )

    lines = [header]
    for idx, i in enumerate(infos):
        status = str(i.get("status", WorkerStatus.ONLINE))
        if status in (WorkerStatus.DEGRADED, WorkerStatus.OFFLINE):
            err = i.get("error") or "unreachable"
            attempt = int(i.get("reconnect_attempts", 0) or 0)
            retry_in = i.get("next_retry_in_s")
            retry_frag = f", attempt={attempt}" if attempt > 0 else ""
            if isinstance(retry_in, (int, float)) and retry_in > 0:
                retry_frag += f", retry_in={retry_in:.1f}s"
            lines.append(
                f"  [{idx}] {i.get('name', f'worker-{idx}')} ({status.upper()}): error={err}{retry_frag}"
            )
            continue
        backend_str = str(i.get("backend", "unknown")).upper()
        line = (
            f"  [{idx}] {i['name']} ({backend_str} - {i['device_name']}): "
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


def get_amp_supported_dtype() -> list[torch.dtype]:
    """Return the types that ``torch.autocast("densor")`` can use.

    Returns:
        List of 16-bit floating-point types.
    """
    return [torch.bfloat16, torch.float16]


def _copy_tensor(t: torch.Tensor, memo: dict[Any, Any]) -> torch.Tensor:
    """Copy the values of a tensor. Tensors that share memory share it again after the copy.

    Args:
        t: Densor tensor.
        memo: Copies of this ``copy.deepcopy`` call.

    Returns:
        New tensor on the same workers.
    """
    entry = RUNTIME._rebind_if_resized(t, RUNTIME._get_entry(t))
    if dtype_to_name(t.dtype) != entry.dtype_name:
        return t.clone()
    copies: dict[int, torch.Tensor] = memo.setdefault("densor", {})
    if entry.storage_id not in copies:
        whole = torch.empty(entry.base_shape, device="meta")
        copies[entry.storage_id] = t.as_strided(whole.shape, whole.stride(), 0).clone()
    return copies[entry.storage_id].as_strided(t.shape, t.stride(), t.storage_offset())


def install_deepcopy_hook() -> None:
    """Make ``copy.deepcopy`` work for densor tensors.

    PyTorch copies the storage of a tensor and builds a tensor on it. densor keeps the values on the
    workers, so it copies the tensor instead. Later calls do nothing.
    """
    global _TORCH_DEEPCOPY
    if _TORCH_DEEPCOPY is not None:
        return
    _TORCH_DEEPCOPY = torch.Tensor.__deepcopy__

    def _deepcopy(self: torch.Tensor, memo: dict[Any, Any]) -> torch.Tensor:
        """Copy a densor tensor, or use the PyTorch function for another tensor."""
        if type(self) is not torch.Tensor or self.device.type != "densor" or not self.is_leaf or id(self) in memo:
            return _TORCH_DEEPCOPY(self, memo)
        with torch.no_grad():
            copied = _copy_tensor(self, memo).requires_grad_(self.requires_grad)
            if self.grad is not None:
                copied.grad = copy.deepcopy(self.grad, memo)
        copied.__dict__ = copy.deepcopy(self.__dict__, memo)
        memo[id(self)] = copied
        return copied

    tensor_type: Any = torch.Tensor
    tensor_type.__deepcopy__ = _deepcopy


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
