"""Controller and worker shard-leak assertions for densor.judge."""

from __future__ import annotations

import gc

import densor
from densor.enums import Backend

from .tolerances import SHARD_LEAK, Failure

_CUDA_WORKSPACE_ALLOWANCE_BYTES = 16 * 1024 * 1024


def flush_and_sync() -> None:
    """Sweep C++ deleter frees, collect cycles only when storages remain, and sync."""
    densor.RUNTIME.sweep_freed()
    with densor.RUNTIME._lock:
        remaining = len(densor.RUNTIME._storages)
    if remaining > 0:
        gc.collect()
        densor.RUNTIME.sweep_freed()
        with densor.RUNTIME._lock:
            remaining = len(densor.RUNTIME._storages)
        if remaining > 0:
            gc.collect()
            densor.RUNTIME.sweep_freed()
    densor.synchronize()


def capture_leak_baseline() -> dict[str, dict[str, int]]:
    """Capture clean per-worker baseline allocation metrics before running cases.

    Returns:
        Mapping from worker endpoint/name to baseline allocation counters.
    """
    flush_and_sync()
    baseline: dict[str, dict[str, int]] = {}
    for w in densor.cluster_info():
        key = str(w.get("endpoint") or w.get("name"))
        baseline[key] = {
            "torch_allocated": int(w.get("torch_allocated", 0)),
            "tier0_used": int(w.get("tier0_used", 0)),
            "tier1_used": int(w.get("tier1_used", 0)),
        }
    return baseline


def assert_no_leaks(
    baseline: dict[str, dict[str, int]] | None = None,
    *,
    strict_tier0_used: bool | None = None,
) -> Failure | None:
    """Verify zero leaked storages, zero shards, and zero Tier-0/Tier-1 shard bytes.

    Args:
        baseline: Optional baseline allocation metrics from :func:`capture_leak_baseline`.
        strict_tier0_used: Override whether ``tier0_used == 0`` is strictly enforced.

    Returns:
        :class:`Failure` with category ``SHARD_LEAK`` if leaks exist, else ``None``.
    """
    flush_and_sync()

    with densor.RUNTIME._lock:
        num_storages = len(densor.RUNTIME._storages)
    alloc_bytes = int(densor.RUNTIME.memory_allocated())
    if num_storages != 0 or alloc_bytes != 0:
        return Failure(
            SHARD_LEAK,
            f"Controller leaked {num_storages} storages ({alloc_bytes} bytes) after gc+sync",
        )

    infos = densor.cluster_info()
    issues: list[str] = []
    for w in infos:
        name = str(w.get("name", "worker"))
        backend = str(w.get("backend", Backend.CPU)).lower()
        num_shards = int(w.get("num_shards", 0))
        shard_bytes = int(w.get("shard_bytes", 0))
        tier0_shard_bytes = int(w.get("tier0_shard_bytes", 0))
        tier0_used = int(w.get("tier0_used", 0))
        tier1_used = int(w.get("tier1_used", 0))
        torch_alloc = int(w.get("torch_allocated", 0))
        vram_budget = w.get("vram_budget")

        if num_shards != 0:
            issues.append(f"{name}: num_shards={num_shards} (expected 0)")
        if shard_bytes != 0:
            issues.append(f"{name}: shard_bytes={shard_bytes} (expected 0)")
        if tier0_shard_bytes != 0:
            issues.append(f"{name}: tier0_shard_bytes={tier0_shard_bytes} (expected 0)")
        if tier1_used != 0:
            issues.append(f"{name}: tier1_used={tier1_used} (expected 0)")

        check_tier0 = strict_tier0_used if strict_tier0_used is not None else (
            vram_budget is not None or backend == Backend.CPU
        )
        if check_tier0 and tier0_used != 0:
            issues.append(f"{name}: tier0_used={tier0_used} (expected 0)")

        key = str(w.get("endpoint") or name)
        base_alloc = int((baseline or {}).get(key, {}).get("torch_allocated", 0))
        if backend == Backend.MPS and torch_alloc > base_alloc:
            issues.append(f"{name} (mps): torch_allocated={torch_alloc} > baseline {base_alloc}")
        elif backend == Backend.CUDA and torch_alloc > base_alloc + _CUDA_WORKSPACE_ALLOWANCE_BYTES:
            issues.append(
                f"{name} (cuda): torch_allocated={torch_alloc} > baseline+16MiB ({base_alloc + _CUDA_WORKSPACE_ALLOWANCE_BYTES})"
            )

    if issues:
        return Failure(
            SHARD_LEAK,
            f"Leaked shards/memory detected on {len(issues)} check(s)",
            issues,
        )
    return None
