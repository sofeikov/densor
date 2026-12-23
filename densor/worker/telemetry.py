"""Worker hardware, memory tier, session, and P2P telemetry reporting."""

from __future__ import annotations

import os
import platform
import shutil
import uuid
from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from typing import Any

import torch

from ..enums import (
    Backend,
    MemoryTier,
)
from ..logging_utils import get_logger
from .core import _WorkerCore

logger = get_logger(__name__)

_INFO_LOCK_WAIT_S = 0.1
_INFO_UNLOCKED_ATTEMPTS = 3


class _WorkerTelemetryMixin(_WorkerCore):
    """Telemetry snapshot mixin for ``DensorWorker``."""

    def _info(self) -> dict[str, Any]:
        """Collect telemetry without waiting for a long operation to release the worker lock.

        An operation can hold the lock for many seconds. After a short wait, the counters are
        read without the lock and the result has ``"busy": True``.

        Returns:
            Dictionary returned in response to ``INFO`` RPCs.
        """
        if self.lock.acquire(timeout=_INFO_LOCK_WAIT_S):
            return self._collect_info(busy=False)
        for _ in range(_INFO_UNLOCKED_ATTEMPTS):
            try:
                return self._collect_info(busy=True)
            except (KeyError, RuntimeError):
                # A container changed while it was read.
                continue
        self.lock.acquire()
        return self._collect_info(busy=False)

    def _memory_id(self) -> str:
        """Name the physical memory that holds Tier-0.

        Two workers with the same value share this memory. The value is the same after a restart.

        Returns:
            Identity of a GPU with its own memory, or of the host. Two containers on one host have the
            same identity only for a GPU.
        """
        if self.backend == Backend.CUDA:
            try:
                return f"gpu/{torch.cuda.get_device_properties(self.device).uuid}"
            except (AssertionError, AttributeError, RuntimeError):
                logger.debug("The GPU has no identity, so its name on this host is used")
        node = uuid.getnode()
        # Python returns a random number with this bit when it finds no network address.
        host = platform.node() if node >> 40 & 1 else f"{platform.node()}-{node:012x}"
        return f"{host}/{self.device if self.backend == Backend.CUDA else 'ram'}"

    @contextmanager
    def _release_lock_on_exit(self) -> Generator[None]:
        """Release the already acquired worker lock when the block ends.

        Yields:
            Control to the block that needs the lock.
        """
        try:
            yield
        finally:
            self.lock.release()

    def _collect_info(self, *, busy: bool) -> dict[str, Any]:
        """Collect comprehensive memory, tiering, session, and OS telemetry.

        Args:
            busy: ``False`` when the caller acquired the worker lock, which this method then
                releases. ``True`` to read the counters without the lock.

        Returns:
            Telemetry dictionary.
        """
        with nullcontext() if busy else self._release_lock_on_exit():
            tier1_used = 0
            tier2_used = 0
            tier0_shard_bytes = 0
            tier0_shards = 0
            tier1_shards = 0
            tier2_shards = 0
            for sid, t in self.store.tier0.items():
                if sid in self._p2p_scratch_sids:
                    continue
                nb = self._nbytes(t)
                if self._shard_tier(sid) == MemoryTier.TIER1:
                    tier1_used += nb
                    tier1_shards += 1
                else:
                    tier0_shard_bytes += nb
                    tier0_shards += 1
            for sid, t in self.store.tier1.items():
                if sid in self._p2p_scratch_sids:
                    continue
                nb = self._nbytes(t)
                if self._shard_tier(sid) == MemoryTier.TIER2:
                    tier2_used += nb
                    tier2_shards += 1
                else:
                    tier1_used += nb
                    tier1_shards += 1
            tier2_entries = [entry for sid, entry in self.store.tier2.items() if sid not in self._p2p_scratch_sids]
            tier2_used += sum(entry.nbytes for entry in tier2_entries)
            tier2_shards += len(tier2_entries)
            num_shards = tier0_shards + tier1_shards + tier2_shards
            shard_bytes = tier0_shard_bytes + tier1_used + tier2_used
            tier1_pinned_bytes = self.store.tier1_pinned_bytes()
            host_pool_bytes = self.store.host_pool_bytes()
            host_copy_bytes = self.store.host_copy_bytes()
            dropped_bytes = int(self.store.dropped_bytes)
            sessions = self._sessions_summary_locked()
            session_bytes = {s["session_id"]: int(s["bytes"]) for s in sessions}
            reaped_sessions = int(self.reaped_sessions)
            reaped_shards = int(self.reaped_shards)
            reaped_bytes = int(self.reaped_bytes)
            evictions = int(self.store.evictions)
            promotions = int(self.store.promotions)
            t0_to_t1 = int(self.store.tier0_to_tier1_bytes)
            t1_to_t0 = int(self.store.tier1_to_tier0_bytes)
            t0_to_t2 = int(self.store.tier0_to_tier2_bytes)
            t1_to_t2 = int(self.store.tier1_to_tier2_bytes)
            t2_to_t1 = int(self.store.tier2_to_tier1_bytes)
            t2_to_t0 = int(self.store.tier2_to_tier0_bytes)
            tier2_spills = int(self.store.tier2_spills)
            tier2_promotions = int(self.store.tier2_promotions)
            tier2_prefetches = int(self.store.tier2_prefetches)
            tier2_prefetch_bytes = int(self.store.tier2_prefetch_bytes)
            oom_retries = int(self.store.oom_retries)
            direct_tier1_allocs = int(self.store.direct_tier1_allocs)
            direct_tier2_allocs = int(self.store.direct_tier2_allocs)
            tier1_enabled = bool(self.store.tier1_enabled)
            tier2_enabled = bool(self.store.tier2_enabled)
            tier2_arenas = self.store.tier2_arena_count()
            tier2_arena_bytes = self.store.tier2_arena_bytes()
            explicit_vram_budget = bool(self.store.explicit_vram_budget)
            vram_budget = self.store.vram_budget
            ram_budget = self.store.ram_budget
            nvme_budget = self.store.nvme_budget
            nvme_cache_dir = str(self.store.nvme_cache_dir) if self.store.nvme_cache_dir is not None else None
            if self.backend == Backend.CUDA:
                free_b, total_b = torch.cuda.mem_get_info(self.device)
                torch_alloc = int(torch.cuda.memory_allocated(self.device))
                torch_res = int(torch.cuda.memory_reserved(self.device))
                used_vram = int(total_b - free_b)
                driver_vram = torch_res
            elif self.backend == Backend.MPS:
                total_b = int(torch.mps.recommended_max_memory())
                torch_alloc = int(torch.mps.current_allocated_memory())
                driver_vram = int(torch.mps.driver_allocated_memory())
                torch_res = driver_vram
                used_vram = max(torch_alloc, driver_vram)
            else:
                total_b = 8 * 1024 * 1024 * 1024
                torch_alloc = tier0_shard_bytes
                torch_res = tier0_shard_bytes
                driver_vram = tier0_shard_bytes
                used_vram = tier0_shard_bytes

        util_gpu = 0
        ioreg_in_use = 0
        ioreg_alloc = 0
        if self.backend == Backend.CUDA:
            import densor.worker as _worker_pkg

            smi = _worker_pkg._query_nvidia_smi()
            if smi:
                used_vram = smi["smi_used_bytes"]
                total_b = smi["smi_total_bytes"]
                util_gpu = smi["util_gpu"]
        elif self.backend == Backend.MPS:
            import densor.worker as _worker_pkg

            io = _worker_pkg._query_ioreg_gpu()
            ioreg_in_use = io.get("ioreg_in_use", 0)
            ioreg_alloc = io.get("ioreg_alloc", 0)
            util_gpu = io.get("util_gpu", 0)

        import densor.worker as _worker_pkg

        host_ram_used, host_ram_total = _worker_pkg._query_host_ram()

        if explicit_vram_budget and vram_budget is not None:
            tier0_total = int(vram_budget)
            tier0_used = tier0_shard_bytes
            tier1_total = (int(ram_budget) if ram_budget is not None else host_ram_total) if tier1_enabled else 0
        elif tier1_enabled:
            tier0_total = total_b
            tier0_used = tier0_shard_bytes
            tier1_total = int(ram_budget) if ram_budget is not None else host_ram_total
        elif tier2_enabled and vram_budget is not None:
            tier0_total = total_b
            tier0_used = tier0_shard_bytes
            tier1_total = 0
        else:
            tier0_total = total_b
            tier0_used = used_vram
            tier1_total = int(ram_budget) if (ram_budget is not None and ram_budget > 0) else 0

        if not tier2_enabled:
            tier2_total = 0
        elif nvme_budget is not None:
            tier2_total = int(nvme_budget)
        else:
            try:
                tier2_total = int(shutil.disk_usage(str(self.store.nvme_cache_dir)).free) + tier2_used
            except Exception:
                tier2_total = tier2_used

        return {
            "ok": True,
            "name": self.name,
            "backend": self.backend,
            "device_name": self.device_name,
            "auth_enabled": self.auth_token is not None,
            "require_allowed_load_roots": bool(self.require_allowed_load_roots),
            "http_range_requests": int(self.http_range_requests),
            "http_range_bytes": int(self.http_range_bytes),
            "total_vram": total_b,
            "used_vram": used_vram,
            "tier0_total": tier0_total,
            "tier0_used": tier0_used,
            "tier0_shard_bytes": tier0_shard_bytes,
            "tier0_shards": tier0_shards,
            "tier1_total": tier1_total,
            "tier1_used": tier1_used,
            "tier1_shards": tier1_shards,
            "tier1_pinned_bytes": tier1_pinned_bytes,
            "host_pool_bytes": host_pool_bytes,
            "host_copy_bytes": host_copy_bytes,
            "dropped_bytes": dropped_bytes,
            "tier1_enabled": tier1_enabled,
            "tier2_total": tier2_total,
            "tier2_used": tier2_used,
            "tier2_shards": tier2_shards,
            "tier2_enabled": tier2_enabled,
            "tier2_arenas": tier2_arenas,
            "tier2_arena_bytes": tier2_arena_bytes,
            "nvme_cache_dir": nvme_cache_dir,
            "nvme_budget": nvme_budget,
            "tier2_spills": tier2_spills,
            "tier2_promotions": tier2_promotions,
            "tier2_prefetches": tier2_prefetches,
            "tier2_prefetch_bytes": tier2_prefetch_bytes,
            "direct_tier2_allocs": direct_tier2_allocs,
            "vram_budget": vram_budget,
            "explicit_vram_budget": explicit_vram_budget,
            "memory_id": self._memory_id(),
            "ram_budget": ram_budget,
            "ram_reserve": self.store.ram_reserve,
            "evictions": evictions,
            "promotions": promotions,
            "oom_retries": oom_retries,
            "direct_tier1_allocs": direct_tier1_allocs,
            "tier0_to_tier1_bytes": t0_to_t1,
            "tier1_to_tier0_bytes": t1_to_t0,
            "tier1_dma_bytes": t0_to_t1 + t1_to_t0,
            "tier0_to_tier2_bytes": t0_to_t2,
            "tier1_to_tier2_bytes": t1_to_t2,
            "tier2_to_tier1_bytes": t2_to_t1,
            "tier2_to_tier0_bytes": t2_to_t0,
            "wire_compress": self.wire_compress.value,
            "wire_dtype": self.wire_dtype.value,
            "wire_capabilities": self.wire_capabilities(),
            "host_ram_total": host_ram_total,
            "host_ram_used": host_ram_used,
            "driver_vram": driver_vram,
            "torch_allocated": torch_alloc,
            "torch_reserved": torch_res,
            "shard_bytes": shard_bytes,
            "num_shards": num_shards,
            "session_count": len(sessions),
            "sessions": sessions,
            "session_bytes": session_bytes,
            "reaped_sessions": reaped_sessions,
            "reaped_shards": reaped_shards,
            "reaped_bytes": reaped_bytes,
            "util_gpu": util_gpu,
            "ioreg_in_use": ioreg_in_use,
            "ioreg_alloc": ioreg_alloc,
            "p2p": self.peer_table.status(),
            "p2p_endpoint": {
                "host": self.advertise_host,
                "port": self.advertise_port,
            },
            "instance_id": self.instance_id,
            "wake_count": int(self.wake_count),
            "last_wake_at": self.last_wake_at,
            "busy": busy,
            "pid": os.getpid(),
        }

