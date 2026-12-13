"""Heterogeneous GPU worker daemon (CUDA / MPS / CPU) for densor."""

from __future__ import annotations

import gc
import itertools
import os
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections import OrderedDict
from collections.abc import Callable, Iterator, MutableMapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, TypeVar

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import typer

from .cli_utils import run_typer_cli
from .logging_utils import configure_logging, get_logger
from .protocol import dtype_to_name, name_to_dtype, pack_tensor, recv_frame, send_frame, unpack_tensor

logger = get_logger(__name__)

_T = TypeVar("_T")

DEFAULT_CUDA_VRAM_HIGH_WATER: float = 0.85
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


@dataclass(frozen=True)
class TierMoveStats:
    """Accumulates Tier-0 <-> Tier-1 eviction and promotion counts and byte volumes."""

    evictions: int = 0
    promotions: int = 0
    evicted_bytes: int = 0
    promoted_bytes: int = 0

    def __add__(self, other: TierMoveStats) -> TierMoveStats:
        """Combine two :class:`TierMoveStats` deltas elementwise.

        Args:
            other: Second movement delta to accumulate.

        Returns:
            Summed :class:`TierMoveStats` instance.
        """
        return TierMoveStats(
            evictions=self.evictions + other.evictions,
            promotions=self.promotions + other.promotions,
            evicted_bytes=self.evicted_bytes + other.evicted_bytes,
            promoted_bytes=self.promoted_bytes + other.promoted_bytes,
        )

    def to_rpc_fields(self) -> dict[str, int]:
        """Serialize non-zero DMA movement counters for RPC responses and profiling.

        Returns:
            Dictionary containing non-zero ``evicted``, ``evictions_delta``,
            ``promotions_delta``, ``dma_to_tier1_bytes``, and ``dma_to_tier0_bytes`` keys.
        """
        fields: dict[str, int] = {}
        if self.evictions > 0:
            fields["evicted"] = self.evictions
            fields["evictions_delta"] = self.evictions
        if self.promotions > 0:
            fields["promotions_delta"] = self.promotions
        if self.evicted_bytes > 0:
            fields["dma_to_tier1_bytes"] = self.evicted_bytes
        if self.promoted_bytes > 0:
            fields["dma_to_tier0_bytes"] = self.promoted_bytes
        return fields


class ShardStore(MutableMapping[int, torch.Tensor]):
    """Two-tier LRU shard store managing Tier-0 GPU VRAM and Tier-1 pinned host RAM."""

    def __init__(
        self,
        *,
        device: torch.device,
        total_vram: int,
        host_ram_total: int,
        vram_budget: int | None = None,
        ram_budget: int | None = None,
        vram_high_water: float = DEFAULT_CUDA_VRAM_HIGH_WATER,
        ram_fraction: float = DEFAULT_CUDA_RAM_FRACTION,
        sync_fn: Callable[[], None] | None = None,
        empty_cache_fn: Callable[[], None] | None = None,
        target_device_fn: Callable[[torch.dtype], torch.device] | None = None,
        on_tier_change: Callable[[int, str], None] | None = None,
    ) -> None:
        """Initialize the tiered shard store and resolve backend-specific tier budgets.

        Args:
            device: Target PyTorch execution device for Tier-0 shards.
            total_vram: Physical or recommended Tier-0 memory capacity in bytes.
            host_ram_total: Total host system RAM in bytes.
            vram_budget: Optional Tier-0 cap (``None`` uses backend policy, ``0`` disables Tier-1).
            ram_budget: Optional Tier-1 cap (``None`` uses backend policy, ``0`` disables Tier-1).
            vram_high_water: Default CUDA Tier-0 high-water fraction before LRU eviction.
            ram_fraction: Default CUDA Tier-1 host RAM fraction when ``ram_budget`` is ``None``.
            sync_fn: Optional device synchronization callback.
            empty_cache_fn: Optional driver cache-flush callback.
            target_device_fn: Optional dtype-aware Tier-0 device resolver.
            on_tier_change: Optional callback invoked with ``(shard_id, tier)`` on tier moves.

        Raises:
            ValueError: If ``vram_budget`` or ``ram_budget`` is negative.
        """
        if vram_budget is not None and int(vram_budget) < 0:
            raise ValueError(f"vram_budget must be >= 0, got {vram_budget}")
        if ram_budget is not None and int(ram_budget) < 0:
            raise ValueError(f"ram_budget must be >= 0, got {ram_budget}")

        self.device: torch.device = device
        self.backend: str = device.type
        self.total_vram: int = max(0, int(total_vram))
        self.host_ram_total: int = max(0, int(host_ram_total))
        self._sync_fn: Callable[[], None] = sync_fn if sync_fn is not None else (lambda: None)
        self._empty_cache_fn: Callable[[], None] = empty_cache_fn if empty_cache_fn is not None else (lambda: None)
        self._target_device_fn: Callable[[torch.dtype], torch.device] = (
            target_device_fn if target_device_fn is not None else (lambda _dt: self.device)
        )
        self._on_tier_change: Callable[[int, str], None] | None = on_tier_change
        self._warned_pin_failure: bool = False

        vb = int(vram_budget) if vram_budget is not None else None
        rb = int(ram_budget) if ram_budget is not None else None

        if vb == 0 or rb == 0:
            self.tier1_enabled: bool = False
            self.explicit_vram_budget: bool = False
            self.vram_budget: int | None = None
            self.ram_budget: int | None = 0 if rb == 0 else None
        elif vb is not None:
            self.tier1_enabled = True
            self.explicit_vram_budget = True
            self.vram_budget = vb
            self.ram_budget = rb
        elif self.backend == "cuda":
            self.tier1_enabled = True
            self.explicit_vram_budget = False
            self.vram_budget = max(1, int(self.total_vram * vram_high_water)) if self.total_vram > 0 else None
            if rb is not None:
                self.ram_budget = rb
            elif self.host_ram_total > 0:
                self.ram_budget = max(1, int(self.host_ram_total * ram_fraction))
            else:
                self.ram_budget = None
        else:
            # MPS already uses unified system memory; CPU workers skip Tier-1 unless budgeted.
            self.tier1_enabled = False
            self.explicit_vram_budget = False
            self.vram_budget = None
            self.ram_budget = rb if (rb is not None and self.backend == "cpu") else None

        self.tier0: OrderedDict[int, torch.Tensor] = OrderedDict()
        self.tier1: dict[int, torch.Tensor] = {}
        self.evictions: int = 0
        self.promotions: int = 0
        self.tier0_to_tier1_bytes: int = 0
        self.tier1_to_tier0_bytes: int = 0
        self.oom_retries: int = 0
        self.direct_tier1_allocs: int = 0

    @staticmethod
    def nbytes(tensor: torch.Tensor) -> int:
        """Compute total byte footprint of a tensor shard.

        Args:
            tensor: PyTorch tensor shard.

        Returns:
            Number of occupied bytes.
        """
        return int(tensor.numel() * tensor.element_size())

    def __getitem__(self, sid: int) -> torch.Tensor:
        """Return shard ``sid`` from Tier-0 or Tier-1 without changing tier placement.

        Args:
            sid: Shard identifier.

        Returns:
            Stored tensor shard.

        Raises:
            KeyError: If ``sid`` is not stored in either tier.
        """
        if sid in self.tier0:
            return self.tier0[sid]
        if sid in self.tier1:
            return self.tier1[sid]
        raise KeyError(sid)

    def __setitem__(self, sid: int, tensor: torch.Tensor) -> None:
        """Insert or replace shard ``sid`` directly in Tier-0 at MRU position.

        Args:
            sid: Shard identifier.
            tensor: Materialized tensor shard.
        """
        self.tier1.pop(sid, None)
        self.tier0[sid] = tensor
        self.tier0.move_to_end(sid)

    def __delitem__(self, sid: int) -> None:
        """Delete shard ``sid`` from whichever tier currently holds it.

        Args:
            sid: Shard identifier.

        Raises:
            KeyError: If ``sid`` is absent from both tiers.
        """
        if sid in self.tier0:
            del self.tier0[sid]
            return
        if sid in self.tier1:
            del self.tier1[sid]
            return
        raise KeyError(sid)

    def __iter__(self) -> Iterator[int]:
        """Iterate over shard IDs across Tier-0 and Tier-1.

        Returns:
            Iterator over shard IDs.
        """
        yield from self.tier0.keys()
        yield from self.tier1.keys()

    def __len__(self) -> int:
        """Return total number of stored shards across both tiers.

        Returns:
            Combined shard count.
        """
        return len(self.tier0) + len(self.tier1)

    def __contains__(self, sid: object) -> bool:
        """Return whether ``sid`` exists in Tier-0 or Tier-1.

        Args:
            sid: Candidate shard identifier.

        Returns:
            ``True`` if present in either tier.
        """
        return sid in self.tier0 or sid in self.tier1

    def tier0_bytes(self) -> int:
        """Return total byte footprint of shards resident in Tier-0.

        Returns:
            Sum of Tier-0 shard bytes.
        """
        return sum(self.nbytes(t) for t in self.tier0.values())

    def tier1_bytes(self) -> int:
        """Return total byte footprint of shards offloaded to Tier-1.

        Returns:
            Sum of Tier-1 shard bytes.
        """
        return sum(self.nbytes(t) for t in self.tier1.values())

    def tier1_pinned_bytes(self) -> int:
        """Return total byte footprint of Tier-1 shards backed by pinned host memory.

        Returns:
            Sum of page-locked Tier-1 shard bytes.
        """
        total = 0
        for t in self.tier1.values():
            try:
                if t.is_pinned():
                    total += self.nbytes(t)
            except Exception:
                pass
        return total

    def tier_of(self, sid: int) -> str:
        """Return the current memory tier label for ``sid``.

        Args:
            sid: Shard identifier.

        Returns:
            ``"tier1"`` if ``sid`` resides in Tier-1, otherwise ``"tier0"``.
        """
        return "tier1" if sid in self.tier1 else "tier0"

    def fits_in_tier0(self, nbytes: int) -> bool:
        """Return whether a single shard of ``nbytes`` can fit inside Tier-0 alone.

        Args:
            nbytes: Shard byte footprint.

        Returns:
            ``True`` when Tier-1 is disabled, ``vram_budget`` is unset, or ``nbytes <= vram_budget``.
        """
        if not self.tier1_enabled or self.vram_budget is None:
            return True
        return int(nbytes) <= self.vram_budget

    def _check_ram_budget(self, add_bytes: int) -> None:
        """Verify adding ``add_bytes`` to Tier-1 will not exceed ``ram_budget``.

        Args:
            add_bytes: Incremental bytes to place in Tier-1.

        Raises:
            MemoryError: If adding ``add_bytes`` exceeds ``self.ram_budget``.
        """
        if add_bytes <= 0 or self.ram_budget is None:
            return
        cur = self.tier1_bytes()
        if cur + add_bytes > self.ram_budget:
            raise MemoryError(
                f"Tier-1 host RAM budget exceeded: tier1_used={cur} + need={add_bytes} > ram_budget={self.ram_budget}"
            )

    def _cuda_available_vram(self) -> int | None:
        """Query free CUDA driver memory plus cached PyTorch allocator headroom.

        Returns:
            Estimated available CUDA VRAM in bytes, or ``None`` for non-CUDA backends.
        """
        if self.backend != "cuda":
            return None
        try:
            free_b, _ = torch.cuda.mem_get_info(self.device)
            alloc_b = int(torch.cuda.memory_allocated(self.device))
            res_b = int(torch.cuda.memory_reserved(self.device))
            return int(free_b) + max(0, res_b - alloc_b)
        except Exception:
            return None

    def _to_tier1_tensor(self, tensor: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """Copy ``tensor`` into Tier-1 host RAM, preferring single-copy pinned DMA on CUDA.

        Args:
            tensor: Source tensor shard (usually on CUDA/MPS or CPU).

        Returns:
            Tuple of ``(host_tensor, is_pinned)``.
        """
        nbytes = self.nbytes(tensor)
        if self.backend == "cuda" and nbytes > 0:
            try:
                dst = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
                dst.copy_(tensor.detach(), non_blocking=True)
                return dst, True
            except RuntimeError as exc:
                if not self._warned_pin_failure:
                    self._warned_pin_failure = True
                    logger.warning("Falling back to pageable Tier-1 host memory (pin_memory failed): %s", exc)
                return tensor.detach().to("cpu"), False
        if self.backend == "cpu":
            return tensor.detach().clone(), False
        return tensor.detach().to("cpu"), False

    def evict_one_lru(
        self,
        *,
        protect: set[int] | None = None,
        sync_and_clear: bool = True,
    ) -> TierMoveStats:
        """Evict the least-recently-used non-empty, unprotected Tier-0 shard to Tier-1.

        Args:
            protect: Optional set of shard IDs pinned against eviction.
            sync_and_clear: Synchronize and flush allocator cache immediately when ``True``.

        Returns:
            :class:`TierMoveStats` describing the single eviction (all zeros if none possible).
        """
        if not self.tier1_enabled:
            return TierMoveStats()
        prot = protect or set()
        victim: int | None = None
        for cand_sid, cand_t in self.tier0.items():
            if cand_sid not in prot and self.nbytes(cand_t) > 0:
                victim = cand_sid
                break
        if victim is None:
            return TierMoveStats()

        t = self.tier0[victim]
        victim_bytes = self.nbytes(t)
        self._check_ram_budget(victim_bytes)
        cpu_t, _ = self._to_tier1_tensor(t)
        self.tier0.pop(victim, None)
        self.tier1[victim] = cpu_t
        if self._on_tier_change is not None:
            self._on_tier_change(victim, "tier1")
        self.evictions += 1
        self.tier0_to_tier1_bytes += victim_bytes
        del t
        if sync_and_clear:
            self._sync_fn()
            self._empty_cache_fn()
        return TierMoveStats(evictions=1, evicted_bytes=victim_bytes)

    def evict_for_budget(
        self,
        need_bytes: int,
        *,
        protect: set[int] | None = None,
    ) -> TierMoveStats:
        """Evict LRU Tier-0 shards until ``need_bytes`` fits within Tier-0 headroom.

        Args:
            need_bytes: Additional Tier-0 bytes required for an incoming shard or op output.
            protect: Optional set of shard IDs pinned against eviction.

        Returns:
            Aggregated :class:`TierMoveStats` across all evictions performed.
        """
        if not self.tier1_enabled or self.vram_budget is None:
            return TierMoveStats()
        prot = protect or set()
        used = self.tier0_bytes()
        total = TierMoveStats()

        while True:
            over_budget = used + need_bytes > self.vram_budget
            cuda_short = False
            if not over_budget and not self.explicit_vram_budget and need_bytes > 0 and self.backend == "cuda":
                avail = self._cuda_available_vram()
                if avail is not None and avail < need_bytes:
                    cuda_short = True
            if not over_budget and not cuda_short:
                break
            step = self.evict_one_lru(protect=prot, sync_and_clear=False)
            if step.evictions == 0:
                break
            used = max(0, used - step.evicted_bytes)
            total = total + step

        if total.evictions > 0:
            self._sync_fn()
            self._empty_cache_fn()
        return total

    def ensure_in_vram(
        self,
        sid: int,
        *,
        protect: set[int] | None = None,
        allow_tier1_fallback: bool = True,
    ) -> tuple[torch.Tensor, TierMoveStats]:
        """Ensure shard ``sid`` is ready for compute (promoting from Tier-1 if it fits).

        Args:
            sid: Shard identifier to access.
            protect: Optional set of shard IDs pinned against eviction during promotion.
            allow_tier1_fallback: When ``True``, oversized shards that exceed ``vram_budget``
                remain in Tier-1 host RAM for CPU execution instead of failing.

        Returns:
            Tuple of ``(tensor, movement_stats)``.

        Raises:
            KeyError: If ``sid`` is not present in either tier.
        """
        if sid in self.tier0:
            self.tier0.move_to_end(sid)
            return self.tier0[sid], TierMoveStats()
        if sid not in self.tier1:
            raise KeyError(sid)

        cpu_t = self.tier1[sid]
        nbytes = self.nbytes(cpu_t)
        if allow_tier1_fallback and not self.fits_in_tier0(nbytes):
            return cpu_t, TierMoveStats()

        prot = (protect or set()) | {sid}
        stats = self.evict_for_budget(nbytes, protect=prot)
        dev = self._target_device_fn(cpu_t.dtype)

        while True:
            try:
                if dev.type == "cpu" and self.backend == "cpu":
                    dev_t = cpu_t.detach().clone()
                else:
                    is_pinned = False
                    try:
                        is_pinned = bool(cpu_t.is_pinned())
                    except Exception:
                        is_pinned = False
                    dev_t = cpu_t.to(device=dev, non_blocking=(dev.type == "cuda" and is_pinned))
                break
            except Exception as exc:
                if not _is_oom_error(exc):
                    raise
                self._sync_fn()
                self._empty_cache_fn()
                extra = self.evict_one_lru(protect=prot, sync_and_clear=True)
                stats = stats + extra
                if extra.evictions == 0:
                    if allow_tier1_fallback:
                        return cpu_t, stats
                    raise
                self.oom_retries += 1

        self.tier1.pop(sid, None)
        self.tier0[sid] = dev_t
        self.tier0.move_to_end(sid)
        if self._on_tier_change is not None:
            self._on_tier_change(sid, "tier0")
        self.promotions += 1
        self.tier1_to_tier0_bytes += nbytes
        return dev_t, stats + TierMoveStats(promotions=1, promoted_bytes=nbytes)

    def ensure_many_in_vram(
        self,
        sids: Sequence[int],
        *,
        protect: set[int] | None = None,
        allow_tier1_fallback: bool = True,
    ) -> tuple[list[torch.Tensor], TierMoveStats]:
        """Promote multiple shards together while protecting all of them from mutual eviction.

        Args:
            sids: Ordered sequence of shard IDs required by a multi-input operation.
            protect: Optional extra shard IDs pinned against eviction.
            allow_tier1_fallback: Allow oversized shards to execute directly from Tier-1 CPU.

        Returns:
            Tuple of ``(tensors_matching_sids, aggregated_movement_stats)``.
        """
        unique_sids = list(dict.fromkeys(int(s) for s in sids))
        all_protect = (protect or set()) | set(unique_sids)
        stats = TierMoveStats()
        for s in unique_sids:
            _, one_stats = self.ensure_in_vram(
                s,
                protect=all_protect,
                allow_tier1_fallback=allow_tier1_fallback,
            )
            stats = stats + one_stats
        return [self[int(s)] for s in sids], stats

    def put_tier0(
        self,
        sid: int,
        tensor: torch.Tensor,
        *,
        protect: set[int] | None = None,
    ) -> TierMoveStats:
        """Store or replace ``sid`` in Tier-0 VRAM while enforcing ``vram_budget``.

        Args:
            sid: Destination shard identifier.
            tensor: Materialized tensor shard.
            protect: Optional set of shard IDs protected from eviction.

        Returns:
            :class:`TierMoveStats` describing any LRU evictions triggered.
        """
        new_bytes = self.nbytes(tensor)
        old_bytes = self.nbytes(self.tier0[sid]) if sid in self.tier0 else 0
        delta_bytes = max(0, new_bytes - old_bytes)
        prot = (protect or set()) | {sid}
        stats = self.evict_for_budget(delta_bytes, protect=prot)
        self.tier1.pop(sid, None)
        self.tier0[sid] = tensor
        self.tier0.move_to_end(sid)
        if self._on_tier_change is not None:
            self._on_tier_change(sid, "tier0")
        return stats

    def put_tier1(
        self,
        sid: int,
        tensor: torch.Tensor,
        *,
        count_direct: bool = False,
    ) -> None:
        """Store or replace ``sid`` directly in Tier-1 host RAM (pinned on CUDA).

        Args:
            sid: Destination shard identifier.
            tensor: Materialized tensor shard.
            count_direct: Increment ``direct_tier1_allocs`` counter when ``True``.
        """
        new_bytes = self.nbytes(tensor)
        old_tier1_bytes = self.nbytes(self.tier1[sid]) if sid in self.tier1 else 0
        self._check_ram_budget(max(0, new_bytes - old_tier1_bytes))
        if tensor.device.type == "cpu":
            if self.backend == "cuda" and new_bytes > 0:
                already_pinned = False
                try:
                    already_pinned = bool(tensor.is_pinned())
                except Exception:
                    already_pinned = False
                if already_pinned:
                    cpu_t = tensor.detach()
                else:
                    try:
                        cpu_t = tensor.detach().contiguous().pin_memory()
                    except RuntimeError as exc:
                        if not self._warned_pin_failure:
                            self._warned_pin_failure = True
                            logger.warning("Falling back to pageable Tier-1 host memory (pin_memory failed): %s", exc)
                        cpu_t = tensor.detach()
            else:
                cpu_t = tensor.detach()
        else:
            cpu_t, _ = self._to_tier1_tensor(tensor)
            if self.backend == "cuda":
                self._sync_fn()
        self.tier0.pop(sid, None)
        self.tier1[sid] = cpu_t
        if self._on_tier_change is not None:
            self._on_tier_change(sid, "tier1")
        if count_direct:
            self.direct_tier1_allocs += 1

    def alloc_tier1(
        self,
        sid: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Allocate an uninitialized shard directly in Tier-1 host RAM.

        Args:
            sid: Destination shard identifier.
            shape: Tensor dimensions.
            dtype: Scalar tensor dtype.

        Returns:
            Newly allocated CPU (pinned on CUDA) tensor stored in ``tier1``.
        """
        n_elems = 1
        for dim in shape:
            n_elems *= dim
        need_bytes = n_elems * torch.empty((), dtype=dtype).element_size()
        old_tier1_bytes = self.nbytes(self.tier1[sid]) if sid in self.tier1 else 0
        self._check_ram_budget(max(0, need_bytes - old_tier1_bytes))

        if self.backend == "cuda" and need_bytes > 0:
            try:
                t = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
            except RuntimeError as exc:
                if not self._warned_pin_failure:
                    self._warned_pin_failure = True
                    logger.warning("Falling back to pageable Tier-1 host memory (pin_memory failed): %s", exc)
                t = torch.empty(shape, dtype=dtype, device="cpu")
        else:
            t = torch.empty(shape, dtype=dtype, device="cpu")

        self.tier0.pop(sid, None)
        self.tier1[sid] = t
        if self._on_tier_change is not None:
            self._on_tier_change(sid, "tier1")
        self.direct_tier1_allocs += 1
        return t

    def remove(self, sid: int) -> torch.Tensor | None:
        """Remove and return shard ``sid`` from whichever tier holds it, or ``None``.

        Args:
            sid: Shard identifier.

        Returns:
            Removed tensor shard or ``None`` if absent.
        """
        t = self.tier0.pop(sid, None)
        if t is not None:
            return t
        return self.tier1.pop(sid, None)


def _select_device(requested: str) -> torch.device:
    """Resolve a requested device string into a concrete :class:`torch.device`.

    Args:
        requested: Device specification string (``"auto"``, ``"cpu"``, ``"mps"``,
            or ``"cuda:N"``).

    Returns:
        Selected PyTorch execution device.
    """
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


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


_BYTE_UNIT_MULTIPLIERS: dict[str, int] = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kib": 1024,
    "kb": 1000,
    "m": 1024**2,
    "mib": 1024**2,
    "mb": 1000**2,
    "g": 1024**3,
    "gib": 1024**3,
    "gb": 1000**3,
    "t": 1024**4,
    "tib": 1024**4,
    "tb": 1000**4,
}


def parse_byte_size(spec: str | int) -> int:
    """Parse a byte budget string (such as ``"128MiB"``) or integer into bytes.

    Args:
        spec: Human-readable size string or non-negative integer byte count.

    Returns:
        Parsed size in bytes.

    Raises:
        ValueError: If ``spec`` is empty, negative, a boolean, or has an
            unknown unit suffix.
    """
    if isinstance(spec, bool):
        raise ValueError(f"Invalid byte size: {spec!r}")
    if isinstance(spec, int):
        if spec < 0:
            raise ValueError(f"Byte size must be non-negative, got {spec}")
        return spec
    text = str(spec).strip()
    if not text:
        raise ValueError("Byte size cannot be empty")
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)", text)
    if not m:
        raise ValueError(f"Invalid byte size: {spec!r}")
    num = float(m.group(1))
    unit = m.group(2).lower()
    if unit not in _BYTE_UNIT_MULTIPLIERS:
        raise ValueError(f"Unknown byte size unit {m.group(2)!r} in {spec!r}")
    return int(num * _BYTE_UNIT_MULTIPLIERS[unit])


_CONN_COUNTER = itertools.count(1)


@dataclass
class SessionLease:
    """Tracks an active controller lease and its associated TCP connections."""

    session_id: str
    lease_ttl_s: float
    ephemeral: bool = False
    owner_pid: int | None = None
    hostname: str | None = None
    registered_at: float = 0.0
    last_heartbeat_at: float = 0.0
    last_heartbeat_mono: float = 0.0
    expires_at_mono: float = 0.0
    conn_ids: set[int] = field(default_factory=set)


class DensorWorker:
    """In-memory two-tier GPU/RAM shard store and ATen kernel executor."""

    def __init__(
        self,
        name: str,
        device: torch.device,
        *,
        vram_budget: int | None = None,
        ram_budget: int | None = None,
        default_lease_ttl_s: float = 15.0,
        reap_interval_s: float = 0.5,
    ) -> None:
        """Initialize a worker tiered shard store and launch its lease-reaper thread.

        Args:
            name: Human-readable worker identifier.
            device: Target PyTorch execution device (CUDA, MPS, or CPU).
            vram_budget: Optional Tier-0 VRAM cap in bytes (``None`` uses backend
                default; ``0`` disables Tier-1 offloading).
            ram_budget: Optional Tier-1 host RAM cap in bytes (``None`` uses backend
                default; ``0`` disables Tier-1 offloading).
            default_lease_ttl_s: Default controller session lease TTL in seconds.
            reap_interval_s: Background reaper polling interval in seconds.
        """
        self.name: str = name
        self.device: torch.device = device
        self.backend: str = device.type
        self.default_lease_ttl_s: float = max(0.05, float(default_lease_ttl_s))
        self.reap_interval_s: float = max(0.02, float(reap_interval_s))

        if self.backend == "cuda":
            _, total_vram = torch.cuda.mem_get_info(self.device)
            device_name = torch.cuda.get_device_name(self.device)
        elif self.backend == "mps":
            total_vram = int(torch.mps.recommended_max_memory())
            device_name = _get_mac_chip_name()
        else:
            total_vram = 8 * 1024 * 1024 * 1024
            device_name = "CPU"
        self.device_name: str = device_name
        _, host_ram_total = _query_host_ram()

        self.shard_meta: dict[int, dict[str, Any]] = {}
        self.tier1_shards: set[int] = set()
        self.store: ShardStore = ShardStore(
            device=self.device,
            total_vram=int(total_vram),
            host_ram_total=int(host_ram_total),
            vram_budget=vram_budget,
            ram_budget=ram_budget,
            sync_fn=self._sync_device,
            empty_cache_fn=self._empty_cache,
            target_device_fn=self._target_device,
            on_tier_change=self._on_shard_tier_change_locked,
        )
        self.shards: ShardStore = self.store
        self.sessions: dict[str, SessionLease] = {}
        self.reaped_sessions: int = 0
        self.reaped_shards: int = 0
        self.reaped_bytes: int = 0
        self.lock: threading.Lock = threading.Lock()
        self._conn_tls: threading.local = threading.local()
        self._stop_event: threading.Event = threading.Event()
        self._reaper_wakeup: threading.Event = threading.Event()
        self._reaper_thread: threading.Thread = threading.Thread(
            target=self._reaper_loop,
            name=f"densor-reaper-{name}",
            daemon=True,
        )
        self._reaper_thread.start()

    @property
    def vram_budget(self) -> int | None:
        """Return the active Tier-0 VRAM high-water budget in bytes, or ``None``.

        Returns:
            Tier-0 VRAM budget in bytes or ``None`` if unbounded.
        """
        return self.store.vram_budget

    @property
    def ram_budget(self) -> int | None:
        """Return the active Tier-1 host RAM capacity budget in bytes, or ``None``.

        Returns:
            Tier-1 host RAM budget in bytes or ``None``.
        """
        return self.store.ram_budget

    @property
    def tier0_order(self) -> OrderedDict[int, torch.Tensor]:
        """Expose the underlying Tier-0 LRU ``OrderedDict`` for inspection.

        Returns:
            Tier-0 ``OrderedDict`` mapping shard IDs to resident tensors.
        """
        return self.store.tier0

    @property
    def evictions(self) -> int:
        """Return cumulative Tier-0 -> Tier-1 shard eviction count.

        Returns:
            Cumulative eviction count.
        """
        return self.store.evictions

    @evictions.setter
    def evictions(self, value: int) -> None:
        """Update cumulative Tier-0 -> Tier-1 shard eviction count.

        Args:
            value: New eviction count.
        """
        self.store.evictions = int(value)

    @property
    def promotions(self) -> int:
        """Return cumulative Tier-1 -> Tier-0 shard promotion count.

        Returns:
            Cumulative promotion count.
        """
        return self.store.promotions

    @promotions.setter
    def promotions(self, value: int) -> None:
        """Update cumulative Tier-1 -> Tier-0 shard promotion count.

        Args:
            value: New promotion count.
        """
        self.store.promotions = int(value)

    @property
    def tier0_to_tier1_bytes(self) -> int:
        """Return cumulative bytes evicted from Tier-0 VRAM to Tier-1 RAM.

        Returns:
            Cumulative D2H eviction byte volume.
        """
        return self.store.tier0_to_tier1_bytes

    @tier0_to_tier1_bytes.setter
    def tier0_to_tier1_bytes(self, value: int) -> None:
        """Update cumulative Tier-0 -> Tier-1 eviction byte volume.

        Args:
            value: New byte total.
        """
        self.store.tier0_to_tier1_bytes = int(value)

    @property
    def tier1_to_tier0_bytes(self) -> int:
        """Return cumulative bytes promoted from Tier-1 RAM to Tier-0 VRAM.

        Returns:
            Cumulative H2D promotion byte volume.
        """
        return self.store.tier1_to_tier0_bytes

    @tier1_to_tier0_bytes.setter
    def tier1_to_tier0_bytes(self, value: int) -> None:
        """Update cumulative Tier-1 -> Tier-0 promotion byte volume.

        Args:
            value: New byte total.
        """
        self.store.tier1_to_tier0_bytes = int(value)

    def _on_shard_tier_change_locked(self, sid: int, tier: str) -> None:
        """Synchronize ``shard_meta`` and legacy override sets when ``ShardStore`` moves ``sid``.

        Args:
            sid: Shard identifier whose tier changed.
            tier: New tier label (``"tier0"`` or ``"tier1"``).
        """
        if tier == "tier0":
            self.tier1_shards.discard(sid)
        if sid in self.shard_meta:
            self.shard_meta[sid]["tier"] = tier

    def close(self) -> None:
        """Stop the background session-lease reaper thread."""
        self._stop_event.set()
        self._reaper_wakeup.set()
        if self._reaper_thread.is_alive() and threading.current_thread() is not self._reaper_thread:
            self._reaper_thread.join(timeout=1.0)

    def _current_conn_id(self) -> int | None:
        """Return the active connection ID bound to the current server thread.

        Returns:
            Numeric connection ID or ``None`` for direct in-process calls.
        """
        return getattr(self._conn_tls, "conn_id", None)

    def _register_or_refresh_session_locked(
        self,
        session_id: str,
        *,
        lease_ttl_s: float | None = None,
        ephemeral: bool | None = None,
        owner_pid: int | None = None,
        hostname: str | None = None,
        create_if_missing: bool = True,
    ) -> SessionLease | None:
        """Register a new controller session lease or refresh its expiration deadline.

        Args:
            session_id: Unique controller session identifier.
            lease_ttl_s: Optional lease TTL override in seconds.
            ephemeral: Optional flag enabling immediate reaping on TCP disconnect.
            owner_pid: Optional controller process ID.
            hostname: Optional controller host name.
            create_if_missing: When ``False``, return ``None`` if ``session_id``
                is not already registered.

        Returns:
            Active :class:`SessionLease` or ``None`` if missing and not created.
        """
        now_wall = time.time()
        now_mono = time.monotonic()
        conn_id = self._current_conn_id()
        lease = self.sessions.get(session_id)
        if lease is None:
            if not create_if_missing:
                return None
            ttl = self.default_lease_ttl_s if lease_ttl_s is None else max(0.05, float(lease_ttl_s))
            lease = SessionLease(
                session_id=session_id,
                lease_ttl_s=ttl,
                ephemeral=bool(ephemeral) if ephemeral is not None else False,
                owner_pid=int(owner_pid) if owner_pid is not None else None,
                hostname=str(hostname) if hostname is not None else None,
                registered_at=now_wall,
                last_heartbeat_at=now_wall,
                last_heartbeat_mono=now_mono,
                expires_at_mono=now_mono + ttl,
            )
            if conn_id is not None:
                lease.conn_ids.add(conn_id)
            self.sessions[session_id] = lease
            self._reaper_wakeup.set()
            return lease

        if lease_ttl_s is not None:
            lease.lease_ttl_s = max(0.05, float(lease_ttl_s))
        if ephemeral is not None:
            lease.ephemeral = bool(ephemeral)
        if owner_pid is not None:
            lease.owner_pid = int(owner_pid)
        if hostname is not None:
            lease.hostname = str(hostname)
        lease.last_heartbeat_at = now_wall
        lease.last_heartbeat_mono = now_mono
        lease.expires_at_mono = now_mono + lease.lease_ttl_s
        if conn_id is not None:
            lease.conn_ids.add(conn_id)
        self._reaper_wakeup.set()
        return lease

    @staticmethod
    def _nbytes(tensor: torch.Tensor) -> int:
        """Compute total byte footprint of a tensor shard.

        Args:
            tensor: PyTorch tensor shard.

        Returns:
            Number of occupied bytes.
        """
        return int(tensor.numel() * tensor.element_size())

    def _tier0_shard_bytes_locked(self) -> int:
        """Return sum of bytes across shards currently resident in Tier-0 VRAM.

        Returns:
            Total Tier-0 resident shard bytes.
        """
        return sum(
            self._nbytes(t)
            for sid, t in self.store.tier0.items()
            if self._shard_tier(sid) != "tier1"
        )

    def _evict_to_tier1_locked(self, sid: int) -> None:
        """Spill a specific Tier-0 shard ``sid`` to Tier-1 host CPU memory.

        Args:
            sid: Shard identifier to evict.
        """
        t = self.store.tier0[sid]
        nbytes = self._nbytes(t)
        self.store._check_ram_budget(nbytes)
        cpu_t, _ = self.store._to_tier1_tensor(t)
        self.store.tier0.pop(sid, None)
        self.store.tier1[sid] = cpu_t
        self._on_shard_tier_change_locked(sid, "tier1")
        self.store.evictions += 1
        self.store.tier0_to_tier1_bytes += nbytes
        del t
        self._sync_device()

    def _evict_for_budget_locked(self, need_bytes: int, protect: set[int]) -> TierMoveStats:
        """Evict LRU Tier-0 shards until ``need_bytes`` fits within ``vram_budget``.

        Args:
            need_bytes: Additional Tier-0 bytes required.
            protect: Set of shard IDs pinned for the current operation.

        Returns:
            :class:`TierMoveStats` describing evicted shards and byte volume.
        """
        return self.store.evict_for_budget(need_bytes, protect=protect)

    def _ensure_in_tier0_locked(
        self,
        sid: int,
        protect: set[int],
        *,
        allow_tier1_fallback: bool = True,
    ) -> tuple[torch.Tensor, TierMoveStats]:
        """Promote a shard from Tier-1 to Tier-0 if needed and refresh LRU order.

        Args:
            sid: Shard identifier to access.
            protect: Set of shard IDs pinned against eviction during promotion.
            allow_tier1_fallback: Keep oversized shards in Tier-1 for CPU execution.

        Returns:
            Tuple of ``(tensor, movement_stats)``.
        """
        return self.store.ensure_in_vram(
            sid,
            protect=protect,
            allow_tier1_fallback=allow_tier1_fallback,
        )

    def _run_with_oom_retry_locked(
        self,
        fn: Callable[[], _T],
        *,
        protect: set[int],
    ) -> tuple[_T, TierMoveStats]:
        """Execute ``fn`` and retry after evicting additional LRU shards on OOM.

        Args:
            fn: Zero-argument callable executing a GPU allocation or ATen op.
            protect: Shard IDs pinned against eviction during OOM recovery.

        Returns:
            Tuple of ``(fn_result, extra_eviction_stats)``.
        """
        stats = TierMoveStats()
        while True:
            try:
                return fn(), stats
            except Exception as exc:
                if not self.store.tier1_enabled or not _is_oom_error(exc):
                    raise
                self._sync_device()
                self._empty_cache()
                extra = self.store.evict_one_lru(protect=protect, sync_and_clear=True)
                stats = stats + extra
                if extra.evictions == 0:
                    raise
                self.store.oom_retries += 1

    def _store_shard_locked(
        self,
        sid: int,
        tensor: torch.Tensor,
        req: dict[str, Any] | None = None,
        *,
        src_sid: int | None = None,
        protect: set[int] | None = None,
        force_tier1: bool = False,
        count_direct_tier1: bool = False,
    ) -> TierMoveStats:
        """Insert or replace a shard in Tier-0 (or Tier-1 if oversized/forced).

        Args:
            sid: Destination shard identifier.
            tensor: Materialized tensor shard.
            req: Optional originating RPC metadata dictionary.
            src_sid: Optional source shard ID whose metadata should be inherited.
            protect: Optional set of shard IDs protected from eviction.
            force_tier1: Place ``tensor`` in Tier-1 even if it fits in Tier-0.
            count_direct_tier1: Increment ``direct_tier1_allocs`` when placed in Tier-1.

        Returns:
            :class:`TierMoveStats` describing any LRU evictions triggered.
        """
        nbytes = self._nbytes(tensor)
        explicit_tier = req.get("tier") if req else None
        oversized = self.store.tier1_enabled and not self.store.fits_in_tier0(nbytes)
        if force_tier1 or oversized or explicit_tier == "tier1":
            self.store.put_tier1(sid, tensor, count_direct=count_direct_tier1)
            self._record_shard_meta(sid, self.store[sid], req, src_sid=src_sid, tier="tier1")
            return TierMoveStats()

        stats = self.store.put_tier0(sid, tensor, protect=protect)
        self._record_shard_meta(
            sid,
            tensor,
            req,
            src_sid=src_sid,
            tier=str(explicit_tier) if explicit_tier is not None else "tier0",
        )
        return stats

    def _shard_tier(self, sid: int) -> str:
        """Determine the current memory tier label for ``sid``.

        Args:
            sid: Shard identifier.

        Returns:
            ``"tier1"`` or ``"tier0"``.
        """
        if sid in self.store.tier1 or sid in self.tier1_shards:
            return "tier1"
        meta_tier = self.shard_meta.get(sid, {}).get("tier")
        if meta_tier:
            return str(meta_tier)
        return "tier0"

    def _infer_tier(self, tensor: torch.Tensor, req: dict[str, Any] | None = None) -> str:
        """Infer initial memory tier from request metadata or tensor placement.

        Args:
            tensor: Tensor stored on the worker.
            req: Optional RPC request metadata dictionary.

        Returns:
            Inferred tier string (``"tier0"`` or ``"tier1"``).
        """
        if req and req.get("tier") is not None:
            return str(req["tier"])
        if tensor.device.type in ("cuda", "mps"):
            return "tier0"
        if self.backend in ("cuda", "mps") and tensor.device.type == "cpu":
            return "tier1"
        return "tier0"

    def _record_shard_meta(
        self,
        sid: int,
        tensor: torch.Tensor,
        req: dict[str, Any] | None = None,
        *,
        src_sid: int | None = None,
        tier: str | None = None,
    ) -> None:
        """Store ownership, slice range, and tier metadata for shard ``sid``.

        Args:
            sid: Shard identifier.
            tensor: Stored shard tensor.
            req: Optional RPC request carrying ``storage_id``, ``session_id``, and range info.
            src_sid: Optional source shard ID to inherit metadata from.
            tier: Explicit tier override string.
        """
        req = req or {}
        src_meta = self.shard_meta.get(src_sid) if src_sid is not None else None
        prev_meta = self.shard_meta.get(sid)
        base_meta = src_meta or prev_meta or {}
        session_id = req.get("session_id", base_meta.get("session_id"))
        owner_pid = req.get("owner_pid", base_meta.get("owner_pid"))
        self.shard_meta[sid] = {
            "storage_id": req.get("storage_id", base_meta.get("storage_id")),
            "session_id": session_id,
            "owner_pid": owner_pid,
            "start": req.get("start", base_meta.get("start")),
            "end": req.get("end", base_meta.get("end")),
            "tier": tier if tier is not None else self._infer_tier(tensor, req),
            "created_at": base_meta.get("created_at") or time.time(),
        }
        if session_id:
            self._register_or_refresh_session_locked(
                str(session_id),
                owner_pid=int(owner_pid) if owner_pid is not None else None,
                create_if_missing=False,
            )

    def _list_shards_locked(self) -> list[dict[str, Any]]:
        """Build a sorted telemetry list of all shards currently held by this worker.

        Returns:
            List of per-shard metadata dictionaries.
        """
        rows: list[dict[str, Any]] = []
        for sid, tensor in sorted(self.shards.items()):
            meta = self.shard_meta.get(sid, {})
            nbytes = int(tensor.numel() * tensor.element_size())
            tier = meta.get("tier")
            if not tier:
                tier = self._shard_tier(sid)
                if tier == "tier0":
                    tier = self._infer_tier(tensor)
            rows.append(
                {
                    "shard_id": sid,
                    "storage_id": meta.get("storage_id"),
                    "shape": [int(d) for d in tensor.shape],
                    "dtype": dtype_to_name(tensor.dtype),
                    "nbytes": nbytes,
                    "device": str(tensor.device),
                    "tier": tier,
                    "session_id": meta.get("session_id"),
                    "owner_pid": meta.get("owner_pid"),
                    "start": meta.get("start"),
                    "end": meta.get("end"),
                    "created_at": meta.get("created_at"),
                }
            )
        return rows

    def _sessions_summary_locked(self) -> list[dict[str, Any]]:
        """Summarize active and untracked session leases and their shard usage.

        Returns:
            List of per-session summary dictionaries.
        """
        now_mono = time.monotonic()
        by_session: dict[str, dict[str, Any]] = {}
        for sess_id, lease in self.sessions.items():
            by_session[sess_id] = {
                "session_id": sess_id,
                "owner_pid": lease.owner_pid,
                "hostname": lease.hostname,
                "num_shards": 0,
                "bytes": 0,
                "lease_ttl_s": round(lease.lease_ttl_s, 3),
                "ephemeral": lease.ephemeral,
                "registered_at": lease.registered_at,
                "last_heartbeat_at": lease.last_heartbeat_at,
                "expires_in_s": round(max(0.0, lease.expires_at_mono - now_mono), 3),
                "status": "active",
            }
        for sid, tensor in self.shards.items():
            meta = self.shard_meta.get(sid, {})
            session_id = str(meta.get("session_id") or "untracked")
            entry: dict[str, Any] | None = by_session.get(session_id)
            if entry is None:
                new_entry: dict[str, Any] = {
                    "session_id": session_id,
                    "owner_pid": meta.get("owner_pid"),
                    "hostname": None,
                    "num_shards": 0,
                    "bytes": 0,
                    "lease_ttl_s": None,
                    "ephemeral": False,
                    "registered_at": None,
                    "last_heartbeat_at": None,
                    "expires_in_s": None,
                    "status": "untracked" if session_id == "untracked" else "active",
                }
                by_session[session_id] = new_entry
                entry = new_entry
            if entry["owner_pid"] is None and meta.get("owner_pid") is not None:
                entry["owner_pid"] = meta.get("owner_pid")
            entry["num_shards"] += 1
            entry["bytes"] += int(tensor.numel() * tensor.element_size())
        return list(by_session.values())

    def _release_gpu_memory_locked(self) -> None:
        """Run Python GC, synchronize, and flush backend driver allocator caches."""
        gc.collect()
        self._sync_device()
        self._empty_cache()
        self._sync_device()

    def _remove_shard_locked(self, sid: int) -> torch.Tensor | None:
        """Remove ``sid`` from ``ShardStore``, metadata, and legacy Tier-1 tracking.

        Args:
            sid: Shard identifier to remove.

        Returns:
            Removed tensor shard or ``None`` if absent.
        """
        t = self.store.remove(sid)
        self.shard_meta.pop(sid, None)
        self.tier1_shards.discard(sid)
        return t

    def _free_session_shards_locked(
        self,
        session_ids: list[str],
        *,
        remove_sessions: bool = True,
    ) -> tuple[int, int]:
        """Free all shards owned by ``session_ids`` while holding ``self.lock``.

        Args:
            session_ids: List of session IDs whose shards should be freed.
            remove_sessions: Whether to also delete the session entries from ``self.sessions``.

        Returns:
            Tuple of ``(freed_shard_count, freed_bytes)``.
        """
        if not session_ids:
            return 0, 0
        target_set = set(session_ids)
        target_sids = [
            sid
            for sid in list(self.shards.keys())
            if self.shard_meta.get(sid, {}).get("session_id") is not None
            and str(self.shard_meta[sid]["session_id"]) in target_set
        ]
        freed_shards = 0
        freed_bytes = 0
        for sid in target_sids:
            t = self._remove_shard_locked(sid)
            if t is not None:
                freed_shards += 1
                freed_bytes += int(t.numel() * t.element_size())
                t = None
        if remove_sessions:
            for sess_id in session_ids:
                self.sessions.pop(sess_id, None)
        if freed_shards > 0:
            self._release_gpu_memory_locked()
        return freed_shards, freed_bytes

    def reap_expired_sessions(self, *, now_mono: float | None = None) -> dict[str, Any]:
        """Free all shards owned by sessions whose lease TTL has elapsed.

        Args:
            now_mono: Optional monotonic timestamp override used in tests.

        Returns:
            Dictionary containing ``reaped_sessions``, ``freed_shards``,
            ``freed_bytes``, and ``session_ids``.
        """
        check_mono = time.monotonic() if now_mono is None else float(now_mono)
        with self.lock:
            expired = [
                sess_id
                for sess_id, lease in list(self.sessions.items())
                if check_mono >= lease.expires_at_mono
            ]
            if not expired:
                return {"reaped_sessions": 0, "freed_shards": 0, "freed_bytes": 0, "session_ids": []}
            freed_shards, freed_bytes = self._free_session_shards_locked(expired, remove_sessions=True)
            self.reaped_sessions += len(expired)
            self.reaped_shards += freed_shards
            self.reaped_bytes += freed_bytes
        if freed_shards > 0:
            logger.info(
                "Worker %s reaped %d expired session(s): freed %d shard(s) (%d bytes)",
                self.name,
                len(expired),
                freed_shards,
                freed_bytes,
            )
        return {
            "reaped_sessions": len(expired),
            "freed_shards": freed_shards,
            "freed_bytes": freed_bytes,
            "session_ids": expired,
        }

    def on_connection_closed(self, conn_id: int) -> dict[str, Any]:
        """Drop a closed socket and immediately reap ephemeral sessions with no open connections.

        Args:
            conn_id: Numeric connection identifier assigned by ``_serve_client``.

        Returns:
            Dictionary containing ``reaped_sessions``, ``freed_shards``,
            ``freed_bytes``, and ``session_ids``.
        """
        with self.lock:
            to_reap: list[str] = []
            for sess_id, lease in list(self.sessions.items()):
                if conn_id in lease.conn_ids:
                    lease.conn_ids.discard(conn_id)
                    if lease.ephemeral and not lease.conn_ids:
                        to_reap.append(sess_id)
            if not to_reap:
                return {"reaped_sessions": 0, "freed_shards": 0, "freed_bytes": 0, "session_ids": []}
            freed_shards, freed_bytes = self._free_session_shards_locked(to_reap, remove_sessions=True)
            self.reaped_sessions += len(to_reap)
            self.reaped_shards += freed_shards
            self.reaped_bytes += freed_bytes
        if freed_shards > 0:
            logger.info(
                "Worker %s reaped %d ephemeral session(s) on disconnect: freed %d shard(s) (%d bytes)",
                self.name,
                len(to_reap),
                freed_shards,
                freed_bytes,
            )
        return {
            "reaped_sessions": len(to_reap),
            "freed_shards": freed_shards,
            "freed_bytes": freed_bytes,
            "session_ids": to_reap,
        }

    def _reaper_loop(self) -> None:
        """Periodically wake up and reap expired controller session leases."""
        while not self._stop_event.is_set():
            wait_s = self.reap_interval_s
            with self.lock:
                if self.sessions:
                    now_mono = time.monotonic()
                    min_rem = min(lease.expires_at_mono - now_mono for lease in self.sessions.values())
                    wait_s = min(self.reap_interval_s, max(0.01, min_rem))
            self._reaper_wakeup.wait(timeout=wait_s)
            self._reaper_wakeup.clear()
            if self._stop_event.is_set():
                break
            try:
                self.reap_expired_sessions()
            except Exception:
                pass

    def _target_device(self, dtype: torch.dtype) -> torch.device:
        """Select the storage device for ``dtype`` (falling back to CPU for MPS float64).

        Args:
            dtype: Tensor scalar dtype to store.

        Returns:
            Target :class:`torch.device`.
        """
        # Apple MPS does not support float64; fall back transparently to CPU for f64 shards.
        if self.backend == "mps" and dtype == torch.float64:
            return torch.device("cpu")
        return self.device

    def _sync_device(self) -> None:
        """Synchronize the worker's execution backend."""
        if self.backend == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.backend == "mps":
            torch.mps.synchronize()

    def _empty_cache(self) -> None:
        """Release cached allocator memory back to the GPU driver."""
        if self.backend == "cuda":
            torch.cuda.empty_cache()
        elif self.backend == "mps":
            torch.mps.empty_cache()

    def _info(self) -> dict[str, Any]:
        """Collect comprehensive memory, tiering, session, and OS telemetry.

        Returns:
            Dictionary returned in response to ``INFO`` RPCs.
        """
        with self.lock:
            num_shards = len(self.store)
            tier1_used = 0
            tier0_shard_bytes = 0
            tier0_shards = 0
            tier1_shards = 0
            for sid, t in self.store.tier0.items():
                nb = self._nbytes(t)
                if self._shard_tier(sid) == "tier1":
                    tier1_used += nb
                    tier1_shards += 1
                else:
                    tier0_shard_bytes += nb
                    tier0_shards += 1
            for t in self.store.tier1.values():
                tier1_used += self._nbytes(t)
                tier1_shards += 1
            shard_bytes = tier0_shard_bytes + tier1_used
            tier1_pinned_bytes = self.store.tier1_pinned_bytes()
            sessions = self._sessions_summary_locked()
            session_bytes = {s["session_id"]: int(s["bytes"]) for s in sessions}
            reaped_sessions = int(self.reaped_sessions)
            reaped_shards = int(self.reaped_shards)
            reaped_bytes = int(self.reaped_bytes)
            evictions = int(self.store.evictions)
            promotions = int(self.store.promotions)
            t0_to_t1 = int(self.store.tier0_to_tier1_bytes)
            t1_to_t0 = int(self.store.tier1_to_tier0_bytes)
            oom_retries = int(self.store.oom_retries)
            direct_tier1_allocs = int(self.store.direct_tier1_allocs)
            tier1_enabled = bool(self.store.tier1_enabled)
            explicit_vram_budget = bool(self.store.explicit_vram_budget)
            vram_budget = self.store.vram_budget
            ram_budget = self.store.ram_budget
            if self.backend == "cuda":
                free_b, total_b = torch.cuda.mem_get_info(self.device)
                torch_alloc = int(torch.cuda.memory_allocated(self.device))
                torch_res = int(torch.cuda.memory_reserved(self.device))
                used_vram = int(total_b - free_b)
                driver_vram = torch_res
            elif self.backend == "mps":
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
        if self.backend == "cuda":
            smi = _query_nvidia_smi()
            if smi:
                used_vram = smi["smi_used_bytes"]
                total_b = smi["smi_total_bytes"]
                util_gpu = smi["util_gpu"]
        elif self.backend == "mps":
            io = _query_ioreg_gpu()
            ioreg_in_use = io.get("ioreg_in_use", 0)
            ioreg_alloc = io.get("ioreg_alloc", 0)
            util_gpu = io.get("util_gpu", 0)

        host_ram_used, host_ram_total = _query_host_ram()

        if explicit_vram_budget and vram_budget is not None:
            tier0_total = int(vram_budget)
            tier0_used = tier0_shard_bytes
            tier1_total = int(ram_budget) if ram_budget is not None else host_ram_total
        elif tier1_enabled:
            tier0_total = total_b
            tier0_used = tier0_shard_bytes
            tier1_total = int(ram_budget) if ram_budget is not None else host_ram_total
        else:
            tier0_total = total_b
            tier0_used = used_vram
            tier1_total = int(ram_budget) if (ram_budget is not None and ram_budget > 0) else 0

        return {
            "ok": True,
            "name": self.name,
            "backend": self.backend,
            "device_name": self.device_name,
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
            "tier1_enabled": tier1_enabled,
            "vram_budget": vram_budget,
            "ram_budget": ram_budget,
            "evictions": evictions,
            "promotions": promotions,
            "oom_retries": oom_retries,
            "direct_tier1_allocs": direct_tier1_allocs,
            "tier0_to_tier1_bytes": t0_to_t1,
            "tier1_to_tier0_bytes": t1_to_t0,
            "tier1_dma_bytes": t0_to_t1 + t1_to_t0,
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
            "pid": os.getpid(),
        }

    def _exec_unary_op(
        self,
        op: str,
        x: torch.Tensor,
        req: dict[str, Any],
        *,
        cpu_target: bool = False,
    ) -> torch.Tensor:
        """Execute a unary ATen kernel on ``x`` (in Tier-0 VRAM or CPU fallback).

        Args:
            op: Unary op name (such as ``"relu"``, ``"mul_scalar"``, or ``"cast"``).
            x: Input shard tensor.
            req: RPC command dictionary with op parameters.
            cpu_target: Keep ``cast`` output on CPU when executing in Tier-1 CPU mode.

        Returns:
            Resulting tensor shard.

        Raises:
            ValueError: If ``op`` is unrecognized.
        """
        inplace = bool(req.get("inplace", False))
        if op == "relu":
            return x.relu_() if inplace else torch.relu(x)
        if op == "neg":
            return x.neg_() if inplace else torch.neg(x)
        if op == "abs":
            return x.abs_() if inplace else torch.abs(x)
        if op == "exp":
            return x.exp_() if inplace else torch.exp(x)
        if op == "log":
            return x.log_() if inplace else torch.log(x)
        if op == "sin":
            return x.sin_() if inplace else torch.sin(x)
        if op == "cos":
            return x.cos_() if inplace else torch.cos(x)
        if op == "tanh":
            return x.tanh_() if inplace else torch.tanh(x)
        if op == "sigmoid":
            return x.sigmoid_() if inplace else torch.sigmoid(x)
        if op == "sqrt":
            return x.sqrt_() if inplace else torch.sqrt(x)
        if op == "gelu":
            return torch.nn.functional.gelu(x, approximate=req.get("approximate", "none"))
        if op == "silu":
            return torch.nn.functional.silu(x)
        if op == "mul_scalar":
            return x.mul_(req["scalar"]) if inplace else x * req["scalar"]
        if op == "add_scalar":
            return x.add_(req["scalar"], alpha=req.get("alpha", 1)) if inplace else x + req["scalar"] * req.get("alpha", 1)
        if op == "sub_scalar":
            return x.sub_(req["scalar"], alpha=req.get("alpha", 1)) if inplace else x - req["scalar"] * req.get("alpha", 1)
        if op == "div_scalar":
            return x.div_(req["scalar"]) if inplace else x / req["scalar"]
        if op == "pow_scalar":
            return torch.pow(x, req["scalar"])
        if op == "clamp":
            return torch.clamp(x, min=req.get("min"), max=req.get("max"))
        if op == "cast":
            target_dt = name_to_dtype(req["dtype"])
            dev = torch.device("cpu") if cpu_target else self._target_device(target_dt)
            return x.to(dtype=target_dt, device=dev)
        raise ValueError(f"Unknown UNARY op: {op}")

    @staticmethod
    def _exec_binary_op(
        op: str,
        a: torch.Tensor,
        b: torch.Tensor,
        req: dict[str, Any],
    ) -> torch.Tensor:
        """Execute a binary ATen kernel on aligned tensors ``a`` and ``b``.

        Args:
            op: Binary op name (``"add"``, ``"sub"``, ``"mul"``, ``"div"``, ``"threshold_backward"``).
            a: Left-hand operand tensor.
            b: Right-hand operand tensor on the same device as ``a``.
            req: RPC command dictionary containing ``inplace``, ``alpha``, or ``threshold``.

        Returns:
            Resulting tensor shard.

        Raises:
            ValueError: If ``op`` is unrecognized.
        """
        inplace = bool(req.get("inplace", False))
        alpha = req.get("alpha", 1)
        if op == "add":
            return a.add_(b, alpha=alpha) if inplace else torch.add(a, b, alpha=alpha)
        if op == "sub":
            return a.sub_(b, alpha=alpha) if inplace else torch.sub(a, b, alpha=alpha)
        if op == "mul":
            return a.mul_(b) if inplace else torch.mul(a, b)
        if op == "div":
            return a.div_(b) if inplace else torch.div(a, b)
        if op == "threshold_backward":
            return torch.ops.aten.threshold_backward.default(a, b, req.get("threshold", 0))
        raise ValueError(f"Unknown BINARY op: {op}")

    @staticmethod
    def _exec_reduce_op(op: str, x: torch.Tensor, req: dict[str, Any]) -> torch.Tensor:
        """Execute a reduction kernel (``sum``, ``amax``, ``amin``) on ``x``.

        Args:
            op: Reduction op name.
            x: Input shard tensor.
            req: RPC command dictionary specifying ``dim``, ``keepdim``, and optional ``dtype``.

        Returns:
            Reduced tensor result.

        Raises:
            ValueError: If ``op`` is unrecognized.
        """
        dim = req.get("dim")
        keepdim = bool(req.get("keepdim", False))
        if op == "sum":
            out_dtype = name_to_dtype(req["dtype"]) if req.get("dtype") else None
            x_sum = x.detach().to("cpu") if (x.device.type == "mps" and out_dtype == torch.float64) else x
            if dim is None:
                return torch.sum(x_sum, dtype=out_dtype)
            return torch.sum(x_sum, dim=dim, keepdim=keepdim, dtype=out_dtype)
        if op == "amax":
            return torch.amax(x, dim=dim, keepdim=keepdim) if dim is not None else torch.amax(x)
        if op == "amin":
            return torch.amin(x, dim=dim, keepdim=keepdim) if dim is not None else torch.amin(x)
        raise ValueError(f"Unknown REDUCE op: {op}")

    @staticmethod
    def _exec_mm_op(
        op: str,
        a: torch.Tensor,
        payload: bytes,
        req: dict[str, Any],
        *,
        target_device: torch.device,
    ) -> torch.Tensor:
        """Execute ``mm`` or ``addmm`` using shard ``a`` and RHS/bias tensors from ``payload``.

        Args:
            op: Matrix op name (``"mm"`` or ``"addmm"``).
            a: Left-hand matrix shard.
            payload: Raw binary bytes containing RHS matrix (and optional bias).
            req: RPC command dictionary containing shapes, dtypes, ``beta``, and ``alpha``.
            target_device: Execution device onto which payload tensors are copied.

        Returns:
            Matrix multiplication result tensor.

        Raises:
            ValueError: If ``op`` is unrecognized.
        """
        b_nbytes = int(req["b_nbytes"])
        b_raw = payload[:b_nbytes]
        b = unpack_tensor(b_raw, req["b_shape"], req["b_dtype"]).to(device=target_device)
        if op == "mm":
            return torch.mm(a, b)
        if op == "addmm":
            bias_raw = payload[b_nbytes:]
            bias = unpack_tensor(bias_raw, req["bias_shape"], req["bias_dtype"]).to(device=target_device)
            beta = req.get("beta", 1)
            alpha = req.get("alpha", 1)
            return torch.addmm(bias, a, b, beta=beta, alpha=alpha)
        raise ValueError(f"Unknown MM op: {op}")

    def handle(self, req: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
        """Dispatch a single decoded RPC request and return response header and payload.

        Args:
            req: Parsed JSON command dictionary containing ``"cmd"`` and arguments.
            payload: Optional binary tensor payload accompanying ``req``.

        Returns:
            Tuple of ``(response_header_dict, response_payload_bytes)``.

        Raises:
            ValueError: If the command or any required argument is invalid.
        """
        cmd = req["cmd"]

        if cmd == "PING":
            return {"ok": True, "name": self.name, "backend": self.backend}, b""

        if cmd == "INFO":
            return self._info(), b""

        with self.lock:
            if cmd == "REGISTER_SESSION":
                session_id = str(req.get("session_id") or "").strip()
                if not session_id:
                    raise ValueError("REGISTER_SESSION requires a non-empty session_id")
                raw_ttl = req.get("lease_ttl_s")
                lease_ttl_s = self.default_lease_ttl_s if raw_ttl is None else float(raw_ttl)
                if lease_ttl_s <= 0:
                    raise ValueError(f"lease_ttl_s must be > 0, got {lease_ttl_s}")
                ephemeral = bool(req.get("ephemeral", False))
                owner_pid = req.get("owner_pid")
                hostname = req.get("hostname")
                lease = self._register_or_refresh_session_locked(
                    session_id,
                    lease_ttl_s=lease_ttl_s,
                    ephemeral=ephemeral,
                    owner_pid=int(owner_pid) if owner_pid is not None else None,
                    hostname=str(hostname) if hostname is not None else None,
                    create_if_missing=True,
                )
                assert lease is not None
                return {
                    "ok": True,
                    "session_id": lease.session_id,
                    "lease_ttl_s": lease.lease_ttl_s,
                    "ephemeral": lease.ephemeral,
                    "expires_in_s": round(max(0.0, lease.expires_at_mono - time.monotonic()), 3),
                }, b""

            if cmd == "HEARTBEAT":
                session_id = str(req.get("session_id") or "").strip()
                if not session_id:
                    raise ValueError("HEARTBEAT requires a non-empty session_id")
                raw_ttl = req.get("lease_ttl_s")
                lease_ttl_s = float(raw_ttl) if raw_ttl is not None else None
                if lease_ttl_s is not None and lease_ttl_s <= 0:
                    raise ValueError(f"lease_ttl_s must be > 0, got {lease_ttl_s}")
                raw_eph = req.get("ephemeral")
                ephemeral = bool(raw_eph) if raw_eph is not None else None
                owner_pid = req.get("owner_pid")
                hostname = req.get("hostname")
                lease = self._register_or_refresh_session_locked(
                    session_id,
                    lease_ttl_s=lease_ttl_s,
                    ephemeral=ephemeral,
                    owner_pid=int(owner_pid) if owner_pid is not None else None,
                    hostname=str(hostname) if hostname is not None else None,
                    create_if_missing=True,
                )
                assert lease is not None
                return {
                    "ok": True,
                    "session_id": lease.session_id,
                    "lease_ttl_s": lease.lease_ttl_s,
                    "ephemeral": lease.ephemeral,
                    "expires_in_s": round(max(0.0, lease.expires_at_mono - time.monotonic()), 3),
                }, b""

            if cmd == "UNREGISTER_SESSION":
                session_id = str(req.get("session_id") or "").strip()
                if not session_id:
                    raise ValueError("UNREGISTER_SESSION requires a non-empty session_id")
                freed_shards, freed_bytes = self._free_session_shards_locked([session_id], remove_sessions=True)
                return {
                    "ok": True,
                    "session_id": session_id,
                    "freed": freed_shards,
                    "freed_bytes": freed_bytes,
                    "remaining_shards": len(self.shards),
                }, b""

            if cmd == "LIST_SHARDS":
                return {
                    "ok": True,
                    "worker": self.name,
                    "backend": self.backend,
                    "pid": os.getpid(),
                    "shards": self._list_shards_locked(),
                    "sessions": self._sessions_summary_locked(),
                }, b""

            if cmd == "GC":
                freed = 0
                freed_bytes = 0
                target_ids: list[int] = []
                if "shard_ids" in req:
                    target_ids = [int(s) for s in req.get("shard_ids", [])]
                elif req.get("session_id") is not None:
                    sess_id = str(req["session_id"])
                    target_ids = [
                        sid
                        for sid in list(self.shards.keys())
                        if self.shard_meta.get(sid, {}).get("session_id") is not None
                        and str(self.shard_meta[sid]["session_id"]) == sess_id
                    ]
                    if bool(req.get("unregister", False)):
                        self.sessions.pop(sess_id, None)
                for sid in target_ids:
                    t = self._remove_shard_locked(sid)
                    if t is not None:
                        freed += 1
                        freed_bytes += int(t.numel() * t.element_size())
                        t = None
                if bool(req.get("empty_cache", True)) or freed > 0:
                    self._release_gpu_memory_locked()
                return {
                    "ok": True,
                    "freed": freed,
                    "freed_bytes": freed_bytes,
                    "remaining_shards": len(self.shards),
                }, b""

            if cmd == "ALLOC_EMPTY":
                sid = int(req["shard_id"])
                shape = tuple(int(d) for d in req["shape"])
                dtype = name_to_dtype(req["dtype"])
                self._remove_shard_locked(sid)
                need_bytes = 1
                for d in shape:
                    need_bytes *= d
                need_bytes *= torch.empty((), dtype=dtype).element_size()
                stats = TierMoveStats()
                if self.store.tier1_enabled and not self.store.fits_in_tier0(need_bytes):
                    tensor = self.store.alloc_tier1(sid, shape, dtype)
                    self._record_shard_meta(sid, tensor, req, tier="tier1")
                else:
                    stats = self.store.evict_for_budget(need_bytes, protect={sid})
                    dev = self._target_device(dtype)
                    try:
                        tensor, oom_stats = self._run_with_oom_retry_locked(
                            lambda: torch.empty(shape, dtype=dtype, device=dev),
                            protect={sid},
                        )
                        stats = stats + oom_stats
                        stats = stats + self._store_shard_locked(sid, tensor, req, protect={sid})
                    except Exception as exc:
                        if self.store.tier1_enabled and _is_oom_error(exc):
                            tensor = self.store.alloc_tier1(sid, shape, dtype)
                            self._record_shard_meta(sid, tensor, req, tier="tier1")
                        else:
                            raise
                resp: dict[str, Any] = {"ok": True, **stats.to_rpc_fields()}
                return resp, b""

            if cmd == "PUT":
                sid = int(req["shard_id"])
                shape = tuple(int(d) for d in req["shape"])
                dtype = name_to_dtype(req["dtype"])
                cpu_t = unpack_tensor(payload, shape, req["dtype"])
                self._remove_shard_locked(sid)
                need_bytes = self._nbytes(cpu_t)
                stats = TierMoveStats()
                if self.store.tier1_enabled and not self.store.fits_in_tier0(need_bytes):
                    self.store.put_tier1(sid, cpu_t, count_direct=True)
                    self._record_shard_meta(sid, self.store[sid], req, tier="tier1")
                else:
                    stats = self.store.evict_for_budget(need_bytes, protect={sid})
                    dev = self._target_device(dtype)
                    try:
                        tensor, oom_stats = self._run_with_oom_retry_locked(
                            lambda: cpu_t.to(device=dev),
                            protect={sid},
                        )
                        stats = stats + oom_stats
                        stats = stats + self._store_shard_locked(sid, tensor, req, protect={sid})
                        self._sync_device()
                    except Exception as exc:
                        if self.store.tier1_enabled and _is_oom_error(exc):
                            self.store.put_tier1(sid, cpu_t, count_direct=True)
                            self._record_shard_meta(sid, self.store[sid], req, tier="tier1")
                        else:
                            raise
                resp = {"ok": True, **stats.to_rpc_fields()}
                return resp, b""

            if cmd == "GET":
                sid = int(req["shard_id"])
                t = self.store[sid]
                if sid in self.store.tier0:
                    self.store.tier0.move_to_end(sid)
                    self._sync_device()
                raw = pack_tensor(t)
                return {
                    "ok": True,
                    "shape": list(t.shape),
                    "dtype": dtype_to_name(t.dtype),
                    "tier": self._shard_tier(sid),
                }, raw

            if cmd == "GET_SLICE":
                sid = int(req["shard_id"])
                t = self.store[sid]
                if "ranges" in req:
                    sub = t
                    for dim_idx, spans in enumerate(req["ranges"]):
                        if not spans:
                            sub = sub.narrow(dim_idx, 0, 0)
                        elif len(spans) == 1:
                            start, length = int(spans[0][0]), int(spans[0][1])
                            sub = sub.narrow(dim_idx, start, length)
                        else:
                            parts = [sub.narrow(dim_idx, int(s), int(span_len)) for s, span_len in spans]
                            sub = torch.cat(parts, dim=dim_idx)
                elif "flat_offsets" in req:
                    offsets = [int(o) for o in req["flat_offsets"]]
                    view_dtype_name = req.get("view_dtype")
                    target_dtype = name_to_dtype(view_dtype_name) if view_dtype_name else t.dtype
                    if not offsets:
                        sub = torch.empty((0,), dtype=target_dtype)
                    elif t.is_contiguous():
                        flat = t.reshape(-1)
                        if target_dtype != t.dtype:
                            flat = flat.view(target_dtype)
                        idx = torch.tensor(offsets, dtype=torch.long, device=t.device)
                        sub = flat.index_select(0, idx)
                    elif target_dtype == t.dtype:
                        shape = tuple(t.shape)
                        vals = []
                        for off in offsets:
                            rem = off
                            coords: list[int] = []
                            for d in reversed(shape):
                                coords.append(rem % d)
                                rem //= d
                            coords.reverse()
                            elem = t[tuple(coords)] if coords else t
                            vals.append(elem.item())
                        sub = torch.tensor(vals, dtype=t.dtype)
                    else:
                        flat = t.contiguous().reshape(-1).view(target_dtype)
                        idx = torch.tensor(offsets, dtype=torch.long, device=t.device)
                        sub = flat.index_select(0, idx)
                else:
                    raise ValueError("GET_SLICE requires 'ranges' or 'flat_offsets'")

                return {
                    "ok": True,
                    "shape": list(sub.shape),
                    "dtype": dtype_to_name(sub.dtype),
                    "tier": self._shard_tier(sid),
                }, pack_tensor(sub)

            if cmd == "FREE":
                freed = 0
                freed_bytes = 0
                shard_ids = req.get("shard_ids", [])
                for sid in shard_ids:
                    t = self._remove_shard_locked(int(sid))
                    if t is not None:
                        freed += 1
                        freed_bytes += self._nbytes(t)
                        t = None
                if len(shard_ids) == 0 or req.get("empty_cache") or freed_bytes >= 1024 * 1024:
                    self._release_gpu_memory_locked()
                return {"ok": True, "freed": freed}, b""

            if cmd == "COPY_SHARD":
                src_id = int(req["src_id"])
                dst_id = int(req["dst_id"])
                src, stats = self.store.ensure_in_vram(src_id, protect={src_id})
                src_nbytes = self._nbytes(src)
                if src_id in self.store.tier1 or (self.store.tier1_enabled and not self.store.fits_in_tier0(src_nbytes)):
                    out = src.detach().clone()
                    stats = stats + self._store_shard_locked(
                        dst_id,
                        out,
                        req,
                        src_sid=src_id,
                        protect={src_id, dst_id},
                        force_tier1=True,
                        count_direct_tier1=True,
                    )
                else:
                    stats = stats + self.store.evict_for_budget(src_nbytes, protect={src_id, dst_id})
                    try:
                        out, oom_stats = self._run_with_oom_retry_locked(
                            lambda: self.store[src_id].clone(),
                            protect={src_id, dst_id},
                        )
                        stats = stats + oom_stats
                        stats = stats + self._store_shard_locked(
                            dst_id,
                            out,
                            req,
                            src_sid=src_id,
                            protect={src_id, dst_id},
                        )
                    except Exception as exc:
                        if self.store.tier1_enabled and _is_oom_error(exc):
                            out = self.store[src_id].detach().to("cpu").clone()
                            stats = stats + self._store_shard_locked(
                                dst_id,
                                out,
                                req,
                                src_sid=src_id,
                                protect={src_id, dst_id},
                                force_tier1=True,
                                count_direct_tier1=True,
                            )
                        else:
                            raise
                resp = {"ok": True, **stats.to_rpc_fields()}
                return resp, b""

            if cmd == "INPLACE_INIT":
                sid = int(req["shard_id"])
                op = req["op"]
                t, stats = self.store.ensure_in_vram(sid, protect={sid})
                if op == "zero_":
                    t.zero_()
                elif op == "fill_":
                    t.fill_(req["value"])
                elif op == "normal_":
                    t.normal_(mean=float(req.get("mean", 0.0)), std=float(req.get("std", 1.0)))
                elif op == "uniform_":
                    t.uniform_(float(req.get("a", 0.0)), float(req.get("b", 1.0)))
                else:
                    raise ValueError(f"Unknown INPLACE_INIT op: {op}")
                if t.device.type in ("cuda", "mps"):
                    self._sync_device()
                resp = {"ok": True, **stats.to_rpc_fields()}
                return resp, b""

            if cmd == "UNARY":
                in_id = int(req["in_id"])
                out_id = int(req["out_id"])
                op = req["op"]
                inplace = bool(req.get("inplace", False))
                x, stats = self.store.ensure_in_vram(in_id, protect={in_id})
                in_tier1 = in_id in self.store.tier1
                out_elem_sz = torch.empty((), dtype=name_to_dtype(req["dtype"])).element_size() if op == "cast" else x.element_size()
                est_out_bytes = 0 if (inplace and out_id == in_id) else int(x.numel() * out_elem_sz)

                if in_tier1 or (not inplace and self.store.tier1_enabled and not self.store.fits_in_tier0(est_out_bytes)):
                    x_cpu = x if x.device.type == "cpu" else x.detach().to("cpu")
                    out = self._exec_unary_op(op, x_cpu, req, cpu_target=True)
                    keep_tier1 = self.store.tier1_enabled and (
                        (in_tier1 and inplace and out_id == in_id) or not self.store.fits_in_tier0(self._nbytes(out))
                    )
                    if not keep_tier1:
                        out = out.to(device=self._target_device(out.dtype))
                    stats = stats + self._store_shard_locked(
                        out_id,
                        out,
                        req,
                        src_sid=in_id,
                        protect={in_id, out_id},
                        force_tier1=keep_tier1,
                        count_direct_tier1=keep_tier1 and not (inplace and out_id == in_id),
                    )
                else:
                    if est_out_bytes > 0:
                        stats = stats + self.store.evict_for_budget(est_out_bytes, protect={in_id, out_id})
                    try:
                        out, oom_stats = self._run_with_oom_retry_locked(
                            lambda: self._exec_unary_op(op, self.store[in_id], req, cpu_target=False),
                            protect={in_id, out_id},
                        )
                        stats = stats + oom_stats
                        stats = stats + self._store_shard_locked(
                            out_id,
                            out,
                            req,
                            src_sid=in_id,
                            protect={in_id, out_id},
                        )
                    except Exception as exc:
                        if self.store.tier1_enabled and _is_oom_error(exc):
                            x_cpu = self.store[in_id].detach().to("cpu")
                            out = self._exec_unary_op(op, x_cpu, req, cpu_target=True)
                            stats = stats + self._store_shard_locked(
                                out_id,
                                out,
                                req,
                                src_sid=in_id,
                                protect={in_id, out_id},
                                force_tier1=True,
                                count_direct_tier1=True,
                            )
                        else:
                            raise
                resp = {
                    "ok": True,
                    "shape": list(out.shape),
                    "dtype": dtype_to_name(out.dtype),
                    **stats.to_rpc_fields(),
                }
                return resp, b""

            if cmd == "BINARY":
                a_id = int(req["a_id"])
                b_id = req.get("b_id")
                out_id = int(req["out_id"])
                op = req["op"]
                inplace = bool(req.get("inplace", False))
                protect = {a_id} | ({int(b_id)} if b_id is not None else set())
                if b_id is not None:
                    tensors, stats = self.store.ensure_many_in_vram([a_id, int(b_id)], protect=protect)
                    a, b_opt = tensors[0], tensors[1]
                    any_tier1 = (a_id in self.store.tier1) or (int(b_id) in self.store.tier1)
                else:
                    a, stats = self.store.ensure_in_vram(a_id, protect=protect)
                    b_opt = None
                    any_tier1 = a_id in self.store.tier1

                est_out_bytes = 0 if (inplace and out_id == a_id) else self._nbytes(a)
                est_need = est_out_bytes + (len(payload) if b_id is None else 0)

                if any_tier1 or (not inplace and self.store.tier1_enabled and not self.store.fits_in_tier0(est_out_bytes)):
                    a_cpu = a if a.device.type == "cpu" else a.detach().to("cpu")
                    if b_opt is not None:
                        b_cpu = b_opt if b_opt.device.type == "cpu" else b_opt.detach().to("cpu")
                    else:
                        b_cpu = unpack_tensor(payload, req["b_shape"], req["b_dtype"])
                    out = self._exec_binary_op(op, a_cpu, b_cpu, req)
                    keep_tier1 = self.store.tier1_enabled and (
                        ((a_id in self.store.tier1) and inplace and out_id == a_id)
                        or not self.store.fits_in_tier0(self._nbytes(out))
                    )
                    if not keep_tier1:
                        out = out.to(device=self._target_device(out.dtype))
                    stats = stats + self._store_shard_locked(
                        out_id,
                        out,
                        req,
                        src_sid=a_id,
                        protect=protect | {out_id},
                        force_tier1=keep_tier1,
                        count_direct_tier1=keep_tier1 and not (inplace and out_id == a_id),
                    )
                else:
                    if est_need > 0:
                        stats = stats + self.store.evict_for_budget(est_need, protect=protect | {out_id})

                    def _run_binary_gpu() -> torch.Tensor:
                        cur_a = self.store[a_id]
                        if b_id is not None:
                            cur_b = self.store[int(b_id)]
                        else:
                            cur_b = unpack_tensor(payload, req["b_shape"], req["b_dtype"]).to(device=cur_a.device)
                        if cur_a.device != cur_b.device:
                            cur_b = cur_b.to(cur_a.device)
                        return self._exec_binary_op(op, cur_a, cur_b, req)

                    try:
                        out, oom_stats = self._run_with_oom_retry_locked(
                            _run_binary_gpu,
                            protect=protect | {out_id},
                        )
                        stats = stats + oom_stats
                        stats = stats + self._store_shard_locked(
                            out_id,
                            out,
                            req,
                            src_sid=a_id,
                            protect=protect | {out_id},
                        )
                    except Exception as exc:
                        if self.store.tier1_enabled and _is_oom_error(exc):
                            a_cpu = self.store[a_id].detach().to("cpu")
                            if b_id is not None:
                                b_cpu = self.store[int(b_id)].detach().to("cpu")
                            else:
                                b_cpu = unpack_tensor(payload, req["b_shape"], req["b_dtype"])
                            out = self._exec_binary_op(op, a_cpu, b_cpu, req)
                            stats = stats + self._store_shard_locked(
                                out_id,
                                out,
                                req,
                                src_sid=a_id,
                                protect=protect | {out_id},
                                force_tier1=True,
                                count_direct_tier1=True,
                            )
                        else:
                            raise
                resp = {
                    "ok": True,
                    "shape": list(out.shape),
                    "dtype": dtype_to_name(out.dtype),
                    **stats.to_rpc_fields(),
                }
                return resp, b""

            if cmd == "REDUCE":
                in_id = int(req["in_id"])
                op = req["op"]
                x, stats = self.store.ensure_in_vram(in_id, protect={in_id})
                try:
                    out, oom_stats = self._run_with_oom_retry_locked(
                        lambda: self._exec_reduce_op(op, self.store[in_id], req),
                        protect={in_id},
                    )
                    stats = stats + oom_stats
                except Exception as exc:
                    if self.store.tier1_enabled and _is_oom_error(exc):
                        out = self._exec_reduce_op(op, self.store[in_id].detach().to("cpu"), req)
                    else:
                        raise
                if out.device.type in ("cuda", "mps"):
                    self._sync_device()
                resp = {
                    "ok": True,
                    "shape": list(out.shape),
                    "dtype": dtype_to_name(out.dtype),
                    **stats.to_rpc_fields(),
                }
                return resp, pack_tensor(out)

            if cmd == "MM":
                a_id = int(req["a_id"])
                out_id = int(req["out_id"])
                op = req.get("op", "mm")
                a, stats = self.store.ensure_in_vram(a_id, protect={a_id})
                b_shape = req["b_shape"]
                b_cols = int(b_shape[1]) if len(b_shape) >= 2 else 1
                est_out_bytes = int(a.shape[0]) * b_cols * a.element_size()
                est_need = est_out_bytes + len(payload)

                if (a_id in self.store.tier1) or (
                    self.store.tier1_enabled and not self.store.fits_in_tier0(est_out_bytes)
                ):
                    a_cpu = a if a.device.type == "cpu" else a.detach().to("cpu")
                    out = self._exec_mm_op(op, a_cpu, payload, req, target_device=torch.device("cpu"))
                    keep_tier1 = self.store.tier1_enabled and not self.store.fits_in_tier0(self._nbytes(out))
                    if not keep_tier1:
                        out = out.to(device=self._target_device(out.dtype))
                    stats = stats + self._store_shard_locked(
                        out_id,
                        out,
                        req,
                        src_sid=a_id,
                        protect={a_id, out_id},
                        force_tier1=keep_tier1,
                        count_direct_tier1=keep_tier1,
                    )
                else:
                    stats = stats + self.store.evict_for_budget(est_need, protect={a_id, out_id})
                    try:
                        out, oom_stats = self._run_with_oom_retry_locked(
                            lambda: self._exec_mm_op(
                                op,
                                self.store[a_id],
                                payload,
                                req,
                                target_device=self.store[a_id].device,
                            ),
                            protect={a_id, out_id},
                        )
                        stats = stats + oom_stats
                        stats = stats + self._store_shard_locked(
                            out_id,
                            out,
                            req,
                            src_sid=a_id,
                            protect={a_id, out_id},
                        )
                    except Exception as exc:
                        if self.store.tier1_enabled and _is_oom_error(exc):
                            a_cpu = self.store[a_id].detach().to("cpu")
                            out = self._exec_mm_op(op, a_cpu, payload, req, target_device=torch.device("cpu"))
                            stats = stats + self._store_shard_locked(
                                out_id,
                                out,
                                req,
                                src_sid=a_id,
                                protect={a_id, out_id},
                                force_tier1=True,
                                count_direct_tier1=True,
                            )
                        else:
                            raise
                resp = {
                    "ok": True,
                    "shape": list(out.shape),
                    "dtype": dtype_to_name(out.dtype),
                    **stats.to_rpc_fields(),
                }
                return resp, b""

            if cmd == "SYNC":
                self._sync_device()
                return {"ok": True}, b""

            raise ValueError(f"Unknown RPC command: {cmd}")


def _serve_client(conn: socket.socket, worker: DensorWorker) -> None:
    """Serve framed RPC requests for a single accepted TCP client connection.

    Args:
        conn: Accepted client TCP socket.
        worker: Target :class:`DensorWorker` instance handling requests.
    """
    conn_id = next(_CONN_COUNTER)
    worker._conn_tls.conn_id = conn_id
    try:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        while True:
            req, payload = recv_frame(conn)
            try:
                resp, resp_payload = worker.handle(req, payload)
            except Exception as exc:
                resp = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
                resp_payload = b""
            send_frame(conn, resp, resp_payload)
    except (EOFError, ConnectionResetError, BrokenPipeError, OSError):
        pass
    finally:
        try:
            worker.on_connection_closed(conn_id)
        except Exception:
            pass
        worker._conn_tls.conn_id = None
        try:
            conn.close()
        except OSError:
            pass


app = typer.Typer(
    name="densor-worker",
    help="Densor heterogeneous GPU worker.",
    add_completion=False,
    rich_markup_mode=None,
    context_settings={"help_option_names": ["-h", "--help"]},
)


@app.command(help="Start the Densor heterogeneous GPU worker TCP daemon.")
def run_worker(
    host: Annotated[str, typer.Option("--host", help="Bind address for the worker TCP server.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="TCP port to listen on.")] = 7701,
    device: Annotated[str, typer.Option("--device", help="Execution device (auto, cpu, mps, cuda:0).")] = "auto",
    name: Annotated[
        str | None,
        typer.Option("--name", help="Human-readable worker name (defaults to local hostname)."),
    ] = None,
    vram_budget: Annotated[
        str | None,
        typer.Option(
            "--vram-budget",
            envvar="DENSOR_VRAM_BUDGET",
            help="Tier-0 VRAM high-water budget before LRU eviction to Tier-1 RAM (default: 85% on CUDA, off on MPS/CPU; 0 disables).",
        ),
    ] = None,
    ram_budget: Annotated[
        str | None,
        typer.Option(
            "--ram-budget",
            envvar="DENSOR_RAM_BUDGET",
            help="Tier-1 host RAM capacity budget (default: 75% of host RAM on CUDA, off on MPS; 0 disables).",
        ),
    ] = None,
    default_lease_ttl: Annotated[
        float,
        typer.Option(
            "--default-lease-ttl",
            envvar="DENSOR_LEASE_TTL_S",
            help="Default controller session lease TTL in seconds before reaping orphaned shards.",
        ),
    ] = 15.0,
    reap_interval: Annotated[
        float,
        typer.Option(
            "--reap-interval",
            envvar="DENSOR_REAP_INTERVAL_S",
            help="Worker background reaper check interval in seconds.",
        ),
    ] = 0.5,
    log_level: Annotated[
        str,
        typer.Option(
            "--log-level",
            envvar="DENSOR_LOG_LEVEL",
            help="Logging level (DEBUG, INFO, WARNING, ERROR).",
        ),
    ] = "INFO",
) -> None:
    """Start the Densor worker TCP daemon and serve incoming controller RPCs.

    Args:
        host: Bind address for the worker TCP listener.
        port: TCP port to listen on.
        device: Requested device specification (``auto``, ``cpu``, ``mps``, or ``cuda:0``).
        name: Worker display name; defaults to ``socket.gethostname()`` when omitted.
        vram_budget: Optional Tier-0 VRAM cap string (for example ``"128MiB"``).
        ram_budget: Optional Tier-1 RAM cap string (for example ``"48GiB"``).
        default_lease_ttl: Default controller session lease TTL in seconds.
        reap_interval: Background session-reaper polling interval in seconds.
        log_level: Logging severity level name.
    """
    configure_logging(level=log_level)

    resolved_name = name if name is not None else socket.gethostname()
    selected_device = _select_device(device)
    parsed_vram_budget = parse_byte_size(vram_budget) if vram_budget is not None else None
    parsed_ram_budget = parse_byte_size(ram_budget) if ram_budget is not None else None
    worker = DensorWorker(
        name=resolved_name,
        device=selected_device,
        vram_budget=parsed_vram_budget,
        ram_budget=parsed_ram_budget,
        default_lease_ttl_s=default_lease_ttl,
        reap_interval_s=reap_interval,
    )

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(64)

    logger.info(
        "Worker %s (%s: %s) listening on %s:%d (lease_ttl=%.1fs, tier1=%s, vram_budget=%s, ram_budget=%s)",
        worker.name,
        worker.device,
        worker.device_name,
        host,
        port,
        worker.default_lease_ttl_s,
        "enabled" if worker.store.tier1_enabled else "disabled",
        f"{worker.vram_budget // (1024 * 1024)}MiB" if worker.vram_budget is not None else "unbounded",
        f"{worker.ram_budget // (1024 * 1024)}MiB" if worker.ram_budget is not None else "unbounded",
    )

    try:
        while True:
            conn, _ = srv.accept()
            t = threading.Thread(target=_serve_client, args=(conn, worker), daemon=True)
            t.start()
    except KeyboardInterrupt:
        logger.info("Worker %s shutting down on interrupt", worker.name)
    finally:
        worker.close()
        srv.close()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m densor.worker``.

    Args:
        argv: Optional sequence of CLI arguments. Uses ``sys.argv[1:]`` when ``None``.

    Returns:
        Process exit code (``0`` on clean exit, non-zero on CLI parse or runtime error).
    """
    return run_typer_cli(app, argv=argv, prog_name="densor-worker")


if __name__ == "__main__":
    raise SystemExit(main())
