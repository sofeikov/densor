"""Heterogeneous GPU worker daemon (CUDA / MPS / CPU) for densor."""

from __future__ import annotations

import gc
import importlib
import itertools
import math
import mmap
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
import traceback
import uuid
import warnings
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, TypeVar

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import typer
from safetensors import safe_open

from . import p2p, transport
from .cli_utils import run_typer_cli
from .enums import (
    NON_BATCHABLE_COMMANDS,
    P2P_JOB_COMMANDS,
    Backend,
    BinaryOp,
    IndexSelectMode,
    InplaceInitOp,
    MatmulOp,
    MemoryTier,
    P2PAlgorithm,
    PeerFrameKind,
    ReduceOp,
    RpcCommand,
    SessionStatus,
    TernaryOp,
    UnaryOp,
    WireCompression,
    WireDtype,
)
from .logging_utils import configure_logging, get_logger
from .protocol import (
    FP8_DTYPES,
    dtype_to_name,
    name_to_dtype,
    pack_tensor,
    pack_tensor_payload,
    recv_raw_frame,
    send_frame,
    unpack_tensor,
)
from .transport import parse_byte_size

logger = get_logger(__name__)

_MPS_UNSUPPORTED_DTYPES: frozenset[torch.dtype] = frozenset({torch.float64}) | FP8_DTYPES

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
    """Accumulates Tier-0 <-> Tier-1/Tier-2 eviction and promotion counts and byte volumes."""

    evictions: int = 0
    promotions: int = 0
    evicted_bytes: int = 0
    promoted_bytes: int = 0
    evicted_to_tier2_bytes: int = 0
    promoted_from_tier2_bytes: int = 0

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
            evicted_to_tier2_bytes=self.evicted_to_tier2_bytes + other.evicted_to_tier2_bytes,
            promoted_from_tier2_bytes=self.promoted_from_tier2_bytes + other.promoted_from_tier2_bytes,
        )

    def to_rpc_fields(self) -> dict[str, int]:
        """Serialize non-zero DMA movement counters for RPC responses and profiling.

        Returns:
            Dictionary containing non-zero movement counter keys.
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
        if self.evicted_to_tier2_bytes > 0:
            fields["tier0_to_tier2_bytes"] = self.evicted_to_tier2_bytes
        if self.promoted_from_tier2_bytes > 0:
            fields["tier2_to_tier0_bytes"] = self.promoted_from_tier2_bytes
        return fields


@dataclass
class Tier2Entry:
    """Memory-mapped NVMe backing entry for a single Tier-2 shard."""

    sid: int
    path: Path
    shape: tuple[int, ...]
    dtype: torch.dtype
    nbytes: int
    tensor: torch.Tensor | None = None
    _mm: mmap.mmap | None = None
    _file: Any = None

    def close(self, *, unlink: bool = True) -> None:
        """Release the mapped tensor, mmap handle, file descriptor, and cache file.

        Args:
            unlink: Remove the backing cache file when ``True``.
        """
        self.tensor = None
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError as exc:
                logger.warning("Tier-2 mmap close failed for shard %d (%s): %s", self.sid, self.path, exc)
            self._mm = None
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass
            self._file = None
        if unlink:
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass


class ShardStore(MutableMapping[int, torch.Tensor]):
    """Three-tier LRU shard store managing Tier-0 VRAM, Tier-1 RAM, and optional Tier-2 NVMe."""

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
        on_tier_change: Callable[[int, MemoryTier], None] | None = None,
        nvme_cache_dir: str | Path | None = None,
        nvme_budget: int | None = None,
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
            nvme_cache_dir: Optional directory enabling Tier-2 mmap-ed NVMe spill files.
            nvme_budget: Optional Tier-2 NVMe capacity cap in bytes.

        Raises:
            ValueError: If ``vram_budget``, ``ram_budget``, or ``nvme_budget`` is negative.
        """
        if vram_budget is not None and int(vram_budget) < 0:
            raise ValueError(f"vram_budget must be >= 0, got {vram_budget}")
        if ram_budget is not None and int(ram_budget) < 0:
            raise ValueError(f"ram_budget must be >= 0, got {ram_budget}")
        if nvme_budget is not None and int(nvme_budget) < 0:
            raise ValueError(f"nvme_budget must be >= 0, got {nvme_budget}")

        self.device: torch.device = device
        self.backend: Backend = Backend(device.type)
        self.total_vram: int = max(0, int(total_vram))
        self.host_ram_total: int = max(0, int(host_ram_total))
        self._sync_fn: Callable[[], None] = sync_fn if sync_fn is not None else (lambda: None)
        self._empty_cache_fn: Callable[[], None] = empty_cache_fn if empty_cache_fn is not None else (lambda: None)
        self._target_device_fn: Callable[[torch.dtype], torch.device] = (
            target_device_fn if target_device_fn is not None else (lambda _dt: self.device)
        )
        self._on_tier_change: Callable[[int, MemoryTier], None] | None = on_tier_change
        self._warned_pin_failure: bool = False

        self.nvme_cache_dir: Path | None = Path(nvme_cache_dir) if nvme_cache_dir is not None else None
        self.nvme_budget: int | None = int(nvme_budget) if nvme_budget is not None else None
        self.tier2_enabled: bool = self.nvme_cache_dir is not None
        if self.nvme_cache_dir is not None:
            self.nvme_cache_dir.mkdir(parents=True, exist_ok=True)

        vb = int(vram_budget) if vram_budget is not None else None
        rb = int(ram_budget) if ram_budget is not None else None

        if vb == 0 or (rb == 0 and not self.tier2_enabled):
            self.tier1_enabled: bool = False
            self.explicit_vram_budget: bool = False
            self.vram_budget: int | None = None
            self.ram_budget: int | None = 0 if rb == 0 else None
        elif rb == 0 and self.tier2_enabled:
            self.tier1_enabled = False
            self.ram_budget = 0
            if vb is not None:
                self.explicit_vram_budget = True
                self.vram_budget = vb
            elif self.backend == Backend.CUDA:
                self.explicit_vram_budget = False
                self.vram_budget = max(1, int(self.total_vram * vram_high_water)) if self.total_vram > 0 else None
            else:
                self.explicit_vram_budget = False
                self.vram_budget = None
        elif vb is not None:
            self.tier1_enabled = True
            self.explicit_vram_budget = True
            self.vram_budget = vb
            self.ram_budget = rb
        elif self.backend == Backend.CUDA:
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
            self.ram_budget = rb if (rb is not None and self.backend == Backend.CPU) else None

        self.tier0: OrderedDict[int, torch.Tensor] = OrderedDict()
        self.tier1: OrderedDict[int, torch.Tensor] = OrderedDict()
        self.tier2: dict[int, Tier2Entry] = {}
        self.evictions: int = 0
        self.promotions: int = 0
        self.tier0_to_tier1_bytes: int = 0
        self.tier1_to_tier0_bytes: int = 0
        self.tier0_to_tier2_bytes: int = 0
        self.tier1_to_tier2_bytes: int = 0
        self.tier2_to_tier1_bytes: int = 0
        self.tier2_to_tier0_bytes: int = 0
        self.tier2_spills: int = 0
        self.tier2_promotions: int = 0
        self.tier2_prefetches: int = 0
        self.tier2_prefetch_bytes: int = 0
        self.oom_retries: int = 0
        self.direct_tier1_allocs: int = 0
        self.direct_tier2_allocs: int = 0

    @staticmethod
    def nbytes(tensor: torch.Tensor) -> int:
        """Compute total byte footprint of a tensor shard.

        Args:
            tensor: PyTorch tensor shard.

        Returns:
            Number of occupied bytes.
        """
        return int(tensor.numel() * tensor.element_size())

    @staticmethod
    def _shape_nbytes(shape: Sequence[int], dtype: torch.dtype) -> int:
        """Compute total byte footprint for a shape and dtype.

        Args:
            shape: Tensor shape dimensions.
            dtype: Scalar tensor dtype.

        Returns:
            Total byte count.
        """
        numel = 1
        for d in shape:
            numel *= int(d)
        return numel * torch.empty((), dtype=dtype).element_size()

    def __getitem__(self, sid: int) -> torch.Tensor:
        """Return shard ``sid`` from Tier-0, Tier-1, or Tier-2 without changing placement.

        Args:
            sid: Shard identifier.

        Returns:
            Stored tensor shard (or the mapped CPU view for Tier-2 shards).

        Raises:
            KeyError: If ``sid`` is not stored in any tier.
        """
        if sid in self.tier0:
            return self.tier0[sid]
        if sid in self.tier1:
            return self.tier1[sid]
        if sid in self.tier2:
            entry = self.tier2[sid]
            if entry.tensor is None:
                raise KeyError(sid)
            return entry.tensor
        raise KeyError(sid)

    def __setitem__(self, sid: int, tensor: torch.Tensor) -> None:
        """Insert or replace shard ``sid`` directly in Tier-0 at MRU position.

        Args:
            sid: Shard identifier.
            tensor: Materialized tensor shard.
        """
        self.tier1.pop(sid, None)
        self._discard_tier2_entry(sid)
        self.tier0[sid] = tensor
        self.tier0.move_to_end(sid)

    def __delitem__(self, sid: int) -> None:
        """Delete shard ``sid`` from whichever tier currently holds it.

        Args:
            sid: Shard identifier.

        Raises:
            KeyError: If ``sid`` is absent from all tiers.
        """
        if sid in self.tier0:
            del self.tier0[sid]
            return
        if sid in self.tier1:
            del self.tier1[sid]
            return
        if sid in self.tier2:
            self._discard_tier2_entry(sid)
            return
        raise KeyError(sid)

    def __iter__(self) -> Iterator[int]:
        """Iterate over shard IDs across Tier-0, Tier-1, and Tier-2.

        Returns:
            Iterator over shard IDs.
        """
        yield from self.tier0.keys()
        yield from self.tier1.keys()
        yield from self.tier2.keys()

    def __len__(self) -> int:
        """Return total number of stored shards across all tiers.

        Returns:
            Combined shard count.
        """
        return len(self.tier0) + len(self.tier1) + len(self.tier2)

    def __contains__(self, sid: object) -> bool:
        """Return whether ``sid`` exists in any memory tier.

        Args:
            sid: Candidate shard identifier.

        Returns:
            ``True`` if present in Tier-0, Tier-1, or Tier-2.
        """
        return sid in self.tier0 or sid in self.tier1 or sid in self.tier2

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

    def tier2_bytes(self) -> int:
        """Return total byte footprint of shards backed by Tier-2 NVMe mappings.

        Returns:
            Sum of Tier-2 shard bytes.
        """
        return sum(entry.nbytes for entry in self.tier2.values())

    def _is_tensor_pinned(self, tensor: torch.Tensor) -> bool:
        """Return whether ``tensor`` resides in page-locked host memory for ``self.device``.

        Because importing ``densor`` registers ``PrivateUse1`` as PyTorch's active
        accelerator, bare ``tensor.is_pinned()`` queries ``densor`` rather than
        CUDA on worker processes; passing ``self.device`` for CUDA avoids false
        ``False`` readings.

        Args:
            tensor: Host CPU tensor to inspect.

        Returns:
            ``True`` if ``tensor`` is pinned for ``self.device``.
        """
        try:
            if self.backend == Backend.CUDA:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    return bool(tensor.is_pinned(self.device))
            return bool(tensor.is_pinned())
        except TypeError:
            try:
                return bool(tensor.is_pinned())
            except Exception:
                return False
        except Exception:
            return False

    def tier1_pinned_bytes(self) -> int:
        """Return total byte footprint of Tier-1 shards backed by pinned host memory.

        Returns:
            Sum of page-locked Tier-1 shard bytes.
        """
        return sum(self.nbytes(t) for t in self.tier1.values() if self._is_tensor_pinned(t))

    @property
    def host_tier_enabled(self) -> bool:
        """Return whether either host-backed tier (Tier-1 RAM or Tier-2 NVMe) is enabled.

        Returns:
            ``True`` when Tier-1 or Tier-2 can accept shards offloaded from Tier-0.
        """
        return bool(self.tier1_enabled or self.tier2_enabled)

    def tier_of(self, sid: int) -> MemoryTier:
        """Return the current memory tier label for ``sid``.

        Args:
            sid: Shard identifier.

        Returns:
            ``MemoryTier`` residency label for the shard.

        Raises:
            KeyError: If ``sid`` is not stored in any tier.
        """
        if sid in self.tier0:
            return MemoryTier.TIER0
        if sid in self.tier1:
            return MemoryTier.TIER1
        if sid in self.tier2:
            return MemoryTier.TIER2
        raise KeyError(sid)

    def fits_in_tier0(self, nbytes: int) -> bool:
        """Return whether a single shard of ``nbytes`` can fit inside Tier-0 alone.

        Args:
            nbytes: Shard byte footprint.

        Returns:
            ``True`` when no host tier is active, ``vram_budget`` is unset, or ``nbytes <= vram_budget``.
        """
        if not self.host_tier_enabled or self.vram_budget is None:
            return True
        return int(nbytes) <= self.vram_budget

    def fits_in_tier1(self, nbytes: int) -> bool:
        """Return whether a single shard of ``nbytes`` can fit inside Tier-1 alone.

        Args:
            nbytes: Shard byte footprint.

        Returns:
            ``True`` when Tier-1 is enabled and ``ram_budget`` is unset or large enough.
        """
        if not self.tier1_enabled:
            return False
        if self.ram_budget is None:
            return True
        return int(nbytes) <= self.ram_budget

    def fits_in_tier2(self, nbytes: int) -> bool:
        """Return whether a single shard of ``nbytes`` can fit inside Tier-2 alone.

        Args:
            nbytes: Shard byte footprint.

        Returns:
            ``True`` when Tier-2 is enabled and ``nvme_budget`` is unset or large enough.
        """
        if not self.tier2_enabled:
            return False
        if self.nvme_budget is None:
            return True
        return int(nbytes) <= self.nvme_budget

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

    def _make_ram_room(self, add_bytes: int, *, protect: set[int] | None = None) -> None:
        """Free Tier-1 RAM by spilling LRU shards to Tier-2 until ``add_bytes`` fits.

        Args:
            add_bytes: Incremental Tier-1 bytes that must fit.
            protect: Optional shard IDs pinned against spilling.

        Raises:
            MemoryError: If Tier-2 is disabled or all Tier-1 shards are protected and the
                budget still cannot accommodate ``add_bytes``.
        """
        if add_bytes <= 0 or self.ram_budget is None:
            return
        cur = self.tier1_bytes()
        while cur + add_bytes > self.ram_budget:
            if not self.tier2_enabled:
                raise MemoryError(
                    f"Tier-1 host RAM budget exceeded: tier1_used={cur} + need={add_bytes} > "
                    f"ram_budget={self.ram_budget}"
                )
            freed = self._spill_lru_tier1_to_tier2(protect or set())
            if freed <= 0:
                raise MemoryError(
                    f"Tier-1 host RAM budget exceeded: tier1_used={cur} + need={add_bytes} > "
                    f"ram_budget={self.ram_budget}"
                )
            cur -= freed

    def _check_tier2_budget(self, add_bytes: int) -> None:
        """Verify adding ``add_bytes`` to Tier-2 will not exceed ``nvme_budget``.

        Args:
            add_bytes: Incremental bytes to place in Tier-2.

        Raises:
            MemoryError: If adding ``add_bytes`` exceeds ``self.nvme_budget``.
        """
        if add_bytes <= 0 or self.nvme_budget is None:
            return
        cur = self.tier2_bytes()
        if cur + add_bytes > self.nvme_budget:
            raise MemoryError(
                f"Tier-2 NVMe budget exceeded: tier2_used={cur} + need={add_bytes} > nvme_budget={self.nvme_budget}"
            )

    def _cuda_available_vram(self) -> int | None:
        """Query free CUDA driver memory plus cached PyTorch allocator headroom.

        Returns:
            Estimated available CUDA VRAM in bytes, or ``None`` for non-CUDA backends.
        """
        if self.backend != Backend.CUDA:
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
        if self.backend == Backend.CUDA and nbytes > 0:
            try:
                dst = torch.empty(tensor.shape, dtype=tensor.dtype, device=Backend.CPU, pin_memory=True)
                dst.copy_(tensor.detach(), non_blocking=True)
                return dst, True
            except RuntimeError as exc:
                if not self._warned_pin_failure:
                    self._warned_pin_failure = True
                    logger.warning("Falling back to pageable Tier-1 host memory (pin_memory failed): %s", exc)
                return tensor.detach().to(Backend.CPU), False
        if self.backend == Backend.CPU:
            return tensor.detach().clone(), False
        return tensor.detach().to(Backend.CPU), False

    def _alloc_host_tensor(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """Allocate an uninitialized host buffer, pinned when running on CUDA.

        Args:
            shape: Tensor shape dimensions.
            dtype: Tensor scalar dtype.

        Returns:
            Host CPU tensor suitable for Tier-1 storage or DMA staging.
        """
        nbytes = self._shape_nbytes(shape, dtype)
        if self.backend == Backend.CUDA and nbytes > 0:
            try:
                return torch.empty(shape, dtype=dtype, device=Backend.CPU, pin_memory=True)
            except RuntimeError as exc:
                if not self._warned_pin_failure:
                    self._warned_pin_failure = True
                    logger.warning("Falling back to pageable host memory (pin_memory failed): %s", exc)
        return torch.empty(shape, dtype=dtype, device=Backend.CPU)

    @staticmethod
    def _copy_tensor_into(dst: torch.Tensor, src: torch.Tensor, max_chunk_bytes: int = 64 * 1024 * 1024) -> None:
        """Copy ``src`` (possibly mapped or device-resident) into ``dst`` in bounded row chunks.

        Args:
            dst: Destination tensor with the final shape and dtype.
            src: Source tensor with matching shape (may have a different dtype/device).
            max_chunk_bytes: Maximum approximate bytes copied per chunk.
        """
        if dst.numel() == 0:
            return
        if dst.ndim >= 1 and dst.shape[0] > 0 and tuple(src.shape) == tuple(dst.shape):
            total_bytes = max(ShardStore.nbytes(dst), ShardStore.nbytes(src))
            row_bytes = max(1, total_bytes // int(dst.shape[0]))
            rows_per_chunk = max(1, int(max_chunk_bytes // row_bytes))
            for start in range(0, int(dst.shape[0]), rows_per_chunk):
                end = min(int(dst.shape[0]), start + rows_per_chunk)
                dst[start:end].copy_(src[start:end])
            return
        dst.copy_(src)

    def _shares_tier2_storage(self, tensor: torch.Tensor, sid: int | None = None) -> bool:
        """Return whether ``tensor`` aliases a live Tier-2 mmap buffer.

        Args:
            tensor: Candidate tensor to check.
            sid: Optional specific Tier-2 shard ID to check against.

        Returns:
            ``True`` when ``tensor`` shares underlying storage with a Tier-2 entry.
        """
        if tensor.device.type != Backend.CPU or self.nbytes(tensor) == 0:
            return False
        try:
            ptr = tensor.untyped_storage().data_ptr()
        except Exception:
            return False
        if ptr == 0:
            return False
        entries = [self.tier2[sid]] if (sid is not None and sid in self.tier2) else list(self.tier2.values())
        for entry in entries:
            if entry.nbytes > 0 and entry.tensor is not None:
                try:
                    if entry.tensor.untyped_storage().data_ptr() == ptr:
                        return True
                except Exception:
                    continue
        return False

    def _create_tier2_entry(
        self,
        sid: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        fallocate: bool = False,
    ) -> Tier2Entry:
        """Create a Tier-2 cache file and map it as a CPU tensor.

        Args:
            sid: Shard identifier.
            shape: Tensor shape dimensions.
            dtype: Tensor scalar dtype.
            fallocate: Preallocate backing blocks via ``os.posix_fallocate`` when available.

        Returns:
            Newly created :class:`Tier2Entry` with mapped tensor.

        Raises:
            RuntimeError: If Tier-2 is not enabled.
        """
        if self.nvme_cache_dir is None:
            raise RuntimeError("Tier-2 NVMe cache directory is not configured")
        shape_t = tuple(int(d) for d in shape)
        nbytes = self._shape_nbytes(shape_t, dtype)
        path = self.nvme_cache_dir / f"tier2_s{sid}_{uuid.uuid4().hex[:12]}.bin"
        if nbytes == 0:
            return Tier2Entry(
                sid=sid,
                path=path,
                shape=shape_t,
                dtype=dtype,
                nbytes=0,
                tensor=torch.empty(shape_t, dtype=dtype, device=Backend.CPU),
            )
        fd: int | None = None
        fh: Any = None
        mm: mmap.mmap | None = None
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
            if fallocate and hasattr(os, "posix_fallocate"):
                os.posix_fallocate(fd, 0, nbytes)
            else:
                os.ftruncate(fd, nbytes)
            fh = os.fdopen(fd, "r+b")
            fd = None
            mm = mmap.mmap(fh.fileno(), nbytes)
            # On POSIX an mmap stays valid after closing the file descriptor; keeping
            # one fd per Tier-2 shard exhausts RLIMIT_NOFILE for large models with
            # hundreds of tensors. Retain the handle only on Windows.
            if os.name == "posix":
                fh.close()
                fh = None
            raw = torch.frombuffer(mm, dtype=torch.uint8, count=nbytes)
            tensor = raw.view(dtype).reshape(shape_t)
            return Tier2Entry(
                sid=sid,
                path=path,
                shape=shape_t,
                dtype=dtype,
                nbytes=nbytes,
                tensor=tensor,
                _mm=mm,
                _file=fh,
            )
        except Exception:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _discard_tier2_entry(self, sid: int, *, unlink: bool = True) -> None:
        """Remove and close a Tier-2 entry if present.

        Args:
            sid: Shard identifier.
            unlink: Remove the backing cache file when ``True``.
        """
        entry = self.tier2.pop(sid, None)
        if entry is not None:
            entry.close(unlink=unlink)

    def close(self) -> None:
        """Release all stored shards and close/unlink all Tier-2 cache mappings."""
        self.tier0.clear()
        self.tier1.clear()
        for sid in list(self.tier2.keys()):
            self._discard_tier2_entry(sid, unlink=True)

    def put_tier2(self, sid: int, tensor: torch.Tensor) -> None:
        """Store or replace ``sid`` directly in Tier-2 NVMe mmap storage.

        Args:
            sid: Destination shard identifier.
            tensor: Source tensor whose values are written into the mapped cache file.

        Raises:
            RuntimeError: If Tier-2 is not enabled.
            MemoryError: If ``nvme_budget`` would be exceeded.
        """
        if not self.tier2_enabled:
            raise RuntimeError("Tier-2 NVMe tier is not enabled")
        existing = self.tier2.get(sid)
        shape = tuple(int(d) for d in tensor.shape)
        if (
            existing is not None
            and self._shares_tier2_storage(tensor, sid=sid)
            and shape == existing.shape
            and tensor.dtype == existing.dtype
        ):
            return
        old_bytes = existing.nbytes if existing is not None else 0
        new_bytes = self.nbytes(tensor)
        self._check_tier2_budget(max(0, new_bytes - old_bytes))
        entry = self._create_tier2_entry(sid, shape, tensor.dtype, fallocate=True)
        assert entry.tensor is not None
        try:
            self._copy_tensor_into(entry.tensor, tensor.detach())
        except Exception:
            entry.close(unlink=True)
            raise
        del tensor
        self.tier0.pop(sid, None)
        self.tier1.pop(sid, None)
        self._discard_tier2_entry(sid)
        self.tier2[sid] = entry
        if self._on_tier_change is not None:
            self._on_tier_change(sid, MemoryTier.TIER2)

    def put_tier2_from_source(self, sid: int, shape: tuple[int, ...], dtype: torch.dtype, source: torch.Tensor) -> None:
        """Store a source tensor view into a freshly mapped Tier-2 file.

        Args:
            sid: Destination shard identifier.
            shape: Final tensor shape dimensions.
            dtype: Final target tensor dtype.
            source: Source tensor view (may be read-only mmap-backed and/or a different dtype).
        """
        if not self.tier2_enabled:
            raise RuntimeError("Tier-2 NVMe tier is not enabled")
        old_bytes = self.tier2[sid].nbytes if sid in self.tier2 else 0
        new_bytes = self._shape_nbytes(shape, dtype)
        self._check_tier2_budget(max(0, new_bytes - old_bytes))
        entry = self._create_tier2_entry(sid, shape, dtype, fallocate=True)
        assert entry.tensor is not None
        try:
            if tuple(source.shape) != tuple(shape):
                source = source.reshape(shape)
            self._copy_tensor_into(entry.tensor, source.detach())
        except Exception:
            entry.close(unlink=True)
            raise
        self.tier0.pop(sid, None)
        self.tier1.pop(sid, None)
        self._discard_tier2_entry(sid)
        self.tier2[sid] = entry
        if self._on_tier_change is not None:
            self._on_tier_change(sid, MemoryTier.TIER2)

    def alloc_tier2(self, sid: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """Allocate an uninitialized sparse shard directly in Tier-2 NVMe storage.

        Args:
            sid: Destination shard identifier.
            shape: Tensor shape dimensions.
            dtype: Tensor scalar dtype.

        Returns:
            Mapped CPU tensor stored in Tier-2.

        Raises:
            RuntimeError: If Tier-2 is not enabled.
            MemoryError: If ``nvme_budget`` would be exceeded.
        """
        if not self.tier2_enabled:
            raise RuntimeError("Tier-2 NVMe tier is not enabled")
        old_bytes = self.tier2[sid].nbytes if sid in self.tier2 else 0
        new_bytes = self._shape_nbytes(shape, dtype)
        self._check_tier2_budget(max(0, new_bytes - old_bytes))
        entry = self._create_tier2_entry(sid, shape, dtype, fallocate=False)
        assert entry.tensor is not None
        self.tier0.pop(sid, None)
        self.tier1.pop(sid, None)
        self._discard_tier2_entry(sid)
        self.tier2[sid] = entry
        if self._on_tier_change is not None:
            self._on_tier_change(sid, MemoryTier.TIER2)
        self.direct_tier2_allocs += 1
        return entry.tensor

    def _spill_lru_tier1_to_tier2(self, protect: set[int]) -> int:
        """Spill the least-recently-used Tier-1 shard to Tier-2 mmap storage.

        Args:
            protect: Shard IDs pinned against spilling.

        Returns:
            Number of Tier-1 bytes freed, or ``0`` if no victim exists.
        """
        victim: int | None = None
        for cand_sid, cand_t in self.tier1.items():
            if cand_sid not in protect and self.nbytes(cand_t) > 0:
                victim = cand_sid
                break
        if victim is None:
            return 0
        victim_t = self.tier1[victim]
        victim_bytes = self.nbytes(victim_t)
        self.put_tier2(victim, victim_t)
        self.tier1.pop(victim, None)
        self.tier1_to_tier2_bytes += victim_bytes
        self.tier2_spills += 1
        return victim_bytes

    def promote_tier2_to_tier1(
        self,
        sid: int,
        *,
        protect: set[int] | None = None,
        count_prefetch: bool = False,
    ) -> int:
        """Copy a Tier-2 mmap shard into Tier-1 host memory, freeing its cache file.

        Args:
            sid: Tier-2 shard identifier to promote.
            protect: Optional shard IDs pinned against Tier-1 spill during room making.
            count_prefetch: Record asynchronous read-ahead counters when ``True``.

        Returns:
            Number of bytes promoted, or ``0`` when no promotion occurred.
        """
        entry = self.tier2.get(sid)
        if entry is None or not self.tier1_enabled:
            return 0
        nbytes = entry.nbytes
        if not self.fits_in_tier1(nbytes):
            return 0
        src = entry.tensor
        if src is None:
            return 0
        shape = entry.shape
        dtype = entry.dtype
        prot = (protect or set()) | {sid}
        host = self._alloc_host_tensor(shape, dtype)
        self._copy_tensor_into(host, src)
        del src
        # Reclaim sid's Tier-2 nvme_budget before spilling Tier-1 victims to Tier-2.
        self._discard_tier2_entry(sid, unlink=True)
        try:
            self._make_ram_room(nbytes, protect=prot)
        except Exception:
            self.put_tier2(sid, host)
            raise
        self.tier0.pop(sid, None)
        self.tier1[sid] = host
        self.tier1.move_to_end(sid)
        if self._on_tier_change is not None:
            self._on_tier_change(sid, MemoryTier.TIER1)
        self.tier2_to_tier1_bytes += nbytes
        self.tier2_promotions += 1
        if count_prefetch:
            self.tier2_prefetches += 1
            self.tier2_prefetch_bytes += nbytes
        return nbytes

    def evict_one_lru(
        self,
        *,
        protect: set[int] | None = None,
        sync_and_clear: bool = True,
    ) -> TierMoveStats:
        """Evict the least-recently-used non-empty, unprotected Tier-0 shard to Tier-1 or Tier-2.

        Args:
            protect: Optional set of shard IDs pinned against eviction.
            sync_and_clear: Synchronize and flush allocator cache immediately when ``True``.

        Returns:
            :class:`TierMoveStats` describing the single eviction (all zeros if none possible).
        """
        if not self.tier1_enabled and not self.tier2_enabled:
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
        evicted_t1_bytes = 0
        evicted_t2_bytes = 0
        if self.tier1_enabled and self.fits_in_tier1(victim_bytes):
            self._make_ram_room(victim_bytes, protect=prot | {victim})
            cpu_t, _ = self._to_tier1_tensor(t)
            self.tier0.pop(victim, None)
            self._discard_tier2_entry(victim)
            self.tier1[victim] = cpu_t
            self.tier1.move_to_end(victim)
            if self._on_tier_change is not None:
                self._on_tier_change(victim, MemoryTier.TIER1)
            self.evictions += 1
            self.tier0_to_tier1_bytes += victim_bytes
            evicted_t1_bytes = victim_bytes
        elif self.tier2_enabled:
            if not self.fits_in_tier2(victim_bytes):
                raise MemoryError(
                    f"Tier-2 NVMe budget exceeded: tier2_used={self.tier2_bytes()} + need={victim_bytes} > "
                    f"nvme_budget={self.nvme_budget}"
                )
            self.put_tier2(victim, t)
            self.evictions += 1
            self.tier0_to_tier2_bytes += victim_bytes
            self.tier2_spills += 1
            evicted_t2_bytes = victim_bytes
        else:
            self._check_ram_budget(victim_bytes)
            return TierMoveStats()
        del t
        if sync_and_clear:
            self._sync_fn()
            self._empty_cache_fn()
        return TierMoveStats(
            evictions=1,
            evicted_bytes=evicted_t1_bytes,
            evicted_to_tier2_bytes=evicted_t2_bytes,
        )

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
        if not self.host_tier_enabled or self.vram_budget is None:
            return TierMoveStats()
        prot = protect or set()
        used = self.tier0_bytes()
        total = TierMoveStats()

        while True:
            over_budget = used + need_bytes > self.vram_budget
            cuda_short = False
            if not over_budget and not self.explicit_vram_budget and need_bytes > 0 and self.backend == Backend.CUDA:
                avail = self._cuda_available_vram()
                if avail is not None and avail < need_bytes:
                    cuda_short = True
            if not over_budget and not cuda_short:
                break
            step = self.evict_one_lru(protect=prot, sync_and_clear=False)
            if step.evictions == 0:
                break
            used = max(0, used - step.evicted_bytes - step.evicted_to_tier2_bytes)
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
        """Ensure shard ``sid`` is ready for compute (promoting from Tier-1/Tier-2 if it fits).

        Args:
            sid: Shard identifier to access.
            protect: Optional set of shard IDs pinned against eviction during promotion.
            allow_tier1_fallback: When ``True``, oversized shards that exceed ``vram_budget``
                remain in Tier-1/Tier-2 host memory for CPU execution instead of failing.

        Returns:
            Tuple of ``(tensor, movement_stats)``.

        Raises:
            KeyError: If ``sid`` is not present in any tier.
        """
        if sid in self.tier0:
            self.tier0.move_to_end(sid)
            return self.tier0[sid], TierMoveStats()
        if sid in self.tier2:
            entry = self.tier2[sid]
            if entry.tensor is None:
                raise KeyError(sid)
            mapped = entry.tensor
            nbytes = entry.nbytes
            if allow_tier1_fallback and not self.fits_in_tier0(nbytes):
                return mapped, TierMoveStats()
            prot = (protect or set()) | {sid}
            stats = self.evict_for_budget(nbytes, protect=prot)
            dev = self._target_device_fn(entry.dtype)
            while True:
                try:
                    if dev.type == Backend.CPU:
                        if self.backend == Backend.CPU:
                            dev_t = mapped.detach().clone()
                        else:
                            dev_t = self._alloc_host_tensor(entry.shape, entry.dtype)
                            self._copy_tensor_into(dev_t, mapped)
                    else:
                        stage = self._alloc_host_tensor(entry.shape, entry.dtype)
                        self._copy_tensor_into(stage, mapped)
                        is_pinned = self._is_tensor_pinned(stage)
                        dev_t = stage.to(device=dev, non_blocking=(dev.type == Backend.CUDA and is_pinned))
                        del stage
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
                            return mapped, stats
                        raise
                    self.oom_retries += 1
            del mapped
            self._discard_tier2_entry(sid, unlink=True)
            self.tier0[sid] = dev_t
            self.tier0.move_to_end(sid)
            if self._on_tier_change is not None:
                self._on_tier_change(sid, MemoryTier.TIER0)
            self.promotions += 1
            self.tier2_to_tier0_bytes += nbytes
            self.tier2_promotions += 1
            return dev_t, stats + TierMoveStats(promotions=1, promoted_from_tier2_bytes=nbytes)
        if sid not in self.tier1:
            raise KeyError(sid)

        cpu_t = self.tier1[sid]
        nbytes = self.nbytes(cpu_t)
        if allow_tier1_fallback and not self.fits_in_tier0(nbytes):
            self.tier1.move_to_end(sid)
            return cpu_t, TierMoveStats()

        prot = (protect or set()) | {sid}
        stats = self.evict_for_budget(nbytes, protect=prot)
        dev = self._target_device_fn(cpu_t.dtype)

        while True:
            try:
                if dev.type == Backend.CPU and self.backend == Backend.CPU:
                    dev_t = cpu_t.detach().clone()
                else:
                    is_pinned = self._is_tensor_pinned(cpu_t)
                    dev_t = cpu_t.to(device=dev, non_blocking=(dev.type == Backend.CUDA and is_pinned))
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
            self._on_tier_change(sid, MemoryTier.TIER0)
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
            allow_tier1_fallback: Allow oversized shards to execute directly from host tiers.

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
        target_dev = self._target_device_fn(tensor.dtype)
        new_bytes = self.nbytes(tensor)
        old_bytes = self.nbytes(self.tier0[sid]) if sid in self.tier0 else 0
        delta_bytes = max(0, new_bytes - old_bytes)
        prot = (protect or set()) | {sid}
        stats = self.evict_for_budget(delta_bytes, protect=prot)
        if tensor.device != target_dev:
            while True:
                try:
                    is_pinned = tensor.device.type == Backend.CPU and self._is_tensor_pinned(tensor)
                    tensor = tensor.to(
                        device=target_dev,
                        non_blocking=(target_dev.type == Backend.CUDA and is_pinned),
                    )
                    break
                except Exception as exc:
                    if not self.host_tier_enabled or not _is_oom_error(exc):
                        raise
                    self._sync_fn()
                    self._empty_cache_fn()
                    extra = self.evict_one_lru(protect=prot, sync_and_clear=True)
                    stats = stats + extra
                    if extra.evictions == 0:
                        raise
                    self.oom_retries += 1
        self.tier1.pop(sid, None)
        self._discard_tier2_entry(sid)
        self.tier0[sid] = tensor
        self.tier0.move_to_end(sid)
        if self._on_tier_change is not None:
            self._on_tier_change(sid, MemoryTier.TIER0)
        return stats

    def put_tier1(
        self,
        sid: int,
        tensor: torch.Tensor,
        *,
        count_direct: bool = False,
        detach_staging: bool = False,
    ) -> None:
        """Store or replace ``sid`` directly in Tier-1 host RAM (pinned on CUDA).

        Args:
            sid: Destination shard identifier.
            tensor: Materialized tensor shard.
            count_direct: Increment ``direct_tier1_allocs`` counter when ``True``.
            detach_staging: Clone CPU tensors backed by native staging pool leases into
                tightly-sized regular/pinned storage so shards never pin staging blocks.
        """
        new_bytes = self.nbytes(tensor)
        if self.tier2_enabled and not self.fits_in_tier1(new_bytes):
            self.put_tier2(sid, tensor)
            return
        old_tier1_bytes = self.nbytes(self.tier1[sid]) if sid in self.tier1 else 0
        self._make_ram_room(max(0, new_bytes - old_tier1_bytes))
        shares_t2 = (sid in self.tier2) or self._shares_tier2_storage(tensor)
        if shares_t2:
            host = self._alloc_host_tensor(tuple(int(d) for d in tensor.shape), tensor.dtype)
            self._copy_tensor_into(host, tensor.detach())
            cpu_t = host
        elif tensor.device.type == Backend.CPU:
            oversized = new_bytes > 0 and tensor.untyped_storage().nbytes() > new_bytes
            must_clone = detach_staging or oversized
            if self.backend == Backend.CUDA and new_bytes > 0:
                if not must_clone and self._is_tensor_pinned(tensor):
                    cpu_t = tensor.detach()
                else:
                    try:
                        dst = torch.empty(tensor.shape, dtype=tensor.dtype, device=Backend.CPU, pin_memory=True)
                        dst.copy_(tensor.detach())
                        cpu_t = dst
                    except RuntimeError as exc:
                        if not self._warned_pin_failure:
                            self._warned_pin_failure = True
                            logger.warning("Falling back to pageable Tier-1 host memory (pin_memory failed): %s", exc)
                        cpu_t = tensor.detach().clone() if must_clone else tensor.detach()
            else:
                cpu_t = tensor.detach().clone() if (must_clone and new_bytes > 0) else tensor.detach()
        else:
            cpu_t, _ = self._to_tier1_tensor(tensor)
            if self.backend == Backend.CUDA:
                self._sync_fn()
        del tensor
        self.tier0.pop(sid, None)
        self._discard_tier2_entry(sid)
        self.tier1[sid] = cpu_t
        self.tier1.move_to_end(sid)
        if self._on_tier_change is not None:
            self._on_tier_change(sid, MemoryTier.TIER1)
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
            Newly allocated CPU (pinned on CUDA) tensor stored in ``tier1`` (or Tier-2
            when the shard exceeds ``ram_budget`` and NVMe spill is enabled).
        """
        need_bytes = self._shape_nbytes(shape, dtype)
        if self.tier2_enabled and not self.fits_in_tier1(need_bytes):
            return self.alloc_tier2(sid, shape, dtype)
        old_tier1_bytes = self.nbytes(self.tier1[sid]) if sid in self.tier1 else 0
        self._make_ram_room(max(0, need_bytes - old_tier1_bytes))

        if self.backend == Backend.CUDA and need_bytes > 0:
            try:
                t = torch.empty(shape, dtype=dtype, device=Backend.CPU, pin_memory=True)
            except RuntimeError as exc:
                if not self._warned_pin_failure:
                    self._warned_pin_failure = True
                    logger.warning("Falling back to pageable Tier-1 host memory (pin_memory failed): %s", exc)
                t = torch.empty(shape, dtype=dtype, device=Backend.CPU)
        else:
            t = torch.empty(shape, dtype=dtype, device=Backend.CPU)

        self.tier0.pop(sid, None)
        self._discard_tier2_entry(sid)
        self.tier1[sid] = t
        self.tier1.move_to_end(sid)
        if self._on_tier_change is not None:
            self._on_tier_change(sid, MemoryTier.TIER1)
        self.direct_tier1_allocs += 1
        return t

    def discard(self, sid: int) -> int | None:
        """Discard shard ``sid`` from any tier, immediately closing any Tier-2 mapping.

        Args:
            sid: Shard identifier.

        Returns:
            Discarded shard byte footprint, or ``None`` if absent.
        """
        t = self.tier0.pop(sid, None)
        if t is not None:
            return self.nbytes(t)
        t = self.tier1.pop(sid, None)
        if t is not None:
            return self.nbytes(t)
        entry = self.tier2.pop(sid, None)
        if entry is not None:
            nbytes = entry.nbytes
            entry.close(unlink=True)
            return nbytes
        return None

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
        t = self.tier1.pop(sid, None)
        if t is not None:
            return t
        entry = self.tier2.pop(sid, None)
        if entry is not None:
            t = entry.tensor
            entry.tensor = None
            if entry._file is not None:
                try:
                    entry._file.close()
                except Exception:
                    pass
                entry._file = None
            try:
                entry.path.unlink(missing_ok=True)
            except OSError:
                pass
            return t
        return None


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
        nvme_cache_dir: str | Path | None = None,
        nvme_budget: int | None = None,
        wire_compress: WireCompression | str | None = None,
        wire_dtype: WireDtype | str | None = None,
        staging_pool_bytes: int | str | None = None,
        advertise_host: str | None = None,
        advertise_port: int | None = None,
        p2p_chunk_bytes: int | None = None,
        p2p_timeout_s: float | None = None,
        p2p_algo: P2PAlgorithm | str | None = None,
        allowed_load_roots: Sequence[str | Path] | None = None,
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
            nvme_cache_dir: Optional NVMe cache directory enabling Tier-2 mmap spill.
            nvme_budget: Optional Tier-2 NVMe capacity cap in bytes.
            wire_compress: Optional response compression mode (defaults to env/off).
            wire_dtype: Optional response wire dtype casting mode (defaults to env/off).
            staging_pool_bytes: Optional native staging buffer pool budget override.
            advertise_host: Optional peer-reachable advertised host for P2P mesh links.
            advertise_port: Optional peer-reachable advertised port for P2P mesh links.
            p2p_chunk_bytes: Optional streaming chunk size for P2P transfers.
            p2p_timeout_s: Optional per-chunk peer timeout in seconds.
            p2p_algo: Optional collective algorithm override (``"ring"`` or ``"tree"``).
            allowed_load_roots: Optional sequence of root directories permitted for
                ``LOAD_SHARDS`` safetensors files.
        """
        self.name: str = name
        self.device: torch.device = device
        self.backend: Backend = Backend(device.type)
        self.advertise_host: str | None = advertise_host
        self.advertise_port: int | None = advertise_port
        self.wire_compress: WireCompression = transport.resolve_wire_compression(wire_compress)
        self.wire_dtype: WireDtype = transport.resolve_wire_dtype(wire_dtype)
        self.wire_compress_min_bytes: int = transport.resolve_wire_compress_min_bytes()
        if self.wire_compress != WireCompression.OFF or self.wire_dtype != WireDtype.OFF:
            transport.require_native_feature("wire compression/wire dtype")
        if staging_pool_bytes is not None:
            transport.configure_staging_pool(staging_pool_bytes)
        self.peer_table: p2p.PeerTable = p2p.PeerTable(
            self,
            chunk_bytes=p2p_chunk_bytes,
            timeout_s=p2p_timeout_s,
            algo=p2p_algo,
            compression=self.wire_compress,
        )
        self._p2p_futures: dict[str, p2p.P2PJobFuture] = {}
        self._p2p_futures_lock: threading.RLock = threading.RLock()
        self._p2p_futures_cond: threading.Condition = threading.Condition(self._p2p_futures_lock)
        self._p2p_active_threads: set[threading.Thread] = set()
        self._p2p_scratch_counter: int = 0
        self._p2p_scratch_sids: set[int] = set()
        self.default_lease_ttl_s: float = max(0.05, float(default_lease_ttl_s))
        self.reap_interval_s: float = max(0.02, float(reap_interval_s))
        self.allowed_load_roots: tuple[Path, ...] | None = (
            tuple(Path(r).expanduser().resolve() for r in allowed_load_roots)
            if allowed_load_roots is not None
            else None
        )
        self._hf_file_cache: dict[tuple[str, str | None, str, bool], Path] = {}

        if self.backend == Backend.CUDA:
            _, total_vram = torch.cuda.mem_get_info(self.device)
            device_name = torch.cuda.get_device_name(self.device)
        elif self.backend == Backend.MPS:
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
            nvme_cache_dir=nvme_cache_dir,
            nvme_budget=nvme_budget,
        )
        self.shards: ShardStore = self.store
        self.sessions: dict[str, SessionLease] = {}
        self.reaped_sessions: int = 0
        self.reaped_shards: int = 0
        self.reaped_bytes: int = 0
        self.lock: threading.RLock = threading.RLock()
        self._conn_tls: threading.local = threading.local()
        self._stop_event: threading.Event = threading.Event()
        self._reaper_wakeup: threading.Event = threading.Event()
        self._prefetch_queue: deque[int] = deque()
        self._prefetch_queued_set: set[int] = set()
        self._prefetch_cond: threading.Condition = threading.Condition()
        self._prefetch_thread: threading.Thread | None = None
        self._reaper_thread: threading.Thread = threading.Thread(
            target=self._reaper_loop,
            name=f"densor-reaper-{name}",
            daemon=True,
        )
        self._reaper_thread.start()
        if self.store.tier2_enabled:
            self._prefetch_thread = threading.Thread(
                target=self._prefetch_loop,
                name=f"densor-prefetch-{name}",
                daemon=True,
            )
            self._prefetch_thread.start()

    def wire_capabilities(self) -> dict[str, list[str]]:
        """Return negotiated wire extensions enabled on this worker.

        Returns:
            Dictionary with ``compression`` and ``wire_dtypes`` capability lists.
        """
        return {
            "compression": [self.wire_compress.value] if self.wire_compress != WireCompression.OFF else [],
            "wire_dtypes": [self.wire_dtype.value] if self.wire_dtype != WireDtype.OFF else [],
        }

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

    def _on_shard_tier_change_locked(self, sid: int, tier: MemoryTier) -> None:
        """Synchronize ``shard_meta`` and legacy override sets when ``ShardStore`` moves ``sid``.

        Args:
            sid: Shard identifier whose tier changed.
            tier: New tier label (``MemoryTier.TIER0``, ``TIER1``, or ``TIER2``).
        """
        if tier != MemoryTier.TIER1:
            self.tier1_shards.discard(sid)
        if sid in self.shard_meta:
            self.shard_meta[sid]["tier"] = tier

    def _prefetch_loop(self) -> None:
        """Background worker thread promoting queued Tier-2 shard IDs into Tier-1 RAM."""
        while not self._stop_event.is_set():
            sid: int | None = None
            with self._prefetch_cond:
                while not self._prefetch_queue and not self._stop_event.is_set():
                    self._prefetch_cond.wait(timeout=0.2)
                if self._stop_event.is_set():
                    break
                if self._prefetch_queue:
                    sid = self._prefetch_queue.popleft()
                    self._prefetch_queued_set.discard(sid)
            if sid is None:
                continue
            try:
                with self.lock:
                    self.store.promote_tier2_to_tier1(sid, count_prefetch=True)
            except Exception as exc:
                logger.warning("Worker %s prefetch failed for shard %d: %s", self.name, sid, exc)

    def prefetch_shards(self, shard_ids: Sequence[int]) -> int:
        """Enqueue Tier-2 shard IDs for asynchronous read-ahead into Tier-1 RAM.

        Args:
            shard_ids: Shard identifiers to prefetch.

        Returns:
            Number of shard IDs queued for read-ahead.
        """
        max_queue_len = 512
        with self.lock:
            if not self.store.tier1_enabled:
                return 0
            with self._prefetch_cond:
                queued_bytes = sum(
                    self.store.tier2[q_sid].nbytes
                    for q_sid in self._prefetch_queue
                    if q_sid in self.store.tier2
                )
                added = 0
                for raw_sid in shard_ids:
                    sid = int(raw_sid)
                    entry = self.store.tier2.get(sid)
                    if entry is None or sid in self._prefetch_queued_set:
                        continue
                    if not self.store.fits_in_tier1(entry.nbytes):
                        continue
                    if len(self._prefetch_queue) >= max_queue_len:
                        break
                    if (
                        self.store.ram_budget is not None
                        and queued_bytes + entry.nbytes > self.store.ram_budget
                    ):
                        continue
                    self._prefetch_queue.append(sid)
                    self._prefetch_queued_set.add(sid)
                    queued_bytes += entry.nbytes
                    added += 1
                if added > 0:
                    self._prefetch_cond.notify_all()
                return added

    def close(self) -> None:
        """Stop background reaper/prefetch threads and release Tier-2 mappings."""
        self._stop_event.set()
        self._reaper_wakeup.set()
        with self._prefetch_cond:
            self._prefetch_cond.notify_all()
        if self._reaper_thread.is_alive() and threading.current_thread() is not self._reaper_thread:
            self._reaper_thread.join(timeout=1.0)
        if (
            self._prefetch_thread is not None
            and self._prefetch_thread.is_alive()
            and threading.current_thread() is not self._prefetch_thread
        ):
            self._prefetch_thread.join(timeout=1.0)
        p2p.abort_all_p2p_jobs(self, "worker closing")
        self.peer_table.close_all()
        p2p.join_p2p_jobs(self, timeout_s=2.0)
        with self.lock:
            self.store.close()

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
            if self._shard_tier(sid) == MemoryTier.TIER0
        )

    def _evict_to_tier1_locked(self, sid: int) -> None:
        """Spill a specific Tier-0 shard ``sid`` to Tier-1 host CPU memory or Tier-2 NVMe.

        Args:
            sid: Shard identifier to evict.
        """
        t = self.store.tier0[sid]
        nbytes = self._nbytes(t)
        if self.store.tier1_enabled and self.store.fits_in_tier1(nbytes):
            self.store._make_ram_room(nbytes, protect={sid})
            cpu_t, _ = self.store._to_tier1_tensor(t)
            self.store.tier0.pop(sid, None)
            self.store._discard_tier2_entry(sid)
            self.store.tier1[sid] = cpu_t
            self.store.tier1.move_to_end(sid)
            self._on_shard_tier_change_locked(sid, MemoryTier.TIER1)
            self.store.evictions += 1
            self.store.tier0_to_tier1_bytes += nbytes
            del t
            self._sync_device()
            return
        if self.store.tier2_enabled:
            if not self.store.fits_in_tier2(nbytes):
                raise MemoryError(
                    f"Tier-2 NVMe budget exceeded: tier2_used={self.store.tier2_bytes()} + need={nbytes} > "
                    f"nvme_budget={self.store.nvme_budget}"
                )
            self.store.put_tier2(sid, t)
            self.store.evictions += 1
            self.store.tier0_to_tier2_bytes += nbytes
            self.store.tier2_spills += 1
            del t
            self._sync_device()
            return
        self.store._check_ram_budget(nbytes)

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
                if not self.store.host_tier_enabled or not _is_oom_error(exc):
                    raise
                self._sync_device()
                self._empty_cache()
                extra = self.store.evict_one_lru(protect=protect, sync_and_clear=True)
                stats = stats + extra
                if extra.evictions == 0:
                    raise
                self.store.oom_retries += 1

    def _is_host_tier_locked(self, sid: int) -> bool:
        """Return whether ``sid`` currently resides in a host-backed tier (Tier-1/Tier-2).

        Args:
            sid: Shard identifier.

        Returns:
            ``True`` if the shard is stored in Tier-1 RAM or Tier-2 NVMe mapping.
        """
        return sid in self.store.tier1 or sid in self.store.tier2

    def _choose_target_tier_locked(self, nbytes: int, requested: str | MemoryTier | None = None) -> MemoryTier:
        """Select the storage tier for an incoming shard of ``nbytes``.

        Args:
            nbytes: Shard byte footprint.
            requested: Optional explicit tier request from RPC metadata.

        Returns:
            Target :class:`MemoryTier`.
        """
        if requested is not None:
            req_tier = MemoryTier(str(requested))
            if req_tier == MemoryTier.TIER2:
                if not self.store.tier2_enabled:
                    raise ValueError("Tier-2 NVMe tier is not enabled on this worker")
                return MemoryTier.TIER2
            if req_tier == MemoryTier.TIER1:
                if self.store.tier1_enabled and self.store.fits_in_tier1(nbytes):
                    return MemoryTier.TIER1
                if self.store.tier2_enabled:
                    return MemoryTier.TIER2
                return MemoryTier.TIER1
            if req_tier == MemoryTier.TIER0:
                if self.store.fits_in_tier0(nbytes):
                    return MemoryTier.TIER0
                if self.store.tier1_enabled and self.store.fits_in_tier1(nbytes):
                    return MemoryTier.TIER1
                if self.store.tier2_enabled:
                    return MemoryTier.TIER2
                return MemoryTier.TIER1 if self.store.tier1_enabled else MemoryTier.TIER0
        if self.store.tier1_enabled and not self.store.fits_in_tier0(nbytes):
            if self.store.fits_in_tier1(nbytes):
                return MemoryTier.TIER1
            if self.store.tier2_enabled:
                return MemoryTier.TIER2
            return MemoryTier.TIER1
        if not self.store.tier1_enabled and not self.store.fits_in_tier0(nbytes) and self.store.tier2_enabled:
            return MemoryTier.TIER2
        return MemoryTier.TIER0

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
        force_tier2: bool = False,
    ) -> TierMoveStats:
        """Insert or replace a shard in Tier-0, Tier-1, or Tier-2 based on size and policy.

        Args:
            sid: Destination shard identifier.
            tensor: Materialized tensor shard.
            req: Optional originating RPC metadata dictionary.
            src_sid: Optional source shard ID whose metadata should be inherited.
            protect: Optional set of shard IDs protected from eviction.
            force_tier1: Place ``tensor`` in a host tier even if it fits in Tier-0.
            count_direct_tier1: Increment ``direct_tier1_allocs`` when placed in Tier-1.
            force_tier2: Place ``tensor`` directly in Tier-2 NVMe storage.

        Returns:
            :class:`TierMoveStats` describing any LRU evictions triggered.
        """
        nbytes = self._nbytes(tensor)
        explicit_tier = req.get("tier") if req else None
        if sid in self.store.tier2 and self.store._shares_tier2_storage(tensor, sid=sid):
            if explicit_tier not in (MemoryTier.TIER0, MemoryTier.TIER1):
                self._record_shard_meta(sid, self.store[sid], req, src_sid=src_sid, tier=MemoryTier.TIER2)
                return TierMoveStats()
        if force_tier2 or explicit_tier == MemoryTier.TIER2:
            if not self.store.tier2_enabled:
                if explicit_tier == MemoryTier.TIER2:
                    raise ValueError("Tier-2 NVMe tier is not enabled on this worker")
            else:
                self.store.put_tier2(sid, tensor)
                self._record_shard_meta(sid, self.store[sid], req, src_sid=src_sid, tier=MemoryTier.TIER2)
                return TierMoveStats()
        if force_tier1 or explicit_tier == MemoryTier.TIER1:
            computed = self._choose_target_tier_locked(nbytes, MemoryTier.TIER1)
            if computed == MemoryTier.TIER2:
                self.store.put_tier2(sid, tensor)
                self._record_shard_meta(sid, self.store[sid], req, src_sid=src_sid, tier=MemoryTier.TIER2)
            else:
                self.store.put_tier1(sid, tensor, count_direct=count_direct_tier1)
                self._record_shard_meta(sid, self.store[sid], req, src_sid=src_sid, tier=MemoryTier.TIER1)
            return TierMoveStats()
        target = self._choose_target_tier_locked(nbytes, explicit_tier)
        if target == MemoryTier.TIER2:
            self.store.put_tier2(sid, tensor)
            self._record_shard_meta(sid, self.store[sid], req, src_sid=src_sid, tier=MemoryTier.TIER2)
            return TierMoveStats()
        if target == MemoryTier.TIER1:
            self.store.put_tier1(sid, tensor, count_direct=count_direct_tier1)
            self._record_shard_meta(sid, self.store[sid], req, src_sid=src_sid, tier=MemoryTier.TIER1)
            return TierMoveStats()

        try:
            stats = self.store.put_tier0(sid, tensor, protect=protect)
            self._record_shard_meta(
                sid,
                self.store[sid],
                req,
                src_sid=src_sid,
                tier=MemoryTier.TIER0,
            )
            return stats
        except Exception as exc:
            if self.store.host_tier_enabled and _is_oom_error(exc):
                if self.store.tier1_enabled and self.store.fits_in_tier1(nbytes):
                    self.store.put_tier1(sid, tensor, count_direct=count_direct_tier1)
                    self._record_shard_meta(sid, self.store[sid], req, src_sid=src_sid, tier=MemoryTier.TIER1)
                elif self.store.tier2_enabled:
                    self.store.put_tier2(sid, tensor)
                    self._record_shard_meta(sid, self.store[sid], req, src_sid=src_sid, tier=MemoryTier.TIER2)
                else:
                    raise
                return TierMoveStats()
            raise

    def _shard_tier(self, sid: int) -> MemoryTier:
        """Determine the current memory tier label for ``sid``.

        Args:
            sid: Shard identifier.

        Returns:
            Current :class:`MemoryTier` residency label.
        """
        if sid in self.store.tier2:
            return MemoryTier.TIER2
        if self._is_host_tier_locked(sid) or sid in self.tier1_shards:
            return MemoryTier.TIER1
        meta_tier = self.shard_meta.get(sid, {}).get("tier")
        if meta_tier:
            return MemoryTier(str(meta_tier))
        return MemoryTier.TIER0

    def _infer_tier(self, tensor: torch.Tensor, req: dict[str, Any] | None = None) -> MemoryTier:
        """Infer initial memory tier from request metadata or tensor placement.

        Args:
            tensor: Tensor stored on the worker.
            req: Optional RPC request metadata dictionary.

        Returns:
            Inferred :class:`MemoryTier` value.
        """
        if req and req.get("tier") is not None:
            return MemoryTier(str(req["tier"]))
        if tensor.device.type in (Backend.CUDA, Backend.MPS):
            return MemoryTier.TIER0
        if self.backend in (Backend.CUDA, Backend.MPS) and tensor.device.type == Backend.CPU:
            return MemoryTier.TIER1
        return MemoryTier.TIER0

    def _record_shard_meta(
        self,
        sid: int,
        tensor: torch.Tensor,
        req: dict[str, Any] | None = None,
        *,
        src_sid: int | None = None,
        tier: MemoryTier | None = None,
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
            if sid in self._p2p_scratch_sids:
                continue
            meta = self.shard_meta.get(sid, {})
            nbytes = int(tensor.numel() * tensor.element_size())
            tier = meta.get("tier")
            if not tier:
                tier = self._shard_tier(sid)
                if tier == MemoryTier.TIER0:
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
                "status": SessionStatus.ACTIVE,
            }
        for sid, tensor in self.shards.items():
            if sid in self._p2p_scratch_sids:
                continue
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
                    "status": SessionStatus.UNTRACKED if session_id == SessionStatus.UNTRACKED else SessionStatus.ACTIVE,
                }
                by_session[session_id] = new_entry
                entry = new_entry
            if entry["owner_pid"] is None and meta.get("owner_pid") is not None:
                entry["owner_pid"] = meta.get("owner_pid")
            entry["num_shards"] += 1
            entry["bytes"] += int(tensor.numel() * tensor.element_size())
        return list(by_session.values())

    def p2p_read_flat_cpu(
        self,
        sid: int,
        view: dict[str, Any] | None,
        start: int,
        count: int,
    ) -> torch.Tensor:
        """Read a contiguous CPU slice from a stored shard under ``self.lock``.

        Args:
            sid: Source shard identifier.
            view: Optional shard-local view descriptor.
            start: Flat element start offset.
            count: Number of elements to read.

        Returns:
            Detached contiguous CPU tensor clone of length ``count``.

        Raises:
            ValueError: If the source view is non-contiguous or the range is out of bounds.
        """
        start_i = int(start)
        count_i = int(count)
        if start_i < 0 or count_i < 0:
            raise ValueError(f"Invalid P2P read range start={start_i}, count={count_i}")
        with self.lock:
            base = self.store[sid]
            if not base.is_contiguous():
                raise ValueError("P2P source shard storage must be contiguous")
            if view is not None:
                base = self._materialize_view(base, view)
            if not base.is_contiguous():
                raise ValueError("P2P source shard view must be contiguous")
            flat = base.reshape(-1)
            total = int(flat.numel())
            if start_i + count_i > total:
                raise ValueError(
                    f"P2P read range [{start_i}, {start_i + count_i}) out of bounds for {total} elements"
                )
            if count_i == 0:
                return torch.empty(0, dtype=flat.dtype, device=Backend.CPU)
            sub = flat[start_i : start_i + count_i].detach()
            if sub.device.type != Backend.CPU:
                return sub.to(device=Backend.CPU).contiguous()
            return sub.clone()

    def p2p_write_flat_cpu(
        self,
        sid: int,
        view: dict[str, Any] | None,
        start: int,
        chunk: torch.Tensor,
    ) -> None:
        """Write a CPU chunk into a stored shard slice under ``self.lock``.

        Args:
            sid: Destination shard identifier.
            view: Optional shard-local view descriptor.
            start: Flat element start offset.
            chunk: Source CPU chunk tensor.

        Raises:
            ValueError: If the destination storage is non-contiguous or range is out of bounds.
        """
        start_i = int(start)
        n = int(chunk.numel())
        if start_i < 0:
            raise ValueError(f"Invalid P2P write offset start={start_i}")
        with self.lock:
            base = self.store[sid]
            if not base.is_contiguous():
                raise ValueError("P2P destination shard storage must be contiguous")
            if view is not None:
                base = self._materialize_view(base, view)
            if not base.is_contiguous():
                raise ValueError("P2P destination shard storage must be contiguous")
            flat = base.reshape(-1)
            total = int(flat.numel())
            if start_i + n > total:
                raise ValueError(
                    f"P2P write range [{start_i}, {start_i + n}) out of bounds for {total} elements"
                )
            if n == 0:
                return
            sub = flat[start_i : start_i + n]
            cast = chunk.detach().to(device=sub.device, dtype=sub.dtype)
            sub.copy_(cast.reshape(-1))

    def _p2p_validate_existing_shard_locked(
        self,
        sid: int,
        shape: tuple[int, ...] | None,
        dtype: torch.dtype,
        req: dict[str, Any],
    ) -> None:
        """Validate that an already-present shard matches expected shape and dtype.

        Args:
            sid: Shard identifier present in ``self.store``.
            shape: Expected shape tuple, or ``None`` when shape checking is skipped.
            dtype: Expected scalar dtype.
            req: Originating RPC descriptor.

        Raises:
            ValueError: If the existing shard shape or dtype does not match.
        """
        existing = self.store[sid]
        if existing.dtype != dtype:
            raise ValueError(
                f"Existing P2P shard {sid} has dtype {dtype_to_name(existing.dtype)}, "
                f"expected {dtype_to_name(dtype)}"
            )
        if req.get("out_view") is None and shape is not None:
            existing_shape = tuple(int(d) for d in existing.shape)
            if existing_shape != tuple(int(d) for d in shape):
                raise ValueError(
                    f"Existing P2P shard {sid} has shape {existing_shape}, expected {shape}"
                )

    def p2p_validate_out_shard(
        self,
        req: dict[str, Any],
        sid: int | None,
        shape: tuple[int, ...] | None,
        dtype_name: str,
    ) -> None:
        """Validate an existing destination shard without allocating if absent.

        Args:
            req: Originating RPC descriptor.
            sid: Destination shard ID or ``None``.
            shape: Expected shape tuple, or ``None`` when unspecified.
            dtype_name: Expected dtype name.
        """
        if sid is None:
            return
        dtype = name_to_dtype(dtype_name)
        with self.lock:
            if int(sid) in self.store:
                self._p2p_validate_existing_shard_locked(int(sid), shape, dtype, req)

    def p2p_alloc_shard_locked(
        self,
        sid: int,
        shape: tuple[int, ...] | None,
        dtype_name: str,
        req: dict[str, Any],
    ) -> None:
        """Allocate a P2P destination shard if absent, validating existing shards.

        Args:
            sid: Target shard identifier.
            shape: Shard shape dimensions, or ``None`` if shard must already exist.
            dtype_name: Canonical dtype name.
            req: Originating RPC descriptor containing optional tier/session metadata.

        Raises:
            ValueError: If an existing shard mismatches or a missing shard lacks shape.
        """
        dtype = name_to_dtype(dtype_name)
        if sid in self.store:
            self._p2p_validate_existing_shard_locked(sid, shape, dtype, req)
            return
        if shape is None:
            raise ValueError(f"Cannot allocate missing P2P destination shard {sid} without out_shape")
        nbytes = 1
        for dim in shape:
            nbytes *= int(dim)
        nbytes *= torch.empty((), dtype=dtype).element_size()
        explicit_tier = req.get("tier")
        target = self._choose_target_tier_locked(nbytes, explicit_tier)
        if target == MemoryTier.TIER2 and self.store.tier2_enabled:
            tensor = self.store.alloc_tier2(sid, shape, dtype)
            tier = MemoryTier.TIER2
        elif target == MemoryTier.TIER1:
            tensor = self.store.alloc_tier1(sid, shape, dtype)
            tier = self._shard_tier(sid)
        else:
            self.store.evict_for_budget(nbytes, protect={sid})
            device = self._target_device(dtype)
            try:
                tensor, _ = self._run_with_oom_retry_locked(
                    lambda: torch.empty(shape, dtype=dtype, device=device),
                    protect={sid},
                )
                self.store.put_tier0(sid, tensor, protect={sid})
                tier = MemoryTier.TIER0
            except Exception as exc:
                if (self.store.host_tier_enabled or self.store.tier2_enabled) and _is_oom_error(exc):
                    tensor = self.store.alloc_tier1(sid, shape, dtype)
                    tier = self._shard_tier(sid)
                else:
                    raise
        self._record_shard_meta(sid, tensor, req, tier=tier)

    def p2p_ensure_out_shard(
        self,
        req: dict[str, Any],
        sid: int | None,
        shape: tuple[int, ...] | None,
        dtype_name: str,
    ) -> None:
        """Ensure a destination shard exists on the worker and matches shape/dtype.

        Args:
            req: Originating RPC descriptor.
            sid: Destination shard ID or ``None`` for an empty rank slice.
            shape: Destination shard shape, or ``None`` when unspecified.
            dtype_name: Destination dtype name.
        """
        if sid is None:
            return
        with self.lock:
            self.p2p_alloc_shard_locked(int(sid), shape, dtype_name, req)

    def p2p_alloc_scratch_locked(
        self,
        shape: tuple[int, ...],
        dtype_name: str,
        req: dict[str, Any],
    ) -> int:
        """Allocate an unregistered temporary scratch shard for collective accumulation.

        Args:
            shape: Scratch shard shape.
            dtype_name: Canonical dtype name.
            req: Originating RPC descriptor containing optional tier hints.

        Returns:
            Negative scratch shard identifier excluded from user telemetry.
        """
        self._p2p_scratch_counter -= 1
        sid = self._p2p_scratch_counter
        self._p2p_scratch_sids.add(sid)
        dtype = name_to_dtype(dtype_name)
        nbytes = 1
        for dim in shape:
            nbytes *= int(dim)
        nbytes *= torch.empty((), dtype=dtype).element_size()
        target = self._choose_target_tier_locked(nbytes, req.get("tier"))
        try:
            if target == MemoryTier.TIER2 and self.store.tier2_enabled:
                self.store.alloc_tier2(sid, shape, dtype)
            elif target == MemoryTier.TIER1:
                self.store.alloc_tier1(sid, shape, dtype)
            else:
                self.store.evict_for_budget(nbytes, protect={sid})
                device = self._target_device(dtype)
                try:
                    tensor, _ = self._run_with_oom_retry_locked(
                        lambda: torch.empty(shape, dtype=dtype, device=device),
                        protect={sid},
                    )
                    self.store.put_tier0(sid, tensor, protect={sid})
                except Exception as exc:
                    if (self.store.host_tier_enabled or self.store.tier2_enabled) and _is_oom_error(exc):
                        self.store.alloc_tier1(sid, shape, dtype)
                    else:
                        raise
        except Exception:
            self._p2p_scratch_sids.discard(sid)
            raise
        return sid

    def p2p_free_scratch_locked(self, sid: int) -> None:
        """Remove a temporary scratch shard and release its backing storage.

        Args:
            sid: Scratch shard identifier.
        """
        self._p2p_scratch_sids.discard(sid)
        try:
            self.store.remove(sid)
        except Exception:
            pass

    def _release_gpu_memory_locked(self) -> None:
        """Run Python GC, synchronize, and flush backend driver allocator caches."""
        gc.collect()
        self._sync_device()
        self._empty_cache()
        self._sync_device()

    def _remove_shard_locked(self, sid: int) -> int | None:
        """Discard ``sid`` from ``ShardStore``, metadata, and legacy Tier-1 tracking.

        Args:
            sid: Shard identifier to remove.

        Returns:
            Discarded shard byte footprint, or ``None`` if absent.
        """
        nbytes = self.store.discard(sid)
        self.shard_meta.pop(sid, None)
        self.tier1_shards.discard(sid)
        return nbytes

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
        p2p.abort_session_p2p_jobs(self, target_set)
        target_sids = [
            sid
            for sid in list(self.shards.keys())
            if self.shard_meta.get(sid, {}).get("session_id") is not None
            and str(self.shard_meta[sid]["session_id"]) in target_set
        ]
        freed_shards = 0
        freed_bytes = 0
        for sid in target_sids:
            nbytes = self._remove_shard_locked(sid)
            if nbytes is not None:
                freed_shards += 1
                freed_bytes += nbytes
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
        """Select the storage device for ``dtype`` (falling back to CPU for unsupported MPS dtypes).

        Args:
            dtype: Tensor scalar dtype to store.

        Returns:
            Target :class:`torch.device`.
        """
        # Apple MPS does not support float64 or FP8 compute/casts; store those shards on CPU.
        if self.backend == Backend.MPS and dtype in _MPS_UNSUPPORTED_DTYPES:
            return torch.device(Backend.CPU)
        return self.device

    def _sync_device(self) -> None:
        """Synchronize the worker's execution backend."""
        if self.backend == Backend.CUDA:
            torch.cuda.synchronize(self.device)
        elif self.backend == Backend.MPS:
            torch.mps.synchronize()

    def _empty_cache(self) -> None:
        """Release cached allocator memory back to the GPU driver."""
        if self.backend == Backend.CUDA:
            torch.cuda.empty_cache()
        elif self.backend == Backend.MPS:
            torch.mps.empty_cache()

    def _info(self) -> dict[str, Any]:
        """Collect comprehensive memory, tiering, session, and OS telemetry.

        Returns:
            Dictionary returned in response to ``INFO`` RPCs.
        """
        with self.lock:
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
            smi = _query_nvidia_smi()
            if smi:
                used_vram = smi["smi_used_bytes"]
                total_b = smi["smi_total_bytes"]
                util_gpu = smi["util_gpu"]
        elif self.backend == Backend.MPS:
            io = _query_ioreg_gpu()
            ioreg_in_use = io.get("ioreg_in_use", 0)
            ioreg_alloc = io.get("ioreg_alloc", 0)
            util_gpu = io.get("util_gpu", 0)

        host_ram_used, host_ram_total = _query_host_ram()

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
            "tier2_total": tier2_total,
            "tier2_used": tier2_used,
            "tier2_shards": tier2_shards,
            "tier2_enabled": tier2_enabled,
            "nvme_cache_dir": nvme_cache_dir,
            "nvme_budget": nvme_budget,
            "tier2_spills": tier2_spills,
            "tier2_promotions": tier2_promotions,
            "tier2_prefetches": tier2_prefetches,
            "tier2_prefetch_bytes": tier2_prefetch_bytes,
            "direct_tier2_allocs": direct_tier2_allocs,
            "vram_budget": vram_budget,
            "ram_budget": ram_budget,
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
            "pid": os.getpid(),
        }

    @staticmethod
    def _materialize_view(base: torch.Tensor, view_spec: dict[str, Any] | None) -> torch.Tensor:
        """Apply an optional shard-local shape/stride/offset view specification onto ``base``.

        Args:
            base: Contiguous or strided base shard tensor stored on the worker.
            view_spec: Optional dictionary containing ``shape``, optional ``stride``,
                and optional ``offset``.

        Returns:
            Tensor view (or ``base`` unchanged when ``view_spec`` is ``None``).
        """
        if not view_spec or view_spec.get("shape") is None:
            return base
        shape = tuple(int(d) for d in view_spec["shape"])
        stride = view_spec.get("stride")
        offset = int(view_spec.get("offset", 0))
        src = base if base.is_contiguous() else base.contiguous()
        if stride is None:
            if offset == 0:
                return src.reshape(shape)
            numel = 1
            for d in shape:
                numel *= d
            return src.reshape(-1)[offset : offset + numel].reshape(shape)
        return src.as_strided(shape, tuple(int(s) for s in stride), offset)

    @staticmethod
    def _unpack_payload_part(
        payload: bytes,
        offset: int,
        nbytes: int,
        shape: Sequence[int] | None,
        dtype_name: str | None,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, int]:
        """Unpack an optional tensor slice from a concatenated binary RPC payload.

        Args:
            payload: Raw binary RPC payload buffer.
            offset: Byte offset at which this slice begins.
            nbytes: Byte length of this slice (``0`` when absent).
            shape: Target tensor shape dimensions when present.
            dtype_name: Canonical wire dtype name when present.
            device: Target PyTorch device to move the unpacked tensor onto.

        Returns:
            Tuple of ``(tensor_or_none, next_offset)``.
        """
        if nbytes <= 0 or shape is None or dtype_name is None:
            return None, offset
        chunk = payload[offset : offset + nbytes]
        tensor = unpack_tensor(chunk, list(shape), dtype_name).to(device=device)
        return tensor, offset + nbytes

    def _ensure_many_locked(
        self,
        sids: Sequence[int],
        protect: set[int],
    ) -> TierMoveStats:
        """Ensure multiple shards are ready for compute while protecting all of them.

        Args:
            sids: Sequence of shard identifiers required by an operation.
            protect: Shard IDs pinned against mutual eviction.

        Returns:
            Aggregated :class:`TierMoveStats` across any evictions and promotions.
        """
        if not sids:
            return TierMoveStats()
        _, stats = self.store.ensure_many_in_vram(list(sids), protect=protect)
        return stats

    def _promote_with_view_locked(
        self,
        sid: int,
        view_spec: dict[str, Any] | None,
        protect: set[int],
    ) -> tuple[torch.Tensor, torch.Tensor, TierMoveStats]:
        """Promote shard ``sid`` into Tier-0 (when it fits) and apply an optional local view spec.

        Args:
            sid: Shard identifier to promote.
            view_spec: Optional shard-local view descriptor.
            protect: Set of shard IDs protected from eviction.

        Returns:
            Tuple of ``(materialized_tensor, base_shard_tensor, movement_stats)``.
        """
        base, stats = self._ensure_in_tier0_locked(sid, protect)
        return self._materialize_view(base, view_spec), base, stats

    def _store_and_resp_locked(
        self,
        out_id: int,
        out: torch.Tensor,
        req: dict[str, Any],
        *,
        src_sid: int | None,
        protect: set[int],
        stats: TierMoveStats,
        store_tensor: torch.Tensor | None = None,
        force_tier1: bool = False,
        count_direct_tier1: bool = False,
    ) -> tuple[dict[str, Any], bytes]:
        """Persist ``store_tensor`` (or ``out``) into ``out_id`` and build a standard OK header.

        Args:
            out_id: Destination shard identifier.
            out: Logical operation output tensor (used for response shape/dtype).
            req: Originating RPC request dictionary.
            src_sid: Optional source shard ID whose metadata is inherited.
            protect: Set of protected shard IDs during budget eviction.
            stats: Prior tier movement stats accumulated during input promotion.
            store_tensor: Optional explicit tensor to store instead of ``out``
                (used when mutating a base shard in place through a view).
            force_tier1: Place ``to_store`` in Tier-1 even if it fits in Tier-0.
            count_direct_tier1: Increment ``direct_tier1_allocs`` when placed in Tier-1.

        Returns:
            Tuple of ``(response_header_dict, b"")``.
        """
        to_store = store_tensor if store_tensor is not None else out
        total_stats = stats + self._store_shard_locked(
            out_id,
            to_store,
            req,
            src_sid=src_sid,
            protect=protect | {out_id},
            force_tier1=force_tier1,
            count_direct_tier1=count_direct_tier1,
        )
        resp: dict[str, Any] = {
            "ok": True,
            "shape": list(out.shape),
            "dtype": dtype_to_name(out.dtype),
            **total_stats.to_rpc_fields(),
        }
        return resp, b""

    def _write_result_to_out_locked(
        self,
        out_id: int,
        res: torch.Tensor,
        req: dict[str, Any],
        *,
        out_view: dict[str, Any] | None,
        src_sid: int | None,
        protect: set[int],
        stats: TierMoveStats,
        store_tensor: torch.Tensor | None = None,
        force_tier1: bool = False,
        count_direct_tier1: bool = False,
    ) -> tuple[dict[str, Any], bytes]:
        """Store ``res`` into ``out_id`` directly or through a non-overlapping ``out_view``.

        Args:
            out_id: Destination shard identifier.
            res: Computed result tensor for this shard.
            req: Originating RPC request dictionary.
            out_view: Optional shard-local view descriptor on ``out_id``.
            src_sid: Optional source shard ID whose metadata is inherited.
            protect: Set of protected shard IDs during budget eviction.
            stats: Accumulated tier movement stats.
            store_tensor: Optional explicit tensor to store when ``out_view is None``.
            force_tier1: Place result in Tier-1 even if it fits in Tier-0.
            count_direct_tier1: Increment ``direct_tier1_allocs`` when placed in Tier-1.

        Returns:
            Tuple of ``(response_header_dict, b"")``.

        Raises:
            KeyError: If ``out_view`` is provided for an unknown ``out_id``.
        """
        if out_view is None:
            return self._store_and_resp_locked(
                out_id,
                res,
                req,
                src_sid=src_sid,
                protect=protect,
                stats=stats,
                store_tensor=store_tensor,
                force_tier1=force_tier1,
                count_direct_tier1=count_direct_tier1,
            )
        if out_id not in self.shards:
            raise KeyError(f"out_view destination shard {out_id} not found")
        out_protect = protect | {out_id}
        if not force_tier1 and self._is_host_tier_locked(out_id) and self.store.fits_in_tier0(self._nbytes(self.shards[out_id])):
            _, promo_stats = self._ensure_in_tier0_locked(out_id, out_protect)
            stats = stats + promo_stats
        base_out = self.shards[out_id]
        dst = self._materialize_view(base_out, out_view)
        if dst.dtype in FP8_DTYPES and dst.device.type == Backend.CPU and res.device.type != Backend.CPU:
            res_cast = res.detach().to(device=dst.device).to(dtype=dst.dtype)
        else:
            res_cast = res.to(device=dst.device, dtype=dst.dtype)
        dst.copy_(res_cast)
        return self._store_and_resp_locked(
            out_id,
            res,
            req,
            src_sid=src_sid,
            protect=out_protect,
            stats=stats,
            store_tensor=base_out,
            force_tier1=(self._is_host_tier_locked(out_id)),
            count_direct_tier1=False,
        )

    def _exec_unary_op(
        self,
        op: UnaryOp,
        x: torch.Tensor,
        req: dict[str, Any],
        *,
        cpu_target: bool = False,
    ) -> torch.Tensor:
        """Execute a unary ATen kernel on ``x`` (in Tier-0 VRAM or CPU fallback).

        Args:
            op: Unary op name (such as ``"relu"``, ``"rsqrt"``, or ``"cast"``).
            x: Input shard tensor.
            req: RPC command dictionary with op parameters.
            cpu_target: Keep ``cast`` output on CPU when executing in Tier-1 CPU mode.

        Returns:
            Resulting tensor shard.

        Raises:
            ValueError: If ``op`` is unrecognized.
        """
        inplace = bool(req.get("inplace", False))
        if op == UnaryOp.RELU:
            return x.relu_() if inplace else torch.relu(x)
        if op == UnaryOp.NEG:
            return x.neg_() if inplace else torch.neg(x)
        if op == UnaryOp.ABS:
            return x.abs_() if inplace else torch.abs(x)
        if op == UnaryOp.EXP:
            return x.exp_() if inplace else torch.exp(x)
        if op == UnaryOp.LOG:
            return x.log_() if inplace else torch.log(x)
        if op == UnaryOp.SIN:
            return x.sin_() if inplace else torch.sin(x)
        if op == UnaryOp.COS:
            return x.cos_() if inplace else torch.cos(x)
        if op == UnaryOp.TANH:
            return x.tanh_() if inplace else torch.tanh(x)
        if op == UnaryOp.SIGMOID:
            return x.sigmoid_() if inplace else torch.sigmoid(x)
        if op == UnaryOp.SQRT:
            return x.sqrt_() if inplace else torch.sqrt(x)
        if op == UnaryOp.RSQRT:
            return x.rsqrt_() if inplace else torch.rsqrt(x)
        if op == UnaryOp.ISNEGINF:
            return torch.isneginf(x)
        if op == UnaryOp.TRIL:
            return torch.tril(x, diagonal=int(req.get("diagonal", 0)))
        if op == UnaryOp.TRIU:
            return torch.triu(x, diagonal=int(req.get("diagonal", 0)))
        if op == UnaryOp.GELU:
            return torch.nn.functional.gelu(x, approximate=req.get("approximate", "none"))
        if op == UnaryOp.SILU:
            return torch.ops.aten.silu_.default(x) if inplace else torch.nn.functional.silu(x)
        if op == UnaryOp.MUL_SCALAR:
            return x.mul_(req["scalar"]) if inplace else x * req["scalar"]
        if op == UnaryOp.ADD_SCALAR:
            return x.add_(req["scalar"], alpha=req.get("alpha", 1)) if inplace else x + req["scalar"] * req.get("alpha", 1)
        if op == UnaryOp.SUB_SCALAR:
            return x.sub_(req["scalar"], alpha=req.get("alpha", 1)) if inplace else x - req["scalar"] * req.get("alpha", 1)
        if op == UnaryOp.DIV_SCALAR:
            rounding_mode = req.get("rounding_mode")
            if rounding_mode is not None:
                return x.div_(req["scalar"], rounding_mode=rounding_mode) if inplace else torch.div(x, req["scalar"], rounding_mode=rounding_mode)
            return x.div_(req["scalar"]) if inplace else x / req["scalar"]
        if op == UnaryOp.POW_SCALAR:
            return torch.pow(x, req["scalar"])
        if op == UnaryOp.CLAMP:
            return x.clamp_(min=req.get("min"), max=req.get("max")) if inplace else torch.clamp(x, min=req.get("min"), max=req.get("max"))
        if op == UnaryOp.SIGN:
            return x.sign_() if inplace else torch.sign(x)
        if op == UnaryOp.SOFTPLUS:
            return torch.nn.functional.softplus(x, beta=req.get("beta", 1), threshold=req.get("threshold", 20))
        if op == UnaryOp.BITWISE_NOT:
            return x.bitwise_not_() if inplace else torch.bitwise_not(x)
        if op == UnaryOp.FLOOR_DIVIDE_SCALAR:
            return x.floor_divide_(req["scalar"]) if inplace else torch.ops.aten.floor_divide.Scalar(x, req["scalar"])
        if op == UnaryOp.REMAINDER_SCALAR:
            return x.remainder_(req["scalar"]) if inplace else torch.remainder(x, req["scalar"])
        if op == UnaryOp.BITWISE_AND_SCALAR:
            return x.bitwise_and_(req["scalar"]) if inplace else torch.bitwise_and(x, req["scalar"])
        if op == UnaryOp.BITWISE_OR_SCALAR:
            return x.bitwise_or_(req["scalar"]) if inplace else torch.bitwise_or(x, req["scalar"])
        if op == UnaryOp.BITWISE_XOR_SCALAR:
            return x.bitwise_xor_(req["scalar"]) if inplace else torch.bitwise_xor(x, req["scalar"])
        if op == UnaryOp.CAST:
            target_dt = name_to_dtype(req["dtype"])
            target_dev = torch.device(Backend.CPU) if cpu_target else self._target_device(target_dt)
            if target_dev.type == Backend.CPU and x.device.type != Backend.CPU:
                return x.to(device=target_dev).to(dtype=target_dt)
            return x.to(dtype=target_dt).to(device=target_dev)
        if op == UnaryOp.EQ_SCALAR:
            return torch.eq(x, req["scalar"])
        if op == UnaryOp.NE_SCALAR:
            return torch.ne(x, req["scalar"])
        if op == UnaryOp.LT_SCALAR:
            return torch.lt(x, req["scalar"])
        if op == UnaryOp.LE_SCALAR:
            return torch.le(x, req["scalar"])
        if op == UnaryOp.GT_SCALAR:
            return torch.gt(x, req["scalar"])
        if op == UnaryOp.GE_SCALAR:
            return torch.ge(x, req["scalar"])
        raise ValueError(f"Unknown UNARY op: {op}")

    @staticmethod
    def _exec_binary_op(
        op: BinaryOp,
        a: torch.Tensor,
        b: torch.Tensor,
        req: dict[str, Any],
    ) -> torch.Tensor:
        """Execute a binary ATen kernel on aligned tensors ``a`` and ``b``.

        Args:
            op: Binary op name (such as ``"add"``, ``"lerp_scalar"``, or ``"silu_backward"``).
            a: Left-hand operand tensor.
            b: Right-hand operand tensor on the same device as ``a``.
            req: RPC command dictionary containing ``inplace``, ``alpha``, ``weight``, or ``threshold``.

        Returns:
            Resulting tensor shard.

        Raises:
            ValueError: If ``op`` is unrecognized.
        """
        inplace = bool(req.get("inplace", False))
        alpha = req.get("alpha", 1)
        if op == BinaryOp.ADD:
            return a.add_(b, alpha=alpha) if inplace else torch.add(a, b, alpha=alpha)
        if op == BinaryOp.SUB:
            return a.sub_(b, alpha=alpha) if inplace else torch.sub(a, b, alpha=alpha)
        if op == BinaryOp.MUL:
            return a.mul_(b) if inplace else torch.mul(a, b)
        if op == BinaryOp.DIV:
            rounding_mode = req.get("rounding_mode")
            if rounding_mode is not None:
                return a.div_(b, rounding_mode=rounding_mode) if inplace else torch.div(a, b, rounding_mode=rounding_mode)
            return a.div_(b) if inplace else torch.div(a, b)
        if op == BinaryOp.FLOOR_DIVIDE:
            return a.floor_divide_(b) if inplace else torch.ops.aten.floor_divide.default(a, b)
        if op == BinaryOp.REMAINDER:
            return a.remainder_(b) if inplace else torch.remainder(a, b)
        if op == BinaryOp.BITWISE_AND:
            return a.bitwise_and_(b) if inplace else torch.bitwise_and(a, b)
        if op == BinaryOp.BITWISE_OR:
            return a.bitwise_or_(b) if inplace else torch.bitwise_or(a, b)
        if op == BinaryOp.BITWISE_XOR:
            return a.bitwise_xor_(b) if inplace else torch.bitwise_xor(a, b)
        if op == BinaryOp.MASKED_FILL_SCALAR:
            return a.masked_fill_(b, req["value"]) if inplace else torch.masked_fill(a, b, req["value"])
        if op == BinaryOp.LERP_SCALAR:
            weight = req["weight"]
            return a.lerp_(b, weight) if inplace else torch.lerp(a, b, weight)
        if op == BinaryOp.THRESHOLD_BACKWARD:
            return torch.ops.aten.threshold_backward.default(a, b, req.get("threshold", 0))
        if op == BinaryOp.SILU_BACKWARD:
            return torch.ops.aten.silu_backward.default(a, b)
        if op == BinaryOp.GELU_BACKWARD:
            return torch.ops.aten.gelu_backward.default(a, b, approximate=req.get("approximate", "none"))
        if op == BinaryOp.SIGMOID_BACKWARD:
            return torch.ops.aten.sigmoid_backward.default(a, b)
        if op == BinaryOp.TANH_BACKWARD:
            return torch.ops.aten.tanh_backward.default(a, b)
        if op == BinaryOp.EQ:
            return torch.eq(a, b)
        if op == BinaryOp.NE:
            return torch.ne(a, b)
        if op == BinaryOp.LT:
            return torch.lt(a, b)
        if op == BinaryOp.LE:
            return torch.le(a, b)
        if op == BinaryOp.GT:
            return torch.gt(a, b)
        if op == BinaryOp.GE:
            return torch.ge(a, b)
        raise ValueError(f"Unknown BINARY op: {op}")

    def _run_reduce_op(self, x: torch.Tensor, req: dict[str, Any]) -> torch.Tensor:
        """Execute a reduction kernel on a local tensor shard.

        Args:
            x: Local input tensor shard (already materialized).
            req: RPC request containing ``op``, ``dim``, ``keepdim``, and ``dtype``.

        Returns:
            Reduced tensor.

        Raises:
            ValueError: If ``req["op"]`` is not a supported reduction operation.
        """
        try:
            op = ReduceOp(req["op"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Unknown REDUCE op: {req.get('op')}") from exc
        dim = req.get("dim")
        keepdim = bool(req.get("keepdim", False))
        out_dtype = name_to_dtype(req["dtype"]) if req.get("dtype") else None
        if op == ReduceOp.SUM:
            x_op = x.detach().to(Backend.CPU) if (x.device.type == Backend.MPS and out_dtype == torch.float64) else x
            return torch.sum(x_op, dtype=out_dtype) if dim is None else torch.sum(x_op, dim=dim, keepdim=keepdim, dtype=out_dtype)
        if op == ReduceOp.MEAN:
            x_op = x.detach().to(Backend.CPU) if (x.device.type == Backend.MPS and out_dtype == torch.float64) else x
            return torch.mean(x_op, dtype=out_dtype) if dim is None else torch.mean(x_op, dim=dim, keepdim=keepdim, dtype=out_dtype)
        if op == ReduceOp.AMAX:
            return torch.amax(x, dim=dim, keepdim=keepdim) if dim is not None else torch.amax(x)
        if op == ReduceOp.AMIN:
            return torch.amin(x, dim=dim, keepdim=keepdim) if dim is not None else torch.amin(x)
        if op == ReduceOp.ALL:
            if dim is None:
                return torch.all(x)
            dim_arg = dim[0] if isinstance(dim, list) and len(dim) == 1 else tuple(dim) if isinstance(dim, list) else int(dim)
            return torch.all(x, dim=dim_arg, keepdim=keepdim)
        if op == ReduceOp.ANY:
            if dim is None:
                return torch.any(x)
            dim_arg = dim[0] if isinstance(dim, list) and len(dim) == 1 else tuple(dim) if isinstance(dim, list) else int(dim)
            return torch.any(x, dim=dim_arg, keepdim=keepdim)
        if op == ReduceOp.ARGMAX:
            dim_int = (int(dim[0]) if isinstance(dim, list) else int(dim)) if dim is not None else None
            return torch.argmax(x, dim=dim_int, keepdim=keepdim)
        if op == ReduceOp.ARGMIN:
            dim_int = (int(dim[0]) if isinstance(dim, list) else int(dim)) if dim is not None else None
            return torch.argmin(x, dim=dim_int, keepdim=keepdim)
        raise ValueError(f"Unknown REDUCE op: {op}")

    def _run_sdpa_bwd_math(
        self,
        grad_out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None,
        *,
        dropout_p: float,
        is_causal: bool,
        scale: float | None,
        enable_gqa: bool,
        need_q: bool,
        need_k: bool,
        need_v: bool,
        seed: int | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Compute SDPA gradients analytically without entering PyTorch's autograd engine.

        Using explicit tensor operations inside ``torch.no_grad()`` avoids re-entering
        PyTorch's C++ autograd engine on worker threads when running in-process tests.

        Args:
            grad_out: Upstream gradient tensor matching SDPA output shape.
            q: Query tensor.
            k: Key tensor.
            v: Value tensor.
            mask: Optional boolean or additive attention mask.
            dropout_p: Attention dropout probability.
            is_causal: Causal masking flag.
            scale: Optional attention scale factor.
            enable_gqa: Grouped-query attention flag.
            need_q: Whether to compute ``dq``.
            need_k: Whether to compute ``dk``.
            need_v: Whether to compute ``dv``.
            seed: Optional RNG seed matching forward dropout.

        Returns:
            Tuple of ``(dq, dk, dv)``.
        """
        with torch.no_grad():
            hq = int(q.shape[-3])
            hkv = int(k.shape[-3])
            rep = hq // hkv if (enable_gqa and hq != hkv) else 1
            k_use = k.repeat_interleave(rep, dim=-3) if rep > 1 else k
            v_use = v.repeat_interleave(rep, dim=-3) if rep > 1 else v

            scale_f = float(scale) if scale is not None else (1.0 / math.sqrt(float(q.shape[-1])))
            q_f = q.float()
            k_f = k_use.float()
            v_f = v_use.float()
            go_f = grad_out.float()

            scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale_f
            if is_causal:
                s_q = int(q.shape[-2])
                s_k = int(k.shape[-2])
                causal = torch.ones((s_q, s_k), dtype=torch.bool, device=q.device).tril(diagonal=0)
                scores = scores.masked_fill(~causal, float("-inf"))
            elif mask is not None:
                if mask.dtype == torch.bool:
                    scores = scores.masked_fill(~mask.to(device=q.device), float("-inf"))
                else:
                    scores = scores + mask.to(device=q.device, dtype=torch.float32)

            probs = torch.softmax(scores, dim=-1)
            drop_mask: torch.Tensor | None = None
            if dropout_p > 0.0:
                if seed is not None:
                    gen = torch.Generator(device=q.device if q.device.type != Backend.MPS else Backend.CPU)
                    gen.manual_seed(int(seed))
                    drop_mask = (torch.rand(probs.shape, generator=gen, device=gen.device, dtype=torch.float32) >= dropout_p).to(
                        device=q.device, dtype=torch.float32
                    )
                else:
                    drop_mask = (torch.rand_like(probs) >= dropout_p).to(dtype=torch.float32)
                probs_drop = probs * (drop_mask / (1.0 - dropout_p))
            else:
                probs_drop = probs

            dv_rep = torch.matmul(probs_drop.transpose(-2, -1), go_f) if need_v else None
            dq: torch.Tensor | None = None
            dk_rep: torch.Tensor | None = None
            if need_q or need_k:
                dprobs_drop = torch.matmul(go_f, v_f.transpose(-2, -1))
                dprobs = dprobs_drop * (drop_mask / (1.0 - dropout_p)) if drop_mask is not None else dprobs_drop
                dscores = probs * (dprobs - (dprobs * probs).sum(dim=-1, keepdim=True))
                if need_q:
                    dq = (torch.matmul(dscores, k_f) * scale_f).to(dtype=q.dtype)
                if need_k:
                    dk_rep = (torch.matmul(dscores.transpose(-2, -1), q_f) * scale_f).to(dtype=k.dtype)

            def _collapse_gqa(t_rep: torch.Tensor | None, target_dt: torch.dtype) -> torch.Tensor | None:
                """Sum repeated GQA heads back down to ``hkv`` heads."""
                if t_rep is None:
                    return None
                if rep > 1:
                    prefix = t_rep.shape[:-3]
                    tail = t_rep.shape[-2:]
                    return t_rep.view(*prefix, hkv, rep, *tail).sum(dim=-3).to(dtype=target_dt)
                return t_rep.to(dtype=target_dt)

            dk = _collapse_gqa(dk_rep, k.dtype)
            dv = _collapse_gqa(dv_rep, v.dtype)
            return dq, dk, dv

    def _run_sdpa_core(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None,
        *,
        dropout_p: float,
        is_causal: bool,
        scale: float | None,
        enable_gqa: bool,
        seed: int | None,
    ) -> torch.Tensor:
        """Run scaled dot-product attention on a worker device with reproducible seeded dropout.

        Args:
            q: Query tensor.
            k: Key tensor.
            v: Value tensor.
            mask: Optional additive or boolean attention mask.
            dropout_p: Dropout probability.
            is_causal: Causal masking flag.
            scale: Optional attention scaling factor.
            enable_gqa: Whether grouped-query attention broadcasting is enabled.
            seed: Optional RNG seed used to synchronize forward/backward dropout masks.

        Returns:
            Attention output tensor.
        """
        def _invoke() -> torch.Tensor:
            """Invoke SDPA with a ``repeat_interleave`` GQA fallback if unsupported."""
            try:
                return torch.nn.functional.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=mask,
                    dropout_p=dropout_p,
                    is_causal=is_causal,
                    scale=scale,
                    enable_gqa=enable_gqa,
                )
            except (NotImplementedError, RuntimeError):
                if not enable_gqa or q.ndim < 3 or k.shape[-3] == q.shape[-3]:
                    raise
                rep = q.shape[-3] // k.shape[-3]
                k_rep = k.repeat_interleave(rep, dim=-3)
                v_rep = v.repeat_interleave(rep, dim=-3)
                return torch.nn.functional.scaled_dot_product_attention(
                    q,
                    k_rep,
                    v_rep,
                    attn_mask=mask,
                    dropout_p=dropout_p,
                    is_causal=is_causal,
                    scale=scale,
                )

        if dropout_p > 0.0 and seed is not None:
            if q.device.type == Backend.MPS:
                prev_state = torch.mps.get_rng_state()
                torch.mps.manual_seed(int(seed))
                try:
                    return _invoke()
                finally:
                    torch.mps.set_rng_state(prev_state)
            if q.device.type == Backend.CUDA:
                with torch.random.fork_rng(devices=[q.device]):
                    torch.cuda.manual_seed(int(seed))
                    return _invoke()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                return _invoke()
        return _invoke()

    def _shard_for_exec(
        self,
        sid: int,
        view_spec: dict[str, Any] | None,
        *,
        target_dev: torch.device | None = None,
        cpu_only: bool = False,
    ) -> torch.Tensor:
        """Load and materialize a shard view, moving it to CPU or ``target_dev`` if needed.

        Args:
            sid: Shard identifier.
            view_spec: Optional shard-local view descriptor.
            target_dev: Optional target execution device when ``cpu_only`` is ``False``.
            cpu_only: Force CPU placement when ``True``.

        Returns:
            Materialized tensor view on the requested device.
        """
        raw = self.shards[sid]
        if cpu_only and raw.device.type != Backend.CPU:
            raw = raw.detach().to(Backend.CPU)
        mat = self._materialize_view(raw, view_spec)
        if not cpu_only and target_dev is not None and mat.device != target_dev:
            mat = mat.to(device=target_dev)
        return mat

    def _handle_shape_index_cmd_locked(
        self,
        cmd: RpcCommand,
        req: dict[str, Any],
        payload: bytes,
    ) -> tuple[dict[str, Any], bytes] | None:
        """Handle view/shape, concatenation, indexing, and embedding RPC commands.

        Args:
            cmd: RPC command name.
            req: Parsed JSON request dictionary.
            payload: Accompanying binary payload bytes.

        Returns:
            Tuple of ``(response_header, response_payload)``, or ``None`` if ``cmd``
            does not belong to this command group.
        """
        if cmd == RpcCommand.COPY_VIEW:
            src_id = int(req["src_id"])
            dst_id = int(req["dst_id"])
            in_view = req.get("in_view")
            x, _, stats = self._promote_with_view_locked(src_id, in_view, {src_id})
            target_dt = name_to_dtype(req["dtype"]) if req.get("dtype") else x.dtype
            est_out_bytes = int(x.numel() * torch.empty((), dtype=target_dt).element_size())
            in_host = self._is_host_tier_locked(src_id)
            if in_host or (self.store.host_tier_enabled and not self.store.fits_in_tier0(est_out_bytes)):
                x_cpu = self._shard_for_exec(src_id, in_view, cpu_only=True)
                out = x_cpu.to(dtype=target_dt).contiguous()
                keep_host = self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(out))
                return self._store_and_resp_locked(
                    dst_id,
                    out,
                    req,
                    src_sid=src_id,
                    protect={src_id},
                    stats=stats,
                    force_tier1=keep_host,
                    count_direct_tier1=keep_host,
                )
            if est_out_bytes > 0:
                stats = stats + self.store.evict_for_budget(est_out_bytes, protect={src_id, dst_id})
            target_dev = self._target_device(target_dt)

            def _run_copy_view() -> torch.Tensor:
                cur_x = self._shard_for_exec(src_id, in_view)
                if target_dev.type == Backend.CPU and cur_x.device.type != Backend.CPU:
                    return cur_x.to(device=target_dev).to(dtype=target_dt).contiguous()
                return cur_x.to(dtype=target_dt).to(device=target_dev).contiguous()

            try:
                out, oom_stats = self._run_with_oom_retry_locked(_run_copy_view, protect={src_id, dst_id})
                stats = stats + oom_stats
                return self._store_and_resp_locked(dst_id, out, req, src_sid=src_id, protect={src_id}, stats=stats)
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = self._shard_for_exec(src_id, in_view, cpu_only=True).to(dtype=target_dt).contiguous()
                    return self._store_and_resp_locked(
                        dst_id,
                        out,
                        req,
                        src_sid=src_id,
                        protect={src_id},
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=True,
                    )
                raise

        if cmd == RpcCommand.CAT:
            in_ids = [int(s) for s in req["in_ids"]]
            in_views = req.get("in_views") or [None] * len(in_ids)
            out_id = int(req["out_id"])
            dim = int(req["dim"])
            protect = set(in_ids)
            stats = self._ensure_many_locked(in_ids, protect)
            any_host = any(self._is_host_tier_locked(sid) for sid in in_ids)
            parts = [
                self._materialize_view(self.shards[sid], v_spec)
                for sid, v_spec in zip(in_ids, in_views, strict=True)
            ]
            est_out_bytes = sum(self._nbytes(p) for p in parts)
            if any_host or (self.store.host_tier_enabled and not self.store.fits_in_tier0(est_out_bytes)):
                cpu_parts = [
                    self._shard_for_exec(sid, v_spec, cpu_only=True)
                    for sid, v_spec in zip(in_ids, in_views, strict=True)
                ]
                out = torch.cat(cpu_parts, dim=dim).contiguous()
                keep_host = self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(out))
                return self._store_and_resp_locked(
                    out_id,
                    out,
                    req,
                    src_sid=in_ids[0] if in_ids else None,
                    protect=protect,
                    stats=stats,
                    force_tier1=keep_host,
                    count_direct_tier1=keep_host,
                )
            if est_out_bytes > 0:
                stats = stats + self.store.evict_for_budget(est_out_bytes, protect=protect | {out_id})

            def _run_cat() -> torch.Tensor:
                ref_dev = self.shards[in_ids[0]].device if in_ids else self.device
                cur_parts = [
                    self._shard_for_exec(sid, v_spec, target_dev=ref_dev)
                    for sid, v_spec in zip(in_ids, in_views, strict=True)
                ]
                return torch.cat(cur_parts, dim=dim).contiguous()

            try:
                out, oom_stats = self._run_with_oom_retry_locked(_run_cat, protect=protect | {out_id})
                stats = stats + oom_stats
                return self._store_and_resp_locked(
                    out_id,
                    out,
                    req,
                    src_sid=in_ids[0] if in_ids else None,
                    protect=protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    cpu_parts = [
                        self._shard_for_exec(sid, v_spec, cpu_only=True)
                        for sid, v_spec in zip(in_ids, in_views, strict=True)
                    ]
                    out = torch.cat(cpu_parts, dim=dim).contiguous()
                    return self._store_and_resp_locked(
                        out_id,
                        out,
                        req,
                        src_sid=in_ids[0] if in_ids else None,
                        protect=protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=True,
                    )
                raise

        if cmd == RpcCommand.INDEX_SELECT:
            in_id = int(req["in_id"])
            try:
                mode = IndexSelectMode(req.get("mode", IndexSelectMode.LOCAL))
            except ValueError as exc:
                raise ValueError(f"Unknown INDEX_SELECT mode: {req.get('mode')}") from exc
            in_view = req.get("in_view")
            idx_id = req.get("index_id")
            protect = {in_id} | ({int(idx_id)} if idx_id is not None else set())
            if idx_id is not None:
                stats = self._ensure_many_locked([in_id, int(idx_id)], protect)
            else:
                _, _, stats = self._promote_with_view_locked(in_id, in_view, protect)
            any_host = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_index_select(*, cpu_only: bool) -> torch.Tensor:
                x = self._shard_for_exec(in_id, in_view, cpu_only=cpu_only)
                if idx_id is not None:
                    idx = self._shard_for_exec(
                        int(idx_id),
                        req.get("index_view"),
                        target_dev=None if cpu_only else x.device,
                        cpu_only=cpu_only,
                    )
                else:
                    idx = unpack_tensor(payload, req["index_shape"], req["index_dtype"])
                    if not cpu_only and idx.device != x.device:
                        idx = idx.to(device=x.device)
                if mode == IndexSelectMode.VOCAB_PARTIAL:
                    row_start = int(req["row_start"])
                    row_end = int(req["row_end"])
                    padding_idx = int(req.get("padding_idx", -1))
                    local_rows = max(0, row_end - row_start)
                    if local_rows == 0:
                        return torch.zeros((idx.numel(), *x.shape[1:]), dtype=x.dtype, device=x.device)
                    mask = (idx >= row_start) & (idx < row_end)
                    if padding_idx >= 0:
                        mask = mask & (idx != padding_idx)
                    local_idx = (idx - row_start).clamp(0, local_rows - 1)
                    gathered = x.index_select(0, local_idx)
                    mask_shape = (-1, *([1] * (x.ndim - 1)))
                    if x.dtype in FP8_DTYPES:
                        return torch.where(mask.view(*mask_shape), gathered, torch.zeros_like(gathered))
                    mask_view = mask.view(*mask_shape).to(dtype=x.dtype)
                    return gathered * mask_view
                dim = int(req.get("dim", 0))
                padding_idx = int(req.get("padding_idx", -1))
                if bool(req.get("is_embedding", False)):
                    return torch.nn.functional.embedding(
                        idx,
                        x,
                        padding_idx=padding_idx if padding_idx >= 0 else None,
                        scale_grad_by_freq=bool(req.get("scale_grad_by_freq", False)),
                    )
                return torch.index_select(x, dim, idx)

            if mode == IndexSelectMode.VOCAB_PARTIAL:
                out_id = req.get("out_id")
                op_protect = protect | ({int(out_id)} if out_id is not None else set())
                if any_host:
                    out = _exec_index_select(cpu_only=True)
                    keep_host = out_id is not None and self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(out))
                else:
                    try:
                        out, oom_stats = self._run_with_oom_retry_locked(
                            lambda: _exec_index_select(cpu_only=False),
                            protect=op_protect,
                        )
                        stats = stats + oom_stats
                        keep_host = False
                    except Exception as exc:
                        if self.store.host_tier_enabled and _is_oom_error(exc):
                            out = _exec_index_select(cpu_only=True)
                            keep_host = out_id is not None
                        else:
                            raise
                if out_id is not None:
                    return self._store_and_resp_locked(
                        int(out_id),
                        out,
                        req,
                        src_sid=in_id,
                        protect=protect,
                        stats=stats,
                        force_tier1=keep_host,
                        count_direct_tier1=keep_host,
                    )
                if out.device.type in (Backend.CUDA, Backend.MPS):
                    self._sync_device()
                resp = {"ok": True, "shape": list(out.shape), "dtype": dtype_to_name(out.dtype), **stats.to_rpc_fields()}
                return resp, pack_tensor(out)

            out_id_req = int(req["out_id"])
            out_view = req.get("out_view")
            op_protect = protect | ({out_id_req} if out_view is not None else set())
            if any_host:
                out = _exec_index_select(cpu_only=True)
                keep_host = self.store.host_tier_enabled and (
                    (out_view is not None and self._is_host_tier_locked(out_id_req))
                    or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                return self._write_result_to_out_locked(
                    out_id_req,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                    force_tier1=keep_host,
                    count_direct_tier1=keep_host and out_view is None,
                )
            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_index_select(cpu_only=False),
                    protect=op_protect | {out_id_req},
                )
                stats = stats + oom_stats
                return self._write_result_to_out_locked(
                    out_id_req,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _exec_index_select(cpu_only=True)
                    return self._write_result_to_out_locked(
                        out_id_req,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=in_id,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=out_view is None,
                    )
                raise

        if cmd == RpcCommand.EMBEDDING_BWD:
            grad_id = int(req["grad_id"])
            grad_view = req.get("grad_view")
            idx_id = req.get("index_id")
            protect = {grad_id} | ({int(idx_id)} if idx_id is not None else set())
            offset = 0
            if idx_id is not None:
                stats = self._ensure_many_locked([grad_id, int(idx_id)], protect)
                grad = self._materialize_view(self.shards[grad_id], grad_view)
                idx = self._materialize_view(self.shards[int(idx_id)], req.get("index_view"))
                if idx.device != grad.device:
                    idx = idx.to(device=grad.device)
            else:
                grad, _, stats = self._promote_with_view_locked(grad_id, grad_view, protect)
                idx_t, offset = self._unpack_payload_part(
                    payload,
                    offset,
                    int(req["index_nbytes"]),
                    req["index_shape"],
                    req["index_dtype"],
                    grad.device,
                )
                assert idx_t is not None
                idx = idx_t
            freq_nbytes = int(req.get("freq_nbytes", 0))
            freq_t, _ = self._unpack_payload_part(
                payload,
                offset,
                freq_nbytes,
                req.get("freq_shape"),
                req.get("freq_dtype"),
                grad.device,
            )

            row_start = int(req["row_start"])
            row_end = int(req["row_end"])
            padding_idx = int(req.get("padding_idx", -1))
            local_rows = max(0, row_end - row_start)
            if local_rows == 0:
                out = torch.empty((0, grad.shape[-1]), dtype=grad.dtype, device=grad.device)
            elif bool(req.get("direct_local", False)):
                out = torch.ops.aten.embedding_dense_backward.default(
                    grad,
                    idx,
                    local_rows,
                    padding_idx,
                    bool(req.get("scale_grad_by_freq", False)),
                )
            else:
                in_range = (idx >= row_start) & (idx < row_end)
                if padding_idx >= 0:
                    in_range = in_range & (idx != padding_idx)
                local_idx = torch.where(in_range, idx - row_start, torch.zeros_like(idx))
                masked_grad = grad * in_range.unsqueeze(-1).to(dtype=grad.dtype)
                if freq_t is not None:
                    masked_grad = masked_grad / freq_t.unsqueeze(-1).to(dtype=grad.dtype)
                out = torch.ops.aten.embedding_dense_backward.default(
                    masked_grad,
                    local_idx,
                    local_rows,
                    -1,
                    False,
                )
            out_id = req.get("out_id")
            if out_id is not None:
                return self._store_and_resp_locked(int(out_id), out, req, src_sid=grad_id, protect=protect, stats=stats)
            self._sync_device()
            resp = {"ok": True, "shape": list(out.shape), "dtype": dtype_to_name(out.dtype), **stats.to_rpc_fields()}
            return resp, pack_tensor(out)

        return None

    def _handle_norm_softmax_cmd_locked(
        self,
        cmd: RpcCommand,
        req: dict[str, Any],
        payload: bytes,
    ) -> tuple[dict[str, Any], bytes] | None:
        """Handle LayerNorm, RMSNorm, and Softmax/LogSoftmax forward and backward RPCs.

        Args:
            cmd: RPC command name.
            req: Parsed JSON request dictionary.
            payload: Accompanying binary payload bytes.

        Returns:
            Tuple of ``(response_header, response_payload)``, or ``None`` if ``cmd``
            does not belong to this command group.
        """
        if cmd == RpcCommand.LAYER_NORM_FWD:
            in_id = int(req["in_id"])
            x, _, stats = self._promote_with_view_locked(in_id, req.get("in_view"), {in_id})
            offset = 0
            weight, offset = self._unpack_payload_part(
                payload, offset, int(req.get("weight_nbytes", 0)), req.get("weight_shape"), req.get("weight_dtype"), x.device
            )
            bias, _ = self._unpack_payload_part(
                payload, offset, int(req.get("bias_nbytes", 0)), req.get("bias_shape"), req.get("bias_dtype"), x.device
            )
            norm_shape = [int(d) for d in req["normalized_shape"]]
            out, mean, rstd = torch.ops.aten.native_layer_norm.default(x, norm_shape, weight, bias, float(req["eps"]))
            out_id = int(req["out_id"])
            mean_id = int(req["mean_id"])
            rstd_id = int(req["rstd_id"])
            protect = {in_id, out_id, mean_id, rstd_id}
            stats = stats + self._store_shard_locked(out_id, out, req, src_sid=in_id, protect=protect)
            stats = stats + self._store_shard_locked(mean_id, mean, req, src_sid=in_id, protect=protect)
            stats = stats + self._store_shard_locked(rstd_id, rstd, req, src_sid=in_id, protect=protect)
            resp: dict[str, Any] = {
                "ok": True,
                "out_shape": list(out.shape),
                "out_dtype": dtype_to_name(out.dtype),
                "mean_shape": list(mean.shape),
                "mean_dtype": dtype_to_name(mean.dtype),
                "rstd_shape": list(rstd.shape),
                "rstd_dtype": dtype_to_name(rstd.dtype),
                **stats.to_rpc_fields(),
            }
            return resp, b""

        if cmd == RpcCommand.LAYER_NORM_BWD:
            ln_grad_id = int(req["grad_id"])
            in_id = int(req["in_id"])
            mean_id = int(req["mean_id"])
            ln_rstd_id = int(req["rstd_id"])
            grad_in_id = req.get("grad_in_id")
            protect = {ln_grad_id, in_id, mean_id, ln_rstd_id}
            out_protect = protect | ({int(grad_in_id)} if grad_in_id is not None else set())
            stats = self._ensure_many_locked([ln_grad_id, in_id, mean_id, ln_rstd_id], out_protect)
            any_host = any(self._is_host_tier_locked(sid) for sid in protect)
            norm_shape = [int(d) for d in req["normalized_shape"]]
            mask = [bool(m) for m in req["output_mask"]]

            def _exec_ln_bwd(*, cpu_only: bool) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
                x = self._shard_for_exec(in_id, req.get("in_view"), cpu_only=cpu_only)
                comp_dev = torch.device(Backend.CPU) if cpu_only else x.device
                grad_out = self._shard_for_exec(ln_grad_id, req.get("grad_view"), target_dev=comp_dev, cpu_only=cpu_only)
                mean = self._shard_for_exec(mean_id, req.get("mean_view"), target_dev=comp_dev, cpu_only=cpu_only)
                rstd = self._shard_for_exec(ln_rstd_id, req.get("rstd_view"), target_dev=comp_dev, cpu_only=cpu_only)
                offset = 0
                weight, offset = self._unpack_payload_part(
                    payload, offset, int(req.get("weight_nbytes", 0)), req.get("weight_shape"), req.get("weight_dtype"), comp_dev
                )
                bias, _ = self._unpack_payload_part(
                    payload, offset, int(req.get("bias_nbytes", 0)), req.get("bias_shape"), req.get("bias_dtype"), comp_dev
                )
                return torch.ops.aten.native_layer_norm_backward.default(
                    grad_out, x, norm_shape, mean, rstd, weight, bias, mask
                )

            if any_host:
                gx, gw, gb = _exec_ln_bwd(cpu_only=True)
                keep_host = True
            else:
                try:
                    (gx, gw, gb), oom_stats = self._run_with_oom_retry_locked(
                        lambda: _exec_ln_bwd(cpu_only=False),
                        protect=out_protect,
                    )
                    stats = stats + oom_stats
                    keep_host = False
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        gx, gw, gb = _exec_ln_bwd(cpu_only=True)
                        keep_host = True
                    else:
                        raise
            if mask[0] and gx is not None and grad_in_id is not None:
                gid = int(grad_in_id)
                gx_host = keep_host and self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(gx))
                stats = stats + self._store_shard_locked(
                    gid,
                    gx,
                    req,
                    src_sid=in_id,
                    protect=out_protect,
                    force_tier1=gx_host,
                    count_direct_tier1=gx_host,
                )
            gw_raw = pack_tensor(gw) if (mask[1] and gw is not None) else b""
            gb_raw = pack_tensor(gb) if (mask[2] and gb is not None) else b""
            if gw_raw or gb_raw:
                self._sync_device()
            resp = {
                "ok": True,
                "gw_shape": list(gw.shape) if (mask[1] and gw is not None) else None,
                "gw_dtype": dtype_to_name(gw.dtype) if (mask[1] and gw is not None) else None,
                "gw_nbytes": len(gw_raw),
                "gb_shape": list(gb.shape) if (mask[2] and gb is not None) else None,
                "gb_dtype": dtype_to_name(gb.dtype) if (mask[2] and gb is not None) else None,
                "gb_nbytes": len(gb_raw),
                **stats.to_rpc_fields(),
            }
            return resp, gw_raw + gb_raw

        if cmd == RpcCommand.RMS_NORM_FWD:
            in_id = int(req["in_id"])
            x, _, stats = self._promote_with_view_locked(in_id, req.get("in_view"), {in_id})
            weight, _ = self._unpack_payload_part(
                payload, 0, int(req.get("weight_nbytes", 0)), req.get("weight_shape"), req.get("weight_dtype"), x.device
            )
            norm_shape = [int(d) for d in req["normalized_shape"]]
            eps_val = req.get("eps")
            eps_f = float(eps_val) if eps_val is not None else None
            out = torch.nn.functional.rms_norm(x, norm_shape, weight, eps_f)
            out_id = int(req["out_id"])
            rstd_id = req.get("rstd_id")
            protect = {in_id, out_id} | ({int(rstd_id)} if rstd_id is not None else set())
            stats = stats + self._store_shard_locked(out_id, out, req, src_sid=in_id, protect=protect)
            resp = {"ok": True, "shape": list(out.shape), "dtype": dtype_to_name(out.dtype)}
            if rstd_id is not None:
                dims = tuple(range(x.ndim - len(norm_shape), x.ndim))
                eps_eff = eps_f if eps_f is not None else float(torch.finfo(x.dtype).eps)
                rstd = torch.rsqrt(x.float().pow(2).mean(dim=dims, keepdim=True) + eps_eff)
                stats = stats + self._store_shard_locked(int(rstd_id), rstd, req, src_sid=in_id, protect=protect)
                resp["rstd_shape"] = list(rstd.shape)
                resp["rstd_dtype"] = dtype_to_name(rstd.dtype)
            resp.update(stats.to_rpc_fields())
            return resp, b""

        if cmd == RpcCommand.RMS_NORM_BWD:
            rms_grad_id = int(req["grad_id"])
            in_id = int(req["in_id"])
            rms_rstd_id = int(req["rstd_id"])
            grad_in_id = req.get("grad_in_id")
            protect = {rms_grad_id, in_id, rms_rstd_id}
            out_protect = protect | ({int(grad_in_id)} if grad_in_id is not None else set())
            stats = self._ensure_many_locked([rms_grad_id, in_id, rms_rstd_id], out_protect)
            any_host = any(self._is_host_tier_locked(sid) for sid in protect)
            norm_shape = [int(d) for d in req["normalized_shape"]]
            need_x = bool(req.get("need_x", True))
            need_w = bool(req.get("need_w", False))

            def _exec_rms_bwd(*, cpu_only: bool) -> tuple[torch.Tensor | None, torch.Tensor | None]:
                x = self._shard_for_exec(in_id, req.get("in_view"), cpu_only=cpu_only)
                comp_dev = torch.device(Backend.CPU) if cpu_only else x.device
                grad_out = self._shard_for_exec(rms_grad_id, req.get("grad_view"), target_dev=comp_dev, cpu_only=cpu_only)
                rstd = self._shard_for_exec(rms_rstd_id, req.get("rstd_view"), target_dev=comp_dev, cpu_only=cpu_only)
                weight, _ = self._unpack_payload_part(
                    payload, 0, int(req.get("weight_nbytes", 0)), req.get("weight_shape"), req.get("weight_dtype"), comp_dev
                )
                dims = tuple(range(x.ndim - len(norm_shape), x.ndim))
                x_f = x.float()
                go_f = grad_out.float()
                r_f = rstd.float()
                gx_out: torch.Tensor | None = None
                if need_x and grad_in_id is not None:
                    go_w = go_f * weight.float() if weight is not None else go_f
                    dot = (go_w * x_f).mean(dim=dims, keepdim=True)
                    gx_out = (r_f * (go_w - x_f * (r_f * r_f) * dot)).to(dtype=x.dtype)
                gw_out: torch.Tensor | None = None
                if need_w and weight is not None:
                    batch_dims = tuple(range(0, x.ndim - len(norm_shape)))
                    gw_f = go_f * (x_f * r_f)
                    gw_out = gw_f.sum(dim=batch_dims) if batch_dims else gw_f
                return gx_out, gw_out

            if any_host:
                gx, gw = _exec_rms_bwd(cpu_only=True)
                keep_host = True
            else:
                try:
                    (gx, gw), oom_stats = self._run_with_oom_retry_locked(
                        lambda: _exec_rms_bwd(cpu_only=False),
                        protect=out_protect,
                    )
                    stats = stats + oom_stats
                    keep_host = False
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        gx, gw = _exec_rms_bwd(cpu_only=True)
                        keep_host = True
                    else:
                        raise

            if gx is not None and grad_in_id is not None:
                gid = int(grad_in_id)
                gx_host = keep_host and self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(gx))
                stats = stats + self._store_shard_locked(
                    gid,
                    gx,
                    req,
                    src_sid=in_id,
                    protect=out_protect,
                    force_tier1=gx_host,
                    count_direct_tier1=gx_host,
                )

            gw_raw = b""
            gw_shape: list[int] | None = None
            gw_dtype: str | None = None
            if gw is not None:
                if gw.device.type in (Backend.CUDA, Backend.MPS):
                    self._sync_device()
                gw_raw = pack_tensor(gw)
                gw_shape = list(gw.shape)
                gw_dtype = dtype_to_name(gw.dtype)

            resp = {
                "ok": True,
                "gw_shape": gw_shape,
                "gw_dtype": gw_dtype,
                "gw_nbytes": len(gw_raw),
                **stats.to_rpc_fields(),
            }
            return resp, gw_raw

        if cmd == RpcCommand.SOFTMAX:
            in_id = int(req["in_id"])
            out_id = int(req["out_id"])
            x, _, stats = self._promote_with_view_locked(in_id, req.get("in_view"), {in_id})
            dim = int(req["dim"])
            half_to_float = bool(req.get("half_to_float", False))
            if bool(req.get("log", False)):
                out = torch.ops.aten._log_softmax.default(x, dim, half_to_float)
            else:
                out = torch.ops.aten._softmax.default(x, dim, half_to_float)
            return self._store_and_resp_locked(out_id, out, req, src_sid=in_id, protect={in_id}, stats=stats)

        if cmd == RpcCommand.SOFTMAX_BWD:
            grad_id = int(req["grad_id"])
            out_in_id = int(req["out_in_id"])
            grad_in_id = int(req["grad_in_id"])
            protect = {grad_id, out_in_id}
            stats = self._ensure_many_locked([grad_id, out_in_id], protect)
            grad_out = self._materialize_view(self.shards[grad_id], req.get("grad_view"))
            out_in = self._materialize_view(self.shards[out_in_id], req.get("out_view"))
            dim = int(req["dim"])
            in_dt = name_to_dtype(req["input_dtype"])
            if bool(req.get("log", False)):
                out = torch.ops.aten._log_softmax_backward_data.default(grad_out, out_in, dim, in_dt)
            else:
                out = torch.ops.aten._softmax_backward_data.default(grad_out, out_in, dim, in_dt)
            return self._store_and_resp_locked(
                grad_in_id, out, req, src_sid=out_in_id, protect=protect, stats=stats
            )

        return None

    def _handle_attention_loss_opt_cmd_locked(
        self,
        cmd: RpcCommand,
        req: dict[str, Any],
        payload: bytes,
    ) -> tuple[dict[str, Any], bytes] | None:
        """Handle SDPA, BMM, MM_PARTIAL, NLLLoss, and Fused AdamW RPC commands.

        Args:
            cmd: RPC command name.
            req: Parsed JSON request dictionary.
            payload: Accompanying binary payload bytes.

        Returns:
            Tuple of ``(response_header, response_payload)``, or ``None`` if ``cmd``
            does not belong to this command group.
        """
        if cmd == RpcCommand.SDPA_FWD:
            q_id = int(req["q_id"])
            k_id = int(req["k_id"])
            v_id = int(req["v_id"])
            mask_id = req.get("mask_id")
            out_id = int(req["out_id"])
            protect = {q_id, k_id, v_id} | ({int(mask_id)} if mask_id is not None else set())
            stats = self._ensure_many_locked(sorted(protect), protect)
            any_host = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_sdpa_fwd(*, cpu_only: bool) -> torch.Tensor:
                q = self._shard_for_exec(q_id, req.get("q_view"), cpu_only=cpu_only)
                comp_dev = torch.device(Backend.CPU) if cpu_only else q.device
                k = self._shard_for_exec(k_id, req.get("k_view"), target_dev=comp_dev, cpu_only=cpu_only)
                v = self._shard_for_exec(v_id, req.get("v_view"), target_dev=comp_dev, cpu_only=cpu_only)
                if mask_id is not None:
                    mask: torch.Tensor | None = self._shard_for_exec(
                        int(mask_id), req.get("mask_view"), target_dev=comp_dev, cpu_only=cpu_only
                    )
                else:
                    mask, _ = self._unpack_payload_part(
                        payload, 0, int(req.get("mask_nbytes", 0)), req.get("mask_shape"), req.get("mask_dtype"), comp_dev
                    )
                return self._run_sdpa_core(
                    q,
                    k,
                    v,
                    mask,
                    dropout_p=float(req.get("dropout_p", 0.0)),
                    is_causal=bool(req.get("is_causal", False)),
                    scale=float(req["scale"]) if req.get("scale") is not None else None,
                    enable_gqa=bool(req.get("enable_gqa", False)),
                    seed=req.get("seed"),
                )

            q_mat = self._materialize_view(self.shards[q_id], req.get("q_view"))
            est_out_bytes = self._nbytes(q_mat)
            if any_host or (self.store.host_tier_enabled and not self.store.fits_in_tier0(est_out_bytes)):
                out = _exec_sdpa_fwd(cpu_only=True)
                keep_host = self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(out))
                return self._store_and_resp_locked(
                    out_id,
                    out,
                    req,
                    src_sid=q_id,
                    protect=protect,
                    stats=stats,
                    force_tier1=keep_host,
                    count_direct_tier1=keep_host,
                )
            if est_out_bytes > 0:
                stats = stats + self.store.evict_for_budget(est_out_bytes, protect=protect | {out_id})
            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_sdpa_fwd(cpu_only=False),
                    protect=protect | {out_id},
                )
                stats = stats + oom_stats
                return self._store_and_resp_locked(out_id, out, req, src_sid=q_id, protect=protect, stats=stats)
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _exec_sdpa_fwd(cpu_only=True)
                    return self._store_and_resp_locked(
                        out_id,
                        out,
                        req,
                        src_sid=q_id,
                        protect=protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=True,
                    )
                raise

        if cmd == RpcCommand.SDPA_BWD:
            sdpa_grad_id = int(req["grad_id"])
            q_id = int(req["q_id"])
            k_id = int(req["k_id"])
            v_id = int(req["v_id"])
            mask_id = req.get("mask_id")
            dq_id = req.get("dq_id")
            dk_id = req.get("dk_id")
            dv_id = req.get("dv_id")
            protect = {sdpa_grad_id, q_id, k_id, v_id} | ({int(mask_id)} if mask_id is not None else set())
            out_protect = set(protect)
            for oid in (dq_id, dk_id, dv_id):
                if oid is not None:
                    out_protect.add(int(oid))
            stats = self._ensure_many_locked(sorted(protect), out_protect)
            any_host = any(self._is_host_tier_locked(sid) for sid in protect)
            need_q = bool(req.get("need_q", True))
            need_k = bool(req.get("need_k", True))
            need_v = bool(req.get("need_v", True))

            def _exec_sdpa_bwd(
                *, cpu_only: bool
            ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
                q0 = self._shard_for_exec(q_id, req.get("q_view"), cpu_only=cpu_only)
                comp_dev = torch.device(Backend.CPU) if cpu_only else q0.device
                grad_out = self._shard_for_exec(sdpa_grad_id, req.get("grad_view"), target_dev=comp_dev, cpu_only=cpu_only)
                k0 = self._shard_for_exec(k_id, req.get("k_view"), target_dev=comp_dev, cpu_only=cpu_only)
                v0 = self._shard_for_exec(v_id, req.get("v_view"), target_dev=comp_dev, cpu_only=cpu_only)
                if mask_id is not None:
                    mask_t: torch.Tensor | None = self._shard_for_exec(
                        int(mask_id), req.get("mask_view"), target_dev=comp_dev, cpu_only=cpu_only
                    )
                else:
                    mask_t, _ = self._unpack_payload_part(
                        payload, 0, int(req.get("mask_nbytes", 0)), req.get("mask_shape"), req.get("mask_dtype"), comp_dev
                    )
                return self._run_sdpa_bwd_math(
                    grad_out,
                    q0,
                    k0,
                    v0,
                    mask_t,
                    dropout_p=float(req.get("dropout_p", 0.0)),
                    is_causal=bool(req.get("is_causal", False)),
                    scale=float(req["scale"]) if req.get("scale") is not None else None,
                    enable_gqa=bool(req.get("enable_gqa", False)),
                    need_q=need_q,
                    need_k=need_k,
                    need_v=need_v,
                    seed=req.get("seed"),
                )

            if any_host:
                dq, dk, dv = _exec_sdpa_bwd(cpu_only=True)
                keep_host = True
            else:
                try:
                    (dq, dk, dv), oom_stats = self._run_with_oom_retry_locked(
                        lambda: _exec_sdpa_bwd(cpu_only=False),
                        protect=out_protect,
                    )
                    stats = stats + oom_stats
                    keep_host = False
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        dq, dk, dv = _exec_sdpa_bwd(cpu_only=True)
                        keep_host = True
                    else:
                        raise

            for grad_t, gid_raw, src_id in ((dq, dq_id, q_id), (dk, dk_id, k_id), (dv, dv_id, v_id)):
                if grad_t is not None and gid_raw is not None:
                    gid = int(gid_raw)
                    g_host = (
                        keep_host
                        and self.store.host_tier_enabled
                        and not self.store.fits_in_tier0(self._nbytes(grad_t))
                    )
                    stats = stats + self._store_shard_locked(
                        gid,
                        grad_t,
                        req,
                        src_sid=src_id,
                        protect=out_protect,
                        force_tier1=g_host,
                        count_direct_tier1=g_host,
                    )
            resp: dict[str, Any] = {"ok": True, **stats.to_rpc_fields()}
            return resp, b""

        if cmd == RpcCommand.BMM:
            a_id = req.get("a_id")
            b_id = req.get("b_id")
            out_id = int(req["out_id"])
            protect = ({int(a_id)} if a_id is not None else set()) | ({int(b_id)} if b_id is not None else set())
            stats = self._ensure_many_locked(sorted(protect), protect)
            a = self._materialize_view(self.shards[int(a_id)], req.get("a_view")) if a_id is not None else None
            b = self._materialize_view(self.shards[int(b_id)], req.get("b_view")) if b_id is not None else None
            if a is None:
                assert b is not None
                a = unpack_tensor(payload, req["a_shape"], req["a_dtype"]).to(device=b.device)
            elif b is None:
                b = unpack_tensor(payload, req["b_shape"], req["b_dtype"]).to(device=a.device)
            if b.device != a.device:
                b = b.to(a.device)
            out = torch.bmm(a, b)
            if a_id is not None:
                src_sid = int(a_id)
            else:
                assert b_id is not None
                src_sid = int(b_id)
            return self._store_and_resp_locked(out_id, out, req, src_sid=src_sid, protect=protect, stats=stats)

        if cmd == RpcCommand.MM_PARTIAL:
            a_id = int(req["a_id"])
            b_id = int(req["b_id"])
            protect = {a_id, b_id}
            stats = self._ensure_many_locked([a_id, b_id], protect)
            a = self._materialize_view(self.shards[a_id], req.get("a_view"))
            b = self._materialize_view(self.shards[b_id], req.get("b_view"))
            if bool(req.get("transpose_a", True)):
                a = a.transpose(0, 1)
            if b.device != a.device:
                b = b.to(a.device)
            out = torch.mm(a, b)
            out_id = req.get("out_id")
            if out_id is not None:
                return self._store_and_resp_locked(
                    int(out_id), out, req, src_sid=a_id, protect=protect, stats=stats
                )
            self._sync_device()
            resp = {"ok": True, "shape": list(out.shape), "dtype": dtype_to_name(out.dtype), **stats.to_rpc_fields()}
            return resp, pack_tensor(out)

        if cmd == RpcCommand.NLL_LOSS_FWD:
            in_id = int(req["in_id"])
            tgt_id = int(req["target_id"])
            protect = {in_id, tgt_id}
            stats = self._ensure_many_locked([in_id, tgt_id], protect)
            x = self._materialize_view(self.shards[in_id], req.get("in_view"))
            target = self._materialize_view(self.shards[tgt_id], req.get("target_view"))
            if target.device != x.device:
                target = target.to(device=x.device)
            weight, _ = self._unpack_payload_part(
                payload, 0, int(req.get("weight_nbytes", 0)), req.get("weight_shape"), req.get("weight_dtype"), x.device
            )
            reduction = int(req["reduction"])
            ignore_index = int(req["ignore_index"])
            is_2d = bool(req.get("is_2d", False))
            worker_red = 0 if reduction == 0 else 2
            if is_2d:
                out, _ = torch.ops.aten.nll_loss2d_forward.default(x, target, weight, worker_red, ignore_index)
            else:
                out, _ = torch.ops.aten.nll_loss_forward.default(x, target, weight, worker_red, ignore_index)
            valid_mask = target != ignore_index
            if weight is None:
                local_tw = valid_mask.sum().to(dtype=x.dtype)
            else:
                safe_t = torch.where(valid_mask, target, torch.zeros_like(target))
                local_tw = (weight.index_select(0, safe_t.reshape(-1)).reshape(target.shape) * valid_mask.to(dtype=weight.dtype)).sum()
            out_id = req.get("out_id")
            if reduction == 0 and out_id is not None:
                stats = stats + self._store_shard_locked(int(out_id), out, req, src_sid=in_id, protect=protect | {int(out_id)})
                self._sync_device()
                tw_raw = pack_tensor(local_tw)
                resp = {
                    "ok": True,
                    "out_shape": list(out.shape),
                    "out_dtype": dtype_to_name(out.dtype),
                    "out_nbytes": 0,
                    "tw_shape": list(local_tw.shape),
                    "tw_dtype": dtype_to_name(local_tw.dtype),
                    "tw_nbytes": len(tw_raw),
                    **stats.to_rpc_fields(),
                }
                return resp, tw_raw
            self._sync_device()
            out_raw = pack_tensor(out)
            tw_raw = pack_tensor(local_tw)
            resp = {
                "ok": True,
                "out_shape": list(out.shape),
                "out_dtype": dtype_to_name(out.dtype),
                "out_nbytes": len(out_raw),
                "tw_shape": list(local_tw.shape),
                "tw_dtype": dtype_to_name(local_tw.dtype),
                "tw_nbytes": len(tw_raw),
                **stats.to_rpc_fields(),
            }
            return resp, out_raw + tw_raw

        if cmd == RpcCommand.NLL_LOSS_BWD:
            in_id = int(req["in_id"])
            tgt_id = int(req["target_id"])
            grad_id = req.get("grad_id")
            grad_in_id = int(req["grad_in_id"])
            protect = {in_id, tgt_id} | ({int(grad_id)} if grad_id is not None else set())
            stats = self._ensure_many_locked(sorted(protect), protect)
            x = self._materialize_view(self.shards[in_id], req.get("in_view"))
            target = self._materialize_view(self.shards[tgt_id], req.get("target_view"))
            if target.device != x.device:
                target = target.to(device=x.device)
            offset = 0
            if grad_id is not None:
                grad_out = self._materialize_view(self.shards[int(grad_id)], req.get("grad_view"))
            else:
                g_t, offset = self._unpack_payload_part(
                    payload, offset, int(req["grad_nbytes"]), req["grad_shape"], req["grad_dtype"], x.device
                )
                assert g_t is not None
                grad_out = g_t
            weight, offset = self._unpack_payload_part(
                payload, offset, int(req.get("weight_nbytes", 0)), req.get("weight_shape"), req.get("weight_dtype"), x.device
            )
            tw, _ = self._unpack_payload_part(
                payload, offset, int(req["tw_nbytes"]), req["tw_shape"], req["tw_dtype"], x.device
            )
            assert tw is not None
            reduction = int(req["reduction"])
            ignore_index = int(req["ignore_index"])
            if bool(req.get("is_2d", False)):
                out = torch.ops.aten.nll_loss2d_backward.default(
                    grad_out, x, target, weight, reduction, ignore_index, tw
                )
            else:
                out = torch.ops.aten.nll_loss_backward.default(
                    grad_out, x, target, weight, reduction, ignore_index, tw
                )
            return self._store_and_resp_locked(grad_in_id, out, req, src_sid=in_id, protect=protect, stats=stats)

        if cmd == RpcCommand.FUSED_ADAMW:
            found_inf_val = req.get("found_inf")
            if found_inf_val is not None and float(found_inf_val) != 0.0:
                return {"ok": True}, b""
            entries: list[dict[str, Any]] = req["entries"]
            amsgrad = bool(req["amsgrad"])
            maximize = bool(req["maximize"])
            lr = float(req["lr"])
            beta1 = float(req["beta1"])
            beta2 = float(req["beta2"])
            weight_decay = float(req["weight_decay"])
            eps = float(req["eps"])
            grad_scale_val = req.get("grad_scale")

            all_sids: set[int] = set()
            for ent in entries:
                all_sids.update((int(ent["p_id"]), int(ent["g_id"]), int(ent["m_id"]), int(ent["v_id"])))
                if amsgrad and ent.get("max_v_id") is not None:
                    all_sids.add(int(ent["max_v_id"]))

            total_adamw_bytes = sum(self._nbytes(self.store[sid]) for sid in all_sids if sid in self.store)
            chunked_offload = (
                self.store.host_tier_enabled
                and self.store.vram_budget is not None
                and total_adamw_bytes > self.store.vram_budget
                and len(entries) > 1
            )
            groups = [[ent] for ent in entries] if chunked_offload else [entries]
            stats = TierMoveStats()

            for group in groups:
                group_sids: set[int] = set()
                for ent in group:
                    group_sids.update((int(ent["p_id"]), int(ent["g_id"]), int(ent["m_id"]), int(ent["v_id"])))
                    if amsgrad and ent.get("max_v_id") is not None:
                        group_sids.add(int(ent["max_v_id"]))
                stats = stats + self._ensure_many_locked(sorted(group_sids), group_sids)

                by_device: dict[
                    torch.device,
                    tuple[
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor],
                    ],
                ] = {}
                for ent in group:
                    p = self.shards[int(ent["p_id"])]
                    g = self.shards[int(ent["g_id"])]
                    m = self.shards[int(ent["m_id"])]
                    v = self.shards[int(ent["v_id"])]
                    dev = p.device
                    if g.device != dev:
                        g = g.to(dev)
                    if m.device != dev:
                        m = m.to(dev)
                    if v.device != dev:
                        v = v.to(dev)
                    bucket = by_device.setdefault(dev, ([], [], [], [], [], []))
                    bucket[0].append(p)
                    bucket[1].append(g)
                    bucket[2].append(m)
                    bucket[3].append(v)
                    if amsgrad and ent.get("max_v_id") is not None:
                        mv = self.shards[int(ent["max_v_id"])]
                        if mv.device != dev:
                            mv = mv.to(dev)
                        bucket[4].append(mv)
                    step_dt = name_to_dtype(str(ent.get("step_dtype", "float32")))
                    step_t = torch.tensor(float(ent["step"]), dtype=step_dt, device=dev)
                    bucket[5].append(step_t)

                for dev, (ps, gs, ms, vs, mvs, steps) in by_device.items():
                    gs_t = torch.tensor(float(grad_scale_val), dtype=torch.float32, device=dev) if grad_scale_val is not None else None
                    fi_t = torch.tensor(float(found_inf_val), dtype=torch.float32, device=dev) if found_inf_val is not None else None
                    torch.ops.aten._fused_adamw_.default(
                        ps,
                        gs,
                        ms,
                        vs,
                        mvs if amsgrad else [],
                        steps,
                        lr=lr,
                        beta1=beta1,
                        beta2=beta2,
                        weight_decay=weight_decay,
                        eps=eps,
                        amsgrad=amsgrad,
                        maximize=maximize,
                        grad_scale=gs_t,
                        found_inf=fi_t,
                    )
            self._sync_device()
            resp = {"ok": True, **stats.to_rpc_fields()}
            return resp, b""

        return None

    def _run_scaled_mm_kernel(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        bias: torch.Tensor | None,
        scale_result: torch.Tensor | None,
        out_dtype: torch.dtype,
        use_fast_accum: bool,
        *,
        cpu_only: bool = False,
    ) -> torch.Tensor:
        """Execute ``_scaled_mm`` natively on CUDA/CPU or via dequantized GEMM on MPS/fallback.

        Args:
            a: Left-hand 2-D tensor shard.
            b: Right-hand 2-D tensor.
            scale_a: Scale tensor for ``a``.
            scale_b: Scale tensor for ``b``.
            bias: Optional 1-D additive bias tensor.
            scale_result: Optional output quantization scale tensor.
            out_dtype: Target output dtype.
            use_fast_accum: Whether fast accumulation is requested for native ``_scaled_mm``.
            cpu_only: Force CPU execution when operating in Tier-1 host RAM mode.

        Returns:
            Resulting 2-D matrix on the appropriate worker device and ``out_dtype``.
        """
        compute_dev = torch.device(Backend.CPU) if cpu_only else self.device
        if not cpu_only and self.backend in (Backend.CUDA, Backend.CPU):
            a_nat = a if a.device == compute_dev else a.to(device=compute_dev)
            b_nat = b if b.device == compute_dev else b.to(device=compute_dev)
            sa_nat = scale_a if scale_a.device == compute_dev else scale_a.to(device=compute_dev)
            sb_nat = scale_b if scale_b.device == compute_dev else scale_b.to(device=compute_dev)
            bias_nat = (bias if bias.device == compute_dev else bias.to(device=compute_dev)) if bias is not None else None
            sr_nat = (
                scale_result if scale_result.device == compute_dev else scale_result.to(device=compute_dev)
            ) if scale_result is not None else None
            try:
                return torch._scaled_mm(
                    a_nat,
                    b_nat,
                    scale_a=sa_nat,
                    scale_b=sb_nat,
                    bias=bias_nat,
                    scale_result=sr_nat,
                    out_dtype=out_dtype,
                    use_fast_accum=use_fast_accum,
                )
            except (RuntimeError, NotImplementedError, TypeError, ValueError):
                pass

        # Dequantize to float32 on compute_dev (CPU -> MPS float32 on Apple Silicon, avoiding MPS FP8 rejection)
        a_f = (
            a.to(dtype=torch.float32).to(device=compute_dev)
            if (a.dtype in FP8_DTYPES and compute_dev.type == Backend.MPS)
            else a.to(device=compute_dev, dtype=torch.float32)
        )
        b_f = (
            b.to(dtype=torch.float32).to(device=compute_dev)
            if (b.dtype in FP8_DTYPES and compute_dev.type == Backend.MPS)
            else b.to(device=compute_dev, dtype=torch.float32)
        )
        sa_f = scale_a.to(device=compute_dev, dtype=torch.float32)
        sb_f = scale_b.to(device=compute_dev, dtype=torch.float32)
        out_f = torch.mm(a_f * sa_f, b_f * sb_f)
        if bias is not None:
            out_f = out_f + bias.to(device=compute_dev, dtype=torch.float32)
        if scale_result is not None:
            out_f = out_f / scale_result.to(device=compute_dev, dtype=torch.float32)
        if out_dtype in FP8_DTYPES:
            fmax = float(torch.finfo(out_dtype).max)
            out_f = out_f.clamp(-fmax, fmax)
        target_dev = torch.device(Backend.CPU) if cpu_only else self._target_device(out_dtype)
        if target_dev.type == Backend.CPU and out_f.device.type != Backend.CPU:
            return out_f.detach().to(device=target_dev).to(dtype=out_dtype)
        return out_f.to(dtype=out_dtype).to(device=target_dev)

    def _handle_conv_fp8_cmd_locked(
        self,
        cmd: RpcCommand,
        req: dict[str, Any],
        payload: bytes,
    ) -> tuple[dict[str, Any], bytes] | None:
        """Handle ``ARANGE``, ``CUMSUM``, ``SCALED_MM``, ``CONV_FWD``, and ``CONV_BWD`` commands.

        Args:
            cmd: RPC command enum.
            req: Parsed JSON request dictionary.
            payload: Accompanying binary payload bytes.

        Returns:
            Tuple of ``(response_header, response_payload)``, or ``None`` if ``cmd``
            does not belong to this command group.
        """
        if cmd == RpcCommand.ARANGE:
            out_id = int(req["out_id"])
            out_view = req.get("out_view")
            dtype = name_to_dtype(str(req["dtype"]))
            start_val = req["start_val"]
            step = req["step"]
            shard_start = int(req["shard_start"])
            shard_end = int(req["shard_end"])
            n = max(0, shard_end - shard_start)
            op_protect = {out_id} if out_view is not None else set()
            stats = TierMoveStats()

            def _make_arange(target_dev: torch.device) -> torch.Tensor:
                if n == 0:
                    return torch.empty((0,), dtype=dtype, device=target_dev)
                if dtype.is_floating_point or isinstance(start_val, float) or isinstance(step, float):
                    acc_dt = torch.float64 if (target_dev.type != Backend.MPS and dtype == torch.float64) else torch.float32
                    vals = (
                        torch.arange(shard_start, shard_start + n, dtype=acc_dt, device=target_dev) * float(step)
                        + float(start_val)
                    )
                    if dtype in FP8_DTYPES and target_dev.type != Backend.CPU:
                        return vals.detach().to(Backend.CPU).to(dtype=dtype)
                    return vals.to(dtype=dtype)
                vals = (
                    torch.arange(shard_start, shard_start + n, dtype=torch.int64, device=target_dev) * int(step)
                    + int(start_val)
                )
                return vals.to(dtype=dtype)

            est_bytes = n * torch.empty((), dtype=dtype).element_size()
            out_in_tier1 = out_view is not None and self._is_host_tier_locked(out_id)
            if out_in_tier1 or (out_view is None and self.store.host_tier_enabled and not self.store.fits_in_tier0(est_bytes)):
                out = _make_arange(torch.device(Backend.CPU))
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=None,
                    protect=op_protect,
                    stats=stats,
                    force_tier1=True,
                    count_direct_tier1=(out_view is None),
                )

            if out_view is None and est_bytes > 0:
                stats = stats + self.store.evict_for_budget(est_bytes, protect={out_id})
            dev = self._target_device(dtype)
            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _make_arange(dev),
                    protect={out_id},
                )
                stats = stats + oom_stats
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=None,
                    protect=op_protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _make_arange(torch.device(Backend.CPU))
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=None,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=(out_view is None),
                    )
                raise

        if cmd == RpcCommand.CUMSUM:
            in_id = int(req["in_id"])
            out_id = int(req["out_id"])
            in_view = req.get("in_view")
            out_view = req.get("out_view")
            dim = int(req["dim"])
            out_dtype = name_to_dtype(str(req["dtype"])) if req.get("dtype") else None
            return_tail = bool(req.get("return_tail", False))
            op_protect = {in_id} | ({out_id} if out_view is not None else set())
            x, _, stats = self._promote_with_view_locked(in_id, in_view, op_protect)
            in_tier1 = self._is_host_tier_locked(in_id)
            out_elem_sz = torch.empty((), dtype=out_dtype).element_size() if out_dtype is not None else x.element_size()
            est_out_bytes = 0 if out_view is not None else int(x.numel() * out_elem_sz)

            def _extract_tail(t: torch.Tensor) -> tuple[torch.Tensor, bytes]:
                tail = (
                    t[-1:].contiguous()
                    if (t.ndim >= 1 and t.shape[0] > 0)
                    else torch.empty((0, *t.shape[1:]), dtype=t.dtype)
                )
                if tail.device.type in (Backend.CUDA, Backend.MPS):
                    self._sync_device()
                return tail, pack_tensor(tail)

            if in_tier1 or (out_view is None and self.store.host_tier_enabled and not self.store.fits_in_tier0(est_out_bytes)):
                base_cpu = self.shards[in_id] if self.shards[in_id].device.type == Backend.CPU else self.shards[in_id].detach().to(Backend.CPU)
                x_cpu = self._materialize_view(base_cpu, in_view)
                out = torch.cumsum(x_cpu, dim=dim, dtype=out_dtype)
                keep_tier1 = self.store.host_tier_enabled and (
                    (out_view is not None and self._is_host_tier_locked(out_id))
                    or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                resp, _ = self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1 and out_view is None,
                )
                if not return_tail:
                    return resp, b""
                tail, tail_raw = _extract_tail(out)
                resp["tail_shape"] = list(tail.shape)
                resp["tail_dtype"] = dtype_to_name(tail.dtype)
                resp["tail_nbytes"] = len(tail_raw)
                return resp, tail_raw

            if est_out_bytes > 0:
                stats = stats + self.store.evict_for_budget(est_out_bytes, protect=op_protect | {out_id})
            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: torch.cumsum(self._materialize_view(self.store[in_id], in_view), dim=dim, dtype=out_dtype),
                    protect=op_protect | {out_id},
                )
                stats = stats + oom_stats
                resp, _ = self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    x_cpu = self._materialize_view(self.store[in_id].detach().to(Backend.CPU), in_view)
                    out = torch.cumsum(x_cpu, dim=dim, dtype=out_dtype)
                    resp, _ = self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=in_id,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=(out_view is None),
                    )
                else:
                    raise
            if not return_tail:
                return resp, b""
            tail, tail_raw = _extract_tail(out)
            resp["tail_shape"] = list(tail.shape)
            resp["tail_dtype"] = dtype_to_name(tail.dtype)
            resp["tail_nbytes"] = len(tail_raw)
            return resp, tail_raw

        if cmd == RpcCommand.SCALED_MM:
            a_id = int(req["a_id"])
            a_view = req.get("a_view")
            out_id = int(req["out_id"])
            out_view = req.get("out_view")
            out_dtype = name_to_dtype(str(req["out_dtype"]))
            use_fast_accum = bool(req.get("use_fast_accum", False))
            operand_names = ("b", "scale_a", "scale_b", "bias", "scale_result")
            protect: set[int] = {a_id}
            for nm in operand_names:
                if req.get(f"{nm}_id") is not None:
                    protect.add(int(req[f"{nm}_id"]))
            op_protect = protect | ({out_id} if out_view is not None else set())
            stats = self._ensure_many_locked(sorted(protect), op_protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _load_operand(nm: str, offset: int, *, cpu_only: bool) -> tuple[torch.Tensor | None, int]:
                sid_val = req.get(f"{nm}_id")
                if sid_val is not None:
                    raw_t = self.shards[int(sid_val)]
                    if cpu_only and raw_t.device.type != Backend.CPU:
                        raw_t = raw_t.detach().to(Backend.CPU)
                    return self._materialize_view(raw_t, req.get(f"{nm}_view")), offset
                shape = req.get(f"{nm}_shape")
                if shape is None:
                    return None, offset
                nb = int(req.get(f"{nm}_nbytes", 0))
                chunk = payload[offset : offset + nb]
                t_cpu = unpack_tensor(chunk, shape, str(req[f"{nm}_dtype"]))
                return t_cpu, offset + nb

            a_mat = self._materialize_view(self.shards[a_id], a_view)
            b_shape = req["b_shape"] if req.get("b_id") is None else self._materialize_view(self.shards[int(req["b_id"])], req.get("b_view")).shape
            b_cols = int(b_shape[1]) if len(b_shape) >= 2 else 1
            out_elem_sz = torch.empty((), dtype=out_dtype).element_size()
            est_out_bytes = 0 if out_view is not None else int(a_mat.shape[0]) * b_cols * out_elem_sz
            est_need = est_out_bytes + len(payload)

            def _exec_scaled(cpu_only: bool) -> torch.Tensor:
                a_src = self.shards[a_id]
                if cpu_only and a_src.device.type != Backend.CPU:
                    a_src = a_src.detach().to(Backend.CPU)
                a_cur = self._materialize_view(a_src, a_view)
                off = 0
                b_cur, off = _load_operand("b", off, cpu_only=cpu_only)
                sa_cur, off = _load_operand("scale_a", off, cpu_only=cpu_only)
                sb_cur, off = _load_operand("scale_b", off, cpu_only=cpu_only)
                bias_cur, off = _load_operand("bias", off, cpu_only=cpu_only)
                sr_cur, off = _load_operand("scale_result", off, cpu_only=cpu_only)
                assert b_cur is not None and sa_cur is not None and sb_cur is not None
                return self._run_scaled_mm_kernel(
                    a_cur,
                    b_cur,
                    sa_cur,
                    sb_cur,
                    bias_cur,
                    sr_cur,
                    out_dtype,
                    use_fast_accum,
                    cpu_only=cpu_only,
                )

            if any_tier1 or (out_view is None and self.store.host_tier_enabled and not self.store.fits_in_tier0(est_out_bytes)):
                out = _exec_scaled(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and (
                    (out_view is not None and self._is_host_tier_locked(out_id))
                    or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=a_id,
                    protect=op_protect,
                    stats=stats,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1 and out_view is None,
                )

            if est_need > 0:
                stats = stats + self.store.evict_for_budget(est_need, protect=op_protect | {out_id})
            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_scaled(cpu_only=False),
                    protect=op_protect | {out_id},
                )
                stats = stats + oom_stats
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=a_id,
                    protect=op_protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _exec_scaled(cpu_only=True)
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=a_id,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=(out_view is None),
                    )
                raise

        if cmd == RpcCommand.CONV_FWD:
            in_id = int(req["in_id"])
            in_view = req.get("in_view")
            weight_id = req.get("weight_id")
            bias_id = req.get("bias_id")
            out_id = int(req["out_id"])
            stride = [int(v) for v in req["stride"]]
            padding = [int(v) for v in req["padding"]]
            dilation = [int(v) for v in req["dilation"]]
            transposed = bool(req["transposed"])
            output_padding = [int(v) for v in req["output_padding"]]
            groups = int(req["groups"])
            protect = (
                {in_id}
                | ({int(weight_id)} if weight_id is not None else set())
                | ({int(bias_id)} if bias_id is not None else set())
            )
            stats = self._ensure_many_locked(sorted(protect), protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_conv_fwd(cpu_only: bool) -> torch.Tensor:
                x_raw = self.shards[in_id]
                if cpu_only and x_raw.device.type != Backend.CPU:
                    x_raw = x_raw.detach().to(Backend.CPU)
                x = self._materialize_view(x_raw, in_view)
                w_nbytes = int(req.get("w_nbytes", 0))
                if weight_id is not None:
                    w_raw = self.shards[int(weight_id)]
                    if cpu_only and w_raw.device.type != Backend.CPU:
                        w_raw = w_raw.detach().to(Backend.CPU)
                    w = self._materialize_view(w_raw, req.get("weight_view"))
                    if w.device != x.device:
                        w = w.to(device=x.device)
                else:
                    w = unpack_tensor(payload[:w_nbytes], req["w_shape"], str(req["w_dtype"])).to(device=x.device)
                b: torch.Tensor | None = None
                if bias_id is not None:
                    b_raw = self.shards[int(bias_id)]
                    if cpu_only and b_raw.device.type != Backend.CPU:
                        b_raw = b_raw.detach().to(Backend.CPU)
                    b = self._materialize_view(b_raw, req.get("bias_view"))
                    if b.device != x.device:
                        b = b.to(device=x.device)
                elif req.get("b_shape") is not None:
                    b_chunk = payload[w_nbytes:]
                    b = unpack_tensor(b_chunk, req["b_shape"], str(req["b_dtype"])).to(device=x.device)
                return torch.ops.aten.convolution.default(
                    x, w, b, stride, padding, dilation, transposed, output_padding, groups
                )

            if any_tier1:
                out = _exec_conv_fwd(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(out))
                if not keep_tier1 and out.device.type == Backend.CPU:
                    target_dev = self._target_device(out.dtype)
                    if target_dev.type != Backend.CPU:
                        out = out.to(device=target_dev)
                return self._store_and_resp_locked(
                    out_id,
                    out,
                    req,
                    src_sid=in_id,
                    protect=protect,
                    stats=stats,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1,
                )

            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_conv_fwd(cpu_only=False),
                    protect=protect | {out_id},
                )
                stats = stats + oom_stats
                return self._store_and_resp_locked(out_id, out, req, src_sid=in_id, protect=protect, stats=stats)
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _exec_conv_fwd(cpu_only=True)
                    return self._store_and_resp_locked(
                        out_id,
                        out,
                        req,
                        src_sid=in_id,
                        protect=protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=True,
                    )
                raise

        if cmd == RpcCommand.CONV_BWD:
            go_id = req.get("go_id")
            in_id = int(req["in_id"])
            weight_id = req.get("weight_id")
            go_view = req.get("go_view")
            in_view = req.get("in_view")
            weight_view = req.get("weight_view")
            bias_sizes = [int(v) for v in req["bias_sizes"]] if req.get("bias_sizes") is not None else None
            stride = [int(v) for v in req["stride"]]
            padding = [int(v) for v in req["padding"]]
            dilation = [int(v) for v in req["dilation"]]
            transposed = bool(req["transposed"])
            output_padding = [int(v) for v in req["output_padding"]]
            groups = int(req["groups"])
            output_mask = [bool(m) for m in req["output_mask"]]
            gi_id = req.get("gi_id")
            gw_id = req.get("gw_id")
            gb_id = req.get("gb_id")
            protect = {in_id} | ({int(go_id)} if go_id is not None else set()) | ({int(weight_id)} if weight_id is not None else set())
            stats = self._ensure_many_locked(sorted(protect), protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_conv_bwd(cpu_only: bool) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
                x_raw = self.shards[in_id]
                if cpu_only and x_raw.device.type != Backend.CPU:
                    x_raw = x_raw.detach().to(Backend.CPU)
                x = self._materialize_view(x_raw, in_view)
                go_nbytes = int(req.get("go_nbytes", 0))
                if go_id is not None:
                    go_raw = self.shards[int(go_id)]
                    if cpu_only and go_raw.device.type != Backend.CPU:
                        go_raw = go_raw.detach().to(Backend.CPU)
                    go = self._materialize_view(go_raw, go_view)
                    if go.device != x.device:
                        go = go.to(device=x.device)
                else:
                    go = unpack_tensor(payload[:go_nbytes], req["go_shape"], str(req["go_dtype"])).to(device=x.device)
                if weight_id is not None:
                    w_raw = self.shards[int(weight_id)]
                    if cpu_only and w_raw.device.type != Backend.CPU:
                        w_raw = w_raw.detach().to(Backend.CPU)
                    w = self._materialize_view(w_raw, weight_view)
                    if w.device != x.device:
                        w = w.to(device=x.device)
                else:
                    w = unpack_tensor(payload[go_nbytes:], req["w_shape"], str(req["w_dtype"])).to(device=x.device)
                gi, gw, gb = torch.ops.aten.convolution_backward.default(
                    go, x, w, bias_sizes, stride, padding, dilation, transposed, output_padding, groups, output_mask
                )
                return gi, gw, gb

            if any_tier1:
                gi, gw, gb = _exec_conv_bwd(cpu_only=True)
            else:
                try:
                    (gi, gw, gb), oom_stats = self._run_with_oom_retry_locked(
                        lambda: _exec_conv_bwd(cpu_only=False),
                        protect=protect,
                    )
                    stats = stats + oom_stats
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        gi, gw, gb = _exec_conv_bwd(cpu_only=True)
                    else:
                        raise

            out_protect = set(protect)
            if gi_id is not None and gi is not None:
                gi_int = int(gi_id)
                out_protect.add(gi_int)
                stats = stats + self._store_shard_locked(gi_int, gi, req, src_sid=in_id, protect=out_protect)
            if gw_id is not None and gw is not None:
                gw_int = int(gw_id)
                out_protect.add(gw_int)
                stats = stats + self._store_shard_locked(gw_int, gw, req, src_sid=in_id, protect=out_protect)
            if gb_id is not None and gb is not None:
                gb_int = int(gb_id)
                out_protect.add(gb_int)
                stats = stats + self._store_shard_locked(gb_int, gb, req, src_sid=in_id, protect=out_protect)

            ret_parts: list[bytes] = []
            resp: dict[str, Any] = {"ok": True}
            need_sync = False
            if gw_id is None and gw is not None and output_mask[1]:
                if gw.device.type in (Backend.CUDA, Backend.MPS):
                    need_sync = True
                gw_raw = pack_tensor(gw)
                resp["gw_shape"] = list(gw.shape)
                resp["gw_dtype"] = dtype_to_name(gw.dtype)
                resp["gw_nbytes"] = len(gw_raw)
                ret_parts.append(gw_raw)
            if gb_id is None and gb is not None and output_mask[2]:
                if gb.device.type in (Backend.CUDA, Backend.MPS):
                    need_sync = True
                gb_raw = pack_tensor(gb)
                resp["gb_shape"] = list(gb.shape)
                resp["gb_dtype"] = dtype_to_name(gb.dtype)
                resp["gb_nbytes"] = len(gb_raw)
                ret_parts.append(gb_raw)
            if need_sync:
                self._sync_device()
            resp.update(stats.to_rpc_fields())
            return resp, b"".join(ret_parts)

        return None

    def _load_tensor_or_payload_locked(
        self,
        sid: int | None,
        view_spec: dict[str, Any] | None,
        payload: bytes,
        offset: int,
        nbytes: int,
        shape: Sequence[int] | None,
        dtype_name: str | None,
        *,
        target_dev: torch.device,
        cpu_only: bool,
    ) -> tuple[torch.Tensor | None, int]:
        """Load a tensor either from local shard storage or a binary payload slice.

        Args:
            sid: Optional local shard identifier.
            view_spec: Optional shard-local view descriptor when ``sid`` is set.
            payload: Binary RPC payload buffer.
            offset: Current byte cursor within ``payload``.
            nbytes: Byte length of the payload slice when ``sid is None``.
            shape: Target tensor shape when unpacking from ``payload``.
            dtype_name: Canonical wire dtype name when unpacking from ``payload``.
            target_dev: Device to place the loaded tensor on when ``cpu_only`` is ``False``.
            cpu_only: Keep the returned tensor on CPU when ``True``.

        Returns:
            Tuple of ``(tensor_or_none, next_payload_offset)``.
        """
        if sid is not None:
            raw = self.shards[int(sid)]
            if cpu_only and raw.device.type != Backend.CPU:
                raw = raw.detach().to(Backend.CPU)
            mat = self._materialize_view(raw, view_spec)
            dest_dev = torch.device(Backend.CPU) if cpu_only else target_dev
            if mat.device != dest_dev:
                mat = mat.to(device=dest_dev)
            return mat, offset
        dest_dev = torch.device(Backend.CPU) if cpu_only else target_dev
        return self._unpack_payload_part(payload, offset, nbytes, shape, dtype_name, dest_dev)

    def _load_indices_locked(
        self,
        indices_spec: Sequence[dict[str, Any] | None],
        payload: bytes,
        offset: int,
        *,
        target_dev: torch.device,
        cpu_only: bool,
    ) -> tuple[list[torch.Tensor | None], int]:
        """Load a sequence of optional index tensors from shards or payload slices.

        Args:
            indices_spec: Sequence of ``None`` or index source descriptors.
            payload: Binary RPC payload buffer.
            offset: Starting byte cursor within ``payload``.
            target_dev: Target compute device when ``cpu_only`` is ``False``.
            cpu_only: Keep loaded index tensors on CPU when ``True``.

        Returns:
            Tuple of ``(loaded_indices, next_payload_offset)``.
        """
        loaded: list[torch.Tensor | None] = []
        cursor = offset
        for spec in indices_spec:
            if spec is None:
                loaded.append(None)
                continue
            idx_t, cursor = self._load_tensor_or_payload_locked(
                spec.get("id"),
                spec.get("view"),
                payload,
                cursor,
                int(spec.get("nbytes", 0)),
                spec.get("shape"),
                spec.get("dtype"),
                target_dev=target_dev,
                cpu_only=cpu_only,
            )
            loaded.append(idx_t)
        return loaded, cursor

    def _write_pair_to_out_locked(
        self,
        val_out_id: int,
        idx_out_id: int,
        vals: torch.Tensor,
        idxs: torch.Tensor,
        req: dict[str, Any],
        *,
        val_out_view: dict[str, Any] | None,
        idx_out_view: dict[str, Any] | None,
        src_sid: int,
        protect: set[int],
        stats: TierMoveStats,
        force_tier1: bool = False,
    ) -> tuple[dict[str, Any], bytes]:
        """Persist a ``(values, indices)`` tensor pair to worker output shards/views.

        Args:
            val_out_id: Destination shard ID for ``vals``.
            idx_out_id: Destination shard ID for ``idxs``.
            vals: Values result tensor.
            idxs: Indices result tensor.
            req: Originating RPC request dictionary.
            val_out_view: Optional non-overlapping view descriptor for ``val_out_id``.
            idx_out_view: Optional non-overlapping view descriptor for ``idx_out_id``.
            src_sid: Source shard ID for session metadata inheritance.
            protect: Protected shard IDs during eviction.
            stats: Accumulated tier movement statistics.
            force_tier1: Store outputs on Tier-1 CPU when ``True``.

        Returns:
            Standard OK response tuple ``(header_dict, b"")``.
        """
        pair_protect = set(protect)
        if val_out_view is not None:
            pair_protect.add(val_out_id)
        if idx_out_view is not None:
            pair_protect.add(idx_out_id)
        val_tier1 = force_tier1 or (
            val_out_view is None and self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(vals))
        )
        resp_v, _ = self._write_result_to_out_locked(
            val_out_id,
            vals,
            req,
            out_view=val_out_view,
            src_sid=src_sid,
            protect=pair_protect | {idx_out_id},
            stats=stats,
            force_tier1=val_tier1,
            count_direct_tier1=val_tier1 and val_out_view is None,
        )
        idx_tier1 = force_tier1 or (
            idx_out_view is None and self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(idxs))
        )
        resp_i, _ = self._write_result_to_out_locked(
            idx_out_id,
            idxs,
            req,
            out_view=idx_out_view,
            src_sid=src_sid,
            protect=pair_protect | {val_out_id},
            stats=TierMoveStats(),
            force_tier1=idx_tier1,
            count_direct_tier1=idx_tier1 and idx_out_view is None,
        )
        for stat_key in (
            "evicted",
            "evictions_delta",
            "promotions_delta",
            "dma_to_tier1_bytes",
            "dma_to_tier0_bytes",
            "tier0_to_tier2_bytes",
            "tier2_to_tier0_bytes",
        ):
            val_i = resp_i.get(stat_key)
            if isinstance(val_i, int) and not isinstance(val_i, bool) and val_i > 0:
                prev_v = resp_v.get(stat_key, 0)
                resp_v[stat_key] = (prev_v if isinstance(prev_v, int) and not isinstance(prev_v, bool) else 0) + val_i
        return resp_v, b""

    def _exec_grouped_mm_kernel(
        self,
        a_cur: torch.Tensor,
        b_cur: torch.Tensor,
        offs_t: torch.Tensor | None,
        local_offs: list[int] | None,
        bias_cur: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Execute grouped GEMM using native ``torch._grouped_mm`` or worker-local fallback.

        Args:
            a_cur: Left-hand operand (2-D ``[S, K]`` or 3-D).
            b_cur: Right-hand expert weights (3-D ``[E, K, N]`` or 2-D).
            offs_t: Optional 1-D ``int32`` cumulative expert offsets on ``a_cur.device``.
            local_offs: Optional host list matching ``offs_t`` for per-expert slicing.
            bias_cur: Optional bias tensor.
            out_dtype: Requested output dtype.

        Returns:
            Grouped GEMM output tensor on ``a_cur.device``.
        """
        if a_cur.ndim == 2 and b_cur.ndim == 3 and int(a_cur.shape[0]) == 0:
            return torch.zeros((0, int(b_cur.shape[2])), dtype=out_dtype, device=a_cur.device)
        if a_cur.device.type == Backend.CUDA and hasattr(torch, "_grouped_mm"):
            try:
                return torch._grouped_mm(a_cur, b_cur, offs=offs_t, bias=bias_cur, out_dtype=out_dtype)
            except (RuntimeError, NotImplementedError, TypeError):
                pass
        if a_cur.ndim == 2 and b_cur.ndim == 3 and local_offs is not None:
            out = torch.zeros((int(a_cur.shape[0]), int(b_cur.shape[2])), dtype=out_dtype, device=a_cur.device)
            start = 0
            for exp_idx, end in enumerate(local_offs):
                if end > start:
                    prod = torch.mm(a_cur[start:end].to(b_cur.dtype), b_cur[exp_idx])
                    if bias_cur is not None:
                        prod = prod + bias_cur[exp_idx]
                    if prod.dtype != out_dtype:
                        prod = prod.to(dtype=out_dtype)
                    out[start:end].copy_(prod)
                start = end
            return out
        if a_cur.ndim == 3 and b_cur.ndim == 3 and offs_t is None:
            out = torch.bmm(a_cur.to(b_cur.dtype), b_cur)
            if bias_cur is not None:
                out = out + bias_cur
            return out.to(dtype=out_dtype)
        return torch._grouped_mm(a_cur, b_cur, offs=offs_t, bias=bias_cur, out_dtype=out_dtype)

    def _exec_histc_kernel(self, x: torch.Tensor, bins: int, min_val: float | int, max_val: float | int) -> torch.Tensor:
        """Execute ``torch.histc`` with a ``float64`` CPU shim on backends rejecting integers.

        Args:
            x: Input tensor shard.
            bins: Number of histogram bins.
            min_val: Lower histogram bound.
            max_val: Upper histogram bound.

        Returns:
            1-D histogram count tensor matching ``x.dtype``.
        """
        if x.device.type == Backend.CUDA or x.is_floating_point():
            try:
                return torch.histc(x, bins=bins, min=min_val, max=max_val)
            except (NotImplementedError, RuntimeError):
                if x.is_floating_point():
                    raise
        x_cpu = x.detach().to(device=Backend.CPU, dtype=torch.float64)
        hist_cpu = torch.histc(x_cpu, bins=bins, min=float(min_val), max=float(max_val))
        target_dev = self._target_device(x.dtype)
        return hist_cpu.to(dtype=x.dtype, device=target_dev)

    def _handle_qwen4_moe_ops_cmd_locked(
        self,
        cmd: RpcCommand,
        req: dict[str, Any],
        payload: bytes,
    ) -> tuple[dict[str, Any], bytes] | None:
        """Handle Qwen4 MoE, GatedDeltaNet, and PLE native RPC commands.

        Args:
            cmd: RPC command enum.
            req: Parsed JSON request dictionary.
            payload: Accompanying binary payload bytes.

        Returns:
            Tuple of ``(response_header, response_payload)``, or ``None`` if ``cmd``
            does not belong to this command group.
        """
        if cmd == RpcCommand.GROUPED_MM:
            a_id = req.get("a_id")
            b_id = req.get("b_id")
            bias_id = req.get("bias_id")
            offs_id = req.get("offs_id")
            out_id = int(req["out_id"])
            out_view = req.get("out_view")
            out_dtype = name_to_dtype(str(req["out_dtype"]))
            local_offs = [int(v) for v in req["local_offs"]] if req.get("local_offs") is not None else None
            protect = {
                int(sid)
                for sid in (a_id, b_id, bias_id, offs_id)
                if sid is not None
            }
            op_protect = protect | ({out_id} if out_view is not None else set())
            stats = self._ensure_many_locked(sorted(protect), op_protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_gmm(cpu_only: bool) -> torch.Tensor:
                default_dev = torch.device(Backend.CPU) if cpu_only else self._target_device(out_dtype)
                if a_id is not None:
                    a_raw = self.shards[int(a_id)]
                    if cpu_only and a_raw.device.type != Backend.CPU:
                        a_raw = a_raw.detach().to(Backend.CPU)
                    a_cur = self._materialize_view(a_raw, req.get("a_view"))
                    comp_dev = torch.device(Backend.CPU) if cpu_only else a_cur.device
                    off = 0
                else:
                    comp_dev = default_dev
                    a_loaded, off = self._load_tensor_or_payload_locked(
                        None,
                        None,
                        payload,
                        0,
                        int(req.get("a_nbytes", 0)),
                        req.get("a_shape"),
                        req.get("a_dtype"),
                        target_dev=comp_dev,
                        cpu_only=cpu_only,
                    )
                    assert a_loaded is not None
                    a_cur = a_loaded
                b_cur, off = self._load_tensor_or_payload_locked(
                    int(b_id) if b_id is not None else None,
                    req.get("b_view"),
                    payload,
                    off,
                    int(req.get("b_nbytes", 0)),
                    req.get("b_shape"),
                    req.get("b_dtype"),
                    target_dev=comp_dev,
                    cpu_only=cpu_only,
                )
                assert b_cur is not None
                bias_cur, off = self._load_tensor_or_payload_locked(
                    int(bias_id) if bias_id is not None else None,
                    req.get("bias_view"),
                    payload,
                    off,
                    int(req.get("bias_nbytes", 0)),
                    req.get("bias_shape"),
                    req.get("bias_dtype"),
                    target_dev=comp_dev,
                    cpu_only=cpu_only,
                )
                offs_t: torch.Tensor | None = None
                if local_offs is not None:
                    offs_t = torch.tensor(local_offs, dtype=torch.int32, device=comp_dev)
                elif offs_id is not None or req.get("offs_nbytes", 0) > 0:
                    offs_t, off = self._load_tensor_or_payload_locked(
                        int(offs_id) if offs_id is not None else None,
                        req.get("offs_view"),
                        payload,
                        off,
                        int(req.get("offs_nbytes", 0)),
                        req.get("offs_shape"),
                        req.get("offs_dtype"),
                        target_dev=comp_dev,
                        cpu_only=cpu_only,
                    )
                return self._exec_grouped_mm_kernel(a_cur, b_cur, offs_t, local_offs, bias_cur, out_dtype)

            src_sid = int(a_id) if a_id is not None else (int(b_id) if b_id is not None else None)
            if any_tier1:
                out = _exec_gmm(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and (
                    (out_view is not None and self._is_host_tier_locked(out_id))
                    or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                if out_view is None and not keep_tier1 and out.device.type == Backend.CPU:
                    target_dev = self._target_device(out.dtype)
                    if target_dev.type != Backend.CPU:
                        out = out.to(device=target_dev)
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=src_sid,
                    protect=op_protect,
                    stats=stats,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1 and out_view is None,
                )
            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_gmm(cpu_only=False),
                    protect=op_protect | {out_id},
                )
                stats = stats + oom_stats
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=src_sid,
                    protect=op_protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _exec_gmm(cpu_only=True)
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=src_sid,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=out_view is None,
                    )
                raise

        if cmd == RpcCommand.TOPK:
            in_id = int(req["in_id"])
            in_view = req.get("in_view")
            k = int(req["k"])
            dim = int(req["dim"])
            largest = bool(req.get("largest", True))
            sorted_flag = bool(req.get("sorted", True))
            return_result = bool(req.get("return_result", False))
            val_out_id = req.get("val_out_id")
            idx_out_id = req.get("idx_out_id")
            val_out_view = req.get("val_out_view")
            idx_out_view = req.get("idx_out_view")
            op_protect = {in_id}
            if val_out_view is not None and val_out_id is not None:
                op_protect.add(int(val_out_id))
            if idx_out_view is not None and idx_out_id is not None:
                op_protect.add(int(idx_out_id))
            x, _, stats = self._promote_with_view_locked(in_id, in_view, op_protect)
            in_tier1 = self._is_host_tier_locked(in_id)

            def _run_topk(cpu_only: bool) -> tuple[torch.Tensor, torch.Tensor]:
                raw_x = self.shards[in_id]
                if cpu_only and raw_x.device.type != Backend.CPU:
                    raw_x = raw_x.detach().to(Backend.CPU)
                cur_x = self._materialize_view(raw_x, in_view)
                res = torch.topk(cur_x, k, dim=dim, largest=largest, sorted=sorted_flag)
                return res.values, res.indices

            if in_tier1:
                vals, idxs = _run_topk(cpu_only=True)
            else:
                try:
                    (vals, idxs), oom_stats = self._run_with_oom_retry_locked(
                        lambda: _run_topk(cpu_only=False),
                        protect=op_protect,
                    )
                    stats = stats + oom_stats
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        vals, idxs = _run_topk(cpu_only=True)
                        in_tier1 = True
                    else:
                        raise

            if return_result:
                if vals.device.type in (Backend.CUDA, Backend.MPS) or idxs.device.type in (Backend.CUDA, Backend.MPS):
                    self._sync_device()
                vals_raw = pack_tensor(vals)
                idxs_raw = pack_tensor(idxs)
                resp = {
                    "ok": True,
                    "val_shape": list(vals.shape),
                    "val_dtype": dtype_to_name(vals.dtype),
                    "val_nbytes": len(vals_raw),
                    "idx_shape": list(idxs.shape),
                    "idx_dtype": dtype_to_name(idxs.dtype),
                    "idx_nbytes": len(idxs_raw),
                    **stats.to_rpc_fields(),
                }
                return resp, vals_raw + idxs_raw

            assert val_out_id is not None and idx_out_id is not None
            return self._write_pair_to_out_locked(
                int(val_out_id),
                int(idx_out_id),
                vals,
                idxs,
                req,
                val_out_view=val_out_view,
                idx_out_view=idx_out_view,
                src_sid=in_id,
                protect=op_protect,
                stats=stats,
                force_tier1=in_tier1,
            )

        if cmd == RpcCommand.SORT:
            in_id = int(req["in_id"])
            in_view = req.get("in_view")
            dim = int(req["dim"])
            descending = bool(req.get("descending", False))
            stable = req.get("stable")
            val_out_id = int(req["val_out_id"])
            idx_out_id = int(req["idx_out_id"])
            val_out_view = req.get("val_out_view")
            idx_out_view = req.get("idx_out_view")
            op_protect = {in_id}
            if val_out_view is not None:
                op_protect.add(val_out_id)
            if idx_out_view is not None:
                op_protect.add(idx_out_id)
            x, _, stats = self._promote_with_view_locked(in_id, in_view, op_protect)
            in_tier1 = self._is_host_tier_locked(in_id)

            def _run_sort(cpu_only: bool) -> tuple[torch.Tensor, torch.Tensor]:
                raw_x = self.shards[in_id]
                if cpu_only and raw_x.device.type != Backend.CPU:
                    raw_x = raw_x.detach().to(Backend.CPU)
                cur_x = self._materialize_view(raw_x, in_view)
                vals, idxs = torch.ops.aten.sort.stable(cur_x, stable=stable, dim=dim, descending=descending)
                return vals, idxs

            if in_tier1:
                vals, idxs = _run_sort(cpu_only=True)
            else:
                try:
                    (vals, idxs), oom_stats = self._run_with_oom_retry_locked(
                        lambda: _run_sort(cpu_only=False),
                        protect=op_protect,
                    )
                    stats = stats + oom_stats
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        vals, idxs = _run_sort(cpu_only=True)
                        in_tier1 = True
                    else:
                        raise

            return self._write_pair_to_out_locked(
                val_out_id,
                idx_out_id,
                vals,
                idxs,
                req,
                val_out_view=val_out_view,
                idx_out_view=idx_out_view,
                src_sid=in_id,
                protect=op_protect,
                stats=stats,
                force_tier1=in_tier1,
            )

        if cmd == RpcCommand.HISTC:
            in_id = int(req["in_id"])
            in_view = req.get("in_view")
            bins = int(req.get("bins", 100))
            min_val = req.get("min", 0)
            max_val = req.get("max", 0)
            return_result = bool(req.get("return_result", False))
            out_id = req.get("out_id")
            out_view = req.get("out_view")
            op_protect = {in_id} | ({int(out_id)} if (out_view is not None and out_id is not None) else set())
            x, _, stats = self._promote_with_view_locked(in_id, in_view, op_protect)
            in_tier1 = self._is_host_tier_locked(in_id)

            if in_tier1:
                raw_x = self.shards[in_id]
                x_cpu = self._materialize_view(raw_x if raw_x.device.type == Backend.CPU else raw_x.detach().to(Backend.CPU), in_view)
                out = self._exec_histc_kernel(x_cpu, bins, min_val, max_val)
            else:
                try:
                    out, oom_stats = self._run_with_oom_retry_locked(
                        lambda: self._exec_histc_kernel(self._materialize_view(self.store[in_id], in_view), bins, min_val, max_val),
                        protect=op_protect,
                    )
                    stats = stats + oom_stats
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        x_cpu = self._materialize_view(self.store[in_id].detach().to(Backend.CPU), in_view)
                        out = self._exec_histc_kernel(x_cpu, bins, min_val, max_val)
                    else:
                        raise

            if return_result:
                if out.device.type in (Backend.CUDA, Backend.MPS):
                    self._sync_device()
                return {
                    "ok": True,
                    "shape": list(out.shape),
                    "dtype": dtype_to_name(out.dtype),
                    **stats.to_rpc_fields(),
                }, pack_tensor(out)

            assert out_id is not None
            return self._write_result_to_out_locked(
                int(out_id),
                out,
                req,
                out_view=out_view,
                src_sid=in_id,
                protect=op_protect,
                stats=stats,
            )

        if cmd == RpcCommand.INDEX:
            in_id = int(req["in_id"])
            in_view = req.get("in_view")
            out_id = int(req["out_id"])
            out_view = req.get("out_view")
            indices_spec = req.get("indices_spec", [])
            protect = {in_id} | {int(s["id"]) for s in indices_spec if s is not None and s.get("id") is not None}
            op_protect = protect | ({out_id} if out_view is not None else set())
            stats = self._ensure_many_locked(sorted(protect), op_protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_index(cpu_only: bool) -> torch.Tensor:
                raw_x = self.shards[in_id]
                if cpu_only and raw_x.device.type != Backend.CPU:
                    raw_x = raw_x.detach().to(Backend.CPU)
                cur_x = self._materialize_view(raw_x, in_view)
                idx_list, _ = self._load_indices_locked(indices_spec, payload, 0, target_dev=cur_x.device, cpu_only=cpu_only)
                return torch.ops.aten.index.Tensor(cur_x, idx_list)

            if any_tier1:
                out = _exec_index(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and (
                    (out_view is not None and self._is_host_tier_locked(out_id))
                    or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                if out_view is None and not keep_tier1 and out.device.type == Backend.CPU:
                    target_dev = self._target_device(out.dtype)
                    if target_dev.type != Backend.CPU:
                        out = out.to(device=target_dev)
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1 and out_view is None,
                )

            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_index(cpu_only=False),
                    protect=op_protect | {out_id},
                )
                stats = stats + oom_stats
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _exec_index(cpu_only=True)
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=in_id,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=out_view is None,
                    )
                raise

        if cmd == RpcCommand.INDEX_PUT:
            self_id = int(req["self_id"])
            self_view = req.get("self_view")
            indices_spec = req.get("indices_spec", [])
            values_spec = req["values_spec"]
            accumulate = bool(req.get("accumulate", False))
            unsafe = bool(req.get("unsafe", False))
            protect = {self_id} | {int(s["id"]) for s in indices_spec if s is not None and s.get("id") is not None}
            if values_spec.get("id") is not None:
                protect.add(int(values_spec["id"]))
            stats = self._ensure_many_locked(sorted(protect), protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_index_put(cpu_only: bool) -> tuple[torch.Tensor, torch.Tensor]:
                base_t = self.shards[self_id]
                if cpu_only and base_t.device.type != Backend.CPU:
                    base_t = base_t.detach().to(Backend.CPU)
                cur_x = self._materialize_view(base_t, self_view)
                idx_list, cursor = self._load_indices_locked(
                    indices_spec, payload, 0, target_dev=cur_x.device, cpu_only=cpu_only
                )
                vals_t, _ = self._load_tensor_or_payload_locked(
                    values_spec.get("id"),
                    values_spec.get("view"),
                    payload,
                    cursor,
                    int(values_spec.get("nbytes", 0)),
                    values_spec.get("shape"),
                    values_spec.get("dtype"),
                    target_dev=cur_x.device,
                    cpu_only=cpu_only,
                )
                assert vals_t is not None
                if vals_t.dtype != cur_x.dtype:
                    vals_t = vals_t.to(dtype=cur_x.dtype)
                torch.ops.aten._index_put_impl_(cur_x, idx_list, vals_t, accumulate, unsafe)
                return cur_x, base_t

            if any_tier1:
                cur_x, base_t = _exec_index_put(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and (self._is_host_tier_locked(self_id))
                if not keep_tier1 and base_t.device.type == Backend.CPU:
                    target_dev = self._target_device(base_t.dtype)
                    if target_dev.type != Backend.CPU:
                        base_t = base_t.to(device=target_dev)
                return self._store_and_resp_locked(
                    self_id,
                    cur_x,
                    req,
                    src_sid=self_id,
                    protect=protect,
                    stats=stats,
                    store_tensor=base_t,
                    force_tier1=keep_tier1,
                )

            try:
                (cur_x, base_t), oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_index_put(cpu_only=False),
                    protect=protect,
                )
                stats = stats + oom_stats
                return self._store_and_resp_locked(
                    self_id,
                    cur_x,
                    req,
                    src_sid=self_id,
                    protect=protect,
                    stats=stats,
                    store_tensor=base_t,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    cur_x, base_t = _exec_index_put(cpu_only=True)
                    return self._store_and_resp_locked(
                        self_id,
                        cur_x,
                        req,
                        src_sid=self_id,
                        protect=protect,
                        stats=stats,
                        store_tensor=base_t,
                        force_tier1=True,
                    )
                raise

        if cmd == RpcCommand.SOLVE_TRIANGULAR:
            a_id = req.get("a_id")
            b_id = req.get("b_id")
            out_id = int(req["out_id"])
            out_view = req.get("out_view")
            upper = bool(req["upper"])
            left = bool(req.get("left", True))
            unitriangular = bool(req.get("unitriangular", False))
            protect = {int(s) for s in (a_id, b_id) if s is not None}
            op_protect = protect | ({out_id} if out_view is not None else set())
            stats = self._ensure_many_locked(sorted(protect), op_protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_solve(cpu_only: bool) -> torch.Tensor:
                comp_dev = torch.device(Backend.CPU) if cpu_only else self.shards[next(iter(protect))].device
                a_t, off = self._load_tensor_or_payload_locked(
                    int(a_id) if a_id is not None else None,
                    req.get("a_view"),
                    payload,
                    0,
                    int(req.get("a_nbytes", 0)),
                    req.get("a_shape"),
                    req.get("a_dtype"),
                    target_dev=comp_dev,
                    cpu_only=cpu_only,
                )
                b_t, _ = self._load_tensor_or_payload_locked(
                    int(b_id) if b_id is not None else None,
                    req.get("b_view"),
                    payload,
                    off,
                    int(req.get("b_nbytes", 0)),
                    req.get("b_shape"),
                    req.get("b_dtype"),
                    target_dev=comp_dev,
                    cpu_only=cpu_only,
                )
                assert a_t is not None and b_t is not None
                try:
                    return torch.linalg.solve_triangular(a_t, b_t, upper=upper, left=left, unitriangular=unitriangular)
                except (NotImplementedError, RuntimeError):
                    if a_t.device.type == Backend.MPS:
                        res_cpu = torch.linalg.solve_triangular(
                            a_t.detach().to(Backend.CPU),
                            b_t.detach().to(Backend.CPU),
                            upper=upper,
                            left=left,
                            unitriangular=unitriangular,
                        )
                        return res_cpu.to(device=self._target_device(res_cpu.dtype))
                    raise

            src_sid = int(b_id) if b_id is not None else (int(a_id) if a_id is not None else None)
            if any_tier1:
                out = _exec_solve(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and (
                    (out_view is not None and self._is_host_tier_locked(out_id))
                    or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                if out_view is None and not keep_tier1 and out.device.type == Backend.CPU:
                    target_dev = self._target_device(out.dtype)
                    if target_dev.type != Backend.CPU:
                        out = out.to(device=target_dev)
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=src_sid,
                    protect=op_protect,
                    stats=stats,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1 and out_view is None,
                )
            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_solve(cpu_only=False),
                    protect=op_protect | {out_id},
                )
                stats = stats + oom_stats
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=src_sid,
                    protect=op_protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _exec_solve(cpu_only=True)
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=src_sid,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=out_view is None,
                    )
                raise

        if cmd == RpcCommand.CUMMAX:
            in_id = int(req["in_id"])
            in_view = req.get("in_view")
            dim = int(req["dim"])
            val_out_id = int(req["val_out_id"])
            idx_out_id = int(req["idx_out_id"])
            val_out_view = req.get("val_out_view")
            idx_out_view = req.get("idx_out_view")
            op_protect = {in_id}
            if val_out_view is not None:
                op_protect.add(val_out_id)
            if idx_out_view is not None:
                op_protect.add(idx_out_id)
            x, _, stats = self._promote_with_view_locked(in_id, in_view, op_protect)
            in_tier1 = self._is_host_tier_locked(in_id)

            def _run_cummax(cpu_only: bool) -> tuple[torch.Tensor, torch.Tensor]:
                raw_x = self.shards[in_id]
                if cpu_only and raw_x.device.type != Backend.CPU:
                    raw_x = raw_x.detach().to(Backend.CPU)
                cur_x = self._materialize_view(raw_x, in_view)
                res = torch.cummax(cur_x, dim=dim)
                return res.values, res.indices

            if in_tier1:
                vals, idxs = _run_cummax(cpu_only=True)
            else:
                try:
                    (vals, idxs), oom_stats = self._run_with_oom_retry_locked(
                        lambda: _run_cummax(cpu_only=False),
                        protect=op_protect,
                    )
                    stats = stats + oom_stats
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        vals, idxs = _run_cummax(cpu_only=True)
                        in_tier1 = True
                    else:
                        raise

            return self._write_pair_to_out_locked(
                val_out_id,
                idx_out_id,
                vals,
                idxs,
                req,
                val_out_view=val_out_view,
                idx_out_view=idx_out_view,
                src_sid=in_id,
                protect=op_protect,
                stats=stats,
                force_tier1=in_tier1,
            )

        if cmd == RpcCommand.GATHER:
            in_id = int(req["in_id"])
            in_view = req.get("in_view")
            idx_id = req.get("index_id")
            dim = int(req["dim"])
            out_id = int(req["out_id"])
            out_view = req.get("out_view")
            protect = {in_id} | ({int(idx_id)} if idx_id is not None else set())
            op_protect = protect | ({out_id} if out_view is not None else set())
            stats = self._ensure_many_locked(sorted(protect), op_protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_gather(cpu_only: bool) -> torch.Tensor:
                raw_x = self.shards[in_id]
                if cpu_only and raw_x.device.type != Backend.CPU:
                    raw_x = raw_x.detach().to(Backend.CPU)
                cur_x = self._materialize_view(raw_x, in_view)
                idx_t, _ = self._load_tensor_or_payload_locked(
                    int(idx_id) if idx_id is not None else None,
                    req.get("index_view"),
                    payload,
                    0,
                    int(req.get("index_nbytes", len(payload))),
                    req.get("index_shape"),
                    req.get("index_dtype"),
                    target_dev=cur_x.device,
                    cpu_only=cpu_only,
                )
                assert idx_t is not None
                return torch.gather(cur_x, dim, idx_t)

            if any_tier1:
                out = _exec_gather(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and (
                    (out_view is not None and self._is_host_tier_locked(out_id))
                    or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                if out_view is None and not keep_tier1 and out.device.type == Backend.CPU:
                    target_dev = self._target_device(out.dtype)
                    if target_dev.type != Backend.CPU:
                        out = out.to(device=target_dev)
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1 and out_view is None,
                )
            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_gather(cpu_only=False),
                    protect=op_protect | {out_id},
                )
                stats = stats + oom_stats
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _exec_gather(cpu_only=True)
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=in_id,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=out_view is None,
                    )
                raise

        if cmd == RpcCommand.SCATTER:
            in_id = int(req["in_id"])
            in_view = req.get("in_view")
            idx_id = req.get("index_id")
            src_id = req.get("src_id")
            dim = int(req["dim"])
            is_value = bool(req.get("is_value", False))
            reduce_mode = req.get("reduce")
            inplace = bool(req.get("inplace", False))
            out_id = int(req["out_id"])
            out_view = req.get("out_view")
            protect = {in_id} | ({int(idx_id)} if idx_id is not None else set()) | ({int(src_id)} if src_id is not None else set())
            op_protect = protect | ({out_id} if out_view is not None else set())
            stats = self._ensure_many_locked(sorted(protect), op_protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_scatter(cpu_only: bool) -> tuple[torch.Tensor, torch.Tensor]:
                base_x = self.shards[in_id]
                if cpu_only and base_x.device.type != Backend.CPU:
                    base_x = base_x.detach().to(Backend.CPU)
                cur_x = self._materialize_view(base_x, in_view)
                idx_t, off = self._load_tensor_or_payload_locked(
                    int(idx_id) if idx_id is not None else None,
                    req.get("index_view"),
                    payload,
                    0,
                    int(req.get("index_nbytes", 0)),
                    req.get("index_shape"),
                    req.get("index_dtype"),
                    target_dev=cur_x.device,
                    cpu_only=cpu_only,
                )
                assert idx_t is not None
                if is_value:
                    src_arg: Any = req["value"]
                else:
                    src_t, _ = self._load_tensor_or_payload_locked(
                        int(src_id) if src_id is not None else None,
                        req.get("src_view"),
                        payload,
                        off,
                        int(req.get("src_nbytes", 0)),
                        req.get("src_shape"),
                        req.get("src_dtype"),
                        target_dev=cur_x.device,
                        cpu_only=cpu_only,
                    )
                    assert src_t is not None
                    if src_t.dtype != cur_x.dtype:
                        src_t = src_t.to(dtype=cur_x.dtype)
                    src_arg = src_t
                if inplace:
                    if reduce_mode is not None:
                        cur_x.scatter_(dim, idx_t, src_arg, reduce=reduce_mode)
                    else:
                        cur_x.scatter_(dim, idx_t, src_arg)
                    return cur_x, base_x
                if reduce_mode is not None:
                    return torch.scatter(cur_x, dim, idx_t, src_arg, reduce=reduce_mode), base_x
                return torch.scatter(cur_x, dim, idx_t, src_arg), base_x

            if any_tier1:
                out, base_x = _exec_scatter(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and (
                    (inplace and self._is_host_tier_locked(in_id))
                    or (out_view is not None and self._is_host_tier_locked(out_id))
                    or (not inplace and out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                store_t = base_x if (inplace and in_view is not None and out_id == in_id) else out
                if out_view is None and not keep_tier1 and store_t.device.type == Backend.CPU:
                    target_dev = self._target_device(out.dtype)
                    if target_dev.type != Backend.CPU:
                        store_t = store_t.to(device=target_dev)
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                    store_tensor=store_t,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1 and not inplace and out_view is None,
                )
            try:
                (out, base_x), oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_scatter(cpu_only=False),
                    protect=op_protect | {out_id},
                )
                stats = stats + oom_stats
                store_t = base_x if (inplace and in_view is not None and out_id == in_id) else out
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                    store_tensor=store_t,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out, base_x = _exec_scatter(cpu_only=True)
                    store_t = base_x if (inplace and in_view is not None and out_id == in_id) else out
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=in_id,
                        protect=op_protect,
                        stats=stats,
                        store_tensor=store_t,
                        force_tier1=True,
                        count_direct_tier1=not inplace and out_view is None,
                    )
                raise

        if cmd == RpcCommand.SCATTER_ADD:
            in_id = int(req["in_id"])
            in_view = req.get("in_view")
            idx_id = req.get("index_id")
            src_id = req.get("src_id")
            dim = int(req["dim"])
            inplace = bool(req.get("inplace", False))
            out_id = int(req["out_id"])
            out_view = req.get("out_view")
            protect = {in_id} | ({int(idx_id)} if idx_id is not None else set()) | ({int(src_id)} if src_id is not None else set())
            op_protect = protect | ({out_id} if out_view is not None else set())
            stats = self._ensure_many_locked(sorted(protect), op_protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_scatter_add(cpu_only: bool) -> tuple[torch.Tensor, torch.Tensor]:
                base_x = self.shards[in_id]
                if cpu_only and base_x.device.type != Backend.CPU:
                    base_x = base_x.detach().to(Backend.CPU)
                cur_x = self._materialize_view(base_x, in_view)
                idx_t, off = self._load_tensor_or_payload_locked(
                    int(idx_id) if idx_id is not None else None,
                    req.get("index_view"),
                    payload,
                    0,
                    int(req.get("index_nbytes", 0)),
                    req.get("index_shape"),
                    req.get("index_dtype"),
                    target_dev=cur_x.device,
                    cpu_only=cpu_only,
                )
                src_t, _ = self._load_tensor_or_payload_locked(
                    int(src_id) if src_id is not None else None,
                    req.get("src_view"),
                    payload,
                    off,
                    int(req.get("src_nbytes", 0)),
                    req.get("src_shape"),
                    req.get("src_dtype"),
                    target_dev=cur_x.device,
                    cpu_only=cpu_only,
                )
                assert idx_t is not None and src_t is not None
                if src_t.dtype != cur_x.dtype:
                    src_t = src_t.to(dtype=cur_x.dtype)
                if inplace:
                    cur_x.scatter_add_(dim, idx_t, src_t)
                    return cur_x, base_x
                return torch.scatter_add(cur_x, dim, idx_t, src_t), base_x

            if any_tier1:
                out, base_x = _exec_scatter_add(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and (
                    (inplace and self._is_host_tier_locked(in_id))
                    or (out_view is not None and self._is_host_tier_locked(out_id))
                    or (not inplace and out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                store_t = base_x if (inplace and in_view is not None and out_id == in_id) else out
                if out_view is None and not keep_tier1 and store_t.device.type == Backend.CPU:
                    target_dev = self._target_device(out.dtype)
                    if target_dev.type != Backend.CPU:
                        store_t = store_t.to(device=target_dev)
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                    store_tensor=store_t,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1 and not inplace and out_view is None,
                )
            try:
                (out, base_x), oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_scatter_add(cpu_only=False),
                    protect=op_protect | {out_id},
                )
                stats = stats + oom_stats
                store_t = base_x if (inplace and in_view is not None and out_id == in_id) else out
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                    store_tensor=store_t,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out, base_x = _exec_scatter_add(cpu_only=True)
                    store_t = base_x if (inplace and in_view is not None and out_id == in_id) else out
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=in_id,
                        protect=op_protect,
                        stats=stats,
                        store_tensor=store_t,
                        force_tier1=True,
                        count_direct_tier1=not inplace and out_view is None,
                    )
                raise

        if cmd == RpcCommand.SEARCHSORTED:
            seq_id = req.get("seq_id")
            vals_id = req.get("vals_id")
            sorter_id = req.get("sorter_id")
            out_int32 = bool(req.get("out_int32", False))
            right = bool(req.get("right", False))
            side = req.get("side")
            is_scalar = bool(req.get("is_scalar", False))
            out_id = int(req["out_id"])
            out_view = req.get("out_view")
            protect = {int(s) for s in (seq_id, vals_id, sorter_id) if s is not None}
            op_protect = protect | ({out_id} if out_view is not None else set())
            stats = self._ensure_many_locked(sorted(protect), op_protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_searchsorted(cpu_only: bool) -> torch.Tensor:
                comp_dev = torch.device(Backend.CPU) if cpu_only else self.shards[next(iter(protect))].device
                seq_t, off = self._load_tensor_or_payload_locked(
                    int(seq_id) if seq_id is not None else None,
                    req.get("seq_view"),
                    payload,
                    0,
                    int(req.get("seq_nbytes", 0)),
                    req.get("seq_shape"),
                    req.get("seq_dtype"),
                    target_dev=comp_dev,
                    cpu_only=cpu_only,
                )
                assert seq_t is not None
                if is_scalar:
                    vals_arg: Any = req["scalar_val"]
                else:
                    vals_t, off = self._load_tensor_or_payload_locked(
                        int(vals_id) if vals_id is not None else None,
                        req.get("vals_view"),
                        payload,
                        off,
                        int(req.get("vals_nbytes", 0)),
                        req.get("vals_shape"),
                        req.get("vals_dtype"),
                        target_dev=comp_dev,
                        cpu_only=cpu_only,
                    )
                    assert vals_t is not None
                    vals_arg = vals_t
                sorter_t, _ = self._load_tensor_or_payload_locked(
                    int(sorter_id) if sorter_id is not None else None,
                    req.get("sorter_view"),
                    payload,
                    off,
                    int(req.get("sorter_nbytes", 0)),
                    req.get("sorter_shape"),
                    req.get("sorter_dtype"),
                    target_dev=comp_dev,
                    cpu_only=cpu_only,
                )
                return torch.searchsorted(seq_t, vals_arg, out_int32=out_int32, right=right, side=side, sorter=sorter_t)

            src_sid = int(vals_id) if vals_id is not None else (int(seq_id) if seq_id is not None else None)
            if any_tier1:
                out = _exec_searchsorted(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and (
                    (out_view is not None and self._is_host_tier_locked(out_id))
                    or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                if out_view is None and not keep_tier1 and out.device.type == Backend.CPU:
                    target_dev = self._target_device(out.dtype)
                    if target_dev.type != Backend.CPU:
                        out = out.to(device=target_dev)
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=src_sid,
                    protect=op_protect,
                    stats=stats,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1 and out_view is None,
                )
            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_searchsorted(cpu_only=False),
                    protect=op_protect | {out_id},
                )
                stats = stats + oom_stats
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=src_sid,
                    protect=op_protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _exec_searchsorted(cpu_only=True)
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=src_sid,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=out_view is None,
                    )
                raise

        return None

    @staticmethod
    def _is_valid_safetensors_path(resolved_path: Path, *, from_hf: bool) -> bool:
        """Return whether ``resolved_path`` is an allowed safetensors file or HF cache blob.

        Args:
            resolved_path: Resolved candidate file path.
            from_hf: Whether the path was returned by ``huggingface_hub.hf_hub_download``.

        Returns:
            ``True`` if the file has a ``.safetensors`` suffix or is a resolved HF blob.
        """
        if resolved_path.suffix.lower() == ".safetensors":
            return True
        if from_hf:
            return True
        return len(resolved_path.name) >= 32 and (
            resolved_path.parent.name == "blobs" or resolved_path.parent.parent.name == "blobs"
        )

    def _check_allowed_load_roots(self, candidate: Path) -> None:
        """Enforce ``self.allowed_load_roots`` when configured on the worker.

        Args:
            candidate: Resolved path to validate.

        Raises:
            PermissionError: If ``allowed_load_roots`` is set and ``candidate`` escapes all roots.
        """
        if self.allowed_load_roots is None:
            return
        if not any(candidate.is_relative_to(root) for root in self.allowed_load_roots):
            raise PermissionError(f"Safetensors path {candidate} is outside allowed_load_roots")

    def _resolve_worker_shard_path(self, desc: dict[str, Any]) -> Path | None:
        """Resolve a ``LOAD_SHARDS`` descriptor path locally or via HuggingFace Hub cache.

        Args:
            desc: Shard descriptor dictionary from ``LOAD_SHARDS``.

        Returns:
            Validated local :class:`Path`, or ``None`` if the file is absent locally
            so the controller should fall back to chunked streaming.

        Raises:
            PermissionError: If the path falls outside ``allowed_load_roots``.
            ValueError: If an existing path is not a regular ``.safetensors`` file.
        """
        raw_path = str(desc["path"])
        cand = Path(raw_path).expanduser()
        if cand.exists():
            resolved = cand.resolve()
            self._check_allowed_load_roots(resolved)
            st = resolved.stat()
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Safetensors path is not a regular file: {resolved}")
            is_safetensors_symlink = bool(desc.get("hf_repo_id")) or cand.suffix.lower() == ".safetensors"
            if not self._is_valid_safetensors_path(resolved, from_hf=is_safetensors_symlink):
                raise ValueError(f"Invalid safetensors file suffix: {resolved}")
            return resolved

        hf_repo_id = desc.get("hf_repo_id")
        hf_filename = desc.get("hf_filename")
        if hf_repo_id and hf_filename:
            hf_rev = str(desc["hf_revision"]) if desc.get("hf_revision") is not None else None
            hf_local_only = bool(desc.get("hf_local_files_only", False))
            cache_key = (str(hf_repo_id), hf_rev, str(hf_filename), hf_local_only)
            resolved_hf = self._hf_file_cache.get(cache_key)
            if resolved_hf is None or not resolved_hf.exists():
                try:
                    hf_hub: Any = importlib.import_module("huggingface_hub")
                    dl_path = hf_hub.hf_hub_download(
                        repo_id=str(hf_repo_id),
                        filename=str(hf_filename),
                        revision=hf_rev,
                        local_files_only=hf_local_only,
                    )
                    resolved_hf = Path(dl_path).resolve()
                    self._hf_file_cache[cache_key] = resolved_hf
                except Exception as exc:
                    logger.debug(
                        "Worker %s HF resolution failed for %s/%s: %s",
                        self.name,
                        hf_repo_id,
                        hf_filename,
                        exc,
                    )
                    resolved_hf = None
            if resolved_hf is not None and resolved_hf.exists():
                self._check_allowed_load_roots(resolved_hf)
                st = resolved_hf.stat()
                if not stat.S_ISREG(st.st_mode):
                    raise ValueError(f"Safetensors path is not a regular file: {resolved_hf}")
                if not self._is_valid_safetensors_path(resolved_hf, from_hf=True):
                    raise ValueError(f"Invalid safetensors file suffix: {resolved_hf}")
                return resolved_hf

        self._check_allowed_load_roots(cand.resolve(strict=False))
        return None

    def _commit_loaded_host_locked(
        self,
        sid: int,
        host: torch.Tensor,
        nbytes_out: int,
        target_tier: MemoryTier,
        rec_req: dict[str, Any],
    ) -> tuple[MemoryTier, TierMoveStats]:
        """Commit a staged CPU host tensor into Tier-0 or Tier-1 under ``self.lock``.

        Args:
            sid: Destination shard identifier.
            host: Staged CPU tensor with final shape and dtype.
            nbytes_out: Output tensor byte footprint.
            target_tier: Target tier (``TIER0`` or ``TIER1``).
            rec_req: Shard metadata dictionary used for OOM fallback placement.

        Returns:
            Tuple of ``(actual_tier, movement_stats)``.
        """
        if target_tier == MemoryTier.TIER1:
            self.store._make_ram_room(nbytes_out, protect={sid})
            self.store.put_tier1(sid, host, count_direct=True)
            return self.store.tier_of(sid), TierMoveStats()
        stats = self.store.evict_for_budget(nbytes_out, protect={sid})
        dev = self._target_device(host.dtype)
        if dev.type == Backend.CPU:
            dev_t = host
        else:
            is_pinned = self.store._is_tensor_pinned(host)
            try:
                dev_t, oom_stats = self._run_with_oom_retry_locked(
                    lambda: host.to(device=dev, non_blocking=(dev.type == Backend.CUDA and is_pinned)),
                    protect={sid},
                )
                stats = stats + oom_stats
            except Exception as exc:
                if not _is_oom_error(exc) or not self.store.host_tier_enabled:
                    raise
                stats = stats + self._store_shard_locked(
                    sid,
                    host,
                    rec_req,
                    protect={sid},
                    force_tier1=True,
                    count_direct_tier1=True,
                )
                return self.store.tier_of(sid), stats
        if dev_t is host:
            stats = stats + self.store.put_tier0(sid, host, protect={sid})
        else:
            stats = stats + self.store.put_tier0(sid, dev_t, protect={sid})
            del host
        return self.store.tier_of(sid), stats

    def _store_loaded_view_locked(
        self,
        sid: int,
        shape: tuple[int, ...],
        final_dtype: torch.dtype,
        src_view: torch.Tensor,
        target_tier: MemoryTier,
        rec_req: dict[str, Any],
    ) -> tuple[MemoryTier, TierMoveStats]:
        """Materialize a safetensors slice view into the selected worker memory tier.

        Args:
            sid: Destination shard identifier.
            shape: Final shard shape.
            final_dtype: Final shard dtype (may differ from the file dtype).
            src_view: Source tensor slice for this shard (from ``safetensors.safe_open``).
            target_tier: Desired target memory tier.
            rec_req: Shard metadata dictionary used for OOM fallback placement.

        Returns:
            Tuple of ``(actual_tier, movement_stats)``.
        """
        nbytes_out = ShardStore._shape_nbytes(shape, final_dtype)
        stats = TierMoveStats()
        if target_tier == MemoryTier.TIER2:
            self.store.put_tier2_from_source(sid, shape, final_dtype, src_view)
            return self.store.tier_of(sid), stats
        if target_tier == MemoryTier.TIER1:
            self.store._make_ram_room(nbytes_out, protect={sid})
        host = self.store._alloc_host_tensor(shape, final_dtype)
        self.store._copy_tensor_into(host, src_view)
        del src_view
        return self._commit_loaded_host_locked(sid, host, nbytes_out, target_tier, rec_req)

    def _load_shards(self, req: dict[str, Any]) -> dict[str, Any]:
        """Load assigned safetensors row slices without holding ``self.lock`` during file I/O.

        Opens each unique resolved file once per RPC chunk, slices and casts outside
        ``self.lock``, and acquires ``self.lock`` only for budget checks and shard commits.

        Args:
            req: Parsed ``LOAD_SHARDS`` request containing a ``shards`` descriptor list.

        Returns:
            Response dictionary with per-shard tier results (or ``missing_file``
            markers) and aggregated movement stats.

        Raises:
            ValueError: If the request descriptor list or any shard specification is invalid.
        """
        specs = req.get("shards")
        if not isinstance(specs, list):
            raise ValueError("LOAD_SHARDS requires a list of shard descriptors")
        total_stats = TierMoveStats()
        results_by_idx: dict[int, dict[str, Any]] = {}
        groups: dict[Path, list[tuple[int, dict[str, Any], tuple[int, ...], torch.dtype, int]]] = {}
        for idx, desc in enumerate(specs):
            if not isinstance(desc, dict):
                raise ValueError("LOAD_SHARDS entries must be descriptor dictionaries")
            sid = int(desc["shard_id"])
            shape = tuple(int(d) for d in desc["shape"])
            final_dtype = name_to_dtype(desc["dtype"])
            nbytes_out = ShardStore._shape_nbytes(shape, final_dtype)
            resolved = self._resolve_worker_shard_path(desc)
            if resolved is None:
                results_by_idx[idx] = {
                    "shard_id": sid,
                    "missing_file": True,
                    "path": str(desc["path"]),
                }
                continue
            groups.setdefault(resolved, []).append((idx, desc, shape, final_dtype, nbytes_out))

        for resolved_path, group_items in groups.items():
            with safe_open(str(resolved_path), framework="pt", device=str(Backend.CPU)) as fh:
                for idx, desc, shape, final_dtype, nbytes_out in group_items:
                    sid = int(desc["shard_id"])
                    tensor_name = str(desc["name"])
                    start = int(desc.get("start", 0))
                    end = int(desc.get("end", 0))
                    src_view: torch.Tensor
                    if len(shape) == 0:
                        src_view = fh.get_tensor(tensor_name)
                    else:
                        src_view = fh.get_slice(tensor_name)[start:end]
                    if tuple(int(d) for d in src_view.shape) != shape:
                        raise ValueError(
                            f"LOAD_SHARDS shard {sid} shape mismatch from {tensor_name!r} in {resolved_path}: "
                            f"got {tuple(src_view.shape)}, expected {shape}"
                        )
                    with self.lock:
                        self._remove_shard_locked(sid)
                        target_tier = self._choose_target_tier_locked(nbytes_out, desc.get("tier"))
                        if target_tier == MemoryTier.TIER2:
                            self.store._check_tier2_budget(nbytes_out)
                        elif target_tier == MemoryTier.TIER1:
                            self.store._make_ram_room(nbytes_out, protect={sid})
                    rec_req = {
                        "storage_id": desc.get("storage_id"),
                        "session_id": desc.get("session_id"),
                        "owner_pid": desc.get("owner_pid"),
                        "start": desc.get("start"),
                        "end": desc.get("end"),
                        "tier": str(target_tier),
                    }
                    if target_tier == MemoryTier.TIER2:
                        entry = self.store._create_tier2_entry(sid, shape, final_dtype, fallocate=True)
                        assert entry.tensor is not None
                        try:
                            src_copy = src_view if tuple(src_view.shape) == shape else src_view.reshape(shape)
                            self.store._copy_tensor_into(entry.tensor, src_copy.detach())
                            del src_view, src_copy
                            with self.lock:
                                self.store._check_tier2_budget(entry.nbytes)
                                self.store.tier0.pop(sid, None)
                                self.store.tier1.pop(sid, None)
                                self.store._discard_tier2_entry(sid)
                                self.store.tier2[sid] = entry
                                self._on_shard_tier_change_locked(sid, MemoryTier.TIER2)
                                self._record_shard_meta(sid, entry.tensor, rec_req, tier=MemoryTier.TIER2)
                        except Exception:
                            entry.close(unlink=True)
                            raise
                        actual_tier = MemoryTier.TIER2
                        stats = TierMoveStats()
                    else:
                        host = self.store._alloc_host_tensor(shape, final_dtype)
                        self.store._copy_tensor_into(host, src_view)
                        del src_view
                        with self.lock:
                            actual_tier, stats = self._commit_loaded_host_locked(
                                sid, host, nbytes_out, target_tier, rec_req
                            )
                            self._record_shard_meta(sid, self.store[sid], rec_req, tier=actual_tier)
                    total_stats = total_stats + stats
                    results_by_idx[idx] = {
                        "shard_id": sid,
                        "tier": str(actual_tier),
                        "nbytes": nbytes_out,
                    }
        return {
            "ok": True,
            "results": [results_by_idx[i] for i in range(len(specs))],
            **total_stats.to_rpc_fields(),
        }

    def _load_shards_locked(self, req: dict[str, Any]) -> dict[str, Any]:
        """Delegate ``LOAD_SHARDS`` execution to :meth:`_load_shards`.

        Args:
            req: Parsed ``LOAD_SHARDS`` request dictionary.

        Returns:
            Response dictionary with per-shard tier results and movement stats.
        """
        return self._load_shards(req)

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
        try:
            cmd = RpcCommand(req["cmd"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Unknown RPC command: {req.get('cmd')}") from exc

        if cmd == RpcCommand.PING:
            return {
                "ok": True,
                "name": self.name,
                "backend": self.backend,
                "wire_capabilities": self.wire_capabilities(),
            }, b""

        if cmd == RpcCommand.INFO:
            return self._info(), b""

        if cmd == RpcCommand.LOAD_SHARDS:
            return self._load_shards_locked(req), b""
        if cmd == RpcCommand.P2P_CONFIGURE:
            return self.peer_table.configure(req), b""
        if cmd == RpcCommand.P2P_STATUS:
            return {"ok": True, **self.peer_table.status()}, b""
        if cmd in P2P_JOB_COMMANDS:
            future = p2p.launch_p2p_job(self, cmd, req)
            if bool(req.get("async", False)):
                return {"ok": True, "accepted": True, "job_id": future.job_id}, b""
            try:
                wait_timeout = req.get("wait_timeout_s")
                result = future.wait(timeout_s=float(wait_timeout) if wait_timeout is not None else None)
                return result, b""
            finally:
                with self._p2p_futures_lock:
                    self._p2p_futures.pop(future.job_id, None)
        if cmd == RpcCommand.P2P_WAIT:
            raw_ids = req.get("job_ids", [])
            if not isinstance(raw_ids, list):
                raise ValueError("P2P_WAIT requires a list of job_ids")
            wait_timeout = req.get("timeout_s")
            poll_s = req.get("poll_s")
            result = p2p.wait_p2p_jobs(
                self,
                [str(job_id) for job_id in raw_ids],
                timeout_s=float(wait_timeout) if wait_timeout is not None else None,
                poll_s=float(poll_s) if poll_s is not None else None,
            )
            return result, b""
        if cmd == RpcCommand.P2P_ABORT:
            raw_ids = req.get("job_ids", [])
            if not isinstance(raw_ids, list):
                raise ValueError("P2P_ABORT requires a list of job_ids")
            return p2p.abort_p2p_jobs(
                self,
                [str(job_id) for job_id in raw_ids],
                str(req.get("error", "aborted")),
            ), b""

        with self.lock:
            if cmd == RpcCommand.BATCH:
                commands = req.get("commands")
                if not isinstance(commands, list):
                    raise ValueError("BATCH requires a list of command dicts")
                completed = 0
                stat_keys = (
                    "evicted",
                    "evictions_delta",
                    "promotions_delta",
                    "dma_to_tier1_bytes",
                    "dma_to_tier0_bytes",
                    "tier0_to_tier2_bytes",
                    "tier2_to_tier0_bytes",
                )
                agg_stats: dict[str, int] = {}
                for idx, sub_req in enumerate(commands):
                    if not isinstance(sub_req, dict) or "cmd" not in sub_req:
                        raise ValueError(f"BATCH entry {idx} must be a dict with 'cmd'")
                    try:
                        sub_cmd = RpcCommand(sub_req["cmd"])
                    except ValueError:
                        sub_cmd = None
                    if sub_cmd in NON_BATCHABLE_COMMANDS or sub_cmd == RpcCommand.BATCH:
                        raise ValueError(f"Command {sub_req['cmd']!r} is not allowed inside BATCH")
                    try:
                        sub_resp, _ = self.handle(sub_req, b"")
                    except Exception as exc:
                        err_resp: dict[str, Any] = {
                            "ok": False,
                            "batch_error": True,
                            "failed_index": idx,
                            "completed": completed,
                            "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(),
                            **agg_stats,
                        }
                        return err_resp, b""
                    for skey in stat_keys:
                        sval = sub_resp.get(skey, 0)
                        if isinstance(sval, int) and not isinstance(sval, bool) and sval > 0:
                            agg_stats[skey] = agg_stats.get(skey, 0) + sval
                    if not sub_resp.get("ok", True):
                        err_resp = {
                            "ok": False,
                            "batch_error": True,
                            "failed_index": idx,
                            "completed": completed,
                            "error": str(sub_resp.get("error", "unknown error")),
                            "traceback": str(sub_resp.get("traceback", "")),
                            **agg_stats,
                        }
                        return err_resp, b""
                    completed += 1
                batch_resp: dict[str, Any] = {"ok": True, "batch": True, "count": completed, **agg_stats}
                return batch_resp, b""

            if cmd == RpcCommand.PREFETCH:
                raw_ids = req.get("shard_ids", [])
                if not isinstance(raw_ids, list):
                    raise ValueError("PREFETCH requires a list of shard_ids")
                shard_ids = [int(s) for s in raw_ids]
                queued = self.prefetch_shards(shard_ids)
                return {"ok": True, "queued": queued}, b""

            if cmd == RpcCommand.REGISTER_SESSION:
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

            if cmd == RpcCommand.HEARTBEAT:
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

            if cmd == RpcCommand.UNREGISTER_SESSION:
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

            if cmd == RpcCommand.LIST_SHARDS:
                return {
                    "ok": True,
                    "worker": self.name,
                    "backend": self.backend,
                    "pid": os.getpid(),
                    "shards": self._list_shards_locked(),
                    "sessions": self._sessions_summary_locked(),
                }, b""

            if cmd == RpcCommand.GC:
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
                    nbytes = self._remove_shard_locked(sid)
                    if nbytes is not None:
                        freed += 1
                        freed_bytes += nbytes
                if bool(req.get("empty_cache", True)) or freed > 0:
                    self._release_gpu_memory_locked()
                return {
                    "ok": True,
                    "freed": freed,
                    "freed_bytes": freed_bytes,
                    "remaining_shards": len(self.shards),
                }, b""

            if cmd == RpcCommand.ALLOC_EMPTY:
                sid = int(req["shard_id"])
                shape = tuple(int(d) for d in req["shape"])
                dtype = name_to_dtype(req["dtype"])
                self._remove_shard_locked(sid)
                need_bytes = ShardStore._shape_nbytes(shape, dtype)
                stats = TierMoveStats()
                target_tier = self._choose_target_tier_locked(need_bytes, req.get("tier"))
                if target_tier == MemoryTier.TIER2:
                    tensor = self.store.alloc_tier2(sid, shape, dtype)
                    self._record_shard_meta(sid, tensor, req, tier=MemoryTier.TIER2)
                elif target_tier == MemoryTier.TIER1:
                    tensor = self.store.alloc_tier1(sid, shape, dtype)
                    actual = self.store.tier_of(sid)
                    self._record_shard_meta(sid, tensor, req, tier=actual)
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
                        if self.store.host_tier_enabled and _is_oom_error(exc):
                            tensor = self.store.alloc_tier1(sid, shape, dtype)
                            self._record_shard_meta(sid, tensor, req, tier=self.store.tier_of(sid))
                        else:
                            raise
                resp: dict[str, Any] = {"ok": True, **stats.to_rpc_fields()}
                return resp, b""

            if cmd == RpcCommand.PUT:
                sid = int(req["shard_id"])
                shape = tuple(int(d) for d in req["shape"])
                dtype = name_to_dtype(req["dtype"])
                cpu_t = unpack_tensor(payload, shape, req["dtype"])
                self._remove_shard_locked(sid)
                need_bytes = self._nbytes(cpu_t)
                from_wire_payload = isinstance(payload, transport.WirePayload) and len(payload) > 0
                oversized_cpu = need_bytes > 0 and cpu_t.untyped_storage().nbytes() > need_bytes
                detach_cpu = from_wire_payload or oversized_cpu
                stats = TierMoveStats()
                target_tier = self._choose_target_tier_locked(need_bytes, req.get("tier"))
                if target_tier == MemoryTier.TIER2:
                    self.store.put_tier2(sid, cpu_t)
                    self._record_shard_meta(sid, self.store[sid], req, tier=MemoryTier.TIER2)
                elif target_tier == MemoryTier.TIER1:
                    self.store.put_tier1(sid, cpu_t, count_direct=True, detach_staging=detach_cpu)
                    self._record_shard_meta(sid, self.store[sid], req, tier=self.store.tier_of(sid))
                else:
                    stats = self.store.evict_for_budget(need_bytes, protect={sid})
                    dev = self._target_device(dtype)
                    need_cpu_clone = dev.type == Backend.CPU and detach_cpu
                    try:
                        tensor, oom_stats = self._run_with_oom_retry_locked(
                            lambda: cpu_t.clone() if need_cpu_clone else cpu_t.to(device=dev),
                            protect={sid},
                        )
                        stats = stats + oom_stats
                        stats = stats + self._store_shard_locked(sid, tensor, req, protect={sid})
                    except Exception as exc:
                        if self.store.host_tier_enabled and _is_oom_error(exc):
                            self.store.put_tier1(sid, cpu_t, count_direct=True, detach_staging=detach_cpu)
                            self._record_shard_meta(sid, self.store[sid], req, tier=self.store.tier_of(sid))
                        else:
                            raise
                resp = {"ok": True, "tier": str(self._shard_tier(sid)), **stats.to_rpc_fields()}
                return resp, b""

            if cmd == RpcCommand.GET:
                sid = int(req["shard_id"])
                t = self.store[sid]
                if sid in self.store.tier0:
                    self.store.tier0.move_to_end(sid)
                    self._sync_device()
                raw = pack_tensor_payload(t, copy=True)
                return {
                    "ok": True,
                    "shape": list(t.shape),
                    "dtype": dtype_to_name(t.dtype),
                    "tier": self._shard_tier(sid),
                }, raw

            if cmd == RpcCommand.GET_SLICE:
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
                }, pack_tensor_payload(sub, copy=True)

            if cmd == RpcCommand.FREE:
                freed = 0
                freed_bytes = 0
                shard_ids = req.get("shard_ids", [])
                for sid in shard_ids:
                    nbytes = self._remove_shard_locked(int(sid))
                    if nbytes is not None:
                        freed += 1
                        freed_bytes += nbytes
                if len(shard_ids) == 0 or req.get("empty_cache") or freed_bytes >= 1024 * 1024:
                    self._release_gpu_memory_locked()
                return {"ok": True, "freed": freed}, b""

            if cmd == RpcCommand.COPY_SHARD:
                src_id = int(req["src_id"])
                dst_id = int(req["dst_id"])
                src, stats = self.store.ensure_in_vram(src_id, protect={src_id})
                src_nbytes = self._nbytes(src)
                if self._is_host_tier_locked(src_id) or (
                    self.store.host_tier_enabled and not self.store.fits_in_tier0(src_nbytes)
                ):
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
                        if self.store.host_tier_enabled and _is_oom_error(exc):
                            out = self.store[src_id].detach().to(Backend.CPU).clone()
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

            if cmd == RpcCommand.INPLACE_INIT:
                sid = int(req["shard_id"])
                try:
                    init_op = InplaceInitOp(req["op"])
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"Unknown INPLACE_INIT op: {req.get('op')}") from exc
                t, stats = self.store.ensure_in_vram(sid, protect={sid})
                if init_op == InplaceInitOp.ZERO:
                    t.zero_()
                elif init_op == InplaceInitOp.FILL:
                    t.fill_(req["value"])
                elif init_op == InplaceInitOp.NORMAL:
                    t.normal_(mean=float(req.get("mean", 0.0)), std=float(req.get("std", 1.0)))
                elif init_op == InplaceInitOp.UNIFORM:
                    t.uniform_(float(req.get("a", 0.0)), float(req.get("b", 1.0)))
                else:
                    raise ValueError(f"Unknown INPLACE_INIT op: {init_op}")
                resp = {"ok": True, **stats.to_rpc_fields()}
                return resp, b""

            if cmd == RpcCommand.UNARY:
                in_id = int(req["in_id"])
                out_id = int(req["out_id"])
                try:
                    unary_op = UnaryOp(req["op"])
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"Unknown UNARY op: {req.get('op')}") from exc
                in_view = req.get("in_view")
                out_view = req.get("out_view")
                inplace = bool(req.get("inplace", False))
                op_protect = {in_id} | ({out_id} if out_view is not None else set())
                x, base_x, stats = self._promote_with_view_locked(in_id, in_view, op_protect)
                if inplace and in_view is not None and not base_x.is_contiguous():
                    raise ValueError("In-place UNARY on a view requires contiguous base shard storage")
                in_tier1 = self._is_host_tier_locked(in_id)
                out_elem_sz = torch.empty((), dtype=name_to_dtype(req["dtype"])).element_size() if unary_op == UnaryOp.CAST else x.element_size()
                est_out_bytes = 0 if ((inplace and out_id == in_id) or out_view is not None) else int(x.numel() * out_elem_sz)

                if in_tier1 or (not inplace and out_view is None and self.store.host_tier_enabled and not self.store.fits_in_tier0(est_out_bytes)):
                    base_cpu = base_x if base_x.device.type == Backend.CPU else base_x.detach().to(Backend.CPU)
                    x_cpu = self._materialize_view(base_cpu, in_view)
                    out = self._exec_unary_op(unary_op, x_cpu, req, cpu_target=True)
                    keep_tier1 = self.store.host_tier_enabled and (
                        (in_tier1 and inplace and out_id == in_id)
                        or (out_view is not None and self._is_host_tier_locked(out_id))
                        or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                    )
                    store_t = base_cpu if (inplace and in_view is not None and out_id == in_id) else out
                    if out_view is None and not keep_tier1 and store_t.device.type == Backend.CPU:
                        target_dev = self._target_device(out.dtype)
                        if target_dev.type != Backend.CPU:
                            store_t = store_t.to(device=target_dev)
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=in_id,
                        protect=op_protect,
                        stats=stats,
                        store_tensor=store_t,
                        force_tier1=keep_tier1,
                        count_direct_tier1=keep_tier1 and not (inplace and out_id == in_id) and out_view is None,
                    )

                if est_out_bytes > 0:
                    stats = stats + self.store.evict_for_budget(est_out_bytes, protect={in_id, out_id})

                def _run_unary_gpu() -> tuple[torch.Tensor, torch.Tensor]:
                    cur_base = self.store[in_id]
                    cur_x = self._materialize_view(cur_base, in_view)
                    return self._exec_unary_op(unary_op, cur_x, req, cpu_target=False), cur_base

                try:
                    (out, cur_base), oom_stats = self._run_with_oom_retry_locked(
                        _run_unary_gpu,
                        protect={in_id, out_id},
                    )
                    stats = stats + oom_stats
                    store_t = cur_base if (inplace and in_view is not None and out_id == in_id) else out
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=in_id,
                        protect=op_protect,
                        stats=stats,
                        store_tensor=store_t,
                    )
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        base_cpu = self.store[in_id].detach().to(Backend.CPU)
                        x_cpu = self._materialize_view(base_cpu, in_view)
                        out = self._exec_unary_op(unary_op, x_cpu, req, cpu_target=True)
                        store_t = base_cpu if (inplace and in_view is not None and out_id == in_id) else out
                        return self._write_result_to_out_locked(
                            out_id,
                            out,
                            req,
                            out_view=out_view,
                            src_sid=in_id,
                            protect=op_protect,
                            stats=stats,
                            store_tensor=store_t,
                            force_tier1=True,
                            count_direct_tier1=not (inplace and out_id == in_id) and out_view is None,
                        )
                    raise

            if cmd == RpcCommand.BINARY:
                a_id = req.get("a_id")
                b_id = req.get("b_id")
                out_id = int(req["out_id"])
                try:
                    bin_op = BinaryOp(req["op"])
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"Unknown BINARY op: {req.get('op')}") from exc
                inplace = bool(req.get("inplace", False))
                a_view = req.get("a_view")
                b_view = req.get("b_view")
                out_view = req.get("out_view")
                protect = ({int(a_id)} if a_id is not None else set()) | ({int(b_id)} if b_id is not None else set())
                op_protect = protect | ({out_id} if out_view is not None else set())
                stats = self._ensure_many_locked(sorted(protect), op_protect)
                any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

                a_base: torch.Tensor | None = None
                a_mat: torch.Tensor | None = None
                if a_id is not None:
                    a_base = self.shards[int(a_id)]
                    if inplace and a_view is not None and not a_base.is_contiguous():
                        raise ValueError("In-place BINARY on a view requires contiguous base shard storage")
                    a_mat = self._materialize_view(a_base, a_view)
                b_mat: torch.Tensor | None = None
                if b_id is not None:
                    b_mat = self._materialize_view(self.shards[int(b_id)], b_view)

                if a_id is not None:
                    src_sid = int(a_id)
                else:
                    assert b_id is not None
                    src_sid = int(b_id)
                ref_tensor = a_mat if a_mat is not None else b_mat
                assert ref_tensor is not None
                est_out_bytes = 0 if ((inplace and a_id is not None and out_id == int(a_id)) or out_view is not None) else self._nbytes(ref_tensor)
                est_need = est_out_bytes + (len(payload) if (a_id is None or b_id is None) else 0)

                if any_tier1 or (not inplace and out_view is None and (self.store.host_tier_enabled or self.store.tier2_enabled) and not self.store.fits_in_tier0(est_out_bytes)):
                    a_cpu_base = (
                        a_base if a_base.device.type == Backend.CPU else a_base.detach().to(Backend.CPU)
                    ) if a_base is not None else None
                    a_cpu = (
                        self._materialize_view(a_cpu_base, a_view)
                        if a_cpu_base is not None
                        else unpack_tensor(payload, req["a_shape"], req["a_dtype"])
                    )
                    if b_id is not None:
                        b_base_cur = self.shards[int(b_id)]
                        b_cpu_base = b_base_cur if b_base_cur.device.type == Backend.CPU else b_base_cur.detach().to(Backend.CPU)
                        b_cpu = self._materialize_view(b_cpu_base, b_view)
                    else:
                        b_cpu = unpack_tensor(payload, req["b_shape"], req["b_dtype"])
                    out = self._exec_binary_op(bin_op, a_cpu, b_cpu, req)
                    keep_tier1 = (self.store.host_tier_enabled or self.store.tier2_enabled) and (
                        (a_id is not None and (self._is_host_tier_locked(int(a_id))) and inplace and out_id == int(a_id))
                        or (out_view is not None and self._is_host_tier_locked(out_id))
                        or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                    )
                    store_t = (
                        a_cpu_base
                        if (inplace and a_view is not None and a_id is not None and out_id == int(a_id) and a_cpu_base is not None)
                        else out
                    )
                    if out_view is None and not keep_tier1 and store_t.device.type == Backend.CPU:
                        target_dev = self._target_device(out.dtype)
                        if target_dev.type != Backend.CPU:
                            store_t = store_t.to(device=target_dev)
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=src_sid,
                        protect=op_protect,
                        stats=stats,
                        store_tensor=store_t,
                        force_tier1=keep_tier1,
                        count_direct_tier1=keep_tier1 and not (inplace and a_id is not None and out_id == int(a_id)) and out_view is None,
                    )

                if est_need > 0:
                    stats = stats + self.store.evict_for_budget(est_need, protect=op_protect | {out_id})

                def _run_binary_gpu() -> tuple[torch.Tensor, torch.Tensor | None]:
                    cur_a_base: torch.Tensor | None = None
                    if a_id is not None:
                        cur_a_base = self.shards[int(a_id)]
                        cur_a = self._materialize_view(cur_a_base, a_view)
                    else:
                        cur_a = None
                    if b_id is not None:
                        cur_b = self._materialize_view(self.shards[int(b_id)], b_view)
                    else:
                        cur_b = None
                    if cur_a is None:
                        assert cur_b is not None
                        cur_a = unpack_tensor(payload, req["a_shape"], req["a_dtype"]).to(device=cur_b.device)
                    elif cur_b is None:
                        cur_b = unpack_tensor(payload, req["b_shape"], req["b_dtype"]).to(device=cur_a.device)
                    if cur_a.device != cur_b.device:
                        if bin_op == BinaryOp.MASKED_FILL_SCALAR:
                            cur_b = cur_b.to(cur_a.device)
                        else:
                            target_dev = self._target_device(torch.result_type(cur_a, cur_b))
                            if cur_a.device != target_dev:
                                cur_a = cur_a.to(target_dev)
                            if cur_b.device != target_dev:
                                cur_b = cur_b.to(target_dev)
                    return self._exec_binary_op(bin_op, cur_a, cur_b, req), cur_a_base

                try:
                    (out, cur_a_base), oom_stats = self._run_with_oom_retry_locked(
                        _run_binary_gpu,
                        protect=op_protect | {out_id},
                    )
                    stats = stats + oom_stats
                    store_t = (
                        cur_a_base
                        if (inplace and a_view is not None and a_id is not None and out_id == int(a_id) and cur_a_base is not None)
                        else out
                    )
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=src_sid,
                        protect=op_protect,
                        stats=stats,
                        store_tensor=store_t,
                    )
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        a_cpu_base = (
                            self.shards[int(a_id)].detach().to(Backend.CPU) if a_id is not None else None
                        )
                        a_cpu = (
                            self._materialize_view(a_cpu_base, a_view)
                            if a_cpu_base is not None
                            else unpack_tensor(payload, req["a_shape"], req["a_dtype"])
                        )
                        if b_id is not None:
                            b_cpu = self._materialize_view(self.shards[int(b_id)].detach().to(Backend.CPU), b_view)
                        else:
                            b_cpu = unpack_tensor(payload, req["b_shape"], req["b_dtype"])
                        out = self._exec_binary_op(bin_op, a_cpu, b_cpu, req)
                        store_t = (
                            a_cpu_base
                            if (inplace and a_view is not None and a_id is not None and out_id == int(a_id) and a_cpu_base is not None)
                            else out
                        )
                        return self._write_result_to_out_locked(
                            out_id,
                            out,
                            req,
                            out_view=out_view,
                            src_sid=src_sid,
                            protect=op_protect,
                            stats=stats,
                            store_tensor=store_t,
                            force_tier1=True,
                            count_direct_tier1=not (inplace and a_id is not None and out_id == int(a_id)) and out_view is None,
                        )
                    raise

            if cmd == RpcCommand.TERNARY:
                a_id = req.get("a_id")
                b_id = req.get("b_id")
                c_id = req.get("c_id")
                out_id = int(req["out_id"])
                try:
                    ternary_op = TernaryOp(req["op"])
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"Unknown TERNARY op: {req.get('op')}") from exc
                inplace = bool(req.get("inplace", False))
                a_view = req.get("a_view")
                out_view = req.get("out_view")
                protect = {int(s) for s in (a_id, b_id, c_id) if s is not None}
                op_protect = protect | ({out_id} if out_view is not None else set())
                stats = self._ensure_many_locked(sorted(protect), op_protect)
                any_host = any(self._is_host_tier_locked(sid) for sid in protect)

                def _exec_ternary(*, cpu_only: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
                    comp_dev = torch.device(Backend.CPU) if cpu_only else self.shards[next(iter(protect))].device
                    a_base_cur: torch.Tensor | None = None
                    offset = 0
                    if a_id is not None:
                        a_base_cur = self.shards[int(a_id)]
                        if cpu_only and a_base_cur.device.type != Backend.CPU:
                            a_base_cur = a_base_cur.detach().to(Backend.CPU)
                        if inplace and a_view is not None and not a_base_cur.is_contiguous():
                            raise ValueError("In-place TERNARY on a view requires contiguous base shard storage")
                        a_t = self._materialize_view(a_base_cur, a_view)
                        if not cpu_only and a_t.device != comp_dev:
                            a_t = a_t.to(device=comp_dev)
                    else:
                        a_loaded, offset = self._unpack_payload_part(
                            payload, offset, int(req["a_nbytes"]), req["a_shape"], req["a_dtype"], comp_dev
                        )
                        assert a_loaded is not None
                        a_t = a_loaded

                    b_t, offset = self._load_tensor_or_payload_locked(
                        int(b_id) if b_id is not None else None,
                        req.get("b_view"),
                        payload,
                        offset,
                        int(req.get("b_nbytes", 0)),
                        req.get("b_shape"),
                        req.get("b_dtype"),
                        target_dev=a_t.device,
                        cpu_only=cpu_only,
                    )
                    c_t, _ = self._load_tensor_or_payload_locked(
                        int(c_id) if c_id is not None else None,
                        req.get("c_view"),
                        payload,
                        offset,
                        int(req.get("c_nbytes", 0)),
                        req.get("c_shape"),
                        req.get("c_dtype"),
                        target_dev=a_t.device,
                        cpu_only=cpu_only,
                    )
                    assert b_t is not None and c_t is not None
                    if ternary_op == TernaryOp.ADDCMUL:
                        val = req.get("value", 1)
                        res = a_t.addcmul_(b_t, c_t, value=val) if inplace else torch.addcmul(a_t, b_t, c_t, value=val)
                    elif ternary_op == TernaryOp.ADDCDIV:
                        val = req.get("value", 1)
                        res = a_t.addcdiv_(b_t, c_t, value=val) if inplace else torch.addcdiv(a_t, b_t, c_t, value=val)
                    elif ternary_op == TernaryOp.WHERE:
                        res = torch.where(a_t, b_t, c_t)
                    else:
                        raise ValueError(f"Unknown TERNARY op: {ternary_op}")
                    return res, a_base_cur

                ref_sid = next(iter(protect))
                src_sid = int(a_id) if a_id is not None else ref_sid
                ref_t = self.shards[ref_sid]
                est_out_bytes = (
                    0
                    if ((inplace and a_id is not None and out_id == int(a_id)) or out_view is not None)
                    else self._nbytes(ref_t)
                )
                if any_host or (
                    not inplace
                    and out_view is None
                    and self.store.host_tier_enabled
                    and not self.store.fits_in_tier0(est_out_bytes)
                ):
                    out, a_base = _exec_ternary(cpu_only=True)
                    keep_host = self.store.host_tier_enabled and (
                        (a_id is not None and self._is_host_tier_locked(int(a_id)) and inplace and out_id == int(a_id))
                        or (out_view is not None and self._is_host_tier_locked(out_id))
                        or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                    )
                    store_t = (
                        a_base
                        if (inplace and a_view is not None and a_id is not None and out_id == int(a_id) and a_base is not None)
                        else out
                    )
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=src_sid,
                        protect=op_protect,
                        stats=stats,
                        store_tensor=store_t,
                        force_tier1=keep_host,
                        count_direct_tier1=keep_host and not (inplace and a_id is not None and out_id == int(a_id)) and out_view is None,
                    )

                if est_out_bytes > 0:
                    stats = stats + self.store.evict_for_budget(est_out_bytes, protect=op_protect | {out_id})
                try:
                    (out, a_base), oom_stats = self._run_with_oom_retry_locked(
                        lambda: _exec_ternary(cpu_only=False),
                        protect=op_protect | {out_id},
                    )
                    stats = stats + oom_stats
                    store_t = (
                        a_base
                        if (inplace and a_view is not None and a_id is not None and out_id == int(a_id) and a_base is not None)
                        else out
                    )
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=src_sid,
                        protect=op_protect,
                        stats=stats,
                        store_tensor=store_t,
                    )
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        out, a_base = _exec_ternary(cpu_only=True)
                        store_t = (
                            a_base
                            if (inplace and a_view is not None and a_id is not None and out_id == int(a_id) and a_base is not None)
                            else out
                        )
                        return self._write_result_to_out_locked(
                            out_id,
                            out,
                            req,
                            out_view=out_view,
                            src_sid=src_sid,
                            protect=op_protect,
                            stats=stats,
                            store_tensor=store_t,
                            force_tier1=True,
                            count_direct_tier1=not (inplace and a_id is not None and out_id == int(a_id)) and out_view is None,
                        )
                    raise

            if cmd == RpcCommand.REDUCE:
                in_id = int(req["in_id"])
                in_view = req.get("in_view")
                with_values = bool(req.get("with_values", False))
                _, _, stats = self._promote_with_view_locked(in_id, in_view, {in_id})
                if with_values:
                    try:
                        reduce_op = ReduceOp(req["op"])
                    except (KeyError, ValueError) as exc:
                        raise ValueError(f"Unknown REDUCE op: {req.get('op')}") from exc
                    if reduce_op not in (ReduceOp.ARGMAX, ReduceOp.ARGMIN):
                        raise ValueError(f"with_values=True only supported for ARGMAX/ARGMIN, got {reduce_op}")
                    dim = req.get("dim")

                    def _run_arg_with_vals(cur_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                        if dim is None:
                            flat = cur_x.reshape(-1)
                            idx = torch.argmax(flat) if reduce_op == ReduceOp.ARGMAX else torch.argmin(flat)
                            return flat[idx], idx
                        dim_int = int(dim[0]) if isinstance(dim, list) else int(dim)
                        if reduce_op == ReduceOp.ARGMAX:
                            return torch.max(cur_x, dim=dim_int, keepdim=True)
                        return torch.min(cur_x, dim=dim_int, keepdim=True)

                    try:
                        (vals, idxs), oom_stats = self._run_with_oom_retry_locked(
                            lambda: _run_arg_with_vals(self._materialize_view(self.store[in_id], in_view)),
                            protect={in_id},
                        )
                        stats = stats + oom_stats
                    except Exception as exc:
                        if self.store.host_tier_enabled and _is_oom_error(exc):
                            x_cpu = self._materialize_view(self.store[in_id].detach().to(Backend.CPU), in_view)
                            vals, idxs = _run_arg_with_vals(x_cpu)
                        else:
                            raise
                    if vals.device.type in (Backend.CUDA, Backend.MPS) or idxs.device.type in (Backend.CUDA, Backend.MPS):
                        self._sync_device()
                    val_raw = pack_tensor(vals)
                    idx_raw = pack_tensor(idxs)
                    resp = {
                        "ok": True,
                        "val_shape": list(vals.shape),
                        "val_dtype": dtype_to_name(vals.dtype),
                        "val_nbytes": len(val_raw),
                        "idx_shape": list(idxs.shape),
                        "idx_dtype": dtype_to_name(idxs.dtype),
                        "idx_nbytes": len(idx_raw),
                        **stats.to_rpc_fields(),
                    }
                    return resp, val_raw + idx_raw

                try:
                    out, oom_stats = self._run_with_oom_retry_locked(
                        lambda: self._run_reduce_op(self._materialize_view(self.store[in_id], in_view), req),
                        protect={in_id},
                    )
                    stats = stats + oom_stats
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        x_cpu = self._materialize_view(self.store[in_id].detach().to(Backend.CPU), in_view)
                        out = self._run_reduce_op(x_cpu, req)
                    else:
                        raise
                if out.device.type in (Backend.CUDA, Backend.MPS):
                    self._sync_device()
                resp = {
                    "ok": True,
                    "shape": list(out.shape),
                    "dtype": dtype_to_name(out.dtype),
                    **stats.to_rpc_fields(),
                }
                return resp, pack_tensor(out)

            if cmd == RpcCommand.REDUCE_TO_SHARD:
                in_id = int(req["in_id"])
                out_id = int(req["out_id"])
                in_view = req.get("in_view")
                out_view = req.get("out_view")
                op_protect = {in_id} | ({out_id} if out_view is not None else set())
                x, _, stats = self._promote_with_view_locked(in_id, in_view, op_protect)
                out = self._run_reduce_op(x, req)
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                )

            if cmd == RpcCommand.MM:
                a_id = int(req["a_id"])
                b_id = req.get("b_id")
                bias_id = req.get("bias_id")
                out_id = int(req["out_id"])
                try:
                    mm_op = MatmulOp(req.get("op", MatmulOp.MM))
                except ValueError as exc:
                    raise ValueError(f"Unknown MM op: {req.get('op')}") from exc
                a_view = req.get("a_view")
                b_view = req.get("b_view")
                bias_view = req.get("bias_view")
                out_view = req.get("out_view")
                protect = (
                    {a_id}
                    | ({int(b_id)} if b_id is not None else set())
                    | ({int(bias_id)} if bias_id is not None else set())
                )
                op_protect = protect | ({out_id} if out_view is not None else set())
                stats = self._ensure_many_locked(sorted(protect), op_protect)
                any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

                a_mat = self._materialize_view(self.shards[a_id], a_view)
                b_nbytes = int(req.get("b_nbytes", 0))
                if b_id is not None:
                    b_mat = self._materialize_view(self.shards[int(b_id)], b_view)
                    b_cols = int(b_mat.shape[1]) if b_mat.ndim >= 2 else 1
                else:
                    b_shape = req["b_shape"]
                    b_cols = int(b_shape[1]) if len(b_shape) >= 2 else 1
                est_out_bytes = 0 if out_view is not None else int(a_mat.shape[0]) * b_cols * a_mat.element_size()
                est_need = est_out_bytes + (len(payload) if b_id is None else 0)

                def _resolve_bias(target_dev: torch.device, target_dtype: torch.dtype) -> torch.Tensor:
                    if bias_id is not None:
                        raw_bias = self.shards[int(bias_id)]
                        bias_t = self._materialize_view(
                            raw_bias if raw_bias.device.type == target_dev.type else raw_bias.detach().to(target_dev),
                            bias_view,
                        )
                        if bias_t.device != target_dev or bias_t.dtype != target_dtype:
                            bias_t = bias_t.to(device=target_dev, dtype=target_dtype)
                        return bias_t
                    bias_raw = payload[b_nbytes:]
                    return unpack_tensor(bias_raw, req["bias_shape"], req["bias_dtype"]).to(device=target_dev)

                def _run_mm_on(a_cur: torch.Tensor, b_cur: torch.Tensor, target_dev: torch.device) -> torch.Tensor:
                    if mm_op == MatmulOp.MM:
                        return torch.mm(a_cur, b_cur)
                    if mm_op == MatmulOp.ADDMM:
                        bias = _resolve_bias(target_dev, a_cur.dtype)
                        beta = req.get("beta", 1)
                        alpha = req.get("alpha", 1)
                        return torch.addmm(bias, a_cur, b_cur, beta=beta, alpha=alpha)
                    raise ValueError(f"Unknown MM op: {mm_op}")

                if any_tier1 or (out_view is None and self.store.host_tier_enabled and not self.store.fits_in_tier0(est_out_bytes)):
                    a_cpu = self._materialize_view(
                        self.shards[a_id] if self.shards[a_id].device.type == Backend.CPU else self.shards[a_id].detach().to(Backend.CPU),
                        a_view,
                    )
                    if b_id is not None:
                        b_raw_t = self.shards[int(b_id)]
                        b_cpu = self._materialize_view(
                            b_raw_t if b_raw_t.device.type == Backend.CPU else b_raw_t.detach().to(Backend.CPU),
                            b_view,
                        )
                    else:
                        b_cpu = unpack_tensor(payload[:b_nbytes], req["b_shape"], req["b_dtype"])
                    out = _run_mm_on(a_cpu, b_cpu, torch.device(Backend.CPU))
                    keep_tier1 = self.store.host_tier_enabled and (
                        (out_view is not None and self._is_host_tier_locked(out_id))
                        or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                    )
                    if out_view is None and not keep_tier1:
                        out = out.to(device=self._target_device(out.dtype))
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=a_id,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=keep_tier1,
                        count_direct_tier1=keep_tier1 and out_view is None,
                    )

                if est_need > 0:
                    stats = stats + self.store.evict_for_budget(est_need, protect=op_protect | {out_id})

                def _run_mm_gpu() -> torch.Tensor:
                    cur_a = self._materialize_view(self.shards[a_id], a_view)
                    if b_id is not None:
                        cur_b = self._materialize_view(self.shards[int(b_id)], b_view)
                        if cur_b.device != cur_a.device:
                            cur_b = cur_b.to(cur_a.device)
                    else:
                        cur_b = unpack_tensor(payload[:b_nbytes], req["b_shape"], req["b_dtype"]).to(device=cur_a.device)
                    return _run_mm_on(cur_a, cur_b, cur_a.device)

                try:
                    out, oom_stats = self._run_with_oom_retry_locked(
                        _run_mm_gpu,
                        protect=op_protect | {out_id},
                    )
                    stats = stats + oom_stats
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=a_id,
                        protect=op_protect,
                        stats=stats,
                    )
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        a_cpu = self._materialize_view(self.shards[a_id].detach().to(Backend.CPU), a_view)
                        if b_id is not None:
                            b_cpu = self._materialize_view(self.shards[int(b_id)].detach().to(Backend.CPU), b_view)
                        else:
                            b_cpu = unpack_tensor(payload[:b_nbytes], req["b_shape"], req["b_dtype"])
                        out = _run_mm_on(a_cpu, b_cpu, torch.device(Backend.CPU))
                        return self._write_result_to_out_locked(
                            out_id,
                            out,
                            req,
                            out_view=out_view,
                            src_sid=a_id,
                            protect=op_protect,
                            stats=stats,
                            force_tier1=True,
                            count_direct_tier1=out_view is None,
                        )
                    raise

            llm_resp = (
                self._handle_shape_index_cmd_locked(cmd, req, payload)
                or self._handle_norm_softmax_cmd_locked(cmd, req, payload)
                or self._handle_attention_loss_opt_cmd_locked(cmd, req, payload)
                or self._handle_conv_fp8_cmd_locked(cmd, req, payload)
                or self._handle_qwen4_moe_ops_cmd_locked(cmd, req, payload)
            )
            if llm_resp is not None:
                return llm_resp

            if cmd == RpcCommand.SYNC:
                self._sync_device()
                return {"ok": True}, b""

            raise ValueError(f"Unknown RPC command: {cmd}")


def _encode_response_for_peer(
    worker: DensorWorker,
    req: dict[str, Any],
    resp: dict[str, Any],
    resp_payload: Any,
) -> tuple[dict[str, Any], Any]:
    """Encode a response payload when the peer advertised compatible wire extensions.

    Args:
        worker: Sending worker carrying configured wire modes.
        req: Incoming request header containing optional ``accept_wire`` hints.
        resp: Response header dictionary.
        resp_payload: Response payload bytes or native payload.

    Returns:
        Tuple of ``(response_header, response_payload)``.
    """
    accept = req.get("accept_wire")
    if not isinstance(accept, dict) or not resp_payload:
        return resp, resp_payload
    compression = (
        worker.wire_compress
        if accept.get("compress") == worker.wire_compress.value and worker.wire_compress != WireCompression.OFF
        else WireCompression.OFF
    )
    wire_dtype = (
        worker.wire_dtype
        if accept.get("dtype") == worker.wire_dtype.value and worker.wire_dtype != WireDtype.OFF
        else WireDtype.OFF
    )
    if compression == WireCompression.OFF and wire_dtype == WireDtype.OFF:
        return resp, resp_payload
    return transport.encode_frame_payload(
        resp,
        resp_payload,
        compression=compression,
        wire_dtype=wire_dtype,
        min_bytes=worker.wire_compress_min_bytes,
    )


def _serve_client(conn: socket.socket, worker: DensorWorker) -> None:
    """Serve framed RPC requests for a single accepted TCP client connection.

    Args:
        conn: Accepted client TCP socket.
        worker: Target :class:`DensorWorker` instance handling requests.
    """
    conn_id = next(_CONN_COUNTER)
    worker._conn_tls.conn_id = conn_id
    peer_connection = False
    try:
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        if hasattr(socket, "SO_NOSIGPIPE"):
            try:
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_NOSIGPIPE, 1)
            except OSError:
                pass
        frame_idx = 0
        while True:
            try:
                req, payload = recv_raw_frame(conn)
            except (EOFError, ConnectionResetError, BrokenPipeError, OSError):
                break
            except Exception as exc:
                logger.warning("Closing worker connection %s due to framing error: %s", conn_id, exc)
                break
            if not isinstance(req, dict):
                logger.warning("Closing worker connection %s due to non-dict frame header", conn_id)
                break
            if req.get("cmd") == PeerFrameKind.HELLO.value:
                if frame_idx != 0:
                    try:
                        send_frame(
                            conn,
                            {
                                "cmd": PeerFrameKind.HELLO_ACK.value,
                                "ok": False,
                                "error": "PEER_HELLO is only accepted on frame 0",
                            },
                            b"",
                        )
                    except OSError:
                        pass
                    break
                peer_connection = True
                try:
                    worker.peer_table.serve_inbound(conn, req)
                except (EOFError, OSError, ValueError):
                    pass
                break
            frame_idx += 1
            seq = req.get("seq")
            try:
                if "wire" in req:
                    req, payload = transport.decode_frame_payload(req, payload)
                resp, resp_payload = worker.handle(req, payload)
                payload = b""
                resp, resp_payload = _encode_response_for_peer(worker, req, resp, resp_payload)
            except Exception as exc:
                payload = b""
                resp = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
                resp_payload = b""
            if seq is not None and "seq" not in resp:
                resp["seq"] = seq
            try:
                send_frame(conn, resp, resp_payload)
                resp_payload = b""
            except (EOFError, ConnectionResetError, BrokenPipeError, OSError):
                break
            except Exception as exc:
                logger.warning("Closing worker connection %s due to send error: %s", conn_id, exc)
                break
    except (EOFError, ConnectionResetError, BrokenPipeError, OSError):
        pass
    finally:
        if not peer_connection:
            try:
                worker.on_connection_closed(conn_id)
            except Exception:
                pass
        worker._conn_tls.conn_id = None
        try:
            conn.close()
        except OSError:
            pass


def _parse_allowed_load_roots(spec: str | None) -> list[str] | None:
    """Parse a comma- or colon-separated ``--allowed-load-roots`` specification.

    Args:
        spec: Raw CLI or environment variable string.

    Returns:
        List of non-empty root directory strings, or ``None`` when unset.
    """
    if spec is None or not spec.strip():
        return None
    roots = [part.strip() for part in re.split(r"[,:]", spec) if part.strip()]
    return roots or None


def _sigterm_shutdown_handler(signum: int, frame: Any) -> None:
    """Convert ``SIGTERM`` into ``SystemExit`` so worker ``finally`` blocks close cleanly.

    Args:
        signum: Received POSIX signal number.
        frame: Interrupted stack frame.

    Raises:
        SystemExit: Always raised to trigger graceful worker cleanup.
    """
    del signum, frame
    raise SystemExit(0)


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
    device: Annotated[str, typer.Option("--device", help="Execution device (auto, cpu, mps, cuda:0).")] = Backend.AUTO,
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
    nvme_cache_dir: Annotated[
        str | None,
        typer.Option(
            "--nvme-cache-dir",
            envvar="DENSOR_NVME_CACHE_DIR",
            help="Optional directory enabling Tier-2 mmap-ed NVMe spill backing.",
        ),
    ] = None,
    nvme_budget: Annotated[
        str | None,
        typer.Option(
            "--nvme-budget",
            envvar="DENSOR_NVME_BUDGET",
            help="Tier-2 NVMe capacity budget (default: unbounded; e.g. 256GiB; 0 disables Tier-2).",
        ),
    ] = None,
    allowed_load_roots: Annotated[
        str | None,
        typer.Option(
            "--allowed-load-roots",
            envvar="DENSOR_ALLOWED_LOAD_ROOTS",
            help="Optional comma- or colon-separated directory allowlist restricting LOAD_SHARDS file paths.",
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
    compress: Annotated[
        str,
        typer.Option(
            "--compress",
            envvar="DENSOR_WIRE_COMPRESS",
            help="Optional response payload compression codec (off or lz4).",
        ),
    ] = WireCompression.OFF.value,
    wire_dtype: Annotated[
        str,
        typer.Option(
            "--wire-dtype",
            envvar="DENSOR_WIRE_DTYPE",
            help="Optional lossy response wire dtype casting (off, bf16, fp8_e4m3fn, fp8_e5m2).",
        ),
    ] = WireDtype.OFF.value,
    staging_pool_bytes: Annotated[
        str | None,
        typer.Option(
            "--staging-pool-bytes",
            envvar="DENSOR_STAGING_POOL_BYTES",
            help="Native pinned staging buffer pool budget in bytes (for example 64MiB).",
        ),
    ] = None,
    advertise_host: Annotated[
        str | None,
        typer.Option(
            "--advertise-host",
            envvar="DENSOR_ADVERTISE_HOST",
            help="Peer-reachable host advertised for direct worker-to-worker P2P links.",
        ),
    ] = None,
    advertise_port: Annotated[
        int | None,
        typer.Option(
            "--advertise-port",
            envvar="DENSOR_ADVERTISE_PORT",
            help="Peer-reachable TCP port advertised for direct worker-to-worker P2P links.",
        ),
    ] = None,
    p2p_chunk_bytes: Annotated[
        str | None,
        typer.Option(
            "--p2p-chunk-bytes",
            envvar="DENSOR_P2P_CHUNK_BYTES",
            help="Streaming chunk size in bytes for P2P transfers (for example 4MiB).",
        ),
    ] = None,
    p2p_timeout_s: Annotated[
        float | None,
        typer.Option(
            "--p2p-timeout-s",
            envvar="DENSOR_P2P_TIMEOUT_S",
            help="Per-chunk peer send/receive timeout in seconds.",
        ),
    ] = None,
    p2p_algo: Annotated[
        str,
        typer.Option(
            "--p2p-algo",
            envvar="DENSOR_P2P_ALGO",
            help="P2P collective algorithm (ring or tree).",
        ),
    ] = P2PAlgorithm.RING.value,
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
        nvme_cache_dir: Optional directory path enabling Tier-2 NVMe mmap spill.
        nvme_budget: Optional Tier-2 NVMe capacity cap string (for example ``"256GiB"``).
        allowed_load_roots: Optional comma/colon-separated root directory allowlist for ``LOAD_SHARDS``.
        default_lease_ttl: Default controller session lease TTL in seconds.
        reap_interval: Background session-reaper polling interval in seconds.
        compress: Optional response wire compression codec (``off`` or ``lz4``).
        wire_dtype: Optional lossy response wire dtype (``off``, ``bf16``, ``fp8_e4m3fn``, ``fp8_e5m2``).
        staging_pool_bytes: Optional native staging pool budget string (for example ``"64MiB"``).
        advertise_host: Optional peer-reachable hostname advertised for P2P links.
        advertise_port: Optional peer-reachable port advertised for P2P links.
        p2p_chunk_bytes: Optional P2P streaming chunk size string (for example ``"4MiB"``).
        p2p_timeout_s: Optional per-chunk P2P timeout in seconds.
        p2p_algo: Optional P2P collective algorithm (``"ring"`` or ``"tree"``).
        log_level: Logging severity level name.
    """
    configure_logging(level=log_level)

    resolved_name = name if name is not None else socket.gethostname()
    selected_device = _select_device(device)
    parsed_vram_budget = parse_byte_size(vram_budget) if vram_budget is not None else None
    parsed_ram_budget = parse_byte_size(ram_budget) if ram_budget is not None else None
    parsed_nvme_budget = parse_byte_size(nvme_budget) if nvme_budget is not None else None
    effective_nvme_dir = (
        nvme_cache_dir if parsed_nvme_budget != 0 else None
    )
    parsed_staging_budget = parse_byte_size(staging_pool_bytes) if staging_pool_bytes is not None else None
    parsed_p2p_chunk = parse_byte_size(p2p_chunk_bytes) if p2p_chunk_bytes is not None else None
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(64)
    bound_port = int(srv.getsockname()[1])

    wildcard_hosts = {"", "0.0.0.0", "::", "[::]"}
    cleaned_adv_host = advertise_host.strip() if advertise_host is not None else ""
    effective_advertise_host = cleaned_adv_host if cleaned_adv_host not in wildcard_hosts else None
    effective_advertise_port = advertise_port if (advertise_port is not None and advertise_port > 0) else bound_port
    try:
        worker = DensorWorker(
            name=resolved_name,
            device=selected_device,
            vram_budget=parsed_vram_budget,
            ram_budget=parsed_ram_budget,
            nvme_cache_dir=effective_nvme_dir,
            nvme_budget=parsed_nvme_budget if parsed_nvme_budget != 0 else None,
            default_lease_ttl_s=default_lease_ttl,
            reap_interval_s=reap_interval,
            wire_compress=compress,
            wire_dtype=wire_dtype,
            staging_pool_bytes=parsed_staging_budget,
            advertise_host=effective_advertise_host,
            advertise_port=effective_advertise_port,
            p2p_chunk_bytes=parsed_p2p_chunk,
            p2p_timeout_s=p2p_timeout_s,
            p2p_algo=p2p_algo,
            allowed_load_roots=_parse_allowed_load_roots(allowed_load_roots),
        )
    except Exception:
        srv.close()
        raise

    logger.info(
        "Worker %s (%s: %s) listening on %s:%d (lease_ttl=%.1fs, tier1=%s, tier2=%s, vram_budget=%s, ram_budget=%s, nvme_budget=%s, compress=%s, wire_dtype=%s)",
        worker.name,
        worker.device,
        worker.device_name,
        host,
        bound_port,
        worker.default_lease_ttl_s,
        "enabled" if worker.store.tier1_enabled else "disabled",
        str(worker.store.nvme_cache_dir) if worker.store.tier2_enabled else "disabled",
        f"{worker.vram_budget // (1024 * 1024)}MiB" if worker.vram_budget is not None else "unbounded",
        f"{worker.ram_budget // (1024 * 1024)}MiB" if worker.ram_budget is not None else "unbounded",
        f"{worker.store.nvme_budget // (1024 * 1024)}MiB"
        if worker.store.nvme_budget is not None
        else "unbounded",
        worker.wire_compress.value,
        worker.wire_dtype.value,
    )

    is_main = threading.current_thread() is threading.main_thread()
    prev_sigterm = signal.getsignal(signal.SIGTERM) if is_main else None
    if is_main:
        signal.signal(signal.SIGTERM, _sigterm_shutdown_handler)
    try:
        while True:
            conn, _ = srv.accept()
            t = threading.Thread(target=_serve_client, args=(conn, worker), daemon=True)
            t.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Worker %s shutting down", worker.name)
    finally:
        if is_main and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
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
