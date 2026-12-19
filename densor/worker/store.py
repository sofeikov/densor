"""Three-tier LRU ShardStore (Tier-0 VRAM, Tier-1 pinned RAM, Tier-2 NVMe mmap)."""

from __future__ import annotations

import mmap
import os
import uuid
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterator, MutableMapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ..enums import (
    Backend,
    MemoryTier,
)
from ..logging_utils import get_logger
from .hardware import (
    DEFAULT_CUDA_RAM_FRACTION,
    DEFAULT_CUDA_VRAM_HIGH_WATER,
    _is_oom_error,
)

logger = get_logger(__name__)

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

