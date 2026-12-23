"""Three-tier LRU ShardStore (Tier-0 VRAM, Tier-1 pinned RAM, Tier-2 NVMe mmap)."""

from __future__ import annotations

import bisect
import errno
import mmap
import os
import sys
import threading
import uuid
import warnings
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, TypeVar

import torch

from ..enums import (
    Backend,
    MemoryTier,
)
from ..logging_utils import get_logger
from .hardware import (
    DEFAULT_CUDA_RAM_FRACTION,
    DEFAULT_CUDA_VRAM_HIGH_WATER,
    DEFAULT_CUDA_VRAM_RESERVE,
    _is_oom_error,
)
from .host_memory import HostMemoryError, HostMemoryPool, default_ram_reserve
from .residency import HostCopy, UseHistory

logger = get_logger(__name__)

DEFAULT_TIER2_ARENA_BYTES: int = 256 * 1024 * 1024
_TIER2_SLICE_ALIGN: int = 64
_TIER2_FALLOC_MIN_CHUNK: int = 64 * 1024
_TIER2_FALLOC_MAX_CHUNK: int = 16 * 1024 * 1024
_FALLOC_UNSUPPORTED_ERRNOS: frozenset[int] = frozenset(
    {
        errno.EOPNOTSUPP,
        errno.EINVAL,
        getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
    }
)


_V = TypeVar("_V")
_MISSING: Any = object()


def _align_up(size: int, align: int = _TIER2_SLICE_ALIGN) -> int:
    """Round ``size`` up to the next multiple of ``align``.

    Args:
        size: Byte count to align.
        align: Alignment boundary in bytes (must be positive).

    Returns:
        Aligned byte count greater than or equal to ``size``.
    """
    n = int(size)
    if n <= 0:
        return 0
    return ((n + align - 1) // align) * align


def _mmap_file(fd: int, length: int) -> mmap.mmap:
    """Map ``length`` bytes from ``fd``, disabling descriptor tracking on POSIX Python 3.13+.

    Args:
        fd: Open file descriptor backing the mapping.
        length: Mapping size in bytes.

    Returns:
        Read/write :class:`mmap.mmap` object.
    """
    if os.name == "posix" and sys.version_info >= (3, 13):
        kwargs: dict[str, Any] = {"trackfd": False}
        try:
            return mmap.mmap(fd, length, **kwargs)
        except TypeError:
            pass
    return mmap.mmap(fd, length)


@dataclass
class Tier2Arena:
    """Shared memory-mapped arena file hosting multiple aligned Tier-2 shards."""

    arena_id: int
    path: Path
    capacity: int
    dedicated: bool = False
    mm: mmap.mmap | None = None
    _file: Any = None
    free_extents: list[tuple[int, int]] = field(default_factory=list)
    live_allocs: int = 0
    used_bytes: int = 0
    max_free_extent: int = 0
    fallocated_end: int = 0
    _next_falloc_chunk: int = _TIER2_FALLOC_MIN_CHUNK
    fallocate_supported: bool = True
    closed: bool = False

    def __post_init__(self) -> None:
        """Initialize the single free extent covering ``capacity`` when unallocated."""
        if not self.free_extents and self.live_allocs == 0 and self.capacity > 0:
            self.free_extents = [(0, self.capacity)]
            self.max_free_extent = self.capacity

    def allocate(self, aligned_size: int) -> int | None:
        """Carve a first-fit slice of ``aligned_size`` bytes from this arena.

        Args:
            aligned_size: Positive aligned byte footprint to reserve.

        Returns:
            Byte offset of the reserved slice, or ``None`` if no hole fits.
        """
        if self.closed or self.dedicated or aligned_size > self.max_free_extent:
            return None
        for idx, (off, length) in enumerate(self.free_extents):
            if length < aligned_size:
                continue
            rem = length - aligned_size
            if rem == 0:
                del self.free_extents[idx]
            else:
                self.free_extents[idx] = (off + aligned_size, rem)
            self.live_allocs += 1
            self.used_bytes += aligned_size
            if length == self.max_free_extent:
                self.max_free_extent = max((ln for _, ln in self.free_extents), default=0)
            return off
        return None

    def ensure_fallocated(self, end_offset: int, *, open_fd: int | None = None) -> None:
        """Reserve backing disk blocks geometrically up to at least ``end_offset``.

        Args:
            end_offset: Exclusive byte offset that must be backed on disk.
            open_fd: Optional already-open writable descriptor to avoid reopening ``path``.

        Raises:
            OSError: If ``os.posix_fallocate`` fails for a reason other than unsupported
                filesystem operations (for example ``ENOSPC``).
        """
        if not hasattr(os, "posix_fallocate") or not self.fallocate_supported:
            return
        if end_offset <= self.fallocated_end:
            return
        target = min(self.capacity, max(end_offset, self.fallocated_end + self._next_falloc_chunk))
        length = target - self.fallocated_end
        if length <= 0:
            return
        fd = open_fd
        owned_fd = False
        try:
            if fd is None:
                fd = os.open(self.path, os.O_RDWR)
                owned_fd = True
            os.posix_fallocate(fd, self.fallocated_end, length)
        except OSError as exc:
            if exc.errno in _FALLOC_UNSUPPORTED_ERRNOS:
                self.fallocate_supported = False
                return
            raise
        finally:
            if owned_fd and fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self.fallocated_end = target
        self._next_falloc_chunk = min(self._next_falloc_chunk * 2, _TIER2_FALLOC_MAX_CHUNK)

    def free(self, offset: int, aligned_size: int, *, unlink: bool = True) -> bool:
        """Return a reserved slice to the coalescing free list and close when empty.

        Args:
            offset: Byte offset of the slice to release.
            aligned_size: Aligned byte length of the slice to release.
            unlink: Remove the backing arena file when the last slice is released.

        Returns:
            ``True`` if the arena became empty and was closed, otherwise ``False``.
        """
        if self.closed:
            return True
        if aligned_size > 0:
            idx = bisect.bisect_left(self.free_extents, (offset, aligned_size))
            merged_off = offset
            merged_len = aligned_size
            if idx > 0:
                left_off, left_len = self.free_extents[idx - 1]
                if left_off + left_len == merged_off:
                    merged_off = left_off
                    merged_len += left_len
                    idx -= 1
                    del self.free_extents[idx]
            if idx < len(self.free_extents):
                right_off, right_len = self.free_extents[idx]
                if merged_off + merged_len == right_off:
                    merged_len += right_len
                    del self.free_extents[idx]
            self.free_extents.insert(idx, (merged_off, merged_len))
            if merged_len > self.max_free_extent:
                self.max_free_extent = merged_len
            self.used_bytes = max(0, self.used_bytes - aligned_size)
        self.live_allocs = max(0, self.live_allocs - 1)
        if self.live_allocs <= 0:
            self.close(unlink=unlink)
            return True
        return False

    def close(self, *, unlink: bool = True) -> None:
        """Idempotently close the arena mapping, file handle, and backing cache file.

        Args:
            unlink: Remove the backing cache file when ``True``.
        """
        if self.closed:
            return
        self.closed = True
        self.free_extents.clear()
        self.max_free_extent = 0
        self.live_allocs = 0
        self.used_bytes = 0
        if self.mm is not None:
            try:
                self.mm.close()
            except BufferError as exc:
                logger.warning("Tier-2 arena mmap close failed for arena %d (%s): %s", self.arena_id, self.path, exc)
            self.mm = None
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


class Tier2ArenaPool:
    """Thread-safe pool managing shared mmap-backed Tier-2 NVMe arena files."""

    def __init__(self, cache_dir: Path, arena_bytes: int = DEFAULT_TIER2_ARENA_BYTES) -> None:
        """Initialize a Tier-2 arena pool rooted at ``cache_dir``.

        Args:
            cache_dir: Directory where arena files are created.
            arena_bytes: Target capacity per shared arena file in bytes.

        Raises:
            ValueError: If ``arena_bytes`` is not positive.
        """
        if int(arena_bytes) <= 0:
            raise ValueError(f"arena_bytes must be > 0, got {arena_bytes}")
        self.cache_dir: Path = cache_dir
        self.arena_bytes: int = _align_up(int(arena_bytes))
        self._lock: threading.Lock = threading.Lock()
        self._next_arena_id: int = 0
        self._arenas: list[Tier2Arena] = []
        self._closed: bool = False

    def allocate_slice(self, nbytes: int, *, fallocate: bool = False) -> tuple[Tier2Arena, int, int]:
        """Reserve an aligned byte slice from an existing or newly created arena.

        Args:
            nbytes: Logical shard size in bytes (must be positive).
            fallocate: Preallocate backing disk blocks geometrically via ``os.posix_fallocate``.

        Returns:
            Tuple of ``(arena, offset, aligned_size)``.

        Raises:
            ValueError: If ``nbytes`` is not positive.
            RuntimeError: If the pool is closed.
            OSError: If backing file creation, mapping, or block reservation fails.
        """
        aligned_size = _align_up(nbytes)
        if aligned_size <= 0:
            raise ValueError(f"nbytes must be > 0, got {nbytes}")
        with self._lock:
            if self._closed:
                raise RuntimeError("Tier-2 arena pool is closed")
            if aligned_size <= self.arena_bytes:
                for arena in reversed(self._arenas):
                    offset = arena.allocate(aligned_size)
                    if offset is not None:
                        if fallocate:
                            try:
                                arena.ensure_fallocated(offset + aligned_size)
                            except Exception:
                                if arena.free(offset, aligned_size, unlink=True):
                                    self._arenas.remove(arena)
                                raise
                        return arena, offset, aligned_size

            dedicated = aligned_size > self.arena_bytes
            capacity = aligned_size if dedicated else self.arena_bytes
            arena_id = self._next_arena_id
            self._next_arena_id += 1
            path = self.cache_dir / f"tier2_arena_{arena_id}_{uuid.uuid4().hex[:12]}.bin"
            fd: int | None = None
            fh: Any = None
            mm: mmap.mmap | None = None
            arena = Tier2Arena(
                arena_id=arena_id,
                path=path,
                capacity=capacity,
                dedicated=dedicated,
            )
            try:
                fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
                os.ftruncate(fd, capacity)
                if fallocate:
                    arena.ensure_fallocated(aligned_size, open_fd=fd)
                if os.name == "posix":
                    mm = _mmap_file(fd, capacity)
                    os.close(fd)
                    fd = None
                else:
                    fh = os.fdopen(fd, "r+b")
                    fd = None
                    mm = _mmap_file(fh.fileno(), capacity)
                arena.mm = mm
                arena._file = fh
                # Reserve [0, aligned_size) directly so dedicated arenas can claim their full capacity.
                rem = capacity - aligned_size
                arena.free_extents = [] if rem == 0 else [(aligned_size, rem)]
                arena.max_free_extent = rem
                arena.live_allocs = 1
                arena.used_bytes = aligned_size
                self._arenas.append(arena)
                return arena, 0, aligned_size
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

    def release_slice(
        self,
        arena: Tier2Arena,
        offset: int,
        aligned_size: int,
        *,
        unlink: bool = True,
    ) -> None:
        """Release a slice back to ``arena`` and drop the arena once it is empty.

        Args:
            arena: Owning :class:`Tier2Arena` instance.
            offset: Byte offset of the slice to release.
            aligned_size: Aligned byte length of the slice to release.
            unlink: Remove the backing arena file when the arena becomes empty.
        """
        with self._lock:
            emptied = arena.free(offset, aligned_size, unlink=unlink)
            if emptied:
                try:
                    self._arenas.remove(arena)
                except ValueError:
                    pass

    def arena_count(self) -> int:
        """Return the number of currently active arena files.

        Returns:
            Active arena count.
        """
        with self._lock:
            return len(self._arenas)

    def total_capacity_bytes(self) -> int:
        """Return total mapped byte capacity across all active arenas.

        Returns:
            Sum of active arena capacities in bytes.
        """
        with self._lock:
            return sum(a.capacity for a in self._arenas)

    def close(self) -> None:
        """Close and unlink every active arena file owned by this pool."""
        with self._lock:
            self._closed = True
            arenas = self._arenas
            self._arenas = []
            for arena in arenas:
                arena.close(unlink=True)

    def unlink_files(self) -> None:
        """Delete all arena files, but keep their memory maps for threads that still use them."""
        self._closed = True
        locked = self._lock.acquire(timeout=0.5)
        try:
            for arena in list(self._arenas):
                try:
                    arena.path.unlink(missing_ok=True)
                except OSError:
                    pass
        finally:
            if locked:
                self._lock.release()

@dataclass(frozen=True)
class TierMoveStats:
    """Accumulates Tier-0 <-> Tier-1/Tier-2 eviction and promotion counts and byte volumes."""

    evictions: int = 0
    promotions: int = 0
    evicted_bytes: int = 0
    promoted_bytes: int = 0
    evicted_to_tier2_bytes: int = 0
    promoted_from_tier2_bytes: int = 0
    dropped_bytes: int = 0

    @property
    def freed_bytes(self) -> int:
        """Return the bytes that left Tier-0, with and without a copy.

        Returns:
            Number of bytes.
        """
        return self.evicted_bytes + self.evicted_to_tier2_bytes + self.dropped_bytes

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
            dropped_bytes=self.dropped_bytes + other.dropped_bytes,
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
    offset: int = 0
    aligned_size: int = 0
    _mm: mmap.mmap | None = None
    _file: Any = None
    _arena: Tier2Arena | None = None
    _pool: Tier2ArenaPool | None = None

    def close(self, *, unlink: bool = True) -> None:
        """Release the mapped tensor, arena slice or standalone mmap, and backing file.

        Args:
            unlink: Remove the backing cache file when the slice's arena becomes empty
                (or unconditionally for standalone entries).
        """
        self.tensor = None
        if self._arena is not None and self._pool is not None:
            arena = self._arena
            pool = self._pool
            self._arena = None
            self._pool = None
            self._mm = None
            self._file = None
            pool.release_slice(arena, self.offset, self.aligned_size, unlink=unlink)
            return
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


class ByteCountedTier(OrderedDict[int, _V], Generic[_V]):
    """LRU-ordered shard map that keeps an exact running total of its entry sizes.

    The size of an entry is read once, when it is inserted. Shards never change size
    in place, so the total always equals a full scan. ``peak_bytes`` is the largest total since
    the last :meth:`reset_peak`.
    """

    def __init__(self, size_fn: Callable[[_V], int]) -> None:
        """Create an empty tier.

        Args:
            size_fn: Function returning the byte size of one entry.
        """
        super().__init__()
        self._size_fn: Callable[[_V], int] = size_fn
        self._sizes: dict[int, int] = {}
        self._total_bytes: int = 0
        self.peak_bytes: int = 0

    @property
    def sizes(self) -> Mapping[int, int]:
        """Return the byte size of each entry.

        Returns:
            Read-only use of the internal map. Its order is not the LRU order.
        """
        return self._sizes

    @property
    def total_bytes(self) -> int:
        """Return the byte size of all entries in constant time.

        Returns:
            Sum of entry sizes in bytes.
        """
        return self._total_bytes

    def reset_peak(self) -> int:
        """Start a new measurement of the largest total.

        Returns:
            Largest total since the last reset, in bytes.
        """
        peak, self.peak_bytes = self.peak_bytes, self._total_bytes
        return peak

    def __setitem__(self, sid: int, value: _V) -> None:
        """Insert or replace an entry and update the running total.

        Args:
            sid: Shard identifier.
            value: Entry to store.
        """
        nbytes = self._size_fn(value)
        super().__setitem__(sid, value)
        self._total_bytes += nbytes - self._sizes.get(sid, 0)
        self._sizes[sid] = nbytes
        self.peak_bytes = max(self.peak_bytes, self._total_bytes)

    def __delitem__(self, sid: int) -> None:
        """Delete an entry and update the running total.

        Args:
            sid: Shard identifier.

        Raises:
            KeyError: If ``sid`` is absent.
        """
        super().__delitem__(sid)
        self._total_bytes -= self._sizes.pop(sid)

    def pop(self, key: int, default: Any = _MISSING) -> Any:
        """Remove and return an entry.

        Args:
            key: Shard identifier.
            default: Value returned when ``key`` is absent.

        Returns:
            Removed entry, or ``default``.

        Raises:
            KeyError: If ``key`` is absent and no default is given.
        """
        if key not in self:
            if default is _MISSING:
                raise KeyError(key)
            return default
        value = self[key]
        del self[key]
        return value

    def popitem(self, last: bool = True) -> tuple[int, _V]:
        """Remove and return the newest or oldest entry.

        Args:
            last: Remove the most recently used entry when ``True``, else the oldest.

        Returns:
            Tuple of ``(shard_id, entry)``.

        Raises:
            KeyError: If the tier is empty.
        """
        if not self:
            raise KeyError("tier is empty")
        sid = next(reversed(self)) if last else next(iter(self))
        return sid, self.pop(sid)

    def clear(self) -> None:
        """Remove all entries and reset the running total."""
        super().clear()
        self._sizes.clear()
        self._total_bytes = 0


class ShardStore(MutableMapping[int, torch.Tensor]):
    """Three-tier LRU shard store managing Tier-0 VRAM, Tier-1 RAM, and optional Tier-2 NVMe."""

    def __init__(
        self,
        *,
        device: torch.device,
        total_vram: int,
        host_ram_total: int,
        free_vram: int = 0,
        vram_budget: int | None = None,
        ram_budget: int | None = None,
        ram_reserve: int | None = None,
        vram_high_water: float = DEFAULT_CUDA_VRAM_HIGH_WATER,
        ram_fraction: float = DEFAULT_CUDA_RAM_FRACTION,
        sync_fn: Callable[[], None] | None = None,
        empty_cache_fn: Callable[[], None] | None = None,
        target_device_fn: Callable[[torch.dtype], torch.device] | None = None,
        on_tier_change: Callable[[int, MemoryTier], None] | None = None,
        nvme_cache_dir: str | Path | None = None,
        nvme_budget: int | None = None,
        nvme_arena_bytes: int | None = None,
    ) -> None:
        """Initialize the tiered shard store and resolve backend-specific tier budgets.

        Args:
            device: Target PyTorch execution device for Tier-0 shards.
            total_vram: Physical or recommended Tier-0 memory capacity in bytes.
            host_ram_total: Total host system RAM in bytes.
            free_vram: Device memory in bytes that is free when the worker starts (``0`` when unknown).
            vram_budget: Optional Tier-0 cap (``None`` uses backend policy, ``0`` disables Tier-1).
            ram_budget: Optional Tier-1 cap (``None`` uses backend policy, ``0`` disables Tier-1).
            ram_reserve: Host RAM in bytes that a CUDA worker leaves free for other programs (``None``
                uses 2 GiB, or 10% of the RAM if that is less; ``0`` turns the check off).
            vram_high_water: Smallest default CUDA Tier-0 budget, as a fraction of ``total_vram``. The
                default is the free memory minus ``DEFAULT_CUDA_VRAM_RESERVE`` when that is larger.
            ram_fraction: Default CUDA Tier-1 host RAM fraction when ``ram_budget`` is ``None``.
            sync_fn: Optional device synchronization callback.
            empty_cache_fn: Optional driver cache-flush callback.
            target_device_fn: Optional dtype-aware Tier-0 device resolver.
            on_tier_change: Optional callback invoked with ``(shard_id, tier)`` on tier moves.
            nvme_cache_dir: Optional directory enabling Tier-2 mmap-ed NVMe spill files.
            nvme_budget: Optional Tier-2 NVMe capacity cap in bytes.
            nvme_arena_bytes: Optional per-arena file size in bytes (defaults to 256 MiB,
                capped by ``nvme_budget`` when smaller).

        Raises:
            ValueError: If ``vram_budget``, ``ram_budget``, ``ram_reserve``, or ``nvme_budget`` is negative,
                or if ``nvme_arena_bytes`` is not positive.
        """
        if vram_budget is not None and int(vram_budget) < 0:
            raise ValueError(f"vram_budget must be >= 0, got {vram_budget}")
        if ram_budget is not None and int(ram_budget) < 0:
            raise ValueError(f"ram_budget must be >= 0, got {ram_budget}")
        if ram_reserve is not None and int(ram_reserve) < 0:
            raise ValueError(f"ram_reserve must be >= 0, got {ram_reserve}")
        if nvme_budget is not None and int(nvme_budget) < 0:
            raise ValueError(f"nvme_budget must be >= 0, got {nvme_budget}")
        if nvme_arena_bytes is not None and int(nvme_arena_bytes) <= 0:
            raise ValueError(f"nvme_arena_bytes must be > 0, got {nvme_arena_bytes}")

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
        self.ram_reserve: int = 0
        self._host_pool: HostMemoryPool | None = None
        if self.backend == Backend.CUDA:
            self.ram_reserve = (
                int(ram_reserve) if ram_reserve is not None else default_ram_reserve(self.host_ram_total)
            )
            # The pool lives as long as its blocks, so it must not keep the store and its shards.
            store_ref = weakref.ref(self)
            self._host_pool = HostMemoryPool(
                device, budget=lambda: getattr(store_ref(), "ram_budget", None), reserve=self.ram_reserve
            )
            weakref.finalize(self, self._host_pool.close).atexit = False
        self._unsynced_host_copies: bool = False

        self.nvme_cache_dir: Path | None = Path(nvme_cache_dir) if nvme_cache_dir is not None else None
        self.nvme_budget: int | None = int(nvme_budget) if nvme_budget is not None else None
        if nvme_arena_bytes is not None:
            resolved_arena_bytes = _align_up(int(nvme_arena_bytes))
        elif self.nvme_budget is not None and self.nvme_budget > 0:
            resolved_arena_bytes = min(DEFAULT_TIER2_ARENA_BYTES, _align_up(self.nvme_budget))
        else:
            resolved_arena_bytes = DEFAULT_TIER2_ARENA_BYTES
        self.nvme_arena_bytes: int = resolved_arena_bytes
        self.tier2_enabled: bool = self.nvme_cache_dir is not None
        self._tier2_pool: Tier2ArenaPool | None = None
        if self.nvme_cache_dir is not None:
            self.nvme_cache_dir.mkdir(parents=True, exist_ok=True)
            self._tier2_pool = Tier2ArenaPool(self.nvme_cache_dir, arena_bytes=self.nvme_arena_bytes)

        vb = int(vram_budget) if vram_budget is not None else None
        rb = int(ram_budget) if ram_budget is not None else None

        # The reserve is for temporary tensors, which the budget does not count.
        default_vram_budget = (
            max(1, int(self.total_vram * vram_high_water), int(free_vram) - DEFAULT_CUDA_VRAM_RESERVE)
            if self.total_vram > 0
            else None
        )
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
                self.vram_budget = default_vram_budget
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
            self.vram_budget = default_vram_budget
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

        self.tier0: ByteCountedTier[torch.Tensor] = ByteCountedTier(self.nbytes)
        self.tier1: ByteCountedTier[torch.Tensor] = ByteCountedTier(self.nbytes)
        self.tier2: ByteCountedTier[Tier2Entry] = ByteCountedTier(lambda entry: int(entry.nbytes))
        self.uses: UseHistory = UseHistory()
        self.tracks_uses: bool = False
        # Copies in host RAM and in Tier-2 files of shards that are in Tier-0.
        self._ram_copies: ByteCountedTier[HostCopy] = ByteCountedTier(lambda copy: copy.nbytes)
        self._file_copies: ByteCountedTier[HostCopy] = ByteCountedTier(lambda copy: copy.nbytes)
        self.dropped_bytes: int = 0
        self._oom_limit: int | None = None
        self._uploads_from_tier1: bool = False
        # Apple memory is one pool for both tiers, and without a limit nothing would ever drop the copies.
        self._keeps_ram_copies: bool = self.backend != Backend.MPS and (
            self._host_pool is not None or self.ram_budget is not None
        )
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
        self._put_on_device(sid, tensor)
        self._note_write(sid)

    def __delitem__(self, sid: int) -> None:
        """Delete shard ``sid`` from whichever tier currently holds it.

        Args:
            sid: Shard identifier.

        Raises:
            KeyError: If ``sid`` is absent from all tiers.
        """
        if sid not in self:
            raise KeyError(sid)
        self.discard(sid)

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

    def note_use(self, sid: int) -> None:
        """Record that an operation uses a shard, for the choice of the next eviction.

        Args:
            sid: Shard identifier.
        """
        if self.tracks_uses:
            self.uses.note(sid)

    def _note_write(self, sid: int, *, new_only: bool = False) -> None:
        """Record that a shard got its data, which is its first use.

        Args:
            sid: Shard identifier.
            new_only: Do nothing if the shard already has a history.
        """
        if self.tracks_uses and not (new_only and sid in self.uses.due):
            self.uses.clock += 1
            self.uses.note(sid)

    def _leave_for_host(self, sid: int) -> None:
        """Remove a shard from Tier-0 and drop its host copies, because a host tier gets its data.

        Args:
            sid: Shard identifier.
        """
        self.tier0.pop(sid, None)
        self._close_copies(sid)
        self._note_write(sid, new_only=True)

    def _close_copies(self, sid: int) -> None:
        """Drop the host copies of one shard.

        Args:
            sid: Shard identifier.
        """
        for copies in (self._ram_copies, self._file_copies):
            copy = copies.pop(sid, None)
            if copy is not None:
                copy.close()

    def _put_on_device(self, sid: int, tensor: torch.Tensor) -> None:
        """Make ``tensor`` the Tier-0 shard ``sid`` and the most recently used one.

        Args:
            sid: Shard identifier.
            tensor: Tensor on the device.
        """
        for copies in (self._ram_copies, self._file_copies):
            copy = copies.get(sid)
            if copy is not None and not copy.matches(tensor):
                copies.pop(sid).close()
        self.tier0[sid] = tensor
        self.tier0.move_to_end(sid)
        if not self.tracks_uses and self.vram_budget is not None and self.host_tier_enabled and self.tier0.total_bytes * 2 > self.vram_budget:
            # A small model never gets here, so it does not pay for the history.
            self.tracks_uses = True
            self.uses.seed(self.tier0)

    def host_copy_bytes(self) -> int:
        """Return the host RAM with copies of shards that are in Tier-0.

        Returns:
            Number of bytes. The store can give them back at any time.
        """
        return self._ram_copies.total_bytes

    def _keep_copy(self, sid: int, shard: torch.Tensor, *, tensor: torch.Tensor | None = None, entry: Tier2Entry | None = None) -> None:
        """Keep the source of a promoted shard, so that its eviction needs no copy.

        Args:
            sid: Shard identifier.
            shard: New tensor in Tier-0.
            tensor: Source in host RAM.
            entry: Source in a Tier-2 file.
        """
        copies = self._ram_copies if entry is None else self._file_copies
        copies[sid] = HostCopy.of(shard, self.nbytes(shard), tensor=tensor, entry=entry)

    def _tier0_limit(self) -> int:
        """Return the bytes that Tier-0 can hold, from the budget and from the last out-of-memory error.

        Returns:
            Limit in bytes. Needs a ``vram_budget``.
        """
        assert self.vram_budget is not None
        return self.vram_budget if self._oom_limit is None else min(self.vram_budget, self._oom_limit)

    def note_oom(self) -> None:
        """Learn from an out-of-memory error that Tier-0 holds less than its budget.

        Temporary tensors, other programs, and small free parts between the shards use the rest. The
        store makes room for new shards below this limit, so the slow retry stays rare. The limit
        ends when the worker is idle, and it is never below half of the budget, because one very large
        operation must not empty the GPU for all later ones.
        """
        self.oom_retries += 1
        if self.vram_budget is not None:
            self._oom_limit = max(self.vram_budget // 2, min(self._tier0_limit(), self.tier0_bytes()))

    def _drop_copies(self, copies: ByteCountedTier[HostCopy], need_bytes: int) -> int:
        """Give host copies back, first those of the shards that stay in Tier-0 for the longest time.

        Args:
            copies: Copies in host RAM or in files.
            need_bytes: Number of bytes to give back.

        Returns:
            Number of bytes given back. It is less than ``need_bytes`` when there are no more copies.
        """
        freed = 0
        if need_bytes <= 0 or not copies:
            return freed
        for sid in sorted(copies, key=self.uses.distance):
            copy = copies.pop(sid)
            freed += copy.nbytes
            copy.close()
            if freed >= need_bytes:
                break
        return freed

    def _leave_device(self, sid: int, protect: set[int]) -> TierMoveStats:
        """Move a shard out of Tier-0, without a copy if a host copy is still equal to it.

        Args:
            sid: Shard in Tier-0.
            protect: Shards that must not move to Tier-2.

        Returns:
            Statistics of this move. All zeros if no host tier has room for the shard.

        Raises:
            MemoryError: If the host tiers are full.
        """
        shard = self.tier0[sid]
        nbytes = self.nbytes(shard)
        prot = protect | {sid}
        # Normally the sum stays inside the budget, but the budget can become smaller while the worker runs.
        ram_full = self.ram_budget is not None and self.tier1_bytes() + self.host_copy_bytes() > self.ram_budget
        for copies in (self._ram_copies, self._file_copies):
            copy = copies.get(sid)
            if copy is None:
                continue
            del copies[sid]
            # A shard from a file moves up to Tier-1 when there is room, so that it is not read from the drive in each step.
            useless = ram_full if copy.tensor is not None else self._tier1_has_free_room(nbytes)
            if useless or not copy.matches(shard):
                copy.close()
                continue
            del self.tier0[sid]
            if copy.tensor is not None:
                self.tier1[sid] = copy.tensor
                self._uploads_from_tier1 = self._host_pool is not None
            else:
                assert copy.entry is not None
                self.tier2[sid] = copy.entry
            if self._on_tier_change is not None:
                self._on_tier_change(sid, MemoryTier.TIER1 if copy.tensor is not None else MemoryTier.TIER2)
            self.evictions += 1
            self.dropped_bytes += nbytes
            return TierMoveStats(evictions=1, dropped_bytes=nbytes)
        host: torch.Tensor | None = None
        if self.tier1_enabled and self.fits_in_tier1(nbytes):
            self._make_ram_room(nbytes, protect=prot)
            try:
                host, _ = self._to_tier1_tensor(shard, protect=prot)
            except HostMemoryError:
                # The remaining Tier-1 shards are protected, so this shard goes to Tier-2.
                if not self.tier2_enabled:
                    raise
        if host is not None:
            del self.tier0[sid]
            self._discard_tier2_entry(sid)
            self.tier1[sid] = host
            self.tier1.move_to_end(sid)
            if self._on_tier_change is not None:
                self._on_tier_change(sid, MemoryTier.TIER1)
            self.evictions += 1
            self.tier0_to_tier1_bytes += nbytes
            return TierMoveStats(evictions=1, evicted_bytes=nbytes)
        if self.tier2_enabled:
            if not self.fits_in_tier2(nbytes):
                raise MemoryError(
                    f"Tier-2 NVMe budget exceeded: tier2_used={self.tier2_bytes()} + need={nbytes} > "
                    f"nvme_budget={self.nvme_budget}"
                )
            self.put_tier2(sid, shard)
            self.evictions += 1
            self.tier0_to_tier2_bytes += nbytes
            self.tier2_spills += 1
            return TierMoveStats(evictions=1, evicted_to_tier2_bytes=nbytes)
        self._check_ram_budget(nbytes)
        return TierMoveStats()

    def tier0_bytes(self) -> int:
        """Return total byte footprint of shards resident in Tier-0.

        Returns:
            Sum of Tier-0 shard bytes.
        """
        return self.tier0.total_bytes

    def tier1_bytes(self) -> int:
        """Return total byte footprint of shards offloaded to Tier-1.

        Returns:
            Sum of Tier-1 shard bytes.
        """
        return self.tier1.total_bytes

    def tier2_bytes(self) -> int:
        """Return total byte footprint of shards backed by Tier-2 NVMe mappings.

        Returns:
            Sum of Tier-2 shard bytes.
        """
        return self.tier2.total_bytes

    def tier2_arena_count(self) -> int:
        """Return the number of active Tier-2 NVMe arena files.

        Returns:
            Active arena count, or ``0`` when Tier-2 is disabled.
        """
        if self._tier2_pool is None:
            return 0
        return self._tier2_pool.arena_count()

    def tier2_arena_bytes(self) -> int:
        """Return total mapped byte capacity across active Tier-2 NVMe arenas.

        Returns:
            Total mapped arena capacity in bytes, or ``0`` when Tier-2 is disabled.
        """
        if self._tier2_pool is None:
            return 0
        return self._tier2_pool.total_capacity_bytes()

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
            ``True`` when Tier-1 is enabled and ``ram_budget`` is unset or large enough. With Tier-2,
            a CUDA host must also have enough free RAM after a spill of all Tier-1 shards.
        """
        if not self.tier1_enabled:
            return False
        if self.ram_budget is not None and int(nbytes) > self.ram_budget:
            return False
        if not self.tier2_enabled or self._host_pool is None:
            return True
        return self._host_pool.has_room(nbytes, freeable=self.tier1_bytes() + self.host_copy_bytes())

    def loads_to_tier1(self, nbytes: int) -> bool:
        """Return whether a loaded shard goes to Tier-1, because Tier-0 is full and Tier-1 has room.

        Args:
            nbytes: Shard byte footprint.

        Returns:
            ``True`` if no shard must leave Tier-0 for the new one.
        """
        if self.vram_budget is None or self.tier0_bytes() + nbytes <= self.vram_budget:
            return False
        return self._tier1_has_free_room(nbytes)

    def _tier1_has_free_room(self, nbytes: int) -> bool:
        """Return whether Tier-1 can take a shard without a move to Tier-2.

        Args:
            nbytes: Shard byte footprint.

        Returns:
            ``True`` if the budget and the free RAM are enough after the store drops its host copies.
        """
        if not self.tier1_enabled or (self.ram_budget is not None and self.tier1_bytes() + nbytes > self.ram_budget):
            return False
        return self._host_pool is None or self._host_pool.has_room(nbytes, freeable=self.host_copy_bytes())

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
        """Free Tier-1 RAM until ``add_bytes`` fits: drop host copies, then spill shards to Tier-2.

        This checks only ``ram_budget``. :meth:`_alloc_tier1_tensor` makes room in the free RAM.

        Args:
            add_bytes: Incremental Tier-1 bytes that must fit.
            protect: Optional shard IDs pinned against spilling.

        Raises:
            MemoryError: If Tier-2 is disabled or all Tier-1 shards are protected and the
                budget still cannot accommodate ``add_bytes``.
        """
        if add_bytes <= 0:
            return
        cur = self.tier1_bytes()
        if self.ram_budget is not None:
            self._drop_copies(self._ram_copies, cur + self.host_copy_bytes() + add_bytes - self.ram_budget)
        while self.ram_budget is not None and cur + add_bytes > self.ram_budget:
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
        self._drop_copies(self._file_copies, cur + self._file_copies.total_bytes + add_bytes - self.nvme_budget)
        if cur + add_bytes > self.nvme_budget:
            raise MemoryError(
                f"Tier-2 NVMe budget exceeded: tier2_used={cur} + need={add_bytes} > nvme_budget={self.nvme_budget}"
            )

    def _cuda_lacks_vram(self, need_bytes: int) -> bool:
        """Return whether ``need_bytes`` exceeds free driver memory plus allocator headroom.

        The driver query costs a few microseconds. The PyTorch statistics query is much
        slower, so it runs only when driver memory alone is not enough.

        Args:
            need_bytes: Bytes required in Tier-0.

        Returns:
            ``True`` when a CUDA device cannot provide ``need_bytes``. Always ``False`` for
            other backends and when the query fails.
        """
        if self.backend != Backend.CUDA:
            return False
        try:
            free_b = int(torch.cuda.mem_get_info(self.device)[0])
            if free_b >= need_bytes:
                return False
            stats = torch.cuda.memory_stats_as_nested_dict(self.device)
            reserved = int(stats["reserved_bytes"]["all"]["current"])
            allocated = int(stats["allocated_bytes"]["all"]["current"])
            return free_b + max(0, reserved - allocated) < need_bytes
        except Exception:
            return False

    def _to_tier1_tensor(
        self, tensor: torch.Tensor, *, protect: set[int] | None = None
    ) -> tuple[torch.Tensor, bool]:
        """Copy ``tensor`` into Tier-1 host RAM, preferring single-copy pinned DMA on CUDA.

        The copy from a CUDA device can still run when this returns. Call :meth:`_sync_host_copies`
        before the CPU reads the result.

        Args:
            tensor: Source tensor shard (usually on CUDA/MPS or CPU).
            protect: Optional shard IDs pinned against spilling.

        Returns:
            Tuple of ``(host_tensor, is_pinned)``.

        Raises:
            HostMemoryError: If a CUDA host has not enough free RAM, also after spills to Tier-2.
        """
        if self._host_pool is not None and tensor.numel() > 0:
            dst = self._alloc_tier1_tensor(tuple(tensor.shape), tensor.dtype, protect=protect)
            self._unsynced_host_copies = True
            dst.copy_(tensor.detach(), non_blocking=True)
            return dst, self._is_tensor_pinned(dst)
        if self.backend == Backend.CPU:
            return tensor.detach().clone(), False
        return tensor.detach().to(Backend.CPU), False

    def _alloc_host_tensor(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """Allocate an uninitialized host buffer with its exact size, pinned when running on CUDA.

        A load calls this without the worker lock, so it must not change the store.

        Args:
            shape: Tensor shape dimensions.
            dtype: Tensor scalar dtype.

        Returns:
            Host CPU tensor suitable for Tier-1 storage or DMA staging.

        Raises:
            HostMemoryError: If a CUDA host has not enough free RAM.
        """
        nbytes = self._shape_nbytes(shape, dtype)
        if self._host_pool is not None and nbytes > 0:
            return self._host_pool.allocate(shape, dtype, nbytes)
        return torch.empty(shape, dtype=dtype, device=Backend.CPU)

    def _alloc_tier1_tensor(
        self, shape: tuple[int, ...], dtype: torch.dtype, *, protect: set[int] | None = None
    ) -> torch.Tensor:
        """Allocate a host buffer. While the free RAM is too low, drop host copies, then spill shards to Tier-2.

        Args:
            shape: Tensor shape dimensions.
            dtype: Tensor scalar dtype.
            protect: Optional shard IDs pinned against spilling.

        Returns:
            Host CPU tensor for a Tier-1 shard.

        Raises:
            HostMemoryError: If the RAM is still too low and no shard can be spilled.
        """
        while True:
            try:
                return self._alloc_host_tensor(shape, dtype)
            except HostMemoryError:
                if self._drop_copies(self._ram_copies, self._shape_nbytes(shape, dtype)) > 0:
                    continue
                if not self.tier2_enabled or self._spill_lru_tier1_to_tier2(protect or set()) <= 0:
                    raise

    def before_host_write(self) -> None:
        """Wait until the GPU no longer reads Tier-1 tensors. Call this before the CPU writes into one.

        A shard that left the GPU without a copy is again the tensor that its last promotion reads, and
        that promotion can still wait behind other GPU work.
        """
        if self._uploads_from_tier1:
            self._sync_fn()
            self._uploads_from_tier1 = False

    def _sync_host_copies(self) -> None:
        """Wait for the running copies from the device to Tier-1, if there are any."""
        if self._unsynced_host_copies:
            self._sync_fn()
            self._unsynced_host_copies = False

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
        """Allocate a slice from the Tier-2 arena pool and map it as a CPU tensor.

        Args:
            sid: Shard identifier.
            shape: Tensor shape dimensions.
            dtype: Tensor scalar dtype.
            fallocate: Preallocate backing blocks geometrically via ``os.posix_fallocate``.

        Returns:
            Newly created :class:`Tier2Entry` with mapped tensor.

        Raises:
            RuntimeError: If Tier-2 is not enabled.
        """
        if self.nvme_cache_dir is None or self._tier2_pool is None:
            raise RuntimeError("Tier-2 NVMe cache directory is not configured")
        shape_t = tuple(int(d) for d in shape)
        nbytes = self._shape_nbytes(shape_t, dtype)
        if nbytes == 0:
            path = self.nvme_cache_dir / f"tier2_s{sid}_{uuid.uuid4().hex[:12]}.bin"
            return Tier2Entry(
                sid=sid,
                path=path,
                shape=shape_t,
                dtype=dtype,
                nbytes=0,
                tensor=torch.empty(shape_t, dtype=dtype, device=Backend.CPU),
            )
        arena, offset, aligned_size = self._tier2_pool.allocate_slice(nbytes, fallocate=fallocate)
        try:
            assert arena.mm is not None
            raw = torch.frombuffer(arena.mm, dtype=torch.uint8, count=nbytes, offset=offset)
            tensor = raw.view(dtype).reshape(shape_t)
            return Tier2Entry(
                sid=sid,
                path=arena.path,
                shape=shape_t,
                dtype=dtype,
                nbytes=nbytes,
                tensor=tensor,
                offset=offset,
                aligned_size=aligned_size,
                _mm=arena.mm,
                _file=arena._file,
                _arena=arena,
                _pool=self._tier2_pool,
            )
        except Exception:
            self._tier2_pool.release_slice(arena, offset, aligned_size, unlink=True)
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

    def host_pool_bytes(self) -> int:
        """Return the host RAM that the worker holds for shards, staging, and idle blocks.

        Returns:
            Size of the host memory pool in bytes, or the Tier-1 bytes without a pool.
        """
        return self._host_pool.total_bytes if self._host_pool is not None else self.tier1_bytes()

    def host_idle_bytes(self) -> int:
        """Return the idle host RAM that :meth:`release_host_cache` can give back.

        Returns:
            Size of the idle blocks in bytes.
        """
        return self._host_pool.idle_bytes if self._host_pool is not None else 0

    def wants_idle_release(self) -> bool:
        """Return whether :meth:`release_host_cache` has work to do in addition to the idle blocks.

        Returns:
            ``True`` after an out-of-memory error, or if other programs need the RAM of the host copies.
        """
        if self._oom_limit is not None:
            return True
        return self._host_pool is not None and self.host_copy_bytes() > 0 and self._host_pool.is_low()

    def release_host_cache(self) -> int:
        """Give idle host memory back to the system, and the host copies if the free RAM is below the reserve.

        Returns:
            Number of bytes given back.
        """
        self._oom_limit = None
        if self._host_pool is None:
            return 0
        if self._host_pool.is_low():
            self._drop_copies(self._ram_copies, self.host_copy_bytes())
        return self._host_pool.release_idle()

    def close(self) -> None:
        """Release all stored shards and close/unlink all Tier-2 arena mappings."""
        self.tier0.clear()
        self.tier1.clear()
        for copies in (self._ram_copies, self._file_copies):
            self._drop_copies(copies, copies.total_bytes)
        for sid in list(self.tier2.keys()):
            self._discard_tier2_entry(sid, unlink=True)
        if self._tier2_pool is not None:
            self._tier2_pool.close()
        if self._host_pool is not None:
            self._host_pool.close()

    def unlink_tier2_files(self) -> None:
        """Delete the Tier-2 files without the worker lock, for a close that timed out."""
        if self._tier2_pool is not None:
            self._tier2_pool.unlink_files()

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
        self._leave_for_host(sid)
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
        self._leave_for_host(sid)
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
        self._leave_for_host(sid)
        self.tier1.pop(sid, None)
        self._discard_tier2_entry(sid)
        self.tier2[sid] = entry
        if self._on_tier_change is not None:
            self._on_tier_change(sid, MemoryTier.TIER2)
        self.direct_tier2_allocs += 1
        return entry.tensor

    def _spill_lru_tier1_to_tier2(self, protect: set[int]) -> int:
        """Spill the Tier-1 shard with the farthest expected use to Tier-2 mmap storage.

        Args:
            protect: Shard IDs pinned against spilling.

        Returns:
            Number of Tier-1 bytes freed, or ``0`` if no victim exists.
        """
        victim = self.uses.farthest(self.tier1.sizes, self.tier1, protect)
        if victim is None:
            return 0
        victim_t = self.tier1[victim]
        victim_bytes = self.nbytes(victim_t)
        self._sync_host_copies()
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
            Number of bytes promoted, or ``0`` when no promotion occurred, for example without free RAM.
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
        try:
            host = self._alloc_tier1_tensor(shape, dtype, protect=prot)
        except MemoryError:
            return 0
        self._copy_tensor_into(host, src)
        del src
        # The victims can use the nvme_budget of sid, but its file stays until they fit.
        self.tier2.pop(sid)
        try:
            self._make_ram_room(nbytes, protect=prot)
        except Exception:
            self.tier2[sid] = entry
            raise
        entry.close(unlink=True)
        self._leave_for_host(sid)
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
        size: int = 0,
    ) -> TierMoveStats:
        """Evict the unprotected Tier-0 shard with the farthest expected use to Tier-1 or Tier-2.

        Args:
            protect: Optional set of shard IDs pinned against eviction.
            sync_and_clear: Synchronize and flush allocator cache immediately when ``True``.
            size: Byte size of the shard that needs the room. A victim with this size is preferred.

        Returns:
            :class:`TierMoveStats` describing the single eviction (all zeros if none possible).
        """
        if not self.tier1_enabled and not self.tier2_enabled:
            return TierMoveStats()
        prot = protect or set()
        victim = self.uses.farthest(self.tier0.sizes, self.tier0, prot, size=size)
        if victim is None:
            return TierMoveStats()
        stats = self._leave_device(victim, prot)
        if sync_and_clear and stats.evictions > 0:
            self._sync_fn()
            self._empty_cache_fn()
        return stats

    def evict_for_budget(
        self,
        need_bytes: int,
        *,
        protect: set[int] | None = None,
        in_vram: bool = False,
    ) -> TierMoveStats:
        """Evict Tier-0 shards until ``need_bytes`` fits within Tier-0 headroom.

        Args:
            need_bytes: Additional Tier-0 bytes required for an incoming shard or op output.
            protect: Optional set of shard IDs pinned against eviction.
            in_vram: Whether the bytes are already allocated on the device. Then only the budget
                limits them, because the free VRAM no longer includes them.

        Returns:
            Aggregated :class:`TierMoveStats` across all evictions performed.
        """
        if not self.host_tier_enabled or self.vram_budget is None:
            return TierMoveStats()
        prot = protect or set()
        used = self.tier0_bytes()
        total = TierMoveStats()

        try:
            while True:
                over_budget = used + need_bytes > self._tier0_limit()
                cuda_short = (
                    not over_budget
                    and not in_vram
                    and not self.explicit_vram_budget
                    and need_bytes > 0
                    and self._cuda_lacks_vram(need_bytes)
                )
                if not over_budget and not cuda_short:
                    break
                try:
                    step = self.evict_one_lru(protect=prot, sync_and_clear=False, size=need_bytes)
                except MemoryError:
                    # The learned limit is only a hint. A full host tier must not make it an error.
                    if used + need_bytes > self.vram_budget or cuda_short:
                        raise
                    break
                if step.evictions == 0:
                    break
                used = max(0, used - step.freed_bytes)
                total = total + step
        finally:
            # Also after an error, because the CPU can read the evicted shards next.
            if total.evicted_bytes + total.evicted_to_tier2_bytes > 0:
                self._sync_fn()
                self._unsynced_host_copies = False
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
        self.note_use(sid)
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
                        try:
                            stage = self._alloc_host_tensor(entry.shape, entry.dtype)
                            self._copy_tensor_into(stage, mapped)
                        except HostMemoryError:
                            stage = mapped
                        is_pinned = self._is_tensor_pinned(stage)
                        dev_t = stage.to(device=dev, non_blocking=(dev.type == Backend.CUDA and is_pinned))
                        del stage
                    break
                except Exception as exc:
                    if not _is_oom_error(exc):
                        raise
                    self._sync_fn()
                    self._empty_cache_fn()
                    self.note_oom()
                    extra = self.evict_one_lru(protect=prot, sync_and_clear=True)
                    stats = stats + extra
                    if extra.evictions == 0:
                        if allow_tier1_fallback:
                            return mapped, stats
                        raise
            del mapped
            del self.tier2[sid]
            self._put_on_device(sid, dev_t)
            if nbytes > 0:
                self._keep_copy(sid, dev_t, entry=entry)
            else:
                entry.close(unlink=True)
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
            self.before_host_write()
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
                self.note_oom()
                extra = self.evict_one_lru(protect=prot, sync_and_clear=True)
                stats = stats + extra
                if extra.evictions == 0:
                    if allow_tier1_fallback:
                        self.before_host_write()
                        return cpu_t, stats
                    raise

        self.tier1.pop(sid, None)
        self._put_on_device(sid, dev_t)
        if nbytes > 0 and dev_t is not cpu_t and self._keeps_ram_copies:
            self._keep_copy(sid, dev_t, tensor=cpu_t)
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
        in_vram = target_dev.type != Backend.CPU and tensor.device == target_dev
        stats = self.evict_for_budget(delta_bytes, protect=prot, in_vram=in_vram)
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
                    self.note_oom()
                    extra = self.evict_one_lru(protect=prot, sync_and_clear=True)
                    stats = stats + extra
                    if extra.evictions == 0:
                        raise
        self.tier1.pop(sid, None)
        self._discard_tier2_entry(sid)
        self._put_on_device(sid, tensor)
        self._note_write(sid)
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
        shares_t2 = (sid in self.tier2) or self._shares_tier2_storage(tensor)
        on_cpu = tensor.device.type == Backend.CPU
        must_clone = on_cpu and new_bytes > 0 and (detach_staging or tensor.untyped_storage().nbytes() > new_bytes)
        # The free RAM already excludes a pinned host tensor, so only the budget limits it.
        adopt = (
            self.backend == Backend.CUDA
            and self.tier1_enabled
            and (self.ram_budget is None or new_bytes <= self.ram_budget)
            and on_cpu
            and new_bytes > 0
            and not shares_t2
            and not must_clone
            and self._is_tensor_pinned(tensor)
        )
        if self.tier2_enabled and not adopt and not self.fits_in_tier1(new_bytes):
            self.put_tier2(sid, tensor)
            return
        old_tier1_bytes = self.nbytes(self.tier1[sid]) if sid in self.tier1 else 0
        self._make_ram_room(max(0, new_bytes - old_tier1_bytes), protect={sid})
        try:
            if adopt or (on_cpu and not shares_t2 and not must_clone and self.backend != Backend.CUDA):
                cpu_t = tensor.detach()
            elif shares_t2 or (on_cpu and self.backend == Backend.CUDA and new_bytes > 0):
                cpu_t = self._alloc_tier1_tensor(tuple(int(d) for d in tensor.shape), tensor.dtype, protect={sid})
                self._copy_tensor_into(cpu_t, tensor.detach())
            elif on_cpu:
                cpu_t = tensor.detach().clone() if must_clone else tensor.detach()
            else:
                cpu_t, _ = self._to_tier1_tensor(tensor, protect={sid})
                self._sync_host_copies()
        except HostMemoryError:
            if not self.tier2_enabled:
                raise
            self.put_tier2(sid, tensor)
            return
        del tensor
        self._leave_for_host(sid)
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
        self._make_ram_room(max(0, need_bytes - old_tier1_bytes), protect={sid})
        try:
            t = self._alloc_tier1_tensor(tuple(shape), dtype, protect={sid})
        except HostMemoryError:
            if not self.tier2_enabled:
                raise
            return self.alloc_tier2(sid, shape, dtype)
        self._leave_for_host(sid)
        self._discard_tier2_entry(sid)
        self.tier1[sid] = t
        self.tier1.move_to_end(sid)
        if self._on_tier_change is not None:
            self._on_tier_change(sid, MemoryTier.TIER1)
        self.direct_tier1_allocs += 1
        return t

    def _forget(self, sid: int) -> None:
        """Remove the host copies and the use history of a freed shard.

        Args:
            sid: Shard identifier.
        """
        self._close_copies(sid)
        self.uses.forget(sid)

    def discard(self, sid: int) -> int | None:
        """Discard shard ``sid`` from any tier, immediately closing any Tier-2 mapping.

        Args:
            sid: Shard identifier.

        Returns:
            Discarded shard byte footprint, or ``None`` if absent.
        """
        self._forget(sid)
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
        self._forget(sid)
        t = self.tier0.pop(sid, None)
        if t is not None:
            return t
        t = self.tier1.pop(sid, None)
        if t is not None:
            return t
        entry = self.tier2.pop(sid, None)
        if entry is not None:
            t: torch.Tensor | None = None
            if entry.tensor is not None:
                t = entry.tensor.detach().clone()
            entry.close(unlink=True)
            return t
        return None

