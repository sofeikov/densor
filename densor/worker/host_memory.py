"""Host memory pool with exact block sizes for Tier-1 shards and staging buffers.

The pinned allocator of PyTorch rounds each block up to a power of two and keeps freed
blocks. :class:`HostMemoryPool` maps blocks with the needed size, locks their pages for fast
GPU copies, and gives them back to the system.
"""

from __future__ import annotations

import contextlib
import ctypes
import mmap
import threading
import weakref
from collections import deque
from collections.abc import Callable
from typing import Any

import torch

from ..logging_utils import get_logger

logger = get_logger(__name__)

DEFAULT_RAM_RESERVE: int = 2 * 1024 * 1024 * 1024
_MIB: int = 1024 * 1024


class HostMemoryError(MemoryError):
    """The host has not enough free RAM for a block."""


def default_ram_reserve(host_ram_total: int) -> int:
    """Return the host RAM that a worker leaves free by default.

    Args:
        host_ram_total: Total host RAM in bytes.

    Returns:
        2 GiB, or 10% of the RAM if that is less.
    """
    return min(DEFAULT_RAM_RESERVE, max(0, int(host_ram_total)) // 10)


def query_free_host_ram() -> int | None:
    """Return the host RAM that programs can still take without swapping.

    Returns:
        ``MemAvailable`` from ``/proc/meminfo`` in bytes, or ``None`` if the system has no such value.
    """
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


class HostBlock:
    """One anonymous memory map that belongs to a :class:`HostMemoryPool`."""

    __slots__ = ("address", "event", "locked", "memory", "size")

    def __init__(self, memory: mmap.mmap, size: int) -> None:
        """Wrap a memory map.

        Args:
            memory: Anonymous memory map.
            size: Size of the map in bytes.
        """
        self.memory: mmap.mmap | None = memory
        self.size: int = size
        self.address: int = ctypes.addressof(ctypes.c_char.from_buffer(memory))
        self.locked: bool = False
        self.event: Any = None


class HostMemoryPool:
    """Give out host tensors on blocks with the exact size, rounded up to full pages.

    A block returns to the pool when the last view of its tensor is gone. The pool keeps idle
    blocks inside the budget, because locking the pages of a new block takes longer than the
    copy to the GPU. The worker calls :meth:`release_idle` when it has nothing to do.
    """

    def __init__(
        self,
        device: torch.device,
        *,
        budget: Callable[[], int | None],
        reserve: int = 0,
    ) -> None:
        """Create an empty pool.

        Args:
            device: CUDA device that copies from and to the blocks.
            budget: Returns the current limit for used and idle blocks in bytes, or ``None``.
            reserve: Host RAM in bytes that must stay free after a new block. ``0`` turns the check off.
        """
        self.device: torch.device = device
        self.reserve: int = max(0, int(reserve))
        self._budget: Callable[[], int | None] = budget
        self._lock: threading.Lock = threading.Lock()
        self._returned: deque[HostBlock] = deque()
        self._idle: deque[HostBlock] = deque()
        self._used_bytes: int = 0
        self._idle_bytes: int = 0
        self._closed: bool = False
        self._warned_unlocked: bool = False

    @property
    def total_bytes(self) -> int:
        """Return the bytes of used and idle blocks.

        Returns:
            Host RAM in bytes that the pool holds now.
        """
        self._collect()
        return self._used_bytes + self._idle_bytes

    @property
    def idle_bytes(self) -> int:
        """Return the bytes of idle blocks.

        Returns:
            Host RAM in bytes that the pool can give back at once.
        """
        self._collect()
        return self._idle_bytes

    def has_room(self, nbytes: int, *, freeable: int = 0) -> bool:
        """Return whether a request can get a block without touching the reserve.

        Args:
            nbytes: Size of the request in bytes.
            freeable: Bytes in used blocks that the caller can free first.

        Returns:
            ``True`` if an idle block fits, or if the free RAM is enough.
        """
        size = self._block_size(nbytes)
        self._collect()
        with self._lock:
            fits = any(block.size == size for block in self._idle)
            idle = self._idle_bytes
        self._collect()
        if fits or self.reserve == 0:
            return True
        free = self._query_free()
        return free is None or free + idle + int(freeable) - size >= self.reserve

    def is_low(self) -> bool:
        """Return whether other programs left less free RAM than the reserve, also without the idle blocks.

        Returns:
            ``True`` if the worker should give more RAM back.
        """
        free = self._query_free() if self.reserve > 0 else None
        return free is not None and free + self.idle_bytes < self.reserve

    def allocate(self, shape: tuple[int, ...], dtype: torch.dtype, nbytes: int) -> torch.Tensor:
        """Return an uninitialized host tensor on its own block.

        Args:
            shape: Shape of the tensor.
            dtype: Type of the elements.
            nbytes: Size of the tensor in bytes. Must be positive.

        Returns:
            CPU tensor. Its pages are locked unless the driver refused.

        Raises:
            HostMemoryError: If the block would use the RAM reserve, or if the system gives no memory.
        """
        size = self._block_size(nbytes)
        try:
            with self._lock:
                self._take_returned_locked()
                block = self._pop_idle_locked(size)
                if block is None:
                    self._make_room_locked(size)
                    block = self._map_block(size)
                self._used_bytes += size
        finally:
            self._collect()
        try:
            self._wait_for_copies(block)
            assert block.memory is not None
            buffer = (ctypes.c_char * size).from_buffer(block.memory)
        except BaseException:
            self._on_free(block)
            raise
        weakref.finalize(buffer, self._on_free, block).atexit = False
        flat = torch.frombuffer(buffer, dtype=torch.uint8, count=nbytes)
        return flat.view(dtype).view(shape)

    def release_idle(self, keep: int = 0) -> int:
        """Give idle blocks back to the system, the oldest first.

        Args:
            keep: Number of idle bytes that can stay.

        Returns:
            Number of bytes given back.
        """
        with self._lock:
            self._take_returned_locked()
            freed = self._trim_locked(keep)
        self._collect()
        return freed

    def close(self) -> None:
        """Give all idle blocks back, and from now on give each block back when it returns.

        Tensors stay valid. A pool that keeps no idle blocks can end without locked pages.
        """
        # The garbage collector can call this while the same thread holds the lock, so do not wait.
        # The holder of the lock sees the flag before it leaves.
        self._closed = True
        self._collect()

    @staticmethod
    def _block_size(nbytes: int) -> int:
        """Round a size up to full pages.

        Args:
            nbytes: Size in bytes.

        Returns:
            Size of the block in bytes.
        """
        page = mmap.PAGESIZE
        return max(1, (int(nbytes) + page - 1) // page) * page

    def _make_room_locked(self, size: int) -> None:
        """Check the limits for a new block and free idle blocks if that helps.

        Args:
            size: Size of the new block in bytes.

        Raises:
            HostMemoryError: If the block would use the RAM reserve.
        """
        budget = self._budget()
        if budget is not None:
            self._trim_locked(max(0, budget - self._used_bytes - size))
        if self.reserve == 0:
            return
        while True:
            free = self._query_free()
            if free is None or free - size >= self.reserve:
                return
            # The free RAM does not rise by the exact size of a freed block, so check it again.
            if self._trim_locked(max(0, self._idle_bytes - (self.reserve + size - free))) == 0:
                break
        raise HostMemoryError(
            f"Not enough free host RAM: this needs {size / _MIB:.1f} MiB, {free / _MIB:.0f} MiB are free, and "
            f"{self.reserve / _MIB:.0f} MiB must stay free for other programs. The worker holds "
            f"{(self._used_bytes + self._idle_bytes) / _MIB:.0f} MiB now. Place fewer layers on this worker, "
            "start it with --nvme-cache-dir, or use a smaller --ram-reserve."
        )

    def _map_block(self, size: int) -> HostBlock:
        """Map a new block and lock its pages.

        Args:
            size: Size of the block in bytes.

        Returns:
            New block.

        Raises:
            HostMemoryError: If the system gives no memory.
        """
        try:
            block = HostBlock(mmap.mmap(-1, size), size)
        except (OSError, ValueError) as exc:
            raise HostMemoryError(f"The system gave no host RAM for {size / _MIB:.1f} MiB: {exc}") from exc
        try:
            self._lock_pages(block)
            block.locked = True
        except RuntimeError as exc:
            if not self._warned_unlocked:
                self._warned_unlocked = True
                # A stored log record must not keep the exception, because its frames keep the tensor.
                logger.warning("The driver cannot lock host memory. Copies to the GPU are slower: %s", str(exc))
            # Take the pages now, so that the next check of the free RAM sees them.
            ctypes.memset(block.address, 0, size)
        return block

    def _pop_idle_locked(self, size: int) -> HostBlock | None:
        """Take the oldest idle block with a given size, because its last copy is most likely complete.

        Args:
            size: Size of the block in bytes.

        Returns:
            Idle block, or ``None``.
        """
        for index, block in enumerate(self._idle):
            if block.size == size:
                del self._idle[index]
                self._idle_bytes -= size
                return block
        return None

    def _take_returned_locked(self) -> None:
        """Move returned blocks to the idle blocks."""
        while self._returned:
            block = self._returned.popleft()
            self._used_bytes -= block.size
            self._idle_bytes += block.size
            self._idle.append(block)

    def _trim_locked(self, keep: int) -> int:
        """Unmap the oldest idle blocks.

        Args:
            keep: Number of idle bytes that can stay.

        Returns:
            Number of bytes given back.
        """
        freed = 0
        while self._idle and self._idle_bytes > keep:
            block = self._idle.popleft()
            self._idle_bytes -= block.size
            freed += block.size
            self._wait_for_copies(block)
            if block.locked:
                self._unlock_pages(block)
            # The map ends with its last reference. An explicit close fails while Python still
            # destroys the buffer object of the last tensor.
            block.memory = None
        return freed

    def _on_free(self, block: HostBlock) -> None:
        """Take a block back after its last tensor view is gone.

        Python can call this at any point, also while this thread holds the lock.

        Args:
            block: Block that is no longer in use.
        """
        with contextlib.suppress(Exception):
            block.event = self._record_event()
        self._returned.append(block)
        self._collect()

    def _collect(self) -> None:
        """Process returned blocks, unless another call holds the lock and will do it."""
        while (self._returned or (self._closed and self._idle)) and self._lock.acquire(blocking=False):
            try:
                self._take_returned_locked()
                if self._closed:
                    self._trim_locked(0)
            finally:
                self._lock.release()

    def _wait_for_copies(self, block: HostBlock) -> None:
        """Wait until the GPU no longer reads or writes a block.

        Args:
            block: Block that is not in use by a tensor.
        """
        event = block.event
        block.event = None
        if event is not None:
            event.synchronize()

    def _query_free(self) -> int | None:
        """Return the free host RAM.

        Returns:
            Free host RAM in bytes, or ``None`` if unknown.
        """
        return query_free_host_ram()

    def _record_event(self) -> Any:
        """Mark the current end of the GPU work.

        Returns:
            CUDA event on the default stream of the device.
        """
        return torch.cuda.default_stream(self.device).record_event()

    def _lock_pages(self, block: HostBlock) -> None:
        """Lock the pages of a block for direct GPU copies.

        Args:
            block: New block.

        Raises:
            RuntimeError: If the driver refuses.
        """
        with torch.cuda.device(self.device):
            code = int(torch.cuda.cudart().cudaHostRegister(block.address, block.size, 0))
        if code != 0:
            raise RuntimeError(f"cudaHostRegister failed with code {code}")

    def _unlock_pages(self, block: HostBlock) -> None:
        """Unlock the pages of a block.

        Args:
            block: Idle block with locked pages.
        """
        code = int(torch.cuda.cudart().cudaHostUnregister(block.address))
        if code != 0:
            logger.warning("cudaHostUnregister failed with code %d", code)
