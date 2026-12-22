"""Tests for the host memory pool with exact block sizes and its use in the shard store."""

from __future__ import annotations

import gc
import mmap
import tempfile
import threading
import unittest
from typing import Any
from unittest import mock

import torch

from densor.enums import Backend, MemoryTier
from densor.hf_placement import _host_capacity_bytes
from densor.worker.host_memory import HostBlock, HostMemoryError, HostMemoryPool, default_ram_reserve
from densor.worker.store import ShardStore

_MIB = 1024 * 1024
_GIB = 1024 * _MIB
_PAGE = mmap.PAGESIZE


class _Event:
    """Stand-in for a CUDA event that logs when the pool waits for it."""

    def __init__(self, log: list[str]) -> None:
        """Create the event.

        Args:
            log: List that gets one entry for each wait.
        """
        self.log: list[str] = log

    def synchronize(self) -> None:
        """Log the wait."""
        self.log.append("wait")


class _Pool(HostMemoryPool):
    """Pool without a driver, with a simulated amount of free RAM."""

    def __init__(self, free: int | None = None, budget: int | None = None, **kwargs: Any) -> None:
        """Create the pool.

        Args:
            free: Simulated free RAM in bytes before the first block, or ``None`` if unknown.
            budget: Limit for used and idle blocks in bytes.
            **kwargs: Further arguments of the pool.
        """
        super().__init__(torch.device("cuda:0"), budget=lambda: budget, **kwargs)
        self.free: int | None = free
        self.refuse_lock: bool = False
        self.log: list[str] = []

    def _query_free(self) -> int | None:
        """Return the simulated free RAM.

        Returns:
            Free RAM in bytes.
        """
        return self.free

    def _record_event(self) -> Any:
        """Log the event.

        Returns:
            Fake event.
        """
        self.log.append("event")
        return _Event(self.log)

    def _lock_pages(self, block: HostBlock) -> None:
        """Take the block from the simulated free RAM.

        Args:
            block: New block.

        Raises:
            RuntimeError: If the test asks for a refusal.
        """
        if self.refuse_lock:
            raise RuntimeError("refused")
        if self.free is not None:
            self.free -= block.size
        self.log.append("lock")

    def _unlock_pages(self, block: HostBlock) -> None:
        """Give the block back to the simulated free RAM.

        Args:
            block: Idle block.
        """
        if self.free is not None:
            self.free += block.size
        self.log.append("unlock")


def _tensor(pool: HostMemoryPool, nbytes: int) -> torch.Tensor:
    """Allocate a byte tensor from a pool.

    Args:
        pool: Source pool.
        nbytes: Number of elements.

    Returns:
        Host tensor.
    """
    return pool.allocate((nbytes,), torch.uint8, nbytes)


class HostMemoryPoolTests(unittest.TestCase):
    """Tests of the pool itself."""

    def test_block_has_the_size_of_the_tensor(self) -> None:
        """A block is at most one page larger than its tensor, and not a power of two."""
        pool = _Pool()
        nbytes = 5 * _MIB + 6
        t = pool.allocate((nbytes // 2,), torch.bfloat16, nbytes)
        self.assertEqual(pool.total_bytes, 5 * _MIB + _PAGE)
        self.assertEqual(t.untyped_storage().nbytes(), nbytes)
        t.fill_(1.5)
        self.assertEqual(float(t.sum(dtype=torch.float64)), 1.5 * t.numel())

    def test_shapes_and_types(self) -> None:
        """Scalars, matrices and boolean tensors keep their shape and values."""
        pool = _Pool()
        for value in (
            torch.tensor(7, dtype=torch.int64),
            torch.arange(12, dtype=torch.float32).reshape(3, 4),
            torch.tensor([[True, False, True]]),
        ):
            t = pool.allocate(tuple(value.shape), value.dtype, value.numel() * value.element_size())
            t.copy_(value)
            self.assertTrue(torch.equal(t, value))

    def test_block_returns_with_the_last_view(self) -> None:
        """A view keeps the block in use. After it, the pool uses the block again for the same size."""
        pool = _Pool()
        t = _tensor(pool, _MIB)
        view = t[10:20].view(2, 5)
        address = t.data_ptr()
        del t
        self.assertEqual(pool.idle_bytes, 0)
        del view
        self.assertEqual(pool.idle_bytes, _MIB)
        again = _tensor(pool, _MIB)
        self.assertEqual(again.data_ptr(), address)
        self.assertEqual((pool.total_bytes, pool.idle_bytes), (_MIB, 0))
        # The pool waits for running copies before the second use.
        self.assertEqual(pool.log, ["lock", "event", "wait"])

    def test_release_waits_before_it_unlocks(self) -> None:
        """The event comes before the unlock, and all memory goes back."""
        pool = _Pool(free=10 * _MIB)
        del_me = _tensor(pool, _MIB)
        del del_me
        self.assertEqual(pool.release_idle(), _MIB)
        self.assertEqual(pool.log, ["lock", "event", "wait", "unlock"])
        self.assertEqual((pool.total_bytes, pool.free), (0, 10 * _MIB))

    def test_release_starts_with_the_oldest(self) -> None:
        """Reuse and release both take the oldest idle block, whose copy is most likely complete."""
        pool = _Pool()
        tensors = [_tensor(pool, _MIB) for _ in range(4)]
        addresses = [t.data_ptr() for t in tensors]
        while tensors:
            tensors.pop(0)
        self.assertEqual(pool.release_idle(keep=2 * _MIB), 2 * _MIB)
        self.assertEqual([_tensor(pool, _MIB).data_ptr() for _ in range(1)], addresses[2:3])

    def test_budget_frees_idle_blocks(self) -> None:
        """A new size makes the pool give back idle blocks of other sizes at the budget."""
        pool = _Pool(budget=3 * _MIB)
        a, b = _tensor(pool, _MIB), _tensor(pool, _MIB)
        del a
        c = _tensor(pool, 2 * _MIB)
        self.assertEqual((pool.total_bytes, pool.idle_bytes), (3 * _MIB, 0))
        del b, c

    def test_reserve_stops_with_a_clear_error(self) -> None:
        """The pool never goes below the reserve, and the state stays correct after the error."""
        pool = _Pool(free=10 * _MIB, reserve=4 * _MIB)
        held = [_tensor(pool, 2 * _MIB) for _ in range(3)]
        self.assertFalse(pool.has_room(_PAGE))
        self.assertTrue(pool.has_room(_PAGE, freeable=2 * _MIB))
        with self.assertRaisesRegex(HostMemoryError, "--nvme-cache-dir"):
            _tensor(pool, 1)
        self.assertEqual((pool.total_bytes, pool.free), (6 * _MIB, 4 * _MIB))
        held.pop()
        # The idle block does not fit, so the pool gives it back first.
        t = _tensor(pool, _MIB)
        self.assertEqual((pool.total_bytes, pool.free), (5 * _MIB, 5 * _MIB))
        del t

    def test_without_free_ram_value_or_reserve_there_is_no_check(self) -> None:
        """An unknown free size and a reserve of zero turn the check off."""
        self.assertEqual(_tensor(_Pool(free=None, reserve=_GIB), 8).numel(), 8)
        self.assertEqual(_tensor(_Pool(free=0, reserve=0), 8).numel(), 8)

    def test_refused_lock_gives_a_usable_block(self) -> None:
        """If the driver refuses, the tensor works and the pool does not unlock it later."""
        pool = _Pool()
        pool.refuse_lock = True
        with self.assertLogs("densor.worker.host_memory", "WARNING") as logs:
            a, b = _tensor(pool, _MIB), _tensor(pool, _MIB)
        self.assertEqual(len(logs.records), 1)
        a.fill_(3)
        self.assertEqual(int(a.sum()), 3 * _MIB)
        del a, b
        self.assertEqual(pool.release_idle(), 2 * _MIB)
        self.assertNotIn("unlock", pool.log)

    def test_free_inside_a_pool_call_does_not_block(self) -> None:
        """The garbage collector can free a tensor while the same thread holds the pool lock."""
        pool = _Pool()
        held = [_tensor(pool, _MIB)]
        original = pool._map_block

        def map_and_free(size: int) -> HostBlock:
            """Free the first tensor inside the lock.

            Args:
                size: Size of the new block.

            Returns:
                New block.
            """
            held.clear()
            return original(size)

        with mock.patch.object(pool, "_map_block", side_effect=map_and_free):
            t = _tensor(pool, 2 * _MIB)
        self.assertEqual((pool.total_bytes, pool.idle_bytes), (3 * _MIB, _MIB))
        del t

    def test_many_threads(self) -> None:
        """Threads never share a block, and the count is zero at the end."""
        pool = _Pool()
        errors: list[str] = []

        def work(seed: int) -> None:
            """Allocate, fill, check, and free blocks.

            Args:
                seed: Value for this thread.
            """
            for step in range(60):
                t = _tensor(pool, _PAGE * (1 + (seed + step) % 3))
                t.fill_(seed)
                if not bool((t == seed).all()):
                    errors.append(f"thread {seed} step {step}")

        threads = [threading.Thread(target=work, args=(n,)) for n in range(1, 7)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        gc.collect()
        self.assertEqual(errors, [])
        # At most six blocks of each of the three sizes were in use at the same time.
        self.assertLessEqual(pool.total_bytes, 6 * (1 + 2 + 3) * _PAGE)
        pool.release_idle()
        self.assertEqual(pool.total_bytes, 0)

    def test_default_reserve(self) -> None:
        """The default is 2 GiB, or 10% on a small machine."""
        self.assertEqual(default_ram_reserve(64 * _GIB), 2 * _GIB)
        self.assertEqual(default_ram_reserve(10 * _GIB), _GIB)


class ShardStoreHostMemoryTests(unittest.TestCase):
    """Tests of the store with a simulated CUDA host."""

    def test_capacity_uses_the_free_ram(self) -> None:
        """An automatic ``max_memory`` counts only the RAM that the worker can take."""
        info = {"tier1_total": 23, "host_ram_total": 30, "host_ram_used": 8, "ram_reserve": 2}
        self.assertEqual(_host_capacity_bytes(info), 20)
        self.assertEqual(_host_capacity_bytes({**info, "host_pool_bytes": 5}), 23)
        self.assertEqual(_host_capacity_bytes({**info, "ram_reserve": 0}), 23)
        self.assertEqual(_host_capacity_bytes({"tier1_total": 0}), 0)

    def test_reserve_option(self) -> None:
        """The default depends on the RAM. Only CUDA workers have a pool, and negative values fail."""
        kwargs: dict[str, Any] = {"total_vram": _GIB, "host_ram_total": 64 * _GIB}
        cuda = torch.device("cuda:0")
        self.assertEqual(ShardStore(device=cuda, **kwargs).ram_reserve, 2 * _GIB)
        self.assertEqual(ShardStore(device=cuda, ram_reserve=5, **kwargs).ram_reserve, 5)
        self.assertIsNone(ShardStore(device=torch.device(Backend.CPU), **kwargs)._host_pool)
        with self.assertRaises(ValueError):
            ShardStore(device=cuda, ram_reserve=-1, **kwargs)

    def _store(self, pool: _Pool, **kwargs: Any) -> ShardStore:
        """Create a CUDA store whose device tensors are on the CPU.

        Args:
            pool: Pool for the host tensors.
            **kwargs: Further arguments of the store.

        Returns:
            Store with the pool.
        """
        store = ShardStore(
            device=torch.device("cuda:0"),
            total_vram=16 * _GIB,
            host_ram_total=64 * _GIB,
            target_device_fn=lambda _dt: torch.device(Backend.CPU),
            **kwargs,
        )
        store._host_pool = pool
        self.addCleanup(store.close)
        return store

    def test_eviction_takes_and_returns_the_exact_size(self) -> None:
        """Weights that move to Tier-1 take their size in RAM, and a discard gives it back."""
        pool = _Pool(free=_GIB)
        store = self._store(pool, vram_budget=3 * _MIB, ram_budget=64 * _MIB)
        for sid in range(4):
            store.put_tier0(sid, torch.full((3 * _MIB,), sid, dtype=torch.uint8))
        self.assertEqual((store.tier1_bytes(), store.host_pool_bytes()), (9 * _MIB, 9 * _MIB))
        self.assertTrue(bool((store[1] == 1).all()))
        for sid in range(4):
            store.discard(sid)
        self.assertEqual(store.host_idle_bytes(), 9 * _MIB)
        self.assertEqual(store.release_host_cache(), 9 * _MIB)
        self.assertEqual(pool.free, _GIB)

    def test_low_ram_raises_without_nvme_and_keeps_the_shard(self) -> None:
        """The eviction fails with the clear error, and the shard stays readable in Tier-0."""
        pool = _Pool(free=4 * _MIB, reserve=3 * _MIB)
        store = self._store(pool, vram_budget=2 * _MIB, ram_budget=64 * _MIB)
        store.put_tier0(1, torch.full((2 * _MIB,), 5, dtype=torch.uint8))
        with self.assertRaises(HostMemoryError):
            store.put_tier0(2, torch.zeros(2 * _MIB, dtype=torch.uint8))
        self.assertEqual(store.tier_of(1), MemoryTier.TIER0)
        self.assertTrue(bool((store[1] == 5).all()))

    def test_low_ram_moves_shards_to_nvme(self) -> None:
        """With Tier-2, the oldest Tier-1 shard goes to NVMe, and the reserve stays free."""
        with tempfile.TemporaryDirectory() as tmp:
            pool = _Pool(free=5 * _MIB, reserve=2 * _MIB)
            store = self._store(pool, vram_budget=_MIB, ram_budget=64 * _MIB, nvme_cache_dir=tmp)
            for sid in range(6):
                store.put_tier0(sid, torch.full((_MIB,), sid, dtype=torch.uint8))
            self.assertEqual([store.tier_of(sid) for sid in (0, 1)], [MemoryTier.TIER2] * 2)
            self.assertEqual([store.tier_of(sid) for sid in (2, 3, 4)], [MemoryTier.TIER1] * 3)
            self.assertGreaterEqual(pool.free or 0, 2 * _MIB)
            # Another program takes all RAM. New shards go straight to NVMe.
            pool.free = -10 * _MIB
            self.assertFalse(store.fits_in_tier1(_MIB))
            store.put_tier1(9, torch.full((_MIB,), 9, dtype=torch.uint8))
            self.assertEqual(store.tier_of(9), MemoryTier.TIER2)
            for sid in (0, 1, 2, 3, 4, 5, 9):
                self.assertTrue(bool((store[sid] == sid).all()))
            # A shard on NVMe still reaches the GPU when there is no RAM for the staging buffer.
            store._target_device_fn = lambda _dt: torch.device("meta")
            store.discard(5)
            value, _ = store.ensure_in_vram(9)
            self.assertEqual((value.device.type, store.tier_of(9)), ("meta", MemoryTier.TIER0))
            store.close()


if __name__ == "__main__":
    unittest.main()
