"""Tests for models that are larger than the GPU. See docs/design/oversized-models.md."""

from __future__ import annotations

import tempfile
import unittest
from collections.abc import Callable
from typing import Any
from unittest import mock

import torch

import densor
from densor.enums import Backend, MemoryTier
from densor.judge.cluster import LocalCluster
from densor.worker.host_memory import HostMemoryError
from densor.worker.residency import UseHistory, next_gap
from densor.worker.store import ShardStore

_SIZE: int = 128


def _store(room: int, *, ram: int | None = 4096, nvme: str | None = None, nvme_budget: int | None = None) -> ShardStore:
    """Create a store on the CPU.

    Args:
        room: Number of shards that fit in Tier-0.
        ram: Tier-1 budget in bytes.
        nvme: Directory for Tier-2.
        nvme_budget: Tier-2 budget in bytes.

    Returns:
        Empty store.
    """
    return ShardStore(
        device=torch.device(Backend.CPU),
        total_vram=1 << 30,
        host_ram_total=1 << 30,
        vram_budget=room * _SIZE,
        ram_budget=ram,
        nvme_cache_dir=nvme,
        nvme_budget=nvme_budget,
    )


def _shard(value: float) -> torch.Tensor:
    """Create a shard with 128 bytes.

    Args:
        value: Value of all elements.

    Returns:
        New tensor.
    """
    return torch.full((4, 8), float(value))


def _use(store: ShardStore, sid: int) -> torch.Tensor:
    """Run one command that reads a shard.

    Args:
        store: Shard store.
        sid: Shard identifier.

    Returns:
        Tensor in Tier-0.
    """
    store.uses.clock += 1
    return store.ensure_in_vram(sid)[0]


class UseHistoryTests(unittest.TestCase):
    """The expected next use of a shard."""

    def test_next_gap(self) -> None:
        """Patterns with one, two and three uses in a step are found."""
        for uses, wanted in (
            ((7,), 0),
            ((0, 900), 900),
            ((0, 900, 1810), 910),
            ((0, 890, 900, 1790), 10),
            ((0, 10, 900, 910), 890),
            ((0, 5, 25, 900, 905), 20),
            ((0, 50, 900), 50),
            ((0, 100, 200, 5000, 5100), 100),
            ((0, 100, 5000, 5100, 5200), 100),
        ):
            with self.subTest(uses=uses):
                self.assertEqual(next_gap(uses), wanted)

    def test_choice(self) -> None:
        """A weight that was just used leaves before a new result, and an unused shard leaves in the end."""
        uses = UseHistory()
        sizes = dict.fromkeys(range(6), _SIZE)
        for _ in range(3):
            for sid in range(4):
                uses.clock += 1
                uses.note(sid)
        uses.clock += 1
        uses.note(4)
        self.assertEqual(uses.farthest(sizes, range(5), set()), 3)
        self.assertEqual(uses.farthest(sizes, range(5), {3}), 2)
        for _ in range(3):
            for sid in range(4):
                uses.clock += 1
                uses.note(sid)
        self.assertEqual(uses.farthest(sizes, range(5), set()), 4)
        uses.forget(4)
        self.assertNotIn(4, uses.due)
        self.assertIsNone(uses.farthest(dict.fromkeys(range(2), 0), range(2), set()))


class HostCopyTests(unittest.TestCase):
    """Evictions without a copy."""

    def test_circle_moves_only_what_does_not_fit(self) -> None:
        """Four weights with room for three move two shards in a round, and none goes back."""
        store = _store(3)
        for sid in range(4):
            store.put_tier0(sid, _shard(sid))
        for _ in range(4):
            for sid in range(4):
                _use(store, sid)
        promoted, written, dropped = store.promotions, store.tier0_to_tier1_bytes, store.dropped_bytes
        for _ in range(5):
            for sid in range(4):
                self.assertTrue(torch.equal(_use(store, sid), _shard(sid)))
        self.assertLessEqual(store.promotions - promoted, 10)
        self.assertEqual(store.tier0_to_tier1_bytes, written)
        self.assertEqual(store.dropped_bytes - dropped, (store.promotions - promoted) * _SIZE)
        self.assertLessEqual(store.tier1_bytes() + store.host_copy_bytes(), 4 * _SIZE)

    def test_writes_survive(self) -> None:
        """A write after the promotion makes the host copy invalid."""
        def _replace(store: ShardStore, _t: torch.Tensor) -> None:
            """Store a new tensor under the same identifier."""
            store.put_tier0(0, _shard(5.0))

        writes: dict[str, Callable[[ShardStore, torch.Tensor], object]] = {
            "in place": lambda _s, t: t.add_(1),
            "view": lambda _s, t: t.view(-1)[3:5].fill_(9),
            "strided view": lambda _s, t: t.detach().as_strided((2, 2), (8, 1), 1).zero_(),
            "other type": lambda _s, t: t.view(torch.int32).fill_(1),
            "out": lambda _s, t: torch.mul(t, 3, out=t),
            "item": lambda _s, t: t.__setitem__((1, 1), 4.0),
            "replaced": _replace,
            "same tensor stored again": lambda s, t: s.put_tier0(0, t.mul_(2)),
        }
        for name, write in writes.items():
            for nvme in (False, True):
                with self.subTest(write=name, nvme=nvme), tempfile.TemporaryDirectory() as folder:
                    store = _store(1, ram=0 if nvme else 4096, nvme=folder if nvme else None)
                    store.put_tier0(0, _shard(1.0))
                    store.put_tier0(1, _shard(2.0))
                    with torch.no_grad():
                        write(store, _use(store, 0))
                    wanted = store.tier0[0].clone()
                    self.assertFalse(torch.equal(wanted, _shard(1.0)))
                    _use(store, 1)
                    self.assertNotIn(0, store.tier0)
                    self.assertTrue(torch.equal(_use(store, 0), wanted))
                    store.close()

    def test_file_is_written_once(self) -> None:
        """A shard from Tier-2 goes back to its file without a second write."""
        with tempfile.TemporaryDirectory() as folder:
            store = _store(1, ram=0, nvme=folder)
            for sid in range(3):
                store.put_tier0(sid, _shard(sid))
            for sid in range(3):
                _use(store, sid)
            written = store.tier0_to_tier2_bytes
            for sid in (0, 1, 2) * 3:
                self.assertTrue(torch.equal(_use(store, sid), _shard(sid)))
            self.assertEqual(store.tier0_to_tier2_bytes, written)
            store.close()
            self.assertEqual(store.tier2_arena_count(), 0)

    def test_limits_drop_copies_first(self) -> None:
        """Host copies give way before the store reports a full tier."""
        store = _store(2, ram=3 * _SIZE)
        for sid in range(4):
            store.put_tier0(sid, _shard(sid))
        _use(store, 0)
        _use(store, 1)
        self.assertGreater(store.host_copy_bytes(), 0)
        for sid in (4,):
            store.put_tier0(sid, _shard(sid))
        self.assertLessEqual(store.tier1_bytes() + store.host_copy_bytes(), 3 * _SIZE)
        for sid in range(5):
            self.assertTrue(torch.equal(store[sid], _shard(sid)))
        with self.assertRaises(MemoryError):
            store.put_tier0(5, _shard(5))

        with tempfile.TemporaryDirectory() as folder:
            store = _store(1, ram=0, nvme=folder, nvme_budget=2 * _SIZE)
            store.put_tier0(0, _shard(0))
            store.put_tier0(1, _shard(1))
            _use(store, 0)
            store.put_tier2(5, _shard(5))
            for sid in (0, 1, 5):
                self.assertTrue(torch.equal(store[sid], _shard(sid)))
            store.close()

    def test_low_ram_drops_copies(self) -> None:
        """An allocation that finds too little free RAM gets the RAM of the host copies."""
        store = _store(1)
        store.put_tier0(0, _shard(0))
        store.put_tier0(1, _shard(1))
        _use(store, 0)
        self.assertEqual(store.host_copy_bytes(), _SIZE)
        pool = mock.Mock()
        store._host_pool = pool
        # A load calls this function without the lock of the worker, so it must not touch the copies.
        pool.allocate.side_effect = HostMemoryError("low")
        with self.assertRaises(HostMemoryError):
            store._alloc_host_tensor((4, 8), torch.float32)
        self.assertEqual(store.host_copy_bytes(), _SIZE)
        pool.allocate.side_effect = [HostMemoryError("low"), _shard(7)]
        self.assertTrue(torch.equal(store._alloc_tier1_tensor((4, 8), torch.float32), _shard(7)))
        self.assertEqual(store.host_copy_bytes(), 0)
        store._host_pool = None

    def test_idle_worker_gives_copies_back_only_if_ram_is_low(self) -> None:
        """The copies stay while there is enough free RAM."""
        store = _store(1)
        store.put_tier0(0, _shard(0))
        store.put_tier0(1, _shard(1))
        _use(store, 0)
        for low in (False, True):
            store._host_pool = mock.Mock(**{"is_low.return_value": low, "release_idle.return_value": 0})
            self.assertEqual(store.wants_idle_release(), low)
            store.release_host_cache()
            self.assertEqual(store.host_copy_bytes(), 0 if low else _SIZE)
        store._host_pool = None

    def test_cpu_write_waits_for_the_upload(self) -> None:
        """After an eviction without a copy, a CPU write into the shard waits for the GPU once."""
        store = _store(1)
        store._sync_fn = mock.Mock()
        store.put_tier0(0, _shard(0))
        store.put_tier0(1, _shard(1))
        _use(store, 0)
        store._host_pool = mock.Mock()
        store._sync_fn.reset_mock()
        _use(store, 0)
        store._leave_device(0, set())
        store._sync_fn.assert_not_called()
        store.before_host_write()
        store.before_host_write()
        store._sync_fn.assert_called_once()
        store._host_pool = None

    def test_no_copies_without_a_limit(self) -> None:
        """Without a budget and without a pool, nothing would drop the copies."""
        store = _store(1, ram=None)
        store.put_tier0(0, _shard(0))
        store.put_tier0(1, _shard(1))
        _use(store, 0)
        self.assertEqual(store.host_copy_bytes(), 0)

    def test_copies_of_operands_count_for_the_budget(self) -> None:
        """The copies of the operands of the current command are dropped too."""
        store = _store(3, ram=2 * _SIZE)
        store.put_tier1(0, _shard(0))
        store.put_tier1(1, _shard(1))
        store.put_tier0(2, _shard(2))
        store.ensure_many_in_vram([0, 1])
        self.assertEqual(store.host_copy_bytes(), 2 * _SIZE)
        store.put_tier0(5, _shard(5), protect={0, 1})
        self.assertIn(2, store.tier1)
        self.assertLessEqual(store.tier1_bytes() + store.host_copy_bytes(), 2 * _SIZE)

    def test_shard_from_a_file_moves_up(self) -> None:
        """When Tier-1 has room again, shards from Tier-2 stay there and not in their files."""
        with tempfile.TemporaryDirectory() as folder:
            store = _store(2, ram=4 * _SIZE, nvme=folder)
            for sid in range(4):
                store.put_tier2(sid, _shard(sid))
            for _ in range(3):
                for sid in range(4):
                    _use(store, sid)
            read = store.tier2_to_tier0_bytes
            for sid in range(4):
                self.assertTrue(torch.equal(_use(store, sid), _shard(sid)))
            self.assertEqual(store.tier2_to_tier0_bytes, read)
            store.close()

    def test_same_size_and_learned_limit(self) -> None:
        """A victim of the same size is preferred, and an out-of-memory error lowers the limit until the worker is idle."""
        uses = UseHistory()
        for _ in range(3):
            for sid in range(20):
                uses.clock += 1
                uses.note(sid)
        sizes = {sid: 64 if sid % 2 else 128 for sid in range(20)}
        self.assertEqual(uses.farthest(sizes, range(20), set(), size=64), 19)
        self.assertEqual(uses.farthest(sizes, range(20), set(), size=128), 18)
        self.assertEqual(uses.farthest({**sizes, 3: 32}, range(20), set(), size=32), 19)

        store = _store(8)
        for sid in range(6):
            store.put_tier0(sid, _shard(sid))
        store.note_oom()
        store.put_tier0(6, _shard(6))
        self.assertEqual(store.tier0_bytes(), 6 * _SIZE)
        self.assertTrue(store.wants_idle_release())
        store.release_host_cache()
        for sid in (7, 8):
            store.put_tier0(sid, _shard(sid))
        self.assertEqual(store.tier0_bytes(), 8 * _SIZE)

        store = _store(8, ram=2 * _SIZE)
        for sid in range(4):
            store.put_tier0(sid, _shard(sid))
        store.note_oom()
        for sid in range(4, 10):
            store.put_tier0(sid, _shard(sid))
        self.assertEqual((store.tier0_bytes(), store.tier1_bytes()), (8 * _SIZE, 2 * _SIZE))

    def test_freed_and_moved_shards_leave_no_copy(self) -> None:
        """A freed shard and a shard that a host tier replaced have no host copy."""
        for leave in (lambda s: s.discard(0), lambda s: s.remove(0), lambda s: s.__delitem__(0), lambda s: s.put_tier1(0, _shard(3))):
            store = _store(1)
            store.put_tier0(0, _shard(0))
            store.put_tier0(1, _shard(1))
            _use(store, 0)
            self.assertEqual(store.host_copy_bytes(), _SIZE)
            leave(store)
            self.assertEqual(store.host_copy_bytes(), 0)

    def test_small_model_has_no_history(self) -> None:
        """A store that is less than half full records nothing."""
        store = _store(100)
        for sid in range(40):
            store.put_tier0(sid, _shard(sid))
            store.ensure_in_vram(sid)
        self.assertFalse(store.tracks_uses)
        self.assertEqual(store.uses.due, {})


class WorkerTests(unittest.TestCase):
    """A worker with less Tier-0 than the model."""

    def test_scaled_gradients_survive(self) -> None:
        """The fused optimizer divides the gradients by the scale in place, and an eviction keeps that."""
        size = 16 * 16 * 4
        with LocalCluster(num_workers=1, device=Backend.CPU, vram_budget=6 * size, ram_budget=8 << 20) as cluster:
            weight = torch.nn.Parameter(torch.ones(16, 16, device="densor:0"))
            weight.grad = torch.full((16, 16), 2048.0, device="densor:0")
            others = [torch.ones(16, 16, device="densor:0") for _ in range(5)]
            # The gradient goes to the host, so the optimizer step promotes it and keeps a host copy.
            for other in others:
                other.sum().cpu()
            optimizer: Any = torch.optim.AdamW([weight], lr=0.01, fused=True)
            optimizer.grad_scale, optimizer.found_inf = torch.tensor(1024.0), torch.tensor(0.0)
            optimizer.step()
            for other in others:
                (other + 1).sum().cpu()
            self.assertGreater(cluster.workers[0].store.evictions, 0)
            self.assertEqual(weight.grad.cpu().tolist(), [[2.0] * 16] * 16)

    def test_parallel_loads_do_not_fill_tier1_twice(self) -> None:
        """A load that chose Tier-1 goes to Tier-0 if another load took the room."""
        with LocalCluster(num_workers=1, device=Backend.CPU, vram_budget=8 * _SIZE, ram_budget=2 * _SIZE) as cluster:
            worker = cluster.workers[0]
            with worker.lock:
                for sid in range(900, 908):
                    worker.store.put_tier0(sid, _shard(sid))
                self.assertTrue(worker.store.loads_to_tier1(_SIZE))
                worker.store.put_tier1(908, _shard(908))
                worker.store.put_tier0(900, _shard(900)[:1].clone())
                worker.store.ram_budget = _SIZE
                tier, _ = worker._commit_loaded_host_locked(910, _shard(910)[:2].clone(), _SIZE // 2, MemoryTier.TIER1, {}, redirected=True)
                self.assertEqual(tier, MemoryTier.TIER0)
                for sid in range(900, 911):
                    worker.store.discard(sid)

    def test_training_and_inference_match_the_cpu(self) -> None:
        """Weights that the fused optimizer changed survive their eviction, and inference copies nothing back."""
        torch.manual_seed(0)
        plain = torch.nn.Sequential(*[torch.nn.Linear(64, 64) for _ in range(6)])
        x = torch.randn(4, 64)
        with LocalCluster(num_workers=1, device=Backend.CPU, vram_budget=80 * 1024, ram_budget=4 << 20) as cluster:
            model = torch.nn.Sequential(*[torch.nn.Linear(64, 64) for _ in range(6)])
            model.load_state_dict(plain.state_dict())
            model.to("densor:0")
            for net, data in ((plain, x), (model, x.to("densor:0"))):
                optimizer = torch.optim.AdamW(net.parameters(), lr=0.01, fused=True)
                for _ in range(4):
                    net(data).square().mean().backward()
                    optimizer.step()
                    optimizer.zero_grad()
            store = cluster.workers[0].store
            self.assertGreater(store.evictions, 0)
            with torch.no_grad():
                for _ in range(4):
                    found = model(x.to("densor:0")).cpu()
                torch.testing.assert_close(found, plain(x), rtol=1e-4, atol=1e-5)
                densor.RUNTIME.sweep_freed()
                before, moved = store.tier0_to_tier1_bytes, store.promotions
                for _ in range(3):
                    model(x.to("densor:0")).cpu()
                self.assertGreater(store.promotions, moved)
                self.assertEqual(store.tier0_to_tier1_bytes, before)


if __name__ == "__main__":
    unittest.main()
