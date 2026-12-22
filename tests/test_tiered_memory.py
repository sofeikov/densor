"""Unit and integration tests for Tier-0 VRAM <-> Tier-1 pinned RAM LRU unified memory."""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest import mock

import torch

import densor
from densor import device_module, smi
from densor.enums import (
    Backend,
    BinaryOp,
    InplaceInitOp,
    MatmulOp,
    MemoryTier,
    ReduceOp,
    RpcCommand,
    UnaryOp,
)
from densor.judge.cluster import LocalCluster
from densor.worker import (
    DEFAULT_CUDA_RAM_FRACTION,
    DEFAULT_CUDA_VRAM_HIGH_WATER,
    DEFAULT_CUDA_VRAM_RESERVE,
    DensorWorker,
    ShardStore,
)

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024


def _load_state_updater() -> ModuleType:
    """Dynamically load ``nvml_shim/state_updater.py`` for telemetry tests.

    Returns:
        Loaded ``densor_state_updater`` module object.
    """
    path = Path(__file__).resolve().parent.parent / "nvml_shim" / "state_updater.py"
    spec = importlib.util.spec_from_file_location("densor_state_updater_tiered", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _reset_runtime() -> None:
    """Clean up global ``densor.RUNTIME`` state between tests."""
    gc.collect()
    densor.RUNTIME.sweep_freed()
    if densor.RUNTIME._cluster is not None:
        densor.RUNTIME._cluster.close()
        densor.RUNTIME._cluster = None
    densor.RUNTIME._storages.clear()
    densor.RUNTIME._endpoints = None


class ShardStoreUnitTests(unittest.TestCase):
    """Unit tests for :class:`ShardStore` LRU ordering, promotions, and budgets."""

    def test_lru_eviction_order_touch_and_protect(self) -> None:
        """Verify strict LRU eviction order, MRU refresh on touch, and ``protect`` pinning."""
        store = ShardStore(
            device=torch.device(Backend.CPU),
            total_vram=8 * _GIB,
            host_ram_total=64 * _GIB,
            vram_budget=256,
            ram_budget=4096,
        )
        # Each float32 (4, 8) tensor is 128 bytes; budget is 256 bytes (2 shards fit in Tier-0)
        t1 = torch.full((4, 8), 1.0, dtype=torch.float32)
        t2 = torch.full((4, 8), 2.0, dtype=torch.float32)
        t3 = torch.full((4, 8), 3.0, dtype=torch.float32)
        t0_empty = torch.empty((0, 8), dtype=torch.float32)

        store.put_tier0(0, t0_empty)
        store.put_tier0(1, t1)
        store.put_tier0(2, t2)
        self.assertEqual(store.evictions, 0)

        # Touch shard 1 so shard 2 becomes LRU; adding shard 3 must evict shard 2 (never 0-byte shard 0)
        got1, mv1 = store.ensure_in_vram(1)
        self.assertEqual(mv1.promotions, 0)
        self.assertTrue(torch.equal(got1, t1))

        mv_put = store.put_tier0(3, t3)
        self.assertEqual(mv_put.evictions, 1)
        self.assertEqual(mv_put.evicted_bytes, 128)
        self.assertIn(0, store.tier0)
        self.assertIn(1, store.tier0)
        self.assertIn(3, store.tier0)
        self.assertIn(2, store.tier1)
        self.assertEqual(store.tier_of(2), MemoryTier.TIER1)

        # Promote shard 2 while protecting shard 1 -> must evict shard 3 instead of shard 1
        got2, mv2 = store.ensure_in_vram(2, protect={1})
        self.assertEqual(mv2.evictions, 1)
        self.assertEqual(mv2.promotions, 1)
        self.assertTrue(torch.equal(got2, t2))
        self.assertIn(1, store.tier0)
        self.assertIn(2, store.tier0)
        self.assertIn(3, store.tier1)

        # MutableMapping parity
        self.assertEqual(len(store), 4)
        self.assertIn(3, store)
        self.assertTrue(torch.equal(store[3], t3))
        del store[3]
        self.assertNotIn(3, store)
        self.assertEqual(len(store), 3)

    def test_ensure_many_protects_mutual_inputs_and_enforces_ram_budget(self) -> None:
        """Verify batch promotion prevents mutual eviction and ``ram_budget`` caps Tier-1."""
        store = ShardStore(
            device=torch.device(Backend.CPU),
            total_vram=8 * _GIB,
            host_ram_total=64 * _GIB,
            vram_budget=256,
            ram_budget=384,
        )
        for sid in (1, 2, 3, 4):
            store.put_tier0(sid, torch.full((4, 8), float(sid), dtype=torch.float32))

        # 2 shards in Tier-0 (256B), 2 shards in Tier-1 (256B); promoting 1 and 2 together must keep both in Tier-0
        tensors, stats = store.ensure_many_in_vram([1, 2])
        self.assertEqual(len(tensors), 2)
        self.assertIn(1, store.tier0)
        self.assertIn(2, store.tier0)
        self.assertEqual(stats.promotions, 2)
        self.assertEqual(store.tier1_bytes(), 256)

        # Tighten ram_budget to current Tier-1 usage (256B): adding a 5th shard tries to evict 128B -> MemoryError
        store.ram_budget = 256
        with self.assertRaises(MemoryError):
            store.put_tier0(5, torch.full((4, 8), 5.0, dtype=torch.float32))


class BackendPolicyAndMockedCudaTests(unittest.TestCase):
    """Tests for CUDA default memory policies, MPS unified-memory skip, and pinned DMA."""

    def test_cuda_default_budgets_and_opt_out(self) -> None:
        """Verify CUDA enables Tier-1 with free-VRAM / 75% RAM defaults and allows ``0`` opt-out."""
        total_vram = 16 * _GIB
        host_ram = 64 * _GIB
        with (
            mock.patch.object(torch.cuda, "mem_get_info", return_value=(15 * _GIB, total_vram)),
            mock.patch.object(torch.cuda, "get_device_name", return_value="NVIDIA GeForce RTX 5070 Ti"),
            mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
            mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
            mock.patch("densor.worker._query_host_ram", return_value=(8 * _GIB, host_ram)),
            mock.patch("densor.worker._query_nvidia_smi", return_value=None),
        ):
            w_default = DensorWorker(name="cuda-default", device=torch.device("cuda:0"))
            try:
                self.assertTrue(w_default.store.tier1_enabled)
                self.assertFalse(w_default.store.explicit_vram_budget)
                self.assertEqual(w_default.vram_budget, 15 * _GIB - DEFAULT_CUDA_VRAM_RESERVE)
                self.assertEqual(w_default.ram_budget, int(host_ram * DEFAULT_CUDA_RAM_FRACTION))
                info = w_default._info()
                self.assertEqual(info["tier0_total"], total_vram)
                self.assertEqual(info["tier0_used"], 0)
                self.assertEqual(info["tier1_total"], int(host_ram * DEFAULT_CUDA_RAM_FRACTION))
                self.assertTrue(info["tier1_enabled"])
            finally:
                w_default.close()

            w_disabled = DensorWorker(
                name="cuda-disabled",
                device=torch.device("cuda:0"),
                vram_budget=0,
            )
            try:
                self.assertFalse(w_disabled.store.tier1_enabled)
                self.assertIsNone(w_disabled.vram_budget)
                info_dis = w_disabled._info()
                self.assertFalse(info_dis["tier1_enabled"])
                self.assertEqual(info_dis["tier1_total"], 0)
            finally:
                w_disabled.close()

    def test_cuda_default_budget_has_a_lower_limit(self) -> None:
        """A card that is busy at start, or an unknown free size, keeps the fraction of the total."""
        for free_vram in (0, 6 * _GIB):
            store = ShardStore(
                device=torch.device("cuda:0"),
                total_vram=16 * _GIB,
                host_ram_total=64 * _GIB,
                free_vram=free_vram,
            )
            self.assertEqual(store.vram_budget, int(16 * _GIB * DEFAULT_CUDA_VRAM_HIGH_WATER))
            self.assertFalse(store.explicit_vram_budget)

    def test_mps_skips_tier1_by_default_but_honors_explicit_budget(self) -> None:
        """Verify MPS skips Tier-1 by default (unified memory) unless explicit budget is set."""
        mps_total = 25 * _GIB
        with (
            mock.patch.object(torch.mps, "recommended_max_memory", return_value=mps_total, create=True),
            mock.patch.object(torch.mps, "current_allocated_memory", return_value=512 * _MIB, create=True),
            mock.patch.object(torch.mps, "driver_allocated_memory", return_value=512 * _MIB, create=True),
            mock.patch.object(torch.mps, "synchronize", return_value=None, create=True),
            mock.patch.object(torch.mps, "empty_cache", return_value=None, create=True),
            mock.patch("densor.worker._get_mac_chip_name", return_value="Apple M1 Pro (MPS)"),
            mock.patch("densor.worker._query_ioreg_gpu", return_value={"ioreg_in_use": 512 * _MIB, "util_gpu": 5}),
            mock.patch("densor.worker._query_host_ram", return_value=(12 * _GIB, 32 * _GIB)),
        ):
            w_mps = DensorWorker(name="mps-default", device=torch.device(Backend.MPS))
            try:
                self.assertFalse(w_mps.store.tier1_enabled)
                self.assertIsNone(w_mps.vram_budget)
                info = w_mps._info()
                self.assertFalse(info["tier1_enabled"])
                self.assertEqual(info["tier0_total"], mps_total)
                self.assertEqual(info["tier1_total"], 0)
            finally:
                w_mps.close()

            w_mps_stress = DensorWorker(
                name="mps-stress",
                device=torch.device(Backend.MPS),
                vram_budget=2 * _MIB,
            )
            try:
                self.assertTrue(w_mps_stress.store.tier1_enabled)
                self.assertEqual(w_mps_stress.vram_budget, 2 * _MIB)
                info_stress = w_mps_stress._info()
                self.assertTrue(info_stress["tier1_enabled"])
                self.assertEqual(info_stress["tier0_total"], 2 * _MIB)
            finally:
                w_mps_stress.close()

    def test_cuda_single_copy_pinned_dma_and_fallback(self) -> None:
        """Verify CUDA eviction allocates pinned host memory with single non-blocking copy and handles pin failure."""
        pin_calls: list[tuple[tuple[int, ...], bool]] = []
        sync_calls = 0

        orig_empty = torch.empty

        def _fake_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
            pin = bool(kwargs.pop("pin_memory", False))
            shape = args[0] if (args and isinstance(args[0], (tuple, list))) else tuple(args)
            pin_calls.append((tuple(int(d) for d in shape), pin))
            return orig_empty(shape, dtype=kwargs.get("dtype", torch.float32), device=Backend.CPU)

        def _fake_sync() -> None:
            nonlocal sync_calls
            sync_calls += 1

        store = ShardStore(
            device=torch.device("cuda:0"),
            total_vram=16 * _GIB,
            host_ram_total=64 * _GIB,
            vram_budget=256,
            ram_budget=4096,
            sync_fn=_fake_sync,
            target_device_fn=lambda _dt: torch.device(Backend.CPU),
        )
        t1 = torch.full((4, 8), 7.0, dtype=torch.float32)
        t2 = torch.full((4, 8), 8.0, dtype=torch.float32)
        t3 = torch.full((4, 8), 9.0, dtype=torch.float32)

        with (
            mock.patch.object(torch, "empty", side_effect=_fake_empty),
            mock.patch.object(torch.Tensor, "copy_", autospec=True) as mock_copy,
        ):
            store.put_tier0(1, t1)
            store.put_tier0(2, t2)
            store.put_tier0(3, t3)

        self.assertEqual(store.evictions, 1)
        self.assertEqual(sync_calls, 1)
        self.assertEqual(pin_calls, [((4, 8), True)])
        self.assertEqual(mock_copy.call_count, 1)
        self.assertTrue(mock_copy.call_args.kwargs.get("non_blocking"))

        # Simulate pin_memory failure -> gracefully falls back to pageable CPU copy without crashing
        def _fail_pin_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
            if kwargs.get("pin_memory"):
                raise RuntimeError("cudaHostAlloc failed: out of locked memory")
            return orig_empty(*args, **kwargs)

        with mock.patch.object(torch, "empty", side_effect=_fail_pin_empty):
            mv = store.evict_one_lru()
        self.assertEqual(mv.evictions, 1)
        self.assertTrue(store._warned_pin_failure)

        # Simulate pinned promotion calling to(device=..., non_blocking=True)
        dev_targets: list[tuple[torch.device, bool]] = []
        orig_to = torch.Tensor.to

        def _spy_to(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            dev = kwargs.get("device")
            if dev is not None:
                dev_targets.append((torch.device(dev), bool(kwargs.get("non_blocking", False))))
                kwargs["device"] = torch.device(Backend.CPU)
                kwargs["non_blocking"] = False
            return orig_to(self_t, *args, **kwargs)

        store._target_device_fn = lambda _dt: torch.device("cuda:0")
        with (
            mock.patch.object(torch.Tensor, "is_pinned", return_value=True),
            mock.patch.object(torch.Tensor, "to", new=_spy_to),
        ):
            _, prom_stats = store.ensure_in_vram(1)
        self.assertEqual(prom_stats.promotions, 1)
        self.assertEqual(dev_targets, [(torch.device("cuda:0"), True)])


class WorkerEvictionOomAndOversizedTests(unittest.TestCase):
    """Tests for worker pre-eviction, OOM retry, oversized Tier-1 ops, and GET behavior."""

    def tearDown(self) -> None:
        """Reset runtime between tests."""
        _reset_runtime()

    def test_oom_retry_and_oversized_direct_tier1_ops(self) -> None:
        """Verify OOM triggers extra LRU eviction + retry and oversized (> vram_budget) shards work without OOM."""
        # 1024-byte Tier-0 budget, 64 KiB Tier-1 budget
        worker = DensorWorker(
            name="oom-test",
            device=torch.device(Backend.CPU),
            vram_budget=1024,
            ram_budget=64 * 1024,
        )
        try:
            # 1. Inject simulated OOM on the first torch.relu call while unprotected shards sit in Tier-0
            a = torch.full((4, 16), 2.0, dtype=torch.float32)  # 256 B
            b = torch.full((4, 16), 3.0, dtype=torch.float32)  # 256 B
            c = torch.full((4, 16), 4.0, dtype=torch.float32)  # 256 B (total 768 B <= 1024 B)
            for sid_put, ten in ((1, a), (2, b), (3, c)):
                worker.handle(
                    {"cmd": RpcCommand.PUT, "shard_id": sid_put, "shape": [4, 16], "dtype": "float32"},
                    ten.numpy().tobytes(),
                )
            self.assertEqual(worker.store.tier0_bytes(), 768)

            orig_relu = torch.relu
            relu_attempts = 0

            def _flaky_relu(t: torch.Tensor) -> torch.Tensor:
                nonlocal relu_attempts
                relu_attempts += 1
                if relu_attempts == 1:
                    raise torch.OutOfMemoryError("CUDA out of memory")
                return orig_relu(t)

            with mock.patch.object(torch, "relu", side_effect=_flaky_relu):
                resp, _ = worker.handle(
                    {"cmd": RpcCommand.UNARY, "in_id": 3, "out_id": 4, "op": UnaryOp.RELU},
                    b"",
                )
            self.assertTrue(resp["ok"])
            self.assertEqual(relu_attempts, 2)
            self.assertGreaterEqual(worker.store.oom_retries, 1)
            self.assertGreaterEqual(resp.get("evicted", 0), 1)
            self.assertEqual(worker._shard_tier(1), MemoryTier.TIER1)
            self.assertEqual(worker._shard_tier(4), MemoryTier.TIER0)

            # 2. Oversized single shard (2048 B > 1024 B vram_budget -> simulates > 16 GiB on 16 GiB GPU)
            big_cpu = torch.arange(512, dtype=torch.float32).reshape(16, 32) - 100.0  # 2048 B
            resp_put, _ = worker.handle(
                {"cmd": RpcCommand.PUT, "shard_id": 10, "shape": [16, 32], "dtype": "float32"},
                big_cpu.numpy().tobytes(),
            )
            self.assertTrue(resp_put["ok"])
            self.assertEqual(worker._shard_tier(10), MemoryTier.TIER1)
            self.assertGreaterEqual(worker.store.direct_tier1_allocs, 1)

            # ALLOC_EMPTY oversized -> direct Tier-1 + INPLACE_INIT
            resp_ae, _ = worker.handle(
                {"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": 11, "shape": [16, 32], "dtype": "float32"},
                b"",
            )
            self.assertTrue(resp_ae["ok"])
            self.assertEqual(worker._shard_tier(11), MemoryTier.TIER1)
            worker.handle({"cmd": RpcCommand.INPLACE_INIT, "shard_id": 11, "op": InplaceInitOp.FILL, "value": 3.5}, b"")

            # UNARY, BINARY, REDUCE, MM, COPY_SHARD on oversized Tier-1 shards
            worker.handle({"cmd": RpcCommand.UNARY, "in_id": 10, "out_id": 12, "op": UnaryOp.RELU}, b"")
            worker.handle({"cmd": RpcCommand.BINARY, "a_id": 12, "b_id": 11, "out_id": 13, "op": BinaryOp.ADD}, b"")
            worker.handle({"cmd": RpcCommand.COPY_SHARD, "src_id": 13, "dst_id": 14}, b"")
            _, red_raw = worker.handle({"cmd": RpcCommand.REDUCE, "in_id": 14, "op": ReduceOp.SUM}, b"")
            rhs = torch.ones((32, 4), dtype=torch.float32)  # output (16, 4) = 256 B fits in Tier-0!
            worker.handle(
                {
                    "cmd": RpcCommand.MM,
                    "a_id": 14,
                    "out_id": 15,
                    "op": MatmulOp.MM,
                    "b_nbytes": len(rhs.numpy().tobytes()),
                    "b_shape": [32, 4],
                    "b_dtype": "float32",
                },
                rhs.numpy().tobytes(),
            )

            # GET & GET_SLICE must read Tier-1 directly without promoting shard 10 to Tier-0
            prom_before = worker.promotions
            get_resp, get_raw = worker.handle({"cmd": RpcCommand.GET, "shard_id": 14}, b"")
            self.assertEqual(get_resp["tier"], MemoryTier.TIER1)
            self.assertEqual(worker.promotions, prom_before)
            got_14 = torch.frombuffer(bytearray(get_raw), dtype=torch.float32).reshape(16, 32)
            expected_14 = torch.relu(big_cpu) + 3.5
            self.assertTrue(torch.allclose(got_14, expected_14))

            slice_resp, slice_raw = worker.handle(
                {"cmd": RpcCommand.GET_SLICE, "shard_id": 14, "ranges": [[[0, 2]], [[0, 4]]]},
                b"",
            )
            self.assertEqual(slice_resp["tier"], MemoryTier.TIER1)
            self.assertEqual(worker.promotions, prom_before)
            got_slice = torch.frombuffer(bytearray(slice_raw), dtype=torch.float32).reshape(2, 4)
            self.assertTrue(torch.allclose(got_slice, expected_14[:2, :4]))

            mm_resp, mm_raw = worker.handle({"cmd": RpcCommand.GET, "shard_id": 15}, b"")
            self.assertEqual(mm_resp["tier"], MemoryTier.TIER0)
            got_mm = torch.frombuffer(bytearray(mm_raw), dtype=torch.float32).reshape(16, 4)
            self.assertTrue(torch.allclose(got_mm, expected_14 @ rhs))

            red_val = torch.frombuffer(bytearray(red_raw), dtype=torch.float32).item()
            self.assertAlmostEqual(red_val, float(expected_14.sum().item()), places=2)
        finally:
            worker.close()


class UnifiedPoolIntegrationTests(unittest.TestCase):
    """End-to-end tests across densor:0 oversubscription, AdamW, profiler, and telemetry."""

    def tearDown(self) -> None:
        """Reset runtime between tests."""
        _reset_runtime()

    def test_oversubscribed_allocation_adamw_profiler_and_telemetry(self) -> None:
        """Verify >4x vram_budget tensors, AdamW ZeRO-offload, profiler DMA deltas, and telemetry."""
        budget = 64 * 1024  # 64 KiB per worker
        ram_cap = 16 * _MIB
        with LocalCluster(num_workers=2, device=Backend.CPU, vram_budget=budget, ram_budget=ram_cap) as lc:
            # 1. Oversubscribe Tier-0 by > 4x with multiple tensors + a single tensor > combined Tier-0
            big_cpu = torch.randn(256, 256, dtype=torch.float32)  # 256 KiB total -> 128 KiB/worker > 64 KiB budget!
            with densor.profile(print_summary=False) as prof:
                big_d = big_cpu.to("densor:0")
                res_d = (big_d.relu() + 1.0).sum()
                res_cpu = (big_cpu.relu() + 1.0).sum()
                self.assertAlmostEqual(float(res_d.item()), float(res_cpu.item()), places=2)

                # Print corner slice while shards reside in Tier-1 -> should not promote
                prom_before = sum(w.promotions for w in lc.workers)
                rendered = repr(big_d)
                self.assertIn("@tier1", rendered)
                self.assertEqual(sum(w.promotions for w in lc.workers), prom_before)

                # 2. Small MLP + AdamW training under tight Tier-0 budget
                torch.manual_seed(42)
                w_c = torch.nn.Parameter(torch.randn(128, 128, dtype=torch.float32) * 0.1)
                w_d = torch.nn.Parameter(w_c.detach().to("densor:0"))
                opt_c = torch.optim.AdamW([w_c], lr=1e-2)
                opt_d = torch.optim.AdamW([w_d], lr=1e-2)

                x_c = torch.randn(32, 128, dtype=torch.float32)
                x_d = x_c.to("densor:0")

                opt_c.zero_grad()
                ((x_c @ w_c).relu() ** 2).mean().backward()
                opt_c.step()

                opt_d.zero_grad()
                ((x_d @ w_d).relu() ** 2).mean().backward()
                opt_d.step()
                densor.synchronize()

                self.assertTrue(torch.allclose(w_d.cpu(), w_c, atol=1e-4, rtol=1e-4))

                # 3. Inspect cluster_info, format_status, nvml_shim state_updater, and densor-smi
                infos = densor.cluster_info()
                for info in infos:
                    self.assertIn("tier0_used", info)
                    self.assertIn("tier0_total", info)
                    self.assertIn("tier1_used", info)
                    self.assertIn("tier1_total", info)
                    self.assertIn("tier0_shards", info)
                    self.assertIn("tier1_shards", info)
                    self.assertEqual(info["tier0_total"], budget)
                    self.assertEqual(info["tier1_total"], ram_cap)
                    self.assertGreater(info["tier1_used"], 0)
                    self.assertGreater(info["tier1_shards"], 0)

                status_txt = device_module.format_status()
                self.assertIn("Tier-0=", status_txt)
                self.assertIn("Tier-1=", status_txt)
                self.assertIn("evictions=", status_txt)

                state_mod = _load_state_updater()
                payload = state_mod.build_cluster_state_payload(infos, now=1797166035.0)
                self.assertEqual(payload["total_bytes"], 2 * (budget + ram_cap))
                self.assertGreater(payload["used_bytes"], 0)
                self.assertIn("promotions", payload)

                workers_arg = ",".join(f"{ep['name']}={ep['host']}:{ep['port']}" for ep in lc.endpoints)
                buf = io.StringIO()
                with (
                    mock.patch.object(smi, "can_use_nvml_shim", return_value=None),
                    mock.patch.object(smi, "probe_local_macos_gpu", return_value=None),
                    contextlib.redirect_stdout(buf),
                ):
                    rc = smi.main(["--workers", workers_arg, "--json"])
                self.assertEqual(rc, 0)
                snap = json.loads(buf.getvalue())
                self.assertEqual(snap["unified"]["pool_total_bytes"], 2 * (budget + ram_cap))
                self.assertGreater(snap["unified"]["tier1_used_bytes"], 0)

                # Also verify rendered table with simulated 16G CUDA + 48G Tier-1 + 25.5G MPS (~89.5 GiB)
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
                    sim_infos = [
                        {
                            "name": "ubuntu-rtx5070ti",
                            "backend": Backend.CUDA,
                            "device_name": "NVIDIA GeForce RTX 5070 Ti",
                            "total_vram": 16 * _GIB,
                            "used_vram": 2 * _GIB,
                            "tier0_total": 16 * _GIB,
                            "tier0_used": 10 * _GIB,
                            "tier1_total": 48 * _GIB,
                            "tier1_used": 14 * _GIB,
                            "tier0_shards": 2,
                            "tier1_shards": 3,
                            "evictions": 5,
                            "promotions": 2,
                            "torch_allocated": 10 * _GIB,
                            "num_shards": 5,
                            "util_gpu": 72,
                        },
                        {
                            "name": "mac-mps",
                            "backend": Backend.MPS,
                            "device_name": "Apple M1 Pro (MPS)",
                            "total_vram": 25 * _GIB,
                            "used_vram": 6 * _GIB,
                            "tier0_total": 25 * _GIB,
                            "tier0_used": 6 * _GIB,
                            "tier1_total": 0,
                            "tier1_used": 0,
                            "tier0_shards": 5,
                            "tier1_shards": 0,
                            "evictions": 0,
                            "promotions": 0,
                            "torch_allocated": 6 * _GIB,
                            "num_shards": 5,
                            "util_gpu": 30,
                        },
                    ]
                    sim_payload = state_mod.build_cluster_state_payload(sim_infos, now=1797166035.0)
                    tf.write(json.dumps(sim_payload))
                    tf_path = tf.name
                try:
                    tbl_buf = io.StringIO()
                    with contextlib.redirect_stdout(tbl_buf):
                        self.assertEqual(smi.main(["--state-file", tf_path]), 0)
                    tbl = tbl_buf.getvalue()
                    self.assertIn("89.0GiB", tbl)
                    self.assertIn("Unified (MPS)", tbl)
                finally:
                    os.unlink(tf_path)

                del big_d, res_d, w_d, opt_d, x_d

            self.assertGreater(prof.tier1_dma_bytes, 0)
            self.assertGreater(prof.tier1_evictions, 0)

            gc.collect()
            densor.RUNTIME.sweep_freed()
            densor.synchronize()
            for w in lc.workers:
                end_info = w._info()
                self.assertEqual(end_info["num_shards"], 0)
                self.assertEqual(end_info["tier0_used"], 0)
                self.assertEqual(end_info["tier1_used"], 0)


if __name__ == "__main__":
    unittest.main()
