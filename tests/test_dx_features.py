"""Tests for safe print(), densor.profile(), and DENSOR_DEBUG=1 async tracebacks."""

from __future__ import annotations

import inspect
import io
import os
import socket
import threading
import time
import unittest
from typing import Any
from unittest.mock import patch

import torch

import densor
from densor.enums import Backend, RpcCommand
from densor.runtime import ShardSpec
from densor.worker import DensorWorker, _serve_client


class _SpyWorker(DensorWorker):
    """DensorWorker recording RPC calls and allowing fault injection in tests."""

    def __init__(self, name: str, device: torch.device) -> None:
        super().__init__(name=name, device=device)
        self.recorded_rpcs: list[tuple[RpcCommand, dict[str, Any], int]] = []
        self.fail_cmd: RpcCommand | None = None
        self.fail_message: str = "injected worker failure"
        self.tier1_shards: set[int] = set()

    def clear_recorded(self) -> None:
        """Clear recorded RPC call history on this spy worker."""
        self.recorded_rpcs.clear()

    def handle(self, req: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
        """Handle an RPC request while supporting fault injection and recording."""
        cmd = RpcCommand(req["cmd"])
        if self.fail_cmd is not None and cmd == self.fail_cmd:
            raise RuntimeError(self.fail_message)
        resp, resp_payload = super().handle(req, payload)
        self.recorded_rpcs.append((cmd, dict(req), len(resp_payload)))
        return resp, resp_payload


def _start_spy_worker(name: str) -> tuple[_SpyWorker, socket.socket, int]:
    """Start an in-process spy CPU worker listening on an ephemeral loopback port."""
    worker = _SpyWorker(name=name, device=torch.device(Backend.CPU))
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(32)

    def _serve() -> None:
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            threading.Thread(target=_serve_client, args=(conn, worker), daemon=True).start()

    threading.Thread(target=_serve, daemon=True).start()
    return worker, srv, port


class _ClusterTestBase(unittest.TestCase):
    """Base test case managing shared in-process spy workers across a test class."""

    _workers: list[_SpyWorker] = []
    _servers: list[socket.socket] = []

    @classmethod
    def _setup_workers(cls, names: list[str]) -> None:
        """Start named spy workers and connect the global Densor runtime."""
        cls._workers = []
        cls._servers = []
        endpoints = []
        for name in names:
            w, srv, port = _start_spy_worker(name)
            cls._workers.append(w)
            cls._servers.append(srv)
            endpoints.append({"name": name, "host": "127.0.0.1", "port": port})
        densor.connect(endpoints)

    @classmethod
    def _teardown_workers(cls) -> None:
        """Close the Densor runtime cluster and worker server sockets."""
        if densor.RUNTIME._cluster is not None:
            densor.RUNTIME._cluster.close()
            densor.RUNTIME._cluster = None
        for srv in cls._servers:
            srv.close()
        for worker in cls._workers:
            worker.close()
        cls._servers.clear()
        cls._workers.clear()


class CornerPrintTests(_ClusterTestBase):
    """Tests for O(1) corner-sliced ``repr(tensor)`` rendering without full gathers."""

    @classmethod
    def setUpClass(cls) -> None:
        """Start three heterogeneous-named test workers."""
        cls._setup_workers(["cuda-0", "cpu-1", "mps-2"])

    @classmethod
    def tearDownClass(cls) -> None:
        """Tear down test workers after the class completes."""
        cls._teardown_workers()

    def setUp(self) -> None:
        """Reset recorded RPCs and fault injections before each test."""
        for w in self._workers:
            w.clear_recorded()
            w.fail_cmd = None
            w.tier1_shards.clear()

    def test_20_gib_tensor_print_under_50ms_without_full_gather(self) -> None:
        """Verify formatting a 20 GiB virtual tensor uses only edge ``GET_SLICE`` RPCs."""
        # 65536 * 81920 * 4 bytes = 20.0 GiB virtual tensor across 3 workers
        shape = (65536, 81920)
        shards = [
            ShardSpec(worker_idx=0, shard_id=90001, start=0, end=21846),
            ShardSpec(worker_idx=1, shard_id=90002, start=21846, end=43691),
            ShardSpec(worker_idx=2, shard_id=90003, start=43691, end=65536),
        ]
        # Back each huge shard with a 1-element zero-stride expanded view (4 bytes RAM each)
        self._workers[0].shards[90001] = torch.tensor([[1.25]], dtype=torch.float32).expand(21846, 81920)
        self._workers[1].shards[90002] = torch.tensor([[999.0]], dtype=torch.float32).expand(21845, 81920)
        self._workers[2].shards[90003] = torch.tensor([[-2.5]], dtype=torch.float32).expand(21845, 81920)

        huge = densor.RUNTIME._wrap_shards(shape, torch.float32, shards)
        # Warm persistent TCP sockets before timing
        densor.cluster_info()
        for w in self._workers:
            w.clear_recorded()

        times = []
        for _ in range(3):
            for w in self._workers:
                w.clear_recorded()
            t0 = time.perf_counter()
            rendered = repr(huge)
            times.append((time.perf_counter() - t0) * 1000.0)
        # A busy test machine can stop one try for a long time.
        elapsed_ms = min(times)

        self.assertLess(elapsed_ms, 50.0, f"repr(20 GiB tensor) took {elapsed_ms:.2f} ms")

        # The garbage collector can send a FREE for an older tensor at any time.
        w0_cmds, w1_cmds, w2_cmds = (
            [c for c, _, _ in w.recorded_rpcs if c != RpcCommand.FREE] for w in self._workers
        )
        self.assertEqual(w0_cmds, [RpcCommand.GET_SLICE])
        self.assertEqual(w1_cmds, [])  # middle worker is completely skipped
        self.assertEqual(w2_cmds, [RpcCommand.GET_SLICE])
        self.assertNotIn(RpcCommand.GET, w0_cmds + w1_cmds + w2_cmds)

        total_rx = sum(rx for w in self._workers for _, _, rx in w.recorded_rpcs)
        self.assertLess(total_rx, 512)

        self.assertIn("...", rendered)
        self.assertIn("device='densor:0'", rendered)
        self.assertIn("size=(65536, 81920)", rendered)
        self.assertIn("placement='", rendered)
        self.assertIn("20.0 GiB", rendered)
        self.assertIn("cuda-0[0:21846]@tier0", rendered)
        self.assertIn("mps-2[43691:65536]@tier0", rendered)

    def test_large_materialized_tensor_corner_values_and_strided_views(self) -> None:
        """Verify base, transposed, and strided views match CPU PyTorch corner output."""
        cpu_t = torch.arange(100 * 100, dtype=torch.float32).reshape(100, 100)
        d_t = cpu_t.to("densor:0")
        densor.synchronize()

        for w in self._workers:
            w.clear_recorded()

        d_repr = repr(d_t)
        all_cmds = [c for w in self._workers for c, _, _ in w.recorded_rpcs]
        self.assertNotIn(RpcCommand.GET, all_cmds)
        self.assertIn(RpcCommand.GET_SLICE, all_cmds)
        self.assertIn("...", d_repr)
        self.assertIn("size=(100, 100)", d_repr)
        self.assertIn("placement='", d_repr)
        # Verify top-left and bottom-right corners match CPU PyTorch formatting exactly
        cpu_body = repr(cpu_t)[:-1]  # strip trailing ')'
        self.assertTrue(d_repr.startswith(cpu_body), f"Mismatch:\n{d_repr}\nvs\n{cpu_body}")

        # Non-base transposed and strided slice views also use GET_SLICE (flat_offsets)
        for w in self._workers:
            w.clear_recorded()
        d_t_repr = repr(d_t.t())
        t_cmds = [c for w in self._workers for c, _, _ in w.recorded_rpcs]
        self.assertNotIn(RpcCommand.GET, t_cmds)
        self.assertIn(RpcCommand.GET_SLICE, t_cmds)
        cpu_t_body = repr(cpu_t.t())[:-1]
        self.assertTrue(d_t_repr.startswith(cpu_t_body), f"Mismatch:\n{d_t_repr}\nvs\n{cpu_t_body}")

        for w in self._workers:
            w.clear_recorded()
        d_slice_repr = repr(d_t[::2, ::3])
        s_cmds = [c for w in self._workers for c, _, _ in w.recorded_rpcs]
        self.assertNotIn(RpcCommand.GET, s_cmds)
        self.assertIn(RpcCommand.GET_SLICE, s_cmds)
        cpu_slice_body = repr(cpu_t[::2, ::3])[:-1]
        self.assertTrue(d_slice_repr.startswith(cpu_slice_body), f"Mismatch:\n{d_slice_repr}\nvs\n{cpu_slice_body}")
        self.assertIn("size=(50, 34)", d_slice_repr)

    def test_small_empty_parameter_edgeitems_zero_and_tier1_annotation(self) -> None:
        """Verify small/empty tensors, ``Parameter`` formatting, Tier-1 tags, and ``edgeitems=0``."""
        # Small tensor (<= 1024 elements) renders full elements without _cpu_fallback ops
        small_cpu = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        small_d = small_cpu.to("densor:0")
        with densor.profile(print_summary=False) as prof:
            small_repr = repr(small_d)
        self.assertEqual(prof.fallback_ops, 0)
        self.assertIn("device='densor:0'", small_repr)
        self.assertIn("1.", small_repr)
        self.assertIn("4.", small_repr)

        # Empty tensor makes zero worker RPCs during repr()
        empty_d = torch.empty((0, 4), device="densor:0")
        densor.synchronize()
        for w in self._workers:
            w.clear_recorded()
        empty_repr = repr(empty_d)
        self.assertEqual([w.recorded_rpcs for w in self._workers], [[], [], []])
        self.assertIn("[]", empty_repr)
        self.assertIn("size=(0, 4)", empty_repr)

        # Parameter wrapper + Tier-1 placement annotation + edgeitems=0
        large = torch.zeros((40, 40), device="densor:0")
        densor.synchronize()
        entry = densor.RUNTIME._get_entry(large)
        self._workers[0].tier1_shards.add(entry.shards[0].shard_id)
        param = torch.nn.Parameter(large)
        param_repr = repr(param)
        self.assertTrue(param_repr.startswith("Parameter containing:\ntensor("))
        self.assertIn("@tier1", param_repr)

        try:
            torch.set_printoptions(edgeitems=0)
            for w in self._workers:
                w.clear_recorded()
            zero_edge_repr = repr(large)
            self.assertEqual([w.recorded_rpcs for w in self._workers], [[], [], []])
            self.assertIn("tensor(...", zero_edge_repr)
            self.assertIn("size=(40, 40)", zero_edge_repr)
        finally:
            torch.set_printoptions(profile="default")


class ProfilerTests(_ClusterTestBase):
    """Tests for ``densor.profile`` counters, fallback breakdown, and Tier-1 DMA stats."""

    @classmethod
    def setUpClass(cls) -> None:
        """Start two test workers for profiler tests."""
        cls._setup_workers(["cuda-0", "mps-1"])

    @classmethod
    def tearDownClass(cls) -> None:
        """Tear down profiler test workers."""
        cls._teardown_workers()

    def test_profile_reports_native_vs_fallback_ops_and_network_bytes(self) -> None:
        """Verify ``densor.profile`` records native vs fallback counts, network bytes, and ``to_dict``."""
        x = torch.randn(16, 8, device="densor:0")
        w = torch.randn(8, 6, device="densor:0")

        with densor.profile(print_summary=False) as prof:
            h = torch.relu(x)
            y = h @ w
            _ = y.sum()
            lgamma_vals = torch.lgamma(y.abs() + 1.0)
            cum_vals = torch.cumprod(lgamma_vals, dim=-1)
            _ = cum_vals.relu()

        self.assertGreater(prof.native_ops, 0)
        self.assertGreaterEqual(prof.fallback_ops, 2)
        self.assertGreater(prof.native_op_pct, 0.0)
        self.assertLess(prof.native_op_pct, 100.0)
        self.assertGreater(prof.network_payload_bytes, 0)
        self.assertGreater(prof.rpc_count, 0)
        self.assertGreater(prof.elapsed_ms, 0.0)

        fb_names = [stat.op_name for stat in prof.fallback_breakdown]
        self.assertTrue(any("lgamma" in name for name in fb_names), fb_names)
        self.assertTrue(any("cumprod" in name for name in fb_names), fb_names)
        for stat in prof.fallback_breakdown:
            self.assertGreaterEqual(stat.calls, 1)
            self.assertGreater(stat.total_ms, 0.0)
            self.assertGreater(stat.gather_bytes, 0)

        summary = prof.summary()
        self.assertIn("native GPU", summary)
        self.assertIn("_cpu_fallback", summary)
        self.assertIn("Tier-1 DMA:", summary)
        self.assertIn("Network:", summary)
        self.assertIn("lgamma", summary)

        d = prof.to_dict()
        self.assertEqual(d["native_ops"], prof.native_ops)
        self.assertEqual(d["fallback_ops"], prof.fallback_ops)
        self.assertGreater(len(d["fallback_breakdown"]), 0)

    def test_profile_captures_tier1_dma_spill_volume_and_prints_summary(self) -> None:
        """Verify ``densor.profile`` summarizes Tier-1 DMA byte and eviction deltas."""
        x = torch.ones((8, 8), device="densor:0")
        buf = io.StringIO()

        with densor.profile(print_summary=True, stream=buf) as prof:
            _ = x + 1.0
            with self._workers[0].lock:
                self._workers[0].tier0_to_tier1_bytes += 64 * 1024 * 1024
                self._workers[0].tier1_to_tier0_bytes += 32 * 1024 * 1024
                self._workers[0].evictions += 2
                self._workers[0].promotions += 1

        self.assertEqual(prof.tier0_to_tier1_bytes, 64 * 1024 * 1024)
        self.assertEqual(prof.tier1_to_tier0_bytes, 32 * 1024 * 1024)
        self.assertEqual(prof.tier1_dma_bytes, 96 * 1024 * 1024)
        self.assertEqual(prof.tier1_evictions, 2)
        self.assertEqual(prof.tier1_promotions, 1)

        printed = buf.getvalue()
        self.assertIn("96.0 MiB", printed)
        self.assertIn("T0->T1=64.0 MiB", printed)
        self.assertIn("T1->T0=32.0 MiB", printed)
        self.assertIn("evictions=2", printed)
        self.assertIn("promotions=1", printed)


class DebugTracebackTests(_ClusterTestBase):
    """Tests for ``DENSOR_DEBUG=1`` originating call-site capture across sync/async errors."""

    @classmethod
    def setUpClass(cls) -> None:
        """Start two test workers for error traceback tests."""
        cls._setup_workers(["cuda-0", "mac-mps"])

    @classmethod
    def tearDownClass(cls) -> None:
        """Tear down error traceback test workers."""
        cls._teardown_workers()

    def setUp(self) -> None:
        """Clear fault injection and recorded RPCs before each test."""
        for w in self._workers:
            w.fail_cmd = None
            w.clear_recorded()

    def test_async_worker_error_reports_originating_python_line(self) -> None:
        """Verify async worker errors surface the Python enqueue line at sync barriers."""
        x = torch.randn(4, 4, device="densor:0")
        w = torch.randn(4, 4, device="densor:0")
        densor.synchronize()

        with patch.dict(os.environ, {"DENSOR_ASYNC": "1", "DENSOR_DEBUG": "1"}):
            self._workers[1].fail_cmd = RpcCommand.MM
            self._workers[1].fail_message = "RuntimeError: MPS out of memory"

            frame = inspect.currentframe()
            assert frame is not None
            expected_lineno = frame.f_lineno + 1
            y = x @ w
            # Fire-and-forget dispatch returns without raising until a sync barrier
            unrelated = 1 + 1
            self.assertEqual(unrelated, 2)
            self.assertIsNotNone(y)

            with self.assertRaises(densor.WorkerError) as ctx:
                densor.synchronize()

            msg = str(ctx.exception)
            self.assertIn("WorkerError on mac-mps during aten::mm", msg)
            self.assertIn(f'enqueued at test_dx_features.py:{expected_lineno} -> "y = x @ w"', msg)
            self.assertEqual(ctx.exception.worker_name, "mac-mps")
            self.assertEqual(ctx.exception.op_name, "aten::mm")
            self.assertIsNotNone(ctx.exception.call_site)
            assert ctx.exception.call_site is not None
            self.assertEqual(ctx.exception.call_site.lineno, expected_lineno)
            self.assertEqual(ctx.exception.call_site.line, "y = x @ w")

            # Also verify surfacing at .cpu() sync barrier
            densor.synchronize()
            expected_lineno_2 = frame.f_lineno + 1
            z = x @ w
            with self.assertRaises(densor.WorkerError) as ctx2:
                _ = z.cpu()
            self.assertIn(
                f'enqueued at test_dx_features.py:{expected_lineno_2} -> "z = x @ w"',
                str(ctx2.exception),
            )

    def test_sync_worker_error_reports_caller_frame_and_respects_debug_off(self) -> None:
        """Verify sync errors report caller frames when enabled and suppress them when disabled."""
        x = torch.randn(4, 4, device="densor:0")
        w = torch.randn(4, 4, device="densor:0")
        self._workers[1].fail_cmd = RpcCommand.MM

        with patch.dict(os.environ, {"DENSOR_ASYNC": "0", "DENSOR_DEBUG": "1"}):
            frame = inspect.currentframe()
            assert frame is not None
            expected_lineno = frame.f_lineno + 2
            with self.assertRaises(densor.WorkerError) as ctx:
                _ = x @ w
            self.assertIn("WorkerError on mac-mps during aten::mm", str(ctx.exception))
            self.assertIn(f'enqueued at test_dx_features.py:{expected_lineno} -> "_ = x @ w"', str(ctx.exception))

        with patch.dict(os.environ, {"DENSOR_ASYNC": "0", "DENSOR_DEBUG": "0"}):
            with self.assertRaises(densor.WorkerError) as ctx_off:
                _ = x @ w
            self.assertIsNone(ctx_off.exception.call_site)
            self.assertNotIn("enqueued at", str(ctx_off.exception))
            self.assertIn("WorkerError on mac-mps during aten::mm", str(ctx_off.exception))


if __name__ == "__main__":
    unittest.main()
