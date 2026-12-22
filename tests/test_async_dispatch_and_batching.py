"""Tests for async fire-and-forget pipelining, TCP BATCH coalescing, and sync barriers."""

from __future__ import annotations

import gc
import inspect
import os
import socket
import threading
import time
import unittest
import weakref
from typing import Any
from unittest.mock import patch

import torch

import densor
from densor.client import ClusterClient
from densor.enums import (
    CONTROL_NO_DELAY_COMMANDS,
    Backend,
    InplaceInitOp,
    RpcCommand,
    UnaryOp,
)
from densor.sync_barriers import (
    check_shaperules_static_shape,
    is_data_dependent_op,
    is_sync_barrier_op,
    shaperules_is_available,
)
from densor.worker import DensorWorker, _serve_client


class _InstrumentedWorker(DensorWorker):
    """Test worker supporting per-frame RTT simulation, fault injection, and command hooks."""

    def __init__(
        self,
        name: str,
        device: torch.device,
        *,
        vram_budget: int | None = None,
        frame_delay_s: float = 0.0,
    ) -> None:
        """Initialize an instrumented CPU worker for async and batching tests.

        Args:
            name: Human-readable worker name.
            device: Target execution device.
            vram_budget: Optional Tier-0 VRAM cap in bytes.
            frame_delay_s: Optional simulated network/dispatch delay per top-level frame.
        """
        super().__init__(name=name, device=device, vram_budget=vram_budget)
        self.frame_delay_s: float = frame_delay_s
        self.fail_cmd: RpcCommand | None = None
        self.fail_on_call_num: int | None = None
        self.fail_message: str = "injected async failure"
        self.reject_batch: bool = False
        self.top_level_cmds: list[RpcCommand] = []
        self.executed_cmds: list[RpcCommand] = []
        self._cmd_counts: dict[RpcCommand, int] = {}
        self._inside_batch: bool = False

    def reset_stats(self) -> None:
        """Clear recorded command logs and fault injection flags."""
        self.fail_cmd = None
        self.fail_on_call_num = None
        self.reject_batch = False
        self.top_level_cmds.clear()
        self.executed_cmds.clear()
        self._cmd_counts.clear()

    def handle(self, req: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
        """Handle an RPC frame while recording command history and simulating faults.

        Args:
            req: Decoded RPC request header dictionary.
            payload: Optional binary tensor payload bytes.

        Returns:
            Tuple of ``(response_header_dict, response_payload_bytes)``.

        Raises:
            ValueError: When ``reject_batch`` is active and a ``BATCH`` arrives.
            RuntimeError: When fault injection triggers for ``req["cmd"]``.
        """
        cmd = RpcCommand(req["cmd"])
        is_top_level = not self._inside_batch
        if is_top_level:
            self.top_level_cmds.append(cmd)
            if self.frame_delay_s > 0.0 and cmd not in CONTROL_NO_DELAY_COMMANDS:
                time.sleep(self.frame_delay_s)

        if cmd == RpcCommand.BATCH and self.reject_batch:
            raise ValueError("Unknown RPC command: BATCH")

        if cmd == RpcCommand.BATCH:
            self._inside_batch = True
            try:
                return super().handle(req, payload)
            finally:
                self._inside_batch = False

        self.executed_cmds.append(cmd)
        count = self._cmd_counts.get(cmd, 0) + 1
        self._cmd_counts[cmd] = count
        if self.fail_cmd == cmd and (self.fail_on_call_num is None or count == self.fail_on_call_num):
            raise RuntimeError(self.fail_message)

        return super().handle(req, payload)


def _start_worker(
    name: str,
    *,
    vram_budget: int | None = None,
    frame_delay_s: float = 0.0,
) -> tuple[_InstrumentedWorker, socket.socket, int, threading.Thread, threading.Event]:
    """Start an in-process instrumented CPU worker on an ephemeral loopback port.

    Args:
        name: Worker display name.
        vram_budget: Optional Tier-0 VRAM cap in bytes.
        frame_delay_s: Optional per-frame simulated RTT delay in seconds.

    Returns:
        Tuple of ``(worker, server_sock, port, accept_thread, stop_event)``.
    """
    worker = _InstrumentedWorker(name=name, device=torch.device(Backend.CPU), vram_budget=vram_budget, frame_delay_s=frame_delay_s)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = int(srv.getsockname()[1])
    srv.listen(32)
    stop_evt = threading.Event()

    def _accept() -> None:
        srv.settimeout(0.1)
        while not stop_evt.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=_serve_client, args=(conn, worker), daemon=True).start()

    thread = threading.Thread(target=_accept, daemon=True)
    thread.start()
    return worker, srv, port, thread, stop_evt


def _stop_worker(
    worker: _InstrumentedWorker,
    srv: socket.socket,
    thread: threading.Thread,
    stop_evt: threading.Event,
) -> None:
    """Stop an in-process worker server and its accept thread.

    Args:
        worker: Target worker instance.
        srv: Listening server socket.
        thread: Accept-loop thread.
        stop_evt: Event signaling accept loop termination.
    """
    stop_evt.set()
    worker.close()
    try:
        srv.close()
    except OSError:
        pass
    thread.join(timeout=1.0)


def _reset_runtime() -> None:
    """Reset the global ``densor.RUNTIME`` cluster and local storage registry."""
    gc.collect()
    densor.RUNTIME.sweep_freed()
    if densor.RUNTIME._cluster is not None:
        try:
            densor.RUNTIME._cluster.unregister_session()
        except Exception:
            pass
        densor.RUNTIME._cluster.close()
        densor.RUNTIME._cluster = None
    densor.RUNTIME._storages.clear()
    densor.RUNTIME._endpoints = None


class AsyncDispatchAndBatchingTests(unittest.TestCase):
    """Tests covering async pipelining, micro-batching, error attribution, and sync barriers."""

    def tearDown(self) -> None:
        """Reset runtime cluster state after each test."""
        _reset_runtime()

    def test_500_op_chain_dispatch_latency_speedup_and_numerical_parity(self) -> None:
        """Verify 500 eager ops achieve >=10x lower dispatch latency and exact parity."""
        w0, srv0, p0, thr0, stop0 = _start_worker("lat-0", frame_delay_s=0.002)
        ep = [{"name": "lat-0", "host": "127.0.0.1", "port": p0}]
        try:
            torch.manual_seed(123)
            x_cpu = torch.randn(4, 4, dtype=torch.float32) * 0.25
            w_cpu = torch.eye(4, dtype=torch.float32) * 0.99

            def _run_500_ops(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                cur = x.clone()
                for i in range(125):
                    cur.relu_()
                    cur.add_(0.01)
                    cur.mul_(0.99)
                    if i % 10 == 0:
                        cur = cur @ w
                    else:
                        cur.sub_(0.005)
                return cur

            ref = _run_500_ops(x_cpu, w_cpu)

            # 1. Synchronous baseline (DENSOR_ASYNC=0)
            with patch.dict(os.environ, {"DENSOR_ASYNC": "0"}):
                densor.connect(ep)
                x_sync = x_cpu.to("densor:0")
                w_sync = w_cpu.to("densor:0")
                densor.synchronize()
                sync_client = densor.RUNTIME._get_cluster().workers[0]
                rpc_before_sync = sync_client.rpc_count

                t0 = time.perf_counter()
                out_sync = _run_500_ops(x_sync, w_sync)
                sync_dispatch_s = time.perf_counter() - t0
                sync_rpcs = sync_client.rpc_count - rpc_before_sync
                torch.testing.assert_close(out_sync.cpu(), ref, atol=1e-4, rtol=1e-4)
                del x_sync, w_sync, out_sync
                _reset_runtime()

            w0.reset_stats()

            # 2. Async fire-and-forget + TCP BATCH coalescing (default enabled)
            with patch.dict(os.environ, {"DENSOR_ASYNC": "1", "DENSOR_BATCH_MAX_SIZE": "64", "DENSOR_BATCH_LINGER_US": "2000"}):
                densor.connect(ep)
                x_async = x_cpu.to("densor:0")
                w_async = w_cpu.to("densor:0")
                densor.synchronize()
                async_client = densor.RUNTIME._get_cluster().workers[0]
                rpc_before_async = async_client.rpc_count
                batches_before = async_client.batches_sent

                t1 = time.perf_counter()
                out_async = _run_500_ops(x_async, w_async)
                async_dispatch_s = time.perf_counter() - t1

                densor.synchronize()
                async_total_s = time.perf_counter() - t1
                async_rpcs = async_client.rpc_count - rpc_before_async
                async_batches = async_client.batches_sent - batches_before

                torch.testing.assert_close(out_async.cpu(), ref, atol=1e-4, rtol=1e-4)
                del x_async, w_async, out_async
                _reset_runtime()

            dispatch_speedup = sync_dispatch_s / max(async_dispatch_s, 1e-6)
            total_speedup = sync_dispatch_s / max(async_total_s, 1e-6)
            self.assertGreaterEqual(dispatch_speedup, 10.0, f"dispatch_speedup={dispatch_speedup:.2f}x")
            self.assertGreaterEqual(total_speedup, 5.0, f"total_speedup={total_speedup:.2f}x")
            self.assertGreaterEqual(async_batches, 1)
            self.assertGreaterEqual(sync_rpcs / max(async_rpcs, 1), 10.0)
        finally:
            _reset_runtime()
            _stop_worker(w0, srv0, thr0, stop0)

    def test_batch_coalescing_and_mixed_payload_ordering(self) -> None:
        """Verify mixed non-payload and payload ops across 2 workers batch cleanly with zero leaks."""
        w0, srv0, p0, thr0, stop0 = _start_worker("mix-0")
        w1, srv1, p1, thr1, stop1 = _start_worker("mix-1")
        eps = [
            {"name": "mix-0", "host": "127.0.0.1", "port": p0},
            {"name": "mix-1", "host": "127.0.0.1", "port": p1},
        ]
        try:
            with patch.dict(os.environ, {"DENSOR_BATCH_MAX_SIZE": "32", "DENSOR_BATCH_LINGER_US": "500"}):
                densor.connect(eps)
                torch.manual_seed(7)
                a_cpu = torch.randn(12, 8)
                b_cpu = torch.randn(12, 8)
                w_cpu = torch.randn(8, 6)

                # Mix PUT (payload), ALLOC_EMPTY + INPLACE_INIT + UNARY + BINARY + COPY_SHARD + MM
                a_d = a_cpu.to("densor:0")
                b_d = b_cpu.to("densor:0")
                w_d = w_cpu.to("densor:0")
                tmp_d = torch.empty((12, 8), device="densor:0")
                tmp_d.fill_(0.5)
                h_d = (a_d.relu() + b_d) * tmp_d
                dup_d = torch.empty_like(h_d)
                dup_d.copy_(h_d)
                out_d = dup_d @ w_d
                densor.synchronize()

                expected = ((a_cpu.relu() + b_cpu) * 0.5) @ w_cpu
                torch.testing.assert_close(out_d.cpu(), expected, atol=1e-5, rtol=1e-4)

                stats = densor.RUNTIME._get_cluster().workers
                self.assertGreater(sum(w.commands_sent for w in stats), sum(w.rpc_count for w in stats))
                self.assertGreater(sum(w.batches_sent for w in stats), 0)

                del a_d, b_d, w_d, tmp_d, h_d, dup_d, out_d
                gc.collect()
                densor.synchronize()
                self.assertEqual(w0.shards, {})
                self.assertEqual(w1.shards, {})
        finally:
            _reset_runtime()
            _stop_worker(w0, srv0, thr0, stop0)
            _stop_worker(w1, srv1, thr1, stop1)

    def test_async_error_propagation_on_all_sync_barriers(self) -> None:
        """Verify mid-batch worker errors propagate with exact call-site on every sync barrier."""
        w0, srv0, p0, thr0, stop0 = _start_worker("err-0")
        w1, srv1, p1, thr1, stop1 = _start_worker("err-1")
        eps = [
            {"name": "err-0", "host": "127.0.0.1", "port": p0},
            {"name": "err-1", "host": "127.0.0.1", "port": p1},
        ]
        try:
            with patch.dict(os.environ, {"DENSOR_DEBUG": "1", "DENSOR_BATCH_MAX_SIZE": "32"}):
                densor.connect(eps)
                x = torch.randn(8, 4, device="densor:0")
                # 0-D scalar lives on worker 0 while failing UNARY runs on worker 1
                scalar_w0 = torch.tensor(3.0, device="densor:0")
                eq_a = torch.ones((4, 4), device="densor:0")
                eq_b = torch.ones((4, 4), device="densor:0")
                nz_src = torch.tensor([1, 0, 2], device="densor:0")
                densor.synchronize()

                barriers = [
                    ("synchronize", lambda: densor.synchronize()),
                    ("cpu", lambda: x.cpu()),
                    ("item_on_worker0", lambda: scalar_w0.item()),
                    ("equal", lambda: torch.equal(eq_a, eq_b)),
                    ("cluster_info", lambda: densor.cluster_info()),
                    ("nonzero", lambda: torch.nonzero(nz_src)),
                ]

                for label, trigger in barriers:
                    with self.subTest(barrier=label):
                        w1.reset_stats()
                        w1.fail_cmd = RpcCommand.UNARY
                        w1.fail_on_call_num = 2  # Fail at non-zero failed_index inside BATCH
                        w1.fail_message = f"boom-{label}"

                        y1 = torch.relu(x)
                        frame = inspect.currentframe()
                        assert frame is not None
                        fail_line = frame.f_lineno + 1
                        y2 = torch.neg(y1)
                        # Enqueue returns without raising immediately
                        self.assertIsNotNone(y2)

                        with self.assertRaises(densor.WorkerError) as ctx:
                            trigger()

                        msg = str(ctx.exception)
                        self.assertIn("WorkerError on err-1 during aten::neg", msg)
                        self.assertIn(f":{fail_line} -> \"y2 = torch.neg(y1)\"", msg)
                        self.assertIn(f"boom-{label}", msg)

                        # Clear injected failure and verify session recovers cleanly
                        w1.fail_cmd = None
                        w1.fail_on_call_num = None
                        densor.synchronize()
                        del y1, y2
                        torch.testing.assert_close(torch.relu(x).cpu(), torch.relu(x.cpu()))
        finally:
            _reset_runtime()
            _stop_worker(w0, srv0, thr0, stop0)
            _stop_worker(w1, srv1, thr1, stop1)

    def test_client_threads_do_not_keep_a_failed_command(self) -> None:
        """The tensors in the traceback of an error are free when the caller drops the error."""
        w0, srv0, p0, thr0, stop0 = _start_worker("drop-0")
        try:
            densor.connect([{"name": "drop-0", "host": "127.0.0.1", "port": p0}])
            x = torch.ones(4, device="densor:0")
            for command, sync in ((RpcCommand.UNARY, False), (RpcCommand.GET, True)):
                refs: list[weakref.ref[Any]] = []

                def _fail(sync: bool = sync, refs: list[weakref.ref[Any]] = refs) -> None:
                    """Raise the error of a worker from a frame with a tensor.

                    Args:
                        sync: Whether the failed command is the one that waits.
                        refs: List that gets a weak reference to the tensor.
                    """
                    held = x + 1
                    refs.append(weakref.ref(held))
                    if sync:
                        held.cpu()
                    else:
                        torch.relu(held)
                        densor.synchronize()

                with self.subTest(command=command):
                    densor.synchronize()
                    w0.reset_stats()
                    w0.fail_cmd, w0.fail_on_call_num = command, 1
                    failed = False
                    try:
                        # assertRaises would clear the frames of the traceback.
                        _fail()
                    except densor.WorkerError:
                        failed = True
                    self.assertTrue(failed)
                    w0.fail_cmd = w0.fail_on_call_num = None
                    gc.collect()
                    self.assertIsNone(refs[0]())
        finally:
            _reset_runtime()
            _stop_worker(w0, srv0, thr0, stop0)

    def test_shaperules_data_dependent_sync_barrier_classification(self) -> None:
        """Verify ``shaperules.library('torch')`` flags data-dependent ops and syncs e2e."""
        self.assertTrue(shaperules_is_available())

        x_cpu = torch.tensor([[1.0, 0.0, -2.0], [0.0, 3.0, 4.0]])
        mask_cpu = x_cpu > 0
        idx_int = torch.tensor([0, 1])

        self.assertIs(check_shaperules_static_shape("aten::nonzero", (x_cpu,)), False)
        self.assertIs(check_shaperules_static_shape("aten::argwhere", (x_cpu,)), False)
        self.assertIs(check_shaperules_static_shape("aten::masked_select", (x_cpu, mask_cpu)), False)
        self.assertIs(check_shaperules_static_shape("aten::index", (x_cpu, (mask_cpu,))), False)
        self.assertIs(check_shaperules_static_shape("aten::index", (x_cpu, (idx_int,))), True)
        self.assertIs(check_shaperules_static_shape("aten::mm", (x_cpu, x_cpu.t())), True)
        self.assertIs(check_shaperules_static_shape("aten::add", (x_cpu, x_cpu)), True)

        self.assertTrue(is_data_dependent_op("aten::nonzero", "default", (x_cpu,)))
        self.assertTrue(is_data_dependent_op("aten::masked_select", "default", (x_cpu, mask_cpu)))
        self.assertTrue(is_data_dependent_op("aten::_unique2", "default", (x_cpu,)))
        self.assertTrue(is_data_dependent_op("aten::bincount", "default", (idx_int,)))
        self.assertTrue(is_data_dependent_op("aten::index", "Tensor", (x_cpu, [mask_cpu])))
        self.assertFalse(is_data_dependent_op("aten::index", "Tensor", (x_cpu, [idx_int])))
        self.assertFalse(is_data_dependent_op("aten::relu", "default", (x_cpu,)))
        self.assertFalse(is_data_dependent_op("aten::mm", "default", (x_cpu, x_cpu.t())))

        self.assertTrue(is_sync_barrier_op("aten::_local_scalar_dense", "default", (x_cpu,)))
        self.assertTrue(is_sync_barrier_op("aten::equal", "default", (x_cpu, x_cpu)))
        self.assertTrue(is_sync_barrier_op("aten::nonzero", "default", (x_cpu,)))

        w0, srv0, p0, thr0, stop0 = _start_worker("sr-0")
        try:
            densor.connect([{"name": "sr-0", "host": "127.0.0.1", "port": p0}])
            x_d = x_cpu.to("densor:0")
            x_d_pos = torch.relu(x_d)
            x_c_pos = torch.relu(x_cpu)

            torch.testing.assert_close(torch.nonzero(x_d_pos).cpu(), torch.nonzero(x_c_pos))
            torch.testing.assert_close(torch.unique(x_d_pos).cpu(), torch.unique(x_c_pos))
            torch.testing.assert_close(
                torch.masked_select(x_d_pos, x_d_pos > 0).cpu(),
                torch.masked_select(x_c_pos, x_c_pos > 0),
            )
            torch.testing.assert_close(x_d_pos[x_d_pos > 0].cpu(), x_c_pos[x_c_pos > 0])
        finally:
            _reset_runtime()
            _stop_worker(w0, srv0, thr0, stop0)

    def test_legacy_worker_without_batch_falls_back_gracefully(self) -> None:
        """Verify client falls back seamlessly when a worker lacks the ``BATCH`` command."""
        w0, srv0, p0, thr0, stop0 = _start_worker("legacy-0")
        w0.reject_batch = True
        try:
            densor.connect([{"name": "legacy-0", "host": "127.0.0.1", "port": p0}])
            x_cpu = torch.randn(6, 4)
            x_d = x_cpu.to("densor:0")
            y_d = (torch.relu(x_d) + 2.0) * 0.5
            densor.synchronize()

            client = densor.RUNTIME._get_cluster().workers[0]
            self.assertFalse(client._batch_supported)
            torch.testing.assert_close(y_d.cpu(), (torch.relu(x_cpu) + 2.0) * 0.5)
        finally:
            _reset_runtime()
            _stop_worker(w0, srv0, thr0, stop0)

    def test_heartbeat_interleaved_with_active_async_pipeline(self) -> None:
        """Verify out-of-band heartbeats safely interleave with pipelined async ops and errors."""
        w0, srv0, p0, thr0, stop0 = _start_worker("hb-0", frame_delay_s=0.0002)
        ep = {"name": "hb-0", "host": "127.0.0.1", "port": p0}
        try:
            cc = ClusterClient([ep], session_id="hb-sess", lease_ttl_s=10.0)
            try:
                for i in range(40):
                    cc.workers[0].enqueue({"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": 5000 + i, "shape": [4, 4], "dtype": "float32"})
                    if i % 10 == 0:
                        self.assertEqual(cc.heartbeat(), 1)
                cc.synchronize()

                # Heartbeat must not consume or clear a pending async error
                w0.fail_cmd = RpcCommand.UNARY
                cc.workers[0].enqueue(
                    {"cmd": RpcCommand.UNARY, "in_id": 5000, "out_id": 6000, "op": UnaryOp.RELU, "inplace": False},
                    op_name="aten::relu",
                )
                time.sleep(0.02)
                self.assertEqual(cc.heartbeat(), 1)
                with self.assertRaises(densor.WorkerError):
                    cc.synchronize()
            finally:
                cc.close()
        finally:
            _stop_worker(w0, srv0, thr0, stop0)

    def test_worker_batch_stop_on_error_and_eviction_aggregation(self) -> None:
        """Verify ``DensorWorker`` ``BATCH`` stop-on-error semantics and eviction count summation."""
        w = DensorWorker(name="unit-batch", device=torch.device(Backend.CPU), vram_budget=1024)
        try:
            # 1. Eviction aggregation across sub-commands (each [16, 16] float32 = 1024 B)
            resp, _ = w.handle(
                {
                    "cmd": RpcCommand.BATCH,
                    "commands": [
                        {"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": 1, "shape": [16, 16], "dtype": "float32"},
                        {"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": 2, "shape": [16, 16], "dtype": "float32"},
                        {"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": 3, "shape": [16, 16], "dtype": "float32"},
                    ],
                },
                b"",
            )
            self.assertTrue(resp["ok"])
            self.assertEqual(resp["count"], 3)
            self.assertGreaterEqual(resp.get("evicted", 0), 2)

            # 2. Stop-on-error halts before executing trailing commands, except FREE
            err_resp, _ = w.handle(
                {
                    "cmd": RpcCommand.BATCH,
                    "commands": [
                        {"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": 10, "shape": [4, 4], "dtype": "float32"},
                        {"cmd": RpcCommand.INPLACE_INIT, "shard_id": 99999, "op": InplaceInitOp.ZERO},
                        {"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": 11, "shape": [4, 4], "dtype": "float32"},
                        {"cmd": RpcCommand.FREE, "shard_ids": [3]},
                    ],
                },
                b"",
            )
            self.assertFalse(err_resp["ok"])
            self.assertTrue(err_resp["batch_error"])
            self.assertEqual(err_resp["failed_index"], 1)
            self.assertEqual(err_resp["completed"], 1)
            self.assertIn(10, w.shards)
            self.assertNotIn(11, w.shards)
            # The controller sends a FREE one time, so it also runs behind a failed command.
            self.assertNotIn(3, w.shards)
        finally:
            w.close()


if __name__ == "__main__":
    unittest.main()
