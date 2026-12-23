"""Tests for the copy between two workers that does not stop the controller."""

from __future__ import annotations

import socket
import threading
import time
import unittest
from typing import Any
from unittest import mock

import torch

import densor
from densor.client import PendingPayload, WorkerClient, WorkerError
from densor.enums import RpcCommand, WorkerStatus
from densor.judge.cluster import LocalCluster
from densor.worker import DensorWorker


def _pin(t: torch.Tensor, worker: int) -> torch.Tensor:
    """Put a CPU tensor on one worker.

    Args:
        t: CPU tensor.
        worker: Worker index.

    Returns:
        Pinned densor tensor.
    """
    rt = densor.RUNTIME
    shape = tuple(t.shape)
    out = rt._wrap_shards(shape, t.dtype, rt._plan_shards(shape, worker_idx=worker), placement=f"Worker(w{worker})")
    rt._scatter_base_cpu(rt._get_entry(out), t)
    return out


class RelayTests(unittest.TestCase):
    """Relays on a cluster with two workers and no direct link."""

    def setUp(self) -> None:
        """Start two workers without direct links."""
        cluster = LocalCluster(num_workers=2, device="cpu")
        cluster.__enter__()
        self.addCleanup(cluster.__exit__, None, None, None)
        patcher = mock.patch.object(type(densor.RUNTIME), "_p2p_ready", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _slow_reads(self, gate: threading.Event) -> Any:
        """Make each read on a worker wait.

        Args:
            gate: Event that lets the reads continue.

        Returns:
            Started patch.
        """
        original = DensorWorker._handle_command

        def _wait(worker: DensorWorker, req: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
            """Wait for the event before a read."""
            if req.get("cmd") == RpcCommand.GET:
                gate.wait(5)
            return original(worker, req, payload)

        return mock.patch.object(DensorWorker, "_handle_command", _wait)

    def test_python_does_not_wait_for_the_source(self) -> None:
        """The operations behind a relay are queued while the source worker is busy, and the values are right."""
        first, second = torch.randn(1, 64), torch.randn(64, 64)
        a, b = _pin(first, 0), _pin(second, 1)
        gate = threading.Event()
        with self._slow_reads(gate):
            started = time.monotonic()
            out = torch.mm(torch.mm(a * 2, b), b)
            self.assertLess(time.monotonic() - started, 1.0)
            self.assertFalse(gate.is_set())
            gate.set()
            torch.testing.assert_close(out.cpu(), first * 2 @ second @ second, rtol=1e-4, atol=1e-3)
        self.assertEqual(densor.RUNTIME.get_tensor_worker_idx(b), 1)

    def test_views_and_types(self) -> None:
        """Views, empty tensors, and other types have the right values on the target worker."""
        for dtype in (torch.float32, torch.bfloat16, torch.int64):
            data = torch.arange(24).view(4, 6).to(dtype)
            with densor.RUNTIME.whole_tensors(0):
                placed = data.to("densor:0")
            for name, view in {
                "whole": lambda t: t,
                "rows": lambda t: t[1:3],
                "columns": lambda t: t[:, 2:5],
                "transposed": lambda t: t.t(),
                "empty": lambda t: t[:0],
            }.items():
                with self.subTest(dtype=dtype, view=name):
                    copy = densor.RUNTIME._copy_to_worker(view(placed), 1)
                    self.assertEqual({s.worker_idx for s in densor.RUNTIME._get_entry(copy).shards}, {1})
                    self.assertTrue(torch.equal(copy.cpu(), view(data)))

    def test_both_directions_from_two_threads(self) -> None:
        """Relays that cross each other end."""
        errors: list[BaseException] = []

        def _run(source: int) -> None:
            """Copy tensors from one worker to the other one."""
            try:
                for i in range(25):
                    data = torch.full((50, 40), float(i))
                    with densor.RUNTIME.whole_tensors(source):
                        placed = data.to("densor:0")
                    back = densor.RUNTIME._copy_to_worker(densor.RUNTIME._copy_to_worker(placed, 1 - source), source)
                    if i % 5 == 0:
                        self.assertTrue(torch.equal(back.cpu(), data))
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_run, args=(n,), daemon=True) for n in (0, 1)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(20)
        self.assertFalse(any(t.is_alive() for t in threads))
        self.assertEqual(errors, [])

    def test_source_error_reaches_the_caller(self) -> None:
        """A failed read gives an error at the next synchronization, and the next relay works."""
        with densor.RUNTIME.whole_tensors(0):
            placed = torch.ones(3, 4).to("densor:0")
        shard = densor.RUNTIME._get_entry(placed).shards[0]
        densor.synchronize()
        with mock.patch.object(shard, "shard_id", 999_999):
            copy = densor.RUNTIME._copy_to_worker(placed, 1)
        with self.assertRaisesRegex(WorkerError, "999999"):
            densor.synchronize()
        with self.assertRaises(WorkerError):
            copy.cpu()
        self.assertTrue(torch.equal(densor.RUNTIME._copy_to_worker(placed, 1).cpu(), torch.ones(3, 4)))

    def test_error_is_raised_once(self) -> None:
        """The caller gets the error of a failed read once, also from an operation on the target worker only."""
        a, b = _pin(torch.randn(4, 8), 0), _pin(torch.randn(8, 8), 1)
        densor.synchronize()
        with mock.patch.object(densor.RUNTIME._get_entry(a).shards[0], "shard_id", 999_999), self.assertRaises(WorkerError):
            torch.mm(a, b)
            b.max()
        for _ in range(2):
            b.max()
            b.cpu()
        densor.synchronize()

    def test_lost_idle_connections(self) -> None:
        """A relay connects again if the network dropped the connection to the source or to the target."""
        placed = _pin(torch.ones(3, 4), 0)
        source, target = densor.RUNTIME._get_cluster().workers
        densor.synchronize()
        assert source._sock is not None
        source._sock.shutdown(socket.SHUT_RDWR)
        self.assertTrue(torch.equal(densor.RUNTIME._copy_to_worker(placed, 1).cpu(), torch.ones(3, 4)))
        gate = threading.Event()
        with self._slow_reads(gate):
            copy = densor.RUNTIME._copy_to_worker(placed, 1)
            deadline = time.monotonic() + 5
            while target._send_queue and time.monotonic() < deadline:
                time.sleep(0.005)
            target._close_current_sock()
            gate.set()
            self.assertTrue(torch.equal(copy.cpu(), torch.ones(3, 4)))
        self.assertEqual([w.status for w in (source, target)], [WorkerStatus.ONLINE] * 2)

    def test_lost_source_does_not_degrade_the_target(self) -> None:
        """Only the worker that is gone is shown as degraded."""
        placed, other = _pin(torch.ones(3, 4), 0), _pin(torch.ones(2, 2), 1)
        source, target = densor.RUNTIME._get_cluster().workers
        densor.synchronize()
        connect = WorkerClient._connect

        def _refuse(client: WorkerClient, timeout_override: float | None = None) -> socket.socket:
            """Refuse new connections to the source worker."""
            if client is source:
                raise ConnectionRefusedError("gone")
            return connect(client, timeout_override)

        with mock.patch.object(WorkerClient, "_connect", _refuse):
            source._close_current_sock()
            densor.RUNTIME._copy_to_worker(placed, 1)
            densor.RUNTIME._get_cluster().info(timeout=0.5)
            self.assertEqual([w.status for w in (source, target)], [WorkerStatus.DEGRADED, WorkerStatus.ONLINE])
            with self.assertRaisesRegex(ConnectionError, "gone"):
                other.cpu()
            self.assertTrue(torch.equal(other.cpu(), torch.ones(2, 2)))

    def test_flush_waits_for_commands_before_a_failed_relay(self) -> None:
        """An error of a relay does not end a flush while the target still works on earlier commands."""
        placed, other = _pin(torch.ones(3, 4), 0), _pin(torch.ones(2, 2), 1)
        target = densor.RUNTIME._get_cluster().workers[1]
        densor.synchronize()
        original = DensorWorker._handle_command

        def _slow(worker: DensorWorker, req: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
            """Make unary operations slow."""
            if req.get("cmd") == RpcCommand.UNARY:
                time.sleep(0.4)
            return original(worker, req, payload)

        with mock.patch.object(DensorWorker, "_handle_command", _slow):
            result = torch.relu(other)
            target.request_flush()
            with mock.patch.object(densor.RUNTIME._get_entry(placed).shards[0], "shard_id", 999_999):
                densor.RUNTIME._copy_to_worker(placed, 1)
            with self.assertRaises(WorkerError):
                densor.synchronize()
            self.assertEqual(len(target._inflight), 0)
        self.assertTrue(torch.equal(result.cpu(), torch.ones(2, 2)))

    def test_step_that_handles_its_relay_error(self) -> None:
        """``StepReplay`` returns the result of a step that handled the error, and does not replay it."""
        placed = _pin(torch.ones(3, 4), 0)
        shard = densor.RUNTIME._get_entry(placed).shards[0]

        def _step() -> torch.Tensor:
            """Handle a failed relay."""
            with mock.patch.object(shard, "shard_id", 999_999):
                densor.RUNTIME._copy_to_worker(placed, 1)
            with self.assertRaises(WorkerError):
                densor.synchronize()
            return placed.cpu()

        with densor.StepReplay(_step) as step:
            for _ in range(5):
                self.assertTrue(torch.equal(step(), torch.ones(3, 4)))
            self.assertFalse(step.replaying)

    def test_port_forward_is_not_the_same_machine(self) -> None:
        """A worker behind a local port is on another machine if its peer address says so."""
        worker = densor.RUNTIME._get_cluster().workers[0]
        for host, port, same in ((None, None, True), ("127.0.0.1", worker.port, True), (None, 9, False), ("192.0.2.1", None, False)):
            with self.subTest(host=host, port=port):
                client = WorkerClient(worker.host, worker.port, p2p_host=host, p2p_port=port)
                client._connect().close()
                self.assertEqual(client.same_machine, same)

    def test_relay_or_direct_link(self) -> None:
        """A direct link is used only if the controller is on another machine than both workers."""
        with densor.RUNTIME.whole_tensors(0):
            placed = torch.ones(3, 4).to("densor:0")
        cluster = densor.RUNTIME._get_cluster()
        self.assertEqual([w.same_machine for w in cluster.workers], [True, True])
        for link, near, relays in ((None, False, 1), (object(), True, 1), (object(), False, 0)):
            with (
                self.subTest(link=link is not None, near=near),
                mock.patch.object(type(densor.RUNTIME), "_p2p_ready", return_value=link),
                mock.patch.object(type(densor.RUNTIME), "_p2p_reshard_copy", return_value=False),
                mock.patch.object(cluster, "relay", wraps=cluster.relay) as relay,
            ):
                for worker in cluster.workers:
                    worker.same_machine = near
                copy = densor.RUNTIME._copy_to_worker(placed, 1)
                self.assertEqual(relay.call_count, relays)
                self.assertTrue(torch.equal(copy.cpu(), torch.ones(3, 4)))

    def test_close_does_not_wait_for_a_lost_payload(self) -> None:
        """The writer thread stops when the client closes."""
        client = densor.RUNTIME._get_cluster().workers[1]
        client.enqueue({"cmd": RpcCommand.PUT, "shard_id": 1, "shape": [1], "dtype": "float32"}, PendingPayload(4))
        with mock.patch.object(client, "flush"):
            started = time.monotonic()
            client.close()
        self.assertLess(time.monotonic() - started, 1.0)
        writer = client._writer_thread
        self.assertFalse(writer is not None and writer.is_alive())

    def test_payload_of_another_size_is_an_error(self) -> None:
        """A response with the wrong size does not reach a tensor."""
        payload = PendingPayload(8)
        self.assertEqual(len(payload), 8)
        self.assertFalse(payload.wait(0))
        payload.set_result(b"1234")
        with self.assertRaisesRegex(ValueError, "8 bytes"):
            payload.result()

    def test_replay_of_a_step_with_relays(self) -> None:
        """A recorded step that relays tensors in both directions replays with the right values."""
        w0, w1 = torch.randn(8, 8) / 4, torch.randn(8, 8) / 4
        a, b = _pin(w0, 0), _pin(w1, 1)
        state = {"x": _pin(torch.ones(1, 8), 0)}

        def _step() -> torch.Tensor:
            """Run a matrix product on each worker."""
            state["x"] = torch.mm(torch.mm(state["x"], a), b) + 1
            return state["x"].cpu()

        expected = torch.ones(1, 8)
        with densor.StepReplay(_step) as step:
            for _ in range(9):
                found = step()
                expected = expected @ w0 @ w1 + 1
                torch.testing.assert_close(found, expected, rtol=1e-4, atol=1e-4)
            self.assertTrue(step.replaying, step.reason)


if __name__ == "__main__":
    unittest.main()
