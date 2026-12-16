"""Tests for direct worker-to-worker mesh, collectives, and resharding (#10)."""

from __future__ import annotations

import gc
import os
import socket
import tempfile
import threading
import unittest
from typing import Any
from unittest.mock import patch

import torch

import densor
import densor.collectives as collectives
from densor import transport
from densor.client import ClusterClient
from densor.enums import MemoryTier, PeerFrameKind, RpcCommand
from densor.p2p import ControllerP2P
from densor.protocol import unpack_tensor
from densor.worker import DensorWorker, _serve_client


def _start_worker(
    name: str,
    *,
    vram_budget: int | None = None,
    ram_budget: int | None = None,
    nvme_cache_dir: str | None = None,
    nvme_budget: int | None = None,
    p2p_chunk_bytes: int | None = None,
    p2p_timeout_s: float = 5.0,
    staging_pool_bytes: int | None = None,
) -> tuple[DensorWorker, socket.socket, int, threading.Thread, threading.Event]:
    """Start an in-process CPU worker TCP server on an ephemeral loopback port.

    Args:
        name: Worker name.
        vram_budget: Optional Tier-0 byte cap.
        ram_budget: Optional Tier-1 byte cap.
        nvme_cache_dir: Optional Tier-2 cache directory.
        nvme_budget: Optional Tier-2 byte cap.
        p2p_chunk_bytes: Optional P2P streaming chunk size.
        p2p_timeout_s: Per-chunk P2P timeout in seconds.
        staging_pool_bytes: Optional staging pool byte budget.

    Returns:
        Tuple of ``(worker, listening_socket, port, accept_thread, stop_event)``.
    """
    worker = DensorWorker(
        name=name,
        device=torch.device("cpu"),
        vram_budget=vram_budget,
        ram_budget=ram_budget,
        nvme_cache_dir=nvme_cache_dir,
        nvme_budget=nvme_budget,
        p2p_chunk_bytes=p2p_chunk_bytes,
        p2p_timeout_s=p2p_timeout_s,
        staging_pool_bytes=staging_pool_bytes,
    )
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(32)
    port = int(srv.getsockname()[1])
    stop = threading.Event()

    def _accept_loop() -> None:
        """Accept and serve connections until the server socket is closed."""
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            threading.Thread(target=_serve_client, args=(conn, worker), daemon=True).start()

    thread = threading.Thread(target=_accept_loop, daemon=True)
    thread.start()
    return worker, srv, port, thread, stop


def _stop_worker(
    worker: DensorWorker,
    srv: socket.socket,
    port: int,
    thread: threading.Thread,
    stop: threading.Event,
) -> None:
    """Stop a test worker server and release resources.

    Args:
        worker: Worker instance.
        srv: Listening socket.
        port: Bound port.
        thread: Accept thread.
        stop: Stop event.
    """
    _ = port
    stop.set()
    try:
        srv.close()
    except OSError:
        pass
    try:
        worker.close()
    except Exception:
        pass
    thread.join(timeout=1.0)


def _put_shard(worker: DensorWorker, shard_id: int, tensor: torch.Tensor) -> None:
    """Allocate and populate a shard directly on a worker for test setup.

    Args:
        worker: Target worker.
        shard_id: Shard identifier.
        tensor: CPU tensor contents.
    """
    worker.handle(
        {
            "cmd": RpcCommand.ALLOC_EMPTY,
            "shard_id": shard_id,
            "shape": list(tensor.shape),
            "dtype": "float32",
        },
        b"",
    )
    raw = tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()
    worker.handle(
        {
            "cmd": RpcCommand.PUT,
            "shard_id": shard_id,
            "shape": list(tensor.shape),
            "dtype": "float32",
        },
        raw,
    )


def _get_shard(worker: DensorWorker, shard_id: int) -> torch.Tensor:
    """Fetch a shard directly from a worker as a CPU tensor.

    Args:
        worker: Target worker.
        shard_id: Shard identifier.

    Returns:
        CPU tensor contents.
    """
    resp, raw = worker.handle({"cmd": RpcCommand.GET, "shard_id": shard_id}, b"")
    return unpack_tensor(raw, resp["shape"], resp["dtype"])


class P2PCollectiveTests(unittest.TestCase):
    """End-to-end P2P mesh, collective, resharding, and streaming tests."""

    def _make_cluster(
        self,
        n: int = 2,
        **worker_kwargs: Any,
    ) -> tuple[list[DensorWorker], list[tuple[socket.socket, int, threading.Thread, threading.Event]], ClusterClient, ControllerP2P]:
        """Start ``n`` workers and configure a P2P controller.

        Args:
            n: Number of workers.
            **worker_kwargs: Forwarded to :func:`_start_worker`.

        Returns:
            Tuple of workers, server cleanup tuples, cluster client, and controller.
        """
        workers: list[DensorWorker] = []
        servers: list[tuple[socket.socket, int, threading.Thread, threading.Event]] = []
        for idx in range(n):
            w, srv, port, thr, stop = _start_worker(f"p2p-{idx}", **worker_kwargs)
            workers.append(w)
            servers.append((srv, port, thr, stop))
        endpoints = [
            {"name": f"p2p-{idx}", "host": "127.0.0.1", "port": servers[idx][1]}
            for idx in range(n)
        ]
        cluster = ClusterClient(endpoints)
        controller = ControllerP2P(cluster)
        controller.configure()
        return workers, servers, cluster, controller

    def _cleanup_cluster(
        self,
        workers: list[DensorWorker],
        servers: list[tuple[socket.socket, int, threading.Thread, threading.Event]],
        cluster: ClusterClient,
    ) -> None:
        """Close workers, servers, and cluster clients.

        Args:
            workers: Worker instances.
            servers: Cleanup tuples from :func:`_start_worker`.
            cluster: Cluster client.
        """
        try:
            cluster.close()
        except Exception:
            pass
        for worker, (srv, port, thr, stop) in zip(workers, servers, strict=True):
            _stop_worker(worker, srv, port, thr, stop)

    def test_peer_handshake_auth_rejects_bad_token_and_accepts_topology(self) -> None:
        """Peer topology links authenticate with the distributed token and reject impostors."""
        workers, servers, cluster, controller = self._make_cluster(2)
        try:
            self.assertTrue(controller.ready)
            statuses = controller.worker_status()
            self.assertEqual(len(statuses), 2)
            self.assertTrue(all(len(st["peers"]) == 1 for st in statuses))
            self.assertEqual(statuses[0]["peers"][0]["id"], 1)
            self.assertEqual(statuses[1]["peers"][0]["id"], 0)
            # Wait briefly for background warm links to establish.
            deadline = threading.Event()
            for _ in range(50):
                if all(any(p["connected"] for p in w.peer_table.status()["peers"]) for w in workers):
                    break
                deadline.wait(0.05)
            self.assertTrue(any(p["connected"] for p in workers[0].peer_table.status()["peers"]))

            sock = socket.create_connection(("127.0.0.1", servers[1][1]), timeout=2.0)
            try:
                from densor.protocol import recv_frame, send_frame

                send_frame(
                    sock,
                    {
                        "cmd": PeerFrameKind.HELLO.value,
                        "epoch": controller.epoch,
                        "token": "wrong-token",
                        "from_id": 0,
                        "from_name": "impostor",
                        "capabilities": {"compression": []},
                    },
                    b"",
                )
                sock.settimeout(2.0)
                try:
                    _ack, _payload = recv_frame(sock)
                    rejected = False
                except (EOFError, ConnectionResetError, OSError):
                    rejected = True
                self.assertTrue(rejected)
            finally:
                sock.close()
            self.assertGreaterEqual(workers[1].peer_table.stats["handshake_failures"], 1)
        finally:
            self._cleanup_cluster(workers, servers, cluster)

    def test_all_gather_all_reduce_reduce_scatter_and_reshard_zero_controller_payload(self) -> None:
        """Collectives and direct shard resharding move zero payload bytes on controller RPCs."""
        workers, servers, cluster, controller = self._make_cluster(2, p2p_chunk_bytes=16)
        try:
            controller.chunk_bytes = 16
            # ALL_GATHER: rank rows [2, 3] -> full shape [5, 2] float32 (40 bytes).
            for idx, worker in enumerate(workers):
                local_rows = [2, 3][idx]
                local = torch.arange(local_rows * 2, dtype=torch.float32).reshape(local_rows, 2) + idx * 100
                _put_shard(worker, 10 + idx, local)
            payload_before = controller.stats["controller_payload_bytes"]
            res = collectives.all_gather(
                controller,
                group=[0, 1],
                in_ids={0: 10, 1: 11},
                out_ids={0: 20, 1: 21},
                full_shape=[5, 2],
                rank_rows=[2, 3],
                dtype="float32",
                chunk_bytes=16,
            )
            self.assertTrue(all(r["ok"] for r in res))
            expected = torch.cat(
                [
                    torch.arange(4, dtype=torch.float32).reshape(2, 2),
                    torch.arange(6, dtype=torch.float32).reshape(3, 2) + 100,
                ],
                dim=0,
            )
            for idx, worker in enumerate(workers):
                torch.testing.assert_close(_get_shard(worker, 20 + idx), expected, atol=0, rtol=0)
            self.assertEqual(controller.stats["controller_payload_bytes"] - payload_before, 0)
            self.assertTrue(all(worker.peer_table.stats["bytes_sent"] > 0 for worker in workers))

            # ALL_REDUCE: full partial tensors on each rank, uneven row chunks.
            full_shape = [5, 2]
            for idx, worker in enumerate(workers):
                _put_shard(worker, 30 + idx, torch.full((5, 2), float(idx + 1)))
            res = collectives.all_reduce(
                controller,
                group=[0, 1],
                in_ids={0: 30, 1: 31},
                out_ids={0: 40, 1: 41},
                full_shape=full_shape,
                rank_rows=[2, 3],
                dtype="float32",
                chunk_bytes=16,
            )
            self.assertTrue(all(r["ok"] for r in res))
            for idx, worker in enumerate(workers):
                torch.testing.assert_close(_get_shard(worker, 40 + idx), torch.full((5, 2), 3.0), atol=0, rtol=0)

            # REDUCE_SCATTER: uneven root slices [2, 3] rows.
            for idx, worker in enumerate(workers):
                _put_shard(worker, 50 + idx, torch.full((5, 2), float(idx + 2)))
            res = collectives.reduce_scatter(
                controller,
                group=[0, 1],
                in_ids={0: 50, 1: 51},
                out_ids={0: 60, 1: 61},
                full_shape=full_shape,
                rank_rows=[2, 3],
                dtype="float32",
                out_shapes={0: [2, 2], 1: [3, 2]},
                chunk_bytes=16,
            )
            self.assertTrue(all(r["ok"] for r in res))
            torch.testing.assert_close(_get_shard(workers[0], 60), torch.full((2, 2), 5.0), atol=0, rtol=0)
            torch.testing.assert_close(_get_shard(workers[1], 61), torch.full((3, 2), 5.0), atol=0, rtol=0)

            # Direct cross-worker reshard SEND_SHARD / RECV_SHARD.
            workers[1].handle(
                {"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": 70, "shape": [5, 2], "dtype": "float32"},
                b"",
            )
            src = _get_shard(workers[0], 50)
            res = collectives.reshard_shard(
                controller,
                src_worker=0,
                src_id=50,
                dst_worker=1,
                dst_id=70,
                elem_count=4,
                dst_shape=[5, 2],
                chunk_bytes=16,
                dtype="float32",
            )
            self.assertTrue(all(r["ok"] for r in res))
            dst = _get_shard(workers[1], 70)
            self.assertTrue(torch.equal(dst.reshape(-1)[:4], src.reshape(-1)[:4]))
            self.assertEqual(controller.stats["controller_payload_bytes"], 0)
        finally:
            self._cleanup_cluster(workers, servers, cluster)

    def test_runtime_mm_sum_mm_transpose_and_cross_worker_reshard_zero_controller_payload(self) -> None:
        """Runtime integration routes MM broadcast, reductions, and resharding through P2P."""
        workers: list[DensorWorker] = []
        servers: list[tuple[socket.socket, int, threading.Thread, threading.Event]] = []
        for idx in range(2):
            w, srv, port, thr, stop = _start_worker(f"rt-{idx}", p2p_timeout_s=10.0)
            workers.append(w)
            servers.append((srv, port, thr, stop))
        endpoints = [
            {"name": f"rt-{idx}", "host": "127.0.0.1", "port": servers[idx][1]}
            for idx in range(2)
        ]
        try:
            densor.connect(endpoints)
            cluster = densor.RUNTIME._get_cluster()
            captured: list[tuple[str, int, int]] = []

            def _observer(worker_name: str, cmd: RpcCommand, tx_bytes: int, rx_bytes: int, resp: dict[str, Any]) -> None:
                """Record request/response payload byte lengths for controller RPCs."""
                _ = resp
                captured.append((str(cmd), int(tx_bytes), int(rx_bytes)))

            cluster.set_rpc_observer(_observer)
            torch.manual_seed(123)
            x = torch.randn(6, 4)
            wmat = torch.randn(4, 5)
            xd = x.to("densor:0")
            wd = wmat.to("densor:0")
            densor.synchronize()
            captured.clear()
            out_d = xd @ wd
            densor.synchronize()
            compute_payload = sum(tx + rx for _cmd, tx, rx in captured)
            self.assertEqual(compute_payload, 0, captured)
            torch.testing.assert_close(out_d.cpu(), x @ wmat, atol=1e-5, rtol=1e-4)

            # Transpose-A MM_PARTIAL -> P2P reduce-scatter.
            a_cpu = torch.randn(4, 6)
            b_cpu = torch.randn(4, 5)
            ad = a_cpu.to("densor:0")
            bd = b_cpu.to("densor:0")
            densor.synchronize()
            captured.clear()
            mt_d = ad.t() @ bd
            densor.synchronize()
            self.assertEqual(sum(tx + rx for _cmd, tx, rx in captured), 0, captured)
            torch.testing.assert_close(mt_d.cpu(), a_cpu.t() @ b_cpu, atol=1e-5, rtol=1e-4)

            # Full and non-dim-0 reductions.
            r_cpu = torch.randn(6, 4)
            rd = r_cpu.to("densor:0")
            densor.synchronize()
            captured.clear()
            s_d = rd.sum()
            densor.synchronize()
            self.assertEqual(sum(tx + rx for _cmd, tx, rx in captured), 0, captured)
            torch.testing.assert_close(s_d.cpu(), r_cpu.sum(), atol=1e-5, rtol=1e-5)

            captured.clear()
            s1_d = rd.sum(dim=1)
            densor.synchronize()
            self.assertEqual(sum(tx + rx for _cmd, tx, rx in captured), 0, captured)
            torch.testing.assert_close(s1_d.cpu(), r_cpu.sum(dim=1), atol=1e-5, rtol=1e-5)

            # Cross-worker reshard: reshape view shards 6/4 rows into default 5/5 row layout.
            view = rd.view(12, 2)
            dst = torch.empty_like(view)
            densor.synchronize()
            captured.clear()
            dst.copy_(view)
            densor.synchronize()
            self.assertEqual(sum(tx + rx for _cmd, tx, rx in captured), 0, captured)
            torch.testing.assert_close(dst.cpu(), r_cpu.view(12, 2), atol=0, rtol=0)
            self.assertGreater(sum(w.peer_table.stats["bytes_sent"] for w in workers), 0)
        finally:
            cluster_obj = densor.RUNTIME._cluster
            if cluster_obj is not None:
                try:
                    cluster_obj.set_rpc_observer(densor.RUNTIME._on_rpc_complete)
                except Exception:
                    pass
            try:
                densor.RUNTIME.shutdown()
            except Exception:
                pass
            for worker, (srv, port, thr, stop) in zip(workers, servers, strict=True):
                _stop_worker(worker, srv, port, thr, stop)

    def test_larger_than_memory_and_staging_streams_through_tier2(self) -> None:
        """Tensors larger than Tier-0/Tier-1 and the staging pool stream in bounded chunks via Tier-2."""
        old_budget = transport.configure_staging_pool(64 * 1024 * 1024)
        with tempfile.TemporaryDirectory() as tmpdir:
            workers: list[DensorWorker] = []
            servers: list[tuple[socket.socket, int, threading.Thread, threading.Event]] = []
            try:
                for idx in range(2):
                    w, srv, port, thr, stop = _start_worker(
                        f"big-{idx}",
                        vram_budget=16 * 1024,
                        ram_budget=16 * 1024,
                        nvme_cache_dir=os.path.join(tmpdir, f"w{idx}"),
                        nvme_budget=16 * 1024 * 1024,
                        p2p_chunk_bytes=16 * 1024,
                        p2p_timeout_s=20.0,
                        staging_pool_bytes=32 * 1024,
                    )
                    workers.append(w)
                    servers.append((srv, port, thr, stop))
                endpoints = [
                    {"name": f"big-{idx}", "host": "127.0.0.1", "port": servers[idx][1]}
                    for idx in range(2)
                ]
                cluster = ClusterClient(endpoints, staging_pool_bytes=32 * 1024)
                controller = ControllerP2P(cluster)
                controller.configure()
                self.assertEqual(controller.chunk_bytes, 16 * 1024)
                rows, cols = 32768, 8
                # Each local shard is 1 MiB, far larger than 16 KiB Tier-0/Tier-1 and 32 KiB staging pool.
                local_bytes = rows * cols * 4
                self.assertGreater(local_bytes, 16 * 1024 + 16 * 1024)
                for idx, worker in enumerate(workers):
                    _put_shard(worker, 100 + idx, torch.full((rows, cols), float(idx + 1)))
                    worker.handle(
                        {
                            "cmd": RpcCommand.ALLOC_EMPTY,
                            "shard_id": 110 + idx,
                            "shape": [rows, cols],
                            "dtype": "float32",
                        },
                        b"",
                    )
                    self.assertEqual(worker.store.tier_of(100 + idx), MemoryTier.TIER2)
                    self.assertEqual(worker.store.tier_of(110 + idx), MemoryTier.TIER2)
                res = collectives.all_reduce(
                    controller,
                    group=[0, 1],
                    in_ids={0: 100, 1: 101},
                    out_ids={0: 110, 1: 111},
                    full_shape=[rows, cols],
                    rank_rows=[rows // 2, rows // 2],
                    dtype="float32",
                    chunk_bytes=16 * 1024,
                    timeout_s=20.0,
                )
                self.assertTrue(all(r["ok"] for r in res))
                self.assertTrue(all(r["chunks"] > 1 for r in res))
                expected = torch.full((rows, cols), 3.0)
                for idx, worker in enumerate(workers):
                    torch.testing.assert_close(_get_shard(worker, 110 + idx), expected, atol=0, rtol=0)
                    self.assertGreaterEqual(len(worker.store.tier2), 1)
                if transport.native_available():
                    gc.collect()
                    stats = transport.native_module().staging_stats()
                    self.assertEqual(stats["budget_bytes"], 32 * 1024)
                    self.assertLess(stats["in_use_bytes"], 2 * 1024 * 1024)
                self.assertEqual(controller.stats["controller_payload_bytes"], 0)
            finally:
                for worker, (srv, port, thr, stop) in zip(workers, servers, strict=True):
                    _stop_worker(worker, srv, port, thr, stop)
                transport.configure_staging_pool(old_budget)

    def test_p2p_disabled_env_falls_back_to_controller_paths(self) -> None:
        """With DENSOR_P2P_DISABLE set, runtime falls back cleanly to existing hub-spoke paths."""
        workers: list[DensorWorker] = []
        servers: list[tuple[socket.socket, int, threading.Thread, threading.Event]] = []
        for idx in range(2):
            w, srv, port, thr, stop = _start_worker(f"fb-{idx}")
            workers.append(w)
            servers.append((srv, port, thr, stop))
        endpoints = [
            {"name": f"fb-{idx}", "host": "127.0.0.1", "port": servers[idx][1]}
            for idx in range(2)
        ]
        try:
            with patch.dict(os.environ, {"DENSOR_P2P_DISABLE": "1"}):
                densor.connect(endpoints)
                self.assertIsNone(densor.RUNTIME._p2p_controller)
                x = torch.randn(6, 4)
                wmat = torch.randn(4, 5)
                out = (x.to("densor:0") @ wmat.to("densor:0")).cpu()
                torch.testing.assert_close(out, x @ wmat, atol=1e-5, rtol=1e-4)
        finally:
            try:
                densor.RUNTIME.shutdown()
            except Exception:
                pass
            for worker, (srv, port, thr, stop) in zip(workers, servers, strict=True):
                _stop_worker(worker, srv, port, thr, stop)


if __name__ == "__main__":
    unittest.main()
