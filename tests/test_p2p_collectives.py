"""Tests for direct worker-to-worker mesh, collectives, and resharding (#10)."""

from __future__ import annotations

import gc
import math
import os
import socket
import tempfile
import threading
import time
import unittest
from typing import Any
from unittest.mock import patch

import torch

import densor
import densor.collectives as collectives
from densor import transport
from densor.client import ClusterClient, WorkerError
from densor.enums import MemoryTier, P2PCollectiveOp, PeerFrameKind, RpcCommand
from densor.p2p import ControllerP2P
from densor.protocol import recv_frame, send_frame, unpack_tensor
from densor.worker import DensorWorker, _serve_client, ops_llm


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


def _put_shard(
    worker: DensorWorker,
    shard_id: int,
    tensor: torch.Tensor,
    *,
    session_id: str = "",
) -> None:
    """Allocate and populate a shard directly on a worker for test setup.

    Args:
        worker: Target worker.
        shard_id: Shard identifier.
        tensor: CPU tensor contents.
        session_id: Optional session identifier.
    """
    dt_name = densor.protocol.dtype_to_name(tensor.dtype)
    worker.handle(
        {
            "cmd": RpcCommand.ALLOC_EMPTY,
            "shard_id": shard_id,
            "shape": list(tensor.shape),
            "dtype": dt_name,
            "session_id": session_id,
        },
        b"",
    )
    raw = tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()
    worker.handle(
        {
            "cmd": RpcCommand.PUT,
            "shard_id": shard_id,
            "shape": list(tensor.shape),
            "dtype": dt_name,
            "session_id": session_id,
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

    def tearDown(self) -> None:
        """Shut down any controller runtime left open by a test."""
        try:
            densor.RUNTIME.shutdown()
        except Exception:
            pass
        gc.collect()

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
            for _ in range(300):
                if all(any(p["connected"] for p in w.peer_table.status()["peers"]) for w in workers):
                    break
                deadline.wait(0.05)
            peers = workers[0].peer_table.status()["peers"]
            self.assertTrue(any(p["connected"] for p in peers), peers)

            sock = socket.create_connection(("127.0.0.1", servers[1][1]), timeout=2.0)
            try:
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
                ack, _payload = recv_frame(sock)
                self.assertEqual(ack.get("cmd"), PeerFrameKind.HELLO_ACK.value)
                self.assertFalse(ack.get("ok", True))
                self.assertIn("token", str(ack.get("error", "")).lower())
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
            with patch.object(ops_llm, "matrix_product", side_effect=ops_llm.matrix_product) as products:
                mt_d = ad.t() @ bd
                densor.synchronize()
            self.assertEqual(products.call_count, 2)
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
            cluster: ClusterClient | None = None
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
                    # Internal scratch shards must never leak into LIST_SHARDS or INFO telemetry.
                    self.assertEqual(len(worker._list_shards_locked()), 2)
                    self.assertEqual(worker._info()["num_shards"], 2)
                if transport.native_available():
                    gc.collect()
                    stats = transport.native_module().staging_stats()
                    self.assertEqual(stats["budget_bytes"], 32 * 1024)
                    self.assertLessEqual(stats["in_use_bytes"], 32 * 1024)
                self.assertEqual(controller.stats["controller_payload_bytes"], 0)
            finally:
                if cluster is not None:
                    try:
                        cluster.close()
                    except Exception:
                        pass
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

    def test_three_worker_rings_and_bf16_fp16_precision_and_out_dtype(self) -> None:
        """3-worker rings support ALL_GATHER/ALL_REDUCE/REDUCE_SCATTER, bf16/fp16 fp32 accum, and out_dtype casts."""
        workers, servers, cluster, controller = self._make_cluster(3, p2p_chunk_bytes=32)
        try:
            # 1. 3-worker ALL_GATHER with uneven rank rows [2, 0, 3].
            _put_shard(workers[0], 1, torch.arange(6, dtype=torch.float32).reshape(2, 3))
            _put_shard(workers[2], 3, torch.arange(9, dtype=torch.float32).reshape(3, 3) + 100)
            res = collectives.all_gather(
                controller,
                group=[0, 1, 2],
                in_ids={0: 1, 1: None, 2: 3},
                out_ids={0: 10, 1: 11, 2: 12},
                full_shape=[5, 3],
                rank_rows=[2, 0, 3],
                dtype="float32",
                chunk_bytes=16,
            )
            self.assertTrue(all(r["ok"] for r in res))
            expected_ag = torch.cat(
                [
                    torch.arange(6, dtype=torch.float32).reshape(2, 3),
                    torch.arange(9, dtype=torch.float32).reshape(3, 3) + 100,
                ],
                dim=0,
            )
            for idx, w in enumerate(workers):
                torch.testing.assert_close(_get_shard(w, 10 + idx), expected_ag, atol=0, rtol=0)

            # 2. 3-worker ALL_REDUCE in float16 -> float32 out_dtype (fp32 accum preserves 1024 + 1024 + 0.5 = 2048.5).
            fp16_vals = [1024.0, 1024.0, 0.5]
            for idx, w in enumerate(workers):
                _put_shard(w, 20 + idx, torch.full((4, 3), fp16_vals[idx], dtype=torch.float16))
            res = collectives.all_reduce(
                controller,
                group=[0, 1, 2],
                in_ids={0: 20, 1: 21, 2: 22},
                out_ids={0: 30, 1: 31, 2: 32},
                full_shape=[4, 3],
                rank_rows=[1, 2, 1],
                dtype="float16",
                out_dtype="float32",
                op=P2PCollectiveOp.SUM,
                chunk_bytes=16,
            )
            self.assertTrue(all(r["ok"] for r in res))
            expected_f32 = torch.full((4, 3), 2048.5, dtype=torch.float32)
            for idx, w in enumerate(workers):
                got = _get_shard(w, 30 + idx)
                self.assertEqual(got.dtype, torch.float32)
                torch.testing.assert_close(got, expected_f32, atol=0, rtol=0)

            # 3. 3-worker bfloat16 MEAN with out_shapes=None omitted in reduce_scatter.
            for idx, w in enumerate(workers):
                _put_shard(w, 40 + idx, torch.full((5, 2), float(idx + 1), dtype=torch.bfloat16))
            res = collectives.reduce_scatter(
                controller,
                group=[0, 1, 2],
                in_ids={0: 40, 1: 41, 2: 42},
                out_ids={0: 50, 1: 51, 2: 52},
                full_shape=[5, 2],
                rank_rows=[2, 1, 2],
                dtype="bfloat16",
                out_dtype="float32",
                op=P2PCollectiveOp.MEAN,
                out_shapes=None,
                chunk_bytes=16,
            )
            self.assertTrue(all(r["ok"] for r in res))
            torch.testing.assert_close(_get_shard(workers[0], 50), torch.full((2, 2), 2.0), atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(_get_shard(workers[1], 51), torch.full((1, 2), 2.0), atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(_get_shard(workers[2], 52), torch.full((2, 2), 2.0), atol=1e-4, rtol=1e-4)
            self.assertTrue(all(len(w._p2p_futures) == 0 for w in workers))
        finally:
            self._cleanup_cluster(workers, servers, cluster)

    def test_sum_and_mean_dim0_keepdim_variants_and_non_float_mean(self) -> None:
        """sum/mean(dim=0) with keepdim=False/True use P2P; non-floating mean and denom==0 behave like PyTorch."""
        workers: list[DensorWorker] = []
        servers: list[tuple[socket.socket, int, threading.Thread, threading.Event]] = []
        for idx in range(2):
            w, srv, port, thr, stop = _start_worker(f"red-{idx}", p2p_timeout_s=5.0)
            workers.append(w)
            servers.append((srv, port, thr, stop))
        endpoints = [{"name": f"red-{idx}", "host": "127.0.0.1", "port": servers[idx][1]} for idx in range(2)]
        try:
            densor.connect(endpoints)
            cluster = densor.RUNTIME._get_cluster()
            captured: list[tuple[str, int, int]] = []
            cluster.set_rpc_observer(
                lambda _name, cmd, tx, rx, _resp: captured.append((str(cmd), int(tx), int(rx)))
            )
            x = torch.randn(6, 4)
            xd = x.to("densor:0")
            densor.synchronize()

            for keepdim in (False, True):
                captured.clear()
                s = xd.sum(dim=0, keepdim=keepdim)
                densor.synchronize()
                self.assertEqual(sum(tx + rx for _c, tx, rx in captured), 0, captured)
                torch.testing.assert_close(s.cpu(), x.sum(dim=0, keepdim=keepdim), atol=1e-5, rtol=1e-5)

                captured.clear()
                m = xd.mean(dim=0, keepdim=keepdim)
                densor.synchronize()
                self.assertEqual(sum(tx + rx for _c, tx, rx in captured), 0, captured)
                torch.testing.assert_close(m.cpu(), x.mean(dim=0, keepdim=keepdim), atol=1e-5, rtol=1e-5)

            # Non-floating mean must fall back and raise standard PyTorch RuntimeError.
            ints = torch.arange(12, dtype=torch.int64).reshape(6, 2).to("densor:0")
            with self.assertRaises(RuntimeError):
                _ = ints.mean()

            # denom == 0 float mean produces NaN rather than 0.0.
            empty_cols = torch.empty((6, 0), dtype=torch.float32).to("densor:0")
            res_nan = empty_cols.mean().cpu()
            self.assertTrue(math.isnan(float(res_nan.item())))
        finally:
            try:
                densor.RUNTIME.shutdown()
            except Exception:
                pass
            for worker, (srv, port, thr, stop) in zip(workers, servers, strict=True):
                _stop_worker(worker, srv, port, thr, stop)

    def test_out_preserved_on_fallback_and_deferred_async_error_not_swallowed(self) -> None:
        """Fallback preserves caller out= shards and never swallows prior deferred async WorkerErrors."""
        workers: list[DensorWorker] = []
        servers: list[tuple[socket.socket, int, threading.Thread, threading.Event]] = []
        for idx in range(2):
            w, srv, port, thr, stop = _start_worker(f"err-{idx}", p2p_timeout_s=5.0)
            workers.append(w)
            servers.append((srv, port, thr, stop))
        endpoints = [{"name": f"err-{idx}", "host": "127.0.0.1", "port": servers[idx][1]} for idx in range(2)]
        try:
            densor.connect(endpoints)
            # 1. out= preserved when _p2p_reduce_multi_shard fails over to controller fallback.
            x = torch.randn(6, 4)
            xd = x.to("densor:0")
            out_buf = torch.empty((4,), dtype=torch.float32, device="densor:0")
            densor.synchronize()
            with patch.object(densor.RUNTIME, "_p2p_safe_dispatch", side_effect=RuntimeError("injected p2p fail")):
                res = torch.sum(xd, dim=0, out=out_buf)
            self.assertIs(res, out_buf)
            torch.testing.assert_close(out_buf.cpu(), x.sum(dim=0), atol=1e-5, rtol=1e-5)

            # 2. out= preserved when _p2p_mm_partial_sum fails over to controller fallback.
            a = torch.randn(4, 6)
            b = torch.randn(4, 5)
            ad = a.to("densor:0")
            bd = b.to("densor:0")
            out_mm = torch.empty((6, 5), dtype=torch.float32, device="densor:0")
            densor.synchronize()
            with patch.object(densor.RUNTIME, "_p2p_safe_dispatch", side_effect=RuntimeError("injected mm p2p fail")):
                res_mm = torch.mm(ad.t(), bd, out=out_mm)
            self.assertIs(res_mm, out_mm)
            torch.testing.assert_close(out_mm.cpu(), a.t() @ b, atol=1e-5, rtol=1e-4)

            # 3. Prior deferred async WorkerError must surface instead of being swallowed by P2P fallback.
            cluster = densor.RUNTIME._get_cluster()
            cluster.enqueue_rpc([(0, {"cmd": RpcCommand.GET, "shard_id": 99999999}, b"")], op_name="test::bad_async")
            with self.assertRaises(WorkerError):
                _ = xd.sum()

            # Also verify _p2p_reshard_copy does not swallow deferred async errors.
            # (5, 4) -> 3/2 rows; view(10, 2) -> 6/4 rows != default 5/5 rows on dst.
            src_rs = torch.randn(5, 4).to("densor:0")
            view = src_rs.view(10, 2)
            dst = torch.empty_like(view)
            densor.synchronize()
            cluster.enqueue_rpc([(0, {"cmd": RpcCommand.GET, "shard_id": 99999998}, b"")], op_name="test::bad_async2")
            with self.assertRaises(WorkerError):
                dst.copy_(view)
        finally:
            try:
                densor.RUNTIME.shutdown()
            except Exception:
                pass
            for worker, (srv, port, thr, stop) in zip(workers, servers, strict=True):
                _stop_worker(worker, srv, port, thr, stop)

    def test_send_recv_shard_explicit_job_id_and_aliased_copy_fallback(self) -> None:
        """Explicit job_id pairs independent send_shard/recv_shard calls; aliased dst.copy_(src) falls back safely."""
        workers, servers, cluster, controller = self._make_cluster(2, p2p_chunk_bytes=16)
        try:
            src_t = torch.arange(10, dtype=torch.float32).reshape(5, 2)
            _put_shard(workers[0], 101, src_t)
            # Launch receiver first, then sender using the same explicit job_id.
            recv_ack = collectives.recv_shard(
                controller,
                peer_worker=0,
                dst_worker=1,
                dst_id=202,
                elem_count=10,
                dst_shape=[5, 2],
                dtype="float32",
                job_id="explicit-pair-1",
                launch_only=True,
            )
            self.assertTrue(recv_ack[0]["accepted"])
            send_res = collectives.send_shard(
                controller,
                src_worker=0,
                src_id=101,
                dst_worker=1,
                dst_id=None,
                elem_count=10,
                dtype="float32",
                job_id="explicit-pair-1",
            )
            self.assertTrue(send_res[0]["ok"])
            wait_res = cluster.workers[1].call({"cmd": RpcCommand.P2P_WAIT, "job_ids": ["explicit-pair-1"]})[0]
            self.assertTrue(wait_res["ok"])
            torch.testing.assert_close(_get_shard(workers[1], 202), src_t, atol=0, rtol=0)
        finally:
            self._cleanup_cluster(workers, servers, cluster)

        # Aliased dst.copy_(src) on overlapping storage must fall back cleanly without data corruption.
        w_list: list[DensorWorker] = []
        s_list: list[tuple[socket.socket, int, threading.Thread, threading.Event]] = []
        for idx in range(2):
            w, srv, port, thr, stop = _start_worker(f"alias-{idx}", p2p_timeout_s=5.0)
            w_list.append(w)
            s_list.append((srv, port, thr, stop))
        eps = [{"name": f"alias-{idx}", "host": "127.0.0.1", "port": s_list[idx][1]} for idx in range(2)]
        try:
            densor.connect(eps)
            base_cpu = torch.arange(24, dtype=torch.float32).reshape(6, 4)
            base_d = base_cpu.to("densor:0")
            # Copy reshaped view onto base tensor sharing the exact same storage_id.
            src_alias = base_d.view(6, 4).flip(0)
            base_d.copy_(src_alias)
            torch.testing.assert_close(base_d.cpu(), base_cpu.flip(0), atol=0, rtol=0)
        finally:
            try:
                densor.RUNTIME.shutdown()
            except Exception:
                pass
            for worker, (srv, port, thr, stop) in zip(w_list, s_list, strict=True):
                _stop_worker(worker, srv, port, thr, stop)

    def test_advertise_host_wildcard_precedence_and_security_and_batch_rejection(self) -> None:
        """Wildcard advertise hosts fall back properly; pre-configure/frame-1 HELLOs and BATCH P2P cmds fail."""
        w0, srv0, port0, thr0, stop0 = _start_worker("adv-0")
        w1, srv1, port1, thr1, stop1 = _start_worker("adv-1")
        w0.advertise_host = "0.0.0.0"
        w0.advertise_port = port0
        w1.advertise_host = "::"
        w1.advertise_port = port1
        cluster: ClusterClient | None = None
        try:
            # 1. Pre-configure PEER_HELLO must be rejected with PEER_HELLO_ACK {ok: False}.
            sock = socket.create_connection(("127.0.0.1", port0), timeout=2.0)
            try:
                send_frame(
                    sock,
                    {
                        "cmd": PeerFrameKind.HELLO.value,
                        "epoch": 0,
                        "token": "",
                        "from_id": 1,
                        "from_name": "early",
                    },
                    b"",
                )
                ack, _ = recv_frame(sock)
                self.assertEqual(ack.get("cmd"), PeerFrameKind.HELLO_ACK.value)
                self.assertFalse(ack.get("ok", True))
            finally:
                sock.close()

            # 2. PEER_HELLO on frame 1 (after a PING on frame 0) must be rejected.
            sock2 = socket.create_connection(("127.0.0.1", port0), timeout=2.0)
            try:
                send_frame(sock2, {"cmd": RpcCommand.PING}, b"")
                ping_resp, _ = recv_frame(sock2)
                self.assertTrue(ping_resp["ok"])
                send_frame(sock2, {"cmd": PeerFrameKind.HELLO.value, "epoch": 1, "token": "x", "from_id": 1}, b"")
                ack2, _ = recv_frame(sock2)
                self.assertEqual(ack2.get("cmd"), PeerFrameKind.HELLO_ACK.value)
                self.assertFalse(ack2.get("ok", True))
            finally:
                sock2.close()

            # 3. BATCH rejects P2P commands.
            with self.assertRaises(ValueError):
                w0.handle({"cmd": RpcCommand.BATCH, "commands": [{"cmd": RpcCommand.P2P_STATUS}]}, b"")

            # 4. Endpoint precedence ignores wildcard adv_host and honors p2p_host over w.host.
            cluster = ClusterClient(
                [
                    {"name": "adv-0", "host": "127.0.0.1", "port": port0, "p2p_host": "127.0.0.1", "p2p_port": port0},
                    {"name": "adv-1", "host": "127.0.0.1", "port": port1},
                ]
            )
            ctrl = ControllerP2P(cluster)
            self.assertTrue(ctrl.configure())
            st0 = w0.peer_table.status()
            st1 = w1.peer_table.status()
            self.assertEqual(st0["peers"][0]["host"], "127.0.0.1")
            self.assertEqual(st1["peers"][0]["host"], "127.0.0.1")

            # 5. Duplicate worker IDs in group and unknown collective op raise ValueError.
            with self.assertRaises(ValueError):
                w0.handle(
                    {
                        "cmd": RpcCommand.ALL_GATHER,
                        "epoch": ctrl.epoch,
                        "group": [0, 0],
                        "full_shape": [2, 2],
                        "rank_rows": [1, 1],
                        "in_id": 1,
                        "out_id": 2,
                    },
                    b"",
                )
            with self.assertRaises(ValueError):
                w0.handle(
                    {
                        "cmd": RpcCommand.ALL_REDUCE,
                        "epoch": ctrl.epoch,
                        "group": [0, 1],
                        "full_shape": [2, 2],
                        "rank_rows": [1, 1],
                        "op": "prod",
                        "in_id": 1,
                        "out_id": 2,
                    },
                    b"",
                )
        finally:
            if cluster is not None:
                cluster.close()
            _stop_worker(w0, srv0, port0, thr0, stop0)
            _stop_worker(w1, srv1, port1, thr1, stop1)

    def test_stale_epoch_isolation_fail_fast_abort_and_session_cleanup(self) -> None:
        """Stale-epoch sockets, mid-job peer abort, shared-link isolation, and session reap work without hanging."""
        workers, servers, cluster, controller = self._make_cluster(2, p2p_timeout_s=5.0)
        try:
            # Warm epoch-1 links and open a raw epoch-1 inbound socket to worker 0.
            _put_shard(workers[0], 1, torch.ones((4, 2)))
            _put_shard(workers[1], 2, torch.ones((4, 2)))
            collectives.all_reduce(
                controller,
                group=[0, 1],
                in_ids={0: 1, 1: 2},
                out_ids={0: 3, 1: 4},
                full_shape=[4, 2],
                rank_rows=[2, 2],
                dtype="float32",
            )
            old_sock = socket.create_connection(("127.0.0.1", servers[0][1]), timeout=2.0)
            send_frame(
                old_sock,
                {
                    "cmd": PeerFrameKind.HELLO.value,
                    "epoch": controller.epoch,
                    "token": workers[0].peer_table.token,
                    "from_id": 1,
                    "from_name": "stale-peer",
                },
                b"",
            )
            ack, _ = recv_frame(old_sock)
            self.assertTrue(ack["ok"])

            # Reconfigure to epoch+1 -> old_sock closes; closing/failing old_sock must NOT hurt new-epoch job.
            controller.configure()
            old_sock.close()
            res2 = collectives.all_reduce(
                controller,
                group=[0, 1],
                in_ids={0: 1, 1: 2},
                out_ids={0: 5, 1: 6},
                full_shape=[4, 2],
                rank_rows=[2, 2],
                dtype="float32",
            )
            self.assertTrue(all(r["ok"] for r in res2))

            # Fail-fast abort: worker 0 has missing input shard while worker 1 waits for chunk; must abort in < 2s.
            t0 = time.monotonic()
            with self.assertRaises(WorkerError):
                collectives.all_reduce(
                    controller,
                    group=[0, 1],
                    in_ids={0: 999999, 1: 2},
                    out_ids={0: 7, 1: 8},
                    full_shape=[4, 2],
                    rank_rows=[2, 2],
                    dtype="float32",
                    timeout_s=5.0,
                )
            self.assertLess(time.monotonic() - t0, 2.5)
            # Pre-existing shard 8? Ensure no partial commit & futures cleared.
            self.assertNotIn(7, workers[0].store)
            self.assertNotIn(8, workers[1].store)
            self.assertEqual(len(workers[0]._p2p_futures), 0)
            self.assertEqual(len(workers[1]._p2p_futures), 0)

            # Shared persistent link still healthy for subsequent job after aborted job!
            res3 = collectives.all_reduce(
                controller,
                group=[0, 1],
                in_ids={0: 1, 1: 2},
                out_ids={0: 9, 1: 10},
                full_shape=[4, 2],
                rank_rows=[2, 2],
                dtype="float32",
            )
            self.assertTrue(all(r["ok"] for r in res3))
            torch.testing.assert_close(_get_shard(workers[0], 9), torch.full((4, 2), 2.0), atol=0, rtol=0)

            # Session expiration aborts active P2P jobs and clears _p2p_futures.
            workers[0].handle(
                {"cmd": RpcCommand.REGISTER_SESSION, "session_id": "sess-expire", "lease_ttl_s": 0.2},
                b"",
            )
            workers[0].handle(
                {
                    "cmd": RpcCommand.RECV_SHARD,
                    "async": True,
                    "epoch": controller.epoch,
                    "job_id": "sess-job-1",
                    "peer_id": 1,
                    "out_id": 55,
                    "out_shape": [2, 2],
                    "elem_count": 4,
                    "dtype": "float32",
                    "session_id": "sess-expire",
                    "timeout_s": 5.0,
                },
                b"",
            )
            self.assertIn("sess-job-1", workers[0]._p2p_futures)
            workers[0].reap_expired_sessions(now_mono=time.monotonic() + 10.0)
            self.assertNotIn("sess-job-1", workers[0]._p2p_futures)
        finally:
            self._cleanup_cluster(workers, servers, cluster)

    def test_p2p_wait_poll_slice_allows_heartbeat_interleave(self) -> None:
        """Bounded P2P_WAIT poll slices keep HEARTBEAT unstarved during long jobs."""
        workers, servers, cluster, controller = self._make_cluster(2, p2p_timeout_s=2.0)
        try:
            cluster.lease_ttl_s = 0.6
            for w in cluster.workers:
                w.session_id = "hb-sess"
                w.lease_ttl_s = 0.6
                w.register_session()
            workers[0].handle(
                {
                    "cmd": RpcCommand.RECV_SHARD,
                    "async": True,
                    "epoch": controller.epoch,
                    "job_id": "hb-wait-job",
                    "peer_id": 1,
                    "out_id": 77,
                    "out_shape": [2, 2],
                    "elem_count": 4,
                    "dtype": "float32",
                    "session_id": "hb-sess",
                    "timeout_s": 2.0,
                },
                b"",
            )
            slice_resp, _ = cluster.workers[0].call(
                {"cmd": RpcCommand.P2P_WAIT, "job_ids": ["hb-wait-job"], "poll_s": 0.1}
            )
            self.assertTrue(slice_resp["ok"])
            self.assertFalse(slice_resp["done"])
            self.assertEqual(slice_resp["pending"], ["hb-wait-job"])
            self.assertEqual(cluster.heartbeat(), 2)
            abort_resp, _ = cluster.workers[0].call(
                {"cmd": RpcCommand.P2P_ABORT, "job_ids": ["hb-wait-job"], "error": "test done"}
            )
            self.assertEqual(abort_resp["aborted"], 1)
        finally:
            self._cleanup_cluster(workers, servers, cluster)


if __name__ == "__main__":
    unittest.main()
