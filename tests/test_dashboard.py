"""Unit and integration tests for the embedded Densor cluster debug dashboard."""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import io
import json
import os
import re
import socket
import subprocess
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import torch

import densor
from densor import dashboard
from densor.enums import (
    Backend,
    MemoryTier,
    OpPath,
    ProbeAction,
    RpcCommand,
    ShardTierSummary,
    TopologyEdgeKind,
    TopologyLayout,
    TopologyNodeKind,
    WorkerStatus,
)
from densor.worker import DensorWorker, _serve_client


def _start_cpu_worker(name: str) -> tuple[DensorWorker, socket.socket, int, threading.Thread, threading.Event]:
    """Start an in-process CPU worker thread and return it alongside server handles."""
    worker = DensorWorker(name=name, device=torch.device(Backend.CPU))
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(32)
    stop_evt = threading.Event()

    def _accept_loop() -> None:
        srv.settimeout(0.1)
        while not stop_evt.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=_serve_client, args=(conn, worker), daemon=True).start()

    thread = threading.Thread(target=_accept_loop, daemon=True)
    thread.start()
    return worker, srv, port, thread, stop_evt


def _stop_cpu_worker(
    worker: DensorWorker, stop_evt: threading.Event, srv: socket.socket, thread: threading.Thread
) -> None:
    """Signal a test CPU worker loop to stop, close its listening socket, and close the worker."""
    stop_evt.set()
    srv.close()
    thread.join(timeout=1.0)
    worker.close()


def _http_json(url: str, method: str = "GET", body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    """Perform an HTTP request returning ``(status_code, decoded_json)``."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = Request(url, data=data, method=method, headers=headers)
    try:
        with urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _http_text(url: str) -> tuple[int, str, str]:
    """Perform an HTTP GET returning ``(status_code, content_type, body_text)``."""
    with urlopen(url, timeout=5.0) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")


class DashboardIntegrationTests(unittest.TestCase):
    """End-to-end tests for the FastAPI dashboard UI, REST endpoints, and SSE stream."""

    w0: DensorWorker
    w1: DensorWorker
    srv0: socket.socket
    srv1: socket.socket
    t0: threading.Thread
    t1: threading.Thread
    stop0: threading.Event
    stop1: threading.Event
    endpoints: list[dict[str, Any]]

    @classmethod
    def setUpClass(cls) -> None:
        """Start two local CPU workers and connect the Densor cluster."""
        cls.w0, cls.srv0, p0, cls.t0, cls.stop0 = _start_cpu_worker("cpu-node-0")
        cls.w1, cls.srv1, p1, cls.t1, cls.stop1 = _start_cpu_worker("cpu-node-1")
        cls.endpoints = [
            {"name": "cpu-node-0", "host": "127.0.0.1", "port": p0},
            {"name": "cpu-node-1", "host": "127.0.0.1", "port": p1},
        ]
        densor.connect(cls.endpoints)

    @classmethod
    def tearDownClass(cls) -> None:
        """Tear down cluster connections and stop worker threads."""
        if densor.RUNTIME._cluster is not None:
            densor.RUNTIME._cluster.close()
            densor.RUNTIME._cluster = None
        densor.RUNTIME._endpoints = None
        _stop_cpu_worker(cls.w0, cls.stop0, cls.srv0, cls.t0)
        _stop_cpu_worker(cls.w1, cls.stop1, cls.srv1, cls.t1)

    def tearDown(self) -> None:
        """Sweep freed tensors and reset simulated eviction counters."""
        gc.collect()
        densor.RUNTIME.sweep_freed()
        self.w0.evictions = 0
        self.w1.evictions = 0

    def test_html_ui_and_json_endpoints_live_lifecycle(self) -> None:
        """Verify HTML/static UI assets, OpenAPI schemas, live telemetry endpoints, GC, and SSE."""
        with mock.patch("densor.smi.probe_local_macos_gpu", return_value=None):
            with densor.serve_dashboard(
                host="127.0.0.1",
                port=0,
                endpoints=self.endpoints,
                runtime=densor.RUNTIME,
            ) as srv:
                # 1. GET / serves static HTML UI + CSS/JS, plus FastAPI /api/health, /docs, /openapi.json
                code, ctype, html = _http_text(f"{srv.url}/")
                self.assertEqual(code, 200)
                self.assertIn("text/html", ctype)
                self.assertIn("densor · Cluster Debug Dashboard", html)
                self.assertIn('<div id="root">', html)

                css_match = re.search(r'<link[^>]+rel="stylesheet"[^>]+href="(/static/[^"]+)"', html)
                js_match = re.search(r'<script[^>]+type="module"[^>]+src="(/static/[^"]+)"', html)
                self.assertIsNotNone(css_match, f"Missing stylesheet link in {html}")
                self.assertIsNotNone(js_match, f"Missing module script in {html}")
                assert css_match is not None and js_match is not None

                code, css_ctype, css_txt = _http_text(f"{srv.url}{css_match.group(1)}")
                self.assertEqual(code, 200)
                self.assertIn("text/css", css_ctype)
                self.assertIn("--hot", css_txt)

                code, js_ctype, js_txt = _http_text(f"{srv.url}{js_match.group(1)}")
                self.assertEqual(code, 200)
                self.assertIn("javascript", js_ctype)
                self.assertIn("EventSource", js_txt)

                code, health = _http_json(f"{srv.url}/api/health")
                self.assertEqual(code, 200)
                self.assertEqual(health["framework"], "fastapi")

                code, openapi = _http_json(f"{srv.url}/openapi.json")
                self.assertEqual(code, 200)
                for p in ("/api/cluster", "/api/shards", "/api/ops/recent", "/api/sessions", "/api/gc", "/api/probe", "/api/events"):
                    self.assertIn(p, openapi["paths"])
                for schema_name in (
                    "HealthResponse",
                    "ClusterResponse",
                    "TopologyGraph",
                    "TopologyNode",
                    "TopologyEdge",
                    "ShardsResponse",
                    "OpsRecentResponse",
                    "SessionsResponse",
                    "GcResponse",
                    "ProbeResponse",
                ):
                    self.assertIn(schema_name, openapi["components"]["schemas"])

                code, docs_ctype, docs_html = _http_text(f"{srv.url}/docs")
                self.assertEqual(code, 200)
                self.assertIn("text/html", docs_ctype)
                self.assertIn("SwaggerUIBundle", docs_html)

                # 2. Allocate a sharded tensor + run native op + CPU fallback op
                x = torch.randn(16, 8, device="densor:0")
                y = torch.relu(x)
                w = torch.randn(8, 4, device="densor:0")
                mm_out = y @ w
                cum_vals = torch.cumprod(mm_out, dim=-1)
                densor.synchronize()

                # 3. GET /api/cluster reflects live nodes, RTT, shards, and mesh P2P topology
                code, cluster = _http_json(f"{srv.url}/api/cluster")
                self.assertEqual(code, 200)
                self.assertEqual(cluster["unified"]["active_nodes"], 2)
                self.assertIsNotNone(cluster["unified"]["avg_rtt_ms"])
                for wk in cluster["workers"]:
                    self.assertEqual(wk["status"], WorkerStatus.ONLINE)
                    self.assertIsInstance(wk["rtt_ms"], float)
                    self.assertGreaterEqual(wk["num_shards"], 1)

                topo = cluster["topology"]
                self.assertEqual(topo["layout"], TopologyLayout.MESH)
                self.assertTrue(any(e["kind"] == TopologyEdgeKind.P2P for e in topo["edges"]))
                ctrl_nodes = [n for n in topo["nodes"] if n["kind"] == TopologyNodeKind.CONTROLLER]
                wk_nodes = [n for n in topo["nodes"] if n["kind"] == TopologyNodeKind.WORKER]
                self.assertEqual(len(ctrl_nodes), 1)
                self.assertEqual(len(wk_nodes), 2)
                control_edges = [e for e in topo["edges"] if e["kind"] == TopologyEdgeKind.CONTROL]
                p2p_edges = [e for e in topo["edges"] if e["kind"] == TopologyEdgeKind.P2P]
                self.assertEqual(len(control_edges), 2)
                self.assertEqual(len(p2p_edges), 1)
                ctrl_id = ctrl_nodes[0]["id"]
                self.assertTrue(all(e["source"] == ctrl_id for e in control_edges))
                self.assertEqual({e["target"] for e in control_edges}, {n["id"] for n in wk_nodes})

                # 4. GET /api/shards reflects live StorageEntry placements & Tier-0/Tier-1 residency
                code, shards_payload = _http_json(f"{srv.url}/api/shards")
                self.assertEqual(code, 200)
                self.assertGreaterEqual(shards_payload["count"], 4)
                x_sid = int(densor._C.storage_id(x))
                x_entry = next(e for e in shards_payload["shards"] if e["storage_id"] == x_sid)
                self.assertEqual(x_entry["shape"], [16, 8])
                self.assertEqual(x_entry["dtype"], "float32")
                self.assertEqual(x_entry["placement"], "Shard(dim=0)")
                self.assertEqual(x_entry["tier"], MemoryTier.TIER0)
                self.assertEqual(x_entry["owner_pid"], os.getpid())
                self.assertEqual(len(x_entry["shards"]), 2)
                self.assertEqual((x_entry["shards"][0]["start"], x_entry["shards"][0]["end"]), (0, 8))
                self.assertEqual((x_entry["shards"][1]["start"], x_entry["shards"][1]["end"]), (8, 16))

                # Simulate Tier-1 offload eviction on worker 0 for one of x's shards
                w0_shard_id = x_entry["shards"][0]["shard_id"]
                with self.w0.lock:
                    self.w0.shard_meta[w0_shard_id]["tier"] = MemoryTier.TIER1
                    self.w0.evictions = 3

                code, cluster_ev = _http_json(f"{srv.url}/api/cluster")
                self.assertEqual(code, 200)
                self.assertEqual(cluster_ev["unified"]["evictions"], 3)
                self.assertEqual(cluster_ev["workers"][0]["tier1_used_bytes"], 8 * 8 * 4)

                code, shards_ev = _http_json(f"{srv.url}/api/shards?tier=mixed")
                self.assertEqual(code, 200)
                self.assertTrue(any(e["storage_id"] == x_sid and e["tier"] == ShardTierSummary.MIXED for e in shards_ev["shards"]))
                self.assertGreater(shards_ev["tier_summary"]["tier1_bytes"], 0)

                # 5. GET /api/ops/recent distinguishes native GPU vs CPU fallback
                code, ops_all = _http_json(f"{srv.url}/api/ops/recent?limit=50")
                self.assertEqual(code, 200)
                self.assertGreater(ops_all["stats"]["native"], 0)
                self.assertGreater(ops_all["stats"]["cpu_fallback"], 0)

                code, ops_fb = _http_json(f"{srv.url}/api/ops/recent?path=cpu_fallback")
                self.assertEqual(code, 200)
                self.assertTrue(any("cumprod" in op["full_op"] for op in ops_fb["ops"]))
                self.assertTrue(all(op["path"] == OpPath.CPU_FALLBACK for op in ops_fb["ops"]))

                code, ops_nat = _http_json(f"{srv.url}/api/ops/recent?path=native")
                self.assertEqual(code, 200)
                self.assertTrue(any("relu" in op["full_op"] or "mm" in op["full_op"] for op in ops_nat["ops"]))

                # 6. GET /api/sessions lists active controller PID and allocation bytes
                code, sess_payload = _http_json(f"{srv.url}/api/sessions")
                self.assertEqual(code, 200)
                self.assertGreaterEqual(sess_payload["count"], 1)
                local_sess = next(s for s in sess_payload["sessions"] if s["is_local"])
                self.assertEqual(local_sess["pid"], os.getpid())
                self.assertGreater(local_sess["allocated_bytes"], 0)

                # 7. Drop tensors & POST /api/gc (including empty body) clears storages and worker shards
                del x, y, w, mm_out, cum_vals
                code, gc_res = _http_json(f"{srv.url}/api/gc", method="POST", body=None)
                self.assertEqual(code, 200)
                self.assertTrue(gc_res["ok"])
                self.assertEqual(gc_res["remaining_storages"], 0)
                self.assertEqual(gc_res["allocated_bytes"], 0)

                code, shards_after = _http_json(f"{srv.url}/api/shards")
                self.assertEqual(code, 200)
                self.assertEqual(shards_after["count"], 0)

                # 8. GET /api/events streams SSE snapshot events cleanly
                sse_code, sse_ctype, sse_body = _http_text(f"{srv.url}/api/events?interval=0.25&max_events=2")
                self.assertEqual(sse_code, 200)
                self.assertIn("text/event-stream", sse_ctype)
                data_lines = [line[len("data: "):] for line in sse_body.splitlines() if line.startswith("data: ")]
                self.assertEqual(len(data_lines), 2)
                for raw_frame in data_lines:
                    snap = json.loads(raw_frame)
                    for key in ("health", "cluster", "shards", "ops", "sessions"):
                        self.assertIn(key, snap)
                    self.assertEqual(snap["health"]["framework"], "fastapi")

    def test_probe_actions_and_non_loopback_disable_guard(self) -> None:
        """Verify `/api/probe` mutations work when enabled and return HTTP 403 when disabled."""
        with mock.patch("densor.smi.probe_local_macos_gpu", return_value=None):
            with densor.serve_dashboard(
                host="127.0.0.1",
                port=0,
                endpoints=self.endpoints,
                runtime=densor.RUNTIME,
                enable_probe=True,
            ) as srv:
                code, alloc_res = _http_json(
                    f"{srv.url}/api/probe",
                    method="POST",
                    body={"action": ProbeAction.ALLOC, "size_mb": 1},
                )
                self.assertEqual(code, 200)
                self.assertTrue(alloc_res["ok"])

                code, shards = _http_json(f"{srv.url}/api/shards")
                self.assertEqual(code, 200)
                self.assertGreaterEqual(shards["count"], 1)

                code, nat_res = _http_json(f"{srv.url}/api/probe", method="POST", body={"action": ProbeAction.NATIVE_OP})
                self.assertEqual(code, 200)
                self.assertTrue(nat_res["ok"])

                code, fb_res = _http_json(f"{srv.url}/api/probe", method="POST", body={"action": ProbeAction.FALLBACK_OP})
                self.assertEqual(code, 200)
                self.assertTrue(fb_res["ok"])

                code, clr_res = _http_json(f"{srv.url}/api/probe", method="POST", body={"action": ProbeAction.CLEAR_PROBE})
                self.assertEqual(code, 200)
                self.assertEqual(clr_res["remaining_storages"], 0)

            with densor.serve_dashboard(
                host="127.0.0.1",
                port=0,
                endpoints=self.endpoints,
                runtime=densor.RUNTIME,
                enable_probe=False,
            ) as srv_ro:
                code, err = _http_json(
                    f"{srv_ro.url}/api/probe",
                    method="POST",
                    body={"action": ProbeAction.ALLOC, "size_mb": 1},
                )
                self.assertEqual(code, 403)
                self.assertIn("detail", err)

    def test_legacy_worker_without_list_shards_or_gc_degrades_gracefully(self) -> None:
        """Verify dashboard endpoints tolerate workers lacking ``LIST_SHARDS`` or ``GC``."""
        legacy_worker = DensorWorker(name="legacy-cpu", device=torch.device(Backend.CPU))
        orig_handle = legacy_worker.handle

        def _legacy_handle(req: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
            if req["cmd"] in (RpcCommand.LIST_SHARDS, RpcCommand.GC):
                raise ValueError(f"Unknown RPC command: {req['cmd']}")
            return orig_handle(req, payload)

        legacy_worker.handle = _legacy_handle  # type: ignore[method-assign]
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv_sock.bind(("127.0.0.1", 0))
        port = srv_sock.getsockname()[1]
        srv_sock.listen(8)
        stop_evt = threading.Event()

        def _accept() -> None:
            srv_sock.settimeout(0.1)
            while not stop_evt.is_set():
                try:
                    conn, _ = srv_sock.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                threading.Thread(target=_serve_client, args=(conn, legacy_worker), daemon=True).start()

        thr = threading.Thread(target=_accept, daemon=True)
        thr.start()

        try:
            eps = [{"name": "legacy-cpu", "host": "127.0.0.1", "port": port}]
            with mock.patch("densor.smi.probe_local_macos_gpu", return_value=None):
                with densor.serve_dashboard(
                    host="127.0.0.1",
                    port=0,
                    endpoints=eps,
                    runtime=densor.RUNTIME,
                ) as srv:
                    code, shards = _http_json(f"{srv.url}/api/shards")
                    self.assertEqual(code, 200)
                    code, sess = _http_json(f"{srv.url}/api/sessions")
                    self.assertEqual(code, 200)
                    self.assertGreaterEqual(sess["count"], 1)
                    code, gc_res = _http_json(f"{srv.url}/api/gc", method="POST", body={})
                    self.assertEqual(code, 200)
                    self.assertTrue(gc_res["ok"])
                    self.assertTrue(gc_res["workers"][0]["ok"])
        finally:
            _stop_cpu_worker(legacy_worker, stop_evt, srv_sock, thr)

    def test_create_app_factory_and_sse_shutdown_fast(self) -> None:
        """Verify ``create_app`` routes and prompt server shutdown while an SSE client is connected."""
        app = dashboard.create_app()
        self.assertEqual(app.title, "Densor Cluster Debug Dashboard")
        openapi_paths = set(app.openapi()["paths"].keys())
        self.assertIn("/api/events", openapi_paths)
        self.assertIn("/api/cluster", openapi_paths)

        with mock.patch("densor.smi.probe_local_macos_gpu", return_value=None):
            srv = dashboard.serve_dashboard(
                host="127.0.0.1",
                port=0,
                endpoints=self.endpoints,
                runtime=densor.RUNTIME,
            )
            ready_evt = threading.Event()

            def _hold_sse() -> None:
                try:
                    with urlopen(f"{srv.url}/api/events?interval=2.0", timeout=5.0) as resp:
                        ready_evt.set()
                        resp.read(64)
                except Exception:
                    ready_evt.set()

            reader = threading.Thread(target=_hold_sse, daemon=True)
            reader.start()
            self.assertTrue(ready_evt.wait(timeout=3.0))
            t0 = time.monotonic()
            srv.stop()
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 2.5)
            reader.join(timeout=2.0)

    def test_cli_help_and_probe_default_policy(self) -> None:
        """Verify dashboard ``--help`` output and loopback detection policy."""
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as cm:
                dashboard.main(["--help"])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn("--port", buf.getvalue())
        self.assertTrue(dashboard._is_loopback("127.0.0.1"))
        self.assertFalse(dashboard._is_loopback("0.0.0.0"))

    def test_build_topology_maps_p2p_by_self_id_and_connected(self) -> None:
        """``build_topology`` resolves peer edges by ``p2p.self_id`` and reflects ``connected``."""
        state = dashboard.DashboardState(endpoints=[])
        workers = [
            {
                "name": "w-second",
                "host": "127.0.0.1",
                "port": 7702,
                "status": WorkerStatus.ONLINE,
                "backend": "cpu",
                "p2p": {
                    "epoch": 2,
                    "self_id": 1,
                    "peers": [{"id": 0, "name": "w-first", "host": "127.0.0.1", "port": 7701, "connected": False}],
                },
            },
            {
                "name": "w-first",
                "host": "127.0.0.1",
                "port": 7701,
                "status": WorkerStatus.ONLINE,
                "backend": "cpu",
                "p2p": {
                    "epoch": 2,
                    "self_id": 0,
                    "peers": [{"id": 1, "name": "w-second", "host": "127.0.0.1", "port": 7702, "connected": False}],
                },
            },
        ]
        topo = state.build_topology(workers)
        p2p_edges = [e for e in topo["edges"] if e["kind"] == TopologyEdgeKind.P2P]
        self.assertEqual(len(p2p_edges), 1)
        self.assertEqual(p2p_edges[0]["source"], "worker:1:w-first")
        self.assertEqual(p2p_edges[0]["target"], "worker:0:w-second")
        self.assertEqual(p2p_edges[0]["status"], WorkerStatus.OFFLINE)

        workers[1]["p2p"]["peers"][0]["connected"] = True
        topo_conn = state.build_topology(workers)
        p2p_edges_conn = [e for e in topo_conn["edges"] if e["kind"] == TopologyEdgeKind.P2P]
        self.assertEqual(p2p_edges_conn[0]["status"], WorkerStatus.ONLINE)

    def test_export_dashboard_schema_openapi(self) -> None:
        """Verify ``scripts/export_dashboard_schema.py`` emits OpenAPI 3.1.0 with core schemas."""
        script_path = Path(__file__).resolve().parent.parent / "scripts" / "export_dashboard_schema.py"
        if importlib.util.find_spec("typer") is not None:
            spec = importlib.util.spec_from_file_location("export_dashboard_schema", script_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            doc = mod.build_openapi_document()
        else:
            proc = subprocess.run(
                [
                    "uv",
                    "run",
                    "--no-project",
                    "--with",
                    "pydantic",
                    "--with",
                    "typer",
                    "python",
                    str(script_path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            doc = json.loads(proc.stdout)
        self.assertEqual(doc["openapi"], "3.1.0")
        schemas = doc["components"]["schemas"]
        for name in (
            "DashboardSnapshot",
            "ClusterResponse",
            "TopologyGraph",
            "ShardsResponse",
            "OpsRecentResponse",
            "SessionsResponse",
        ):
            self.assertIn(name, schemas)


if __name__ == "__main__":
    unittest.main()
