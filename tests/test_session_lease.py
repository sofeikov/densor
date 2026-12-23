"""Tests for controller session-lease heartbeat GC and crash reaping."""

from __future__ import annotations

import gc
import itertools
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import unittest
from collections.abc import Callable
from typing import Any

import torch

import densor
from densor.client import ClusterClient, WorkerClient
from densor.dashboard.state import DashboardState
from densor.enums import SESSION_COMMANDS, Backend, RpcCommand
from densor.judge.cluster import LocalCluster
from densor.runtime.core import _first_shard_id
from densor.worker import DensorWorker, _serve_client


def _start_worker(
    name: str,
    device: torch.device,
    *,
    default_lease_ttl_s: float = 15.0,
    reap_interval_s: float = 0.05,
) -> tuple[DensorWorker, socket.socket, int, threading.Thread, threading.Event]:
    """Start an in-process worker with custom lease reaper settings."""
    worker = DensorWorker(
        name=name,
        device=device,
        default_lease_ttl_s=default_lease_ttl_s,
        reap_interval_s=reap_interval_s,
    )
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


def _stop_worker(
    worker: DensorWorker,
    srv: socket.socket,
    thread: threading.Thread,
    stop_evt: threading.Event,
) -> None:
    """Stop an in-process worker thread and close its server socket."""
    stop_evt.set()
    worker.close()
    srv.close()
    thread.join(timeout=1.0)


def _reset_runtime_cluster() -> None:
    """Tear down any active global ``densor.RUNTIME`` cluster connection."""
    gc.collect()
    densor.RUNTIME.sweep_freed()
    if densor.RUNTIME._cluster is not None:
        densor.RUNTIME._cluster.unregister_session()
        densor.RUNTIME._cluster.close()
        densor.RUNTIME._cluster = None
    densor.RUNTIME._storages.clear()
    densor.RUNTIME._endpoints = None


def _cleanup_proc(proc: subprocess.Popen[str]) -> None:
    """Terminate and close pipes on a test controller subprocess."""
    if proc.poll() is None:
        proc.kill()
        proc.wait(timeout=2.0)
    if proc.stdout is not None:
        proc.stdout.close()
    if proc.stderr is not None:
        proc.stderr.close()


def _spawn_controller(
    endpoints: list[dict[str, Any]],
    script: str,
    *,
    lease_ttl_s: float,
    ephemeral: bool = False,
) -> tuple[subprocess.Popen[str], dict[str, Any]]:
    """Launch an isolated controller subprocess and wait for its ready JSON line."""
    env = os.environ.copy()
    env["DENSOR_WORKERS"] = json.dumps(endpoints)
    env["DENSOR_LEASE_TTL_S"] = str(lease_ttl_s)
    env["DENSOR_EPHEMERAL_SESSION"] = "1" if ephemeral else "0"
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    ready_line = proc.stdout.readline()
    if not ready_line:
        stderr = proc.stderr.read() if proc.stderr else ""
        proc.kill()
        proc.wait(timeout=2)
        raise AssertionError(f"Controller subprocess exited early (rc={proc.returncode}): {stderr}")
    return proc, json.loads(ready_line)


def _wait_for_condition(
    predicate: Callable[[], bool],
    *,
    timeout_s: float,
    poll_interval_s: float = 0.02,
) -> tuple[bool, float]:
    """Poll ``predicate`` until it returns ``True`` or ``timeout_s`` elapses.

    Args:
        predicate: Zero-argument callable returning ``True`` when the target state is reached.
        timeout_s: Maximum wall-clock seconds to wait before giving up.
        poll_interval_s: Sleep duration between consecutive polls.

    Returns:
        A ``(matched, elapsed_s)`` tuple indicating whether ``predicate`` succeeded
        and the elapsed monotonic time in seconds.
    """
    start = time.monotonic()
    deadline = start + timeout_s
    while True:
        if predicate():
            return True, time.monotonic() - start
        now = time.monotonic()
        if now >= deadline:
            return False, now - start
        time.sleep(min(poll_interval_s, deadline - now))


class SessionLeaseTests(unittest.TestCase):
    """Tests for session registration, heartbeats, crash reaping, and unregister."""

    def setUp(self) -> None:
        """Initialize per-test lists for dynamically spawned workers and clients."""
        self._workers: list[DensorWorker] = []
        self._servers: list[socket.socket] = []
        self._threads: list[threading.Thread] = []
        self._stop_evts: list[threading.Event] = []
        self._clients: list[WorkerClient] = []
        self.endpoints: list[dict[str, Any]] = []

    def tearDown(self) -> None:
        """Close runtime clusters, test clients, and all local test workers."""
        _reset_runtime_cluster()
        for c in self._clients:
            c.close()
        for w, srv, thr, stop_evt in zip(
            self._workers, self._servers, self._threads, self._stop_evts, strict=True
        ):
            _stop_worker(w, srv, thr, stop_evt)

    def _add_worker(
        self,
        name: str,
        device_str: Backend | str = Backend.CPU,
        *,
        default_lease_ttl_s: float = 15.0,
        reap_interval_s: float = 0.05,
    ) -> tuple[DensorWorker, dict[str, Any]]:
        """Spawn a worker listening on loopback and register it with the test case."""
        w, srv, port, thr, stop_evt = _start_worker(
            name,
            torch.device(device_str),
            default_lease_ttl_s=default_lease_ttl_s,
            reap_interval_s=reap_interval_s,
        )
        ep = {"name": name, "host": "127.0.0.1", "port": port}
        self._workers.append(w)
        self._servers.append(srv)
        self._threads.append(thr)
        self._stop_evts.append(stop_evt)
        self.endpoints.append(ep)
        return w, ep

    def _poll_client(self, ep: dict[str, Any]) -> WorkerClient:
        """Open and track a polling ``WorkerClient`` for assertions."""
        c = WorkerClient(ep["host"], ep["port"], name=ep["name"], timeout=5.0)
        self._clients.append(c)
        return c

    def test_sigkill_controller_reaps_orphaned_shards_within_lease_ttl(self) -> None:
        """Verify SIGKILL'd controller shards are reaped once the lease expires."""
        _, ep0 = self._add_worker("cpu-0", default_lease_ttl_s=0.6, reap_interval_s=0.03)
        _, ep1 = self._add_worker("cpu-1", default_lease_ttl_s=0.6, reap_interval_s=0.03)
        c0 = self._poll_client(ep0)
        c1 = self._poll_client(ep1)

        child_script = """
import json, os, time, torch, densor
a = torch.randn(32, 16, device="densor:0")
b = torch.randn(32, 16, device="densor:0")
w = torch.randn(16, 8, device="densor:0")
c = (a.relu() + b) @ w
dup = torch.empty((32, 8), device="densor:0")
dup.copy_(c)
densor.synchronize()
print(json.dumps({"session_id": densor.RUNTIME.session_id, "pid": os.getpid()}), flush=True)
time.sleep(60)
"""
        proc, ready = _spawn_controller(self.endpoints, child_script, lease_ttl_s=0.6)
        sess_id = ready["session_id"]
        try:
            for client in (c0, c1):
                info = client.info()
                self.assertEqual(info["session_count"], 1)
                self.assertGreater(info["num_shards"], 0)
                self.assertIn(sess_id, info["session_bytes"])
                self.assertGreater(info["session_bytes"][sess_id], 0)
                ls_resp, _ = client.call({"cmd": RpcCommand.LIST_SHARDS})
                for sh in ls_resp["shards"]:
                    self.assertEqual(sh["session_id"], sess_id)
                    self.assertEqual(sh["owner_pid"], ready["pid"])

            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5.0)

            def _is_reaped() -> bool:
                i0_cur = c0.info()
                i1_cur = c1.info()
                return (
                    i0_cur["num_shards"] == 0
                    and i1_cur["num_shards"] == 0
                    and i0_cur["session_count"] == 0
                    and i1_cur["session_count"] == 0
                )

            reaped, elapsed = _wait_for_condition(_is_reaped, timeout_s=5.0, poll_interval_s=0.02)
            self.assertTrue(reaped, f"Orphaned shards were not reaped within 5.0 s (elapsed={elapsed:.3f} s)")

            i0 = c0.info()
            i1 = c1.info()
            self.assertEqual(i0["num_shards"], 0)
            self.assertEqual(i1["num_shards"], 0)
            self.assertEqual(i0["shard_bytes"], 0)
            self.assertEqual(i1["shard_bytes"], 0)
            self.assertEqual(i0["session_count"], 0)
            self.assertEqual(i1["session_count"], 0)
            self.assertGreaterEqual(i0["reaped_sessions"], 1)
            self.assertGreaterEqual(i1["reaped_sessions"], 1)
            self.assertLessEqual(elapsed, 5.0)
        finally:
            _cleanup_proc(proc)

    def test_active_controller_heartbeat_keeps_shards_alive_past_ttl(self) -> None:
        """Verify active heartbeats keep controller shards alive beyond the lease TTL."""
        w0, ep0 = self._add_worker("cpu-0", reap_interval_s=0.03)
        w1, ep1 = self._add_worker("cpu-1", reap_interval_s=0.03)
        c0 = self._poll_client(ep0)
        c1 = self._poll_client(ep1)

        densor.connect(self.endpoints, lease_ttl_s=0.4, heartbeat_interval_s=0.1)
        x = torch.arange(64, dtype=torch.float32, device="densor:0").reshape(16, 4)
        densor.synchronize()

        time.sleep(0.75)

        i0 = c0.info()
        i1 = c1.info()
        self.assertEqual(i0["session_count"], 1)
        self.assertEqual(i1["session_count"], 1)
        self.assertEqual(i0["num_shards"], 1)
        self.assertEqual(i1["num_shards"], 1)
        self.assertEqual(w0.reaped_sessions, 0)
        self.assertEqual(w1.reaped_sessions, 0)
        torch.testing.assert_close(x.cpu(), torch.arange(64, dtype=torch.float32).reshape(16, 4))

    def test_ephemeral_session_reaps_immediately_on_sigkill(self) -> None:
        """Verify ephemeral sessions reap immediately when their TCP connection drops."""
        _, ep0 = self._add_worker("cpu-0", default_lease_ttl_s=60.0, reap_interval_s=0.5)
        _, ep1 = self._add_worker("cpu-1", default_lease_ttl_s=60.0, reap_interval_s=0.5)
        c0 = self._poll_client(ep0)
        c1 = self._poll_client(ep1)

        child_script = """
import json, os, time, torch, densor
x = torch.ones((16, 8), device="densor:0")
densor.synchronize()
print(json.dumps({"session_id": densor.RUNTIME.session_id, "ephemeral": densor.RUNTIME.ephemeral}), flush=True)
time.sleep(60)
"""
        proc, ready = _spawn_controller(self.endpoints, child_script, lease_ttl_s=60.0, ephemeral=True)
        self.assertTrue(ready["ephemeral"])
        try:
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5.0)

            def _is_reaped() -> bool:
                i0_cur = c0.info()
                i1_cur = c1.info()
                return (
                    i0_cur["num_shards"] == 0
                    and i1_cur["num_shards"] == 0
                    and i0_cur["session_count"] == 0
                    and i1_cur["session_count"] == 0
                )

            reaped, elapsed = _wait_for_condition(_is_reaped, timeout_s=5.0, poll_interval_s=0.02)
            self.assertTrue(reaped, f"Ephemeral session was not reaped within 5.0 s (elapsed={elapsed:.3f} s)")

            self.assertEqual(c0.info()["num_shards"], 0)
            self.assertEqual(c1.info()["num_shards"], 0)
            self.assertEqual(c0.info()["session_count"], 0)
            self.assertEqual(c1.info()["session_count"], 0)
            self.assertLess(elapsed, 5.0)
        finally:
            _cleanup_proc(proc)

    def test_multi_session_isolation_preserves_live_controller_shards(self) -> None:
        """Verify reaping one dead session preserves shards belonging to live sessions."""
        _, ep0 = self._add_worker("cpu-0", reap_interval_s=0.03)
        _, ep1 = self._add_worker("cpu-1", reap_interval_s=0.03)
        c0 = self._poll_client(ep0)
        c1 = self._poll_client(ep1)

        densor.connect(self.endpoints, lease_ttl_s=5.0, heartbeat_interval_s=0.2)
        expected = torch.arange(32, dtype=torch.float32).reshape(8, 4) + 10.0
        live_t = expected.to("densor:0")
        densor.synchronize()

        child_script = """
import json, time, torch, densor
dead_t = torch.zeros((16, 8), device="densor:0")
densor.synchronize()
print(json.dumps({"session_id": densor.RUNTIME.session_id}), flush=True)
time.sleep(60)
"""
        proc, ready = _spawn_controller(self.endpoints, child_script, lease_ttl_s=0.5)
        dead_sess = ready["session_id"]
        try:
            self.assertEqual(c0.info()["session_count"], 2)
            self.assertEqual(c1.info()["session_count"], 2)

            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5.0)

            def _dead_session_reaped() -> bool:
                i0_cur = c0.info()
                i1_cur = c1.info()
                return i0_cur["session_count"] == 1 and i1_cur["session_count"] == 1

            reaped, elapsed = _wait_for_condition(_dead_session_reaped, timeout_s=5.0, poll_interval_s=0.02)
            self.assertTrue(reaped, f"Dead session was not reaped within 5.0 s (elapsed={elapsed:.3f} s)")

            i0 = c0.info()
            i1 = c1.info()
            self.assertEqual(i0["session_count"], 1)
            self.assertEqual(i1["session_count"], 1)
            self.assertNotIn(dead_sess, i0["session_bytes"])
            self.assertIn(densor.RUNTIME.session_id, i0["session_bytes"])
            torch.testing.assert_close(live_t.cpu(), expected)
        finally:
            _cleanup_proc(proc)

    def test_all_shard_creating_ops_tagged_with_session_id(self) -> None:
        """Verify all shard-creating ops attach controller ``session_id`` and ``owner_pid`` metadata."""
        w0, _ = self._add_worker("cpu-0", reap_interval_s=0.5)
        w1, _ = self._add_worker("cpu-1", reap_interval_s=0.5)
        densor.connect(self.endpoints, lease_ttl_s=5.0)

        a = torch.empty((8, 4), device="densor:0")
        a.fill_(2.0)
        b = torch.ones((8, 4), dtype=torch.float32).to("densor:0")
        u = a.relu()
        u_cast = u.to(dtype=torch.float16)
        bin_t = u + b
        scalar = torch.tensor(3.0, device="densor:0")
        bin_s = bin_t * scalar
        wt = torch.ones((4, 2), device="densor:0")
        mm_out = bin_s @ wt
        cp = torch.empty((8, 2), device="densor:0")
        cp.copy_(mm_out)
        densor.synchronize()

        expected_sid = densor.RUNTIME.session_id
        expected_pid = os.getpid()
        for w in (w0, w1):
            with w.lock:
                self.assertGreater(len(w.shards), 0)
                for sid in w.shards:
                    meta = w.shard_meta.get(sid, {})
                    self.assertEqual(meta.get("session_id"), expected_sid)
                    self.assertEqual(meta.get("owner_pid"), expected_pid)

        del a, b, u, u_cast, bin_t, scalar, bin_s, wt, mm_out, cp

    def test_graceful_unregister_legacy_worker_and_dashboard_sessions(self) -> None:
        """Verify graceful unregister, dashboard session listing, and legacy-worker fallback."""
        _, ep0 = self._add_worker("cpu-0", reap_interval_s=0.5)
        c0 = self._poll_client(ep0)

        # Graceful unregister frees all shards immediately
        cc = ClusterClient(
            [ep0],
            session_id="manual-sess-1",
            lease_ttl_s=30.0,
            owner_pid=os.getpid(),
            hostname="test-host",
        )
        try:
            cc.call_rpc(
                [
                    (
                        0,
                        {
                            "cmd": RpcCommand.ALLOC_EMPTY,
                            "shard_id": 777,
                            "shape": [8, 4],
                            "dtype": "float32",
                            "session_id": "manual-sess-1",
                            "owner_pid": os.getpid(),
                        },
                        b"",
                    )
                ]
            )
            info_before = c0.info()
            self.assertEqual(info_before["session_count"], 1)
            self.assertEqual(info_before["num_shards"], 1)
            self.assertEqual(info_before["session_bytes"]["manual-sess-1"], 8 * 4 * 4)

            cc.unregister_session()
            info_after = c0.info()
            self.assertEqual(info_after["session_count"], 0)
            self.assertEqual(info_after["num_shards"], 0)
        finally:
            cc.close()

        # Dashboard /api/sessions surfaces lease_ttl_s and ephemeral metadata
        densor.connect([ep0], lease_ttl_s=12.5, ephemeral=False)
        dash = DashboardState(runtime=densor.RUNTIME, endpoints=[ep0])
        try:
            sessions_resp = dash.get_sessions()
            local = next(s for s in sessions_resp["sessions"] if s["is_local"])
            self.assertEqual(local["lease_ttl_s"], 12.5)
            self.assertFalse(local["ephemeral"])
            self.assertIsNotNone(local["expires_in_s"])
        finally:
            dash.close()

        # Legacy worker lacking REGISTER_SESSION / HEARTBEAT degrades gracefully
        legacy_w, legacy_ep = self._add_worker("legacy-cpu", reap_interval_s=0.5)
        orig_handle = legacy_w.handle

        def _legacy_handle(req: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
            if req["cmd"] in SESSION_COMMANDS:
                raise ValueError(f"Unknown RPC command: {req['cmd']}")
            return orig_handle(req, payload)

        legacy_w.handle = _legacy_handle  # type: ignore[method-assign]
        legacy_cc = ClusterClient([legacy_ep], session_id="legacy-sess", lease_ttl_s=5.0)
        try:
            self.assertEqual(legacy_cc.heartbeat(), 0)
            resp, _ = legacy_cc.workers[0].call({"cmd": RpcCommand.PING})
            self.assertTrue(resp["ok"])
        finally:
            legacy_cc.close()

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS backend required")
    def test_mps_1gib_sigkill_releases_vram_within_lease_ttl(self) -> None:
        """Verify MPS worker frees 1 GiB VRAM allocation within lease TTL after controller SIGKILL."""
        _, ep_mps = self._add_worker("mps-0", device_str=Backend.MPS, default_lease_ttl_s=0.6, reap_interval_s=0.03)
        c_mps = self._poll_client(ep_mps)

        child_script = """
import json, time, torch, densor
x = torch.empty((16384, 16384), dtype=torch.float32, device="densor:0")
x.zero_()
densor.synchronize()
print(json.dumps({"session_id": densor.RUNTIME.session_id}), flush=True)
time.sleep(60)
"""
        proc, _ = _spawn_controller([ep_mps], child_script, lease_ttl_s=0.6)
        try:
            info_live = c_mps.info()
            self.assertEqual(info_live["num_shards"], 1)
            self.assertEqual(info_live["shard_bytes"], 1024 * 1024 * 1024)
            self.assertGreaterEqual(info_live["torch_allocated"], 1024 * 1024 * 1024)

            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5.0)

            def _vram_released() -> bool:
                cur_info = c_mps.info()
                return cur_info["num_shards"] == 0 and cur_info["torch_allocated"] == 0

            reaped, elapsed = _wait_for_condition(_vram_released, timeout_s=5.0, poll_interval_s=0.02)
            self.assertTrue(reaped, f"MPS 1 GiB allocation was not released within 5.0 s (elapsed={elapsed:.3f} s)")

            cur = c_mps.info()
            self.assertEqual(cur["num_shards"], 0)
            self.assertEqual(cur["shard_bytes"], 0)
            self.assertEqual(cur["torch_allocated"], 0)
            self.assertEqual(cur["session_count"], 0)
            self.assertLessEqual(elapsed, 5.0)
        finally:
            _cleanup_proc(proc)


_OTHER_CONTROLLER: str = """
import sys, torch, densor
x = torch.full((1000,), 2.0).to("densor:0")
x.sum().cpu()
print("ready", flush=True)
sys.stdin.readline()
print(x.cpu().unique().tolist(), flush=True)
"""


class SeveralControllersTests(unittest.TestCase):
    """Two programs use the same worker at the same time."""

    def test_each_controller_keeps_its_own_data(self) -> None:
        """A new program does not overwrite the shards of a running one."""
        with LocalCluster(num_workers=1, device=Backend.CPU) as cluster:
            # The other program is new, so this one also starts with new IDs.
            densor.RUNTIME._shard_counter = itertools.count(_first_shard_id())
            mine = torch.full((1000,), 1.0).to("densor:0")
            mine.sum().cpu()
            end = cluster.endpoints[0]
            other = subprocess.Popen(
                [sys.executable, "-c", _OTHER_CONTROLLER],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env={**os.environ, "DENSOR_WORKERS": f"{end['name']}={end['host']}:{end['port']}"},
            )
            assert other.stdout is not None
            self.assertEqual(other.stdout.readline().strip(), "ready")
            self.assertEqual(mine.cpu().unique().tolist(), [1.0])
            found, errors = other.communicate("\n", timeout=30)
            self.assertEqual(found.strip(), "[2.0]", errors[-500:])

    def test_ids_are_exact_in_javascript(self) -> None:
        """The dashboard reads the IDs as numbers of JavaScript, which are exact up to 2**53."""
        starts = {_first_shard_id() for _ in range(50)}
        self.assertEqual(len(starts), 50)
        self.assertTrue(all(1 <= start <= 1 << 52 for start in starts))


if __name__ == "__main__":
    unittest.main()
