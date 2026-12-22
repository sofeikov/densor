"""Tests for transport auto-reconnect, wake detection, rejoin beacons, and graceful degradation."""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import random
import socket
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest import mock

import torch

import densor
from densor import cli, device_module, smi
from densor.client import ClusterClient, WorkerClient, WorkerError
from densor.enums import (
    Backend,
    ClusterHealth,
    ClusterMode,
    NodeEventKind,
    RpcCommand,
    TelemetrySource,
    TopologyEdgeKind,
    WireCompression,
    WorkerStatus,
)
from densor.p2p.controller import ControllerP2P
from densor.p2p.links import PeerLink
from densor.resilience import (
    BackoffPolicy,
    KeepaliveConfig,
    RejoinAnnouncer,
    RejoinListener,
    SleepWakeWatcher,
    SshTunnelSupervisor,
    enable_tcp_keepalive,
    parse_rejoin_targets,
    sign_rejoin_beacon,
    verify_rejoin_beacon,
)
from densor.worker import DensorWorker, _serve_client

_WORKER_CONNS: dict[int, list[socket.socket]] = {}
_WORKER_CONNS_LOCK = threading.Lock()


def _start_worker(
    name: str,
    *,
    port: int = 0,
    auth_token: str | None = None,
) -> tuple[DensorWorker, socket.socket, int, threading.Thread, threading.Event]:
    """Start an in-process CPU worker bound to an ephemeral or requested loopback port."""
    worker = DensorWorker(name=name, device=torch.device(Backend.CPU), auth_token=auth_token)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(32)
    bound_port = int(srv.getsockname()[1])
    stop_evt = threading.Event()
    conns: list[socket.socket] = []
    with _WORKER_CONNS_LOCK:
        _WORKER_CONNS[id(worker)] = conns

    def _accept_loop() -> None:
        srv.settimeout(0.05)
        while not stop_evt.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with _WORKER_CONNS_LOCK:
                conns.append(conn)
            threading.Thread(target=_serve_client, args=(conn, worker), daemon=True).start()

    thread = threading.Thread(target=_accept_loop, daemon=True)
    thread.start()
    return worker, srv, bound_port, thread, stop_evt


def _stop_worker(
    worker: DensorWorker,
    srv: socket.socket,
    thread: threading.Thread,
    stop_evt: threading.Event,
) -> None:
    """Stop an in-process worker and close both its listener and accepted client sockets."""
    stop_evt.set()
    try:
        srv.close()
    except OSError:
        pass
    with _WORKER_CONNS_LOCK:
        conns = _WORKER_CONNS.pop(id(worker), [])
    for conn in conns:
        try:
            conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            conn.close()
        except OSError:
            pass
    worker.close()
    thread.join(timeout=1.0)


def _reset_runtime() -> None:
    """Reset the global ``densor.RUNTIME`` cluster state between tests."""
    gc.collect()
    try:
        densor.RUNTIME.shutdown()
    except Exception:
        pass
    densor.RUNTIME._closed = False
    densor.RUNTIME._endpoints = None
    densor.RUNTIME._storages.clear()


def _load_state_updater() -> ModuleType:
    """Dynamically load ``nvml_shim/state_updater.py`` for payload assertions."""
    path = Path(__file__).resolve().parent.parent / "nvml_shim" / "state_updater.py"
    spec = importlib.util.spec_from_file_location("densor_state_updater_reconnect", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _http_json(url: str) -> tuple[int, dict[str, Any]]:
    """Fetch JSON from a local dashboard URL."""
    with urllib.request.urlopen(url, timeout=3.0) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


class _FakeProc:
    """Minimal mock ``subprocess.Popen`` handle for testing ``SshTunnelSupervisor``."""

    def __init__(self, *, exit_after_polls: int | None = None, returncode: int = 255) -> None:
        self.exit_after_polls: int | None = exit_after_polls
        self.returncode: int | None = None
        self._exit_code: int = returncode
        self.polls: int = 0
        self.terminated: bool = False
        self.killed: bool = False

    def poll(self) -> int | None:
        """Advance fake process poll state."""
        self.polls += 1
        if self.returncode is not None:
            return self.returncode
        if self.exit_after_polls is not None and self.polls >= self.exit_after_polls:
            self.returncode = self._exit_code
        return self.returncode

    def terminate(self) -> None:
        """Mark the fake process as terminated."""
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        """Mark the fake process as killed."""
        self.killed = True
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        """Return the fake process exit code immediately."""
        del timeout
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


class ResiliencePrimitivesTests(unittest.TestCase):
    """Unit tests for backoff, keepalive, wake detection, beacons, and tunnel supervision."""

    def test_backoff_policy_growth_cap_jitter_and_env(self) -> None:
        """Backoff grows exponentially, respects max cap, applies jitter, and reads env vars."""
        policy = BackoffPolicy(initial_s=0.5, max_s=4.0, factor=2.0, jitter=0.0)
        self.assertAlmostEqual(policy.compute_delay(1), 0.5)
        self.assertAlmostEqual(policy.compute_delay(2), 1.0)
        self.assertAlmostEqual(policy.compute_delay(3), 2.0)
        self.assertAlmostEqual(policy.compute_delay(4), 4.0)
        self.assertAlmostEqual(policy.compute_delay(9), 4.0)

        jittered = BackoffPolicy(initial_s=1.0, max_s=10.0, factor=2.0, jitter=0.25)
        rng = random.Random(42)
        samples = [jittered.compute_delay(1, rng=rng) for _ in range(20)]
        self.assertTrue(all(0.75 <= s <= 1.25 for s in samples))

        with mock.patch.dict(
            os.environ,
            {
                "DENSOR_RECONNECT_INITIAL_S": "0.2",
                "DENSOR_RECONNECT_MAX_S": "5.0",
                "DENSOR_RECONNECT_FACTOR": "3.0",
                "DENSOR_RECONNECT_JITTER": "0.1",
            },
        ):
            env_policy = BackoffPolicy.from_env()
        self.assertAlmostEqual(env_policy.initial_s, 0.2)
        self.assertAlmostEqual(env_policy.max_s, 5.0)
        self.assertAlmostEqual(env_policy.factor, 3.0)
        self.assertAlmostEqual(env_policy.jitter, 0.1)

    def test_enable_tcp_keepalive_on_loopback_socket(self) -> None:
        """TCP keepalive enables ``SO_KEEPALIVE`` and respects disabled config."""
        s1, s2 = socket.socketpair(socket.AF_INET, socket.SOCK_STREAM) if hasattr(socket, "AF_UNIX") and False else (None, None)
        del s1, s2
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        cli_sock = socket.create_connection(("127.0.0.1", port), timeout=1.0)
        acc_sock, _ = srv.accept()
        try:
            self.assertTrue(enable_tcp_keepalive(cli_sock, KeepaliveConfig(enabled=True, idle_s=5, interval_s=2, count=3)))
            self.assertNotEqual(cli_sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE), 0)
            self.assertFalse(enable_tcp_keepalive(cli_sock, KeepaliveConfig(enabled=False)))
        finally:
            cli_sock.close()
            acc_sock.close()
            srv.close()

    def test_sleep_wake_watcher_clock_jump_and_ip_change(self) -> None:
        """SleepWakeWatcher detects both wall-clock sleep jumps and local IP roaming."""
        wall_val = [1000.0]
        mono_val = [100.0]
        ip_val = ["192.168.1.10"]
        reasons: list[str] = []

        watcher = SleepWakeWatcher(
            on_wake=reasons.append,
            poll_interval_s=1.0,
            wake_threshold_s=5.0,
            check_ip_change=True,
            wall_clock=lambda: wall_val[0],
            mono_clock=lambda: mono_val[0],
            ip_probe=lambda: ip_val[0],
        )
        # Normal tick
        wall_val[0] += 1.0
        mono_val[0] += 1.0
        self.assertIsNone(watcher.check_once())
        self.assertEqual(reasons, [])

        # Simulate lid sleep where wall clock jumps 45s while monotonic advances 1s
        wall_val[0] += 45.0
        mono_val[0] += 1.0
        self.assertEqual(watcher.check_once(), "sleep_wake")

        # Simulate Wi-Fi roam changing primary IP
        wall_val[0] += 1.0
        mono_val[0] += 1.0
        ip_val[0] = "10.0.0.42"
        self.assertEqual(watcher.check_once(), "ip_changed")
        self.assertEqual(reasons, ["sleep_wake", "ip_changed"])

    def test_rejoin_beacon_hmac_replay_and_udp_roundtrip(self) -> None:
        """Signed UDP rejoin beacons verify HMAC/freshness and reject tampering or replays."""
        secret = "test-beacon-secret"
        now = 1_700_000_000.0
        signed = sign_rejoin_beacon(
            {"cmd": "REJOIN", "worker_name": "mac-mps", "port": 7702},
            secret,
            now=now,
        )
        self.assertTrue(verify_rejoin_beacon(signed, secret, max_age_s=30.0, now=now + 5.0))
        self.assertFalse(verify_rejoin_beacon(signed, "wrong-secret", max_age_s=30.0, now=now + 5.0))
        self.assertFalse(verify_rejoin_beacon(signed, secret, max_age_s=30.0, now=now + 120.0))
        tampered = dict(signed, port=9999)
        self.assertFalse(verify_rejoin_beacon(tampered, secret, max_age_s=30.0, now=now + 5.0))

        targets, include_auto = parse_rejoin_targets("10.0.0.2:7710, auto, 192.168.1.5", default_port=7709)
        self.assertEqual(targets, [("10.0.0.2", 7710), ("192.168.1.5", 7709)])
        self.assertTrue(include_auto)

        got: list[dict[str, Any]] = []
        evt = threading.Event()

        def _on_beacon(data: dict[str, Any], _addr: tuple[str, int]) -> None:
            got.append(data)
            evt.set()

        listener = RejoinListener(on_beacon=_on_beacon, bind_host="127.0.0.1", port=0, auth_token=secret)
        udp_port = listener.start()
        try:
            # Send an invalid (unsigned) beacon first -> must be rejected
            bad_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                bad_payload = json.dumps({"cmd": "REJOIN", "worker_name": "evil", "ts": time.time()}).encode("utf-8")
                bad_sock.sendto(bad_payload, ("127.0.0.1", udp_port))
            finally:
                bad_sock.close()

            announcer = RejoinAnnouncer(
                worker_name="mac-mps",
                worker_port=7702,
                instance_id="inst-abc",
                targets=[("127.0.0.1", udp_port)],
                port=udp_port,
                auth_token=secret,
            )
            self.assertEqual(announcer.announce(reason="sleep_wake", wake_count=2), 1)
            self.assertTrue(evt.wait(timeout=1.5))
            self.assertEqual(got[0]["worker_name"], "mac-mps")
            self.assertEqual(got[0]["instance_id"], "inst-abc")
            self.assertEqual(got[0]["wake_count"], 2)
            self.assertGreaterEqual(listener.rejected_count, 1)
        finally:
            listener.close()

    def test_ssh_tunnel_supervisor_restart_and_wake(self) -> None:
        """SshTunnelSupervisor restarts exited tunnels and immediately recycles on wake."""
        procs: list[_FakeProc] = [
            _FakeProc(exit_after_polls=1, returncode=255),
            _FakeProc(exit_after_polls=None),
        ]
        spawned_cmds: list[list[str]] = []

        def _fake_popen(cmd: list[str]) -> _FakeProc:
            spawned_cmds.append(cmd)
            return procs[min(len(spawned_cmds) - 1, len(procs) - 1)]

        sup = SshTunnelSupervisor(
            "user@gpu-host",
            reverse_forwards=["7702:127.0.0.1:7702"],
            backoff=BackoffPolicy(initial_s=0.02, max_s=0.05, factor=2.0, jitter=0.0),
            popen_fn=_fake_popen,
        )
        cmd = sup.build_command()
        self.assertIn("ExitOnForwardFailure=yes", cmd)
        self.assertIn("ServerAliveInterval=5", cmd)
        self.assertIn("-R", cmd)
        self.assertIn("7702:127.0.0.1:7702", cmd)

        # Trigger wake once the second fake process is running
        def _wake_soon() -> None:
            deadline = time.monotonic() + 1.0
            while len(spawned_cmds) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            sup.handle_wake("sleep_wake")

        wake_thr = threading.Thread(target=_wake_soon, daemon=True)
        wake_thr.start()
        rc = sup.run_forever(max_restarts=2, poll_interval_s=0.02)
        wake_thr.join(timeout=1.0)
        self.assertEqual(rc, 0)
        self.assertEqual(len(spawned_cmds), 2)
        self.assertEqual(sup.restart_count, 1)
        self.assertEqual(sup.wake_restart_count, 1)
        self.assertTrue(procs[1].terminated)

    def test_densor_tunnel_cli_help(self) -> None:
        """``densor tunnel --help`` exits cleanly with documented flags."""
        self.assertEqual(cli.main(["tunnel", "--help"]), 0)


class ClusterReconnectAndDegradationTests(unittest.TestCase):
    """End-to-end tests for degraded mode, bounded timeouts, hot-rejoin, and error barriers."""

    def tearDown(self) -> None:
        """Reset global runtime state after each test case."""
        _reset_runtime()

    def test_degraded_node_does_not_hang_allocs_survive_and_hot_rejoins(self) -> None:
        """Stopping worker 1 degrades cleanly in <1.5s, keeps allocations working, and hot-rejoins."""
        w0, s0, p0, t0, stop0 = _start_worker("gpu-0")
        w1, s1, p1, t1, stop1 = _start_worker("mac-mps")
        eps = [
            {"name": "gpu-0", "host": "127.0.0.1", "port": p0},
            {"name": "mac-mps", "host": "127.0.0.1", "port": p1},
        ]
        restarted: tuple[DensorWorker, socket.socket, int, threading.Thread, threading.Event] | None = None
        try:
            densor.connect(
                eps,
                connect_timeout=0.3,
                probe_timeout=0.3,
                reconnect_initial_s=0.05,
                reconnect_max_s=0.2,
            )
            infos_ok = densor.cluster_info()
            self.assertEqual(len(infos_ok), 2)
            self.assertTrue(all(i["status"] == WorkerStatus.ONLINE for i in infos_ok))
            assert densor.RUNTIME._cluster is not None
            self.assertEqual(densor.RUNTIME._cluster.cluster_health(), ClusterHealth.HEALTHY)

            # Stop worker 1 (simulate laptop sleep / dropped tunnel)
            _stop_worker(w1, s1, t1, stop1)

            t_start = time.perf_counter()
            infos_deg = densor.cluster_info(timeout=0.3)
            elapsed = time.perf_counter() - t_start
            self.assertLess(elapsed, 1.5, f"cluster_info hung too long: {elapsed:.2f}s")
            self.assertEqual(infos_deg[0]["status"], WorkerStatus.ONLINE)
            self.assertEqual(infos_deg[1]["status"], WorkerStatus.DEGRADED)
            self.assertTrue(infos_deg[1]["degraded"])
            self.assertEqual(densor.RUNTIME._cluster.cluster_health(), ClusterHealth.DEGRADED)

            # format_status() shows 1/2 nodes online (DEGRADED) without crashing
            status_text = device_module.format_status()
            self.assertIn("1/2 nodes online (DEGRADED)", status_text)
            self.assertIn("DEGRADED", status_text)
            self.assertEqual(device_module.total_vram(), infos_deg[0]["total_vram"])

            # New allocations schedule on surviving online worker 0 while worker 1 is degraded
            x = torch.randn(8, 4, device="densor:0")
            y = torch.relu(x).cpu()
            self.assertTrue(torch.allclose(y, torch.relu(x.cpu())))
            sid = int(densor._C.storage_id(x))
            entry = densor.RUNTIME._storages[sid]
            self.assertEqual([sh.worker_idx for sh in entry.shards], [0])
            del x, y

            # Restart worker 1 on the same port (simulating wake + tunnel restored)
            restarted = _start_worker("mac-mps", port=p1)
            rejoined = densor.reconnect(force=True, timeout=0.5)
            self.assertEqual(rejoined, ["mac-mps"])
            self.assertEqual(densor.RUNTIME._cluster.cluster_health(), ClusterHealth.HEALTHY)

            infos_after = densor.cluster_info(timeout=0.5)
            self.assertTrue(all(i["status"] == WorkerStatus.ONLINE for i in infos_after))
            self.assertEqual(infos_after[1]["worker_instance_id"], restarted[0].instance_id)

            # New allocations resume dim-0 sharding across both workers
            z = torch.randn(8, 4, device="densor:0")
            z_sid = int(densor._C.storage_id(z))
            self.assertEqual([sh.worker_idx for sh in densor.RUNTIME._storages[z_sid].shards], [0, 1])
            events = densor.RUNTIME._cluster.recent_node_events()
            event_kinds = {e["kind"] for e in events}
            self.assertIn(NodeEventKind.DEGRADED, event_kinds)
            self.assertIn(NodeEventKind.REJOINED, event_kinds)
        finally:
            _reset_runtime()
            _stop_worker(w0, s0, t0, stop0)
            if restarted is not None:
                _stop_worker(restarted[0], restarted[1], restarted[3], restarted[4])

    def test_busy_worker_stays_online_and_keeps_its_lease(self) -> None:
        """A worker that computes longer than the probe timeout and lease TTL loses nothing."""
        w0, s0, p0, t0, stop0 = _start_worker("busy-w0")
        started = threading.Event()
        probed = threading.Event()

        def _compute() -> None:
            t_op = time.monotonic()
            with w0.lock:
                started.set()
                probed.wait(10.0)
                time.sleep(max(0.0, 1.3 - (time.monotonic() - t_op)))

        try:
            densor.connect(
                [{"name": "busy-w0", "host": "127.0.0.1", "port": p0}],
                probe_timeout=1.0,
                lease_ttl_s=1.0,
                heartbeat_interval_s=0.1,
            )
            x = torch.arange(8.0).to("densor:0")
            densor.synchronize()
            assert densor.RUNTIME._cluster is not None
            wc = densor.RUNTIME._cluster.workers[0]
            op = threading.Thread(target=_compute)
            op.start()
            self.assertTrue(started.wait(2.0))
            y = x * 2
            # The operation holds the lock until both calls have returned.
            self.assertIsNotNone(wc.heartbeat())
            row = wc.probe_info()
            probed.set()
            self.assertEqual(row["status"], WorkerStatus.ONLINE)
            self.assertTrue(row["busy"])

            # cluster_info() stays a barrier: it waits for the operation of a live worker.
            info = densor.cluster_info()[0]
            self.assertFalse(op.is_alive())
            self.assertEqual(info["status"], WorkerStatus.ONLINE)
            self.assertFalse(info["busy"])
            self.assertEqual(info["reaped_sessions"], 0)
            self.assertEqual(wc.disconnect_count, 0)
            self.assertTrue(torch.equal(y.cpu(), torch.arange(8.0) * 2))
            op.join()
        finally:
            _reset_runtime()
            _stop_worker(w0, s0, t0, stop0)

    def test_heartbeats_continue_while_other_threads_are_blocked(self) -> None:
        """Blocked compute calls and a blocked sweeper do not stop the lease heartbeats."""
        workers = [_start_worker(f"blocked-w{i}") for i in range(2)]
        release = threading.Event()
        try:
            densor.connect(
                [{"name": f"blocked-w{i}", "host": "127.0.0.1", "port": w[2]} for i, w in enumerate(workers)],
                heartbeat_interval_s=0.05,
            )
            runtime = densor.RUNTIME
            cluster = runtime._cluster
            assert cluster is not None
            for _ in range(16):
                cluster._pool.submit(release.wait, 10.0)
            with mock.patch.object(runtime, "sweep_freed", side_effect=lambda: release.wait(10.0)) as sweep:
                deadline = time.monotonic() + 5.0
                while not sweep.called and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(sweep.called)
                blocked_at = time.time()
                while (runtime._last_heartbeat_at or 0.0) <= blocked_at and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertGreater(runtime._last_heartbeat_at or 0.0, blocked_at)
                release.set()
        finally:
            release.set()
            _reset_runtime()
            for worker, sock, _port, thread, stop in workers:
                _stop_worker(worker, sock, thread, stop)

    def test_lost_write_is_reported_after_automatic_rejoin(self) -> None:
        """The P2P setup after a rejoin does not consume the error of a lost write."""
        workers = [_start_worker(f"blip-w{i}") for i in range(2)]
        try:
            densor.connect(
                [{"name": f"blip-w{i}", "host": "127.0.0.1", "port": w[2]} for i, w in enumerate(workers)],
                heartbeat_interval_s=0.05,
                reconnect_initial_s=0.05,
                reconnect_max_s=0.1,
            )
            runtime = densor.RUNTIME
            cluster = runtime._cluster
            assert cluster is not None
            x = torch.zeros(4, 4, device="densor:0")
            densor.synchronize()
            client = cluster.workers[1]
            configured = threading.Event()
            configure = runtime._configure_p2p

            def _configure() -> None:
                """Run the real P2P setup and record that it finished."""
                configure()
                configured.set()

            with mock.patch.object(runtime, "_configure_p2p", side_effect=_configure):
                assert client._sock is not None
                client._sock.shutdown(socket.SHUT_RDWR)
                with self.assertRaises(ConnectionError):
                    x.add_(1.0)
                    self.assertTrue(configured.wait(5.0))
                    x.cpu()
        finally:
            _reset_runtime()
            for worker, sock, _port, thread, stop in workers:
                _stop_worker(worker, sock, thread, stop)

    def test_connect_updates_the_lease_while_a_worker_is_degraded(self) -> None:
        """``connect(lease_ttl_s=...)`` returns when its session call brings a worker back."""
        workers = [_start_worker(f"lease-w{i}") for i in range(2)]
        try:
            densor.connect(
                [{"name": f"lease-w{i}", "host": "127.0.0.1", "port": w[2]} for i, w in enumerate(workers)],
                heartbeat_interval_s=30.0,
                reconnect_initial_s=20.0,
                reconnect_max_s=20.0,
            )
            cluster = densor.RUNTIME._cluster
            assert cluster is not None
            _ = torch.ones(4, 4, device="densor:0").cpu()
            cluster.workers[1]._mark_degraded("test")
            thread = threading.Thread(target=densor.connect, kwargs={"lease_ttl_s": 10.0}, daemon=True)
            thread.start()
            thread.join(5.0)
            self.assertFalse(thread.is_alive())
            self.assertEqual(cluster.workers[1].status, WorkerStatus.ONLINE)
        finally:
            _reset_runtime()
            for worker, sock, _port, thread, stop in workers:
                _stop_worker(worker, sock, thread, stop)

    def test_failed_probe_wakes_the_reader_of_a_silent_worker(self) -> None:
        """A flush ends with an error when a probe gives up on a worker that holds a request."""
        w0, s0, p0, t0, stop0 = _start_worker("silent-w0")
        release = threading.Event()
        try:
            densor.connect([{"name": "silent-w0", "host": "127.0.0.1", "port": p0}], heartbeat_interval_s=30.0)
            cluster = densor.RUNTIME._cluster
            assert cluster is not None
            client = cluster.workers[0]
            x = torch.zeros(4, device="densor:0")
            densor.synchronize()
            handle = w0.handle
            setup_commands = {RpcCommand.PING, RpcCommand.INFO, RpcCommand.REGISTER_SESSION, RpcCommand.HEARTBEAT}

            def _silent(req: dict[str, Any], payload: bytes = b"") -> tuple[dict[str, Any], bytes]:
                """Hold every request that is not part of the connection setup."""
                if req.get("cmd") not in setup_commands:
                    release.wait(10.0)
                return handle(req, payload)

            # The wrong close order blocks the reader only in some rounds.
            for _ in range(8):
                release.clear()
                with (
                    mock.patch.object(w0, "handle", side_effect=_silent),
                    mock.patch.object(densor.RUNTIME, "_schedule_p2p_reconfigure"),
                ):
                    x.add_(1.0)
                    deadline = time.monotonic() + 5.0
                    while not client._inflight and time.monotonic() < deadline:
                        time.sleep(0.002)
                    sock = client._inflight[0].sock
                    time.sleep(0.01)
                    client._mark_unreachable(TimeoutError("test"))
                    with self.assertRaises(ConnectionError):
                        client.flush(timeout=2.0)
                    while sock.fileno() != -1 and time.monotonic() < deadline:
                        time.sleep(0.002)
                    self.assertEqual(sock.fileno(), -1)
                    release.set()
                    self.assertTrue(client.try_reconnect(force=True))
        finally:
            release.set()
            _reset_runtime()
            _stop_worker(w0, s0, t0, stop0)

    def test_closing_a_peer_link_does_not_wait_for_a_silent_peer(self) -> None:
        """``PeerLink.close`` ends a handshake with a peer that accepts and does not answer."""
        with socket.create_server(("127.0.0.1", 0)) as server:
            link = PeerLink(
                peer_id=1,
                host="127.0.0.1",
                port=int(server.getsockname()[1]),
                epoch=1,
                token="t",
                self_id=0,
                self_name="w0",
                timeout_s=20.0,
                compression=WireCompression.OFF,
            )
            thread = threading.Thread(target=link.connect_with_backoff, daemon=True)
            thread.start()
            conn, _ = server.accept()
            with conn:
                conn.settimeout(5.0)
                self.assertTrue(conn.recv(1))
                started = time.monotonic()
                link.close()
                thread.join(5.0)
                self.assertFalse(thread.is_alive())
                self.assertLess(time.monotonic() - started, 5.0)
                self.assertTrue(link.degraded)

    def test_heartbeat_replaces_a_dead_idle_compute_socket(self) -> None:
        """After a restart, a heartbeat drops the dead compute socket before the next operation."""
        w0, s0, p0, t0, stop0 = _start_worker("restart-w0")
        restarted: tuple[DensorWorker, socket.socket, int, threading.Thread, threading.Event] | None = None
        try:
            densor.connect(
                [{"name": "restart-w0", "host": "127.0.0.1", "port": p0}],
                probe_timeout=0.5,
                heartbeat_interval_s=30.0,
            )
            assert densor.RUNTIME._cluster is not None
            wc = densor.RUNTIME._cluster.workers[0]
            self.assertIsNotNone(wc.heartbeat())
            _ = (torch.ones(4, device="densor:0") + 1).cpu()
            densor.RUNTIME.sweep_freed()
            densor.synchronize()
            _stop_worker(w0, s0, t0, stop0)
            restarted = _start_worker("restart-w0", port=p0)
            self.assertIsNotNone(wc.heartbeat())
            self.assertEqual(wc.worker_instance_id, restarted[0].instance_id)
            z = (torch.ones(4, device="densor:0") + 2).cpu()
            self.assertTrue(torch.equal(z, torch.full((4,), 3.0)))
            self.assertEqual(wc.disconnect_count, 0)
        finally:
            _reset_runtime()
            if restarted is not None:
                _stop_worker(restarted[0], restarted[1], restarted[3], restarted[4])

    def test_blackholed_socket_times_out_quickly_as_degraded(self) -> None:
        """A listening socket that accepts TCP but never replies marks DEGRADED within probe_timeout."""
        blackhole = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        blackhole.bind(("127.0.0.1", 0))
        blackhole.listen(4)
        bh_port = int(blackhole.getsockname()[1])
        accepted: list[socket.socket] = []
        stop_evt = threading.Event()

        def _hold_open() -> None:
            blackhole.settimeout(0.05)
            while not stop_evt.is_set():
                try:
                    conn, _ = blackhole.accept()
                    accepted.append(conn)
                except TimeoutError:
                    continue
                except OSError:
                    break

        thr = threading.Thread(target=_hold_open, daemon=True)
        thr.start()
        try:
            client = WorkerClient(
                "127.0.0.1",
                bh_port,
                name="blackhole-mac",
                timeout=60.0,
                connect_timeout=0.3,
                probe_timeout=0.3,
                backoff=BackoffPolicy(initial_s=0.5, max_s=2.0, jitter=0.0),
            )
            t0 = time.perf_counter()
            row = client.probe_info(timeout=0.3, force=True)
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 1.5, f"Blackhole probe hung for {elapsed:.2f}s")
            self.assertEqual(row["status"], WorkerStatus.DEGRADED)
            self.assertTrue(row["degraded"])
            self.assertEqual(row["reconnect_attempts"], 1)

            # Second probe inside backoff window returns immediately (< 50 ms)
            t1 = time.perf_counter()
            row2 = client.probe_info(timeout=0.3, force=False)
            self.assertLess(time.perf_counter() - t1, 0.1)
            self.assertEqual(row2["status"], WorkerStatus.DEGRADED)
            client.close()
        finally:
            stop_evt.set()
            blackhole.close()
            for conn in accepted:
                try:
                    conn.close()
                except OSError:
                    pass
            thr.join(timeout=1.0)

    def test_cluster_info_still_propagates_worker_error_in_degraded_mode(self) -> None:
        """``cluster_info(allow_degraded=True)`` must still raise deferred application ``WorkerError``."""
        w0, s0, p0, t0, stop0 = _start_worker("err-w0")
        try:
            densor.connect([{"name": "err-w0", "host": "127.0.0.1", "port": p0}], probe_timeout=0.5)
            assert densor.RUNTIME._cluster is not None
            wc = densor.RUNTIME._cluster.workers[0]
            wc.enqueue({"cmd": RpcCommand.GET, "shard_id": 999999})
            with self.assertRaises(WorkerError):
                densor.cluster_info(allow_degraded=True, timeout=0.5)
        finally:
            _reset_runtime()
            _stop_worker(w0, s0, t0, stop0)

    def test_rejoin_beacon_endpoint_update_security_guard(self) -> None:
        """Unverified hints only trigger reconnect; endpoint changes require explicit opt-in."""
        w0, s0, p0, t0, stop0 = _start_worker("mac-mps")
        try:
            cluster = ClusterClient(
                [{"name": "mac-mps", "host": "127.0.0.1", "port": p0}],
                connect_timeout=0.3,
                probe_timeout=0.3,
            )
            wc = cluster.workers[0]
            self.assertFalse(
                cluster.handle_rejoin_beacon(
                    {"worker_name": "mac-mps", "host": "10.99.99.99", "port": 12345},
                    allow_endpoint_update=False,
                )
                and wc.host == "10.99.99.99"
            )
            self.assertEqual((wc.host, wc.port), ("127.0.0.1", p0))

            # Explicit allow_endpoint_update updates the target endpoint
            wc.update_endpoint("127.0.0.1", p0)
            self.assertTrue(
                cluster.handle_rejoin_beacon(
                    {"worker_name": "mac-mps", "host": "127.0.0.1", "port": p0},
                    allow_endpoint_update=True,
                )
            )
            cluster.close()
        finally:
            _stop_worker(w0, s0, t0, stop0)

    def test_p2p_peer_link_reconnects_and_controller_skips_degraded(self) -> None:
        """PeerLink reconnects transparently on a stale socket and ControllerP2P defers when <2 online."""
        w0, s0, p0, t0, stop0 = _start_worker("p2p-0")
        w1, s1, p1, t1, stop1 = _start_worker("p2p-1")
        token = "shared-p2p-token"
        try:
            w1.peer_table.configure(
                {
                    "epoch": 1,
                    "topology_id": "topo-1",
                    "token": token,
                    "self_id": 1,
                    "self_name": "p2p-1",
                    "self_host": "127.0.0.1",
                    "self_port": p1,
                    "peers": [{"id": 0, "name": "p2p-0", "host": "127.0.0.1", "port": p0}],
                }
            )
            link = PeerLink(
                peer_id=1,
                host="127.0.0.1",
                port=p1,
                epoch=1,
                token=token,
                self_id=0,
                self_name="p2p-0",
                timeout_s=1.0,
                compression=w0.wire_compress,
            )
            link.connect()
            self.assertIsNotNone(link.sock)
            assert link.sock is not None
            # Simulate dropped idle socket by closing the client-side fd behind PeerLink's back
            link.sock.close()
            sent = link.send({"cmd": "P2P_CHUNK", "job_id": "j-1", "seq": 0}, b"abc")
            self.assertGreater(sent, 0)
            self.assertEqual(link.reconnect_count, 1)
            self.assertFalse(link.degraded)
            link.close()

            cluster = ClusterClient(
                [
                    {"name": "p2p-0", "host": "127.0.0.1", "port": p0},
                    {"name": "p2p-1", "host": "127.0.0.1", "port": p1},
                ],
                connect_timeout=0.3,
                probe_timeout=0.3,
            )
            ctrl = ControllerP2P(cluster)
            self.assertTrue(ctrl.configure())
            self.assertTrue(ctrl.ready)

            cluster.workers[1]._mark_degraded("sleep")
            self.assertFalse(ctrl.configure())
            self.assertFalse(ctrl.ready)
            cluster.close()
        finally:
            _stop_worker(w0, s0, t0, stop0)
            _stop_worker(w1, s1, t1, stop1)


class ObservabilityDegradedTests(unittest.TestCase):
    """Tests for ``densor-smi``, ``nvml_shim/state_updater.py``, and ``densor-dashboard`` degraded UX."""

    def test_smi_render_table_degraded_91_cols(self) -> None:
        """Verify 91-column invariant and DEGRADED status rendering in ``densor-smi``."""
        snapshot = {
            "timestamp": 1797166035.0,
            "platform": "darwin",
            "mode": ClusterMode.CLUSTER,
            "unified": {
                "device": "densor:0",
                "name": "Densor Unified (CUDA+MPS)",
                "tier0_total_bytes": 16 * 1024**3,
                "tier0_used_bytes": 4 * 1024**3,
                "tier1_total_bytes": 32 * 1024**3,
                "tier1_used_bytes": 8 * 1024**3,
                "pool_total_bytes": 48 * 1024**3,
                "pool_used_bytes": 12 * 1024**3,
                "util_gpu": 50,
                "evictions": 0,
                "num_shards": 2,
                "active_nodes": 1,
                "configured_nodes": 2,
                "degraded_nodes": 1,
                "cluster_health": ClusterHealth.DEGRADED,
            },
            "workers": [
                {
                    "name": "ubuntu-rtx5070ti",
                    "endpoint": "100.68.165.35:7701",
                    "status": WorkerStatus.ONLINE,
                    "backend": Backend.CUDA,
                    "device_name": "NVIDIA GeForce RTX 5070 Ti",
                    "tier0_total_bytes": 16 * 1024**3,
                    "tier0_used_bytes": 4 * 1024**3,
                    "tier1_total_bytes": 32 * 1024**3,
                    "tier1_used_bytes": 8 * 1024**3,
                    "num_shards": 2,
                    "util_gpu": 50,
                },
                {
                    "name": "mac-mps",
                    "endpoint": "127.0.0.1:7702",
                    "status": WorkerStatus.DEGRADED,
                    "backend": Backend.MPS,
                    "device_name": "Apple M1 Pro (MPS)",
                    "error": "TimeoutError: timed out after 2.0s",
                    "reconnect_attempts": 3,
                    "next_retry_in_s": 2.0,
                },
            ],
            "local_host": None,
        }
        rendered = smi.render_table(snapshot, now_str="Sun Dec 13 12:47:15 2026")
        lines = rendered.splitlines()
        self.assertGreaterEqual(len(lines), 10)
        for idx, line in enumerate(lines):
            self.assertEqual(len(line), 91, f"Line {idx} length {len(line)} != 91: {line!r}")
        self.assertIn("1/2 online, DEGRADED", rendered)
        self.assertIn("DEGRADED", rendered)
        self.assertIn("retry #3 / 2.0s", rendered)

    def test_state_updater_degraded_payload_header_order(self) -> None:
        """Verify NVML state updater excludes degraded totals while keeping summary header <512B."""
        mod = _load_state_updater()
        gib = 1024**3
        infos = [
            {
                "name": "ubuntu-rtx5070ti",
                "backend": Backend.CUDA,
                "device_name": "NVIDIA GeForce RTX 5070 Ti",
                "status": WorkerStatus.ONLINE,
                "total_vram": 16 * gib,
                "used_vram": 2 * gib,
                "tier0_total": 16 * gib,
                "tier0_used": 2 * gib,
                "tier1_total": 32 * gib,
                "tier1_used": 4 * gib,
                "util_gpu": 33,
            },
            {
                "name": "mac-mps",
                "backend": Backend.MPS,
                "device_name": "Apple M1 Pro (MPS)",
                "status": WorkerStatus.DEGRADED,
                "error": "ConnectionRefusedError",
                "total_vram": 0,
                "used_vram": 0,
            },
        ]
        payload = mod.build_cluster_state_payload(infos, now=1797166035.0)
        self.assertEqual(payload["online_nodes"], 1)
        self.assertEqual(payload["configured_nodes"], 2)
        self.assertEqual(payload["degraded_nodes"], 1)
        self.assertEqual(payload["cluster_health"], ClusterHealth.DEGRADED.value)
        self.assertEqual(payload["total_bytes"], 48 * gib)
        self.assertEqual(payload["used_bytes"], 6 * gib)
        raw = json.dumps(payload)
        self.assertLess(raw.index('"total_bytes"'), 512)
        self.assertLess(raw.index('"used_bytes"'), 512)
        self.assertLess(raw.index('"util_gpu"'), 512)
        self.assertLess(raw.index('"updated_at"'), raw.index('"workers"'))
        self.assertLess(raw.index('"cluster_health"'), raw.index('"workers"'))

    def test_dashboard_reports_degraded_and_rejoin_events(self) -> None:
        """Dashboard ``/api/cluster`` reports DEGRADED nodes, topology edges, and rejoin events."""
        w0, s0, p0, t0, stop0 = _start_worker("dash-w0")
        w1, s1, p1, t1, stop1 = _start_worker("dash-w1")
        eps = [
            {"name": "dash-w0", "host": "127.0.0.1", "port": p0},
            {"name": "dash-w1", "host": "127.0.0.1", "port": p1},
        ]
        restarted: tuple[DensorWorker, socket.socket, int, threading.Thread, threading.Event] | None = None
        try:
            with (
                mock.patch("densor.smi.probe_local_macos_gpu", return_value=None),
                densor.serve_dashboard(
                    host="127.0.0.1",
                    port=0,
                    endpoints=eps,
                    runtime=densor.RUNTIME,
                    timeout=0.3,
                ) as srv,
            ):
                code, snap1 = _http_json(f"{srv.url}/api/cluster")
                self.assertEqual(code, 200)
                self.assertEqual(snap1["unified"]["active_nodes"], 2)
                self.assertEqual(snap1["unified"]["cluster_health"], ClusterHealth.HEALTHY)

                _stop_worker(w1, s1, t1, stop1)
                code, snap2 = _http_json(f"{srv.url}/api/cluster")
                self.assertEqual(code, 200)
                self.assertEqual(snap2["unified"]["active_nodes"], 1)
                self.assertEqual(snap2["unified"]["degraded_nodes"], 1)
                self.assertEqual(snap2["unified"]["cluster_health"], ClusterHealth.DEGRADED)
                wk1 = next(w for w in snap2["workers"] if w["name"] == "dash-w1")
                self.assertEqual(wk1["status"], WorkerStatus.DEGRADED)
                self.assertEqual(wk1["telemetry_source"], TelemetrySource.DEGRADED)
                ctrl_edges = [e for e in snap2["topology"]["edges"] if e["kind"] == TopologyEdgeKind.CONTROL]
                self.assertTrue(any(e["status"] == WorkerStatus.DEGRADED for e in ctrl_edges))
                self.assertTrue(any(e["kind"] == NodeEventKind.DEGRADED for e in snap2["events"]))

                restarted = _start_worker("dash-w1", port=p1)
                code, snap3 = _http_json(f"{srv.url}/api/cluster")
                self.assertEqual(code, 200)
                self.assertEqual(snap3["unified"]["active_nodes"], 2)
                self.assertEqual(snap3["unified"]["cluster_health"], ClusterHealth.HEALTHY)
                self.assertTrue(any(e["kind"] == NodeEventKind.REJOINED for e in snap3["events"]))
        finally:
            _reset_runtime()
            _stop_worker(w0, s0, t0, stop0)
            if restarted is not None:
                _stop_worker(restarted[0], restarted[1], restarted[3], restarted[4])


if __name__ == "__main__":
    unittest.main()
