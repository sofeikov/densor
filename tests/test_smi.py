"""Unit and integration tests for cross-platform densor-smi CLI."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import ModuleType
from unittest import mock

import torch

from densor import smi
from densor.client import WorkerClient
from densor.enums import Backend, ClusterMode, RpcCommand, WorkerStatus
from densor.worker import DensorWorker, _serve_client

_GIB = 1024 * 1024 * 1024
_MIB = 1024 * 1024
_TIB = 1024 * 1024 * 1024 * 1024


def _load_state_updater() -> ModuleType:
    """Dynamically load ``nvml_shim/state_updater.py`` for payload tests."""
    path = Path(__file__).resolve().parent.parent / "nvml_shim" / "state_updater.py"
    spec = importlib.util.spec_from_file_location("densor_state_updater", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RenderTableTests(unittest.TestCase):
    """Tests for 91-column ``densor-smi`` table rendering and snapshot collection."""

    def _assert_91_cols(self, text: str) -> list[str]:
        """Assert rendered output has at least 10 lines, each exactly 91 characters wide."""
        lines = text.splitlines()
        self.assertGreaterEqual(len(lines), 10)
        for idx, line in enumerate(lines):
            self.assertEqual(len(line), 91, f"Line {idx} length {len(line)} != 91: {line!r}")
        return lines

    def test_cuda_and_mps_with_tier1_ram_and_evictions(self) -> None:
        """Verify table formatting with heterogeneous CUDA + MPS workers and Tier-1 RAM."""
        snapshot = {
            "timestamp": 1797166035.0,
            "platform": "darwin",
            "mode": ClusterMode.CLUSTER,
            "unified": {
                "device": "densor:0",
                "name": "Densor Unified (CUDA+MPS)",
                "tier0_total_bytes": 16 * _GIB + 25 * _GIB,
                "tier0_used_bytes": 4 * _GIB + 2 * _GIB,
                "tier1_total_bytes": 48 * _GIB,
                "tier1_used_bytes": 12 * _GIB,
                "pool_total_bytes": 89 * _GIB,
                "pool_used_bytes": 18 * _GIB,
                "util_gpu": 64,
                "evictions": 7,
                "num_shards": 5,
                "torch_allocated_bytes": 6 * _GIB,
                "shard_bytes": 6 * _GIB,
                "active_nodes": 2,
                "configured_nodes": 2,
            },
            "workers": [
                {
                    "name": "ubuntu-rtx5070ti",
                    "endpoint": "100.68.165.35:7701",
                    "status": WorkerStatus.ONLINE,
                    "backend": Backend.CUDA,
                    "device_name": "NVIDIA GeForce RTX 5070 Ti",
                    "tier0_total_bytes": 16 * _GIB,
                    "tier0_used_bytes": 4 * _GIB,
                    "tier1_total_bytes": 48 * _GIB,
                    "tier1_used_bytes": 12 * _GIB,
                    "evictions": 7,
                    "torch_allocated_bytes": 3 * _GIB,
                    "shard_bytes": 3 * _GIB,
                    "num_shards": 3,
                    "util_gpu": 64,
                    "ioreg_in_use_bytes": 0,
                },
                {
                    "name": "mac-mps",
                    "endpoint": "127.0.0.1:7702",
                    "status": WorkerStatus.ONLINE,
                    "backend": Backend.MPS,
                    "device_name": "Apple M1 Pro (MPS)",
                    "tier0_total_bytes": 25 * _GIB,
                    "tier0_used_bytes": 2 * _GIB,
                    "tier1_total_bytes": 0,
                    "tier1_used_bytes": 0,
                    "evictions": 0,
                    "torch_allocated_bytes": 2 * _GIB,
                    "shard_bytes": 2 * _GIB,
                    "num_shards": 2,
                    "util_gpu": 22,
                    "ioreg_in_use_bytes": 2 * _GIB,
                },
            ],
            "local_host": {
                "device_name": "Apple M1 Pro",
                "gpu_core_count": 14,
                "host_ram_used_bytes": 18 * _GIB,
                "host_ram_total_bytes": 32 * _GIB,
                "ioreg_in_use_bytes": 2 * _GIB,
            },
        }
        rendered = smi.render_table(snapshot, now_str="Sun Dec 13 12:47:15 2026")
        self._assert_91_cols(rendered)
        self.assertIn("NVIDIA GeForce RTX 5070 Ti", rendered)
        self.assertIn("Unified (MPS)", rendered)
        self.assertIn("ev:7", rendered)
        self.assertIn("Densor Unified (densor:0)", rendered)
        self.assertIn("12288MiB / 49152MiB", rendered)

    def test_offline_long_names_and_multitib_invariants(self) -> None:
        """Verify column-width invariants hold for offline nodes, long hostnames, and TiB units."""
        snapshot = {
            "timestamp": 1797166035.0,
            "platform": "darwin",
            "mode": ClusterMode.CLUSTER,
            "unified": {
                "device": "densor:0",
                "name": "Densor Unified (CUDA+MPS)",
                "tier0_total_bytes": 4 * _TIB,
                "tier0_used_bytes": 2 * _TIB,
                "tier1_total_bytes": 8 * _TIB,
                "tier1_used_bytes": 3 * _TIB,
                "pool_total_bytes": 12 * _TIB,
                "pool_used_bytes": 5 * _TIB,
                "util_gpu": 99,
                "evictions": 1234,
                "num_shards": 42,
                "active_nodes": 1,
                "configured_nodes": 2,
            },
            "workers": [
                {
                    "name": "very-long-super-node-hostname-in-datacenter-rack-42",
                    "endpoint": "192.168.100.200:7701",
                    "status": WorkerStatus.ONLINE,
                    "backend": Backend.CUDA,
                    "device_name": "NVIDIA H200 SXM 141GB Ultra Long Name Edition",
                    "tier0_total_bytes": 4 * _TIB,
                    "tier0_used_bytes": 2 * _TIB,
                    "tier1_total_bytes": 8 * _TIB,
                    "tier1_used_bytes": 3 * _TIB,
                    "evictions": 1234,
                    "torch_allocated_bytes": 2 * _TIB,
                    "shard_bytes": 2 * _TIB,
                    "num_shards": 42,
                    "util_gpu": 99,
                    "ioreg_in_use_bytes": 0,
                },
                {
                    "name": "unreachable-mac-worker-with-really-long-name",
                    "endpoint": "10.0.0.99:7702",
                    "status": WorkerStatus.OFFLINE,
                    "backend": Backend.OFFLINE,
                    "device_name": "Worker Offline",
                    "error": "ConnectionRefusedError: [Errno 61] Connection refused after very long details",
                },
            ],
            "local_host": None,
        }
        rendered = smi.render_table(snapshot, now_str="Sun Dec 13 12:47:15 2026")
        self._assert_91_cols(rendered)
        self.assertIn("OFFLINE", rendered)
        self.assertIn("TiB", rendered)

    def test_local_standalone_macos_mode(self) -> None:
        """Verify standalone local MPS fallback renders when no cluster config is active."""
        fake_local = {
            "platform": "darwin",
            "hostname": "macbook.local",
            "device_name": "Apple M1 Pro",
            "gpu_core_count": 14,
            "mps_available": True,
            "mps_recommended_max_bytes": 25 * _GIB,
            "ioreg_in_use_bytes": 700 * _MIB,
            "ioreg_alloc_bytes": 5 * _GIB,
            "util_gpu": 15,
            "host_ram_used_bytes": 16 * _GIB,
            "host_ram_total_bytes": 32 * _GIB,
        }
        with mock.patch.object(smi, "probe_local_macos_gpu", return_value=fake_local):
            snapshot = smi.collect_snapshot(poller=None, include_local_probe=True)
        self.assertEqual(snapshot["mode"], ClusterMode.LOCAL)
        self.assertEqual(snapshot["unified"]["tier0_total_bytes"], 25 * _GIB)
        self.assertEqual(snapshot["unified"]["tier0_used_bytes"], 700 * _MIB)
        rendered = smi.render_table(snapshot, now_str="Sun Dec 13 12:47:15 2026")
        self._assert_91_cols(rendered)
        self.assertIn("LOCAL MPS", rendered)
        self.assertIn("Apple M1 Pro (MPS)", rendered)


class LiveWorkerAndCliTests(unittest.TestCase):
    """Integration tests querying a live CPU worker via ``densor-smi`` CLI modes."""

    def _start_cpu_worker(self) -> tuple[DensorWorker, socket.socket, int, threading.Thread, threading.Event]:
        """Start an in-process CPU worker and return handles plus stop event."""
        worker = DensorWorker(name="test-cpu-worker", device=torch.device(Backend.CPU))
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(16)
        port = srv.getsockname()[1]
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
                t = threading.Thread(target=_serve_client, args=(conn, worker), daemon=True)
                t.start()

        thread = threading.Thread(target=_accept_loop, daemon=True)
        thread.start()
        return worker, srv, port, thread, stop_evt

    def _stop_cpu_worker(
        self, worker: DensorWorker, stop_evt: threading.Event, srv: socket.socket, thread: threading.Thread
    ) -> None:
        """Signal the CPU worker loop to stop, join its accept thread, and close the worker."""
        stop_evt.set()
        srv.close()
        thread.join(timeout=1.0)
        worker.close()

    def test_live_worker_alloc_and_free_updates_json_and_loop(self) -> None:
        """Verify live allocations and frees reflect in JSON snapshots and streaming loops."""
        worker, srv, port, thread, stop_evt = self._start_cpu_worker()
        try:
            workers_arg = f"cpu-node=127.0.0.1:{port}"
            client = WorkerClient("127.0.0.1", port, name="cpu-node", timeout=2.0)

            def _run_cli(argv: list[str]) -> str:
                buf = io.StringIO()
                with (
                    mock.patch.object(smi, "can_use_nvml_shim", return_value=None),
                    mock.patch.object(smi, "probe_local_macos_gpu", return_value=None),
                    contextlib.redirect_stdout(buf),
                ):
                    rc = smi.main(argv)
                self.assertEqual(rc, 0)
                return buf.getvalue()

            before = json.loads(_run_cli(["--workers", workers_arg, "--json"]))
            self.assertEqual(before["workers"][0]["num_shards"], 0)
            self.assertEqual(before["unified"]["tier0_used_bytes"], 0)

            # Allocate a 16 MiB float32 shard on the worker
            client.call({"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": 101, "shape": [2048, 2048], "dtype": "float32"})
            during = json.loads(_run_cli(["--workers", workers_arg, "--json"]))
            expected_bytes = 2048 * 2048 * 4
            self.assertEqual(during["workers"][0]["num_shards"], 1)
            self.assertEqual(during["workers"][0]["shard_bytes"], expected_bytes)
            self.assertEqual(during["unified"]["tier0_used_bytes"], expected_bytes)

            # Test live loop (-l 0.05 --count 3 --json) captures FREE mid-stream
            def _free_soon() -> None:
                time.sleep(0.06)
                client.call({"cmd": RpcCommand.FREE, "shard_ids": [101]})

            t_free = threading.Thread(target=_free_soon, daemon=True)
            t_free.start()
            stream_out = _run_cli(["--workers", workers_arg, "--json", "-l", "0.05", "--count", "4"])
            t_free.join(timeout=2.0)

            lines = [json.loads(line) for line in stream_out.strip().splitlines()]
            self.assertEqual(len(lines), 4)
            self.assertEqual(lines[0]["unified"]["tier0_used_bytes"], expected_bytes)
            self.assertEqual(lines[-1]["unified"]["tier0_used_bytes"], 0)
            self.assertEqual(lines[-1]["workers"][0]["num_shards"], 0)

            client.close()
        finally:
            self._stop_cpu_worker(worker, stop_evt, srv, thread)

    def test_watch_subcommand_variants(self) -> None:
        """Verify ``densor-smi watch`` interval and count flag combinations."""
        worker, srv, port, thread, stop_evt = self._start_cpu_worker()
        try:
            workers_arg = f"cpu-node=127.0.0.1:{port}"
            for argv in [
                ["watch", "--workers", workers_arg, "--count", "1", "--no-clear"],
                ["watch", "0.05", "--workers", workers_arg, "--count", "2", "--no-clear"],
                ["watch", "-n", "0.05", "--workers", workers_arg, "--count", "2", "--json"],
            ]:
                buf = io.StringIO()
                with (
                    mock.patch.object(smi, "can_use_nvml_shim", return_value=None),
                    mock.patch.object(smi, "probe_local_macos_gpu", return_value=None),
                    contextlib.redirect_stdout(buf),
                ):
                    rc = smi.main(argv)
                self.assertEqual(rc, 0)
                out = buf.getvalue()
                if "--json" in argv:
                    rows = [json.loads(line) for line in out.strip().splitlines()]
                    self.assertEqual(len(rows), 2)
                else:
                    self.assertIn("Densor Unified (densor:0)", out)
        finally:
            self._stop_cpu_worker(worker, stop_evt, srv, thread)


class LinuxDelegationAndStateFileTests(unittest.TestCase):
    """Tests for Linux NVML shim delegation and state-file payload serialization."""

    def test_linux_shim_detection_and_delegation(self) -> None:
        """Verify Linux NVML shim discovery, subprocess delegation, and ``--json`` bypass."""
        with tempfile.TemporaryDirectory() as tmp:
            shim_dir = Path(tmp) / "nvml_shim"
            shim_dir.mkdir()
            shim_bin = shim_dir / "densor-smi"
            shim_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            shim_bin.chmod(0o755)
            (shim_dir / "libnvidia-ml.so.1").write_bytes(b"\x7fELF")

            with (
                mock.patch.dict(os.environ, {"DENSOR_NVML_SHIM_DIR": str(shim_dir)}, clear=False),
                mock.patch.object(smi.os, "access", return_value=True),
            ):
                self.assertEqual(smi.can_use_nvml_shim("linux"), shim_bin)
                self.assertIsNone(smi.can_use_nvml_shim("darwin"))

            # Missing libnvidia-ml.so.1 falls back cleanly
            (shim_dir / "libnvidia-ml.so.1").unlink()
            with (
                mock.patch.dict(os.environ, {"DENSOR_NVML_SHIM_DIR": str(shim_dir)}, clear=False),
                mock.patch.object(smi.os, "access", return_value=True),
            ):
                self.assertIsNone(smi.can_use_nvml_shim("linux"))

            # Restore so delegation tests can verify subprocess invocation
            (shim_dir / "libnvidia-ml.so.1").write_bytes(b"\x7fELF")
            calls: list[tuple[list[str], dict[str, str]]] = []

            def _fake_run(cmd: list[str], env: dict[str, str] | None = None, **_kw: object) -> mock.Mock:
                calls.append((cmd, env or {}))
                return mock.Mock(returncode=0)

            with (
                mock.patch.object(smi, "can_use_nvml_shim", return_value=shim_bin),
                mock.patch.object(smi, "maybe_refresh_nvml_state_file"),
                mock.patch.object(smi.subprocess, "run", side_effect=_fake_run),
            ):
                self.assertEqual(smi.main([]), 0)
                self.assertEqual(smi.main(["-l", "1"]), 0)
                self.assertEqual(smi.main(["--query-gpu=name", "--format=csv"]), 0)

            self.assertEqual(len(calls), 3)
            self.assertEqual(calls[0][0], [str(shim_bin)])
            self.assertEqual(calls[1][0], [str(shim_bin), "-l", "1"])
            self.assertEqual(calls[2][0], [str(shim_bin), "--query-gpu=name", "--format=csv"])
            for _, env in calls:
                self.assertEqual(env.get("DENSOR_SMI_DELEGATED"), "1")

            # --json and --table must NOT delegate to nvml_shim/densor-smi
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as st:
                st.write(json.dumps({"total_bytes": _GIB, "used_bytes": 0, "util_gpu": 0, "workers": []}))
                st_path = st.name
            try:
                for argv in [["--json", "--state-file", st_path], ["--table", "--state-file", st_path]]:
                    buf = io.StringIO()
                    with (
                        mock.patch.object(smi, "can_use_nvml_shim", return_value=shim_bin),
                        mock.patch.object(smi.subprocess, "run", side_effect=AssertionError("should not delegate")),
                        contextlib.redirect_stdout(buf),
                    ):
                        self.assertEqual(smi.main(argv), 0)
            finally:
                os.unlink(st_path)

    def test_state_updater_payload_and_state_file_loading(self) -> None:
        """Verify ``build_cluster_state_payload`` field ordering and ``--state-file`` rendering."""
        mod = _load_state_updater()
        infos = [
            {
                "name": "ubuntu-rtx5070ti",
                "backend": Backend.CUDA,
                "device_name": "NVIDIA GeForce RTX 5070 Ti",
                "total_vram": 16 * _GIB,
                "used_vram": 2 * _GIB,
                "tier0_total": 16 * _GIB,
                "tier0_used": 2 * _GIB,
                "tier1_total": 48 * _GIB,
                "tier1_used": 10 * _GIB,
                "evictions": 3,
                "torch_allocated": _GIB,
                "num_shards": 2,
                "util_gpu": 45,
            },
            {
                # Legacy v0.1 worker without tier0_*/tier1_* keys
                "name": "mac-mps",
                "backend": Backend.MPS,
                "device_name": "Apple M1 Pro (MPS)",
                "total_vram": 25 * _GIB,
                "used_vram": 1 * _GIB,
                "torch_allocated": 1 * _GIB,
                "num_shards": 2,
                "util_gpu": 12,
            },
        ]
        payload = mod.build_cluster_state_payload(infos, now=1797166035.0)
        self.assertEqual(payload["tier0_total"], 41 * _GIB)
        self.assertEqual(payload["tier0_used"], 3 * _GIB)
        self.assertEqual(payload["tier1_total"], 48 * _GIB)
        self.assertEqual(payload["tier1_used"], 10 * _GIB)
        self.assertEqual(payload["total_bytes"], 89 * _GIB)
        self.assertEqual(payload["used_bytes"], 13 * _GIB)
        self.assertEqual(payload["evictions"], 3)
        self.assertEqual(payload["util_gpu"], 45)

        # Top-level summary fields must appear before "workers" within shim_overrides.c's 4096-byte buffer
        serialized = json.dumps(payload)
        self.assertLess(serialized.index('"total_bytes"'), 512)
        self.assertLess(serialized.index('"used_bytes"'), 512)
        self.assertLess(serialized.index('"util_gpu"'), 512)
        self.assertLess(serialized.index('"updated_at"'), serialized.index('"workers"'))

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            tf.write(serialized)
            tf_path = tf.name
        try:
            buf_json = io.StringIO()
            with contextlib.redirect_stdout(buf_json):
                self.assertEqual(smi.main(["--state-file", tf_path, "--json"]), 0)
            parsed = json.loads(buf_json.getvalue())
            self.assertEqual(parsed["mode"], ClusterMode.STATE_FILE)
            self.assertEqual(parsed["unified"]["pool_total_bytes"], 89 * _GIB)
            self.assertEqual(parsed["unified"]["pool_used_bytes"], 13 * _GIB)

            buf_tbl = io.StringIO()
            with contextlib.redirect_stdout(buf_tbl):
                self.assertEqual(smi.main(["--state-file", tf_path]), 0)
            table_lines = buf_tbl.getvalue().strip().splitlines()
            for line in table_lines:
                self.assertEqual(len(line), 91)
        finally:
            os.unlink(tf_path)


if __name__ == "__main__":
    unittest.main()
