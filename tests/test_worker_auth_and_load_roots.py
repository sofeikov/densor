"""Tests for worker RPC token authentication and non-loopback LOAD_SHARDS defaults."""

from __future__ import annotations

import json
import os
import socket
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import torch
from typer.testing import CliRunner

import densor
from densor.client import ClusterClient, WorkerClient, WorkerError, resolve_auth_token
from densor.enums import Backend, RpcCommand, SafetensorsDtype, WireCompression
from densor.protocol import recv_frame, send_frame
from densor.runtime import discover_endpoints
from densor.smi import ClusterPoller, parse_workers_spec
from densor.worker import DensorWorker, _is_loopback_host, _serve_client
from densor.worker import cli as worker_cli


def _reset_runtime() -> None:
    """Close and reset global ``densor.RUNTIME`` cluster state between tests."""
    rt = densor.RUNTIME
    if rt._cluster is not None:
        try:
            rt._cluster.close()
        except Exception:
            pass
        rt._cluster = None
    rt._endpoints = []
    rt._storages.clear()


def _start_worker(
    name: str,
    *,
    auth_token: str | None = None,
    allowed_load_roots: list[str | Path] | None = None,
    require_allowed_load_roots: bool = False,
) -> tuple[DensorWorker, socket.socket, dict[str, Any]]:
    """Start an in-process CPU worker on an ephemeral loopback TCP port.

    Args:
        name: Worker display name.
        auth_token: Optional shared RPC auth token.
        allowed_load_roots: Optional directory allowlist for ``LOAD_SHARDS``.
        require_allowed_load_roots: Whether to block ``LOAD_SHARDS`` when allowlist is unset.

    Returns:
        Tuple of ``(worker, server_socket, endpoint_dict)``.
    """
    worker = DensorWorker(
        name=name,
        device=torch.device(Backend.CPU),
        auth_token=auth_token,
        allowed_load_roots=allowed_load_roots,
        require_allowed_load_roots=require_allowed_load_roots,
    )
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(32)
    port = int(srv.getsockname()[1])

    def _accept_loop() -> None:
        """Accept client sockets and serve RPC frames until ``srv`` closes."""
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            t = threading.Thread(target=_serve_client, args=(conn, worker), daemon=True)
            t.start()

    threading.Thread(target=_accept_loop, daemon=True).start()
    return worker, srv, {"name": name, "host": "127.0.0.1", "port": port}


def _write_tiny_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    """Write a minimal valid ``.safetensors`` file for testing.

    Args:
        path: Output file path.
        tensors: Mapping from tensor name to contiguous CPU tensor.
    """
    dtype_map = {torch.float32: SafetensorsDtype.F32.value}
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, t in tensors.items():
        raw = t.contiguous().numpy().tobytes()
        header[name] = {
            "dtype": dtype_map[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hbytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for c in chunks:
            f.write(c)


class WorkerRpcAuthTests(unittest.TestCase):
    """Integration tests for frame-0 ``AUTH`` handshake and token propagation."""

    def tearDown(self) -> None:
        """Reset global runtime state between tests."""
        _reset_runtime()

    def test_valid_token_full_rpc_lifecycle_and_reconnect(self) -> None:
        """Valid token authenticates PING, INFO, PUT/GET, BATCH, LOAD_SHARDS, P2P_CONFIGURE, and reconnect."""
        secret = "super-secret-token-xyz"
        with tempfile.TemporaryDirectory() as td:
            sf_path = Path(td) / "model.safetensors"
            w_tensor = torch.arange(16, dtype=torch.float32).reshape(4, 4)
            _write_tiny_safetensors(sf_path, {"w": w_tensor})
            worker, srv, ep = _start_worker("auth-w0", auth_token=secret)
            try:
                client = WorkerClient(ep["host"], ep["port"], name=ep["name"], auth_token=secret)
                try:
                    ping_resp, _ = client.call({"cmd": RpcCommand.PING})
                    self.assertTrue(ping_resp["ok"])
                    self.assertTrue(ping_resp["auth_required"])

                    info = client.info()
                    self.assertTrue(info["auth_enabled"])
                    self.assertFalse(info["require_allowed_load_roots"])
                    self.assertNotIn(secret, json.dumps(info))

                    data = torch.full((2, 2), 3.0, dtype=torch.float32)
                    client.call(
                        {"cmd": RpcCommand.PUT, "shard_id": 1, "shape": [2, 2], "dtype": SafetensorsDtype.F32.value},
                        data.numpy().tobytes(),
                    )
                    _, out_bytes = client.call({"cmd": RpcCommand.GET, "shard_id": 1})
                    self.assertEqual(bytes(out_bytes), data.numpy().tobytes())

                    batch_resp, _ = client.call(
                        {
                            "cmd": RpcCommand.BATCH,
                            "commands": [
                                {"cmd": RpcCommand.SYNC},
                                {"cmd": RpcCommand.FREE, "shard_ids": [1]},
                            ],
                        }
                    )
                    self.assertTrue(batch_resp["ok"])

                    load_resp, _ = client.call(
                        {
                            "cmd": RpcCommand.LOAD_SHARDS,
                            "shards": [
                                {
                                    "shard_id": 2,
                                    "name": "w",
                                    "path": str(sf_path),
                                    "shape": [4, 4],
                                    "dtype": SafetensorsDtype.F32.value,
                                    "start": 0,
                                    "end": 4,
                                }
                            ],
                        }
                    )
                    self.assertTrue(load_resp["ok"])

                    p2p_resp, _ = client.call(
                        {
                            "cmd": RpcCommand.P2P_CONFIGURE,
                            "epoch": 1,
                            "token": "peer-tok",
                            "self_id": 0,
                            "peers": [],
                        }
                    )
                    self.assertTrue(p2p_resp["ok"])

                    # Force socket drop and verify transparent re-authentication on reconnect.
                    with client._sock_lock:
                        assert client._sock is not None
                        client._sock.close()
                        client._sock = None
                    info2 = client.info()
                    self.assertTrue(info2["auth_enabled"])
                finally:
                    client.close()
            finally:
                srv.close()
                worker.close()

    def test_wrong_and_missing_token_rejected_without_leaking_secret(self) -> None:
        """Missing or wrong tokens fail on frame 0, close the socket, and never echo the secret."""
        secret = "top-secret-never-log-me"
        wrong = "wrong-token-value"
        worker, srv, ep = _start_worker("auth-strict", auth_token=secret)
        try:
            with self.assertLogs("densor.worker.rpc", level="WARNING") as cm:
                # 1. Raw socket with no AUTH frame.
                with socket.create_connection((ep["host"], ep["port"]), timeout=5.0) as sock:
                    send_frame(sock, {"cmd": RpcCommand.INFO}, b"")
                    resp, _ = recv_frame(sock)
                    self.assertFalse(resp["ok"])
                    self.assertIn("Authentication required", resp["error"])
                    with self.assertRaises((EOFError, OSError)):
                        send_frame(sock, {"cmd": RpcCommand.PING}, b"")
                        recv_frame(sock)

                # 2. WorkerClient sync call with wrong token.
                bad_client = WorkerClient(ep["host"], ep["port"], name=ep["name"], auth_token=wrong)
                try:
                    with self.assertRaises(WorkerError) as exc_ctx:
                        bad_client.info()
                    self.assertNotIn(secret, str(exc_ctx.exception))
                    self.assertNotIn(wrong, str(exc_ctx.exception))
                finally:
                    bad_client.close()

                # 3. WorkerClient async pipeline call with missing token.
                no_auth_client = WorkerClient(ep["host"], ep["port"], name=ep["name"])
                try:
                    with self.assertRaises(WorkerError):
                        no_auth_client.enqueue({"cmd": RpcCommand.SYNC})
                        no_auth_client.flush()
                finally:
                    no_auth_client.close()

                # 4. WorkerClient with wire_compress probe and wrong token raises WorkerError.
                if densor.transport.native_available():
                    comp_client = WorkerClient(
                        ep["host"],
                        ep["port"],
                        name=ep["name"],
                        auth_token=wrong,
                        wire_compress=WireCompression.LZ4,
                    )
                    try:
                        with self.assertRaises(WorkerError):
                            comp_client.ping()
                    finally:
                        comp_client.close()

            joined_logs = "\n".join(cm.output)
            self.assertNotIn(secret, joined_logs)
            self.assertNotIn(wrong, joined_logs)
        finally:
            srv.close()
            worker.close()

    def test_auth_rejected_inside_batch_and_unauthenticated_worker_accepts_auth(self) -> None:
        """AUTH is rejected inside BATCH, while unauthenticated workers accept AUTH as a no-op."""
        worker, srv, ep = _start_worker("no-auth-w0", auth_token=None)
        try:
            plain = WorkerClient(ep["host"], ep["port"], name=ep["name"])
            with_auth = WorkerClient(ep["host"], ep["port"], name=ep["name"], auth_token="optional-tok")
            try:
                self.assertFalse(plain.info()["auth_enabled"])
                info_resp = with_auth.info()
                self.assertFalse(info_resp["auth_enabled"])
                with self.assertRaises(WorkerError):
                    with_auth.call({"cmd": RpcCommand.BATCH, "commands": [{"cmd": RpcCommand.AUTH, "token": "x"}]})
                ping_resp, _ = with_auth.call({"cmd": RpcCommand.AUTH, "token": "x"})
                self.assertTrue(ping_resp["ok"])
                self.assertFalse(ping_resp["auth_required"])
            finally:
                plain.close()
                with_auth.close()
        finally:
            srv.close()
            worker.close()

    def test_env_token_per_endpoint_override_and_poller_sanitization(self) -> None:
        """DENSOR_AUTH_TOKEN and per-endpoint tokens propagate without leaking into poller.endpoints."""
        tok_a = "tok-worker-a"
        tok_b = "tok-worker-b"
        w0, s0, ep0 = _start_worker("env-w0", auth_token=tok_a)
        w1, s1, ep1 = _start_worker("env-w1", auth_token=tok_b)
        try:
            with mock.patch.dict(os.environ, {"DENSOR_AUTH_TOKEN": tok_a}):
                self.assertEqual(resolve_auth_token(), tok_a)
                cc = ClusterClient([ep0])
                try:
                    self.assertTrue(cc.info()[0]["auth_enabled"])
                finally:
                    cc.close()

            spec = json.dumps(
                [
                    {**ep0, "auth_token": tok_a},
                    {**ep1, "auth_token": tok_b},
                ]
            )
            parsed = parse_workers_spec(spec)
            self.assertEqual(parsed[0]["auth_token"], tok_a)
            self.assertEqual(parsed[1]["auth_token"], tok_b)

            with mock.patch.dict(os.environ, {"DENSOR_WORKERS": spec}):
                disc = discover_endpoints()
                self.assertEqual(disc[0]["auth_token"], tok_a)
                self.assertEqual(disc[1]["auth_token"], tok_b)

            poller = ClusterPoller(parsed, timeout=5.0)
            try:
                for ep in poller.endpoints:
                    self.assertNotIn("auth_token", ep)
                snap = poller.poll()
                self.assertEqual(len(snap), 2)
                self.assertTrue(all(row["auth_enabled"] for row in snap))
            finally:
                poller.close()
        finally:
            s0.close()
            s1.close()
            w0.close()
            w1.close()

    def test_two_worker_authenticated_connect_and_mm(self) -> None:
        """End-to-end 2-worker authenticated ``densor.connect(..., auth_token=...)`` runs matmul."""
        secret = "cluster-shared-secret"
        w0, s0, ep0 = _start_worker("mm-w0", auth_token=secret)
        w1, s1, ep1 = _start_worker("mm-w1", auth_token=secret)
        try:
            densor.connect([ep0, ep1], auth_token=secret)
            a = torch.randn(8, 6, dtype=torch.float32)
            b = torch.randn(6, 5, dtype=torch.float32)
            out = (a.to(Backend.DENSOR) @ b.to(Backend.DENSOR)).cpu()
            self.assertTrue(torch.allclose(out, a @ b, atol=1e-4, rtol=1e-4))
            infos = densor.cluster_info()
            self.assertTrue(all(i["auth_enabled"] for i in infos))
        finally:
            _reset_runtime()
            s0.close()
            s1.close()
            w0.close()
            w1.close()


class NonLoopbackLoadRootsTests(unittest.TestCase):
    """Tests for loopback detection, non-loopback ``LOAD_SHARDS`` guards, and CLI warnings."""

    def test_is_loopback_host_matrix(self) -> None:
        """Verify loopback detection covers IPv4, IPv6, bracketed IPv6, and non-loopback hosts."""
        for host in ("127.0.0.1", "127.0.0.2", "localhost", "LOCALHOST", "::1", "[::1]", " 127.0.0.1 "):
            self.assertTrue(_is_loopback_host(host), f"Expected loopback for {host!r}")
        for host in ("0.0.0.0", "::", "[::]", "", "192.168.1.10", "100.68.165.35", "gpu-box.local"):
            self.assertFalse(_is_loopback_host(host), f"Expected non-loopback for {host!r}")

    def test_require_allowed_load_roots_blocks_local_and_hf_before_fs_probe(self) -> None:
        """Non-loopback guard must fail closed before ``Path.exists()`` or ``hf_hub_download()``."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sf_path = root / "model.safetensors"
            _write_tiny_safetensors(sf_path, {"w": torch.ones((4, 4), dtype=torch.float32)})
            allowed = root / "allowed"
            allowed.mkdir()
            allowed_sf = allowed / "ok.safetensors"
            _write_tiny_safetensors(allowed_sf, {"w": torch.ones((4, 4), dtype=torch.float32)})

            worker = DensorWorker(
                name="non-loopback",
                device=torch.device(Backend.CPU),
                require_allowed_load_roots=True,
            )
            try:
                with (
                    mock.patch.object(Path, "exists", side_effect=AssertionError("must not probe exists()")),
                    mock.patch("importlib.import_module", side_effect=AssertionError("must not import huggingface_hub")),
                ):
                    with self.assertRaises(PermissionError):
                        worker._resolve_worker_shard_path({"path": str(sf_path)})
                    with self.assertRaises(PermissionError):
                        worker._resolve_worker_shard_path(
                            {
                                "path": str(root / "missing.safetensors"),
                                "hf_repo_id": "org/repo",
                                "hf_filename": "model.safetensors",
                            }
                        )
            finally:
                worker.close()

            # Explicit allowed_load_roots permits inside and rejects outside.
            scoped = DensorWorker(
                name="scoped",
                device=torch.device(Backend.CPU),
                allowed_load_roots=[allowed],
                require_allowed_load_roots=True,
            )
            try:
                self.assertEqual(scoped._resolve_worker_shard_path({"path": str(allowed_sf)}), allowed_sf.resolve())
                with self.assertRaises(PermissionError):
                    scoped._resolve_worker_shard_path({"path": str(sf_path)})
            finally:
                scoped.close()

            # Unrestricted worker permits local reads.
            unrestricted = DensorWorker(
                name="unrestricted",
                device=torch.device(Backend.CPU),
                require_allowed_load_roots=False,
            )
            try:
                self.assertEqual(unrestricted._resolve_worker_shard_path({"path": str(sf_path)}), sf_path.resolve())
            finally:
                unrestricted.close()

    def test_cli_help_and_non_loopback_startup_warnings_never_log_token(self) -> None:
        """Verify CLI exposes new options and non-loopback warnings omit auth token values."""
        runner = CliRunner()
        res = runner.invoke(worker_cli.app, ["--help"])
        self.assertEqual(res.exit_code, 0)
        for flag in (
            "--auth-token",
            "DENSOR_AUTH_TOKEN",
            "--allow-unrestricted-load-roots",
            "DENSOR_ALLOW_UNRESTRICTED_LOAD_ROOTS",
        ):
            self.assertIn(flag, res.output)

        secret = "cli-secret-must-not-appear"
        fake_sock = mock.MagicMock()
        fake_sock.getsockname.return_value = ("0.0.0.0", 7799)
        fake_sock.accept.side_effect = KeyboardInterrupt
        with (
            mock.patch.object(worker_cli.socket, "socket", return_value=fake_sock),
            mock.patch.object(worker_cli, "_select_device", return_value=torch.device(Backend.CPU)),
            self.assertLogs("densor.worker.cli", level="WARNING") as warn_cm,
        ):
            worker_cli.run_worker(
                host="0.0.0.0",
                port=0,
                device=Backend.CPU,
                auth_token=secret,
                allow_unrestricted_load_roots=False,
            )
        joined = "\n".join(warn_cm.output)
        self.assertIn("LOAD_SHARDS", joined)
        self.assertNotIn(secret, joined)

        with (
            mock.patch.object(worker_cli.socket, "socket", return_value=fake_sock),
            mock.patch.object(worker_cli, "_select_device", return_value=torch.device(Backend.CPU)),
            self.assertLogs("densor.worker.cli", level="WARNING") as warn_cm2,
        ):
            worker_cli.run_worker(
                host="0.0.0.0",
                port=0,
                device=Backend.CPU,
                auth_token=None,
                allow_unrestricted_load_roots=True,
            )
        joined2 = "\n".join(warn_cm2.output)
        self.assertIn("unauthenticated", joined2)
        self.assertIn("--allow-unrestricted-load-roots", joined2)


if __name__ == "__main__":
    unittest.main()
