"""Tests for the native transport, pinned staging pool, and wire codecs."""

from __future__ import annotations

import gc
import os
import socket
import struct
import threading
import unittest
from unittest.mock import patch

import torch

import densor._net as net
import densor.protocol as protocol
from densor import transport
from densor.client import ClusterClient
from densor.enums import RpcCommand, WireCompression, WireDtype
from densor.protocol import pack_tensor_payload, unpack_tensor
from densor.worker import DensorWorker, _serve_client


def _start_worker_server(worker: DensorWorker) -> tuple[socket.socket, int, threading.Thread]:
    """Start a daemon TCP server thread serving a single worker.

    Args:
        worker: Worker instance to serve.

    Returns:
        Tuple of ``(listening_socket, port, accept_thread)``.
    """
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(16)
    port = int(srv.getsockname()[1])

    def _accept_loop() -> None:
        """Accept connections until the server socket is closed."""
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            threading.Thread(target=_serve_client, args=(conn, worker), daemon=True).start()

    thread = threading.Thread(target=_accept_loop, daemon=True)
    thread.start()
    return srv, port, thread


class NativeTransportTests(unittest.TestCase):
    """Unit and end-to-end coverage for issue #11 transport features."""

    def setUp(self) -> None:
        """Reset staging pool to a deterministic default budget."""
        self._orig_budget = transport.configure_staging_pool(64 * 1024 * 1024)

    def tearDown(self) -> None:
        """Restore the staging pool budget."""
        transport.configure_staging_pool(self._orig_budget)

    def test_native_framing_roundtrip_eof_timeout_and_limits(self) -> None:
        """Native framing matches !QQ layout, preserves payloads, and maps errors."""
        self.assertTrue(net is not None)
        left, right = socket.socketpair()
        try:
            header = b'{"cmd":"PING","seq":1}'
            payload = b"hello-native-frame" * 100
            sent = net.send_frame_fd(left.fileno(), header, payload, 2.0)
            self.assertEqual(sent, 16 + len(header) + len(payload))
            recv_header, recv_payload = net.recv_frame_fd(right.fileno(), 2.0)
            self.assertIsInstance(recv_payload, net.WirePayload)
            self.assertEqual(recv_header, header)
            self.assertEqual(bytes(recv_payload), payload)

            net.send_frame_fd(left.fileno(), b"{}", b"", 2.0)
            recv_header, recv_payload = net.recv_frame_fd(right.fileno(), 2.0)
            self.assertEqual(recv_header, b"{}")
            self.assertEqual(len(recv_payload), 0)

            with self.assertRaises(TimeoutError):
                net.recv_frame_fd(right.fileno(), 0.02)

            right.sendall(struct.pack("!QQ", 1024 * 1024 * 1024, 0))
            with self.assertRaises(ValueError):
                net.recv_frame_fd(left.fileno(), 1.0)

            right.close()
            with self.assertRaises(EOFError):
                net.recv_frame_fd(left.fileno(), 1.0)
        finally:
            left.close()
            right.close()

    def test_python_protocol_fallback_when_native_missing(self) -> None:
        """Protocol framing remains functional using the pure-Python fallback."""
        left, right = socket.socketpair()
        try:
            with patch.object(transport, "_native", None):
                self.assertFalse(transport.native_available())
                sent = protocol.send_frame_counted(left, {"ok": True, "n": 3}, b"abcdef")
                header, payload, rx = protocol.recv_frame_counted(right)
            self.assertEqual(sent, rx)
            self.assertEqual(header, {"ok": True, "n": 3})
            self.assertEqual(payload, b"abcdef")
        finally:
            left.close()
            right.close()

    def test_wire_payload_views_slices_lifetime_and_staging_pool(self) -> None:
        """WirePayload preserves memory views, lease lifetimes, and pool reuse."""
        src = torch.arange(2048, dtype=torch.float32)
        payload = net.payload_from_tensor(src)
        self.assertEqual(len(payload), src.numel() * src.element_size())
        view = net.tensor_from_payload(payload)
        self.assertTrue(torch.equal(view.view(torch.float32), src))

        # Zero-copy view observes source mutations.
        src[0] = 123.0
        self.assertEqual(float(view.view(torch.float32)[0].item()), 123.0)

        # Snapshot copy is isolated from later source mutations.
        snapshot = net.payload_copy_from_tensor(src)
        src[0] = 456.0
        snap_t = net.tensor_from_payload(snapshot)
        self.assertEqual(float(snap_t.view(torch.float32)[0].item()), 123.0)
        del payload, view, snapshot
        gc.collect()
        self.assertEqual(float(snap_t.view(torch.float32)[0].item()), 123.0)

        # Sliced views share ownership safely after the parent is collected.
        data = net.payload_from_bytes(b"abcdefghij")
        sliced = data[2:6]
        del data
        gc.collect()
        self.assertEqual(bytes(sliced), b"cdef")
        # Release earlier lease holders before tightening the pool budget so
        # accounting is independent of test execution order.
        del snap_t, sliced
        gc.collect()

        # Small pool budget exercises reuse and fallback telemetry. Include any
        # still-live leases left by earlier tests in the base budget so the
        # assertions are deterministic regardless of test execution order.
        in_use_before = int(net.staging_stats()["in_use_bytes"])
        budget = in_use_before + 8192
        net.configure_staging_budget(budget)
        before = net.staging_stats()
        p1 = net.payload_from_bytes(b"x" * 4096)
        p2 = net.payload_from_bytes(b"y" * 4096)
        del p1, p2
        gc.collect()
        p3 = net.payload_from_bytes(b"z" * 4096)
        large_size = budget + 4096
        large = net.payload_from_bytes(b"q" * large_size)
        after = net.staging_stats()
        self.assertGreaterEqual(after["reuse_hits"], before["reuse_hits"] + 1)
        self.assertGreaterEqual(after["fallbacks"], before["fallbacks"] + 1)
        self.assertEqual(len(p3), 4096)
        self.assertEqual(len(large), large_size)
        del p3, large
        gc.collect()

    def test_lz4_encode_decode_and_validation(self) -> None:
        """LZ4 frames shrink compressible payloads, fall back safely, and reject corruption."""
        t = torch.zeros(20000, dtype=torch.float32)
        t[::7] = torch.arange(t[::7].numel(), dtype=torch.float32)
        raw = pack_tensor_payload(t, copy=True)
        header = {"shape": list(t.shape), "dtype": "float32"}
        enc_header, enc_payload = transport.encode_frame_payload(
            header,
            raw,
            compression=WireCompression.LZ4,
            wire_dtype=WireDtype.OFF,
            min_bytes=1024,
        )
        self.assertEqual(enc_header["wire"]["codec"], "lz4")
        self.assertEqual(enc_header["wire"]["raw_nbytes"], len(raw))
        self.assertLess(len(enc_payload), len(raw))
        dec_header, dec_payload = transport.decode_frame_payload(enc_header, enc_payload)
        self.assertNotIn("wire", dec_header)
        self.assertEqual(dec_header, header)
        self.assertTrue(torch.equal(unpack_tensor(dec_payload, header["shape"], header["dtype"]), t))

        # Incompressible payload falls back to raw and omits wire metadata.
        random_bytes = os.urandom(8192)
        unchanged_header, unchanged_payload = transport.encode_frame_payload(
            {},
            random_bytes,
            compression=WireCompression.LZ4,
            wire_dtype=WireDtype.OFF,
            min_bytes=1024,
        )
        self.assertNotIn("wire", unchanged_header)
        self.assertIs(unchanged_payload, random_bytes)

        with self.assertRaises(ValueError):
            net.lz4_decompress(net.payload_from_bytes(b"\xff"), 128)
        with self.assertRaises(ValueError):
            transport.decode_frame_payload({"wire": {"codec": "lz4", "raw_nbytes": 10}}, b"\x00")
        with self.assertRaises(ValueError):
            transport.decode_frame_payload({"wire": {"codec": "unknown"}}, b"abc")

    def test_bf16_fp8_wire_dtype_accuracy_and_reduction(self) -> None:
        """BF16/FP8 wire casting restores dtype/shape and reduces wire bytes."""
        t = torch.linspace(-7.0, 9.0, 8192, dtype=torch.float32)
        raw = pack_tensor_payload(t, copy=True)
        header = {"shape": list(t.shape), "dtype": "float32"}

        bf_header, bf_payload = transport.encode_frame_payload(
            header,
            raw,
            compression=WireCompression.OFF,
            wire_dtype=WireDtype.BF16,
            min_bytes=10**9,
        )
        self.assertEqual(bf_header["wire"]["wire_dtype"], "bf16")
        self.assertEqual(len(bf_payload), len(raw) // 2)
        bf_dec_header, bf_dec_payload = transport.decode_frame_payload(bf_header, bf_payload)
        bf_out = unpack_tensor(bf_dec_payload, bf_dec_header["shape"], bf_dec_header["dtype"])
        self.assertEqual(bf_out.dtype, torch.float32)
        self.assertEqual(tuple(bf_out.shape), tuple(t.shape))
        self.assertTrue(torch.allclose(bf_out, t, atol=0.08))

        fp8_header, fp8_payload = transport.encode_frame_payload(
            header,
            raw,
            compression=WireCompression.OFF,
            wire_dtype=WireDtype.FP8_E4M3FN,
            min_bytes=10**9,
        )
        self.assertEqual(fp8_header["wire"]["wire_dtype"], "fp8_e4m3fn")
        self.assertEqual(len(fp8_payload), len(raw) // 4)
        fp8_dec_header, fp8_dec_payload = transport.decode_frame_payload(fp8_header, fp8_payload)
        fp8_out = unpack_tensor(fp8_dec_payload, fp8_dec_header["shape"], fp8_dec_header["dtype"])
        self.assertEqual(fp8_out.dtype, torch.float32)
        max_err = float((fp8_out - t).abs().max().item())
        self.assertLess(max_err, 0.35)

        # Non-floating payloads skip wire dtype casting.
        int_t = torch.arange(64, dtype=torch.int32)
        int_raw = pack_tensor_payload(int_t, copy=True)
        int_header, int_payload = transport.encode_frame_payload(
            {"shape": list(int_t.shape), "dtype": "int32"},
            int_raw,
            compression=WireCompression.OFF,
            wire_dtype=WireDtype.BF16,
            min_bytes=10**9,
        )
        self.assertNotIn("wire", int_header)
        self.assertIs(int_payload, int_raw)

    def test_end_to_end_wire_codecs_and_negotiation(self) -> None:
        """Worker/client PUT/GET roundtrip negotiates and applies wire codecs."""
        worker = DensorWorker(
            name="wire-cpu",
            device=torch.device("cpu"),
            wire_compress="lz4",
            wire_dtype="bf16",
            staging_pool_bytes=2 * 1024 * 1024,
        )
        srv, port, _thread = _start_worker_server(worker)
        client = ClusterClient(
            [{"name": "wire-cpu", "host": "127.0.0.1", "port": port}],
            wire_compress="lz4",
            wire_dtype="bf16",
        )
        try:
            stats_before = transport.global_wire_stats()
            w = client.workers[0]
            w.ping()
            self.assertEqual(w.wire_stats()["wire_compress_negotiated"], "lz4")
            self.assertEqual(w.wire_stats()["wire_dtype_negotiated"], "bf16")

            t = torch.zeros(128, 128, dtype=torch.float32)
            t[0, :64] = torch.arange(64, dtype=torch.float32)
            t[64, :] = torch.arange(128, dtype=torch.float32) * 0.01
            raw = t.contiguous().view(torch.uint8).numpy().tobytes()
            resp, _ = w.call(
                {
                    "cmd": RpcCommand.PUT,
                    "shard_id": 1,
                    "shape": list(t.shape),
                    "dtype": "float32",
                },
                raw,
            )
            self.assertTrue(resp["ok"])
            get_resp, get_payload = w.call({"cmd": RpcCommand.GET, "shard_id": 1})
            self.assertTrue(get_resp["ok"])
            self.assertNotIn("wire", get_resp)
            out = unpack_tensor(get_payload, get_resp["shape"], get_resp["dtype"])
            self.assertEqual(tuple(out.shape), tuple(t.shape))
            self.assertEqual(out.dtype, torch.float32)
            self.assertTrue(torch.allclose(out, t, atol=0.05))

            stats_after = transport.global_wire_stats()
            self.assertGreater(
                stats_after["compressed_frames"],
                stats_before["compressed_frames"],
            )
            self.assertGreater(stats_after["decompress_frames"], stats_before["decompress_frames"])
            self.assertGreater(stats_after["cast_frames"], stats_before["cast_frames"])
            self.assertGreater(stats_after["staging"]["reuse_hits"], stats_before["staging"]["reuse_hits"])

            info = w.info()
            self.assertEqual(info["wire_compress"], "lz4")
            self.assertEqual(info["wire_dtype"], "bf16")
        finally:
            client.close()
            worker.close()
            srv.close()

    def test_legacy_worker_negotiation_falls_back_to_raw(self) -> None:
        """A worker without wire capabilities keeps the client on raw frames."""
        worker = DensorWorker(name="plain-cpu", device=torch.device("cpu"))
        srv, port, _thread = _start_worker_server(worker)
        client = ClusterClient(
            [{"name": "plain-cpu", "host": "127.0.0.1", "port": port}],
            wire_compress="lz4",
            wire_dtype="bf16",
        )
        try:
            w = client.workers[0]
            w.ping()
            self.assertEqual(w.wire_stats()["wire_compress_negotiated"], "off")
            self.assertEqual(w.wire_stats()["wire_dtype_negotiated"], "off")
            t = torch.arange(512, dtype=torch.float32)
            raw = t.contiguous().view(torch.uint8).numpy().tobytes()
            w.call(
                {
                    "cmd": RpcCommand.PUT,
                    "shard_id": 2,
                    "shape": list(t.shape),
                    "dtype": "float32",
                },
                raw,
            )
            resp, payload = w.call({"cmd": RpcCommand.GET, "shard_id": 2})
            out = unpack_tensor(payload, resp["shape"], resp["dtype"])
            self.assertTrue(torch.equal(out, t))
        finally:
            client.close()
            worker.close()
            srv.close()

    def test_worker_capabilities_and_info(self) -> None:
        """Worker PING/INFO expose configured wire capabilities."""
        worker = DensorWorker(
            name="cap-cpu",
            device=torch.device("cpu"),
            wire_compress=WireCompression.LZ4,
            wire_dtype=WireDtype.FP8_E5M2,
        )
        try:
            ping, _ = worker.handle({"cmd": RpcCommand.PING}, b"")
            self.assertEqual(ping["wire_capabilities"]["compression"], ["lz4"])
            self.assertEqual(ping["wire_capabilities"]["wire_dtypes"], ["fp8_e5m2"])
            info, _ = worker.handle({"cmd": RpcCommand.INFO}, b"")
            self.assertEqual(info["wire_compress"], "lz4")
            self.assertEqual(info["wire_dtype"], "fp8_e5m2")
        finally:
            worker.close()

    def test_resolve_configuration_aliases(self) -> None:
        """Configuration resolvers canonicalize flag values and reject unknowns."""
        self.assertEqual(transport.resolve_wire_compression("LZ4"), WireCompression.LZ4)
        self.assertEqual(transport.resolve_wire_compression("none"), WireCompression.OFF)
        self.assertEqual(transport.resolve_wire_dtype("float8_e4m3fn"), WireDtype.FP8_E4M3FN)
        self.assertEqual(transport.resolve_wire_dtype("off"), WireDtype.OFF)
        with self.assertRaises(ValueError):
            transport.resolve_wire_compression("gzip")
        with self.assertRaises(ValueError):
            transport.resolve_wire_dtype("int4")


if __name__ == "__main__":
    unittest.main()
