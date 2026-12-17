"""Tests for the native transport, pinned staging pool, and wire codecs."""

from __future__ import annotations

import gc
import json
import math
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
from densor.client import ClusterClient, WorkerClient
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
        del snap_t, sliced
        gc.collect()

        # Small pool budget exercises reuse and fallback telemetry.
        net.configure_staging_budget(8192)
        before = net.staging_stats()
        p1 = net.payload_from_bytes(b"x" * 4096)
        p2 = net.payload_from_bytes(b"y" * 4096)
        del p1, p2
        gc.collect()
        p3 = net.payload_from_bytes(b"z" * 4096)
        large = net.payload_from_bytes(b"q" * (256 * 1024))
        after = net.staging_stats()
        self.assertGreaterEqual(after["reuse_hits"], before["reuse_hits"] + 1)
        self.assertGreaterEqual(after["fallbacks"], before["fallbacks"] + 1)
        self.assertEqual(len(p3), 4096)
        self.assertEqual(len(large), 256 * 1024)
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

    def test_lz4_integer_overflow_and_zero_expected_guards(self) -> None:
        """LZ4 decompression rejects 2^64-1 raw_nbytes, non-empty zero-expected, and bad frames."""
        with self.assertRaises(ValueError):
            net.lz4_decompress(net.payload_from_bytes(b"\x10a"), (1 << 64) - 1)
        with self.assertRaises(ValueError):
            net.lz4_decompress(net.payload_from_bytes(b"\x10a"), 0)
        with self.assertRaises(ValueError):
            net.lz4_decompress(net.payload_from_bytes(b"\xf0" + b"\xff" * 8 + b"\x00"), 32)
        with self.assertRaises(ValueError):
            transport.decode_frame_payload(
                {"wire": {"codec": WireCompression.LZ4.value, "raw_nbytes": (1 << 64) - 1}},
                b"\x10a",
            )
        with self.assertRaises(ValueError):
            transport.decode_frame_payload(
                {"wire": {"codec": WireCompression.LZ4.value, "raw_nbytes": True}},
                b"\x10a",
            )

    def test_staging_budget_zero_evicts_and_prevents_reuse(self) -> None:
        """Setting staging budget to 0 frees idle and in-flight blocks on release without reuse."""
        net.configure_staging_budget(65536)
        inflight = net.payload_from_bytes(b"a" * 4096)
        idle = net.payload_from_bytes(b"b" * 4096)
        del idle
        gc.collect()

        net.configure_staging_budget(0)
        stats_mid = net.staging_stats()
        self.assertEqual(stats_mid["free_blocks"], 0)
        self.assertEqual(stats_mid["budget_bytes"], 0)
        freed_before = stats_mid["freed"]
        hits_before = stats_mid["reuse_hits"]

        del inflight
        gc.collect()
        stats_after_release = net.staging_stats()
        self.assertGreaterEqual(stats_after_release["freed"], freed_before + 1)
        self.assertEqual(stats_after_release["free_blocks"], 0)
        self.assertEqual(stats_after_release["allocated_bytes"], 0)

        fresh = net.payload_from_bytes(b"c" * 4096)
        self.assertEqual(net.staging_stats()["reuse_hits"], hits_before)
        del fresh
        gc.collect()

    def test_malformed_wire_frames_worker_and_reader_loop(self) -> None:
        """Malformed wire frames yield RPC errors in _serve_client and never hang _reader_loop."""
        worker = DensorWorker(name="malformed-cpu", device=torch.device("cpu"))
        left, right = socket.socketpair()
        srv_thread = threading.Thread(target=_serve_client, args=(right, worker), daemon=True)
        srv_thread.start()
        try:
            # Valid JSON header with seq + corrupt wire payload returns an error frame and keeps conn alive.
            bad_header = json.dumps(
                {"cmd": RpcCommand.PUT.value, "seq": 17, "wire": {"codec": "lz4", "raw_nbytes": 64}}
            ).encode("utf-8")
            net.send_frame_fd(left.fileno(), bad_header, b"\xff\xff", 2.0)
            resp_hdr_raw, _ = net.recv_frame_fd(left.fileno(), 2.0)
            resp_hdr = json.loads(resp_hdr_raw.decode("utf-8"))
            self.assertFalse(resp_hdr["ok"])
            self.assertEqual(resp_hdr["seq"], 17)

            # Corrupt framing length closes the server loop cleanly without crashing.
            left.sendall(struct.pack("!QQ", 1024 * 1024 * 1024, 0))
            srv_thread.join(timeout=2.0)
            self.assertFalse(srv_thread.is_alive())
        finally:
            left.close()
            right.close()
            worker.close()

        # _reader_loop settles inflight commands with an error instead of hanging on malformed wire responses.
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        port = int(srv.getsockname()[1])

        def _bad_server() -> None:
            """Accept one connection and reply with malformed wire metadata."""
            conn, _ = srv.accept()
            try:
                _ = protocol.recv_raw_frame(conn)
                protocol.send_frame(
                    conn,
                    {"ok": True, "seq": 1, "wire": {"codec": "lz4", "raw_nbytes": 999}},
                    b"\xff",
                )
            finally:
                conn.close()

        bad_thread = threading.Thread(target=_bad_server, daemon=True)
        bad_thread.start()
        wc = WorkerClient("127.0.0.1", port, name="bad-wire-peer", timeout=2.0)
        try:
            wc.enqueue({"cmd": RpcCommand.PING})
            with self.assertRaises(ValueError):
                wc.flush()
        finally:
            wc.close()
            bad_thread.join(timeout=2.0)
            srv.close()

    def test_fp8_nonfinite_and_tiny_float64_roundtrip(self) -> None:
        """FP8 E4M3FN maps Inf to NaN and handles subnormal-scale float64 without NaN corruption."""
        src = torch.tensor([0.0, 1e-308, -1e-308], dtype=torch.float64)
        raw = net.payload_from_tensor(src)
        casted, scale = net.cast_to_wire(raw, "float64", WireDtype.FP8_E4M3FN.value)
        self.assertGreater(scale, 0.0)
        self.assertTrue(math.isfinite(scale))
        restored_raw = net.cast_from_wire(casted, WireDtype.FP8_E4M3FN.value, "float64", scale)
        restored = unpack_tensor(restored_raw, [3], "float64")
        self.assertFalse(bool(torch.isnan(restored).any().item()))
        self.assertEqual(float(restored[0].item()), 0.0)
        self.assertAlmostEqual(float(restored[1].item()), 1e-308, delta=1e-309)
        self.assertAlmostEqual(float(restored[2].item()), -1e-308, delta=1e-309)

        nonfinite = torch.tensor([1.0, float("inf"), float("-inf"), float("nan")], dtype=torch.float32)
        nf_casted, nf_scale = net.cast_to_wire(
            net.payload_from_tensor(nonfinite),
            "float32",
            WireDtype.FP8_E4M3FN.value,
        )
        nf_out = unpack_tensor(
            net.cast_from_wire(nf_casted, WireDtype.FP8_E4M3FN.value, "float32", nf_scale),
            [4],
            "float32",
        )
        self.assertAlmostEqual(float(nf_out[0].item()), 1.0, delta=0.1)
        self.assertTrue(bool(torch.isnan(nf_out[1]).item()))
        self.assertTrue(bool(torch.isnan(nf_out[2]).item()))
        self.assertTrue(bool(torch.isnan(nf_out[3]).item()))

        with self.assertRaises(ValueError):
            net.cast_from_wire(nf_casted, WireDtype.FP8_E4M3FN.value, "float32", 0.0)
        with self.assertRaises(ValueError):
            net.cast_from_wire(nf_casted, WireDtype.FP8_E4M3FN.value, "float32", -1.0)

    def test_bf16_wire_dtype_skips_float16_and_bfloat16(self) -> None:
        """16-bit floats are never cast or lossy-converted when wire_dtype='bf16'."""
        for dt, dt_name in ((torch.float16, "float16"), (torch.bfloat16, "bfloat16")):
            t = torch.linspace(-3.0, 3.0, 256, dtype=dt)
            raw = pack_tensor_payload(t, copy=True)
            hdr = {"shape": list(t.shape), "dtype": dt_name}
            enc_hdr, enc_payload = transport.encode_frame_payload(
                hdr,
                raw,
                compression=WireCompression.OFF,
                wire_dtype=WireDtype.BF16,
                min_bytes=10**9,
            )
            self.assertNotIn("wire", enc_hdr)
            self.assertIs(enc_payload, raw)

    def test_unpack_tensor_validation_and_misaligned_slice(self) -> None:
        """unpack_tensor rejects mismatched lengths and clones misaligned WirePayload views."""
        with self.assertRaises(ValueError):
            unpack_tensor(b"", [4], "float32")
        with self.assertRaises(ValueError):
            unpack_tensor(net.payload_from_bytes(b""), [4], "float32")
        with self.assertRaises(ValueError):
            unpack_tensor(b"\x00\x00\x00\x00", [0], "float32")

        src = torch.tensor([1.5, -2.5, 3.25], dtype=torch.float32)
        raw_bytes = b"\xaa" + src.view(torch.uint8).numpy().tobytes()
        payload = net.payload_from_bytes(raw_bytes)
        misaligned = payload[1:]
        unpacked = unpack_tensor(misaligned, [3], "float32")
        self.assertTrue(torch.equal(unpacked, src))

    def test_payload_from_tensor_neg_view_and_readonly_buffer(self) -> None:
        """Zero-copy payload_from_tensor exposes readonly buffer and materializes _neg_view."""
        t = torch.arange(8, dtype=torch.float32)
        zp = net.payload_from_tensor(t)
        mv = memoryview(zp)
        self.assertTrue(mv.readonly)
        mv.release()

        neg_t = t._neg_view()
        neg_p = net.payload_from_tensor(neg_t)
        self.assertTrue(torch.equal(unpack_tensor(neg_p, [8], "float32"), -t))

    def test_resolve_staging_pool_bytes_human_readable(self) -> None:
        """DENSOR_STAGING_POOL_BYTES supports human-readable size strings like '128MiB'."""
        with patch.dict(os.environ, {"DENSOR_STAGING_POOL_BYTES": "128MiB"}):
            self.assertEqual(transport.resolve_staging_pool_bytes(), 128 * 1024 * 1024)

    def test_cpu_worker_put_does_not_exhaust_staging_pool(self) -> None:
        """Long-lived CPU worker shards clone staging payloads so pool memory stays reusable."""
        budget = 64 * 1024
        worker = DensorWorker(name="cpu-pool-check", device=torch.device("cpu"), staging_pool_bytes=budget)
        srv, port, _thread = _start_worker_server(worker)
        client = ClusterClient([{"name": "cpu-pool-check", "host": "127.0.0.1", "port": port}])
        try:
            w = client.workers[0]
            for sid in range(1, 9):
                t = torch.full((8192,), float(sid), dtype=torch.float32)  # 32 KiB each (256 KiB total > 64 KiB)
                raw = t.contiguous().view(torch.uint8).numpy().tobytes()
                resp, _ = w.call(
                    {"cmd": RpcCommand.PUT, "shard_id": sid, "shape": [8192], "dtype": "float32"},
                    raw,
                )
                self.assertTrue(resp["ok"])
            gc.collect()
            stats = net.staging_stats()
            self.assertEqual(stats["in_use_bytes"], 0)
            self.assertLessEqual(stats["allocated_bytes"], budget)
            self.assertEqual(float(worker.store[1][0].item()), 1.0)
            self.assertEqual(float(worker.store[8][0].item()), 8.0)
        finally:
            client.close()
            worker.close()
            srv.close()

    def test_none_staging_pool_bytes_does_not_clobber_global_budget(self) -> None:
        """Constructing WorkerClient or DensorWorker with staging_pool_bytes=None preserves budget."""
        transport.configure_staging_pool(123456)
        wc = WorkerClient("127.0.0.1", 1, staging_pool_bytes=None)
        self.assertEqual(net.staging_stats()["budget_bytes"], 123456)
        wc.close()

        worker = DensorWorker(name="preserve-budget", device=torch.device("cpu"), staging_pool_bytes=None)
        try:
            self.assertEqual(net.staging_stats()["budget_bytes"], 123456)
        finally:
            worker.close()


if __name__ == "__main__":
    unittest.main()
