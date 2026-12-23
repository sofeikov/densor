"""Tests for multi-host safetensors HTTP Range reads, S3/HF resolution, and P2P scatter."""

from __future__ import annotations

import gc
import http.server
import json
import os
import re
import socketserver
import struct
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from typing import Any, cast
from unittest import mock

import torch
from safetensors.torch import save_file
from typer.testing import CliRunner

import densor
from densor import safetensors_http
from densor.enums import (
    Backend,
    MemoryTier,
    RpcCommand,
    SafetensorsScatterMode,
)
from densor.judge.cluster import LocalCluster
from densor.safetensors_http import (
    HttpRangeClient,
    HttpRangeError,
    HttpRangeNotSupportedError,
    RangeRequest,
    coalesce_byte_ranges,
    parse_allowed_http_hosts,
    redact_url,
    resolve_http_index_urls,
    resolve_s3_safetensors_urls,
    validate_http_url,
)
from densor.safetensors_loader import (
    load_safetensors,
    parse_safetensors_header_http,
)
from densor.worker import DensorWorker
from densor.worker import cli as worker_cli

_RANGE_RE = re.compile(r"^bytes=(\d+)-(\d*)$")


class _RangeServerState:
    """Thread-safe recorder and mode switcher for the local HTTP Range test server."""

    def __init__(self, root: Path) -> None:
        """Initialize server state rooted at ``root``.

        Args:
            root: Directory containing files served over HTTP.
        """
        self.root: Path = root
        self.lock: threading.Lock = threading.Lock()
        self.requests: list[tuple[str, str | None, int, dict[str, str]]] = []
        self.bytes_served: int = 0
        self.disable_range: bool = False
        self.redirect_map: dict[str, tuple[int, str]] = {}
        self.return_416_on_clamp: bool = False
        # For each of the next requests: how many bytes of the body the server sends before it closes the connection.
        # A negative number is a status without a body, and 0 is no answer at all.
        self.breaks: list[int] = []

    def reset(self) -> None:
        """Clear recorded request telemetry and byte counts."""
        with self.lock:
            self.requests.clear()
            self.bytes_served = 0

    def record(self, path: str, range_hdr: str | None, status: int, nbytes: int, headers: dict[str, str]) -> None:
        """Record one handled HTTP request.

        Args:
            path: Requested URL path.
            range_hdr: Value of the incoming ``Range`` header, if present.
            status: HTTP status code returned.
            nbytes: Payload byte count written to the response body.
            headers: Incoming lowercased headers dictionary.
        """
        with self.lock:
            self.requests.append((path, range_hdr, status, headers))
            self.bytes_served += nbytes


class _ThreadingRangeServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    """Multi-threaded HTTP test server supporting persistent HTTP/1.1 Range reads."""

    daemon_threads: bool = True
    allow_reuse_address: bool = True

    def __init__(self, server_address: tuple[str, int], state: _RangeServerState) -> None:
        """Initialize the server with shared ``state``.

        Args:
            server_address: Bind ``(host, port)`` tuple.
            state: Shared :class:`_RangeServerState` controller.
        """
        self.state: _RangeServerState = state
        super().__init__(server_address, _RangeRequestHandler)


class _RangeRequestHandler(http.server.BaseHTTPRequestHandler):
    """HTTP/1.1 handler serving exact byte ranges, redirects, and header inspection."""

    protocol_version: str = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Silence stdlib HTTP access logs during unit tests.

        Args:
            format: Format string.
            *args: Format arguments.
        """

    def do_GET(self) -> None:  # noqa: N802
        """Serve GET requests with optional ``Range`` and redirect rules."""
        server = cast(_ThreadingRangeServer, self.server)
        state = server.state
        path = self.path.split("?", 1)[0]
        hdrs = {k.lower(): v for k, v in self.headers.items()}
        range_hdr = hdrs.get("range")

        if path in state.redirect_map:
            code, target = state.redirect_map[path]
            state.record(path, range_hdr, code, 0, hdrs)
            self.send_response(code)
            self.send_header("Location", target)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        rel = path.lstrip("/")
        file_path = (state.root / rel).resolve()
        if not file_path.is_relative_to(state.root.resolve()) or not file_path.is_file():
            state.record(path, range_hdr, 404, 0, hdrs)
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        size = file_path.stat().st_size
        with state.lock:
            broken = state.breaks.pop(0) if state.breaks else None
        if broken is not None and broken <= 0:
            state.record(path, range_hdr, -broken, 0, hdrs)
            self.close_connection = True
            if broken < 0:
                self.send_response(-broken)
                self.send_header("Content-Length", "0")
                self.end_headers()
            return
        if range_hdr and not state.disable_range:
            m = _RANGE_RE.match(range_hdr.strip())
            if not m:
                state.record(path, range_hdr, 416, 0, hdrs)
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start = int(m.group(1))
            end_str = m.group(2)
            req_end = int(end_str) if end_str else size - 1
            if state.return_416_on_clamp and req_end >= size:
                state.record(path, range_hdr, 416, 0, hdrs)
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if start >= size or req_end < start:
                state.record(path, range_hdr, 416, 0, hdrs)
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            end = min(req_end, size - 1)
            length = end - start + 1
            with file_path.open("rb") as fh:
                fh.seek(start)
                body = fh.read(length)
            state.record(path, range_hdr, 206, len(body), hdrs)
            self.send_response(206)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[:broken])
            self.close_connection = broken is not None
            return

        body = file_path.read_bytes()
        state.record(path, range_hdr, 200, len(body), hdrs)
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _start_range_server(root: Path) -> tuple[_ThreadingRangeServer, _RangeServerState, str]:
    """Start an ephemeral localhost HTTP Range server in a daemon thread.

    Args:
        root: Directory to serve.

    Returns:
        Tuple of ``(server, state, base_url)``.
    """
    state = _RangeServerState(root)
    server = _ThreadingRangeServer(("127.0.0.1", 0), state)
    host, port = server.server_address[0], int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, state, f"http://{host}:{port}"


def _reset_runtime() -> None:
    """Shut down and clear any active global Densor runtime cluster state."""
    try:
        densor.RUNTIME.shutdown()
    except Exception:
        pass
    densor.RUNTIME._cluster = None
    densor.RUNTIME._p2p_controller = None
    densor.RUNTIME._storages.clear()


class SafetensorsHttpHelpersTests(unittest.TestCase):
    """Unit tests for URL validation, redaction, coalescing, header parsing, and S3/index helpers."""

    def test_url_validation_allowlist_and_redaction(self) -> None:
        """Validate scheme checks, metadata IP blocking, host wildcards, and URL redaction."""
        self.assertEqual(
            redact_url("https://user:pass@bucket.s3.amazonaws.com/model.safetensors?X-Amz-Signature=secret#frag"),
            "https://bucket.s3.amazonaws.com/model.safetensors",
        )
        self.assertEqual(parse_allowed_http_hosts("*.HuggingFace.CO, 127.0.0.1 "), ("*.huggingface.co", "127.0.0.1"))
        validate_http_url("https://cdn.huggingface.co/file.safetensors", allowed_http_hosts=["*.huggingface.co"])
        validate_http_url("https://huggingface.co/file.safetensors", allowed_http_hosts=["*.huggingface.co"])

        with self.assertRaises(PermissionError):
            validate_http_url("file:///etc/passwd")
        with self.assertRaises(PermissionError):
            validate_http_url("http://169.254.169.254/latest/meta-data/")
        with self.assertRaises(PermissionError):
            validate_http_url("https://evil.example.com/model.safetensors", allowed_http_hosts=["*.huggingface.co"])

        # Explicit allowlist permits link-local if operator explicitly opts in.
        validate_http_url("http://169.254.169.254/meta", allowed_http_hosts=["169.254.169.254"])

    def test_coalesce_byte_ranges(self) -> None:
        """Adjacent small ranges merge while large disjoint spans stay separate."""
        reqs = [
            RangeRequest(key=1, byte_start=100, byte_end=200),
            RangeRequest(key=2, byte_start=250, byte_end=400),
            RangeRequest(key=3, byte_start=200_000, byte_end=200_500),
            RangeRequest(key=4, byte_start=300_000, byte_end=450_000),
        ]
        spans = coalesce_byte_ranges(reqs, merge_gap_bytes=1024, max_span_bytes=64 * 1024)
        self.assertEqual(len(spans), 3)
        self.assertEqual((spans[0].byte_start, spans[0].byte_end), (100, 400))
        self.assertEqual([r.key for r in spans[0].items], [1, 2])
        self.assertEqual((spans[1].byte_start, spans[1].byte_end), (200_000, 200_500))
        self.assertEqual((spans[2].byte_start, spans[2].byte_end), (300_000, 450_000))

    def test_http_header_parsing_single_probe_large_header_and_416(self) -> None:
        """Verify single-probe fast path, >64 KiB header second read, 416 clamping, and invalid rejection."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            small = root / "small.safetensors"
            save_file({"w": torch.arange(16, dtype=torch.float32).reshape(4, 4)}, str(small))

            # Craft a valid safetensors file with a >64 KiB JSON header (padded metadata).
            big_hdr_path = root / "big_hdr.safetensors"
            t_bytes = torch.ones((4, 4), dtype=torch.float32).view(torch.uint8).numpy().tobytes()
            hdr_obj = {
                "__metadata__": {"pad": "x" * 70_000},
                "w": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, len(t_bytes)]},
            }
            hdr_bytes = json.dumps(hdr_obj).encode("utf-8")
            big_hdr_path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + t_bytes)

            bad_hdr = root / "bad_hdr.safetensors"
            bad_hdr.write_bytes(struct.pack("<Q", 200 * 1024 * 1024) + b"{}")

            srv, state, base_url = _start_range_server(root)
            client = HttpRangeClient()
            try:
                # 1. Single probe + 416 clamp retry.
                state.return_416_on_clamp = True
                _, infos, total = parse_safetensors_header_http(f"{base_url}/small.safetensors", client=client)
                self.assertEqual(total, small.stat().st_size)
                self.assertEqual(infos[0].name, "w")
                self.assertEqual(infos[0].shape, (4, 4))
                state.return_416_on_clamp = False

                # 2. >64 KiB header triggers exactly two Range requests.
                state.reset()
                _, big_infos, big_total = parse_safetensors_header_http(
                    f"{base_url}/big_hdr.safetensors", client=client
                )
                self.assertEqual(big_total, big_hdr_path.stat().st_size)
                self.assertEqual(big_infos[0].name, "w")
                self.assertEqual(len(state.requests), 2)

                # 3. Oversized declared header rejected.
                with self.assertRaises(ValueError):
                    parse_safetensors_header_http(f"{base_url}/bad_hdr.safetensors", client=client)

                # 4. No-Range server raises HttpRangeNotSupportedError on body fetch.
                state.disable_range = True
                with self.assertRaises(HttpRangeNotSupportedError):
                    client.fetch_range(f"{base_url}/small.safetensors", 16, 48)
                state.disable_range = False
            finally:
                client.close()
                srv.shutdown()
                srv.server_close()

    def test_stream_continues_after_a_break(self) -> None:
        """A stream that stops goes on at the same byte, and each byte arrives once."""
        data = bytes(torch.randint(0, 256, (1 << 20,), dtype=torch.uint8).tolist())
        chunk = 64 * 1024
        cases = (
            ("no answer", [0], [0, 0]),
            ("server is busy", [-503, -429], [0, 0, 0]),
            ("in the middle", [3 * chunk + 5, 0, 2 * chunk], [0, 3 * chunk + 5, 3 * chunk + 5, 5 * chunk + 5]),
            # Each part has new data, so the breaks do not count together.
            ("many breaks", [chunk] * 8, [chunk * i for i in range(9)]),
        )
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(safetensors_http, "_STREAM_BACKOFF_S", (0.0, 0.0, 0.0)):
            (Path(folder) / "x.bin").write_bytes(data)
            server, state, base = _start_range_server(Path(folder))
            client = HttpRangeClient(timeout_s=5)
            try:
                for name, breaks, starts in cases:
                    with self.subTest(case=name), self.assertLogs("densor.safetensors_http", "WARNING"):
                        state.reset()
                        state.breaks = list(breaks)
                        got = bytearray()
                        self.assertEqual(client.fetch_range_into(f"{base}/x.bin", 10, len(data), got.extend, chunk_size=chunk), len(data) - 10)
                        self.assertEqual(bytes(got), data[10:])
                        self.assertEqual([r[1] for r in state.requests], [f"bytes={10 + s}-{len(data) - 1}" for s in starts])
                state.reset()
                state.breaks = [0] * 9
                with self.assertRaisesRegex(HttpRangeError, "after 0 of 100 bytes and 4 attempts"):
                    client.fetch_range_into(f"{base}/x.bin", 0, 100, bytearray().extend)
                self.assertEqual(len(state.requests), 4)
                # An error of the receiver is not a break, also if it has the type of one.
                state.reset()
                state.breaks = []
                with self.assertRaisesRegex(OSError, "disk is full"):
                    client.fetch_range_into(f"{base}/x.bin", 0, 100, mock.Mock(side_effect=OSError("disk is full")))
                with self.assertRaisesRegex(HttpRangeError, "HTTP 404"):
                    client.fetch_range_into(f"{base}/missing.bin", 0, 100, bytearray().extend)
                self.assertEqual(len(state.requests), 2)
            finally:
                client.close()
                server.shutdown()
                server.server_close()

    def test_http_index_resolution_and_security(self) -> None:
        """Index resolution handles valid shards and rejects traversal or cross-origin paths."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "ok.index.json").write_text(
                json.dumps({"weight_map": {"a": "part-001.safetensors", "b": "part-002.safetensors"}}),
                encoding="utf-8",
            )
            (root / "trav.index.json").write_text(
                json.dumps({"weight_map": {"a": "../escape.safetensors"}}),
                encoding="utf-8",
            )
            (root / "abs.index.json").write_text(
                json.dumps({"weight_map": {"a": "https://evil.example.com/a.safetensors"}}),
                encoding="utf-8",
            )
            srv, _state, base_url = _start_range_server(root)
            client = HttpRangeClient()
            try:
                urls = resolve_http_index_urls(f"{base_url}/ok.index.json", client=client)
                self.assertEqual(
                    urls,
                    [f"{base_url}/part-001.safetensors", f"{base_url}/part-002.safetensors"],
                )
                with self.assertRaises(ValueError):
                    resolve_http_index_urls(f"{base_url}/trav.index.json", client=client)
                with self.assertRaises(ValueError):
                    resolve_http_index_urls(f"{base_url}/abs.index.json", client=client)
            finally:
                client.close()
                srv.shutdown()
                srv.server_close()

    def test_s3_resolution_mocked_boto3_and_missing_boto3(self) -> None:
        """Verify lazy S3 resolution for single shard, index, prefix+variant, and missing boto3."""
        # 1. Missing boto3 gives clear RuntimeError.
        with mock.patch("importlib.import_module", side_effect=ImportError("no boto3")):
            with self.assertRaises(RuntimeError) as ctx:
                resolve_s3_safetensors_urls("s3://my-bucket/model.safetensors")
            self.assertIn("boto3", str(ctx.exception))

        # 2. Mocked boto3 client.
        fake_index = json.dumps({"weight_map": {"w0": "shard-0.safetensors", "w1": "shard-1.safetensors"}}).encode()

        class _FakeBody:
            def read(self) -> bytes:
                return fake_index

        class _FakeS3Client:
            def generate_presigned_url(self, op: str, *, Params: dict[str, Any], ExpiresIn: int) -> str:
                assert op == "get_object"
                assert ExpiresIn >= 60
                return f"https://{Params['Bucket']}.s3.example.com/{Params['Key']}?sig=ok"

            def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
                return {"Body": _FakeBody()}

            def list_objects_v2(self, *, Bucket: str, Prefix: str, ContinuationToken: str | None = None) -> dict[str, Any]:
                return {
                    "Contents": [
                        {"Key": f"{Prefix}model.fp16.safetensors"},
                        {"Key": f"{Prefix}model.safetensors.index.json"},
                    ],
                    "IsTruncated": False,
                }

        fake_boto3: Any = types.ModuleType("boto3")
        fake_boto3.client = lambda service: _FakeS3Client()
        with mock.patch.dict(sys.modules, {"boto3": fake_boto3}):
            single = resolve_s3_safetensors_urls("s3://bkt/dir/model.safetensors")
            self.assertEqual(len(single), 1)
            self.assertTrue(single[0][1].startswith("https://bkt.s3.example.com/dir/model.safetensors"))

            idx = resolve_s3_safetensors_urls("s3://bkt/dir/")
            self.assertEqual([u[0] for u in idx], ["s3://bkt/dir/shard-0.safetensors", "s3://bkt/dir/shard-1.safetensors"])

            var = resolve_s3_safetensors_urls("s3://bkt/dir/", variant="fp16")
            self.assertEqual(var[0][0], "s3://bkt/dir/model.fp16.safetensors")


class SafetensorsHttpRangeClusterTests(unittest.TestCase):
    """End-to-end multi-worker HTTP Range and security integration tests."""

    def tearDown(self) -> None:
        """Reset global runtime state after each test."""
        _reset_runtime()

    def test_multi_worker_http_range_parity_dtypes_and_byte_efficiency(self) -> None:
        """Each worker fetches only its 1/N byte slice with exact parity across dtypes and casting."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard = root / "model.safetensors"
            tensors: dict[str, torch.Tensor] = {
                "big_f32": torch.arange(192 * 16, dtype=torch.float32).reshape(192, 16) / 7.0,
                "bf16": torch.randn(48, 8, dtype=torch.bfloat16),
                "fp8": torch.randint(-8, 8, (32, 8), dtype=torch.int8).to(torch.float8_e4m3fn),
                "idx": torch.arange(30, dtype=torch.int64),
                "scalar": torch.tensor(3.25, dtype=torch.float32),
                "empty": torch.empty((0, 8), dtype=torch.float32),
            }
            save_file(tensors, str(shard))
            file_size = shard.stat().st_size

            srv, state, base_url = _start_range_server(root)
            try:
                with (
                    mock.patch.dict(os.environ, {"DENSOR_HTTP_RANGE_MERGE_GAP_BYTES": "0"}),
                    LocalCluster(num_workers=3, device=Backend.CPU) as lc,
                ):
                    state.reset()
                    loaded = load_safetensors(
                        f"{base_url}/model.safetensors",
                        dtype=torch.bfloat16,
                    )
                    self.assertEqual(set(loaded.keys()), set(tensors.keys()))
                    for name, ref in tensors.items():
                        got = loaded[name].cpu()
                        if name == "big_f32" or name == "scalar":
                            self.assertEqual(got.dtype, torch.bfloat16)
                            self.assertTrue(torch.equal(got, ref.to(torch.bfloat16)))
                        elif name == "empty":
                            self.assertEqual(got.dtype, torch.bfloat16)
                            self.assertEqual(tuple(got.shape), (0, 8))
                        elif name == "fp8":
                            self.assertEqual(got.dtype, torch.float8_e4m3fn)
                            self.assertTrue(torch.equal(got.view(torch.uint8), ref.view(torch.uint8)))
                        else:
                            self.assertEqual(got.dtype, ref.dtype)
                            self.assertTrue(torch.equal(got, ref))

                    # Workers fetched telemetry bytes matching only their assigned slices.
                    worker_range_bytes = [w.http_range_bytes for w in lc.workers]
                    self.assertTrue(all(b > 0 for b in worker_range_bytes))
                    # Total worker range bytes must be strictly less than N * file_size (actually ~1x data).
                    self.assertLessEqual(sum(worker_range_bytes), file_size)
                    self.assertTrue(all(b < file_size for b in worker_range_bytes))
                    # Each Range request included Accept-Encoding: identity.
                    self.assertTrue(all(req[3].get("accept-encoding") == "identity" for req in state.requests))
            finally:
                srv.shutdown()
                srv.server_close()

    def test_redirect_strips_auth_on_cross_origin_and_host_allowlist(self) -> None:
        """Cross-origin redirect strips Authorization; worker host allowlist blocks disallowed targets."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard = root / "w.safetensors"
            w_t = torch.arange(64 * 8, dtype=torch.float32).reshape(64, 8)
            save_file({"w": w_t}, str(shard))

            srv_a, state_a, url_a = _start_range_server(root)
            srv_b, state_b, url_b = _start_range_server(root)
            try:
                state_a.redirect_map["/redir.safetensors"] = (302, f"{url_b}/w.safetensors")
                client = HttpRangeClient()
                try:
                    # Header parse follows redirect and strips Authorization on origin change.
                    _, infos, _ = parse_safetensors_header_http(
                        f"{url_a}/redir.safetensors",
                        headers={"Authorization": "Bearer secret-token"},
                        client=client,
                    )
                    self.assertEqual(infos[0].name, "w")
                    self.assertTrue(state_b.requests)
                    self.assertNotIn("authorization", state_b.requests[0][3])
                finally:
                    client.close()

                # Worker allowlist blocks redirect to non-allowlisted host.
                w = DensorWorker(
                    name="restricted",
                    device=torch.device(Backend.CPU),
                    allowed_http_hosts=["example.org"],
                )
                try:
                    with self.assertRaises(PermissionError):
                        w.handle(
                            {
                                "cmd": RpcCommand.LOAD_SHARDS,
                                "shards": [
                                    {
                                        "shard_id": 1,
                                        "path": "",
                                        "name": "w",
                                        "start": 0,
                                        "end": 64,
                                        "shape": [64, 8],
                                        "dtype": "float32",
                                        "http_url": f"{url_b}/w.safetensors",
                                        "byte_start": 0,
                                        "byte_end": 64,
                                    }
                                ],
                            },
                            b"",
                        )
                finally:
                    w.close()
            finally:
                srv_a.shutdown()
                srv_a.server_close()
                srv_b.shutdown()
                srv_b.server_close()

    def test_oversized_http_range_streams_into_tier2_nvme(self) -> None:
        """Oversized HTTP Range shard exceeding max_span_bytes streams directly into Tier-2 NVMe."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nvme_dir = root / "nvme"
            shard = root / "large.safetensors"
            w_t = torch.arange(256 * 128, dtype=torch.float32).reshape(256, 128)  # 128 KiB
            save_file({"w": w_t}, str(shard))
            srv, state, base_url = _start_range_server(root)
            try:
                with mock.patch.dict(os.environ, {"DENSOR_HTTP_RANGE_MAX_SPAN_BYTES": str(64 * 1024)}):
                    with LocalCluster(
                        num_workers=1,
                        device=Backend.CPU,
                        vram_budget=0,
                        ram_budget=0,
                        nvme_cache_dir=str(nvme_dir),
                    ) as lc:
                        state.reset()
                        loaded = load_safetensors(f"{base_url}/large.safetensors", tier=MemoryTier.TIER2)
                        self.assertTrue(torch.equal(loaded["w"].cpu(), w_t))
                        self.assertGreater(lc.workers[0].store.tier2_bytes(), 0)
                        self.assertGreater(lc.workers[0].http_range_bytes, 64 * 1024)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_cached_repo_without_its_unused_files(self) -> None:
        """A second copy of the weights that is not in the cache does not stop the load of the model."""
        weights = torch.arange(8.0).view(2, 4)
        for sharded in (False, True):
            with self.subTest(sharded=sharded), tempfile.TemporaryDirectory() as td:
                name = "model-00001-of-00001.safetensors" if sharded else "model.safetensors"
                save_file({"w": weights}, f"{td}/{name}")
                if sharded:
                    Path(td, "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": name}}))
                fake_hf: Any = types.ModuleType("huggingface_hub")
                fake_hf.snapshot_download = mock.Mock(side_effect=FileNotFoundError("consolidated.safetensors is missing"))

                def _find(_repo: str, file: str, _td: str = td, **_: Any) -> str | None:
                    """Return the path of a cached file."""
                    return f"{_td}/{file}" if Path(_td, file).exists() else None

                fake_hf.try_to_load_from_cache = _find
                with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}), LocalCluster(num_workers=1, device=Backend.CPU):
                    loaded = load_safetensors("org/fake-model", local_files_only=True)
                    self.assertTrue(torch.equal(loaded["w"].cpu(), weights))
                    with self.assertRaisesRegex(FileNotFoundError, "consolidated"):
                        load_safetensors("org/fake-model", local_files_only=True, variant="fp16")

    def test_hf_repo_uses_http_range_without_full_download(self) -> None:
        """Un-cached HF repo IDs use HfApi + hf_hub_url + HTTP Range without snapshot_download."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard = root / "model.safetensors"
            w_t = torch.arange(64 * 8, dtype=torch.float32).reshape(64, 8)
            save_file({"w": w_t}, str(shard))
            srv, state, base_url = _start_range_server(root)
            try:
                fake_hf: Any = types.ModuleType("huggingface_hub")

                class _FakeApi:
                    def __init__(self, token: Any = None) -> None:
                        self.token = token

                    def list_repo_files(self, *, repo_id: str, revision: str | None = None) -> list[str]:
                        return ["config.json", "model.safetensors"]

                def _fake_snapshot_download(**kwargs: Any) -> str:
                    if kwargs.get("local_files_only"):
                        raise FileNotFoundError("not cached")
                    raise AssertionError("snapshot_download must not be called for remote HTTP Range")

                fake_hf.HfApi = _FakeApi
                fake_hf.snapshot_download = _fake_snapshot_download
                fake_hf.hf_hub_url = lambda *, repo_id, filename, revision=None: f"{base_url}/{filename}"
                fake_hf.hf_hub_download = mock.Mock(side_effect=AssertionError("hf_hub_download must not be called"))

                with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
                    with LocalCluster(num_workers=2, device=Backend.CPU) as lc:
                        state.reset()
                        loaded = load_safetensors("org/fake-model")
                        self.assertTrue(torch.equal(loaded["w"].cpu(), w_t))
                        self.assertTrue(all(w.http_range_bytes > 0 for w in lc.workers))
                        fake_hf.hf_hub_download.assert_not_called()
            finally:
                srv.shutdown()
                srv.server_close()

    def test_non_loopback_guard_blocks_local_but_allows_validated_http_url(self) -> None:
        """Non-loopback workers fail closed on local/HF-only reads while allowing validated http_url."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard = root / "model.safetensors"
            w_t = torch.arange(16 * 4, dtype=torch.float32).reshape(16, 4)
            save_file({"w": w_t}, str(shard))
            srv, _state, base_url = _start_range_server(root)
            client = HttpRangeClient()
            try:
                _, infos, _ = parse_safetensors_header_http(f"{base_url}/model.safetensors", client=client)
                info = infos[0]
                w = DensorWorker(
                    name="non-loopback",
                    device=torch.device(Backend.CPU),
                    require_allowed_load_roots=True,
                    allowed_http_hosts=["127.0.0.1"],
                )
                try:
                    # Local-only descriptor still fails closed.
                    with self.assertRaises(PermissionError):
                        w.handle(
                            {
                                "cmd": RpcCommand.LOAD_SHARDS,
                                "shards": [
                                    {
                                        "shard_id": 1,
                                        "path": str(shard),
                                        "name": "w",
                                        "start": 0,
                                        "end": 16,
                                        "shape": [16, 4],
                                        "dtype": "float32",
                                    }
                                ],
                            },
                            b"",
                        )
                    # Validated HTTP Range descriptor succeeds without touching local filesystem.
                    with mock.patch.object(Path, "exists", side_effect=AssertionError("must not probe exists()")):
                        resp, _ = w.handle(
                            {
                                "cmd": RpcCommand.LOAD_SHARDS,
                                "shards": [
                                    {
                                        "shard_id": 2,
                                        "path": str(shard),
                                        "name": "w",
                                        "start": 0,
                                        "end": 16,
                                        "shape": [16, 4],
                                        "dtype": "float32",
                                        "http_url": f"{base_url}/model.safetensors",
                                        "byte_start": info.data_offset,
                                        "byte_end": info.data_offset + 16 * 4 * 4,
                                        "src_dtype": "float32",
                                    }
                                ],
                            },
                            b"",
                        )
                    self.assertTrue(resp["ok"])
                    self.assertTrue(torch.equal(w.store[2].cpu(), w_t))
                finally:
                    w.close()
            finally:
                client.close()
                srv.shutdown()
                srv.server_close()

    def test_worker_cli_help_exposes_allowed_http_hosts(self) -> None:
        """Worker CLI --help exposes --allowed-http-hosts and DENSOR_ALLOWED_HTTP_HOSTS."""
        runner = CliRunner()
        res = runner.invoke(worker_cli.app, ["--help"])
        self.assertEqual(res.exit_code, 0)
        self.assertIn("--allowed-http-hosts", res.output)
        self.assertIn("DENSOR_ALLOWED_HTTP_HOSTS", res.output)


class SafetensorsP2PScatterTests(unittest.TestCase):
    """Tests for donor-worker and seed-worker P2P safetensors scatter."""

    def tearDown(self) -> None:
        """Reset global runtime state after each test."""
        _reset_runtime()

    def test_donor_worker_p2p_scatter_zero_controller_payload(self) -> None:
        """When worker 0 owns the local file, missing slices scatter via P2P with 0 PUT payload bytes."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "src"
            src_dir.mkdir()
            src_file = src_dir / "model.safetensors"
            w_t = torch.arange(96 * 12, dtype=torch.float32).reshape(96, 12) / 5.0
            save_file({"w": w_t}, str(src_file))

            with LocalCluster(num_workers=3, device=Backend.CPU) as lc:
                cluster = densor.RUNTIME._cluster
                assert cluster is not None
                orig_call = cluster.call_rpc
                put_calls: list[tuple[int, int]] = []
                p2p_launch_count = 0

                def _spy(
                    items: list[tuple[int, dict[str, Any], bytes]],
                    *,
                    op_name: str | None = None,
                    call_site: Any = None,
                    flush_first: bool = True,
                ) -> list[tuple[dict[str, Any], bytes]]:
                    nonlocal p2p_launch_count
                    if op_name == "densor::p2p_launch":
                        p2p_launch_count += 1
                    for w_idx, req, payload in items:
                        if req.get("cmd") == RpcCommand.PUT:
                            put_calls.append((w_idx, len(payload)))
                    return orig_call(items, op_name=op_name, call_site=call_site, flush_first=flush_first)

                with mock.patch.object(cluster, "call_rpc", side_effect=_spy):
                    loaded = load_safetensors(
                        src_file,
                        worker_path_map={
                            1: (str(src_dir), str(root / "missing")),
                            2: (str(src_dir), str(root / "missing")),
                        },
                        scatter=SafetensorsScatterMode.AUTO,
                    )
                self.assertEqual(put_calls, [])
                self.assertGreater(p2p_launch_count, 0)
                self.assertTrue(torch.equal(loaded["w"].cpu(), w_t))
                # Donor worker freed all temporary scatter shards (only its 1 owned slice remains).
                self.assertEqual(len(lc.workers[0].store), 1)
                self.assertEqual(len(lc.workers[1].store), 1)
                self.assertEqual(len(lc.workers[2].store), 1)
                del loaded
                gc.collect()
                densor.RUNTIME.sweep_freed()

    def test_seed_worker_p2p_scatter_controller_only_and_custom_seed(self) -> None:
        """Controller-only files PUT only to the selected seed worker and fan out via P2P."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "ctrl_only"
            src_dir.mkdir()
            src_file = src_dir / "model.safetensors"
            tensors: dict[str, torch.Tensor] = {
                "w": torch.arange(96 * 16, dtype=torch.float32).reshape(96, 16) / 3.0,
                "s": torch.tensor(2.5, dtype=torch.float32),
                "e": torch.empty((0, 4), dtype=torch.float32),
            }
            save_file(tensors, str(src_file))

            with LocalCluster(num_workers=3, device=Backend.CPU) as lc:
                cluster = densor.RUNTIME._cluster
                assert cluster is not None
                orig_call = cluster.call_rpc
                put_workers: list[int] = []
                p2p_launches = 0

                def _spy(
                    items: list[tuple[int, dict[str, Any], bytes]],
                    *,
                    op_name: str | None = None,
                    call_site: Any = None,
                    flush_first: bool = True,
                ) -> list[tuple[dict[str, Any], bytes]]:
                    nonlocal p2p_launches
                    if op_name == "densor::p2p_launch":
                        p2p_launches += 1
                    for w_idx, req, _payload in items:
                        if req.get("cmd") == RpcCommand.PUT:
                            put_workers.append(w_idx)
                    return orig_call(items, op_name=op_name, call_site=call_site, flush_first=flush_first)

                missing_map: dict[int | str, str | tuple[str, str]] = {
                    0: (str(src_dir), str(root / "missing")),
                    1: (str(src_dir), str(root / "missing")),
                    2: (str(src_dir), str(root / "missing")),
                }
                seed_name = lc.workers[2].name
                with mock.patch.object(cluster, "call_rpc", side_effect=_spy):
                    loaded = load_safetensors(
                        src_file,
                        dtype=torch.bfloat16,
                        worker_path_map=missing_map,
                        scatter=SafetensorsScatterMode.P2P,
                        scatter_seed_worker=seed_name,
                    )
                self.assertEqual(set(put_workers), {2})
                self.assertGreater(p2p_launches, 0)
                self.assertTrue(torch.equal(loaded["w"].cpu(), tensors["w"].to(torch.bfloat16)))
                self.assertTrue(torch.equal(loaded["s"].cpu(), tensors["s"].to(torch.bfloat16)))
                self.assertEqual(tuple(loaded["e"].cpu().shape), (0, 4))
                # No leaked staging shards on seed worker.
                self.assertEqual(sum(len(w.store) for w in lc.workers), 5)

    def test_scatter_p2p_error_when_disabled_and_auto_fallback_cleans_up(self) -> None:
        """scatter='p2p' fails fast when disabled; scatter='auto' falls back and frees staging shards."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "src"
            src_dir.mkdir()
            src_file = src_dir / "model.safetensors"
            w_t = torch.arange(64 * 8, dtype=torch.float32).reshape(64, 8)
            save_file({"w": w_t}, str(src_file))
            missing_map: dict[int | str, str | tuple[str, str]] = {
                0: (str(src_dir), str(root / "missing")),
                1: (str(src_dir), str(root / "missing")),
            }

            with mock.patch.dict(os.environ, {"DENSOR_P2P_DISABLE": "1"}):
                with LocalCluster(num_workers=2, device=Backend.CPU):
                    with self.assertRaises(RuntimeError):
                        load_safetensors(
                            src_file,
                            worker_path_map=missing_map,
                            scatter=SafetensorsScatterMode.P2P,
                        )
            _reset_runtime()

            with LocalCluster(num_workers=2, device=Backend.CPU) as lc:
                with mock.patch.object(densor.RUNTIME, "_p2p_safe_dispatch", side_effect=RuntimeError("boom")):
                    before_fb = densor.RUNTIME._p2p_fallback_count
                    loaded = load_safetensors(
                        src_file,
                        worker_path_map=missing_map,
                        scatter=SafetensorsScatterMode.AUTO,
                    )
                    self.assertTrue(torch.equal(loaded["w"].cpu(), w_t))
                    self.assertGreater(densor.RUNTIME._p2p_fallback_count, before_fb)
                    # Only the 2 real destination shards remain (staging shard freed in finally).
                    self.assertEqual(sum(len(w.store) for w in lc.workers), 2)


if __name__ == "__main__":
    unittest.main()
