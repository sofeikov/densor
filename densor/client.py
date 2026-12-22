"""TCP client, async command queue, call-site capture, and cluster fan-out."""

from __future__ import annotations

import linecache
import os
import socket
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, TypeVar

import torch

from . import transport
from .enums import (
    NON_BATCHABLE_COMMANDS,
    SESSION_LIFECYCLE_COMMANDS,
    RpcCommand,
    WireCompression,
    WireDtype,
)
from .logging_utils import get_logger
from .protocol import recv_frame_counted, send_frame_counted

logger = get_logger(__name__)

T = TypeVar("T")

_DENSOR_DIR = os.path.realpath(os.path.dirname(__file__))
_TORCH_DIR = os.path.realpath(os.path.dirname(torch.__file__))


def is_debug_enabled() -> bool:
    """Return ``True`` when ``DENSOR_DEBUG`` is enabled for call-site capture.

    Returns:
        ``True`` if ``DENSOR_DEBUG`` is set to a truthy value.
    """
    val = os.environ.get("DENSOR_DEBUG", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def resolve_auth_token(auth_token: str | None = None) -> str | None:
    """Resolve an optional controller-to-worker RPC auth token.

    Args:
        auth_token: Explicit token override. When ``None``, reads ``DENSOR_AUTH_TOKEN``.

    Returns:
        Non-empty stripped token string, or ``None`` when authentication is unset.
    """
    raw = os.environ.get("DENSOR_AUTH_TOKEN") if auth_token is None else auth_token
    if raw is None:
        return None
    cleaned = raw.strip()
    return cleaned if cleaned else None


@dataclass(frozen=True)
class CallSite:
    """Lightweight Python caller frame captured when dispatching an RPC."""

    filename: str
    lineno: int
    line: str
    func_name: str = ""

    def format_short(self) -> str:
        """Format this call site as ``basename:lineno -> "source"``.

        Returns:
            Compact human-readable call-site string.
        """
        base = os.path.basename(self.filename) or self.filename
        if self.line:
            return f'{base}:{self.lineno} -> "{self.line}"'
        return f"{base}:{self.lineno}"


def _is_under_dir(path: str, directory: str) -> bool:
    """Return whether ``path`` resides within ``directory``.

    Args:
        path: Resolved file path.
        directory: Candidate parent directory path.

    Returns:
        ``True`` if ``path`` equals or is inside ``directory``.
    """
    return path == directory or path.startswith(directory + os.sep)


def capture_call_site() -> CallSite | None:
    """Capture the originating user Python frame when ``DENSOR_DEBUG=1``.

    Returns:
        Captured :class:`CallSite` or ``None`` if debug mode is off or no frame exists.
    """
    if not is_debug_enabled():
        return None

    try:
        frame = sys._getframe(1)
    except (AttributeError, ValueError):
        return None

    torch_fallback: tuple[str, int, str] | None = None
    while frame is not None:
        code = frame.f_code
        filename = code.co_filename
        lineno = frame.f_lineno
        if not filename.startswith("<frozen"):
            real_path = os.path.realpath(filename) if os.path.exists(filename) else filename
            if not _is_under_dir(real_path, _DENSOR_DIR):
                if _is_under_dir(real_path, _TORCH_DIR):
                    if torch_fallback is None:
                        torch_fallback = (filename, lineno, code.co_name)
                else:
                    line = linecache.getline(filename, lineno).strip()
                    if not line and os.path.isfile(filename):
                        linecache.checkcache(filename)
                        line = linecache.getline(filename, lineno).strip()
                    return CallSite(
                        filename=filename,
                        lineno=lineno,
                        line=line,
                        func_name=code.co_name,
                    )
        frame = frame.f_back

    if torch_fallback is not None:
        filename, lineno, func_name = torch_fallback
        line = linecache.getline(filename, lineno).strip()
        return CallSite(filename=filename, lineno=lineno, line=line, func_name=func_name)
    return None


def _format_worker_error(
    *,
    worker_name: str,
    remote_error: str,
    remote_traceback: str,
    op_name: str | None,
    call_site: CallSite | None,
) -> str:
    """Format a remote worker failure with optional ATen op and call-site context.

    Args:
        worker_name: Name of the worker that reported the error.
        remote_error: Concise exception message returned by the worker.
        remote_traceback: Full remote traceback string.
        op_name: Optional ATen operation name being executed.
        call_site: Optional originating Python call site.

    Returns:
        Formatted multi-line error string.
    """
    if not remote_error and not remote_traceback and op_name is None and call_site is None:
        return worker_name

    parts = [f"WorkerError on {worker_name}"]
    if op_name:
        parts.append(f" during {op_name}")
    if call_site is not None:
        parts.append(f" (enqueued at {call_site.format_short()})")
    header = "".join(parts)
    if remote_error:
        header = f"{header}: {remote_error}"
    if remote_traceback:
        return f"{header}\n{remote_traceback}"
    return header


class WorkerError(RuntimeError):
    """Raised when a remote worker returns an error response."""

    def __init__(
        self,
        worker_name: str,
        remote_error: str = "",
        remote_traceback: str = "",
        *,
        op_name: str | None = None,
        call_site: CallSite | None = None,
    ) -> None:
        """Initialize a :class:`WorkerError` with remote failure metadata.

        Args:
            worker_name: Name of the failing worker.
            remote_error: Remote exception summary string.
            remote_traceback: Full remote traceback text.
            op_name: Optional ATen operator name.
            call_site: Optional originating controller Python call site.
        """
        self.worker_name: str = worker_name
        self.remote_error: str = remote_error
        self.remote_traceback: str = remote_traceback
        self.op_name: str | None = op_name
        self.call_site: CallSite | None = call_site
        super().__init__(
            _format_worker_error(
                worker_name=worker_name,
                remote_error=remote_error,
                remote_traceback=remote_traceback,
                op_name=op_name,
                call_site=call_site,
            )
        )


RpcObserver = Callable[[str, RpcCommand, int, int, dict[str, Any]], None]

_DEFAULT_BATCH_MAX_SIZE = 64
_DEFAULT_BATCH_LINGER_US = 200.0
_DEFAULT_MAX_INFLIGHT = 4096
_DEFAULT_MAX_INFLIGHT_BYTES = 64 * 1024 * 1024


def resolve_batch_max_size(explicit: int | None = None) -> int:
    """Resolve the maximum number of zero-payload commands per ``BATCH`` frame.

    Args:
        explicit: Optional explicit max-batch size override.

    Returns:
        Positive integer batch cap (at least ``1``).
    """
    if explicit is not None:
        return max(1, int(explicit))
    raw = os.environ.get("DENSOR_BATCH_MAX_SIZE", "").strip()
    if not raw:
        return _DEFAULT_BATCH_MAX_SIZE
    try:
        return max(1, int(raw))
    except ValueError:
        return _DEFAULT_BATCH_MAX_SIZE


def resolve_batch_linger_s(explicit: float | None = None) -> float:
    """Resolve the writer micro-batching linger window in seconds.

    Args:
        explicit: Optional explicit linger duration in seconds.

    Returns:
        Non-negative linger duration in seconds.
    """
    if explicit is not None:
        return max(0.0, float(explicit))
    raw = os.environ.get("DENSOR_BATCH_LINGER_US", "").strip()
    if not raw:
        return _DEFAULT_BATCH_LINGER_US / 1_000_000.0
    try:
        return max(0.0, float(raw) / 1_000_000.0)
    except ValueError:
        return _DEFAULT_BATCH_LINGER_US / 1_000_000.0


def resolve_max_inflight(explicit: int | None = None) -> int:
    """Resolve the maximum queued/in-flight command count per worker before backpressure.

    Args:
        explicit: Optional explicit command count cap.

    Returns:
        Positive integer in-flight command cap (at least ``1``).
    """
    if explicit is not None:
        return max(1, int(explicit))
    raw = os.environ.get("DENSOR_ASYNC_MAX_INFLIGHT", "").strip()
    if not raw:
        return _DEFAULT_MAX_INFLIGHT
    try:
        return max(1, int(raw))
    except ValueError:
        return _DEFAULT_MAX_INFLIGHT


def resolve_max_inflight_bytes(explicit: int | None = None) -> int:
    """Resolve the maximum queued/in-flight payload byte budget per worker.

    Args:
        explicit: Optional explicit payload byte budget.

    Returns:
        Byte budget (at least ``1 MiB``).
    """
    if explicit is not None:
        return max(1024 * 1024, int(explicit))
    raw = os.environ.get("DENSOR_ASYNC_MAX_INFLIGHT_BYTES", "").strip()
    if not raw:
        return _DEFAULT_MAX_INFLIGHT_BYTES
    try:
        return max(1024 * 1024, int(raw))
    except ValueError:
        return _DEFAULT_MAX_INFLIGHT_BYTES


@dataclass
class _QueuedCommand:
    """Internal queued RPC awaiting serialization onto a worker socket."""

    cmd_seq: int
    req: dict[str, Any]
    payload: bytes
    op_name: str | None
    call_site: CallSite | None
    batchable: bool
    sync: bool = False
    is_heartbeat: bool = False
    attempt: int = 0
    done_event: threading.Event | None = None
    result: tuple[dict[str, Any], bytes] | None = None
    error: Exception | None = None


@dataclass
class _InflightFrame:
    """Tracks a wire frame already written to TCP and awaiting its response."""

    wire_seq: int
    sock: socket.socket
    cmds: list[_QueuedCommand]
    is_batch: bool
    tx_bytes: int
    payload_bytes: int
    sent_at: float


_OVERWRITE_TARGET_KEYS: dict[RpcCommand, str] = {
    RpcCommand.UNARY: "out_id",
    RpcCommand.BINARY: "out_id",
    RpcCommand.MM: "out_id",
    RpcCommand.CAT: "out_id",
    RpcCommand.REDUCE_TO_SHARD: "out_id",
    RpcCommand.COPY_VIEW: "dst_id",
}
_SHARD_INPUT_KEYS: tuple[str, ...] = ("in_id", "a_id", "b_id", "bias_id", "src_id")
_ALLOC_META_KEYS: tuple[str, ...] = ("storage_id", "session_id", "owner_pid", "start", "end")


def fold_redundant_alloc(alloc_req: dict[str, Any], req: dict[str, Any]) -> dict[str, Any] | None:
    """Merge an ``ALLOC_EMPTY`` into the next command when that command replaces the shard.

    PyTorch allocates an output tensor before each ``out=`` kernel. The worker stores the
    kernel result as a new tensor, so it never uses the empty one.

    Args:
        alloc_req: Queued ``ALLOC_EMPTY`` request that has not been sent.
        req: Request that directly follows ``alloc_req`` in the same worker queue.

    Returns:
        Copy of ``req`` that carries the metadata, shape, and dtype of ``alloc_req``, or
        ``None`` when the allocation is still needed. The worker uses the shape and dtype
        to create the shard if the command fails.
    """
    if alloc_req.get("cmd") != RpcCommand.ALLOC_EMPTY or alloc_req.get("tier") is not None:
        return None
    target_key = _OVERWRITE_TARGET_KEYS.get(req.get("cmd", ""))
    sid = alloc_req.get("shard_id")
    if target_key is None or sid is None or req.get(target_key) != sid:
        return None
    if req.get("inplace") or req.get("out_view") is not None:
        return None
    if any(req.get(key) == sid for key in _SHARD_INPUT_KEYS) or sid in req.get("in_ids", ()):
        return None
    meta = {key: alloc_req[key] for key in _ALLOC_META_KEYS if key in alloc_req}
    return {**meta, **req, "alloc_shape": alloc_req["shape"], "alloc_dtype": alloc_req["dtype"]}


class WorkerClient:
    """Thread-safe persistent TCP client with full-duplex async pipelining and ``BATCH`` coalescing."""

    def __init__(
        self,
        host: str,
        port: int,
        name: str | None = None,
        timeout: float = 60.0,
        rpc_observer: RpcObserver | None = None,
        *,
        session_id: str | None = None,
        lease_ttl_s: float = 15.0,
        ephemeral: bool = False,
        owner_pid: int | None = None,
        hostname: str | None = None,
        batch_max_size: int | None = None,
        batch_linger_s: float | None = None,
        max_inflight: int | None = None,
        max_inflight_bytes: int | None = None,
        wire_compress: WireCompression | str | None = None,
        wire_dtype: WireDtype | str | None = None,
        staging_pool_bytes: int | str | None = None,
        p2p_host: str | None = None,
        p2p_port: int | None = None,
        auth_token: str | None = None,
    ) -> None:
        """Initialize a TCP client targeting a single :class:`DensorWorker`.

        Args:
            host: Worker hostname or IP address.
            port: Worker TCP port.
            name: Optional worker display name (defaults to ``host:port``).
            timeout: Socket timeout in seconds.
            rpc_observer: Optional callback invoked after each completed RPC.
            session_id: Optional controller session lease identifier.
            lease_ttl_s: Session lease TTL in seconds.
            ephemeral: Whether to request immediate reaping on socket disconnect.
            owner_pid: Optional controller OS process ID.
            hostname: Optional controller host name.
            batch_max_size: Optional max zero-payload commands coalesced per ``BATCH``.
            batch_linger_s: Optional writer micro-linger duration in seconds.
            max_inflight: Optional queued+inflight command watermark for backpressure.
            max_inflight_bytes: Optional queued+inflight binary payload byte watermark.
            wire_compress: Optional outgoing/response compression mode (defaults to env/off).
            wire_dtype: Optional outgoing/response wire dtype mode (defaults to env/off).
            staging_pool_bytes: Optional native staging buffer pool budget override.
            p2p_host: Optional peer-reachable host override for direct P2P links.
            p2p_port: Optional peer-reachable port override for direct P2P links.
            auth_token: Optional shared secret sent via frame-0 ``AUTH`` handshake
                (defaults to ``DENSOR_AUTH_TOKEN`` when ``None``).
        """
        self.host: str = host
        self.port: int = int(port)
        self.p2p_host: str | None = p2p_host
        self.p2p_port: int | None = int(p2p_port) if p2p_port is not None else None
        self.name: str = name or f"{host}:{port}"
        self.auth_token: str | None = resolve_auth_token(auth_token)
        self.timeout: float = timeout
        self.rpc_observer: RpcObserver | None = rpc_observer
        self.session_id: str | None = session_id
        self.lease_ttl_s: float = max(0.05, float(lease_ttl_s))
        self.ephemeral: bool = bool(ephemeral)
        self.owner_pid: int | None = owner_pid
        self.hostname: str | None = hostname
        self.batch_max_size: int = resolve_batch_max_size(batch_max_size)
        self.batch_linger_s: float = resolve_batch_linger_s(batch_linger_s)
        self.max_inflight: int = resolve_max_inflight(max_inflight)
        self.max_inflight_bytes: int = resolve_max_inflight_bytes(max_inflight_bytes)
        self.wire_compress: WireCompression = transport.resolve_wire_compression(wire_compress)
        self.wire_dtype: WireDtype = transport.resolve_wire_dtype(wire_dtype)
        self.wire_compress_min_bytes: int = transport.resolve_wire_compress_min_bytes()
        if self.wire_compress != WireCompression.OFF or self.wire_dtype != WireDtype.OFF:
            transport.require_native_feature("wire compression/wire dtype")
        if staging_pool_bytes is not None:
            transport.configure_staging_pool(staging_pool_bytes)
        self._neg_wire_compress: WireCompression = WireCompression.OFF
        self._neg_wire_dtype: WireDtype = WireDtype.OFF
        self._session_supported: bool = True
        self._session_registered: bool = False
        self._batch_supported: bool = True
        self._batch_confirmed: bool = False
        self._lock: threading.Lock = threading.Lock()
        self._sock_lock: threading.Lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._state_lock: threading.Lock = threading.Lock()
        self._writer_cond: threading.Condition = threading.Condition(self._state_lock)
        self._reader_cond: threading.Condition = threading.Condition(self._state_lock)
        self._caller_cond: threading.Condition = threading.Condition(self._state_lock)
        self._send_queue: deque[_QueuedCommand] = deque()
        self._inflight: deque[_InflightFrame] = deque()
        self._cmd_seq_counter: int = 0
        self._wire_seq_counter: int = 0
        self._completed_cmd_seq: int = 0
        self._flush_target_seq: int = 0
        self._pending_cmd_count: int = 0
        self._pending_payload_bytes: int = 0
        self._async_error: Exception | None = None
        self._pipeline_started: bool = False
        self._closed: bool = False
        self._writer_thread: threading.Thread | None = None
        self._reader_thread: threading.Thread | None = None
        self.last_rtt_ms: float | None = None
        self.last_bandwidth_mb_s: float | None = None
        self.tx_bytes_total: int = 0
        self.rx_bytes_total: int = 0
        self.rpc_count: int = 0
        self.commands_sent: int = 0
        self.batches_sent: int = 0
        self.batched_commands: int = 0
        self.evictions_observed: int = 0

    def _connect(self) -> socket.socket:
        """Open a ``TCP_NODELAY`` socket connection to the worker.

        Returns:
            Connected :class:`socket.socket` instance.
        """
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if hasattr(socket, "SO_NOSIGPIPE"):
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_NOSIGPIPE, 1)
            except OSError:
                pass
        return sock

    def _ensure_pipeline(self) -> None:
        """Lazily start the background writer and reader threads once per client."""
        with self._state_lock:
            if self._closed:
                raise ConnectionError(f"WorkerClient {self.name} is closed")
            if self._pipeline_started:
                return
        with self._lock:
            with self._state_lock:
                if self._closed:
                    raise ConnectionError(f"WorkerClient {self.name} is closed")
                if self._pipeline_started:
                    return
                self._pipeline_started = True
                self._writer_thread = threading.Thread(
                    target=self._writer_loop,
                    name=f"densor-writer-{self.name}",
                    daemon=True,
                )
                self._reader_thread = threading.Thread(
                    target=self._reader_loop,
                    name=f"densor-reader-{self.name}",
                    daemon=True,
                )
                self._writer_thread.start()
                self._reader_thread.start()

    def close(self) -> None:
        """Flush pending async RPCs, stop pipeline threads, and close the worker socket."""
        try:
            self.flush()
        except Exception:
            pass
        writer: threading.Thread | None = None
        reader: threading.Thread | None = None
        with self._state_lock:
            self._closed = True
            close_err = ConnectionError(f"WorkerClient {self.name} closed")
            if self._send_queue:
                self._settle_cmds_error_locked(list(self._send_queue), close_err, record_async=False)
                self._send_queue.clear()
            if self._inflight:
                for frame in list(self._inflight):
                    self._settle_cmds_error_locked(frame.cmds, close_err, record_async=False)
                self._inflight.clear()
            writer = self._writer_thread
            reader = self._reader_thread
            self._writer_cond.notify_all()
            self._reader_cond.notify_all()
            self._caller_cond.notify_all()
        sock_to_close: socket.socket | None = None
        with self._sock_lock:
            if self._sock is not None:
                sock_to_close = self._sock
                self._sock = None
                try:
                    sock_to_close.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            self._session_registered = False
        cur = threading.current_thread()
        if writer is not None and writer.is_alive() and cur is not writer:
            writer.join(timeout=1.0)
        if reader is not None and reader.is_alive() and cur is not reader:
            reader.join(timeout=1.0)
        if sock_to_close is not None:
            try:
                sock_to_close.close()
            except OSError:
                pass

    def _authenticate_on_sock(self, sock: socket.socket) -> None:
        """Authenticate a newly opened worker socket using frame-0 ``AUTH``.

        Args:
            sock: Newly opened TCP socket targeting the worker.

        Raises:
            WorkerError: If the worker rejects the token or authentication handshake.
        """
        if self.auth_token is None:
            return
        auth_req: dict[str, Any] = {
            "cmd": RpcCommand.AUTH,
            "token": self.auth_token,
        }
        tx_bytes = send_frame_counted(sock, auth_req, b"")
        resp, _resp_payload, rx_bytes = recv_frame_counted(sock)
        with self._state_lock:
            self.tx_bytes_total += tx_bytes
            self.rx_bytes_total += rx_bytes
            self.rpc_count += 1
            self.commands_sent += 1
        if resp.get("ok", False):
            return
        raise WorkerError(
            self.name,
            str(resp.get("error", "Authentication failed")),
            str(resp.get("traceback", "")),
            op_name="densor::auth",
        )

    def _register_session_on_sock(self, sock: socket.socket) -> None:
        """Register the active controller session lease on a newly opened socket.

        Args:
            sock: Newly opened TCP socket targeting the worker.

        Raises:
            WorkerError: If the worker rejects the session registration RPC.
        """
        if self.session_id is None or not self._session_supported:
            return
        reg_req: dict[str, Any] = {
            "cmd": RpcCommand.REGISTER_SESSION,
            "session_id": self.session_id,
            "lease_ttl_s": self.lease_ttl_s,
            "ephemeral": self.ephemeral,
        }
        if self.owner_pid is not None:
            reg_req["owner_pid"] = self.owner_pid
        if self.hostname is not None:
            reg_req["hostname"] = self.hostname
        tx_bytes = send_frame_counted(sock, reg_req, b"")
        resp, resp_payload, rx_bytes = recv_frame_counted(sock)
        with self._state_lock:
            self.tx_bytes_total += tx_bytes
            self.rx_bytes_total += rx_bytes
            self.rpc_count += 1
            self.commands_sent += 1
        if resp.get("ok", False):
            self._session_registered = True
            observer = self.rpc_observer
            if observer is not None:
                observer(self.name, RpcCommand.REGISTER_SESSION, 0, len(resp_payload), resp)
            return
        err_msg = str(resp.get("error", "unknown error"))
        if "Unknown RPC command" in err_msg:
            self._session_supported = False
            return
        raise WorkerError(
            self.name,
            err_msg,
            str(resp.get("traceback", "")),
            op_name="densor::register_session",
        )

    def _probe_wire_on_sock(self, sock: socket.socket) -> None:
        """Probe a newly opened socket for compatible wire codec capabilities.

        Args:
            sock: Newly connected worker socket.
        """
        self._neg_wire_compress = WireCompression.OFF
        self._neg_wire_dtype = WireDtype.OFF
        if self.wire_compress == WireCompression.OFF and self.wire_dtype == WireDtype.OFF:
            return
        req: dict[str, Any] = {"cmd": RpcCommand.PING}
        t0 = time.perf_counter()
        tx_bytes = send_frame_counted(sock, req, b"")
        resp, resp_payload, rx_bytes = recv_frame_counted(sock)
        elapsed_s = max(time.perf_counter() - t0, 1e-9)
        with self._state_lock:
            self.tx_bytes_total += tx_bytes
            self.rx_bytes_total += rx_bytes
            self.rpc_count += 1
            self.commands_sent += 1
            self.last_rtt_ms = round(elapsed_s * 1000.0, 3)
            _ = len(resp_payload)
        caps = resp.get("wire_capabilities")
        if not resp.get("ok", False):
            raise WorkerError(
                self.name,
                str(resp.get("error", "PING failed")),
                str(resp.get("traceback", "")),
                op_name="densor::ping",
            )
        if not isinstance(caps, dict):
            return
        compressions = caps.get("compression", [])
        dtypes = caps.get("wire_dtypes", [])
        if (
            self.wire_compress != WireCompression.OFF
            and isinstance(compressions, list)
            and self.wire_compress.value in compressions
        ):
            self._neg_wire_compress = self.wire_compress
        if self.wire_dtype != WireDtype.OFF and isinstance(dtypes, list) and self.wire_dtype.value in dtypes:
            self._neg_wire_dtype = self.wire_dtype

    def _wire_accept_header(self) -> dict[str, Any] | None:
        """Return the negotiated ``accept_wire`` response hint for this socket.

        Returns:
            Header dictionary or ``None`` when no wire extension is negotiated.
        """
        return transport.make_wire_accept(self._neg_wire_compress, self._neg_wire_dtype)

    def _send_and_recv_direct_locked(
        self,
        req: dict[str, Any],
        payload: bytes = b"",
        *,
        op_name: str | None = None,
        call_site: CallSite | None = None,
    ) -> tuple[dict[str, Any], bytes]:
        """Send an RPC synchronously under ``self._lock`` before pipeline threads start.

        Args:
            req: Command header dictionary.
            payload: Optional binary payload bytes.
            op_name: Optional ATen operation name for error attribution.
            call_site: Optional Python call site for error attribution.

        Returns:
            Tuple of ``(response_header_dict, response_payload_bytes)``.

        Raises:
            WorkerError: If the worker executes the RPC and returns an error.
            ConnectionError: If the worker cannot be reached after retry.
        """
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                with self._sock_lock:
                    sock = self._sock
                if sock is None:
                    new_sock = self._connect()
                    self._session_registered = False
                    try:
                        self._authenticate_on_sock(new_sock)
                        if (
                            self.session_id is not None
                            and self._session_supported
                            and req.get("cmd") not in SESSION_LIFECYCLE_COMMANDS
                        ):
                            self._register_session_on_sock(new_sock)
                        self._probe_wire_on_sock(new_sock)
                    except Exception:
                        try:
                            new_sock.close()
                        except OSError:
                            pass
                        raise
                    with self._sock_lock:
                        self._sock = new_sock
                        sock = new_sock
                t0 = time.perf_counter()
                wire_req: dict[str, Any] = dict(req)
                accept = self._wire_accept_header()
                if accept is not None:
                    wire_req["accept_wire"] = accept
                wire_payload: Any = payload
                if wire_payload:
                    wire_req, wire_payload = transport.encode_frame_payload(
                        wire_req,
                        wire_payload,
                        compression=self._neg_wire_compress,
                        wire_dtype=self._neg_wire_dtype,
                        min_bytes=self.wire_compress_min_bytes,
                    )
                tx_bytes = send_frame_counted(sock, wire_req, wire_payload)
                resp, resp_payload, rx_bytes = recv_frame_counted(sock)
                elapsed_s = max(time.perf_counter() - t0, 1e-9)
                with self._state_lock:
                    self.last_rtt_ms = round(elapsed_s * 1000.0, 3)
                    self.tx_bytes_total += tx_bytes
                    self.rx_bytes_total += rx_bytes
                    self.rpc_count += 1
                    self.commands_sent += 1
                    payload_total = len(payload) + len(resp_payload)
                    if payload_total >= 4096 and elapsed_s > 0.0:
                        self.last_bandwidth_mb_s = round((tx_bytes + rx_bytes) / (1024.0 * 1024.0) / elapsed_s, 2)
                    ev = resp.get("evicted", resp.get("evictions", 0))
                    if isinstance(ev, int) and not isinstance(ev, bool) and ev > 0 and req.get("cmd") != RpcCommand.INFO:
                        self.evictions_observed += ev
                if not resp.get("ok", False):
                    raise WorkerError(
                        self.name,
                        str(resp.get("error", "unknown error")),
                        str(resp.get("traceback", "")),
                        op_name=op_name,
                        call_site=call_site,
                    )
                if req.get("cmd") == RpcCommand.REGISTER_SESSION:
                    self._session_registered = True
                observer = self.rpc_observer
                if observer is not None:
                    observer(
                        self.name,
                        RpcCommand(req["cmd"]),
                        len(payload),
                        len(resp_payload),
                        resp,
                    )
                return resp, resp_payload
            except (EOFError, OSError, BrokenPipeError, ConnectionResetError) as exc:
                last_exc = exc
                with self._sock_lock:
                    if self._sock is not None:
                        try:
                            self._sock.close()
                        except OSError:
                            pass
                        self._sock = None
                    self._session_registered = False
                if attempt == 1:
                    raise ConnectionError(
                        f"Failed to reach densor worker {self.name} ({self.host}:{self.port}): {last_exc}"
                    ) from exc
        raise ConnectionError(f"Failed to reach densor worker {self.name}")

    def _settle_cmds_ok_locked(
        self,
        cmds: list[_QueuedCommand],
        resp: dict[str, Any],
        resp_payload: bytes,
    ) -> None:
        """Resolve completed commands with a successful worker response under ``_state_lock``.

        Args:
            cmds: Commands included in the completed wire frame.
            resp: Parsed worker response header dictionary.
            resp_payload: Binary worker response payload bytes.
        """
        self._pending_cmd_count = max(0, self._pending_cmd_count - len(cmds))
        payload_sum = sum(len(c.payload) for c in cmds)
        self._pending_payload_bytes = max(0, self._pending_payload_bytes - payload_sum)
        for c in cmds:
            if c.cmd_seq > 0 and c.cmd_seq > self._completed_cmd_seq:
                self._completed_cmd_seq = c.cmd_seq
            if c.done_event is not None:
                c.result = (resp, resp_payload)
                c.done_event.set()
        self._caller_cond.notify_all()
        self._writer_cond.notify_all()

    def _settle_cmds_error_locked(
        self,
        cmds: list[_QueuedCommand],
        exc: Exception,
        *,
        record_async: bool = True,
    ) -> None:
        """Resolve failed commands and record the first async error under ``_state_lock``.

        Args:
            cmds: Commands affected by the failure.
            exc: Exception to propagate to synchronous waiters or the next ``flush()``.
            record_async: Whether fire-and-forget failures should populate ``_async_error``.
        """
        self._pending_cmd_count = max(0, self._pending_cmd_count - len(cmds))
        payload_sum = sum(len(c.payload) for c in cmds)
        self._pending_payload_bytes = max(0, self._pending_payload_bytes - payload_sum)
        for c in cmds:
            if c.cmd_seq > 0 and c.cmd_seq > self._completed_cmd_seq:
                self._completed_cmd_seq = c.cmd_seq
            if c.done_event is not None:
                c.error = exc
                c.done_event.set()
            elif record_async and not c.is_heartbeat and self._async_error is None:
                self._async_error = exc
        self._caller_cond.notify_all()
        self._writer_cond.notify_all()

    def _writer_loop(self) -> None:
        """Background writer loop coalescing batchable RPCs and pipelining wire frames."""
        while True:
            cmds: list[_QueuedCommand] = []
            with self._state_lock:
                while not self._closed and (
                    not self._send_queue
                    or (not self._batch_confirmed and any(f.is_batch for f in self._inflight))
                ):
                    self._writer_cond.wait()
                if self._closed:
                    break

                head = self._send_queue[0]
                if (
                    head.batchable
                    and self._batch_supported
                    and self.batch_max_size > 1
                    and self.batch_linger_s > 0.0
                    and self._flush_target_seq < head.cmd_seq
                    and len(self._send_queue) < self.batch_max_size
                    and self._send_queue[-1].batchable
                ):
                    deadline = time.monotonic() + self.batch_linger_s
                    while not self._closed:
                        head = self._send_queue[0]
                        if (
                            not head.batchable
                            or self._flush_target_seq >= head.cmd_seq
                            or len(self._send_queue) >= self.batch_max_size
                            or not self._send_queue[-1].batchable
                        ):
                            break
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            break
                        self._writer_cond.wait(timeout=rem)
                    if self._closed:
                        break

                head = self._send_queue[0]
                if head.batchable and self._batch_supported and self.batch_max_size > 1:
                    while self._send_queue and self._send_queue[0].batchable and len(cmds) < self.batch_max_size:
                        cmds.append(self._send_queue.popleft())
                else:
                    cmds.append(self._send_queue.popleft())

                with self._sock_lock:
                    sock = self._sock
                if sock is None:
                    while self._inflight and not self._closed:
                        self._writer_cond.wait()
                    if self._closed:
                        self._settle_cmds_error_locked(
                            cmds,
                            ConnectionError(f"WorkerClient {self.name} closed"),
                            record_async=False,
                        )
                        break

            if sock is None:
                first_cmd = cmds[0]
                new_sock: socket.socket | None = None
                try:
                    new_sock = self._connect()
                    self._session_registered = False
                    self._authenticate_on_sock(new_sock)
                    if (
                        self.session_id is not None
                        and self._session_supported
                        and first_cmd.req.get("cmd") not in SESSION_LIFECYCLE_COMMANDS
                    ):
                        self._register_session_on_sock(new_sock)
                    self._probe_wire_on_sock(new_sock)
                except (EOFError, OSError, BrokenPipeError, ConnectionResetError) as exc:
                    if new_sock is not None:
                        try:
                            new_sock.close()
                        except OSError:
                            pass
                    with self._state_lock:
                        if len(cmds) == 1 and cmds[0].sync and cmds[0].attempt == 0 and not self._closed:
                            cmds[0].attempt = 1
                            self._send_queue.appendleft(cmds[0])
                            self._writer_cond.notify()
                        else:
                            self._settle_cmds_error_locked(
                                cmds,
                                ConnectionError(
                                    f"Failed to reach densor worker {self.name} ({self.host}:{self.port}): {exc}"
                                ),
                            )
                    continue
                except Exception as exc:
                    if new_sock is not None:
                        try:
                            new_sock.close()
                        except OSError:
                            pass
                    with self._state_lock:
                        self._settle_cmds_error_locked(cmds, exc)
                    continue
                with self._state_lock:
                    if self._closed:
                        self._settle_cmds_error_locked(
                            cmds,
                            ConnectionError(f"WorkerClient {self.name} closed"),
                            record_async=False,
                        )
                        is_closed = True
                    else:
                        is_closed = False
                if is_closed:
                    try:
                        new_sock.close()
                    except OSError:
                        pass
                    break
                with self._sock_lock:
                    self._sock = new_sock
                    sock = new_sock

            with self._state_lock:
                self._wire_seq_counter += 1
                wire_seq = self._wire_seq_counter
                batch_ok = self._batch_supported
            is_batch = len(cmds) > 1 and batch_ok
            accept = self._wire_accept_header()
            try:
                if is_batch:
                    wire_req: dict[str, Any] = {
                        "cmd": RpcCommand.BATCH,
                        "seq": wire_seq,
                        "commands": [c.req for c in cmds],
                    }
                    if accept is not None:
                        wire_req["accept_wire"] = accept
                    wire_payload: Any = b""
                else:
                    if len(cmds) > 1:
                        with self._state_lock:
                            for c in reversed(cmds[1:]):
                                self._send_queue.appendleft(c)
                            cmds = [cmds[0]]
                    wire_req = dict(cmds[0].req)
                    wire_req["seq"] = wire_seq
                    if accept is not None:
                        wire_req["accept_wire"] = accept
                    wire_payload = cmds[0].payload
                    if wire_payload:
                        wire_req, wire_payload = transport.encode_frame_payload(
                            wire_req,
                            wire_payload,
                            compression=self._neg_wire_compress,
                            wire_dtype=self._neg_wire_dtype,
                            min_bytes=self.wire_compress_min_bytes,
                        )
            except Exception as exc:
                logger.warning("WorkerClient %s failed to encode frame: %s", self.name, exc)
                with self._state_lock:
                    self._settle_cmds_error_locked(cmds, exc)
                continue

            t0 = time.perf_counter()
            try:
                tx_bytes = send_frame_counted(sock, wire_req, wire_payload)
            except (EOFError, OSError, BrokenPipeError, ConnectionResetError) as exc:
                with self._sock_lock:
                    if self._sock is sock:
                        try:
                            sock.close()
                        except OSError:
                            pass
                        self._sock = None
                        self._session_registered = False
                with self._state_lock:
                    if len(self._inflight) == 0 and len(cmds) == 1 and cmds[0].sync and cmds[0].attempt == 0 and not self._closed:
                        cmds[0].attempt = 1
                        self._send_queue.appendleft(cmds[0])
                        self._writer_cond.notify()
                    else:
                        self._settle_cmds_error_locked(
                            cmds,
                            ConnectionError(
                                f"Failed to reach densor worker {self.name} ({self.host}:{self.port}): {exc}"
                            ),
                        )
                continue
            except Exception as exc:
                logger.warning("WorkerClient %s failed to send frame: %s", self.name, exc)
                with self._sock_lock:
                    if self._sock is sock:
                        self._sock = None
                        self._session_registered = False
                        try:
                            sock.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                        try:
                            sock.close()
                        except OSError:
                            pass
                with self._state_lock:
                    self._settle_cmds_error_locked(cmds, exc)
                continue

            frame = _InflightFrame(
                wire_seq=wire_seq,
                sock=sock,
                cmds=cmds,
                is_batch=is_batch,
                tx_bytes=tx_bytes,
                payload_bytes=len(wire_payload),
                sent_at=t0,
            )
            with self._state_lock:
                self._inflight.append(frame)
                self._reader_cond.notify()

    def _reader_loop(self) -> None:
        """Background reader loop consuming pipelined responses in strict FIFO order."""
        while True:
            with self._state_lock:
                while not self._inflight and not self._closed:
                    self._reader_cond.wait()
                if self._closed and not self._inflight:
                    break
                frame = self._inflight[0]

            try:
                resp, resp_payload, rx_bytes = recv_frame_counted(frame.sock)
            except (EOFError, OSError, BrokenPipeError, ConnectionResetError) as exc:
                with self._sock_lock:
                    if self._sock is frame.sock:
                        try:
                            frame.sock.close()
                        except OSError:
                            pass
                        self._sock = None
                        self._session_registered = False
                with self._state_lock:
                    popped: list[_InflightFrame] = []
                    while self._inflight and self._inflight[0].sock is frame.sock:
                        popped.append(self._inflight.popleft())
                    if (
                        len(popped) == 1
                        and len(popped[0].cmds) == 1
                        and popped[0].cmds[0].sync
                        and popped[0].cmds[0].attempt == 0
                        and not self._closed
                    ):
                        retry_cmd = popped[0].cmds[0]
                        retry_cmd.attempt = 1
                        self._send_queue.appendleft(retry_cmd)
                        self._writer_cond.notify_all()
                        self._reader_cond.notify_all()
                    else:
                        conn_err = ConnectionError(
                            f"Failed to reach densor worker {self.name} ({self.host}:{self.port}): {exc}"
                        )
                        for f in popped:
                            self._settle_cmds_error_locked(f.cmds, conn_err)
                        self._writer_cond.notify_all()
                continue
            except Exception as exc:
                logger.warning("WorkerClient %s failed to receive/decode frame: %s", self.name, exc)
                with self._sock_lock:
                    if self._sock is frame.sock:
                        self._sock = None
                        self._session_registered = False
                    try:
                        frame.sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    try:
                        frame.sock.close()
                    except OSError:
                        pass
                with self._state_lock:
                    popped_err: list[_InflightFrame] = []
                    while self._inflight and self._inflight[0].sock is frame.sock:
                        popped_err.append(self._inflight.popleft())
                    if not popped_err and self._inflight and self._inflight[0] is frame:
                        popped_err.append(self._inflight.popleft())
                    for f in popped_err:
                        self._settle_cmds_error_locked(f.cmds, exc)
                    self._writer_cond.notify_all()
                continue

            elapsed_s = max(time.perf_counter() - frame.sent_at, 1e-9)
            ok = bool(resp.get("ok", False))
            observer: RpcObserver | None = None
            raw_cmd = frame.cmds[0].req.get("cmd", RpcCommand.PING)
            primary_cmd = RpcCommand.BATCH if frame.is_batch else RpcCommand(str(raw_cmd))
            legacy_batch_fallback = (
                frame.is_batch
                and not ok
                and "Unknown RPC command" in str(resp.get("error", ""))
            )

            with self._state_lock:
                if self._inflight and self._inflight[0] is frame:
                    self._inflight.popleft()
                if legacy_batch_fallback:
                    self._batch_supported = False
                    for c in reversed(frame.cmds):
                        self._send_queue.appendleft(c)
                    self._writer_cond.notify_all()
                    self._reader_cond.notify_all()
                    continue

                self.last_rtt_ms = round(elapsed_s * 1000.0, 3)
                self.tx_bytes_total += frame.tx_bytes
                self.rx_bytes_total += rx_bytes
                self.rpc_count += 1
                self.commands_sent += len(frame.cmds)
                if frame.is_batch:
                    self.batches_sent += 1
                    self.batched_commands += len(frame.cmds)
                payload_total = frame.payload_bytes + len(resp_payload)
                if payload_total >= 4096 and elapsed_s > 0.0:
                    self.last_bandwidth_mb_s = round(
                        (frame.tx_bytes + rx_bytes) / (1024.0 * 1024.0) / elapsed_s,
                        2,
                    )
                ev = resp.get("evicted", resp.get("evictions", 0))
                if isinstance(ev, int) and not isinstance(ev, bool) and ev > 0 and primary_cmd != RpcCommand.INFO:
                    self.evictions_observed += ev
                if not frame.is_batch and frame.cmds[0].req.get("cmd") == RpcCommand.REGISTER_SESSION and ok:
                    self._session_registered = True
                if frame.is_batch:
                    self._batch_confirmed = True
                    self._writer_cond.notify_all()
                if ok:
                    observer = self.rpc_observer

            if observer is not None:
                try:
                    observer(
                        self.name,
                        primary_cmd,
                        frame.payload_bytes,
                        len(resp_payload),
                        resp,
                    )
                except Exception as exc:
                    logger.warning("WorkerClient %s rpc_observer failed: %s", self.name, exc)

            with self._state_lock:
                if ok:
                    self._settle_cmds_ok_locked(frame.cmds, resp, resp_payload)
                else:
                    if frame.is_batch:
                        raw_idx = resp.get("failed_index", 0)
                        failed_idx = (
                            int(raw_idx)
                            if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) and 0 <= raw_idx < len(frame.cmds)
                            else 0
                        )
                        failed_cmd = frame.cmds[failed_idx]
                    else:
                        failed_cmd = frame.cmds[0]
                    w_err = WorkerError(
                        self.name,
                        str(resp.get("error", "unknown error")),
                        str(resp.get("traceback", "")),
                        op_name=failed_cmd.op_name,
                        call_site=failed_cmd.call_site,
                    )
                    self._settle_cmds_error_locked(frame.cmds, w_err)

    def _call_via_pipeline(
        self,
        req: dict[str, Any],
        payload: bytes = b"",
        *,
        op_name: str | None = None,
        call_site: CallSite | None = None,
        is_heartbeat: bool = False,
    ) -> tuple[dict[str, Any], bytes]:
        """Submit a synchronous RPC through the active pipeline and wait for its result.

        Args:
            req: Command header dictionary.
            payload: Optional binary payload bytes.
            op_name: Optional ATen operation name for error attribution.
            call_site: Optional originating Python call site.
            is_heartbeat: When ``True``, bypass FIFO sequence tracking and async error state.

        Returns:
            Tuple of ``(response_header_dict, response_payload_bytes)``.
        """
        done_evt = threading.Event()
        with self._state_lock:
            if self._closed:
                raise ConnectionError(f"WorkerClient {self.name} is closed")
            if is_heartbeat:
                cmd_seq = 0
            else:
                self._cmd_seq_counter += 1
                cmd_seq = self._cmd_seq_counter
            cmd = _QueuedCommand(
                cmd_seq=cmd_seq,
                req=req,
                payload=payload,
                op_name=op_name,
                call_site=call_site,
                batchable=False,
                sync=True,
                is_heartbeat=is_heartbeat,
                done_event=done_evt,
            )
            if is_heartbeat:
                self._send_queue.appendleft(cmd)
            else:
                self._send_queue.append(cmd)
                if cmd_seq > self._flush_target_seq:
                    self._flush_target_seq = cmd_seq
            self._pending_cmd_count += 1
            self._pending_payload_bytes += len(payload)
            self._writer_cond.notify()
        done_evt.wait()
        if cmd.error is not None:
            raise cmd.error
        assert cmd.result is not None
        return cmd.result

    def _call_direct_or_pipeline(
        self,
        req: dict[str, Any],
        payload: bytes = b"",
        *,
        op_name: str | None = None,
        call_site: CallSite | None = None,
        flush_first: bool = True,
        is_heartbeat: bool = False,
    ) -> tuple[dict[str, Any], bytes]:
        """Execute a synchronous RPC via direct socket or the active async pipeline.

        Args:
            req: Command header dictionary.
            payload: Optional binary payload bytes.
            op_name: Optional ATen operation name for error attribution.
            call_site: Optional originating Python call site.
            flush_first: Drain pending async commands before running when ``True``.
            is_heartbeat: When ``True``, execute out-of-band without disturbing FIFO queues.

        Returns:
            Tuple of ``(response_header_dict, response_payload_bytes)``.
        """
        if flush_first:
            self.flush()
        with self._lock:
            with self._state_lock:
                use_pipeline = self._pipeline_started
            if not use_pipeline:
                return self._send_and_recv_direct_locked(
                    req,
                    payload,
                    op_name=op_name,
                    call_site=call_site,
                )
        return self._call_via_pipeline(
            req,
            payload,
            op_name=op_name,
            call_site=call_site,
            is_heartbeat=is_heartbeat,
        )

    def register_session(
        self,
        session_id: str | None = None,
        lease_ttl_s: float | None = None,
        ephemeral: bool | None = None,
    ) -> dict[str, Any] | None:
        """Register or update this client's session lease on the worker.

        Args:
            session_id: Optional session identifier override.
            lease_ttl_s: Optional lease TTL override in seconds.
            ephemeral: Optional ephemeral disconnect-reaping flag override.

        Returns:
            Worker response header dictionary, or ``None`` if unsupported/unset.

        Raises:
            WorkerError: If the worker fails registration for reasons other than
                an unsupported legacy command.
        """
        if session_id is not None:
            self.session_id = session_id
        if lease_ttl_s is not None:
            self.lease_ttl_s = max(0.05, float(lease_ttl_s))
        if ephemeral is not None:
            self.ephemeral = bool(ephemeral)
        if self.session_id is None or not self._session_supported:
            return None
        req: dict[str, Any] = {
            "cmd": RpcCommand.REGISTER_SESSION,
            "session_id": self.session_id,
            "lease_ttl_s": self.lease_ttl_s,
            "ephemeral": self.ephemeral,
        }
        if self.owner_pid is not None:
            req["owner_pid"] = self.owner_pid
        if self.hostname is not None:
            req["hostname"] = self.hostname
        try:
            resp, _ = self._call_direct_or_pipeline(
                req,
                op_name="densor::register_session",
                flush_first=False,
            )
            self._session_registered = True
            return resp
        except WorkerError as exc:
            if "Unknown RPC command" in exc.remote_error:
                self._session_supported = False
                return None
            raise

    def heartbeat(self) -> dict[str, Any] | None:
        """Send a lightweight lease heartbeat without draining pending async RPCs.

        Returns:
            Worker response header dictionary, or ``None`` if unsupported/unset.

        Raises:
            WorkerError: If the worker rejects the heartbeat for reasons other than
                an unsupported legacy command.
        """
        if self.session_id is None or not self._session_supported:
            return None
        req: dict[str, Any] = {
            "cmd": RpcCommand.HEARTBEAT,
            "session_id": self.session_id,
            "lease_ttl_s": self.lease_ttl_s,
            "ephemeral": self.ephemeral,
        }
        if self.owner_pid is not None:
            req["owner_pid"] = self.owner_pid
        if self.hostname is not None:
            req["hostname"] = self.hostname
        try:
            resp, _ = self._call_direct_or_pipeline(
                req,
                op_name="densor::heartbeat",
                flush_first=False,
                is_heartbeat=True,
            )
            return resp
        except WorkerError as exc:
            if "Unknown RPC command" in exc.remote_error:
                self._session_supported = False
                return None
            raise

    def unregister_session(self) -> dict[str, Any] | None:
        """Best-effort unregister the current session lease on graceful shutdown.

        Returns:
            Worker response dictionary, or ``None`` when disconnected or unsupported.
        """
        if self.session_id is None or not self._session_supported:
            return None
        with self._sock_lock:
            has_conn = self._sock is not None or self._session_registered
        if not has_conn:
            return None
        try:
            resp, _ = self._call_direct_or_pipeline(
                {"cmd": RpcCommand.UNREGISTER_SESSION, "session_id": self.session_id},
                op_name="densor::unregister_session",
                flush_first=False,
            )
            self._session_registered = False
            return resp
        except (ConnectionError, OSError, WorkerError):
            return None

    def ping(self) -> float:
        """Measure round-trip RPC latency to this worker in milliseconds.

        Returns:
            Round-trip duration in milliseconds.
        """
        t0 = time.perf_counter()
        self.call({"cmd": RpcCommand.PING})
        return round((time.perf_counter() - t0) * 1000.0, 2)

    def wire_stats(self) -> dict[str, Any]:
        """Return cumulative RPC, batching, RTT, bandwidth, and eviction statistics.

        Returns:
            Dictionary of client-observed network telemetry.
        """
        with self._state_lock:
            return {
                "name": self.name,
                "endpoint": f"{self.host}:{self.port}",
                "rtt_ms": self.last_rtt_ms,
                "bandwidth_mb_s": self.last_bandwidth_mb_s,
                "tx_bytes_total": self.tx_bytes_total,
                "rx_bytes_total": self.rx_bytes_total,
                "rpc_count": self.rpc_count,
                "commands_sent": self.commands_sent,
                "batches_sent": self.batches_sent,
                "batched_commands": self.batched_commands,
                "evictions_observed": self.evictions_observed,
                "wire_compress_negotiated": self._neg_wire_compress.value,
                "wire_dtype_negotiated": self._neg_wire_dtype.value,
                "wire": transport.global_wire_stats(),
            }

    def enqueue(
        self,
        req: dict[str, Any],
        payload: bytes = b"",
        *,
        op_name: str | None = None,
        call_site: CallSite | None = None,
    ) -> None:
        """Enqueue an RPC onto this worker's FIFO async pipeline without blocking.

        Args:
            req: Command header dictionary.
            payload: Optional binary payload bytes.
            op_name: Optional ATen operation name for error attribution.
            call_site: Optional originating Python call site.

        Raises:
            ConnectionError: If the client has already been closed.
        """
        resolved_site = call_site if call_site is not None else capture_call_site()
        self._ensure_pipeline()
        payload_len = len(payload)
        with self._state_lock:
            while not self._closed and (
                self._pending_cmd_count >= self.max_inflight
                or (
                    self._pending_cmd_count > 0
                    and self._pending_payload_bytes + payload_len > self.max_inflight_bytes
                )
            ):
                self._caller_cond.wait(timeout=0.05)
            if self._closed:
                raise ConnectionError(f"WorkerClient {self.name} is closed")
            if self._send_queue and not self._send_queue[-1].sync:
                folded = fold_redundant_alloc(self._send_queue[-1].req, req)
                if folded is not None:
                    req = folded
                    self._send_queue.pop()
                    self._pending_cmd_count -= 1
            self._cmd_seq_counter += 1
            try:
                cmd_enum = RpcCommand(req.get("cmd", ""))
            except ValueError:
                cmd_enum = None
            cmd = _QueuedCommand(
                cmd_seq=self._cmd_seq_counter,
                req=req,
                payload=payload,
                op_name=op_name,
                call_site=resolved_site,
                batchable=(payload_len == 0 and cmd_enum not in NON_BATCHABLE_COMMANDS),
            )
            self._send_queue.append(cmd)
            self._pending_cmd_count += 1
            self._pending_payload_bytes += payload_len
            self._writer_cond.notify()

    def request_flush(self) -> int:
        """Signal the writer loop to flush all currently queued commands without waiting.

        Returns:
            Sequence watermark covering all commands queued prior to this call.
        """
        with self._state_lock:
            if not self._pipeline_started:
                return 0
            target = self._cmd_seq_counter
            if target > self._flush_target_seq:
                self._flush_target_seq = target
                self._writer_cond.notify()
            return target

    def flush(self) -> None:
        """Drain all queued async RPCs for this worker and surface any deferred error.

        Raises:
            Exception: Re-raises the first deferred exception observed among async RPCs.
        """
        target_seq = self.request_flush()
        with self._state_lock:
            if self._pipeline_started:
                while not self._closed and self._completed_cmd_seq < target_seq:
                    self._caller_cond.wait(timeout=0.5)
            err = self._async_error
            self._async_error = None
        if err is not None:
            raise err

    def call(
        self,
        req: dict[str, Any],
        payload: bytes = b"",
        *,
        op_name: str | None = None,
        call_site: CallSite | None = None,
    ) -> tuple[dict[str, Any], bytes]:
        """Flush queued async RPCs and execute a synchronous RPC.

        Args:
            req: Command header dictionary.
            payload: Optional binary payload bytes.
            op_name: Optional ATen operation name for error attribution.
            call_site: Optional originating Python call site.

        Returns:
            Tuple of ``(response_header_dict, response_payload_bytes)``.
        """
        resolved_site = call_site if call_site is not None else capture_call_site()
        return self._call_direct_or_pipeline(
            req,
            payload,
            op_name=op_name,
            call_site=resolved_site,
            flush_first=True,
        )

    def info(self) -> dict[str, Any]:
        """Query live memory, tiering, and session telemetry via an ``INFO`` RPC.

        Returns:
            Worker telemetry dictionary augmented with ``"endpoint"``.
        """
        resp, _ = self.call({"cmd": RpcCommand.INFO})
        resp["endpoint"] = f"{self.host}:{self.port}"
        return resp


class ClusterClient:
    """Manages connections to all heterogeneous densor workers."""

    def __init__(
        self,
        endpoints: list[dict[str, Any]],
        rpc_observer: RpcObserver | None = None,
        *,
        session_id: str | None = None,
        lease_ttl_s: float = 15.0,
        ephemeral: bool = False,
        owner_pid: int | None = None,
        hostname: str | None = None,
        auto_register: bool = True,
        wire_compress: WireCompression | str | None = None,
        wire_dtype: WireDtype | str | None = None,
        staging_pool_bytes: int | str | None = None,
        auth_token: str | None = None,
    ) -> None:
        """Initialize a cluster fan-out client across all worker endpoints.

        Args:
            endpoints: Non-empty list of ``{"name", "host", "port"}`` dicts.
            rpc_observer: Optional callback forwarded to each :class:`WorkerClient`.
            session_id: Optional controller session identifier.
            lease_ttl_s: Session lease TTL in seconds.
            ephemeral: Whether disconnect reaping is enabled for this session.
            owner_pid: Optional controller process ID.
            hostname: Optional controller host name.
            auto_register: Immediately register the session on construction when ``True``.
            wire_compress: Optional wire compression mode forwarded to worker clients.
            wire_dtype: Optional wire dtype mode forwarded to worker clients.
            staging_pool_bytes: Optional native staging pool budget override.
            auth_token: Optional default shared secret for worker RPC authentication
                (overridden by per-endpoint ``"auth_token"`` when present).

        Raises:
            ValueError: If ``endpoints`` is empty.
        """
        if not endpoints:
            raise ValueError("ClusterClient requires at least one worker endpoint")
        self._rpc_observer: RpcObserver | None = rpc_observer
        self._p2p_controller: Any = None
        self.session_id: str | None = session_id
        self.lease_ttl_s: float = max(0.05, float(lease_ttl_s))
        self.ephemeral: bool = bool(ephemeral)
        self.owner_pid: int | None = owner_pid
        self.hostname: str | None = hostname
        self.workers: list[WorkerClient] = [
            WorkerClient(
                str(ep["host"]),
                int(ep["port"]),
                name=str(ep["name"]) if ep.get("name") is not None else None,
                rpc_observer=rpc_observer,
                session_id=session_id,
                lease_ttl_s=self.lease_ttl_s,
                ephemeral=self.ephemeral,
                owner_pid=owner_pid,
                hostname=hostname,
                wire_compress=wire_compress,
                wire_dtype=wire_dtype,
                staging_pool_bytes=staging_pool_bytes,
                p2p_host=str(ep["p2p_host"]) if ep.get("p2p_host") is not None else None,
                p2p_port=int(ep["p2p_port"]) if ep.get("p2p_port") is not None else None,
                auth_token=str(ep["auth_token"]) if ep.get("auth_token") is not None else auth_token,
            )
            for ep in endpoints
        ]
        self._pool: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=max(2, len(self.workers) * 2),
            thread_name_prefix="densor-rpc",
        )
        if self.session_id is not None and auto_register:
            self.register_session(best_effort=True)

    def register_session(self, *, best_effort: bool = False) -> list[dict[str, Any] | None]:
        """Register the controller session across all workers in parallel.

        Args:
            best_effort: Ignore connection failures when ``True``.

        Returns:
            List of per-worker registration responses (or ``None`` entries).
        """
        def _reg(_idx: int, w: WorkerClient) -> dict[str, Any] | None:
            """Register session on one worker.

            Args:
                _idx: Worker index.
                w: Target worker client.

            Returns:
                Registration response dictionary or ``None``.
            """
            try:
                return w.register_session()
            except (ConnectionError, OSError):
                if best_effort:
                    return None
                raise

        return self.map_workers(_reg)

    def heartbeat(self) -> int:
        """Send lease heartbeats to all workers and count acknowledgements.

        Returns:
            Number of workers that acknowledged the heartbeat.
        """
        def _hb(_idx: int, w: WorkerClient) -> int:
            """Send a heartbeat to one worker.

            Args:
                _idx: Worker index.
                w: Target worker client.

            Returns:
                ``1`` if acknowledged, otherwise ``0``.
            """
            try:
                resp = w.heartbeat()
                return 1 if resp is not None else 0
            except (ConnectionError, OSError, WorkerError):
                return 0

        return sum(self.map_workers(_hb))

    def unregister_session(self) -> None:
        """Best-effort unregister the active session across all workers."""
        def _unreg(_idx: int, w: WorkerClient) -> None:
            """Unregister session on one worker.

            Args:
                _idx: Worker index.
                w: Target worker client.
            """
            w.unregister_session()

        try:
            self.map_workers(_unreg)
        except Exception:
            pass

    def set_rpc_observer(self, observer: RpcObserver | None) -> None:
        """Update the RPC telemetry observer attached to all worker clients.

        Args:
            observer: Callback invoked after each completed RPC, or ``None``.
        """
        self._rpc_observer = observer
        for w in self.workers:
            w.rpc_observer = observer

    def wire_bytes_total(self) -> tuple[int, int]:
        """Return total ``(tx_bytes, rx_bytes)`` across all worker clients.

        Returns:
            Tuple of cumulative transmitted and received wire bytes.
        """
        tx = sum(w.tx_bytes_total for w in self.workers)
        rx = sum(w.rx_bytes_total for w in self.workers)
        return tx, rx

    def worker_stats_by_endpoint(self) -> dict[str, dict[str, Any]]:
        """Return per-endpoint wire telemetry keyed by ``host:port``.

        Returns:
            Mapping from endpoint string to ``wire_stats()`` dictionary.
        """
        return {f"{w.host}:{w.port}": w.wire_stats() for w in self.workers}

    def map_workers(self, fn: Callable[[int, WorkerClient], T]) -> list[T]:
        """Execute ``fn(idx, client)`` across all workers and gather results.

        Args:
            fn: Callable accepting ``(worker_index, worker_client)``.

        Returns:
            Ordered list of per-worker return values.
        """
        if len(self.workers) == 1:
            return [fn(0, self.workers[0])]
        futures = [self._pool.submit(fn, idx, w) for idx, w in enumerate(self.workers)]
        return _await_all_futures(futures)

    def map_subset(self, tasks: list[tuple[int, Callable[[WorkerClient], T]]]) -> list[T]:
        """Execute targeted callables on a subset of worker indices.

        Args:
            tasks: List of ``(worker_idx, fn)`` pairs.

        Returns:
            Ordered list of task return values.
        """
        if len(tasks) == 1:
            idx, fn = tasks[0]
            return [fn(self.workers[idx])]
        futures = [self._pool.submit(fn, self.workers[idx]) for idx, fn in tasks]
        return _await_all_futures(futures)

    def enqueue_rpc(
        self,
        items: list[tuple[int, dict[str, Any], bytes]],
        *,
        op_name: str | None = None,
        call_site: CallSite | None = None,
    ) -> None:
        """Enqueue asynchronous RPCs onto specific workers' FIFO queues.

        Args:
            items: List of ``(worker_idx, req_dict, payload_bytes)`` tuples.
            op_name: Optional ATen operation name for error attribution.
            call_site: Optional originating Python call site.
        """
        resolved_site = call_site if call_site is not None else capture_call_site()
        for w_idx, req, payload in items:
            self.workers[w_idx].enqueue(
                req,
                payload,
                op_name=op_name,
                call_site=resolved_site,
            )

    def call_rpc(
        self,
        items: list[tuple[int, dict[str, Any], bytes]],
        *,
        op_name: str | None = None,
        call_site: CallSite | None = None,
    ) -> list[tuple[dict[str, Any], bytes]]:
        """Execute synchronous RPCs across targeted workers in parallel.

        Args:
            items: List of ``(worker_idx, req_dict, payload_bytes)`` tuples.
            op_name: Optional ATen operation name for error attribution.
            call_site: Optional originating Python call site.

        Returns:
            Ordered list of ``(resp_header, resp_payload)`` tuples.
        """
        resolved_site = call_site if call_site is not None else capture_call_site()
        if len(items) == 1:
            w_idx, req, payload = items[0]
            return [
                self.workers[w_idx].call(
                    req,
                    payload,
                    op_name=op_name,
                    call_site=resolved_site,
                )
            ]
        futures = [
            self._pool.submit(
                self.workers[w_idx].call,
                req,
                payload,
                op_name=op_name,
                call_site=resolved_site,
            )
            for w_idx, req, payload in items
        ]
        return _await_all_futures(futures)

    def flush(self) -> None:
        """Drain pending async queues across all workers in parallel and raise the first error.

        Raises:
            Exception: First exception raised by any queued RPC.
        """
        for w in self.workers:
            w.request_flush()
        first_exc: Exception | None = None
        for w in self.workers:
            try:
                w.flush()
            except Exception as exc:
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc

    def info(self) -> list[dict[str, Any]]:
        """Flush pending async queues and fetch live ``INFO`` telemetry from all workers.

        Returns:
            List of per-worker telemetry dictionaries.
        """
        self.flush()
        return self.map_workers(lambda _idx, w: w.info())

    def synchronize(self) -> None:
        """Flush async queues and issue ``SYNC`` barriers on all workers."""
        self.flush()
        self.map_workers(lambda _idx, w: w.call({"cmd": RpcCommand.SYNC}))

    def close(self) -> None:
        """Close all worker clients and shut down the cluster thread pool."""
        for w in self.workers:
            w.close()
        self._pool.shutdown(wait=False)


def _await_all_futures(futures: list[Future[T]]) -> list[T]:
    """Wait for all futures to settle and return results or raise the first error.

    Args:
        futures: List of concurrent futures to await.

    Returns:
        Ordered list of future results.

    Raises:
        Exception: First exception raised by any future in ``futures``.
    """
    results: list[T] = []
    first_exc: Exception | None = None
    for fut in futures:
        try:
            res = fut.result()
            if first_exc is None:
                results.append(res)
        except Exception as exc:
            if first_exc is None:
                first_exc = exc
    if first_exc is not None:
        raise first_exc
    return results
