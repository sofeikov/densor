"""TCP client, async command queue, call-site capture, and cluster fan-out."""

from __future__ import annotations

import contextlib
import linecache
import os
import socket
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import torch

from . import transport
from .enums import (
    NON_BATCHABLE_COMMANDS,
    SESSION_LIFECYCLE_COMMANDS,
    Backend,
    ClusterHealth,
    NodeEventKind,
    RpcCommand,
    UnaryOp,
    WireCompression,
    WireDtype,
    WorkerStatus,
)
from .logging_utils import get_logger
from .protocol import memory_order, recv_frame_counted, send_frame_counted
from .resilience import (
    BackoffPolicy,
    KeepaliveConfig,
    NodeTransitionEvent,
    enable_tcp_keepalive,
    resolve_connect_timeout_s,
    resolve_probe_timeout_s,
)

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
StatusChangeCallback = Callable[[NodeTransitionEvent], None]
_TRANSPORT_ERRORS = (EOFError, OSError, BrokenPipeError, ConnectionResetError, TimeoutError, ConnectionError)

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


# A worker answers a load request after it has read all bytes. This is the slowest expected source.
_MIN_READ_BYTES_PER_S: float = 4e6


def reply_timeout(req: dict[str, Any], base: float) -> float:
    """Return how long the client waits for the reply to a command.

    Args:
        req: Command header. ``read_bytes`` is the number of bytes that the worker must read first.
        base: Timeout of a command without ``read_bytes``.

    Returns:
        Timeout in seconds.
    """
    return base + float(req.get("read_bytes", 0)) / _MIN_READ_BYTES_PER_S


class RelaySourceError(ConnectionError):
    """Connection error of the source worker of a relay, which the target worker reports."""


class PendingPayload:
    """Payload with a known size that gets its bytes from the response of another command."""

    def __init__(self, nbytes: int) -> None:
        """Create a payload without bytes.

        Args:
            nbytes: Number of bytes that the response will have.
        """
        self._nbytes: int = int(nbytes)
        self._ready: threading.Event = threading.Event()
        self._data: bytes = b""
        self._error: Exception | None = None

    def __len__(self) -> int:
        """Return the number of bytes.

        Returns:
            Size of the payload, also before the bytes are there.
        """
        return self._nbytes

    def set_result(self, data: bytes) -> None:
        """Give the bytes to the waiting threads.

        Args:
            data: Response payload.
        """
        if len(data) != self._nbytes:
            self.set_error(ValueError(f"Expected a response of {self._nbytes} bytes, got {len(data)}"))
            return
        self._data = data
        self._ready.set()

    def set_error(self, error: Exception) -> None:
        """Give an error to the waiting threads.

        Args:
            error: Reason why there are no bytes.
        """
        self._error = error
        self._ready.set()

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for the bytes or an error.

        Args:
            timeout: Longest time to wait in seconds.

        Returns:
            Whether the bytes or an error are there.
        """
        return self._ready.wait(timeout)

    def result(self) -> bytes:
        """Wait for the bytes and return them.

        Returns:
            Response payload.

        Raises:
            Exception: Error of the command that had to give the bytes.
        """
        self._ready.wait()
        if self._error is not None:
            raise self._error
        return self._data


@dataclass
class _QueuedCommand:
    """Internal queued RPC awaiting serialization onto a worker socket."""

    cmd_seq: int
    req: dict[str, Any]
    payload: bytes | PendingPayload
    op_name: str | None
    call_site: CallSite | None
    batchable: bool
    sync: bool = False
    attempt: int = 0
    done_event: threading.Event | None = None
    result: tuple[dict[str, Any], bytes] | None = None
    error: Exception | None = None
    sink: PendingPayload | None = None

    @property
    def retryable(self) -> bool:
        """Return whether the command can be sent a second time on a new connection.

        Returns:
            ``True`` before the second try of a synchronous command or of the read of a relay.
        """
        return self.attempt == 0 and (self.sync or self.sink is not None)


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


def fold_redundant_alloc(
    alloc_req: dict[str, Any], req: dict[str, Any], *, whole_views: bool = False
) -> dict[str, Any] | None:
    """Merge an ``ALLOC_EMPTY`` into the next command when that command replaces the shard.

    PyTorch allocates an output tensor before each ``out=`` kernel. The worker stores the
    kernel result as a new tensor, so it never uses the empty one.

    Args:
        alloc_req: Queued ``ALLOC_EMPTY`` request that has not been sent.
        req: Request that directly follows ``alloc_req`` in the same worker queue.
        whole_views: Also merge an elementwise command that writes each element of the shard through a
            view, for example in a transposed memory order. The result keeps its ``out_view``, and
            only a replay segment can run it (:func:`densor.worker.replay.compile_kernel`).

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
    if req.get("inplace"):
        return None
    if req.get("out_view") is not None and not (
        whole_views
        and req["cmd"] in (RpcCommand.UNARY, RpcCommand.BINARY)
        and req.get("op") not in (UnaryOp.TRIL, UnaryOp.TRIU)
        and memory_order(req["out_view"], alloc_req["shape"]) is not None
    ):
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
        connect_timeout: float | None = None,
        probe_timeout: float | None = None,
        backoff: BackoffPolicy | None = None,
        keepalive: KeepaliveConfig | None = None,
        on_status_change: StatusChangeCallback | None = None,
    ) -> None:
        """Initialize a TCP client targeting a single :class:`DensorWorker`.

        Args:
            host: Worker hostname or IP address.
            port: Worker TCP port.
            name: Optional worker display name (defaults to ``host:port``).
            timeout: Socket timeout in seconds for compute RPCs.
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
            connect_timeout: Optional bounded TCP dial timeout in seconds.
            probe_timeout: Optional bounded liveness/``INFO`` probe timeout in seconds.
            backoff: Optional exponential reconnect :class:`BackoffPolicy`.
            keepalive: Optional OS TCP :class:`KeepaliveConfig`.
            on_status_change: Optional callback fired on ``ONLINE``/``DEGRADED`` transitions.
        """
        self.host: str = host
        self.port: int = int(port)
        self.p2p_host: str | None = p2p_host
        self.p2p_port: int | None = int(p2p_port) if p2p_port is not None else None
        self.name: str = name or f"{host}:{port}"
        self.auth_token: str | None = resolve_auth_token(auth_token)
        self.timeout: float = float(timeout)
        self.connect_timeout: float = resolve_connect_timeout_s(
            connect_timeout if connect_timeout is not None else None
        )
        self.probe_timeout: float = resolve_probe_timeout_s(
            probe_timeout if probe_timeout is not None else None
        )
        if connect_timeout is None and self.timeout < self.connect_timeout:
            self.connect_timeout = max(0.05, self.timeout)
        if probe_timeout is None and self.timeout < self.probe_timeout:
            self.probe_timeout = max(0.05, self.timeout)
        self.backoff: BackoffPolicy = backoff if backoff is not None else BackoffPolicy.from_env()
        self.keepalive: KeepaliveConfig = keepalive if keepalive is not None else KeepaliveConfig.from_env()
        self._on_status_change: StatusChangeCallback | None = on_status_change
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
        self._sending_sock: socket.socket | None = None
        self._session_registered: bool = False
        self._batch_supported: bool = True
        self._batch_confirmed: bool = False
        self._lock: threading.Lock = threading.Lock()
        self._sock_lock: threading.Lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._control_lock: threading.Lock = threading.Lock()
        self._control_sock: socket.socket | None = None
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
        self.async_failures: int = 0
        self._pipeline_started: bool = False
        self._closed: bool = False
        self._writer_thread: threading.Thread | None = None
        self._reader_thread: threading.Thread | None = None
        self.last_rtt_ms: float | None = None
        self.same_machine: bool = False
        self.last_bandwidth_mb_s: float | None = None
        self.tx_bytes_total: int = 0
        self.rx_bytes_total: int = 0
        self.rpc_count: int = 0
        self.commands_sent: int = 0
        self.batches_sent: int = 0
        self.batched_commands: int = 0
        self.evictions_observed: int = 0
        self.status: WorkerStatus = WorkerStatus.ONLINE
        self.last_seen_at: float | None = None
        self._last_seen_mono: float = 0.0
        self.degraded_since: float | None = None
        self.last_error: str | None = None
        self.disconnect_count: int = 0
        self.reconnect_count: int = 0
        self.reconnect_attempts: int = 0
        self._next_retry_mono: float = 0.0
        self.next_retry_at: float | None = None
        self.worker_instance_id: str | None = None
        self._wake_count: int = 0
        self._last_wake_at: float | None = None
        self._last_good_info: dict[str, Any] | None = None
        self._last_backend: Backend | None = None
        self._last_device_name: str | None = None
        self._local_event_seq: int = 0

    def _emit_status_event(self, event: NodeTransitionEvent | None) -> None:
        """Invoke the optional status-change callback outside internal locks.

        Args:
            event: Transition event to dispatch, or ``None`` for no-op.
        """
        if event is None:
            return
        cb = self._on_status_change
        if cb is not None:
            try:
                cb(event)
            except Exception as exc:
                logger.warning("WorkerClient %s status callback failed: %s", self.name, exc)

    def _mark_online_locked(
        self,
        *,
        instance_id: str | None = None,
        wake_count: int | None = None,
        last_wake_at: float | None = None,
        reason: str = "connected",
    ) -> NodeTransitionEvent | None:
        """Mark this client ``ONLINE`` under ``_state_lock`` and return any transition event.

        Args:
            instance_id: Optional worker process instance ID observed on handshake/INFO.
            wake_count: Optional cumulative worker wake count.
            last_wake_at: Optional Unix timestamp of the worker's last detected wake.
            reason: Short description for any emitted transition event.

        Returns:
            :class:`NodeTransitionEvent` when transitioning from ``DEGRADED`` or restarting,
            otherwise ``None``.
        """
        now = time.time()
        prev_status = self.status
        prev_instance = self.worker_instance_id
        if instance_id:
            self.worker_instance_id = str(instance_id)
        if wake_count is not None:
            self._wake_count = int(wake_count)
        if last_wake_at is not None:
            self._last_wake_at = float(last_wake_at)
        self.last_seen_at = now
        self._last_seen_mono = time.monotonic()
        self.degraded_since = None
        self.last_error = None
        self.reconnect_attempts = 0
        self._next_retry_mono = 0.0
        self.next_retry_at = None
        self.status = WorkerStatus.ONLINE

        restarted = (
            prev_instance is not None
            and instance_id is not None
            and str(instance_id) != prev_instance
        )
        if prev_status == WorkerStatus.DEGRADED or restarted:
            self.reconnect_count += 1
            self._local_event_seq += 1
            return NodeTransitionEvent(
                seq=self._local_event_seq,
                timestamp=now,
                worker_name=self.name,
                endpoint=f"{self.host}:{self.port}",
                kind=NodeEventKind.REJOINED,
                previous_status=prev_status,
                status=WorkerStatus.ONLINE,
                reason="worker_restarted" if restarted and prev_status != WorkerStatus.DEGRADED else reason,
                attempt=0,
                next_retry_in_s=None,
                worker_instance_id=self.worker_instance_id,
            )
        return None

    def _mark_degraded_locked(self, reason: str) -> NodeTransitionEvent:
        """Mark this client ``DEGRADED`` under ``_state_lock`` and advance reconnect backoff.

        Args:
            reason: Concise failure description.

        Returns:
            Transition event to emit outside ``_state_lock``.
        """
        now = time.time()
        mono = time.monotonic()
        prev_status = self.status
        concise = reason.strip().splitlines()[0] if reason.strip() else "unreachable"
        if len(concise) > 160:
            concise = concise[:157] + "..."
        if prev_status != WorkerStatus.DEGRADED:
            self.disconnect_count += 1
            self.degraded_since = now
            self.reconnect_attempts = 1
            kind = NodeEventKind.DEGRADED
        else:
            self.reconnect_attempts += 1
            kind = NodeEventKind.RECONNECTING
        delay_s = self.backoff.compute_delay(self.reconnect_attempts)
        self._next_retry_mono = mono + delay_s
        self.next_retry_at = now + delay_s
        self.last_error = concise
        self.status = WorkerStatus.DEGRADED
        self._local_event_seq += 1
        return NodeTransitionEvent(
            seq=self._local_event_seq,
            timestamp=now,
            worker_name=self.name,
            endpoint=f"{self.host}:{self.port}",
            kind=kind,
            previous_status=prev_status,
            status=WorkerStatus.DEGRADED,
            reason=concise,
            attempt=self.reconnect_attempts,
            next_retry_in_s=round(delay_s, 3),
            worker_instance_id=self.worker_instance_id,
        )

    def _mark_degraded(self, reason: str) -> NodeTransitionEvent:
        """Thread-safely mark this client ``DEGRADED`` and emit its transition event.

        Args:
            reason: Concise failure reason string.

        Returns:
            Emitted :class:`NodeTransitionEvent`.
        """
        with self._state_lock:
            evt = self._mark_degraded_locked(reason)
        self._emit_status_event(evt)
        return evt

    def is_degraded(self) -> bool:
        """Return whether this worker is currently marked ``DEGRADED``.

        Returns:
            ``True`` when ``self.status == WorkerStatus.DEGRADED``.
        """
        with self._state_lock:
            return self.status == WorkerStatus.DEGRADED

    def next_retry_in_s(self) -> float:
        """Return remaining seconds until the next automatic reconnect probe.

        Returns:
            Non-negative seconds remaining, or ``0.0`` when ready to probe immediately.
        """
        with self._state_lock:
            if self.status != WorkerStatus.DEGRADED:
                return 0.0
            return round(max(0.0, self._next_retry_mono - time.monotonic()), 3)

    def trigger_reconnect_now(self) -> None:
        """Clear the reconnect backoff deadline so the next probe runs immediately."""
        with self._state_lock:
            self._next_retry_mono = 0.0
            self.next_retry_at = time.time() if self.status == WorkerStatus.DEGRADED else None

    def update_endpoint(self, host: str, port: int) -> NodeTransitionEvent | None:
        """Update this worker's target ``(host, port)`` and close any stale socket.

        Args:
            host: New hostname or IP address.
            port: New TCP port number.

        Returns:
            :class:`NodeTransitionEvent` when the endpoint changed, otherwise ``None``.
        """
        new_host = str(host)
        new_port = int(port)
        if new_host == self.host and new_port == self.port:
            return None
        old_ep = f"{self.host}:{self.port}"
        self.host = new_host
        self.port = new_port
        self._close_control_sock()
        self._close_current_sock()
        with self._state_lock:
            self._next_retry_mono = 0.0
            self.next_retry_at = time.time() if self.status == WorkerStatus.DEGRADED else None
            self._local_event_seq += 1
            evt = NodeTransitionEvent(
                seq=self._local_event_seq,
                timestamp=time.time(),
                worker_name=self.name,
                endpoint=f"{new_host}:{new_port}",
                kind=NodeEventKind.ENDPOINT_UPDATED,
                previous_status=self.status,
                status=self.status,
                reason=f"{old_ep} -> {new_host}:{new_port}",
                attempt=self.reconnect_attempts,
                next_retry_in_s=0.0,
                worker_instance_id=self.worker_instance_id,
            )
        self._emit_status_event(evt)
        return evt

    def _close_current_sock(self) -> None:
        """Close and clear the currently cached socket without closing the client."""
        sock_to_close: socket.socket | None = None
        with self._sock_lock:
            sock_to_close = self._sock
            self._sock = None
            self._session_registered = False
        if sock_to_close is not None:
            self._release_sock(sock_to_close)

    def _release_sock(self, sock: socket.socket) -> None:
        """Shut down a compute socket, and close it when no pipeline thread uses it.

        A thread that waits on a socket does not always wake when another thread closes it. The
        shutdown wakes the thread. That thread then calls this method again, which closes the socket.

        Args:
            sock: Compute socket that is no longer in ``self._sock``.
        """
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        with self._state_lock:
            in_use = self._sending_sock is sock or any(f.sock is sock for f in self._inflight)
        if not in_use:
            try:
                sock.close()
            except OSError:
                pass

    def _close_control_sock(self) -> None:
        """Close the control connection, if open."""
        with self._sock_lock:
            sock = self._control_sock
            self._control_sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()

    def _control_call(self, req: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        """Run a payload-free RPC on the control connection of this worker.

        Heartbeats and probes use a connection of their own. A long operation on the compute
        connection therefore cannot delay them, and a probe that times out does not close the
        socket that the operation needs.

        Args:
            req: Command header dictionary.
            timeout: Limit in seconds for the dial and for each reply.

        Returns:
            Response header dictionary.

        Raises:
            WorkerError: If the worker returns an application error.
            OSError: If the worker cannot be reached or does not answer in time.
        """
        started_mono = time.monotonic()
        redialed = False
        with self._control_lock:
            for attempt in range(2):
                with self._sock_lock:
                    sock = self._control_sock
                reused = sock is not None
                try:
                    if sock is None:
                        sock = self._connect(timeout_override=timeout)
                        with self._sock_lock:
                            self._control_sock = sock
                        self._authenticate_on_sock(sock)
                    sock.settimeout(timeout)
                    t0 = time.perf_counter()
                    tx_bytes = send_frame_counted(sock, req, b"")
                    resp, resp_payload, rx_bytes = recv_frame_counted(sock)
                    break
                except _TRANSPORT_ERRORS as exc:
                    self._close_control_sock()
                    with self._state_lock:
                        compute_answered = self._last_seen_mono > started_mono
                        closed = self._closed
                    retry = compute_answered if isinstance(exc, TimeoutError) else reused
                    if attempt == 1 or closed or not retry:
                        raise
                    redialed = reused and not isinstance(exc, TimeoutError)
                except WorkerError:
                    self._close_control_sock()
                    raise
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if self._closed:
            self._close_control_sock()
        instance_id = resp.get("instance_id")
        with self._state_lock:
            restarted = bool(instance_id and self.worker_instance_id and instance_id != self.worker_instance_id)
            compute_idle = not self._inflight
        if restarted or (redialed and compute_idle):
            # The network or the worker dropped the control connection, so the compute
            # connection is dead too. Close it now, so that the next operation dials again.
            self._close_current_sock()
        with self._state_lock:
            self.last_rtt_ms = round(elapsed_ms, 3)
            self.tx_bytes_total += tx_bytes
            self.rx_bytes_total += rx_bytes
            self.rpc_count += 1
            self.commands_sent += 1
        if not resp.get("ok", False):
            raise WorkerError(
                self.name,
                str(resp.get("error", "unknown error")),
                str(resp.get("traceback", "")),
                op_name=f"densor::{str(req['cmd']).lower()}",
            )
        observer = self.rpc_observer
        if observer is not None:
            observer(self.name, RpcCommand(req["cmd"]), 0, len(resp_payload), resp)
        return resp

    def _mark_unreachable(self, exc: BaseException) -> None:
        """Mark the worker ``DEGRADED`` and fail its pending operations after a failed probe.

        Args:
            exc: Transport error raised by the probe.
        """
        self._close_control_sock()
        self._close_current_sock()
        self._mark_degraded(f"{type(exc).__name__}: {exc}")

    def _keep_async_error(self, exc: Exception) -> None:
        """Record a deferred error again after a call that reports it in another way.

        Args:
            exc: Error of a queued RPC that the next ``flush()`` must raise.
        """
        with self._state_lock:
            if self._async_error is None:
                self._async_error = exc

    def flush_while_alive(self, probe_timeout: float) -> None:
        """Drain queued RPCs, and stop waiting only when the worker no longer answers.

        Args:
            probe_timeout: Seconds between liveness checks, and the limit for each check.

        Raises:
            OSError: If the worker stops answering before the queue is empty.
            Exception: Re-raises the first deferred exception observed among async RPCs.
        """
        while True:
            try:
                self.flush(timeout=probe_timeout)
                return
            except TimeoutError:
                self._control_call({"cmd": RpcCommand.PING}, timeout=probe_timeout)

    def _connect(self, timeout_override: float | None = None) -> socket.socket:
        """Open a ``TCP_NODELAY`` socket with TCP keepalive enabled to the worker.

        Args:
            timeout_override: Optional bounded timeout applied to both connect and socket I/O.

        Returns:
            Connected :class:`socket.socket` instance.
        """
        dial_timeout = float(timeout_override) if timeout_override is not None else self.connect_timeout
        sock = socket.create_connection((self.host, self.port), timeout=max(0.05, dial_timeout))
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if hasattr(socket, "SO_NOSIGPIPE"):
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_NOSIGPIPE, 1)
            except OSError:
                pass
        enable_tcp_keepalive(sock, self.keepalive)
        io_timeout = float(timeout_override) if timeout_override is not None else self.timeout
        sock.settimeout(max(0.05, io_timeout))
        with contextlib.suppress(OSError, IndexError):
            self.same_machine = False
            same = sock.getsockname()[0] == sock.getpeername()[0] and self.p2p_port in (None, self.port)
            if same and self.p2p_host is not None:
                # A port forward also has two equal addresses. The connect call of a UDP socket sends nothing.
                with socket.socket(sock.family, socket.SOCK_DGRAM) as probe:
                    probe.connect((self.p2p_host, self.port))
                    same = probe.getsockname()[0] == probe.getpeername()[0]
            self.same_machine = same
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
        self._close_control_sock()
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
            with self._state_lock:
                evt = self._mark_online_locked(
                    instance_id=resp.get("instance_id"),
                    wake_count=resp.get("wake_count"),
                    last_wake_at=resp.get("last_wake_at"),
                    reason="session_registered",
                )
            self._emit_status_event(evt)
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
        with self._state_lock:
            evt = self._mark_online_locked(
                instance_id=resp.get("instance_id"),
                wake_count=resp.get("wake_count"),
                last_wake_at=resp.get("last_wake_at"),
                reason="ping_ok",
            )
        self._emit_status_event(evt)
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
                sock.settimeout(reply_timeout(req, self.timeout))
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
                with self._state_lock:
                    online_evt = self._mark_online_locked(
                        instance_id=resp.get("instance_id"),
                        wake_count=resp.get("wake_count"),
                        last_wake_at=resp.get("last_wake_at"),
                        reason="rpc_ok",
                    )
                self._emit_status_event(online_evt)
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
            except (EOFError, OSError, BrokenPipeError, ConnectionResetError, TimeoutError) as exc:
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
                    self._mark_degraded(f"{type(last_exc).__name__}: {last_exc}")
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
            if c.sink is not None:
                c.sink.set_result(resp_payload)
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
        if any(c.done_event is None for c in cmds):
            self.async_failures += 1
        for c in cmds:
            if c.cmd_seq > 0 and c.cmd_seq > self._completed_cmd_seq:
                self._completed_cmd_seq = c.cmd_seq
            if c.sink is not None:
                c.sink.set_error(exc)
            if c.done_event is not None:
                c.error = exc
                c.done_event.set()
            elif record_async and c.sink is None and self._async_error is None:
                # The target worker of a relay reports the error of the source, so that it is raised once.
                self._async_error = exc
        self._caller_cond.notify_all()
        self._writer_cond.notify_all()

    def _writer_loop(self) -> None:
        """Background writer loop coalescing batchable RPCs and pipelining wire frames."""
        while self._write_frame():
            pass

    def _write_frame(self) -> bool:
        """Wait for commands and send them as one frame.

        This is a method of its own, because the waiting writer thread must not keep the last
        commands in a local variable. The traceback of an error can hold all tensors of the caller.

        Returns:
            Whether the client is still open.
        """
        cmds: list[_QueuedCommand] = []
        with self._state_lock:
            while not self._closed and (
                not self._send_queue
                or (not self._batch_confirmed and any(f.is_batch for f in self._inflight))
            ):
                self._writer_cond.wait()
            if self._closed:
                return False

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
                    return False

            head = self._send_queue[0]
            pending = head.payload if isinstance(head.payload, PendingPayload) else None
            if pending is None and head.batchable and self._batch_supported and self.batch_max_size > 1:
                while self._send_queue and self._send_queue[0].batchable and len(cmds) < self.batch_max_size:
                    cmds.append(self._send_queue.popleft())
            else:
                cmds.append(self._send_queue.popleft())

        if pending is not None and not self._receive_pending(cmds[0], pending):
            return not self._closed

        with self._state_lock:
            # Another thread can replace the socket while the writer waits for a pending payload.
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
                    return False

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
            except (EOFError, OSError, BrokenPipeError, ConnectionResetError, TimeoutError) as exc:
                if new_sock is not None:
                    try:
                        new_sock.close()
                    except OSError:
                        pass
                deg_evt: NodeTransitionEvent | None = None
                with self._state_lock:
                    if len(cmds) == 1 and cmds[0].retryable and not self._closed:
                        cmds[0].attempt = 1
                        self._send_queue.appendleft(cmds[0])
                        self._writer_cond.notify()
                    else:
                        deg_evt = self._mark_degraded_locked(f"{type(exc).__name__}: {exc}")
                        self._settle_cmds_error_locked(
                            cmds,
                            ConnectionError(
                                f"Failed to reach densor worker {self.name} ({self.host}:{self.port}): {exc}"
                            ),
                        )
                self._emit_status_event(deg_evt)
                return True
            except Exception as exc:
                if new_sock is not None:
                    try:
                        new_sock.close()
                    except OSError:
                        pass
                with self._state_lock:
                    self._settle_cmds_error_locked(cmds, exc)
                return True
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
                return False
            with self._sock_lock:
                replaced, self._sock = self._sock, new_sock
                sock = new_sock
            if replaced is not None:
                # A reconnect probe connected at the same time.
                replaced.close()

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
                assert not isinstance(cmds[0].payload, PendingPayload)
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
            return True

        t0 = time.perf_counter()
        with self._state_lock:
            self._sending_sock = sock
        try:
            tx_bytes = send_frame_counted(sock, wire_req, wire_payload)
        except (EOFError, OSError, BrokenPipeError, ConnectionResetError, TimeoutError) as exc:
            with self._sock_lock:
                if self._sock is sock:
                    self._sock = None
                    self._session_registered = False
            with self._state_lock:
                self._sending_sock = None
            self._release_sock(sock)
            deg_evt_send: NodeTransitionEvent | None = None
            with self._state_lock:
                if len(self._inflight) == 0 and len(cmds) == 1 and cmds[0].retryable and not self._closed:
                    cmds[0].attempt = 1
                    self._send_queue.appendleft(cmds[0])
                    self._writer_cond.notify()
                else:
                    deg_evt_send = self._mark_degraded_locked(f"{type(exc).__name__}: {exc}")
                    self._settle_cmds_error_locked(
                        cmds,
                        ConnectionError(
                            f"Failed to reach densor worker {self.name} ({self.host}:{self.port}): {exc}"
                        ),
                    )
            self._emit_status_event(deg_evt_send)
            return True
        except Exception as exc:
            logger.warning("WorkerClient %s failed to send frame: %s", self.name, exc)
            with self._sock_lock:
                if self._sock is sock:
                    self._sock = None
                    self._session_registered = False
            with self._state_lock:
                self._sending_sock = None
            self._release_sock(sock)
            with self._state_lock:
                self._settle_cmds_error_locked(cmds, exc)
            return True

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
            self._sending_sock = None
            self._inflight.append(frame)
            self._reader_cond.notify()
        return True

    def _receive_pending(self, cmd: _QueuedCommand, pending: PendingPayload) -> bool:
        """Wait for the payload of a command that comes from another command.

        Args:
            cmd: Command that is next to send.
            pending: Payload of the command.

        Returns:
            Whether the command has its bytes. If not, the command has ended with an error.
        """
        while not pending.wait(0.2):
            if self._closed:
                with self._state_lock:
                    error = ConnectionError(f"WorkerClient {self.name} closed")
                    self._settle_cmds_error_locked([cmd], error, record_async=False)
                return False
        try:
            cmd.payload = pending.result()
        except Exception as exc:
            error = RelaySourceError(str(exc)) if isinstance(exc, _TRANSPORT_ERRORS) else exc
            with self._state_lock:
                # A flush must not end before the commands that were sent earlier.
                while self._inflight and not self._closed:
                    self._writer_cond.wait()
                self._settle_cmds_error_locked([cmd], error, record_async=not self._closed)
            return False
        return True

    def _reader_loop(self) -> None:
        """Background reader loop consuming pipelined responses in strict FIFO order."""
        while True:
            with self._state_lock:
                while not self._inflight and not self._closed:
                    self._reader_cond.wait()
                if self._closed and not self._inflight:
                    break
            self._read_frame()

    def _read_frame(self) -> None:
        """Receive the response of the oldest frame and give it to the commands of the frame.

        This is a method of its own, because the waiting reader thread must not keep the last frame
        in a local variable. The traceback of an error can hold all tensors of the caller.
        """
        with self._state_lock:
            if not self._inflight:
                return
            frame = self._inflight[0]

        try:
            frame.sock.settimeout(max(reply_timeout(c.req, self.timeout) for c in frame.cmds))
            resp, resp_payload, rx_bytes = recv_frame_counted(frame.sock)
        except (EOFError, OSError, BrokenPipeError, ConnectionResetError, TimeoutError) as exc:
            with self._sock_lock:
                if self._sock is frame.sock:
                    self._sock = None
                    self._session_registered = False
            deg_evt_recv: NodeTransitionEvent | None = None
            with self._state_lock:
                popped: list[_InflightFrame] = []
                while self._inflight and self._inflight[0].sock is frame.sock:
                    popped.append(self._inflight.popleft())
                if (
                    len(popped) == 1
                    and len(popped[0].cmds) == 1
                    and popped[0].cmds[0].retryable
                    and not self._closed
                ):
                    retry_cmd = popped[0].cmds[0]
                    retry_cmd.attempt = 1
                    self._send_queue.appendleft(retry_cmd)
                    self._writer_cond.notify_all()
                    self._reader_cond.notify_all()
                else:
                    deg_evt_recv = self._mark_degraded_locked(f"{type(exc).__name__}: {exc}")
                    conn_err = ConnectionError(
                        f"Failed to reach densor worker {self.name} ({self.host}:{self.port}): {exc}"
                    )
                    for f in popped:
                        self._settle_cmds_error_locked(f.cmds, conn_err)
                    self._writer_cond.notify_all()
            self._release_sock(frame.sock)
            self._emit_status_event(deg_evt_recv)
            return
        except Exception as exc:
            logger.warning("WorkerClient %s failed to receive/decode frame: %s", self.name, exc)
            with self._sock_lock:
                if self._sock is frame.sock:
                    self._sock = None
                    self._session_registered = False
            with self._state_lock:
                popped_err: list[_InflightFrame] = []
                while self._inflight and self._inflight[0].sock is frame.sock:
                    popped_err.append(self._inflight.popleft())
                if not popped_err and self._inflight and self._inflight[0] is frame:
                    popped_err.append(self._inflight.popleft())
                for f in popped_err:
                    self._settle_cmds_error_locked(f.cmds, exc)
                self._writer_cond.notify_all()
            self._release_sock(frame.sock)
            return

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
                return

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
                online_evt_reader = self._mark_online_locked(
                    instance_id=resp.get("instance_id"),
                    wake_count=resp.get("wake_count"),
                    last_wake_at=resp.get("last_wake_at"),
                    reason="rpc_ok",
                )
                observer = self.rpc_observer
            else:
                online_evt_reader = None

        self._emit_status_event(online_evt_reader)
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
    ) -> tuple[dict[str, Any], bytes]:
        """Submit a synchronous RPC through the active pipeline and wait for its result.

        Args:
            req: Command header dictionary.
            payload: Optional binary payload bytes.
            op_name: Optional ATen operation name for error attribution.
            call_site: Optional originating Python call site.

        Returns:
            Tuple of ``(response_header_dict, response_payload_bytes)``.
        """
        done_evt = threading.Event()
        with self._state_lock:
            if self._closed:
                raise ConnectionError(f"WorkerClient {self.name} is closed")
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
                done_event=done_evt,
            )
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
    ) -> tuple[dict[str, Any], bytes]:
        """Execute a synchronous RPC via direct socket or the active async pipeline.

        Args:
            req: Command header dictionary.
            payload: Optional binary payload bytes.
            op_name: Optional ATen operation name for error attribution.
            call_site: Optional originating Python call site.
            flush_first: Drain pending async commands before running when ``True``.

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

    def heartbeat(self, *, timeout: float | None = None) -> dict[str, Any] | None:
        """Send a lease heartbeat on the control connection.

        Args:
            timeout: Optional bounded wait timeout in seconds (defaults to ``probe_timeout``).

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
        eff_timeout = float(timeout) if timeout is not None else self.probe_timeout
        try:
            resp = self._control_call(req, timeout=max(0.05, eff_timeout))
        except WorkerError as exc:
            if "Unknown RPC command" in exc.remote_error:
                self._session_supported = False
                return None
            raise
        except _TRANSPORT_ERRORS as exc:
            self._mark_unreachable(exc)
            raise
        with self._state_lock:
            evt = self._mark_online_locked(instance_id=resp.get("instance_id"), reason="heartbeat_ok")
        self._emit_status_event(evt)
        return resp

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
        """Return cumulative RPC, batching, RTT, bandwidth, eviction, and health statistics.

        Returns:
            Dictionary of client-observed network and resilience telemetry.
        """
        with self._state_lock:
            is_deg = self.status == WorkerStatus.DEGRADED
            retry_in = round(max(0.0, self._next_retry_mono - time.monotonic()), 3) if is_deg else 0.0
            return {
                "name": self.name,
                "endpoint": f"{self.host}:{self.port}",
                "status": self.status,
                "degraded": is_deg,
                "disconnect_count": self.disconnect_count,
                "reconnect_count": self.reconnect_count,
                "reconnect_attempts": self.reconnect_attempts,
                "next_retry_in_s": retry_in if is_deg else None,
                "last_seen_at": self.last_seen_at,
                "degraded_since": self.degraded_since,
                "last_error": self.last_error,
                "worker_instance_id": self.worker_instance_id,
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
        payload: bytes | PendingPayload = b"",
        *,
        op_name: str | None = None,
        call_site: CallSite | None = None,
        sink: PendingPayload | None = None,
    ) -> None:
        """Enqueue an RPC onto this worker's FIFO async pipeline without blocking.

        Args:
            req: Command header dictionary.
            payload: Optional binary payload bytes. The writer thread waits for a pending payload.
            sink: Receiver of the response payload. Without it, the response payload is dropped.
            op_name: Optional ATen operation name for error attribution.
            call_site: Optional originating Python call site.

        Raises:
            ConnectionError: If the client has already been closed.
        """
        resolved_site = call_site if call_site is not None else capture_call_site()
        self._ensure_pipeline()
        payload_len = len(payload)
        alone = payload_len > 0 or sink is not None or isinstance(payload, PendingPayload)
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
                batchable=(not alone and cmd_enum not in NON_BATCHABLE_COMMANDS),
                sink=sink,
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

    def flush(self, timeout: float | None = None) -> None:
        """Drain all queued async RPCs for this worker and surface any deferred error.

        Args:
            timeout: Optional maximum seconds to wait before raising ``TimeoutError``.

        Raises:
            TimeoutError: If ``timeout`` expires before pending RPCs complete.
            Exception: Re-raises the first deferred exception observed among async RPCs.
        """
        target_seq = self.request_flush()
        deadline = (time.monotonic() + max(0.05, float(timeout))) if timeout is not None else None
        with self._state_lock:
            if self._pipeline_started:
                while not self._closed and self._completed_cmd_seq < target_seq:
                    if deadline is not None:
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            err_on_to = self._async_error
                            self._async_error = None
                            if err_on_to is not None:
                                raise err_on_to
                            raise TimeoutError(
                                f"Timed out flushing pending RPCs on worker {self.name} ({self.host}:{self.port})"
                            )
                        self._caller_cond.wait(timeout=min(0.5, rem))
                    else:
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
        flush_first: bool = True,
    ) -> tuple[dict[str, Any], bytes]:
        """Execute a synchronous RPC after all queued async RPCs.

        Args:
            req: Command header dictionary.
            payload: Optional binary payload bytes.
            op_name: Optional ATen operation name for error attribution.
            call_site: Optional originating Python call site.
            flush_first: Raise a deferred error of an earlier async RPC first. When ``False``, such
                an error stays recorded for the next ``flush()``. The command order is the same.

        Returns:
            Tuple of ``(response_header_dict, response_payload_bytes)``.
        """
        resolved_site = call_site if call_site is not None else capture_call_site()
        return self._call_direct_or_pipeline(
            req,
            payload,
            op_name=op_name,
            call_site=resolved_site,
            flush_first=flush_first,
        )

    def _augment_online_info(self, resp: dict[str, Any]) -> dict[str, Any]:
        """Cache and enrich a successful worker ``INFO`` response with health metadata.

        Args:
            resp: Raw worker ``INFO`` response dictionary.

        Returns:
            Enriched telemetry dictionary marked ``WorkerStatus.ONLINE``.
        """
        out = dict(resp)
        out["endpoint"] = f"{self.host}:{self.port}"
        out.setdefault("name", self.name)
        raw_backend = out.get("backend")
        with self._state_lock:
            evt = self._mark_online_locked(
                instance_id=out.get("instance_id"),
                wake_count=out.get("wake_count"),
                last_wake_at=out.get("last_wake_at"),
                reason="info_ok",
            )
            if raw_backend is not None:
                try:
                    self._last_backend = Backend(str(raw_backend).lower())
                except ValueError:
                    pass
            if out.get("device_name"):
                self._last_device_name = str(out["device_name"])
            out["status"] = WorkerStatus.ONLINE
            out["degraded"] = False
            out["last_seen_at"] = self.last_seen_at
            out["degraded_since"] = None
            out["reconnect_attempts"] = 0
            out["reconnect_count"] = self.reconnect_count
            out["disconnect_count"] = self.disconnect_count
            out["next_retry_in_s"] = None
            out["worker_instance_id"] = self.worker_instance_id
            out["error"] = None
            self._last_good_info = dict(out)
        self._emit_status_event(evt)
        return out

    def _degraded_info_locked(self, error: str | None = None) -> dict[str, Any]:
        """Build a degraded telemetry dictionary while holding ``_state_lock``.

        Args:
            error: Optional override error text.

        Returns:
            Telemetry dictionary matching ``INFO`` keys with ``status=WorkerStatus.DEGRADED``.
        """
        retry_in = round(max(0.0, self._next_retry_mono - time.monotonic()), 3)
        err_msg = error if error is not None else (self.last_error or "unreachable")
        backend = self._last_backend if self._last_backend is not None else Backend.OFFLINE
        dev_name = self._last_device_name or "Worker Degraded"
        return {
            "ok": False,
            "name": self.name,
            "endpoint": f"{self.host}:{self.port}",
            "status": WorkerStatus.DEGRADED,
            "degraded": True,
            "backend": backend,
            "device_name": dev_name,
            "auth_enabled": self.auth_token is not None,
            "total_vram": 0,
            "used_vram": 0,
            "tier0_total": 0,
            "tier0_used": 0,
            "tier0_shard_bytes": 0,
            "tier0_shards": 0,
            "tier1_total": 0,
            "tier1_used": 0,
            "tier1_shards": 0,
            "tier1_pinned_bytes": 0,
            "tier1_enabled": False,
            "tier2_total": 0,
            "tier2_used": 0,
            "tier2_shards": 0,
            "tier2_enabled": False,
            "tier2_arenas": 0,
            "tier2_arena_bytes": 0,
            "tier2_spills": 0,
            "tier2_promotions": 0,
            "tier2_prefetches": 0,
            "evictions": 0,
            "promotions": 0,
            "host_ram_total": 0,
            "host_ram_used": 0,
            "driver_vram": 0,
            "torch_allocated": 0,
            "torch_reserved": 0,
            "shard_bytes": 0,
            "num_shards": 0,
            "session_count": 0,
            "sessions": [],
            "util_gpu": 0,
            "ioreg_in_use": 0,
            "ioreg_alloc": 0,
            "error": err_msg,
            "last_seen_at": self.last_seen_at,
            "degraded_since": self.degraded_since,
            "reconnect_attempts": self.reconnect_attempts,
            "reconnect_count": self.reconnect_count,
            "disconnect_count": self.disconnect_count,
            "next_retry_in_s": retry_in,
            "worker_instance_id": self.worker_instance_id,
            "wake_count": self._wake_count,
            "last_wake_at": self._last_wake_at,
            "pid": None,
        }

    def degraded_info(self, error: str | None = None) -> dict[str, Any]:
        """Construct a non-blocking telemetry dictionary representing a degraded worker.

        Args:
            error: Optional override error text.

        Returns:
            Telemetry dictionary matching ``INFO`` keys with ``status=WorkerStatus.DEGRADED``.
        """
        with self._state_lock:
            return self._degraded_info_locked(error)

    def info(self) -> dict[str, Any]:
        """Query live memory, tiering, and session telemetry via an ``INFO`` RPC.

        Returns:
            Worker telemetry dictionary augmented with ``"endpoint"`` and health fields.
        """
        resp, _ = self.call({"cmd": RpcCommand.INFO})
        return self._augment_online_info(resp)

    def probe_info(
        self,
        timeout: float | None = None,
        *,
        force: bool = False,
    ) -> dict[str, Any]:
        """Probe worker ``INFO`` with a bounded timeout, returning degraded status on failure.

        If the worker is already ``DEGRADED`` and within its exponential backoff window
        (and ``force`` is ``False``), returns :meth:`degraded_info` immediately without
        opening a socket. Application-level :class:`WorkerError` exceptions are always
        re-raised so sync-barrier error propagation stays intact.

        Args:
            timeout: Optional bounded probe timeout in seconds (defaults to ``probe_timeout``).
            force: Ignore backoff cooldown and attempt a probe immediately when ``True``.

        Returns:
            Enriched online ``INFO`` dictionary or :meth:`degraded_info` dictionary.

        Raises:
            WorkerError: If the worker executes the RPC and returns an application error.
        """
        eff_timeout = max(0.05, float(timeout) if timeout is not None else self.probe_timeout)
        with self._state_lock:
            if self._closed:
                return self._degraded_info_locked("client closed")
            if self.status == WorkerStatus.DEGRADED and not force and time.monotonic() < self._next_retry_mono:
                return self._degraded_info_locked()
            needs_reconnect = self.status == WorkerStatus.DEGRADED and self._pending_cmd_count == 0

        with self._sock_lock:
            needs_reconnect = needs_reconnect and self._sock is None

        if not needs_reconnect:
            try:
                return self._augment_online_info(self._control_call({"cmd": RpcCommand.INFO}, timeout=eff_timeout))
            except _TRANSPORT_ERRORS as exc:
                self._mark_unreachable(exc)
                return self.degraded_info()

        new_sock: socket.socket | None = None
        try:
            new_sock = self._connect(timeout_override=eff_timeout)
            self._session_registered = False
            self._authenticate_on_sock(new_sock)
            if self.session_id is not None and self._session_supported:
                self._register_session_on_sock(new_sock)
            self._probe_wire_on_sock(new_sock)
            t0 = time.perf_counter()
            tx_bytes = send_frame_counted(new_sock, {"cmd": RpcCommand.INFO}, b"")
            resp, _resp_payload, rx_bytes = recv_frame_counted(new_sock)
            elapsed_s = max(time.perf_counter() - t0, 1e-9)
            with self._state_lock:
                self.last_rtt_ms = round(elapsed_s * 1000.0, 3)
                self.tx_bytes_total += tx_bytes
                self.rx_bytes_total += rx_bytes
                self.rpc_count += 1
                self.commands_sent += 1
            if not resp.get("ok", False):
                raise WorkerError(
                    self.name,
                    str(resp.get("error", "INFO failed")),
                    str(resp.get("traceback", "")),
                    op_name="densor::info",
                )
            new_sock.settimeout(max(0.05, self.timeout))
            with self._sock_lock:
                # The writer thread can connect first. Its socket stays, and this one is closed.
                # The probe never reads from it, because the reader thread waits there for replies.
                if self._sock is None:
                    self._sock, new_sock = new_sock, None
            return self._augment_online_info(resp)
        except _TRANSPORT_ERRORS as exc:
            self._mark_degraded(f"{type(exc).__name__}: {exc}")
            return self.degraded_info()
        finally:
            if new_sock is not None:
                new_sock.close()

    def try_reconnect(self, *, timeout: float | None = None, force: bool = False) -> bool:
        """Attempt to reconnect and re-register this worker's session if degraded.

        Args:
            timeout: Optional bounded probe timeout in seconds.
            force: Bypass backoff timer and probe immediately when ``True``.

        Returns:
            ``True`` if the worker is now ``ONLINE``, otherwise ``False``.
        """
        try:
            res = self.probe_info(timeout=timeout, force=force)
            return res.get("status") == WorkerStatus.ONLINE
        except WorkerError:
            return False


class RpcRecorder(Protocol):
    """Receiver of the commands that one thread sends with a ``ClusterClient``."""

    thread_id: int
    data_dependent_ops: list[str]
    counters: tuple[int, ...]

    def record(
        self,
        items: Sequence[tuple[int, dict[str, Any], bytes | PendingPayload]],
        responses: Sequence[tuple[dict[str, Any], bytes | PendingPayload]] | None = None,
    ) -> None:
        """Record commands in the order of the calls.

        Args:
            items: List of ``(worker_idx, req_dict, payload_bytes)`` tuples.
            responses: Response of each item, or ``None`` for queued commands.
        """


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
        timeout: float = 60.0,
        connect_timeout: float | None = None,
        probe_timeout: float | None = None,
        backoff: BackoffPolicy | None = None,
        keepalive: KeepaliveConfig | None = None,
        on_node_event: StatusChangeCallback | None = None,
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
            timeout: Compute RPC socket timeout in seconds.
            connect_timeout: Optional bounded TCP dial timeout in seconds.
            probe_timeout: Optional bounded liveness/``INFO`` probe timeout in seconds.
            backoff: Optional exponential reconnect :class:`BackoffPolicy`.
            keepalive: Optional OS TCP :class:`KeepaliveConfig`.
            on_node_event: Optional callback notified on worker state transitions.

        Raises:
            ValueError: If ``endpoints`` is empty.
        """
        if not endpoints:
            raise ValueError("ClusterClient requires at least one worker endpoint")
        self._rpc_observer: RpcObserver | None = rpc_observer
        self._on_node_event: StatusChangeCallback | None = on_node_event
        self._event_lock: threading.Lock = threading.Lock()
        self._event_seq: int = 0
        self._node_events: deque[NodeTransitionEvent] = deque(maxlen=100)
        self._p2p_controller: Any = None
        self.session_id: str | None = session_id
        self.lease_ttl_s: float = max(0.05, float(lease_ttl_s))
        self.ephemeral: bool = bool(ephemeral)
        self.owner_pid: int | None = owner_pid
        self.hostname: str | None = hostname
        self.backoff: BackoffPolicy = backoff if backoff is not None else BackoffPolicy.from_env()
        self.keepalive: KeepaliveConfig = keepalive if keepalive is not None else KeepaliveConfig.from_env()
        self.connect_timeout: float = resolve_connect_timeout_s(connect_timeout)
        self.probe_timeout: float = resolve_probe_timeout_s(probe_timeout)
        self.workers: list[WorkerClient] = [
            WorkerClient(
                str(ep["host"]),
                int(ep["port"]),
                name=str(ep["name"]) if ep.get("name") is not None else None,
                timeout=timeout,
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
                connect_timeout=self.connect_timeout,
                probe_timeout=self.probe_timeout,
                backoff=self.backoff,
                keepalive=self.keepalive,
                on_status_change=self._record_node_event,
            )
            for ep in endpoints
        ]
        self.recorder: RpcRecorder | None = None
        self._pool: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=max(2, len(self.workers) * 2),
            thread_name_prefix="densor-rpc",
        )
        # Heartbeats and reconnect probes must not wait behind blocked compute RPCs.
        self._control_pool: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=max(2, len(self.workers) * 2),
            thread_name_prefix="densor-control",
        )
        if self.session_id is not None and auto_register:
            self.register_session(best_effort=True)

    def _record_node_event(self, event: NodeTransitionEvent) -> None:
        """Record a worker transition event and forward it to ``on_node_event``.

        Args:
            event: Worker transition event emitted by a :class:`WorkerClient`.
        """
        with self._event_lock:
            self._event_seq += 1
            numbered = NodeTransitionEvent(
                seq=self._event_seq,
                timestamp=event.timestamp,
                worker_name=event.worker_name,
                endpoint=event.endpoint,
                kind=event.kind,
                previous_status=event.previous_status,
                status=event.status,
                reason=event.reason,
                attempt=event.attempt,
                next_retry_in_s=event.next_retry_in_s,
                worker_instance_id=event.worker_instance_id,
            )
            self._node_events.append(numbered)
        cb = self._on_node_event
        if cb is not None:
            try:
                cb(numbered)
            except Exception as exc:
                logger.warning("ClusterClient on_node_event callback failed: %s", exc)

    def set_node_event_callback(self, callback: StatusChangeCallback | None) -> None:
        """Set or clear the cluster-level worker transition event callback.

        Args:
            callback: Callable receiving :class:`NodeTransitionEvent`, or ``None``.
        """
        self._on_node_event = callback

    def recent_node_events(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent worker state transition events newest-first.

        Args:
            limit: Maximum number of events to return.

        Returns:
            List of serialized :class:`NodeTransitionEvent` dictionaries.
        """
        with self._event_lock:
            items = list(self._node_events)
        items.reverse()
        if limit >= 0:
            items = items[:limit]
        return [e.to_dict() for e in items]

    def online_worker_indices(self) -> list[int]:
        """Return indices of workers currently in ``WorkerStatus.ONLINE``.

        Returns:
            Ordered list of online worker indices.
        """
        return [idx for idx, w in enumerate(self.workers) if not w.is_degraded()]

    def degraded_worker_indices(self) -> list[int]:
        """Return indices of workers currently in ``WorkerStatus.DEGRADED``.

        Returns:
            Ordered list of degraded worker indices.
        """
        return [idx for idx, w in enumerate(self.workers) if w.is_degraded()]

    def is_degraded(self) -> bool:
        """Return whether at least one worker is currently ``DEGRADED``.

        Returns:
            ``True`` when any worker is degraded.
        """
        return any(w.is_degraded() for w in self.workers)

    def cluster_health(self) -> ClusterHealth:
        """Return the aggregate :class:`ClusterHealth` across all configured workers.

        Returns:
            ``HEALTHY``, ``DEGRADED``, or ``OFFLINE`` depending on online counts.
        """
        n_total = len(self.workers)
        n_online = len(self.online_worker_indices())
        if n_total == 0 or n_online == 0:
            return ClusterHealth.OFFLINE
        if n_online < n_total:
            return ClusterHealth.DEGRADED
        return ClusterHealth.HEALTHY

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
        """Send lease heartbeats to online workers and probe degraded workers due for retry.

        Returns:
            Number of workers that acknowledged the heartbeat or reconnected.
        """
        def _hb(_idx: int, w: WorkerClient) -> int:
            """Send a heartbeat or due reconnect probe to one worker.

            Args:
                _idx: Worker index.
                w: Target worker client.

            Returns:
                ``1`` if acknowledged/reconnected, otherwise ``0``.
            """
            if w.is_degraded():
                return 1 if w.try_reconnect(timeout=self.probe_timeout, force=False) else 0
            try:
                resp = w.heartbeat(timeout=self.probe_timeout)
                return 1 if resp is not None else 0
            except (ConnectionError, OSError, TimeoutError, WorkerError):
                return 0

        return sum(self.map_workers(_hb, pool=self._control_pool))

    def probe_degraded(
        self,
        *,
        force: bool = False,
        timeout: float | None = None,
    ) -> list[str]:
        """Probe degraded workers and return the names of any that hot-rejoined.

        Args:
            force: Ignore exponential backoff timers when ``True``.
            timeout: Optional bounded probe timeout in seconds.

        Returns:
            List of worker names that transitioned back to ``WorkerStatus.ONLINE``.
        """
        targets = self.degraded_worker_indices()
        if not targets:
            return []
        eff_timeout = float(timeout) if timeout is not None else self.probe_timeout

        def _probe(w: WorkerClient) -> str | None:
            """Attempt a reconnect probe on one degraded worker.

            Args:
                w: Target degraded worker client.

            Returns:
                Worker name if reconnected, otherwise ``None``.
            """
            return w.name if w.try_reconnect(timeout=eff_timeout, force=force) else None

        results = self.map_subset([(idx, _probe) for idx in targets], pool=self._control_pool)
        return [name for name in results if name is not None]

    def handle_rejoin_beacon(
        self,
        beacon: dict[str, Any],
        *,
        allow_endpoint_update: bool = False,
    ) -> bool:
        """Process a verified worker rejoin beacon as a reconnect wake hint.

        Args:
            beacon: Verified beacon dictionary containing ``worker_name`` and optional ``host``/``port``.
            allow_endpoint_update: Allow updating the worker's target ``(host, port)`` only when
                the caller has authenticated the beacon and explicitly opted in.

        Returns:
            ``True`` if the matched worker is now ``ONLINE``, otherwise ``False``.
        """
        target_name = str(beacon.get("worker_name") or "").strip()
        target_port = beacon.get("port")
        target_host = beacon.get("host")
        matched: WorkerClient | None = None
        for w in self.workers:
            if target_name and w.name == target_name:
                matched = w
                break
        if matched is None and target_port is not None:
            try:
                p_int = int(target_port)
            except (TypeError, ValueError):
                p_int = -1
            for w in self.workers:
                if w.port == p_int:
                    matched = w
                    break
        if matched is None:
            return False

        if allow_endpoint_update and target_host and target_port is not None:
            try:
                matched.update_endpoint(str(target_host), int(target_port))
            except (TypeError, ValueError):
                pass
        else:
            matched.trigger_reconnect_now()
        return matched.try_reconnect(timeout=self.probe_timeout, force=True)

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

    def map_workers(self, fn: Callable[[int, WorkerClient], T], *, pool: ThreadPoolExecutor | None = None) -> list[T]:
        """Execute ``fn(idx, client)`` across all workers and gather results.

        Args:
            fn: Callable accepting ``(worker_index, worker_client)``.
            pool: Optional thread pool that replaces the default compute pool.

        Returns:
            Ordered list of per-worker return values.
        """
        if len(self.workers) == 1:
            return [fn(0, self.workers[0])]
        executor = pool if pool is not None else self._pool
        futures = [executor.submit(fn, idx, w) for idx, w in enumerate(self.workers)]
        return _await_all_futures(futures)

    def map_subset(
        self,
        tasks: Sequence[tuple[int, Callable[[WorkerClient], T]]],
        *,
        pool: ThreadPoolExecutor | None = None,
    ) -> list[T]:
        """Execute targeted callables on a subset of worker indices.

        Args:
            tasks: List of ``(worker_idx, fn)`` pairs.
            pool: Optional thread pool that replaces the default compute pool.

        Returns:
            Ordered list of task return values.
        """
        if len(tasks) == 1:
            idx, fn = tasks[0]
            return [fn(self.workers[idx])]
        executor = pool if pool is not None else self._pool
        futures = [executor.submit(fn, self.workers[idx]) for idx, fn in tasks]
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
        recorder = self.recorder
        if recorder is not None and recorder.thread_id == threading.get_ident():
            recorder.record(items)
        for w_idx, req, payload in items:
            self.workers[w_idx].enqueue(
                req,
                payload,
                op_name=op_name,
                call_site=resolved_site,
            )

    def relay(
        self,
        source: tuple[int, dict[str, Any]],
        target: tuple[int, dict[str, Any]],
        nbytes: int,
        *,
        op_name: str | None = None,
        call_site: CallSite | None = None,
    ) -> None:
        """Send the response of one worker to another worker without waiting for it.

        Args:
            source: Worker index and request that reads the bytes.
            target: Worker index and request that gets the bytes as its payload.
            nbytes: Number of bytes.
            op_name: Optional ATen operation name for error attribution.
            call_site: Optional originating Python call site.
        """
        site = call_site if call_site is not None else capture_call_site()
        payload = PendingPayload(nbytes)
        recorder = self.recorder
        if recorder is not None and recorder.thread_id == threading.get_ident():
            recorder.record([(*source, b""), (*target, payload)], [({}, payload), ({}, b"")])
        # The read is first in the queue, so that no worker can wait for a command behind its own.
        self.workers[source[0]].enqueue(source[1], op_name=op_name, call_site=site, sink=payload)
        self.workers[target[0]].enqueue(target[1], payload, op_name=op_name, call_site=site)

    def call_rpc(
        self,
        items: list[tuple[int, dict[str, Any], bytes]],
        *,
        op_name: str | None = None,
        call_site: CallSite | None = None,
        flush_first: bool = True,
    ) -> list[tuple[dict[str, Any], bytes]]:
        """Execute synchronous RPCs across targeted workers in parallel.

        Args:
            items: List of ``(worker_idx, req_dict, payload_bytes)`` tuples.
            op_name: Optional ATen operation name for error attribution.
            call_site: Optional originating Python call site.
            flush_first: Raise deferred errors of earlier async RPCs first.

        Returns:
            Ordered list of ``(resp_header, resp_payload)`` tuples.
        """
        resolved_site = call_site if call_site is not None else capture_call_site()
        recorder = self.recorder
        responses = self._call_workers(items, op_name=op_name, call_site=resolved_site, flush_first=flush_first)
        if recorder is not None and recorder.thread_id == threading.get_ident():
            recorder.record(items, responses)
        return responses

    def _call_workers(
        self,
        items: list[tuple[int, dict[str, Any], bytes]],
        *,
        op_name: str | None,
        call_site: CallSite | None,
        flush_first: bool,
    ) -> list[tuple[dict[str, Any], bytes]]:
        """Run synchronous RPCs in parallel without recording them.

        Args:
            items: List of ``(worker_idx, req_dict, payload_bytes)`` tuples.
            op_name: Optional ATen operation name for error attribution.
            call_site: Originating Python call site.
            flush_first: Drain pending async commands first.

        Returns:
            Ordered list of ``(resp_header, resp_payload)`` tuples.
        """
        if len(items) == 1:
            w_idx, req, payload = items[0]
            return [
                self.workers[w_idx].call(
                    req,
                    payload,
                    op_name=op_name,
                    call_site=call_site,
                    flush_first=flush_first,
                )
            ]
        futures = [
            self._pool.submit(
                self.workers[w_idx].call,
                req,
                payload,
                op_name=op_name,
                call_site=call_site,
                flush_first=flush_first,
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

    def info(
        self,
        *,
        allow_degraded: bool = True,
        timeout: float | None = None,
        force_probe: bool = False,
    ) -> list[dict[str, Any]]:
        """Flush pending async queues and fetch live ``INFO`` telemetry from all workers.

        Application-level :class:`WorkerError` exceptions raised during flush or RPC
        execution are always propagated so sync-barrier error semantics remain intact.
        When ``allow_degraded`` is ``True``, transport and timeout failures return
        structured ``WorkerStatus.DEGRADED`` rows instead of hanging for 60 seconds.

        Args:
            allow_degraded: Return degraded rows for unreachable workers when ``True``.
            timeout: Optional bounded per-worker probe timeout in seconds.
            force_probe: Ignore backoff cooldowns and probe degraded workers immediately.

        Returns:
            List of per-worker telemetry dictionaries.
        """
        eff_timeout = float(timeout) if timeout is not None else self.probe_timeout
        if not allow_degraded:
            self.flush()
            return self.map_workers(lambda _idx, w: w.info())

        for w in self.workers:
            w.request_flush()
        first_worker_err: WorkerError | None = None
        for w in self.workers:
            try:
                w.flush_while_alive(eff_timeout)
            except WorkerError as exc:
                if first_worker_err is None:
                    first_worker_err = exc
            except _TRANSPORT_ERRORS as exc:
                if not isinstance(exc, RelaySourceError):
                    w._mark_unreachable(exc)
                # The row only shows a degraded worker. The next read must still report lost writes.
                w._keep_async_error(exc)
        if first_worker_err is not None:
            raise first_worker_err
        return self.map_workers(lambda _idx, w: w.probe_info(timeout=eff_timeout, force=force_probe))

    def synchronize(self) -> None:
        """Flush async queues and issue ``SYNC`` barriers on online workers.

        Raises:
            ConnectionError: If every configured worker is degraded/unreachable.
        """
        self.flush()
        online = self.online_worker_indices()
        if not online:
            raise ConnectionError("All densor workers are currently degraded/unreachable")
        if len(online) == len(self.workers):
            self.map_workers(lambda _idx, w: w.call({"cmd": RpcCommand.SYNC}))
            return
        self.map_subset([(idx, lambda w: w.call({"cmd": RpcCommand.SYNC})) for idx in online])

    def close(self) -> None:
        """Close all worker clients and shut down the cluster thread pool."""
        for w in self.workers:
            w.close()
        self._pool.shutdown(wait=False)
        self._control_pool.shutdown(wait=False)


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
