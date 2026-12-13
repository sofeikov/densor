"""TCP client, async command queue, call-site capture, and cluster fan-out."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import linecache
import os
import socket
import sys
import threading
import time
from typing import Any, Callable, TypeVar

import torch

from .protocol import recv_frame_counted, send_frame_counted

T = TypeVar("T")

_DENSOR_DIR = os.path.realpath(os.path.dirname(__file__))
_TORCH_DIR = os.path.realpath(os.path.dirname(torch.__file__))


def is_debug_enabled() -> bool:
    """Return True when DENSOR_DEBUG is enabled for call-site traceback capture."""
    val = os.environ.get("DENSOR_DEBUG", "").strip().lower()
    return val in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class CallSite:
    """Lightweight Python caller frame captured when dispatching an RPC."""

    filename: str
    lineno: int
    line: str
    func_name: str = ""

    def format_short(self) -> str:
        base = os.path.basename(self.filename) or self.filename
        if self.line:
            return f'{base}:{self.lineno} -> "{self.line}"'
        return f"{base}:{self.lineno}"


def _is_under_dir(path: str, directory: str) -> bool:
    return path == directory or path.startswith(directory + os.sep)


def capture_call_site() -> CallSite | None:
    """Capture the originating user Python frame when DENSOR_DEBUG=1."""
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
        self.worker_name = worker_name
        self.remote_error = remote_error
        self.remote_traceback = remote_traceback
        self.op_name = op_name
        self.call_site = call_site
        super().__init__(
            _format_worker_error(
                worker_name=worker_name,
                remote_error=remote_error,
                remote_traceback=remote_traceback,
                op_name=op_name,
                call_site=call_site,
            )
        )


RpcObserver = Callable[[str, str, int, int, dict[str, Any]], None]


class WorkerClient:
    """Thread-safe persistent TCP client with optional per-worker FIFO async queue."""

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
    ) -> None:
        self.host = host
        self.port = int(port)
        self.name = name or f"{host}:{port}"
        self.timeout = timeout
        self.rpc_observer = rpc_observer
        self.session_id = session_id
        self.lease_ttl_s = max(0.05, float(lease_ttl_s))
        self.ephemeral = bool(ephemeral)
        self.owner_pid = owner_pid
        self.hostname = hostname
        self._session_supported = True
        self._session_registered = False
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._pending_lock = threading.Lock()
        self._pending: list[Future[tuple[dict[str, Any], bytes]]] = []
        self._async_pool: ThreadPoolExecutor | None = None
        self.last_rtt_ms: float | None = None
        self.last_bandwidth_mb_s: float | None = None
        self.tx_bytes_total: int = 0
        self.rx_bytes_total: int = 0
        self.rpc_count: int = 0
        self.evictions_observed: int = 0

    def _connect(self) -> socket.socket:
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return sock

    def close(self) -> None:
        try:
            self.flush()
        except Exception:
            pass
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None
            self._session_registered = False
        with self._pending_lock:
            if self._async_pool is not None:
                self._async_pool.shutdown(wait=False)
                self._async_pool = None

    def _register_session_on_sock_locked(self) -> None:
        """Register the active controller session lease on a newly opened socket."""
        assert self._sock is not None
        if self.session_id is None or not self._session_supported:
            return
        reg_req: dict[str, Any] = {
            "cmd": "REGISTER_SESSION",
            "session_id": self.session_id,
            "lease_ttl_s": self.lease_ttl_s,
            "ephemeral": self.ephemeral,
        }
        if self.owner_pid is not None:
            reg_req["owner_pid"] = self.owner_pid
        if self.hostname is not None:
            reg_req["hostname"] = self.hostname
        tx_bytes = send_frame_counted(self._sock, reg_req, b"")
        resp, resp_payload, rx_bytes = recv_frame_counted(self._sock)
        self.tx_bytes_total += tx_bytes
        self.rx_bytes_total += rx_bytes
        self.rpc_count += 1
        if resp.get("ok", False):
            self._session_registered = True
            observer = self.rpc_observer
            if observer is not None:
                observer(self.name, "REGISTER_SESSION", 0, len(resp_payload), resp)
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

    def _send_and_recv(
        self,
        req: dict[str, Any],
        payload: bytes = b"",
        *,
        op_name: str | None = None,
        call_site: CallSite | None = None,
    ) -> tuple[dict[str, Any], bytes]:
        with self._lock:
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    if self._sock is None:
                        self._sock = self._connect()
                        self._session_registered = False
                        if (
                            self.session_id is not None
                            and self._session_supported
                            and req.get("cmd") not in ("REGISTER_SESSION", "UNREGISTER_SESSION")
                        ):
                            self._register_session_on_sock_locked()
                    t0 = time.perf_counter()
                    tx_bytes = send_frame_counted(self._sock, req, payload)
                    resp, resp_payload, rx_bytes = recv_frame_counted(self._sock)
                    elapsed_s = max(time.perf_counter() - t0, 1e-9)
                    self.last_rtt_ms = round(elapsed_s * 1000.0, 3)
                    self.tx_bytes_total += tx_bytes
                    self.rx_bytes_total += rx_bytes
                    self.rpc_count += 1
                    payload_total = len(payload) + len(resp_payload)
                    if payload_total >= 4096 and elapsed_s > 0.0:
                        self.last_bandwidth_mb_s = round((tx_bytes + rx_bytes) / (1024.0 * 1024.0) / elapsed_s, 2)
                    ev = resp.get("evicted", resp.get("evictions", 0))
                    if isinstance(ev, int) and not isinstance(ev, bool) and ev > 0 and req.get("cmd") != "INFO":
                        self.evictions_observed += ev
                    if not resp.get("ok", False):
                        raise WorkerError(
                            self.name,
                            str(resp.get("error", "unknown error")),
                            str(resp.get("traceback", "")),
                            op_name=op_name,
                            call_site=call_site,
                        )
                    if req.get("cmd") == "REGISTER_SESSION":
                        self._session_registered = True
                    observer = self.rpc_observer
                    if observer is not None:
                        observer(
                            self.name,
                            str(req.get("cmd", "")),
                            len(payload),
                            len(resp_payload),
                            resp,
                        )
                    return resp, resp_payload
                except (EOFError, OSError, BrokenPipeError, ConnectionResetError) as exc:
                    last_exc = exc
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

    def register_session(
        self,
        session_id: str | None = None,
        lease_ttl_s: float | None = None,
        ephemeral: bool | None = None,
    ) -> dict[str, Any] | None:
        if session_id is not None:
            self.session_id = session_id
        if lease_ttl_s is not None:
            self.lease_ttl_s = max(0.05, float(lease_ttl_s))
        if ephemeral is not None:
            self.ephemeral = bool(ephemeral)
        if self.session_id is None or not self._session_supported:
            return None
        req: dict[str, Any] = {
            "cmd": "REGISTER_SESSION",
            "session_id": self.session_id,
            "lease_ttl_s": self.lease_ttl_s,
            "ephemeral": self.ephemeral,
        }
        if self.owner_pid is not None:
            req["owner_pid"] = self.owner_pid
        if self.hostname is not None:
            req["hostname"] = self.hostname
        try:
            resp, _ = self._send_and_recv(req, op_name="densor::register_session")
            self._session_registered = True
            return resp
        except WorkerError as exc:
            if "Unknown RPC command" in exc.remote_error:
                self._session_supported = False
                return None
            raise

    def heartbeat(self) -> dict[str, Any] | None:
        """Send a lightweight lease heartbeat without draining pending async RPCs."""
        if self.session_id is None or not self._session_supported:
            return None
        req: dict[str, Any] = {
            "cmd": "HEARTBEAT",
            "session_id": self.session_id,
            "lease_ttl_s": self.lease_ttl_s,
            "ephemeral": self.ephemeral,
        }
        if self.owner_pid is not None:
            req["owner_pid"] = self.owner_pid
        if self.hostname is not None:
            req["hostname"] = self.hostname
        try:
            resp, _ = self._send_and_recv(req, op_name="densor::heartbeat")
            return resp
        except WorkerError as exc:
            if "Unknown RPC command" in exc.remote_error:
                self._session_supported = False
                return None
            raise

    def unregister_session(self) -> dict[str, Any] | None:
        """Best-effort unregister the current session lease on graceful shutdown."""
        if self.session_id is None or not self._session_supported:
            return None
        with self._lock:
            has_conn = self._sock is not None or self._session_registered
        if not has_conn:
            return None
        try:
            resp, _ = self._send_and_recv(
                {"cmd": "UNREGISTER_SESSION", "session_id": self.session_id},
                op_name="densor::unregister_session",
            )
            self._session_registered = False
            return resp
        except (ConnectionError, OSError, WorkerError):
            return None

    def ping(self) -> float:
        t0 = time.perf_counter()
        self.call({"cmd": "PING"})
        return round((time.perf_counter() - t0) * 1000.0, 2)

    def wire_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "name": self.name,
                "endpoint": f"{self.host}:{self.port}",
                "rtt_ms": self.last_rtt_ms,
                "bandwidth_mb_s": self.last_bandwidth_mb_s,
                "tx_bytes_total": self.tx_bytes_total,
                "rx_bytes_total": self.rx_bytes_total,
                "rpc_count": self.rpc_count,
                "evictions_observed": self.evictions_observed,
            }

    def enqueue(
        self,
        req: dict[str, Any],
        payload: bytes = b"",
        *,
        op_name: str | None = None,
        call_site: CallSite | None = None,
    ) -> Future[tuple[dict[str, Any], bytes]]:
        """Enqueue an RPC onto this worker's FIFO background executor."""
        resolved_site = call_site if call_site is not None else capture_call_site()
        with self._pending_lock:
            if self._async_pool is None:
                self._async_pool = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix=f"densor-async-{self.name}",
                )
            fut = self._async_pool.submit(
                self._send_and_recv,
                req,
                payload,
                op_name=op_name,
                call_site=resolved_site,
            )
            self._pending.append(fut)
            return fut

    def flush(self) -> None:
        """Drain all queued async RPCs for this worker and surface any error."""
        first_exc: Exception | None = None
        while True:
            with self._pending_lock:
                if not self._pending:
                    break
                batch = self._pending
                self._pending = []
            for fut in batch:
                try:
                    fut.result()
                except Exception as exc:
                    if first_exc is None:
                        first_exc = exc
        if first_exc is not None:
            raise first_exc

    def call(
        self,
        req: dict[str, Any],
        payload: bytes = b"",
        *,
        op_name: str | None = None,
        call_site: CallSite | None = None,
    ) -> tuple[dict[str, Any], bytes]:
        resolved_site = call_site if call_site is not None else capture_call_site()
        self.flush()
        return self._send_and_recv(req, payload, op_name=op_name, call_site=resolved_site)

    def info(self) -> dict[str, Any]:
        resp, _ = self.call({"cmd": "INFO"})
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
    ) -> None:
        if not endpoints:
            raise ValueError("ClusterClient requires at least one worker endpoint")
        self._rpc_observer = rpc_observer
        self.session_id = session_id
        self.lease_ttl_s = max(0.05, float(lease_ttl_s))
        self.ephemeral = bool(ephemeral)
        self.owner_pid = owner_pid
        self.hostname = hostname
        self.workers = [
            WorkerClient(
                ep["host"],
                ep["port"],
                name=ep.get("name"),
                rpc_observer=rpc_observer,
                session_id=session_id,
                lease_ttl_s=self.lease_ttl_s,
                ephemeral=self.ephemeral,
                owner_pid=owner_pid,
                hostname=hostname,
            )
            for ep in endpoints
        ]
        self._pool = ThreadPoolExecutor(
            max_workers=max(2, len(self.workers) * 2),
            thread_name_prefix="densor-rpc",
        )
        if self.session_id is not None and auto_register:
            self.register_session(best_effort=True)

    def register_session(self, *, best_effort: bool = False) -> list[dict[str, Any] | None]:
        def _reg(_idx: int, w: WorkerClient) -> dict[str, Any] | None:
            try:
                return w.register_session()
            except (ConnectionError, OSError):
                if best_effort:
                    return None
                raise

        return self.map_workers(_reg)

    def heartbeat(self) -> int:
        def _hb(_idx: int, w: WorkerClient) -> int:
            try:
                resp = w.heartbeat()
                return 1 if resp is not None else 0
            except (ConnectionError, OSError, WorkerError):
                return 0

        return sum(self.map_workers(_hb))

    def unregister_session(self) -> None:
        def _unreg(_idx: int, w: WorkerClient) -> None:
            w.unregister_session()

        try:
            self.map_workers(_unreg)
        except Exception:
            pass

    def set_rpc_observer(self, observer: RpcObserver | None) -> None:
        self._rpc_observer = observer
        for w in self.workers:
            w.rpc_observer = observer

    def wire_bytes_total(self) -> tuple[int, int]:
        tx = sum(w.tx_bytes_total for w in self.workers)
        rx = sum(w.rx_bytes_total for w in self.workers)
        return tx, rx

    def worker_stats_by_endpoint(self) -> dict[str, dict[str, Any]]:
        return {f"{w.host}:{w.port}": w.wire_stats() for w in self.workers}

    def map_workers(self, fn: Callable[[int, WorkerClient], T]) -> list[T]:
        if len(self.workers) == 1:
            return [fn(0, self.workers[0])]
        futures = [self._pool.submit(fn, idx, w) for idx, w in enumerate(self.workers)]
        return _await_all_futures(futures)

    def map_subset(self, tasks: list[tuple[int, Callable[[WorkerClient], T]]]) -> list[T]:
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
        return self.map_workers(lambda _idx, w: w.info())

    def synchronize(self) -> None:
        self.flush()
        self.map_workers(lambda _idx, w: w.call({"cmd": "SYNC"}))

    def close(self) -> None:
        for w in self.workers:
            w.close()
        self._pool.shutdown(wait=False)


def _await_all_futures(futures: list[Future[T]]) -> list[T]:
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
