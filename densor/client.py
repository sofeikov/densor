"""TCP client and parallel cluster fan-out for densor workers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import socket
import threading
from typing import Any, Callable, TypeVar

from .protocol import recv_frame, send_frame

T = TypeVar("T")


class WorkerError(RuntimeError):
    """Raised when a remote worker returns an error response."""


class WorkerClient:
    """Thread-safe persistent TCP client to one densor worker."""

    def __init__(self, host: str, port: int, name: str | None = None, timeout: float = 60.0) -> None:
        self.host = host
        self.port = int(port)
        self.name = name or f"{host}:{port}"
        self.timeout = timeout
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None

    def _connect(self) -> socket.socket:
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return sock

    def close(self) -> None:
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None

    def call(self, req: dict[str, Any], payload: bytes = b"") -> tuple[dict[str, Any], bytes]:
        with self._lock:
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    if self._sock is None:
                        self._sock = self._connect()
                    send_frame(self._sock, req, payload)
                    resp, resp_payload = recv_frame(self._sock)
                    if not resp.get("ok", False):
                        raise WorkerError(f"[{self.name}] {resp.get('error', 'unknown error')}\n{resp.get('traceback', '')}")
                    return resp, resp_payload
                except (EOFError, OSError, BrokenPipeError, ConnectionResetError) as exc:
                    last_exc = exc
                    if self._sock is not None:
                        try:
                            self._sock.close()
                        except OSError:
                            pass
                        self._sock = None
                    if attempt == 1:
                        raise ConnectionError(f"Failed to reach densor worker {self.name} ({self.host}:{self.port}): {last_exc}") from exc
            raise ConnectionError(f"Failed to reach densor worker {self.name}")

    def info(self) -> dict[str, Any]:
        resp, _ = self.call({"cmd": "INFO"})
        resp["endpoint"] = f"{self.host}:{self.port}"
        return resp


class ClusterClient:
    """Manages connections to all heterogeneous densor workers."""

    def __init__(self, endpoints: list[dict[str, Any]]) -> None:
        if not endpoints:
            raise ValueError("ClusterClient requires at least one worker endpoint")
        self.workers = [
            WorkerClient(ep["host"], ep["port"], name=ep.get("name"))
            for ep in endpoints
        ]
        self._pool = ThreadPoolExecutor(max_workers=max(2, len(self.workers) * 2), thread_name_prefix="densor-rpc")

    def map_workers(self, fn: Callable[[int, WorkerClient], T]) -> list[T]:
        if len(self.workers) == 1:
            return [fn(0, self.workers[0])]
        futures = [self._pool.submit(fn, idx, w) for idx, w in enumerate(self.workers)]
        return [f.result() for f in futures]

    def map_subset(self, tasks: list[tuple[int, Callable[[WorkerClient], T]]]) -> list[T]:
        if len(tasks) == 1:
            idx, fn = tasks[0]
            return [fn(self.workers[idx])]
        futures = [self._pool.submit(fn, self.workers[idx]) for idx, fn in tasks]
        return [f.result() for f in futures]

    def info(self) -> list[dict[str, Any]]:
        return self.map_workers(lambda _idx, w: w.info())

    def synchronize(self) -> None:
        self.map_workers(lambda _idx, w: w.call({"cmd": "SYNC"}))

    def close(self) -> None:
        for w in self.workers:
            w.close()
        self._pool.shutdown(wait=False)
