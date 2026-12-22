"""Cluster connection and ephemeral in-process worker management for densor.judge."""

from __future__ import annotations

import gc
import socket
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import torch

import densor
from densor.client import WorkerClient
from densor.enums import Backend
from densor.runtime import discover_endpoints
from densor.worker import DensorWorker, _select_device, _serve_client

_CONNECTION_JOIN_TIMEOUT_S = 2.0


def _pick_worker_devices(num_workers: int, requested: Backend | str) -> list[torch.device]:
    """Select PyTorch execution devices for ephemeral local judge workers.

    Args:
        num_workers: Number of local workers to provision.
        requested: Device selector string (``"auto"``, ``"cpu"``, ``"mps"``, ``"cuda"``).

    Returns:
        List of ``torch.device`` instances assigned to each worker.
    """
    if requested != Backend.AUTO:
        dev = _select_device(requested)
        return [dev for _ in range(num_workers)]

    # When launching 2+ local workers with device='auto', mix real GPU (CUDA/MPS)
    # and CPU so heterogeneous multi-worker sharding is exercised out of the box.
    if torch.cuda.is_available():
        gpu_dev = torch.device("cuda:0")
    elif torch.backends.mps.is_available():
        gpu_dev = torch.device(Backend.MPS)
    else:
        gpu_dev = torch.device(Backend.CPU)

    if num_workers == 1:
        return [gpu_dev]
    if gpu_dev.type == Backend.CPU:
        return [torch.device(Backend.CPU) for _ in range(num_workers)]
    devices = [gpu_dev]
    for _ in range(1, num_workers):
        devices.append(torch.device(Backend.CPU))
    return devices


class LocalCluster:
    """Context manager running ephemeral loopback DensorWorker instances."""

    def __init__(
        self,
        *,
        num_workers: int = 2,
        device: Backend | str = Backend.AUTO,
        vram_budget: int | None = None,
        ram_budget: int | None = None,
        nvme_cache_dir: str | None = None,
        nvme_budget: int | None = None,
        name_prefix: str = "judge",
        auth_token: str | None = None,
    ) -> None:
        """Configure an ephemeral loopback cluster context manager.

        Args:
            num_workers: Number of in-process worker servers to start.
            device: Target device selector string.
            vram_budget: Optional Tier-0 VRAM cap in bytes per worker.
            ram_budget: Optional Tier-1 RAM cap in bytes per worker.
            nvme_cache_dir: Optional Tier-2 NVMe cache directory (per-worker subdirs created).
            nvme_budget: Optional Tier-2 NVMe capacity cap in bytes per worker.
            name_prefix: Prefix used to construct worker display names.
            auth_token: Optional shared RPC auth token for workers and controller.

        Raises:
            ValueError: If ``num_workers < 1``.
        """
        if num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        self.num_workers: int = num_workers
        self.device: Backend | str = device
        self.vram_budget: int | None = vram_budget
        self.ram_budget: int | None = ram_budget
        self.nvme_cache_dir: str | None = nvme_cache_dir
        self.nvme_budget: int | None = nvme_budget
        self.name_prefix: str = name_prefix
        self.auth_token: str | None = auth_token
        self.workers: list[DensorWorker] = []
        self.endpoints: list[dict[str, Any]] = []
        self._servers: list[socket.socket] = []
        self._connections: list[tuple[socket.socket, threading.Thread]] = []
        self._prev_endpoints: list[dict[str, Any]] | None = None
        self._had_cluster: bool = False

    def __enter__(self) -> LocalCluster:
        """Start loopback worker servers and connect ``densor.RUNTIME``.

        Returns:
            Started :class:`LocalCluster` instance.
        """
        self._had_cluster = densor.RUNTIME._cluster is not None
        self._prev_endpoints = list(densor.RUNTIME._endpoints) if densor.RUNTIME._endpoints else None

        devices = _pick_worker_devices(self.num_workers, self.device)
        for idx, dev in enumerate(devices):
            w_name = f"{self.name_prefix}-{dev.type}-{idx}"
            nvme_dir = (
                f"{self.nvme_cache_dir}/worker-{idx}" if self.nvme_cache_dir is not None else None
            )
            worker = DensorWorker(
                name=w_name,
                device=dev,
                vram_budget=self.vram_budget,
                ram_budget=self.ram_budget,
                nvme_cache_dir=nvme_dir,
                nvme_budget=self.nvme_budget,
                auth_token=self.auth_token,
            )
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            port = srv.getsockname()[1]
            srv.listen(64)

            def _accept_loop(s: socket.socket = srv, w: DensorWorker = worker) -> None:
                """Accept incoming TCP client sockets for this local worker.

                Args:
                    s: Listening server socket.
                    w: Target worker instance handling client RPCs.
                """
                while True:
                    try:
                        conn, _ = s.accept()
                    except OSError:
                        break
                    thread = threading.Thread(target=_serve_client, args=(conn, w), daemon=True)
                    self._connections.append((conn, thread))
                    thread.start()

            threading.Thread(target=_accept_loop, name=f"densor-judge-srv-{idx}", daemon=True).start()
            self.workers.append(worker)
            self._servers.append(srv)
            self.endpoints.append({"name": w_name, "host": "127.0.0.1", "port": port})

        densor.connect(self.endpoints, auth_token=self.auth_token)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Tear down local worker servers and restore any prior runtime connection.

        Args:
            exc_type: Exception class if raised inside the ``with`` block.
            exc: Exception instance if raised.
            tb: Traceback object if raised.
        """
        try:
            gc.collect()
            densor.RUNTIME.sweep_freed()
            if densor.RUNTIME._cluster is not None:
                densor.RUNTIME._cluster.close()
                densor.RUNTIME._cluster = None
        except Exception:
            pass
        for srv in self._servers:
            try:
                srv.close()
            except OSError:
                pass
        for w in self.workers:
            try:
                w.close()
            except Exception:
                pass
        # A connection thread that still runs native socket code when Python exits aborts the process.
        for conn, _ in self._connections:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        deadline = time.monotonic() + _CONNECTION_JOIN_TIMEOUT_S
        for _, thread in self._connections:
            if thread.ident is not None:
                thread.join(timeout=max(0.0, deadline - time.monotonic()))
        self._connections.clear()
        self._servers.clear()
        self.workers.clear()

        if self._had_cluster and self._prev_endpoints:
            densor.connect(self._prev_endpoints)
        else:
            densor.RUNTIME._endpoints = None


def _probe_endpoints(endpoints: list[dict[str, Any]], timeout: float = 0.5) -> bool:
    """Return whether all endpoints respond to a TCP ``PING`` within ``timeout``.

    Args:
        endpoints: List of ``{"name", "host", "port"}`` worker dictionaries.
        timeout: Per-endpoint connection/ping timeout in seconds.

    Returns:
        ``True`` if every endpoint is reachable, otherwise ``False``.
    """
    if not endpoints:
        return False
    for ep in endpoints:
        client = WorkerClient(ep["host"], int(ep["port"]), name=ep.get("name"), timeout=timeout)
        try:
            client.ping()
        except Exception:
            return False
        finally:
            client.close()
    return True


@contextmanager
def resolve_cluster(
    *,
    endpoints: list[dict[str, Any]] | None = None,
    force_local: bool = False,
    num_workers: int = 2,
    device: Backend | str = Backend.AUTO,
) -> Generator[tuple[list[dict[str, Any]], str], None, None]:
    """Connect to an explicit/discovered cluster or spin up a :class:`LocalCluster` fallback.

    Args:
        endpoints: Optional explicit list of worker endpoint dictionaries.
        force_local: Always launch ephemeral local workers when ``True``.
        num_workers: Number of local workers to launch if running locally.
        device: Device selector string for local workers.

    Yields:
        Tuple of ``(resolved_endpoints, connection_mode)``.

    Raises:
        ConnectionError: If explicit ``endpoints`` are unreachable.
    """
    if endpoints is not None:
        if not _probe_endpoints(endpoints, timeout=2.0):
            raise ConnectionError(f"Unable to reach specified densor workers: {endpoints}")
        densor.connect(endpoints)
        yield endpoints, "explicit"
        return

    if not force_local:
        discovered = discover_endpoints()
        if _probe_endpoints(discovered, timeout=0.5):
            densor.connect(discovered)
            yield discovered, "discovered"
            return

    with LocalCluster(num_workers=num_workers, device=device) as local:
        yield local.endpoints, "local"
