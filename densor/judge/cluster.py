"""Cluster connection and ephemeral in-process worker management for densor.judge."""

from __future__ import annotations

from contextlib import contextmanager
import gc
import socket
import threading
from typing import Any, Iterator

import torch

import densor
from densor.client import WorkerClient
from densor.runtime import discover_endpoints
from densor.worker import DensorWorker, _select_device, _serve_client


def _pick_worker_devices(num_workers: int, requested: str) -> list[torch.device]:
    if requested != "auto":
        dev = _select_device(requested)
        return [dev for _ in range(num_workers)]

    # When launching 2+ local workers with device='auto', mix real GPU (CUDA/MPS)
    # and CPU so heterogeneous multi-worker sharding is exercised out of the box.
    if torch.cuda.is_available():
        gpu_dev = torch.device("cuda:0")
    elif torch.backends.mps.is_available():
        gpu_dev = torch.device("mps")
    else:
        gpu_dev = torch.device("cpu")

    if num_workers == 1:
        return [gpu_dev]
    if gpu_dev.type == "cpu":
        return [torch.device("cpu") for _ in range(num_workers)]
    devices = [gpu_dev]
    for _ in range(1, num_workers):
        devices.append(torch.device("cpu"))
    return devices


class LocalCluster:
    """Context manager running ephemeral loopback DensorWorker instances."""

    def __init__(
        self,
        *,
        num_workers: int = 2,
        device: str = "auto",
        vram_budget: int | None = None,
        ram_budget: int | None = None,
        name_prefix: str = "judge",
    ) -> None:
        if num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        self.num_workers = num_workers
        self.device = device
        self.vram_budget = vram_budget
        self.ram_budget = ram_budget
        self.name_prefix = name_prefix
        self.workers: list[DensorWorker] = []
        self.endpoints: list[dict[str, Any]] = []
        self._servers: list[socket.socket] = []
        self._prev_endpoints: list[dict[str, Any]] | None = None
        self._had_cluster = False

    def __enter__(self) -> LocalCluster:
        self._had_cluster = densor.RUNTIME._cluster is not None
        self._prev_endpoints = list(densor.RUNTIME._endpoints) if densor.RUNTIME._endpoints else None

        devices = _pick_worker_devices(self.num_workers, self.device)
        for idx, dev in enumerate(devices):
            w_name = f"{self.name_prefix}-{dev.type}-{idx}"
            worker = DensorWorker(
                name=w_name,
                device=dev,
                vram_budget=self.vram_budget,
                ram_budget=self.ram_budget,
            )
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            port = srv.getsockname()[1]
            srv.listen(64)

            def _accept_loop(s: socket.socket = srv, w: DensorWorker = worker) -> None:
                while True:
                    try:
                        conn, _ = s.accept()
                    except OSError:
                        break
                    threading.Thread(target=_serve_client, args=(conn, w), daemon=True).start()

            threading.Thread(target=_accept_loop, name=f"densor-judge-srv-{idx}", daemon=True).start()
            self.workers.append(worker)
            self._servers.append(srv)
            self.endpoints.append({"name": w_name, "host": "127.0.0.1", "port": port})

        densor.connect(self.endpoints)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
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
        self._servers.clear()
        self.workers.clear()

        if self._had_cluster and self._prev_endpoints:
            densor.connect(self._prev_endpoints)
        else:
            densor.RUNTIME._endpoints = None


def _probe_endpoints(endpoints: list[dict[str, Any]], timeout: float = 0.5) -> bool:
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
    device: str = "auto",
) -> Iterator[tuple[list[dict[str, Any]], str]]:
    """Connect to explicit/discovered cluster or spin up a LocalCluster fallback."""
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
