"""Cross-platform densor-smi CLI (macOS MPS + Linux nvidia-smi parity)."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import typer

from .cli_utils import run_typer_cli
from .client import WorkerClient
from .enums import Backend, ClusterHealth, ClusterMode, WorkerStatus
from .logging_utils import configure_logging, get_logger
from .runtime import discover_endpoints

logger = get_logger(__name__)

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024
_TIB = 1024 * 1024 * 1024 * 1024

_NON_DELEGATING_FLAGS = frozenset(
    {
        "--json",
        "--table",
        "--no-nvml",
        "--workers",
        "--state-file",
        "--timeout",
        "--count",
        "-c",
        "--no-clear",
        "--log-level",
        "-h",
        "--help",
    }
)

_NON_DELEGATING_PREFIXES = (
    "--workers=",
    "--state-file=",
    "--timeout=",
    "--count=",
    "--log-level=",
)


def find_nvml_shim_dir() -> Path | None:
    """Locate a built ``nvml_shim`` directory containing ``densor-smi`` and ``libnvidia-ml.so.1``.

    Returns:
        Path to the shim directory if found, otherwise ``None``.
    """
    candidates: list[Path] = []
    env_dir = os.environ.get("DENSOR_NVML_SHIM_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(Path(__file__).resolve().parent.parent / "nvml_shim")
    candidates.append(Path.home() / "densor" / "nvml_shim")

    for cand in candidates:
        if (cand / "densor-smi").is_file() and (cand / "libnvidia-ml.so.1").is_file():
            return cand
    return None


def can_use_nvml_shim(platform_name: str | None = None) -> Path | None:
    """Return ``nvml_shim/densor-smi`` path when running on Linux with NVIDIA + built shim.

    Args:
        platform_name: Optional platform string override (defaults to ``sys.platform``).

    Returns:
        Path to the NVML shim launcher binary, or ``None`` if unavailable.
    """
    plat = platform_name if platform_name is not None else sys.platform
    if not plat.startswith("linux"):
        return None
    if os.environ.get("DENSOR_SMI_NO_NVML", "").strip():
        return None
    if not os.access("/usr/bin/nvidia-smi", os.X_OK):
        return None
    shim_dir = find_nvml_shim_dir()
    if shim_dir is None:
        return None
    return shim_dir / "densor-smi"


def parse_workers_spec(spec: str) -> list[dict[str, Any]]:
    """Parse a ``DENSOR_WORKERS`` JSON array or comma-separated ``[name=]host:port`` string.

    Args:
        spec: Worker specification string.

    Returns:
        List of normalized ``{"name", "host", "port"}`` endpoint dictionaries.
    """
    raw = spec.strip()
    if not raw:
        return []
    if raw.startswith("["):
        data = json.loads(raw)
        out: list[dict[str, Any]] = []
        for e in data:
            ep: dict[str, Any] = {
                "name": e.get("name", f"{e['host']}:{e['port']}"),
                "host": e["host"],
                "port": int(e["port"]),
            }
            if e.get("auth_token") is not None:
                ep["auth_token"] = str(e["auth_token"])
            out.append(ep)
        return out
    endpoints: list[dict[str, Any]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            name, hostport = item.split("=", 1)
        else:
            name, hostport = item, item
        host, port_str = hostport.rsplit(":", 1)
        endpoints.append({"name": name.strip(), "host": host.strip(), "port": int(port_str)})
    return endpoints


def _as_int(val: Any, default: int = 0) -> int:
    """Safely coerce an arbitrary value to ``int`` with a fallback default.

    Args:
        val: Input value to convert.
        default: Fallback integer returned when ``val`` is ``None`` or invalid.

    Returns:
        Converted integer value.
    """
    if val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _normalize_worker_info(ep: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a worker ``INFO`` response into the unified ``densor-smi`` schema.

    Args:
        ep: Configured endpoint dictionary (``name``, ``host``, ``port``).
        raw: Raw telemetry response dictionary from ``WorkerClient.info()``.

    Returns:
        Normalized online worker telemetry row dictionary.
    """
    total_vram = _as_int(raw.get("total_vram"))
    used_vram = _as_int(raw.get("used_vram"))
    tier0_total = _as_int(raw.get("tier0_total"), total_vram)
    tier0_used = _as_int(raw.get("tier0_used"), used_vram)
    tier1_total = _as_int(raw.get("tier1_total"))
    tier1_used = _as_int(raw.get("tier1_used"))
    tier2_total = _as_int(raw.get("tier2_total"))
    tier2_used = _as_int(raw.get("tier2_used"))
    host = ep["host"]
    port = int(ep["port"])
    endpoint = raw.get("endpoint") or f"{host}:{port}"
    try:
        backend = Backend(str(raw.get("backend") or Backend.UNKNOWN).lower())
    except ValueError:
        backend = Backend.UNKNOWN
    return {
        "name": raw.get("name") or ep.get("name") or endpoint,
        "endpoint": endpoint,
        "host": host,
        "port": port,
        "status": WorkerStatus.ONLINE,
        "backend": backend,
        "device_name": str(raw.get("device_name") or raw.get("backend") or "Unknown"),
        "auth_enabled": bool(raw.get("auth_enabled", False)),
        "pid": raw.get("pid"),
        "total_vram_bytes": total_vram,
        "used_vram_bytes": used_vram,
        "tier0_total_bytes": tier0_total,
        "tier0_used_bytes": tier0_used,
        "tier1_total_bytes": tier1_total,
        "tier1_used_bytes": tier1_used,
        "tier0_shards": _as_int(raw.get("tier0_shards")),
        "tier1_shards": _as_int(raw.get("tier1_shards")),
        "tier1_pinned_bytes": _as_int(raw.get("tier1_pinned_bytes")),
        "tier1_enabled": bool(raw.get("tier1_enabled", tier1_total > 0 or tier1_used > 0)),
        "tier2_total_bytes": tier2_total,
        "tier2_used_bytes": tier2_used,
        "tier2_shards": _as_int(raw.get("tier2_shards")),
        "tier2_enabled": bool(raw.get("tier2_enabled", tier2_total > 0 or tier2_used > 0)),
        "tier2_arenas": _as_int(raw.get("tier2_arenas")),
        "tier2_arena_bytes": _as_int(raw.get("tier2_arena_bytes")),
        "tier2_spills": _as_int(raw.get("tier2_spills")),
        "tier2_promotions": _as_int(raw.get("tier2_promotions")),
        "tier2_prefetches": _as_int(raw.get("tier2_prefetches")),
        "nvme_cache_dir": raw.get("nvme_cache_dir"),
        "nvme_budget_bytes": raw.get("nvme_budget"),
        "vram_budget_bytes": raw.get("vram_budget"),
        "ram_budget_bytes": raw.get("ram_budget"),
        "evictions": _as_int(raw.get("evictions")),
        "promotions": _as_int(raw.get("promotions")),
        "tier0_to_tier1_bytes": _as_int(raw.get("tier0_to_tier1_bytes")),
        "tier1_to_tier0_bytes": _as_int(raw.get("tier1_to_tier0_bytes")),
        "host_ram_total_bytes": _as_int(raw.get("host_ram_total")),
        "host_ram_used_bytes": _as_int(raw.get("host_ram_used")),
        "torch_allocated_bytes": _as_int(raw.get("torch_allocated")),
        "torch_reserved_bytes": _as_int(raw.get("torch_reserved")),
        "driver_vram_bytes": _as_int(raw.get("driver_vram")),
        "shard_bytes": _as_int(raw.get("shard_bytes")),
        "num_shards": _as_int(raw.get("num_shards")),
        "session_count": _as_int(raw.get("session_count")),
        "sessions": list(raw.get("sessions") or []),
        "util_gpu": min(max(_as_int(raw.get("util_gpu")), 0), 100),
        "ioreg_in_use_bytes": _as_int(raw.get("ioreg_in_use")),
        "ioreg_alloc_bytes": _as_int(raw.get("ioreg_alloc")),
        "p2p": raw.get("p2p"),
        "p2p_endpoint": raw.get("p2p_endpoint"),
        "last_seen_at": raw.get("last_seen_at"),
        "degraded_since": None,
        "reconnect_attempts": 0,
        "reconnect_count": _as_int(raw.get("reconnect_count")),
        "next_retry_in_s": None,
        "wake_count": _as_int(raw.get("wake_count")),
        "error": None,
    }


def _degraded_worker_info(
    ep: dict[str, Any],
    error: str,
    *,
    raw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a degraded worker telemetry row when polling fails or times out.

    Args:
        ep: Configured endpoint dictionary (``name``, ``host``, ``port``).
        error: Exception or error message captured during polling.
        raw: Optional partial metadata dictionary returned by ``WorkerClient.probe_info``.

    Returns:
        Normalized degraded worker telemetry row dictionary.
    """
    row = _offline_worker_info(ep, error)
    row["status"] = WorkerStatus.DEGRADED
    src = raw or {}
    raw_backend = src.get("backend")
    if raw_backend is not None:
        try:
            row["backend"] = Backend(str(raw_backend).lower())
        except ValueError:
            row["backend"] = Backend.OFFLINE
    if src.get("device_name"):
        row["device_name"] = str(src["device_name"])
    else:
        row["device_name"] = "Worker Degraded"
    row["last_seen_at"] = src.get("last_seen_at")
    row["degraded_since"] = src.get("degraded_since")
    row["reconnect_attempts"] = _as_int(src.get("reconnect_attempts"))
    row["reconnect_count"] = _as_int(src.get("reconnect_count"))
    row["next_retry_in_s"] = src.get("next_retry_in_s")
    row["wake_count"] = _as_int(src.get("wake_count"))
    return row


def _offline_worker_info(ep: dict[str, Any], error: str) -> dict[str, Any]:
    """Construct an offline worker telemetry row when polling fails.

    Args:
        ep: Configured endpoint dictionary (``name``, ``host``, ``port``).
        error: Exception or error message captured during polling.

    Returns:
        Normalized offline worker telemetry row dictionary.
    """
    host = ep["host"]
    port = int(ep["port"])
    endpoint = f"{host}:{port}"
    concise_err = error.strip().splitlines()[0] if error.strip() else "unreachable"
    if len(concise_err) > 80:
        concise_err = concise_err[:77] + "..."
    return {
        "name": ep.get("name") or endpoint,
        "endpoint": endpoint,
        "host": host,
        "port": port,
        "status": WorkerStatus.OFFLINE,
        "backend": Backend.OFFLINE,
        "device_name": "Worker Offline",
        "auth_enabled": False,
        "pid": None,
        "total_vram_bytes": 0,
        "used_vram_bytes": 0,
        "tier0_total_bytes": 0,
        "tier0_used_bytes": 0,
        "tier1_total_bytes": 0,
        "tier1_used_bytes": 0,
        "tier0_shards": 0,
        "tier1_shards": 0,
        "tier1_pinned_bytes": 0,
        "tier1_enabled": False,
        "tier2_total_bytes": 0,
        "tier2_used_bytes": 0,
        "tier2_shards": 0,
        "tier2_enabled": False,
        "tier2_arenas": 0,
        "tier2_arena_bytes": 0,
        "tier2_spills": 0,
        "tier2_promotions": 0,
        "tier2_prefetches": 0,
        "nvme_cache_dir": None,
        "nvme_budget_bytes": None,
        "vram_budget_bytes": None,
        "ram_budget_bytes": None,
        "evictions": 0,
        "promotions": 0,
        "tier0_to_tier1_bytes": 0,
        "tier1_to_tier0_bytes": 0,
        "host_ram_total_bytes": 0,
        "host_ram_used_bytes": 0,
        "torch_allocated_bytes": 0,
        "torch_reserved_bytes": 0,
        "driver_vram_bytes": 0,
        "shard_bytes": 0,
        "num_shards": 0,
        "session_count": 0,
        "sessions": [],
        "util_gpu": 0,
        "ioreg_in_use_bytes": 0,
        "ioreg_alloc_bytes": 0,
        "error": concise_err,
    }


class ClusterPoller:
    """Maintains persistent TCP connections and polls all densor workers concurrently."""

    def __init__(self, endpoints: list[dict[str, Any]], timeout: float = 2.0) -> None:
        """Initialize persistent worker clients and a polling thread pool.

        Args:
            endpoints: List of ``{"name", "host", "port"}`` endpoint dictionaries.
            timeout: Per-worker TCP RPC timeout in seconds.
        """
        self.endpoints: list[dict[str, Any]] = [
            {
                "name": str(ep.get("name", f"{ep['host']}:{ep['port']}")),
                "host": str(ep["host"]),
                "port": int(ep["port"]),
            }
            for ep in endpoints
        ]
        self.timeout: float = float(timeout)
        self.clients: list[WorkerClient] = [
            WorkerClient(
                str(ep["host"]),
                int(ep["port"]),
                name=str(ep["name"]) if ep.get("name") is not None else None,
                timeout=self.timeout,
                connect_timeout=self.timeout,
                probe_timeout=self.timeout,
                auth_token=str(ep["auth_token"]) if ep.get("auth_token") is not None else None,
            )
            for ep in endpoints
        ]
        self._pool: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=max(1, len(self.clients)),
            thread_name_prefix="densor-smi",
        )

    def _poll_one(self, idx: int) -> dict[str, Any]:
        """Poll a single worker by index and return a normalized status row.

        Args:
            idx: Index into ``self.endpoints`` and ``self.clients``.

        Returns:
            Normalized online or degraded worker telemetry dictionary.
        """
        ep = self.endpoints[idx]
        client = self.clients[idx]
        t0 = time.perf_counter()
        try:
            raw = client.probe_info(timeout=self.timeout, force=True)
            rtt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if raw.get("status") == WorkerStatus.DEGRADED:
                row = _degraded_worker_info(ep, str(raw.get("error") or "unreachable"), raw=raw)
                row["rtt_ms"] = None
                return row
            row = _normalize_worker_info(ep, raw)
            row["rtt_ms"] = rtt_ms
            return row
        except Exception as exc:
            row = _degraded_worker_info(ep, str(exc), raw=client.degraded_info(str(exc)))
            row["rtt_ms"] = None
            return row

    def poll(self) -> list[dict[str, Any]]:
        """Poll all configured workers concurrently and return their telemetry rows.

        Returns:
            List of normalized worker telemetry dictionaries.
        """
        if not self.clients:
            return []
        if len(self.clients) == 1:
            return [self._poll_one(0)]
        futures = [self._pool.submit(self._poll_one, idx) for idx in range(len(self.clients))]
        return [f.result() for f in futures]

    def close(self) -> None:
        """Close all worker sockets and shut down the polling thread pool."""
        for client in self.clients:
            client.close()
        self._pool.shutdown(wait=False)

    def __enter__(self) -> ClusterPoller:
        """Enter the context manager and return ``self``.

        Returns:
            Active :class:`ClusterPoller` instance.
        """
        return self

    def __exit__(self, *_exc: object) -> None:
        """Exit the context manager and release worker connections.

        Args:
            *_exc: Exception tuple ignored during cleanup.
        """
        self.close()


def probe_host_ram(platform_name: str | None = None) -> tuple[int, int]:
    """Return ``(used_bytes, total_bytes)`` of host RAM using OS probes.

    Args:
        platform_name: Optional platform string override (defaults to ``sys.platform``).

    Returns:
        Tuple of ``(used_bytes, total_bytes)``, or ``(0, 0)`` if probing fails.
    """
    plat = platform_name if platform_name is not None else sys.platform
    try:
        if plat == "darwin":
            total_b = int(
                subprocess.check_output(
                    ["sysctl", "-n", "hw.memsize"],
                    text=True,
                    timeout=1.0,
                ).strip()
            )
            page_size = int(
                subprocess.check_output(
                    ["sysctl", "-n", "hw.pagesize"],
                    text=True,
                    timeout=1.0,
                ).strip()
            )
            vm_out = subprocess.check_output(["vm_stat"], text=True, timeout=1.0)
            pages: dict[str, int] = {}
            for line in vm_out.splitlines():
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                m = re.search(r"(\d+)", v)
                if m:
                    pages[k.strip()] = int(m.group(1))
            used_pages = (
                pages.get("Pages active", 0)
                + pages.get("Pages wired down", 0)
                + pages.get("Pages occupied by compressor", 0)
            )
            used_b = min(max(used_pages * page_size, 0), total_b)
            return used_b, total_b

        if plat.startswith("linux"):
            meminfo: dict[str, int] = {}
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if ":" not in line:
                        continue
                    k, v = line.split(":", 1)
                    m = re.search(r"(\d+)", v)
                    if m:
                        meminfo[k.strip()] = int(m.group(1)) * 1024
            total_b = meminfo.get("MemTotal", 0)
            if total_b <= 0:
                return 0, 0
            avail_b = meminfo.get("MemAvailable")
            if avail_b is None:
                avail_b = (
                    meminfo.get("MemFree", 0)
                    + meminfo.get("Buffers", 0)
                    + meminfo.get("Cached", 0)
                )
            used_b = min(max(total_b - avail_b, 0), total_b)
            return used_b, total_b
    except Exception as exc:
        logger.debug("Skipping NVML state refresh: %s", exc)
    return 0, 0


def probe_local_macos_gpu() -> dict[str, Any] | None:
    """Query local Apple Silicon ``IOAccelerator``, ``torch.mps``, and host RAM telemetry.

    Returns:
        Dictionary of macOS GPU and host memory telemetry, or ``None`` on non-macOS hosts.
    """
    if sys.platform != "darwin":
        return None

    device_name = "Apple Silicon GPU"
    gpu_core_count = 0
    ioreg_in_use = 0
    ioreg_alloc = 0
    util_gpu = 0

    try:
        out = subprocess.check_output(
            ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
            text=True,
            timeout=2.0,
        )
        m_model = re.search(r'"model"\s*=\s*"([^"]+)"', out)
        m_cores = re.search(r'"gpu-core-count"\s*=\s*(\d+)', out)
        m_in_use = re.search(r'"In use system memory"=(\d+)', out)
        m_alloc = re.search(r'"Alloc system memory"=(\d+)', out)
        m_util = re.search(r'"Device Utilization %"=(\d+)', out)
        if m_model:
            device_name = m_model.group(1)
        if m_cores:
            gpu_core_count = int(m_cores.group(1))
        if m_in_use:
            ioreg_in_use = int(m_in_use.group(1))
        if m_alloc:
            ioreg_alloc = int(m_alloc.group(1))
        if m_util:
            util_gpu = min(max(int(m_util.group(1)), 0), 100)
    except Exception as exc:
        logger.debug("Skipping NVML state refresh: %s", exc)

    if device_name == "Apple Silicon GPU":
        try:
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                timeout=1.0,
            ).strip()
            if brand:
                device_name = brand
        except Exception:
            pass

    mps_available = False
    mps_rec_max = 0
    try:
        import torch

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            mps_available = True
            mps_rec_max = int(torch.mps.recommended_max_memory())
    except Exception as exc:
        logger.debug("Skipping NVML state refresh: %s", exc)

    host_ram_used, host_ram_total = probe_host_ram("darwin")
    return {
        "platform": "darwin",
        "hostname": socket.gethostname(),
        "device_name": device_name,
        "gpu_core_count": gpu_core_count,
        "mps_available": mps_available,
        "mps_recommended_max_bytes": mps_rec_max,
        "ioreg_in_use_bytes": ioreg_in_use,
        "ioreg_alloc_bytes": ioreg_alloc,
        "util_gpu": util_gpu,
        "host_ram_used_bytes": host_ram_used,
        "host_ram_total_bytes": host_ram_total,
    }


def _compute_unified_totals(rows: list[dict[str, Any]], active_statuses: tuple[WorkerStatus, ...]) -> dict[str, Any]:
    """Aggregate unified ``densor:0`` totals across worker rows matching ``active_statuses``.

    Args:
        rows: List of worker telemetry row dictionaries.
        active_statuses: Worker ``status`` values included in totals.

    Returns:
        Aggregated unified device summary dictionary.
    """
    active = [r for r in rows if r.get("status") in active_statuses]
    configured_nodes = sum(1 for r in rows if r.get("status") != WorkerStatus.LOCAL)
    degraded_nodes = sum(
        1 for r in rows if r.get("status") in (WorkerStatus.DEGRADED, WorkerStatus.OFFLINE)
    )
    if WorkerStatus.LOCAL in active_statuses and len(active) > 0 and configured_nodes == 0:
        cluster_health = ClusterHealth.LOCAL
    elif configured_nodes == 0 or (len(active) == 0 and degraded_nodes > 0):
        cluster_health = ClusterHealth.OFFLINE
    elif degraded_nodes > 0:
        cluster_health = ClusterHealth.DEGRADED
    else:
        cluster_health = ClusterHealth.HEALTHY
    tier0_total = sum(_as_int(r.get("tier0_total_bytes")) for r in active)
    tier0_used = sum(_as_int(r.get("tier0_used_bytes")) for r in active)
    tier1_total = sum(_as_int(r.get("tier1_total_bytes")) for r in active)
    tier1_used = sum(_as_int(r.get("tier1_used_bytes")) for r in active)
    tier2_total = sum(_as_int(r.get("tier2_total_bytes")) for r in active)
    tier2_used = sum(_as_int(r.get("tier2_used_bytes")) for r in active)
    return {
        "device": "densor:0",
        "name": "Densor Unified (CUDA+MPS)",
        "tier0_total_bytes": tier0_total,
        "tier0_used_bytes": tier0_used,
        "tier1_total_bytes": tier1_total,
        "tier1_used_bytes": tier1_used,
        "tier2_total_bytes": tier2_total,
        "tier2_used_bytes": tier2_used,
        "pool_total_bytes": tier0_total + tier1_total + tier2_total,
        "pool_used_bytes": tier0_used + tier1_used + tier2_used,
        "util_gpu": max((_as_int(r.get("util_gpu")) for r in active), default=0),
        "evictions": sum(_as_int(r.get("evictions")) for r in active),
        "promotions": sum(_as_int(r.get("promotions")) for r in active),
        "tier0_shards": sum(_as_int(r.get("tier0_shards")) for r in active),
        "tier1_shards": sum(_as_int(r.get("tier1_shards")) for r in active),
        "tier2_shards": sum(_as_int(r.get("tier2_shards")) for r in active),
        "num_shards": sum(_as_int(r.get("num_shards")) for r in active),
        "torch_allocated_bytes": sum(_as_int(r.get("torch_allocated_bytes")) for r in active),
        "shard_bytes": sum(_as_int(r.get("shard_bytes")) for r in active),
        "active_nodes": len(active),
        "configured_nodes": configured_nodes,
        "degraded_nodes": degraded_nodes,
        "cluster_health": cluster_health,
    }


def load_snapshot_from_state_file(state_path: str | Path) -> dict[str, Any]:
    """Load an ``nvml_shim`` cluster state JSON file into the standard ``densor-smi`` schema.

    Args:
        state_path: Path to the cluster state JSON file.

    Returns:
        Normalized ``densor-smi`` snapshot dictionary.
    """
    p = Path(state_path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    workers: list[dict[str, Any]] = []
    for idx, w in enumerate(raw.get("workers", [])):
        total_vram = _as_int(w.get("total_vram"))
        used_vram = _as_int(w.get("used_vram"))
        try:
            w_backend = Backend(str(w.get("backend") or Backend.UNKNOWN).lower())
        except ValueError:
            w_backend = Backend.UNKNOWN
        try:
            w_status = WorkerStatus(str(w.get("status") or WorkerStatus.ONLINE).lower())
        except ValueError:
            w_status = WorkerStatus.ONLINE
        workers.append(
            {
                "name": w.get("name") or f"worker-{idx}",
                "endpoint": w.get("endpoint") or "state-file",
                "host": "state-file",
                "port": 0,
                "status": w_status,
                "backend": w_backend,
                "device_name": str(w.get("device_name") or w.get("backend") or "Unknown"),
                "pid": w.get("pid"),
                "total_vram_bytes": total_vram,
                "used_vram_bytes": used_vram,
                "tier0_total_bytes": _as_int(w.get("tier0_total"), total_vram),
                "tier0_used_bytes": _as_int(w.get("tier0_used"), used_vram),
                "tier1_total_bytes": _as_int(w.get("tier1_total")),
                "tier1_used_bytes": _as_int(w.get("tier1_used")),
                "tier2_total_bytes": _as_int(w.get("tier2_total")),
                "tier2_used_bytes": _as_int(w.get("tier2_used")),
                "tier0_shards": _as_int(w.get("tier0_shards")),
                "tier1_shards": _as_int(w.get("tier1_shards")),
                "tier2_shards": _as_int(w.get("tier2_shards")),
                "evictions": _as_int(w.get("evictions")),
                "promotions": _as_int(w.get("promotions")),
                "host_ram_total_bytes": _as_int(w.get("host_ram_total")),
                "host_ram_used_bytes": _as_int(w.get("host_ram_used")),
                "torch_allocated_bytes": _as_int(w.get("torch_allocated")),
                "torch_reserved_bytes": _as_int(w.get("torch_reserved")),
                "driver_vram_bytes": _as_int(w.get("driver_vram")),
                "shard_bytes": _as_int(w.get("shard_bytes")),
                "num_shards": _as_int(w.get("num_shards")),
                "util_gpu": min(max(_as_int(w.get("util_gpu", raw.get("util_gpu"))), 0), 100),
                "ioreg_in_use_bytes": _as_int(w.get("ioreg_in_use")),
                "ioreg_alloc_bytes": _as_int(w.get("ioreg_alloc")),
                "error": w.get("error"),
            }
        )

    if workers:
        unified = _compute_unified_totals(workers, (WorkerStatus.ONLINE,))
    else:
        total_b = _as_int(raw.get("total_bytes"))
        used_b = _as_int(raw.get("used_bytes"))
        tier0_total = _as_int(raw.get("tier0_total"), total_b)
        tier0_used = _as_int(raw.get("tier0_used"), used_b)
        tier1_total = _as_int(raw.get("tier1_total"))
        tier1_used = _as_int(raw.get("tier1_used"))
        tier2_total = _as_int(raw.get("tier2_total"))
        tier2_used = _as_int(raw.get("tier2_used"))
        unified = {
            "device": "densor:0",
            "name": str(raw.get("name") or "Densor Unified (CUDA+MPS)"),
            "tier0_total_bytes": tier0_total,
            "tier0_used_bytes": tier0_used,
            "tier1_total_bytes": tier1_total,
            "tier1_used_bytes": tier1_used,
            "tier2_total_bytes": tier2_total,
            "tier2_used_bytes": tier2_used,
            "pool_total_bytes": tier0_total + tier1_total + tier2_total,
            "pool_used_bytes": tier0_used + tier1_used + tier2_used,
            "util_gpu": min(max(_as_int(raw.get("util_gpu")), 0), 100),
            "evictions": _as_int(raw.get("evictions")),
            "promotions": _as_int(raw.get("promotions")),
            "tier0_shards": 0,
            "tier1_shards": 0,
            "tier2_shards": 0,
            "num_shards": 0,
            "torch_allocated_bytes": 0,
            "shard_bytes": 0,
            "active_nodes": 0,
            "configured_nodes": 0,
        }

    return {
        "timestamp": float(raw.get("updated_at") or time.time()),
        "platform": sys.platform,
        "mode": ClusterMode.STATE_FILE,
        "unified": unified,
        "workers": workers,
        "local_host": None,
        "state_file": str(p),
    }


def _is_local_host(host: str) -> bool:
    """Return whether ``host`` resolves to the local machine.

    Args:
        host: Hostname or IP string.

    Returns:
        ``True`` if ``host`` refers to loopback or the local hostname.
    """
    h = host.strip().lower()
    if h in {"127.0.0.1", "localhost", "::1"}:
        return True
    local_names = {socket.gethostname().lower(), socket.getfqdn().lower()}
    return h in local_names


def collect_snapshot(
    poller: ClusterPoller | None = None,
    state_file: str | Path | None = None,
    include_local_probe: bool = True,
) -> dict[str, Any]:
    """Collect live telemetry from densor workers and local Apple Silicon host.

    Args:
        poller: Optional active :class:`ClusterPoller` used to query workers.
        state_file: Optional NVML cluster state JSON file path bypassing TCP polling.
        include_local_probe: When ``True``, probe local macOS GPU telemetry on Darwin.

    Returns:
        Normalized ``densor-smi`` snapshot dictionary.
    """
    if state_file is not None:
        return load_snapshot_from_state_file(state_file)

    workers = poller.poll() if poller is not None else []
    local_host = probe_local_macos_gpu() if include_local_probe else None

    if local_host is not None:
        for w in workers:
            if w["status"] == WorkerStatus.ONLINE and w["backend"] == Backend.MPS and _is_local_host(w.get("host", "")):
                if w["host_ram_total_bytes"] == 0:
                    w["host_ram_total_bytes"] = local_host["host_ram_total_bytes"]
                    w["host_ram_used_bytes"] = local_host["host_ram_used_bytes"]
                if w["ioreg_in_use_bytes"] == 0:
                    w["ioreg_in_use_bytes"] = local_host["ioreg_in_use_bytes"]
                if w["ioreg_alloc_bytes"] == 0:
                    w["ioreg_alloc_bytes"] = local_host["ioreg_alloc_bytes"]
                if w["util_gpu"] == 0:
                    w["util_gpu"] = local_host["util_gpu"]

    online_count = sum(1 for w in workers if w["status"] == WorkerStatus.ONLINE)
    has_local_mps = local_host is not None and (
        bool(local_host.get("mps_available"))
        or _as_int(local_host.get("mps_recommended_max_bytes")) > 0
        or _as_int(local_host.get("ioreg_in_use_bytes")) > 0
    )

    mode: ClusterMode
    if online_count == 0 and has_local_mps and local_host is not None:
        mode = ClusterMode.LOCAL
        dev_name = str(local_host.get("device_name") or "Apple Silicon GPU")
        if "(MPS)" not in dev_name:
            dev_name = f"{dev_name} (MPS)"
        tier0_total = _as_int(local_host.get("mps_recommended_max_bytes")) or _as_int(
            local_host.get("host_ram_total_bytes")
        )
        tier0_used = _as_int(local_host.get("ioreg_in_use_bytes"))
        local_row = {
            "name": local_host.get("hostname") or "local-mps",
            "endpoint": "local",
            "host": "127.0.0.1",
            "port": 0,
            "status": WorkerStatus.LOCAL,
            "backend": Backend.MPS,
            "device_name": dev_name,
            "auth_enabled": False,
            "pid": None,
            "total_vram_bytes": tier0_total,
            "used_vram_bytes": tier0_used,
            "tier0_total_bytes": tier0_total,
            "tier0_used_bytes": tier0_used,
            "tier1_total_bytes": 0,
            "tier1_used_bytes": 0,
            "tier0_shards": 0,
            "tier1_shards": 0,
            "tier1_pinned_bytes": 0,
            "tier1_enabled": False,
            "tier2_total_bytes": 0,
            "tier2_used_bytes": 0,
            "tier2_shards": 0,
            "tier2_enabled": False,
            "tier2_arenas": 0,
            "tier2_arena_bytes": 0,
            "tier2_spills": 0,
            "tier2_promotions": 0,
            "tier2_prefetches": 0,
            "nvme_cache_dir": None,
            "nvme_budget_bytes": None,
            "vram_budget_bytes": None,
            "ram_budget_bytes": None,
            "evictions": 0,
            "promotions": 0,
            "tier0_to_tier1_bytes": 0,
            "tier1_to_tier0_bytes": 0,
            "host_ram_total_bytes": _as_int(local_host.get("host_ram_total_bytes")),
            "host_ram_used_bytes": _as_int(local_host.get("host_ram_used_bytes")),
            "torch_allocated_bytes": 0,
            "torch_reserved_bytes": 0,
            "driver_vram_bytes": 0,
            "shard_bytes": 0,
            "num_shards": 0,
            "util_gpu": _as_int(local_host.get("util_gpu")),
            "ioreg_in_use_bytes": _as_int(local_host.get("ioreg_in_use_bytes")),
            "ioreg_alloc_bytes": _as_int(local_host.get("ioreg_alloc_bytes")),
            "error": None,
        }
        rows = [local_row, *workers]
        unified = _compute_unified_totals(rows, (WorkerStatus.LOCAL,))
    else:
        mode = ClusterMode.CLUSTER
        rows = workers
        unified = _compute_unified_totals(rows, (WorkerStatus.ONLINE,))

    return {
        "timestamp": time.time(),
        "platform": sys.platform,
        "mode": mode,
        "unified": unified,
        "workers": rows,
        "local_host": local_host,
    }


def _trunc(text: str, width: int) -> str:
    """Truncate ``text`` with an ellipsis so its length does not exceed ``width``.

    Args:
        text: Input string to truncate.
        width: Maximum character width.

    Returns:
        Truncated string fitting within ``width`` characters.
    """
    if width <= 0:
        return ""
    if len(text) <= width:
        return text
    if width <= 3:
        return text[:width]
    return text[: width - 3] + "..."


def _fmt_short(nbytes: int) -> str:
    """Format a byte count compactly for narrow terminal table cells.

    Args:
        nbytes: Size in bytes.

    Returns:
        Compact size string using ``M``, ``G``, or ``T`` suffixes.
    """
    val = max(0, int(nbytes))
    if val >= _TIB:
        return f"{val / _TIB:.1f}T"
    if val >= 10 * _GIB:
        return f"{val / _GIB:.1f}G"
    mib = round(val / _MIB)
    if mib >= 10000:
        return f"{val / _GIB:.1f}G"
    return f"{mib}M"


def _fmt_pair(used_b: int, total_b: int, width: int) -> str:
    """Format a ``used / total`` memory pair choosing the highest-precision unit fitting ``width``.

    Args:
        used_b: Used memory in bytes.
        total_b: Total memory capacity in bytes.
        width: Target maximum column width.

    Returns:
        Formatted ``used / total`` string.
    """
    u = max(0, int(used_b))
    t = max(0, int(total_b))
    candidates = [
        f"{round(u / _MIB)}MiB / {round(t / _MIB)}MiB",
        f"{u / _GIB:.1f}GiB / {t / _GIB:.1f}GiB",
        f"{u / _TIB:.1f}TiB / {t / _TIB:.1f}TiB",
        f"{_fmt_short(u)} / {_fmt_short(t)}",
    ]
    for c in candidates:
        if len(c) <= width:
            return c
    return _trunc(candidates[-1], width)


def _format_row(col1: str, col2: str, col3: str) -> str:
    """Format a three-column 91-character table row.

    Args:
        col1: Left column text (39 chars).
        col2: Middle column text (22 chars, right-aligned).
        col3: Right column text (20 chars, right-aligned).

    Returns:
        Formatted 91-column table row string.
    """
    return f"| {_trunc(col1, 39):<39} | {_trunc(col2, 22):>22} | {_trunc(col3, 20):>20} |"


def _format_full(text: str) -> str:
    """Format a full-width 91-character table banner row.

    Args:
        text: Row content string (truncated to 87 characters).

    Returns:
        Formatted 91-column full-width table row.
    """
    return f"| {_trunc(text, 87):<87} |"


def render_table(snapshot: dict[str, Any], now_str: str | None = None) -> str:
    """Render a 91-column ``nvidia-smi``-style terminal table for ``densor-smi``.

    Args:
        snapshot: Snapshot dictionary produced by :func:`collect_snapshot`.
        now_str: Optional timestamp string override for deterministic testing.

    Returns:
        Multi-line 91-column ASCII table string.
    """
    outer = "+" + ("-" * 89) + "+"
    split = "+" + ("-" * 41) + "+" + ("-" * 24) + "+" + ("-" * 22) + "+"
    thick = "+" + ("=" * 41) + "+" + ("=" * 24) + "+" + ("=" * 22) + "+"

    ts = snapshot.get("timestamp")
    if now_str is None:
        dt = datetime.fromtimestamp(float(ts)) if ts is not None else datetime.now()
        now_str = dt.strftime("%a %b %d %H:%M:%S %Y")

    unified = snapshot.get("unified", {})
    workers = snapshot.get("workers", [])
    mode = str(snapshot.get("mode") or ClusterMode.CLUSTER)
    active_nodes = _as_int(unified.get("active_nodes"))
    configured_nodes = _as_int(unified.get("configured_nodes"), len(workers))

    if mode == ClusterMode.LOCAL:
        mode_desc = "LOCAL MPS"
    elif mode == ClusterMode.STATE_FILE:
        mode_desc = f"STATE-FILE ({active_nodes} nodes)"
    elif configured_nodes > 0 and active_nodes < configured_nodes:
        mode_desc = f"CLUSTER ({active_nodes}/{configured_nodes} online, DEGRADED)"
    else:
        mode_desc = f"CLUSTER ({active_nodes}/{configured_nodes} online)"

    lines: list[str] = [
        f"{now_str:<91}"[:91],
        outer,
        _format_full(f"DENSOR-SMI 0.1.0    Device: densor:0    Mode: {mode_desc}"),
        split,
        _format_row(f"{'Idx  Device / Worker':<31} {'Backend':>7}", "Tier-0 VRAM (Used/Tot)", "Tier-1 RAM / Status"),
        _format_row("     Endpoint / Shards", "Alloc / Driver Detail", "Util / Evict / State"),
        thick,
    ]

    for idx, w in enumerate(workers):
        status = str(w.get("status") or WorkerStatus.OFFLINE)
        backend = str(w.get("backend") or Backend.UNKNOWN).lower()
        tag = _trunc(backend.upper(), 7)
        dev_name = str(w.get("device_name") or "Unknown")
        col1_l1 = f"{idx:>3d}  {_trunc(dev_name, 26):<26} {tag:>7}"

        w_name = str(w.get("name") or f"worker-{idx}")
        endpoint = str(w.get("endpoint") or "")
        shards = _as_int(w.get("num_shards"))

        if status == WorkerStatus.OFFLINE:
            col1_l2 = f"     {_trunc(f'{w_name} ({endpoint})', 34)}"
            col2_l1 = "N/A"
            col2_l2 = _trunc(str(w.get("error") or "unreachable"), 22)
            col3_l1 = "OFFLINE"
            col3_l2 = "Check worker/net"
        elif status == WorkerStatus.DEGRADED:
            col1_l2 = f"     {_trunc(f'{w_name} ({endpoint})', 34)}"
            col2_l1 = "N/A"
            col2_l2 = _trunc(str(w.get("error") or "unreachable"), 22)
            col3_l1 = "DEGRADED"
            attempt = _as_int(w.get("reconnect_attempts"))
            retry_in = w.get("next_retry_in_s")
            if attempt > 0 and isinstance(retry_in, (int, float)) and retry_in > 0:
                col3_l2 = _trunc(f"retry #{attempt} / {retry_in:.1f}s", 20)
            elif attempt > 0:
                col3_l2 = _trunc(f"retry #{attempt}...", 20)
            else:
                col3_l2 = "Reconnecting..."
        else:
            sh_label = f"sh:{shards}"
            left_space = 39 - 5 - 1 - len(sh_label)
            id_str = f"{w_name} ({endpoint})" if endpoint else w_name
            col1_l2 = f"     {_trunc(id_str, left_space):<{left_space}} {sh_label}"

            t0_used = _as_int(w.get("tier0_used_bytes"))
            t0_total = _as_int(w.get("tier0_total_bytes"))
            col2_l1 = _fmt_pair(t0_used, t0_total, 22)

            pt_alloc = _as_int(w.get("torch_allocated_bytes"))
            if backend == Backend.MPS:
                io_use = _as_int(w.get("ioreg_in_use_bytes"))
                col2_l2 = f"mps:{_fmt_short(pt_alloc)} io:{_fmt_short(io_use)}"
            else:
                sh_bytes = _as_int(w.get("shard_bytes"))
                col2_l2 = f"pt:{_fmt_short(pt_alloc)} sh:{_fmt_short(sh_bytes)}"

            t1_used = _as_int(w.get("tier1_used_bytes"))
            t1_total = _as_int(w.get("tier1_total_bytes"))
            if backend == Backend.MPS and t1_total == 0 and t1_used == 0:
                col3_l1 = "Unified (MPS)"
            else:
                col3_l1 = _fmt_pair(t1_used, t1_total, 20)

            state_lbl = "LOCAL" if status == WorkerStatus.LOCAL else "ONLINE"
            util = _as_int(w.get("util_gpu"))
            ev = _as_int(w.get("evictions"))
            if ev > 0:
                cand = f"{util}% ev:{ev} {state_lbl}"
                col3_l2 = cand if len(cand) <= 20 else f"{util}% {state_lbl}"
            else:
                col3_l2 = f"{util}%  {state_lbl}"

        lines.append(_format_row(col1_l1, col2_l1, col3_l1))
        lines.append(_format_row(col1_l2, col2_l2, col3_l2))
        if status not in (WorkerStatus.OFFLINE, WorkerStatus.DEGRADED) and (
            bool(w.get("tier2_enabled"))
            or _as_int(w.get("tier2_total_bytes")) > 0
            or _as_int(w.get("tier2_used_bytes")) > 0
        ):
            t2_used = _as_int(w.get("tier2_used_bytes"))
            t2_total = _as_int(w.get("tier2_total_bytes"))
            t2_sh = _as_int(w.get("tier2_shards"))
            t2_sp = _as_int(w.get("tier2_spills"))
            t2_pr = _as_int(w.get("tier2_promotions"))
            t2_pf = _as_int(w.get("tier2_prefetches"))
            lines.append(
                _format_row(
                    f"     Tier-2 NVMe (sh:{t2_sh})",
                    _fmt_pair(t2_used, t2_total, 22),
                    f"sp:{t2_sp} pr:{t2_pr} pf:{t2_pf}",
                )
            )
        lines.append(split)

    # Summary unified row
    u_t0_used = _as_int(unified.get("tier0_used_bytes"))
    u_t0_total = _as_int(unified.get("tier0_total_bytes"))
    u_t1_used = _as_int(unified.get("tier1_used_bytes"))
    u_t1_total = _as_int(unified.get("tier1_total_bytes"))
    u_t2_used = _as_int(unified.get("tier2_used_bytes"))
    u_t2_total = _as_int(unified.get("tier2_total_bytes"))
    u_t2_shards = _as_int(unified.get("tier2_shards"))
    any_tier2 = (
        u_t2_total > 0
        or u_t2_used > 0
        or any(bool(w.get("tier2_enabled")) for w in workers)
    )
    pool_used = _as_int(unified.get("pool_used_bytes"), u_t0_used + u_t1_used)
    pool_total = _as_int(unified.get("pool_total_bytes"), u_t0_total + u_t1_total)
    u_shards = _as_int(unified.get("num_shards"))
    u_util = _as_int(unified.get("util_gpu"))
    u_ev = _as_int(unified.get("evictions"))

    if mode == ClusterMode.LOCAL:
        nodes_summary = f"local MPS, {u_shards} shards"
    else:
        nodes_summary = f"{active_nodes}/{configured_nodes} nodes, {u_shards} shards"

    pool_cand = f"Pool:{_fmt_pair(pool_used, pool_total, 17)}"
    if len(pool_cand) > 22:
        pool_cand = f"Pool:{_fmt_short(pool_used)}/{_fmt_short(pool_total)}"

    pct = (pool_used * 100.0 / pool_total) if pool_total > 0 else 0.0
    if u_ev > 0:
        u_col3_l2 = f"{u_util}% ev:{u_ev} {pct:.1f}%"
        if len(u_col3_l2) > 20:
            u_col3_l2 = f"{u_util}% {pct:.1f}% used"
    else:
        u_col3_l2 = f"{u_util}% {pct:.1f}% used"

    lines.append(_format_row(f"  *  {'Densor Unified (densor:0)':<26} {'UNIFIED':>7}", _fmt_pair(u_t0_used, u_t0_total, 22), _fmt_pair(u_t1_used, u_t1_total, 20)))
    lines.append(_format_row(f"     {nodes_summary}", pool_cand, u_col3_l2))
    if any_tier2:
        lines.append(
            _format_row(
                f"     Tier-2 NVMe Pool (sh:{u_t2_shards})",
                _fmt_pair(u_t2_used, u_t2_total, 22),
                "NVMe mmap active",
            )
        )

    local_host = snapshot.get("local_host")
    if isinstance(local_host, dict) and _as_int(local_host.get("host_ram_total_bytes")) > 0:
        lines.append(split)
        host_dev = str(local_host.get("device_name") or "Apple Silicon")
        cores = _as_int(local_host.get("gpu_core_count"))
        core_txt = f" ({cores}c GPU)" if cores > 0 else ""
        ram_str = _fmt_pair(
            _as_int(local_host.get("host_ram_used_bytes")),
            _as_int(local_host.get("host_ram_total_bytes")),
            22,
        )
        io_str = _fmt_short(_as_int(local_host.get("ioreg_in_use_bytes")))
        lines.append(_format_full(f"Host: {host_dev}{core_txt} | Host RAM: {ram_str} | IOAccel: {io_str}"))
        lines.append(outer)
    else:
        lines.append(split)

    return "\n".join(lines)


def maybe_refresh_nvml_state_file(
    state_path: Path, max_age_sec: float = 5.0, timeout: float = 1.5
) -> None:
    """Best-effort refresh of ``/tmp/densor_cluster_state.json`` when missing or stale.

    Args:
        state_path: Destination JSON file path read by ``libnvidia-ml.so.1``.
        max_age_sec: Maximum file age in seconds before refreshing.
        timeout: Per-worker polling timeout in seconds.
    """
    try:
        if state_path.exists():
            age = time.time() - state_path.stat().st_mtime
            if age <= max_age_sec:
                return
        endpoints = discover_endpoints()
        with ClusterPoller(endpoints, timeout=timeout) as poller:
            workers = poller.poll()
        online = [w for w in workers if w["status"] == WorkerStatus.ONLINE]
        if not online:
            return

        tier0_total = sum(w["tier0_total_bytes"] for w in online)
        tier0_used = sum(w["tier0_used_bytes"] for w in online)
        tier1_total = sum(w["tier1_total_bytes"] for w in online)
        tier1_used = sum(w["tier1_used_bytes"] for w in online)
        tier2_total = sum(int(w.get("tier2_total_bytes", 0)) for w in online)
        tier2_used = sum(int(w.get("tier2_used_bytes", 0)) for w in online)
        evictions = sum(w["evictions"] for w in online)
        promotions = sum(w.get("promotions", 0) for w in online)
        payload = {
            "name": "Densor Unified (CUDA+MPS)",
            "total_bytes": tier0_total + tier1_total + tier2_total,
            "used_bytes": tier0_used + tier1_used + tier2_used,
            "tier0_total": tier0_total,
            "tier0_used": tier0_used,
            "tier1_total": tier1_total,
            "tier1_used": tier1_used,
            "tier2_total": tier2_total,
            "tier2_used": tier2_used,
            "evictions": evictions,
            "promotions": promotions,
            "util_gpu": max((w["util_gpu"] for w in online), default=0),
            "updated_at": time.time(),
            "workers": [
                {
                    "name": w["name"],
                    "backend": w["backend"],
                    "device_name": w["device_name"],
                    "total_vram": w["total_vram_bytes"],
                    "used_vram": w["used_vram_bytes"],
                    "tier0_total": w["tier0_total_bytes"],
                    "tier0_used": w["tier0_used_bytes"],
                    "tier1_total": w["tier1_total_bytes"],
                    "tier1_used": w["tier1_used_bytes"],
                    "tier2_total": w.get("tier2_total_bytes", 0),
                    "tier2_used": w.get("tier2_used_bytes", 0),
                    "evictions": w["evictions"],
                    "promotions": w.get("promotions", 0),
                    "tier0_shards": w.get("tier0_shards", 0),
                    "tier1_shards": w.get("tier1_shards", 0),
                    "tier2_shards": w.get("tier2_shards", 0),
                    "torch_allocated": w["torch_allocated_bytes"],
                    "num_shards": w["num_shards"],
                }
                for w in online
            ],
        }
        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = state_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp_path, state_path)
    except Exception as exc:
        logger.debug("Skipping NVML state refresh: %s", exc)


def _should_skip_nvml_delegation(argv: list[str]) -> bool:
    """Return whether CLI flags require Python-side handling instead of NVML delegation.

    Args:
        argv: Raw CLI argument list.

    Returns:
        ``True`` if delegation to ``nvml_shim/densor-smi`` should be skipped.
    """
    for arg in argv:
        if arg in _NON_DELEGATING_FLAGS or any(arg.startswith(p) for p in _NON_DELEGATING_PREFIXES):
            return True
    return False


def _extract_loop_interval(argv: list[str]) -> tuple[str | None, list[str]]:
    """Extract ``-l`` / ``--loop`` value and remaining args, if present.

    Args:
        argv: Raw CLI argument list.

    Returns:
        Tuple of ``(interval_string_or_none, remaining_args)``.
    """
    remaining: list[str] = []
    loop_val: str | None = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in {"-l", "--loop"} and i + 1 < len(argv):
            loop_val = argv[i + 1]
            i += 2
            continue
        if arg.startswith("--loop="):
            loop_val = arg.split("=", 1)[1]
            i += 1
            continue
        if arg.startswith("-l") and len(arg) > 2:
            loop_val = arg[2:]
            i += 1
            continue
        remaining.append(arg)
        i += 1
    return loop_val, remaining


def _parse_watch_interval(watch_args: list[str]) -> float | None:
    """Parse interval for ``densor-smi watch [interval]`` delegation on Linux.

    Args:
        watch_args: Arguments following the ``watch`` subcommand.

    Returns:
        Positive float interval in seconds, or ``None`` if parsing fails.
    """
    interval = 1.0
    i = 0
    positional_seen = False
    while i < len(watch_args):
        arg = watch_args[i]
        if arg in {"-n", "--interval", "-l", "--loop"}:
            if i + 1 >= len(watch_args):
                return None
            try:
                interval = float(watch_args[i + 1])
            except ValueError:
                return None
            i += 2
            continue
        if arg.startswith("--interval=") or arg.startswith("--loop="):
            try:
                interval = float(arg.split("=", 1)[1])
            except ValueError:
                return None
            i += 1
            continue
        if arg.startswith("-") or positional_seen:
            return None
        try:
            interval = float(arg)
            positional_seen = True
        except ValueError:
            return None
        i += 1
    return interval if interval > 0 else None


def _run_nvml_loop(shim_bin: Path, extra_args: list[str], interval: float, state_path: Path) -> int:
    """Run ``nvml_shim/densor-smi`` repeatedly at ``interval`` seconds.

    Args:
        shim_bin: Path to the ``nvml_shim/densor-smi`` executable.
        extra_args: Additional CLI flags forwarded to the shim binary.
        interval: Refresh period in seconds.
        state_path: Path to the NVML cluster state JSON file.

    Returns:
        Process exit code (``0`` on interrupt or first non-zero shim exit code).
    """
    env = {**os.environ, "DENSOR_SMI_DELEGATED": "1"}
    is_tty = sys.stdout.isatty()
    try:
        if is_tty:
            sys.stdout.write("\033[?25l")
            sys.stdout.flush()
        while True:
            t0 = time.monotonic()
            maybe_refresh_nvml_state_file(state_path)
            if is_tty:
                sys.stdout.write("\033[2J\033[H")
                sys.stdout.flush()
            proc = subprocess.run([str(shim_bin), *extra_args], env=env, check=False)
            if proc.returncode != 0:
                return proc.returncode
            elapsed = time.monotonic() - t0
            sleep_for = max(0.0, interval - elapsed)
            if sleep_for > 0:
                time.sleep(sleep_for)
    except KeyboardInterrupt:
        return 0
    finally:
        if is_tty:
            sys.stdout.write("\033[?25h")
            sys.stdout.flush()


def _try_delegate_linux_nvml(argv: list[str]) -> int | None:
    """Delegate execution to ``nvml_shim/densor-smi`` on Linux when eligible.

    Args:
        argv: Raw CLI argument list.

    Returns:
        Subprocess exit code when delegated, or ``None`` to run the Python CLI.
    """
    if os.environ.get("DENSOR_SMI_DELEGATED", "").strip():
        return None
    if _should_skip_nvml_delegation(argv):
        return None
    shim_bin = can_use_nvml_shim()
    if shim_bin is None:
        return None

    state_path = Path(os.environ.get("DENSOR_STATE_FILE", "/tmp/densor_cluster_state.json"))
    if argv and argv[0] == "watch":
        interval = _parse_watch_interval(argv[1:])
        if interval is None:
            return None
        return _run_nvml_loop(shim_bin, [], interval, state_path)

    loop_val, remaining = _extract_loop_interval(argv)
    if loop_val is not None and not (loop_val.isdigit() and int(loop_val) >= 1):
        try:
            interval = float(loop_val)
        except ValueError:
            return None
        if interval <= 0:
            return None
        return _run_nvml_loop(shim_bin, remaining, interval, state_path)

    maybe_refresh_nvml_state_file(state_path)
    env = {**os.environ, "DENSOR_SMI_DELEGATED": "1"}
    try:
        proc = subprocess.run([str(shim_bin), *argv], env=env, check=False)
        return proc.returncode
    except KeyboardInterrupt:
        return 0


app = typer.Typer(
    name="densor-smi",
    help="Cross-platform Densor unified GPU + tiered memory monitor (macOS MPS & Linux CUDA).",
    add_completion=False,
    rich_markup_mode=None,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def _execute_smi(
    *,
    interval: float | None,
    json_output: bool,
    table: bool,
    no_nvml: bool,
    workers: str | None,
    state_file: str | None,
    timeout: float,
    count: int | None,
    no_clear: bool,
    log_level: str,
) -> int:
    """Validate CLI options and run the densor-smi snapshot or refresh loop.

    Args:
        interval: Refresh interval in seconds, or ``None`` for single-shot mode.
        json_output: Emit JSON (or compact NDJSON stream during loop mode).
        table: Unused flag retained for Linux non-delegation CLI compatibility.
        no_nvml: Unused flag retained for Linux non-delegation CLI compatibility.
        workers: Optional worker endpoint override string.
        state_file: Optional NVML state JSON file path.
        timeout: Per-worker RPC timeout in seconds.
        count: Optional maximum number of refresh iterations.
        no_clear: Disable ANSI screen clearing during TTY live refresh.
        log_level: Logging severity level name.

    Returns:
        Exit code (``0`` on normal completion or interrupt).

    Raises:
        typer.BadParameter: If ``interval <= 0`` or ``count < 1``.
        typer.Exit: Raised with exit code ``rc`` if ``_execute_smi`` returns non-zero.
    """
    del table, no_nvml
    configure_logging(level=log_level)

    if interval is not None and interval <= 0:
        raise typer.BadParameter("refresh interval must be > 0", param_hint="--interval")
    if count is not None and count < 1:
        raise typer.BadParameter("--count must be >= 1", param_hint="--count")

    poller: ClusterPoller | None = None
    if state_file is None:
        endpoints = parse_workers_spec(workers) if workers else discover_endpoints()
        poller = ClusterPoller(endpoints, timeout=timeout)

    is_loop = interval is not None or (count is not None and count > 1)
    effective_interval = interval if interval is not None else 1.0
    use_ansi = is_loop and not json_output and not no_clear and sys.stdout.isatty()

    try:
        if use_ansi:
            sys.stdout.write("\033[?25l")
            sys.stdout.flush()

        iteration = 0
        while True:
            t0 = time.monotonic()
            snapshot = collect_snapshot(poller=poller, state_file=state_file)
            if json_output:
                if is_loop:
                    sys.stdout.write(json.dumps(snapshot, separators=(",", ":")) + "\n")
                else:
                    sys.stdout.write(json.dumps(snapshot, indent=2) + "\n")
                sys.stdout.flush()
            else:
                rendered = render_table(snapshot)
                if use_ansi:
                    sys.stdout.write("\033[2J\033[H" + rendered + "\n")
                else:
                    if iteration > 0:
                        sys.stdout.write("\n")
                    sys.stdout.write(rendered + "\n")
                sys.stdout.flush()

            iteration += 1
            if not is_loop:
                break
            if count is not None and iteration >= count:
                break

            elapsed = time.monotonic() - t0
            sleep_for = max(0.0, effective_interval - elapsed)
            if sleep_for > 0:
                time.sleep(sleep_for)
    except KeyboardInterrupt:
        return 0
    finally:
        if use_ansi:
            sys.stdout.write("\033[?25h")
            sys.stdout.flush()
        if poller is not None:
            poller.close()

    return 0


def _pick_option(
    ctx: typer.Context,
    root_opts: dict[str, Any],
    name: str,
    value: Any,
) -> Any:
    """Resolve an option value preferring explicit subcommand args over root args.

    Args:
        ctx: Active Typer/Click subcommand context.
        root_opts: Option values captured on the root CLI callback.
        name: Parameter name on the subcommand function.
        value: Value passed to the subcommand parameter.

    Returns:
        Explicit subcommand value when supplied on the subcommand, otherwise the
        root value if present, falling back to ``value``.
    """
    source = ctx.get_parameter_source(name)
    if source is not None and getattr(source, "name", None) != "DEFAULT":
        return value
    return root_opts.get(name, value)


@app.callback(
    invoke_without_command=True,
    help="Cross-platform Densor unified GPU + tiered memory monitor (macOS MPS & Linux CUDA).",
)
def smi_root(
    ctx: typer.Context,
    interval: Annotated[
        float | None,
        typer.Option(
            "-l",
            "--loop",
            "-n",
            "--interval",
            help="Refresh continuously every N seconds (supports fractional intervals).",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Emit structured JSON (compact NDJSON stream when used with -l / watch).",
        ),
    ] = False,
    table: Annotated[
        bool,
        typer.Option(
            "--table",
            help="Force Python cross-platform table even when Linux NVML nvidia-smi shim is available.",
        ),
    ] = False,
    no_nvml: Annotated[
        bool,
        typer.Option("--no-nvml", help="Disable Linux NVML nvidia-smi delegation."),
    ] = False,
    workers: Annotated[
        str | None,
        typer.Option("--workers", help="Override worker endpoints ([name=]host:port,... or JSON array)."),
    ] = None,
    state_file: Annotated[
        str | None,
        typer.Option(
            "--state-file",
            help="Read telemetry snapshot from an NVML cluster state JSON file instead of polling workers.",
        ),
    ] = None,
    timeout: Annotated[
        float,
        typer.Option("--timeout", help="Per-worker RPC timeout in seconds."),
    ] = 2.0,
    count: Annotated[
        int | None,
        typer.Option("-c", "--count", help="Maximum number of refresh iterations before exiting."),
    ] = None,
    no_clear: Annotated[
        bool,
        typer.Option("--no-clear", help="Do not emit ANSI clear-screen escapes during TTY live refresh."),
    ] = False,
    log_level: Annotated[
        str,
        typer.Option(
            "--log-level",
            envvar="DENSOR_LOG_LEVEL",
            help="Logging level (DEBUG, INFO, WARNING, ERROR).",
        ),
    ] = "WARNING",
) -> None:
    """Display unified Densor GPU and tiered memory status, or forward options to ``watch``.

    Args:
        ctx: Typer command invocation context.
        interval: Optional refresh interval in seconds.
        json_output: Emit structured JSON or NDJSON stream instead of a table.
        table: Force Python table rendering instead of Linux NVML delegation.
        no_nvml: Disable Linux NVML delegation.
        workers: Explicit worker endpoints override string.
        state_file: Optional NVML cluster state JSON file path.
        timeout: Per-worker RPC timeout in seconds.
        count: Maximum number of refresh iterations.
        no_clear: Suppress ANSI clear-screen escapes during TTY loops.
        log_level: Logging severity level name.
    """
    opts = {
        "interval": interval,
        "json_output": json_output,
        "table": table,
        "no_nvml": no_nvml,
        "workers": workers,
        "state_file": state_file,
        "timeout": timeout,
        "count": count,
        "no_clear": no_clear,
        "log_level": log_level,
    }
    ctx.obj = opts
    if ctx.invoked_subcommand is not None:
        return
    rc = _execute_smi(**opts)
    if rc != 0:
        raise typer.Exit(code=rc)


@app.command(
    "watch",
    help="Continuously refresh Densor GPU and tiered memory telemetry until interrupted.",
)
def watch_command(
    ctx: typer.Context,
    watch_interval: Annotated[
        float | None,
        typer.Argument(help="Refresh interval in seconds (default: 1.0)."),
    ] = None,
    interval: Annotated[
        float | None,
        typer.Option(
            "-l",
            "--loop",
            "-n",
            "--interval",
            help="Refresh continuously every N seconds (supports fractional intervals).",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Emit structured JSON (compact NDJSON stream when used with -l / watch).",
        ),
    ] = False,
    table: Annotated[
        bool,
        typer.Option(
            "--table",
            help="Force Python cross-platform table even when Linux NVML nvidia-smi shim is available.",
        ),
    ] = False,
    no_nvml: Annotated[
        bool,
        typer.Option("--no-nvml", help="Disable Linux NVML nvidia-smi delegation."),
    ] = False,
    workers: Annotated[
        str | None,
        typer.Option("--workers", help="Override worker endpoints ([name=]host:port,... or JSON array)."),
    ] = None,
    state_file: Annotated[
        str | None,
        typer.Option(
            "--state-file",
            help="Read telemetry snapshot from an NVML cluster state JSON file instead of polling workers.",
        ),
    ] = None,
    timeout: Annotated[
        float,
        typer.Option("--timeout", help="Per-worker RPC timeout in seconds."),
    ] = 2.0,
    count: Annotated[
        int | None,
        typer.Option("-c", "--count", help="Maximum number of refresh iterations before exiting."),
    ] = None,
    no_clear: Annotated[
        bool,
        typer.Option("--no-clear", help="Do not emit ANSI clear-screen escapes during TTY live refresh."),
    ] = False,
    log_level: Annotated[
        str,
        typer.Option(
            "--log-level",
            envvar="DENSOR_LOG_LEVEL",
            help="Logging level (DEBUG, INFO, WARNING, ERROR).",
        ),
    ] = "WARNING",
) -> None:
    """Run live-refreshing ``densor-smi`` telemetry loop.

    Args:
        ctx: Typer subcommand context carrying optional root callback options.
        watch_interval: Optional positional refresh interval in seconds.
        interval: Optional flag-specified refresh interval in seconds.
        json_output: Emit compact NDJSON frames instead of a table.
        table: Force Python table rendering instead of Linux NVML delegation.
        no_nvml: Disable Linux NVML delegation.
        workers: Explicit worker endpoints override string.
        state_file: Optional NVML cluster state JSON file path.
        timeout: Per-worker RPC timeout in seconds.
        count: Maximum number of refresh iterations.
        no_clear: Suppress ANSI clear-screen escapes during TTY loops.
        log_level: Logging severity level name.
    """
    root_opts = ctx.obj if isinstance(ctx.obj, dict) else {}
    resolved_interval = _pick_option(ctx, root_opts, "interval", interval)
    effective_interval = (
        resolved_interval
        if resolved_interval is not None
        else (watch_interval if watch_interval is not None else 1.0)
    )
    rc = _execute_smi(
        interval=effective_interval,
        json_output=bool(_pick_option(ctx, root_opts, "json_output", json_output)),
        table=bool(_pick_option(ctx, root_opts, "table", table)),
        no_nvml=bool(_pick_option(ctx, root_opts, "no_nvml", no_nvml)),
        workers=_pick_option(ctx, root_opts, "workers", workers),
        state_file=_pick_option(ctx, root_opts, "state_file", state_file),
        timeout=float(_pick_option(ctx, root_opts, "timeout", timeout)),
        count=_pick_option(ctx, root_opts, "count", count),
        no_clear=bool(_pick_option(ctx, root_opts, "no_clear", no_clear)),
        log_level=str(_pick_option(ctx, root_opts, "log_level", log_level)),
    )
    if rc != 0:
        raise typer.Exit(code=rc)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``densor-smi`` and ``python -m densor.smi``.

    Args:
        argv: Optional list of CLI arguments. Uses ``sys.argv[1:]`` when ``None``.

    Returns:
        Process exit code (``0`` on success or interrupt, non-zero on error).
    """
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    delegated_rc = _try_delegate_linux_nvml(raw_argv)
    if delegated_rc is not None:
        return delegated_rc

    return run_typer_cli(app, argv=raw_argv, prog_name="densor-smi")


if __name__ == "__main__":
    raise SystemExit(main())
