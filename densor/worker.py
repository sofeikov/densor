"""Heterogeneous GPU worker daemon (CUDA / MPS / CPU) for densor."""

from __future__ import annotations

import gc
import itertools
import os
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import typer

from .cli_utils import run_typer_cli
from .logging_utils import configure_logging, get_logger
from .protocol import dtype_to_name, name_to_dtype, pack_tensor, recv_frame, send_frame, unpack_tensor

logger = get_logger(__name__)


def _select_device(requested: str) -> torch.device:
    """Resolve a requested device string into a concrete :class:`torch.device`.

    Args:
        requested: Device specification string (``"auto"``, ``"cpu"``, ``"mps"``,
            or ``"cuda:N"``).

    Returns:
        Selected PyTorch execution device.
    """
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _query_nvidia_smi() -> dict[str, Any] | None:
    """Query local NVIDIA GPU name, memory usage, and utilization via ``nvidia-smi``.

    Returns:
        Dictionary with ``smi_name``, ``smi_used_bytes``, ``smi_total_bytes``,
        and ``util_gpu`` keys, or ``None`` if ``nvidia-smi`` is unavailable.
    """
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        if not out:
            return None
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 4:
            return {
                "smi_name": parts[0],
                "smi_used_bytes": int(parts[1]) * 1024 * 1024,
                "smi_total_bytes": int(parts[2]) * 1024 * 1024,
                "util_gpu": int(parts[3]),
            }
    except Exception:
        return None
    return None


def _query_ioreg_gpu() -> dict[str, int]:
    """Query Apple Silicon ``IOAccelerator`` GPU memory and utilization stats.

    Returns:
        Dictionary containing optional ``ioreg_in_use``, ``ioreg_alloc``, and
        ``util_gpu`` integer telemetry values.
    """
    info: dict[str, int] = {}
    try:
        out = subprocess.check_output(
            ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
            text=True,
            timeout=2.0,
        )
        m_in_use = re.search(r'"In use system memory"=(\d+)', out)
        m_alloc = re.search(r'"Alloc system memory"=(\d+)', out)
        m_util = re.search(r'"Device Utilization %"=(\d+)', out)
        if m_in_use:
            info["ioreg_in_use"] = int(m_in_use.group(1))
        if m_alloc:
            info["ioreg_alloc"] = int(m_alloc.group(1))
        if m_util:
            info["util_gpu"] = int(m_util.group(1))
    except Exception:
        pass
    return info


def _get_mac_chip_name() -> str:
    """Return a human-readable Apple Silicon GPU display name using ``sysctl``.

    Returns:
        Formatted chip name suffixed with ``"(MPS)"``.
    """
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
            timeout=1.0,
        ).strip()
        if out:
            return f"{out} (MPS)"
    except Exception:
        pass
    return "Apple Silicon GPU (MPS)"


def _query_host_ram() -> tuple[int, int]:
    """Return ``(used_bytes, total_bytes)`` of host RAM using stdlib-only OS probes.

    Returns:
        Tuple of ``(used_bytes, total_bytes)``, or ``(0, 0)`` if probing fails.
    """
    try:
        if sys.platform == "darwin":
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

        if sys.platform.startswith("linux"):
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
            if "MemAvailable" in meminfo:
                avail_b = meminfo["MemAvailable"]
            else:
                avail_b = (
                    meminfo.get("MemFree", 0)
                    + meminfo.get("Buffers", 0)
                    + meminfo.get("Cached", 0)
                )
            used_b = min(max(total_b - avail_b, 0), total_b)
            return used_b, total_b
    except Exception:
        pass
    return 0, 0


_BYTE_UNIT_MULTIPLIERS: dict[str, int] = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kib": 1024,
    "kb": 1000,
    "m": 1024**2,
    "mib": 1024**2,
    "mb": 1000**2,
    "g": 1024**3,
    "gib": 1024**3,
    "gb": 1000**3,
    "t": 1024**4,
    "tib": 1024**4,
    "tb": 1000**4,
}


def parse_byte_size(spec: str | int) -> int:
    """Parse a byte budget string (such as ``"128MiB"``) or integer into bytes.

    Args:
        spec: Human-readable size string or non-negative integer byte count.

    Returns:
        Parsed size in bytes.

    Raises:
        ValueError: If ``spec`` is empty, negative, a boolean, or has an
            unknown unit suffix.
    """
    if isinstance(spec, bool):
        raise ValueError(f"Invalid byte size: {spec!r}")
    if isinstance(spec, int):
        if spec < 0:
            raise ValueError(f"Byte size must be non-negative, got {spec}")
        return spec
    text = str(spec).strip()
    if not text:
        raise ValueError("Byte size cannot be empty")
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)", text)
    if not m:
        raise ValueError(f"Invalid byte size: {spec!r}")
    num = float(m.group(1))
    unit = m.group(2).lower()
    if unit not in _BYTE_UNIT_MULTIPLIERS:
        raise ValueError(f"Unknown byte size unit {m.group(2)!r} in {spec!r}")
    return int(num * _BYTE_UNIT_MULTIPLIERS[unit])


_CONN_COUNTER = itertools.count(1)


@dataclass
class SessionLease:
    """Tracks an active controller lease and its associated TCP connections."""

    session_id: str
    lease_ttl_s: float
    ephemeral: bool = False
    owner_pid: int | None = None
    hostname: str | None = None
    registered_at: float = 0.0
    last_heartbeat_at: float = 0.0
    last_heartbeat_mono: float = 0.0
    expires_at_mono: float = 0.0
    conn_ids: set[int] = field(default_factory=set)


class DensorWorker:
    """In-memory GPU shard store and ATen kernel executor."""

    def __init__(
        self,
        name: str,
        device: torch.device,
        *,
        vram_budget: int | None = None,
        ram_budget: int | None = None,
        default_lease_ttl_s: float = 15.0,
        reap_interval_s: float = 0.5,
    ) -> None:
        """Initialize a worker shard store and launch its lease-reaper thread.

        Args:
            name: Human-readable worker identifier.
            device: Target PyTorch execution device (CUDA, MPS, or CPU).
            vram_budget: Optional Tier-0 VRAM cap in bytes before LRU eviction.
            ram_budget: Optional Tier-1 host RAM capacity advertised in telemetry.
            default_lease_ttl_s: Default controller session lease TTL in seconds.
            reap_interval_s: Background reaper polling interval in seconds.
        """
        self.name: str = name
        self.device: torch.device = device
        self.backend: str = device.type
        self.vram_budget: int | None = int(vram_budget) if (vram_budget is not None and int(vram_budget) > 0) else None
        self.ram_budget: int | None = int(ram_budget) if (ram_budget is not None and int(ram_budget) > 0) else None
        self.default_lease_ttl_s: float = max(0.05, float(default_lease_ttl_s))
        self.reap_interval_s: float = max(0.02, float(reap_interval_s))
        self.shards: dict[int, torch.Tensor] = {}
        self.shard_meta: dict[int, dict[str, Any]] = {}
        self.tier0_order: OrderedDict[int, int] = OrderedDict()
        self.tier1_shards: set[int] = set()
        self.sessions: dict[str, SessionLease] = {}
        self.reaped_sessions: int = 0
        self.reaped_shards: int = 0
        self.reaped_bytes: int = 0
        self.lock: threading.Lock = threading.Lock()
        self._conn_tls: threading.local = threading.local()
        self._stop_event: threading.Event = threading.Event()
        self._reaper_wakeup: threading.Event = threading.Event()
        self.tier0_to_tier1_bytes: int = 0
        self.tier1_to_tier0_bytes: int = 0
        self.evictions: int = 0
        self.promotions: int = 0
        device_name: str
        if self.backend == "cuda":
            device_name = torch.cuda.get_device_name(self.device)
        elif self.backend == "mps":
            device_name = _get_mac_chip_name()
        else:
            device_name = "CPU"
        self.device_name: str = device_name
        self._reaper_thread: threading.Thread = threading.Thread(
            target=self._reaper_loop,
            name=f"densor-reaper-{name}",
            daemon=True,
        )
        self._reaper_thread.start()

    def close(self) -> None:
        """Stop the background session-lease reaper thread."""
        self._stop_event.set()
        self._reaper_wakeup.set()
        if self._reaper_thread.is_alive() and threading.current_thread() is not self._reaper_thread:
            self._reaper_thread.join(timeout=1.0)

    def _current_conn_id(self) -> int | None:
        """Return the active connection ID bound to the current server thread.

        Returns:
            Numeric connection ID or ``None`` for direct in-process calls.
        """
        return getattr(self._conn_tls, "conn_id", None)

    def _register_or_refresh_session_locked(
        self,
        session_id: str,
        *,
        lease_ttl_s: float | None = None,
        ephemeral: bool | None = None,
        owner_pid: int | None = None,
        hostname: str | None = None,
        create_if_missing: bool = True,
    ) -> SessionLease | None:
        """Register a new controller session lease or refresh its expiration deadline.

        Args:
            session_id: Unique controller session identifier.
            lease_ttl_s: Optional lease TTL override in seconds.
            ephemeral: Optional flag enabling immediate reaping on TCP disconnect.
            owner_pid: Optional controller process ID.
            hostname: Optional controller host name.
            create_if_missing: When ``False``, return ``None`` if ``session_id``
                is not already registered.

        Returns:
            Active :class:`SessionLease` or ``None`` if missing and not created.
        """
        now_wall = time.time()
        now_mono = time.monotonic()
        conn_id = self._current_conn_id()
        lease = self.sessions.get(session_id)
        if lease is None:
            if not create_if_missing:
                return None
            ttl = self.default_lease_ttl_s if lease_ttl_s is None else max(0.05, float(lease_ttl_s))
            lease = SessionLease(
                session_id=session_id,
                lease_ttl_s=ttl,
                ephemeral=bool(ephemeral) if ephemeral is not None else False,
                owner_pid=int(owner_pid) if owner_pid is not None else None,
                hostname=str(hostname) if hostname is not None else None,
                registered_at=now_wall,
                last_heartbeat_at=now_wall,
                last_heartbeat_mono=now_mono,
                expires_at_mono=now_mono + ttl,
            )
            if conn_id is not None:
                lease.conn_ids.add(conn_id)
            self.sessions[session_id] = lease
            self._reaper_wakeup.set()
            return lease

        if lease_ttl_s is not None:
            lease.lease_ttl_s = max(0.05, float(lease_ttl_s))
        if ephemeral is not None:
            lease.ephemeral = bool(ephemeral)
        if owner_pid is not None:
            lease.owner_pid = int(owner_pid)
        if hostname is not None:
            lease.hostname = str(hostname)
        lease.last_heartbeat_at = now_wall
        lease.last_heartbeat_mono = now_mono
        lease.expires_at_mono = now_mono + lease.lease_ttl_s
        if conn_id is not None:
            lease.conn_ids.add(conn_id)
        self._reaper_wakeup.set()
        return lease

    @staticmethod
    def _nbytes(tensor: torch.Tensor) -> int:
        """Compute total byte footprint of a tensor shard.

        Args:
            tensor: PyTorch tensor shard.

        Returns:
            Number of occupied bytes.
        """
        return int(tensor.numel() * tensor.element_size())

    def _tier0_shard_bytes_locked(self) -> int:
        """Return sum of bytes across shards currently resident in Tier-0 VRAM.

        Returns:
            Total Tier-0 resident shard bytes.
        """
        return sum(
            self._nbytes(t)
            for sid, t in self.shards.items()
            if self._shard_tier(sid) != "tier1"
        )

    def _evict_to_tier1_locked(self, sid: int) -> None:
        """Spill a Tier-0 shard to Tier-1 host CPU memory.

        Args:
            sid: Shard identifier to evict.
        """
        t = self.shards[sid]
        nbytes = self._nbytes(t)
        cpu_t = t.detach().to("cpu")
        if self.backend == "cuda" and nbytes > 0:
            try:
                cpu_t = cpu_t.pin_memory()
            except Exception:
                pass
        elif self.backend == "cpu":
            cpu_t = cpu_t.clone()
        self.shards[sid] = cpu_t
        self.tier0_order.pop(sid, None)
        self.tier1_shards.add(sid)
        if sid in self.shard_meta:
            self.shard_meta[sid]["tier"] = "tier1"
        else:
            self._record_shard_meta(sid, cpu_t, tier="tier1")
        self.evictions += 1
        self.tier0_to_tier1_bytes += nbytes
        del t

    def _evict_for_budget_locked(self, need_bytes: int, protect: set[int]) -> int:
        """Evict LRU Tier-0 shards until ``need_bytes`` fits within ``vram_budget``.

        Args:
            need_bytes: Additional Tier-0 bytes required.
            protect: Set of shard IDs pinned for the current operation.

        Returns:
            Number of shards evicted to Tier-1.
        """
        if self.vram_budget is None:
            return 0
        evicted = 0
        used = self._tier0_shard_bytes_locked()
        while used + need_bytes > self.vram_budget:
            victim: int | None = None
            for cand_sid in self.tier0_order:
                if cand_sid not in protect and cand_sid in self.shards and cand_sid not in self.tier1_shards:
                    victim = cand_sid
                    break
            if victim is None:
                break
            victim_bytes = self._nbytes(self.shards[victim])
            self._evict_to_tier1_locked(victim)
            used = max(0, used - victim_bytes)
            evicted += 1
        if evicted > 0:
            self._empty_cache()
        return evicted

    def _ensure_in_tier0_locked(self, sid: int, protect: set[int]) -> tuple[torch.Tensor, int]:
        """Promote a shard from Tier-1 to Tier-0 if needed and refresh LRU order.

        Args:
            sid: Shard identifier to access.
            protect: Set of shard IDs pinned against eviction during promotion.

        Returns:
            Tuple of ``(tier0_tensor, evicted_count)``.
        """
        t = self.shards[sid]
        if sid not in self.tier1_shards:
            if sid in self.tier0_order:
                self.tier0_order.move_to_end(sid)
            return t, 0
        nbytes = self._nbytes(t)
        evicted = self._evict_for_budget_locked(nbytes, protect | {sid})
        dev = self._target_device(t.dtype)
        non_blocking = self.backend == "cuda" and dev.type == "cuda"
        if dev.type == "cpu" and self.backend == "cpu":
            dev_t = t.detach().clone()
        else:
            dev_t = t.to(device=dev, non_blocking=non_blocking)
        self.shards[sid] = dev_t
        self.tier1_shards.discard(sid)
        self.tier0_order[sid] = nbytes
        self.tier0_order.move_to_end(sid)
        if sid in self.shard_meta:
            self.shard_meta[sid]["tier"] = "tier0"
        else:
            self._record_shard_meta(sid, dev_t, tier="tier0")
        self.promotions += 1
        self.tier1_to_tier0_bytes += nbytes
        return dev_t, evicted

    def _store_shard_locked(
        self,
        sid: int,
        tensor: torch.Tensor,
        req: dict[str, Any] | None = None,
        *,
        src_sid: int | None = None,
        protect: set[int] | None = None,
    ) -> int:
        """Insert or replace a shard in Tier-0 while enforcing ``vram_budget``.

        Args:
            sid: Destination shard identifier.
            tensor: Materialized tensor shard.
            req: Optional originating RPC metadata dictionary.
            src_sid: Optional source shard ID whose metadata should be inherited.
            protect: Optional set of shard IDs protected from eviction.

        Returns:
            Number of shards evicted to make room for ``tensor``.
        """
        new_bytes = self._nbytes(tensor)
        old_bytes = self._nbytes(self.shards[sid]) if (sid in self.shards and sid not in self.tier1_shards) else 0
        delta_bytes = max(0, new_bytes - old_bytes)
        prot = (set(protect) if protect is not None else set()) | {sid}
        evicted = self._evict_for_budget_locked(delta_bytes, prot)
        self.shards[sid] = tensor
        self.tier1_shards.discard(sid)
        self.tier0_order[sid] = new_bytes
        self.tier0_order.move_to_end(sid)
        explicit_tier = req.get("tier") if req else None
        self._record_shard_meta(
            sid,
            tensor,
            req,
            src_sid=src_sid,
            tier=str(explicit_tier) if explicit_tier is not None else "tier0",
        )
        return evicted

    def _shard_tier(self, sid: int) -> str:
        """Determine the current memory tier label for ``sid``.

        Args:
            sid: Shard identifier.

        Returns:
            ``"tier1"`` or ``"tier0"``.
        """
        tier1_shards = getattr(self, "tier1_shards", None)
        if tier1_shards is not None and sid in tier1_shards:
            return "tier1"
        meta_tier = self.shard_meta.get(sid, {}).get("tier")
        if meta_tier:
            return str(meta_tier)
        return "tier0"

    def _infer_tier(self, tensor: torch.Tensor, req: dict[str, Any] | None = None) -> str:
        """Infer initial memory tier from request metadata or tensor placement.

        Args:
            tensor: Tensor stored on the worker.
            req: Optional RPC request metadata dictionary.

        Returns:
            Inferred tier string (``"tier0"`` or ``"tier1"``).
        """
        if req and req.get("tier") is not None:
            return str(req["tier"])
        if tensor.device.type in ("cuda", "mps"):
            return "tier0"
        if self.backend in ("cuda", "mps") and tensor.device.type == "cpu":
            return "tier1"
        return "tier0"

    def _record_shard_meta(
        self,
        sid: int,
        tensor: torch.Tensor,
        req: dict[str, Any] | None = None,
        *,
        src_sid: int | None = None,
        tier: str | None = None,
    ) -> None:
        """Store ownership, slice range, and tier metadata for shard ``sid``.

        Args:
            sid: Shard identifier.
            tensor: Stored shard tensor.
            req: Optional RPC request carrying ``storage_id``, ``session_id``, and range info.
            src_sid: Optional source shard ID to inherit metadata from.
            tier: Explicit tier override string.
        """
        req = req or {}
        src_meta = self.shard_meta.get(src_sid) if src_sid is not None else None
        prev_meta = self.shard_meta.get(sid)
        base_meta = src_meta or prev_meta or {}
        session_id = req.get("session_id", base_meta.get("session_id"))
        owner_pid = req.get("owner_pid", base_meta.get("owner_pid"))
        self.shard_meta[sid] = {
            "storage_id": req.get("storage_id", base_meta.get("storage_id")),
            "session_id": session_id,
            "owner_pid": owner_pid,
            "start": req.get("start", base_meta.get("start")),
            "end": req.get("end", base_meta.get("end")),
            "tier": tier if tier is not None else self._infer_tier(tensor, req),
            "created_at": base_meta.get("created_at") or time.time(),
        }
        if session_id:
            self._register_or_refresh_session_locked(
                str(session_id),
                owner_pid=int(owner_pid) if owner_pid is not None else None,
                create_if_missing=False,
            )

    def _list_shards_locked(self) -> list[dict[str, Any]]:
        """Build a sorted telemetry list of all shards currently held by this worker.

        Returns:
            List of per-shard metadata dictionaries.
        """
        rows: list[dict[str, Any]] = []
        for sid, tensor in sorted(self.shards.items()):
            meta = self.shard_meta.get(sid, {})
            nbytes = int(tensor.numel() * tensor.element_size())
            tier = meta.get("tier")
            if not tier:
                tier = self._shard_tier(sid)
                if tier == "tier0":
                    tier = self._infer_tier(tensor)
            rows.append(
                {
                    "shard_id": sid,
                    "storage_id": meta.get("storage_id"),
                    "shape": [int(d) for d in tensor.shape],
                    "dtype": dtype_to_name(tensor.dtype),
                    "nbytes": nbytes,
                    "device": str(tensor.device),
                    "tier": tier,
                    "session_id": meta.get("session_id"),
                    "owner_pid": meta.get("owner_pid"),
                    "start": meta.get("start"),
                    "end": meta.get("end"),
                    "created_at": meta.get("created_at"),
                }
            )
        return rows

    def _sessions_summary_locked(self) -> list[dict[str, Any]]:
        """Summarize active and untracked session leases and their shard usage.

        Returns:
            List of per-session summary dictionaries.
        """
        now_mono = time.monotonic()
        by_session: dict[str, dict[str, Any]] = {}
        for sess_id, lease in self.sessions.items():
            by_session[sess_id] = {
                "session_id": sess_id,
                "owner_pid": lease.owner_pid,
                "hostname": lease.hostname,
                "num_shards": 0,
                "bytes": 0,
                "lease_ttl_s": round(lease.lease_ttl_s, 3),
                "ephemeral": lease.ephemeral,
                "registered_at": lease.registered_at,
                "last_heartbeat_at": lease.last_heartbeat_at,
                "expires_in_s": round(max(0.0, lease.expires_at_mono - now_mono), 3),
                "status": "active",
            }
        for sid, tensor in self.shards.items():
            meta = self.shard_meta.get(sid, {})
            session_id = str(meta.get("session_id") or "untracked")
            entry: dict[str, Any] | None = by_session.get(session_id)
            if entry is None:
                new_entry: dict[str, Any] = {
                    "session_id": session_id,
                    "owner_pid": meta.get("owner_pid"),
                    "hostname": None,
                    "num_shards": 0,
                    "bytes": 0,
                    "lease_ttl_s": None,
                    "ephemeral": False,
                    "registered_at": None,
                    "last_heartbeat_at": None,
                    "expires_in_s": None,
                    "status": "untracked" if session_id == "untracked" else "active",
                }
                by_session[session_id] = new_entry
                entry = new_entry
            if entry["owner_pid"] is None and meta.get("owner_pid") is not None:
                entry["owner_pid"] = meta.get("owner_pid")
            entry["num_shards"] += 1
            entry["bytes"] += int(tensor.numel() * tensor.element_size())
        return list(by_session.values())

    def _release_gpu_memory_locked(self) -> None:
        """Run Python GC, synchronize, and flush backend driver allocator caches."""
        gc.collect()
        self._sync_device()
        self._empty_cache()
        self._sync_device()

    def _discard_tier1_locked(self, sid: int) -> None:
        """Remove ``sid`` from Tier-1 tracking structures.

        Args:
            sid: Shard identifier to discard.
        """
        tier1_shards = getattr(self, "tier1_shards", None)
        if tier1_shards is None:
            return
        if isinstance(tier1_shards, dict):
            tier1_shards.pop(sid, None)
        else:
            tier1_shards.discard(sid)

    def _free_session_shards_locked(
        self,
        session_ids: list[str],
        *,
        remove_sessions: bool = True,
    ) -> tuple[int, int]:
        """Free all shards owned by ``session_ids`` while holding ``self.lock``.

        Args:
            session_ids: List of session IDs whose shards should be freed.
            remove_sessions: Whether to also delete the session entries from ``self.sessions``.

        Returns:
            Tuple of ``(freed_shard_count, freed_bytes)``.
        """
        if not session_ids:
            return 0, 0
        target_set = set(session_ids)
        target_sids = [
            sid
            for sid in list(self.shards.keys())
            if self.shard_meta.get(sid, {}).get("session_id") is not None
            and str(self.shard_meta[sid]["session_id"]) in target_set
        ]
        freed_shards = 0
        freed_bytes = 0
        for sid in target_sids:
            t = self.shards.pop(sid, None)
            self.shard_meta.pop(sid, None)
            self.tier0_order.pop(sid, None)
            self._discard_tier1_locked(sid)
            if t is not None:
                freed_shards += 1
                freed_bytes += int(t.numel() * t.element_size())
                t = None
        if remove_sessions:
            for sess_id in session_ids:
                self.sessions.pop(sess_id, None)
        if freed_shards > 0:
            self._release_gpu_memory_locked()
        return freed_shards, freed_bytes

    def reap_expired_sessions(self, *, now_mono: float | None = None) -> dict[str, Any]:
        """Free all shards owned by sessions whose lease TTL has elapsed.

        Args:
            now_mono: Optional monotonic timestamp override used in tests.

        Returns:
            Dictionary containing ``reaped_sessions``, ``freed_shards``,
            ``freed_bytes``, and ``session_ids``.
        """
        check_mono = time.monotonic() if now_mono is None else float(now_mono)
        with self.lock:
            expired = [
                sess_id
                for sess_id, lease in list(self.sessions.items())
                if check_mono >= lease.expires_at_mono
            ]
            if not expired:
                return {"reaped_sessions": 0, "freed_shards": 0, "freed_bytes": 0, "session_ids": []}
            freed_shards, freed_bytes = self._free_session_shards_locked(expired, remove_sessions=True)
            self.reaped_sessions += len(expired)
            self.reaped_shards += freed_shards
            self.reaped_bytes += freed_bytes
        if freed_shards > 0:
            logger.info(
                "Worker %s reaped %d expired session(s): freed %d shard(s) (%d bytes)",
                self.name,
                len(expired),
                freed_shards,
                freed_bytes,
            )
        return {
            "reaped_sessions": len(expired),
            "freed_shards": freed_shards,
            "freed_bytes": freed_bytes,
            "session_ids": expired,
        }

    def on_connection_closed(self, conn_id: int) -> dict[str, Any]:
        """Drop a closed socket and immediately reap ephemeral sessions with no open connections.

        Args:
            conn_id: Numeric connection identifier assigned by ``_serve_client``.

        Returns:
            Dictionary containing ``reaped_sessions``, ``freed_shards``,
            ``freed_bytes``, and ``session_ids``.
        """
        with self.lock:
            to_reap: list[str] = []
            for sess_id, lease in list(self.sessions.items()):
                if conn_id in lease.conn_ids:
                    lease.conn_ids.discard(conn_id)
                    if lease.ephemeral and not lease.conn_ids:
                        to_reap.append(sess_id)
            if not to_reap:
                return {"reaped_sessions": 0, "freed_shards": 0, "freed_bytes": 0, "session_ids": []}
            freed_shards, freed_bytes = self._free_session_shards_locked(to_reap, remove_sessions=True)
            self.reaped_sessions += len(to_reap)
            self.reaped_shards += freed_shards
            self.reaped_bytes += freed_bytes
        if freed_shards > 0:
            logger.info(
                "Worker %s reaped %d ephemeral session(s) on disconnect: freed %d shard(s) (%d bytes)",
                self.name,
                len(to_reap),
                freed_shards,
                freed_bytes,
            )
        return {
            "reaped_sessions": len(to_reap),
            "freed_shards": freed_shards,
            "freed_bytes": freed_bytes,
            "session_ids": to_reap,
        }

    def _reaper_loop(self) -> None:
        """Periodically wake up and reap expired controller session leases."""
        while not self._stop_event.is_set():
            wait_s = self.reap_interval_s
            with self.lock:
                if self.sessions:
                    now_mono = time.monotonic()
                    min_rem = min(lease.expires_at_mono - now_mono for lease in self.sessions.values())
                    wait_s = min(self.reap_interval_s, max(0.01, min_rem))
            self._reaper_wakeup.wait(timeout=wait_s)
            self._reaper_wakeup.clear()
            if self._stop_event.is_set():
                break
            try:
                self.reap_expired_sessions()
            except Exception:
                pass

    def _target_device(self, dtype: torch.dtype) -> torch.device:
        """Select the storage device for ``dtype`` (falling back to CPU for MPS float64).

        Args:
            dtype: Tensor scalar dtype to store.

        Returns:
            Target :class:`torch.device`.
        """
        # Apple MPS does not support float64; fall back transparently to CPU for f64 shards.
        if self.backend == "mps" and dtype == torch.float64:
            return torch.device("cpu")
        return self.device

    def _sync_device(self) -> None:
        """Synchronize the worker's execution backend."""
        if self.backend == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.backend == "mps":
            torch.mps.synchronize()

    def _empty_cache(self) -> None:
        """Release cached allocator memory back to the GPU driver."""
        if self.backend == "cuda":
            torch.cuda.empty_cache()
        elif self.backend == "mps":
            torch.mps.empty_cache()

    def _info(self) -> dict[str, Any]:
        """Collect comprehensive memory, tiering, session, and OS telemetry.

        Returns:
            Dictionary returned in response to ``INFO`` RPCs.
        """
        with self.lock:
            num_shards = len(self.shards)
            shard_bytes = sum(t.numel() * t.element_size() for t in self.shards.values())
            tier1_used = sum(
                t.numel() * t.element_size()
                for sid, t in self.shards.items()
                if self._shard_tier(sid) == "tier1"
            )
            tier0_shard_bytes = sum(
                t.numel() * t.element_size()
                for sid, t in self.shards.items()
                if self._shard_tier(sid) != "tier1"
            )
            sessions = self._sessions_summary_locked()
            session_bytes = {s["session_id"]: int(s["bytes"]) for s in sessions}
            reaped_sessions = int(self.reaped_sessions)
            reaped_shards = int(self.reaped_shards)
            reaped_bytes = int(self.reaped_bytes)
            evictions = int(self.evictions)
            promotions = int(self.promotions)
            t0_to_t1 = int(self.tier0_to_tier1_bytes)
            t1_to_t0 = int(self.tier1_to_tier0_bytes)
            if self.backend == "cuda":
                free_b, total_b = torch.cuda.mem_get_info(self.device)
                torch_alloc = int(torch.cuda.memory_allocated(self.device))
                torch_res = int(torch.cuda.memory_reserved(self.device))
                used_vram = int(total_b - free_b)
                driver_vram = torch_res
            elif self.backend == "mps":
                total_b = int(torch.mps.recommended_max_memory())
                torch_alloc = int(torch.mps.current_allocated_memory())
                driver_vram = int(torch.mps.driver_allocated_memory())
                torch_res = driver_vram
                used_vram = max(torch_alloc, driver_vram)
            else:
                total_b = 8 * 1024 * 1024 * 1024
                torch_alloc = shard_bytes
                torch_res = shard_bytes
                driver_vram = shard_bytes
                used_vram = shard_bytes

        util_gpu = 0
        ioreg_in_use = 0
        ioreg_alloc = 0
        if self.backend == "cuda":
            smi = _query_nvidia_smi()
            if smi:
                used_vram = smi["smi_used_bytes"]
                total_b = smi["smi_total_bytes"]
                util_gpu = smi["util_gpu"]
        elif self.backend == "mps":
            io = _query_ioreg_gpu()
            ioreg_in_use = io.get("ioreg_in_use", 0)
            ioreg_alloc = io.get("ioreg_alloc", 0)
            util_gpu = io.get("util_gpu", 0)

        host_ram_used, host_ram_total = _query_host_ram()

        tier0_total = self.vram_budget if self.vram_budget is not None else total_b
        tier0_used = tier0_shard_bytes if self.vram_budget is not None else used_vram
        if self.vram_budget is not None:
            tier1_total = self.ram_budget if self.ram_budget is not None else host_ram_total
        else:
            tier1_total = self.ram_budget if self.ram_budget is not None else 0

        return {
            "ok": True,
            "name": self.name,
            "backend": self.backend,
            "device_name": self.device_name,
            "total_vram": total_b,
            "used_vram": used_vram,
            "tier0_total": tier0_total,
            "tier0_used": tier0_used,
            "tier0_shard_bytes": tier0_shard_bytes,
            "tier1_total": tier1_total,
            "tier1_used": tier1_used,
            "vram_budget": self.vram_budget,
            "evictions": evictions,
            "promotions": promotions,
            "tier0_to_tier1_bytes": t0_to_t1,
            "tier1_to_tier0_bytes": t1_to_t0,
            "tier1_dma_bytes": t0_to_t1 + t1_to_t0,
            "host_ram_total": host_ram_total,
            "host_ram_used": host_ram_used,
            "driver_vram": driver_vram,
            "torch_allocated": torch_alloc,
            "torch_reserved": torch_res,
            "shard_bytes": shard_bytes,
            "num_shards": num_shards,
            "session_count": len(sessions),
            "sessions": sessions,
            "session_bytes": session_bytes,
            "reaped_sessions": reaped_sessions,
            "reaped_shards": reaped_shards,
            "reaped_bytes": reaped_bytes,
            "util_gpu": util_gpu,
            "ioreg_in_use": ioreg_in_use,
            "ioreg_alloc": ioreg_alloc,
            "pid": os.getpid(),
        }

    def handle(self, req: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
        """Dispatch a single decoded RPC request and return response header and payload.

        Args:
            req: Parsed JSON command dictionary containing ``"cmd"`` and arguments.
            payload: Optional binary tensor payload accompanying ``req``.

        Returns:
            Tuple of ``(response_header_dict, response_payload_bytes)``.

        Raises:
            ValueError: If the command or any required argument is invalid.
        """
        cmd = req["cmd"]

        if cmd == "PING":
            return {"ok": True, "name": self.name, "backend": self.backend}, b""

        if cmd == "INFO":
            return self._info(), b""

        with self.lock:
            if cmd == "REGISTER_SESSION":
                session_id = str(req.get("session_id") or "").strip()
                if not session_id:
                    raise ValueError("REGISTER_SESSION requires a non-empty session_id")
                raw_ttl = req.get("lease_ttl_s")
                lease_ttl_s = self.default_lease_ttl_s if raw_ttl is None else float(raw_ttl)
                if lease_ttl_s <= 0:
                    raise ValueError(f"lease_ttl_s must be > 0, got {lease_ttl_s}")
                ephemeral = bool(req.get("ephemeral", False))
                owner_pid = req.get("owner_pid")
                hostname = req.get("hostname")
                lease = self._register_or_refresh_session_locked(
                    session_id,
                    lease_ttl_s=lease_ttl_s,
                    ephemeral=ephemeral,
                    owner_pid=int(owner_pid) if owner_pid is not None else None,
                    hostname=str(hostname) if hostname is not None else None,
                    create_if_missing=True,
                )
                assert lease is not None
                return {
                    "ok": True,
                    "session_id": lease.session_id,
                    "lease_ttl_s": lease.lease_ttl_s,
                    "ephemeral": lease.ephemeral,
                    "expires_in_s": round(max(0.0, lease.expires_at_mono - time.monotonic()), 3),
                }, b""

            if cmd == "HEARTBEAT":
                session_id = str(req.get("session_id") or "").strip()
                if not session_id:
                    raise ValueError("HEARTBEAT requires a non-empty session_id")
                raw_ttl = req.get("lease_ttl_s")
                lease_ttl_s = float(raw_ttl) if raw_ttl is not None else None
                if lease_ttl_s is not None and lease_ttl_s <= 0:
                    raise ValueError(f"lease_ttl_s must be > 0, got {lease_ttl_s}")
                raw_eph = req.get("ephemeral")
                ephemeral = bool(raw_eph) if raw_eph is not None else None
                owner_pid = req.get("owner_pid")
                hostname = req.get("hostname")
                lease = self._register_or_refresh_session_locked(
                    session_id,
                    lease_ttl_s=lease_ttl_s,
                    ephemeral=ephemeral,
                    owner_pid=int(owner_pid) if owner_pid is not None else None,
                    hostname=str(hostname) if hostname is not None else None,
                    create_if_missing=True,
                )
                assert lease is not None
                return {
                    "ok": True,
                    "session_id": lease.session_id,
                    "lease_ttl_s": lease.lease_ttl_s,
                    "ephemeral": lease.ephemeral,
                    "expires_in_s": round(max(0.0, lease.expires_at_mono - time.monotonic()), 3),
                }, b""

            if cmd == "UNREGISTER_SESSION":
                session_id = str(req.get("session_id") or "").strip()
                if not session_id:
                    raise ValueError("UNREGISTER_SESSION requires a non-empty session_id")
                freed_shards, freed_bytes = self._free_session_shards_locked([session_id], remove_sessions=True)
                return {
                    "ok": True,
                    "session_id": session_id,
                    "freed": freed_shards,
                    "freed_bytes": freed_bytes,
                    "remaining_shards": len(self.shards),
                }, b""

            if cmd == "LIST_SHARDS":
                return {
                    "ok": True,
                    "worker": self.name,
                    "backend": self.backend,
                    "pid": os.getpid(),
                    "shards": self._list_shards_locked(),
                    "sessions": self._sessions_summary_locked(),
                }, b""

            if cmd == "GC":
                freed = 0
                freed_bytes = 0
                target_ids: list[int] = []
                if "shard_ids" in req:
                    target_ids = [int(s) for s in req.get("shard_ids", [])]
                elif req.get("session_id") is not None:
                    sess_id = str(req["session_id"])
                    target_ids = [
                        sid
                        for sid in list(self.shards.keys())
                        if self.shard_meta.get(sid, {}).get("session_id") is not None
                        and str(self.shard_meta[sid]["session_id"]) == sess_id
                    ]
                    if bool(req.get("unregister", False)):
                        self.sessions.pop(sess_id, None)
                for sid in target_ids:
                    t = self.shards.pop(sid, None)
                    self.shard_meta.pop(sid, None)
                    self.tier0_order.pop(sid, None)
                    self._discard_tier1_locked(sid)
                    if t is not None:
                        freed += 1
                        freed_bytes += int(t.numel() * t.element_size())
                        t = None
                if bool(req.get("empty_cache", True)) or freed > 0:
                    self._release_gpu_memory_locked()
                return {
                    "ok": True,
                    "freed": freed,
                    "freed_bytes": freed_bytes,
                    "remaining_shards": len(self.shards),
                }, b""

            if cmd == "ALLOC_EMPTY":
                sid = int(req["shard_id"])
                shape = tuple(int(d) for d in req["shape"])
                dtype = name_to_dtype(req["dtype"])
                self.shards.pop(sid, None)
                self.tier0_order.pop(sid, None)
                self.tier1_shards.discard(sid)
                need_bytes = 1
                for d in shape:
                    need_bytes *= d
                need_bytes *= torch.empty((), dtype=dtype).element_size()
                evicted = self._evict_for_budget_locked(need_bytes, {sid})
                dev = self._target_device(dtype)
                tensor = torch.empty(shape, dtype=dtype, device=dev)
                evicted += self._store_shard_locked(sid, tensor, req, protect={sid})
                resp: dict[str, Any] = {"ok": True}
                if evicted > 0:
                    resp["evicted"] = evicted
                return resp, b""

            if cmd == "PUT":
                sid = int(req["shard_id"])
                shape = tuple(int(d) for d in req["shape"])
                dtype = name_to_dtype(req["dtype"])
                cpu_t = unpack_tensor(payload, shape, req["dtype"])
                self.shards.pop(sid, None)
                self.tier0_order.pop(sid, None)
                self.tier1_shards.discard(sid)
                evicted = self._evict_for_budget_locked(self._nbytes(cpu_t), {sid})
                dev = self._target_device(dtype)
                tensor = cpu_t.to(device=dev)
                evicted += self._store_shard_locked(sid, tensor, req, protect={sid})
                self._sync_device()
                resp = {"ok": True}
                if evicted > 0:
                    resp["evicted"] = evicted
                return resp, b""

            if cmd == "GET":
                sid = int(req["shard_id"])
                t = self.shards[sid]
                self._sync_device()
                raw = pack_tensor(t)
                return {
                    "ok": True,
                    "shape": list(t.shape),
                    "dtype": dtype_to_name(t.dtype),
                    "tier": self._shard_tier(sid),
                }, raw

            if cmd == "GET_SLICE":
                sid = int(req["shard_id"])
                t = self.shards[sid]
                if "ranges" in req:
                    sub = t
                    for dim_idx, spans in enumerate(req["ranges"]):
                        if not spans:
                            sub = sub.narrow(dim_idx, 0, 0)
                        elif len(spans) == 1:
                            start, length = int(spans[0][0]), int(spans[0][1])
                            sub = sub.narrow(dim_idx, start, length)
                        else:
                            parts = [sub.narrow(dim_idx, int(s), int(span_len)) for s, span_len in spans]
                            sub = torch.cat(parts, dim=dim_idx)
                elif "flat_offsets" in req:
                    offsets = [int(o) for o in req["flat_offsets"]]
                    view_dtype_name = req.get("view_dtype")
                    target_dtype = name_to_dtype(view_dtype_name) if view_dtype_name else t.dtype
                    if not offsets:
                        sub = torch.empty((0,), dtype=target_dtype)
                    elif t.is_contiguous():
                        flat = t.reshape(-1)
                        if target_dtype != t.dtype:
                            flat = flat.view(target_dtype)
                        idx = torch.tensor(offsets, dtype=torch.long, device=t.device)
                        sub = flat.index_select(0, idx)
                    elif target_dtype == t.dtype:
                        shape = tuple(t.shape)
                        vals = []
                        for off in offsets:
                            rem = off
                            coords: list[int] = []
                            for d in reversed(shape):
                                coords.append(rem % d)
                                rem //= d
                            coords.reverse()
                            elem = t[tuple(coords)] if coords else t
                            vals.append(elem.item())
                        sub = torch.tensor(vals, dtype=t.dtype)
                    else:
                        flat = t.contiguous().reshape(-1).view(target_dtype)
                        idx = torch.tensor(offsets, dtype=torch.long, device=t.device)
                        sub = flat.index_select(0, idx)
                else:
                    raise ValueError("GET_SLICE requires 'ranges' or 'flat_offsets'")

                return {
                    "ok": True,
                    "shape": list(sub.shape),
                    "dtype": dtype_to_name(sub.dtype),
                    "tier": self._shard_tier(sid),
                }, pack_tensor(sub)

            if cmd == "FREE":
                freed = 0
                freed_bytes = 0
                shard_ids = req.get("shard_ids", [])
                for sid in shard_ids:
                    sid_int = int(sid)
                    t = self.shards.pop(sid_int, None)
                    self.shard_meta.pop(sid_int, None)
                    self.tier0_order.pop(sid_int, None)
                    self._discard_tier1_locked(sid_int)
                    if t is not None:
                        freed += 1
                        freed_bytes += self._nbytes(t)
                        t = None
                if len(shard_ids) == 0 or req.get("empty_cache") or freed_bytes >= 1024 * 1024:
                    self._release_gpu_memory_locked()
                return {"ok": True, "freed": freed}, b""

            if cmd == "COPY_SHARD":
                src_id = int(req["src_id"])
                dst_id = int(req["dst_id"])
                src, evicted = self._ensure_in_tier0_locked(src_id, {src_id})
                out = src.clone()
                evicted += self._store_shard_locked(dst_id, out, req, src_sid=src_id, protect={src_id, dst_id})
                resp = {"ok": True}
                if evicted > 0:
                    resp["evicted"] = evicted
                return resp, b""

            if cmd == "INPLACE_INIT":
                sid = int(req["shard_id"])
                op = req["op"]
                t, evicted = self._ensure_in_tier0_locked(sid, {sid})
                if op == "zero_":
                    t.zero_()
                elif op == "fill_":
                    t.fill_(req["value"])
                elif op == "normal_":
                    t.normal_(mean=float(req.get("mean", 0.0)), std=float(req.get("std", 1.0)))
                elif op == "uniform_":
                    t.uniform_(float(req.get("a", 0.0)), float(req.get("b", 1.0)))
                else:
                    raise ValueError(f"Unknown INPLACE_INIT op: {op}")
                self._sync_device()
                resp = {"ok": True}
                if evicted > 0:
                    resp["evicted"] = evicted
                return resp, b""

            if cmd == "UNARY":
                in_id = int(req["in_id"])
                out_id = int(req["out_id"])
                op = req["op"]
                x, evicted = self._ensure_in_tier0_locked(in_id, {in_id})
                inplace = bool(req.get("inplace", False))

                if op == "relu":
                    out = x.relu_() if inplace else torch.relu(x)
                elif op == "neg":
                    out = x.neg_() if inplace else torch.neg(x)
                elif op == "abs":
                    out = x.abs_() if inplace else torch.abs(x)
                elif op == "exp":
                    out = x.exp_() if inplace else torch.exp(x)
                elif op == "log":
                    out = x.log_() if inplace else torch.log(x)
                elif op == "sin":
                    out = x.sin_() if inplace else torch.sin(x)
                elif op == "cos":
                    out = x.cos_() if inplace else torch.cos(x)
                elif op == "tanh":
                    out = x.tanh_() if inplace else torch.tanh(x)
                elif op == "sigmoid":
                    out = x.sigmoid_() if inplace else torch.sigmoid(x)
                elif op == "sqrt":
                    out = x.sqrt_() if inplace else torch.sqrt(x)
                elif op == "gelu":
                    out = torch.nn.functional.gelu(x, approximate=req.get("approximate", "none"))
                elif op == "silu":
                    out = torch.nn.functional.silu(x)
                elif op == "mul_scalar":
                    out = x.mul_(req["scalar"]) if inplace else x * req["scalar"]
                elif op == "add_scalar":
                    out = x.add_(req["scalar"], alpha=req.get("alpha", 1)) if inplace else x + req["scalar"] * req.get("alpha", 1)
                elif op == "sub_scalar":
                    out = x.sub_(req["scalar"], alpha=req.get("alpha", 1)) if inplace else x - req["scalar"] * req.get("alpha", 1)
                elif op == "div_scalar":
                    out = x.div_(req["scalar"]) if inplace else x / req["scalar"]
                elif op == "pow_scalar":
                    out = torch.pow(x, req["scalar"])
                elif op == "clamp":
                    out = torch.clamp(x, min=req.get("min"), max=req.get("max"))
                elif op == "cast":
                    target_dt = name_to_dtype(req["dtype"])
                    out = x.to(dtype=target_dt, device=self._target_device(target_dt))
                else:
                    raise ValueError(f"Unknown UNARY op: {op}")

                evicted += self._store_shard_locked(out_id, out, req, src_sid=in_id, protect={in_id, out_id})
                resp = {
                    "ok": True,
                    "shape": list(out.shape),
                    "dtype": dtype_to_name(out.dtype),
                }
                if evicted > 0:
                    resp["evicted"] = evicted
                return resp, b""

            if cmd == "BINARY":
                a_id = int(req["a_id"])
                b_id = req.get("b_id")
                out_id = int(req["out_id"])
                op = req["op"]
                inplace = bool(req.get("inplace", False))
                protect = {a_id} | ({int(b_id)} if b_id is not None else set())
                a, evicted = self._ensure_in_tier0_locked(a_id, protect)
                if b_id is not None:
                    b, b_evicted = self._ensure_in_tier0_locked(int(b_id), protect)
                    evicted += b_evicted
                    # Re-check `a` in case promoting `b` ever evicted `a` (cannot happen since `a_id` is in `protect`)
                    a = self.shards[a_id]
                else:
                    b_cpu = unpack_tensor(payload, req["b_shape"], req["b_dtype"])
                    b = b_cpu.to(device=a.device)

                if a.device != b.device:
                    b = b.to(a.device)

                alpha = req.get("alpha", 1)
                if op == "add":
                    out = a.add_(b, alpha=alpha) if inplace else torch.add(a, b, alpha=alpha)
                elif op == "sub":
                    out = a.sub_(b, alpha=alpha) if inplace else torch.sub(a, b, alpha=alpha)
                elif op == "mul":
                    out = a.mul_(b) if inplace else torch.mul(a, b)
                elif op == "div":
                    out = a.div_(b) if inplace else torch.div(a, b)
                elif op == "threshold_backward":
                    out = torch.ops.aten.threshold_backward.default(a, b, req.get("threshold", 0))
                else:
                    raise ValueError(f"Unknown BINARY op: {op}")

                evicted += self._store_shard_locked(out_id, out, req, src_sid=a_id, protect=protect | {out_id})
                resp = {
                    "ok": True,
                    "shape": list(out.shape),
                    "dtype": dtype_to_name(out.dtype),
                }
                if evicted > 0:
                    resp["evicted"] = evicted
                return resp, b""

            if cmd == "REDUCE":
                in_id = int(req["in_id"])
                op = req["op"]
                dim = req.get("dim")
                keepdim = bool(req.get("keepdim", False))
                x, evicted = self._ensure_in_tier0_locked(in_id, {in_id})
                if op == "sum":
                    out_dtype = name_to_dtype(req["dtype"]) if req.get("dtype") else None
                    x_sum = x.detach().to("cpu") if (x.device.type == "mps" and out_dtype == torch.float64) else x
                    if dim is None:
                        out = torch.sum(x_sum, dtype=out_dtype)
                    else:
                        out = torch.sum(x_sum, dim=dim, keepdim=keepdim, dtype=out_dtype)
                elif op == "amax":
                    out = torch.amax(x, dim=dim, keepdim=keepdim) if dim is not None else torch.amax(x)
                elif op == "amin":
                    out = torch.amin(x, dim=dim, keepdim=keepdim) if dim is not None else torch.amin(x)
                else:
                    raise ValueError(f"Unknown REDUCE op: {op}")
                self._sync_device()
                resp = {
                    "ok": True,
                    "shape": list(out.shape),
                    "dtype": dtype_to_name(out.dtype),
                }
                if evicted > 0:
                    resp["evicted"] = evicted
                return resp, pack_tensor(out)

            if cmd == "MM":
                a_id = int(req["a_id"])
                out_id = int(req["out_id"])
                op = req.get("op", "mm")
                a, evicted = self._ensure_in_tier0_locked(a_id, {a_id})
                b_nbytes = int(req["b_nbytes"])
                b_raw = payload[:b_nbytes]
                b = unpack_tensor(b_raw, req["b_shape"], req["b_dtype"]).to(device=a.device)
                if op == "mm":
                    out = torch.mm(a, b)
                elif op == "addmm":
                    bias_raw = payload[b_nbytes:]
                    bias = unpack_tensor(bias_raw, req["bias_shape"], req["bias_dtype"]).to(device=a.device)
                    beta = req.get("beta", 1)
                    alpha = req.get("alpha", 1)
                    out = torch.addmm(bias, a, b, beta=beta, alpha=alpha)
                else:
                    raise ValueError(f"Unknown MM op: {op}")
                evicted += self._store_shard_locked(out_id, out, req, src_sid=a_id, protect={a_id, out_id})
                resp = {
                    "ok": True,
                    "shape": list(out.shape),
                    "dtype": dtype_to_name(out.dtype),
                }
                if evicted > 0:
                    resp["evicted"] = evicted
                return resp, b""

            if cmd == "SYNC":
                self._sync_device()
                return {"ok": True}, b""

            raise ValueError(f"Unknown RPC command: {cmd}")


def _serve_client(conn: socket.socket, worker: DensorWorker) -> None:
    """Serve framed RPC requests for a single accepted TCP client connection.

    Args:
        conn: Accepted client TCP socket.
        worker: Target :class:`DensorWorker` instance handling requests.
    """
    conn_id = next(_CONN_COUNTER)
    worker._conn_tls.conn_id = conn_id
    try:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        while True:
            req, payload = recv_frame(conn)
            try:
                resp, resp_payload = worker.handle(req, payload)
            except Exception as exc:
                resp = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
                resp_payload = b""
            send_frame(conn, resp, resp_payload)
    except (EOFError, ConnectionResetError, BrokenPipeError, OSError):
        pass
    finally:
        try:
            worker.on_connection_closed(conn_id)
        except Exception:
            pass
        worker._conn_tls.conn_id = None
        try:
            conn.close()
        except OSError:
            pass


app = typer.Typer(
    name="densor-worker",
    help="Densor heterogeneous GPU worker.",
    add_completion=False,
    rich_markup_mode=None,
    context_settings={"help_option_names": ["-h", "--help"]},
)


@app.command(help="Start the Densor heterogeneous GPU worker TCP daemon.")
def run_worker(
    host: Annotated[str, typer.Option("--host", help="Bind address for the worker TCP server.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="TCP port to listen on.")] = 7701,
    device: Annotated[str, typer.Option("--device", help="Execution device (auto, cpu, mps, cuda:0).")] = "auto",
    name: Annotated[
        str | None,
        typer.Option("--name", help="Human-readable worker name (defaults to local hostname)."),
    ] = None,
    vram_budget: Annotated[
        str | None,
        typer.Option(
            "--vram-budget",
            help="Optional Tier-0 VRAM byte budget before LRU eviction to Tier-1 CPU RAM (e.g. 128MiB).",
        ),
    ] = None,
    ram_budget: Annotated[
        str | None,
        typer.Option(
            "--ram-budget",
            help="Optional Tier-1 host RAM byte budget advertised in worker telemetry (e.g. 48GiB).",
        ),
    ] = None,
    default_lease_ttl: Annotated[
        float,
        typer.Option(
            "--default-lease-ttl",
            envvar="DENSOR_LEASE_TTL_S",
            help="Default controller session lease TTL in seconds before reaping orphaned shards.",
        ),
    ] = 15.0,
    reap_interval: Annotated[
        float,
        typer.Option(
            "--reap-interval",
            envvar="DENSOR_REAP_INTERVAL_S",
            help="Worker background reaper check interval in seconds.",
        ),
    ] = 0.5,
    log_level: Annotated[
        str,
        typer.Option(
            "--log-level",
            envvar="DENSOR_LOG_LEVEL",
            help="Logging level (DEBUG, INFO, WARNING, ERROR).",
        ),
    ] = "INFO",
) -> None:
    """Start the Densor worker TCP daemon and serve incoming controller RPCs.

    Args:
        host: Bind address for the worker TCP listener.
        port: TCP port to listen on.
        device: Requested device specification (``auto``, ``cpu``, ``mps``, or ``cuda:0``).
        name: Worker display name; defaults to ``socket.gethostname()`` when omitted.
        vram_budget: Optional Tier-0 VRAM cap string (for example ``"128MiB"``).
        ram_budget: Optional Tier-1 RAM cap string (for example ``"48GiB"``).
        default_lease_ttl: Default controller session lease TTL in seconds.
        reap_interval: Background session-reaper polling interval in seconds.
        log_level: Logging severity level name.
    """
    configure_logging(level=log_level)

    resolved_name = name if name is not None else socket.gethostname()
    selected_device = _select_device(device)
    parsed_vram_budget = parse_byte_size(vram_budget) if vram_budget is not None else None
    parsed_ram_budget = parse_byte_size(ram_budget) if ram_budget is not None else None
    worker = DensorWorker(
        name=resolved_name,
        device=selected_device,
        vram_budget=parsed_vram_budget,
        ram_budget=parsed_ram_budget,
        default_lease_ttl_s=default_lease_ttl,
        reap_interval_s=reap_interval,
    )

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(64)

    logger.info(
        "Worker %s (%s: %s) listening on %s:%d (lease_ttl=%.1fs)",
        worker.name,
        worker.device,
        worker.device_name,
        host,
        port,
        worker.default_lease_ttl_s,
    )

    try:
        while True:
            conn, _ = srv.accept()
            t = threading.Thread(target=_serve_client, args=(conn, worker), daemon=True)
            t.start()
    except KeyboardInterrupt:
        logger.info("Worker %s shutting down on interrupt", worker.name)
    finally:
        worker.close()
        srv.close()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m densor.worker``.

    Args:
        argv: Optional sequence of CLI arguments. Uses ``sys.argv[1:]`` when ``None``.

    Returns:
        Process exit code (``0`` on clean exit, non-zero on CLI parse or runtime error).
    """
    return run_typer_cli(app, argv=argv, prog_name="densor-worker")


if __name__ == "__main__":
    raise SystemExit(main())
