"""Distributed PrivateUse1 runtime, shard registry, and ATen dispatcher for densor."""

from __future__ import annotations

import gc
import itertools
import json
import os
import socket
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .client import CallSite, ClusterClient, capture_call_site, is_debug_enabled
from .formatting import compute_corner_plan
from .protocol import dtype_to_name, name_to_dtype, normalize_dtype, pack_tensor, unpack_tensor


def _is_async_enabled() -> bool:
    """Return ``True`` when ``DENSOR_ASYNC`` enables FIFO RPC pipelining.

    Returns:
        ``True`` if ``DENSOR_ASYNC`` is set to a truthy string.
    """
    val = os.environ.get("DENSOR_ASYNC", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _resolve_lease_ttl_s(explicit: float | None = None) -> float:
    """Resolve the session lease TTL in seconds from argument or environment.

    Args:
        explicit: Optional explicit lease TTL in seconds.

    Returns:
        Clamped lease TTL in seconds (at least ``0.05``).
    """
    if explicit is not None:
        val = float(explicit)
    else:
        raw = os.environ.get("DENSOR_LEASE_TTL_S", "").strip()
        val = float(raw) if raw else 15.0
    return max(0.05, val)


def _resolve_heartbeat_interval_s(lease_ttl_s: float, explicit: float | None = None) -> float:
    """Resolve the background lease heartbeat interval in seconds.

    Args:
        lease_ttl_s: Active session lease TTL in seconds.
        explicit: Optional explicit heartbeat interval override.

    Returns:
        Clamped heartbeat interval in seconds (at least ``0.02``).
    """
    if explicit is not None:
        val = float(explicit)
    else:
        raw = os.environ.get("DENSOR_HEARTBEAT_INTERVAL_S", "").strip()
        val = float(raw) if raw else min(3.0, max(0.05, lease_ttl_s / 3.0))
    return max(0.02, val)


def _resolve_ephemeral_session(explicit: bool | None = None) -> bool:
    """Resolve whether disconnect reaping is enabled for the runtime session.

    Args:
        explicit: Optional explicit boolean override.

    Returns:
        ``True`` if ephemeral TCP-disconnect reaping should be enabled.
    """
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("DENSOR_EPHEMERAL_SESSION", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


@dataclass
class ShardSpec:
    """Metadata describing a single worker slice of a sharded densor storage."""

    worker_idx: int
    shard_id: int
    start: int
    end: int
    tier: str = "tier0"


@dataclass
class StorageEntry:
    """Registry record tracking a logical densor storage and its worker shards."""

    storage_id: int
    base_shape: tuple[int, ...]
    dtype_name: str
    shards: list[ShardSpec]
    nbytes: int
    placement: str = "Single"
    session_id: str = ""
    created_at: float = 0.0


def _num_elements(shape: tuple[int, ...]) -> int:
    """Compute the total element count for a tensor shape tuple.

    Args:
        shape: Tensor dimension sizes.

    Returns:
        Product of all dimensions in ``shape``.
    """
    n = 1
    for d in shape:
        n *= d
    return n


def _dtype_nbytes(dtype_name: str) -> int:
    """Return the element byte size for a wire dtype name.

    Args:
        dtype_name: Canonical wire dtype string.

    Returns:
        Element size in bytes.
    """
    return torch.empty((), dtype=name_to_dtype(dtype_name)).element_size()


def _normalize_dims(dim: list[int] | tuple[int, ...] | int | None, ndim: int) -> list[int] | None:
    """Normalize negative reduction dimension indices against ``ndim``.

    Args:
        dim: Single dimension, sequence of dimensions, or ``None``.
        ndim: Tensor rank.

    Returns:
        List of non-negative dimension indices, or ``None`` if ``dim is None``.
    """
    if dim is None:
        return None
    if isinstance(dim, int):
        dims = [dim]
    else:
        dims = list(dim)
    return [(d % ndim) if ndim > 0 else d for d in dims]


def discover_endpoints() -> list[dict[str, Any]]:
    """Discover worker endpoints from ``DENSOR_WORKERS`` or ``~/.densor/cluster.json``.

    Returns:
        List of ``{"name", "host", "port"}`` worker endpoint dictionaries.
    """
    env_val = os.environ.get("DENSOR_WORKERS", "").strip()
    if env_val:
        if env_val.startswith("["):
            data = json.loads(env_val)
            return [{"name": e.get("name", f"{e['host']}:{e['port']}"), "host": e["host"], "port": int(e["port"])} for e in data]
        endpoints: list[dict[str, Any]] = []
        for item in env_val.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" in item:
                name, hostport = item.split("=", 1)
            else:
                name, hostport = item, item
            host, port_str = hostport.rsplit(":", 1)
            endpoints.append({"name": name.strip(), "host": host.strip(), "port": int(port_str)})
        if endpoints:
            return endpoints

    cfg_path = Path(os.environ.get("DENSOR_CLUSTER_FILE", str(Path.home() / ".densor" / "cluster.json")))
    if cfg_path.exists():
        raw = json.loads(cfg_path.read_text())
        workers = raw["workers"] if isinstance(raw, dict) else raw
        if workers:
            return [
                {"name": w.get("name", f"{w['host']}:{w['port']}"), "host": w["host"], "port": int(w["port"])}
                for w in workers
            ]

    return [{"name": "local-worker", "host": "127.0.0.1", "port": 7701}]


def _resolve_cpu_op(op_name: str, overload_name: str) -> Any:
    """Resolve a PyTorch ATen ``OpOverload`` packet on CPU from its schema name.

    Args:
        op_name: Qualified operator name (such as ``"aten::add"``).
        overload_name: Overload suffix (or empty/``"default"``).

    Returns:
        Callable ``torch._ops.OpOverload`` object.
    """
    if "::" in op_name:
        ns, fn = op_name.split("::", 1)
    else:
        ns, fn = "aten", op_name
    ns_obj = getattr(torch.ops, ns)
    packet = getattr(ns_obj, fn)
    ov = overload_name or "default"
    return getattr(packet, ov)


def _is_densor(obj: Any) -> bool:
    """Return whether ``obj`` is a tensor residing on the ``densor`` device.

    Args:
        obj: Arbitrary Python object.

    Returns:
        ``True`` if ``obj`` is a ``torch.Tensor`` on ``densor``.
    """
    return isinstance(obj, torch.Tensor) and obj.device.type == "densor"


def _map_nested(obj: Any, fn: Any) -> Any:
    """Recursively transform ``torch.Tensor`` leaves inside tuples/lists using ``fn``.

    Args:
        obj: Input value or nested tuple/list structure.
        fn: Transformation function applied to tensor leaves.

    Returns:
        Transformed structure matching the container types of ``obj``.
    """
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if isinstance(obj, tuple):
        return tuple(_map_nested(x, fn) for x in obj)
    if isinstance(obj, list):
        return [_map_nested(x, fn) for x in obj]
    return obj


def _collect_written_pairs(
    orig_val: Any,
    cpu_val: Any,
    pairs: list[tuple[torch.Tensor, torch.Tensor]],
) -> None:
    """Collect ``(densor_tensor, cpu_tensor)`` pairs recursively across list/tuple args.

    Args:
        orig_val: Original ATen argument containing potential densor tensors.
        cpu_val: Corresponding gathered CPU argument structure.
        pairs: Accumulator list receiving matched ``(densor, cpu)`` tensor pairs.
    """
    if _is_densor(orig_val) and isinstance(cpu_val, torch.Tensor):
        pairs.append((orig_val, cpu_val))
    elif isinstance(orig_val, (list, tuple)) and isinstance(cpu_val, (list, tuple)):
        for orig_item, cpu_item in zip(orig_val, cpu_val, strict=True):
            _collect_written_pairs(orig_item, cpu_item, pairs)


def _summarize_tensor_meta(obj: Any, *, max_items: int = 4) -> tuple[list[str], str | None]:
    """Safely extract tensor shape strings and primary dtype without triggering ATen dispatch.

    Args:
        obj: Nested ATen argument or return value.
        max_items: Maximum number of tensor shape summaries to collect.

    Returns:
        Tuple of ``(shape_tags, primary_dtype_name)``.
    """
    shapes: list[str] = []
    primary_dtype: str | None = None

    def _visit(val: Any) -> None:
        """Traverse nested containers and append shape/device tags.

        Args:
            val: Current element or nested container.
        """
        nonlocal primary_dtype
        if len(shapes) >= max_items:
            return
        if isinstance(val, torch.Tensor):
            if primary_dtype is None:
                try:
                    primary_dtype = dtype_to_name(val.dtype)
                except Exception:
                    primary_dtype = str(val.dtype).replace("torch.", "")
            dev_tag = val.device.type
            dims = ",".join(str(int(d)) for d in val.shape)
            shapes.append(f"[{dims}]@{dev_tag}")
        elif isinstance(val, (list, tuple)):
            for item in val:
                _visit(item)
                if len(shapes) >= max_items:
                    break

    _visit(obj)
    return shapes, primary_dtype


def _find_shard_for_row(shards: list[ShardSpec], row: int) -> ShardSpec:
    """Locate the shard owning dim-0 index ``row``.

    Args:
        shards: Ordered list of :class:`ShardSpec` slices.
        row: Global row index along dimension 0.

    Returns:
        Matching :class:`ShardSpec` (falling back to the last shard).
    """
    for sh in shards:
        if sh.start <= row < sh.end:
            return sh
    return shards[-1]


class DensorRuntime:
    """Manages distributed storage shards, GC sweeping, and ATen execution."""

    def __init__(self) -> None:
        """Initialize the global Densor runtime state, locks, and telemetry buffers."""
        self._lock: threading.RLock = threading.RLock()
        self._storages: dict[int, StorageEntry] = {}
        self._shard_counter: itertools.count[int] = itertools.count(1)
        self._cluster: ClusterClient | None = None
        self._endpoints: list[dict[str, Any]] | None = None
        self._current_device: int = 0
        self._closed: bool = False
        self._sweeper_started: bool = False
        self._sweeper_wakeup: threading.Event = threading.Event()
        self._c_mod: Any = None
        self.session_id: str = f"ctrl-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.lease_ttl_s: float = _resolve_lease_ttl_s()
        self.heartbeat_interval_s: float = _resolve_heartbeat_interval_s(self.lease_ttl_s)
        self.ephemeral: bool = _resolve_ephemeral_session()
        self._started_at: float = time.time()
        self._last_heartbeat_mono: float = time.monotonic()
        self._last_heartbeat_at: float | None = None
        self._hostname: str = socket.gethostname()
        self._op_lock: threading.Lock = threading.Lock()
        self._op_history: deque[dict[str, Any]] = deque(maxlen=500)
        self._op_seq: itertools.count[int] = itertools.count(1)
        self._op_stats: dict[str, int] = {
            "total": 0,
            "native": 0,
            "cpu_fallback": 0,
            "wire_bytes_total": 0,
            "evictions_total": 0,
        }
        self._profiler_lock: threading.Lock = threading.Lock()
        self._profilers: list[Any] = []
        self._tls: threading.local = threading.local()

    def bind_c_module(self, c_mod: Any) -> None:
        """Attach the compiled ``densor._C`` PyBind11 extension module.

        Args:
            c_mod: Imported ``densor._C`` module object.
        """
        self._c_mod = c_mod

    def register_profiler(self, profiler: Any) -> None:
        """Register an active :class:`DensorProfiler` to receive op and RPC events.

        Args:
            profiler: Profiler instance entering its context block.
        """
        with self._profiler_lock:
            self._profilers.append(profiler)

    def unregister_profiler(self, profiler: Any) -> None:
        """Unregister a :class:`DensorProfiler` upon context exit.

        Args:
            profiler: Profiler instance leaving its context block.
        """
        with self._profiler_lock:
            self._profilers = [p for p in self._profilers if p is not profiler]

    def _active_profilers(self) -> list[Any]:
        """Return a snapshot list of currently registered profilers.

        Returns:
            List of active profiler objects.
        """
        with self._profiler_lock:
            return list(self._profilers)

    def _on_rpc_complete(
        self,
        worker_name: str,
        cmd: str,
        tx_bytes: int,
        rx_bytes: int,
        resp: dict[str, Any],
    ) -> None:
        """Forward completed RPC metrics to all active profilers.

        Args:
            worker_name: Target worker name.
            cmd: RPC command name.
            tx_bytes: Request payload byte count.
            rx_bytes: Response payload byte count.
            resp: Parsed worker response dictionary.
        """
        for prof in self._active_profilers():
            prof.record_rpc(worker_name, cmd, tx_bytes, rx_bytes, resp)

    def _snapshot_tier_stats(self) -> dict[str, dict[str, int]]:
        """Poll per-worker Tier-0/Tier-1 DMA counters across the connected cluster.

        Returns:
            Mapping from worker name to cumulative eviction and promotion counters.
        """
        if self._cluster is None:
            return {}
        infos = self._cluster.info()
        out: dict[str, dict[str, int]] = {}
        for info in infos:
            name = str(info.get("name", info.get("endpoint", "worker")))
            out[name] = {
                "tier0_to_tier1_bytes": int(info.get("tier0_to_tier1_bytes", info.get("dma_evict_bytes", 0))),
                "tier1_to_tier0_bytes": int(info.get("tier1_to_tier0_bytes", info.get("dma_promote_bytes", 0))),
                "evictions": int(info.get("evictions", 0)),
                "promotions": int(info.get("promotions", 0)),
                "tier1_used": int(info.get("tier1_used", 0)),
            }
        return out

    def _dispatch_rpc(
        self,
        items: list[tuple[int, dict[str, Any], bytes]],
        *,
        fire_and_forget: bool = False,
        op_name: str | None = None,
        call_site: CallSite | None = None,
    ) -> list[tuple[dict[str, Any], bytes]]:
        """Dispatch targeted worker RPCs either synchronously or via async enqueue.

        Args:
            items: List of ``(worker_idx, req_dict, payload_bytes)`` tuples.
            fire_and_forget: Enqueue asynchronously when ``DENSOR_ASYNC=1`` if ``True``.
            op_name: Optional ATen op name override for error attribution.
            call_site: Optional originating Python call site override.

        Returns:
            List of ``(resp, payload)`` pairs when synchronous, or ``[]`` when queued.
        """
        cluster = self._get_cluster()
        resolved_op = op_name if op_name is not None else getattr(self._tls, "current_op", None)
        resolved_site = call_site if call_site is not None else getattr(self._tls, "current_call_site", None)
        if fire_and_forget and _is_async_enabled():
            cluster.enqueue_rpc(items, op_name=resolved_op, call_site=resolved_site)
            return []
        return cluster.call_rpc(items, op_name=resolved_op, call_site=resolved_site)

    def connect(
        self,
        endpoints: list[dict[str, Any]] | None = None,
        *,
        lease_ttl_s: float | None = None,
        heartbeat_interval_s: float | None = None,
        ephemeral: bool | None = None,
    ) -> ClusterClient:
        """Connect to worker endpoints, register session lease, and start the GC sweeper.

        Args:
            endpoints: Optional explicit list of ``{"name", "host", "port"}`` dicts.
            lease_ttl_s: Optional session lease TTL in seconds.
            heartbeat_interval_s: Optional background heartbeat interval in seconds.
            ephemeral: Optional flag enabling immediate disconnect reaping.

        Returns:
            Active :class:`ClusterClient` bound to the runtime.
        """
        with self._lock:
            self._closed = False
            if endpoints is not None or lease_ttl_s is not None or self._cluster is None:
                self.lease_ttl_s = _resolve_lease_ttl_s(
                    lease_ttl_s if lease_ttl_s is not None else (self.lease_ttl_s if self._cluster is not None else None)
                )
            if endpoints is not None or lease_ttl_s is not None or heartbeat_interval_s is not None or self._cluster is None:
                self.heartbeat_interval_s = _resolve_heartbeat_interval_s(
                    self.lease_ttl_s,
                    heartbeat_interval_s,
                )
            if endpoints is not None or ephemeral is not None or self._cluster is None:
                self.ephemeral = _resolve_ephemeral_session(
                    ephemeral if ephemeral is not None else (self.ephemeral if self._cluster is not None else None)
                )

            owner_pid = os.getpid()
            if endpoints is not None:
                if self._cluster is not None:
                    self._storages.clear()
                    if self._c_mod is not None:
                        self._c_mod.drain_freed_storage_ids()
                    self._cluster.unregister_session()
                    self._cluster.close()
                self._endpoints = endpoints
                self._cluster = ClusterClient(
                    endpoints,
                    rpc_observer=self._on_rpc_complete,
                    session_id=self.session_id,
                    lease_ttl_s=self.lease_ttl_s,
                    ephemeral=self.ephemeral,
                    owner_pid=owner_pid,
                    hostname=self._hostname,
                )
            elif self._cluster is None:
                self._endpoints = discover_endpoints()
                self._cluster = ClusterClient(
                    self._endpoints,
                    rpc_observer=self._on_rpc_complete,
                    session_id=self.session_id,
                    lease_ttl_s=self.lease_ttl_s,
                    ephemeral=self.ephemeral,
                    owner_pid=owner_pid,
                    hostname=self._hostname,
                )
            elif lease_ttl_s is not None or heartbeat_interval_s is not None or ephemeral is not None:
                self._cluster.lease_ttl_s = self.lease_ttl_s
                self._cluster.ephemeral = self.ephemeral
                for w in self._cluster.workers:
                    w.lease_ttl_s = self.lease_ttl_s
                    w.ephemeral = self.ephemeral
                self._cluster.register_session(best_effort=True)

            self._last_heartbeat_mono = time.monotonic()
            self._last_heartbeat_at = time.time()
            self._sweeper_wakeup.set()

            if not self._sweeper_started:
                self._sweeper_started = True
                t = threading.Thread(target=self._gc_sweeper_loop, name="densor-gc", daemon=True)
                t.start()
            return self._cluster

    def _get_cluster(self) -> ClusterClient:
        """Return the active :class:`ClusterClient`, connecting automatically if needed.

        Returns:
            Connected :class:`ClusterClient` instance.
        """
        if self._cluster is None:
            return self.connect()
        return self._cluster

    def send_heartbeat(self) -> int:
        """Send a session lease heartbeat to all connected workers.

        Returns:
            Number of workers acknowledging the heartbeat.
        """
        cluster = self._cluster
        if self._closed or cluster is None:
            return 0
        acked = cluster.heartbeat()
        if acked > 0:
            self._last_heartbeat_at = time.time()
        return acked

    def _gc_sweeper_loop(self) -> None:
        """Background daemon loop draining freed C++ storage IDs and sending heartbeats."""
        while not self._closed:
            self._sweeper_wakeup.wait(timeout=0.05)
            self._sweeper_wakeup.clear()
            if self._closed:
                break
            try:
                self.sweep_freed()
            except Exception:
                pass
            try:
                if self._cluster is not None:
                    now_mono = time.monotonic()
                    if (now_mono - self._last_heartbeat_mono) >= self.heartbeat_interval_s:
                        self._last_heartbeat_mono = now_mono
                        self.send_heartbeat()
            except Exception:
                pass

    def sweep_freed(self) -> int:
        """Drain freed storage IDs from C++ and enqueue worker ``FREE`` RPCs.

        Returns:
            Total number of worker shards scheduled for freeing.
        """
        if self._closed or self._c_mod is None or self._cluster is None:
            return 0
        freed_ids = self._c_mod.drain_freed_storage_ids()
        if not freed_ids:
            return 0

        by_worker: dict[int, list[int]] = {}
        with self._lock:
            for sid in freed_ids:
                entry = self._storages.pop(int(sid), None)
                if entry is None:
                    continue
                for sh in entry.shards:
                    by_worker.setdefault(sh.worker_idx, []).append(sh.shard_id)

        if not by_worker:
            return 0

        cluster = self._get_cluster()
        n_workers = len(cluster.workers)
        items = [
            (w_idx, {"cmd": "FREE", "shard_ids": shard_ids}, b"")
            for w_idx, shard_ids in by_worker.items()
            if 0 <= w_idx < n_workers
        ]
        if not items:
            return 0
        self._dispatch_rpc(items, fire_and_forget=True, op_name="densor::gc_free")
        return sum(len(req["shard_ids"]) for _, req, _ in items)

    def shutdown(self) -> None:
        """Flush pending frees, stop the background sweeper, and close worker connections."""
        try:
            self.sweep_freed()
        except Exception:
            pass
        self._closed = True
        self._sweeper_wakeup.set()
        try:
            if self._cluster is not None:
                self._cluster.unregister_session()
                self._cluster.close()
        except Exception:
            pass

    def _plan_shards(self, shape: tuple[int, ...]) -> list[ShardSpec]:
        """Partition a tensor shape along dimension 0 across available workers.

        Args:
            shape: Logical tensor shape dimensions.

        Returns:
            List of :class:`ShardSpec` descriptors assigned to workers.
        """
        cluster = self._get_cluster()
        n_workers = len(cluster.workers)
        if len(shape) >= 1 and shape[0] >= n_workers and n_workers > 1:
            total = int(shape[0])
            base = total // n_workers
            rem = total % n_workers
            shards: list[ShardSpec] = []
            cursor = 0
            for w_idx in range(n_workers):
                length = base + (1 if w_idx < rem else 0)
                shards.append(
                    ShardSpec(
                        worker_idx=w_idx,
                        shard_id=next(self._shard_counter),
                        start=cursor,
                        end=cursor + length,
                    )
                )
                cursor += length
            return shards

        return [
            ShardSpec(
                worker_idx=0,
                shard_id=next(self._shard_counter),
                start=0,
                end=int(shape[0]) if len(shape) >= 1 else 0,
            )
        ]

    def _register_entry(self, storage_id: int, shape: tuple[int, ...], dtype_name: str, shards: list[ShardSpec]) -> StorageEntry:
        """Register or replace a :class:`StorageEntry`, freeing any previous shards.

        Args:
            storage_id: Unique C++ ``DensorStorageMeta`` identifier.
            shape: Base tensor shape.
            dtype_name: Wire dtype name string.
            shards: Planned list of worker shards.

        Returns:
            Registered :class:`StorageEntry` record.
        """
        nbytes = _num_elements(shape) * _dtype_nbytes(dtype_name)
        placement = "Shard(dim=0)" if len(shards) > 1 else "Single"
        entry = StorageEntry(
            storage_id=storage_id,
            base_shape=shape,
            dtype_name=dtype_name,
            shards=shards,
            nbytes=nbytes,
            placement=placement,
            session_id=self.session_id,
            created_at=time.time(),
        )
        old_entry: StorageEntry | None = None
        with self._lock:
            old_entry = self._storages.get(storage_id)
            self._storages[storage_id] = entry

        if old_entry is not None and old_entry.shards:
            by_worker: dict[int, list[int]] = {}
            for sh in old_entry.shards:
                by_worker.setdefault(sh.worker_idx, []).append(sh.shard_id)
            items = [
                (w_idx, {"cmd": "FREE", "shard_ids": sids}, b"")
                for w_idx, sids in by_worker.items()
            ]
            self._dispatch_rpc(items, fire_and_forget=True, op_name="densor::rebind_free")

        return entry

    def _shard_shape(self, base_shape: tuple[int, ...], shard: ShardSpec) -> tuple[int, ...]:
        """Compute the local tensor shape for a single worker shard.

        Args:
            base_shape: Full logical storage shape.
            shard: Target :class:`ShardSpec`.

        Returns:
            Shard-local shape tuple.
        """
        if len(base_shape) == 0:
            return ()
        return (shard.end - shard.start,) + base_shape[1:]

    def _wire_bytes_snapshot(self) -> tuple[int, int]:
        """Snapshot cumulative ``(tx_bytes, rx_bytes)`` from the active cluster client.

        Returns:
            Tuple of transmitted and received byte totals.
        """
        cluster = self._cluster
        if cluster is None:
            return 0, 0
        return cluster.wire_bytes_total()

    def _evictions_snapshot(self) -> int:
        """Snapshot cumulative client-observed worker eviction count.

        Returns:
            Sum of ``evictions_observed`` across connected workers.
        """
        cluster = self._cluster
        if cluster is None:
            return 0
        return sum(w.evictions_observed for w in cluster.workers)

    def _record_op(
        self,
        *,
        op_name: str,
        overload_name: str,
        path: str,
        t0: float,
        tx0: int,
        rx0: int,
        ev0: int,
        input_shapes: list[str],
        output_shape: list[str],
        dtype_name: str | None,
        error: str | None = None,
    ) -> None:
        """Append a completed ATen operation record to the dashboard ring buffer.

        Args:
            op_name: Base ATen operation name.
            overload_name: Overload name string.
            path: Execution path (``"native"`` or ``"cpu_fallback"``).
            t0: Monotonic start timestamp from ``time.perf_counter()``.
            tx0: Baseline transmitted bytes before the op.
            rx0: Baseline received bytes before the op.
            ev0: Baseline observed eviction count before the op.
            input_shapes: Summarized input tensor shape/device strings.
            output_shape: Summarized output tensor shape/device strings.
            dtype_name: Primary wire dtype name if known.
            error: Optional formatted error string when the op raised.
        """
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        tx1, rx1 = self._wire_bytes_snapshot()
        ev1 = self._evictions_snapshot()
        tx_delta = max(0, tx1 - tx0)
        rx_delta = max(0, rx1 - rx0)
        wire_delta = tx_delta + rx_delta
        ev_delta = max(0, ev1 - ev0)
        full_op = f"{op_name}.{overload_name}" if overload_name and overload_name != "default" else op_name
        entry = {
            "seq": next(self._op_seq),
            "timestamp": time.time(),
            "op": op_name,
            "overload": overload_name or "default",
            "full_op": full_op,
            "path": path,
            "latency_ms": latency_ms,
            "wire_bytes": wire_delta,
            "tx_bytes": tx_delta,
            "rx_bytes": rx_delta,
            "evictions": ev_delta,
            "input_shapes": input_shapes,
            "output_shape": output_shape,
            "dtype": dtype_name,
            "session_id": self.session_id,
            "error": error,
        }
        with self._op_lock:
            self._op_history.append(entry)
            self._op_stats["total"] += 1
            if path == "native":
                self._op_stats["native"] += 1
            else:
                self._op_stats["cpu_fallback"] += 1
            self._op_stats["wire_bytes_total"] += wire_delta
            self._op_stats["evictions_total"] += ev_delta

    def on_alloc(self, storage_id: int, shape: list[int], dtype_name: str) -> None:
        """Handle C++ PrivateUse1 tensor allocation callbacks by provisioning shards.

        Args:
            storage_id: Unique storage identifier assigned by ``csrc/densor_backend.cpp``.
            shape: Requested tensor shape dimensions.
            dtype_name: Requested wire dtype name.
        """
        t0 = time.perf_counter()
        tx0, rx0 = self._wire_bytes_snapshot()
        ev0 = self._evictions_snapshot()
        err: str | None = None
        shape_t = tuple(int(d) for d in shape)
        try:
            self.sweep_freed()
            shards = self._plan_shards(shape_t)
            self._register_entry(int(storage_id), shape_t, dtype_name, shards)

            call_site = getattr(self._tls, "current_call_site", None)
            if call_site is None and is_debug_enabled():
                call_site = capture_call_site()

            owner_pid = os.getpid()
            items = []
            for sh in shards:
                sh_shape = list(self._shard_shape(shape_t, sh))
                items.append(
                    (
                        sh.worker_idx,
                        {
                            "cmd": "ALLOC_EMPTY",
                            "shard_id": sh.shard_id,
                            "shape": sh_shape,
                            "dtype": dtype_name,
                            "storage_id": int(storage_id),
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": sh.start,
                            "end": sh.end,
                        },
                        b"",
                    )
                )
            self._dispatch_rpc(items, fire_and_forget=True, op_name="aten::empty", call_site=call_site)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            dims = ",".join(str(d) for d in shape_t)
            self._record_op(
                op_name="densor::alloc",
                overload_name="default",
                path="native",
                t0=t0,
                tx0=tx0,
                rx0=rx0,
                ev0=ev0,
                input_shapes=[],
                output_shape=[f"[{dims}]@densor"],
                dtype_name=dtype_name,
                error=err,
            )

    def _get_entry(self, t: torch.Tensor) -> StorageEntry:
        """Look up the :class:`StorageEntry` backing densor tensor ``t``.

        Args:
            t: Densor tensor to resolve.

        Returns:
            Registered :class:`StorageEntry`.

        Raises:
            KeyError: If ``t``'s storage ID is unknown to this runtime.
        """
        sid = int(self._c_mod.storage_id(t))
        with self._lock:
            entry = self._storages.get(sid)
        if entry is None:
            raise KeyError(f"Unknown densor storage_id={sid}")
        return entry

    def _is_base_view(self, t: torch.Tensor, entry: StorageEntry) -> bool:
        """Return whether ``t`` is an un-strided, full-storage view of ``entry``.

        Args:
            t: Densor tensor to inspect.
            entry: Backing :class:`StorageEntry`.

        Returns:
            ``True`` when ``t`` matches ``entry``'s shape, offset 0, contiguity, and dtype.
        """
        return bool(
            tuple(t.shape) == entry.base_shape
            and int(t.storage_offset()) == 0
            and t.is_contiguous()
            and dtype_to_name(t.dtype) == entry.dtype_name
        )

    def _gather_base_cpu(self, entry: StorageEntry) -> torch.Tensor:
        """Fetch all shards of ``entry`` from workers and concatenate on CPU.

        Args:
            entry: Storage entry to gather.

        Returns:
            Contiguous CPU tensor containing the full storage contents.
        """
        items = [
            (sh.worker_idx, {"cmd": "GET", "shard_id": sh.shard_id}, b"")
            for sh in entry.shards
        ]
        results = self._dispatch_rpc(items, fire_and_forget=False)
        for sh, (resp, _) in zip(entry.shards, results, strict=True):
            if "tier" in resp:
                sh.tier = str(resp["tier"])
        if len(results) == 1:
            resp, raw = results[0]
            return unpack_tensor(raw, resp["shape"], resp["dtype"])
        parts = [unpack_tensor(raw, resp["shape"], resp["dtype"]) for resp, raw in results]
        return torch.cat(parts, dim=0)

    def _gather_corner_cpu(
        self,
        t: torch.Tensor,
        edgeitems: int,
    ) -> tuple[torch.Tensor | None, Any, StorageEntry, dict[int, str]]:
        """Fetch only edge/corner elements of ``t`` for fast ``print()`` formatting.

        Args:
            t: Target densor tensor.
            edgeitems: Requested number of edge items per summarized axis.

        Returns:
            Tuple of ``(corner_cpu_tensor_or_none, corner_plan, entry, fetched_tiers)``.
        """
        entry = self._get_entry(t)
        plan = compute_corner_plan(tuple(t.shape), edgeitems)
        if plan.summary_only:
            return None, plan, entry, {}

        if self._is_base_view(t, entry):
            if len(t.shape) == 0:
                return self._gather_base_cpu(entry), plan, entry, {sh.shard_id: sh.tier for sh in entry.shards}
            dim0_spans = plan.dim_spans[0]
            tail_ranges = [[list(sp) for sp in spans] for spans in plan.dim_spans[1:]]
            items: list[tuple[int, dict[str, Any], bytes]] = []
            touched_shards: list[ShardSpec] = []
            for sh in entry.shards:
                local_spans: list[list[int]] = []
                for g_start, g_len in dim0_spans:
                    g_end = g_start + g_len
                    ov_start = max(g_start, sh.start)
                    ov_end = min(g_end, sh.end)
                    if ov_end > ov_start:
                        local_spans.append([ov_start - sh.start, ov_end - ov_start])
                if local_spans:
                    touched_shards.append(sh)
                    items.append(
                        (
                            sh.worker_idx,
                            {
                                "cmd": "GET_SLICE",
                                "shard_id": sh.shard_id,
                                "ranges": [local_spans] + tail_ranges,
                            },
                            b"",
                        )
                    )
            results = self._dispatch_rpc(items, fire_and_forget=False, op_name="densor::print_slice")
            fetched_tiers: dict[int, str] = {}
            parts: list[torch.Tensor] = []
            for sh, (resp, raw) in zip(touched_shards, results, strict=True):
                tier = str(resp.get("tier", sh.tier))
                sh.tier = tier
                fetched_tiers[sh.shard_id] = tier
                parts.append(unpack_tensor(raw, resp["shape"], resp["dtype"]))
            corner = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            return corner, plan, entry, fetched_tiers

        # General strided / transposed / sliced view: fetch exact corner flat offsets per shard
        dim_indices = [
            [idx for start, length in spans for idx in range(start, start + length)]
            for spans in plan.dim_spans
        ]
        strides = tuple(int(s) for s in t.stride())
        base_off = int(t.storage_offset())
        t_elem_size = t.element_size()
        base_elem_size = _dtype_nbytes(entry.dtype_name)
        same_dtype = dtype_to_name(t.dtype) == entry.dtype_name
        row_elems = _num_elements(entry.base_shape[1:]) if len(entry.base_shape) > 1 else 1

        by_shard: dict[int, tuple[ShardSpec, list[int], dict[int, int]]] = {}
        ordered_refs: list[tuple[int, int]] = []
        can_use_flat = True
        for coords in itertools.product(*dim_indices):
            storage_off = base_off + sum(c * s for c, s in zip(coords, strides, strict=True))
            if same_dtype:
                global_row = 0 if len(entry.base_shape) == 0 else storage_off // row_elems
                target_sh = _find_shard_for_row(entry.shards, global_row)
                local_off = storage_off if len(entry.base_shape) == 0 else storage_off - target_sh.start * row_elems
            else:
                byte_off = storage_off * t_elem_size
                row_bytes = row_elems * base_elem_size
                global_row = 0 if len(entry.base_shape) == 0 else byte_off // row_bytes
                target_sh = _find_shard_for_row(entry.shards, global_row)
                local_byte_off = byte_off if len(entry.base_shape) == 0 else byte_off - target_sh.start * row_bytes
                if local_byte_off < 0 or local_byte_off % t_elem_size != 0:
                    can_use_flat = False
                    break
                local_off = local_byte_off // t_elem_size

            bucket = by_shard.get(target_sh.shard_id)
            if bucket is None:
                bucket = (target_sh, [], {})
                by_shard[target_sh.shard_id] = bucket
            _, unique_offs, off_to_idx = bucket
            if local_off not in off_to_idx:
                off_to_idx[local_off] = len(unique_offs)
                unique_offs.append(local_off)
            ordered_refs.append((target_sh.shard_id, off_to_idx[local_off]))

        if not can_use_flat:
            cpu_val = self._gather_cpu_tensor(t)
            sub = cpu_val
            for d, spans in enumerate(plan.dim_spans):
                if len(spans) == 1:
                    sub = sub.narrow(d, spans[0][0], spans[0][1])
                else:
                    sub = torch.cat([sub.narrow(d, s, span_len) for s, span_len in spans], dim=d)
            return sub, plan, entry, {sh.shard_id: sh.tier for sh in entry.shards}

        shard_list = list(by_shard.values())
        items = []
        for sh, unique_offs, _ in shard_list:
            req: dict[str, Any] = {
                "cmd": "GET_SLICE",
                "shard_id": sh.shard_id,
                "flat_offsets": unique_offs,
            }
            if not same_dtype:
                req["view_dtype"] = dtype_to_name(t.dtype)
            items.append((sh.worker_idx, req, b""))

        results = self._dispatch_rpc(items, fire_and_forget=False, op_name="densor::print_slice")
        fetched_tiers = {}
        shard_vecs: dict[int, list[Any]] = {}
        for (sh, _, _), (resp, raw) in zip(shard_list, results, strict=True):
            tier = str(resp.get("tier", sh.tier))
            sh.tier = tier
            fetched_tiers[sh.shard_id] = tier
            vec = unpack_tensor(raw, resp["shape"], resp["dtype"])
            shard_vecs[sh.shard_id] = vec.tolist()

        flat_vals = [shard_vecs[sid][pos] for sid, pos in ordered_refs]
        corner = torch.tensor(flat_vals, dtype=t.dtype).reshape(plan.corner_shape)
        return corner, plan, entry, fetched_tiers

    def _gather_cpu_tensor(self, t: torch.Tensor) -> torch.Tensor:
        """Gather a densor tensor (including strided/cast views) onto controller CPU.

        Args:
            t: Densor tensor or view to materialize on CPU.

        Returns:
            CPU tensor matching ``t``'s shape, strides, and dtype.
        """
        entry = self._get_entry(t)
        base_cpu = self._gather_base_cpu(entry)
        if self._is_base_view(t, entry):
            return base_cpu
        # View may interpret raw storage with matching or reinterpreted dtype
        dt = t.dtype
        if dtype_to_name(dt) != entry.dtype_name:
            base_cpu = base_cpu.view(dt)
        return base_cpu.as_strided(tuple(t.size()), tuple(t.stride()), int(t.storage_offset()))

    def _scatter_base_cpu(self, entry: StorageEntry, cpu_tensor: torch.Tensor) -> None:
        """Upload slices of a contiguous CPU tensor to all shards of ``entry``.

        Args:
            entry: Destination :class:`StorageEntry`.
            cpu_tensor: Source CPU tensor matching ``entry.base_shape``.
        """
        src = cpu_tensor.detach().to("cpu").contiguous()
        owner_pid = os.getpid()
        if len(entry.shards) == 1:
            sh = entry.shards[0]
            raw = pack_tensor(src)
            self._dispatch_rpc(
                [
                    (
                        sh.worker_idx,
                        {
                            "cmd": "PUT",
                            "shard_id": sh.shard_id,
                            "shape": list(src.shape),
                            "dtype": dtype_to_name(src.dtype),
                            "storage_id": entry.storage_id,
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": sh.start,
                            "end": sh.end,
                        },
                        raw,
                    )
                ],
                fire_and_forget=False,
            )
            return

        items = []
        for sh in entry.shards:
            sl = src[sh.start : sh.end]
            raw = pack_tensor(sl)
            items.append(
                (
                    sh.worker_idx,
                    {
                        "cmd": "PUT",
                        "shard_id": sh.shard_id,
                        "shape": list(sl.shape),
                        "dtype": dtype_to_name(sl.dtype),
                        "storage_id": entry.storage_id,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": sh.start,
                        "end": sh.end,
                    },
                    raw,
                )
            )
        self._dispatch_rpc(items, fire_and_forget=False)

    def _wrap_shards(self, shape: tuple[int, ...], dtype: torch.dtype, shards: list[ShardSpec]) -> torch.Tensor:
        """Create a Python densor tensor bound to existing worker ``shards``.

        Args:
            shape: Logical tensor shape.
            dtype: Tensor scalar dtype.
            shards: Worker shard descriptors backing the new tensor.

        Returns:
            Newly created ``densor`` tensor.
        """
        t = self._c_mod.make_empty_unmaterialized(list(shape), dtype)
        sid = int(self._c_mod.storage_id(t))
        self._register_entry(sid, shape, dtype_to_name(dtype), shards)
        return t

    def _wrap_cpu_tensor(self, cpu_tensor: torch.Tensor) -> torch.Tensor:
        """Allocate shards for a CPU tensor and scatter its contents to workers.

        Args:
            cpu_tensor: Source CPU tensor to upload.

        Returns:
            Newly provisioned ``densor`` tensor.
        """
        src = cpu_tensor.detach().to("cpu").contiguous()
        shape_t = tuple(int(d) for d in src.shape)
        shards = self._plan_shards(shape_t)
        t = self._wrap_shards(shape_t, src.dtype, shards)
        entry = self._get_entry(t)
        self._scatter_base_cpu(entry, src)
        return t

    def _make_matching_shards(self, ref_entry: StorageEntry) -> list[ShardSpec]:
        """Create fresh shard IDs mirroring the worker partitioning of ``ref_entry``.

        Args:
            ref_entry: Reference :class:`StorageEntry` whose row split is copied.

        Returns:
            List of new :class:`ShardSpec` objects with unique shard IDs.
        """
        return [
            ShardSpec(
                worker_idx=sh.worker_idx,
                shard_id=next(self._shard_counter),
                start=sh.start,
                end=sh.end,
            )
            for sh in ref_entry.shards
        ]

    def _shards_match_split(self, a_shards: list[ShardSpec], b_shards: list[ShardSpec]) -> bool:
        """Return whether two shard plans cover identical worker indices and row ranges.

        Args:
            a_shards: First shard plan.
            b_shards: Second shard plan.

        Returns:
            ``True`` if every shard pair matches in worker index and ``[start, end)``.
        """
        return len(a_shards) == len(b_shards) and all(
            sa.worker_idx == sb.worker_idx and sa.start == sb.start and sa.end == sb.end
            for sa, sb in zip(a_shards, b_shards, strict=True)
        )

    def _rebind_if_resized(self, t: torch.Tensor, entry: StorageEntry) -> StorageEntry:
        """Sync ``StorageEntry`` metadata/shards when C++ ``densor_resize_`` grew a contiguous base tensor.

        Args:
            t: Densor tensor that may have been resized in C++.
            entry: Existing :class:`StorageEntry` for ``t``.

        Returns:
            Updated or original :class:`StorageEntry`.
        """
        if (
            t.storage_offset() == 0
            and t.is_contiguous()
            and tuple(t.shape) != entry.base_shape
            and (t.numel() * t.element_size() > entry.nbytes or _num_elements(entry.base_shape) == 0)
        ):
            shape_t = tuple(int(d) for d in t.shape)
            new_shards = self._plan_shards(shape_t)
            return self._register_entry(entry.storage_id, shape_t, dtype_to_name(t.dtype), new_shards)
        return entry

    def _resolve_out_shards(
        self,
        ref_entry: StorageEntry,
        out: torch.Tensor,
        expected_shape: tuple[int, ...],
        expected_dtype: torch.dtype,
    ) -> list[ShardSpec] | None:
        """Validate and optionally resize an ``out=`` tensor for native shard execution.

        Args:
            ref_entry: Reference input storage entry whose shard split must match.
            out: Caller-supplied ``out=`` tensor.
            expected_shape: Required output tensor shape.
            expected_dtype: Required output tensor dtype.

        Returns:
            Matching output :class:`ShardSpec` list, or ``None`` to fall back to CPU.
        """
        if not _is_densor(out) or out.dtype != expected_dtype:
            return None
        out_entry = self._rebind_if_resized(out, self._get_entry(out))
        if tuple(out.shape) != expected_shape:
            if not self._is_base_view(out, out_entry):
                return None
            out.resize_(list(expected_shape))
            new_shards = self._plan_shards(expected_shape)
            out_entry = self._register_entry(
                out_entry.storage_id,
                expected_shape,
                dtype_to_name(out.dtype),
                new_shards,
            )
        if not self._is_base_view(out, out_entry):
            return None
        if not self._shards_match_split(ref_entry.shards, out_entry.shards):
            return None
        return out_entry.shards

    # ---------- Native distributed ATen handlers ----------

    def _handle_copy_from(self, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        """Execute ``aten::_copy_from`` across CPU and densor tensors.

        Args:
            src: Source tensor (CPU or densor).
            dst: Destination tensor (CPU or densor).

        Returns:
            Destination tensor ``dst``.
        """
        src_is_d = _is_densor(src)
        dst_is_d = _is_densor(dst)

        if src_is_d and not dst_is_d:
            cpu_val = self._gather_cpu_tensor(src)
            dst.copy_(cpu_val)
            return dst

        if not src_is_d and dst_is_d:
            dst_entry = self._rebind_if_resized(dst, self._get_entry(dst))
            src_cpu = src.detach().to("cpu")
            if self._is_base_view(dst, dst_entry):
                self._scatter_base_cpu(dst_entry, src_cpu.to(dtype=dst.dtype))
            else:
                base_cpu = self._gather_base_cpu(dst_entry)
                base_cpu.as_strided(tuple(dst.size()), tuple(dst.stride()), int(dst.storage_offset())).copy_(src_cpu)
                self._scatter_base_cpu(dst_entry, base_cpu)
            return dst

        if src_is_d and dst_is_d:
            src_entry = self._get_entry(src)
            dst_entry = self._rebind_if_resized(dst, self._get_entry(dst))
            if (
                self._is_base_view(src, src_entry)
                and self._is_base_view(dst, dst_entry)
                and src_entry.base_shape == dst_entry.base_shape
                and src_entry.dtype_name == dst_entry.dtype_name
                and len(src_entry.shards) == len(dst_entry.shards)
                and all(
                    a.worker_idx == b.worker_idx and a.start == b.start and a.end == b.end
                    for a, b in zip(src_entry.shards, dst_entry.shards, strict=True)
                )
            ):
                owner_pid = os.getpid()
                items = [
                    (
                        s_sh.worker_idx,
                        {
                            "cmd": "COPY_SHARD",
                            "src_id": s_sh.shard_id,
                            "dst_id": d_sh.shard_id,
                            "storage_id": dst_entry.storage_id,
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": d_sh.start,
                            "end": d_sh.end,
                        },
                        b"",
                    )
                    for s_sh, d_sh in zip(src_entry.shards, dst_entry.shards, strict=True)
                ]
                self._dispatch_rpc(items, fire_and_forget=True)
                return dst

            src_cpu = self._gather_cpu_tensor(src)
            if self._is_base_view(dst, dst_entry):
                self._scatter_base_cpu(dst_entry, src_cpu.to(dtype=dst.dtype))
            else:
                base_cpu = self._gather_base_cpu(dst_entry)
                base_cpu.as_strided(tuple(dst.size()), tuple(dst.stride()), int(dst.storage_offset())).copy_(src_cpu)
                self._scatter_base_cpu(dst_entry, base_cpu)
            return dst

        dst.copy_(src)
        return dst

    def _handle_to_copy(self, args: tuple[Any, ...]) -> torch.Tensor | None:
        """Execute ``aten::_to_copy`` natively for device transfers and base casts.

        Args:
            args: Boxed argument tuple matching ``aten::_to_copy``.

        Returns:
            Converted tensor, or ``None`` if CPU fallback is needed.
        """
        self_t, dtype, _layout, device, _pin_memory, _non_blocking, _mem_fmt = args
        target_dev = device if device is not None else self_t.device
        target_dt = normalize_dtype(dtype) if dtype is not None else self_t.dtype

        if target_dev.type != "densor":
            cpu_val = self._gather_cpu_tensor(self_t)
            return cpu_val.to(dtype=target_dt, device=target_dev)

        entry = self._get_entry(self_t)
        if self._is_base_view(self_t, entry):
            out_shards = self._make_matching_shards(entry)
            dt_name = dtype_to_name(target_dt)
            owner_pid = os.getpid()
            items = [
                (
                    in_sh.worker_idx,
                    {
                        "cmd": "UNARY",
                        "in_id": in_sh.shard_id,
                        "out_id": out_sh.shard_id,
                        "op": "cast",
                        "dtype": dt_name,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": out_sh.start,
                        "end": out_sh.end,
                    },
                    b"",
                )
                for in_sh, out_sh in zip(entry.shards, out_shards, strict=True)
            ]
            self._dispatch_rpc(items, fire_and_forget=True)
            return self._wrap_shards(entry.base_shape, target_dt, out_shards)
        return None

    def _handle_inplace_init(self, t: torch.Tensor, op: str, **kwargs: Any) -> torch.Tensor | None:
        """Execute an in-place initialization op (``zero_``, ``fill_``, etc.) on shards.

        Args:
            t: Target densor tensor.
            op: Worker ``INPLACE_INIT`` operation name.
            **kwargs: Extra parameters forwarded in the worker RPC payload.

        Returns:
            Modified tensor ``t``, or ``None`` if ``t`` is a non-base view.
        """
        entry = self._get_entry(t)
        if not self._is_base_view(t, entry):
            return None
        items = [
            (
                sh.worker_idx,
                {"cmd": "INPLACE_INIT", "shard_id": sh.shard_id, "op": op, **kwargs},
                b"",
            )
            for sh in entry.shards
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        return t

    def _handle_unary(
        self,
        t: torch.Tensor,
        op: str,
        inplace: bool = False,
        out: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | None:
        """Execute a distributed elementwise unary or scalar-argument op on shards.

        Args:
            t: Input densor tensor.
            op: Worker ``UNARY`` operation name.
            inplace: Modify ``t`` in place when ``True``.
            out: Optional destination ``out=`` tensor.
            **kwargs: Additional scalar/keyword parameters for the op.

        Returns:
            Output densor tensor, or ``None`` when preconditions require CPU fallback.
        """
        entry = self._get_entry(t)
        if not self._is_base_view(t, entry):
            return None
        if op in {"exp", "log", "sin", "cos", "tanh", "sigmoid", "sqrt", "gelu", "silu", "div_scalar"} and not t.is_floating_point():
            return None
        if op == "neg" and t.dtype == torch.bool:
            return None
        if op in {"add_scalar", "sub_scalar", "mul_scalar", "pow_scalar"}:
            scalar = kwargs["scalar"]
            if torch.result_type(t, scalar) != t.dtype:
                return None
            if "alpha" in kwargs and torch.result_type(t, kwargs["alpha"]) != t.dtype:
                return None
            if op == "pow_scalar" and t.dtype == torch.int64 and isinstance(scalar, int) and scalar < 0:
                return None
        if op == "clamp" and not t.is_floating_point():
            if isinstance(kwargs.get("min"), float) or isinstance(kwargs.get("max"), float):
                return None
        if inplace:
            out_shards = entry.shards
        elif out is not None:
            out_shards = self._resolve_out_shards(entry, out, entry.base_shape, t.dtype)
            if out_shards is None:
                return None
        else:
            out_shards = self._make_matching_shards(entry)
        owner_pid = os.getpid()
        items = [
            (
                in_sh.worker_idx,
                {
                    "cmd": "UNARY",
                    "in_id": in_sh.shard_id,
                    "out_id": out_sh.shard_id,
                    "op": op,
                    "inplace": inplace,
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": out_sh.start,
                    "end": out_sh.end,
                    **kwargs,
                },
                b"",
            )
            for in_sh, out_sh in zip(entry.shards, out_shards, strict=True)
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        if inplace:
            return t
        if out is not None:
            return out
        return self._wrap_shards(entry.base_shape, t.dtype, out_shards)

    def _handle_binary(
        self,
        a: Any,
        b: Any,
        op: str,
        inplace: bool = False,
        alpha: Any = 1,
        threshold: Any = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute a distributed elementwise binary operation on matching or scalar shards.

        Args:
            a: Left-hand operand tensor.
            b: Right-hand operand tensor.
            op: Worker ``BINARY`` operation name.
            inplace: Modify ``a`` in place when ``True``.
            alpha: Optional scaling multiplier for ``add``/``sub``.
            threshold: Optional threshold scalar for ``threshold_backward``.
            out: Optional destination ``out=`` tensor.

        Returns:
            Output densor tensor, or ``None`` when CPU fallback is required.
        """
        if not _is_densor(a):
            return None
        a_entry = self._get_entry(a)
        if not self._is_base_view(a, a_entry):
            return None
        if op == "div" and not inplace and not a.is_floating_point():
            return None
        if op in ("add", "sub") and isinstance(alpha, float) and not a.is_floating_point():
            return None
        if op == "sub" and a.dtype == torch.bool:
            return None

        def _pick_out_shards() -> list[ShardSpec] | None:
            """Resolve destination shard descriptors for the binary operation.

            Returns:
                Destination shard list or ``None`` if ``out=`` is incompatible.
            """
            if inplace:
                return a_entry.shards
            if out is not None:
                return self._resolve_out_shards(a_entry, out, a_entry.base_shape, a.dtype)
            return self._make_matching_shards(a_entry)

        # Case 1: both are densor base views with matching shape, dtype, and shard split
        if _is_densor(b):
            b_entry = self._get_entry(b)
            if (
                self._is_base_view(b, b_entry)
                and a_entry.base_shape == b_entry.base_shape
                and a_entry.dtype_name == b_entry.dtype_name
                and self._shards_match_split(a_entry.shards, b_entry.shards)
            ):
                out_shards = _pick_out_shards()
                if out_shards is None:
                    return None
                owner_pid = os.getpid()
                items = [
                    (
                        sa.worker_idx,
                        {
                            "cmd": "BINARY",
                            "a_id": sa.shard_id,
                            "b_id": sb.shard_id,
                            "out_id": so.shard_id,
                            "op": op,
                            "inplace": inplace,
                            "alpha": alpha,
                            "threshold": threshold,
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": so.start,
                            "end": so.end,
                        },
                        b"",
                    )
                    for sa, sb, so in zip(a_entry.shards, b_entry.shards, out_shards, strict=True)
                ]
                self._dispatch_rpc(items, fire_and_forget=True)
                if inplace:
                    return a
                if out is not None:
                    return out
                return self._wrap_shards(a_entry.base_shape, a.dtype, out_shards)

            # Case 2: b is a 0-D scalar densor tensor broadcast onto sharded a
            if b.numel() == 1 and b.ndim <= a.ndim and a.dtype == b.dtype:
                out_shards = _pick_out_shards()
                if out_shards is None:
                    return None
                b_cpu = self._gather_cpu_tensor(b)
                b_raw = pack_tensor(b_cpu)
                owner_pid = os.getpid()
                items = [
                    (
                        sa.worker_idx,
                        {
                            "cmd": "BINARY",
                            "a_id": sa.shard_id,
                            "b_id": None,
                            "out_id": so.shard_id,
                            "op": op,
                            "inplace": inplace,
                            "alpha": alpha,
                            "b_shape": list(b_cpu.shape),
                            "b_dtype": dtype_to_name(b_cpu.dtype),
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": so.start,
                            "end": so.end,
                        },
                        b_raw,
                    )
                    for sa, so in zip(a_entry.shards, out_shards, strict=True)
                ]
                self._dispatch_rpc(items, fire_and_forget=True)
                if inplace:
                    return a
                if out is not None:
                    return out
                return self._wrap_shards(a_entry.base_shape, a.dtype, out_shards)

        return None

    def _handle_reduce(
        self,
        t: torch.Tensor,
        op: str,
        dim: list[int] | int | None = None,
        keepdim: bool = False,
        dtype: torch.dtype | int | None = None,
    ) -> torch.Tensor | None:
        """Execute distributed reductions across dimension 0 or the full tensor.

        Args:
            t: Input densor tensor.
            op: Worker ``REDUCE`` operation name (``"sum"``, ``"amax"``, ``"amin"``).
            dim: Dimension(s) to reduce, or ``None`` for full reduction.
            keepdim: Retain reduced dimensions of size 1 when ``True``.
            dtype: Optional output dtype override.

        Returns:
            Reduced densor tensor, or ``None`` when CPU fallback is required.
        """
        entry = self._get_entry(t)
        if not self._is_base_view(t, entry):
            return None

        norm_dims = _normalize_dims(dim, t.ndim)
        if norm_dims is not None and len(norm_dims) == 0:
            norm_dims = list(range(t.ndim)) if t.ndim > 0 else None
        if norm_dims is not None:
            norm_dims = sorted(set(norm_dims))
        dtype_norm = normalize_dtype(dtype) if dtype is not None else None
        dt_str = dtype_to_name(dtype_norm) if dtype_norm is not None else None

        # Full reduction or reduction along dim 0
        if norm_dims is None or 0 in norm_dims:
            if len(entry.shards) == 1:
                sh = entry.shards[0]
                resp, raw = self._dispatch_rpc(
                    [
                        (
                            sh.worker_idx,
                            {"cmd": "REDUCE", "in_id": sh.shard_id, "op": op, "dim": norm_dims, "keepdim": keepdim, "dtype": dt_str},
                            b"",
                        )
                    ],
                    fire_and_forget=False,
                )[0]
                return self._wrap_cpu_tensor(unpack_tensor(raw, resp["shape"], resp["dtype"]))

            # Reduce with keepdim=True if dim is specified so partials concatenate along dim 0
            worker_dim = norm_dims
            worker_keepdim = True if norm_dims is not None else False
            items = [
                (
                    sh.worker_idx,
                    {"cmd": "REDUCE", "in_id": sh.shard_id, "op": op, "dim": worker_dim, "keepdim": worker_keepdim, "dtype": dt_str},
                    b"",
                )
                for sh in entry.shards
            ]
            results = self._dispatch_rpc(items, fire_and_forget=False)
            partials = [unpack_tensor(raw, resp["shape"], resp["dtype"]) for resp, raw in results]
            if norm_dims is None:
                stacked = torch.stack(partials)
                if op == "sum":
                    res = stacked.sum(dtype=dtype_norm)
                elif op == "amax":
                    res = stacked.amax()
                else:
                    res = stacked.amin()
            else:
                cat = torch.cat(partials, dim=0)
                if op == "sum":
                    res = cat.sum(dim=0, keepdim=True, dtype=dtype_norm)
                elif op == "amax":
                    res = cat.amax(dim=0, keepdim=True)
                else:
                    res = cat.amin(dim=0, keepdim=True)
                # Squeeze all reduced dimensions when keepdim is False
                if not keepdim:
                    for d in sorted(norm_dims, reverse=True):
                        res = res.squeeze(d)
            return self._wrap_cpu_tensor(res)

        # Reduction NOT touching dim 0: output shards stay distributed!
        # Execute locally via REDUCE? Let's gather partial? Actually workers return bytes unless we add REDUCE_TO_SHARD,
        # which is trivial or just gather small dims. For now, return None for non-dim-0 reductions if not needed, or
        # better: for dim!=0 we can do REDUCE on workers and scatter or keep CPU fallback. Returning None falls back cleanly.
        return None

    def _handle_mm(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        bias: torch.Tensor | None = None,
        beta: Any = 1,
        alpha: Any = 1,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute distributed row-sharded ``mm`` / ``addmm`` across workers.

        Args:
            a: Left-hand 2-D floating-point densor matrix.
            b: Right-hand 2-D matrix (densor or CPU).
            bias: Optional additive bias tensor for ``addmm``.
            beta: Bias scale factor for ``addmm``.
            alpha: Matrix product scale factor.
            out: Optional preallocated output tensor.

        Returns:
            Output densor tensor, or ``None`` if CPU fallback is needed.
        """
        if not (_is_densor(a) and a.ndim == 2 and b.ndim == 2 and a.is_floating_point()):
            return None
        a_entry = self._get_entry(a)
        if not self._is_base_view(a, a_entry):
            return None

        out_shape = (int(a.shape[0]), int(b.shape[1]))
        if out is not None:
            out_shards = self._resolve_out_shards(a_entry, out, out_shape, a.dtype)
            if out_shards is None:
                return None
        else:
            out_shards = self._make_matching_shards(a_entry)

        b_cpu = self._gather_cpu_tensor(b) if _is_densor(b) else b.detach().to("cpu")
        if b_cpu.dtype != a.dtype:
            b_cpu = b_cpu.to(a.dtype)
        b_raw = pack_tensor(b_cpu)

        bias_raw = b""
        bias_shape: list[int] | None = None
        bias_dtype: str | None = None
        op_kind = "mm"
        if bias is not None:
            op_kind = "addmm"
            bias_cpu = self._gather_cpu_tensor(bias) if _is_densor(bias) else bias.detach().to("cpu")
            if bias_cpu.dtype != a.dtype:
                bias_cpu = bias_cpu.to(a.dtype)
            # If bias is 2D with rows > 1, fall back to CPU so row-broadcasting stays exact
            if bias_cpu.ndim == 2 and bias_cpu.shape[0] > 1:
                return None
            bias_raw = pack_tensor(bias_cpu)
            bias_shape = list(bias_cpu.shape)
            bias_dtype = dtype_to_name(bias_cpu.dtype)

        payload = b_raw + bias_raw
        owner_pid = os.getpid()
        items = [
            (
                in_sh.worker_idx,
                {
                    "cmd": "MM",
                    "op": op_kind,
                    "a_id": in_sh.shard_id,
                    "out_id": out_sh.shard_id,
                    "b_shape": list(b_cpu.shape),
                    "b_dtype": dtype_to_name(b_cpu.dtype),
                    "b_nbytes": len(b_raw),
                    "bias_shape": bias_shape,
                    "bias_dtype": bias_dtype,
                    "bias_nbytes": len(bias_raw),
                    "beta": beta,
                    "alpha": alpha,
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": out_sh.start,
                    "end": out_sh.end,
                },
                payload,
            )
            for in_sh, out_sh in zip(a_entry.shards, out_shards, strict=True)
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        if out is not None:
            return out
        return self._wrap_shards(out_shape, a.dtype, out_shards)

    # ---------- Main boxed fallback entrypoint ----------

    def on_fallback(self, op_name: str, overload_name: str, args: tuple[Any, ...]) -> Any:
        """Dispatch an ATen PrivateUse1 operation through native shards or CPU fallback.

        Args:
            op_name: Qualified ATen operator name.
            overload_name: Overload name string.
            args: Boxed positional/keyword arguments from ``csrc/densor_backend.cpp``.

        Returns:
            Operation return value(s) mapped back onto ``densor`` when applicable.
        """
        t0 = time.perf_counter()
        tx0, rx0 = self._wire_bytes_snapshot()
        ev0 = self._evictions_snapshot()
        in_shapes, in_dtype = _summarize_tensor_meta(args)
        path = "native"
        out: Any = None
        err: str | None = None

        prev_depth = getattr(self._tls, "dispatch_depth", 0)
        prev_op = getattr(self._tls, "current_op", None)
        prev_site = getattr(self._tls, "current_call_site", None)

        self._tls.dispatch_depth = prev_depth + 1
        self._tls.current_op = op_name
        if prev_depth == 0:
            self._tls.current_call_site = capture_call_site() if is_debug_enabled() else None

        profilers = self._active_profilers() if prev_depth == 0 else []
        prof_t0 = time.perf_counter() if profilers else 0.0

        try:
            self.sweep_freed()
            handled, res = self._dispatch_native(op_name, overload_name, args)
            if handled:
                out = res
                if profilers:
                    elapsed_ms = (time.perf_counter() - prof_t0) * 1000.0
                    full_op = f"{op_name}.{overload_name}" if overload_name and overload_name != "default" else op_name
                    for prof in profilers:
                        prof.record_native_op(full_op, elapsed_ms)
                return res

            path = "cpu_fallback"
            fb_stats: dict[str, int] | None = {"gather_bytes": 0, "scatter_bytes": 0} if profilers else None
            res = self._cpu_fallback(op_name, overload_name, args, stats_out=fb_stats)
            out = res
            if profilers and fb_stats is not None:
                elapsed_ms = (time.perf_counter() - prof_t0) * 1000.0
                full_op = f"{op_name}.{overload_name}" if overload_name and overload_name != "default" else op_name
                for prof in profilers:
                    prof.record_fallback_op(
                        full_op,
                        elapsed_ms,
                        fb_stats["gather_bytes"],
                        fb_stats["scatter_bytes"],
                    )
            return res
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._tls.dispatch_depth = prev_depth
            self._tls.current_op = prev_op
            self._tls.current_call_site = prev_site
            out_shapes, out_dtype = _summarize_tensor_meta(out) if out is not None else ([], None)
            self._record_op(
                op_name=op_name,
                overload_name=overload_name,
                path=path,
                t0=t0,
                tx0=tx0,
                rx0=rx0,
                ev0=ev0,
                input_shapes=in_shapes,
                output_shape=out_shapes,
                dtype_name=out_dtype or in_dtype,
                error=err,
            )

    def _dispatch_native(self, op_name: str, overload_name: str, args: tuple[Any, ...]) -> tuple[bool, Any]:
        """Attempt native distributed execution for supported ATen operators.

        Args:
            op_name: Qualified ATen operator name.
            overload_name: Overload name string.
            args: Boxed operator arguments.

        Returns:
            Tuple of ``(handled, result)``. When ``handled`` is ``False``, the
            caller falls back to :meth:`_cpu_fallback`.
        """
        # Copy operations
        if op_name == "aten::_copy_from":
            return True, self._handle_copy_from(args[0], args[1])

        if op_name == "aten::_copy_from_and_resize":
            src, dst = args[0], args[1]
            if _is_densor(dst):
                dst_entry = self._get_entry(dst)
                if tuple(dst.shape) != tuple(src.shape):
                    dst.resize_(list(src.shape))
                    shards = self._plan_shards(tuple(int(d) for d in src.shape))
                    # Free old shards and rebind
                    old_sid = dst_entry.storage_id
                    self._register_entry(old_sid, tuple(int(d) for d in src.shape), dtype_to_name(dst.dtype), shards)
                return True, self._handle_copy_from(src, dst)

        if op_name == "aten::_to_copy":
            res = self._handle_to_copy(args)
            if res is not None:
                return True, res

        if op_name == "aten::_local_scalar_dense":
            cpu_val = self._gather_cpu_tensor(args[0])
            return True, cpu_val.item()

        if op_name == "aten::equal":
            a_cpu = self._gather_cpu_tensor(args[0]) if _is_densor(args[0]) else args[0]
            b_cpu = self._gather_cpu_tensor(args[1]) if _is_densor(args[1]) else args[1]
            return True, bool(torch.equal(a_cpu, b_cpu))

        # In-place initializers
        if op_name == "aten::zero_":
            res = self._handle_inplace_init(args[0], "zero_")
            if res is not None:
                return True, res
        elif op_name == "aten::fill_" and overload_name == "Scalar":
            res = self._handle_inplace_init(args[0], "fill_", value=args[1])
            if res is not None:
                return True, res
        elif op_name == "aten::normal_":
            res = self._handle_inplace_init(args[0], "normal_", mean=args[1], std=args[2])
            if res is not None:
                return True, res
        elif op_name == "aten::uniform_":
            res = self._handle_inplace_init(args[0], "uniform_", a=args[1], b=args[2])
            if res is not None:
                return True, res

        # Unary distributed ops
        unary_map = {
            "aten::relu": ("relu", False),
            "aten::relu_": ("relu", True),
            "aten::neg": ("neg", False),
            "aten::neg_": ("neg", True),
            "aten::abs": ("abs", False),
            "aten::abs_": ("abs", True),
            "aten::exp": ("exp", False),
            "aten::exp_": ("exp", True),
            "aten::log": ("log", False),
            "aten::log_": ("log", True),
            "aten::sin": ("sin", False),
            "aten::sin_": ("sin", True),
            "aten::cos": ("cos", False),
            "aten::cos_": ("cos", True),
            "aten::tanh": ("tanh", False),
            "aten::tanh_": ("tanh", True),
            "aten::sigmoid": ("sigmoid", False),
            "aten::sigmoid_": ("sigmoid", True),
            "aten::sqrt": ("sqrt", False),
            "aten::sqrt_": ("sqrt", True),
            "aten::silu": ("silu", False),
        }
        if op_name in unary_map and overload_name in ("", "default", "out"):
            u_op, inplace = unary_map[op_name]
            out_arg = args[-1] if overload_name == "out" else None
            res = self._handle_unary(args[0], u_op, inplace=inplace, out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::gelu" and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_unary(args[0], "gelu", inplace=False, out=out_arg, approximate=args[1])
            if res is not None:
                return True, res
        elif op_name in ("aten::mul", "aten::mul_") and overload_name == "Scalar":
            res = self._handle_unary(args[0], "mul_scalar", inplace=op_name.endswith("_"), scalar=args[1])
            if res is not None:
                return True, res
        elif op_name in ("aten::add", "aten::add_") and overload_name == "Scalar":
            res = self._handle_unary(args[0], "add_scalar", inplace=op_name.endswith("_"), scalar=args[1], alpha=args[2])
            if res is not None:
                return True, res
        elif op_name in ("aten::sub", "aten::sub_") and overload_name == "Scalar":
            res = self._handle_unary(args[0], "sub_scalar", inplace=op_name.endswith("_"), scalar=args[1], alpha=args[2])
            if res is not None:
                return True, res
        elif op_name in ("aten::div", "aten::div_") and overload_name == "Scalar":
            res = self._handle_unary(args[0], "div_scalar", inplace=op_name.endswith("_"), scalar=args[1])
            if res is not None:
                return True, res
        elif op_name == "aten::pow" and overload_name in ("Tensor_Scalar", "Tensor_Scalar_out"):
            out_arg = args[2] if overload_name == "Tensor_Scalar_out" else None
            res = self._handle_unary(args[0], "pow_scalar", inplace=False, out=out_arg, scalar=args[1])
            if res is not None:
                return True, res
        elif op_name == "aten::clamp" and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_unary(args[0], "clamp", inplace=False, out=out_arg, min=args[1], max=args[2])
            if res is not None:
                return True, res

        # Binary distributed ops
        if op_name in ("aten::add", "aten::add_") and overload_name in ("Tensor", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_binary(args[0], args[1], "add", inplace=op_name.endswith("_"), alpha=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::sub", "aten::sub_") and overload_name in ("Tensor", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_binary(args[0], args[1], "sub", inplace=op_name.endswith("_"), alpha=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::mul", "aten::mul_") and overload_name in ("Tensor", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_binary(args[0], args[1], "mul", inplace=op_name.endswith("_"), out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::div", "aten::div_") and overload_name in ("Tensor", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_binary(args[0], args[1], "div", inplace=op_name.endswith("_"), out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::threshold_backward" and overload_name in ("", "default", "grad_input"):
            out_arg = args[3] if overload_name == "grad_input" else None
            res = self._handle_binary(args[0], args[1], "threshold_backward", inplace=False, threshold=args[2], out=out_arg)
            if res is not None:
                return True, res

        # Reductions
        if op_name == "aten::sum" and overload_name in ("", "default"):
            res = self._handle_reduce(args[0], "sum", dim=None, keepdim=False, dtype=args[1])
            if res is not None:
                return True, res
        elif op_name == "aten::sum" and overload_name == "dim_IntList":
            res = self._handle_reduce(args[0], "sum", dim=args[1], keepdim=args[2], dtype=args[3])
            if res is not None:
                return True, res
        elif op_name == "aten::sum" and overload_name == "IntList_out":
            out_t = args[4]
            if _is_densor(out_t):
                out_entry = self._get_entry(out_t)
                if self._is_base_view(out_t, out_entry):
                    res = self._handle_reduce(args[0], "sum", dim=args[1], keepdim=args[2], dtype=args[3])
                    if res is not None:
                        if tuple(out_t.shape) != tuple(res.shape):
                            out_t.resize_(list(res.shape))
                            new_shards = self._plan_shards(tuple(int(d) for d in res.shape))
                            self._register_entry(
                                out_entry.storage_id,
                                tuple(int(d) for d in res.shape),
                                dtype_to_name(out_t.dtype),
                                new_shards,
                            )
                        return True, self._handle_copy_from(res, out_t)
        elif op_name == "aten::mean" and overload_name in ("", "default"):
            if args[0].numel() > 0 and (args[0].is_floating_point() or args[1] is not None):
                s = self._handle_reduce(args[0], "sum", dim=None, keepdim=False, dtype=args[1])
                if s is not None:
                    return True, s / args[0].numel()
        elif op_name == "aten::amax" and overload_name in ("", "default"):
            res = self._handle_reduce(args[0], "amax", dim=args[1], keepdim=args[2])
            if res is not None:
                return True, res
        elif op_name == "aten::amin" and overload_name in ("", "default"):
            res = self._handle_reduce(args[0], "amin", dim=args[1], keepdim=args[2])
            if res is not None:
                return True, res

        # Matmul
        if op_name == "aten::mm" and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_mm(args[0], args[1], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::addmm" and overload_name in ("", "default", "out"):
            out_arg = args[5] if overload_name == "out" else None
            res = self._handle_mm(args[1], args[2], bias=args[0], beta=args[3], alpha=args[4], out=out_arg)
            if res is not None:
                return True, res

        return False, None

    def _write_back_cpu(
        self,
        dst: torch.Tensor,
        cpu_val: torch.Tensor,
        stats_out: dict[str, int] | None = None,
    ) -> None:
        """Write mutated CPU fallback results back into a destination densor tensor.

        Args:
            dst: Destination densor tensor or view.
            cpu_val: Updated CPU tensor matching ``dst``.
            stats_out: Optional dictionary accumulating gather/scatter byte totals.
        """
        dst_entry = self._rebind_if_resized(dst, self._get_entry(dst))
        if tuple(dst.shape) != tuple(cpu_val.shape) and dst.storage_offset() == 0:
            dst.resize_(list(cpu_val.shape))
            new_shards = self._plan_shards(tuple(int(d) for d in cpu_val.shape))
            dst_entry = self._register_entry(
                dst_entry.storage_id,
                tuple(int(d) for d in cpu_val.shape),
                dtype_to_name(dst.dtype),
                new_shards,
            )
        if self._is_base_view(dst, dst_entry):
            if stats_out is not None:
                stats_out["scatter_bytes"] += cpu_val.numel() * cpu_val.element_size()
            self._scatter_base_cpu(dst_entry, cpu_val)
        else:
            base_cpu = self._gather_base_cpu(dst_entry)
            if stats_out is not None:
                stats_out["gather_bytes"] += base_cpu.numel() * base_cpu.element_size()
            base_cpu.as_strided(tuple(dst.size()), tuple(dst.stride()), int(dst.storage_offset())).copy_(cpu_val)
            if stats_out is not None:
                stats_out["scatter_bytes"] += base_cpu.numel() * base_cpu.element_size()
            self._scatter_base_cpu(dst_entry, base_cpu)

    def _cpu_fallback(
        self,
        op_name: str,
        overload_name: str,
        args: tuple[Any, ...],
        stats_out: dict[str, int] | None = None,
    ) -> Any:
        """Execute an arbitrary ATen operator on controller CPU and re-shard outputs.

        Args:
            op_name: Qualified ATen operator name.
            overload_name: Overload name string.
            args: Boxed operator arguments.
            stats_out: Optional dictionary accumulating ``gather_bytes`` and
                ``scatter_bytes`` for profiling.

        Returns:
            Operator output(s) wrapped onto the ``densor`` device.
        """
        cpu_fn = _resolve_cpu_op(op_name, overload_name)
        base_cache: dict[int, torch.Tensor] = {}
        tensor_cache: dict[int, torch.Tensor] = {}

        def _to_cpu(t: torch.Tensor) -> torch.Tensor:
            """Materialize ``t`` on controller CPU while preserving storage aliasing.

            Args:
                t: Input densor tensor or view.

            Returns:
                Corresponding CPU tensor sharing storage with cached peers.
            """
            tid = id(t)
            cached = tensor_cache.get(tid)
            if cached is not None:
                return cached
            entry = self._get_entry(t)
            base_cpu = base_cache.get(entry.storage_id)
            was_cached = base_cpu is not None
            if base_cpu is None:
                base_cpu = self._gather_base_cpu(entry)
                base_cache[entry.storage_id] = base_cpu
                if stats_out is not None:
                    stats_out["gather_bytes"] += base_cpu.numel() * base_cpu.element_size()
            if self._is_base_view(t, entry):
                cpu_t = torch.ops.aten.alias(base_cpu) if was_cached else base_cpu
            else:
                view_base = base_cpu.view(t.dtype) if dtype_to_name(t.dtype) != entry.dtype_name else base_cpu
                cpu_t = view_base.as_strided(tuple(t.size()), tuple(t.stride()), int(t.storage_offset()))
            tensor_cache[tid] = cpu_t
            return cpu_t

        cpu_args = _map_nested(args, lambda t: _to_cpu(t) if _is_densor(t) else t)

        schema = cpu_fn._schema
        pos_args: list[Any] = []
        kw_args: dict[str, Any] = {}
        written_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for s_arg, orig_val, cpu_val in zip(schema.arguments, args, cpu_args, strict=False):
            if s_arg.kwarg_only:
                kw_args[s_arg.name] = cpu_val
            else:
                pos_args.append(cpu_val)
            is_write = bool(s_arg.is_out or (s_arg.alias_info is not None and s_arg.alias_info.is_write))
            if is_write:
                _collect_written_pairs(orig_val, cpu_val, written_pairs)

        out = cpu_fn(*pos_args, **kw_args)

        written_by_cpu_id: dict[int, torch.Tensor] = {}
        seen_written_orig_ids: set[int] = set()
        for orig_t, cpu_t in written_pairs:
            written_by_cpu_id.setdefault(id(cpu_t), orig_t)
            orig_id = id(orig_t)
            if orig_id not in seen_written_orig_ids:
                seen_written_orig_ids.add(orig_id)
                self._write_back_cpu(orig_t, cpu_t, stats_out=stats_out)

        # Map any returned CPU tensors that alias written inputs back to their densor tensors
        def _map_out(t: torch.Tensor) -> torch.Tensor:
            """Map CPU output tensors back to their aliased or newly scattered densor tensors.

            Args:
                t: Returned CPU tensor leaf.

            Returns:
                Corresponding ``densor`` tensor.
            """
            aliased = written_by_cpu_id.get(id(t))
            if aliased is not None:
                return aliased
            if t.device.type == "cpu":
                if stats_out is not None:
                    stats_out["scatter_bytes"] += t.numel() * t.element_size()
                return self._wrap_cpu_tensor(t)
            return t

        return _map_nested(out, _map_out)

    # ---------- Introspection & memory stats ----------

    def memory_allocated(self, device: Any = None) -> int:
        """Return total logical bytes allocated across active storages.

        Args:
            device: Optional virtual device selector (unused; single ``densor:0`` pool).

        Returns:
            Total allocated storage bytes.
        """
        del device
        self.sweep_freed()
        with self._lock:
            return sum(e.nbytes for e in self._storages.values())

    def cluster_info(self) -> list[dict[str, Any]]:
        """Flush pending frees and query live telemetry from all connected workers.

        Returns:
            List of per-worker telemetry dictionaries.
        """
        self.sweep_freed()
        return self._get_cluster().info()

    def synchronize(self, device: Any = None) -> None:
        """Flush pending frees and synchronize all GPU workers.

        Args:
            device: Optional virtual device selector (unused; single ``densor:0`` pool).
        """
        del device
        self.sweep_freed()
        self._get_cluster().synchronize()

    def empty_cache(self) -> None:
        """Flush pending frees and trigger ``empty_cache()`` on all workers."""
        self.sweep_freed()
        cluster = self._get_cluster()
        cluster.flush()
        cluster.map_workers(lambda _idx, w: w.call({"cmd": "FREE", "shard_ids": []}))

    def snapshot_shards(self) -> list[dict[str, Any]]:
        """Return a lock-free snapshot of all active ``StorageEntry`` objects and shard placements.

        Returns:
            Sorted list of per-storage snapshot dictionaries.
        """
        with self._lock:
            entries = list(self._storages.values())
            endpoints = list(self._endpoints or [])
            cluster = self._cluster

        worker_meta: list[dict[str, Any]] = []
        if cluster is not None:
            for idx, w in enumerate(cluster.workers):
                worker_meta.append(
                    {
                        "worker_idx": idx,
                        "name": w.name,
                        "endpoint": f"{w.host}:{w.port}",
                    }
                )
        else:
            for idx, ep in enumerate(endpoints):
                host = ep.get("host", "127.0.0.1")
                port = ep.get("port", 0)
                worker_meta.append(
                    {
                        "worker_idx": idx,
                        "name": ep.get("name", f"{host}:{port}"),
                        "endpoint": f"{host}:{port}",
                    }
                )

        owner_pid = os.getpid()
        rows: list[dict[str, Any]] = []
        for entry in sorted(entries, key=lambda e: e.storage_id):
            elem_size = _dtype_nbytes(entry.dtype_name)
            shard_rows: list[dict[str, Any]] = []
            tiers: set[str] = set()
            for sh in entry.shards:
                sh_shape = list(self._shard_shape(entry.base_shape, sh))
                sh_nbytes = _num_elements(tuple(sh_shape)) * elem_size
                w_info = worker_meta[sh.worker_idx] if sh.worker_idx < len(worker_meta) else {}
                tier = sh.tier or "tier0"
                tiers.add(tier)
                shard_rows.append(
                    {
                        "worker_idx": sh.worker_idx,
                        "worker_name": w_info.get("name", f"worker-{sh.worker_idx}"),
                        "endpoint": w_info.get("endpoint", ""),
                        "backend": None,
                        "shard_id": sh.shard_id,
                        "start": sh.start,
                        "end": sh.end,
                        "rows": max(0, sh.end - sh.start),
                        "shape": sh_shape,
                        "nbytes": sh_nbytes,
                        "tier": tier,
                    }
                )
            if not tiers:
                tier_summary = "tier0"
            elif len(tiers) == 1:
                tier_summary = next(iter(tiers))
            else:
                tier_summary = "mixed"
            rows.append(
                {
                    "storage_id": entry.storage_id,
                    "shape": list(entry.base_shape),
                    "dtype": entry.dtype_name,
                    "nbytes": entry.nbytes,
                    "placement": entry.placement,
                    "tier": tier_summary,
                    "tiers": sorted(tiers),
                    "session_id": entry.session_id or self.session_id,
                    "owner_pid": owner_pid,
                    "created_at": entry.created_at,
                    "source": "runtime",
                    "shards": shard_rows,
                }
            )
        return rows

    def recent_ops(
        self,
        limit: int = 100,
        path: str | None = None,
        query: str | None = None,
    ) -> dict[str, Any]:
        """Return newest-first ring-buffer ATen ops and aggregate dispatch stats.

        Args:
            limit: Maximum number of op records to return (``< 0`` for all).
            path: Optional filter (``"native"`` or ``"cpu_fallback"``).
            query: Optional case-insensitive substring filter over op/dtype/shapes.

        Returns:
            Dictionary with ``timestamp``, ``stats``, and ``ops`` entries.
        """
        with self._op_lock:
            items = list(self._op_history)
            stats = dict(self._op_stats)

        if path in ("native", "cpu_fallback"):
            filtered = [op for op in items if op["path"] == path]
        else:
            filtered = items

        if query:
            q = query.strip().lower()
            if q:
                filtered = [
                    op
                    for op in filtered
                    if q in op["full_op"].lower()
                    or q in str(op.get("dtype") or "").lower()
                    or any(q in s.lower() for s in op.get("input_shapes", []))
                ]

        newest_first = list(reversed(filtered))
        if limit >= 0:
            newest_first = newest_first[:limit]

        total = stats["total"]
        native = stats["native"]
        fallback = stats["cpu_fallback"]
        latencies = sorted(float(op["latency_ms"]) for op in items)
        p50 = latencies[len(latencies) // 2] if latencies else 0.0
        p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0

        return {
            "timestamp": time.time(),
            "stats": {
                "total": total,
                "native": native,
                "cpu_fallback": fallback,
                "native_pct": round((native * 100.0 / total), 1) if total > 0 else 0.0,
                "fallback_pct": round((fallback * 100.0 / total), 1) if total > 0 else 0.0,
                "wire_bytes_total": stats["wire_bytes_total"],
                "evictions_total": stats["evictions_total"],
                "p50_latency_ms": round(p50, 3),
                "p95_latency_ms": round(p95, 3),
                "buffer_size": len(items),
                "buffer_capacity": self._op_history.maxlen or 500,
            },
            "ops": newest_first,
        }

    def session_info(self) -> dict[str, Any]:
        """Return metadata and live allocation totals for this controller session.

        Returns:
            Session metadata and memory usage dictionary.
        """
        with self._lock:
            num_storages = len(self._storages)
            num_shards = sum(len(e.shards) for e in self._storages.values())
            allocated_bytes = sum(e.nbytes for e in self._storages.values())
        with self._op_lock:
            op_count = self._op_stats["total"]
        now = time.time()
        return {
            "session_id": self.session_id,
            "pid": os.getpid(),
            "hostname": self._hostname,
            "status": "active",
            "is_local": True,
            "started_at": self._started_at,
            "uptime_s": round(max(0.0, now - self._started_at), 1),
            "num_storages": num_storages,
            "num_shards": num_shards,
            "allocated_bytes": allocated_bytes,
            "op_count": op_count,
            "lease_ttl_s": self.lease_ttl_s,
            "heartbeat_interval_s": self.heartbeat_interval_s,
            "ephemeral": self.ephemeral,
            "last_heartbeat_at": self._last_heartbeat_at,
        }

    def trigger_gc(self, empty_cache: bool = True) -> dict[str, Any]:
        """Run Python GC, flush C++ deleter frees, and optionally empty worker caches.

        Args:
            empty_cache: Also call :meth:`empty_cache` when a cluster is connected.

        Returns:
            Dictionary reporting freed shards, remaining storages, and allocated bytes.
        """
        gc.collect()
        freed = self.sweep_freed()
        if empty_cache and self._cluster is not None:
            self.empty_cache()
        with self._lock:
            remaining = len(self._storages)
            allocated_bytes = sum(e.nbytes for e in self._storages.values())
        return {
            "freed_shards": freed,
            "remaining_storages": remaining,
            "allocated_bytes": allocated_bytes,
            "timestamp": time.time(),
        }


RUNTIME = DensorRuntime()
