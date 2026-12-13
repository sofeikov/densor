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
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .client import CallSite, ClusterClient, capture_call_site, is_debug_enabled
from .enums import (
    Backend,
    BinaryOp,
    IndexSelectMode,
    InplaceInitOp,
    MatmulOp,
    MemoryTier,
    OpPath,
    ReduceOp,
    RpcCommand,
    SessionStatus,
    ShardSource,
    ShardTierSummary,
    StrictMode,
    TernaryOp,
    UnaryOp,
)
from .formatting import compute_corner_plan
from .logging_utils import ensure_logging, get_logger
from .protocol import dtype_to_name, name_to_dtype, normalize_dtype, pack_tensor, unpack_tensor
from .sync_barriers import is_data_dependent_op

logger = get_logger(__name__)

VALID_STRICT_MODES: frozenset[StrictMode] = frozenset(StrictMode)

_FLOAT_ONLY_UNARY_OPS: frozenset[UnaryOp] = frozenset(
    {
        UnaryOp.EXP,
        UnaryOp.LOG,
        UnaryOp.SIN,
        UnaryOp.COS,
        UnaryOp.TANH,
        UnaryOp.SIGMOID,
        UnaryOp.SQRT,
        UnaryOp.RSQRT,
        UnaryOp.GELU,
        UnaryOp.SILU,
        UnaryOp.DIV_SCALAR,
    }
)
_SCALAR_UNARY_OPS: frozenset[UnaryOp] = frozenset(
    {
        UnaryOp.ADD_SCALAR,
        UnaryOp.SUB_SCALAR,
        UnaryOp.MUL_SCALAR,
        UnaryOp.POW_SCALAR,
    }
)
_BINARY_TO_SCALAR_UNARY: dict[BinaryOp, UnaryOp] = {
    BinaryOp.ADD: UnaryOp.ADD_SCALAR,
    BinaryOp.SUB: UnaryOp.SUB_SCALAR,
    BinaryOp.MUL: UnaryOp.MUL_SCALAR,
    BinaryOp.DIV: UnaryOp.DIV_SCALAR,
}
_BINARY_DTYPE_ALIGN_OPS: frozenset[BinaryOp] = frozenset(
    {
        BinaryOp.ADD,
        BinaryOp.SUB,
        BinaryOp.MUL,
        BinaryOp.DIV,
        BinaryOp.LERP_SCALAR,
    }
)


def _resolve_strict_mode(explicit: str | StrictMode | None = None) -> StrictMode:
    """Resolve and validate the CPU-fallback strict mode from argument or environment.

    Args:
        explicit: Optional explicit mode (``StrictMode.OFF``, ``WARN``, or ``ERROR``).

    Returns:
        Normalized :class:`StrictMode` value.

    Raises:
        ValueError: If the resolved mode is not a valid :class:`StrictMode`.
    """
    raw = explicit if explicit is not None else os.environ.get("DENSOR_STRICT", StrictMode.OFF)
    mode_str = str(raw).strip().lower() or StrictMode.OFF.value
    try:
        return StrictMode(mode_str)
    except ValueError as exc:
        raise ValueError(
            f"Invalid densor strict mode {raw!r}; expected one of 'off', 'warn', or 'error'"
        ) from exc


class StrictFallbackError(RuntimeError):
    """Raised when an ATen op hits ``_cpu_fallback`` while ``densor.strict('error')`` is active."""

    def __init__(
        self,
        op_name: str,
        overload_name: str,
        input_shapes: list[str] | None = None,
    ) -> None:
        """Initialize a strict fallback error with operator and input metadata.

        Args:
            op_name: Qualified ATen operator name (e.g. ``"aten::sort"``).
            overload_name: Overload suffix (e.g. ``"default"`` or ``"out"``).
            input_shapes: Optional summarized input tensor shapes/devices.
        """
        ov = overload_name or "default"
        self.op_name: str = op_name
        self.overload_name: str = ov
        self.full_op: str = f"{op_name}.{ov}"
        self.input_shapes: list[str] = list(input_shapes or [])
        super().__init__(
            f"densor.strict('error'): CPU fallback triggered for {self.full_op} (inputs={self.input_shapes})"
        )


class _StrictModeGuard:
    """Guard returned by ``densor.strict(mode)`` supporting both setter and context-manager use."""

    def __init__(self, runtime: DensorRuntime, mode: str | StrictMode = StrictMode.ERROR) -> None:
        """Apply ``mode`` to ``runtime`` and remember the previous mode for context exit.

        Args:
            runtime: Target :class:`DensorRuntime` instance.
            mode: Strict fallback mode (``StrictMode.OFF``, ``WARN``, or ``ERROR``).
        """
        self._runtime: DensorRuntime = runtime
        self._mode: StrictMode = _resolve_strict_mode(mode)
        self._prev_mode: StrictMode = runtime.set_strict_mode(self._mode)
        self._active: bool = True

    def __enter__(self) -> _StrictModeGuard:
        """Ensure the configured strict mode is active when entering a ``with`` block.

        Returns:
            This :class:`_StrictModeGuard` instance.
        """
        if not self._active:
            self._prev_mode = self._runtime.set_strict_mode(self._mode)
            self._active = True
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Restore the previous strict mode when exiting a ``with`` block.

        Args:
            exc_type: Exception class if raised inside the block.
            exc_val: Exception instance if raised inside the block.
            exc_tb: Traceback if raised inside the block.
        """
        del exc_type, exc_val, exc_tb
        if self._active:
            self._runtime.set_strict_mode(self._prev_mode)
            self._active = False


def _is_async_enabled() -> bool:
    """Return ``True`` when async FIFO RPC pipelining is enabled (on by default).

    Set ``DENSOR_ASYNC=0`` (or ``false``, ``no``, ``off``) to force synchronous
    per-RPC round-trips.

    Returns:
        ``True`` unless ``DENSOR_ASYNC`` is explicitly disabled.
    """
    val = os.environ.get("DENSOR_ASYNC", "").strip().lower()
    if val in ("0", "false", "no", "off"):
        return False
    return True


is_async_enabled = _is_async_enabled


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
    tier: MemoryTier = MemoryTier.TIER0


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
        self._strict_mode: StrictMode = _resolve_strict_mode()

    def get_strict_mode(self) -> StrictMode:
        """Return the current CPU-fallback strict mode (``'off'``, ``'warn'``, or ``'error'``).

        Returns:
            Active :class:`StrictMode` value.
        """
        return self._strict_mode

    def set_strict_mode(self, mode: str | StrictMode) -> StrictMode:
        """Set the runtime CPU-fallback strict mode and return the previous mode.

        Args:
            mode: Target strict mode (``StrictMode.OFF``, ``WARN``, or ``ERROR``).

        Returns:
            Previous :class:`StrictMode` value.

        Raises:
            ValueError: If ``mode`` is not one of ``"off"``, ``"warn"``, or ``"error"``.
        """
        resolved = _resolve_strict_mode(mode)
        prev = self._strict_mode
        self._strict_mode = resolved
        return prev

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
        cmd: RpcCommand,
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

    def _flush_cluster(self) -> None:
        """Drain all queued async worker RPCs and propagate any deferred errors."""
        cluster = self._cluster
        if cluster is not None:
            cluster.flush()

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
            (w_idx, {"cmd": RpcCommand.FREE, "shard_ids": shard_ids}, b"")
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
                (w_idx, {"cmd": RpcCommand.FREE, "shard_ids": sids}, b"")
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
        path: OpPath,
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
            if path == OpPath.NATIVE:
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
                            "cmd": RpcCommand.ALLOC_EMPTY,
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
                path=OpPath.NATIVE,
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
            (sh.worker_idx, {"cmd": RpcCommand.GET, "shard_id": sh.shard_id}, b"")
            for sh in entry.shards
        ]
        results = self._dispatch_rpc(items, fire_and_forget=False)
        for sh, (resp, _) in zip(entry.shards, results, strict=True):
            if "tier" in resp:
                sh.tier = MemoryTier(resp["tier"])
        if len(results) == 1:
            resp, raw = results[0]
            return unpack_tensor(raw, resp["shape"], resp["dtype"])
        parts = [unpack_tensor(raw, resp["shape"], resp["dtype"]) for resp, raw in results]
        return torch.cat(parts, dim=0)

    def _gather_corner_cpu(
        self,
        t: torch.Tensor,
        edgeitems: int,
    ) -> tuple[torch.Tensor | None, Any, StorageEntry, dict[int, MemoryTier]]:
        """Fetch only edge/corner elements of ``t`` for fast ``print()`` formatting.

        Args:
            t: Target densor tensor.
            edgeitems: Requested number of edge items per summarized axis.

        Returns:
            Tuple of ``(corner_cpu_tensor_or_none, corner_plan, entry, fetched_tiers)``.
        """
        self._flush_cluster()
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
                                "cmd": RpcCommand.GET_SLICE,
                                "shard_id": sh.shard_id,
                                "ranges": [local_spans] + tail_ranges,
                            },
                            b"",
                        )
                    )
            results = self._dispatch_rpc(items, fire_and_forget=False, op_name="densor::print_slice")
            fetched_tiers: dict[int, MemoryTier] = {}
            parts: list[torch.Tensor] = []
            for sh, (resp, raw) in zip(touched_shards, results, strict=True):
                tier = MemoryTier(resp["tier"]) if "tier" in resp else sh.tier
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
                "cmd": RpcCommand.GET_SLICE,
                "shard_id": sh.shard_id,
                "flat_offsets": unique_offs,
            }
            if not same_dtype:
                req["view_dtype"] = dtype_to_name(t.dtype)
            items.append((sh.worker_idx, req, b""))

        results = self._dispatch_rpc(items, fire_and_forget=False, op_name="densor::print_slice")
        fetched_tiers: dict[int, MemoryTier] = {}
        shard_vecs: dict[int, list[Any]] = {}
        for (sh, _, _), (resp, raw) in zip(shard_list, results, strict=True):
            tier = MemoryTier(resp["tier"]) if "tier" in resp else sh.tier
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
        self._flush_cluster()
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
        src = cpu_tensor.detach().to(Backend.CPU).contiguous()
        owner_pid = os.getpid()
        if len(entry.shards) == 1:
            sh = entry.shards[0]
            raw = pack_tensor(src)
            self._dispatch_rpc(
                [
                    (
                        sh.worker_idx,
                        {
                            "cmd": RpcCommand.PUT,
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
                fire_and_forget=True,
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
                        "cmd": RpcCommand.PUT,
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
        self._dispatch_rpc(items, fire_and_forget=True)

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
        src = cpu_tensor.detach().to(Backend.CPU).contiguous()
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

    def _make_shards_from_views(self, views: list[dict[str, Any]]) -> list[ShardSpec]:
        """Create fresh shard IDs matching the logical ``[start, end)`` split of ``views``.

        Args:
            views: Per-shard view descriptors returned by :meth:`_resolve_shard_views`.

        Returns:
            List of new :class:`ShardSpec` descriptors for an output tensor.
        """
        return [
            ShardSpec(
                worker_idx=int(v["shard"].worker_idx),
                shard_id=next(self._shard_counter),
                start=int(v["start"]),
                end=int(v["end"]),
            )
            for v in views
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

    def _views_match_split(self, a_views: list[dict[str, Any]], b_views: list[dict[str, Any]]) -> bool:
        """Return whether two resolved view lists align on worker indices and logical ranges.

        Args:
            a_views: First resolved shard-view list.
            b_views: Second resolved shard-view list.

        Returns:
            ``True`` if every pair targets the same worker and ``[start, end)`` span.
        """
        return len(a_views) == len(b_views) and all(
            int(va["shard"].worker_idx) == int(vb["shard"].worker_idx)
            and int(va["start"]) == int(vb["start"])
            and int(va["end"]) == int(vb["end"])
            for va, vb in zip(a_views, b_views, strict=True)
        )

    def _shards_match_views_split(self, ref_views: list[dict[str, Any]], out_shards: list[ShardSpec]) -> bool:
        """Return whether ``out_shards`` matches the worker and logical range split of ``ref_views``.

        Args:
            ref_views: Resolved reference shard-view descriptors.
            out_shards: Candidate output :class:`ShardSpec` list.

        Returns:
            ``True`` when worker indices and ``[start, end)`` spans match elementwise.
        """
        return len(ref_views) == len(out_shards) and all(
            int(v["shard"].worker_idx) == sh.worker_idx
            and int(v["start"]) == sh.start
            and int(v["end"]) == sh.end
            for v, sh in zip(ref_views, out_shards, strict=True)
        )

    def _resolve_shard_views(self, t: torch.Tensor) -> list[dict[str, Any]] | None:
        """Map a densor tensor or shard-local view onto per-worker shard view specs.

        Supports base tensors, arbitrary views on single-shard tensors, contiguous
        multi-shard reshapes whose shard boundaries align with new dim-0 rows, and
        multi-shard strided views (e.g., ``qkv.view(B, S, 3, H, Dh).unbind(2).transpose(1, 2)``)
        where every dim-0 slice resides wholly within a single shard.

        Args:
            t: Densor tensor or view to inspect.

        Returns:
            List of ``{"shard", "view", "start", "end"}`` dicts, or ``None`` if the
            view crosses worker shard boundaries or reinterprets storage dtype.
        """
        entry = self._rebind_if_resized(t, self._get_entry(t))
        if dtype_to_name(t.dtype) != entry.dtype_name:
            return None

        t_shape = tuple(int(d) for d in t.shape)
        t_strides = tuple(int(s) for s in t.stride())
        t_offset = int(t.storage_offset())
        is_contig = bool(t.is_contiguous())

        # Case 1: un-strided base view
        if t_shape == entry.base_shape and t_offset == 0 and is_contig:
            return [
                {"shard": sh, "view": None, "start": sh.start, "end": sh.end}
                for sh in entry.shards
            ]

        # Case 2: single-shard storage supports any local reshape/stride/slice
        if len(entry.shards) == 1:
            sh = entry.shards[0]
            local_start = 0
            local_end = int(t_shape[0]) if len(t_shape) >= 1 else 0
            return [
                {
                    "shard": sh,
                    "view": {"shape": list(t_shape), "stride": list(t_strides), "offset": t_offset},
                    "start": local_start,
                    "end": local_end,
                }
            ]

        # Case 3: contiguous multi-shard reshape with aligned dim-0 element counts
        if (
            t_offset == 0
            and is_contig
            and len(t_shape) >= 1
            and len(entry.base_shape) >= 1
            and _num_elements(t_shape) == _num_elements(entry.base_shape)
        ):
            base_row_elems = _num_elements(entry.base_shape[1:])
            new_row_elems = _num_elements(t_shape[1:])
            if new_row_elems > 0 and base_row_elems > 0:
                aligned = all(((sh.end - sh.start) * base_row_elems) % new_row_elems == 0 for sh in entry.shards)
                if aligned:
                    out_views: list[dict[str, Any]] = []
                    cursor = 0
                    for sh in entry.shards:
                        local_rows = ((sh.end - sh.start) * base_row_elems) // new_row_elems
                        out_views.append(
                            {
                                "shard": sh,
                                "view": {"shape": [local_rows, *t_shape[1:]], "stride": None, "offset": 0},
                                "start": cursor,
                                "end": cursor + local_rows,
                            }
                        )
                        cursor += local_rows
                    if cursor == t_shape[0]:
                        return out_views

        # Case 4: strided multi-shard view where each dim-0 slice stays within one shard
        if len(t_shape) >= 1 and len(entry.base_shape) >= 1 and t_shape[0] > 0:
            base_row_elems = _num_elements(entry.base_shape[1:])
            s0 = t_strides[0]
            if base_row_elems > 0 and s0 > 0 and s0 % base_row_elems == 0:
                min_tail = 0
                max_tail = 0
                for d_sz, d_st in zip(t_shape[1:], t_strides[1:], strict=True):
                    if d_sz <= 0:
                        return None
                    if d_sz > 1:
                        span = (d_sz - 1) * d_st
                        if d_st >= 0:
                            max_tail += span
                        else:
                            min_tail += span
                if t_offset + min_tail < 0:
                    return None
                out_views = []
                cursor = 0
                for sh in entry.shards:
                    if cursor >= t_shape[0]:
                        break
                    lo = sh.start * base_row_elems
                    hi = sh.end * base_row_elems
                    if hi <= lo:
                        continue
                    elem_min = t_offset + cursor * s0 + min_tail
                    elem_max = t_offset + cursor * s0 + max_tail
                    if elem_min < lo or elem_max >= hi:
                        continue
                    rem_elems = (hi - 1) - elem_max
                    count = min(t_shape[0] - cursor, 1 + rem_elems // s0)
                    local_offset = (t_offset + cursor * s0) - lo
                    out_views.append(
                        {
                            "shard": sh,
                            "view": {"shape": [count, *t_shape[1:]], "stride": list(t_strides), "offset": local_offset},
                            "start": cursor,
                            "end": cursor + count,
                        }
                    )
                    cursor += count
                if cursor == t_shape[0]:
                    return out_views

        return None

    def _resolve_transposed_2d_shard_views(self, t: torch.Tensor) -> list[dict[str, Any]] | None:
        """Resolve a 2-D transposed densor view whose original dim-0 is sharded across workers.

        Args:
            t: Candidate 2-D densor tensor (e.g. ``x.t()`` in linear backward).

        Returns:
            Resolved shard views of ``t.transpose(0, 1)``, or ``None`` if incompatible.
        """
        if t.ndim != 2:
            return None
        return self._resolve_shard_views(t.transpose(0, 1))

    @staticmethod
    def _can_broadcast_small(target_shape: tuple[int, ...], small: torch.Tensor) -> bool:
        """Return whether ``small`` broadcasts cleanly across every dim-0 shard of ``target_shape``.

        Args:
            target_shape: Full logical shape of the sharded operand.
            small: Candidate scalar or trailing-axis broadcast tensor.

        Returns:
            ``True`` when ``small`` has a single value along dim 0 (or lower rank) and
            broadcasts against ``target_shape``.
        """
        s_shape = tuple(int(d) for d in small.shape)
        if small.numel() == 1 and len(s_shape) <= len(target_shape):
            return True
        if len(s_shape) > len(target_shape):
            return False
        if len(s_shape) == len(target_shape) and len(s_shape) > 0 and s_shape[0] != 1:
            return False
        return all(sd == 1 or sd == td for td, sd in zip(reversed(target_shape), reversed(s_shape), strict=False))

    def _rebind_if_resized(self, t: torch.Tensor, entry: StorageEntry) -> StorageEntry:
        """Sync ``StorageEntry`` metadata/shards when C++ ``densor_resize_`` grew a contiguous base tensor.

        Args:
            t: Densor tensor that may have been resized in C++.
            entry: Existing :class:`StorageEntry` for ``t``.

        Returns:
            Updated or original :class:`StorageEntry`.
        """
        if (
            int(t.storage_offset()) == 0
            and bool(t.is_contiguous())
            and tuple(int(d) for d in t.shape) != entry.base_shape
            and (t.numel() * t.element_size() > entry.nbytes or _num_elements(entry.base_shape) == 0)
        ):
            shape_t = tuple(int(d) for d in t.shape)
            new_shards = self._plan_shards(shape_t)
            return self._register_entry(entry.storage_id, shape_t, dtype_to_name(t.dtype), new_shards)
        return entry

    def _resolve_out_shards(
        self,
        ref: StorageEntry | list[dict[str, Any]],
        out: torch.Tensor,
        expected_shape: tuple[int, ...],
        expected_dtype: torch.dtype,
        *,
        input_sids: set[int] | None = None,
    ) -> list[ShardSpec] | None:
        """Validate and optionally resize/rebind an ``out=`` tensor for native shard execution.

        Args:
            ref: Reference :class:`StorageEntry` or resolved shard-view list.
            out: Caller-supplied ``out=`` tensor.
            expected_shape: Required output tensor shape.
            expected_dtype: Required output tensor dtype.
            input_sids: Optional set of input storage IDs to guard against aliasing
                when rebinding shards.

        Returns:
            Matching output :class:`ShardSpec` list, or ``None`` to fall back to CPU.
        """
        if not _is_densor(out) or out.dtype != expected_dtype:
            return None
        out_entry = self._rebind_if_resized(out, self._get_entry(out))
        ref_views: list[dict[str, Any]] = (
            ref
            if isinstance(ref, list)
            else [{"shard": sh, "view": None, "start": sh.start, "end": sh.end} for sh in ref.shards]
        )
        can_rebind = input_sids is None or out_entry.storage_id not in input_sids
        if tuple(int(d) for d in out.shape) != expected_shape:
            if not self._is_base_view(out, out_entry):
                return None
            out.resize_(list(expected_shape))
            new_shards = self._make_shards_from_views(ref_views) if can_rebind else self._plan_shards(expected_shape)
            out_entry = self._register_entry(
                out_entry.storage_id,
                expected_shape,
                dtype_to_name(out.dtype),
                new_shards,
            )
        if not self._is_base_view(out, out_entry):
            return None
        if not self._shards_match_views_split(ref_views, out_entry.shards):
            if not can_rebind:
                return None
            new_shards = self._make_shards_from_views(ref_views)
            out_entry = self._register_entry(
                out_entry.storage_id,
                expected_shape,
                dtype_to_name(out.dtype),
                new_shards,
            )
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
            self._flush_cluster()
            cpu_val = self._gather_cpu_tensor(src)
            dst.copy_(cpu_val)
            return dst

        if not src_is_d and dst_is_d:
            dst_entry = self._rebind_if_resized(dst, self._get_entry(dst))
            src_cpu = src.detach().to(Backend.CPU)
            if self._is_base_view(dst, dst_entry):
                self._scatter_base_cpu(dst_entry, src_cpu.to(dtype=dst.dtype))
            else:
                base_cpu = self._gather_base_cpu(dst_entry)
                base_cpu.as_strided(tuple(dst.size()), tuple(dst.stride()), int(dst.storage_offset())).copy_(src_cpu)
                self._scatter_base_cpu(dst_entry, base_cpu)
            return dst

        if src_is_d and dst_is_d:
            src_views = self._resolve_shard_views(src)
            dst_entry = self._rebind_if_resized(dst, self._get_entry(dst))
            if (
                src_views is not None
                and self._is_base_view(dst, dst_entry)
                and tuple(int(d) for d in src.shape) == dst_entry.base_shape
                and self._shards_match_views_split(src_views, dst_entry.shards)
            ):
                owner_pid = os.getpid()
                dt_name = dtype_to_name(dst.dtype)
                items = []
                for sv, d_sh in zip(src_views, dst_entry.shards, strict=True):
                    s_sh = sv["shard"]
                    if sv["view"] is None and dtype_to_name(src.dtype) == dt_name:
                        items.append(
                            (
                                s_sh.worker_idx,
                                {
                                    "cmd": RpcCommand.COPY_SHARD,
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
                        )
                    else:
                        items.append(
                            (
                                s_sh.worker_idx,
                                {
                                    "cmd": RpcCommand.COPY_VIEW,
                                    "src_id": s_sh.shard_id,
                                    "dst_id": d_sh.shard_id,
                                    "in_view": sv["view"],
                                    "dtype": dt_name,
                                    "storage_id": dst_entry.storage_id,
                                    "session_id": self.session_id,
                                    "owner_pid": owner_pid,
                                    "start": d_sh.start,
                                    "end": d_sh.end,
                                },
                                b"",
                            )
                        )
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
        """Execute ``aten::_to_copy`` natively for device transfers, casts, and views.

        Args:
            args: Boxed argument tuple matching ``aten::_to_copy``.

        Returns:
            Converted tensor.
        """
        self_t, dtype, _layout, device, _pin_memory, _non_blocking, _mem_fmt = args
        target_dev = device if device is not None else self_t.device
        target_dt = normalize_dtype(dtype) if dtype is not None else self_t.dtype

        if target_dev.type != "densor":
            self._flush_cluster()
            cpu_val = self._gather_cpu_tensor(self_t)
            return cpu_val.to(dtype=target_dt, device=target_dev)

        views = self._resolve_shard_views(self_t)
        if views is not None:
            out_shards = self._make_shards_from_views(views)
            dt_name = dtype_to_name(target_dt)
            owner_pid = os.getpid()
            shape_t = tuple(int(d) for d in self_t.shape)
            items = [
                (
                    v["shard"].worker_idx,
                    {
                        "cmd": RpcCommand.COPY_VIEW,
                        "src_id": v["shard"].shard_id,
                        "dst_id": out_sh.shard_id,
                        "in_view": v["view"],
                        "dtype": dt_name,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": out_sh.start,
                        "end": out_sh.end,
                    },
                    b"",
                )
                for v, out_sh in zip(views, out_shards, strict=True)
            ]
            self._dispatch_rpc(items, fire_and_forget=True)
            return self._wrap_shards(shape_t, target_dt, out_shards)

        cpu_val = self._gather_cpu_tensor(self_t)
        if target_dt != cpu_val.dtype:
            cpu_val = cpu_val.to(dtype=target_dt)
        return self._wrap_cpu_tensor(cpu_val)

    def _handle_inplace_init(self, t: torch.Tensor, op: InplaceInitOp, **kwargs: Any) -> torch.Tensor | None:
        """Execute an in-place initialization op (``zero_``, ``fill_``, etc.) on shards.

        Args:
            t: Target densor tensor.
            op: Worker ``INPLACE_INIT`` operation enum.
            **kwargs: Extra parameters forwarded in the worker RPC payload.

        Returns:
            Modified tensor ``t``, or ``None`` if ``t`` is a non-base view.
        """
        self._flush_cluster()
        entry = self._get_entry(t)
        if not self._is_base_view(t, entry):
            return None
        items = [
            (
                sh.worker_idx,
                {"cmd": RpcCommand.INPLACE_INIT, "shard_id": sh.shard_id, "op": op, **kwargs},
                b"",
            )
            for sh in entry.shards
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        return t

    def _handle_unary(
        self,
        t: torch.Tensor,
        op: UnaryOp,
        inplace: bool = False,
        out: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | None:
        """Execute a distributed elementwise unary or scalar-argument op on shards.

        Args:
            t: Input densor tensor.
            op: Worker ``UNARY`` operation enum.
            inplace: Modify ``t`` in place when ``True``.
            out: Optional destination ``out=`` tensor.
            **kwargs: Additional scalar/keyword parameters for the op.

        Returns:
            Output densor tensor, or ``None`` when preconditions require CPU fallback.
        """
        views = self._resolve_shard_views(t)
        if views is None:
            return None
        entry = self._get_entry(t)
        if op in _FLOAT_ONLY_UNARY_OPS and not t.is_floating_point():
            return None
        if op == UnaryOp.NEG and t.dtype == torch.bool:
            return None
        if op in _SCALAR_UNARY_OPS:
            scalar = kwargs["scalar"]
            if torch.result_type(t, scalar) != t.dtype:
                return None
            if "alpha" in kwargs and torch.result_type(t, kwargs["alpha"]) != t.dtype:
                return None
            if op == UnaryOp.POW_SCALAR and t.dtype == torch.int64 and isinstance(scalar, int) and scalar < 0:
                return None
        if op == UnaryOp.CLAMP and not t.is_floating_point():
            if isinstance(kwargs.get("min"), float) or isinstance(kwargs.get("max"), float):
                return None
        if op in (UnaryOp.TRIL, UnaryOp.TRIU) and t.ndim < 2:
            return None

        out_dtype = torch.bool if op == UnaryOp.ISNEGINF else t.dtype
        shape_t = tuple(int(d) for d in t.shape)
        if inplace:
            if not self._is_base_view(t, entry):
                return None
            out_shards = entry.shards
        elif out is not None:
            out_shards = self._resolve_out_shards(views, out, shape_t, out_dtype, input_sids={entry.storage_id})
            if out_shards is None:
                return None
        else:
            out_shards = self._make_shards_from_views(views)
        owner_pid = os.getpid()
        items = [
            (
                v["shard"].worker_idx,
                {
                    "cmd": RpcCommand.UNARY,
                    "in_id": v["shard"].shard_id,
                    "out_id": out_sh.shard_id,
                    "in_view": v["view"],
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
            for v, out_sh in zip(views, out_shards, strict=True)
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        if inplace:
            return t
        if out is not None:
            return out
        return self._wrap_shards(shape_t, out_dtype, out_shards)

    def _handle_binary(
        self,
        a: Any,
        b: Any,
        op: BinaryOp,
        inplace: bool = False,
        alpha: Any = 1,
        threshold: Any = None,
        weight: Any = None,
        approximate: str = "none",
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute a distributed elementwise binary operation on matching or broadcast shards.

        Args:
            a: Left-hand operand tensor.
            b: Right-hand operand tensor.
            op: Worker ``BINARY`` operation enum.
            inplace: Modify ``a`` in place when ``True``.
            alpha: Optional scaling multiplier for ``add``/``sub``.
            threshold: Optional threshold scalar for ``threshold_backward``.
            weight: Optional interpolation scalar for ``lerp_scalar``.
            approximate: GELU approximation mode for ``gelu_backward``.
            out: Optional destination ``out=`` tensor.

        Returns:
            Output densor tensor, or ``None`` when CPU fallback is required.
        """
        a_is_d = _is_densor(a)
        b_is_d = _is_densor(b)
        if not a_is_d and not b_is_d:
            return None

        if a_is_d and isinstance(b, (int, float, bool)):
            if op in (BinaryOp.ADD, BinaryOp.SUB):
                return self._handle_unary(a, _BINARY_TO_SCALAR_UNARY[op], inplace=inplace, out=out, scalar=b, alpha=alpha)
            if op in (BinaryOp.MUL, BinaryOp.DIV):
                return self._handle_unary(a, _BINARY_TO_SCALAR_UNARY[op], inplace=inplace, out=out, scalar=b)
        if not inplace and b_is_d and isinstance(a, (int, float, bool)):
            if op == BinaryOp.ADD:
                return self._handle_unary(b, UnaryOp.ADD_SCALAR, inplace=False, out=out, scalar=a, alpha=alpha)
            if op == BinaryOp.MUL:
                return self._handle_unary(b, UnaryOp.MUL_SCALAR, inplace=False, out=out, scalar=a)

        if isinstance(a, torch.Tensor):
            a_dtype = a.dtype
        else:
            return None

        if isinstance(b, torch.Tensor):
            b_dtype = b.dtype
        else:
            return None

        if op == BinaryOp.DIV and not inplace and not (a.is_floating_point() or b.is_floating_point()):
            return None
        if op in (BinaryOp.ADD, BinaryOp.SUB) and isinstance(alpha, float) and not (a.is_floating_point() or b.is_floating_point()):
            return None
        if op == BinaryOp.SUB and a_dtype == torch.bool:
            return None

        res_dtype = torch.result_type(a, b) if op != BinaryOp.DIV else (
            torch.promote_types(a_dtype, b_dtype) if (a.is_floating_point() or b.is_floating_point()) else torch.float32
        )
        if inplace and res_dtype != a_dtype:
            return None
        if op == BinaryOp.DIV and res_dtype != a_dtype and not (a_is_d and not b_is_d and b.numel() == 1):
            # Allow scalar int tensor promotion if sharded tensor is float; otherwise check equality
            if res_dtype != (a_dtype if a_is_d else b_dtype):
                return None

        a_views = self._resolve_shard_views(a) if a_is_d else None
        b_views = self._resolve_shard_views(b) if b_is_d else None
        a_shape = tuple(int(d) for d in a.shape)
        b_shape = tuple(int(d) for d in b.shape)
        owner_pid = os.getpid()

        # Case 1: both are densor tensors with identical shape, dtype, and shard split
        if a_views is not None and b_views is not None and a_shape == b_shape and a_dtype == b_dtype and self._views_match_split(a_views, b_views):
            a_entry = self._get_entry(a)
            b_entry = self._get_entry(b)
            if inplace:
                if not self._is_base_view(a, a_entry):
                    return None
                out_shards = a_entry.shards
            elif out is not None:
                out_shards = self._resolve_out_shards(
                    a_views, out, a_shape, res_dtype, input_sids={a_entry.storage_id, b_entry.storage_id}
                )
                if out_shards is None:
                    return None
            else:
                out_shards = self._make_shards_from_views(a_views)
            items = [
                (
                    va["shard"].worker_idx,
                    {
                        "cmd": RpcCommand.BINARY,
                        "a_id": va["shard"].shard_id,
                        "b_id": vb["shard"].shard_id,
                        "a_view": va["view"],
                        "b_view": vb["view"],
                        "out_id": so.shard_id,
                        "op": op,
                        "inplace": inplace,
                        "alpha": alpha,
                        "threshold": threshold,
                        "weight": weight,
                        "approximate": approximate,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": so.start,
                        "end": so.end,
                    },
                    b"",
                )
                for va, vb, so in zip(a_views, b_views, out_shards, strict=True)
            ]
            self._dispatch_rpc(items, fire_and_forget=True)
            if inplace:
                return a
            if out is not None:
                return out
            return self._wrap_shards(a_shape, res_dtype, out_shards)

        # Case 2: `a` is sharded and `b` is a CPU tensor or small broadcastable tensor
        if a_views is not None and self._can_broadcast_small(a_shape, b) and (res_dtype == a_dtype or (op == BinaryOp.DIV and a.is_floating_point())):
            a_entry = self._get_entry(a)
            if inplace:
                if not self._is_base_view(a, a_entry):
                    return None
                out_shards = a_entry.shards
            elif out is not None:
                sids = {a_entry.storage_id} | ({self._get_entry(b).storage_id} if b_is_d else set())
                out_shards = self._resolve_out_shards(a_views, out, a_shape, a_dtype, input_sids=sids)
                if out_shards is None:
                    return None
            else:
                out_shards = self._make_shards_from_views(a_views)

            b_cpu = self._gather_cpu_tensor(b) if b_is_d else b.detach().to(Backend.CPU)
            if b_cpu.dtype != a_dtype and op in _BINARY_DTYPE_ALIGN_OPS:
                if b_cpu.numel() == 1 or b_cpu.dtype == a_dtype or torch.result_type(a, b_cpu) == a_dtype:
                    b_cpu = b_cpu.to(dtype=a_dtype)
            b_raw = pack_tensor(b_cpu)
            items = [
                (
                    va["shard"].worker_idx,
                    {
                        "cmd": RpcCommand.BINARY,
                        "a_id": va["shard"].shard_id,
                        "b_id": None,
                        "a_view": va["view"],
                        "out_id": so.shard_id,
                        "op": op,
                        "inplace": inplace,
                        "alpha": alpha,
                        "threshold": threshold,
                        "weight": weight,
                        "approximate": approximate,
                        "b_shape": list(b_cpu.shape),
                        "b_dtype": dtype_to_name(b_cpu.dtype),
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": so.start,
                        "end": so.end,
                    },
                    b_raw,
                )
                for va, so in zip(a_views, out_shards, strict=True)
            ]
            self._dispatch_rpc(items, fire_and_forget=True)
            if inplace:
                return a
            if out is not None:
                return out
            return self._wrap_shards(a_shape, a_dtype, out_shards)

        # Case 3: `b` is sharded and `a` is a CPU tensor or small broadcastable tensor
        if not inplace and b_views is not None and self._can_broadcast_small(b_shape, a) and (res_dtype == b_dtype or (op == BinaryOp.DIV and b.is_floating_point())):
            b_entry = self._get_entry(b)
            if out is not None:
                sids = {b_entry.storage_id} | ({self._get_entry(a).storage_id} if a_is_d else set())
                out_shards = self._resolve_out_shards(b_views, out, b_shape, b_dtype, input_sids=sids)
                if out_shards is None:
                    return None
            else:
                out_shards = self._make_shards_from_views(b_views)

            a_cpu = self._gather_cpu_tensor(a) if a_is_d else a.detach().to(Backend.CPU)
            if a_cpu.dtype != b_dtype and op in _BINARY_DTYPE_ALIGN_OPS:
                if a_cpu.numel() == 1 or torch.result_type(a_cpu, b) == b_dtype:
                    a_cpu = a_cpu.to(dtype=b_dtype)
            a_raw = pack_tensor(a_cpu)
            items = [
                (
                    vb["shard"].worker_idx,
                    {
                        "cmd": RpcCommand.BINARY,
                        "a_id": None,
                        "b_id": vb["shard"].shard_id,
                        "b_view": vb["view"],
                        "out_id": so.shard_id,
                        "op": op,
                        "inplace": False,
                        "alpha": alpha,
                        "threshold": threshold,
                        "weight": weight,
                        "approximate": approximate,
                        "a_shape": list(a_cpu.shape),
                        "a_dtype": dtype_to_name(a_cpu.dtype),
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": so.start,
                        "end": so.end,
                    },
                    a_raw,
                )
                for vb, so in zip(b_views, out_shards, strict=True)
            ]
            self._dispatch_rpc(items, fire_and_forget=True)
            if out is not None:
                return out
            return self._wrap_shards(b_shape, b_dtype, out_shards)

        return None

    def _handle_ternary(
        self,
        a: Any,
        b: Any,
        c: Any,
        op: TernaryOp,
        *,
        inplace: bool = False,
        value: Any = 1,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute distributed elementwise ternary ops (``addcmul``, ``addcdiv``, ``where``).

        Args:
            a: First operand (or condition for ``where``).
            b: Second operand (or ``self`` branch for ``where``).
            c: Third operand (or ``other`` branch for ``where``).
            op: Worker ``TERNARY`` operation enum.
            inplace: Mutate ``a`` in place when ``True``.
            value: Scalar multiplier for ``addcmul``/``addcdiv``.
            out: Optional destination ``out=`` tensor.

        Returns:
            Output densor tensor, or ``None`` if CPU fallback is needed.
        """
        ops = (a, b, c)
        if not any(_is_densor(x) for x in ops):
            return None
        if not all(isinstance(x, torch.Tensor) for x in ops):
            return None

        target_shape = tuple(int(d) for d in torch.broadcast_shapes(a.shape, b.shape, c.shape))
        res_dtype = (
            torch.result_type(b, c)
            if op == TernaryOp.WHERE
            else torch.promote_types(a.dtype, torch.result_type(b, c))
        )
        if inplace and res_dtype != a.dtype:
            return None

        resolved: list[list[dict[str, Any]] | None] = []
        ref_views: list[dict[str, Any]] | None = None
        input_sids: set[int] = set()
        for x in ops:
            if _is_densor(x):
                input_sids.add(self._get_entry(x).storage_id)
                vx = self._resolve_shard_views(x)
            else:
                vx = None
            resolved.append(vx)
            if vx is not None and tuple(int(d) for d in x.shape) == target_shape:
                if ref_views is None:
                    ref_views = vx
                elif not self._views_match_split(ref_views, vx):
                    return None

        if ref_views is None:
            return None
        if inplace and (not _is_densor(a) or not self._is_base_view(a, self._get_entry(a))):
            return None

        per_op_payloads: list[tuple[bool, list[dict[str, Any]] | None, bytes, list[int] | None, str | None]] = []
        for idx_op, (x, vx) in enumerate(zip(ops, resolved, strict=True)):
            x_shape = tuple(int(d) for d in x.shape)
            if vx is not None and x_shape == target_shape:
                per_op_payloads.append((True, vx, b"", None, None))
            elif self._can_broadcast_small(target_shape, x):
                x_cpu = self._gather_cpu_tensor(x) if _is_densor(x) else x.detach().to(Backend.CPU)
                if op == TernaryOp.WHERE and idx_op > 0 and x_cpu.dtype != res_dtype:
                    x_cpu = x_cpu.to(dtype=res_dtype)
                elif op in (TernaryOp.ADDCMUL, TernaryOp.ADDCDIV) and x_cpu.dtype != res_dtype:
                    x_cpu = x_cpu.to(dtype=res_dtype)
                raw = pack_tensor(x_cpu)
                per_op_payloads.append((False, None, raw, list(x_cpu.shape), dtype_to_name(x_cpu.dtype)))
            else:
                return None

        if inplace:
            out_shards = self._get_entry(a).shards
        elif out is not None:
            out_shards = self._resolve_out_shards(ref_views, out, target_shape, res_dtype, input_sids=input_sids)
            if out_shards is None:
                return None
        else:
            out_shards = self._make_shards_from_views(ref_views)

        payload_buf = b"".join(p[2] for p in per_op_payloads if not p[0])
        owner_pid = os.getpid()
        names = ("a", "b", "c")
        items = []
        for w_idx, out_sh in enumerate(out_shards):
            req: dict[str, Any] = {
                "cmd": RpcCommand.TERNARY,
                "op": op,
                "out_id": out_sh.shard_id,
                "inplace": inplace,
                "value": value,
                "session_id": self.session_id,
                "owner_pid": owner_pid,
                "start": out_sh.start,
                "end": out_sh.end,
            }
            for nm, (is_sh, vx, raw, sh_list, dt_name) in zip(names, per_op_payloads, strict=True):
                if is_sh:
                    assert vx is not None
                    req[f"{nm}_id"] = vx[w_idx]["shard"].shard_id
                    req[f"{nm}_view"] = vx[w_idx]["view"]
                else:
                    req[f"{nm}_id"] = None
                    req[f"{nm}_nbytes"] = len(raw)
                    req[f"{nm}_shape"] = sh_list
                    req[f"{nm}_dtype"] = dt_name
            items.append((int(ref_views[w_idx]["shard"].worker_idx), req, payload_buf))

        self._dispatch_rpc(items, fire_and_forget=True)
        if inplace:
            return a
        if out is not None:
            return out
        return self._wrap_shards(target_shape, res_dtype, out_shards)

    def _handle_reduce(
        self,
        t: torch.Tensor,
        op: ReduceOp,
        dim: list[int] | int | None = None,
        keepdim: bool = False,
        dtype: torch.dtype | int | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute distributed reductions across dimension 0, non-sharded dims, or full tensor.

        Args:
            t: Input densor tensor.
            op: Worker ``REDUCE`` operation enum.
            dim: Dimension(s) to reduce, or ``None`` for full reduction.
            keepdim: Retain reduced dimensions of size 1 when ``True``.
            dtype: Optional output dtype override.
            out: Optional preallocated output tensor.

        Returns:
            Reduced densor tensor, or ``None`` when CPU fallback is required.
        """
        views = self._resolve_shard_views(t)
        if views is None:
            return None
        t_entry = self._get_entry(t)

        norm_dims = _normalize_dims(dim, t.ndim)
        if norm_dims is not None and len(norm_dims) == 0:
            norm_dims = list(range(t.ndim)) if t.ndim > 0 else None
        if norm_dims is not None:
            norm_dims = sorted(set(norm_dims))
        dtype_norm = normalize_dtype(dtype) if dtype is not None else None
        dt_str = dtype_to_name(dtype_norm) if dtype_norm is not None else None

        # Non-dim-0 reduction on multi-shard (or single-shard): keep output distributed on workers!
        if norm_dims is not None and 0 not in norm_dims and len(t.shape) >= 1:
            t_shape = tuple(int(d) for d in t.shape)
            if keepdim:
                out_shape = tuple(1 if i in norm_dims else s for i, s in enumerate(t_shape))
            else:
                out_shape = tuple(s for i, s in enumerate(t_shape) if i not in norm_dims)
            out_dtype = torch.bool if op == ReduceOp.ALL else (dtype_norm if dtype_norm is not None else t.dtype)
            if out is not None:
                out_shards = self._resolve_out_shards(
                    views, out, out_shape, out_dtype, input_sids={t_entry.storage_id}
                )
                if out_shards is None:
                    return None
            else:
                out_shards = self._make_shards_from_views(views)
            owner_pid = os.getpid()
            items = [
                (
                    v["shard"].worker_idx,
                    {
                        "cmd": RpcCommand.REDUCE_TO_SHARD,
                        "in_id": v["shard"].shard_id,
                        "in_view": v["view"],
                        "out_id": out_sh.shard_id,
                        "op": op,
                        "dim": norm_dims,
                        "keepdim": keepdim,
                        "dtype": dt_str,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": out_sh.start,
                        "end": out_sh.end,
                    },
                    b"",
                )
                for v, out_sh in zip(views, out_shards, strict=True)
            ]
            self._dispatch_rpc(items, fire_and_forget=True)
            if out is not None:
                return out
            return self._wrap_shards(out_shape, out_dtype, out_shards)

        # Single-shard full or dim-0 reduction
        if len(views) == 1:
            v = views[0]
            if out is not None:
                out_shape = tuple(int(d) for d in out.shape)
                # Compute expected output shape cleanly
                t_shape = tuple(int(d) for d in t.shape)
                if norm_dims is None:
                    exp_shape: tuple[int, ...] = ()
                elif keepdim:
                    exp_shape = tuple(1 if i in norm_dims else s for i, s in enumerate(t_shape))
                else:
                    exp_shape = tuple(s for i, s in enumerate(t_shape) if i not in norm_dims)
                exp_dtype = torch.bool if op == ReduceOp.ALL else (dtype_norm if dtype_norm is not None else t.dtype)
                out_entry = self._rebind_if_resized(out, self._get_entry(out))
                if not _is_densor(out) or out.dtype != exp_dtype or not self._is_base_view(out, out_entry):
                    return None
                if tuple(int(d) for d in out.shape) != exp_shape:
                    out.resize_(list(exp_shape))
                    new_sh = [ShardSpec(worker_idx=v["shard"].worker_idx, shard_id=next(self._shard_counter), start=0, end=exp_shape[0] if exp_shape else 0)]
                    out_entry = self._register_entry(out_entry.storage_id, exp_shape, dtype_to_name(exp_dtype), new_sh)
                if len(out_entry.shards) == 1 and out_entry.shards[0].worker_idx == v["shard"].worker_idx:
                    self._dispatch_rpc(
                        [
                            (
                                v["shard"].worker_idx,
                                {
                                    "cmd": RpcCommand.REDUCE_TO_SHARD,
                                    "in_id": v["shard"].shard_id,
                                    "in_view": v["view"],
                                    "out_id": out_entry.shards[0].shard_id,
                                    "op": op,
                                    "dim": norm_dims,
                                    "keepdim": keepdim,
                                    "dtype": dt_str,
                                    "session_id": self.session_id,
                                    "owner_pid": os.getpid(),
                                    "start": out_entry.shards[0].start,
                                    "end": out_entry.shards[0].end,
                                },
                                b"",
                            )
                        ],
                        fire_and_forget=True,
                    )
                    return out

            resp, raw = self._dispatch_rpc(
                [
                    (
                        v["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.REDUCE,
                            "in_id": v["shard"].shard_id,
                            "in_view": v["view"],
                            "op": op,
                            "dim": norm_dims,
                            "keepdim": keepdim,
                            "dtype": dt_str,
                        },
                        b"",
                    )
                ],
                fire_and_forget=False,
            )[0]
            res = unpack_tensor(raw, resp["shape"], resp["dtype"])
            if out is not None:
                return self._copy_cpu_to_out(res, out)
            return self._wrap_cpu_tensor(res)

        # Multi-shard full reduction or reduction touching dim 0
        worker_op = ReduceOp.SUM if op == ReduceOp.MEAN else op
        worker_dim = norm_dims
        worker_keepdim = True if norm_dims is not None else False
        items = [
            (
                v["shard"].worker_idx,
                {
                    "cmd": RpcCommand.REDUCE,
                    "in_id": v["shard"].shard_id,
                    "in_view": v["view"],
                    "op": worker_op,
                    "dim": worker_dim,
                    "keepdim": worker_keepdim,
                    "dtype": dt_str,
                },
                b"",
            )
            for v in views
        ]
        results = self._dispatch_rpc(items, fire_and_forget=False)
        partials = [unpack_tensor(raw, resp["shape"], resp["dtype"]) for resp, raw in results]
        if norm_dims is None:
            stacked = torch.stack(partials)
            if worker_op == ReduceOp.SUM:
                res = stacked.sum(dtype=dtype_norm)
            elif worker_op == ReduceOp.AMAX:
                res = stacked.amax()
            elif worker_op == ReduceOp.AMIN:
                res = stacked.amin()
            else:
                res = stacked.all()
            if op == ReduceOp.MEAN:
                res = res / t.numel()
        else:
            cat = torch.cat(partials, dim=0)
            if worker_op == ReduceOp.SUM:
                res = cat.sum(dim=0, keepdim=True, dtype=dtype_norm)
            elif worker_op == ReduceOp.AMAX:
                res = cat.amax(dim=0, keepdim=True)
            elif worker_op == ReduceOp.AMIN:
                res = cat.amin(dim=0, keepdim=True)
            else:
                res = cat.all(dim=0, keepdim=True)
            if op == ReduceOp.MEAN:
                denom = 1
                for d in norm_dims:
                    denom *= int(t.shape[d])
                res = res / denom
            if not keepdim:
                for d in sorted(norm_dims, reverse=True):
                    res = res.squeeze(d)
        if out is not None:
            return self._copy_cpu_to_out(res, out)
        return self._wrap_cpu_tensor(res)

    def _copy_cpu_to_out(self, res: torch.Tensor, out_t: torch.Tensor) -> torch.Tensor | None:
        """Resize ``out_t`` if needed and scatter ``res`` into ``out_t``.

        Args:
            res: Computed CPU result tensor.
            out_t: Caller-supplied destination densor tensor.

        Returns:
            Updated ``out_t``, or ``None`` if ``out_t`` is not a base densor view.
        """
        if not _is_densor(out_t):
            return None
        out_entry = self._rebind_if_resized(out_t, self._get_entry(out_t))
        if not self._is_base_view(out_t, out_entry):
            return None
        res_shape = tuple(int(d) for d in res.shape)
        if tuple(int(d) for d in out_t.shape) != res_shape:
            out_t.resize_(list(res_shape))
            new_shards = self._plan_shards(res_shape)
            out_entry = self._register_entry(
                out_entry.storage_id,
                res_shape,
                dtype_to_name(out_t.dtype),
                new_shards,
            )
        self._scatter_base_cpu(out_entry, res.to(dtype=out_t.dtype))
        return out_t

    def _handle_mm(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        bias: torch.Tensor | None = None,
        beta: Any = 1,
        alpha: Any = 1,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute distributed row-sharded ``mm`` / ``addmm`` and transposed-A partial ``mm``.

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
        a_views = self._resolve_shard_views(a)
        out_shape = (int(a.shape[0]), int(b.shape[1]))

        if a_views is None:
            # Handle A^T @ B where A's transposed rows (dim=1 of A) align with B's dim=0 shards
            a_t_views = self._resolve_transposed_2d_shard_views(a)
            b_views = self._resolve_shard_views(b) if _is_densor(b) else None
            if a_t_views is not None and b_views is not None and self._views_match_split(a_t_views, b_views):
                items = [
                    (
                        va["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.MM_PARTIAL,
                            "a_id": va["shard"].shard_id,
                            "b_id": vb["shard"].shard_id,
                            "a_view": va["view"],
                            "b_view": vb["view"],
                            "transpose_a": True,
                        },
                        b"",
                    )
                    for va, vb in zip(a_t_views, b_views, strict=True)
                ]
                results = self._dispatch_rpc(items, fire_and_forget=False)
                partials = [unpack_tensor(raw, resp["shape"], resp["dtype"]) for resp, raw in results]
                total = partials[0]
                for part in partials[1:]:
                    total = total + part
                if alpha != 1:
                    total = total * alpha
                if bias is not None:
                    bias_cpu = self._gather_cpu_tensor(bias) if _is_densor(bias) else bias.detach().to(Backend.CPU)
                    if bias_cpu.dtype != a.dtype:
                        bias_cpu = bias_cpu.to(a.dtype)
                    total = total + (bias_cpu * beta if beta != 1 else bias_cpu)
                if out is not None:
                    return self._copy_cpu_to_out(total, out)
                return self._wrap_cpu_tensor(total)
            return None

        a_entry = self._get_entry(a)
        input_sids = {a_entry.storage_id} | ({self._get_entry(b).storage_id} if _is_densor(b) else set())
        if out is not None:
            out_shards = self._resolve_out_shards(a_views, out, out_shape, a.dtype, input_sids=input_sids)
            if out_shards is None:
                return None
        else:
            out_shards = self._make_shards_from_views(a_views)

        b_views = self._resolve_shard_views(b) if _is_densor(b) else None
        bias_views = self._resolve_shard_views(bias) if (bias is not None and _is_densor(bias)) else None
        colocated_b = (
            b_views is not None
            and len(a_views) == 1
            and len(b_views) == 1
            and a_views[0]["shard"].worker_idx == b_views[0]["shard"].worker_idx
            and b.dtype == a.dtype
        )
        colocated_bias = bias is None or (
            bias_views is not None
            and len(bias_views) == 1
            and bias_views[0]["shard"].worker_idx == a_views[0]["shard"].worker_idx
            and not (bias.ndim == 2 and int(bias.shape[0]) > 1)
        )
        colocated = colocated_b and colocated_bias

        owner_pid = os.getpid()
        if colocated:
            assert b_views is not None
            va = a_views[0]
            vb = b_views[0]
            out_sh = out_shards[0]
            mm_req: dict[str, Any] = {
                "cmd": RpcCommand.MM,
                "op": MatmulOp.ADDMM if bias is not None else MatmulOp.MM,
                "a_id": va["shard"].shard_id,
                "b_id": vb["shard"].shard_id,
                "a_view": va["view"],
                "b_view": vb["view"],
                "out_id": out_sh.shard_id,
                "b_nbytes": 0,
                "session_id": self.session_id,
                "owner_pid": owner_pid,
                "start": out_sh.start,
                "end": out_sh.end,
            }
            if bias is not None:
                assert bias_views is not None
                vbias = bias_views[0]
                mm_req["bias_id"] = vbias["shard"].shard_id
                mm_req["bias_view"] = vbias["view"]
                mm_req["bias_nbytes"] = 0
                mm_req["beta"] = beta
                mm_req["alpha"] = alpha
            items = [(va["shard"].worker_idx, mm_req, b"")]
            self._dispatch_rpc(items, fire_and_forget=True)
            if out is not None:
                return out
            return self._wrap_shards(out_shape, a.dtype, out_shards)

        b_cpu = self._gather_cpu_tensor(b) if _is_densor(b) else b.detach().to(Backend.CPU)
        if b_cpu.dtype != a.dtype:
            b_cpu = b_cpu.to(a.dtype)
        b_raw = pack_tensor(b_cpu)

        bias_raw = b""
        bias_shape: list[int] | None = None
        bias_dtype: str | None = None
        op_kind = MatmulOp.MM
        if bias is not None:
            op_kind = MatmulOp.ADDMM
            bias_cpu = self._gather_cpu_tensor(bias) if _is_densor(bias) else bias.detach().to(Backend.CPU)
            if bias_cpu.dtype != a.dtype:
                bias_cpu = bias_cpu.to(a.dtype)
            # If bias is 2D with rows > 1, fall back to CPU so row-broadcasting stays exact
            if bias_cpu.ndim == 2 and bias_cpu.shape[0] > 1:
                return None
            bias_raw = pack_tensor(bias_cpu)
            bias_shape = list(bias_cpu.shape)
            bias_dtype = dtype_to_name(bias_cpu.dtype)

        payload = b_raw + bias_raw
        items = [
            (
                va["shard"].worker_idx,
                {
                    "cmd": RpcCommand.MM,
                    "op": op_kind,
                    "a_id": va["shard"].shard_id,
                    "a_view": va["view"],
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
            for va, out_sh in zip(a_views, out_shards, strict=True)
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        if out is not None:
            return out
        return self._wrap_shards(out_shape, a.dtype, out_shards)

    def _handle_cat(self, tensors: list[torch.Tensor] | tuple[torch.Tensor, ...], dim: int = 0, out: torch.Tensor | None = None) -> torch.Tensor | None:
        """Execute distributed concatenation across workers (zero-comm for ``dim != 0``).

        Args:
            tensors: Sequence of input tensors to concatenate.
            dim: Concatenation axis.
            out: Optional destination ``out=`` tensor.

        Returns:
            Concatenated densor tensor, or ``None`` if preconditions require fallback.
        """
        if not tensors or not all(_is_densor(t) for t in tensors):
            return None
        first = tensors[0]
        if first.ndim == 0:
            return None
        norm_dim = dim % first.ndim
        out_dtype = first.dtype
        if any(t.dtype != out_dtype for t in tensors):
            return None

        resolved_list = [self._resolve_shard_views(t) for t in tensors]
        if norm_dim != 0 and all(v is not None for v in resolved_list):
            v0 = resolved_list[0]
            assert v0 is not None
            if all(v is not None and self._views_match_split(v0, v) for v in resolved_list[1:]):
                out_shape_l = list(int(d) for d in first.shape)
                out_shape_l[norm_dim] = sum(int(t.shape[norm_dim]) for t in tensors)
                out_shape = tuple(out_shape_l)
                sids = {self._get_entry(t).storage_id for t in tensors}
                if out is not None:
                    out_shards = self._resolve_out_shards(v0, out, out_shape, out_dtype, input_sids=sids)
                    if out_shards is None:
                        return None
                else:
                    out_shards = self._make_shards_from_views(v0)
                owner_pid = os.getpid()
                items = [
                    (
                        v0[w_idx]["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.CAT,
                            "in_ids": [v[w_idx]["shard"].shard_id for v in resolved_list if v is not None],
                            "in_views": [v[w_idx]["view"] for v in resolved_list if v is not None],
                            "out_id": out_sh.shard_id,
                            "dim": norm_dim,
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": out_sh.start,
                            "end": out_sh.end,
                        },
                        b"",
                    )
                    for w_idx, out_sh in enumerate(out_shards)
                ]
                self._dispatch_rpc(items, fire_and_forget=True)
                if out is not None:
                    return out
                return self._wrap_shards(out_shape, out_dtype, out_shards)

        # Single-worker dim-0 concat stays on worker
        if all(v is not None and len(v) == 1 for v in resolved_list):
            v0_single = resolved_list[0]
            assert v0_single is not None
            w0 = v0_single[0]["shard"].worker_idx
            if all(v[0]["shard"].worker_idx == w0 for v in resolved_list if v is not None) and len(self._get_cluster().workers) == 1:
                out_shape_l = list(int(d) for d in first.shape)
                out_shape_l[norm_dim] = sum(int(t.shape[norm_dim]) for t in tensors)
                out_shape = tuple(out_shape_l)
                sids = {self._get_entry(t).storage_id for t in tensors}
                v0 = resolved_list[0]
                assert v0 is not None
                single_ref = [{"shard": v0[0]["shard"], "view": None, "start": 0, "end": out_shape[0]}]
                if out is not None:
                    out_shards = self._resolve_out_shards(single_ref, out, out_shape, out_dtype, input_sids=sids)
                    if out_shards is None:
                        return None
                else:
                    out_shards = self._make_shards_from_views(single_ref)
                self._dispatch_rpc(
                    [
                        (
                            w0,
                            {
                                "cmd": RpcCommand.CAT,
                                "in_ids": [v[0]["shard"].shard_id for v in resolved_list if v is not None],
                                "in_views": [v[0]["view"] for v in resolved_list if v is not None],
                                "out_id": out_shards[0].shard_id,
                                "dim": norm_dim,
                                "session_id": self.session_id,
                                "owner_pid": os.getpid(),
                                "start": out_shards[0].start,
                                "end": out_shards[0].end,
                            },
                            b"",
                        )
                    ],
                    fire_and_forget=True,
                )
                if out is not None:
                    return out
                return self._wrap_shards(out_shape, out_dtype, out_shards)

        # Native dim-0 / cross-shard concat without hitting _cpu_fallback
        cpu_parts = [self._gather_cpu_tensor(t) for t in tensors]
        res = torch.cat(cpu_parts, dim=norm_dim)
        if out is not None:
            return self._copy_cpu_to_out(res, out)
        return self._wrap_cpu_tensor(res)

    def _handle_index_select(
        self,
        self_t: torch.Tensor,
        dim: int,
        index: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute distributed ``aten::index_select`` (zero-comm for ``dim != 0`` or sharded lookup).

        Args:
            self_t: Source densor tensor.
            dim: Axis along which elements are selected.
            index: 1-D integer index tensor (densor or CPU).
            out: Optional destination ``out=`` tensor.

        Returns:
            Selected densor tensor, or ``None`` if CPU fallback is needed.
        """
        if not _is_densor(self_t) or self_t.ndim == 0 or index.ndim != 1:
            return None
        views = self._resolve_shard_views(self_t)
        if views is None:
            return None
        norm_dim = dim % self_t.ndim
        t_shape = tuple(int(d) for d in self_t.shape)
        out_shape_l = list(t_shape)
        out_shape_l[norm_dim] = int(index.numel())
        out_shape = tuple(out_shape_l)
        idx_cpu = self._gather_cpu_tensor(index) if _is_densor(index) else index.detach().to(Backend.CPU)
        if idx_cpu.dtype not in (torch.int64, torch.int32):
            return None
        idx_raw = pack_tensor(idx_cpu)
        owner_pid = os.getpid()

        if norm_dim != 0 or len(views) == 1:
            sids = {self._get_entry(self_t).storage_id} | ({self._get_entry(index).storage_id} if _is_densor(index) else set())
            if norm_dim != 0:
                ref_views = views
            else:
                ref_views = [{"shard": views[0]["shard"], "view": None, "start": 0, "end": out_shape[0]}]
            if out is not None:
                out_shards = self._resolve_out_shards(ref_views, out, out_shape, self_t.dtype, input_sids=sids)
                if out_shards is None:
                    return None
            else:
                out_shards = self._make_shards_from_views(ref_views)
            items = [
                (
                    v["shard"].worker_idx,
                    {
                        "cmd": RpcCommand.INDEX_SELECT,
                        "mode": IndexSelectMode.LOCAL,
                        "in_id": v["shard"].shard_id,
                        "in_view": v["view"],
                        "out_id": out_sh.shard_id,
                        "dim": norm_dim,
                        "index_id": None,
                        "index_shape": list(idx_cpu.shape),
                        "index_dtype": dtype_to_name(idx_cpu.dtype),
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": out_sh.start,
                        "end": out_sh.end,
                    },
                    idx_raw,
                )
                for v, out_sh in zip(views, out_shards, strict=True)
            ]
            self._dispatch_rpc(items, fire_and_forget=True)
            if out is not None:
                return out
            return self._wrap_shards(out_shape, self_t.dtype, out_shards)

        # Multi-shard dim == 0 index_select: run masked lookup per shard and sum partials
        if any(v["view"] is not None for v in views):
            return None
        items = [
            (
                v["shard"].worker_idx,
                {
                    "cmd": RpcCommand.INDEX_SELECT,
                    "mode": IndexSelectMode.VOCAB_PARTIAL,
                    "in_id": v["shard"].shard_id,
                    "row_start": v["start"],
                    "row_end": v["end"],
                    "padding_idx": -1,
                    "index_id": None,
                    "index_shape": list(idx_cpu.shape),
                    "index_dtype": dtype_to_name(idx_cpu.dtype),
                },
                idx_raw,
            )
            for v in views
        ]
        results = self._dispatch_rpc(items, fire_and_forget=False)
        partials = [unpack_tensor(raw, resp["shape"], resp["dtype"]) for resp, raw in results]
        total = partials[0]
        for part in partials[1:]:
            total = total + part
        if out is not None:
            return self._copy_cpu_to_out(total, out)
        return self._wrap_cpu_tensor(total)

    def _handle_embedding(
        self,
        weight: torch.Tensor,
        indices: torch.Tensor,
        padding_idx: int = -1,
        scale_grad_by_freq: bool = False,
        sparse: bool = False,
    ) -> torch.Tensor | None:
        """Execute distributed ``aten::embedding`` lookup across vocab shards.

        Args:
            weight: 2-D embedding table ``[V, D]`` on densor.
            indices: Integer token index tensor (densor or CPU).
            padding_idx: Optional padded token ID zeroed in output.
            scale_grad_by_freq: Unused in forward; accepted for schema parity.
            sparse: Sparse gradient flag (falls back if ``True``).

        Returns:
            Embedded tensor ``[*indices.shape, D]`` on densor, or ``None``.
        """
        del scale_grad_by_freq
        if sparse or not _is_densor(weight) or weight.ndim != 2:
            return None
        w_views = self._resolve_shard_views(weight)
        if w_views is None or any(v["view"] is not None for v in w_views):
            return None

        idx_shape = tuple(int(d) for d in indices.shape)
        out_shape = (*idx_shape, int(weight.shape[1]))
        idx_cpu = self._gather_cpu_tensor(indices) if _is_densor(indices) else indices.detach().to(Backend.CPU)
        if idx_cpu.dtype not in (torch.int64, torch.int32):
            idx_cpu = idx_cpu.to(torch.int64)
        idx_flat = idx_cpu.reshape(-1)
        idx_raw = pack_tensor(idx_flat)
        n_workers = len(self._get_cluster().workers)

        if len(w_views) == 1 and n_workers == 1:
            sh = w_views[0]["shard"]
            out_shards = [
                ShardSpec(
                    worker_idx=sh.worker_idx,
                    shard_id=next(self._shard_counter),
                    start=0,
                    end=out_shape[0] if len(out_shape) >= 1 else 0,
                )
            ]
            idx_orig_raw = pack_tensor(idx_cpu)
            self._dispatch_rpc(
                [
                    (
                        sh.worker_idx,
                        {
                            "cmd": RpcCommand.INDEX_SELECT,
                            "mode": IndexSelectMode.LOCAL,
                            "is_embedding": True,
                            "padding_idx": int(padding_idx),
                            "in_id": sh.shard_id,
                            "out_id": out_shards[0].shard_id,
                            "index_id": None,
                            "index_shape": list(idx_cpu.shape),
                            "index_dtype": dtype_to_name(idx_cpu.dtype),
                            "session_id": self.session_id,
                            "owner_pid": os.getpid(),
                            "start": out_shards[0].start,
                            "end": out_shards[0].end,
                        },
                        idx_orig_raw,
                    )
                ],
                fire_and_forget=True,
            )
            return self._wrap_shards(out_shape, weight.dtype, out_shards)

        items = [
            (
                v["shard"].worker_idx,
                {
                    "cmd": RpcCommand.INDEX_SELECT,
                    "mode": IndexSelectMode.VOCAB_PARTIAL,
                    "in_id": v["shard"].shard_id,
                    "row_start": v["start"],
                    "row_end": v["end"],
                    "padding_idx": int(padding_idx),
                    "index_id": None,
                    "index_shape": list(idx_flat.shape),
                    "index_dtype": dtype_to_name(idx_flat.dtype),
                },
                idx_raw,
            )
            for v in w_views
        ]
        results = self._dispatch_rpc(items, fire_and_forget=False)
        partials = [unpack_tensor(raw, resp["shape"], resp["dtype"]) for resp, raw in results]
        total = partials[0]
        for part in partials[1:]:
            total = total + part
        return self._wrap_cpu_tensor(total.reshape(out_shape))

    def _handle_embedding_dense_backward(
        self,
        grad_output: torch.Tensor,
        indices: torch.Tensor,
        num_weights: int,
        padding_idx: int,
        scale_grad_by_freq: bool,
    ) -> torch.Tensor | None:
        """Execute distributed ``aten::embedding_dense_backward`` into sharded ``grad_weight``.

        Args:
            grad_output: Upstream activation gradient ``[*indices.shape, D]``.
            indices: Integer token index tensor from forward pass.
            num_weights: Vocabulary size ``V``.
            padding_idx: Padding token ID ignored in gradient accumulation.
            scale_grad_by_freq: Divide each token gradient by its batch frequency.

        Returns:
            Sharded ``grad_weight`` tensor ``[V, D]`` on densor, or ``None``.
        """
        if not _is_densor(grad_output) or grad_output.ndim < 1:
            return None
        g_views = self._resolve_shard_views(grad_output)
        if g_views is None:
            return None

        v_size = int(num_weights)
        d_size = int(grad_output.shape[-1])
        idx_cpu = self._gather_cpu_tensor(indices) if _is_densor(indices) else indices.detach().to(Backend.CPU)
        if idx_cpu.dtype not in (torch.int64, torch.int32):
            idx_cpu = idx_cpu.to(torch.int64)

        freq_cpu: torch.Tensor | None = None
        if scale_grad_by_freq:
            idx_flat = idx_cpu.reshape(-1)
            valid = (idx_flat >= 0) & (idx_flat < v_size)
            counts = torch.bincount(torch.where(valid, idx_flat, torch.zeros_like(idx_flat)), minlength=v_size)
            freq_cpu = counts[torch.where(valid, idx_flat, torch.zeros_like(idx_flat))].clamp(min=1).reshape(idx_cpu.shape)

        out_shape = (v_size, d_size)
        out_shards = self._plan_shards(out_shape)

        # Fast path: single-worker single-shard grad_output and single-shard grad_weight
        if len(g_views) == 1 and len(out_shards) == 1 and g_views[0]["shard"].worker_idx == out_shards[0].worker_idx:
            gv = g_views[0]
            osh = out_shards[0]
            idx_raw = pack_tensor(idx_cpu)
            self._dispatch_rpc(
                [
                    (
                        osh.worker_idx,
                        {
                            "cmd": RpcCommand.EMBEDDING_BWD,
                            "direct_local": True,
                            "grad_id": gv["shard"].shard_id,
                            "grad_view": gv["view"],
                            "out_id": osh.shard_id,
                            "index_id": None,
                            "index_shape": list(idx_cpu.shape),
                            "index_dtype": dtype_to_name(idx_cpu.dtype),
                            "index_nbytes": len(idx_raw),
                            "freq_nbytes": 0,
                            "row_start": 0,
                            "row_end": v_size,
                            "padding_idx": int(padding_idx),
                            "scale_grad_by_freq": bool(scale_grad_by_freq),
                            "session_id": self.session_id,
                            "owner_pid": os.getpid(),
                            "start": osh.start,
                            "end": osh.end,
                        },
                        idx_raw,
                    )
                ],
                fire_and_forget=True,
            )
            return self._wrap_shards(out_shape, grad_output.dtype, out_shards)

        # Distributed path: each batch shard computes local partial gradients for each target vocab shard
        items: list[tuple[int, dict[str, Any], bytes]] = []
        item_target_idx: list[int] = []
        for gv in g_views:
            idx_slice = idx_cpu[gv["start"] : gv["end"]]
            idx_raw = pack_tensor(idx_slice)
            freq_raw = b""
            freq_shape: list[int] | None = None
            freq_dtype: str | None = None
            if freq_cpu is not None:
                f_slice = freq_cpu[gv["start"] : gv["end"]]
                freq_raw = pack_tensor(f_slice)
                freq_shape = list(f_slice.shape)
                freq_dtype = dtype_to_name(f_slice.dtype)
            payload = idx_raw + freq_raw
            for o_idx, osh in enumerate(out_shards):
                in_slice = (idx_slice >= osh.start) & (idx_slice < osh.end)
                if padding_idx >= 0:
                    in_slice = in_slice & (idx_slice != padding_idx)
                if not bool(in_slice.any()):
                    continue
                items.append(
                    (
                        gv["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.EMBEDDING_BWD,
                            "direct_local": False,
                            "grad_id": gv["shard"].shard_id,
                            "grad_view": gv["view"],
                            "index_id": None,
                            "index_shape": list(idx_slice.shape),
                            "index_dtype": dtype_to_name(idx_slice.dtype),
                            "index_nbytes": len(idx_raw),
                            "freq_shape": freq_shape,
                            "freq_dtype": freq_dtype,
                            "freq_nbytes": len(freq_raw),
                            "row_start": osh.start,
                            "row_end": osh.end,
                            "padding_idx": int(padding_idx),
                            "scale_grad_by_freq": bool(scale_grad_by_freq),
                        },
                        payload,
                    )
                )
                item_target_idx.append(o_idx)

        shard_partials: list[torch.Tensor | None] = [None] * len(out_shards)
        if items:
            results = self._dispatch_rpc(items, fire_and_forget=False)
            for o_idx, (resp, raw) in zip(item_target_idx, results, strict=True):
                part = unpack_tensor(raw, resp["shape"], resp["dtype"])
                cur = shard_partials[o_idx]
                shard_partials[o_idx] = part if cur is None else (cur + part)

        grad_t = self._wrap_shards(out_shape, grad_output.dtype, out_shards)
        grad_entry = self._get_entry(grad_t)
        put_items: list[tuple[int, dict[str, Any], bytes]] = []
        owner_pid = os.getpid()
        for o_idx, osh in enumerate(out_shards):
            part = shard_partials[o_idx]
            if part is None:
                part = torch.zeros((osh.end - osh.start, d_size), dtype=grad_output.dtype)
            raw = pack_tensor(part)
            put_items.append(
                (
                    osh.worker_idx,
                    {
                        "cmd": RpcCommand.PUT,
                        "shard_id": osh.shard_id,
                        "shape": list(part.shape),
                        "dtype": dtype_to_name(part.dtype),
                        "storage_id": grad_entry.storage_id,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": osh.start,
                        "end": osh.end,
                    },
                    raw,
                )
            )
        self._dispatch_rpc(put_items, fire_and_forget=False)
        return grad_t

    def _handle_native_layer_norm(
        self,
        input_t: torch.Tensor,
        normalized_shape: list[int] | tuple[int, ...],
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Execute distributed ``aten::native_layer_norm`` across non-sharded trailing axes.

        Args:
            input_t: Input densor tensor.
            normalized_shape: Normalized trailing shape dimensions.
            weight: Optional affine scale parameter.
            bias: Optional affine bias parameter.
            eps: Numerical stability epsilon.

        Returns:
            Tuple of ``(output, mean, rstd)`` densor tensors, or ``None``.
        """
        if not _is_densor(input_t):
            return None
        views = self._resolve_shard_views(input_t)
        if views is None:
            return None
        norm_shape = [int(d) for d in normalized_shape]
        batch_ndim = input_t.ndim - len(norm_shape)
        if batch_ndim < 0 or (len(views) > 1 and batch_ndim == 0):
            return None

        in_shape = tuple(int(d) for d in input_t.shape)
        stat_shape = (*in_shape[:batch_ndim], *((1,) * len(norm_shape)))
        w_raw = b""
        w_shape: list[int] | None = None
        w_dtype: str | None = None
        if weight is not None:
            w_cpu = self._gather_cpu_tensor(weight) if _is_densor(weight) else weight.detach().to(Backend.CPU)
            w_raw = pack_tensor(w_cpu)
            w_shape = list(w_cpu.shape)
            w_dtype = dtype_to_name(w_cpu.dtype)
        b_raw = b""
        b_shape: list[int] | None = None
        b_dtype: str | None = None
        if bias is not None:
            b_cpu = self._gather_cpu_tensor(bias) if _is_densor(bias) else bias.detach().to(Backend.CPU)
            b_raw = pack_tensor(b_cpu)
            b_shape = list(b_cpu.shape)
            b_dtype = dtype_to_name(b_cpu.dtype)

        out_shards = self._make_shards_from_views(views)
        mean_shards = self._make_shards_from_views(views)
        rstd_shards = self._make_shards_from_views(views)
        payload = w_raw + b_raw
        owner_pid = os.getpid()
        items = [
            (
                v["shard"].worker_idx,
                {
                    "cmd": RpcCommand.LAYER_NORM_FWD,
                    "in_id": v["shard"].shard_id,
                    "in_view": v["view"],
                    "out_id": osh.shard_id,
                    "mean_id": msh.shard_id,
                    "rstd_id": rsh.shard_id,
                    "normalized_shape": norm_shape,
                    "eps": float(eps),
                    "weight_shape": w_shape,
                    "weight_dtype": w_dtype,
                    "weight_nbytes": len(w_raw),
                    "bias_shape": b_shape,
                    "bias_dtype": b_dtype,
                    "bias_nbytes": len(b_raw),
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": osh.start,
                    "end": osh.end,
                },
                payload,
            )
            for v, osh, msh, rsh in zip(views, out_shards, mean_shards, rstd_shards, strict=True)
        ]
        need_dtype_probe = input_t.dtype in (torch.float16, torch.bfloat16)
        results = self._dispatch_rpc(items, fire_and_forget=not need_dtype_probe)
        if need_dtype_probe:
            mean_dt = name_to_dtype(str(results[0][0]["mean_dtype"]))
            rstd_dt = name_to_dtype(str(results[0][0]["rstd_dtype"]))
        else:
            mean_dt = input_t.dtype
            rstd_dt = input_t.dtype
        out_t = self._wrap_shards(in_shape, input_t.dtype, out_shards)
        mean_t = self._wrap_shards(stat_shape, mean_dt, mean_shards)
        rstd_t = self._wrap_shards(stat_shape, rstd_dt, rstd_shards)
        return out_t, mean_t, rstd_t

    def _handle_native_layer_norm_backward(
        self,
        grad_out: torch.Tensor,
        input_t: torch.Tensor,
        normalized_shape: list[int] | tuple[int, ...],
        mean: torch.Tensor,
        rstd: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        output_mask: list[bool] | tuple[bool, bool, bool],
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None:
        """Execute distributed ``aten::native_layer_norm_backward`` on worker shards.

        Args:
            grad_out: Upstream gradient tensor.
            input_t: Forward input tensor.
            normalized_shape: Normalized trailing shape dimensions.
            mean: Saved mean tensor from forward pass.
            rstd: Saved inverse standard deviation tensor from forward pass.
            weight: Optional affine scale parameter.
            bias: Optional affine bias parameter.
            output_mask: Three-element mask ``[need_x, need_w, need_b]``.

        Returns:
            Tuple of ``(grad_input, grad_weight, grad_bias)``, or ``None``.
        """
        if not (_is_densor(grad_out) and _is_densor(input_t) and _is_densor(mean) and _is_densor(rstd)):
            return None
        g_views = self._resolve_shard_views(grad_out)
        x_views = self._resolve_shard_views(input_t)
        m_views = self._resolve_shard_views(mean)
        r_views = self._resolve_shard_views(rstd)
        if g_views is None or x_views is None or m_views is None or r_views is None:
            return None
        if not (
            self._views_match_split(x_views, g_views)
            and self._views_match_split(x_views, m_views)
            and self._views_match_split(x_views, r_views)
        ):
            return None

        norm_shape = [int(d) for d in normalized_shape]
        mask = [bool(m) for m in output_mask]
        need_x, need_w, need_b = mask[0], mask[1] and weight is not None, mask[2] and bias is not None

        w_raw = b""
        w_shape: list[int] | None = None
        w_dtype: str | None = None
        if weight is not None:
            w_cpu = self._gather_cpu_tensor(weight) if _is_densor(weight) else weight.detach().to(Backend.CPU)
            w_raw = pack_tensor(w_cpu)
            w_shape = list(w_cpu.shape)
            w_dtype = dtype_to_name(w_cpu.dtype)
        b_raw = b""
        b_shape: list[int] | None = None
        b_dtype: str | None = None
        if bias is not None:
            b_cpu = self._gather_cpu_tensor(bias) if _is_densor(bias) else bias.detach().to(Backend.CPU)
            b_raw = pack_tensor(b_cpu)
            b_shape = list(b_cpu.shape)
            b_dtype = dtype_to_name(b_cpu.dtype)

        gx_shards = self._make_shards_from_views(x_views) if need_x else None
        payload = w_raw + b_raw
        owner_pid = os.getpid()
        items = [
            (
                vx["shard"].worker_idx,
                {
                    "cmd": RpcCommand.LAYER_NORM_BWD,
                    "grad_id": vg["shard"].shard_id,
                    "grad_view": vg["view"],
                    "in_id": vx["shard"].shard_id,
                    "in_view": vx["view"],
                    "mean_id": vm["shard"].shard_id,
                    "mean_view": vm["view"],
                    "rstd_id": vr["shard"].shard_id,
                    "rstd_view": vr["view"],
                    "grad_in_id": gx_shards[idx].shard_id if gx_shards is not None else None,
                    "normalized_shape": norm_shape,
                    "output_mask": [need_x, need_w, need_b],
                    "weight_shape": w_shape,
                    "weight_dtype": w_dtype,
                    "weight_nbytes": len(w_raw),
                    "bias_shape": b_shape,
                    "bias_dtype": b_dtype,
                    "bias_nbytes": len(b_raw),
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": gx_shards[idx].start if gx_shards is not None else vx["start"],
                    "end": gx_shards[idx].end if gx_shards is not None else vx["end"],
                },
                payload,
            )
            for idx, (vg, vx, vm, vr) in enumerate(zip(g_views, x_views, m_views, r_views, strict=True))
        ]
        need_sync = need_w or need_b
        results = self._dispatch_rpc(items, fire_and_forget=not need_sync)

        gx_t = self._wrap_shards(tuple(int(d) for d in input_t.shape), input_t.dtype, gx_shards) if gx_shards is not None else None
        gw_t: torch.Tensor | None = None
        gb_t: torch.Tensor | None = None
        if need_sync:
            gw_parts: list[torch.Tensor] = []
            gb_parts: list[torch.Tensor] = []
            for resp, raw in results:
                off = 0
                gw_n = int(resp.get("gw_nbytes", 0))
                if gw_n > 0:
                    gw_parts.append(unpack_tensor(raw[off : off + gw_n], resp["gw_shape"], resp["gw_dtype"]))
                    off += gw_n
                gb_n = int(resp.get("gb_nbytes", 0))
                if gb_n > 0:
                    gb_parts.append(unpack_tensor(raw[off : off + gb_n], resp["gb_shape"], resp["gb_dtype"]))
            if need_w and gw_parts:
                gw_sum = gw_parts[0]
                for p in gw_parts[1:]:
                    gw_sum = gw_sum + p
                gw_t = self._wrap_cpu_tensor(gw_sum)
            if need_b and gb_parts:
                gb_sum = gb_parts[0]
                for p in gb_parts[1:]:
                    gb_sum = gb_sum + p
                gb_t = self._wrap_cpu_tensor(gb_sum)
        return gx_t, gw_t, gb_t

    def _handle_rms_norm_fwd(
        self,
        input_t: torch.Tensor,
        normalized_shape: list[int] | tuple[int, ...],
        weight: torch.Tensor | None,
        eps: float | None,
        *,
        need_rstd: bool,
    ) -> tuple[bool, tuple[torch.Tensor, torch.Tensor | None] | None]:
        """Execute distributed ``aten::rms_norm`` forward on worker shards.

        Args:
            input_t: Input densor tensor.
            normalized_shape: Normalized trailing shape dimensions.
            weight: Optional scale weight tensor.
            eps: Optional epsilon value.
            need_rstd: Whether to allocate and store ``rstd`` for autograd backward.

        Returns:
            Tuple of ``(handled, (output, rstd_or_none))``.
        """
        if not _is_densor(input_t):
            return False, None
        views = self._resolve_shard_views(input_t)
        if views is None:
            return False, None
        norm_shape = [int(d) for d in normalized_shape]
        batch_ndim = input_t.ndim - len(norm_shape)
        if batch_ndim < 0 or (len(views) > 1 and batch_ndim == 0):
            return False, None

        w_raw = b""
        w_shape: list[int] | None = None
        w_dtype: str | None = None
        if weight is not None:
            w_cpu = self._gather_cpu_tensor(weight) if _is_densor(weight) else weight.detach().to(Backend.CPU)
            w_raw = pack_tensor(w_cpu)
            w_shape = list(w_cpu.shape)
            w_dtype = dtype_to_name(w_cpu.dtype)

        in_shape = tuple(int(d) for d in input_t.shape)
        out_shards = self._make_shards_from_views(views)
        rstd_shards = self._make_shards_from_views(views) if need_rstd else None
        owner_pid = os.getpid()
        items = [
            (
                v["shard"].worker_idx,
                {
                    "cmd": RpcCommand.RMS_NORM_FWD,
                    "in_id": v["shard"].shard_id,
                    "in_view": v["view"],
                    "out_id": out_shards[idx].shard_id,
                    "rstd_id": rstd_shards[idx].shard_id if rstd_shards is not None else None,
                    "normalized_shape": norm_shape,
                    "eps": float(eps) if eps is not None else None,
                    "weight_shape": w_shape,
                    "weight_dtype": w_dtype,
                    "weight_nbytes": len(w_raw),
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": out_shards[idx].start,
                    "end": out_shards[idx].end,
                },
                w_raw,
            )
            for idx, v in enumerate(views)
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        out_t = self._wrap_shards(in_shape, input_t.dtype, out_shards)
        rstd_t: torch.Tensor | None = None
        if rstd_shards is not None:
            rstd_shape = (*in_shape[:batch_ndim], *((1,) * len(norm_shape)))
            rstd_t = self._wrap_shards(rstd_shape, torch.float32, rstd_shards)
        return True, (out_t, rstd_t)

    def _handle_rms_norm_bwd(
        self,
        grad_out: torch.Tensor,
        input_t: torch.Tensor,
        rstd: torch.Tensor,
        normalized_shape: tuple[int, ...],
        weight: torch.Tensor | None,
        *,
        need_x: bool,
        need_w: bool,
    ) -> tuple[bool, tuple[torch.Tensor | None, torch.Tensor | None]]:
        """Execute distributed ``rms_norm`` backward across worker shards.

        Args:
            grad_out: Upstream gradient tensor.
            input_t: Forward input tensor.
            rstd: Saved float32 ``rstd`` tensor from forward.
            normalized_shape: Normalized trailing shape dimensions.
            weight: Optional forward weight tensor.
            need_x: Whether input gradient is required.
            need_w: Whether weight gradient is required.

        Returns:
            Tuple of ``(handled, (grad_input_or_none, grad_weight_or_none))``.
        """
        g_views = self._resolve_shard_views(grad_out)
        x_views = self._resolve_shard_views(input_t)
        r_views = self._resolve_shard_views(rstd)
        if g_views is None or x_views is None or r_views is None:
            return False, (None, None)
        if not (self._views_match_split(x_views, g_views) and self._views_match_split(x_views, r_views)):
            return False, (None, None)

        w_raw = b""
        w_shape: list[int] | None = None
        w_dtype: str | None = None
        if weight is not None:
            w_cpu = self._gather_cpu_tensor(weight) if _is_densor(weight) else weight.detach().to(Backend.CPU)
            w_raw = pack_tensor(w_cpu)
            w_shape = list(w_cpu.shape)
            w_dtype = dtype_to_name(w_cpu.dtype)

        gx_shards = self._make_shards_from_views(x_views) if need_x else None
        need_w_eff = need_w and weight is not None
        owner_pid = os.getpid()
        items = [
            (
                vx["shard"].worker_idx,
                {
                    "cmd": RpcCommand.RMS_NORM_BWD,
                    "grad_id": vg["shard"].shard_id,
                    "grad_view": vg["view"],
                    "in_id": vx["shard"].shard_id,
                    "in_view": vx["view"],
                    "rstd_id": vr["shard"].shard_id,
                    "rstd_view": vr["view"],
                    "grad_in_id": gx_shards[idx].shard_id if gx_shards is not None else None,
                    "normalized_shape": list(normalized_shape),
                    "need_x": need_x,
                    "need_w": need_w_eff,
                    "weight_shape": w_shape,
                    "weight_dtype": w_dtype,
                    "weight_nbytes": len(w_raw),
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": gx_shards[idx].start if gx_shards is not None else vx["start"],
                    "end": gx_shards[idx].end if gx_shards is not None else vx["end"],
                },
                w_raw,
            )
            for idx, (vg, vx, vr) in enumerate(zip(g_views, x_views, r_views, strict=True))
        ]
        results = self._dispatch_rpc(items, fire_and_forget=not need_w_eff)
        gx_t = self._wrap_shards(tuple(int(d) for d in input_t.shape), input_t.dtype, gx_shards) if gx_shards is not None else None
        gw_t: torch.Tensor | None = None
        if need_w_eff and weight is not None:
            gw_parts = [unpack_tensor(raw, resp["gw_shape"], resp["gw_dtype"]) for resp, raw in results if int(resp.get("gw_nbytes", 0)) > 0]
            if gw_parts:
                gw_sum = gw_parts[0]
                for p in gw_parts[1:]:
                    gw_sum = gw_sum + p
                gw_t = self._wrap_cpu_tensor(gw_sum.to(dtype=weight.dtype))
        return True, (gx_t, gw_t)

    def _handle_softmax(
        self,
        self_t: torch.Tensor,
        dim: int,
        half_to_float: bool = False,
        *,
        log: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute distributed ``_softmax`` / ``_log_softmax`` on worker shards.

        Args:
            self_t: Input densor tensor.
            dim: Reduction axis.
            half_to_float: Cast fp16/bf16 outputs to fp32 when ``True``.
            log: Compute log-softmax when ``True``, else softmax.
            out: Optional destination ``out=`` tensor.

        Returns:
            Output densor tensor, or ``None`` if CPU fallback is needed.
        """
        if not _is_densor(self_t) or self_t.ndim == 0:
            return None
        views = self._resolve_shard_views(self_t)
        if views is None:
            return None
        norm_dim = dim % self_t.ndim
        out_dtype = torch.float32 if (half_to_float and self_t.dtype in (torch.float16, torch.bfloat16)) else self_t.dtype
        shape_t = tuple(int(d) for d in self_t.shape)

        if len(views) == 1 or norm_dim != 0:
            sids = {self._get_entry(self_t).storage_id}
            if out is not None:
                out_shards = self._resolve_out_shards(views, out, shape_t, out_dtype, input_sids=sids)
                if out_shards is None:
                    return None
            else:
                out_shards = self._make_shards_from_views(views)
            owner_pid = os.getpid()
            items = [
                (
                    v["shard"].worker_idx,
                    {
                        "cmd": RpcCommand.SOFTMAX,
                        "in_id": v["shard"].shard_id,
                        "in_view": v["view"],
                        "out_id": out_sh.shard_id,
                        "dim": norm_dim,
                        "half_to_float": bool(half_to_float),
                        "log": log,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": out_sh.start,
                        "end": out_sh.end,
                    },
                    b"",
                )
                for v, out_sh in zip(views, out_shards, strict=True)
            ]
            self._dispatch_rpc(items, fire_and_forget=True)
            if out is not None:
                return out
            return self._wrap_shards(shape_t, out_dtype, out_shards)

        # Distributed 2-pass softmax along dim == 0
        x_op = self_t.to(torch.float32) if out_dtype != self_t.dtype else self_t
        max_val = self._handle_reduce(x_op, ReduceOp.AMAX, dim=[0], keepdim=True)
        if max_val is None:
            return None
        shifted = x_op - max_val
        exps = torch.exp(shifted)
        sum_exp = exps.sum(dim=0, keepdim=True)
        res = (shifted - torch.log(sum_exp)) if log else (exps / sum_exp)
        if out is not None:
            return self._handle_copy_from(res, out)
        return res

    def _handle_softmax_bwd(
        self,
        grad_out: torch.Tensor,
        output: torch.Tensor,
        dim: int,
        input_dtype: torch.dtype,
        *,
        log: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute distributed ``_softmax_backward_data`` / ``_log_softmax_backward_data``.

        Args:
            grad_out: Upstream gradient tensor.
            output: Forward softmax or log-softmax output tensor.
            dim: Softmax axis.
            input_dtype: Target input gradient dtype.
            log: Use log-softmax backward when ``True``.
            out: Optional preallocated ``grad_input`` tensor.

        Returns:
            Input gradient densor tensor, or ``None``.
        """
        if not (_is_densor(grad_out) and _is_densor(output)) or grad_out.ndim == 0:
            return None
        g_views = self._resolve_shard_views(grad_out)
        o_views = self._resolve_shard_views(output)
        if g_views is None or o_views is None or not self._views_match_split(g_views, o_views):
            return None

        norm_dim = dim % grad_out.ndim
        target_dt = normalize_dtype(input_dtype)
        shape_t = tuple(int(d) for d in grad_out.shape)
        if len(g_views) == 1 or norm_dim != 0:
            sids = {self._get_entry(grad_out).storage_id, self._get_entry(output).storage_id}
            if out is not None:
                out_shards = self._resolve_out_shards(g_views, out, shape_t, target_dt, input_sids=sids)
                if out_shards is None:
                    return None
            else:
                out_shards = self._make_shards_from_views(g_views)
            dt_name = dtype_to_name(target_dt)
            owner_pid = os.getpid()
            items = [
                (
                    vg["shard"].worker_idx,
                    {
                        "cmd": RpcCommand.SOFTMAX_BWD,
                        "grad_id": vg["shard"].shard_id,
                        "grad_view": vg["view"],
                        "out_in_id": vo["shard"].shard_id,
                        "out_view": vo["view"],
                        "grad_in_id": out_sh.shard_id,
                        "dim": norm_dim,
                        "input_dtype": dt_name,
                        "log": log,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": out_sh.start,
                        "end": out_sh.end,
                    },
                    b"",
                )
                for vg, vo, out_sh in zip(g_views, o_views, out_shards, strict=True)
            ]
            self._dispatch_rpc(items, fire_and_forget=True)
            if out is not None:
                return out
            return self._wrap_shards(shape_t, target_dt, out_shards)

        if log:
            res = grad_out - torch.exp(output) * grad_out.sum(dim=0, keepdim=True)
        else:
            dot = (grad_out * output).sum(dim=0, keepdim=True)
            res = (grad_out - dot) * output
        if res.dtype != target_dt:
            res = res.to(dtype=target_dt)
        if out is not None:
            return self._handle_copy_from(res, out)
        return res

    def _ensure_sdpa_aligned(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]] | None:
        """Resolve Q, K, V shard views or natively re-materialize misaligned views onto aligned shards.

        Args:
            q: Query tensor.
            k: Key tensor.
            v: Value tensor.

        Returns:
            Tuple of ``(q_use, k_use, v_use, q_views, k_views, v_views)`` or ``None``.
        """
        qv = self._resolve_shard_views(q)
        kv = self._resolve_shard_views(k)
        vv = self._resolve_shard_views(v)
        if qv is not None and kv is not None and vv is not None and self._views_match_split(qv, kv) and self._views_match_split(qv, vv):
            return q, k, v, qv, kv, vv

        # Cross-shard views (e.g., B == 1 from sequence-sharded QKV): materialize natively to aligned densor tensors
        q_use = self._handle_to_copy((q, None, None, q.device, None, False, None)) if qv is None else q
        k_use = self._handle_to_copy((k, None, None, k.device, None, False, None)) if kv is None else k
        v_use = self._handle_to_copy((v, None, None, v.device, None, False, None)) if vv is None else v
        if q_use is None or k_use is None or v_use is None:
            return None
        qv = self._resolve_shard_views(q_use)
        kv = self._resolve_shard_views(k_use)
        vv = self._resolve_shard_views(v_use)
        if qv is None or kv is None or vv is None:
            return None
        if not (self._views_match_split(qv, kv) and self._views_match_split(qv, vv)):
            q_use = self._wrap_cpu_tensor(self._gather_cpu_tensor(q_use))
            k_use = self._wrap_cpu_tensor(self._gather_cpu_tensor(k_use))
            v_use = self._wrap_cpu_tensor(self._gather_cpu_tensor(v_use))
            qv = self._resolve_shard_views(q_use)
            kv = self._resolve_shard_views(k_use)
            vv = self._resolve_shard_views(v_use)
            if qv is None or kv is None or vv is None or not (self._views_match_split(qv, kv) and self._views_match_split(qv, vv)):
                return None
        return q_use, k_use, v_use, qv, kv, vv

    def _handle_sdpa_fwd(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None,
        dropout_p: float,
        is_causal: bool,
        scale: float | None,
        enable_gqa: bool,
        *,
        seeds: list[int] | None = None,
    ) -> tuple[bool, torch.Tensor | None]:
        """Execute distributed ``scaled_dot_product_attention`` across batch/head shards.

        Args:
            q: Query densor tensor ``[B, H, S, Dh]`` or ``[H, S, Dh]``.
            k: Key densor tensor.
            v: Value densor tensor.
            attn_mask: Optional attention mask tensor.
            dropout_p: Dropout probability.
            is_causal: Whether causal attention masking is enabled.
            scale: Optional attention scale factor.
            enable_gqa: Whether grouped-query attention is enabled.
            seeds: Optional per-worker RNG seeds for reproducible dropout.

        Returns:
            Tuple of ``(handled, output_tensor)``.
        """
        if not (_is_densor(q) and _is_densor(k) and _is_densor(v)):
            return False, None
        aligned = self._ensure_sdpa_aligned(q, k, v)
        if aligned is None:
            return False, None
        q_use, k_use, v_use, qv, kv, vv = aligned

        mask_views: list[dict[str, Any]] | None = None
        mask_raw = b""
        mask_shape: list[int] | None = None
        mask_dtype: str | None = None
        if attn_mask is not None:
            if _is_densor(attn_mask):
                mv = self._resolve_shard_views(attn_mask)
                if mv is not None and self._views_match_split(qv, mv):
                    mask_views = mv
                else:
                    m_cpu = self._gather_cpu_tensor(attn_mask)
                    mask_raw = pack_tensor(m_cpu)
                    mask_shape = list(m_cpu.shape)
                    mask_dtype = dtype_to_name(m_cpu.dtype)
            else:
                m_cpu = attn_mask.detach().to(Backend.CPU)
                mask_raw = pack_tensor(m_cpu)
                mask_shape = list(m_cpu.shape)
                mask_dtype = dtype_to_name(m_cpu.dtype)

        out_shape = (*tuple(int(d) for d in q_use.shape[:-1]), int(v_use.shape[-1]))
        out_shards = self._make_shards_from_views(qv)
        owner_pid = os.getpid()
        items = [
            (
                vq["shard"].worker_idx,
                {
                    "cmd": RpcCommand.SDPA_FWD,
                    "q_id": vq["shard"].shard_id,
                    "k_id": vk["shard"].shard_id,
                    "v_id": v_sh["shard"].shard_id,
                    "q_view": vq["view"],
                    "k_view": vk["view"],
                    "v_view": v_sh["view"],
                    "mask_id": mask_views[idx]["shard"].shard_id if mask_views is not None else None,
                    "mask_view": mask_views[idx]["view"] if mask_views is not None else None,
                    "mask_shape": mask_shape,
                    "mask_dtype": mask_dtype,
                    "mask_nbytes": len(mask_raw),
                    "out_id": out_shards[idx].shard_id,
                    "dropout_p": float(dropout_p),
                    "is_causal": bool(is_causal),
                    "scale": float(scale) if scale is not None else None,
                    "enable_gqa": bool(enable_gqa),
                    "seed": seeds[idx] if seeds is not None else None,
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": out_shards[idx].start,
                    "end": out_shards[idx].end,
                },
                mask_raw,
            )
            for idx, (vq, vk, v_sh) in enumerate(zip(qv, kv, vv, strict=True))
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        return True, self._wrap_shards(out_shape, q_use.dtype, out_shards)

    def _handle_sdpa_bwd(
        self,
        grad_out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None,
        dropout_p: float,
        is_causal: bool,
        scale: float | None,
        enable_gqa: bool,
        need_q: bool,
        need_k: bool,
        need_v: bool,
        *,
        seeds: list[int] | None = None,
    ) -> tuple[bool, tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]]:
        """Execute distributed ``scaled_dot_product_attention`` backward on worker shards.

        Args:
            grad_out: Upstream gradient tensor.
            q: Forward query tensor.
            k: Forward key tensor.
            v: Forward value tensor.
            attn_mask: Optional attention mask.
            dropout_p: Dropout probability.
            is_causal: Causal masking flag.
            scale: Optional attention scale factor.
            enable_gqa: Grouped-query attention flag.
            need_q: Whether ``dQ`` is required.
            need_k: Whether ``dK`` is required.
            need_v: Whether ``dV`` is required.
            seeds: Optional per-worker RNG seeds matching forward dropout.

        Returns:
            Tuple of ``(handled, (dq, dk, dv))``.
        """
        aligned = self._ensure_sdpa_aligned(q, k, v)
        if aligned is None:
            return False, (None, None, None)
        q_use, k_use, v_use, qv, kv, vv = aligned
        gv = self._resolve_shard_views(grad_out)
        if gv is None or not self._views_match_split(qv, gv):
            g_use = self._wrap_cpu_tensor(self._gather_cpu_tensor(grad_out))
            gv = self._resolve_shard_views(g_use)
            if gv is None or not self._views_match_split(qv, gv):
                return False, (None, None, None)

        mask_views: list[dict[str, Any]] | None = None
        mask_raw = b""
        mask_shape: list[int] | None = None
        mask_dtype: str | None = None
        if attn_mask is not None:
            if _is_densor(attn_mask):
                mv = self._resolve_shard_views(attn_mask)
                if mv is not None and self._views_match_split(qv, mv):
                    mask_views = mv
                else:
                    m_cpu = self._gather_cpu_tensor(attn_mask)
                    mask_raw = pack_tensor(m_cpu)
                    mask_shape = list(m_cpu.shape)
                    mask_dtype = dtype_to_name(m_cpu.dtype)
            else:
                m_cpu = attn_mask.detach().to(Backend.CPU)
                mask_raw = pack_tensor(m_cpu)
                mask_shape = list(m_cpu.shape)
                mask_dtype = dtype_to_name(m_cpu.dtype)

        dq_shards = self._make_shards_from_views(qv) if need_q else None
        dk_shards = self._make_shards_from_views(kv) if need_k else None
        dv_shards = self._make_shards_from_views(vv) if need_v else None
        owner_pid = os.getpid()
        items = [
            (
                vq["shard"].worker_idx,
                {
                    "cmd": RpcCommand.SDPA_BWD,
                    "grad_id": vg["shard"].shard_id,
                    "q_id": vq["shard"].shard_id,
                    "k_id": vk["shard"].shard_id,
                    "v_id": v_sh["shard"].shard_id,
                    "grad_view": vg["view"],
                    "q_view": vq["view"],
                    "k_view": vk["view"],
                    "v_view": v_sh["view"],
                    "mask_id": mask_views[idx]["shard"].shard_id if mask_views is not None else None,
                    "mask_view": mask_views[idx]["view"] if mask_views is not None else None,
                    "mask_shape": mask_shape,
                    "mask_dtype": mask_dtype,
                    "mask_nbytes": len(mask_raw),
                    "dropout_p": float(dropout_p),
                    "is_causal": bool(is_causal),
                    "scale": float(scale) if scale is not None else None,
                    "enable_gqa": bool(enable_gqa),
                    "need_q": bool(need_q),
                    "need_k": bool(need_k),
                    "need_v": bool(need_v),
                    "dq_id": dq_shards[idx].shard_id if dq_shards is not None else None,
                    "dk_id": dk_shards[idx].shard_id if dk_shards is not None else None,
                    "dv_id": dv_shards[idx].shard_id if dv_shards is not None else None,
                    "seed": seeds[idx] if seeds is not None else None,
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": vq["start"],
                    "end": vq["end"],
                },
                mask_raw,
            )
            for idx, (vg, vq, vk, v_sh) in enumerate(zip(gv, qv, kv, vv, strict=True))
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        dq_t = self._wrap_shards(tuple(int(d) for d in q_use.shape), q_use.dtype, dq_shards) if dq_shards is not None else None
        dk_t = self._wrap_shards(tuple(int(d) for d in k_use.shape), k_use.dtype, dk_shards) if dk_shards is not None else None
        dv_t = self._wrap_shards(tuple(int(d) for d in v_use.shape), v_use.dtype, dv_shards) if dv_shards is not None else None
        return True, (dq_t, dk_t, dv_t)

    def _handle_bmm(self, a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor | None:
        """Execute distributed batch-sharded ``aten::bmm`` across matching worker shards.

        Args:
            a: Left 3-D tensor ``[B, M, K]``.
            b: Right 3-D tensor ``[B, K, N]``.
            out: Optional destination ``out=`` tensor.

        Returns:
            Output densor tensor ``[B, M, N]``, or ``None``.
        """
        if not (_is_densor(a) and _is_densor(b) and a.ndim == 3 and b.ndim == 3 and a.dtype == b.dtype):
            return None
        av = self._resolve_shard_views(a)
        bv = self._resolve_shard_views(b)
        out_shape = (int(a.shape[0]), int(a.shape[1]), int(b.shape[2]))
        sids = {self._get_entry(a).storage_id, self._get_entry(b).storage_id}
        owner_pid = os.getpid()

        if av is not None and bv is not None and self._views_match_split(av, bv):
            if out is not None:
                out_shards = self._resolve_out_shards(av, out, out_shape, a.dtype, input_sids=sids)
                if out_shards is None:
                    return None
            else:
                out_shards = self._make_shards_from_views(av)
            items = [
                (
                    va["shard"].worker_idx,
                    {
                        "cmd": RpcCommand.BMM,
                        "a_id": va["shard"].shard_id,
                        "b_id": vb["shard"].shard_id,
                        "a_view": va["view"],
                        "b_view": vb["view"],
                        "out_id": out_sh.shard_id,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": out_sh.start,
                        "end": out_sh.end,
                    },
                    b"",
                )
                for va, vb, out_sh in zip(av, bv, out_shards, strict=True)
            ]
        elif av is not None:
            if out is not None:
                out_shards = self._resolve_out_shards(av, out, out_shape, a.dtype, input_sids=sids)
                if out_shards is None:
                    return None
            else:
                out_shards = self._make_shards_from_views(av)
            b_cpu = self._gather_cpu_tensor(b)
            items = []
            for va, out_sh in zip(av, out_shards, strict=True):
                b_slice = b_cpu[va["start"] : va["end"]].contiguous()
                items.append(
                    (
                        va["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.BMM,
                            "a_id": va["shard"].shard_id,
                            "b_id": None,
                            "a_view": va["view"],
                            "b_shape": list(b_slice.shape),
                            "b_dtype": dtype_to_name(b_slice.dtype),
                            "out_id": out_sh.shard_id,
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": out_sh.start,
                            "end": out_sh.end,
                        },
                        pack_tensor(b_slice),
                    )
                )
        elif bv is not None:
            if out is not None:
                out_shards = self._resolve_out_shards(bv, out, out_shape, a.dtype, input_sids=sids)
                if out_shards is None:
                    return None
            else:
                out_shards = self._make_shards_from_views(bv)
            a_cpu = self._gather_cpu_tensor(a)
            items = []
            for vb, out_sh in zip(bv, out_shards, strict=True):
                a_slice = a_cpu[vb["start"] : vb["end"]].contiguous()
                items.append(
                    (
                        vb["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.BMM,
                            "a_id": None,
                            "b_id": vb["shard"].shard_id,
                            "b_view": vb["view"],
                            "a_shape": list(a_slice.shape),
                            "a_dtype": dtype_to_name(a_slice.dtype),
                            "out_id": out_sh.shard_id,
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": out_sh.start,
                            "end": out_sh.end,
                        },
                        pack_tensor(a_slice),
                    )
                )
        else:
            return None

        self._dispatch_rpc(items, fire_and_forget=True)
        if out is not None:
            return out
        return self._wrap_shards(out_shape, a.dtype, out_shards)

    def _handle_nll_loss_fwd(
        self,
        input_t: torch.Tensor,
        target: torch.Tensor,
        weight: torch.Tensor | None,
        reduction: int,
        ignore_index: int,
        *,
        is_2d: bool = False,
        out: torch.Tensor | None = None,
        total_weight_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Execute distributed 1-D or 2-D ``nll_loss_forward`` across worker shards.

        Args:
            input_t: Log-probability input tensor ``[N, C, ...]``.
            target: Ground-truth class index tensor.
            weight: Optional per-class weight tensor.
            reduction: Reduction code (``0=none``, ``1=mean``, ``2=sum``).
            ignore_index: Class index ignored in loss and weight accumulation.
            is_2d: Use ``nll_loss2d_forward`` when ``True``.
            out: Optional preallocated output loss tensor.
            total_weight_out: Optional preallocated ``total_weight`` scalar tensor.

        Returns:
            Tuple of ``(loss, total_weight)`` densor tensors, or ``None``.
        """
        if not (_is_densor(input_t) and _is_densor(target)):
            return None
        xv = self._resolve_shard_views(input_t)
        tv = self._resolve_shard_views(target)
        if xv is None or tv is None or not self._views_match_split(xv, tv):
            return None

        w_raw = b""
        w_shape: list[int] | None = None
        w_dtype: str | None = None
        if weight is not None:
            w_cpu = self._gather_cpu_tensor(weight) if _is_densor(weight) else weight.detach().to(Backend.CPU)
            w_raw = pack_tensor(w_cpu)
            w_shape = list(w_cpu.shape)
            w_dtype = dtype_to_name(w_cpu.dtype)

        red = int(reduction)
        tgt_shape = tuple(int(d) for d in target.shape)
        out_shards: list[ShardSpec] | None = None
        if red == 0:
            sids = {self._get_entry(input_t).storage_id, self._get_entry(target).storage_id}
            if out is not None:
                out_shards = self._resolve_out_shards(xv, out, tgt_shape, input_t.dtype, input_sids=sids)
                if out_shards is None:
                    return None
            else:
                out_shards = self._make_shards_from_views(xv)

        owner_pid = os.getpid()
        items = [
            (
                vx["shard"].worker_idx,
                {
                    "cmd": RpcCommand.NLL_LOSS_FWD,
                    "in_id": vx["shard"].shard_id,
                    "in_view": vx["view"],
                    "target_id": vt["shard"].shard_id,
                    "target_view": vt["view"],
                    "weight_shape": w_shape,
                    "weight_dtype": w_dtype,
                    "weight_nbytes": len(w_raw),
                    "reduction": red,
                    "ignore_index": int(ignore_index),
                    "is_2d": is_2d,
                    "out_id": out_shards[idx].shard_id if out_shards is not None else None,
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": out_shards[idx].start if out_shards is not None else vx["start"],
                    "end": out_shards[idx].end if out_shards is not None else vx["end"],
                },
                w_raw,
            )
            for idx, (vx, vt) in enumerate(zip(xv, tv, strict=True))
        ]
        results = self._dispatch_rpc(items, fire_and_forget=False)

        tw_total: torch.Tensor | None = None
        loss_sum: torch.Tensor | None = None
        for resp, raw in results:
            off = 0
            out_n = int(resp.get("out_nbytes", 0))
            if out_n > 0:
                part_l = unpack_tensor(raw[off : off + out_n], resp["out_shape"], resp["out_dtype"])
                loss_sum = part_l if loss_sum is None else (loss_sum + part_l)
                off += out_n
            tw_n = int(resp["tw_nbytes"])
            part_tw = unpack_tensor(raw[off : off + tw_n], resp["tw_shape"], resp["tw_dtype"])
            tw_total = part_tw if tw_total is None else (tw_total + part_tw)
        assert tw_total is not None

        if red == 0:
            assert out_shards is not None
            loss_t = out if out is not None else self._wrap_shards(tgt_shape, input_t.dtype, out_shards)
        else:
            assert loss_sum is not None
            if red == 1:
                loss_val = (loss_sum / tw_total) if float(tw_total.item()) > 0.0 else torch.zeros((), dtype=input_t.dtype)
            else:
                loss_val = loss_sum
            loss_t = self._copy_cpu_to_out(loss_val, out) if out is not None else self._wrap_cpu_tensor(loss_val)
            if loss_t is None:
                return None

        tw_t = self._copy_cpu_to_out(tw_total, total_weight_out) if total_weight_out is not None else self._wrap_cpu_tensor(tw_total)
        if tw_t is None:
            return None
        return loss_t, tw_t

    def _handle_nll_loss_bwd(
        self,
        grad_out: torch.Tensor,
        input_t: torch.Tensor,
        target: torch.Tensor,
        weight: torch.Tensor | None,
        reduction: int,
        ignore_index: int,
        total_weight: torch.Tensor,
        *,
        is_2d: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute distributed 1-D or 2-D ``nll_loss_backward`` on worker shards.

        Args:
            grad_out: Upstream gradient tensor (scalar for mean/sum, or sharded for none).
            input_t: Forward log-probability tensor.
            target: Ground-truth class index tensor.
            weight: Optional per-class weight tensor.
            reduction: Reduction code (``0=none``, ``1=mean``, ``2=sum``).
            ignore_index: Ignored class index.
            total_weight: Global ``total_weight`` scalar from forward.
            is_2d: Use ``nll_loss2d_backward`` when ``True``.
            out: Optional preallocated ``grad_input`` tensor.

        Returns:
            Gradient tensor matching ``input_t``, or ``None``.
        """
        if not (_is_densor(input_t) and _is_densor(target)):
            return None
        xv = self._resolve_shard_views(input_t)
        tv = self._resolve_shard_views(target)
        if xv is None or tv is None or not self._views_match_split(xv, tv):
            return None

        red = int(reduction)
        gv: list[dict[str, Any]] | None = None
        grad_raw = b""
        grad_shape: list[int] | None = None
        grad_dtype: str | None = None
        if red == 0 and _is_densor(grad_out) and grad_out.ndim >= 1:
            gv = self._resolve_shard_views(grad_out)
            if gv is None or not self._views_match_split(xv, gv):
                return None
        else:
            g_cpu = self._gather_cpu_tensor(grad_out) if _is_densor(grad_out) else grad_out.detach().to(Backend.CPU)
            grad_raw = pack_tensor(g_cpu)
            grad_shape = list(g_cpu.shape)
            grad_dtype = dtype_to_name(g_cpu.dtype)

        w_raw = b""
        w_shape: list[int] | None = None
        w_dtype: str | None = None
        if weight is not None:
            w_cpu = self._gather_cpu_tensor(weight) if _is_densor(weight) else weight.detach().to(Backend.CPU)
            w_raw = pack_tensor(w_cpu)
            w_shape = list(w_cpu.shape)
            w_dtype = dtype_to_name(w_cpu.dtype)

        tw_cpu = self._gather_cpu_tensor(total_weight) if _is_densor(total_weight) else total_weight.detach().to(Backend.CPU)
        tw_raw = pack_tensor(tw_cpu)

        in_shape = tuple(int(d) for d in input_t.shape)
        sids = {self._get_entry(input_t).storage_id, self._get_entry(target).storage_id}
        if _is_densor(grad_out):
            sids.add(self._get_entry(grad_out).storage_id)
        if out is not None:
            out_shards = self._resolve_out_shards(xv, out, in_shape, input_t.dtype, input_sids=sids)
            if out_shards is None:
                return None
        else:
            out_shards = self._make_shards_from_views(xv)

        payload = grad_raw + w_raw + tw_raw
        owner_pid = os.getpid()
        items = [
            (
                vx["shard"].worker_idx,
                {
                    "cmd": RpcCommand.NLL_LOSS_BWD,
                    "in_id": vx["shard"].shard_id,
                    "in_view": vx["view"],
                    "target_id": vt["shard"].shard_id,
                    "target_view": vt["view"],
                    "grad_id": gv[idx]["shard"].shard_id if gv is not None else None,
                    "grad_view": gv[idx]["view"] if gv is not None else None,
                    "grad_shape": grad_shape,
                    "grad_dtype": grad_dtype,
                    "grad_nbytes": len(grad_raw),
                    "weight_shape": w_shape,
                    "weight_dtype": w_dtype,
                    "weight_nbytes": len(w_raw),
                    "tw_shape": list(tw_cpu.shape),
                    "tw_dtype": dtype_to_name(tw_cpu.dtype),
                    "tw_nbytes": len(tw_raw),
                    "reduction": red,
                    "ignore_index": int(ignore_index),
                    "is_2d": is_2d,
                    "grad_in_id": out_shards[idx].shard_id,
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": out_shards[idx].start,
                    "end": out_shards[idx].end,
                },
                payload,
            )
            for idx, (vx, vt) in enumerate(zip(xv, tv, strict=True))
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        if out is not None:
            return out
        return self._wrap_shards(in_shape, input_t.dtype, out_shards)

    def _handle_fused_adamw_(self, args: tuple[Any, ...], *, tensor_lr: bool = False) -> bool:
        """Execute distributed ``aten::_fused_adamw_`` across parameter shards on workers.

        Args:
            args: Boxed ATen argument tuple for ``_fused_adamw_.default`` or ``.tensor_lr``.
            tensor_lr: ``True`` when ``lr`` is a 0-D tensor instead of a Python float.

        Returns:
            ``True`` if handled natively on worker shards, else ``False``.
        """
        (
            params,
            grads,
            exp_avgs,
            exp_avg_sqs,
            max_exp_avg_sqs,
            state_steps,
            lr_arg,
            beta1,
            beta2,
            weight_decay,
            eps,
            amsgrad,
            maximize,
            grad_scale,
            found_inf,
        ) = args

        if not params:
            return True

        n_params = len(params)
        if not (len(grads) == n_params and len(exp_avgs) == n_params and len(exp_avg_sqs) == n_params and len(state_steps) == n_params):
            return False
        if amsgrad and len(max_exp_avg_sqs) != n_params:
            return False

        lr_val = float(self._gather_cpu_tensor(lr_arg).item() if _is_densor(lr_arg) else lr_arg.item()) if tensor_lr else float(lr_arg)
        gs_val = (
            float(self._gather_cpu_tensor(grad_scale).item() if _is_densor(grad_scale) else grad_scale.item())
            if grad_scale is not None
            else None
        )
        fi_val = (
            float(self._gather_cpu_tensor(found_inf).item() if _is_densor(found_inf) else found_inf.item())
            if found_inf is not None
            else None
        )

        by_worker: dict[int, list[dict[str, Any]]] = {}
        for i in range(n_params):
            p, g, m, v, st = params[i], grads[i], exp_avgs[i], exp_avg_sqs[i], state_steps[i]
            if not (_is_densor(p) and _is_densor(g) and _is_densor(m) and _is_densor(v)):
                return False
            pe = self._get_entry(p)
            ge = self._get_entry(g)
            me = self._get_entry(m)
            ve = self._get_entry(v)
            if not (
                self._is_base_view(p, pe)
                and self._is_base_view(g, ge)
                and self._is_base_view(m, me)
                and self._is_base_view(v, ve)
                and self._shards_match_split(pe.shards, ge.shards)
                and self._shards_match_split(pe.shards, me.shards)
                and self._shards_match_split(pe.shards, ve.shards)
            ):
                return False
            mve: StorageEntry | None = None
            if amsgrad:
                mv = max_exp_avg_sqs[i]
                if not _is_densor(mv):
                    return False
                mve = self._get_entry(mv)
                if not (self._is_base_view(mv, mve) and self._shards_match_split(pe.shards, mve.shards)):
                    return False

            st_cpu = self._gather_cpu_tensor(st) if _is_densor(st) else st.detach().to(Backend.CPU)
            step_val = float(st_cpu.item())
            step_dt = dtype_to_name(st_cpu.dtype)
            for s_idx, (ps, gs, ms, vs) in enumerate(zip(pe.shards, ge.shards, me.shards, ve.shards, strict=True)):
                by_worker.setdefault(ps.worker_idx, []).append(
                    {
                        "p_id": ps.shard_id,
                        "g_id": gs.shard_id,
                        "m_id": ms.shard_id,
                        "v_id": vs.shard_id,
                        "max_v_id": mve.shards[s_idx].shard_id if mve is not None else None,
                        "step": step_val,
                        "step_dtype": step_dt,
                    }
                )

        items = [
            (
                w_idx,
                {
                    "cmd": RpcCommand.FUSED_ADAMW,
                    "entries": entries,
                    "lr": lr_val,
                    "beta1": float(beta1),
                    "beta2": float(beta2),
                    "weight_decay": float(weight_decay),
                    "eps": float(eps),
                    "amsgrad": bool(amsgrad),
                    "maximize": bool(maximize),
                    "grad_scale": gs_val,
                    "found_inf": fi_val,
                },
                b"",
            )
            for w_idx, entries in by_worker.items()
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        return True

    # ---------- Main boxed fallback & registered-op entrypoints ----------

    def run_registered_native_op(
        self,
        op_name: str,
        overload_name: str,
        args: tuple[Any, ...],
        fn: Callable[[], tuple[bool, Any]],
    ) -> Any:
        """Execute a Python ``torch.library`` op with profiler, ring-buffer, and strict guards.

        Args:
            op_name: Qualified ATen operator name (e.g. ``"aten::rms_norm"``).
            overload_name: Overload name string.
            args: Input argument tuple for telemetry summarization and fallback.
            fn: Zero-arg callable returning ``(handled, result)``.

        Returns:
            Operator output(s).

        Raises:
            StrictFallbackError: If ``fn()`` returns ``(False, None)`` under ``strict('error')``.
        """
        t0 = time.perf_counter()
        tx0, rx0 = self._wire_bytes_snapshot()
        ev0 = self._evictions_snapshot()
        in_shapes, in_dtype = _summarize_tensor_meta(args)
        path: OpPath = OpPath.NATIVE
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
            if prev_depth == 0 and is_data_dependent_op(op_name, overload_name, args):
                self._flush_cluster()
            handled, res = fn()
            if handled:
                out = res
                if profilers:
                    elapsed_ms = (time.perf_counter() - prof_t0) * 1000.0
                    full_op = f"{op_name}.{overload_name}" if overload_name and overload_name != "default" else op_name
                    for prof in profilers:
                        prof.record_native_op(full_op, elapsed_ms)
                return res

            path = OpPath.CPU_FALLBACK
            strict_mode = self._strict_mode
            if strict_mode == StrictMode.ERROR:
                raise StrictFallbackError(op_name, overload_name or "default", in_shapes)
            if strict_mode == StrictMode.WARN:
                ensure_logging()
                qualified = f"{op_name}.{overload_name or 'default'}"
                logger.warning(
                    "densor.strict('warn'): CPU fallback triggered for %s (inputs=%s)",
                    qualified,
                    in_shapes,
                )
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
        path: OpPath = OpPath.NATIVE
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
            if prev_depth == 0 and is_data_dependent_op(op_name, overload_name, args):
                self._flush_cluster()
            handled, res = self._dispatch_native(op_name, overload_name, args)
            if handled:
                out = res
                if profilers:
                    elapsed_ms = (time.perf_counter() - prof_t0) * 1000.0
                    full_op = f"{op_name}.{overload_name}" if overload_name and overload_name != "default" else op_name
                    for prof in profilers:
                        prof.record_native_op(full_op, elapsed_ms)
                return res

            path = OpPath.CPU_FALLBACK
            strict_mode = self._strict_mode
            if strict_mode == StrictMode.ERROR:
                raise StrictFallbackError(op_name, overload_name or "default", in_shapes)
            if strict_mode == StrictMode.WARN:
                ensure_logging()
                qualified = f"{op_name}.{overload_name or 'default'}"
                logger.warning(
                    "densor.strict('warn'): CPU fallback triggered for %s (inputs=%s)",
                    qualified,
                    in_shapes,
                )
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
        if op_name == "aten::copy_":
            return True, self._handle_copy_from(args[1], args[0])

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
            self._flush_cluster()
            cpu_val = self._gather_cpu_tensor(args[0])
            return True, cpu_val.item()

        if op_name == "aten::equal":
            self._flush_cluster()
            a_cpu = self._gather_cpu_tensor(args[0]) if _is_densor(args[0]) else args[0]
            b_cpu = self._gather_cpu_tensor(args[1]) if _is_densor(args[1]) else args[1]
            return True, bool(torch.equal(a_cpu, b_cpu))

        # In-place initializers
        if op_name == "aten::zero_":
            res = self._handle_inplace_init(args[0], InplaceInitOp.ZERO)
            if res is not None:
                return True, res
        elif op_name == "aten::fill_" and overload_name == "Scalar":
            res = self._handle_inplace_init(args[0], InplaceInitOp.FILL, value=args[1])
            if res is not None:
                return True, res
        elif op_name == "aten::normal_":
            res = self._handle_inplace_init(args[0], InplaceInitOp.NORMAL, mean=args[1], std=args[2])
            if res is not None:
                return True, res
        elif op_name == "aten::uniform_":
            res = self._handle_inplace_init(args[0], InplaceInitOp.UNIFORM, a=args[1], b=args[2])
            if res is not None:
                return True, res

        # Unary distributed ops
        unary_map = {
            "aten::relu": (UnaryOp.RELU, False),
            "aten::relu_": (UnaryOp.RELU, True),
            "aten::neg": (UnaryOp.NEG, False),
            "aten::neg_": (UnaryOp.NEG, True),
            "aten::abs": (UnaryOp.ABS, False),
            "aten::abs_": (UnaryOp.ABS, True),
            "aten::exp": (UnaryOp.EXP, False),
            "aten::exp_": (UnaryOp.EXP, True),
            "aten::log": (UnaryOp.LOG, False),
            "aten::log_": (UnaryOp.LOG, True),
            "aten::sin": (UnaryOp.SIN, False),
            "aten::sin_": (UnaryOp.SIN, True),
            "aten::cos": (UnaryOp.COS, False),
            "aten::cos_": (UnaryOp.COS, True),
            "aten::tanh": (UnaryOp.TANH, False),
            "aten::tanh_": (UnaryOp.TANH, True),
            "aten::sigmoid": (UnaryOp.SIGMOID, False),
            "aten::sigmoid_": (UnaryOp.SIGMOID, True),
            "aten::sqrt": (UnaryOp.SQRT, False),
            "aten::sqrt_": (UnaryOp.SQRT, True),
            "aten::rsqrt": (UnaryOp.RSQRT, False),
            "aten::rsqrt_": (UnaryOp.RSQRT, True),
            "aten::silu": (UnaryOp.SILU, False),
            "aten::silu_": (UnaryOp.SILU, True),
            "aten::isneginf": (UnaryOp.ISNEGINF, False),
        }
        if op_name in unary_map and overload_name in ("", "default", "out"):
            u_op, inplace = unary_map[op_name]
            out_arg = args[-1] if overload_name == "out" else None
            res = self._handle_unary(args[0], u_op, inplace=inplace, out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::gelu" and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_unary(args[0], UnaryOp.GELU, inplace=False, out=out_arg, approximate=args[1])
            if res is not None:
                return True, res
        elif op_name in ("aten::tril", "aten::triu") and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            tri_op = UnaryOp.TRIL if op_name == "aten::tril" else UnaryOp.TRIU
            res = self._handle_unary(args[0], tri_op, inplace=False, out=out_arg, diagonal=args[1])
            if res is not None:
                return True, res
        elif op_name in ("aten::mul", "aten::mul_") and overload_name == "Scalar":
            res = self._handle_unary(args[0], UnaryOp.MUL_SCALAR, inplace=op_name.endswith("_"), scalar=args[1])
            if res is not None:
                return True, res
        elif op_name in ("aten::add", "aten::add_") and overload_name == "Scalar":
            res = self._handle_unary(args[0], UnaryOp.ADD_SCALAR, inplace=op_name.endswith("_"), scalar=args[1], alpha=args[2])
            if res is not None:
                return True, res
        elif op_name in ("aten::sub", "aten::sub_") and overload_name == "Scalar":
            res = self._handle_unary(args[0], UnaryOp.SUB_SCALAR, inplace=op_name.endswith("_"), scalar=args[1], alpha=args[2])
            if res is not None:
                return True, res
        elif op_name in ("aten::div", "aten::div_") and overload_name == "Scalar":
            res = self._handle_unary(args[0], UnaryOp.DIV_SCALAR, inplace=op_name.endswith("_"), scalar=args[1])
            if res is not None:
                return True, res
        elif op_name == "aten::pow" and overload_name in ("Tensor_Scalar", "Tensor_Scalar_out"):
            out_arg = args[2] if overload_name == "Tensor_Scalar_out" else None
            res = self._handle_unary(args[0], UnaryOp.POW_SCALAR, inplace=False, out=out_arg, scalar=args[1])
            if res is not None:
                return True, res
        elif op_name == "aten::clamp" and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_unary(args[0], UnaryOp.CLAMP, inplace=False, out=out_arg, min=args[1], max=args[2])
            if res is not None:
                return True, res

        # Binary distributed ops
        if op_name in ("aten::add", "aten::add_") and overload_name in ("Tensor", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_binary(args[0], args[1], BinaryOp.ADD, inplace=op_name.endswith("_"), alpha=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::sub", "aten::sub_") and overload_name in ("Tensor", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_binary(args[0], args[1], BinaryOp.SUB, inplace=op_name.endswith("_"), alpha=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::mul", "aten::mul_") and overload_name in ("Tensor", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_binary(args[0], args[1], BinaryOp.MUL, inplace=op_name.endswith("_"), out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::div", "aten::div_") and overload_name in ("Tensor", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_binary(args[0], args[1], BinaryOp.DIV, inplace=op_name.endswith("_"), out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::lerp", "aten::lerp_") and overload_name in ("Scalar", "Scalar_out"):
            out_arg = args[3] if overload_name == "Scalar_out" else None
            res = self._handle_binary(args[0], args[1], BinaryOp.LERP_SCALAR, inplace=op_name.endswith("_"), weight=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::threshold_backward" and overload_name in ("", "default", "grad_input"):
            out_arg = args[3] if overload_name == "grad_input" else None
            res = self._handle_binary(args[0], args[1], BinaryOp.THRESHOLD_BACKWARD, inplace=False, threshold=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::silu_backward" and overload_name in ("", "default", "grad_input"):
            out_arg = args[2] if overload_name == "grad_input" else None
            res = self._handle_binary(args[0], args[1], BinaryOp.SILU_BACKWARD, inplace=False, out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::gelu_backward" and overload_name in ("", "default", "grad_input"):
            out_arg = args[3] if overload_name == "grad_input" else None
            res = self._handle_binary(args[0], args[1], BinaryOp.GELU_BACKWARD, inplace=False, approximate=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::sigmoid_backward", "aten::tanh_backward") and overload_name in ("", "default", "grad_input"):
            out_arg = args[2] if overload_name == "grad_input" else None
            bwd_op = BinaryOp.SIGMOID_BACKWARD if op_name == "aten::sigmoid_backward" else BinaryOp.TANH_BACKWARD
            res = self._handle_binary(args[0], args[1], bwd_op, inplace=False, out=out_arg)
            if res is not None:
                return True, res

        # Ternary distributed ops
        if op_name in ("aten::addcmul", "aten::addcmul_") and overload_name in ("", "default", "out"):
            out_arg = args[4] if overload_name == "out" else None
            res = self._handle_ternary(args[0], args[1], args[2], TernaryOp.ADDCMUL, inplace=op_name.endswith("_"), value=args[3], out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::addcdiv", "aten::addcdiv_") and overload_name in ("", "default", "out"):
            out_arg = args[4] if overload_name == "out" else None
            res = self._handle_ternary(args[0], args[1], args[2], TernaryOp.ADDCDIV, inplace=op_name.endswith("_"), value=args[3], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::where" and overload_name in ("self", "self_out"):
            out_arg = args[3] if overload_name == "self_out" else None
            res = self._handle_ternary(args[0], args[1], args[2], TernaryOp.WHERE, inplace=False, out=out_arg)
            if res is not None:
                return True, res

        # Reductions
        if op_name == "aten::sum" and overload_name in ("", "default"):
            res = self._handle_reduce(args[0], ReduceOp.SUM, dim=None, keepdim=False, dtype=args[1])
            if res is not None:
                return True, res
        elif op_name == "aten::sum" and overload_name == "dim_IntList":
            res = self._handle_reduce(args[0], ReduceOp.SUM, dim=args[1], keepdim=args[2], dtype=args[3])
            if res is not None:
                return True, res
        elif op_name == "aten::sum" and overload_name == "IntList_out":
            res = self._handle_reduce(args[0], ReduceOp.SUM, dim=args[1], keepdim=args[2], dtype=args[3], out=args[4])
            if res is not None:
                return True, res
        elif op_name == "aten::mean" and overload_name in ("", "default"):
            if args[0].numel() > 0 and (args[0].is_floating_point() or args[1] is not None):
                res = self._handle_reduce(args[0], ReduceOp.MEAN, dim=None, keepdim=False, dtype=args[1])
                if res is not None:
                    return True, res
        elif op_name == "aten::mean" and overload_name in ("dim", "out"):
            if args[0].numel() > 0 and (args[0].is_floating_point() or args[3] is not None):
                out_arg = args[4] if overload_name == "out" else None
                res = self._handle_reduce(args[0], ReduceOp.MEAN, dim=args[1], keepdim=args[2], dtype=args[3], out=out_arg)
                if res is not None:
                    return True, res
        elif op_name == "aten::amax" and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_reduce(args[0], ReduceOp.AMAX, dim=args[1], keepdim=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::amin" and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_reduce(args[0], ReduceOp.AMIN, dim=args[1], keepdim=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::all":
            if overload_name in ("", "default"):
                res = self._handle_reduce(args[0], ReduceOp.ALL, dim=None, keepdim=False)
                if res is not None:
                    return True, res
            elif overload_name in ("dim", "out", "dims", "dims_out"):
                out_arg = args[3] if overload_name.endswith("out") else None
                res = self._handle_reduce(args[0], ReduceOp.ALL, dim=args[1], keepdim=args[2], out=out_arg)
                if res is not None:
                    return True, res

        # Matmul & BMM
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
        elif op_name == "aten::bmm" and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_bmm(args[0], args[1], out=out_arg)
            if res is not None:
                return True, res

        # View / shape / indexing / embedding
        if op_name == "aten::cat" and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_cat(args[0], dim=args[1], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::index_select" and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_index_select(args[0], args[1], args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::embedding" and overload_name in ("", "default"):
            res = self._handle_embedding(args[0], args[1], args[2], args[3], args[4])
            if res is not None:
                return True, res
        elif op_name == "aten::embedding_dense_backward" and overload_name in ("", "default"):
            res = self._handle_embedding_dense_backward(args[0], args[1], args[2], args[3], args[4])
            if res is not None:
                return True, res

        # LayerNorm / Softmax / LogSoftmax
        if op_name == "aten::native_layer_norm" and overload_name in ("", "default"):
            res = self._handle_native_layer_norm(args[0], args[1], args[2], args[3], args[4])
            if res is not None:
                return True, res
        elif op_name == "aten::native_layer_norm_backward" and overload_name in ("", "default"):
            res = self._handle_native_layer_norm_backward(
                args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7]
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::_softmax", "aten::_log_softmax") and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_softmax(
                args[0], args[1], args[2], log=(op_name == "aten::_log_softmax"), out=out_arg
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::_softmax_backward_data", "aten::_log_softmax_backward_data") and overload_name in ("", "default", "out"):
            out_arg = args[4] if overload_name == "out" else None
            res = self._handle_softmax_bwd(
                args[0],
                args[1],
                args[2],
                args[3],
                log=(op_name == "aten::_log_softmax_backward_data"),
                out=out_arg,
            )
            if res is not None:
                return True, res

        # NLLLoss (1D & 2D)
        if op_name in ("aten::nll_loss_forward", "aten::nll_loss2d_forward") and overload_name in ("", "default", "output"):
            out_arg = args[5] if overload_name == "output" else None
            tw_arg = args[6] if overload_name == "output" else None
            res = self._handle_nll_loss_fwd(
                args[0],
                args[1],
                args[2],
                args[3],
                args[4],
                is_2d=(op_name == "aten::nll_loss2d_forward"),
                out=out_arg,
                total_weight_out=tw_arg,
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::nll_loss_backward", "aten::nll_loss2d_backward") and overload_name in ("", "default", "grad_input"):
            out_arg = args[7] if overload_name == "grad_input" else None
            res = self._handle_nll_loss_bwd(
                args[0],
                args[1],
                args[2],
                args[3],
                args[4],
                args[5],
                args[6],
                is_2d=(op_name == "aten::nll_loss2d_backward"),
                out=out_arg,
            )
            if res is not None:
                return True, res

        # Fused AdamW
        if op_name == "aten::_fused_adamw_" and overload_name in ("", "default", "tensor_lr"):
            if self._handle_fused_adamw_(args, tensor_lr=(overload_name == "tensor_lr")):
                return True, None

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
            if t.device.type == Backend.CPU:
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
        cluster.map_workers(lambda _idx, w: w.call({"cmd": RpcCommand.FREE, "shard_ids": []}))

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
            tiers: set[MemoryTier] = set()
            for sh in entry.shards:
                sh_shape = list(self._shard_shape(entry.base_shape, sh))
                sh_nbytes = _num_elements(tuple(sh_shape)) * elem_size
                w_info = worker_meta[sh.worker_idx] if sh.worker_idx < len(worker_meta) else {}
                tier = sh.tier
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
                tier_summary = ShardTierSummary.TIER0
            elif len(tiers) == 1:
                tier_summary = ShardTierSummary(next(iter(tiers)))
            else:
                tier_summary = ShardTierSummary.MIXED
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
                    "source": ShardSource.RUNTIME,
                    "shards": shard_rows,
                }
            )
        return rows

    def recent_ops(
        self,
        limit: int = 100,
        path: OpPath | None = None,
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

        if path in (OpPath.NATIVE, OpPath.CPU_FALLBACK):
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
            "status": SessionStatus.ACTIVE,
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
