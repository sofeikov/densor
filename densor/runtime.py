"""Distributed PrivateUse1 runtime, shard registry, and ATen dispatcher for densor."""

from __future__ import annotations

import gc
import itertools
import json
import math
import os
import socket
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from . import p2p as p2p_mod
from . import transport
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
    WireCompression,
    WireDtype,
)
from .formatting import compute_corner_plan
from .logging_utils import ensure_logging, get_logger
from .protocol import (
    FP8_DTYPES,
    dtype_to_name,
    name_to_dtype,
    normalize_dtype,
    pack_tensor,
    pack_tensor_payload,
    unpack_tensor,
)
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
        UnaryOp.SOFTPLUS,
        UnaryOp.DIV_SCALAR,
    }
)
_SCALAR_UNARY_OPS: frozenset[UnaryOp] = frozenset(
    {
        UnaryOp.ADD_SCALAR,
        UnaryOp.SUB_SCALAR,
        UnaryOp.MUL_SCALAR,
        UnaryOp.DIV_SCALAR,
        UnaryOp.POW_SCALAR,
        UnaryOp.FLOOR_DIVIDE_SCALAR,
        UnaryOp.REMAINDER_SCALAR,
        UnaryOp.BITWISE_AND_SCALAR,
        UnaryOp.BITWISE_OR_SCALAR,
        UnaryOp.BITWISE_XOR_SCALAR,
    }
)
_COMPARE_SCALAR_UNARY_OPS: frozenset[UnaryOp] = frozenset(
    {
        UnaryOp.EQ_SCALAR,
        UnaryOp.NE_SCALAR,
        UnaryOp.LT_SCALAR,
        UnaryOp.LE_SCALAR,
        UnaryOp.GT_SCALAR,
        UnaryOp.GE_SCALAR,
    }
)
_BOOL_OUT_UNARY_OPS: frozenset[UnaryOp] = frozenset({UnaryOp.ISNEGINF}) | _COMPARE_SCALAR_UNARY_OPS
_BOOL_OUT_BINARY_OPS: frozenset[BinaryOp] = frozenset(
    {
        BinaryOp.EQ,
        BinaryOp.NE,
        BinaryOp.LT,
        BinaryOp.LE,
        BinaryOp.GT,
        BinaryOp.GE,
    }
)
_BINARY_TO_SCALAR_UNARY: dict[BinaryOp, UnaryOp] = {
    BinaryOp.ADD: UnaryOp.ADD_SCALAR,
    BinaryOp.SUB: UnaryOp.SUB_SCALAR,
    BinaryOp.MUL: UnaryOp.MUL_SCALAR,
    BinaryOp.DIV: UnaryOp.DIV_SCALAR,
    BinaryOp.FLOOR_DIVIDE: UnaryOp.FLOOR_DIVIDE_SCALAR,
    BinaryOp.REMAINDER: UnaryOp.REMAINDER_SCALAR,
    BinaryOp.BITWISE_AND: UnaryOp.BITWISE_AND_SCALAR,
    BinaryOp.BITWISE_OR: UnaryOp.BITWISE_OR_SCALAR,
    BinaryOp.BITWISE_XOR: UnaryOp.BITWISE_XOR_SCALAR,
}
_BINARY_DTYPE_ALIGN_OPS: frozenset[BinaryOp] = frozenset(
    {
        BinaryOp.ADD,
        BinaryOp.SUB,
        BinaryOp.MUL,
        BinaryOp.DIV,
        BinaryOp.LERP_SCALAR,
        BinaryOp.FLOOR_DIVIDE,
        BinaryOp.REMAINDER,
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
        self._p2p_controller: p2p_mod.ControllerP2P | None = None
        self._p2p_fallback_count: int = 0
        self._endpoints: list[dict[str, Any]] | None = None
        self._current_device: int = 0
        self._closed: bool = False
        self._sweeper_started: bool = False
        self._sweeper_thread: threading.Thread | None = None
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
                "tier2_used": int(info.get("tier2_used", 0)),
                "tier0_to_tier2_bytes": int(info.get("tier0_to_tier2_bytes", 0)),
                "tier1_to_tier2_bytes": int(info.get("tier1_to_tier2_bytes", 0)),
                "tier2_to_tier1_bytes": int(info.get("tier2_to_tier1_bytes", 0)),
                "tier2_to_tier0_bytes": int(info.get("tier2_to_tier0_bytes", 0)),
                "tier2_spills": int(info.get("tier2_spills", 0)),
                "tier2_promotions": int(info.get("tier2_promotions", 0)),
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
        wire_compress: WireCompression | str | None = None,
        wire_dtype: WireDtype | str | None = None,
        staging_pool_bytes: int | str | None = None,
    ) -> ClusterClient:
        """Connect to worker endpoints, register session lease, and start the GC sweeper.

        Args:
            endpoints: Optional explicit list of ``{"name", "host", "port"}`` dicts.
            lease_ttl_s: Optional session lease TTL in seconds.
            heartbeat_interval_s: Optional background heartbeat interval in seconds.
            ephemeral: Optional flag enabling immediate disconnect reaping.
            wire_compress: Optional wire compression mode for new worker clients.
            wire_dtype: Optional lossy wire dtype mode for new worker clients.
            staging_pool_bytes: Optional native staging buffer pool budget override.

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
            cluster_changed = False
            if endpoints is not None:
                if self._cluster is not None:
                    self._storages.clear()
                    if self._c_mod is not None:
                        self._c_mod.drain_freed_storage_ids()
                    self._cluster.unregister_session()
                    self._cluster.close()
                self._endpoints = endpoints
                cluster_changed = True
                self._cluster = ClusterClient(
                    endpoints,
                    rpc_observer=self._on_rpc_complete,
                    session_id=self.session_id,
                    lease_ttl_s=self.lease_ttl_s,
                    ephemeral=self.ephemeral,
                    owner_pid=owner_pid,
                    hostname=self._hostname,
                    wire_compress=wire_compress,
                    wire_dtype=wire_dtype,
                    staging_pool_bytes=staging_pool_bytes,
                )
            elif self._cluster is None:
                self._endpoints = discover_endpoints()
                cluster_changed = True
                self._cluster = ClusterClient(
                    self._endpoints,
                    rpc_observer=self._on_rpc_complete,
                    session_id=self.session_id,
                    lease_ttl_s=self.lease_ttl_s,
                    ephemeral=self.ephemeral,
                    owner_pid=owner_pid,
                    hostname=self._hostname,
                    wire_compress=wire_compress,
                    wire_dtype=wire_dtype,
                    staging_pool_bytes=staging_pool_bytes,
                )
            elif lease_ttl_s is not None or heartbeat_interval_s is not None or ephemeral is not None:
                self._cluster.lease_ttl_s = self.lease_ttl_s
                self._cluster.ephemeral = self.ephemeral
                for w in self._cluster.workers:
                    w.lease_ttl_s = self.lease_ttl_s
                    w.ephemeral = self.ephemeral
                self._cluster.register_session(best_effort=True)

            if endpoints is None and self._cluster is not None:
                if staging_pool_bytes is not None:
                    transport.configure_staging_pool(staging_pool_bytes)
                if wire_compress is not None:
                    req_compress = transport.resolve_wire_compression(wire_compress)
                    if any(w.wire_compress != req_compress for w in self._cluster.workers):
                        logger.warning(
                            "Ignoring wire_compress=%s on existing cluster connection; pass endpoints to reconnect",
                            req_compress.value,
                        )
                if wire_dtype is not None:
                    req_dtype = transport.resolve_wire_dtype(wire_dtype)
                    if any(w.wire_dtype != req_dtype for w in self._cluster.workers):
                        logger.warning(
                            "Ignoring wire_dtype=%s on existing cluster connection; pass endpoints to reconnect",
                            req_dtype.value,
                        )

            self._last_heartbeat_mono = time.monotonic()
            self._last_heartbeat_at = time.time()
            self._sweeper_wakeup.set()

            if not self._sweeper_started or self._sweeper_thread is None or not self._sweeper_thread.is_alive():
                self._sweeper_started = True
                t = threading.Thread(target=self._gc_sweeper_loop, name="densor-gc", daemon=True)
                self._sweeper_thread = t
                t.start()
            if cluster_changed or self._p2p_controller is None or self._p2p_controller.cluster is not self._cluster:
                self._configure_p2p()
            return self._cluster

    def _configure_p2p(self) -> p2p_mod.ControllerP2P | None:
        """Configure the P2P topology on the active cluster, falling back silently on failure.

        Returns:
            Ready :class:`ControllerP2P` instance, or ``None`` when unavailable/disabled.
        """
        cluster = self._cluster
        if cluster is None or p2p_mod.p2p_disabled():
            self._p2p_controller = None
            return None
        controller = p2p_mod.ControllerP2P(cluster)
        try:
            controller.configure()
            self._p2p_controller = controller
            cluster._p2p_controller = controller
            return controller
        except Exception as exc:
            self._p2p_controller = None
            try:
                cluster._p2p_controller = None
            except Exception:
                pass
            self._p2p_fallback_count += 1
            logger.debug("P2P topology configuration unavailable; using controller data plane: %s", exc)
            return None

    def _p2p_ready(self) -> p2p_mod.ControllerP2P | None:
        """Return the configured P2P controller if it matches the active cluster.

        Returns:
            Ready controller or ``None``.
        """
        controller = self._p2p_controller
        cluster = self._cluster
        if controller is None or cluster is None or controller.cluster is not cluster or not controller.ready:
            return None
        return controller

    def _p2p_safe_dispatch(
        self,
        jobs: list[tuple[int, dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        """Dispatch P2P jobs with fallback accounting on failure.

        Args:
            jobs: Worker-indexed job descriptors.

        Returns:
            Per-job result dictionaries.

        Raises:
            Exception: Propagates P2P job failures to the caller.
        """
        controller = self._p2p_ready()
        if controller is None:
            raise RuntimeError("P2P controller not ready")
        return controller.dispatch_jobs(jobs)

    def _free_temp_shards(self, by_worker: dict[int, list[int]], *, fire_and_forget: bool = True) -> None:
        """Schedule FREE RPCs for temporary P2P shards in worker FIFO order.

        Args:
            by_worker: Mapping from worker index to temporary shard IDs.
            fire_and_forget: Enqueue asynchronously when async dispatch is enabled.
        """
        items = [
            (w_idx, {"cmd": RpcCommand.FREE, "shard_ids": sids}, b"")
            for w_idx, sids in by_worker.items()
            if sids
        ]
        if items:
            try:
                self._dispatch_rpc(items, fire_and_forget=fire_and_forget, op_name="densor::p2p_free")
            except Exception:
                pass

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
        self._sweeper_started = False
        self._sweeper_wakeup.set()
        try:
            if self._cluster is not None:
                self._cluster.unregister_session()
                self._cluster.close()
        except Exception:
            pass
        finally:
            if self._cluster is not None:
                try:
                    self._cluster._p2p_controller = None
                except Exception:
                    pass
            self._cluster = None
            self._p2p_controller = None
            self._storages.clear()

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
            raw = pack_tensor_payload(src, copy=True)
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
            raw = pack_tensor_payload(sl, copy=True)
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

        # Case 5: arbitrary view contained wholly within a single shard's storage span
        if len(entry.shards) > 1 and len(entry.base_shape) >= 1 and all(d > 0 for d in t_shape):
            base_row_elems = _num_elements(entry.base_shape[1:])
            if base_row_elems > 0:
                min_span = 0
                max_span = 0
                for d_sz, d_st in zip(t_shape, t_strides, strict=True):
                    if d_sz > 1:
                        span = (d_sz - 1) * d_st
                        if d_st >= 0:
                            max_span += span
                        else:
                            min_span += span
                elem_min = t_offset + min_span
                elem_max = t_offset + max_span
                if elem_min >= 0:
                    for sh in entry.shards:
                        lo = sh.start * base_row_elems
                        hi = sh.end * base_row_elems
                        if hi > lo and elem_min >= lo and elem_max < hi:
                            return [
                                {
                                    "shard": sh,
                                    "view": {
                                        "shape": list(t_shape),
                                        "stride": list(t_strides),
                                        "offset": t_offset - lo,
                                    },
                                    "start": 0,
                                    "end": int(t_shape[0]) if len(t_shape) >= 1 else 0,
                                }
                            ]

        return None

    def _materialize_densor(self, t: torch.Tensor) -> torch.Tensor:
        """Gather a cross-shard densor view and wrap it as a fresh contiguous densor tensor.

        Args:
            t: Source densor tensor or non-shard-aligned view.

        Returns:
            Contiguous densor tensor with standard dim-0 shard placement.
        """
        return self._wrap_cpu_tensor(self._gather_cpu_tensor(t).contiguous())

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
    def _can_broadcast_small(
        target_shape: tuple[int, ...],
        small: torch.Tensor,
        *,
        allow_expand_trailing: bool = False,
    ) -> bool:
        """Return whether ``small`` broadcasts cleanly across every dim-0 shard of ``target_shape``.

        Args:
            target_shape: Full logical shape of the sharded operand.
            small: Candidate scalar or trailing-axis broadcast tensor.
            allow_expand_trailing: When ``True``, allow ``small`` to expand size-1 trailing
                dimensions of ``target_shape`` (while still never expanding dim 0).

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
            if small.stride()[0] != 0:
                return False
        if allow_expand_trailing:
            return all(
                sd == 1 or td == 1 or sd == td
                for td, sd in zip(reversed(target_shape), reversed(s_shape), strict=False)
            )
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

    @staticmethod
    def _shards_to_views(shards: list[ShardSpec]) -> list[dict[str, Any]]:
        """Convert a list of :class:`ShardSpec` descriptors into view dictionaries.

        Args:
            shards: Shard descriptors to wrap.

        Returns:
            List of ``{"shard", "view", "start", "end"}`` dictionaries.
        """
        return [{"shard": sh, "view": None, "start": sh.start, "end": sh.end} for sh in shards]

    @staticmethod
    def _is_non_overlapping_strided(t: torch.Tensor) -> bool:
        """Return whether ``t``'s layout maps distinct logical indices to distinct storage offsets.

        Args:
            t: Tensor to inspect.

        Returns:
            ``True`` if ``t`` is contiguous or non-overlapping with positive strides.
        """
        if t.is_contiguous():
            return True
        dims = [(int(st), int(sz)) for sz, st in zip(t.shape, t.stride(), strict=True) if int(sz) > 1]
        if any(st <= 0 for st, _ in dims):
            return False
        dims.sort(key=lambda pair: pair[0])
        for i in range(len(dims) - 1):
            st_cur, sz_cur = dims[i]
            st_nxt, _ = dims[i + 1]
            if st_nxt < st_cur * sz_cur:
                return False
        return True

    def _resolve_out_views(
        self,
        ref: StorageEntry | list[dict[str, Any]],
        out: torch.Tensor,
        expected_shape: tuple[int, ...],
        expected_dtype: torch.dtype,
        *,
        input_sids: set[int] | None = None,
    ) -> list[dict[str, Any]] | None:
        """Validate ``out=`` and return per-worker shard/view specs (including strided views).

        Args:
            ref: Reference :class:`StorageEntry` or resolved shard-view list.
            out: Caller-supplied ``out=`` tensor.
            expected_shape: Required output tensor shape.
            expected_dtype: Required output tensor dtype.
            input_sids: Optional set of input storage IDs to guard against aliasing
                when rebinding shards.

        Returns:
            Matching output view descriptor list ``{"shard", "view", "start", "end"}``,
            or ``None`` if CPU fallback is required.
        """
        if not _is_densor(out) or out.dtype != expected_dtype:
            return None
        out_shards = self._resolve_out_shards(ref, out, expected_shape, expected_dtype, input_sids=input_sids)
        if out_shards is not None:
            return self._shards_to_views(out_shards)
        if tuple(int(d) for d in out.shape) != expected_shape or not self._is_non_overlapping_strided(out):
            return None
        ref_views: list[dict[str, Any]] = (
            ref if isinstance(ref, list) else self._shards_to_views(ref.shards)
        )
        out_views = self._resolve_shard_views(out)
        if out_views is None or not self._views_match_split(ref_views, out_views):
            return None
        return out_views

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

    def _p2p_reshard_copy(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        src_views: list[dict[str, Any]],
        dst_entry: StorageEntry,
    ) -> bool:
        """Schedule direct worker-to-worker resharding for a dim-0 row copy.

        Args:
            src: Source densor tensor.
            dst: Destination base-view densor tensor.
            src_views: Resolved source shard views.
            dst_entry: Destination storage entry.

        Returns:
            ``True`` when all direct transfer jobs completed successfully.
        """
        controller = self._p2p_ready()
        if controller is None or src.ndim == 0:
            return False
        dst_shape = tuple(int(d) for d in dst.shape)
        src_shape = tuple(int(d) for d in src.shape)
        if src_shape != dst_shape or len(src_views) == 0 or dst_shape[0] <= 0:
            return False
        for v in src_views:
            view = v.get("view")
            if view is None:
                continue
            if view.get("stride") is not None or int(view.get("offset", 0)) != 0:
                return False
            v_rows = int(v["end"]) - int(v["start"])
            if tuple(int(d) for d in view.get("shape", [])) != (v_rows, *src_shape[1:]):
                return False
        try:
            src_entry = self._get_entry(src)
        except KeyError:
            return False
        if src_entry.storage_id == dst_entry.storage_id:
            return False
        src_shard_keys = {(int(v["shard"].worker_idx), int(v["shard"].shard_id)) for v in src_views}
        dst_shard_keys = {(int(sh.worker_idx), int(sh.shard_id)) for sh in dst_entry.shards}
        if src_shard_keys & dst_shard_keys:
            return False
        if len(dst_entry.shards) == 0:
            return False
        src_row_elems = _num_elements(src_shape[1:])
        dst_row_elems = _num_elements(dst_shape[1:])
        if src_row_elems <= 0 or dst_row_elems <= 0 or src_row_elems != dst_row_elems:
            return False
        row_elems = src_row_elems
        # Validate complete row coverage on both source and destination.
        src_sorted = sorted(src_views, key=lambda v: int(v["start"]))
        cursor = 0
        for v in src_sorted:
            if int(v["start"]) != cursor or int(v["end"]) < int(v["start"]):
                return False
            cursor = int(v["end"])
        if cursor != dst_shape[0]:
            return False
        dst_sorted = sorted(dst_entry.shards, key=lambda sh: (int(sh.start), int(sh.end)))
        cursor = 0
        for sh in dst_sorted:
            if int(sh.start) != cursor or int(sh.end) < int(sh.start):
                return False
            cursor = int(sh.end)
        if cursor != dst_shape[0]:
            return False
        src_dtype = dtype_to_name(src.dtype)
        dst_dtype = dtype_to_name(dst.dtype)
        itemsize = torch.empty((), dtype=src.dtype).element_size()
        chunk_bytes = p2p_mod.resolve_p2p_chunk_bytes(getattr(controller, "chunk_bytes", None))
        chunk_elems = max(1, int(chunk_bytes) // max(1, int(itemsize)))
        owner_pid = os.getpid()
        jobs: list[tuple[int, dict[str, Any]]] = []
        for v in src_sorted:
            s_sh = v["shard"]
            s_view = v.get("view")
            sv_start = int(v["start"])
            sv_end = int(v["end"])
            for d_sh in dst_sorted:
                lo = max(sv_start, int(d_sh.start))
                hi = min(sv_end, int(d_sh.end))
                if hi <= lo:
                    continue
                rows = hi - lo
                src_elem_start = (lo - sv_start) * row_elems
                dst_elem_start = (lo - int(d_sh.start)) * row_elems
                elem_count = rows * row_elems
                src_worker = int(s_sh.worker_idx)
                dst_worker = int(d_sh.worker_idx)
                dst_shard_shape = [int(d_sh.end - d_sh.start), *src_shape[1:]]
                meta = {
                    "storage_id": dst_entry.storage_id,
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": int(d_sh.start),
                    "end": int(d_sh.end),
                }
                if src_worker == dst_worker:
                    job_id = controller.new_job_id("reshard")
                    jobs.append(
                        (
                            src_worker,
                            {
                                **meta,
                                "cmd": RpcCommand.SEND_SHARD,
                                "job_id": job_id,
                                "peer_id": None,
                                "src_id": int(s_sh.shard_id),
                                "src_view": s_view,
                                "src_elem_start": src_elem_start,
                                "out_id": int(d_sh.shard_id),
                                "out_view": None,
                                "dest_elem_start": dst_elem_start,
                                "elem_count": elem_count,
                                "chunk_elems": chunk_elems,
                                "dtype": src_dtype,
                                "out_dtype": dst_dtype,
                                "out_shape": dst_shard_shape,
                            },
                        )
                    )
                else:
                    job_id = controller.new_job_id("reshard")
                    jobs.append(
                        (
                            src_worker,
                            {
                                **meta,
                                "cmd": RpcCommand.SEND_SHARD,
                                "job_id": job_id,
                                "peer_id": dst_worker,
                                "src_id": int(s_sh.shard_id),
                                "src_view": s_view,
                                "src_elem_start": src_elem_start,
                                "elem_count": elem_count,
                                "chunk_elems": chunk_elems,
                                "dtype": src_dtype,
                            },
                        )
                    )
                    jobs.append(
                        (
                            dst_worker,
                            {
                                **meta,
                                "cmd": RpcCommand.RECV_SHARD,
                                "job_id": job_id,
                                "peer_id": src_worker,
                                "out_id": int(d_sh.shard_id),
                                "out_view": None,
                                "dest_elem_start": dst_elem_start,
                                "elem_count": elem_count,
                                "chunk_elems": chunk_elems,
                                "dtype": src_dtype,
                                "out_dtype": dst_dtype,
                                "out_shape": dst_shard_shape,
                            },
                        )
                    )
        if not jobs:
            return True
        self._flush_cluster()
        try:
            self._p2p_safe_dispatch(jobs)
            return True
        except Exception as exc:
            self._p2p_fallback_count += 1
            logger.debug("P2P reshard failed; falling back to controller path: %s", exc)
            return False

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

            if (
                src_views is not None
                and self._is_base_view(dst, dst_entry)
                and tuple(int(d) for d in src.shape) == dst_entry.base_shape
                and self._p2p_reshard_copy(src, dst, src_views, dst_entry)
            ):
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
        if t.dtype in FP8_DTYPES and op != UnaryOp.CAST:
            return None
        views = self._resolve_shard_views(t)
        if views is None and not inplace:
            t = self._materialize_densor(t)
            views = self._resolve_shard_views(t)
        if views is None:
            return None
        entry = self._get_entry(t)
        if op in _FLOAT_ONLY_UNARY_OPS and not t.is_floating_point():
            if not (op == UnaryOp.DIV_SCALAR and kwargs.get("rounding_mode") is not None):
                return None
        if op in (UnaryOp.NEG, UnaryOp.SIGN, UnaryOp.REMAINDER_SCALAR) and t.dtype == torch.bool:
            return None
        if op in (
            UnaryOp.BITWISE_NOT,
            UnaryOp.BITWISE_AND_SCALAR,
            UnaryOp.BITWISE_OR_SCALAR,
            UnaryOp.BITWISE_XOR_SCALAR,
        ) and t.is_floating_point():
            return None
        if op in _SCALAR_UNARY_OPS:
            scalar = kwargs["scalar"]
            if op in (
                UnaryOp.BITWISE_AND_SCALAR,
                UnaryOp.BITWISE_OR_SCALAR,
                UnaryOp.BITWISE_XOR_SCALAR,
            ) and isinstance(scalar, float):
                return None
            if op == UnaryOp.DIV_SCALAR and kwargs.get("rounding_mode") is None:
                if torch.result_type(t, scalar) != t.dtype:
                    return None
            elif op in (UnaryOp.ADD_SCALAR, UnaryOp.SUB_SCALAR, UnaryOp.MUL_SCALAR):
                if torch.result_type(t, scalar) != t.dtype:
                    return None
            elif inplace and torch.result_type(t, scalar) != t.dtype:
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

        if op in _BOOL_OUT_UNARY_OPS:
            out_dtype = torch.bool
        elif op in (UnaryOp.FLOOR_DIVIDE_SCALAR, UnaryOp.REMAINDER_SCALAR, UnaryOp.DIV_SCALAR):
            out_dtype = torch.result_type(t, kwargs["scalar"])
            if op == UnaryOp.DIV_SCALAR and kwargs.get("rounding_mode") is None and not out_dtype.is_floating_point:
                out_dtype = torch.get_default_dtype()
        else:
            out_dtype = t.dtype
        shape_t = tuple(int(d) for d in t.shape)
        if inplace:
            if not self._is_base_view(t, entry):
                return None
            out_views = self._shards_to_views(entry.shards)
        elif out is not None:
            out_views_opt = self._resolve_out_views(views, out, shape_t, out_dtype, input_sids={entry.storage_id})
            if out_views_opt is None:
                return None
            out_views = out_views_opt
        else:
            out_shards = self._make_shards_from_views(views)
            out_views = self._shards_to_views(out_shards)
        owner_pid = os.getpid()
        items = [
            (
                v["shard"].worker_idx,
                {
                    "cmd": RpcCommand.UNARY,
                    "in_id": v["shard"].shard_id,
                    "out_id": ov["shard"].shard_id,
                    "in_view": v["view"],
                    "out_view": ov["view"],
                    "op": op,
                    "inplace": inplace,
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": ov["start"],
                    "end": ov["end"],
                    **kwargs,
                },
                b"",
            )
            for v, ov in zip(views, out_views, strict=True)
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        if inplace:
            return t
        if out is not None:
            return out
        return self._wrap_shards(shape_t, out_dtype, [ov["shard"] for ov in out_views])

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
        rounding_mode: str | None = None,
        value: Any = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute a distributed elementwise binary operation on matching or broadcast shards.

        Args:
            a: Left-hand operand tensor or scalar.
            b: Right-hand operand tensor or scalar.
            op: Worker ``BINARY`` operation enum.
            inplace: Modify ``a`` in place when ``True``.
            alpha: Optional scaling multiplier for ``add``/``sub``.
            threshold: Optional threshold scalar for ``threshold_backward``.
            weight: Optional interpolation scalar for ``lerp_scalar``.
            approximate: GELU approximation mode for ``gelu_backward``.
            rounding_mode: Optional division rounding mode (``"floor"`` / ``"trunc"``).
            value: Fill scalar value for ``masked_fill_scalar``.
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
            if op == BinaryOp.DIV:
                extra = {"rounding_mode": rounding_mode} if rounding_mode is not None else {}
                return self._handle_unary(a, UnaryOp.DIV_SCALAR, inplace=inplace, out=out, scalar=b, **extra)
            if op in (
                BinaryOp.MUL,
                BinaryOp.FLOOR_DIVIDE,
                BinaryOp.REMAINDER,
                BinaryOp.BITWISE_AND,
                BinaryOp.BITWISE_OR,
                BinaryOp.BITWISE_XOR,
            ):
                return self._handle_unary(a, _BINARY_TO_SCALAR_UNARY[op], inplace=inplace, out=out, scalar=b)
        if not inplace and b_is_d and isinstance(a, (int, float, bool)):
            if op in (
                BinaryOp.ADD,
                BinaryOp.MUL,
                BinaryOp.BITWISE_AND,
                BinaryOp.BITWISE_OR,
                BinaryOp.BITWISE_XOR,
            ):
                if op == BinaryOp.ADD:
                    return self._handle_unary(b, UnaryOp.ADD_SCALAR, inplace=False, out=out, scalar=a, alpha=alpha)
                return self._handle_unary(b, _BINARY_TO_SCALAR_UNARY[op], inplace=False, out=out, scalar=a)
            if op in (BinaryOp.SUB, BinaryOp.DIV, BinaryOp.FLOOR_DIVIDE, BinaryOp.REMAINDER):
                a_dt = (
                    b.dtype
                    if isinstance(a, (int, float)) and not isinstance(a, bool) and torch.result_type(b, a) == b.dtype
                    else None
                )
                a = torch.tensor(a, dtype=a_dt)

        if isinstance(a, torch.Tensor):
            if a.dtype in FP8_DTYPES:
                return None
            a_dtype = a.dtype
        else:
            return None

        if isinstance(b, torch.Tensor):
            if b.dtype in FP8_DTYPES:
                return None
            b_dtype = b.dtype
        else:
            return None

        if op == BinaryOp.MASKED_FILL_SCALAR:
            if not a_is_d or b_dtype not in (torch.bool, torch.uint8):
                return None
        if op in (BinaryOp.BITWISE_AND, BinaryOp.BITWISE_OR, BinaryOp.BITWISE_XOR):
            if a.is_floating_point() or b.is_floating_point():
                return None
        if op == BinaryOp.REMAINDER and (a_dtype == torch.bool or b_dtype == torch.bool):
            return None
        if op == BinaryOp.DIV and not inplace and rounding_mode is None and not (a.is_floating_point() or b.is_floating_point()):
            return None
        if op in (BinaryOp.ADD, BinaryOp.SUB) and isinstance(alpha, float) and not (a.is_floating_point() or b.is_floating_point()):
            return None
        if op == BinaryOp.SUB and a_dtype == torch.bool:
            return None

        if op in _BOOL_OUT_BINARY_OPS:
            res_dtype = torch.bool
        elif op == BinaryOp.MASKED_FILL_SCALAR:
            res_dtype = a_dtype
        elif op == BinaryOp.DIV:
            if rounding_mode is not None:
                res_dtype = torch.result_type(a, b)
            else:
                res_dtype = torch.promote_types(a_dtype, b_dtype) if (a.is_floating_point() or b.is_floating_point()) else torch.float32
        else:
            res_dtype = torch.result_type(a, b)
        if inplace and res_dtype != a_dtype:
            return None

        a_views = self._resolve_shard_views(a) if a_is_d else None
        if a_is_d and a_views is None and not inplace:
            a = self._materialize_densor(a)
            a_views = self._resolve_shard_views(a)
        b_views = self._resolve_shard_views(b) if b_is_d else None
        if b_is_d and b_views is None:
            b = self._materialize_densor(b)
            b_views = self._resolve_shard_views(b)
        a_shape = tuple(int(d) for d in a.shape)
        b_shape = tuple(int(d) for d in b.shape)
        owner_pid = os.getpid()

        def _extra_bin_fields() -> dict[str, Any]:
            """Build optional scalar/mode RPC fields for ``RpcCommand.BINARY``."""
            extra: dict[str, Any] = {
                "alpha": alpha,
                "threshold": threshold,
                "weight": weight,
                "approximate": approximate,
            }
            if rounding_mode is not None:
                extra["rounding_mode"] = rounding_mode
            if op == BinaryOp.MASKED_FILL_SCALAR:
                extra["value"] = value
            return extra

        # Case 1: both are densor tensors with matching dim-0 shard splits (exact shape or trailing broadcast)
        if (
            a_views is not None
            and b_views is not None
            and len(a_shape) == len(b_shape) >= 1
            and a_shape[0] == b_shape[0]
            and (not inplace or res_dtype == a_dtype)
            and self._views_match_split(a_views, b_views)
        ):
            try:
                out_shape = tuple(int(d) for d in torch.broadcast_shapes(a_shape, b_shape))
            except RuntimeError:
                out_shape = ()
            if out_shape and out_shape[0] == a_shape[0] and (not inplace or out_shape == a_shape):
                a_entry = self._get_entry(a)
                b_entry = self._get_entry(b)
                if inplace:
                    if not (
                        self._is_base_view(a, a_entry)
                        or (op == BinaryOp.MASKED_FILL_SCALAR and self._is_non_overlapping_strided(a))
                    ):
                        return None
                    out_views = a_views if op == BinaryOp.MASKED_FILL_SCALAR else self._shards_to_views(a_entry.shards)
                elif out is not None:
                    out_views_opt = self._resolve_out_views(
                        a_views, out, out_shape, res_dtype, input_sids={a_entry.storage_id, b_entry.storage_id}
                    )
                    if out_views_opt is None:
                        return None
                    out_views = out_views_opt
                else:
                    out_shards = self._make_shards_from_views(a_views)
                    out_views = self._shards_to_views(out_shards)
                extra_fields = _extra_bin_fields()
                items = [
                    (
                        va["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.BINARY,
                            "a_id": va["shard"].shard_id,
                            "b_id": vb["shard"].shard_id,
                            "a_view": va["view"],
                            "b_view": vb["view"],
                            "out_id": vo["shard"].shard_id,
                            "out_view": vo["view"],
                            "op": op,
                            "inplace": inplace,
                            **extra_fields,
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": vo["start"],
                            "end": vo["end"],
                        },
                        b"",
                    )
                    for va, vb, vo in zip(a_views, b_views, out_views, strict=True)
                ]
                self._dispatch_rpc(items, fire_and_forget=True)
                if inplace:
                    return a
                if out is not None:
                    return out
                return self._wrap_shards(out_shape, res_dtype, [vo["shard"] for vo in out_views])

        # Case 1b: both are densor tensors with equal dim-0 size but mismatched worker shard splits
        if (
            a_views is not None
            and b_views is not None
            and len(a_shape) == len(b_shape) >= 1
            and a_shape[0] == b_shape[0]
            and (not inplace or res_dtype == a_dtype)
            and not self._views_match_split(a_views, b_views)
        ):
            try:
                out_shape = tuple(int(d) for d in torch.broadcast_shapes(a_shape, b_shape))
            except RuntimeError:
                out_shape = ()
            if out_shape and out_shape[0] == a_shape[0] and (not inplace or out_shape == a_shape):
                a_entry = self._get_entry(a)
                b_entry = self._get_entry(b)
                sids = {a_entry.storage_id, b_entry.storage_id}
                use_a_ref = True
                out_views_opt = None
                if inplace:
                    if not (
                        self._is_base_view(a, a_entry)
                        or (op == BinaryOp.MASKED_FILL_SCALAR and self._is_non_overlapping_strided(a))
                    ):
                        return None
                    out_views = a_views if op == BinaryOp.MASKED_FILL_SCALAR else self._shards_to_views(a_entry.shards)
                elif out is not None:
                    out_views_opt = self._resolve_out_views(a_views, out, out_shape, res_dtype, input_sids=sids)
                    if out_views_opt is None:
                        out_views_opt = self._resolve_out_views(b_views, out, out_shape, res_dtype, input_sids=sids)
                        if out_views_opt is None:
                            return None
                        use_a_ref = False
                    out_views = out_views_opt
                else:
                    use_a_ref = len(a_views) >= len(b_views)
                    ref_views = a_views if use_a_ref else b_views
                    out_shards = self._make_shards_from_views(ref_views)
                    out_views = self._shards_to_views(out_shards)

                ref_views = a_views if use_a_ref else b_views
                other_cpu = self._gather_cpu_tensor(b if use_a_ref else a)
                extra_fields = _extra_bin_fields()
                items = []
                for rv, vo in zip(ref_views, out_views, strict=True):
                    other_sl = other_cpu[int(rv["start"]) : int(rv["end"])].contiguous()
                    other_raw = pack_tensor(other_sl)
                    req_d: dict[str, Any] = {
                        "cmd": RpcCommand.BINARY,
                        "out_id": vo["shard"].shard_id,
                        "out_view": vo["view"],
                        "op": op,
                        "inplace": inplace,
                        **extra_fields,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": vo["start"],
                        "end": vo["end"],
                    }
                    if use_a_ref:
                        req_d["a_id"] = rv["shard"].shard_id
                        req_d["a_view"] = rv["view"]
                        req_d["b_id"] = None
                        req_d["b_shape"] = list(other_sl.shape)
                        req_d["b_dtype"] = dtype_to_name(other_sl.dtype)
                    else:
                        req_d["a_id"] = None
                        req_d["a_shape"] = list(other_sl.shape)
                        req_d["a_dtype"] = dtype_to_name(other_sl.dtype)
                        req_d["b_id"] = rv["shard"].shard_id
                        req_d["b_view"] = rv["view"]
                    items.append((rv["shard"].worker_idx, req_d, other_raw))
                self._dispatch_rpc(items, fire_and_forget=True)
                if inplace:
                    return a
                if out is not None:
                    return out
                return self._wrap_shards(out_shape, res_dtype, [vo["shard"] for vo in out_views])

        # Case 2: `a` is sharded and `b` is a CPU tensor or small broadcastable tensor
        if (
            a_views is not None
            and self._can_broadcast_small(a_shape, b, allow_expand_trailing=not inplace)
            and (not inplace or res_dtype == a_dtype)
        ):
            try:
                out_shape = tuple(int(d) for d in torch.broadcast_shapes(a_shape, b_shape))
            except RuntimeError:
                out_shape = ()
            if out_shape and len(out_shape) == len(a_shape) and out_shape[0] == a_shape[0] and (not inplace or out_shape == a_shape):
                a_entry = self._get_entry(a)
                out_dt = res_dtype
                if inplace:
                    if not (
                        self._is_base_view(a, a_entry)
                        or (op == BinaryOp.MASKED_FILL_SCALAR and self._is_non_overlapping_strided(a))
                    ):
                        return None
                    out_views = a_views if op == BinaryOp.MASKED_FILL_SCALAR else self._shards_to_views(a_entry.shards)
                elif out is not None:
                    sids = {a_entry.storage_id} | ({self._get_entry(b).storage_id} if b_is_d else set())
                    out_views_opt = self._resolve_out_views(a_views, out, out_shape, out_dt, input_sids=sids)
                    if out_views_opt is None:
                        return None
                    out_views = out_views_opt
                else:
                    out_shards = self._make_shards_from_views(a_views)
                    out_views = self._shards_to_views(out_shards)

                b_cpu = self._gather_cpu_tensor(b) if b_is_d else b.detach().to(Backend.CPU)
                if len(b_shape) == len(a_shape) > 0 and b_shape[0] != 1 and b.stride()[0] == 0:
                    b_cpu = b_cpu[:1].contiguous()
                if b_cpu.dtype != a_dtype and op in _BINARY_DTYPE_ALIGN_OPS and res_dtype == a_dtype:
                    if b_cpu.numel() == 1 or b_cpu.dtype == a_dtype or torch.result_type(a, b_cpu) == a_dtype:
                        b_cpu = b_cpu.to(dtype=a_dtype)
                b_raw = pack_tensor(b_cpu)
                extra_fields = _extra_bin_fields()
                items = [
                    (
                        va["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.BINARY,
                            "a_id": va["shard"].shard_id,
                            "b_id": None,
                            "a_view": va["view"],
                            "out_id": vo["shard"].shard_id,
                            "out_view": vo["view"],
                            "op": op,
                            "inplace": inplace,
                            **extra_fields,
                            "b_shape": list(b_cpu.shape),
                            "b_dtype": dtype_to_name(b_cpu.dtype),
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": vo["start"],
                            "end": vo["end"],
                        },
                        b_raw,
                    )
                    for va, vo in zip(a_views, out_views, strict=True)
                ]
                self._dispatch_rpc(items, fire_and_forget=True)
                if inplace:
                    return a
                if out is not None:
                    return out
                return self._wrap_shards(out_shape, out_dt, [vo["shard"] for vo in out_views])

        # Case 3: `b` is sharded and `a` is a CPU tensor or small broadcastable tensor
        if (
            not inplace
            and b_views is not None
            and self._can_broadcast_small(b_shape, a, allow_expand_trailing=True)
        ):
            try:
                out_shape = tuple(int(d) for d in torch.broadcast_shapes(a_shape, b_shape))
            except RuntimeError:
                out_shape = ()
            if out_shape and len(out_shape) == len(b_shape) and out_shape[0] == b_shape[0]:
                b_entry = self._get_entry(b)
                out_dt = res_dtype
                if out is not None:
                    sids = {b_entry.storage_id} | ({self._get_entry(a).storage_id} if a_is_d else set())
                    out_views_opt = self._resolve_out_views(b_views, out, out_shape, out_dt, input_sids=sids)
                    if out_views_opt is None:
                        return None
                    out_views = out_views_opt
                else:
                    out_shards = self._make_shards_from_views(b_views)
                    out_views = self._shards_to_views(out_shards)

                a_cpu = self._gather_cpu_tensor(a) if a_is_d else a.detach().to(Backend.CPU)
                if len(a_shape) == len(b_shape) > 0 and a_shape[0] != 1 and a.stride()[0] == 0:
                    a_cpu = a_cpu[:1].contiguous()
                if a_cpu.dtype != b_dtype and op in _BINARY_DTYPE_ALIGN_OPS and res_dtype == b_dtype:
                    if a_cpu.numel() == 1 or torch.result_type(a_cpu, b) == b_dtype:
                        a_cpu = a_cpu.to(dtype=b_dtype)
                a_raw = pack_tensor(a_cpu)
                extra_fields = _extra_bin_fields()
                items = [
                    (
                        vb["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.BINARY,
                            "a_id": None,
                            "b_id": vb["shard"].shard_id,
                            "b_view": vb["view"],
                            "out_id": vo["shard"].shard_id,
                            "out_view": vo["view"],
                            "op": op,
                            "inplace": False,
                            **extra_fields,
                            "a_shape": list(a_cpu.shape),
                            "a_dtype": dtype_to_name(a_cpu.dtype),
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": vo["start"],
                            "end": vo["end"],
                        },
                        a_raw,
                    )
                    for vb, vo in zip(b_views, out_views, strict=True)
                ]
                self._dispatch_rpc(items, fire_and_forget=True)
                if out is not None:
                    return out
                return self._wrap_shards(out_shape, out_dt, [vo["shard"] for vo in out_views])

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
        if any(x.dtype in FP8_DTYPES for x in ops):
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
            out_views = self._shards_to_views(self._get_entry(a).shards)
        elif out is not None:
            out_views_opt = self._resolve_out_views(ref_views, out, target_shape, res_dtype, input_sids=input_sids)
            if out_views_opt is None:
                return None
            out_views = out_views_opt
        else:
            out_shards = self._make_shards_from_views(ref_views)
            out_views = self._shards_to_views(out_shards)

        payload_buf = b"".join(p[2] for p in per_op_payloads if not p[0])
        owner_pid = os.getpid()
        names = ("a", "b", "c")
        items = []
        for w_idx, ov in enumerate(out_views):
            out_sh = ov["shard"]
            req: dict[str, Any] = {
                "cmd": RpcCommand.TERNARY,
                "op": op,
                "out_id": out_sh.shard_id,
                "out_view": ov["view"],
                "inplace": inplace,
                "value": value,
                "session_id": self.session_id,
                "owner_pid": owner_pid,
                "start": ov["start"],
                "end": ov["end"],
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
        return self._wrap_shards(target_shape, res_dtype, [ov["shard"] for ov in out_views])

    def _p2p_reduce_multi_shard(
        self,
        t: torch.Tensor,
        views: list[dict[str, Any]],
        op: ReduceOp,
        norm_dims: list[int] | None,
        keepdim: bool,
        dtype_norm: torch.dtype | None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute a multi-shard SUM/MEAN reduction via P2P reduce-scatter.

        Args:
            t: Input densor tensor.
            views: Resolved per-shard input views.
            op: Reduction operation (SUM or MEAN).
            norm_dims: Normalized reduced dimensions, or ``None`` for full reduction.
            keepdim: Whether reduced dimensions are retained.
            dtype_norm: Optional output dtype override.
            out: Optional preallocated destination densor tensor.

        Returns:
            Newly wrapped result densor tensor (or ``out``), or ``None`` on fallback.
        """
        controller = self._p2p_ready()
        if controller is None or dtype_norm is not None:
            return None
        if op == ReduceOp.MEAN and not (t.is_floating_point() or t.is_complex()):
            return None
        cluster = self._get_cluster()
        n_workers = len(cluster.workers)
        if n_workers <= 1 or not views:
            return None
        workers = sorted({int(v["shard"].worker_idx) for v in views})
        if workers != list(range(n_workers)) or len(views) != n_workers:
            return None
        t_shape = tuple(int(d) for d in t.shape)
        worker_dim = norm_dims
        worker_keepdim = keepdim
        if norm_dims is None:
            result_shape: tuple[int, ...] = ()
        elif keepdim:
            result_shape = tuple(1 if i in norm_dims else s for i, s in enumerate(t_shape))
        else:
            result_shape = tuple(s for i, s in enumerate(t_shape) if i not in norm_dims)
        if len(result_shape) > 0 and result_shape[0] <= 0:
            return None
        expected_dtype = torch.empty((), dtype=t.dtype).sum().dtype
        expected_dtype_name = dtype_to_name(expected_dtype)
        if out is not None:
            if not _is_densor(out) or tuple(int(d) for d in out.shape) != result_shape:
                return None
            if dtype_to_name(out.dtype) != expected_dtype_name:
                return None
            out_entry = self._rebind_if_resized(out, self._get_entry(out))
            if not self._is_base_view(out, out_entry) or len(out_entry.shards) == 0:
                return None
            out_shards = list(out_entry.shards)
        else:
            out_shards = self._plan_shards(result_shape)

        if len(result_shape) == 0:
            rank_rows = [0] * n_workers
            out_id_by_worker: dict[int, int] = {}
            if len(out_shards) != 1:
                return None
            sh0 = out_shards[0]
            rank_rows[int(sh0.worker_idx)] = 1
            out_id_by_worker[int(sh0.worker_idx)] = int(sh0.shard_id)
        else:
            shard_tuples = [(int(sh.worker_idx), int(sh.start), int(sh.end)) for sh in out_shards]
            rank_rows_opt = p2p_mod.rows_for_row_shards(shard_tuples, n_workers)
            if rank_rows_opt is None:
                return None
            rank_rows = rank_rows_opt
            out_id_by_worker = {}
            for sh in out_shards:
                w = int(sh.worker_idx)
                if w in out_id_by_worker:
                    return None
                out_id_by_worker[w] = int(sh.shard_id)

        total_expected_rows = 1 if len(result_shape) == 0 else int(result_shape[0])
        if sum(rank_rows) != total_expected_rows:
            return None

        if op == ReduceOp.MEAN:
            if norm_dims is None:
                denom = int(t.numel())
            else:
                denom = 1
                for d in norm_dims:
                    denom *= int(t_shape[d])
            scale = float("nan") if denom == 0 else (1.0 / denom)
        else:
            scale = 1.0

        self._flush_cluster()
        owner_pid = os.getpid()
        temp_ids: dict[int, int] = {}
        items: list[tuple[int, dict[str, Any], bytes]] = []
        for v in views:
            w = int(v["shard"].worker_idx)
            temp_id = next(self._shard_counter)
            temp_ids[w] = temp_id
            items.append(
                (
                    w,
                    {
                        "cmd": RpcCommand.REDUCE_TO_SHARD,
                        "in_id": v["shard"].shard_id,
                        "in_view": v["view"],
                        "out_id": temp_id,
                        "out_view": None,
                        "op": ReduceOp.SUM if op == ReduceOp.MEAN else op,
                        "dim": worker_dim,
                        "keepdim": worker_keepdim,
                        "dtype": None,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": 0,
                        "end": 0,
                    },
                    b"",
                )
            )
        try:
            results = self._dispatch_rpc(items, fire_and_forget=False, op_name="densor::p2p_reduce_partial")
        except Exception as exc:
            self._p2p_fallback_count += 1
            logger.debug("P2P partial reduction failed; falling back: %s", exc)
            self._free_temp_shards({w: [sid] for w, sid in temp_ids.items()})
            return None
        first_resp, _ = results[0]
        partial_shape = [int(d) for d in first_resp.get("shape", [])]
        partial_dtype_name = str(first_resp.get("dtype", expected_dtype_name))
        result_dtype_name = partial_dtype_name
        total_rows = 1 if len(partial_shape) == 0 else int(partial_shape[0])
        if sum(rank_rows) != total_rows or partial_dtype_name != expected_dtype_name:
            self._free_temp_shards({w: [sid] for w, sid in temp_ids.items()})
            return None
        group = list(range(n_workers))
        jobs: list[tuple[int, dict[str, Any]]] = []
        for w in group:
            job_req: dict[str, Any] = {
                "cmd": RpcCommand.REDUCE_SCATTER,
                "group": group,
                "full_shape": partial_shape,
                "rank_rows": rank_rows,
                "dtype": partial_dtype_name,
                "op": p2p_mod.P2PCollectiveOp.SUM.value,
                "scale": scale,
                "in_id": temp_ids[w],
                "in_view": None,
                "out_id": out_id_by_worker.get(w) if rank_rows[w] > 0 else None,
                "out_view": None,
                "out_dtype": result_dtype_name,
                "session_id": self.session_id,
                "owner_pid": owner_pid,
            }
            if len(result_shape) == 0:
                job_req["out_shape"] = []
            elif rank_rows[w] > 0:
                job_req["out_shape"] = [rank_rows[w], *result_shape[1:]]
            jobs.append((w, job_req))
        try:
            self._p2p_safe_dispatch(jobs)
        except Exception as exc:
            self._p2p_fallback_count += 1
            logger.debug("P2P reduce-scatter failed; falling back: %s", exc)
            self._free_temp_shards({w: [sid] for w, sid in temp_ids.items()})
            if out is None:
                self._free_temp_shards({int(sh.worker_idx): [int(sh.shard_id)] for sh in out_shards})
            return None
        self._free_temp_shards({w: [sid] for w, sid in temp_ids.items()})
        if out is not None:
            return out
        result_dtype = name_to_dtype(result_dtype_name)
        return self._wrap_shards(result_shape, result_dtype, out_shards)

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
        if t.dtype in FP8_DTYPES:
            return None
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
        bool_out_reduce = op in (ReduceOp.ALL, ReduceOp.ANY)

        # Non-dim-0 reduction on multi-shard (or single-shard): keep output distributed on workers!
        if norm_dims is not None and 0 not in norm_dims and len(t.shape) >= 1:
            t_shape = tuple(int(d) for d in t.shape)
            if keepdim:
                out_shape = tuple(1 if i in norm_dims else s for i, s in enumerate(t_shape))
            else:
                out_shape = tuple(s for i, s in enumerate(t_shape) if i not in norm_dims)
            out_dtype = torch.bool if bool_out_reduce else (dtype_norm if dtype_norm is not None else t.dtype)
            if out is not None:
                out_views_opt = self._resolve_out_views(
                    views, out, out_shape, out_dtype, input_sids={t_entry.storage_id}
                )
                if out_views_opt is None:
                    return None
                out_views = out_views_opt
            else:
                out_shards = self._make_shards_from_views(views)
                out_views = self._shards_to_views(out_shards)
            owner_pid = os.getpid()
            items = [
                (
                    v["shard"].worker_idx,
                    {
                        "cmd": RpcCommand.REDUCE_TO_SHARD,
                        "in_id": v["shard"].shard_id,
                        "in_view": v["view"],
                        "out_id": ov["shard"].shard_id,
                        "out_view": ov["view"],
                        "op": op,
                        "dim": norm_dims,
                        "keepdim": keepdim,
                        "dtype": dt_str,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": ov["start"],
                        "end": ov["end"],
                    },
                    b"",
                )
                for v, ov in zip(views, out_views, strict=True)
            ]
            self._dispatch_rpc(items, fire_and_forget=True)
            if out is not None:
                return out
            return self._wrap_shards(out_shape, out_dtype, [ov["shard"] for ov in out_views])

        # Single-shard full or dim-0 reduction
        if len(views) == 1:
            v = views[0]
            if out is not None:
                # Compute expected output shape cleanly
                t_shape = tuple(int(d) for d in t.shape)
                if norm_dims is None:
                    exp_shape: tuple[int, ...] = ()
                elif keepdim:
                    exp_shape = tuple(1 if i in norm_dims else s for i, s in enumerate(t_shape))
                else:
                    exp_shape = tuple(s for i, s in enumerate(t_shape) if i not in norm_dims)
                exp_dtype = torch.bool if bool_out_reduce else (dtype_norm if dtype_norm is not None else t.dtype)
                if not _is_densor(out) or out.dtype != exp_dtype:
                    return None
                out_entry = self._rebind_if_resized(out, self._get_entry(out))
                if self._is_base_view(out, out_entry):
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
                                        "out_view": None,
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
                elif tuple(int(d) for d in out.shape) == exp_shape and self._is_non_overlapping_strided(out):
                    out_views_1 = self._resolve_shard_views(out)
                    if out_views_1 is not None and len(out_views_1) == 1 and out_views_1[0]["shard"].worker_idx == v["shard"].worker_idx:
                        ov1 = out_views_1[0]
                        self._dispatch_rpc(
                            [
                                (
                                    v["shard"].worker_idx,
                                    {
                                        "cmd": RpcCommand.REDUCE_TO_SHARD,
                                        "in_id": v["shard"].shard_id,
                                        "in_view": v["view"],
                                        "out_id": ov1["shard"].shard_id,
                                        "out_view": ov1["view"],
                                        "op": op,
                                        "dim": norm_dims,
                                        "keepdim": keepdim,
                                        "dtype": dt_str,
                                        "session_id": self.session_id,
                                        "owner_pid": os.getpid(),
                                        "start": ov1["start"],
                                        "end": ov1["end"],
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
        if op in (ReduceOp.SUM, ReduceOp.MEAN) and self._p2p_ready() is not None:
            p2p_reduced = self._p2p_reduce_multi_shard(t, views, op, norm_dims, keepdim, dtype_norm, out=out)
            if p2p_reduced is not None:
                return p2p_reduced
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
            Updated ``out_t``, or ``None`` if ``out_t`` is not a base or non-overlapping view.
        """
        if not _is_densor(out_t):
            return None
        out_entry = self._rebind_if_resized(out_t, self._get_entry(out_t))
        res_shape = tuple(int(d) for d in res.shape)
        if not self._is_base_view(out_t, out_entry):
            if tuple(int(d) for d in out_t.shape) == res_shape and self._is_non_overlapping_strided(out_t):
                return self._handle_copy_from(res.to(dtype=out_t.dtype), out_t)
            return None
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

    def _p2p_replicate_matrix(
        self,
        b: torch.Tensor,
        b_views: list[dict[str, Any]],
        target_workers: list[int],
        out_dtype_name: str,
    ) -> dict[int, int] | None:
        """Replicate a row-sharded densor matrix onto target workers via P2P ALL_GATHER.

        Args:
            b: Source densor matrix.
            b_views: Resolved source shard views.
            target_workers: Worker indices that need the replicated matrix.
            out_dtype_name: Destination dtype name on each worker.

        Returns:
            Mapping from worker index to temporary full-matrix shard ID, or ``None``
            when the layout is unsupported or P2P fails.
        """
        controller = self._p2p_ready()
        if controller is None or b.ndim < 1 or any(v.get("view") is not None for v in b_views):
            return None
        n_workers = len(self._get_cluster().workers)
        if n_workers <= 0:
            return None
        in_by_worker: dict[int, tuple[int, int, int]] = {}
        for v in b_views:
            w = int(v["shard"].worker_idx)
            if w < 0 or w >= n_workers or w in in_by_worker:
                return None
            in_by_worker[w] = (int(v["shard"].shard_id), int(v["start"]), int(v["end"]))
        if any(w < 0 or w >= n_workers for w in target_workers) or not target_workers:
            return None
        group = sorted(set(int(w) for w in target_workers) | set(in_by_worker.keys()))
        rank_rows: list[int] = []
        cursor = 0
        total_rows = int(b.shape[0]) if b.ndim >= 1 else 1
        for w in group:
            entry = in_by_worker.get(w)
            if entry is None:
                rank_rows.append(0)
                continue
            _sid, start, end = entry
            if start != cursor or end < start:
                return None
            rank_rows.append(end - start)
            cursor = end
        if cursor != total_rows:
            return None
        self._flush_cluster()
        src_dtype_name = dtype_to_name(b.dtype)
        temp_ids: dict[int, int] = {}
        jobs: list[tuple[int, dict[str, Any]]] = []
        for rank, w in enumerate(group):
            out_id = next(self._shard_counter)
            temp_ids[w] = out_id
            rows = rank_rows[rank]
            in_id = in_by_worker[w][0] if rows > 0 else None
            jobs.append(
                (
                    w,
                    {
                        "cmd": RpcCommand.ALL_GATHER,
                        "group": group,
                        "full_shape": list(int(d) for d in b.shape) if b.ndim >= 1 else [],
                        "rank_rows": rank_rows,
                        "dtype": src_dtype_name,
                        "in_id": in_id,
                        "in_view": None,
                        "out_id": out_id,
                        "out_shape": list(int(d) for d in b.shape) if b.ndim >= 1 else [],
                        "out_dtype": out_dtype_name,
                        "session_id": self.session_id,
                        "owner_pid": os.getpid(),
                    },
                )
            )
        try:
            self._p2p_safe_dispatch(jobs)
        except Exception as exc:
            self._p2p_fallback_count += 1
            logger.debug("P2P matrix all-gather failed; falling back to controller path: %s", exc)
            self._free_temp_shards({w: [sid] for w, sid in temp_ids.items()}, fire_and_forget=False)
            return None
        return temp_ids

    def _p2p_mm_partial_sum(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        a_t_views: list[dict[str, Any]],
        b_views: list[dict[str, Any]],
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Run transpose-A ``MM_PARTIAL`` and P2P reduce-scatter sum without controller payloads.

        Args:
            a: Original left-hand densor matrix before transpose.
            b: Right-hand densor matrix.
            a_t_views: Resolved transposed-A shard views.
            b_views: Resolved B shard views aligned with ``a_t_views``.
            out: Optional preallocated destination densor tensor.

        Returns:
            Newly wrapped row-sharded result densor tensor (or ``out``), or ``None`` on fallback.
        """
        controller = self._p2p_ready()
        if controller is None or a.ndim != 2:
            return None
        cluster = self._get_cluster()
        n_workers = len(cluster.workers)
        if n_workers <= 1:
            return None
        pair_workers = [int(va["shard"].worker_idx) for va, _vb in zip(a_t_views, b_views, strict=True)]
        if sorted(pair_workers) != list(range(n_workers)):
            return None
        mm_out_shape = (int(a.shape[0]), int(b.shape[1]))
        self._flush_cluster()
        owner_pid = os.getpid()
        partial_ids: dict[int, int] = {}
        partial_items: list[tuple[int, dict[str, Any], bytes]] = []
        for va, vb in zip(a_t_views, b_views, strict=True):
            w = int(va["shard"].worker_idx)
            out_id = next(self._shard_counter)
            partial_ids[w] = out_id
            partial_items.append(
                (
                    w,
                    {
                        "cmd": RpcCommand.MM_PARTIAL,
                        "a_id": va["shard"].shard_id,
                        "b_id": vb["shard"].shard_id,
                        "a_view": va["view"],
                        "b_view": vb["view"],
                        "transpose_a": True,
                        "out_id": out_id,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                    },
                    b"",
                )
            )
        try:
            partial_results = self._dispatch_rpc(partial_items, fire_and_forget=False, op_name="densor::mm_partial")
        except Exception as exc:
            self._p2p_fallback_count += 1
            logger.debug("P2P MM_PARTIAL precompute failed; falling back: %s", exc)
            self._free_temp_shards({w: [sid] for w, sid in partial_ids.items()})
            return None
        if not partial_results:
            self._free_temp_shards({w: [sid] for w, sid in partial_ids.items()})
            return None
        first_resp, _ = partial_results[0]
        partial_shape = [int(d) for d in first_resp.get("shape", list(mm_out_shape))]
        partial_dtype = str(first_resp.get("dtype", dtype_to_name(a.dtype)))
        if len(partial_shape) != 2 or (int(partial_shape[0]), int(partial_shape[1])) != mm_out_shape:
            self._free_temp_shards({w: [sid] for w, sid in partial_ids.items()})
            return None
        if out is not None:
            if not _is_densor(out) or tuple(int(d) for d in out.shape) != mm_out_shape:
                self._free_temp_shards({w: [sid] for w, sid in partial_ids.items()})
                return None
            if dtype_to_name(out.dtype) != dtype_to_name(a.dtype):
                self._free_temp_shards({w: [sid] for w, sid in partial_ids.items()})
                return None
            out_entry = self._rebind_if_resized(out, self._get_entry(out))
            if not self._is_base_view(out, out_entry) or len(out_entry.shards) == 0:
                self._free_temp_shards({w: [sid] for w, sid in partial_ids.items()})
                return None
            out_shards = list(out_entry.shards)
        else:
            out_shards = self._plan_shards(mm_out_shape)
        shard_tuples = [(int(sh.worker_idx), int(sh.start), int(sh.end)) for sh in out_shards]
        rank_rows = p2p_mod.rows_for_row_shards(shard_tuples, n_workers)
        if rank_rows is None:
            self._free_temp_shards({w: [sid] for w, sid in partial_ids.items()})
            return None
        out_id_by_worker: dict[int, int] = {}
        for sh in out_shards:
            w = int(sh.worker_idx)
            if w in out_id_by_worker:
                self._free_temp_shards({w2: [sid] for w2, sid in partial_ids.items()})
                return None
            out_id_by_worker[w] = int(sh.shard_id)
        group = list(range(n_workers))
        jobs: list[tuple[int, dict[str, Any]]] = []
        for w in group:
            jobs.append(
                (
                    w,
                    {
                        "cmd": RpcCommand.REDUCE_SCATTER,
                        "group": group,
                        "full_shape": partial_shape,
                        "rank_rows": rank_rows,
                        "dtype": partial_dtype,
                        "op": p2p_mod.P2PCollectiveOp.SUM.value,
                        "scale": 1.0,
                        "in_id": partial_ids[w],
                        "in_view": None,
                        "out_id": out_id_by_worker.get(w) if rank_rows[w] > 0 else None,
                        "out_view": None,
                        "out_shape": [rank_rows[w], *mm_out_shape[1:]] if rank_rows[w] > 0 else [],
                        "out_dtype": dtype_to_name(a.dtype),
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                    },
                )
            )
        try:
            self._p2p_safe_dispatch(jobs)
        except Exception as exc:
            self._p2p_fallback_count += 1
            logger.debug("P2P MM_PARTIAL reduce-scatter failed; falling back: %s", exc)
            self._free_temp_shards({w: [sid] for w, sid in partial_ids.items()})
            if out is None:
                self._free_temp_shards({int(sh.worker_idx): [int(sh.shard_id)] for sh in out_shards})
            return None
        self._free_temp_shards({w: [sid] for w, sid in partial_ids.items()})
        if out is not None:
            return out
        return self._wrap_shards(mm_out_shape, a.dtype, out_shards)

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
        if not (_is_densor(a) and a.ndim == 2 and b.ndim == 2 and a.is_floating_point() and a.dtype not in FP8_DTYPES and b.dtype not in FP8_DTYPES):
            return None
        out_shape = (int(a.shape[0]), int(b.shape[1]))
        if out_shape[0] == 0 or out_shape[1] == 0:
            if out is not None:
                if _is_densor(out) and tuple(int(d) for d in out.shape) == out_shape and out.dtype == a.dtype:
                    return out
                return None
            return self._wrap_cpu_tensor(torch.empty(out_shape, dtype=a.dtype))

        a_views = self._resolve_shard_views(a)
        if a_views is None:
            # Handle A^T @ B where A's transposed rows (dim=1 of A) align with B's dim=0 shards
            a_t_views = self._resolve_transposed_2d_shard_views(a)
            b_views = self._resolve_shard_views(b) if _is_densor(b) else None
            if a_t_views is not None and b_views is not None and self._views_match_split(a_t_views, b_views):
                if alpha == 1 and bias is None:
                    p2p_partial = self._p2p_mm_partial_sum(a, b, a_t_views, b_views, out=out)
                    if p2p_partial is not None:
                        return p2p_partial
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
            a = self._materialize_densor(a)
            a_views = self._resolve_shard_views(a)
            if a_views is None:
                return None

        a_entry = self._get_entry(a)
        input_sids = {a_entry.storage_id} | ({self._get_entry(b).storage_id} if _is_densor(b) else set())
        if out is not None:
            out_views = self._resolve_out_views(a_views, out, out_shape, a.dtype, input_sids=input_sids)
            if out_views is None:
                return None
        else:
            out_shards = self._make_shards_from_views(a_views)
            out_views = self._shards_to_views(out_shards)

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
        has_2d_bias = bias is not None and bias.ndim == 2 and int(bias.shape[0]) > 1
        if not colocated_b and not has_2d_bias and b_views is not None and self._p2p_ready() is not None:
            target_workers = sorted({int(v["shard"].worker_idx) for v in a_views})
            p2p_temps = self._p2p_replicate_matrix(b, b_views, target_workers, dtype_to_name(a.dtype))
            if p2p_temps is not None:
                try:
                    bias_raw = b""
                    bias_shape: list[int] | None = None
                    bias_dtype: str | None = None
                    if bias is not None:
                        bias_cpu = self._gather_cpu_tensor(bias) if _is_densor(bias) else bias.detach().to(Backend.CPU)
                        if bias_cpu.dtype != a.dtype:
                            bias_cpu = bias_cpu.to(a.dtype)
                        bias_raw = pack_tensor(bias_cpu)
                        bias_shape = list(bias_cpu.shape)
                        bias_dtype = dtype_to_name(bias_cpu.dtype)
                    op_kind = MatmulOp.ADDMM if bias is not None else MatmulOp.MM
                    p2p_items: list[tuple[int, dict[str, Any], bytes]] = []
                    for va, ov in zip(a_views, out_views, strict=True):
                        w_idx = int(va["shard"].worker_idx)
                        b_id = p2p_temps.get(w_idx)
                        if b_id is None:
                            self._free_temp_shards({w: [sid] for w, sid in p2p_temps.items()}, fire_and_forget=False)
                            return None
                        mm_req: dict[str, Any] = {
                            "cmd": RpcCommand.MM,
                            "op": op_kind,
                            "a_id": va["shard"].shard_id,
                            "b_id": b_id,
                            "a_view": va["view"],
                            "b_view": None,
                            "out_id": ov["shard"].shard_id,
                            "out_view": ov["view"],
                            "b_nbytes": 0,
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": ov["start"],
                            "end": ov["end"],
                        }
                        if bias is not None:
                            mm_req["bias_shape"] = bias_shape
                            mm_req["bias_dtype"] = bias_dtype
                            mm_req["bias_nbytes"] = len(bias_raw)
                            mm_req["beta"] = beta
                            mm_req["alpha"] = alpha
                        p2p_items.append((w_idx, mm_req, bias_raw))
                    self._dispatch_rpc(p2p_items, fire_and_forget=True)
                    self._free_temp_shards({w: [sid] for w, sid in p2p_temps.items()}, fire_and_forget=True)
                    if out is not None:
                        return out
                    return self._wrap_shards(out_shape, a.dtype, [ov["shard"] for ov in out_views])
                except Exception:
                    self._free_temp_shards({w: [sid] for w, sid in p2p_temps.items()}, fire_and_forget=False)
                    raise

        if colocated:
            assert b_views is not None
            va = a_views[0]
            vb = b_views[0]
            ov = out_views[0]
            mm_req: dict[str, Any] = {
                "cmd": RpcCommand.MM,
                "op": MatmulOp.ADDMM if bias is not None else MatmulOp.MM,
                "a_id": va["shard"].shard_id,
                "b_id": vb["shard"].shard_id,
                "a_view": va["view"],
                "b_view": vb["view"],
                "out_id": ov["shard"].shard_id,
                "out_view": ov["view"],
                "b_nbytes": 0,
                "session_id": self.session_id,
                "owner_pid": owner_pid,
                "start": ov["start"],
                "end": ov["end"],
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
            return self._wrap_shards(out_shape, a.dtype, [ov["shard"] for ov in out_views])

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
                    "out_id": ov["shard"].shard_id,
                    "out_view": ov["view"],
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
                    "start": ov["start"],
                    "end": ov["end"],
                },
                payload,
            )
            for va, ov in zip(a_views, out_views, strict=True)
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        if out is not None:
            return out
        return self._wrap_shards(out_shape, a.dtype, [ov["shard"] for ov in out_views])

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
                out_views = self._resolve_out_views(ref_views, out, out_shape, self_t.dtype, input_sids=sids)
                if out_views is None:
                    return None
            else:
                out_shards = self._make_shards_from_views(ref_views)
                out_views = self._shards_to_views(out_shards)
            items = [
                (
                    v["shard"].worker_idx,
                    {
                        "cmd": RpcCommand.INDEX_SELECT,
                        "mode": IndexSelectMode.LOCAL,
                        "in_id": v["shard"].shard_id,
                        "in_view": v["view"],
                        "out_id": ov["shard"].shard_id,
                        "out_view": ov["view"],
                        "dim": norm_dim,
                        "index_id": None,
                        "index_shape": list(idx_cpu.shape),
                        "index_dtype": dtype_to_name(idx_cpu.dtype),
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": ov["start"],
                        "end": ov["end"],
                    },
                    idx_raw,
                )
                for v, ov in zip(views, out_views, strict=True)
            ]
            self._dispatch_rpc(items, fire_and_forget=True)
            if out is not None:
                return out
            return self._wrap_shards(out_shape, self_t.dtype, [ov["shard"] for ov in out_views])

        # Multi-shard dim == 0 index_select: run masked lookup per shard and sum partials
        items = [
            (
                v["shard"].worker_idx,
                {
                    "cmd": RpcCommand.INDEX_SELECT,
                    "mode": IndexSelectMode.VOCAB_PARTIAL,
                    "in_id": v["shard"].shard_id,
                    "in_view": v["view"],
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

    def _handle_argreduce(
        self,
        t: torch.Tensor,
        op: ReduceOp,
        dim: int | None = None,
        keepdim: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute distributed ``argmax`` or ``argmin`` reductions across worker shards.

        Args:
            t: Input densor tensor.
            op: ``ReduceOp.ARGMAX`` or ``ReduceOp.ARGMIN``.
            dim: Optional dimension index to reduce over (``None`` flattens first).
            keepdim: Retain reduced dimensions of size 1 when ``True``.
            out: Optional destination ``out=`` tensor (``int64``).

        Returns:
            ``int64`` index tensor on ``densor``, or ``None`` if CPU fallback is needed.
        """
        if not _is_densor(t) or t.numel() == 0 or t.dtype in FP8_DTYPES or t.dtype == torch.bool:
            return None
        views = self._resolve_shard_views(t)
        if views is None:
            return None
        t_entry = self._get_entry(t)
        t_shape = tuple(int(d) for d in t.shape)
        norm_dim = (int(dim) % t.ndim) if (dim is not None and t.ndim > 0) else dim
        if norm_dim is None:
            out_shape: tuple[int, ...] = tuple(1 for _ in t_shape) if keepdim else ()
        elif keepdim:
            out_shape = tuple(1 if i == norm_dim else s for i, s in enumerate(t_shape))
        else:
            out_shape = tuple(s for i, s in enumerate(t_shape) if i != norm_dim)

        # Non-dim-0 argmax/argmin: fully worker-local, zero gather!
        if norm_dim is not None and norm_dim != 0 and len(t_shape) >= 1:
            if out is not None:
                out_views_opt = self._resolve_out_views(
                    views, out, out_shape, torch.int64, input_sids={t_entry.storage_id}
                )
                if out_views_opt is None:
                    return None
                out_views = out_views_opt
            else:
                out_shards = self._make_shards_from_views(views)
                out_views = self._shards_to_views(out_shards)
            owner_pid = os.getpid()
            items = [
                (
                    v["shard"].worker_idx,
                    {
                        "cmd": RpcCommand.REDUCE_TO_SHARD,
                        "in_id": v["shard"].shard_id,
                        "in_view": v["view"],
                        "out_id": ov["shard"].shard_id,
                        "out_view": ov["view"],
                        "op": op,
                        "dim": norm_dim,
                        "keepdim": keepdim,
                        "dtype": None,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": ov["start"],
                        "end": ov["end"],
                    },
                    b"",
                )
                for v, ov in zip(views, out_views, strict=True)
            ]
            self._dispatch_rpc(items, fire_and_forget=True)
            if out is not None:
                return out
            return self._wrap_shards(out_shape, torch.int64, [ov["shard"] for ov in out_views])

        # Single-shard dim-0 or full argreduce
        if len(views) == 1:
            v = views[0]
            owner_pid = os.getpid()
            if out is None:
                out_sh = ShardSpec(
                    worker_idx=v["shard"].worker_idx,
                    shard_id=next(self._shard_counter),
                    start=0,
                    end=out_shape[0] if out_shape else 0,
                )
                self._dispatch_rpc(
                    [
                        (
                            v["shard"].worker_idx,
                            {
                                "cmd": RpcCommand.REDUCE_TO_SHARD,
                                "in_id": v["shard"].shard_id,
                                "in_view": v["view"],
                                "out_id": out_sh.shard_id,
                                "out_view": None,
                                "op": op,
                                "dim": norm_dim,
                                "keepdim": keepdim,
                                "dtype": None,
                                "session_id": self.session_id,
                                "owner_pid": owner_pid,
                                "start": out_sh.start,
                                "end": out_sh.end,
                            },
                            b"",
                        )
                    ],
                    fire_and_forget=True,
                )
                return self._wrap_shards(out_shape, torch.int64, [out_sh])
            if not _is_densor(out) or out.dtype != torch.int64:
                return None
            out_entry = self._rebind_if_resized(out, self._get_entry(out))
            if self._is_base_view(out, out_entry):
                if tuple(int(d) for d in out.shape) != out_shape:
                    out.resize_(list(out_shape))
                    new_sh = [
                        ShardSpec(
                            worker_idx=v["shard"].worker_idx,
                            shard_id=next(self._shard_counter),
                            start=0,
                            end=out_shape[0] if out_shape else 0,
                        )
                    ]
                    out_entry = self._register_entry(out_entry.storage_id, out_shape, "int64", new_sh)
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
                                    "out_view": None,
                                    "op": op,
                                    "dim": norm_dim,
                                    "keepdim": keepdim,
                                    "dtype": None,
                                    "session_id": self.session_id,
                                    "owner_pid": owner_pid,
                                    "start": out_entry.shards[0].start,
                                    "end": out_entry.shards[0].end,
                                },
                                b"",
                            )
                        ],
                        fire_and_forget=True,
                    )
                    return out
            elif tuple(int(d) for d in out.shape) == out_shape and self._is_non_overlapping_strided(out):
                out_views_1 = self._resolve_shard_views(out)
                if out_views_1 is not None and len(out_views_1) == 1 and out_views_1[0]["shard"].worker_idx == v["shard"].worker_idx:
                    ov1 = out_views_1[0]
                    self._dispatch_rpc(
                        [
                            (
                                v["shard"].worker_idx,
                                {
                                    "cmd": RpcCommand.REDUCE_TO_SHARD,
                                    "in_id": v["shard"].shard_id,
                                    "in_view": v["view"],
                                    "out_id": ov1["shard"].shard_id,
                                    "out_view": ov1["view"],
                                    "op": op,
                                    "dim": norm_dim,
                                    "keepdim": keepdim,
                                    "dtype": None,
                                    "session_id": self.session_id,
                                    "owner_pid": owner_pid,
                                    "start": ov1["start"],
                                    "end": ov1["end"],
                                },
                                b"",
                            )
                        ],
                        fire_and_forget=True,
                    )
                    return out

        # Multi-shard dim-0 or full argreduce: gather per-shard (val, local_idx) pairs
        non_empty = [v for v in views if int(v["end"]) > int(v["start"])]
        if not non_empty:
            return None
        items = [
            (
                v["shard"].worker_idx,
                {
                    "cmd": RpcCommand.REDUCE,
                    "in_id": v["shard"].shard_id,
                    "in_view": v["view"],
                    "op": op,
                    "dim": norm_dim,
                    "with_values": True,
                },
                b"",
            )
            for v in non_empty
        ]
        results = self._dispatch_rpc(items, fire_and_forget=False)
        row_elems = _num_elements(t_shape[1:]) if len(t_shape) > 1 else 1
        val_list: list[torch.Tensor] = []
        idx_list: list[torch.Tensor] = []
        for v, (resp, raw) in zip(non_empty, results, strict=True):
            v_nb = int(resp["val_nbytes"])
            val_t = unpack_tensor(raw[:v_nb], resp["val_shape"], resp["val_dtype"])
            idx_t = unpack_tensor(raw[v_nb:], resp["idx_shape"], resp["idx_dtype"])
            offset = int(v["start"]) if norm_dim == 0 else int(v["start"]) * row_elems
            val_list.append(val_t)
            idx_list.append(idx_t + offset)

        vals = torch.stack(val_list, dim=0)
        idxs = torch.stack(idx_list, dim=0)
        win = torch.argmax(vals, dim=0) if op == ReduceOp.ARGMAX else torch.argmin(vals, dim=0)
        res = idxs.gather(0, win.unsqueeze(0)).squeeze(0).reshape(out_shape)
        if out is not None:
            return self._copy_cpu_to_out(res, out)
        return self._wrap_cpu_tensor(res)

    def _handle_arange(
        self,
        start: int | float,
        end: int | float,
        step: int | float,
        out: torch.Tensor,
    ) -> torch.Tensor | None:
        """Execute ``aten::arange.out`` / ``aten::arange.start_out`` directly on worker shards.

        Args:
            start: Sequence start value.
            end: Exclusive sequence end value.
            step: Step size between consecutive elements.
            out: Preallocated destination ``out=`` densor tensor.

        Returns:
            Updated ``out`` tensor, or ``None`` if CPU fallback is required.
        """
        if not _is_densor(out) or out.ndim > 1:
            return None
        if isinstance(start, float) or isinstance(end, float) or isinstance(step, float) or out.is_floating_point():
            f_start, f_end, f_step = float(start), float(end), float(step)
            if f_step == 0.0 or (f_step > 0.0 and f_end < f_start) or (f_step < 0.0 and f_end > f_start):
                return None
            if f_end == f_start:
                numel = 0
            else:
                numel = int(math.ceil((f_end - f_start) / f_step))
            start_payload: int | float = f_start
            step_payload: int | float = f_step
        else:
            i_start, i_end, i_step = int(start), int(end), int(step)
            if i_step == 0 or (i_step > 0 and i_end < i_start) or (i_step < 0 and i_end > i_start):
                return None
            if i_end == i_start:
                numel = 0
            else:
                diff = (i_end - i_start) if i_step > 0 else (i_start - i_end)
                abs_step = abs(i_step)
                numel = (diff + abs_step - 1) // abs_step
            start_payload = i_start
            step_payload = i_step

        expected_shape = (numel,)
        out_entry = self._rebind_if_resized(out, self._get_entry(out))
        if self._is_base_view(out, out_entry):
            if tuple(int(d) for d in out.shape) != expected_shape:
                out.resize_(list(expected_shape))
                new_shards = self._plan_shards(expected_shape)
                out_entry = self._register_entry(
                    out_entry.storage_id,
                    expected_shape,
                    dtype_to_name(out.dtype),
                    new_shards,
                )
            out_views = self._shards_to_views(out_entry.shards)
        else:
            if tuple(int(d) for d in out.shape) != expected_shape or not self._is_non_overlapping_strided(out):
                return None
            resolved = self._resolve_shard_views(out)
            if resolved is None:
                return None
            out_views = resolved

        dt_name = dtype_to_name(out.dtype)
        owner_pid = os.getpid()
        items = [
            (
                ov["shard"].worker_idx,
                {
                    "cmd": RpcCommand.ARANGE,
                    "out_id": ov["shard"].shard_id,
                    "out_view": ov["view"],
                    "dtype": dt_name,
                    "start_val": start_payload,
                    "step": step_payload,
                    "shard_start": int(ov["start"]),
                    "shard_end": int(ov["end"]),
                    "storage_id": out_entry.storage_id,
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": int(ov["start"]),
                    "end": int(ov["end"]),
                },
                b"",
            )
            for ov in out_views
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        return out

    def _handle_cumsum(
        self,
        t: torch.Tensor,
        dim: int,
        dtype: torch.dtype | int | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute distributed ``aten::cumsum`` / ``aten::cumsum.out`` across shards.

        Args:
            t: Input densor tensor.
            dim: Dimension along which cumulative sum is computed.
            dtype: Optional output scalar type override.
            out: Optional destination ``out=`` densor tensor.

        Returns:
            Cumulative sum tensor on ``densor``, or ``None`` if CPU fallback is needed.
        """
        if not _is_densor(t) or t.dtype in FP8_DTYPES:
            return None
        views = self._resolve_shard_views(t)
        if views is None:
            return None
        t_entry = self._get_entry(t)
        t_shape = tuple(int(d) for d in t.shape)
        if t.ndim == 0:
            if int(dim) not in (0, -1):
                return None
            norm_dim = 0
        else:
            if int(dim) < -t.ndim or int(dim) >= t.ndim:
                return None
            norm_dim = int(dim) % t.ndim

        dtype_norm = normalize_dtype(dtype) if dtype is not None else None
        if dtype_norm is not None:
            out_dtype = dtype_norm
        elif t.dtype in (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32):
            out_dtype = torch.int64
        else:
            out_dtype = t.dtype
        if out_dtype in FP8_DTYPES:
            return None

        if out is not None:
            out_views_opt = self._resolve_out_views(
                views, out, t_shape, out_dtype, input_sids={t_entry.storage_id}
            )
            if out_views_opt is None:
                return None
            out_views = out_views_opt
        else:
            out_shards = self._make_shards_from_views(views)
            out_views = self._shards_to_views(out_shards)

        dt_str = dtype_to_name(out_dtype)
        owner_pid = os.getpid()
        need_prefix_scan = len(views) > 1 and norm_dim == 0 and t.ndim >= 1 and t.numel() > 0

        items = [
            (
                v["shard"].worker_idx,
                {
                    "cmd": RpcCommand.CUMSUM,
                    "in_id": v["shard"].shard_id,
                    "in_view": v["view"],
                    "out_id": ov["shard"].shard_id,
                    "out_view": ov["view"],
                    "dim": norm_dim,
                    "dtype": dt_str,
                    "return_tail": need_prefix_scan,
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": ov["start"],
                    "end": ov["end"],
                },
                b"",
            )
            for v, ov in zip(views, out_views, strict=True)
        ]

        if not need_prefix_scan:
            self._dispatch_rpc(items, fire_and_forget=True)
            if out is not None:
                return out
            return self._wrap_shards(t_shape, out_dtype, [ov["shard"] for ov in out_views])

        results = self._dispatch_rpc(items, fire_and_forget=False)
        running_offset: torch.Tensor | None = None
        add_items: list[tuple[int, dict[str, Any], bytes]] = []
        for idx_sh, (ov, (resp, tail_raw)) in enumerate(zip(out_views, results, strict=True)):
            if idx_sh > 0 and running_offset is not None and int(ov["end"]) > int(ov["start"]):
                out_sh = ov["shard"]
                add_items.append(
                    (
                        out_sh.worker_idx,
                        {
                            "cmd": RpcCommand.BINARY,
                            "a_id": out_sh.shard_id,
                            "b_id": None,
                            "a_view": ov["view"],
                            "out_id": out_sh.shard_id,
                            "out_view": ov["view"],
                            "op": BinaryOp.ADD,
                            "inplace": (ov["view"] is None),
                            "alpha": 1,
                            "b_shape": list(running_offset.shape),
                            "b_dtype": dtype_to_name(running_offset.dtype),
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": ov["start"],
                            "end": ov["end"],
                        },
                        pack_tensor(running_offset),
                    )
                )
            tail_shape = resp.get("tail_shape")
            if tail_shape and int(tail_shape[0]) > 0:
                tail_t = unpack_tensor(tail_raw, tail_shape, str(resp["tail_dtype"]))
                running_offset = tail_t if running_offset is None else (running_offset + tail_t)

        if add_items:
            self._dispatch_rpc(add_items, fire_and_forget=True)
        if out is not None:
            return out
        return self._wrap_shards(t_shape, out_dtype, [ov["shard"] for ov in out_views])

    def _handle_scaled_mm(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        bias: torch.Tensor | None = None,
        scale_result: torch.Tensor | None = None,
        out_dtype: torch.dtype | int | None = None,
        use_fast_accum: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute distributed ``aten::_scaled_mm`` / ``_scaled_mm.out`` across row shards.

        Args:
            a: Left-hand 2-D densor tensor ``[M, K]``.
            b: Right-hand 2-D tensor ``[K, N]`` (densor or CPU).
            scale_a: Quantization scale for ``a`` (scalar, ``[1, 1]``, or ``[M, 1]``).
            scale_b: Quantization scale for ``b`` (scalar, ``[1, 1]``, or ``[1, N]``).
            bias: Optional 1-D bias tensor ``[N]``.
            scale_result: Optional output re-quantization scale tensor.
            out_dtype: Optional output scalar type (defaults to ``a.dtype``).
            use_fast_accum: Fast accumulation flag forwarded to ``torch._scaled_mm``.
            out: Optional destination ``out=`` densor tensor.

        Returns:
            Resulting 2-D tensor on ``densor``, or ``None`` if CPU fallback is needed.
        """
        if not (_is_densor(a) and a.ndim == 2 and b.ndim == 2 and a.shape[1] == b.shape[0]):
            return None
        a_views = self._resolve_shard_views(a)
        if a_views is None:
            return None
        resolved_out_dtype = normalize_dtype(out_dtype) if out_dtype is not None else a.dtype
        out_shape = (int(a.shape[0]), int(b.shape[1]))
        a_entry = self._get_entry(a)
        input_sids = {a_entry.storage_id}
        for op_t in (b, scale_a, scale_b, bias, scale_result):
            if op_t is not None and _is_densor(op_t):
                input_sids.add(self._get_entry(op_t).storage_id)

        if out is not None:
            out_views_opt = self._resolve_out_views(
                a_views, out, out_shape, resolved_out_dtype, input_sids=input_sids
            )
            if out_views_opt is None:
                return None
            out_views = out_views_opt
        else:
            out_shards = self._make_shards_from_views(a_views)
            out_views = self._shards_to_views(out_shards)

        owner_pid = os.getpid()
        out_dt_name = dtype_to_name(resolved_out_dtype)

        # Single-worker co-located fast path
        if len(a_views) == 1:
            va = a_views[0]
            ov = out_views[0]
            w_idx = va["shard"].worker_idx
            req: dict[str, Any] = {
                "cmd": RpcCommand.SCALED_MM,
                "a_id": va["shard"].shard_id,
                "a_view": va["view"],
                "out_id": ov["shard"].shard_id,
                "out_view": ov["view"],
                "out_dtype": out_dt_name,
                "use_fast_accum": bool(use_fast_accum),
                "session_id": self.session_id,
                "owner_pid": owner_pid,
                "start": ov["start"],
                "end": ov["end"],
            }
            payload_parts: list[bytes] = []
            for nm, op_t in (
                ("b", b),
                ("scale_a", scale_a),
                ("scale_b", scale_b),
                ("bias", bias),
                ("scale_result", scale_result),
            ):
                if op_t is None:
                    continue
                op_views = self._resolve_shard_views(op_t) if _is_densor(op_t) else None
                if op_views is not None and len(op_views) == 1 and op_views[0]["shard"].worker_idx == w_idx:
                    req[f"{nm}_id"] = op_views[0]["shard"].shard_id
                    req[f"{nm}_view"] = op_views[0]["view"]
                else:
                    op_cpu = self._gather_cpu_tensor(op_t) if _is_densor(op_t) else op_t.detach().to(Backend.CPU)
                    raw = pack_tensor(op_cpu)
                    req[f"{nm}_shape"] = list(op_cpu.shape)
                    req[f"{nm}_dtype"] = dtype_to_name(op_cpu.dtype)
                    req[f"{nm}_nbytes"] = len(raw)
                    payload_parts.append(raw)
            self._dispatch_rpc([(w_idx, req, b"".join(payload_parts))], fire_and_forget=True)
            if out is not None:
                return out
            return self._wrap_shards(out_shape, resolved_out_dtype, [ov["shard"] for ov in out_views])

        # Multi-worker row-sharded path
        b_cpu = self._gather_cpu_tensor(b) if _is_densor(b) else b.detach().to(Backend.CPU)
        b_raw = pack_tensor(b_cpu)
        sb_cpu = self._gather_cpu_tensor(scale_b) if _is_densor(scale_b) else scale_b.detach().to(Backend.CPU)
        sb_raw = pack_tensor(sb_cpu)
        bias_cpu = (
            (self._gather_cpu_tensor(bias) if _is_densor(bias) else bias.detach().to(Backend.CPU))
            if bias is not None
            else None
        )
        bias_raw = pack_tensor(bias_cpu) if bias_cpu is not None else b""
        sr_cpu = (
            (self._gather_cpu_tensor(scale_result) if _is_densor(scale_result) else scale_result.detach().to(Backend.CPU))
            if scale_result is not None
            else None
        )
        sr_raw = pack_tensor(sr_cpu) if sr_cpu is not None else b""

        sa_views = self._resolve_shard_views(scale_a) if _is_densor(scale_a) else None
        sa_sharded_ok = (
            sa_views is not None
            and scale_a.ndim >= 1
            and int(scale_a.shape[0]) == int(a.shape[0])
            and self._views_match_split(a_views, sa_views)
        )
        sa_cpu_full: torch.Tensor | None = None
        if not sa_sharded_ok:
            sa_cpu_full = self._gather_cpu_tensor(scale_a) if _is_densor(scale_a) else scale_a.detach().to(Backend.CPU)

        items: list[tuple[int, dict[str, Any], bytes]] = []
        for idx_sh, (va, ov) in enumerate(zip(a_views, out_views, strict=True)):
            req = {
                "cmd": RpcCommand.SCALED_MM,
                "a_id": va["shard"].shard_id,
                "a_view": va["view"],
                "out_id": ov["shard"].shard_id,
                "out_view": ov["view"],
                "out_dtype": out_dt_name,
                "use_fast_accum": bool(use_fast_accum),
                "b_shape": list(b_cpu.shape),
                "b_dtype": dtype_to_name(b_cpu.dtype),
                "b_nbytes": len(b_raw),
                "scale_b_shape": list(sb_cpu.shape),
                "scale_b_dtype": dtype_to_name(sb_cpu.dtype),
                "scale_b_nbytes": len(sb_raw),
                "session_id": self.session_id,
                "owner_pid": owner_pid,
                "start": ov["start"],
                "end": ov["end"],
            }
            parts: list[bytes] = [b_raw]
            if sa_sharded_ok:
                assert sa_views is not None
                req["scale_a_id"] = sa_views[idx_sh]["shard"].shard_id
                req["scale_a_view"] = sa_views[idx_sh]["view"]
            else:
                assert sa_cpu_full is not None
                if sa_cpu_full.ndim >= 1 and int(sa_cpu_full.shape[0]) == int(a.shape[0]) and int(a.shape[0]) > 1:
                    sa_slice = sa_cpu_full[int(va["start"]) : int(va["end"])]
                else:
                    sa_slice = sa_cpu_full
                sa_raw = pack_tensor(sa_slice)
                req["scale_a_shape"] = list(sa_slice.shape)
                req["scale_a_dtype"] = dtype_to_name(sa_slice.dtype)
                req["scale_a_nbytes"] = len(sa_raw)
                parts.append(sa_raw)
            parts.append(sb_raw)
            if bias_cpu is not None:
                req["bias_shape"] = list(bias_cpu.shape)
                req["bias_dtype"] = dtype_to_name(bias_cpu.dtype)
                req["bias_nbytes"] = len(bias_raw)
                parts.append(bias_raw)
            if sr_cpu is not None:
                req["scale_result_shape"] = list(sr_cpu.shape)
                req["scale_result_dtype"] = dtype_to_name(sr_cpu.dtype)
                req["scale_result_nbytes"] = len(sr_raw)
                parts.append(sr_raw)
            items.append((va["shard"].worker_idx, req, b"".join(parts)))

        self._dispatch_rpc(items, fire_and_forget=True)
        if out is not None:
            return out
        return self._wrap_shards(out_shape, resolved_out_dtype, [ov["shard"] for ov in out_views])

    @staticmethod
    def _conv_output_shape(
        input_shape: tuple[int, ...],
        weight_shape: tuple[int, ...],
        stride: list[int],
        padding: list[int],
        dilation: list[int],
        transposed: bool,
        output_padding: list[int],
        groups: int,
    ) -> tuple[int, ...]:
        """Compute the exact PyTorch output shape for 1D/2D/3D (transposed) convolution.

        Args:
            input_shape: Input tensor shape (batched or unbatched).
            weight_shape: Convolution weight shape.
            stride: Spatial strides.
            padding: Spatial paddings.
            dilation: Spatial dilations.
            transposed: Whether convolution is transposed.
            output_padding: Extra spatial output padding for transposed convolutions.
            groups: Group count.

        Returns:
            Output tensor shape tuple.
        """
        batched = len(input_shape) == len(weight_shape)
        in_spatial = input_shape[2:] if batched else input_shape[1:]
        k_spatial = weight_shape[2:]
        out_channels = int(weight_shape[1] * groups) if transposed else int(weight_shape[0])
        out_spatial: list[int] = []
        for idx, (l_in, k_sz) in enumerate(zip(in_spatial, k_spatial, strict=True)):
            s = stride[idx] if idx < len(stride) else stride[0]
            p = padding[idx] if idx < len(padding) else padding[0]
            d = dilation[idx] if idx < len(dilation) else dilation[0]
            op = output_padding[idx] if idx < len(output_padding) else output_padding[0]
            if transposed:
                l_out = (int(l_in) - 1) * s - 2 * p + d * (int(k_sz) - 1) + op + 1
            else:
                l_out = (int(l_in) + 2 * p - d * (int(k_sz) - 1) - 1) // s + 1
            out_spatial.append(l_out)
        if batched:
            return (int(input_shape[0]), out_channels, *out_spatial)
        return (out_channels, *out_spatial)

    def _handle_convolution_fwd(
        self,
        input_t: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        stride: list[int],
        padding: list[int],
        dilation: list[int],
        transposed: bool,
        output_padding: list[int],
        groups: int,
    ) -> torch.Tensor | None:
        """Execute ``aten::convolution_overrideable`` across batch-sharded ``densor`` tensors.

        Args:
            input_t: Input activation tensor.
            weight: Convolution filter weight tensor.
            bias: Optional 1-D bias tensor.
            stride: Spatial strides.
            padding: Spatial paddings.
            dilation: Spatial dilations.
            transposed: Transposed convolution flag.
            output_padding: Transposed output spatial padding.
            groups: Convolution group count.

        Returns:
            Output activation tensor on ``densor``, or ``None`` if CPU fallback is needed.
        """
        if not (_is_densor(input_t) and weight.ndim >= 3 and input_t.ndim in (weight.ndim, weight.ndim - 1)):
            return None
        if input_t.dtype in FP8_DTYPES or weight.dtype in FP8_DTYPES:
            return None
        in_views = self._resolve_shard_views(input_t)
        batched = input_t.ndim == weight.ndim
        if in_views is None or (not batched and len(in_views) > 1):
            if int(input_t.shape[0]) == 1 or not batched:
                x_cpu = self._gather_cpu_tensor(input_t)
                w_cpu = self._gather_cpu_tensor(weight) if _is_densor(weight) else weight.detach().to(Backend.CPU)
                b_cpu = (
                    (self._gather_cpu_tensor(bias) if _is_densor(bias) else bias.detach().to(Backend.CPU))
                    if bias is not None
                    else None
                )
                out_cpu = torch.ops.aten.convolution.default(
                    x_cpu, w_cpu, b_cpu, stride, padding, dilation, transposed, output_padding, groups
                )
                return self._wrap_cpu_tensor(out_cpu)
            return None

        out_shape = self._conv_output_shape(
            tuple(int(d) for d in input_t.shape),
            tuple(int(d) for d in weight.shape),
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
        )
        out_shards = self._make_shards_from_views(in_views) if batched else [
            ShardSpec(
                worker_idx=in_views[0]["shard"].worker_idx,
                shard_id=next(self._shard_counter),
                start=0,
                end=out_shape[0],
            )
        ]

        owner_pid = os.getpid()
        w_views = self._resolve_shard_views(weight) if _is_densor(weight) else None
        b_views = self._resolve_shard_views(bias) if (bias is not None and _is_densor(bias)) else None

        colocated_w = (
            w_views is not None
            and len(in_views) == 1
            and len(w_views) == 1
            and w_views[0]["shard"].worker_idx == in_views[0]["shard"].worker_idx
        )
        colocated_b = bias is None or (
            b_views is not None
            and len(in_views) == 1
            and len(b_views) == 1
            and b_views[0]["shard"].worker_idx == in_views[0]["shard"].worker_idx
        )

        w_raw = b""
        w_shape: list[int] | None = None
        w_dtype: str | None = None
        if not colocated_w:
            w_cpu = self._gather_cpu_tensor(weight) if _is_densor(weight) else weight.detach().to(Backend.CPU)
            w_raw = pack_tensor(w_cpu)
            w_shape = list(w_cpu.shape)
            w_dtype = dtype_to_name(w_cpu.dtype)

        b_raw = b""
        b_shape: list[int] | None = None
        b_dtype: str | None = None
        if bias is not None and not colocated_b:
            b_cpu = self._gather_cpu_tensor(bias) if _is_densor(bias) else bias.detach().to(Backend.CPU)
            b_raw = pack_tensor(b_cpu)
            b_shape = list(b_cpu.shape)
            b_dtype = dtype_to_name(b_cpu.dtype)

        payload = w_raw + b_raw
        items: list[tuple[int, dict[str, Any], bytes]] = []
        for vx, out_sh in zip(in_views, out_shards, strict=True):
            req: dict[str, Any] = {
                "cmd": RpcCommand.CONV_FWD,
                "in_id": vx["shard"].shard_id,
                "in_view": vx["view"],
                "out_id": out_sh.shard_id,
                "stride": stride,
                "padding": padding,
                "dilation": dilation,
                "transposed": transposed,
                "output_padding": output_padding,
                "groups": groups,
                "session_id": self.session_id,
                "owner_pid": owner_pid,
                "start": out_sh.start,
                "end": out_sh.end,
            }
            if colocated_w:
                assert w_views is not None
                req["weight_id"] = w_views[0]["shard"].shard_id
                req["weight_view"] = w_views[0]["view"]
            else:
                req["w_shape"] = w_shape
                req["w_dtype"] = w_dtype
                req["w_nbytes"] = len(w_raw)
            if bias is not None:
                if colocated_b:
                    assert b_views is not None
                    req["bias_id"] = b_views[0]["shard"].shard_id
                    req["bias_view"] = b_views[0]["view"]
                else:
                    req["b_shape"] = b_shape
                    req["b_dtype"] = b_dtype
                    req["b_nbytes"] = len(b_raw)
            items.append((vx["shard"].worker_idx, req, payload))

        self._dispatch_rpc(items, fire_and_forget=True)
        return self._wrap_shards(out_shape, input_t.dtype, out_shards)

    def _handle_convolution_bwd(
        self,
        grad_output: torch.Tensor,
        input_t: torch.Tensor,
        weight: torch.Tensor,
        bias_sizes: list[int] | None,
        stride: list[int],
        padding: list[int],
        dilation: list[int],
        transposed: bool,
        output_padding: list[int],
        groups: int,
        output_mask: list[bool],
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None:
        """Execute ``aten::convolution_backward_overrideable`` across batch-sharded tensors.

        Args:
            grad_output: Upstream gradient tensor.
            input_t: Saved forward input tensor.
            weight: Saved forward weight tensor.
            bias_sizes: Bias shape list when bias grad is requested, else ``None``.
            stride: Spatial strides.
            padding: Spatial paddings.
            dilation: Spatial dilations.
            transposed: Transposed convolution flag.
            output_padding: Transposed output spatial padding.
            groups: Convolution group count.
            output_mask: 3-element boolean mask ``[need_input, need_weight, need_bias]``.

        Returns:
            Tuple ``(grad_input, grad_weight, grad_bias)``, or ``None`` for CPU fallback.
        """
        if not (_is_densor(grad_output) and _is_densor(input_t) and weight.ndim >= 3):
            return None
        if input_t.dtype in FP8_DTYPES or weight.dtype in FP8_DTYPES or grad_output.dtype in FP8_DTYPES:
            return None
        if input_t.ndim not in (weight.ndim, weight.ndim - 1):
            return None
        go_views = self._resolve_shard_views(grad_output)
        in_views = self._resolve_shard_views(input_t)
        batched = input_t.ndim == weight.ndim
        if in_views is None or (not batched and len(in_views) > 1):
            if int(input_t.shape[0]) == 1 or not batched:
                go_cpu = self._gather_cpu_tensor(grad_output)
                x_cpu = self._gather_cpu_tensor(input_t)
                w_cpu = self._gather_cpu_tensor(weight) if _is_densor(weight) else weight.detach().to(Backend.CPU)
                gi_c, gw_c, gb_c = torch.ops.aten.convolution_backward.default(
                    go_cpu, x_cpu, w_cpu, bias_sizes, stride, padding, dilation, transposed, output_padding, groups, output_mask
                )
                return (
                    self._wrap_cpu_tensor(gi_c) if gi_c is not None else None,
                    self._wrap_cpu_tensor(gw_c) if gw_c is not None else None,
                    self._wrap_cpu_tensor(gb_c) if gb_c is not None else None,
                )
            return None

        go_matched = go_views is not None and (
            (batched and self._views_match_split(go_views, in_views))
            or (not batched and len(go_views) == 1 and go_views[0]["shard"].worker_idx == in_views[0]["shard"].worker_idx)
        )
        go_cpu_full = None if go_matched else self._gather_cpu_tensor(grad_output)

        need_gi = len(output_mask) > 0 and bool(output_mask[0])
        need_gw = len(output_mask) > 1 and bool(output_mask[1])
        need_gb = len(output_mask) > 2 and bool(output_mask[2])
        owner_pid = os.getpid()

        w_views = self._resolve_shard_views(weight) if _is_densor(weight) else None
        colocated_w = (
            w_views is not None
            and len(in_views) == 1
            and len(w_views) == 1
            and w_views[0]["shard"].worker_idx == in_views[0]["shard"].worker_idx
        )
        w_raw = b""
        w_shape: list[int] | None = None
        w_dtype: str | None = None
        if not colocated_w:
            w_cpu = self._gather_cpu_tensor(weight) if _is_densor(weight) else weight.detach().to(Backend.CPU)
            w_raw = pack_tensor(w_cpu)
            w_shape = list(w_cpu.shape)
            w_dtype = dtype_to_name(w_cpu.dtype)

        gi_shards: list[ShardSpec] | None = None
        if need_gi:
            gi_shards = (
                self._make_shards_from_views(in_views)
                if batched
                else [
                    ShardSpec(
                        worker_idx=in_views[0]["shard"].worker_idx,
                        shard_id=next(self._shard_counter),
                        start=0,
                        end=int(input_t.shape[0]),
                    )
                ]
            )

        # Single-worker fast path: store all requested gradients directly on the worker (fire-and-forget)
        if len(in_views) == 1:
            w_idx = in_views[0]["shard"].worker_idx
            gw_sh = (
                ShardSpec(worker_idx=w_idx, shard_id=next(self._shard_counter), start=0, end=int(weight.shape[0]))
                if need_gw
                else None
            )
            gb_sh = (
                ShardSpec(worker_idx=w_idx, shard_id=next(self._shard_counter), start=0, end=int(bias_sizes[0]))
                if (need_gb and bias_sizes)
                else None
            )
            req: dict[str, Any] = {
                "cmd": RpcCommand.CONV_BWD,
                "in_id": in_views[0]["shard"].shard_id,
                "in_view": in_views[0]["view"],
                "bias_sizes": bias_sizes,
                "stride": stride,
                "padding": padding,
                "dilation": dilation,
                "transposed": transposed,
                "output_padding": output_padding,
                "groups": groups,
                "output_mask": output_mask,
                "gi_id": gi_shards[0].shard_id if gi_shards is not None else None,
                "gw_id": gw_sh.shard_id if gw_sh is not None else None,
                "gb_id": gb_sh.shard_id if gb_sh is not None else None,
                "session_id": self.session_id,
                "owner_pid": owner_pid,
                "start": 0,
                "end": int(input_t.shape[0]),
            }
            go_raw = b""
            if go_matched:
                assert go_views is not None
                req["go_id"] = go_views[0]["shard"].shard_id
                req["go_view"] = go_views[0]["view"]
                req["go_nbytes"] = 0
            else:
                assert go_cpu_full is not None
                go_raw = pack_tensor(go_cpu_full)
                req["go_id"] = None
                req["go_shape"] = list(go_cpu_full.shape)
                req["go_dtype"] = dtype_to_name(go_cpu_full.dtype)
                req["go_nbytes"] = len(go_raw)
            if colocated_w:
                assert w_views is not None
                req["weight_id"] = w_views[0]["shard"].shard_id
                req["weight_view"] = w_views[0]["view"]
            else:
                req["w_shape"] = w_shape
                req["w_dtype"] = w_dtype
            self._dispatch_rpc([(w_idx, req, go_raw + w_raw)], fire_and_forget=True)
            gi_out = (
                self._wrap_shards(tuple(int(d) for d in input_t.shape), input_t.dtype, gi_shards)
                if gi_shards is not None
                else None
            )
            gw_out = (
                self._wrap_shards(tuple(int(d) for d in weight.shape), weight.dtype, [gw_sh])
                if gw_sh is not None
                else None
            )
            gb_out = (
                self._wrap_shards((int(bias_sizes[0]),), grad_output.dtype, [gb_sh])
                if (gb_sh is not None and bias_sizes)
                else None
            )
            return gi_out, gw_out, gb_out

        # Multi-worker batch-parallel backward: store gi shards locally, reduce gw/gb across workers
        items: list[tuple[int, dict[str, Any], bytes]] = []
        active_indices: list[int] = []
        for idx_sh, vx in enumerate(in_views):
            if int(vx["end"]) <= int(vx["start"]):
                continue
            active_indices.append(idx_sh)
            req = {
                "cmd": RpcCommand.CONV_BWD,
                "in_id": vx["shard"].shard_id,
                "in_view": vx["view"],
                "bias_sizes": bias_sizes,
                "stride": stride,
                "padding": padding,
                "dilation": dilation,
                "transposed": transposed,
                "output_padding": output_padding,
                "groups": groups,
                "output_mask": output_mask,
                "gi_id": gi_shards[idx_sh].shard_id if gi_shards is not None else None,
                "gw_id": None,
                "gb_id": None,
                "w_shape": w_shape,
                "w_dtype": w_dtype,
                "session_id": self.session_id,
                "owner_pid": owner_pid,
                "start": int(vx["start"]),
                "end": int(vx["end"]),
            }
            go_raw = b""
            if go_matched:
                assert go_views is not None
                vgo = go_views[idx_sh]
                req["go_id"] = vgo["shard"].shard_id
                req["go_view"] = vgo["view"]
                req["go_nbytes"] = 0
            else:
                assert go_cpu_full is not None
                go_slice = go_cpu_full[int(vx["start"]) : int(vx["end"])].contiguous()
                go_raw = pack_tensor(go_slice)
                req["go_id"] = None
                req["go_shape"] = list(go_slice.shape)
                req["go_dtype"] = dtype_to_name(go_slice.dtype)
                req["go_nbytes"] = len(go_raw)
            items.append((vx["shard"].worker_idx, req, go_raw + w_raw))

        # Provision empty shards if any worker had 0 batch rows and gi is needed
        if gi_shards is not None:
            for idx_sh, vx in enumerate(in_views):
                if int(vx["end"]) <= int(vx["start"]):
                    sh = gi_shards[idx_sh]
                    self._dispatch_rpc(
                        [
                            (
                                sh.worker_idx,
                                {
                                    "cmd": RpcCommand.ALLOC_EMPTY,
                                    "shard_id": sh.shard_id,
                                    "shape": [0, *input_t.shape[1:]],
                                    "dtype": dtype_to_name(input_t.dtype),
                                    "session_id": self.session_id,
                                    "owner_pid": owner_pid,
                                    "start": sh.start,
                                    "end": sh.end,
                                },
                                b"",
                            )
                        ],
                        fire_and_forget=True,
                    )

        if not (need_gw or need_gb):
            if items:
                self._dispatch_rpc(items, fire_and_forget=True)
            gi_out = (
                self._wrap_shards(tuple(int(d) for d in input_t.shape), input_t.dtype, gi_shards)
                if gi_shards is not None
                else None
            )
            return gi_out, None, None

        results = self._dispatch_rpc(items, fire_and_forget=False) if items else []
        gw_sum: torch.Tensor | None = None
        gb_sum: torch.Tensor | None = None
        for resp, raw in results:
            off = 0
            gw_nb = int(resp.get("gw_nbytes", 0))
            if need_gw and resp.get("gw_shape") is not None:
                gw_part = unpack_tensor(raw[off : off + gw_nb], resp["gw_shape"], str(resp["gw_dtype"])).float()
                gw_sum = gw_part if gw_sum is None else (gw_sum + gw_part)
                off += gw_nb
            gb_nb = int(resp.get("gb_nbytes", 0))
            if need_gb and resp.get("gb_shape") is not None:
                gb_part = unpack_tensor(raw[off : off + gb_nb], resp["gb_shape"], str(resp["gb_dtype"])).float()
                gb_sum = gb_part if gb_sum is None else (gb_sum + gb_part)

        gi_out = (
            self._wrap_shards(tuple(int(d) for d in input_t.shape), input_t.dtype, gi_shards)
            if gi_shards is not None
            else None
        )
        gw_out = self._wrap_cpu_tensor(gw_sum.to(dtype=weight.dtype)) if gw_sum is not None else None
        gb_out = self._wrap_cpu_tensor(gb_sum.to(dtype=grad_output.dtype)) if gb_sum is not None else None
        return gi_out, gw_out, gb_out

    # ---------- Qwen4 MoE / GatedDeltaNet / PLE native handlers ----------

    def _pack_worker_tensor_arg(
        self,
        t: torch.Tensor,
        worker_idx: int,
        row_start: int | None = None,
        row_end: int | None = None,
    ) -> tuple[dict[str, Any], bytes, set[int]]:
        """Encode a tensor argument for a single worker as a co-located shard ref or packed slice.

        Args:
            t: Source tensor (densor or CPU).
            worker_idx: Target worker index.
            row_start: Optional dim-0 slice start when slicing a multi-shard tensor for ``worker_idx``.
            row_end: Optional dim-0 slice end when slicing a multi-shard tensor for ``worker_idx``.

        Returns:
            Tuple of ``(descriptor_dict, payload_bytes, storage_ids_used)``.
        """
        if _is_densor(t):
            views = self._resolve_shard_views(t)
            sid = self._get_entry(t).storage_id
            if views is not None and len(views) == 1 and int(views[0]["shard"].worker_idx) == worker_idx:
                if row_start is None and row_end is None:
                    return {"id": views[0]["shard"].shard_id, "view": views[0]["view"]}, b"", {sid}
                if int(views[0]["start"]) == row_start and int(views[0]["end"]) == row_end:
                    return {"id": views[0]["shard"].shard_id, "view": views[0]["view"]}, b"", {sid}
            cpu_t = self._gather_cpu_tensor(t)
            sids: set[int] = set()
        else:
            cpu_t = t.detach().to(Backend.CPU)
            sids = set()
        if row_start is not None and row_end is not None and cpu_t.ndim >= 1:
            cpu_t = cpu_t[row_start:row_end].contiguous()
        raw = pack_tensor(cpu_t)
        return (
            {"id": None, "shape": list(cpu_t.shape), "dtype": dtype_to_name(cpu_t.dtype), "nbytes": len(raw)},
            raw,
            sids,
        )

    def _handle_unfold(self, t: torch.Tensor, dimension: int, size: int, step: int) -> torch.Tensor | None:
        """Execute ``aten::unfold`` as a zero-RPC ``as_strided`` view on a densor tensor.

        Args:
            t: Source densor tensor.
            dimension: Axis to unfold along.
            size: Window size along ``dimension``.
            step: Step between consecutive windows.

        Returns:
            Strided densor view, or ``None`` if parameters are invalid.
        """
        if not _is_densor(t) or t.ndim == 0:
            return None
        norm_dim = dimension % t.ndim
        t_shape = [int(d) for d in t.shape]
        t_strides = [int(s) for s in t.stride()]
        dim_sz = t_shape[norm_dim]
        if size < 0 or step <= 0 or size > dim_sz:
            return None
        new_dim = (dim_sz - size) // step + 1
        out_shape = [*t_shape[:norm_dim], new_dim, *t_shape[norm_dim + 1 :], int(size)]
        out_strides = [
            *t_strides[:norm_dim],
            t_strides[norm_dim] * int(step),
            *t_strides[norm_dim + 1 :],
            t_strides[norm_dim],
        ]
        return t.as_strided(out_shape, out_strides, int(t.storage_offset()))

    def _handle_grouped_mm(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        offs: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor | None:
        """Execute ``aten::_grouped_mm`` natively with expert-parallel locality.

        Args:
            mat_a: Left-hand operand (typically 2-D ``[S, K]`` sorted tokens).
            mat_b: Right-hand operand (typically 3-D ``[E, K, N]`` expert weights).
            offs: Optional 1-D ``int32`` cumulative token counts per expert ``[E]``.
            bias: Optional bias tensor.
            out_dtype: Optional requested output dtype.

        Returns:
            Grouped GEMM output tensor on ``densor``.
        """
        if not (_is_densor(mat_a) or _is_densor(mat_b) or _is_densor(offs) or _is_densor(bias)):
            return None
        res_dtype = out_dtype if out_dtype is not None else torch.result_type(mat_a, mat_b)
        if res_dtype in FP8_DTYPES or mat_a.dtype in FP8_DTYPES or mat_b.dtype in FP8_DTYPES:
            return None

        # Primary 2D x 3D expert-parallel path
        if mat_a.ndim == 2 and mat_b.ndim == 3 and offs is not None:
            total_rows, k_a = int(mat_a.shape[0]), int(mat_a.shape[1])
            num_experts, k_b, out_cols = int(mat_b.shape[0]), int(mat_b.shape[1]), int(mat_b.shape[2])
            if k_a != k_b or offs.ndim != 1 or int(offs.shape[0]) != num_experts:
                return None

            b_views = self._resolve_shard_views(mat_b) if _is_densor(mat_b) else None
            contiguous_b = (
                b_views is not None
                and len(b_views) >= 1
                and int(b_views[0]["start"]) == 0
                and int(b_views[-1]["end"]) == num_experts
                and all(
                    int(b_views[i]["end"]) == int(b_views[i + 1]["start"])
                    for i in range(len(b_views) - 1)
                )
            )
            if contiguous_b and b_views is not None:
                offs_cpu = self._gather_cpu_tensor(offs) if _is_densor(offs) else offs.detach().to(Backend.CPU)
                offs_list = [int(v) for v in offs_cpu.tolist()]
                a_views = self._resolve_shard_views(mat_a) if _is_densor(mat_a) else None
                a_by_worker_range: dict[tuple[int, int, int], dict[str, Any]] = {}
                if a_views is not None:
                    for va in a_views:
                        a_by_worker_range[(int(va["shard"].worker_idx), int(va["start"]), int(va["end"]))] = va

                a_cpu_cache: torch.Tensor | None = None
                bias_views = self._resolve_shard_views(bias) if (bias is not None and _is_densor(bias)) else None
                bias_by_worker_range: dict[tuple[int, int, int], dict[str, Any]] = {}
                if bias_views is not None:
                    for vbias in bias_views:
                        bias_by_worker_range[(int(vbias["shard"].worker_idx), int(vbias["start"]), int(vbias["end"]))] = vbias
                bias_cpu_cache: torch.Tensor | None = None

                out_shards: list[ShardSpec] = []
                items: list[tuple[int, dict[str, Any], bytes]] = []
                owner_pid = os.getpid()
                out_dt_name = dtype_to_name(res_dtype)

                for w_step, vb in enumerate(b_views):
                    w_idx = int(vb["shard"].worker_idx)
                    e_start = int(vb["start"])
                    e_end = int(vb["end"])
                    row_start = 0 if e_start == 0 else offs_list[e_start - 1]
                    row_end = offs_list[e_end - 1] if e_end > e_start else row_start
                    out_end = total_rows if w_step == len(b_views) - 1 else row_end
                    local_offs = [offs_list[e] - row_start for e in range(e_start, e_end)]
                    out_sh = ShardSpec(
                        worker_idx=w_idx,
                        shard_id=next(self._shard_counter),
                        start=row_start,
                        end=out_end,
                    )
                    out_shards.append(out_sh)

                    req: dict[str, Any] = {
                        "cmd": RpcCommand.GROUPED_MM,
                        "b_id": vb["shard"].shard_id,
                        "b_view": vb["view"],
                        "out_id": out_sh.shard_id,
                        "out_dtype": out_dt_name,
                        "local_offs": local_offs,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": out_sh.start,
                        "end": out_sh.end,
                    }
                    payload_parts: list[bytes] = []

                    coloc_a = a_by_worker_range.get((w_idx, row_start, out_end))
                    if coloc_a is not None:
                        req["a_id"] = coloc_a["shard"].shard_id
                        req["a_view"] = coloc_a["view"]
                    else:
                        if a_cpu_cache is None:
                            a_cpu_cache = (
                                self._gather_cpu_tensor(mat_a) if _is_densor(mat_a) else mat_a.detach().to(Backend.CPU)
                            )
                        a_sl = a_cpu_cache[row_start:out_end].contiguous()
                        a_raw = pack_tensor(a_sl)
                        req["a_id"] = None
                        req["a_shape"] = list(a_sl.shape)
                        req["a_dtype"] = dtype_to_name(a_sl.dtype)
                        req["a_nbytes"] = len(a_raw)
                        payload_parts.append(a_raw)

                    if bias is not None:
                        coloc_bias = bias_by_worker_range.get((w_idx, e_start, e_end))
                        if coloc_bias is not None:
                            req["bias_id"] = coloc_bias["shard"].shard_id
                            req["bias_view"] = coloc_bias["view"]
                        else:
                            if bias_cpu_cache is None:
                                bias_cpu_cache = (
                                    self._gather_cpu_tensor(bias) if _is_densor(bias) else bias.detach().to(Backend.CPU)
                                )
                            b_sl = (
                                bias_cpu_cache[e_start:e_end].contiguous()
                                if bias_cpu_cache.ndim >= 1 and bias_cpu_cache.shape[0] == num_experts
                                else bias_cpu_cache
                            )
                            b_raw = pack_tensor(b_sl)
                            req["bias_id"] = None
                            req["bias_shape"] = list(b_sl.shape)
                            req["bias_dtype"] = dtype_to_name(b_sl.dtype)
                            req["bias_nbytes"] = len(b_raw)
                            payload_parts.append(b_raw)

                    items.append((w_idx, req, b"".join(payload_parts)))

                self._dispatch_rpc(items, fire_and_forget=True)
                return self._wrap_shards((total_rows, out_cols), res_dtype, out_shards)

        # General native fallback for non-2Dx3D or unaligned _grouped_mm layouts
        a_cpu = self._gather_cpu_tensor(mat_a) if _is_densor(mat_a) else mat_a.detach().to(Backend.CPU)
        b_cpu = self._gather_cpu_tensor(mat_b) if _is_densor(mat_b) else mat_b.detach().to(Backend.CPU)
        offs_cpu = (self._gather_cpu_tensor(offs) if _is_densor(offs) else offs.detach().to(Backend.CPU)) if offs is not None else None
        bias_cpu = (self._gather_cpu_tensor(bias) if _is_densor(bias) else bias.detach().to(Backend.CPU)) if bias is not None else None
        if a_cpu.ndim == 2 and b_cpu.ndim == 3 and offs_cpu is not None:
            out_cpu = torch.zeros((int(a_cpu.shape[0]), int(b_cpu.shape[2])), dtype=res_dtype)
            start = 0
            for exp_idx, end in enumerate(offs_cpu.tolist()):
                if end > start:
                    prod = torch.mm(a_cpu[start:end].to(b_cpu.dtype), b_cpu[exp_idx])
                    if bias_cpu is not None:
                        prod = prod + (bias_cpu[exp_idx] if bias_cpu.ndim >= 2 else bias_cpu)
                    out_cpu[start:end].copy_(prod.to(dtype=res_dtype))
                start = end
            return self._wrap_cpu_tensor(out_cpu)
        if a_cpu.ndim == 3 and b_cpu.ndim == 3 and offs_cpu is None:
            out_cpu = torch.bmm(a_cpu.to(b_cpu.dtype), b_cpu)
            if bias_cpu is not None:
                out_cpu = out_cpu + bias_cpu
            return self._wrap_cpu_tensor(out_cpu.to(dtype=res_dtype))
        out_cpu = torch._grouped_mm(a_cpu, b_cpu, offs=offs_cpu, bias=bias_cpu, out_dtype=out_dtype)
        return self._wrap_cpu_tensor(out_cpu)

    def _handle_topk(
        self,
        self_t: torch.Tensor,
        k: int,
        dim: int = -1,
        largest: bool = True,
        sorted_flag: bool = True,
        values_out: torch.Tensor | None = None,
        indices_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Execute distributed ``aten::topk`` / ``aten::topk.values`` on worker shards.

        Args:
            self_t: Input densor tensor.
            k: Number of top elements to select along ``dim``.
            dim: Target dimension.
            largest: Select largest elements when ``True``, smallest when ``False``.
            sorted_flag: Sort the returned top-k elements when ``True``.
            values_out: Optional destination tensor for top values.
            indices_out: Optional destination tensor for top indices.

        Returns:
            Tuple of ``(values, indices)`` densor tensors.
        """
        if not _is_densor(self_t) or self_t.ndim == 0:
            return None
        norm_dim = dim % self_t.ndim
        k_int = int(k)
        out_shape_l = [int(d) for d in self_t.shape]
        out_shape_l[norm_dim] = k_int
        out_shape = tuple(out_shape_l)

        views = self._resolve_shard_views(self_t)
        if views is None:
            self_t = self._materialize_densor(self_t)
            views = self._resolve_shard_views(self_t)
            if views is None:
                return None

        owner_pid = os.getpid()
        if norm_dim != 0 or len(views) == 1:
            ref_views = (
                views
                if norm_dim != 0
                else [{"shard": views[0]["shard"], "view": None, "start": 0, "end": out_shape[0]}]
            )
            sid_set = {self._get_entry(self_t).storage_id}
            can_worker = True
            if values_out is not None and indices_out is not None:
                val_views = self._resolve_out_views(ref_views, values_out, out_shape, self_t.dtype, input_sids=sid_set)
                idx_views = self._resolve_out_views(ref_views, indices_out, out_shape, torch.int64, input_sids=sid_set)
                if val_views is None or idx_views is None:
                    can_worker = False
            else:
                val_views = self._shards_to_views(self._make_shards_from_views(ref_views))
                idx_views = self._shards_to_views(self._make_shards_from_views(ref_views))
            if can_worker:
                assert val_views is not None and idx_views is not None
                items = [
                    (
                        v["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.TOPK,
                            "in_id": v["shard"].shard_id,
                            "in_view": v["view"],
                            "k": k_int,
                            "dim": norm_dim,
                            "largest": largest,
                            "sorted": sorted_flag,
                            "return_result": False,
                            "val_out_id": vv["shard"].shard_id,
                            "val_out_view": vv["view"],
                            "idx_out_id": iv["shard"].shard_id,
                            "idx_out_view": iv["view"],
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": vv["start"],
                            "end": vv["end"],
                        },
                        b"",
                    )
                    for v, vv, iv in zip(views, val_views, idx_views, strict=True)
                ]
                self._dispatch_rpc(items, fire_and_forget=True)
                if values_out is not None and indices_out is not None:
                    return values_out, indices_out
                return (
                    self._wrap_shards(out_shape, self_t.dtype, [vv["shard"] for vv in val_views]),
                    self._wrap_shards(out_shape, torch.int64, [iv["shard"] for iv in idx_views]),
                )

        # Multi-shard dim == 0 two-stage distributed topk
        if k_int == 0:
            vals_e = torch.empty(out_shape, dtype=self_t.dtype)
            idxs_e = torch.empty(out_shape, dtype=torch.int64)
        else:
            non_empty = [v for v in views if int(v["end"]) > int(v["start"])]
            items_m = [
                (
                    v["shard"].worker_idx,
                    {
                        "cmd": RpcCommand.TOPK,
                        "in_id": v["shard"].shard_id,
                        "in_view": v["view"],
                        "k": min(k_int, int(v["end"]) - int(v["start"])),
                        "dim": 0,
                        "largest": largest,
                        "sorted": sorted_flag,
                        "return_result": True,
                    },
                    b"",
                )
                for v in non_empty
            ]
            results = self._dispatch_rpc(items_m, fire_and_forget=False)
            cand_vals: list[torch.Tensor] = []
            cand_idxs: list[torch.Tensor] = []
            for v, (resp, raw) in zip(non_empty, results, strict=True):
                v_nb = int(resp["val_nbytes"])
                vp = unpack_tensor(raw[:v_nb], resp["val_shape"], str(resp["val_dtype"]))
                ip = unpack_tensor(raw[v_nb:], resp["idx_shape"], str(resp["idx_dtype"])) + int(v["start"])
                cand_vals.append(vp)
                cand_idxs.append(ip)
            merged_v = torch.cat(cand_vals, dim=0)
            merged_i = torch.cat(cand_idxs, dim=0)
            top_v, top_sel = torch.topk(merged_v, k_int, dim=0, largest=largest, sorted=sorted_flag)
            vals_e = top_v
            idxs_e = torch.gather(merged_i, 0, top_sel)

        if values_out is not None and indices_out is not None:
            v_ret = self._copy_cpu_to_out(vals_e, values_out)
            i_ret = self._copy_cpu_to_out(idxs_e, indices_out)
            if v_ret is not None and i_ret is not None:
                return v_ret, i_ret
            return None
        return self._wrap_cpu_tensor(vals_e), self._wrap_cpu_tensor(idxs_e)

    def _handle_sort(
        self,
        self_t: torch.Tensor,
        dim: int = -1,
        descending: bool = False,
        stable: bool | None = None,
        values_out: torch.Tensor | None = None,
        indices_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Execute distributed ``aten::sort`` / ``aten::sort.values_stable`` on worker shards.

        Args:
            self_t: Input densor tensor.
            dim: Axis along which elements are sorted.
            descending: Sort in descending order when ``True``.
            stable: Optional stability flag preserved across workers.
            values_out: Optional destination tensor for sorted values.
            indices_out: Optional destination tensor for sort permutation indices.

        Returns:
            Tuple of ``(values, indices)`` densor tensors.
        """
        if not _is_densor(self_t) or self_t.ndim == 0:
            return None
        norm_dim = dim % self_t.ndim
        out_shape = tuple(int(d) for d in self_t.shape)
        views = self._resolve_shard_views(self_t)
        if views is None:
            self_t = self._materialize_densor(self_t)
            views = self._resolve_shard_views(self_t)
            if views is None:
                return None

        owner_pid = os.getpid()
        if norm_dim != 0 or len(views) == 1:
            sid_set = {self._get_entry(self_t).storage_id}
            can_worker = True
            if values_out is not None and indices_out is not None:
                val_views = self._resolve_out_views(views, values_out, out_shape, self_t.dtype, input_sids=sid_set)
                idx_views = self._resolve_out_views(views, indices_out, out_shape, torch.int64, input_sids=sid_set)
                if val_views is None or idx_views is None:
                    can_worker = False
            else:
                val_views = self._shards_to_views(self._make_shards_from_views(views))
                idx_views = self._shards_to_views(self._make_shards_from_views(views))
            if can_worker:
                assert val_views is not None and idx_views is not None
                items = [
                    (
                        v["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.SORT,
                            "in_id": v["shard"].shard_id,
                            "in_view": v["view"],
                            "dim": norm_dim,
                            "descending": descending,
                            "stable": stable,
                            "val_out_id": vv["shard"].shard_id,
                            "val_out_view": vv["view"],
                            "idx_out_id": iv["shard"].shard_id,
                            "idx_out_view": iv["view"],
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": vv["start"],
                            "end": vv["end"],
                        },
                        b"",
                    )
                    for v, vv, iv in zip(views, val_views, idx_views, strict=True)
                ]
                self._dispatch_rpc(items, fire_and_forget=True)
                if values_out is not None and indices_out is not None:
                    return values_out, indices_out
                return (
                    self._wrap_shards(out_shape, self_t.dtype, [vv["shard"] for vv in val_views]),
                    self._wrap_shards(out_shape, torch.int64, [iv["shard"] for iv in idx_views]),
                )

        cpu_t = self._gather_cpu_tensor(self_t)
        vals_c, idxs_c = torch.ops.aten.sort.stable(cpu_t, stable=stable, dim=norm_dim, descending=descending)
        if values_out is not None and indices_out is not None:
            v_ret = self._copy_cpu_to_out(vals_c, values_out)
            i_ret = self._copy_cpu_to_out(idxs_c, indices_out)
            if v_ret is not None and i_ret is not None:
                return v_ret, i_ret
            return None
        return self._wrap_cpu_tensor(vals_c), self._wrap_cpu_tensor(idxs_c)

    def _handle_histc(
        self,
        self_t: torch.Tensor,
        bins: int = 100,
        min_val: float | int = 0,
        max_val: float | int = 0,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute distributed ``aten::histc`` / ``aten::histc.out`` natively on workers.

        Args:
            self_t: Input numeric densor tensor.
            bins: Number of histogram bins.
            min_val: Lower histogram bound.
            max_val: Upper histogram bound.
            out: Optional destination ``out=`` tensor.

        Returns:
            1-D histogram tensor on ``densor``.
        """
        if not _is_densor(self_t):
            return None
        bins_i = int(bins)
        out_shape = (bins_i,)
        views = self._resolve_shard_views(self_t)
        if views is None:
            self_t = self._materialize_densor(self_t)
            views = self._resolve_shard_views(self_t)
            if views is None:
                return None

        owner_pid = os.getpid()
        if len(views) == 1:
            v0 = views[0]
            ref_views = [{"shard": v0["shard"], "view": None, "start": 0, "end": bins_i}]
            if out is not None:
                out_views = self._resolve_out_views(
                    ref_views, out, out_shape, self_t.dtype, input_sids={self._get_entry(self_t).storage_id}
                )
            else:
                out_views = self._shards_to_views(self._make_shards_from_views(ref_views))
            if out_views is not None:
                ov0 = out_views[0]
                self._dispatch_rpc(
                    [
                        (
                            v0["shard"].worker_idx,
                            {
                                "cmd": RpcCommand.HISTC,
                                "in_id": v0["shard"].shard_id,
                                "in_view": v0["view"],
                                "bins": bins_i,
                                "min": min_val,
                                "max": max_val,
                                "return_result": False,
                                "out_id": ov0["shard"].shard_id,
                                "out_view": ov0["view"],
                                "session_id": self.session_id,
                                "owner_pid": owner_pid,
                                "start": ov0["start"],
                                "end": ov0["end"],
                            },
                            b"",
                        )
                    ],
                    fire_and_forget=True,
                )
                return out if out is not None else self._wrap_shards(out_shape, self_t.dtype, [ov0["shard"]])

        # Multi-shard: resolve global [min, max] if auto (0, 0) and sum worker partial histograms
        eff_min: float | int = min_val
        eff_max: float | int = max_val
        if eff_min == 0 and eff_max == 0 and self_t.numel() > 0:
            rmin = self._handle_reduce(self_t, ReduceOp.AMIN, dim=None, keepdim=False)
            rmax = self._handle_reduce(self_t, ReduceOp.AMAX, dim=None, keepdim=False)
            if rmin is None or rmax is None:
                return None
            eff_min = float(rmin.item()) if self_t.is_floating_point() else int(rmin.item())
            eff_max = float(rmax.item()) if self_t.is_floating_point() else int(rmax.item())

        non_empty = [v for v in views if int(v["end"]) > int(v["start"])]
        if not non_empty:
            total = torch.zeros(out_shape, dtype=self_t.dtype)
        else:
            items = [
                (
                    v["shard"].worker_idx,
                    {
                        "cmd": RpcCommand.HISTC,
                        "in_id": v["shard"].shard_id,
                        "in_view": v["view"],
                        "bins": bins_i,
                        "min": eff_min,
                        "max": eff_max,
                        "return_result": True,
                    },
                    b"",
                )
                for v in non_empty
            ]
            results = self._dispatch_rpc(items, fire_and_forget=False)
            acc_dt = torch.float64 if self_t.is_floating_point() else torch.int64
            total_acc = torch.zeros(out_shape, dtype=acc_dt)
            for resp, raw in results:
                part = unpack_tensor(raw, resp["shape"], str(resp["dtype"])).to(dtype=acc_dt)
                total_acc = total_acc + part
            total = total_acc.to(dtype=self_t.dtype)
        if out is not None:
            return self._copy_cpu_to_out(total, out)
        return self._wrap_cpu_tensor(total)

    def _handle_index(
        self,
        self_t: torch.Tensor,
        indices: Sequence[torch.Tensor | None],
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute ``aten::index.Tensor`` / ``aten::index.Tensor_out`` natively.

        Args:
            self_t: Source densor tensor.
            indices: Sequence of optional index or boolean mask tensors.
            out: Optional destination ``out=`` tensor.

        Returns:
            Indexed densor tensor.
        """
        if not _is_densor(self_t):
            return None
        if len(indices) == 1 and indices[0] is not None and indices[0].ndim == 1 and indices[0].dtype in (torch.int64, torch.int32):
            fast_res = self._handle_index_select(self_t, 0, indices[0], out=out)
            if fast_res is not None:
                return fast_res

        has_bool = any(idx is not None and idx.dtype == torch.bool for idx in indices)
        views = self._resolve_shard_views(self_t)
        if views is None:
            self_t = self._materialize_densor(self_t)
            views = self._resolve_shard_views(self_t)

        can_shard_local = (
            views is not None
            and not has_bool
            and (len(views) == 1 or (len(indices) >= 1 and indices[0] is None))
        )
        if can_shard_local and views is not None:
            meta_x = torch.empty(tuple(int(d) for d in self_t.shape), dtype=self_t.dtype, device="meta")
            meta_idx = [
                torch.empty(tuple(int(d) for d in idx.shape), dtype=idx.dtype, device="meta") if idx is not None else None
                for idx in indices
            ]
            out_shape = tuple(int(d) for d in torch.ops.aten.index.Tensor(meta_x, meta_idx).shape)
            ref_views = (
                views
                if len(views) > 1
                else [{"shard": views[0]["shard"], "view": None, "start": 0, "end": out_shape[0] if out_shape else 0}]
            )
            sids = {self._get_entry(self_t).storage_id}
            per_worker_specs: list[list[dict[str, Any] | None]] = []
            per_worker_payloads: list[bytes] = []
            for v in views:
                w_idx = int(v["shard"].worker_idx)
                specs_w: list[dict[str, Any] | None] = []
                chunks_w: list[bytes] = []
                for idx in indices:
                    if idx is None:
                        specs_w.append(None)
                        continue
                    spec, raw, idx_sids = self._pack_worker_tensor_arg(idx, w_idx)
                    specs_w.append(spec)
                    if raw:
                        chunks_w.append(raw)
                    sids.update(idx_sids)
                per_worker_specs.append(specs_w)
                per_worker_payloads.append(b"".join(chunks_w))

            out_views = (
                self._resolve_out_views(ref_views, out, out_shape, self_t.dtype, input_sids=sids)
                if out is not None
                else self._shards_to_views(self._make_shards_from_views(ref_views))
            )
            if out_views is not None:
                owner_pid = os.getpid()
                items = [
                    (
                        v["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.INDEX,
                            "in_id": v["shard"].shard_id,
                            "in_view": v["view"],
                            "out_id": ov["shard"].shard_id,
                            "out_view": ov["view"],
                            "indices_spec": specs_w,
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": ov["start"],
                            "end": ov["end"],
                        },
                        pl_w,
                    )
                    for v, ov, specs_w, pl_w in zip(views, out_views, per_worker_specs, per_worker_payloads, strict=True)
                ]
                self._dispatch_rpc(items, fire_and_forget=True)
                return out if out is not None else self._wrap_shards(out_shape, self_t.dtype, [ov["shard"] for ov in out_views])

        x_cpu = self._gather_cpu_tensor(self_t)
        idx_cpu = [
            (self._gather_cpu_tensor(idx) if _is_densor(idx) else idx.detach().to(Backend.CPU)) if idx is not None else None
            for idx in indices
        ]
        res = torch.ops.aten.index.Tensor(x_cpu, idx_cpu)
        if out is not None:
            return self._copy_cpu_to_out(res, out)
        return self._wrap_cpu_tensor(res)

    def _handle_index_put_impl_(
        self,
        self_t: torch.Tensor,
        indices: Sequence[torch.Tensor | None],
        values: torch.Tensor,
        accumulate: bool = False,
        unsafe: bool = False,
    ) -> torch.Tensor | None:
        """Execute ``aten::_index_put_impl_`` natively across worker shards.

        Args:
            self_t: Destination densor tensor mutated in place.
            indices: Sequence of optional index tensors.
            values: Values tensor written at indexed positions.
            accumulate: Accumulate instead of overwriting when ``True``.
            unsafe: Unsafe out-of-bounds indexing flag.

        Returns:
            Mutated destination tensor ``self_t``.
        """
        if not _is_densor(self_t):
            return None
        views = self._resolve_shard_views(self_t)
        if views is not None and (len(views) == 1 or (len(indices) >= 1 and indices[0] is None)):
            items: list[tuple[int, dict[str, Any], bytes]] = []
            for v in views:
                w_idx = int(v["shard"].worker_idx)
                specs_w: list[dict[str, Any] | None] = []
                chunks_w: list[bytes] = []
                for idx in indices:
                    if idx is None:
                        specs_w.append(None)
                        continue
                    spec, raw, _ = self._pack_worker_tensor_arg(idx, w_idx)
                    specs_w.append(spec)
                    if raw:
                        chunks_w.append(raw)
                val_spec, val_raw, _ = self._pack_worker_tensor_arg(
                    values,
                    w_idx,
                    row_start=int(v["start"]) if (len(views) > 1 and values.ndim >= 1 and int(values.shape[0]) == int(self_t.shape[0])) else None,
                    row_end=int(v["end"]) if (len(views) > 1 and values.ndim >= 1 and int(values.shape[0]) == int(self_t.shape[0])) else None,
                )
                if val_raw:
                    chunks_w.append(val_raw)
                items.append(
                    (
                        w_idx,
                        {
                            "cmd": RpcCommand.INDEX_PUT,
                            "self_id": v["shard"].shard_id,
                            "self_view": v["view"],
                            "indices_spec": specs_w,
                            "values_spec": val_spec,
                            "accumulate": accumulate,
                            "unsafe": unsafe,
                        },
                        b"".join(chunks_w),
                    )
                )
            self._dispatch_rpc(items, fire_and_forget=True)
            return self_t

        # Multi-shard single dim-0 integer index (e.g. inv_perm[perm] = arange(S))
        if (
            views is not None
            and len(views) > 1
            and len(indices) == 1
            and indices[0] is not None
            and indices[0].ndim == 1
            and indices[0].dtype in (torch.int64, torch.int32)
        ):
            dim0 = int(self_t.shape[0])
            idx_cpu = self._gather_cpu_tensor(indices[0]) if _is_densor(indices[0]) else indices[0].detach().to(Backend.CPU)
            idx_norm = torch.where(idx_cpu < 0, idx_cpu + dim0, idx_cpu)
            if not bool((idx_norm < 0).any() or (idx_norm >= dim0).any()):
                val_cpu = self._gather_cpu_tensor(values) if _is_densor(values) else values.detach().to(Backend.CPU)
                row_matched_vals = val_cpu.ndim >= 1 and int(val_cpu.shape[0]) == int(idx_cpu.shape[0])
                items_p: list[tuple[int, dict[str, Any], bytes]] = []
                for v in views:
                    st, en = int(v["start"]), int(v["end"])
                    mask = (idx_norm >= st) & (idx_norm < en)
                    if not bool(mask.any()):
                        continue
                    local_idx = (idx_norm[mask] - st).contiguous()
                    local_val = val_cpu[mask].contiguous() if row_matched_vals else val_cpu
                    idx_raw = pack_tensor(local_idx)
                    val_raw = pack_tensor(local_val)
                    items_p.append(
                        (
                            v["shard"].worker_idx,
                            {
                                "cmd": RpcCommand.INDEX_PUT,
                                "self_id": v["shard"].shard_id,
                                "self_view": v["view"],
                                "indices_spec": [
                                    {
                                        "id": None,
                                        "shape": list(local_idx.shape),
                                        "dtype": dtype_to_name(local_idx.dtype),
                                        "nbytes": len(idx_raw),
                                    }
                                ],
                                "values_spec": {
                                    "id": None,
                                    "shape": list(local_val.shape),
                                    "dtype": dtype_to_name(local_val.dtype),
                                    "nbytes": len(val_raw),
                                },
                                "accumulate": accumulate,
                                "unsafe": unsafe,
                            },
                            idx_raw + val_raw,
                        )
                    )
                if items_p:
                    self._dispatch_rpc(items_p, fire_and_forget=True)
                return self_t

        self_entry = self._rebind_if_resized(self_t, self._get_entry(self_t))
        base_cpu = self._gather_base_cpu(self_entry)
        idx_cpu = [
            (self._gather_cpu_tensor(idx) if _is_densor(idx) else idx.detach().to(Backend.CPU)) if idx is not None else None
            for idx in indices
        ]
        val_cpu = (self._gather_cpu_tensor(values) if _is_densor(values) else values.detach().to(Backend.CPU)).to(dtype=self_t.dtype)
        if self._is_base_view(self_t, self_entry):
            torch.ops.aten._index_put_impl_(base_cpu, idx_cpu, val_cpu, accumulate, unsafe)
        else:
            view_cpu = base_cpu.as_strided(tuple(self_t.size()), tuple(self_t.stride()), int(self_t.storage_offset()))
            torch.ops.aten._index_put_impl_(view_cpu, idx_cpu, val_cpu, accumulate, unsafe)
        self._scatter_base_cpu(self_entry, base_cpu)
        return self_t

    def _handle_linalg_solve_triangular(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        upper: bool,
        left: bool = True,
        unitriangular: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute ``aten::linalg_solve_triangular`` natively across batch shards.

        Args:
            a: Triangular coefficient matrix ``[..., N, N]``.
            b: Right-hand side matrix ``[..., N, K]`` or ``[..., K, N]``.
            upper: Whether ``a`` is upper triangular.
            left: Solve ``a @ x = b`` when ``True`` or ``x @ a = b`` when ``False``.
            unitriangular: Assume unit diagonal on ``a`` when ``True``.
            out: Optional destination ``out=`` tensor.

        Returns:
            Solution tensor on ``densor``.
        """
        a_is_d = _is_densor(a)
        b_is_d = _is_densor(b)
        if not a_is_d and not b_is_d:
            return None
        if a.ndim < 2 or b.ndim < 2 or not a.is_floating_point():
            return None
        res_dtype = torch.result_type(a, b)
        out_shape = tuple(int(d) for d in b.shape)
        a_views = self._resolve_shard_views(a) if a_is_d else None
        if a_is_d and a_views is None:
            a = self._materialize_densor(a)
            a_views = self._resolve_shard_views(a)
        b_views = self._resolve_shard_views(b) if b_is_d else None
        if b_is_d and b_views is None:
            b = self._materialize_densor(b)
            b_views = self._resolve_shard_views(b)

        owner_pid = os.getpid()
        batched_matching = (
            a.ndim >= 3
            and b.ndim >= 3
            and int(a.shape[0]) == int(b.shape[0])
            and a_views is not None
            and b_views is not None
            and self._views_match_split(a_views, b_views)
        )
        single_worker = (
            (a_views is None or len(a_views) == 1)
            and (b_views is None or len(b_views) == 1)
            and (
                a_views is None
                or b_views is None
                or int(a_views[0]["shard"].worker_idx) == int(b_views[0]["shard"].worker_idx)
            )
        )
        if batched_matching or single_worker:
            ref_views = b_views if b_views is not None else a_views
            assert ref_views is not None
            sids = ({self._get_entry(a).storage_id} if a_is_d else set()) | ({self._get_entry(b).storage_id} if b_is_d else set())
            out_views = (
                self._resolve_out_views(ref_views, out, out_shape, res_dtype, input_sids=sids)
                if out is not None
                else self._shards_to_views(self._make_shards_from_views(ref_views))
            )
            if out_views is not None:
                a_cpu = None if a_views is not None else a.detach().to(Backend.CPU)
                b_cpu = None if b_views is not None else b.detach().to(Backend.CPU)
                items: list[tuple[int, dict[str, Any], bytes]] = []
                for idx_w, ov in enumerate(out_views):
                    w_idx = int(ov["shard"].worker_idx)
                    payload_parts: list[bytes] = []
                    req: dict[str, Any] = {
                        "cmd": RpcCommand.SOLVE_TRIANGULAR,
                        "upper": upper,
                        "left": left,
                        "unitriangular": unitriangular,
                        "out_id": ov["shard"].shard_id,
                        "out_view": ov["view"],
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": ov["start"],
                        "end": ov["end"],
                    }
                    if a_views is not None:
                        va = a_views[idx_w]
                        req["a_id"] = va["shard"].shard_id
                        req["a_view"] = va["view"]
                    else:
                        assert a_cpu is not None
                        a_sl = a_cpu[int(ov["start"]) : int(ov["end"])].contiguous() if (a_cpu.ndim >= 3 and int(a_cpu.shape[0]) == out_shape[0]) else a_cpu
                        a_raw = pack_tensor(a_sl)
                        req["a_id"] = None
                        req["a_shape"] = list(a_sl.shape)
                        req["a_dtype"] = dtype_to_name(a_sl.dtype)
                        req["a_nbytes"] = len(a_raw)
                        payload_parts.append(a_raw)
                    if b_views is not None:
                        vb = b_views[idx_w]
                        req["b_id"] = vb["shard"].shard_id
                        req["b_view"] = vb["view"]
                    else:
                        assert b_cpu is not None
                        b_sl = b_cpu[int(ov["start"]) : int(ov["end"])].contiguous() if (b_cpu.ndim >= 3 and int(b_cpu.shape[0]) == out_shape[0]) else b_cpu
                        b_raw = pack_tensor(b_sl)
                        req["b_id"] = None
                        req["b_shape"] = list(b_sl.shape)
                        req["b_dtype"] = dtype_to_name(b_sl.dtype)
                        req["b_nbytes"] = len(b_raw)
                        payload_parts.append(b_raw)
                    items.append((w_idx, req, b"".join(payload_parts)))
                self._dispatch_rpc(items, fire_and_forget=True)
                return out if out is not None else self._wrap_shards(out_shape, res_dtype, [ov["shard"] for ov in out_views])

        a_cpu_f = self._gather_cpu_tensor(a) if a_is_d else a.detach().to(Backend.CPU)
        b_cpu_f = self._gather_cpu_tensor(b) if b_is_d else b.detach().to(Backend.CPU)
        res = torch.linalg.solve_triangular(a_cpu_f, b_cpu_f, upper=upper, left=left, unitriangular=unitriangular)
        if out is not None:
            return self._copy_cpu_to_out(res, out)
        return self._wrap_cpu_tensor(res)

    def _handle_cummax(
        self,
        self_t: torch.Tensor,
        dim: int,
        values_out: torch.Tensor | None = None,
        indices_out: torch.Tensor | None = None,
        *,
        helper_mode: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | bool | None:
        """Execute ``aten::cummax`` and ``aten::_cummax_helper`` natively across worker shards.

        Args:
            self_t: Input densor tensor.
            dim: Scan dimension.
            values_out: Optional destination tensor for running maximum values.
            indices_out: Optional destination tensor for running argmax indices.
            helper_mode: When ``True`` (``aten::_cummax_helper``), mutate outputs and return ``True``.

        Returns:
            ``True`` when ``helper_mode`` is ``True`` and handled, ``(values, indices)`` tuple
            otherwise, or ``None`` if CPU fallback is required.
        """
        if not _is_densor(self_t) or self_t.ndim == 0:
            return None
        norm_dim = dim % self_t.ndim
        out_shape = tuple(int(d) for d in self_t.shape)
        views = self._resolve_shard_views(self_t)
        if views is None:
            self_t = self._materialize_densor(self_t)
            views = self._resolve_shard_views(self_t)
            if views is None:
                return None

        owner_pid = os.getpid()
        if norm_dim != 0 or len(views) == 1:
            sid_set = {self._get_entry(self_t).storage_id}
            can_worker = True
            if values_out is not None and indices_out is not None:
                val_views = self._resolve_out_views(views, values_out, out_shape, self_t.dtype, input_sids=sid_set)
                idx_views = self._resolve_out_views(views, indices_out, out_shape, torch.int64, input_sids=sid_set)
                if val_views is None or idx_views is None:
                    can_worker = False
            else:
                val_views = self._shards_to_views(self._make_shards_from_views(views))
                idx_views = self._shards_to_views(self._make_shards_from_views(views))
            if can_worker:
                assert val_views is not None and idx_views is not None
                items = [
                    (
                        v["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.CUMMAX,
                            "in_id": v["shard"].shard_id,
                            "in_view": v["view"],
                            "dim": norm_dim,
                            "val_out_id": vv["shard"].shard_id,
                            "val_out_view": vv["view"],
                            "idx_out_id": iv["shard"].shard_id,
                            "idx_out_view": iv["view"],
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": vv["start"],
                            "end": vv["end"],
                        },
                        b"",
                    )
                    for v, vv, iv in zip(views, val_views, idx_views, strict=True)
                ]
                self._dispatch_rpc(items, fire_and_forget=True)
                if helper_mode:
                    return True
                if values_out is not None and indices_out is not None:
                    return values_out, indices_out
                return (
                    self._wrap_shards(out_shape, self_t.dtype, [vv["shard"] for vv in val_views]),
                    self._wrap_shards(out_shape, torch.int64, [iv["shard"] for iv in idx_views]),
                )

        cpu_t = self._gather_cpu_tensor(self_t)
        vals_c, idxs_c = torch.cummax(cpu_t, dim=norm_dim)
        if values_out is not None and indices_out is not None:
            v_ret = self._copy_cpu_to_out(vals_c, values_out)
            i_ret = self._copy_cpu_to_out(idxs_c, indices_out)
            if v_ret is None or i_ret is None:
                return None
            return True if helper_mode else (v_ret, i_ret)
        return self._wrap_cpu_tensor(vals_c), self._wrap_cpu_tensor(idxs_c)

    def _handle_gather(
        self,
        self_t: torch.Tensor,
        dim: int,
        index: torch.Tensor,
        sparse_grad: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute ``aten::gather`` / ``aten::gather.out`` natively across worker shards.

        Args:
            self_t: Source densor tensor.
            dim: Axis along which elements are gathered.
            index: Integer index tensor.
            sparse_grad: Unused in forward pass; preserved for ATen parity.
            out: Optional destination ``out=`` tensor.

        Returns:
            Gathered densor tensor.
        """
        _ = sparse_grad
        if not _is_densor(self_t) or self_t.ndim == 0:
            return None
        norm_dim = dim % self_t.ndim
        out_shape = tuple(int(d) for d in index.shape)
        views = self._resolve_shard_views(self_t)
        if views is None:
            self_t = self._materialize_densor(self_t)
            views = self._resolve_shard_views(self_t)
            if views is None:
                return None

        owner_pid = os.getpid()
        if len(views) == 1 or (norm_dim != 0 and index.ndim >= 1 and int(index.shape[0]) == int(self_t.shape[0])):
            ref_views = (
                views
                if len(views) > 1
                else [{"shard": views[0]["shard"], "view": None, "start": 0, "end": out_shape[0] if out_shape else 0}]
            )
            sids = {self._get_entry(self_t).storage_id}
            idx_specs: list[dict[str, Any]] = []
            idx_payloads: list[bytes] = []
            for v in views:
                spec, raw, idx_sids = self._pack_worker_tensor_arg(
                    index,
                    int(v["shard"].worker_idx),
                    row_start=int(v["start"]) if len(views) > 1 else None,
                    row_end=int(v["end"]) if len(views) > 1 else None,
                )
                idx_specs.append(spec)
                idx_payloads.append(raw)
                sids.update(idx_sids)
            out_views = (
                self._resolve_out_views(ref_views, out, out_shape, self_t.dtype, input_sids=sids)
                if out is not None
                else self._shards_to_views(self._make_shards_from_views(ref_views))
            )
            if out_views is not None:
                items = [
                    (
                        v["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.GATHER,
                            "in_id": v["shard"].shard_id,
                            "in_view": v["view"],
                            "dim": norm_dim,
                            "index_id": spec["id"],
                            "index_view": spec.get("view"),
                            "index_shape": spec.get("shape"),
                            "index_dtype": spec.get("dtype"),
                            "index_nbytes": spec.get("nbytes", 0),
                            "out_id": ov["shard"].shard_id,
                            "out_view": ov["view"],
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": ov["start"],
                            "end": ov["end"],
                        },
                        pl,
                    )
                    for v, ov, spec, pl in zip(views, out_views, idx_specs, idx_payloads, strict=True)
                ]
                self._dispatch_rpc(items, fire_and_forget=True)
                return out if out is not None else self._wrap_shards(out_shape, self_t.dtype, [ov["shard"] for ov in out_views])

        x_cpu = self._gather_cpu_tensor(self_t)
        idx_cpu = self._gather_cpu_tensor(index) if _is_densor(index) else index.detach().to(Backend.CPU)
        res = torch.gather(x_cpu, norm_dim, idx_cpu)
        if out is not None:
            return self._copy_cpu_to_out(res, out)
        return self._wrap_cpu_tensor(res)

    def _handle_scatter(
        self,
        self_t: torch.Tensor,
        dim: int,
        index: torch.Tensor,
        src_or_val: Any,
        *,
        is_value: bool = False,
        reduce: str | None = None,
        inplace: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute ``aten::scatter`` / ``aten::scatter_`` overloads natively.

        Args:
            self_t: Base densor tensor.
            dim: Scatter dimension.
            index: Index tensor.
            src_or_val: Source tensor or scalar value to scatter.
            is_value: Whether ``src_or_val`` is a scalar.
            reduce: Optional reduction mode (``"add"`` or ``"multiply"``).
            inplace: Mutate ``self_t`` in place when ``True``.
            out: Optional destination ``out=`` tensor.

        Returns:
            Resulting densor tensor.
        """
        if not _is_densor(self_t) or self_t.ndim == 0:
            return None
        norm_dim = dim % self_t.ndim
        out_shape = tuple(int(d) for d in self_t.shape)
        views = self._resolve_shard_views(self_t)
        if views is None and not inplace:
            self_t = self._materialize_densor(self_t)
            views = self._resolve_shard_views(self_t)

        if views is not None and (
            len(views) == 1
            or (
                norm_dim != 0
                and index.ndim >= 1
                and int(index.shape[0]) == out_shape[0]
                and (is_value or (isinstance(src_or_val, torch.Tensor) and src_or_val.ndim >= 1 and int(src_or_val.shape[0]) == out_shape[0]))
            )
        ):
            self_entry = self._get_entry(self_t)
            sids = {self_entry.storage_id}
            can_worker = True
            if inplace:
                if not (self._is_base_view(self_t, self_entry) or self._is_non_overlapping_strided(self_t)):
                    can_worker = False
                out_views = views if not self._is_base_view(self_t, self_entry) else self._shards_to_views(self_entry.shards)
            elif out is not None:
                out_views_opt = self._resolve_out_views(views, out, out_shape, self_t.dtype, input_sids=sids)
                if out_views_opt is None:
                    can_worker = False
                    out_views = []
                else:
                    out_views = out_views_opt
            else:
                out_views = self._shards_to_views(self._make_shards_from_views(views))

            if can_worker:
                owner_pid = os.getpid()
                items: list[tuple[int, dict[str, Any], bytes]] = []
                for v, ov in zip(views, out_views, strict=True):
                    w_idx = int(v["shard"].worker_idx)
                    r_st = int(v["start"]) if len(views) > 1 else None
                    r_en = int(v["end"]) if len(views) > 1 else None
                    idx_spec, idx_raw, _ = self._pack_worker_tensor_arg(index, w_idx, row_start=r_st, row_end=r_en)
                    req: dict[str, Any] = {
                        "cmd": RpcCommand.SCATTER,
                        "in_id": v["shard"].shard_id,
                        "in_view": v["view"],
                        "dim": norm_dim,
                        "index_id": idx_spec["id"],
                        "index_view": idx_spec.get("view"),
                        "index_shape": idx_spec.get("shape"),
                        "index_dtype": idx_spec.get("dtype"),
                        "index_nbytes": idx_spec.get("nbytes", 0),
                        "is_value": is_value,
                        "reduce": reduce,
                        "inplace": inplace,
                        "out_id": ov["shard"].shard_id,
                        "out_view": ov["view"],
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": ov["start"],
                        "end": ov["end"],
                    }
                    pl = idx_raw
                    if is_value:
                        req["value"] = src_or_val
                    else:
                        src_spec, src_raw, _ = self._pack_worker_tensor_arg(src_or_val, w_idx, row_start=r_st, row_end=r_en)
                        req["src_id"] = src_spec["id"]
                        req["src_view"] = src_spec.get("view")
                        req["src_shape"] = src_spec.get("shape")
                        req["src_dtype"] = src_spec.get("dtype")
                        req["src_nbytes"] = src_spec.get("nbytes", 0)
                        pl = idx_raw + src_raw
                    items.append((w_idx, req, pl))
                self._dispatch_rpc(items, fire_and_forget=True)
                if inplace:
                    return self_t
                return out if out is not None else self._wrap_shards(out_shape, self_t.dtype, [ov["shard"] for ov in out_views])

        x_cpu = self._gather_cpu_tensor(self_t)
        idx_cpu = self._gather_cpu_tensor(index) if _is_densor(index) else index.detach().to(Backend.CPU)
        src_arg = src_or_val if is_value else (self._gather_cpu_tensor(src_or_val) if _is_densor(src_or_val) else src_or_val.detach().to(Backend.CPU)).to(dtype=self_t.dtype)
        res = torch.scatter(x_cpu, norm_dim, idx_cpu, src_arg, reduce=reduce) if reduce is not None else torch.scatter(x_cpu, norm_dim, idx_cpu, src_arg)
        if inplace:
            return self._copy_cpu_to_out(res, self_t)
        if out is not None:
            return self._copy_cpu_to_out(res, out)
        return self._wrap_cpu_tensor(res)

    def _handle_scatter_add(
        self,
        self_t: torch.Tensor,
        dim: int,
        index: torch.Tensor,
        src: torch.Tensor,
        *,
        inplace: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute ``aten::scatter_add`` / ``aten::scatter_add_`` natively.

        Args:
            self_t: Base densor tensor.
            dim: Scatter-add dimension.
            index: Index tensor.
            src: Source tensor to accumulate into ``self_t``.
            inplace: Mutate ``self_t`` in place when ``True``.
            out: Optional destination ``out=`` tensor.

        Returns:
            Resulting densor tensor.
        """
        if not _is_densor(self_t) or self_t.ndim == 0:
            return None
        norm_dim = dim % self_t.ndim
        out_shape = tuple(int(d) for d in self_t.shape)
        views = self._resolve_shard_views(self_t)
        if views is None and not inplace:
            self_t = self._materialize_densor(self_t)
            views = self._resolve_shard_views(self_t)

        if views is not None and (
            len(views) == 1
            or (
                norm_dim != 0
                and index.ndim >= 1
                and int(index.shape[0]) == out_shape[0]
                and src.ndim >= 1
                and int(src.shape[0]) == out_shape[0]
            )
        ):
            self_entry = self._get_entry(self_t)
            sids = {self_entry.storage_id}
            can_worker = True
            if inplace:
                if not (self._is_base_view(self_t, self_entry) or self._is_non_overlapping_strided(self_t)):
                    can_worker = False
                out_views = views if not self._is_base_view(self_t, self_entry) else self._shards_to_views(self_entry.shards)
            elif out is not None:
                out_views_opt = self._resolve_out_views(views, out, out_shape, self_t.dtype, input_sids=sids)
                if out_views_opt is None:
                    can_worker = False
                    out_views = []
                else:
                    out_views = out_views_opt
            else:
                out_views = self._shards_to_views(self._make_shards_from_views(views))

            if can_worker:
                owner_pid = os.getpid()
                items: list[tuple[int, dict[str, Any], bytes]] = []
                for v, ov in zip(views, out_views, strict=True):
                    w_idx = int(v["shard"].worker_idx)
                    r_st = int(v["start"]) if len(views) > 1 else None
                    r_en = int(v["end"]) if len(views) > 1 else None
                    idx_spec, idx_raw, _ = self._pack_worker_tensor_arg(index, w_idx, row_start=r_st, row_end=r_en)
                    src_spec, src_raw, _ = self._pack_worker_tensor_arg(src, w_idx, row_start=r_st, row_end=r_en)
                    items.append(
                        (
                            w_idx,
                            {
                                "cmd": RpcCommand.SCATTER_ADD,
                                "in_id": v["shard"].shard_id,
                                "in_view": v["view"],
                                "dim": norm_dim,
                                "index_id": idx_spec["id"],
                                "index_view": idx_spec.get("view"),
                                "index_shape": idx_spec.get("shape"),
                                "index_dtype": idx_spec.get("dtype"),
                                "index_nbytes": idx_spec.get("nbytes", 0),
                                "src_id": src_spec["id"],
                                "src_view": src_spec.get("view"),
                                "src_shape": src_spec.get("shape"),
                                "src_dtype": src_spec.get("dtype"),
                                "src_nbytes": src_spec.get("nbytes", 0),
                                "inplace": inplace,
                                "out_id": ov["shard"].shard_id,
                                "out_view": ov["view"],
                                "session_id": self.session_id,
                                "owner_pid": owner_pid,
                                "start": ov["start"],
                                "end": ov["end"],
                            },
                            idx_raw + src_raw,
                        )
                    )
                self._dispatch_rpc(items, fire_and_forget=True)
                if inplace:
                    return self_t
                return out if out is not None else self._wrap_shards(out_shape, self_t.dtype, [ov["shard"] for ov in out_views])

        x_cpu = self._gather_cpu_tensor(self_t)
        idx_cpu = self._gather_cpu_tensor(index) if _is_densor(index) else index.detach().to(Backend.CPU)
        src_cpu = (self._gather_cpu_tensor(src) if _is_densor(src) else src.detach().to(Backend.CPU)).to(dtype=self_t.dtype)
        res = torch.scatter_add(x_cpu, norm_dim, idx_cpu, src_cpu)
        if inplace:
            return self._copy_cpu_to_out(res, self_t)
        if out is not None:
            return self._copy_cpu_to_out(res, out)
        return self._wrap_cpu_tensor(res)

    def _handle_searchsorted(
        self,
        sorted_sequence: torch.Tensor,
        values: Any,
        *,
        is_scalar: bool = False,
        out_int32: bool = False,
        right: bool = False,
        side: str | None = None,
        sorter: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute ``aten::searchsorted`` overloads natively across worker shards.

        Args:
            sorted_sequence: Sorted 1-D or batched N-D reference tensor.
            values: Query values tensor or scalar.
            is_scalar: Whether ``values`` is a Python scalar.
            out_int32: Return ``int32`` indices when ``True``, else ``int64``.
            right: Use right-hand insertion boundary when ``True``.
            side: Optional ``"left"`` / ``"right"`` boundary mode.
            sorter: Optional sorting index tensor matching ``sorted_sequence``.
            out: Optional destination ``out=`` tensor.

        Returns:
            Insertion index tensor on ``densor``.
        """
        seq_is_d = _is_densor(sorted_sequence)
        vals_is_d = not is_scalar and _is_densor(values)
        if not seq_is_d and not vals_is_d and not _is_densor(sorter):
            return None
        out_dtype = torch.int32 if out_int32 else torch.int64

        if not is_scalar and isinstance(values, torch.Tensor):
            out_shape = tuple(int(d) for d in values.shape)
            seq_views = self._resolve_shard_views(sorted_sequence) if seq_is_d else None
            if seq_is_d and seq_views is None:
                sorted_sequence = self._materialize_densor(sorted_sequence)
                seq_views = self._resolve_shard_views(sorted_sequence)
            vals_views = self._resolve_shard_views(values) if vals_is_d else None
            if vals_is_d and vals_views is None:
                values = self._materialize_densor(values)
                vals_views = self._resolve_shard_views(values)

            can_worker = False
            ref_views: list[dict[str, Any]] | None = None
            if sorted_sequence.ndim == 1 and vals_views is not None and sorter is None:
                can_worker = True
                ref_views = vals_views
            elif (
                sorted_sequence.ndim >= 2
                and seq_views is not None
                and vals_views is not None
                and self._views_match_split(seq_views, vals_views)
            ):
                can_worker = True
                ref_views = vals_views

            if can_worker and ref_views is not None:
                sids: set[int] = set()
                if seq_is_d:
                    sids.add(self._get_entry(sorted_sequence).storage_id)
                if vals_is_d:
                    sids.add(self._get_entry(values).storage_id)
                out_views = (
                    self._resolve_out_views(ref_views, out, out_shape, out_dtype, input_sids=sids)
                    if out is not None
                    else self._shards_to_views(self._make_shards_from_views(ref_views))
                )
                if out_views is not None:
                    owner_pid = os.getpid()
                    items: list[tuple[int, dict[str, Any], bytes]] = []
                    for i_w, ov in enumerate(out_views):
                        w_idx = int(ov["shard"].worker_idx)
                        if seq_views is not None and sorted_sequence.ndim >= 2:
                            vs = seq_views[i_w]
                            seq_spec: dict[str, Any] = {"id": vs["shard"].shard_id, "view": vs["view"]}
                            seq_raw = b""
                        else:
                            seq_spec, seq_raw, _ = self._pack_worker_tensor_arg(sorted_sequence, w_idx)
                        vv = ref_views[i_w]
                        val_spec: dict[str, Any] = {"id": vv["shard"].shard_id, "view": vv["view"]}
                        req: dict[str, Any] = {
                            "cmd": RpcCommand.SEARCHSORTED,
                            "seq_id": seq_spec["id"],
                            "seq_view": seq_spec.get("view"),
                            "seq_shape": seq_spec.get("shape"),
                            "seq_dtype": seq_spec.get("dtype"),
                            "seq_nbytes": seq_spec.get("nbytes", 0),
                            "vals_id": val_spec["id"],
                            "vals_view": val_spec.get("view"),
                            "is_scalar": False,
                            "out_int32": out_int32,
                            "right": right,
                            "side": side,
                            "out_id": ov["shard"].shard_id,
                            "out_view": ov["view"],
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": ov["start"],
                            "end": ov["end"],
                        }
                        pl = seq_raw
                        if sorter is not None:
                            sr_st = int(vv["start"]) if (sorter.ndim >= 2 and len(ref_views) > 1) else None
                            sr_en = int(vv["end"]) if (sorter.ndim >= 2 and len(ref_views) > 1) else None
                            sr_spec, sr_raw, _ = self._pack_worker_tensor_arg(sorter, w_idx, row_start=sr_st, row_end=sr_en)
                            req["sorter_id"] = sr_spec["id"]
                            req["sorter_view"] = sr_spec.get("view")
                            req["sorter_shape"] = sr_spec.get("shape")
                            req["sorter_dtype"] = sr_spec.get("dtype")
                            req["sorter_nbytes"] = sr_spec.get("nbytes", 0)
                            pl = pl + sr_raw
                        items.append((w_idx, req, pl))
                    self._dispatch_rpc(items, fire_and_forget=True)
                    return out if out is not None else self._wrap_shards(out_shape, out_dtype, [ov["shard"] for ov in out_views])

        seq_cpu = self._gather_cpu_tensor(sorted_sequence) if seq_is_d else sorted_sequence.detach().to(Backend.CPU)
        vals_arg = values if is_scalar else (self._gather_cpu_tensor(values) if vals_is_d else values.detach().to(Backend.CPU))
        sorter_cpu = (self._gather_cpu_tensor(sorter) if _is_densor(sorter) else sorter.detach().to(Backend.CPU)) if sorter is not None else None
        res = torch.searchsorted(seq_cpu, vals_arg, out_int32=out_int32, right=right, side=side, sorter=sorter_cpu)
        if out is not None:
            return self._copy_cpu_to_out(res, out)
        return self._wrap_cpu_tensor(res)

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
            "aten::sign": (UnaryOp.SIGN, False),
            "aten::sign_": (UnaryOp.SIGN, True),
            "aten::bitwise_not": (UnaryOp.BITWISE_NOT, False),
            "aten::bitwise_not_": (UnaryOp.BITWISE_NOT, True),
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
        elif op_name == "aten::softplus" and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_unary(
                args[0],
                UnaryOp.SOFTPLUS,
                inplace=False,
                out=out_arg,
                beta=args[1],
                threshold=args[2],
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::tril", "aten::triu") and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            tri_op = UnaryOp.TRIL if op_name == "aten::tril" else UnaryOp.TRIU
            res = self._handle_unary(args[0], tri_op, inplace=False, out=out_arg, diagonal=args[1])
            if res is not None:
                return True, res
        elif op_name in ("aten::mul", "aten::mul_") and overload_name in ("Scalar", "Scalar_out"):
            out_arg = args[2] if overload_name == "Scalar_out" else None
            res = self._handle_unary(args[0], UnaryOp.MUL_SCALAR, inplace=op_name.endswith("_"), out=out_arg, scalar=args[1])
            if res is not None:
                return True, res
        elif op_name in ("aten::add", "aten::add_") and overload_name in ("Scalar", "Scalar_out"):
            out_arg = args[3] if overload_name == "Scalar_out" else None
            res = self._handle_unary(args[0], UnaryOp.ADD_SCALAR, inplace=op_name.endswith("_"), out=out_arg, scalar=args[1], alpha=args[2])
            if res is not None:
                return True, res
        elif op_name in ("aten::sub", "aten::sub_") and overload_name in ("Scalar", "Scalar_out"):
            out_arg = args[3] if overload_name == "Scalar_out" else None
            res = self._handle_unary(args[0], UnaryOp.SUB_SCALAR, inplace=op_name.endswith("_"), out=out_arg, scalar=args[1], alpha=args[2])
            if res is not None:
                return True, res
        elif op_name in ("aten::div", "aten::div_") and overload_name in ("Scalar", "Scalar_out", "Scalar_mode", "Scalar_mode_out"):
            if overload_name in ("Scalar", "Scalar_out"):
                out_arg = args[2] if overload_name == "Scalar_out" else None
                res = self._handle_unary(args[0], UnaryOp.DIV_SCALAR, inplace=op_name.endswith("_"), out=out_arg, scalar=args[1])
            else:
                out_arg = args[3] if overload_name == "Scalar_mode_out" else None
                res = self._handle_unary(
                    args[0],
                    UnaryOp.DIV_SCALAR,
                    inplace=op_name.endswith("_"),
                    out=out_arg,
                    scalar=args[1],
                    rounding_mode=args[2],
                )
            if res is not None:
                return True, res
        elif op_name in ("aten::floor_divide", "aten::floor_divide_") and overload_name in ("Scalar", "Scalar_out"):
            out_arg = args[2] if overload_name == "Scalar_out" else None
            res = self._handle_unary(
                args[0],
                UnaryOp.FLOOR_DIVIDE_SCALAR,
                inplace=op_name.endswith("_"),
                out=out_arg,
                scalar=args[1],
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::remainder", "aten::remainder_") and overload_name in ("Scalar", "Scalar_out"):
            out_arg = args[2] if overload_name == "Scalar_out" else None
            res = self._handle_unary(
                args[0],
                UnaryOp.REMAINDER_SCALAR,
                inplace=op_name.endswith("_"),
                out=out_arg,
                scalar=args[1],
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::bitwise_and", "aten::bitwise_and_", "aten::bitwise_or", "aten::bitwise_or_", "aten::bitwise_xor", "aten::bitwise_xor_") and overload_name in ("Scalar", "Scalar_out"):
            bit_scalar_map = {
                "aten::bitwise_and": UnaryOp.BITWISE_AND_SCALAR,
                "aten::bitwise_and_": UnaryOp.BITWISE_AND_SCALAR,
                "aten::bitwise_or": UnaryOp.BITWISE_OR_SCALAR,
                "aten::bitwise_or_": UnaryOp.BITWISE_OR_SCALAR,
                "aten::bitwise_xor": UnaryOp.BITWISE_XOR_SCALAR,
                "aten::bitwise_xor_": UnaryOp.BITWISE_XOR_SCALAR,
            }
            out_arg = args[2] if overload_name == "Scalar_out" else None
            res = self._handle_unary(
                args[0],
                bit_scalar_map[op_name],
                inplace=op_name.endswith("_"),
                out=out_arg,
                scalar=args[1],
            )
            if res is not None:
                return True, res
        elif op_name == "aten::pow" and overload_name in ("Tensor_Scalar", "Tensor_Scalar_out"):
            out_arg = args[2] if overload_name == "Tensor_Scalar_out" else None
            res = self._handle_unary(args[0], UnaryOp.POW_SCALAR, inplace=False, out=out_arg, scalar=args[1])
            if res is not None:
                return True, res
        elif op_name in ("aten::clamp", "aten::clamp_") and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_unary(
                args[0], UnaryOp.CLAMP, inplace=op_name.endswith("_"), out=out_arg, min=args[1], max=args[2]
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::clamp_min", "aten::clamp_min_") and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_unary(
                args[0], UnaryOp.CLAMP, inplace=op_name.endswith("_"), out=out_arg, min=args[1], max=None
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::clamp_max", "aten::clamp_max_") and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_unary(
                args[0], UnaryOp.CLAMP, inplace=op_name.endswith("_"), out=out_arg, min=None, max=args[1]
            )
            if res is not None:
                return True, res

        # Comparisons (Scalar / Tensor & .out overloads)
        cmp_scalar_map = {
            "aten::eq": UnaryOp.EQ_SCALAR,
            "aten::ne": UnaryOp.NE_SCALAR,
            "aten::lt": UnaryOp.LT_SCALAR,
            "aten::le": UnaryOp.LE_SCALAR,
            "aten::gt": UnaryOp.GT_SCALAR,
            "aten::ge": UnaryOp.GE_SCALAR,
        }
        cmp_tensor_map = {
            "aten::eq": BinaryOp.EQ,
            "aten::ne": BinaryOp.NE,
            "aten::lt": BinaryOp.LT,
            "aten::le": BinaryOp.LE,
            "aten::gt": BinaryOp.GT,
            "aten::ge": BinaryOp.GE,
        }
        if op_name in cmp_scalar_map and overload_name in ("Scalar", "Scalar_out"):
            out_arg = args[2] if overload_name == "Scalar_out" else None
            res = self._handle_unary(args[0], cmp_scalar_map[op_name], inplace=False, out=out_arg, scalar=args[1])
            if res is not None:
                return True, res
        elif op_name in cmp_tensor_map and overload_name in ("Tensor", "Tensor_out"):
            out_arg = args[2] if overload_name == "Tensor_out" else None
            res = self._handle_binary(args[0], args[1], cmp_tensor_map[op_name], inplace=False, out=out_arg)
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
        elif op_name in ("aten::div", "aten::div_") and overload_name in ("Tensor", "out", "Tensor_mode", "out_mode"):
            if overload_name in ("Tensor", "out"):
                out_arg = args[2] if overload_name == "out" else None
                res = self._handle_binary(args[0], args[1], BinaryOp.DIV, inplace=op_name.endswith("_"), out=out_arg)
            else:
                out_arg = args[3] if overload_name == "out_mode" else None
                res = self._handle_binary(
                    args[0],
                    args[1],
                    BinaryOp.DIV,
                    inplace=op_name.endswith("_"),
                    rounding_mode=args[2],
                    out=out_arg,
                )
            if res is not None:
                return True, res
        elif op_name in ("aten::floor_divide", "aten::floor_divide_") and overload_name in ("", "default", "out", "Tensor"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_binary(args[0], args[1], BinaryOp.FLOOR_DIVIDE, inplace=op_name.endswith("_"), out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::remainder", "aten::remainder_") and overload_name in (
            "Tensor",
            "Tensor_out",
            "Scalar_Tensor",
            "Scalar_Tensor_out",
        ):
            out_arg = args[2] if overload_name.endswith("_out") else None
            res = self._handle_binary(args[0], args[1], BinaryOp.REMAINDER, inplace=op_name.endswith("_"), out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::bitwise_and", "aten::bitwise_and_", "aten::bitwise_or", "aten::bitwise_or_", "aten::bitwise_xor", "aten::bitwise_xor_") and overload_name in (
            "Tensor",
            "Tensor_out",
            "Scalar_Tensor",
            "Scalar_Tensor_out",
        ):
            bit_bin_map = {
                "aten::bitwise_and": BinaryOp.BITWISE_AND,
                "aten::bitwise_and_": BinaryOp.BITWISE_AND,
                "aten::bitwise_or": BinaryOp.BITWISE_OR,
                "aten::bitwise_or_": BinaryOp.BITWISE_OR,
                "aten::bitwise_xor": BinaryOp.BITWISE_XOR,
                "aten::bitwise_xor_": BinaryOp.BITWISE_XOR,
            }
            out_arg = args[2] if overload_name.endswith("_out") else None
            res = self._handle_binary(args[0], args[1], bit_bin_map[op_name], inplace=op_name.endswith("_"), out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::masked_fill", "aten::masked_fill_") and overload_name in ("Scalar", "Scalar_out"):
            out_arg = args[3] if overload_name == "Scalar_out" else None
            res = self._handle_binary(
                args[0],
                args[1],
                BinaryOp.MASKED_FILL_SCALAR,
                inplace=op_name.endswith("_"),
                value=args[2],
                out=out_arg,
            )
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
        elif op_name == "aten::sum" and overload_name == "out":
            res = self._handle_reduce(args[0], ReduceOp.SUM, dim=None, keepdim=False, dtype=args[1], out=args[2])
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
        elif op_name == "aten::mean" and overload_name in ("", "default", "dtype_out"):
            if args[0].numel() > 0 and (args[0].is_floating_point() or args[1] is not None):
                out_arg = args[2] if overload_name == "dtype_out" else None
                res = self._handle_reduce(args[0], ReduceOp.MEAN, dim=None, keepdim=False, dtype=args[1], out=out_arg)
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
            if overload_name in ("", "default", "all_out"):
                out_arg = args[1] if overload_name == "all_out" else None
                res = self._handle_reduce(args[0], ReduceOp.ALL, dim=None, keepdim=False, out=out_arg)
                if res is not None:
                    return True, res
            elif overload_name in ("dim", "out", "dims", "dims_out"):
                out_arg = args[3] if overload_name.endswith("out") else None
                res = self._handle_reduce(args[0], ReduceOp.ALL, dim=args[1], keepdim=args[2], out=out_arg)
                if res is not None:
                    return True, res
        elif op_name == "aten::any":
            if overload_name in ("", "default", "all_out"):
                out_arg = args[1] if overload_name == "all_out" else None
                res = self._handle_reduce(args[0], ReduceOp.ANY, dim=None, keepdim=False, out=out_arg)
                if res is not None:
                    return True, res
            elif overload_name in ("dim", "out", "dims", "dims_out"):
                out_arg = args[3] if overload_name.endswith("out") else None
                res = self._handle_reduce(args[0], ReduceOp.ANY, dim=args[1], keepdim=args[2], out=out_arg)
                if res is not None:
                    return True, res
        elif op_name in ("aten::argmax", "aten::argmin") and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            arg_op = ReduceOp.ARGMAX if op_name == "aten::argmax" else ReduceOp.ARGMIN
            res = self._handle_argreduce(args[0], arg_op, dim=args[1], keepdim=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::arange" and overload_name == "out":
            res = self._handle_arange(0, args[0], 1, args[1])
            if res is not None:
                return True, res
        elif op_name == "aten::arange" and overload_name == "start_out":
            res = self._handle_arange(args[0], args[1], args[2], args[3])
            if res is not None:
                return True, res
        elif op_name == "aten::cumsum" and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_cumsum(args[0], args[1], dtype=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::_cummax_helper" and overload_name in ("", "default"):
            if self._handle_cummax(args[0], args[3], values_out=args[1], indices_out=args[2], helper_mode=True) is True:
                return True, None
        elif op_name == "aten::cummax" and overload_name in ("", "default", "out"):
            if overload_name == "out":
                res = self._handle_cummax(args[0], args[1], values_out=args[2], indices_out=args[3])
            else:
                res = self._handle_cummax(args[0], args[1])
            if res is not None:
                return True, res
        elif op_name == "aten::topk" and overload_name in ("", "default", "values"):
            if overload_name == "values":
                res = self._handle_topk(
                    args[0],
                    args[1],
                    dim=args[2],
                    largest=bool(args[3]),
                    sorted_flag=bool(args[4]),
                    values_out=args[5],
                    indices_out=args[6],
                )
            else:
                res = self._handle_topk(
                    args[0],
                    args[1],
                    dim=args[2],
                    largest=bool(args[3]),
                    sorted_flag=bool(args[4]),
                )
            if res is not None:
                return True, res
        elif op_name == "aten::sort" and overload_name in ("", "default", "values", "stable", "values_stable"):
            if overload_name in ("", "default"):
                res = self._handle_sort(args[0], dim=args[1], descending=bool(args[2]))
            elif overload_name == "values":
                res = self._handle_sort(
                    args[0], dim=args[1], descending=bool(args[2]), values_out=args[3], indices_out=args[4]
                )
            elif overload_name == "stable":
                res = self._handle_sort(args[0], dim=args[2], descending=bool(args[3]), stable=args[1])
            else:
                res = self._handle_sort(
                    args[0],
                    dim=args[2],
                    descending=bool(args[3]),
                    stable=args[1],
                    values_out=args[4],
                    indices_out=args[5],
                )
            if res is not None:
                return True, res
        elif op_name == "aten::histc" and overload_name in ("", "default", "out"):
            out_arg = args[4] if overload_name == "out" else None
            res = self._handle_histc(args[0], bins=args[1], min_val=args[2], max_val=args[3], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::searchsorted" and overload_name in ("Tensor", "Tensor_out", "Scalar", "Scalar_out"):
            out_arg = args[6] if overload_name.endswith("_out") else None
            res = self._handle_searchsorted(
                args[0],
                args[1],
                is_scalar=overload_name.startswith("Scalar"),
                out_int32=bool(args[2]),
                right=bool(args[3]),
                side=args[4],
                sorter=args[5],
                out=out_arg,
            )
            if res is not None:
                return True, res

        # Matmul, Scaled MM, Grouped MM, Solve Triangular & BMM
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
        elif op_name == "aten::_scaled_mm" and overload_name in ("", "default", "out"):
            out_arg = args[8] if overload_name == "out" else None
            res = self._handle_scaled_mm(
                args[0],
                args[1],
                args[2],
                args[3],
                bias=args[4],
                scale_result=args[5],
                out_dtype=args[6],
                use_fast_accum=bool(args[7]),
                out=out_arg,
            )
            if res is not None:
                return True, res
        elif op_name == "aten::_grouped_mm" and overload_name in ("", "default"):
            res = self._handle_grouped_mm(args[0], args[1], offs=args[2], bias=args[3], out_dtype=args[4])
            if res is not None:
                return True, res
        elif op_name == "aten::linalg_solve_triangular" and overload_name in ("", "default", "out"):
            out_arg = args[5] if overload_name == "out" else None
            res = self._handle_linalg_solve_triangular(
                args[0],
                args[1],
                bool(args[2]),
                left=bool(args[3]),
                unitriangular=bool(args[4]),
                out=out_arg,
            )
            if res is not None:
                return True, res
        elif op_name == "aten::bmm" and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_bmm(args[0], args[1], out=out_arg)
            if res is not None:
                return True, res

        # View / shape / indexing / scatter / embedding
        if op_name == "aten::unfold" and overload_name in ("", "default"):
            res = self._handle_unfold(args[0], int(args[1]), int(args[2]), int(args[3]))
            if res is not None:
                return True, res
        elif op_name == "aten::cat" and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_cat(args[0], dim=args[1], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::index_select" and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_index_select(args[0], args[1], args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::index" and overload_name in ("Tensor", "Tensor_out", "Tensor_hacked_twin"):
            out_arg = args[2] if overload_name == "Tensor_out" else None
            res = self._handle_index(args[0], args[1], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::_index_put_impl_" and overload_name in ("", "default", "hacked_twin"):
            res = self._handle_index_put_impl_(
                args[0],
                args[1],
                args[2],
                accumulate=bool(args[3]),
                unsafe=bool(args[4]),
            )
            if res is not None:
                return True, res
        elif op_name == "aten::gather" and overload_name in ("", "default", "out"):
            out_arg = args[4] if overload_name == "out" else None
            res = self._handle_gather(args[0], args[1], args[2], sparse_grad=bool(args[3]), out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::scatter", "aten::scatter_") and overload_name in (
            "value",
            "value_out",
            "src",
            "src_out",
            "reduce",
            "reduce_out",
            "value_reduce",
            "value_reduce_out",
        ):
            is_val = overload_name.startswith("value")
            has_red = "reduce" in overload_name
            red_arg = args[4] if has_red else None
            out_arg = args[5] if (has_red and overload_name.endswith("_out")) else (args[4] if overload_name.endswith("_out") else None)
            res = self._handle_scatter(
                args[0],
                args[1],
                args[2],
                args[3],
                is_value=is_val,
                reduce=red_arg,
                inplace=op_name.endswith("_"),
                out=out_arg,
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::scatter_add", "aten::scatter_add_") and overload_name in ("", "default", "out"):
            out_arg = args[4] if overload_name == "out" else None
            res = self._handle_scatter_add(
                args[0], args[1], args[2], args[3], inplace=op_name.endswith("_"), out=out_arg
            )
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

        if (
            op_name == "aten::histc"
            and pos_args
            and isinstance(pos_args[0], torch.Tensor)
            and not pos_args[0].is_floating_point()
        ):
            # PyTorch CPU `histc` rejects integer inputs (whereas CUDA supports them);
            # evaluate in float64 to preserve exact integer counts and match CUDA output dtype.
            hist_f64 = torch.ops.aten.histc.default(pos_args[0].to(torch.float64), *pos_args[1:])
            out_kw = kw_args.get("out")
            if isinstance(out_kw, torch.Tensor):
                out_kw.copy_(hist_f64.to(dtype=out_kw.dtype))
                out = out_kw
            else:
                out = hist_f64.to(dtype=pos_args[0].dtype)
        else:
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
