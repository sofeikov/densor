"""Configuration, strict-mode guards, shard metadata, and helpers for the densor runtime."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from ..enums import (
    BinaryOp,
    MemoryTier,
    StrictMode,
    UnaryOp,
)
from ..logging_utils import get_logger
from ..protocol import (
    dtype_to_name,
    name_to_dtype,
)

if TYPE_CHECKING:
    from .dispatch import DensorRuntime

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
        UnaryOp.EXPM1,
        UnaryOp.RECIPROCAL,
        UnaryOp.LEAKY_RELU,
    }
)


_NO_INTEGER_UNARY_OPS: frozenset[UnaryOp] = frozenset(
    {UnaryOp.GELU, UnaryOp.SILU, UnaryOp.SOFTPLUS, UnaryOp.LEAKY_RELU}
)
"""PyTorch raises an error for an integer input of these operations."""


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
        BinaryOp.MAXIMUM,
        BinaryOp.MINIMUM,
        BinaryOp.POW,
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


ReplicaKey = tuple[int, tuple[tuple[int, ...], tuple[int, ...], int] | None]
"""Destination worker, and the ``(size, stride, offset)`` of a slice or ``None`` for the whole storage."""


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
    replicas: dict[ReplicaKey, torch.Tensor] = field(default_factory=dict)
    writes: int = 0
    next_stage: int | None = None

    @property
    def pinned(self) -> bool:
        """Return whether the user placed this storage on one worker.

        Returns:
            ``True`` for a single shard with a ``Worker(<name>)`` placement label.
        """
        return len(self.shards) == 1 and self.placement.startswith("Worker(")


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


def _check_index_range(index: torch.Tensor, size: int) -> None:
    """Check an index that the controller sends to the workers.

    A worker that holds a part of the rows cannot see that no worker holds a row. On CUDA, a wrong
    index also stops all later work of the process.

    Args:
        index: Integer CPU tensor.
        size: Number of rows of the whole source.

    Raises:
        IndexError: If a value is negative or too large.
    """
    if index.numel() and (int(index.min()) < 0 or int(index.max()) >= size):
        raise IndexError(f"index out of range: the indexes are {int(index.min())} to {int(index.max())}, and the size is {size}")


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
            out_cfg: list[dict[str, Any]] = []
            for w in workers:
                ep_cfg: dict[str, Any] = {
                    "name": w.get("name", f"{w['host']}:{w['port']}"),
                    "host": w["host"],
                    "port": int(w["port"]),
                }
                if w.get("auth_token") is not None:
                    ep_cfg["auth_token"] = str(w["auth_token"])
                out_cfg.append(ep_cfg)
            return out_cfg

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

