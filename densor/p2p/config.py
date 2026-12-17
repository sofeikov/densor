"""Configuration resolvers and collective geometry helpers for P2P transport."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from .. import protocol
from ..enums import P2PAlgorithm

if TYPE_CHECKING:
    from ..worker import DensorWorker

_DEFAULT_CHUNK_BYTES: int = 4 * 1024 * 1024
_DEFAULT_TIMEOUT_S: float = 60.0


def resolve_p2p_chunk_bytes(explicit: int | None = None) -> int:
    """Resolve the default P2P streaming chunk size in bytes.

    Args:
        explicit: Optional explicit chunk byte size.

    Returns:
        Positive chunk size in bytes.
    """
    if explicit is not None:
        return max(1, int(explicit))
    raw = os.environ.get("DENSOR_P2P_CHUNK_BYTES", "").strip()
    if not raw:
        return _DEFAULT_CHUNK_BYTES
    try:
        return max(1, int(raw))
    except ValueError:
        return _DEFAULT_CHUNK_BYTES


def resolve_p2p_timeout_s(explicit: float | None = None) -> float:
    """Resolve the per-chunk P2P receive/send timeout in seconds.

    Args:
        explicit: Optional explicit timeout.

    Returns:
        Positive timeout in seconds.
    """
    if explicit is not None:
        return max(0.05, float(explicit))
    raw = os.environ.get("DENSOR_P2P_TIMEOUT_S", "").strip()
    if not raw:
        return _DEFAULT_TIMEOUT_S
    try:
        return max(0.05, float(raw))
    except ValueError:
        return _DEFAULT_TIMEOUT_S


def resolve_p2p_algo(explicit: P2PAlgorithm | str | None = None) -> P2PAlgorithm:
    """Resolve the collective algorithm selection from an explicit value or environment.

    Args:
        explicit: Optional algorithm enum or string.

    Returns:
        Canonical :class:`P2PAlgorithm` member.

    Raises:
        ValueError: If an unknown algorithm string is supplied.
    """
    raw = explicit if explicit is not None else os.environ.get("DENSOR_P2P_ALGO", "")
    if isinstance(raw, P2PAlgorithm):
        return raw
    text = str(raw).strip().lower()
    if text in ("", P2PAlgorithm.RING.value):
        return P2PAlgorithm.RING
    if text == P2PAlgorithm.TREE.value:
        return P2PAlgorithm.TREE
    raise ValueError(f"Unsupported P2P algorithm: {raw!r}")


def p2p_disabled() -> bool:
    """Return whether P2P transport is explicitly disabled via environment.

    Returns:
        ``True`` when ``DENSOR_P2P_DISABLE`` is set to a truthy value.
    """
    raw = os.environ.get("DENSOR_P2P_DISABLE", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def num_elements(shape: tuple[int, ...]) -> int:
    """Return the product of shape dimensions.

    Args:
        shape: Shape tuple.

    Returns:
        Element count.
    """
    n = 1
    for dim in shape:
        n *= int(dim)
    return n


def chunk_elems_for(chunk_bytes: int, dtype_name: str) -> int:
    """Compute the aligned maximum element count per streaming chunk.

    Args:
        chunk_bytes: Target chunk byte size.
        dtype_name: Canonical dtype name.

    Returns:
        Positive element count.
    """
    itemsize = torch.empty((), dtype=protocol.name_to_dtype(dtype_name)).element_size()
    return max(1, int(chunk_bytes) // max(1, int(itemsize)))


@dataclass
class _CollectiveGeometry:
    """Normalized element ranges for one collective group."""

    group: list[int]
    rank: int
    full_shape: tuple[int, ...]
    rank_rows: list[int]
    row_elems: int
    offsets: list[int] = field(default_factory=list)
    elems: list[int] = field(default_factory=list)
    chunk_elems: int = 1
    dtype_name: str = "float32"

    @property
    def n_ranks(self) -> int:
        """Return group size.

        Returns:
            Number of participating ranks in the collective group.
        """
        return len(self.group)


def build_geometry(worker: DensorWorker, req: dict[str, Any]) -> _CollectiveGeometry:
    """Parse and validate collective geometry from a worker descriptor.

    Args:
        worker: Owning :class:`DensorWorker`.
        req: Collective request dictionary.

    Returns:
        Normalized :class:`_CollectiveGeometry`.

    Raises:
        ValueError: If the descriptor is malformed, contains duplicates, or excludes this worker.
    """
    group = [int(x) for x in req.get("group", [])]
    if not group:
        raise ValueError("Collective requires a non-empty group")
    if len(set(group)) != len(group):
        raise ValueError(f"Collective group contains duplicate worker IDs: {group}")
    self_id = int(worker.peer_table.self_id)
    if self_id not in group:
        raise ValueError(f"Worker {self_id} is not in collective group {group}")
    rank = group.index(self_id)
    raw_shape = req.get("full_shape", [])
    full_shape = tuple(int(d) for d in raw_shape)
    rank_rows = [int(r) for r in req.get("rank_rows", [])]
    if len(rank_rows) != len(group):
        raise ValueError(f"rank_rows length {len(rank_rows)} != group size {len(group)}")
    if len(full_shape) == 0:
        total_rows = 1
        row_elems = 1
    else:
        total_rows = int(full_shape[0])
        row_elems = num_elements(full_shape[1:])
    if any(r < 0 for r in rank_rows) or sum(rank_rows) != total_rows:
        raise ValueError(f"rank_rows {rank_rows} must sum to {total_rows} for full_shape {full_shape}")
    dtype_name = str(req.get("dtype", "float32"))
    chunk_bytes = int(req.get("chunk_bytes") or worker.peer_table.chunk_bytes)
    chunk_elems = chunk_elems_for(chunk_bytes, dtype_name)
    offsets: list[int] = []
    elems: list[int] = []
    cursor = 0
    for rows in rank_rows:
        count = rows * row_elems
        offsets.append(cursor)
        elems.append(count)
        cursor += count
    return _CollectiveGeometry(
        group=group,
        rank=rank,
        full_shape=full_shape,
        rank_rows=rank_rows,
        row_elems=row_elems,
        offsets=offsets,
        elems=elems,
        chunk_elems=chunk_elems,
        dtype_name=dtype_name,
    )
