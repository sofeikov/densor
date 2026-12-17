"""Public controller-side helpers for direct worker-to-worker P2P collectives."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from .enums import MemoryTier, P2PCollectiveOp, RpcCommand
from .p2p import ControllerP2P, chunk_elems_for

if TYPE_CHECKING:
    from .client import ClusterClient


def get_controller(cluster_or_controller: ClusterClient | ControllerP2P) -> ControllerP2P:
    """Return or lazily configure a :class:`ControllerP2P` for a cluster client.

    Args:
        cluster_or_controller: A :class:`ControllerP2P` or :class:`ClusterClient`.

    Returns:
        Ready controller-side P2P scheduler.

    Raises:
        RuntimeError: If a cluster cannot be configured for P2P jobs.
    """
    if isinstance(cluster_or_controller, ControllerP2P):
        if not cluster_or_controller.ready:
            cluster_or_controller.configure()
        return cluster_or_controller
    existing = getattr(cluster_or_controller, "_p2p_controller", None)
    if isinstance(existing, ControllerP2P) and existing.cluster is cluster_or_controller and existing.ready:
        return existing
    controller = ControllerP2P(cluster_or_controller)
    controller.configure()
    cluster_or_controller._p2p_controller = controller
    return controller


def _job_common(
    controller: ControllerP2P,
    req: dict[str, Any],
    timeout_s: float | None,
    chunk_bytes: int | None,
) -> dict[str, Any]:
    """Fill common job defaults and return the request dictionary.

    Args:
        controller: Active P2P controller.
        req: Job request dictionary to mutate.
        timeout_s: Optional timeout override.
        chunk_bytes: Optional chunk byte override.

    Returns:
        Updated request dictionary.
    """
    req.setdefault("epoch", controller.epoch)
    req.setdefault("topology_id", controller.topology_id)
    req.setdefault("chunk_bytes", int(chunk_bytes) if chunk_bytes is not None else controller.chunk_bytes)
    req.setdefault("timeout_s", float(timeout_s) if timeout_s is not None else controller.timeout_s)
    return req


def _tier_value(tier: MemoryTier | str | None) -> str | None:
    """Normalize an optional memory tier hint to its canonical string value.

    Args:
        tier: Optional :class:`MemoryTier` or tier name string.

    Returns:
        Canonical tier string or ``None``.
    """
    if tier is None:
        return None
    return tier.value if isinstance(tier, MemoryTier) else str(tier)


def _launch_async_jobs(
    controller: ControllerP2P,
    jobs: list[tuple[int, dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Launch async P2P jobs without blocking for completion.

    Args:
        controller: Active P2P controller.
        jobs: List of ``(worker_idx, req_dict)`` pairs.

    Returns:
        List of launch acknowledgement responses in input order.
    """
    items: list[tuple[int, dict[str, Any], bytes]] = []
    for worker_idx, raw_req in jobs:
        req = dict(raw_req)
        req["async"] = True
        items.append((int(worker_idx), req, b""))
    results = controller.cluster.call_rpc(items, op_name="densor::p2p_launch")
    return [resp for resp, _payload in results]


def all_gather(
    cluster_or_controller: ClusterClient | ControllerP2P,
    *,
    group: list[int],
    in_ids: dict[int, int | None],
    out_ids: dict[int, int],
    full_shape: list[int],
    rank_rows: list[int],
    dtype: str,
    out_dtype: str | None = None,
    in_views: dict[int, dict[str, Any] | None] | None = None,
    out_shape: list[int] | None = None,
    session_id: str = "",
    owner_pid: int | None = None,
    chunk_bytes: int | None = None,
    timeout_s: float | None = None,
    tier: MemoryTier | str | None = None,
) -> list[dict[str, Any]]:
    """Run a ring ALL_GATHER across workers.

    Args:
        cluster_or_controller: ClusterClient or configured P2P controller.
        group: Ordered list of worker indices defining ring ranks.
        in_ids: Mapping from worker index to local input shard ID (or ``None`` for zero-row ranks).
        out_ids: Mapping from worker index to destination full-shape shard ID.
        full_shape: Logical full tensor shape.
        rank_rows: Per-rank dim-0 row counts aligned with ``group``.
        dtype: Source dtype name.
        out_dtype: Optional destination dtype name (defaults to ``dtype``).
        in_views: Optional mapping from worker index to shard-local input view descriptor.
        out_shape: Optional destination shape override (defaults to ``full_shape``).
        session_id: Optional session lease identifier for allocated destination shards.
        owner_pid: Optional owner OS PID.
        chunk_bytes: Optional streaming chunk size override.
        timeout_s: Optional per-chunk timeout override.
        tier: Optional destination memory tier hint.

    Returns:
        Per-worker result dictionaries in ``group`` order.
    """
    controller = get_controller(cluster_or_controller)
    jobs: list[tuple[int, dict[str, Any]]] = []
    views = in_views or {}
    tier_val = _tier_value(tier)
    for rank, worker_idx in enumerate(group):
        req: dict[str, Any] = {
            "cmd": RpcCommand.ALL_GATHER,
            "group": list(group),
            "full_shape": list(full_shape),
            "rank_rows": list(rank_rows),
            "dtype": dtype,
            "in_id": in_ids.get(worker_idx) if rank_rows[rank] > 0 else None,
            "in_view": views.get(worker_idx),
            "out_id": out_ids[worker_idx],
            "out_shape": list(out_shape if out_shape is not None else full_shape),
            "out_dtype": out_dtype or dtype,
            "session_id": session_id,
            "owner_pid": owner_pid if owner_pid is not None else os.getpid(),
        }
        if tier_val is not None:
            req["tier"] = tier_val
        jobs.append((int(worker_idx), _job_common(controller, req, timeout_s, chunk_bytes)))
    return controller.dispatch_jobs(jobs)


def all_reduce(
    cluster_or_controller: ClusterClient | ControllerP2P,
    *,
    group: list[int],
    in_ids: dict[int, int],
    out_ids: dict[int, int],
    full_shape: list[int],
    rank_rows: list[int],
    dtype: str,
    out_dtype: str | None = None,
    op: P2PCollectiveOp | str = P2PCollectiveOp.SUM,
    scale: float | None = None,
    in_views: dict[int, dict[str, Any] | None] | None = None,
    out_shape: list[int] | None = None,
    session_id: str = "",
    owner_pid: int | None = None,
    chunk_bytes: int | None = None,
    timeout_s: float | None = None,
    tier: MemoryTier | str | None = None,
) -> list[dict[str, Any]]:
    """Run a ring ALL_REDUCE over full-shape partial tensors on each worker.

    Args:
        cluster_or_controller: ClusterClient or configured P2P controller.
        group: Ordered worker indices defining ring ranks.
        in_ids: Mapping from worker index to full-shape partial input shard ID.
        out_ids: Mapping from worker index to full-shape output shard ID.
        full_shape: Logical full tensor shape.
        rank_rows: Per-rank dim-0 row counts aligned with ``group``.
        dtype: Source/compute dtype name.
        out_dtype: Optional output dtype name (defaults to ``dtype``).
        op: Reduction operation (``sum`` or ``mean``).
        scale: Optional explicit post-sum scale factor overriding mean scaling.
        in_views: Optional input view descriptors keyed by worker index.
        out_shape: Optional output shape override.
        session_id: Optional session lease identifier.
        owner_pid: Optional owner OS PID.
        chunk_bytes: Optional streaming chunk size override.
        timeout_s: Optional per-chunk timeout override.
        tier: Optional destination memory tier hint.

    Returns:
        Per-worker result dictionaries in ``group`` order.
    """
    controller = get_controller(cluster_or_controller)
    views = in_views or {}
    tier_val = _tier_value(tier)
    jobs: list[tuple[int, dict[str, Any]]] = []
    for worker_idx in group:
        req: dict[str, Any] = {
            "cmd": RpcCommand.ALL_REDUCE,
            "group": list(group),
            "full_shape": list(full_shape),
            "rank_rows": list(rank_rows),
            "dtype": dtype,
            "op": op.value if isinstance(op, P2PCollectiveOp) else str(op),
            "in_id": in_ids[worker_idx],
            "in_view": views.get(worker_idx),
            "out_id": out_ids[worker_idx],
            "out_shape": list(out_shape if out_shape is not None else full_shape),
            "out_dtype": out_dtype or dtype,
            "session_id": session_id,
            "owner_pid": owner_pid if owner_pid is not None else os.getpid(),
        }
        if scale is not None:
            req["scale"] = float(scale)
        if tier_val is not None:
            req["tier"] = tier_val
        jobs.append((int(worker_idx), _job_common(controller, req, timeout_s, chunk_bytes)))
    return controller.dispatch_jobs(jobs)


def reduce_scatter(
    cluster_or_controller: ClusterClient | ControllerP2P,
    *,
    group: list[int],
    in_ids: dict[int, int],
    out_ids: dict[int, int | None],
    full_shape: list[int],
    rank_rows: list[int],
    dtype: str,
    out_dtype: str | None = None,
    op: P2PCollectiveOp | str = P2PCollectiveOp.SUM,
    scale: float | None = None,
    in_views: dict[int, dict[str, Any] | None] | None = None,
    out_shapes: dict[int, list[int]] | None = None,
    out_views: dict[int, dict[str, Any] | None] | None = None,
    session_id: str = "",
    owner_pid: int | None = None,
    chunk_bytes: int | None = None,
    timeout_s: float | None = None,
    tier: MemoryTier | str | None = None,
) -> list[dict[str, Any]]:
    """Run a ring REDUCE_SCATTER over full-shape partial tensors on each worker.

    Args:
        cluster_or_controller: ClusterClient or configured P2P controller.
        group: Ordered worker indices defining ring ranks.
        in_ids: Mapping from worker index to full-shape partial input shard ID.
        out_ids: Mapping from worker index to row-slice output shard ID (or ``None`` for zero-row ranks).
        full_shape: Logical full input shape.
        rank_rows: Per-rank dim-0 row counts aligned with ``group``.
        dtype: Source/compute dtype name.
        out_dtype: Optional output dtype name.
        op: Reduction operation (``sum`` or ``mean``).
        scale: Optional explicit post-sum scale factor.
        in_views: Optional input view descriptors keyed by worker index.
        out_shapes: Optional per-worker output shard shapes.
        out_views: Optional destination view descriptors keyed by worker index.
        session_id: Optional session lease identifier.
        owner_pid: Optional owner OS PID.
        chunk_bytes: Optional streaming chunk size override.
        timeout_s: Optional per-chunk timeout override.
        tier: Optional destination memory tier hint.

    Returns:
        Per-worker result dictionaries in ``group`` order.
    """
    controller = get_controller(cluster_or_controller)
    in_views_map = in_views or {}
    out_views_map = out_views or {}
    shapes_map = out_shapes or {}
    tier_val = _tier_value(tier)
    jobs: list[tuple[int, dict[str, Any]]] = []
    for worker_idx in group:
        req: dict[str, Any] = {
            "cmd": RpcCommand.REDUCE_SCATTER,
            "group": list(group),
            "full_shape": list(full_shape),
            "rank_rows": list(rank_rows),
            "dtype": dtype,
            "op": op.value if isinstance(op, P2PCollectiveOp) else str(op),
            "in_id": in_ids[worker_idx],
            "in_view": in_views_map.get(worker_idx),
            "out_id": out_ids.get(worker_idx),
            "out_view": out_views_map.get(worker_idx),
            "out_dtype": out_dtype or dtype,
            "session_id": session_id,
            "owner_pid": owner_pid if owner_pid is not None else os.getpid(),
        }
        if worker_idx in shapes_map:
            req["out_shape"] = list(shapes_map[worker_idx])
        if scale is not None:
            req["scale"] = float(scale)
        if tier_val is not None:
            req["tier"] = tier_val
        jobs.append((int(worker_idx), _job_common(controller, req, timeout_s, chunk_bytes)))
    return controller.dispatch_jobs(jobs)


def send_shard(
    cluster_or_controller: ClusterClient | ControllerP2P,
    *,
    src_worker: int,
    src_id: int,
    dst_worker: int | None,
    dst_id: int | None = None,
    elem_count: int,
    src_elem_start: int = 0,
    dst_elem_start: int = 0,
    chunk_elems: int | None = None,
    chunk_bytes: int | None = None,
    dtype: str = "float32",
    out_dtype: str | None = None,
    dst_shape: list[int] | None = None,
    src_view: dict[str, Any] | None = None,
    out_view: dict[str, Any] | None = None,
    session_id: str = "",
    owner_pid: int | None = None,
    storage_id: int | None = None,
    timeout_s: float | None = None,
    tier: MemoryTier | str | None = None,
    job_id: str | None = None,
    launch_only: bool = False,
) -> list[dict[str, Any]]:
    """Transfer a flat slice from one worker shard to a peer shard (or local shard).

    When ``dst_worker`` is remote and ``dst_id`` is ``None``, only the sender's
    ``SEND_SHARD`` job is launched using ``job_id`` so it can be paired with an
    explicit :func:`recv_shard` call sharing the same ``job_id``.

    Args:
        cluster_or_controller: ClusterClient or configured P2P controller.
        src_worker: Source worker index.
        src_id: Source shard ID.
        dst_worker: Destination worker index, or ``None``/same as source for local copy.
        dst_id: Destination shard ID (omit for sender-only remote ``SEND_SHARD``).
        elem_count: Number of elements to transfer.
        src_elem_start: Flat element start offset in the source shard.
        dst_elem_start: Flat element start offset in the destination shard.
        chunk_elems: Optional explicit elements per streamed chunk.
        chunk_bytes: Optional chunk byte size override.
        dtype: Source dtype name.
        out_dtype: Destination dtype name (defaults to ``dtype``).
        dst_shape: Destination shard shape (used when allocating the destination).
        src_view: Optional source shard-local view descriptor.
        out_view: Optional destination view descriptor.
        session_id: Optional session lease identifier.
        owner_pid: Optional owner OS PID.
        storage_id: Optional destination storage ID metadata.
        timeout_s: Optional per-chunk timeout override.
        tier: Optional destination memory tier hint.
        job_id: Optional explicit P2P job ID shared with a paired :func:`recv_shard`.
        launch_only: When ``True``, launch asynchronously and return launch acks immediately.

    Returns:
        Result dictionaries (or launch acks when ``launch_only=True``).

    Raises:
        ValueError: If local copy is missing ``dst_id`` or sender-only remote send lacks ``job_id``.
    """
    controller = get_controller(cluster_or_controller)
    chunk_bytes_val = int(chunk_bytes) if chunk_bytes is not None else int(controller.chunk_bytes)
    resolved_chunk_elems = (
        max(1, int(chunk_elems)) if chunk_elems is not None else chunk_elems_for(chunk_bytes_val, dtype)
    )
    owner = owner_pid if owner_pid is not None else os.getpid()
    tier_val = _tier_value(tier)
    meta: dict[str, Any] = {
        "session_id": session_id,
        "owner_pid": owner,
        "storage_id": storage_id,
    }
    if tier_val is not None:
        meta["tier"] = tier_val

    local = dst_worker is None or int(dst_worker) == int(src_worker)
    if local:
        if dst_id is None:
            raise ValueError("Local send_shard requires dst_id")
        resolved_job_id = str(job_id) if job_id else controller.new_job_id("send")
        req: dict[str, Any] = {
            **meta,
            "cmd": RpcCommand.SEND_SHARD,
            "job_id": resolved_job_id,
            "peer_id": None,
            "src_id": int(src_id),
            "src_view": src_view,
            "src_elem_start": int(src_elem_start),
            "out_id": int(dst_id),
            "out_view": out_view,
            "dest_elem_start": int(dst_elem_start),
            "elem_count": int(elem_count),
            "chunk_elems": resolved_chunk_elems,
            "dtype": dtype,
            "out_dtype": out_dtype or dtype,
        }
        if dst_shape is not None:
            req["out_shape"] = list(dst_shape)
        _job_common(controller, req, timeout_s, chunk_bytes_val)
        if launch_only:
            return _launch_async_jobs(controller, [(int(src_worker), req)])
        return controller.dispatch_jobs([(int(src_worker), req)])

    assert dst_worker is not None
    if dst_id is None:
        if not job_id:
            raise ValueError("Remote send_shard without dst_id requires an explicit job_id to pair with recv_shard")
        send_only_req: dict[str, Any] = {
            "cmd": RpcCommand.SEND_SHARD,
            "job_id": str(job_id),
            "peer_id": int(dst_worker),
            "src_id": int(src_id),
            "src_view": src_view,
            "src_elem_start": int(src_elem_start),
            "elem_count": int(elem_count),
            "chunk_elems": resolved_chunk_elems,
            "dtype": dtype,
        }
        _job_common(controller, send_only_req, timeout_s, chunk_bytes_val)
        if launch_only:
            return _launch_async_jobs(controller, [(int(src_worker), send_only_req)])
        return controller.dispatch_jobs([(int(src_worker), send_only_req)])

    resolved_job_id = str(job_id) if job_id else controller.new_job_id("send")
    send_req: dict[str, Any] = {
        "cmd": RpcCommand.SEND_SHARD,
        "job_id": resolved_job_id,
        "peer_id": int(dst_worker),
        "src_id": int(src_id),
        "src_view": src_view,
        "src_elem_start": int(src_elem_start),
        "elem_count": int(elem_count),
        "chunk_elems": resolved_chunk_elems,
        "dtype": dtype,
    }
    recv_req: dict[str, Any] = {
        **meta,
        "cmd": RpcCommand.RECV_SHARD,
        "job_id": resolved_job_id,
        "peer_id": int(src_worker),
        "out_id": int(dst_id),
        "out_view": out_view,
        "dest_elem_start": int(dst_elem_start),
        "elem_count": int(elem_count),
        "chunk_elems": resolved_chunk_elems,
        "dtype": dtype,
        "out_dtype": out_dtype or dtype,
    }
    if dst_shape is not None:
        recv_req["out_shape"] = list(dst_shape)
    _job_common(controller, send_req, timeout_s, chunk_bytes_val)
    _job_common(controller, recv_req, timeout_s, chunk_bytes_val)
    paired_jobs = [(int(src_worker), send_req), (int(dst_worker), recv_req)]
    if launch_only:
        return _launch_async_jobs(controller, paired_jobs)
    return controller.dispatch_jobs(paired_jobs)


def recv_shard(
    cluster_or_controller: ClusterClient | ControllerP2P,
    *,
    peer_worker: int,
    dst_worker: int,
    dst_id: int,
    elem_count: int,
    dst_elem_start: int = 0,
    chunk_elems: int | None = None,
    chunk_bytes: int | None = None,
    dtype: str = "float32",
    out_dtype: str | None = None,
    dst_shape: list[int] | None = None,
    out_view: dict[str, Any] | None = None,
    session_id: str = "",
    owner_pid: int | None = None,
    timeout_s: float | None = None,
    tier: MemoryTier | str | None = None,
    job_id: str | None = None,
    launch_only: bool = False,
) -> list[dict[str, Any]]:
    """Receive a flat slice from a peer shard into a destination shard.

    Args:
        cluster_or_controller: ClusterClient or configured P2P controller.
        peer_worker: Source peer worker index.
        dst_worker: Destination worker index.
        dst_id: Destination shard ID.
        elem_count: Number of elements expected.
        dst_elem_start: Flat element start offset in the destination shard.
        chunk_elems: Elements per streamed chunk.
        chunk_bytes: Optional chunk byte size override.
        dtype: Source dtype name.
        out_dtype: Destination dtype name (defaults to ``dtype``).
        dst_shape: Destination shard shape.
        out_view: Optional destination view descriptor.
        session_id: Optional session lease identifier.
        owner_pid: Optional owner OS PID.
        timeout_s: Optional per-chunk timeout override.
        tier: Optional destination memory tier hint.
        job_id: Explicit P2P job ID shared with the sender's :func:`send_shard`.
        launch_only: When ``True``, launch asynchronously and return launch ack immediately.

    Returns:
        Result dictionaries (or launch ack when ``launch_only=True``).
    """
    controller = get_controller(cluster_or_controller)
    chunk_bytes_val = int(chunk_bytes) if chunk_bytes is not None else int(controller.chunk_bytes)
    resolved_chunk_elems = (
        max(1, int(chunk_elems)) if chunk_elems is not None else chunk_elems_for(chunk_bytes_val, dtype)
    )
    tier_val = _tier_value(tier)
    resolved_job_id = str(job_id) if job_id else controller.new_job_id("recv")
    req: dict[str, Any] = {
        "cmd": RpcCommand.RECV_SHARD,
        "job_id": resolved_job_id,
        "peer_id": int(peer_worker),
        "out_id": int(dst_id),
        "out_view": out_view,
        "dest_elem_start": int(dst_elem_start),
        "elem_count": int(elem_count),
        "chunk_elems": resolved_chunk_elems,
        "dtype": dtype,
        "out_dtype": out_dtype or dtype,
        "session_id": session_id,
        "owner_pid": owner_pid if owner_pid is not None else os.getpid(),
    }
    if dst_shape is not None:
        req["out_shape"] = list(dst_shape)
    if tier_val is not None:
        req["tier"] = tier_val
    _job_common(controller, req, timeout_s, chunk_bytes_val)
    if launch_only:
        return _launch_async_jobs(controller, [(int(dst_worker), req)])
    return controller.dispatch_jobs([(int(dst_worker), req)])


def transfer_shard(
    cluster_or_controller: ClusterClient | ControllerP2P,
    *,
    src_worker: int,
    src_id: int,
    dst_worker: int,
    dst_id: int,
    elem_count: int,
    src_elem_start: int = 0,
    dst_elem_start: int = 0,
    chunk_elems: int | None = None,
    chunk_bytes: int | None = None,
    dtype: str = "float32",
    out_dtype: str | None = None,
    dst_shape: list[int] | None = None,
    src_view: dict[str, Any] | None = None,
    out_view: dict[str, Any] | None = None,
    session_id: str = "",
    owner_pid: int | None = None,
    storage_id: int | None = None,
    timeout_s: float | None = None,
    tier: MemoryTier | str | None = None,
    job_id: str | None = None,
) -> list[dict[str, Any]]:
    """Pair ``SEND_SHARD`` and ``RECV_SHARD`` to move a shard slice between workers.

    Args:
        cluster_or_controller: ClusterClient or configured P2P controller.
        src_worker: Source worker index.
        src_id: Source shard ID.
        dst_worker: Destination worker index.
        dst_id: Destination shard ID.
        elem_count: Number of elements to transfer.
        src_elem_start: Source flat element start offset.
        dst_elem_start: Destination flat element start offset.
        chunk_elems: Optional explicit elements per streamed chunk.
        chunk_bytes: Optional chunk byte size override.
        dtype: Source dtype name.
        out_dtype: Destination dtype name.
        dst_shape: Destination shard shape.
        src_view: Optional source shard-local view descriptor.
        out_view: Optional destination shard-local view descriptor.
        session_id: Optional session lease identifier.
        owner_pid: Optional owner OS PID.
        storage_id: Optional destination storage ID metadata.
        timeout_s: Optional per-chunk timeout override.
        tier: Optional destination memory tier hint.
        job_id: Optional explicit P2P job ID.

    Returns:
        Result dictionaries for the paired transfer job(s).
    """
    return send_shard(
        cluster_or_controller,
        src_worker=src_worker,
        src_id=src_id,
        dst_worker=dst_worker,
        dst_id=dst_id,
        elem_count=elem_count,
        src_elem_start=src_elem_start,
        dst_elem_start=dst_elem_start,
        chunk_elems=chunk_elems,
        chunk_bytes=chunk_bytes,
        dtype=dtype,
        out_dtype=out_dtype,
        dst_shape=dst_shape,
        src_view=src_view,
        out_view=out_view,
        session_id=session_id,
        owner_pid=owner_pid,
        storage_id=storage_id,
        timeout_s=timeout_s,
        tier=tier,
        job_id=job_id,
    )


def reshard_shard(
    cluster_or_controller: ClusterClient | ControllerP2P,
    *,
    src_worker: int,
    src_id: int,
    dst_worker: int,
    dst_id: int,
    elem_count: int,
    dst_shape: list[int],
    src_elem_start: int = 0,
    dst_elem_start: int = 0,
    dtype: str = "float32",
    out_dtype: str | None = None,
    chunk_bytes: int | None = None,
    src_view: dict[str, Any] | None = None,
    session_id: str = "",
    owner_pid: int | None = None,
    storage_id: int | None = None,
    timeout_s: float | None = None,
    tier: MemoryTier | str | None = None,
) -> list[dict[str, Any]]:
    """Reshard a flat shard slice directly between two workers.

    Args:
        cluster_or_controller: ClusterClient or configured P2P controller.
        src_worker: Source worker index.
        src_id: Source shard ID.
        dst_worker: Destination worker index.
        dst_id: Destination shard ID.
        elem_count: Number of elements to transfer.
        dst_shape: Destination shard shape.
        src_elem_start: Source flat element start offset.
        dst_elem_start: Destination flat element start offset.
        dtype: Source dtype name.
        out_dtype: Destination dtype name.
        chunk_bytes: Optional chunk byte size override.
        src_view: Optional source view descriptor.
        session_id: Optional session lease identifier.
        owner_pid: Optional owner OS PID.
        storage_id: Optional destination storage ID metadata.
        timeout_s: Optional per-chunk timeout override.
        tier: Optional destination memory tier hint.

    Returns:
        Result dictionaries for the transfer job(s).
    """
    return send_shard(
        cluster_or_controller,
        src_worker=src_worker,
        src_id=src_id,
        dst_worker=dst_worker,
        dst_id=dst_id,
        elem_count=elem_count,
        src_elem_start=src_elem_start,
        dst_elem_start=dst_elem_start,
        chunk_bytes=chunk_bytes,
        dtype=dtype,
        out_dtype=out_dtype,
        dst_shape=dst_shape,
        src_view=src_view,
        session_id=session_id,
        owner_pid=owner_pid,
        storage_id=storage_id,
        timeout_s=timeout_s,
        tier=tier,
    )


__all__ = [
    "ControllerP2P",
    "all_gather",
    "all_reduce",
    "get_controller",
    "recv_shard",
    "reduce_scatter",
    "reshard_shard",
    "send_shard",
    "transfer_shard",
]
