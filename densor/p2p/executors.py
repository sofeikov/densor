"""Worker-side collective and point-to-point shard transfer executors."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any

import torch

from .. import protocol
from ..enums import Backend, P2PCollectiveOp, PeerFrameKind, RpcCommand
from .config import _CollectiveGeometry, build_geometry, chunk_elems_for

if TYPE_CHECKING:
    from ..worker import DensorWorker
    from .jobs import P2PJob
    from .links import PeerTable


def _parallel_send_worker(
    table: PeerTable,
    job: P2PJob,
    send_fn: Callable[[], None],
    send_errors: list[BaseException],
) -> None:
    """Execute ``send_fn`` on a helper thread and abort the job on failure.

    Args:
        table: Worker peer table.
        job: Owning job state.
        send_fn: Zero-argument send callable.
        send_errors: Shared single-producer error list.
    """
    try:
        send_fn()
    except BaseException as exc:  # pragma: no cover - defensive propagation
        send_errors.append(exc)
        msg = f"P2P send failed: {type(exc).__name__}: {exc}"
        job.abort(msg)
        table.abort_job(job.job_id, msg)


def _run_parallel_send_recv(
    table: PeerTable,
    job: P2PJob,
    send_fn: Callable[[], None],
    recv_fn: Callable[[], None],
) -> None:
    """Run one send and one receive concurrently to avoid full-duplex ring deadlock.

    Args:
        table: Worker peer table.
        job: Owning job state.
        send_fn: Zero-argument callable performing the send stream.
        recv_fn: Zero-argument callable performing the receive stream.

    Raises:
        RuntimeError: If the peer table is closed.
        TimeoutError: If the send thread does not terminate within timeout.
        BaseException: First send or receive error.
    """
    send_errors: list[BaseException] = []
    thread = table.start_helper(_parallel_send_worker, table, job, send_fn, send_errors)
    if thread is None:
        raise RuntimeError("P2P peer table is closed")
    recv_exc: BaseException | None = None
    try:
        recv_fn()
    except BaseException as exc:
        recv_exc = exc
        job.abort(str(exc))
    thread.join(timeout=max(1.0, table.timeout_s))
    if recv_exc is not None:
        raise recv_exc
    if send_errors:
        raise send_errors[0]
    if thread.is_alive():
        raise TimeoutError(f"P2P job {job.job_id}: send thread did not finish")


def _send_stream(
    table: PeerTable,
    job: P2PJob,
    worker: DensorWorker,
    peer_id: int,
    src_sid: int,
    src_view: dict[str, Any] | None,
    src_elem_start: int,
    elem_count: int,
    chunk_elems: int,
) -> None:
    """Stream a flat shard range to a peer as bounded chunks.

    Args:
        table: Worker peer table.
        job: Owning job state.
        worker: Owning worker.
        peer_id: Destination peer ID.
        src_sid: Source shard ID.
        src_view: Optional source view descriptor.
        src_elem_start: Flat element start offset in the source.
        elem_count: Total elements to send.
        chunk_elems: Maximum elements per frame.

    Raises:
        RuntimeError: If the job is aborted before or during streaming.
    """
    if elem_count <= 0:
        return
    offset = 0
    while offset < elem_count:
        if job.aborted is not None:
            raise RuntimeError(job.aborted)
        count = min(chunk_elems, elem_count - offset)
        chunk = worker.p2p_read_flat_cpu(src_sid, src_view, src_elem_start + offset, count)
        payload = protocol.pack_tensor_payload(chunk, copy=True)
        header = {
            "cmd": PeerFrameKind.CHUNK.value,
            "job_id": job.job_id,
            "seq": job.next_send_seq(peer_id),
            "shape": [int(count)],
            "dtype": protocol.dtype_to_name(chunk.dtype),
        }
        wire_bytes = table.send_frame(peer_id, header, payload)
        job.bytes_sent += wire_bytes
        job.chunks_sent += 1
        offset += count


def _recv_stream_to_shard(
    job: P2PJob,
    worker: DensorWorker,
    peer_id: int,
    dst_sid: int,
    dst_view: dict[str, Any] | None,
    dst_elem_start: int,
    elem_count: int,
    chunk_elems: int,
) -> None:
    """Receive a streamed range from a peer into a destination shard.

    Args:
        job: Owning job state.
        worker: Owning worker.
        peer_id: Source peer ID.
        dst_sid: Destination shard ID.
        dst_view: Optional destination view descriptor.
        dst_elem_start: Flat element start offset in the destination.
        elem_count: Total elements expected.
        chunk_elems: Maximum elements per frame.

    Raises:
        ValueError: If a received chunk element count mismatches.
    """
    if elem_count <= 0:
        return
    offset = 0
    while offset < elem_count:
        count = min(chunk_elems, elem_count - offset)
        header, payload = job.recv_frame(peer_id)
        shape = [int(d) for d in header.get("shape", [count])]
        dtype_name = str(header.get("dtype", "float32"))
        tensor = protocol.unpack_tensor(payload, shape, dtype_name)
        if int(tensor.numel()) != count:
            raise ValueError(f"Unexpected P2P chunk size {tensor.numel()} != {count}")
        worker.p2p_write_flat_cpu(dst_sid, dst_view, dst_elem_start + offset, tensor)
        offset += count


def _recv_stream_add_local(
    job: P2PJob,
    worker: DensorWorker,
    peer_id: int,
    dst_sid: int,
    dst_view: dict[str, Any] | None,
    dst_elem_start: int,
    local_sid: int,
    local_view: dict[str, Any] | None,
    local_elem_start: int,
    elem_count: int,
    chunk_elems: int,
    compute_dtype_name: str,
) -> None:
    """Receive a streamed chunk and add the local source slice into a destination slice.

    Args:
        job: Owning job state.
        worker: Owning worker.
        peer_id: Source peer ID.
        dst_sid: Destination shard ID.
        dst_view: Optional destination view descriptor.
        dst_elem_start: Destination flat element start offset.
        local_sid: Local contribution shard ID.
        local_view: Optional local contribution view descriptor.
        local_elem_start: Local contribution flat element start offset.
        elem_count: Total elements in the logical chunk.
        chunk_elems: Maximum elements per frame.
        compute_dtype_name: Dtype used for addition.

    Raises:
        ValueError: If chunk sizes mismatch or dtype addition fails.
    """
    if elem_count <= 0:
        return
    compute_dtype = protocol.name_to_dtype(compute_dtype_name)
    offset = 0
    while offset < elem_count:
        count = min(chunk_elems, elem_count - offset)
        header, payload = job.recv_frame(peer_id)
        shape = [int(d) for d in header.get("shape", [count])]
        dtype_name = str(header.get("dtype", compute_dtype_name))
        recv_tensor = protocol.unpack_tensor(payload, shape, dtype_name)
        local_tensor = worker.p2p_read_flat_cpu(local_sid, local_view, local_elem_start + offset, count)
        if int(recv_tensor.numel()) != count:
            raise ValueError(f"Unexpected P2P chunk size {recv_tensor.numel()} != {count}")
        try:
            result = recv_tensor.to(dtype=compute_dtype) + local_tensor.to(dtype=compute_dtype)
        except Exception as exc:
            raise ValueError(f"P2P reduction failed for dtype {compute_dtype_name}: {exc}") from exc
        worker.p2p_write_flat_cpu(dst_sid, dst_view, dst_elem_start + offset, result)
        offset += count


def _scale_flat_range(
    worker: DensorWorker,
    sid: int,
    view: dict[str, Any] | None,
    elem_start: int,
    elem_count: int,
    factor: float,
    chunk_elems: int,
) -> None:
    """Scale a flat shard range by ``factor`` using bounded chunks.

    Args:
        worker: Owning worker.
        sid: Shard ID.
        view: Optional shard view.
        elem_start: Flat element start offset.
        elem_count: Element count.
        factor: Multiplicative factor.
        chunk_elems: Maximum elements per chunk.
    """
    if elem_count <= 0 or factor == 1.0:
        return
    is_nan = math.isnan(factor)
    offset = 0
    while offset < elem_count:
        count = min(chunk_elems, elem_count - offset)
        chunk = worker.p2p_read_flat_cpu(sid, view, elem_start + offset, count)
        if is_nan:
            scaled = torch.full_like(chunk, float("nan"))
        elif chunk.dtype in (torch.float16, torch.bfloat16):
            scaled = (chunk.to(torch.float32) * factor).to(chunk.dtype)
        else:
            scaled = chunk * factor
        worker.p2p_write_flat_cpu(sid, view, elem_start + offset, scaled)
        offset += count


def _copy_flat_local(
    worker: DensorWorker,
    src_sid: int,
    src_view: dict[str, Any] | None,
    src_elem_start: int,
    dst_sid: int,
    dst_view: dict[str, Any] | None,
    dst_elem_start: int,
    elem_count: int,
    chunk_elems: int,
) -> None:
    """Copy a flat shard range locally using bounded chunks.

    Args:
        worker: Owning worker.
        src_sid: Source shard ID.
        src_view: Optional source view.
        src_elem_start: Source flat element start.
        dst_sid: Destination shard ID.
        dst_view: Optional destination view.
        dst_elem_start: Destination flat element start.
        elem_count: Element count.
        chunk_elems: Maximum elements per chunk.
    """
    if elem_count <= 0:
        return
    if src_sid == dst_sid and src_view == dst_view and src_elem_start == dst_elem_start:
        return
    offset = 0
    while offset < elem_count:
        count = min(chunk_elems, elem_count - offset)
        chunk = worker.p2p_read_flat_cpu(src_sid, src_view, src_elem_start + offset, count)
        worker.p2p_write_flat_cpu(dst_sid, dst_view, dst_elem_start + offset, chunk)
        offset += count


def _resolve_reduce_scale(req: dict[str, Any], n_ranks: int) -> float:
    """Validate the collective op and resolve post-reduction scaling.

    Args:
        req: Collective descriptor.
        n_ranks: Group size.

    Returns:
        Scaling factor applied to reduced chunks.

    Raises:
        ValueError: If ``req["op"]`` is not a supported :class:`P2PCollectiveOp`.
    """
    raw_op = req.get("op", P2PCollectiveOp.SUM.value)
    try:
        op = raw_op if isinstance(raw_op, P2PCollectiveOp) else P2PCollectiveOp(str(raw_op).lower())
    except ValueError as exc:
        raise ValueError(f"Unsupported P2P collective op: {raw_op!r}") from exc
    if "scale" in req and req.get("scale") is not None:
        return float(req["scale"])
    if op == P2PCollectiveOp.MEAN:
        return 1.0 / max(1, n_ranks)
    return 1.0


def _all_gather_phase(
    worker: DensorWorker,
    job: P2PJob,
    geom: _CollectiveGeometry,
    out_id: int,
    out_view: dict[str, Any] | None,
) -> None:
    """Run the shared ring all-gather steps over an already-populated local slice.

    Args:
        worker: Owning worker.
        job: Registered job state.
        geom: Normalized collective geometry.
        out_id: Full-shape output or staging shard ID.
        out_view: Optional destination view descriptor.
    """
    table = worker.peer_table
    rank = geom.rank
    n = geom.n_ranks
    next_peer = geom.group[(rank + 1) % n]
    prev_peer = geom.group[(rank - 1) % n]
    for step in range(n - 1):
        p_send = (rank - step) % n
        p_recv = (rank - step - 1) % n
        send_fn = partial(
            _send_stream,
            table,
            job,
            worker,
            next_peer,
            out_id,
            out_view,
            geom.offsets[p_send],
            geom.elems[p_send],
            geom.chunk_elems,
        )
        recv_fn = partial(
            _recv_stream_to_shard,
            job,
            worker,
            prev_peer,
            out_id,
            out_view,
            geom.offsets[p_recv],
            geom.elems[p_recv],
            geom.chunk_elems,
        )
        _run_parallel_send_recv(table, job, send_fn, recv_fn)


def _reduce_scatter_phase(
    worker: DensorWorker,
    job: P2PJob,
    geom: _CollectiveGeometry,
    scratch_sid: int,
    in_id: int,
    in_view: dict[str, Any] | None,
    *,
    compute_dtype_name: str,
    scratch_view: dict[str, Any] | None = None,
) -> None:
    """Run the ring reduce-scatter phase into ``scratch_sid`` slices.

    Args:
        worker: Owning worker.
        job: Owning job state.
        geom: Collective geometry.
        scratch_sid: Full-shape scratch shard ID.
        in_id: Local full partial input shard ID.
        in_view: Optional input view descriptor.
        compute_dtype_name: Accumulation dtype name.
        scratch_view: Optional scratch view descriptor.
    """
    table = worker.peer_table
    rank = geom.rank
    n = geom.n_ranks
    next_peer = geom.group[(rank + 1) % n]
    prev_peer = geom.group[(rank - 1) % n]
    active_p: int | None = None
    for step in range(n - 1):
        p_recv = (rank - step - 2) % n
        r_start = geom.offsets[p_recv]
        r_count = geom.elems[p_recv]
        if active_p is None:
            p_send = (rank - 1) % n
            send_sid = in_id
            send_view = in_view
        else:
            p_send = active_p
            send_sid = scratch_sid
            send_view = scratch_view
        send_fn = partial(
            _send_stream,
            table,
            job,
            worker,
            next_peer,
            send_sid,
            send_view,
            geom.offsets[p_send],
            geom.elems[p_send],
            geom.chunk_elems,
        )
        recv_fn = partial(
            _recv_stream_add_local,
            job,
            worker,
            prev_peer,
            scratch_sid,
            scratch_view,
            r_start,
            in_id,
            in_view,
            geom.offsets[p_recv],
            r_count,
            geom.chunk_elems,
            compute_dtype_name,
        )
        _run_parallel_send_recv(table, job, send_fn, recv_fn)
        active_p = p_recv


def _execute_all_gather(worker: DensorWorker, req: dict[str, Any], job: P2PJob) -> dict[str, Any]:
    """Execute a ring ALL_GATHER over row-sharded local inputs into replicated outputs.

    Args:
        worker: Owning worker.
        req: Collective descriptor.
        job: Registered job state.

    Returns:
        Job result metadata dictionary.

    Raises:
        ValueError: If required fields are missing.
    """
    geom = build_geometry(worker, req)
    out_id_any = req.get("out_id")
    out_shape = tuple(int(d) for d in req.get("out_shape", geom.full_shape))
    out_dtype = str(req.get("out_dtype", geom.dtype_name))
    out_view = req.get("out_view")
    if geom.n_ranks == 1:
        if out_id_any is not None:
            worker.p2p_ensure_out_shard(req, int(out_id_any), out_shape, out_dtype)
            if req.get("in_id") is not None:
                _copy_flat_local(
                    worker,
                    int(req["in_id"]),
                    req.get("in_view"),
                    0,
                    int(out_id_any),
                    out_view,
                    0,
                    geom.elems[0],
                    geom.chunk_elems,
                )
        return {"ok": True, "job_id": job.job_id, "rank": 0, "bytes_sent": 0, "bytes_received": 0, "chunks": 0}
    if out_id_any is None:
        raise ValueError("ALL_GATHER requires out_id")
    out_id = int(out_id_any)
    worker.p2p_ensure_out_shard(req, out_id, out_shape, out_dtype)
    rank = geom.rank
    own_rows = geom.rank_rows[rank]
    in_id = req.get("in_id")
    in_view = req.get("in_view")
    if own_rows > 0:
        if in_id is None:
            raise ValueError(f"Rank {rank} has {own_rows} rows but ALL_GATHER in_id is missing")
        _copy_flat_local(
            worker,
            int(in_id),
            in_view,
            0,
            out_id,
            out_view,
            geom.offsets[rank],
            geom.elems[rank],
            geom.chunk_elems,
        )
    _all_gather_phase(worker, job, geom, out_id, out_view)
    return {
        "ok": True,
        "job_id": job.job_id,
        "rank": rank,
        "bytes_sent": job.bytes_sent,
        "bytes_received": job.bytes_received,
        "chunks": job.chunks_sent,
    }


def _execute_reduce_scatter(
    worker: DensorWorker,
    req: dict[str, Any],
    job: P2PJob,
    geom: _CollectiveGeometry,
) -> dict[str, Any]:
    """Execute REDUCE_SCATTER for partial-input mode and commit rank slices atomically.

    Args:
        worker: Owning worker.
        req: Collective descriptor.
        job: Owning job state.
        geom: Collective geometry.

    Returns:
        Job result metadata dictionary.

    Raises:
        ValueError: If ``in_id`` is missing or the op is unsupported.
    """
    if "in_id" not in req or req.get("in_id") is None:
        raise ValueError("REDUCE_SCATTER requires in_id")
    in_id = int(req["in_id"])
    in_view = req.get("in_view")
    rank = geom.rank
    n = geom.n_ranks
    scale = _resolve_reduce_scale(req, n)
    out_id_any = req.get("out_id")
    out_dtype = str(req.get("out_dtype", geom.dtype_name))
    out_view = req.get("out_view")
    rank_rows = geom.rank_rows[rank]
    if "out_shape" in req and req.get("out_shape") is not None:
        rank_shape = tuple(int(d) for d in req["out_shape"])
    elif len(geom.full_shape) == 0:
        rank_shape = ()
    else:
        rank_shape = (rank_rows, *geom.full_shape[1:])

    if out_id_any is not None:
        worker.p2p_validate_out_shard(req, int(out_id_any), rank_shape, out_dtype)

    if n == 1:
        if out_id_any is not None:
            out_id = int(out_id_any)
            worker.p2p_ensure_out_shard(req, out_id, rank_shape, out_dtype)
            _copy_flat_local(worker, in_id, in_view, 0, out_id, out_view, 0, geom.elems[0], geom.chunk_elems)
            if scale != 1.0:
                _scale_flat_range(worker, out_id, out_view, 0, geom.elems[0], scale, geom.chunk_elems)
        return {"ok": True, "job_id": job.job_id, "rank": 0, "bytes_sent": 0, "bytes_received": 0, "chunks": 0}

    accum_dtype_name = "float32" if geom.dtype_name in ("float16", "bfloat16") else geom.dtype_name
    scratch_shape = geom.full_shape if geom.full_shape else ()
    with worker.lock:
        scratch_sid = worker.p2p_alloc_scratch_locked(scratch_shape, accum_dtype_name, req)
    try:
        _reduce_scatter_phase(
            worker,
            job,
            geom,
            scratch_sid,
            in_id,
            in_view,
            compute_dtype_name=accum_dtype_name,
        )
        final_start = geom.offsets[rank]
        final_count = geom.elems[rank]
        if scale != 1.0:
            _scale_flat_range(worker, scratch_sid, None, final_start, final_count, scale, geom.chunk_elems)
        if out_id_any is not None:
            out_id = int(out_id_any)
            worker.p2p_ensure_out_shard(req, out_id, rank_shape, out_dtype)
            _copy_flat_local(
                worker,
                scratch_sid,
                None,
                final_start,
                out_id,
                out_view,
                0,
                final_count,
                geom.chunk_elems,
            )
    finally:
        with worker.lock:
            worker.p2p_free_scratch_locked(scratch_sid)
    return {
        "ok": True,
        "job_id": job.job_id,
        "rank": rank,
        "bytes_sent": job.bytes_sent,
        "bytes_received": job.bytes_received,
        "chunks": job.chunks_sent,
    }


def _execute_all_reduce(
    worker: DensorWorker,
    req: dict[str, Any],
    job: P2PJob,
    geom: _CollectiveGeometry,
) -> dict[str, Any]:
    """Execute ring ALL_REDUCE in scratch storage and commit atomically to ``out_id``.

    Args:
        worker: Owning worker.
        req: Collective descriptor.
        job: Owning job state.
        geom: Collective geometry.

    Returns:
        Job result metadata dictionary.

    Raises:
        ValueError: If required fields are missing or the op is unsupported.
    """
    if "in_id" not in req or req.get("in_id") is None:
        raise ValueError("ALL_REDUCE requires in_id")
    in_id = int(req["in_id"])
    in_view = req.get("in_view")
    out_any = req.get("out_id")
    if out_any is None:
        raise ValueError("ALL_REDUCE requires out_id")
    out_id = int(out_any)
    out_shape = tuple(int(d) for d in req.get("out_shape", geom.full_shape))
    out_dtype = str(req.get("out_dtype", geom.dtype_name))
    out_view = req.get("out_view")
    rank = geom.rank
    n = geom.n_ranks
    scale = _resolve_reduce_scale(req, n)

    worker.p2p_validate_out_shard(req, out_id, out_shape, out_dtype)

    if n == 1:
        worker.p2p_ensure_out_shard(req, out_id, out_shape, out_dtype)
        _copy_flat_local(worker, in_id, in_view, 0, out_id, out_view, 0, geom.elems[0], geom.chunk_elems)
        if scale != 1.0:
            _scale_flat_range(worker, out_id, out_view, 0, geom.elems[0], scale, geom.chunk_elems)
        return {"ok": True, "job_id": job.job_id, "rank": 0, "bytes_sent": 0, "bytes_received": 0, "chunks": 0}

    accum_dtype_name = "float32" if geom.dtype_name in ("float16", "bfloat16") else geom.dtype_name
    scratch_shape = geom.full_shape if geom.full_shape else ()
    total_elems = sum(geom.elems)
    with worker.lock:
        scratch_sid = worker.p2p_alloc_scratch_locked(scratch_shape, accum_dtype_name, req)
    try:
        _reduce_scatter_phase(
            worker,
            job,
            geom,
            scratch_sid,
            in_id,
            in_view,
            compute_dtype_name=accum_dtype_name,
        )
        final_start = geom.offsets[rank]
        final_count = geom.elems[rank]
        if scale != 1.0:
            _scale_flat_range(worker, scratch_sid, None, final_start, final_count, scale, geom.chunk_elems)
        _all_gather_phase(worker, job, geom, scratch_sid, None)
        worker.p2p_ensure_out_shard(req, out_id, out_shape, out_dtype)
        _copy_flat_local(
            worker,
            scratch_sid,
            None,
            0,
            out_id,
            out_view,
            0,
            total_elems,
            geom.chunk_elems,
        )
    finally:
        with worker.lock:
            worker.p2p_free_scratch_locked(scratch_sid)
    return {
        "ok": True,
        "job_id": job.job_id,
        "rank": rank,
        "bytes_sent": job.bytes_sent,
        "bytes_received": job.bytes_received,
        "chunks": job.chunks_sent,
    }


def _execute_send_shard(worker: DensorWorker, req: dict[str, Any], job: P2PJob) -> dict[str, Any]:
    """Execute a SEND_SHARD local or remote streaming transfer.

    Args:
        worker: Owning worker.
        req: Request descriptor.
        job: Owning job state.

    Returns:
        Job result metadata dictionary.

    Raises:
        ValueError: If local ``out_id`` is missing.
    """
    table = worker.peer_table
    src_id = int(req["src_id"])
    src_view = req.get("src_view")
    src_elem_start = int(req.get("src_elem_start", 0))
    elem_count = int(req.get("elem_count", 0))
    chunk_elems = int(req.get("chunk_elems") or chunk_elems_for(table.chunk_bytes, str(req.get("dtype", "float32"))))
    peer_raw = req.get("peer_id")
    if peer_raw is None or int(peer_raw) == table.self_id:
        out_id = req.get("out_id")
        if out_id is None:
            raise ValueError("Local SEND_SHARD requires out_id")
        raw_out_shape = req.get("out_shape")
        out_shape = tuple(int(d) for d in raw_out_shape) if raw_out_shape is not None else None
        out_dtype = str(req.get("out_dtype", req.get("dtype", "float32")))
        worker.p2p_ensure_out_shard(req, int(out_id), out_shape, out_dtype)
        _copy_flat_local(
            worker,
            src_id,
            src_view,
            src_elem_start,
            int(out_id),
            req.get("out_view"),
            int(req.get("dest_elem_start", 0)),
            elem_count,
            chunk_elems,
        )
        with worker.lock:
            out_tier = str(worker.store.tier_of(int(out_id)))
        return {
            "ok": True,
            "job_id": job.job_id,
            "local": True,
            "tier": out_tier,
            "bytes_sent": 0,
            "bytes_received": 0,
            "chunks": 0,
        }
    peer_id = int(peer_raw)
    _send_stream(
        table,
        job,
        worker,
        peer_id,
        src_id,
        src_view,
        src_elem_start,
        elem_count,
        chunk_elems,
    )
    return {
        "ok": True,
        "job_id": job.job_id,
        "peer_id": peer_id,
        "bytes_sent": job.bytes_sent,
        "bytes_received": job.bytes_received,
        "chunks": job.chunks_sent,
    }


def _execute_recv_shard(worker: DensorWorker, req: dict[str, Any], job: P2PJob) -> dict[str, Any]:
    """Execute a RECV_SHARD streaming receive into a destination shard.

    Args:
        worker: Owning worker.
        req: Request descriptor.
        job: Owning job state.

    Returns:
        Job result metadata dictionary.
    """
    table = worker.peer_table
    peer_id = int(req["peer_id"])
    out_id = int(req["out_id"])
    raw_out_shape = req.get("out_shape")
    out_shape = tuple(int(d) for d in raw_out_shape) if raw_out_shape is not None else None
    out_dtype = str(req.get("out_dtype", req.get("dtype", "float32")))
    worker.p2p_ensure_out_shard(req, out_id, out_shape, out_dtype)
    dst_elem_start = int(req.get("dest_elem_start", 0))
    elem_count = int(req.get("elem_count", 0))
    chunk_elems = int(req.get("chunk_elems") or chunk_elems_for(table.chunk_bytes, out_dtype))
    _recv_stream_to_shard(
        job,
        worker,
        peer_id,
        out_id,
        req.get("out_view"),
        dst_elem_start,
        elem_count,
        chunk_elems,
    )
    with worker.lock:
        out_tier = str(worker.store.tier_of(out_id))
    return {
        "ok": True,
        "job_id": job.job_id,
        "peer_id": peer_id,
        "tier": out_tier,
        "bytes_sent": job.bytes_sent,
        "bytes_received": job.bytes_received,
        "chunks": job.chunks_received,
    }


def execute_p2p_job(worker: DensorWorker, cmd: RpcCommand, req: dict[str, Any], job: P2PJob) -> dict[str, Any]:
    """Dispatch one worker-side P2P job body.

    Args:
        worker: Owning worker.
        cmd: P2P job command.
        req: Request descriptor.
        job: Registered job state.

    Returns:
        Result metadata dictionary.

    Raises:
        ValueError: If epoch/topology mismatches, descriptor is invalid, or command is unsupported.
    """
    if req.get("epoch") is not None and int(req["epoch"]) != worker.peer_table.epoch:
        raise ValueError(f"Stale P2P epoch {req['epoch']} != {worker.peer_table.epoch}")
    req_topo = req.get("topology_id")
    if req_topo and worker.peer_table.topology_id and str(req_topo) != worker.peer_table.topology_id:
        raise ValueError(
            f"Stale P2P topology_id {req_topo!r} != {worker.peer_table.topology_id!r}"
        )
    if cmd == RpcCommand.ALL_GATHER:
        result = _execute_all_gather(worker, req, job)
    elif cmd == RpcCommand.ALL_REDUCE:
        geom = build_geometry(worker, req)
        result = _execute_all_reduce(worker, req, job, geom)
    elif cmd == RpcCommand.REDUCE_SCATTER:
        geom = build_geometry(worker, req)
        result = _execute_reduce_scatter(worker, req, job, geom)
    elif cmd == RpcCommand.SEND_SHARD:
        result = _execute_send_shard(worker, req, job)
    elif cmd == RpcCommand.RECV_SHARD:
        result = _execute_recv_shard(worker, req, job)
    else:
        raise ValueError(f"Unsupported P2P job command: {cmd}")
    if worker.backend in (Backend.CUDA, Backend.MPS):
        with worker.lock:
            worker._sync_device()
    return result
