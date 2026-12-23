"""P2P collective helpers and basic transfer/copy/in-place init handlers."""

from __future__ import annotations

import os
from typing import Any

import torch

from .. import p2p as p2p_mod
from ..enums import (
    Backend,
    InplaceInitOp,
    ReduceOp,
    RpcCommand,
    UnaryOp,
)
from ..logging_utils import get_logger
from ..protocol import (
    cast_storage,
    dtype_to_name,
    name_to_dtype,
    normalize_dtype,
)
from .config import (
    StorageEntry,
    _is_async_enabled,
    _is_densor,
    _num_elements,
)
from .core import _RuntimeCore

logger = get_logger(__name__)


class _CollectivesOpsMixin(_RuntimeCore):
    """P2P collective helpers and tensor transfer handlers."""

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
        controller = self._p2p_ready(range(len(self._get_cluster().workers)))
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
        if cursor != total_rows or not controller.group_usable(frozenset(group)):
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
        controller = self._p2p_ready(range(len(self._get_cluster().workers)))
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


    def _copy_to_worker(self, src: torch.Tensor, worker_idx: int) -> torch.Tensor:
        """Copy a densor tensor or view to one worker, directly between workers if possible.

        Args:
            src: Source densor tensor or view.
            worker_idx: Destination worker index.

        Returns:
            New contiguous tensor on ``worker_idx``.
        """
        shape = tuple(int(d) for d in src.shape)
        views = self._resolve_shard_views(src)
        if views is not None and any(v["view"] is not None for v in views):
            # Pack the view on its own worker, so that only its elements move.
            packed = self._handle_to_copy((src, None, None, None, None, None, None))
            if packed is not None:
                src, views = packed, self._resolve_shard_views(packed)
        dst = self._wrap_shards(shape, src.dtype, self._plan_shards(shape, worker_idx=worker_idx))
        dst_entry = self._get_entry(dst)
        if views is not None and self._relay_copy(src, dst, views, dst_entry):
            return dst
        if views is None or not self._p2p_reshard_copy(src, dst, views, dst_entry):
            self._scatter_base_cpu(dst_entry, self._gather_cpu_tensor(src).contiguous())
        return dst

    def _relay_copy(
        self, src: torch.Tensor, dst: torch.Tensor, src_views: list[dict[str, Any]], dst_entry: StorageEntry
    ) -> bool:
        """Queue a copy through the controller, and do not wait for the source worker.

        Args:
            src: Source densor tensor.
            dst: New tensor with one shard on another worker.
            src_views: Resolved source shard views.
            dst_entry: Storage entry of ``dst``.

        Returns:
            Whether the copy is in the queues.
        """
        whole = len(src_views) == len(dst_entry.shards) == 1 and src_views[0]["view"] is None
        if not whole or src.numel() == 0 or not _is_async_enabled():
            return False
        source, target = src_views[0]["shard"], dst_entry.shards[0]
        cluster = self._get_cluster()
        pair = [int(source.worker_idx), int(target.worker_idx)]
        if self._p2p_ready(pair) is not None and not any(cluster.workers[w].same_machine for w in pair):
            return False
        self._note_write(dst_entry)
        cluster.relay(
            (source.worker_idx, {"cmd": RpcCommand.GET, "shard_id": source.shard_id}),
            (
                target.worker_idx,
                {
                    "cmd": RpcCommand.PUT,
                    "shard_id": target.shard_id,
                    "shape": list(dst.shape),
                    "dtype": dst_entry.dtype_name,
                    "storage_id": dst_entry.storage_id,
                    "session_id": self.session_id,
                    "owner_pid": os.getpid(),
                    "start": target.start,
                    "end": target.end,
                },
            ),
            dst.numel() * dst.element_size(),
            op_name=getattr(self._tls, "current_op", None),
            call_site=getattr(self._tls, "current_call_site", None),
        )
        return True


    def _part_on_worker(self, part: torch.Tensor, worker_idx: int) -> dict[str, Any]:
        """Find or make the shard that gives a worker the values of a tensor.

        Args:
            part: Source tensor (densor or CPU).
            worker_idx: Worker that needs the values.

        Returns:
            ``{"shard", "view", "tensor"}``. ``tensor`` must live until the command that reads the shard is queued.
        """
        shape = part.shape
        # A repeated dimension moves once. The worker expands it again.
        for dim, (size, stride) in enumerate(zip(part.shape, part.stride(), strict=True)):
            if size > 1 and stride == 0:
                part = part.narrow(dim, 0, 1)
        if not _is_densor(part):
            rows = tuple(int(d) for d in part.shape)
            cpu, part = part, self._wrap_shards(rows, part.dtype, self._plan_shards(rows, worker_idx=worker_idx))
            self._scatter_base_cpu(self._get_entry(part), cpu)
        elif self._shard_on_worker(part, worker_idx) is None:
            part = self._copy_to_worker(part, worker_idx)
        part = part.expand(shape)
        local = self._shard_on_worker(part, worker_idx)
        assert local is not None
        return {**local, "tensor": part}


    def _write_view(self, src: torch.Tensor, dst: torch.Tensor, entry: StorageEntry) -> bool:
        """Write into a tensor or view on the workers that hold it, and move only the values that they need.

        Args:
            src: Source tensor (densor or CPU) with the shape of ``dst``.
            dst: Densor tensor or view to write.
            entry: Storage entry of ``dst``.

        Returns:
            ``False`` if the elements of ``dst`` overlap, or if one row of ``dst`` is on two workers.
        """
        dst_views = self._resolve_shard_views(dst)
        if dst_views is None or not self._is_non_overlapping_strided(dst):
            return False
        if dst.numel() == 0:
            return True
        # A complete shard is written in place too, with a view of all its elements.
        dst_views = [
            {**dv, "view": {"shape": list(dst[dv["start"] : dv["end"]].shape), "stride": list(dst.stride()), "offset": 0}}
            if dv["view"] is None
            else dv
            for dv in dst_views
        ]
        if len(dst_views) > 1 and _is_densor(src) and self._resolve_shard_views(src) is None:
            # Read a source once if each of its rows is on several workers.
            src = self._gather_cpu_tensor(src)
        parts = [
            self._part_on_worker(src if len(dst_views) == 1 else src[dv["start"] : dv["end"]], int(dv["shard"].worker_idx))
            for dv in dst_views
        ]
        owner_pid = os.getpid()
        items = [
            (
                dv["shard"].worker_idx,
                {
                    "cmd": RpcCommand.UNARY,
                    "op": UnaryOp.CAST,
                    "in_id": sv["shard"].shard_id,
                    "in_view": sv["view"],
                    "out_id": dv["shard"].shard_id,
                    "out_view": dv["view"],
                    "inplace": False,
                    "dtype": dtype_to_name(dst.dtype),
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                },
                b"",
            )
            for sv, dv in zip(parts, dst_views, strict=True)
        ]
        self._note_write(entry)
        self._dispatch_rpc(items, fire_and_forget=True)
        return True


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
        if dst_is_d and src.shape != dst.shape:
            src = src.expand(dst.shape)

        if src_is_d and not dst_is_d:
            self._flush_cluster()
            cpu_val = self._gather_cpu_tensor(src)
            self._end_stage()
            dst.copy_(cpu_val)
            return dst

        if not src_is_d and dst_is_d:
            dst_entry = self._rebind_if_resized(dst, self._get_entry(dst))
            src_cpu = src.detach().to(Backend.CPU)
            if self._is_base_view(dst, dst_entry):
                self._scatter_base_cpu(dst_entry, src_cpu.to(dtype=dst.dtype))
            elif not self._write_view(src_cpu, dst, dst_entry):
                base_cpu = self._gather_base_cpu(dst_entry)
                cast_storage(base_cpu, dst.dtype).as_strided(tuple(dst.size()), tuple(dst.stride()), int(dst.storage_offset())).copy_(src_cpu)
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

            # One stored row can give all rows of the destination. Then only this row moves.
            repeats_rows = src.ndim > 0 and src.shape[0] > 1 and src.stride(0) == 0
            if (repeats_rows or not self._is_base_view(dst, dst_entry)) and self._write_view(src, dst, dst_entry):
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
                cast_storage(base_cpu, dst.dtype).as_strided(tuple(dst.size()), tuple(dst.stride()), int(dst.storage_offset())).copy_(src_cpu)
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
            self._end_stage()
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


    def _handle_inplace_init(self, t: torch.Tensor, op: InplaceInitOp, **kwargs: Any) -> torch.Tensor | None:
        """Execute an in-place initialization op (``zero_``, ``fill_``, etc.) on shards.

        Args:
            t: Target densor tensor.
            op: Worker ``INPLACE_INIT`` operation enum.
            **kwargs: Extra parameters forwarded in the worker RPC payload.

        Returns:
            Modified tensor ``t``, or ``None`` if the workers cannot write the view ``t``.
        """
        entry = self._get_entry(t)
        views: list[dict[str, Any]] | None = self._shards_to_views(entry.shards)
        if not self._is_base_view(t, entry):
            # Random values of a slice come from the generator of the controller.
            fills = op in (InplaceInitOp.ZERO, InplaceInitOp.FILL)
            views = self._resolve_shard_views(t) if fills and self._is_non_overlapping_strided(t) else None
        if views is None:
            return None
        items = [
            (
                v["shard"].worker_idx,
                {"cmd": RpcCommand.INPLACE_INIT, "shard_id": v["shard"].shard_id, "view": v["view"], "op": op, **kwargs},
                b"",
            )
            for v in views
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        return t
