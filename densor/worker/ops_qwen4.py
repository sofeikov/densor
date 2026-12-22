"""Qwen4 MoE, GatedDeltaNet, and PLE worker op executors."""

from __future__ import annotations

from typing import Any

import torch

from ..enums import (
    Backend,
    RpcCommand,
)
from ..logging_utils import get_logger
from ..protocol import (
    dtype_to_name,
    name_to_dtype,
    pack_tensor,
)
from .core import _WorkerCore
from .hardware import (
    _is_oom_error,
)
from .matmul import matrix_product

logger = get_logger(__name__)


class _WorkerQwen4OpsMixin(_WorkerCore):
    """Expert-parallel grouped_mm, histc, and Qwen4 MoE/GDN/PLE op executors."""

    def _exec_grouped_mm_kernel(
        self,
        a_cur: torch.Tensor,
        b_cur: torch.Tensor,
        offs_t: torch.Tensor | None,
        local_offs: list[int] | None,
        bias_cur: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Execute grouped GEMM using native ``torch._grouped_mm`` or worker-local fallback.

        Args:
            a_cur: Left-hand operand (2-D ``[S, K]`` or 3-D).
            b_cur: Right-hand expert weights (3-D ``[E, K, N]`` or 2-D).
            offs_t: Optional 1-D ``int32`` cumulative expert offsets on ``a_cur.device``.
            local_offs: Optional host list matching ``offs_t``. The per-expert loop reads ``offs_t`` without it.
            bias_cur: Optional bias tensor.
            out_dtype: Requested output dtype.

        Returns:
            Grouped GEMM output tensor on ``a_cur.device``.
        """
        if a_cur.ndim == 2 and b_cur.ndim == 3 and int(a_cur.shape[0]) == 0:
            return torch.zeros((0, int(b_cur.shape[2])), dtype=out_dtype, device=a_cur.device)
        if a_cur.device.type == Backend.CUDA and hasattr(torch, "_grouped_mm"):
            try:
                return torch._grouped_mm(a_cur, b_cur, offs=offs_t, bias=bias_cur, out_dtype=out_dtype)
            except (RuntimeError, NotImplementedError, TypeError):
                pass
        if a_cur.ndim == 2 and b_cur.ndim == 3 and offs_t is not None:
            if local_offs is None:
                local_offs = offs_t.tolist()
            out = torch.zeros((int(a_cur.shape[0]), int(b_cur.shape[2])), dtype=out_dtype, device=a_cur.device)
            start = 0
            for exp_idx, end in enumerate(local_offs):
                if end > start:
                    prod = matrix_product(a_cur[start:end].to(b_cur.dtype), b_cur[exp_idx])
                    if bias_cur is not None:
                        prod = prod + bias_cur[exp_idx]
                    if prod.dtype != out_dtype:
                        prod = prod.to(dtype=out_dtype)
                    out[start:end].copy_(prod)
                start = end
            return out
        if a_cur.ndim == 3 and b_cur.ndim == 3 and offs_t is None:
            out = torch.bmm(a_cur.to(b_cur.dtype), b_cur)
            if bias_cur is not None:
                out = out + bias_cur
            return out.to(dtype=out_dtype)
        return torch._grouped_mm(a_cur, b_cur, offs=offs_t, bias=bias_cur, out_dtype=out_dtype)


    def _exec_histc_kernel(self, x: torch.Tensor, bins: int, min_val: float | int, max_val: float | int) -> torch.Tensor:
        """Execute ``torch.histc`` with a ``float64`` CPU shim on backends rejecting integers.

        Args:
            x: Input tensor shard.
            bins: Number of histogram bins.
            min_val: Lower histogram bound.
            max_val: Upper histogram bound.

        Returns:
            1-D histogram count tensor matching ``x.dtype``.
        """
        if x.device.type == Backend.CUDA or x.is_floating_point():
            try:
                return torch.histc(x, bins=bins, min=min_val, max=max_val)
            except (NotImplementedError, RuntimeError):
                if x.is_floating_point():
                    raise
        x_cpu = x.detach().to(Backend.CPU).to(torch.float64)
        hist_cpu = torch.histc(x_cpu, bins=bins, min=float(min_val), max=float(max_val))
        target_dev = self._target_device(x.dtype)
        return hist_cpu.to(dtype=x.dtype, device=target_dev)


    def _handle_qwen4_moe_ops_cmd_locked(
        self,
        cmd: RpcCommand,
        req: dict[str, Any],
        payload: bytes,
    ) -> tuple[dict[str, Any], bytes] | None:
        """Handle Qwen4 MoE, GatedDeltaNet, and PLE native RPC commands.

        Args:
            cmd: RPC command enum.
            req: Parsed JSON request dictionary.
            payload: Accompanying binary payload bytes.

        Returns:
            Tuple of ``(response_header, response_payload)``, or ``None`` if ``cmd``
            does not belong to this command group.
        """
        if cmd == RpcCommand.GROUPED_MM:
            a_id = req.get("a_id")
            b_id = req.get("b_id")
            bias_id = req.get("bias_id")
            offs_id = req.get("offs_id")
            out_id = int(req["out_id"])
            out_view = req.get("out_view")
            out_dtype = name_to_dtype(str(req["out_dtype"]))
            local_offs = [int(v) for v in req["local_offs"]] if req.get("local_offs") is not None else None
            protect = {
                int(sid)
                for sid in (a_id, b_id, bias_id, offs_id)
                if sid is not None
            }
            op_protect = protect | ({out_id} if out_view is not None else set())
            stats = self._ensure_many_locked(sorted(protect), op_protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_gmm(cpu_only: bool) -> torch.Tensor:
                default_dev = torch.device(Backend.CPU) if cpu_only else self._target_device(out_dtype)
                if a_id is not None:
                    a_raw = self.shards[int(a_id)]
                    if cpu_only and a_raw.device.type != Backend.CPU:
                        a_raw = a_raw.detach().to(Backend.CPU)
                    a_cur = self._materialize_view(a_raw, req.get("a_view"))
                    comp_dev = torch.device(Backend.CPU) if cpu_only else a_cur.device
                    off = 0
                else:
                    comp_dev = default_dev
                    a_loaded, off = self._load_tensor_or_payload_locked(
                        None,
                        None,
                        payload,
                        0,
                        int(req.get("a_nbytes", 0)),
                        req.get("a_shape"),
                        req.get("a_dtype"),
                        target_dev=comp_dev,
                        cpu_only=cpu_only,
                    )
                    if a_loaded is None:
                        # No token uses an expert of this worker, so the payload is empty.
                        a_loaded = torch.empty(req["a_shape"], dtype=name_to_dtype(str(req["a_dtype"])), device=comp_dev)
                    a_cur = a_loaded
                b_cur, off = self._load_tensor_or_payload_locked(
                    int(b_id) if b_id is not None else None,
                    req.get("b_view"),
                    payload,
                    off,
                    int(req.get("b_nbytes", 0)),
                    req.get("b_shape"),
                    req.get("b_dtype"),
                    target_dev=comp_dev,
                    cpu_only=cpu_only,
                )
                assert b_cur is not None
                bias_cur, off = self._load_tensor_or_payload_locked(
                    int(bias_id) if bias_id is not None else None,
                    req.get("bias_view"),
                    payload,
                    off,
                    int(req.get("bias_nbytes", 0)),
                    req.get("bias_shape"),
                    req.get("bias_dtype"),
                    target_dev=comp_dev,
                    cpu_only=cpu_only,
                )
                offs_t: torch.Tensor | None = None
                if local_offs is not None:
                    offs_t = torch.tensor(local_offs, dtype=torch.int32, device=comp_dev)
                elif offs_id is not None or req.get("offs_nbytes", 0) > 0:
                    offs_t, off = self._load_tensor_or_payload_locked(
                        int(offs_id) if offs_id is not None else None,
                        req.get("offs_view"),
                        payload,
                        off,
                        int(req.get("offs_nbytes", 0)),
                        req.get("offs_shape"),
                        req.get("offs_dtype"),
                        target_dev=comp_dev,
                        cpu_only=cpu_only,
                    )
                    assert offs_t is not None
                    offs_t = offs_t.to(torch.int32).contiguous()
                return self._exec_grouped_mm_kernel(a_cur, b_cur, offs_t, local_offs, bias_cur, out_dtype)

            src_sid = int(a_id) if a_id is not None else (int(b_id) if b_id is not None else None)
            if any_tier1:
                out = _exec_gmm(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and (
                    (out_view is not None and self._is_host_tier_locked(out_id))
                    or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                if out_view is None and not keep_tier1 and out.device.type == Backend.CPU:
                    target_dev = self._target_device(out.dtype)
                    if target_dev.type != Backend.CPU:
                        out = out.to(device=target_dev)
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=src_sid,
                    protect=op_protect,
                    stats=stats,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1 and out_view is None,
                )
            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_gmm(cpu_only=False),
                    protect=op_protect | {out_id},
                )
                stats = stats + oom_stats
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=src_sid,
                    protect=op_protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _exec_gmm(cpu_only=True)
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=src_sid,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=out_view is None,
                    )
                raise

        if cmd == RpcCommand.TOPK:
            in_id = int(req["in_id"])
            in_view = req.get("in_view")
            k = int(req["k"])
            dim = int(req["dim"])
            largest = bool(req.get("largest", True))
            sorted_flag = bool(req.get("sorted", True))
            return_result = bool(req.get("return_result", False))
            val_out_id = req.get("val_out_id")
            idx_out_id = req.get("idx_out_id")
            val_out_view = req.get("val_out_view")
            idx_out_view = req.get("idx_out_view")
            op_protect = {in_id}
            if val_out_view is not None and val_out_id is not None:
                op_protect.add(int(val_out_id))
            if idx_out_view is not None and idx_out_id is not None:
                op_protect.add(int(idx_out_id))
            x, _, stats = self._promote_with_view_locked(in_id, in_view, op_protect)
            in_tier1 = self._is_host_tier_locked(in_id)

            def _run_topk(cpu_only: bool) -> tuple[torch.Tensor, torch.Tensor]:
                raw_x = self.shards[in_id]
                if cpu_only and raw_x.device.type != Backend.CPU:
                    raw_x = raw_x.detach().to(Backend.CPU)
                cur_x = self._materialize_view(raw_x, in_view)
                res = torch.topk(cur_x, k, dim=dim, largest=largest, sorted=sorted_flag)
                return res.values, res.indices

            if in_tier1:
                vals, idxs = _run_topk(cpu_only=True)
            else:
                try:
                    (vals, idxs), oom_stats = self._run_with_oom_retry_locked(
                        lambda: _run_topk(cpu_only=False),
                        protect=op_protect,
                    )
                    stats = stats + oom_stats
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        vals, idxs = _run_topk(cpu_only=True)
                        in_tier1 = True
                    else:
                        raise

            if return_result:
                if vals.device.type in (Backend.CUDA, Backend.MPS) or idxs.device.type in (Backend.CUDA, Backend.MPS):
                    self._sync_device()
                vals_raw = pack_tensor(vals)
                idxs_raw = pack_tensor(idxs)
                resp = {
                    "ok": True,
                    "val_shape": list(vals.shape),
                    "val_dtype": dtype_to_name(vals.dtype),
                    "val_nbytes": len(vals_raw),
                    "idx_shape": list(idxs.shape),
                    "idx_dtype": dtype_to_name(idxs.dtype),
                    "idx_nbytes": len(idxs_raw),
                    **stats.to_rpc_fields(),
                }
                return resp, vals_raw + idxs_raw

            assert val_out_id is not None and idx_out_id is not None
            return self._write_pair_to_out_locked(
                int(val_out_id),
                int(idx_out_id),
                vals,
                idxs,
                req,
                val_out_view=val_out_view,
                idx_out_view=idx_out_view,
                src_sid=in_id,
                protect=op_protect,
                stats=stats,
                force_tier1=in_tier1,
            )

        if cmd == RpcCommand.SORT:
            in_id = int(req["in_id"])
            in_view = req.get("in_view")
            dim = int(req["dim"])
            descending = bool(req.get("descending", False))
            stable = req.get("stable")
            val_out_id = int(req["val_out_id"])
            idx_out_id = int(req["idx_out_id"])
            val_out_view = req.get("val_out_view")
            idx_out_view = req.get("idx_out_view")
            op_protect = {in_id}
            if val_out_view is not None:
                op_protect.add(val_out_id)
            if idx_out_view is not None:
                op_protect.add(idx_out_id)
            x, _, stats = self._promote_with_view_locked(in_id, in_view, op_protect)
            in_tier1 = self._is_host_tier_locked(in_id)

            def _run_sort(cpu_only: bool) -> tuple[torch.Tensor, torch.Tensor]:
                raw_x = self.shards[in_id]
                if cpu_only and raw_x.device.type != Backend.CPU:
                    raw_x = raw_x.detach().to(Backend.CPU)
                cur_x = self._materialize_view(raw_x, in_view)
                vals, idxs = torch.ops.aten.sort.stable(cur_x, stable=stable, dim=dim, descending=descending)
                return vals, idxs

            if in_tier1:
                vals, idxs = _run_sort(cpu_only=True)
            else:
                try:
                    (vals, idxs), oom_stats = self._run_with_oom_retry_locked(
                        lambda: _run_sort(cpu_only=False),
                        protect=op_protect,
                    )
                    stats = stats + oom_stats
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        vals, idxs = _run_sort(cpu_only=True)
                        in_tier1 = True
                    else:
                        raise

            return self._write_pair_to_out_locked(
                val_out_id,
                idx_out_id,
                vals,
                idxs,
                req,
                val_out_view=val_out_view,
                idx_out_view=idx_out_view,
                src_sid=in_id,
                protect=op_protect,
                stats=stats,
                force_tier1=in_tier1,
            )

        if cmd == RpcCommand.HISTC:
            in_id = int(req["in_id"])
            in_view = req.get("in_view")
            bins = int(req.get("bins", 100))
            min_val = req.get("min", 0)
            max_val = req.get("max", 0)
            return_result = bool(req.get("return_result", False))
            out_id = req.get("out_id")
            out_view = req.get("out_view")
            op_protect = {in_id} | ({int(out_id)} if (out_view is not None and out_id is not None) else set())
            x, _, stats = self._promote_with_view_locked(in_id, in_view, op_protect)
            in_tier1 = self._is_host_tier_locked(in_id)

            if in_tier1:
                raw_x = self.shards[in_id]
                x_cpu = self._materialize_view(raw_x if raw_x.device.type == Backend.CPU else raw_x.detach().to(Backend.CPU), in_view)
                out = self._exec_histc_kernel(x_cpu, bins, min_val, max_val)
            else:
                try:
                    out, oom_stats = self._run_with_oom_retry_locked(
                        lambda: self._exec_histc_kernel(self._materialize_view(self.store[in_id], in_view), bins, min_val, max_val),
                        protect=op_protect,
                    )
                    stats = stats + oom_stats
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        x_cpu = self._materialize_view(self.store[in_id].detach().to(Backend.CPU), in_view)
                        out = self._exec_histc_kernel(x_cpu, bins, min_val, max_val)
                    else:
                        raise

            if return_result:
                if out.device.type in (Backend.CUDA, Backend.MPS):
                    self._sync_device()
                return {
                    "ok": True,
                    "shape": list(out.shape),
                    "dtype": dtype_to_name(out.dtype),
                    **stats.to_rpc_fields(),
                }, pack_tensor(out)

            assert out_id is not None
            return self._write_result_to_out_locked(
                int(out_id),
                out,
                req,
                out_view=out_view,
                src_sid=in_id,
                protect=op_protect,
                stats=stats,
            )

        if cmd == RpcCommand.INDEX:
            in_id = int(req["in_id"])
            in_view = req.get("in_view")
            out_id = int(req["out_id"])
            out_view = req.get("out_view")
            indices_spec = req.get("indices_spec", [])
            protect = {in_id} | {int(s["id"]) for s in indices_spec if s is not None and s.get("id") is not None}
            op_protect = protect | ({out_id} if out_view is not None else set())
            stats = self._ensure_many_locked(sorted(protect), op_protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_index(cpu_only: bool) -> torch.Tensor:
                raw_x = self.shards[in_id]
                if cpu_only and raw_x.device.type != Backend.CPU:
                    raw_x = raw_x.detach().to(Backend.CPU)
                cur_x = self._materialize_view(raw_x, in_view)
                idx_list, _ = self._load_indices_locked(indices_spec, payload, 0, target_dev=cur_x.device, cpu_only=cpu_only)
                return torch.ops.aten.index.Tensor(cur_x, idx_list)

            if any_tier1:
                out = _exec_index(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and (
                    (out_view is not None and self._is_host_tier_locked(out_id))
                    or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                if out_view is None and not keep_tier1 and out.device.type == Backend.CPU:
                    target_dev = self._target_device(out.dtype)
                    if target_dev.type != Backend.CPU:
                        out = out.to(device=target_dev)
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1 and out_view is None,
                )

            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_index(cpu_only=False),
                    protect=op_protect | {out_id},
                )
                stats = stats + oom_stats
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _exec_index(cpu_only=True)
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=in_id,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=out_view is None,
                    )
                raise

        if cmd == RpcCommand.INDEX_PUT:
            self_id = int(req["self_id"])
            self_view = req.get("self_view")
            indices_spec = req.get("indices_spec", [])
            values_spec = req["values_spec"]
            accumulate = bool(req.get("accumulate", False))
            unsafe = bool(req.get("unsafe", False))
            protect = {self_id} | {int(s["id"]) for s in indices_spec if s is not None and s.get("id") is not None}
            if values_spec.get("id") is not None:
                protect.add(int(values_spec["id"]))
            stats = self._ensure_many_locked(sorted(protect), protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_index_put(cpu_only: bool) -> tuple[torch.Tensor, torch.Tensor]:
                base_t = self.shards[self_id]
                if cpu_only and base_t.device.type != Backend.CPU:
                    base_t = base_t.detach().to(Backend.CPU)
                cur_x = self._materialize_view(base_t, self_view)
                idx_list, cursor = self._load_indices_locked(
                    indices_spec, payload, 0, target_dev=cur_x.device, cpu_only=cpu_only
                )
                vals_t, _ = self._load_tensor_or_payload_locked(
                    values_spec.get("id"),
                    values_spec.get("view"),
                    payload,
                    cursor,
                    int(values_spec.get("nbytes", 0)),
                    values_spec.get("shape"),
                    values_spec.get("dtype"),
                    target_dev=cur_x.device,
                    cpu_only=cpu_only,
                )
                assert vals_t is not None
                if vals_t.dtype != cur_x.dtype:
                    vals_t = vals_t.to(dtype=cur_x.dtype)
                torch.ops.aten._index_put_impl_(cur_x, idx_list, vals_t, accumulate, unsafe)
                return cur_x, base_t

            if any_tier1:
                cur_x, base_t = _exec_index_put(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and (self._is_host_tier_locked(self_id))
                if not keep_tier1 and base_t.device.type == Backend.CPU:
                    target_dev = self._target_device(base_t.dtype)
                    if target_dev.type != Backend.CPU:
                        base_t = base_t.to(device=target_dev)
                return self._store_and_resp_locked(
                    self_id,
                    cur_x,
                    req,
                    src_sid=self_id,
                    protect=protect,
                    stats=stats,
                    store_tensor=base_t,
                    force_tier1=keep_tier1,
                )

            try:
                (cur_x, base_t), oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_index_put(cpu_only=False),
                    protect=protect,
                )
                stats = stats + oom_stats
                return self._store_and_resp_locked(
                    self_id,
                    cur_x,
                    req,
                    src_sid=self_id,
                    protect=protect,
                    stats=stats,
                    store_tensor=base_t,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    cur_x, base_t = _exec_index_put(cpu_only=True)
                    return self._store_and_resp_locked(
                        self_id,
                        cur_x,
                        req,
                        src_sid=self_id,
                        protect=protect,
                        stats=stats,
                        store_tensor=base_t,
                        force_tier1=True,
                    )
                raise

        if cmd == RpcCommand.SOLVE_TRIANGULAR:
            a_id = req.get("a_id")
            b_id = req.get("b_id")
            out_id = int(req["out_id"])
            out_view = req.get("out_view")
            upper = bool(req["upper"])
            left = bool(req.get("left", True))
            unitriangular = bool(req.get("unitriangular", False))
            protect = {int(s) for s in (a_id, b_id) if s is not None}
            op_protect = protect | ({out_id} if out_view is not None else set())
            stats = self._ensure_many_locked(sorted(protect), op_protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_solve(cpu_only: bool) -> torch.Tensor:
                comp_dev = torch.device(Backend.CPU) if cpu_only else self.shards[next(iter(protect))].device
                a_t, off = self._load_tensor_or_payload_locked(
                    int(a_id) if a_id is not None else None,
                    req.get("a_view"),
                    payload,
                    0,
                    int(req.get("a_nbytes", 0)),
                    req.get("a_shape"),
                    req.get("a_dtype"),
                    target_dev=comp_dev,
                    cpu_only=cpu_only,
                )
                b_t, _ = self._load_tensor_or_payload_locked(
                    int(b_id) if b_id is not None else None,
                    req.get("b_view"),
                    payload,
                    off,
                    int(req.get("b_nbytes", 0)),
                    req.get("b_shape"),
                    req.get("b_dtype"),
                    target_dev=comp_dev,
                    cpu_only=cpu_only,
                )
                assert a_t is not None and b_t is not None
                try:
                    return torch.linalg.solve_triangular(a_t, b_t, upper=upper, left=left, unitriangular=unitriangular)
                except (NotImplementedError, RuntimeError):
                    if a_t.device.type == Backend.MPS:
                        res_cpu = torch.linalg.solve_triangular(
                            a_t.detach().to(Backend.CPU),
                            b_t.detach().to(Backend.CPU),
                            upper=upper,
                            left=left,
                            unitriangular=unitriangular,
                        )
                        return res_cpu.to(device=self._target_device(res_cpu.dtype))
                    raise

            src_sid = int(b_id) if b_id is not None else (int(a_id) if a_id is not None else None)
            if any_tier1:
                out = _exec_solve(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and (
                    (out_view is not None and self._is_host_tier_locked(out_id))
                    or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                if out_view is None and not keep_tier1 and out.device.type == Backend.CPU:
                    target_dev = self._target_device(out.dtype)
                    if target_dev.type != Backend.CPU:
                        out = out.to(device=target_dev)
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=src_sid,
                    protect=op_protect,
                    stats=stats,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1 and out_view is None,
                )
            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_solve(cpu_only=False),
                    protect=op_protect | {out_id},
                )
                stats = stats + oom_stats
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=src_sid,
                    protect=op_protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _exec_solve(cpu_only=True)
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=src_sid,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=out_view is None,
                    )
                raise

        if cmd == RpcCommand.CUMMAX:
            in_id = int(req["in_id"])
            in_view = req.get("in_view")
            dim = int(req["dim"])
            val_out_id = int(req["val_out_id"])
            idx_out_id = int(req["idx_out_id"])
            val_out_view = req.get("val_out_view")
            idx_out_view = req.get("idx_out_view")
            op_protect = {in_id}
            if val_out_view is not None:
                op_protect.add(val_out_id)
            if idx_out_view is not None:
                op_protect.add(idx_out_id)
            x, _, stats = self._promote_with_view_locked(in_id, in_view, op_protect)
            in_tier1 = self._is_host_tier_locked(in_id)

            def _run_cummax(cpu_only: bool) -> tuple[torch.Tensor, torch.Tensor]:
                raw_x = self.shards[in_id]
                if cpu_only and raw_x.device.type != Backend.CPU:
                    raw_x = raw_x.detach().to(Backend.CPU)
                cur_x = self._materialize_view(raw_x, in_view)
                res = torch.cummax(cur_x, dim=dim)
                return res.values, res.indices

            if in_tier1:
                vals, idxs = _run_cummax(cpu_only=True)
            else:
                try:
                    (vals, idxs), oom_stats = self._run_with_oom_retry_locked(
                        lambda: _run_cummax(cpu_only=False),
                        protect=op_protect,
                    )
                    stats = stats + oom_stats
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        vals, idxs = _run_cummax(cpu_only=True)
                        in_tier1 = True
                    else:
                        raise

            return self._write_pair_to_out_locked(
                val_out_id,
                idx_out_id,
                vals,
                idxs,
                req,
                val_out_view=val_out_view,
                idx_out_view=idx_out_view,
                src_sid=in_id,
                protect=op_protect,
                stats=stats,
                force_tier1=in_tier1,
            )

        if cmd == RpcCommand.GATHER:
            in_id = int(req["in_id"])
            in_view = req.get("in_view")
            idx_id = req.get("index_id")
            dim = int(req["dim"])
            out_id = int(req["out_id"])
            out_view = req.get("out_view")
            protect = {in_id} | ({int(idx_id)} if idx_id is not None else set())
            op_protect = protect | ({out_id} if out_view is not None else set())
            stats = self._ensure_many_locked(sorted(protect), op_protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_gather(cpu_only: bool) -> torch.Tensor:
                raw_x = self.shards[in_id]
                if cpu_only and raw_x.device.type != Backend.CPU:
                    raw_x = raw_x.detach().to(Backend.CPU)
                cur_x = self._materialize_view(raw_x, in_view)
                idx_t, _ = self._load_tensor_or_payload_locked(
                    int(idx_id) if idx_id is not None else None,
                    req.get("index_view"),
                    payload,
                    0,
                    int(req.get("index_nbytes", len(payload))),
                    req.get("index_shape"),
                    req.get("index_dtype"),
                    target_dev=cur_x.device,
                    cpu_only=cpu_only,
                )
                assert idx_t is not None
                return torch.gather(cur_x, dim, idx_t)

            if any_tier1:
                out = _exec_gather(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and (
                    (out_view is not None and self._is_host_tier_locked(out_id))
                    or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                if out_view is None and not keep_tier1 and out.device.type == Backend.CPU:
                    target_dev = self._target_device(out.dtype)
                    if target_dev.type != Backend.CPU:
                        out = out.to(device=target_dev)
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1 and out_view is None,
                )
            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_gather(cpu_only=False),
                    protect=op_protect | {out_id},
                )
                stats = stats + oom_stats
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _exec_gather(cpu_only=True)
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=in_id,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=out_view is None,
                    )
                raise

        if cmd == RpcCommand.SCATTER:
            in_id = int(req["in_id"])
            in_view = req.get("in_view")
            idx_id = req.get("index_id")
            src_id = req.get("src_id")
            dim = int(req["dim"])
            is_value = bool(req.get("is_value", False))
            reduce_mode = req.get("reduce")
            inplace = bool(req.get("inplace", False))
            out_id = int(req["out_id"])
            out_view = req.get("out_view")
            protect = {in_id} | ({int(idx_id)} if idx_id is not None else set()) | ({int(src_id)} if src_id is not None else set())
            op_protect = protect | ({out_id} if out_view is not None else set())
            stats = self._ensure_many_locked(sorted(protect), op_protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_scatter(cpu_only: bool) -> tuple[torch.Tensor, torch.Tensor]:
                base_x = self.shards[in_id]
                if cpu_only and base_x.device.type != Backend.CPU:
                    base_x = base_x.detach().to(Backend.CPU)
                cur_x = self._materialize_view(base_x, in_view)
                idx_t, off = self._load_tensor_or_payload_locked(
                    int(idx_id) if idx_id is not None else None,
                    req.get("index_view"),
                    payload,
                    0,
                    int(req.get("index_nbytes", 0)),
                    req.get("index_shape"),
                    req.get("index_dtype"),
                    target_dev=cur_x.device,
                    cpu_only=cpu_only,
                )
                assert idx_t is not None
                if is_value:
                    src_arg: Any = req["value"]
                else:
                    src_t, _ = self._load_tensor_or_payload_locked(
                        int(src_id) if src_id is not None else None,
                        req.get("src_view"),
                        payload,
                        off,
                        int(req.get("src_nbytes", 0)),
                        req.get("src_shape"),
                        req.get("src_dtype"),
                        target_dev=cur_x.device,
                        cpu_only=cpu_only,
                    )
                    assert src_t is not None
                    if src_t.dtype != cur_x.dtype:
                        src_t = src_t.to(dtype=cur_x.dtype)
                    src_arg = src_t
                if inplace:
                    if reduce_mode is not None:
                        cur_x.scatter_(dim, idx_t, src_arg, reduce=reduce_mode)
                    else:
                        cur_x.scatter_(dim, idx_t, src_arg)
                    return cur_x, base_x
                if reduce_mode is not None:
                    return torch.scatter(cur_x, dim, idx_t, src_arg, reduce=reduce_mode), base_x
                return torch.scatter(cur_x, dim, idx_t, src_arg), base_x

            if any_tier1:
                out, base_x = _exec_scatter(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and (
                    (inplace and self._is_host_tier_locked(in_id))
                    or (out_view is not None and self._is_host_tier_locked(out_id))
                    or (not inplace and out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                store_t = base_x if (inplace and in_view is not None and out_id == in_id) else out
                if out_view is None and not keep_tier1 and store_t.device.type == Backend.CPU:
                    target_dev = self._target_device(out.dtype)
                    if target_dev.type != Backend.CPU:
                        store_t = store_t.to(device=target_dev)
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                    store_tensor=store_t,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1 and not inplace and out_view is None,
                )
            try:
                (out, base_x), oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_scatter(cpu_only=False),
                    protect=op_protect | {out_id},
                )
                stats = stats + oom_stats
                store_t = base_x if (inplace and in_view is not None and out_id == in_id) else out
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                    store_tensor=store_t,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out, base_x = _exec_scatter(cpu_only=True)
                    store_t = base_x if (inplace and in_view is not None and out_id == in_id) else out
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=in_id,
                        protect=op_protect,
                        stats=stats,
                        store_tensor=store_t,
                        force_tier1=True,
                        count_direct_tier1=not inplace and out_view is None,
                    )
                raise

        if cmd == RpcCommand.SCATTER_ADD:
            in_id = int(req["in_id"])
            in_view = req.get("in_view")
            idx_id = req.get("index_id")
            src_id = req.get("src_id")
            dim = int(req["dim"])
            inplace = bool(req.get("inplace", False))
            out_id = int(req["out_id"])
            out_view = req.get("out_view")
            protect = {in_id} | ({int(idx_id)} if idx_id is not None else set()) | ({int(src_id)} if src_id is not None else set())
            op_protect = protect | ({out_id} if out_view is not None else set())
            stats = self._ensure_many_locked(sorted(protect), op_protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_scatter_add(cpu_only: bool) -> tuple[torch.Tensor, torch.Tensor]:
                base_x = self.shards[in_id]
                if cpu_only and base_x.device.type != Backend.CPU:
                    base_x = base_x.detach().to(Backend.CPU)
                cur_x = self._materialize_view(base_x, in_view)
                idx_t, off = self._load_tensor_or_payload_locked(
                    int(idx_id) if idx_id is not None else None,
                    req.get("index_view"),
                    payload,
                    0,
                    int(req.get("index_nbytes", 0)),
                    req.get("index_shape"),
                    req.get("index_dtype"),
                    target_dev=cur_x.device,
                    cpu_only=cpu_only,
                )
                src_t, _ = self._load_tensor_or_payload_locked(
                    int(src_id) if src_id is not None else None,
                    req.get("src_view"),
                    payload,
                    off,
                    int(req.get("src_nbytes", 0)),
                    req.get("src_shape"),
                    req.get("src_dtype"),
                    target_dev=cur_x.device,
                    cpu_only=cpu_only,
                )
                assert idx_t is not None and src_t is not None
                if src_t.dtype != cur_x.dtype:
                    src_t = src_t.to(dtype=cur_x.dtype)
                if inplace:
                    cur_x.scatter_add_(dim, idx_t, src_t)
                    return cur_x, base_x
                return torch.scatter_add(cur_x, dim, idx_t, src_t), base_x

            if any_tier1:
                out, base_x = _exec_scatter_add(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and (
                    (inplace and self._is_host_tier_locked(in_id))
                    or (out_view is not None and self._is_host_tier_locked(out_id))
                    or (not inplace and out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                store_t = base_x if (inplace and in_view is not None and out_id == in_id) else out
                if out_view is None and not keep_tier1 and store_t.device.type == Backend.CPU:
                    target_dev = self._target_device(out.dtype)
                    if target_dev.type != Backend.CPU:
                        store_t = store_t.to(device=target_dev)
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                    store_tensor=store_t,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1 and not inplace and out_view is None,
                )
            try:
                (out, base_x), oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_scatter_add(cpu_only=False),
                    protect=op_protect | {out_id},
                )
                stats = stats + oom_stats
                store_t = base_x if (inplace and in_view is not None and out_id == in_id) else out
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                    store_tensor=store_t,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out, base_x = _exec_scatter_add(cpu_only=True)
                    store_t = base_x if (inplace and in_view is not None and out_id == in_id) else out
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=in_id,
                        protect=op_protect,
                        stats=stats,
                        store_tensor=store_t,
                        force_tier1=True,
                        count_direct_tier1=not inplace and out_view is None,
                    )
                raise

        if cmd == RpcCommand.SEARCHSORTED:
            seq_id = req.get("seq_id")
            vals_id = req.get("vals_id")
            sorter_id = req.get("sorter_id")
            out_int32 = bool(req.get("out_int32", False))
            right = bool(req.get("right", False))
            side = req.get("side")
            is_scalar = bool(req.get("is_scalar", False))
            out_id = int(req["out_id"])
            out_view = req.get("out_view")
            protect = {int(s) for s in (seq_id, vals_id, sorter_id) if s is not None}
            op_protect = protect | ({out_id} if out_view is not None else set())
            stats = self._ensure_many_locked(sorted(protect), op_protect)
            any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_searchsorted(cpu_only: bool) -> torch.Tensor:
                comp_dev = torch.device(Backend.CPU) if cpu_only else self.shards[next(iter(protect))].device
                seq_t, off = self._load_tensor_or_payload_locked(
                    int(seq_id) if seq_id is not None else None,
                    req.get("seq_view"),
                    payload,
                    0,
                    int(req.get("seq_nbytes", 0)),
                    req.get("seq_shape"),
                    req.get("seq_dtype"),
                    target_dev=comp_dev,
                    cpu_only=cpu_only,
                )
                assert seq_t is not None
                if is_scalar:
                    vals_arg: Any = req["scalar_val"]
                else:
                    vals_t, off = self._load_tensor_or_payload_locked(
                        int(vals_id) if vals_id is not None else None,
                        req.get("vals_view"),
                        payload,
                        off,
                        int(req.get("vals_nbytes", 0)),
                        req.get("vals_shape"),
                        req.get("vals_dtype"),
                        target_dev=comp_dev,
                        cpu_only=cpu_only,
                    )
                    assert vals_t is not None
                    vals_arg = vals_t
                sorter_t, _ = self._load_tensor_or_payload_locked(
                    int(sorter_id) if sorter_id is not None else None,
                    req.get("sorter_view"),
                    payload,
                    off,
                    int(req.get("sorter_nbytes", 0)),
                    req.get("sorter_shape"),
                    req.get("sorter_dtype"),
                    target_dev=comp_dev,
                    cpu_only=cpu_only,
                )
                return torch.searchsorted(seq_t, vals_arg, out_int32=out_int32, right=right, side=side, sorter=sorter_t)

            src_sid = int(vals_id) if vals_id is not None else (int(seq_id) if seq_id is not None else None)
            if any_tier1:
                out = _exec_searchsorted(cpu_only=True)
                keep_tier1 = self.store.host_tier_enabled and (
                    (out_view is not None and self._is_host_tier_locked(out_id))
                    or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                if out_view is None and not keep_tier1 and out.device.type == Backend.CPU:
                    target_dev = self._target_device(out.dtype)
                    if target_dev.type != Backend.CPU:
                        out = out.to(device=target_dev)
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=src_sid,
                    protect=op_protect,
                    stats=stats,
                    force_tier1=keep_tier1,
                    count_direct_tier1=keep_tier1 and out_view is None,
                )
            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_searchsorted(cpu_only=False),
                    protect=op_protect | {out_id},
                )
                stats = stats + oom_stats
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=src_sid,
                    protect=op_protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _exec_searchsorted(cpu_only=True)
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=src_sid,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=out_view is None,
                    )
                raise

        return None

