"""LLM core operator handlers (embedding, norms, softmax, SDPA, loss, AdamW)."""

from __future__ import annotations

import os
from typing import Any

import torch

from ..enums import (
    Backend,
    IndexSelectMode,
    ReduceOp,
    RpcCommand,
)
from ..logging_utils import get_logger
from ..protocol import (
    FP8_DTYPES,
    dtype_to_name,
    normalize_dtype,
    pack_tensor,
    unpack_tensor,
)
from .config import (
    ShardSpec,
    StorageEntry,
    _check_index_range,
    _is_densor,
)
from .ops_elementwise import _ElementwiseOpsMixin

logger = get_logger(__name__)


class _LlmOpsMixin(_ElementwiseOpsMixin):
    """Core Transformer and optimizer op handlers."""

    def _worker_operands(
        self,
        name: str,
        t: torch.Tensor | None,
        views: list[dict[str, Any]],
        *,
        by_row: bool = False,
    ) -> list[tuple[dict[str, Any], bytes]]:
        """Describe an operand for each worker, as a shard ID if the worker has it, and else with its values.

        Args:
            name: Prefix of the request fields, such as ``"weight"`` for ``weight_id``.
            t: Operand (densor or CPU), or ``None`` if the operation has none.
            views: Resolved shard views of the main input. One result belongs to each view.
            by_row: Give each worker only the rows ``start`` to ``end`` of its view.

        Returns:
            Request fields and payload for each view.
        """
        if t is None:
            return [({}, b"") for _ in views]
        operands: list[tuple[dict[str, Any], bytes]] = []
        cpu: torch.Tensor | None = None
        raw = b""
        for v in views:
            rows = slice(int(v["start"]), int(v["end"])) if by_row else slice(None)
            local = self._shard_on_worker(t[rows] if by_row else t, int(v["shard"].worker_idx))
            if local is not None:
                operands.append(({f"{name}_id": local["shard"].shard_id, f"{name}_view": local["view"]}, b""))
                continue
            if cpu is None:
                cpu = self._gather_cpu_tensor(t) if _is_densor(t) else t.detach().to(Backend.CPU)
            part = cpu[rows] if by_row else cpu
            if by_row or not raw:
                raw = pack_tensor(part)
            fields = {f"{name}_shape": list(part.shape), f"{name}_dtype": dtype_to_name(part.dtype), f"{name}_nbytes": len(raw)}
            operands.append((fields, raw))
        return operands


    def _mask_operands(
        self, mask: torch.Tensor | None, q: torch.Tensor, q_views: list[dict[str, Any]]
    ) -> list[tuple[dict[str, Any], bytes]]:
        """Describe the attention mask for each worker, with only the rows of its queries.

        Args:
            mask: Optional attention mask (densor or CPU).
            q: Query tensor.
            q_views: Resolved shard views of ``q``.

        Returns:
            Request fields and payload for each view of ``q``.
        """
        by_row = mask is not None and mask.ndim == q.ndim and mask.shape[0] == q.shape[0]
        if mask is not None and by_row and mask.stride(0) == 0:
            mask, by_row = mask[:1], False
        return self._worker_operands("mask", mask, q_views, by_row=by_row)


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
        # An index on the worker of the table stays there, so the controller does not wait for it.
        idx_local = self._shard_on_worker(indices, int(w_views[0]["shard"].worker_idx)) if len(w_views) == 1 else None
        if indices.dtype not in (torch.int64, torch.int32):
            idx_local = None
        idx_raw = b""
        idx_dtype = indices.dtype
        if idx_local is None:
            idx_cpu = self._gather_cpu_tensor(indices) if _is_densor(indices) else indices.detach().to(Backend.CPU)
            if idx_cpu.dtype not in (torch.int64, torch.int32):
                idx_cpu = idx_cpu.to(torch.int64)
            _check_index_range(idx_cpu, int(weight.shape[0]))
            idx_raw = pack_tensor(idx_cpu)
            idx_dtype = idx_cpu.dtype

        # The result stays with the weight, so a table on one worker needs no transfer.
        if len(w_views) == 1:
            sh = w_views[0]["shard"]
            out_shards = [
                ShardSpec(
                    worker_idx=sh.worker_idx,
                    shard_id=next(self._shard_counter),
                    start=0,
                    end=out_shape[0] if len(out_shape) >= 1 else 0,
                )
            ]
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
                            "index_id": idx_local["shard"].shard_id if idx_local is not None else None,
                            "index_view": idx_local["view"] if idx_local is not None else None,
                            "index_shape": list(idx_shape),
                            "index_dtype": dtype_to_name(idx_dtype),
                            "session_id": self.session_id,
                            "owner_pid": os.getpid(),
                            "start": out_shards[0].start,
                            "end": out_shards[0].end,
                        },
                        idx_raw,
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
                    "index_shape": [indices.numel()],
                    "index_dtype": dtype_to_name(idx_dtype),
                },
                idx_raw,
            )
            for v in w_views
        ]
        results = self._dispatch_rpc(items, fire_and_forget=False)
        partials = [unpack_tensor(raw, resp["shape"], resp["dtype"]) for resp, raw in results]
        if partials[0].dtype in FP8_DTYPES:
            orig_dtype = partials[0].dtype
            total_f32 = partials[0].to(dtype=torch.float32)
            for part in partials[1:]:
                total_f32 = total_f32 + part.to(dtype=torch.float32)
            total = total_f32.to(dtype=orig_dtype)
        else:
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


    def _stats_match_input(self, x_views: list[dict[str, Any]], *stats: list[dict[str, Any]]) -> bool:
        """Return whether each worker has the statistics of a norm for its part of the input.

        A norm over all dimensions gives statistics with one row, but the input can have more rows.
        On one worker, the ranges of the rows can therefore be different.

        Args:
            x_views: Resolved shard views of the input.
            *stats: Resolved shard views of the mean or of the inverse deviation.

        Returns:
            ``True`` if the backward pass can run on the workers of the input.
        """
        return all(
            self._views_match_split(x_views, views)
            or (len(x_views) == len(views) == 1 and int(x_views[0]["shard"].worker_idx) == int(views[0]["shard"].worker_idx))
            for views in stats
        )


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
        weights = self._worker_operands("weight", weight, views)
        biases = self._worker_operands("bias", bias, views)
        # The type that a kernel gives the statistics depends on its device, so the worker converts them.
        stat_dtype = torch.float32 if input_t.dtype in (torch.float16, torch.bfloat16) else input_t.dtype

        out_shards = self._make_shards_from_views(views)
        mean_shards = self._make_shards_from_views(views)
        rstd_shards = self._make_shards_from_views(views)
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
                    **w_fields,
                    **b_fields,
                    "stat_dtype": dtype_to_name(stat_dtype),
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": osh.start,
                    "end": osh.end,
                },
                w_raw + b_raw,
            )
            for v, osh, msh, rsh, (w_fields, w_raw), (b_fields, b_raw) in zip(
                views, out_shards, mean_shards, rstd_shards, weights, biases, strict=True
            )
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        out_t = self._wrap_shards(in_shape, input_t.dtype, out_shards)
        mean_t = self._wrap_shards(stat_shape, stat_dtype, mean_shards)
        rstd_t = self._wrap_shards(stat_shape, stat_dtype, rstd_shards)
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
        if x_views is None or m_views is None or r_views is None:
            return None
        if not self._stats_match_input(x_views, m_views, r_views):
            return None
        if g_views is None or not self._views_match_split(x_views, g_views):
            shards = self._make_shards_from_views(x_views)
            grad_out = self._handle_copy_from(grad_out, self._wrap_shards(tuple(grad_out.shape), grad_out.dtype, shards))
            g_views = self._shards_to_views(shards)

        norm_shape = [int(d) for d in normalized_shape]
        mask = [bool(m) for m in output_mask]
        need_x, need_w, need_b = mask[0], mask[1] and weight is not None, mask[2] and bias is not None

        weights = self._worker_operands("weight", weight, x_views)
        biases = self._worker_operands("bias", bias, x_views)

        gx_shards = self._make_shards_from_views(x_views) if need_x else None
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
                    **weights[idx][0],
                    **biases[idx][0],
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": gx_shards[idx].start if gx_shards is not None else vx["start"],
                    "end": gx_shards[idx].end if gx_shards is not None else vx["end"],
                },
                weights[idx][1] + biases[idx][1],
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

        weights = self._worker_operands("weight", weight, views)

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
                    **weights[idx][0],
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": out_shards[idx].start,
                    "end": out_shards[idx].end,
                },
                weights[idx][1],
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
        if not (self._views_match_split(x_views, g_views) and self._stats_match_input(x_views, r_views)):
            return False, (None, None)

        weights = self._worker_operands("weight", weight, x_views)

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
                    **weights[idx][0],
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": gx_shards[idx].start if gx_shards is not None else vx["start"],
                    "end": gx_shards[idx].end if gx_shards is not None else vx["end"],
                },
                weights[idx][1],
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

        masks = self._mask_operands(attn_mask, q_use, qv)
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
                    **masks[idx][0],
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
                masks[idx][1],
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

        masks = self._mask_operands(attn_mask, q_use, qv)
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
                    **masks[idx][0],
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
                masks[idx][1],
            )
            for idx, (vg, vq, vk, v_sh) in enumerate(zip(gv, qv, kv, vv, strict=True))
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        dq_t = self._wrap_shards(tuple(int(d) for d in q_use.shape), q_use.dtype, dq_shards) if dq_shards is not None else None
        dk_t = self._wrap_shards(tuple(int(d) for d in k_use.shape), k_use.dtype, dk_shards) if dk_shards is not None else None
        dv_t = self._wrap_shards(tuple(int(d) for d in v_use.shape), v_use.dtype, dv_shards) if dv_shards is not None else None
        return True, (dq_t, dk_t, dv_t)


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

