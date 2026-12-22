"""Qwen4 MoE, GatedDeltaNet, PLE, and indexing/sorting op handlers."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import torch

from ..enums import (
    Backend,
    ReduceOp,
    RpcCommand,
)
from ..logging_utils import get_logger
from ..protocol import (
    FP8_DTYPES,
    dtype_to_name,
    pack_tensor,
    unpack_tensor,
)
from .config import (
    ShardSpec,
    _is_densor,
)
from .ops_elementwise import _ElementwiseOpsMixin

logger = get_logger(__name__)


class _Qwen4OpsMixin(_ElementwiseOpsMixin):
    """MoE, GatedDeltaNet, PLE, and advanced indexing op handlers."""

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
                # With all experts on one worker, only that worker needs the offsets.
                offs_local = (
                    self._shard_on_worker(offs, int(b_views[0]["shard"].worker_idx)) if len(b_views) == 1 else None
                )
                offs_list: list[int] = []
                if offs_local is None:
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
                    last = w_step == len(b_views) - 1
                    out_end = total_rows if last else offs_list[e_end - 1] if e_end > e_start else row_start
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
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": out_sh.start,
                        "end": out_sh.end,
                    }
                    if offs_local is not None:
                        req["offs_id"] = offs_local["shard"].shard_id
                        req["offs_view"] = offs_local["view"]
                    else:
                        req["local_offs"] = [offs_list[e] - row_start for e in range(e_start, e_end)]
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
            val_views: list[dict[str, Any]] | None = None
            idx_views: list[dict[str, Any]] | None = None
            if values_out is not None and indices_out is not None:
                val_views = self._resolve_out_views(ref_views, values_out, out_shape, self_t.dtype, input_sids=sid_set)
                idx_views = self._resolve_out_views(ref_views, indices_out, out_shape, torch.int64, input_sids=sid_set)
            # Use new shards for a result that cannot go straight into its ``out`` tensor.
            val_direct, idx_direct = val_views is not None, idx_views is not None
            if val_views is None:
                val_views = self._shards_to_views(self._make_shards_from_views(ref_views))
            if idx_views is None:
                idx_views = self._shards_to_views(self._make_shards_from_views(ref_views))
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
            vals = values_out if val_direct else self._wrap_shards(out_shape, self_t.dtype, [v["shard"] for v in val_views])
            idxs = indices_out if idx_direct else self._wrap_shards(out_shape, torch.int64, [v["shard"] for v in idx_views])
            assert vals is not None and idxs is not None
            if values_out is None or indices_out is None:
                return vals, idxs
            if not val_direct and self._copy_cpu_to_out(self._gather_cpu_tensor(vals), values_out) is None:
                return None
            if not idx_direct and self._copy_cpu_to_out(self._gather_cpu_tensor(idxs), indices_out) is None:
                return None
            return values_out, indices_out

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
            fast_res = self._handle_index_select(self_t, 0, indices[0], out=out, wrap_negative=True)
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

