"""Matrix multiplication and convolution op handlers for the densor runtime."""

from __future__ import annotations

import os
from typing import Any

import torch

from ..enums import (
    Backend,
    MatmulOp,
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
from .collectives import _CollectivesOpsMixin
from .config import (
    ShardSpec,
    _is_densor,
)

logger = get_logger(__name__)


class _MatmulConvOpsMixin(_CollectivesOpsMixin):
    """Matmul, batched matmul, scaled matmul, and convolution handlers."""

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

