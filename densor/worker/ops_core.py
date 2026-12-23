"""Core worker op executors (unary, binary, reduce, shape/index, norm/softmax)."""

from __future__ import annotations

from functools import cache
from typing import Any

import torch

from ..enums import (
    Backend,
    BinaryOp,
    IndexSelectMode,
    ReduceOp,
    RpcCommand,
    UnaryOp,
)
from ..logging_utils import get_logger
from ..protocol import (
    FP8_DTYPES,
    dtype_to_name,
    name_to_dtype,
    pack_tensor,
    unpack_tensor,
)
from .core import _WorkerCore
from .hardware import (
    _is_oom_error,
)
from .metal_ops import join_tensors, metal_mean

logger = get_logger(__name__)


@cache
def _layer_norm_stat_dtype(device: str, *dtypes: torch.dtype | None) -> torch.dtype:
    """Return the type of the mean and the inverse deviation that the layer norm of a device uses.

    Args:
        device: Device type of the worker tensor.
        *dtypes: Types of the input, the weight, and the bias. ``None`` stands for an absent operand.

    Returns:
        Type that ``native_layer_norm_backward`` expects on this device.
    """
    x, weight, bias = (torch.ones(1, dtype=dt, device=device) if dt is not None else None for dt in dtypes)
    assert x is not None
    return torch.ops.aten.native_layer_norm.default(x, [1], weight, bias, 1e-5)[1].dtype


def _needs_wide_norm(x: torch.Tensor, *weights: torch.Tensor | None) -> bool:
    """Return whether a layer norm must run in the type of its weights.

    The CPU accepts a 16-bit input with 32-bit weights. CUDA gives an error, and MPS stops the process.

    Args:
        x: Input tensor.
        *weights: Weight and bias. ``None`` stands for an absent operand.

    Returns:
        ``True`` on a GPU if a weight has another type than the input.
    """
    return x.device.type != Backend.CPU and any(w is not None and w.dtype != x.dtype for w in weights)


class _WorkerCoreOpsMixin(_WorkerCore):
    """Core elementwise, reduction, shape/index, and norm/softmax op executors."""

    def _exec_unary_op(
        self,
        op: UnaryOp,
        x: torch.Tensor,
        req: dict[str, Any],
        *,
        cpu_target: bool = False,
    ) -> torch.Tensor:
        """Execute a unary ATen kernel on ``x`` (in Tier-0 VRAM or CPU fallback).

        Args:
            op: Unary op name (such as ``"relu"``, ``"rsqrt"``, or ``"cast"``).
            x: Input shard tensor.
            req: RPC command dictionary with op parameters.
            cpu_target: Keep ``cast`` output on CPU when executing in Tier-1 CPU mode.

        Returns:
            Resulting tensor shard.

        Raises:
            ValueError: If ``op`` is unrecognized.
        """
        inplace = bool(req.get("inplace", False))
        if op == UnaryOp.RELU:
            return x.relu_() if inplace else torch.relu(x)
        if op == UnaryOp.NEG:
            return x.neg_() if inplace else torch.neg(x)
        if op == UnaryOp.ABS:
            return x.abs_() if inplace else torch.abs(x)
        if op == UnaryOp.EXP:
            return x.exp_() if inplace else torch.exp(x)
        if op == UnaryOp.LOG:
            return x.log_() if inplace else torch.log(x)
        if op == UnaryOp.SIN:
            return x.sin_() if inplace else torch.sin(x)
        if op == UnaryOp.COS:
            return x.cos_() if inplace else torch.cos(x)
        if op == UnaryOp.TANH:
            return x.tanh_() if inplace else torch.tanh(x)
        if op == UnaryOp.SIGMOID:
            return x.sigmoid_() if inplace else torch.sigmoid(x)
        if op == UnaryOp.SQRT:
            return x.sqrt_() if inplace else torch.sqrt(x)
        if op == UnaryOp.RSQRT:
            return x.rsqrt_() if inplace else torch.rsqrt(x)
        if op == UnaryOp.ISNEGINF:
            return torch.isneginf(x)
        if op == UnaryOp.FLOOR:
            return x.floor_() if inplace else torch.floor(x)
        if op == UnaryOp.CEIL:
            return x.ceil_() if inplace else torch.ceil(x)
        if op == UnaryOp.ROUND:
            return x.round_() if inplace else torch.round(x)
        if op == UnaryOp.TRUNC:
            return x.trunc_() if inplace else torch.trunc(x)
        if op == UnaryOp.EXPM1:
            return x.expm1_() if inplace else torch.expm1(x)
        if op == UnaryOp.RECIPROCAL:
            return x.reciprocal_() if inplace else torch.reciprocal(x)
        if op == UnaryOp.LEAKY_RELU:
            return torch.nn.functional.leaky_relu(x, float(req.get("negative_slope", 0.01)), inplace)
        if op == UnaryOp.TRIL:
            return torch.tril(x, diagonal=int(req.get("diagonal", 0)))
        if op == UnaryOp.TRIU:
            return torch.triu(x, diagonal=int(req.get("diagonal", 0)))
        if op == UnaryOp.GELU:
            return torch.nn.functional.gelu(x, approximate=req.get("approximate", "none"))
        if op == UnaryOp.SILU:
            return torch.ops.aten.silu_.default(x) if inplace else torch.nn.functional.silu(x)
        if op == UnaryOp.MUL_SCALAR:
            return x.mul_(req["scalar"]) if inplace else x * req["scalar"]
        if op == UnaryOp.ADD_SCALAR:
            return x.add_(req["scalar"], alpha=req.get("alpha", 1)) if inplace else x + req["scalar"] * req.get("alpha", 1)
        if op == UnaryOp.SUB_SCALAR:
            return x.sub_(req["scalar"], alpha=req.get("alpha", 1)) if inplace else x - req["scalar"] * req.get("alpha", 1)
        if op == UnaryOp.DIV_SCALAR:
            rounding_mode = req.get("rounding_mode")
            if rounding_mode is not None:
                return x.div_(req["scalar"], rounding_mode=rounding_mode) if inplace else torch.div(x, req["scalar"], rounding_mode=rounding_mode)
            return x.div_(req["scalar"]) if inplace else x / req["scalar"]
        if op == UnaryOp.POW_SCALAR and req["scalar"] == 2 and x.device.type == Backend.MPS:
            # The power runs as a graph, which is slower for a small tensor.
            return x * x
        if op == UnaryOp.POW_SCALAR:
            return torch.pow(x, req["scalar"])
        if op == UnaryOp.CLAMP:
            return x.clamp_(min=req.get("min"), max=req.get("max")) if inplace else torch.clamp(x, min=req.get("min"), max=req.get("max"))
        if op == UnaryOp.SIGN:
            return x.sign_() if inplace else torch.sign(x)
        if op == UnaryOp.SOFTPLUS:
            return torch.nn.functional.softplus(x, beta=req.get("beta", 1), threshold=req.get("threshold", 20))
        if op == UnaryOp.BITWISE_NOT:
            return x.bitwise_not_() if inplace else torch.bitwise_not(x)
        if op == UnaryOp.FLOOR_DIVIDE_SCALAR:
            return x.floor_divide_(req["scalar"]) if inplace else torch.ops.aten.floor_divide.Scalar(x, req["scalar"])
        if op == UnaryOp.REMAINDER_SCALAR:
            return x.remainder_(req["scalar"]) if inplace else torch.remainder(x, req["scalar"])
        if op == UnaryOp.BITWISE_AND_SCALAR:
            return x.bitwise_and_(req["scalar"]) if inplace else torch.bitwise_and(x, req["scalar"])
        if op == UnaryOp.BITWISE_OR_SCALAR:
            return x.bitwise_or_(req["scalar"]) if inplace else torch.bitwise_or(x, req["scalar"])
        if op == UnaryOp.BITWISE_XOR_SCALAR:
            return x.bitwise_xor_(req["scalar"]) if inplace else torch.bitwise_xor(x, req["scalar"])
        if op == UnaryOp.CAST:
            target_dt = name_to_dtype(req["dtype"])
            target_dev = torch.device(Backend.CPU) if cpu_target else self._target_device(target_dt)
            return self._owned_copy(x, target_dt, target_dev)
        if op == UnaryOp.EQ_SCALAR:
            return torch.eq(x, req["scalar"])
        if op == UnaryOp.NE_SCALAR:
            return torch.ne(x, req["scalar"])
        if op == UnaryOp.LT_SCALAR:
            return torch.lt(x, req["scalar"])
        if op == UnaryOp.LE_SCALAR:
            return torch.le(x, req["scalar"])
        if op == UnaryOp.GT_SCALAR:
            return torch.gt(x, req["scalar"])
        if op == UnaryOp.GE_SCALAR:
            return torch.ge(x, req["scalar"])
        raise ValueError(f"Unknown UNARY op: {op}")


    @staticmethod
    def _exec_binary_op(
        op: BinaryOp,
        a: torch.Tensor,
        b: torch.Tensor,
        req: dict[str, Any],
    ) -> torch.Tensor:
        """Execute a binary ATen kernel on aligned tensors ``a`` and ``b``.

        Args:
            op: Binary op name (such as ``"add"``, ``"lerp_scalar"``, or ``"silu_backward"``).
            a: Left-hand operand tensor.
            b: Right-hand operand tensor on the same device as ``a``.
            req: RPC command dictionary containing ``inplace``, ``alpha``, ``weight``, or ``threshold``.

        Returns:
            Resulting tensor shard.

        Raises:
            ValueError: If ``op`` is unrecognized.
        """
        inplace = bool(req.get("inplace", False))
        alpha = req.get("alpha", 1)
        if op == BinaryOp.ADD:
            return a.add_(b, alpha=alpha) if inplace else torch.add(a, b, alpha=alpha)
        if op == BinaryOp.SUB:
            return a.sub_(b, alpha=alpha) if inplace else torch.sub(a, b, alpha=alpha)
        if op == BinaryOp.MUL:
            return a.mul_(b) if inplace else torch.mul(a, b)
        if op == BinaryOp.DIV:
            rounding_mode = req.get("rounding_mode")
            if rounding_mode is not None:
                return a.div_(b, rounding_mode=rounding_mode) if inplace else torch.div(a, b, rounding_mode=rounding_mode)
            return a.div_(b) if inplace else torch.div(a, b)
        if op == BinaryOp.FLOOR_DIVIDE:
            return a.floor_divide_(b) if inplace else torch.ops.aten.floor_divide.default(a, b)
        if op == BinaryOp.REMAINDER:
            return a.remainder_(b) if inplace else torch.remainder(a, b)
        if op == BinaryOp.BITWISE_AND:
            return a.bitwise_and_(b) if inplace else torch.bitwise_and(a, b)
        if op == BinaryOp.BITWISE_OR:
            return a.bitwise_or_(b) if inplace else torch.bitwise_or(a, b)
        if op == BinaryOp.BITWISE_XOR:
            return a.bitwise_xor_(b) if inplace else torch.bitwise_xor(a, b)
        if op == BinaryOp.MASKED_FILL_SCALAR:
            return a.masked_fill_(b, req["value"]) if inplace else torch.masked_fill(a, b, req["value"])
        if op == BinaryOp.LERP_SCALAR:
            weight = req["weight"]
            return a.lerp_(b, weight) if inplace else torch.lerp(a, b, weight)
        if op == BinaryOp.THRESHOLD_BACKWARD:
            return torch.ops.aten.threshold_backward.default(a, b, req.get("threshold", 0))
        if op == BinaryOp.SILU_BACKWARD:
            return torch.ops.aten.silu_backward.default(a, b)
        if op == BinaryOp.GELU_BACKWARD:
            return torch.ops.aten.gelu_backward.default(a, b, approximate=req.get("approximate", "none"))
        if op == BinaryOp.SIGMOID_BACKWARD:
            return torch.ops.aten.sigmoid_backward.default(a, b)
        if op == BinaryOp.TANH_BACKWARD:
            return torch.ops.aten.tanh_backward.default(a, b)
        if op == BinaryOp.MAXIMUM:
            return torch.maximum(a, b)
        if op == BinaryOp.MINIMUM:
            return torch.minimum(a, b)
        if op == BinaryOp.POW:
            return a.pow_(b) if inplace else torch.pow(a, b)
        if op == BinaryOp.EQ:
            return torch.eq(a, b)
        if op == BinaryOp.NE:
            return torch.ne(a, b)
        if op == BinaryOp.LT:
            return torch.lt(a, b)
        if op == BinaryOp.LE:
            return torch.le(a, b)
        if op == BinaryOp.GT:
            return torch.gt(a, b)
        if op == BinaryOp.GE:
            return torch.ge(a, b)
        raise ValueError(f"Unknown BINARY op: {op}")


    def _run_reduce_op(self, x: torch.Tensor, req: dict[str, Any]) -> torch.Tensor:
        """Execute a reduction kernel on a local tensor shard.

        Args:
            x: Local input tensor shard (already materialized).
            req: RPC request containing ``op``, ``dim``, ``keepdim``, and ``dtype``.

        Returns:
            Reduced tensor.

        Raises:
            ValueError: If ``req["op"]`` is not a supported reduction operation.
        """
        try:
            op = ReduceOp(req["op"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Unknown REDUCE op: {req.get('op')}") from exc
        dim = req.get("dim")
        keepdim = bool(req.get("keepdim", False))
        out_dtype = name_to_dtype(req["dtype"]) if req.get("dtype") else None
        if op == ReduceOp.SUM:
            x_op = x.detach().to(Backend.CPU) if (x.device.type == Backend.MPS and out_dtype == torch.float64) else x
            return torch.sum(x_op, dtype=out_dtype) if dim is None else torch.sum(x_op, dim=dim, keepdim=keepdim, dtype=out_dtype)
        if op == ReduceOp.MEAN:
            x_op = x.detach().to(Backend.CPU) if (x.device.type == Backend.MPS and out_dtype == torch.float64) else x
            if dim in (-1, x_op.ndim - 1, [-1], [x_op.ndim - 1]) and out_dtype in (None, x_op.dtype):
                found = metal_mean(x_op, keepdim=keepdim)
                if found is not None:
                    return found
            return torch.mean(x_op, dtype=out_dtype) if dim is None else torch.mean(x_op, dim=dim, keepdim=keepdim, dtype=out_dtype)
        if op == ReduceOp.AMAX:
            return torch.amax(x, dim=dim, keepdim=keepdim) if dim is not None else torch.amax(x)
        if op == ReduceOp.AMIN:
            return torch.amin(x, dim=dim, keepdim=keepdim) if dim is not None else torch.amin(x)
        if op == ReduceOp.ALL:
            if dim is None:
                return torch.all(x)
            dim_arg = dim[0] if isinstance(dim, list) and len(dim) == 1 else tuple(dim) if isinstance(dim, list) else int(dim)
            return torch.all(x, dim=dim_arg, keepdim=keepdim)
        if op == ReduceOp.ANY:
            if dim is None:
                return torch.any(x)
            dim_arg = dim[0] if isinstance(dim, list) and len(dim) == 1 else tuple(dim) if isinstance(dim, list) else int(dim)
            return torch.any(x, dim=dim_arg, keepdim=keepdim)
        if op == ReduceOp.ARGMAX:
            dim_int = (int(dim[0]) if isinstance(dim, list) else int(dim)) if dim is not None else None
            return torch.argmax(x, dim=dim_int, keepdim=keepdim)
        if op == ReduceOp.ARGMIN:
            dim_int = (int(dim[0]) if isinstance(dim, list) else int(dim)) if dim is not None else None
            return torch.argmin(x, dim=dim_int, keepdim=keepdim)
        raise ValueError(f"Unknown REDUCE op: {op}")


    def _handle_shape_index_cmd_locked(
        self,
        cmd: RpcCommand,
        req: dict[str, Any],
        payload: bytes,
    ) -> tuple[dict[str, Any], bytes] | None:
        """Handle view/shape, concatenation, indexing, and embedding RPC commands.

        Args:
            cmd: RPC command name.
            req: Parsed JSON request dictionary.
            payload: Accompanying binary payload bytes.

        Returns:
            Tuple of ``(response_header, response_payload)``, or ``None`` if ``cmd``
            does not belong to this command group.
        """
        if cmd == RpcCommand.COPY_VIEW:
            src_id = int(req["src_id"])
            dst_id = int(req["dst_id"])
            in_view = req.get("in_view")
            x, _, stats = self._promote_with_view_locked(src_id, in_view, {src_id})
            target_dt = name_to_dtype(req["dtype"]) if req.get("dtype") else x.dtype
            est_out_bytes = int(x.numel() * torch.empty((), dtype=target_dt).element_size())
            in_host = self._is_host_tier_locked(src_id)
            if in_host or (self.store.host_tier_enabled and not self.store.fits_in_tier0(est_out_bytes)):
                x_cpu = self._shard_for_exec(src_id, in_view, cpu_only=True)
                out = self._owned_copy(x_cpu, target_dt, x_cpu.device)
                keep_host = self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(out))
                return self._store_and_resp_locked(
                    dst_id,
                    out,
                    req,
                    src_sid=src_id,
                    protect={src_id},
                    stats=stats,
                    force_tier1=keep_host,
                    count_direct_tier1=keep_host,
                )
            if est_out_bytes > 0:
                stats = stats + self.store.evict_for_budget(est_out_bytes, protect={src_id, dst_id})
            target_dev = self._target_device(target_dt)

            def _run_copy_view() -> torch.Tensor:
                return self._owned_copy(self._shard_for_exec(src_id, in_view), target_dt, target_dev)

            try:
                out, oom_stats = self._run_with_oom_retry_locked(_run_copy_view, protect={src_id, dst_id})
                stats = stats + oom_stats
                return self._store_and_resp_locked(dst_id, out, req, src_sid=src_id, protect={src_id}, stats=stats)
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    x_cpu = self._shard_for_exec(src_id, in_view, cpu_only=True)
                    out = self._owned_copy(x_cpu, target_dt, x_cpu.device)
                    return self._store_and_resp_locked(
                        dst_id,
                        out,
                        req,
                        src_sid=src_id,
                        protect={src_id},
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=True,
                    )
                raise

        if cmd == RpcCommand.CAT:
            in_ids = [int(s) for s in req["in_ids"]]
            in_views = req.get("in_views") or [None] * len(in_ids)
            out_id = int(req["out_id"])
            dim = int(req["dim"])
            protect = set(in_ids)
            stats = self._ensure_many_locked(in_ids, protect)
            any_host = any(self._is_host_tier_locked(sid) for sid in in_ids)
            parts = [
                self._materialize_view(self.shards[sid], v_spec)
                for sid, v_spec in zip(in_ids, in_views, strict=True)
            ]
            est_out_bytes = sum(self._nbytes(p) for p in parts)
            if any_host or (self.store.host_tier_enabled and not self.store.fits_in_tier0(est_out_bytes)):
                cpu_parts = [
                    self._shard_for_exec(sid, v_spec, cpu_only=True)
                    for sid, v_spec in zip(in_ids, in_views, strict=True)
                ]
                out = torch.cat(cpu_parts, dim=dim).contiguous()
                keep_host = self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(out))
                return self._store_and_resp_locked(
                    out_id,
                    out,
                    req,
                    src_sid=in_ids[0] if in_ids else None,
                    protect=protect,
                    stats=stats,
                    force_tier1=keep_host,
                    count_direct_tier1=keep_host,
                )
            if est_out_bytes > 0:
                stats = stats + self.store.evict_for_budget(est_out_bytes, protect=protect | {out_id})

            def _run_cat() -> torch.Tensor:
                ref_dev = self.shards[in_ids[0]].device if in_ids else self.device
                cur_parts = [
                    self._shard_for_exec(sid, v_spec, target_dev=ref_dev)
                    for sid, v_spec in zip(in_ids, in_views, strict=True)
                ]
                return join_tensors(cur_parts, dim)

            try:
                out, oom_stats = self._run_with_oom_retry_locked(_run_cat, protect=protect | {out_id})
                stats = stats + oom_stats
                return self._store_and_resp_locked(
                    out_id,
                    out,
                    req,
                    src_sid=in_ids[0] if in_ids else None,
                    protect=protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    cpu_parts = [
                        self._shard_for_exec(sid, v_spec, cpu_only=True)
                        for sid, v_spec in zip(in_ids, in_views, strict=True)
                    ]
                    out = torch.cat(cpu_parts, dim=dim).contiguous()
                    return self._store_and_resp_locked(
                        out_id,
                        out,
                        req,
                        src_sid=in_ids[0] if in_ids else None,
                        protect=protect,
                        stats=stats,
                        force_tier1=True,
                        count_direct_tier1=True,
                    )
                raise

        if cmd == RpcCommand.INDEX_SELECT:
            in_id = int(req["in_id"])
            try:
                mode = IndexSelectMode(req.get("mode", IndexSelectMode.LOCAL))
            except ValueError as exc:
                raise ValueError(f"Unknown INDEX_SELECT mode: {req.get('mode')}") from exc
            in_view = req.get("in_view")
            idx_id = req.get("index_id")
            protect = {in_id} | ({int(idx_id)} if idx_id is not None else set())
            if idx_id is not None:
                stats = self._ensure_many_locked([in_id, int(idx_id)], protect)
            else:
                _, _, stats = self._promote_with_view_locked(in_id, in_view, protect)
            any_host = any(self._is_host_tier_locked(sid) for sid in protect)

            def _exec_index_select(*, cpu_only: bool) -> torch.Tensor:
                x = self._shard_for_exec(in_id, in_view, cpu_only=cpu_only)
                if idx_id is not None:
                    idx = self._shard_for_exec(
                        int(idx_id),
                        req.get("index_view"),
                        target_dev=None if cpu_only else x.device,
                        cpu_only=cpu_only,
                    )
                else:
                    idx = unpack_tensor(payload, req["index_shape"], req["index_dtype"])
                    if not cpu_only and idx.device != x.device:
                        idx = idx.to(device=x.device)
                if mode == IndexSelectMode.VOCAB_PARTIAL:
                    row_start = int(req["row_start"])
                    row_end = int(req["row_end"])
                    padding_idx = int(req.get("padding_idx", -1))
                    local_rows = max(0, row_end - row_start)
                    if local_rows == 0:
                        return torch.zeros((idx.numel(), *x.shape[1:]), dtype=x.dtype, device=x.device)
                    mask = (idx >= row_start) & (idx < row_end)
                    if padding_idx >= 0:
                        mask = mask & (idx != padding_idx)
                    local_idx = (idx - row_start).clamp(0, local_rows - 1)
                    gathered = x.index_select(0, local_idx)
                    mask_shape = (-1, *([1] * (x.ndim - 1)))
                    if x.dtype in FP8_DTYPES:
                        return torch.where(mask.view(*mask_shape), gathered, torch.zeros_like(gathered))
                    mask_view = mask.view(*mask_shape).to(dtype=x.dtype)
                    return gathered * mask_view
                dim = int(req.get("dim", 0))
                padding_idx = int(req.get("padding_idx", -1))
                if bool(req.get("is_embedding", False)):
                    # The controller did not read this index. On CUDA, a wrong index stops the worker process.
                    unchecked = idx_id is not None and idx.device.type != Backend.CPU
                    if unchecked and bool(((idx < 0) | (idx >= x.shape[0])).any()):
                        raise IndexError(f"index out of range: the size is {x.shape[0]}")
                    return torch.nn.functional.embedding(
                        idx,
                        x,
                        padding_idx=padding_idx if padding_idx >= 0 else None,
                        scale_grad_by_freq=bool(req.get("scale_grad_by_freq", False)),
                    )
                if bool(req.get("wrap_negative", False)):
                    # torch has no index kernel for FP8 on the CPU, so the bytes are moved.
                    rows = x.view(torch.uint8) if x.dtype in FP8_DTYPES else x
                    return torch.ops.aten.index.Tensor(rows, [*([None] * dim), idx]).view(x.dtype)
                return torch.index_select(x, dim, idx)

            if mode == IndexSelectMode.VOCAB_PARTIAL:
                out_id = req.get("out_id")
                op_protect = protect | ({int(out_id)} if out_id is not None else set())
                if any_host:
                    out = _exec_index_select(cpu_only=True)
                    keep_host = out_id is not None and self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(out))
                else:
                    try:
                        out, oom_stats = self._run_with_oom_retry_locked(
                            lambda: _exec_index_select(cpu_only=False),
                            protect=op_protect,
                        )
                        stats = stats + oom_stats
                        keep_host = False
                    except Exception as exc:
                        if self.store.host_tier_enabled and _is_oom_error(exc):
                            out = _exec_index_select(cpu_only=True)
                            keep_host = out_id is not None
                        else:
                            raise
                if out_id is not None:
                    return self._store_and_resp_locked(
                        int(out_id),
                        out,
                        req,
                        src_sid=in_id,
                        protect=protect,
                        stats=stats,
                        force_tier1=keep_host,
                        count_direct_tier1=keep_host,
                    )
                if out.device.type in (Backend.CUDA, Backend.MPS):
                    self._sync_device()
                resp = {"ok": True, "shape": list(out.shape), "dtype": dtype_to_name(out.dtype), **stats.to_rpc_fields()}
                return resp, pack_tensor(out)

            out_id_req = int(req["out_id"])
            out_view = req.get("out_view")
            op_protect = protect | ({out_id_req} if out_view is not None else set())
            if any_host:
                out = _exec_index_select(cpu_only=True)
                keep_host = self.store.host_tier_enabled and (
                    (out_view is not None and self._is_host_tier_locked(out_id_req))
                    or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                )
                return self._write_result_to_out_locked(
                    out_id_req,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                    force_tier1=keep_host,
                    count_direct_tier1=keep_host and out_view is None,
                )
            try:
                out, oom_stats = self._run_with_oom_retry_locked(
                    lambda: _exec_index_select(cpu_only=False),
                    protect=op_protect | {out_id_req},
                )
                stats = stats + oom_stats
                return self._write_result_to_out_locked(
                    out_id_req,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                )
            except Exception as exc:
                if self.store.host_tier_enabled and _is_oom_error(exc):
                    out = _exec_index_select(cpu_only=True)
                    return self._write_result_to_out_locked(
                        out_id_req,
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

        if cmd == RpcCommand.EMBEDDING_BWD:
            grad_id = int(req["grad_id"])
            grad_view = req.get("grad_view")
            idx_id = req.get("index_id")
            protect = {grad_id} | ({int(idx_id)} if idx_id is not None else set())
            offset = 0
            if idx_id is not None:
                stats = self._ensure_many_locked([grad_id, int(idx_id)], protect)
                grad = self._materialize_view(self.shards[grad_id], grad_view)
                idx = self._materialize_view(self.shards[int(idx_id)], req.get("index_view"))
                if idx.device != grad.device:
                    idx = idx.to(device=grad.device)
            else:
                grad, _, stats = self._promote_with_view_locked(grad_id, grad_view, protect)
                idx_t, offset = self._unpack_payload_part(
                    payload,
                    offset,
                    int(req["index_nbytes"]),
                    req["index_shape"],
                    req["index_dtype"],
                    grad.device,
                )
                assert idx_t is not None
                idx = idx_t
            freq_nbytes = int(req.get("freq_nbytes", 0))
            freq_t, _ = self._unpack_payload_part(
                payload,
                offset,
                freq_nbytes,
                req.get("freq_shape"),
                req.get("freq_dtype"),
                grad.device,
            )

            row_start = int(req["row_start"])
            row_end = int(req["row_end"])
            padding_idx = int(req.get("padding_idx", -1))
            local_rows = max(0, row_end - row_start)
            if local_rows == 0:
                out = torch.empty((0, grad.shape[-1]), dtype=grad.dtype, device=grad.device)
            elif bool(req.get("direct_local", False)):
                out = torch.ops.aten.embedding_dense_backward.default(
                    grad,
                    idx,
                    local_rows,
                    padding_idx,
                    bool(req.get("scale_grad_by_freq", False)),
                )
            else:
                in_range = (idx >= row_start) & (idx < row_end)
                if padding_idx >= 0:
                    in_range = in_range & (idx != padding_idx)
                local_idx = torch.where(in_range, idx - row_start, torch.zeros_like(idx))
                masked_grad = grad * in_range.unsqueeze(-1).to(dtype=grad.dtype)
                if freq_t is not None:
                    masked_grad = masked_grad / freq_t.unsqueeze(-1).to(dtype=grad.dtype)
                out = torch.ops.aten.embedding_dense_backward.default(
                    masked_grad,
                    local_idx,
                    local_rows,
                    -1,
                    False,
                )
            out_id = req.get("out_id")
            if out_id is not None:
                return self._store_and_resp_locked(int(out_id), out, req, src_sid=grad_id, protect=protect, stats=stats)
            self._sync_device()
            resp = {"ok": True, "shape": list(out.shape), "dtype": dtype_to_name(out.dtype), **stats.to_rpc_fields()}
            return resp, pack_tensor(out)

        return None


    def _handle_norm_softmax_cmd_locked(
        self,
        cmd: RpcCommand,
        req: dict[str, Any],
        payload: bytes,
    ) -> tuple[dict[str, Any], bytes] | None:
        """Handle LayerNorm, RMSNorm, and Softmax/LogSoftmax forward and backward RPCs.

        Args:
            cmd: RPC command name.
            req: Parsed JSON request dictionary.
            payload: Accompanying binary payload bytes.

        Returns:
            Tuple of ``(response_header, response_payload)``, or ``None`` if ``cmd``
            does not belong to this command group.
        """
        if cmd == RpcCommand.LAYER_NORM_FWD:
            in_id = int(req["in_id"])
            inputs = {in_id} | {int(req[key]) for key in ("weight_id", "bias_id") if req.get(key) is not None}
            stats = self._ensure_many_locked(sorted(inputs), inputs)
            x = self._shard_for_exec(in_id, req.get("in_view"))
            weight, offset = self._load_operand_locked("weight", req, payload, 0, x.device)
            bias, _ = self._load_operand_locked("bias", req, payload, offset, x.device)
            norm_shape = [int(d) for d in req["normalized_shape"]]
            wide = _needs_wide_norm(x, weight, bias)
            source, weight, bias = (t.float() if wide and t is not None else t for t in (x, weight, bias))
            assert source is not None
            out, mean, rstd = torch.ops.aten.native_layer_norm.default(source, norm_shape, weight, bias, float(req["eps"]))
            out = out.to(x.dtype)
            stat_dtype = name_to_dtype(req["stat_dtype"]) if req.get("stat_dtype") else mean.dtype
            mean, rstd = mean.to(dtype=stat_dtype), rstd.to(dtype=stat_dtype)
            out_id = int(req["out_id"])
            mean_id = int(req["mean_id"])
            rstd_id = int(req["rstd_id"])
            protect = inputs | {out_id, mean_id, rstd_id}
            stats = stats + self._store_shard_locked(out_id, out, req, src_sid=in_id, protect=protect)
            stats = stats + self._store_shard_locked(mean_id, mean, req, src_sid=in_id, protect=protect)
            stats = stats + self._store_shard_locked(rstd_id, rstd, req, src_sid=in_id, protect=protect)
            resp: dict[str, Any] = {
                "ok": True,
                "out_shape": list(out.shape),
                "out_dtype": dtype_to_name(out.dtype),
                "mean_shape": list(mean.shape),
                "mean_dtype": dtype_to_name(mean.dtype),
                "rstd_shape": list(rstd.shape),
                "rstd_dtype": dtype_to_name(rstd.dtype),
                **stats.to_rpc_fields(),
            }
            return resp, b""

        if cmd == RpcCommand.LAYER_NORM_BWD:
            ln_grad_id = int(req["grad_id"])
            in_id = int(req["in_id"])
            mean_id = int(req["mean_id"])
            ln_rstd_id = int(req["rstd_id"])
            grad_in_id = req.get("grad_in_id")
            protect = {ln_grad_id, in_id, mean_id, ln_rstd_id}
            protect |= {int(req[key]) for key in ("weight_id", "bias_id") if req.get(key) is not None}
            out_protect = protect | ({int(grad_in_id)} if grad_in_id is not None else set())
            stats = self._ensure_many_locked(sorted(protect), out_protect)
            any_host = any(self._is_host_tier_locked(sid) for sid in protect)
            norm_shape = [int(d) for d in req["normalized_shape"]]
            mask = [bool(m) for m in req["output_mask"]]

            def _exec_ln_bwd(*, cpu_only: bool) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
                x = self._shard_for_exec(in_id, req.get("in_view"), cpu_only=cpu_only)
                comp_dev = torch.device(Backend.CPU) if cpu_only else x.device
                grad_out = self._shard_for_exec(ln_grad_id, req.get("grad_view"), target_dev=comp_dev, cpu_only=cpu_only)
                mean = self._shard_for_exec(mean_id, req.get("mean_view"), target_dev=comp_dev, cpu_only=cpu_only)
                rstd = self._shard_for_exec(ln_rstd_id, req.get("rstd_view"), target_dev=comp_dev, cpu_only=cpu_only)
                weight, offset = self._load_operand_locked("weight", req, payload, 0, comp_dev)
                bias, _ = self._load_operand_locked("bias", req, payload, offset, comp_dev)
                if _needs_wide_norm(x, weight, bias):
                    types = (x.dtype, *(t.dtype if t is not None else None for t in (weight, bias)))
                    wide_weight, wide_bias = (t.float() if t is not None else None for t in (weight, bias))
                    grads = torch.ops.aten.native_layer_norm_backward.default(
                        grad_out.float(), x.float(), norm_shape, mean.float(), rstd.float(), wide_weight, wide_bias, mask
                    )
                    return tuple(g.to(dt) if g is not None and dt is not None else g for g, dt in zip(grads, types, strict=True))
                stat_dtype = _layer_norm_stat_dtype(
                    comp_dev.type, x.dtype, *(t.dtype if t is not None else None for t in (weight, bias))
                )
                mean, rstd = mean.to(dtype=stat_dtype), rstd.to(dtype=stat_dtype)
                return torch.ops.aten.native_layer_norm_backward.default(
                    grad_out, x, norm_shape, mean, rstd, weight, bias, mask
                )

            if any_host:
                gx, gw, gb = _exec_ln_bwd(cpu_only=True)
                keep_host = True
            else:
                try:
                    (gx, gw, gb), oom_stats = self._run_with_oom_retry_locked(
                        lambda: _exec_ln_bwd(cpu_only=False),
                        protect=out_protect,
                    )
                    stats = stats + oom_stats
                    keep_host = False
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        gx, gw, gb = _exec_ln_bwd(cpu_only=True)
                        keep_host = True
                    else:
                        raise
            if mask[0] and gx is not None and grad_in_id is not None:
                gid = int(grad_in_id)
                gx_host = keep_host and self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(gx))
                stats = stats + self._store_shard_locked(
                    gid,
                    gx,
                    req,
                    src_sid=in_id,
                    protect=out_protect,
                    force_tier1=gx_host,
                    count_direct_tier1=gx_host,
                )
            gw_raw = pack_tensor(gw) if (mask[1] and gw is not None) else b""
            gb_raw = pack_tensor(gb) if (mask[2] and gb is not None) else b""
            if gw_raw or gb_raw:
                self._sync_device()
            resp = {
                "ok": True,
                "gw_shape": list(gw.shape) if (mask[1] and gw is not None) else None,
                "gw_dtype": dtype_to_name(gw.dtype) if (mask[1] and gw is not None) else None,
                "gw_nbytes": len(gw_raw),
                "gb_shape": list(gb.shape) if (mask[2] and gb is not None) else None,
                "gb_dtype": dtype_to_name(gb.dtype) if (mask[2] and gb is not None) else None,
                "gb_nbytes": len(gb_raw),
                **stats.to_rpc_fields(),
            }
            return resp, gw_raw + gb_raw

        if cmd == RpcCommand.RMS_NORM_FWD:
            in_id = int(req["in_id"])
            inputs = {in_id} | ({int(req["weight_id"])} if req.get("weight_id") is not None else set())
            stats = self._ensure_many_locked(sorted(inputs), inputs)
            x = self._shard_for_exec(in_id, req.get("in_view"))
            weight, _ = self._load_operand_locked("weight", req, payload, 0, x.device)
            norm_shape = [int(d) for d in req["normalized_shape"]]
            eps_val = req.get("eps")
            eps_f = float(eps_val) if eps_val is not None else None
            out = torch.nn.functional.rms_norm(x, norm_shape, weight, eps_f)
            out_id = int(req["out_id"])
            rstd_id = req.get("rstd_id")
            protect = inputs | {out_id} | ({int(rstd_id)} if rstd_id is not None else set())
            stats = stats + self._store_shard_locked(out_id, out, req, src_sid=in_id, protect=protect)
            resp = {"ok": True, "shape": list(out.shape), "dtype": dtype_to_name(out.dtype)}
            if rstd_id is not None:
                dims = tuple(range(x.ndim - len(norm_shape), x.ndim))
                # PyTorch calculates 16-bit inputs in float32, so the default epsilon is the one of float32.
                eps_eff = eps_f if eps_f is not None else float(torch.finfo(torch.promote_types(x.dtype, torch.float32)).eps)
                rstd = torch.rsqrt(x.float().pow(2).mean(dim=dims, keepdim=True) + eps_eff)
                stats = stats + self._store_shard_locked(int(rstd_id), rstd, req, src_sid=in_id, protect=protect)
                resp["rstd_shape"] = list(rstd.shape)
                resp["rstd_dtype"] = dtype_to_name(rstd.dtype)
            resp.update(stats.to_rpc_fields())
            return resp, b""

        if cmd == RpcCommand.RMS_NORM_BWD:
            rms_grad_id = int(req["grad_id"])
            in_id = int(req["in_id"])
            rms_rstd_id = int(req["rstd_id"])
            grad_in_id = req.get("grad_in_id")
            protect = {rms_grad_id, in_id, rms_rstd_id}
            protect |= {int(req["weight_id"])} if req.get("weight_id") is not None else set()
            out_protect = protect | ({int(grad_in_id)} if grad_in_id is not None else set())
            stats = self._ensure_many_locked(sorted(protect), out_protect)
            any_host = any(self._is_host_tier_locked(sid) for sid in protect)
            norm_shape = [int(d) for d in req["normalized_shape"]]
            need_x = bool(req.get("need_x", True))
            need_w = bool(req.get("need_w", False))

            def _exec_rms_bwd(*, cpu_only: bool) -> tuple[torch.Tensor | None, torch.Tensor | None]:
                x = self._shard_for_exec(in_id, req.get("in_view"), cpu_only=cpu_only)
                comp_dev = torch.device(Backend.CPU) if cpu_only else x.device
                grad_out = self._shard_for_exec(rms_grad_id, req.get("grad_view"), target_dev=comp_dev, cpu_only=cpu_only)
                rstd = self._shard_for_exec(rms_rstd_id, req.get("rstd_view"), target_dev=comp_dev, cpu_only=cpu_only)
                weight, _ = self._load_operand_locked("weight", req, payload, 0, comp_dev)
                dims = tuple(range(x.ndim - len(norm_shape), x.ndim))
                x_f = x.float()
                go_f = grad_out.float()
                r_f = rstd.float()
                gx_out: torch.Tensor | None = None
                if need_x and grad_in_id is not None:
                    go_w = go_f * weight.float() if weight is not None else go_f
                    dot = (go_w * x_f).mean(dim=dims, keepdim=True)
                    gx_out = (r_f * (go_w - x_f * (r_f * r_f) * dot)).to(dtype=x.dtype)
                gw_out: torch.Tensor | None = None
                if need_w and weight is not None:
                    batch_dims = tuple(range(0, x.ndim - len(norm_shape)))
                    gw_f = go_f * (x_f * r_f)
                    gw_out = gw_f.sum(dim=batch_dims) if batch_dims else gw_f
                return gx_out, gw_out

            if any_host:
                gx, gw = _exec_rms_bwd(cpu_only=True)
                keep_host = True
            else:
                try:
                    (gx, gw), oom_stats = self._run_with_oom_retry_locked(
                        lambda: _exec_rms_bwd(cpu_only=False),
                        protect=out_protect,
                    )
                    stats = stats + oom_stats
                    keep_host = False
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        gx, gw = _exec_rms_bwd(cpu_only=True)
                        keep_host = True
                    else:
                        raise

            if gx is not None and grad_in_id is not None:
                gid = int(grad_in_id)
                gx_host = keep_host and self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(gx))
                stats = stats + self._store_shard_locked(
                    gid,
                    gx,
                    req,
                    src_sid=in_id,
                    protect=out_protect,
                    force_tier1=gx_host,
                    count_direct_tier1=gx_host,
                )

            gw_raw = b""
            gw_shape: list[int] | None = None
            gw_dtype: str | None = None
            if gw is not None:
                if gw.device.type in (Backend.CUDA, Backend.MPS):
                    self._sync_device()
                gw_raw = pack_tensor(gw)
                gw_shape = list(gw.shape)
                gw_dtype = dtype_to_name(gw.dtype)

            resp = {
                "ok": True,
                "gw_shape": gw_shape,
                "gw_dtype": gw_dtype,
                "gw_nbytes": len(gw_raw),
                **stats.to_rpc_fields(),
            }
            return resp, gw_raw

        if cmd == RpcCommand.SOFTMAX:
            in_id = int(req["in_id"])
            out_id = int(req["out_id"])
            x, _, stats = self._promote_with_view_locked(in_id, req.get("in_view"), {in_id})
            dim = int(req["dim"])
            half_to_float = bool(req.get("half_to_float", False))
            if bool(req.get("log", False)):
                out = torch.ops.aten._log_softmax.default(x, dim, half_to_float)
            else:
                out = torch.ops.aten._softmax.default(x, dim, half_to_float)
            return self._store_and_resp_locked(out_id, out, req, src_sid=in_id, protect={in_id}, stats=stats)

        if cmd == RpcCommand.SOFTMAX_BWD:
            grad_id = int(req["grad_id"])
            out_in_id = int(req["out_in_id"])
            grad_in_id = int(req["grad_in_id"])
            protect = {grad_id, out_in_id}
            stats = self._ensure_many_locked([grad_id, out_in_id], protect)
            grad_out = self._materialize_view(self.shards[grad_id], req.get("grad_view"))
            out_in = self._materialize_view(self.shards[out_in_id], req.get("out_view"))
            dim = int(req["dim"])
            in_dt = name_to_dtype(req["input_dtype"])
            if bool(req.get("log", False)):
                out = torch.ops.aten._log_softmax_backward_data.default(grad_out, out_in, dim, in_dt)
            else:
                out = torch.ops.aten._softmax_backward_data.default(grad_out, out_in, dim, in_dt)
            return self._store_and_resp_locked(
                grad_in_id, out, req, src_sid=out_in_id, protect=protect, stats=stats
            )

        return None

