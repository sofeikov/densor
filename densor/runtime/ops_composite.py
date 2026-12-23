"""Operations that are built from other densor operations."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch

from ..enums import BinaryOp, ReduceOp, TernaryOp, UnaryOp
from .config import _is_densor
from .ops_llm import _LlmOpsMixin
from .ops_matmul_conv import _MatmulConvOpsMixin
from .ops_qwen4 import _Qwen4OpsMixin

_MAX_ISIN_VALUES = 64
"""``isin`` compares each element with each value, so it is only for short lists of values."""

_PLAIN = ("", "default")

_LOGICAL_OPS: dict[str, BinaryOp] = {
    "logical_and": BinaryOp.BITWISE_AND,
    "logical_or": BinaryOp.BITWISE_OR,
    "logical_xor": BinaryOp.BITWISE_XOR,
}


class _CompositeOpsMixin(_Qwen4OpsMixin, _LlmOpsMixin, _MatmulConvOpsMixin):
    """Handlers that run other operations and need no worker command of their own."""

    def _dispatch_composite(self, op_name: str, overload_name: str, args: tuple[Any, ...]) -> tuple[bool, Any]:
        """Run an operation with other operations.

        Args:
            op_name: Qualified ATen operator name.
            overload_name: Overload name string.
            args: Boxed operator arguments.

        Returns:
            Tuple of ``(handled, result)``, as :meth:`DensorRuntime._dispatch_native` returns it.
        """
        base = op_name.removeprefix("aten::")
        res: Any = None
        if base in ("max", "min"):
            largest = base == "max"
            if overload_name in ("dim", "dim_max", "dim_min"):
                outs = args[3:5] if overload_name != "dim" else (None, None)
                res = self._handle_max_min_dim(args[0], largest, args[1], bool(args[2]), *outs)
            elif overload_name in (*_PLAIN, "unary_out"):
                reduce_op = ReduceOp.AMAX if largest else ReduceOp.AMIN
                res = self._handle_reduce(args[0], reduce_op, out=args[1] if len(args) > 1 else None)
        elif base == "clamp" and overload_name in ("Tensor", "Tensor_out"):
            res = self._handle_clamp_tensor(args[0], args[1], args[2], out=args[3] if len(args) > 3 else None)
        elif base in ("clamp_min", "clamp_max") and overload_name in ("Tensor", "Tensor_out"):
            limit_op = BinaryOp.MAXIMUM if base == "clamp_min" else BinaryOp.MINIMUM
            res = self._handle_binary(args[0], args[1], limit_op, out=args[2] if len(args) > 2 else None)
        elif base == "baddbmm" and overload_name in (*_PLAIN, "out"):
            res = self._handle_baddbmm(*args[:5], out=args[5] if len(args) > 5 else None)
        elif base == "logical_not" and overload_name in (*_PLAIN, "out"):
            res = self._handle_unary(args[0], UnaryOp.EQ_SCALAR, scalar=0, out=args[1] if len(args) > 1 else None)
        elif base in _LOGICAL_OPS and overload_name in (*_PLAIN, "out"):
            left, right = (x if x.dtype == torch.bool else torch.ne(x, 0) for x in args[:2])
            out = args[2] if len(args) > 2 else None
            res = self._handle_binary(left, right, _LOGICAL_OPS[base], out=out if out is None or out.dtype == torch.bool else None)
            if res is not None and out is not None and res is not out and out.shape == res.shape:
                res = out.copy_(res)
        elif base == "isin" and overload_name in ("Tensor_Tensor", "Tensor_Tensor_out", "Tensor_Scalar", "Tensor_Scalar_out"):
            res = self._handle_isin(args[0], args[1], bool(args[3]), out=args[4] if len(args) > 4 else None)
        elif base == "index_copy" and overload_name == "out":
            res = self._handle_index_copy(*args[:5])
        elif base == "leaky_relu_backward" and overload_name in (*_PLAIN, "grad_input"):
            grad, x, slope = args[0], args[1], args[2]
            out = args[4] if len(args) > 4 else None
            res = self._handle_ternary(torch.gt(x, 0), grad, grad * slope, TernaryOp.WHERE, out=out)
        elif base in ("var", "std", "var_mean", "std_mean") and overload_name in ("correction", "correction_out"):
            pair, root = base.endswith("_mean"), base.startswith("std")
            res = self._handle_variance(*args[:4], root=root, with_mean=pair, out=args[4] if len(args) == 5 else None)
        elif base == "native_batch_norm" and overload_name in _PLAIN:
            res = self._handle_batch_norm(*args[:6], momentum=float(args[6]), eps=float(args[7]))
        elif base.startswith(("upsample_nearest", "_upsample_nearest_exact")) and not base.endswith("_backward"):
            res = self._handle_upsample_nearest(base, args)
        return res is not None, res

    def _handle_max_min_dim(
        self,
        t: torch.Tensor,
        largest: bool,
        dim: int,
        keepdim: bool,
        values_out: torch.Tensor | None = None,
        indices_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Execute ``max(dim)`` or ``min(dim)`` as one reduction for the values and one for the indices.

        Args:
            t: Input tensor.
            largest: ``True`` for the maximum.
            dim: Reduced dimension.
            keepdim: Whether the result keeps the dimension with size 1.
            values_out: Optional destination of the values.
            indices_out: Optional destination of the indices.

        Returns:
            Values and indices, or ``None`` when CPU fallback is required.
        """
        numbers = t.to(torch.uint8) if t.dtype == torch.bool else t
        arg_op, value_op = (ReduceOp.ARGMAX, ReduceOp.AMAX) if largest else (ReduceOp.ARGMIN, ReduceOp.AMIN)
        indices = self._handle_argreduce(numbers, arg_op, dim=dim, keepdim=keepdim, out=indices_out)
        if indices is None:
            return None
        values = self._handle_reduce(t, value_op, dim=dim, keepdim=keepdim, out=values_out)
        return None if values is None else (values, indices)

    def _handle_clamp_tensor(
        self, x: torch.Tensor, low: torch.Tensor | None, high: torch.Tensor | None, out: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """Execute ``clamp`` with tensor limits as a maximum and a minimum.

        Args:
            x: Input tensor.
            low: Optional lower limits.
            high: Optional upper limits.
            out: Optional destination.

        Returns:
            Limited values, or ``None`` when CPU fallback is required.
        """
        # Tensors without data give the common type of all the operands, as in PyTorch.
        operands = (x, low, high)
        without_data: list[Any] = [v if v is None else v.new_empty(v.shape, device="meta") for v in operands]
        dtype = torch.clamp(*without_data).dtype
        if dtype == torch.bool or (out is not None and not torch.can_cast(dtype, out.dtype)):
            return None
        x = x.to(dtype)
        low, high = (v if v is None else v.to(dtype) for v in (low, high))
        target = out if out is not None and out.dtype == dtype else None
        if high is None:
            res = self._handle_binary(x, low, BinaryOp.MAXIMUM, out=target)
        else:
            res = self._handle_binary(x if low is None else torch.maximum(x, low), high, BinaryOp.MINIMUM, out=target)
        if res is None or out is None or target is not None:
            return res
        return out.copy_(res) if out.shape == res.shape else None

    def _handle_baddbmm(
        self,
        x: torch.Tensor,
        batch1: torch.Tensor,
        batch2: torch.Tensor,
        beta: float,
        alpha: float,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute ``beta * x + alpha * (batch1 @ batch2)``.

        Args:
            x: Added tensor. It can have a smaller shape than the product.
            batch1: Left matrices ``[B, M, K]``.
            batch2: Right matrices ``[B, K, N]``.
            beta: Factor of ``x``. PyTorch does not read ``x`` when it is zero.
            alpha: Factor of the product.
            out: Optional destination.

        Returns:
            Result ``[B, M, N]``, or ``None`` when CPU fallback is required.
        """
        product = torch.bmm(batch1, batch2)
        if beta == 0:
            return self._handle_unary(product, UnaryOp.MUL_SCALAR, scalar=alpha, out=out)
        return self._handle_binary(product if alpha == 1 else product * alpha, x, BinaryOp.ADD, alpha=beta, out=out)

    def _handle_isin(
        self, elements: torch.Tensor, values: Any, invert: bool, out: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """Execute ``isin`` for a number or a short list of values.

        Args:
            elements: Tested elements.
            values: Number or tensor of values.
            invert: Whether the result is ``True`` for the elements that are not in ``values``.
            out: Optional destination.

        Returns:
            Boolean tensor with the shape of ``elements``, or ``None`` when CPU fallback is required.
        """
        if not isinstance(values, torch.Tensor):
            return self._handle_unary(elements, UnaryOp.NE_SCALAR if invert else UnaryOp.EQ_SCALAR, scalar=values, out=out)
        if not _is_densor(elements) or elements.numel() == 0 or not 0 < values.numel() <= _MAX_ISIN_VALUES:
            return None
        hits = torch.eq(elements.unsqueeze(-1), values.reshape(-1))
        if invert:
            return self._handle_reduce(~hits, ReduceOp.ALL, dim=-1, out=out)
        return self._handle_reduce(hits, ReduceOp.ANY, dim=-1, out=out)

    def _handle_index_copy(
        self, t: torch.Tensor, dim: int, index: torch.Tensor, source: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor | None:
        """Execute ``index_copy`` as an index write, for example for one position of a static cache.

        Args:
            t: Tensor before the write. For ``index_copy_`` it is ``out``.
            dim: Dimension of the index.
            index: Positions in ``dim``.
            source: New values.
            out: Destination.

        Returns:
            ``out``, or ``None`` when CPU fallback is required.
        """
        if t.ndim == 0 or out.shape != t.shape or out.dtype != t.dtype:
            return None
        if out is not t:
            self._handle_copy_from(t, out)
        dim %= t.ndim
        values = source.reshape(*t.shape[:dim], index.numel(), *t.shape[dim + 1 :])
        return self._handle_index_put_impl_(out, [*[None] * dim, index.reshape(-1)], values)

    def _handle_variance(
        self,
        x: torch.Tensor,
        dims: list[int] | None,
        correction: float | None,
        keepdim: bool,
        *,
        root: bool,
        with_mean: bool,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
        """Execute ``var``, ``std``, ``var_mean``, or ``std_mean`` as two reductions.

        New versions of PyTorch also use ``var_mean`` for group norm.

        Args:
            x: Input tensor.
            dims: Reduced dimensions. ``None`` or an empty list reduces all of them.
            correction: Number that is subtracted from the number of elements. ``None`` is 1.
            keepdim: Whether the result keeps the reduced dimensions with size 1.
            root: Whether the result is the standard deviation.
            with_mean: Whether to return the mean too.
            out: Optional destination. Only the operations without a mean have one.

        Returns:
            Variance or deviation, with the mean if ``with_mean`` is set. ``None`` when CPU fallback is required.
        """
        if not x.is_floating_point() or x.numel() == 0 or x.ndim == 0:
            return None
        reduced = sorted({d % x.ndim for d in dims}) if dims else list(range(x.ndim))
        wide = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        mean = wide.mean(reduced, keepdim=True)
        count = math.prod(int(x.shape[d]) for d in reduced) - (1.0 if correction is None else float(correction))
        total = (wide - mean).square().sum(reduced, keepdim=True)
        # As in PyTorch, too few elements give NaN or infinity.
        spread = total / max(count, 0.0)
        shape = [1 if d in reduced else int(n) for d, n in enumerate(x.shape) if keepdim or d not in reduced]
        first = (spread.sqrt() if root else spread).reshape(shape).to(x.dtype)
        if out is not None:
            return out.copy_(first) if out.shape == first.shape else None
        return (first, mean.reshape(shape).to(x.dtype)) if with_mean else first

    def _handle_batch_norm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        running_mean: torch.Tensor | None,
        running_var: torch.Tensor | None,
        training: bool,
        momentum: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Execute ``native_batch_norm``. In training mode it also updates the running statistics.

        PyTorch also uses this operation for group norm: each group becomes one channel.

        Args:
            x: Input ``[N, C, ...]``.
            weight: Optional scale ``[C]``.
            bias: Optional offset ``[C]``.
            running_mean: Optional running mean of each channel.
            running_var: Optional running variance of each channel.
            training: Whether the output uses the mean and variance of ``x``.
            momentum: Weight of ``x`` in the new running statistics.
            eps: Number that is added to the variance.

        Returns:
            Output, mean, and inverse deviation. The last two are empty with running statistics, as on
            the CPU. ``None`` when CPU fallback is required.
        """
        shape = (1, -1, *(1,) * (x.ndim - 2))
        if not training:
            if running_mean is None or running_var is None:
                return None
            scale = torch.rsqrt(running_var + eps)
            scale = scale if weight is None else scale * weight
            shift = -running_mean * scale if bias is None else bias - running_mean * scale
            out = torch.addcmul(shift.view(shape), x, scale.view(shape))
            return out.to(x.dtype), x.new_empty(0), x.new_empty(0)
        if x.numel() == 0:
            return None
        rows = x.transpose(0, 1)
        flat = rows.reshape(int(rows.shape[0]), -1)
        normed, mean, inv_std = torch.native_layer_norm(flat, [int(flat.shape[1])], None, None, eps)
        if running_mean is not None:
            running_mean.lerp_(mean.reshape(-1).to(running_mean.dtype), momentum)
        if running_var is not None:
            var = (flat - mean).square().sum(-1) / (int(flat.shape[1]) - 1)
            running_var.lerp_(var.to(running_var.dtype), momentum)
        out = normed.reshape(x.shape) if int(x.shape[0]) == 1 else normed.reshape(rows.shape).transpose(0, 1).contiguous()
        if weight is not None:
            out = out * weight.view(shape)
        if bias is not None:
            out = out + bias.view(shape)
        return out.to(x.dtype), mean.reshape(-1), inv_std.reshape(-1)

    def _handle_upsample_nearest(self, base: str, args: tuple[Any, ...]) -> torch.Tensor | None:
        """Execute nearest-neighbour upsampling as one ``index_select`` for each image dimension.

        PyTorch computes the source positions: the same operation runs on the CPU for the numbers
        ``0, 1, 2, ...``. For example, size 2 to size 4 gives the positions ``[0, 0, 1, 1]``.

        Args:
            base: Operator name without a namespace, such as ``"upsample_nearest2d"``.
            args: Input, output size, one scale for each image dimension, and the destination.

        Returns:
            Destination tensor, or ``None`` when CPU fallback is required.
        """
        x, sizes = args[0], args[1]
        rank = x.ndim - 2
        if len(args) != 3 + rank or x.numel() == 0:
            return None
        nearest_1d: Callable[..., torch.Tensor] = getattr(torch.ops.aten, f"{base[:-2]}1d").default
        res: torch.Tensor | None = x
        for axis, (size, scale) in enumerate(zip(sizes, args[2 : 2 + rank], strict=True)):
            assert res is not None
            positions = torch.arange(int(x.shape[2 + axis]), dtype=torch.float64).view(1, 1, -1)
            index = nearest_1d(positions, [size], scale).view(-1).long()
            res = self._handle_index_select(res, 2 + axis, index, out=args[-1] if axis == rank - 1 else None)
        return res


__all__ = ["_CompositeOpsMixin"]
