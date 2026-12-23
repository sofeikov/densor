"""Elementwise, reduction, arange, cumsum, cat, and index_select handlers."""

from __future__ import annotations

import math
import os
import threading
from typing import Any

import torch

from ..enums import (
    Backend,
    BinaryOp,
    IndexSelectMode,
    ReduceOp,
    RpcCommand,
    TernaryOp,
    UnaryOp,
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
    _BINARY_DTYPE_ALIGN_OPS,
    _BINARY_TO_SCALAR_UNARY,
    _BOOL_OUT_BINARY_OPS,
    _BOOL_OUT_UNARY_OPS,
    _FLOAT_ONLY_UNARY_OPS,
    _NO_INTEGER_UNARY_OPS,
    _SCALAR_UNARY_OPS,
    ShardSpec,
    _check_index_range,
    _is_densor,
    _normalize_dims,
    _num_elements,
)

logger = get_logger(__name__)


class _ElementwiseOpsMixin(_CollectivesOpsMixin):
    """Elementwise, reduction, and tensor-shaping op handlers."""

    @staticmethod
    def _promoted_operand(t: torch.Tensor, op: UnaryOp, kwargs: dict[str, Any]) -> torch.Tensor:
        """Cast an integer operand to the type in which PyTorch computes the operation.

        For example, PyTorch computes ``torch.tensor([1, 2]) + 0.5`` in ``float32``.

        Args:
            t: Operand.
            op: Worker ``UNARY`` operation enum.
            kwargs: Parameters of the operation.

        Returns:
            ``t``, or a copy with another type.
        """
        if t.is_floating_point() or op in _NO_INTEGER_UNARY_OPS or kwargs.get("rounding_mode") is not None:
            return t
        dtype = t.dtype
        if op in (UnaryOp.ADD_SCALAR, UnaryOp.SUB_SCALAR, UnaryOp.MUL_SCALAR, UnaryOp.DIV_SCALAR, UnaryOp.POW_SCALAR):
            dtype = torch.result_type(t, kwargs["scalar"])
        if op in _FLOAT_ONLY_UNARY_OPS and not dtype.is_floating_point:
            dtype = torch.get_default_dtype()
        return t.to(dtype)


    def _handle_unary(
        self,
        t: torch.Tensor,
        op: UnaryOp,
        inplace: bool = False,
        out: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | None:
        """Execute a distributed elementwise unary or scalar-argument op on shards.

        Args:
            t: Input densor tensor.
            op: Worker ``UNARY`` operation enum.
            inplace: Modify ``t`` in place when ``True``.
            out: Optional destination ``out=`` tensor.
            **kwargs: Additional scalar/keyword parameters for the op.

        Returns:
            Output densor tensor, or ``None`` when preconditions require CPU fallback.
        """
        if t.dtype in FP8_DTYPES and op != UnaryOp.CAST:
            return None
        if not inplace:
            t = self._promoted_operand(t, op, kwargs)
        views = self._resolve_shard_views(t)
        if views is None and not inplace:
            t = self._materialize_densor(t)
            views = self._resolve_shard_views(t)
        if views is None:
            return None
        entry = self._get_entry(t)
        if op in _FLOAT_ONLY_UNARY_OPS and not t.is_floating_point():
            if not (op == UnaryOp.DIV_SCALAR and kwargs.get("rounding_mode") is not None):
                return None
        if op in (UnaryOp.NEG, UnaryOp.SIGN, UnaryOp.REMAINDER_SCALAR) and t.dtype == torch.bool:
            return None
        if op in (
            UnaryOp.BITWISE_NOT,
            UnaryOp.BITWISE_AND_SCALAR,
            UnaryOp.BITWISE_OR_SCALAR,
            UnaryOp.BITWISE_XOR_SCALAR,
        ) and t.is_floating_point():
            return None
        if op in _SCALAR_UNARY_OPS:
            scalar = kwargs["scalar"]
            if op in (
                UnaryOp.BITWISE_AND_SCALAR,
                UnaryOp.BITWISE_OR_SCALAR,
                UnaryOp.BITWISE_XOR_SCALAR,
            ) and isinstance(scalar, float):
                return None
            if op == UnaryOp.DIV_SCALAR and kwargs.get("rounding_mode") is None:
                if torch.result_type(t, scalar) != t.dtype:
                    return None
            elif op in (UnaryOp.ADD_SCALAR, UnaryOp.SUB_SCALAR, UnaryOp.MUL_SCALAR):
                if torch.result_type(t, scalar) != t.dtype:
                    return None
            elif inplace and torch.result_type(t, scalar) != t.dtype:
                return None
            if "alpha" in kwargs and torch.result_type(t, kwargs["alpha"]) != t.dtype:
                return None
            if op == UnaryOp.POW_SCALAR and t.dtype == torch.int64 and isinstance(scalar, int) and scalar < 0:
                return None
        if op == UnaryOp.CLAMP and not t.is_floating_point():
            if isinstance(kwargs.get("min"), float) or isinstance(kwargs.get("max"), float):
                return None
        if op in (UnaryOp.TRIL, UnaryOp.TRIU) and t.ndim < 2:
            return None

        if op in _BOOL_OUT_UNARY_OPS:
            out_dtype = torch.bool
        elif op in (UnaryOp.FLOOR_DIVIDE_SCALAR, UnaryOp.REMAINDER_SCALAR, UnaryOp.DIV_SCALAR):
            out_dtype = torch.result_type(t, kwargs["scalar"])
            if op == UnaryOp.DIV_SCALAR and kwargs.get("rounding_mode") is None and not out_dtype.is_floating_point:
                out_dtype = torch.get_default_dtype()
        else:
            out_dtype = t.dtype
        shape_t = tuple(int(d) for d in t.shape)
        if inplace:
            if not self._is_base_view(t, entry):
                return None
            out_views = self._shards_to_views(entry.shards)
        elif out is not None:
            out_views_opt = self._resolve_out_views(views, out, shape_t, out_dtype, input_sids={entry.storage_id})
            if out_views_opt is None:
                return None
            out_views = out_views_opt
        else:
            out_shards = self._make_shards_from_views(views)
            out_views = self._shards_to_views(out_shards)
        owner_pid = os.getpid()
        items = [
            (
                v["shard"].worker_idx,
                {
                    "cmd": RpcCommand.UNARY,
                    "in_id": v["shard"].shard_id,
                    "out_id": ov["shard"].shard_id,
                    "in_view": v["view"],
                    "out_view": ov["view"],
                    "op": op,
                    "inplace": inplace,
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": ov["start"],
                    "end": ov["end"],
                    **kwargs,
                },
                b"",
            )
            for v, ov in zip(views, out_views, strict=True)
        ]
        if op in (UnaryOp.TRIL, UnaryOp.TRIU) and t.ndim == 2:
            # Row 0 of a shard is row ``start`` of the matrix, so the diagonal moves by ``start``.
            for _, req, _ in items:
                req["diagonal"] = int(req.get("diagonal", 0)) + int(req["start"])
        self._dispatch_rpc(items, fire_and_forget=True)
        if inplace:
            return t
        if out is not None:
            return out
        return self._wrap_shards(shape_t, out_dtype, [ov["shard"] for ov in out_views])


    def _colocated_small_view(
        self,
        ref: torch.Tensor,
        ref_views: list[dict[str, Any]],
        small: torch.Tensor,
        small_views: list[dict[str, Any]] | None,
        op: BinaryOp,
        *,
        inplace: bool,
    ) -> dict[str, Any] | None:
        """Return the shard view of a broadcast operand that the worker can read by shard ID.

        Args:
            ref: Large operand that defines the output layout.
            ref_views: Resolved shard views of ``ref``.
            small: Broadcast operand.
            small_views: Resolved shard views of ``small``, or ``None`` for a CPU tensor.
            op: Worker ``BINARY`` operation enum.
            inplace: Whether the op writes into ``ref``.

        Returns:
            Single shard view of ``small`` on the worker of ``ref``, or ``None`` when the
            value must travel in the request payload.
        """
        if small_views is None or len(small_views) != 1 or len(ref_views) != 1:
            return None
        if small_views[0]["shard"].worker_idx != ref_views[0]["shard"].worker_idx:
            return None
        if small.dtype != ref.dtype and op != BinaryOp.MASKED_FILL_SCALAR and op not in _BINARY_DTYPE_ALIGN_OPS:
            return None
        if inplace and self._get_entry(ref).storage_id == self._get_entry(small).storage_id:
            return None
        return small_views[0]


    def _handle_binary(
        self,
        a: Any,
        b: Any,
        op: BinaryOp,
        inplace: bool = False,
        alpha: Any = 1,
        threshold: Any = None,
        weight: Any = None,
        approximate: str = "none",
        rounding_mode: str | None = None,
        value: Any = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute a distributed elementwise binary operation on matching or broadcast shards.

        Args:
            a: Left-hand operand tensor or scalar.
            b: Right-hand operand tensor or scalar.
            op: Worker ``BINARY`` operation enum.
            inplace: Modify ``a`` in place when ``True``.
            alpha: Optional scaling multiplier for ``add``/``sub``.
            threshold: Optional threshold scalar for ``threshold_backward``.
            weight: Optional interpolation scalar for ``lerp_scalar``.
            approximate: GELU approximation mode for ``gelu_backward``.
            rounding_mode: Optional division rounding mode (``"floor"`` / ``"trunc"``).
            value: Fill scalar value for ``masked_fill_scalar``.
            out: Optional destination ``out=`` tensor.

        Returns:
            Output densor tensor, or ``None`` when CPU fallback is required.
        """
        a_is_d = _is_densor(a)
        b_is_d = _is_densor(b)
        if not a_is_d and not b_is_d:
            return None

        if a_is_d and isinstance(b, (int, float, bool)):
            if op in (BinaryOp.ADD, BinaryOp.SUB):
                return self._handle_unary(a, _BINARY_TO_SCALAR_UNARY[op], inplace=inplace, out=out, scalar=b, alpha=alpha)
            if op == BinaryOp.DIV:
                extra = {"rounding_mode": rounding_mode} if rounding_mode is not None else {}
                return self._handle_unary(a, UnaryOp.DIV_SCALAR, inplace=inplace, out=out, scalar=b, **extra)
            if op in (
                BinaryOp.MUL,
                BinaryOp.FLOOR_DIVIDE,
                BinaryOp.REMAINDER,
                BinaryOp.BITWISE_AND,
                BinaryOp.BITWISE_OR,
                BinaryOp.BITWISE_XOR,
            ):
                return self._handle_unary(a, _BINARY_TO_SCALAR_UNARY[op], inplace=inplace, out=out, scalar=b)
        if not inplace and b_is_d and isinstance(a, (int, float, bool)):
            if op in (
                BinaryOp.ADD,
                BinaryOp.MUL,
                BinaryOp.BITWISE_AND,
                BinaryOp.BITWISE_OR,
                BinaryOp.BITWISE_XOR,
            ):
                if op == BinaryOp.ADD:
                    return self._handle_unary(b, UnaryOp.ADD_SCALAR, inplace=False, out=out, scalar=a, alpha=alpha)
                return self._handle_unary(b, _BINARY_TO_SCALAR_UNARY[op], inplace=False, out=out, scalar=a)
            if op in (BinaryOp.SUB, BinaryOp.DIV, BinaryOp.FLOOR_DIVIDE, BinaryOp.REMAINDER, BinaryOp.POW):
                a_dt = (
                    b.dtype
                    if isinstance(a, (int, float)) and not isinstance(a, bool) and torch.result_type(b, a) == b.dtype
                    else None
                )
                a = torch.tensor(a, dtype=a_dt)

        if isinstance(a, torch.Tensor):
            if a.dtype in FP8_DTYPES:
                return None
            a_dtype = a.dtype
        else:
            return None

        if isinstance(b, torch.Tensor):
            if b.dtype in FP8_DTYPES:
                return None
            b_dtype = b.dtype
        else:
            return None

        if op == BinaryOp.MASKED_FILL_SCALAR:
            if not a_is_d or b_dtype not in (torch.bool, torch.uint8):
                return None
        if op in (BinaryOp.BITWISE_AND, BinaryOp.BITWISE_OR, BinaryOp.BITWISE_XOR):
            if a.is_floating_point() or b.is_floating_point():
                return None
        if op == BinaryOp.REMAINDER and (a_dtype == torch.bool or b_dtype == torch.bool):
            return None
        if op == BinaryOp.DIV and not inplace and rounding_mode is None and not (a.is_floating_point() or b.is_floating_point()):
            a, b = a.to(torch.get_default_dtype()), b.to(torch.get_default_dtype())
            a_dtype, b_dtype = a.dtype, b.dtype
        if op in (BinaryOp.ADD, BinaryOp.SUB) and isinstance(alpha, float) and not (a.is_floating_point() or b.is_floating_point()):
            return None
        if op == BinaryOp.SUB and a_dtype == torch.bool:
            return None

        if op in _BOOL_OUT_BINARY_OPS:
            res_dtype = torch.bool
        elif op == BinaryOp.MASKED_FILL_SCALAR:
            res_dtype = a_dtype
        else:
            res_dtype = torch.result_type(a, b)
        if inplace and res_dtype != a_dtype:
            return None

        a_views = self._resolve_shard_views(a) if a_is_d else None
        if a_is_d and a_views is None and not inplace:
            a = self._materialize_densor(a)
            a_views = self._resolve_shard_views(a)
        b_views = self._resolve_shard_views(b) if b_is_d else None
        if b_is_d and b_views is None:
            b = self._materialize_densor(b)
            b_views = self._resolve_shard_views(b)
        a_shape = tuple(int(d) for d in a.shape)
        b_shape = tuple(int(d) for d in b.shape)
        owner_pid = os.getpid()

        def _extra_bin_fields() -> dict[str, Any]:
            """Build optional scalar/mode RPC fields for ``RpcCommand.BINARY``."""
            extra: dict[str, Any] = {
                "alpha": alpha,
                "threshold": threshold,
                "weight": weight,
                "approximate": approximate,
            }
            if rounding_mode is not None:
                extra["rounding_mode"] = rounding_mode
            if op == BinaryOp.MASKED_FILL_SCALAR:
                extra["value"] = value
            return extra

        # Case 1: both are densor tensors with matching dim-0 shard splits (exact shape or trailing broadcast)
        if (
            a_views is not None
            and b_views is not None
            and len(a_shape) == len(b_shape) >= 1
            and a_shape[0] == b_shape[0]
            and (not inplace or res_dtype == a_dtype)
            and self._views_match_split(a_views, b_views)
        ):
            try:
                out_shape = tuple(int(d) for d in torch.broadcast_shapes(a_shape, b_shape))
            except RuntimeError:
                out_shape = ()
            if out_shape and out_shape[0] == a_shape[0] and (not inplace or out_shape == a_shape):
                a_entry = self._get_entry(a)
                b_entry = self._get_entry(b)
                if inplace:
                    if not (
                        self._is_base_view(a, a_entry)
                        or (op == BinaryOp.MASKED_FILL_SCALAR and self._is_non_overlapping_strided(a))
                    ):
                        return None
                    out_views = a_views if op == BinaryOp.MASKED_FILL_SCALAR else self._shards_to_views(a_entry.shards)
                elif out is not None:
                    out_views_opt = self._resolve_out_views(
                        a_views, out, out_shape, res_dtype, input_sids={a_entry.storage_id, b_entry.storage_id}
                    )
                    if out_views_opt is None:
                        return None
                    out_views = out_views_opt
                else:
                    out_shards = self._make_shards_from_views(a_views)
                    out_views = self._shards_to_views(out_shards)
                extra_fields = _extra_bin_fields()
                items = [
                    (
                        va["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.BINARY,
                            "a_id": va["shard"].shard_id,
                            "b_id": vb["shard"].shard_id,
                            "a_view": va["view"],
                            "b_view": vb["view"],
                            "out_id": vo["shard"].shard_id,
                            "out_view": vo["view"],
                            "op": op,
                            "inplace": inplace,
                            **extra_fields,
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": vo["start"],
                            "end": vo["end"],
                        },
                        b"",
                    )
                    for va, vb, vo in zip(a_views, b_views, out_views, strict=True)
                ]
                self._dispatch_rpc(items, fire_and_forget=True)
                if inplace:
                    return a
                if out is not None:
                    return out
                return self._wrap_shards(out_shape, res_dtype, [vo["shard"] for vo in out_views])

        # Case 1b: both are densor tensors with equal dim-0 size but mismatched worker shard splits
        if (
            a_views is not None
            and b_views is not None
            and len(a_shape) == len(b_shape) >= 1
            and a_shape[0] == b_shape[0]
            and (not inplace or res_dtype == a_dtype)
            and not self._views_match_split(a_views, b_views)
        ):
            try:
                out_shape = tuple(int(d) for d in torch.broadcast_shapes(a_shape, b_shape))
            except RuntimeError:
                out_shape = ()
            if out_shape and out_shape[0] == a_shape[0] and (not inplace or out_shape == a_shape):
                a_entry = self._get_entry(a)
                b_entry = self._get_entry(b)
                sids = {a_entry.storage_id, b_entry.storage_id}
                use_a_ref = True
                out_views_opt = None
                if inplace:
                    if not (
                        self._is_base_view(a, a_entry)
                        or (op == BinaryOp.MASKED_FILL_SCALAR and self._is_non_overlapping_strided(a))
                    ):
                        return None
                    out_views = a_views if op == BinaryOp.MASKED_FILL_SCALAR else self._shards_to_views(a_entry.shards)
                elif out is not None:
                    out_views_opt = self._resolve_out_views(a_views, out, out_shape, res_dtype, input_sids=sids)
                    if out_views_opt is None:
                        out_views_opt = self._resolve_out_views(b_views, out, out_shape, res_dtype, input_sids=sids)
                        if out_views_opt is None:
                            return None
                        use_a_ref = False
                    out_views = out_views_opt
                else:
                    use_a_ref = len(a_views) >= len(b_views)
                    ref_views = a_views if use_a_ref else b_views
                    out_shards = self._make_shards_from_views(ref_views)
                    out_views = self._shards_to_views(out_shards)

                ref_views = a_views if use_a_ref else b_views
                other_cpu = self._gather_cpu_tensor(b if use_a_ref else a)
                extra_fields = _extra_bin_fields()
                items = []
                for rv, vo in zip(ref_views, out_views, strict=True):
                    other_sl = other_cpu[int(rv["start"]) : int(rv["end"])].contiguous()
                    other_raw = pack_tensor(other_sl)
                    req_d: dict[str, Any] = {
                        "cmd": RpcCommand.BINARY,
                        "out_id": vo["shard"].shard_id,
                        "out_view": vo["view"],
                        "op": op,
                        "inplace": inplace,
                        **extra_fields,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": vo["start"],
                        "end": vo["end"],
                    }
                    if use_a_ref:
                        req_d["a_id"] = rv["shard"].shard_id
                        req_d["a_view"] = rv["view"]
                        req_d["b_id"] = None
                        req_d["b_shape"] = list(other_sl.shape)
                        req_d["b_dtype"] = dtype_to_name(other_sl.dtype)
                    else:
                        req_d["a_id"] = None
                        req_d["a_shape"] = list(other_sl.shape)
                        req_d["a_dtype"] = dtype_to_name(other_sl.dtype)
                        req_d["b_id"] = rv["shard"].shard_id
                        req_d["b_view"] = rv["view"]
                    items.append((rv["shard"].worker_idx, req_d, other_raw))
                self._dispatch_rpc(items, fire_and_forget=True)
                if inplace:
                    return a
                if out is not None:
                    return out
                return self._wrap_shards(out_shape, res_dtype, [vo["shard"] for vo in out_views])

        # Case 2: `a` is sharded and `b` is a CPU tensor or small broadcastable tensor
        if (
            a_views is not None
            and self._can_broadcast_small(a_shape, b, allow_expand_trailing=not inplace)
            and (not inplace or res_dtype == a_dtype)
        ):
            try:
                out_shape = tuple(int(d) for d in torch.broadcast_shapes(a_shape, b_shape))
            except RuntimeError:
                return None
            if len(out_shape) == len(a_shape) and out_shape[:1] == a_shape[:1] and (not inplace or out_shape == a_shape):
                a_entry = self._get_entry(a)
                out_dt = res_dtype
                if inplace:
                    if not (
                        self._is_base_view(a, a_entry)
                        or (op == BinaryOp.MASKED_FILL_SCALAR and self._is_non_overlapping_strided(a))
                    ):
                        return None
                    out_views = a_views if op == BinaryOp.MASKED_FILL_SCALAR else self._shards_to_views(a_entry.shards)
                elif out is not None:
                    sids = {a_entry.storage_id} | ({self._get_entry(b).storage_id} if b_is_d else set())
                    out_views_opt = self._resolve_out_views(a_views, out, out_shape, out_dt, input_sids=sids)
                    if out_views_opt is None:
                        return None
                    out_views = out_views_opt
                else:
                    out_shards = self._make_shards_from_views(a_views)
                    out_views = self._shards_to_views(out_shards)

                b_raw = b""
                b_ref = self._colocated_small_view(a, a_views, b, b_views, op, inplace=inplace)
                if b_ref is not None:
                    b_fields: dict[str, Any] = {"b_id": b_ref["shard"].shard_id, "b_view": b_ref["view"]}
                else:
                    b_cpu = self._gather_cpu_tensor(b) if b_is_d else b.detach().to(Backend.CPU)
                    if len(b_shape) == len(a_shape) > 0 and b_shape[0] != 1 and b.stride()[0] == 0:
                        b_cpu = b_cpu[:1].contiguous()
                    if b_cpu.dtype != a_dtype and op in _BINARY_DTYPE_ALIGN_OPS and res_dtype == a_dtype:
                        if b_cpu.numel() == 1 or b_cpu.dtype == a_dtype or torch.result_type(a, b_cpu) == a_dtype:
                            b_cpu = b_cpu.to(dtype=a_dtype)
                    b_raw = pack_tensor(b_cpu)
                    b_fields = {"b_id": None, "b_shape": list(b_cpu.shape), "b_dtype": dtype_to_name(b_cpu.dtype)}
                extra_fields = _extra_bin_fields()
                items = [
                    (
                        va["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.BINARY,
                            "a_id": va["shard"].shard_id,
                            "a_view": va["view"],
                            **b_fields,
                            "out_id": vo["shard"].shard_id,
                            "out_view": vo["view"],
                            "op": op,
                            "inplace": inplace,
                            **extra_fields,
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": vo["start"],
                            "end": vo["end"],
                        },
                        b_raw,
                    )
                    for va, vo in zip(a_views, out_views, strict=True)
                ]
                self._dispatch_rpc(items, fire_and_forget=True)
                if inplace:
                    return a
                if out is not None:
                    return out
                return self._wrap_shards(out_shape, out_dt, [vo["shard"] for vo in out_views])

        # Case 3: `b` is sharded and `a` is a CPU tensor or small broadcastable tensor
        if (
            not inplace
            and b_views is not None
            and self._can_broadcast_small(b_shape, a, allow_expand_trailing=True)
        ):
            try:
                out_shape = tuple(int(d) for d in torch.broadcast_shapes(a_shape, b_shape))
            except RuntimeError:
                return None
            if len(out_shape) == len(b_shape) and out_shape[:1] == b_shape[:1]:
                b_entry = self._get_entry(b)
                out_dt = res_dtype
                if out is not None:
                    sids = {b_entry.storage_id} | ({self._get_entry(a).storage_id} if a_is_d else set())
                    out_views_opt = self._resolve_out_views(b_views, out, out_shape, out_dt, input_sids=sids)
                    if out_views_opt is None:
                        return None
                    out_views = out_views_opt
                else:
                    out_shards = self._make_shards_from_views(b_views)
                    out_views = self._shards_to_views(out_shards)

                a_raw = b""
                a_ref = self._colocated_small_view(b, b_views, a, a_views, op, inplace=False)
                if a_ref is not None:
                    a_fields: dict[str, Any] = {"a_id": a_ref["shard"].shard_id, "a_view": a_ref["view"]}
                else:
                    a_cpu = self._gather_cpu_tensor(a) if a_is_d else a.detach().to(Backend.CPU)
                    if len(a_shape) == len(b_shape) > 0 and a_shape[0] != 1 and a.stride()[0] == 0:
                        a_cpu = a_cpu[:1].contiguous()
                    if a_cpu.dtype != b_dtype and op in _BINARY_DTYPE_ALIGN_OPS and res_dtype == b_dtype:
                        if a_cpu.numel() == 1 or torch.result_type(a_cpu, b) == b_dtype:
                            a_cpu = a_cpu.to(dtype=b_dtype)
                    a_raw = pack_tensor(a_cpu)
                    a_fields = {"a_id": None, "a_shape": list(a_cpu.shape), "a_dtype": dtype_to_name(a_cpu.dtype)}
                extra_fields = _extra_bin_fields()
                items = [
                    (
                        vb["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.BINARY,
                            **a_fields,
                            "b_id": vb["shard"].shard_id,
                            "b_view": vb["view"],
                            "out_id": vo["shard"].shard_id,
                            "out_view": vo["view"],
                            "op": op,
                            "inplace": False,
                            **extra_fields,
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": vo["start"],
                            "end": vo["end"],
                        },
                        a_raw,
                    )
                    for vb, vo in zip(b_views, out_views, strict=True)
                ]
                self._dispatch_rpc(items, fire_and_forget=True)
                if out is not None:
                    return out
                return self._wrap_shards(out_shape, out_dt, [vo["shard"] for vo in out_views])

        return None


    def _worker_broadcasts(
        self, ref_views: list[dict[str, Any]], shape: tuple[int, ...], x: torch.Tensor, views: list[dict[str, Any]]
    ) -> bool:
        """Return whether each worker holds the part of an operand that its rows of the result need.

        For example, a causal mask ``[1, 1, S, S]`` on the worker of the scores ``[B, H, S, S]`` stays there.

        Args:
            ref_views: Shard views that give the rows of each worker.
            shape: Shape of the result.
            x: Operand with a smaller shape.
            views: Shard views of ``x``.

        Returns:
            ``True`` when the worker can broadcast the operand itself.
        """
        if len(ref_views) == len(views) == 1:
            return int(ref_views[0]["shard"].worker_idx) == int(views[0]["shard"].worker_idx)
        return x.ndim == len(shape) and int(x.shape[0]) == shape[0] and self._views_match_split(ref_views, views)


    def _handle_ternary(
        self,
        a: Any,
        b: Any,
        c: Any,
        op: TernaryOp,
        *,
        inplace: bool = False,
        value: Any = 1,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute distributed elementwise ternary ops (``addcmul``, ``addcdiv``, ``where``).

        Args:
            a: First operand (or condition for ``where``).
            b: Second operand (or ``self`` branch for ``where``).
            c: Third operand (or ``other`` branch for ``where``).
            op: Worker ``TERNARY`` operation enum.
            inplace: Mutate ``a`` in place when ``True``.
            value: Scalar multiplier for ``addcmul``/``addcdiv``.
            out: Optional destination ``out=`` tensor.

        Returns:
            Output densor tensor, or ``None`` if CPU fallback is needed.
        """
        if op == TernaryOp.WHERE:
            # A number has no type of its own, so it takes the type of the result.
            if isinstance(b, (int, float)) and isinstance(c, torch.Tensor):
                b = torch.tensor(b, dtype=torch.result_type(c, b))
            elif isinstance(c, (int, float)) and isinstance(b, torch.Tensor):
                c = torch.tensor(c, dtype=torch.result_type(b, c))
        ops = (a, b, c)
        if not any(_is_densor(x) for x in ops):
            return None
        if not all(isinstance(x, torch.Tensor) for x in ops):
            return None
        if any(x.dtype in FP8_DTYPES for x in ops):
            return None

        target_shape = tuple(int(d) for d in torch.broadcast_shapes(a.shape, b.shape, c.shape))
        res_dtype = (
            torch.result_type(b, c)
            if op == TernaryOp.WHERE
            else torch.promote_types(a.dtype, torch.result_type(b, c))
        )
        if inplace and res_dtype != a.dtype:
            return None
        # An expanded dimension repeats one value, for example in the gradient of a sum. The worker repeats it.
        compact = tuple(x[tuple(slice(0, 1 if st == 0 else None) for st in x.stride())] if 0 in x.stride() else x for x in ops)
        if tuple(torch.broadcast_shapes(*(x.shape for x in compact))) == target_shape:
            ops = compact

        resolved: list[list[dict[str, Any]] | None] = []
        ref_views: list[dict[str, Any]] | None = None
        input_sids: set[int] = set()
        for x in ops:
            if _is_densor(x):
                input_sids.add(self._get_entry(x).storage_id)
                vx = self._resolve_shard_views(x)
            else:
                vx = None
            resolved.append(vx)
            if vx is not None and tuple(int(d) for d in x.shape) == target_shape:
                if ref_views is None:
                    ref_views = vx
                elif not self._views_match_split(ref_views, vx):
                    return None

        if ref_views is None:
            # No operand has the shape of the result, so the largest one that can be expanded gives the layout.
            for x in sorted(ops, key=torch.Tensor.numel, reverse=True):
                ref_views = self._resolve_shard_views(x.expand(target_shape)) if _is_densor(x) else None
                if ref_views is not None:
                    break
        if ref_views is None:
            return None
        if inplace and (not _is_densor(a) or not self._is_base_view(a, self._get_entry(a))):
            return None

        per_op_payloads: list[tuple[bool, list[dict[str, Any]] | None, bytes, list[int] | None, str | None]] = []
        for idx_op, (x, vx) in enumerate(zip(ops, resolved, strict=True)):
            x_shape = tuple(int(d) for d in x.shape)
            if vx is not None and (x_shape == target_shape or self._worker_broadcasts(ref_views, target_shape, x, vx)):
                per_op_payloads.append((True, vx, b"", None, None))
            elif self._can_broadcast_small(target_shape, x):
                x_cpu = self._gather_cpu_tensor(x) if _is_densor(x) else x.detach().to(Backend.CPU)
                if op == TernaryOp.WHERE and idx_op > 0 and x_cpu.dtype != res_dtype:
                    x_cpu = x_cpu.to(dtype=res_dtype)
                elif op in (TernaryOp.ADDCMUL, TernaryOp.ADDCDIV) and x_cpu.dtype != res_dtype:
                    x_cpu = x_cpu.to(dtype=res_dtype)
                raw = pack_tensor(x_cpu)
                per_op_payloads.append((False, None, raw, list(x_cpu.shape), dtype_to_name(x_cpu.dtype)))
            else:
                return None

        if inplace:
            out_views = self._shards_to_views(self._get_entry(a).shards)
        elif out is not None:
            out_views_opt = self._resolve_out_views(ref_views, out, target_shape, res_dtype, input_sids=input_sids)
            if out_views_opt is None:
                return None
            out_views = out_views_opt
        else:
            out_shards = self._make_shards_from_views(ref_views)
            out_views = self._shards_to_views(out_shards)

        payload_buf = b"".join(p[2] for p in per_op_payloads if not p[0])
        owner_pid = os.getpid()
        names = ("a", "b", "c")
        items = []
        for w_idx, ov in enumerate(out_views):
            out_sh = ov["shard"]
            req: dict[str, Any] = {
                "cmd": RpcCommand.TERNARY,
                "op": op,
                "out_id": out_sh.shard_id,
                "out_view": ov["view"],
                "inplace": inplace,
                "value": value,
                "session_id": self.session_id,
                "owner_pid": owner_pid,
                "start": ov["start"],
                "end": ov["end"],
            }
            for nm, (is_sh, vx, raw, sh_list, dt_name) in zip(names, per_op_payloads, strict=True):
                if is_sh:
                    assert vx is not None
                    req[f"{nm}_id"] = vx[w_idx]["shard"].shard_id
                    req[f"{nm}_view"] = vx[w_idx]["view"]
                else:
                    req[f"{nm}_id"] = None
                    req[f"{nm}_nbytes"] = len(raw)
                    req[f"{nm}_shape"] = sh_list
                    req[f"{nm}_dtype"] = dt_name
            items.append((int(ref_views[w_idx]["shard"].worker_idx), req, payload_buf))

        self._dispatch_rpc(items, fire_and_forget=True)
        if inplace:
            return a
        if out is not None:
            return out
        return self._wrap_shards(target_shape, res_dtype, [ov["shard"] for ov in out_views])


    def _handle_reduce(
        self,
        t: torch.Tensor,
        op: ReduceOp,
        dim: list[int] | int | None = None,
        keepdim: bool = False,
        dtype: torch.dtype | int | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute distributed reductions across dimension 0, non-sharded dims, or full tensor.

        Args:
            t: Input densor tensor.
            op: Worker ``REDUCE`` operation enum.
            dim: Dimension(s) to reduce, or ``None`` for full reduction.
            keepdim: Retain reduced dimensions of size 1 when ``True``.
            dtype: Optional output dtype override.
            out: Optional preallocated output tensor.

        Returns:
            Reduced densor tensor, or ``None`` when CPU fallback is required.
        """
        if t.dtype in FP8_DTYPES:
            return None
        views = self._resolve_shard_views(t)
        if views is None:
            return None
        t_entry = self._get_entry(t)

        norm_dims = _normalize_dims(dim, t.ndim)
        if norm_dims is not None and len(norm_dims) == 0:
            norm_dims = list(range(t.ndim)) if t.ndim > 0 else None
        if norm_dims is not None:
            norm_dims = sorted(set(norm_dims))
        dtype_norm = normalize_dtype(dtype) if dtype is not None else None
        dt_str = dtype_to_name(dtype_norm) if dtype_norm is not None else None
        bool_out_reduce = op in (ReduceOp.ALL, ReduceOp.ANY)

        # Non-dim-0 reduction on multi-shard (or single-shard): keep output distributed on workers!
        if norm_dims is not None and 0 not in norm_dims and len(t.shape) >= 1:
            t_shape = tuple(int(d) for d in t.shape)
            if keepdim:
                out_shape = tuple(1 if i in norm_dims else s for i, s in enumerate(t_shape))
            else:
                out_shape = tuple(s for i, s in enumerate(t_shape) if i not in norm_dims)
            out_dtype = torch.bool if bool_out_reduce else (dtype_norm if dtype_norm is not None else t.dtype)
            if out is not None:
                out_views_opt = self._resolve_out_views(
                    views, out, out_shape, out_dtype, input_sids={t_entry.storage_id}
                )
                if out_views_opt is None:
                    return None
                out_views = out_views_opt
            else:
                out_shards = self._make_shards_from_views(views)
                out_views = self._shards_to_views(out_shards)
            owner_pid = os.getpid()
            items = [
                (
                    v["shard"].worker_idx,
                    {
                        "cmd": RpcCommand.REDUCE_TO_SHARD,
                        "in_id": v["shard"].shard_id,
                        "in_view": v["view"],
                        "out_id": ov["shard"].shard_id,
                        "out_view": ov["view"],
                        "op": op,
                        "dim": norm_dims,
                        "keepdim": keepdim,
                        "dtype": dt_str,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": ov["start"],
                        "end": ov["end"],
                    },
                    b"",
                )
                for v, ov in zip(views, out_views, strict=True)
            ]
            self._dispatch_rpc(items, fire_and_forget=True)
            if out is not None:
                return out
            return self._wrap_shards(out_shape, out_dtype, [ov["shard"] for ov in out_views])

        # Single-shard full or dim-0 reduction
        if len(views) == 1:
            v = views[0]
            if out is not None:
                # Compute expected output shape cleanly
                t_shape = tuple(int(d) for d in t.shape)
                if norm_dims is None:
                    exp_shape: tuple[int, ...] = ()
                elif keepdim:
                    exp_shape = tuple(1 if i in norm_dims else s for i, s in enumerate(t_shape))
                else:
                    exp_shape = tuple(s for i, s in enumerate(t_shape) if i not in norm_dims)
                exp_dtype = torch.bool if bool_out_reduce else (dtype_norm if dtype_norm is not None else t.dtype)
                if not _is_densor(out) or out.dtype != exp_dtype:
                    return None
                out_entry = self._rebind_if_resized(out, self._get_entry(out))
                if self._is_base_view(out, out_entry):
                    if tuple(int(d) for d in out.shape) != exp_shape:
                        out.resize_(list(exp_shape))
                        new_sh = [ShardSpec(worker_idx=v["shard"].worker_idx, shard_id=next(self._shard_counter), start=0, end=exp_shape[0] if exp_shape else 0)]
                        out_entry = self._register_entry(out_entry.storage_id, exp_shape, dtype_to_name(exp_dtype), new_sh)
                    if len(out_entry.shards) == 1 and out_entry.shards[0].worker_idx == v["shard"].worker_idx:
                        self._dispatch_rpc(
                            [
                                (
                                    v["shard"].worker_idx,
                                    {
                                        "cmd": RpcCommand.REDUCE_TO_SHARD,
                                        "in_id": v["shard"].shard_id,
                                        "in_view": v["view"],
                                        "out_id": out_entry.shards[0].shard_id,
                                        "out_view": None,
                                        "op": op,
                                        "dim": norm_dims,
                                        "keepdim": keepdim,
                                        "dtype": dt_str,
                                        "session_id": self.session_id,
                                        "owner_pid": os.getpid(),
                                        "start": out_entry.shards[0].start,
                                        "end": out_entry.shards[0].end,
                                    },
                                    b"",
                                )
                            ],
                            fire_and_forget=True,
                        )
                        return out
                elif tuple(int(d) for d in out.shape) == exp_shape and self._is_non_overlapping_strided(out):
                    out_views_1 = self._resolve_shard_views(out)
                    if out_views_1 is not None and len(out_views_1) == 1 and out_views_1[0]["shard"].worker_idx == v["shard"].worker_idx:
                        ov1 = out_views_1[0]
                        self._dispatch_rpc(
                            [
                                (
                                    v["shard"].worker_idx,
                                    {
                                        "cmd": RpcCommand.REDUCE_TO_SHARD,
                                        "in_id": v["shard"].shard_id,
                                        "in_view": v["view"],
                                        "out_id": ov1["shard"].shard_id,
                                        "out_view": ov1["view"],
                                        "op": op,
                                        "dim": norm_dims,
                                        "keepdim": keepdim,
                                        "dtype": dt_str,
                                        "session_id": self.session_id,
                                        "owner_pid": os.getpid(),
                                        "start": ov1["start"],
                                        "end": ov1["end"],
                                    },
                                    b"",
                                )
                            ],
                            fire_and_forget=True,
                        )
                        return out

            resp, raw = self._dispatch_rpc(
                [
                    (
                        v["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.REDUCE,
                            "in_id": v["shard"].shard_id,
                            "in_view": v["view"],
                            "op": op,
                            "dim": norm_dims,
                            "keepdim": keepdim,
                            "dtype": dt_str,
                        },
                        b"",
                    )
                ],
                fire_and_forget=False,
            )[0]
            res = unpack_tensor(raw, resp["shape"], resp["dtype"])
            if out is not None:
                return self._copy_cpu_to_out(res, out)
            return self._wrap_cpu_tensor(res)

        # Multi-shard full reduction or reduction touching dim 0
        if op in (ReduceOp.SUM, ReduceOp.MEAN) and self._p2p_ready() is not None:
            p2p_reduced = self._p2p_reduce_multi_shard(t, views, op, norm_dims, keepdim, dtype_norm, out=out)
            if p2p_reduced is not None:
                return p2p_reduced
        worker_op = ReduceOp.SUM if op == ReduceOp.MEAN else op
        worker_dim = norm_dims
        worker_keepdim = True if norm_dims is not None else False
        items = [
            (
                v["shard"].worker_idx,
                {
                    "cmd": RpcCommand.REDUCE,
                    "in_id": v["shard"].shard_id,
                    "in_view": v["view"],
                    "op": worker_op,
                    "dim": worker_dim,
                    "keepdim": worker_keepdim,
                    "dtype": dt_str,
                },
                b"",
            )
            for v in views
        ]
        results = self._dispatch_rpc(items, fire_and_forget=False)
        partials = [unpack_tensor(raw, resp["shape"], resp["dtype"]) for resp, raw in results]
        if norm_dims is None:
            stacked = torch.stack(partials)
            if worker_op == ReduceOp.SUM:
                res = stacked.sum(dtype=dtype_norm)
            elif worker_op == ReduceOp.AMAX:
                res = stacked.amax()
            elif worker_op == ReduceOp.AMIN:
                res = stacked.amin()
            elif worker_op == ReduceOp.ANY:
                res = stacked.any()
            else:
                res = stacked.all()
            if op == ReduceOp.MEAN:
                res = res / t.numel()
        else:
            cat = torch.cat(partials, dim=0)
            if worker_op == ReduceOp.SUM:
                res = cat.sum(dim=0, keepdim=True, dtype=dtype_norm)
            elif worker_op == ReduceOp.AMAX:
                res = cat.amax(dim=0, keepdim=True)
            elif worker_op == ReduceOp.AMIN:
                res = cat.amin(dim=0, keepdim=True)
            elif worker_op == ReduceOp.ANY:
                res = cat.any(dim=0, keepdim=True)
            else:
                res = cat.all(dim=0, keepdim=True)
            if op == ReduceOp.MEAN:
                denom = 1
                for d in norm_dims:
                    denom *= int(t.shape[d])
                res = res / denom
            if not keepdim:
                for d in sorted(norm_dims, reverse=True):
                    res = res.squeeze(d)
        if out is not None:
            return self._copy_cpu_to_out(res, out)
        return self._wrap_cpu_tensor(res)


    def _handle_argreduce(
        self,
        t: torch.Tensor,
        op: ReduceOp,
        dim: int | None = None,
        keepdim: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute distributed ``argmax`` or ``argmin`` reductions across worker shards.

        Args:
            t: Input densor tensor.
            op: ``ReduceOp.ARGMAX`` or ``ReduceOp.ARGMIN``.
            dim: Optional dimension index to reduce over (``None`` flattens first).
            keepdim: Retain reduced dimensions of size 1 when ``True``.
            out: Optional destination ``out=`` tensor (``int64``).

        Returns:
            ``int64`` index tensor on ``densor``, or ``None`` if CPU fallback is needed.
        """
        if not _is_densor(t) or t.numel() == 0 or t.dtype in FP8_DTYPES or t.dtype == torch.bool:
            return None
        views = self._resolve_shard_views(t)
        if views is None:
            return None
        t_entry = self._get_entry(t)
        t_shape = tuple(int(d) for d in t.shape)
        norm_dim = (int(dim) % t.ndim) if (dim is not None and t.ndim > 0) else dim
        if norm_dim is None:
            out_shape: tuple[int, ...] = tuple(1 for _ in t_shape) if keepdim else ()
        elif keepdim:
            out_shape = tuple(1 if i == norm_dim else s for i, s in enumerate(t_shape))
        else:
            out_shape = tuple(s for i, s in enumerate(t_shape) if i != norm_dim)

        # Non-dim-0 argmax/argmin: fully worker-local, zero gather!
        if norm_dim is not None and norm_dim != 0 and len(t_shape) >= 1:
            if out is not None:
                out_views_opt = self._resolve_out_views(
                    views, out, out_shape, torch.int64, input_sids={t_entry.storage_id}
                )
                if out_views_opt is None:
                    return None
                out_views = out_views_opt
            else:
                out_shards = self._make_shards_from_views(views)
                out_views = self._shards_to_views(out_shards)
            owner_pid = os.getpid()
            items = [
                (
                    v["shard"].worker_idx,
                    {
                        "cmd": RpcCommand.REDUCE_TO_SHARD,
                        "in_id": v["shard"].shard_id,
                        "in_view": v["view"],
                        "out_id": ov["shard"].shard_id,
                        "out_view": ov["view"],
                        "op": op,
                        "dim": norm_dim,
                        "keepdim": keepdim,
                        "dtype": None,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": ov["start"],
                        "end": ov["end"],
                    },
                    b"",
                )
                for v, ov in zip(views, out_views, strict=True)
            ]
            self._dispatch_rpc(items, fire_and_forget=True)
            if out is not None:
                return out
            return self._wrap_shards(out_shape, torch.int64, [ov["shard"] for ov in out_views])

        # Single-shard dim-0 or full argreduce
        if len(views) == 1:
            v = views[0]
            owner_pid = os.getpid()
            if out is None:
                out_sh = ShardSpec(
                    worker_idx=v["shard"].worker_idx,
                    shard_id=next(self._shard_counter),
                    start=0,
                    end=out_shape[0] if out_shape else 0,
                )
                self._dispatch_rpc(
                    [
                        (
                            v["shard"].worker_idx,
                            {
                                "cmd": RpcCommand.REDUCE_TO_SHARD,
                                "in_id": v["shard"].shard_id,
                                "in_view": v["view"],
                                "out_id": out_sh.shard_id,
                                "out_view": None,
                                "op": op,
                                "dim": norm_dim,
                                "keepdim": keepdim,
                                "dtype": None,
                                "session_id": self.session_id,
                                "owner_pid": owner_pid,
                                "start": out_sh.start,
                                "end": out_sh.end,
                            },
                            b"",
                        )
                    ],
                    fire_and_forget=True,
                )
                return self._wrap_shards(out_shape, torch.int64, [out_sh])
            if not _is_densor(out) or out.dtype != torch.int64:
                return None
            out_entry = self._rebind_if_resized(out, self._get_entry(out))
            if self._is_base_view(out, out_entry):
                if tuple(int(d) for d in out.shape) != out_shape:
                    out.resize_(list(out_shape))
                    new_sh = [
                        ShardSpec(
                            worker_idx=v["shard"].worker_idx,
                            shard_id=next(self._shard_counter),
                            start=0,
                            end=out_shape[0] if out_shape else 0,
                        )
                    ]
                    out_entry = self._register_entry(out_entry.storage_id, out_shape, "int64", new_sh)
                if len(out_entry.shards) == 1 and out_entry.shards[0].worker_idx == v["shard"].worker_idx:
                    self._dispatch_rpc(
                        [
                            (
                                v["shard"].worker_idx,
                                {
                                    "cmd": RpcCommand.REDUCE_TO_SHARD,
                                    "in_id": v["shard"].shard_id,
                                    "in_view": v["view"],
                                    "out_id": out_entry.shards[0].shard_id,
                                    "out_view": None,
                                    "op": op,
                                    "dim": norm_dim,
                                    "keepdim": keepdim,
                                    "dtype": None,
                                    "session_id": self.session_id,
                                    "owner_pid": owner_pid,
                                    "start": out_entry.shards[0].start,
                                    "end": out_entry.shards[0].end,
                                },
                                b"",
                            )
                        ],
                        fire_and_forget=True,
                    )
                    return out
            elif tuple(int(d) for d in out.shape) == out_shape and self._is_non_overlapping_strided(out):
                out_views_1 = self._resolve_shard_views(out)
                if out_views_1 is not None and len(out_views_1) == 1 and out_views_1[0]["shard"].worker_idx == v["shard"].worker_idx:
                    ov1 = out_views_1[0]
                    self._dispatch_rpc(
                        [
                            (
                                v["shard"].worker_idx,
                                {
                                    "cmd": RpcCommand.REDUCE_TO_SHARD,
                                    "in_id": v["shard"].shard_id,
                                    "in_view": v["view"],
                                    "out_id": ov1["shard"].shard_id,
                                    "out_view": ov1["view"],
                                    "op": op,
                                    "dim": norm_dim,
                                    "keepdim": keepdim,
                                    "dtype": None,
                                    "session_id": self.session_id,
                                    "owner_pid": owner_pid,
                                    "start": ov1["start"],
                                    "end": ov1["end"],
                                },
                                b"",
                            )
                        ],
                        fire_and_forget=True,
                    )
                    return out

        # Multi-shard dim-0 or full argreduce: gather per-shard (val, local_idx) pairs
        non_empty = [v for v in views if int(v["end"]) > int(v["start"])]
        if not non_empty:
            return None
        items = [
            (
                v["shard"].worker_idx,
                {
                    "cmd": RpcCommand.REDUCE,
                    "in_id": v["shard"].shard_id,
                    "in_view": v["view"],
                    "op": op,
                    "dim": norm_dim,
                    "with_values": True,
                },
                b"",
            )
            for v in non_empty
        ]
        results = self._dispatch_rpc(items, fire_and_forget=False)
        row_elems = _num_elements(t_shape[1:]) if len(t_shape) > 1 else 1
        val_list: list[torch.Tensor] = []
        idx_list: list[torch.Tensor] = []
        for v, (resp, raw) in zip(non_empty, results, strict=True):
            v_nb = int(resp["val_nbytes"])
            val_t = unpack_tensor(raw[:v_nb], resp["val_shape"], resp["val_dtype"])
            idx_t = unpack_tensor(raw[v_nb:], resp["idx_shape"], resp["idx_dtype"])
            offset = int(v["start"]) if norm_dim == 0 else int(v["start"]) * row_elems
            val_list.append(val_t)
            idx_list.append(idx_t + offset)

        vals = torch.stack(val_list, dim=0)
        idxs = torch.stack(idx_list, dim=0)
        win = torch.argmax(vals, dim=0) if op == ReduceOp.ARGMAX else torch.argmin(vals, dim=0)
        res = idxs.gather(0, win.unsqueeze(0)).squeeze(0).reshape(out_shape)
        if out is not None:
            return self._copy_cpu_to_out(res, out)
        return self._wrap_cpu_tensor(res)


    def _handle_arange(
        self,
        start: int | float,
        end: int | float,
        step: int | float,
        out: torch.Tensor,
    ) -> torch.Tensor | None:
        """Execute ``aten::arange.out`` / ``aten::arange.start_out`` directly on worker shards.

        Args:
            start: Sequence start value.
            end: Exclusive sequence end value.
            step: Step size between consecutive elements.
            out: Preallocated destination ``out=`` densor tensor.

        Returns:
            Updated ``out`` tensor, or ``None`` if CPU fallback is required.
        """
        if not _is_densor(out) or out.ndim > 1:
            return None
        if isinstance(start, float) or isinstance(end, float) or isinstance(step, float) or out.is_floating_point():
            f_start, f_end, f_step = float(start), float(end), float(step)
            if f_step == 0.0 or (f_step > 0.0 and f_end < f_start) or (f_step < 0.0 and f_end > f_start):
                return None
            if f_end == f_start:
                numel = 0
            else:
                numel = int(math.ceil((f_end - f_start) / f_step))
            start_payload: int | float = f_start
            step_payload: int | float = f_step
        else:
            i_start, i_end, i_step = int(start), int(end), int(step)
            if i_step == 0 or (i_step > 0 and i_end < i_start) or (i_step < 0 and i_end > i_start):
                return None
            if i_end == i_start:
                numel = 0
            else:
                diff = (i_end - i_start) if i_step > 0 else (i_start - i_end)
                abs_step = abs(i_step)
                numel = (diff + abs_step - 1) // abs_step
            start_payload = i_start
            step_payload = i_step

        expected_shape = (numel,)
        out_entry = self._rebind_if_resized(out, self._get_entry(out))
        if self._is_base_view(out, out_entry):
            if tuple(int(d) for d in out.shape) != expected_shape:
                out.resize_(list(expected_shape))
                new_shards = self._plan_shards(expected_shape)
                out_entry = self._register_entry(
                    out_entry.storage_id,
                    expected_shape,
                    dtype_to_name(out.dtype),
                    new_shards,
                )
            out_views = self._shards_to_views(out_entry.shards)
        else:
            if tuple(int(d) for d in out.shape) != expected_shape or not self._is_non_overlapping_strided(out):
                return None
            resolved = self._resolve_shard_views(out)
            if resolved is None:
                return None
            out_views = resolved

        dt_name = dtype_to_name(out.dtype)
        owner_pid = os.getpid()
        items = [
            (
                ov["shard"].worker_idx,
                {
                    "cmd": RpcCommand.ARANGE,
                    "out_id": ov["shard"].shard_id,
                    "out_view": ov["view"],
                    "dtype": dt_name,
                    "start_val": start_payload,
                    "step": step_payload,
                    "shard_start": int(ov["start"]),
                    "shard_end": int(ov["end"]),
                    "storage_id": out_entry.storage_id,
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": int(ov["start"]),
                    "end": int(ov["end"]),
                },
                b"",
            )
            for ov in out_views
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        return out


    def _handle_cumsum(
        self,
        t: torch.Tensor,
        dim: int,
        dtype: torch.dtype | int | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute distributed ``aten::cumsum`` / ``aten::cumsum.out`` across shards.

        Args:
            t: Input densor tensor.
            dim: Dimension along which cumulative sum is computed.
            dtype: Optional output scalar type override.
            out: Optional destination ``out=`` densor tensor.

        Returns:
            Cumulative sum tensor on ``densor``, or ``None`` if CPU fallback is needed.
        """
        if not _is_densor(t) or t.dtype in FP8_DTYPES:
            return None
        views = self._resolve_shard_views(t)
        if views is None:
            return None
        t_entry = self._get_entry(t)
        t_shape = tuple(int(d) for d in t.shape)
        if t.ndim == 0:
            if int(dim) not in (0, -1):
                return None
            norm_dim = 0
        else:
            if int(dim) < -t.ndim or int(dim) >= t.ndim:
                return None
            norm_dim = int(dim) % t.ndim

        dtype_norm = normalize_dtype(dtype) if dtype is not None else None
        if dtype_norm is not None:
            out_dtype = dtype_norm
        elif t.dtype in (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32):
            out_dtype = torch.int64
        else:
            out_dtype = t.dtype
        if out_dtype in FP8_DTYPES:
            return None

        if out is not None:
            out_views_opt = self._resolve_out_views(
                views, out, t_shape, out_dtype, input_sids={t_entry.storage_id}
            )
            if out_views_opt is None:
                return None
            out_views = out_views_opt
        else:
            out_shards = self._make_shards_from_views(views)
            out_views = self._shards_to_views(out_shards)

        dt_str = dtype_to_name(out_dtype)
        owner_pid = os.getpid()
        need_prefix_scan = len(views) > 1 and norm_dim == 0 and t.ndim >= 1 and t.numel() > 0

        items = [
            (
                v["shard"].worker_idx,
                {
                    "cmd": RpcCommand.CUMSUM,
                    "in_id": v["shard"].shard_id,
                    "in_view": v["view"],
                    "out_id": ov["shard"].shard_id,
                    "out_view": ov["view"],
                    "dim": norm_dim,
                    "dtype": dt_str,
                    "return_tail": need_prefix_scan,
                    "session_id": self.session_id,
                    "owner_pid": owner_pid,
                    "start": ov["start"],
                    "end": ov["end"],
                },
                b"",
            )
            for v, ov in zip(views, out_views, strict=True)
        ]

        if not need_prefix_scan:
            self._dispatch_rpc(items, fire_and_forget=True)
            if out is not None:
                return out
            return self._wrap_shards(t_shape, out_dtype, [ov["shard"] for ov in out_views])

        results = self._dispatch_rpc(items, fire_and_forget=False)
        running_offset: torch.Tensor | None = None
        add_items: list[tuple[int, dict[str, Any], bytes]] = []
        for idx_sh, (ov, (resp, tail_raw)) in enumerate(zip(out_views, results, strict=True)):
            if idx_sh > 0 and running_offset is not None and int(ov["end"]) > int(ov["start"]):
                out_sh = ov["shard"]
                add_items.append(
                    (
                        out_sh.worker_idx,
                        {
                            "cmd": RpcCommand.BINARY,
                            "a_id": out_sh.shard_id,
                            "b_id": None,
                            "a_view": ov["view"],
                            "out_id": out_sh.shard_id,
                            "out_view": ov["view"],
                            "op": BinaryOp.ADD,
                            "inplace": (ov["view"] is None),
                            "alpha": 1,
                            "b_shape": list(running_offset.shape),
                            "b_dtype": dtype_to_name(running_offset.dtype),
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": ov["start"],
                            "end": ov["end"],
                        },
                        pack_tensor(running_offset),
                    )
                )
            tail_shape = resp.get("tail_shape")
            if tail_shape and int(tail_shape[0]) > 0:
                tail_t = unpack_tensor(tail_raw, tail_shape, str(resp["tail_dtype"]))
                running_offset = tail_t if running_offset is None else (running_offset + tail_t)

        if add_items:
            self._dispatch_rpc(add_items, fire_and_forget=True)
        if out is not None:
            return out
        return self._wrap_shards(t_shape, out_dtype, [ov["shard"] for ov in out_views])


    def _cat_view(self, t: torch.Tensor, spec: dict[str, Any]) -> dict[str, Any] | None:
        """Return the view of one input of ``CAT``.

        A cache that was cut needs a view, and a complete cache does not. The commands of a recorded step
        with counters must not depend on this, so each input of such a step gets a view.

        Args:
            t: Input tensor.
            spec: Resolved shard view of ``t``.

        Returns:
            View descriptor, or ``None`` for a complete shard.
        """
        recorder = self._cluster.recorder if self._cluster is not None else None
        if spec["view"] is not None or recorder is None or not recorder.counters or recorder.thread_id != threading.get_ident():
            return spec["view"]
        return {"shape": [spec["end"] - spec["start"], *t.shape[1:]], "stride": list(t.stride()), "offset": 0}


    def _handle_cat(self, tensors: list[torch.Tensor] | tuple[torch.Tensor, ...], dim: int = 0, out: torch.Tensor | None = None) -> torch.Tensor | None:
        """Execute distributed concatenation across workers (zero-comm for ``dim != 0``).

        Args:
            tensors: Sequence of input tensors to concatenate.
            dim: Concatenation axis.
            out: Optional destination ``out=`` tensor.

        Returns:
            Concatenated densor tensor, or ``None`` if preconditions require fallback.
        """
        if not tensors or not all(_is_densor(t) for t in tensors):
            return None
        out_dtype = tensors[0].dtype
        if any(t.dtype != out_dtype for t in tensors):
            return None
        # PyTorch ignores 1-D tensors of size 0 here, whatever the rank of the other tensors.
        tensors = [t for t in tensors if t.ndim != 1 or int(t.shape[0]) != 0] or tensors
        first = tensors[0]
        if first.ndim == 0:
            return None
        norm_dim = dim % first.ndim

        resolved_list = [self._resolve_shard_views(t) for t in tensors]
        if norm_dim != 0 and all(v is not None for v in resolved_list):
            v0 = resolved_list[0]
            assert v0 is not None
            if all(v is not None and self._views_match_split(v0, v) for v in resolved_list[1:]):
                out_shape_l = list(int(d) for d in first.shape)
                out_shape_l[norm_dim] = sum(int(t.shape[norm_dim]) for t in tensors)
                out_shape = tuple(out_shape_l)
                sids = {self._get_entry(t).storage_id for t in tensors}
                if out is not None:
                    out_shards = self._resolve_out_shards(v0, out, out_shape, out_dtype, input_sids=sids)
                    if out_shards is None:
                        return None
                else:
                    out_shards = self._make_shards_from_views(v0)
                owner_pid = os.getpid()
                items = [
                    (
                        v0[w_idx]["shard"].worker_idx,
                        {
                            "cmd": RpcCommand.CAT,
                            "in_ids": [v[w_idx]["shard"].shard_id for v in resolved_list if v is not None],
                            "in_views": [self._cat_view(t, v[w_idx]) for t, v in zip(tensors, resolved_list, strict=True) if v is not None],
                            "out_id": out_sh.shard_id,
                            "dim": norm_dim,
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": out_sh.start,
                            "end": out_sh.end,
                        },
                        b"",
                    )
                    for w_idx, out_sh in enumerate(out_shards)
                ]
                self._dispatch_rpc(items, fire_and_forget=True)
                if out is not None:
                    return out
                return self._wrap_shards(out_shape, out_dtype, out_shards)

        # Single-worker dim-0 concat stays on worker
        if all(v is not None and len(v) == 1 for v in resolved_list):
            v0_single = resolved_list[0]
            assert v0_single is not None
            w0 = v0_single[0]["shard"].worker_idx
            if all(v[0]["shard"].worker_idx == w0 for v in resolved_list if v is not None) and len(self._get_cluster().workers) == 1:
                out_shape_l = list(int(d) for d in first.shape)
                out_shape_l[norm_dim] = sum(int(t.shape[norm_dim]) for t in tensors)
                out_shape = tuple(out_shape_l)
                sids = {self._get_entry(t).storage_id for t in tensors}
                v0 = resolved_list[0]
                assert v0 is not None
                single_ref = [{"shard": v0[0]["shard"], "view": None, "start": 0, "end": out_shape[0]}]
                if out is not None:
                    out_shards = self._resolve_out_shards(single_ref, out, out_shape, out_dtype, input_sids=sids)
                    if out_shards is None:
                        return None
                else:
                    out_shards = self._make_shards_from_views(single_ref)
                self._dispatch_rpc(
                    [
                        (
                            w0,
                            {
                                "cmd": RpcCommand.CAT,
                                "in_ids": [v[0]["shard"].shard_id for v in resolved_list if v is not None],
                                "in_views": [self._cat_view(t, v[0]) for t, v in zip(tensors, resolved_list, strict=True) if v is not None],
                                "out_id": out_shards[0].shard_id,
                                "dim": norm_dim,
                                "session_id": self.session_id,
                                "owner_pid": os.getpid(),
                                "start": out_shards[0].start,
                                "end": out_shards[0].end,
                            },
                            b"",
                        )
                    ],
                    fire_and_forget=True,
                )
                if out is not None:
                    return out
                return self._wrap_shards(out_shape, out_dtype, out_shards)

        # Native dim-0 / cross-shard concat without hitting _cpu_fallback
        cpu_parts = [self._gather_cpu_tensor(t) for t in tensors]
        res = torch.cat(cpu_parts, dim=norm_dim)
        if out is not None:
            return self._copy_cpu_to_out(res, out)
        return self._wrap_cpu_tensor(res)


    def _handle_index_select(
        self,
        self_t: torch.Tensor,
        dim: int,
        index: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        wrap_negative: bool = False,
    ) -> torch.Tensor | None:
        """Execute distributed ``aten::index_select`` (zero-comm for ``dim != 0`` or sharded lookup).

        Args:
            self_t: Source densor tensor.
            dim: Axis along which elements are selected.
            index: 1-D integer index tensor (densor or CPU).
            out: Optional destination ``out=`` tensor.
            wrap_negative: Count a negative index from the end, as ``x[index]`` does.

        Returns:
            Selected densor tensor, or ``None`` if CPU fallback is needed.
        """
        if not _is_densor(self_t) or self_t.ndim == 0 or index.ndim != 1 or index.dtype not in (torch.int64, torch.int32):
            return None
        views = self._resolve_shard_views(self_t)
        if views is None:
            return None
        norm_dim = dim % self_t.ndim
        t_shape = tuple(int(d) for d in self_t.shape)
        out_shape_l = list(t_shape)
        out_shape_l[norm_dim] = int(index.numel())
        out_shape = tuple(out_shape_l)
        # An index on the worker of the source stays there, so the controller does not wait for it.
        idx_local = self._shard_on_worker(index, int(views[0]["shard"].worker_idx)) if len(views) == 1 else None
        idx_raw = b""
        if idx_local is None:
            idx_cpu = self._gather_cpu_tensor(index) if _is_densor(index) else index.detach().to(Backend.CPU)
            if wrap_negative:
                idx_cpu = torch.where(idx_cpu < 0, idx_cpu + t_shape[norm_dim], idx_cpu)
            _check_index_range(idx_cpu, t_shape[norm_dim])
            idx_raw = pack_tensor(idx_cpu)
        owner_pid = os.getpid()

        if norm_dim != 0 or len(views) == 1:
            sids = {self._get_entry(self_t).storage_id} | ({self._get_entry(index).storage_id} if _is_densor(index) else set())
            if norm_dim != 0:
                ref_views = views
            else:
                ref_views = [{"shard": views[0]["shard"], "view": None, "start": 0, "end": out_shape[0]}]
            if out is not None:
                out_views = self._resolve_out_views(ref_views, out, out_shape, self_t.dtype, input_sids=sids)
                if out_views is None:
                    return None
            else:
                out_shards = self._make_shards_from_views(ref_views)
                out_views = self._shards_to_views(out_shards)
            items = [
                (
                    v["shard"].worker_idx,
                    {
                        "cmd": RpcCommand.INDEX_SELECT,
                        "mode": IndexSelectMode.LOCAL,
                        "in_id": v["shard"].shard_id,
                        "in_view": v["view"],
                        "out_id": ov["shard"].shard_id,
                        "out_view": ov["view"],
                        "dim": norm_dim,
                        "index_id": idx_local["shard"].shard_id if idx_local is not None else None,
                        "index_view": idx_local["view"] if idx_local is not None else None,
                        "index_shape": list(index.shape),
                        "index_dtype": dtype_to_name(index.dtype),
                        "wrap_negative": wrap_negative and idx_local is not None,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": ov["start"],
                        "end": ov["end"],
                    },
                    idx_raw,
                )
                for v, ov in zip(views, out_views, strict=True)
            ]
            self._dispatch_rpc(items, fire_and_forget=True)
            if out is not None:
                return out
            return self._wrap_shards(out_shape, self_t.dtype, [ov["shard"] for ov in out_views])

        # Multi-shard dim == 0 index_select: run masked lookup per shard and sum partials
        items = [
            (
                v["shard"].worker_idx,
                {
                    "cmd": RpcCommand.INDEX_SELECT,
                    "mode": IndexSelectMode.VOCAB_PARTIAL,
                    "in_id": v["shard"].shard_id,
                    "in_view": v["view"],
                    "row_start": v["start"],
                    "row_end": v["end"],
                    "padding_idx": -1,
                    "index_id": None,
                    "index_shape": list(index.shape),
                    "index_dtype": dtype_to_name(index.dtype),
                },
                idx_raw,
            )
            for v in views
        ]
        results = self._dispatch_rpc(items, fire_and_forget=False)
        partials = [unpack_tensor(raw, resp["shape"], resp["dtype"]) for resp, raw in results]
        total = partials[0]
        for part in partials[1:]:
            total = total + part
        if out is not None:
            return self._copy_cpu_to_out(total, out)
        return self._wrap_cpu_tensor(total)

