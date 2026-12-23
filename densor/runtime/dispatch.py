"""ATen dispatcher, CPU fallback, and the composed DensorRuntime singleton."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import torch

from ..aten_ops import numbers_to_tensors
from ..client import capture_call_site, is_debug_enabled
from ..enums import (
    Backend,
    BinaryOp,
    InplaceInitOp,
    OpPath,
    ReduceOp,
    StrictMode,
    TernaryOp,
    UnaryOp,
)
from ..logging_utils import ensure_logging, get_logger
from ..protocol import (
    cast_storage,
    dtype_to_name,
    normalize_dtype,
)
from ..sync_barriers import is_data_dependent_op
from .alignment import _AlignmentMixin, _written_args
from .config import (
    StrictFallbackError,
    _collect_written_pairs,
    _is_densor,
    _map_nested,
    _summarize_tensor_meta,
)
from .ops_aten import _AtenOpsMixin

logger = get_logger(__name__)


# These operations copy or join elements of any number type.
_COMPLEX_READY_OPS: frozenset[str] = frozenset(
    f"aten::{name}" for name in ("_copy_from", "copy_", "_copy_from_and_resize", "_to_copy", "_local_scalar_dense", "zero_", "cat", "index", "index_select")
)


def _has_special(args: Any) -> bool:
    """Tell if a tensor in the arguments has complex numbers or the lazy minus sign of PyTorch.

    Args:
        args: Arguments of an operation.

    Returns:
        ``True`` if there is such a tensor.
    """
    for arg in args:
        if isinstance(arg, torch.Tensor):
            if arg.is_complex() or arg.is_neg():
                return True
        elif isinstance(arg, list | tuple) and arg and isinstance(arg[0], torch.Tensor) and _has_special(arg):
            return True
    return False


def _copy_with_values(src: torch.Tensor, dst: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve the lazy conjugation and the lazy minus sign of both sides of a copy.

    ``x.conj()`` shares the data of ``x`` and only sets a mark, which a worker does not know. PyTorch resolves
    the marks of all other operations with such a copy.

    Args:
        src: Source of the copy.
        dst: Destination of the copy.

    Returns:
        Source and destination without marks. A mark of the destination moves to the source.
    """
    if dst.is_conj():
        src, dst = src.conj(), dst.conj()
    if dst.is_neg():
        src, dst = torch._neg_view(src), torch._neg_view(dst)
    if src.is_neg():
        src = torch.neg(torch._neg_view(src))
    if src.is_conj():
        src = torch.conj_physical(src.conj())
    return src, dst


def _with_values(op_name: str, overload_name: str, args: tuple[Any, ...]) -> tuple[Any, ...]:
    """Resolve the lazy marks of the input. PyTorch leaves them to the backend for matrix products.

    Args:
        op_name: Qualified ATen operator name.
        overload_name: Overload name string.
        args: Boxed operator arguments.

    Returns:
        Arguments without marks.

    Raises:
        NotImplementedError: If the operation writes to a tensor with a mark.
    """

    def _resolve(t: torch.Tensor) -> torch.Tensor:
        """Return the values of one tensor."""
        return _copy_with_values(t, t.new_empty(0))[0] if t.is_conj() or t.is_neg() else t

    for idx, _is_out in _written_args(op_name, overload_name or "default"):
        if idx < len(args) and isinstance(args[idx], torch.Tensor) and (args[idx].is_conj() or args[idx].is_neg()):
            raise NotImplementedError(f"{op_name} cannot write to a conjugated view on densor")
    return _map_nested(args, _resolve)


class DensorRuntime(_AlignmentMixin, _AtenOpsMixin):
    """Distributed PrivateUse1 runtime orchestrating sharded execution across workers."""

    def run_registered_native_op(
        self,
        op_name: str,
        overload_name: str,
        args: tuple[Any, ...],
        fn: Callable[..., tuple[bool, Any]],
    ) -> Any:
        """Execute a Python ``torch.library`` op with profiler, ring-buffer, and strict guards.

        Args:
            op_name: Qualified ATen operator name (e.g. ``"aten::rms_norm"``).
            overload_name: Overload name string.
            args: Input argument tuple for telemetry summarization and fallback.
            fn: Callable that receives ``args`` with aligned operands and returns ``(handled, result)``.

        Returns:
            Operator output(s).

        Raises:
            StrictFallbackError: If ``fn`` returns ``(False, None)`` under ``strict('error')``.
        """
        t0 = time.perf_counter()
        tx0, rx0 = self._wire_bytes_snapshot()
        ev0 = self._evictions_snapshot()
        in_shapes, in_dtype = _summarize_tensor_meta(args)
        path: OpPath = OpPath.NATIVE
        out: Any = None
        err: str | None = None

        prev_depth = getattr(self._tls, "dispatch_depth", 0)
        prev_op = getattr(self._tls, "current_op", None)
        prev_site = getattr(self._tls, "current_call_site", None)

        self._tls.dispatch_depth = prev_depth + 1
        self._tls.current_op = op_name
        if prev_depth == 0:
            self._tls.current_call_site = capture_call_site() if is_debug_enabled() else None

        profilers = self._active_profilers() if prev_depth == 0 else []
        prof_t0 = time.perf_counter() if profilers else 0.0

        try:
            self.sweep_freed()
            if prev_depth == 0 and is_data_dependent_op(op_name, overload_name, args):
                self._flush_cluster()
                self._note_data_dependent_op(op_name)
            aligned = self._align_operands(op_name, overload_name, args)
            handled, res = fn(*aligned)
            if not handled:
                handled, res = self._run_by_name(op_name, overload_name, aligned)
            if handled:
                out = res
                if profilers:
                    elapsed_ms = (time.perf_counter() - prof_t0) * 1000.0
                    full_op = f"{op_name}.{overload_name}" if overload_name and overload_name != "default" else op_name
                    for prof in profilers:
                        prof.record_native_op(full_op, elapsed_ms)
                return res

            path = OpPath.CPU_FALLBACK
            strict_mode = self._strict_mode
            if strict_mode == StrictMode.ERROR:
                raise StrictFallbackError(op_name, overload_name or "default", in_shapes)
            if strict_mode == StrictMode.WARN:
                ensure_logging()
                qualified = f"{op_name}.{overload_name or 'default'}"
                logger.warning(
                    "densor.strict('warn'): CPU fallback triggered for %s (inputs=%s)",
                    qualified,
                    in_shapes,
                )
            fb_stats: dict[str, int] | None = {"gather_bytes": 0, "scatter_bytes": 0} if profilers else None
            res = self._cpu_fallback(op_name, overload_name, args, stats_out=fb_stats)
            out = res
            if profilers and fb_stats is not None:
                elapsed_ms = (time.perf_counter() - prof_t0) * 1000.0
                full_op = f"{op_name}.{overload_name}" if overload_name and overload_name != "default" else op_name
                for prof in profilers:
                    prof.record_fallback_op(
                        full_op,
                        elapsed_ms,
                        fb_stats["gather_bytes"],
                        fb_stats["scatter_bytes"],
                    )
            return res
        except Exception as exc:
            self._end_stage()
            err = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._finish_writes()
            self._tls.dispatch_depth = prev_depth
            self._tls.current_op = prev_op
            self._tls.current_call_site = prev_site
            out_shapes, out_dtype = _summarize_tensor_meta(out) if out is not None else ([], None)
            self._record_op(
                op_name=op_name,
                overload_name=overload_name,
                path=path,
                t0=t0,
                tx0=tx0,
                rx0=rx0,
                ev0=ev0,
                input_shapes=in_shapes,
                output_shape=out_shapes,
                dtype_name=out_dtype or in_dtype,
                error=err,
            )


    def _note_data_dependent_op(self, op_name: str) -> None:
        """Tell the recorder of this thread that the size of a result depends on the data.

        Args:
            op_name: Qualified ATen operator name.
        """
        recorder = self._cluster.recorder if self._cluster is not None else None
        if recorder is not None and recorder.thread_id == threading.get_ident():
            recorder.data_dependent_ops.append(op_name)


    def on_fallback(self, op_name: str, overload_name: str, args: tuple[Any, ...]) -> Any:
        """Dispatch an ATen PrivateUse1 operation through native shards or CPU fallback.

        Args:
            op_name: Qualified ATen operator name.
            overload_name: Overload name string.
            args: Boxed positional/keyword arguments from ``csrc/densor_backend.cpp``.

        Returns:
            Operation return value(s) mapped back onto ``densor`` when applicable.
        """
        t0 = time.perf_counter()
        tx0, rx0 = self._wire_bytes_snapshot()
        ev0 = self._evictions_snapshot()
        in_shapes, in_dtype = _summarize_tensor_meta(args)
        path: OpPath = OpPath.NATIVE
        out: Any = None
        err: str | None = None

        prev_depth = getattr(self._tls, "dispatch_depth", 0)
        prev_op = getattr(self._tls, "current_op", None)
        prev_site = getattr(self._tls, "current_call_site", None)

        self._tls.dispatch_depth = prev_depth + 1
        self._tls.current_op = op_name
        if prev_depth == 0:
            self._tls.current_call_site = capture_call_site() if is_debug_enabled() else None

        profilers = self._active_profilers() if prev_depth == 0 else []
        prof_t0 = time.perf_counter() if profilers else 0.0

        try:
            self.sweep_freed()
            if prev_depth == 0 and is_data_dependent_op(op_name, overload_name, args):
                self._flush_cluster()
                self._note_data_dependent_op(op_name)
            # unfold makes a view, which keeps the lazy marks and shares the data.
            special = _has_special(args) and op_name != "aten::unfold"
            if special and op_name in ("aten::_copy_from", "aten::_copy_from_and_resize"):
                args = (*_copy_with_values(args[0], args[1]), *args[2:])
            elif special:
                args = _with_values(op_name, overload_name, args)
            aligned = self._align_operands(op_name, overload_name, args)
            # The commands for one operation expect real numbers.
            skip = special and op_name not in _COMPLEX_READY_OPS
            handled, res = (False, None) if skip else self._dispatch_native(op_name, overload_name, aligned)
            if not handled:
                handled, res = self._run_by_name(op_name, overload_name, aligned, has_complex=special)
            if handled:
                out = res
                if profilers:
                    elapsed_ms = (time.perf_counter() - prof_t0) * 1000.0
                    full_op = f"{op_name}.{overload_name}" if overload_name and overload_name != "default" else op_name
                    for prof in profilers:
                        prof.record_native_op(full_op, elapsed_ms)
                return res

            path = OpPath.CPU_FALLBACK
            strict_mode = self._strict_mode
            if strict_mode == StrictMode.ERROR:
                raise StrictFallbackError(op_name, overload_name or "default", in_shapes)
            if strict_mode == StrictMode.WARN:
                ensure_logging()
                qualified = f"{op_name}.{overload_name or 'default'}"
                logger.warning(
                    "densor.strict('warn'): CPU fallback triggered for %s (inputs=%s)",
                    qualified,
                    in_shapes,
                )
            fb_stats: dict[str, int] | None = {"gather_bytes": 0, "scatter_bytes": 0} if profilers else None
            res = self._cpu_fallback(op_name, overload_name, args, stats_out=fb_stats)
            out = res
            if profilers and fb_stats is not None:
                elapsed_ms = (time.perf_counter() - prof_t0) * 1000.0
                full_op = f"{op_name}.{overload_name}" if overload_name and overload_name != "default" else op_name
                for prof in profilers:
                    prof.record_fallback_op(
                        full_op,
                        elapsed_ms,
                        fb_stats["gather_bytes"],
                        fb_stats["scatter_bytes"],
                    )
            return res
        except Exception as exc:
            self._end_stage()
            err = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._finish_writes()
            self._tls.dispatch_depth = prev_depth
            self._tls.current_op = prev_op
            self._tls.current_call_site = prev_site
            out_shapes, out_dtype = _summarize_tensor_meta(out) if out is not None else ([], None)
            self._record_op(
                op_name=op_name,
                overload_name=overload_name,
                path=path,
                t0=t0,
                tx0=tx0,
                rx0=rx0,
                ev0=ev0,
                input_shapes=in_shapes,
                output_shape=out_shapes,
                dtype_name=out_dtype or in_dtype,
                error=err,
            )


    def _dispatch_native(self, op_name: str, overload_name: str, args: tuple[Any, ...]) -> tuple[bool, Any]:
        """Attempt native distributed execution for supported ATen operators.

        Args:
            op_name: Qualified ATen operator name.
            overload_name: Overload name string.
            args: Boxed operator arguments.

        Returns:
            Tuple of ``(handled, result)``. When ``handled`` is ``False``, the
            caller falls back to :meth:`_cpu_fallback`.
        """
        # Copy operations
        if op_name == "aten::_copy_from":
            return True, self._handle_copy_from(args[0], args[1])
        if op_name == "aten::copy_":
            return True, self._handle_copy_from(args[1], args[0])

        if op_name == "aten::_efficientzerotensor":
            # PyTorch uses this tensor without data in gradients. A copy of it to densor would call this again.
            return True, torch.zeros(tuple(args[0]), dtype=None if args[1] is None else normalize_dtype(args[1]), device=f"{Backend.DENSOR}:0")

        if op_name == "aten::_copy_from_and_resize":
            src, dst = args[0], args[1]
            if _is_densor(dst):
                dst_entry = self._get_entry(dst)
                if tuple(dst.shape) != tuple(src.shape):
                    dst.resize_(list(src.shape))
                    shards = self._plan_shards(tuple(int(d) for d in src.shape))
                    # Free old shards and rebind
                    old_sid = dst_entry.storage_id
                    self._register_entry(old_sid, tuple(int(d) for d in src.shape), dtype_to_name(dst.dtype), shards)
                return True, self._handle_copy_from(src, dst)

        if op_name == "aten::_to_copy":
            res = self._handle_to_copy(args)
            if res is not None:
                return True, res

        if op_name == "aten::_local_scalar_dense":
            self._flush_cluster()
            cpu_val = self._gather_cpu_tensor(args[0])
            self._end_stage()
            return True, cpu_val.item()

        if op_name == "aten::equal":
            self._flush_cluster()
            a_cpu = self._gather_cpu_tensor(args[0]) if _is_densor(args[0]) else args[0]
            b_cpu = self._gather_cpu_tensor(args[1]) if _is_densor(args[1]) else args[1]
            self._end_stage()
            return True, bool(torch.equal(a_cpu, b_cpu))

        # In-place initializers
        if op_name == "aten::zero_":
            res = self._handle_inplace_init(args[0], InplaceInitOp.ZERO)
            if res is not None:
                return True, res
        elif op_name == "aten::fill_" and overload_name == "Scalar":
            res = self._handle_inplace_init(args[0], InplaceInitOp.FILL, value=args[1])
            if res is not None:
                return True, res
        elif op_name == "aten::normal_":
            res = self._handle_inplace_init(args[0], InplaceInitOp.NORMAL, mean=args[1], std=args[2])
            if res is not None:
                return True, res
        elif op_name == "aten::uniform_":
            res = self._handle_inplace_init(args[0], InplaceInitOp.UNIFORM, a=args[1], b=args[2])
            if res is not None:
                return True, res

        # Unary distributed ops
        unary_map = {
            "aten::relu": (UnaryOp.RELU, False),
            "aten::relu_": (UnaryOp.RELU, True),
            "aten::neg": (UnaryOp.NEG, False),
            "aten::neg_": (UnaryOp.NEG, True),
            "aten::abs": (UnaryOp.ABS, False),
            "aten::abs_": (UnaryOp.ABS, True),
            "aten::exp": (UnaryOp.EXP, False),
            "aten::exp_": (UnaryOp.EXP, True),
            "aten::log": (UnaryOp.LOG, False),
            "aten::log_": (UnaryOp.LOG, True),
            "aten::sin": (UnaryOp.SIN, False),
            "aten::sin_": (UnaryOp.SIN, True),
            "aten::cos": (UnaryOp.COS, False),
            "aten::cos_": (UnaryOp.COS, True),
            "aten::tanh": (UnaryOp.TANH, False),
            "aten::tanh_": (UnaryOp.TANH, True),
            "aten::sigmoid": (UnaryOp.SIGMOID, False),
            "aten::sigmoid_": (UnaryOp.SIGMOID, True),
            "aten::sqrt": (UnaryOp.SQRT, False),
            "aten::sqrt_": (UnaryOp.SQRT, True),
            "aten::rsqrt": (UnaryOp.RSQRT, False),
            "aten::rsqrt_": (UnaryOp.RSQRT, True),
            "aten::silu": (UnaryOp.SILU, False),
            "aten::silu_": (UnaryOp.SILU, True),
            "aten::isneginf": (UnaryOp.ISNEGINF, False),
            "aten::floor": (UnaryOp.FLOOR, False),
            "aten::ceil": (UnaryOp.CEIL, False),
            "aten::round": (UnaryOp.ROUND, False),
            "aten::trunc": (UnaryOp.TRUNC, False),
            "aten::expm1": (UnaryOp.EXPM1, False),
            "aten::reciprocal": (UnaryOp.RECIPROCAL, False),
            "aten::sign": (UnaryOp.SIGN, False),
            "aten::sign_": (UnaryOp.SIGN, True),
            "aten::bitwise_not": (UnaryOp.BITWISE_NOT, False),
            "aten::bitwise_not_": (UnaryOp.BITWISE_NOT, True),
        }
        if op_name in unary_map and overload_name in ("", "default", "out"):
            u_op, inplace = unary_map[op_name]
            out_arg = args[-1] if overload_name == "out" else None
            res = self._handle_unary(args[0], u_op, inplace=inplace, out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::gelu" and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_unary(args[0], UnaryOp.GELU, inplace=False, out=out_arg, approximate=args[1])
            if res is not None:
                return True, res
        elif op_name in ("aten::leaky_relu", "aten::leaky_relu_") and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_unary(
                args[0], UnaryOp.LEAKY_RELU, inplace=op_name.endswith("_"), out=out_arg, negative_slope=args[1]
            )
            if res is not None:
                return True, res
        elif op_name == "aten::softplus" and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_unary(
                args[0],
                UnaryOp.SOFTPLUS,
                inplace=False,
                out=out_arg,
                beta=args[1],
                threshold=args[2],
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::tril", "aten::triu") and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            tri_op = UnaryOp.TRIL if op_name == "aten::tril" else UnaryOp.TRIU
            res = self._handle_unary(args[0], tri_op, inplace=False, out=out_arg, diagonal=args[1])
            if res is not None:
                return True, res
        elif op_name in ("aten::mul", "aten::mul_") and overload_name in ("Scalar", "Scalar_out"):
            out_arg = args[2] if overload_name == "Scalar_out" else None
            res = self._handle_unary(args[0], UnaryOp.MUL_SCALAR, inplace=op_name.endswith("_"), out=out_arg, scalar=args[1])
            if res is not None:
                return True, res
        elif op_name in ("aten::add", "aten::add_") and overload_name in ("Scalar", "Scalar_out"):
            out_arg = args[3] if overload_name == "Scalar_out" else None
            res = self._handle_unary(args[0], UnaryOp.ADD_SCALAR, inplace=op_name.endswith("_"), out=out_arg, scalar=args[1], alpha=args[2])
            if res is not None:
                return True, res
        elif op_name in ("aten::sub", "aten::sub_") and overload_name in ("Scalar", "Scalar_out"):
            out_arg = args[3] if overload_name == "Scalar_out" else None
            res = self._handle_unary(args[0], UnaryOp.SUB_SCALAR, inplace=op_name.endswith("_"), out=out_arg, scalar=args[1], alpha=args[2])
            if res is not None:
                return True, res
        elif op_name in ("aten::div", "aten::div_") and overload_name in ("Scalar", "Scalar_out", "Scalar_mode", "Scalar_mode_out"):
            if overload_name in ("Scalar", "Scalar_out"):
                out_arg = args[2] if overload_name == "Scalar_out" else None
                res = self._handle_unary(args[0], UnaryOp.DIV_SCALAR, inplace=op_name.endswith("_"), out=out_arg, scalar=args[1])
            else:
                out_arg = args[3] if overload_name == "Scalar_mode_out" else None
                res = self._handle_unary(
                    args[0],
                    UnaryOp.DIV_SCALAR,
                    inplace=op_name.endswith("_"),
                    out=out_arg,
                    scalar=args[1],
                    rounding_mode=args[2],
                )
            if res is not None:
                return True, res
        elif op_name in ("aten::floor_divide", "aten::floor_divide_") and overload_name in ("Scalar", "Scalar_out"):
            out_arg = args[2] if overload_name == "Scalar_out" else None
            res = self._handle_unary(
                args[0],
                UnaryOp.FLOOR_DIVIDE_SCALAR,
                inplace=op_name.endswith("_"),
                out=out_arg,
                scalar=args[1],
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::remainder", "aten::remainder_") and overload_name in ("Scalar", "Scalar_out"):
            out_arg = args[2] if overload_name == "Scalar_out" else None
            res = self._handle_unary(
                args[0],
                UnaryOp.REMAINDER_SCALAR,
                inplace=op_name.endswith("_"),
                out=out_arg,
                scalar=args[1],
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::bitwise_and", "aten::bitwise_and_", "aten::bitwise_or", "aten::bitwise_or_", "aten::bitwise_xor", "aten::bitwise_xor_") and overload_name in ("Scalar", "Scalar_out"):
            bit_scalar_map = {
                "aten::bitwise_and": UnaryOp.BITWISE_AND_SCALAR,
                "aten::bitwise_and_": UnaryOp.BITWISE_AND_SCALAR,
                "aten::bitwise_or": UnaryOp.BITWISE_OR_SCALAR,
                "aten::bitwise_or_": UnaryOp.BITWISE_OR_SCALAR,
                "aten::bitwise_xor": UnaryOp.BITWISE_XOR_SCALAR,
                "aten::bitwise_xor_": UnaryOp.BITWISE_XOR_SCALAR,
            }
            out_arg = args[2] if overload_name == "Scalar_out" else None
            res = self._handle_unary(
                args[0],
                bit_scalar_map[op_name],
                inplace=op_name.endswith("_"),
                out=out_arg,
                scalar=args[1],
            )
            if res is not None:
                return True, res
        elif op_name == "aten::pow" and overload_name in ("Tensor_Scalar", "Tensor_Scalar_out"):
            out_arg = args[2] if overload_name == "Tensor_Scalar_out" else None
            res = self._handle_unary(args[0], UnaryOp.POW_SCALAR, inplace=False, out=out_arg, scalar=args[1])
            if res is not None:
                return True, res
        elif op_name == "aten::pow" and overload_name in ("Tensor_Tensor", "Tensor_Tensor_out", "Scalar", "Scalar_out"):
            out_arg = args[2] if overload_name.endswith("_out") else None
            res = self._handle_binary(args[0], args[1], BinaryOp.POW, out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::clamp", "aten::clamp_") and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_unary(
                args[0], UnaryOp.CLAMP, inplace=op_name.endswith("_"), out=out_arg, min=args[1], max=args[2]
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::clamp_min", "aten::clamp_min_") and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_unary(
                args[0], UnaryOp.CLAMP, inplace=op_name.endswith("_"), out=out_arg, min=args[1], max=None
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::clamp_max", "aten::clamp_max_") and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_unary(
                args[0], UnaryOp.CLAMP, inplace=op_name.endswith("_"), out=out_arg, min=None, max=args[1]
            )
            if res is not None:
                return True, res

        # Comparisons (Scalar / Tensor & .out overloads)
        cmp_scalar_map = {
            "aten::eq": UnaryOp.EQ_SCALAR,
            "aten::ne": UnaryOp.NE_SCALAR,
            "aten::lt": UnaryOp.LT_SCALAR,
            "aten::le": UnaryOp.LE_SCALAR,
            "aten::gt": UnaryOp.GT_SCALAR,
            "aten::ge": UnaryOp.GE_SCALAR,
        }
        cmp_tensor_map = {
            "aten::eq": BinaryOp.EQ,
            "aten::ne": BinaryOp.NE,
            "aten::lt": BinaryOp.LT,
            "aten::le": BinaryOp.LE,
            "aten::gt": BinaryOp.GT,
            "aten::ge": BinaryOp.GE,
        }
        if op_name in cmp_scalar_map and overload_name in ("Scalar", "Scalar_out"):
            out_arg = args[2] if overload_name == "Scalar_out" else None
            res = self._handle_unary(args[0], cmp_scalar_map[op_name], inplace=False, out=out_arg, scalar=args[1])
            if res is not None:
                return True, res
        elif op_name in cmp_tensor_map and overload_name in ("Tensor", "Tensor_out"):
            out_arg = args[2] if overload_name == "Tensor_out" else None
            res = self._handle_binary(args[0], args[1], cmp_tensor_map[op_name], inplace=False, out=out_arg)
            if res is not None:
                return True, res

        # Binary distributed ops
        if op_name in ("aten::add", "aten::add_") and overload_name in ("Tensor", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_binary(args[0], args[1], BinaryOp.ADD, inplace=op_name.endswith("_"), alpha=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::sub", "aten::sub_") and overload_name in ("Tensor", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_binary(args[0], args[1], BinaryOp.SUB, inplace=op_name.endswith("_"), alpha=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::mul", "aten::mul_") and overload_name in ("Tensor", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_binary(args[0], args[1], BinaryOp.MUL, inplace=op_name.endswith("_"), out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::div", "aten::div_") and overload_name in ("Tensor", "out", "Tensor_mode", "out_mode"):
            if overload_name in ("Tensor", "out"):
                out_arg = args[2] if overload_name == "out" else None
                res = self._handle_binary(args[0], args[1], BinaryOp.DIV, inplace=op_name.endswith("_"), out=out_arg)
            else:
                out_arg = args[3] if overload_name == "out_mode" else None
                res = self._handle_binary(
                    args[0],
                    args[1],
                    BinaryOp.DIV,
                    inplace=op_name.endswith("_"),
                    rounding_mode=args[2],
                    out=out_arg,
                )
            if res is not None:
                return True, res
        elif op_name in ("aten::maximum", "aten::minimum") and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            extreme_op = BinaryOp.MAXIMUM if op_name == "aten::maximum" else BinaryOp.MINIMUM
            res = self._handle_binary(args[0], args[1], extreme_op, out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::floor_divide", "aten::floor_divide_") and overload_name in ("", "default", "out", "Tensor"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_binary(args[0], args[1], BinaryOp.FLOOR_DIVIDE, inplace=op_name.endswith("_"), out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::remainder", "aten::remainder_") and overload_name in (
            "Tensor",
            "Tensor_out",
            "Scalar_Tensor",
            "Scalar_Tensor_out",
        ):
            out_arg = args[2] if overload_name.endswith("_out") else None
            res = self._handle_binary(args[0], args[1], BinaryOp.REMAINDER, inplace=op_name.endswith("_"), out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::bitwise_and", "aten::bitwise_and_", "aten::bitwise_or", "aten::bitwise_or_", "aten::bitwise_xor", "aten::bitwise_xor_") and overload_name in (
            "Tensor",
            "Tensor_out",
            "Scalar_Tensor",
            "Scalar_Tensor_out",
        ):
            bit_bin_map = {
                "aten::bitwise_and": BinaryOp.BITWISE_AND,
                "aten::bitwise_and_": BinaryOp.BITWISE_AND,
                "aten::bitwise_or": BinaryOp.BITWISE_OR,
                "aten::bitwise_or_": BinaryOp.BITWISE_OR,
                "aten::bitwise_xor": BinaryOp.BITWISE_XOR,
                "aten::bitwise_xor_": BinaryOp.BITWISE_XOR,
            }
            out_arg = args[2] if overload_name.endswith("_out") else None
            res = self._handle_binary(args[0], args[1], bit_bin_map[op_name], inplace=op_name.endswith("_"), out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::masked_fill", "aten::masked_fill_") and overload_name in ("Scalar", "Scalar_out"):
            out_arg = args[3] if overload_name == "Scalar_out" else None
            res = self._handle_binary(
                args[0],
                args[1],
                BinaryOp.MASKED_FILL_SCALAR,
                inplace=op_name.endswith("_"),
                value=args[2],
                out=out_arg,
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::lerp", "aten::lerp_") and overload_name in ("Scalar", "Scalar_out"):
            out_arg = args[3] if overload_name == "Scalar_out" else None
            res = self._handle_binary(args[0], args[1], BinaryOp.LERP_SCALAR, inplace=op_name.endswith("_"), weight=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::threshold_backward" and overload_name in ("", "default", "grad_input"):
            out_arg = args[3] if overload_name == "grad_input" else None
            res = self._handle_binary(args[0], args[1], BinaryOp.THRESHOLD_BACKWARD, inplace=False, threshold=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::silu_backward" and overload_name in ("", "default", "grad_input"):
            out_arg = args[2] if overload_name == "grad_input" else None
            res = self._handle_binary(args[0], args[1], BinaryOp.SILU_BACKWARD, inplace=False, out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::gelu_backward" and overload_name in ("", "default", "grad_input"):
            out_arg = args[3] if overload_name == "grad_input" else None
            res = self._handle_binary(args[0], args[1], BinaryOp.GELU_BACKWARD, inplace=False, approximate=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::sigmoid_backward", "aten::tanh_backward") and overload_name in ("", "default", "grad_input"):
            out_arg = args[2] if overload_name == "grad_input" else None
            bwd_op = BinaryOp.SIGMOID_BACKWARD if op_name == "aten::sigmoid_backward" else BinaryOp.TANH_BACKWARD
            res = self._handle_binary(args[0], args[1], bwd_op, inplace=False, out=out_arg)
            if res is not None:
                return True, res

        # Ternary distributed ops
        if op_name in ("aten::addcmul", "aten::addcmul_") and overload_name in ("", "default", "out"):
            out_arg = args[4] if overload_name == "out" else None
            res = self._handle_ternary(args[0], args[1], args[2], TernaryOp.ADDCMUL, inplace=op_name.endswith("_"), value=args[3], out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::addcdiv", "aten::addcdiv_") and overload_name in ("", "default", "out"):
            out_arg = args[4] if overload_name == "out" else None
            res = self._handle_ternary(args[0], args[1], args[2], TernaryOp.ADDCDIV, inplace=op_name.endswith("_"), value=args[3], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::where" and overload_name in ("self", "self_out"):
            out_arg = args[3] if overload_name == "self_out" else None
            res = self._handle_ternary(args[0], args[1], args[2], TernaryOp.WHERE, inplace=False, out=out_arg)
            if res is not None:
                return True, res

        # Reductions
        if op_name == "aten::sum" and overload_name in ("", "default"):
            res = self._handle_reduce(args[0], ReduceOp.SUM, dim=None, keepdim=False, dtype=args[1])
            if res is not None:
                return True, res
        elif op_name == "aten::sum" and overload_name == "out":
            res = self._handle_reduce(args[0], ReduceOp.SUM, dim=None, keepdim=False, dtype=args[1], out=args[2])
            if res is not None:
                return True, res
        elif op_name == "aten::sum" and overload_name == "dim_IntList":
            res = self._handle_reduce(args[0], ReduceOp.SUM, dim=args[1], keepdim=args[2], dtype=args[3])
            if res is not None:
                return True, res
        elif op_name == "aten::sum" and overload_name == "IntList_out":
            res = self._handle_reduce(args[0], ReduceOp.SUM, dim=args[1], keepdim=args[2], dtype=args[3], out=args[4])
            if res is not None:
                return True, res
        elif op_name == "aten::mean" and overload_name in ("", "default", "dtype_out"):
            if args[0].numel() > 0 and (args[0].is_floating_point() or args[1] is not None):
                out_arg = args[2] if overload_name == "dtype_out" else None
                res = self._handle_reduce(args[0], ReduceOp.MEAN, dim=None, keepdim=False, dtype=args[1], out=out_arg)
                if res is not None:
                    return True, res
        elif op_name == "aten::mean" and overload_name in ("dim", "out"):
            if args[0].numel() > 0 and (args[0].is_floating_point() or args[3] is not None):
                out_arg = args[4] if overload_name == "out" else None
                res = self._handle_reduce(args[0], ReduceOp.MEAN, dim=args[1], keepdim=args[2], dtype=args[3], out=out_arg)
                if res is not None:
                    return True, res
        elif op_name == "aten::amax" and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_reduce(args[0], ReduceOp.AMAX, dim=args[1], keepdim=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::amin" and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_reduce(args[0], ReduceOp.AMIN, dim=args[1], keepdim=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::all":
            if overload_name in ("", "default", "all_out"):
                out_arg = args[1] if overload_name == "all_out" else None
                res = self._handle_reduce(args[0], ReduceOp.ALL, dim=None, keepdim=False, out=out_arg)
                if res is not None:
                    return True, res
            elif overload_name in ("dim", "out", "dims", "dims_out"):
                out_arg = args[3] if overload_name.endswith("out") else None
                res = self._handle_reduce(args[0], ReduceOp.ALL, dim=args[1], keepdim=args[2], out=out_arg)
                if res is not None:
                    return True, res
        elif op_name == "aten::any":
            if overload_name in ("", "default", "all_out"):
                out_arg = args[1] if overload_name == "all_out" else None
                res = self._handle_reduce(args[0], ReduceOp.ANY, dim=None, keepdim=False, out=out_arg)
                if res is not None:
                    return True, res
            elif overload_name in ("dim", "out", "dims", "dims_out"):
                out_arg = args[3] if overload_name.endswith("out") else None
                res = self._handle_reduce(args[0], ReduceOp.ANY, dim=args[1], keepdim=args[2], out=out_arg)
                if res is not None:
                    return True, res
        elif op_name in ("aten::argmax", "aten::argmin") and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            arg_op = ReduceOp.ARGMAX if op_name == "aten::argmax" else ReduceOp.ARGMIN
            res = self._handle_argreduce(args[0], arg_op, dim=args[1], keepdim=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::arange" and overload_name == "out":
            res = self._handle_arange(0, args[0], 1, args[1])
            if res is not None:
                return True, res
        elif op_name == "aten::arange" and overload_name == "start_out":
            res = self._handle_arange(args[0], args[1], args[2], args[3])
            if res is not None:
                return True, res
        elif op_name == "aten::cumsum" and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_cumsum(args[0], args[1], dtype=args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::_cummax_helper" and overload_name in ("", "default"):
            if self._handle_cummax(args[0], args[3], values_out=args[1], indices_out=args[2], helper_mode=True) is True:
                return True, None
        elif op_name == "aten::cummax" and overload_name in ("", "default", "out"):
            if overload_name == "out":
                res = self._handle_cummax(args[0], args[1], values_out=args[2], indices_out=args[3])
            else:
                res = self._handle_cummax(args[0], args[1])
            if res is not None:
                return True, res
        elif op_name == "aten::topk" and overload_name in ("", "default", "values"):
            if overload_name == "values":
                res = self._handle_topk(
                    args[0],
                    args[1],
                    dim=args[2],
                    largest=bool(args[3]),
                    sorted_flag=bool(args[4]),
                    values_out=args[5],
                    indices_out=args[6],
                )
            else:
                res = self._handle_topk(
                    args[0],
                    args[1],
                    dim=args[2],
                    largest=bool(args[3]),
                    sorted_flag=bool(args[4]),
                )
            if res is not None:
                return True, res
        elif op_name == "aten::sort" and overload_name in ("", "default", "values", "stable", "values_stable"):
            if overload_name in ("", "default"):
                res = self._handle_sort(args[0], dim=args[1], descending=bool(args[2]))
            elif overload_name == "values":
                res = self._handle_sort(
                    args[0], dim=args[1], descending=bool(args[2]), values_out=args[3], indices_out=args[4]
                )
            elif overload_name == "stable":
                res = self._handle_sort(args[0], dim=args[2], descending=bool(args[3]), stable=args[1])
            else:
                res = self._handle_sort(
                    args[0],
                    dim=args[2],
                    descending=bool(args[3]),
                    stable=args[1],
                    values_out=args[4],
                    indices_out=args[5],
                )
            if res is not None:
                return True, res
        elif op_name == "aten::histc" and overload_name in ("", "default", "out"):
            out_arg = args[4] if overload_name == "out" else None
            res = self._handle_histc(args[0], bins=args[1], min_val=args[2], max_val=args[3], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::searchsorted" and overload_name in ("Tensor", "Tensor_out", "Scalar", "Scalar_out"):
            out_arg = args[6] if overload_name.endswith("_out") else None
            res = self._handle_searchsorted(
                args[0],
                args[1],
                is_scalar=overload_name.startswith("Scalar"),
                out_int32=bool(args[2]),
                right=bool(args[3]),
                side=args[4],
                sorter=args[5],
                out=out_arg,
            )
            if res is not None:
                return True, res

        # Matmul, Scaled MM, Grouped MM, Solve Triangular & BMM
        if op_name == "aten::mm" and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_mm(args[0], args[1], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::addmm" and overload_name in ("", "default", "out"):
            out_arg = args[5] if overload_name == "out" else None
            res = self._handle_mm(args[1], args[2], bias=args[0], beta=args[3], alpha=args[4], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::_scaled_mm" and overload_name in ("", "default", "out"):
            out_arg = args[8] if overload_name == "out" else None
            res = self._handle_scaled_mm(
                args[0],
                args[1],
                args[2],
                args[3],
                bias=args[4],
                scale_result=args[5],
                out_dtype=args[6],
                use_fast_accum=bool(args[7]),
                out=out_arg,
            )
            if res is not None:
                return True, res
        elif op_name == "aten::_grouped_mm" and overload_name in ("", "default"):
            res = self._handle_grouped_mm(args[0], args[1], offs=args[2], bias=args[3], out_dtype=args[4])
            if res is not None:
                return True, res
        elif op_name == "aten::linalg_solve_triangular" and overload_name in ("", "default", "out"):
            out_arg = args[5] if overload_name == "out" else None
            res = self._handle_linalg_solve_triangular(
                args[0],
                args[1],
                bool(args[2]),
                left=bool(args[3]),
                unitriangular=bool(args[4]),
                out=out_arg,
            )
            if res is not None:
                return True, res
        elif op_name == "aten::bmm" and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_bmm(args[0], args[1], out=out_arg)
            if res is not None:
                return True, res

        # View / shape / indexing / scatter / embedding
        if op_name == "aten::unfold" and overload_name in ("", "default"):
            res = self._handle_unfold(args[0], int(args[1]), int(args[2]), int(args[3]))
            if res is not None:
                return True, res
        elif op_name == "aten::cat" and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_cat(args[0], dim=args[1], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::index_select" and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_index_select(args[0], args[1], args[2], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::index" and overload_name in ("Tensor", "Tensor_out", "Tensor_hacked_twin"):
            out_arg = args[2] if overload_name == "Tensor_out" else None
            res = self._handle_index(args[0], args[1], out=out_arg)
            if res is not None:
                return True, res
        elif op_name == "aten::_index_put_impl_" and overload_name in ("", "default", "hacked_twin"):
            res = self._handle_index_put_impl_(
                args[0],
                args[1],
                args[2],
                accumulate=bool(args[3]),
                unsafe=bool(args[4]),
            )
            if res is not None:
                return True, res
        elif op_name == "aten::gather" and overload_name in ("", "default", "out"):
            out_arg = args[4] if overload_name == "out" else None
            res = self._handle_gather(args[0], args[1], args[2], sparse_grad=bool(args[3]), out=out_arg)
            if res is not None:
                return True, res
        elif op_name in ("aten::scatter", "aten::scatter_") and overload_name in (
            "value",
            "value_out",
            "src",
            "src_out",
            "reduce",
            "reduce_out",
            "value_reduce",
            "value_reduce_out",
        ):
            is_val = overload_name.startswith("value")
            has_red = "reduce" in overload_name
            red_arg = args[4] if has_red else None
            out_arg = args[5] if (has_red and overload_name.endswith("_out")) else (args[4] if overload_name.endswith("_out") else None)
            res = self._handle_scatter(
                args[0],
                args[1],
                args[2],
                args[3],
                is_value=is_val,
                reduce=red_arg,
                inplace=op_name.endswith("_"),
                out=out_arg,
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::scatter_add", "aten::scatter_add_") and overload_name in ("", "default", "out"):
            out_arg = args[4] if overload_name == "out" else None
            res = self._handle_scatter_add(
                args[0], args[1], args[2], args[3], inplace=op_name.endswith("_"), out=out_arg
            )
            if res is not None:
                return True, res
        elif op_name == "aten::embedding" and overload_name in ("", "default"):
            res = self._handle_embedding(args[0], args[1], args[2], args[3], args[4])
            if res is not None:
                return True, res
        elif op_name == "aten::embedding_dense_backward" and overload_name in ("", "default"):
            res = self._handle_embedding_dense_backward(args[0], args[1], args[2], args[3], args[4])
            if res is not None:
                return True, res

        # LayerNorm / Softmax / LogSoftmax
        if op_name == "aten::native_layer_norm" and overload_name in ("", "default"):
            res = self._handle_native_layer_norm(args[0], args[1], args[2], args[3], args[4])
            if res is not None:
                return True, res
        elif op_name == "aten::native_layer_norm_backward" and overload_name in ("", "default"):
            res = self._handle_native_layer_norm_backward(
                args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7]
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::_softmax", "aten::_log_softmax") and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_softmax(
                args[0], args[1], args[2], log=(op_name == "aten::_log_softmax"), out=out_arg
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::_softmax_backward_data", "aten::_log_softmax_backward_data") and overload_name in ("", "default", "out"):
            out_arg = args[4] if overload_name == "out" else None
            res = self._handle_softmax_bwd(
                args[0],
                args[1],
                args[2],
                args[3],
                log=(op_name == "aten::_log_softmax_backward_data"),
                out=out_arg,
            )
            if res is not None:
                return True, res

        # NLLLoss (1D & 2D)
        if op_name in ("aten::nll_loss_forward", "aten::nll_loss2d_forward") and overload_name in ("", "default", "output"):
            out_arg = args[5] if overload_name == "output" else None
            tw_arg = args[6] if overload_name == "output" else None
            res = self._handle_nll_loss_fwd(
                args[0],
                args[1],
                args[2],
                args[3],
                args[4],
                is_2d=(op_name == "aten::nll_loss2d_forward"),
                out=out_arg,
                total_weight_out=tw_arg,
            )
            if res is not None:
                return True, res
        elif op_name in ("aten::nll_loss_backward", "aten::nll_loss2d_backward") and overload_name in ("", "default", "grad_input"):
            out_arg = args[7] if overload_name == "grad_input" else None
            res = self._handle_nll_loss_bwd(
                args[0],
                args[1],
                args[2],
                args[3],
                args[4],
                args[5],
                args[6],
                is_2d=(op_name == "aten::nll_loss2d_backward"),
                out=out_arg,
            )
            if res is not None:
                return True, res

        # Fused AdamW
        if op_name == "aten::_fused_adamw_" and overload_name in ("", "default", "tensor_lr"):
            if self._handle_fused_adamw_(args, tensor_lr=(overload_name == "tensor_lr")):
                return True, None

        return self._dispatch_composite(op_name, overload_name, args)


    def _write_back_cpu(
        self,
        dst: torch.Tensor,
        cpu_val: torch.Tensor,
        stats_out: dict[str, int] | None = None,
    ) -> None:
        """Write mutated CPU fallback results back into a destination densor tensor.

        Args:
            dst: Destination densor tensor or view.
            cpu_val: Updated CPU tensor matching ``dst``.
            stats_out: Optional dictionary accumulating gather/scatter byte totals.
        """
        dst_entry = self._rebind_if_resized(dst, self._get_entry(dst))
        if tuple(dst.shape) != tuple(cpu_val.shape) and dst.storage_offset() == 0:
            dst.resize_(list(cpu_val.shape))
            new_shards = self._plan_shards(tuple(int(d) for d in cpu_val.shape))
            dst_entry = self._register_entry(
                dst_entry.storage_id,
                tuple(int(d) for d in cpu_val.shape),
                dtype_to_name(dst.dtype),
                new_shards,
            )
        if self._is_base_view(dst, dst_entry):
            if stats_out is not None:
                stats_out["scatter_bytes"] += cpu_val.numel() * cpu_val.element_size()
            self._scatter_base_cpu(dst_entry, cpu_val)
        elif self._write_view(cpu_val, dst, dst_entry):
            if stats_out is not None:
                stats_out["scatter_bytes"] += cpu_val.numel() * cpu_val.element_size()
        else:
            base_cpu = self._gather_base_cpu(dst_entry)
            if stats_out is not None:
                stats_out["gather_bytes"] += base_cpu.numel() * base_cpu.element_size()
            part = cast_storage(base_cpu, dst.dtype)
            part.as_strided(tuple(dst.size()), tuple(dst.stride()), int(dst.storage_offset())).copy_(cpu_val)
            if stats_out is not None:
                stats_out["scatter_bytes"] += base_cpu.numel() * base_cpu.element_size()
            self._scatter_base_cpu(dst_entry, base_cpu)


    def _cpu_fallback(
        self,
        op_name: str,
        overload_name: str,
        args: tuple[Any, ...],
        stats_out: dict[str, int] | None = None,
    ) -> Any:
        """Execute an arbitrary ATen operator on controller CPU and re-shard outputs.

        Args:
            op_name: Qualified ATen operator name.
            overload_name: Overload name string.
            args: Boxed operator arguments.
            stats_out: Optional dictionary accumulating ``gather_bytes`` and
                ``scatter_bytes`` for profiling.

        Returns:
            Operator output(s) wrapped onto the ``densor`` device.
        """
        import densor.runtime as _runtime_pkg

        cpu_fn = _runtime_pkg._resolve_cpu_op(op_name, overload_name)
        base_cache: dict[int, torch.Tensor] = {}
        tensor_cache: dict[int, torch.Tensor] = {}

        def _to_cpu(t: torch.Tensor) -> torch.Tensor:
            """Materialize ``t`` on controller CPU while preserving storage aliasing.

            Args:
                t: Input densor tensor or view.

            Returns:
                Corresponding CPU tensor sharing storage with cached peers.
            """
            tid = id(t)
            cached = tensor_cache.get(tid)
            if cached is not None:
                return cached
            entry = self._get_entry(t)
            base_cpu = base_cache.get(entry.storage_id)
            was_cached = base_cpu is not None
            if base_cpu is None:
                base_cpu = self._gather_base_cpu(entry)
                base_cache[entry.storage_id] = base_cpu
                if stats_out is not None:
                    stats_out["gather_bytes"] += base_cpu.numel() * base_cpu.element_size()
            if self._is_base_view(t, entry):
                cpu_t = torch.ops.aten.alias(base_cpu) if was_cached else base_cpu
            else:
                view_base = cast_storage(base_cpu, t.dtype)
                cpu_t = view_base.as_strided(tuple(t.size()), tuple(t.stride()), int(t.storage_offset()))
            tensor_cache[tid] = cpu_t
            return cpu_t

        args = numbers_to_tensors(cpu_fn._schema, args)
        cpu_args = _map_nested(args, lambda t: _to_cpu(t) if _is_densor(t) else t)

        schema = cpu_fn._schema
        pos_args: list[Any] = []
        kw_args: dict[str, Any] = {}
        written_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for s_arg, orig_val, cpu_val in zip(schema.arguments, args, cpu_args, strict=False):
            if s_arg.kwarg_only:
                kw_args[s_arg.name] = cpu_val
            else:
                pos_args.append(cpu_val)
            is_write = bool(s_arg.is_out or (s_arg.alias_info is not None and s_arg.alias_info.is_write))
            if is_write:
                _collect_written_pairs(orig_val, cpu_val, written_pairs)

        if (
            op_name == "aten::histc"
            and pos_args
            and isinstance(pos_args[0], torch.Tensor)
            and not pos_args[0].is_floating_point()
        ):
            # PyTorch CPU `histc` rejects integer inputs (whereas CUDA supports them);
            # evaluate in float64 to preserve exact integer counts and match CUDA output dtype.
            hist_f64 = torch.ops.aten.histc.default(pos_args[0].to(torch.float64), *pos_args[1:])
            out_kw = kw_args.get("out")
            if isinstance(out_kw, torch.Tensor):
                out_kw.copy_(hist_f64.to(dtype=out_kw.dtype))
                out = out_kw
            else:
                out = hist_f64.to(dtype=pos_args[0].dtype)
        else:
            out = cpu_fn(*pos_args, **kw_args)

        written_by_cpu_id: dict[int, torch.Tensor] = {}
        seen_written_orig_ids: set[int] = set()
        for orig_t, cpu_t in written_pairs:
            written_by_cpu_id.setdefault(id(cpu_t), orig_t)
            orig_id = id(orig_t)
            if orig_id not in seen_written_orig_ids:
                seen_written_orig_ids.add(orig_id)
                self._write_back_cpu(orig_t, cpu_t, stats_out=stats_out)

        # Map any returned CPU tensors that alias written inputs back to their densor tensors
        def _map_out(t: torch.Tensor) -> torch.Tensor:
            """Map CPU output tensors back to their aliased or newly scattered densor tensors.

            Args:
                t: Returned CPU tensor leaf.

            Returns:
                Corresponding ``densor`` tensor.
            """
            aliased = written_by_cpu_id.get(id(t))
            if aliased is not None:
                return aliased
            if t.device.type == Backend.CPU:
                if stats_out is not None:
                    stats_out["scatter_bytes"] += t.numel() * t.element_size()
                return self._wrap_cpu_tensor(t)
            return t

        return _map_nested(out, _map_out)



RUNTIME: DensorRuntime = DensorRuntime()
