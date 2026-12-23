"""Suite 1: Differential op fuzzer vs CPU ground truth for densor.judge."""

from __future__ import annotations

import fnmatch
import random
import time
from collections.abc import Callable
from typing import Any

import torch

from densor.enums import Backend, BinaryOp, ReduceOp, UnaryOp

from .leaks import assert_no_leaks
from .tolerances import ALIAS_VIOLATION, EXCEPTION, WRONG_RESULT, CaseResult, Failure, compare_tensors

ALL_DTYPES: tuple[torch.dtype, ...] = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.float64,
    torch.int64,
    torch.bool,
)

FLOAT_DTYPES: tuple[torch.dtype, ...] = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.float64,
)

SHAPES_ALL: tuple[tuple[int, ...], ...] = (
    (),
    (1,),
    (7,),
    (7, 5),
    (8, 6),
    (5, 3, 4),
    (3, 2, 3, 2),
)

SHAPES_CORE: tuple[tuple[int, ...], ...] = (
    (),
    (7,),
    (7, 5),
    (5, 3, 4),
)

SHAPES_QUICK: tuple[tuple[int, ...], ...] = (
    (),
    (7, 5),
)


def _shapes_for_dtype(dt: torch.dtype, *, quick: bool) -> tuple[tuple[int, ...], ...]:
    """Select test shapes for ``dt`` based on ``quick`` mode.

    Args:
        dt: Target PyTorch dtype.
        quick: Return minimal smoke-test shapes when ``True``.

    Returns:
        Tuple of tensor shape tuples.
    """
    if quick:
        return SHAPES_QUICK
    if dt in (torch.float32, torch.int64):
        return SHAPES_ALL
    return SHAPES_CORE


def _dtype_label(dt: torch.dtype) -> str:
    """Return a concise display name for a :class:`torch.dtype`.

    Args:
        dt: PyTorch dtype object.

    Returns:
        Dtype name without the ``"torch."`` prefix.
    """
    return str(dt).replace("torch.", "")


def _shape_label(shape: tuple[int, ...]) -> str:
    """Format a tensor shape tuple as a compact diagnostic label.

    Args:
        shape: Tensor shape tuple.

    Returns:
        ``"scalar"`` for 0-D shapes, or ``"AxBxC"`` dimensions.
    """
    return "x".join(str(d) for d in shape) if shape else "scalar"


def _make_cpu_tensor(
    rng: random.Random,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    mode: str = "general",
) -> torch.Tensor:
    """Generate a deterministic CPU tensor tailored to operator domain constraints.

    Args:
        rng: Seeded Python PRNG instance.
        shape: Desired tensor shape.
        dtype: Desired PyTorch scalar dtype.
        mode: Value domain preset (``"general"``, ``"positive"``, ``"bounded"``, ``"nonzero"``).

    Returns:
        Generated CPU tensor.
    """
    gen = torch.Generator(device=Backend.CPU).manual_seed(rng.randrange(0, 2**31 - 1))
    if dtype == torch.bool:
        if mode == "nonzero":
            return torch.ones(shape, dtype=torch.bool)
        return torch.randint(0, 2, shape, generator=gen, dtype=torch.int64).bool()
    if dtype == torch.int64:
        if mode == "positive":
            return torch.randint(1, 9, shape, generator=gen, dtype=torch.int64)
        if mode == "nonzero":
            vals = torch.randint(1, 8, shape, generator=gen, dtype=torch.int64)
            signs = torch.randint(0, 2, shape, generator=gen, dtype=torch.int64) * 2 - 1
            return vals * signs
        return torch.randint(-8, 9, shape, generator=gen, dtype=torch.int64)

    if mode == "positive":
        base = torch.rand(shape, generator=gen, dtype=torch.float32) * 2.0 + 0.25
    elif mode == "bounded":
        base = torch.rand(shape, generator=gen, dtype=torch.float32) * 2.4 - 1.2
    elif mode == "nonzero":
        mag = torch.rand(shape, generator=gen, dtype=torch.float32) * 1.5 + 0.5
        sign = (torch.randint(0, 2, shape, generator=gen, dtype=torch.int64) * 2 - 1).float()
        base = mag * sign
    else:
        base = torch.randn(shape, generator=gen, dtype=torch.float32) * 1.2
    return base.to(dtype=dtype)


def _apply_view(t: torch.Tensor, view_kind: str) -> torch.Tensor:
    """Apply a view transform (``base``, ``transpose``, ``slice``, ``as_strided``) to ``t``.

    Args:
        t: Input tensor.
        view_kind: View transformation preset name.

    Returns:
        View tensor sharing storage with ``t``.

    Raises:
        ValueError: If ``view_kind`` is unrecognized.
    """
    if view_kind == "base" or t.ndim == 0:
        return t
    if view_kind == "transpose":
        if t.ndim == 1:
            return torch.flip(t, dims=(0,))
        if t.ndim == 2:
            return t.t()
        return t.transpose(0, -1)
    if view_kind == "slice":
        slices: list[slice] = []
        for idx, dim in enumerate(t.shape):
            if dim >= 4:
                slices.append(slice(1 if idx == 0 else 0, dim, 2))
            elif dim >= 2:
                slices.append(slice(0, dim, 2))
            else:
                slices.append(slice(None))
        return t[tuple(slices)]
    if view_kind == "as_strided":
        # Requires a base tensor with enough elements for a strided offset view
        if t.ndim >= 2 and t.shape[0] >= 4 and t.shape[1] >= 4:
            s0, s1 = t.stride(0), t.stride(1)
            return t.as_strided((t.shape[0] // 2, t.shape[1] // 2), (s0 * 2, s1 * 2), storage_offset=1)
        if t.ndim == 1 and t.shape[0] >= 5:
            return t.as_strided((t.shape[0] // 2,), (t.stride(0) * 2,), storage_offset=1)
        return t
    raise ValueError(f"Unknown view_kind: {view_kind}")


def _to_densor_and_view(
    rng: random.Random,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    mode: str = "general",
    view_kind: str = "base",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create paired CPU and densor base tensors along with corresponding views.

    Args:
        rng: Seeded Python PRNG instance.
        shape: Base tensor shape.
        dtype: Tensor dtype.
        mode: Value generation domain preset.
        view_kind: View transformation preset name.

    Returns:
        Tuple of ``(cpu_base, densor_base, cpu_view, densor_view)``.
    """
    cpu_base = _make_cpu_tensor(rng, shape, dtype, mode=mode)
    d_base = cpu_base.to("densor:0")
    cpu_view = _apply_view(cpu_base, view_kind)
    d_view = _apply_view(d_base, view_kind)
    return cpu_base, d_base, cpu_view, d_view


def _run_isolated(
    name: str,
    fn: Callable[[], Failure | None],
    baseline: dict[str, dict[str, int]],
) -> CaseResult:
    """Execute one ops test case and verify zero shard leaks afterward.

    Args:
        name: Case identifier string.
        fn: Zero-argument test callable returning ``Failure`` or ``None``.
        baseline: Baseline allocation metrics for leak verification.

    Returns:
        Recorded :class:`CaseResult`.
    """
    t0 = time.perf_counter()
    failure: Failure | None = None
    try:
        failure = fn()
    except Exception as exc:
        failure = Failure(
            EXCEPTION,
            f"{type(exc).__name__}: {exc}",
            case=name,
        )
    leak = assert_no_leaks(baseline)
    if failure is None and leak is not None:
        failure = leak
    if failure is not None and failure.case is None:
        failure.case = name
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return CaseResult(
        name=name,
        suite="ops",
        ok=failure is None,
        elapsed_ms=elapsed_ms,
        failure=failure,
    )


def _case_copy_cast_and_inits(rng: random.Random) -> list[tuple[str, Callable[[], Failure | None]]]:
    """Build deterministic test cases for tensor copy, cast, item, equal, and in-place inits.

    Args:
        rng: Seeded Python PRNG instance.

    Returns:
        List of ``(case_name, case_callable)`` pairs.
    """
    cases: list[tuple[str, Callable[[], Failure | None]]] = []

    def _copy_and_casts() -> Failure | None:
        """Verify host/device transfers, dtype casts, ``item()``, and ``torch.equal``.

        Returns:
            :class:`Failure` on mismatch, else ``None``.
        """
        for dt in ALL_DTYPES:
            for shape in ((7, 5), ()):
                c = _make_cpu_tensor(rng, shape, dt)
                d = c.to("densor:0")
                err = compare_tensors(d, c, label=f"to_densor_{_dtype_label(dt)}_{_shape_label(shape)}")
                if err:
                    return err
                if not torch.equal(d.cpu(), c):
                    return Failure(WRONG_RESULT, f"roundtrip mismatch for {dt} {shape}")

        # _to_copy casts across dtypes
        pairs = [
            (torch.float32, torch.float16),
            (torch.float32, torch.bfloat16),
            (torch.float32, torch.float64),
            (torch.float16, torch.float32),
            (torch.bfloat16, torch.float32),
            (torch.float64, torch.float32),
            (torch.float32, torch.int64),
            (torch.int64, torch.float32),
            (torch.int64, torch.bool),
            (torch.bool, torch.int64),
        ]
        for src_dt, dst_dt in pairs:
            c = _make_cpu_tensor(rng, (7, 5), src_dt)
            d = c.to("densor:0")
            c_cast = c.to(dtype=dst_dt)
            d_cast = d.to(dtype=dst_dt)
            err = compare_tensors(d_cast, c_cast, label=f"cast_{_dtype_label(src_dt)}_to_{_dtype_label(dst_dt)}")
            if err:
                return err

        # 0-D scalar .item() and torch.equal
        s_c = torch.tensor(3.25, dtype=torch.float32)
        s_d = s_c.to("densor:0")
        if abs(s_d.item() - s_c.item()) > 1e-6:
            return Failure(WRONG_RESULT, f"item() mismatch: {s_d.item()} vs {s_c.item()}")
        a_c = _make_cpu_tensor(rng, (7, 4), torch.int64)
        a_d = a_c.to("densor:0")
        b_d = a_c.to("densor:0")
        if not torch.equal(a_d, b_d):
            return Failure(WRONG_RESULT, "torch.equal returned False for identical densor tensors")
        b_d[0, 0] = b_d[0, 0] + 1
        if torch.equal(a_d, b_d):
            return Failure(WRONG_RESULT, "torch.equal returned True after mutation")
        return None

    cases.append(("ops/copy_cast_equal_item", _copy_and_casts))

    def _inplace_inits() -> Failure | None:
        """Verify ``zero_``, ``fill_``, ``normal_``, and ``uniform_`` on bases and views.

        Returns:
            :class:`Failure` on mismatch or out-of-range values, else ``None``.
        """
        for dt in ALL_DTYPES:
            c = torch.empty((7, 5), dtype=dt)
            d = torch.empty((7, 5), dtype=dt, device="densor:0")
            c.zero_()
            d.zero_()
            err = compare_tensors(d, c, label=f"zero_{_dtype_label(dt)}")
            if err:
                return err
            fill_val: Any = True if dt == torch.bool else (7 if dt == torch.int64 else -2.5)
            c.fill_(fill_val)
            d.fill_(fill_val)
            err = compare_tensors(d, c, label=f"fill_{_dtype_label(dt)}")
            if err:
                return err

        # View-targeted fill_ & zero_
        c_base = torch.ones((6, 6), dtype=torch.float32)
        d_base = c_base.to("densor:0")
        c_base[::2, 1::2].fill_(9.0)
        d_base[::2, 1::2].fill_(9.0)
        err = compare_tensors(d_base, c_base, label="view_fill_base")
        if err:
            return err

        # normal_ and uniform_ across floating dtypes
        for dt in FLOAT_DTYPES:
            dn = torch.empty((15, 8), dtype=dt, device="densor:0")
            dn.normal_(mean=1.0, std=0.5)
            dn_cpu = dn.cpu()
            if not torch.isfinite(dn_cpu).all():
                return Failure(WRONG_RESULT, f"normal_ produced non-finite values for {dt}")
            du = torch.empty((15, 8), dtype=dt, device="densor:0")
            du.uniform_(-2.0, 3.0)
            du_cpu = du.cpu()
            if not torch.isfinite(du_cpu).all() or (du_cpu < -2.01).any() or (du_cpu > 3.01).any():
                return Failure(WRONG_RESULT, f"uniform_ out of [-2, 3] bounds for {dt}")
        return None

    cases.append(("ops/inplace_initializers", _inplace_inits))
    return cases


_NOT_FOR_BOOL: frozenset[str] = frozenset(
    {
        UnaryOp.RELU,
        UnaryOp.NEG,
        UnaryOp.ABS,
        "sub_scalar_i",
        UnaryOp.CLAMP,
        "pow_scalar_2",
        UnaryOp.FLOOR,
        UnaryOp.CEIL,
        UnaryOp.ROUND,
        UnaryOp.TRUNC,
    }
)


def _unary_specs() -> list[tuple[str, str, bool, Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], Any] | None, Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None]]:
    """Return ``(name, mode, float_only, fn, inplace_fn, out_fn)`` specs for unary ops.

    Returns:
        List of unary operator specification tuples.
    """
    return [
        (UnaryOp.RELU, "general", False, torch.relu, lambda t: t.relu_(), lambda t, o: torch.ops.aten.relu.out(t, out=o)),
        (UnaryOp.NEG, "general", False, torch.neg, lambda t: t.neg_(), lambda t, o: torch.neg(t, out=o)),
        (UnaryOp.ABS, "general", False, torch.abs, lambda t: t.abs_(), lambda t, o: torch.abs(t, out=o)),
        (UnaryOp.EXP, "bounded", True, torch.exp, lambda t: t.exp_(), lambda t, o: torch.exp(t, out=o)),
        (UnaryOp.LOG, "positive", True, torch.log, lambda t: t.log_(), lambda t, o: torch.log(t, out=o)),
        (UnaryOp.SIN, "general", True, torch.sin, lambda t: t.sin_(), lambda t, o: torch.sin(t, out=o)),
        (UnaryOp.COS, "general", True, torch.cos, lambda t: t.cos_(), lambda t, o: torch.cos(t, out=o)),
        (UnaryOp.TANH, "general", True, torch.tanh, lambda t: t.tanh_(), lambda t, o: torch.tanh(t, out=o)),
        (UnaryOp.SIGMOID, "general", True, torch.sigmoid, lambda t: t.sigmoid_(), lambda t, o: torch.sigmoid(t, out=o)),
        (UnaryOp.SQRT, "positive", True, torch.sqrt, lambda t: t.sqrt_(), lambda t, o: torch.sqrt(t, out=o)),
        ("gelu_none", "general", True, lambda t: torch.nn.functional.gelu(t, approximate="none"), None, None),
        ("gelu_tanh", "general", True, lambda t: torch.nn.functional.gelu(t, approximate="tanh"), None, None),
        (UnaryOp.SILU, "general", True, torch.nn.functional.silu, None, None),
        (UnaryOp.LEAKY_RELU, "general", True, lambda t: torch.nn.functional.leaky_relu(t, 0.1), lambda t: torch.nn.functional.leaky_relu_(t, 0.1), None),
        (UnaryOp.FLOOR, "general", False, torch.floor, lambda t: t.floor_(), lambda t, o: torch.floor(t, out=o)),
        (UnaryOp.CEIL, "general", False, torch.ceil, lambda t: t.ceil_(), lambda t, o: torch.ceil(t, out=o)),
        (UnaryOp.ROUND, "general", False, torch.round, lambda t: t.round_(), lambda t, o: torch.round(t, out=o)),
        (UnaryOp.TRUNC, "general", False, torch.trunc, lambda t: t.trunc_(), lambda t, o: torch.trunc(t, out=o)),
        (UnaryOp.EXPM1, "bounded", True, torch.expm1, lambda t: t.expm1_(), lambda t, o: torch.expm1(t, out=o)),
        (UnaryOp.RECIPROCAL, "nonzero", True, torch.reciprocal, lambda t: t.reciprocal_(), lambda t, o: torch.reciprocal(t, out=o)),
        (UnaryOp.CLAMP, "general", False, lambda t: torch.clamp(t, min=-1, max=1), None, lambda t, o: torch.clamp(t, min=-1, max=1, out=o)),
        ("add_scalar_i", "general", False, lambda t: t + 2, lambda t: t.add_(2), None),
        ("add_scalar_f", "general", True, lambda t: t + 1.5, lambda t: t.add_(1.5), None),
        ("sub_scalar_i", "general", False, lambda t: t - 1, lambda t: t.sub_(1), None),
        ("mul_scalar_i", "general", False, lambda t: t * 3, lambda t: t.mul_(3), None),
        ("mul_scalar_f", "general", False, lambda t: t * 1.5, None, None),
        ("div_scalar_f", "general", False, lambda t: t / 2.0, None, None),
        ("pow_scalar_2", "positive", False, lambda t: torch.pow(t, 2), None, lambda t, o: torch.pow(t, 2, out=o)),
    ]


def _unary_compatible_dtypes(op_name: str, float_only: bool, all_dtypes: tuple[torch.dtype, ...]) -> list[torch.dtype]:
    """Filter compatible dtypes for a given unary operator.

    Args:
        op_name: Unary operator name.
        float_only: Whether only floating-point dtypes are supported.
        all_dtypes: Candidate dtypes to filter.

    Returns:
        List of compatible :class:`torch.dtype` objects.
    """
    if float_only:
        return [dt for dt in all_dtypes if dt in FLOAT_DTYPES]
    out: list[torch.dtype] = []
    for dt in all_dtypes:
        if dt == torch.bool and op_name in _NOT_FOR_BOOL:
            continue
        out.append(dt)
    return out


def _case_unary_matrix(rng: random.Random, *, quick: bool) -> list[tuple[str, Callable[[], Failure | None]]]:
    """Build unary operator parity tests across dtypes, shapes, views, and overloads.

    Args:
        rng: Seeded Python PRNG instance.
        quick: Limit shapes and dtypes for smoke execution when ``True``.

    Returns:
        List of ``(case_name, case_callable)`` pairs.
    """
    cases: list[tuple[str, Callable[[], Failure | None]]] = []
    dtypes = (torch.float32, torch.float16, torch.bfloat16, torch.float64, torch.int64, torch.bool)
    views = ("base", "transpose", "slice", "as_strided")

    for op_name, mode, float_only, fn, inplace_fn, out_fn in _unary_specs():
        compat_dtypes = _unary_compatible_dtypes(op_name, float_only, dtypes)

        def _run_op(
            _op: str = op_name,
            _mode: str = mode,
            _fn: Callable[[torch.Tensor], torch.Tensor] = fn,
            _inplace_fn: Callable[[torch.Tensor], Any] | None = inplace_fn,
            _out_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = out_fn,
            _dtypes: list[torch.dtype] = compat_dtypes,
        ) -> Failure | None:
            """Run parity checks for a single unary operator across dtypes and views.

            Args:
                _op: Operator name.
                _mode: Value domain preset.
                _fn: Out-of-place operator callable.
                _inplace_fn: Optional in-place operator callable.
                _out_fn: Optional ``.out=`` operator callable.
                _dtypes: Compatible dtypes to test.

            Returns:
                :class:`Failure` on mismatch, else ``None``.
            """
            for dt_idx, dt in enumerate(_dtypes):
                # 1. Core shapes on base view (normal + inplace + out)
                op_shapes = ((7, 5),) if (quick and dt_idx > 0) else _shapes_for_dtype(dt, quick=quick)
                for shape in op_shapes:
                    c_base, d_base, c_v, d_v = _to_densor_and_view(rng, shape, dt, mode=_mode, view_kind="base")
                    c_out = _fn(c_v)
                    d_out = _fn(d_v)
                    err = compare_tensors(d_out, c_out, label=f"{_op}[{_dtype_label(dt)},{_shape_label(shape)}]")
                    if err:
                        return err

                    if _out_fn is not None and c_out.dtype == dt:
                        # Test .out= both pre-allocated matching shape and empty(0) resize
                        for init_shape in (c_out.shape, (0,)):
                            c_buf = torch.empty(init_shape, dtype=dt)
                            d_buf = torch.empty(init_shape, dtype=dt, device="densor:0")
                            c_ret = _out_fn(c_v, c_buf)
                            d_ret = _out_fn(d_v, d_buf)
                            if d_ret is not d_buf:
                                return Failure(ALIAS_VIOLATION, f"{_op}.out did not return the passed out tensor")
                            err = compare_tensors(d_buf, c_ret, label=f"{_op}.out[{_dtype_label(dt)},{init_shape}]")
                            if err:
                                return err

                    if _inplace_fn is not None and (dt != torch.bool or _op in {UnaryOp.RELU}):
                        # In-place only when dtype won't reject float into int
                        if not (dt == torch.int64 and _op == "add_scalar_f"):
                            c_in = c_v.clone()
                            d_in = c_in.to("densor:0")
                            _inplace_fn(c_in)
                            d_ret = _inplace_fn(d_in)
                            if d_ret is not d_in:
                                return Failure(ALIAS_VIOLATION, f"{_op}_ did not return self")
                            err = compare_tensors(d_in, c_in, label=f"{_op}_[{_dtype_label(dt)},{_shape_label(shape)}]")
                            if err:
                                return err

                # 2. Non-contiguous views (transpose, slice, as_strided) on (7, 5)
                if quick and dt_idx > 0:
                    continue
                for vk in views[1:]:
                    c_base, d_base, c_v, d_v = _to_densor_and_view(rng, (7, 5), dt, mode=_mode, view_kind=vk)
                    c_out = _fn(c_v)
                    d_out = _fn(d_v)
                    err = compare_tensors(d_out, c_out, label=f"{_op}[{_dtype_label(dt)},view={vk}]")
                    if err:
                        return err
                    if _inplace_fn is not None and dt != torch.bool:
                        _inplace_fn(c_v)
                        _inplace_fn(d_v)
                        err = compare_tensors(d_base, c_base, label=f"{_op}_[view={vk},base]")
                        if err:
                            return err
            return None

        cases.append((f"ops/unary/{op_name}", _run_op))
    return cases


def _case_binary_matrix(rng: random.Random, *, quick: bool) -> list[tuple[str, Callable[[], Failure | None]]]:
    """Build binary operator parity tests across dtypes, broadcasts, and views.

    Args:
        rng: Seeded Python PRNG instance.
        quick: Limit shapes and dtypes for smoke execution when ``True``.

    Returns:
        List of ``(case_name, case_callable)`` pairs.
    """
    cases: list[tuple[str, Callable[[], Failure | None]]] = []

    bin_ops: list[tuple[str, str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor], Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None, Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]]] = [
        (BinaryOp.ADD, "general", lambda a, b: torch.add(a, b, alpha=1), lambda a, b: a.add_(b), lambda a, b, o: torch.add(a, b, out=o)),
        ("add_alpha2", "general", lambda a, b: torch.add(a, b, alpha=2), lambda a, b: a.add_(b, alpha=2), lambda a, b, o: torch.add(a, b, alpha=2, out=o)),
        (BinaryOp.SUB, "general", lambda a, b: torch.sub(a, b, alpha=1), lambda a, b: a.sub_(b), lambda a, b, o: torch.sub(a, b, out=o)),
        (BinaryOp.MUL, "general", torch.mul, lambda a, b: a.mul_(b), lambda a, b, o: torch.mul(a, b, out=o)),
        (BinaryOp.DIV, "nonzero", torch.div, lambda a, b: a.div_(b), lambda a, b, o: torch.div(a, b, out=o)),
        (BinaryOp.MAXIMUM, "general", torch.maximum, None, lambda a, b, o: torch.maximum(a, b, out=o)),
        (BinaryOp.MINIMUM, "general", torch.minimum, None, lambda a, b, o: torch.minimum(a, b, out=o)),
        (BinaryOp.POW, "bounded", lambda a, b: torch.pow(a.abs(), b), None, lambda a, b, o: torch.pow(a.abs(), b, out=o)),
        (BinaryOp.THRESHOLD_BACKWARD, "general", lambda a, b: torch.ops.aten.threshold_backward(a, b, 0.2), None, lambda a, b, o: torch.ops.aten.threshold_backward(a, b, 0.2, grad_input=o)),
    ]

    for op_name, b_mode, fn, inplace_fn, out_fn in bin_ops:
        if op_name == BinaryOp.DIV:
            dts = FLOAT_DTYPES + (torch.int64,)
        elif op_name in {BinaryOp.THRESHOLD_BACKWARD, BinaryOp.POW}:
            dts = FLOAT_DTYPES
        elif op_name in {BinaryOp.SUB, "add_alpha2"}:
            dts = FLOAT_DTYPES + (torch.int64,)
        else:
            dts = ALL_DTYPES

        def _run_bin(
            _op: str = op_name,
            _b_mode: str = b_mode,
            _fn: Any = fn,
            _inplace_fn: Any = inplace_fn,
            _out_fn: Any = out_fn,
            _dts: tuple[torch.dtype, ...] = dts,
        ) -> Failure | None:
            """Run parity checks for a single binary operator across dtypes and broadcasts.

            Args:
                _op: Operator name.
                _b_mode: Value domain preset for the second operand.
                _fn: Out-of-place operator callable.
                _inplace_fn: Optional in-place operator callable.
                _out_fn: Optional ``.out=`` operator callable.
                _dts: Compatible dtypes to test.

            Returns:
                :class:`Failure` on mismatch, else ``None``.
            """
            for dt_idx, dt in enumerate(_dts):
                op_shapes = ((7, 5),) if (quick and dt_idx > 0) else _shapes_for_dtype(dt, quick=quick)
                for shape in op_shapes:
                    ca = _make_cpu_tensor(rng, shape, dt, mode="general")
                    cb = _make_cpu_tensor(rng, shape, dt, mode=_b_mode)
                    da = ca.to("densor:0")
                    db = cb.to("densor:0")

                    c_out = _fn(ca, cb)
                    d_out = _fn(da, db)
                    err = compare_tensors(d_out, c_out, label=f"{_op}[{_dtype_label(dt)},{_shape_label(shape)}]")
                    if err:
                        return err

                    # .out= overload (pre-sized & empty resize)
                    for init_shape in (c_out.shape, (0,)):
                        c_buf = torch.empty(init_shape, dtype=c_out.dtype)
                        d_buf = torch.empty(init_shape, dtype=c_out.dtype, device="densor:0")
                        c_ret = _out_fn(ca, cb, c_buf)
                        d_ret = _out_fn(da, db, d_buf)
                        if d_ret is not d_buf:
                            return Failure(ALIAS_VIOLATION, f"{_op}.out did not return passed out tensor")
                        err = compare_tensors(d_buf, c_ret, label=f"{_op}.out[{_dtype_label(dt)},{init_shape}]")
                        if err:
                            return err

                    # in-place overload (skip int64 div in-place which PyTorch forbids)
                    if _inplace_fn is not None and not (dt == torch.int64 and _op == BinaryOp.DIV) and dt != torch.bool:
                        ca_ip = ca.clone()
                        da_ip = ca_ip.to("densor:0")
                        _inplace_fn(ca_ip, cb)
                        d_ret = _inplace_fn(da_ip, db)
                        if d_ret is not da_ip:
                            return Failure(ALIAS_VIOLATION, f"{_op}_ did not return self")
                        err = compare_tensors(da_ip, ca_ip, label=f"{_op}_[{_dtype_label(dt)},{_shape_label(shape)}]")
                        if err:
                            return err

                if quick and dt_idx > 0:
                    continue

                # 0-D scalar densor broadcast & higher-rank (1,1,1) broadcast
                if _op != BinaryOp.THRESHOLD_BACKWARD:
                    ca2 = _make_cpu_tensor(rng, (7, 5), dt, mode="general")
                    da2 = ca2.to("densor:0")
                    sc_c = _make_cpu_tensor(rng, (), dt, mode=_b_mode)
                    sc_d = sc_c.to("densor:0")
                    err = compare_tensors(_fn(da2, sc_d), _fn(ca2, sc_c), label=f"{_op}_scalar_bcast[{_dtype_label(dt)}]")
                    if err:
                        return err

                    hi_c = _make_cpu_tensor(rng, (1, 1, 1), dt, mode=_b_mode)
                    hi_d = hi_c.to("densor:0")
                    err = compare_tensors(_fn(da2, hi_d), _fn(ca2, hi_c), label=f"{_op}_rank3_bcast[{_dtype_label(dt)}]")
                    if err:
                        return err

                # Views: transpose + slice + as_strided
                for vk in ("transpose", "slice", "as_strided"):
                    ca_b, da_b, ca_v, da_v = _to_densor_and_view(rng, (7, 5), dt, mode="general", view_kind=vk)
                    cb_b, db_b, cb_v, db_v = _to_densor_and_view(rng, (7, 5), dt, mode=_b_mode, view_kind=vk)
                    err = compare_tensors(_fn(da_v, db_v), _fn(ca_v, cb_v), label=f"{_op}[{_dtype_label(dt)},view={vk}]")
                    if err:
                        return err
                    if _inplace_fn is not None and not (dt == torch.int64 and _op == BinaryOp.DIV) and dt != torch.bool:
                        _inplace_fn(ca_v, cb_v)
                        _inplace_fn(da_v, db_v)
                        err = compare_tensors(da_b, ca_b, label=f"{_op}_[view={vk},base]")
                        if err:
                            return err
            return None

        cases.append((f"ops/binary/{op_name}", _run_bin))
    return cases


def _case_reductions_and_matmul(rng: random.Random) -> list[tuple[str, Callable[[], Failure | None]]]:
    """Build parity test cases for reductions and matrix multiplications.

    Args:
        rng: Seeded Python PRNG instance.

    Returns:
        List of ``(case_name, case_callable)`` pairs.
    """
    cases: list[tuple[str, Callable[[], Failure | None]]] = []

    def _reductions() -> Failure | None:
        """Verify ``sum``, ``mean``, ``amax``, and ``amin`` across dims, dtypes, and views.

        Returns:
            :class:`Failure` on mismatch, else ``None``.
        """
        for dt in ALL_DTYPES:
            c = _make_cpu_tensor(rng, (7, 4, 5), dt, mode="general")
            d = c.to("densor:0")

            # sum across full, dim=0, dim=1, multi-dim [0,2], empty dim=[], keepdim True/False
            for dim_arg in (None, 0, 1, -1, [0, 2], []):
                for keepdim in (False, True):
                    if dim_arg is None and keepdim:
                        continue
                    c_s = c.sum() if dim_arg is None else c.sum(dim=dim_arg, keepdim=keepdim)
                    d_s = d.sum() if dim_arg is None else d.sum(dim=dim_arg, keepdim=keepdim)
                    err = compare_tensors(d_s, c_s, scale=4.0, label=f"sum[{_dtype_label(dt)},dim={dim_arg},kd={keepdim}]")
                    if err:
                        return err

            for pair_fn in (torch.max, torch.min):
                for dim in (0, 1, -1):
                    for got, want, part in zip(pair_fn(d, dim), pair_fn(c, dim), ("values", "indices"), strict=True):
                        err = compare_tensors(got, want, label=f"{pair_fn.__name__}.{part}[{_dtype_label(dt)},dim={dim}]")
                        if err:
                            return err

            # sum with explicit dtype & sum(..., out=...)
            c_s64 = c.sum(dim=[0, 2], dtype=torch.float64)
            d_s64 = d.sum(dim=[0, 2], dtype=torch.float64)
            err = compare_tensors(d_s64, c_s64, label=f"sum_dtype_f64[{_dtype_label(dt)}]")
            if err:
                return err

            c_out_buf = torch.empty((0,), dtype=c_s64.dtype)
            d_out_buf = torch.empty((0,), dtype=c_s64.dtype, device="densor:0")
            c_ret = torch.sum(c, dim=[0, 2], dtype=torch.float64, out=c_out_buf)
            d_ret = torch.sum(d, dim=[0, 2], dtype=torch.float64, out=d_out_buf)
            if d_ret is not d_out_buf:
                return Failure(ALIAS_VIOLATION, "torch.sum(out=...) did not return passed out tensor")
            err = compare_tensors(d_out_buf, c_ret, label=f"sum.out[{_dtype_label(dt)}]")
            if err:
                return err

            # amax / amin (skip bool for amax/amin if unsupported, PyTorch supports bool amax/amin)
            for dim_arg in (None, 0, [0, 2]):
                for keepdim in (False, True):
                    if dim_arg is None and keepdim:
                        continue
                    c_mx = c.amax() if dim_arg is None else c.amax(dim=dim_arg, keepdim=keepdim)
                    d_mx = d.amax() if dim_arg is None else d.amax(dim=dim_arg, keepdim=keepdim)
                    err = compare_tensors(d_mx, c_mx, label=f"amax[{_dtype_label(dt)},dim={dim_arg},kd={keepdim}]")
                    if err:
                        return err

                    c_mn = c.amin() if dim_arg is None else c.amin(dim=dim_arg, keepdim=keepdim)
                    d_mn = d.amin() if dim_arg is None else d.amin(dim=dim_arg, keepdim=keepdim)
                    err = compare_tensors(d_mn, c_mn, label=f"amin[{_dtype_label(dt)},dim={dim_arg},kd={keepdim}]")
                    if err:
                        return err

            if dt in FLOAT_DTYPES:
                err = compare_tensors(d.mean(), c.mean(), scale=4.0, label=f"mean[{_dtype_label(dt)}]")
                if err:
                    return err
                err = compare_tensors(d.mean(dim=1, keepdim=True), c.mean(dim=1, keepdim=True), scale=4.0, label=f"mean_dim1[{_dtype_label(dt)}]")
                if err:
                    return err

        # Non-contiguous view reduction
        c_b, d_b, c_v, d_v = _to_densor_and_view(rng, (7, 5), torch.float32, view_kind="slice")
        err = compare_tensors(d_v.sum(dim=0), c_v.sum(dim=0), label="sum_slice_view")
        if err:
            return err
        return None

    cases.append(("ops/reductions", _reductions))

    def _matmul_and_addmm() -> Failure | None:
        """Verify ``mm`` and ``addmm`` across dtypes, bias shapes, and transposed views.

        Returns:
            :class:`Failure` on mismatch, else ``None``.
        """
        for dt in FLOAT_DTYPES:
            ca = _make_cpu_tensor(rng, (7, 5), dt)
            cb = _make_cpu_tensor(rng, (5, 4), dt)
            da = ca.to("densor:0")
            db = cb.to("densor:0")

            # mm normal & .out=
            err = compare_tensors(torch.mm(da, db), torch.mm(ca, cb), scale=4.0, label=f"mm[{_dtype_label(dt)}]")
            if err:
                return err

            c_out = torch.empty((0,), dtype=dt)
            d_out = torch.empty((0,), dtype=dt, device="densor:0")
            d_ret = torch.mm(da, db, out=d_out)
            if d_ret is not d_out:
                return Failure(ALIAS_VIOLATION, "torch.mm.out did not return out tensor")
            err = compare_tensors(d_out, torch.mm(ca, cb, out=c_out), scale=4.0, label=f"mm.out[{_dtype_label(dt)}]")
            if err:
                return err

            # addmm with 1D (4,), 2D (1,4), and 2D (7,4) bias + out=
            for bias_shape in ((4,), (1, 4), (7, 4)):
                cbias = _make_cpu_tensor(rng, bias_shape, dt)
                dbias = cbias.to("densor:0")
                c_res = torch.addmm(cbias, ca, cb, beta=0.5, alpha=1.5)
                d_res = torch.addmm(dbias, da, db, beta=0.5, alpha=1.5)
                err = compare_tensors(d_res, c_res, scale=5.0, label=f"addmm[{_dtype_label(dt)},bias={bias_shape}]")
                if err:
                    return err

            c_add_out = torch.empty((7, 4), dtype=dt)
            d_add_out = torch.empty((7, 4), dtype=dt, device="densor:0")
            cbias1 = _make_cpu_tensor(rng, (4,), dt)
            dbias1 = cbias1.to("densor:0")
            torch.addmm(cbias1, ca, cb, beta=0.5, alpha=1.5, out=c_add_out)
            d_ret2 = torch.addmm(dbias1, da, db, beta=0.5, alpha=1.5, out=d_add_out)
            if d_ret2 is not d_add_out:
                return Failure(ALIAS_VIOLATION, "torch.addmm.out did not return out tensor")
            err = compare_tensors(d_add_out, c_add_out, scale=5.0, label=f"addmm.out[{_dtype_label(dt)}]")
            if err:
                return err

            # Non-contiguous transposed mm
            ct_b, dt_b, ct_v, dt_v = _to_densor_and_view(rng, (5, 7), dt, view_kind="transpose")
            err = compare_tensors(torch.mm(dt_v, db), torch.mm(ct_v, cb), scale=4.0, label=f"mm_transposed[{_dtype_label(dt)}]")
            if err:
                return err

        # Integer mm should fall back cleanly to CPU without error
        ci_a = _make_cpu_tensor(rng, (5, 3), torch.int64)
        ci_b = _make_cpu_tensor(rng, (3, 4), torch.int64)
        err = compare_tensors(torch.mm(ci_a.to("densor:0"), ci_b.to("densor:0")), torch.mm(ci_a, ci_b), label="mm_int64")
        if err:
            return err
        return None

    cases.append(("ops/mm_and_addmm", _matmul_and_addmm))
    return cases


def _case_cpu_fallback_ops(rng: random.Random) -> list[tuple[str, Callable[[], Failure | None]]]:
    """Build parity test cases exercising ``_cpu_fallback`` operators and aliasing.

    Args:
        rng: Seeded Python PRNG instance.

    Returns:
        List of ``(case_name, case_callable)`` pairs.
    """
    cases: list[tuple[str, Callable[[], Failure | None]]] = []

    def _fallback_suite() -> Failure | None:
        """Verify multi-output, normalization, indexing, foreach, and boolean fallback ops.

        Returns:
            :class:`Failure` on mismatch, else ``None``.
        """
        # sort + multi-output sort(out=(v, i)) aliasing
        cx = _make_cpu_tensor(rng, (7, 6), torch.float32)
        dx = cx.to("densor:0")
        cv, ci = torch.sort(cx, dim=-1)
        dv, di = torch.sort(dx, dim=-1)
        err = compare_tensors(dv, cv, label="sort.values") or compare_tensors(di, ci, label="sort.indices")
        if err:
            return err

        ov_c, oi_c = torch.empty_like(cx), torch.empty(cx.shape, dtype=torch.int64)
        ov_d, oi_d = torch.empty_like(dx), torch.empty(dx.shape, dtype=torch.int64, device="densor:0")
        res_c = torch.sort(cx, dim=-1, out=(ov_c, oi_c))
        res_d = torch.sort(dx, dim=-1, out=(ov_d, oi_d))
        if res_d.values is not ov_d or res_d.indices is not oi_d:
            return Failure(ALIAS_VIOLATION, "torch.sort(out=...) did not preserve output tuple identity")
        err = compare_tensors(ov_d, res_c.values, label="sort.out.values") or compare_tensors(oi_d, res_c.indices, label="sort.out.indices")
        if err:
            return err

        # layer_norm + softmax + cumsum + argmax
        for dt in (torch.float32, torch.float16, torch.bfloat16):
            cx_f = _make_cpu_tensor(rng, (7, 8), dt)
            dx_f = cx_f.to("densor:0")
            cw = _make_cpu_tensor(rng, (8,), dt)
            cb = _make_cpu_tensor(rng, (8,), dt)
            dw, db = cw.to("densor:0"), cb.to("densor:0")
            c_ln = torch.nn.functional.layer_norm(cx_f, (8,), cw, cb)
            d_ln = torch.nn.functional.layer_norm(dx_f, (8,), dw, db)
            err = compare_tensors(d_ln, c_ln, scale=2.0, label=f"layer_norm[{_dtype_label(dt)}]")
            if err:
                return err

            c_sm = torch.softmax(cx_f, dim=-1)
            d_sm = torch.softmax(dx_f, dim=-1)
            err = compare_tensors(d_sm, c_sm, scale=2.0, label=f"softmax[{_dtype_label(dt)}]")
            if err:
                return err

        err = compare_tensors(dx.cumsum(dim=0), cx.cumsum(dim=0), scale=2.0, label="cumsum_dim0")
        if err:
            return err
        err = compare_tensors(dx.argmax(dim=-1), cx.argmax(dim=-1), label="argmax")
        if err:
            return err

        # bmm
        cb1 = _make_cpu_tensor(rng, (5, 3, 4), torch.float32)
        cb2 = _make_cpu_tensor(rng, (5, 4, 2), torch.float32)
        err = compare_tensors(torch.bmm(cb1.to("densor:0"), cb2.to("densor:0")), torch.bmm(cb1, cb2), scale=3.0, label="bmm")
        if err:
            return err

        # where, cat, index_select
        cond_c = cx > 0
        cond_d = dx > 0
        cy = _make_cpu_tensor(rng, (7, 6), torch.float32)
        dy = cy.to("densor:0")
        err = compare_tensors(torch.where(cond_d, dx, dy), torch.where(cond_c, cx, cy), label="where")
        if err:
            return err
        err = compare_tensors(torch.cat([dx, dy], dim=0), torch.cat([cx, cy], dim=0), label="cat_dim0")
        if err:
            return err
        idx_c = torch.tensor([0, 3, 5, 1], dtype=torch.int64)
        err = compare_tensors(torch.index_select(dx, 0, idx_c.to("densor:0")), torch.index_select(cx, 0, idx_c), label="index_select")
        if err:
            return err

        # foreach list in-place writeback with slices
        f1_c = _make_cpu_tensor(rng, (7, 4), torch.float32)
        f2_c = _make_cpu_tensor(rng, (5,), torch.float32)
        f1_d = f1_c.to("densor:0")
        f2_d = f2_c.to("densor:0")
        torch._foreach_add_([f1_c[:5], f2_c], 1.25)
        torch._foreach_add_([f1_d[:5], f2_d], 1.25)
        err = compare_tensors(f1_d, f1_c, label="foreach_add_base1") or compare_tensors(f2_d, f2_c, label="foreach_add_base2")
        if err:
            return err

        # Boolean logical ops
        ba = _make_cpu_tensor(rng, (7, 5), torch.bool)
        bb = _make_cpu_tensor(rng, (7, 5), torch.bool)
        ba_d, bb_d = ba.to("densor:0"), bb.to("densor:0")
        err = (
            compare_tensors(ba_d & bb_d, ba & bb, label="bool_and")
            or compare_tensors(ba_d | bb_d, ba | bb, label="bool_or")
            or compare_tensors(~ba_d, ~ba, label="bool_not")
        )
        if err:
            return err
        return None

    cases.append(("ops/cpu_fallback_suite", _fallback_suite))
    return cases


def _case_random_fuzz(rng: random.Random, count: int) -> list[tuple[str, Callable[[], Failure | None]]]:
    """Generate deterministic randomized differential fuzz cases across ATen ops.

    Args:
        rng: Seeded Python PRNG instance.
        count: Number of fuzz cases to generate.

    Returns:
        List of ``(case_name, case_callable)`` pairs.
    """
    cases: list[tuple[str, Callable[[], Failure | None]]] = []
    unary_specs = _unary_specs()
    fuzz_shapes = ((1,), (5,), (7, 5), (6, 4), (5, 3, 4), (3, 2, 3, 2))
    views = ("base", "transpose", "slice", "as_strided")
    bin_choices = (BinaryOp.ADD, BinaryOp.SUB, BinaryOp.MUL, BinaryOp.DIV)

    for i in range(count):
        case_seed = rng.randrange(0, 2**31 - 1)
        local_rng = random.Random(case_seed)
        kind = local_rng.choice(["unary", "binary", "reduce", "mm", "fallback"])
        shape = local_rng.choice(fuzz_shapes)
        view_kind = local_rng.choice(views)

        def _run_fuzz(
            _seed: int = case_seed,
            _kind: str = kind,
            _shape: tuple[int, ...] = shape,
            _vk: str = view_kind,
        ) -> Failure | None:
            """Execute one reproducible differential fuzz case against CPU PyTorch.

            Args:
                _seed: Per-case PRNG seed.
                _kind: Operator family tag.
                _shape: Tensor shape tuple.
                _vk: View transformation preset name.

            Returns:
                :class:`Failure` on mismatch, else ``None``.
            """
            r = random.Random(_seed)
            # Re-consume the two draws used at generation time so rng stays deterministic
            _ = r.choice(["unary", "binary", "reduce", "mm", "fallback"])
            _ = r.choice(fuzz_shapes)
            _ = r.choice(views)

            if _kind == "unary":
                op_name, mode, float_only, fn, inplace_fn, out_fn = r.choice(unary_specs)
                compat = _unary_compatible_dtypes(op_name, float_only, ALL_DTYPES)
                dt = r.choice(compat)
                variant = r.choice(["normal", "inplace", "out"])
                c_b, d_b, c_v, d_v = _to_densor_and_view(r, _shape, dt, mode=mode, view_kind=_vk)
                if variant == "inplace" and inplace_fn is not None and dt != torch.bool and not (dt == torch.int64 and op_name == "add_scalar_f"):
                    inplace_fn(c_v)
                    inplace_fn(d_v)
                    return compare_tensors(d_b, c_b, label=f"fuzz_{op_name}_{_dtype_label(dt)}_{_vk}")
                if variant == "out" and out_fn is not None and fn(c_v).dtype == dt:
                    c_out = torch.empty_like(c_v)
                    d_out = torch.empty(c_v.shape, dtype=dt, device="densor:0")
                    out_fn(c_v, c_out)
                    out_fn(d_v, d_out)
                    return compare_tensors(d_out, c_out, label=f"fuzz_{op_name}.out_{_dtype_label(dt)}")
                return compare_tensors(fn(d_v), fn(c_v), label=f"fuzz_{op_name}_{_dtype_label(dt)}_{_vk}")

            if _kind == "binary":
                op = r.choice(bin_choices)
                dts = FLOAT_DTYPES + (torch.int64,) if op != BinaryOp.ADD else ALL_DTYPES
                dt = r.choice(dts)
                b_mode = "nonzero" if op == BinaryOp.DIV else "general"
                c_ab, d_ab, c_av, d_av = _to_densor_and_view(r, _shape, dt, mode="general", view_kind=_vk)
                c_bb, d_bb, c_bv, d_bv = _to_densor_and_view(r, _shape, dt, mode=b_mode, view_kind=_vk)
                fn = {BinaryOp.ADD: torch.add, BinaryOp.SUB: torch.sub, BinaryOp.MUL: torch.mul, BinaryOp.DIV: torch.div}[op]
                if r.random() < 0.3 and dt != torch.bool and not (dt == torch.int64 and op == BinaryOp.DIV):
                    ip_name = f"{op}_"
                    getattr(c_av, ip_name)(c_bv)
                    getattr(d_av, ip_name)(d_bv)
                    return compare_tensors(d_ab, c_ab, label=f"fuzz_{ip_name}_{_dtype_label(dt)}_{_vk}")
                return compare_tensors(fn(d_av, d_bv), fn(c_av, c_bv), label=f"fuzz_{op}_{_dtype_label(dt)}_{_vk}")

            if _kind == "reduce":
                dt = r.choice(ALL_DTYPES)
                c_b, d_b, c_v, d_v = _to_densor_and_view(r, _shape, dt, mode="general", view_kind=_vk)
                op = r.choice([ReduceOp.SUM, ReduceOp.AMAX, ReduceOp.AMIN, ReduceOp.MEAN])
                if op == ReduceOp.MEAN and dt not in FLOAT_DTYPES:
                    op = ReduceOp.SUM
                dim_choices: list[Any] = [None] + list(range(c_v.ndim))
                if c_v.ndim >= 2:
                    dim_choices.append([0, c_v.ndim - 1])
                dim_arg = r.choice(dim_choices)
                keepdim = r.choice([False, True]) if dim_arg is not None else False
                if op == ReduceOp.SUM:
                    c_r = c_v.sum() if dim_arg is None else c_v.sum(dim=dim_arg, keepdim=keepdim)
                    d_r = d_v.sum() if dim_arg is None else d_v.sum(dim=dim_arg, keepdim=keepdim)
                elif op == ReduceOp.MEAN:
                    c_r = c_v.mean() if dim_arg is None else c_v.mean(dim=dim_arg, keepdim=keepdim)
                    d_r = d_v.mean() if dim_arg is None else d_v.mean(dim=dim_arg, keepdim=keepdim)
                elif op == ReduceOp.AMAX:
                    c_r = c_v.amax() if dim_arg is None else c_v.amax(dim=dim_arg, keepdim=keepdim)
                    d_r = d_v.amax() if dim_arg is None else d_v.amax(dim=dim_arg, keepdim=keepdim)
                else:
                    c_r = c_v.amin() if dim_arg is None else c_v.amin(dim=dim_arg, keepdim=keepdim)
                    d_r = d_v.amin() if dim_arg is None else d_v.amin(dim=dim_arg, keepdim=keepdim)
                return compare_tensors(d_r, c_r, scale=4.0, label=f"fuzz_{op}_{_dtype_label(dt)}_dim={dim_arg}")

            if _kind == "mm":
                dt = r.choice(FLOAT_DTYPES)
                m = r.choice([1, 5, 7, 11])
                k = r.choice([3, 5, 8])
                n = r.choice([2, 4, 7])
                ca = _make_cpu_tensor(r, (m, k), dt)
                cb = _make_cpu_tensor(r, (k, n), dt)
                da, db = ca.to("densor:0"), cb.to("densor:0")
                if r.random() < 0.5:
                    return compare_tensors(torch.mm(da, db), torch.mm(ca, cb), scale=4.0, label=f"fuzz_mm_{_dtype_label(dt)}")
                bias_shape = r.choice([(n,), (1, n), (m, n)])
                cbias = _make_cpu_tensor(r, bias_shape, dt)
                return compare_tensors(
                    torch.addmm(cbias.to("densor:0"), da, db, beta=0.5, alpha=1.25),
                    torch.addmm(cbias, ca, cb, beta=0.5, alpha=1.25),
                    scale=5.0,
                    label=f"fuzz_addmm_{_dtype_label(dt)}",
                )

            # fallback op
            dt = r.choice((torch.float32, torch.float16, torch.bfloat16))
            cx = _make_cpu_tensor(r, (7, 6), dt)
            dx = cx.to("densor:0")
            fb_op = r.choice(["softmax", "layer_norm", "sort", "cumsum"])
            if fb_op == "softmax":
                return compare_tensors(torch.softmax(dx, dim=-1), torch.softmax(cx, dim=-1), scale=2.0, label="fuzz_softmax")
            if fb_op == "layer_norm":
                return compare_tensors(
                    torch.nn.functional.layer_norm(dx, (6,)),
                    torch.nn.functional.layer_norm(cx, (6,)),
                    scale=2.0,
                    label="fuzz_layer_norm",
                )
            if fb_op == "sort":
                cv, ci = torch.sort(cx, dim=0)
                dv, di = torch.sort(dx, dim=0)
                return compare_tensors(dv, cv, label="fuzz_sort.v") or compare_tensors(di, ci, label="fuzz_sort.i")
            return compare_tensors(dx.cumsum(dim=-1), cx.cumsum(dim=-1), scale=2.0, label="fuzz_cumsum")

        cases.append((f"ops/fuzz/{i:03d}_{kind}_{_shape_label(shape)}_{view_kind}", _run_fuzz))
    return cases


def run_ops_suite(
    *,
    seed: int = 1337,
    fuzz_cases: int = 40,
    quick: bool = False,
    case_filter: str | None = None,
    fail_fast: bool = False,
    baseline: dict[str, dict[str, int]] | None = None,
    on_case_done: Callable[[CaseResult], None] | None = None,
) -> list[CaseResult]:
    """Run deterministic and fuzzed op parity checks against CPU ground truth.

    Args:
        seed: Deterministic PRNG seed for test generation.
        fuzz_cases: Number of randomized differential fuzz cases to generate.
        quick: Run a reduced smoke subset when ``True``.
        case_filter: Optional case substring or glob pattern.
        fail_fast: Stop immediately on the first failed case when ``True``.
        baseline: Baseline allocation metrics for leak detection.
        on_case_done: Optional callback invoked after each case finishes.

    Returns:
        List of :class:`CaseResult` outcomes for executed op cases.
    """
    rng = random.Random(seed)
    all_cases: list[tuple[str, Callable[[], Failure | None]]] = []
    all_cases.extend(_case_copy_cast_and_inits(rng))
    all_cases.extend(_case_unary_matrix(rng, quick=quick))
    all_cases.extend(_case_binary_matrix(rng, quick=quick))
    all_cases.extend(_case_reductions_and_matmul(rng))
    all_cases.extend(_case_cpu_fallback_ops(rng))
    n_fuzz = min(fuzz_cases, 12) if quick else fuzz_cases
    if n_fuzz > 0:
        all_cases.extend(_case_random_fuzz(rng, n_fuzz))

    base = baseline if baseline is not None else {}
    results: list[CaseResult] = []
    for name, fn in all_cases:
        if case_filter and case_filter not in name and not fnmatch.fnmatch(name, case_filter):
            continue
        res = _run_isolated(name, fn, base)
        results.append(res)
        if on_case_done is not None:
            on_case_done(res)
        if fail_fast and not res.ok:
            break
    return results
