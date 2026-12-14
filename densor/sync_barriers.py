"""Host synchronization barrier and ``shaperules`` data-dependent shape classification."""

from __future__ import annotations

from typing import Any

import torch

try:
    import shaperules as _sr

    _TORCH_RULES: Any | None = _sr.library("torch")
except ImportError:  # pragma: no cover - optional fallback if shaperules is absent
    _sr = None  # type: ignore[assignment]
    _TORCH_RULES = None

_EXPLICIT_SYNC_BARRIER_OPS: frozenset[str] = frozenset(
    {
        "aten::_local_scalar_dense",
        "aten::equal",
    }
)

_DATA_DEPENDENT_OPS: frozenset[str] = frozenset(
    {
        "aten::nonzero",
        "aten::nonzero_numpy",
        "aten::argwhere",
        "aten::masked_select",
        "aten::_unique",
        "aten::_unique2",
        "aten::unique_dim",
        "aten::unique_consecutive",
        "aten::unique_dim_consecutive",
        "aten::bincount",
    }
)

_FAST_STATIC_OPS: frozenset[str] = frozenset(
    {
        "aten::relu",
        "aten::relu_",
        "aten::add",
        "aten::add_",
        "aten::sub",
        "aten::sub_",
        "aten::mul",
        "aten::mul_",
        "aten::div",
        "aten::div_",
        "aten::mm",
        "aten::addmm",
        "aten::_scaled_mm",
        "aten::bmm",
        "aten::convolution",
        "aten::convolution_backward",
        "aten::convolution_overrideable",
        "aten::convolution_backward_overrideable",
        "aten::zero_",
        "aten::fill_",
        "aten::normal_",
        "aten::uniform_",
        "aten::neg",
        "aten::neg_",
        "aten::abs",
        "aten::abs_",
        "aten::exp",
        "aten::exp_",
        "aten::log",
        "aten::log_",
        "aten::sin",
        "aten::sin_",
        "aten::cos",
        "aten::cos_",
        "aten::tanh",
        "aten::tanh_",
        "aten::sigmoid",
        "aten::sigmoid_",
        "aten::sqrt",
        "aten::sqrt_",
        "aten::rsqrt",
        "aten::rsqrt_",
        "aten::gelu",
        "aten::silu",
        "aten::silu_",
        "aten::pow",
        "aten::clamp",
        "aten::lerp",
        "aten::lerp_",
        "aten::addcmul",
        "aten::addcmul_",
        "aten::addcdiv",
        "aten::addcdiv_",
        "aten::where",
        "aten::threshold_backward",
        "aten::silu_backward",
        "aten::gelu_backward",
        "aten::sigmoid_backward",
        "aten::tanh_backward",
        "aten::sum",
        "aten::mean",
        "aten::amax",
        "aten::amin",
        "aten::all",
        "aten::any",
        "aten::argmax",
        "aten::argmin",
        "aten::eq",
        "aten::ne",
        "aten::lt",
        "aten::le",
        "aten::gt",
        "aten::ge",
        "aten::arange",
        "aten::cumsum",
        "aten::cat",
        "aten::tril",
        "aten::triu",
        "aten::isneginf",
        "aten::unfold",
        "aten::sign",
        "aten::sign_",
        "aten::softplus",
        "aten::clamp_",
        "aten::clamp_min",
        "aten::clamp_min_",
        "aten::clamp_max",
        "aten::clamp_max_",
        "aten::bitwise_not",
        "aten::bitwise_not_",
        "aten::bitwise_and",
        "aten::bitwise_and_",
        "aten::bitwise_or",
        "aten::bitwise_or_",
        "aten::bitwise_xor",
        "aten::bitwise_xor_",
        "aten::remainder",
        "aten::remainder_",
        "aten::floor_divide",
        "aten::floor_divide_",
        "aten::masked_fill",
        "aten::masked_fill_",
        "aten::linalg_solve_triangular",
        "aten::topk",
        "aten::sort",
        "aten::histc",
        "aten::_cummax_helper",
        "aten::cummax",
        "aten::gather",
        "aten::scatter",
        "aten::scatter_",
        "aten::scatter_add",
        "aten::scatter_add_",
        "aten::searchsorted",
        "aten::_grouped_mm",
    }
)


def shaperules_is_available() -> bool:
    """Return whether ``shaperules.library("torch")`` is loaded and active.

    Returns:
        ``True`` when ``shaperules`` is importable and its ``torch`` dialect loaded.
    """
    return _sr is not None and _TORCH_RULES is not None


def _is_concrete_int(val: Any) -> bool:
    """Return whether ``val`` is a plain integer dimension (not ``bool`` or symbolic).

    Args:
        val: Candidate dimension size from a ``shaperules`` outcome.

    Returns:
        ``True`` if ``val`` is an exact ``int`` and not a ``bool``.
    """
    return isinstance(val, int) and not isinstance(val, bool)


def _outcome_is_concrete_static(outcome: Any) -> bool:
    """Return whether a ``shaperules`` outcome resolves to concrete integer shape(s).

    Args:
        outcome: Outcome returned by a ``shaperules.library("torch")`` rule.

    Returns:
        ``True`` when ``outcome`` is ``Known`` and every dimension is a concrete ``int``.
    """
    if _sr is None or not isinstance(outcome, _sr.Known):
        return False
    val = outcome.value
    if not isinstance(val, tuple):
        return False
    if val and isinstance(val[0], tuple):
        return all(isinstance(shape, tuple) and all(_is_concrete_int(d) for d in shape) for shape in val)
    return all(_is_concrete_int(d) for d in val)


def _tensor_shape_tuple(t: torch.Tensor) -> tuple[int, ...]:
    """Extract an integer shape tuple from a PyTorch tensor.

    Args:
        t: Source PyTorch tensor.

    Returns:
        Tuple of integer dimension sizes.
    """
    return tuple(int(d) for d in t.shape)


def _build_shaperules_index_key(indices: Any) -> tuple[Any, ...] | Any | None:
    """Translate ATen ``aten::index`` index arguments into a ``shaperules`` key.

    Args:
        indices: Sequence of index tensors/``None`` slices from ``aten::index``.

    Returns:
        A ``shaperules`` key tuple (with ``Mask`` / ``IntArray`` / ``slice(None)``),
        or ``None`` if unsupported.
    """
    if _sr is None:
        return None
    if not isinstance(indices, (list, tuple)):
        return None
    if len(indices) == 1 and isinstance(indices[0], torch.Tensor) and indices[0].dtype == torch.bool:
        return _sr.Mask(_tensor_shape_tuple(indices[0]))
    key_parts: list[Any] = []
    for item in indices:
        if item is None:
            key_parts.append(slice(None))
        elif isinstance(item, torch.Tensor):
            shape = _tensor_shape_tuple(item)
            if item.dtype == torch.bool:
                key_parts.append(_sr.Mask(shape))
            else:
                key_parts.append(_sr.IntArray(shape))
        else:
            return None
    return tuple(key_parts)


def check_shaperules_static_shape(op_name: str, args: tuple[Any, ...]) -> bool | None:
    """Evaluate output-shape staticness for ``op_name`` via ``shaperules.library("torch")``.

    Args:
        op_name: Qualified ATen operator name (for example ``"aten::nonzero"``).
        args: Boxed ATen argument tuple for the operator invocation.

    Returns:
        ``True`` if ``shaperules`` proves a concrete static output shape, ``False`` if
        the output shape is data-dependent / symbolic (such as ``PolyForm``), or ``None``
        when ``shaperules`` is unavailable or has no matching rule.
    """
    if _sr is None or _TORCH_RULES is None:
        return None

    try:
        if op_name in ("aten::nonzero", "aten::nonzero_numpy", "aten::argwhere"):
            if args and isinstance(args[0], torch.Tensor):
                outcome = _TORCH_RULES.argwhere(_sr.Mask(_tensor_shape_tuple(args[0])))
                return _outcome_is_concrete_static(outcome)
            return None

        if op_name == "aten::masked_select":
            if len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
                outcome = _TORCH_RULES.index(
                    _tensor_shape_tuple(args[0]),
                    _sr.Mask(_tensor_shape_tuple(args[1])),
                )
                return _outcome_is_concrete_static(outcome)
            return None

        if op_name == "aten::index":
            if len(args) >= 2 and isinstance(args[0], torch.Tensor):
                key = _build_shaperules_index_key(args[1])
                if key is None:
                    return None
                outcome = _TORCH_RULES.index(_tensor_shape_tuple(args[0]), key)
                return _outcome_is_concrete_static(outcome)
            return None

        if op_name in ("aten::mm", "aten::matmul"):
            if len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
                outcome = _TORCH_RULES.matmul(
                    _tensor_shape_tuple(args[0]),
                    _tensor_shape_tuple(args[1]),
                )
                return _outcome_is_concrete_static(outcome)
            return None

        if op_name == "aten::addmm":
            if len(args) >= 3 and isinstance(args[1], torch.Tensor) and isinstance(args[2], torch.Tensor):
                outcome = _TORCH_RULES.matmul(
                    _tensor_shape_tuple(args[1]),
                    _tensor_shape_tuple(args[2]),
                )
                return _outcome_is_concrete_static(outcome)
            return None

        if op_name in ("aten::add", "aten::sub", "aten::mul", "aten::div"):
            if len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
                outcome = _TORCH_RULES.broadcast(
                    _tensor_shape_tuple(args[0]),
                    _tensor_shape_tuple(args[1]),
                )
                return _outcome_is_concrete_static(outcome)
            return None
    except Exception:
        return None

    return None


def _has_bool_mask_index(args: tuple[Any, ...]) -> bool:
    """Return whether ``aten::index`` / ``_index_put_impl_`` arguments include a bool mask.

    Args:
        args: Boxed ATen operator arguments.

    Returns:
        ``True`` if any tensor index in ``args[1]`` has ``dtype == torch.bool``.
    """
    if len(args) < 2 or not isinstance(args[1], (list, tuple)):
        return False
    return any(isinstance(item, torch.Tensor) and item.dtype == torch.bool for item in args[1])


def is_data_dependent_op(
    op_name: str,
    overload_name: str = "",
    args: tuple[Any, ...] = (),
) -> bool:
    """Return whether ``op_name`` produces a data-dependent output shape needing a sync barrier.

    Uses an O(1) static fast-path allowlist for common native ops, consults
    ``shaperules.library("torch")`` for symbolic/mask-dependent indexing and
    selection rules, and flags ATen value-dependent shape operators such as
    ``nonzero``, ``unique``, ``masked_select``, and ``bincount``.

    Args:
        op_name: Qualified ATen operator name.
        overload_name: ATen overload suffix.
        args: Boxed operator arguments.

    Returns:
        ``True`` if the op's output shape depends on tensor data values.
    """
    if op_name in _FAST_STATIC_OPS:
        return False

    if op_name in _DATA_DEPENDENT_OPS:
        if args and shaperules_is_available():
            static = check_shaperules_static_shape(op_name, args)
            if static is True:
                return False
        return True

    if op_name == "aten::repeat_interleave":
        if overload_name == "Tensor":
            return True
        if len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
            return True
        return False

    if op_name in ("aten::index", "aten::_index_put_impl_"):
        if op_name == "aten::index" and args and shaperules_is_available():
            static = check_shaperules_static_shape(op_name, args)
            if static is not None:
                return not static
        return _has_bool_mask_index(args)

    return False


def is_sync_barrier_op(
    op_name: str,
    overload_name: str = "",
    args: tuple[Any, ...] = (),
) -> bool:
    """Return whether ``op_name`` requires draining async worker queues before running.

    Args:
        op_name: Qualified ATen operator name.
        overload_name: ATen overload suffix.
        args: Boxed operator arguments.

    Returns:
        ``True`` for explicit host synchronization points and data-dependent ops.
    """
    if op_name in _EXPLICIT_SYNC_BARRIER_OPS:
        return True

    if op_name == "aten::_copy_from" and len(args) >= 2:
        src, dst = args[0], args[1]
        if (
            isinstance(src, torch.Tensor)
            and src.device.type == "densor"
            and isinstance(dst, torch.Tensor)
            and dst.device.type != "densor"
        ):
            return True

    if op_name == "aten::_to_copy" and len(args) >= 4:
        target_dev = args[3]
        if isinstance(target_dev, torch.device) and target_dev.type != "densor":
            return True

    return is_data_dependent_op(op_name, overload_name, args)
