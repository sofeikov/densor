"""PyTorch operations that a worker runs by their name with the ``ATEN`` command.

The list is fixed. The controller and the worker both check it, so a request cannot start an operation
that reads a file or changes its input. Each operation here only computes new tensors from its input.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch

from .enums import Backend

# Row ``i`` of each result needs only row ``i`` of each input. So each worker can use its own rows.
ROWWISE_ATEN_OPS: frozenset[str] = frozenset(
    """
    max_pool2d_with_indices max_pool3d_with_indices avg_pool2d avg_pool3d _adaptive_avg_pool2d _adaptive_avg_pool3d
    adaptive_max_pool2d upsample_linear1d upsample_bilinear2d upsample_bicubic2d upsample_trilinear3d
    _upsample_bilinear2d_aa _upsample_bicubic2d_aa grid_sampler_2d grid_sampler_3d
    reflection_pad1d reflection_pad2d reflection_pad3d replication_pad1d replication_pad2d replication_pad3d
    im2col pixel_shuffle pixel_unshuffle avg_pool2d_backward _adaptive_avg_pool2d_backward max_pool2d_with_indices_backward
    hardswish hardsigmoid hardtanh elu mish hardshrink softshrink hardswish_backward hardsigmoid_backward hardtanh_backward
    elu_backward erf erfc erfinv acos asin atan sinh cosh asinh acosh atanh tan log2 log10 log1p exp2 frac sgn lgamma digamma
    nan_to_num
    """.split()
)

# These operations need all rows on one worker.
ATEN_OPS: frozenset[str] = ROWWISE_ATEN_OPS | frozenset(
    """
    sum nansum prod cumprod linalg_vector_norm norm logsumexp logcumsumexp aminmax median kthvalue roll flip glu glu_backward
    _weight_norm_interface addmv addr dot vdot index_add scatter_reduce masked_fill col2im atan2 hypot fmod logaddexp
    logaddexp2 linalg_cross _cdist_forward linalg_inv_ex linalg_cholesky_ex mse_loss smooth_l1_loss huber_loss
    binary_cross_entropy renorm channel_shuffle upsample_linear1d_backward upsample_bilinear2d_backward
    upsample_bicubic2d_backward grid_sampler_2d_backward reflection_pad2d_backward replication_pad2d_backward
    complex polar _fft_c2c _fft_c2r _fft_r2c embedding masked_scatter
    """.split()
)

# The other commands expect real numbers, so these operations use this way only for complex numbers.
COMPLEX_ATEN_OPS: frozenset[str] = frozenset(
    """
    add sub mul div neg abs angle conj_physical _conj_physical reciprocal pow square exp log sqrt rsqrt sin cos tanh sgn eq ne
    where mean mm bmm addmm baddbmm masked_fill fill
    """.split()
)


def _inputs(schema: Any) -> list[tuple[str, str]]:
    """Return the name and the type of each argument that is not a destination.

    Args:
        schema: Schema of an overload.

    Returns:
        Names and types.
    """
    return [(arg.name, str(arg.type)) for arg in schema.arguments if not arg.is_out]


def numbers_to_tensors(schema: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
    """Replace a Python number by a tensor where the operation needs a tensor.

    PyTorch gives the 2 of ``torch.fmod(x, 2)`` to a backend as a number, although the argument is a tensor.
    The new tensor has the number type that keeps the type of the result: a number does not change
    ``float16`` to ``float32``.

    Args:
        schema: Schema of the overload.
        args: Arguments in the order of the schema.

    Returns:
        Arguments with tensors.
    """
    if not any(isinstance(v, bool | int | float | complex) and str(s.type) == "Tensor" for s, v in zip(schema.arguments, args, strict=False)):
        return args
    peer = next((v for v in args if isinstance(v, torch.Tensor)), torch.empty(0))
    changed = list(args)
    for at, (spec, value) in enumerate(zip(schema.arguments, args, strict=False)):
        if isinstance(value, bool | int | float | complex) and str(spec.type) == "Tensor":
            changed[at] = torch.tensor(value, dtype=torch.result_type(peer.new_empty(1, device=Backend.META), value))
    return tuple(changed)


@lru_cache(maxsize=1024)
def pure_overload(op_name: str, overload_name: str, has_complex: bool = False) -> tuple[str, str, Any] | None:
    """Find the variant of an operation that returns new tensors.

    *Example:* ``aten::sum.IntList_out`` and ``aten::sum.dim_IntList`` both give ``("sum", "dim_IntList")``,
    and ``aten::masked_fill_.Scalar`` gives ``("masked_fill", "Scalar")``.

    Args:
        op_name: Qualified name of the operation.
        overload_name: Name of the overload.
        has_complex: Whether an argument has complex numbers. Then :data:`COMPLEX_ATEN_OPS` count too.

    Returns:
        Name, overload, and the callable, or ``None`` if the operation is not in the list.
    """
    base = op_name.removeprefix("aten::")
    allowed = ATEN_OPS | COMPLEX_ATEN_OPS if has_complex else ATEN_OPS
    pure = base if base in allowed else base.removesuffix("_")
    if pure not in allowed or not hasattr(torch.ops.aten, pure) or not hasattr(torch.ops.aten, base):
        return None
    given = getattr(getattr(torch.ops.aten, base), overload_name or "default", None)
    if given is None:
        return None
    packet = getattr(torch.ops.aten, pure)
    for name in packet.overloads():
        found = getattr(packet, name)
        if not found._schema.is_mutable and _inputs(found._schema) == _inputs(given._schema):
            return pure, name, found
    return None


__all__ = ["ATEN_OPS", "COMPLEX_ATEN_OPS", "ROWWISE_ATEN_OPS", "numbers_to_tensors", "pure_overload"]
