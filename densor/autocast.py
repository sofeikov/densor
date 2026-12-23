"""Rules of ``torch.autocast("densor")``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch.utils._pytree import tree_map

_KEY = "AutocastPrivateUse1"
_DISPATCH_KEY: Any = torch._C._parse_dispatch_key(_KEY)
_AUTOCAST_LIBS: list[torch.library.Library] = []

_LOW_PRECISION_OPS: tuple[str, ...] = (
    "_thnn_fused_gru_cell",
    "_thnn_fused_lstm_cell",
    "addbmm",
    "addmm",
    "addmv",
    "baddbmm",
    "bmm",
    "conv1d",
    "conv1d.padding",
    "conv2d",
    "conv2d.padding",
    "conv3d",
    "conv3d.padding",
    "conv_tbc",
    "conv_transpose1d",
    "conv_transpose2d.input",
    "conv_transpose3d.input",
    "linear",
    "matmul",
    "mm",
    "mv",
    "prelu",
    "scaled_dot_product_attention",
)
"""Matrix products, convolutions, attention, recurrent cells, and ``prelu``. They run in the type of the autocast context."""

_FULL_PRECISION_OPS: tuple[str, ...] = (
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "cosine_embedding_loss",
    "cross_entropy_loss",
    "ctc_loss.IntList",
    "ctc_loss.Tensor",
    "exp",
    "expm1",
    "group_norm",
    "hinge_embedding_loss",
    "huber_loss",
    "kl_div",
    "l1_loss",
    "layer_norm",
    "log",
    "log_softmax.int",
    "margin_ranking_loss",
    "mse_loss",
    "multi_margin_loss",
    "multilabel_margin_loss",
    "nll_loss",
    "nll_loss2d",
    "poisson_nll_loss",
    "pow.Scalar",
    "pow.Tensor_Scalar",
    "pow.Tensor_Tensor",
    "reciprocal",
    "rsqrt",
    "smooth_l1_loss",
    "soft_margin_loss",
    "softmax.int",
    "softplus",
    "triplet_margin_loss",
)
"""Losses and other operations that lose too much precision in a 16-bit type. They run in ``float32``."""


def _with_cast(op: Callable[..., Any], low_precision: bool) -> Callable[..., Any]:
    """Build the autocast version of an operation.

    Args:
        op: Operation.
        low_precision: Whether the operands get the type of the context. Otherwise they get ``float32``.

    Returns:
        Function that casts the operands and runs ``op``.
    """

    def _run(*args: Any, **kwargs: Any) -> Any:
        """Cast the floating-point operands and run the operation."""
        dtype = torch.get_autocast_dtype("densor") if low_precision else torch.float32

        def _cast(value: Any) -> Any:
            """Cast one operand. As on the other devices, ``float64`` stays."""
            if isinstance(value, torch.Tensor) and value.is_floating_point() and value.dtype != torch.float64:
                return value.to(dtype)
            return value

        keys = torch._C.DispatchKeySet(_DISPATCH_KEY)
        with torch._C._ExcludeDispatchKeyGuard(keys):
            return op(*tree_map(_cast, args), **tree_map(_cast, kwargs))

    return _run


def register_autocast_rules() -> None:
    """Register the rules for densor tensors. Later calls do nothing."""
    if _AUTOCAST_LIBS:
        return
    if not torch._C._dispatch_has_backend_fallback(_DISPATCH_KEY):
        # The operations without a rule go on to the next step of the dispatcher.
        rest = torch.library.Library("_", "IMPL")
        rest.fallback(torch.library.fallthrough_kernel, _KEY)
        _AUTOCAST_LIBS.append(rest)
    lib = torch.library.Library("aten", "IMPL")
    for names, low_precision in ((_LOW_PRECISION_OPS, True), (_FULL_PRECISION_OPS, False)):
        for name in names:
            base, _, overload = name.partition(".")
            op = getattr(getattr(torch.ops.aten, base), overload or "default")
            lib.impl(name, _with_cast(op, low_precision), _KEY)
    _AUTOCAST_LIBS.append(lib)


__all__ = ["register_autocast_rules"]
