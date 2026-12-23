"""Matrix products of the worker kernels."""

from __future__ import annotations

import torch

from ..enums import Backend
from .metal_ops import metal_product

# A bfloat16 product on MPS with at least this number of rows is faster in float32 blocks. The first
# number is for a weight with contiguous outputs, as in ``Linear``, and the second for other weights.
_MPS_BLOCK_MIN_ROWS: tuple[int, int] = (512, 1024)
# In a narrow product, the conversion takes longer than the faster product saves.
# The second number is for a transposed left matrix, as in the gradient of a weight.
_MPS_BLOCK_MIN_SIDE: tuple[int, int] = (512, 1024)
_MPS_BLOCK_MIN_WEIGHT: int = 1024 * 1024
# The product becomes slow for wider blocks, and the number of outputs limits the memory of a block.
_MPS_BLOCK_ROWS: int = 2048
_MPS_BLOCK_INPUTS: int = 3584
_MPS_BLOCK_OUTPUTS: int = 4096


def _uses_float32_blocks(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Tell if a matrix product is faster in ``float32`` blocks.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        ``True`` for large ``bfloat16`` products on MPS.
    """
    return (
        a.device.type == Backend.MPS
        and b.device.type == Backend.MPS
        and a.dtype == b.dtype == torch.bfloat16
        and a.ndim == b.ndim == 2
        and a.shape[0] >= _MPS_BLOCK_MIN_ROWS[b.stride(0) > b.stride(1)]
        and a.shape[1] == b.shape[0]
        and min(b.shape) >= _MPS_BLOCK_MIN_SIDE[a.stride(0) < a.stride(1)]
        and b.numel() >= _MPS_BLOCK_MIN_WEIGHT
    )


def _product_in_blocks(
    a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor | None, *, beta: float, alpha: float
) -> torch.Tensor:
    """Calculate ``beta * bias + alpha * (a @ b)`` in ``float32`` blocks.

    Args:
        a: Left matrix ``[rows, inputs]``.
        b: Right matrix ``[inputs, outputs]``.
        bias: Optional tensor that broadcasts to ``[rows, outputs]``.
        beta: Factor of the bias.
        alpha: Factor of the product.

    Returns:
        Matrix ``[rows, outputs]`` with the type of ``a``.
    """
    rows, inputs, outputs = a.shape[0], a.shape[1], b.shape[1]
    out = torch.empty(rows, outputs, dtype=a.dtype, device=a.device)
    wide_bias = bias.expand(rows, outputs) if bias is not None and beta != 0 else None
    for left in range(0, outputs, _MPS_BLOCK_OUTPUTS):
        columns = slice(left, left + _MPS_BLOCK_OUTPUTS)
        for top in range(0, rows, _MPS_BLOCK_ROWS):
            lines = slice(top, top + _MPS_BLOCK_ROWS)
            total: torch.Tensor | None = None
            for first in range(0, inputs, _MPS_BLOCK_INPUTS):
                part = slice(first, first + _MPS_BLOCK_INPUTS)
                # The MPS product is faster if each output of the block is contiguous in memory.
                weight = b[part, columns].t().contiguous().float()
                product = torch.mm(a[lines, part].float(), weight.t())
                total = product if total is None else total.add_(product)
                # The next block uses this memory again.
                del weight, product
            assert total is not None
            if alpha != 1:
                total.mul_(alpha)
            if wide_bias is not None:
                total.add_(wide_bias[lines, columns].float(), alpha=beta)
            out[lines, columns] = total.to(out.dtype)
    return out


def matrix_product(
    a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor | None = None, *, beta: float = 1, alpha: float = 1
) -> torch.Tensor:
    """Calculate ``a @ b``, or ``beta * bias + alpha * (a @ b)`` if there is a bias.

    Large ``bfloat16`` products on MPS run in ``float32`` blocks, because a chip without ``bfloat16``
    arithmetic is faster that way. Products of few rows with 16 bits on MPS use a kernel of densor. All
    other products use the kernel of PyTorch.

    Args:
        a: Left matrix.
        b: Right matrix.
        bias: Optional tensor that broadcasts to the result.
        beta: Factor of the bias.
        alpha: Factor of the product. It has no effect without a bias.

    Returns:
        The matrix product.
    """
    few = metal_product(a, b, bias, beta=beta, alpha=alpha)
    if few is not None:
        return few
    if bias is None:
        return _product_in_blocks(a, b, None, beta=1, alpha=1) if _uses_float32_blocks(a, b) else torch.mm(a, b)
    if _uses_float32_blocks(a, b) and bias.device == a.device and bias.dtype == a.dtype:
        return _product_in_blocks(a, b, bias, beta=beta, alpha=alpha)
    return torch.addmm(bias, a, b, beta=beta, alpha=alpha)


__all__ = ["matrix_product"]
