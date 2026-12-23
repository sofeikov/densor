"""Recurrent cells and transformer layers that PyTorch sends to a device as one operation.

PyTorch has these operations only for its own devices, and some of them have no CPU version. Each
function here does the same work with smaller operations on densor tensors. The functions run above
autograd, so the gradients come from the smaller operations.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_COMPOSITE_LIB: torch.library.Library | None = None


def _lstm_cell(
    input_gates: torch.Tensor,
    hidden_gates: torch.Tensor,
    cx: torch.Tensor,
    input_bias: torch.Tensor | None = None,
    hidden_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one step of an LSTM.

    Args:
        input_gates: Product of the input and its weights ``[B, 4 * H]``.
        hidden_gates: Product of the last hidden state and its weights ``[B, 4 * H]``.
        cx: Last cell state ``[B, H]``.
        input_bias: Optional bias of the input gates.
        hidden_bias: Optional bias of the hidden gates.

    Returns:
        New hidden state, new cell state, and an empty workspace.
    """
    gates = input_gates + hidden_gates
    if input_bias is not None and hidden_bias is not None:
        gates = gates + input_bias + hidden_bias
    enter, forget, cell, leave = gates.chunk(4, 1)
    cy = forget.sigmoid() * cx + enter.sigmoid() * cell.tanh()
    return leave.sigmoid() * cy.tanh(), cy, cx.new_empty(0)


def _gru_cell(
    input_gates: torch.Tensor,
    hidden_gates: torch.Tensor,
    hx: torch.Tensor,
    input_bias: torch.Tensor | None = None,
    hidden_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one step of a GRU.

    Args:
        input_gates: Product of the input and its weights ``[B, 3 * H]``.
        hidden_gates: Product of the last hidden state and its weights ``[B, 3 * H]``.
        hx: Last hidden state ``[B, H]``.
        input_bias: Optional bias of the input gates.
        hidden_bias: Optional bias of the hidden gates.

    Returns:
        New hidden state and an empty workspace.
    """
    if input_bias is not None and hidden_bias is not None:
        input_gates, hidden_gates = input_gates + input_bias, hidden_gates + hidden_bias
    reset_x, update_x, new_x = input_gates.chunk(3, 1)
    reset_h, update_h, new_h = hidden_gates.chunk(3, 1)
    update = (update_x + update_h).sigmoid()
    new = (new_x + (reset_x + reset_h).sigmoid() * new_h).tanh()
    return new + update * (hx - new), hx.new_empty(0)


def _multi_head_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    embed_dim: int,
    num_heads: int,
    qkv_weight: torch.Tensor,
    qkv_bias: torch.Tensor | None,
    proj_weight: torch.Tensor,
    proj_bias: torch.Tensor | None,
    mask: torch.Tensor | None = None,
    need_weights: bool = True,
    average_attn_weights: bool = True,
    mask_type: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the operation that ``nn.MultiheadAttention`` uses in evaluation mode.

    Args:
        query: Queries ``[B, L, D]``.
        key: Keys ``[B, S, D]``.
        value: Values ``[B, S, D]``.
        embed_dim: Model width ``D``.
        num_heads: Number of heads.
        qkv_weight: Joined weights of the three input projections ``[3 * D, D]``.
        qkv_bias: Optional joined bias ``[3 * D]``.
        proj_weight: Weight of the output projection.
        proj_bias: Optional bias of the output projection.
        mask: Optional mask. An element that is not zero is ignored.
        need_weights: Whether the result has the attention weights.
        average_attn_weights: Whether the weights are the mean over the heads.
        mask_type: ``0`` for a mask ``[L, S]``, ``1`` for ``[B, S]``, ``2`` for ``[B, H, L, S]``.

    Returns:
        Output ``[B, L, D]``, and the attention weights or ``None``.
    """
    if query is key and key is value:
        parts = F.linear(query, qkv_weight, qkv_bias).chunk(3, -1)
    else:
        biases = (None, None, None) if qkv_bias is None else qkv_bias.chunk(3)
        weights = qkv_weight.chunk(3)
        parts = tuple(F.linear(x, w, b) for x, w, b in zip((query, key, value), weights, biases, strict=True))
    q, k, v = (p.reshape(p.shape[0], p.shape[1], num_heads, embed_dim // num_heads).transpose(1, 2) for p in parts)
    if mask is not None:
        mask = mask.to(torch.bool)
        if mask_type == 1:
            mask = mask[:, None, None, :]
    attention: torch.Tensor | None = None
    if need_weights:
        scores = torch.matmul(q, k.transpose(-2, -1)) * (embed_dim // num_heads) ** -0.5
        attention = (scores if mask is None else scores.masked_fill(mask, float("-inf"))).softmax(-1)
        mixed = torch.matmul(attention, v)
        attention = attention.mean(1) if average_attn_weights else attention
    else:
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=None if mask is None else ~mask)
        if mask is not None:
            # A query without any key gives NaN here on the CPU, and SDPA gives zero.
            mixed = mixed.masked_fill(mask.all(-1, keepdim=True), float("nan"))
    return F.linear(mixed.transpose(1, 2).reshape(query.shape), proj_weight, proj_bias), attention


def _transformer_encoder_layer(
    src: torch.Tensor,
    embed_dim: int,
    num_heads: int,
    qkv_weight: torch.Tensor,
    qkv_bias: torch.Tensor,
    proj_weight: torch.Tensor,
    proj_bias: torch.Tensor,
    use_gelu: bool,
    norm_first: bool,
    eps: float,
    norm_weight_1: torch.Tensor,
    norm_bias_1: torch.Tensor,
    norm_weight_2: torch.Tensor,
    norm_bias_2: torch.Tensor,
    ffn_weight_1: torch.Tensor,
    ffn_bias_1: torch.Tensor,
    ffn_weight_2: torch.Tensor,
    ffn_bias_2: torch.Tensor,
    mask: torch.Tensor | None = None,
    mask_type: int | None = None,
) -> torch.Tensor:
    """Run the operation that ``nn.TransformerEncoderLayer`` uses in evaluation mode.

    Args:
        src: Input ``[B, L, D]``.
        embed_dim: Model width ``D``.
        num_heads: Number of heads.
        qkv_weight: Joined weights of the three input projections.
        qkv_bias: Joined bias of the three input projections.
        proj_weight: Weight of the output projection of the attention.
        proj_bias: Bias of the output projection of the attention.
        use_gelu: Whether the feed-forward part uses GELU. Otherwise it uses ReLU.
        norm_first: Whether each part normalizes its input. Otherwise the result is normalized.
        eps: Number that the layer norms add to the variance.
        norm_weight_1: Weight of the first layer norm.
        norm_bias_1: Bias of the first layer norm.
        norm_weight_2: Weight of the second layer norm.
        norm_bias_2: Bias of the second layer norm.
        ffn_weight_1: Weight of the first feed-forward layer.
        ffn_bias_1: Bias of the first feed-forward layer.
        ffn_weight_2: Weight of the second feed-forward layer.
        ffn_bias_2: Bias of the second feed-forward layer.
        mask: Optional mask, as in :func:`_multi_head_attention`.
        mask_type: Kind of the mask, as in :func:`_multi_head_attention`.

    Returns:
        Output ``[B, L, D]``.
    """

    def _attend(x: torch.Tensor) -> torch.Tensor:
        """Run the attention part."""
        return _multi_head_attention(
            x, x, x, embed_dim, num_heads, qkv_weight, qkv_bias, proj_weight, proj_bias, mask, False, mask_type=mask_type
        )[0]

    def _feed_forward(x: torch.Tensor) -> torch.Tensor:
        """Run the feed-forward part."""
        hidden = F.linear(x, ffn_weight_1, ffn_bias_1)
        return F.linear(F.gelu(hidden) if use_gelu else F.relu(hidden), ffn_weight_2, ffn_bias_2)

    def _norm_1(x: torch.Tensor) -> torch.Tensor:
        """Run the first layer norm."""
        return F.layer_norm(x, (embed_dim,), norm_weight_1, norm_bias_1, eps)

    def _norm_2(x: torch.Tensor) -> torch.Tensor:
        """Run the second layer norm."""
        return F.layer_norm(x, (embed_dim,), norm_weight_2, norm_bias_2, eps)

    if norm_first:
        src = src + _attend(_norm_1(src))
        return src + _feed_forward(_norm_2(src))
    src = _norm_1(src + _attend(src))
    return _norm_2(src + _feed_forward(src))


def _no_nested_tensor(t: torch.Tensor, mask: torch.Tensor) -> bool:
    """Tell ``nn.TransformerEncoder`` to keep a padded batch as one tensor.

    The encoder asks if it can pack the batch into a nested tensor. densor has no nested tensors.

    Args:
        t: Padded batch.
        mask: Mask of the padding.

    Returns:
        ``False``.
    """
    del t, mask
    return False


def register_composite_ops() -> None:
    """Register the functions of this module for densor tensors. Later calls do nothing."""
    global _COMPOSITE_LIB
    if _COMPOSITE_LIB is not None:
        return
    lib = torch.library.Library("aten", "IMPL")
    for name, function in (
        ("_thnn_fused_lstm_cell", _lstm_cell),
        ("_thnn_fused_gru_cell", _gru_cell),
        ("_native_multi_head_attention", _multi_head_attention),
        ("_transformer_encoder_layer_fwd", _transformer_encoder_layer),
        ("_nested_tensor_from_mask_left_aligned", _no_nested_tensor),
    ):
        lib.impl(name, function, "PrivateUse1")
        lib.impl(name, function, "AutogradPrivateUse1")
    _COMPOSITE_LIB = lib


__all__ = ["register_composite_ops"]
