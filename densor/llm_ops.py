"""Python ``torch.library`` registrations for native distributed LLM core operators."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from .runtime import DensorRuntime

_ATEN_LIB: torch.library.Library | None = None
_RUNTIME_REF: DensorRuntime | None = None


class _DensorSDPAFn(torch.autograd.Function):
    """Autograd bridge routing SDPA forward and backward to distributed worker shards."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None,
        dropout_p: float,
        is_causal: bool,
        scale: float | None,
        enable_gqa: bool,
    ) -> torch.Tensor:
        """Execute distributed SDPA forward and save inputs/RNG seeds for backward.

        Args:
            ctx: PyTorch autograd context object.
            query: Query tensor ``[B, H, S, Dh]`` or ``[H, S, Dh]``.
            key: Key tensor.
            value: Value tensor.
            attn_mask: Optional additive or boolean attention mask.
            dropout_p: Attention dropout probability.
            is_causal: Causal masking flag.
            scale: Optional attention scale factor.
            enable_gqa: Whether grouped-query attention is enabled.

        Returns:
            Attention output tensor on ``densor``.
        """
        runtime = _RUNTIME_REF
        assert runtime is not None
        seeds: list[int] | None = None
        if dropout_p > 0.0:
            n_workers = max(1, len(runtime._get_cluster().workers))
            seeds = [random.randint(0, 2**31 - 1) for _ in range(n_workers)]

        out = runtime.run_registered_native_op(
            "aten::scaled_dot_product_attention",
            "default",
            (query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa),
            lambda q, k, v, mask, *_: runtime._handle_sdpa_fwd(
                q,
                k,
                v,
                mask,
                dropout_p,
                is_causal,
                scale,
                enable_gqa,
                seeds=seeds,
            ),
        )
        ctx.save_for_backward(query, key, value, attn_mask if isinstance(attn_mask, torch.Tensor) else None)
        ctx.dropout_p = float(dropout_p)
        ctx.is_causal = bool(is_causal)
        ctx.scale = float(scale) if scale is not None else None
        ctx.enable_gqa = bool(enable_gqa)
        ctx.seeds = seeds
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # type: ignore[override]
        """Execute distributed SDPA backward on worker shards.

        Args:
            ctx: Saved forward autograd context.
            *grad_outputs: Upstream output gradient tuple ``(grad_out,)``.

        Returns:
            Tuple of gradients matching ``forward`` inputs.
        """
        runtime = _RUNTIME_REF
        assert runtime is not None
        grad_out = grad_outputs[0]
        query, key, value, attn_mask = ctx.saved_tensors
        need_q = bool(ctx.needs_input_grad[0])
        need_k = bool(ctx.needs_input_grad[1])
        need_v = bool(ctx.needs_input_grad[2])
        dq, dk, dv = runtime.run_registered_native_op(
            "aten::scaled_dot_product_attention_backward",
            "default",
            (grad_out, query, key, value, attn_mask),
            lambda g, q, k, v, mask: runtime._handle_sdpa_bwd(
                g,
                q,
                k,
                v,
                mask,
                ctx.dropout_p,
                ctx.is_causal,
                ctx.scale,
                ctx.enable_gqa,
                need_q,
                need_k,
                need_v,
                seeds=ctx.seeds,
            ),
        )
        return dq, dk, dv, None, None, None, None, None


class _DensorRMSNormFn(torch.autograd.Function):
    """Autograd bridge routing RMSNorm forward and backward to distributed worker shards."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        input_t: torch.Tensor,
        normalized_shape: tuple[int, ...],
        weight: torch.Tensor | None,
        eps: float | None,
    ) -> torch.Tensor:
        """Execute distributed RMSNorm forward and save ``rstd`` for backward.

        Args:
            ctx: PyTorch autograd context object.
            input_t: Input densor tensor.
            normalized_shape: Normalized trailing shape tuple.
            weight: Optional affine weight tensor.
            eps: Optional epsilon value.

        Returns:
            Normalized output tensor on ``densor``.
        """
        runtime = _RUNTIME_REF
        assert runtime is not None
        out, rstd = runtime.run_registered_native_op(
            "aten::rms_norm",
            "default",
            (input_t, list(normalized_shape), weight, eps),
            lambda x, _shape, w, _eps: runtime._handle_rms_norm_fwd(x, normalized_shape, w, eps, need_rstd=True),
        )
        ctx.norm_shape = normalized_shape
        ctx.save_for_backward(input_t, weight, rstd)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # type: ignore[override]
        """Execute distributed RMSNorm backward across worker shards.

        Args:
            ctx: Saved forward autograd context.
            *grad_outputs: Upstream output gradient tuple ``(grad_out,)``.

        Returns:
            Tuple of gradients matching ``forward`` inputs.
        """
        runtime = _RUNTIME_REF
        assert runtime is not None
        grad_out = grad_outputs[0]
        input_t, weight, rstd = ctx.saved_tensors
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[2])
        gx, gw = runtime.run_registered_native_op(
            "aten::rms_norm_backward",
            "default",
            (grad_out, input_t, list(ctx.norm_shape), weight, rstd),
            lambda g, x, _shape, w, r: runtime._handle_rms_norm_bwd(
                g,
                x,
                r,
                ctx.norm_shape,
                w,
                need_x=need_x,
                need_w=need_w,
            ),
        )
        return gx, None, gw, None


def register_native_llm_ops(runtime: DensorRuntime) -> None:
    """Register ``PrivateUse1`` and ``AutogradPrivateUse1`` LLM core ops in PyTorch.

    Must be called once during backend initialization. The returned
    ``torch.library.Library`` handle is retained at module scope so PyTorch
    never unregisters the kernels.

    Args:
        runtime: Active global :class:`DensorRuntime` instance.
    """
    global _ATEN_LIB, _RUNTIME_REF
    _RUNTIME_REF = runtime
    if _ATEN_LIB is not None:
        return

    lib = torch.library.Library("aten", "IMPL")

    def _sdpa_impl(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale: float | None = None,
        enable_gqa: bool = False,
    ) -> torch.Tensor:
        """Dispatch ``aten::scaled_dot_product_attention`` natively across shards."""
        if torch.is_grad_enabled() and (query.requires_grad or key.requires_grad or value.requires_grad):
            out = _DensorSDPAFn.apply(
                query,
                key,
                value,
                attn_mask,
                float(dropout_p),
                bool(is_causal),
                float(scale) if scale is not None else None,
                bool(enable_gqa),
            )
            assert isinstance(out, torch.Tensor)
            return out
        return runtime.run_registered_native_op(
            "aten::scaled_dot_product_attention",
            "default",
            (query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa),
            lambda q, k, v, mask, *_: runtime._handle_sdpa_fwd(
                q,
                k,
                v,
                mask,
                float(dropout_p),
                bool(is_causal),
                float(scale) if scale is not None else None,
                bool(enable_gqa),
                seeds=None,
            ),
        )

    def _rms_norm_impl(
        input_t: torch.Tensor,
        normalized_shape: Sequence[int],
        weight: torch.Tensor | None = None,
        eps: float | None = None,
    ) -> torch.Tensor:
        """Dispatch ``aten::rms_norm`` natively across worker shards."""
        norm_shape = tuple(int(d) for d in normalized_shape)
        if torch.is_grad_enabled() and (input_t.requires_grad or (weight is not None and weight.requires_grad)):
            out = _DensorRMSNormFn.apply(
                input_t,
                norm_shape,
                weight,
                float(eps) if eps is not None else None,
            )
            assert isinstance(out, torch.Tensor)
            return out
        out, _ = runtime.run_registered_native_op(
            "aten::rms_norm",
            "default",
            (input_t, list(norm_shape), weight, eps),
            lambda x, _shape, w, _eps: runtime._handle_rms_norm_fwd(
                x,
                norm_shape,
                w,
                float(eps) if eps is not None else None,
                need_rstd=False,
            ),
        )
        return out

    def _native_layer_norm_impl(
        input_t: torch.Tensor,
        normalized_shape: Sequence[int],
        weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        eps: float = 1e-5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dispatch ``aten::native_layer_norm`` natively across worker shards."""
        norm_list = [int(d) for d in normalized_shape]

        def _run(x: torch.Tensor, _shape: list[int], w: torch.Tensor | None, b: torch.Tensor | None, _eps: float) -> tuple[bool, Any]:
            """Execute ``native_layer_norm`` on the runtime and report whether handled."""
            res = runtime._handle_native_layer_norm(x, norm_list, w, b, float(eps))
            return (res is not None, res)

        return runtime.run_registered_native_op(
            "aten::native_layer_norm",
            "default",
            (input_t, norm_list, weight, bias, float(eps)),
            _run,
        )

    def _embedding_impl(
        weight: torch.Tensor,
        indices: torch.Tensor,
        padding_idx: int = -1,
        scale_grad_by_freq: bool = False,
        sparse: bool = False,
    ) -> torch.Tensor:
        """Dispatch ``aten::embedding`` natively across vocab shards."""

        def _run(w: torch.Tensor, idx: torch.Tensor, *_rest: Any) -> tuple[bool, Any]:
            """Execute ``embedding`` on the runtime and report whether handled."""
            res = runtime._handle_embedding(
                w,
                idx,
                int(padding_idx),
                bool(scale_grad_by_freq),
                bool(sparse),
            )
            return (res is not None, res)

        return runtime.run_registered_native_op(
            "aten::embedding",
            "default",
            (weight, indices, int(padding_idx), bool(scale_grad_by_freq), bool(sparse)),
            _run,
        )

    def _convolution_overrideable_impl(
        input_t: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        stride: Sequence[int],
        padding: Sequence[int],
        dilation: Sequence[int],
        transposed: bool,
        output_padding: Sequence[int],
        groups: int,
    ) -> torch.Tensor:
        """Dispatch ``aten::convolution_overrideable`` natively across batch shards."""
        stride_l = [int(v) for v in stride]
        padding_l = [int(v) for v in padding]
        dilation_l = [int(v) for v in dilation]
        out_pad_l = [int(v) for v in output_padding]

        def _run(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, *_rest: Any) -> tuple[bool, Any]:
            """Execute convolution forward on the runtime and report whether handled."""
            res = runtime._handle_convolution_fwd(
                x,
                w,
                b,
                stride_l,
                padding_l,
                dilation_l,
                bool(transposed),
                out_pad_l,
                int(groups),
            )
            return (res is not None, res)

        return runtime.run_registered_native_op(
            "aten::convolution",
            "default",
            (
                input_t,
                weight,
                bias,
                stride_l,
                padding_l,
                dilation_l,
                bool(transposed),
                out_pad_l,
                int(groups),
            ),
            _run,
        )

    def _convolution_backward_overrideable_impl(
        grad_output: torch.Tensor,
        input_t: torch.Tensor,
        weight: torch.Tensor,
        stride: Sequence[int],
        padding: Sequence[int],
        dilation: Sequence[int],
        transposed: bool,
        output_padding: Sequence[int],
        groups: int,
        output_mask: Sequence[bool],
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Dispatch ``aten::convolution_backward_overrideable`` natively across batch shards."""
        stride_l = [int(v) for v in stride]
        padding_l = [int(v) for v in padding]
        dilation_l = [int(v) for v in dilation]
        out_pad_l = [int(v) for v in output_padding]
        mask = [bool(m) for m in output_mask]
        bias_sizes: list[int] | None = (
            [int(weight.shape[0] if not transposed else weight.shape[1] * int(groups))]
            if len(mask) >= 3 and mask[2]
            else None
        )

        def _run(g: torch.Tensor, x: torch.Tensor, w: torch.Tensor, *_rest: Any) -> tuple[bool, Any]:
            """Execute convolution backward on the runtime and report whether handled."""
            res = runtime._handle_convolution_bwd(
                g,
                x,
                w,
                bias_sizes,
                stride_l,
                padding_l,
                dilation_l,
                bool(transposed),
                out_pad_l,
                int(groups),
                mask,
            )
            return (res is not None, res)

        return runtime.run_registered_native_op(
            "aten::convolution_backward",
            "default",
            (
                grad_output,
                input_t,
                weight,
                bias_sizes,
                stride_l,
                padding_l,
                dilation_l,
                bool(transposed),
                out_pad_l,
                int(groups),
                mask,
            ),
            _run,
        )

    lib.impl("scaled_dot_product_attention", _sdpa_impl, "AutogradPrivateUse1")
    lib.impl("scaled_dot_product_attention", _sdpa_impl, "PrivateUse1")
    lib.impl("rms_norm", _rms_norm_impl, "AutogradPrivateUse1")
    lib.impl("rms_norm", _rms_norm_impl, "PrivateUse1")
    lib.impl("native_layer_norm", _native_layer_norm_impl, "PrivateUse1")
    lib.impl("embedding", _embedding_impl, "PrivateUse1")
    lib.impl("convolution_overrideable", _convolution_overrideable_impl, "PrivateUse1")
    lib.impl("convolution_backward_overrideable", _convolution_backward_overrideable_impl, "PrivateUse1")

    if hasattr(torch.ops.aten, "_grouped_mm"):

        def _grouped_mm_impl(
            mat_a: torch.Tensor,
            mat_b: torch.Tensor,
            offs: torch.Tensor | None = None,
            bias: torch.Tensor | None = None,
            out_dtype: torch.dtype | None = None,
        ) -> torch.Tensor:
            """Dispatch ``aten::_grouped_mm`` natively across expert-parallel shards."""

            def _run(a: torch.Tensor, b: torch.Tensor, off: torch.Tensor | None, bias_t: torch.Tensor | None, _dtype: torch.dtype | None) -> tuple[bool, Any]:
                """Execute grouped matrix multiplication on the runtime and report whether handled."""
                res = runtime._handle_grouped_mm(a, b, offs=off, bias=bias_t, out_dtype=out_dtype)
                return (res is not None, res)

            return runtime.run_registered_native_op(
                "aten::_grouped_mm",
                "default",
                (mat_a, mat_b, offs, bias, out_dtype),
                _run,
            )

        lib.impl("_grouped_mm", _grouped_mm_impl, "PrivateUse1")

    _ATEN_LIB = lib
