"""Densor-native quantized checkpoint modules and metadata preparation helpers."""

from __future__ import annotations

import importlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import torch
import torch.nn.functional as F

from .enums import Backend, QuantMethod
from .logging_utils import get_logger
from .protocol import FP8_DTYPES

logger = get_logger(__name__)

# Standard bitsandbytes 4-bit codebooks (NF4 and signed FP4).
_NF4_QUANT_MAP: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

_FP4_QUANT_MAP: tuple[float, ...] = (
    0.0,
    0.005208333333333333,
    0.6666666666666666,
    1.0,
    0.3333333333333333,
    0.5,
    0.16666666666666666,
    0.25,
    0.0,
    -0.005208333333333333,
    -0.6666666666666666,
    -1.0,
    -0.3333333333333333,
    -0.5,
    -0.16666666666666666,
    -0.25,
)

_AWQ_GEMM_ORDER: tuple[int, ...] = (0, 2, 4, 6, 1, 3, 5, 7)

_QUANT_METHOD_ALIASES: dict[str, QuantMethod] = {
    "fp8": QuantMethod.FP8,
    "finegrained_fp8": QuantMethod.FP8,
    "fbgemm_fp8": QuantMethod.FBGEMM_FP8,
    "compressed-tensors": QuantMethod.COMPRESSED_TENSORS,
    "compressed_tensors": QuantMethod.COMPRESSED_TENSORS,
    "bitsandbytes": QuantMethod.BITS_AND_BYTES,
    "bitsandbytes_4bit": QuantMethod.BITS_AND_BYTES,
    "bitsandbytes_8bit": QuantMethod.BITS_AND_BYTES,
    "bnb": QuantMethod.BITS_AND_BYTES,
    "gptq": QuantMethod.GPTQ,
    "gptq_marlin": QuantMethod.GPTQ,
    "awq": QuantMethod.AWQ,
    "awq_marlin": QuantMethod.AWQ,
}

_SCALE_KEY_SUFFIXES: tuple[str, ...] = (
    ".weight_scale_inv",
    ".weight_scale",
    ".activation_scale",
    ".input_scale",
    ".scales",
    ".SCB",
    ".weight_absmax",
    ".weight_quant_map",
    ".weight_nested_absmax",
    ".weight_nested_quant_map",
    ".weight_quant_state",
    ".absmax",
    ".quant_map",
    ".nested_absmax",
    ".nested_quant_map",
)


@dataclass(frozen=True)
class QuantSpec:
    """Normalized quantization configuration extracted from kwargs or model config."""

    method: QuantMethod
    raw_config: dict[str, Any] = field(default_factory=dict)
    bits: int = 4
    group_size: int = 128
    block_size: tuple[int, int] | None = None
    quant_type: str = "nf4"
    double_quant: bool = False
    checkpoint_format: str = "gptq"
    version: str = "gemm"
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    compute_dtype: torch.dtype | None = None
    modules_to_not_convert: tuple[str, ...] = ()
    modules_to_convert: tuple[str, ...] = ()


@dataclass
class QuantPrepResult:
    """Metadata produced when preparing a meta-device model for quantized loading."""

    key_remaps: dict[str, str] = field(default_factory=dict)
    keep_dtype_keys: set[str] = field(default_factory=set)
    on_the_fly_modules: dict[str, QuantSpec] = field(default_factory=dict)
    replaced_modules: list[str] = field(default_factory=list)


def _quant_config_to_dict(raw: Any) -> dict[str, Any]:
    """Convert a HuggingFace ``QuantizationConfigMixin`` object or mapping to a dict.

    Args:
        raw: Config object or mapping.

    Returns:
        Plain Python dictionary representation.
    """
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    to_dict = getattr(raw, "to_dict", None)
    if callable(to_dict):
        converted = to_dict()
        if isinstance(converted, Mapping):
            return {str(k): v for k, v in converted.items()}
    return {k: v for k, v in vars(raw).items() if not k.startswith("_")}


def _quant_method(cfg_dict: Mapping[str, Any]) -> str:
    """Return the name of a quantized format.

    Args:
        cfg_dict: Quantization config. ``quant_method`` can be a text or a member of an enum of ``transformers``.

    Returns:
        Name in lower case, or an empty text if there is none.
    """
    raw = cfg_dict.get("quant_method")
    return str(getattr(raw, "value", raw) or "").strip().lower()


def _parse_compute_dtype(raw: Any) -> torch.dtype | None:
    """Parse an optional bitsandbytes compute dtype value.

    Args:
        raw: ``torch.dtype``, string name, or ``None``.

    Returns:
        Normalized ``torch.dtype`` or ``None``.
    """
    if raw is None:
        return None
    if isinstance(raw, torch.dtype):
        return raw
    if isinstance(raw, str):
        name = raw.replace("torch.", "").strip().lower()
        return getattr(torch, name, None)
    return None


def resolve_dequantizer(config: Any, kwargs: Mapping[str, Any]) -> Any | None:
    """Return the quantizer of ``transformers`` for a format that it can expand while it loads.

    Densor has its own layers for some formats. For another format, the steps of ``transformers`` can give
    plain weights. *Example:* a checkpoint with ``quant_method="mxfp4"`` has a tensor with blocks of 4 bits
    and a tensor with scales. One step makes the plain weight from both.

    Args:
        config: Model configuration object (may expose ``quantization_config``).
        kwargs: ``from_pretrained`` keyword arguments.

    Returns:
        Quantizer, or ``None`` if densor knows the format, if ``transformers`` cannot expand it, or if the caller
        asks for another format than the one of the checkpoint.
    """
    stored = getattr(config, "quantization_config", None)
    if stored is None or kwargs.get("load_in_4bit") or kwargs.get("load_in_8bit"):
        return None
    cfg_dict = _quant_config_to_dict(stored)
    method = _quant_method(cfg_dict)
    asked = kwargs.get("quantization_config")
    if asked is not None and _quant_method(_quant_config_to_dict(asked)) != method:
        return None
    if not method or method in _QUANT_METHOD_ALIASES:
        return None
    try:
        auto: Any = importlib.import_module("transformers.quantizers.auto")
        found = auto.AutoQuantizationConfig.from_dict({**cfg_dict, "dequantize": True})
        quantizer = auto.AutoHfQuantizer.from_config(found, pre_quantized=True)
        steps = getattr(quantizer, "get_load_operations", dict)()
    except (ImportError, AttributeError, TypeError, ValueError):
        return None
    return quantizer if getattr(found, "dequantize", False) and "dequantize" in steps else None


def resolve_quant_spec(config: Any, kwargs: Mapping[str, Any]) -> QuantSpec | None:
    """Resolve and validate quantization options from ``kwargs`` and ``config``.

    Args:
        config: Model configuration object (may expose ``quantization_config``).
        kwargs: ``from_pretrained`` keyword arguments.

    Returns:
        Normalized :class:`QuantSpec`, or ``None`` for unquantized checkpoints.

    Raises:
        ValueError: If ``load_in_4bit`` and ``load_in_8bit`` conflict or if
            ``quant_method`` is unsupported.
    """
    load_in_4bit = bool(kwargs.get("load_in_4bit", False))
    load_in_8bit = bool(kwargs.get("load_in_8bit", False))
    if load_in_4bit and load_in_8bit:
        raise ValueError("Cannot specify both load_in_4bit=True and load_in_8bit=True")

    raw_cfg = kwargs.get("quantization_config")
    if raw_cfg is None and config is not None:
        raw_cfg = getattr(config, "quantization_config", None)

    if raw_cfg is None and not load_in_4bit and not load_in_8bit:
        return None

    cfg_dict = _quant_config_to_dict(raw_cfg) if raw_cfg is not None else {}
    cfg_4bit = bool(cfg_dict.get("load_in_4bit", False)) or load_in_4bit
    cfg_8bit = bool(cfg_dict.get("load_in_8bit", False)) or load_in_8bit
    if cfg_4bit and cfg_8bit:
        raise ValueError("Conflicting quantization_config: both load_in_4bit and load_in_8bit are True")

    raw_method = cfg_dict.get("quant_method")
    if raw_method is None:
        if cfg_4bit or cfg_8bit:
            method = QuantMethod.BITS_AND_BYTES
        else:
            raise ValueError(f"quantization_config is missing quant_method: {cfg_dict!r}")
    else:
        method_key = _quant_method(cfg_dict)
        if method_key not in _QUANT_METHOD_ALIASES:
            supported = ", ".join(sorted({m.value for m in QuantMethod}))
            raise ValueError(
                f"Unsupported quant_method {raw_method!r} for densor direct loading; "
                f"supported methods: {supported}"
            )
        method = _QUANT_METHOD_ALIASES[method_key]

    raw_block = cfg_dict.get("weight_block_size") or cfg_dict.get("block_size")
    block_size: tuple[int, int] | None = None
    if isinstance(raw_block, (list, tuple)) and len(raw_block) == 2:
        block_size = (int(raw_block[0]), int(raw_block[1]))

    bits = int(cfg_dict.get("bits", 8 if cfg_8bit else 4))
    if method == QuantMethod.BITS_AND_BYTES and not cfg_4bit and not cfg_8bit:
        cfg_4bit = bits == 4
        cfg_8bit = bits == 8

    group_size = int(cfg_dict.get("group_size", cfg_dict.get("q_group_size", 128)))
    quant_type = str(cfg_dict.get("bnb_4bit_quant_type", cfg_dict.get("quant_type", "nf4"))).lower()
    double_quant = bool(cfg_dict.get("bnb_4bit_use_double_quant", cfg_dict.get("double_quant", False)))
    ckpt_format = str(cfg_dict.get("checkpoint_format", "gptq")).lower()
    version = str(cfg_dict.get("version", "gemm")).lower()
    compute_dtype = _parse_compute_dtype(cfg_dict.get("bnb_4bit_compute_dtype"))

    raw_skip = cfg_dict.get("modules_to_not_convert") or cfg_dict.get("ignore") or ()
    modules_to_not_convert = tuple(str(x) for x in raw_skip if x) if isinstance(raw_skip, (list, tuple, set)) else ()
    raw_conv = cfg_dict.get("modules_to_convert") or ()
    modules_to_convert = tuple(str(x) for x in raw_conv if x) if isinstance(raw_conv, (list, tuple, set)) else ()

    return QuantSpec(
        method=method,
        raw_config=cfg_dict,
        bits=bits,
        group_size=group_size,
        block_size=block_size,
        quant_type=quant_type,
        double_quant=double_quant,
        checkpoint_format=ckpt_format,
        version=version,
        load_in_4bit=cfg_4bit,
        load_in_8bit=cfg_8bit,
        compute_dtype=compute_dtype,
        modules_to_not_convert=modules_to_not_convert,
        modules_to_convert=modules_to_convert,
    )


def _select_compute_dtype(x: torch.Tensor, preferred: torch.dtype | None = None) -> torch.dtype:
    """Choose a floating compute dtype compatible with matmul across CPU/CUDA/MPS.

    Args:
        x: Input activation tensor.
        preferred: Optional explicit compute dtype.

    Returns:
        Floating-point compute dtype.
    """
    if preferred is not None and preferred.is_floating_point and preferred not in FP8_DTYPES:
        return preferred
    if x.dtype in (torch.float16, torch.bfloat16, torch.float32):
        return x.dtype
    return torch.float32


def _dequantize_fp8_tensor(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    compute_dtype: torch.dtype,
    block_size: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Dequantize a scalar-, per-channel-, or block-scaled FP8 weight tensor.

    Args:
        weight: 2-D FP8 weight tensor ``[out_features, in_features]``.
        scale: Scalar, per-row, or 2-D block scale tensor.
        compute_dtype: Target floating-point dtype for matmul.
        block_size: Optional ``(block_n, block_k)`` block dimensions.

    Returns:
        Dequantized 2-D tensor of shape ``weight.shape`` and dtype ``compute_dtype``.
    """
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    w = weight.to(dtype=compute_dtype)
    s = scale.to(dtype=compute_dtype)
    if s.numel() == 1:
        return w * s.reshape(())
    if s.ndim == 1 and s.shape[0] == out_features:
        return w * s.unsqueeze(1)
    if s.ndim == 2:
        sn, sk = int(s.shape[0]), int(s.shape[1])
        if sn == out_features and sk == 1:
            return w * s
        if sn == 1 and sk == in_features:
            return w * s
        if block_size is not None:
            bn, bk = int(block_size[0]), int(block_size[1])
        else:
            bn = math.ceil(out_features / sn)
            bk = math.ceil(in_features / sk)
        expanded = s.unsqueeze(1).unsqueeze(3).expand(sn, bn, sk, bk).reshape(sn * bn, sk * bk)
        if expanded.shape[0] != out_features or expanded.shape[1] != in_features:
            expanded = expanded[:out_features, :in_features]
        return w * expanded
    return w * s


class DensorFP8Linear(torch.nn.Module):
    """Densor-native FP8 linear supporting per-tensor, per-channel, and 2-D block scales."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        scale_name: str = "weight_scale_inv",
        scale_shape: tuple[int, ...] = (),
        scale_dtype: torch.dtype = torch.float32,
        weight_dtype: torch.dtype = torch.float8_e4m3fn,
        block_size: tuple[int, int] | None = None,
        has_activation_scale: bool = False,
        device: torch.device | str | None = None,
    ) -> None:
        """Initialize an FP8 linear module on ``device``.

        Args:
            in_features: Input hidden dimension.
            out_features: Output hidden dimension.
            bias: Register a bias parameter when ``True``.
            scale_name: Checkpoint scale parameter name (``weight_scale_inv`` or ``weight_scale``).
            scale_shape: Shape of the scale tensor.
            scale_dtype: Dtype of the scale tensor.
            weight_dtype: FP8 storage dtype.
            block_size: Optional ``(block_n, block_k)`` tuple for block-wise scaling.
            has_activation_scale: Register static ``activation_scale`` parameter when ``True``.
            device: Initial device (typically ``meta`` before direct loading).
        """
        super().__init__()
        self.in_features: int = int(in_features)
        self.out_features: int = int(out_features)
        self.scale_name: str = scale_name
        self.block_size: tuple[int, int] | None = block_size
        self.weight: torch.nn.Parameter = torch.nn.Parameter(
            torch.empty((self.out_features, self.in_features), dtype=weight_dtype, device=device),
            requires_grad=False,
        )
        scale_param = torch.nn.Parameter(
            torch.empty(tuple(scale_shape), dtype=scale_dtype, device=device),
            requires_grad=False,
        )
        self.register_parameter(scale_name, scale_param)
        if has_activation_scale:
            self.activation_scale: torch.nn.Parameter | None = torch.nn.Parameter(
                torch.empty((), dtype=torch.float32, device=device),
                requires_grad=False,
            )
        else:
            self.register_parameter("activation_scale", None)
        if bias:
            self.bias: torch.nn.Parameter | None = torch.nn.Parameter(
                torch.empty((self.out_features,), dtype=torch.float32, device=device),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

    def _get_scale_param(self) -> torch.Tensor:
        """Return the registered weight scale parameter.

        Returns:
            Scale tensor (``weight_scale_inv`` or ``weight_scale``).
        """
        return getattr(self, self.scale_name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Dequantize FP8 weight natively and execute linear projection.

        Args:
            x: Input tensor of shape ``(..., in_features)``.

        Returns:
            Projected tensor of shape ``(..., out_features)``.
        """
        compute_dtype = _select_compute_dtype(x)
        scale = self._get_scale_param()
        w = _dequantize_fp8_tensor(
            self.weight,
            scale,
            compute_dtype=compute_dtype,
            block_size=self.block_size,
        )
        bias = self.bias.to(dtype=compute_dtype) if self.bias is not None else None
        inp = x.to(dtype=compute_dtype) if x.dtype != compute_dtype else x
        return F.linear(inp, w, bias)


class DensorFP8Embedding(torch.nn.Module):
    """Densor-native FP8 embedding table supporting per-row, block, and scalar scales."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        scale_name: str = "weight_scale_inv",
        scale_shape: tuple[int, ...] = (),
        scale_dtype: torch.dtype = torch.float32,
        weight_dtype: torch.dtype = torch.float8_e4m3fn,
        block_size: tuple[int, int] | None = None,
        padding_idx: int | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        """Initialize an FP8 embedding module.

        Args:
            num_embeddings: Vocabulary size.
            embedding_dim: Embedding vector dimension.
            scale_name: Scale parameter name in the checkpoint.
            scale_shape: Scale tensor shape.
            scale_dtype: Scale tensor dtype.
            weight_dtype: FP8 weight dtype.
            block_size: Optional ``(block_n, block_k)`` block size.
            padding_idx: Optional padding index forwarded to ``F.embedding``.
            device: Initial device.
        """
        super().__init__()
        self.num_embeddings: int = int(num_embeddings)
        self.embedding_dim: int = int(embedding_dim)
        self.scale_name: str = scale_name
        self.block_size: tuple[int, int] | None = block_size
        self.padding_idx: int | None = padding_idx
        self.weight: torch.nn.Parameter = torch.nn.Parameter(
            torch.empty((self.num_embeddings, self.embedding_dim), dtype=weight_dtype, device=device),
            requires_grad=False,
        )
        scale_param = torch.nn.Parameter(
            torch.empty(tuple(scale_shape), dtype=scale_dtype, device=device),
            requires_grad=False,
        )
        self.register_parameter(scale_name, scale_param)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Gather FP8 embedding rows and multiply by their corresponding scales.

        Args:
            input_ids: Integer token ID tensor.

        Returns:
            Dequantized embedding tensor of shape ``(*input_ids.shape, embedding_dim)``.
        """
        scale: torch.Tensor = getattr(self, self.scale_name)
        compute_dtype = scale.dtype if scale.dtype.is_floating_point and scale.dtype not in FP8_DTYPES else torch.float32
        rows = F.embedding(input_ids, self.weight, padding_idx=self.padding_idx).to(dtype=compute_dtype)
        s = scale.to(dtype=compute_dtype)
        if s.numel() == 1:
            return rows * s.reshape(())
        if s.ndim == 1 and s.shape[0] == self.num_embeddings:
            row_s = F.embedding(input_ids, s.unsqueeze(1))
            return rows * row_s
        if s.ndim == 2:
            sn, sk = int(s.shape[0]), int(s.shape[1])
            if sn == self.num_embeddings and sk == 1:
                return rows * F.embedding(input_ids, s)
            bn = int(self.block_size[0]) if self.block_size is not None else math.ceil(self.num_embeddings / sn)
            bk = int(self.block_size[1]) if self.block_size is not None else math.ceil(self.embedding_dim / sk)
            row_block_ids = torch.div(input_ids, bn, rounding_mode="floor")
            row_s = F.embedding(row_block_ids, s)
            if bk > 1:
                row_s = row_s.unsqueeze(-1).expand(*row_s.shape, bk).reshape(*input_ids.shape, sk * bk)
                row_s = row_s[..., : self.embedding_dim]
            return rows * row_s
        return rows * s


def quantize_linear_to_fp8(
    weight_cpu: torch.Tensor,
    *,
    block_size: tuple[int, int] | None = None,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a full-precision 2-D CPU weight tensor to FP8 with scalar or block scales.

    Args:
        weight_cpu: 2-D floating-point weight tensor on CPU.
        block_size: Optional ``(block_n, block_k)`` block dimensions.
        fp8_dtype: Target FP8 dtype (defaults to ``torch.float8_e4m3fn``).

    Returns:
        Tuple of ``(fp8_weight, float32_scale_inv)``.
    """
    w = weight_cpu.detach().to(Backend.CPU, dtype=torch.float32)
    fmax = float(torch.finfo(fp8_dtype).max)
    if block_size is None:
        amax = float(w.abs().amax().item()) if w.numel() > 0 else 0.0
        scale = torch.tensor(max(amax / fmax, 1e-12), dtype=torch.float32)
        q = (w / scale).clamp(-fmax, fmax).to(fp8_dtype)
        return q, scale
    bn, bk = int(block_size[0]), int(block_size[1])
    out_f, in_f = int(w.shape[0]), int(w.shape[1])
    sn = math.ceil(out_f / bn)
    sk = math.ceil(in_f / bk)
    pad_n = sn * bn - out_f
    pad_k = sk * bk - in_f
    w_pad = F.pad(w, (0, pad_k, 0, pad_n)) if (pad_n or pad_k) else w
    blocks = w_pad.reshape(sn, bn, sk, bk)
    scales = (blocks.abs().amax(dim=(1, 3)) / fmax).clamp_min(1e-12)
    q_blocks = (blocks / scales.unsqueeze(1).unsqueeze(3)).clamp(-fmax, fmax).to(fp8_dtype)
    q = q_blocks.reshape(sn * bn, sk * bk)[:out_f, :in_f].contiguous()
    return q, scales.contiguous()


class DensorBNB8bitLinear(torch.nn.Module):
    """Densor-native bitsandbytes LLM.int8 linear layer (``int8`` weight + ``SCB`` row scales)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        device: torch.device | str | None = None,
    ) -> None:
        """Initialize an 8-bit bitsandbytes linear layer.

        Args:
            in_features: Input hidden dimension.
            out_features: Output hidden dimension.
            bias: Register a bias parameter when ``True``.
            device: Initial device.
        """
        super().__init__()
        self.in_features: int = int(in_features)
        self.out_features: int = int(out_features)
        self.weight: torch.nn.Parameter = torch.nn.Parameter(
            torch.empty((self.out_features, self.in_features), dtype=torch.int8, device=device),
            requires_grad=False,
        )
        self.SCB: torch.nn.Parameter = torch.nn.Parameter(
            torch.empty((self.out_features,), dtype=torch.float32, device=device),
            requires_grad=False,
        )
        if bias:
            self.bias: torch.nn.Parameter | None = torch.nn.Parameter(
                torch.empty((self.out_features,), dtype=torch.float32, device=device),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Dequantize int8 rows using ``SCB / 127`` and run linear projection.

        Args:
            x: Input tensor of shape ``(..., in_features)``.

        Returns:
            Projected tensor of shape ``(..., out_features)``.
        """
        compute_dtype = _select_compute_dtype(x)
        scale = (self.SCB.to(dtype=compute_dtype) / 127.0).unsqueeze(1)
        w = self.weight.to(dtype=compute_dtype) * scale
        bias = self.bias.to(dtype=compute_dtype) if self.bias is not None else None
        inp = x.to(dtype=compute_dtype) if x.dtype != compute_dtype else x
        return F.linear(inp, w, bias)


def quantize_linear_to_bnb8(weight_cpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D CPU floating weight tensor into bitsandbytes ``(int8_weight, SCB)``.

    Args:
        weight_cpu: 2-D floating-point weight tensor on CPU.

    Returns:
        Tuple of ``(int8_weight, float32_scb)``.
    """
    w = weight_cpu.detach().to(Backend.CPU, dtype=torch.float32)
    scb = w.abs().amax(dim=1).clamp_min(1e-12)
    q = torch.round(w * (127.0 / scb.unsqueeze(1))).clamp(-127.0, 127.0).to(torch.int8)
    return q.contiguous(), scb.contiguous()


class DensorBNB4bitLinear(torch.nn.Module):
    """Densor-native bitsandbytes 4-bit linear layer (NF4/FP4, optional double quant)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        quant_type: str = "nf4",
        blocksize: int = 64,
        double_quant: bool = False,
        compute_dtype: torch.dtype | None = None,
        weight_shape: tuple[int, ...] | None = None,
        absmax_shape: tuple[int, ...] | None = None,
        nested_absmax_shape: tuple[int, ...] | None = None,
        quant_state_len: int | None = None,
        nested_blocksize: int = 256,
        nested_offset: float = 0.0,
        device: torch.device | str | None = None,
    ) -> None:
        """Initialize a 4-bit bitsandbytes linear layer.

        Args:
            in_features: Input hidden dimension.
            out_features: Output hidden dimension.
            bias: Register a bias parameter when ``True``.
            quant_type: ``"nf4"`` or ``"fp4"``.
            blocksize: Number of elements per absmax scaling block.
            double_quant: Enable nested quantization of ``weight_absmax``.
            compute_dtype: Optional preferred compute dtype.
            weight_shape: Packed ``uint8`` tensor shape (defaults to ``(out*in // 2, 1)``).
            absmax_shape: Shape of ``weight_absmax``.
            nested_absmax_shape: Optional shape of ``weight_nested_absmax``.
            quant_state_len: Optional byte length of serialized ``weight_quant_state`` JSON.
            nested_blocksize: Block size for nested absmax quantization.
            nested_offset: Additive offset for double quantization.
            device: Initial device.
        """
        super().__init__()
        self.in_features: int = int(in_features)
        self.out_features: int = int(out_features)
        self.quant_type: str = quant_type.lower()
        self.blocksize: int = int(blocksize)
        self.double_quant: bool = bool(double_quant)
        self.compute_dtype: torch.dtype | None = compute_dtype
        self.nested_blocksize: int = int(nested_blocksize)
        self.nested_offset: float = float(nested_offset)

        numel = self.in_features * self.out_features
        packed_shape = weight_shape if weight_shape is not None else ((numel + 1) // 2, 1)
        am_shape = absmax_shape if absmax_shape is not None else (math.ceil(numel / self.blocksize),)
        am_dtype = torch.uint8 if self.double_quant else torch.float32

        self.weight: torch.nn.Parameter = torch.nn.Parameter(
            torch.empty(packed_shape, dtype=torch.uint8, device=device),
            requires_grad=False,
        )
        self.weight_absmax: torch.nn.Parameter = torch.nn.Parameter(
            torch.empty(am_shape, dtype=am_dtype, device=device),
            requires_grad=False,
        )
        self.weight_quant_map: torch.nn.Parameter = torch.nn.Parameter(
            torch.empty((16,), dtype=torch.float32, device=device),
            requires_grad=False,
        )
        if self.double_quant or nested_absmax_shape is not None:
            nam_shape = (
                nested_absmax_shape
                if nested_absmax_shape is not None
                else (math.ceil(int(am_shape[0]) / self.nested_blocksize),)
            )
            self.weight_nested_absmax: torch.nn.Parameter | None = torch.nn.Parameter(
                torch.empty(nam_shape, dtype=torch.float32, device=device),
                requires_grad=False,
            )
            self.weight_nested_quant_map: torch.nn.Parameter | None = torch.nn.Parameter(
                torch.empty((256,), dtype=torch.float32, device=device),
                requires_grad=False,
            )
        else:
            self.register_parameter("weight_nested_absmax", None)
            self.register_parameter("weight_nested_quant_map", None)

        if quant_state_len is not None and quant_state_len > 0:
            self.register_buffer(
                "weight_quant_state",
                torch.empty((int(quant_state_len),), dtype=torch.uint8, device=device),
                persistent=True,
            )
        else:
            self.register_buffer("weight_quant_state", None, persistent=True)

        if bias:
            self.bias: torch.nn.Parameter | None = torch.nn.Parameter(
                torch.empty((self.out_features,), dtype=torch.float32, device=device),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

    def apply_quant_state(self) -> None:
        """Parse loaded ``weight_quant_state`` UTF-8 JSON bytes into module attributes."""
        qstate: torch.Tensor | None = getattr(self, "weight_quant_state", None)
        if qstate is None or qstate.device.type == Backend.META or qstate.numel() == 0:
            return
        raw_bytes = qstate.detach().to(Backend.CPU).contiguous().view(torch.uint8).numpy().tobytes()
        try:
            data = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.debug("Skipping non-JSON bitsandbytes quant_state: %s", exc)
            return
        if not isinstance(data, dict):
            return
        if "blocksize" in data:
            self.blocksize = int(data["blocksize"])
        if "quant_type" in data:
            self.quant_type = str(data["quant_type"]).lower()
        if "shape" in data and isinstance(data["shape"], list) and len(data["shape"]) == 2:
            self.out_features = int(data["shape"][0])
            self.in_features = int(data["shape"][1])
        if "nested_blocksize" in data:
            self.nested_blocksize = int(data["nested_blocksize"])
        if "nested_offset" in data:
            self.nested_offset = float(data["nested_offset"])
        if data.get("nested_absmax") or "nested_offset" in data:
            self.double_quant = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Unpack 4-bit nibbles, apply NF4/FP4 codebook and absmax scales, and project.

        Args:
            x: Input tensor of shape ``(..., in_features)``.

        Returns:
            Projected tensor of shape ``(..., out_features)``.
        """
        compute_dtype = _select_compute_dtype(x, preferred=self.compute_dtype)
        numel = self.out_features * self.in_features
        packed = self.weight.reshape(-1)
        high = torch.div(packed, 16, rounding_mode="floor").to(torch.long)
        low = torch.bitwise_and(packed, 0x0F).to(torch.long)
        indices = torch.stack((high, low), dim=1).reshape(-1)[:numel]

        qmap = self.weight_quant_map.to(dtype=torch.float32)
        unscaled = F.embedding(indices, qmap.unsqueeze(1)).reshape(-1)

        absmax = self.weight_absmax.reshape(-1)
        if self.double_quant and self.weight_nested_absmax is not None and self.weight_nested_quant_map is not None:
            nam_map = self.weight_nested_quant_map.to(dtype=torch.float32)
            am_vals = F.embedding(absmax.to(torch.long), nam_map.unsqueeze(1)).reshape(-1)
            n_am = self.weight_nested_absmax.to(dtype=torch.float32).reshape(-1)
            n_blocks = int(n_am.shape[0])
            n_scales = n_am.unsqueeze(1).expand(n_blocks, self.nested_blocksize).reshape(-1)[: absmax.numel()]
            absmax_f32 = am_vals * n_scales + self.nested_offset
        else:
            absmax_f32 = absmax.to(dtype=torch.float32)

        num_blocks = int(absmax_f32.shape[0])
        scales = absmax_f32.unsqueeze(1).expand(num_blocks, self.blocksize).reshape(-1)[:numel]
        w = (unscaled * scales).reshape(self.out_features, self.in_features).to(dtype=compute_dtype)
        bias = self.bias.to(dtype=compute_dtype) if self.bias is not None else None
        inp = x.to(dtype=compute_dtype) if x.dtype != compute_dtype else x
        return F.linear(inp, w, bias)


def quantize_linear_to_bnb4(
    weight_cpu: torch.Tensor,
    *,
    quant_type: str = "nf4",
    blocksize: int = 64,
    double_quant: bool = False,
    nested_blocksize: int = 256,
) -> dict[str, torch.Tensor]:
    """Quantize a 2-D CPU floating weight tensor to bitsandbytes 4-bit NF4/FP4 format.

    Args:
        weight_cpu: 2-D floating-point weight tensor on CPU.
        quant_type: ``"nf4"`` or ``"fp4"``.
        blocksize: Block size for absmax scaling.
        double_quant: Apply nested 8-bit quantization to ``absmax`` when ``True``.
        nested_blocksize: Block size for nested absmax quantization.

    Returns:
        Dictionary containing ``weight``, ``weight_absmax``, ``weight_quant_map``,
        optional ``weight_nested_absmax`` / ``weight_nested_quant_map``, and
        ``weight_quant_state``.
    """
    w = weight_cpu.detach().to(Backend.CPU, dtype=torch.float32).reshape(-1)
    qtype = quant_type.lower()
    codebook = torch.tensor(_FP4_QUANT_MAP if qtype == "fp4" else _NF4_QUANT_MAP, dtype=torch.float32)
    numel = int(w.numel())
    n_blocks = math.ceil(numel / blocksize)
    padded_len = n_blocks * blocksize
    w_pad = F.pad(w, (0, padded_len - numel)) if padded_len > numel else w
    blocks = w_pad.reshape(n_blocks, blocksize)
    absmax = blocks.abs().amax(dim=1).clamp_min(1e-12)
    norm = (blocks / absmax.unsqueeze(1)).reshape(-1)[:numel]
    dists = (norm.unsqueeze(1) - codebook.unsqueeze(0)).abs()
    idx = dists.argmin(dim=1).to(torch.uint8)
    if numel % 2 == 1:
        idx = F.pad(idx, (0, 1))
    packed = ((idx[0::2] << 4) | idx[1::2]).reshape(-1, 1).contiguous()

    out: dict[str, torch.Tensor] = {
        "weight": packed,
        "weight_quant_map": codebook.contiguous(),
    }
    state_meta: dict[str, Any] = {
        "quant_type": qtype,
        "blocksize": int(blocksize),
        "shape": [int(weight_cpu.shape[0]), int(weight_cpu.shape[1])],
    }
    if double_quant:
        offset = float(absmax.mean().item())
        centered = absmax - offset
        n_nested = math.ceil(n_blocks / nested_blocksize)
        pad_n = n_nested * nested_blocksize - n_blocks
        c_pad = F.pad(centered, (0, pad_n)) if pad_n else centered
        c_blocks = c_pad.reshape(n_nested, nested_blocksize)
        nested_absmax = c_blocks.abs().amax(dim=1).clamp_min(1e-12)
        nested_map = torch.linspace(-1.0, 1.0, 256, dtype=torch.float32)
        norm_am = (c_blocks / nested_absmax.unsqueeze(1)).reshape(-1)[:n_blocks]
        am_q = torch.round((norm_am + 1.0) * 127.5).clamp(0, 255).to(torch.uint8)
        out["weight_absmax"] = am_q.contiguous()
        out["weight_nested_absmax"] = nested_absmax.contiguous()
        out["weight_nested_quant_map"] = nested_map.contiguous()
        state_meta["nested_blocksize"] = int(nested_blocksize)
        state_meta["nested_offset"] = offset
    else:
        out["weight_absmax"] = absmax.contiguous()

    state_bytes = json.dumps(state_meta, separators=(",", ":")).encode("utf-8")
    out["weight_quant_state"] = torch.tensor(list(state_bytes), dtype=torch.uint8)
    return out


class DensorGPTQLinear(torch.nn.Module):
    """Densor-native GPTQ linear supporting 2/4/8-bit v1/v2 layouts and ``g_idx``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bits: int = 4,
        group_size: int = 128,
        checkpoint_format: str = "gptq",
        bias: bool = False,
        has_g_idx: bool = False,
        scales_dtype: torch.dtype = torch.float16,
        device: torch.device | str | None = None,
    ) -> None:
        """Initialize a GPTQ quantized linear layer.

        Args:
            in_features: Input feature count.
            out_features: Output feature count.
            bits: Bit width (2, 4, or 8).
            group_size: Quantization group size along ``in_features``.
            checkpoint_format: ``"gptq"`` (v1, +1 zero offset) or ``"gptq_v2"`` (no offset).
            bias: Register bias parameter when ``True``.
            has_g_idx: Register ``g_idx`` permutation buffer when ``True``.
            scales_dtype: Dtype of the ``scales`` tensor.
            device: Initial device.
        """
        super().__init__()
        if bits not in (2, 4, 8):
            raise ValueError(f"Unsupported GPTQ bit width: {bits} (expected 2, 4, or 8)")
        self.in_features: int = int(in_features)
        self.out_features: int = int(out_features)
        self.bits: int = int(bits)
        self.pack_factor: int = 32 // self.bits
        self.group_size: int = int(group_size) if group_size > 0 else self.in_features
        self.checkpoint_format: str = checkpoint_format.lower()
        num_groups = math.ceil(self.in_features / self.group_size)

        self.register_buffer(
            "qweight",
            torch.empty((self.in_features // self.pack_factor, self.out_features), dtype=torch.int32, device=device),
        )
        self.register_buffer(
            "qzeros",
            torch.empty((num_groups, self.out_features // self.pack_factor), dtype=torch.int32, device=device),
        )
        self.register_buffer(
            "scales",
            torch.empty((num_groups, self.out_features), dtype=scales_dtype, device=device),
        )
        if has_g_idx:
            self.register_buffer("g_idx", torch.empty((self.in_features,), dtype=torch.int32, device=device))
        else:
            self.register_buffer("g_idx", None)
        if bias:
            self.bias: torch.nn.Parameter | None = torch.nn.Parameter(
                torch.empty((self.out_features,), dtype=scales_dtype, device=device),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

    def _unpack_rows(self, packed: torch.Tensor) -> torch.Tensor:
        """Unpack ``int32`` values packed along dimension 0.

        Args:
            packed: Tensor of shape ``[K // pack_factor, N]``.

        Returns:
            Unpacked integer tensor of shape ``[K, N]``.
        """
        mask = (1 << self.bits) - 1
        shifts = torch.arange(0, 32, self.bits, dtype=torch.int32, device=packed.device)
        unpacked = torch.bitwise_and(torch.bitwise_right_shift(packed.unsqueeze(1), shifts.view(1, -1, 1)), mask)
        return unpacked.reshape(-1, packed.shape[1])

    def _unpack_cols(self, packed: torch.Tensor) -> torch.Tensor:
        """Unpack ``int32`` values packed along dimension 1.

        Args:
            packed: Tensor of shape ``[G, N // pack_factor]``.

        Returns:
            Unpacked integer tensor of shape ``[G, N]``.
        """
        mask = (1 << self.bits) - 1
        shifts = torch.arange(0, 32, self.bits, dtype=torch.int32, device=packed.device)
        unpacked = torch.bitwise_and(torch.bitwise_right_shift(packed.unsqueeze(2), shifts.view(1, 1, -1)), mask)
        return unpacked.reshape(packed.shape[0], -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Unpack GPTQ weights, dequantize per group, and compute ``x @ W + bias``.

        Args:
            x: Input tensor of shape ``(..., in_features)``.

        Returns:
            Output tensor of shape ``(..., out_features)``.
        """
        compute_dtype = _select_compute_dtype(x)
        qweight = cast(torch.Tensor, self.qweight)
        qzeros = cast(torch.Tensor, self.qzeros)
        scales = cast(torch.Tensor, self.scales)
        w_int = self._unpack_rows(qweight).to(dtype=compute_dtype)
        zeros = self._unpack_cols(qzeros)
        if self.checkpoint_format != "gptq_v2":
            zeros = zeros + 1
        zeros_f = zeros.to(dtype=compute_dtype)
        scales_f = scales.to(dtype=compute_dtype)

        g_idx = cast(torch.Tensor | None, self.g_idx)
        if g_idx is not None:
            idx = g_idx.to(torch.long)
            scales_exp = F.embedding(idx, scales_f)
            zeros_exp = F.embedding(idx, zeros_f)
        else:
            num_groups = int(scales_f.shape[0])
            scales_exp = scales_f.unsqueeze(1).expand(num_groups, self.group_size, self.out_features).reshape(-1, self.out_features)[: self.in_features]
            zeros_exp = zeros_f.unsqueeze(1).expand(num_groups, self.group_size, self.out_features).reshape(-1, self.out_features)[: self.in_features]

        w = (w_int - zeros_exp) * scales_exp
        inp = x.to(dtype=compute_dtype) if x.dtype != compute_dtype else x
        out = torch.matmul(inp, w)
        if self.bias is not None:
            out = out + self.bias.to(dtype=compute_dtype)
        return out


class DensorAWQLinear(torch.nn.Module):
    """Densor-native AWQ 4-bit linear layer supporting ``gemm`` (interleaved) and ``gemv``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bits: int = 4,
        group_size: int = 128,
        version: str = "gemm",
        bias: bool = False,
        scales_dtype: torch.dtype = torch.float16,
        device: torch.device | str | None = None,
    ) -> None:
        """Initialize an AWQ quantized linear layer.

        Args:
            in_features: Input feature count.
            out_features: Output feature count.
            bits: Quantization bit width (typically 4).
            group_size: Quantization group size along ``in_features``.
            version: ``"gemm"`` or ``"gemv"``.
            bias: Register bias parameter when ``True``.
            scales_dtype: Dtype of the ``scales`` tensor.
            device: Initial device.
        """
        super().__init__()
        self.in_features: int = int(in_features)
        self.out_features: int = int(out_features)
        self.bits: int = int(bits)
        self.pack_factor: int = 32 // self.bits
        self.group_size: int = int(group_size) if group_size > 0 else self.in_features
        self.version: str = version.lower()
        num_groups = math.ceil(self.in_features / self.group_size)

        if self.version == "gemv":
            self.register_buffer(
                "qweight",
                torch.empty((self.out_features, self.in_features // self.pack_factor), dtype=torch.int32, device=device),
            )
            self.register_buffer(
                "qzeros",
                torch.empty((self.out_features, num_groups), dtype=torch.int32, device=device),
            )
            self.register_buffer(
                "scales",
                torch.empty((self.out_features, num_groups), dtype=scales_dtype, device=device),
            )
        else:
            self.register_buffer(
                "qweight",
                torch.empty((self.in_features, self.out_features // self.pack_factor), dtype=torch.int32, device=device),
            )
            self.register_buffer(
                "qzeros",
                torch.empty((num_groups, self.out_features // self.pack_factor), dtype=torch.int32, device=device),
            )
            self.register_buffer(
                "scales",
                torch.empty((num_groups, self.out_features), dtype=scales_dtype, device=device),
            )
        if bias:
            self.bias: torch.nn.Parameter | None = torch.nn.Parameter(
                torch.empty((self.out_features,), dtype=scales_dtype, device=device),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

    def _unpack_awq_gemm(self, packed: torch.Tensor) -> torch.Tensor:
        """Unpack AWQ ``gemm`` interleaved ``int32`` columns.

        Args:
            packed: Tensor of shape ``[R, N // pack_factor]``.

        Returns:
            Unpacked integer tensor of shape ``[R, N]``.
        """
        mask = (1 << self.bits) - 1
        order = _AWQ_GEMM_ORDER if self.bits == 4 else tuple(range(self.pack_factor))
        shifts = torch.tensor([o * self.bits for o in order], dtype=torch.int32, device=packed.device)
        unpacked = torch.bitwise_and(torch.bitwise_right_shift(packed.unsqueeze(2), shifts.view(1, 1, -1)), mask)
        return unpacked.reshape(packed.shape[0], -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Unpack AWQ weights, dequantize per group, and project.

        Args:
            x: Input tensor of shape ``(..., in_features)``.

        Returns:
            Output tensor of shape ``(..., out_features)``.
        """
        compute_dtype = _select_compute_dtype(x)
        qweight = cast(torch.Tensor, self.qweight)
        qzeros = cast(torch.Tensor, self.qzeros)
        scales = cast(torch.Tensor, self.scales)
        inp = x.to(dtype=compute_dtype) if x.dtype != compute_dtype else x

        if self.version == "gemv":
            mask = (1 << self.bits) - 1
            shifts = torch.arange(0, 32, self.bits, dtype=torch.int32, device=qweight.device)
            w_int = torch.bitwise_and(torch.bitwise_right_shift(qweight.unsqueeze(2), shifts.view(1, 1, -1)), mask)
            w_int_f = w_int.reshape(self.out_features, self.in_features).to(dtype=compute_dtype)
            num_groups = int(scales.shape[1])
            scales_exp = scales.to(dtype=compute_dtype).unsqueeze(2).expand(self.out_features, num_groups, self.group_size).reshape(self.out_features, -1)[:, : self.in_features]
            zeros_exp = qzeros.to(dtype=compute_dtype).unsqueeze(2).expand(self.out_features, num_groups, self.group_size).reshape(self.out_features, -1)[:, : self.in_features]
            w = (w_int_f - zeros_exp) * scales_exp
            bias = self.bias.to(dtype=compute_dtype) if self.bias is not None else None
            return F.linear(inp, w, bias)

        w_int = self._unpack_awq_gemm(qweight).to(dtype=compute_dtype)
        zeros = self._unpack_awq_gemm(qzeros).to(dtype=compute_dtype)
        scales_f = scales.to(dtype=compute_dtype)
        num_groups = int(scales_f.shape[0])
        scales_exp = scales_f.unsqueeze(1).expand(num_groups, self.group_size, self.out_features).reshape(-1, self.out_features)[: self.in_features]
        zeros_exp = zeros.unsqueeze(1).expand(num_groups, self.group_size, self.out_features).reshape(-1, self.out_features)[: self.in_features]
        w = (w_int - zeros_exp) * scales_exp
        out = torch.matmul(inp, w)
        if self.bias is not None:
            out = out + self.bias.to(dtype=compute_dtype)
        return out


def _is_skipped_module(mod_name: str, skip_patterns: tuple[str, ...]) -> bool:
    """Return whether ``mod_name`` matches any ``modules_to_not_convert`` entry.

    Args:
        mod_name: Dotted module name within the root model.
        skip_patterns: Skip list from ``quantization_config``.

    Returns:
        ``True`` if the module must remain unquantized.
    """
    if not skip_patterns:
        return False
    leaf = mod_name.rsplit(".", 1)[-1]
    for pat in skip_patterns:
        if mod_name == pat or leaf == pat or mod_name.endswith("." + pat):
            return True
    return False


def _is_converted_module(mod_name: str, patterns: tuple[str, ...]) -> bool:
    """Return whether ``mod_name`` matches any ``modules_to_convert`` pattern.

    Args:
        mod_name: Dotted module name within the root model.
        patterns: Explicit conversion list (for example Qwen4 ``ple.ple_embedding.ngram_embedding``).

    Returns:
        ``True`` when the module should be converted.
    """
    for pat in patterns:
        if mod_name == pat or pat in mod_name:
            return True
    return False


def _replace_child_module(root: torch.nn.Module, mod_name: str, new_module: torch.nn.Module) -> None:
    """Replace a nested submodule addressed by dotted path ``mod_name`` on ``root``.

    Args:
        root: Root PyTorch model.
        mod_name: Dotted attribute path to the submodule.
        new_module: Replacement module instance.
    """
    if "." in mod_name:
        parent_name, child_attr = mod_name.rsplit(".", 1)
        parent = root.get_submodule(parent_name)
    else:
        parent = root
        child_attr = mod_name
    setattr(parent, child_attr, new_module)


def _find_ckpt_prefix_for_module(
    mod_name: str,
    ckpt_meta: Mapping[str, tuple[tuple[int, ...], torch.dtype]],
    base_prefix: str,
) -> str | None:
    """Find the checkpoint key prefix matching ``mod_name`` with or without ``base_prefix``.

    Args:
        mod_name: Dotted model submodule path.
        ckpt_meta: Mapping of checkpoint keys to ``(shape, dtype)``.
        base_prefix: Optional ``model.base_model_prefix``.

    Returns:
        Matched prefix string (without trailing dot) or ``None``.
    """
    candidates = [mod_name]
    dot_prefix = f"{base_prefix.strip('.')}." if base_prefix else ""
    if dot_prefix:
        if mod_name.startswith(dot_prefix):
            candidates.append(mod_name[len(dot_prefix) :])
        else:
            candidates.append(f"{dot_prefix}{mod_name}")
    for cand in candidates:
        probe = cand + "."
        if any(k.startswith(probe) for k in ckpt_meta):
            return cand
    return None


def _is_scale_or_quant_key(key: str) -> bool:
    """Return ``True`` when ``key`` holds quantization scales or metadata that must not be cast.

    Args:
        key: Checkpoint tensor name.

    Returns:
        ``True`` if floating-point target dtype casts must skip this key.
    """
    return key.endswith(_SCALE_KEY_SUFFIXES) or ".quant_state." in key


def prepare_model_for_quantization(
    model: torch.nn.Module,
    quant_spec: QuantSpec,
    ckpt_meta: Mapping[str, tuple[tuple[int, ...], torch.dtype]],
    *,
    base_prefix: str = "",
) -> QuantPrepResult:
    """Replace linear/embedding modules on a meta skeleton to match ``quant_spec``.

    Inspects only checkpoint metadata (shapes and dtypes), never tensor payload bytes.

    Args:
        model: Target meta-initialized model skeleton.
        quant_spec: Normalized :class:`QuantSpec`.
        ckpt_meta: Checkpoint header metadata mapping ``key -> (shape, dtype)``.
        base_prefix: Optional ``model.base_model_prefix`` used for key alignment.

    Returns:
        :class:`QuantPrepResult` recording key remaps, protected dtype keys, and
        any modules requiring on-the-fly quantization during streaming load.
    """
    result = QuantPrepResult()
    for ckpt_key in ckpt_meta:
        if _is_scale_or_quant_key(ckpt_key):
            result.keep_dtype_keys.add(ckpt_key)

    to_replace: list[tuple[str, torch.nn.Module]] = []
    meta_dev = torch.device(Backend.META)

    for mod_name, mod in model.named_modules():
        if not mod_name:
            continue
        if isinstance(mod, torch.nn.Embedding):
            if quant_spec.method in (QuantMethod.FP8, QuantMethod.FBGEMM_FP8, QuantMethod.COMPRESSED_TENSORS):
                if _is_skipped_module(mod_name, quant_spec.modules_to_not_convert):
                    continue
                prefix = _find_ckpt_prefix_for_module(mod_name, ckpt_meta, base_prefix)
                if prefix is None:
                    continue
                w_key = f"{prefix}.weight"
                scale_key = (
                    f"{prefix}.weight_scale_inv"
                    if f"{prefix}.weight_scale_inv" in ckpt_meta
                    else f"{prefix}.weight_scale"
                )
                w_meta = ckpt_meta.get(w_key)
                s_meta = ckpt_meta.get(scale_key)
                if (
                    w_meta is not None
                    and s_meta is not None
                    and w_meta[1] in FP8_DTYPES
                    and (
                        not quant_spec.modules_to_convert
                        or _is_converted_module(mod_name, quant_spec.modules_to_convert)
                        or True
                    )
                ):
                    scale_name = "weight_scale_inv" if scale_key.endswith(".weight_scale_inv") else "weight_scale"
                    emb = DensorFP8Embedding(
                        mod.num_embeddings,
                        mod.embedding_dim,
                        scale_name=scale_name,
                        scale_shape=s_meta[0],
                        scale_dtype=s_meta[1],
                        weight_dtype=w_meta[1],
                        block_size=quant_spec.block_size,
                        padding_idx=mod.padding_idx,
                        device=meta_dev,
                    )
                    to_replace.append((mod_name, emb))
            continue

        if not isinstance(mod, torch.nn.Linear):
            continue
        if _is_skipped_module(mod_name, quant_spec.modules_to_not_convert):
            continue

        prefix = _find_ckpt_prefix_for_module(mod_name, ckpt_meta, base_prefix)
        has_bias = mod.bias is not None

        if quant_spec.method in (QuantMethod.FP8, QuantMethod.FBGEMM_FP8, QuantMethod.COMPRESSED_TENSORS):
            w_meta = ckpt_meta.get(f"{prefix}.weight") if prefix else None
            scale_key = None
            if prefix is not None:
                if f"{prefix}.weight_scale_inv" in ckpt_meta:
                    scale_key = f"{prefix}.weight_scale_inv"
                elif f"{prefix}.weight_scale" in ckpt_meta:
                    scale_key = f"{prefix}.weight_scale"
            if prefix is not None and w_meta is not None and scale_key is not None and w_meta[1] in FP8_DTYPES:
                s_meta = ckpt_meta[scale_key]
                scale_name = "weight_scale_inv" if scale_key.endswith(".weight_scale_inv") else "weight_scale"
                has_act = f"{prefix}.activation_scale" in ckpt_meta
                layer: torch.nn.Module = DensorFP8Linear(
                    mod.in_features,
                    mod.out_features,
                    bias=has_bias or f"{prefix}.bias" in ckpt_meta,
                    scale_name=scale_name,
                    scale_shape=s_meta[0],
                    scale_dtype=s_meta[1],
                    weight_dtype=w_meta[1],
                    block_size=quant_spec.block_size,
                    has_activation_scale=has_act,
                    device=meta_dev,
                )
                to_replace.append((mod_name, layer))
                result.keep_dtype_keys.add(scale_key)
                if has_act:
                    result.keep_dtype_keys.add(f"{prefix}.activation_scale")
            elif w_meta is not None and w_meta[1].is_floating_point and w_meta[1] not in FP8_DTYPES:
                # Full-precision checkpoint with FP8 quant_config: quantize on the fly.
                scale_shape: tuple[int, ...]
                if quant_spec.block_size is not None:
                    bn, bk = quant_spec.block_size
                    scale_shape = (math.ceil(mod.out_features / bn), math.ceil(mod.in_features / bk))
                else:
                    scale_shape = ()
                layer = DensorFP8Linear(
                    mod.in_features,
                    mod.out_features,
                    bias=has_bias,
                    scale_name="weight_scale_inv",
                    scale_shape=scale_shape,
                    scale_dtype=torch.float32,
                    weight_dtype=torch.float8_e4m3fn,
                    block_size=quant_spec.block_size,
                    device=meta_dev,
                )
                to_replace.append((mod_name, layer))
                result.on_the_fly_modules[mod_name] = quant_spec
            continue

        if quant_spec.method == QuantMethod.BITS_AND_BYTES:
            if quant_spec.load_in_8bit or (prefix is not None and f"{prefix}.SCB" in ckpt_meta):
                layer = DensorBNB8bitLinear(
                    mod.in_features,
                    mod.out_features,
                    bias=has_bias or (prefix is not None and f"{prefix}.bias" in ckpt_meta),
                    device=meta_dev,
                )
                to_replace.append((mod_name, layer))
                if prefix is not None and f"{prefix}.SCB" in ckpt_meta:
                    result.keep_dtype_keys.add(f"{prefix}.SCB")
                else:
                    result.on_the_fly_modules[mod_name] = quant_spec
                continue

            # 4-bit bitsandbytes (pre-quantized or on-the-fly)
            absmax_key = f"{prefix}.weight.absmax" if prefix and f"{prefix}.weight.absmax" in ckpt_meta else (
                f"{prefix}.weight_absmax" if prefix and f"{prefix}.weight_absmax" in ckpt_meta else None
            )
            if prefix is not None and absmax_key is not None:
                w_meta = ckpt_meta[f"{prefix}.weight"]
                am_meta = ckpt_meta[absmax_key]
                n_am_key = (
                    f"{prefix}.weight.nested_absmax"
                    if f"{prefix}.weight.nested_absmax" in ckpt_meta
                    else (f"{prefix}.weight_nested_absmax" if f"{prefix}.weight_nested_absmax" in ckpt_meta else None)
                )
                n_qm_key = (
                    f"{prefix}.weight.nested_quant_map"
                    if f"{prefix}.weight.nested_quant_map" in ckpt_meta
                    else (
                        f"{prefix}.weight_nested_quant_map"
                        if f"{prefix}.weight_nested_quant_map" in ckpt_meta
                        else None
                    )
                )
                qmap_key = (
                    f"{prefix}.weight.quant_map"
                    if f"{prefix}.weight.quant_map" in ckpt_meta
                    else f"{prefix}.weight_quant_map"
                )
                qstate_key = next(
                    (
                        k
                        for k in ckpt_meta
                        if k == f"{prefix}.weight_quant_state" or k.startswith(f"{prefix}.weight.quant_state.")
                    ),
                    None,
                )
                double_q = n_am_key is not None or am_meta[1] == torch.uint8
                layer = DensorBNB4bitLinear(
                    mod.in_features,
                    mod.out_features,
                    bias=has_bias or f"{prefix}.bias" in ckpt_meta,
                    quant_type=quant_spec.quant_type,
                    blocksize=int(quant_spec.raw_config.get("blocksize", 64)),
                    double_quant=double_q,
                    compute_dtype=quant_spec.compute_dtype,
                    weight_shape=w_meta[0],
                    absmax_shape=am_meta[0],
                    nested_absmax_shape=ckpt_meta[n_am_key][0] if n_am_key else None,
                    quant_state_len=ckpt_meta[qstate_key][0][0] if qstate_key and ckpt_meta[qstate_key][0] else None,
                    device=meta_dev,
                )
                to_replace.append((mod_name, layer))
                if absmax_key.endswith(".weight.absmax"):
                    result.key_remaps[absmax_key] = f"{prefix}.weight_absmax"
                if qmap_key in ckpt_meta and qmap_key.endswith(".weight.quant_map"):
                    result.key_remaps[qmap_key] = f"{prefix}.weight_quant_map"
                if n_am_key and n_am_key.endswith(".weight.nested_absmax"):
                    result.key_remaps[n_am_key] = f"{prefix}.weight_nested_absmax"
                if n_qm_key and n_qm_key.endswith(".weight.nested_quant_map"):
                    result.key_remaps[n_qm_key] = f"{prefix}.weight_nested_quant_map"
                if qstate_key and ".weight.quant_state." in qstate_key:
                    result.key_remaps[qstate_key] = f"{prefix}.weight_quant_state"
                for sk in (absmax_key, qmap_key, n_am_key, n_qm_key, qstate_key):
                    if sk is not None:
                        result.keep_dtype_keys.add(sk)
            elif prefix is not None and f"{prefix}.weight" in ckpt_meta:
                w_meta = ckpt_meta[f"{prefix}.weight"]
                if w_meta[1].is_floating_point:
                    numel = mod.in_features * mod.out_features
                    blocksize = int(quant_spec.raw_config.get("blocksize", 64))
                    n_blocks = math.ceil(numel / blocksize)
                    layer = DensorBNB4bitLinear(
                        mod.in_features,
                        mod.out_features,
                        bias=has_bias,
                        quant_type=quant_spec.quant_type,
                        blocksize=blocksize,
                        double_quant=quant_spec.double_quant,
                        compute_dtype=quant_spec.compute_dtype,
                        device=meta_dev,
                    )
                    to_replace.append((mod_name, layer))
                    result.on_the_fly_modules[mod_name] = QuantSpec(
                        method=quant_spec.method,
                        raw_config={**quant_spec.raw_config, "blocksize": blocksize, "num_blocks": n_blocks},
                        bits=4,
                        quant_type=quant_spec.quant_type,
                        double_quant=quant_spec.double_quant,
                        load_in_4bit=True,
                        compute_dtype=quant_spec.compute_dtype,
                    )
            continue

        if quant_spec.method == QuantMethod.GPTQ:
            if prefix is None or f"{prefix}.qweight" not in ckpt_meta:
                continue
            sc_meta = ckpt_meta[f"{prefix}.scales"]
            has_g_idx = f"{prefix}.g_idx" in ckpt_meta
            layer = DensorGPTQLinear(
                mod.in_features,
                mod.out_features,
                bits=quant_spec.bits,
                group_size=quant_spec.group_size,
                checkpoint_format=quant_spec.checkpoint_format,
                bias=has_bias or f"{prefix}.bias" in ckpt_meta,
                has_g_idx=has_g_idx,
                scales_dtype=sc_meta[1],
                device=meta_dev,
            )
            to_replace.append((mod_name, layer))
            result.keep_dtype_keys.add(f"{prefix}.scales")
            continue

        if quant_spec.method == QuantMethod.AWQ:
            if prefix is None or f"{prefix}.qweight" not in ckpt_meta:
                continue
            sc_meta = ckpt_meta[f"{prefix}.scales"]
            layer = DensorAWQLinear(
                mod.in_features,
                mod.out_features,
                bits=quant_spec.bits,
                group_size=quant_spec.group_size,
                version=quant_spec.version,
                bias=has_bias or f"{prefix}.bias" in ckpt_meta,
                scales_dtype=sc_meta[1],
                device=meta_dev,
            )
            to_replace.append((mod_name, layer))
            result.keep_dtype_keys.add(f"{prefix}.scales")

    for mod_name, new_mod in to_replace:
        _replace_child_module(model, mod_name, new_mod)
        result.replaced_modules.append(mod_name)

    if to_replace or result.replaced_modules:
        setattr(model, "is_quantized", True)  # noqa: B010
        setattr(model, "quantization_method", quant_spec.method.value)  # noqa: B010

    return result


def finalize_quantized_modules(model: torch.nn.Module) -> None:
    """Run post-load metadata initialization on quantized Densor modules.

    Args:
        model: Model whose quantized weights and buffers have been loaded.
    """
    for mod in model.modules():
        if isinstance(mod, DensorBNB4bitLinear):
            mod.apply_quant_state()


def quantize_weight_on_the_fly(
    weight_cpu: torch.Tensor,
    quant_spec: QuantSpec,
) -> dict[str, torch.Tensor]:
    """Quantize a single full-precision CPU linear weight tensor according to ``quant_spec``.

    Args:
        weight_cpu: 2-D floating-point weight tensor on CPU.
        quant_spec: Target quantization specification.

    Returns:
        Mapping from local module parameter suffix (e.g. ``"weight"``, ``"SCB"``) to
        quantized CPU tensors.

    Raises:
        ValueError: If on-the-fly quantization is requested for an unsupported method.
    """
    if quant_spec.method in (QuantMethod.FP8, QuantMethod.FBGEMM_FP8, QuantMethod.COMPRESSED_TENSORS):
        q, s = quantize_linear_to_fp8(weight_cpu, block_size=quant_spec.block_size)
        return {"weight": q, "weight_scale_inv": s}
    if quant_spec.method == QuantMethod.BITS_AND_BYTES:
        if quant_spec.load_in_8bit:
            q, scb = quantize_linear_to_bnb8(weight_cpu)
            return {"weight": q, "SCB": scb}
        blocksize = int(quant_spec.raw_config.get("blocksize", 64))
        return quantize_linear_to_bnb4(
            weight_cpu,
            quant_type=quant_spec.quant_type,
            blocksize=blocksize,
            double_quant=quant_spec.double_quant,
        )
    raise ValueError(
        f"On-the-fly quantization is not supported for quant_method={quant_spec.method.value!r}; "
        "provide a pre-quantized checkpoint"
    )


__all__ = [
    "DensorAWQLinear",
    "DensorBNB4bitLinear",
    "DensorBNB8bitLinear",
    "DensorFP8Embedding",
    "DensorFP8Linear",
    "DensorGPTQLinear",
    "QuantPrepResult",
    "QuantSpec",
    "finalize_quantized_modules",
    "prepare_model_for_quantization",
    "quantize_linear_to_bnb4",
    "quantize_linear_to_bnb8",
    "quantize_linear_to_fp8",
    "quantize_weight_on_the_fly",
    "resolve_dequantizer",
    "resolve_quant_spec",
]
