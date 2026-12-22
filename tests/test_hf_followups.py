"""Tests for issue #66: quantized checkpoints, PEFT/LoRA, heterogeneous device_map, and legacy .bin."""

from __future__ import annotations

import gc
import io
import json
import pickle
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest import mock

import torch
import torch.nn.functional as F

import densor
from densor import hf_compat
from densor.enums import Backend, DeviceTargetKind, QuantMethod, SafetensorsDtype
from densor.hf_peft import DensorLoraLinear, load_lora_adapter
from densor.hf_placement import (
    DensorDiskOffloadStore,
    infer_heterogeneous_device_map,
    normalize_densor_device_map,
    parse_device_target,
    resolve_key_target,
)
from densor.hf_quant import (
    DensorAWQLinear,
    DensorBNB4bitLinear,
    DensorBNB8bitLinear,
    DensorFP8Embedding,
    DensorFP8Linear,
    DensorGPTQLinear,
    quantize_linear_to_bnb4,
    quantize_linear_to_bnb8,
    quantize_linear_to_fp8,
)
from densor.judge.cluster import LocalCluster
from densor.legacy_loader import (
    inspect_legacy_checkpoint,
    resolve_legacy_checkpoint_paths,
)
from densor.safetensors_loader import _files_from_index, _from_pretrained_direct

_ST_DTYPES: dict[torch.dtype, SafetensorsDtype] = {
    torch.float32: SafetensorsDtype.F32,
    torch.float16: SafetensorsDtype.F16,
    torch.bfloat16: SafetensorsDtype.BF16,
    torch.float64: SafetensorsDtype.F64,
    torch.int64: SafetensorsDtype.I64,
    torch.int32: SafetensorsDtype.I32,
    torch.int16: SafetensorsDtype.I16,
    torch.int8: SafetensorsDtype.I8,
    torch.uint8: SafetensorsDtype.U8,
    torch.bool: SafetensorsDtype.BOOL,
    torch.float8_e4m3fn: SafetensorsDtype.F8_E4M3,
    torch.float8_e5m2: SafetensorsDtype.F8_E5M2,
}


def _write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    """Serialize a dict of CPU tensors into a ``.safetensors`` file.

    Args:
        path: Output file path.
        tensors: Mapping from tensor names to CPU tensors.
    """
    header: dict[str, Any] = {}
    data = bytearray()
    for name, tensor in tensors.items():
        raw_t = tensor.detach().cpu().contiguous()
        raw = b"" if raw_t.numel() == 0 else raw_t.reshape(-1).view(torch.uint8).numpy().tobytes()
        header[name] = {
            "dtype": _ST_DTYPES[tensor.dtype].name,
            "shape": list(tensor.shape),
            "data_offsets": [len(data), len(data) + len(raw)],
        }
        data.extend(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(data))


def _reset_runtime() -> None:
    """Reset the global densor runtime and reap leftover storage entries."""
    gc.collect()
    densor.RUNTIME.sweep_freed()
    if densor.RUNTIME._cluster is not None:
        densor.RUNTIME._cluster.close()
        densor.RUNTIME._cluster = None
    densor.RUNTIME._storages.clear()
    densor.RUNTIME._endpoints = None


def _pack_gptq_4bit(w_int: torch.Tensor, zeros_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack unsigned 4-bit integer weights and zeros into GPTQ ``int32`` tensors.

    Args:
        w_int: Unsigned 4-bit weight matrix ``[K, N]`` with values in ``[0, 15]``.
        zeros_raw: Unsigned 4-bit raw zero-point matrix ``[G, N]`` with values in ``[0, 15]``.

    Returns:
        Tuple of ``(qweight [K//8, N], qzeros [G, N//8])`` as ``torch.int32``.
    """
    k, n = w_int.shape
    g = zeros_raw.shape[0]
    qweight = torch.zeros((k // 8, n), dtype=torch.int32)
    for row in range(k // 8):
        val = torch.zeros((n,), dtype=torch.int32)
        for bit_i in range(8):
            val |= (w_int[row * 8 + bit_i].to(torch.int32) & 0xF) << (4 * bit_i)
        qweight[row] = val
    qzeros = torch.zeros((g, n // 8), dtype=torch.int32)
    for col in range(n // 8):
        val = torch.zeros((g,), dtype=torch.int32)
        for bit_i in range(8):
            val |= (zeros_raw[:, col * 8 + bit_i].to(torch.int32) & 0xF) << (4 * bit_i)
        qzeros[:, col] = val
    return qweight, qzeros


def _pack_awq_gemm_4bit(w_int: torch.Tensor, zeros_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack unsigned 4-bit weights and zeros into AWQ ``gemm`` interleaved ``int32`` tensors.

    Args:
        w_int: Unsigned 4-bit weight matrix ``[K, N]``.
        zeros_raw: Unsigned 4-bit zero-point matrix ``[G, N]``.

    Returns:
        Tuple of ``(qweight [K, N//8], qzeros [G, N//8])`` as ``torch.int32``.
    """
    order = (0, 2, 4, 6, 1, 3, 5, 7)
    k, n = w_int.shape
    g = zeros_raw.shape[0]
    qweight = torch.zeros((k, n // 8), dtype=torch.int32)
    qzeros = torch.zeros((g, n // 8), dtype=torch.int32)
    for col in range(n // 8):
        wv = torch.zeros((k,), dtype=torch.int32)
        zv = torch.zeros((g,), dtype=torch.int32)
        for lane, shift_idx in enumerate(order):
            wv |= (w_int[:, col * 8 + lane].to(torch.int32) & 0xF) << (4 * shift_idx)
            zv |= (zeros_raw[:, col * 8 + lane].to(torch.int32) & 0xF) << (4 * shift_idx)
        qweight[:, col] = wv
        qzeros[:, col] = zv
    return qweight, qzeros


def _pack_awq_gemv_4bit(w_int_out_in: torch.Tensor) -> torch.Tensor:
    """Pack unsigned 4-bit weights ``[N, K]`` into AWQ ``gemv`` ``int32`` tensor.

    Args:
        w_int_out_in: Unsigned 4-bit matrix ``[N, K]``.

    Returns:
        Packed tensor ``[N, K//8]`` as ``torch.int32``.
    """
    n, k = w_int_out_in.shape
    qweight = torch.zeros((n, k // 8), dtype=torch.int32)
    for col in range(k // 8):
        wv = torch.zeros((n,), dtype=torch.int32)
        for bit_i in range(8):
            wv |= (w_int_out_in[:, col * 8 + bit_i].to(torch.int32) & 0xF) << (4 * bit_i)
        qweight[:, col] = wv
    return qweight


class _FakeConfig:
    """Minimal HuggingFace-style config stub."""

    def __init__(self, data: dict[str, Any] | None = None) -> None:
        """Store optional JSON config fields.

        Args:
            data: Raw parsed JSON config mapping.
        """
        raw = data or {}
        self.dtype: str | None = raw.get("dtype", raw.get("torch_dtype"))
        self.torch_dtype: str | None = self.dtype
        self.use_cache: bool = bool(raw.get("use_cache", True))
        self.quantization_config: Any = raw.get("quantization_config")
        self.hidden_size: int = int(raw.get("hidden_size", 16))
        self.in_features: int = int(raw.get("in_features", 16))
        self.out_features: int = int(raw.get("out_features", 16))
        self.vocab_size: int = int(raw.get("vocab_size", 16))

    @classmethod
    def from_pretrained(cls, source: Any, **kwargs: Any) -> _FakeConfig:
        """Load JSON config from ``source/config.json``.

        Args:
            source: Directory or JSON file path.
            **kwargs: Unused loader kwargs.

        Returns:
            Parsed :class:`_FakeConfig`.
        """
        _ = kwargs
        p = Path(source)
        cfg_file = p / "config.json" if p.is_dir() else p
        return cls(json.loads(cfg_file.read_text(encoding="utf-8")))


class _QuantTestModel(torch.nn.Module):
    """Small model exposing an embedding and two linear layers for quant/LoRA tests."""

    config_class: type[_FakeConfig] = _FakeConfig
    base_model_prefix: str = ""

    def __init__(self, config: _FakeConfig) -> None:
        """Initialize embedding and two linear layers.

        Args:
            config: Model dimensions config.
        """
        super().__init__()
        self.config: _FakeConfig = config
        self.embed = torch.nn.Embedding(config.vocab_size, config.in_features)
        self.fc1 = torch.nn.Linear(config.in_features, config.out_features, bias=True)
        self.fc2 = torch.nn.Linear(config.out_features, config.out_features, bias=False)
        self.hf_device_map: dict[str, str] | None = None

    @classmethod
    def _from_config(cls, config: _FakeConfig, **kwargs: Any) -> _QuantTestModel:
        """Construct model on the active torch device context.

        Args:
            config: Model config.
            **kwargs: Ignored extra kwargs.

        Returns:
            Instantiated model.
        """
        _ = kwargs
        return cls(config)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run embedding followed by two linear projections.

        Args:
            input_ids: Integer token IDs.

        Returns:
            Output logits tensor.
        """
        x = self.embed(input_ids)
        return self.fc2(self.fc1(x))


class _HeteroBlockModel(torch.nn.Module):
    """5-stage model for heterogeneous ``device_map`` testing."""

    config_class: type[_FakeConfig] = _FakeConfig
    base_model_prefix: str = ""

    def __init__(self, config: _FakeConfig) -> None:
        """Build embed, 3 linear blocks, and head.

        Args:
            config: Model dimensions config.
        """
        super().__init__()
        self.config: _FakeConfig = config
        d = config.hidden_size
        self.embed = torch.nn.Embedding(config.vocab_size, d)
        self.layer0 = torch.nn.Linear(d, d, bias=True)
        self.layer1 = torch.nn.Linear(d, d, bias=True)
        self.layer2 = torch.nn.Linear(d, d, bias=True)
        self.head = torch.nn.Linear(d, config.vocab_size, bias=False)
        self.hf_device_map: dict[str, str] | None = None

    @classmethod
    def _from_config(cls, config: _FakeConfig, **kwargs: Any) -> _HeteroBlockModel:
        """Construct model from config.

        Args:
            config: Model config.
            **kwargs: Ignored kwargs.

        Returns:
            Instantiated model.
        """
        _ = kwargs
        return cls(config)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run forward across all 5 stages.

        Args:
            input_ids: Token IDs tensor.

        Returns:
            Logits tensor.
        """
        h = self.embed(input_ids)
        h = self.layer0(h)
        h = self.layer1(h)
        h = self.layer2(h)
        return self.head(h)


class _TiedHeteroModel(torch.nn.Module):
    """Model with tied embedding and output head for cross-device tie tests."""

    config_class: type[_FakeConfig] = _FakeConfig

    def __init__(self, config: _FakeConfig) -> None:
        """Initialize tied embed and lm_head.

        Args:
            config: Model config.
        """
        super().__init__()
        self.config: _FakeConfig = config
        self.embed = torch.nn.Embedding(config.vocab_size, config.hidden_size)
        self.lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.hf_device_map: dict[str, str] | None = None

    @classmethod
    def _from_config(cls, config: _FakeConfig, **kwargs: Any) -> _TiedHeteroModel:
        """Construct model from config.

        Args:
            config: Model config.
            **kwargs: Ignored kwargs.

        Returns:
            Instantiated model.
        """
        _ = kwargs
        return cls(config)

    def tie_weights(self, missing_keys: set[str] | None = None) -> None:
        """Tie ``lm_head.weight`` to ``embed.weight``.

        Args:
            missing_keys: Optional missing key set.
        """
        self.lm_head.weight = self.embed.weight
        if missing_keys is not None:
            missing_keys.discard("lm_head.weight")

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run embedding followed by tied linear head.

        Args:
            input_ids: Token IDs tensor.

        Returns:
            Logits tensor.
        """
        return self.lm_head(self.embed(input_ids))


def _fake_transformers_module() -> ModuleType:
    """Create a minimal ``transformers`` module exposing ``AutoConfig``.

    Returns:
        Fake module object.
    """
    mod: Any = ModuleType("transformers")
    mod.AutoConfig = _FakeConfig
    return mod


class QuantizedCheckpointTests(unittest.TestCase):
    """Integration tests for FP8, bitsandbytes 4/8-bit, GPTQ, and AWQ on LocalCluster."""

    def tearDown(self) -> None:
        """Reset HF hooks and runtime state."""
        densor.disable_hf()
        _reset_runtime()

    def test_fp8_blockwise_per_tensor_embedding_and_strict_mode(self) -> None:
        """Load pre-quantized FP8 checkpoint with block scales and verify zero strict fallbacks."""
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = root / "fp8_ckpt"
            ckpt.mkdir()
            w1_ref = torch.randn(10, 12, dtype=torch.float32)
            b1_ref = torch.randn(10, dtype=torch.float32)
            w2_ref = torch.randn(10, 10, dtype=torch.float32)
            emb_ref = torch.randn(8, 12, dtype=torch.float32)

            q1, s1 = quantize_linear_to_fp8(w1_ref, block_size=(4, 4))
            q_emb, s_emb = quantize_linear_to_fp8(emb_ref, block_size=(4, 4))
            cfg = {
                "vocab_size": 8,
                "in_features": 12,
                "out_features": 10,
                "quantization_config": {
                    "quant_method": QuantMethod.FP8.value,
                    "weight_block_size": [4, 4],
                    "modules_to_not_convert": ["fc2"],
                    "modules_to_convert": ["embed"],
                },
            }
            (ckpt / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            _write_safetensors(
                ckpt / "model.safetensors",
                {
                    "embed.weight": q_emb,
                    "embed.weight_scale_inv": s_emb,
                    "fc1.weight": q1,
                    "fc1.weight_scale_inv": s1,
                    "fc1.bias": b1_ref,
                    "fc2.weight": w2_ref,
                },
            )

            with (
                mock.patch.dict(sys.modules, {"transformers": _fake_transformers_module()}),
                LocalCluster(
                    num_workers=2,
                    device=Backend.CPU,
                    vram_budget=128 * 1024,
                    ram_budget=4 * 1024 * 1024,
                    nvme_cache_dir=str(root / "nvme"),
                    nvme_budget=4 * 1024 * 1024,
                ),
            ):
                model = _from_pretrained_direct(_QuantTestModel, ckpt, dtype=torch.bfloat16)
                self.assertIsInstance(model.embed, DensorFP8Embedding)
                self.assertIsInstance(model.fc1, DensorFP8Linear)
                self.assertIsInstance(model.fc2, torch.nn.Linear)
                # Scales stay float32 despite dtype=bfloat16 cast.
                self.assertEqual(model.fc1.weight_scale_inv.dtype, torch.float32)
                self.assertEqual(model.fc1.weight.dtype, torch.float8_e4m3fn)
                self.assertEqual(model.fc2.weight.dtype, torch.bfloat16)

                x = torch.randn(2, 3, 12, dtype=torch.float32)
                x_d = x.to("densor:0")
                with densor.strict("error"):
                    y_d = model.fc1(x_d)
                # Build exact CPU dequantized reference for fc1.
                s_exp = s1.unsqueeze(1).unsqueeze(3).expand(3, 4, 3, 4).reshape(12, 12)[:10, :12]
                w1_dq = q1.float() * s_exp
                y_ref = F.linear(x, w1_dq, b1_ref)
                self.assertTrue(torch.allclose(y_d.cpu().float(), y_ref, atol=2e-2, rtol=2e-2))

                ids = torch.tensor([[0, 3, 7]], dtype=torch.long)
                emb_out = model.embed(ids.to("densor:0")).cpu().float()
                emb_s_exp = s_emb.unsqueeze(1).unsqueeze(3).expand(2, 4, 3, 4).reshape(8, 12)
                emb_ref_dq = F.embedding(ids, q_emb.float() * emb_s_exp)
                self.assertTrue(torch.allclose(emb_out, emb_ref_dq, atol=1e-4))
                del model, y_d, x_d

    def test_bnb_8bit_and_4bit_prequantized_and_on_the_fly(self) -> None:
        """Test bitsandbytes 8-bit and 4-bit (NF4, FP4, double quant) pre-quantized and on-the-fly."""
        torch.manual_seed(1)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            w1 = torch.randn(16, 16, dtype=torch.float32)
            b1 = torch.randn(16, dtype=torch.float32)
            w2 = torch.randn(16, 16, dtype=torch.float32)
            emb = torch.randn(8, 16, dtype=torch.float32)

            # 1. Pre-quantized 8-bit BNB checkpoint
            bnb8_dir = root / "bnb8"
            bnb8_dir.mkdir()
            q8_1, scb_1 = quantize_linear_to_bnb8(w1)
            q8_2, scb_2 = quantize_linear_to_bnb8(w2)
            (bnb8_dir / "config.json").write_text(
                json.dumps(
                    {
                        "vocab_size": 8,
                        "in_features": 16,
                        "out_features": 16,
                        "quantization_config": {"quant_method": "bitsandbytes", "load_in_8bit": True},
                    }
                ),
                encoding="utf-8",
            )
            _write_safetensors(
                bnb8_dir / "model.safetensors",
                {
                    "embed.weight": emb,
                    "fc1.weight": q8_1,
                    "fc1.SCB": scb_1,
                    "fc1.bias": b1,
                    "fc2.weight": q8_2,
                    "fc2.SCB": scb_2,
                },
            )

            # 2. Pre-quantized 4-bit NF4 double-quant BNB checkpoint (dotted HF key layout)
            bnb4_dir = root / "bnb4"
            bnb4_dir.mkdir()
            q4_1 = quantize_linear_to_bnb4(w1, quant_type="nf4", blocksize=64, double_quant=True)
            q4_2 = quantize_linear_to_bnb4(w2, quant_type="fp4", blocksize=64, double_quant=False)
            (bnb4_dir / "config.json").write_text(
                json.dumps(
                    {
                        "vocab_size": 8,
                        "in_features": 16,
                        "out_features": 16,
                        "quantization_config": {
                            "quant_method": "bitsandbytes",
                            "load_in_4bit": True,
                            "bnb_4bit_quant_type": "nf4",
                            "bnb_4bit_use_double_quant": True,
                        },
                    }
                ),
                encoding="utf-8",
            )
            _write_safetensors(
                bnb4_dir / "model.safetensors",
                {
                    "embed.weight": emb,
                    "fc1.weight": q4_1["weight"],
                    "fc1.weight.absmax": q4_1["weight_absmax"],
                    "fc1.weight.quant_map": q4_1["weight_quant_map"],
                    "fc1.weight.nested_absmax": q4_1["weight_nested_absmax"],
                    "fc1.weight.nested_quant_map": q4_1["weight_nested_quant_map"],
                    "fc1.weight.quant_state.bitsandbytes__nf4": q4_1["weight_quant_state"],
                    "fc1.bias": b1,
                    "fc2.weight": q4_2["weight"],
                    "fc2.weight.absmax": q4_2["weight_absmax"],
                    "fc2.weight.quant_map": q4_2["weight_quant_map"],
                    "fc2.weight.quant_state.bitsandbytes__fp4": q4_2["weight_quant_state"],
                },
            )

            # 3. Full-precision checkpoint for on-the-fly load_in_4bit / load_in_8bit
            fp_dir = root / "fp"
            fp_dir.mkdir()
            (fp_dir / "config.json").write_text(
                json.dumps({"vocab_size": 8, "in_features": 16, "out_features": 16}),
                encoding="utf-8",
            )
            _write_safetensors(
                fp_dir / "model.safetensors",
                {"embed.weight": emb, "fc1.weight": w1, "fc1.bias": b1, "fc2.weight": w2},
            )

            x = torch.randn(2, 16, dtype=torch.float32)
            with (
                mock.patch.dict(sys.modules, {"transformers": _fake_transformers_module()}),
                LocalCluster(
                    num_workers=2,
                    device=Backend.CPU,
                    vram_budget=256 * 1024,
                    ram_budget=4 * 1024 * 1024,
                    nvme_cache_dir=str(root / "nvme"),
                    nvme_budget=4 * 1024 * 1024,
                ),
            ):
                # Pre-quantized 8-bit
                m8 = _from_pretrained_direct(_QuantTestModel, bnb8_dir)
                self.assertIsInstance(m8.fc1, DensorBNB8bitLinear)
                y8 = m8.fc1(x.to("densor:0")).cpu()
                y8_ref = F.linear(x, q8_1.float() * (scb_1.unsqueeze(1) / 127.0), b1)
                self.assertTrue(torch.allclose(y8, y8_ref, atol=1e-4))
                del m8

                # Pre-quantized 4-bit (NF4 double-quant + FP4 single-quant)
                m4 = _from_pretrained_direct(_QuantTestModel, bnb4_dir)
                self.assertIsInstance(m4.fc1, DensorBNB4bitLinear)
                self.assertTrue(m4.fc1.double_quant)
                self.assertEqual(m4.fc2.quant_type, "fp4")
                self.assertFalse(m4.fc2.double_quant)
                y4 = m4.fc1(x.to("densor:0")).cpu()
                y4_ref_cos = F.cosine_similarity(y4.reshape(-1), F.linear(x, w1, b1).reshape(-1), dim=0)
                self.assertGreater(float(y4_ref_cos.item()), 0.99)
                self.assertTrue(torch.allclose(y4, F.linear(x, w1, b1), atol=1.5))
                del m4

                # On-the-fly 8-bit
                m8_otf = _from_pretrained_direct(_QuantTestModel, fp_dir, load_in_8bit=True)
                self.assertIsInstance(m8_otf.fc1, DensorBNB8bitLinear)
                self.assertTrue(torch.allclose(m8_otf.fc1(x.to("densor:0")).cpu(), y8_ref, atol=1e-4))
                del m8_otf

                # On-the-fly 4-bit
                m4_otf = _from_pretrained_direct(_QuantTestModel, fp_dir, load_in_4bit=True)
                self.assertIsInstance(m4_otf.fc1, DensorBNB4bitLinear)
                y4_otf = m4_otf.fc1(x.to("densor:0")).cpu()
                y4_otf_cos = F.cosine_similarity(y4_otf.reshape(-1), F.linear(x, w1, b1).reshape(-1), dim=0)
                self.assertGreater(float(y4_otf_cos.item()), 0.99)
                self.assertTrue(torch.allclose(y4_otf, F.linear(x, w1, b1), atol=1.5))
                del m4_otf

    def test_gptq_v1_v2_gidx_and_awq_gemm_gemv(self) -> None:
        """Verify exact numerical parity for GPTQ (v1, v2, g_idx) and AWQ (gemm, gemv)."""
        torch.manual_seed(2)
        k, n, group = 16, 16, 8
        g_count = k // group
        w_int = torch.randint(0, 16, (k, n), dtype=torch.int32)
        z_raw = torch.randint(0, 14, (g_count, n), dtype=torch.int32)
        scales = (torch.rand((g_count, n), dtype=torch.float32) * 0.2 + 0.05).half()
        bias = torch.randn(n, dtype=torch.float16)
        g_idx = torch.tensor([i % g_count for i in range(k)], dtype=torch.int32)
        x = torch.randn(2, 3, k, dtype=torch.float32)

        q_gptq, z_gptq = _pack_gptq_4bit(w_int, z_raw)
        q_awq_gemm, z_awq_gemm = _pack_awq_gemm_4bit(w_int, z_raw)
        q_awq_gemv = _pack_awq_gemv_4bit(w_int.transpose(0, 1).contiguous())
        z_awq_gemv = z_raw.transpose(0, 1).contiguous()
        s_awq_gemv = scales.transpose(0, 1).contiguous()

        # Reference matrices
        z_v1_exp = (z_raw + 1).float()[g_idx.long()]
        s_gidx_exp = scales.float()[g_idx.long()]
        w_gptq_v1 = (w_int.float() - z_v1_exp) * s_gidx_exp
        ref_gptq_v1 = torch.matmul(x, w_gptq_v1) + bias.float()

        z_v2_exp = z_raw.float().repeat_interleave(group, dim=0)
        s_exp = scales.float().repeat_interleave(group, dim=0)
        w_gptq_v2 = (w_int.float() - z_v2_exp) * s_exp
        ref_gptq_v2 = torch.matmul(x, w_gptq_v2) + bias.float()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gptq_dir = root / "gptq"
            gptq_dir.mkdir()
            (gptq_dir / "config.json").write_text(
                json.dumps(
                    {
                        "vocab_size": 8,
                        "in_features": k,
                        "out_features": n,
                        "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": group},
                    }
                ),
                encoding="utf-8",
            )
            _write_safetensors(
                gptq_dir / "model.safetensors",
                {
                    "embed.weight": torch.randn(8, k),
                    "fc1.qweight": q_gptq,
                    "fc1.qzeros": z_gptq,
                    "fc1.scales": scales,
                    "fc1.g_idx": g_idx,
                    "fc1.bias": bias,
                    "fc2.qweight": q_gptq,
                    "fc2.qzeros": z_gptq,
                    "fc2.scales": scales,
                },
            )

            awq_dir = root / "awq"
            awq_dir.mkdir()
            (awq_dir / "config.json").write_text(
                json.dumps(
                    {
                        "vocab_size": 8,
                        "in_features": k,
                        "out_features": n,
                        "quantization_config": {
                            "quant_method": "awq",
                            "bits": 4,
                            "group_size": group,
                            "version": "gemm",
                        },
                    }
                ),
                encoding="utf-8",
            )
            _write_safetensors(
                awq_dir / "model.safetensors",
                {
                    "embed.weight": torch.randn(8, k),
                    "fc1.qweight": q_awq_gemm,
                    "fc1.qzeros": z_awq_gemm,
                    "fc1.scales": scales,
                    "fc1.bias": bias,
                    "fc2.qweight": q_awq_gemm,
                    "fc2.qzeros": z_awq_gemm,
                    "fc2.scales": scales,
                },
            )

            with (
                mock.patch.dict(sys.modules, {"transformers": _fake_transformers_module()}),
                LocalCluster(
                    num_workers=2,
                    device=Backend.CPU,
                    vram_budget=256 * 1024,
                    ram_budget=4 * 1024 * 1024,
                    nvme_cache_dir=str(root / "nvme"),
                    nvme_budget=4 * 1024 * 1024,
                ),
            ):
                mg1 = _from_pretrained_direct(_QuantTestModel, gptq_dir)
                self.assertIsInstance(mg1.fc1, DensorGPTQLinear)
                yg1 = mg1.fc1(x.to("densor:0")).cpu()
                self.assertTrue(torch.allclose(yg1, ref_gptq_v1, atol=1e-4, rtol=1e-4))
                del mg1

                mg2 = _from_pretrained_direct(
                    _QuantTestModel,
                    gptq_dir,
                    quantization_config={
                        "quant_method": "gptq",
                        "bits": 4,
                        "group_size": group,
                        "checkpoint_format": "gptq_v2",
                    },
                )
                self.assertEqual(mg2.fc2.checkpoint_format, "gptq_v2")
                yg2 = mg2.fc2(x.to("densor:0")).cpu()
                self.assertTrue(torch.allclose(yg2, ref_gptq_v2 - bias.float(), atol=1e-4, rtol=1e-4))
                del mg2

                ma = _from_pretrained_direct(_QuantTestModel, awq_dir)
                self.assertIsInstance(ma.fc1, DensorAWQLinear)
                ya = ma.fc1(x.to("densor:0")).cpu()
                self.assertTrue(torch.allclose(ya, ref_gptq_v2, atol=1e-4, rtol=1e-4))
                del ma

                # Direct AWQ gemv parity check on densor:0
                gemv = DensorAWQLinear(k, n, bits=4, group_size=group, version="gemv", bias=True, scales_dtype=torch.float16)
                gemv.qweight = q_awq_gemv.to("densor:0")  # type: ignore[assignment]
                gemv.qzeros = z_awq_gemv.to("densor:0")  # type: ignore[assignment]
                gemv.scales = s_awq_gemv.to("densor:0")  # type: ignore[assignment]
                gemv.bias = torch.nn.Parameter(bias.to("densor:0"), requires_grad=False)
                ygv = gemv(x.to("densor:0")).cpu()
                self.assertTrue(torch.allclose(ygv, ref_gptq_v2, atol=1e-4, rtol=1e-4))


class PeftLoraTests(unittest.TestCase):
    """Tests for PEFT/LoRA loading, QLoRA, multi-adapter routing, and peft hook."""

    def tearDown(self) -> None:
        """Reset HF/peft hooks and runtime state."""
        densor.disable_hf()
        _reset_runtime()

    def test_lora_from_pretrained_qlora_multi_adapter_and_routing(self) -> None:
        """Verify LoRA auto-detection, QLoRA over FP8, multi-adapter, merge, and worker routing."""
        torch.manual_seed(3)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_dir = root / "base"
            base_dir.mkdir()
            w1 = torch.randn(12, 12)
            b1 = torch.randn(12)
            w2 = torch.randn(12, 12)
            emb = torch.randn(8, 12)
            (base_dir / "config.json").write_text(
                json.dumps({"vocab_size": 8, "in_features": 12, "out_features": 12}),
                encoding="utf-8",
            )
            _write_safetensors(
                base_dir / "model.safetensors",
                {"embed.weight": emb, "fc1.weight": w1, "fc1.bias": b1, "fc2.weight": w2},
            )

            adp1_dir = root / "adp1"
            adp1_dir.mkdir()
            a1 = torch.randn(4, 12)
            b_1 = torch.randn(12, 4)
            (adp1_dir / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "base_model_name_or_path": str(base_dir),
                        "r": 4,
                        "lora_alpha": 8,
                        "target_modules": ["fc1", "fc2"],
                    }
                ),
                encoding="utf-8",
            )
            _write_safetensors(
                adp1_dir / "adapter_model.safetensors",
                {
                    "base_model.model.fc1.lora_A.weight": a1,
                    "base_model.model.fc1.lora_B.weight": b_1,
                    "base_model.model.fc2.lora_A.weight": a1,
                    "base_model.model.fc2.lora_B.weight": b_1,
                },
            )

            adp2_dir = root / "adp2"
            adp2_dir.mkdir()
            a2 = torch.randn(2, 12)
            b_2 = torch.randn(12, 2)
            (adp2_dir / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "base_model_name_or_path": str(base_dir),
                        "r": 2,
                        "lora_alpha": 4,
                        "target_modules": ["fc1"],
                    }
                ),
                encoding="utf-8",
            )
            _write_safetensors(
                adp2_dir / "adapter_model.safetensors",
                {
                    "base_model.model.fc1.lora_A.adp2.weight": a2,
                    "base_model.model.fc1.lora_B.adp2.weight": b_2,
                },
            )

            # FP8 quantized base for QLoRA test
            fp8_dir = root / "fp8_base"
            fp8_dir.mkdir()
            q1, s1 = quantize_linear_to_fp8(w1, block_size=None)
            q2, s2 = quantize_linear_to_fp8(w2, block_size=None)
            (fp8_dir / "config.json").write_text(
                json.dumps(
                    {
                        "vocab_size": 8,
                        "in_features": 12,
                        "out_features": 12,
                        "quantization_config": {"quant_method": "fp8"},
                    }
                ),
                encoding="utf-8",
            )
            _write_safetensors(
                fp8_dir / "model.safetensors",
                {
                    "embed.weight": emb,
                    "fc1.weight": q1,
                    "fc1.weight_scale_inv": s1,
                    "fc1.bias": b1,
                    "fc2.weight": q2,
                    "fc2.weight_scale_inv": s2,
                },
            )

            x = torch.randn(2, 12)
            ref_base = F.linear(x, w1, b1)
            ref_a1 = ref_base + 2.0 * (x @ a1.t() @ b_1.t())
            ref_a2 = ref_base + 2.0 * (x @ a2.t() @ b_2.t())

            with (
                mock.patch.dict(sys.modules, {"transformers": _fake_transformers_module()}),
                LocalCluster(
                    num_workers=2,
                    device=Backend.CPU,
                    vram_budget=256 * 1024,
                    ram_budget=4 * 1024 * 1024,
                    nvme_cache_dir=str(root / "nvme"),
                    nvme_budget=4 * 1024 * 1024,
                ),
            ):
                # 1. Heterogeneous LoRA parameter routing matches base module worker/device.
                dm = {"embed": "cpu", "fc1": "densor:worker:0", "fc2": "densor:worker:1"}
                model = _from_pretrained_direct(_QuantTestModel, adp1_dir, device_map=dm)
                self.assertIsInstance(model.fc1, DensorLoraLinear)
                self.assertIsInstance(model.fc2, DensorLoraLinear)
                self.assertEqual(densor.RUNTIME.get_tensor_worker_idx(model.fc1.base_layer.weight), 0)
                self.assertEqual(densor.RUNTIME.get_tensor_worker_idx(model.fc1.lora_A["default"].weight), 0)
                self.assertEqual(densor.RUNTIME.get_tensor_worker_idx(model.fc1.lora_B["default"].weight), 0)
                self.assertEqual(densor.RUNTIME.get_tensor_worker_idx(model.fc2.lora_A["default"].weight), 1)
                self.assertTrue(torch.allclose(model.fc1(x.to("densor:0")).cpu(), ref_a1, atol=1e-4))

                # 2. Multi-adapter switch + disable/enable + merge_and_unload
                model.load_adapter(adp2_dir, adapter_name="adp2")
                model.set_adapter("adp2")
                self.assertTrue(torch.allclose(model.fc1(x.to("densor:0")).cpu(), ref_a2, atol=1e-4))
                model.disable_adapters()
                self.assertTrue(torch.allclose(model.fc1(x.to("densor:0")).cpu(), ref_base, atol=1e-4))
                model.enable_adapters()
                model.set_adapter("default")
                model.merge_and_unload(["default"])
                self.assertIsInstance(model.fc1, torch.nn.Linear)
                self.assertTrue(torch.allclose(model.fc1(x.to("densor:0")).cpu(), ref_a1, atol=1e-4))
                del model

                # 3. QLoRA over FP8 base model (merge rejected cleanly)
                q_model = _from_pretrained_direct(_QuantTestModel, fp8_dir, device_map="densor:0")
                load_lora_adapter(q_model, adp1_dir)
                self.assertIsInstance(q_model.fc1, DensorLoraLinear)
                self.assertTrue(q_model.fc1.is_quantized_base())
                y_q = q_model.fc1(x.to("densor:0")).cpu()
                ref_fp8 = F.linear(x, q1.float() * s1, b1) + 2.0 * (x @ a1.t() @ b_1.t())
                self.assertTrue(torch.allclose(y_q, ref_fp8, atol=1e-3))
                with self.assertRaises(ValueError):
                    q_model.fc1.merge()
                del q_model

    def test_peft_hook_install_routing_and_restore(self) -> None:
        """Verify enable_hf() installs peft hooks, routes densor, passes non-densor, and restores."""
        calls: list[str] = []
        peft_mod: Any = ModuleType("peft")
        peft_auto: Any = ModuleType("peft.auto")

        class PeftModel:
            """Fake PeftModel."""

            @classmethod
            def from_pretrained(cls, model: Any, model_id: Any, *args: Any, **kwargs: Any) -> str:
                """Record non-densor call."""
                _ = cls, model, model_id, args, kwargs
                calls.append("orig_peft")
                return "orig_peft"

        class _BaseAutoPeftModel:
            """Fake AutoPeftModel base."""

            @classmethod
            def from_pretrained(cls, model_id: Any, *args: Any, **kwargs: Any) -> str:
                """Record non-densor auto peft call."""
                _ = cls, model_id, args, kwargs
                calls.append("orig_auto_peft")
                return "orig_auto_peft"

        peft_mod.PeftModel = PeftModel
        peft_auto._BaseAutoPeftModel = _BaseAutoPeftModel
        tf_mod: Any = _fake_transformers_module()
        tf_mod.AutoModelForCausalLM = _QuantTestModel
        tf_mod.PreTrainedModel = _QuantTestModel

        orig_peft_desc = PeftModel.__dict__["from_pretrained"]
        orig_auto_desc = _BaseAutoPeftModel.__dict__["from_pretrained"]

        with mock.patch.dict(sys.modules, {"peft": peft_mod, "peft.auto": peft_auto, "transformers": tf_mod}):
            self.assertTrue(hf_compat.install_peft_hook())
            self.assertTrue(densor.is_peft_enabled())
            self.assertEqual(PeftModel.from_pretrained(torch.nn.Linear(2, 2), "adp"), "orig_peft")
            self.assertEqual(_BaseAutoPeftModel.from_pretrained("adp", device_map="cpu"), "orig_auto_peft")
            with (
                mock.patch.object(hf_compat, "load_lora_adapter", return_value="densor_lora") as m_lora,
                mock.patch.object(hf_compat, "load_peft_from_pretrained", return_value="densor_auto") as m_auto,
            ):
                self.assertEqual(
                    PeftModel.from_pretrained(torch.nn.Linear(2, 2), "adp", device_map="densor:0"),
                    "densor_lora",
                )
                self.assertEqual(_BaseAutoPeftModel.from_pretrained("adp", device_map="densor:0"), "densor_auto")
                m_lora.assert_called_once()
                m_auto.assert_called_once()
            self.assertTrue(densor.disable_hf())
            self.assertFalse(densor.is_peft_enabled())
            self.assertIs(PeftModel.__dict__["from_pretrained"], orig_peft_desc)
            self.assertIs(_BaseAutoPeftModel.__dict__["from_pretrained"], orig_auto_desc)


class HeterogeneousDeviceMapTests(unittest.TestCase):
    """Tests for mixed densor/worker/cpu/disk placement and auto map inference."""

    def tearDown(self) -> None:
        """Reset HF hooks and runtime state."""
        densor.disable_hf()
        _reset_runtime()

    def test_mixed_cpu_worker_unified_disk_and_tied_weights(self) -> None:
        """Place 5 layers across cpu, worker 0, worker 1, unified densor:0, and disk offload."""
        torch.manual_seed(4)
        d = 8
        vocab = 10
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = root / "hetero"
            ckpt.mkdir()
            state_cpu = {
                "embed.weight": torch.randn(vocab, d),
                "layer0.weight": torch.randn(d, d),
                "layer0.bias": torch.randn(d),
                "layer1.weight": torch.randn(d, d),
                "layer1.bias": torch.randn(d),
                "layer2.weight": torch.randn(d, d),
                "layer2.bias": torch.randn(d),
                "head.weight": torch.randn(vocab, d),
            }
            (ckpt / "config.json").write_text(
                json.dumps({"hidden_size": d, "vocab_size": vocab}),
                encoding="utf-8",
            )
            _write_safetensors(ckpt / "model.safetensors", state_cpu)

            ref = _HeteroBlockModel(_FakeConfig({"hidden_size": d, "vocab_size": vocab}))
            ref.load_state_dict(state_cpu)
            ref.eval()
            ids = torch.tensor([[1, 3, 5]], dtype=torch.long)
            with torch.no_grad():
                ref_out = ref(ids)

            dm = {
                "embed": "cpu",
                "layer0": "densor:worker:0",
                "layer1": "densor:worker:1",
                "layer2": "densor:0",
                "head": "disk",
            }
            with (
                mock.patch.dict(sys.modules, {"transformers": _fake_transformers_module()}),
                LocalCluster(
                    num_workers=2,
                    device=Backend.CPU,
                    vram_budget=256 * 1024,
                    ram_budget=4 * 1024 * 1024,
                    nvme_cache_dir=str(root / "nvme"),
                    nvme_budget=4 * 1024 * 1024,
                ),
            ):
                model = _from_pretrained_direct(_HeteroBlockModel, ckpt, device_map=dm)
                self.assertEqual(model.embed.weight.device.type, Backend.CPU)
                self.assertEqual(densor.RUNTIME.get_tensor_worker_idx(model.layer0.weight), 0)
                self.assertEqual(densor.RUNTIME.get_tensor_worker_idx(model.layer1.weight), 1)
                self.assertIsNone(densor.RUNTIME.get_tensor_worker_idx(model.layer2.weight))
                self.assertEqual(model.layer2.weight.device.type, Backend.DENSOR)
                self.assertEqual(model.head.weight.device.type, Backend.META)
                storages_before = len(densor.RUNTIME._storages)

                with torch.no_grad():
                    out = model(ids)
                self.assertTrue(torch.allclose(out.cpu(), ref_out, atol=1e-4, rtol=1e-4))
                # Disk-offloaded head returns to meta and frees temporary shards after forward.
                self.assertEqual(model.head.weight.device.type, Backend.META)
                del out
                gc.collect()
                densor.RUNTIME.sweep_freed()
                self.assertEqual(len(densor.RUNTIME._storages), storages_before)

                # Verify cross-device tied weights clone cleanly instead of sharing pointers.
                tied_ckpt = root / "tied"
                tied_ckpt.mkdir()
                (tied_ckpt / "config.json").write_text(
                    json.dumps({"hidden_size": d, "vocab_size": vocab}),
                    encoding="utf-8",
                )
                _write_safetensors(tied_ckpt / "model.safetensors", {"embed.weight": state_cpu["embed.weight"]})
                tied_m = _from_pretrained_direct(
                    _TiedHeteroModel,
                    tied_ckpt,
                    device_map={"embed": "cpu", "lm_head": "densor:0"},
                )
                self.assertEqual(tied_m.embed.weight.device.type, Backend.CPU)
                self.assertEqual(tied_m.lm_head.weight.device.type, Backend.DENSOR)
                self.assertTrue(
                    torch.allclose(tied_m(ids).cpu(), F.linear(F.embedding(ids, state_cpu["embed.weight"]), state_cpu["embed.weight"]), atol=1e-4)
                )

                # Auto map inference with mixed max_memory
                with torch.device(Backend.META):
                    meta_m = _HeteroBlockModel(_FakeConfig({"hidden_size": d, "vocab_size": vocab}))
                inferred = infer_heterogeneous_device_map(meta_m, {"densor:0": 600, "cpu": 600, "disk": "1MiB"})
                self.assertIn("densor:0", inferred.values())
                self.assertIn("disk", inferred.values())

                # Out-of-range worker raises ValueError and leaves zero leaked shards.
                del model, tied_m
                gc.collect()
                densor.RUNTIME.sweep_freed()
                with self.assertRaises(ValueError):
                    _from_pretrained_direct(
                        _HeteroBlockModel,
                        ckpt,
                        device_map={"embed": "cpu", "layer0": "densor:worker:99", "layer1": "densor:0", "layer2": "densor:0", "head": "cpu"},
                    )
                self.assertEqual(len(densor.RUNTIME._storages), 0)

    def test_disk_offload_store_materialized_and_temp_cleanup(self) -> None:
        """Verify DensorDiskOffloadStore persists and reloads materialized tensors cleanly."""
        store = DensorDiskOffloadStore()
        t = torch.randn(4, 5)
        store.store_tensor("layer.weight", t)
        self.assertTrue(store.has_key("layer.weight"))
        reloaded = store.load_tensor("layer.weight", "cpu")
        self.assertTrue(torch.equal(t, reloaded))
        store.close()
        self.assertFalse(store.has_key("layer.weight"))


class LegacyBinLoaderTests(unittest.TestCase):
    """Tests for safe metadata inspection and streamed legacy ``.bin`` checkpoint loading."""

    def tearDown(self) -> None:
        """Reset HF hooks and runtime state."""
        densor.disable_hf()
        _reset_runtime()

    def test_single_sharded_heterogeneous_and_quantized_bin_loading(self) -> None:
        """Stream single and sharded ``.bin`` checkpoints onto densor, cpu, and disk offload."""
        torch.manual_seed(5)
        d = 8
        vocab = 10
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = root / "legacy"
            ckpt.mkdir()
            state = {
                "embed.weight": torch.randn(vocab, d),
                "layer0.weight": torch.randn(d, d),
                "layer0.bias": torch.randn(d),
                "layer1.weight": torch.randn(d, d),
                "layer1.bias": torch.randn(d),
                "layer2.weight": torch.randn(d, d),
                "layer2.bias": torch.randn(d),
                "head.weight": torch.randn(vocab, d),
            }
            (ckpt / "config.json").write_text(
                json.dumps({"hidden_size": d, "vocab_size": vocab}),
                encoding="utf-8",
            )
            shard1 = {k: state[k] for k in ("embed.weight", "layer0.weight", "layer0.bias", "layer1.weight")}
            shard2 = {k: state[k] for k in ("layer1.bias", "layer2.weight", "layer2.bias", "head.weight")}
            torch.save(shard1, str(ckpt / "pytorch_model-00001-of-00002.bin"))
            torch.save(shard2, str(ckpt / "pytorch_model-00002-of-00002.bin"))
            (ckpt / "pytorch_model.bin.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            **{k: "pytorch_model-00001-of-00002.bin" for k in shard1},
                            **{k: "pytorch_model-00002-of-00002.bin" for k in shard2},
                        }
                    }
                ),
                encoding="utf-8",
            )
            paths = resolve_legacy_checkpoint_paths(ckpt)
            metas, all_zip = inspect_legacy_checkpoint(paths)
            self.assertTrue(all_zip)
            self.assertEqual(len(metas), len(state))
            self.assertTrue(any(m.data_file_offset is not None for m in metas))

            ref = _HeteroBlockModel(_FakeConfig({"hidden_size": d, "vocab_size": vocab}))
            ref.load_state_dict(state)
            ref.eval()
            ids = torch.tensor([[0, 2, 4]], dtype=torch.long)
            with torch.no_grad():
                ref_out = ref(ids)

            with (
                mock.patch.dict(sys.modules, {"transformers": _fake_transformers_module()}),
                LocalCluster(
                    num_workers=2,
                    device=Backend.CPU,
                    vram_budget=256 * 1024,
                    ram_budget=4 * 1024 * 1024,
                    nvme_cache_dir=str(root / "nvme"),
                    nvme_budget=4 * 1024 * 1024,
                ),
            ):
                model = _from_pretrained_direct(
                    _HeteroBlockModel,
                    ckpt,
                    use_safetensors=False,
                    device_map={
                        "embed": "cpu",
                        "layer0": "densor:worker:0",
                        "layer1": "densor:worker:1",
                        "layer2": "densor:0",
                        "head": "disk",
                    },
                )
                with torch.no_grad():
                    out = model(ids)
                self.assertTrue(torch.allclose(out.cpu(), ref_out, atol=1e-4, rtol=1e-4))
                self.assertEqual(model.head.weight.device.type, Backend.META)
                del model

                # dtype cast on uniform legacy load
                m_fp16 = _from_pretrained_direct(
                    _HeteroBlockModel,
                    ckpt,
                    use_safetensors=False,
                    dtype=torch.float16,
                    device_map="densor:0",
                )
                self.assertEqual(m_fp16.layer0.weight.dtype, torch.float16)
                self.assertTrue(torch.allclose(m_fp16.layer0.weight.cpu().float(), state["layer0.weight"], atol=1e-2))
                del m_fp16

    def test_malicious_pickle_and_index_traversal_rejected(self) -> None:
        """Reject arbitrary pickle globals and path traversal in legacy index JSON."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            marker = root / "pwned"
            evil = root / "evil.bin"

            class _Exploit:
                """Pickle payload attempting to invoke os.system."""

                def __reduce__(self) -> tuple[Any, tuple[str]]:
                    import os

                    return os.system, (f"touch {marker}",)

            buf = io.BytesIO()
            pickle.dump({"x": _Exploit()}, buf)
            with zipfile.ZipFile(evil, "w") as zf:
                zf.writestr("archive/data.pkl", buf.getvalue())

            with self.assertRaises(ValueError):
                inspect_legacy_checkpoint([evil])
            self.assertFalse(marker.exists())

            bad_idx = root / "pytorch_model.bin.index.json"
            bad_idx.write_text(json.dumps({"weight_map": {"w": "../escape.bin"}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                resolve_legacy_checkpoint_paths(bad_idx)


class PlacementHelpersTests(unittest.TestCase):
    """Unit tests for device target parsing and prefix resolution helpers."""

    def test_sharded_index_accepts_only_blobs_of_its_own_hf_cache(self) -> None:
        """Verify per-model and shared cache blobs load, and links to other files do not."""
        with tempfile.TemporaryDirectory() as td:
            hub = Path(td).resolve() / "hub"
            repo = hub / "models--org--m"
            snapshot = repo / "snapshots" / "rev"
            targets = {
                "model": repo / "blobs" / "a1",
                "shared": hub / "blobs" / "b2" / "b2c3",
                "other_model": hub / "models--org--n" / "blobs" / "a1",
                "outside": Path(td).resolve() / "blobs" / "c3" / "c3d4",
                "too_deep": hub / "blobs" / "d4" / "x" / "d4e5",
            }
            snapshot.mkdir(parents=True)
            for name, target in targets.items():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"x")
                for suffix, resolve in ((".safetensors", _files_from_index), (".bin", resolve_legacy_checkpoint_paths)):
                    link = snapshot / f"{name}{suffix}"
                    link.symlink_to(target)
                    index = snapshot / f"{name}{suffix}.index.json"
                    index.write_text(json.dumps({"weight_map": {"w": link.name}}), encoding="utf-8")
                    with self.subTest(target=name, suffix=suffix):
                        if name in ("model", "shared"):
                            self.assertEqual([Path(f).name for f in resolve(index)], [link.name])
                        else:
                            with self.assertRaises(ValueError):
                                resolve(index)

    def test_parse_and_prefix_matching(self) -> None:
        """Verify worker pinning target parsing and longest-prefix resolution."""
        t0 = parse_device_target("densor:worker:0")
        self.assertEqual(t0.kind, DeviceTargetKind.DENSOR_WORKER)
        self.assertEqual(t0.worker_spec, 0)
        t_named = parse_device_target("densor:worker:cuda-w1")
        self.assertEqual(t_named.kind, DeviceTargetKind.DENSOR_WORKER)
        self.assertEqual(t_named.worker_spec, "cuda-w1")
        t_int = parse_device_target(0)
        self.assertEqual(t_int.canonical, "cuda:0")
        with self.assertRaises(ValueError):
            parse_device_target("densor:worker:")
        with self.assertRaises(ValueError):
            parse_device_target("meta")

        dm = normalize_densor_device_map({"": "densor:0", "model.layers.0": "densor:worker:0", "model.layers.0.mlp": "cpu"})
        self.assertEqual(resolve_key_target("model.layers.0.mlp.weight", dm).kind, DeviceTargetKind.CPU)
        self.assertEqual(resolve_key_target("model.layers.0.attn.weight", dm).kind, DeviceTargetKind.DENSOR_WORKER)
        self.assertEqual(resolve_key_target("model.layers.2.weight", dm).kind, DeviceTargetKind.DENSOR)


if __name__ == "__main__":
    unittest.main()
