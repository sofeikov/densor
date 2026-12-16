"""Tests for HuggingFace ``transformers`` / ``accelerate`` densor compatibility hooks."""

from __future__ import annotations

import gc
import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest import mock

import torch

import densor
from densor import hf_compat
from densor.enums import Backend
from densor.hf_compat import (
    canonical_densor_device,
    is_densor_device_spec,
    normalize_densor_device_map,
)
from densor.judge.cluster import LocalCluster
from densor.safetensors_loader import load_and_assign_into_model, resolve_safetensors_paths

_SAFETENSORS_DTYPES: dict[torch.dtype, str] = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float64: "F64",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}


def _write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    """Write tensors in safetensors format to ``path``.

    Args:
        path: Destination file path.
        tensors: Mapping of tensor names to CPU tensors.
    """
    header: dict[str, Any] = {}
    data = bytearray()
    for name, tensor in tensors.items():
        raw_tensor = tensor.detach().cpu().contiguous()
        raw = b"" if raw_tensor.numel() == 0 else raw_tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        header[name] = {
            "dtype": _SAFETENSORS_DTYPES[tensor.dtype],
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


def _make_fake_hf_modules() -> tuple[dict[str, Any], dict[str, Any]]:
    """Create fake transformers/accelerate modules for deterministic patch tests.

    Returns:
        Tuple of ``(modules_by_name, call_log)``.
    """
    calls: dict[str, Any] = {"from_pretrained": [], "accelerate": []}
    transformers_mod: Any = ModuleType("transformers")

    class PreTrainedModel:
        @classmethod
        def from_pretrained(cls, path: str, *args: Any, **kwargs: Any) -> Any:
            calls["from_pretrained"].append((cls, path, args, dict(kwargs)))
            return "orig"

    transformers_mod.PreTrainedModel = PreTrainedModel

    accelerate_mod: Any = ModuleType("accelerate")
    accelerate_mod.__path__ = []
    accelerate_utils: Any = ModuleType("accelerate.utils")
    accelerate_utils.__path__ = []
    accelerate_modeling: Any = ModuleType("accelerate.utils.modeling")
    accelerate_modeling.__path__ = []
    accelerate_big: Any = ModuleType("accelerate.big_modeling")
    accelerate_big.__path__ = []

    def normalize_device(device: Any) -> Any:
        calls["accelerate"].append(("normalize_device", device))
        return device

    def set_module_tensor_to_device(module: Any, tensor_name: str, device: Any, *args: Any, **kwargs: Any) -> Any:
        calls["accelerate"].append(("set_module_tensor_to_device", device))
        return "set"

    def get_max_memory(max_memory: dict[Any, Any] | None = None) -> dict[Any, Any]:
        calls["accelerate"].append(("get_max_memory", max_memory))
        return dict(max_memory or {})

    def load_checkpoint_in_model(
        model: Any,
        checkpoint: Any,
        device_map: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        calls["accelerate"].append(("load_checkpoint_in_model", device_map))
        return "orig_load"

    def dispatch_model(model: Any, device_map: Any, *args: Any, **kwargs: Any) -> Any:
        calls["accelerate"].append(("dispatch_model", device_map))
        return "orig_dispatch"

    def load_checkpoint_and_dispatch(
        model: Any,
        checkpoint: Any,
        device_map: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        calls["accelerate"].append(("load_checkpoint_and_dispatch", device_map))
        return "orig_load_dispatch"

    for name, fn in (
        ("normalize_device", normalize_device),
        ("set_module_tensor_to_device", set_module_tensor_to_device),
        ("get_max_memory", get_max_memory),
        ("load_checkpoint_in_model", load_checkpoint_in_model),
    ):
        setattr(accelerate_modeling, name, fn)
        setattr(accelerate_utils, name, fn)
    accelerate_big.dispatch_model = dispatch_model
    accelerate_big.load_checkpoint_in_model = load_checkpoint_in_model
    accelerate_big.load_checkpoint_and_dispatch = load_checkpoint_and_dispatch
    accelerate_utils.dispatch_model = dispatch_model
    accelerate_utils.load_checkpoint_in_model = load_checkpoint_in_model
    accelerate_utils.load_checkpoint_and_dispatch = load_checkpoint_and_dispatch
    accelerate_mod.utils = accelerate_utils
    accelerate_utils.modeling = accelerate_modeling
    accelerate_mod.big_modeling = accelerate_big

    return (
        {
            "transformers": transformers_mod,
            "accelerate": accelerate_mod,
            "accelerate.utils": accelerate_utils,
            "accelerate.utils.modeling": accelerate_modeling,
            "accelerate.big_modeling": accelerate_big,
        },
        calls,
    )


class HFDeviceSpecTests(unittest.TestCase):
    """Unit tests for densor device/device-map normalization."""

    def test_device_spec_normalization_and_map_validation(self) -> None:
        """Accept canonical densor specs and reject invalid indices or mixed maps."""
        self.assertTrue(is_densor_device_spec("densor"))
        self.assertTrue(is_densor_device_spec("densor:0"))
        self.assertTrue(is_densor_device_spec(torch.device("densor:0")))
        self.assertFalse(is_densor_device_spec("cuda:0"))
        self.assertEqual(canonical_densor_device("densor"), torch.device("densor:0"))
        self.assertEqual(canonical_densor_device("densor:0"), torch.device("densor:0"))
        self.assertEqual(canonical_densor_device(torch.device("densor")), torch.device("densor:0"))
        with self.assertRaises(ValueError):
            canonical_densor_device("densor:1")
        self.assertEqual(normalize_densor_device_map("densor:0"), {"": "densor:0"})
        self.assertEqual(
            normalize_densor_device_map({"model.embed": "densor", "lm_head": torch.device("densor:0")}),
            {"model.embed": "densor:0", "lm_head": "densor:0"},
        )
        with self.assertRaises(ValueError):
            normalize_densor_device_map({"model.embed": "densor:0", "lm_head": "cpu"})
        with self.assertRaises(ValueError):
            normalize_densor_device_map({"": "densor:1"})


class HFCompatPatchTests(unittest.TestCase):
    """Tests for idempotent transformers/accelerate hook installation with fake modules."""

    def setUp(self) -> None:
        """Reset hf_compat global installation flags before each test."""
        hf_compat._TRANSFORMERS_INSTALLED = False
        hf_compat._ACCELERATE_INSTALLED = False

    def tearDown(self) -> None:
        """Reset hf_compat global installation flags after each test."""
        hf_compat._TRANSFORMERS_INSTALLED = False
        hf_compat._ACCELERATE_INSTALLED = False

    def test_enable_hf_idempotent_pass_through_and_direct_routing(self) -> None:
        """Wrap once, preserve non-densor calls, and route densor calls to direct loader."""
        modules, calls = _make_fake_hf_modules()
        with mock.patch.dict(sys.modules, modules):
            self.assertTrue(densor.enable_hf())
            self.assertTrue(densor.enable_hf())
            self.assertTrue(densor.is_hf_enabled())
            self.assertTrue(densor.is_accelerate_enabled())
            transformers_mod = modules["transformers"]
            model_cls = transformers_mod.PreTrainedModel
            wrapped_cm = model_cls.__dict__["from_pretrained"]
            wrapped_fn = getattr(wrapped_cm, "__func__", wrapped_cm)
            self.assertTrue(getattr(wrapped_fn, "_densor_safetensors_hook", False))
            result = model_cls.from_pretrained("some/repo", device_map="cpu", dtype=torch.float16)
            self.assertEqual(result, "orig")
            self.assertEqual(len(calls["from_pretrained"]), 1)
            _, _, _, passed_kwargs = calls["from_pretrained"][0]
            self.assertEqual(passed_kwargs["device_map"], "cpu")
            self.assertEqual(passed_kwargs["dtype"], torch.float16)

            with mock.patch.object(hf_compat, "_from_pretrained_direct", return_value="direct") as direct:
                routed = model_cls.from_pretrained("some/repo", device_map={"": "densor:0"})
                self.assertEqual(routed, "direct")
                direct.assert_called_once()
                mixed_result = model_cls.from_pretrained("some/repo", device_map="cpu")
                self.assertEqual(mixed_result, "orig")
            with self.assertRaises(ValueError):
                model_cls.from_pretrained("some/repo", device_map={"": "densor:0", "x": "cpu"})

    def test_accelerate_wrappers_normalize_and_preserve_non_densor(self) -> None:
        """Exercise accelerate wrappers for densor and non-densor calls."""
        modules, calls = _make_fake_hf_modules()
        with mock.patch.dict(sys.modules, modules):
            self.assertTrue(hf_compat.install_accelerate_hook())
            modeling = modules["accelerate.utils.modeling"]
            big = modules["accelerate.big_modeling"]

            normalized = modeling.normalize_device("densor")  # type: ignore[attr-defined]
            self.assertEqual(normalized, torch.device("densor:0"))
            self.assertEqual(modeling.normalize_device("cpu"), "cpu")  # type: ignore[attr-defined]

            modeling.set_module_tensor_to_device(torch.nn.Linear(2, 2), "weight", "densor:0")  # type: ignore[attr-defined]
            set_call = [c for c in calls["accelerate"] if c[0] == "set_module_tensor_to_device"][-1]
            self.assertEqual(set_call[1], torch.device("densor:0"))
            with self.assertRaises(ValueError):
                modeling.set_module_tensor_to_device(torch.nn.Linear(2, 2), "weight", "densor:1")  # type: ignore[attr-defined]

            mem = modeling.get_max_memory({"densor:0": "2GiB", "cpu": "1GiB"})  # type: ignore[attr-defined]
            self.assertEqual(mem["densor:0"], 2 * 1024**3)
            self.assertEqual(mem["cpu"], 1024**3)
            self.assertEqual(modeling.get_max_memory({"cpu": "1GiB"}), {"cpu": "1GiB"})  # type: ignore[attr-defined]

            empty = torch.nn.Module()
            self.assertIs(big.dispatch_model(empty, {"": "densor:0"}), empty)  # type: ignore[attr-defined]
            with self.assertRaises(ValueError):
                big.dispatch_model(empty, {"": "densor:0", "x": "cpu"})  # type: ignore[attr-defined]
            self.assertEqual(big.dispatch_model(empty, {"": "cpu"}), "orig_dispatch")  # type: ignore[attr-defined]

            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "model.safetensors"
                _write_safetensors(path, {"w": torch.ones(2, 2)})
                with mock.patch.object(hf_compat, "load_and_assign_into_model", return_value=([], [])) as loader:
                    result = modeling.load_checkpoint_in_model(empty, path, {"": "densor:0"}, strict=True)  # type: ignore[attr-defined]
                    self.assertIsNone(result)
                    loader.assert_called_once()
                    self.assertTrue(loader.call_args.kwargs["finalize"])
                    self.assertTrue(loader.call_args.kwargs["strict"])
                self.assertEqual(big.load_checkpoint_in_model(empty, path, {"": "cpu"}), "orig_load")  # type: ignore[attr-defined]

                dispatched = big.load_checkpoint_and_dispatch(empty, str(path), "densor:0")  # type: ignore[attr-defined]
                self.assertEqual(dispatched, "orig_load_dispatch")
                dispatch_call = [c for c in calls["accelerate"] if c[0] == "load_checkpoint_and_dispatch"][-1]
                self.assertEqual(dispatch_call[1], {"": "densor:0"})


class _TinyMetaModel(torch.nn.Module):
    """Small meta model with tied weights and a missing non-persistent buffer."""

    counter: torch.Tensor
    inv_freq: torch.Tensor

    def __init__(self) -> None:
        """Create meta parameters and buffers mirroring a HuggingFace model."""
        super().__init__()
        self.linear = torch.nn.Linear(4, 3, bias=True, device="meta")
        self.lm_head = torch.nn.Linear(4, 3, bias=False, device="meta")
        self.register_buffer("counter", torch.empty((2,), dtype=torch.int64, device="meta"))
        self.register_buffer("inv_freq", torch.empty((2,), dtype=torch.float32, device="meta"), persistent=False)
        self.initialized = False

    def tie_weights(self) -> None:
        """Tie the output head weight to the input linear weight."""
        self.lm_head.weight = self.linear.weight

    def initialize_weights(self) -> None:
        """Populate the missing non-persistent buffer like HF's initialize_weights."""
        self.inv_freq.fill_(1.0)
        self.initialized = True


class DirectLoaderFinalizationTests(unittest.TestCase):
    """Integration tests for direct safetensors assignment/finalization on a LocalCluster."""

    def tearDown(self) -> None:
        """Reset runtime state between tests."""
        _reset_runtime()

    def test_meta_model_assignment_tied_weights_buffers_and_dtype(self) -> None:
        """Assign loaded densor tensors, initialize missing buffers, and migrate all to densor."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root / "model.safetensors"
            _write_safetensors(
                path,
                {
                    "linear.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4) / 4.0,
                    "linear.bias": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
                    "counter": torch.tensor([7, 9], dtype=torch.int64),
                    "unused.weight": torch.ones(2, 2),
                },
            )
            with LocalCluster(
                num_workers=2,
                device=Backend.CPU,
                vram_budget=32 * 1024,
                ram_budget=2 * 1024 * 1024,
                nvme_cache_dir=str(root / "nvme"),
                nvme_budget=2 * 1024 * 1024,
            ) as lc:
                model = _TinyMetaModel()
                missing, unexpected = load_and_assign_into_model(
                    model,
                    path,
                    dtype=torch.float16,
                    finalize=True,
                )
                self.assertIn("unused.weight", unexpected)
                self.assertNotIn("inv_freq", missing)
                self.assertTrue(model.initialized)
                for tensor in list(model.parameters()) + [b for b in model.buffers() if b is not None]:
                    self.assertEqual(tensor.device.type, "densor")
                self.assertEqual(model.linear.weight.dtype, torch.float16)
                self.assertEqual(model.linear.bias.dtype, torch.float16)
                self.assertEqual(model.counter.dtype, torch.int64)
                self.assertTrue(model.lm_head.weight is model.linear.weight)
                self.assertTrue(torch.equal(model.counter.cpu(), torch.tensor([7, 9])))
                self.assertTrue(torch.allclose(model.inv_freq.cpu(), torch.ones(2)))
                self.assertTrue(torch.allclose(model.linear.weight.cpu().float(), torch.arange(12).reshape(3, 4) / 4.0))
                _ = lc

    def test_wrong_shape_and_strict_keys_raise(self) -> None:
        """Reject shape mismatches and strict missing/unexpected key failures."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad_shape = root / "bad.safetensors"
            _write_safetensors(bad_shape, {"linear.weight": torch.ones(2, 2), "linear.bias": torch.ones(3)})
            extra = root / "extra.safetensors"
            _write_safetensors(
                extra,
                {
                    "linear.weight": torch.ones(3, 4),
                    "linear.bias": torch.ones(3),
                    "counter": torch.zeros(2, dtype=torch.int64),
                    "extra": torch.ones(1),
                },
            )
            with LocalCluster(
                num_workers=1,
                device=Backend.CPU,
                vram_budget=32 * 1024,
                ram_budget=2 * 1024 * 1024,
                nvme_cache_dir=str(root / "nvme"),
                nvme_budget=2 * 1024 * 1024,
            ):
                with self.assertRaises(ValueError):
                    load_and_assign_into_model(_TinyMetaModel(), bad_shape, finalize=True)
                with self.assertRaises(ValueError):
                    load_and_assign_into_model(_TinyMetaModel(), extra, strict=True, finalize=True)

    def test_subfolder_and_variant_resolution(self) -> None:
        """Resolve safetensors files inside subfolders and variant-named files."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sub = root / "weights"
            sub.mkdir()
            plain = sub / "model.safetensors"
            variant = sub / "model.fp16.safetensors"
            plain.write_bytes(b"")
            variant.write_bytes(b"")
            self.assertEqual(
                [path.resolve() for path in resolve_safetensors_paths(root, subfolder="weights")],
                [plain.resolve()],
            )
            self.assertEqual(
                [path.resolve() for path in resolve_safetensors_paths(root, subfolder="weights", variant="fp16")],
                [variant.resolve()],
            )


class OptionalRealHFTests(unittest.TestCase):
    """Optional end-to-end tests using installed transformers/accelerate."""

    def setUp(self) -> None:
        """Skip when optional HuggingFace dependencies are unavailable."""
        if importlib.util.find_spec("transformers") is None or importlib.util.find_spec("accelerate") is None:
            self.skipTest("transformers/accelerate not installed")

    def tearDown(self) -> None:
        """Reset runtime state between tests."""
        _reset_runtime()

    def test_auto_model_from_pretrained_device_map_densor(self) -> None:
        """Load a tiny local Qwen2 checkpoint via standard AutoModel.from_pretrained."""
        transformers: Any = __import__("transformers")
        if not hasattr(transformers, "Qwen2Config") or not hasattr(transformers, "Qwen2ForCausalLM"):
            self.skipTest("transformers has no Qwen2 implementation")
        config = transformers.Qwen2Config(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=16,
        )
        reference = transformers.Qwen2ForCausalLM(config)
        reference.eval()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            reference.save_pretrained(root, safe_serialization=True)
            self.assertTrue(densor.enable_hf())
            with LocalCluster(
                num_workers=1,
                device=Backend.CPU,
                vram_budget=32 * 1024,
                ram_budget=8 * 1024 * 1024,
                nvme_cache_dir=str(root / "nvme"),
                nvme_budget=8 * 1024 * 1024,
            ):
                loaded = transformers.AutoModelForCausalLM.from_pretrained(root, device_map="densor:0")
                loaded.eval()
                for tensor in list(loaded.parameters()) + [b for b in loaded.buffers() if b is not None]:
                    self.assertEqual(tensor.device.type, "densor")
                ref_state = reference.state_dict()
                loaded_state = loaded.state_dict()
                for key, ref_tensor in ref_state.items():
                    if key in loaded_state:
                        self.assertTrue(torch.allclose(loaded_state[key].cpu().float(), ref_tensor.cpu().float(), atol=2e-2))

    def test_accelerate_load_checkpoint_and_dispatch_densor(self) -> None:
        """Bridge accelerate safetensors loading and dispatch into densor shards."""
        transformers: Any = __import__("transformers")
        accelerate: Any = __import__("accelerate")
        if not hasattr(transformers, "Qwen2Config") or not hasattr(transformers, "Qwen2ForCausalLM"):
            self.skipTest("transformers has no Qwen2 implementation")
        config = transformers.Qwen2Config(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=16,
        )
        reference = transformers.Qwen2ForCausalLM(config)
        reference.eval()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            reference.save_pretrained(root, safe_serialization=True)
            self.assertTrue(densor.enable_hf())
            with LocalCluster(
                num_workers=1,
                device=Backend.CPU,
                vram_budget=32 * 1024,
                ram_budget=8 * 1024 * 1024,
                nvme_cache_dir=str(root / "nvme"),
                nvme_budget=8 * 1024 * 1024,
            ):
                with accelerate.init_empty_weights():
                    model = transformers.Qwen2ForCausalLM(config)
                model = accelerate.load_checkpoint_and_dispatch(model, str(root), device_map="densor:0")
                for tensor in list(model.parameters()) + [b for b in model.buffers() if b is not None]:
                    self.assertEqual(tensor.device.type, "densor")
                self.assertTrue(
                    torch.allclose(
                        model.model.embed_tokens.weight.cpu().float(),
                        reference.model.embed_tokens.weight.cpu().float(),
                        atol=2e-2,
                    )
                )
                self.assertIs(accelerate.dispatch_model(model, device_map={"": "densor:0"}), model)


if __name__ == "__main__":
    unittest.main()
