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
from densor.enums import Backend, SafetensorsDtype
from densor.hf_compat import (
    canonical_densor_device,
    is_densor_device_spec,
    normalize_densor_device_map,
)
from densor.judge.cluster import LocalCluster
from densor.safetensors_loader import (
    _from_pretrained_direct,
    load_and_assign_into_model,
    resolve_safetensors_paths,
)

_SAFETENSORS_DTYPES: dict[torch.dtype, SafetensorsDtype] = {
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
            "dtype": _SAFETENSORS_DTYPES[tensor.dtype].name,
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
    transformers_mod.__path__ = []
    transformers_integrations: Any = ModuleType("transformers.integrations")
    transformers_integrations.__path__ = []
    transformers_accel: Any = ModuleType("transformers.integrations.accelerate")

    class PreTrainedModel:
        """Fake PreTrainedModel base for hook testing."""

        @classmethod
        def from_pretrained(cls, path: str, *args: Any, **kwargs: Any) -> Any:
            """Fake original from_pretrained implementation.

            Args:
                path: Model path or repo id.
                *args: Positional arguments.
                **kwargs: Keyword arguments.

            Returns:
                Sentinel string ``"orig"``.
            """
            calls["from_pretrained"].append((cls, path, args, dict(kwargs)))
            return "orig"

    transformers_mod.PreTrainedModel = PreTrainedModel

    accelerate_mod: Any = ModuleType("accelerate")
    accelerate_mod.__path__ = []
    accelerate_utils: Any = ModuleType("accelerate.utils")
    accelerate_utils.__path__ = []
    accelerate_modeling: Any = ModuleType("accelerate.utils.modeling")
    accelerate_modeling.__path__ = []
    accelerate_ops: Any = ModuleType("accelerate.utils.operations")
    accelerate_bnb: Any = ModuleType("accelerate.utils.bnb")
    accelerate_hooks: Any = ModuleType("accelerate.hooks")
    accelerate_big: Any = ModuleType("accelerate.big_modeling")
    accelerate_big.__path__ = []

    def normalize_device(device: Any) -> Any:
        """Fake accelerate normalize_device.

        Args:
            device: Input device spec.

        Returns:
            Input device spec unchanged.
        """
        calls["accelerate"].append(("normalize_device", device))
        return device

    def set_module_tensor_to_device(module: Any, tensor_name: str, device: Any, *args: Any, **kwargs: Any) -> Any:
        """Fake accelerate set_module_tensor_to_device.

        Args:
            module: Target module.
            tensor_name: Tensor attribute name.
            device: Target device.
            *args: Extra positional args.
            **kwargs: Extra keyword args.

        Returns:
            Sentinel string ``"set"``.
        """
        calls["accelerate"].append(("set_module_tensor_to_device", device))
        return "set"

    def get_max_memory(max_memory: dict[Any, Any] | None = None) -> dict[Any, Any]:
        """Fake accelerate get_max_memory.

        Args:
            max_memory: Optional memory map.

        Returns:
            Copy of ``max_memory`` or empty dict.
        """
        calls["accelerate"].append(("get_max_memory", max_memory))
        return dict(max_memory or {})

    def load_checkpoint_in_model(
        model: Any,
        checkpoint: Any,
        device_map: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Fake accelerate load_checkpoint_in_model.

        Args:
            model: Target model.
            checkpoint: Checkpoint path.
            device_map: Target device map.
            *args: Extra positional args.
            **kwargs: Extra keyword args.

        Returns:
            Sentinel string ``"orig_load"``.
        """
        calls["accelerate"].append(("load_checkpoint_in_model", device_map))
        if kwargs.get("raise_validation"):
            raise ValueError("strict key mismatch")
        return "orig_load"

    def dispatch_model(model: Any, device_map: Any, *args: Any, **kwargs: Any) -> Any:
        """Fake accelerate dispatch_model.

        Args:
            model: Target model.
            device_map: Target device map.
            *args: Extra positional args.
            **kwargs: Extra keyword args.

        Returns:
            Sentinel string ``"orig_dispatch"``.
        """
        calls["accelerate"].append(("dispatch_model", device_map))
        return "orig_dispatch"

    def load_checkpoint_and_dispatch(
        model: Any,
        checkpoint: Any,
        device_map: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Fake accelerate load_checkpoint_and_dispatch.

        Args:
            model: Target model.
            checkpoint: Checkpoint path.
            device_map: Target device map.
            *args: Extra positional args.
            **kwargs: Extra keyword args.

        Returns:
            Sentinel string ``"orig_load_dispatch"``.
        """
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
    accelerate_big.normalize_device = normalize_device
    accelerate_hooks.normalize_device = normalize_device
    accelerate_hooks.set_module_tensor_to_device = set_module_tensor_to_device
    accelerate_ops.normalize_device = normalize_device
    accelerate_bnb.set_module_tensor_to_device = set_module_tensor_to_device
    accelerate_bnb.dispatch_model = dispatch_model
    accelerate_bnb.load_checkpoint_in_model = load_checkpoint_in_model
    transformers_accel.get_max_memory = get_max_memory
    transformers_accel.dispatch_model = dispatch_model
    transformers_integrations.accelerate = transformers_accel
    transformers_mod.integrations = transformers_integrations

    accelerate_big.dispatch_model = dispatch_model
    accelerate_big.load_checkpoint_in_model = load_checkpoint_in_model
    accelerate_big.load_checkpoint_and_dispatch = load_checkpoint_and_dispatch
    accelerate_utils.dispatch_model = dispatch_model
    accelerate_utils.load_checkpoint_in_model = load_checkpoint_in_model
    accelerate_utils.load_checkpoint_and_dispatch = load_checkpoint_and_dispatch
    accelerate_mod.set_module_tensor_to_device = set_module_tensor_to_device
    accelerate_mod.get_max_memory = get_max_memory
    accelerate_mod.dispatch_model = dispatch_model
    accelerate_mod.load_checkpoint_in_model = load_checkpoint_in_model
    accelerate_mod.load_checkpoint_and_dispatch = load_checkpoint_and_dispatch
    accelerate_mod.utils = accelerate_utils
    accelerate_utils.modeling = accelerate_modeling
    accelerate_utils.operations = accelerate_ops
    accelerate_utils.bnb = accelerate_bnb
    accelerate_mod.hooks = accelerate_hooks
    accelerate_mod.big_modeling = accelerate_big

    return (
        {
            "transformers": transformers_mod,
            "transformers.integrations": transformers_integrations,
            "transformers.integrations.accelerate": transformers_accel,
            "accelerate": accelerate_mod,
            "accelerate.utils": accelerate_utils,
            "accelerate.utils.modeling": accelerate_modeling,
            "accelerate.utils.operations": accelerate_ops,
            "accelerate.utils.bnb": accelerate_bnb,
            "accelerate.hooks": accelerate_hooks,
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
        self.assertEqual(
            normalize_densor_device_map({"model.embed": "densor:0", "lm_head": "cpu"}),
            {"model.embed": "densor:0", "lm_head": "cpu"},
        )
        self.assertEqual(
            normalize_densor_device_map({"model.layers.0": "densor:worker:0", "model.layers.1": "disk"}),
            {"model.layers.0": "densor:worker:0", "model.layers.1": "disk"},
        )
        with self.assertRaises(ValueError):
            normalize_densor_device_map({"model.embed": "cpu", "lm_head": "disk"})
        with self.assertRaises(ValueError):
            normalize_densor_device_map({"": "densor:1"})


class HFCompatPatchTests(unittest.TestCase):
    """Tests for idempotent transformers/accelerate hook installation with fake modules."""

    def setUp(self) -> None:
        """Reset hf_compat global installation state before each test."""
        densor.disable_hf()

    def tearDown(self) -> None:
        """Restore patched HF/accelerate modules after each test."""
        densor.disable_hf()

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
            self.assertTrue(getattr(wrapped_fn, "_densor_hf_hook", False))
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
                auto_routed = model_cls.from_pretrained(
                    "some/repo",
                    device_map="auto",
                    max_memory={"densor:0": "1GiB"},
                )
                self.assertEqual(auto_routed, "direct")
                self.assertEqual(direct.call_args.kwargs["device_map"], "densor:0")
                mixed_auto = model_cls.from_pretrained(
                    "some/repo",
                    device_map="auto",
                    max_memory={"densor:0": "1GiB", "cpu": "1GiB"},
                )
                self.assertEqual(mixed_auto, "direct")
                self.assertEqual(direct.call_args.kwargs["device_map"], "auto")
                mixed_dict = model_cls.from_pretrained("some/repo", device_map={"": "densor:0", "x": "cpu"})
                self.assertEqual(mixed_dict, "direct")
                mixed_result = model_cls.from_pretrained("some/repo", device_map="cpu")
                self.assertEqual(mixed_result, "orig")
            with self.assertRaises(ValueError):
                model_cls.from_pretrained("some/repo", device_map={"": "densor:1", "x": "cpu"})
            with self.assertRaises(ValueError):
                model_cls.from_pretrained(
                    "some/repo",
                    device_map="auto",
                    max_memory={"densor:1": "1GiB", "cpu": "1GiB"},
                )

    def test_disable_hf_restores_all_patched_targets(self) -> None:
        """Verify disable_hf() restores PreTrainedModel and every accelerate/transformers target."""
        modules, _ = _make_fake_hf_modules()
        orig_from_pretrained = modules["transformers"].PreTrainedModel.__dict__["from_pretrained"]
        orig_norm = modules["accelerate.big_modeling"].normalize_device
        orig_hooks_set = modules["accelerate.hooks"].set_module_tensor_to_device
        orig_bnb_dispatch = modules["accelerate.utils.bnb"].dispatch_model
        orig_tf_max = modules["transformers.integrations.accelerate"].get_max_memory
        orig_tf_dispatch = modules["transformers.integrations.accelerate"].dispatch_model
        with mock.patch.dict(sys.modules, modules):
            self.assertTrue(densor.enable_hf())
            self.assertIsNot(modules["transformers"].PreTrainedModel.__dict__["from_pretrained"], orig_from_pretrained)
            self.assertIsNot(modules["accelerate.big_modeling"].normalize_device, orig_norm)
            self.assertIsNot(modules["accelerate.hooks"].set_module_tensor_to_device, orig_hooks_set)
            self.assertIsNot(modules["accelerate.utils.bnb"].dispatch_model, orig_bnb_dispatch)
            self.assertIsNot(modules["transformers.integrations.accelerate"].get_max_memory, orig_tf_max)
            self.assertIsNot(modules["transformers.integrations.accelerate"].dispatch_model, orig_tf_dispatch)

            self.assertTrue(densor.disable_hf())
            self.assertFalse(densor.is_hf_enabled())
            self.assertFalse(densor.is_accelerate_enabled())
            self.assertFalse(densor.disable_hf())
            self.assertIs(modules["transformers"].PreTrainedModel.__dict__["from_pretrained"], orig_from_pretrained)
            self.assertIs(modules["accelerate.big_modeling"].normalize_device, orig_norm)
            self.assertIs(modules["accelerate.hooks"].set_module_tensor_to_device, orig_hooks_set)
            self.assertIs(modules["accelerate.utils.bnb"].dispatch_model, orig_bnb_dispatch)
            self.assertIs(modules["transformers.integrations.accelerate"].get_max_memory, orig_tf_max)
            self.assertIs(modules["transformers.integrations.accelerate"].dispatch_model, orig_tf_dispatch)

    def test_accelerate_wrappers_normalize_and_preserve_non_densor(self) -> None:
        """Exercise accelerate wrappers for densor and non-densor calls."""
        modules, calls = _make_fake_hf_modules()
        with mock.patch.dict(sys.modules, modules):
            self.assertTrue(hf_compat.install_accelerate_hook())
            modeling = modules["accelerate.utils.modeling"]
            big = modules["accelerate.big_modeling"]

            normalized = modeling.normalize_device("densor")  # type: ignore[attr-defined]
            self.assertEqual(normalized, "densor:0")
            self.assertEqual(modeling.normalize_device("cpu"), "cpu")  # type: ignore[attr-defined]

            modeling.set_module_tensor_to_device(torch.nn.Linear(2, 2), "weight", "densor:0")  # type: ignore[attr-defined]
            set_call = [c for c in calls["accelerate"] if c[0] == "set_module_tensor_to_device"][-1]
            self.assertEqual(set_call[1], torch.device("densor:0"))
            with self.assertRaises(ValueError):
                modeling.set_module_tensor_to_device(torch.nn.Linear(2, 2), "weight", "densor:1")  # type: ignore[attr-defined]

            with mock.patch.object(hf_compat, "_densor_total_capacity_bytes", return_value=4 * 1024**3):
                mem = modeling.get_max_memory({"cpu": "1GiB", "densor:0": None})  # type: ignore[attr-defined]
            self.assertEqual(list(mem.keys()), ["densor:0", "cpu"])
            self.assertEqual(mem["densor:0"], 4 * 1024**3)
            self.assertEqual(mem["cpu"], 1024**3)
            self.assertEqual(modeling.get_max_memory({"cpu": "1GiB"}), {"cpu": "1GiB"})  # type: ignore[attr-defined]

            empty = torch.nn.Module()
            self.assertIs(big.dispatch_model(empty, {"": "densor:0"}), empty)  # type: ignore[attr-defined]
            self.assertEqual(getattr(empty, "hf_device_map", None), {"": "densor:0"})

            class _MixedCpuMeta(torch.nn.Module):
                """Module with CPU first param and meta second param."""

                def __init__(self) -> None:
                    """Create mixed CPU and meta parameters."""
                    super().__init__()
                    self.cpu_p = torch.nn.Parameter(torch.ones(2, 2))
                    self.meta_p = torch.nn.Parameter(torch.empty(2, 2, device=Backend.META))

            with self.assertRaises(ValueError):
                big.dispatch_model(_MixedCpuMeta(), {"": "densor:0"})  # type: ignore[attr-defined]
            with self.assertRaises(ValueError):
                big.dispatch_model(empty, {"": "densor:1", "x": "cpu"})  # type: ignore[attr-defined]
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

                # Non-safetensors .bin validation error must propagate rather than being swallowed.
                bin_path = Path(td) / "pytorch_model.bin"
                bin_path.write_bytes(b"fake")
                with self.assertRaises(ValueError):
                    modeling.load_checkpoint_in_model(empty, bin_path, {"": "densor:0"}, raise_validation=True)  # type: ignore[attr-defined]

                dispatched = big.load_checkpoint_and_dispatch(empty, str(path), "densor:0")  # type: ignore[attr-defined]
                self.assertEqual(dispatched, "orig_load_dispatch")
                dispatch_call = [c for c in calls["accelerate"] if c[0] == "load_checkpoint_and_dispatch"][-1]
                self.assertEqual(dispatch_call[1], {"": "densor:0"})


class _TinyMetaModel(torch.nn.Module):
    """Small meta model with tied weights and a missing non-persistent buffer."""

    counter: torch.Tensor
    inv_freq: torch.Tensor
    initialized: bool

    def __init__(self) -> None:
        """Create meta parameters and buffers mirroring a HuggingFace model."""
        super().__init__()
        self.linear = torch.nn.Linear(4, 3, bias=True, device=Backend.META)
        self.lm_head = torch.nn.Linear(4, 3, bias=False, device=Backend.META)
        self.register_buffer("counter", torch.empty((2,), dtype=torch.int64, device=Backend.META))
        self.register_buffer("inv_freq", torch.empty((2,), dtype=torch.float32, device=Backend.META), persistent=False)
        self.initialized = False

    def tie_weights(self) -> None:
        """Tie the output head weight to the input linear weight."""
        self.lm_head.weight = self.linear.weight

    def initialize_weights(self) -> None:
        """Populate the missing non-persistent buffer like HF's initialize_weights."""
        self.inv_freq.fill_(1.0)
        self.initialized = True


class _FakeConfig:
    """Minimal HuggingFace-style config stub for non-mocked direct-loader tests."""

    def __init__(self, *, dtype: str | None = None, use_cache: bool = True) -> None:
        """Store minimal config attributes.

        Args:
            dtype: Optional config dtype string.
            use_cache: Whether KV cache is enabled.
        """
        self.dtype: str | None = dtype
        self.torch_dtype: str | None = dtype
        self.use_cache: bool = use_cache
        self.sliding_window: int | None = None
        self.quantization_config: Any = None

    @classmethod
    def from_pretrained(cls, source: Any, **kwargs: Any) -> _FakeConfig:
        """Load JSON config from a directory or file path.

        Args:
            source: Directory containing ``config.json`` or path to JSON file.
            **kwargs: Unused HF loader kwargs.

        Returns:
            Parsed :class:`_FakeConfig` instance.
        """
        _ = kwargs
        p = Path(source)
        cfg_file = p / "config.json" if p.is_dir() else p
        data = json.loads(cfg_file.read_text(encoding="utf-8"))
        return cls(
            dtype=data.get("dtype", data.get("torch_dtype")),
            use_cache=bool(data.get("use_cache", True)),
        )


class _FakeRopeModule(torch.nn.Module):
    """Rotary embedding stub exposing ``base``, ``dim``, and uninitialized ``inv_freq``."""

    base: float
    dim: int
    inv_freq: torch.Tensor

    def __init__(self) -> None:
        """Register non-persistent ``inv_freq`` buffer."""
        super().__init__()
        self.base = 10000.0
        self.dim = 4
        self.register_buffer("inv_freq", torch.empty((2,), dtype=torch.float32), persistent=False)


class _FakeCoreModule(torch.nn.Module):
    """Inner model submodule holding linear layers and optional RoPE."""

    linear: torch.nn.Linear
    keep_fp32: torch.nn.Linear
    rope: _FakeRopeModule | None

    def __init__(self, *, with_rope: bool) -> None:
        """Initialize core submodules.

        Args:
            with_rope: Attach a rotary embedding module when ``True``.
        """
        super().__init__()
        self.linear = torch.nn.Linear(4, 3, bias=True)
        self.keep_fp32 = torch.nn.Linear(4, 2, bias=False)
        self.rope = _FakeRopeModule() if with_rope else None


class _FakePreTrainedModel(torch.nn.Module):
    """Lightweight HuggingFace PreTrainedModel stand-in for end-to-end tests."""

    config_class: type[_FakeConfig] = _FakeConfig
    base_model_prefix: str = "model"
    _keep_in_fp32_modules: list[str] = ["keep_fp32"]

    def __init__(
        self,
        config: _FakeConfig,
        *,
        include_prefix: bool = True,
        with_rope: bool = False,
        tie_with_missing_keys: bool = True,
    ) -> None:
        """Build a meta-capable model supporting HF 4.x/5.x lifecycle hooks.

        Args:
            config: Config object.
            include_prefix: Wrap core submodule under ``self.model`` when ``True``.
            with_rope: Attach a rotary embedding module with ``inv_freq`` when ``True``.
            tie_with_missing_keys: Control whether ``tie_weights`` takes ``missing_keys``.
        """
        super().__init__()
        self.config: _FakeConfig = config
        self.hf_device_map: dict[str, str] | None = None
        self.generation_config: Any = None
        self._tie_with_missing_keys: bool = tie_with_missing_keys
        core = _FakeCoreModule(with_rope=with_rope)
        if include_prefix:
            self.model: _FakeCoreModule = core
            self.lm_head: torch.nn.Linear = torch.nn.Linear(4, 3, bias=False)
        else:
            self.linear: torch.nn.Linear = core.linear
            self.keep_fp32: torch.nn.Linear = core.keep_fp32
            if core.rope is not None:
                self.rope: _FakeRopeModule = core.rope

    @classmethod
    def _from_config(cls, config: _FakeConfig, **kwargs: Any) -> _FakePreTrainedModel:
        """Construct model from config, forwarding recognized init kwargs.

        Args:
            config: Model configuration.
            **kwargs: Extra model kwargs.

        Returns:
            Instantiated model on current torch device context.
        """
        _ = kwargs
        return cls(config)

    def can_generate(self) -> bool:
        """Return ``True`` when the model exposes a causal LM head.

        Returns:
            ``True`` for prefixed causal models.
        """
        return hasattr(self, "lm_head")

    def tie_weights(self, missing_keys: set[str] | None = None) -> None:
        """Tie ``lm_head.weight`` to ``model.linear.weight`` when present.

        Args:
            missing_keys: Optional missing key set from HF 5.x.
        """
        if hasattr(self, "lm_head") and hasattr(self, "model"):
            self.lm_head.weight = self.model.linear.weight
            if missing_keys is not None:
                missing_keys.discard("lm_head.weight")

    def init_weights(self) -> None:
        """Simulate transformers 4.x ``init_weights`` leaving RoPE ``inv_freq`` uninitialized."""
        return None


class DirectLoaderFinalizationTests(unittest.TestCase):
    """Integration tests for direct safetensors assignment/finalization on a LocalCluster."""

    def tearDown(self) -> None:
        """Reset HF hooks and runtime state between tests."""
        densor.disable_hf()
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
                self.assertEqual(missing, [])
                self.assertTrue(model.initialized)
                for tensor in list(model.parameters()) + [b for b in model.buffers() if b is not None]:
                    self.assertEqual(tensor.device.type, Backend.DENSOR)
                self.assertEqual(model.linear.weight.dtype, torch.float16)
                self.assertEqual(model.linear.bias.dtype, torch.float16)
                self.assertEqual(model.counter.dtype, torch.int64)
                self.assertTrue(model.lm_head.weight is model.linear.weight)
                self.assertTrue(torch.equal(model.counter.cpu(), torch.tensor([7, 9])))
                self.assertTrue(torch.allclose(model.inv_freq.cpu(), torch.ones(2)))
                self.assertTrue(torch.allclose(model.linear.weight.cpu().float(), torch.arange(12).reshape(3, 4) / 4.0))
                # Unused key must not allocate any shard on workers (4 model tensors * 2 workers = 8 shards).
                self.assertEqual(len(densor.RUNTIME._storages), 4)
                self.assertEqual(sum(w._info()["num_shards"] for w in lc.workers), 8)

    def test_strict_true_with_tied_weights_and_zero_leak_on_error(self) -> None:
        """Allow strict=True on tied-weight models and leave zero worker shards on failure."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tied_only = root / "tied.safetensors"
            _write_safetensors(
                tied_only,
                {
                    "linear.weight": torch.ones(3, 4),
                    "linear.bias": torch.ones(3),
                    "counter": torch.zeros(2, dtype=torch.int64),
                },
            )
            bad_shape = root / "bad.safetensors"
            _write_safetensors(
                bad_shape,
                {
                    "linear.weight": torch.ones(2, 2),
                    "linear.bias": torch.ones(3),
                    "counter": torch.zeros(2, dtype=torch.int64),
                },
            )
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
            missing_param = root / "missing_param.safetensors"
            _write_safetensors(
                missing_param,
                {
                    "linear.bias": torch.ones(3),
                    "counter": torch.zeros(2, dtype=torch.int64),
                },
            )
            with LocalCluster(
                num_workers=1,
                device=Backend.CPU,
                vram_budget=32 * 1024,
                ram_budget=2 * 1024 * 1024,
                nvme_cache_dir=str(root / "nvme"),
                nvme_budget=2 * 1024 * 1024,
            ) as lc:
                model = _TinyMetaModel()
                missing, unexpected = load_and_assign_into_model(model, tied_only, strict=True, finalize=True)
                self.assertEqual(missing, [])
                self.assertEqual(unexpected, [])
                del model
                gc.collect()
                densor.RUNTIME.sweep_freed()

                with self.assertRaises(ValueError):
                    load_and_assign_into_model(_TinyMetaModel(), bad_shape, finalize=True)
                self.assertEqual(lc.workers[0]._info()["num_shards"], 0)
                self.assertEqual(len(densor.RUNTIME._storages), 0)

                with self.assertRaises(ValueError):
                    load_and_assign_into_model(_TinyMetaModel(), extra, strict=True, finalize=True)
                self.assertEqual(lc.workers[0]._info()["num_shards"], 0)
                self.assertEqual(len(densor.RUNTIME._storages), 0)

                # Missing parameter must raise RuntimeError rather than CPU-allocating.
                with self.assertRaises(RuntimeError):
                    load_and_assign_into_model(_TinyMetaModel(), missing_param, finalize=True)
                self.assertEqual(lc.workers[0]._info()["num_shards"], 0)
                self.assertEqual(len(densor.RUNTIME._storages), 0)

    def test_from_pretrained_direct_prefix_alignment_kwargs_and_rejections(self) -> None:
        """Exercise _from_pretrained_direct end-to-end on LocalCluster without mocking loader."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = root / "ckpt"
            ckpt.mkdir()
            (ckpt / "config.json").write_text(json.dumps({"dtype": "float16"}), encoding="utf-8")
            (ckpt / "generation_config.json").write_text(json.dumps({"max_new_tokens": 7}), encoding="utf-8")
            _write_safetensors(
                ckpt / "model.safetensors",
                {
                    "linear.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4) / 2.0,
                    "linear.bias": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
                    "keep_fp32.weight": torch.ones(2, 4, dtype=torch.float32),
                },
            )

            class _FakeGenCfg:
                """Fake GenerationConfig loader."""

                def __init__(self, max_new_tokens: int) -> None:
                    """Store generation config token limit.

                    Args:
                        max_new_tokens: Token limit.
                    """
                    self.max_new_tokens: int = max_new_tokens

                @classmethod
                def from_pretrained(cls, source: Any, **kwargs: Any) -> _FakeGenCfg:
                    """Load generation_config.json from local directory.

                    Args:
                        source: Directory path.
                        **kwargs: Unused kwargs.

                    Returns:
                        Loaded :class:`_FakeGenCfg`.
                    """
                    _ = kwargs
                    data = json.loads((Path(source) / "generation_config.json").read_text(encoding="utf-8"))
                    return cls(int(data["max_new_tokens"]))

            fake_tf: Any = ModuleType("transformers")
            fake_tf.AutoConfig = _FakeConfig
            fake_tf.GenerationConfig = _FakeGenCfg

            class _WithRopeModel(_FakePreTrainedModel):
                """Prefixed model with RoPE 4.x init_weights behavior."""

                @classmethod
                def _from_config(cls, config: _FakeConfig, **kwargs: Any) -> _WithRopeModel:
                    """Construct prefixed model with RoPE module.

                    Args:
                        config: Config object.
                        **kwargs: Ignored kwargs.

                    Returns:
                        Prefixed model instance.
                    """
                    _ = kwargs
                    return cls(config, include_prefix=True, with_rope=True)

            class _BareModel(_FakePreTrainedModel):
                """Unprefixed base model (base_model_prefix='model') loading prefixed weights."""

                @classmethod
                def _from_config(cls, config: _FakeConfig, **kwargs: Any) -> _BareModel:
                    """Construct unprefixed model.

                    Args:
                        config: Config object.
                        **kwargs: Ignored kwargs.

                    Returns:
                        Unprefixed model instance.
                    """
                    _ = kwargs
                    return cls(config, include_prefix=False, with_rope=False)

            with (
                mock.patch.dict(sys.modules, {"transformers": fake_tf}),
                LocalCluster(
                    num_workers=2,
                    device=Backend.CPU,
                    vram_budget=32 * 1024,
                    ram_budget=4 * 1024 * 1024,
                    nvme_cache_dir=str(root / "nvme"),
                    nvme_budget=4 * 1024 * 1024,
                ),
            ):
                # 1. Prepend base_model_prefix, dtype="auto", config=Path, use_cache=False, RoPE 4.x, generation_config.
                loaded_out = _from_pretrained_direct(
                    _WithRopeModel,
                    ckpt,
                    config=ckpt / "config.json",
                    dtype="auto",
                    torch_dtype=torch.float32,
                    use_cache=False,
                    device_map="densor:0",
                    output_loading_info=True,
                )
                model, info = loaded_out
                self.assertFalse(model.config.use_cache)
                self.assertEqual(model.hf_device_map, {"": "densor:0"})
                self.assertEqual(model.generation_config.max_new_tokens, 7)
                self.assertEqual(info["missing_keys"], [])
                self.assertEqual(info["unexpected_keys"], [])
                self.assertEqual(model.model.linear.weight.dtype, torch.float16)  # type: ignore[union-attr]
                self.assertEqual(model.model.keep_fp32.weight.dtype, torch.float32)  # type: ignore[union-attr]
                expected_inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 4, 2, dtype=torch.int64).float() / 4.0))
                self.assertEqual(model.model.rope.inv_freq.device.type, Backend.DENSOR)  # type: ignore[union-attr]
                self.assertTrue(torch.allclose(model.model.rope.inv_freq.cpu(), expected_inv_freq))  # type: ignore[union-attr]
                del model

                # 2. Strip base_model_prefix when checkpoint has "model." prefix and model expects bare keys.
                prefixed_ckpt = root / "prefixed_ckpt"
                prefixed_ckpt.mkdir()
                (prefixed_ckpt / "config.json").write_text(json.dumps({}), encoding="utf-8")
                _write_safetensors(
                    prefixed_ckpt / "model.safetensors",
                    {
                        "model.linear.weight": torch.ones(3, 4),
                        "model.linear.bias": torch.zeros(3),
                        "model.keep_fp32.weight": torch.ones(2, 4),
                        "lm_head.weight": torch.ones(3, 4),
                    },
                )
                bare, bare_info = _from_pretrained_direct(
                    _BareModel,
                    prefixed_ckpt,
                    torch_dtype=torch.bfloat16,
                    output_loading_info=True,
                )
                self.assertEqual(bare_info["unexpected_keys"], ["lm_head.weight"])
                self.assertEqual(bare.linear.weight.dtype, torch.bfloat16)
                self.assertEqual(bare.keep_fp32.weight.dtype, torch.float32)
                del bare

                # 3. Reject unsupported quant methods, conflicting 4/8-bit, gguf, state_dict, conversions.
                for bad_kwargs in (
                    {"quantization_config": {"quant_method": "unknown-quant"}},
                    {"load_in_4bit": True, "load_in_8bit": True},
                    {"gguf_file": "model.gguf"},
                    {"state_dict": {}},
                    {"weight_conversions": [{"a": "b"}]},
                ):
                    with self.assertRaises(ValueError):
                        _from_pretrained_direct(_WithRopeModel, ckpt, **bad_kwargs)

                quant_cfg = _FakeConfig()
                quant_cfg.quantization_config = {"quant_method": "unsupported-quant"}
                with self.assertRaises(ValueError):
                    _from_pretrained_direct(_WithRopeModel, ckpt, config=quant_cfg)

                class _ConvModel(_WithRopeModel):
                    """Model declaring unsupported checkpoint conversion mapping."""

                    _checkpoint_conversion_mapping: dict[str, str] = {"a": "b"}

                with self.assertRaises(ValueError):
                    _from_pretrained_direct(_ConvModel, ckpt)

    def test_subfolder_and_variant_resolution(self) -> None:
        """Resolve HF sharded variant indexes and fail cleanly on missing variants/paths."""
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
            with self.assertRaises(FileNotFoundError):
                resolve_safetensors_paths(root, subfolder="weights", variant="bf16")

            # Primary HF sharded variant index naming: model.safetensors.index.<variant>.json
            sharded = root / "sharded_var"
            sharded.mkdir()
            shard_var = sharded / "model-00001-of-00001.fp16.safetensors"
            shard_var.write_bytes(b"")
            (sharded / "model.safetensors.index.fp16.json").write_text(
                json.dumps({"weight_map": {"w": shard_var.name}}),
                encoding="utf-8",
            )
            self.assertEqual(
                [path.resolve() for path in resolve_safetensors_paths(sharded, variant="fp16")],
                [shard_var.resolve()],
            )
            # Non-existent local Path must raise FileNotFoundError locally without snapshot_download.
            with self.assertRaises(FileNotFoundError):
                resolve_safetensors_paths(root / "does_not_exist")
            with self.assertRaises(FileNotFoundError):
                resolve_safetensors_paths("./definitely_missing_local_ckpt")


class OptionalRealHFTests(unittest.TestCase):
    """Optional end-to-end tests using installed transformers/accelerate."""

    def setUp(self) -> None:
        """Skip when optional HuggingFace dependencies are unavailable."""
        if importlib.util.find_spec("transformers") is None or importlib.util.find_spec("accelerate") is None:
            self.skipTest("transformers/accelerate not installed")

    def tearDown(self) -> None:
        """Reset HF hooks and runtime state between tests."""
        densor.disable_hf()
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
