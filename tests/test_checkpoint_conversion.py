"""Tests for checkpoints whose tensors ``transformers`` 5 renames, merges, or splits."""

from __future__ import annotations

import gc
import importlib
import importlib.util
import json
import re
import sys
import tempfile
import unittest
from collections.abc import Generator
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest import mock

import torch
from safetensors.torch import load_file, save_file

import densor
from densor import safetensors_loader
from densor.enums import Backend, QuantMethod
from densor.hf_conversion import resolve_checkpoint_names
from densor.hf_quant import DensorFP8Linear, quantize_linear_to_fp8, resolve_dequantizer, resolve_quant_spec
from densor.judge.cluster import LocalCluster
from densor.safetensors_loader import _from_pretrained_direct, load_and_assign_into_model

_EXPERTS = 12


def _reset_runtime() -> None:
    """Close the cluster connection and drop leftover storages."""
    gc.collect()
    densor.RUNTIME.sweep_freed()
    if densor.RUNTIME._cluster is not None:
        densor.RUNTIME._cluster.close()
        densor.RUNTIME._cluster = None
    densor.RUNTIME._storages.clear()
    densor.RUNTIME._endpoints = None


class _PreTrainedModel(torch.nn.Module):
    """Stand-in for ``transformers.PreTrainedModel``."""

    base_model_prefix: str = "model"


class _Rename:
    """Stand-in for ``WeightRenaming``."""

    def __init__(self, source: str, target: str) -> None:
        """Store the patterns.

        Args:
            source: Regular expression of the old name.
            target: Replacement.
        """
        self.source: str = source
        self.target: str = target
        self.used: bool = False

    def rename_source_key(self, key: str) -> tuple[str, str | None]:
        """Rename one key.

        Args:
            key: Checkpoint key.

        Returns:
            New key and the pattern that matched, or ``None``.
        """
        name, count = re.subn(self.source, self.target, key, count=1)
        self.used = self.used or bool(count)
        return name, self.source if count else None

    def was_used(self) -> bool:
        """Return whether a key matched.

        Returns:
            ``True`` after the first match.
        """
        return self.used


class _Converter:
    """Stand-in for ``WeightConverter`` with one operation, ``merge`` or ``split``."""

    def __init__(self, sources: list[str], targets: list[str], operation: str) -> None:
        """Store the patterns.

        Args:
            sources: Source patterns, in the order of the merge.
            targets: Target patterns.
            operation: ``"merge"`` or ``"split"``.
        """
        self.source_patterns: list[str] = sources
        self.target_patterns: list[str] = targets
        self.operations: list[str] = [operation]
        self.collected: dict[str, list[torch.Tensor]] = {}
        self.used: bool = False

    def rename_source_key(self, key: str) -> tuple[str, str | None]:
        """Rename a part to the first target.

        Args:
            key: Checkpoint key.

        Returns:
            New key and the pattern that matched, or ``None``.
        """
        for pattern in self.source_patterns:
            name, count = re.subn(pattern, self.target_patterns[0], key, count=1)
            if count:
                self.used = True
                return name, pattern
        return key, None

    def was_used(self) -> bool:
        """Return whether a key matched.

        Returns:
            ``True`` after the first match.
        """
        return self.used

    def add_tensor(self, target_key: str, source_key: str, source_pattern: str, tensor: torch.Tensor) -> None:
        """Collect one part.

        Args:
            target_key: Model key of the first target.
            source_key: Checkpoint key.
            source_pattern: Pattern that matched.
            tensor: Data of the part.
        """
        _ = target_key, source_key
        self.collected.setdefault(source_pattern, []).append(tensor)

    def convert(self, layer_name: str, model: Any = None, config: Any = None) -> dict[str, torch.Tensor]:
        """Merge or split the collected parts.

        Args:
            layer_name: Model key of the first target.
            model: Unused model.
            config: Unused config.

        Returns:
            Tensors by model key.
        """
        _ = model, config
        if self.operations == ["merge"]:
            stacks = [torch.stack(self.collected[pattern]) for pattern in self.source_patterns]
            return {layer_name: torch.cat(stacks, dim=1)}
        chunks = self.collected[self.source_patterns[0]][0].chunk(len(self.target_patterns))
        names = [layer_name.replace(self.target_patterns[0], target) for target in self.target_patterns]
        return dict(zip(names, chunks, strict=True))


class _Block(torch.nn.Module):
    """Layer with merged experts and separate query and value projections."""

    def __init__(self) -> None:
        """Create the parameters."""
        super().__init__()
        self.experts: torch.nn.Parameter = torch.nn.Parameter(torch.empty(_EXPERTS, 6, 3))
        self.q: torch.nn.Linear = torch.nn.Linear(4, 4, bias=False)
        self.v: torch.nn.Linear = torch.nn.Linear(4, 4, bias=False)
        self.norm: torch.nn.Linear = torch.nn.Linear(4, 4, bias=False)


class _Core(torch.nn.Module):
    """Base model with two layers."""

    def __init__(self) -> None:
        """Create the layers."""
        super().__init__()
        self.layers: torch.nn.ModuleList = torch.nn.ModuleList(_Block() for _ in range(2))


class _Model(_PreTrainedModel):
    """Model in the layout of ``transformers`` 5, with a tied head."""

    config_class: Any = None

    def __init__(self, config: Any = None) -> None:
        """Create the base model and the head.

        Args:
            config: Optional config object.
        """
        super().__init__()
        self.config: Any = config
        self.model: _Core = _Core()
        self.head: torch.nn.Linear = torch.nn.Linear(4, 4, bias=False)

    @classmethod
    def _from_config(cls, config: Any, **kwargs: Any) -> _Model:
        """Build the model.

        Args:
            config: Config object.
            **kwargs: Unused options.

        Returns:
            New model on the current default device.
        """
        _ = kwargs
        return cls(config)

    def tie_weights(self, missing_keys: set[str] | None = None) -> None:
        """Share the norm weight of the first layer with the head.

        Args:
            missing_keys: Keys without data; the head is removed.
        """
        block: Any = self.model.layers[0]
        self.head.weight = block.norm.weight
        if missing_keys is not None:
            missing_keys.discard("head.weight")


def _table(model: Any, key_mapping: dict[str, str] | None = None) -> list[Any]:
    """Return the stand-in mapping table.

    Args:
        model: Unused model.
        key_mapping: Renames of the user, which come first.

    Returns:
        Ordered entries.
    """
    _ = model
    return [
        *[_Rename(source, target) for source, target in (key_mapping or {}).items()],
        _Rename(r"^encoder\.layer\.", "layers."),
        _Rename(r"\.LayerNorm\.", ".norm."),
        _Converter([r"experts\.\d+\.up", r"experts\.\d+\.gate"], ["experts"], "merge"),
        _Converter([r"qv\.weight"], ["q.weight", "v.weight"], "split"),
        _Rename(r"^no_such_name\.", ""),
    ]


def _checkpoint() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Make a checkpoint with old names and the matching model state.

    Returns:
        Tuple of ``(checkpoint, expected_state)``.
    """
    torch.manual_seed(0)
    ckpt: dict[str, torch.Tensor] = {}
    state: dict[str, torch.Tensor] = {}
    for layer in range(2):
        old, new = f"encoder.layer.{layer}", f"model.layers.{layer}"
        up, gate = torch.randn(_EXPERTS, 3, 3), torch.randn(_EXPERTS, 3, 3)
        for expert in range(_EXPERTS):
            ckpt[f"{old}.experts.{expert}.up"] = up[expert].clone()
            ckpt[f"{old}.experts.{expert}.gate"] = gate[expert].clone()
        ckpt[f"{old}.qv.weight"] = torch.randn(8, 4)
        ckpt[f"{old}.LayerNorm.weight"] = torch.randn(4, 4)
        state[f"{new}.experts"] = torch.cat([up, gate], dim=1)
        state[f"{new}.q.weight"], state[f"{new}.v.weight"] = ckpt[f"{old}.qv.weight"].chunk(2)
        state[f"{new}.norm.weight"] = ckpt[f"{old}.LayerNorm.weight"]
    state["head.weight"] = state["model.layers.0.norm.weight"]
    return ckpt, state


def _meta_model() -> _Model:
    """Build the model on the ``meta`` device.

    Returns:
        Model without data.
    """
    with torch.device(Backend.META):
        return _Model()


class CheckpointConversionTests(unittest.TestCase):
    """Load a renamed, merged, and split checkpoint onto two CPU workers."""

    @contextmanager
    def _environment(self, *, with_table: bool = True) -> Generator[Path]:
        """Provide stand-in ``transformers`` modules, two workers, and a directory.

        Args:
            with_table: Include the mapping table module when ``True``.

        Yields:
            Temporary directory.
        """
        package: Any = ModuleType("transformers")
        package.PreTrainedModel = _PreTrainedModel
        mapping: Any = ModuleType("transformers.conversion_mapping")
        mapping.get_model_conversion_mapping = _table
        modules = {"transformers": package, "transformers.conversion_mapping": mapping if with_table else None}
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(sys.modules, modules),
            LocalCluster(num_workers=2, device=Backend.CPU, nvme_cache_dir=str(Path(td) / "nvme")),
        ):
            yield Path(td)

    def tearDown(self) -> None:
        """Release the runtime state of the test."""
        _reset_runtime()

    def _assert_state(self, model: torch.nn.Module, expected: dict[str, torch.Tensor]) -> None:
        """Compare all model tensors with the expected data.

        Args:
            model: Loaded model.
            expected: Expected tensors by model key.
        """
        state = model.state_dict()
        self.assertEqual(set(state), set(expected))
        for key, tensor in expected.items():
            self.assertTrue(torch.equal(state[key].cpu(), tensor), key)

    def test_renames_load_directly_and_conversions_in_the_order_of_the_experts(self) -> None:
        """The controller reads only the parts of merges and splits, one conversion at a time."""
        ckpt, expected = _checkpoint()
        reads: list[list[str]] = []
        events: list[str] = []
        original = safetensors_loader._read_safetensors_tensors
        original_flush = densor.RUNTIME._flush_cluster

        def _read(keys: Any, *args: Any) -> dict[str, torch.Tensor]:
            """Record the keys that the controller reads.

            Args:
                keys: Checkpoint keys.
                *args: Other arguments.

            Returns:
                Tensors of the original function.
            """
            reads.append(list(keys))
            events.append("read")
            return original(keys, *args)

        def _flush() -> None:
            """Record that the controller waits for the workers."""
            events.append("flush")
            original_flush()

        with self._environment() as root:
            path = root / "model.safetensors"
            save_file({**ckpt, "extra": torch.ones(1)}, path)
            model = _meta_model()
            with (
                mock.patch.object(safetensors_loader, "_read_safetensors_tensors", _read),
                mock.patch.object(densor.RUNTIME, "_flush_cluster", _flush),
            ):
                missing, unexpected = load_and_assign_into_model(model, path, finalize=True)
            self.assertEqual((missing, unexpected), ([], ["extra"]))
            self._assert_state(model, expected)
            layers: Any = model.model.layers
            self.assertIs(model.head.weight, layers[0].norm.weight)
        self.assertEqual(sorted(len(keys) for keys in reads), [1, 1, 2 * _EXPERTS, 2 * _EXPERTS])
        self.assertFalse([key for keys in reads for key in keys if "LayerNorm" in key])
        self.assertNotIn("read read", " ".join(events))

    def test_files_dtype_and_mixed_device_map(self) -> None:
        """Parts in different files go to one worker, the CPU, or the disk with the asked dtype."""
        ckpt, expected = _checkpoint()
        keys = list(ckpt)
        device_map = {
            "": "densor:0",
            "model.layers.0": "densor:worker:1",
            "model.layers.1.experts": "cpu",
            "model.layers.1.q": "disk",
        }
        with self._environment() as root:
            files = [root / "a.safetensors", root / "b.safetensors"]
            for index, file in enumerate(files):
                save_file({key: ckpt[key] for key in keys[index::2]}, file)
            model = _meta_model()
            load_and_assign_into_model(
                model, files, dtype=torch.float16, device_map=device_map, offload_folder=root / "offload", finalize=True
            )
            layers: Any = model.model.layers
            experts = layers[0].experts
            self.assertEqual({shard.worker_idx for shard in densor.RUNTIME._get_entry(experts).shards}, {1})
            self.assertTrue(torch.equal(experts.cpu(), expected["model.layers.0.experts"].half()))
            self.assertEqual(layers[1].experts.device.type, Backend.CPU)
            self.assertTrue(torch.equal(layers[1].experts, expected["model.layers.1.experts"].half()))
            self.assertEqual(layers[1].q.weight.device.type, Backend.META)
            (offloaded,) = (root / "offload").glob("*.safetensors")
            on_disk = load_file(offloaded)["model.layers.1.q.weight"]
            self.assertTrue(torch.equal(on_disk, expected["model.layers.1.q.weight"].half()))
            self.assertTrue(torch.equal(layers[1].v.weight.cpu(), expected["model.layers.1.v.weight"].half()))

    def test_from_pretrained_with_legacy_file_and_key_mapping(self) -> None:
        """``from_pretrained`` applies the table and ``key_mapping`` and keeps the used entries.

        One tensor already has the base prefix, so the plan must decide about the prefix for each tensor.
        """
        ckpt, expected = _checkpoint()
        ckpt["model.layers.1.norm.weight"] = ckpt.pop("encoder.layer.1.LayerNorm.weight")
        with self._environment() as root:
            torch.save({f"old_{key}": value for key, value in ckpt.items()}, root / "pytorch_model.bin")
            model = _from_pretrained_direct(
                _Model, root, config=SimpleNamespace(), device_map="densor:0", key_mapping={"^old_": ""}
            )
            self._assert_state(model, expected)
            self.assertEqual(len(model._weight_conversions), 5)

    def test_format_that_transformers_expands(self) -> None:
        """Weights in a format without an own layer in densor become plain weights during the load."""

        class _Expand(_Converter):
            """Stand-in for the conversion of a quantizer: two parts become one weight."""

            def convert(self, layer_name: str, model: Any = None, config: Any = None) -> dict[str, torch.Tensor]:
                """Multiply blocks and scales."""
                _ = model, config
                blocks, scales = (self.collected[pattern][0] for pattern in self.source_patterns)
                return {layer_name: blocks.float() * scales.float()[:, None]}

        class _Config(SimpleNamespace):
            """Stand-in for a quantization config."""

            @classmethod
            def from_dict(cls, values: dict[str, Any]) -> _Config:
                """Create the config. Only the format ``tiny`` exists."""
                if values["quant_method"] != "tiny":
                    raise ValueError("Unknown quantization type")
                return cls(**values)

        class _Quantizer:
            """Stand-in for a quantizer of ``transformers``."""

            def __init__(self, config: _Config) -> None:
                """Keep the config."""
                self.quantization_config: _Config = config

            def get_load_operations(self) -> dict[str, Any]:
                """Name the steps."""
                return {"dequantize": object}

        def _with_steps(model: Any, key_mapping: Any = None, hf_quantizer: Any = None) -> list[Any]:
            """Add the step of the quantizer to an empty table."""
            _ = model, key_mapping
            if hf_quantizer is None:
                return []
            step: Any = _Expand([r"weight_blocks$", r"weight_scales$"], ["weight"], "expand")
            step.operations = [SimpleNamespace(hf_quantizer=hf_quantizer)]
            return [step]

        class _Net(_PreTrainedModel):
            """Model with one layer."""

            def __init__(self, config: Any) -> None:
                """Create the layer."""
                super().__init__()
                self.config: Any = config
                self.asked: dict[str, Any] = {}
                self.up: torch.nn.Linear = torch.nn.Linear(4, 4, bias=False)

        auto: Any = ModuleType("transformers.quantizers.auto")
        auto.AutoQuantizationConfig = _Config
        auto.AutoHfQuantizer = SimpleNamespace(from_config=lambda config, pre_quantized: _Quantizer(config))
        blocks, scales = torch.arange(16, dtype=torch.uint8).view(4, 4), torch.tensor([1, 2, 3, 4], dtype=torch.int8)
        with self._environment() as root, mock.patch.dict(sys.modules, {"transformers.quantizers.auto": auto}):
            sys.modules["transformers.conversion_mapping"].__dict__["get_model_conversion_mapping"] = _with_steps
            save_file({"up.weight_blocks": blocks, "up.weight_scales": scales}, root / "model.safetensors")
            config = SimpleNamespace(quantization_config={"quant_method": "tiny"})

            def _create(config: Any, **asked: Any) -> _Net:
                """Create the model, and remember the arguments."""
                net = _Net(config)
                net.asked = asked
                return net

            with mock.patch.object(_Net, "_from_config", _create, create=True):
                model: Any = _from_pretrained_direct(_Net, root, config=config, device_map="densor:0")
                torch.testing.assert_close(model.up.weight.detach().cpu().float(), blocks.float() * scales[:, None])
                self.assertFalse(hasattr(model.config, "quantization_config"))
                self.assertTrue(hasattr(config, "quantization_config"))
                # save_pretrained must not write the plain weight under the names of the old format.
                self.assertEqual(model._weight_conversions, [])
                self.assertEqual(model.asked["dtype"], torch.bfloat16)
                for options in ({"load_in_4bit": True}, {"quantization_config": {"quant_method": "unknown"}}):
                    with self.subTest(options=options), self.assertRaisesRegex(ValueError, "Unsupported quant_method"):
                        _from_pretrained_direct(_Net, root, config=config, device_map="densor:0", **options)
                other = SimpleNamespace(quantization_config={"quant_method": "unknown"})
                with self.assertRaisesRegex(ValueError, "Unsupported quant_method"):
                    _from_pretrained_direct(_Net, root, config=other, device_map="densor:0")

    def test_format_as_a_member_of_an_enum(self) -> None:
        """The config objects of ``transformers`` name the format with an enum. densor still uses its own layers."""

        class _Method(str, Enum):  # noqa: UP042 - the text of a StrEnum member is its value, which hides the error
            """Stand-in for ``QuantizationMethod``."""

            FP8 = "fp8"

        given = SimpleNamespace(quant_method=_Method.FP8)
        for config, options in ((SimpleNamespace(), {"quantization_config": given}), (SimpleNamespace(quantization_config=given), {})):
            self.assertIsNone(resolve_dequantizer(config, options))
            spec = resolve_quant_spec(config, options)
            assert spec is not None
            self.assertEqual(spec.method, QuantMethod.FP8)

    def test_result_of_a_split_is_quantized_on_the_fly(self) -> None:
        """A projection that comes from a split gets the requested quantization.

        ``save_pretrained`` cannot merge the quantized projections, so it must not get the split entry.
        """
        ckpt, expected = _checkpoint()
        with self._environment() as root:
            save_file(ckpt, root / "model.safetensors")
            quantization = {"load_in_8bit": True, "modules_to_not_convert": ["head", "norm"]}
            model = _from_pretrained_direct(
                _Model, root, config=SimpleNamespace(), device_map="densor:0", quantization_config=quantization
            )
            layers: Any = model.model.layers
            for name in ("q", "v"):
                module = getattr(layers[1], name)
                self.assertEqual(module.weight.dtype, torch.int8)
                out = module(torch.eye(4).to("densor:0")).cpu().T
                self.assertTrue(torch.allclose(out, expected[f"model.layers.1.{name}.weight"], atol=0.05))
            kept = [entry.operations for entry in model._weight_conversions if isinstance(entry, _Converter)]
            self.assertEqual(kept, [["merge"]])

    def test_quantized_checkpoint_with_old_names(self) -> None:
        """A renamed FP8 weight finds its scale, and the scale keeps its dtype."""
        ckpt, expected = _checkpoint()
        for layer in range(2):
            name = f"encoder.layer.{layer}.LayerNorm.weight"
            ckpt[name], ckpt[f"{name}_scale_inv"] = quantize_linear_to_fp8(ckpt[name])
        scale = ckpt["encoder.layer.1.LayerNorm.weight_scale_inv"]
        with self._environment() as root:
            save_file(ckpt, root / "model.safetensors")
            quantization = {"quant_method": "fp8", "modules_to_not_convert": ["head", "q", "v"]}
            model = _from_pretrained_direct(
                _Model,
                root,
                config=SimpleNamespace(),
                device_map="densor:0",
                dtype=torch.float16,
                quantization_config=quantization,
            )
            layers: Any = model.model.layers
            norm = layers[1].norm
            self.assertIsInstance(norm, DensorFP8Linear)
            self.assertTrue(torch.equal(norm.weight.cpu(), ckpt["encoder.layer.1.LayerNorm.weight"]))
            self.assertEqual(norm.weight_scale_inv.dtype, torch.float32)
            self.assertTrue(torch.equal(norm.weight_scale_inv.cpu(), scale))
            self.assertEqual(layers[1].q.weight.dtype, torch.float16)
            out = norm(torch.eye(4).to("densor:0")).cpu().T
            self.assertTrue(torch.allclose(out, expected["model.layers.1.norm.weight"], atol=0.2))

    def test_adapter_with_old_names(self) -> None:
        """A LoRA adapter gets the renames of the base checkpoint, and unused tensors are reported."""
        ckpt, expected = _checkpoint()
        factors = {"A": torch.randn(2, 4), "B": torch.randn(4, 2)}
        saved = torch.randn(4, 4)

        def _adapter(path: Path, modules: list[str]) -> dict[str, torch.Tensor]:
            """Write an adapter.

            Args:
                path: New directory.
                modules: Names of the modules with LoRA factors.

            Returns:
                Content of the adapter file.
            """
            path.mkdir()
            tensors = {
                f"base_model.model.{module}.lora_{kind}.weight": factor.clone()
                for module in modules
                for kind, factor in factors.items()
            }
            config = {"peft_type": "LORA", "base_model_name_or_path": str(path.parent), "r": 2, "lora_alpha": 2}
            config["alpha_pattern"] = {"encoder.layer.0.LayerNorm": 6}
            (path / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
            save_file(tensors, path / "adapter_model.safetensors")
            return tensors

        options: dict[str, Any] = {"config": SimpleNamespace(), "device_map": "densor:0"}
        with self._environment() as root:
            save_file(ckpt, root / "model.safetensors")
            # The base weight ``qv`` is split, so its factors have no module.
            unused = _adapter(root / "unused", ["encoder.layer.0.qv", "encoder.layer.7.LayerNorm"])
            tensors = _adapter(root / "adapter", ["encoder.layer.0.LayerNorm"])
            saved_key = "base_model.model.encoder.layer.1.LayerNorm.modules_to_save.default.weight"
            save_file({**tensors, **unused, saved_key: saved}, root / "adapter" / "adapter_model.safetensors")
            with self.assertLogs("densor.hf_peft", "WARNING") as logs:
                model, info = _from_pretrained_direct(_Model, root / "adapter", output_loading_info=True, **options)
            self.assertEqual(set(info["unexpected_keys"]), set(unused))
            self.assertIn("encoder.layer.0.qv.lora_A", logs.output[0])
            layers: Any = model.model.layers
            out = layers[0].norm(torch.eye(4).to("densor:0")).cpu().T
            merged = expected["model.layers.0.norm.weight"] + 3 * factors["B"] @ factors["A"]
            self.assertTrue(torch.allclose(out, merged, atol=1e-5))
            self.assertTrue(torch.equal(layers[1].norm.weight.cpu(), saved))
            with self.assertRaisesRegex(ValueError, r"can use no tensor of the adapter.*encoder\.layer\.0\.qv"):
                _from_pretrained_direct(_Model, root / "unused", **options)

    def test_errors_name_the_checkpoint_tensors_and_free_the_shards(self) -> None:
        """Missing, unknown, and quantized parts give a clear error."""
        ckpt, _ = _checkpoint()
        missing = {key: value for key, value in ckpt.items() if ".experts.3." not in key}
        unknown = {key.replace(".experts.", ".specialists."): value for key, value in ckpt.items()}
        fp8 = {key: value.to(torch.float8_e4m3fn) if ".gate" in key else value for key, value in ckpt.items()}
        cases = (
            (missing, ValueError, r"Shape mismatch for 'model.layers.0.experts'.*11 checkpoint tensor\(s\)"),
            (unknown, RuntimeError, r"model\.layers\.0\.experts.*encoder\.layer\.0\.specialists\.0\.up"),
            (fp8, ValueError, r"quantized checkpoint tensors.*experts\.0\.gate"),
        )
        with self._environment() as root:
            for index, (content, error, pattern) in enumerate(cases):
                path = root / f"{index}.safetensors"
                save_file(content, path)
                with self.subTest(pattern=pattern), self.assertRaisesRegex(error, pattern):
                    load_and_assign_into_model(_meta_model(), path, finalize=True)
                self.assertEqual(len(densor.RUNTIME._storages), 0)

    def test_without_the_table_names_stay_the_same(self) -> None:
        """An old ``transformers`` and a plain module use the names of the checkpoint."""
        ckpt, expected = _checkpoint()
        with self._environment(with_table=False) as root:
            self.assertIsNone(resolve_checkpoint_names(_meta_model(), list(ckpt)).transforms)
            path = root / "model.safetensors"
            save_file({key: value.clone() for key, value in expected.items() if key != "head.weight"}, path)
            model = _meta_model()
            load_and_assign_into_model(model, path, finalize=True)
            self._assert_state(model, expected)
        with self._environment():
            self.assertIsNone(resolve_checkpoint_names(_Core(), list(ckpt)).transforms)

    def test_new_names_are_not_renamed_again(self) -> None:
        """A name that only the model has in its old form stays."""
        with self._environment():
            model: Any = _meta_model()
            model.model.LayerNorm = torch.nn.Linear(1, 1, device=Backend.META)
            names = resolve_checkpoint_names(model, ["model.LayerNorm.weight", "layers.0.LayerNorm.weight"]).names
        self.assertEqual(names["model.LayerNorm.weight"], "model.LayerNorm.weight")
        self.assertEqual(names["layers.0.LayerNorm.weight"], "layers.0.norm.weight")


@unittest.skipUnless(
    importlib.util.find_spec("transformers") is not None
    and importlib.util.find_spec("transformers.conversion_mapping") is not None,
    "transformers 5 is not installed",
)
class RealTableTests(unittest.TestCase):
    """Use the real table of ``transformers`` with tiny random models."""

    def tearDown(self) -> None:
        """Remove the hooks and the runtime state."""
        densor.disable_hf()
        _reset_runtime()

    def test_vit_and_mixtral_give_the_same_output(self) -> None:
        """One family with renames and one family with merged experts load and run."""
        transformers: Any = importlib.import_module("transformers")
        torch.manual_seed(0)
        size: dict[str, int] = {
            "hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 32
        }
        vit = transformers.ViTForImageClassification(transformers.ViTConfig(**size, image_size=16, patch_size=8))
        mixtral = transformers.MixtralForCausalLM(
            transformers.MixtralConfig(**size, vocab_size=32, num_key_value_heads=1, num_local_experts=_EXPERTS)
        )
        cases: list[tuple[Any, str, torch.Tensor]] = [
            (vit, "pixel_values", torch.randn(1, 3, 16, 16)),
            (mixtral, "input_ids", torch.arange(6)[None]),
        ]
        densor.enable_hf()
        with tempfile.TemporaryDirectory() as td, LocalCluster(num_workers=1, device=Backend.CPU), torch.no_grad():
            for number, (model, name, data) in enumerate(cases):
                path = Path(td) / str(number)
                model.eval().save_pretrained(path)
                loaded = type(model).from_pretrained(path, device_map="densor:0")
                output = loaded(**{name: data.to("densor:0")}).logits.cpu()
                self.assertTrue(torch.allclose(output, model(**{name: data}).logits, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
