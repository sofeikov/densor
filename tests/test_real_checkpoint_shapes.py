"""Tests for model structures that real checkpoints have and small test models do not."""

from __future__ import annotations

import sys
import types
import unittest
from collections import OrderedDict
from typing import Any
from unittest import mock

import torch
from torch import nn

from densor.enums import Backend
from densor.hf_placement import _collect_placement_blocks, _move_tensors_to_device
from densor.resilience import BackoffPolicy
from densor.safetensors_loader import _create_missing_parameters


class _Output(OrderedDict[str, Any]):
    """Small copy of the output class of ``transformers``: a dict with attributes and integer indices."""

    def __setitem__(self, key: str, value: Any) -> None:
        """Set the item and the attribute."""
        super().__setitem__(key, value)
        super().__setattr__(key, value)

    def first(self) -> Any:
        """Return the first value."""
        return next(iter(self.values()))


class _Stage(nn.Module):
    """Stage of a network with a list of blocks and a tensor of its own."""

    def __init__(self) -> None:
        """Create the stage."""
        super().__init__()
        self.scale: nn.Parameter = nn.Parameter(torch.ones(3))
        self.layers: nn.ModuleList = nn.ModuleList([nn.Linear(2, 2, bias=False) for _ in range(2)])


class _Model(nn.Module):
    """Model with lists at several depths."""

    def __init__(self) -> None:
        """Create the model."""
        super().__init__()
        self.stem: nn.Sequential = nn.Sequential(nn.Linear(2, 2, bias=False), nn.ReLU())
        self.encoder: nn.Module = nn.Module()
        self.encoder.vision = _Stage()
        self.stages: nn.Sequential = nn.Sequential(nn.Sequential(nn.Linear(2, 2)), nn.Sequential(nn.Linear(2, 2)))


class _LoadedModel(nn.Module):
    """Model of ``transformers`` with one layer that the checkpoint does not have."""

    def __init__(self) -> None:
        """Create the model with a missing layer that two modules share."""
        super().__init__()
        self.body: nn.Linear = nn.Linear(2, 2)
        self.norm: nn.LayerNorm = nn.LayerNorm(2, device="meta")
        self.same_norm: nn.LayerNorm = self.norm
        self.tied: nn.Module = nn.Module()
        self.tied.weight = self.norm.weight
        self.norm.__dict__["_is_hf_initialized"] = True

    def initialize_weights(self) -> None:
        """Exist, as in ``transformers``."""


class PlacementBlockTests(unittest.TestCase):
    """The blocks of a model are the items of its lists, at any depth."""

    def test_blocks_at_any_depth(self) -> None:
        """Each tensor belongs to one block, and a stem without nested modules stays one block."""
        model = _Model()
        blocks = dict(_collect_placement_blocks(model))
        self.assertEqual(
            blocks,
            {
                "stem": 16,
                "encoder.vision": 12,
                "encoder.vision.layers.0": 16,
                "encoder.vision.layers.1": 16,
                "stages.0": 24,
                "stages.1": 24,
            },
        )
        self.assertEqual(sum(blocks.values()), sum(p.numel() * 4 for p in model.parameters()))

    def test_model_without_children(self) -> None:
        """A model that is one layer is one block."""
        self.assertEqual(_collect_placement_blocks(nn.Linear(2, 2)), [("", 24)])


class ModelOutputTests(unittest.TestCase):
    """A result keeps its class when its tensors move to another device."""

    def test_class_of_a_dict_stays(self) -> None:
        """Attributes and items show the moved tensors, and the original does not change."""
        output = _Output()
        output["hidden"] = torch.ones(2)
        output["cache"] = "text"
        moved = _move_tensors_to_device(output, torch.device("meta"))
        self.assertIs(type(moved), _Output)
        self.assertEqual((moved["hidden"].device.type, moved.hidden.device.type), ("meta", "meta"))
        self.assertEqual((moved.first().device.type, moved["cache"]), ("meta", "text"))
        self.assertEqual(output["hidden"].device.type, Backend.CPU)

    def test_plain_dict_is_a_new_dict(self) -> None:
        """A plain dict does not change in place."""
        plain = {"x": torch.ones(2)}
        self.assertEqual(_move_tensors_to_device(plain, torch.device("meta"))["x"].device.type, "meta")
        self.assertEqual(plain["x"].device.type, Backend.CPU)


class MissingParameterTests(unittest.TestCase):
    """A checkpoint can leave out a layer, as in plain ``transformers``."""

    def _create(self, unexpected: list[str], loaded: bool = True) -> tuple[bool, _LoadedModel]:
        """Create the missing parameters of a new model."""
        model = _LoadedModel()
        names = [name for name, param in model.named_parameters() if param.is_meta]
        module = {"transformers.initialization": types.ModuleType("transformers.initialization")} if loaded else {}
        with mock.patch.dict(sys.modules, module):
            if not loaded:
                sys.modules.pop("transformers.initialization", None)
            return _create_missing_parameters(model, names, unexpected), model

    def test_missing_layer_gets_memory(self) -> None:
        """The layer exists on the CPU, is still shared, and is marked for new values."""
        done, model = self._create(["old_head.kernel"])
        self.assertTrue(done)
        self.assertEqual(model.norm.weight.device.type, Backend.CPU)
        self.assertIs(model.norm.weight, model.same_norm.weight)
        self.assertIs(model.norm.weight, model.tied.weight)
        self.assertFalse(hasattr(model.norm, "_is_hf_initialized"))

    def test_probably_renamed_layer_is_refused(self) -> None:
        """A checkpoint tensor with the same end of its name is a sign of a wrong name."""
        self.assertFalse(self._create(["model.norm.weight"])[0])

    def test_without_transformers(self) -> None:
        """Without the start values of ``transformers``, the layer stays missing."""
        self.assertFalse(self._create([], loaded=False)[0])


class ReconnectDelayTests(unittest.TestCase):
    """A client that failed very often still computes a delay."""

    def test_many_attempts(self) -> None:
        """The delay stays at the maximum. Before, attempt 1,026 stopped the thread that sends commands."""
        policy = BackoffPolicy(initial_s=0.5, max_s=4.0, factor=2.0, jitter=0.0)
        self.assertEqual(policy.compute_delay(5000), 4.0)


if __name__ == "__main__":
    unittest.main()
