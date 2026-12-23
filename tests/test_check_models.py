"""Tests of the tool that compares real checkpoints with plain PyTorch. They need no checkpoint."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest import mock

import torch
from typer.testing import CliRunner


def _load_tool() -> ModuleType:
    """Load the script, which is not a part of the package.

    Returns:
        Module of the tool.
    """
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_models.py"
    spec = importlib.util.spec_from_file_location("densor_check_models", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check_models: ModuleType = _load_tool()


class CheckModelsTests(unittest.TestCase):
    """Comparison of results, and the report."""

    def test_error(self) -> None:
        """The error is relative to the length of the reference, and other names, shapes, or infinite values never pass."""
        want = {"a": torch.tensor([3.0, 4.0]), "b": torch.tensor([1.0, -math.inf, math.nan])}
        self.assertEqual(check_models.errors_of(want, want), {"a": 0.0, "b": 0.0})
        self.assertAlmostEqual(check_models.errors_of({**want, "a": torch.tensor([3.0, 4.5])}, want)["a"], 0.1)
        wrong = (
            {"a": want["a"]},
            {**want, "b": torch.ones(2)},
            {**want, "b": torch.tensor([1.0, 2.0, math.nan])},
            {**want, "b": torch.tensor([1.0, math.inf, math.nan])},
            {**want, "b": torch.tensor([1.0, math.nan, math.nan])},
        )
        for found in wrong:
            self.assertEqual(check_models.errors_of(found, want), {"a": 0.0, "b": math.inf})

    def test_limit(self) -> None:
        """Each tensor has its own limit, and a second run that is not comparable raises no limit."""
        self.assertEqual(check_models.too_large({"side": 0.9, "main": 1e-3}, {"side": 0.5, "main": 5e-4}), [])
        self.assertEqual(check_models.too_large({"side": 0.9, "main": 0.6}, {"side": 0.5, "main": 1e-6}), ["main"])
        for value in (math.inf, math.nan, 0.5):
            self.assertEqual(check_models.too_large({"main": value}, {"main": math.inf}), ["main"])

    def test_difference(self) -> None:
        """A box can move by less than one pixel, but a label or a token must be equal."""
        task = check_models.Task.DETECTION
        self.assertEqual(check_models.difference([["17", 10.0]], [["17", 10.9]], task), "")
        self.assertIn("in place of", check_models.difference([["17", 10.0]], [["17", 11.0]], task))
        self.assertIn("in place of", check_models.difference([["18", 10.0]], [["17", 10.0]], task))
        self.assertIn("in place of", check_models.difference([5, 6], [5], check_models.Task.TEXT))

    def test_failed_run_is_in_the_report(self) -> None:
        """A run that fails replaces the result of the earlier run."""
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            for mode, value in (("reference", 1.0), ("rtx", 1.0), ("mac", 1.5)):
                if mode == "rtx":
                    self.assertIn("| - | - | - | not run |", self._row(out))
                torch.save({"x": torch.tensor([value])}, out / f"t5-base.{mode}.pt")
                (out / f"t5-base.{mode}.json").write_text(json.dumps({"case": "t5-base", "forward_s": [0.25], "result": [1]}))
            row = self._row(out)
            self.assertIn("| 0.0e+00 | 5.0e-01 HIGH | - | mac: error of `x` is 5.0e-01 |", row)
            with mock.patch.object(check_models, "prepare", side_effect=ValueError("no input\nmore")):
                result = CliRunner().invoke(check_models.app, ["run", "t5-base", "rtx", "--out", folder])
            self.assertIsInstance(result.exception, ValueError)
            self.assertFalse((out / "t5-base.rtx.pt").exists())
            self.assertIn("| FAILED | 5.0e-01 HIGH | - | rtx: ValueError: no input; mac:", self._row(out))

    def _row(self, out: Path) -> str:
        """Return the first line of the report for the checkpoint of the test.

        Args:
            out: Directory with the results.

        Returns:
            Line of the table.
        """
        shown = CliRunner().invoke(check_models.app, ["report", "--out", str(out)])
        self.assertEqual(shown.exit_code, 0, shown.output)
        return next(line for line in shown.output.splitlines() if "google-t5/t5-base" in line)


if __name__ == "__main__":
    unittest.main()
