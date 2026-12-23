"""Tests for the memory functions of ``torch.accelerator`` with densor as the accelerator."""

from __future__ import annotations

import unittest
from typing import Any

import torch

import densor  # noqa: F401
from densor.enums import Backend
from densor.judge.cluster import LocalCluster

# PyTorch 2.8 does not have these functions.
_ACCELERATOR: Any = torch.accelerator


@unittest.skipUnless(hasattr(torch.accelerator, "memory_allocated"), "needs PyTorch 2.9 or later")
class AcceleratorMemoryTests(unittest.TestCase):
    """Libraries that do not know densor can free and read its memory."""

    def test_memory_functions(self) -> None:
        """The functions count the shards of all workers and keep the data."""
        with LocalCluster(num_workers=2, device=Backend.CPU):
            before = _ACCELERATOR.memory_allocated()
            x = torch.ones(64, 64, device="densor:0")
            self.assertEqual(_ACCELERATOR.memory_allocated() - before, 64 * 64 * 4)
            _ACCELERATOR.empty_cache()
            _ACCELERATOR.reset_peak_memory_stats()
            self.assertEqual(x.sum().item(), 64 * 64)


if __name__ == "__main__":
    unittest.main()
