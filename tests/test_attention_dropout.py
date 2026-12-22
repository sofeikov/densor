"""Tests for the dropout of attention weights in the forward and the backward step."""

from __future__ import annotations

import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from densor.enums import Backend
from densor.judge.cluster import LocalCluster
from densor.worker import ops_llm


class AttentionDropoutTests(unittest.TestCase):
    """The backward step drops the same attention weights as the forward step."""

    def _check(self, device: Backend) -> None:
        """Compare output and gradients of a worker with autograd on the CPU for one known mask.

        Args:
            device: Backend of the worker.
        """
        torch.manual_seed(0)
        original = ops_llm._dropout_mask
        with (
            LocalCluster(num_workers=1, device=device),
            mock.patch.object(ops_llm, "_dropout_mask", side_effect=original) as masks,
        ):
            for heads, queries, keys, kind in (
                (4, 6, 6, "causal"),
                (2, 5, 9, "none"),
                (4, 1, 1100, "none"),
                (2, 3, 7, "bool"),
                (4, 3, 7, "additive"),
            ):
                with self.subTest(heads=heads, queries=queries, keys=keys, mask=kind):
                    masks.reset_mock()
                    inputs = [torch.randn(2, h, n, 16) for h, n in ((heads, queries), (2, keys), (2, keys))]
                    mask = torch.randn(queries, keys)
                    mask = {"bool": mask > -0.5, "additive": mask}.get(kind)
                    if mask is not None and mask.dtype == torch.bool:
                        mask[:, 0] = True
                    direction = torch.randn(2, heads, queries, 16)
                    placed = [t.to("densor:0").requires_grad_() for t in inputs]
                    found = F.scaled_dot_product_attention(
                        placed[0],
                        placed[1],
                        placed[2],
                        None if mask is None else mask.to("densor:0"),
                        dropout_p=0.4,
                        is_causal=kind == "causal",
                        enable_gqa=True,
                    )
                    (found * direction.to("densor:0")).sum().backward()
                    gradients = [t.grad.cpu() for t in placed if t.grad is not None]
                    self.assertEqual(masks.call_count, 2)
                    calls = [original(*c.args, **c.kwargs).cpu() for c in masks.call_args_list]
                    self.assertTrue(torch.equal(calls[0], calls[1]))
                    self.assertGreater(int((calls[0] == 0).sum()), 0)
                    q, k, v = (t.clone().requires_grad_() for t in inputs)
                    copies = [t.repeat_interleave(heads // 2, 1) for t in (k, v)]
                    scores = q @ copies[0].transpose(-1, -2) / 4
                    if kind == "causal":
                        scores = scores.masked_fill(~torch.ones(queries, keys, dtype=torch.bool).tril(), float("-inf"))
                    elif mask is not None:
                        scores = scores.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool else scores + mask
                    expected = (scores.softmax(-1) * calls[0] / 0.6) @ copies[1]
                    torch.testing.assert_close(found.detach().cpu(), expected.detach(), rtol=1e-4, atol=1e-4)
                    (expected * direction).sum().backward()
                    for gradient, tensor in zip(gradients, (q, k, v), strict=True):
                        torch.testing.assert_close(gradient, tensor.grad, rtol=1e-3, atol=1e-4)

    def test_gradients_on_the_cpu(self) -> None:
        """Output and gradients agree on a CPU worker."""
        self._check(Backend.CPU)

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_gradients_on_mps(self) -> None:
        """Output and gradients agree on an MPS worker, also for one query and many keys."""
        self._check(Backend.MPS)

    def test_mask(self) -> None:
        """One seed gives one mask on each target, with the right share of dropped weights."""
        cpu, shape = torch.device("cpu"), torch.Size((2, 3, 50, 41))
        whole = ops_llm._dropout_mask(shape, 0.25, 7, worker=cpu, target=cpu)
        self.assertAlmostEqual(float(whole.mean()), 0.75, delta=0.02)
        self.assertEqual(set(whole.unique().tolist()), {0.0, 1.0})
        self.assertFalse(torch.equal(whole, ops_llm._dropout_mask(shape, 0.25, 8, worker=cpu, target=cpu)))
        if torch.backends.mps.is_available():
            mps = torch.device("mps")
            on_mps = ops_llm._dropout_mask(shape, 0.25, 7, worker=mps, target=mps)
            self.assertAlmostEqual(float(on_mps.mean()), 0.75, delta=0.02)
            # A step that runs on the CPU of the same worker drops the same weights.
            on_cpu = ops_llm._dropout_mask(shape, 0.25, 7, worker=mps, target=cpu)
            self.assertTrue(torch.equal(on_cpu, on_mps.cpu()))
        with mock.patch.object(ops_llm, "_DROPOUT_PART", 1000):
            parts = ops_llm._dropout_mask(shape, 0.25, 7, worker=cpu, target=cpu)
            self.assertAlmostEqual(float(parts.mean()), 0.75, delta=0.02)
            self.assertFalse(torch.equal(parts[0, 0, :24], parts[0, 1, :24]))


if __name__ == "__main__":
    unittest.main()
