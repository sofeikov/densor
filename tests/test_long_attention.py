"""Tests for attention with few queries and many keys."""

from __future__ import annotations

import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from densor.enums import Backend
from densor.judge.cluster import LocalCluster
from densor.worker import ops_llm


class LongAttentionTests(unittest.TestCase):
    """The decode step of a long sequence."""

    def test_matmul_gives_the_same_result(self) -> None:
        """The matrix products match PyTorch for all kinds of masks."""
        torch.manual_seed(0)
        q, k, v = torch.randn(2, 6, 3, 8), torch.randn(2, 6, 20, 8), torch.randn(2, 6, 20, 8)
        allowed = torch.rand(2, 1, 3, 20) > 0.3
        for name, mask, causal, scale in (
            ("no mask", None, False, None),
            ("causal", None, True, None),
            ("bool", allowed, False, 0.7),
            ("additive", torch.randn(2, 1, 3, 20), False, None),
        ):
            with self.subTest(mask=name):
                expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, scale=scale)
                found = ops_llm.attention_with_matmul(q, k, v, mask, is_causal=causal, scale=scale)
                torch.testing.assert_close(found, expected)
        few = ops_llm.attention_with_matmul(q, k[:, :2], v[:, :2])
        expected = F.scaled_dot_product_attention(q, k[:, :2].repeat_interleave(3, 1), v[:, :2].repeat_interleave(3, 1))
        torch.testing.assert_close(few, expected)

    def test_scores_have_32_bits(self) -> None:
        """Large scores are not infinite, and the result is as exact as the type of the values."""
        q, k = torch.full((1, 1, 1, 64), 100.0).half(), torch.full((1, 1, 30, 64), 100.0).half()
        found = ops_llm.attention_with_matmul(q, k, torch.ones(1, 1, 30, 64).half())
        torch.testing.assert_close(found, torch.ones(1, 1, 1, 64).half())
        torch.manual_seed(0)
        q, k, v = (torch.randn(1, 8, n, 64, dtype=torch.bfloat16) for n in (1, 2048, 2048))
        q = q * 4
        expected = F.scaled_dot_product_attention(q.double(), k.double(), v.double())
        error = (ops_llm.attention_with_matmul(q, k, v).double() - expected).norm() / expected.norm()
        self.assertLess(float(error), 0.005)

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_mps_worker_does_not_use_the_fused_kernel(self) -> None:
        """One query and many keys give the result of the CPU, and other shapes keep the fused kernel."""
        torch.manual_seed(0)
        original = ops_llm.attention_with_matmul
        with (
            LocalCluster(num_workers=1, device=Backend.MPS),
            mock.patch.object(ops_llm, "attention_with_matmul", side_effect=original) as safe,
        ):
            for queries, keys, calls in ((1, 1024, 1), (1, 1023, 0), (9, 1024, 0)):
                with self.subTest(queries=queries, keys=keys):
                    safe.reset_mock()
                    q, k, v = (torch.randn(4, 8, n, 64, dtype=torch.bfloat16) for n in (queries, keys, keys))
                    placed = [t.to("densor:0") for t in (q, k, v)]
                    found = F.scaled_dot_product_attention(placed[0], placed[1], placed[2]).cpu()
                    expected = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
                    torch.testing.assert_close(found.float(), expected, rtol=0.05, atol=0.02)
                    self.assertEqual(safe.call_count, calls)


if __name__ == "__main__":
    unittest.main()
