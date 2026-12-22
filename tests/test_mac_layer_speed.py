"""Tests for the faster matrix products and the attention with shared key heads."""

from __future__ import annotations

import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from densor.enums import Backend
from densor.judge.cluster import LocalCluster
from densor.worker import matmul, ops_llm


def _small_blocks() -> mock._patch_dict:
    """Return a patch that makes the blocks small, so that small matrices need several."""
    sizes = {"_MPS_BLOCK_ROWS": 40, "_MPS_BLOCK_INPUTS": 32, "_MPS_BLOCK_OUTPUTS": 24}
    return mock.patch.dict(vars(matmul), sizes)


class BlockProductTests(unittest.TestCase):
    """Matrix products in ``float32`` blocks."""

    def _check(self, device: str) -> None:
        """Compare products around the block borders with ``float64``.

        Args:
            device: Device of the operands.
        """
        torch.manual_seed(0)
        for rows, inputs, outputs in ((1, 1, 1), (40, 32, 24), (41, 33, 25), (100, 70, 60), (39, 95, 7)):
            a, stored = torch.randn(rows, inputs).bfloat16(), torch.randn(outputs + 1, inputs + 2).bfloat16()
            b = stored[1:, 2:].t()
            placed_b = stored.to(device)[1:, 2:].t()
            exact = a.double() @ b.double()
            for bias in (None, torch.randn(outputs), torch.randn(rows, 1), torch.randn(rows, outputs), torch.randn(())):
                beta, alpha = (1.0, 1.0) if bias is None else (0.5, -2.0)
                expected = exact if bias is None else 0.5 * bias.bfloat16().double() - 2.0 * exact
                with self.subTest(shape=(rows, inputs, outputs), bias=None if bias is None else tuple(bias.shape)):
                    placed = None if bias is None else bias.bfloat16().to(device)
                    found = matmul._product_in_blocks(a.to(device), placed_b, placed, beta=beta, alpha=alpha)
                    self.assertEqual(found.dtype, torch.bfloat16)
                    self.assertTrue(found.is_contiguous())
                    torch.testing.assert_close(found.cpu().double(), expected, rtol=2**-7, atol=1e-4)
        nan = torch.full((outputs,), float("nan"), dtype=torch.bfloat16, device=device)
        found = matmul._product_in_blocks(a.to(device), placed_b, nan, beta=0, alpha=1)
        self.assertFalse(bool(found.isnan().any()))

    def test_blocks_on_the_cpu(self) -> None:
        """All block borders, views, and kinds of bias give the right values."""
        with _small_blocks():
            self._check("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_blocks_on_mps(self) -> None:
        """The blocks give the right values on MPS."""
        with _small_blocks():
            self._check("mps")

    def test_other_products_use_pytorch(self) -> None:
        """A product that is not on MPS does not use blocks."""
        a, b = torch.randn(300, 8).bfloat16(), torch.randn(8, 5).bfloat16()
        with mock.patch.object(matmul, "_product_in_blocks") as blocks:
            torch.testing.assert_close(matmul.matrix_product(a, b), a @ b)
            bias = torch.randn(5).bfloat16()
            found = matmul.matrix_product(a, b, bias, beta=2, alpha=3)
            torch.testing.assert_close(found, torch.addmm(bias, a, b, beta=2, alpha=3))
            blocks.assert_not_called()

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_mps_worker_uses_blocks_for_many_rows(self) -> None:
        """A worker uses blocks for a long prompt, and the normal product for few rows or another type."""
        torch.manual_seed(0)
        original = matmul._product_in_blocks
        with (
            LocalCluster(num_workers=1, device=Backend.MPS),
            _small_blocks(),
            mock.patch.object(matmul, "_product_in_blocks", side_effect=original) as blocks,
        ):
            for rows, dtype, calls in ((512, torch.bfloat16, 2), (511, torch.bfloat16, 0), (512, torch.float16, 0)):
                with self.subTest(rows=rows, dtype=dtype):
                    blocks.reset_mock()
                    x, weight, bias = (torch.randn(*s).to(dtype) for s in ((1, rows, 50), (30, 50), (30,)))
                    placed = [t.to("densor:0") for t in (x, weight, bias)]
                    found = [F.linear(placed[0], placed[1]).cpu(), F.linear(placed[0], placed[1], placed[2]).cpu()]
                    for result, expected in zip(
                        found, (F.linear(x.double(), weight.double()), F.linear(x.double(), weight.double(), bias.double())), strict=True
                    ):
                        torch.testing.assert_close(result.double(), expected, rtol=2**-6, atol=0.02)
                    self.assertEqual(blocks.call_count, calls)
            a, b = torch.randn(512, 50).to("mps", torch.bfloat16), torch.randn(50, 30).to("mps", torch.bfloat16)
            for rows, calls in ((1, 0), (2, 1)):
                blocks.reset_mock()
                matmul.matrix_product(a.repeat(rows, 1), b)
                self.assertEqual(blocks.call_count, calls)


class SharedHeadsTests(unittest.TestCase):
    """Attention in which several query heads share one key head."""

    def test_same_result_as_copied_heads(self) -> None:
        """All kinds of masks give the result of repeated keys and values."""
        torch.manual_seed(0)
        for count in (1, 3):
            q, k, v = torch.randn(2, 6, count, 8), torch.randn(2, 2, 20, 8), torch.randn(2, 2, 20, 5)
            copies = [t.repeat_interleave(3, 1) for t in (k, v)]
            for name, mask, causal in (
                ("no mask", None, False),
                ("causal", None, True),
                ("bool", torch.rand(2, 1, count, 20) > 0.3, False),
                ("per head", torch.rand(2, 6, count, 20) > 0.3, False),
                ("additive", torch.randn(count, 20), False),
            ):
                with self.subTest(count=count, mask=name):
                    expected = F.scaled_dot_product_attention(q, copies[0], copies[1], attn_mask=mask, is_causal=causal)
                    found = ops_llm.attention_with_matmul(q, k, v, mask, is_causal=causal)
                    torch.testing.assert_close(found, expected)
                    one = ops_llm.attention_with_matmul(q[0], k[0], v[0], None if mask is None or mask.ndim < 4 else mask[0], is_causal=causal)
                    if name != "additive":
                        torch.testing.assert_close(one, expected[0])
        with self.assertRaises(ValueError):
            ops_llm.attention_with_matmul(torch.randn(1, 6, 2, 8), torch.randn(1, 4, 20, 8), torch.randn(1, 4, 20, 8))

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_mps_worker_does_not_copy_the_keys(self) -> None:
        """One new token with shared heads uses the matrix products for each number of keys."""
        torch.manual_seed(0)
        original = ops_llm.attention_with_matmul
        with (
            LocalCluster(num_workers=1, device=Backend.MPS),
            mock.patch.object(ops_llm, "attention_with_matmul", side_effect=original) as products,
        ):
            for queries, keys, calls in ((1, 30, 1), (1, 1100, 1), (9, 30, 0)):
                with self.subTest(queries=queries, keys=keys):
                    products.reset_mock()
                    q, k, v = (torch.randn(1, h, n, 64).bfloat16() for h, n in ((8, queries), (2, keys), (2, keys)))
                    placed = [t.to("densor:0") for t in (q, k, v)]
                    found = F.scaled_dot_product_attention(placed[0], placed[1], placed[2], enable_gqa=True).cpu()
                    expected = F.scaled_dot_product_attention(
                        q.float(), k.float().repeat_interleave(4, 1), v.float().repeat_interleave(4, 1)
                    )
                    torch.testing.assert_close(found.float(), expected, rtol=0.05, atol=0.02)
                    self.assertEqual(products.call_count, calls)


if __name__ == "__main__":
    unittest.main()
