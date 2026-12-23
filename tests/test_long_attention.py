"""Tests for attention with few queries and many keys."""

from __future__ import annotations

import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from densor.enums import Backend
from densor.judge.cluster import LocalCluster
from densor.worker import metal_attention, ops_llm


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

    def test_parts_of_a_long_prompt(self) -> None:
        """Parts of the queries give the result of one call for each kind of mask, and causal parts read fewer keys."""
        torch.manual_seed(0)
        q, k, v = torch.randn(2, 6, 20, 8), torch.randn(2, 3, 20, 8), torch.randn(2, 3, 20, 5)
        for name, mask, causal in (
            ("no mask", None, False),
            ("causal", None, True),
            ("bool", torch.rand(2, 1, 20, 20) > 0.3, False),
            ("one row", torch.rand(1, 20) > 0.3, False),
            ("additive", torch.randn(20, 20), False),
        ):
            expected = ops_llm.attention_with_matmul(q, k, v, mask, is_causal=causal, scale=0.4)
            for rows in (1, 7, 19, 20):
                with (
                    self.subTest(mask=name, rows=rows),
                    mock.patch.object(ops_llm, "_MATMUL_SCORES", rows * 2 * 6 * 20),
                    mock.patch.object(torch, "softmax", side_effect=torch.softmax) as softmax,
                ):
                    found = ops_llm.attention_with_matmul(q, k, v, mask, is_causal=causal, scale=0.4)
                    torch.testing.assert_close(found, expected)
                    self.assertEqual(softmax.call_count, -(-20 // rows))
                    self.assertEqual(softmax.call_args_list[0].args[0].shape[-1], rows if causal else 20)

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_large_scores_on_mps(self) -> None:
        """Scores as in a real model, far from zero and close to each other, are not rounded to 16 bits."""
        generator = torch.Generator().manual_seed(0)
        with LocalCluster(num_workers=1, device=Backend.MPS):
            shapes = ((1, 60, 64), (1, 1100, 64), (1, 60, 80), (1, 60, 256), (1, 3, 128), (5, 1100, 64), (17, 60, 64), (60, 60, 64))
            for queries, keys, width in shapes:
                shared = torch.randn(width, generator=generator)
                q = 3 * shared + torch.randn(1, 8, queries, width, generator=generator)
                k = 3 * shared + torch.randn(1, 2, keys, width, generator=generator)
                v = torch.randn(1, 2, keys, width, generator=generator)
                allowed = torch.ones(queries, keys, dtype=torch.bool).tril(keys - queries)
                for dtype in (torch.bfloat16, torch.float16):
                    q, k, v = (t.to(dtype) for t in (q, k, v))
                    added = torch.zeros(queries, keys).masked_fill(~allowed, float("-inf"))
                    for name, options in (
                        ("no mask", {}),
                        ("bool", {"attn_mask": allowed}),
                        ("additive", {"attn_mask": added.to(dtype)}),
                        ("causal", {"is_causal": True}),
                    ):
                        for share in (1, 4):
                            with self.subTest(queries=queries, keys=keys, width=width, dtype=dtype, mask=name, share=share):
                                heads = [t if share == 4 else t.repeat_interleave(4, 1) for t in (k, v)]
                                placed = {n: t.to("densor:0") if isinstance(t, torch.Tensor) else t for n, t in options.items()}
                                found = F.scaled_dot_product_attention(
                                    q.to("densor:0"), *(t.to("densor:0") for t in heads), enable_gqa=share == 4, **placed
                                ).cpu()
                                full = {n: t.double() if isinstance(t, torch.Tensor) and t.is_floating_point() else t for n, t in options.items()}
                                expected = F.scaled_dot_product_attention(
                                    q.double(), *(t.double().repeat_interleave(4, 1) for t in (k, v)), **full
                                )
                                error = float((found.double() - expected).norm() / expected.norm())
                                self.assertLess(error, 0.006)

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_query_without_an_allowed_key_on_mps(self) -> None:
        """Such a query gives zeros as on CPU and CUDA, and a NaN in the inputs stays."""
        torch.manual_seed(0)
        with LocalCluster(num_workers=1, device=Backend.MPS):
            for queries, keys, dtype in (
                (1, 30, torch.bfloat16),
                (3, 1100, torch.float16),
                (20, 30, torch.bfloat16),
                (20, 30, torch.float32),
                (2, 30, torch.float32),
            ):
                q, k = torch.randn(1, 4, queries, 64, dtype=dtype), torch.randn(1, 4, keys, 64, dtype=dtype)
                allowed = torch.ones(queries, keys, dtype=torch.bool)
                allowed[0] = False
                for mask in (allowed, torch.zeros(queries, keys, dtype=dtype).masked_fill(~allowed, float("-inf"))):
                    with self.subTest(queries=queries, keys=keys, dtype=dtype, mask=mask.dtype):
                        found = F.scaled_dot_product_attention(q.to("densor:0"), k.to("densor:0"), k.to("densor:0"), mask.to("densor:0")).cpu()
                        self.assertTrue(bool((found[:, :, 0] == 0).all()))
                        self.assertTrue(bool(found.isfinite().all()))
                        q[0, 1, 0] = float("nan")
                        found = F.scaled_dot_product_attention(q.to("densor:0"), k.to("densor:0"), k.to("densor:0")).cpu()
                        self.assertTrue(bool(found[0, 1, 0].isnan().all()))
                        q[0, 1, 0] = 1.0

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_numbers_of_heads_on_mps(self) -> None:
        """Heads broadcast as on the CPU, and a wrong number of shared heads raises an error."""
        torch.manual_seed(0)
        q, k, v = (torch.randn(1, heads, n, 16, dtype=torch.bfloat16) for heads, n in ((4, 20), (1, 30), (4, 30)))
        with LocalCluster(num_workers=1, device=Backend.MPS):
            found = F.scaled_dot_product_attention(q.to("densor:0"), k.to("densor:0"), v.to("densor:0")).cpu()
            expected = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
            torch.testing.assert_close(found.float(), expected, rtol=0.05, atol=0.02)
            with self.assertRaisesRegex(RuntimeError, "2 query heads cannot share 4 key heads"):
                F.scaled_dot_product_attention(q[:, :2].to("densor:0"), v.to("densor:0"), v.to("densor:0"), enable_gqa=True).cpu()

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_mps_worker_does_not_use_the_fused_kernel(self) -> None:
        """Few queries and many keys give the result of the CPU, and other shapes keep the fused kernel."""
        torch.manual_seed(0)
        with (
            LocalCluster(num_workers=1, device=Backend.MPS),
            mock.patch.object(ops_llm, "attention_with_matmul", side_effect=ops_llm.attention_with_matmul) as products,
            mock.patch.object(ops_llm, "metal_attention", side_effect=ops_llm.metal_attention) as metal,
        ):
            for queries, keys, dtype, masked, calls in (
                (1, 1024, torch.bfloat16, False, (1, 0)),
                (8, 1500, torch.float16, False, (1, 0)),
                (1, 1024, torch.bfloat16, True, (1, 0)),
                (1, 1024, torch.float32, False, (1, 1)),
                (1, 1023, torch.bfloat16, False, (0, 0)),
                (9, 1024, torch.bfloat16, False, (1, 0)),
                (16, 1025, torch.bfloat16, False, (1, 1)),
                (17, 100, torch.bfloat16, False, (0, 1)),
                (9, 1024, torch.float32, False, (0, 0)),
            ):
                with self.subTest(queries=queries, keys=keys, dtype=dtype, masked=masked):
                    products.reset_mock()
                    metal.reset_mock()
                    q, k, v = (torch.randn(4, 8, n, 64, dtype=dtype) for n in (queries, keys, keys))
                    mask = torch.rand(queries, keys) > 0.5 if masked else None
                    placed = [t.to("densor:0") for t in (q, k, v)]
                    found = F.scaled_dot_product_attention(
                        placed[0], placed[1], placed[2], None if mask is None else mask.to("densor:0")
                    ).cpu()
                    expected = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), mask)
                    torch.testing.assert_close(found.float(), expected, rtol=0.05, atol=0.02)
                    self.assertEqual((metal.call_count, products.call_count), calls)

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_metal_kernel_values(self) -> None:
        """The Metal kernel gives the exact values for shared heads, views, odd sizes, and special numbers."""
        torch.manual_seed(0)
        for dtype in (torch.bfloat16, torch.float16):
            self.assertIsNotNone(metal_attention._library(dtype, None))
            for batch, groups, share, queries, dim, width, keys in (
                (1, 4, 7, 1, 128, 128, 1100),
                (2, 2, 3, 2, 64, 64, 1025),
                (1, 1, 1, 8, 100, 7, 9),
                (3, 2, 1, 1, 256, 256, 40),
                (1, 3, 2, 3, 1, 1, 1),
            ):
                with self.subTest(dtype=dtype, dim=dim, keys=keys):
                    q = torch.randn(batch, groups * share, queries, dim, dtype=dtype)
                    k, v = (torch.randn(batch, groups, keys + 5, w + 3, dtype=dtype) for w in (dim, width))
                    # The keys are a slice, and the values also have another order in memory.
                    parts = (slice(None), slice(None), slice(2, keys + 2))
                    k_view = k.to("mps")[(*parts, slice(3, None))]
                    v_view = v.transpose(1, 2).contiguous().to("mps").transpose(1, 2)[(*parts, slice(0, width))]
                    k, v = k[(*parts, slice(3, None))], v[(*parts, slice(0, width))]
                    found = metal_attention.metal_attention(q.to("mps"), k_view, v_view, scale=0.2)
                    assert found is not None
                    copies = [t.double().repeat_interleave(share, 1) for t in (k, v)]
                    expected = F.scaled_dot_product_attention(q.double(), copies[0], copies[1], scale=0.2)
                    torch.testing.assert_close(found.cpu().double(), expected, rtol=0.02, atol=0.01)
                    one = metal_attention.metal_attention(q[0].to("mps"), k_view[0], v_view[0], scale=0.2)
                    assert one is not None
                    self.assertTrue(torch.equal(one, found[0]))
        # Scores that grow from 0 to 400 need the running maximum, and exact thirds need correct rounding.
        q, k = torch.full((1, 1, 1, 1), 20.0), torch.arange(41.0).view(1, 1, 41, 1) / 2
        v = torch.linspace(1, 2, 41 * 200).view(1, 1, 41, 200)
        expected = F.scaled_dot_product_attention(q.double(), k.double(), v.bfloat16().double(), scale=1.0)
        found = metal_attention.metal_attention(
            q.to("mps", torch.bfloat16), k.to("mps", torch.bfloat16), v.to("mps", torch.bfloat16), scale=1.0
        )
        assert found is not None
        torch.testing.assert_close(found.cpu().double(), expected, rtol=0, atol=2**-8 + 1e-6)
        # The average of large values is finite, although their sum is not.
        large = torch.full((1, 1, 1100, 32), 1e36).to("mps", torch.bfloat16)
        found = metal_attention.metal_attention(torch.zeros(1, 1, 1, 32).to(large), torch.zeros_like(large), large)
        assert found is not None
        torch.testing.assert_close(found.cpu(), large[:, :, :1].cpu())
        q, k = torch.ones(1, 1, 1, 32).to("mps", torch.bfloat16), torch.ones(1, 1, 50, 32).to("mps", torch.bfloat16)
        for number, expected in ((float("nan"), float("nan")), (float("-inf"), 1.0)):
            keys_with_number = k.clone()
            keys_with_number[0, 0, 3] = number
            found = metal_attention.metal_attention(q, keys_with_number, k)
            assert found is not None
            torch.testing.assert_close(found.cpu().float(), torch.full((1, 1, 1, 32), expected), equal_nan=True)

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_metal_kernel_refuses_other_tensors(self) -> None:
        """Unsupported tensors give no result, so that the matrix products run."""

        def _refused(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
            """Tell if the kernel refuses these tensors."""
            return metal_attention.metal_attention(q, k, v) is None

        q, k = torch.ones(2, 6, 1, 32).to("mps", torch.bfloat16), torch.ones(2, 3, 40, 32).to("mps", torch.bfloat16)
        self.assertFalse(_refused(q, k, k))
        self.assertTrue(_refused(q.float(), k.float(), k.float()))
        self.assertTrue(_refused(q, k, k.half()))
        self.assertTrue(_refused(q.cpu(), k.cpu(), k.cpu()))
        self.assertTrue(_refused(q, k[:1], k[:1]))
        self.assertTrue(_refused(q[:, :5], k, k))
        self.assertTrue(_refused(q, k, k[:, :, :39]))
        self.assertTrue(_refused(q[..., ::2], k[..., ::2], k[..., ::2]))
        self.assertTrue(_refused(q[:0], k[:0], k[:0]))
        wide = [t.repeat(1, 1, 1, 9) for t in (q, k)]
        self.assertTrue(_refused(wide[0], wide[1], wide[1]))
        long = k.repeat(1, 1, 206, 1)
        self.assertTrue(_refused(q, long, long))
        many, long = q.repeat(1, 1, 8, 1), k.repeat(1, 1, 52, 1)
        self.assertFalse(_refused(many, long[:, :, :2048], long[:, :, :2048]))
        self.assertTrue(_refused(many, long[:, :, :2049], long[:, :, :2049]))


if __name__ == "__main__":
    unittest.main()
