"""Tests for the Metal kernels of a step with few tokens."""

from __future__ import annotations

import itertools
import unittest
from collections.abc import Callable
from unittest import mock

import torch

import densor
from densor.judge.cluster import LocalCluster
from densor.worker import matmul, metal_ops, ops_core, ops_llm
from densor.worker.metal_attention import metal_attention

_TYPES: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16, torch.float32)
_SPECIAL: tuple[float, ...] = (0.0, -0.0, float("inf"), -float("inf"), float("nan"), 1e-40, 65519.0, 65520.0, 3.4e38)


@unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
class MetalKernelTests(unittest.TestCase):
    """Values of each kernel."""

    def setUp(self) -> None:
        """Use the same random numbers in each run."""
        torch.manual_seed(0)

    def _same(self, found: torch.Tensor | None, expected: torch.Tensor) -> None:
        """Check type, shape, and each value. Two NaN are equal.

        Args:
            found: Result of a kernel.
            expected: CPU result.
        """
        assert found is not None
        self.assertEqual((found.dtype, found.shape, found.is_contiguous()), (expected.dtype, expected.shape, True))
        torch.testing.assert_close(found.cpu(), expected, rtol=0, atol=0, equal_nan=True)

    def test_copy_and_cast(self) -> None:
        """Each view and pair of types gives the value that PyTorch gives on the CPU."""
        rounding = [1 + n * 2**-9 for n in range(8)]
        data = torch.cat((torch.tensor([*_SPECIAL, *rounding]), torch.randn(2 * 3 * 5 * 40 - 17)))
        views: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
            "whole": lambda t: t,
            "transposed": lambda t: t.transpose(1, 3),
            "slice": lambda t: t[:, 1:, ::2, 2:35],
            "expanded": lambda t: t[:, :, None, :, 1:2].expand(2, 3, 4, 5, 6),
            "scalar": lambda t: t[1, 2, 3, 4],
            "offset": lambda t: t.reshape(-1)[3:],
        }
        for source, target in itertools.product(_TYPES, _TYPES):
            x = data.view(2, 3, 5, 40).to(source)
            for name, view in views.items():
                with self.subTest(source=source, target=target, view=name):
                    self._same(metal_ops.metal_copy(view(x.to("mps")), target), view(x).to(target).contiguous())
        for dtype in (torch.int64, torch.int32, torch.uint8, torch.bool):
            x = (torch.arange(4 * 6 * 20).view(4, 6, 20) % 7).to(dtype)
            self._same(metal_ops.metal_copy(x.to("mps").transpose(0, 2), dtype), x.transpose(0, 2).contiguous())
        self.assertIsNone(metal_ops.metal_copy(torch.arange(4, device="mps"), torch.float32))
        self.assertIsNone(metal_ops.metal_copy(torch.zeros(0, device="mps"), torch.float32))
        self.assertIsNone(metal_ops.metal_copy(torch.zeros(3), torch.float32))

    def test_cat(self) -> None:
        """Parts of different sizes, an empty part, and views join along each dimension."""
        for dim in range(-4, 4):
            parts = [torch.randn(2, 3, 4, 5).bfloat16() for _ in range(3)]
            parts = [parts[0], parts[1].narrow(dim, 1, 1), parts[2].narrow(dim, 0, 0)]
            self._same(metal_ops.metal_cat([p.to("mps") for p in parts], dim), torch.cat(parts, dim).contiguous())
        a, b = torch.zeros(2, 3, device="mps"), torch.zeros(2, 4, device="mps")
        self.assertIsNone(metal_ops.metal_cat([a, b], 0))
        self.assertIsNone(metal_ops.metal_cat([a, b.half()], 1))
        with mock.patch.object(metal_ops, "_MAX_CAT", 13):
            self.assertIsNone(metal_ops.metal_cat([a, b], 1))
            self.assertEqual(metal_ops.join_tensors([a, b], 1).shape, (2, 7))

    def test_mean(self) -> None:
        """The mean of the last dimension is as exact as the type."""
        for dtype, width in itertools.product(_TYPES, (1, 31, 128, 129, 3584)):
            x = (torch.randn(3, 2, width) + 1).to(dtype)
            exact = x.double().mean(-1)
            for keepdim in (False, True):
                found = metal_ops.metal_mean(x.to("mps"), keepdim=keepdim)
                assert found is not None
                self.assertEqual((found.dtype, found.shape), (dtype, (3, 2, 1) if keepdim else (3, 2)))
                torch.testing.assert_close(found.cpu().double().view(3, 2), exact, rtol=torch.finfo(dtype).eps, atol=1e-6)
        self.assertIsNone(metal_ops.metal_mean(torch.randn(4, 5, device="mps").t(), keepdim=True))
        self.assertIsNone(metal_ops.metal_mean(torch.zeros(4097, 1, device="mps"), keepdim=True))
        self.assertIsNone(metal_ops.metal_mean(torch.zeros(1, 8193, device="mps"), keepdim=True))

    def test_product(self) -> None:
        """Products of few rows are exact up to the rounding of the type, with each kind of bias."""
        for dtype, rows, inputs, outputs in itertools.product(_TYPES[:2], (1, 5, 12), (1, 5, 300), (1, 3, 130)):
            stored = (torch.randn(outputs + 1, inputs + 3) * 0.1).to(dtype)
            a, b = torch.randn(rows, inputs).to(dtype), stored[1:, 3:].t()
            place, exact = stored.to("mps")[1:, 3:].t(), a.double() @ b.double()
            for shape in (None, (outputs,), (1, outputs), (rows, outputs)):
                bias = None if shape is None else torch.randn(shape).to(dtype)
                expected = exact if bias is None else 2 * bias.double() + 0.5 * exact
                with self.subTest(dtype=dtype, shape=(rows, inputs, outputs), bias=shape):
                    found = metal_ops.metal_product(
                        a.to("mps"), place, None if bias is None else bias.to("mps"), beta=2, alpha=0.5
                    )
                    assert found is not None
                    self.assertEqual((found.dtype, found.shape), (dtype, expected.shape))
                    torch.testing.assert_close(found.cpu().double(), expected, rtol=torch.finfo(dtype).eps, atol=3e-6)
        nan = torch.full((outputs,), float("nan"), dtype=dtype, device="mps")
        without = metal_ops.metal_product(a.to("mps"), place, nan, beta=0, alpha=1)
        assert without is not None
        self.assertFalse(bool(without.isnan().any()))

    def test_mask_kernels(self) -> None:
        """Masks of each type, shape, and layout change the scores as PyTorch does, and rows without a key are found."""
        shapes = ((5, 40), (1, 33), (1, 5, 40), (6, 5, 40), (2, 1, 5, 40), (2, 6, 5, 16), (2, 1, 1, 7))
        for dtype, shape in itertools.product((torch.bool, *_TYPES), shapes):
            keys = shape[-1]
            keep = torch.rand(shape, device="mps") > 0.4
            keep[..., 0, :] = False
            mask = keep if dtype == torch.bool else torch.randn(shape, device="mps").to(dtype).masked_fill(~keep, float("-inf"))
            wide = torch.zeros((*shape[:-1], keys + 9), dtype=dtype, device="mps")
            wide[..., 4 : keys + 4] = mask
            for name, part in (("whole", mask), ("slice", wide[..., 4 : keys + 4])):
                with self.subTest(dtype=dtype, shape=shape, layout=name):
                    scores = torch.randn(2, 6, 5, keys, device="mps")
                    expected = scores.masked_fill(~part, float("-inf")) if dtype == torch.bool else scores + part
                    self.assertTrue(metal_ops.metal_add_mask(scores, part))
                    self.assertTrue(torch.equal(scores, expected))
                    allowed = metal_ops.metal_allowed_rows(part)
                    assert allowed is not None
                    self.assertTrue(torch.equal(allowed, keep.any(dim=-1, keepdim=True)))
        one = torch.zeros(5, 1, dtype=torch.bool, device="mps")
        one[2] = True
        allowed = metal_ops.metal_allowed_rows(one.expand(5, 40))
        assert allowed is not None
        self.assertEqual(allowed.tolist(), one.tolist())
        scores = torch.zeros(5, 40, device="mps")
        for refused in (one, one.expand(5, 40), torch.zeros(5, 40), torch.zeros(5, 40, dtype=torch.int32, device="mps")):
            self.assertFalse(metal_ops.metal_add_mask(scores, refused))
        self.assertFalse(metal_ops.metal_add_mask(torch.zeros(40, 5, device="mps").t(), torch.zeros(5, 40, device="mps")))
        self.assertTrue(bool((scores == 0).all()))
        self.assertIsNone(metal_ops.metal_allowed_rows(torch.zeros(5, 0, device="mps")))

    def test_product_refuses_other_tensors(self) -> None:
        """The kernel leaves many rows, other types, and other layouts to PyTorch."""
        a, b = torch.randn(3, 8, device="mps").bfloat16(), torch.randn(6, 8, device="mps").bfloat16().t()
        self.assertIsNotNone(metal_ops.metal_product(a, b))
        self.assertIsNone(metal_ops.metal_product(a.expand(3, 8).repeat(5, 1), b))
        self.assertIsNone(metal_ops.metal_product(a.float(), b.float()))
        self.assertIsNone(metal_ops.metal_product(a, b.contiguous()))
        self.assertIsNone(metal_ops.metal_product(a.cpu(), b.cpu()))
        self.assertIsNone(metal_ops.metal_product(a, b, torch.randn(3, 1, device="mps").bfloat16()))
        with self.assertRaises(RuntimeError):
            matmul.matrix_product(a, b[:5])

    def test_attention_with_a_mask(self) -> None:
        """Boolean and additive masks of each shape give the values of ``float64`` attention."""
        for dtype, (batch, heads, groups, count, keys) in itertools.product(_TYPES[:2], ((1, 6, 2, 5, 77), (3, 4, 4, 3, 9))):
            q = torch.randn(batch, heads, count, 32).to(dtype)
            k, v = (torch.randn(batch, groups, keys, 32).to(dtype) for _ in range(2))
            keep = torch.rand(batch, heads, count, keys) > 0.4
            keep[..., 0] = True
            low = torch.finfo(dtype).min
            masks = [keep, keep[0, 0], keep[:, :1], keep[:, :1, :1], torch.randn(count, keys).to(dtype)]
            masks += [torch.zeros(batch, 1, count, keys).to(dtype).masked_fill(~keep[:, :1], low)]
            masks += [torch.randn(count, keys) + 1000, torch.full((count, keys), torch.finfo(torch.float32).min)]
            wide_k, wide_v = (t.double().repeat_interleave(heads // groups, 1) for t in (k, v))
            for mask in masks:
                bias = mask if mask.dtype == torch.bool else mask.double()
                expected = torch.nn.functional.scaled_dot_product_attention(q.double(), wide_k, wide_v, attn_mask=bias)
                with self.subTest(dtype=dtype, heads=heads, mask=tuple(mask.shape), kind=mask.dtype):
                    found = metal_attention(q.to("mps"), k.to("mps"), v.to("mps"), mask.to("mps"))
                    assert found is not None
                    torch.testing.assert_close(found.cpu().double(), expected, rtol=0.01, atol=0.01)
        nothing = metal_attention(q.to("mps"), k.to("mps"), v.to("mps"), torch.zeros(keys, dtype=torch.bool, device="mps"))
        assert nothing is not None
        self.assertTrue(bool((nothing == 0).all()))
        other = torch.zeros(keys, dtype=torch.bfloat16, device="mps")
        self.assertIsNone(metal_attention(q.to("mps"), k.to("mps"), v.to("mps"), other))


@unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
class MetalWorkerTests(unittest.TestCase):
    """The commands and the replay of an MPS worker use the kernels."""

    def setUp(self) -> None:
        """Use the same random numbers in each run."""
        torch.manual_seed(0)

    def test_step_uses_the_kernels(self) -> None:
        """A small layer runs without the graphs of PyTorch for these operations, also in replay."""
        generator = torch.Generator().manual_seed(0)
        weight = torch.randn(32, 32, generator=generator).bfloat16() / 8
        start = torch.randn(1, 5, 32, generator=generator).bfloat16()

        def _run(device: str) -> list[torch.Tensor]:
            """Return the results of ten steps."""
            w, cache = weight.to(device), [start[:, :3].to(device)]

            def _step(x: torch.Tensor) -> torch.Tensor:
                """Normalize, multiply, and attend to a growing cache."""
                y = x.to(device).float()
                y = (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)).bfloat16()
                y = torch.nn.functional.linear(y, w)
                cache[0] = torch.cat((cache[0], y), 1)
                return (y + cache[0].float().mean(-1).sum().bfloat16()).cpu()

            inputs = [start[:, 3:] + n for n in range(10)]
            if device == "cpu":
                return [_step(x) for x in inputs]
            with densor.StepReplay(_step) as step:
                found = [step(x) for x in inputs]
                self.assertTrue(step.replaying, step.reason)
            return found

        expected = _run("cpu")
        with LocalCluster(num_workers=1, device="mps"):
            names = ("metal_copy", "metal_cat", "metal_mean", "metal_product")
            spies = {name: mock.Mock(side_effect=getattr(metal_ops, name)) for name in names}
            with (
                mock.patch.object(metal_ops, "metal_cat", spies["metal_cat"]),
                mock.patch.object(ops_core, "metal_mean", spies["metal_mean"]),
                mock.patch.object(matmul, "metal_product", spies["metal_product"]),
                mock.patch("densor.worker.core.metal_copy", spies["metal_copy"]),
                mock.patch.object(torch, "pow", side_effect=AssertionError("the square is a product")),
            ):
                found = _run("densor:0")
        for one, other in zip(found, expected, strict=True):
            torch.testing.assert_close(one, other, rtol=0.03, atol=0.03)
        for name, spy in spies.items():
            self.assertGreaterEqual(spy.call_count, 10, name)

    def test_a_wide_mask_keeps_its_values(self) -> None:
        """An additive mask in ``float32`` stays finite, also if a query may use no key."""
        low = torch.finfo(torch.float32).min
        with LocalCluster(num_workers=1, device="mps"):
            for keys, dtype in itertools.product((100, 1100), _TYPES[:2]):
                q, k = torch.randn(1, 4, 2, 32).to(dtype), torch.randn(1, 4, keys, 32).to(dtype)
                # The kernels of PyTorch round the mask, but the Metal kernel for many keys does not.
                bias = torch.zeros(keys) if keys < 1024 else 1000 + torch.arange(keys) / 100
                bias[0] = -float("inf")
                mask = torch.stack((torch.full((keys,), low), bias))
                expected = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), k.float(), attn_mask=mask)
                placed = [t.to("densor:0") for t in (q, k, k, mask)]
                found = torch.nn.functional.scaled_dot_product_attention(*placed[:3], attn_mask=placed[3]).cpu()
                with self.subTest(keys=keys, dtype=dtype):
                    self.assertTrue(bool(found.isfinite().all()))
                    # PyTorch in 16 bits gives any finite result for a query without an allowed key.
                    first = 1 if keys < 1024 else 0
                    torch.testing.assert_close(found[:, :, first:].float(), expected[:, :, first:], rtol=0.05, atol=0.05)

    def test_shared_keys_with_a_mask_are_not_copied(self) -> None:
        """Several queries with a mask and shared key heads use the Metal kernel."""
        q, k = torch.randn(1, 28, 5, 16).bfloat16(), torch.randn(1, 4, 40, 16).bfloat16()
        mask = torch.ones(5, 40, dtype=torch.bool).tril(35)
        wide = k.repeat_interleave(7, 1)
        expected = torch.nn.functional.scaled_dot_product_attention(q, wide, wide, attn_mask=mask)
        with (
            LocalCluster(num_workers=1, device="mps"),
            mock.patch.object(ops_llm, "metal_attention", side_effect=ops_llm.metal_attention) as metal,
        ):
            q, k, mask = (t.to("densor:0") for t in (q, k, mask))
            found = torch.nn.functional.scaled_dot_product_attention(q, k, k, attn_mask=mask, enable_gqa=True)
            torch.testing.assert_close(found.cpu(), expected, rtol=0.02, atol=0.02)
        metal.assert_called_once()


if __name__ == "__main__":
    unittest.main()
