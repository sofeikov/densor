"""Tests for the faster matrix products and the attention with shared key heads."""

from __future__ import annotations

import unittest
from unittest import mock

import torch
import torch.nn.functional as F

import densor
from densor.enums import Backend
from densor.judge.cluster import LocalCluster
from densor.worker import matmul, ops_llm
from densor.worker.rpc import DensorWorker


def _small_blocks() -> mock._patch_dict:
    """Return a patch that makes the blocks small, so that small matrices need several."""
    sizes: dict[str, int | tuple[int, int]] = {"_MPS_BLOCK_ROWS": 40, "_MPS_BLOCK_INPUTS": 32, "_MPS_BLOCK_OUTPUTS": 24}
    sizes |= {"_MPS_BLOCK_MIN_SIDE": (25, 25), "_MPS_BLOCK_MIN_WEIGHT": 1000}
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
            for rows, dtype, outputs, calls in (
                (512, torch.bfloat16, 30, 2),
                (511, torch.bfloat16, 30, 0),
                (512, torch.float16, 30, 0),
                (512, torch.bfloat16, 24, 0),
                (512, torch.bfloat16, 19, 0),
            ):
                with self.subTest(rows=rows, dtype=dtype, outputs=outputs):
                    blocks.reset_mock()
                    x, weight, bias = (torch.randn(*s).to(dtype) for s in ((1, rows, 50), (outputs, 50), (outputs,)))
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


    def test_block_sizes(self) -> None:
        """A block has the measured sizes, 32 bits, and a weight with contiguous outputs."""
        a = torch.empty(3000, 9000, dtype=torch.bfloat16, device="meta")
        stored = torch.empty(5000, 9000, dtype=torch.bfloat16, device="meta")
        for b in (stored.t(), stored.t().contiguous()):
            with mock.patch.object(torch, "mm", side_effect=torch.mm) as products:
                found = matmul._product_in_blocks(a, b, None, beta=1, alpha=1)
            self.assertEqual(found.shape, (3000, 5000))
            self.assertEqual(products.call_count, 2 * 2 * 3)
            for call in products.call_args_list:
                left, right = call.args
                self.assertEqual((left.dtype, right.dtype), (torch.float32, torch.float32))
                self.assertTrue(left.shape[0] <= 2048 and left.shape[1] <= 3584 and right.shape[1] <= 4096)
                self.assertEqual(right.stride(), (1, right.shape[0]))

    def test_narrow_products_use_pytorch(self) -> None:
        """Small adapters and gradients of short sequences do not use blocks."""
        device = mock.Mock(type=Backend.MPS)

        def _uses(
            rows: int, inputs: int, outputs: int, *, contiguous_outputs: bool = True, transposed: bool = False
        ) -> bool:
            """Ask for a product on MPS without an MPS device."""
            stride = (1, inputs) if contiguous_outputs else (outputs, 1)
            sides = [
                mock.Mock(shape=(rows, inputs), ndim=2, dtype=torch.bfloat16, device=device),
                mock.Mock(shape=(inputs, outputs), ndim=2, dtype=torch.bfloat16, device=device),
            ]
            sides[1].numel.return_value = inputs * outputs
            sides[1].stride.side_effect = lambda dim: stride[dim]
            sides[0].stride.side_effect = lambda dim: ((1, rows) if transposed else (inputs, 1))[dim]
            return matmul._uses_float32_blocks(sides[0], sides[1])

        self.assertTrue(_uses(512, 3584, 18944))
        self.assertTrue(_uses(512, 3584, 512))
        self.assertFalse(_uses(511, 3584, 18944))
        self.assertFalse(_uses(1023, 3584, 18944, contiguous_outputs=False))
        self.assertTrue(_uses(1024, 3584, 18944, contiguous_outputs=False))
        for inputs, outputs in ((4096, 8), (8, 4096), (128, 16000), (16000, 256), (512, 1024), (1, 9000), (9000, 1)):
            self.assertFalse(_uses(8192, inputs, outputs), (inputs, outputs))
        # The gradient of a weight has a transposed left matrix, and few inputs are then slower in blocks.
        for inputs, expected in ((1023, False), (1024, True)):
            found = _uses(2100, 4000, inputs, contiguous_outputs=False, transposed=True)
            self.assertEqual(found, expected)

    def test_commands_replay_and_experts_use_blocks(self) -> None:
        """The normal command, the replayed command, and the loop over the experts use blocks and give the right values."""
        torch.manual_seed(0)
        x, weight, bias = torch.randn(50, 60).bfloat16(), torch.randn(60, 60).bfloat16() / 60, torch.randn(60).bfloat16()
        original = matmul._product_in_blocks
        with (
            _small_blocks(),
            mock.patch.object(matmul, "_uses_float32_blocks", return_value=True),
            mock.patch.object(matmul, "_product_in_blocks", side_effect=original) as blocks,
            LocalCluster(num_workers=1, device=Backend.CPU),
        ):
            state, placed = [x.to("densor:0")], [weight.to("densor:0"), bias.to("densor:0")]

            def _step() -> torch.Tensor:
                """Run one product without a bias and one with a bias and factors."""
                state[0] = torch.addmm(placed[1], state[0] @ placed[0], placed[0], beta=0.5, alpha=-2.0)
                return state[0].cpu()

            expected, replayed = x, 0
            with densor.StepReplay(_step) as step:
                for _ in range(8):
                    blocks.reset_mock()
                    replayed += step.replaying
                    found = step()
                    expected = (0.5 * bias.double() - 2.0 * ((expected.double() @ weight.double()) @ weight.double())).bfloat16()
                    torch.testing.assert_close(found, expected, rtol=0.05, atol=0.03)
                    self.assertEqual(blocks.call_count, 2)
            self.assertGreater(replayed, 1)
            state.clear()
            placed.clear()
        with mock.patch.object(matmul, "_uses_float32_blocks", return_value=True), mock.patch.object(
            matmul, "_product_in_blocks", side_effect=original
        ) as blocks:
            experts = torch.stack([weight, 2 * weight])
            found = DensorWorker._exec_grouped_mm_kernel(
                mock.Mock(), x, experts, torch.tensor([20, 50]), None, None, torch.bfloat16
            )
            torch.testing.assert_close(found, torch.cat([x[:20] @ weight, x[20:] @ (2 * weight)]), rtol=0.05, atol=0.02)
            self.assertEqual(blocks.call_count, 2)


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
                expected = F.scaled_dot_product_attention(q, copies[0], copies[1], attn_mask=mask, is_causal=causal)
                for kernel in (ops_llm.attention_with_matmul, ops_llm.attention_with_joined_heads):
                    with self.subTest(count=count, mask=name, kernel=kernel.__name__):
                        torch.testing.assert_close(kernel(q, k, v, mask, is_causal=causal), expected)
                        if mask is None or mask.ndim == 4:
                            one = kernel(q[0], k[0], v[0], None if mask is None else mask[0], is_causal=causal)
                            torch.testing.assert_close(one, expected[0])
        with self.assertRaises(ValueError):
            ops_llm.attention_with_matmul(torch.randn(1, 6, 2, 8), torch.randn(1, 4, 20, 8), torch.randn(1, 4, 20, 8))

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_mps_worker_does_not_copy_the_keys(self) -> None:
        """One new token joins the heads. A mask, many keys, or several tokens use the Metal kernel or matrix products."""
        torch.manual_seed(0)
        with (
            LocalCluster(num_workers=1, device=Backend.MPS),
            mock.patch.object(ops_llm, "attention_with_matmul", side_effect=ops_llm.attention_with_matmul) as products,
            mock.patch.object(ops_llm, "attention_with_joined_heads", side_effect=ops_llm.attention_with_joined_heads) as joined,
            mock.patch.object(ops_llm, "metal_attention", side_effect=ops_llm.metal_attention) as metal,
        ):
            for queries, keys, plain, masked in (
                (1, 30, (0, 1, 0), (1, 0, 0)),
                (2, 1023, (0, 1, 0), (1, 0, 0)),
                (1, 1024, (1, 0, 0), (1, 0, 0)),
                (3, 30, (1, 0, 0), (1, 0, 0)),
                (9, 1100, (1, 0, 0), (1, 0, 0)),
                (17, 30, (0, 0, 1), (0, 0, 1)),
            ):
                for mask in (None, torch.rand(1, 1, queries, keys) > 0.3, torch.randn(1, 1, queries, keys)):
                    with self.subTest(queries=queries, keys=keys, mask=None if mask is None else mask.dtype):
                        products.reset_mock()
                        joined.reset_mock()
                        metal.reset_mock()
                        q, k, v = (torch.randn(1, h, n, 64).bfloat16() for h, n in ((8, queries), (2, keys), (2, keys)))
                        placed = [t.to("densor:0") for t in (q, k, v)]
                        found = F.scaled_dot_product_attention(
                            placed[0], placed[1], placed[2], None if mask is None else mask.to("densor:0"), enable_gqa=True
                        ).cpu()
                        copies = [t.float().repeat_interleave(4, 1) for t in (k, v)]
                        expected = F.scaled_dot_product_attention(q.float(), copies[0], copies[1], mask)
                        torch.testing.assert_close(found.float(), expected, rtol=0.05, atol=0.03)
                        self.assertEqual((metal.call_count, joined.call_count, products.call_count), plain if mask is None else masked)

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_mps_worker_uses_all_arguments(self) -> None:
        """Scale and causal order reach each kernel, also after a call with the same shapes and another scale."""
        torch.manual_seed(0)
        with LocalCluster(num_workers=1, device=Backend.MPS):
            for heads, queries, keys in ((8, 1, 30), (8, 2, 30), (2, 2, 30), (8, 9, 30), (8, 1, 1100), (8, 2, 1100)):
                q, k, v = (torch.randn(2, h, n, 64) for h, n in ((heads, queries), (2, keys), (2, keys)))
                copies = [t.repeat_interleave(heads // 2, 1) for t in (k, v)]
                for dtype, scale, causal in (
                    (torch.float32, 1.0, False),
                    (torch.float32, None, False),
                    (torch.float32, 0.3, True),
                    (torch.bfloat16, 0.3, False),
                    (torch.bfloat16, 0.3, True),
                ):
                    with self.subTest(heads=heads, queries=queries, keys=keys, dtype=dtype, scale=scale, causal=causal):
                        placed = [t.to("densor:0", dtype) for t in (q, k, v)]
                        found = F.scaled_dot_product_attention(
                            placed[0], placed[1], placed[2], is_causal=causal, scale=scale, enable_gqa=True
                        ).cpu()
                        expected = F.scaled_dot_product_attention(q, copies[0], copies[1], is_causal=causal, scale=scale)
                        exact = 1e-3 if dtype == torch.float32 else 0.06
                        torch.testing.assert_close(found.float(), expected, rtol=exact, atol=exact)

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_layouts_on_mps(self) -> None:
        """Transposed inputs, gaps between rows, other batch sizes, and wider values give the right result."""
        torch.manual_seed(0)

        def _heads(batch: int, heads: int, count: int, width: int = 64) -> torch.Tensor:
            """Return the layout of a projection: the heads come after the sequence in memory."""
            return torch.randn(batch, count, heads, width).to("mps").transpose(1, 2)

        gap = torch.randn(1, 1, 30, 133).to("mps", torch.bfloat16)[..., :128]
        cases = {
            "one key head": (_heads(2, 8, 1), _heads(2, 1, 30), _heads(2, 1, 30), None),
            "equal heads": (_heads(2, 4, 3), _heads(2, 4, 30), _heads(2, 4, 30), None),
            "one batch of keys": (_heads(3, 4, 1), _heads(1, 4, 30), _heads(1, 4, 30), None),
            "one batch of queries": (_heads(1, 4, 1), _heads(3, 4, 30), _heads(3, 4, 30), None),
            "wider values": (_heads(2, 4, 1), _heads(2, 2, 30), _heads(2, 2, 30, 80), None),
            "gap between rows": (torch.randn(1, 4, 1, 128).to("mps", torch.bfloat16), gap, gap, 1.0),
        }
        for name, (q, k, v, scale) in cases.items():
            with self.subTest(name):
                found = DensorWorker._run_sdpa_core(
                    mock.Mock(), q, k, v, None, dropout_p=0.0, is_causal=False, scale=scale, enable_gqa=True, seed=None
                )
                copies = [t.cpu().double().repeat_interleave(q.shape[1] // k.shape[1], 1) for t in (k, v)]
                scores = q.cpu().double() @ copies[0].transpose(-1, -2) * (scale or q.shape[-1] ** -0.5)
                exact = 0.05 if q.dtype == torch.bfloat16 else 1e-4
                torch.testing.assert_close(found.cpu().double(), scores.softmax(-1) @ copies[1], rtol=exact, atol=exact)

    def test_dropout_uses_the_pytorch_kernel(self) -> None:
        """The kernels without dropout do not run when the caller asks for dropout."""
        device = mock.Mock(type=Backend.MPS)
        for keys in (30, 1100):
            with (
                mock.patch.object(torch.Tensor, "device", device),
                mock.patch.object(ops_llm, "attention_with_matmul") as products,
                mock.patch.object(ops_llm, "attention_with_joined_heads") as joined,
                mock.patch.object(ops_llm, "metal_attention") as metal,
                mock.patch.object(F, "scaled_dot_product_attention") as kernel,
            ):
                q, k = torch.ones(1, 8, 1, 16), torch.ones(1, 2, keys, 16)
                DensorWorker._run_sdpa_core(
                    mock.Mock(), q, k, k, None, dropout_p=0.5, is_causal=False, scale=None, enable_gqa=True, seed=None
                )
                for other in (products, joined, metal):
                    other.assert_not_called()
                self.assertEqual(kernel.call_args.kwargs["dropout_p"], 0.5)

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_unusual_arguments_on_mps(self) -> None:
        """An empty batch gives an empty result, and a wrong mask gives an error in place of wrong values."""

        def _run(batch: int, keys: int, mask: torch.Tensor | None, causal: bool = False) -> torch.Tensor:
            """Run attention of eight query heads and two key heads."""
            q, k = torch.ones(batch, 8, 1, 16, device="mps"), torch.ones(batch, 2, keys, 16, device="mps")
            return DensorWorker._run_sdpa_core(
                mock.Mock(), q, k, k, mask, dropout_p=0.0, is_causal=causal, scale=None, enable_gqa=True, seed=None
            )

        for keys in (30, 1100):
            self.assertEqual(_run(0, keys, None).shape, (0, 8, 1, 16))
            with self.assertRaises(ValueError):
                _run(1, keys, torch.ones(1, keys, dtype=torch.long, device="mps"))
            with self.assertRaises(ValueError):
                _run(1, keys, torch.ones(1, keys, dtype=torch.bool, device="mps"), causal=True)


if __name__ == "__main__":
    unittest.main()
