"""Tests for worker operations, recurrent and transformer layers, copies, and autocast.

Each test compares densor with CPU PyTorch. ``densor.strict("error")`` makes a CPU fallback fail.
"""

from __future__ import annotations

import copy
import unittest
from collections.abc import Callable
from typing import Any, ClassVar

import torch
import torch.nn.functional as F

import densor
from densor.enums import Backend, StrictMode
from densor.judge.cluster import LocalCluster

_NAN = float("nan")


def _rand(*shape: int, seed: int = 0) -> torch.Tensor:
    """Create a fixed random CPU tensor.

    Args:
        *shape: Shape.
        seed: Seed of the values.

    Returns:
        Tensor of type ``float32`` with values around ``[-8, 8]``.
    """
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed + sum(shape))) * 4


def _to_out(fn: Callable[..., Any], *shape: int) -> Callable[..., torch.Tensor]:
    """Build a call that writes to ``out=``.

    Args:
        fn: PyTorch function.
        *shape: Shape of the destination.

    Returns:
        Function of the operands.
    """

    def _call(*args: torch.Tensor) -> torch.Tensor:
        """Run the function with a new destination."""
        out = torch.empty(shape, device=args[0].device)
        assert fn(*args, out=out) is out
        return out

    return _call


class _WorkerCase(unittest.TestCase):
    """Test case with a cluster of CPU workers."""

    workers: ClassVar[int] = 2
    cluster: ClassVar[LocalCluster]

    @classmethod
    def setUpClass(cls) -> None:
        """Start the workers."""
        cls.cluster = LocalCluster(num_workers=cls.workers, device=Backend.CPU)
        cls.cluster.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        """Stop the workers."""
        cls.cluster.__exit__(None, None, None)

    def check(self, name: str, fn: Callable[..., Any], *args: torch.Tensor, tol: float = 1e-5) -> None:
        """Compare a function on densor and on the CPU, without a CPU fallback.

        Args:
            name: Name of the case.
            fn: Function of the tensors.
            *args: CPU tensors.
            tol: Allowed relative and absolute error.
        """
        with self.subTest(case=name):
            remote = [a.to("densor") for a in args]
            with densor.strict(StrictMode.ERROR):
                got = fn(*remote)
            want = fn(*args)
            pairs = zip(got, want, strict=True) if isinstance(want, tuple) else [(got, want)]
            for g, w in pairs:
                # This also compares the types and shapes.
                torch.testing.assert_close(g.cpu(), w, rtol=tol, atol=tol, equal_nan=True)
                if w.ndim and w.numel():
                    # Read one element at the end of the data. A read of the whole tensor would repeat missing rows.
                    for index in ((-1,) * w.ndim, (0, *(-1,) * (w.ndim - 1))):
                        torch.testing.assert_close(g[index].cpu(), w[index], rtol=tol, atol=tol, equal_nan=True)


class WorkerOpTests(_WorkerCase):
    """Operations on split tensors."""

    def test_unary(self) -> None:
        """Rounding, ``expm1``, ``reciprocal``, and ``leaky_relu`` give the CPU result."""
        x, ints = _rand(6, 5), _rand(6, 5).long()
        special = x.clone()
        special[0, 0], special[4, 1] = _NAN, float("inf")
        for fn in (torch.floor, torch.ceil, torch.round, torch.trunc, torch.expm1, torch.reciprocal):
            name = fn.__name__
            self.check(name, fn, special)
            self.check(f"{name} int", fn, ints)
            self.check(f"{name} slice", lambda t, f=fn: f(t[1::2, ::2]), x)
            self.check(f"{name} out", _to_out(fn, 6, 5), x)
            self.check(f"{name}_", lambda t, n=name: getattr(t.clone(), f"{n}_")(), x)
        self.check("leaky_relu", lambda t: F.leaky_relu(t, 0.1), special)

    def test_binary(self) -> None:
        """``maximum``, ``minimum``, ``pow``, and division convert and broadcast as on the CPU."""
        x, y, ints = _rand(6, 5), _rand(6, 5, seed=1), _rand(6, 5).long()
        holes = x.clone()
        holes[2, 2] = _NAN
        for fn in (torch.maximum, torch.minimum):
            for name, a, b in (("nan", holes, y), ("mixed", x, ints), ("row", x, y[:1]), ("column", x[:, :1], y)):
                self.check(f"{fn.__name__} {name}", fn, a, b)
            self.check(f"{fn.__name__} out", _to_out(fn, 6, 5), x, y)
        self.check("pow", torch.pow, x.abs(), y)
        self.check("pow mixed", torch.pow, x, ints)
        self.check("pow scalar base", lambda t: 2.5**t, ints)
        self.check("int / int", torch.div, ints, ints.flip(0) + 20)
        self.check("int / 0", torch.div, ints, ints * 0)
        self.check("int + float", lambda t: t + 1.5, ints)
        self.check("logical_and", torch.logical_and, x, ints)
        self.check("logical_or_", lambda a, b: a.clone().logical_or_(b), x, ints)
        self.check("logical_not", torch.logical_not, ints)

    def test_no_dimensions(self) -> None:
        """Two tensors without dimensions work together."""
        a, b, i = torch.tensor(2.5), torch.tensor(-1.0), torch.tensor(3)
        for fn in (torch.add, torch.sub, torch.mul, torch.maximum, torch.lt):
            self.check(fn.__name__, fn, a, b)
            self.check(f"{fn.__name__} mixed", fn, i, a)
        self.check("where", lambda x, y: torch.where(x > y, x, y), a, b)

    def test_max_min_dim(self) -> None:
        """``max(dim)`` and ``min(dim)`` give the values and the first index of each one."""
        ties = _rand(6, 5).long() % 3
        holes = _rand(6, 5)
        holes[3, 1] = _NAN
        for fn in (torch.max, torch.min):
            for dim in (0, 1):
                self.check(f"{fn.__name__} {dim}", lambda t, f=fn, d=dim: tuple(f(t, d)), holes)
                self.check(f"{fn.__name__} {dim} ties", lambda t, f=fn, d=dim: tuple(f(t, d, True)), ties)
            self.check(f"{fn.__name__} bool", lambda t, f=fn: tuple(f(t, 1)), ties > 0)

    def test_clamp_baddbmm_isin(self) -> None:
        """Tensor limits, ``baddbmm``, and ``isin`` give the CPU result."""
        x, low = _rand(6, 5), _rand(6, 5, seed=1) - 1
        self.check("clamp", torch.clamp, x, low, low + 2)
        self.check("clamp one limit", lambda t, h: torch.clamp(t, max=h), x, low[:1])
        self.check("clamp int", torch.clamp, x.long(), low, low + 2)
        a, b, c = _rand(4, 3, 2), _rand(4, 3, 5), _rand(4, 5, 2)
        self.check("baddbmm", lambda *t: torch.baddbmm(*t, beta=0.5, alpha=2), a, b, c, tol=1e-4)
        self.check("baddbmm beta 0", lambda *t: torch.baddbmm(*t, beta=0), a * _NAN, b, c, tol=1e-4)
        self.check("isin", torch.isin, x.long(), torch.tensor([1, 3, -2]))
        self.check("isin invert", lambda t, v: torch.isin(t, v, invert=True), x.long(), torch.tensor([1, 3]))

    def test_where_broadcasts(self) -> None:
        """``where`` repeats operands on their workers."""
        x, mask = _rand(4, 3, 6, 6), _rand(1, 1, 6, 6) > 0
        self.check("mask", torch.where, mask, x, torch.tensor(-1.0))
        self.check("rows", torch.where, x > 0, x[:, :1], torch.tensor(0.0))
        self.check("mixed types", torch.where, x > 0, x[:1].long(), x)
        # A mask that is the same for each row of a batch, as `transformers` makes it.
        self.check("expanded mask", lambda m, a, b: torch.where(m.expand(2, 1, 6, 6), a, b), mask, torch.tensor(0.0), torch.tensor(-1.0))

    def test_static_cache(self) -> None:
        """``index_copy_`` writes one position of a cache, and ``index_copy`` keeps its input."""
        cache, new, position = _rand(4, 3, 6, 5), _rand(4, 3, 1, 5), torch.tensor([2])
        self.check("in place", lambda c, p, n: c.clone().index_copy_(2, p, n), cache, position, new)
        self.check("copy", lambda c, p, n: (c.index_copy(2, p, n), c), cache, position, new)
        self.check("dim 0", lambda c, p, n: c.index_copy(0, p, n), cache, position, new[:1].expand(1, 3, 6, 5))

    def test_any_over_workers(self) -> None:
        """One ``True`` on one worker is enough for ``any``."""
        x = torch.tensor([True, False, False, False])
        self.check("any", torch.any, x)
        self.check("any dim", lambda t: t.view(4, 1).any(0), x)
        self.check("all", torch.all, x)

    def test_norms_and_upsampling(self) -> None:
        """Batch norm updates its statistics, and group norm and upsampling stay on the workers."""
        x, mean, var = _rand(4, 6, 8, 8), _rand(6), _rand(6).abs() + 1

        def _batch_norm(t: torch.Tensor, m: torch.Tensor, v: torch.Tensor, train: bool) -> tuple[torch.Tensor, ...]:
            """Run batch norm on copies of the statistics."""
            m, v = m.clone(), v.clone()
            return F.batch_norm(t, m, v, training=train), m, v

        self.check("batch norm", lambda *t: _batch_norm(*t, False), x, mean, var)
        self.check("batch norm training", lambda *t: _batch_norm(*t, True), x, mean, var)
        self.check("group norm", lambda t, w: F.group_norm(t, 3, w), x, mean)
        self.check("upsample", lambda t: F.interpolate(t, scale_factor=2), x)
        self.check("upsample size", lambda t: F.interpolate(t, size=(13, 5), mode="nearest-exact"), x)

    def test_gradients(self) -> None:
        """The gradients of the operations are the CPU gradients."""

        def _grads(fn: Callable[..., torch.Tensor], *args: torch.Tensor) -> list[torch.Tensor]:
            """Return the gradients of the operands."""
            leaves = [a.clone().requires_grad_() for a in args]
            fn(*leaves).square().sum().backward()
            return [leaf.grad.cpu() for leaf in leaves if leaf.grad is not None]

        x, y = _rand(6, 5).abs() / 4 + 0.5, _rand(6, 5, seed=1) / 4
        a, b, c = _rand(4, 3, 2) / 4, _rand(4, 3, 5) / 4, _rand(4, 5, 2) / 4
        cases: dict[str, tuple[Callable[..., torch.Tensor], tuple[torch.Tensor, ...]]] = {
            "expm1": (torch.expm1, (y,)),
            "reciprocal": (torch.reciprocal, (x,)),
            "leaky_relu": (lambda t: F.leaky_relu(t, 0.1), (y,)),
            "pow": (torch.pow, (x, y)),
            "maximum": (torch.maximum, (x, y[:1])),
            "max dim": (lambda t: t.max(1).values, (y,)),
            "clamp": (torch.clamp, (y, x - 1, x)),
            "baddbmm": (torch.baddbmm, (a, b, c)),
            "group norm": (lambda t: F.group_norm(t, 2), (_rand(3, 4, 5),)),
        }
        for name, (fn, args) in cases.items():
            with self.subTest(case=name):
                got = _grads(fn, *(t.to("densor") for t in args))
                for g, w in zip(got, _grads(fn, *args), strict=True):
                    torch.testing.assert_close(g, w, rtol=1e-4, atol=1e-4)


class OneWorkerOpTests(WorkerOpTests):
    """The same operations with one worker."""

    workers: ClassVar[int] = 1


class LayerTests(_WorkerCase):
    """Layers for which PyTorch calls one operation of the device."""

    def compare(self, module: torch.nn.Module, call: Callable[..., Any], *args: torch.Tensor, train: bool = False) -> None:
        """Compare the output, and with ``train`` the gradients, of a module on densor and on the CPU.

        Args:
            module: CPU module.
            call: Function of the module and the tensors that returns a tensor or a tuple.
            *args: CPU tensors.
            train: Whether to compare the gradients.
        """
        remote = copy.deepcopy(module).to("densor")
        with torch.set_grad_enabled(train):
            want, got = call(module, *args), call(remote, *(a.to("densor") for a in args))
            for g, w in zip(got, want, strict=True) if isinstance(want, tuple) else [(got, want)]:
                torch.testing.assert_close(g.cpu(), w, rtol=1e-4, atol=1e-4, equal_nan=True)
            if train:
                want.sum().backward()
                got.sum().backward()
        if train:
            for p, q in zip(module.parameters(), remote.parameters(), strict=True):
                assert p.grad is not None and q.grad is not None
                torch.testing.assert_close(q.grad.cpu(), p.grad, rtol=1e-4, atol=1e-4)

    def test_recurrent_layers(self) -> None:
        """LSTM and GRU give the CPU output and gradients."""
        torch.manual_seed(0)
        x = _rand(3, 4, 5) / 4
        for name, layer in {
            "lstm": torch.nn.LSTM(5, 6, num_layers=2),
            "gru": torch.nn.GRU(5, 6, bidirectional=True),
            "gru without bias": torch.nn.GRU(5, 6, bias=False),
        }.items():
            with self.subTest(case=name):
                self.compare(layer, lambda m, t: m(t)[0], x, train=True)

    def test_attention_and_encoder(self) -> None:
        """The evaluation path of attention and the encoder gives the CPU output."""
        torch.manual_seed(0)
        x = _rand(3, 4, 8) / 4
        padding = torch.tensor([[False] * 4, [False, False, True, True], [False, False, False, True]])
        causal = torch.ones(4, 4, dtype=torch.bool).triu(1)
        attention = torch.nn.MultiheadAttention(8, 2, batch_first=True).eval()
        self.compare(attention, lambda m, t: m(t, t, t), x)
        self.compare(attention, lambda m, t, p: m(t, t, t, key_padding_mask=p, need_weights=False)[0], x, padding)
        self.compare(attention, lambda m, t, p: m(t, t, t, attn_mask=p, average_attn_weights=False), x, causal)
        # A row without any key is NaN on the CPU.
        self.compare(attention, lambda m, t, p: m(t, t, t, attn_mask=p, need_weights=False)[0], x, causal | (causal.sum(1) == 1)[:, None])
        for norm_first in (False, True):
            with self.subTest(norm_first=norm_first):
                layer = torch.nn.TransformerEncoderLayer(8, 2, 16, batch_first=True, activation="gelu", norm_first=norm_first)
                encoder = torch.nn.TransformerEncoder(layer, 2, enable_nested_tensor=not norm_first).eval()
                self.compare(encoder, lambda m, t: m(t), x)
                keep = (~padding)[..., None].float()
                self.compare(encoder, lambda m, t, p, k: m(t, src_key_padding_mask=p) * k, x, padding, keep)


class CopyTests(_WorkerCase):
    """``copy.deepcopy`` of densor tensors."""

    def test_deepcopy(self) -> None:
        """A copy has new memory, and keeps shared memory, gradients, and repeated objects."""
        x = _rand(6, 5)
        table = x.to("densor")
        weight = table.clone().requires_grad_()
        (weight * weight).sum().backward()
        with densor.strict(StrictMode.ERROR):
            new_table, view, again, new_weight = copy.deepcopy([table, table[1:4, ::2], table, weight])
        assert weight.grad is not None and new_weight.grad is not None
        self.assertIs(new_table, again)
        torch.testing.assert_close(view.cpu(), x[1:4, ::2])
        torch.testing.assert_close(new_weight.grad.cpu(), weight.grad.cpu())
        self.assertTrue(new_weight.requires_grad)
        new_table.zero_()
        self.assertEqual(float(view.abs().sum()), 0.0)
        torch.testing.assert_close(table.cpu(), x)
        with self.assertRaisesRegex(RuntimeError, "graph leaves"):
            copy.deepcopy(weight * 2)

    def test_deepcopy_module(self) -> None:
        """A copied module has equal and separate weights, and the CPU copy still works."""
        module = torch.nn.Sequential(torch.nn.Linear(5, 4), torch.nn.BatchNorm1d(4)).to("densor")
        module.requires_grad_(False)
        copied = copy.deepcopy(module)
        for (name, a), b in zip(module.state_dict().items(), copied.state_dict().values(), strict=True):
            torch.testing.assert_close(b.cpu(), a.cpu(), msg=name)
        old, new = next(module.parameters()), next(copied.parameters())
        self.assertIsInstance(new, torch.nn.Parameter)
        new.zero_()
        self.assertGreater(float(old.abs().sum()), 0.0)


class AutocastTests(_WorkerCase):
    """``torch.autocast("densor")``."""

    def test_types(self) -> None:
        """Products use the type of the context, and the loss and the gradients use ``float32``."""
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(5, 8), torch.nn.LayerNorm(8), torch.nn.GELU(), torch.nn.Linear(8, 4))
        remote = copy.deepcopy(model).to("densor")
        x, target = _rand(6, 5), torch.tensor([0, 1, 2, 3, 0, 1])
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                remote.zero_grad()
                with torch.autocast("densor", dtype=dtype):
                    logits = remote(x.to("densor"))
                    loss = F.cross_entropy(logits, target.to("densor"))
                    with torch.autocast("densor", enabled=False):
                        self.assertEqual((x.to("densor") @ x.t().to("densor")).dtype, torch.float32)
                loss.backward()
                self.assertEqual((logits.dtype, loss.dtype), (dtype, torch.float32))
                torch.testing.assert_close(logits.detach().cpu().float(), model(x).detach(), rtol=0.05, atol=0.05)
                self.assertEqual({p.grad.dtype for p in remote.parameters() if p.grad is not None}, {torch.float32})
        self.assertEqual((x.to("densor") @ x.t().to("densor")).dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
