"""Tests for operations that a worker runs by their name."""

from __future__ import annotations

import unittest
from collections.abc import Callable
from typing import Any
from unittest import mock

import torch
import torch.nn.functional as F

import densor
from densor.aten_ops import ATEN_OPS, pure_overload
from densor.enums import Backend, RpcCommand
from densor.judge.cluster import LocalCluster

_Op = Callable[..., Any]
_GRID: torch.Tensor = torch.rand(4, 5, 5, 2) * 2 - 1
_ROWWISE: dict[str, _Op] = {
    "max_pool2d": lambda x: F.max_pool2d(x, 2),
    "max_pool2d with indices": lambda x: F.max_pool2d(x, 3, stride=1, padding=1, return_indices=True),
    "avg_pool2d": lambda x: F.avg_pool2d(x, 2, ceil_mode=True),
    "adaptive_avg_pool2d": lambda x: F.adaptive_avg_pool2d(x, (3, 2)),
    "bilinear": lambda x: F.interpolate(x, scale_factor=1.5, mode="bilinear"),
    "bilinear, smaller, antialias": lambda x: F.interpolate(x, size=(5, 4), mode="bilinear", antialias=True),
    "bicubic": lambda x: F.interpolate(x, size=(11, 9), mode="bicubic", align_corners=True),
    "linear": lambda x: F.interpolate(x.flatten(2), size=20, mode="linear"),
    "grid_sample": lambda x: F.grid_sample(x, _GRID.to(x.device), align_corners=False),
    "reflection_pad2d": lambda x: F.pad(x, (1, 2, 1, 0), mode="reflect"),
    "replication_pad1d": lambda x: F.pad(x.flatten(2), (1, 2), mode="replicate"),
    "unfold": lambda x: F.unfold(x, 3),
    "hardswish": F.hardswish,
    "hardsigmoid": F.hardsigmoid,
    "relu6": F.relu6,
    "mish": F.mish,
    "elu": F.elu,
    "erf": torch.erf,
    "nan_to_num": lambda x: torch.nan_to_num(x / (x > 0), nan=2.0),
    "acos": lambda x: torch.acos(x.clamp(-1, 1)),
}
_WHOLE: dict[str, _Op] = {
    "lookup in a part of a table": lambda x: F.embedding(torch.tensor([[1, 3], [0, 2]], device=x.device), x[1, 2]),
    "masked_scatter": lambda x: x.masked_scatter(x > 0, x.flatten() * 2),
    "sum of two dimensions": lambda x: x.sum((1, 3)),
    "sum of booleans": lambda x: (x > 0).sum(),
    "sum as float64": lambda x: x.sum(-1, dtype=torch.float64),
    "prod": lambda x: x[0, 0].prod(-1),
    "vector_norm": lambda x: torch.linalg.vector_norm(x, dim=(1, 2), keepdim=True),
    "norm": lambda x: x.norm(p=2, dim=-1, keepdim=True),
    "roll": lambda x: torch.roll(x, (1, -2), (2, 3)),
    "flip": lambda x: x.flip(0, 2),
    "glu": lambda x: F.glu(x, 1),
    "fold": lambda x: F.fold(F.unfold(x, 2), (8, 6), 2),
    "cumprod": lambda x: x.cumprod(2),
    "logsumexp": lambda x: x.logsumexp((0, 1)),
    "addmv": lambda x: torch.addmv(x[0, 0, 0], x[0, 0].mT, x[0, 0, :, 0]),
    "index_add": lambda x: x.index_add(1, torch.tensor([0, 2], device=x.device), x[:, :2]),
    "scatter_reduce": lambda x: x[0, 0].scatter_reduce(0, (x[0, 1] > 0).long(), x[0, 1], "amax"),
    "result with a strange layout": lambda x: x.transpose(1, 3).flip(1),
}


def _changed(name: str) -> _Op:
    """Return a function that changes a copy, or a part of a copy, of its input."""

    def _run(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        copy = x.clone()
        if name == "relu6_":
            F.relu6(copy, inplace=True)
        elif name == "part of a tensor":
            F.hardswish(copy[:, 1:, ::2], inplace=True)
        elif name == "masked_fill_":
            copy.masked_fill_(copy > 0.5, 3.0)
        else:
            torch.sum(x, (1, 2), out=copy[:, 0, 0])
        return copy, x

    return _run


def _leaves(result: Any) -> list[torch.Tensor]:
    """Return the tensors of a result on the CPU."""
    return [t.cpu() for t in (result if isinstance(result, tuple | list) else [result])]


class AtenOpsTests(unittest.TestCase):
    """The worker gives the same result as PyTorch, without the CPU of the controller."""

    def _check(self, ops: dict[str, _Op], workers: int) -> None:
        """Compare all operations in strict mode, in which a CPU fallback is an error."""
        x = torch.randn(4, 4, 8, 6)
        with LocalCluster(num_workers=workers, device=Backend.CPU), densor.strict():
            for name, op in ops.items():
                with self.subTest(name, workers=workers):
                    wanted = _leaves(op(x))
                    found = _leaves(op(x.to("densor:0")))
                    self.assertEqual(len(found), len(wanted))
                    for have, want in zip(found, wanted, strict=True):
                        self.assertEqual((have.dtype, have.shape), (want.dtype, want.shape))
                        torch.testing.assert_close(have, want, rtol=1e-5, atol=1e-6)

    def test_one_worker(self) -> None:
        """One worker runs all of them."""
        names = ("relu6_", "part of a tensor", "masked_fill_", "out")
        self._check({**_ROWWISE, **_WHOLE, **{name: _changed(name) for name in names}}, workers=1)

    def test_rows_on_two_workers(self) -> None:
        """Each worker uses its own rows."""
        self._check(_ROWWISE, workers=2)

    def test_all_rows_needed(self) -> None:
        """An operation over all rows of two workers still gives the right result."""
        x = torch.randn(4, 4, 8, 6)
        with LocalCluster(num_workers=2, device=Backend.CPU):
            for name, op in _WHOLE.items():
                with self.subTest(name):
                    for have, want in zip(_leaves(op(x.to("densor:0"))), _leaves(op(x)), strict=True):
                        torch.testing.assert_close(have, want, rtol=1e-5, atol=1e-6)

    def test_dimension_with_one_element(self) -> None:
        """A reduced dimension goes away, also if it has one element."""
        ops: dict[str, _Op] = {
            "norm": lambda x: x[:, :1, 0, 0].norm(dim=-1),
            "norm of order 1": lambda x: torch.linalg.vector_norm(x[:, :1, 0, 0], 1, -1),
            "all": lambda x: torch.linalg.vector_norm(x[0, 0, 0, :1], dim=0),
            "keep": lambda x: x[:, :1, 0, 0].norm(dim=1, keepdim=True),
            "median": lambda x: x[:, :1].median(1),
        }
        self._check(ops, workers=1)

    def test_python_number_for_a_tensor(self) -> None:
        """A number keeps the type rules of PyTorch."""
        ops: dict[str, _Op] = {
            "remainder": lambda x: torch.fmod(x, 2),
            "in place": lambda x: x.clone().fmod_(0.7),
            "half": lambda x: torch.fmod(x.half(), 0.5),
            "integer": lambda x: torch.fmod((x * 9).int(), 2),
            "integer and fraction": lambda x: torch.fmod((x * 9).int(), 1.5),
        }
        self._check(ops, workers=1)

    def test_other_default_type(self) -> None:
        """The worker does not decide the type of a result with its own default type."""
        x = torch.tensor([1, 2, 3])
        with LocalCluster(num_workers=1, device=Backend.CPU), mock.patch.object(torch, "get_default_dtype", return_value=torch.float64):
            self.assertEqual(densor.RUNTIME._run_by_name("aten::erf", "", (x.to("densor:0"),)), (False, None))
            self.assertTrue(densor.RUNTIME._run_by_name("aten::erf", "", (x.float().to("densor:0"),))[0])

    def test_several_destinations(self) -> None:
        """Results go to all destinations, also if one is a part of another tensor."""

        def _median(d: str) -> list[torch.Tensor]:
            """Write two results. The second destination is a column."""
            values, places = torch.zeros(2, device=d), torch.zeros(2, 2, dtype=torch.long, device=d)
            torch.median(x[:2].to(d), dim=1, out=(values, places[:, 0]))
            return _leaves([values, places])

        x = torch.randn(4, 6)
        for workers in (1, 2):
            with LocalCluster(num_workers=workers, device=Backend.CPU):
                for have, want in zip(_median("densor:0"), _median("cpu"), strict=True):
                    torch.testing.assert_close(have, want)

    def test_gradient_of_sign(self) -> None:
        """PyTorch uses a tensor without data for this gradient."""
        with LocalCluster(num_workers=1, device=Backend.CPU):
            x = torch.randn(3, device="densor:0", requires_grad=True)
            (grad,) = torch.autograd.grad(torch.sgn(x).sum(), x)
            self.assertEqual(grad.cpu().tolist(), [0, 0, 0])

    def test_replay_knows_the_changed_tensor(self) -> None:
        """An operation in place that changed nothing in the recorded steps still counts as a change."""

        def _step(x: torch.Tensor, device: str = "densor:0") -> torch.Tensor:
            """Change the uploaded tensor, read it, and upload the input again."""
            d = x.to(device, copy=True)
            F.hardswish(d, inplace=True)
            d.cpu()
            return (x.to(device) * 10 + d).cpu()

        x = torch.tensor([4.5, 5.0, 6.0])
        with LocalCluster(num_workers=1, device=Backend.CPU), densor.StepReplay(_step, max_record=6) as step:
            for i in range(8):
                step(x + i)
            torch.testing.assert_close(step(-x / 3), _step(-x / 3, "cpu"))

    def test_worker_checks_shape_and_type(self) -> None:
        """A result that differs from the registered tensor is an error."""
        with LocalCluster(num_workers=1, device=Backend.CPU) as cluster:
            worker = cluster.workers[0]
            worker.handle({"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": 9001, "shape": [2], "dtype": "float32"}, b"")
            req = {"cmd": RpcCommand.ATEN, "op": "erf", "overload": "default", "args": [{"input": 0}], "in_ids": [9001], "in_views": [None]}
            for dtype, shape in (("float64", [2]), ("float32", [2, 1])):
                with self.subTest(dtype), self.assertRaisesRegex(ValueError, "controller expects"):
                    worker.handle({**req, "out_ids": [9002], "out_views": [None], "out_types": [dtype], "out_shapes": [shape]}, b"")

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs a Mac GPU")
    def test_double_precision_on_a_mac(self) -> None:
        """A Mac GPU has no float64, so its worker keeps these tensors in host memory."""
        x = torch.randn(3, 4, dtype=torch.float64)
        ops: list[_Op] = [torch.erf, lambda t: t.flip(0), lambda t: t.cumprod(1), torch.linalg.vector_norm]
        with LocalCluster(num_workers=1, device=Backend.MPS):
            for op in ops:
                torch.testing.assert_close(op(x.to("densor:0")).cpu(), op(x))

    def test_wrong_arguments_give_the_error_of_pytorch(self) -> None:
        """A wrong argument gives an error at the call, not later."""
        with LocalCluster(num_workers=1, device=Backend.CPU), self.assertRaises((RuntimeError, IndexError)):
            torch.flip(torch.zeros(2, 2).to("densor:0"), (5,))

    def test_worker_checks_the_list(self) -> None:
        """A worker refuses an operation that is not in the list."""
        with LocalCluster(num_workers=1, device=Backend.CPU) as cluster:
            worker = cluster.workers[0]
            for name in ("from_file", "relu_", "set_"):
                with self.subTest(name), self.assertRaisesRegex(ValueError, "not in the list"):
                    worker.handle({"cmd": RpcCommand.ATEN, "op": name, "overload": "default"}, b"")

    def test_list_has_only_pure_operations(self) -> None:
        """Each name exists in PyTorch, and a variant of it makes new tensors."""
        for name in sorted(ATEN_OPS):
            with self.subTest(name):
                packet = getattr(torch.ops.aten, name)
                found = [pure_overload(f"aten::{name}", overload) for overload in packet.overloads()]
                self.assertTrue(any(f is not None and not f[2]._schema.is_mutable for f in found))
        self.assertIsNone(pure_overload("aten::from_file", "default"))


if __name__ == "__main__":
    unittest.main()
