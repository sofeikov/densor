"""Tests for complex numbers, and for views that read the same bytes as another number type."""

from __future__ import annotations

import unittest
from collections.abc import Callable

import torch

import densor
from densor.enums import Backend
from densor.judge.cluster import LocalCluster
from densor.protocol import cast_storage

_X: torch.Tensor = torch.randn(3, 5, 4)
_C: torch.Tensor = torch.randn(4, 4, dtype=torch.complex64)
_Op = Callable[[str], torch.Tensor]


def _rotary(d: str) -> torch.Tensor:
    """Turn pairs of values by an angle, as the attention of some image models does."""
    pairs = torch.view_as_complex(_X.to(d).unflatten(-1, (2, 2)))
    angles = torch.outer(torch.arange(5.0, device=d), torch.tensor([1.0, 0.1], device=d))
    return torch.view_as_real(pairs * torch.polar(torch.ones_like(angles), angles)).flatten(2)


def _changed(change: Callable[[torch.Tensor, str], object]) -> _Op:
    """Return a function that changes a copy of a complex tensor through a view."""

    def _run(d: str) -> torch.Tensor:
        copy = _C.to(d).clone()
        change(copy, d)
        return copy

    return _run


_NATIVE: dict[str, _Op] = {
    "rotary positions": _rotary,
    "fft": lambda d: torch.fft.fft2(_X.to(d)).real,
    "real fft and back": lambda d: torch.fft.irfft(torch.fft.rfft(_X.to(d))),
    "conjugate": lambda d: _C.to(d).conj().cpu(),
    "conjugate times value": lambda d: _C.to(d).conj() * _C.to(d),
    "imaginary part of a conjugate": lambda d: _C.to(d).conj().imag + 1,
    "matrix times conjugate": lambda d: _C.to(d) @ _C.to(d).mH,
    "absolute": lambda d: _C.to(d).abs(),
    "python number": lambda d: _C.to(d) * 2j + 1,
    "real times complex": lambda d: _X[0, 0].to(d) * _C.to(d),
    "join": lambda d: torch.cat([_C.to(d), _C.to(d)]),
    "rows": lambda d: _C.to(d)[torch.tensor([0, 2], device=d)],
    "sum": lambda d: _C.to(d).sum(),
    "select by a condition": lambda d: torch.where(_C.to(d).abs() > 1, _C.to(d), 0),
    "bits of a number": lambda d: _X.to(d).view(torch.int32) + 1,
    "part with an odd rest": lambda d: torch.view_as_complex(torch.arange(11.0, device=d)[2:10].view(4, 2)),
    "write through a real view": _changed(lambda t, _: torch.view_as_real(t).mul_(2)),
    "write a part": _changed(lambda t, _: torch.view_as_real(t)[..., 0].fill_(7)),
    "write from the CPU": _changed(lambda t, _: torch.view_as_real(t)[1:].copy_(torch.ones(3, 4, 2))),
    "write to a conjugate": _changed(lambda t, d: t.conj().copy_(_C.to(d) + 1)),
    "change a conjugate": _changed(lambda t, _: t.conj().mul_(2j)),
}


class ComplexNumberTests(unittest.TestCase):
    """Complex numbers give the values of PyTorch."""

    def _check(self) -> None:
        """Compare all cases with the CPU."""
        for name, op in _NATIVE.items():
            with self.subTest(name):
                want = op("cpu").resolve_conj().resolve_neg()
                have = op("densor:0").cpu().resolve_conj().resolve_neg()
                torch.testing.assert_close(have, want, rtol=1e-5, atol=1e-5)

    def test_one_worker_needs_no_fallback(self) -> None:
        """One worker runs all cases on its own device."""
        with LocalCluster(num_workers=1, device=Backend.CPU), densor.strict():
            self._check()

    def test_two_workers(self) -> None:
        """Tensors that are split over two workers give the same values."""
        with LocalCluster(num_workers=2, device=Backend.CPU):
            self._check()

    def test_operation_that_writes_to_a_marked_view(self) -> None:
        """A matrix product into a conjugated view is an error, not a wrong value."""
        with LocalCluster(num_workers=1, device=Backend.CPU), self.assertRaises((NotImplementedError, RuntimeError)):
            x = _C.to("densor:0")
            torch.mm(x, x, out=x.clone().conj())

    def test_cast_storage(self) -> None:
        """Bytes that belong to no value are left out."""
        x = torch.arange(11.0)
        self.assertIs(cast_storage(x, torch.float32), x)
        self.assertEqual(cast_storage(x, torch.complex64).shape, (5,))
        self.assertEqual(cast_storage(x, torch.uint8).shape, (44,))
        self.assertEqual(cast_storage(torch.arange(3, dtype=torch.uint8), torch.int64).shape, (0,))


if __name__ == "__main__":
    unittest.main()
