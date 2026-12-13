"""Tolerances, result dataclasses, and tensor comparison helpers for densor.judge."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from densor.enums import Backend
from densor.protocol import FP8_DTYPES

WRONG_RESULT = "wrong result"
WRONG_METADATA = "wrong metadata"
WRONG_GRAD = "wrong grad"
SHARD_LEAK = "shard leak"
EVICTION_NOT_TRIGGERED = "eviction not triggered"
EXCEPTION = "exception"
ALIAS_VIOLATION = "alias violation"

DTYPE_TOLERANCES: dict[torch.dtype, tuple[float, float]] = {
    torch.float64: (1e-10, 1e-10),
    torch.float32: (1e-4, 1e-4),
    torch.float16: (1e-2, 1e-2),
    torch.bfloat16: (2e-2, 2e-2),
    torch.float8_e4m3fn: (1.5e-1, 1.5e-1),
    torch.float8_e5m2: (2.5e-1, 2.5e-1),
}


def tolerance_for_dtype(dtype: torch.dtype, *, scale: float = 1.0) -> tuple[float, float]:
    """Return ``(rtol, atol)`` for a floating dtype, optionally scaled.

    Args:
        dtype: PyTorch scalar dtype.
        scale: Multiplier applied to both relative and absolute tolerances.

    Returns:
        Tuple of ``(rtol, atol)``.
    """
    rtol, atol = DTYPE_TOLERANCES.get(dtype, (1e-4, 1e-4))
    return rtol * scale, atol * scale


@dataclass
class Failure:
    """Structured failure record for a single judge check."""

    category: str
    message: str
    details: list[str] = field(default_factory=list)
    case: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this failure record to a JSON-compatible dictionary.

        Returns:
            Failure dictionary representation.
        """
        return {
            "category": self.category,
            "message": self.message,
            "details": list(self.details),
            "case": self.case,
        }


@dataclass
class CaseResult:
    """Outcome of a single test case inside a judge suite."""

    name: str
    suite: str
    ok: bool
    elapsed_ms: float
    failure: Failure | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this test case outcome to a JSON-compatible dictionary.

        Returns:
            Case result dictionary representation.
        """
        return {
            "name": self.name,
            "suite": self.suite,
            "ok": self.ok,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "failure": self.failure.to_dict() if self.failure is not None else None,
            "meta": dict(self.meta),
        }


@dataclass
class SuiteSummary:
    """Aggregate summary for one judge suite."""

    name: str
    total: int
    passed: int
    failed: int
    elapsed_s: float
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this suite summary to a JSON-compatible dictionary.

        Returns:
            Suite summary dictionary representation.
        """
        return {
            "name": self.name,
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "elapsed_s": round(self.elapsed_s, 3),
            "meta": dict(self.meta),
        }


@dataclass
class JudgeReport:
    """Full structured report emitted by a densor.judge run."""

    ok: bool
    seed: int
    cluster_info: list[dict[str, Any]]
    suites: list[SuiteSummary]
    results: list[CaseResult]
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full judge report into a JSON-compatible dictionary.

        Returns:
            Complete report dictionary with cluster info, suites, and failures.
        """
        return {
            "ok": self.ok,
            "seed": self.seed,
            "elapsed_s": round(self.elapsed_s, 3),
            "total": len(self.results),
            "passed": sum(1 for r in self.results if r.ok),
            "failed": sum(1 for r in self.results if not r.ok),
            "cluster": [
                {
                    "name": w.get("name"),
                    "backend": w.get("backend"),
                    "device_name": w.get("device_name"),
                    "vram_budget": w.get("vram_budget"),
                }
                for w in self.cluster_info
            ],
            "suites": [s.to_dict() for s in self.suites],
            "failures": [r.to_dict() for r in self.results if not r.ok],
            "results": [r.to_dict() for r in self.results],
        }


def _flat_to_coords(flat_idx: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    """Convert a linear flat element index into N-D tensor coordinates.

    Args:
        flat_idx: Zero-based linear index into a flattened C-order tensor.
        shape: Target N-D tensor shape.

    Returns:
        Coordinate tuple matching ``shape``.
    """
    if not shape:
        return ()
    coords: list[int] = []
    rem = flat_idx
    for dim in reversed(shape):
        coords.append(rem % dim)
        rem //= dim
    coords.reverse()
    return tuple(coords)


def compare_tensors(
    actual: torch.Tensor,
    expected_cpu: torch.Tensor,
    *,
    label: str = "output",
    rtol: float | None = None,
    atol: float | None = None,
    scale: float = 1.0,
    category: str = WRONG_RESULT,
    require_densor_device: bool = True,
) -> Failure | None:
    """Compare a densor tensor against a CPU reference tensor.

    Args:
        actual: Output tensor under test.
        expected_cpu: Ground-truth CPU reference tensor.
        label: Diagnostic label identifying the tensor in failure messages.
        rtol: Optional relative tolerance override.
        atol: Optional absolute tolerance override.
        scale: Tolerance multiplier applied when ``rtol``/``atol`` are omitted.
        category: Failure category constant used when values differ.
        require_densor_device: Require ``actual.device.type == "densor"`` when ``True``.

    Returns:
        :class:`Failure` describing any mismatch, or ``None`` if equal within tolerance.
    """
    if require_densor_device and actual.device.type != "densor":
        return Failure(
            WRONG_METADATA,
            f"{label}: expected densor device, got {actual.device}",
        )
    if tuple(actual.shape) != tuple(expected_cpu.shape):
        return Failure(
            WRONG_METADATA,
            f"{label}: shape mismatch: expected {tuple(expected_cpu.shape)}, got {tuple(actual.shape)}",
        )
    if actual.dtype != expected_cpu.dtype:
        return Failure(
            WRONG_METADATA,
            f"{label}: dtype mismatch: expected {expected_cpu.dtype}, got {actual.dtype}",
        )

    actual_cpu = actual.detach().to(Backend.CPU)
    exp_cpu = expected_cpu.detach().to(Backend.CPU)
    if exp_cpu.numel() == 0:
        return None

    if not exp_cpu.is_floating_point():
        if torch.equal(actual_cpu, exp_cpu):
            return None
        diff_mask = (actual_cpu != exp_cpu).reshape(-1)
        first_idx = int(torch.nonzero(diff_mask, as_tuple=False)[0].item())
        coords = _flat_to_coords(first_idx, tuple(exp_cpu.shape))
        exp_val = exp_cpu.reshape(-1)[first_idx].item()
        act_val = actual_cpu.reshape(-1)[first_idx].item()
        n_diff = int(diff_mask.sum().item())
        return Failure(
            category,
            f"{label}: {n_diff}/{exp_cpu.numel()} elements differ (dtype={exp_cpu.dtype})",
            [
                f"first mismatch at {coords}: expected={exp_val!r}, got={act_val!r}",
            ],
        )

    default_rtol, default_atol = tolerance_for_dtype(exp_cpu.dtype, scale=scale)
    r_tol = default_rtol if rtol is None else rtol
    a_tol = default_atol if atol is None else atol

    cmp_actual = actual_cpu.float() if exp_cpu.dtype in FP8_DTYPES else actual_cpu
    cmp_exp = exp_cpu.float() if exp_cpu.dtype in FP8_DTYPES else exp_cpu
    nan_match = torch.equal(torch.isnan(cmp_actual), torch.isnan(cmp_exp))
    inf_match = torch.equal(torch.isinf(cmp_actual), torch.isinf(cmp_exp))
    if nan_match and inf_match and torch.allclose(cmp_actual, cmp_exp, rtol=r_tol, atol=a_tol, equal_nan=True):
        return None

    act_f = actual_cpu.float().reshape(-1)
    exp_f = exp_cpu.float().reshape(-1)
    both_nan = torch.isnan(act_f) & torch.isnan(exp_f)
    both_pos_inf = (act_f == float("inf")) & (exp_f == float("inf"))
    both_neg_inf = (act_f == float("-inf")) & (exp_f == float("-inf"))
    exact_special = both_nan | both_pos_inf | both_neg_inf

    abs_diff = torch.where(exact_special, torch.zeros_like(act_f), (act_f - exp_f).abs())
    # Treat NaN vs non-NaN or mismatched infinities as +inf error so they sort first
    abs_diff = torch.where(torch.isnan(abs_diff), torch.full_like(abs_diff, float("inf")), abs_diff)
    worst_idx = int(torch.argmax(abs_diff).item())
    coords = _flat_to_coords(worst_idx, tuple(exp_cpu.shape))
    max_abs = float(abs_diff[worst_idx].item())
    exp_val = float(exp_f[worst_idx].item())
    act_val = float(act_f[worst_idx].item())
    denom = max(abs(exp_val), 1e-12)
    rel_at_worst = max_abs / denom if max_abs != float("inf") else float("inf")
    return Failure(
        category,
        (
            f"{label}: values differ beyond tol (dtype={exp_cpu.dtype}, "
            f"rtol={r_tol:.2e}, atol={a_tol:.2e}, max_abs={max_abs:.3e})"
        ),
        [
            f"worst element at {coords}: expected={exp_val:.6g}, got={act_val:.6g}, rel={rel_at_worst:.3e}",
        ],
    )
