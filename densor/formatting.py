"""Safe corner-only tensor formatting and placement summary for densor tensors."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch._tensor_str as _tensor_str_mod
import torch.utils._python_dispatch

from .enums import MemoryTier
from .profiler import format_bytes
from .protocol import FP8_DTYPES

if TYPE_CHECKING:
    from .runtime import DensorRuntime, StorageEntry

LARGE_TENSOR_NUMEL_THRESHOLD = 1024
MAX_CORNER_ELEMENTS = 4096

_HOOK_INSTALLED = False
_ORIG_STR: Callable[..., str] | None = None


@dataclass(frozen=True)
class CornerPlan:
    """Per-dimension slice spans describing the corners of a large tensor."""

    dim_spans: list[list[tuple[int, int]]]
    corner_shape: tuple[int, ...]
    summarized_dims: list[bool]
    effective_edgeitems: int
    summary_only: bool = False


def compute_corner_plan(shape: tuple[int, ...], edgeitems: int) -> CornerPlan:
    """Compute minimal corner slice spans bounded by ``MAX_CORNER_ELEMENTS``.

    Args:
        shape: Full logical tensor shape.
        edgeitems: Requested number of leading/trailing items per summarized axis.

    Returns:
        :class:`CornerPlan` describing corner spans, effective edgeitems, and
        whether only an ellipsis summary should be rendered.
    """
    if len(shape) == 0:
        return CornerPlan(
            dim_spans=[],
            corner_shape=(),
            summarized_dims=[],
            effective_edgeitems=edgeitems,
            summary_only=False,
        )

    if edgeitems <= 0:
        return CornerPlan(
            dim_spans=[[] for _ in shape],
            corner_shape=tuple(0 for _ in shape),
            summarized_dims=[d > 0 for d in shape],
            effective_edgeitems=0,
            summary_only=True,
        )

    eff_edge = int(edgeitems)
    while eff_edge >= 1:
        dim_spans: list[list[tuple[int, int]]] = []
        corner_dims: list[int] = []
        summarized: list[bool] = []
        total_elems = 1
        for dim_len in shape:
            if dim_len > 2 * eff_edge:
                dim_spans.append([(0, eff_edge), (dim_len - eff_edge, eff_edge)])
                corner_dims.append(2 * eff_edge)
                summarized.append(True)
                total_elems *= 2 * eff_edge
            else:
                dim_spans.append([(0, dim_len)])
                corner_dims.append(dim_len)
                summarized.append(False)
                total_elems *= dim_len
        if total_elems <= MAX_CORNER_ELEMENTS:
            return CornerPlan(
                dim_spans=dim_spans,
                corner_shape=tuple(corner_dims),
                summarized_dims=summarized,
                effective_edgeitems=eff_edge,
                summary_only=False,
            )
        eff_edge -= 1

    return CornerPlan(
        dim_spans=[[] for _ in shape],
        corner_shape=tuple(0 for _ in shape),
        summarized_dims=[d > 0 for d in shape],
        effective_edgeitems=0,
        summary_only=True,
    )


def _format_corner_vector(
    vec: torch.Tensor,
    orig_len: int,
    indent: int,
    edgeitems: int,
    formatter: Any,
) -> str:
    """Format a 1-D corner-gathered tensor slice with optional ellipsis.

    Args:
        vec: 1-D CPU corner tensor slice.
        orig_len: Original full tensor length along this dimension.
        indent: Current indentation width in spaces.
        edgeitems: Effective edge item count per side.
        formatter: PyTorch internal scalar formatter instance.

    Returns:
        Formatted 1-D tensor string representation.
    """
    element_length = formatter.width() + 2
    elements_per_line = max(
        1,
        int(math.floor((_tensor_str_mod.PRINT_OPTS.linewidth - indent) / element_length)),
    )
    if orig_len > 2 * edgeitems and edgeitems > 0:
        head = [formatter.format(val) for val in vec[:edgeitems].tolist()]
        tail = [formatter.format(val) for val in vec[-edgeitems:].tolist()]
        data = head + [" ..."] + tail
    else:
        data = [formatter.format(val) for val in vec.tolist()]

    data_lines = [
        data[i : i + elements_per_line]
        for i in range(0, len(data), elements_per_line)
    ]
    lines = [", ".join(line) for line in data_lines]
    return "[" + ("," + "\n" + " " * (indent + 1)).join(lines) + "]"


def _format_corner_tensor(
    corner: torch.Tensor,
    orig_shape: tuple[int, ...],
    indent: int,
    edgeitems: int,
    formatter: Any,
) -> str:
    """Recursively format an N-D corner-gathered CPU tensor with ellipses.

    Args:
        corner: Corner-gathered CPU tensor.
        orig_shape: Original logical shape of the densor tensor.
        indent: Current column indentation depth.
        edgeitems: Effective edge item count per summarized dimension.
        formatter: PyTorch internal scalar formatter instance.

    Returns:
        Formatted multi-line tensor string body.
    """
    dim = corner.dim()
    if dim == 0:
        return _tensor_str_mod._scalar_str(corner, formatter)
    if dim == 1:
        return _format_corner_vector(corner, orig_shape[0], indent, edgeitems, formatter)

    orig_len = orig_shape[0]
    if orig_len > 2 * edgeitems and edgeitems > 0:
        slices = (
            [
                _format_corner_tensor(
                    corner[i], orig_shape[1:], indent + 1, edgeitems, formatter
                )
                for i in range(edgeitems)
            ]
            + ["..."]
            + [
                _format_corner_tensor(
                    corner[i], orig_shape[1:], indent + 1, edgeitems, formatter
                )
                for i in range(corner.size(0) - edgeitems, corner.size(0))
            ]
        )
    else:
        slices = [
            _format_corner_tensor(
                corner[i], orig_shape[1:], indent + 1, edgeitems, formatter
            )
            for i in range(corner.size(0))
        ]

    tensor_str = ("," + "\n" * (dim - 1) + " " * (indent + 1)).join(slices)
    return "[" + tensor_str + "]"


def _format_placement_summary(
    entry: StorageEntry,
    runtime: DensorRuntime,
    fetched_tiers: dict[int, MemoryTier],
) -> str:
    """Summarize worker shard placement and memory tier residency for display.

    Args:
        entry: Storage metadata entry for the formatted tensor.
        runtime: Active :class:`DensorRuntime` providing worker display names.
        fetched_tiers: Mapping from shard ID to observed residency tier.

    Returns:
        Compact placement summary string (including shard count, tiers, and size).
    """
    worker_names: list[str] = []
    if runtime._cluster is not None:
        worker_names = [w.name for w in runtime._cluster.workers]

    def _wname(idx: int) -> str:
        """Resolve a worker display name from its index.

        Args:
            idx: Zero-based worker index.

        Returns:
            Worker name string.
        """
        if 0 <= idx < len(worker_names):
            return worker_names[idx]
        return f"worker{idx}"

    shards = entry.shards
    size_str = format_bytes(entry.nbytes)
    if len(shards) == 1:
        sh = shards[0]
        tier = fetched_tiers.get(sh.shard_id, sh.tier)
        return f"{_wname(sh.worker_idx)}@{tier} ({size_str})"

    if len(shards) <= 4:
        parts = [
            f"{_wname(sh.worker_idx)}[{sh.start}:{sh.end}]@{fetched_tiers.get(sh.shard_id, sh.tier)}"
            for sh in shards
        ]
    else:
        head = [
            f"{_wname(sh.worker_idx)}[{sh.start}:{sh.end}]@{fetched_tiers.get(sh.shard_id, sh.tier)}"
            for sh in shards[:2]
        ]
        tail = shards[-1]
        parts = head + [
            "...",
            f"{_wname(tail.worker_idx)}[{tail.start}:{tail.end}]@{fetched_tiers.get(tail.shard_id, tail.tier)}",
        ]
    return f"{len(shards)} shards: {', '.join(parts)} ({size_str})"


class _ComplexFormatter:
    """Formatter for complex numbers with the interface of the formatter of PyTorch for real numbers."""

    def __init__(self, values: torch.Tensor) -> None:
        """Find the format of both parts.

        Args:
            values: Complex values on the CPU.
        """
        self.real: Any = _tensor_str_mod._Formatter(values.real)
        self.imag: Any = _tensor_str_mod._Formatter(values.imag)

    def width(self) -> int:
        """Return the number of characters of a value.

        Returns:
            Width of both parts and the letter ``j``.
        """
        return int(self.real.width() + self.imag.width() + 1)

    def format(self, value: complex) -> str:
        """Write one value.

        Args:
            value: Complex number.

        Returns:
            Text such as ``1.5000-0.2500j``.
        """
        imag = (self.imag.format(value.imag) + "j").lstrip()
        return self.real.format(value.real) + (imag if imag[0] in "+-" else f"+{imag}")


def _with_marks(tensor: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Apply the lazy conjugation and the lazy minus sign of a tensor to the values from the workers.

    Args:
        tensor: Densor tensor, which can have the marks.
        values: Its stored values on the CPU.

    Returns:
        Values without marks.
    """
    if tensor.is_conj():
        values = values.conj().resolve_conj()
    return -values if tensor.is_neg() else values


def format_densor_tensor(
    inp: torch.Tensor,
    *,
    orig_str_fn: Callable[..., str],
    tensor_contents: str | None = None,
) -> str:
    """Format a densor tensor without gathering large tensors to the controller.

    Args:
        inp: Tensor passed to ``repr()`` or ``str()``.
        orig_str_fn: Original ``torch._tensor_str._str`` fallback function.
        tensor_contents: Optional pre-formatted tensor body string.

    Returns:
        Human-readable tensor representation string.
    """
    if (
        tensor_contents is not None
        or inp.device.type != "densor"
        or torch._C._functorch.is_functorch_wrapped_tensor(inp)
        or inp.is_sparse
        or inp.is_nested
        or inp.is_meta
        or inp.layout != torch.strided
    ):
        return orig_str_fn(inp, tensor_contents=tensor_contents)

    from .runtime import RUNTIME

    with torch.no_grad(), torch.utils._python_dispatch._disable_current_modes():
        guard = torch._C._DisableFuncTorch()  # noqa: F841
        is_plain_tensor = type(inp) is torch.Tensor or type(inp) is torch.nn.Parameter
        prefix = "tensor(" if is_plain_tensor else f"{type(inp).__name__}("
        indent = len(prefix)
        self, tangent = torch.autograd.forward_ad.unpack_dual(inp)

        suffixes: list[str] = [f"device='{self.device}'"]
        has_default_dtype = self.dtype in (
            torch.get_default_dtype(),
            torch.int64,
            torch.bool,
        )

        numel = self.numel()
        if numel == 0:
            if self.dim() != 1:
                suffixes.append("size=" + str(tuple(self.shape)))
            if self.dtype != torch.get_default_dtype():
                suffixes.append("dtype=" + str(self.dtype))
            tensor_str = "[]"
        elif numel <= LARGE_TENSOR_NUMEL_THRESHOLD:
            if not _tensor_str_mod.PRINT_OPTS.edgeitems:
                suffixes.append("size=" + str(tuple(self.shape)))
            if not has_default_dtype:
                suffixes.append("dtype=" + str(self.dtype))
            cpu_val = _with_marks(self, RUNTIME._gather_cpu_tensor(self))
            tensor_str = _tensor_str_mod._tensor_str(cpu_val, indent)
        else:
            suffixes.append("size=" + str(tuple(self.shape)))
            if not has_default_dtype:
                suffixes.append("dtype=" + str(self.dtype))
            edgeitems = int(_tensor_str_mod.PRINT_OPTS.edgeitems)
            corner_cpu, plan, entry, fetched_tiers = RUNTIME._gather_corner_cpu(
                self, edgeitems
            )
            if corner_cpu is None or plan.summary_only:
                tensor_str = "..."
            else:
                corner_cpu = _with_marks(self, corner_cpu)
                fmt_corner = corner_cpu.float() if corner_cpu.dtype in FP8_DTYPES else corner_cpu
                formatter = (_ComplexFormatter if fmt_corner.is_complex() else _tensor_str_mod._Formatter)(fmt_corner)
                tensor_str = _format_corner_tensor(
                    fmt_corner,
                    tuple(self.shape),
                    indent,
                    plan.effective_edgeitems,
                    formatter,
                )
            placement = _format_placement_summary(entry, RUNTIME, fetched_tiers)
            suffixes.append(f"placement='{placement}'")

        grad_fn_name = None
        try:
            grad_fn = inp.grad_fn
        except RuntimeError:
            grad_fn_name = "Invalid"

        if grad_fn_name is None and grad_fn is not None:  # type: ignore[possibly-undefined]
            grad_fn_name = type(grad_fn).__name__
            if grad_fn_name == "CppFunction":
                grad_fn_name = grad_fn.name().rsplit("::", 1)[-1]

        if grad_fn_name is not None:
            suffixes.append(f"grad_fn=<{grad_fn_name}>")
        elif inp.requires_grad:
            suffixes.append("requires_grad=True")

        has_names_fn = getattr(self, "has_names", None)
        if callable(has_names_fn) and has_names_fn():
            suffixes.append(f"names={self.names}")

        if tangent is not None:
            suffixes.append(f"tangent={tangent}")

        string_repr = _tensor_str_mod._add_suffixes(
            prefix + tensor_str,
            suffixes,
            indent,
            force_newline=False,
        )
        if isinstance(self, torch.nn.Parameter) and not is_plain_tensor:
            string_repr = f"Parameter({string_repr})"
        return string_repr


def install_tensor_str_hook() -> None:
    """Install the corner-only densor tensor formatter onto ``torch._tensor_str._str``."""
    global _HOOK_INSTALLED, _ORIG_STR
    if _HOOK_INSTALLED:
        return
    _ORIG_STR = _tensor_str_mod._str

    def _densor_str(self: torch.Tensor, *, tensor_contents: str | None = None) -> str:
        """Dispatch ``densor`` tensors to :func:`format_densor_tensor`.

        Args:
            self: Tensor being formatted.
            tensor_contents: Optional pre-formatted tensor body string.

        Returns:
            Formatted string representation.
        """
        assert _ORIG_STR is not None
        if isinstance(self, torch.Tensor) and self.device.type == "densor":
            return format_densor_tensor(
                self,
                orig_str_fn=_ORIG_STR,
                tensor_contents=tensor_contents,
            )
        return _ORIG_STR(self, tensor_contents=tensor_contents)

    tensor_str_mod: Any = _tensor_str_mod
    tensor_str_mod._str = _densor_str
    _HOOK_INSTALLED = True
