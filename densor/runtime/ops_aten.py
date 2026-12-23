"""Controller side of the general ``ATEN`` command."""

from __future__ import annotations

import os
from typing import Any

import torch

from ..aten_ops import ROWWISE_ATEN_OPS, pure_overload
from ..enums import Backend, RpcCommand
from ..protocol import dtype_to_name
from .config import _is_densor
from .ops_composite import _CompositeOpsMixin


def _pack_number(value: Any) -> Any:
    """Write a number for the wire. A complex number becomes a list of its two parts.

    Args:
        value: Number.

    Returns:
        Number or list.
    """
    return [value.real, value.imag] if isinstance(value, complex) else value


class _AtenOpsMixin(_CompositeOpsMixin):
    """Run operations without an own command on the worker that has their input."""

    def _run_by_name(
        self, op_name: str, overload_name: str, args: tuple[Any, ...], has_complex: bool = False
    ) -> tuple[bool, Any]:
        """Send an operation to the worker by its name.

        This is the last step before the CPU fallback. It needs all tensors on one worker, or, for the
        operations of :data:`~densor.aten_ops.ROWWISE_ATEN_OPS`, the same rows on the same workers.

        Args:
            op_name: Qualified ATen operator name.
            overload_name: Overload name string.
            args: Boxed operator arguments.
            has_complex: Whether an argument has complex numbers.

        Returns:
            Tuple of ``(handled, result)``.
        """
        found = pure_overload(op_name, overload_name, has_complex)
        if found is None:
            return False, None
        base, overload, function = found
        given = getattr(getattr(torch.ops.aten, op_name.removeprefix("aten::")), overload_name or "default")
        inputs: list[torch.Tensor] = []
        without_data: list[Any] = []
        wire: list[Any] = []
        targets: list[Any] = []
        for spec, value in zip(given._schema.arguments, args, strict=False):
            if spec.is_out:
                targets.append(value)
                continue
            if spec.alias_info is not None and spec.alias_info.is_write:
                targets.append(value)
            packed = self._pack_named_argument(value, inputs)
            if packed is None:
                return False, None
            wire.append(packed[0])
            without_data.append(value.new_empty(value.shape, device=Backend.META) if isinstance(value, torch.Tensor) else value)
        if not inputs or any(t.numel() == 0 for t in inputs):
            return False, None
        views = [self._resolve_shard_views(t) for t in inputs]
        first = views[0]
        if first is None or not all(v is not None and len(v) == len(first) for v in views):
            return False, None
        by_input = [v for v in views if v is not None]
        rows = len(first) > 1
        if rows and (base not in ROWWISE_ATEN_OPS or any(not self._views_match_split(first, v) for v in by_input)):
            return False, None
        if not rows and len({v[0]["shard"].worker_idx for v in by_input}) != 1:
            return False, None
        try:
            names = [spec.name for spec in function._schema.arguments]
            keyword = {spec.name for spec in function._schema.arguments if spec.kwarg_only}
            by_name = dict(zip(names, without_data, strict=False))
            shapes = function(
                *[v for k, v in by_name.items() if k not in keyword], **{k: v for k, v in by_name.items() if k in keyword}
            )
        except (NotImplementedError, RuntimeError):
            # The CPU then gives the result, or the usual error message for wrong arguments.
            return False, None
        results = list(shapes) if isinstance(shapes, tuple | list) else [shapes]
        if not all(isinstance(r, torch.Tensor) for r in results) or (targets and len(targets) != len(results)):
            return False, None
        out_views: list[list[dict[str, Any]]] = []
        for at, result in enumerate(results):
            shape = tuple(int(d) for d in result.shape)
            if rows:
                shards = self._make_shards_from_views(first)
                if not shape or shape[0] != int(inputs[0].shape[0]):
                    return False, None
            else:
                shards = self._plan_shards(shape, worker_idx=first[0]["shard"].worker_idx)
            made = self._shards_to_views(shards)
            if targets:
                sources = {self._get_entry(t).storage_id for t in inputs}
                target = targets[at]
                resolved = (
                    self._resolve_out_views(made, target, shape, result.dtype, input_sids=sources) if _is_densor(target) else None
                )
                if resolved is None:
                    return False, None
                made = resolved
            out_views.append(made)
        items = [
            (
                spec["shard"].worker_idx,
                {
                    "cmd": RpcCommand.ATEN,
                    "op": base,
                    "overload": overload,
                    "args": wire,
                    "in_ids": [v[at]["shard"].shard_id for v in by_input],
                    "in_views": [v[at]["view"] for v in by_input],
                    "out_ids": [v[at]["shard"].shard_id for v in out_views],
                    "out_views": [v[at]["view"] for v in out_views],
                    "session_id": self.session_id,
                    "owner_pid": os.getpid(),
                    "start": out_views[0][at]["start"],
                    "end": out_views[0][at]["end"],
                },
                b"",
            )
            for at, spec in enumerate(first)
        ]
        self._dispatch_rpc(items, fire_and_forget=True)
        if targets:
            return True, targets[0] if len(targets) == 1 else tuple(targets)
        made_tensors = [
            self._wrap_shards(tuple(int(d) for d in r.shape), r.dtype, [v["shard"] for v in views_of])
            for r, views_of in zip(results, out_views, strict=True)
        ]
        return True, made_tensors[0] if isinstance(shapes, torch.Tensor) else tuple(made_tensors)

    def _pack_named_argument(self, value: Any, inputs: list[torch.Tensor]) -> tuple[Any] | None:
        """Write one argument in a form for the wire.

        Args:
            value: Argument.
            inputs: Collects the tensors of the workers. The wire has their position in this list.

        Returns:
            The argument in a tuple, or ``None`` if the wire has no form for it.
        """
        if value is None or isinstance(value, bool | int | float | str):
            return (value,)
        if isinstance(value, complex):
            return ({"number": _pack_number(value)},)
        if isinstance(value, torch.dtype):
            return ({"dtype": dtype_to_name(value)},)
        if isinstance(value, torch.Tensor):
            if not _is_densor(value):
                if value.ndim > 0 or value.device.type != Backend.CPU:
                    return None
                return ({"number": _pack_number(value.item()), "dtype": dtype_to_name(value.dtype)},)
            inputs.append(value)
            return ({"input": len(inputs) - 1},)
        if isinstance(value, list | tuple) and all(isinstance(v, bool | int | float) for v in value):
            return (list(value),)
        return None


__all__ = ["_AtenOpsMixin"]
