"""Worker side of the general ``ATEN`` command."""

from __future__ import annotations

from typing import Any

import torch

from ..aten_ops import ATEN_OPS, COMPLEX_ATEN_OPS
from ..enums import Backend, RpcCommand
from ..protocol import name_to_dtype
from .ops_qwen4 import _WorkerQwen4OpsMixin
from .store import TierMoveStats, _is_oom_error


def _unpack_value(value: dict[str, Any]) -> Any:
    """Read a number type, a complex number, or a tensor with one number from the wire.

    Args:
        value: Form of the controller.

    Returns:
        Argument for the operation.
    """
    number = value.get("number")
    if isinstance(number, list):
        number = complex(*number)
    if value.get("dtype") is None:
        return number
    dtype = name_to_dtype(value["dtype"])
    return dtype if number is None else torch.tensor(number, dtype=dtype)


class _WorkerAtenOpsMixin(_WorkerQwen4OpsMixin):
    """Run operations of :data:`~densor.aten_ops.ATEN_OPS` by their name."""

    def _handle_aten_cmd_locked(self, cmd: str, req: dict[str, Any], payload: Any) -> tuple[dict[str, Any], bytes] | None:
        """Run one ``ATEN`` request.

        Args:
            cmd: Name of the command.
            req: Request with the operation, its arguments, and the shard IDs.
            payload: Not used.

        Returns:
            Response, or ``None`` if the command is another one.

        Raises:
            ValueError: If the operation is not in the list, or if the number of results is wrong.
        """
        if cmd != RpcCommand.ATEN:
            return None
        name = str(req["op"])
        if name not in ATEN_OPS and name not in COMPLEX_ATEN_OPS:
            raise ValueError(f"The operation {name!r} is not in the list of the ATEN command")
        function = getattr(getattr(torch.ops.aten, name), str(req["overload"]))
        if function._schema.is_mutable:
            raise ValueError(f"The operation {name}.{req['overload']} changes its input")
        in_ids = [int(sid) for sid in req["in_ids"]]
        out_ids = [int(sid) for sid in req["out_ids"]]
        out_views: list[dict[str, Any] | None] = req["out_views"]
        protect = set(in_ids) | {sid for sid, view in zip(out_ids, out_views, strict=True) if view is not None}
        stats = TierMoveStats()
        for sid in in_ids:
            _, moved = self._ensure_in_tier0_locked(sid, protect)
            stats = stats + moved
        on_host = any(self._is_host_tier_locked(sid) for sid in in_ids)

        def _run(on_cpu: bool) -> list[torch.Tensor]:
            """Run the operation on the GPU or on the CPU of this worker."""
            tensors = []
            for sid, view in zip(in_ids, req["in_views"], strict=True):
                base = self.shards[sid]
                tensors.append(self._materialize_view(base.detach().to(Backend.CPU) if on_cpu else base, view))
            positional: list[Any] = []
            named: dict[str, Any] = {}
            for spec, value in zip(function._schema.arguments, req["args"], strict=False):
                if isinstance(value, dict):
                    value = tensors[int(value["input"])] if "input" in value else _unpack_value(value)
                if spec.kwarg_only:
                    named[spec.name] = value
                else:
                    positional.append(value)
            found = function(*positional, **named)
            return list(found) if isinstance(found, tuple | list) else [found]

        if on_host:
            results = _run(on_cpu=True)
        else:
            try:
                results, extra = self._run_with_oom_retry_locked(lambda: _run(on_cpu=False), protect=protect)
                stats = stats + extra
            except (NotImplementedError, RuntimeError, TypeError) as exc:
                # A Mac has no kernel for some operations. Then the CPU of the same worker runs it.
                if _is_oom_error(exc) and not self.store.host_tier_enabled:
                    raise
                results = _run(on_cpu=True)
                on_host = _is_oom_error(exc)
        if len(results) != len(out_ids):
            raise ValueError(f"The operation {name} gave {len(results)} results instead of {len(out_ids)}")
        for result, dtype, shape in zip(results, req["out_types"], req["out_shapes"], strict=True):
            same = len(shape) == result.ndim and all(want in (None, have) for want, have in zip(shape, result.shape, strict=True))
            if not same or result.dtype != name_to_dtype(dtype):
                raise ValueError(f"{name} gave {list(result.shape)} of {result.dtype}, but the controller expects {shape} of {dtype}")
        response: tuple[dict[str, Any], bytes] = ({}, b"")
        for at, (sid, view, result) in enumerate(zip(out_ids, out_views, results, strict=True)):
            large = view is None and self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(result))
            on_tier1 = on_host or large
            response = self._write_result_to_out_locked(
                sid,
                result.contiguous() if on_tier1 else result.contiguous().to(self._target_device(result.dtype)),
                req,
                out_view=view,
                src_sid=in_ids[0],
                protect=protect | set(out_ids),
                stats=stats if at == 0 else TierMoveStats(),
                force_tier1=on_tier1,
                count_direct_tier1=on_tier1 and view is None,
            )
        return response


__all__ = ["_WorkerAtenOpsMixin"]
