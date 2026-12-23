"""Worker side of step trace replay: stored command segments that run without the controller."""

from __future__ import annotations

import base64
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from ..enums import Backend, BinaryOp, MatmulOp, RpcCommand, UnaryOp
from ..protocol import ChangedGuardError, memory_order, name_to_dtype
from .hardware import _is_oom_error
from .matmul import matrix_product
from .metal_ops import join_tensors

if TYPE_CHECKING:
    from .rpc import DensorWorker

Load = Callable[[int], torch.Tensor]
Kernel = Callable[[Load], torch.Tensor]

_OUTPUT_KEYS: dict[RpcCommand, str] = {
    RpcCommand.UNARY: "out_id",
    RpcCommand.BINARY: "out_id",
    RpcCommand.MM: "out_id",
    RpcCommand.CAT: "out_id",
    RpcCommand.REDUCE_TO_SHARD: "out_id",
    RpcCommand.SDPA_FWD: "out_id",
    RpcCommand.COPY_VIEW: "dst_id",
}


class _NotInVramError(RuntimeError):
    """Raised when a direct kernel needs a shard that is not in Tier-0."""


def _shard_ids(value: Any) -> list[int]:
    """Collect every integer in a request that can be a shard ID.

    Args:
        value: Request or a value in it.

    Returns:
        All integers of the request. This can include numbers that are not shard IDs.
    """
    if isinstance(value, dict):
        return [sid for v in value.values() for sid in _shard_ids(v)]
    if isinstance(value, (list, tuple)):
        return [sid for v in value for sid in _shard_ids(v)]
    return [value] if isinstance(value, int) and not isinstance(value, bool) else []


def compile_kernel(worker: DensorWorker, req: dict[str, Any], fixed: Callable[[str], bool]) -> Kernel | None:
    """Build a function that computes the output of a frequent command without the shard store.

    It calls the same kernel helpers as the normal command handler.

    Args:
        worker: Worker that runs the command.
        req: Stored request. Its integers change between steps.
        fixed: Function that tells if a field of the request keeps its value in all steps.

    Returns:
        Function that takes a shard lookup and returns the output, or ``None`` when the normal
        handler must run the command.
    """
    cmd = req.get("cmd")
    if cmd not in _OUTPUT_KEYS or req.get("inplace") or req.get("tier") is not None:
        return None
    order: tuple[int, ...] | None = None
    if req.get("out_view") is not None:
        # fold_step merges such an allocation only into an elementwise command.
        if req.get("alloc_shape") is None or not fixed("out_view"):
            return None
        order = memory_order(req["out_view"], req["alloc_shape"])
        if order is None:
            return None

    def _in_memory_order(kernel: Kernel) -> Kernel:
        """Give the bytes of the output the shape of the shard, because a later command can read it without a view."""
        if order is None:
            return kernel
        out_shape = tuple(int(d) for d in req["alloc_shape"])
        return lambda load: kernel(load).contiguous().view(out_shape)

    def _operand(id_key: str, view_key: str) -> Kernel:
        """Build the lookup of one operand with its view, in the memory order of the output."""
        operand = _viewed(id_key, view_key)
        if order is None:
            return operand
        dims = order

        def _permuted(load: Load) -> torch.Tensor:
            """Reorder the dimensions. A 0-D operand has none, and the kernel for ``BINARY`` treats it specially."""
            x = operand(load)
            return x[(None,) * (len(dims) - x.ndim)].permute(dims) if x.ndim else x

        return _permuted

    def _viewed(id_key: str, view_key: str) -> Kernel:
        """Build the lookup of one operand and its view."""
        view = req.get(view_key)
        if not view or view.get("shape") is None:
            return lambda load: load(req[id_key])
        if not fixed(view_key) or view.get("dtype") is not None:
            return lambda load: worker._materialize_view(load(req[id_key]), view)
        shape = tuple(int(d) for d in view["shape"])
        offset = int(view.get("offset", 0))
        if view.get("stride") is None:
            if offset:
                return lambda load: worker._materialize_view(load(req[id_key]), view)
            return lambda load: load(req[id_key]).reshape(shape)
        stride = tuple(int(d) for d in view["stride"])

        def _strided(load: Load) -> torch.Tensor:
            """Apply the fixed view."""
            base = load(req[id_key])
            src = base if base.is_contiguous() else base.contiguous()
            return src.as_strided(shape, stride, src.storage_offset() + offset)

        return _strided

    if cmd == RpcCommand.UNARY:
        x = _operand("in_id", "in_view")
        unary_op = UnaryOp(req["op"])
        return _in_memory_order(lambda load: worker._exec_unary_op(unary_op, x(load), req))
    if cmd == RpcCommand.REDUCE_TO_SHARD:
        x = _operand("in_id", "in_view")
        return lambda load: worker._run_reduce_op(x(load), req)
    if cmd == RpcCommand.COPY_VIEW:
        x = _operand("src_id", "in_view")
        dtype = name_to_dtype(req["dtype"]) if req.get("dtype") else None

        def _copy(load: Load) -> torch.Tensor:
            """Copy a view into its own storage."""
            src = x(load)
            target = dtype if dtype is not None else src.dtype
            return worker._owned_copy(src, target, worker._target_device(target))

        return _copy
    if cmd == RpcCommand.BINARY:
        if req.get("a_id") is None or req.get("b_id") is None:
            return None
        a, b = _operand("a_id", "a_view"), _operand("b_id", "b_view")
        binary_op = BinaryOp(req["op"])

        def _binary(load: Load) -> torch.Tensor:
            """Run an elementwise kernel."""
            lhs, rhs = a(load), b(load)
            if lhs.device != rhs.device:
                raise _NotInVramError
            if worker.backend == Backend.MPS:
                # Some MPS integer kernels ignore the storage offset of a 0-D operand.
                lhs = lhs.clone() if lhs.ndim == 0 else lhs
                rhs = rhs.clone() if rhs.ndim == 0 else rhs
            return worker._exec_binary_op(binary_op, lhs, rhs, req)

        return _in_memory_order(_binary)
    if cmd == RpcCommand.MM:
        mm_op = MatmulOp(req.get("op", MatmulOp.MM))
        if req.get("b_id") is None or mm_op not in (MatmulOp.MM, MatmulOp.ADDMM):
            return None
        a, b = _operand("a_id", "a_view"), _operand("b_id", "b_view")
        if mm_op == MatmulOp.MM:
            return lambda load: matrix_product(a(load), b(load))
        if req.get("bias_id") is None:
            return None
        bias = _operand("bias_id", "bias_view")
        beta, alpha = req.get("beta", 1), req.get("alpha", 1)

        def _addmm(load: Load) -> torch.Tensor:
            """Run a matrix product with a bias."""
            lhs = a(load)
            return matrix_product(lhs, b(load), bias(load).to(dtype=lhs.dtype), beta=beta, alpha=alpha)

        return _addmm
    if cmd == RpcCommand.CAT:
        views = req.get("in_views") or [None] * len(req["in_ids"])
        if not req["in_ids"]:
            return None
        dim = int(req["dim"])
        return lambda load: join_tensors(
            [worker._materialize_view(load(sid), v) for sid, v in zip(req["in_ids"], views, strict=True)], dim
        )
    if int(req.get("mask_nbytes", 0) or 0) > 0:
        return None
    q, k, v = _operand("q_id", "q_view"), _operand("k_id", "k_view"), _operand("v_id", "v_view")
    mask = _operand("mask_id", "mask_view") if req.get("mask_id") is not None else None
    return lambda load: worker._run_sdpa_core(
        q(load),
        k(load),
        v(load),
        mask(load) if mask is not None else None,
        dropout_p=float(req.get("dropout_p", 0.0)),
        is_causal=bool(req.get("is_causal", False)),
        scale=float(req["scale"]) if req.get("scale") is not None else None,
        enable_gqa=bool(req.get("enable_gqa", False)),
        seed=req.get("seed"),
    )


@dataclass
class ReplayCommand:
    """One stored command with its step sizes and data links.

    ``fixed`` is a payload that is the same in each step, and ``guard`` is the only allowed response.
    An integer in ``changes`` grows by a constant, and an integer in ``counted`` by the sum of each
    rate times the advance of its counter.
    """

    req: dict[str, Any]
    changes: list[tuple[Any, Any, int]]
    source: tuple[str, int] | None
    keep: int | None
    send: bool
    fixed: bytes = b""
    guard: bytes | None = None
    kernel: Kernel | None = None
    temporary: bool = False
    counted: list[tuple[Any, Any, tuple[int, ...]]] = field(default_factory=list)


@dataclass
class ReplaySegment:
    """Commands that one worker runs without new data from another worker."""

    commands: list[ReplayCommand]
    step: int = 0
    last_response: tuple[dict[str, Any], bytes] | None = None


@dataclass
class ReplayTrace:
    """Trace of one step on one worker."""

    worker: DensorWorker
    segments: dict[int, ReplaySegment]
    session_id: str
    kept: dict[int, bytes] = field(default_factory=dict)

    @classmethod
    def from_payload(cls, worker: DensorWorker, payload: bytes, session_id: str) -> ReplayTrace:
        """Build a trace from the JSON payload of ``REPLAY_DEFINE``.

        Args:
            worker: Worker that runs the trace.
            payload: JSON object that maps a segment number to its command records.
            session_id: Session that owns the trace.

        Returns:
            Trace at step ``0``, which is the last recorded step.
        """
        segments: dict[int, ReplaySegment] = {}
        for key, records in json.loads(bytes(payload)).items():
            commands: list[ReplayCommand] = []
            freed = {sid for r in records if r["req"]["cmd"] == RpcCommand.FREE for sid in r["req"]["shard_ids"]}
            for rec in records:
                req: dict[str, Any] = rec["req"]
                changes: list[tuple[Any, Any, int]] = []
                counted: list[tuple[Any, Any, tuple[int, ...]]] = []
                for path, rate in rec["changes"]:
                    owner: Any = req
                    for part in path[:-1]:
                        owner = owner[part]
                    if isinstance(rate, list):
                        counted.append((owner, path[-1], tuple(int(r) for r in rate)))
                    else:
                        changes.append((owner, path[-1], int(rate)))
                source, guard = rec.get("source"), rec.get("guard")
                fixed = source is not None and source[0] == "fixed"
                moving = {str(path[0]) for path, _rate in rec["changes"]}
                plain = source is None and rec.get("keep") is None
                out_key = _OUTPUT_KEYS.get(req["cmd"])
                commands.append(
                    ReplayCommand(
                        kernel=compile_kernel(worker, req, lambda key, moving=moving: key not in moving) if plain else None,
                        # A shard with a fixed ID stays. The IDs of step 0 can be equal to it by chance.
                        temporary=out_key in moving and req[out_key] in freed,
                        req=req,
                        changes=changes,
                        counted=counted,
                        source=(str(source[0]), int(source[1])) if source is not None and not fixed else None,
                        fixed=base64.b64decode(source[1]) if fixed else b"",
                        guard=base64.b64decode(guard) if guard is not None else None,
                        keep=rec.get("keep"),
                        send=bool(rec.get("send", False)),
                    )
                )
            segments[int(key)] = ReplaySegment(commands)
        return cls(worker, segments, session_id)

    def run(
        self,
        segment_id: int,
        step: int,
        sizes: list[int],
        payload: bytes,
        *,
        advance: tuple[int, ...] = (),
        track_memory: bool = False,
    ) -> tuple[dict[str, Any], bytes]:
        """Run one segment for one step.

        A request for the last finished step returns the stored response, because the client sends a
        request again after a connection error.

        Args:
            segment_id: Segment number in the trace.
            step: Step number. It must be the next step of the segment.
            sizes: Byte size of each input in ``payload``.
            payload: Joined inputs from the controller.
            advance: Growth of each counter since the last step.
            track_memory: Whether the response has the largest number of bytes that the segment
                used in addition to the bytes at its start.

        Returns:
            Tuple of ``(response_header_dict, joined_outputs)``.

        Raises:
            ValueError: If ``step`` is not the next step.
            ChangedGuardError: If a response with a guard changed.
        """
        segment = self.segments[segment_id]
        if step == segment.step and segment.last_response is not None:
            return segment.last_response
        if step != segment.step + 1:
            raise ValueError(f"Replay segment {segment_id} is at step {segment.step} and cannot run step {step}")
        inputs: list[bytes] = []
        offset = 0
        view = memoryview(payload)
        for size in sizes:
            inputs.append(bytes(view[offset : offset + size]))
            offset += size
        started = time.perf_counter()
        # A failed segment must not run again, so the step counts from here.
        segment.step = step
        segment.last_response = None
        outputs: list[bytes] = []
        # Results that are freed in this segment stay out of the shard store.
        temporary: dict[int, torch.Tensor] = {}
        growth: dict[tuple[int, ...], int] = {}
        worker = self.worker
        store = worker.store
        tier0 = store.tier0
        start_bytes = peak_bytes = tier0.total_bytes

        def _load(sid: int) -> torch.Tensor:
            """Return a shard in Tier-0."""
            found = temporary.get(sid)
            if found is None:
                found = tier0.get(sid)
                if store.tracks_uses:
                    store.uses.note(sid)
            if found is None:
                store.ensure_in_vram(sid, protect={sid})
                found = tier0.get(sid)
                if found is None:
                    raise _NotInVramError
            return found

        def _used_bytes() -> int:
            """Return the bytes in Tier-0 and of the results that are not in the store."""
            return tier0.total_bytes + sum(worker.store.nbytes(t) for t in temporary.values())

        for command in segment.commands:
            store.uses.clock += 1
            for owner, key, delta in command.changes:
                owner[key] += delta
            for owner, key, rates in command.counted:
                if rates not in growth:
                    growth[rates] = sum(r * a for r, a in zip(rates, advance, strict=True))
                owner[key] += growth[rates]
            req = command.req
            if command.kernel is not None:
                try:
                    out = command.kernel(_load)
                except _NotInVramError:
                    pass
                except Exception as exc:
                    if not _is_oom_error(exc):
                        raise
                else:
                    out_id = req[_OUTPUT_KEYS[req["cmd"]]]
                    if command.temporary:
                        temporary[out_id] = out
                        # The result replaces a shard that an earlier command put in the store.
                        worker._remove_shard_locked(out_id)
                    else:
                        worker._store_shard_locked(out_id, out, req, protect={out_id})
                    if track_memory:
                        peak_bytes = max(peak_bytes, _used_bytes())
                    continue
            if req["cmd"] == RpcCommand.FREE:
                for sid in req["shard_ids"]:
                    if temporary.pop(sid, None) is None:
                        worker._remove_shard_locked(sid)
                continue
            if temporary:
                for sid in _shard_ids(req):
                    moved = temporary.pop(sid, None)
                    if moved is not None:
                        worker._store_shard_locked(sid, moved, {"session_id": self.session_id}, protect={sid})
            if req.get("out_view") is not None and "alloc_shape" in req:
                worker._alloc_folded_output(req)
            data = command.fixed
            if command.source is not None:
                kind, slot = command.source
                data = inputs[slot] if kind == "input" else self.kept[slot]
            _resp, raw = worker._handle_command(req, data)
            if command.guard is not None and bytes(raw) != command.guard:
                raise ChangedGuardError("A value that the step function reads changed, so the recorded operations may be wrong")
            if command.keep is not None:
                self.kept[command.keep] = bytes(raw)
            if command.send:
                outputs.append(bytes(raw))
            if track_memory:
                peak_bytes = max(peak_bytes, _used_bytes())
        if not outputs:
            worker._sync_device()
        run_ms = (time.perf_counter() - started) * 1000.0
        header: dict[str, Any] = {"ok": True, "sizes": [len(o) for o in outputs], "run_ms": run_ms}
        if track_memory:
            header["step_bytes"] = peak_bytes - start_bytes
        segment.last_response = (header, b"".join(outputs))
        return segment.last_response


__all__ = ["ReplayCommand", "ReplaySegment", "ReplayTrace"]
