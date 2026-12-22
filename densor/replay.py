"""Record a repeated step, such as one decode token, and run later steps from the workers."""

from __future__ import annotations

import gc
import itertools
import json
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any

import torch

from .client import ClusterClient, WorkerError, fold_redundant_alloc
from .enums import RpcCommand
from .logging_utils import get_logger
from .runtime import RUNTIME

logger = get_logger(__name__)

WINDOW_STEPS: int = 4
_FREE_GROUP: int = 64
_FIXED_KEYS: frozenset[str] = frozenset({"storage_id"})
_NON_SHARD_ID_KEYS: frozenset[str] = frozenset({"storage_id", "session_id", "owner_pid", "job_id", "peer_id"})


class ReplayError(RuntimeError):
    """Raised when a replayed step cannot give the result of the recorded function."""


class TraceMismatchError(ValueError):
    """Raised when recorded steps do not fit one trace."""


@dataclass
class RecordedCommand:
    """One command that the controller sent, with the data that moved."""

    worker: int
    req: dict[str, Any]
    payload: bytes = b""
    response: bytes = b""


@dataclass
class RecordedStep:
    """Commands and result of one call of the step function."""

    first_shard_id: int
    arguments: list[bytes] = field(default_factory=list)
    commands: list[RecordedCommand] = field(default_factory=list)
    result: torch.Tensor | None = None
    result_bytes: bytes = b""

    def record(
        self,
        items: list[tuple[int, dict[str, Any], bytes]],
        responses: list[tuple[dict[str, Any], bytes]] | None = None,
    ) -> None:
        """Add commands to the step.

        Args:
            items: List of ``(worker_idx, req_dict, payload_bytes)`` tuples.
            responses: Response of each item, or ``None`` for queued commands.
        """
        for pos, (worker, req, payload) in enumerate(items):
            raw = bytes(responses[pos][1]) if responses is not None else b""
            self.commands.append(RecordedCommand(worker, req, bytes(payload), raw))


@dataclass(frozen=True)
class DataSource:
    """Origin of the bytes of a payload."""

    command: int | None = None
    previous_step: bool = False
    constant: bytes = b""
    growth: tuple[int, ...] | None = None
    argument: tuple[int, int, int] | None = None

    def value(self, step: int, arguments: list[bytes]) -> bytes:
        """Return the bytes of a source that does not read a response.

        Args:
            step: Step number after the last recorded step.
            arguments: Bytes of each argument of this step.

        Returns:
            Payload bytes for ``step``.
        """
        if self.argument is not None:
            number, start, size = self.argument
            return arguments[number][start : start + size]
        if self.growth is None:
            return self.constant
        base = _as_int64(self.constant)
        return _int64_bytes([b + step * g for b, g in zip(base, self.growth, strict=True)])


@dataclass
class SegmentPlan:
    """Commands of one worker that need no new data from another worker."""

    worker: int
    level: int
    records: list[dict[str, Any]] = field(default_factory=list)
    inputs: list[DataSource] = field(default_factory=list)
    outputs: list[int] = field(default_factory=list)


@dataclass
class StepTrace:
    """Trace of one step for all workers."""

    segments: list[SegmentPlan]
    result: int
    guards: dict[int, bytes]
    last_responses: dict[int, bytes]
    shards_per_step: int


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    """Return the raw bytes of a CPU tensor.

    Args:
        tensor: Tensor of any type.

    Returns:
        Bytes in row order.
    """
    return tensor.contiguous().view(-1).view(torch.uint8).numpy().tobytes()


def _as_int64(raw: bytes) -> list[int]:
    """Decode little-endian ``int64`` values.

    Args:
        raw: Bytes with a length that is a multiple of eight.

    Returns:
        Decoded integers.
    """
    return [int.from_bytes(raw[i : i + 8], "little", signed=True) for i in range(0, len(raw), 8)]


def _int64_bytes(values: list[int]) -> bytes:
    """Encode integers as little-endian ``int64`` values.

    Args:
        values: Integers to encode.

    Returns:
        Encoded bytes.
    """
    return b"".join(v.to_bytes(8, "little", signed=True) for v in values)


def _shard_refs(value: Any, key: str = "") -> Iterator[int]:
    """Yield every shard ID in a request.

    Args:
        value: Request or a value in it.
        key: Name of the field that holds ``value``.

    Yields:
        Shard IDs of inputs, outputs, and freed shards.
    """
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _shard_refs(v, str(k))
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _shard_refs(v, key)
    elif isinstance(value, int) and key.endswith(("id", "ids")) and key not in _NON_SHARD_ID_KEYS:
        yield value


def fold_step(commands: list[RecordedCommand]) -> list[RecordedCommand]:
    """Shorten the commands of a step without changing their results.

    An ``ALLOC_EMPTY`` merges into the later command that replaces the shard. ``FREE`` commands are
    collected into groups.

    Args:
        commands: Recorded commands in order.

    Returns:
        New command list in a valid order.
    """
    out: list[RecordedCommand] = []
    allocs: dict[tuple[int, int], RecordedCommand] = {}
    frees: dict[int, list[int]] = {}

    def _flush_frees(worker: int) -> None:
        """Add the collected ``FREE`` of one worker."""
        ids = frees.pop(worker, [])
        if ids:
            out.append(RecordedCommand(worker, {"cmd": RpcCommand.FREE, "shard_ids": ids}))

    for c in commands:
        cmd = c.req["cmd"]
        if cmd == RpcCommand.FREE and c.req.get("shard_ids") and not c.req.get("empty_cache"):
            for sid in c.req["shard_ids"]:
                # A shard that no command used needs no allocation and no free.
                if allocs.pop((c.worker, sid), None) is None:
                    frees.setdefault(c.worker, []).append(sid)
            if len(frees.get(c.worker, ())) >= _FREE_GROUP:
                _flush_frees(c.worker)
            continue
        if cmd == RpcCommand.ALLOC_EMPTY:
            allocs[(c.worker, int(c.req["shard_id"]))] = c
            continue
        req = c.req
        for sid in dict.fromkeys(_shard_refs(c.req)):
            alloc = allocs.pop((c.worker, sid), None)
            if alloc is None:
                continue
            folded = fold_redundant_alloc(alloc.req, req)
            if folded is None:
                out.append(alloc)
            else:
                req = folded
        out.append(RecordedCommand(c.worker, req, c.payload, c.response))
    out.extend(allocs.values())
    for worker in list(frees):
        _flush_frees(worker)
    return out


def _fit_value(values: list[Any], path: tuple[Any, ...], stride: int, changes: list[tuple[tuple[Any, ...], int]]) -> None:
    """Find how one request value changes between steps.

    Args:
        values: Value in each recorded step.
        path: Position of the value in the request.
        stride: Number of shard IDs that one step uses.
        changes: List that receives ``(path, step_size)`` for each changing integer.

    Raises:
        TraceMismatchError: If the values do not fit.
    """
    first = values[0]
    if any(type(v) is not type(first) for v in values):
        raise TraceMismatchError(f"field {path} changes its type")
    if isinstance(first, dict):
        if any(v.keys() != first.keys() for v in values):
            raise TraceMismatchError(f"field {path} changes its keys")
        for key in first:
            if key not in _FIXED_KEYS:
                _fit_value([v[key] for v in values], (*path, key), stride, changes)
    elif isinstance(first, (list, tuple)):
        if any(len(v) != len(first) for v in values):
            raise TraceMismatchError(f"field {path} changes its length")
        for pos in range(len(first)):
            _fit_value([v[pos] for v in values], (*path, pos), stride, changes)
    elif isinstance(first, int) and not isinstance(first, bool):
        delta = values[1] - first
        if any(b - a != delta for a, b in itertools.pairwise(values)):
            raise TraceMismatchError(f"field {path} does not grow by a constant")
        name = next((str(p) for p in reversed(path) if isinstance(p, str)), "")
        if delta and name.endswith(("id", "ids")) and delta != stride:
            raise TraceMismatchError(f"shard ID {path} grows by {delta} and not by {stride}")
        if delta:
            changes.append((path, delta))
    elif any(v != first for v in values):
        raise TraceMismatchError(f"field {path} changes")


def _drop_repeated_reads(rows: list[list[RecordedCommand]]) -> list[list[RecordedCommand]]:
    """Remove each ``GET`` that reads a shard which the step before already read.

    For example, the step reads the new token to return it, and the next step reads it again to look
    up its embedding.

    Args:
        rows: Commands of each recorded step. All steps have the same length.

    Returns:
        Steps without the repeated reads. A payload that came from such a read has the same bytes as
        the response of the step before, so :func:`_find_source` links it to that response.
    """
    count = len(rows)
    reads = [pos for pos, c in enumerate(rows[-1]) if c.req["cmd"] == RpcCommand.GET]
    repeated: dict[int, int] = {}
    for pos in reads:
        for first in reads:
            pairs = [(rows[s][pos], rows[s - 1][first]) for s in range(1, count)]
            if first not in repeated and all(
                a.worker == b.worker and a.req == b.req and a.response == b.response for a, b in pairs
            ):
                repeated[pos] = first
                break
    # A shard that never changes can match itself, and one read must stay.
    repeated = {pos: first for pos, first in repeated.items() if pos != first and first not in repeated}
    kept = [pos for pos in range(len(rows[-1])) if pos not in repeated]
    return [[r[pos] for pos in kept] for r in rows]


def _find_fixed_rule(values: list[bytes]) -> DataSource | None:
    """Find a constant or a linear ``int64`` rule for a payload.

    Args:
        values: Payload in each recorded step.

    Returns:
        Source without a response, or ``None``.
    """
    if all(v == values[0] for v in values):
        return DataSource(constant=values[0])
    if all(len(v) == len(values[0]) and len(v) % 8 == 0 for v in values):
        rows = [_as_int64(v) for v in values]
        growth = tuple(b - a for a, b in zip(rows[0], rows[1], strict=True))
        if all(tuple(y - x for x, y in zip(a, b, strict=True)) == growth for a, b in itertools.pairwise(rows)):
            return DataSource(constant=values[-1], growth=growth)
    return None


def _find_argument(arguments: list[list[bytes]], values: list[bytes]) -> DataSource | None:
    """Find the argument of the step function that holds a payload.

    Args:
        arguments: Bytes of each argument in each recorded step.
        values: Payload in each recorded step.

    Returns:
        Source in an argument, or ``None``.

    Raises:
        TraceMismatchError: If more than one source fits.
    """
    size = len(values[0])
    if size == 0 or any(len(v) != size for v in values):
        return None
    found: list[tuple[int, int, int]] = []
    for number, whole in enumerate(arguments[0]):
        starts = [0] if size == len(whole) else range(0, len(whole) - size + 1, min(size, 8))
        for start in starts:
            if all(args[number][start : start + size] == v for args, v in zip(arguments, values, strict=True)):
                found.append((number, start, size))
    if not found:
        return None
    if len(found) > 1 or _find_fixed_rule(values) is not None:
        raise TraceMismatchError("a payload fits an argument and also another source")
    return DataSource(argument=found[0])


def _find_source(
    steps: list[list[RecordedCommand]], values: list[bytes], limit: int, arguments: list[list[bytes]]
) -> DataSource:
    """Find where the bytes of a payload come from.

    Args:
        steps: Commands of each recorded step.
        values: Payload in each recorded step.
        limit: Only responses before this command of the same step can be a source.
        arguments: Bytes of each argument in each recorded step.

    Returns:
        Source of the payload.

    Raises:
        TraceMismatchError: If no rule explains the payload, or if the source is not certain.
    """
    count = len(steps)
    for pos in range(limit - 1, -1, -1):
        if steps[-1][pos].response and all(steps[s][pos].response == values[s] for s in range(count)):
            return DataSource(command=pos)
    source = _find_argument(arguments, values)
    if source is not None:
        return source
    for pos in range(len(steps[0]) - 1, -1, -1):
        if steps[-1][pos].response and all(steps[s - 1][pos].response == values[s] for s in range(1, count)):
            return DataSource(command=pos, previous_step=True)
    source = _find_fixed_rule(values)
    if source is not None:
        return source
    raise TraceMismatchError(f"the payload of command {limit} has no known source")


def build_trace(steps: list[RecordedStep]) -> StepTrace:
    """Build one trace from neighbouring recorded steps.

    Args:
        steps: At least three recorded steps in order.

    Returns:
        Trace that gives the last step as step ``0``.

    Raises:
        TraceMismatchError: If the steps do not fit one trace.
    """
    stride = steps[1].first_shard_id - steps[0].first_shard_id
    if any(b.first_shard_id - a.first_shard_id != stride for a, b in itertools.pairwise(steps)):
        raise TraceMismatchError("the steps use different numbers of shards")
    arguments = [s.arguments for s in steps]
    if any([len(a) for a in args] != [len(a) for a in arguments[0]] for args in arguments):
        raise TraceMismatchError("the arguments of the step function change their size")
    rows = [fold_step(s.commands) for s in steps]
    last = rows[-1]
    if any(len(r) != len(last) for r in rows):
        raise TraceMismatchError(f"the steps have different lengths: {[len(r) for r in rows]}")
    rows = _drop_repeated_reads(rows)
    last = rows[-1]
    changes: list[list[tuple[tuple[Any, ...], int]]] = []
    sources: dict[int, DataSource] = {}
    for pos in range(len(last)):
        if any(r[pos].worker != last[pos].worker for r in rows):
            raise TraceMismatchError(f"command {pos} changes its worker")
        found: list[tuple[tuple[Any, ...], int]] = []
        _fit_value([r[pos].req for r in rows], (), stride, found)
        changes.append(found)
        if any(r[pos].payload for r in rows):
            sources[pos] = _find_source(rows, [r[pos].payload for r in rows], pos, arguments)
    result = _find_source(rows, [s.result_bytes for s in steps], len(last), arguments)
    if result.command is None or result.previous_step:
        raise TraceMismatchError("the result of the step does not come from a worker response")

    used = {s.command for s in sources.values() if s.command is not None} | {result.command}
    guards: dict[int, bytes] = {}
    for pos, c in enumerate(last):
        if c.response and pos not in used:
            if any(r[pos].response != c.response for r in rows):
                raise TraceMismatchError(f"Python reads a changing value of command {pos} ({c.req['cmd']})")
            guards[pos] = c.response

    levels: dict[int, int] = {}
    current: dict[int, int] = {}
    for pos, c in enumerate(last):
        level = current.get(c.worker, 0)
        src = sources.get(pos)
        if src is not None and src.command is not None and not src.previous_step:
            level = max(level, levels[src.command] + (last[src.command].worker != c.worker))
        levels[pos] = current[c.worker] = level
    sent = {result.command, *guards}
    for pos, src in sources.items():
        if src.command is not None and (src.previous_step or last[src.command].worker != last[pos].worker):
            sent.add(src.command)
    plans: dict[tuple[int, int], SegmentPlan] = {}
    for pos, c in enumerate(last):
        key = (levels[pos], c.worker)
        plan = plans.setdefault(key, SegmentPlan(worker=c.worker, level=key[0]))
        record: dict[str, Any] = {"req": c.req, "changes": changes[pos]}
        src = sources.get(pos)
        if src is not None:
            if src.command is not None and not src.previous_step and last[src.command].worker == c.worker:
                record["source"] = ("kept", src.command)
            else:
                record["source"] = ("input", len(plan.inputs))
                plan.inputs.append(src)
        if c.response:
            record["keep"] = pos
        if pos in sent:
            record["send"] = True
            plan.outputs.append(pos)
        plan.records.append(record)
    return StepTrace(
        segments=[plans[key] for key in sorted(plans)],
        result=result.command,
        guards=guards,
        last_responses={pos: last[pos].response for pos in sent},
        shards_per_step=stride,
    )


class StepReplay:
    """Callable that records a repeated step and then runs it from the workers.

    ``step_fn`` runs one step and returns a CPU tensor that was read from a densor tensor. It must do
    the same operations each time. Objects that it holds, such as a key-value cache, must not be used
    after replay starts.

    ``step_fn`` can take CPU tensors, for example the next token. They must keep their shape and type.
    """

    def __init__(self, step_fn: Callable[..., torch.Tensor], *, max_record: int = 12, max_steps: int = 1 << 20) -> None:
        """Create the replay without running a step.

        Args:
            step_fn: Function that runs one step.
            max_record: Number of recorded steps without a trace after which recording stops.
            max_steps: Number of steps for which shard IDs are reserved.
        """
        self.step_fn: Callable[..., torch.Tensor] = step_fn
        self.max_record: int = max(WINDOW_STEPS, int(max_record))
        self.max_steps: int = max(1, int(max_steps))
        self.reason: str | None = None
        self._recorded: int = 0
        self._window: list[RecordedStep] = []
        self._trace: StepTrace | None = None
        self._trace_id: str = uuid.uuid4().hex
        self._step: int = 0
        self._responses: dict[int, bytes] = {}
        self._result: torch.Tensor | None = None
        self._argument_types: list[tuple[torch.dtype, torch.Size]] = []
        self._shard_range: tuple[int, int] = (0, 0)
        self._closed: bool = False

    @property
    def replaying(self) -> bool:
        """Return whether the next call runs from the workers.

        Returns:
            ``True`` after the recorded steps fit a trace.
        """
        return self._trace is not None

    def __enter__(self) -> StepReplay:
        """Enter a context that closes the replay at its end.

        Returns:
            This object.
        """
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        """Close the replay.

        Args:
            exc_type: Type of a raised exception.
            exc: Raised exception.
            tb: Traceback of the exception.
        """
        self.close()

    def __call__(self, *args: torch.Tensor) -> torch.Tensor:
        """Run the next step.

        Args:
            *args: CPU tensors for ``step_fn``.

        Returns:
            Result of the step as a CPU tensor.

        Raises:
            ReplayError: If the replay is closed or a replayed step failed.
            ValueError: If an argument is not on the CPU, or changes its shape or type during replay.
        """
        if self._closed:
            raise ReplayError("This StepReplay is closed")
        if any(a.device.type != "cpu" for a in args):
            raise ValueError("The arguments of a StepReplay must be CPU tensors")
        if self._trace is not None:
            if [(a.dtype, a.shape) for a in args] != self._argument_types:
                raise ValueError(f"The recorded steps have the arguments {self._argument_types}")
            return self._replay_step(self._trace, [_tensor_bytes(a) for a in args])
        if self._recorded >= self.max_record:
            return self.step_fn(*args)
        return self._record_step(args)

    def _record_step(self, args: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Run ``step_fn``, record its commands, and start replay when the last steps fit.

        Args:
            args: CPU tensors for ``step_fn``.

        Returns:
            Result of ``step_fn``.
        """
        cluster = RUNTIME._get_cluster()
        RUNTIME.sweep_freed()
        step = RecordedStep(next(RUNTIME._shard_counter), [_tensor_bytes(a) for a in args])
        self._argument_types = [(a.dtype, a.shape) for a in args]
        collect = gc.isenabled()
        gc.disable()
        cluster.recorder = step
        try:
            result = self.step_fn(*args)
            RUNTIME.sweep_freed()
        finally:
            cluster.recorder = None
            if collect:
                gc.enable()
        self._recorded += 1
        step.result = result.detach().clone()
        step.result_bytes = _tensor_bytes(step.result)
        self._window = [*self._window[-(WINDOW_STEPS - 1) :], step]
        if len(self._window) == WINDOW_STEPS:
            try:
                self._start(cluster, build_trace(self._window))
            except (TraceMismatchError, WorkerError) as exc:
                self.reason = str(exc)
                logger.debug("Recorded steps do not start a replay: %s", exc)
        if self._recorded >= self.max_record and self._trace is None:
            self._window = []
            logger.warning("StepReplay runs each step from Python: %s", self.reason)
        return result

    def _start(self, cluster: ClusterClient, trace: StepTrace) -> None:
        """Send a trace to the workers and reserve its shard IDs.

        Args:
            cluster: Active cluster client.
            trace: Trace of the recorded steps.

        Raises:
            TraceMismatchError: If other tensors were created after the last recorded step.
        """
        last = self._window[-1]
        first = last.first_shard_id + trace.shards_per_step
        if next(RUNTIME._shard_counter) != first:
            raise TraceMismatchError("other tensors were created between the steps")
        end = first + trace.shards_per_step * self.max_steps + 1
        RUNTIME._shard_counter = itertools.count(end)
        self._shard_range = (first, end)
        by_worker: dict[int, dict[int, list[dict[str, Any]]]] = {}
        for number, plan in enumerate(trace.segments):
            by_worker.setdefault(plan.worker, {})[number] = plan.records
        define = {"cmd": RpcCommand.REPLAY_DEFINE, "trace_id": self._trace_id, "session_id": RUNTIME.session_id}
        cluster.call_rpc([(w, dict(define), json.dumps(segs).encode()) for w, segs in by_worker.items()])
        self._result = last.result
        self._responses = dict(trace.last_responses)
        self._trace = trace
        self.reason = None

    def _replay_step(self, trace: StepTrace, arguments: list[bytes]) -> torch.Tensor:
        """Run one step from the workers.

        Args:
            trace: Active trace.
            arguments: Bytes of each argument of this step.

        Returns:
            Result of the step.

        Raises:
            ReplayError: If a worker fails, a guard changes, or the reserved shard IDs are used up.
        """
        if self._step >= self.max_steps:
            raise ReplayError(f"StepReplay reached max_steps={self.max_steps}")
        cluster = RUNTIME._get_cluster()
        self._step += 1
        now: dict[int, bytes] = {}
        try:
            for _level, group in itertools.groupby(enumerate(trace.segments), key=lambda item: item[1].level):
                plans = list(group)
                items: list[tuple[int, dict[str, Any], bytes]] = []
                for number, plan in plans:
                    data = [
                        src.value(self._step, arguments)
                        if src.command is None
                        else (self._responses if src.previous_step else now)[src.command]
                        for src in plan.inputs
                    ]
                    req = {
                        "cmd": RpcCommand.REPLAY_RUN,
                        "trace_id": self._trace_id,
                        "segment": number,
                        "step": self._step,
                        "sizes": [len(d) for d in data],
                    }
                    items.append((plan.worker, req, b"".join(data)))
                responses = cluster.call_rpc(items, op_name="densor::replay_step")
                for (_number, plan), (resp, raw) in zip(plans, responses, strict=True):
                    offset = 0
                    for pos, size in zip(plan.outputs, resp["sizes"], strict=True):
                        now[pos] = bytes(raw[offset : offset + size])
                        offset += size
            for pos, expected in trace.guards.items():
                if now[pos] != expected:
                    raise ReplayError("A value that the step function reads changed, so the recorded operations may be wrong")
        except Exception as exc:
            self.close()
            if isinstance(exc, ReplayError):
                raise
            raise ReplayError(f"Replay step {self._step} failed: {exc}") from exc
        self._responses = now
        assert self._result is not None
        return torch.frombuffer(bytearray(now[trace.result]), dtype=self._result.dtype).view(self._result.shape)

    def close(self) -> None:
        """Remove the trace and free the shards that replay created. This can run more than once."""
        if self._closed:
            return
        self._closed = True
        trace, self._trace, self._window = self._trace, None, []
        cluster = RUNTIME._cluster
        if trace is None or cluster is None:
            return
        req = {"cmd": RpcCommand.REPLAY_DROP, "trace_id": self._trace_id, "shard_range": list(self._shard_range)}
        for worker in sorted({plan.worker for plan in trace.segments}):
            try:
                cluster.call_rpc([(worker, dict(req), b"")], op_name="densor::replay_drop")
            except Exception as exc:
                logger.warning("Could not free the replay shards on worker %d: %s", worker, exc)


__all__ = ["ReplayError", "StepReplay", "TraceMismatchError", "build_trace", "fold_step"]
