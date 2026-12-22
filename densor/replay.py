"""Record a repeated step, such as one decode token, and run later steps from the workers."""

from __future__ import annotations

import base64
import gc
import itertools
import json
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any

import torch

from .client import ClusterClient, WorkerError, fold_redundant_alloc
from .enums import RpcCommand
from .logging_utils import get_logger
from .protocol import dtype_to_name, pack_tensor
from .runtime import RUNTIME

logger = get_logger(__name__)

WINDOW_STEPS: int = 4
_FREE_GROUP: int = 64
_FREE_DELAY: int = 16
_FIXED_KEYS: frozenset[str] = frozenset({"storage_id"})
_NON_SHARD_ID_KEYS: frozenset[str] = frozenset({"storage_id", "session_id", "owner_pid", "job_id", "peer_id"})
# A command only reads the shards in these fields. It can write to the shard in each other ID field.
_INPUT_KEYS: frozenset[str] = frozenset(
    {"a_id", "b_id", "bias_id", "in_id", "in_ids", "index_id", "k_id", "mask_id", "q_id", "src_id", "weight_id"}
)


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


@dataclass(frozen=True)
class StepArgument:
    """Values of one argument of the step function."""

    dtype: str
    item_size: int
    data: bytes

    @classmethod
    def from_tensor(cls, tensor: torch.Tensor) -> StepArgument:
        """Copy the values of a CPU tensor.

        Args:
            tensor: Argument of the step function.

        Returns:
            Values in row order.
        """
        return cls(dtype_to_name(tensor.dtype), tensor.element_size(), pack_tensor(tensor))


@dataclass
class RecordedStep:
    """Commands and result of one call of the step function."""

    first_shard_id: int
    arguments: list[StepArgument] = field(default_factory=list)
    commands: list[RecordedCommand] = field(default_factory=list)
    result: torch.Tensor | None = None
    result_bytes: bytes = b""
    thread_id: int = field(default_factory=threading.get_ident)
    data_dependent_ops: list[str] = field(default_factory=list)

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
    """Origin of the bytes of a payload.

    ``equal`` has the responses that have the same bytes as a constant payload.
    """

    command: int | None = None
    previous_step: bool = False
    constant: bytes = b""
    growth: tuple[int, ...] | None = None
    argument: tuple[int, int, int] | None = None
    equal: tuple[int, ...] = ()

    @property
    def fixed(self) -> bool:
        """Return whether the bytes are the same in each step.

        Returns:
            ``True`` for a constant.
        """
        return self.command is None and self.argument is None and self.growth is None

    def value(self, step: int, arguments: list[bytes]) -> bytes:
        """Return the bytes of an argument or of values that grow.

        Args:
            step: Step number after the last recorded step.
            arguments: Bytes of each argument of this step.

        Returns:
            Payload bytes for ``step``.
        """
        if self.argument is not None:
            number, start, size = self.argument
            return arguments[number][start : start + size]
        assert self.growth is not None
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
    argument_guards: list[tuple[int, int, bytes]]
    last_responses: dict[int, bytes]
    shards_per_step: int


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


def _shard_refs(value: Any, key: str = "") -> Iterator[tuple[str, int]]:
    """Yield every shard ID in a request with the name of its field.

    Args:
        value: Request or a value in it.
        key: Name of the field that holds ``value``.

    Yields:
        Field names and shard IDs of inputs, outputs, and freed shards.
    """
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _shard_refs(v, str(k))
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _shard_refs(v, key)
    elif isinstance(value, int) and key.endswith(("id", "ids")) and key not in _NON_SHARD_ID_KEYS:
        yield key, value


def fold_step(commands: list[RecordedCommand]) -> list[RecordedCommand]:
    """Shorten the commands of a step without changing their results.

    An ``ALLOC_EMPTY`` merges into the later command that replaces the shard. ``FREE`` commands are
    collected into groups. A group ends after a fixed number of shards or of other commands, so the
    memory that waits does not grow with the length of the step.

    Args:
        commands: Recorded commands in order.

    Returns:
        New command list in a valid order.
    """
    out: list[RecordedCommand] = []
    allocs: dict[tuple[int, int], RecordedCommand] = {}
    frees: dict[int, list[int]] = {}
    waiting: dict[int, int] = {}

    def _flush_frees(worker: int) -> None:
        """Add the collected ``FREE`` of one worker."""
        ids = frees.pop(worker, [])
        waiting.pop(worker, None)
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
        for sid in dict.fromkeys(ref for _, ref in _shard_refs(c.req)):
            alloc = allocs.pop((c.worker, sid), None)
            if alloc is None:
                continue
            folded = fold_redundant_alloc(alloc.req, req)
            if folded is None:
                out.append(alloc)
            else:
                req = folded
        out.append(RecordedCommand(c.worker, req, c.payload, c.response))
        if c.worker in frees:
            waiting[c.worker] = waiting.get(c.worker, 0) + 1
            if waiting[c.worker] >= _FREE_DELAY:
                _flush_frees(c.worker)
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


def _payload_dtype(req: dict[str, Any]) -> str | None:
    """Return the type of the values in the payload of a command.

    Args:
        req: Command header.

    Returns:
        Wire name of the type for an uploaded tensor and for the indices of a lookup, else ``None``.
    """
    name = req.get("dtype") if req["cmd"] == RpcCommand.PUT else req.get("index_dtype")
    return str(name) if name is not None else None


def _find_growth(values: list[bytes]) -> DataSource | None:
    """Find a rule for ``int64`` values that grow by a constant.

    Args:
        values: Payload in each recorded step.

    Returns:
        Source without a response, or ``None``.
    """
    if any(len(v) != len(values[0]) or len(v) % 8 for v in values):
        return None
    rows = [_as_int64(v) for v in values]
    growth = tuple(b - a for a, b in zip(rows[0], rows[1], strict=True))
    if any(tuple(y - x for x, y in zip(a, b, strict=True)) != growth for a, b in itertools.pairwise(rows)):
        return None
    return DataSource(constant=values[-1], growth=growth)


def _find_argument(arguments: list[list[StepArgument]], values: list[bytes], dtype: str | None) -> DataSource | None:
    """Find the argument of the step function that holds a payload.

    Args:
        arguments: Arguments of each recorded step.
        values: Payload in each recorded step.
        dtype: Type of the payload. Only an argument of the same type can be the source.

    Returns:
        Source in an argument, or ``None``.

    Raises:
        TraceMismatchError: If more than one part of the arguments fits.
    """
    size = len(values[0])
    if size == 0 or any(len(v) != size for v in values):
        return None
    found: list[tuple[int, int, int]] = []
    for number, arg in enumerate(arguments[0]):
        if arg.dtype != dtype:
            continue
        for start in range(0, len(arg.data) - size + 1, arg.item_size):
            if all(args[number].data[start : start + size] == v for args, v in zip(arguments, values, strict=True)):
                found.append((number, start, size))
    if len(found) > 1:
        raise TraceMismatchError("a payload fits more than one part of the arguments")
    return DataSource(argument=found[0]) if found else None


def _find_source(
    steps: list[list[RecordedCommand]],
    values: list[bytes],
    limit: int,
    arguments: list[list[StepArgument]],
    echoes: dict[int, tuple[int, int, int]],
    stateful: set[int],
) -> DataSource:
    """Find where the bytes of a payload come from.

    Args:
        steps: Commands of each recorded step.
        values: Payload in each recorded step.
        limit: Position of the command. Only earlier responses of the same step can be a source.
        arguments: Arguments of each recorded step.
        echoes: Commands before ``limit`` that read back an uploaded argument.
        stateful: Commands before ``limit`` that use an argument or data from the step before.

    Returns:
        Source of the payload.

    Raises:
        TraceMismatchError: If no rule explains the payload, or if more than one rule does.
    """
    count = len(steps)
    dtype = _payload_dtype(steps[-1][limit].req)
    constant = all(v == values[0] for v in values)
    growing = _find_growth(values) if dtype == "int64" else None
    same = [pos for pos in range(limit) if steps[-1][pos].response and all(steps[s][pos].response == values[s] for s in range(count))]
    before = [
        pos
        for pos in range(len(steps[0]))
        if steps[-1][pos].response and all(steps[s - 1][pos].response == values[s] for s in range(1, count))
    ]
    argument = _find_argument(arguments, values, dtype)
    if argument is not None:
        # A response of the step before can be equal, because callers often pass the last result back.
        if constant or growing is not None or any(echoes.get(pos) != argument.argument for pos in same):
            raise TraceMismatchError(f"the payload of command {limit} fits an argument and also another source")
        return DataSource(command=same[-1]) if same else argument
    if constant and same and stateful.isdisjoint(same):
        # The caller must check these responses, because each of them can be the real source.
        return DataSource(constant=values[0], equal=tuple(same))
    if constant and (same or before):
        raise TraceMismatchError(f"the payload of command {limit} is a constant and also equal to a response")
    if same:
        return DataSource(command=same[-1])
    if before:
        return DataSource(command=before[-1], previous_step=True)
    if constant:
        return DataSource(constant=values[0])
    if growing is not None:
        return growing
    raise TraceMismatchError(f"the payload of command {limit} has no known source")


def _guard_arguments(arguments: list[list[StepArgument]], sources: Iterable[DataSource]) -> list[tuple[int, int, bytes]]:
    """Find the parts of the arguments that no payload carries to a worker.

    Python can use such a part, for example as a number in a request. Replay cannot follow a change
    of it, so it must keep its value.

    Args:
        arguments: Arguments of each recorded step.
        sources: Sources of all payloads.

    Returns:
        Tuples of argument number, start, and expected bytes.

    Raises:
        TraceMismatchError: If such a part changed in the recorded steps.
    """
    used = [s.argument for s in sources if s.argument is not None]
    guards: list[tuple[int, int, bytes]] = []
    for number, arg in enumerate(arguments[-1]):
        start = 0
        for first, last in [*sorted((b, b + n) for a, b, n in used if a == number), (len(arg.data), len(arg.data))]:
            if first > start:
                expected = arg.data[start:first]
                if any(args[number].data[start:first] != expected for args in arguments):
                    raise TraceMismatchError(f"argument {number} changes, but it is not uploaded as it is")
                guards.append((number, start, expected))
            start = max(start, last)
    return guards


def _find_result(steps: list[list[RecordedCommand]], values: list[bytes]) -> int:
    """Find the response that the step function returned.

    Args:
        steps: Commands of each recorded step.
        values: Result of each recorded step.

    Returns:
        Position of the command.

    Raises:
        TraceMismatchError: If no response fits, or if two different reads fit.
    """
    found = [
        pos
        for pos in range(len(steps[-1]))
        if steps[-1][pos].response and all(row[pos].response == v for row, v in zip(steps, values, strict=True))
    ]
    if not found:
        raise TraceMismatchError("the result of the step does not come from a worker response")
    if any((steps[-1][pos].worker, steps[-1][pos].req) != (steps[-1][found[0]].worker, steps[-1][found[0]].req) for pos in found):
        raise TraceMismatchError("two different reads are equal to the result of the step")
    return found[-1]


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
    if any([(a.dtype, len(a.data)) for a in args] != [(a.dtype, len(a.data)) for a in arguments[0]] for args in arguments):
        raise TraceMismatchError("the arguments of the step function change their size or type")
    rows = [fold_step(s.commands) for s in steps]
    last = rows[-1]
    if any(len(r) != len(last) for r in rows):
        raise TraceMismatchError(f"the steps have different lengths: {[len(r) for r in rows]}")
    rows = _drop_repeated_reads(rows)
    last = rows[-1]
    changes: list[list[tuple[tuple[Any, ...], int]]] = []
    for pos in range(len(last)):
        if any(r[pos].worker != last[pos].worker for r in rows):
            raise TraceMismatchError(f"command {pos} changes its worker")
        found: list[tuple[tuple[Any, ...], int]] = []
        _fit_value([r[pos].req for r in rows], (), stride, found)
        changes.append(found)
    sources: dict[int, DataSource] = {}
    uploaded: dict[tuple[int, Any], tuple[int, int, int]] = {}
    echoes: dict[int, tuple[int, int, int]] = {}
    refs = [list(zip(_shard_refs(a.req), _shard_refs(b.req), strict=True)) for a, b in zip(rows[0], last, strict=True)]
    # Shards that depend on an argument or on data from the step before. An older shard that each step writes is one of them.
    state = {
        (c.worker, new)
        for c, pairs in zip(last, refs, strict=True)
        for (key, old), (_, new) in pairs
        if old == new and key not in _INPUT_KEYS and c.req["cmd"] != RpcCommand.GET
    }
    stateful: set[int] = set()
    for pos in range(len(last)):
        if any(r[pos].payload for r in rows):
            sources[pos] = _find_source(rows, [r[pos].payload for r in rows], pos, arguments, echoes, stateful)
        src, worker = sources.get(pos), last[pos].worker
        reads_state = any((worker, new) in state or old != new < steps[-1].first_shard_id for (_, old), (_, new) in refs[pos])
        if reads_state or (src is not None and (src.argument is not None or src.previous_step or src.command in stateful)):
            stateful.add(pos)
            state.update((worker, new) for _, (key, new) in refs[pos] if key not in _INPUT_KEYS)
        shard = (last[pos].worker, last[pos].req.get("shard_id"))
        if last[pos].req["cmd"] == RpcCommand.GET:
            if shard in uploaded:
                echoes[pos] = uploaded[shard]
            continue
        for key in ("shard_id", "out_id", "dst_id"):
            uploaded.pop((last[pos].worker, last[pos].req.get(key)), None)
        part = src.argument if src is not None else None
        if last[pos].req["cmd"] == RpcCommand.PUT and part is not None:
            uploaded[shard] = part
    result = _find_result(rows, [s.result_bytes for s in steps])

    used = {s.command for s in sources.values() if s.command is not None} | {result}
    for pos, src in sources.items():
        if used.intersection(src.equal):
            raise TraceMismatchError(f"the payload of command {pos} is a constant and also equal to a result that can change")
    guards: dict[int, bytes] = {}
    for pos, c in enumerate(last):
        if c.response and pos not in used:
            if any(r[pos].response != c.response for r in rows):
                raise TraceMismatchError(f"Python reads a changing value of command {pos} ({c.req['cmd']})")
            if pos in sources and not sources[pos].fixed:
                # The response is the same only by chance, for example for tokens that another worker looks up.
                raise TraceMismatchError(f"Python reads a value of command {pos} that depends on a changing payload")
            guards[pos] = c.response

    levels: dict[int, int] = {}
    current: dict[int, int] = {}
    for pos, c in enumerate(last):
        level = current.get(c.worker, 0)
        src = sources.get(pos)
        if src is not None and src.command is not None and not src.previous_step:
            level = max(level, levels[src.command] + (last[src.command].worker != c.worker))
        levels[pos] = current[c.worker] = level
    sent = {result}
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
            if src.fixed:
                record["source"] = ("fixed", base64.b64encode(src.constant).decode())
            elif src.command is not None and not src.previous_step and last[src.command].worker == c.worker:
                record["source"] = ("kept", src.command)
            else:
                record["source"] = ("input", len(plan.inputs))
                plan.inputs.append(src)
        if c.response:
            record["keep"] = pos
        if pos in guards:
            record["guard"] = base64.b64encode(guards[pos]).decode()
        if pos in sent:
            record["send"] = True
            plan.outputs.append(pos)
        plan.records.append(record)
    return StepTrace(
        segments=[plans[key] for key in sorted(plans)],
        result=result,
        argument_guards=_guard_arguments(arguments, sources.values()),
        last_responses={pos: last[pos].response for pos in sent},
        shards_per_step=stride,
    )


class StepReplay:
    """Callable that records a repeated step and then runs it from the workers.

    ``step_fn`` runs one step and returns a CPU tensor that was read from a densor tensor. It must do
    the same operations each time. Objects that it holds, such as a key-value cache, must not be used
    after replay starts.

    ``step_fn`` can take CPU tensors, for example the next token. They must keep their shape and type.

    ``segment_ms`` holds the worker index and the worker time of each segment of the last replayed step.
    ``message_ms`` holds the time that the controller waited for each segment in addition to that.
    When ``track_memory`` is ``True``, ``segment_bytes`` holds the most memory that each segment used
    in addition to the memory at its start. This makes the step slower.
    """

    def __init__(
        self,
        step_fn: Callable[..., torch.Tensor],
        *,
        max_record: int = 12,
        max_steps: int = 1 << 20,
        max_calls: int | None = None,
    ) -> None:
        """Create the replay without running a step.

        Args:
            step_fn: Function that runs one step.
            max_record: Number of recorded steps without a trace after which recording stops.
            max_steps: Number of steps for which shard IDs are reserved.
            max_calls: Number of calls for which ``step_fn`` does the same operations. It counts recorded
                and replayed calls together, and the next call is an error. ``None`` is no limit.
        """
        self.step_fn: Callable[..., torch.Tensor] = step_fn
        self.max_record: int = max(WINDOW_STEPS, int(max_record))
        self.max_steps: int = max(1, int(max_steps))
        self.max_calls: int | None = max_calls
        self._calls: int = 0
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
        self.segment_ms: list[tuple[int, float]] = []
        self.message_ms: list[tuple[int, float]] = []
        self.track_memory: bool = False
        self.segment_bytes: list[tuple[int, int]] = []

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
            ReplayError: If the replay is closed, a replayed step failed, a fixed argument changed, or
                ``max_calls`` calls ran.
            ValueError: If an argument is not on the CPU, or changes its shape or type during replay.
        """
        if self._closed:
            raise ReplayError("This StepReplay is closed")
        if any(a.device.type != "cpu" for a in args):
            raise ValueError("The arguments of a StepReplay must be CPU tensors")
        if self.max_calls is not None and self._calls >= self.max_calls:
            raise ReplayError(f"StepReplay reached max_calls={self.max_calls}. The operations of a later step can be different")
        self._calls += 1
        if self._trace is not None:
            if [(a.dtype, a.shape) for a in args] != self._argument_types:
                raise ValueError(f"The recorded steps have the arguments {self._argument_types}")
            data = [pack_tensor(a) for a in args]
            for number, start, expected in self._trace.argument_guards:
                if data[number][start : start + len(expected)] != expected:
                    raise ReplayError(f"Argument {number} changed, but the recorded steps used it as a fixed value")
            return self._replay_step(self._trace, data)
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
        # densor uploads a transposed tensor in storage order, and replay sends arguments in row order.
        args = tuple(a.contiguous() for a in args)
        step = RecordedStep(next(RUNTIME._shard_counter), [StepArgument.from_tensor(a) for a in args])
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
        step.result_bytes = pack_tensor(step.result)
        self._window = [*self._window[-(WINDOW_STEPS - 1) :], step]
        if len(self._window) == WINDOW_STEPS:
            try:
                self._start(cluster, build_trace(self._window))
            except (TraceMismatchError, WorkerError) as exc:
                self.reason = str(exc)
                if step.data_dependent_ops:
                    self.reason += (
                        f". The step uses {step.data_dependent_ops[0]}, so its commands depend on the data. If this chooses"
                        " experts, load the model with experts_implementation='grouped_mm' or 'batched_mm'"
                    )
                logger.debug("Recorded steps do not start a replay: %s", self.reason)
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
            ReplayError: If a worker fails, a fixed response changes, or the reserved shard IDs are used up.
        """
        if self._step >= self.max_steps:
            raise ReplayError(f"StepReplay reached max_steps={self.max_steps}")
        cluster = RUNTIME._get_cluster()
        self._step += 1
        now: dict[int, bytes] = {}
        segment_ms: list[tuple[int, float]] = []
        message_ms: list[tuple[int, float]] = []
        segment_bytes: list[tuple[int, int]] = []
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
                    if self.track_memory:
                        req["track_memory"] = True
                    items.append((plan.worker, req, b"".join(data)))
                started = time.perf_counter()
                responses = cluster.call_rpc(items, op_name="densor::replay_step")
                elapsed_ms = (time.perf_counter() - started) * 1e3
                for (_number, plan), (resp, raw) in zip(plans, responses, strict=True):
                    run_ms = float(resp.get("run_ms", 0.0))
                    segment_ms.append((plan.worker, run_ms))
                    message_ms.append((plan.worker, max(0.0, elapsed_ms - run_ms)))
                    segment_bytes.append((plan.worker, int(resp.get("step_bytes", 0))))
                    offset = 0
                    for pos, size in zip(plan.outputs, resp["sizes"], strict=True):
                        now[pos] = bytes(raw[offset : offset + size])
                        offset += size
        except Exception as exc:
            self.close()
            raise ReplayError(f"Replay step {self._step} failed: {exc}") from exc
        self._responses = now
        self.segment_ms = segment_ms
        self.message_ms = message_ms
        self.segment_bytes = segment_bytes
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
