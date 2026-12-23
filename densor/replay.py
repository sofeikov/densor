"""Record a repeated step, such as one decode token, and run later steps from the workers."""

from __future__ import annotations

import base64
import gc
import itertools
import json
import operator
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from types import TracebackType
from typing import Any

import torch

from .client import ClusterClient, PendingPayload, WorkerError, fold_redundant_alloc
from .enums import RpcCommand
from .logging_utils import get_logger
from .protocol import ChangedGuardError, dtype_to_name, memory_order, pack_tensor
from .runtime import RUNTIME

logger = get_logger(__name__)

WINDOW_STEPS: int = 4
_MAX_TRACES: int = 4
_FREE_GROUP: int = 64
_FREE_DELAY: int = 16
_FIXED_KEYS: frozenset[str] = frozenset({"storage_id"})
_NON_SHARD_ID_KEYS: frozenset[str] = frozenset({"storage_id", "session_id", "owner_pid", "job_id", "peer_id"})
# A command only reads the shards in these fields. It can write to the shard in each other ID field.
_INPUT_KEYS: frozenset[str] = frozenset(
    {"a_id", "b_id", "bias_id", "in_id", "in_ids", "index_id", "k_id", "mask_id", "q_id", "src_id", "weight_id"}
)
# These commands only fill the shard in the given field, so a step does not need them if nothing reads the shard.
_FILL_KEYS: dict[RpcCommand, str] = {
    RpcCommand.ALLOC_EMPTY: "shard_id",
    RpcCommand.PUT: "shard_id",
    RpcCommand.COPY_VIEW: "dst_id",
    RpcCommand.UNARY: "out_id",
    RpcCommand.BINARY: "out_id",
    RpcCommand.CAT: "out_id",
    RpcCommand.MM: "out_id",
    RpcCommand.INDEX_SELECT: "out_id",
}

# Growth of an integer: a constant for each step, or one factor for each counter of the step.
Rate = int | tuple[int, ...]


class ReplayError(RuntimeError):
    """Raised when a replayed step cannot give the result of the recorded function."""


class ReplayGuardError(ReplayError):
    """Raised when a value that the step function read in Python changes, so other commands can be needed.

    The workers have no error. The caller can run the step function again from its start.
    """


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
    """Commands and result of one call of the step function.

    ``counters`` has the integers of the caller that explain how the numbers in the commands change.
    """

    first_shard_id: int
    arguments: list[StepArgument] = field(default_factory=list)
    commands: list[RecordedCommand] = field(default_factory=list)
    result: torch.Tensor | None = None
    result_bytes: bytes = b""
    thread_id: int = field(default_factory=threading.get_ident)
    data_dependent_ops: list[str] = field(default_factory=list)
    pending: list[tuple[RecordedCommand, str, PendingPayload]] = field(default_factory=list)
    counters: tuple[int, ...] = ()

    def record(
        self,
        items: Sequence[tuple[int, dict[str, Any], bytes | PendingPayload]],
        responses: Sequence[tuple[dict[str, Any], bytes | PendingPayload]] | None = None,
    ) -> None:
        """Add commands to the step.

        Args:
            items: List of ``(worker_idx, req_dict, payload_bytes)`` tuples.
            responses: Response of each item, or ``None`` for queued commands.
        """
        for pos, (worker, req, payload) in enumerate(items):
            command = RecordedCommand(worker, req)
            self.commands.append(command)
            for name, data in (("payload", payload), ("response", responses[pos][1] if responses is not None else b"")):
                if isinstance(data, PendingPayload):
                    self.pending.append((command, name, data))
                else:
                    setattr(command, name, bytes(data))

    def finish(self) -> bool:
        """Wait for the bytes of all relayed tensors. Call this before the commands are compared.

        Returns:
            Whether all bytes are there. The worker client reports the error of a failed relay.
        """
        try:
            for command, name, data in self.pending:
                setattr(command, name, bytes(data.result()))
        except Exception:
            return False
        finally:
            self.pending.clear()
        return True

    @cached_property
    def folded(self) -> list[RecordedCommand]:
        """Return the shortened commands. Read this only after the step ends.

        Returns:
            Result of :func:`fold_step`.
        """
        return fold_step(self.commands)


@dataclass(frozen=True)
class DataSource:
    """Origin of the bytes of a payload.

    ``equal`` has the responses that have the same bytes as a constant payload.
    """

    command: int | None = None
    previous_step: bool = False
    constant: bytes = b""
    growth: tuple[Rate, ...] | None = None
    argument: tuple[int, int, int] | None = None
    equal: tuple[int, ...] = ()

    @property
    def fixed(self) -> bool:
        """Return whether the bytes are the same in each step.

        Returns:
            ``True`` for a constant.
        """
        return self.command is None and self.argument is None and self.growth is None

    def value(self, step: int, arguments: list[bytes], advance: Sequence[int] = ()) -> bytes:
        """Return the bytes of an argument or of values that grow.

        Args:
            step: Step number after the last recorded step.
            arguments: Bytes of each argument of this step.
            advance: Growth of each counter since the last recorded step.

        Returns:
            Payload bytes for ``step``.
        """
        if self.argument is not None:
            number, start, size = self.argument
            return arguments[number][start : start + size]
        assert self.growth is not None
        base = _as_int64(self.constant)
        return _int64_bytes([b + _growth(g, step, advance) for b, g in zip(base, self.growth, strict=True)])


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
    """Trace of one step for all workers.

    The fields after ``shards_per_step`` describe the step ``0`` of the trace, so that
    :func:`rebase_trace` can move the trace to a step of another call.
    """

    segments: list[SegmentPlan]
    result: int
    argument_guards: list[tuple[int, int, bytes]]
    last_responses: dict[int, bytes]
    shards_per_step: int
    first_shard_id: int
    commands: list[RecordedCommand]
    changes: list[list[tuple[tuple[Any, ...], Rate]]]
    sources: dict[int, DataSource]
    guards: dict[int, bytes]
    responding: frozenset[int]
    argument_types: list[tuple[str, int]]
    can_move: bool
    checks_data: bool
    counters: tuple[int, ...] = ()


class TraceCache:
    """Traces of earlier :class:`StepReplay` objects that ran the same step function.

    With a trace that fits, a new :class:`StepReplay` records one step and not four or more. One step
    does not show how the call goes on. So use one cache only for calls in which each number grows by
    the same amount per step or with the same counters, and in which the same results become the input
    of the next step.
    ``densor.generate`` checks this. For another step function, the caller must know it.
    """

    def __init__(self) -> None:
        """Create an empty cache."""
        self.traces: tuple[StepTrace, ...] = ()

    def add(self, trace: StepTrace) -> StepTrace | None:
        """Keep a trace without the data that changes. The trace that was not used for the longest time leaves a full cache.

        The constant payloads and the expected responses stay, because the comparison needs them.

        Args:
            trace: Trace that started a replay.

        Returns:
            Trace of this cache, or ``None`` if one step of another call cannot show that it fits.
        """
        # A value that Python reads or gets as an argument can be equal by chance in one step.
        if not trace.can_move or trace.argument_guards or trace.checks_data:
            return None
        commands = [RecordedCommand(c.worker, c.req) for c in trace.commands]
        kept = replace(trace, segments=[], last_responses={}, commands=commands)
        self.traces = (kept, *self.traces[: _MAX_TRACES - 1])
        return kept

    def remove(self, trace: StepTrace) -> None:
        """Remove a trace whose replay failed.

        Args:
            trace: Trace of this cache.
        """
        self.traces = tuple(t for t in self.traces if t is not trace)

    def find(self, step: RecordedStep) -> tuple[StepTrace, StepTrace] | None:
        """Find a trace that fits a recorded step.

        Args:
            step: Recorded step.

        Returns:
            Trace of this cache, and the same trace with ``step`` as step ``0``. ``None`` if no trace fits.
        """
        for trace in self.traces:
            try:
                moved = rebase_trace(trace, step)
            except TraceMismatchError as exc:
                logger.debug("A trace of an earlier call does not fit: %s", exc)
                continue
            self.traces = (trace, *(t for t in self.traces if t is not trace))
            return trace, moved
        return None


def _growth(rate: Rate, step: int, advance: Sequence[int]) -> int:
    """Return how much an integer changes.

    Args:
        rate: Growth for each step, or for each counter.
        step: Number of steps.
        advance: Change of each counter.

    Returns:
        New value minus old value.
    """
    return rate * step if isinstance(rate, int) else sum(r * a for r, a in zip(rate, advance, strict=True))


class _Counters:
    """Solution for the rates of integers that depend on the counters of the steps.

    For example, the counters ``(28, 28), (29, 32), (31, 33)`` and the values ``32, 33, 35`` give the
    rates ``(1, 0)``.
    """

    def __init__(self, steps: Sequence[tuple[int, ...]]) -> None:
        """Prepare the equations.

        Args:
            steps: Counters of each recorded step.

        Raises:
            TraceMismatchError: If more than one solution is possible.
        """
        self._advances: list[tuple[int, ...]] = [tuple(b - a for a, b in zip(steps[0], s, strict=True)) for s in steps[1:]]
        # The default device can be densor. A command to a worker here would use shard IDs between two steps.
        matrix = torch.tensor(self._advances, dtype=torch.float64, device="cpu")
        if int(torch.linalg.matrix_rank(matrix)) < len(steps[0]):
            raise TraceMismatchError(f"the counters of the recorded steps do not vary enough: {steps}")
        self._inverse: list[list[float]] = torch.linalg.pinv(matrix).tolist()
        self._known: dict[tuple[int, ...], tuple[int, ...] | None] = {}

    def rates(self, values: Sequence[int]) -> tuple[int, ...] | None:
        """Find the rates of one integer.

        Args:
            values: Value in each recorded step.

        Returns:
            Whole rate of each counter, or ``None`` if the values do not follow the counters.
        """
        changes = tuple(v - values[0] for v in values[1:])
        if changes not in self._known:
            rates = tuple(round(sum(a * c for a, c in zip(row, changes, strict=True))) for row in self._inverse)
            # The equations have one solution, so this exact check also finds a rate that is not whole.
            fits = all(_growth(rates, 0, a) == c for a, c in zip(self._advances, changes, strict=True))
            self._known[changes] = rates if fits else None
        return self._known[changes]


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

    An ``ALLOC_EMPTY`` merges into the later command that replaces the shard. This includes an
    elementwise command that fills the shard in a transposed memory order. ``FREE`` commands are
    collected into groups. A group ends after a fixed number of shards or of other commands, so the
    memory that waits does not grow with the length of the step. Attention reads shared key heads
    directly (:func:`_share_key_heads`), and results that nothing reads disappear (:func:`_drop_unused`).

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
            folded = fold_redundant_alloc(alloc.req, req, whole_views=True)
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
    return _drop_unused(_share_key_heads(out))


def _shared_heads(copy: dict[str, Any], view: dict[str, Any] | None, dtypes: dict[int, str]) -> tuple[int, dict[str, Any]] | None:
    """Find the heads that a copy repeats for attention.

    *Example:* a copy with the shape ``[1, 4, 7, 100, 128]`` and the stride ``0`` for the dimension of
    size 7 gives 28 heads. Attention can read the 4 heads of the source.

    Args:
        copy: ``COPY_VIEW`` request.
        view: View of the copy that attention reads.
        dtypes: Type of each shard that the step made.

    Returns:
        Number of times that each head is repeated and the view of the source, or ``None`` if the copy
        is something else.
    """
    source, dtype = copy.get("in_view"), copy.get("alloc_dtype")
    if not source or not view or copy.get("out_view") is not None or copy.get("inplace"):
        return None
    shape, stride = list(source["shape"]), list(source.get("stride") or ())
    if len(shape) < 4 or len(stride) != len(shape) or shape[-3] < 2 or stride[-3] != 0:
        return None
    if any(n > 1 and s == 0 for n, s in zip(shape[:-3] + shape[-2:], stride[:-3] + stride[-2:], strict=True)):
        return None
    # The type of the source is known only if this step made it.
    if dtype is None or dtype != copy.get("dtype") or dtypes.get(int(copy["src_id"])) != dtype or copy.get("alloc_shape") != shape:
        return None
    joined = [*shape[:-4], shape[-4] * shape[-3], *shape[-2:]]
    if list(view["shape"]) != joined or memory_order(view, shape) is None:
        return None
    order = [s for n, s in zip(view["shape"], view["stride"], strict=True) if n > 1]
    if order != sorted(order, reverse=True):
        return None
    heads = {**source, "shape": [*shape[:-3], *shape[-2:]], "stride": [*stride[:-3], *stride[-2:]]}
    return shape[-3], heads


def _share_key_heads(commands: list[RecordedCommand]) -> list[RecordedCommand]:
    """Let attention read key and value heads from the source of a copy that repeats them.

    Some models repeat each key head for all of its query heads before they call attention. The worker
    can share the heads itself. Usually nothing else reads the copy, and :func:`_drop_unused` removes it.

    Args:
        commands: Commands of a step.

    Returns:
        New command list with the same length.
    """
    uses: dict[tuple[int, int], list[int]] = {}
    dtypes: dict[int, dict[int, str]] = {}
    out: list[RecordedCommand] = []

    def _writes(worker: int, sid: int, first: int) -> bool:
        """Return whether a command after ``first`` can change or free a shard."""
        later = (commands[at].req for at in uses.get((worker, sid), ()) if at > first)
        return any(ref == sid and name not in _INPUT_KEYS for req in later for name, ref in _shard_refs(req))

    def _source(c: RecordedCommand, key: str) -> tuple[int, int, dict[str, Any]] | None:
        """Return how often the copy repeats each head, the source shard, and its view."""
        sid = int(c.req[f"{key}_id"])
        made = next((at for at in reversed(uses.get((c.worker, sid), ())) if commands[at].req.get("dst_id") == sid), None)
        if made is None or commands[made].req["cmd"] != RpcCommand.COPY_VIEW:
            return None
        source = int(commands[made].req["src_id"])
        found = _shared_heads(commands[made].req, c.req.get(f"{key}_view"), dtypes.get(c.worker, {}))
        if found is None or _writes(c.worker, sid, made) or _writes(c.worker, source, made):
            return None
        return found[0], source, found[1]

    for at, c in enumerate(commands):
        req = c.req
        query = req.get("q_view")
        if req["cmd"] == RpcCommand.SDPA_FWD and query and not req.get("enable_gqa") and not req.get("dropout_p"):
            keys, values = _source(c, "k"), _source(c, "v")
            if keys is not None and values is not None and keys[0] == values[0]:
                times, k_id, k_view = keys
                heads = [*k_view["shape"][:-3], k_view["shape"][-3] * times]
                if list(query["shape"][:-2]) == heads:
                    shares = {"k_id": k_id, "k_view": k_view, "v_id": values[1], "v_view": values[2], "enable_gqa": True}
                    c = replace(c, req={**req, **shares})
        out.append(c)
        # The rules above see only the commands before this one.
        for sid in dict.fromkeys(ref for _, ref in _shard_refs(req)):
            uses.setdefault((c.worker, sid), []).append(at)
        made_id = req.get("out_id", req.get("dst_id"))
        if made_id is not None:
            dtypes.setdefault(c.worker, {})[int(made_id)] = str(req.get("alloc_dtype"))
    return out


def _drop_unused(commands: list[RecordedCommand]) -> list[RecordedCommand]:
    """Remove commands that fill a shard which the step frees before anything reads it.

    *Example:* ``accelerate`` copies the position numbers to the device of each layer, but most layers
    use only the rotary embedding that the model made from them.

    Args:
        commands: Commands of a step.

    Returns:
        New command list without the unused results.
    """
    # From the end to the start, a shard is unused between its FREE and its last reader.
    unused: set[int] = set()
    kept: list[RecordedCommand] = []
    needed: set[int] = set()
    made: set[int] = set()
    for c in reversed(commands):
        req = c.req
        if req["cmd"] == RpcCommand.FREE:
            unused.update(int(sid) for sid in req.get("shard_ids", ()))
            kept.append(c)
            continue
        target = _FILL_KEYS.get(req["cmd"])
        if target is not None and req.get(target) in unused and not c.response:
            if req["cmd"] == RpcCommand.ALLOC_EMPTY or "alloc_shape" in req:
                made.add(int(req[target]))
            continue
        refs = {ref for _, ref in _shard_refs(req)}
        unused -= refs
        needed |= refs
        kept.append(c)
    gone = made - needed
    out: list[RecordedCommand] = []
    for c in reversed(kept):
        ids = c.req.get("shard_ids")
        if c.req["cmd"] == RpcCommand.FREE and ids and not gone.isdisjoint(ids):
            ids = [sid for sid in ids if sid not in gone]
            if not ids and not c.req.get("empty_cache"):
                continue
            c = replace(c, req={**c.req, "shard_ids": ids})
        out.append(c)
    return out


def _fit_value(
    values: list[Any],
    path: tuple[Any, ...],
    stride: int,
    changes: list[tuple[tuple[Any, ...], Rate]],
    counters: _Counters | None,
) -> None:
    """Find how one request value changes between steps.

    Args:
        values: Value in each recorded step.
        path: Position of the value in the request.
        stride: Number of shard IDs that one step uses.
        changes: List that receives ``(path, rate)`` for each changing integer.
        counters: Counters of the steps. Without them, each integer grows by a constant.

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
                _fit_value([v[key] for v in values], (*path, key), stride, changes, counters)
    elif isinstance(first, (list, tuple)):
        if any(len(v) != len(first) for v in values):
            raise TraceMismatchError(f"field {path} changes its length")
        for pos in range(len(first)):
            _fit_value([v[pos] for v in values], (*path, pos), stride, changes, counters)
    elif isinstance(first, int) and not isinstance(first, bool):
        name = next((str(p) for p in reversed(path) if isinstance(p, str)), "")
        is_id = name.endswith(("id", "ids"))
        if counters is not None and not is_id:
            rates = counters.rates(values)
            if rates is None:
                raise TraceMismatchError(f"field {path} does not follow the counters: {values}")
            if any(rates):
                changes.append((path, rates))
            return
        delta = values[1] - first
        if any(b - a != delta for a, b in itertools.pairwise(values)):
            raise TraceMismatchError(f"field {path} does not grow by a constant")
        if delta and is_id and delta != stride:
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


def _find_growth(values: list[bytes], counters: _Counters | None) -> DataSource | None:
    """Find a rule for ``int64`` values that grow by a constant or with the counters.

    Args:
        values: Payload in each recorded step.
        counters: Counters of the steps, if they have any.

    Returns:
        Source without a response, or ``None``.
    """
    if any(len(v) != len(values[0]) or len(v) % 8 for v in values):
        return None
    rows = [_as_int64(v) for v in values]
    if counters is not None:
        rates = [counters.rates(column) for column in zip(*rows, strict=True)]
        known = tuple(r for r in rates if r is not None)
        return DataSource(constant=values[-1], growth=known) if len(known) == len(rates) else None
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
    counters: _Counters | None,
) -> DataSource:
    """Find where the bytes of a payload come from.

    Args:
        steps: Commands of each recorded step.
        values: Payload in each recorded step.
        limit: Position of the command. Only earlier responses of the same step can be a source.
        arguments: Arguments of each recorded step.
        echoes: Commands before ``limit`` that read back an uploaded argument.
        stateful: Commands before ``limit`` that use an argument or data from the step before.
        counters: Counters of the steps, if they have any.

    Returns:
        Source of the payload.

    Raises:
        TraceMismatchError: If no rule explains the payload, or if more than one rule does.
    """
    count = len(steps)
    dtype = _payload_dtype(steps[-1][limit].req)
    constant = all(v == values[0] for v in values)
    growing = _find_growth(values, counters) if dtype == "int64" else None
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


def _unused_uploads(steps: list[RecordedStep]) -> list[DataSource]:
    """Find the arguments in the uploads that :func:`fold_step` removed.

    Nothing reads these uploads, but they show that the step function uses the argument as data.

    Args:
        steps: Recorded steps.

    Returns:
        Source of each removed upload that has a part of an argument.
    """
    removed: list[list[RecordedCommand]] = []
    for step in steps:
        kept = {(c.worker, c.req["shard_id"]) for c in step.folded if c.req["cmd"] == RpcCommand.PUT}
        puts = (c for c in step.commands if c.req["cmd"] == RpcCommand.PUT and c.payload)
        removed.append([c for c in puts if (c.worker, c.req["shard_id"]) not in kept])
    if len({len(puts) for puts in removed}) != 1:
        return []
    found: list[DataSource] = []
    for puts in zip(*removed, strict=True):
        try:
            source = _find_argument([s.arguments for s in steps], [c.payload for c in puts], _payload_dtype(puts[-1].req))
        except TraceMismatchError:
            continue
        if source is not None:
            found.append(source)
    return found


def _guard_arguments(arguments: list[list[StepArgument]], sources: Iterable[DataSource]) -> list[tuple[int, int, bytes]]:
    """Find the parts of the arguments that no payload carries to a worker.

    Python can use such a part, for example as a number in a request. Replay cannot follow a change
    of it, so it must keep its value.

    Args:
        arguments: Arguments of each recorded step.
        sources: Sources of all payloads, also of unused uploads.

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
    if any(len(s.counters) != len(steps[0].counters) for s in steps):
        raise TraceMismatchError("the steps have different numbers of counters")
    counters = _Counters([s.counters for s in steps]) if steps[0].counters else None
    arguments = [s.arguments for s in steps]
    if any([(a.dtype, len(a.data)) for a in args] != [(a.dtype, len(a.data)) for a in arguments[0]] for args in arguments):
        raise TraceMismatchError("the arguments of the step function change their size or type")
    rows = [s.folded for s in steps]
    last = rows[-1]
    if any(len(r) != len(last) for r in rows):
        raise TraceMismatchError(f"the steps have different lengths: {[len(r) for r in rows]}")
    recorded = len(last)
    rows = _drop_repeated_reads(rows)
    last = rows[-1]
    changes: list[list[tuple[tuple[Any, ...], Rate]]] = []
    for pos in range(len(last)):
        if any(r[pos].worker != last[pos].worker for r in rows):
            raise TraceMismatchError(f"command {pos} changes its worker")
        found: list[tuple[tuple[Any, ...], Rate]] = []
        _fit_value([r[pos].req for r in rows], (), stride, found, counters)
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
    # Commands and shards that depend on state, on a payload that changes, or on a position or a length.
    varying: set[int] = set()
    varying_shards = set(state)
    for pos in range(len(last)):
        if any(r[pos].payload for r in rows):
            sources[pos] = _find_source(rows, [r[pos].payload for r in rows], pos, arguments, echoes, stateful, counters)
        src, worker = sources.get(pos), last[pos].worker
        reads_state = any((worker, new) in state or old != new < steps[-1].first_shard_id for (_, old), (_, new) in refs[pos])
        if reads_state or (src is not None and (src.argument is not None or src.previous_step or src.command in stateful)):
            stateful.add(pos)
            state.update((worker, new) for _, (key, new) in refs[pos] if key not in _INPUT_KEYS)
        # A shard ID that changes has the rate ``stride`` and the name of an ID field.
        numbers = sum(1 for (_, old), (_, new) in refs[pos] if old != new) != len(changes[pos])
        moving = src is not None and not src.fixed and (src.command is None or src.previous_step or src.command in varying)
        if pos in stateful or numbers or moving or any((worker, new) in varying_shards for _, (_, new) in refs[pos]):
            varying.add(pos)
            varying_shards.update((worker, new) for _, (key, new) in refs[pos] if key not in _INPUT_KEYS)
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

    # A shard that is two steps old or older. One step of another call does not show which shard has this role later.
    older = any(
        new != old and new < steps[-1].first_shard_id - stride for pairs in refs for (_, old), (_, new) in pairs
    )
    return _assemble(
        StepTrace(
            segments=[],
            result=result,
            argument_guards=_guard_arguments(arguments, [*sources.values(), *_unused_uploads(steps)]),
            last_responses={},
            shards_per_step=stride,
            first_shard_id=steps[-1].first_shard_id,
            commands=last,
            changes=changes,
            sources=sources,
            guards=guards,
            responding=frozenset(pos for pos, c in enumerate(last) if c.response),
            argument_types=[(a.dtype, len(a.data)) for a in arguments[-1]],
            can_move=len(last) == recorded and not older and not any(s.previous_step for s in sources.values()),
            # A response that is equal to a constant payload, such as a mask, depends on the position only.
            checks_data=not (guards.keys() & varying) <= {pos for s in sources.values() for pos in s.equal},
            counters=steps[-1].counters,
        )
    )


def _assemble(trace: StepTrace) -> StepTrace:
    """Divide the commands of a trace into segments.

    Args:
        trace: Trace without segments. Its commands have the responses of step ``0``.

    Returns:
        The same trace with its segments and with the responses that a later step can need.
    """
    last, sources = trace.commands, trace.sources
    levels: dict[int, int] = {}
    current: dict[int, int] = {}
    for pos, c in enumerate(last):
        level = current.get(c.worker, 0)
        src = sources.get(pos)
        if src is not None and src.command is not None and not src.previous_step:
            level = max(level, levels[src.command] + (last[src.command].worker != c.worker))
        levels[pos] = current[c.worker] = level
    sent = {trace.result}
    for pos, src in sources.items():
        if src.command is not None and (src.previous_step or last[src.command].worker != last[pos].worker):
            sent.add(src.command)
    plans: dict[tuple[int, int], SegmentPlan] = {}
    for pos, c in enumerate(last):
        key = (levels[pos], c.worker)
        plan = plans.setdefault(key, SegmentPlan(worker=c.worker, level=key[0]))
        record: dict[str, Any] = {"req": c.req, "changes": trace.changes[pos]}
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
        if pos in trace.guards:
            record["guard"] = base64.b64encode(trace.guards[pos]).decode()
        if pos in sent:
            record["send"] = True
            plan.outputs.append(pos)
        plan.records.append(record)
    trace.segments = [plans[key] for key in sorted(plans)]
    trace.last_responses = {pos: last[pos].response for pos in sent}
    return trace


def _is_free_group(req: dict[str, Any]) -> bool:
    """Return whether a request only frees shards, as the groups of :func:`fold_step` do.

    Args:
        req: Command header.

    Returns:
        ``True`` for a ``FREE`` with shard IDs and no other action.
    """
    return req["cmd"] == RpcCommand.FREE and bool(req.get("shard_ids")) and not req.get("empty_cache")


class _StepMatch:
    """Comparison of one recorded step with a trace."""

    def __init__(self, trace: StepTrace, step: RecordedStep) -> None:
        """Create the comparison.

        Args:
            trace: Trace to compare with.
            step: Recorded step.
        """
        self.trace: StepTrace = trace
        self.step: RecordedStep = step
        self.shift: int = step.first_shard_id - trace.first_shard_id
        self.steps: int | None = None
        self.advance: tuple[int, ...] = tuple(b - a for a, b in zip(trace.counters, step.counters, strict=True))
        # Older shards of the trace and of the step, in both directions.
        self.new_ids: dict[tuple[int, int], int] = {}
        self.old_ids: dict[tuple[int, int], int] = {}

    def _check_growth(self, difference: int, rate: Rate, where: str) -> None:
        """Check that a changed integer has the same distance to the trace as all others.

        Args:
            difference: Recorded value minus the value in the trace.
            rate: Growth of the value in one step, or for each counter. It is not zero.
            where: Text for the error.

        Raises:
            TraceMismatchError: If the value does not follow the counters, or if the distance is not the
                same whole number of steps.
        """
        if not isinstance(rate, int):
            if difference != _growth(rate, 0, self.advance):
                raise TraceMismatchError(f"{where} does not follow the counters")
            return
        steps, rest = divmod(difference, rate)
        if rest or (self.steps is not None and steps != self.steps):
            raise TraceMismatchError(f"{where} is not on the line of the trace")
        self.steps = steps

    def _shard_id(self, worker: int, old: int, new: int, moves: bool) -> int:
        """Compare one shard ID.

        Args:
            worker: Worker of the command.
            old: ID in the trace.
            new: ID in the recorded step.
            moves: Whether the ID grows in each step.

        Returns:
            ID for step ``0`` of the new trace.

        Raises:
            TraceMismatchError: If the ID has another role.
        """
        moved = old + self.shift
        if moves and old >= self.trace.first_shard_id:
            if new != moved:
                raise TraceMismatchError(f"shard {new} has another position in the step")
            return new
        if new >= self.step.first_shard_id:
            raise TraceMismatchError(f"shard {new} is from the step, but the trace uses an older shard")
        if self.new_ids.setdefault((worker, old), new) != new or self.old_ids.setdefault((worker, new), old) != old:
            raise TraceMismatchError(f"shard {new} has more than one role")
        # The next step reads the shard that this step made, and not the one that this step read.
        return moved if moves else new

    def _value(self, worker: int, old: Any, new: Any, path: tuple[Any, ...], rates: dict[tuple[Any, ...], Rate]) -> Any:
        """Compare one value of a request.

        Args:
            worker: Worker of the command.
            old: Value in the trace.
            new: Value in the recorded step.
            path: Position of the value in the request.
            rates: Rate of each changing integer of the request.

        Returns:
            Value for step ``0`` of the new trace.

        Raises:
            TraceMismatchError: If the value does not fit.
        """
        if type(new) is not type(old):
            raise TraceMismatchError(f"field {path} has another type")
        if isinstance(old, dict):
            if old.keys() != new.keys():
                raise TraceMismatchError(f"field {path} has other keys")
            return {
                key: new[key] if key in _FIXED_KEYS else self._value(worker, old[key], new[key], (*path, key), rates) for key in old
            }
        if isinstance(old, (list, tuple)):
            if len(old) != len(new):
                raise TraceMismatchError(f"field {path} has another length")
            return [self._value(worker, a, b, (*path, pos), rates) for pos, (a, b) in enumerate(zip(old, new, strict=True))]
        if isinstance(old, int) and not isinstance(old, bool):
            rate = rates.get(path, 0)
            name = next((str(p) for p in reversed(path) if isinstance(p, str)), "")
            if name.endswith(("id", "ids")) and name not in _NON_SHARD_ID_KEYS:
                return self._shard_id(worker, old, new, bool(rate))
            if rate:
                self._check_growth(new - old, rate, f"field {path}")
                return new
        if new != old:
            raise TraceMismatchError(f"field {path} has another value")
        return new

    def commands(self) -> list[RecordedCommand]:
        """Compare all commands.

        Returns:
            Commands for step ``0`` of the new trace.

        Raises:
            TraceMismatchError: If a command does not fit.
        """
        trace, first = self.trace, self.step.first_shard_id
        out: list[RecordedCommand] = []
        folded = self.step.folded
        others = [c for c in folded if not _is_free_group(c.req)]
        if len(others) != sum(not _is_free_group(c.req) for c in trace.commands):
            raise TraceMismatchError("the step has another number of commands")
        recorded = iter(others)
        expected: set[tuple[int, int]] = set()
        for old, changes in zip(trace.commands, trace.changes, strict=True):
            if _is_free_group(old.req):
                # A shard can be freed once, so each ID in a group moves with the steps.
                expected.update((old.worker, sid) for sid in old.req["shard_ids"])
                out.append(RecordedCommand(old.worker, {**old.req, "shard_ids": [sid + self.shift for sid in old.req["shard_ids"]]}))
                continue
            new = next(recorded)
            if new.worker != old.worker or new.req["cmd"] != old.req["cmd"]:
                raise TraceMismatchError(f"the step has {new.req['cmd']} in place of {old.req['cmd']}")
            req = self._value(old.worker, old.req, new.req, (), dict(changes))
            out.append(RecordedCommand(new.worker, req, new.payload, new.response))
        freed = {(c.worker, sid) for c in folded if _is_free_group(c.req) for sid in c.req["shard_ids"]}
        own = {(worker, sid + self.shift) for worker, sid in expected if sid >= trace.first_shard_id}
        if own != {(worker, sid) for worker, sid in freed if sid >= first}:
            raise TraceMismatchError("the step frees other shards")
        if any(((worker, old) in expected) != ((worker, new) in freed) for (worker, old), new in self.new_ids.items()):
            raise TraceMismatchError("the step frees other older shards")
        return out

    def sources(self, commands: list[RecordedCommand]) -> dict[int, DataSource]:
        """Compare all payloads, responses, and arguments, and the result.

        Args:
            commands: Result of :meth:`commands`.

        Returns:
            Sources for the new trace.

        Raises:
            TraceMismatchError: If a value does not come from its source.
        """
        trace, step = self.trace, self.step
        data = [a.data for a in step.arguments]
        found = dict(trace.sources)
        for pos, c in enumerate(commands):
            if bool(c.response) != (pos in trace.responding):
                raise TraceMismatchError(f"command {pos} has another kind of response")
            if pos in trace.guards and c.response != trace.guards[pos]:
                raise TraceMismatchError(f"Python reads another value of command {pos}")
            src = trace.sources.get(pos)
            if src is None:
                fits = not c.payload
            elif src.argument is not None:
                fits = c.payload == src.value(0, data)
            elif src.command is not None:
                fits = c.payload == commands[src.command].response
            elif src.growth is not None:
                fits = len(c.payload) == len(src.constant)
                for old, new, rate in zip(_as_int64(src.constant), _as_int64(c.payload), src.growth, strict=False):
                    if rate:
                        self._check_growth(new - old, rate, f"the payload of command {pos}")
                    fits = fits and (rate != 0 or new == old)
                found[pos] = replace(src, constant=c.payload)
            else:
                fits = c.payload == src.constant and all(commands[e].response == src.constant for e in src.equal)
            if not fits:
                raise TraceMismatchError(f"the payload of command {pos} has another source")
        if commands[trace.result].response != step.result_bytes:
            raise TraceMismatchError("the result of the step has another source")
        return found


def rebase_trace(trace: StepTrace, step: RecordedStep, distance: int | None = None) -> StepTrace:
    """Check that a recorded step fits a trace, and move the trace to this step.

    Args:
        trace: Trace that does not use data of the step before.
        step: Recorded step of the same or of another call.
        distance: Number of steps between ``trace`` and ``step``, if it is known.

    Returns:
        Trace with ``step`` as step ``0``.

    Raises:
        TraceMismatchError: If the step does not fit.
    """
    if not trace.can_move:
        raise TraceMismatchError("the trace uses a response of the step before, or a shard that is older than one step")
    if [(a.dtype, len(a.data)) for a in step.arguments] != trace.argument_types:
        raise TraceMismatchError("the arguments of the step function have another size or type")
    if any(step.arguments[n].data[start : start + len(raw)] != raw for n, start, raw in trace.argument_guards):
        raise TraceMismatchError("a fixed argument has another value")
    if len(step.counters) != len(trace.counters):
        raise TraceMismatchError("the step has another number of counters")
    match = _StepMatch(trace, step)
    if distance is not None:
        match.steps = distance
        if match.shift != distance * trace.shards_per_step:
            raise TraceMismatchError("the steps use different numbers of shards")
    commands = match.commands()
    sources = match.sources(commands)
    return _assemble(
        replace(trace, first_shard_id=step.first_shard_id, commands=commands, sources=sources, counters=step.counters)
    )


def _first_trace(steps: list[RecordedStep]) -> StepTrace:
    """Build a trace from the first recorded steps of a call.

    The first step reads shards that no step made, for example the key-value cache of the prompt. So it
    can fit the trace of the later steps, but not one trace together with them.

    Args:
        steps: First recorded steps.

    Returns:
        Trace that gives the last step as step ``0``.

    Raises:
        TraceMismatchError: If the steps do not fit.
    """
    try:
        return build_trace(steps)
    except TraceMismatchError as exc:
        try:
            trace = build_trace(steps[1:])
            rebase_trace(trace, steps[0], distance=1 - len(steps))
        except TraceMismatchError:
            raise exc from None
        return trace


class StepReplay:
    """Callable that records a repeated step and then runs it from the workers.

    ``step_fn`` runs one step and returns a CPU tensor that was read from a densor tensor. It must do
    the same operations each time. Objects that it holds, such as a key-value cache, must not be used
    after replay starts.

    ``step_fn`` can take CPU tensors, for example the next token. They must keep their shape and type.

    Without counters, each number in the commands must grow by a constant in each step. With counters,
    it can also grow with integers that the caller gives. For example, speculative decoding cuts wrong
    guesses from the cache, so the length of the cache grows by another number in each step. The
    counters are then the valid length and the length before the cut.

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
        trace_cache: TraceCache | None = None,
    ) -> None:
        """Create the replay without running a step.

        Args:
            step_fn: Function that runs one step.
            max_record: Number of recorded steps without a trace after which recording stops. It is at
                least the number of steps that a trace needs: four, or the number of counters plus two.
            max_steps: Number of steps for which shard IDs are reserved.
            max_calls: Number of calls for which ``step_fn`` does the same operations. It counts recorded
                and replayed calls together, and the next call is an error. ``None`` is no limit.
            trace_cache: Traces of earlier objects with the same step function. If one of them fits the
                first recorded step, replay starts with the second call. See :class:`TraceCache` for the
                conditions.
        """
        self.step_fn: Callable[..., torch.Tensor] = step_fn
        self.max_record: int = max(WINDOW_STEPS, int(max_record))
        self.max_steps: int = max(1, int(max_steps))
        self.max_calls: int | None = max_calls
        self.trace_cache: TraceCache | None = trace_cache
        self._cached_trace: StepTrace | None = None
        self._calls: int = 0
        self.reason: str | None = None
        self._recorded: int = 0
        self._window: list[RecordedStep] = []
        self._trace: StepTrace | None = None
        self._trace_id: str = uuid.uuid4().hex
        self._step: int = 0
        self._counters: tuple[int, ...] = ()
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

    def __call__(self, *args: torch.Tensor, counters: Sequence[int] = ()) -> torch.Tensor:
        """Run the next step.

        Args:
            *args: CPU tensors for ``step_fn``.
            counters: Integers that explain how the numbers in the commands change. ``step_fn`` gets them
                after ``args``. Each number must be a sum of a constant and of whole multiples of the
                counters. The number of counters is the same in all calls. Replay starts only after the
                counters varied enough to find the multiples.

        Returns:
            Result of the step as a CPU tensor.

        Raises:
            ReplayError: If the replay is closed, a replayed step failed, or ``max_calls`` calls ran.
            ReplayGuardError: If an argument or a response changed that the recorded steps used as a fixed value.
            ValueError: If an argument is not on the CPU, or changes its shape or type during replay, or
                if the number of counters changes.
        """
        if self._closed:
            raise ReplayError("This StepReplay is closed")
        if any(a.device.type != "cpu" for a in args):
            raise ValueError("The arguments of a StepReplay must be CPU tensors")
        counters = tuple(operator.index(c) for c in counters)
        if self._calls and len(counters) != len(self._counters):
            raise ValueError(f"The earlier steps have {len(self._counters)} counters, and this step has {len(counters)}")
        if self.max_calls is not None and self._calls >= self.max_calls:
            raise ReplayError(f"StepReplay reached max_calls={self.max_calls}. The operations of a later step can be different")
        self._calls += 1
        if self._trace is not None:
            if [(a.dtype, a.shape) for a in args] != self._argument_types:
                raise ValueError(f"The recorded steps have the arguments {self._argument_types}")
            data = [pack_tensor(a) for a in args]
            for number, start, expected in self._trace.argument_guards:
                if data[number][start : start + len(expected)] != expected:
                    raise ReplayGuardError(f"Argument {number} changed, but the recorded steps used it as a fixed value")
            return self._replay_step(self._trace, data, counters)
        self._counters = counters
        self.max_record = max(self.max_record, len(counters) + 2)
        if self._recorded >= self.max_record:
            return self.step_fn(*args, *counters)
        return self._record_step(args, counters)

    def _record_step(self, args: tuple[torch.Tensor, ...], counters: tuple[int, ...]) -> torch.Tensor:
        """Run ``step_fn``, record its commands, and start replay when the last steps fit.

        Args:
            args: CPU tensors for ``step_fn``.
            counters: Counters of the step.

        Returns:
            Result of ``step_fn``.
        """
        cluster = RUNTIME._get_cluster()
        RUNTIME.sweep_freed()
        # densor uploads a transposed tensor in storage order, and replay sends arguments in row order.
        args = tuple(a.contiguous() for a in args)
        step = RecordedStep(next(RUNTIME._shard_counter), [StepArgument.from_tensor(a) for a in args], counters=counters)
        self._argument_types = [(a.dtype, a.shape) for a in args]
        collect = gc.isenabled()
        gc.disable()
        cluster.recorder = step
        try:
            result = self.step_fn(*args, *counters)
            RUNTIME.sweep_freed()
            cluster.recorder = None
            # The check creates many small objects, so the garbage collector stays off.
            if step.finish():
                self._find_trace(cluster, step, result)
            else:
                self._recorded += 1
                self._window = []
        finally:
            cluster.recorder = None
            if collect:
                gc.enable()
        return result

    def _find_trace(self, cluster: ClusterClient, step: RecordedStep, result: torch.Tensor) -> None:
        """Start replay if the last recorded steps fit.

        Args:
            cluster: Active cluster client.
            step: Step that was recorded.
            result: Result of the step.
        """
        self._recorded += 1
        step.result = result.detach().clone()
        step.result_bytes = pack_tensor(step.result)
        # One step more than the equations for the rates need, so that a step checks the rates.
        needed = len(step.counters) + 2
        size = max(WINDOW_STEPS, needed)
        self._window = [*self._window[1 - size :], step]
        cache = self.trace_cache
        known = cache.find(step) if cache is not None else None
        if known is not None or len(self._window) == size:
            try:
                if known is not None:
                    self._start(cluster, known[1])
                    self._cached_trace = known[0]
                else:
                    # A step with the counters of another step checks nothing.
                    if step.counters and len({s.counters for s in self._window}) < needed:
                        raise TraceMismatchError(f"the counters of the recorded steps do not vary enough: {needed} different steps are necessary")
                    trace = (_first_trace if self._recorded == size else build_trace)(self._window)
                    self._start(cluster, trace)
                    if cache is not None:
                        self._cached_trace = cache.add(trace)
            except (TraceMismatchError, WorkerError) as exc:
                if cache is not None and known is not None:
                    # The same trace would fit again and stop the normal way.
                    cache.remove(known[0])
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

    def _replay_step(self, trace: StepTrace, arguments: list[bytes], counters: tuple[int, ...]) -> torch.Tensor:
        """Run one step from the workers.

        Args:
            trace: Active trace.
            arguments: Bytes of each argument of this step.
            counters: Counters of this step.

        Returns:
            Result of the step.

        Raises:
            ReplayError: If a worker fails, or the reserved shard IDs are used up.
            ReplayGuardError: If a fixed response changes.
        """
        if self._step >= self.max_steps:
            raise ReplayError(f"StepReplay reached max_steps={self.max_steps}")
        cluster = RUNTIME._get_cluster()
        self._step += 1
        total = [b - a for a, b in zip(trace.counters, counters, strict=True)]
        advance = [b - a for a, b in zip(self._counters, counters, strict=True)]
        self._counters = counters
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
                        src.value(self._step, arguments, total)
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
                    if advance:
                        req["advance"] = advance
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
            if self.trace_cache is not None and self._cached_trace is not None:
                self.trace_cache.remove(self._cached_trace)
            self.close()
            changed = isinstance(exc, WorkerError) and exc.remote_error.startswith(ChangedGuardError.__name__)
            raise (ReplayGuardError if changed else ReplayError)(f"Replay step {self._step} failed: {exc}") from exc
        self._responses = now
        self.segment_ms = segment_ms
        self.message_ms = message_ms
        self.segment_bytes = segment_bytes
        assert self._result is not None
        return torch.frombuffer(bytearray(now[trace.result]), dtype=self._result.dtype).view(self._result.shape)

    @property
    def replayed_steps(self) -> int:
        """Return the number of steps that ran from the workers.

        Returns:
            Number of steps.
        """
        return self._step

    def latest(self, tensor: torch.Tensor, dim: int, growth: int) -> torch.Tensor:
        """Copy a tensor of the last recorded step, as the last replayed step made it.

        Args:
            tensor: Tensor of the step function, for example the keys of a cache layer.
            dim: Dimension that grows. It is not the first one.
            growth: Number of values that each step adds in this dimension. The tensor must then use
                its whole storage.

        Returns:
            Tensor on the same worker that stays valid after :meth:`close`. If the steps do not make this
            tensor, it is the same object.

        Raises:
            ReplayError: If the replay is closed, or if a growing tensor is a part of a larger one.
        """
        if self._trace is None:
            raise ReplayError("This StepReplay has no replayed steps")
        entry = RUNTIME._get_entry(tensor)
        if any(shard.shard_id < self._trace.first_shard_id for shard in entry.shards):
            return tensor
        moved = self._step * self._trace.shards_per_step
        base, size = list(entry.base_shape), list(tensor.shape)
        shards = [replace(shard, shard_id=shard.shard_id + moved) for shard in entry.shards]
        if growth == 0:
            whole = RUNTIME._wrap_shards(tuple(base), tensor.dtype, shards)
            return RUNTIME.clone_in_place(whole.as_strided(size, tensor.stride(), tensor.storage_offset()))
        if size != base:
            raise ReplayError("A growing tensor must use its whole storage")
        base[dim] += growth * self._step
        return RUNTIME.clone_in_place(RUNTIME._wrap_shards(tuple(base), tensor.dtype, shards))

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


__all__ = ["ReplayError", "ReplayGuardError", "StepReplay", "TraceCache", "TraceMismatchError", "build_trace", "fold_step", "rebase_trace"]
