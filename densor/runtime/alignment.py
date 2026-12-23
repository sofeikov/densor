"""Operand alignment that runs each operation on the worker holding its pinned weights."""

from __future__ import annotations

import contextlib
import weakref
from functools import cache
from typing import Any

import torch

from ..protocol import dtype_to_name
from .collectives import _CollectivesOpsMixin
from .config import (
    ReplicaKey,
    StorageEntry,
    _is_densor,
    _map_nested,
    _num_elements,
    _resolve_cpu_op,
)

_COPY_FROM_OPS = frozenset({"aten::_copy_from", "aten::_copy_from_and_resize"})
_COPY_OPS = _COPY_FROM_OPS | {"aten::copy_"}
_MAX_SLICE_REPLICAS = 8
_REPLICATED_PRUNE_LEN = 256
_SMALL_MOVE_BYTES = 64 * 1024
"""A move of this size or less never takes an operation away from the stage worker."""
_STAGE_PREFERENCE = 4
"""The stage worker is used unless it needs more than this many times the bytes of the best worker."""


@cache
def _written_args(op_name: str, overload_name: str) -> tuple[tuple[int, bool], ...]:
    """Return the arguments that an operator writes, from its schema.

    Args:
        op_name: Qualified ATen operator name.
        overload_name: Overload name string.

    Returns:
        ``(index, is_out)`` for each written argument. ``is_out`` marks ``out=`` arguments.
    """
    if op_name in _COPY_FROM_OPS:
        # The schema of these internal operators does not mark ``dst`` as written.
        return ((1, False),)
    try:
        schema = _resolve_cpu_op(op_name, overload_name)._schema
    except (AttributeError, RuntimeError):
        return ()
    return tuple(
        (idx, bool(arg.is_out))
        for idx, arg in enumerate(schema.arguments)
        if arg.is_out or (arg.alias_info is not None and arg.alias_info.is_write)
    )


@cache
def _is_pointwise(op_name: str, overload_name: str) -> bool:
    """Return whether an operator works on each element, so its result has the broadcast shape.

    Args:
        op_name: Qualified ATen operator name.
        overload_name: Overload name string.

    Returns:
        ``True`` for an operator such as ``where`` or ``mul``.
    """
    try:
        return torch.Tag.pointwise in _resolve_cpu_op(op_name, overload_name).tags
    except (AttributeError, RuntimeError):
        return False


def _collect_densor_tensors(obj: Any, out: list[torch.Tensor]) -> None:
    """Append every non-empty densor tensor in nested arguments to ``out``.

    Args:
        obj: Argument value or nested list or tuple.
        out: Destination list.
    """
    if _is_densor(obj):
        if obj.numel() > 0:
            out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_densor_tensors(item, out)


class _AlignmentMixin(_CollectivesOpsMixin):
    """Move operands to the worker that holds the weights before a native handler runs."""

    def _alignment_active(self) -> bool:
        """Return whether operations can need operands from another worker.

        Returns:
            ``True`` when a tensor is pinned and the cluster has two or more workers.
        """
        cluster = self._cluster
        return self._has_pinned and cluster is not None and len(cluster.workers) > 1

    def _drop_replicas(self, storage_ids: list[int]) -> None:
        """Drop cached copies of storages that an operation writes.

        Args:
            storage_ids: Identifiers of the written storages.
        """
        for sid in storage_ids:
            entry = self._storages.get(sid)
            if entry is not None:
                self._note_write(entry)

    def _finish_writes(self) -> None:
        """Drop the replicas of written storages after the write is queued.

        Another thread can copy a storage just before the write is queued. The second drop makes
        sure that this old copy is not used later.
        """
        depth = getattr(self._tls, "dispatch_depth", 0)
        written: dict[int, list[int]] | None = getattr(self._tls, "written", None)
        if written:
            self._drop_replicas(written.pop(depth, []))
        if depth <= 1 and getattr(self._tls, "new_storages", None):
            self._tls.new_storages = set()

    def _choose_home_worker(
        self,
        tensors: list[torch.Tensor],
        entries: list[StorageEntry],
        targets: list[torch.Tensor],
        *,
        expands: bool,
    ) -> int | None:
        """Choose the worker that runs an operation and update the stage worker.

        Args:
            tensors: Densor operands that are read or written in place.
            entries: Storage entry of each tensor in ``tensors``.
            targets: Tensors that the operation writes in place.
            expands: Whether small operands give a large result on one worker.

        Returns:
            Worker index, or ``None`` to run the handler with the current layout.
        """
        pinned = [e for e in entries if e.pinned]
        if pinned:
            self._set_stage(max(pinned, key=lambda e: e.nbytes).shards[0].worker_idx)
        if targets:
            goal = sum(t.numel() * t.element_size() for t in targets)
            if any(len(e.shards) > 1 and t.numel() * t.element_size() > goal for t, e in zip(tensors, entries, strict=True)):
                # Each worker reduces its part of a large split tensor, and only the results move.
                return None
            shards = [sh for t in targets for sh in self._get_entry(t).shards]
            workers = {int(sh.worker_idx) for sh in shards}
            return workers.pop() if len(workers) == 1 and len(shards) == len(targets) else None
        stage = self._stage_worker()
        if pinned:
            return stage
        sizes = [min(t.numel() * t.element_size(), e.nbytes) for t, e in zip(tensors, entries, strict=True)]
        homes = [int(e.shards[0].worker_idx) if len(e.shards) == 1 else None for e in entries]
        if stage is not None and expands:
            # The small operands cross the link, and not the large result.
            return stage
        if all(e is entries[0] for e in entries):
            whole = tensors[0].numel() == _num_elements(entries[0].base_shape)
            if whole and homes[0] is not None and stage is not None and entries[0].next_stage == stage:
                return stage
            return homes[0]
        if None in homes:
            # Do not collect a large split tensor, such as an embedding table, on one worker.
            split = max(n for n, home in zip(sizes, homes, strict=True) if home is None)
            whole = [(n, home == stage, home) for n, home in zip(sizes, homes, strict=True) if home is not None]
            candidates = [item for item in whole if item[0] >= split]
            # The autograd thread has no stage, so the largest operand decides there.
            return max(candidates, key=lambda item: (item[1], item[0]))[2] if candidates else None

        def _bytes_to_move(worker: int) -> int:
            """Return the operand bytes that ``worker`` does not hold yet."""
            return sum(
                n
                for n, home, e in zip(sizes, homes, entries, strict=True)
                if home != worker and not any(key[0] == worker for key in list(e.replicas))
            )

        cost = {home: _bytes_to_move(home) for home in homes if home is not None}
        cheapest = min(cost, key=lambda w: cost[w])
        if stage in cost and cost[stage] <= max(_SMALL_MOVE_BYTES, _STAGE_PREFERENCE * cost[cheapest]):
            return stage
        return cheapest

    def _expands(
        self,
        op_name: str,
        overload_name: str,
        tensors: list[torch.Tensor],
        entries: list[StorageEntry],
        outputs: list[torch.Tensor],
    ) -> bool:
        """Return whether small operands give a large result on one worker.

        *Example:* ``torch.where(mask, scale, 0)`` gives 8.6 MB in ``bfloat16`` from a mask with 1,047 tokens and a row
        with 4,096 numbers.

        Args:
            op_name: Qualified ATen operator name.
            overload_name: Overload name string.
            tensors: Operands of the operation.
            entries: Storage entry of each operand. An expanded view moves only its stored values.
            outputs: Output buffers. An operator without ``out=`` has none.

        Returns:
            ``True`` when all operands together are a small move, and the result is not. A result that is
            split over the workers does not count, because it stays split. A buffer that already has values
            does not count either, because it stays on its worker.
        """
        if sum(min(t.numel() * t.element_size(), e.nbytes) for t, e in zip(tensors, entries, strict=True)) > _SMALL_MOVE_BYTES:
            return False
        if outputs:
            held = [self._get_entry(t) for t in outputs]
            return all(self._is_new(e) for e in held) and any(
                t.numel() * t.element_size() > _SMALL_MOVE_BYTES and len(e.shards) == 1
                for t, e in zip(outputs, held, strict=True)
            )
        if len(tensors) < 2 or not _is_pointwise(op_name, overload_name):
            return False
        try:
            shape = tuple(torch.broadcast_shapes(*(t.shape for t in tensors)))
        except RuntimeError:
            return False
        size = _num_elements(shape) * max(t.element_size() for t in tensors)
        return size > _SMALL_MOVE_BYTES and len(self._plan_shards(shape)) == 1

    def _is_fixed_target(self, out: torch.Tensor, is_out: bool, reads: list[torch.Tensor]) -> bool:
        """Return whether a written tensor must stay on its worker.

        PyTorch sends some in-place operations as ``out=`` calls, for example ``a.add_(b)`` as
        ``add(a, b, out=a)``. A fresh output buffer can move, but such a tensor cannot. PyTorch also
        copies into a fresh buffer, for example in ``x.float()``. This buffer moves only if it is split.

        Args:
            out: Tensor that the operation writes.
            is_out: Whether ``out`` is an ``out=`` argument.
            reads: Tensors that the operation reads.

        Returns:
            ``True`` when ``out`` is pinned, is a partial view, shares storage with a read operand, or
            is a view with another layout of a storage that already has values.
        """
        try:
            entry = self._get_entry(out)
            return (
                not (is_out or (len(entry.shards) > 1 and self._is_new(entry)))
                or entry.pinned
                or out.numel() < _num_elements(entry.base_shape)
                or not (self._is_new(entry) or self._is_base_view(out, entry))
                or any(self._get_entry(t) is entry for t in reads)
            )
        except KeyError:
            return not is_out

    def _is_new(self, entry: StorageEntry) -> bool:
        """Return whether a storage was allocated after the last operation of this thread.

        Args:
            entry: Storage entry to check.

        Returns:
            ``True`` for a storage without values, such as the output buffer of the current operation.
        """
        return entry.storage_id in getattr(self._tls, "new_storages", ())

    def _result_grows(self, tensors: list[torch.Tensor], outputs: list[torch.Tensor]) -> bool:
        """Return whether an output is much larger than each operand.

        Args:
            tensors: Operands of the operation.
            outputs: New output buffers.

        Returns:
            ``True`` when an even part of an output is larger than the largest operand.
        """
        largest = max(t.numel() * t.element_size() for t in tensors)
        workers = len(self._get_cluster().workers)
        return any(t.numel() * t.element_size() > workers * largest for t in outputs)

    def _place_output(self, out: torch.Tensor, worker_idx: int) -> None:
        """Allocate a new output buffer again on the worker that runs the operation.

        Some handlers cannot do this. For example, PyTorch gives the result of an operation on a
        transposed tensor a transposed buffer, and most handlers replace only the default layout.

        Args:
            out: New tensor passed as ``out=``.
            worker_idx: Worker that runs the operation.
        """
        entry = self._get_entry(out)
        on_worker = len(entry.shards) == 1 and int(entry.shards[0].worker_idx) == worker_idx
        if on_worker or not self._is_new(entry):
            return
        shards = self._plan_shards(entry.base_shape, worker_idx=worker_idx)
        self._register_entry(entry.storage_id, entry.base_shape, entry.dtype_name, shards)
        self._alloc_shards(entry.storage_id, entry.base_shape, entry.dtype_name, shards)

    def _remember_replica(
        self, entry: StorageEntry, key: ReplicaKey, replica: torch.Tensor, state: tuple[int, int]
    ) -> None:
        """Cache a replica on its source until the stage ends.

        The replica is not cached when the source was written, or the stage ended, during the copy.

        Args:
            entry: Storage entry of the source.
            key: Replica cache key.
            replica: Copy on another worker.
            state: Stage epoch and write count of the source before the copy started.
        """
        with self._replica_lock:
            if state != (self._stage_epoch, entry.writes):
                return
            if key[1] is not None:
                # A long-lived table can be sliced at a new offset for each token.
                slices = [k for k in entry.replicas if k[1] is not None]
                for old_key in slices[: max(0, len(slices) - _MAX_SLICE_REPLICAS + 1)]:
                    del entry.replicas[old_key]
            if not entry.replicas:
                if len(self._replicated) >= _REPLICATED_PRUNE_LEN:
                    self._replicated = [r for r in self._replicated if (live := r()) is not None and live.replicas]
                self._replicated.append(weakref.ref(entry))
            entry.replicas[key] = replica

    def _align_operands(self, op_name: str, overload_name: str, args: tuple[Any, ...]) -> tuple[Any, ...]:
        """Move the operands of an operation to one worker when pinned tensors are in use.

        Args:
            op_name: Qualified ATen operator name.
            overload_name: Overload name string.
            args: Boxed operator arguments.

        Returns:
            Arguments with the moved operands replaced. Written arguments are never replaced.
        """
        if not self._alignment_active():
            return args
        self._check_async_failures()
        written = _written_args(op_name, overload_name or "default")
        outs: list[torch.Tensor] = []
        for idx, _is_out in written:
            if idx < len(args):
                _collect_densor_tensors(args[idx], outs)
        written_ids = [int(self._c_mod.storage_id(t)) for t in outs]
        if written_ids:
            self._drop_replicas(written_ids)
            if getattr(self._tls, "written", None) is None:
                self._tls.written = {}
            self._tls.written[getattr(self._tls, "dispatch_depth", 0)] = written_ids
        written_idx = {idx for idx, _ in written}
        reads: list[torch.Tensor] = []
        for idx, arg in enumerate(args):
            if idx not in written_idx:
                _collect_densor_tensors(arg, reads)
        targets: list[torch.Tensor] = []
        outputs: list[torch.Tensor] = []
        for idx, is_out in written:
            if idx < len(args):
                outs = []
                _collect_densor_tensors(args[idx], outs)
                for t in outs:
                    (targets if self._is_fixed_target(t, is_out, reads) else outputs).append(t)
        tensors = reads + targets
        if not tensors:
            return args
        try:
            entries = [self._get_entry(t) for t in tensors]
        except KeyError:
            return args
        expands = (
            not targets
            and self._stage_worker() is not None
            and not any(e.pinned for e in entries)
            and self._expands(op_name, overload_name or "default", tensors, entries, outputs)
        )
        home = self._choose_home_worker(tensors, entries, targets, expands=expands)
        if home is None:
            return args
        sources = tensors
        if op_name in _COPY_OPS:
            # One stored row can give each row of a copy, for example in ``x.expand(1000, 4).clone()``.
            sources = [t[:1] if t.ndim > 0 and t.stride(0) == 0 else t for t in tensors]
        if not targets and not any(e.pinned for e in entries) and self._result_grows(sources, outputs):
            # Joined rows, repeated rows, or an outer product can be too large for one worker.
            if any(len(e.shards) > 1 for e in entries):
                return args
            outputs = []
        for t in outputs:
            self._place_output(t, home)
        moved: dict[int, torch.Tensor] = {}
        for t in reads:
            shards = self._get_entry(t).shards
            if id(t) not in moved and (len(shards) != 1 or int(shards[0].worker_idx) != home):
                moved[id(t)] = self._tensor_on_worker(t, home)
        if not moved:
            return args
        # A read operand can share its storage with a written one.
        self._drop_replicas(written_ids)
        if op_name in _COPY_OPS:
            # An explicit copy already keeps the values on the destination worker. The other operations
            # of a stage still need its input.
            for t in reads:
                entry = self._get_entry(t)
                if entry.next_stage != home:
                    with self._replica_lock:
                        entry.replicas.clear()
        return tuple(
            arg if idx in written_idx else _map_nested(arg, lambda t: moved.get(id(t), t))
            for idx, arg in enumerate(args)
        )

    def _enter_stage(self, x: Any, worker_idx: int) -> None:
        """Make a worker the stage worker, and mark the input of its next module.

        Without the mark, each operation that uses only the input runs on the previous worker. The
        input and the result of these operations then both cross the link. A marked input moves when
        an operation reads all of it, and the operations of the stage share this replica.

        Args:
            x: First argument of the module.
            worker_idx: Worker that holds the weights of the module.
        """
        if not self._alignment_active():
            return
        self._set_stage(worker_idx)
        if _is_densor(x) and x.numel() > 0:
            with contextlib.suppress(KeyError):
                self._get_entry(x).next_stage = worker_idx

    def _tensor_on_worker(self, t: torch.Tensor, worker_idx: int) -> torch.Tensor:
        """Return a copy of ``t`` on one worker, from the replica cache when possible.

        Args:
            t: Source densor tensor or view.
            worker_idx: Destination worker index.

        Returns:
            Tensor with the shape and values of ``t`` on ``worker_idx``.
        """
        entry = self._rebind_if_resized(t, self._get_entry(t))
        if dtype_to_name(t.dtype) != entry.dtype_name:
            return t
        state = (self._stage_epoch, entry.writes)
        size, stride, offset = tuple(t.size()), tuple(t.stride()), int(t.storage_offset())
        base_key: ReplicaKey = (worker_idx, None)
        base = entry.replicas.get(base_key)
        # An expanded view repeats elements, so its size alone does not show what it covers.
        part_size = tuple(1 if st == 0 else n for n, st in zip(size, stride, strict=True))
        if base is None and _num_elements(part_size) >= _num_elements(entry.base_shape):
            base_stride = [_num_elements(entry.base_shape[dim + 1 :]) for dim in range(len(entry.base_shape))]
            base = self._copy_to_worker(t.detach().as_strided(entry.base_shape, base_stride, 0), worker_idx)
            self._remember_replica(entry, base_key, base, state)
        if base is not None:
            return base if self._is_base_view(t, entry) else base.as_strided(size, stride, offset)
        key: ReplicaKey = (worker_idx, (part_size, stride, offset))
        part = entry.replicas.get(key)
        if part is None:
            part = self._copy_to_worker(t.detach().as_strided(part_size, stride, offset), worker_idx)
            self._remember_replica(entry, key, part, state)
        return part if part_size == size else part.expand(size)
