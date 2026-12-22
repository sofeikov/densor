"""Operand alignment that runs each operation on the worker holding its pinned weights."""

from __future__ import annotations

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

    def _drop_replicas(self, args: tuple[Any, ...], written: tuple[tuple[int, bool], ...]) -> None:
        """Drop cached copies of every storage that an operation writes.

        Args:
            args: Boxed operator arguments.
            written: Written arguments from :func:`_written_args`.
        """
        targets: list[torch.Tensor] = []
        for idx, _is_out in written:
            if idx < len(args):
                _collect_densor_tensors(args[idx], targets)
        for t in targets:
            with self._lock:
                entry = self._storages.get(int(self._c_mod.storage_id(t)))
            if entry is not None:
                entry.replicas.clear()

    def _choose_home_worker(
        self,
        tensors: list[torch.Tensor],
        entries: list[StorageEntry],
        targets: list[torch.Tensor],
    ) -> int | None:
        """Choose the worker that runs an operation and update the stage worker.

        Args:
            tensors: Densor operands that are read or written in place.
            entries: Storage entry of each tensor in ``tensors``.
            targets: Tensors that the operation writes in place.

        Returns:
            Worker index, or ``None`` to run the handler with the current layout.
        """
        pinned = [e for e in entries if e.pinned]
        if pinned:
            self._set_stage(max(pinned, key=lambda e: e.nbytes).shards[0].worker_idx)
        if targets:
            shards = [sh for t in targets for sh in self._get_entry(t).shards]
            workers = {int(sh.worker_idx) for sh in shards}
            return workers.pop() if len(workers) == 1 and len(shards) == len(targets) else None
        stage = self._stage_worker()
        if pinned:
            return stage
        if len(tensors) < 2:
            return None
        sizes = [min(t.numel() * t.element_size(), e.nbytes) for t, e in zip(tensors, entries, strict=True)]
        homes = [int(e.shards[0].worker_idx) if len(e.shards) == 1 else None for e in entries]
        if None in homes:
            # Do not collect a large split tensor, such as an embedding table, on one worker.
            split = max(n for n, home in zip(sizes, homes, strict=True) if home is None)
            on_stage = max((n for n, home in zip(sizes, homes, strict=True) if home == stage), default=-1)
            return stage if stage is not None and split <= on_stage else None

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

    def _is_fixed_out(self, out: torch.Tensor, reads: list[torch.Tensor]) -> bool:
        """Return whether an ``out=`` tensor must stay on its worker.

        PyTorch sends some in-place operations as ``out=`` calls, for example ``a.add_(b)`` as
        ``add(a, b, out=a)``. A fresh output buffer can move, but such a tensor cannot.

        Args:
            out: Tensor passed as ``out=``.
            reads: Tensors that the operation reads.

        Returns:
            ``True`` when ``out`` is pinned, is a partial view, or shares storage with a read operand.
        """
        try:
            entry = self._get_entry(out)
            return (
                entry.pinned
                or out.numel() < _num_elements(entry.base_shape)
                or any(self._get_entry(t) is entry for t in reads)
            )
        except KeyError:
            return False

    def _remember_replica(self, entry: StorageEntry, key: ReplicaKey, replica: torch.Tensor) -> None:
        """Cache a replica on its source until the stage ends.

        Args:
            entry: Storage entry of the source.
            key: Replica cache key.
            replica: Copy on another worker.
        """
        with self._replica_lock:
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
        cluster = self._cluster
        if not self._has_pinned or cluster is None or len(cluster.workers) < 2:
            return args
        written = _written_args(op_name, overload_name or "default")
        if written:
            self._drop_replicas(args, written)
        written_idx = {idx for idx, _ in written}
        reads: list[torch.Tensor] = []
        for idx, arg in enumerate(args):
            if idx not in written_idx:
                _collect_densor_tensors(arg, reads)
        targets: list[torch.Tensor] = []
        for idx, is_out in written:
            if idx < len(args):
                outs: list[torch.Tensor] = []
                _collect_densor_tensors(args[idx], outs)
                targets.extend(t for t in outs if not is_out or self._is_fixed_out(t, reads))
        tensors = reads + targets
        if not tensors:
            return args
        try:
            entries = [self._get_entry(t) for t in tensors]
        except KeyError:
            return args
        home = self._choose_home_worker(tensors, entries, targets)
        if home is None:
            return args
        moved: dict[int, torch.Tensor] = {}
        for t in reads:
            shards = self._get_entry(t).shards
            if id(t) not in moved and (len(shards) != 1 or int(shards[0].worker_idx) != home):
                moved[id(t)] = self._tensor_on_worker(t, home)
        if not moved:
            return args
        # A read operand can share its storage with a written one.
        self._drop_replicas(args, written)
        if op_name in _COPY_OPS:
            # An explicit copy already keeps the values on the destination worker.
            for t in reads:
                self._get_entry(t).replicas.clear()
        return tuple(
            arg if idx in written_idx else _map_nested(arg, lambda t: moved.get(id(t), t))
            for idx, arg in enumerate(args)
        )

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
        size, stride, offset = tuple(t.size()), tuple(t.stride()), int(t.storage_offset())
        base_key: ReplicaKey = (worker_idx, None)
        base = entry.replicas.get(base_key)
        if base is None and t.numel() >= _num_elements(entry.base_shape):
            base_stride = [_num_elements(entry.base_shape[dim + 1 :]) for dim in range(len(entry.base_shape))]
            base = self._copy_to_worker(t.detach().as_strided(entry.base_shape, base_stride, 0), worker_idx)
            self._remember_replica(entry, base_key, base)
        if base is not None:
            return base if self._is_base_view(t, entry) else base.as_strided(size, stride, offset)
        key: ReplicaKey = (worker_idx, (size, stride, offset))
        part = entry.replicas.get(key)
        if part is None:
            part = self._copy_to_worker(t, worker_idx)
            # A long-lived table can be sliced at a new offset for each token.
            slices = [k for k in list(entry.replicas) if k[1] is not None]
            for old_key in slices[: max(0, len(slices) - _MAX_SLICE_REPLICAS + 1)]:
                entry.replicas.pop(old_key, None)
            self._remember_replica(entry, key, part)
        return part

    def _copy_to_worker(self, src: torch.Tensor, worker_idx: int) -> torch.Tensor:
        """Copy a densor tensor or view to one worker, directly between workers if possible.

        Args:
            src: Source densor tensor or view.
            worker_idx: Destination worker index.

        Returns:
            New contiguous tensor on ``worker_idx``.
        """
        shape = tuple(int(d) for d in src.shape)
        views = self._resolve_shard_views(src)
        if views is not None and any(v["view"] is not None for v in views):
            # Pack the view on its own worker, so that only its elements move.
            packed = self._handle_to_copy((src, None, None, None, None, None, None))
            if packed is not None:
                src, views = packed, self._resolve_shard_views(packed)
        dst = self._wrap_shards(shape, src.dtype, self._plan_shards(shape, worker_idx=worker_idx))
        dst_entry = self._get_entry(dst)
        if views is None or not self._p2p_reshard_copy(src, dst, views, dst_entry):
            self._scatter_base_cpu(dst_entry, self._gather_cpu_tensor(src).contiguous())
        return dst
