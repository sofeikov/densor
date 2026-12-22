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
            self._tls.stage_worker = int(max(pinned, key=lambda e: e.nbytes).shards[0].worker_idx)
        if targets:
            shards = [sh for t in targets for sh in self._get_entry(t).shards]
            workers = {int(sh.worker_idx) for sh in shards}
            return workers.pop() if len(workers) == 1 and len(shards) == len(targets) else None
        if pinned:
            return self._stage_worker()
        if len(tensors) < 2:
            return None
        single = [e for e in entries if len(e.shards) == 1]
        stage = self._stage_worker()
        on_stage = [e.nbytes for e in single if int(e.shards[0].worker_idx) == stage]
        if on_stage:
            # Do not collect a large split tensor, such as an embedding table, on one worker.
            split = [e.nbytes for e in entries if len(e.shards) > 1]
            return stage if max(split, default=0) <= max(on_stage) else None
        if len(single) != len(entries):
            return None
        return int(max(single, key=lambda e: e.nbytes).shards[0].worker_idx)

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
        if not entry.replicas:
            refs: list[weakref.ref[StorageEntry]] = self._tls.__dict__.setdefault("replicated", [])
            if len(refs) >= _REPLICATED_PRUNE_LEN:
                refs[:] = [ref for ref in refs if (live := ref()) is not None and live.replicas]
            refs.append(weakref.ref(entry))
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
