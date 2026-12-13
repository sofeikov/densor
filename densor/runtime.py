"""Distributed PrivateUse1 runtime, shard registry, and ATen dispatcher for densor."""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import itertools
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

import torch

from .client import ClusterClient
from .protocol import dtype_to_name, name_to_dtype, pack_tensor, unpack_tensor


@dataclass
class ShardSpec:
    worker_idx: int
    shard_id: int
    start: int
    end: int


@dataclass
class StorageEntry:
    storage_id: int
    base_shape: tuple[int, ...]
    dtype_name: str
    shards: list[ShardSpec]
    nbytes: int


def _num_elements(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def _dtype_nbytes(dtype_name: str) -> int:
    return torch.empty((), dtype=name_to_dtype(dtype_name)).element_size()


def _normalize_dims(dim: list[int] | tuple[int, ...] | int | None, ndim: int) -> list[int] | None:
    if dim is None:
        return None
    if isinstance(dim, int):
        dims = [dim]
    else:
        dims = list(dim)
    return [(d % ndim) if ndim > 0 else d for d in dims]


def discover_endpoints() -> list[dict[str, Any]]:
    """Discover worker endpoints from DENSOR_WORKERS env var or ~/.densor/cluster.json."""
    env_val = os.environ.get("DENSOR_WORKERS", "").strip()
    if env_val:
        if env_val.startswith("["):
            data = json.loads(env_val)
            return [{"name": e.get("name", f"{e['host']}:{e['port']}"), "host": e["host"], "port": int(e["port"])} for e in data]
        endpoints: list[dict[str, Any]] = []
        for item in env_val.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" in item:
                name, hostport = item.split("=", 1)
            else:
                name, hostport = item, item
            host, port_str = hostport.rsplit(":", 1)
            endpoints.append({"name": name.strip(), "host": host.strip(), "port": int(port_str)})
        if endpoints:
            return endpoints

    cfg_path = Path(os.environ.get("DENSOR_CLUSTER_FILE", str(Path.home() / ".densor" / "cluster.json")))
    if cfg_path.exists():
        raw = json.loads(cfg_path.read_text())
        workers = raw["workers"] if isinstance(raw, dict) else raw
        if workers:
            return [
                {"name": w.get("name", f"{w['host']}:{w['port']}"), "host": w["host"], "port": int(w["port"])}
                for w in workers
            ]

    return [{"name": "local-worker", "host": "127.0.0.1", "port": 7701}]


def _resolve_cpu_op(op_name: str, overload_name: str) -> Any:
    if "::" in op_name:
        ns, fn = op_name.split("::", 1)
    else:
        ns, fn = "aten", op_name
    ns_obj = getattr(torch.ops, ns)
    packet = getattr(ns_obj, fn)
    ov = overload_name or "default"
    return getattr(packet, ov)


def _is_densor(obj: Any) -> bool:
    return isinstance(obj, torch.Tensor) and obj.device.type == "densor"


def _map_nested(obj: Any, fn: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if isinstance(obj, tuple):
        return tuple(_map_nested(x, fn) for x in obj)
    if isinstance(obj, list):
        return [_map_nested(x, fn) for x in obj]
    return obj


def _collect_written_pairs(
    orig_val: Any,
    cpu_val: Any,
    pairs: list[tuple[torch.Tensor, torch.Tensor]],
) -> None:
    """Collect (densor_tensor, cpu_tensor) pairs recursively across list/tuple args."""
    if _is_densor(orig_val) and isinstance(cpu_val, torch.Tensor):
        pairs.append((orig_val, cpu_val))
    elif isinstance(orig_val, (list, tuple)) and isinstance(cpu_val, (list, tuple)):
        for orig_item, cpu_item in zip(orig_val, cpu_val):
            _collect_written_pairs(orig_item, cpu_item, pairs)


class DensorRuntime:
    """Manages distributed storage shards, GC sweeping, and ATen execution."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._storages: dict[int, StorageEntry] = {}
        self._shard_counter = itertools.count(1)
        self._cluster: ClusterClient | None = None
        self._endpoints: list[dict[str, Any]] | None = None
        self._current_device = 0
        self._closed = False
        self._sweeper_started = False
        self._c_mod: Any = None

    def bind_c_module(self, c_mod: Any) -> None:
        self._c_mod = c_mod

    def connect(self, endpoints: list[dict[str, Any]] | None = None) -> ClusterClient:
        with self._lock:
            if endpoints is not None:
                if self._cluster is not None:
                    self._cluster.close()
                self._endpoints = endpoints
                self._cluster = ClusterClient(endpoints)
            elif self._cluster is None:
                self._endpoints = discover_endpoints()
                self._cluster = ClusterClient(self._endpoints)

            if not self._sweeper_started:
                self._sweeper_started = True
                t = threading.Thread(target=self._gc_sweeper_loop, name="densor-gc", daemon=True)
                t.start()
            return self._cluster

    def _get_cluster(self) -> ClusterClient:
        if self._cluster is None:
            return self.connect()
        return self._cluster

    def _gc_sweeper_loop(self) -> None:
        while not self._closed:
            time.sleep(0.05)
            if self._closed:
                break
            try:
                self.sweep_freed()
            except Exception:
                pass

    def sweep_freed(self) -> int:
        if self._closed or self._c_mod is None or self._cluster is None:
            return 0
        freed_ids = self._c_mod.drain_freed_storage_ids()
        if not freed_ids:
            return 0

        by_worker: dict[int, list[int]] = {}
        with self._lock:
            for sid in freed_ids:
                entry = self._storages.pop(int(sid), None)
                if entry is None:
                    continue
                for sh in entry.shards:
                    by_worker.setdefault(sh.worker_idx, []).append(sh.shard_id)

        if not by_worker:
            return 0

        cluster = self._get_cluster()
        tasks = [
            (w_idx, (lambda sids: lambda w: w.call({"cmd": "FREE", "shard_ids": sids}))(shard_ids))
            for w_idx, shard_ids in by_worker.items()
        ]
        cluster.map_subset(tasks)
        return sum(len(v) for v in by_worker.values())

    def shutdown(self) -> None:
        try:
            self.sweep_freed()
        except Exception:
            pass
        self._closed = True
        try:
            if self._cluster is not None:
                self._cluster.close()
        except Exception:
            pass

    def _plan_shards(self, shape: tuple[int, ...]) -> list[ShardSpec]:
        cluster = self._get_cluster()
        n_workers = len(cluster.workers)
        if len(shape) >= 1 and shape[0] >= n_workers and n_workers > 1:
            total = int(shape[0])
            base = total // n_workers
            rem = total % n_workers
            shards: list[ShardSpec] = []
            cursor = 0
            for w_idx in range(n_workers):
                length = base + (1 if w_idx < rem else 0)
                shards.append(
                    ShardSpec(
                        worker_idx=w_idx,
                        shard_id=next(self._shard_counter),
                        start=cursor,
                        end=cursor + length,
                    )
                )
                cursor += length
            return shards

        return [
            ShardSpec(
                worker_idx=0,
                shard_id=next(self._shard_counter),
                start=0,
                end=int(shape[0]) if len(shape) >= 1 else 0,
            )
        ]

    def _register_entry(self, storage_id: int, shape: tuple[int, ...], dtype_name: str, shards: list[ShardSpec]) -> StorageEntry:
        nbytes = _num_elements(shape) * _dtype_nbytes(dtype_name)
        entry = StorageEntry(
            storage_id=storage_id,
            base_shape=shape,
            dtype_name=dtype_name,
            shards=shards,
            nbytes=nbytes,
        )
        old_entry: StorageEntry | None = None
        with self._lock:
            old_entry = self._storages.get(storage_id)
            self._storages[storage_id] = entry

        if old_entry is not None and old_entry.shards:
            by_worker: dict[int, list[int]] = {}
            for sh in old_entry.shards:
                by_worker.setdefault(sh.worker_idx, []).append(sh.shard_id)
            cluster = self._get_cluster()
            tasks = [
                (w_idx, (lambda sids: lambda w: w.call({"cmd": "FREE", "shard_ids": sids}))(sids))
                for w_idx, sids in by_worker.items()
            ]
            cluster.map_subset(tasks)

        return entry

    def _shard_shape(self, base_shape: tuple[int, ...], shard: ShardSpec) -> tuple[int, ...]:
        if len(base_shape) == 0:
            return ()
        return (shard.end - shard.start,) + base_shape[1:]

    def on_alloc(self, storage_id: int, shape: list[int], dtype_name: str) -> None:
        self.sweep_freed()
        shape_t = tuple(int(d) for d in shape)
        shards = self._plan_shards(shape_t)
        self._register_entry(int(storage_id), shape_t, dtype_name, shards)
        cluster = self._get_cluster()

        tasks = []
        for sh in shards:
            sh_shape = list(self._shard_shape(shape_t, sh))
            tasks.append(
                (
                    sh.worker_idx,
                    (lambda sid, shp, dt: lambda w: w.call(
                        {"cmd": "ALLOC_EMPTY", "shard_id": sid, "shape": shp, "dtype": dt}
                    ))(sh.shard_id, sh_shape, dtype_name),
                )
            )
        cluster.map_subset(tasks)

    def _get_entry(self, t: torch.Tensor) -> StorageEntry:
        sid = int(self._c_mod.storage_id(t))
        with self._lock:
            entry = self._storages.get(sid)
        if entry is None:
            raise KeyError(f"Unknown densor storage_id={sid}")
        return entry

    def _is_base_view(self, t: torch.Tensor, entry: StorageEntry) -> bool:
        return (
            tuple(t.shape) == entry.base_shape
            and t.storage_offset() == 0
            and t.is_contiguous()
            and dtype_to_name(t.dtype) == entry.dtype_name
        )

    def _gather_base_cpu(self, entry: StorageEntry) -> torch.Tensor:
        cluster = self._get_cluster()
        tasks = [
            (sh.worker_idx, (lambda sid: lambda w: w.call({"cmd": "GET", "shard_id": sid}))(sh.shard_id))
            for sh in entry.shards
        ]
        results = cluster.map_subset(tasks)
        if len(results) == 1:
            resp, raw = results[0]
            return unpack_tensor(raw, resp["shape"], resp["dtype"])
        parts = [unpack_tensor(raw, resp["shape"], resp["dtype"]) for resp, raw in results]
        return torch.cat(parts, dim=0)

    def _gather_cpu_tensor(self, t: torch.Tensor) -> torch.Tensor:
        entry = self._get_entry(t)
        base_cpu = self._gather_base_cpu(entry)
        if self._is_base_view(t, entry):
            return base_cpu
        # View may interpret raw storage with matching or reinterpreted dtype
        dt = t.dtype
        if dtype_to_name(dt) != entry.dtype_name:
            base_cpu = base_cpu.view(dt)
        return base_cpu.as_strided(tuple(t.size()), tuple(t.stride()), int(t.storage_offset()))

    def _scatter_base_cpu(self, entry: StorageEntry, cpu_tensor: torch.Tensor) -> None:
        cluster = self._get_cluster()
        src = cpu_tensor.detach().to("cpu").contiguous()
        if len(entry.shards) == 1:
            sh = entry.shards[0]
            raw = pack_tensor(src)
            cluster.map_subset([
                (
                    sh.worker_idx,
                    lambda w: w.call(
                        {"cmd": "PUT", "shard_id": sh.shard_id, "shape": list(src.shape), "dtype": dtype_to_name(src.dtype)},
                        raw,
                    ),
                )
            ])
            return

        tasks = []
        for sh in entry.shards:
            sl = src[sh.start : sh.end]
            raw = pack_tensor(sl)
            tasks.append(
                (
                    sh.worker_idx,
                    (lambda sid, shp, dt, buf: lambda w: w.call(
                        {"cmd": "PUT", "shard_id": sid, "shape": shp, "dtype": dt},
                        buf,
                    ))(sh.shard_id, list(sl.shape), dtype_to_name(sl.dtype), raw),
                )
            )
        cluster.map_subset(tasks)

    def _wrap_shards(self, shape: tuple[int, ...], dtype: torch.dtype, shards: list[ShardSpec]) -> torch.Tensor:
        t = self._c_mod.make_empty_unmaterialized(list(shape), dtype)
        sid = int(self._c_mod.storage_id(t))
        self._register_entry(sid, shape, dtype_to_name(dtype), shards)
        return t

    def _wrap_cpu_tensor(self, cpu_tensor: torch.Tensor) -> torch.Tensor:
        src = cpu_tensor.detach().to("cpu").contiguous()
        shape_t = tuple(int(d) for d in src.shape)
        shards = self._plan_shards(shape_t)
        t = self._wrap_shards(shape_t, src.dtype, shards)
        entry = self._get_entry(t)
        self._scatter_base_cpu(entry, src)
        return t

    def _make_matching_shards(self, ref_entry: StorageEntry) -> list[ShardSpec]:
        return [
            ShardSpec(
                worker_idx=sh.worker_idx,
                shard_id=next(self._shard_counter),
                start=sh.start,
                end=sh.end,
            )
            for sh in ref_entry.shards
        ]

    def _shards_match_split(self, a_shards: list[ShardSpec], b_shards: list[ShardSpec]) -> bool:
        return len(a_shards) == len(b_shards) and all(
            sa.worker_idx == sb.worker_idx and sa.start == sb.start and sa.end == sb.end
            for sa, sb in zip(a_shards, b_shards)
        )

    def _resolve_out_shards(
        self,
        ref_entry: StorageEntry,
        out: torch.Tensor,
        expected_shape: tuple[int, ...],
        expected_dtype: torch.dtype,
    ) -> list[ShardSpec] | None:
        if not _is_densor(out) or out.dtype != expected_dtype:
            return None
        out_entry = self._get_entry(out)
        if tuple(out.shape) != expected_shape:
            if out.storage_offset() != 0:
                return None
            out.resize_(list(expected_shape))
            new_shards = self._plan_shards(expected_shape)
            out_entry = self._register_entry(
                out_entry.storage_id,
                expected_shape,
                dtype_to_name(out.dtype),
                new_shards,
            )
        if not self._is_base_view(out, out_entry):
            return None
        if not self._shards_match_split(ref_entry.shards, out_entry.shards):
            return None
        return out_entry.shards

    # ---------- Native distributed ATen handlers ----------

    def _handle_copy_from(self, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        src_is_d = _is_densor(src)
        dst_is_d = _is_densor(dst)

        if src_is_d and not dst_is_d:
            cpu_val = self._gather_cpu_tensor(src)
            dst.copy_(cpu_val)
            return dst

        if not src_is_d and dst_is_d:
            dst_entry = self._get_entry(dst)
            src_cpu = src.detach().to("cpu")
            if self._is_base_view(dst, dst_entry):
                self._scatter_base_cpu(dst_entry, src_cpu.to(dtype=dst.dtype))
            else:
                base_cpu = self._gather_base_cpu(dst_entry)
                base_cpu.as_strided(tuple(dst.size()), tuple(dst.stride()), int(dst.storage_offset())).copy_(src_cpu)
                self._scatter_base_cpu(dst_entry, base_cpu)
            return dst

        if src_is_d and dst_is_d:
            src_entry = self._get_entry(src)
            dst_entry = self._get_entry(dst)
            if (
                self._is_base_view(src, src_entry)
                and self._is_base_view(dst, dst_entry)
                and src_entry.base_shape == dst_entry.base_shape
                and src_entry.dtype_name == dst_entry.dtype_name
                and len(src_entry.shards) == len(dst_entry.shards)
                and all(a.worker_idx == b.worker_idx and a.start == b.start and a.end == b.end for a, b in zip(src_entry.shards, dst_entry.shards))
            ):
                cluster = self._get_cluster()
                tasks = [
                    (
                        s_sh.worker_idx,
                        (lambda s_id, d_id: lambda w: w.call({"cmd": "COPY_SHARD", "src_id": s_id, "dst_id": d_id}))(
                            s_sh.shard_id, d_sh.shard_id
                        ),
                    )
                    for s_sh, d_sh in zip(src_entry.shards, dst_entry.shards)
                ]
                cluster.map_subset(tasks)
                return dst

            src_cpu = self._gather_cpu_tensor(src)
            if self._is_base_view(dst, dst_entry):
                self._scatter_base_cpu(dst_entry, src_cpu.to(dtype=dst.dtype))
            else:
                base_cpu = self._gather_base_cpu(dst_entry)
                base_cpu.as_strided(tuple(dst.size()), tuple(dst.stride()), int(dst.storage_offset())).copy_(src_cpu)
                self._scatter_base_cpu(dst_entry, base_cpu)
            return dst

        dst.copy_(src)
        return dst

    def _handle_to_copy(self, args: tuple[Any, ...]) -> torch.Tensor | None:
        self_t, dtype, _layout, device, _pin_memory, _non_blocking, _mem_fmt = args
        target_dev = device if device is not None else self_t.device
        target_dt = dtype if dtype is not None else self_t.dtype

        if target_dev.type != "densor":
            cpu_val = self._gather_cpu_tensor(self_t)
            return cpu_val.to(dtype=target_dt, device=target_dev)

        entry = self._get_entry(self_t)
        if self._is_base_view(self_t, entry):
            out_shards = self._make_matching_shards(entry)
            dt_name = dtype_to_name(target_dt)
            cluster = self._get_cluster()
            tasks = [
                (
                    in_sh.worker_idx,
                    (lambda in_id, out_id, dt: lambda w: w.call(
                        {"cmd": "UNARY", "in_id": in_id, "out_id": out_id, "op": "cast", "dtype": dt}
                    ))(in_sh.shard_id, out_sh.shard_id, dt_name),
                )
                for in_sh, out_sh in zip(entry.shards, out_shards)
            ]
            cluster.map_subset(tasks)
            return self._wrap_shards(entry.base_shape, target_dt, out_shards)
        return None

    def _handle_inplace_init(self, t: torch.Tensor, op: str, **kwargs: Any) -> torch.Tensor | None:
        entry = self._get_entry(t)
        if not self._is_base_view(t, entry):
            return None
        cluster = self._get_cluster()
        tasks = [
            (
                sh.worker_idx,
                (lambda sid: lambda w: w.call({"cmd": "INPLACE_INIT", "shard_id": sid, "op": op, **kwargs}))(sh.shard_id),
            )
            for sh in entry.shards
        ]
        cluster.map_subset(tasks)
        return t

    def _handle_unary(
        self,
        t: torch.Tensor,
        op: str,
        inplace: bool = False,
        out: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | None:
        entry = self._get_entry(t)
        if not self._is_base_view(t, entry):
            return None
        cluster = self._get_cluster()
        if inplace:
            out_shards = entry.shards
        elif out is not None:
            out_shards = self._resolve_out_shards(entry, out, entry.base_shape, t.dtype)
            if out_shards is None:
                return None
        else:
            out_shards = self._make_matching_shards(entry)
        tasks = [
            (
                in_sh.worker_idx,
                (lambda in_id, out_id: lambda w: w.call(
                    {"cmd": "UNARY", "in_id": in_id, "out_id": out_id, "op": op, "inplace": inplace, **kwargs}
                ))(in_sh.shard_id, out_sh.shard_id),
            )
            for in_sh, out_sh in zip(entry.shards, out_shards)
        ]
        cluster.map_subset(tasks)
        if inplace:
            return t
        if out is not None:
            return out
        return self._wrap_shards(entry.base_shape, t.dtype, out_shards)

    def _handle_binary(
        self,
        a: Any,
        b: Any,
        op: str,
        inplace: bool = False,
        alpha: Any = 1,
        threshold: Any = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if not _is_densor(a):
            return None
        a_entry = self._get_entry(a)
        if not self._is_base_view(a, a_entry):
            return None

        cluster = self._get_cluster()

        def _pick_out_shards() -> list[ShardSpec] | None:
            if inplace:
                return a_entry.shards
            if out is not None:
                return self._resolve_out_shards(a_entry, out, a_entry.base_shape, a.dtype)
            return self._make_matching_shards(a_entry)

        # Case 1: both are densor base views with matching shape, dtype, and shard split
        if _is_densor(b):
            b_entry = self._get_entry(b)
            if (
                self._is_base_view(b, b_entry)
                and a_entry.base_shape == b_entry.base_shape
                and a_entry.dtype_name == b_entry.dtype_name
                and self._shards_match_split(a_entry.shards, b_entry.shards)
            ):
                out_shards = _pick_out_shards()
                if out_shards is None:
                    return None
                tasks = [
                    (
                        sa.worker_idx,
                        (lambda aid, bid, oid: lambda w: w.call(
                            {
                                "cmd": "BINARY",
                                "a_id": aid,
                                "b_id": bid,
                                "out_id": oid,
                                "op": op,
                                "inplace": inplace,
                                "alpha": alpha,
                                "threshold": threshold,
                            }
                        ))(sa.shard_id, sb.shard_id, so.shard_id),
                    )
                    for sa, sb, so in zip(a_entry.shards, b_entry.shards, out_shards)
                ]
                cluster.map_subset(tasks)
                if inplace:
                    return a
                if out is not None:
                    return out
                return self._wrap_shards(a_entry.base_shape, a.dtype, out_shards)

            # Case 2: b is a 0-D scalar densor tensor broadcast onto sharded a
            if b.numel() == 1 and a.dtype == b.dtype:
                out_shards = _pick_out_shards()
                if out_shards is None:
                    return None
                b_cpu = self._gather_cpu_tensor(b)
                b_raw = pack_tensor(b_cpu)
                tasks = [
                    (
                        sa.worker_idx,
                        (lambda aid, oid: lambda w: w.call(
                            {
                                "cmd": "BINARY",
                                "a_id": aid,
                                "b_id": None,
                                "out_id": oid,
                                "op": op,
                                "inplace": inplace,
                                "alpha": alpha,
                                "b_shape": list(b_cpu.shape),
                                "b_dtype": dtype_to_name(b_cpu.dtype),
                            },
                            b_raw,
                        ))(sa.shard_id, so.shard_id),
                    )
                    for sa, so in zip(a_entry.shards, out_shards)
                ]
                cluster.map_subset(tasks)
                if inplace:
                    return a
                if out is not None:
                    return out
                return self._wrap_shards(a_entry.base_shape, a.dtype, out_shards)

        return None

    def _handle_reduce(
        self,
        t: torch.Tensor,
        op: str,
        dim: list[int] | int | None = None,
        keepdim: bool = False,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor | None:
        entry = self._get_entry(t)
        if not self._is_base_view(t, entry):
            return None

        norm_dims = _normalize_dims(dim, t.ndim)
        cluster = self._get_cluster()
        dt_str = dtype_to_name(dtype) if dtype is not None else None

        # Full reduction or reduction along dim 0
        if norm_dims is None or len(norm_dims) == 0 or 0 in norm_dims:
            if len(entry.shards) == 1:
                sh = entry.shards[0]
                resp, raw = cluster.map_subset([
                    (
                        sh.worker_idx,
                        lambda w: w.call(
                            {"cmd": "REDUCE", "in_id": sh.shard_id, "op": op, "dim": norm_dims, "keepdim": keepdim, "dtype": dt_str}
                        ),
                    )
                ])[0]
                return self._wrap_cpu_tensor(unpack_tensor(raw, resp["shape"], resp["dtype"]))

            # Reduce with keepdim=True if dim is specified so partials concatenate along dim 0
            worker_dim = norm_dims
            worker_keepdim = True if norm_dims is not None else False
            tasks = [
                (
                    sh.worker_idx,
                    (lambda sid: lambda w: w.call(
                        {"cmd": "REDUCE", "in_id": sid, "op": op, "dim": worker_dim, "keepdim": worker_keepdim, "dtype": dt_str}
                    ))(sh.shard_id),
                )
                for sh in entry.shards
            ]
            results = cluster.map_subset(tasks)
            partials = [unpack_tensor(raw, resp["shape"], resp["dtype"]) for resp, raw in results]
            if norm_dims is None:
                stacked = torch.stack(partials)
                if op == "sum":
                    res = stacked.sum(dtype=dtype)
                elif op == "amax":
                    res = stacked.amax()
                else:
                    res = stacked.amin()
            else:
                cat = torch.cat(partials, dim=0)
                if op == "sum":
                    res = cat.sum(dim=0, keepdim=keepdim, dtype=dtype)
                elif op == "amax":
                    res = cat.amax(dim=0, keepdim=keepdim)
                else:
                    res = cat.amin(dim=0, keepdim=keepdim)
                # Squeeze remaining dims > 0 that had keepdim=True on worker if keepdim is False
                if not keepdim:
                    for d in sorted((d for d in norm_dims if d != 0), reverse=True):
                        res = res.squeeze(d)
            return self._wrap_cpu_tensor(res)

        # Reduction NOT touching dim 0: output shards stay distributed!
        # Execute locally via REDUCE? Let's gather partial? Actually workers return bytes unless we add REDUCE_TO_SHARD,
        # which is trivial or just gather small dims. For now, return None for non-dim-0 reductions if not needed, or
        # better: for dim!=0 we can do REDUCE on workers and scatter or keep CPU fallback. Returning None falls back cleanly.
        return None

    def _handle_mm(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        bias: torch.Tensor | None = None,
        beta: Any = 1,
        alpha: Any = 1,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if not (_is_densor(a) and a.ndim == 2 and b.ndim == 2):
            return None
        a_entry = self._get_entry(a)
        if not self._is_base_view(a, a_entry):
            return None

        out_shape = (int(a.shape[0]), int(b.shape[1]))
        if out is not None:
            out_shards = self._resolve_out_shards(a_entry, out, out_shape, a.dtype)
            if out_shards is None:
                return None
        else:
            out_shards = self._make_matching_shards(a_entry)

        b_cpu = self._gather_cpu_tensor(b) if _is_densor(b) else b.detach().to("cpu")
        if b_cpu.dtype != a.dtype:
            b_cpu = b_cpu.to(a.dtype)
        b_raw = pack_tensor(b_cpu)

        bias_raw = b""
        bias_shape: list[int] | None = None
        bias_dtype: str | None = None
        op_kind = "mm"
        if bias is not None:
            op_kind = "addmm"
            bias_cpu = self._gather_cpu_tensor(bias) if _is_densor(bias) else bias.detach().to("cpu")
            if bias_cpu.dtype != a.dtype:
                bias_cpu = bias_cpu.to(a.dtype)
            # If bias is 2D with rows > 1, fall back to CPU so row-broadcasting stays exact
            if bias_cpu.ndim == 2 and bias_cpu.shape[0] > 1:
                return None
            bias_raw = pack_tensor(bias_cpu)
            bias_shape = list(bias_cpu.shape)
            bias_dtype = dtype_to_name(bias_cpu.dtype)

        payload = b_raw + bias_raw
        cluster = self._get_cluster()

        tasks = [
            (
                in_sh.worker_idx,
                (lambda aid, oid: lambda w: w.call(
                    {
                        "cmd": "MM",
                        "op": op_kind,
                        "a_id": aid,
                        "out_id": oid,
                        "b_shape": list(b_cpu.shape),
                        "b_dtype": dtype_to_name(b_cpu.dtype),
                        "b_nbytes": len(b_raw),
                        "bias_shape": bias_shape,
                        "bias_dtype": bias_dtype,
                        "bias_nbytes": len(bias_raw),
                        "beta": beta,
                        "alpha": alpha,
                    },
                    payload,
                ))(in_sh.shard_id, out_sh.shard_id),
            )
            for in_sh, out_sh in zip(a_entry.shards, out_shards)
        ]
        cluster.map_subset(tasks)
        if out is not None:
            return out
        return self._wrap_shards(out_shape, a.dtype, out_shards)

    # ---------- Main boxed fallback entrypoint ----------

    def on_fallback(self, op_name: str, overload_name: str, args: tuple[Any, ...]) -> Any:
        self.sweep_freed()

        # Copy operations
        if op_name == "aten::_copy_from":
            return self._handle_copy_from(args[0], args[1])

        if op_name == "aten::_copy_from_and_resize":
            src, dst = args[0], args[1]
            if _is_densor(dst):
                dst_entry = self._get_entry(dst)
                if tuple(dst.shape) != tuple(src.shape):
                    dst.resize_(list(src.shape))
                    shards = self._plan_shards(tuple(int(d) for d in src.shape))
                    # Free old shards and rebind
                    old_sid = dst_entry.storage_id
                    self._register_entry(old_sid, tuple(int(d) for d in src.shape), dtype_to_name(dst.dtype), shards)
                return self._handle_copy_from(src, dst)

        if op_name == "aten::_to_copy":
            res = self._handle_to_copy(args)
            if res is not None:
                return res

        if op_name == "aten::_local_scalar_dense":
            cpu_val = self._gather_cpu_tensor(args[0])
            return cpu_val.item()

        if op_name == "aten::equal":
            a_cpu = self._gather_cpu_tensor(args[0]) if _is_densor(args[0]) else args[0]
            b_cpu = self._gather_cpu_tensor(args[1]) if _is_densor(args[1]) else args[1]
            return bool(torch.equal(a_cpu, b_cpu))

        # In-place initializers
        if op_name == "aten::zero_":
            res = self._handle_inplace_init(args[0], "zero_")
            if res is not None:
                return res
        elif op_name == "aten::fill_" and overload_name == "Scalar":
            res = self._handle_inplace_init(args[0], "fill_", value=args[1])
            if res is not None:
                return res
        elif op_name == "aten::normal_":
            res = self._handle_inplace_init(args[0], "normal_", mean=args[1], std=args[2])
            if res is not None:
                return res
        elif op_name == "aten::uniform_":
            res = self._handle_inplace_init(args[0], "uniform_", a=args[1], b=args[2])
            if res is not None:
                return res

        # Unary distributed ops
        unary_map = {
            "aten::relu": ("relu", False),
            "aten::relu_": ("relu", True),
            "aten::neg": ("neg", False),
            "aten::neg_": ("neg", True),
            "aten::abs": ("abs", False),
            "aten::abs_": ("abs", True),
            "aten::exp": ("exp", False),
            "aten::exp_": ("exp", True),
            "aten::log": ("log", False),
            "aten::log_": ("log", True),
            "aten::sin": ("sin", False),
            "aten::sin_": ("sin", True),
            "aten::cos": ("cos", False),
            "aten::cos_": ("cos", True),
            "aten::tanh": ("tanh", False),
            "aten::tanh_": ("tanh", True),
            "aten::sigmoid": ("sigmoid", False),
            "aten::sigmoid_": ("sigmoid", True),
            "aten::sqrt": ("sqrt", False),
            "aten::sqrt_": ("sqrt", True),
            "aten::silu": ("silu", False),
        }
        if op_name in unary_map and overload_name in ("", "default", "out"):
            u_op, inplace = unary_map[op_name]
            out_arg = args[-1] if overload_name == "out" else None
            res = self._handle_unary(args[0], u_op, inplace=inplace, out=out_arg)
            if res is not None:
                return res
        elif op_name == "aten::gelu" and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_unary(args[0], "gelu", inplace=False, out=out_arg, approximate=args[1])
            if res is not None:
                return res
        elif op_name in ("aten::mul", "aten::mul_") and overload_name == "Scalar":
            res = self._handle_unary(args[0], "mul_scalar", inplace=op_name.endswith("_"), scalar=args[1])
            if res is not None:
                return res
        elif op_name in ("aten::add", "aten::add_") and overload_name == "Scalar":
            res = self._handle_unary(args[0], "add_scalar", inplace=op_name.endswith("_"), scalar=args[1], alpha=args[2])
            if res is not None:
                return res
        elif op_name in ("aten::sub", "aten::sub_") and overload_name == "Scalar":
            res = self._handle_unary(args[0], "sub_scalar", inplace=op_name.endswith("_"), scalar=args[1], alpha=args[2])
            if res is not None:
                return res
        elif op_name in ("aten::div", "aten::div_") and overload_name == "Scalar":
            res = self._handle_unary(args[0], "div_scalar", inplace=op_name.endswith("_"), scalar=args[1])
            if res is not None:
                return res
        elif op_name == "aten::pow" and overload_name in ("Tensor_Scalar", "Tensor_Scalar_out"):
            out_arg = args[2] if overload_name == "Tensor_Scalar_out" else None
            res = self._handle_unary(args[0], "pow_scalar", inplace=False, out=out_arg, scalar=args[1])
            if res is not None:
                return res
        elif op_name == "aten::clamp" and overload_name in ("", "default", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_unary(args[0], "clamp", inplace=False, out=out_arg, min=args[1], max=args[2])
            if res is not None:
                return res

        # Binary distributed ops
        if op_name in ("aten::add", "aten::add_") and overload_name in ("Tensor", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_binary(args[0], args[1], "add", inplace=op_name.endswith("_"), alpha=args[2], out=out_arg)
            if res is not None:
                return res
        elif op_name in ("aten::sub", "aten::sub_") and overload_name in ("Tensor", "out"):
            out_arg = args[3] if overload_name == "out" else None
            res = self._handle_binary(args[0], args[1], "sub", inplace=op_name.endswith("_"), alpha=args[2], out=out_arg)
            if res is not None:
                return res
        elif op_name in ("aten::mul", "aten::mul_") and overload_name in ("Tensor", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_binary(args[0], args[1], "mul", inplace=op_name.endswith("_"), out=out_arg)
            if res is not None:
                return res
        elif op_name in ("aten::div", "aten::div_") and overload_name in ("Tensor", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_binary(args[0], args[1], "div", inplace=op_name.endswith("_"), out=out_arg)
            if res is not None:
                return res
        elif op_name == "aten::threshold_backward" and overload_name in ("", "default", "grad_input"):
            out_arg = args[3] if overload_name == "grad_input" else None
            res = self._handle_binary(args[0], args[1], "threshold_backward", inplace=False, threshold=args[2], out=out_arg)
            if res is not None:
                return res

        # Reductions
        if op_name == "aten::sum" and overload_name in ("", "default"):
            res = self._handle_reduce(args[0], "sum", dim=None, keepdim=False, dtype=args[1])
            if res is not None:
                return res
        elif op_name == "aten::sum" and overload_name == "dim_IntList":
            res = self._handle_reduce(args[0], "sum", dim=args[1], keepdim=args[2], dtype=args[3])
            if res is not None:
                return res
        elif op_name == "aten::sum" and overload_name == "IntList_out":
            res = self._handle_reduce(args[0], "sum", dim=args[1], keepdim=args[2], dtype=args[3])
            if res is not None:
                out_t = args[4]
                if tuple(out_t.shape) != tuple(res.shape):
                    out_t.resize_(list(res.shape))
                    out_entry = self._get_entry(out_t)
                    new_shards = self._plan_shards(tuple(int(d) for d in res.shape))
                    self._register_entry(out_entry.storage_id, tuple(int(d) for d in res.shape), dtype_to_name(out_t.dtype), new_shards)
                return self._handle_copy_from(res, out_t)
        elif op_name == "aten::mean" and overload_name in ("", "default"):
            if args[0].numel() > 0:
                s = self._handle_reduce(args[0], "sum", dim=None, keepdim=False, dtype=args[1])
                if s is not None:
                    return s / args[0].numel()
        elif op_name == "aten::amax" and overload_name in ("", "default"):
            res = self._handle_reduce(args[0], "amax", dim=args[1], keepdim=args[2])
            if res is not None:
                return res
        elif op_name == "aten::amin" and overload_name in ("", "default"):
            res = self._handle_reduce(args[0], "amin", dim=args[1], keepdim=args[2])
            if res is not None:
                return res

        # Matmul
        if op_name == "aten::mm" and overload_name in ("", "default", "out"):
            out_arg = args[2] if overload_name == "out" else None
            res = self._handle_mm(args[0], args[1], out=out_arg)
            if res is not None:
                return res
        elif op_name == "aten::addmm" and overload_name in ("", "default", "out"):
            out_arg = args[5] if overload_name == "out" else None
            res = self._handle_mm(args[1], args[2], bias=args[0], beta=args[3], alpha=args[4], out=out_arg)
            if res is not None:
                return res

        # Universal CPU fallback for all remaining ~1,900 ATen ops
        return self._cpu_fallback(op_name, overload_name, args)

    def _write_back_cpu(self, dst: torch.Tensor, cpu_val: torch.Tensor) -> None:
        dst_entry = self._get_entry(dst)
        if tuple(dst.shape) != tuple(cpu_val.shape) and dst.storage_offset() == 0:
            dst.resize_(list(cpu_val.shape))
            new_shards = self._plan_shards(tuple(int(d) for d in cpu_val.shape))
            dst_entry = self._register_entry(
                dst_entry.storage_id,
                tuple(int(d) for d in cpu_val.shape),
                dtype_to_name(dst.dtype),
                new_shards,
            )
        if self._is_base_view(dst, dst_entry):
            self._scatter_base_cpu(dst_entry, cpu_val)
        else:
            base_cpu = self._gather_base_cpu(dst_entry)
            base_cpu.as_strided(tuple(dst.size()), tuple(dst.stride()), int(dst.storage_offset())).copy_(cpu_val)
            self._scatter_base_cpu(dst_entry, base_cpu)

    def _cpu_fallback(self, op_name: str, overload_name: str, args: tuple[Any, ...]) -> Any:
        cpu_fn = _resolve_cpu_op(op_name, overload_name)
        base_cache: dict[int, torch.Tensor] = {}
        tensor_cache: dict[int, torch.Tensor] = {}

        def _to_cpu(t: torch.Tensor) -> torch.Tensor:
            tid = id(t)
            cached = tensor_cache.get(tid)
            if cached is not None:
                return cached
            entry = self._get_entry(t)
            base_cpu = base_cache.get(entry.storage_id)
            was_cached = base_cpu is not None
            if base_cpu is None:
                base_cpu = self._gather_base_cpu(entry)
                base_cache[entry.storage_id] = base_cpu
            if self._is_base_view(t, entry):
                cpu_t = base_cpu.alias() if was_cached else base_cpu
            else:
                view_base = base_cpu.view(t.dtype) if dtype_to_name(t.dtype) != entry.dtype_name else base_cpu
                cpu_t = view_base.as_strided(tuple(t.size()), tuple(t.stride()), int(t.storage_offset()))
            tensor_cache[tid] = cpu_t
            return cpu_t

        cpu_args = _map_nested(args, lambda t: _to_cpu(t) if _is_densor(t) else t)

        schema = cpu_fn._schema
        pos_args: list[Any] = []
        kw_args: dict[str, Any] = {}
        written_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for s_arg, orig_val, cpu_val in zip(schema.arguments, args, cpu_args):
            if s_arg.kwarg_only:
                kw_args[s_arg.name] = cpu_val
            else:
                pos_args.append(cpu_val)
            is_write = bool(s_arg.is_out or (s_arg.alias_info is not None and s_arg.alias_info.is_write))
            if is_write:
                _collect_written_pairs(orig_val, cpu_val, written_pairs)

        out = cpu_fn(*pos_args, **kw_args)

        written_by_cpu_id: dict[int, torch.Tensor] = {}
        seen_written_orig_ids: set[int] = set()
        for orig_t, cpu_t in written_pairs:
            written_by_cpu_id.setdefault(id(cpu_t), orig_t)
            orig_id = id(orig_t)
            if orig_id not in seen_written_orig_ids:
                seen_written_orig_ids.add(orig_id)
                self._write_back_cpu(orig_t, cpu_t)

        # Map any returned CPU tensors that alias written inputs back to their densor tensors
        def _map_out(t: torch.Tensor) -> torch.Tensor:
            aliased = written_by_cpu_id.get(id(t))
            if aliased is not None:
                return aliased
            if t.device.type == "cpu":
                return self._wrap_cpu_tensor(t)
            return t

        return _map_nested(out, _map_out)

    # ---------- Introspection & memory stats ----------

    def memory_allocated(self, device: Any = None) -> int:
        self.sweep_freed()
        with self._lock:
            return sum(e.nbytes for e in self._storages.values())

    def cluster_info(self) -> list[dict[str, Any]]:
        self.sweep_freed()
        return self._get_cluster().info()

    def synchronize(self, device: Any = None) -> None:
        self.sweep_freed()
        self._get_cluster().synchronize()

    def empty_cache(self) -> None:
        self.sweep_freed()
        self._get_cluster().map_workers(lambda _idx, w: w.call({"cmd": "FREE", "shard_ids": []}))


RUNTIME = DensorRuntime()
