"""Heterogeneous GPU worker daemon (CUDA / MPS / CPU) for densor."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import gc
import os
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch

from .protocol import dtype_to_name, name_to_dtype, pack_tensor, recv_frame, send_frame, unpack_tensor


def _select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _query_nvidia_smi() -> dict[str, int] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        if not out:
            return None
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 4:
            return {
                "smi_name": parts[0],
                "smi_used_bytes": int(parts[1]) * 1024 * 1024,
                "smi_total_bytes": int(parts[2]) * 1024 * 1024,
                "util_gpu": int(parts[3]),
            }
    except Exception:
        return None
    return None


def _query_ioreg_gpu() -> dict[str, int]:
    info: dict[str, int] = {}
    try:
        out = subprocess.check_output(
            ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
            text=True,
            timeout=2.0,
        )
        m_in_use = re.search(r'"In use system memory"=(\d+)', out)
        m_alloc = re.search(r'"Alloc system memory"=(\d+)', out)
        m_util = re.search(r'"Device Utilization %"=(\d+)', out)
        if m_in_use:
            info["ioreg_in_use"] = int(m_in_use.group(1))
        if m_alloc:
            info["ioreg_alloc"] = int(m_alloc.group(1))
        if m_util:
            info["util_gpu"] = int(m_util.group(1))
    except Exception:
        pass
    return info


def _get_mac_chip_name() -> str:
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
            timeout=1.0,
        ).strip()
        if out:
            return f"{out} (MPS)"
    except Exception:
        pass
    return "Apple Silicon GPU (MPS)"


def _query_host_ram() -> tuple[int, int]:
    """Return (used_bytes, total_bytes) of host RAM using stdlib-only OS probes."""
    try:
        if sys.platform == "darwin":
            total_b = int(
                subprocess.check_output(
                    ["sysctl", "-n", "hw.memsize"],
                    text=True,
                    timeout=1.0,
                ).strip()
            )
            page_size = int(
                subprocess.check_output(
                    ["sysctl", "-n", "hw.pagesize"],
                    text=True,
                    timeout=1.0,
                ).strip()
            )
            vm_out = subprocess.check_output(["vm_stat"], text=True, timeout=1.0)
            pages: dict[str, int] = {}
            for line in vm_out.splitlines():
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                m = re.search(r"(\d+)", v)
                if m:
                    pages[k.strip()] = int(m.group(1))
            used_pages = (
                pages.get("Pages active", 0)
                + pages.get("Pages wired down", 0)
                + pages.get("Pages occupied by compressor", 0)
            )
            used_b = min(max(used_pages * page_size, 0), total_b)
            return used_b, total_b

        if sys.platform.startswith("linux"):
            meminfo: dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if ":" not in line:
                        continue
                    k, v = line.split(":", 1)
                    m = re.search(r"(\d+)", v)
                    if m:
                        meminfo[k.strip()] = int(m.group(1)) * 1024
            total_b = meminfo.get("MemTotal", 0)
            if total_b <= 0:
                return 0, 0
            if "MemAvailable" in meminfo:
                avail_b = meminfo["MemAvailable"]
            else:
                avail_b = (
                    meminfo.get("MemFree", 0)
                    + meminfo.get("Buffers", 0)
                    + meminfo.get("Cached", 0)
                )
            used_b = min(max(total_b - avail_b, 0), total_b)
            return used_b, total_b
    except Exception:
        pass
    return 0, 0


_BYTE_UNIT_MULTIPLIERS: dict[str, int] = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kib": 1024,
    "kb": 1000,
    "m": 1024**2,
    "mib": 1024**2,
    "mb": 1000**2,
    "g": 1024**3,
    "gib": 1024**3,
    "gb": 1000**3,
    "t": 1024**4,
    "tib": 1024**4,
    "tb": 1000**4,
}


def parse_byte_size(spec: str | int) -> int:
    """Parse a byte budget string (e.g. '128MiB', '2M', '64MB') or integer bytes."""
    if isinstance(spec, bool):
        raise ValueError(f"Invalid byte size: {spec!r}")
    if isinstance(spec, int):
        if spec < 0:
            raise ValueError(f"Byte size must be non-negative, got {spec}")
        return spec
    text = str(spec).strip()
    if not text:
        raise ValueError("Byte size cannot be empty")
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)", text)
    if not m:
        raise ValueError(f"Invalid byte size: {spec!r}")
    num = float(m.group(1))
    unit = m.group(2).lower()
    if unit not in _BYTE_UNIT_MULTIPLIERS:
        raise ValueError(f"Unknown byte size unit {m.group(2)!r} in {spec!r}")
    return int(num * _BYTE_UNIT_MULTIPLIERS[unit])


class DensorWorker:
    """In-memory GPU shard store and ATen kernel executor."""

    def __init__(
        self,
        name: str,
        device: torch.device,
        *,
        vram_budget: int | None = None,
        ram_budget: int | None = None,
    ) -> None:
        self.name = name
        self.device = device
        self.backend = device.type
        self.vram_budget: int | None = int(vram_budget) if (vram_budget is not None and int(vram_budget) > 0) else None
        self.ram_budget: int | None = int(ram_budget) if (ram_budget is not None and int(ram_budget) > 0) else None
        self.shards: dict[int, torch.Tensor] = {}
        self.shard_meta: dict[int, dict[str, Any]] = {}
        self.tier0_order: OrderedDict[int, int] = OrderedDict()
        self.tier1_shards: set[int] = set()
        self.lock = threading.Lock()
        self.tier0_to_tier1_bytes: int = 0
        self.tier1_to_tier0_bytes: int = 0
        self.evictions: int = 0
        self.promotions: int = 0
        if self.backend == "cuda":
            self.device_name = torch.cuda.get_device_name(self.device)
        elif self.backend == "mps":
            self.device_name = _get_mac_chip_name()
        else:
            self.device_name = "CPU"

    @staticmethod
    def _nbytes(tensor: torch.Tensor) -> int:
        return int(tensor.numel() * tensor.element_size())

    def _tier0_shard_bytes_locked(self) -> int:
        return sum(
            self._nbytes(t)
            for sid, t in self.shards.items()
            if self._shard_tier(sid) != "tier1"
        )

    def _evict_to_tier1_locked(self, sid: int) -> None:
        t = self.shards[sid]
        nbytes = self._nbytes(t)
        cpu_t = t.detach().to("cpu")
        if self.backend == "cuda" and nbytes > 0:
            try:
                cpu_t = cpu_t.pin_memory()
            except Exception:
                pass
        elif self.backend == "cpu":
            cpu_t = cpu_t.clone()
        self.shards[sid] = cpu_t
        self.tier0_order.pop(sid, None)
        self.tier1_shards.add(sid)
        if sid in self.shard_meta:
            self.shard_meta[sid]["tier"] = "tier1"
        else:
            self._record_shard_meta(sid, cpu_t, tier="tier1")
        self.evictions += 1
        self.tier0_to_tier1_bytes += nbytes
        del t

    def _evict_for_budget_locked(self, need_bytes: int, protect: set[int]) -> int:
        if self.vram_budget is None:
            return 0
        evicted = 0
        used = self._tier0_shard_bytes_locked()
        while used + need_bytes > self.vram_budget:
            victim: int | None = None
            for cand_sid in self.tier0_order:
                if cand_sid not in protect and cand_sid in self.shards and cand_sid not in self.tier1_shards:
                    victim = cand_sid
                    break
            if victim is None:
                break
            victim_bytes = self._nbytes(self.shards[victim])
            self._evict_to_tier1_locked(victim)
            used = max(0, used - victim_bytes)
            evicted += 1
        if evicted > 0:
            self._empty_cache()
        return evicted

    def _ensure_in_tier0_locked(self, sid: int, protect: set[int]) -> tuple[torch.Tensor, int]:
        t = self.shards[sid]
        if sid not in self.tier1_shards:
            if sid in self.tier0_order:
                self.tier0_order.move_to_end(sid)
            return t, 0
        nbytes = self._nbytes(t)
        evicted = self._evict_for_budget_locked(nbytes, protect | {sid})
        dev = self._target_device(t.dtype)
        non_blocking = self.backend == "cuda" and dev.type == "cuda"
        if dev.type == "cpu" and self.backend == "cpu":
            dev_t = t.detach().clone()
        else:
            dev_t = t.to(device=dev, non_blocking=non_blocking)
        self.shards[sid] = dev_t
        self.tier1_shards.discard(sid)
        self.tier0_order[sid] = nbytes
        self.tier0_order.move_to_end(sid)
        if sid in self.shard_meta:
            self.shard_meta[sid]["tier"] = "tier0"
        else:
            self._record_shard_meta(sid, dev_t, tier="tier0")
        self.promotions += 1
        self.tier1_to_tier0_bytes += nbytes
        return dev_t, evicted

    def _store_shard_locked(
        self,
        sid: int,
        tensor: torch.Tensor,
        req: dict[str, Any] | None = None,
        *,
        src_sid: int | None = None,
        protect: set[int] | None = None,
    ) -> int:
        new_bytes = self._nbytes(tensor)
        old_bytes = self._nbytes(self.shards[sid]) if (sid in self.shards and sid not in self.tier1_shards) else 0
        delta_bytes = max(0, new_bytes - old_bytes)
        prot = (set(protect) if protect is not None else set()) | {sid}
        evicted = self._evict_for_budget_locked(delta_bytes, prot)
        self.shards[sid] = tensor
        self.tier1_shards.discard(sid)
        self.tier0_order[sid] = new_bytes
        self.tier0_order.move_to_end(sid)
        explicit_tier = req.get("tier") if req else None
        self._record_shard_meta(
            sid,
            tensor,
            req,
            src_sid=src_sid,
            tier=str(explicit_tier) if explicit_tier is not None else "tier0",
        )
        return evicted

    def _shard_tier(self, sid: int) -> str:
        tier1_shards = getattr(self, "tier1_shards", None)
        if tier1_shards is not None and sid in tier1_shards:
            return "tier1"
        meta_tier = self.shard_meta.get(sid, {}).get("tier")
        if meta_tier:
            return str(meta_tier)
        return "tier0"

    def _infer_tier(self, tensor: torch.Tensor, req: dict[str, Any] | None = None) -> str:
        if req and req.get("tier") is not None:
            return str(req["tier"])
        if tensor.device.type in ("cuda", "mps"):
            return "tier0"
        if self.backend in ("cuda", "mps") and tensor.device.type == "cpu":
            return "tier1"
        return "tier0"

    def _record_shard_meta(
        self,
        sid: int,
        tensor: torch.Tensor,
        req: dict[str, Any] | None = None,
        *,
        src_sid: int | None = None,
        tier: str | None = None,
    ) -> None:
        req = req or {}
        src_meta = self.shard_meta.get(src_sid) if src_sid is not None else None
        prev_meta = self.shard_meta.get(sid)
        base_meta = src_meta or prev_meta or {}
        self.shard_meta[sid] = {
            "storage_id": req.get("storage_id", base_meta.get("storage_id")),
            "session_id": req.get("session_id", base_meta.get("session_id")),
            "owner_pid": req.get("owner_pid", base_meta.get("owner_pid")),
            "start": req.get("start", base_meta.get("start")),
            "end": req.get("end", base_meta.get("end")),
            "tier": tier if tier is not None else self._infer_tier(tensor, req),
            "created_at": base_meta.get("created_at") or time.time(),
        }

    def _list_shards_locked(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for sid, tensor in sorted(self.shards.items()):
            meta = self.shard_meta.get(sid, {})
            nbytes = int(tensor.numel() * tensor.element_size())
            tier = meta.get("tier")
            if not tier:
                tier = self._shard_tier(sid)
                if tier == "tier0":
                    tier = self._infer_tier(tensor)
            rows.append(
                {
                    "shard_id": sid,
                    "storage_id": meta.get("storage_id"),
                    "shape": [int(d) for d in tensor.shape],
                    "dtype": dtype_to_name(tensor.dtype),
                    "nbytes": nbytes,
                    "device": str(tensor.device),
                    "tier": tier,
                    "session_id": meta.get("session_id"),
                    "owner_pid": meta.get("owner_pid"),
                    "start": meta.get("start"),
                    "end": meta.get("end"),
                    "created_at": meta.get("created_at"),
                }
            )
        return rows

    def _sessions_summary_locked(self) -> list[dict[str, Any]]:
        by_session: dict[str, dict[str, Any]] = {}
        for sid, tensor in self.shards.items():
            meta = self.shard_meta.get(sid, {})
            session_id = str(meta.get("session_id") or "untracked")
            entry = by_session.get(session_id)
            if entry is None:
                entry = {
                    "session_id": session_id,
                    "owner_pid": meta.get("owner_pid"),
                    "num_shards": 0,
                    "bytes": 0,
                }
                by_session[session_id] = entry
            if entry["owner_pid"] is None and meta.get("owner_pid") is not None:
                entry["owner_pid"] = meta.get("owner_pid")
            entry["num_shards"] += 1
            entry["bytes"] += int(tensor.numel() * tensor.element_size())
        return list(by_session.values())
    def _target_device(self, dtype: torch.dtype) -> torch.device:
        # Apple MPS does not support float64; fall back transparently to CPU for f64 shards.
        if self.backend == "mps" and dtype == torch.float64:
            return torch.device("cpu")
        return self.device

    def _sync_device(self) -> None:
        if self.backend == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.backend == "mps":
            torch.mps.synchronize()

    def _empty_cache(self) -> None:
        if self.backend == "cuda":
            torch.cuda.empty_cache()
        elif self.backend == "mps":
            torch.mps.empty_cache()

    def _info(self) -> dict[str, Any]:
        with self.lock:
            num_shards = len(self.shards)
            shard_bytes = sum(t.numel() * t.element_size() for t in self.shards.values())
            tier1_used = sum(
                t.numel() * t.element_size()
                for sid, t in self.shards.items()
                if self._shard_tier(sid) == "tier1"
            )
            tier0_shard_bytes = sum(
                t.numel() * t.element_size()
                for sid, t in self.shards.items()
                if self._shard_tier(sid) != "tier1"
            )
            sessions = self._sessions_summary_locked()
            evictions = int(self.evictions)
            promotions = int(self.promotions)
            t0_to_t1 = int(self.tier0_to_tier1_bytes)
            t1_to_t0 = int(self.tier1_to_tier0_bytes)
            if self.backend == "cuda":
                free_b, total_b = torch.cuda.mem_get_info(self.device)
                torch_alloc = int(torch.cuda.memory_allocated(self.device))
                torch_res = int(torch.cuda.memory_reserved(self.device))
                used_vram = int(total_b - free_b)
                driver_vram = torch_res
            elif self.backend == "mps":
                total_b = int(torch.mps.recommended_max_memory())
                torch_alloc = int(torch.mps.current_allocated_memory())
                driver_vram = int(torch.mps.driver_allocated_memory())
                torch_res = driver_vram
                used_vram = max(torch_alloc, driver_vram)
            else:
                total_b = 8 * 1024 * 1024 * 1024
                torch_alloc = shard_bytes
                torch_res = shard_bytes
                driver_vram = shard_bytes
                used_vram = shard_bytes

        util_gpu = 0
        ioreg_in_use = 0
        ioreg_alloc = 0
        if self.backend == "cuda":
            smi = _query_nvidia_smi()
            if smi:
                used_vram = smi["smi_used_bytes"]
                total_b = smi["smi_total_bytes"]
                util_gpu = smi["util_gpu"]
        elif self.backend == "mps":
            io = _query_ioreg_gpu()
            ioreg_in_use = io.get("ioreg_in_use", 0)
            ioreg_alloc = io.get("ioreg_alloc", 0)
            util_gpu = io.get("util_gpu", 0)

        host_ram_used, host_ram_total = _query_host_ram()

        tier0_total = self.vram_budget if self.vram_budget is not None else total_b
        tier0_used = tier0_shard_bytes if self.vram_budget is not None else used_vram
        if self.vram_budget is not None:
            tier1_total = self.ram_budget if self.ram_budget is not None else host_ram_total
        else:
            tier1_total = self.ram_budget if self.ram_budget is not None else 0

        return {
            "ok": True,
            "name": self.name,
            "backend": self.backend,
            "device_name": self.device_name,
            "total_vram": total_b,
            "used_vram": used_vram,
            "tier0_total": tier0_total,
            "tier0_used": tier0_used,
            "tier0_shard_bytes": tier0_shard_bytes,
            "tier1_total": tier1_total,
            "tier1_used": tier1_used,
            "vram_budget": self.vram_budget,
            "evictions": evictions,
            "promotions": promotions,
            "tier0_to_tier1_bytes": t0_to_t1,
            "tier1_to_tier0_bytes": t1_to_t0,
            "tier1_dma_bytes": t0_to_t1 + t1_to_t0,
            "host_ram_total": host_ram_total,
            "host_ram_used": host_ram_used,
            "driver_vram": driver_vram,
            "torch_allocated": torch_alloc,
            "torch_reserved": torch_res,
            "shard_bytes": shard_bytes,
            "num_shards": num_shards,
            "session_count": len(sessions),
            "sessions": sessions,
            "util_gpu": util_gpu,
            "ioreg_in_use": ioreg_in_use,
            "ioreg_alloc": ioreg_alloc,
            "pid": os.getpid(),
        }

    def handle(self, req: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
        cmd = req["cmd"]

        if cmd == "PING":
            return {"ok": True, "name": self.name, "backend": self.backend}, b""

        if cmd == "INFO":
            return self._info(), b""

        with self.lock:
            if cmd == "LIST_SHARDS":
                return {
                    "ok": True,
                    "worker": self.name,
                    "backend": self.backend,
                    "pid": os.getpid(),
                    "shards": self._list_shards_locked(),
                    "sessions": self._sessions_summary_locked(),
                }, b""

            if cmd == "GC":
                freed = 0
                freed_bytes = 0
                target_ids: list[int] = []
                if "shard_ids" in req:
                    target_ids = [int(s) for s in req.get("shard_ids", [])]
                elif req.get("session_id") is not None:
                    sess_id = str(req["session_id"])
                    target_ids = [
                        sid
                        for sid in list(self.shards.keys())
                        if str(self.shard_meta.get(sid, {}).get("session_id")) == sess_id
                    ]
                for sid in target_ids:
                    t = self.shards.pop(sid, None)
                    self.shard_meta.pop(sid, None)
                    self.tier0_order.pop(sid, None)
                    self.tier1_shards.discard(sid)
                    if t is not None:
                        freed += 1
                        freed_bytes += int(t.numel() * t.element_size())
                if bool(req.get("empty_cache", True)) or freed > 0:
                    gc.collect()
                    self._empty_cache()
                    self._sync_device()
                return {
                    "ok": True,
                    "freed": freed,
                    "freed_bytes": freed_bytes,
                    "remaining_shards": len(self.shards),
                }, b""

            if cmd == "ALLOC_EMPTY":
                sid = int(req["shard_id"])
                shape = tuple(int(d) for d in req["shape"])
                dtype = name_to_dtype(req["dtype"])
                self.shards.pop(sid, None)
                self.tier0_order.pop(sid, None)
                self.tier1_shards.discard(sid)
                need_bytes = 1
                for d in shape:
                    need_bytes *= d
                need_bytes *= torch.empty((), dtype=dtype).element_size()
                evicted = self._evict_for_budget_locked(need_bytes, {sid})
                dev = self._target_device(dtype)
                tensor = torch.empty(shape, dtype=dtype, device=dev)
                evicted += self._store_shard_locked(sid, tensor, req, protect={sid})
                resp: dict[str, Any] = {"ok": True}
                if evicted > 0:
                    resp["evicted"] = evicted
                return resp, b""

            if cmd == "PUT":
                sid = int(req["shard_id"])
                shape = tuple(int(d) for d in req["shape"])
                dtype = name_to_dtype(req["dtype"])
                cpu_t = unpack_tensor(payload, shape, req["dtype"])
                self.shards.pop(sid, None)
                self.tier0_order.pop(sid, None)
                self.tier1_shards.discard(sid)
                evicted = self._evict_for_budget_locked(self._nbytes(cpu_t), {sid})
                dev = self._target_device(dtype)
                tensor = cpu_t.to(device=dev)
                evicted += self._store_shard_locked(sid, tensor, req, protect={sid})
                self._sync_device()
                resp = {"ok": True}
                if evicted > 0:
                    resp["evicted"] = evicted
                return resp, b""

            if cmd == "GET":
                sid = int(req["shard_id"])
                t = self.shards[sid]
                self._sync_device()
                raw = pack_tensor(t)
                return {
                    "ok": True,
                    "shape": list(t.shape),
                    "dtype": dtype_to_name(t.dtype),
                    "tier": self._shard_tier(sid),
                }, raw

            if cmd == "GET_SLICE":
                sid = int(req["shard_id"])
                t = self.shards[sid]
                if "ranges" in req:
                    sub = t
                    for dim_idx, spans in enumerate(req["ranges"]):
                        if not spans:
                            sub = sub.narrow(dim_idx, 0, 0)
                        elif len(spans) == 1:
                            start, length = int(spans[0][0]), int(spans[0][1])
                            sub = sub.narrow(dim_idx, start, length)
                        else:
                            parts = [sub.narrow(dim_idx, int(s), int(l)) for s, l in spans]
                            sub = torch.cat(parts, dim=dim_idx)
                elif "flat_offsets" in req:
                    offsets = [int(o) for o in req["flat_offsets"]]
                    view_dtype_name = req.get("view_dtype")
                    target_dtype = name_to_dtype(view_dtype_name) if view_dtype_name else t.dtype
                    if not offsets:
                        sub = torch.empty((0,), dtype=target_dtype)
                    elif t.is_contiguous():
                        flat = t.reshape(-1)
                        if target_dtype != t.dtype:
                            flat = flat.view(target_dtype)
                        idx = torch.tensor(offsets, dtype=torch.long, device=t.device)
                        sub = flat.index_select(0, idx)
                    elif target_dtype == t.dtype:
                        shape = tuple(t.shape)
                        vals = []
                        for off in offsets:
                            rem = off
                            coords: list[int] = []
                            for d in reversed(shape):
                                coords.append(rem % d)
                                rem //= d
                            coords.reverse()
                            elem = t[tuple(coords)] if coords else t
                            vals.append(elem.item())
                        sub = torch.tensor(vals, dtype=t.dtype)
                    else:
                        flat = t.contiguous().reshape(-1).view(target_dtype)
                        idx = torch.tensor(offsets, dtype=torch.long, device=t.device)
                        sub = flat.index_select(0, idx)
                else:
                    raise ValueError("GET_SLICE requires 'ranges' or 'flat_offsets'")

                return {
                    "ok": True,
                    "shape": list(sub.shape),
                    "dtype": dtype_to_name(sub.dtype),
                    "tier": self._shard_tier(sid),
                }, pack_tensor(sub)

            if cmd == "FREE":
                freed = 0
                shard_ids = req.get("shard_ids", [])
                for sid in shard_ids:
                    sid_int = int(sid)
                    if sid_int in self.shards:
                        del self.shards[sid_int]
                        freed += 1
                    self.tier0_order.pop(sid_int, None)
                    self.tier1_shards.discard(sid_int)
                    self.shard_meta.pop(sid_int, None)
                if freed > 0 or len(shard_ids) == 0 or req.get("empty_cache"):
                    gc.collect()
                    self._empty_cache()
                    self._sync_device()
                return {"ok": True, "freed": freed}, b""

            if cmd == "COPY_SHARD":
                src_id = int(req["src_id"])
                dst_id = int(req["dst_id"])
                src, evicted = self._ensure_in_tier0_locked(src_id, {src_id})
                out = src.clone()
                evicted += self._store_shard_locked(dst_id, out, req, src_sid=src_id, protect={src_id, dst_id})
                resp = {"ok": True}
                if evicted > 0:
                    resp["evicted"] = evicted
                return resp, b""

            if cmd == "INPLACE_INIT":
                sid = int(req["shard_id"])
                op = req["op"]
                t, evicted = self._ensure_in_tier0_locked(sid, {sid})
                if op == "zero_":
                    t.zero_()
                elif op == "fill_":
                    t.fill_(req["value"])
                elif op == "normal_":
                    t.normal_(mean=float(req.get("mean", 0.0)), std=float(req.get("std", 1.0)))
                elif op == "uniform_":
                    t.uniform_(float(req.get("a", 0.0)), float(req.get("b", 1.0)))
                else:
                    raise ValueError(f"Unknown INPLACE_INIT op: {op}")
                self._sync_device()
                resp = {"ok": True}
                if evicted > 0:
                    resp["evicted"] = evicted
                return resp, b""

            if cmd == "UNARY":
                in_id = int(req["in_id"])
                out_id = int(req["out_id"])
                op = req["op"]
                x, evicted = self._ensure_in_tier0_locked(in_id, {in_id})
                inplace = bool(req.get("inplace", False))

                if op == "relu":
                    out = x.relu_() if inplace else torch.relu(x)
                elif op == "neg":
                    out = x.neg_() if inplace else torch.neg(x)
                elif op == "abs":
                    out = x.abs_() if inplace else torch.abs(x)
                elif op == "exp":
                    out = x.exp_() if inplace else torch.exp(x)
                elif op == "log":
                    out = x.log_() if inplace else torch.log(x)
                elif op == "sin":
                    out = x.sin_() if inplace else torch.sin(x)
                elif op == "cos":
                    out = x.cos_() if inplace else torch.cos(x)
                elif op == "tanh":
                    out = x.tanh_() if inplace else torch.tanh(x)
                elif op == "sigmoid":
                    out = x.sigmoid_() if inplace else torch.sigmoid(x)
                elif op == "sqrt":
                    out = x.sqrt_() if inplace else torch.sqrt(x)
                elif op == "gelu":
                    out = torch.nn.functional.gelu(x, approximate=req.get("approximate", "none"))
                elif op == "silu":
                    out = torch.nn.functional.silu(x)
                elif op == "mul_scalar":
                    out = x.mul_(req["scalar"]) if inplace else x * req["scalar"]
                elif op == "add_scalar":
                    out = x.add_(req["scalar"], alpha=req.get("alpha", 1)) if inplace else x + req["scalar"] * req.get("alpha", 1)
                elif op == "sub_scalar":
                    out = x.sub_(req["scalar"], alpha=req.get("alpha", 1)) if inplace else x - req["scalar"] * req.get("alpha", 1)
                elif op == "div_scalar":
                    out = x.div_(req["scalar"]) if inplace else x / req["scalar"]
                elif op == "pow_scalar":
                    out = torch.pow(x, req["scalar"])
                elif op == "clamp":
                    out = torch.clamp(x, min=req.get("min"), max=req.get("max"))
                elif op == "cast":
                    target_dt = name_to_dtype(req["dtype"])
                    out = x.to(dtype=target_dt, device=self._target_device(target_dt))
                else:
                    raise ValueError(f"Unknown UNARY op: {op}")

                evicted += self._store_shard_locked(out_id, out, req, src_sid=in_id, protect={in_id, out_id})
                resp = {
                    "ok": True,
                    "shape": list(out.shape),
                    "dtype": dtype_to_name(out.dtype),
                }
                if evicted > 0:
                    resp["evicted"] = evicted
                return resp, b""

            if cmd == "BINARY":
                a_id = int(req["a_id"])
                b_id = req.get("b_id")
                out_id = int(req["out_id"])
                op = req["op"]
                inplace = bool(req.get("inplace", False))
                protect = {a_id} | ({int(b_id)} if b_id is not None else set())
                a, evicted = self._ensure_in_tier0_locked(a_id, protect)
                if b_id is not None:
                    b, b_evicted = self._ensure_in_tier0_locked(int(b_id), protect)
                    evicted += b_evicted
                    # Re-check `a` in case promoting `b` ever evicted `a` (cannot happen since `a_id` is in `protect`)
                    a = self.shards[a_id]
                else:
                    b_cpu = unpack_tensor(payload, req["b_shape"], req["b_dtype"])
                    b = b_cpu.to(device=a.device)

                if a.device != b.device:
                    b = b.to(a.device)

                alpha = req.get("alpha", 1)
                if op == "add":
                    out = a.add_(b, alpha=alpha) if inplace else torch.add(a, b, alpha=alpha)
                elif op == "sub":
                    out = a.sub_(b, alpha=alpha) if inplace else torch.sub(a, b, alpha=alpha)
                elif op == "mul":
                    out = a.mul_(b) if inplace else torch.mul(a, b)
                elif op == "div":
                    out = a.div_(b) if inplace else torch.div(a, b)
                elif op == "threshold_backward":
                    out = torch.ops.aten.threshold_backward.default(a, b, req.get("threshold", 0))
                else:
                    raise ValueError(f"Unknown BINARY op: {op}")

                evicted += self._store_shard_locked(out_id, out, req, src_sid=a_id, protect=protect | {out_id})
                resp = {
                    "ok": True,
                    "shape": list(out.shape),
                    "dtype": dtype_to_name(out.dtype),
                }
                if evicted > 0:
                    resp["evicted"] = evicted
                return resp, b""

            if cmd == "REDUCE":
                in_id = int(req["in_id"])
                op = req["op"]
                dim = req.get("dim")
                keepdim = bool(req.get("keepdim", False))
                x, evicted = self._ensure_in_tier0_locked(in_id, {in_id})
                if op == "sum":
                    out_dtype = name_to_dtype(req["dtype"]) if req.get("dtype") else None
                    x_sum = x.detach().to("cpu") if (x.device.type == "mps" and out_dtype == torch.float64) else x
                    if dim is None:
                        out = torch.sum(x_sum, dtype=out_dtype)
                    else:
                        out = torch.sum(x_sum, dim=dim, keepdim=keepdim, dtype=out_dtype)
                elif op == "amax":
                    out = torch.amax(x, dim=dim, keepdim=keepdim) if dim is not None else torch.amax(x)
                elif op == "amin":
                    out = torch.amin(x, dim=dim, keepdim=keepdim) if dim is not None else torch.amin(x)
                else:
                    raise ValueError(f"Unknown REDUCE op: {op}")
                self._sync_device()
                resp = {
                    "ok": True,
                    "shape": list(out.shape),
                    "dtype": dtype_to_name(out.dtype),
                }
                if evicted > 0:
                    resp["evicted"] = evicted
                return resp, pack_tensor(out)

            if cmd == "MM":
                a_id = int(req["a_id"])
                out_id = int(req["out_id"])
                op = req.get("op", "mm")
                a, evicted = self._ensure_in_tier0_locked(a_id, {a_id})
                b_nbytes = int(req["b_nbytes"])
                b_raw = payload[:b_nbytes]
                b = unpack_tensor(b_raw, req["b_shape"], req["b_dtype"]).to(device=a.device)
                if op == "mm":
                    out = torch.mm(a, b)
                elif op == "addmm":
                    bias_raw = payload[b_nbytes:]
                    bias = unpack_tensor(bias_raw, req["bias_shape"], req["bias_dtype"]).to(device=a.device)
                    beta = req.get("beta", 1)
                    alpha = req.get("alpha", 1)
                    out = torch.addmm(bias, a, b, beta=beta, alpha=alpha)
                else:
                    raise ValueError(f"Unknown MM op: {op}")
                evicted += self._store_shard_locked(out_id, out, req, src_sid=a_id, protect={a_id, out_id})
                resp = {
                    "ok": True,
                    "shape": list(out.shape),
                    "dtype": dtype_to_name(out.dtype),
                }
                if evicted > 0:
                    resp["evicted"] = evicted
                return resp, b""

            if cmd == "SYNC":
                self._sync_device()
                return {"ok": True}, b""

            raise ValueError(f"Unknown RPC command: {cmd}")


def _serve_client(conn: socket.socket, worker: DensorWorker) -> None:
    try:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        while True:
            req, payload = recv_frame(conn)
            try:
                resp, resp_payload = worker.handle(req, payload)
            except Exception as exc:
                resp = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
                resp_payload = b""
            send_frame(conn, resp, resp_payload)
    except (EOFError, ConnectionResetError, BrokenPipeError):
        pass
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Densor heterogeneous GPU worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7701)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default=socket.gethostname())
    parser.add_argument(
        "--vram-budget",
        default=None,
        help="Optional Tier-0 VRAM byte budget before LRU eviction to Tier-1 CPU RAM (e.g. 128MiB)",
    )
    parser.add_argument(
        "--ram-budget",
        default=None,
        help="Optional Tier-1 host RAM byte budget advertised in worker telemetry (e.g. 48GiB)",
    )
    args = parser.parse_args()

    device = _select_device(args.device)
    vram_budget = parse_byte_size(args.vram_budget) if args.vram_budget is not None else None
    ram_budget = parse_byte_size(args.ram_budget) if args.ram_budget is not None else None
    worker = DensorWorker(
        name=args.name,
        device=device,
        vram_budget=vram_budget,
        ram_budget=ram_budget,
    )

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(64)

    print(
        f"[densor.worker] name={worker.name} device={worker.device} ({worker.device_name}) "
        f"listening on {args.host}:{args.port}",
        flush=True,
    )

    try:
        while True:
            conn, _ = srv.accept()
            t = threading.Thread(target=_serve_client, args=(conn, worker), daemon=True)
            t.start()
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()


if __name__ == "__main__":
    main()
