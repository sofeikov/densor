"""Tests for direct parallel safetensors loading and Tier-2 NVMe mmap backing."""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import mmap
import os
import resource
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest import mock

import torch
from typer.testing import CliRunner

import densor
from densor import device_module, smi
from densor.enums import (
    Backend,
    BinaryOp,
    InplaceInitOp,
    MemoryTier,
    RpcCommand,
    SafetensorsDtype,
    SafetensorsScatterMode,
    TernaryOp,
    UnaryOp,
)
from densor.hf_compat import is_densor_device_spec
from densor.judge.cluster import LocalCluster
from densor.protocol import unpack_tensor
from densor.safetensors_loader import (
    _MAX_SAFETENSORS_HEADER_BYTES,
    _split_load_chunks,
    load_safetensors,
    parse_safetensors_header,
)
from densor.worker import DensorWorker, ShardStore, _raise_nofile_soft_limit
from densor.worker import cli as worker_cli
from densor.worker import store as worker_store

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024

_SAFETENSORS_DTYPES: dict[torch.dtype, SafetensorsDtype] = {
    torch.float32: SafetensorsDtype.F32,
    torch.float16: SafetensorsDtype.F16,
    torch.bfloat16: SafetensorsDtype.BF16,
    torch.float64: SafetensorsDtype.F64,
    torch.int64: SafetensorsDtype.I64,
    torch.int32: SafetensorsDtype.I32,
    torch.int16: SafetensorsDtype.I16,
    torch.int8: SafetensorsDtype.I8,
    torch.uint8: SafetensorsDtype.U8,
    torch.bool: SafetensorsDtype.BOOL,
    torch.float8_e4m3fn: SafetensorsDtype.F8_E4M3,
    torch.float8_e5m2: SafetensorsDtype.F8_E5M2,
}


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    """Serialize a CPU tensor into little-endian raw safetensors payload bytes.

    Args:
        tensor: Source tensor.

    Returns:
        Contiguous raw byte representation.
    """
    t = tensor.detach().cpu().contiguous()
    if t.numel() == 0:
        return b""
    elem_size = t.element_size()
    return t.reshape(-1).view(torch.uint8).numpy().tobytes()[: t.numel() * elem_size]


def write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    """Write tensors in valid safetensors format to ``path``.

    Args:
        path: Destination file path.
        tensors: Mapping of tensor names to CPU tensors.
    """
    header: dict[str, Any] = {}
    data = bytearray()
    for name, tensor in tensors.items():
        raw = _tensor_bytes(tensor)
        header[name] = {
            "dtype": _SAFETENSORS_DTYPES[tensor.dtype].name,
            "shape": list(tensor.shape),
            "data_offsets": [len(data), len(data) + len(raw)],
        }
        data.extend(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(data))


def _load_state_updater() -> ModuleType:
    """Dynamically load ``nvml_shim/state_updater.py`` for telemetry assertions.

    Returns:
        Loaded state updater module.
    """
    path = Path(__file__).resolve().parent.parent / "nvml_shim" / "state_updater.py"
    spec = importlib.util.spec_from_file_location("densor_state_updater_issue12", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _reset_runtime() -> None:
    """Reset the global densor runtime and reap any leftover storage entries."""
    gc.collect()
    densor.RUNTIME.sweep_freed()
    if densor.RUNTIME._cluster is not None:
        densor.RUNTIME._cluster.close()
        densor.RUNTIME._cluster = None
    densor.RUNTIME._storages.clear()
    densor.RUNTIME._endpoints = None


class _HeaderOnlyWorker(DensorWorker):
    """CPU worker that acknowledges LOAD_SHARDS without materializing huge payloads."""

    def __init__(self, name: str, device: torch.device, cache_dir: str) -> None:
        """Initialize the lightweight loader test worker.

        Args:
            name: Worker display name.
            device: Target execution device.
            cache_dir: Tier-2 NVMe cache directory.
        """
        super().__init__(
            name=name,
            device=device,
            vram_budget=1024 * 1024,
            ram_budget=1024 * 1024,
            nvme_cache_dir=cache_dir,
            nvme_budget=512 * 1024 * 1024,
        )
        self.loaded_descriptors: list[dict[str, Any]] = []

    def _load_shards_locked(self, req: dict[str, Any]) -> dict[str, Any]:
        """Record LOAD_SHARDS descriptors and return synthetic tier responses.

        Args:
            req: Parsed LOAD_SHARDS request.

        Returns:
            Synthetic response matching the real worker wire schema.
        """
        results: list[dict[str, Any]] = []
        for desc in req["shards"]:
            self.loaded_descriptors.append(dict(desc))
            numel = 1
            for d in desc["shape"]:
                numel *= int(d)
            elem = torch.empty((), dtype=torch.float32).element_size() if desc["dtype"] == SafetensorsDtype.F32 else 1
            results.append({"shard_id": int(desc["shard_id"]), "tier": MemoryTier.TIER0, "nbytes": numel * elem})
        return {"ok": True, "results": results}


class ShardStoreTier2UnitTests(unittest.TestCase):
    """Unit tests for Tier-2 NVMe mmap spill, promotion, budgets, and cleanup."""

    def test_tier2_spills_promotes_prefetches_and_cleans_up(self) -> None:
        """Verify Tier-2 spill on Tier-1 pressure, read-ahead promotion, and file cleanup."""
        with tempfile.TemporaryDirectory() as td:
            store = ShardStore(
                device=torch.device(Backend.CPU),
                total_vram=8 * _GIB,
                host_ram_total=64 * _GIB,
                vram_budget=256,
                ram_budget=256,
                nvme_cache_dir=td,
                nvme_budget=4096,
            )
            for sid in range(5):
                store.put_tier0(sid, torch.full((4, 8), float(sid), dtype=torch.float32))
            self.assertGreater(store.tier2_spills, 0)
            tier2_ids = [sid for sid in range(5) if store.tier_of(sid) == MemoryTier.TIER2]
            self.assertTrue(tier2_ids)
            victim = tier2_ids[0]
            self.assertEqual(store[victim].flatten()[0].item(), float(victim))
            self.assertGreater(len(list(Path(td).glob("*.bin"))), 0)

            promoted = store.promote_tier2_to_tier1(victim, count_prefetch=True)
            self.assertEqual(promoted, 128)
            self.assertEqual(store.tier_of(victim), MemoryTier.TIER1)
            self.assertEqual(store.tier2_prefetches, 1)
            self.assertEqual(store.tier2_prefetch_bytes, 128)
            self.assertGreater(store.tier1_to_tier2_bytes, 0)
            self.assertGreater(store.tier2_promotions, 0)

            # Ensure delete/remove/close unlinks cache files and updates mapping parity.
            self.assertIn(victim, store)
            self.assertEqual(len(store), 5)
            if store.tier2:
                other = next(iter(store.tier2))
                del store[other]
                self.assertNotIn(other, store)
            store.close()
            self.assertEqual(list(Path(td).glob("*.bin")), [])

    def test_tier2_mmap_closes_backing_fd_on_posix(self) -> None:
        """Creating many Tier-2 mmap shards must share an arena and keep open FDs bounded."""
        fd_dir = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else ("/dev/fd" if os.path.isdir("/dev/fd") else None)
        fd_before = len(os.listdir(fd_dir)) if fd_dir is not None else None
        with tempfile.TemporaryDirectory() as td:
            store = ShardStore(
                device=torch.device(Backend.CPU),
                total_vram=8 * _GIB,
                host_ram_total=64 * _GIB,
                vram_budget=256,
                ram_budget=256,
                nvme_cache_dir=td,
                nvme_budget=64 * _MIB,
            )
            try:
                for sid in range(256):
                    tensor = store.alloc_tier2(sid, (2, 2), torch.float32)
                    tensor.fill_(float(sid))
                self.assertEqual(store.tier2_arena_count(), 1)
                if os.name == "posix":
                    for entry in store.tier2.values():
                        self.assertIsNone(entry._file)
                if fd_dir is not None and fd_before is not None:
                    fd_after = len(os.listdir(fd_dir))
                    self.assertLessEqual(fd_after - fd_before, 4)
                victim = next(iter(store.tier2))
                entry = store.tier2[victim]
                self.assertIsNotNone(entry.tensor)
                assert entry.tensor is not None
                entry.tensor.fill_(1.0)
                self.assertEqual(float(entry.tensor.sum().item()), 4.0)
            finally:
                store.close()

    def test_tier2_arena_10k_shards_bounded_fds(self) -> None:
        """Allocating 10,000 Tier-2 shards must pack into one arena with bounded open FDs."""
        fd_dir = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else ("/dev/fd" if os.path.isdir("/dev/fd") else None)
        fd_before = len(os.listdir(fd_dir)) if fd_dir is not None else None
        with tempfile.TemporaryDirectory() as td:
            store = ShardStore(
                device=torch.device(Backend.CPU),
                total_vram=8 * _GIB,
                host_ram_total=64 * _GIB,
                vram_budget=256,
                ram_budget=256,
                nvme_cache_dir=td,
                nvme_budget=64 * _MIB,
            )
            try:
                num_shards = 10_000
                for sid in range(num_shards):
                    tensor = store.alloc_tier2(sid, (4, 4), torch.float32)
                    if sid % 1000 == 0 or sid == num_shards - 1:
                        tensor.fill_(float(sid))
                self.assertEqual(store.tier2_arena_count(), 1)
                self.assertEqual(len(list(Path(td).glob("*.bin"))), 1)
                if fd_dir is not None and fd_before is not None:
                    fd_after = len(os.listdir(fd_dir))
                    self.assertLessEqual(fd_after - fd_before, 4)
                for sid in (0, 1000, 5000, 9000, num_shards - 1):
                    self.assertEqual(float(store[sid][0, 0].item()), float(sid))
            finally:
                store.close()
            self.assertEqual(store.tier2_arena_count(), 0)
            self.assertEqual(list(Path(td).glob("*.bin")), [])

    def test_tier2_arena_rollover_coalescing_reuse_and_reclaim(self) -> None:
        """Small arenas must roll over, coalesce adjacent holes for reuse, and unlink when empty."""
        with tempfile.TemporaryDirectory() as td:
            store = ShardStore(
                device=torch.device(Backend.CPU),
                total_vram=8 * _GIB,
                host_ram_total=64 * _GIB,
                vram_budget=64,
                ram_budget=64,
                nvme_cache_dir=td,
                nvme_budget=8192,
                nvme_arena_bytes=512,
            )
            try:
                # 128 B shards (32 float32 elements): 4 per 512 B arena -> 12 shards = 3 arenas.
                for sid in range(12):
                    t = store.alloc_tier2(sid, (32,), torch.float32)
                    t.fill_(float(sid + 1))
                self.assertEqual(store.tier2_arena_count(), 3)
                arena0 = store.tier2[0]._arena
                arena1 = store.tier2[4]._arena
                arena1_mm = store.tier2[4]._mm
                arena1_path = store.tier2[4].path
                assert arena0 is not None and arena1 is not None

                # Free two adjacent 128 B shards in arena 0 -> coalesces to one 256 B hole.
                store.discard(1)
                store.discard(2)
                self.assertEqual(store.tier2_arena_count(), 3)
                reused = store.alloc_tier2(100, (64,), torch.float32)  # 256 B
                reused.fill_(42.0)
                self.assertEqual(store.tier2_arena_count(), 3)
                self.assertIs(store.tier2[100]._arena, arena0)
                self.assertEqual(store.tier2[100].offset, 128)
                self.assertEqual(float(store[0][0].item()), 1.0)
                self.assertEqual(float(store[3][0].item()), 4.0)
                self.assertEqual(float(store[100][0].item()), 42.0)

                # Free all shards in arena 1 -> immediate close and unlink.
                for sid in (4, 5, 6, 7):
                    store.discard(sid)
                self.assertEqual(store.tier2_arena_count(), 2)
                self.assertTrue(arena1.closed)
                self.assertFalse(arena1_path.exists())
                if arena1_mm is not None:
                    self.assertTrue(arena1_mm.closed)
            finally:
                store.close()
            self.assertEqual(list(Path(td).glob("*.bin")), [])

    def test_tier2_dedicated_arena_for_oversized_shard(self) -> None:
        """A single shard larger than nvme_arena_bytes gets a dedicated arena reclaimed on discard."""
        with tempfile.TemporaryDirectory() as td:
            store = ShardStore(
                device=torch.device(Backend.CPU),
                total_vram=8 * _GIB,
                host_ram_total=64 * _GIB,
                vram_budget=64,
                ram_budget=64,
                nvme_cache_dir=td,
                nvme_budget=8192,
                nvme_arena_bytes=512,
            )
            try:
                small = store.alloc_tier2(1, (16,), torch.float32)  # 64 B
                small.fill_(1.0)
                big = store.alloc_tier2(2, (256,), torch.float32)  # 1024 B > 512 B
                big.copy_(torch.arange(256, dtype=torch.float32))
                self.assertEqual(store.tier2_arena_count(), 2)
                big_entry = store.tier2[2]
                big_arena = big_entry._arena
                big_mm = big_entry._mm
                big_path = big_entry.path
                assert big_arena is not None
                self.assertTrue(big_arena.dedicated)
                self.assertEqual(big_arena.capacity, 1024)
                self.assertTrue(torch.equal(store[2], torch.arange(256, dtype=torch.float32)))

                store.discard(2)
                self.assertEqual(store.tier2_arena_count(), 1)
                self.assertTrue(big_arena.closed)
                self.assertFalse(big_path.exists())
                if big_mm is not None:
                    self.assertTrue(big_mm.closed)
                self.assertEqual(float(store[1][0].item()), 1.0)
            finally:
                store.close()

    def test_tier2_remove_returns_detached_tensor_and_releases_arena(self) -> None:
        """ShardStore.remove() must return a detached CPU clone and close/unlink the arena cleanly."""
        with tempfile.TemporaryDirectory() as td:
            store = ShardStore(
                device=torch.device(Backend.CPU),
                total_vram=8 * _GIB,
                host_ram_total=64 * _GIB,
                vram_budget=64,
                ram_budget=64,
                nvme_cache_dir=td,
                nvme_budget=4096,
                nvme_arena_bytes=512,
            )
            try:
                t = store.alloc_tier2(7, (16,), torch.float32)
                expected = torch.arange(16, dtype=torch.float32)
                t.copy_(expected)
                del t
                arena_mm = store.tier2[7]._mm
                arena_path = store.tier2[7].path
                removed = store.remove(7)
                self.assertIsNotNone(removed)
                assert removed is not None
                self.assertEqual(store.tier2_arena_count(), 0)
                self.assertFalse(arena_path.exists())
                if arena_mm is not None:
                    self.assertTrue(arena_mm.closed)
                self.assertTrue(torch.equal(removed, expected))
                removed.add_(1.0)
                self.assertTrue(torch.equal(removed, expected + 1.0))
            finally:
                store.close()

    def test_tier2_arena_concurrent_alloc_and_discard(self) -> None:
        """Concurrent threads allocating and discarding Tier-2 entries must never overlap or race."""
        with tempfile.TemporaryDirectory() as td:
            store = ShardStore(
                device=torch.device(Backend.CPU),
                total_vram=8 * _GIB,
                host_ram_total=64 * _GIB,
                vram_budget=64,
                ram_budget=64,
                nvme_cache_dir=td,
                nvme_budget=16 * _MIB,
                nvme_arena_bytes=4096,
            )
            errors: list[BaseException] = []
            live_ptrs: set[int] = set()
            ptrs_lock = threading.Lock()

            def _worker_fn(tid: int) -> None:
                try:
                    for i in range(60):
                        sid = tid * 1000 + i
                        entry = store._create_tier2_entry(sid, (32,), torch.float32, fallocate=True)
                        assert entry.tensor is not None
                        ptr = entry.tensor.untyped_storage().data_ptr()
                        with ptrs_lock:
                            self.assertNotIn(ptr, live_ptrs)
                            live_ptrs.add(ptr)
                        entry.tensor.fill_(float(sid))
                        self.assertEqual(float(entry.tensor[0].item()), float(sid))
                        with ptrs_lock:
                            live_ptrs.discard(ptr)
                        entry.close(unlink=True)
                except BaseException as exc:
                    errors.append(exc)

            try:
                threads = [threading.Thread(target=_worker_fn, args=(tid,)) for tid in range(4)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join()
                self.assertEqual(errors, [])
                self.assertEqual(store.tier2_arena_count(), 0)
                self.assertEqual(list(Path(td).glob("*.bin")), [])
            finally:
                store.close()

    def test_mmap_file_trackfd_and_raise_nofile_soft_limit(self) -> None:
        """Verify _mmap_file trackfd=False/fallback and _raise_nofile_soft_limit edge cases."""
        with tempfile.NamedTemporaryFile() as f:
            f.write(b"\x00" * 4096)
            f.flush()
            calls: list[dict[str, Any]] = []
            real_mmap = mmap.mmap

            def _fake_mmap(fd: int, length: int, **kwargs: Any) -> mmap.mmap:
                calls.append(dict(kwargs))
                if "trackfd" in kwargs:
                    raise TypeError("trackfd unsupported")
                return real_mmap(fd, length)

            with (
                mock.patch.object(worker_store.os, "name", "posix"),
                mock.patch.object(worker_store.sys, "version_info", (3, 13, 0, "final", 0)),
                mock.patch.object(worker_store.mmap, "mmap", side_effect=_fake_mmap),
            ):
                mm = worker_store._mmap_file(f.fileno(), 4096)
                mm.close()
            self.assertEqual(calls, [{"trackfd": False}, {}])

        # Normal raise from 1024 -> 65536.
        fake_res = mock.MagicMock()
        fake_res.RLIMIT_NOFILE = 7
        fake_res.RLIM_INFINITY = -1
        fake_res.getrlimit.return_value = (1024, 524288)
        with mock.patch.object(worker_cli, "_resource", fake_res):
            eff, hard, raised = _raise_nofile_soft_limit(65536)
        self.assertEqual((eff, hard, raised), (65536, 524288, True))
        fake_res.setrlimit.assert_called_once_with(7, (65536, 524288))

        # Hard-capped raise with low-limit warning (< 4096).
        fake_res.reset_mock()
        fake_res.getrlimit.return_value = (512, 2048)
        with (
            mock.patch.object(worker_cli, "_resource", fake_res),
            mock.patch.object(worker_cli.logger, "warning") as warn_mock,
        ):
            eff, hard, raised = _raise_nofile_soft_limit(65536)
        self.assertEqual((eff, hard, raised), (2048, 2048, True))
        fake_res.setrlimit.assert_called_once_with(7, (2048, 2048))
        warn_mock.assert_called_once()

        # Already high -> no-op.
        fake_res.reset_mock()
        fake_res.getrlimit.return_value = (131072, 524288)
        with mock.patch.object(worker_cli, "_resource", fake_res):
            eff, hard, raised = _raise_nofile_soft_limit(65536)
        self.assertEqual((eff, hard, raised), (131072, 524288, False))
        fake_res.setrlimit.assert_not_called()

        # macOS RLIM_INFINITY fallback to 10240.
        fake_res.reset_mock()
        fake_res.getrlimit.return_value = (1024, -1)
        fake_res.setrlimit.side_effect = [ValueError("too high"), None]
        with mock.patch.object(worker_cli, "_resource", fake_res):
            eff, hard, raised = _raise_nofile_soft_limit(65536)
        self.assertEqual((eff, hard, raised), (10240, -1, True))
        self.assertEqual(
            fake_res.setrlimit.call_args_list,
            [mock.call(7, (65536, -1)), mock.call(7, (10240, -1))],
        )

    def test_worker_info_reports_tier2_arenas_and_cli_option(self) -> None:
        """Verify worker INFO reports tier2_arenas/tier2_arena_bytes and CLI parses --nvme-arena-bytes."""
        with tempfile.TemporaryDirectory() as td:
            worker = DensorWorker(
                name="t2-arena-info",
                device=torch.device(Backend.CPU),
                vram_budget=64,
                ram_budget=64,
                nvme_cache_dir=td,
                nvme_budget=8192,
                nvme_arena_bytes=1024,
            )
            try:
                worker.store.alloc_tier2(1, (16,), torch.float32)
                info = worker._info()
                self.assertEqual(info["tier2_arenas"], 1)
                self.assertEqual(info["tier2_arena_bytes"], 1024)
            finally:
                worker.close()

        runner = CliRunner()
        res = runner.invoke(worker_cli.app, ["--help"])
        self.assertEqual(res.exit_code, 0)
        self.assertIn("--nvme-arena-bytes", res.output)
        self.assertIn("DENSOR_NVME_ARENA_BYTES", res.output)

    def test_tier2_budget_exceeded_and_memory_tier_labels(self) -> None:
        """Verify Tier-2 budget enforcement raises ``MemoryError`` when exceeded."""
        with tempfile.TemporaryDirectory() as td:
            store = ShardStore(
                device=torch.device(Backend.CPU),
                total_vram=8 * _GIB,
                host_ram_total=64 * _GIB,
                vram_budget=256,
                ram_budget=256,
                nvme_cache_dir=td,
                nvme_budget=256,
            )
            with self.assertRaises(MemoryError):
                store.alloc_tier2(99, (64, 8), torch.float32)
            store.close()


class WorkerTier2Tests(unittest.TestCase):
    """Integration tests for Tier-2 oversized allocation, inspection, and async read-ahead."""

    def tearDown(self) -> None:
        """Reset runtime state between tests."""
        _reset_runtime()

    def test_oversized_tier2_alloc_inspect_ops_and_nvme_budget(self) -> None:
        """Allocate/inspect a shard larger than combined VRAM + RAM, with Tier-2 ops working."""
        with tempfile.TemporaryDirectory() as td:
            worker = DensorWorker(
                name="tier2-ops",
                device=torch.device(Backend.CPU),
                vram_budget=256,
                ram_budget=512,
                nvme_cache_dir=td,
                nvme_budget=64 * 1024,
            )
            try:
                shape = [16, 32]
                resp, _ = worker.handle(
                    {"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": 10, "shape": shape, "dtype": "float32"},
                    b"",
                )
                self.assertTrue(resp["ok"])
                self.assertEqual(worker._shard_tier(10), MemoryTier.TIER2)
                worker.handle(
                    {"cmd": RpcCommand.INPLACE_INIT, "shard_id": 10, "op": InplaceInitOp.FILL, "value": 4.25},
                    b"",
                )
                get_resp, get_raw = worker.handle({"cmd": RpcCommand.GET, "shard_id": 10}, b"")
                self.assertEqual(get_resp["tier"], MemoryTier.TIER2)
                got = unpack_tensor(get_raw, get_resp["shape"], get_resp["dtype"])
                self.assertTrue(torch.allclose(got, torch.full((16, 32), 4.25)))

                slice_resp, slice_raw = worker.handle(
                    {"cmd": RpcCommand.GET_SLICE, "shard_id": 10, "ranges": [[[0, 2]], [[0, 4]]]},
                    b"",
                )
                self.assertEqual(slice_resp["tier"], MemoryTier.TIER2)
                sub = unpack_tensor(slice_raw, slice_resp["shape"], slice_resp["dtype"])
                self.assertTrue(torch.allclose(sub, torch.full((2, 4), 4.25)))

                info = worker._info()
                self.assertTrue(info["tier2_enabled"])
                self.assertEqual(info["tier2_used"], 16 * 32 * 4)
                self.assertEqual(info["tier2_shards"], 1)
                self.assertEqual(info["tier2_total"], 64 * 1024)
                self.assertGreaterEqual(info["direct_tier2_allocs"], 1)
            finally:
                worker.close()
            self.assertEqual(list(Path(td).glob("*.bin")), [])

    def test_async_prefetch_worker_rpc_and_telemetry(self) -> None:
        """Verify PREFETCH asynchronously promotes Tier-2 shards into Tier-1 RAM."""
        with tempfile.TemporaryDirectory() as td:
            worker = DensorWorker(
                name="tier2-prefetch",
                device=torch.device(Backend.CPU),
                vram_budget=256,
                ram_budget=256,
                nvme_cache_dir=td,
                nvme_budget=64 * 1024,
            )
            try:
                for sid in range(1, 6):
                    payload = torch.full((4, 8), float(sid), dtype=torch.float32).numpy().tobytes()
                    worker.handle(
                        {"cmd": RpcCommand.PUT, "shard_id": sid, "shape": [4, 8], "dtype": "float32"},
                        payload,
                    )
                tier2_ids = [sid for sid in range(1, 6) if worker._shard_tier(sid) == MemoryTier.TIER2]
                self.assertTrue(tier2_ids)
                target = tier2_ids[0]
                resp, _ = worker.handle({"cmd": RpcCommand.PREFETCH, "shard_ids": [target]}, b"")
                self.assertTrue(resp["ok"])
                self.assertGreaterEqual(resp["queued"], 1)
                for _ in range(100):
                    if worker._shard_tier(target) == MemoryTier.TIER1:
                        break
                    time.sleep(0.01)
                self.assertEqual(worker._shard_tier(target), MemoryTier.TIER1)
                info = worker._info()
                self.assertGreaterEqual(info["tier2_prefetches"], 1)
                self.assertGreaterEqual(info["tier2_prefetch_bytes"], 128)
            finally:
                worker.close()


class DirectSafetensorsLoaderTests(unittest.TestCase):
    """End-to-end tests for header-only parallel load_safetensors."""

    def tearDown(self) -> None:
        """Reset runtime state between tests."""
        _reset_runtime()

    def test_parallel_direct_load_values_dtype_and_tiny_controller_traffic(self) -> None:
        """Load multi-tensor weights across two workers with metadata-only controller traffic."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tensor_a = torch.arange(256 * 128, dtype=torch.float32).reshape(256, 128) / 7.0
            tensor_b = torch.arange(24, dtype=torch.bfloat16).reshape(4, 6)
            scalar = torch.tensor(3.5, dtype=torch.float32)
            empty = torch.empty((0, 4), dtype=torch.float32)
            path = root / "model.safetensors"
            write_safetensors(path, {"a": tensor_a, "b": tensor_b, "scalar": scalar, "empty": empty})

            with LocalCluster(
                num_workers=2,
                device=Backend.CPU,
                vram_budget=32 * 1024,
                ram_budget=2 * _MIB,
                nvme_cache_dir=str(root / "nvme"),
                nvme_budget=2 * _MIB,
            ) as lc:
                cluster = densor.RUNTIME._cluster
                assert cluster is not None
                tx0, rx0 = cluster.wire_bytes_total()
                loaded = load_safetensors(path)
                tx1, rx1 = cluster.wire_bytes_total()
                self.assertEqual(set(loaded), {"a", "b", "scalar", "empty"})
                self.assertTrue(torch.equal(loaded["a"].cpu(), tensor_a))
                self.assertTrue(torch.equal(loaded["b"].cpu(), tensor_b))
                self.assertEqual(loaded["scalar"].cpu().item(), 3.5)
                self.assertEqual(tuple(loaded["empty"].cpu().shape), (0, 4))
                # Controller traffic is metadata only; the 256*128 float32 payload is 128 KiB.
                self.assertLess((tx1 - tx0) + (rx1 - rx0), 32 * 1024)
                entry_a = densor.RUNTIME._get_entry(loaded["a"])
                self.assertEqual(len(entry_a.shards), 2)
                self.assertEqual(entry_a.shards[0].start, 0)
                self.assertEqual(entry_a.shards[1].start, 128)
                self.assertEqual(entry_a.shards[0].end, 128)
                self.assertEqual(entry_a.shards[1].end, 256)
                self.assertGreater(sum(w._info()["tier1_used"] for w in lc.workers), 0)

                converted = load_safetensors(path, dtype=torch.float16)
                self.assertEqual(converted["a"].dtype, torch.float16)
                self.assertTrue(torch.allclose(converted["a"].cpu().float(), tensor_a, atol=1e-2, rtol=1e-3))

                tier2_loaded = load_safetensors(path, tier=MemoryTier.TIER2)
                self.assertTrue(all(sh.tier == MemoryTier.TIER2 for sh in densor.RUNTIME._get_entry(tier2_loaded["a"]).shards))
                self.assertTrue(torch.equal(tier2_loaded["a"].cpu(), tensor_a))
                self.assertGreater(sum(w._info()["tier2_used"] for w in lc.workers), 0)

    def test_directory_index_multi_file_and_metadata_only_rpc(self) -> None:
        """Resolve directory index JSON shards and verify RPC payload bytes stay tiny."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t1 = torch.randn(64, 64, dtype=torch.float32)
            t2 = torch.arange(32, dtype=torch.int64).reshape(8, 4)
            write_safetensors(root / "model-00001-of-00002.safetensors", {"p1": t1})
            write_safetensors(root / "model-00002-of-00002.safetensors", {"p2": t2})
            index = {
                "metadata": {"total_size": t1.numel() * t1.element_size() + t2.numel() * t2.element_size()},
                "weight_map": {
                    "p1": "model-00001-of-00002.safetensors",
                    "p2": "model-00002-of-00002.safetensors",
                },
            }
            (root / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
            with LocalCluster(
                num_workers=2,
                device=Backend.CPU,
                vram_budget=32 * 1024,
                ram_budget=4 * _MIB,
                nvme_cache_dir=str(root / "nvme"),
                nvme_budget=4 * _MIB,
            ) as lc:
                loaded = load_safetensors(root)
                self.assertTrue(torch.equal(loaded["p1"].cpu(), t1))
                self.assertTrue(torch.equal(loaded["p2"].cpu(), t2))
                self.assertEqual(len(densor.RUNTIME._get_entry(loaded["p2"]).shards), 2)
                # Prefetch API queues Tier-2 shards without error.
                tier2_loaded = load_safetensors(root, tier=MemoryTier.TIER2)
                self.assertGreaterEqual(densor.prefetch(tier2_loaded["p1"]), 1)
                _ = lc

    def test_60gib_sparse_checkpoint_controller_rss_under_512mib(self) -> None:
        """Load a 60+ GiB sparse safetensors header while keeping controller RSS bounded."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root / "huge.safetensors"
            # Four 16 GiB bfloat16 tensors = 64 GiB logical checkpoint, stored as a sparse file.
            shapes = [(1024, 1024, 8192), (1024, 1024, 8192), (1024, 1024, 8192), (1024, 1024, 8192)]
            header: dict[str, Any] = {}
            cursor = 0
            for idx, shape in enumerate(shapes):
                numel = 1024 * 1024 * 8192
                nbytes = numel * 2
                header[f"w{idx}"] = {
                    "dtype": "BF16",
                    "shape": list(shape),
                    "data_offsets": [cursor, cursor + nbytes],
                }
                cursor += nbytes
            hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
            with path.open("wb") as fh:
                fh.write(struct.pack("<Q", len(hb)))
                fh.write(hb)
                fh.truncate(8 + len(hb) + cursor)
            self.assertGreater(path.stat().st_size, 60 * _GIB)
            # Validate controller-only header parsing touches no payload bytes.
            _, infos = parse_safetensors_header(path)
            self.assertEqual(len(infos), 4)

            # Run against synthetic workers that acknowledge descriptors without reading 64 GiB.
            import socket
            import threading

            from densor.worker import _serve_client

            workers: list[_HeaderOnlyWorker] = []
            servers: list[socket.socket] = []
            endpoints: list[dict[str, Any]] = []
            for idx in range(2):
                cache_dir = root / f"nvme-{idx}"
                cache_dir.mkdir()
                w = _HeaderOnlyWorker(f"header-{idx}", torch.device(Backend.CPU), str(cache_dir))
                srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                srv.bind(("127.0.0.1", 0))
                port = int(srv.getsockname()[1])
                srv.listen(16)

                def _accept(s: socket.socket = srv, worker: DensorWorker = w) -> None:
                    """Serve connections for one synthetic header-only worker.

                    Args:
                        s: Listening socket.
                        worker: Worker handling RPCs.
                    """
                    while True:
                        try:
                            conn, _ = s.accept()
                        except OSError:
                            break
                        threading.Thread(target=_serve_client, args=(conn, worker), daemon=True).start()

                threading.Thread(target=_accept, daemon=True).start()
                workers.append(w)
                servers.append(srv)
                endpoints.append({"name": f"header-{idx}", "host": "127.0.0.1", "port": port})
            try:
                densor.connect(endpoints)
                gc.collect()
                rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                if sys.platform == "darwin":
                    rss_before_bytes = int(rss_before)
                else:
                    rss_before_bytes = int(rss_before) * 1024
                loaded = load_safetensors(path)
                rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                if sys.platform == "darwin":
                    rss_after_bytes = int(rss_after)
                else:
                    rss_after_bytes = int(rss_after) * 1024
                self.assertEqual(set(loaded), {"w0", "w1", "w2", "w3"})
                self.assertLess(rss_after_bytes - rss_before_bytes, 512 * _MIB)
                self.assertLess(rss_after_bytes, 1024 * _MIB)
                descs = [d for w in workers for d in w.loaded_descriptors]
                self.assertEqual(len(descs), 8)
                self.assertTrue(any(d["start"] > 0 for d in descs))
            finally:
                if densor.RUNTIME._cluster is not None:
                    densor.RUNTIME._cluster.close()
                    densor.RUNTIME._cluster = None
                for srv in servers:
                    srv.close()
                for w in workers:
                    w.close()
                _reset_runtime()

    def test_device_spec_helper_and_header_error(self) -> None:
        """Verify device spec helper recognizes densor forms and malformed headers raise."""
        self.assertTrue(is_densor_device_spec("densor:0"))
        self.assertTrue(is_densor_device_spec(torch.device("densor:0")))
        self.assertFalse(is_densor_device_spec("cuda:0"))
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.safetensors"
            bad.write_bytes(b"1234")
            with self.assertRaises(ValueError):
                parse_safetensors_header(bad)

    def test_telemetry_includes_tier2_fields(self) -> None:
        """Verify INFO, NVML state updater, and status formatting expose Tier-2 telemetry."""
        with tempfile.TemporaryDirectory() as td:
            worker = DensorWorker(
                name="tier2-telemetry",
                device=torch.device(Backend.CPU),
                vram_budget=64,
                ram_budget=64,
                nvme_cache_dir=td,
                nvme_budget=1024,
            )
            try:
                worker.handle(
                    {"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": 1, "shape": [8, 8], "dtype": "float32"},
                    b"",
                )
                info = worker._info()
            finally:
                worker.close()
            self.assertTrue(info["tier2_enabled"])
            self.assertEqual(info["tier2_used"], 256)
            state_mod = _load_state_updater()
            payload = state_mod.build_cluster_state_payload([info])
            self.assertEqual(payload["tier2_used"], 256)
            self.assertEqual(payload["tier2_total"], 1024)
            self.assertEqual(payload["total_bytes"], info["tier0_total"] + info["tier1_total"] + info["tier2_total"])

            from unittest import mock

            fake_worker_info = {
                "name": "tier2-node",
                "backend": Backend.CPU,
                "device_name": "CPU",
                "total_vram": 1024,
                "used_vram": 0,
                "tier0_total": 64,
                "tier0_used": 0,
                "tier1_total": 64,
                "tier1_used": 0,
                "tier2_total": 1024,
                "tier2_used": 256,
                "tier2_enabled": True,
                "tier0_shards": 0,
                "tier1_shards": 0,
                "tier2_shards": 1,
                "evictions": 0,
                "torch_allocated": 0,
                "num_shards": 1,
            }
            with mock.patch.object(device_module, "cluster_info", return_value=[fake_worker_info]):
                status = device_module.format_status()
            self.assertIn("Tier-2=", status)
            self.assertIn("tier2=", status)

            from densor.dashboard.schemas import TierSummary, UnifiedPoolInfo, WorkerInfo
            from densor.dashboard.state import DashboardState
            from densor.enums import WorkerStatus

            worker_model = WorkerInfo(
                name="tier2-node",
                endpoint="127.0.0.1:7701",
                host="127.0.0.1",
                port=7701,
                status=WorkerStatus.ONLINE,
                backend=Backend.CPU,
                device_name="CPU",
                tier2_enabled=True,
                tier2_used_bytes=256,
                tier2_total_bytes=1024,
                tier2_shards=1,
                tier2_spills=2,
                tier2_promotions=1,
                tier2_prefetches=1,
                nvme_cache_dir="/tmp/nvme",
                nvme_budget_bytes=1024,
            )
            self.assertTrue(worker_model.tier2_enabled)
            self.assertEqual(worker_model.tier2_spills, 2)
            summary = TierSummary(tier0_bytes=1, tier0_shards=1, tier1_bytes=2, tier1_shards=1, tier2_bytes=3, tier2_shards=1)
            self.assertEqual(summary.tier2_shards, 1)
            unified_model = UnifiedPoolInfo(tier2_used_bytes=256, tier2_total_bytes=1024, tier2_shards=1)
            self.assertEqual(unified_model.tier2_shards, 1)

            enriched_cost = {
                **fake_worker_info,
                "num_shards": 1,
                "tier2_enabled": True,
                "tier2_shards": 1,
                "tier2_spills": 2,
                "tier2_promotions": 1,
                "tier2_prefetches": 1,
                "vram_budget_bytes": 64,
                "ram_budget_bytes": 64,
                "nvme_cache_dir": "/tmp/nvme",
                "nvme_budget_bytes": 1024,
            }
            dash_state = DashboardState(enable_probe=False)
            try:
                topo = dash_state.build_topology([enriched_cost])
            finally:
                dash_state.close()
            worker_metrics = topo["nodes"][1]["metrics"]
            self.assertTrue(worker_metrics["tier2_enabled"])
            self.assertEqual(worker_metrics["tier2_shards"], 1)
            self.assertEqual(worker_metrics["tier2_spills"], 2)
            self.assertEqual(worker_metrics["nvme_cache_dir"], "/tmp/nvme")


class AuditRegressionTests(unittest.TestCase):
    """Regression tests for Tier-2 mmap lifecycle, multi-host loading, security, and telemetry."""

    def tearDown(self) -> None:
        """Reset global runtime state between tests."""
        _reset_runtime()

    def test_tier2_inplace_ops_free_gc_and_reap_close_mmap(self) -> None:
        """Verify Tier-2 in-place ops avoid mmap aliasing/2x spike and FREE/GC/reap close mmaps."""
        with tempfile.TemporaryDirectory() as td:
            # nvme_budget == exact shard size (512B): any 2x temp file would raise MemoryError.
            worker = DensorWorker(
                name="t2-inplace",
                device=torch.device(Backend.CPU),
                vram_budget=128,
                ram_budget=256,
                nvme_cache_dir=td,
                nvme_budget=512,
                default_lease_ttl_s=0.15,
                reap_interval_s=0.03,
            )
            try:
                raw = torch.ones((8, 16), dtype=torch.float32)  # 512B > ram_budget
                worker.handle(
                    {"cmd": RpcCommand.PUT, "shard_id": 1, "shape": [8, 16], "dtype": SafetensorsDtype.F32.value},
                    raw.numpy().tobytes(),
                )
                self.assertEqual(worker._shard_tier(1), MemoryTier.TIER2)
                entry_before = worker.store.tier2[1]
                mm_before = entry_before._mm
                path_before = entry_before.path
                ptr_before = entry_before.tensor.untyped_storage().data_ptr() if entry_before.tensor is not None else 0

                # In-place UNARY & BINARY on Tier-2 must mutate in place without creating a second file.
                worker.handle(
                    {"cmd": RpcCommand.UNARY, "in_id": 1, "out_id": 1, "op": UnaryOp.ADD_SCALAR, "scalar": 2.0, "inplace": True},
                    b"",
                )
                worker.handle(
                    {
                        "cmd": RpcCommand.BINARY,
                        "a_id": 1,
                        "out_id": 1,
                        "op": BinaryOp.MUL,
                        "inplace": True,
                        "b_shape": [8, 16],
                        "b_dtype": SafetensorsDtype.F32.value,
                    },
                    torch.full((8, 16), 3.0, dtype=torch.float32).numpy().tobytes(),
                )
                self.assertIs(worker.store.tier2[1], entry_before)
                self.assertEqual(worker.store.tier2[1].path, path_before)
                self.assertEqual(len(list(Path(td).glob("*.bin"))), 1)
                self.assertTrue(torch.allclose(worker.store[1], torch.full((8, 16), 9.0)))

                # put_tier2 with same storage must be an in-place no-op.
                worker.store.put_tier2(1, worker.store[1])
                self.assertIs(worker.store.tier2[1], entry_before)
                self.assertEqual(ptr_before, worker.store[1].untyped_storage().data_ptr())

                # FREE must close _mm immediately and unlink backing file.
                worker.handle({"cmd": RpcCommand.FREE, "shard_ids": [1]}, b"")
                self.assertNotIn(1, worker.store)
                self.assertFalse(path_before.exists())
                if mm_before is not None:
                    self.assertTrue(mm_before.closed)

                # put_tier1 on a Tier-2 shard that fits in Tier-1 must copy to RAM and close _mm.
                small = torch.full((4, 16), 5.0, dtype=torch.float32)  # 256B <= ram_budget
                worker.store.put_tier2(2, small)
                t2_entry = worker.store.tier2[2]
                t2_mm = t2_entry._mm
                t2_path = t2_entry.path
                t2_ptr = t2_entry.tensor.untyped_storage().data_ptr() if t2_entry.tensor is not None else 0
                worker.store.put_tier1(2, worker.store[2])
                self.assertEqual(worker.store.tier_of(2), MemoryTier.TIER1)
                self.assertNotEqual(worker.store[2].untyped_storage().data_ptr(), t2_ptr)
                self.assertFalse(t2_path.exists())
                if t2_mm is not None:
                    self.assertTrue(t2_mm.closed)

                # GC and session-lease reap must close _mm and unlink Tier-2 files.
                worker.handle(
                    {"cmd": RpcCommand.REGISTER_SESSION, "session_id": "sess-gc", "lease_ttl_s": 5.0},
                    b"",
                )
                worker.handle(
                    {
                        "cmd": RpcCommand.ALLOC_EMPTY,
                        "shard_id": 3,
                        "shape": [8, 16],
                        "dtype": SafetensorsDtype.F32.value,
                        "session_id": "sess-gc",
                    },
                    b"",
                )
                e3_mm = worker.store.tier2[3]._mm
                e3_path = worker.store.tier2[3].path
                gc_resp, _ = worker.handle({"cmd": RpcCommand.GC, "session_id": "sess-gc"}, b"")
                self.assertEqual(gc_resp["freed"], 1)
                self.assertEqual(gc_resp["freed_bytes"], 512)
                self.assertFalse(e3_path.exists())
                if e3_mm is not None:
                    self.assertTrue(e3_mm.closed)

                worker.handle(
                    {"cmd": RpcCommand.REGISTER_SESSION, "session_id": "sess-reap", "lease_ttl_s": 0.05},
                    b"",
                )
                worker.handle(
                    {
                        "cmd": RpcCommand.ALLOC_EMPTY,
                        "shard_id": 4,
                        "shape": [8, 16],
                        "dtype": SafetensorsDtype.F32.value,
                        "session_id": "sess-reap",
                    },
                    b"",
                )
                e4_mm = worker.store.tier2[4]._mm
                e4_path = worker.store.tier2[4].path
                reap_res = worker.reap_expired_sessions(now_mono=time.monotonic() + 10.0)
                self.assertEqual(reap_res["freed_shards"], 1)
                self.assertEqual(reap_res["freed_bytes"], 512)
                self.assertFalse(e4_path.exists())
                if e4_mm is not None:
                    self.assertTrue(e4_mm.closed)
            finally:
                worker.close()

    def test_tier2_only_mode_ram_budget_zero(self) -> None:
        """Verify --ram-budget 0 --nvme-cache-dir preserves vram_budget and spills directly T0<->T2."""
        with tempfile.TemporaryDirectory() as td:
            worker = DensorWorker(
                name="t2-only",
                device=torch.device(Backend.CPU),
                vram_budget=256,
                ram_budget=0,
                nvme_cache_dir=td,
                nvme_budget=4096,
            )
            try:
                self.assertFalse(worker.store.tier1_enabled)
                self.assertTrue(worker.store.tier2_enabled)
                self.assertEqual(worker.vram_budget, 256)
                self.assertEqual(worker.ram_budget, 0)
                self.assertTrue(worker.store.explicit_vram_budget)
                info0 = worker._info()
                self.assertFalse(info0["tier1_enabled"])
                self.assertEqual(info0["tier1_total"], 0)
                self.assertEqual(info0["tier0_total"], 256)

                for sid in (1, 2, 3):
                    worker.store.put_tier0(sid, torch.full((4, 8), float(sid), dtype=torch.float32))
                self.assertEqual(worker.store.tier_of(1), MemoryTier.TIER2)
                self.assertEqual(worker.store.tier_of(2), MemoryTier.TIER0)
                self.assertEqual(worker.store.tier_of(3), MemoryTier.TIER0)
                self.assertEqual(worker.store.tier0_to_tier2_bytes, 128)
                self.assertEqual(worker.store.tier2_spills, 1)

                promoted_t, stats = worker.store.ensure_in_vram(1)
                self.assertTrue(torch.equal(promoted_t, torch.full((4, 8), 1.0)))
                self.assertEqual(worker.store.tier_of(1), MemoryTier.TIER0)
                self.assertGreater(worker.store.tier2_to_tier0_bytes, 0)
                self.assertGreater(worker.store.tier2_promotions, 0)
                self.assertGreater(stats.promoted_from_tier2_bytes, 0)
            finally:
                worker.close()

    def test_multi_host_missing_file_streaming_fallback_and_worker_path_map(self) -> None:
        """Verify chunked streaming fallback for missing remote files and explicit worker_path_map."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "controller_models"
            rem_dir = root / "worker1_models"
            src_file = src_dir / "weights.safetensors"
            rem_file = rem_dir / "weights.safetensors"
            w_tensor = torch.arange(64 * 16, dtype=torch.float32).reshape(64, 16) / 3.0
            write_safetensors(src_file, {"w": w_tensor})
            write_safetensors(rem_file, {"w": w_tensor})

            with LocalCluster(
                num_workers=2,
                device=Backend.CPU,
                vram_budget=1024 * 1024,
                ram_budget=1024 * 1024,
            ) as lc:
                # 1. Missing file on worker 1 -> controller streams only worker 1's slice via PUT.
                cluster = densor.RUNTIME._cluster
                assert cluster is not None
                orig_call_rpc = cluster.call_rpc
                stream_calls: list[str] = []

                def _spy_call_rpc(
                    items: list[tuple[int, dict[str, Any], bytes]],
                    *,
                    op_name: str | None = None,
                    call_site: Any = None,
                ) -> list[tuple[dict[str, Any], bytes]]:
                    if op_name == "densor::load_safetensors_stream":
                        stream_calls.extend(str(it[0]) for it in items)
                    return orig_call_rpc(items, op_name=op_name, call_site=call_site)

                with mock.patch.object(cluster, "call_rpc", side_effect=_spy_call_rpc):
                    loaded = load_safetensors(
                        src_file,
                        worker_path_map={1: (str(src_dir), str(root / "missing_dir"))},
                        scatter=SafetensorsScatterMode.CONTROLLER,
                    )
                self.assertEqual(stream_calls, ["1"])
                self.assertTrue(torch.equal(loaded["w"].cpu(), w_tensor))
                del loaded
                gc.collect()
                densor.RUNTIME.sweep_freed()

                # 2. worker_path_map remaps worker 1 to rem_dir without symlink resolution interference.
                stream_calls.clear()
                lc.workers[1].allowed_load_roots = (rem_dir.resolve(),)
                symlink_src = root / "link_models"
                symlink_src.symlink_to(src_dir)
                with mock.patch.object(cluster, "call_rpc", side_effect=_spy_call_rpc):
                    mapped_loaded = load_safetensors(
                        symlink_src / "weights.safetensors",
                        worker_path_map={lc.workers[1].name: (str(symlink_src), str(rem_dir))},
                    )
                self.assertEqual(stream_calls, [])
                self.assertTrue(torch.equal(mapped_loaded["w"].cpu(), w_tensor))

    def test_worker_looks_up_each_file_once_for_each_request(self) -> None:
        """A request with many tensors checks each file once, for present and for missing files."""
        with tempfile.TemporaryDirectory() as td:
            files = [Path(td) / f"part-{i}.safetensors" for i in range(2)]
            for number, path in enumerate(files):
                write_safetensors(path, {f"t{number}.{i}": torch.full((2, 2), float(i)) for i in range(20)})
            files.append(Path(td) / "missing.safetensors")
            worker = DensorWorker(name="lookup-worker", device=torch.device(Backend.CPU))
            shards = [
                {
                    "shard_id": 100 * number + i + 1,
                    "path": str(path),
                    "name": f"t{number}.{i}",
                    "start": 0,
                    "end": 2,
                    "shape": [2, 2],
                    "dtype": "float32",
                }
                for number, path in enumerate(files)
                for i in range(20)
            ]
            try:
                with mock.patch.object(Path, "exists", autospec=True, side_effect=Path.exists) as exists:
                    resp = worker._load_shards({"shards": shards})
                checked = [str(call.args[0]) for call in exists.call_args_list]
                self.assertEqual([checked.count(str(path)) for path in files], [1, 1, 1])
                missing = [r["shard_id"] for r in resp["results"] if r.get("missing_file")]
                self.assertEqual(missing, [201 + i for i in range(20)])
                self.assertEqual(float(worker.shards[107][0, 0]), 6.0)
            finally:
                worker.close()

    def test_client_waits_longer_for_a_request_that_reads_more(self) -> None:
        """A load that takes longer than the base timeout succeeds, and other commands keep it."""
        with tempfile.TemporaryDirectory() as td, LocalCluster(num_workers=1, device=Backend.CPU) as lc:
            src = Path(td) / "weights.safetensors"
            tensor = torch.arange(4096, dtype=torch.float32).reshape(64, 64)
            write_safetensors(src, {"w": tensor})
            cluster = densor.RUNTIME._cluster
            assert cluster is not None
            worker, original = lc.workers[0], lc.workers[0]._load_shards

            def _slow(req: dict[str, Any]) -> dict[str, Any]:
                """Take longer than the base timeout."""
                time.sleep(0.6)
                return original(req)

            with (
                mock.patch.object(worker, "_load_shards", side_effect=_slow) as load,
                mock.patch.object(cluster.workers[0], "timeout", 0.3),
                mock.patch("densor.client._MIN_READ_BYTES_PER_S", 16384 / 2.0),
            ):
                loaded = load_safetensors(src)
                self.assertEqual(load.call_count, 1)
            self.assertTrue(torch.equal(loaded["w"].cpu(), tensor))

    def test_load_requests_count_source_bytes(self) -> None:
        """A cast to a smaller type does not make the requests read more than the limit."""
        entry = {"shape": [8, 4], "dtype": "bfloat16", "read_bytes": 128}
        chunks = _split_load_chunks([(i, dict(entry), None) for i in range(4)], 512, 256)
        self.assertEqual([len(c) for c in chunks], [2, 2])

    def test_load_requests_are_split_by_bytes(self) -> None:
        """A request never carries more than the byte limit, except for one larger shard."""
        sizes = [(8, 4), (8, 4), (64, 4), (8, 4), (8, 4), (8, 4)]
        with tempfile.TemporaryDirectory() as td, LocalCluster(num_workers=2, device=Backend.CPU):
            src = Path(td) / "weights.safetensors"
            tensors = {f"t{i}": torch.arange(a * b, dtype=torch.float32).reshape(a, b) + i for i, (a, b) in enumerate(sizes)}
            write_safetensors(src, tensors)
            cluster = densor.RUNTIME._cluster
            assert cluster is not None
            seen: list[tuple[int, int]] = []
            original = cluster.call_rpc

            def _spy(items: list[tuple[int, dict[str, Any], bytes]], **kwargs: Any) -> list[tuple[dict[str, Any], bytes]]:
                """Record the bytes and the number of shards of each load request."""
                for _worker, req, _raw in items:
                    if req["cmd"] == RpcCommand.LOAD_SHARDS:
                        seen.append((sum(4 * math.prod(d["shape"]) for d in req["shards"]), len(req["shards"])))
                return original(items, **kwargs)

            # Each worker holds half of the rows, so a small shard has 64 bytes and the large one 512.
            with (
                mock.patch.object(cluster, "call_rpc", side_effect=_spy),
                mock.patch("densor.safetensors_loader._LOAD_CHUNK_BYTES", 128),
            ):
                loaded = load_safetensors(src)
            self.assertEqual(sum(count for _, count in seen), 2 * len(sizes))
            self.assertTrue(all(nbytes <= 128 or count == 1 for nbytes, count in seen), seen)
            self.assertEqual(max(count for _, count in seen), 2)
            for name, expected in tensors.items():
                self.assertTrue(torch.equal(loaded[name].cpu(), expected))

    def test_security_header_cap_index_traversal_and_negative_dims(self) -> None:
        """Verify header size cap, dim/offset bounds, index path traversal, and worker root allowlist."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Header length > 100 MiB rejected.
            huge_hdr = root / "huge_hdr.safetensors"
            huge_hdr.write_bytes(struct.pack("<Q", _MAX_SAFETENSORS_HEADER_BYTES + 1) + b"{}")
            with self.assertRaises(ValueError):
                parse_safetensors_header(huge_hdr)

            # 2. Negative dim, bool dim, and negative offset rejected.
            for bad_meta in (
                {"dtype": SafetensorsDtype.F32.name, "shape": [-2, 4], "data_offsets": [0, 32]},
                {"dtype": SafetensorsDtype.F32.name, "shape": [True, 4], "data_offsets": [0, 16]},
                {"dtype": SafetensorsDtype.F32.name, "shape": [2, 2], "data_offsets": [-4, 12]},
            ):
                bad_p = root / "bad_meta.safetensors"
                hb = json.dumps({"w": bad_meta}).encode("utf-8")
                bad_p.write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x00" * 32)
                with self.assertRaises(ValueError):
                    parse_safetensors_header(bad_p)

            # 3. Index path traversal (.. and absolute path) rejected.
            outside = root / "outside.safetensors"
            write_safetensors(outside, {"x": torch.zeros(2, 2)})
            sub = root / "model_dir"
            sub.mkdir()
            (sub / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"x": "../outside.safetensors"}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_safetensors(sub)

            (sub / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"x": str(outside)}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_safetensors(sub)

            # 4. Non-densor device rejected.
            with self.assertRaises(ValueError):
                load_safetensors(outside, device=Backend.CPU)

            # 5. Worker allowed_load_roots and invalid suffix rejected.
            worker = DensorWorker(
                name="sec-worker",
                device=torch.device(Backend.CPU),
                allowed_load_roots=[sub],
            )
            try:
                with self.assertRaises(PermissionError):
                    worker._load_shards(
                        {
                            "shards": [
                                {
                                    "shard_id": 1,
                                    "path": str(outside),
                                    "name": "x",
                                    "start": 0,
                                    "end": 2,
                                    "shape": [2, 2],
                                    "dtype": SafetensorsDtype.F32.value,
                                }
                            ]
                        }
                    )
                txt_file = sub / "not_weights.txt"
                txt_file.write_text("hello", encoding="utf-8")
                with self.assertRaises(ValueError):
                    worker._load_shards(
                        {
                            "shards": [
                                {
                                    "shard_id": 2,
                                    "path": str(txt_file),
                                    "name": "x",
                                    "start": 0,
                                    "end": 2,
                                    "shape": [2, 2],
                                    "dtype": SafetensorsDtype.F32.value,
                                }
                            ]
                        }
                    )
            finally:
                worker.close()

    def test_fp8_preservation_and_keys_filter_under_dtype_cast(self) -> None:
        """Verify dtype=bfloat16 preserves FP8/int64 tensors and keys= filters before LOAD_SHARDS."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root / "mixed.safetensors"
            w_f32 = torch.randn(4, 8, dtype=torch.float32)
            w_e4 = torch.randn(4, 8, dtype=torch.float32).to(torch.float8_e4m3fn)
            w_e5 = torch.randn(4, 8, dtype=torch.float32).to(torch.float8_e5m2)
            idx_i64 = torch.arange(8, dtype=torch.int64)
            unused = torch.ones(4, 4, dtype=torch.float32)
            write_safetensors(
                path,
                {
                    "w_f32": w_f32,
                    "w_e4": w_e4,
                    "w_e5": w_e5,
                    "idx_i64": idx_i64,
                    "unused": unused,
                },
            )
            with LocalCluster(num_workers=2, device=Backend.CPU) as _lc:
                loaded = load_safetensors(
                    path,
                    dtype=torch.bfloat16,
                    keys=["w_f32", "w_e4", "w_e5", "idx_i64"],
                )
                self.assertEqual(set(loaded), {"w_f32", "w_e4", "w_e5", "idx_i64"})
                self.assertEqual(loaded["w_f32"].dtype, torch.bfloat16)
                self.assertEqual(loaded["w_e4"].dtype, torch.float8_e4m3fn)
                self.assertEqual(loaded["w_e5"].dtype, torch.float8_e5m2)
                self.assertEqual(loaded["idx_i64"].dtype, torch.int64)
                self.assertTrue(torch.equal(loaded["w_e4"].cpu().view(torch.uint8), w_e4.view(torch.uint8)))
                self.assertTrue(torch.equal(loaded["w_e5"].cpu().view(torch.uint8), w_e5.view(torch.uint8)))
                self.assertTrue(torch.equal(loaded["idx_i64"].cpu(), idx_i64))

    def test_put_tier0_device_invariant(self) -> None:
        """Verify ShardStore.put_tier0 moves CPU tensors onto target_device_fn device."""
        moved_targets: list[torch.device] = []
        orig_to = torch.Tensor.to

        def _spy_to(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            dev = kwargs.get("device")
            if dev is not None:
                moved_targets.append(torch.device(dev))
                kwargs["device"] = torch.device(Backend.CPU)
                kwargs["non_blocking"] = False
            return orig_to(self_t, *args, **kwargs)

        store = ShardStore(
            device=torch.device("cuda:0"),
            total_vram=16 * _GIB,
            host_ram_total=64 * _GIB,
            vram_budget=1024,
            ram_budget=4096,
            target_device_fn=lambda _dt: torch.device("cuda:0"),
        )
        cpu_tensor = torch.ones((4, 8), dtype=torch.float32)
        with mock.patch.object(torch.Tensor, "to", new=_spy_to):
            store.put_tier0(7, cpu_tensor)
        self.assertEqual(moved_targets, [torch.device("cuda:0")])
        self.assertIn(7, store.tier0)

    def test_full_nvme_budget_prefetch_swap(self) -> None:
        """Verify promote_tier2_to_tier1 reclaims sid's nvme_budget before spilling a Tier-1 victim."""
        with tempfile.TemporaryDirectory() as td:
            store = ShardStore(
                device=torch.device(Backend.CPU),
                total_vram=8 * _GIB,
                host_ram_total=64 * _GIB,
                vram_budget=128,
                ram_budget=256,
                nvme_cache_dir=td,
                nvme_budget=256,
            )
            # 128B per shard: 1 in Tier-0 (128B), 2 in Tier-1 (256B), 2 in Tier-2 (256B -> 100% full!).
            for sid in range(1, 6):
                store.put_tier0(sid, torch.full((4, 8), float(sid), dtype=torch.float32))
            self.assertEqual(store.tier2_bytes(), 256)
            t2_sid = next(iter(store.tier2))
            promoted = store.promote_tier2_to_tier1(t2_sid, count_prefetch=True)
            self.assertEqual(promoted, 128)
            self.assertEqual(store.tier_of(t2_sid), MemoryTier.TIER1)
            self.assertEqual(store.tier2_bytes(), 256)
            store.close()

    def test_mid_load_failure_rollback(self) -> None:
        """Verify mid-load failure frees already-loaded worker shards and cleans RUNTIME._storages."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f1 = root / "part1.safetensors"
            f2 = root / "part2.safetensors"
            write_safetensors(f1, {"w1": torch.ones((8, 8), dtype=torch.float32)})
            # Exceed nvme_budget in part2 with tier=TIER2 to trigger mid-load failure on file 2.
            write_safetensors(f2, {"w2": torch.ones((64, 64), dtype=torch.float32)})

            with LocalCluster(
                num_workers=2,
                device=Backend.CPU,
                vram_budget=1024,
                ram_budget=1024,
                nvme_cache_dir=str(root / "nvme"),
                nvme_budget=512,
            ) as lc:
                with self.assertRaises((RuntimeError, MemoryError)):
                    load_safetensors([f1, f2], tier=MemoryTier.TIER2)
                self.assertEqual(len(densor.RUNTIME._storages), 0)
                for w in lc.workers:
                    info = w._info()
                    self.assertEqual(info["num_shards"], 0)
                    self.assertEqual(info["tier2_used"], 0)

    def test_profiler_tier2_accounting_and_smi_tier2_table(self) -> None:
        """Verify DensorProfiler tracks T0<->T2 DMA separately and densor-smi renders Tier-2 rows."""
        with tempfile.TemporaryDirectory() as td:
            with LocalCluster(
                num_workers=2,
                device=Backend.CPU,
                vram_budget=256,
                ram_budget=0,
                nvme_cache_dir=td,
                nvme_budget=8192,
            ) as lc:
                with densor.profile(print_summary=False) as prof:
                    a = torch.ones((16, 8), dtype=torch.float32, device=Backend.DENSOR)  # 256B/worker
                    b = torch.ones((16, 8), dtype=torch.float32, device=Backend.DENSOR)  # spills a to T2
                    c = a + b  # promotes a back from T2 -> T0
                    densor.synchronize()
                    _ = c.cpu()
                    del a, b, c
                self.assertGreater(prof.tier0_to_tier2_bytes, 0)
                self.assertGreater(prof.tier2_to_tier0_bytes, 0)
                self.assertGreater(prof.tier2_spills, 0)
                self.assertGreater(prof.tier2_promotions, 0)
                self.assertEqual(prof.tier0_to_tier1_bytes, 0)
                self.assertGreaterEqual(
                    prof.tier2_dma_bytes,
                    prof.tier0_to_tier2_bytes + prof.tier2_to_tier0_bytes,
                )
                d = prof.to_dict()
                self.assertEqual(d["tier0_to_tier2_bytes"], prof.tier0_to_tier2_bytes)
                self.assertEqual(d["tier2_to_tier0_bytes"], prof.tier2_to_tier0_bytes)
                self.assertIn("T0->T2=", prof.summary())

                workers_arg = ",".join(f"{ep['name']}={ep['host']}:{ep['port']}" for ep in lc.endpoints)
                with smi.ClusterPoller(smi.parse_workers_spec(workers_arg)) as poller:
                    snap = smi.collect_snapshot(poller=poller, include_local_probe=False)
                table = smi.render_table(snap, now_str="Sun Dec 13 12:47:15 2026")
                self.assertIn("Tier-2 NVMe", table)
                self.assertIn("Tier-2 NVMe Pool", table)
                for line in table.splitlines():
                    self.assertEqual(len(line), 91)

    def test_tier2_host_op_fallbacks(self) -> None:
        """Verify COPY_VIEW, CAT, INDEX_SELECT, TERNARY, SDPA, LN_BWD, RMS_BWD work on Tier-2 shards."""
        with tempfile.TemporaryDirectory() as td:
            worker = DensorWorker(
                name="t2-host-ops",
                device=torch.device(Backend.CPU),
                vram_budget=64,
                ram_budget=0,
                nvme_cache_dir=td,
                nvme_budget=1024 * 1024,
            )
            try:
                def _put(sid: int, t: torch.Tensor) -> None:
                    worker.handle(
                        {
                            "cmd": RpcCommand.PUT,
                            "shard_id": sid,
                            "shape": list(t.shape),
                            "dtype": SafetensorsDtype.F32.value,
                            "tier": MemoryTier.TIER2,
                        },
                        t.contiguous().numpy().tobytes(),
                    )

                x = torch.randn(4, 2, 4, 8, dtype=torch.float32)  # > 64B -> Tier-2
                _put(1, x)
                _put(2, x + 1.0)

                # COPY_VIEW
                r_cv, _ = worker.handle(
                    {"cmd": RpcCommand.COPY_VIEW, "src_id": 1, "dst_id": 3, "in_view": {"shape": [4, 2, 4, 8]}},
                    b"",
                )
                self.assertTrue(r_cv["ok"])

                # CAT
                r_cat, _ = worker.handle(
                    {"cmd": RpcCommand.CAT, "in_ids": [1, 2], "out_id": 4, "dim": 0},
                    b"",
                )
                self.assertTrue(r_cat["ok"])

                # INDEX_SELECT
                idx_t = torch.tensor([0, 2], dtype=torch.int64)
                worker.handle(
                    {
                        "cmd": RpcCommand.PUT,
                        "shard_id": 5,
                        "shape": [2],
                        "dtype": SafetensorsDtype.I64.value,
                        "tier": MemoryTier.TIER2,
                    },
                    idx_t.numpy().tobytes(),
                )
                r_idx, _ = worker.handle(
                    {"cmd": RpcCommand.INDEX_SELECT, "in_id": 1, "index_id": 5, "out_id": 6, "dim": 0},
                    b"",
                )
                self.assertTrue(r_idx["ok"])

                # TERNARY (WHERE)
                cond = x > 0
                worker.handle(
                    {
                        "cmd": RpcCommand.PUT,
                        "shard_id": 7,
                        "shape": list(cond.shape),
                        "dtype": SafetensorsDtype.BOOL.value,
                        "tier": MemoryTier.TIER2,
                    },
                    cond.numpy().tobytes(),
                )
                r_tern, _ = worker.handle(
                    {
                        "cmd": RpcCommand.TERNARY,
                        "op": TernaryOp.WHERE,
                        "a_id": 7,
                        "b_id": 1,
                        "c_id": 2,
                        "out_id": 8,
                    },
                    b"",
                )
                self.assertTrue(r_tern["ok"])

                # SDPA_FWD & SDPA_BWD
                r_sf, _ = worker.handle(
                    {"cmd": RpcCommand.SDPA_FWD, "q_id": 1, "k_id": 1, "v_id": 2, "out_id": 9},
                    b"",
                )
                self.assertTrue(r_sf["ok"])
                r_sb, _ = worker.handle(
                    {
                        "cmd": RpcCommand.SDPA_BWD,
                        "grad_id": 9,
                        "q_id": 1,
                        "k_id": 1,
                        "v_id": 2,
                        "dq_id": 10,
                        "dk_id": 11,
                        "dv_id": 12,
                    },
                    b"",
                )
                self.assertTrue(r_sb["ok"])

                # LAYER_NORM_FWD + LAYER_NORM_BWD + RMS_NORM_FWD + RMS_NORM_BWD
                ln_in = torch.randn(4, 16, dtype=torch.float32)
                _put(20, ln_in)
                _put(21, torch.ones(4, 16, dtype=torch.float32))
                worker.handle(
                    {
                        "cmd": RpcCommand.LAYER_NORM_FWD,
                        "in_id": 20,
                        "out_id": 22,
                        "mean_id": 23,
                        "rstd_id": 24,
                        "normalized_shape": [16],
                        "eps": 1e-5,
                    },
                    b"",
                )
                r_lnb, _ = worker.handle(
                    {
                        "cmd": RpcCommand.LAYER_NORM_BWD,
                        "grad_id": 21,
                        "in_id": 20,
                        "mean_id": 23,
                        "rstd_id": 24,
                        "grad_in_id": 25,
                        "normalized_shape": [16],
                        "output_mask": [True, False, False],
                    },
                    b"",
                )
                self.assertTrue(r_lnb["ok"])

                worker.handle(
                    {
                        "cmd": RpcCommand.RMS_NORM_FWD,
                        "in_id": 20,
                        "out_id": 26,
                        "rstd_id": 27,
                        "normalized_shape": [16],
                        "eps": 1e-5,
                    },
                    b"",
                )
                r_rmsb, _ = worker.handle(
                    {
                        "cmd": RpcCommand.RMS_NORM_BWD,
                        "grad_id": 21,
                        "in_id": 20,
                        "rstd_id": 27,
                        "grad_in_id": 28,
                        "normalized_shape": [16],
                        "need_x": True,
                        "need_w": False,
                    },
                    b"",
                )
                self.assertTrue(r_rmsb["ok"])
            finally:
                worker.close()

    def test_hf_nested_blob_symlink_loads_cleanly(self) -> None:
        """Verify symlinked safetensors resolving into nested ``blobs/<prefix>/<sha>`` paths load."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            blob_dir = root / "hub" / "blobs" / "ae"
            blob_dir.mkdir(parents=True)
            blob = blob_dir / ("a" * 64)
            w_tensor = torch.arange(32, dtype=torch.float32).reshape(4, 8)
            write_safetensors(blob, {"w": w_tensor})
            snap_dir = root / "hub" / "models--x" / "snapshots" / "rev1"
            snap_dir.mkdir(parents=True)
            snap_file = snap_dir / "model.safetensors"
            snap_file.symlink_to(blob)

            with LocalCluster(num_workers=2, device=Backend.CPU, vram_budget=1024 * 1024, ram_budget=1024 * 1024):
                loaded = load_safetensors(snap_file)
                self.assertTrue(torch.equal(loaded["w"].cpu(), w_tensor))


if __name__ == "__main__":
    unittest.main()
