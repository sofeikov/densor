"""Tests for direct parallel safetensors loading and Tier-2 NVMe mmap backing."""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import resource
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

import densor
from densor import device_module
from densor.enums import Backend, InplaceInitOp, MemoryTier, RpcCommand
from densor.judge.cluster import LocalCluster
from densor.protocol import unpack_tensor
from densor.safetensors_loader import (
    _is_densor_device_spec,
    load_safetensors,
    parse_safetensors_header,
)
from densor.worker import DensorWorker, ShardStore

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024

_SAFETENSORS_DTYPES: dict[torch.dtype, str] = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float64: "F64",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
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
            "dtype": _SAFETENSORS_DTYPES[tensor.dtype],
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
            elem = torch.empty((), dtype=torch.float32).element_size() if desc["dtype"] == "float32" else 1
            results.append({"shard_id": int(desc["shard_id"]), "tier": "tier0", "nbytes": numel * elem})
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
        """Creating many Tier-2 mmap shards must not exhaust RLIMIT_NOFILE on POSIX."""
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
                if os.name == "posix":
                    for entry in store.tier2.values():
                        self.assertIsNone(entry._file)
                if fd_dir is not None and fd_before is not None:
                    fd_after = len(os.listdir(fd_dir))
                    # One descriptor per active mmap object remains on older CPython,
                    # but the backing file handle itself must not stay open (2x fds).
                    self.assertLessEqual(fd_after - fd_before, 256 + 8)
                victim = next(iter(store.tier2))
                entry = store.tier2[victim]
                self.assertIsNotNone(entry.tensor)
                assert entry.tensor is not None
                entry.tensor.fill_(1.0)
                self.assertEqual(float(entry.tensor.sum().item()), 4.0)
            finally:
                store.close()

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

                tier2_loaded = load_safetensors(path, tier="tier2")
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
                tier2_loaded = load_safetensors(root, tier="tier2")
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
                self.assertTrue(any(d["file_offset"] > 8 * _GIB for d in descs))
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
        self.assertTrue(_is_densor_device_spec("densor:0"))
        self.assertTrue(_is_densor_device_spec(torch.device("densor:0")))
        self.assertFalse(_is_densor_device_spec("cuda:0"))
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


if __name__ == "__main__":
    unittest.main()
