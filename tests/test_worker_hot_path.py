"""Tests for worker byte accounting, idle memory release, colocated operands, and alloc folding."""

from __future__ import annotations

import importlib.util
import random
import sys
import tempfile
import time
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch

import densor
from densor.client import WorkerError, fold_redundant_alloc
from densor.enums import Backend, BinaryOp, RpcCommand, UnaryOp
from densor.judge.cluster import LocalCluster
from densor.worker import DensorWorker
from densor.worker.store import ShardStore

_MIB = 1024 * 1024


def _load_benchmark() -> types.ModuleType:
    """Import ``scripts/benchmark_decode.py`` as a module.

    Returns:
        Loaded benchmark module.
    """
    path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_decode.py"
    spec = importlib.util.spec_from_file_location("densor_test_benchmark_decode", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _record_commands(cluster: LocalCluster) -> list[dict[str, Any]]:
    """Record every request that the in-process workers execute.

    Args:
        cluster: Running loopback cluster.

    Returns:
        Live list that receives request headers, with batches expanded.
    """
    seen: list[dict[str, Any]] = []
    for worker in cluster.workers:
        original: Callable[..., Any] = worker.handle

        def _spy(req: dict[str, Any], payload: bytes, _original: Callable[..., Any] = original) -> Any:
            if req.get("cmd") != RpcCommand.BATCH:
                seen.append(req)
            return _original(req, payload)

        worker.handle = _spy
    return seen


def _pin(tensor: torch.Tensor, worker_idx: int = 0) -> torch.Tensor:
    """Upload a CPU tensor to one worker.

    Args:
        tensor: Source CPU tensor.
        worker_idx: Destination worker index.

    Returns:
        Densor tensor with a single shard on ``worker_idx``.
    """
    from densor.hf_placement import _move_tensor_to_target, parse_device_target

    cluster = densor.RUNTIME._get_cluster()
    return _move_tensor_to_target(tensor, parse_device_target(f"densor:worker:{worker_idx}"), cluster=cluster)


@pytest.fixture
def worker() -> Iterator[DensorWorker]:
    """Yield a CPU worker with a short idle-release delay.

    Yields:
        Worker that is closed after the test.
    """
    w = DensorWorker("hot", torch.device(Backend.CPU), reap_interval_s=0.03, idle_release_s=0.15)
    try:
        yield w
    finally:
        w.close()


def _scan(store: ShardStore) -> tuple[int, int, int]:
    """Compute tier totals with a full scan.

    Args:
        store: Store to scan.

    Returns:
        Tuple of Tier-0, Tier-1, and Tier-2 bytes.
    """
    return (
        sum(store.nbytes(t) for t in store.tier0.values()),
        sum(store.nbytes(t) for t in store.tier1.values()),
        sum(e.nbytes for e in store.tier2.values()),
    )


def test_running_totals_match_full_scan() -> None:
    """Verify every tier total after random inserts, replacements, moves, and removals."""
    rng = random.Random(0)
    with tempfile.TemporaryDirectory() as tmp:
        store = ShardStore(
            device=torch.device(Backend.CPU),
            total_vram=_MIB,
            host_ram_total=_MIB,
            vram_budget=2048,
            ram_budget=2048,
            nvme_cache_dir=tmp,
            nvme_budget=_MIB,
        )
        for step in range(400):
            sid = rng.randrange(16)
            action = rng.randrange(6)
            tensor = torch.zeros(rng.randrange(1, 128))
            if action <= 1:
                store.put_tier0(sid, tensor)
            elif action == 2:
                store[sid] = tensor
            elif action == 3 and sid in store:
                store.ensure_in_vram(sid)
            elif action == 4:
                store.discard(sid)
            elif action == 5 and sid in store.tier0:
                store.tier1[sid] = store.tier0.pop(sid)
            totals = (store.tier0_bytes(), store.tier1_bytes(), store.tier2_bytes())
            assert totals == _scan(store), f"step {step}"
        assert store.evictions > 0 and store.tier2_spills > 0
        store.close()
        assert (store.tier0_bytes(), store.tier1_bytes(), store.tier2_bytes()) == (0, 0, 0)


def test_counted_tier_mapping_methods() -> None:
    """Verify the inherited mapping methods keep the total correct."""
    store = ShardStore(device=torch.device(Backend.CPU), total_vram=_MIB, host_ram_total=_MIB)
    tier = store.tier0
    tier.update({1: torch.zeros(4), 2: torch.zeros(8)})
    tier.setdefault(3, torch.zeros(2))
    assert tier.total_bytes == 56
    tier.move_to_end(1)
    assert tier.popitem(last=False)[0] == 2
    assert tier.popitem()[0] == 1
    assert tier.pop(99, None) is None
    with pytest.raises(KeyError):
        tier.pop(99)
    assert tier.total_bytes == 8


def _alloc_and_free(worker: DensorWorker, nbytes: int) -> None:
    """Allocate one shard and free it.

    Args:
        worker: Target worker.
        nbytes: Shard size in bytes.
    """
    worker.handle({"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": 1, "shape": [nbytes], "dtype": "uint8"}, b"")
    worker.handle({"cmd": RpcCommand.FREE, "shard_ids": [1]}, b"")


def test_free_defers_release_until_idle(worker: DensorWorker) -> None:
    """Verify a large free releases driver memory once, after the idle delay, despite polling."""
    with mock.patch.object(worker, "_empty_cache", wraps=worker._empty_cache) as flush:
        _alloc_and_free(worker, 2 * _MIB)
        assert flush.call_count == 0
        deadline = time.monotonic() + 5.0
        while flush.call_count == 0 and time.monotonic() < deadline:
            worker.handle({"cmd": RpcCommand.INFO}, b"")
            time.sleep(0.02)
        assert flush.call_count == 1
        time.sleep(0.25)
        assert flush.call_count == 1


def test_explicit_empty_cache_releases_at_once(worker: DensorWorker) -> None:
    """Verify ``densor.empty_cache()`` requests and the size threshold."""
    with mock.patch.object(worker, "_empty_cache", wraps=worker._empty_cache) as flush:
        worker.handle({"cmd": RpcCommand.FREE, "shard_ids": []}, b"")
        assert flush.call_count == 1
        _alloc_and_free(worker, 1024)
        time.sleep(0.25)
        assert flush.call_count == 1


@pytest.mark.parametrize("num_workers", [1, 2])
def test_colocated_broadcast_operand_stays_on_worker(num_workers: int) -> None:
    """Verify small operands pass by shard ID and match CPU results.

    Args:
        num_workers: Cluster size.
    """
    torch.manual_seed(0)
    x, w = torch.randn(1, 5, 8), torch.randn(8)
    mask = torch.tensor([True, False] * 4)
    with LocalCluster(num_workers=num_workers, device=Backend.CPU) as cluster:
        dx, dw, dmask, dwide = _pin(x), _pin(w), _pin(mask), _pin(torch.cat([w, w]))
        densor.synchronize()
        seen = _record_commands(cluster)
        out = torch.empty(1, 5, 8, device="densor:0")
        torch.mul(dx, dw, out=out)
        inplace = dx.clone()
        inplace.add_(dw)
        got = [
            dw * dx,
            dx - dw,
            dw - dx,
            dx * dwide[8:],
            dx > dw,
            out,
            inplace,
            dx.masked_fill(dmask, 3.0),
        ]
        densor.synchronize()
        binary = [r for r in seen if r["cmd"] == RpcCommand.BINARY]
        assert not [r for r in seen if r["cmd"] in (RpcCommand.GET, RpcCommand.GET_SLICE)]
        assert len(binary) == len(got)
        assert all(r["a_id"] is not None and r["b_id"] is not None for r in binary)
        want = [w * x, x - w, w - x, x * w, x > w, x * w, x + w, x.masked_fill(mask, 3.0)]
        for idx, (g, e) in enumerate(zip(got, want, strict=True)):
            assert torch.equal(g.cpu(), e), f"case {idx}"


def test_broadcast_operand_that_needs_the_controller() -> None:
    """Verify aliasing, mixed dtypes, and operands on another worker still match CPU."""
    torch.manual_seed(1)
    x, w = torch.randn(1, 4, 8), torch.randn(8)
    with LocalCluster(num_workers=2, device=Backend.CPU):
        rt, dx = densor.RUNTIME, _pin(x)
        row = dx[:, :1]
        dx_views, row_views = rt._resolve_shard_views(dx), rt._resolve_shard_views(row)
        assert dx_views is not None
        assert rt._colocated_small_view(dx, dx_views, row, row_views, BinaryOp.SUB, inplace=False) is not None
        assert rt._colocated_small_view(dx, dx_views, row, row_views, BinaryOp.SUB, inplace=True) is None
        assert torch.equal((_pin(x) * _pin(w.double())).cpu(), x * w.double())
        assert torch.equal((_pin(x) * _pin(w, 1)).cpu(), x * w)


@pytest.mark.parametrize("num_workers", [1, 2])
def test_cat_ignores_empty_one_dimensional_tensors(num_workers: int) -> None:
    """Verify the first HuggingFace ``DynamicCache`` update stays on the worker.

    Args:
        num_workers: Cluster size.
    """
    k = torch.randn(1, 2, 3, 4)
    with LocalCluster(num_workers=num_workers, device=Backend.CPU) as cluster:
        dk, empty = _pin(k), _pin(torch.empty(0))
        densor.synchronize()
        seen = _record_commands(cluster)
        first = torch.cat([empty, dk], dim=-2)
        second = torch.cat([first, dk], dim=-2)
        densor.synchronize()
        assert not [r for r in seen if r["cmd"] == RpcCommand.GET]
        assert torch.equal(first.cpu(), k)
        assert torch.equal(second.cpu(), torch.cat([k, k], dim=-2))
        assert torch.cat([empty, empty]).shape == (0,)


def test_output_allocations_are_folded() -> None:
    """Verify ops do not send ``ALLOC_EMPTY`` for outputs that they replace."""
    x = torch.randn(4, 4)
    with LocalCluster(num_workers=1, device=Backend.CPU) as cluster:
        dx = x.to("densor:0")
        densor.synchronize()
        seen = _record_commands(cluster)
        y = dx
        for _ in range(20):
            y = (y * 0.5) @ dx
        assert torch.allclose(y.cpu(), _chain(x), atol=1e-6)
        allocs = sum(r["cmd"] == RpcCommand.ALLOC_EMPTY for r in seen)
        ops = sum(r["cmd"] in (RpcCommand.UNARY, RpcCommand.MM) for r in seen)
        assert ops == 40
        # A batch can leave between an allocation and its op, so a few may remain.
        assert allocs < ops // 2
        entry = densor.RUNTIME._get_entry(y)
        meta = cluster.workers[0].shard_meta[entry.shards[0].shard_id]
        assert meta["storage_id"] == entry.storage_id
        assert meta["session_id"] == densor.RUNTIME.session_id


def test_result_keeps_the_metadata_of_its_allocation() -> None:
    """Verify a result does not take the storage ID of its input when ``ALLOC_EMPTY`` came first."""
    worker = DensorWorker(name="meta-w0", device=torch.device("cpu"))
    try:
        for sid, storage_id in ((1, 10), (2, 20)):
            alloc = {"shard_id": sid, "shape": [2, 2], "dtype": "float32", "storage_id": storage_id}
            worker.handle({"cmd": RpcCommand.ALLOC_EMPTY, **alloc, "start": 0, "end": 2}, b"")
        worker.handle({"cmd": RpcCommand.UNARY, "op": UnaryOp.NEG, "in_id": 1, "out_id": 2}, b"")
        assert worker.shard_meta[2]["storage_id"] == 20
    finally:
        worker.close()


def _chain(x: torch.Tensor) -> torch.Tensor:
    """Compute the CPU reference for the folding test.

    Args:
        x: Input matrix.

    Returns:
        Result of 20 scale and matmul steps.
    """
    y = x
    for _ in range(20):
        y = (y * 0.5) @ x
    return y


def test_output_survives_a_failed_folded_op() -> None:
    """Verify an ``out=`` tensor stays usable after its op fails on the worker."""
    with LocalCluster(num_workers=1, device=Backend.CPU):
        a = torch.ones(2, 4, dtype=torch.int64, device="densor:0")
        zeros = torch.zeros(2, 4, dtype=torch.int64, device="densor:0")
        densor.synchronize()
        out = torch.empty(2, 4, dtype=torch.int64, device="densor:0")
        with pytest.raises(Exception, match="ZeroDivisionError"):
            torch.floor_divide(a, zeros, out=out)
            densor.synchronize()
        assert out.cpu().shape == (2, 4)
        assert torch.equal(out.fill_(3).cpu(), torch.full((2, 4), 3))


def test_cloned_slice_owns_its_memory() -> None:
    """Verify clones of slices are independent of the source and readable through views."""
    x = torch.arange(1.0, 41.0).reshape(5, 8)
    with LocalCluster(num_workers=1, device=Backend.CPU) as cluster:
        dx = x.to("densor:0")
        row = dx[2].clone()
        want_row = x[2].clone()
        cases = [
            (dx * row[0], x * want_row[0]),
            (dx / row[-1], x / want_row[-1]),
            (dx - row[2:3], x - want_row[2:3]),
            (dx[:, :4] * row[4:], x[:, :4] * want_row[4:]),
            (row[1:].neg(), want_row[1:].neg()),
            (row[1:] + row[:-1], want_row[1:] + want_row[:-1]),
        ]
        for idx, (got, want) in enumerate(cases):
            assert torch.equal(got.cpu(), want), f"case {idx}"
        row.zero_()
        assert torch.equal(dx.cpu(), x)
        want = x.clone()
        want //= want[2, 3].clone()
        dx //= dx[2, 3].clone()
        assert torch.equal(dx.cpu(), want)

        # A view with a nonzero storage offset can still enter the store directly.
        entry = densor.RUNTIME._get_entry(row)
        cluster.workers[0].store[entry.shards[0].shard_id] = x[2]
        assert torch.equal((row[1:] + 0).cpu(), x[2, 1:])


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_mps_zero_dim_operand_with_offset() -> None:
    """Verify small-integer bitwise ops with a 0-D element of a larger tensor on MPS."""
    a = torch.arange(8, dtype=torch.uint8).reshape(2, 4)
    b = torch.tensor([1, 2, 4], dtype=torch.uint8)
    with LocalCluster(num_workers=1, device=Backend.MPS):
        assert torch.equal((a.to("densor:0") ^ b.to("densor:0")[2]).cpu(), a ^ b[2])


def test_uninitialized_tensor_is_still_allocated() -> None:
    """Verify an allocation that no op replaces reaches the worker."""
    with LocalCluster(num_workers=1, device=Backend.CPU) as cluster:
        t = torch.empty(8, 8, device="densor:0")
        densor.synchronize()
        assert densor.RUNTIME._get_entry(t).shards[0].shard_id in cluster.workers[0].store


def test_fold_redundant_alloc_rules() -> None:
    """Verify folding applies only when the next command replaces the whole shard."""
    alloc = {"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": 7, "shape": [2], "dtype": "float32", "storage_id": 70}
    unary = {"cmd": RpcCommand.UNARY, "op": UnaryOp.NEG, "in_id": 1, "out_id": 7}
    folded = fold_redundant_alloc(alloc, unary)
    assert folded == {**unary, "storage_id": 70, "alloc_shape": [2], "alloc_dtype": "float32"}
    assert "storage_id" not in unary
    kept: list[dict[str, Any]] = [
        {**unary, "out_id": 8},
        {**unary, "in_id": 7},
        {**unary, "inplace": True},
        {**unary, "out_view": {"shape": [1], "offset": 0}},
        {"cmd": RpcCommand.BINARY, "op": BinaryOp.ADD, "a_id": 1, "b_id": 7, "out_id": 7},
        {"cmd": RpcCommand.CAT, "in_ids": [1, 7], "out_id": 7, "dim": 0},
        {"cmd": RpcCommand.INPLACE_INIT, "shard_id": 7},
        {"cmd": RpcCommand.FREE, "shard_ids": [7]},
    ]
    for req in kept:
        assert fold_redundant_alloc(alloc, req) is None, req
    assert fold_redundant_alloc({**alloc, "tier": "tier1"}, unary) is None
    assert fold_redundant_alloc(unary, unary) is None


class _CountingModel:
    """Causal LM stub whose next token is the last input token plus one."""

    def __init__(self) -> None:
        """Initialize the recorded input lengths."""
        self.lengths: list[int] = []

    def __call__(self, *, input_ids: torch.Tensor, past_key_values: Any, use_cache: bool) -> types.SimpleNamespace:
        """Return one-hot logits and a cache that counts processed tokens.

        Args:
            input_ids: Token IDs with shape ``[1, length]``.
            past_key_values: Number of tokens processed so far, or ``None``.
            use_cache: Must be ``True``.

        Returns:
            Namespace with ``logits`` and ``past_key_values``.
        """
        assert use_cache
        self.lengths.append(int(input_ids.shape[1]))
        logits = torch.nn.functional.one_hot((input_ids + 1) % 32, 32).float()
        return types.SimpleNamespace(logits=logits, past_key_values=(past_key_values or 0) + int(input_ids.shape[1]))


def test_benchmark_decode_helpers() -> None:
    """Verify cached stepping, timing split, device maps, and the token check."""
    bench = _load_benchmark()
    model = _CountingModel()
    tokens, step_ms, past = bench.greedy_decode(model, torch.tensor([[1, 2, 3]]), 4)
    assert tokens == [4, 5, 6, 7]
    assert model.lengths == [3, 1, 1, 1]
    assert past == 6

    place = bench.DecodePlacement
    result = bench.summarize_steps(place.SINGLE, tokens, [50.0, 3.0, 1.0, 2.0])
    assert (result.prefill_ms, result.ms_per_token, result.p90_ms_per_token) == (50.0, 2.0, 3.0)
    assert len(step_ms) == 4

    pipe = bench.build_device_map(place.PIPELINE, num_layers=5, num_workers=2)
    assert [pipe[f"model.layers.{i}"][-1] for i in range(5)] == ["0", "0", "0", "1", "1"]
    assert pipe["model.embed_tokens"].endswith("0") and pipe["lm_head"].endswith("1")
    with pytest.raises(ValueError, match="native"):
        bench.build_device_map(place.NATIVE, num_layers=1, num_workers=1)

    other = bench.summarize_steps(place.EVEN, [9], [1.0, 1.0])
    assert bench.find_token_mismatches([result, result]) == []
    assert bench.find_token_mismatches([result, other]) == [place.EVEN]


def test_wait_for_metal_lets_other_threads_run() -> None:
    """The worker polls an event, because ``torch.mps.synchronize()`` stops all other threads."""
    worker = DensorWorker("w", torch.device("cpu"))
    event = mock.Mock()
    event.query.side_effect = [False, False, True]
    try:
        with (
            mock.patch.object(worker, "backend", Backend.MPS),
            mock.patch.object(torch.mps.event, "Event", return_value=event),
            mock.patch.object(torch.mps, "synchronize", side_effect=AssertionError("keeps the GIL")),
            mock.patch("time.sleep") as sleep,
        ):
            worker._sync_device()
    finally:
        worker.close()
    event.record.assert_called_once_with()
    assert (event.query.call_count, sleep.call_count) == (3, 2)


@pytest.mark.parametrize("workers", [1, 2])
def test_index_values_match_the_cpu(workers: int) -> None:
    """Verify negative, empty, and wrong indexes on a whole and on a split source.

    Args:
        workers: Number of workers. Two workers split the rows.
    """
    source = torch.arange(40.0).reshape(8, 5)
    negative = torch.tensor([-1, 0, 2, -8])
    empty = torch.empty(0, dtype=torch.long)
    with LocalCluster(num_workers=workers, device=Backend.CPU):
        x = source.to("densor:0")
        for index in (negative, negative.to("densor:0")):
            assert torch.equal(x[index].cpu(), source[negative])
        assert torch.equal(x[2:7][torch.tensor([-1, -5])].cpu(), source[2:7][[-1, -5]])
        for index in (empty, empty.to("densor:0")):
            assert x[index].cpu().shape == (0, 5)
            assert x[:, index].cpu().shape == (8, 0)
        for wrong in (torch.tensor([8]), torch.tensor([-1])):
            with pytest.raises(IndexError, match="out of range"):
                x.index_select(0, wrong)
            # A table on one worker gets the index on this worker, so the error arrives with the next read.
            with pytest.raises((IndexError, WorkerError), match="out of range"):
                torch.nn.functional.embedding(wrong.to("densor:0"), x).cpu()
        with pytest.raises(IndexError, match="out of range"):
            x[torch.tensor([-9])]


def test_negative_index_of_fp8_rows() -> None:
    """A worker moves the bytes of FP8 rows, because torch has no index kernel for FP8 on the CPU."""
    source = torch.arange(12.0).reshape(4, 3).to(torch.float8_e4m3fn)
    with LocalCluster(num_workers=1, device=Backend.CPU):
        found = source.to("densor:0")[torch.tensor([-1, 0]).to("densor:0")].cpu()
    assert found.float().tolist() == [[9.0, 10.0, 11.0], [0.0, 1.0, 2.0]]
