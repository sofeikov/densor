"""Suite 3: Forced Tier-0 -> Tier-1 eviction stress tests for densor.judge."""

from __future__ import annotations

import fnmatch
import math
import os
import time
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any
from unittest.mock import patch

import torch

import densor
from densor.enums import Backend
from densor.worker import parse_byte_size

from .cluster import LocalCluster
from .leaks import assert_no_leaks, capture_leak_baseline, flush_and_sync
from .tolerances import (
    EVICTION_NOT_TRIGGERED,
    EXCEPTION,
    WRONG_GRAD,
    CaseResult,
    Failure,
    compare_tensors,
)

DEFAULT_EVICTION_BUDGET = "2MiB"


def _snapshot_eviction_counters() -> dict[str, int]:
    """Aggregate eviction and promotion DMA counters across all cluster workers.

    Returns:
        Dictionary of cumulative ``evictions``, ``promotions``, ``t0_to_t1``, and ``t1_to_t0``.
    """
    infos = densor.cluster_info()
    return {
        "evictions": sum(int(w.get("evictions", 0)) for w in infos),
        "promotions": sum(int(w.get("promotions", 0)) for w in infos),
        "t0_to_t1": sum(int(w.get("tier0_to_tier1_bytes", 0)) for w in infos),
        "t1_to_t0": sum(int(w.get("tier1_to_tier0_bytes", 0)) for w in infos),
    }


def _choose_mlp_dims(min_budget_bytes: int, n_workers: int) -> tuple[int, int]:
    """Size MLP hidden width & odd batch so working set exceeds 3x worker Tier-0 budget.

    Args:
        min_budget_bytes: Tightest worker Tier-0 VRAM cap in bytes.
        n_workers: Number of active cluster workers.

    Returns:
        Tuple of ``(batch_size, hidden_width)``.
    """
    # Target each (H, H) float32 weight matrix shard to ~0.22 * budget per worker
    target_shard_bytes = max(65536.0, min_budget_bytes * 0.22)
    target_tensor_bytes = target_shard_bytes * max(1, n_workers)
    h_raw = int(math.sqrt(target_tensor_bytes / 4.0))
    # Clamp so even 128 MiB budgets stay fast (< ~15s) while still forcing 3-5x oversubscription
    h = max(128, min(2800, (h_raw // 16) * 16 or 128))
    # Odd batch size so dim-0 sharding has uneven rows across workers
    b = max(33, min(1025, ((h // 2) | 1)))
    return b, h


def _case_mlp_adamw_eviction(min_budget: int, n_workers: int, *, quick: bool) -> Failure | None:
    """Train a 6-layer MLP with AdamW under VRAM pressure and verify eviction parity.

    Args:
        min_budget: Tightest worker Tier-0 VRAM cap in bytes.
        n_workers: Number of cluster workers.
        quick: Run 1 step instead of 2 when ``True``.

    Returns:
        :class:`Failure` on mismatch or missing eviction/promotion, else ``None``.
    """
    batch, hidden = _choose_mlp_dims(min_budget, n_workers)
    num_layers = 6
    steps = 1 if quick else 2

    torch.manual_seed(707)
    w_cpus = [
        torch.nn.Parameter((torch.randn(hidden, hidden, dtype=torch.float32) * (1.0 / math.sqrt(hidden))).detach())
        for _ in range(num_layers)
    ]
    b_cpus = [
        torch.nn.Parameter(torch.randn(hidden, dtype=torch.float32) * 0.05)
        for _ in range(num_layers)
    ]
    w_ds = [torch.nn.Parameter(p.detach().to("densor:0")) for p in w_cpus]
    b_ds = [torch.nn.Parameter(p.detach().to("densor:0")) for p in b_cpus]

    opt_cpu = torch.optim.AdamW(w_cpus + b_cpus, lr=1e-3)
    opt_d = torch.optim.AdamW(w_ds + b_ds, lr=1e-3)

    ev_before = _snapshot_eviction_counters()

    for step in range(steps):
        x_cpu = torch.randn(batch, hidden, dtype=torch.float32)
        x_d = x_cpu.to("densor:0")

        opt_cpu.zero_grad()
        hc = x_cpu
        for idx, (wc, bc) in enumerate(zip(w_cpus, b_cpus, strict=True)):
            hc = torch.addmm(bc, hc, wc)
            if idx < num_layers - 1:
                hc = torch.relu(hc)
        loss_cpu = (hc ** 2).mean()
        loss_cpu.backward()

        opt_d.zero_grad()
        hd = x_d
        for idx, (wd, bd) in enumerate(zip(w_ds, b_ds, strict=True)):
            hd = torch.addmm(bd, hd, wd)
            if idx < num_layers - 1:
                hd = torch.relu(hd)
        loss_d = (hd ** 2).mean()
        loss_d.backward()

        err = compare_tensors(loss_d, loss_cpu, scale=2.0, label=f"evict_mlp_step{step}_loss")
        if err:
            return err

        for idx, (wc, wd) in enumerate(zip(w_cpus, w_ds, strict=True)):
            assert wc.grad is not None
            if wd.grad is None:
                return Failure(WRONG_GRAD, f"w[{idx}].grad is None after eviction backward")
            err = compare_tensors(wd.grad, wc.grad, scale=4.0, category=WRONG_GRAD, label=f"step{step}_w{idx}.grad")
            if err:
                return err

        opt_cpu.step()
        opt_d.step()

    for idx, (wc, wd) in enumerate(zip(w_cpus, w_ds, strict=True)):
        err = compare_tensors(wd, wc, scale=2.0, label=f"updated_w{idx}")
        if err:
            return err
    for idx, (bc, bd) in enumerate(zip(b_cpus, b_ds, strict=True)):
        err = compare_tensors(bd, bc, scale=2.0, label=f"updated_b{idx}")
        if err:
            return err

    densor.synchronize()
    ev_after = _snapshot_eviction_counters()
    ev_delta = ev_after["evictions"] - ev_before["evictions"]
    pr_delta = ev_after["promotions"] - ev_before["promotions"]
    t0_t1_delta = ev_after["t0_to_t1"] - ev_before["t0_to_t1"]
    t1_t0_delta = ev_after["t1_to_t0"] - ev_before["t1_to_t0"]

    if ev_delta <= 0 or t0_t1_delta <= 0:
        return Failure(
            EVICTION_NOT_TRIGGERED,
            f"Expected Tier-0->Tier-1 evictions during MLP+AdamW, got evictions={ev_delta}, bytes={t0_t1_delta}",
        )
    if pr_delta <= 0 or t1_t0_delta <= 0:
        return Failure(
            EVICTION_NOT_TRIGGERED,
            f"Expected Tier-1->Tier-0 promotions during MLP+AdamW, got promotions={pr_delta}, bytes={t1_t0_delta}",
        )
    return None


def _case_view_and_inplace_boundary(min_budget: int, n_workers: int) -> Failure | None:
    """Force early tensors to Tier-1, then run in-place, ``.out=``, and view ops on them.

    Args:
        min_budget: Tightest worker Tier-0 VRAM cap in bytes.
        n_workers: Number of cluster workers.

    Returns:
        :class:`Failure` on mismatch or missing eviction/promotion, else ``None``.
    """
    # Allocate enough tensors (~0.45 * budget per worker each) so tensor #0 is guaranteed evicted
    shard_target = max(32768, int(min_budget * 0.45))
    total_elems = (shard_target // 4) * max(1, n_workers)
    cols = 128
    rows = max(7, total_elems // cols)
    if rows % 2 == 0:
        rows += 1

    torch.manual_seed(808)
    ev_before = _snapshot_eviction_counters()

    c_list = [torch.randn(rows, cols, dtype=torch.float32) for _ in range(5)]
    d_list = [c.to("densor:0") for c in c_list]

    # Touch Tier-1 shards via native .out=, native in-place, CPU-fallback in-place, and transposed views
    out_c = torch.empty_like(c_list[0])
    out_d = torch.empty((rows, cols), dtype=torch.float32, device="densor:0")
    torch.ops.aten.relu.out(c_list[0], out=out_c)
    torch.ops.aten.relu.out(d_list[0], out=out_d)

    c_list[1].neg_()
    d_list[1].neg_()

    c_list[0].add_(1.5)
    d_list[0].add_(1.5)

    view_c = (c_list[2].t() * 2.0).sum(dim=0)
    view_d = (d_list[2].t() * 2.0).sum(dim=0)

    err = (
        compare_tensors(d_list[0], c_list[0], label="evicted_inplace_t0")
        or compare_tensors(d_list[1], c_list[1], label="evicted_neg_t1")
        or compare_tensors(out_d, out_c, label="evicted_relu_out")
        or compare_tensors(view_d, view_c, scale=2.0, label="evicted_transposed_sum")
    )
    if err:
        return err

    # Also verify untouched tensors still on Tier-1 match CPU
    for idx in range(1, len(c_list)):
        err = compare_tensors(d_list[idx], c_list[idx], label=f"eviction_t{idx}")
        if err:
            return err

    ev_after = _snapshot_eviction_counters()
    if ev_after["evictions"] - ev_before["evictions"] <= 0:
        return Failure(EVICTION_NOT_TRIGGERED, "view_and_inplace_boundary did not trigger evictions")
    if ev_after["promotions"] - ev_before["promotions"] <= 0:
        return Failure(EVICTION_NOT_TRIGGERED, "view_and_inplace_boundary did not trigger promotions")
    return None


def _case_async_pipeline_eviction(min_budget: int, n_workers: int) -> Failure | None:
    """Verify Tier-0/Tier-1 eviction and promotion under ``DENSOR_ASYNC=1`` pipelining.

    Args:
        min_budget: Tightest worker Tier-0 VRAM cap in bytes.
        n_workers: Number of cluster workers.

    Returns:
        :class:`Failure` on mismatch or missing eviction, else ``None``.
    """
    shard_target = max(32768, int(min_budget * 0.45))
    total_elems = (shard_target // 4) * max(1, n_workers)
    cols = 128
    rows = max(7, total_elems // cols) | 1

    torch.manual_seed(909)
    ev_before = _snapshot_eviction_counters()
    c_items = [torch.randn(rows, cols, dtype=torch.float32) for _ in range(4)]

    with patch.dict(os.environ, {"DENSOR_ASYNC": "1"}):
        d_items = [c.to("densor:0") for c in c_items]
        c_res = (c_items[0] + c_items[1]) * 0.5 - c_items[2]
        d_res = (d_items[0] + d_items[1]) * 0.5 - d_items[2]
        # Force promotion of d_items[0] again while async pipelining is active
        c_res2 = torch.relu(c_res + c_items[0])
        d_res2 = torch.relu(d_res + d_items[0])
        densor.synchronize()

    err = compare_tensors(d_res2, c_res2, scale=2.0, label="async_eviction_res")
    if err:
        return err
    ev_after = _snapshot_eviction_counters()
    if ev_after["evictions"] - ev_before["evictions"] <= 0:
        return Failure(EVICTION_NOT_TRIGGERED, "async_pipeline_eviction did not trigger evictions")
    return None


def run_eviction_suite(
    *,
    budget_spec: str = DEFAULT_EVICTION_BUDGET,
    quick: bool = False,
    case_filter: str | None = None,
    fail_fast: bool = False,
    num_workers: int = 2,
    device: Backend | str = Backend.AUTO,
    on_case_done: Callable[[CaseResult], None] | None = None,
) -> list[CaseResult]:
    """Run forced Tier-0 -> Tier-1 eviction stress tests and assert zero leaks.

    Args:
        budget_spec: Simulated Tier-0 VRAM cap string (for example ``"2MiB"``).
        quick: Run reduced iterations when ``True``.
        case_filter: Optional case substring or glob pattern.
        fail_fast: Stop after the first failure when ``True``.
        num_workers: Number of local workers if spinning up a :class:`LocalCluster`.
        device: Device selector for local workers.
        on_case_done: Optional callback invoked after each test case finishes.

    Returns:
        List of :class:`CaseResult` outcomes for executed eviction cases.
    """
    budget_bytes = parse_byte_size(budget_spec)
    flush_and_sync()
    existing_infos = densor.cluster_info() if densor.RUNTIME._cluster is not None else []
    existing_budgets = [int(w["vram_budget"]) for w in existing_infos if w.get("vram_budget")]

    # Use active cluster directly if every worker already enforces a tight vram_budget (<= 512 MiB)
    use_existing = (
        len(existing_infos) > 0
        and len(existing_budgets) == len(existing_infos)
        and max(existing_budgets) <= 512 * 1024 * 1024
    )

    if use_existing:
        ctx: Any = nullcontext(None)
        eff_budget = min(existing_budgets)
        eff_workers = len(existing_infos)
    else:
        ctx = LocalCluster(
            num_workers=max(1, num_workers),
            device=device,
            vram_budget=budget_bytes,
            name_prefix="evict",
        )
        eff_budget = budget_bytes
        eff_workers = max(1, num_workers)

    results: list[CaseResult] = []
    with ctx:
        baseline = capture_leak_baseline()
        cases: list[tuple[str, Callable[[], Failure | None]]] = [
            ("eviction/mlp_adamw_steps", lambda: _case_mlp_adamw_eviction(eff_budget, eff_workers, quick=quick)),
            ("eviction/view_and_inplace_boundary", lambda: _case_view_and_inplace_boundary(eff_budget, eff_workers)),
            ("eviction/async_pipeline_eviction", lambda: _case_async_pipeline_eviction(eff_budget, eff_workers)),
        ]
        for name, fn in cases:
            if case_filter and case_filter not in name and not fnmatch.fnmatch(name, case_filter):
                continue
            t0 = time.perf_counter()
            failure: Failure | None = None
            ev_before = _snapshot_eviction_counters()
            try:
                failure = fn()
            except Exception as exc:
                failure = Failure(EXCEPTION, f"{type(exc).__name__}: {exc}", case=name)
            ev_after = _snapshot_eviction_counters()
            leak = assert_no_leaks(baseline, strict_tier0_used=True)
            if failure is None and leak is not None:
                failure = leak
            if failure is not None and failure.case is None:
                failure.case = name
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            res = CaseResult(
                name=name,
                suite="eviction",
                ok=failure is None,
                elapsed_ms=elapsed_ms,
                failure=failure,
                meta={
                    "vram_budget_bytes": eff_budget,
                    "evictions": ev_after["evictions"] - ev_before["evictions"],
                    "promotions": ev_after["promotions"] - ev_before["promotions"],
                    "t0_to_t1_bytes": ev_after["t0_to_t1"] - ev_before["t0_to_t1"],
                    "t1_to_t0_bytes": ev_after["t1_to_t0"] - ev_before["t1_to_t0"],
                },
            )
            results.append(res)
            if on_case_done is not None:
                on_case_done(res)
            if fail_fast and not res.ok:
                break

    return results
