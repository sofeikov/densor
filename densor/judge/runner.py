"""Suite orchestration and human-readable reporting for densor.judge."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from typing import Any, TextIO

import densor
from densor.enums import Backend
from densor.logging_utils import ensure_logging, get_logger

from .autograd import run_autograd_suite
from .cluster import resolve_cluster
from .eviction import DEFAULT_EVICTION_BUDGET, run_eviction_suite
from .leaks import capture_leak_baseline
from .ops import run_ops_suite
from .tolerances import CaseResult, JudgeReport, SuiteSummary

logger = get_logger(__name__)

ALL_SUITES: tuple[str, ...] = ("ops", "autograd", "eviction")


def _format_bytes(n: int) -> str:
    """Format a byte count using binary IEC units.

    Args:
        n: Size in bytes.

    Returns:
        Human-readable byte string.
    """
    val = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if val < 1024.0 or unit == "GiB":
            if unit == "B":
                return f"{int(val)} B"
            return f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{n} B"


def run_judge(
    *,
    suites: Sequence[str] = ALL_SUITES,
    endpoints: list[dict[str, Any]] | None = None,
    force_local: bool = False,
    num_workers: int = 2,
    device: Backend | str = Backend.AUTO,
    seed: int | None = None,
    fuzz_cases: int = 40,
    quick: bool = False,
    case_filter: str | None = None,
    fail_fast: bool = False,
    eviction_budget: str = DEFAULT_EVICTION_BUDGET,
    verbose: bool = False,
    stream: TextIO | None = None,
) -> JudgeReport:
    """Execute requested ``densor.judge`` suites and return a structured :class:`JudgeReport`.

    Args:
        suites: Sequence of suite names to execute (from ``ALL_SUITES``).
        endpoints: Optional explicit list of worker endpoint dictionaries.
        force_local: Always launch ephemeral local workers when ``True``.
        num_workers: Number of ephemeral workers if launching locally.
        device: Device selector string for local workers.
        seed: Optional deterministic PRNG seed.
        fuzz_cases: Number of randomized differential fuzz cases in the ``ops`` suite.
        quick: Run a fast smoke subset across selected suites when ``True``.
        case_filter: Optional case name substring or glob pattern.
        fail_fast: Abort remaining cases/suites on the first failure when ``True``.
        eviction_budget: Simulated Tier-0 VRAM cap string for forced eviction checks.
        verbose: Emit per-case pass/fail progress lines as cases complete.
        stream: Optional explicit output stream for progress lines.

    Returns:
        Aggregated :class:`JudgeReport`.

    Raises:
        ValueError: If any entry in ``suites`` is not in ``ALL_SUITES``.
    """
    resolved_seed = int.from_bytes(os.urandom(4), "little") if seed is None else int(seed)
    suite_list = list(suites)
    for s in suite_list:
        if s not in ALL_SUITES:
            raise ValueError(f"Unknown judge suite {s!r}; expected one of {ALL_SUITES}")

    if verbose and stream is None:
        ensure_logging()
    t_start = time.perf_counter()

    def _on_case(res: CaseResult) -> None:
        """Emit per-case progress to ``stream`` or structured logging.

        Args:
            res: Completed test case result.
        """
        tag = "PASS" if res.ok else "FAIL"
        line = f"  [{tag}] {res.name} ({res.elapsed_ms:.1f} ms)"
        if stream is not None:
            if verbose:
                stream.write(line + "\n")
                stream.flush()
        elif verbose:
            if res.ok:
                logger.info("%s", line)
            else:
                logger.warning("%s", line)
        else:
            logger.debug("%s", line)

    with resolve_cluster(
        endpoints=endpoints,
        force_local=force_local,
        num_workers=num_workers,
        device=device,
    ) as (_eps, mode):
        cluster_infos = densor.cluster_info()
        nodes_str = ", ".join(f"{w['name']}({w['backend']})" for w in cluster_infos)
        header = f"[densor.judge] mode={mode} seed={resolved_seed} nodes=[{nodes_str}]"
        if stream is not None:
            if verbose:
                stream.write(header + "\n")
                stream.flush()
        elif verbose:
            logger.info("%s", header)
        else:
            logger.debug("%s", header)

        baseline = capture_leak_baseline()
        suite_summaries: list[SuiteSummary] = []
        all_results: list[CaseResult] = []
        aborted = False

        if "ops" in suite_list and not aborted:
            st0 = time.perf_counter()
            ops_res = run_ops_suite(
                seed=resolved_seed,
                fuzz_cases=fuzz_cases,
                quick=quick,
                case_filter=case_filter,
                fail_fast=fail_fast,
                baseline=baseline,
                on_case_done=_on_case,
            )
            suite_summaries.append(
                SuiteSummary(
                    name="ops",
                    total=len(ops_res),
                    passed=sum(1 for r in ops_res if r.ok),
                    failed=sum(1 for r in ops_res if not r.ok),
                    elapsed_s=time.perf_counter() - st0,
                )
            )
            all_results.extend(ops_res)
            if fail_fast and any(not r.ok for r in ops_res):
                aborted = True

        if "autograd" in suite_list and not aborted:
            st0 = time.perf_counter()
            ag_res = run_autograd_suite(
                quick=quick,
                case_filter=case_filter,
                fail_fast=fail_fast,
                baseline=baseline,
                on_case_done=_on_case,
            )
            suite_summaries.append(
                SuiteSummary(
                    name="autograd",
                    total=len(ag_res),
                    passed=sum(1 for r in ag_res if r.ok),
                    failed=sum(1 for r in ag_res if not r.ok),
                    elapsed_s=time.perf_counter() - st0,
                )
            )
            all_results.extend(ag_res)
            if fail_fast and any(not r.ok for r in ag_res):
                aborted = True

        if "eviction" in suite_list and not aborted:
            st0 = time.perf_counter()
            ev_res = run_eviction_suite(
                budget_spec=eviction_budget,
                quick=quick,
                case_filter=case_filter,
                fail_fast=fail_fast,
                num_workers=num_workers,
                device=device,
                on_case_done=_on_case,
            )
            ev_meta = {
                "evictions": sum(int(r.meta.get("evictions", 0)) for r in ev_res),
                "promotions": sum(int(r.meta.get("promotions", 0)) for r in ev_res),
                "t0_to_t1_bytes": sum(int(r.meta.get("t0_to_t1_bytes", 0)) for r in ev_res),
                "t1_to_t0_bytes": sum(int(r.meta.get("t1_to_t0_bytes", 0)) for r in ev_res),
            }
            suite_summaries.append(
                SuiteSummary(
                    name="eviction",
                    total=len(ev_res),
                    passed=sum(1 for r in ev_res if r.ok),
                    failed=sum(1 for r in ev_res if not r.ok),
                    elapsed_s=time.perf_counter() - st0,
                    meta=ev_meta,
                )
            )
            all_results.extend(ev_res)

    elapsed_s = time.perf_counter() - t_start
    all_ok = len(all_results) > 0 and all(r.ok for r in all_results)
    return JudgeReport(
        ok=all_ok,
        seed=resolved_seed,
        cluster_info=cluster_infos,
        suites=suite_summaries,
        results=all_results,
        elapsed_s=elapsed_s,
    )


def format_report(report: JudgeReport) -> str:
    """Render a :class:`JudgeReport` into a concise CLI summary.

    Args:
        report: Completed :class:`JudgeReport` instance.

    Returns:
        Formatted multi-line CLI summary string.
    """
    lines: list[str] = []
    nodes = ", ".join(
        f"{w.get('name')} ({str(w.get('backend', '?')).upper()}: {w.get('device_name', '?')})"
        for w in report.cluster_info
    )
    lines.append(f"densor.judge | seed={report.seed} | elapsed={report.elapsed_s:.2f}s")
    lines.append(f"cluster: {nodes}")
    lines.append("")

    for s in report.suites:
        status = "PASS" if s.failed == 0 else "FAIL"
        extra = ""
        if s.name == "eviction" and s.total > 0:
            ev = s.meta.get("evictions", 0)
            pr = s.meta.get("promotions", 0)
            t01 = _format_bytes(int(s.meta.get("t0_to_t1_bytes", 0)))
            t10 = _format_bytes(int(s.meta.get("t1_to_t0_bytes", 0)))
            extra = f" | evictions={ev}, promotions={pr}, T0->T1={t01}, T1->T0={t10}"
        lines.append(f"  [{status}] {s.name:<10s} {s.passed}/{s.total} passed ({s.elapsed_s:.2f}s){extra}")

    failures = [r for r in report.results if not r.ok]
    if failures:
        lines.append("")
        lines.append(f"Failures ({len(failures)}):")
        for res in failures:
            f = res.failure
            cat = f.category if f else "failed"
            msg = f.message if f else "unknown failure"
            lines.append(f"  - {res.name} [{cat}]: {msg}")
            if f:
                for d in f.details:
                    lines.append(f"      {d}")
        first = failures[0]
        lines.append("")
        lines.append(f"rerun: python -m densor.judge --seed {report.seed} --case {first.name}")

    lines.append("")
    total = len(report.results)
    passed = sum(1 for r in report.results if r.ok)
    if total == 0:
        lines.append("FAIL: no test cases matched filter")
    elif report.ok:
        lines.append(f"PASS ({passed}/{total} cases passed, 0 shard leaks)")
    else:
        lines.append(f"FAIL ({len(failures)} failed, {passed}/{total} passed)")
    return "\n".join(lines)
