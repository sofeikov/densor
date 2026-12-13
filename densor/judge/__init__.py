"""Automated correctness, eviction-boundary, and shard-leak verifier for densor."""

from .cli import EXIT_ERROR, EXIT_FAILED, EXIT_OK, main
from .cluster import LocalCluster, resolve_cluster
from .leaks import assert_no_leaks, capture_leak_baseline, flush_and_sync
from .runner import ALL_SUITES, format_report, run_judge
from .tolerances import (
    ALIAS_VIOLATION,
    EVICTION_NOT_TRIGGERED,
    EXCEPTION,
    SHARD_LEAK,
    WRONG_GRAD,
    WRONG_METADATA,
    WRONG_RESULT,
    CaseResult,
    Failure,
    JudgeReport,
    SuiteSummary,
    compare_tensors,
)

__all__ = [
    "ALL_SUITES",
    "ALIAS_VIOLATION",
    "CaseResult",
    "EVICTION_NOT_TRIGGERED",
    "EXCEPTION",
    "EXIT_ERROR",
    "EXIT_FAILED",
    "EXIT_OK",
    "Failure",
    "JudgeReport",
    "LocalCluster",
    "SHARD_LEAK",
    "SuiteSummary",
    "WRONG_GRAD",
    "WRONG_METADATA",
    "WRONG_RESULT",
    "assert_no_leaks",
    "capture_leak_baseline",
    "compare_tensors",
    "flush_and_sync",
    "format_report",
    "main",
    "resolve_cluster",
    "run_judge",
]
