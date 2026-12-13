"""CLI entrypoint for `python -m densor.judge` and `densor-judge`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from densor.smi import parse_workers_spec

from .eviction import DEFAULT_EVICTION_BUDGET
from .runner import ALL_SUITES, format_report, run_judge

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_ERROR = 2


def _parse_suites(raw: str) -> tuple[str, ...]:
    val = raw.strip().lower()
    if not val or val == "all":
        return ALL_SUITES
    parts = [p.strip() for p in val.split(",") if p.strip()]
    for p in parts:
        if p not in ALL_SUITES:
            raise ValueError(f"Unknown suite {p!r}; choose from 'all' or {', '.join(ALL_SUITES)}")
    return tuple(dict.fromkeys(parts))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="densor-judge",
        description="Automated differential correctness, eviction-boundary, and shard-leak verifier for densor.",
    )
    parser.add_argument(
        "--suite",
        default="all",
        help="Suite(s) to run: 'all' or comma-separated subset of ops,autograd,eviction (default: all)",
    )
    parser.add_argument(
        "--case",
        default=None,
        help="Run only cases matching this substring or glob pattern (e.g. ops/unary/exp)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Deterministic PRNG seed for differential op fuzzing",
    )
    parser.add_argument(
        "--fuzz-cases",
        type=int,
        default=40,
        help="Number of randomized differential fuzz cases in ops suite (default: 40)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast smoke subset across all selected suites",
    )
    parser.add_argument(
        "-x",
        "--fail-fast",
        action="store_true",
        help="Stop immediately on the first failed case",
    )
    parser.add_argument(
        "--workers",
        default=None,
        help="Explicit worker endpoints ([name=]host:port,... or JSON array)",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Always spin up ephemeral loopback workers instead of connecting to an active cluster",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="Number of ephemeral local workers when --local or no cluster is running (default: 2)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device for local workers: auto, cpu, mps, cuda (default: auto)",
    )
    parser.add_argument(
        "--eviction-budget",
        default=DEFAULT_EVICTION_BUDGET,
        help=f"Simulated Tier-0 VRAM budget for forced eviction suite (default: {DEFAULT_EVICTION_BUDGET})",
    )
    parser.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        metavar="PATH",
        help="Emit structured JSON report to stdout (if no PATH) or write JSON to PATH",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print per-case PASS/FAIL lines as checks run",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        suites = _parse_suites(args.suite)
        endpoints: list[dict[str, Any]] | None = None
        if args.workers:
            endpoints = parse_workers_spec(args.workers)
            if not endpoints:
                raise ValueError("--workers did not specify any endpoints")
    except Exception as exc:
        print(f"densor.judge: error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    try:
        report = run_judge(
            suites=suites,
            endpoints=endpoints,
            force_local=bool(args.local),
            num_workers=args.num_workers,
            device=args.device,
            seed=args.seed,
            fuzz_cases=args.fuzz_cases,
            quick=bool(args.quick),
            case_filter=args.case,
            fail_fast=bool(args.fail_fast),
            eviction_budget=args.eviction_budget,
            verbose=bool(args.verbose) and args.json != "-",
        )
    except Exception as exc:
        print(f"densor.judge: connection/runtime error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    if args.json == "-":
        print(json.dumps(report.to_dict(), indent=2))
    else:
        if args.json:
            Path(args.json).write_text(json.dumps(report.to_dict(), indent=2))
        print(format_report(report))

    return EXIT_OK if report.ok else EXIT_FAILED
