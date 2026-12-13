"""CLI entrypoint for ``python -m densor.judge`` and ``densor-judge``."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

import typer

from densor.cli_utils import run_typer_cli
from densor.enums import Backend
from densor.logging_utils import configure_logging, get_logger
from densor.smi import parse_workers_spec

from .eviction import DEFAULT_EVICTION_BUDGET
from .runner import ALL_SUITES, format_report, run_judge

logger = get_logger(__name__)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_ERROR = 2

app = typer.Typer(
    name="densor-judge",
    help="Automated differential correctness, eviction-boundary, and shard-leak verifier for densor.",
    add_completion=False,
    rich_markup_mode=None,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def _parse_suites(raw: str) -> tuple[str, ...]:
    """Parse a comma-separated suite filter string into deduplicated suite names.

    Args:
        raw: Suite selector string (``"all"`` or comma-separated suite names).

    Returns:
        Ordered tuple of validated suite names.

    Raises:
        ValueError: If any requested suite name is not in ``ALL_SUITES``.
    """
    val = raw.strip().lower()
    if not val or val == "all":
        return ALL_SUITES
    parts = [p.strip() for p in val.split(",") if p.strip()]
    for p in parts:
        if p not in ALL_SUITES:
            raise ValueError(f"Unknown suite {p!r}; choose from 'all' or {', '.join(ALL_SUITES)}")
    return tuple(dict.fromkeys(parts))


def _normalize_judge_argv(argv: Sequence[str]) -> list[str]:
    """Translate legacy optional-argument ``--json [PATH]`` syntax for Typer.

    Supports ``--json`` (stdout JSON), ``--json -`` (stdout JSON),
    ``--json PATH`` (write JSON file + text summary), and ``--json=PATH``.

    Args:
        argv: Raw CLI argument sequence.

    Returns:
        Normalized argument list targeting ``--json`` (bool) and ``--json-out`` (Path).
    """
    normalized: list[str] = []
    args = list(argv)
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--json":
            if i + 1 < len(args) and not args[i + 1].startswith("-"):
                normalized.extend(["--json-out", args[i + 1]])
                i += 2
            elif i + 1 < len(args) and args[i + 1] == "-":
                normalized.append("--json")
                i += 2
            else:
                normalized.append("--json")
                i += 1
        elif arg.startswith("--json="):
            value = arg.split("=", 1)[1]
            if value == "-":
                normalized.append("--json")
            else:
                normalized.append(f"--json-out={value}")
            i += 1
        else:
            normalized.append(arg)
            i += 1
    return normalized


@app.command(help="Automated differential correctness, eviction-boundary, and shard-leak verifier for densor.")
def judge_cli(
    suite: Annotated[
        str,
        typer.Option("--suite", help="Suite(s) to run: 'all' or comma-separated subset of ops,autograd,eviction."),
    ] = "all",
    case: Annotated[
        str | None,
        typer.Option("--case", help="Run only cases matching this substring or glob pattern (e.g. ops/unary/exp)."),
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Deterministic PRNG seed for differential op fuzzing."),
    ] = None,
    fuzz_cases: Annotated[
        int,
        typer.Option("--fuzz-cases", help="Number of randomized differential fuzz cases in ops suite."),
    ] = 40,
    quick: Annotated[
        bool,
        typer.Option("--quick", help="Run a fast smoke subset across all selected suites."),
    ] = False,
    fail_fast: Annotated[
        bool,
        typer.Option("-x", "--fail-fast", help="Stop immediately on the first failed case."),
    ] = False,
    workers: Annotated[
        str | None,
        typer.Option("--workers", help="Explicit worker endpoints ([name=]host:port,... or JSON array)."),
    ] = None,
    local: Annotated[
        bool,
        typer.Option("--local", help="Always spin up ephemeral loopback workers instead of connecting to an active cluster."),
    ] = False,
    num_workers: Annotated[
        int,
        typer.Option("--num-workers", help="Number of ephemeral local workers when --local or no cluster is running."),
    ] = 2,
    device: Annotated[
        str,
        typer.Option("--device", help="Device for local workers: auto, cpu, mps, cuda."),
    ] = Backend.AUTO,
    eviction_budget: Annotated[
        str,
        typer.Option("--eviction-budget", help="Simulated Tier-0 VRAM budget for forced eviction suite."),
    ] = DEFAULT_EVICTION_BUDGET,
    json_stdout: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON report to stdout (or pass a path via --json PATH / --json-out PATH)."),
    ] = False,
    json_out: Annotated[
        Path | None,
        typer.Option("--json-out", help="Write structured JSON report to PATH while printing the summary report."),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option("-v", "--verbose", help="Log per-case PASS/FAIL lines as checks run."),
    ] = False,
    log_level: Annotated[
        str,
        typer.Option(
            "--log-level",
            envvar="DENSOR_LOG_LEVEL",
            help="Logging level (DEBUG, INFO, WARNING, ERROR).",
        ),
    ] = "INFO",
) -> None:
    """Execute ``densor.judge`` verification suites and emit the CLI report.

    Args:
        suite: Suite filter string (``"all"`` or comma-separated suite names).
        case: Optional case name substring or glob pattern.
        seed: Optional PRNG seed for differential fuzzing.
        fuzz_cases: Number of randomized differential fuzz cases in the ``ops`` suite.
        quick: Whether to run the fast smoke subset across suites.
        fail_fast: Stop immediately after the first failed test case.
        workers: Explicit worker endpoints specification string.
        local: Force ephemeral loopback workers instead of discovering a cluster.
        num_workers: Number of ephemeral workers to start when running locally.
        device: Device type for ephemeral local workers.
        eviction_budget: Simulated Tier-0 VRAM cap for forced eviction tests.
        json_stdout: Emit the JSON report directly to stdout.
        json_out: Optional file path to write the JSON report to.
        verbose: Log per-case pass/fail progress lines during execution.
        log_level: Logging severity level name.

    Raises:
        typer.Exit: Always raised with ``EXIT_OK``, ``EXIT_FAILED``, or ``EXIT_ERROR``.
    """
    configure_logging(level=log_level)

    try:
        suites = _parse_suites(suite)
        endpoints: list[dict[str, Any]] | None = None
        if workers:
            endpoints = parse_workers_spec(workers)
            if not endpoints:
                raise ValueError("--workers did not specify any endpoints")
    except Exception as exc:
        logger.error("densor.judge argument error: %s", exc)
        raise typer.Exit(code=EXIT_ERROR) from exc

    try:
        report = run_judge(
            suites=suites,
            endpoints=endpoints,
            force_local=local,
            num_workers=num_workers,
            device=device,
            seed=seed,
            fuzz_cases=fuzz_cases,
            quick=quick,
            case_filter=case,
            fail_fast=fail_fast,
            eviction_budget=eviction_budget,
            verbose=verbose and not json_stdout,
        )
    except Exception as exc:
        logger.error("densor.judge connection/runtime error: %s", exc)
        raise typer.Exit(code=EXIT_ERROR) from exc

    if json_stdout:
        typer.echo(json.dumps(report.to_dict(), indent=2))
    else:
        if json_out is not None:
            json_out.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        typer.echo(format_report(report))

    raise typer.Exit(code=EXIT_OK if report.ok else EXIT_FAILED)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m densor.judge`` and ``densor-judge``.

    Args:
        argv: Optional sequence of CLI arguments. Uses ``sys.argv[1:]`` when ``None``.

    Returns:
        Exit code: ``EXIT_OK`` (0), ``EXIT_FAILED`` (1), or ``EXIT_ERROR`` (2).
    """
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    norm_argv = _normalize_judge_argv(raw_argv)
    return run_typer_cli(app, argv=norm_argv, prog_name="densor-judge", abort_code=EXIT_ERROR)
