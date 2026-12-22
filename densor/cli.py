"""Top-level ``densor`` Typer CLI exposing subcommands such as ``densor doctor``."""

from __future__ import annotations

from collections.abc import Sequence

import typer

from .cli_utils import run_typer_cli
from .diagnostics import doctor_command
from .resilience import tunnel_command

app = typer.Typer(
    help="Densor distributed heterogeneous PyTorch backend CLI.",
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode=None,
    context_settings={"help_option_names": ["-h", "--help"]},
)

@app.callback()
def _root() -> None:
    """Top-level command group for the Densor CLI."""


app.command(
    "doctor",
    help="Run Densor environment, ABI, cluster, bandwidth, and NVML diagnostics.",
)(doctor_command)
app.command(
    "tunnel",
    help="Supervise an auto-reconnecting SSH tunnel with sleep/wake recovery.",
)(tunnel_command)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``densor`` and ``python -m densor``.

    Args:
        argv: Optional CLI argument sequence; uses ``sys.argv[1:]`` when ``None``.

    Returns:
        Integer process exit code.
    """
    return run_typer_cli(app, argv=argv, prog_name="densor")


if __name__ == "__main__":
    raise SystemExit(main())
