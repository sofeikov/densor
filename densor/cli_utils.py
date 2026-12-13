"""Shared Typer CLI invocation helpers for Densor command-line entrypoints."""

from __future__ import annotations

from collections.abc import Sequence
import sys

import typer


def run_typer_cli(
    app: typer.Typer,
    *,
    argv: Sequence[str] | None,
    prog_name: str,
    abort_code: int = 0,
    exit_on_help: bool = False,
) -> int:
    """Invoke a :class:`typer.Typer` app in non-standalone mode and return an exit code.

    Args:
        app: Configured Typer application instance to execute.
        argv: Optional CLI argument sequence; defaults to ``sys.argv[1:]`` when ``None``.
        prog_name: Program name displayed in usage and error messages.
        abort_code: Exit code returned when ``typer.Abort`` is raised.
        exit_on_help: When ``True``, raise ``SystemExit(0)`` after rendering help
            for ``-h`` or ``--help``.

    Returns:
        Integer process exit code.

    Raises:
        SystemExit: Raised with code ``0`` when ``exit_on_help=True`` and ``-h``
            or ``--help`` is present in ``argv``.
    """
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        result = app(args=raw_argv, prog_name=prog_name, standalone_mode=False)
    except typer.Exit as exc:
        return int(exc.exit_code)
    except typer.Abort:
        return abort_code
    except typer.exceptions.TyperException as exc:
        show = getattr(exc, "show", None)
        if callable(show):
            show()
        return int(getattr(exc, "exit_code", 2))
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 0

    if exit_on_help and any(arg in ("-h", "--help") for arg in raw_argv):
        raise SystemExit(0)
    if isinstance(result, int) and not isinstance(result, bool):
        return result
    return 0
