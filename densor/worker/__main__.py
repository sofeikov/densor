"""Module entrypoint for ``python -m densor.worker``."""

from __future__ import annotations

from .cli import run_process

if __name__ == "__main__":
    run_process()
