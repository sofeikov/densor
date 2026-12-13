"""Module entrypoint for `python -m densor.dashboard`."""

from __future__ import annotations

import sys

from .app import main

if __name__ == "__main__":
    sys.exit(main())
