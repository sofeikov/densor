"""Allow `python -m densor.judge`."""

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
