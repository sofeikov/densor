"""Shared setup of the test processes."""

from __future__ import annotations

# Some tests replace entries of ``sys.modules`` with ``mock.patch.dict``. At the end, that also removes each module
# that was imported for the first time inside the block. PyTorch imports this module late and cannot import it twice,
# so all later tests of the same process would fail.
import torch._dynamo  # noqa: F401
