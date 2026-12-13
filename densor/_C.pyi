"""Type stubs for the compiled ``densor._C`` C++ PrivateUse1 extension."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

def set_callbacks(
    on_alloc: Callable[..., Any],
    fallback: Callable[..., Any],
) -> None:
    """Register Python allocation and boxed-fallback dispatch callbacks.

    Args:
        on_alloc: Callback invoked when an empty PrivateUse1 tensor is allocated.
        fallback: Callback invoked by the PrivateUse1 boxed ATen fallback.
    """


def clear_callbacks() -> None:
    """Clear registered Python callbacks prior to interpreter shutdown."""


def storage_id(tensor: torch.Tensor) -> int:
    """Return the unique ``DensorStorageMeta`` storage identifier for a densor tensor.

    Args:
        tensor: Densor tensor whose underlying storage ID should be queried.

    Returns:
        Unique 64-bit storage identifier integer.
    """


def make_empty_unmaterialized(
    size: Sequence[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create a PrivateUse1 tensor without triggering the Python allocation callback.

    Args:
        size: Output tensor shape dimensions.
        dtype: Output PyTorch scalar data type.

    Returns:
        Unmaterialized ``densor`` tensor backed by a fresh ``DensorStorageMeta``.
    """


def drain_freed_storage_ids() -> list[int]:
    """Drain storage IDs queued for asynchronous freeing by the C++ deleter.

    Returns:
        List of storage identifier integers freed since the previous drain.
    """
