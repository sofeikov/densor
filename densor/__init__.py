"""densor: Transparent heterogeneous distributed tensor PrivateUse1 backend."""

from __future__ import annotations

import atexit
from contextlib import contextmanager
import os
from typing import Any, Iterator

import torch

from . import _C
from . import device_module
from .client import WorkerError
from .formatting import install_tensor_str_hook
from .logging_utils import configure_logging, get_logger
from .profiler import ProfileResult, profile
from .runtime import RUNTIME

_REGISTERED = False


def _register_backend() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    torch.utils.rename_privateuse1_backend("densor")
    torch._register_device_module("densor", device_module)
    torch.utils.generate_methods_for_privateuse1_backend(
        for_tensor=True,
        for_module=True,
        for_storage=True,
    )

    RUNTIME.bind_c_module(_C)
    _C.set_callbacks(RUNTIME.on_alloc, RUNTIME.on_fallback)
    install_tensor_str_hook()

    def _cleanup() -> None:
        RUNTIME.shutdown()
        _C.clear_callbacks()

    atexit.register(_cleanup)


_register_backend()


def connect(
    endpoints: list[dict[str, Any]] | None = None,
    *,
    lease_ttl_s: float | None = None,
    heartbeat_interval_s: float | None = None,
    ephemeral: bool | None = None,
) -> None:
    """Connect explicitly to the given worker endpoints (or auto-discover)."""
    RUNTIME.connect(
        endpoints,
        lease_ttl_s=lease_ttl_s,
        heartbeat_interval_s=heartbeat_interval_s,
        ephemeral=ephemeral,
    )


def cluster_info() -> list[dict[str, Any]]:
    """Return live VRAM and shard telemetry from all connected GPU workers."""
    return RUNTIME.cluster_info()


def synchronize() -> None:
    """Flush pending frees and synchronize all GPU workers."""
    RUNTIME.synchronize()


def empty_cache() -> None:
    """Flush pending frees and release unused GPU driver cache on all workers."""
    RUNTIME.empty_cache()


def print_status() -> None:
    """Log unified virtual GPU VRAM status across all connected cluster nodes."""
    device_module.print_status()


def serve_dashboard(*args: Any, **kwargs: Any) -> Any:
    """Start the embedded Densor debug dashboard HTTP server."""
    from .dashboard import serve_dashboard as _serve_dashboard

    return _serve_dashboard(*args, **kwargs)


def __getattr__(name: str) -> Any:
    if name == "DashboardServer":
        from .dashboard import DashboardServer

        return DashboardServer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@contextmanager
def default(device: str = "densor:0") -> Iterator[None]:
    """Context manager setting PyTorch's default device to densor."""
    prev = torch.get_default_device()
    torch.set_default_device(device)
    try:
        yield
    finally:
        torch.set_default_device(prev)


__all__ = [
    "connect",
    "cluster_info",
    "synchronize",
    "empty_cache",
    "print_status",
    "configure_logging",
    "get_logger",
    "default",
    "profile",
    "ProfileResult",
    "WorkerError",
    "device_module",
    "serve_dashboard",
    "DashboardServer",
]
