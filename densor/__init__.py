"""densor: Transparent heterogeneous distributed tensor PrivateUse1 backend."""

from __future__ import annotations

import atexit
from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import torch

from . import _C, collectives, device_module
from .autocast import register_autocast_rules
from .autograd_cotenant import install_cotenant_autograd_hook
from .client import WorkerError
from .composite_ops import register_composite_ops
from .diagnostics import DoctorCheck, DoctorReport, doctor
from .enums import (
    Backend,
    BinaryOp,
    CheckpointFormat,
    ClusterHealth,
    ClusterMode,
    DeviceTargetKind,
    DoctorCategory,
    DoctorStatus,
    IndexSelectMode,
    InplaceInitOp,
    MatmulOp,
    MemoryTier,
    NodeEventKind,
    OpPath,
    P2PAlgorithm,
    P2PCollectiveOp,
    PeerFrameKind,
    PeftType,
    ProbeAction,
    QuantMethod,
    ReduceOp,
    RpcCommand,
    SafetensorsDtype,
    SafetensorsScatterMode,
    SafetensorsSourceKind,
    SessionStatus,
    ShardSource,
    ShardTierSummary,
    StrictMode,
    TelemetrySource,
    TernaryOp,
    TierFilter,
    TopologyEdgeKind,
    TopologyLayout,
    TopologyNodeKind,
    TransportKind,
    UnaryOp,
    WireCompression,
    WireDtype,
    WorkerStatus,
)
from .formatting import install_tensor_str_hook
from .hf_compat import (
    disable_hf,
    enable_hf,
    from_pretrained,
    install_transformers_from_pretrained_hook,
    is_accelerate_enabled,
    is_hf_enabled,
    is_peft_enabled,
)
from .hf_generate import generate, replay_generate, whole_batches
from .hf_peft import load_lora_adapter
from .llm_ops import register_native_llm_ops
from .logging_utils import configure_logging, get_logger
from .placement import PlacementCosts, PlacementPlan, measure_placement, plan_placement
from .profiler import ProfileResult, profile
from .replay import ReplayError, ReplayGuardError, StepReplay
from .runtime import RUNTIME, StrictFallbackError, _StrictModeGuard
from .safetensors_loader import (
    load_and_assign_into_model,
    load_safetensors,
)
from .safetensors_loader import prefetch_tensors as prefetch

if TYPE_CHECKING:
    from .dashboard import DashboardServer

_REGISTERED = False


def _register_backend() -> None:
    """Register the ``densor`` PrivateUse1 backend and install runtime/formatting hooks."""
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
    install_cotenant_autograd_hook(_C)
    register_native_llm_ops(RUNTIME)
    register_composite_ops()
    register_autocast_rules()
    device_module.install_deepcopy_hook()
    install_tensor_str_hook()

    def _cleanup() -> None:
        """Flush runtime state and detach C++ callbacks on interpreter exit."""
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
    wire_compress: WireCompression | str | None = None,
    wire_dtype: WireDtype | str | None = None,
    staging_pool_bytes: int | str | None = None,
    auth_token: str | None = None,
    connect_timeout: float | None = None,
    probe_timeout: float | None = None,
    reconnect_initial_s: float | None = None,
    reconnect_max_s: float | None = None,
    rejoin_listen_port: int | None = None,
) -> None:
    """Connect explicitly to the given worker endpoints or auto-discover a cluster.

    Args:
        endpoints: Optional list of ``{"name", "host", "port"}`` worker dicts.
        lease_ttl_s: Optional session lease TTL override in seconds.
        heartbeat_interval_s: Optional lease heartbeat period in seconds.
        ephemeral: When ``True``, reap shards immediately when TCP sockets close.
        wire_compress: Optional wire compression mode (``off`` or ``lz4``).
        wire_dtype: Optional lossy wire dtype mode (``off``, ``bf16``, ``fp8_e4m3fn``, ``fp8_e5m2``).
        staging_pool_bytes: Optional native staging buffer pool budget in bytes.
        auth_token: Optional shared secret for worker RPC authentication (defaults to ``DENSOR_AUTH_TOKEN``).
        connect_timeout: Optional bounded TCP dial timeout in seconds.
        probe_timeout: Optional bounded liveness/``INFO`` probe timeout in seconds.
        reconnect_initial_s: Optional initial exponential reconnect backoff in seconds.
        reconnect_max_s: Optional maximum exponential reconnect backoff in seconds.
        rejoin_listen_port: Optional UDP port to listen for worker rejoin beacons.
    """
    RUNTIME.connect(
        endpoints,
        lease_ttl_s=lease_ttl_s,
        heartbeat_interval_s=heartbeat_interval_s,
        ephemeral=ephemeral,
        wire_compress=wire_compress,
        wire_dtype=wire_dtype,
        staging_pool_bytes=staging_pool_bytes,
        auth_token=auth_token,
        connect_timeout=connect_timeout,
        probe_timeout=probe_timeout,
        reconnect_initial_s=reconnect_initial_s,
        reconnect_max_s=reconnect_max_s,
        rejoin_listen_port=rejoin_listen_port,
    )


def cluster_info(
    *,
    allow_degraded: bool = True,
    timeout: float | None = None,
    force_probe: bool = False,
) -> list[dict[str, Any]]:
    """Return live VRAM and shard telemetry from all configured GPU workers.

    Args:
        allow_degraded: Return ``WorkerStatus.DEGRADED`` rows for unreachable workers
            instead of hanging or raising transport errors.
        timeout: Optional bounded per-worker probe timeout in seconds.
        force_probe: Bypass exponential backoff cooldowns and probe immediately.

    Returns:
        List of per-worker telemetry dictionaries.
    """
    return RUNTIME.cluster_info(
        allow_degraded=allow_degraded,
        timeout=timeout,
        force_probe=force_probe,
    )


def reconnect(
    *,
    force: bool = True,
    timeout: float | None = None,
) -> list[str]:
    """Probe degraded workers immediately and return any names that rejoined.

    Args:
        force: Bypass exponential backoff cooldowns when ``True``.
        timeout: Optional bounded probe timeout in seconds.

    Returns:
        Names of workers that transitioned back to ``WorkerStatus.ONLINE``.
    """
    return RUNTIME.reconnect(force=force, timeout=timeout)


def synchronize() -> None:
    """Flush pending frees and synchronize all GPU workers."""
    RUNTIME.synchronize()


def empty_cache() -> None:
    """Flush pending frees and release unused GPU driver cache on all workers."""
    RUNTIME.empty_cache()


def print_status() -> None:
    """Log unified virtual GPU VRAM status across all connected cluster nodes."""
    device_module.print_status()


def strict(mode: str | StrictMode = StrictMode.ERROR) -> _StrictModeGuard:
    """Set the CPU-fallback guard mode (``'off'``, ``'warn'``, or ``'error'``).

    Can be called directly (``densor.strict("error")``) or used as a context
    manager (``with densor.strict():`` or ``with densor.strict("warn"):``)
    that restores the previous mode on exit.

    Args:
        mode: Guard behavior when an op hits ``_cpu_fallback`` (defaults to ``StrictMode.ERROR``).

    Returns:
        A :class:`_StrictModeGuard` context manager restoring the prior mode on exit.

    Raises:
        ValueError: If ``mode`` is not ``"off"``, ``"warn"``, or ``"error"``.
    """
    return _StrictModeGuard(RUNTIME, mode)


def get_strict_mode() -> StrictMode:
    """Return the active CPU-fallback strict mode (``'off'``, ``'warn'``, or ``'error'``).

    Returns:
        Active :class:`StrictMode` value.
    """
    return RUNTIME.get_strict_mode()


def serve_dashboard(*args: Any, **kwargs: Any) -> DashboardServer:
    """Start the embedded Densor debug dashboard HTTP server.

    Args:
        *args: Positional arguments forwarded to :func:`densor.dashboard.serve_dashboard`.
        **kwargs: Keyword arguments forwarded to :func:`densor.dashboard.serve_dashboard`.

    Returns:
        Running :class:`densor.dashboard.DashboardServer` instance.
    """
    from .dashboard import serve_dashboard as _serve_dashboard

    return _serve_dashboard(*args, **kwargs)


def __getattr__(name: str) -> Any:
    """Lazily resolve heavy optional top-level exports such as ``DashboardServer``.

    Args:
        name: Requested module attribute name.

    Returns:
        Resolved attribute object.

    Raises:
        AttributeError: If ``name`` is not a supported lazy export.
    """
    if name == "DashboardServer":
        from .dashboard import DashboardServer

        return DashboardServer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@contextmanager
def default(device: str = "densor:0") -> Generator[None, None, None]:
    """Context manager temporarily setting PyTorch's default device to ``device``.

    Args:
        device: Target default device string (defaults to ``"densor:0"``).

    Yields:
        ``None`` while the context manager is active.
    """
    prev = torch.get_default_device()
    torch.set_default_device(device)
    try:
        yield
    finally:
        torch.set_default_device(prev)


__all__ = [
    "Backend",
    "BinaryOp",
    "CheckpointFormat",
    "ClusterHealth",
    "ClusterMode",
    "DeviceTargetKind",
    "DoctorCategory",
    "DoctorCheck",
    "DoctorReport",
    "DoctorStatus",
    "IndexSelectMode",
    "InplaceInitOp",
    "MatmulOp",
    "MemoryTier",
    "NodeEventKind",
    "OpPath",
    "P2PAlgorithm",
    "P2PCollectiveOp",
    "PeerFrameKind",
    "PeftType",
    "PlacementCosts",
    "PlacementPlan",
    "ProbeAction",
    "QuantMethod",
    "ReduceOp",
    "ReplayError",
    "ReplayGuardError",
    "RpcCommand",
    "SafetensorsDtype",
    "SafetensorsScatterMode",
    "SafetensorsSourceKind",
    "SessionStatus",
    "ShardSource",
    "ShardTierSummary",
    "StepReplay",
    "StrictMode",
    "TelemetrySource",
    "TernaryOp",
    "TierFilter",
    "TopologyEdgeKind",
    "TopologyLayout",
    "TopologyNodeKind",
    "TransportKind",
    "UnaryOp",
    "WireCompression",
    "WireDtype",
    "WorkerStatus",
    "collectives",
    "connect",
    "cluster_info",
    "reconnect",
    "doctor",
    "synchronize",
    "empty_cache",
    "print_status",
    "configure_logging",
    "get_logger",
    "default",
    "strict",
    "get_strict_mode",
    "StrictFallbackError",
    "profile",
    "ProfileResult",
    "WorkerError",
    "device_module",
    "serve_dashboard",
    "DashboardServer",
    "load_safetensors",
    "from_pretrained",
    "generate",
    "measure_placement",
    "plan_placement",
    "replay_generate",
    "whole_batches",
    "install_transformers_from_pretrained_hook",
    "load_and_assign_into_model",
    "prefetch",
    "enable_hf",
    "disable_hf",
    "is_hf_enabled",
    "is_accelerate_enabled",
    "is_peft_enabled",
    "load_lora_adapter",
]
