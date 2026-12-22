"""Heterogeneous GPU worker daemon (CUDA / MPS / CPU) for densor."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from ..logging_utils import get_logger
from ..transport import parse_byte_size
from .cli import (
    _is_loopback_host,
    _parse_allowed_load_roots,
    _raise_nofile_soft_limit,
    _sigterm_shutdown_handler,
    app,
    main,
    run_worker,
)
from .core import _CONN_COUNTER, SessionLease
from .hardware import (
    _MPS_UNSUPPORTED_DTYPES,
    DEFAULT_CUDA_RAM_FRACTION,
    DEFAULT_CUDA_VRAM_HIGH_WATER,
    DEFAULT_CUDA_VRAM_RESERVE,
    _get_mac_chip_name,
    _is_oom_error,
    _query_host_ram,
    _query_ioreg_gpu,
    _query_nvidia_smi,
    _select_device,
)
from .rpc import DensorWorker, _encode_response_for_peer, _serve_client
from .store import (
    DEFAULT_TIER2_ARENA_BYTES,
    ShardStore,
    Tier2Arena,
    Tier2ArenaPool,
    Tier2Entry,
    TierMoveStats,
)

logger = get_logger(__name__)

__all__ = [
    "DEFAULT_CUDA_RAM_FRACTION",
    "DEFAULT_CUDA_VRAM_HIGH_WATER",
    "DEFAULT_CUDA_VRAM_RESERVE",
    "DEFAULT_TIER2_ARENA_BYTES",
    "DensorWorker",
    "SessionLease",
    "ShardStore",
    "Tier2Arena",
    "Tier2ArenaPool",
    "Tier2Entry",
    "TierMoveStats",
    "_CONN_COUNTER",
    "_MPS_UNSUPPORTED_DTYPES",
    "_encode_response_for_peer",
    "_get_mac_chip_name",
    "_is_loopback_host",
    "_is_oom_error",
    "_parse_allowed_load_roots",
    "_query_host_ram",
    "_query_ioreg_gpu",
    "_query_nvidia_smi",
    "_raise_nofile_soft_limit",
    "_select_device",
    "_serve_client",
    "_sigterm_shutdown_handler",
    "app",
    "logger",
    "main",
    "parse_byte_size",
    "run_worker",
]
