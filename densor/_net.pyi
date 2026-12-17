"""Type stubs for the compiled ``densor._net`` transport extension."""

from __future__ import annotations

import builtins
from typing import Any

import torch

class WirePayload:
    """Ref-counted contiguous native byte buffer with Python buffer protocol support."""

    def __init__(self) -> None:
        """Create an empty payload."""

    def __len__(self) -> int:
        """Return the logical payload byte length."""

    def __bool__(self) -> bool:
        """Return whether the payload is non-empty."""

    def __bytes__(self) -> bytes:
        """Copy the payload contents into a Python ``bytes`` object."""

    def __buffer__(self, flags: int, /) -> memoryview:
        """Expose the buffer protocol view over the underlying payload memory."""

    def __getitem__(self, key: int | builtins.slice) -> Any:
        """Return a byte integer or slice view (``WirePayload`` for step-1 slices)."""

    def slice(self, start: int, length: int) -> WirePayload:
        """Return a zero-copy sub-view starting at ``start`` with ``length`` bytes."""

    def nbytes(self) -> int:
        """Return the logical payload byte length."""


def payload_from_bytes(data: bytes) -> WirePayload:
    """Copy bytes into a pooled staging WirePayload."""


def payload_from_tensor(tensor: torch.Tensor) -> WirePayload:
    """Create a zero-copy WirePayload view of a contiguous CPU tensor or a staged copy otherwise."""


def payload_copy_from_tensor(tensor: torch.Tensor) -> WirePayload:
    """Copy a tensor snapshot into a pooled staging WirePayload."""


def tensor_from_payload(payload: WirePayload) -> torch.Tensor:
    """Create a zero-copy uint8 CPU tensor backed by a WirePayload lease."""


def concat_payloads(payloads: list[WirePayload]) -> WirePayload:
    """Concatenate WirePayload buffers into one pooled buffer."""


def configure_staging_budget(bytes: int) -> None:
    """Configure the process-wide staging pool byte budget."""


def staging_stats() -> dict[str, int]:
    """Return staging pool telemetry."""


def codec_stats() -> dict[str, int]:
    """Return native wire codec counters."""


def send_frame_fd(fd: int, header: bytes | str, payload: Any, timeout: float = -1.0) -> int:
    """Send a framed header and payload over a socket file descriptor with GIL released."""


def recv_frame_fd(fd: int, timeout: float = -1.0) -> tuple[bytes, WirePayload]:
    """Receive a framed header and payload from a socket file descriptor with GIL released."""


def lz4_compress(payload: WirePayload) -> WirePayload:
    """Compress a payload using the native LZ4 block codec."""


def lz4_decompress(payload: WirePayload, raw_nbytes: int) -> WirePayload:
    """Decompress an LZ4 block payload to exactly ``raw_nbytes`` bytes."""


def cast_to_wire(payload: WirePayload, orig_dtype: str, wire_dtype: str) -> tuple[WirePayload, float]:
    """Cast a floating-point payload to the requested wire dtype, returning scale."""


def cast_from_wire(payload: WirePayload, wire_dtype: str, orig_dtype: str, scale: float = 1.0) -> WirePayload:
    """Restore a wire-cast payload to its original floating-point dtype."""
