"""Wire protocol and pickle-free raw tensor serialization for densor."""

from __future__ import annotations

import json
import socket
import struct
from typing import Any

import torch

_HEADER_STRUCT = struct.Struct("!QI")  # header_len (uint64), payload_len (uint32? wait -> !II? No, payload can be >4GiB!)
# Use !QQ (uint64 header_len, uint64 payload_len) so tensors >4 GiB work too.
_FRAME_STRUCT = struct.Struct("!QQ")

DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float": torch.float32,
    "float16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
    "double": torch.float64,
    "int64": torch.int64,
    "long": torch.int64,
    "int32": torch.int32,
    "int": torch.int32,
    "int16": torch.int16,
    "short": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}

NAME_BY_DTYPE: dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float64: "float64",
    torch.int64: "int64",
    torch.int32: "int32",
    torch.int16: "int16",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.bool: "bool",
}


DTYPE_BY_SCALAR_TYPE_ID: dict[int, torch.dtype] = {
    0: torch.uint8,
    1: torch.int8,
    2: torch.int16,
    3: torch.int32,
    4: torch.int64,
    5: torch.float16,
    6: torch.float32,
    7: torch.float64,
    11: torch.bool,
    15: torch.bfloat16,
}


def normalize_dtype(dtype: torch.dtype | str | int) -> torch.dtype:
    if isinstance(dtype, bool):
        raise ValueError(f"Unsupported densor dtype: {dtype}")
    if isinstance(dtype, int):
        if dtype not in DTYPE_BY_SCALAR_TYPE_ID:
            raise ValueError(f"Unsupported densor ScalarType id: {dtype}")
        return DTYPE_BY_SCALAR_TYPE_ID[dtype]
    if isinstance(dtype, str):
        return name_to_dtype(dtype)
    if dtype not in NAME_BY_DTYPE:
        raise ValueError(f"Unsupported densor dtype: {dtype}")
    return dtype


def dtype_to_name(dtype: torch.dtype | str | int) -> str:
    return NAME_BY_DTYPE[normalize_dtype(dtype)]


def name_to_dtype(name: str) -> torch.dtype:
    key = name.replace("torch.", "").lower()
    if key not in DTYPE_BY_NAME:
        raise ValueError(f"Unsupported densor dtype name: {name}")
    return DTYPE_BY_NAME[key]


def pack_tensor(tensor: torch.Tensor) -> bytes:
    """Serialize any tensor to raw little-endian bytes without pickle."""
    if tensor.numel() == 0:
        return b""
    cpu_contig = tensor.detach().to(device="cpu").contiguous().reshape(-1)
    return cpu_contig.view(torch.uint8).numpy().tobytes()


def unpack_tensor(raw: bytes | memoryview, shape: list[int] | tuple[int, ...], dtype_name: str) -> torch.Tensor:
    """Deserialize raw little-endian bytes into a CPU tensor."""
    dtype = name_to_dtype(dtype_name)
    shape_tuple = tuple(int(d) for d in shape)
    numel = 1
    for d in shape_tuple:
        numel *= d
    if numel == 0:
        return torch.empty(shape_tuple, dtype=dtype, device="cpu")
    buf = bytearray(raw)
    t_u8 = torch.frombuffer(buf, dtype=torch.uint8)
    return t_u8.view(dtype).reshape(shape_tuple)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly n bytes from socket or raise EOFError."""
    if n == 0:
        return b""
    buf = bytearray(n)
    view = memoryview(buf)
    received = 0
    while received < n:
        chunk_len = sock.recv_into(view[received:], n - received)
        if chunk_len == 0:
            raise EOFError("Socket closed while reading frame")
        received += chunk_len
    return bytes(buf)


def send_frame_counted(sock: socket.socket, header: dict[str, Any], payload: bytes = b"") -> int:
    """Send a framed JSON header + binary payload and return total wire bytes sent."""
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    prefix = _FRAME_STRUCT.pack(len(header_bytes), len(payload))
    sock.sendall(prefix)
    sock.sendall(header_bytes)
    if payload:
        sock.sendall(payload)
    return _FRAME_STRUCT.size + len(header_bytes) + len(payload)


def send_frame(sock: socket.socket, header: dict[str, Any], payload: bytes = b"") -> None:
    """Send a framed JSON header + binary payload."""
    send_frame_counted(sock, header, payload)


def recv_frame_counted(sock: socket.socket) -> tuple[dict[str, Any], bytes, int]:
    """Receive a framed JSON header + binary payload and return total wire bytes read."""
    prefix = recv_exact(sock, _FRAME_STRUCT.size)
    header_len, payload_len = _FRAME_STRUCT.unpack(prefix)
    header_bytes = recv_exact(sock, header_len)
    header = json.loads(header_bytes.decode("utf-8"))
    payload = recv_exact(sock, payload_len) if payload_len > 0 else b""
    total_bytes = _FRAME_STRUCT.size + header_len + payload_len
    return header, payload, total_bytes


def recv_frame(sock: socket.socket) -> tuple[dict[str, Any], bytes]:
    """Receive a framed JSON header + binary payload."""
    header, payload, _ = recv_frame_counted(sock)
    return header, payload
