"""Wire protocol and pickle-free raw tensor serialization for densor."""

from __future__ import annotations

import json
import math
import socket
import struct
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from densor.enums import Backend

from . import transport

_HEADER_STRUCT = struct.Struct("!QI")
# Use !QQ (uint64 header_len, uint64 payload_len) so tensors >4 GiB work too.
_FRAME_STRUCT = struct.Struct("!QQ")


class ChangedGuardError(ValueError):
    """Raised by a worker when a replayed step gives another value for Python than the recorded steps."""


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
    "float8_e4m3fn": torch.float8_e4m3fn,
    "float8_e5m2": torch.float8_e5m2,
    "complex64": torch.complex64,
    "complex128": torch.complex128,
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
    torch.float8_e4m3fn: "float8_e4m3fn",
    torch.float8_e5m2: "float8_e5m2",
    torch.complex64: "complex64",
    torch.complex128: "complex128",
}

FP8_DTYPES: frozenset[torch.dtype] = frozenset({torch.float8_e4m3fn, torch.float8_e5m2})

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
    23: torch.float8_e5m2,
    24: torch.float8_e4m3fn,
}


def normalize_dtype(dtype: torch.dtype | str | int) -> torch.dtype:
    """Normalize a PyTorch dtype, name string, or c10 ``ScalarType`` integer ID.

    Args:
        dtype: Dtype object, string alias (such as ``"float32"``), or ``ScalarType`` ID.

    Returns:
        Canonical :class:`torch.dtype` instance.

    Raises:
        ValueError: If ``dtype`` is a ``bool`` or unsupported dtype/scalar ID.
    """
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
    """Convert a PyTorch dtype specification into its canonical wire name.

    Args:
        dtype: Dtype object, string alias, or ``ScalarType`` integer ID.

    Returns:
        Canonical dtype name string (for example ``"float32"``).
    """
    return NAME_BY_DTYPE[normalize_dtype(dtype)]


def name_to_dtype(name: str) -> torch.dtype:
    """Resolve a wire dtype name string into a :class:`torch.dtype`.

    Args:
        name: Dtype name (optionally prefixed with ``"torch."``).

    Returns:
        Corresponding :class:`torch.dtype`.

    Raises:
        ValueError: If ``name`` is not a supported dtype string.
    """
    key = name.replace("torch.", "").lower()
    if key not in DTYPE_BY_NAME:
        raise ValueError(f"Unsupported densor dtype name: {name}")
    return DTYPE_BY_NAME[key]


def memory_order(view: Mapping[str, Any], shape: Sequence[int]) -> tuple[int, ...] | None:
    """Return the dimensions of a view from the largest to the smallest stride, if it covers a whole shard.

    For example, a shard ``[1, 4, 8, 16]`` written through a view of shape ``[1, 8, 4, 16]`` and
    strides ``[512, 16, 128, 1]`` has the order ``(0, 2, 1, 3)``.

    Args:
        view: View descriptor with ``shape``, ``stride``, and ``offset``.
        shape: Shape of the shard.

    Returns:
        Order of the dimensions, or ``None`` if the view does not reach each element of the shard once, or if
        it has another number type than the shard.
    """
    dims, strides = view["shape"], view.get("stride")
    if strides is None or view.get("offset") or view.get("dtype") is not None:
        return None
    order = tuple(sorted(range(len(dims)), key=lambda d: -strides[d]))
    size = 1
    for d in reversed(order):
        if dims[d] != 1:
            if strides[d] != size:
                return None
            size *= dims[d]
    return order if size == math.prod(shape) else None


def cast_storage(base: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Read the bytes of a contiguous tensor as another number type.

    The size and the strides of a view with this type then count from the start of the result. *Example:* 11
    values of ``float32`` become 5 values of ``complex64``, and the last 4 bytes belong to no value.

    Args:
        base: Contiguous tensor.
        dtype: Number type of the result.

    Returns:
        Tensor with one dimension that shares the data of ``base``, or ``base`` if the type is the same.
    """
    if base.dtype == dtype:
        return base
    flat = base.reshape(-1)
    size, wanted = flat.element_size(), dtype.itemsize
    used = flat.numel() * size // wanted * wanted // size
    return flat[:used].view(dtype)


def pack_tensor(tensor: torch.Tensor) -> bytes:
    """Serialize any tensor to raw little-endian bytes without pickle.

    Args:
        tensor: Source tensor on any device or stride layout.

    Returns:
        Raw contiguous byte representation of ``tensor``.
    """
    if tensor.numel() == 0:
        return b""
    cpu_contig = tensor.detach().to(device=Backend.CPU).contiguous()
    # A tensor with one element is contiguous with any stride, but a view of its bytes needs the stride 1.
    return cpu_contig.as_strided((cpu_contig.numel(),), (1,)).view(torch.uint8).numpy().tobytes()


def pack_tensor_payload(tensor: torch.Tensor, *, copy: bool = False) -> transport.PayloadLike:
    """Serialize a tensor into a native payload when available.

    Args:
        tensor: Source tensor on any device or stride layout.
        copy: When ``True``, snapshot the tensor into a pooled staging buffer so
            later mutation of the source cannot race with asynchronous sends.

    Returns:
        Native ``WirePayload`` view/staged copy, or raw bytes when the native
        transport extension is unavailable.
    """
    if tensor.numel() == 0:
        return b""
    if transport.native_available():
        net = transport.native_module()
        if copy:
            return net.payload_copy_from_tensor(tensor)
        return net.payload_from_tensor(tensor)
    return pack_tensor(tensor)


def unpack_tensor(raw: bytes | memoryview | Any, shape: list[int] | tuple[int, ...], dtype_name: str) -> torch.Tensor:
    """Deserialize raw little-endian bytes into a contiguous CPU tensor.

    Args:
        raw: Raw byte buffer or native ``WirePayload`` representing tensor elements.
        shape: Target tensor shape dimensions.
        dtype_name: Wire dtype name string.

    Returns:
        CPU :class:`torch.Tensor` with the requested shape and dtype.

    Raises:
        ValueError: If ``shape`` contains negative dimensions or ``len(raw)`` does
            not match the expected byte size for ``shape`` and ``dtype_name``.
    """
    dtype = name_to_dtype(dtype_name)
    shape_tuple = tuple(int(d) for d in shape)
    if any(d < 0 for d in shape_tuple):
        raise ValueError(f"Invalid tensor shape {shape_tuple}: negative dimensions are not allowed")
    numel = 1
    for d in shape_tuple:
        numel *= d
    itemsize = torch.empty((), dtype=dtype).element_size()
    expected_nbytes = numel * itemsize
    raw_len = len(raw)
    if raw_len != expected_nbytes:
        raise ValueError(
            f"Payload size mismatch for shape={shape_tuple} dtype={dtype_name}: "
            f"expected {expected_nbytes} bytes, got {raw_len}"
        )
    if numel == 0:
        return torch.empty(shape_tuple, dtype=dtype, device=Backend.CPU)
    if transport.native_available() and isinstance(raw, transport.WirePayload):
        t_u8 = transport.native_module().tensor_from_payload(raw)
        if itemsize > 1 and t_u8.data_ptr() % itemsize != 0:
            t_u8 = t_u8.clone()
        return t_u8.view(dtype).reshape(shape_tuple)
    buf = bytearray(raw)
    t_u8 = torch.frombuffer(buf, dtype=torch.uint8)
    if itemsize > 1 and t_u8.data_ptr() % itemsize != 0:
        t_u8 = t_u8.clone()
    return t_u8.view(dtype).reshape(shape_tuple)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly ``n`` bytes from ``sock`` or raise ``EOFError``.

    Args:
        sock: Connected TCP socket to read from.
        n: Exact number of bytes to read.

    Returns:
        Byte string of length ``n``.

    Raises:
        EOFError: If the peer closes the connection before ``n`` bytes arrive.
    """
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


def send_frame_counted(sock: socket.socket, header: dict[str, Any], payload: Any = b"") -> int:
    """Send a framed JSON header + binary payload and return total wire bytes sent.

    Args:
        sock: Connected TCP socket.
        header: JSON-serializable command/response metadata dictionary.
        payload: Optional binary tensor payload bytes or native ``WirePayload``.

    Returns:
        Total number of bytes written to the socket, including frame prefix.
    """
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if transport.native_available():
        timeout = sock.gettimeout()
        timeout_val = -1.0 if timeout is None else float(timeout)
        return int(transport.native_module().send_frame_fd(sock.fileno(), header_bytes, payload, timeout_val))
    prefix = _FRAME_STRUCT.pack(len(header_bytes), len(payload))
    if not payload:
        sock.sendall(prefix + header_bytes)
    elif len(payload) <= 65536:
        sock.sendall(prefix + header_bytes + payload)
    else:
        sock.sendall(prefix + header_bytes)
        sock.sendall(payload)
    return _FRAME_STRUCT.size + len(header_bytes) + len(payload)


def send_frame(sock: socket.socket, header: dict[str, Any], payload: bytes = b"") -> None:
    """Send a framed JSON header and optional binary payload over ``sock``.

    Args:
        sock: Connected TCP socket.
        header: JSON-serializable metadata dictionary.
        payload: Optional binary tensor payload bytes.
    """
    send_frame_counted(sock, header, payload)


def recv_raw_frame_counted(sock: socket.socket) -> tuple[Any, Any, int]:
    """Receive a framed JSON header and raw payload without running wire decoding.

    Args:
        sock: Connected TCP socket.

    Returns:
        Tuple of ``(parsed_header, raw_payload, total_wire_bytes)``.
    """
    if transport.native_available():
        timeout = sock.gettimeout()
        timeout_val = -1.0 if timeout is None else float(timeout)
        header_bytes, payload = transport.native_module().recv_frame_fd(sock.fileno(), timeout_val)
        total_bytes = _FRAME_STRUCT.size + len(header_bytes) + len(payload)
        header = json.loads(bytes(header_bytes).decode("utf-8"))
        return header, payload, total_bytes
    prefix = recv_exact(sock, _FRAME_STRUCT.size)
    header_len, payload_len = _FRAME_STRUCT.unpack(prefix)
    header_bytes = recv_exact(sock, header_len)
    header = json.loads(header_bytes.decode("utf-8"))
    payload = recv_exact(sock, payload_len) if payload_len > 0 else b""
    total_bytes = _FRAME_STRUCT.size + header_len + payload_len
    return header, payload, total_bytes


def recv_raw_frame(sock: socket.socket) -> tuple[Any, Any]:
    """Receive a framed JSON header and raw payload without running wire decoding.

    Args:
        sock: Connected TCP socket.

    Returns:
        Tuple of ``(parsed_header, raw_payload)``.
    """
    header, payload, _ = recv_raw_frame_counted(sock)
    return header, payload


def recv_frame_counted(sock: socket.socket) -> tuple[dict[str, Any], Any, int]:
    """Receive a framed JSON header + binary payload and return total wire bytes read.

    Args:
        sock: Connected TCP socket.

    Returns:
        Tuple of ``(header_dict, payload_bytes_or_wire_payload, total_wire_bytes)``.
    """
    header, payload, total_bytes = recv_raw_frame_counted(sock)
    if isinstance(header, dict) and "wire" in header:
        header, payload = transport.decode_frame_payload(header, payload)
    if len(payload) == 0:
        payload = b""
    return header, payload, total_bytes


def recv_frame(sock: socket.socket) -> tuple[dict[str, Any], Any]:
    """Receive a framed JSON header and binary payload from ``sock``.

    Args:
        sock: Connected TCP socket.

    Returns:
        Tuple of ``(header_dict, payload_bytes_or_wire_payload)``.
    """
    header, payload, _ = recv_frame_counted(sock)
    return header, payload
