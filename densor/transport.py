"""Native data-plane transport helpers, wire codecs, and staging configuration."""

from __future__ import annotations

import math
import os
import re
import threading
from typing import Any

from .enums import WireCompression, WireDtype

try:
    from . import _net as _native
except Exception:  # pragma: no cover - optional compiled extension
    _native = None

WIRE_PAYLOAD_AVAILABLE: bool = _native is not None
WirePayload: Any = _native.WirePayload if _native is not None else None
PayloadLike = Any


def native_module() -> Any:
    """Return the native transport module or raise a clear error when unavailable.

    Returns:
        Imported ``densor._net`` module.

    Raises:
        RuntimeError: If the compiled extension is unavailable.
    """
    if _native is None:
        raise RuntimeError("This feature requires the compiled densor._net transport extension")
    return _native

_DEFAULT_STAGING_POOL_BYTES = 64 * 1024 * 1024
_DEFAULT_WIRE_COMPRESS_MIN_BYTES = 4096
MAX_PAYLOAD_BYTES: int = 16 * 1024 * 1024 * 1024

_BYTE_UNIT_MULTIPLIERS: dict[str, int] = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kib": 1024,
    "kb": 1000,
    "m": 1024**2,
    "mib": 1024**2,
    "mb": 1000**2,
    "g": 1024**3,
    "gib": 1024**3,
    "gb": 1000**3,
    "t": 1024**4,
    "tib": 1024**4,
    "tb": 1000**4,
}


def parse_byte_size(spec: str | int) -> int:
    """Parse a byte budget string (such as ``"128MiB"``) or integer into bytes.

    Args:
        spec: Human-readable size string or non-negative integer byte count.

    Returns:
        Parsed size in bytes.

    Raises:
        ValueError: If ``spec`` is empty, negative, a boolean, or has an
            unknown unit suffix.
    """
    if isinstance(spec, bool):
        raise ValueError(f"Invalid byte size: {spec!r}")
    if isinstance(spec, int):
        if spec < 0:
            raise ValueError(f"Byte size must be non-negative, got {spec}")
        return spec
    text = str(spec).strip()
    if not text:
        raise ValueError("Byte size cannot be empty")
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)", text)
    if not m:
        raise ValueError(f"Invalid byte size: {spec!r}")
    num = float(m.group(1))
    unit = m.group(2).lower()
    if unit not in _BYTE_UNIT_MULTIPLIERS:
        raise ValueError(f"Unknown byte size unit {m.group(2)!r} in {spec!r}")
    return int(num * _BYTE_UNIT_MULTIPLIERS[unit])

_DTYPE_ALIASES: dict[str, str] = {
    "float16": "float16",
    "half": "float16",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float32": "float32",
    "float": "float32",
    "float64": "float64",
    "double": "float64",
    "int8": "int8",
    "uint8": "uint8",
    "int16": "int16",
    "int32": "int32",
    "int64": "int64",
    "long": "int64",
    "bool": "bool",
    "float8_e4m3fn": "float8_e4m3fn",
    "float8_e5m2": "float8_e5m2",
}

_FLOAT_WIRE_DTYPES: frozenset[str] = frozenset({"float16", "bfloat16", "float32", "float64"})

_ITEMSIZE_BY_DTYPE: dict[str, int] = {
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "float64": 8,
    "int8": 1,
    "uint8": 1,
    "bool": 1,
    "int16": 2,
    "int32": 4,
    "int64": 8,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
}

_WIRE_DTYPE_ITEMSIZE: dict[WireDtype, int] = {
    WireDtype.BF16: 2,
    WireDtype.FP8_E4M3FN: 1,
    WireDtype.FP8_E5M2: 1,
}

_STATS_LOCK = threading.Lock()
_WIRE_STATS: dict[str, int] = {
    "encode_calls": 0,
    "encode_frames": 0,
    "compressed_frames": 0,
    "compress_fallbacks": 0,
    "decompress_frames": 0,
    "cast_frames": 0,
    "decode_calls": 0,
}


def native_available() -> bool:
    """Return whether the compiled ``densor._net`` transport extension is importable.

    Returns:
        ``True`` when native framing, staging, and wire codec helpers are available.
    """
    return _native is not None


def resolve_wire_compression(explicit: WireCompression | str | None = None) -> WireCompression:
    """Resolve wire compression mode from an explicit value or environment.

    Args:
        explicit: Optional explicit compression mode or string alias.

    Returns:
        Canonical :class:`WireCompression` member.

    Raises:
        ValueError: If the requested compression mode is unknown.
    """
    raw = explicit if explicit is not None else os.environ.get("DENSOR_WIRE_COMPRESS", "")
    if isinstance(raw, WireCompression):
        if raw in (WireCompression.OFF, WireCompression.NONE, WireCompression.RAW):
            return WireCompression.OFF
        return raw
    text = str(raw).strip().lower()
    if text in ("", "0", "false", "no", WireCompression.OFF.value, WireCompression.NONE.value, WireCompression.RAW.value):
        return WireCompression.OFF
    if text in (WireCompression.LZ4.value, "lz4-block"):
        return WireCompression.LZ4
    raise ValueError(f"Unsupported wire compression mode: {raw!r}")


def resolve_wire_dtype(explicit: WireDtype | str | None = None) -> WireDtype:
    """Resolve wire dtype casting mode from an explicit value or environment.

    Args:
        explicit: Optional explicit wire dtype mode or string alias.

    Returns:
        Canonical :class:`WireDtype` member.

    Raises:
        ValueError: If the requested wire dtype mode is unknown.
    """
    raw = explicit if explicit is not None else os.environ.get("DENSOR_WIRE_DTYPE", "")
    if isinstance(raw, WireDtype):
        return raw
    text = str(raw).strip().lower()
    if text in ("", "0", "false", "no", "off", "none", "raw"):
        return WireDtype.OFF
    if text in ("bf16", "bfloat16"):
        return WireDtype.BF16
    if text in ("fp8", "fp8_e4m3", "fp8_e4m3fn", "float8_e4m3fn", "e4m3fn"):
        return WireDtype.FP8_E4M3FN
    if text in ("fp8_e5m2", "float8_e5m2", "e5m2"):
        return WireDtype.FP8_E5M2
    raise ValueError(f"Unsupported wire dtype mode: {raw!r}")


def resolve_wire_compress_min_bytes(explicit: int | None = None) -> int:
    """Resolve the minimum payload size eligible for compression.

    Args:
        explicit: Optional explicit byte threshold.

    Returns:
        Non-negative byte threshold.
    """
    if explicit is not None:
        return max(0, int(explicit))
    raw = os.environ.get("DENSOR_WIRE_COMPRESS_MIN_BYTES", "").strip()
    if not raw:
        return _DEFAULT_WIRE_COMPRESS_MIN_BYTES
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_WIRE_COMPRESS_MIN_BYTES


def resolve_staging_pool_bytes(explicit: int | str | None = None) -> int:
    """Resolve the process-wide staging buffer pool byte budget.

    Args:
        explicit: Optional explicit byte budget (integer or size string such as ``"128MiB"``).

    Returns:
        Non-negative byte budget (``0`` disables pooled reuse).
    """
    if explicit is not None:
        return parse_byte_size(explicit)
    raw = os.environ.get("DENSOR_STAGING_POOL_BYTES", "").strip()
    if not raw:
        return _DEFAULT_STAGING_POOL_BYTES
    try:
        return parse_byte_size(raw)
    except ValueError:
        return _DEFAULT_STAGING_POOL_BYTES


def configure_staging_pool(budget_bytes: int | str | None = None) -> int:
    """Configure the native staging pool budget.

    Args:
        budget_bytes: Optional explicit budget override; defaults to environment resolution.

    Returns:
        Effective configured budget in bytes.
    """
    budget = resolve_staging_pool_bytes(budget_bytes)
    if _native is not None:
        native_module().configure_staging_budget(budget)
    return budget


if _native is not None:
    configure_staging_pool()


def require_native_feature(feature: str) -> None:
    """Raise a clear error when a native-only wire feature is requested without ``_net``.

    Args:
        feature: Feature name for the error message.

    Raises:
        RuntimeError: If the compiled transport extension is unavailable.
    """
    if _native is None:
        raise RuntimeError(f"{feature} requires the compiled densor._net transport extension")


def _canonical_dtype_name(dtype_like: Any) -> str | None:
    """Normalize a dtype name or PyTorch dtype string into a canonical name.

    Args:
        dtype_like: Dtype name string or object whose string representation names a dtype.

    Returns:
        Canonical dtype name, or ``None`` if unsupported.
    """
    text = str(dtype_like).replace("torch.", "").strip().lower()
    return _DTYPE_ALIASES.get(text)


def _extract_segments(header: dict[str, Any], payload_len: int) -> list[dict[str, Any]] | None:
    """Derive tensor payload segment descriptors from header metadata.

    Args:
        header: RPC header dictionary.
        payload_len: Total payload byte length.

    Returns:
        List of segment descriptor dicts, or ``None`` when payload layout is unknown.
    """
    explicit = header.get("wire_segments")
    if isinstance(explicit, list) and explicit:
        segments: list[dict[str, Any]] = []
        cursor = 0
        for entry in explicit:
            if not isinstance(entry, dict):
                return None
            raw_nbytes = entry.get("nbytes", 0)
            if isinstance(raw_nbytes, bool) or not isinstance(raw_nbytes, int) or raw_nbytes < 0:
                return None
            dtype = _canonical_dtype_name(entry.get("dtype", ""))
            if dtype is None:
                return None
            segments.append({"offset": cursor, "nbytes": raw_nbytes, "dtype": dtype})
            cursor += raw_nbytes
        if cursor != payload_len:
            return None
        return segments
    if "shape" not in header or "dtype" not in header:
        return None
    dtype = _canonical_dtype_name(header.get("dtype"))
    if dtype is None:
        return None
    shape = header.get("shape")
    if not isinstance(shape, (list, tuple)):
        return None
    numel = 1
    for dim in shape:
        if isinstance(dim, bool):
            return None
        try:
            dim_val = int(dim)
        except (TypeError, ValueError):
            return None
        if dim_val < 0:
            return None
        numel *= dim_val
    itemsize = _ITEMSIZE_BY_DTYPE.get(dtype)
    if itemsize is None or numel * itemsize != payload_len:
        return None
    return [{"offset": 0, "nbytes": payload_len, "dtype": dtype}]


def _as_native_payload(payload: PayloadLike) -> Any:
    """Convert any bytes-like payload into a native ``WirePayload``.

    Args:
        payload: Bytes, memoryview, bytearray, or native WirePayload.

    Returns:
        Native WirePayload sharing memory when possible.
    """
    net = native_module()
    if WirePayload is not None and isinstance(payload, WirePayload):
        return payload
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return net.payload_from_bytes(bytes(payload))
    raise TypeError(f"Unsupported payload type: {type(payload)!r}")


def _bump_stat(key: str, delta: int = 1) -> None:
    """Increment a module-level wire codec counter.

    Args:
        key: Counter name.
        delta: Amount to add.
    """
    with _STATS_LOCK:
        _WIRE_STATS[key] = _WIRE_STATS.get(key, 0) + delta


def global_wire_stats() -> dict[str, Any]:
    """Return process-wide native transport, codec, and staging pool telemetry.

    Returns:
        Dictionary with Python wire counters plus native staging/codec stats.
    """
    with _STATS_LOCK:
        out: dict[str, Any] = dict(_WIRE_STATS)
    out["native_available"] = _native is not None
    if _native is not None:
        net = native_module()
        out["staging"] = net.staging_stats()
        out["codec"] = net.codec_stats()
    else:
        out["staging"] = {}
        out["codec"] = {}
    return out


def encode_frame_payload(
    header: dict[str, Any],
    payload: PayloadLike,
    *,
    compression: WireCompression = WireCompression.OFF,
    wire_dtype: WireDtype = WireDtype.OFF,
    min_bytes: int | None = None,
) -> tuple[dict[str, Any], PayloadLike]:
    """Optionally cast and/or compress a frame payload, returning updated header and payload.

    Args:
        header: RPC header dictionary (not mutated).
        payload: Original raw payload bytes or native WirePayload.
        compression: Resolved wire compression mode.
        wire_dtype: Resolved wire dtype casting mode.
        min_bytes: Optional compression threshold override.

    Returns:
        Tuple of ``(new_header, new_payload)``; unchanged when no encoding applies.

    Raises:
        RuntimeError: If encoding is requested without the native extension.
    """
    _bump_stat("encode_calls")
    if compression == WireCompression.OFF and wire_dtype == WireDtype.OFF:
        return header, payload
    net = native_module()
    if payload is None:
        return header, payload
    payload_len = len(payload)
    if payload_len == 0:
        return header, payload

    threshold = resolve_wire_compress_min_bytes(min_bytes)
    segments = _extract_segments(header, payload_len)
    cast_applied = False
    cast_payload: PayloadLike = payload
    seg_meta: list[dict[str, Any]] = []

    target_itemsize = _WIRE_DTYPE_ITEMSIZE.get(wire_dtype)
    if wire_dtype != WireDtype.OFF and target_itemsize is not None and segments:
        eligible = [
            seg["dtype"] in _FLOAT_WIRE_DTYPES and target_itemsize < _ITEMSIZE_BY_DTYPE[seg["dtype"]] and seg["nbytes"] >= 0
            for seg in segments
        ]
        if any(eligible):
            outputs: list[Any] = []
            for seg, should_cast in zip(segments, eligible, strict=True):
                off = int(seg["offset"])
                nbytes = int(seg["nbytes"])
                dtype = str(seg["dtype"])
                seg_raw = payload[off : off + nbytes]
                seg_native = _as_native_payload(seg_raw)
                if should_cast:
                    casted, scale = net.cast_to_wire(seg_native, dtype, wire_dtype.value)
                    outputs.append(casted)
                    seg_meta.append(
                        {
                            "dtype": dtype,
                            "wire_dtype": wire_dtype.value,
                            "scale": float(scale),
                            "nbytes": nbytes,
                            "wire_nbytes": len(casted),
                        }
                    )
                else:
                    outputs.append(seg_native)
                    seg_meta.append(
                        {
                            "dtype": dtype,
                            "wire_dtype": "",
                            "nbytes": nbytes,
                            "wire_nbytes": len(seg_native),
                        }
                    )
            if len(outputs) == 1:
                cast_payload = outputs[0]
            else:
                cast_payload = net.concat_payloads(outputs)
            cast_applied = True
            _bump_stat("cast_frames")

    pre_codec_len = len(cast_payload)
    codec: WireCompression = WireCompression.NONE
    final_payload: PayloadLike = cast_payload
    if compression == WireCompression.LZ4 and pre_codec_len >= threshold:
        native_payload = _as_native_payload(cast_payload)
        compressed = net.lz4_compress(native_payload)
        if len(compressed) < pre_codec_len:
            codec = WireCompression.LZ4
            final_payload = compressed
            _bump_stat("compressed_frames")
        else:
            _bump_stat("compress_fallbacks")

    if not cast_applied and codec == WireCompression.NONE:
        return header, payload

    wire_meta: dict[str, Any] = {"codec": codec.value}
    if cast_applied:
        wire_meta["wire_dtype"] = wire_dtype.value
        wire_meta["segments"] = seg_meta
    if codec == WireCompression.LZ4:
        wire_meta["raw_nbytes"] = pre_codec_len
    out_header = dict(header)
    out_header.pop("wire_segments", None)
    out_header["wire"] = wire_meta
    _bump_stat("encode_frames")
    return out_header, final_payload


def decode_frame_payload(
    header: dict[str, Any],
    payload: PayloadLike,
) -> tuple[dict[str, Any], PayloadLike]:
    """Decode optional wire compression/casting metadata on a received frame.

    Args:
        header: Parsed RPC header dictionary.
        payload: Received payload bytes or native WirePayload.

    Returns:
        Tuple of ``(header_without_wire_metadata, decoded_payload)``.

    Raises:
        RuntimeError: If a wire-tagged frame arrives without the native extension.
        ValueError: If wire metadata is malformed or sizes do not match.
    """
    meta = header.get("wire")
    if not isinstance(meta, dict):
        return header, payload
    _bump_stat("decode_calls")
    net = native_module()
    if payload is None:
        payload = b""
    native_payload = _as_native_payload(payload) if len(payload) > 0 else _as_native_payload(b"")
    raw_codec = meta.get("codec", WireCompression.NONE.value)
    codec = str(raw_codec)
    if codec == WireCompression.LZ4:
        raw_nbytes = meta.get("raw_nbytes")
        if (
            not isinstance(raw_nbytes, int)
            or isinstance(raw_nbytes, bool)
            or raw_nbytes < 0
            or raw_nbytes > MAX_PAYLOAD_BYTES
        ):
            raise ValueError("Invalid lz4 wire metadata: invalid raw_nbytes")
        decoded: Any = net.lz4_decompress(native_payload, raw_nbytes)
        _bump_stat("decompress_frames")
    elif codec in (WireCompression.NONE, WireCompression.RAW, WireCompression.OFF, ""):
        decoded = native_payload
    else:
        raise ValueError(f"Unsupported wire codec: {raw_codec!r}")

    segments = meta.get("segments")
    if segments is not None:
        if not isinstance(segments, list):
            raise ValueError("Invalid wire metadata: segments must be a list")
        expected_wire_total = 0
        expected_orig_total = 0
        for seg in segments:
            if not isinstance(seg, dict):
                raise ValueError("Invalid wire segment metadata")
            wire_nbytes = seg.get("wire_nbytes")
            orig_nbytes = seg.get("nbytes")
            if (
                not isinstance(wire_nbytes, int)
                or isinstance(wire_nbytes, bool)
                or wire_nbytes < 0
                or not isinstance(orig_nbytes, int)
                or isinstance(orig_nbytes, bool)
                or orig_nbytes < 0
            ):
                raise ValueError("Invalid wire segment sizes")
            expected_wire_total += wire_nbytes
            expected_orig_total += orig_nbytes
        if len(decoded) != expected_wire_total:
            raise ValueError("Wire payload size does not match segment metadata")
        outputs: list[Any] = []
        offset = 0
        for seg in segments:
            wire_nbytes = int(seg["wire_nbytes"])
            orig_nbytes = int(seg["nbytes"])
            raw_wire_dtype = seg.get("wire_dtype")
            wire_dtype = "" if raw_wire_dtype is None else str(raw_wire_dtype)
            orig_dtype = str(seg.get("dtype", ""))
            raw_scale = seg.get("scale", 1.0)
            if isinstance(raw_scale, bool):
                raise ValueError("Invalid wire segment scale")
            try:
                scale = float(raw_scale)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid wire segment scale: {raw_scale!r}") from exc
            if not math.isfinite(scale) or scale <= 0.0:
                raise ValueError(f"Invalid wire segment scale: {scale!r}")
            seg_payload = decoded[offset : offset + wire_nbytes]
            offset += wire_nbytes
            if wire_dtype:
                restored = net.cast_from_wire(seg_payload, wire_dtype, orig_dtype, scale)
                if len(restored) != orig_nbytes:
                    raise ValueError("Restored wire segment size mismatch")
                outputs.append(restored)
            else:
                if len(seg_payload) != orig_nbytes:
                    raise ValueError("Uncast wire segment size mismatch")
                outputs.append(seg_payload)
        if len(outputs) == 1:
            result: PayloadLike = outputs[0]
        else:
            result = net.concat_payloads(outputs)
        if len(result) != expected_orig_total:
            raise ValueError("Decoded wire payload size mismatch")
    else:
        result = decoded

    out_header = dict(header)
    out_header.pop("wire", None)
    out_header.pop("wire_segments", None)
    if len(result) == 0:
        result = b""
    return out_header, result


def make_wire_accept(
    compression: WireCompression,
    wire_dtype: WireDtype,
) -> dict[str, Any] | None:
    """Build the ``accept_wire`` header hint for responses accepted by a client.

    Args:
        compression: Resolved compression mode.
        wire_dtype: Resolved wire dtype mode.

    Returns:
        Header dictionary, or ``None`` when both modes are off.
    """
    out: dict[str, Any] = {}
    if compression != WireCompression.OFF:
        out["compress"] = compression.value
    if wire_dtype != WireDtype.OFF:
        out["dtype"] = wire_dtype.value
    return out or None
