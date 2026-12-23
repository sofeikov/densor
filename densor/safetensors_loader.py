"""Controller-header-only parallel ``safetensors`` loader and HuggingFace hook."""

from __future__ import annotations

import copy
import gc
import importlib
import inspect
import json
import math
import os
import struct
import sys
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from .enums import (
    Backend,
    CheckpointFormat,
    DeviceTargetKind,
    MemoryTier,
    RpcCommand,
    SafetensorsDtype,
    SafetensorsScatterMode,
    SafetensorsSourceKind,
)
from .hf_conversion import (
    CheckpointNames,
    ConversionPart,
    TensorConversion,
    convert_parts,
    prefix_variants,
    resolve_checkpoint_names,
)
from .hf_placement import (
    DensorDiskOffloadStore,
    ParsedDeviceTarget,
    apply_heterogeneous_dispatch,
    has_heterogeneous_targets,
    infer_heterogeneous_device_map,
    is_hf_cache_blob,
    is_uniform_densor_map,
    normalize_densor_device_map,
    parse_device_target,
    resolve_key_target,
    resolve_worker_index,
)
from .hf_quant import (
    QuantPrepResult,
    QuantSpec,
    finalize_quantized_modules,
    prepare_model_for_quantization,
    quantize_weight_on_the_fly,
    resolve_dequantizer,
    resolve_quant_spec,
)
from .legacy_loader import (
    LegacyTensorMeta,
    inspect_legacy_checkpoint,
    resolve_legacy_checkpoint_paths,
    stream_load_legacy_checkpoint,
)
from .logging_utils import get_logger
from .protocol import FP8_DTYPES, dtype_to_name, name_to_dtype, normalize_dtype, pack_tensor, unpack_tensor
from .runtime import RUNTIME
from .safetensors_http import (
    DEFAULT_HTTP_INITIAL_HEADER_PROBE_BYTES,
    HttpRangeClient,
    is_http_url,
    is_s3_url,
    redact_url,
    resolve_http_index_urls,
    resolve_s3_safetensors_urls,
    validate_http_url,
)

logger = get_logger(__name__)

_SAFETENSORS_HEADER_PREFIX = struct.Struct("<Q")
_SAFETENSORS_HEADER_PREFIX_BYTES = _SAFETENSORS_HEADER_PREFIX.size
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024
_DEFAULT_SCATTER_BATCH_BYTES = 64 * 1024 * 1024
_SCATTER_MAX_JOBS = 32
# Bytes that a worker reads for one request. The client waits longer for a request that reads more.
_LOAD_CHUNK_BYTES = 1024 * 1024 * 1024


def _compute_nbytes(shape: Sequence[int], dtype: torch.dtype) -> int:
    """Compute byte footprint for a tensor shape and dtype.

    Args:
        shape: Tensor shape dimensions.
        dtype: Tensor scalar dtype.

    Returns:
        Byte count of the contiguous tensor.
    """
    numel = 1
    for d in shape:
        numel *= int(d)
    return numel * torch.empty((), dtype=dtype).element_size()


@dataclass(frozen=True)
class SafetensorsTensorInfo:
    """Metadata for one tensor parsed from a ``safetensors`` header."""

    name: str
    path: Path | None
    dtype_name: str
    shape: tuple[int, ...]
    data_offset: int
    byte_length: int = 0
    url: str | None = None


@dataclass(frozen=True)
class _ResolvedSafetensorsFile:
    """Resolved safetensors shard path or remote URL with optional HF coordinates."""

    path: Path | None
    source_root: Path | None = None
    source_kind: SafetensorsSourceKind = SafetensorsSourceKind.LOCAL
    url: str | None = None
    http_headers: dict[str, str] | None = None
    display_path: str = ""
    hf_repo_id: str | None = None
    hf_revision: str | None = None
    hf_filename: str | None = None
    hf_local_files_only: bool = False


def _wire_dtype_from_safetensors(name: str, source_label: str | Path, tensor_name: str) -> str:
    """Map a ``safetensors`` JSON dtype name onto a densor wire dtype name.

    Args:
        name: Raw safetensors dtype token (for example ``"BF16"``).
        source_label: Source checkpoint file path or URL for error messages.
        tensor_name: Tensor key for error messages.

    Returns:
        Canonical densor wire dtype string.

    Raises:
        ValueError: If the safetensors dtype token is unsupported.
    """
    try:
        wire = SafetensorsDtype[name.upper()].value
    except KeyError as exc:
        raise ValueError(f"Unsupported safetensors dtype {name!r} for {tensor_name!r} in {source_label}") from exc
    try:
        name_to_dtype(wire)
    except ValueError as exc:
        raise ValueError(f"Unsupported torch dtype for safetensors {name!r} in {source_label}") from exc
    return wire


def _parse_safetensors_header_bytes(
    header_bytes: bytes,
    *,
    file_size: int | None,
    data_base: int,
    source_label: str,
    path: Path | None,
    url: str | None = None,
) -> list[SafetensorsTensorInfo]:
    """Parse and validate a raw ``safetensors`` JSON header payload.

    Args:
        header_bytes: Raw UTF-8 JSON header bytes (excluding the 8-byte length prefix).
        file_size: Total file size in bytes when known, or ``None``.
        data_base: Byte offset where tensor data begins (``8 + len(header_bytes)``).
        source_label: Human-readable path or redacted URL for error messages.
        path: Local file path, or ``None`` for remote HTTP/S3/HF headers.
        url: Optional remote HTTP/HTTPS URL associated with the shard.

    Returns:
        List of validated :class:`SafetensorsTensorInfo` records sorted by data offset.

    Raises:
        ValueError: If the JSON header or any tensor metadata entry is invalid or out of range.
    """
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed safetensors JSON header in {source_label}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"Malformed safetensors header in {source_label}: expected JSON object")
    infos: list[SafetensorsTensorInfo] = []
    for tensor_name, meta in header.items():
        if tensor_name == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"Invalid safetensors tensor entry {tensor_name!r} in {source_label}")
        raw_dtype = meta.get("dtype")
        raw_shape = meta.get("shape")
        raw_offsets = meta.get("data_offsets")
        if not isinstance(raw_dtype, str) or not isinstance(raw_shape, list) or not isinstance(raw_offsets, list):
            raise ValueError(f"Invalid safetensors tensor metadata for {tensor_name!r} in {source_label}")
        if len(raw_offsets) != 2:
            raise ValueError(f"Invalid data_offsets for {tensor_name!r} in {source_label}")
        for dim_val in raw_shape:
            if not isinstance(dim_val, int) or isinstance(dim_val, bool) or dim_val < 0:
                raise ValueError(f"Invalid safetensors shape dimension {dim_val!r} for {tensor_name!r} in {source_label}")
        for off_val in raw_offsets:
            if not isinstance(off_val, int) or isinstance(off_val, bool) or off_val < 0:
                raise ValueError(f"Invalid safetensors data offset {off_val!r} for {tensor_name!r} in {source_label}")
        dtype_name = _wire_dtype_from_safetensors(raw_dtype, source_label, str(tensor_name))
        dtype = name_to_dtype(dtype_name)
        shape = tuple(int(d) for d in raw_shape)
        start = int(raw_offsets[0])
        end = int(raw_offsets[1])
        expected = _compute_nbytes(shape, dtype)
        if start < 0 or end < start or (file_size is not None and end > file_size - data_base):
            raise ValueError(
                f"Out-of-range safetensors data offsets [{start}, {end}) for {tensor_name!r} in {source_label}"
            )
        if end - start != expected:
            raise ValueError(
                f"Safetensors byte length mismatch for {tensor_name!r} in {source_label}: "
                f"offsets span {end - start} bytes, expected {expected}"
            )
        infos.append(
            SafetensorsTensorInfo(
                name=str(tensor_name),
                path=path,
                dtype_name=dtype_name,
                shape=shape,
                data_offset=data_base + start,
                byte_length=expected,
                url=url,
            )
        )
    infos.sort(key=lambda info: info.data_offset)
    return infos


def parse_safetensors_header(path: str | Path) -> tuple[Path, list[SafetensorsTensorInfo]]:
    """Read only a ``safetensors`` JSON header and return tensor metadata.

    The controller intentionally avoids ``safetensors.safe_open`` here because
    ``safe_open`` mmaps the entire file; on hosts with strict overcommit or
    address-space limits that fails with ``ENOMEM`` for 60+ GiB checkpoints.
    Workers still use ``safe_open`` to slice their assigned rows.

    Args:
        path: Local ``.safetensors`` file path.

    Returns:
        Tuple of ``(resolved_path, tensor_infos)`` sorted by file data offset.

    Raises:
        ValueError: If the file header is malformed, truncated, or contains invalid ranges.
        OSError: If the file cannot be opened.
    """
    p = Path(path).expanduser().resolve()
    file_size = p.stat().st_size
    if file_size < _SAFETENSORS_HEADER_PREFIX_BYTES:
        raise ValueError(f"Invalid safetensors file (too small): {p}")
    with p.open("rb") as fh:
        header_len_raw = fh.read(_SAFETENSORS_HEADER_PREFIX_BYTES)
        if len(header_len_raw) != _SAFETENSORS_HEADER_PREFIX_BYTES:
            raise ValueError(f"Truncated safetensors header length: {p}")
        header_len = int(_SAFETENSORS_HEADER_PREFIX.unpack(header_len_raw)[0])
        if (
            header_len == 0
            or header_len > _MAX_SAFETENSORS_HEADER_BYTES
            or _SAFETENSORS_HEADER_PREFIX_BYTES + header_len > file_size
        ):
            raise ValueError(
                f"Invalid safetensors header length {header_len} for {p} "
                f"(max {_MAX_SAFETENSORS_HEADER_BYTES}, file size {file_size})"
            )
        header_bytes = fh.read(header_len)
    data_base = _SAFETENSORS_HEADER_PREFIX_BYTES + header_len
    infos = _parse_safetensors_header_bytes(
        header_bytes,
        file_size=file_size,
        data_base=data_base,
        source_label=str(p),
        path=p,
    )
    return p, infos


def parse_safetensors_header_http(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    client: HttpRangeClient | None = None,
    allowed_http_hosts: Sequence[str] | None = None,
) -> tuple[str, list[SafetensorsTensorInfo], int | None]:
    """Read only a remote ``safetensors`` JSON header using HTTP ``Range`` requests.

    Fetches an initial 64 KiB probe (clamped at EOF) and issues at most one additional
    Range request when the JSON header extends past the probe.

    Args:
        url: Remote HTTP/HTTPS URL of a ``.safetensors`` file.
        headers: Optional extra HTTP request headers.
        client: Optional reusable :class:`HttpRangeClient` instance.
        allowed_http_hosts: Optional host allowlist checked on initial URL and redirects.

    Returns:
        Tuple of ``(url, tensor_infos, total_file_size_or_none)``.

    Raises:
        ValueError: If the header is truncated, oversized, malformed, or out of range.
        PermissionError: If URL validation fails.
    """
    validate_http_url(url, allowed_http_hosts=allowed_http_hosts)
    owns_client = client is None
    http_client = client if client is not None else HttpRangeClient()
    source_label = redact_url(url)
    try:
        probe_bytes, total_size = http_client.fetch_range(
            url,
            0,
            DEFAULT_HTTP_INITIAL_HEADER_PROBE_BYTES,
            headers=headers,
            allowed_http_hosts=allowed_http_hosts,
            allow_clamp=True,
        )
        if len(probe_bytes) < _SAFETENSORS_HEADER_PREFIX_BYTES:
            raise ValueError(f"Invalid remote safetensors file (too small): {source_label}")
        header_len = int(_SAFETENSORS_HEADER_PREFIX.unpack(probe_bytes[:_SAFETENSORS_HEADER_PREFIX_BYTES])[0])
        header_end = _SAFETENSORS_HEADER_PREFIX_BYTES + header_len
        if (
            header_len == 0
            or header_len > _MAX_SAFETENSORS_HEADER_BYTES
            or (total_size is not None and header_end > total_size)
        ):
            raise ValueError(
                f"Invalid safetensors header length {header_len} for {source_label} "
                f"(max {_MAX_SAFETENSORS_HEADER_BYTES}, file size {total_size})"
            )
        if header_end <= len(probe_bytes):
            header_bytes = probe_bytes[_SAFETENSORS_HEADER_PREFIX_BYTES:header_end]
        else:
            extra_bytes, total_extra = http_client.fetch_range(
                url,
                len(probe_bytes),
                header_end,
                headers=headers,
                allowed_http_hosts=allowed_http_hosts,
            )
            if total_size is None and total_extra is not None:
                total_size = total_extra
            if total_size is not None and header_end > total_size:
                raise ValueError(
                    f"Invalid safetensors header length {header_len} for {source_label} "
                    f"(file size {total_size})"
                )
            header_bytes = probe_bytes[_SAFETENSORS_HEADER_PREFIX_BYTES:] + extra_bytes
    finally:
        if owns_client:
            http_client.close()

    infos = _parse_safetensors_header_bytes(
        header_bytes,
        file_size=total_size,
        data_base=_SAFETENSORS_HEADER_PREFIX_BYTES + header_len,
        source_label=source_label,
        path=None,
        url=url,
    )
    return url, infos, total_size


def _files_from_index(index_path: Path) -> list[Path]:
    """Resolve ``weight_map`` shard filenames from a ``safetensors.index.json`` file.

    Args:
        index_path: Path to a model safetensors index JSON file.

    Returns:
        Sorted list of validated existing shard file paths.

    Raises:
        ValueError: If the index contains no shard files or any entry escapes ``index_path.parent``.
        FileNotFoundError: If any referenced shard file is missing.
    """
    raw = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = raw.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Invalid safetensors index (missing weight_map): {index_path}")
    files = sorted({str(v) for v in weight_map.values()})
    base_lexical = Path(os.path.abspath(str(index_path.parent)))
    base_resolved = index_path.parent.resolve()
    resolved: list[Path] = []
    for name in files:
        rel = Path(name)
        if rel.is_absolute():
            raise ValueError(f"Safetensors index contains absolute shard path: {name!r}")
        cand = index_path.parent / rel
        cand_lexical = Path(os.path.abspath(str(cand)))
        if not cand_lexical.is_relative_to(base_lexical):
            raise ValueError(f"Safetensors index shard path escapes index directory: {name!r}")
        cand_resolved = cand.resolve()
        if not cand_resolved.is_relative_to(base_resolved) and not is_hf_cache_blob(index_path, cand, cand_resolved):
            raise ValueError(f"Safetensors index shard path escapes index directory: {name!r}")
        resolved.append(cand_lexical)
    missing = [str(p) for p in resolved if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Safetensors index references missing shard files: {missing[:5]}")
    return resolved


def _resolve_directory_safetensors(
    root: Path,
    *,
    subfolder: str,
    variant: str | None,
) -> list[Path]:
    """Resolve safetensors files beneath a checkpoint directory.

    Args:
        root: Base checkpoint directory.
        subfolder: Optional relative subfolder inside ``root``.
        variant: Optional HuggingFace weight variant suffix.

    Returns:
        Ordered list of safetensors shard paths.

    Raises:
        FileNotFoundError: If the directory/subfolder contains no matching safetensors files.
    """
    base = root / subfolder if subfolder else root
    if not base.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {base}")
    if variant:
        index_candidates = [
            base / f"model.safetensors.index.{variant}.json",
            base / f"model.{variant}.safetensors.index.json",
        ]
        for candidate in index_candidates:
            if candidate.is_file():
                return _files_from_index(candidate)
        direct_candidates = [
            base / f"model.{variant}.safetensors",
            base / f"model-{variant}.safetensors",
        ]
        for candidate in direct_candidates:
            if candidate.is_file():
                return [candidate]
        files = sorted(base.glob("*.safetensors"))
        variant_files = [
            path
            for path in files
            if f".{variant}." in path.name or path.name.endswith(f".{variant}.safetensors")
        ]
        if not variant_files:
            raise FileNotFoundError(
                f"No .safetensors files matching variant {variant!r} found in directory {base}"
            )
        return variant_files
    index_path = base / "model.safetensors.index.json"
    if index_path.is_file():
        return _files_from_index(index_path)
    direct = base / "model.safetensors"
    if direct.is_file():
        return [direct]
    files = sorted(base.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in directory {base}")
    return files


def _resolve_hf_auth_headers(token: str | bool | None, base_headers: Mapping[str, str] | None) -> dict[str, str] | None:
    """Build merged HTTP headers including a Bearer token for HuggingFace Hub requests.

    Args:
        token: Optional HuggingFace token string or boolean.
        base_headers: Optional caller-supplied headers.

    Returns:
        Merged header dictionary, or ``None`` when no headers are required.
    """
    merged: dict[str, str] = {str(k): str(v) for k, v in base_headers.items()} if base_headers else {}
    has_auth = any(k.lower() == "authorization" for k in merged)
    if not has_auth:
        token_str: str | None = None
        if isinstance(token, str) and token.strip():
            token_str = token.strip()
        elif token is True:
            try:
                hf_hub: Any = importlib.import_module("huggingface_hub")
                get_tok = getattr(hf_hub, "get_token", None)
                if callable(get_tok):
                    resolved = get_tok()
                    if isinstance(resolved, str) and resolved.strip():
                        token_str = resolved.strip()
            except Exception:
                token_str = None
        if token_str is not None:
            merged["Authorization"] = f"Bearer {token_str}"
    return merged or None


def _select_hf_repo_filenames(
    all_files: Sequence[str],
    *,
    subfolder: str,
    variant: str | None,
) -> tuple[str | None, list[str]]:
    """Select an index JSON or direct shard filenames from a HuggingFace repo file listing.

    Args:
        all_files: Relative POSIX paths reported by ``HfApi.list_repo_files``.
        subfolder: Optional subfolder prefix inside the repository.
        variant: Optional HuggingFace checkpoint variant name.

    Returns:
        Tuple of ``(index_filename_or_none, direct_shard_filenames)``.
    """
    prefix = f"{subfolder.strip('/')}/" if subfolder else ""
    direct_files = [
        f for f in all_files
        if f.startswith(prefix) and "/" not in f[len(prefix) :]
    ]
    file_set = set(direct_files)
    if variant:
        for idx_name in (
            f"{prefix}model.safetensors.index.{variant}.json",
            f"{prefix}model.{variant}.safetensors.index.json",
        ):
            if idx_name in file_set:
                return idx_name, []
        for direct_name in (
            f"{prefix}model.{variant}.safetensors",
            f"{prefix}model-{variant}.safetensors",
        ):
            if direct_name in file_set:
                return None, [direct_name]
        matched = sorted(
            f for f in direct_files
            if f.endswith(".safetensors") and (f".{variant}." in f or f.endswith(f".{variant}.safetensors"))
        )
        return None, matched
    default_idx = f"{prefix}model.safetensors.index.json"
    if default_idx in file_set:
        return default_idx, []
    default_direct = f"{prefix}model.safetensors"
    if default_direct in file_set:
        return None, [default_direct]
    return None, sorted(f for f in direct_files if f.endswith(".safetensors"))


def _resolve_safetensors_entries(
    source: str | Path | os.PathLike[str] | Sequence[str | Path | os.PathLike[str]],
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
    subfolder: str = "",
    variant: str | None = None,
    http_range: bool = True,
    http_headers: Mapping[str, str] | None = None,
    allow_remote_http: bool = True,
) -> list[_ResolvedSafetensorsFile]:
    """Resolve local files, directories, indexes, HTTP/S3 URLs, or an HF repo id.

    Args:
        source: Single file, directory, index file, HTTP/HTTPS URL, ``s3://`` URI,
            sequence of sources, or HuggingFace repo id.
        revision: Optional HuggingFace revision.
        cache_dir: Optional HuggingFace cache directory.
        local_files_only: Restrict HuggingFace resolution to already-cached files.
        token: Optional HuggingFace auth token.
        subfolder: Optional checkpoint subfolder inside a local directory, S3 prefix, or HF repo.
        variant: Optional HuggingFace checkpoint variant name.
        http_range: Enable HTTP Range resolution for HTTP, S3, and HF sources.
        http_headers: Optional extra HTTP request headers.
        allow_remote_http: When ``False``, restrict resolution to local filesystem paths.

    Returns:
        Ordered list of :class:`_ResolvedSafetensorsFile` entries.

    Raises:
        FileNotFoundError: If no safetensors files can be resolved.
        ValueError: If a local file is not a safetensors file or an index is invalid.
        RuntimeError: If a remote source requires an optional dependency that is missing.
        TypeError: If ``source`` has an unsupported type.
    """
    hdrs_copy: dict[str, str] | None = (
        {str(k): str(v) for k, v in http_headers.items()} if http_headers else None
    )
    if isinstance(source, (str, Path, os.PathLike)):
        raw = str(os.fspath(source)).strip()
        if is_http_url(raw):
            if not allow_remote_http:
                raise ValueError(f"Remote HTTP URL cannot be resolved to a local Path: {redact_url(raw)}")
            if not http_range:
                raise ValueError(
                    f"Loading from HTTP/HTTPS URL requires http_range=True: {redact_url(raw)}"
                )
            parsed_path = raw.split("?", 1)[0].split("#", 1)[0].lower()
            if parsed_path.endswith(".json"):
                http_client = HttpRangeClient()
                try:
                    shard_urls = resolve_http_index_urls(raw, client=http_client, headers=hdrs_copy)
                finally:
                    http_client.close()
                return [
                    _ResolvedSafetensorsFile(
                        path=None,
                        source_kind=SafetensorsSourceKind.HTTP,
                        url=s_url,
                        http_headers=hdrs_copy,
                        display_path=redact_url(s_url),
                    )
                    for s_url in shard_urls
                ]
            validate_http_url(raw)
            return [
                _ResolvedSafetensorsFile(
                    path=None,
                    source_kind=SafetensorsSourceKind.HTTP,
                    url=raw,
                    http_headers=hdrs_copy,
                    display_path=redact_url(raw),
                )
            ]

        if is_s3_url(raw):
            if not allow_remote_http:
                raise ValueError(f"Remote S3 URI cannot be resolved to a local Path: {raw}")
            if not http_range:
                raise ValueError(f"Loading from s3:// URI requires http_range=True: {raw}")
            s3_pairs = resolve_s3_safetensors_urls(raw, subfolder=subfolder, variant=variant)
            return [
                _ResolvedSafetensorsFile(
                    path=None,
                    source_kind=SafetensorsSourceKind.S3,
                    url=presigned_url,
                    http_headers=hdrs_copy,
                    display_path=display_uri,
                )
                for display_uri, presigned_url in s3_pairs
            ]

        if "://" in raw and not isinstance(source, os.PathLike):
            raise PermissionError(f"Unsupported checkpoint URI scheme: {raw.split('://', 1)[0]!r}")

        p = Path(raw).expanduser()
        if p.exists():
            abs_p = Path(os.path.abspath(str(p)))
            if abs_p.is_dir():
                dir_files = _resolve_directory_safetensors(abs_p, subfolder=subfolder, variant=variant)
                return [_ResolvedSafetensorsFile(path=f, source_root=abs_p, display_path=str(f)) for f in dir_files]
            if abs_p.suffix.lower() == ".json":
                return [
                    _ResolvedSafetensorsFile(path=f, source_root=abs_p.parent, display_path=str(f))
                    for f in _files_from_index(abs_p)
                ]
            if abs_p.is_file():
                if abs_p.suffix.lower() != ".safetensors":
                    raise ValueError(f"Not a safetensors file: {p}")
                return [_ResolvedSafetensorsFile(path=abs_p, source_root=abs_p.parent, display_path=str(abs_p))]
        looks_local = (
            isinstance(source, os.PathLike)
            or raw.startswith(("/", "./", "../", "~", "\\"))
            or raw in {".", ".."}
            or raw.lower().endswith((".safetensors", ".json"))
            or (len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha())
        )
        if looks_local:
            raise FileNotFoundError(f"Safetensors path does not exist: {p}")
        try:
            huggingface_hub: Any = importlib.import_module("huggingface_hub")
        except ImportError as exc:
            raise RuntimeError(
                f"Path {raw!r} does not exist locally and huggingface_hub is required to resolve repo ids"
            ) from exc

        prefix = f"{subfolder.strip('/')}/" if subfolder else ""
        if variant:
            patterns = [
                f"{prefix}*.{variant}.safetensors",
                f"{prefix}*.safetensors.index.{variant}.json",
                f"{prefix}*.{variant}.safetensors.index.json",
            ]
        else:
            patterns = [
                f"{prefix}*.safetensors",
                f"{prefix}*.safetensors.index.json",
            ]
        hf_hub_url_fn = getattr(huggingface_hub, "hf_hub_url", None)
        hf_headers = _resolve_hf_auth_headers(token, hdrs_copy)

        def _make_hf_url(rel_name: str) -> str | None:
            if not (http_range and allow_remote_http and callable(hf_hub_url_fn)):
                return None
            try:
                return str(hf_hub_url_fn(repo_id=raw, filename=rel_name, revision=revision))
            except TypeError:
                return str(hf_hub_url_fn(raw, rel_name))

        # 1. Prefer already-cached local HF snapshot when available (and attach hf_hub_url for remote workers).
        try:
            cache = str(cache_dir) if cache_dir is not None else None
            try:
                found = huggingface_hub.snapshot_download(
                    repo_id=raw,
                    revision=revision,
                    cache_dir=cache,
                    allow_patterns=patterns,
                    local_files_only=True,
                    token=token,
                )
            except Exception:
                # A repository can have more weight files than the model needs. Then the main file is enough.
                main_file = None
                if variant is None:
                    options = {"cache_dir": cache, "revision": revision}
                    for name in (f"{prefix}model.safetensors.index.json", f"{prefix}model.safetensors"):
                        main_file = huggingface_hub.try_to_load_from_cache(raw, name, **options)
                        if isinstance(main_file, str):
                            break
                if not isinstance(main_file, str):
                    raise
                found = main_file.removesuffix(f"/{name}")
            cached_snap = Path(found)
            cached_files = _resolve_directory_safetensors(cached_snap, subfolder=subfolder, variant=variant)
            entries: list[_ResolvedSafetensorsFile] = []
            for f in cached_files:
                try:
                    rel_name = f.relative_to(cached_snap).as_posix()
                except ValueError:
                    rel_name = f.name
                entries.append(
                    _ResolvedSafetensorsFile(
                        path=f,
                        source_root=cached_snap,
                        source_kind=SafetensorsSourceKind.HF if http_range else SafetensorsSourceKind.LOCAL,
                        url=_make_hf_url(rel_name),
                        http_headers=hf_headers if http_range else None,
                        display_path=str(f),
                        hf_repo_id=raw,
                        hf_revision=revision,
                        hf_filename=rel_name,
                        hf_local_files_only=local_files_only,
                    )
                )
            return entries
        except Exception as cache_exc:
            if local_files_only:
                raise cache_exc

        # 2. Not cached locally: list repo files via HfApi and resolve shards over HTTP Range.
        hf_api_cls = getattr(huggingface_hub, "HfApi", None)
        if http_range and allow_remote_http and callable(hf_api_cls) and callable(hf_hub_url_fn):
            try:
                api_client = hf_api_cls(token=token) if token is not None else hf_api_cls()
                repo_files = list(api_client.list_repo_files(repo_id=raw, revision=revision))
                idx_name, direct_names = _select_hf_repo_filenames(
                    repo_files,
                    subfolder=subfolder,
                    variant=variant,
                )
                selected_names: list[str]
                if idx_name is not None:
                    idx_url = _make_hf_url(idx_name)
                    if idx_url is None:
                        raise RuntimeError(f"Failed to construct HuggingFace URL for {idx_name}")
                    http_client = HttpRangeClient()
                    try:
                        raw_idx = http_client.fetch_json(idx_url, headers=hf_headers)
                    finally:
                        http_client.close()
                    weight_map = raw_idx.get("weight_map") if isinstance(raw_idx, dict) else None
                    if not isinstance(weight_map, dict) or not weight_map:
                        raise ValueError(f"Invalid HF safetensors index (missing weight_map): {raw}/{idx_name}")
                    idx_parent = idx_name.rsplit("/", 1)[0] + "/" if "/" in idx_name else ""
                    selected_names = []
                    for shard_name in sorted({str(v) for v in weight_map.values()}):
                        if not shard_name or shard_name.startswith("/") or ".." in shard_name.split("/") or "\\" in shard_name:
                            raise ValueError(f"Invalid HF index shard filename: {shard_name!r}")
                        selected_names.append(f"{idx_parent}{shard_name}")
                else:
                    selected_names = direct_names
                if selected_names:
                    remote_entries: list[_ResolvedSafetensorsFile] = []
                    for rel_name in selected_names:
                        shard_url = _make_hf_url(rel_name)
                        if shard_url is None:
                            raise RuntimeError(f"Failed to construct HuggingFace URL for {rel_name}")
                        remote_entries.append(
                            _ResolvedSafetensorsFile(
                                path=None,
                                source_kind=SafetensorsSourceKind.HF,
                                url=shard_url,
                                http_headers=hf_headers,
                                display_path=f"{raw}/{rel_name}",
                                hf_repo_id=raw,
                                hf_revision=revision,
                                hf_filename=rel_name,
                                hf_local_files_only=False,
                            )
                        )
                    return remote_entries
            except Exception as api_exc:
                logger.debug(
                    "HF HTTP Range discovery unavailable for %s (%s); falling back to snapshot_download",
                    raw,
                    api_exc,
                )

        # 3. Fallback: full snapshot_download when HfApi/HTTP Range discovery is disabled or unavailable.
        snapshot = Path(
            huggingface_hub.snapshot_download(
                repo_id=raw,
                revision=revision,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
                allow_patterns=patterns,
                local_files_only=local_files_only,
                token=token,
            )
        )
        hf_files = _resolve_directory_safetensors(snapshot, subfolder=subfolder, variant=variant)
        entries = []
        for f in hf_files:
            try:
                rel_name = f.relative_to(snapshot).as_posix()
            except ValueError:
                rel_name = f.name
            entries.append(
                _ResolvedSafetensorsFile(
                    path=f,
                    source_root=snapshot,
                    source_kind=SafetensorsSourceKind.HF,
                    url=_make_hf_url(rel_name),
                    http_headers=hf_headers if http_range else None,
                    display_path=str(f),
                    hf_repo_id=raw,
                    hf_revision=revision,
                    hf_filename=rel_name,
                    hf_local_files_only=local_files_only,
                )
            )
        return entries

    if isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
        resolved_entries: list[_ResolvedSafetensorsFile] = []
        for entry in source:
            resolved_entries.extend(
                _resolve_safetensors_entries(
                    entry,
                    revision=revision,
                    cache_dir=cache_dir,
                    local_files_only=local_files_only,
                    token=token,
                    subfolder=subfolder,
                    variant=variant,
                    http_range=http_range,
                    http_headers=hdrs_copy,
                    allow_remote_http=allow_remote_http,
                )
            )
        return resolved_entries
    raise TypeError(f"Unsupported safetensors source type: {type(source).__name__}")


def resolve_safetensors_paths(
    source: str | Path | os.PathLike[str] | Sequence[str | Path | os.PathLike[str]],
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
    subfolder: str = "",
    variant: str | None = None,
) -> list[Path]:
    """Resolve local files, directories, indexes, or a HuggingFace repo id to safetensors shards.

    Args:
        source: Single file, directory, index file, sequence of files, or HuggingFace repo id.
        revision: Optional HuggingFace revision.
        cache_dir: Optional HuggingFace cache directory.
        local_files_only: Restrict HuggingFace resolution to already-cached files.
        token: Optional HuggingFace auth token.
        subfolder: Optional checkpoint subfolder inside a local directory or HF repo.
        variant: Optional HuggingFace checkpoint variant name.

    Returns:
        Ordered list of local ``.safetensors`` file paths.

    Raises:
        FileNotFoundError: If no safetensors files can be resolved.
        ValueError: If a local file is not a safetensors file, an index is invalid,
            or a remote HTTP/S3 URI is passed.
    """
    entries = _resolve_safetensors_entries(
        source,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
        subfolder=subfolder,
        variant=variant,
        http_range=False,
        allow_remote_http=False,
    )
    out: list[Path] = []
    for entry in entries:
        if entry.path is None:
            raise ValueError(f"Remote safetensors entry has no local path: {entry.display_path}")
        out.append(entry.path)
    return out


def _map_worker_path(
    file_entry: _ResolvedSafetensorsFile,
    w_idx: int,
    worker_name: str,
    worker_path_map: Mapping[int | str, str | tuple[str, str]] | None,
) -> str:
    """Resolve the path string dispatched to worker ``w_idx`` for ``file_entry``.

    Args:
        file_entry: Controller-resolved safetensors file record.
        w_idx: Worker index.
        worker_name: Worker display name.
        worker_path_map: Optional per-worker path or prefix remapping table.

    Returns:
        Path string sent to the worker in ``LOAD_SHARDS`` (empty for remote-only URLs).
    """
    if file_entry.path is None:
        return ""
    if worker_path_map is not None:
        spec = worker_path_map.get(w_idx)
        if spec is None:
            spec = worker_path_map.get(worker_name)
        if spec is not None:
            unmapped = os.path.abspath(os.path.expanduser(str(file_entry.path)))
            if isinstance(spec, tuple):
                src_prefix, dst_prefix = spec
                src_norm = os.path.abspath(os.path.expanduser(src_prefix))
                dst_norm = os.path.expanduser(dst_prefix).rstrip("/")
                if src_norm == "/":
                    return f"{dst_norm}{unmapped}"
                src_stripped = src_norm.rstrip("/")
                if unmapped == src_stripped:
                    return dst_norm or "/"
                if unmapped.startswith(src_stripped + "/"):
                    return f"{dst_norm}{unmapped[len(src_stripped):]}"
                return unmapped
            dst_str = os.path.expanduser(spec)
            if dst_str.lower().endswith(".safetensors"):
                return dst_str
            if file_entry.source_root is not None:
                root_abs = os.path.abspath(os.path.expanduser(str(file_entry.source_root)))
                try:
                    rel = Path(unmapped).relative_to(root_abs)
                    return str(Path(dst_str) / rel)
                except ValueError:
                    pass
            return str(Path(dst_str) / Path(unmapped).name)
    return str(file_entry.path.resolve())


def _update_shard_tier(storage_id: int, shard_id: int, res_tier: MemoryTier) -> None:
    """Update tracked tier placement on a runtime ``StorageEntry`` shard.

    Args:
        storage_id: Logical storage ID.
        shard_id: Worker shard ID.
        res_tier: Reported worker :class:`MemoryTier`.
    """
    entry = RUNTIME._storages.get(storage_id)
    if entry is None:
        return
    for sh in entry.shards:
        if sh.shard_id == shard_id:
            sh.tier = res_tier
            break


def _stream_missing_shards(
    cluster: Any,
    missing_shards: list[tuple[int, dict[str, Any], Path]],
    tier2_sids: dict[int, list[int]],
) -> None:
    """Stream slices via ``PUT`` to workers that lack local access to safetensors files.

    Opens each local file once with ``safe_open``, reads and packs only one shard
    slice at a time, and immediately drops references so controller RSS stays bounded
    to a single slice rather than the full checkpoint.

    Args:
        cluster: Active cluster client.
        missing_shards: List of ``(worker_idx, descriptor, controller_local_path)``.
        tier2_sids: Mapping accumulating Tier-2 shard IDs per worker for optional prefetch.
    """
    counts_by_worker: dict[int, int] = {}
    by_path: dict[Path, list[tuple[int, dict[str, Any]]]] = {}
    for w_idx, desc, local_path in missing_shards:
        counts_by_worker[w_idx] = counts_by_worker.get(w_idx, 0) + 1
        by_path.setdefault(local_path.resolve(), []).append((w_idx, desc))

    for w_idx, count in counts_by_worker.items():
        w_name = cluster.workers[w_idx].name if 0 <= w_idx < len(cluster.workers) else f"worker-{w_idx}"
        logger.warning(
            "Worker %s does not have local safetensors file(s) for %d shard(s); "
            "falling back to chunked slice streaming from controller",
            w_name,
            count,
        )

    for resolved_path, items_for_file in by_path.items():
        with safe_open(str(resolved_path), framework="pt", device=str(Backend.CPU)) as fh:
            for w_idx, desc in items_for_file:
                sid = int(desc["shard_id"])
                tensor_name = str(desc["name"])
                shape = tuple(int(d) for d in desc["shape"])
                start = int(desc.get("start", 0))
                end = int(desc.get("end", 0))
                target_dtype = name_to_dtype(str(desc["dtype"]))
                src_slice = fh.get_tensor(tensor_name) if len(shape) == 0 else fh.get_slice(tensor_name)[start:end]
                if src_slice.dtype != target_dtype:
                    src_slice = src_slice.to(dtype=target_dtype)
                raw = pack_tensor(src_slice)
                del src_slice
                put_req: dict[str, Any] = {
                    "cmd": RpcCommand.PUT,
                    "shard_id": sid,
                    "shape": list(shape),
                    "dtype": desc["dtype"],
                    "storage_id": desc["storage_id"],
                    "session_id": desc["session_id"],
                    "owner_pid": desc["owner_pid"],
                }
                if "tier" in desc:
                    put_req["tier"] = desc["tier"]
                resps = cluster.call_rpc([(w_idx, put_req, raw)], op_name="densor::load_safetensors_stream")
                del raw
                resp = resps[0][0]
                res_tier = MemoryTier(str(resp.get("tier", MemoryTier.TIER0)))
                _update_shard_tier(int(desc["storage_id"]), sid, res_tier)
                if res_tier == MemoryTier.TIER2:
                    tier2_sids.setdefault(w_idx, []).append(sid)


def _resolve_scatter_batch_bytes() -> int:
    """Resolve the staging batch size cap for local-only P2P scatter waves.

    Returns:
        Maximum staging bytes per P2P scatter wave (defaults to 64 MiB).
    """
    raw = os.environ.get("DENSOR_SCATTER_BATCH_BYTES", "").strip()
    if not raw:
        return _DEFAULT_SCATTER_BATCH_BYTES
    try:
        parsed = int(raw)
    except ValueError:
        return _DEFAULT_SCATTER_BATCH_BYTES
    return max(64 * 1024, parsed)


def _resolve_scatter_seed_worker(
    cluster: Any,
    scatter_seed_worker: int | str | None,
    candidate_workers: Collection[int],
) -> int:
    """Resolve the seed worker index used when no worker has a local copy of a shard file.

    Args:
        cluster: Active cluster client.
        scatter_seed_worker: Optional explicit worker index or worker name.
        candidate_workers: Worker indices missing shards for this file.

    Returns:
        Validated worker index inside ``[0, len(cluster.workers))``.

    Raises:
        ValueError: If ``scatter_seed_worker`` is out of range or unknown.
    """
    n_workers = len(cluster.workers)
    if scatter_seed_worker is not None:
        if isinstance(scatter_seed_worker, bool):
            raise ValueError(f"Invalid scatter_seed_worker: {scatter_seed_worker!r}")
        if isinstance(scatter_seed_worker, int):
            if 0 <= scatter_seed_worker < n_workers:
                return int(scatter_seed_worker)
            raise ValueError(
                f"scatter_seed_worker index {scatter_seed_worker} out of range for {n_workers} worker(s)"
            )
        target_name = str(scatter_seed_worker)
        for idx, w in enumerate(cluster.workers):
            if str(w.name) == target_name:
                return idx
        raise ValueError(f"Unknown scatter_seed_worker name: {scatter_seed_worker!r}")
    if 0 in candidate_workers:
        return 0
    return min(candidate_workers) if candidate_workers else 0


def _free_worker_shards_best_effort(cluster: Any, by_worker: Mapping[int, list[int]]) -> None:
    """Best-effort ``FREE`` RPC cleanup for temporary scatter shards.

    Args:
        cluster: Active cluster client.
        by_worker: Mapping from worker index to temporary shard IDs.
    """
    n_workers = len(cluster.workers)
    items = [
        (w_idx, {"cmd": RpcCommand.FREE, "shard_ids": sids}, b"")
        for w_idx, sids in by_worker.items()
        if sids and 0 <= w_idx < n_workers
    ]
    if not items:
        return
    try:
        cluster.call_rpc(items, op_name="densor::load_scatter_free")
    except Exception:
        pass


def _compute_desc_nbytes(desc: Mapping[str, Any]) -> int:
    """Compute contiguous output byte size for a shard descriptor.

    Args:
        desc: Shard descriptor dictionary containing ``shape`` and ``dtype``.

    Returns:
        Byte count of the shard tensor.
    """
    dtype = name_to_dtype(str(desc["dtype"]))
    shape = [int(d) for d in desc["shape"]]
    return _compute_nbytes(shape, dtype)


def _scatter_donor_file_p2p(
    cluster: Any,
    controller: Any,
    donor_w: int,
    donor_path: str,
    items_for_file: list[tuple[int, dict[str, Any]]],
    tier2_sids: dict[int, list[int]],
    *,
    batch_bytes: int,
) -> None:
    """Scatter missing shard slices from a donor worker that has the file locally.

    The controller sends zero tensor payload bytes: the donor worker reads missing
    slices from local disk into temporary shards and streams them via P2P
    ``SEND_SHARD`` / ``RECV_SHARD`` jobs in bounded parallel waves.

    Args:
        cluster: Active cluster client.
        controller: Active ``ControllerP2P`` instance.
        donor_w: Worker index owning the local file.
        donor_path: Worker-local path on ``donor_w``.
        items_for_file: Missing ``(dst_worker_idx, desc)`` pairs for this file.
        tier2_sids: Mapping accumulating Tier-2 shard IDs per worker for optional prefetch.
        batch_bytes: Maximum staged byte volume per wave.
    """
    owner_pid = os.getpid()
    chunk_bytes = int(getattr(controller, "chunk_bytes", 4 * 1024 * 1024))
    waves: list[list[tuple[int, dict[str, Any]]]] = []
    cur_wave: list[tuple[int, dict[str, Any]]] = []
    cur_bytes = 0
    for item in items_for_file:
        nbytes = _compute_desc_nbytes(item[1])
        if cur_wave and (cur_bytes + nbytes > batch_bytes or len(cur_wave) * 2 >= _SCATTER_MAX_JOBS):
            waves.append(cur_wave)
            cur_wave = []
            cur_bytes = 0
        cur_wave.append(item)
        cur_bytes += nbytes
    if cur_wave:
        waves.append(cur_wave)

    for wave in waves:
        temp_sids: list[int] = []
        donor_descs: list[dict[str, Any]] = []
        wave_meta: list[tuple[int, dict[str, Any], int, int, int]] = []
        for dst_w, desc in wave:
            temp_sid = next(RUNTIME._shard_counter)
            temp_sids.append(temp_sid)
            dtype = name_to_dtype(str(desc["dtype"]))
            shape = [int(d) for d in desc["shape"]]
            numel = 1
            for d in shape:
                numel *= d
            itemsize = torch.empty((), dtype=dtype).element_size()
            chunk_elems = max(1, chunk_bytes // max(1, itemsize))
            donor_desc: dict[str, Any] = {
                "shard_id": temp_sid,
                "path": donor_path,
                "name": str(desc["name"]),
                "start": int(desc.get("start", 0)),
                "end": int(desc.get("end", 0)),
                "shape": shape,
                "dtype": str(desc["dtype"]),
                "storage_id": desc.get("storage_id"),
                "session_id": desc.get("session_id", RUNTIME.session_id),
                "owner_pid": desc.get("owner_pid", owner_pid),
            }
            if "tier" in desc:
                donor_desc["tier"] = desc["tier"]
            donor_descs.append(donor_desc)
            wave_meta.append((dst_w, desc, temp_sid, numel, chunk_elems))

        try:
            cluster.call_rpc(
                [(donor_w, {"cmd": RpcCommand.LOAD_SHARDS, "shards": donor_descs}, b"")],
                op_name="densor::load_safetensors_donor",
            )
            jobs: list[tuple[int, dict[str, Any]]] = []
            recv_job_targets: list[tuple[int, int, int]] = []
            for dst_w, desc, temp_sid, numel, chunk_elems in wave_meta:
                dst_sid = int(desc["shard_id"])
                storage_id = int(desc["storage_id"])
                common_meta: dict[str, Any] = {
                    "storage_id": storage_id,
                    "session_id": desc.get("session_id", RUNTIME.session_id),
                    "owner_pid": desc.get("owner_pid", owner_pid),
                    "start": int(desc.get("start", 0)),
                    "end": int(desc.get("end", 0)),
                }
                if "tier" in desc:
                    common_meta["tier"] = desc["tier"]
                job_id = controller.new_job_id("scatter")
                if dst_w == donor_w:
                    jobs.append(
                        (
                            donor_w,
                            {
                                **common_meta,
                                "cmd": RpcCommand.SEND_SHARD,
                                "job_id": job_id,
                                "peer_id": None,
                                "src_id": temp_sid,
                                "src_view": None,
                                "src_elem_start": 0,
                                "out_id": dst_sid,
                                "out_view": None,
                                "dest_elem_start": 0,
                                "elem_count": numel,
                                "chunk_elems": chunk_elems,
                                "dtype": str(desc["dtype"]),
                                "out_dtype": str(desc["dtype"]),
                                "out_shape": [int(d) for d in desc["shape"]],
                            },
                        )
                    )
                    recv_job_targets.append((len(jobs) - 1, dst_w, dst_sid))
                else:
                    jobs.append(
                        (
                            donor_w,
                            {
                                **common_meta,
                                "cmd": RpcCommand.SEND_SHARD,
                                "job_id": job_id,
                                "peer_id": dst_w,
                                "src_id": temp_sid,
                                "src_view": None,
                                "src_elem_start": 0,
                                "elem_count": numel,
                                "chunk_elems": chunk_elems,
                                "dtype": str(desc["dtype"]),
                            },
                        )
                    )
                    jobs.append(
                        (
                            dst_w,
                            {
                                **common_meta,
                                "cmd": RpcCommand.RECV_SHARD,
                                "job_id": job_id,
                                "peer_id": donor_w,
                                "out_id": dst_sid,
                                "out_view": None,
                                "dest_elem_start": 0,
                                "elem_count": numel,
                                "chunk_elems": chunk_elems,
                                "dtype": str(desc["dtype"]),
                                "out_dtype": str(desc["dtype"]),
                                "out_shape": [int(d) for d in desc["shape"]],
                            },
                        )
                    )
                    recv_job_targets.append((len(jobs) - 1, dst_w, dst_sid))

            results = RUNTIME._p2p_safe_dispatch(jobs, ignore_pause=True)
            for job_idx, dst_w, dst_sid in recv_job_targets:
                res = results[job_idx]
                desc = next(d for w_i, d in wave if w_i == dst_w and int(d["shard_id"]) == dst_sid)
                res_tier = MemoryTier(str(res.get("tier", MemoryTier.TIER0)))
                _update_shard_tier(int(desc["storage_id"]), dst_sid, res_tier)
                if res_tier == MemoryTier.TIER2:
                    tier2_sids.setdefault(dst_w, []).append(dst_sid)
        finally:
            _free_worker_shards_best_effort(cluster, {donor_w: temp_sids})


def _scatter_seed_file_p2p(
    cluster: Any,
    controller: Any,
    resolved_path: Path,
    seed_w: int,
    items_for_file: list[tuple[int, dict[str, Any]]],
    tier2_sids: dict[int, list[int]],
    *,
    batch_bytes: int,
) -> None:
    """Upload bounded tensor staging batches to one seed worker and scatter via P2P.

    Args:
        cluster: Active cluster client.
        controller: Active ``ControllerP2P`` instance.
        resolved_path: Local safetensors file path on the controller.
        seed_w: Selected seed worker index.
        items_for_file: Missing ``(dst_worker_idx, desc)`` pairs for this file.
        tier2_sids: Mapping accumulating Tier-2 shard IDs per worker for optional prefetch.
        batch_bytes: Maximum staged tensor byte volume per ``PUT`` wave.
    """
    owner_pid = os.getpid()
    chunk_bytes = int(getattr(controller, "chunk_bytes", 4 * 1024 * 1024))
    by_tensor: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for item in items_for_file:
        by_tensor.setdefault(str(item[1]["name"]), []).append(item)

    with safe_open(str(resolved_path), framework="pt", device=str(Backend.CPU)) as fh:
        for tensor_name, t_items in by_tensor.items():
            t_items.sort(key=lambda pair: (int(pair[1].get("start", 0)), int(pair[1].get("end", 0))))
            first_shape = tuple(int(d) for d in t_items[0][1]["shape"])

            # Single slice owned only by the seed worker: direct PUT to final destination shard.
            if len(t_items) == 1 and t_items[0][0] == seed_w:
                w_idx, desc = t_items[0]
                sid = int(desc["shard_id"])
                shape = tuple(int(d) for d in desc["shape"])
                start = int(desc.get("start", 0))
                end = int(desc.get("end", 0))
                target_dtype = name_to_dtype(str(desc["dtype"]))
                src_slice = fh.get_tensor(tensor_name) if len(shape) == 0 else fh.get_slice(tensor_name)[start:end]
                if src_slice.dtype != target_dtype:
                    src_slice = src_slice.to(dtype=target_dtype)
                raw = pack_tensor(src_slice)
                del src_slice
                put_req: dict[str, Any] = {
                    "cmd": RpcCommand.PUT,
                    "shard_id": sid,
                    "shape": list(shape),
                    "dtype": desc["dtype"],
                    "storage_id": desc["storage_id"],
                    "session_id": desc.get("session_id", RUNTIME.session_id),
                    "owner_pid": desc.get("owner_pid", owner_pid),
                }
                if "tier" in desc:
                    put_req["tier"] = desc["tier"]
                resps = cluster.call_rpc([(seed_w, put_req, raw)], op_name="densor::load_safetensors_seed_put")
                del raw
                resp = resps[0][0]
                res_tier = MemoryTier(str(resp.get("tier", MemoryTier.TIER0)))
                _update_shard_tier(int(desc["storage_id"]), sid, res_tier)
                if res_tier == MemoryTier.TIER2:
                    tier2_sids.setdefault(w_idx, []).append(sid)
                continue

            # Group contiguous row slices into bounded staging waves on seed_w.
            waves: list[list[tuple[int, dict[str, Any]]]] = []
            cur_wave: list[tuple[int, dict[str, Any]]] = []
            cur_bytes = 0
            for pair in t_items:
                nbytes = _compute_desc_nbytes(pair[1])
                contiguous = (
                    not cur_wave
                    or (
                        len(first_shape) > 0
                        and int(pair[1].get("start", 0)) == int(cur_wave[-1][1].get("end", 0))
                    )
                )
                est_jobs = len(cur_wave) * 2
                if cur_wave and (
                    not contiguous
                    or cur_bytes + nbytes > batch_bytes
                    or est_jobs >= _SCATTER_MAX_JOBS
                ):
                    waves.append(cur_wave)
                    cur_wave = []
                    cur_bytes = 0
                cur_wave.append(pair)
                cur_bytes += nbytes
            if cur_wave:
                waves.append(cur_wave)

            for wave in waves:
                wave_dtype_name = str(wave[0][1]["dtype"])
                target_dtype = name_to_dtype(wave_dtype_name)
                if len(first_shape) == 0:
                    stage_tensor = fh.get_tensor(tensor_name)
                    if stage_tensor.dtype != target_dtype:
                        stage_tensor = stage_tensor.to(dtype=target_dtype)
                    stage_shape = tuple(int(d) for d in stage_tensor.shape)
                    row_elems = 1
                    wave_start = 0
                else:
                    wave_start = int(wave[0][1].get("start", 0))
                    wave_end = int(wave[-1][1].get("end", 0))
                    stage_tensor = fh.get_slice(tensor_name)[wave_start:wave_end]
                    if stage_tensor.dtype != target_dtype:
                        stage_tensor = stage_tensor.to(dtype=target_dtype)
                    stage_shape = tuple(int(d) for d in stage_tensor.shape)
                    row_elems = 1
                    for d in stage_shape[1:]:
                        row_elems *= d
                itemsize = torch.empty((), dtype=target_dtype).element_size()
                chunk_elems = max(1, chunk_bytes // max(1, itemsize))
                stage_sid = next(RUNTIME._shard_counter)
                raw = pack_tensor(stage_tensor)
                del stage_tensor
                stage_req: dict[str, Any] = {
                    "cmd": RpcCommand.PUT,
                    "shard_id": stage_sid,
                    "shape": list(stage_shape),
                    "dtype": wave_dtype_name,
                    "storage_id": wave[0][1].get("storage_id"),
                    "session_id": wave[0][1].get("session_id", RUNTIME.session_id),
                    "owner_pid": wave[0][1].get("owner_pid", owner_pid),
                }
                if "tier" in wave[0][1]:
                    stage_req["tier"] = wave[0][1]["tier"]
                try:
                    cluster.call_rpc([(seed_w, stage_req, raw)], op_name="densor::load_safetensors_seed_put")
                    del raw
                    jobs: list[tuple[int, dict[str, Any]]] = []
                    recv_job_targets: list[tuple[int, int, int, int]] = []
                    for dst_w, desc in wave:
                        dst_sid = int(desc["shard_id"])
                        storage_id = int(desc["storage_id"])
                        if len(first_shape) == 0:
                            src_elem_start = 0
                            elem_count = 1
                        else:
                            d_start = int(desc.get("start", 0))
                            d_end = int(desc.get("end", 0))
                            src_elem_start = (d_start - wave_start) * row_elems
                            elem_count = (d_end - d_start) * row_elems
                        common_meta: dict[str, Any] = {
                            "storage_id": storage_id,
                            "session_id": desc.get("session_id", RUNTIME.session_id),
                            "owner_pid": desc.get("owner_pid", owner_pid),
                            "start": int(desc.get("start", 0)),
                            "end": int(desc.get("end", 0)),
                        }
                        if "tier" in desc:
                            common_meta["tier"] = desc["tier"]
                        job_id = controller.new_job_id("scatter")
                        if dst_w == seed_w:
                            jobs.append(
                                (
                                    seed_w,
                                    {
                                        **common_meta,
                                        "cmd": RpcCommand.SEND_SHARD,
                                        "job_id": job_id,
                                        "peer_id": None,
                                        "src_id": stage_sid,
                                        "src_view": None,
                                        "src_elem_start": src_elem_start,
                                        "out_id": dst_sid,
                                        "out_view": None,
                                        "dest_elem_start": 0,
                                        "elem_count": elem_count,
                                        "chunk_elems": chunk_elems,
                                        "dtype": str(desc["dtype"]),
                                        "out_dtype": str(desc["dtype"]),
                                        "out_shape": [int(d) for d in desc["shape"]],
                                    },
                                )
                            )
                            recv_job_targets.append((len(jobs) - 1, dst_w, dst_sid, storage_id))
                        else:
                            jobs.append(
                                (
                                    seed_w,
                                    {
                                        **common_meta,
                                        "cmd": RpcCommand.SEND_SHARD,
                                        "job_id": job_id,
                                        "peer_id": dst_w,
                                        "src_id": stage_sid,
                                        "src_view": None,
                                        "src_elem_start": src_elem_start,
                                        "elem_count": elem_count,
                                        "chunk_elems": chunk_elems,
                                        "dtype": str(desc["dtype"]),
                                    },
                                )
                            )
                            jobs.append(
                                (
                                    dst_w,
                                    {
                                        **common_meta,
                                        "cmd": RpcCommand.RECV_SHARD,
                                        "job_id": job_id,
                                        "peer_id": seed_w,
                                        "out_id": dst_sid,
                                        "out_view": None,
                                        "dest_elem_start": 0,
                                        "elem_count": elem_count,
                                        "chunk_elems": chunk_elems,
                                        "dtype": str(desc["dtype"]),
                                        "out_dtype": str(desc["dtype"]),
                                        "out_shape": [int(d) for d in desc["shape"]],
                                    },
                                )
                            )
                            recv_job_targets.append((len(jobs) - 1, dst_w, dst_sid, storage_id))
                    results = RUNTIME._p2p_safe_dispatch(jobs, ignore_pause=True)
                    for job_idx, dst_w, dst_sid, storage_id in recv_job_targets:
                        res = results[job_idx]
                        res_tier = MemoryTier(str(res.get("tier", MemoryTier.TIER0)))
                        _update_shard_tier(storage_id, dst_sid, res_tier)
                        if res_tier == MemoryTier.TIER2:
                            tier2_sids.setdefault(dst_w, []).append(dst_sid)
                finally:
                    _free_worker_shards_best_effort(cluster, {seed_w: [stage_sid]})


def _scatter_missing_shards_p2p(
    cluster: Any,
    missing_shards: list[tuple[int, dict[str, Any], Path]],
    file_donors: Mapping[Path, tuple[int, str]],
    tier2_sids: dict[int, list[int]],
    *,
    scatter_mode: SafetensorsScatterMode,
    scatter_seed_worker: int | str | None,
) -> None:
    """Distribute missing local checkpoint slices using donor-worker or seed-worker P2P scatter.

    Args:
        cluster: Active cluster client.
        missing_shards: List of ``(worker_idx, descriptor, controller_local_path)``.
        file_donors: Mapping from resolved controller file path to ``(donor_worker_idx, donor_path)``.
        tier2_sids: Mapping accumulating Tier-2 shard IDs per worker for optional prefetch.
        scatter_mode: Resolved :class:`SafetensorsScatterMode` (``P2P`` or ``AUTO``).
        scatter_seed_worker: Optional explicit seed worker index or name for controller-only files.

    Raises:
        RuntimeError: If ``scatter_mode == P2P`` and P2P is unavailable or fewer than 2 workers exist.
    """
    controller = RUNTIME._p2p_ready()
    if controller is None or len(cluster.workers) < 2:
        raise RuntimeError("P2P scatter requires an active P2P mesh with at least 2 workers")
    batch_bytes = _resolve_scatter_batch_bytes()
    by_path: dict[Path, list[tuple[int, dict[str, Any]]]] = {}
    for w_idx, desc, local_path in missing_shards:
        by_path.setdefault(local_path.resolve(), []).append((w_idx, desc))

    single_worker_fallback: list[tuple[int, dict[str, Any], Path]] = []
    for resolved_path, items_for_file in by_path.items():
        donor = file_donors.get(resolved_path)
        if donor is not None:
            donor_w, donor_path = donor
            _scatter_donor_file_p2p(
                cluster,
                controller,
                donor_w,
                donor_path,
                items_for_file,
                tier2_sids,
                batch_bytes=batch_bytes,
            )
            continue

        distinct_workers = {w_idx for w_idx, _ in items_for_file}
        if scatter_mode == SafetensorsScatterMode.AUTO and len(distinct_workers) <= 1:
            for w_idx, desc in items_for_file:
                single_worker_fallback.append((w_idx, desc, resolved_path))
            continue

        seed_w = _resolve_scatter_seed_worker(cluster, scatter_seed_worker, distinct_workers)
        _scatter_seed_file_p2p(
            cluster,
            controller,
            resolved_path,
            seed_w,
            items_for_file,
            tier2_sids,
            batch_bytes=batch_bytes,
        )

    if single_worker_fallback:
        _stream_missing_shards(cluster, single_worker_fallback, tier2_sids)


def _split_load_chunks(
    entries: list[tuple[int, dict[str, Any], Path | None]], max_items: int, max_bytes: int
) -> list[list[tuple[int, dict[str, Any], Path | None]]]:
    """Split the shards of one worker into requests of a limited size.

    Args:
        entries: ``(shard_id, descriptor, controller_local_path)`` of each shard.
        max_items: Maximum number of shards in a request.
        max_bytes: Maximum bytes that a request reads or stores. A larger shard gets its own request.

    Returns:
        Chunks in the order of ``entries``.
    """
    chunks: list[list[tuple[int, dict[str, Any], Path | None]]] = []
    size = 0
    for entry in entries:
        nbytes = max(_compute_desc_nbytes(entry[1]), int(entry[1].get("read_bytes", 0)))
        if not chunks or len(chunks[-1]) >= max_items or size + nbytes > max_bytes:
            chunks.append([])
            size = 0
        chunks[-1].append(entry)
        size += nbytes
    return chunks


def _dispatch_load_chunks(
    cluster: Any,
    pending: list[tuple[int, int, dict[str, Any], Path | None]],
    chunk_size: int,
    tier2_sids: dict[int, list[int]],
    *,
    scatter: SafetensorsScatterMode = SafetensorsScatterMode.AUTO,
    scatter_seed_worker: int | str | None = None,
) -> None:
    """Dispatch queued shard load descriptors in bounded per-worker RPC chunks.

    Args:
        cluster: Active cluster client.
        pending: List of ``(worker_idx, shard_id, descriptor, controller_local_path_or_none)``.
        chunk_size: Maximum shard descriptors per ``LOAD_SHARDS`` RPC.
        tier2_sids: Mapping accumulating Tier-2 shard IDs per worker for optional prefetch.
        scatter: Fallback strategy for local shards missing on remote workers.
        scatter_seed_worker: Optional explicit seed worker for controller-only P2P scatter.

    Raises:
        RuntimeError: If a worker returns an unexpected ``LOAD_SHARDS`` result count,
            or if ``scatter=P2P`` is requested without an active multi-worker P2P mesh.
    """
    by_worker: dict[int, list[tuple[int, dict[str, Any], Path | None]]] = {}
    for w_idx, sid, desc, local_path in pending:
        by_worker.setdefault(w_idx, []).append((sid, desc, local_path))
    chunks_by_worker = {
        w_idx: _split_load_chunks(entries, max(1, int(chunk_size)), _LOAD_CHUNK_BYTES)
        for w_idx, entries in by_worker.items()
    }
    rounds = max((len(chunks) for chunks in chunks_by_worker.values()), default=0)
    missing_shards: list[tuple[int, dict[str, Any], Path]] = []
    file_donors: dict[Path, tuple[int, str]] = {}

    for number in range(rounds):
        items: list[tuple[int, dict[str, Any], bytes]] = []
        chunk_entries: dict[int, list[tuple[int, dict[str, Any], Path | None]]] = {}
        for w_idx, chunks in chunks_by_worker.items():
            if number >= len(chunks):
                continue
            sub = chunks[number]
            chunk_entries[w_idx] = sub
            # A worker without the file can download the whole file from the HuggingFace Hub first.
            downloads = {path for _, d, path in sub if path is not None and d.get("hf_repo_id") and not d.get("http_url") and not d.get("hf_local_files_only")}
            req = {
                "cmd": RpcCommand.LOAD_SHARDS,
                "shards": [d for _, d, _ in sub],
                "read_bytes": sum(int(d.get("read_bytes", 0)) for _, d, _ in sub) + sum(p.stat().st_size for p in downloads),
            }
            items.append((w_idx, req, b""))
        try:
            responses: list[tuple[dict[str, Any], bytes]] = cluster.call_rpc(
                items, op_name="densor::load_safetensors"
            )
        except Exception as exc:
            err_msg = str(exc)
            if "FileNotFoundError" not in err_msg and "No such file" not in err_msg:
                raise
            # Fall back per-worker so workers with missing files scatter/stream while others succeed.
            responses = []
            for item in items:
                w_idx_single = item[0]
                try:
                    responses.extend(cluster.call_rpc([item], op_name="densor::load_safetensors"))
                except Exception as w_exc:
                    w_msg = str(w_exc)
                    if "FileNotFoundError" in w_msg or "No such file" in w_msg:
                        synthetic: list[dict[str, Any]] = [
                            {"shard_id": sid, "missing_file": True, "path": desc["path"]}
                            for sid, desc, _ in chunk_entries[w_idx_single]
                        ]
                        responses.append(({"ok": True, "results": synthetic}, b""))
                    else:
                        raise

        for (w_idx, req, _), (resp, _payload) in zip(items, responses, strict=True):
            results = resp.get("results", [])
            if len(results) != len(req["shards"]):
                raise RuntimeError("LOAD_SHARDS response count mismatch")
            for (_, desc, local_path), res in zip(chunk_entries[w_idx], results, strict=True):
                sid = int(res["shard_id"])
                if res.get("missing_file"):
                    if local_path is None:
                        raise FileNotFoundError(
                            f"Remote safetensors shard {sid} has no local fallback path: {desc.get('path')!r}"
                        )
                    missing_shards.append((w_idx, desc, local_path))
                    continue
                if local_path is not None and desc.get("path"):
                    file_donors.setdefault(local_path.resolve(), (w_idx, str(desc["path"])))
                res_tier = MemoryTier(str(res["tier"]))
                _update_shard_tier(int(desc["storage_id"]), sid, res_tier)
                if res_tier == MemoryTier.TIER2:
                    tier2_sids.setdefault(w_idx, []).append(sid)

    if not missing_shards:
        return
    if scatter == SafetensorsScatterMode.CONTROLLER:
        _stream_missing_shards(cluster, missing_shards, tier2_sids)
        return
    if scatter == SafetensorsScatterMode.P2P:
        _scatter_missing_shards_p2p(
            cluster,
            missing_shards,
            file_donors,
            tier2_sids,
            scatter_mode=SafetensorsScatterMode.P2P,
            scatter_seed_worker=scatter_seed_worker,
        )
        return
    # AUTO mode: prefer P2P scatter when mesh is ready with >= 2 workers; fall back cleanly on failure.
    if RUNTIME._p2p_ready() is not None and len(cluster.workers) >= 2:
        try:
            _scatter_missing_shards_p2p(
                cluster,
                missing_shards,
                file_donors,
                tier2_sids,
                scatter_mode=SafetensorsScatterMode.AUTO,
                scatter_seed_worker=scatter_seed_worker,
            )
            return
        except Exception as exc:
            RUNTIME._p2p_fallback_count += 1
            logger.warning(
                "P2P safetensors scatter failed (%s); falling back to controller PUT streaming",
                exc,
            )
    _stream_missing_shards(cluster, missing_shards, tier2_sids)


def load_safetensors(
    source: str | Path | os.PathLike[str] | Sequence[str | Path | os.PathLike[str]],
    *,
    device: str | torch.device = f"{Backend.DENSOR}:0",
    dtype: torch.dtype | str | None = None,
    tier: str | MemoryTier | None = None,
    prefetch: bool = False,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
    subfolder: str = "",
    variant: str | None = None,
    chunk_size: int = 512,
    keys: Collection[str] | None = None,
    keep_dtype_patterns: Collection[str] | None = None,
    key_worker_map: Mapping[str, int | str] | None = None,
    worker_path_map: Mapping[int | str, str | tuple[str, str]] | None = None,
    http_range: bool = True,
    http_headers: Mapping[str, str] | None = None,
    scatter: SafetensorsScatterMode | str = SafetensorsScatterMode.AUTO,
    scatter_seed_worker: int | str | None = None,
) -> dict[str, torch.Tensor]:
    """Load ``safetensors`` weights directly from worker-local files or HTTP Range into shards.

    The controller reads only each file's JSON header (locally or via HTTP Range) and
    dispatches byte-range descriptors to workers. For remote HTTP, S3, and HuggingFace
    sources, each worker fetches only its assigned dim-0 row slice. When a remote worker
    lacks access to a local-only file, ``scatter`` controls whether slices fan out via
    direct P2P (donor-worker or seed-worker scatter) or single-slice controller ``PUT``.

    Args:
        source: Local safetensors file, directory, index JSON, HTTP/HTTPS URL, ``s3://`` URI,
            sequence of sources, or HF repo id.
        device: Target device string or ``torch.device`` (must be a ``densor`` device).
        dtype: Optional target dtype conversion for floating-point (non-FP8) tensors.
        tier: Optional target memory tier (``"tier0"``, ``"tier1"``, ``"tier2"``, or ``"auto"``).
        prefetch: Schedule Tier-2 shards for asynchronous read-ahead into Tier-1 when ``True``.
        revision: Optional HuggingFace revision.
        cache_dir: Optional HuggingFace cache directory.
        local_files_only: Restrict HuggingFace resolution to cached files.
        token: Optional HuggingFace auth token.
        subfolder: Optional checkpoint subfolder inside a local directory, S3 prefix, or HF repo.
        variant: Optional HuggingFace checkpoint variant name.
        chunk_size: Maximum shard descriptors per ``LOAD_SHARDS`` RPC.
        keys: Optional collection of tensor names to load; all other tensors are skipped.
        keep_dtype_patterns: Optional tensor-name substrings (or exact names) excluded from
            ``dtype`` conversion so matched tensors retain their checkpoint dtype.
        key_worker_map: Optional mapping from checkpoint tensor name to a worker index or
            worker name, pinning that tensor as a single unsharded tensor on that worker.
        worker_path_map: Optional per-worker path or prefix remapping table keyed by worker
            index or worker name (values may be ``dst_path`` or ``(src_prefix, dst_prefix)``).
        http_range: Enable HTTP Range header parsing and worker byte-range reads for
            HTTP, S3, and HuggingFace sources.
        http_headers: Optional extra HTTP headers forwarded for remote HTTP Range requests.
        scatter: Fallback strategy when workers lack local shard files (``"auto"``, ``"p2p"``,
            or ``"controller"``).
        scatter_seed_worker: Optional seed worker index or name for controller-only P2P scatter.

    Returns:
        Ordered dictionary mapping tensor names to newly provisioned ``densor`` tensors.

    Raises:
        ValueError: If ``device`` is not a densor device, ``tier``/``scatter`` is invalid,
            or headers are malformed.
    """
    try:
        dev_obj = torch.device(device)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"load_safetensors targets densor devices only, got {device!r}") from exc
    if dev_obj.type != Backend.DENSOR:
        raise ValueError(f"load_safetensors targets densor devices only, got {device!r}")
    tier_req: MemoryTier | None = None
    if tier is not None and str(tier).lower() != Backend.AUTO:
        tier_req = MemoryTier(str(tier).lower())
    scatter_mode = SafetensorsScatterMode(str(scatter).lower())
    target_dtype = normalize_dtype(dtype) if dtype is not None else None
    key_filter = set(keys) if keys is not None else None
    keep_patterns = [str(p) for p in keep_dtype_patterns if p] if keep_dtype_patterns is not None else []
    file_entries = _resolve_safetensors_entries(
        source,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
        subfolder=subfolder,
        variant=variant,
        http_range=http_range,
        http_headers=http_headers,
    )
    cluster = RUNTIME._get_cluster()
    if cluster is None:
        cluster = RUNTIME.connect()
    n_workers = len(cluster.workers)
    owner_pid = os.getpid()
    loaded: dict[str, torch.Tensor] = {}
    seen_names: set[str] = set()
    created_shards: list[tuple[int, int]] = []
    created_storage_workers: dict[int, set[int]] = {}
    tier2_sids: dict[int, list[int]] = {}
    header_http_client: HttpRangeClient | None = None

    try:
        for file_entry in file_entries:
            if file_entry.path is not None:
                _, infos = parse_safetensors_header(file_entry.path)
            else:
                if file_entry.url is None:
                    raise ValueError(f"Safetensors entry lacks both local path and URL: {file_entry.display_path}")
                if header_http_client is None:
                    header_http_client = HttpRangeClient()
                _, infos, _ = parse_safetensors_header_http(
                    file_entry.url,
                    headers=file_entry.http_headers,
                    client=header_http_client,
                )
            pending: list[tuple[int, int, dict[str, Any], Path | None]] = []
            for info in infos:
                if info.name in seen_names:
                    raise ValueError(f"Duplicate tensor name {info.name!r} across safetensors shards")
                seen_names.add(info.name)
                if key_filter is not None and info.name not in key_filter:
                    continue
                src_dtype = name_to_dtype(info.dtype_name)
                elem_size = torch.empty((), dtype=src_dtype).element_size()
                keep_src_dtype = bool(keep_patterns) and any(pat in info.name for pat in keep_patterns)
                if (
                    target_dtype is not None
                    and not keep_src_dtype
                    and src_dtype.is_floating_point
                    and (src_dtype not in FP8_DTYPES or target_dtype in FP8_DTYPES)
                ):
                    final_dtype = target_dtype
                else:
                    final_dtype = src_dtype
                final_wire = dtype_to_name(final_dtype)
                shape = info.shape
                row_elems = 1
                if len(shape) >= 1:
                    for d in shape[1:]:
                        row_elems *= int(d)
                if key_worker_map is not None and info.name in key_worker_map:
                    pinned_idx = resolve_worker_index(key_worker_map[info.name], cluster)
                    pinned_name = (
                        cluster.workers[pinned_idx].name if 0 <= pinned_idx < n_workers else f"worker-{pinned_idx}"
                    )
                    shards = RUNTIME._plan_shards(shape, worker_idx=pinned_idx)
                    tensor = RUNTIME._wrap_shards(shape, final_dtype, shards, placement=f"Worker({pinned_name})")
                else:
                    shards = RUNTIME._plan_shards(shape)
                    tensor = RUNTIME._wrap_shards(shape, final_dtype, shards)
                entry = RUNTIME._get_entry(tensor)
                worker_set = created_storage_workers.setdefault(entry.storage_id, set())
                for sh in shards:
                    created_shards.append((sh.worker_idx, sh.shard_id))
                    worker_set.add(sh.worker_idx)
                    local_shape = (
                        (sh.end - sh.start,) + shape[1:]
                        if len(shape) >= 1 and shape[0] > 0
                        else tuple(shape)
                    )
                    w_name = cluster.workers[sh.worker_idx].name if 0 <= sh.worker_idx < n_workers else ""
                    worker_path = _map_worker_path(file_entry, sh.worker_idx, w_name, worker_path_map)
                    desc: dict[str, Any] = {
                        "shard_id": sh.shard_id,
                        "path": worker_path,
                        "name": info.name,
                        "start": int(sh.start),
                        "end": int(sh.end),
                        "shape": [int(d) for d in local_shape],
                        "dtype": final_wire,
                        "read_bytes": math.prod(local_shape) * elem_size,
                        "storage_id": entry.storage_id,
                        "session_id": RUNTIME.session_id,
                        "owner_pid": owner_pid,
                    }
                    if file_entry.url is not None and http_range:
                        if len(shape) == 0:
                            b_start = int(info.data_offset)
                            b_end = b_start + elem_size
                        else:
                            b_start = int(info.data_offset) + int(sh.start) * row_elems * elem_size
                            b_end = int(info.data_offset) + int(sh.end) * row_elems * elem_size
                        desc["http_url"] = file_entry.url
                        desc["byte_start"] = b_start
                        desc["byte_end"] = b_end
                        desc["src_dtype"] = info.dtype_name
                        if file_entry.http_headers:
                            desc["http_headers"] = dict(file_entry.http_headers)
                    if file_entry.hf_repo_id is not None and file_entry.hf_filename is not None:
                        desc["hf_repo_id"] = file_entry.hf_repo_id
                        desc["hf_filename"] = file_entry.hf_filename
                        desc["hf_local_files_only"] = file_entry.hf_local_files_only
                        if file_entry.hf_revision is not None:
                            desc["hf_revision"] = file_entry.hf_revision
                    if tier_req is not None:
                        desc["tier"] = tier_req
                    pending.append((sh.worker_idx, sh.shard_id, desc, file_entry.path))
                loaded[info.name] = tensor
            if pending:
                _dispatch_load_chunks(
                    cluster,
                    pending,
                    chunk_size,
                    tier2_sids,
                    scatter=scatter_mode,
                    scatter_seed_worker=scatter_seed_worker,
                )
        if prefetch and tier2_sids:
            prefetch_items = [
                (w_idx, {"cmd": RpcCommand.PREFETCH, "shard_ids": sids}, b"")
                for w_idx, sids in tier2_sids.items()
                if 0 <= w_idx < n_workers
            ]
            if prefetch_items:
                cluster.call_rpc(prefetch_items, op_name="densor::prefetch_tier2")
    except Exception:
        # Best-effort cleanup of partially loaded worker shards.
        freed_workers: set[int] = set()
        if created_shards:
            by_worker_free: dict[int, list[int]] = {}
            for w_idx, sid in created_shards:
                by_worker_free.setdefault(w_idx, []).append(sid)
            for w_idx, sids in by_worker_free.items():
                if not (0 <= w_idx < n_workers):
                    continue
                try:
                    cluster.call_rpc(
                        [(w_idx, {"cmd": RpcCommand.FREE, "shard_ids": sids}, b"")],
                        op_name="densor::load_cleanup",
                    )
                    freed_workers.add(w_idx)
                except Exception:
                    pass
        with RUNTIME._lock:
            for storage_id, w_idxs in created_storage_workers.items():
                if w_idxs and w_idxs.issubset(freed_workers):
                    RUNTIME._storages.pop(storage_id, None)
        raise
    finally:
        if header_http_client is not None:
            header_http_client.close()
    return loaded


def prefetch_tensors(tensors: torch.Tensor | Sequence[torch.Tensor]) -> int:
    """Schedule Tier-2 worker shards backing the given densor tensors for Tier-1 read-ahead.

    Args:
        tensors: Single densor tensor or sequence of densor tensors.

    Returns:
        Number of shard IDs accepted into worker prefetch queues.
    """
    items_in: list[torch.Tensor] = [tensors] if isinstance(tensors, torch.Tensor) else list(tensors)
    if not items_in:
        return 0
    cluster = RUNTIME._get_cluster()
    if cluster is None:
        cluster = RUNTIME.connect()
    by_worker: dict[int, list[int]] = {}
    for t in items_in:
        if t.device.type != Backend.DENSOR:
            continue
        try:
            entry = RUNTIME._get_entry(t)
        except KeyError:
            continue
        for sh in entry.shards:
            by_worker.setdefault(sh.worker_idx, []).append(sh.shard_id)
    if not by_worker:
        return 0
    items = [
        (w_idx, {"cmd": RpcCommand.PREFETCH, "shard_ids": sids}, b"")
        for w_idx, sids in by_worker.items()
        if 0 <= w_idx < len(cluster.workers)
    ]
    responses = cluster.call_rpc(items, op_name="densor::prefetch")
    return sum(int(resp.get("queued", 0)) for resp, _ in responses)


def _parse_dtype_arg(value: Any) -> torch.dtype | None:
    """Normalize an optional ``dtype``/``torch_dtype`` keyword argument.

    Args:
        value: Optional torch dtype or dtype name string.

    Returns:
        Normalized dtype or ``None`` when unset.
    """
    if value is None or value == Backend.AUTO:
        return None
    return normalize_dtype(value)


def _validate_model_for_direct_load(model: torch.nn.Module) -> None:
    """Reject models declaring weight conversions that no mapping table of ``transformers`` explains.

    Args:
        model: Target model skeleton.

    Raises:
        ValueError: If ``_checkpoint_conversion_mapping`` or ``_weight_conversions`` is non-empty.
    """
    conversion_mapping = getattr(model, "_checkpoint_conversion_mapping", None)
    if conversion_mapping:
        raise ValueError(
            "densor direct device_map loading does not support models with non-empty "
            f"_checkpoint_conversion_mapping ({conversion_mapping!r})"
        )
    weight_conversions = getattr(model, "_weight_conversions", None)
    if weight_conversions:
        raise ValueError(
            "densor direct device_map loading does not support models with "
            f"_weight_conversions ({weight_conversions!r})"
        )


@dataclass
class _CheckpointPlan:
    """How the checkpoint tensors fill the model tensors.

    Attributes:
        direct: ``{checkpoint_key: model_key}`` of tensors that load without a change.
        conversions: Merges and splits that make model tensors from checkpoint tensors.
        unexpected: Checkpoint keys that the model does not use.
    """

    direct: dict[str, str] = field(default_factory=dict)
    conversions: list[TensorConversion] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)

    def targets_by_ckpt_key(self) -> dict[str, str]:
        """Return the model key of each used checkpoint key.

        Returns:
            ``{checkpoint_key: model_key}`` that includes the parts of conversions.
        """
        parts = {key: conv.target_key for conv in self.conversions for key in conv.ckpt_keys}
        return {**self.direct, **parts}


def _plan_checkpoint_key_alignment(
    model: torch.nn.Module,
    ckpt_names: CheckpointNames,
    *,
    skip_keys: Collection[str] = (),
    key_remaps: Mapping[str, str] | None = None,
) -> _CheckpointPlan:
    """Align checkpoint tensor names to ``model.state_dict()`` using ``base_model_prefix``.

    Args:
        model: Target model whose state dict defines expected parameter/buffer keys.
        ckpt_names: Checkpoint keys with the renames and conversions of ``transformers``.
        skip_keys: Checkpoint keys that are already loaded.
        key_remaps: Optional extra renaming map of the new names (for example
            bitsandbytes dotted ``weight.absmax`` keys).

    Returns:
        Direct tensors, conversions, and unexpected checkpoint keys.
    """
    model_keys = set(model.state_dict().keys())
    raw_prefix = str(getattr(model, "base_model_prefix", "") or "").strip(".")
    dot_prefix = f"{raw_prefix}." if raw_prefix else ""
    remaps = key_remaps or {}
    names = {key: remaps.get(name, name) for key, name in ckpt_names.names.items() if key not in skip_keys}
    model_has_prefix = bool(dot_prefix) and any(k.startswith(dot_prefix) for k in model_keys)
    ckpt_has_prefix = bool(dot_prefix) and any(k.startswith(dot_prefix) for k in names.values())

    plan = _CheckpointPlan()
    conversions: dict[str, TensorConversion] = {}
    used_model_keys: set[str] = set()

    def claim(raw_key: str, candidate: str) -> bool:
        """Use ``raw_key`` for the model tensor ``candidate`` when it is free.

        Args:
            raw_key: Checkpoint key.
            candidate: Possible model key.

        Returns:
            ``True`` when the plan now uses ``raw_key``.
        """
        match = ckpt_names.converters.get(raw_key)
        if candidate not in model_keys:
            return False
        if match is not None and candidate in conversions:
            conversions[candidate].parts.append(ConversionPart(raw_key, match[1]))
            return True
        if candidate in used_model_keys:
            return False
        used_model_keys.add(candidate)
        if match is None:
            plan.direct[raw_key] = candidate
        else:
            conversions[candidate] = TensorConversion(candidate, match[0], [ConversionPart(raw_key, match[1])])
        return True

    for raw_key, ckpt_key in names.items():
        if dot_prefix and ckpt_has_prefix and not model_has_prefix:
            candidate = ckpt_key[len(dot_prefix) :] if ckpt_key.startswith(dot_prefix) else ckpt_key
        elif dot_prefix and model_has_prefix and not ckpt_has_prefix:
            if ckpt_key in model_keys and f"{dot_prefix}{ckpt_key}" not in model_keys:
                candidate = ckpt_key
            else:
                candidate = f"{dot_prefix}{ckpt_key}"
        else:
            candidate = ckpt_key
        if not claim(raw_key, candidate):
            plan.unexpected.append(raw_key)
    if ckpt_names.transforms is not None:
        # transformers 5 decides about the prefix for each tensor, not for the whole checkpoint.
        plan.unexpected = [
            raw_key
            for raw_key in plan.unexpected
            if not any(claim(raw_key, variant) for variant in prefix_variants(names[raw_key], dot_prefix))
        ]
    plan.conversions = list(conversions.values())
    return plan


def _inspect_checkpoint_tensors(
    source: str | Path | os.PathLike[str] | Sequence[str | Path | os.PathLike[str]],
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
    subfolder: str = "",
    variant: str | None = None,
    http_range: bool = True,
    http_headers: Mapping[str, str] | None = None,
) -> tuple[list[_ResolvedSafetensorsFile], dict[str, SafetensorsTensorInfo]]:
    """Resolve checkpoint files or URLs and collect full tensor header metadata.

    Args:
        source: Local file(s), directory, index JSON, HTTP/S3 URL, or HuggingFace repo id.
        revision: Optional HuggingFace revision.
        cache_dir: Optional HuggingFace cache directory.
        local_files_only: Restrict HuggingFace resolution to cached files.
        token: Optional HuggingFace auth token.
        subfolder: Optional checkpoint subfolder.
        variant: Optional HuggingFace checkpoint variant name.
        http_range: Enable HTTP Range header inspection for remote checkpoints.
        http_headers: Optional extra HTTP request headers.

    Returns:
        Tuple of ``(resolved_entries, ordered_tensor_info_map)``.

    Raises:
        ValueError: If duplicate tensor names appear across checkpoint shards.
    """
    entries = _resolve_safetensors_entries(
        source,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
        subfolder=subfolder,
        variant=variant,
        http_range=http_range,
        http_headers=http_headers,
    )
    info_map: dict[str, SafetensorsTensorInfo] = {}
    http_client: HttpRangeClient | None = None
    try:
        for entry in entries:
            if entry.path is not None:
                _, infos = parse_safetensors_header(entry.path)
            else:
                if entry.url is None:
                    raise ValueError(f"Safetensors entry lacks both local path and URL: {entry.display_path}")
                if http_client is None:
                    http_client = HttpRangeClient()
                _, infos, _ = parse_safetensors_header_http(
                    entry.url,
                    headers=entry.http_headers,
                    client=http_client,
                )
            for info in infos:
                if info.name in info_map:
                    raise ValueError(f"Duplicate tensor name {info.name!r} across safetensors shards")
                info_map[info.name] = info
    finally:
        if http_client is not None:
            http_client.close()
    return entries, info_map


def _inspect_checkpoint_keys(
    source: str | Path | os.PathLike[str] | Sequence[str | Path | os.PathLike[str]],
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
    subfolder: str = "",
    variant: str | None = None,
    http_range: bool = True,
    http_headers: Mapping[str, str] | None = None,
) -> tuple[list[_ResolvedSafetensorsFile], list[str]]:
    """Resolve checkpoint files or URLs and collect tensor names from headers only.

    Args:
        source: Local file(s), directory, index JSON, HTTP/S3 URL, or HuggingFace repo id.
        revision: Optional HuggingFace revision.
        cache_dir: Optional HuggingFace cache directory.
        local_files_only: Restrict HuggingFace resolution to cached files.
        token: Optional HuggingFace auth token.
        subfolder: Optional checkpoint subfolder.
        variant: Optional HuggingFace checkpoint variant name.
        http_range: Enable HTTP Range header inspection for remote checkpoints.
        http_headers: Optional extra HTTP request headers.

    Returns:
        Tuple of ``(resolved_entries, ordered_tensor_names)``.

    Raises:
        ValueError: If duplicate tensor names appear across checkpoint shards.
    """
    entries, info_map = _inspect_checkpoint_tensors(
        source,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
        subfolder=subfolder,
        variant=variant,
        http_range=http_range,
        http_headers=http_headers,
    )
    return entries, list(info_map.keys())


def _mark_hf_initialized(model: torch.nn.Module) -> None:
    """Mark loaded non-meta tensors and fully materialized modules as HF-initialized.

    Args:
        model: Target model whose parameters/buffers have been assigned.
    """
    for param in model.parameters():
        if param.device.type != Backend.META:
            try:
                setattr(param, "_is_hf_initialized", True)  # noqa: B010
            except Exception:
                pass
    for buffer in model.buffers():
        if buffer is not None and buffer.device.type != Backend.META:
            try:
                setattr(buffer, "_is_hf_initialized", True)  # noqa: B010
            except Exception:
                pass
    for module in model.modules():
        direct_tensors = [p for p in module._parameters.values() if p is not None] + [
            b for b in module._buffers.values() if b is not None
        ]
        if direct_tensors and all(t.device.type != Backend.META for t in direct_tensors):
            try:
                setattr(module, "_is_hf_initialized", True)  # noqa: B010
            except Exception:
                pass


def _invoke_tie_weights(model: torch.nn.Module, missing_set: set[str]) -> None:
    """Invoke ``model.tie_weights`` passing ``missing_keys`` when supported.

    Args:
        model: Target model.
        missing_set: Mutable set of missing state-dict keys pruned in place for tied keys.
    """
    tie_weights = getattr(model, "tie_weights", None)
    if not callable(tie_weights):
        return
    supports_missing = False
    try:
        sig = inspect.signature(tie_weights)
        supports_missing = "missing_keys" in sig.parameters
    except (TypeError, ValueError):
        supports_missing = False
    if supports_missing:
        tie_weights(missing_keys=missing_set)
    else:
        tie_weights()
    state = model.state_dict()
    for key in list(missing_set):
        tensor = state.get(key)
        if tensor is not None and tensor.device.type != Backend.META:
            missing_set.discard(key)


def _recompute_rope_inv_freq(
    module: torch.nn.Module,
    buf_name: str,
    cpu_device: torch.device,
    densor_device: torch.device,
) -> bool:
    """Recompute RoPE ``inv_freq`` when HF ``init_weights`` leaves it unpopulated.

    Args:
        module: Rotary embedding module holding the non-persistent buffer.
        buf_name: Buffer attribute name (typically ``"inv_freq"``).
        cpu_device: CPU device used for scalar/1D frequency computation.
        densor_device: Target ``densor:0`` device.

    Returns:
        ``True`` if RoPE frequencies were recomputed and registered on ``densor:0``.
    """
    rope_init_fn = getattr(module, "rope_init_fn", None)
    config = getattr(module, "config", None)
    if callable(rope_init_fn) and config is not None:
        res = rope_init_fn(config, device=cpu_device)
        if isinstance(res, tuple):
            inv_freq = res[0]
            if len(res) > 1:
                setattr(module, "attention_scaling", res[1])  # noqa: B010
        else:
            inv_freq = res
        module.register_buffer(buf_name, inv_freq.detach().to(densor_device), persistent=False)
        return True
    if buf_name != "inv_freq":
        return False
    if config is not None:
        try:
            rope_utils: Any = importlib.import_module("transformers.modeling_rope_utils")
            compute_fn = getattr(rope_utils, "compute_default_rope_parameters", None)
            if callable(compute_fn):
                res = compute_fn(config, device=cpu_device)
                inv_freq = res[0] if isinstance(res, tuple) else res
                if isinstance(res, tuple) and len(res) > 1:
                    setattr(module, "attention_scaling", res[1])  # noqa: B010
                module.register_buffer(buf_name, inv_freq.detach().to(densor_device), persistent=False)
                return True
        except Exception:
            pass
    base = getattr(module, "base", None)
    dim = getattr(module, "dim", None)
    if base is not None and dim is not None:
        inv_freq = 1.0 / (
            float(base) ** (torch.arange(0, int(dim), 2, dtype=torch.int64, device=cpu_device).float() / float(dim))
        )
        module.register_buffer(buf_name, inv_freq.to(densor_device), persistent=False)
        return True
    return False


def _create_missing_parameters(
    model: torch.nn.Module,
    names: Sequence[str],
    unexpected_keys: Sequence[str],
) -> bool:
    """Create parameters that the checkpoint does not have, so ``transformers`` can give them start values.

    Some checkpoints leave out a layer that the model does not use. ``transformers`` gives such a layer
    new values and writes a warning. The function refuses if a tensor of the checkpoint that matches no
    parameter has the same end of its name, because then the tensor probably only has another name.

    Args:
        model: Model after the loading of the checkpoint.
        names: Names of the parameters without data.
        unexpected_keys: Checkpoint keys that match no model tensor.

    Returns:
        ``True`` if the parameters now exist on the CPU.
    """
    # Older versions of transformers have no functions that skip the loaded tensors of a module.
    if not callable(getattr(model, "initialize_weights", None)) or "transformers.initialization" not in sys.modules:
        return False

    def _end(name: str) -> tuple[str, ...]:
        """Return the last two parts of a name."""
        return tuple(name.split(".")[-2:])

    if {_end(name) for name in names} & {_end(name) for name in unexpected_keys}:
        return False
    logger.warning("The checkpoint has no values for %s. They get new start values.", ", ".join(names[:10]))
    created: dict[int, torch.nn.Parameter] = {}
    for name in names:
        module_name, _, own_name = name.rpartition(".")
        module = model.get_submodule(module_name)
        old = module._parameters[own_name]
        assert old is not None
        if id(old) not in created:
            empty = torch.zeros(tuple(old.shape), dtype=old.dtype, device=Backend.CPU)
            created[id(old)] = torch.nn.Parameter(empty, requires_grad=old.requires_grad)
    # A tied parameter has one name in the list, but several modules use it.
    for module in model.modules():
        for own_name, param in module._parameters.items():
            if param is not None and id(param) in created:
                module._parameters[own_name] = created[id(param)]
        if hasattr(module, "_is_hf_initialized") and any(id(p) in {id(c) for c in created.values()} for p in module._parameters.values()):
            del module._is_hf_initialized
    return True


def _finalize_loaded_model(
    model: torch.nn.Module,
    missing_keys: Collection[str] = (),
    *,
    unexpected_keys: Sequence[str] = (),
    disk_offload_keys: Collection[str] = (),
    normalized_device_map: Mapping[str, str] | None = None,
    offload_buffers: bool = False,
) -> list[str]:
    """Tie weights, initialize non-persistent buffers, and move tensors to their target devices.

    Args:
        model: Model whose checkpoint weights have already been assigned.
        missing_keys: Initial missing state-dict keys reported before tying weights.
        unexpected_keys: Checkpoint keys that match no model tensor (used in error messages).
        disk_offload_keys: Keys legitimately residing on ``meta`` because they are backed by
            a :class:`DensorDiskOffloadStore`.
        normalized_device_map: Optional heterogeneous device map controlling per-module targets.
        offload_buffers: Whether persistent buffers on disk modules may remain on ``meta``.

    Returns:
        Pruned list of missing keys after ``tie_weights()``.

    Raises:
        RuntimeError: If missing parameters/persistent buffers remain on ``meta`` or if
            buffer initialization fails.
    """
    densor_device = torch.device(f"{Backend.DENSOR}:0")
    cpu_device = torch.device(Backend.CPU)
    disk_set = set(disk_offload_keys)
    is_hetero = normalized_device_map is not None and not is_uniform_densor_map(normalized_device_map)
    _mark_hf_initialized(model)

    missing_set = set(missing_keys)
    if not is_hetero:
        _invoke_tie_weights(model, missing_set)
        _mark_hf_initialized(model)
    else:
        # Avoid overwriting cross-device tied parameters; tie only when targets match.
        _invoke_tie_weights(model, missing_set)
        _mark_hf_initialized(model)

    remaining_meta_params = [
        name
        for name, param in model.named_parameters()
        if param.device.type == Backend.META and name not in disk_set
    ]
    created: list[str] = []
    # With modules on disk, the start values of transformers cannot be set.
    if remaining_meta_params and not disk_set and _create_missing_parameters(model, remaining_meta_params, unexpected_keys):
        created, remaining_meta_params = remaining_meta_params, []
    if remaining_meta_params:
        raise RuntimeError(
            "Missing checkpoint parameter(s) remained on meta device after loading and tie_weights(): "
            f"{remaining_meta_params[:10]}. "
            f"Checkpoint tensor(s) that match no model tensor: {list(unexpected_keys[:10])}"
        )

    def _module_exec_device(mod_name: str) -> torch.device:
        """Resolve the execution device for ``mod_name`` under ``normalized_device_map``.

        Args:
            mod_name: Dotted module name within ``model``.

        Returns:
            Target :class:`torch.device` for non-persistent buffer initialization.
        """
        if not is_hetero or normalized_device_map is None:
            return densor_device
        try:
            tgt = resolve_key_target(mod_name, normalized_device_map)
            if tgt.kind == DeviceTargetKind.DISK:
                return densor_device
            return tgt.torch_device or densor_device
        except ValueError:
            return densor_device

    placeholders: list[tuple[torch.nn.Module, str, torch.Tensor, torch.device]] = []
    for mod_name, module in model.named_modules():
        non_persistent = getattr(module, "_non_persistent_buffers_set", set())
        exec_dev = _module_exec_device(mod_name)
        for buf_name, buf in list(module._buffers.items()):
            if buf is None or buf.device.type != Backend.META:
                continue
            full_key = f"{mod_name}.{buf_name}" if mod_name else buf_name
            if full_key in disk_set and offload_buffers:
                continue
            if buf_name not in non_persistent:
                if full_key in disk_set:
                    continue
                raise RuntimeError(
                    f"Missing persistent buffer {buf_name!r} remained on meta device after loading"
                )
            placeholder = torch.empty(tuple(buf.shape), dtype=buf.dtype, device=exec_dev)
            module._buffers[buf_name] = placeholder
            placeholders.append((module, buf_name, placeholder, exec_dev))

    init_fn = getattr(model, "initialize_weights", None)
    if not callable(init_fn):
        init_fn = getattr(model, "init_weights", None)
    if callable(init_fn) and not disk_set:
        try:
            with torch.no_grad():
                init_fn()
        except Exception as exc:
            if placeholders or created:
                logger.error("HuggingFace weight/buffer initialization failed during direct load: %s", exc)
                raise
            logger.debug("HuggingFace initialize_weights failed during direct load: %s", exc)

    for module, buf_name, placeholder, exec_dev in placeholders:
        if module._buffers.get(buf_name) is not placeholder:
            continue
        if _recompute_rope_inv_freq(module, buf_name, cpu_device, exec_dev):
            continue
        reset_fn = getattr(module, "reset_parameters", None)
        if callable(reset_fn) and not list(module.parameters(recurse=False)):
            reset_fn()
            continue
        init_mod_fn = getattr(model, "_init_weights", None)
        if callable(init_mod_fn):
            init_mod_fn(module)

    if not is_hetero:
        param_memo: dict[int, torch.nn.Parameter] = {}
        buffer_memo: dict[int, torch.Tensor] = {}
        for module in model.modules():
            for param_name, param in list(module._parameters.items()):
                if param is None:
                    continue
                if param.device.type == Backend.META:
                    raise RuntimeError(f"Parameter {param_name!r} remained on meta device after loading")
                if param.device.type != Backend.DENSOR:
                    key = id(param)
                    if key not in param_memo:
                        new_param = torch.nn.Parameter(
                            param.detach().to(densor_device),
                            requires_grad=param.requires_grad,
                        )
                        new_param.__dict__.update(getattr(param, "__dict__", {}))
                        param_memo[key] = new_param
                    module._parameters[param_name] = param_memo[key]
            for buf_name, buf in list(module._buffers.items()):
                if buf is None:
                    continue
                if buf.device.type == Backend.META:
                    raise RuntimeError(f"Buffer {buf_name!r} remained on meta device after loading")
                if buf.device.type != Backend.DENSOR:
                    key = id(buf)
                    if key not in buffer_memo:
                        buffer_memo[key] = buf.detach().to(densor_device)
                    module._buffers[buf_name] = buffer_memo[key]

    _invoke_tie_weights(model, missing_set)
    _mark_hf_initialized(model)
    missing = [k for k in missing_keys if k in missing_set]
    return [*missing, *(k for k in created if k not in missing)]


def _assign_state_to_model(
    model: torch.nn.Module,
    state: dict[str, torch.Tensor],
    *,
    ignore_mismatched_sizes: bool = False,
) -> tuple[list[str], list[str]]:
    """Assign loaded tensors onto a model skeleton.

    Args:
        model: Target model (typically meta-initialized).
        state: Loaded tensors by model key.
        ignore_mismatched_sizes: Skip shape-mismatched keys when ``True``.

    Returns:
        Tuple of ``(missing_keys, mismatched_keys)``.

    Raises:
        ValueError: If a shape mismatches and ``ignore_mismatched_sizes`` is ``False``.
    """
    model_state = model.state_dict()
    filtered: dict[str, torch.Tensor] = {}
    mismatched: list[str] = []
    for model_key, tensor in state.items():
        expected_shape = tuple(model_state[model_key].shape)
        actual_shape = tuple(tensor.shape)
        if actual_shape != expected_shape:
            mismatched.append(model_key)
            if ignore_mismatched_sizes:
                continue
            filtered.clear()
            del tensor
            raise ValueError(
                f"Shape mismatch for {model_key!r}: checkpoint has {actual_shape}, "
                f"model expects {expected_shape}"
            )
        filtered[model_key] = tensor
    missing, _ = model.load_state_dict(filtered, strict=False, assign=True)
    return list(missing), mismatched


def _cleanup_loaded_state(
    state: dict[str, torch.Tensor],
    *,
    extra_tensors: Sequence[torch.Tensor] = (),
) -> None:
    """Free worker shards and runtime storage entries for an aborted model load.

    Args:
        state: Mapping of tensor names to densor tensors returned by ``load_safetensors``.
        extra_tensors: Additional densor tensors (for example initialized buffers) to free.
    """
    tensors = list(state.values()) + list(extra_tensors)
    state.clear()
    by_worker: dict[int, list[int]] = {}
    storage_ids: set[int] = set()
    for tensor in tensors:
        if tensor.device.type != Backend.DENSOR:
            continue
        try:
            entry = RUNTIME._get_entry(tensor)
        except KeyError:
            continue
        if entry.storage_id in storage_ids:
            continue
        storage_ids.add(entry.storage_id)
        for sh in entry.shards:
            by_worker.setdefault(sh.worker_idx, []).append(sh.shard_id)
    del tensors

    cluster = RUNTIME._get_cluster()
    if cluster is not None and by_worker:
        n_workers = len(cluster.workers)
        items = [
            (w_idx, {"cmd": RpcCommand.FREE, "shard_ids": sids}, b"")
            for w_idx, sids in by_worker.items()
            if 0 <= w_idx < n_workers
        ]
        if items:
            try:
                cluster.call_rpc(items, op_name="densor::assign_cleanup")
            except Exception:
                pass
    if storage_ids:
        with RUNTIME._lock:
            for sid in storage_ids:
                RUNTIME._storages.pop(sid, None)
    gc.collect()
    RUNTIME.sweep_freed()


def _load_auto_config(
    transformers: Any,
    source: Any,
    *,
    cls: Any = None,
    revision: str | None,
    cache_dir: str | Path | None,
    trust_remote_code: bool,
    local_files_only: bool,
    token: str | bool | None,
    subfolder: str,
    code_revision: Any,
    extra_config_kwargs: Mapping[str, Any] | None = None,
) -> Any:
    """Load a HuggingFace config from a local path or repository id.

    Args:
        transformers: Imported ``transformers`` module.
        source: Config path or model repository id.
        cls: Optional target ``PreTrainedModel`` class whose ``config_class`` is preferred.
        revision: Optional HuggingFace revision.
        cache_dir: Optional HuggingFace cache directory.
        trust_remote_code: Whether remote model code may execute.
        local_files_only: Restrict resolution to cached files.
        token: Optional HuggingFace auth token.
        subfolder: Optional checkpoint subfolder.
        code_revision: Optional remote-code revision.
        extra_config_kwargs: Additional config override kwargs forwarded cleanly.

    Returns:
        Loaded HuggingFace config object.
    """
    config_kwargs: dict[str, Any] = {
        "revision": revision,
        "cache_dir": cache_dir,
        "trust_remote_code": trust_remote_code,
        "local_files_only": local_files_only,
        "token": token,
    }
    if subfolder:
        config_kwargs["subfolder"] = subfolder
    if code_revision is not None:
        config_kwargs["code_revision"] = code_revision
    if extra_config_kwargs:
        for k, v in extra_config_kwargs.items():
            if v is not None:
                config_kwargs[k] = v

    config_cls = getattr(cls, "config_class", None) if cls is not None else None
    loader = config_cls if config_cls is not None and callable(getattr(config_cls, "from_pretrained", None)) else transformers.AutoConfig
    try:
        return loader.from_pretrained(source, **config_kwargs)
    except TypeError:
        for optional_key in ("subfolder", "code_revision"):
            config_kwargs.pop(optional_key, None)
        return loader.from_pretrained(source, **config_kwargs)


def _collect_keep_fp32_patterns(
    model: torch.nn.Module,
    ckpt_to_model: Mapping[str, str],
    keep_in_fp32_arg: Any,
) -> list[str]:
    """Build checkpoint key patterns excluded from floating-point target dtype casting.

    Args:
        model: Target model skeleton.
        ckpt_to_model: Alignment mapping from checkpoint keys to model keys.
        keep_in_fp32_arg: Optional ``keep_in_fp32_modules`` argument from ``from_pretrained``.

    Returns:
        List of checkpoint key substrings/names whose dtype must be preserved.
    """
    raw_patterns: list[str] = []
    strict_attr = getattr(model, "_keep_in_fp32_modules_strict", None)
    if isinstance(strict_attr, (list, tuple, set)):
        raw_patterns.extend(str(p) for p in strict_attr if p)
    if isinstance(keep_in_fp32_arg, (list, tuple, set)):
        raw_patterns.extend(str(p) for p in keep_in_fp32_arg if p)
    if keep_in_fp32_arg is not False:
        fp32_attr = getattr(model, "_keep_in_fp32_modules", None)
        if isinstance(fp32_attr, (list, tuple, set)):
            raw_patterns.extend(str(p) for p in fp32_attr if p)
    if not raw_patterns:
        return []
    return [
        ckpt_key
        for ckpt_key, model_key in ckpt_to_model.items()
        if any(pat in ckpt_key or pat in model_key for pat in raw_patterns)
    ]


def _validate_direct_from_pretrained_kwargs(
    pretrained_model_name_or_path: str | os.PathLike[str],
    subfolder: str,
    kwargs: Mapping[str, Any],
) -> None:
    """Reject unsupported ``from_pretrained`` options before allocating shards.

    Args:
        pretrained_model_name_or_path: Local checkpoint path or HF repo id.
        subfolder: Optional checkpoint subfolder.
        kwargs: ``from_pretrained`` keyword arguments.

    Raises:
        ValueError: If ``state_dict=``, ``gguf_file=``, or ``weight_conversions=``
            are requested.
    """
    _ = pretrained_model_name_or_path, subfolder
    if kwargs.get("state_dict") is not None:
        raise ValueError(
            "densor direct device_map loading does not support state_dict=...; "
            "pass a safetensors or legacy .bin checkpoint path or remove state_dict"
        )
    if kwargs.get("gguf_file") is not None:
        raise ValueError("densor direct device_map loading does not support GGUF checkpoints (gguf_file=...)")
    if kwargs.get("weight_conversions"):
        raise ValueError("densor direct device_map loading does not support weight_conversions=...")


def _normalize_hf_device_map_value(device_map: Any) -> dict[str, str]:
    """Normalize a densor device_map argument to canonical dictionary form.

    Args:
        device_map: String, ``torch.device``, dict device map, or ``None``.

    Returns:
        Normalized ``{key: canonical_target}`` dictionary.
    """
    densor_str = f"{Backend.DENSOR}:0"
    if device_map is None:
        return {"": densor_str}
    try:
        return normalize_densor_device_map(device_map)
    except ValueError:
        if isinstance(device_map, dict) and device_map:
            return {str(k): str(v) for k, v in device_map.items()}
        return {"": densor_str}


def _place_cpu_tensor_on_target(
    tensor_cpu: torch.Tensor,
    target: ParsedDeviceTarget,
    *,
    model_key: str,
    offload_store: DensorDiskOffloadStore | None,
    created_densor_tensors: list[torch.Tensor],
) -> torch.Tensor:
    """Place a single CPU tensor onto ``target`` (densor, pinned worker, CPU, or disk).

    Args:
        tensor_cpu: Contiguous CPU tensor.
        target: Destination :class:`ParsedDeviceTarget`.
        model_key: Model state-dict key (used when offloading to disk).
        offload_store: Active disk offload store when ``target.kind == DISK``.
        created_densor_tensors: Accumulator tracking newly allocated densor tensors for rollback.

    Returns:
        Placed tensor (or ``meta`` placeholder for disk targets).
    """
    if target.kind == DeviceTargetKind.DISK:
        if offload_store is None:
            raise ValueError(f"Disk offload target for {model_key!r} requires an offload store")
        offload_store.store_tensor(model_key, tensor_cpu)
        return torch.empty(tuple(tensor_cpu.shape), dtype=tensor_cpu.dtype, device=Backend.META)
    if target.kind == DeviceTargetKind.DENSOR_WORKER:
        cluster = RUNTIME._get_cluster() or RUNTIME.connect()
        assert target.worker_spec is not None
        w_idx = resolve_worker_index(target.worker_spec, cluster)
        w_name = str(getattr(cluster.workers[w_idx], "name", f"worker-{w_idx}"))
        src = tensor_cpu.detach().to(Backend.CPU).contiguous()
        shape_t = tuple(int(d) for d in src.shape)
        shards = RUNTIME._plan_shards(shape_t, worker_idx=w_idx)
        d_t = RUNTIME._wrap_shards(shape_t, src.dtype, shards, placement=f"Worker({w_name})")
        RUNTIME._scatter_base_cpu(RUNTIME._get_entry(d_t), src)
        created_densor_tensors.append(d_t)
        return d_t
    if target.kind == DeviceTargetKind.DENSOR:
        d_t = RUNTIME._wrap_cpu_tensor(tensor_cpu.detach().to(Backend.CPU).contiguous())
        created_densor_tensors.append(d_t)
        return d_t
    dest = target.torch_device or torch.device(Backend.CPU)
    return tensor_cpu.detach().to(dest) if dest.type != Backend.CPU else tensor_cpu.detach().contiguous()


def _read_safetensors_tensors(
    ckpt_keys: Collection[str],
    info_map: Mapping[str, SafetensorsTensorInfo],
    resolved_entries: Sequence[_ResolvedSafetensorsFile],
) -> dict[str, torch.Tensor]:
    """Read tensors into controller memory from local files or with HTTP Range requests.

    Args:
        ckpt_keys: Tensor names to read.
        info_map: Header metadata of the checkpoint.
        resolved_entries: Resolved files, which give the HTTP headers of remote tensors.

    Returns:
        CPU tensors by checkpoint key. Each local file is opened once.
    """
    tensors: dict[str, torch.Tensor] = {}
    by_path: dict[Path, list[str]] = {}
    remote: list[tuple[str, str]] = []
    for key in ckpt_keys:
        info = info_map[key]
        if info.path is not None:
            by_path.setdefault(info.path, []).append(key)
        elif info.url is not None:
            remote.append((key, info.url))
        else:
            raise ValueError(f"Checkpoint tensor {key!r} has no local file and no URL")
    for path, keys in by_path.items():
        with safe_open(str(path), framework="pt", device=str(Backend.CPU)) as fh:
            for key in keys:
                tensors[key] = fh.get_tensor(key)
    if remote:
        headers = {entry.url: entry.http_headers for entry in resolved_entries}
        client = HttpRangeClient()
        try:
            for key, url in remote:
                info = info_map[key]
                start = int(info.data_offset)
                end = start + _compute_nbytes(info.shape, name_to_dtype(info.dtype_name))
                raw, _ = client.fetch_range(url, start, end, headers=headers.get(url))
                tensors[key] = unpack_tensor(raw, info.shape, info.dtype_name)
        finally:
            client.close()
    return tensors


def _read_single_safetensors_tensor(
    ckpt_key: str,
    info: SafetensorsTensorInfo,
    resolved_entries: Sequence[_ResolvedSafetensorsFile],
) -> torch.Tensor:
    """Read one tensor into controller memory (used for on-the-fly quantization and CPU targets).

    Args:
        ckpt_key: Tensor key name in the checkpoint.
        info: Header metadata for ``ckpt_key``.
        resolved_entries: Resolved safetensors file list.

    Returns:
        CPU tensor holding the raw checkpoint weight.
    """
    return _read_safetensors_tensors([ckpt_key], {ckpt_key: info}, resolved_entries)[ckpt_key]


def _cast_checkpoint_tensor(
    ckpt_key: str,
    tensor: torch.Tensor,
    dtype: torch.dtype | None,
    keep_patterns: Collection[str],
) -> torch.Tensor:
    """Cast a floating-point checkpoint tensor to the requested dtype.

    Args:
        ckpt_key: Checkpoint key of ``tensor``.
        tensor: CPU tensor.
        dtype: Requested dtype, or ``None``.
        keep_patterns: Key substrings that keep their checkpoint dtype.

    Returns:
        ``tensor``, or a converted copy.
    """
    if (
        dtype is None
        or not tensor.is_floating_point()
        or (tensor.dtype in FP8_DTYPES and dtype not in FP8_DTYPES)
        or any(pattern in ckpt_key for pattern in keep_patterns)
    ):
        return tensor
    return tensor.to(dtype=dtype)


def _plan_model_checkpoint(model: torch.nn.Module, ckpt_keys: Collection[str]) -> _CheckpointPlan:
    """Plan a load without quantization.

    Args:
        model: Target model.
        ckpt_keys: Tensor names in the checkpoint.

    Returns:
        Direct tensors, conversions, and unexpected checkpoint keys.
    """
    ckpt_names = resolve_checkpoint_names(model, ckpt_keys)
    if ckpt_names.transforms is None:
        _validate_model_for_direct_load(model)
    return _plan_checkpoint_key_alignment(model, ckpt_names)


def _legacy_checkpoint_keys(paths: Sequence[Path], metas: Sequence[LegacyTensorMeta]) -> list[str]:
    """List the tensor names of legacy ``.bin`` files.

    Args:
        paths: Legacy checkpoint files.
        metas: Metadata of zip files, or an empty sequence when the files must be read.

    Returns:
        Tensor names.
    """
    if metas:
        return [meta.name for meta in metas]
    keys: list[str] = []
    for path in paths:
        content = torch.load(str(path), map_location=str(Backend.CPU), weights_only=True)
        if isinstance(content, Mapping):
            keys.extend(str(key) for key, value in content.items() if isinstance(value, torch.Tensor))
        del content
    return keys


def _safetensors_part_reader(
    info_map: Mapping[str, SafetensorsTensorInfo],
    resolved_entries: Sequence[_ResolvedSafetensorsFile],
    dtype: torch.dtype | None,
    keep_patterns: Collection[str],
) -> Callable[[list[str]], dict[str, torch.Tensor]]:
    """Make the function that reads the parts of a conversion from safetensors files.

    Args:
        info_map: Header metadata of the checkpoint.
        resolved_entries: Resolved safetensors files.
        dtype: Requested floating-point dtype, or ``None``.
        keep_patterns: Key substrings that keep their checkpoint dtype.

    Returns:
        Function from checkpoint keys to CPU tensors.
    """

    def read(keys: list[str]) -> dict[str, torch.Tensor]:
        """Read and cast tensors.

        Args:
            keys: Checkpoint keys.

        Returns:
            CPU tensors by checkpoint key.
        """
        raw = _read_safetensors_tensors(keys, info_map, resolved_entries)
        return {key: _cast_checkpoint_tensor(key, raw.pop(key), dtype, keep_patterns) for key in keys}

    return read


def _legacy_part_reader(
    paths: Sequence[Path],
    metas: Sequence[LegacyTensorMeta] | None,
    dtype: torch.dtype | None,
    keep_patterns: Collection[str],
) -> Callable[[list[str]], dict[str, torch.Tensor]]:
    """Make the function that reads the parts of a conversion from legacy ``.bin`` files.

    Args:
        paths: Legacy checkpoint files.
        metas: Metadata of zip files, or ``None``.
        dtype: Requested floating-point dtype, or ``None``.
        keep_patterns: Key substrings that keep their checkpoint dtype.

    Returns:
        Function from checkpoint keys to CPU tensors.
    """

    def read(keys: list[str]) -> dict[str, torch.Tensor]:
        """Read and cast tensors.

        Args:
            keys: Checkpoint keys.

        Returns:
            CPU tensors by checkpoint key.
        """
        return stream_load_legacy_checkpoint(
            paths,
            keys=keys,
            key_targets={key: parse_device_target(Backend.CPU) for key in keys},
            dtype=dtype,
            keep_dtype_patterns=keep_patterns,
            metas=metas,
        )

    return read


def _load_converted_tensors(
    model: torch.nn.Module,
    conversions: Iterable[TensorConversion],
    read_parts: Callable[[list[str]], dict[str, torch.Tensor]],
    device_map: Mapping[str, str],
    *,
    offload_store: DensorDiskOffloadStore | None,
    created_densor_tensors: list[torch.Tensor],
    disk_offload_keys: set[str],
    on_the_fly_modules: Mapping[str, QuantSpec] | None = None,
    ignore_mismatched_sizes: bool = False,
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Merge or split checkpoint tensors on the controller, one conversion at a time.

    The controller holds the parts and the results of one conversion only. It waits until the
    workers have the results before it reads the next parts.

    Args:
        model: Meta-initialized model.
        conversions: Conversions of the checkpoint plan.
        read_parts: Function that reads checkpoint keys into CPU tensors.
        device_map: Canonical device map.
        offload_store: Optional disk offload store.
        created_densor_tensors: Rollback accumulator for created densor tensors.
        disk_offload_keys: Set accumulating keys offloaded to disk.
        on_the_fly_modules: Modules whose weight is quantized during the load.
        ignore_mismatched_sizes: Skip results with a wrong shape when ``True``.

    Returns:
        Tuple of ``(placed_tensors_by_model_key, mismatched_keys)``.

    Raises:
        ValueError: If a conversion fails or gives a tensor with a wrong shape.
    """
    placed: dict[str, torch.Tensor] = {}
    mismatched: list[str] = []
    expected = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    quantize = on_the_fly_modules or {}
    for conversion in conversions:
        results = convert_parts(model, conversion, read_parts(conversion.ckpt_keys))
        for target_key in list(results):
            result = results.pop(target_key)
            if target_key not in expected:
                continue
            mod_name, _, leaf = target_key.rpartition(".")
            quant_spec = quantize.get(mod_name) if leaf == "weight" else None
            if quant_spec is None and tuple(result.shape) != expected[target_key]:
                if ignore_mismatched_sizes:
                    mismatched.append(target_key)
                    continue
                raise ValueError(
                    f"Shape mismatch for {target_key!r}: the conversion gives {tuple(result.shape)}, "
                    f"model expects {expected[target_key]}. Conversion: {conversion.describe()}"
                )
            tensors = {target_key: result}
            if quant_spec is not None:
                conversion.quantized = True
                quantized = quantize_weight_on_the_fly(result, quant_spec)
                tensors = {f"{mod_name}.{suffix}": value for suffix, value in quantized.items()}
            target = resolve_key_target(target_key, device_map)
            for model_key, value in tensors.items():
                placed[model_key] = _place_cpu_tensor_on_target(
                    value,
                    target,
                    model_key=model_key,
                    offload_store=offload_store,
                    created_densor_tensors=created_densor_tensors,
                )
                if target.kind == DeviceTargetKind.DISK:
                    disk_offload_keys.add(model_key)
        RUNTIME._flush_cluster()
    return placed, mismatched


def _load_on_the_fly_quantized_safetensors(
    model: torch.nn.Module,
    prep: QuantPrepResult,
    keys_by_name: Mapping[str, str],
    info_map: Mapping[str, SafetensorsTensorInfo],
    resolved_entries: Sequence[_ResolvedSafetensorsFile],
    normalized_dm: Mapping[str, str],
    base_prefix: str,
    *,
    offload_store: DensorDiskOffloadStore | None,
    created_densor_tensors: list[torch.Tensor],
    disk_offload_keys: set[str],
) -> tuple[set[str], dict[str, torch.Tensor]]:
    """Quantize requested full-precision linear weights one tensor at a time during loading.

    Args:
        model: Meta-initialized model with quantized module replacements already applied.
        prep: :class:`QuantPrepResult` listing ``on_the_fly_modules``.
        keys_by_name: Checkpoint key of each renamed tensor.
        info_map: Safetensors header metadata map.
        resolved_entries: Resolved safetensors shard entries.
        normalized_dm: Canonicalized device map.
        base_prefix: ``model.base_model_prefix`` string.
        offload_store: Optional disk offload store.
        created_densor_tensors: Rollback accumulator for created densor tensors.
        disk_offload_keys: Set accumulating keys offloaded to disk.

    Returns:
        Tuple of ``(consumed_raw_ckpt_keys, placed_model_state_entries)``.
    """
    consumed: set[str] = set()
    placed: dict[str, torch.Tensor] = {}
    dot_prefix = f"{base_prefix.strip('.')}." if base_prefix else ""
    for mod_name, qspec in prep.on_the_fly_modules.items():
        candidates = [f"{mod_name}.weight"]
        if dot_prefix:
            if mod_name.startswith(dot_prefix):
                candidates.append(f"{mod_name[len(dot_prefix):]}.weight")
            else:
                candidates.append(f"{dot_prefix}{mod_name}.weight")
        raw_w_key = next((keys_by_name[c] for c in candidates if c in keys_by_name), None)
        if raw_w_key is None:
            continue
        consumed.add(raw_w_key)
        raw_w = _read_single_safetensors_tensor(raw_w_key, info_map[raw_w_key], resolved_entries)
        q_tensors = quantize_weight_on_the_fly(raw_w, qspec)
        del raw_w
        target = resolve_key_target(mod_name, normalized_dm)
        for suffix, q_cpu in q_tensors.items():
            model_key = f"{mod_name}.{suffix}"
            placed[model_key] = _place_cpu_tensor_on_target(
                q_cpu,
                target,
                model_key=model_key,
                offload_store=offload_store,
                created_densor_tensors=created_densor_tensors,
            )
            if target.kind == DeviceTargetKind.DISK:
                disk_offload_keys.add(model_key)
            del q_cpu
    return consumed, placed


def _from_pretrained_direct(
    cls: Any,
    pretrained_model_name_or_path: str | os.PathLike[str],
    *model_args: Any,
    **kwargs: Any,
) -> Any:
    """Load a HuggingFace model with meta-device skeleton and direct worker streaming.

    Supports unquantized and quantized checkpoints (FP8, bitsandbytes 4-bit/8-bit,
    GPTQ, AWQ), PEFT/LoRA adapters, heterogeneous ``device_map`` dicts (``densor:0``,
    ``densor:worker:*``, ``cpu``, ``disk``, and local accelerators), and safe streamed
    legacy ``.bin`` checkpoints (``use_safetensors=False``).

    Args:
        cls: Target ``PreTrainedModel`` subclass.
        pretrained_model_name_or_path: Local checkpoint directory or HF repo id.
        *model_args: Extra positional ``from_pretrained`` arguments.
        **kwargs: ``from_pretrained`` keyword arguments.

    Returns:
        Instantiated model whose weights live directly on target devices/workers, or
        ``(model, loading_info)`` when ``output_loading_info=True``.

    Raises:
        ValueError: If unsupported direct-loading options are supplied or shapes mismatch.
    """
    transformers: Any = importlib.import_module("transformers")
    subfolder = str(kwargs.get("subfolder") or "")
    _validate_direct_from_pretrained_kwargs(pretrained_model_name_or_path, subfolder, kwargs)

    variant = kwargs.get("variant")
    variant_str = str(variant) if variant is not None else None
    trust_remote_code = bool(kwargs.get("trust_remote_code", False))
    revision = kwargs.get("revision")
    cache_dir = kwargs.get("cache_dir")
    local_files_only = bool(kwargs.get("local_files_only", False))
    token = kwargs.get("token")
    code_revision = kwargs.get("code_revision")

    # Auto-detect PEFT/LoRA adapter directories and delegate to base+adapter loader.
    from .hf_peft import is_peft_adapter_source, load_peft_from_pretrained

    if is_peft_adapter_source(
        pretrained_model_name_or_path,
        subfolder=subfolder,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
    ):
        return load_peft_from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs)

    raw_dtype = kwargs.get("dtype") if kwargs.get("dtype") is not None else kwargs.get("torch_dtype")
    dtype_arg = _parse_dtype_arg(raw_dtype)
    ignore_mismatched_sizes = bool(kwargs.get("ignore_mismatched_sizes", False))
    output_loading_info = bool(kwargs.get("output_loading_info", False))
    use_safetensors = kwargs.get("use_safetensors")
    offload_folder = kwargs.get("offload_folder")
    offload_buffers = bool(kwargs.get("offload_buffers", False))
    raw_dm = kwargs.get("device_map")
    max_memory = kwargs.get("max_memory")

    config_arg = kwargs.get("config")
    config_args: dict[str, Any] = {
        "cls": cls,
        "revision": revision,
        "cache_dir": cache_dir,
        "trust_remote_code": trust_remote_code,
        "local_files_only": local_files_only,
        "token": token,
        "subfolder": subfolder,
        "code_revision": code_revision,
        "extra_config_kwargs": {
            key: kwargs[key]
            for key in ("use_cache", "sliding_window")
            if key in kwargs and kwargs[key] is not None
        },
    }
    if config_arg is None:
        config = _load_auto_config(transformers, pretrained_model_name_or_path, **config_args)
    elif isinstance(config_arg, (str, os.PathLike)):
        config = _load_auto_config(transformers, os.fspath(config_arg), **config_args)
    else:
        config = config_arg
    for cfg_key in ("use_cache", "sliding_window"):
        if cfg_key in kwargs and kwargs[cfg_key] is not None:
            setattr(config, cfg_key, kwargs[cfg_key])

    dequantizer = resolve_dequantizer(config, kwargs)
    quant_spec: QuantSpec | None = None
    if dequantizer is None:
        quant_spec = resolve_quant_spec(config, kwargs)
    else:
        # The loaded model has plain weights, so its config must not name the old format.
        logger.info("The weights are expanded from %s while the model loads.", dequantizer.quantization_config.quant_method)
        config = copy.deepcopy(config)
        if hasattr(config, "quantization_config"):
            del config.quantization_config
        # The steps make weights with the type of the model, and 32 bits would need twice the memory that the planner expects.
        text = config.get_text_config() if callable(getattr(config, "get_text_config", None)) else config
        stored = (getattr(part, name, None) for part in (config, text) for name in ("dtype", "torch_dtype"))
        dtype_arg = dtype_arg or next((found for value in stored if (found := _parse_dtype_arg(value))), torch.bfloat16)
    if raw_dtype == "auto" and dtype_arg is None:
        config_dtype = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
        dtype_arg = _parse_dtype_arg(config_dtype)

    init_kwargs: dict[str, Any] = {}
    for key in ("attn_implementation", "experts_implementation"):
        if key in kwargs and kwargs[key] is not None:
            init_kwargs[key] = kwargs[key]
    if dtype_arg is not None:
        init_kwargs["dtype"] = dtype_arg
    with torch.device(Backend.META):
        try:
            model = cls._from_config(config, **init_kwargs)
        except TypeError:
            init_kwargs.pop("dtype", None)
            try:
                model = cls._from_config(config, **init_kwargs)
            except Exception:
                model = cls(config, *model_args)

    auto_modes = {"auto", "balanced", "balanced_low_0", "sequential"}
    if isinstance(raw_dm, str) and raw_dm in auto_modes and isinstance(max_memory, dict) and max_memory:
        normalized_dm = infer_heterogeneous_device_map(model, max_memory)
    else:
        normalized_dm = _normalize_hf_device_map_value(raw_dm)
    is_hetero = has_heterogeneous_targets(normalized_dm)
    needs_disk = any(parse_device_target(v).kind == DeviceTargetKind.DISK for v in normalized_dm.values())
    offload_store: DensorDiskOffloadStore | None = (
        DensorDiskOffloadStore(offload_folder=offload_folder) if needs_disk else None
    )

    # Choose checkpoint format (safetensors preferred unless use_safetensors=False).
    ckpt_format: CheckpointFormat
    resolved_entries: list[_ResolvedSafetensorsFile] = []
    info_map: dict[str, SafetensorsTensorInfo] = {}
    legacy_paths: list[Path] = []
    legacy_metas: list[LegacyTensorMeta] = []
    legacy_all_zip = False
    if use_safetensors is False:
        ckpt_format = CheckpointFormat.LEGACY_BIN
        legacy_paths = resolve_legacy_checkpoint_paths(
            pretrained_model_name_or_path,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            token=token,
            subfolder=subfolder,
            variant=variant_str,
        )
        legacy_metas, legacy_all_zip = inspect_legacy_checkpoint(legacy_paths)
    else:
        try:
            resolved_entries, info_map = _inspect_checkpoint_tensors(
                pretrained_model_name_or_path,
                revision=revision,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                token=token,
                subfolder=subfolder,
                variant=variant_str,
            )
            ckpt_format = CheckpointFormat.SAFETENSORS
        except FileNotFoundError:
            if use_safetensors is True:
                raise
            ckpt_format = CheckpointFormat.LEGACY_BIN
            legacy_paths = resolve_legacy_checkpoint_paths(
                pretrained_model_name_or_path,
                revision=revision,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                token=token,
                subfolder=subfolder,
                variant=variant_str,
            )
            legacy_metas, legacy_all_zip = inspect_legacy_checkpoint(legacy_paths)

    base_prefix = str(getattr(model, "base_model_prefix", "") or "")
    prep = QuantPrepResult()
    if ckpt_format == CheckpointFormat.SAFETENSORS:
        ckpt_keys = list(info_map)
    else:
        ckpt_keys = _legacy_checkpoint_keys(legacy_paths, legacy_metas if legacy_all_zip else [])
    ckpt_names = resolve_checkpoint_names(model, ckpt_keys, key_mapping=kwargs.get("key_mapping"), quantizer=dequantizer)
    if ckpt_names.transforms is None:
        _validate_model_for_direct_load(model)
    if quant_spec is not None:
        if ckpt_format == CheckpointFormat.SAFETENSORS:
            ckpt_meta = {k: (info.shape, name_to_dtype(info.dtype_name)) for k, info in info_map.items()}
        elif legacy_all_zip and legacy_metas:
            ckpt_meta = {m.name: (m.shape, m.dtype) for m in legacy_metas}
        else:
            ckpt_meta = {}
            for lp in legacy_paths:
                st_tmp = torch.load(str(lp), map_location=str(Backend.CPU), weights_only=True)
                if isinstance(st_tmp, Mapping):
                    for k, v in st_tmp.items():
                        if isinstance(v, torch.Tensor):
                            ckpt_meta[str(k)] = (tuple(int(d) for d in v.shape), v.dtype)
                del st_tmp
        prep = prepare_model_for_quantization(
            model,
            quant_spec,
            ckpt_names.renamed_metadata(model, ckpt_meta),
            base_prefix=base_prefix,
        )
    keys_by_name = ckpt_names.direct_keys_by_name()
    keep_dtype_keys = ckpt_names.raw_keys(prep.keep_dtype_keys)

    state: dict[str, torch.Tensor] = {}
    extra_placed: dict[str, torch.Tensor] = {}
    created_densor_tensors: list[torch.Tensor] = []
    disk_offload_keys: set[str] = set()
    unexpected: list[str] = []

    try:
        if ckpt_format == CheckpointFormat.SAFETENSORS:
            consumed_otf, otf_placed = _load_on_the_fly_quantized_safetensors(
                model,
                prep,
                keys_by_name,
                info_map,
                resolved_entries,
                normalized_dm,
                base_prefix,
                offload_store=offload_store,
                created_densor_tensors=created_densor_tensors,
                disk_offload_keys=disk_offload_keys,
            )
            extra_placed.update(otf_placed)
            plan = _plan_checkpoint_key_alignment(
                model,
                ckpt_names,
                skip_keys=consumed_otf,
                key_remaps=prep.key_remaps,
            )
            ckpt_to_model, unexpected = plan.direct, plan.unexpected
            keep_patterns = _collect_keep_fp32_patterns(
                model,
                plan.targets_by_ckpt_key(),
                kwargs.get("keep_in_fp32_modules"),
            )
            if keep_dtype_keys:
                keep_patterns = list(dict.fromkeys([*keep_patterns, *keep_dtype_keys]))
            # Conversions run first, so that a conversion that cannot work fails early.
            converted, mismatched = _load_converted_tensors(
                model,
                plan.conversions,
                _safetensors_part_reader(info_map, resolved_entries, dtype_arg, keep_patterns),
                normalized_dm,
                offload_store=offload_store,
                created_densor_tensors=created_densor_tensors,
                disk_offload_keys=disk_offload_keys,
                on_the_fly_modules=prep.on_the_fly_modules,
                ignore_mismatched_sizes=ignore_mismatched_sizes,
            )
            extra_placed.update(converted)

            if not is_hetero:
                needed_ckpt_keys = set(ckpt_to_model.keys())
                if needed_ckpt_keys:
                    state = load_safetensors(
                        pretrained_model_name_or_path,
                        dtype=dtype_arg,
                        revision=revision,
                        cache_dir=cache_dir,
                        local_files_only=local_files_only,
                        token=token,
                        subfolder=subfolder,
                        variant=variant_str,
                        keys=needed_ckpt_keys,
                        keep_dtype_patterns=keep_patterns or None,
                    )
            else:
                densor_keys: list[str] = []
                key_worker_map: dict[str, int | str] = {}
                cpu_other_items: list[tuple[str, str, ParsedDeviceTarget]] = []
                disk_items: list[tuple[str, str]] = []
                for ckpt_key, model_key in ckpt_to_model.items():
                    tgt = resolve_key_target(model_key, normalized_dm)
                    if tgt.kind == DeviceTargetKind.DENSOR:
                        densor_keys.append(ckpt_key)
                    elif tgt.kind == DeviceTargetKind.DENSOR_WORKER:
                        densor_keys.append(ckpt_key)
                        assert tgt.worker_spec is not None
                        key_worker_map[ckpt_key] = tgt.worker_spec
                    elif tgt.kind == DeviceTargetKind.DISK:
                        disk_items.append((ckpt_key, model_key))
                    else:
                        cpu_other_items.append((ckpt_key, model_key, tgt))
                if densor_keys:
                    state = load_safetensors(
                        pretrained_model_name_or_path,
                        dtype=dtype_arg,
                        revision=revision,
                        cache_dir=cache_dir,
                        local_files_only=local_files_only,
                        token=token,
                        subfolder=subfolder,
                        variant=variant_str,
                        keys=densor_keys,
                        keep_dtype_patterns=keep_patterns or None,
                        key_worker_map=key_worker_map or None,
                    )
                for ckpt_key, _model_key, tgt in cpu_other_items:
                    info = info_map[ckpt_key]
                    raw_t = _read_single_safetensors_tensor(ckpt_key, info, resolved_entries)
                    src_dt = raw_t.dtype
                    keep_src = bool(keep_patterns) and any(pat in ckpt_key for pat in keep_patterns)
                    if (
                        dtype_arg is not None
                        and not keep_src
                        and src_dt.is_floating_point
                        and (src_dt not in FP8_DTYPES or dtype_arg in FP8_DTYPES)
                    ):
                        raw_t = raw_t.to(dtype=dtype_arg)
                    dest = tgt.torch_device or torch.device(Backend.CPU)
                    state[ckpt_key] = raw_t.to(dest) if dest.type != Backend.CPU else raw_t
                for ckpt_key, model_key in disk_items:
                    assert offload_store is not None
                    info = info_map[ckpt_key]
                    src_dt = name_to_dtype(info.dtype_name)
                    keep_src = bool(keep_patterns) and any(pat in ckpt_key for pat in keep_patterns)
                    eff_dtype: torch.dtype | None = None
                    if (
                        dtype_arg is not None
                        and not keep_src
                        and src_dt.is_floating_point
                        and (src_dt not in FP8_DTYPES or dtype_arg in FP8_DTYPES)
                    ):
                        eff_dtype = dtype_arg
                    if info.path is not None:
                        offload_store.register_safetensors_ref(
                            model_key,
                            info.path,
                            ckpt_key,
                            info.shape,
                            src_dt,
                            target_dtype=eff_dtype,
                        )
                    else:
                        raise ValueError(f"Remote safetensors disk offload requires local file for {ckpt_key!r}")
                    disk_offload_keys.add(model_key)
                    state[ckpt_key] = torch.empty(
                        info.shape,
                        dtype=eff_dtype or src_dt,
                        device=Backend.META,
                    )
        else:
            # Legacy .bin streamed loading path.
            # Handle on-the-fly quantized linear modules from legacy .bin files one tensor at a time.
            consumed_otf = set()
            if prep.on_the_fly_modules:
                dot_prefix = f"{base_prefix.strip('.')}." if base_prefix else ""
                otf_by_ckpt_key: dict[str, tuple[str, QuantSpec]] = {}
                for mod_name, qspec in prep.on_the_fly_modules.items():
                    for cand in (
                        f"{mod_name}.weight",
                        f"{dot_prefix}{mod_name}.weight" if dot_prefix and not mod_name.startswith(dot_prefix) else "",
                        f"{mod_name[len(dot_prefix):]}.weight" if dot_prefix and mod_name.startswith(dot_prefix) else "",
                    ):
                        if cand and cand in keys_by_name:
                            raw_key = keys_by_name[cand]
                            otf_by_ckpt_key[raw_key] = (mod_name, qspec)
                            consumed_otf.add(raw_key)
                            break
                if otf_by_ckpt_key:
                    cpu_otf_map = {k: parse_device_target(Backend.CPU) for k in otf_by_ckpt_key}
                    raw_otf = stream_load_legacy_checkpoint(
                        legacy_paths,
                        keys=list(otf_by_ckpt_key.keys()),
                        key_targets=cpu_otf_map,
                        metas=legacy_metas if legacy_all_zip else None,
                    )
                    for ckpt_k, raw_w in raw_otf.items():
                        mod_name, qspec = otf_by_ckpt_key[ckpt_k]
                        q_tensors = quantize_weight_on_the_fly(raw_w, qspec)
                        target = resolve_key_target(mod_name, normalized_dm)
                        for suffix, q_cpu in q_tensors.items():
                            m_key = f"{mod_name}.{suffix}"
                            extra_placed[m_key] = _place_cpu_tensor_on_target(
                                q_cpu,
                                target,
                                model_key=m_key,
                                offload_store=offload_store,
                                created_densor_tensors=created_densor_tensors,
                            )
                            if target.kind == DeviceTargetKind.DISK:
                                disk_offload_keys.add(m_key)
                    del raw_otf

            plan = _plan_checkpoint_key_alignment(
                model,
                ckpt_names,
                skip_keys=consumed_otf,
                key_remaps=prep.key_remaps,
            )
            ckpt_to_model, unexpected = plan.direct, plan.unexpected
            keep_patterns = _collect_keep_fp32_patterns(
                model,
                plan.targets_by_ckpt_key(),
                kwargs.get("keep_in_fp32_modules"),
            )
            if keep_dtype_keys:
                keep_patterns = list(dict.fromkeys([*keep_patterns, *keep_dtype_keys]))
            converted, mismatched = _load_converted_tensors(
                model,
                plan.conversions,
                _legacy_part_reader(legacy_paths, legacy_metas if legacy_all_zip else None, dtype_arg, keep_patterns),
                normalized_dm,
                offload_store=offload_store,
                created_densor_tensors=created_densor_tensors,
                disk_offload_keys=disk_offload_keys,
                on_the_fly_modules=prep.on_the_fly_modules,
                ignore_mismatched_sizes=ignore_mismatched_sizes,
            )
            extra_placed.update(converted)
            key_targets: dict[str, ParsedDeviceTarget] = {}
            for ckpt_key, model_key in ckpt_to_model.items():
                tgt = resolve_key_target(model_key, normalized_dm)
                key_targets[ckpt_key] = tgt
                if tgt.kind == DeviceTargetKind.DISK:
                    disk_offload_keys.add(model_key)
            state = stream_load_legacy_checkpoint(
                legacy_paths,
                keys=list(ckpt_to_model.keys()),
                key_targets=key_targets,
                dtype=dtype_arg,
                keep_dtype_keys=keep_dtype_keys,
                keep_dtype_patterns=keep_patterns,
                offload_store=offload_store,
                metas=legacy_metas if legacy_all_zip else None,
            )

        state = {ckpt_to_model[ckpt_key]: tensor for ckpt_key, tensor in state.items()}
        missing, direct_mismatched = _assign_state_to_model(
            model,
            state,
            ignore_mismatched_sizes=ignore_mismatched_sizes,
        )
        mismatched.extend(direct_mismatched)
        if extra_placed:
            _otf_missing, _otf_unexpected = model.load_state_dict(extra_placed, strict=False, assign=True)
            # Recompute missing keys without the converted and on-the-fly quantized tensors.
            missing = [k for k in missing if k not in extra_placed]
        finalize_quantized_modules(model)
        missing = _finalize_loaded_model(
            model,
            missing,
            unexpected_keys=unexpected,
            disk_offload_keys=disk_offload_keys,
            normalized_device_map=normalized_dm,
            offload_buffers=offload_buffers,
        )
        if is_hetero or offload_store is not None:
            apply_heterogeneous_dispatch(
                model,
                normalized_dm,
                offload_store=offload_store,
                offload_dir=offload_folder,
                offload_buffers=offload_buffers,
            )
    except Exception:
        extra = [p.data for p in model.parameters()] + [b for b in model.buffers() if b is not None]
        extra.extend(created_densor_tensors)
        extra.extend(extra_placed.values())
        del model
        _cleanup_loaded_state(state, extra_tensors=extra)
        if offload_store is not None:
            offload_store.close()
        del extra
        raise

    if ckpt_names.transforms is not None:
        # save_pretrained of transformers reverts these entries, so that the saved names stay the same.
        model._weight_conversions = ckpt_names.transforms_for_save(plan.conversions)
    model.eval()
    model.config = config
    model.hf_device_map = dict(normalized_dm)

    can_generate = getattr(model, "can_generate", None)
    if callable(can_generate) and can_generate():
        gen_cls = getattr(transformers, "GenerationConfig", None)
        if gen_cls is not None and callable(getattr(gen_cls, "from_pretrained", None)):
            try:
                gen_kwargs: dict[str, Any] = {
                    "revision": revision,
                    "cache_dir": cache_dir,
                    "local_files_only": local_files_only,
                    "token": token,
                }
                if subfolder:
                    gen_kwargs["subfolder"] = subfolder
                model.generation_config = gen_cls.from_pretrained(pretrained_model_name_or_path, **gen_kwargs)
            except Exception as exc:
                logger.debug("Skipping optional generation_config.json load: %s", exc)

    if output_loading_info:
        return model, {
            "missing_keys": missing,
            "unexpected_keys": unexpected,
            "mismatched_keys": mismatched,
            "error_msgs": [],
        }
    return model


def load_and_assign_into_model(
    model: torch.nn.Module,
    source: str | Path | Sequence[str | Path],
    *,
    dtype: torch.dtype | str | None = None,
    prefetch: bool = False,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
    subfolder: str = "",
    variant: str | None = None,
    strict: bool = False,
    finalize: bool = False,
    device_map: Mapping[str, Any] | str | torch.device | None = None,
    offload_folder: str | os.PathLike[str] | None = None,
    offload_buffers: bool = False,
    http_range: bool = True,
    http_headers: Mapping[str, str] | None = None,
    scatter: SafetensorsScatterMode | str = SafetensorsScatterMode.AUTO,
    scatter_seed_worker: int | str | None = None,
) -> tuple[list[str], list[str]]:
    """Load safetensors (or legacy ``.bin``) directly into target devices and assign onto ``model``.

    Args:
        model: Model whose parameter/buffer keys should be populated (typically meta-initialized).
        source: Local file(s), directory, index, HTTP/S3 URL, or HF repo id.
        dtype: Optional dtype conversion.
        prefetch: Schedule Tier-2 read-ahead when ``True``.
        revision: Optional HuggingFace revision.
        cache_dir: Optional HuggingFace cache directory.
        local_files_only: Restrict HF resolution to cached files.
        token: Optional HuggingFace auth token.
        subfolder: Optional checkpoint subfolder.
        variant: Optional HuggingFace checkpoint variant.
        strict: Raise on missing/unexpected checkpoint keys when ``True``.
        finalize: Materialize missing buffers and ensure all tensors live on target devices when ``True``.
        device_map: Optional uniform or heterogeneous device map dict/string.
        offload_folder: Optional directory for ``"disk"``-offloaded tensors.
        offload_buffers: Also offload persistent buffers on disk-assigned modules when ``True``.
        http_range: Enable HTTP Range header parsing and worker byte-range reads.
        http_headers: Optional extra HTTP request headers.
        scatter: Fallback strategy for missing local shard files (``"auto"``, ``"p2p"``, or ``"controller"``).
        scatter_seed_worker: Optional seed worker index or name for controller-only P2P scatter.

    Returns:
        Tuple of ``(missing_keys, unexpected_keys)`` returned by ``load_state_dict``.

    Raises:
        ValueError: If ``strict=True`` and keys are missing/unexpected or shapes mismatch.
    """
    norm_dm = _normalize_hf_device_map_value(device_map) if device_map is not None else None
    is_hetero = norm_dm is not None and has_heterogeneous_targets(norm_dm)
    needs_disk = norm_dm is not None and any(
        parse_device_target(v).kind == DeviceTargetKind.DISK for v in norm_dm.values()
    )
    offload_store: DensorDiskOffloadStore | None = (
        DensorDiskOffloadStore(offload_folder=offload_folder) if needs_disk else None
    )

    is_legacy = False
    legacy_paths: list[Path] = []
    if isinstance(source, (str, Path, os.PathLike)):
        p = Path(os.fspath(source))
        if p.is_file() and p.suffix.lower() in (".bin", ".pt", ".pth"):
            is_legacy = True
            legacy_paths = [p]
    elif isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
        seq_paths = [Path(os.fspath(x)) for x in source]
        if seq_paths and all(x.suffix.lower() in (".bin", ".pt", ".pth") for x in seq_paths):
            is_legacy = True
            legacy_paths = seq_paths

    saved_params: list[tuple[torch.nn.Module, str, torch.nn.Parameter | None]] = []
    saved_buffers: list[tuple[torch.nn.Module, str, torch.Tensor | None]] = []
    for mod in model.modules():
        for pname, pval in mod._parameters.items():
            saved_params.append((mod, pname, pval))
        for bname, bval in mod._buffers.items():
            saved_buffers.append((mod, bname, bval))

    state: dict[str, torch.Tensor] = {}
    disk_offload_keys: set[str] = set()
    created_densor_tensors: list[torch.Tensor] = []
    converted: dict[str, torch.Tensor] = {}
    target_dtype_obj = _parse_dtype_arg(dtype)
    conversion_dm = norm_dm if norm_dm is not None else {"": f"{Backend.DENSOR}:0"}
    try:
        if is_legacy:
            legacy_metas, legacy_all_zip = inspect_legacy_checkpoint(legacy_paths)
            zip_metas = legacy_metas if legacy_all_zip else None
            plan = _plan_model_checkpoint(model, _legacy_checkpoint_keys(legacy_paths, zip_metas or []))
            ckpt_to_model, unexpected = plan.direct, plan.unexpected
            keep_patterns = _collect_keep_fp32_patterns(model, plan.targets_by_ckpt_key(), None)
            converted, _ = _load_converted_tensors(
                model,
                plan.conversions,
                _legacy_part_reader(legacy_paths, zip_metas, target_dtype_obj, keep_patterns),
                conversion_dm,
                offload_store=offload_store,
                created_densor_tensors=created_densor_tensors,
                disk_offload_keys=disk_offload_keys,
            )
            key_targets: dict[str, ParsedDeviceTarget] | None = None
            if norm_dm is not None:
                key_targets = {}
                for ckpt_k, model_k in ckpt_to_model.items():
                    tgt = resolve_key_target(model_k, norm_dm)
                    key_targets[ckpt_k] = tgt
                    if tgt.kind == DeviceTargetKind.DISK:
                        disk_offload_keys.add(model_k)
            state = stream_load_legacy_checkpoint(
                legacy_paths,
                keys=list(ckpt_to_model.keys()),
                key_targets=key_targets,
                dtype=dtype,
                keep_dtype_patterns=keep_patterns,
                offload_store=offload_store,
                metas=zip_metas,
            )
        else:
            _entries, info_map = _inspect_checkpoint_tensors(
                source,
                revision=revision,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                token=token,
                subfolder=subfolder,
                variant=variant,
                http_range=http_range,
                http_headers=http_headers,
            )
            plan = _plan_model_checkpoint(model, list(info_map))
            ckpt_to_model, unexpected = plan.direct, plan.unexpected
            needed_ckpt_keys = set(ckpt_to_model.keys())
            keep_patterns = _collect_keep_fp32_patterns(model, plan.targets_by_ckpt_key(), None)
            converted, _ = _load_converted_tensors(
                model,
                plan.conversions,
                _safetensors_part_reader(info_map, _entries, target_dtype_obj, keep_patterns),
                conversion_dm,
                offload_store=offload_store,
                created_densor_tensors=created_densor_tensors,
                disk_offload_keys=disk_offload_keys,
            )
            if not is_hetero or norm_dm is None:
                state = load_safetensors(
                    source,
                    dtype=dtype,
                    prefetch=prefetch,
                    revision=revision,
                    cache_dir=cache_dir,
                    local_files_only=local_files_only,
                    token=token,
                    subfolder=subfolder,
                    variant=variant,
                    keys=needed_ckpt_keys,
                    keep_dtype_patterns=keep_patterns or None,
                    http_range=http_range,
                    http_headers=http_headers,
                    scatter=scatter,
                    scatter_seed_worker=scatter_seed_worker,
                )
            else:
                densor_keys: list[str] = []
                key_worker_map: dict[str, int | str] = {}
                other_items: list[tuple[str, ParsedDeviceTarget]] = []
                disk_items: list[tuple[str, str]] = []
                for ckpt_k, model_k in ckpt_to_model.items():
                    tgt = resolve_key_target(model_k, norm_dm)
                    if tgt.kind == DeviceTargetKind.DENSOR:
                        densor_keys.append(ckpt_k)
                    elif tgt.kind == DeviceTargetKind.DENSOR_WORKER:
                        densor_keys.append(ckpt_k)
                        assert tgt.worker_spec is not None
                        key_worker_map[ckpt_k] = tgt.worker_spec
                    elif tgt.kind == DeviceTargetKind.DISK:
                        disk_items.append((ckpt_k, model_k))
                    else:
                        other_items.append((ckpt_k, tgt))
                if densor_keys:
                    state = load_safetensors(
                        source,
                        dtype=dtype,
                        prefetch=prefetch,
                        revision=revision,
                        cache_dir=cache_dir,
                        local_files_only=local_files_only,
                        token=token,
                        subfolder=subfolder,
                        variant=variant,
                        keys=densor_keys,
                        keep_dtype_patterns=keep_patterns or None,
                        key_worker_map=key_worker_map or None,
                        http_range=http_range,
                        http_headers=http_headers,
                        scatter=scatter,
                        scatter_seed_worker=scatter_seed_worker,
                    )
                for ckpt_k, tgt in other_items:
                    info = info_map[ckpt_k]
                    raw_t = _read_single_safetensors_tensor(ckpt_k, info, _entries)
                    keep_src = bool(keep_patterns) and any(pat in ckpt_k for pat in keep_patterns)
                    if (
                        target_dtype_obj is not None
                        and not keep_src
                        and raw_t.is_floating_point()
                        and (raw_t.dtype not in FP8_DTYPES or target_dtype_obj in FP8_DTYPES)
                    ):
                        raw_t = raw_t.to(dtype=target_dtype_obj)
                    dest = tgt.torch_device or torch.device(Backend.CPU)
                    state[ckpt_k] = raw_t.to(dest) if dest.type != Backend.CPU else raw_t
                for ckpt_k, model_k in disk_items:
                    assert offload_store is not None
                    info = info_map[ckpt_k]
                    src_dt = name_to_dtype(info.dtype_name)
                    keep_src = bool(keep_patterns) and any(pat in ckpt_k for pat in keep_patterns)
                    eff_dtype: torch.dtype | None = None
                    if (
                        target_dtype_obj is not None
                        and not keep_src
                        and src_dt.is_floating_point
                        and (src_dt not in FP8_DTYPES or target_dtype_obj in FP8_DTYPES)
                    ):
                        eff_dtype = target_dtype_obj
                    if info.path is None:
                        raise ValueError(f"Disk offload requires local safetensors file for {ckpt_k!r}")
                    offload_store.register_safetensors_ref(
                        model_k,
                        info.path,
                        ckpt_k,
                        info.shape,
                        src_dt,
                        target_dtype=eff_dtype,
                    )
                    disk_offload_keys.add(model_k)
                    state[ckpt_k] = torch.empty(info.shape, dtype=eff_dtype or src_dt, device=Backend.META)

        state = {**{ckpt_to_model[k]: tensor for k, tensor in state.items()}, **converted}
        missing, _mismatched = _assign_state_to_model(model, state)
        if finalize:
            missing = _finalize_loaded_model(
                model,
                missing,
                unexpected_keys=unexpected,
                disk_offload_keys=disk_offload_keys,
                normalized_device_map=norm_dm,
                offload_buffers=offload_buffers,
            )
            if is_hetero and norm_dm is not None:
                apply_heterogeneous_dispatch(
                    model,
                    norm_dm,
                    offload_store=offload_store,
                    offload_dir=offload_folder,
                    offload_buffers=offload_buffers,
                )
        if strict and (missing or unexpected):
            raise ValueError(
                "Strict checkpoint loading failed for densor:0: "
                f"missing={missing[:5]} unexpected={unexpected[:5]}"
            )
    except Exception:
        extra = [p.data for p in model.parameters()] + [b for b in model.buffers() if b is not None]
        extra.extend(created_densor_tensors)
        converted.clear()
        for mod, pname, pval in saved_params:
            mod._parameters[pname] = pval
        for mod, bname, bval in saved_buffers:
            mod._buffers[bname] = bval
        _cleanup_loaded_state(state, extra_tensors=extra)
        if offload_store is not None:
            offload_store.close()
        del extra
        raise
    return list(missing), unexpected


__all__ = [
    "SafetensorsTensorInfo",
    "load_and_assign_into_model",
    "load_safetensors",
    "parse_safetensors_header",
    "parse_safetensors_header_http",
    "prefetch_tensors",
    "resolve_safetensors_paths",
]
