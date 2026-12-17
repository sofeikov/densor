"""Controller-header-only parallel ``safetensors`` loader and HuggingFace hook."""

from __future__ import annotations

import gc
import importlib
import inspect
import json
import os
import struct
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from .enums import Backend, MemoryTier, RpcCommand, SafetensorsDtype
from .logging_utils import get_logger
from .protocol import FP8_DTYPES, dtype_to_name, name_to_dtype, normalize_dtype, pack_tensor
from .runtime import RUNTIME

logger = get_logger(__name__)

_SAFETENSORS_HEADER_PREFIX = struct.Struct("<Q")
_SAFETENSORS_HEADER_PREFIX_BYTES = _SAFETENSORS_HEADER_PREFIX.size
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024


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
    path: Path
    dtype_name: str
    shape: tuple[int, ...]
    data_offset: int


@dataclass(frozen=True)
class _ResolvedSafetensorsFile:
    """Resolved safetensors shard path with optional HuggingFace Hub coordinates."""

    path: Path
    source_root: Path | None = None
    hf_repo_id: str | None = None
    hf_revision: str | None = None
    hf_filename: str | None = None
    hf_local_files_only: bool = False


def _wire_dtype_from_safetensors(name: str, path: Path, tensor_name: str) -> str:
    """Map a ``safetensors`` JSON dtype name onto a densor wire dtype name.

    Args:
        name: Raw safetensors dtype token (for example ``"BF16"``).
        path: Source checkpoint file path for error messages.
        tensor_name: Tensor key for error messages.

    Returns:
        Canonical densor wire dtype string.

    Raises:
        ValueError: If the safetensors dtype token is unsupported.
    """
    try:
        wire = SafetensorsDtype[name.upper()].value
    except KeyError as exc:
        raise ValueError(f"Unsupported safetensors dtype {name!r} for {tensor_name!r} in {path}") from exc
    try:
        name_to_dtype(wire)
    except ValueError as exc:
        raise ValueError(f"Unsupported torch dtype for safetensors {name!r} in {path}") from exc
    return wire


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
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed safetensors JSON header in {p}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"Malformed safetensors header in {p}: expected JSON object")
    data_base = _SAFETENSORS_HEADER_PREFIX_BYTES + header_len
    infos: list[SafetensorsTensorInfo] = []
    for tensor_name, meta in header.items():
        if tensor_name == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"Invalid safetensors tensor entry {tensor_name!r} in {p}")
        raw_dtype = meta.get("dtype")
        raw_shape = meta.get("shape")
        raw_offsets = meta.get("data_offsets")
        if not isinstance(raw_dtype, str) or not isinstance(raw_shape, list) or not isinstance(raw_offsets, list):
            raise ValueError(f"Invalid safetensors tensor metadata for {tensor_name!r} in {p}")
        if len(raw_offsets) != 2:
            raise ValueError(f"Invalid data_offsets for {tensor_name!r} in {p}")
        for dim_val in raw_shape:
            if not isinstance(dim_val, int) or isinstance(dim_val, bool) or dim_val < 0:
                raise ValueError(f"Invalid safetensors shape dimension {dim_val!r} for {tensor_name!r} in {p}")
        for off_val in raw_offsets:
            if not isinstance(off_val, int) or isinstance(off_val, bool) or off_val < 0:
                raise ValueError(f"Invalid safetensors data offset {off_val!r} for {tensor_name!r} in {p}")
        dtype_name = _wire_dtype_from_safetensors(raw_dtype, p, str(tensor_name))
        dtype = name_to_dtype(dtype_name)
        shape = tuple(int(d) for d in raw_shape)
        start = int(raw_offsets[0])
        end = int(raw_offsets[1])
        expected = _compute_nbytes(shape, dtype)
        if start < 0 or end < start or end > file_size - data_base:
            raise ValueError(f"Out-of-range safetensors data offsets [{start}, {end}) for {tensor_name!r} in {p}")
        if end - start != expected:
            raise ValueError(
                f"Safetensors byte length mismatch for {tensor_name!r} in {p}: "
                f"offsets span {end - start} bytes, expected {expected}"
            )
        infos.append(
            SafetensorsTensorInfo(
                name=str(tensor_name),
                path=p,
                dtype_name=dtype_name,
                shape=shape,
                data_offset=data_base + start,
            )
        )
    infos.sort(key=lambda info: info.data_offset)
    return p, infos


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
        is_hf_blob_symlink = (
            cand.is_symlink()
            and cand_resolved.parent.name == "blobs"
            and index_path.parent.parent.name == "snapshots"
        )
        if not cand_resolved.is_relative_to(base_resolved) and not is_hf_blob_symlink:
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


def _resolve_safetensors_entries(
    source: str | Path | os.PathLike[str] | Sequence[str | Path | os.PathLike[str]],
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
    subfolder: str = "",
    variant: str | None = None,
) -> list[_ResolvedSafetensorsFile]:
    """Resolve local files, directories, indexes, or an HF repo id with HF coordinates.

    Args:
        source: Single file, directory, index file, sequence of files, or HuggingFace repo id.
        revision: Optional HuggingFace revision.
        cache_dir: Optional HuggingFace cache directory.
        local_files_only: Restrict HuggingFace resolution to already-cached files.
        token: Optional HuggingFace auth token.
        subfolder: Optional checkpoint subfolder inside a local directory or HF repo.
        variant: Optional HuggingFace checkpoint variant name.

    Returns:
        Ordered list of :class:`_ResolvedSafetensorsFile` entries.

    Raises:
        FileNotFoundError: If no safetensors files can be resolved.
        ValueError: If a local file is not a safetensors file or an index is invalid.
        RuntimeError: If a non-existent repo id requires ``huggingface_hub`` and it is missing.
        TypeError: If ``source`` has an unsupported type.
    """
    if isinstance(source, (str, Path, os.PathLike)):
        raw = str(os.fspath(source))
        p = Path(raw).expanduser()
        if p.exists():
            abs_p = Path(os.path.abspath(str(p)))
            if abs_p.is_dir():
                dir_files = _resolve_directory_safetensors(abs_p, subfolder=subfolder, variant=variant)
                return [_ResolvedSafetensorsFile(path=f, source_root=abs_p) for f in dir_files]
            if abs_p.suffix.lower() == ".json":
                return [
                    _ResolvedSafetensorsFile(path=f, source_root=abs_p.parent)
                    for f in _files_from_index(abs_p)
                ]
            if abs_p.is_file():
                if abs_p.suffix.lower() != ".safetensors":
                    raise ValueError(f"Not a safetensors file: {p}")
                return [_ResolvedSafetensorsFile(path=abs_p, source_root=abs_p.parent)]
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
        entries: list[_ResolvedSafetensorsFile] = []
        for f in hf_files:
            try:
                rel_name = f.relative_to(snapshot).as_posix()
            except ValueError:
                rel_name = f.name
            entries.append(
                _ResolvedSafetensorsFile(
                    path=f,
                    source_root=snapshot,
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
        ValueError: If a local file is not a safetensors file or an index is invalid.
    """
    return [
        entry.path
        for entry in _resolve_safetensors_entries(
            source,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            token=token,
            subfolder=subfolder,
            variant=variant,
        )
    ]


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
        Path string sent to the worker in ``LOAD_SHARDS``.
    """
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


def _dispatch_load_chunks(
    cluster: Any,
    pending: list[tuple[int, int, dict[str, Any], Path]],
    chunk_size: int,
    tier2_sids: dict[int, list[int]],
) -> None:
    """Dispatch queued shard load descriptors in bounded per-worker RPC chunks.

    Args:
        cluster: Active cluster client.
        pending: List of ``(worker_idx, shard_id, descriptor, controller_local_path)``.
        chunk_size: Maximum shard descriptors per ``LOAD_SHARDS`` RPC.
        tier2_sids: Mapping accumulating Tier-2 shard IDs per worker for optional prefetch.

    Raises:
        RuntimeError: If a worker returns an unexpected ``LOAD_SHARDS`` result count.
    """
    by_worker: dict[int, list[tuple[int, dict[str, Any], Path]]] = {}
    for w_idx, sid, desc, local_path in pending:
        by_worker.setdefault(w_idx, []).append((sid, desc, local_path))
    step = max(1, int(chunk_size))
    max_len = max((len(v) for v in by_worker.values()), default=0)
    missing_shards: list[tuple[int, dict[str, Any], Path]] = []

    for offset in range(0, max_len, step):
        items: list[tuple[int, dict[str, Any], bytes]] = []
        chunk_entries: dict[int, list[tuple[int, dict[str, Any], Path]]] = {}
        for w_idx, entries in by_worker.items():
            sub = entries[offset : offset + step]
            if not sub:
                continue
            chunk_entries[w_idx] = sub
            items.append((w_idx, {"cmd": RpcCommand.LOAD_SHARDS, "shards": [d for _, d, _ in sub]}, b""))
        if not items:
            continue
        try:
            responses: list[tuple[dict[str, Any], bytes]] = cluster.call_rpc(
                items, op_name="densor::load_safetensors"
            )
        except Exception as exc:
            err_msg = str(exc)
            if "FileNotFoundError" not in err_msg and "No such file" not in err_msg:
                raise
            # Fall back per-worker so workers with missing files stream slices while others succeed.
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
                    missing_shards.append((w_idx, desc, local_path))
                    continue
                res_tier = MemoryTier(str(res["tier"]))
                _update_shard_tier(int(desc["storage_id"]), sid, res_tier)
                if res_tier == MemoryTier.TIER2:
                    tier2_sids.setdefault(w_idx, []).append(sid)

    if missing_shards:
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
    worker_path_map: Mapping[int | str, str | tuple[str, str]] | None = None,
) -> dict[str, torch.Tensor]:
    """Load ``safetensors`` weights directly from worker-local files into densor shards.

    The controller reads only each file's JSON header and dispatches byte-range
    descriptors to workers; no tensor payload bytes traverse controller RAM. When a
    remote worker lacks local access to a file (and has no HuggingFace coordinates or
    ``worker_path_map`` match), the controller falls back to streaming only that
    worker's assigned tensor slices via ``PUT`` one slice at a time.

    Args:
        source: Local safetensors file, directory, index JSON, sequence of files, or HF repo id.
        device: Target device string or ``torch.device`` (must be a ``densor`` device).
        dtype: Optional target dtype conversion for floating-point (non-FP8) tensors.
        tier: Optional target memory tier (``"tier0"``, ``"tier1"``, ``"tier2"``, or ``"auto"``).
        prefetch: Schedule Tier-2 shards for asynchronous read-ahead into Tier-1 when ``True``.
        revision: Optional HuggingFace revision.
        cache_dir: Optional HuggingFace cache directory.
        local_files_only: Restrict HuggingFace resolution to cached files.
        token: Optional HuggingFace auth token.
        subfolder: Optional checkpoint subfolder inside a directory or HF repo.
        variant: Optional HuggingFace checkpoint variant name.
        chunk_size: Maximum shard descriptors per ``LOAD_SHARDS`` RPC.
        keys: Optional collection of tensor names to load; all other tensors are skipped.
        keep_dtype_patterns: Optional tensor-name substrings (or exact names) excluded from
            ``dtype`` conversion so matched tensors retain their checkpoint dtype.
        worker_path_map: Optional per-worker path or prefix remapping table keyed by worker
            index or worker name (values may be ``dst_path`` or ``(src_prefix, dst_prefix)``).

    Returns:
        Ordered dictionary mapping tensor names to newly provisioned ``densor`` tensors.

    Raises:
        ValueError: If ``device`` is not a densor device, ``tier`` is invalid, or headers are malformed.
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

    try:
        for file_entry in file_entries:
            _, infos = parse_safetensors_header(file_entry.path)
            pending: list[tuple[int, int, dict[str, Any], Path]] = []
            for info in infos:
                if info.name in seen_names:
                    raise ValueError(f"Duplicate tensor name {info.name!r} across safetensors shards")
                seen_names.add(info.name)
                if key_filter is not None and info.name not in key_filter:
                    continue
                src_dtype = name_to_dtype(info.dtype_name)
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
                        "storage_id": entry.storage_id,
                        "session_id": RUNTIME.session_id,
                        "owner_pid": owner_pid,
                    }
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
                _dispatch_load_chunks(cluster, pending, chunk_size, tier2_sids)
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
    """Reject models declaring unsupported HuggingFace weight conversions.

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


def _plan_checkpoint_key_alignment(
    model: torch.nn.Module,
    ckpt_keys: Collection[str],
) -> tuple[dict[str, str], list[str]]:
    """Align checkpoint tensor names to ``model.state_dict()`` using ``base_model_prefix``.

    Args:
        model: Target model whose state dict defines expected parameter/buffer keys.
        ckpt_keys: Tensor keys found in the checkpoint headers or loaded state dict.

    Returns:
        Tuple of ``(ckpt_to_model_key, unexpected_ckpt_keys)``.
    """
    model_keys = set(model.state_dict().keys())
    raw_prefix = str(getattr(model, "base_model_prefix", "") or "").strip(".")
    dot_prefix = f"{raw_prefix}." if raw_prefix else ""
    model_has_prefix = bool(dot_prefix) and any(k.startswith(dot_prefix) for k in model_keys)
    ckpt_has_prefix = bool(dot_prefix) and any(k.startswith(dot_prefix) for k in ckpt_keys)

    ckpt_to_model: dict[str, str] = {}
    used_model_keys: set[str] = set()
    unexpected: list[str] = []

    for ckpt_key in ckpt_keys:
        if dot_prefix and ckpt_has_prefix and not model_has_prefix:
            candidate = ckpt_key[len(dot_prefix) :] if ckpt_key.startswith(dot_prefix) else ckpt_key
        elif dot_prefix and model_has_prefix and not ckpt_has_prefix:
            if ckpt_key in model_keys and f"{dot_prefix}{ckpt_key}" not in model_keys:
                candidate = ckpt_key
            else:
                candidate = f"{dot_prefix}{ckpt_key}"
        else:
            candidate = ckpt_key

        if candidate in model_keys and candidate not in used_model_keys:
            ckpt_to_model[ckpt_key] = candidate
            used_model_keys.add(candidate)
        else:
            unexpected.append(ckpt_key)
    return ckpt_to_model, unexpected


def _inspect_checkpoint_keys(
    source: str | Path | os.PathLike[str] | Sequence[str | Path | os.PathLike[str]],
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
    subfolder: str = "",
    variant: str | None = None,
) -> tuple[list[_ResolvedSafetensorsFile], list[str]]:
    """Resolve checkpoint files and collect tensor names from headers only.

    Args:
        source: Local file(s), directory, index JSON, or HuggingFace repo id.
        revision: Optional HuggingFace revision.
        cache_dir: Optional HuggingFace cache directory.
        local_files_only: Restrict HuggingFace resolution to cached files.
        token: Optional HuggingFace auth token.
        subfolder: Optional checkpoint subfolder.
        variant: Optional HuggingFace checkpoint variant name.

    Returns:
        Tuple of ``(resolved_entries, ordered_tensor_names)``.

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
    )
    keys: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        _, infos = parse_safetensors_header(entry.path)
        for info in infos:
            if info.name in seen:
                raise ValueError(f"Duplicate tensor name {info.name!r} across safetensors shards")
            seen.add(info.name)
            keys.append(info.name)
    return entries, keys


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


def _finalize_loaded_model(model: torch.nn.Module, missing_keys: Collection[str] = ()) -> list[str]:
    """Tie weights, initialize non-persistent buffers, and ensure all tensors live on densor.

    Args:
        model: Model whose checkpoint weights have already been assigned.
        missing_keys: Initial missing state-dict keys reported before tying weights.

    Returns:
        Pruned list of missing keys after ``tie_weights()``.

    Raises:
        RuntimeError: If missing parameters/persistent buffers remain on ``meta`` or if
            buffer initialization fails.
    """
    densor_device = torch.device(f"{Backend.DENSOR}:0")
    cpu_device = torch.device(Backend.CPU)
    _mark_hf_initialized(model)

    missing_set = set(missing_keys)
    _invoke_tie_weights(model, missing_set)
    _mark_hf_initialized(model)

    remaining_meta_params = [name for name, param in model.named_parameters() if param.device.type == Backend.META]
    if remaining_meta_params:
        raise RuntimeError(
            "Missing checkpoint parameter(s) remained on meta device after loading and tie_weights(): "
            f"{remaining_meta_params[:10]}"
        )

    placeholders: list[tuple[torch.nn.Module, str, torch.Tensor]] = []
    for module in model.modules():
        non_persistent = getattr(module, "_non_persistent_buffers_set", set())
        for buf_name, buf in list(module._buffers.items()):
            if buf is None or buf.device.type != Backend.META:
                continue
            if buf_name not in non_persistent:
                raise RuntimeError(
                    f"Missing persistent buffer {buf_name!r} remained on meta device after loading"
                )
            placeholder = torch.empty(tuple(buf.shape), dtype=buf.dtype, device=densor_device)
            module._buffers[buf_name] = placeholder
            placeholders.append((module, buf_name, placeholder))

    init_fn = getattr(model, "initialize_weights", None)
    if not callable(init_fn):
        init_fn = getattr(model, "init_weights", None)
    if callable(init_fn):
        try:
            with torch.no_grad():
                init_fn()
        except Exception as exc:
            if placeholders:
                logger.error("HuggingFace weight/buffer initialization failed during direct load: %s", exc)
                raise
            logger.debug("HuggingFace initialize_weights failed during direct load: %s", exc)

    for module, buf_name, placeholder in placeholders:
        if module._buffers.get(buf_name) is not placeholder:
            continue
        if _recompute_rope_inv_freq(module, buf_name, cpu_device, densor_device):
            continue
        reset_fn = getattr(module, "reset_parameters", None)
        if callable(reset_fn) and not list(module.parameters(recurse=False)):
            reset_fn()
            continue
        init_mod_fn = getattr(model, "_init_weights", None)
        if callable(init_mod_fn):
            init_mod_fn(module)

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
    return [k for k in missing_keys if k in missing_set]


def _assign_state_to_model(
    model: torch.nn.Module,
    state: dict[str, torch.Tensor],
    *,
    ignore_mismatched_sizes: bool = False,
) -> tuple[list[str], list[str], list[str]]:
    """Assign directly loaded state dict tensors onto a model skeleton.

    Args:
        model: Target model (typically meta-initialized).
        state: Directly loaded densor tensor mapping.
        ignore_mismatched_sizes: Skip shape-mismatched keys when ``True``.

    Returns:
        Tuple of ``(missing_keys, unexpected_keys, mismatched_keys)``.

    Raises:
        ValueError: If a shape mismatches and ``ignore_mismatched_sizes`` is ``False``,
            or if the model declares unsupported checkpoint conversions.
    """
    _validate_model_for_direct_load(model)
    model_state = model.state_dict()
    ckpt_to_model, unexpected = _plan_checkpoint_key_alignment(model, list(state.keys()))
    filtered: dict[str, torch.Tensor] = {}
    mismatched: list[str] = []
    for ckpt_key, model_key in ckpt_to_model.items():
        tensor = state[ckpt_key]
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
    missing, missing_unexpected = model.load_state_dict(filtered, strict=False, assign=True)
    unexpected.extend(missing_unexpected)
    return list(missing), unexpected, mismatched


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
        ValueError: If quantization, offloading, non-safetensors, GGUF, state_dict, or
            PEFT adapter options are requested.
    """
    if kwargs.get("state_dict") is not None:
        raise ValueError(
            "densor direct device_map loading does not support state_dict=...; "
            "pass a safetensors checkpoint path or remove state_dict"
        )
    if kwargs.get("use_safetensors") is False:
        raise ValueError(
            "densor direct device_map loading requires safetensors checkpoints (use_safetensors=False is not supported)"
        )
    if kwargs.get("gguf_file") is not None:
        raise ValueError("densor direct device_map loading does not support GGUF checkpoints (gguf_file=...)")
    if kwargs.get("quantization_config") is not None:
        raise ValueError(
            "densor direct device_map loading does not support quantization_config=...; "
            "load without device_map='densor:0' or use an unquantized checkpoint"
        )
    if kwargs.get("load_in_4bit") or kwargs.get("load_in_8bit"):
        raise ValueError("densor direct device_map loading does not support load_in_4bit/load_in_8bit quantization")
    if kwargs.get("offload_folder") is not None:
        raise ValueError("densor direct device_map loading does not support offload_folder=...")
    for offload_flag in ("offload_state_dict", "offload_buffers"):
        if kwargs.get(offload_flag):
            raise ValueError(f"densor direct device_map loading does not support {offload_flag}=True")
    if kwargs.get("weight_conversions"):
        raise ValueError("densor direct device_map loading does not support weight_conversions=...")

    raw = str(os.fspath(pretrained_model_name_or_path))
    local_root = Path(raw).expanduser()
    local_base = local_root / subfolder if subfolder else local_root
    if local_base.is_dir() and (local_base / "adapter_config.json").is_file():
        raise ValueError(
            "densor direct device_map loading does not support PEFT adapter checkpoints (adapter_config.json)"
        )


def _normalize_hf_device_map_value(device_map: Any) -> dict[str, str]:
    """Normalize a densor device_map argument to canonical ``"densor:0"`` dictionary form.

    Args:
        device_map: String, ``torch.device``, dict device map, or ``None``.

    Returns:
        Normalized ``{key: "densor:0"}`` dictionary.
    """
    densor_str = f"{Backend.DENSOR}:0"
    if isinstance(device_map, dict) and device_map:
        return {str(k): densor_str for k in device_map}
    return {"": densor_str}


def _from_pretrained_direct(
    cls: Any,
    pretrained_model_name_or_path: str | os.PathLike[str],
    *model_args: Any,
    **kwargs: Any,
) -> Any:
    """Load a HuggingFace model with meta-device skeleton and direct worker safetensors.

    Args:
        cls: Target ``PreTrainedModel`` subclass.
        pretrained_model_name_or_path: Local checkpoint directory or HF repo id.
        *model_args: Extra positional ``from_pretrained`` arguments.
        **kwargs: ``from_pretrained`` keyword arguments.

    Returns:
        Instantiated model whose parameters are densor tensors on ``densor:0``, or
        ``(model, loading_info)`` when ``output_loading_info=True``.

    Raises:
        ValueError: If unsupported direct-loading options are supplied or shapes mismatch.
    """
    transformers: Any = importlib.import_module("transformers")
    subfolder = str(kwargs.get("subfolder") or "")
    _validate_direct_from_pretrained_kwargs(pretrained_model_name_or_path, subfolder, kwargs)

    variant = kwargs.get("variant")
    trust_remote_code = bool(kwargs.get("trust_remote_code", False))
    revision = kwargs.get("revision")
    cache_dir = kwargs.get("cache_dir")
    local_files_only = bool(kwargs.get("local_files_only", False))
    token = kwargs.get("token")
    code_revision = kwargs.get("code_revision")
    raw_dtype = kwargs.get("dtype") if kwargs.get("dtype") is not None else kwargs.get("torch_dtype")
    dtype_arg = _parse_dtype_arg(raw_dtype)
    ignore_mismatched_sizes = bool(kwargs.get("ignore_mismatched_sizes", False))
    output_loading_info = bool(kwargs.get("output_loading_info", False))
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
    if getattr(config, "quantization_config", None) is not None:
        raise ValueError(
            "densor direct device_map loading does not support quantized models (config.quantization_config is set); "
            "load without device_map='densor:0' or use an unquantized checkpoint"
        )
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
    _validate_model_for_direct_load(model)

    variant_str = str(variant) if variant is not None else None
    resolved_entries, ckpt_keys = _inspect_checkpoint_keys(
        pretrained_model_name_or_path,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
        subfolder=subfolder,
        variant=variant_str,
    )
    for entry in resolved_entries:
        if (entry.path.parent / "adapter_config.json").is_file() or (
            entry.source_root is not None and (entry.source_root / "adapter_config.json").is_file()
        ):
            raise ValueError(
                "densor direct device_map loading does not support PEFT adapter checkpoints (adapter_config.json)"
            )

    ckpt_to_model, header_unexpected = _plan_checkpoint_key_alignment(model, ckpt_keys)
    needed_ckpt_keys = set(ckpt_to_model.keys())
    keep_patterns = _collect_keep_fp32_patterns(model, ckpt_to_model, kwargs.get("keep_in_fp32_modules"))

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
    try:
        missing, assign_unexpected, mismatched = _assign_state_to_model(
            model,
            state,
            ignore_mismatched_sizes=ignore_mismatched_sizes,
        )
        missing = _finalize_loaded_model(model, missing)
    except Exception:
        extra = [p.data for p in model.parameters()] + [b for b in model.buffers() if b is not None]
        del model
        _cleanup_loaded_state(state, extra_tensors=extra)
        del extra
        raise

    unexpected = list(dict.fromkeys([*header_unexpected, *assign_unexpected]))
    model.eval()
    model.config = config
    model.hf_device_map = _normalize_hf_device_map_value(kwargs.get("device_map"))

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
) -> tuple[list[str], list[str]]:
    """Load safetensors directly into worker shards and assign them onto an existing model.

    Args:
        model: Model whose parameter/buffer keys should be populated (typically meta-initialized).
        source: Local file(s), directory, index, or HF repo id.
        dtype: Optional dtype conversion.
        prefetch: Schedule Tier-2 read-ahead when ``True``.
        revision: Optional HuggingFace revision.
        cache_dir: Optional HuggingFace cache directory.
        local_files_only: Restrict HF resolution to cached files.
        token: Optional HuggingFace auth token.
        subfolder: Optional checkpoint subfolder.
        variant: Optional HuggingFace checkpoint variant.
        strict: Raise on missing/unexpected checkpoint keys when ``True``.
        finalize: Materialize missing buffers and ensure all tensors live on densor when ``True``.

    Returns:
        Tuple of ``(missing_keys, unexpected_keys)`` returned by ``load_state_dict``.

    Raises:
        ValueError: If ``strict=True`` and keys are missing/unexpected or shapes mismatch.
    """
    _validate_model_for_direct_load(model)
    _, ckpt_keys = _inspect_checkpoint_keys(
        source,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
        subfolder=subfolder,
        variant=variant,
    )
    ckpt_to_model, header_unexpected = _plan_checkpoint_key_alignment(model, ckpt_keys)
    needed_ckpt_keys = set(ckpt_to_model.keys())
    keep_patterns = _collect_keep_fp32_patterns(model, ckpt_to_model, None)

    saved_params: list[tuple[torch.nn.Module, str, torch.nn.Parameter | None]] = []
    saved_buffers: list[tuple[torch.nn.Module, str, torch.Tensor | None]] = []
    for mod in model.modules():
        for pname, pval in mod._parameters.items():
            saved_params.append((mod, pname, pval))
        for bname, bval in mod._buffers.items():
            saved_buffers.append((mod, bname, bval))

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
    )
    try:
        missing, assign_unexpected, _mismatched = _assign_state_to_model(model, state)
        if finalize:
            missing = _finalize_loaded_model(model, missing)
        unexpected = list(dict.fromkeys([*header_unexpected, *assign_unexpected]))
        if strict and (missing or unexpected):
            raise ValueError(
                "Strict checkpoint loading failed for densor:0: "
                f"missing={missing[:5]} unexpected={unexpected[:5]}"
            )
    except Exception:
        extra = [p.data for p in model.parameters()] + [b for b in model.buffers() if b is not None]
        for mod, pname, pval in saved_params:
            mod._parameters[pname] = pval
        for mod, bname, bval in saved_buffers:
            mod._buffers[bname] = bval
        _cleanup_loaded_state(state, extra_tensors=extra)
        del extra
        raise
    return list(missing), unexpected


__all__ = [
    "SafetensorsTensorInfo",
    "load_and_assign_into_model",
    "load_safetensors",
    "parse_safetensors_header",
    "prefetch_tensors",
    "resolve_safetensors_paths",
]
