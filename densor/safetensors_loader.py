"""Controller-header-only parallel ``safetensors`` loader and HuggingFace hook."""

from __future__ import annotations

import importlib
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


def _resolve_safetensors_entries(
    source: str | Path | os.PathLike[str] | Sequence[str | Path | os.PathLike[str]],
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
) -> list[_ResolvedSafetensorsFile]:
    """Resolve local files, directories, indexes, or an HF repo id with HF coordinates.

    Args:
        source: Single file, directory, index file, sequence of files, or HuggingFace repo id.
        revision: Optional HuggingFace revision.
        cache_dir: Optional HuggingFace cache directory.
        local_files_only: Restrict HuggingFace resolution to already-cached files.
        token: Optional HuggingFace auth token.

    Returns:
        Ordered list of :class:`_ResolvedSafetensorsFile` entries.

    Raises:
        FileNotFoundError: If no safetensors files can be resolved.
        RuntimeError: If a non-existent path requires ``huggingface_hub`` and it is missing.
        TypeError: If ``source`` has an unsupported type.
    """
    if isinstance(source, (str, Path, os.PathLike)):
        raw = str(os.fspath(source))
        p = Path(raw).expanduser()
        if p.exists():
            abs_p = Path(os.path.abspath(str(p)))
            if abs_p.is_dir():
                index_path = abs_p / "model.safetensors.index.json"
                if index_path.is_file():
                    return [_ResolvedSafetensorsFile(path=f, source_root=abs_p) for f in _files_from_index(index_path)]
                direct = abs_p / "model.safetensors"
                if direct.is_file():
                    return [_ResolvedSafetensorsFile(path=direct, source_root=abs_p)]
                files = sorted(abs_p.glob("*.safetensors"))
                if not files:
                    raise FileNotFoundError(f"No .safetensors files found in directory {p}")
                return [_ResolvedSafetensorsFile(path=f, source_root=abs_p) for f in files]
            if abs_p.suffix.lower() == ".json":
                return [
                    _ResolvedSafetensorsFile(path=f, source_root=abs_p.parent)
                    for f in _files_from_index(abs_p)
                ]
            if abs_p.is_file():
                return [_ResolvedSafetensorsFile(path=abs_p, source_root=abs_p.parent)]
        try:
            huggingface_hub: Any = importlib.import_module("huggingface_hub")
        except ImportError as exc:
            raise RuntimeError(
                f"Path {raw!r} does not exist locally and huggingface_hub is required to resolve repo ids"
            ) from exc
        snapshot = Path(
            huggingface_hub.snapshot_download(
                repo_id=raw,
                revision=revision,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
                allow_patterns=["*.safetensors", "model.safetensors.index.json"],
                local_files_only=local_files_only,
                token=token,
            )
        )
        index_path = snapshot / "model.safetensors.index.json"
        if index_path.is_file():
            hf_files = _files_from_index(index_path)
        elif (snapshot / "model.safetensors").is_file():
            hf_files = [snapshot / "model.safetensors"]
        else:
            hf_files = sorted(snapshot.glob("*.safetensors"))
            if not hf_files:
                raise FileNotFoundError(f"No safetensors weights found for repo {raw!r}")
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
) -> list[Path]:
    """Resolve local files, directories, indexes, or a HuggingFace repo id to safetensors shards.

    Args:
        source: Single file, directory, index file, sequence of files, or HuggingFace repo id.
        revision: Optional HuggingFace revision.
        cache_dir: Optional HuggingFace cache directory.
        local_files_only: Restrict HuggingFace resolution to already-cached files.
        token: Optional HuggingFace auth token.

    Returns:
        Ordered list of local ``.safetensors`` file paths.

    Raises:
        FileNotFoundError: If no safetensors files can be resolved.
    """
    return [
        entry.path
        for entry in _resolve_safetensors_entries(
            source,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            token=token,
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
    chunk_size: int = 512,
    keys: Collection[str] | None = None,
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
        chunk_size: Maximum shard descriptors per ``LOAD_SHARDS`` RPC.
        keys: Optional collection of tensor names to load; all other tensors are skipped.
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
    file_entries = _resolve_safetensors_entries(
        source,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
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
                if (
                    target_dtype is not None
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


def _is_densor_device_spec(spec: Any) -> bool:
    """Return whether a device/device_map specification targets ``densor``.

    Args:
        spec: Device string, ``torch.device``, or device map dictionary/value.

    Returns:
        ``True`` when the specification targets a ``densor`` device.
    """
    if isinstance(spec, torch.device):
        return spec.type == Backend.DENSOR
    if isinstance(spec, str):
        return spec.strip().lower().startswith(Backend.DENSOR)
    if isinstance(spec, dict):
        return any(_is_densor_device_spec(v) for v in spec.values())
    return False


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


def _from_pretrained_direct(
    cls: Any,
    pretrained_model_name_or_path: str | os.PathLike[str],
    *model_args: Any,
    **kwargs: Any,
) -> Any:
    # Optional dependency imported lazily to keep densor import lightweight.
    """Load a HuggingFace model with meta-device skeleton and direct worker safetensors.

    Args:
        cls: Target ``PreTrainedModel`` subclass.
        pretrained_model_name_or_path: Local checkpoint directory or HF repo id.
        *model_args: Extra positional ``from_pretrained`` arguments.
        **kwargs: ``from_pretrained`` keyword arguments.

    Returns:
        Instantiated model whose parameters are densor tensors on ``densor:0``.
    """
    transformers: Any = importlib.import_module("transformers")
    trust_remote_code = bool(kwargs.get("trust_remote_code", False))
    revision = kwargs.get("revision")
    cache_dir = kwargs.get("cache_dir")
    local_files_only = bool(kwargs.get("local_files_only", False))
    token = kwargs.get("token")
    dtype_arg = _parse_dtype_arg(kwargs.get("dtype", kwargs.get("torch_dtype")))
    config_arg = kwargs.get("config")
    if config_arg is None:
        config = transformers.AutoConfig.from_pretrained(
            pretrained_model_name_or_path,
            revision=revision,
            cache_dir=cache_dir,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
            token=token,
        )
    elif isinstance(config_arg, str):
        config = transformers.AutoConfig.from_pretrained(
            config_arg,
            revision=revision,
            cache_dir=cache_dir,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
            token=token,
        )
    else:
        config = config_arg

    init_kwargs: dict[str, Any] = {}
    for key in ("attn_implementation", "use_cache", "sliding_window"):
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
    model_keys = set(model.state_dict().keys())
    state = load_safetensors(
        pretrained_model_name_or_path,
        dtype=dtype_arg,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
        keys=model_keys,
    )
    filtered = {k: v for k, v in state.items() if k in model_keys}
    missing, unexpected = model.load_state_dict(filtered, strict=False, assign=True)
    _ = missing, unexpected
    # Mark directly loaded params/buffers so missing-key initialization leaves them untouched.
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
    if hasattr(model, "tie_weights"):
        try:
            model.tie_weights()
        except Exception:
            pass
    # Materialize any remaining meta parameters/buffers on CPU, then let HF initialize them
    # (for example rotary embedding inv_freq non-persistent buffers).
    for module in model.modules():
        for param_name, param in list(module._parameters.items()):
            if param is not None and param.device.type == Backend.META:
                module._parameters[param_name] = torch.nn.Parameter(
                    torch.empty_like(param, device=Backend.CPU),
                    requires_grad=param.requires_grad,
                )
        for buf_name, buf in list(module._buffers.items()):
            if buf is not None and buf.device.type == Backend.META:
                module._buffers[buf_name] = torch.empty_like(buf, device=Backend.CPU)
    initialize_weights = getattr(model, "initialize_weights", None)
    if callable(initialize_weights):
        try:
            initialize_weights()
        except Exception:
            pass
    if hasattr(model, "tie_weights"):
        try:
            model.tie_weights()
        except Exception:
            pass
    model.eval()
    model.config = config
    return model


def install_transformers_from_pretrained_hook() -> bool:
    """Install an idempotent hook routing densor-targeted ``from_pretrained`` through meta+safetensors.

    Returns:
        ``True`` when the hook is installed (or was already installed), ``False`` if
        ``transformers`` cannot be imported.
    """
    try:
        transformers_mod: Any = importlib.import_module("transformers")
    except ImportError:
        return False
    PreTrainedModel: Any = transformers_mod.PreTrainedModel
    current = PreTrainedModel.__dict__.get("from_pretrained")
    if current is not None and getattr(current, "_densor_safetensors_hook", False):
        return True
    if isinstance(current, classmethod):
        orig_func = current.__func__
    else:
        orig_func = PreTrainedModel.from_pretrained

    def _wrapped_from_pretrained(
        cls: Any,
        pretrained_model_name_or_path: str | os.PathLike[str],
        *model_args: Any,
        **kwargs: Any,
    ) -> Any:
        """Route densor-targeted ``from_pretrained`` calls through direct loading.

        Args:
            cls: Target ``PreTrainedModel`` subclass.
            pretrained_model_name_or_path: Local checkpoint directory or HF repo id.
            *model_args: Extra positional arguments.
            **kwargs: Keyword arguments forwarded to the original loader or direct loader.

        Returns:
            Loaded model instance.
        """
        target = kwargs.get("device_map")
        if target is None:
            target = kwargs.get("torch_device")
        if target is None:
            target = kwargs.get("device")
        if not _is_densor_device_spec(target):
            return orig_func(cls, pretrained_model_name_or_path, *model_args, **kwargs)
        return _from_pretrained_direct(cls, pretrained_model_name_or_path, *model_args, **kwargs)

    wrapped = classmethod(_wrapped_from_pretrained)
    vars(_wrapped_from_pretrained)["_densor_safetensors_hook"] = True
    PreTrainedModel.from_pretrained = wrapped
    logger.debug("Installed transformers from_pretrained hook for densor safetensors loading")
    return True


def from_pretrained(
    pretrained_model_name_or_path: str | os.PathLike[str],
    *model_args: Any,
    model_cls: Any | None = None,
    device: str | torch.device = f"{Backend.DENSOR}:0",
    dtype: torch.dtype | str | None = None,
    **kwargs: Any,
) -> Any:
    """Load a HuggingFace model directly into ``densor:0`` without controller checkpoint RAM.

    Args:
        pretrained_model_name_or_path: Local checkpoint directory or HuggingFace repo id.
        *model_args: Extra positional arguments forwarded to model construction.
        model_cls: Optional model class (defaults to ``transformers.AutoModelForCausalLM``).
        device: Densor target device string inserted as ``device_map``.
        dtype: Optional dtype conversion passed as ``dtype``/``torch_dtype``.
        **kwargs: Additional ``from_pretrained`` keyword arguments.

    Returns:
        Instantiated model whose weights live directly on densor workers.
    """
    install_transformers_from_pretrained_hook()
    if model_cls is None:
        transformers_mod: Any = importlib.import_module("transformers")
        model_cls = transformers_mod.AutoModelForCausalLM
    kwargs.setdefault("device_map", device)
    if dtype is not None and "dtype" not in kwargs and "torch_dtype" not in kwargs:
        kwargs["dtype"] = dtype
    return model_cls.from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)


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

    Returns:
        Tuple of ``(missing_keys, unexpected_keys)`` returned by ``load_state_dict``.
    """
    model_keys = set(model.state_dict().keys())
    state = load_safetensors(
        source,
        dtype=dtype,
        prefetch=prefetch,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
        keys=model_keys,
    )
    filtered = {k: v for k, v in state.items() if k in model_keys}
    missing, unexpected = model.load_state_dict(filtered, strict=False, assign=True)
    return list(missing), list(unexpected)


__all__ = [
    "SafetensorsTensorInfo",
    "from_pretrained",
    "install_transformers_from_pretrained_hook",
    "load_and_assign_into_model",
    "load_safetensors",
    "parse_safetensors_header",
    "prefetch_tensors",
    "resolve_safetensors_paths",
]
