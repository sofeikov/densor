"""Controller-header-only parallel ``safetensors`` loader and HuggingFace hook."""

from __future__ import annotations

import importlib
import json
import os
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .enums import Backend, MemoryTier, RpcCommand
from .logging_utils import get_logger
from .protocol import dtype_to_name, name_to_dtype, normalize_dtype
from .runtime import RUNTIME

logger = get_logger(__name__)

_SAFETENSORS_TO_WIRE_DTYPE: dict[str, str] = {
    "BOOL": "bool",
    "U8": "uint8",
    "I8": "int8",
    "I16": "int16",
    "F16": "float16",
    "BF16": "bfloat16",
    "I32": "int32",
    "F32": "float32",
    "F64": "float64",
    "I64": "int64",
    "F8_E4M3": "float8_e4m3fn",
    "F8_E5M2": "float8_e5m2",
}


@dataclass(frozen=True)
class SafetensorsTensorInfo:
    """Metadata for one tensor parsed from a ``safetensors`` header."""

    name: str
    path: Path
    dtype_name: str
    shape: tuple[int, ...]
    data_offset: int
    nbytes: int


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
    wire = _SAFETENSORS_TO_WIRE_DTYPE.get(name.upper())
    if wire is None:
        raise ValueError(f"Unsupported safetensors dtype {name!r} for {tensor_name!r} in {path}")
    try:
        name_to_dtype(wire)
    except ValueError as exc:
        raise ValueError(f"Unsupported torch dtype for safetensors {name!r} in {path}") from exc
    return wire


def parse_safetensors_header(path: str | Path) -> tuple[Path, list[SafetensorsTensorInfo]]:
    """Read only a ``safetensors`` JSON header and return tensor byte-range metadata.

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
    if file_size < 8:
        raise ValueError(f"Invalid safetensors file (too small): {p}")
    with p.open("rb") as fh:
        header_len_raw = fh.read(8)
        if len(header_len_raw) != 8:
            raise ValueError(f"Truncated safetensors header length: {p}")
        header_len = int(struct.unpack("<Q", header_len_raw)[0])
        if header_len == 0 or 8 + header_len > file_size:
            raise ValueError(f"Invalid safetensors header length {header_len} for {p} (file size {file_size})")
        header_bytes = fh.read(header_len)
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed safetensors JSON header in {p}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"Malformed safetensors header in {p}: expected JSON object")
    data_base = 8 + header_len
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
        dtype_name = _wire_dtype_from_safetensors(raw_dtype, p, str(tensor_name))
        dtype = name_to_dtype(dtype_name)
        shape = tuple(int(d) for d in raw_shape)
        numel = 1
        for d in shape:
            numel *= d
        start = int(raw_offsets[0])
        end = int(raw_offsets[1])
        expected = numel * torch.empty((), dtype=dtype).element_size()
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
                nbytes=end - start,
            )
        )
    infos.sort(key=lambda info: info.data_offset)
    return p, infos


def _files_from_index(index_path: Path) -> list[Path]:
    """Resolve ``weight_map`` shard filenames from a ``safetensors.index.json`` file.

    Args:
        index_path: Path to a model safetensors index JSON file.

    Returns:
        Sorted list of existing shard file paths.

    Raises:
        ValueError: If the index contains no shard files or some are missing.
    """
    raw = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = raw.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Invalid safetensors index (missing weight_map): {index_path}")
    files = sorted({str(v) for v in weight_map.values()})
    resolved = [index_path.parent / name for name in files]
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
        FileNotFoundError: If the directory/subfolder contains no safetensors files.
    """
    base = root / subfolder if subfolder else root
    if not base.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {base}")
    index_candidates: list[Path] = []
    direct_candidates: list[Path] = []
    if variant:
        index_candidates.append(base / f"model.{variant}.safetensors.index.json")
        direct_candidates.append(base / f"model.{variant}.safetensors")
    index_candidates.append(base / "model.safetensors.index.json")
    direct_candidates.append(base / "model.safetensors")
    for candidate in index_candidates:
        if candidate.is_file():
            return _files_from_index(candidate)
    for candidate in direct_candidates:
        if candidate.is_file():
            return [candidate]
    files = sorted(base.glob("*.safetensors"))
    if variant:
        variant_files = [path for path in files if f".{variant}." in path.name or path.name.endswith(f".{variant}.safetensors")]
        files = variant_files or files
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in directory {base}")
    return files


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
    if isinstance(source, (str, Path, os.PathLike)):
        raw = str(source)
        p = Path(raw).expanduser()
        if p.exists():
            if p.is_dir():
                return _resolve_directory_safetensors(p, subfolder=subfolder, variant=variant)
            if p.suffix.lower() == ".json":
                return _files_from_index(p)
            if p.is_file():
                if p.suffix.lower() != ".safetensors":
                    raise ValueError(f"Not a safetensors file: {p}")
                return [p.resolve()]
        # Treat non-path strings as HuggingFace repository ids.
        try:
            huggingface_hub: Any = importlib.import_module("huggingface_hub")
        except ImportError as exc:
            raise RuntimeError(
                f"Path {raw!r} does not exist locally and huggingface_hub is required to resolve repo ids"
            ) from exc
        patterns = ["*.safetensors", "*.safetensors.index.json", "**/*.safetensors", "**/*.safetensors.index.json"]
        if subfolder:
            patterns.extend([f"{subfolder}/*.safetensors", f"{subfolder}/*.safetensors.index.json"])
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
        return _resolve_directory_safetensors(snapshot, subfolder=subfolder, variant=variant)

    if isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
        resolved: list[Path] = []
        for entry in source:
            resolved.extend(
                resolve_safetensors_paths(
                    entry,
                    revision=revision,
                    cache_dir=cache_dir,
                    local_files_only=local_files_only,
                    token=token,
                    subfolder=subfolder,
                    variant=variant,
                )
            )
        return resolved
    raise TypeError(f"Unsupported safetensors source type: {type(source).__name__}")


def _shard_file_ranges(info: SafetensorsTensorInfo, shards: Sequence[Any]) -> list[tuple[int, int, tuple[int, ...]]]:
    """Compute each shard's absolute file byte offset, byte length, and local shape.

    Args:
        info: Parsed tensor metadata.
        shards: Planned :class:`densor.runtime.ShardSpec` entries.

    Returns:
        List of ``(file_offset, nbytes, local_shape)`` matching ``shards``.
    """
    src_dtype = name_to_dtype(info.dtype_name)
    src_elem = torch.empty((), dtype=src_dtype).element_size()
    shape = info.shape
    if len(shape) >= 1 and shape[0] > 0:
        row_elems = 1
        for d in shape[1:]:
            row_elems *= d
        row_bytes_total = row_elems * src_elem
        ranges: list[tuple[int, int, tuple[int, ...]]] = []
        for sh in shards:
            rows = sh.end - sh.start
            local_shape = (rows,) + shape[1:]
            ranges.append((info.data_offset + sh.start * row_bytes_total, rows * row_bytes_total, local_shape))
        return ranges
    local_shape = tuple(shape)
    return [(info.data_offset, info.nbytes, local_shape)] * len(shards)


def load_safetensors(
    source: str | Path | Sequence[str | Path],
    *,
    device: str = f"{Backend.DENSOR}:0",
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
) -> dict[str, torch.Tensor]:
    """Load ``safetensors`` weights directly from worker-local files into densor shards.

    The controller reads only each file's JSON header and dispatches byte-range
    descriptors to workers; no tensor payload bytes traverse controller RAM.

    Args:
        source: Local safetensors file, directory, index JSON, sequence of files, or HF repo id.
        device: Target device string (must be a ``densor`` device).
        dtype: Optional target dtype conversion performed on workers (floating tensors only).
        tier: Optional target memory tier (``"tier0"``, ``"tier1"``, ``"tier2"``, or ``"auto"``).
        prefetch: Schedule Tier-2 shards for asynchronous read-ahead into Tier-1 when ``True``.
        revision: Optional HuggingFace revision.
        cache_dir: Optional HuggingFace cache directory.
        local_files_only: Restrict HuggingFace resolution to cached files.
        token: Optional HuggingFace auth token.
        subfolder: Optional checkpoint subfolder inside a directory or HF repo.
        variant: Optional HuggingFace checkpoint variant name.
        chunk_size: Maximum shard descriptors per ``LOAD_SHARDS`` RPC.

    Returns:
        Ordered dictionary mapping tensor names to newly provisioned ``densor`` tensors.

    Raises:
        ValueError: If ``device`` is not a densor device, ``tier`` is invalid, or headers are malformed.
    """
    if not str(device).startswith(Backend.DENSOR):
        raise ValueError(f"load_safetensors targets densor devices only, got {device!r}")
    tier_req: str | None = None
    if tier is not None and str(tier).lower() != "auto":
        tier_req = str(MemoryTier(str(tier)))
    target_dtype = normalize_dtype(dtype) if dtype is not None else None
    files = resolve_safetensors_paths(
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
    tier2_sids: dict[int, list[int]] = {}

    def _dispatch_chunks(
        pending: list[tuple[int, int, dict[str, Any]]],
    ) -> None:
        """Dispatch queued shard load descriptors in bounded per-worker RPC chunks.

        Args:
            pending: List of ``(worker_idx, shard_id, descriptor)`` entries.
        """
        by_worker: dict[int, list[tuple[int, dict[str, Any]]]] = {}
        for w_idx, sid, desc in pending:
            by_worker.setdefault(w_idx, []).append((sid, desc))
        max_len = max((len(v) for v in by_worker.values()), default=0)
        for offset in range(0, max_len, max(1, int(chunk_size))):
            items: list[tuple[int, dict[str, Any], bytes]] = []
            for w_idx, entries in by_worker.items():
                chunk = [desc for _, desc in entries[offset : offset + chunk_size]]
                if not chunk:
                    continue
                items.append((w_idx, {"cmd": RpcCommand.LOAD_SHARDS, "shards": chunk}, b""))
            if not items:
                continue
            responses = cluster.call_rpc(items, op_name="densor::load_safetensors")
            for (w_idx, req, _), (resp, _payload) in zip(items, responses, strict=True):
                _ = w_idx
                results = resp.get("results", [])
                if len(results) != len(req["shards"]):
                    raise RuntimeError("LOAD_SHARDS response count mismatch")
                for desc, res in zip(req["shards"], results, strict=True):
                    sid = int(res["shard_id"])
                    res_tier = MemoryTier(str(res["tier"]))
                    entry = RUNTIME._storages.get(int(desc["storage_id"]))
                    if entry is not None:
                        for sh in entry.shards:
                            if sh.shard_id == sid:
                                sh.tier = res_tier
                                break
                    if res_tier == MemoryTier.TIER2:
                        tier2_sids.setdefault(w_idx, []).append(sid)

    try:
        for path in files:
            _, infos = parse_safetensors_header(path)
            pending: list[tuple[int, int, dict[str, Any]]] = []
            for info in infos:
                if info.name in seen_names:
                    raise ValueError(f"Duplicate tensor name {info.name!r} across safetensors shards")
                seen_names.add(info.name)
                src_dtype = name_to_dtype(info.dtype_name)
                if target_dtype is not None and (src_dtype.is_floating_point or not target_dtype.is_floating_point):
                    final_dtype = target_dtype
                else:
                    final_dtype = src_dtype
                final_wire = dtype_to_name(final_dtype)
                shape = info.shape
                shards = RUNTIME._plan_shards(shape)
                tensor = RUNTIME._wrap_shards(shape, final_dtype, shards)
                entry = RUNTIME._get_entry(tensor)
                ranges = _shard_file_ranges(info, shards)
                for sh, (file_offset, range_bytes, local_shape) in zip(shards, ranges, strict=True):
                    created_shards.append((sh.worker_idx, sh.shard_id))
                    desc: dict[str, Any] = {
                        "shard_id": sh.shard_id,
                        "path": str(info.path),
                        "file_offset": int(file_offset),
                        "nbytes": int(range_bytes),
                        "shape": [int(d) for d in local_shape],
                        "src_dtype": info.dtype_name,
                        "dtype": final_wire,
                        "storage_id": entry.storage_id,
                        "session_id": RUNTIME.session_id,
                        "owner_pid": owner_pid,
                        "start": sh.start,
                        "end": sh.end,
                    }
                    if tier_req is not None:
                        desc["tier"] = tier_req
                    pending.append((sh.worker_idx, sh.shard_id, desc))
                loaded[info.name] = tensor
            _dispatch_chunks(pending)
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
        if created_shards:
            by_worker_free: dict[int, list[int]] = {}
            for w_idx, sid in created_shards:
                by_worker_free.setdefault(w_idx, []).append(sid)
            free_items = [
                (w_idx, {"cmd": RpcCommand.FREE, "shard_ids": sids}, b"")
                for w_idx, sids in by_worker_free.items()
                if 0 <= w_idx < n_workers
            ]
            if free_items:
                try:
                    cluster.call_rpc(free_items, op_name="densor::load_cleanup")
                except Exception:
                    pass
        with RUNTIME._lock:
            for tensor in loaded.values():
                try:
                    sid = int(RUNTIME._c_mod.storage_id(tensor))
                except Exception:
                    continue
                RUNTIME._storages.pop(sid, None)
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
    if value is None or value == "auto":
        return None
    return normalize_dtype(value)


def _finalize_loaded_model(model: torch.nn.Module) -> None:
    """Initialize missing buffers and ensure every model tensor lives on densor.

    Args:
        model: Model whose checkpoint weights have already been assigned.

    Raises:
        RuntimeError: If meta parameters or buffers remain after initialization.
    """
    densor_device = torch.device(f"{Backend.DENSOR}:0")
    cpu_device = torch.device(Backend.CPU)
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
    tie_weights = getattr(model, "tie_weights", None)
    if callable(tie_weights):
        try:
            tie_weights()
        except Exception:
            pass
    # Missing non-persistent buffers (for example RoPE inv_freq) are materialized
    # briefly on CPU for HF initialization, then migrated to densor:0 below so the
    # returned model contains no CPU tensors.
    for module in model.modules():
        for param_name, param in list(module._parameters.items()):
            if param is not None and param.device.type == Backend.META:
                module._parameters[param_name] = torch.nn.Parameter(
                    torch.empty(tuple(param.shape), dtype=param.dtype, device=cpu_device),
                    requires_grad=param.requires_grad,
                )
        for buf_name, buf in list(module._buffers.items()):
            if buf is not None and buf.device.type == Backend.META:
                module._buffers[buf_name] = torch.empty(tuple(buf.shape), dtype=buf.dtype, device=cpu_device)
    initialize_weights = getattr(model, "initialize_weights", None)
    if callable(initialize_weights):
        try:
            with torch.no_grad():
                initialize_weights()
        except Exception as exc:
            logger.debug("HuggingFace initialize_weights failed during direct load: %s", exc)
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
    tie_weights_after = getattr(model, "tie_weights", None)
    if callable(tie_weights_after):
        try:
            tie_weights_after()
        except Exception:
            pass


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
        ValueError: If a shape mismatches and ``ignore_mismatched_sizes`` is ``False``.
    """
    model_state = model.state_dict()
    filtered: dict[str, torch.Tensor] = {}
    unexpected: list[str] = []
    mismatched: list[str] = []
    for name, tensor in state.items():
        if name not in model_state:
            unexpected.append(name)
            continue
        expected_shape = tuple(model_state[name].shape)
        if tuple(tensor.shape) != expected_shape:
            mismatched.append(name)
            if ignore_mismatched_sizes:
                continue
            raise ValueError(
                f"Shape mismatch for {name!r}: checkpoint has {tuple(tensor.shape)}, "
                f"model expects {expected_shape}"
            )
        filtered[name] = tensor
    missing, missing_unexpected = model.load_state_dict(filtered, strict=False, assign=True)
    unexpected.extend(missing_unexpected)
    return list(missing), unexpected, mismatched


def _load_auto_config(
    transformers: Any,
    source: Any,
    *,
    revision: str | None,
    cache_dir: str | Path | None,
    trust_remote_code: bool,
    local_files_only: bool,
    token: str | bool | None,
    subfolder: str,
    code_revision: Any,
) -> Any:
    """Load a HuggingFace config from a local path or repository id.

    Args:
        transformers: Imported ``transformers`` module.
        source: Config path or model repository id.
        revision: Optional HuggingFace revision.
        cache_dir: Optional HuggingFace cache directory.
        trust_remote_code: Whether remote model code may execute.
        local_files_only: Restrict resolution to cached files.
        token: Optional HuggingFace auth token.
        subfolder: Optional checkpoint subfolder.
        code_revision: Optional remote-code revision.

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
    try:
        return transformers.AutoConfig.from_pretrained(source, **config_kwargs)
    except TypeError:
        for optional_key in ("subfolder", "code_revision"):
            config_kwargs.pop(optional_key, None)
        return transformers.AutoConfig.from_pretrained(source, **config_kwargs)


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
    if kwargs.get("state_dict") is not None:
        raise ValueError(
            "densor direct device_map loading does not support state_dict=...; "
            "pass a safetensors checkpoint path or remove state_dict"
        )
    subfolder = str(kwargs.get("subfolder") or "")
    variant = kwargs.get("variant")
    trust_remote_code = bool(kwargs.get("trust_remote_code", False))
    revision = kwargs.get("revision")
    cache_dir = kwargs.get("cache_dir")
    local_files_only = bool(kwargs.get("local_files_only", False))
    token = kwargs.get("token")
    code_revision = kwargs.get("code_revision")
    raw_dtype = kwargs.get("dtype", kwargs.get("torch_dtype"))
    dtype_arg = _parse_dtype_arg(raw_dtype)
    ignore_mismatched_sizes = bool(kwargs.get("ignore_mismatched_sizes", False))
    output_loading_info = bool(kwargs.get("output_loading_info", False))
    config_arg = kwargs.get("config")
    config_args = {
        "revision": revision,
        "cache_dir": cache_dir,
        "trust_remote_code": trust_remote_code,
        "local_files_only": local_files_only,
        "token": token,
        "subfolder": subfolder,
        "code_revision": code_revision,
    }
    if config_arg is None:
        config = _load_auto_config(transformers, pretrained_model_name_or_path, **config_args)
    elif isinstance(config_arg, str):
        config = _load_auto_config(transformers, config_arg, **config_args)
    else:
        config = config_arg
    if raw_dtype == "auto" and dtype_arg is None:
        config_dtype = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
        dtype_arg = _parse_dtype_arg(config_dtype)

    init_kwargs: dict[str, Any] = {}
    for key in ("attn_implementation", "experts_implementation", "use_cache", "sliding_window"):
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
    files = resolve_safetensors_paths(
        pretrained_model_name_or_path,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
        subfolder=subfolder,
        variant=str(variant) if variant is not None else None,
    )
    state = load_safetensors(files, dtype=dtype_arg)
    missing, unexpected, mismatched = _assign_state_to_model(
        model,
        state,
        ignore_mismatched_sizes=ignore_mismatched_sizes,
    )
    _finalize_loaded_model(model)
    model.eval()
    model.config = config
    if output_loading_info:
        return model, {
            "missing_keys": missing,
            "unexpected_keys": unexpected,
            "mismatched_keys": mismatched,
            "error_msgs": [],
        }
    return model


def install_transformers_from_pretrained_hook() -> bool:
    """Install an idempotent hook routing densor-targeted ``from_pretrained`` through meta+safetensors.

    Returns:
        ``True`` when the hook is installed (or was already installed), ``False`` if
        ``transformers`` cannot be imported.
    """
    # Local import breaks the safetensors_loader <-> hf_compat import cycle.
    from .hf_compat import install_transformers_hook

    return install_transformers_hook()


def from_pretrained(
    pretrained_model_name_or_path: str | os.PathLike[str],
    *model_args: Any,
    model_cls: Any | None = None,
    device: str = f"{Backend.DENSOR}:0",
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
    )
    missing, unexpected, _mismatched = _assign_state_to_model(model, state)
    if finalize:
        _finalize_loaded_model(model)
    if strict and (missing or unexpected):
        raise ValueError(
            "Strict checkpoint loading failed for densor:0: "
            f"missing={missing[:5]} unexpected={unexpected[:5]}"
        )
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
