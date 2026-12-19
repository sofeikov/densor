"""Safe metadata-only inspection and streamed loading for legacy PyTorch ``.bin`` checkpoints."""

from __future__ import annotations

import importlib
import io
import json
import os
import pickle
import struct
import zipfile
from collections import OrderedDict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .enums import Backend, DeviceTargetKind, MemoryTier, RpcCommand
from .hf_placement import DensorDiskOffloadStore, ParsedDeviceTarget, resolve_worker_index
from .logging_utils import get_logger
from .protocol import FP8_DTYPES, dtype_to_name, normalize_dtype, pack_tensor
from .runtime import RUNTIME

logger = get_logger(__name__)

_ZIP_LOCAL_HEADER = struct.Struct("<4sHHHHHIIIHH")
_ZIP_LOCAL_MAGIC = b"PK\x03\x04"

_IGNORED_BIN_NAMES: frozenset[str] = frozenset(
    {
        "optimizer.bin",
        "optimizer.pt",
        "scheduler.bin",
        "scheduler.pt",
        "training_args.bin",
        "rng_state.pth",
    }
)

_STORAGE_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "FloatStorage": torch.float32,
    "DoubleStorage": torch.float64,
    "HalfStorage": torch.float16,
    "BFloat16Storage": torch.bfloat16,
    "LongStorage": torch.int64,
    "IntStorage": torch.int32,
    "ShortStorage": torch.int16,
    "CharStorage": torch.int8,
    "ByteStorage": torch.uint8,
    "BoolStorage": torch.bool,
    "Float8_e4m3fnStorage": torch.float8_e4m3fn,
    "Float8_e5m2Storage": torch.float8_e5m2,
}


@dataclass(frozen=True)
class LegacyTensorMeta:
    """Header metadata for one tensor inside a legacy PyTorch ``.bin`` archive."""

    name: str
    path: Path
    member_name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int
    storage_numel: int
    is_contiguous: bool
    compress_type: int
    data_file_offset: int | None


@dataclass(frozen=True)
class _StorageTypeSentinel:
    """Placeholder type representing a PyTorch typed storage class during metadata unpickling."""

    dtype: torch.dtype


@dataclass(frozen=True)
class _LazyZipStorageRef:
    """Placeholder storage reference returned by ``_SafeMetadataUnpickler.persistent_load``."""

    storage_key: str
    dtype: torch.dtype
    size: int


@dataclass(frozen=True)
class _LazyTensorRef:
    """Placeholder tensor metadata produced by fake rebuild helpers without reading tensor bytes."""

    storage: _LazyZipStorageRef
    storage_offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]


def _compute_element_size(dtype: torch.dtype) -> int:
    """Return element size in bytes for ``dtype``.

    Args:
        dtype: Scalar PyTorch dtype.

    Returns:
        Byte width per element.
    """
    return torch.empty((), dtype=dtype).element_size()


def _is_contiguous_shape_stride(shape: tuple[int, ...], stride: tuple[int, ...]) -> bool:
    """Return ``True`` when ``stride`` describes a standard C-contiguous layout for ``shape``.

    Args:
        shape: Tensor shape dimensions.
        stride: Tensor element strides.

    Returns:
        ``True`` if row-major contiguous.
    """
    if len(shape) != len(stride):
        return False
    expected = 1
    for dim_size, dim_stride in zip(reversed(shape), reversed(stride), strict=True):
        if dim_size == 1:
            continue
        if dim_size == 0:
            return True
        if dim_stride != expected:
            return False
        expected *= dim_size
    return True


def _fake_rebuild_tensor_v2(
    storage: _LazyZipStorageRef,
    storage_offset: int,
    size: Sequence[int],
    stride: Sequence[int],
    requires_grad: bool = False,
    backward_hooks: Any = None,
    metadata: Any = None,
) -> _LazyTensorRef:
    """Record tensor metadata during safe pickle inspection without allocating tensor memory.

    Args:
        storage: Lazy storage reference from ``persistent_load``.
        storage_offset: Starting element offset in storage.
        size: Logical tensor shape.
        stride: Logical tensor strides.
        requires_grad: Unused autograd flag.
        backward_hooks: Unused hook placeholder.
        metadata: Optional PyTorch tensor metadata.

    Returns:
        :class:`_LazyTensorRef` descriptor.
    """
    _ = requires_grad, backward_hooks, metadata
    return _LazyTensorRef(
        storage=storage,
        storage_offset=int(storage_offset),
        shape=tuple(int(d) for d in size),
        stride=tuple(int(s) for s in stride),
    )


def _fake_rebuild_tensor(
    storage: _LazyZipStorageRef,
    storage_offset: int,
    size: Sequence[int],
    stride: Sequence[int],
) -> _LazyTensorRef:
    """Record metadata for legacy v1 tensor pickle records.

    Args:
        storage: Lazy storage reference.
        storage_offset: Starting element offset in storage.
        size: Logical tensor shape.
        stride: Logical tensor strides.

    Returns:
        :class:`_LazyTensorRef` descriptor.
    """
    return _fake_rebuild_tensor_v2(storage, storage_offset, size, stride)


def _fake_rebuild_parameter(
    tensor: _LazyTensorRef,
    requires_grad: bool = False,
    backward_hooks: Any = None,
) -> _LazyTensorRef:
    """Unwrap pickled ``nn.Parameter`` descriptors to their underlying :class:`_LazyTensorRef`.

    Args:
        tensor: Underlying lazy tensor reference.
        requires_grad: Unused autograd flag.
        backward_hooks: Unused hook placeholder.

    Returns:
        Underlying :class:`_LazyTensorRef`.
    """
    _ = requires_grad, backward_hooks
    return tensor


class _SafeMetadataUnpickler(pickle.Unpickler):
    """Restricted unpickler allowing only PyTorch tensor metadata globals (zero code execution)."""

    _ALLOWED_GLOBALS: dict[tuple[str, str], Any] = {
        ("collections", "OrderedDict"): OrderedDict,
        ("builtins", "tuple"): tuple,
        ("builtins", "set"): set,
        ("builtins", "frozenset"): frozenset,
        ("builtins", "slice"): slice,
        ("builtins", "dict"): dict,
        ("torch", "Size"): tuple,
        ("torch._utils", "_rebuild_tensor_v2"): _fake_rebuild_tensor_v2,
        ("torch._utils", "_rebuild_tensor"): _fake_rebuild_tensor,
        ("torch._utils", "_rebuild_parameter"): _fake_rebuild_parameter,
    }

    def find_class(self, module: str, name: str) -> Any:
        """Resolve only allowlisted metadata constructors and raise on all other globals.

        Args:
            module: Pickle module name.
            name: Pickle attribute/class name.

        Returns:
            Allowlisted constructor or :class:`_StorageTypeSentinel`.

        Raises:
            ValueError: If the pickle references any non-allowlisted global.
        """
        key = (module, name)
        if key in self._ALLOWED_GLOBALS:
            return self._ALLOWED_GLOBALS[key]
        if module == "torch" and name in _STORAGE_DTYPE_BY_NAME:
            return _StorageTypeSentinel(dtype=_STORAGE_DTYPE_BY_NAME[name])
        raise ValueError(
            f"Disallowed pickle global {module}.{name!r} in legacy PyTorch checkpoint; "
            "refusing unsafe deserialization"
        )

    def persistent_load(self, saved_id: Any) -> _LazyZipStorageRef:
        """Convert PyTorch ZIP storage descriptors into lazy metadata references.

        Args:
            saved_id: Tuple ``('storage', storage_type, key, location, size)``.

        Returns:
            :class:`_LazyZipStorageRef` describing the storage member without reading bytes.

        Raises:
            ValueError: If ``saved_id`` has an unexpected format or unsupported storage dtype.
        """
        if not isinstance(saved_id, tuple) or len(saved_id) < 5 or saved_id[0] != "storage":
            raise ValueError(f"Unsupported persistent_load descriptor in legacy checkpoint: {saved_id!r}")
        storage_type, key, _location, size = saved_id[1], saved_id[2], saved_id[3], saved_id[4]
        if isinstance(storage_type, _StorageTypeSentinel):
            dtype = storage_type.dtype
        else:
            raise ValueError(f"Unsupported storage type descriptor in legacy checkpoint: {storage_type!r}")
        return _LazyZipStorageRef(storage_key=str(key), dtype=dtype, size=int(size))


def _files_from_legacy_index(index_path: Path) -> list[Path]:
    """Resolve and validate shard filenames from a ``pytorch_model.bin.index.json`` file.

    Args:
        index_path: Path to the legacy index JSON file.

    Returns:
        Sorted list of existing validated shard file paths.

    Raises:
        ValueError: If the index is malformed or any entry escapes ``index_path.parent``.
        FileNotFoundError: If a referenced shard file does not exist.
    """
    raw = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = raw.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Invalid legacy checkpoint index (missing weight_map): {index_path}")
    files = sorted({str(v) for v in weight_map.values()})
    base_lexical = Path(os.path.abspath(str(index_path.parent)))
    base_resolved = index_path.parent.resolve()
    resolved: list[Path] = []
    for name in files:
        rel = Path(name)
        if rel.is_absolute():
            raise ValueError(f"Legacy checkpoint index contains absolute shard path: {name!r}")
        cand = index_path.parent / rel
        cand_lexical = Path(os.path.abspath(str(cand)))
        if not cand_lexical.is_relative_to(base_lexical):
            raise ValueError(f"Legacy checkpoint index shard path escapes index directory: {name!r}")
        cand_resolved = cand.resolve()
        is_hf_blob_symlink = (
            cand.is_symlink()
            and cand_resolved.parent.name == "blobs"
            and index_path.parent.parent.name == "snapshots"
        )
        if not cand_resolved.is_relative_to(base_resolved) and not is_hf_blob_symlink:
            raise ValueError(f"Legacy checkpoint index shard path escapes index directory: {name!r}")
        resolved.append(cand_lexical)
    missing = [str(p) for p in resolved if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Legacy checkpoint index references missing shard files: {missing[:5]}")
    return resolved


def _resolve_directory_legacy_bins(
    root: Path,
    *,
    subfolder: str,
    variant: str | None,
) -> list[Path]:
    """Locate legacy PyTorch ``.bin`` checkpoint files beneath ``root``.

    Args:
        root: Base checkpoint directory.
        subfolder: Optional relative subfolder.
        variant: Optional HuggingFace weight variant suffix.

    Returns:
        Ordered list of legacy checkpoint file paths.

    Raises:
        FileNotFoundError: If no matching legacy checkpoint files exist.
    """
    base = root / subfolder if subfolder else root
    if not base.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {base}")
    if variant:
        for idx_name in (
            f"pytorch_model.bin.index.{variant}.json",
            f"pytorch_model.{variant}.bin.index.json",
        ):
            idx_path = base / idx_name
            if idx_path.is_file():
                return _files_from_legacy_index(idx_path)
        for direct_name in (
            f"pytorch_model.{variant}.bin",
            f"pytorch_model-{variant}.bin",
        ):
            direct_path = base / direct_name
            if direct_path.is_file():
                return [direct_path]
        matched = sorted(
            p
            for p in base.glob("*.bin")
            if p.name not in _IGNORED_BIN_NAMES and f".{variant}." in p.name
        )
        if not matched:
            raise FileNotFoundError(
                f"No legacy .bin files matching variant {variant!r} found in directory {base}"
            )
        return matched

    index_path = base / "pytorch_model.bin.index.json"
    if index_path.is_file():
        return _files_from_legacy_index(index_path)
    for preferred in ("pytorch_model.bin", "adapter_model.bin"):
        cand = base / preferred
        if cand.is_file():
            return [cand]
    matched = sorted(p for p in base.glob("*.bin") if p.name not in _IGNORED_BIN_NAMES)
    if not matched:
        raise FileNotFoundError(f"No legacy .bin files found in directory {base}")
    return matched


def resolve_legacy_checkpoint_paths(
    source: str | Path | os.PathLike[str] | Sequence[str | Path | os.PathLike[str]],
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
    subfolder: str = "",
    variant: str | None = None,
) -> list[Path]:
    """Resolve local files, directories, indexes, or HF repo IDs to legacy ``.bin`` files.

    Args:
        source: Single ``.bin``/``.pt``/``.pth`` file, directory, index JSON, sequence, or HF repo id.
        revision: Optional HuggingFace revision.
        cache_dir: Optional HuggingFace cache directory.
        local_files_only: Restrict HuggingFace resolution to cached files.
        token: Optional HuggingFace auth token.
        subfolder: Optional subfolder inside the directory or repo.
        variant: Optional checkpoint variant suffix.

    Returns:
        Ordered list of local legacy checkpoint file paths.

    Raises:
        FileNotFoundError: If no legacy checkpoint files are found.
        ValueError: If an index file is malformed or contains path traversal.
        TypeError: If ``source`` has an unsupported type.
    """
    if isinstance(source, (str, Path, os.PathLike)):
        raw = str(os.fspath(source)).strip()
        p = Path(raw).expanduser()
        if p.exists():
            abs_p = Path(os.path.abspath(str(p)))
            if abs_p.is_dir():
                return _resolve_directory_legacy_bins(abs_p, subfolder=subfolder, variant=variant)
            if abs_p.suffix.lower() == ".json":
                return _files_from_legacy_index(abs_p)
            if abs_p.is_file():
                if abs_p.suffix.lower() not in (".bin", ".pt", ".pth"):
                    raise ValueError(f"Not a legacy PyTorch checkpoint file: {p}")
                return [abs_p]
        looks_local = (
            isinstance(source, os.PathLike)
            or raw.startswith(("/", "./", "../", "~", "\\"))
            or raw in {".", ".."}
            or raw.lower().endswith((".bin", ".pt", ".pth", ".json"))
        )
        if looks_local:
            raise FileNotFoundError(f"Legacy checkpoint path does not exist: {p}")
        huggingface_hub: Any = importlib.import_module("huggingface_hub")
        prefix = f"{subfolder.strip('/')}/" if subfolder else ""
        if variant:
            patterns = [
                f"{prefix}*.{variant}.bin",
                f"{prefix}*.bin.index.{variant}.json",
                f"{prefix}*.{variant}.bin.index.json",
            ]
        else:
            patterns = [
                f"{prefix}*.bin",
                f"{prefix}*.bin.index.json",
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
        return _resolve_directory_legacy_bins(snapshot, subfolder=subfolder, variant=variant)
    if isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
        out: list[Path] = []
        for entry in source:
            out.extend(
                resolve_legacy_checkpoint_paths(
                    entry,
                    revision=revision,
                    cache_dir=cache_dir,
                    local_files_only=local_files_only,
                    token=token,
                    subfolder=subfolder,
                    variant=variant,
                )
            )
        return out
    raise TypeError(f"Unsupported legacy checkpoint source type: {type(source).__name__}")


def _zip_member_data_offset(fh: Any, zinfo: zipfile.ZipInfo) -> int | None:
    """Compute the exact byte offset of a ``ZIP_STORED`` entry's raw data inside the file.

    Args:
        fh: Open binary file handle on the zip archive.
        zinfo: Zip member descriptor.

    Returns:
        Byte offset where raw member payload begins, or ``None`` if not ``ZIP_STORED``.
    """
    if zinfo.compress_type != zipfile.ZIP_STORED:
        return None
    fh.seek(zinfo.header_offset)
    hdr = fh.read(_ZIP_LOCAL_HEADER.size)
    if len(hdr) != _ZIP_LOCAL_HEADER.size:
        return None
    magic, _ver, _flags, _comp, _mtime, _mdate, _crc, _csz, _usz, fname_len, extra_len = (
        _ZIP_LOCAL_HEADER.unpack(hdr)
    )
    if magic != _ZIP_LOCAL_MAGIC:
        return None
    return int(zinfo.header_offset) + _ZIP_LOCAL_HEADER.size + int(fname_len) + int(extra_len)


def inspect_legacy_checkpoint(paths: Sequence[Path]) -> tuple[list[LegacyTensorMeta], bool]:
    """Inspect tensor metadata in legacy ``.bin`` archives without reading payload bytes.

    Args:
        paths: Ordered list of local legacy checkpoint files.

    Returns:
        Tuple of ``(tensor_metas, all_zip_archives)``. When any shard is not a PyTorch
        zip archive, ``all_zip_archives`` is ``False`` and ``tensor_metas`` holds any
        metadata discovered from zip shards.

    Raises:
        ValueError: If a zip archive contains disallowed pickle globals or malformed headers.
    """
    metas: list[LegacyTensorMeta] = []
    all_zip = True
    seen: set[str] = set()
    for path in paths:
        if not zipfile.is_zipfile(str(path)):
            all_zip = False
            continue
        with path.open("rb") as raw_fh, zipfile.ZipFile(raw_fh, "r") as zf:
            names = zf.namelist()
            pkl_members = [n for n in names if n.endswith("/data.pkl") or n == "data.pkl"]
            if not pkl_members:
                all_zip = False
                continue
            pkl_member = pkl_members[0]
            archive_prefix = pkl_member[: -len("data.pkl")]
            pkl_bytes = zf.read(pkl_member)
            unpickler = _SafeMetadataUnpickler(io.BytesIO(pkl_bytes))
            state = unpickler.load()
            if not isinstance(state, Mapping):
                raise ValueError(f"Legacy checkpoint {path} did not contain a state dict mapping")
            for tensor_name, val in state.items():
                if not isinstance(val, _LazyTensorRef):
                    continue
                if tensor_name in seen:
                    raise ValueError(f"Duplicate tensor name {tensor_name!r} across legacy checkpoint shards")
                seen.add(tensor_name)
                member_name = f"{archive_prefix}data/{val.storage.storage_key}"
                try:
                    zinfo = zf.getinfo(member_name)
                except KeyError as exc:
                    raise ValueError(
                        f"Legacy checkpoint {path} references missing storage member {member_name!r}"
                    ) from exc
                data_offset = _zip_member_data_offset(raw_fh, zinfo)
                metas.append(
                    LegacyTensorMeta(
                        name=str(tensor_name),
                        path=path.resolve(),
                        member_name=member_name,
                        dtype=val.storage.dtype,
                        shape=val.shape,
                        stride=val.stride,
                        storage_offset=val.storage_offset,
                        storage_numel=val.storage.size,
                        is_contiguous=_is_contiguous_shape_stride(val.shape, val.stride),
                        compress_type=int(zinfo.compress_type),
                        data_file_offset=data_offset,
                    )
                )
    return metas, all_zip


def _read_zip_tensor_slice(
    raw_fh: Any,
    zf: zipfile.ZipFile,
    meta: LegacyTensorMeta,
    row_start: int,
    row_end: int,
) -> torch.Tensor:
    """Read a dim-0 row slice (or full tensor) from a PyTorch zip archive.

    Uses direct ``seek`` + ``read`` for contiguous ``ZIP_STORED`` tensors so only the
    requested worker slice enters controller memory.

    Args:
        raw_fh: Open binary file handle on the archive file.
        zf: Open :class:`zipfile.ZipFile` sharing ``raw_fh``.
        meta: Tensor metadata entry.
        row_start: Starting row along dimension 0.
        row_end: Exclusive ending row along dimension 0.

    Returns:
        Contiguous CPU tensor holding the requested slice.
    """
    elem_size = _compute_element_size(meta.dtype)
    is_scalar = len(meta.shape) == 0
    if is_scalar:
        slice_shape: tuple[int, ...] = ()
        row_elems = 1
        elem_start = meta.storage_offset
        elem_count = 1
    else:
        row_elems = 1
        for d in meta.shape[1:]:
            row_elems *= int(d)
        slice_shape = (row_end - row_start,) + meta.shape[1:]
        elem_start = meta.storage_offset + row_start * row_elems
        elem_count = (row_end - row_start) * row_elems

    if elem_count == 0:
        return torch.empty(slice_shape, dtype=meta.dtype, device=Backend.CPU)

    if meta.is_contiguous and meta.data_file_offset is not None and meta.compress_type == zipfile.ZIP_STORED:
        raw_fh.seek(meta.data_file_offset + elem_start * elem_size)
        raw_bytes = raw_fh.read(elem_count * elem_size)
        if len(raw_bytes) != elem_count * elem_size:
            raise ValueError(
                f"Truncated legacy storage for {meta.name!r}: expected {elem_count * elem_size} bytes, "
                f"got {len(raw_bytes)}"
            )
        t_u8 = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
        return t_u8.view(meta.dtype).reshape(slice_shape).contiguous()

    # Compressed or strided fallback: read one storage member at a time and drop immediately.
    raw_bytes = zf.read(meta.member_name)
    t_u8 = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
    storage_t = t_u8.view(meta.dtype)
    full_t = torch.as_strided(
        storage_t,
        size=meta.shape,
        stride=meta.stride,
        storage_offset=meta.storage_offset,
    )
    if is_scalar:
        return full_t.clone().contiguous()
    return full_t[row_start:row_end].clone().contiguous()


def _should_cast_dtype(
    key: str,
    src_dtype: torch.dtype,
    target_dtype: torch.dtype | None,
    keep_dtype_keys: Collection[str],
    keep_patterns: Sequence[str],
) -> torch.dtype:
    """Resolve the final tensor dtype respecting FP8, integer, and protected scale rules.

    Args:
        key: Checkpoint tensor name.
        src_dtype: Original dtype in the checkpoint.
        target_dtype: Optional requested target floating dtype.
        keep_dtype_keys: Exact keys excluded from casting.
        keep_patterns: Substring patterns excluded from casting.

    Returns:
        Final :class:`torch.dtype`.
    """
    if target_dtype is None:
        return src_dtype
    if key in keep_dtype_keys:
        return src_dtype
    if keep_patterns and any(pat in key for pat in keep_patterns):
        return src_dtype
    if src_dtype.is_floating_point and (src_dtype not in FP8_DTYPES or target_dtype in FP8_DTYPES):
        return target_dtype
    return src_dtype


def _put_densor_tensor_from_cpu(
    tensor_cpu: torch.Tensor,
    target: ParsedDeviceTarget,
    cluster: Any,
    created_shards: list[tuple[int, int]],
    created_storage_workers: dict[int, set[int]],
    tier_req: MemoryTier | None,
    owner_pid: int,
) -> torch.Tensor:
    """Allocate worker shard(s) and upload a CPU tensor via ``RpcCommand.PUT``.

    Args:
        tensor_cpu: Contiguous CPU tensor to place on densor.
        target: ``DENSOR`` or ``DENSOR_WORKER`` target.
        cluster: Active cluster client.
        created_shards: Rollback list tracking ``(worker_idx, shard_id)``.
        created_storage_workers: Rollback map tracking ``storage_id -> {worker_idxs}``.
        tier_req: Optional explicit target :class:`MemoryTier`.
        owner_pid: Controller process ID.

    Returns:
        Newly provisioned ``densor`` tensor.
    """
    shape = tuple(int(d) for d in tensor_cpu.shape)
    dtype = tensor_cpu.dtype
    wire_dtype = dtype_to_name(dtype)
    if target.kind == DeviceTargetKind.DENSOR_WORKER:
        assert target.worker_spec is not None
        w_idx = resolve_worker_index(target.worker_spec, cluster)
        w_name = str(getattr(cluster.workers[w_idx], "name", f"worker-{w_idx}"))
        shards = RUNTIME._plan_shards(shape, worker_idx=w_idx)
        densor_t = RUNTIME._wrap_shards(shape, dtype, shards, placement=f"Worker({w_name})")
    else:
        shards = RUNTIME._plan_shards(shape)
        densor_t = RUNTIME._wrap_shards(shape, dtype, shards)
    entry = RUNTIME._get_entry(densor_t)
    w_set = created_storage_workers.setdefault(entry.storage_id, set())
    items: list[tuple[int, dict[str, Any], bytes]] = []
    for sh in shards:
        created_shards.append((sh.worker_idx, sh.shard_id))
        w_set.add(sh.worker_idx)
        if len(shape) == 0:
            local_t = tensor_cpu
        else:
            local_t = tensor_cpu[sh.start : sh.end]
        raw = pack_tensor(local_t)
        req: dict[str, Any] = {
            "cmd": RpcCommand.PUT,
            "shard_id": sh.shard_id,
            "shape": [int(d) for d in local_t.shape],
            "dtype": wire_dtype,
            "storage_id": entry.storage_id,
            "session_id": RUNTIME.session_id,
            "owner_pid": owner_pid,
            "start": int(sh.start),
            "end": int(sh.end),
        }
        if tier_req is not None:
            req["tier"] = tier_req
        items.append((sh.worker_idx, req, raw))
    resps = cluster.call_rpc(items, op_name="densor::load_legacy_bin")
    for sh, (resp, _payload) in zip(shards, resps, strict=True):
        sh.tier = MemoryTier(str(resp.get("tier", MemoryTier.TIER0)))
    return densor_t


def _stream_upload_zip_tensor(
    raw_fh: Any,
    zf: zipfile.ZipFile,
    meta: LegacyTensorMeta,
    final_dtype: torch.dtype,
    target: ParsedDeviceTarget,
    cluster: Any,
    created_shards: list[tuple[int, int]],
    created_storage_workers: dict[int, set[int]],
    tier_req: MemoryTier | None,
    owner_pid: int,
) -> torch.Tensor:
    """Stream one zip-archived tensor slice-by-slice directly to worker shards via ``PUT``.

    Args:
        raw_fh: Open binary file handle on the zip archive.
        zf: Open :class:`zipfile.ZipFile`.
        meta: Tensor metadata entry.
        final_dtype: Target dtype after optional cast.
        target: ``DENSOR`` or ``DENSOR_WORKER`` target.
        cluster: Active cluster client.
        created_shards: Rollback shard list.
        created_storage_workers: Rollback storage map.
        tier_req: Optional target :class:`MemoryTier`.
        owner_pid: Controller PID.

    Returns:
        Newly provisioned ``densor`` tensor.
    """
    shape = meta.shape
    wire_dtype = dtype_to_name(final_dtype)
    if target.kind == DeviceTargetKind.DENSOR_WORKER:
        assert target.worker_spec is not None
        w_idx = resolve_worker_index(target.worker_spec, cluster)
        w_name = str(getattr(cluster.workers[w_idx], "name", f"worker-{w_idx}"))
        shards = RUNTIME._plan_shards(shape, worker_idx=w_idx)
        densor_t = RUNTIME._wrap_shards(shape, final_dtype, shards, placement=f"Worker({w_name})")
    else:
        shards = RUNTIME._plan_shards(shape)
        densor_t = RUNTIME._wrap_shards(shape, final_dtype, shards)
    entry = RUNTIME._get_entry(densor_t)
    w_set = created_storage_workers.setdefault(entry.storage_id, set())

    for sh in shards:
        created_shards.append((sh.worker_idx, sh.shard_id))
        w_set.add(sh.worker_idx)
        slice_t = _read_zip_tensor_slice(raw_fh, zf, meta, int(sh.start), int(sh.end))
        if slice_t.dtype != final_dtype:
            slice_t = slice_t.to(dtype=final_dtype)
        raw = pack_tensor(slice_t)
        local_shape = [int(d) for d in slice_t.shape]
        del slice_t
        req: dict[str, Any] = {
            "cmd": RpcCommand.PUT,
            "shard_id": sh.shard_id,
            "shape": local_shape,
            "dtype": wire_dtype,
            "storage_id": entry.storage_id,
            "session_id": RUNTIME.session_id,
            "owner_pid": owner_pid,
            "start": int(sh.start),
            "end": int(sh.end),
        }
        if tier_req is not None:
            req["tier"] = tier_req
        resps = cluster.call_rpc([(sh.worker_idx, req, raw)], op_name="densor::load_legacy_bin")
        del raw
        sh.tier = MemoryTier(str(resps[0][0].get("tier", MemoryTier.TIER0)))
    return densor_t


def _cleanup_legacy_shards(
    cluster: Any,
    created_shards: list[tuple[int, int]],
    created_storage_workers: dict[int, set[int]],
) -> None:
    """Best-effort rollback freeing partially uploaded legacy checkpoint shards.

    Args:
        cluster: Active cluster client or ``None``.
        created_shards: List of ``(worker_idx, shard_id)`` tuples created before error.
        created_storage_workers: Mapping ``storage_id -> {worker_idxs}``.
    """
    if cluster is None or not created_shards:
        return
    n_workers = len(cluster.workers)
    freed_workers: set[int] = set()
    by_worker: dict[int, list[int]] = {}
    for w_idx, sid in created_shards:
        by_worker.setdefault(w_idx, []).append(sid)
    for w_idx, sids in by_worker.items():
        if not (0 <= w_idx < n_workers):
            continue
        try:
            cluster.call_rpc(
                [(w_idx, {"cmd": RpcCommand.FREE, "shard_ids": sids}, b"")],
                op_name="densor::legacy_load_cleanup",
            )
            freed_workers.add(w_idx)
        except Exception:
            pass
    with RUNTIME._lock:
        for storage_id, w_idxs in created_storage_workers.items():
            if w_idxs and w_idxs.issubset(freed_workers):
                RUNTIME._storages.pop(storage_id, None)


def stream_load_legacy_checkpoint(
    paths: Sequence[Path],
    *,
    keys: Collection[str] | None = None,
    key_remaps: Mapping[str, str] | None = None,
    key_targets: Mapping[str, ParsedDeviceTarget] | None = None,
    dtype: torch.dtype | str | None = None,
    tier: str | MemoryTier | None = None,
    keep_dtype_keys: Collection[str] = (),
    keep_dtype_patterns: Collection[str] = (),
    offload_store: DensorDiskOffloadStore | None = None,
    metas: Sequence[LegacyTensorMeta] | None = None,
) -> dict[str, torch.Tensor]:
    """Stream legacy ``.bin`` checkpoint tensors onto densor, CPU, or disk offload.

    Reads one shard file at a time and, for ``ZIP_STORED`` contiguous tensors, slices
    each worker's rows directly via ``seek`` + ``read`` so controller RAM stays bounded.

    Args:
        paths: Ordered list of local legacy checkpoint files.
        keys: Optional collection of raw checkpoint keys to load; others are skipped.
        key_remaps: Optional raw-to-output key renaming map.
        key_targets: Optional mapping from output key to :class:`ParsedDeviceTarget`
            (defaults to unified ``"densor:0"``).
        dtype: Optional floating-point dtype cast.
        tier: Optional target memory tier for densor shards.
        keep_dtype_keys: Exact raw checkpoint keys excluded from dtype conversion.
        keep_dtype_patterns: Substring patterns excluded from dtype conversion.
        offload_store: Optional :class:`DensorDiskOffloadStore` for ``"disk"`` targets.
        metas: Optional pre-inspected :class:`LegacyTensorMeta` sequence.

    Returns:
        Dictionary mapping raw checkpoint keys (or remapped keys) to loaded tensors
        (``meta`` placeholders for ``"disk"``-offloaded keys).

    Raises:
        ValueError: If a disk target lacks an offload store or an archive is unsafe.
    """
    default_target = ParsedDeviceTarget(
        kind=DeviceTargetKind.DENSOR,
        canonical=f"{Backend.DENSOR}:0",
        torch_device=torch.device(f"{Backend.DENSOR}:0"),
    )
    target_dtype = normalize_dtype(dtype) if dtype is not None else None
    tier_req: MemoryTier | None = None
    if tier is not None and str(tier).lower() != Backend.AUTO:
        tier_req = MemoryTier(str(tier).lower())
    key_filter = set(keys) if keys is not None else None
    remaps = key_remaps or {}
    keep_keys = set(keep_dtype_keys)
    keep_pats = [str(p) for p in keep_dtype_patterns if p]
    owner_pid = os.getpid()

    if metas is None:
        inspected_metas, all_zip = inspect_legacy_checkpoint(paths)
    else:
        inspected_metas = list(metas)
        all_zip = all(zipfile.is_zipfile(str(p)) for p in paths)

    needs_densor = True
    if key_targets is not None:
        needs_densor = any(
            t.kind in (DeviceTargetKind.DENSOR, DeviceTargetKind.DENSOR_WORKER) for t in key_targets.values()
        )
    cluster = (RUNTIME._get_cluster() or RUNTIME.connect()) if needs_densor else RUNTIME._cluster

    loaded: dict[str, torch.Tensor] = {}
    created_shards: list[tuple[int, int]] = []
    created_storage_workers: dict[int, set[int]] = {}
    by_path: dict[Path, list[LegacyTensorMeta]] = {}
    for m in inspected_metas:
        by_path.setdefault(m.path.resolve(), []).append(m)

    try:
        for path in paths:
            resolved = path.resolve()
            if all_zip and resolved in by_path:
                with resolved.open("rb") as raw_fh, zipfile.ZipFile(raw_fh, "r") as zf:
                    for meta in by_path[resolved]:
                        if key_filter is not None and meta.name not in key_filter:
                            continue
                        out_key = remaps.get(meta.name, meta.name)
                        target = (
                            key_targets.get(out_key, key_targets.get(meta.name, default_target))
                            if key_targets is not None
                            else default_target
                        )
                        final_dtype = _should_cast_dtype(meta.name, meta.dtype, target_dtype, keep_keys, keep_pats)
                        if target.kind == DeviceTargetKind.DISK:
                            if offload_store is None:
                                raise ValueError(f"Disk offload target for {out_key!r} requires an offload store")
                            full_t = _read_zip_tensor_slice(
                                raw_fh,
                                zf,
                                meta,
                                0,
                                int(meta.shape[0]) if meta.shape else 0,
                            )
                            if full_t.dtype != final_dtype:
                                full_t = full_t.to(dtype=final_dtype)
                            offload_store.store_tensor(out_key, full_t)
                            del full_t
                            loaded[meta.name] = torch.empty(meta.shape, dtype=final_dtype, device=Backend.META)
                        elif target.kind in (DeviceTargetKind.DENSOR, DeviceTargetKind.DENSOR_WORKER):
                            assert cluster is not None
                            loaded[meta.name] = _stream_upload_zip_tensor(
                                raw_fh,
                                zf,
                                meta,
                                final_dtype,
                                target,
                                cluster,
                                created_shards,
                                created_storage_workers,
                                tier_req,
                                owner_pid,
                            )
                        else:
                            full_t = _read_zip_tensor_slice(
                                raw_fh,
                                zf,
                                meta,
                                0,
                                int(meta.shape[0]) if meta.shape else 0,
                            )
                            if full_t.dtype != final_dtype:
                                full_t = full_t.to(dtype=final_dtype)
                            dest = target.torch_device or torch.device(Backend.CPU)
                            loaded[meta.name] = full_t.to(dest) if dest.type != Backend.CPU else full_t
                continue

            # Non-zip fallback: shard-by-shard weights_only=True load.
            raw_state = torch.load(str(resolved), map_location=str(Backend.CPU), weights_only=True)
            if not isinstance(raw_state, Mapping):
                raise ValueError(f"Legacy checkpoint {resolved} did not contain a state dict mapping")
            for raw_key, tensor in list(raw_state.items()):
                if not isinstance(tensor, torch.Tensor):
                    continue
                if key_filter is not None and raw_key not in key_filter:
                    continue
                out_key = remaps.get(raw_key, raw_key)
                target = (
                    key_targets.get(out_key, key_targets.get(raw_key, default_target))
                    if key_targets is not None
                    else default_target
                )
                final_dtype = _should_cast_dtype(raw_key, tensor.dtype, target_dtype, keep_keys, keep_pats)
                work_t = tensor.detach().contiguous()
                if work_t.dtype != final_dtype:
                    work_t = work_t.to(dtype=final_dtype)
                if target.kind == DeviceTargetKind.DISK:
                    if offload_store is None:
                        raise ValueError(f"Disk offload target for {out_key!r} requires an offload store")
                    offload_store.store_tensor(out_key, work_t)
                    loaded[raw_key] = torch.empty(tuple(work_t.shape), dtype=final_dtype, device=Backend.META)
                elif target.kind in (DeviceTargetKind.DENSOR, DeviceTargetKind.DENSOR_WORKER):
                    assert cluster is not None
                    loaded[raw_key] = _put_densor_tensor_from_cpu(
                        work_t,
                        target,
                        cluster,
                        created_shards,
                        created_storage_workers,
                        tier_req,
                        owner_pid,
                    )
                else:
                    dest = target.torch_device or torch.device(Backend.CPU)
                    loaded[raw_key] = work_t.to(dest) if dest.type != Backend.CPU else work_t
                del work_t
            del raw_state
    except Exception:
        _cleanup_legacy_shards(cluster, created_shards, created_storage_workers)
        raise

    return loaded


__all__ = [
    "LegacyTensorMeta",
    "inspect_legacy_checkpoint",
    "resolve_legacy_checkpoint_paths",
    "stream_load_legacy_checkpoint",
]
