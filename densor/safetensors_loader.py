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

from .enums import MemoryTier, RpcCommand, SafetensorsDtype
from .logging_utils import get_logger
from .protocol import dtype_to_name, name_to_dtype, normalize_dtype
from .runtime import RUNTIME

logger = get_logger(__name__)

_SAFETENSORS_HEADER_PREFIX = struct.Struct("<Q")
_SAFETENSORS_HEADER_PREFIX_BYTES = _SAFETENSORS_HEADER_PREFIX.size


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
    if file_size < _SAFETENSORS_HEADER_PREFIX_BYTES:
        raise ValueError(f"Invalid safetensors file (too small): {p}")
    with p.open("rb") as fh:
        header_len_raw = fh.read(_SAFETENSORS_HEADER_PREFIX_BYTES)
        if len(header_len_raw) != _SAFETENSORS_HEADER_PREFIX_BYTES:
            raise ValueError(f"Truncated safetensors header length: {p}")
        header_len = int(_SAFETENSORS_HEADER_PREFIX.unpack(header_len_raw)[0])
        if header_len == 0 or _SAFETENSORS_HEADER_PREFIX_BYTES + header_len > file_size:
            raise ValueError(f"Invalid safetensors header length {header_len} for {p} (file size {file_size})")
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
    if isinstance(source, (str, Path)):
        raw = str(source)
        p = Path(raw).expanduser()
        if p.exists():
            if p.is_dir():
                index_path = p / "model.safetensors.index.json"
                if index_path.is_file():
                    return _files_from_index(index_path)
                direct = p / "model.safetensors"
                if direct.is_file():
                    return [direct]
                files = sorted(p.glob("*.safetensors"))
                if not files:
                    raise FileNotFoundError(f"No .safetensors files found in directory {p}")
                return files
            if p.suffix.lower() == ".json":
                return _files_from_index(p)
            if p.is_file():
                return [p.resolve()]
        # Treat non-path strings as HuggingFace repository ids.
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
            return _files_from_index(index_path)
        direct = snapshot / "model.safetensors"
        if direct.is_file():
            return [direct]
        files = sorted(snapshot.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No safetensors weights found for repo {raw!r}")
        return files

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
    device: str = "densor:0",
    dtype: torch.dtype | str | None = None,
    tier: str | MemoryTier | None = None,
    prefetch: bool = False,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
    chunk_size: int = 512,
) -> dict[str, torch.Tensor]:
    """Load ``safetensors`` weights directly from worker-local files into densor shards.

    The controller reads only each file's JSON header and dispatches byte-range
    descriptors to workers; no tensor payload bytes traverse controller RAM.

    Args:
        source: Local safetensors file, directory, index JSON, sequence of files, or HF repo id.
        device: Target device string (must be a ``densor`` device).
        dtype: Optional target dtype conversion performed on workers.
        tier: Optional target memory tier (``"tier0"``, ``"tier1"``, ``"tier2"``, or ``"auto"``).
        prefetch: Schedule Tier-2 shards for asynchronous read-ahead into Tier-1 when ``True``.
        revision: Optional HuggingFace revision.
        cache_dir: Optional HuggingFace cache directory.
        local_files_only: Restrict HuggingFace resolution to cached files.
        token: Optional HuggingFace auth token.
        chunk_size: Maximum shard descriptors per ``LOAD_SHARDS`` RPC.

    Returns:
        Ordered dictionary mapping tensor names to newly provisioned ``densor`` tensors.

    Raises:
        ValueError: If ``device`` is not a densor device, ``tier`` is invalid, or headers are malformed.
    """
    if not str(device).startswith("densor"):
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
                final_dtype = target_dtype if target_dtype is not None else src_dtype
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
        if t.device.type != "densor":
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
        return spec.type == "densor"
    if isinstance(spec, str):
        return spec.strip().lower().startswith("densor")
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
    target_dtype_name = dtype_to_name(dtype_arg) if dtype_arg is not None else None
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
    with torch.device("meta"):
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
    )
    state = load_safetensors(files, dtype=dtype_arg)
    # Filter to model keys when checkpoints carry extra tied/unused entries.
    model_keys = set(model.state_dict().keys())
    filtered = {k: v for k, v in state.items() if k in model_keys}
    missing, unexpected = model.load_state_dict(filtered, strict=False, assign=True)
    _ = missing, unexpected
    # Mark directly loaded params/buffers so missing-key initialization leaves them untouched.
    for param in model.parameters():
        if param.device.type != "meta":
            try:
                setattr(param, "_is_hf_initialized", True)  # noqa: B010
            except Exception:
                pass
    for buffer in model.buffers():
        if buffer is not None and buffer.device.type != "meta":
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
            if param is not None and param.device.type == "meta":
                module._parameters[param_name] = torch.nn.Parameter(
                    torch.empty_like(param, device="cpu"),
                    requires_grad=param.requires_grad,
                )
        for buf_name, buf in list(module._buffers.items()):
            if buf is not None and buf.device.type == "meta":
                module._buffers[buf_name] = torch.empty_like(buf, device="cpu")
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
    _ = target_dtype_name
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
    device: str = "densor:0",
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
    state = load_safetensors(
        source,
        dtype=dtype,
        prefetch=prefetch,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
    )
    model_keys = set(model.state_dict().keys())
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
