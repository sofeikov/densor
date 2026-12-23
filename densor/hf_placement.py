"""Heterogeneous ``device_map`` parsing, disk offloading, and execution hooks for densor."""

from __future__ import annotations

import copy
import inspect
import json
import os
import shutil
import tempfile
import threading
import weakref
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors_file

from .enums import Backend, DeviceTargetKind
from .logging_utils import get_logger
from .runtime import RUNTIME

logger = get_logger(__name__)

_DENSOR_DEVICE_STR = f"{Backend.DENSOR}:0"
_DENSOR_WORKER_PREFIX = f"{Backend.DENSOR}:worker:"
_HOOK_HANDLES_ATTR = "_densor_device_hook_handles"
_HOOK_STATE_ATTR = "_densor_device_hook"
_OFFLOAD_STORE_ATTR = "_densor_offload_store"


@dataclass(frozen=True)
class ParsedDeviceTarget:
    """Normalized representation of a single ``device_map`` target entry."""

    kind: DeviceTargetKind
    canonical: str
    torch_device: torch.device | None
    worker_spec: int | str | None = None


def is_hf_cache_blob(index_path: Path, candidate: Path, resolved: Path) -> bool:
    """Return whether a shard link points into the HuggingFace cache that holds its index.

    A snapshot file links to ``<hub>/models--<id>/blobs/<hash>``. Newer ``huggingface_hub`` versions
    keep large files once for all models, in ``<hub>/blobs/<xx>/<hash>``.

    Args:
        index_path: Index file in ``<hub>/models--<id>/snapshots/<revision>/``.
        candidate: Shard path next to the index.
        resolved: Final target of ``candidate``.

    Returns:
        ``True`` when the target is directly in one of the two blob directories of this cache.
    """
    snapshots = index_path.parent.parent
    if not candidate.is_symlink() or snapshots.name != "snapshots":
        return False
    repo = snapshots.parent
    if resolved.parent == (repo / "blobs").resolve():
        return True
    return repo.name.startswith("models--") and resolved.parent.parent == (repo.parent / "blobs").resolve()


def is_densor_device_spec(spec: Any) -> bool:
    """Return whether a device or device-map specification targets ``densor``.

    Args:
        spec: Device string, ``torch.device``, integer GPU index, or nested mapping/sequence.

    Returns:
        ``True`` when any part of ``spec`` targets unified ``densor:0`` or ``densor:worker:*``.
    """
    if isinstance(spec, torch.device):
        return spec.type == Backend.DENSOR
    if isinstance(spec, str):
        stripped = spec.strip().lower()
        return stripped == Backend.DENSOR or stripped.startswith(f"{Backend.DENSOR}:")
    if isinstance(spec, dict):
        return any(is_densor_device_spec(value) for value in spec.values())
    if isinstance(spec, (list, tuple)):
        return any(is_densor_device_spec(value) for value in spec)
    return False


def canonical_densor_device(spec: Any) -> torch.device:
    """Normalize a unified densor device specification to ``torch.device("densor:0")``.

    Args:
        spec: Densor device string or ``torch.device``.

    Returns:
        Canonical ``torch.device("densor:0")``.

    Raises:
        ValueError: If ``spec`` is not a unified densor device or requests an invalid index.
    """
    if isinstance(spec, torch.device):
        if spec.type != Backend.DENSOR:
            raise ValueError(f"Expected a densor device, got {spec!r}")
        if spec.index not in (None, 0):
            raise ValueError(f"densor exposes a single unified virtual device (densor:0), got {spec}")
        return torch.device(_DENSOR_DEVICE_STR)
    if isinstance(spec, str):
        stripped = spec.strip().lower()
        if stripped == Backend.DENSOR or stripped == _DENSOR_DEVICE_STR:
            return torch.device(_DENSOR_DEVICE_STR)
        if stripped.startswith(f"{Backend.DENSOR}:"):
            raise ValueError(f"densor exposes a single unified virtual device (densor:0), got {spec!r}")
        raise ValueError(f"Expected a densor device, got {spec!r}")
    raise ValueError(f"Expected a densor device string or torch.device, got {spec!r}")


def parse_device_target(spec: Any) -> ParsedDeviceTarget:
    """Parse and validate one ``device_map`` target entry.

    Args:
        spec: Device string (for example ``"densor:0"``, ``"densor:worker:0"``,
            ``"densor:worker:cuda-w1"``, ``"cpu"``, ``"disk"``, ``"cuda:0"``),
            ``torch.device``, or integer CUDA device index.

    Returns:
        Normalized :class:`ParsedDeviceTarget`.

    Raises:
        ValueError: If ``spec`` is empty, targets ``meta`` or ``densor:1+``, or is malformed.
    """
    if isinstance(spec, bool):
        raise ValueError(f"Unsupported device_map target: {spec!r}")
    if isinstance(spec, int):
        if spec < 0:
            raise ValueError(f"Device index must be non-negative, got {spec!r}")
        dev_str = f"{Backend.CUDA}:{spec}"
        return ParsedDeviceTarget(
            kind=DeviceTargetKind.OTHER,
            canonical=dev_str,
            torch_device=torch.device(dev_str),
        )
    if isinstance(spec, torch.device):
        if spec.type == Backend.DENSOR:
            dev = canonical_densor_device(spec)
            return ParsedDeviceTarget(
                kind=DeviceTargetKind.DENSOR,
                canonical=_DENSOR_DEVICE_STR,
                torch_device=dev,
            )
        if spec.type == Backend.CPU:
            return ParsedDeviceTarget(
                kind=DeviceTargetKind.CPU,
                canonical=str(Backend.CPU),
                torch_device=torch.device(Backend.CPU),
            )
        if spec.type == Backend.META:
            raise ValueError("meta device is not a valid execution target in device_map")
        return ParsedDeviceTarget(
            kind=DeviceTargetKind.OTHER,
            canonical=str(spec),
            torch_device=spec,
        )
    if isinstance(spec, str):
        raw = spec.strip()
        if not raw:
            raise ValueError("device_map target string must not be empty")
        lowered = raw.lower()
        if lowered == Backend.DENSOR or lowered == _DENSOR_DEVICE_STR:
            return ParsedDeviceTarget(
                kind=DeviceTargetKind.DENSOR,
                canonical=_DENSOR_DEVICE_STR,
                torch_device=torch.device(_DENSOR_DEVICE_STR),
            )
        if lowered.startswith(_DENSOR_WORKER_PREFIX):
            suffix = raw[len(_DENSOR_WORKER_PREFIX) :].strip()
            if not suffix:
                raise ValueError(
                    f"densor worker target requires an index or worker name after {_DENSOR_WORKER_PREFIX!r}, got {spec!r}"
                )
            if suffix.isdigit():
                worker_idx = int(suffix)
                return ParsedDeviceTarget(
                    kind=DeviceTargetKind.DENSOR_WORKER,
                    canonical=f"{_DENSOR_WORKER_PREFIX}{worker_idx}",
                    torch_device=torch.device(_DENSOR_DEVICE_STR),
                    worker_spec=worker_idx,
                )
            return ParsedDeviceTarget(
                kind=DeviceTargetKind.DENSOR_WORKER,
                canonical=f"{_DENSOR_WORKER_PREFIX}{suffix}",
                torch_device=torch.device(_DENSOR_DEVICE_STR),
                worker_spec=suffix,
            )
        if lowered.startswith(f"{Backend.DENSOR}:"):
            raise ValueError(
                f"densor exposes a single unified virtual device (densor:0) or pinned worker "
                f"target (densor:worker:<idx-or-name>), got {spec!r}"
            )
        if lowered == Backend.CPU:
            return ParsedDeviceTarget(
                kind=DeviceTargetKind.CPU,
                canonical=str(Backend.CPU),
                torch_device=torch.device(Backend.CPU),
            )
        if lowered == "disk":
            return ParsedDeviceTarget(
                kind=DeviceTargetKind.DISK,
                canonical="disk",
                torch_device=None,
            )
        if lowered == Backend.META:
            raise ValueError("meta device is not a valid execution target in device_map")
        try:
            dev_obj = torch.device(lowered)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(f"Unsupported device_map target: {spec!r}") from exc
        if dev_obj.type == Backend.META:
            raise ValueError("meta device is not a valid execution target in device_map")
        return ParsedDeviceTarget(
            kind=DeviceTargetKind.OTHER,
            canonical=str(dev_obj),
            torch_device=dev_obj,
        )
    raise ValueError(f"Unsupported device_map target: {spec!r}")


def normalize_densor_device_map(device_map: Any) -> dict[str, str]:
    """Validate and normalize a densor-targeted device map (uniform or heterogeneous).

    Args:
        device_map: A densor device string, ``torch.device``, or a device-map dictionary
            containing at least one ``densor`` or ``densor:worker:*`` entry.

    Returns:
        Dictionary mapping module prefix keys to canonical target strings.

    Raises:
        ValueError: If the map is empty, contains no densor entry, or holds an invalid target.
    """
    if isinstance(device_map, (str, torch.device)):
        parsed = parse_device_target(device_map)
        if parsed.kind not in (DeviceTargetKind.DENSOR, DeviceTargetKind.DENSOR_WORKER):
            raise ValueError(f"Expected a densor device_map target, got {device_map!r}")
        return {"": parsed.canonical}
    if isinstance(device_map, dict):
        if not device_map:
            raise ValueError("device_map is empty; pass device_map='densor:0'")
        normalized: dict[str, str] = {}
        has_densor = False
        for key, value in device_map.items():
            parsed = parse_device_target(value)
            if parsed.kind in (DeviceTargetKind.DENSOR, DeviceTargetKind.DENSOR_WORKER):
                has_densor = True
            normalized[str(key)] = parsed.canonical
        if not has_densor:
            raise ValueError(f"device_map contains no densor target: {device_map!r}")
        return normalized
    raise ValueError(f"Unsupported densor device_map specification: {device_map!r}")


def is_uniform_densor_map(normalized_map: Mapping[str, str]) -> bool:
    """Return ``True`` when every entry in ``normalized_map`` targets unified ``"densor:0"``.

    Args:
        normalized_map: Canonicalized device-map dictionary.

    Returns:
        ``True`` if all values equal ``"densor:0"``.
    """
    return bool(normalized_map) and all(val == _DENSOR_DEVICE_STR for val in normalized_map.values())


def has_non_densor_targets(normalized_map: Mapping[str, str]) -> bool:
    """Return ``True`` when ``normalized_map`` includes ``cpu``, ``disk``, or other non-densor targets.

    Args:
        normalized_map: Canonicalized device-map dictionary.

    Returns:
        ``True`` if any entry targets a device outside ``densor:0`` / ``densor:worker:*``.
    """
    for val in normalized_map.values():
        parsed = parse_device_target(val)
        if parsed.kind not in (DeviceTargetKind.DENSOR, DeviceTargetKind.DENSOR_WORKER):
            return True
    return False


def has_heterogeneous_targets(normalized_map: Mapping[str, str]) -> bool:
    """Return ``True`` when a device map requires per-module placement or dispatch hooks.

    Args:
        normalized_map: Canonicalized device-map dictionary.

    Returns:
        ``True`` if any entry uses ``densor:worker:*``, ``cpu``, ``disk``, or another device.
    """
    return not is_uniform_densor_map(normalized_map)


def resolve_key_target(key: str, normalized_map: Mapping[str, str]) -> ParsedDeviceTarget:
    """Resolve a parameter, buffer, or module name using longest-prefix matching.

    For example, with ``{"model.layers.0": "densor:worker:0", "": "densor:0"}``,
    ``"model.layers.0.mlp.weight"`` matches ``"model.layers.0"``.

    Args:
        key: Dotted module, parameter, or buffer name.
        normalized_map: Canonicalized device-map dictionary.

    Returns:
        Matched :class:`ParsedDeviceTarget`.

    Raises:
        ValueError: If no key in ``normalized_map`` matches ``key``.
    """
    if key in normalized_map:
        return parse_device_target(normalized_map[key])
    best_prefix: str | None = None
    best_len = -1
    for prefix in normalized_map:
        if prefix == "":
            if best_len < 0:
                best_prefix = ""
                best_len = 0
        elif key.startswith(prefix + ".") and len(prefix) > best_len:
            best_prefix = prefix
            best_len = len(prefix)
    if best_prefix is None:
        raise ValueError(f"Key {key!r} is not covered by device_map keys: {sorted(normalized_map.keys())[:10]}")
    return parse_device_target(normalized_map[best_prefix])


def resolve_worker_index(worker_spec: int | str, cluster: Any) -> int:
    """Resolve a worker index or worker name against ``cluster.workers``.

    Args:
        worker_spec: Non-negative worker index or exact worker display name.
        cluster: Active ``ClusterClient`` exposing ``workers``.

    Returns:
        Validated integer worker index in ``[0, len(cluster.workers))``.

    Raises:
        ValueError: If ``worker_spec`` is out of range or does not match any worker name.
    """
    workers = list(getattr(cluster, "workers", ()))
    n_workers = len(workers)
    if n_workers == 0:
        raise ValueError("Cannot resolve densor worker target: no workers are connected")
    if isinstance(worker_spec, bool):
        raise ValueError(f"Invalid densor worker specifier: {worker_spec!r}")
    if isinstance(worker_spec, int):
        if 0 <= worker_spec < n_workers:
            return int(worker_spec)
        raise ValueError(
            f"densor worker index {worker_spec} out of range for {n_workers} connected worker(s)"
        )
    target = str(worker_spec).strip()
    if target.isdigit():
        idx = int(target)
        if 0 <= idx < n_workers:
            return idx
        raise ValueError(f"densor worker index {idx} out of range for {n_workers} connected worker(s)")
    for idx, worker in enumerate(workers):
        if str(getattr(worker, "name", "")) == target:
            return idx
    available = [str(getattr(w, "name", f"worker-{i}")) for i, w in enumerate(workers)]
    raise ValueError(f"Unknown densor worker name {worker_spec!r}; available workers: {available}")


def _parse_memory_budget_bytes(value: Any) -> int:
    """Convert a ``max_memory`` value (int, float, or human-readable string) to bytes.

    Args:
        value: Numeric byte budget or size string such as ``"4GiB"`` or ``"512MB"``.

    Returns:
        Integer byte budget.

    Raises:
        ValueError: If ``value`` cannot be parsed as a non-negative byte size.
    """
    if isinstance(value, bool):
        raise ValueError(f"Invalid max_memory budget: {value!r}")
    if isinstance(value, (int, float)):
        if value < 0:
            raise ValueError(f"max_memory budget must be non-negative, got {value!r}")
        return int(value)
    if isinstance(value, str):
        stripped = value.strip().lower()
        units = {
            "tib": 1024**4,
            "gib": 1024**3,
            "mib": 1024**2,
            "kib": 1024,
            "tb": 1000**4,
            "gb": 1000**3,
            "mb": 1000**2,
            "kb": 1000,
            "b": 1,
        }
        for suffix, scale in units.items():
            if stripped.endswith(suffix):
                num_str = stripped[: -len(suffix)].strip()
                num = float(num_str)
                if num < 0:
                    raise ValueError(f"max_memory budget must be non-negative, got {value!r}")
                return int(num * scale)
        parsed = int(stripped)
        if parsed < 0:
            raise ValueError(f"max_memory budget must be non-negative, got {value!r}")
        return parsed
    raise ValueError(f"Unsupported max_memory budget value: {value!r}")


def _estimate_module_bytes(module: torch.nn.Module) -> int:
    """Estimate total parameter and persistent buffer bytes for ``module``.

    Args:
        module: Target PyTorch module (may reside on ``meta`` device).

    Returns:
        Sum of ``numel * element_size`` across parameters and buffers.
    """
    total = 0
    seen: set[int] = set()
    for tensor in list(module.parameters()) + [b for b in module.buffers() if b is not None]:
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        total += int(tensor.numel()) * int(tensor.element_size())
    return total


def _collect_placement_blocks(model: torch.nn.Module) -> list[tuple[str, int]]:
    """Collect ordered ``(module_prefix, byte_size)`` blocks for ``device_map="auto"`` inference.

    The items of a ``ModuleList`` are blocks, at any depth. *Example:* the blocks of an encoder-decoder
    model are ``model.encoder.layers.0`` and so on. A ``Sequential`` counts as a list if one of its
    items has modules of its own, as in the stages of a convolutional network. A block does not
    become smaller blocks, even if it has a list of its own, such as the experts of a layer. One
    exception is an item of a ``Sequential`` that is the only one of its class and has a ``ModuleList``,
    such as the encoder in ``Sequential(embedding, encoder, head)``.

    Args:
        model: Meta-initialized or materialized model.

    Returns:
        Ordered list of leaf/block module prefixes with estimated byte sizes.
    """
    blocks: list[tuple[str, int]] = []

    def _is_list(module: torch.nn.Module) -> bool:
        """Tell if the items of a module are blocks."""
        if isinstance(module, torch.nn.ModuleList):
            return True
        return isinstance(module, torch.nn.Sequential) and any(len(item._modules) > 0 for item in module)

    def _has_layers(parent: torch.nn.Module, item: torch.nn.Module) -> bool:
        """Tell if an item of a list is not a layer, but a part with a list of layers."""
        if not isinstance(parent, torch.nn.Sequential):
            return False
        if isinstance(item, torch.nn.Sequential):
            return _is_list(item)
        alone = sum(type(other) is type(item) for other in parent) == 1
        return alone and any(isinstance(part, torch.nn.ModuleList) for part in item.modules())

    def _visit(module: torch.nn.Module, name: str) -> None:
        """Add the blocks of a module."""
        if name and not any(_is_list(part) for part in module.modules()):
            blocks.append((name, _estimate_module_bytes(module)))
            return
        own = [*module.parameters(recurse=False), *module.buffers(recurse=False)]
        if name and own:
            # Longer names win over this one, so it holds only the tensors of the module itself.
            blocks.append((name, sum(int(t.numel()) * int(t.element_size()) for t in own)))
        for child_name, child in module.named_children():
            path = f"{name}.{child_name}" if name else child_name
            if _is_list(module) and not _has_layers(module, child):
                blocks.append((path, _estimate_module_bytes(child)))
            else:
                _visit(child, path)

    _visit(model, "")
    own_tensors = [*model.parameters(recurse=False), *model.buffers(recurse=False)]
    if not blocks or own_tensors:
        blocks.append(("", sum(int(t.numel()) * int(t.element_size()) for t in own_tensors)))
    return blocks


def _host_capacity_bytes(info: Mapping[str, Any]) -> int:
    """Return the Tier-1 bytes that a worker can really hold now.

    Args:
        info: Telemetry of the worker.

    Returns:
        Tier-1 budget, or less if the host has not enough free RAM next to the reserve.
    """
    budget = int(info.get("tier1_total", 0))
    total = int(info.get("host_ram_total", 0))
    reserve = int(info.get("ram_reserve", 0))
    if budget <= 0 or total <= 0 or reserve <= 0:
        return budget
    free = total - int(info.get("host_ram_used", 0))
    return min(budget, max(0, int(info.get("host_pool_bytes", 0)) + free - reserve))


def _worker_total_capacity_bytes(worker_spec: int | str | None) -> int:
    """Return Tier-0 + Tier-1 + Tier-2 capacity bytes for all workers or one pinned worker.

    Args:
        worker_spec: ``None`` for aggregate cluster capacity, or a worker index/name.

    Returns:
        Capacity in bytes.

    Raises:
        RuntimeError: If cluster telemetry cannot be queried.
        ValueError: If ``worker_spec`` does not match any connected worker.
    """
    cluster = RUNTIME._get_cluster()
    if cluster is None:
        try:
            cluster = RUNTIME.connect()
        except Exception as exc:
            raise RuntimeError(f"Unable to determine densor cluster capacity: {exc}") from exc
    infos = RUNTIME.cluster_info()
    if worker_spec is not None:
        w_idx = resolve_worker_index(worker_spec, cluster)
        info = infos[w_idx]
        total = (
            int(info.get("tier0_total", info.get("total_vram", 0)))
            + _host_capacity_bytes(info)
            + int(info.get("tier2_total", 0))
        )
        if total <= 0:
            raise RuntimeError(f"densor worker {worker_spec!r} reported zero memory capacity")
        return total
    total = 0
    for info in infos:
        total += int(info.get("tier0_total", info.get("total_vram", 0)))
        total += _host_capacity_bytes(info)
        total += int(info.get("tier2_total", 0))
    if total <= 0:
        raise RuntimeError("densor cluster reported zero unified memory capacity")
    return total


def infer_heterogeneous_device_map(
    model: torch.nn.Module,
    max_memory: Mapping[Any, Any],
) -> dict[str, str]:
    """Greedily infer a heterogeneous ``device_map`` from ``max_memory`` budgets.

    Devices are ordered with densor targets first (unified ``densor:0``, then
    ``densor:worker:*``), then other accelerators, then ``cpu``, and finally ``disk``.

    Args:
        model: Meta-initialized or materialized model.
        max_memory: Mapping from device target specs to byte budgets (or ``None`` to
            auto-query densor cluster capacity).

    Returns:
        Normalized dictionary mapping module prefixes to canonical target strings.

    Raises:
        ValueError: If ``max_memory`` is empty, contains no densor target, or has invalid entries.
    """
    if not max_memory:
        raise ValueError("max_memory must be a non-empty dictionary")

    buckets: dict[str, tuple[ParsedDeviceTarget, int]] = {}
    for raw_key, raw_budget in max_memory.items():
        parsed = parse_device_target(raw_key)
        if raw_budget is None:
            if parsed.kind == DeviceTargetKind.DENSOR:
                budget = _worker_total_capacity_bytes(None)
            elif parsed.kind == DeviceTargetKind.DENSOR_WORKER:
                budget = _worker_total_capacity_bytes(parsed.worker_spec)
            elif parsed.kind == DeviceTargetKind.DISK:
                budget = 1 << 62
            else:
                raise ValueError(f"max_memory entry {raw_key!r} requires an explicit byte budget")
        else:
            budget = _parse_memory_budget_bytes(raw_budget)
        buckets[parsed.canonical] = (parsed, budget)

    has_densor = any(
        parsed.kind in (DeviceTargetKind.DENSOR, DeviceTargetKind.DENSOR_WORKER)
        for parsed, _ in buckets.values()
    )
    if not has_densor:
        raise ValueError("max_memory contains no densor target")

    def _priority(item: tuple[str, tuple[ParsedDeviceTarget, int]]) -> int:
        """Rank device buckets so densor targets fill before other accelerators, CPU, and disk.

        Args:
            item: Tuple of ``(canonical_device, (parsed_target, budget_bytes))``.

        Returns:
            Integer sort key (lower is filled first).
        """
        kind = item[1][0].kind
        if kind == DeviceTargetKind.DENSOR:
            return 0
        if kind == DeviceTargetKind.DENSOR_WORKER:
            return 1
        if kind == DeviceTargetKind.OTHER:
            return 2
        if kind == DeviceTargetKind.CPU:
            return 3
        return 4

    ordered = sorted(buckets.items(), key=_priority)
    remaining: dict[str, int] = {canon: budget for canon, (_parsed, budget) in ordered}
    fallback_target = ordered[-1][0]

    blocks = _collect_placement_blocks(model)
    device_map: dict[str, str] = {}
    cursor = 0
    for block_name, nbytes in blocks:
        chosen: str | None = None
        for idx in range(cursor, len(ordered)):
            canon = ordered[idx][0]
            if nbytes <= remaining[canon] or remaining[canon] > 0 and idx == len(ordered) - 1:
                chosen = canon
                remaining[canon] = max(0, remaining[canon] - nbytes)
                cursor = idx
                break
        if chosen is None:
            chosen = fallback_target
            remaining[chosen] = max(0, remaining[chosen] - nbytes)
        device_map[block_name] = chosen
    return device_map


@dataclass(frozen=True)
class _SafetensorsDiskRef:
    """Zero-copy pointer to a tensor stored inside a local ``.safetensors`` file."""

    path: Path
    ckpt_key: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    target_dtype: torch.dtype | None = None


@dataclass(frozen=True)
class _StoredDiskRef:
    """Pointer to a materialized tensor written into an offload folder."""

    file_path: Path
    tensor_key: str
    shape: tuple[int, ...]
    dtype: torch.dtype


class DensorDiskOffloadStore:
    """Lazy on-demand disk storage for ``device_map`` modules assigned to ``"disk"``.

    Supports two backends: zero-copy references directly into local ``.safetensors``
    checkpoint files, and materialized safetensors files inside ``offload_folder``
    (or a managed temporary directory cleaned up when :meth:`close` is called).
    """

    def __init__(self, offload_folder: str | os.PathLike[str] | None = None) -> None:
        """Initialize a disk offload store.

        Args:
            offload_folder: Optional persistent directory for materialized offloaded tensors.
                When ``None``, a temporary directory is created lazily only if needed.
        """
        self._lock: threading.RLock = threading.RLock()
        self._explicit_dir: Path | None = Path(offload_folder).expanduser().resolve() if offload_folder else None
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._safetensors_refs: dict[str, _SafetensorsDiskRef] = {}
        self._stored_refs: dict[str, _StoredDiskRef] = {}
        self._closed: bool = False

    def _ensure_dir(self) -> Path:
        """Return the writable offload directory, creating it lazily if needed.

        Returns:
            Path to an existing writable directory.
        """
        if self._explicit_dir is not None:
            self._explicit_dir.mkdir(parents=True, exist_ok=True)
            return self._explicit_dir
        if self._temp_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="densor-offload-")
        return Path(self._temp_dir.name)

    @staticmethod
    def _safe_filename(key: str) -> str:
        """Convert a dotted state-dict key into a safe filesystem filename.

        Args:
            key: Parameter or buffer key name.

        Returns:
            Sanitized ``.safetensors`` filename.
        """
        cleaned = key.replace("/", "_").replace("\\", "_").replace("..", "__")
        return f"{cleaned}.safetensors"

    def register_safetensors_ref(
        self,
        model_key: str,
        path: Path,
        ckpt_key: str,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        target_dtype: torch.dtype | None = None,
    ) -> None:
        """Register a zero-copy reference to a tensor inside a local ``.safetensors`` file.

        Args:
            model_key: Target model ``state_dict`` key.
            path: Local path to the safetensors shard file.
            ckpt_key: Tensor key inside ``path``.
            shape: Expected tensor shape.
            dtype: Stored tensor dtype in the file.
            target_dtype: Optional dtype conversion applied upon load.
        """
        with self._lock:
            self._safetensors_refs[model_key] = _SafetensorsDiskRef(
                path=path.resolve(),
                ckpt_key=ckpt_key,
                shape=tuple(int(d) for d in shape),
                dtype=dtype,
                target_dtype=target_dtype,
            )
            self._stored_refs.pop(model_key, None)

    def store_tensor(self, model_key: str, tensor: torch.Tensor) -> None:
        """Serialize a tensor onto disk inside the offload directory.

        Args:
            model_key: Target model ``state_dict`` key.
            tensor: Tensor to offload (moved to CPU before writing).
        """
        cpu_t = tensor.detach().to(Backend.CPU).contiguous()
        with self._lock:
            out_dir = self._ensure_dir()
            file_path = out_dir / self._safe_filename(model_key)
            save_safetensors_file({model_key: cpu_t}, str(file_path))
            self._stored_refs[model_key] = _StoredDiskRef(
                file_path=file_path,
                tensor_key=model_key,
                shape=tuple(int(d) for d in cpu_t.shape),
                dtype=cpu_t.dtype,
            )
            self._safetensors_refs.pop(model_key, None)
            self._write_index_locked(out_dir)

    def _write_index_locked(self, out_dir: Path) -> None:
        """Persist a lightweight ``index.json`` describing materialized offloaded tensors.

        Args:
            out_dir: Offload directory containing materialized ``.safetensors`` files.
        """
        index_data = {
            key: {"file": ref.file_path.name, "shape": list(ref.shape), "dtype": str(ref.dtype)}
            for key, ref in self._stored_refs.items()
        }
        try:
            (out_dir / "index.json").write_text(json.dumps(index_data, indent=2), encoding="utf-8")
        except OSError:
            pass

    def has_key(self, model_key: str) -> bool:
        """Return whether ``model_key`` is registered in this offload store.

        Args:
            model_key: Model ``state_dict`` key.

        Returns:
            ``True`` when the key can be loaded lazily from disk.
        """
        with self._lock:
            return model_key in self._safetensors_refs or model_key in self._stored_refs

    def keys(self) -> list[str]:
        """Return all registered offloaded tensor keys.

        Returns:
            Combined list of zero-copy and materialized tensor keys.
        """
        with self._lock:
            return list(dict.fromkeys([*self._safetensors_refs.keys(), *self._stored_refs.keys()]))

    def load_tensor(self, model_key: str, device: torch.device | str) -> torch.Tensor:
        """Load one offloaded tensor onto ``device``.

        Args:
            model_key: Registered model ``state_dict`` key.
            device: Target execution device (for example ``torch.device("densor:0")`` or ``"cpu"``).

        Returns:
            Materialized tensor on ``device``.

        Raises:
            KeyError: If ``model_key`` is not present in the offload store.
        """
        target_dev = torch.device(device)
        with self._lock:
            sf_ref = self._safetensors_refs.get(model_key)
            st_ref = self._stored_refs.get(model_key)
        if sf_ref is not None:
            with safe_open(str(sf_ref.path), framework="pt", device=str(Backend.CPU)) as fh:
                tensor = fh.get_tensor(sf_ref.ckpt_key)
            if sf_ref.target_dtype is not None and tensor.dtype != sf_ref.target_dtype:
                tensor = tensor.to(dtype=sf_ref.target_dtype)
            return tensor.to(target_dev) if target_dev.type != Backend.CPU else tensor
        if st_ref is not None:
            with safe_open(str(st_ref.file_path), framework="pt", device=str(Backend.CPU)) as fh:
                tensor = fh.get_tensor(st_ref.tensor_key)
            return tensor.to(target_dev) if target_dev.type != Backend.CPU else tensor
        raise KeyError(f"Offloaded tensor {model_key!r} not found in DensorDiskOffloadStore")

    def close(self) -> None:
        """Release any managed temporary offload directory and clear tracked references."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._safetensors_refs.clear()
            self._stored_refs.clear()
            if self._temp_dir is not None:
                try:
                    self._temp_dir.cleanup()
                except Exception:
                    shutil.rmtree(self._temp_dir.name, ignore_errors=True)
                self._temp_dir = None

    def __del__(self) -> None:
        """Best-effort cleanup of managed temporary offload files on garbage collection."""
        try:
            self.close()
        except Exception:
            pass


def _move_tensors_to_device(obj: Any, device: torch.device, *, skip_keys: Collection[str] = ()) -> Any:
    """Recursively move tensor leaves inside ``obj`` onto ``device``.

    Args:
        obj: Input positional/keyword argument value.
        device: Target execution device.
        skip_keys: Optional dict keys left untouched.

    Returns:
        Structure with tensor leaves residing on ``device``. A list or a dict without a moved tensor is the
        same object, because some models write into a list that they get, for example a counter.
    """
    if isinstance(obj, torch.Tensor):
        if obj.device == device:
            return obj
        if obj.device.type == Backend.META:
            return obj
        return obj.to(device)
    if isinstance(obj, tuple):
        moved = [_move_tensors_to_device(x, device, skip_keys=skip_keys) for x in obj]
        if hasattr(obj, "_fields"):
            return type(obj)(*moved)
        return tuple(moved)
    if isinstance(obj, list):
        moved = [_move_tensors_to_device(x, device, skip_keys=skip_keys) for x in obj]
        return obj if all(new is old for new, old in zip(moved, obj, strict=True)) else moved
    if isinstance(obj, dict):
        moved_items = {
            k: (v if k in skip_keys else _move_tensors_to_device(v, device, skip_keys=skip_keys))
            for k, v in obj.items()
        }
        if all(v is obj[k] for k, v in moved_items.items()):
            return obj
        if type(obj) is dict:
            return moved_items
        # The output class of a model is a dict that also has attributes and integer indices.
        same = copy.copy(obj)
        for k, v in moved_items.items():
            if v is not obj[k]:
                same[k] = v
        return same
    return obj


def _select_main_device(normalized_map: Mapping[str, str], explicit: torch.device | str | None) -> torch.device:
    """Pick the primary execution device used for disk-offloaded modules and dispatch.

    Args:
        normalized_map: Canonicalized heterogeneous device map.
        explicit: Optional user-supplied ``main_device``.

    Returns:
        Resolved non-disk :class:`torch.device`.
    """
    if explicit is not None:
        parsed = parse_device_target(explicit)
        if parsed.torch_device is not None:
            return parsed.torch_device
    for value in normalized_map.values():
        parsed = parse_device_target(value)
        if parsed.kind in (DeviceTargetKind.DENSOR, DeviceTargetKind.DENSOR_WORKER):
            return torch.device(_DENSOR_DEVICE_STR)
    for value in normalized_map.values():
        parsed = parse_device_target(value)
        if parsed.kind == DeviceTargetKind.OTHER and parsed.torch_device is not None:
            return parsed.torch_device
    return torch.device(Backend.CPU)


def _clear_existing_device_hooks(model: torch.nn.Module) -> None:
    """Remove any previously registered Densor heterogeneous dispatch hooks from ``model``.

    Args:
        model: Target model to clean up before re-dispatching.
    """
    for mod in model.modules():
        handles = getattr(mod, _HOOK_HANDLES_ATTR, None)
        if handles:
            for handle in handles:
                try:
                    handle.remove()
                except Exception:
                    pass
            setattr(mod, _HOOK_HANDLES_ATTR, [])
        if hasattr(mod, _HOOK_STATE_ATTR):
            delattr(mod, _HOOK_STATE_ATTR)


class DensorDeviceAlignHook:
    """Forward pre/post hook aligning module inputs and lazily loading disk-offloaded weights."""

    def __init__(
        self,
        *,
        module_name: str,
        execution_device: torch.device,
        is_disk_offload: bool = False,
        offload_store: DensorDiskOffloadStore | None = None,
        offload_buffers: bool = False,
        skip_keys: Collection[str] = (),
        io_output_device: torch.device | None = None,
    ) -> None:
        """Configure device-alignment and optional disk-offload behavior for one module.

        Args:
            module_name: Dotted module name within the root model.
            execution_device: Device where the module executes its forward pass.
            is_disk_offload: Load weights on demand from ``offload_store`` when ``True``.
            offload_store: Backing :class:`DensorDiskOffloadStore` for disk-offloaded tensors.
            offload_buffers: Also offload/materialize module buffers when ``True``.
            skip_keys: Dict keys excluded from recursive tensor device transfer.
            io_output_device: Optional device to move outputs back to after forward.
        """
        self.module_name: str = module_name
        self.execution_device: torch.device = execution_device
        self.is_disk_offload: bool = is_disk_offload
        self.offload_store: DensorDiskOffloadStore | None = offload_store
        self.offload_buffers: bool = offload_buffers
        self.skip_keys: frozenset[str] = frozenset(skip_keys)
        self.io_output_device: torch.device | None = io_output_device
        self._loaded_params: list[tuple[str, torch.nn.Parameter]] = []
        self._loaded_buffers: list[tuple[str, torch.Tensor]] = []
        self._call_depth: int = 0

    def _qualified_key(self, name: str) -> str:
        """Build the full model ``state_dict`` key for a direct child parameter or buffer.

        Args:
            name: Direct attribute name inside the hooked module.

        Returns:
            Full dotted key name.
        """
        return f"{self.module_name}.{name}" if self.module_name else name

    def pre_forward(
        self,
        module: torch.nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Materialize disk-offloaded tensors (if any) and move inputs to ``execution_device``.

        Args:
            module: Hooked PyTorch module.
            args: Forward positional arguments.
            kwargs: Forward keyword arguments.

        Returns:
            Transformed ``(args, kwargs)`` tuple on ``execution_device``.
        """
        self._call_depth += 1
        if self.is_disk_offload and self.offload_store is not None and self._call_depth == 1:
            self._loaded_params = []
            self._loaded_buffers = []
            for p_name, param in list(module._parameters.items()):
                if param is None:
                    continue
                full_key = self._qualified_key(p_name)
                if param.device.type == Backend.META and self.offload_store.has_key(full_key):
                    loaded = self.offload_store.load_tensor(full_key, self.execution_device)
                    new_param = torch.nn.Parameter(loaded, requires_grad=param.requires_grad)
                    new_param.__dict__.update(getattr(param, "__dict__", {}))
                    self._loaded_params.append((p_name, param))
                    module._parameters[p_name] = new_param
            if self.offload_buffers:
                for b_name, buf in list(module._buffers.items()):
                    if buf is None:
                        continue
                    full_key = self._qualified_key(b_name)
                    if buf.device.type == Backend.META and self.offload_store.has_key(full_key):
                        loaded_buf = self.offload_store.load_tensor(full_key, self.execution_device)
                        self._loaded_buffers.append((b_name, buf))
                        module._buffers[b_name] = loaded_buf
        moved_args = _move_tensors_to_device(args, self.execution_device, skip_keys=self.skip_keys)
        moved_kwargs = _move_tensors_to_device(kwargs, self.execution_device, skip_keys=self.skip_keys)
        return moved_args, moved_kwargs

    def post_forward(
        self,
        module: torch.nn.Module,
        _args: tuple[Any, ...],
        _kwargs: dict[str, Any],
        output: Any,
    ) -> Any:
        """Release materialized disk-offloaded weights back to ``meta`` placeholders.

        Args:
            module: Hooked PyTorch module.
            _args: Forward positional arguments (unused).
            _kwargs: Forward keyword arguments (unused).
            output: Forward return value.

        Returns:
            Output tensor structure (moved to ``io_output_device`` when configured).
        """
        self._call_depth = max(0, self._call_depth - 1)
        if self.is_disk_offload and self._call_depth == 0:
            had_densor = False
            for p_name, meta_param in self._loaded_params:
                current = module._parameters.get(p_name)
                if current is not None and current.device.type == Backend.DENSOR:
                    had_densor = True
                module._parameters[p_name] = meta_param
            for b_name, meta_buf in self._loaded_buffers:
                current_b = module._buffers.get(b_name)
                if current_b is not None and current_b.device.type == Backend.DENSOR:
                    had_densor = True
                module._buffers[b_name] = meta_buf
            self._loaded_params = []
            self._loaded_buffers = []
            if had_densor:
                RUNTIME.sweep_freed()
        if self.io_output_device is not None:
            return _move_tensors_to_device(output, self.io_output_device, skip_keys=self.skip_keys)
        return output


class _StageInputHook:
    """Forward pre-hook that marks the input of a pinned module for the worker of the module."""

    def __init__(self, worker_idx: int) -> None:
        """Create the hook.

        Args:
            worker_idx: Worker that holds the weights of the module.
        """
        self.worker_idx: int = worker_idx

    def __call__(self, _module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        """Mark the first positional argument.

        Masks and position tables are other arguments. All layers of the worker share their cached copy.

        Args:
            _module: Module that runs next.
            args: Positional arguments of the module.
        """
        RUNTIME.move_model_run(self.worker_idx)
        if args:
            RUNTIME._enter_stage(args[0], self.worker_idx)


class _ModelRun:
    """Forward function of a pinned model that keeps its new tensors whole on its workers.

    *Example:* a model on worker 1 makes a table of 2,048 positions. Without the rule, each worker gets a
    part of the table, and the parts must cross the network before the model can use them.

    A hook after the call is not enough for the end of the rule, because PyTorch does not run it when the
    user stops the call with Ctrl-C. The model is a weak reference, so the workers free its memory as soon
    as the user deletes it.
    """

    def __init__(self, model: torch.nn.Module, worker_idx: int) -> None:
        """Replace the forward function of a model.

        Args:
            model: Pinned model.
            worker_idx: Worker of the first layers.
        """
        self.model: weakref.ref[torch.nn.Module] = weakref.ref(model)
        self.worker_idx: int = worker_idx
        self.before: Callable[..., Any] | None = model.__dict__.get("forward")
        # transformers reads the names of the arguments.
        self.__signature__: inspect.Signature = inspect.signature(model.forward)
        model.__dict__["forward"] = self

    def __getstate__(self) -> dict[str, Any]:
        """Return the state for a copy. It names the model, so the copy of a model calls the copy.

        Returns:
            Attributes with the model itself.
        """
        return {**self.__dict__, "model": self.model()}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Set the state of a copy.

        Args:
            state: Result of :meth:`__getstate__`.
        """
        self.__dict__.update(state)
        self.model = weakref.ref(state["model"])

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run the model with the rule.

        Args:
            *args: Positional arguments of the model.
            **kwargs: Keyword arguments of the model.

        Returns:
            Output of the model.

        Raises:
            ReferenceError: If the model does not exist any more.
        """
        model = self.model()
        if model is None:
            raise ReferenceError("The model of this forward function was deleted")
        RUNTIME.start_model_run(self.worker_idx)
        try:
            return type(model).forward(model, *args, **kwargs) if self.before is None else self.before(*args, **kwargs)
        finally:
            RUNTIME.end_model_run()

    def remove(self) -> None:
        """Give the model its own function back, unless other code replaced it since. Hook handles have this method too."""
        model = self.model()
        if model is None or model.__dict__.get("forward") is not self:
            return
        del model.__dict__["forward"]
        if self.before is not None:
            model.__dict__["forward"] = self.before


def _clone_cross_device_tied_weights(
    model: torch.nn.Module,
    normalized_map: Mapping[str, str],
) -> None:
    """Break pointer sharing when tied parameters live on different target devices.

    Args:
        model: Model whose state dictionary may contain tied parameters.
        normalized_map: Canonicalized heterogeneous device map.
    """
    seen: dict[int, tuple[str, torch.nn.Parameter]] = {}
    for mod_name, mod in model.named_modules():
        for p_name, param in list(mod._parameters.items()):
            if param is None:
                continue
            full_key = f"{mod_name}.{p_name}" if mod_name else p_name
            target = resolve_key_target(full_key, normalized_map)
            pid = id(param)
            if pid not in seen:
                seen[pid] = (target.canonical, param)
                continue
            first_canon, first_param = seen[pid]
            if first_canon == target.canonical:
                continue
            if target.kind == DeviceTargetKind.DISK:
                mod._parameters[p_name] = torch.nn.Parameter(
                    torch.empty(tuple(first_param.shape), dtype=first_param.dtype, device=Backend.META),
                    requires_grad=first_param.requires_grad,
                )
            elif target.torch_device is not None and first_param.device.type != Backend.META:
                cloned = first_param.detach().to(target.torch_device).clone()
                mod._parameters[p_name] = torch.nn.Parameter(cloned, requires_grad=first_param.requires_grad)


def _move_tensor_to_target(
    tensor: torch.Tensor,
    target: ParsedDeviceTarget,
    *,
    cluster: Any = None,
) -> torch.Tensor:
    """Move a non-meta tensor onto ``target`` (supporting worker pinning).

    Args:
        tensor: Source tensor.
        target: Destination :class:`ParsedDeviceTarget`.
        cluster: Optional active cluster client for resolving worker names.

    Returns:
        Tensor placed on ``target``.
    """
    if target.kind == DeviceTargetKind.DENSOR_WORKER:
        active_cluster = cluster if cluster is not None else RUNTIME._get_cluster()
        assert target.worker_spec is not None
        w_idx = resolve_worker_index(target.worker_spec, active_cluster)
        if tensor.device.type == Backend.DENSOR and RUNTIME.get_tensor_worker_idx(tensor) == w_idx:
            return tensor
        cpu_t = tensor.detach().to(Backend.CPU).contiguous()
        shape_t = tuple(int(d) for d in cpu_t.shape)
        shards = RUNTIME._plan_shards(shape_t, worker_idx=w_idx)
        w_name = str(getattr(active_cluster.workers[w_idx], "name", f"worker-{w_idx}"))
        out = RUNTIME._wrap_shards(shape_t, cpu_t.dtype, shards, placement=f"Worker({w_name})")
        entry = RUNTIME._get_entry(out)
        RUNTIME._scatter_base_cpu(entry, cpu_t)
        return out
    assert target.torch_device is not None
    if tensor.device == target.torch_device:
        return tensor
    return tensor.detach().to(target.torch_device)


def apply_heterogeneous_dispatch(
    model: torch.nn.Module,
    device_map: Mapping[str, Any],
    *,
    main_device: torch.device | str | None = None,
    offload_store: DensorDiskOffloadStore | None = None,
    offload_dir: str | os.PathLike[str] | None = None,
    offload_buffers: bool = False,
    skip_keys: Collection[str] | str | None = None,
) -> torch.nn.Module:
    """Place model parameters/buffers across heterogeneous targets and attach forward hooks.

    Supports unified ``"densor:0"``, single-worker pinned ``"densor:worker:<idx-or-name>"``,
    ``"cpu"``, ``"disk"`` (lazy load/free via :class:`DensorDiskOffloadStore`), and local
    accelerators.

    Args:
        model: Model to dispatch.
        device_map: Mapping of module prefixes to device target specs.
        main_device: Primary execution device for disk-offloaded layers.
        offload_store: Optional pre-populated :class:`DensorDiskOffloadStore`.
        offload_dir: Optional directory path for offloading tensors when ``offload_store`` is ``None``.
        offload_buffers: Offload and lazily load buffers on disk-assigned modules when ``True``.
        skip_keys: Optional dict key or collection of keys skipped during input movement. ``None`` uses the
            keys that the model names itself.

    Returns:
        The dispatched ``model`` with ``model.hf_device_map`` set.

    Raises:
        ValueError: If a non-disk tensor remains on ``meta`` without a backing offload entry.
    """
    normalized = normalize_densor_device_map(dict(device_map))
    _clear_existing_device_hooks(model)
    exec_device = _select_main_device(normalized, main_device)
    skip_list: list[str]
    if skip_keys is None:
        # A model names the arguments that its layers change in place, such as a cache.
        named = [getattr(model, name, None) or () for name in ("_skip_keys", "_skip_keys_device_placement")]
        skip_list = [key for keys in named for key in ([keys] if isinstance(keys, str) else keys)]
    elif isinstance(skip_keys, str):
        skip_list = [skip_keys]
    else:
        skip_list = list(skip_keys)

    needs_disk = any(parse_device_target(v).kind == DeviceTargetKind.DISK for v in normalized.values())
    active_store = offload_store if offload_store is not None else getattr(model, _OFFLOAD_STORE_ATTR, None)
    if needs_disk and active_store is None:
        active_store = DensorDiskOffloadStore(offload_folder=offload_dir)

    _clone_cross_device_tied_weights(model, normalized)

    has_densor_target = any(
        parse_device_target(v).kind in (DeviceTargetKind.DENSOR, DeviceTargetKind.DENSOR_WORKER)
        for v in normalized.values()
    )
    cluster = RUNTIME._get_cluster() if has_densor_target else None

    param_memo: dict[tuple[int, str], torch.nn.Parameter] = {}
    buffer_memo: dict[tuple[int, str], torch.Tensor] = {}

    for mod_name, mod in model.named_modules():
        direct_params = [(p_name, p) for p_name, p in mod._parameters.items() if p is not None]
        direct_buffers = [(b_name, b) for b_name, b in mod._buffers.items() if b is not None]
        if not direct_params and not direct_buffers:
            continue
        for p_name, param in direct_params:
            full_key = f"{mod_name}.{p_name}" if mod_name else p_name
            mod_target = resolve_key_target(full_key, normalized)
            if mod_target.kind == DeviceTargetKind.DISK:
                assert active_store is not None
                if param.device.type != Backend.META:
                    active_store.store_tensor(full_key, param.data)
                    meta_p = torch.nn.Parameter(
                        torch.empty(tuple(param.shape), dtype=param.dtype, device=Backend.META),
                        requires_grad=param.requires_grad,
                    )
                    meta_p.__dict__.update(getattr(param, "__dict__", {}))
                    mod._parameters[p_name] = meta_p
                elif not active_store.has_key(full_key):
                    raise ValueError(
                        f"Cannot disk-offload meta parameter {full_key!r} without a backing offload store entry"
                    )
                continue

            if param.device.type == Backend.META:
                raise ValueError(
                    f"Cannot dispatch meta parameter {full_key!r} to {mod_target.canonical!r} without loading weights"
                )
            memo_key = (id(param), mod_target.canonical)
            if memo_key not in param_memo:
                moved = _move_tensor_to_target(param.data, mod_target, cluster=cluster)
                if moved is param.data:
                    param_memo[memo_key] = param
                else:
                    new_param = torch.nn.Parameter(moved, requires_grad=param.requires_grad)
                    new_param.__dict__.update(getattr(param, "__dict__", {}))
                    param_memo[memo_key] = new_param
            mod._parameters[p_name] = param_memo[memo_key]

        for b_name, buf in direct_buffers:
            full_key = f"{mod_name}.{b_name}" if mod_name else b_name
            mod_target = resolve_key_target(full_key, normalized)
            if mod_target.kind == DeviceTargetKind.DISK and offload_buffers:
                assert active_store is not None
                if buf.device.type != Backend.META:
                    active_store.store_tensor(full_key, buf)
                    mod._buffers[b_name] = torch.empty(tuple(buf.shape), dtype=buf.dtype, device=Backend.META)
                elif not active_store.has_key(full_key):
                    raise ValueError(
                        f"Cannot disk-offload meta buffer {full_key!r} without a backing offload store entry"
                    )
                continue
            if mod_target.kind == DeviceTargetKind.DISK:
                # Non-offloaded buffers stay on execution device.
                buf_target = parse_device_target(exec_device)
            else:
                buf_target = mod_target
            if buf.device.type == Backend.META:
                raise ValueError(
                    f"Cannot dispatch meta buffer {full_key!r} to {buf_target.canonical!r} without loading weights"
                )
            b_memo_key = (id(buf), buf_target.canonical)
            if b_memo_key not in buffer_memo:
                buffer_memo[b_memo_key] = _move_tensor_to_target(buf, buf_target, cluster=cluster)
            mod._buffers[b_name] = buffer_memo[b_memo_key]

    # Attach forward pre/post hooks on modules that change execution device or offload to disk.
    for mod_name, mod in model.named_modules():
        has_own_entry = mod_name in normalized
        if mod_name == "":
            if has_own_entry:
                mod_target = resolve_key_target("", normalized)
                is_disk = mod_target.kind == DeviceTargetKind.DISK
                mod_exec_dev = exec_device if is_disk else (mod_target.torch_device or exec_device)
                need_hook = is_disk or not is_uniform_densor_map(normalized)
            else:
                # Root container has no single device entry; avoid forcing inputs away from child hooks.
                is_disk = False
                mod_exec_dev = exec_device
                need_hook = False
        else:
            try:
                mod_target = resolve_key_target(mod_name, normalized)
            except ValueError:
                continue
            is_disk = mod_target.kind == DeviceTargetKind.DISK
            parent_name = mod_name.rsplit(".", 1)[0] if "." in mod_name else ""
            parent_target: ParsedDeviceTarget | None = None
            if has_own_entry:
                try:
                    parent_target = resolve_key_target(parent_name, normalized)
                except ValueError:
                    parent_target = None
            mod_exec_dev = exec_device if is_disk else (mod_target.torch_device or exec_device)
            need_hook = False
            if is_disk and has_own_entry:
                need_hook = True
            elif not is_disk and has_own_entry:
                if parent_target is None:
                    need_hook = True
                else:
                    parent_exec_dev = (
                        exec_device if parent_target.kind == DeviceTargetKind.DISK else parent_target.torch_device
                    )
                    if parent_exec_dev != mod_exec_dev:
                        need_hook = True

        if not need_hook:
            continue
        hook = DensorDeviceAlignHook(
            module_name=mod_name,
            execution_device=mod_exec_dev,
            is_disk_offload=is_disk,
            offload_store=active_store if is_disk else None,
            offload_buffers=offload_buffers,
            skip_keys=skip_list,
        )
        h_pre = mod.register_forward_pre_hook(hook.pre_forward, with_kwargs=True)
        h_post = mod.register_forward_hook(hook.post_forward, with_kwargs=True)
        setattr(mod, _HOOK_HANDLES_ATTR, [h_pre, h_post])
        setattr(mod, _HOOK_STATE_ATTR, hook)

    if cluster is not None and len(cluster.workers) > 1:
        for mod_name, mod in model.named_modules():
            target = parse_device_target(normalized[mod_name]) if mod_name in normalized else None
            if target is None or target.kind != DeviceTargetKind.DENSOR_WORKER or target.worker_spec is None:
                continue
            if next(mod.parameters(), None) is None:
                # For example, a rotary embedding uses only the type of its first argument.
                continue
            handle = mod.register_forward_pre_hook(_StageInputHook(resolve_worker_index(target.worker_spec, cluster)))
            setattr(mod, _HOOK_HANDLES_ATTR, [*getattr(mod, _HOOK_HANDLES_ATTR, []), handle])

        targets = [parse_device_target(target) for target in normalized.values()]
        workers = [resolve_worker_index(t.worker_spec, cluster) for t in targets if t.worker_spec is not None]
        if len(workers) == len(targets):
            handle = _ModelRun(model, workers[0])
            setattr(model, _HOOK_HANDLES_ATTR, [*getattr(model, _HOOK_HANDLES_ATTR, []), handle])

    setattr(model, "hf_device_map", dict(normalized))  # noqa: B010
    if active_store is not None:
        setattr(model, _OFFLOAD_STORE_ATTR, active_store)
    return model


__all__ = [
    "DensorDeviceAlignHook",
    "DensorDiskOffloadStore",
    "ParsedDeviceTarget",
    "apply_heterogeneous_dispatch",
    "canonical_densor_device",
    "has_heterogeneous_targets",
    "has_non_densor_targets",
    "infer_heterogeneous_device_map",
    "is_densor_device_spec",
    "is_uniform_densor_map",
    "normalize_densor_device_map",
    "parse_device_target",
    "resolve_key_target",
    "resolve_worker_index",
]
