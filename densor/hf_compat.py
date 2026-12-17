"""Optional HuggingFace ``transformers`` / ``accelerate`` compatibility hooks for densor."""

from __future__ import annotations

import importlib
import inspect
import threading
from typing import Any

import torch

from .enums import Backend
from .logging_utils import get_logger
from .runtime import RUNTIME
from .safetensors_loader import (
    _from_pretrained_direct,
    load_and_assign_into_model,
    resolve_safetensors_paths,
)

logger = get_logger(__name__)

_DENSOR_DEVICE_STR = f"{Backend.DENSOR}:0"
_PATCH_LOCK = threading.RLock()
_TRANSFORMERS_INSTALLED = False
_ACCELERATE_INSTALLED = False

_ORIG_FROM_PRETRAINED: Any = None
_ORIG_FROM_PRETRAINED_CLASS: Any = None
_ORIG_FROM_PRETRAINED_DESCRIPTOR: Any = None
_ORIG_FROM_PRETRAINED_OWN_ATTR = False
_ORIG_NORMALIZE_DEVICE: Any = None
_ORIG_SET_MODULE_TENSOR_TO_DEVICE: Any = None
_ORIG_GET_MAX_MEMORY: Any = None
_ORIG_DISPATCH_MODEL: Any = None
_ORIG_LOAD_CHECKPOINT_IN_MODEL: Any = None
_ORIG_LOAD_CHECKPOINT_SIGNATURE: inspect.Signature | None = None
_ORIG_LOAD_CHECKPOINT_AND_DISPATCH: Any = None
_ACCELERATE_UTILS_MODULE: Any = None
_ACCELERATE_MODELING_MODULE: Any = None
_PATCHED_ATTRS: list[tuple[Any, str, Any]] = []


def is_densor_device_spec(spec: Any) -> bool:
    """Return whether a device or device-map specification targets ``densor``.

    Args:
        spec: Device string, ``torch.device``, or device-map dictionary/entry.

    Returns:
        ``True`` when any part of ``spec`` targets a densor device.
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
    """Normalize a densor device specification to ``torch.device("densor:0")``.

    Args:
        spec: Densor device string or ``torch.device``.

    Returns:
        Canonical ``densor:0`` device.

    Raises:
        ValueError: If the specification requests an unsupported densor index.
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


def normalize_densor_device_map(device_map: Any) -> dict[str, str]:
    """Validate and normalize a densor-targeted device map.

    Args:
        device_map: A densor device string, ``torch.device``, or a device-map dictionary
            whose entries all target ``densor:0``.

    Returns:
        Dictionary mapping the original module keys to canonical ``"densor:0"`` strings.

    Raises:
        ValueError: If the map mixes densor with other devices or requests an invalid index.
    """
    if isinstance(device_map, (str, torch.device)):
        canonical_densor_device(device_map)
        return {"": _DENSOR_DEVICE_STR}
    if isinstance(device_map, dict):
        normalized: dict[str, str] = {}
        mixed: list[str] = []
        for key, value in device_map.items():
            if is_densor_device_spec(value):
                canonical_densor_device(value)
                normalized[key] = _DENSOR_DEVICE_STR
            else:
                mixed.append(f"{key}={value!r}")
        if mixed:
            raise ValueError(
                "densor:0 currently requires an all-densor device_map; mixed placement entries are unsupported: "
                + ", ".join(mixed)
            )
        if not normalized:
            raise ValueError("device_map is empty; pass device_map='densor:0'")
        return normalized
    raise ValueError(f"Unsupported densor device_map specification: {device_map!r}")


def _densor_total_capacity_bytes() -> int:
    """Return aggregate densor memory capacity across all configured memory tiers.

    Returns:
        Sum of Tier-0, Tier-1, and Tier-2 capacities in bytes across connected workers.

    Raises:
        RuntimeError: If the cluster cannot be queried.
    """
    cluster = RUNTIME._get_cluster()
    if cluster is None:
        try:
            cluster = RUNTIME.connect()
        except Exception as exc:
            raise RuntimeError(f"Unable to determine densor cluster capacity: {exc}") from exc
    infos = RUNTIME.cluster_info()
    total = 0
    for info in infos:
        total += int(info.get("tier0_total", info.get("total_vram", 0)))
        total += int(info.get("tier1_total", 0))
        total += int(info.get("tier2_total", 0))
    if total <= 0:
        raise RuntimeError("densor cluster reported zero unified memory capacity")
    return total


def _try_import(module_name: str) -> Any | None:
    """Import an optional module, returning ``None`` if unavailable.

    Args:
        module_name: Dotted module import path.

    Returns:
        Imported module object or ``None``.
    """
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def _patch_attr(module: Any, name: str, replacement: Any) -> bool:
    """Replace ``module.name`` with ``replacement`` and record the original for restore.

    Args:
        module: Module or object to patch.
        name: Attribute name to replace.
        replacement: Replacement callable.

    Returns:
        ``True`` when the attribute was patched, otherwise ``False``.
    """
    if module is None or not hasattr(module, name):
        return False
    orig = getattr(module, name)
    if getattr(orig, "_densor_hf_hook", False):
        return False
    _PATCHED_ATTRS.append((module, name, orig))
    setattr(module, name, replacement)
    return True


_AUTO_DEVICE_MAPS = frozenset({"auto", "balanced", "balanced_low_0", "sequential"})


def _resolve_auto_max_memory_target(device_map: Any, max_memory: Any) -> str | None:
    """Return ``"densor:0"`` when ``device_map="auto"`` is paired with densor-only ``max_memory``.

    Args:
        device_map: Requested ``device_map`` value.
        max_memory: Optional ``max_memory`` dictionary.

    Returns:
        ``"densor:0"`` when ``max_memory`` targets only densor, otherwise ``None``.

    Raises:
        ValueError: If ``max_memory`` mixes densor with non-densor entries.
    """
    if not (isinstance(device_map, str) and device_map in _AUTO_DEVICE_MAPS):
        return None
    if not isinstance(max_memory, dict) or not max_memory:
        return None
    has_densor = any(is_densor_device_spec(key) for key in max_memory)
    if not has_densor:
        return None
    non_densor = [f"{key}={val!r}" for key, val in max_memory.items() if not is_densor_device_spec(key)]
    if non_densor:
        raise ValueError(
            "densor:0 currently requires an all-densor max_memory / device_map; "
            f"mixed placement entries are unsupported: {', '.join(non_densor)}"
        )
    for key in max_memory:
        canonical_densor_device(key)
    return _DENSOR_DEVICE_STR


def _wrapped_from_pretrained(
    cls: Any,
    pretrained_model_name_or_path: Any,
    *model_args: Any,
    **kwargs: Any,
) -> Any:
    """Route densor-targeted ``from_pretrained`` calls through direct safetensors loading.

    Args:
        cls: Target ``PreTrainedModel`` subclass.
        pretrained_model_name_or_path: Local checkpoint directory or HF repo id.
        *model_args: Extra positional arguments.
        **kwargs: Keyword arguments forwarded to the original or direct loader.

    Returns:
        Loaded model instance, or ``(model, loading_info)`` when requested.
    """
    target = kwargs.get("device_map")
    if target is None:
        target = kwargs.get("torch_device")
    if target is None:
        target = kwargs.get("device")
    auto_target = _resolve_auto_max_memory_target(target, kwargs.get("max_memory"))
    if auto_target is not None:
        call_kwargs = dict(kwargs)
        call_kwargs["device_map"] = auto_target
        return _from_pretrained_direct(cls, pretrained_model_name_or_path, *model_args, **call_kwargs)
    if not is_densor_device_spec(target):
        return _ORIG_FROM_PRETRAINED(cls, pretrained_model_name_or_path, *model_args, **kwargs)
    normalize_densor_device_map(target)
    return _from_pretrained_direct(cls, pretrained_model_name_or_path, *model_args, **kwargs)


def _wrapped_normalize_device(device: Any) -> Any:
    """Normalize densor device specs while delegating other devices to accelerate.

    Args:
        device: Device specification to normalize.

    Returns:
        Canonical ``"densor:0"`` string or accelerate's normalized device.
    """
    if is_densor_device_spec(device):
        canonical_densor_device(device)
        return _DENSOR_DEVICE_STR
    return _ORIG_NORMALIZE_DEVICE(device)


def _wrapped_set_module_tensor_to_device(
    module: torch.nn.Module,
    tensor_name: str,
    device: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Set a module parameter/buffer on densor using accelerate's semantics.

    Args:
        module: Target module.
        tensor_name: Parameter or buffer name.
        device: Target device specification.
        *args: Positional arguments forwarded to accelerate.
        **kwargs: Keyword arguments forwarded to accelerate.

    Returns:
        Result of accelerate's original ``set_module_tensor_to_device``.
    """
    if is_densor_device_spec(device):
        device = canonical_densor_device(device)
    return _ORIG_SET_MODULE_TENSOR_TO_DEVICE(module, tensor_name, device, *args, **kwargs)


def _convert_size(value: Any) -> Any:
    """Convert an accelerate memory size value to bytes when possible.

    Args:
        value: Integer, float, or human-readable size string.

    Returns:
        Converted integer byte count or original value.
    """
    if isinstance(value, str):
        converter = getattr(_ACCELERATE_UTILS_MODULE, "convert_file_size_to_int", None)
        if converter is None:
            converter = getattr(_ACCELERATE_MODELING_MODULE, "convert_file_size_to_int", None)
        if converter is not None:
            return int(converter(value))
        stripped = value.strip().lower()
        units = {"kib": 1024, "mib": 1024**2, "gib": 1024**3, "kb": 1000, "mb": 1000**2, "gb": 1000**3}
        for suffix, scale in units.items():
            if stripped.endswith(suffix):
                return int(float(stripped[: -len(suffix)].strip()) * scale)
        return int(stripped)
    return value


def _wrapped_get_max_memory(max_memory: dict[Any, Any] | None = None) -> dict[Any, Any]:
    """Return max-memory entries while recognizing densor devices.

    Args:
        max_memory: Optional user-provided memory map.

    Returns:
        Memory map with canonical densor capacity entries.
    """
    if max_memory is None or not any(is_densor_device_spec(key) for key in max_memory):
        return _ORIG_GET_MAX_MEMORY(max_memory)
    densor_entries: dict[Any, Any] = {}
    other_entries: dict[Any, Any] = {}
    for key, value in max_memory.items():
        if is_densor_device_spec(key):
            canonical_densor_device(key)
            target = _DENSOR_DEVICE_STR
            if value is None:
                densor_entries[target] = _densor_total_capacity_bytes()
            else:
                densor_entries[target] = _convert_size(value)
        else:
            other_entries[key] = _convert_size(value)
    resolved = _ORIG_GET_MAX_MEMORY(other_entries) if other_entries else {}
    non_cpu_disk = {k: v for k, v in resolved.items() if k not in ("cpu", "disk")}
    cpu_disk = {k: v for k, v in resolved.items() if k in ("cpu", "disk")}
    return {**non_cpu_disk, **densor_entries, **cpu_disk}


def _wrapped_dispatch_model(
    model: torch.nn.Module,
    device_map: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Dispatch a model to densor without installing CPU/disk hooks.

    Args:
        model: Model to dispatch.
        device_map: Target device map.
        *args: Positional arguments forwarded for non-densor maps.
        **kwargs: Keyword arguments forwarded for non-densor maps.

    Returns:
        The model, moved to densor if needed.

    Raises:
        ValueError: If the model still contains meta tensors.
    """
    if not is_densor_device_spec(device_map):
        return _ORIG_DISPATCH_MODEL(model, device_map, *args, **kwargs)
    normalized = normalize_densor_device_map(device_map)
    needs_move = False
    for tensor in list(model.parameters()) + [buffer for buffer in model.buffers() if buffer is not None]:
        if tensor.device.type == Backend.META:
            raise ValueError(
                "Cannot dispatch a meta-device model to densor:0 without loading weights first; "
                "load safetensors directly or pass a materialized model."
            )
        if tensor.device.type != Backend.DENSOR:
            needs_move = True
    if needs_move:
        model.to(_DENSOR_DEVICE_STR)
    setattr(model, "hf_device_map", normalized)  # noqa: B010
    return model


def _bound_argument(
    bound: inspect.BoundArguments | None,
    call_kwargs: dict[str, Any],
    name: str,
    default: Any = None,
) -> Any:
    """Extract a named argument from a partial signature binding or keyword dict.

    Args:
        bound: Optional partial signature binding for the wrapped callable.
        call_kwargs: Keyword arguments supplied to the wrapped callable.
        name: Argument name to resolve.
        default: Fallback value when the argument is absent.

    Returns:
        Resolved argument value or ``default``.
    """
    if bound is not None:
        if name in bound.arguments:
            return bound.arguments[name]
        nested = bound.arguments.get("kwargs")
        if isinstance(nested, dict) and name in nested:
            return nested[name]
    return call_kwargs.get(name, default)


def _wrapped_load_checkpoint_in_model(
    model: torch.nn.Module,
    checkpoint: Any,
    device_map: Any = None,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Load a checkpoint into a model, streaming safetensors directly for densor.

    Args:
        model: Target model (normally a meta-initialized skeleton).
        checkpoint: Checkpoint file, index, directory, or repo id.
        device_map: Target device map.
        *args: Positional arguments forwarded to accelerate.
        **kwargs: Keyword arguments forwarded to accelerate.

    Returns:
        ``None`` (matching accelerate's loader) or original loader result.

    Raises:
        ValueError: If ``strict=True`` and checkpoint keys are missing/unexpected.
    """
    if device_map is None or not is_densor_device_spec(device_map):
        return _ORIG_LOAD_CHECKPOINT_IN_MODEL(model, checkpoint, device_map, *args, **kwargs)
    normalized = normalize_densor_device_map(device_map)
    try:
        resolved_files = resolve_safetensors_paths(checkpoint)
    except (FileNotFoundError, ValueError, TypeError, OSError, RuntimeError):
        resolved_files = []
    if resolved_files and all(path.suffix.lower() == ".safetensors" for path in resolved_files):
        bound: inspect.BoundArguments | None = None
        if _ORIG_LOAD_CHECKPOINT_SIGNATURE is not None:
            try:
                bound = _ORIG_LOAD_CHECKPOINT_SIGNATURE.bind_partial(model, checkpoint, device_map, *args, **kwargs)
            except TypeError:
                bound = None
        dtype_arg = _bound_argument(bound, kwargs, "dtype")
        strict = bool(_bound_argument(bound, kwargs, "strict", False))
        load_and_assign_into_model(
            model,
            resolved_files,
            dtype=dtype_arg,
            finalize=True,
            strict=strict,
        )
        return None
    logger.warning(
        "Checkpoint %r is not in safetensors format; falling back to accelerate's loader "
        "(controller RAM may materialize checkpoint tensors).",
        checkpoint,
    )
    try:
        result = _ORIG_LOAD_CHECKPOINT_IN_MODEL(model, checkpoint, normalized, *args, **kwargs)
    except (NotImplementedError, KeyError) as exc:
        logger.warning("Retrying non-densor accelerate checkpoint fallback with CPU materialization: %s", exc)
        result = _ORIG_LOAD_CHECKPOINT_IN_MODEL(model, checkpoint, None, *args, **kwargs)
        model.to(_DENSOR_DEVICE_STR)
        return result
    except (ValueError, RuntimeError) as exc:
        if "densor" not in str(exc).lower():
            raise
        logger.warning("Retrying non-densor accelerate checkpoint fallback with CPU materialization: %s", exc)
        result = _ORIG_LOAD_CHECKPOINT_IN_MODEL(model, checkpoint, None, *args, **kwargs)
        model.to(_DENSOR_DEVICE_STR)
        return result
    if any(
        t.device.type not in (Backend.DENSOR, Backend.META)
        for t in list(model.parameters()) + [b for b in model.buffers() if b is not None]
    ):
        model.to(_DENSOR_DEVICE_STR)
    return result


def _wrapped_load_checkpoint_and_dispatch(
    model: torch.nn.Module,
    checkpoint: Any,
    device_map: Any = None,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Normalize densor device maps before accelerate loads and dispatches a checkpoint.

    Args:
        model: Target model.
        checkpoint: Checkpoint file, index, directory, or repo id.
        device_map: Target device map.
        *args: Positional arguments forwarded to accelerate.
        **kwargs: Keyword arguments forwarded to accelerate.

    Returns:
        Dispatched model.
    """
    auto_target = _resolve_auto_max_memory_target(device_map, kwargs.get("max_memory"))
    if auto_target is not None:
        normalized = normalize_densor_device_map(auto_target)
        return _ORIG_LOAD_CHECKPOINT_AND_DISPATCH(model, checkpoint, normalized, *args, **kwargs)
    if device_map is None or not is_densor_device_spec(device_map):
        return _ORIG_LOAD_CHECKPOINT_AND_DISPATCH(model, checkpoint, device_map, *args, **kwargs)
    normalized = normalize_densor_device_map(device_map)
    return _ORIG_LOAD_CHECKPOINT_AND_DISPATCH(model, checkpoint, normalized, *args, **kwargs)


vars(_wrapped_from_pretrained)["_densor_hf_hook"] = True
vars(_wrapped_normalize_device)["_densor_hf_hook"] = True
vars(_wrapped_set_module_tensor_to_device)["_densor_hf_hook"] = True
vars(_wrapped_get_max_memory)["_densor_hf_hook"] = True
vars(_wrapped_dispatch_model)["_densor_hf_hook"] = True
vars(_wrapped_load_checkpoint_in_model)["_densor_hf_hook"] = True
vars(_wrapped_load_checkpoint_and_dispatch)["_densor_hf_hook"] = True


def install_transformers_hook() -> bool:
    """Install an idempotent ``transformers`` ``from_pretrained`` compatibility hook.

    Non-densor calls always pass through to the original implementation with
    unchanged arguments. Densor-targeted calls use the direct meta-skeleton
    safetensors loader from :mod:`densor.safetensors_loader`.

    Returns:
        ``True`` if the hook is installed or already installed, ``False`` if
        ``transformers`` cannot be imported.
    """
    global _ORIG_FROM_PRETRAINED, _ORIG_FROM_PRETRAINED_CLASS
    global _ORIG_FROM_PRETRAINED_DESCRIPTOR, _ORIG_FROM_PRETRAINED_OWN_ATTR, _TRANSFORMERS_INSTALLED
    with _PATCH_LOCK:
        transformers_mod = _try_import("transformers")
        if transformers_mod is None:
            logger.debug("transformers is not installed; skipping from_pretrained hook")
            return False
        pretrained_model: Any = getattr(transformers_mod, "PreTrainedModel", None)
        if pretrained_model is None:
            logger.warning("transformers.PreTrainedModel is unavailable; skipping from_pretrained hook")
            return False
        current = pretrained_model.__dict__.get("from_pretrained")
        current_func = current.__func__ if isinstance(current, classmethod) else current
        if current_func is not None and getattr(current_func, "_densor_hf_hook", False):
            _TRANSFORMERS_INSTALLED = True
            return True
        orig_func = current_func if current_func is not None else pretrained_model.from_pretrained
        _ORIG_FROM_PRETRAINED = orig_func
        _ORIG_FROM_PRETRAINED_CLASS = pretrained_model
        _ORIG_FROM_PRETRAINED_OWN_ATTR = "from_pretrained" in pretrained_model.__dict__
        _ORIG_FROM_PRETRAINED_DESCRIPTOR = current
        pretrained_model.from_pretrained = classmethod(_wrapped_from_pretrained)
        _TRANSFORMERS_INSTALLED = True
        logger.debug("Installed transformers from_pretrained hook for densor safetensors loading")
        return True


def install_accelerate_hook() -> bool:
    """Install idempotent ``accelerate`` compatibility wrappers for densor devices.

    Returns:
        ``True`` if accelerate is available and patched (or already patched),
        ``False`` if ``accelerate`` cannot be imported.
    """
    global _ACCELERATE_INSTALLED
    global _ACCELERATE_MODELING_MODULE, _ACCELERATE_UTILS_MODULE
    global _ORIG_DISPATCH_MODEL, _ORIG_GET_MAX_MEMORY, _ORIG_LOAD_CHECKPOINT_AND_DISPATCH
    global _ORIG_LOAD_CHECKPOINT_IN_MODEL, _ORIG_LOAD_CHECKPOINT_SIGNATURE
    global _ORIG_NORMALIZE_DEVICE, _ORIG_SET_MODULE_TENSOR_TO_DEVICE
    with _PATCH_LOCK:
        accelerate_mod = _try_import("accelerate")
        accelerate_utils = _try_import("accelerate.utils")
        accelerate_modeling = _try_import("accelerate.utils.modeling")
        accelerate_big_modeling = _try_import("accelerate.big_modeling")
        if (
            accelerate_mod is None
            or accelerate_utils is None
            or accelerate_modeling is None
            or accelerate_big_modeling is None
        ):
            logger.debug("accelerate is not installed; skipping accelerate compatibility patches")
            return False
        _ACCELERATE_UTILS_MODULE = accelerate_utils
        _ACCELERATE_MODELING_MODULE = accelerate_modeling

        accelerate_hooks = _try_import("accelerate.hooks")
        accelerate_ops = _try_import("accelerate.utils.operations")
        accelerate_bnb = _try_import("accelerate.utils.bnb")
        tf_accel = _try_import("transformers.integrations.accelerate")

        existing_dispatch = getattr(accelerate_big_modeling, "dispatch_model", None)
        if existing_dispatch is not None and getattr(existing_dispatch, "_densor_hf_hook", False):
            _ACCELERATE_INSTALLED = True
            return True

        orig_normalize = getattr(accelerate_modeling, "normalize_device", None)
        if orig_normalize is not None and not getattr(orig_normalize, "_densor_hf_hook", False):
            _ORIG_NORMALIZE_DEVICE = orig_normalize
            for mod in (
                accelerate_modeling,
                accelerate_utils,
                accelerate_big_modeling,
                accelerate_hooks,
                accelerate_ops,
            ):
                _patch_attr(mod, "normalize_device", _wrapped_normalize_device)

        orig_set = getattr(accelerate_modeling, "set_module_tensor_to_device", None)
        if orig_set is not None and not getattr(orig_set, "_densor_hf_hook", False):
            _ORIG_SET_MODULE_TENSOR_TO_DEVICE = orig_set
            for mod in (accelerate_modeling, accelerate_utils, accelerate_mod, accelerate_hooks, accelerate_bnb):
                _patch_attr(mod, "set_module_tensor_to_device", _wrapped_set_module_tensor_to_device)

        orig_get_max = getattr(accelerate_modeling, "get_max_memory", None)
        if orig_get_max is not None and not getattr(orig_get_max, "_densor_hf_hook", False):
            _ORIG_GET_MAX_MEMORY = orig_get_max
            for mod in (accelerate_modeling, accelerate_utils, accelerate_mod, tf_accel):
                _patch_attr(mod, "get_max_memory", _wrapped_get_max_memory)

        orig_dispatch = getattr(accelerate_big_modeling, "dispatch_model", None)
        if orig_dispatch is not None and not getattr(orig_dispatch, "_densor_hf_hook", False):
            _ORIG_DISPATCH_MODEL = orig_dispatch
            for mod in (accelerate_big_modeling, accelerate_utils, accelerate_mod, accelerate_bnb, tf_accel):
                _patch_attr(mod, "dispatch_model", _wrapped_dispatch_model)

        orig_load_ckpt = getattr(accelerate_modeling, "load_checkpoint_in_model", None)
        if orig_load_ckpt is not None and not getattr(orig_load_ckpt, "_densor_hf_hook", False):
            _ORIG_LOAD_CHECKPOINT_IN_MODEL = orig_load_ckpt
            _ORIG_LOAD_CHECKPOINT_SIGNATURE = inspect.signature(orig_load_ckpt)
            for mod in (
                accelerate_modeling,
                accelerate_utils,
                accelerate_big_modeling,
                accelerate_mod,
                accelerate_bnb,
            ):
                _patch_attr(mod, "load_checkpoint_in_model", _wrapped_load_checkpoint_in_model)

        orig_load_dispatch = getattr(accelerate_big_modeling, "load_checkpoint_and_dispatch", None)
        if orig_load_dispatch is not None and not getattr(orig_load_dispatch, "_densor_hf_hook", False):
            _ORIG_LOAD_CHECKPOINT_AND_DISPATCH = orig_load_dispatch
            for mod in (accelerate_big_modeling, accelerate_utils, accelerate_mod):
                _patch_attr(mod, "load_checkpoint_and_dispatch", _wrapped_load_checkpoint_and_dispatch)

        _ACCELERATE_INSTALLED = True
        logger.debug("Installed accelerate compatibility hooks for densor device_map")
        return True


def enable_hf() -> bool:
    """Enable unmodified HuggingFace ``transformers`` / ``accelerate`` densor support.

    Installs idempotent hooks so ``device_map="densor:0"`` (and accelerate direct
    checkpoint loading/dispatch APIs) load safetensors directly onto worker shards.
    Calling this function repeatedly is safe; non-densor calls always pass through
    to the original libraries.

    Returns:
        ``True`` when the ``transformers`` hook is installed (or already installed),
        ``False`` when ``transformers`` is not installed.
    """
    with _PATCH_LOCK:
        transformers_ok = install_transformers_hook()
        accelerate_ok = install_accelerate_hook()
        if not transformers_ok and not accelerate_ok:
            logger.warning("Neither transformers nor accelerate is installed; densor.enable_hf() had no effect")
        return transformers_ok


def disable_hf() -> bool:
    """Restore original ``transformers`` and ``accelerate`` functions patched by :func:`enable_hf`.

    Returns:
        ``True`` if any densor HuggingFace/accelerate hook was active and restored,
        ``False`` when no hook was installed.
    """
    global _ACCELERATE_INSTALLED, _ACCELERATE_MODELING_MODULE, _ACCELERATE_UTILS_MODULE
    global _ORIG_DISPATCH_MODEL, _ORIG_FROM_PRETRAINED, _ORIG_FROM_PRETRAINED_CLASS
    global _ORIG_FROM_PRETRAINED_DESCRIPTOR, _ORIG_FROM_PRETRAINED_OWN_ATTR
    global _ORIG_GET_MAX_MEMORY, _ORIG_LOAD_CHECKPOINT_AND_DISPATCH
    global _ORIG_LOAD_CHECKPOINT_IN_MODEL, _ORIG_LOAD_CHECKPOINT_SIGNATURE
    global _ORIG_NORMALIZE_DEVICE, _ORIG_SET_MODULE_TENSOR_TO_DEVICE, _TRANSFORMERS_INSTALLED
    with _PATCH_LOCK:
        restored = False
        if _ORIG_FROM_PRETRAINED_CLASS is not None:
            current = _ORIG_FROM_PRETRAINED_CLASS.__dict__.get("from_pretrained")
            current_func = current.__func__ if isinstance(current, classmethod) else current
            if current_func is not None and getattr(current_func, "_densor_hf_hook", False):
                if _ORIG_FROM_PRETRAINED_OWN_ATTR:
                    _ORIG_FROM_PRETRAINED_CLASS.from_pretrained = _ORIG_FROM_PRETRAINED_DESCRIPTOR
                elif "from_pretrained" in _ORIG_FROM_PRETRAINED_CLASS.__dict__:
                    delattr(_ORIG_FROM_PRETRAINED_CLASS, "from_pretrained")
                restored = True
        for mod, name, orig in reversed(_PATCHED_ATTRS):
            current = getattr(mod, name, None)
            if current is not None and getattr(current, "_densor_hf_hook", False):
                setattr(mod, name, orig)
                restored = True
        _PATCHED_ATTRS.clear()
        _ORIG_FROM_PRETRAINED = None
        _ORIG_FROM_PRETRAINED_CLASS = None
        _ORIG_FROM_PRETRAINED_DESCRIPTOR = None
        _ORIG_FROM_PRETRAINED_OWN_ATTR = False
        _ORIG_NORMALIZE_DEVICE = None
        _ORIG_SET_MODULE_TENSOR_TO_DEVICE = None
        _ORIG_GET_MAX_MEMORY = None
        _ORIG_DISPATCH_MODEL = None
        _ORIG_LOAD_CHECKPOINT_IN_MODEL = None
        _ORIG_LOAD_CHECKPOINT_SIGNATURE = None
        _ORIG_LOAD_CHECKPOINT_AND_DISPATCH = None
        _ACCELERATE_UTILS_MODULE = None
        _ACCELERATE_MODELING_MODULE = None
        _TRANSFORMERS_INSTALLED = False
        _ACCELERATE_INSTALLED = False
        return restored


def install_transformers_from_pretrained_hook() -> bool:
    """Install an idempotent hook routing densor-targeted ``from_pretrained`` through meta+safetensors.

    Returns:
        ``True`` when the hook is installed (or was already installed), ``False`` if
        ``transformers`` cannot be imported.
    """
    return install_transformers_hook()


def from_pretrained(
    pretrained_model_name_or_path: str | Any,
    *model_args: Any,
    model_cls: Any | None = None,
    device: str | torch.device = _DENSOR_DEVICE_STR,
    dtype: torch.dtype | str | None = None,
    **kwargs: Any,
) -> Any:
    """Load a HuggingFace model directly into ``densor:0`` without controller checkpoint RAM.

    Args:
        pretrained_model_name_or_path: Local checkpoint directory or HuggingFace repo id.
        *model_args: Extra positional arguments forwarded to model construction.
        model_cls: Optional model class (defaults to ``transformers.AutoModelForCausalLM``).
        device: Densor target device inserted as ``device_map``.
        dtype: Optional dtype conversion passed as ``dtype``/``torch_dtype``.
        **kwargs: Additional ``from_pretrained`` keyword arguments.

    Returns:
        Instantiated model whose weights live directly on densor workers.
    """
    install_transformers_hook()
    if model_cls is None:
        transformers_mod: Any = importlib.import_module("transformers")
        model_cls = transformers_mod.AutoModelForCausalLM
    kwargs.setdefault("device_map", device)
    if dtype is not None and "dtype" not in kwargs and "torch_dtype" not in kwargs:
        kwargs["dtype"] = dtype
    return model_cls.from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)


def is_hf_enabled() -> bool:
    """Return whether the ``transformers`` densor hook has been installed.

    Returns:
        ``True`` if :func:`enable_hf` / :func:`install_transformers_hook` succeeded.
    """
    return _TRANSFORMERS_INSTALLED


def is_accelerate_enabled() -> bool:
    """Return whether the ``accelerate`` compatibility patches have been installed.

    Returns:
        ``True`` if :func:`install_accelerate_hook` succeeded.
    """
    return _ACCELERATE_INSTALLED


__all__ = [
    "canonical_densor_device",
    "disable_hf",
    "enable_hf",
    "from_pretrained",
    "install_accelerate_hook",
    "install_transformers_from_pretrained_hook",
    "install_transformers_hook",
    "is_accelerate_enabled",
    "is_densor_device_spec",
    "is_hf_enabled",
    "normalize_densor_device_map",
]
