"""Optional HuggingFace ``transformers`` / ``accelerate`` compatibility hooks for densor."""

from __future__ import annotations

import importlib
import inspect
import threading
from typing import Any

import torch

from .enums import Backend, DeviceTargetKind
from .hf_peft import load_lora_adapter, load_peft_from_pretrained
from .hf_placement import (
    _worker_total_capacity_bytes,
    apply_heterogeneous_dispatch,
    canonical_densor_device,
    is_densor_device_spec,
    is_uniform_densor_map,
    normalize_densor_device_map,
    parse_device_target,
)
from .legacy_loader import resolve_legacy_checkpoint_paths
from .logging_utils import get_logger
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
_PEFT_INSTALLED = False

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
_ORIG_PEFT_FROM_PRETRAINED: Any = None
_ORIG_PEFT_CLASS: Any = None
_ORIG_PEFT_DESCRIPTOR: Any = None
_ORIG_PEFT_OWN_ATTR = False
_ORIG_AUTO_PEFT_FROM_PRETRAINED: Any = None
_ORIG_AUTO_PEFT_CLASS: Any = None
_ORIG_AUTO_PEFT_DESCRIPTOR: Any = None
_ORIG_AUTO_PEFT_OWN_ATTR = False
_ACCELERATE_UTILS_MODULE: Any = None
_ACCELERATE_MODELING_MODULE: Any = None
_PATCHED_ATTRS: list[tuple[Any, str, Any]] = []


def _densor_total_capacity_bytes() -> int:
    """Return aggregate densor memory capacity across all configured memory tiers.

    Returns:
        Sum of Tier-0, Tier-1, and Tier-2 capacities in bytes across connected workers.

    Raises:
        RuntimeError: If the cluster cannot be queried.
    """
    return _worker_total_capacity_bytes(None)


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
    """Resolve ``device_map="auto"`` paired with a ``max_memory`` map containing densor.

    Args:
        device_map: Requested ``device_map`` value.
        max_memory: Optional ``max_memory`` dictionary.

    Returns:
        ``"densor:0"`` when ``max_memory`` targets only unified ``densor:0``,
        ``device_map`` (for heterogeneous auto-inference) when ``max_memory`` mixes
        densor with ``densor:worker:*`` / ``cpu`` / ``disk`` / other devices, or
        ``None`` when ``max_memory`` contains no densor target.

    Raises:
        ValueError: If any entry in ``max_memory`` is invalid.
    """
    if not (isinstance(device_map, str) and device_map in _AUTO_DEVICE_MAPS):
        return None
    if not isinstance(max_memory, dict) or not max_memory:
        return None
    has_densor = any(is_densor_device_spec(key) for key in max_memory)
    if not has_densor:
        return None
    parsed_keys = [parse_device_target(key) for key in max_memory]
    if all(p.kind == DeviceTargetKind.DENSOR for p in parsed_keys):
        return _DENSOR_DEVICE_STR
    return device_map


def _wrapped_from_pretrained(
    cls: Any,
    pretrained_model_name_or_path: Any,
    *model_args: Any,
    **kwargs: Any,
) -> Any:
    """Route densor-targeted ``from_pretrained`` calls through direct streaming loader.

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
        Canonical ``"densor:0"`` / ``"densor:worker:*"`` string or accelerate's normalized device.
    """
    if is_densor_device_spec(device):
        return parse_device_target(device).canonical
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
        parsed = parse_device_target(device)
        device = parsed.torch_device or torch.device(_DENSOR_DEVICE_STR)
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
            parsed = parse_device_target(key)
            target = parsed.canonical
            if value is None:
                if parsed.kind == DeviceTargetKind.DENSOR_WORKER:
                    densor_entries[target] = _worker_total_capacity_bytes(parsed.worker_spec)
                else:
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
    if not is_uniform_densor_map(normalized):
        return apply_heterogeneous_dispatch(
            model,
            normalized,
            main_device=kwargs.get("main_device"),
            offload_dir=kwargs.get("offload_dir"),
            offload_buffers=bool(kwargs.get("offload_buffers", False)),
            skip_keys=kwargs.get("skip_keys"),
        )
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
    bound: inspect.BoundArguments | None = None
    if _ORIG_LOAD_CHECKPOINT_SIGNATURE is not None:
        try:
            bound = _ORIG_LOAD_CHECKPOINT_SIGNATURE.bind_partial(model, checkpoint, device_map, *args, **kwargs)
        except TypeError:
            bound = None
    dtype_arg = _bound_argument(bound, kwargs, "dtype")
    strict = bool(_bound_argument(bound, kwargs, "strict", False))
    offload_folder = _bound_argument(bound, kwargs, "offload_folder")
    offload_buffers = bool(_bound_argument(bound, kwargs, "offload_buffers", False))

    try:
        resolved_files = resolve_safetensors_paths(checkpoint)
    except (FileNotFoundError, ValueError, TypeError, OSError, RuntimeError):
        resolved_files = []
    if resolved_files and all(path.suffix.lower() == ".safetensors" for path in resolved_files):
        load_and_assign_into_model(
            model,
            resolved_files,
            dtype=dtype_arg,
            finalize=True,
            strict=strict,
            device_map=normalized,
            offload_folder=offload_folder,
            offload_buffers=offload_buffers,
        )
        return None

    try:
        legacy_files = resolve_legacy_checkpoint_paths(checkpoint)
    except (FileNotFoundError, ValueError, TypeError, OSError, RuntimeError):
        legacy_files = []
    if legacy_files and not kwargs.get("raise_validation"):
        load_and_assign_into_model(
            model,
            legacy_files,
            dtype=dtype_arg,
            finalize=True,
            strict=strict,
            device_map=normalized,
            offload_folder=offload_folder,
            offload_buffers=offload_buffers,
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


def _model_has_densor_tensors(model: Any) -> bool:
    """Return ``True`` when ``model`` owns any parameter or buffer residing on ``densor``.

    Args:
        model: PyTorch module or arbitrary object.

    Returns:
        ``True`` if at least one parameter or buffer lives on ``densor``.
    """
    if not isinstance(model, torch.nn.Module):
        return False
    for tensor in list(model.parameters()) + [b for b in model.buffers() if b is not None]:
        if tensor.device.type == Backend.DENSOR:
            return True
    return False


def _wrapped_peft_from_pretrained(
    cls: Any,
    model: Any,
    model_id: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Route ``PeftModel.from_pretrained`` targeting densor base models through densor LoRA loader.

    Args:
        cls: ``PeftModel`` class or subclass.
        model: Loaded base model.
        model_id: Local adapter directory or HuggingFace repo ID.
        *args: Positional arguments forwarded to original PEFT loader.
        **kwargs: Keyword arguments forwarded to original or densor loader.

    Returns:
        Adapted model.
    """
    target_dm = kwargs.get("device_map")
    if not _model_has_densor_tensors(model) and not is_densor_device_spec(target_dm):
        return _ORIG_PEFT_FROM_PRETRAINED(cls, model, model_id, *args, **kwargs)
    adapter_name = str(kwargs.get("adapter_name", "default"))
    return load_lora_adapter(
        model,
        model_id,
        adapter_name=adapter_name,
        device_map=target_dm,
        subfolder=str(kwargs.get("subfolder") or ""),
        revision=kwargs.get("revision"),
        cache_dir=kwargs.get("cache_dir"),
        local_files_only=bool(kwargs.get("local_files_only", False)),
        token=kwargs.get("token"),
        use_safetensors=kwargs.get("use_safetensors"),
        dtype=kwargs.get("dtype") if kwargs.get("dtype") is not None else kwargs.get("torch_dtype"),
    )


def _wrapped_auto_peft_from_pretrained(
    cls: Any,
    pretrained_model_name_or_path: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Route ``AutoPeftModel*.from_pretrained`` targeting densor through densor PEFT loader.

    Args:
        cls: ``AutoPeftModel`` subclass.
        pretrained_model_name_or_path: Adapter directory or HF repo ID.
        *args: Positional arguments forwarded to original loader.
        **kwargs: Keyword arguments forwarded to original or densor loader.

    Returns:
        Loaded base model with LoRA adapter attached.
    """
    target_dm = kwargs.get("device_map")
    if not is_densor_device_spec(target_dm):
        return _ORIG_AUTO_PEFT_FROM_PRETRAINED(cls, pretrained_model_name_or_path, *args, **kwargs)
    transformers_mod: Any = importlib.import_module("transformers")
    base_cls = getattr(transformers_mod, "AutoModelForCausalLM", None) or transformers_mod.PreTrainedModel
    return load_peft_from_pretrained(base_cls, pretrained_model_name_or_path, *args, **kwargs)


vars(_wrapped_from_pretrained)["_densor_hf_hook"] = True
vars(_wrapped_normalize_device)["_densor_hf_hook"] = True
vars(_wrapped_set_module_tensor_to_device)["_densor_hf_hook"] = True
vars(_wrapped_get_max_memory)["_densor_hf_hook"] = True
vars(_wrapped_dispatch_model)["_densor_hf_hook"] = True
vars(_wrapped_load_checkpoint_in_model)["_densor_hf_hook"] = True
vars(_wrapped_load_checkpoint_and_dispatch)["_densor_hf_hook"] = True
vars(_wrapped_peft_from_pretrained)["_densor_hf_hook"] = True
vars(_wrapped_auto_peft_from_pretrained)["_densor_hf_hook"] = True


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


def install_peft_hook() -> bool:
    """Install idempotent ``peft`` compatibility hooks for densor-backed LoRA loading.

    Returns:
        ``True`` if ``peft`` is available and patched (or already patched), ``False``
        when ``peft`` cannot be imported.
    """
    global _PEFT_INSTALLED
    global _ORIG_PEFT_FROM_PRETRAINED, _ORIG_PEFT_CLASS, _ORIG_PEFT_DESCRIPTOR, _ORIG_PEFT_OWN_ATTR
    global _ORIG_AUTO_PEFT_FROM_PRETRAINED, _ORIG_AUTO_PEFT_CLASS
    global _ORIG_AUTO_PEFT_DESCRIPTOR, _ORIG_AUTO_PEFT_OWN_ATTR
    with _PATCH_LOCK:
        peft_mod = _try_import("peft")
        if peft_mod is None:
            logger.debug("peft is not installed; skipping peft compatibility hook")
            return False
        patched_any = False
        peft_model_cls: Any = getattr(peft_mod, "PeftModel", None)
        if peft_model_cls is not None:
            current = peft_model_cls.__dict__.get("from_pretrained")
            current_func = current.__func__ if isinstance(current, classmethod) else current
            if current_func is not None and getattr(current_func, "_densor_hf_hook", False):
                patched_any = True
            else:
                orig_fn = current_func if current_func is not None else getattr(peft_model_cls, "from_pretrained", None)
                if orig_fn is not None:
                    _ORIG_PEFT_FROM_PRETRAINED = orig_fn
                    _ORIG_PEFT_CLASS = peft_model_cls
                    _ORIG_PEFT_OWN_ATTR = "from_pretrained" in peft_model_cls.__dict__
                    _ORIG_PEFT_DESCRIPTOR = current
                    peft_model_cls.from_pretrained = classmethod(_wrapped_peft_from_pretrained)
                    patched_any = True

        peft_auto = _try_import("peft.auto")
        auto_cls: Any = getattr(peft_auto, "_BaseAutoPeftModel", None) if peft_auto is not None else None
        if auto_cls is not None:
            current_a = auto_cls.__dict__.get("from_pretrained")
            current_a_func = current_a.__func__ if isinstance(current_a, classmethod) else current_a
            if current_a_func is not None and getattr(current_a_func, "_densor_hf_hook", False):
                patched_any = True
            else:
                orig_a_fn = current_a_func if current_a_func is not None else getattr(auto_cls, "from_pretrained", None)
                if orig_a_fn is not None:
                    _ORIG_AUTO_PEFT_FROM_PRETRAINED = orig_a_fn
                    _ORIG_AUTO_PEFT_CLASS = auto_cls
                    _ORIG_AUTO_PEFT_OWN_ATTR = "from_pretrained" in auto_cls.__dict__
                    _ORIG_AUTO_PEFT_DESCRIPTOR = current_a
                    auto_cls.from_pretrained = classmethod(_wrapped_auto_peft_from_pretrained)
                    patched_any = True

        _PEFT_INSTALLED = patched_any
        if patched_any:
            logger.debug("Installed peft compatibility hooks for densor LoRA loading")
        return patched_any


def enable_hf() -> bool:
    """Enable unmodified HuggingFace ``transformers`` / ``accelerate`` / ``peft`` densor support.

    Installs idempotent hooks so ``device_map="densor:0"``, heterogeneous device maps,
    quantized checkpoints, legacy ``.bin`` streaming, and PEFT/LoRA adapters load
    directly onto worker shards. Calling this function repeatedly is safe; non-densor
    calls always pass through to the original libraries.

    Returns:
        ``True`` when the ``transformers`` hook is installed (or already installed),
        ``False`` when ``transformers`` is not installed.
    """
    with _PATCH_LOCK:
        transformers_ok = install_transformers_hook()
        accelerate_ok = install_accelerate_hook()
        peft_ok = install_peft_hook()
        if not transformers_ok and not accelerate_ok and not peft_ok:
            logger.warning("Neither transformers, accelerate, nor peft is installed; densor.enable_hf() had no effect")
        return transformers_ok


def disable_hf() -> bool:
    """Restore original ``transformers``, ``accelerate``, and ``peft`` functions patched by :func:`enable_hf`.

    Returns:
        ``True`` if any densor HuggingFace/accelerate/peft hook was active and restored,
        ``False`` when no hook was installed.
    """
    global _ACCELERATE_INSTALLED, _ACCELERATE_MODELING_MODULE, _ACCELERATE_UTILS_MODULE
    global _ORIG_AUTO_PEFT_CLASS, _ORIG_AUTO_PEFT_DESCRIPTOR, _ORIG_AUTO_PEFT_FROM_PRETRAINED
    global _ORIG_AUTO_PEFT_OWN_ATTR, _ORIG_DISPATCH_MODEL, _ORIG_FROM_PRETRAINED
    global _ORIG_FROM_PRETRAINED_CLASS, _ORIG_FROM_PRETRAINED_DESCRIPTOR, _ORIG_FROM_PRETRAINED_OWN_ATTR
    global _ORIG_GET_MAX_MEMORY, _ORIG_LOAD_CHECKPOINT_AND_DISPATCH
    global _ORIG_LOAD_CHECKPOINT_IN_MODEL, _ORIG_LOAD_CHECKPOINT_SIGNATURE
    global _ORIG_NORMALIZE_DEVICE, _ORIG_PEFT_CLASS, _ORIG_PEFT_DESCRIPTOR
    global _ORIG_PEFT_FROM_PRETRAINED, _ORIG_PEFT_OWN_ATTR
    global _ORIG_SET_MODULE_TENSOR_TO_DEVICE, _PEFT_INSTALLED, _TRANSFORMERS_INSTALLED
    with _PATCH_LOCK:
        restored = False
        for target_cls, own_attr, descriptor in (
            (_ORIG_FROM_PRETRAINED_CLASS, _ORIG_FROM_PRETRAINED_OWN_ATTR, _ORIG_FROM_PRETRAINED_DESCRIPTOR),
            (_ORIG_PEFT_CLASS, _ORIG_PEFT_OWN_ATTR, _ORIG_PEFT_DESCRIPTOR),
            (_ORIG_AUTO_PEFT_CLASS, _ORIG_AUTO_PEFT_OWN_ATTR, _ORIG_AUTO_PEFT_DESCRIPTOR),
        ):
            if target_cls is None:
                continue
            current = target_cls.__dict__.get("from_pretrained")
            current_func = current.__func__ if isinstance(current, classmethod) else current
            if current_func is not None and getattr(current_func, "_densor_hf_hook", False):
                if own_attr:
                    target_cls.from_pretrained = descriptor
                elif "from_pretrained" in target_cls.__dict__:
                    delattr(target_cls, "from_pretrained")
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
        _ORIG_PEFT_FROM_PRETRAINED = None
        _ORIG_PEFT_CLASS = None
        _ORIG_PEFT_DESCRIPTOR = None
        _ORIG_PEFT_OWN_ATTR = False
        _ORIG_AUTO_PEFT_FROM_PRETRAINED = None
        _ORIG_AUTO_PEFT_CLASS = None
        _ORIG_AUTO_PEFT_DESCRIPTOR = None
        _ORIG_AUTO_PEFT_OWN_ATTR = False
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
        _PEFT_INSTALLED = False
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


def is_peft_enabled() -> bool:
    """Return whether the ``peft`` compatibility patches have been installed.

    Returns:
        ``True`` if :func:`install_peft_hook` succeeded.
    """
    return _PEFT_INSTALLED


__all__ = [
    "canonical_densor_device",
    "disable_hf",
    "enable_hf",
    "from_pretrained",
    "install_accelerate_hook",
    "install_peft_hook",
    "install_transformers_from_pretrained_hook",
    "install_transformers_hook",
    "is_accelerate_enabled",
    "is_densor_device_spec",
    "is_hf_enabled",
    "is_peft_enabled",
    "normalize_densor_device_map",
]
