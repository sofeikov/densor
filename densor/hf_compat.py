"""Optional HuggingFace ``transformers`` / ``accelerate`` compatibility hooks for densor."""

from __future__ import annotations

import importlib
import inspect
import threading
from typing import Any

import torch

from .logging_utils import get_logger
from .safetensors_loader import (
    _from_pretrained_direct,
    load_and_assign_into_model,
    resolve_safetensors_paths,
)

logger = get_logger(__name__)

_DENSOR_DEVICE_STR = "densor:0"
_PATCH_LOCK = threading.Lock()
_TRANSFORMERS_INSTALLED = False
_ACCELERATE_INSTALLED = False


def is_densor_device_spec(spec: Any) -> bool:
    """Return whether a device or device-map specification targets ``densor``.

    Args:
        spec: Device string, ``torch.device``, or device-map dictionary/entry.

    Returns:
        ``True`` when any part of ``spec`` targets a densor device.
    """
    if isinstance(spec, torch.device):
        return spec.type == "densor"
    if isinstance(spec, str):
        stripped = spec.strip().lower()
        return stripped == "densor" or stripped.startswith("densor:")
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
        if spec.type != "densor":
            raise ValueError(f"Expected a densor device, got {spec!r}")
        if spec.index not in (None, 0):
            raise ValueError(f"densor exposes a single unified virtual device (densor:0), got {spec}")
        return torch.device(_DENSOR_DEVICE_STR)
    if isinstance(spec, str):
        stripped = spec.strip().lower()
        if stripped == "densor":
            return torch.device(_DENSOR_DEVICE_STR)
        if stripped == _DENSOR_DEVICE_STR:
            return torch.device(_DENSOR_DEVICE_STR)
        if stripped.startswith("densor:"):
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
    from .runtime import RUNTIME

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


def _patch_attr(module: Any, name: str, replacement: Any) -> bool:
    """Replace ``module.name`` with ``replacement`` when the attribute exists.

    Args:
        module: Module or object to patch.
        name: Attribute name to replace.
        replacement: Replacement callable.

    Returns:
        ``True`` when the attribute was patched, otherwise ``False``.
    """
    if module is None or not hasattr(module, name):
        return False
    setattr(module, name, replacement)
    return True


def install_transformers_hook() -> bool:
    """Install an idempotent ``transformers`` ``from_pretrained`` compatibility hook.

    Non-densor calls always pass through to the original implementation with
    unchanged arguments. Densor-targeted calls use the direct meta-skeleton
    safetensors loader from :mod:`densor.safetensors_loader`.

    Returns:
        ``True`` if the hook is installed or already installed, ``False`` if
        ``transformers`` cannot be imported.
    """
    global _TRANSFORMERS_INSTALLED
    try:
        transformers_mod: Any = importlib.import_module("transformers")
    except ImportError:
        logger.debug("transformers is not installed; skipping from_pretrained hook")
        return False
    PreTrainedModel: Any = getattr(transformers_mod, "PreTrainedModel", None)
    if PreTrainedModel is None:
        logger.warning("transformers.PreTrainedModel is unavailable; skipping from_pretrained hook")
        return False
    current = PreTrainedModel.__dict__.get("from_pretrained")
    current_func = current.__func__ if isinstance(current, classmethod) else current
    if current_func is not None and getattr(current_func, "_densor_safetensors_hook", False):
        _TRANSFORMERS_INSTALLED = True
        return True
    orig_func = current_func if current_func is not None else PreTrainedModel.from_pretrained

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
        if not is_densor_device_spec(target):
            return orig_func(cls, pretrained_model_name_or_path, *model_args, **kwargs)
        normalize_densor_device_map(target)
        return _from_pretrained_direct(cls, pretrained_model_name_or_path, *model_args, **kwargs)

    wrapped = classmethod(_wrapped_from_pretrained)
    vars(_wrapped_from_pretrained)["_densor_safetensors_hook"] = True
    PreTrainedModel.from_pretrained = wrapped
    _TRANSFORMERS_INSTALLED = True
    logger.debug("Installed transformers from_pretrained hook for densor safetensors loading")
    return True


def _is_repo_or_local_checkpoint(checkpoint: Any) -> bool:
    """Return whether an accelerate checkpoint path is resolvable as safetensors.

    Args:
        checkpoint: Checkpoint file, index JSON, directory, or HF repo id.

    Returns:
        ``True`` when at least one ``.safetensors`` file can be resolved.
    """
    try:
        files = resolve_safetensors_paths(checkpoint)
    except (FileNotFoundError, ValueError, TypeError, OSError):
        return False
    return bool(files) and all(path.suffix.lower() == ".safetensors" for path in files)


def install_accelerate_hook() -> bool:
    """Install idempotent ``accelerate`` compatibility wrappers for densor devices.

    Returns:
        ``True`` if accelerate is available and patched (or already patched),
        ``False`` if ``accelerate`` cannot be imported.
    """
    global _ACCELERATE_INSTALLED
    try:
        accelerate_mod: Any = importlib.import_module("accelerate")
        accelerate_utils: Any = importlib.import_module("accelerate.utils")
        accelerate_modeling: Any = importlib.import_module("accelerate.utils.modeling")
        accelerate_big_modeling: Any = importlib.import_module("accelerate.big_modeling")
    except ImportError:
        logger.debug("accelerate is not installed; skipping accelerate compatibility patches")
        return False

    existing_dispatch = getattr(accelerate_big_modeling, "dispatch_model", None)
    if existing_dispatch is not None and getattr(existing_dispatch, "_densor_hf_hook", False):
        _ACCELERATE_INSTALLED = True
        return True

    # Patch normalize_device so densor strings are canonicalized consistently.
    orig_normalize = getattr(accelerate_modeling, "normalize_device", None)
    if orig_normalize is not None and not getattr(orig_normalize, "_densor_hf_hook", False):
        def _normalize_device(device: Any) -> Any:
            """Normalize densor device specs while delegating other devices to accelerate.

            Args:
                device: Device specification to normalize.

            Returns:
                Canonical densor string or accelerate's normalized device.
            """
            if is_densor_device_spec(device):
                return canonical_densor_device(device)
            return orig_normalize(device)

        vars(_normalize_device)["_densor_hf_hook"] = True
        _patch_attr(accelerate_modeling, "normalize_device", _normalize_device)
        _patch_attr(accelerate_utils, "normalize_device", _normalize_device)

    # Patch set_module_tensor_to_device for densor targets.
    orig_set = getattr(accelerate_modeling, "set_module_tensor_to_device", None)
    if orig_set is not None and not getattr(orig_set, "_densor_hf_hook", False):
        def _set_module_tensor_to_device(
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
            return orig_set(module, tensor_name, device, *args, **kwargs)

        vars(_set_module_tensor_to_device)["_densor_hf_hook"] = True
        _patch_attr(accelerate_modeling, "set_module_tensor_to_device", _set_module_tensor_to_device)
        _patch_attr(accelerate_utils, "set_module_tensor_to_device", _set_module_tensor_to_device)
        _patch_attr(accelerate_mod, "set_module_tensor_to_device", _set_module_tensor_to_device)

    # Patch get_max_memory to accept densor keys and use cluster capacity.
    orig_get_max = getattr(accelerate_modeling, "get_max_memory", None)
    if orig_get_max is not None and not getattr(orig_get_max, "_densor_hf_hook", False):
        def _convert_size(value: Any) -> Any:
            """Convert an accelerate memory size value to bytes when possible.

            Args:
                value: Integer, float, or human-readable size string.

            Returns:
                Converted integer byte count or original value.
            """
            if isinstance(value, str):
                converter = getattr(accelerate_utils, "convert_file_size_to_int", None)
                if converter is None:
                    converter = getattr(accelerate_modeling, "convert_file_size_to_int", None)
                if converter is not None:
                    return int(converter(value))
                stripped = value.strip().lower()
                units = {"kib": 1024, "mib": 1024**2, "gib": 1024**3, "kb": 1000, "mb": 1000**2, "gb": 1000**3}
                for suffix, scale in units.items():
                    if stripped.endswith(suffix):
                        return int(float(stripped[: -len(suffix)].strip()) * scale)
                return int(stripped)
            return value

        def _get_max_memory(max_memory: dict[Any, Any] | None = None) -> dict[Any, Any]:
            """Return max-memory entries while recognizing densor devices.

            Args:
                max_memory: Optional user-provided memory map.

            Returns:
                Memory map with canonical densor capacity entries.
            """
            if max_memory is None or not any(is_densor_device_spec(k) for k in max_memory):
                return orig_get_max(max_memory)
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
            resolved = orig_get_max(other_entries) if other_entries else {}
            for key, value in densor_entries.items():
                resolved[key] = value
            return resolved

        vars(_get_max_memory)["_densor_hf_hook"] = True
        _patch_attr(accelerate_modeling, "get_max_memory", _get_max_memory)
        _patch_attr(accelerate_utils, "get_max_memory", _get_max_memory)
        _patch_attr(accelerate_mod, "get_max_memory", _get_max_memory)

    # Patch dispatch_model to treat an all-densor map as a single already-resident device.
    orig_dispatch = getattr(accelerate_big_modeling, "dispatch_model", None)
    if orig_dispatch is not None and not getattr(orig_dispatch, "_densor_hf_hook", False):
        def _dispatch_model(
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
            """
            if not is_densor_device_spec(device_map):
                return orig_dispatch(model, device_map, *args, **kwargs)
            normalized = normalize_densor_device_map(device_map)
            _ = normalized
            needs_move = False
            for tensor in list(model.parameters()) + [b for b in model.buffers() if b is not None]:
                if tensor.device.type == "meta":
                    raise ValueError(
                        "Cannot dispatch a meta-device model to densor:0 without loading weights first; "
                        "load safetensors directly or pass a materialized model."
                    )
                if tensor.device.type != "densor":
                    needs_move = True
                    break
            if needs_move:
                model.to(_DENSOR_DEVICE_STR)
            return model

        vars(_dispatch_model)["_densor_hf_hook"] = True
        _patch_attr(accelerate_big_modeling, "dispatch_model", _dispatch_model)
        _patch_attr(accelerate_utils, "dispatch_model", _dispatch_model)
        _patch_attr(accelerate_mod, "dispatch_model", _dispatch_model)

    # Patch load_checkpoint_in_model to stream safetensors directly to workers.
    orig_load_ckpt = getattr(accelerate_modeling, "load_checkpoint_in_model", None)
    if orig_load_ckpt is not None and not getattr(orig_load_ckpt, "_densor_hf_hook", False):
        orig_sig = inspect.signature(orig_load_ckpt)

        def _load_checkpoint_in_model(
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
            """
            if device_map is None or not is_densor_device_spec(device_map):
                return orig_load_ckpt(model, checkpoint, device_map, *args, **kwargs)
            normalized = normalize_densor_device_map(device_map)
            _ = normalized
            if _is_repo_or_local_checkpoint(checkpoint):
                try:
                    bound = orig_sig.bind_partial(model, checkpoint, device_map, *args, **kwargs)
                except TypeError:
                    bound = None

                def _bound_arg(name: str, default: Any = None) -> Any:
                    """Extract a named argument from a partial signature binding or kwargs.

                    Args:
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
                    return kwargs.get(name, default)

                dtype_arg = _bound_arg("dtype")
                strict = bool(_bound_arg("strict", False))
                missing, unexpected = load_and_assign_into_model(
                    model,
                    checkpoint,
                    dtype=dtype_arg,
                    finalize=True,
                    strict=strict,
                )
                if strict and (missing or unexpected):
                    raise ValueError(
                        "Strict checkpoint loading failed for densor:0: "
                        f"missing={missing[:5]} unexpected={unexpected[:5]}"
                    )
                return None
            logger.warning(
                "Checkpoint %r is not in safetensors format; falling back to accelerate's loader "
                "(controller RAM may materialize checkpoint tensors).",
                checkpoint,
            )
            try:
                return orig_load_ckpt(model, checkpoint, normalized, *args, **kwargs)
            except Exception:
                logger.warning("Retrying non-densor accelerate checkpoint fallback with CPU materialization.")
                return orig_load_ckpt(model, checkpoint, None, *args, **kwargs)

        vars(_load_checkpoint_in_model)["_densor_hf_hook"] = True
        _patch_attr(accelerate_modeling, "load_checkpoint_in_model", _load_checkpoint_in_model)
        _patch_attr(accelerate_utils, "load_checkpoint_in_model", _load_checkpoint_in_model)
        _patch_attr(accelerate_big_modeling, "load_checkpoint_in_model", _load_checkpoint_in_model)
        _patch_attr(accelerate_mod, "load_checkpoint_in_model", _load_checkpoint_in_model)

    # Patch load_checkpoint_and_dispatch to normalize string densor devices first.
    orig_load_dispatch = getattr(accelerate_big_modeling, "load_checkpoint_and_dispatch", None)
    if orig_load_dispatch is not None and not getattr(orig_load_dispatch, "_densor_hf_hook", False):
        def _load_checkpoint_and_dispatch(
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
            if device_map is None or not is_densor_device_spec(device_map):
                return orig_load_dispatch(model, checkpoint, device_map, *args, **kwargs)
            normalized = normalize_densor_device_map(device_map)
            return orig_load_dispatch(model, checkpoint, normalized, *args, **kwargs)

        vars(_load_checkpoint_and_dispatch)["_densor_hf_hook"] = True
        _patch_attr(accelerate_big_modeling, "load_checkpoint_and_dispatch", _load_checkpoint_and_dispatch)
        _patch_attr(accelerate_utils, "load_checkpoint_and_dispatch", _load_checkpoint_and_dispatch)
        _patch_attr(accelerate_mod, "load_checkpoint_and_dispatch", _load_checkpoint_and_dispatch)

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
    "enable_hf",
    "install_accelerate_hook",
    "install_transformers_hook",
    "is_accelerate_enabled",
    "is_densor_device_spec",
    "is_hf_enabled",
    "normalize_densor_device_map",
]
