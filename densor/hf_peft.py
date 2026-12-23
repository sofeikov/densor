"""PEFT / LoRA adapter detection, Densor-native modules, and direct streaming loader."""

from __future__ import annotations

import importlib
import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from safetensors import safe_open

from .enums import Backend, DeviceTargetKind, PeftType
from .hf_conversion import resolve_checkpoint_names
from .hf_placement import (
    DensorDiskOffloadStore,
    ParsedDeviceTarget,
    normalize_densor_device_map,
    parse_device_target,
    resolve_key_target,
    resolve_worker_index,
)
from .hf_quant import (
    DensorAWQLinear,
    DensorBNB4bitLinear,
    DensorBNB8bitLinear,
    DensorFP8Embedding,
    DensorFP8Linear,
    DensorGPTQLinear,
)
from .legacy_loader import resolve_legacy_checkpoint_paths, stream_load_legacy_checkpoint
from .logging_utils import get_logger
from .runtime import RUNTIME

logger = get_logger(__name__)

_QUANTIZED_LINEAR_TYPES: tuple[type[torch.nn.Module], ...] = (
    DensorFP8Linear,
    DensorBNB8bitLinear,
    DensorBNB4bitLinear,
    DensorGPTQLinear,
    DensorAWQLinear,
)

_QUANTIZED_EMBEDDING_TYPES: tuple[type[torch.nn.Module], ...] = (DensorFP8Embedding,)


@dataclass(frozen=True)
class LoraAdapterConfig:
    """Parsed configuration for a PEFT LoRA adapter checkpoint."""

    peft_type: PeftType
    base_model_name_or_path: str | None = None
    r: int = 8
    lora_alpha: float = 8.0
    lora_dropout: float = 0.0
    target_modules: tuple[str, ...] | str | None = None
    modules_to_save: tuple[str, ...] = ()
    bias: str = "none"
    fan_in_fan_out: bool = False
    use_rslora: bool = False
    rank_pattern: dict[str, int] = field(default_factory=dict)
    alpha_pattern: dict[str, float] = field(default_factory=dict)

    def rank_for(self, mod_name: str) -> int:
        """Resolve effective LoRA rank for ``mod_name`` honoring ``rank_pattern``.

        Args:
            mod_name: Dotted module name.

        Returns:
            Integer LoRA rank ``r``.
        """
        for pattern, rank in self.rank_pattern.items():
            if pattern == mod_name or re.search(pattern, mod_name):
                return int(rank)
        return int(self.r)

    def scaling_for(self, mod_name: str) -> float:
        """Compute effective LoRA scaling factor for ``mod_name``.

        Args:
            mod_name: Dotted module name.

        Returns:
            Floating-point scaling multiplier (``alpha / r`` or ``alpha / sqrt(r)`` for RSLoRA).
        """
        rank = self.rank_for(mod_name)
        alpha = float(self.lora_alpha)
        for pattern, pat_alpha in self.alpha_pattern.items():
            if pattern == mod_name or re.search(pattern, mod_name):
                alpha = float(pat_alpha)
                break
        if rank <= 0:
            return 0.0
        return alpha / math.sqrt(rank) if self.use_rslora else alpha / float(rank)


def _locate_adapter_config_file(
    source: str | os.PathLike[str],
    *,
    subfolder: str = "",
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
) -> Path | None:
    """Locate ``adapter_config.json`` in a local directory or HuggingFace cache/repo.

    Args:
        source: Local directory path or HuggingFace repo ID.
        subfolder: Optional relative subfolder.
        revision: Optional HF revision.
        cache_dir: Optional HF cache directory.
        local_files_only: Restrict HF lookup to cached files.
        token: Optional HF auth token.

    Returns:
        Path to ``adapter_config.json`` when found, else ``None``.
    """
    raw = str(os.fspath(source)).strip()
    local_root = Path(raw).expanduser()
    local_base = local_root / subfolder if subfolder else local_root
    if local_base.is_dir():
        cfg = local_base / "adapter_config.json"
        return cfg if cfg.is_file() else None
    if local_root.exists() or raw.startswith(("/", "./", "../", "~")):
        return None
    try:
        hf_hub: Any = importlib.import_module("huggingface_hub")
        fname = f"{subfolder.strip('/')}/adapter_config.json" if subfolder else "adapter_config.json"
        dl = hf_hub.hf_hub_download(
            repo_id=raw,
            filename=fname,
            revision=revision,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            local_files_only=local_files_only,
            token=token,
        )
        p = Path(dl)
        return p if p.is_file() else None
    except Exception:
        return None


def is_peft_adapter_source(
    source: str | os.PathLike[str],
    *,
    subfolder: str = "",
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
) -> bool:
    """Return ``True`` when ``source`` points to a PEFT adapter containing ``adapter_config.json``.

    Args:
        source: Local directory path or HuggingFace repo ID.
        subfolder: Optional relative subfolder.
        revision: Optional HF revision.
        cache_dir: Optional HF cache directory.
        local_files_only: Restrict HF lookup to cached files.
        token: Optional HF auth token.

    Returns:
        ``True`` if ``adapter_config.json`` exists for ``source``.
    """
    raw = str(os.fspath(source)).strip()
    local_root = Path(raw).expanduser()
    local_base = local_root / subfolder if subfolder else local_root
    if local_base.is_dir():
        return (local_base / "adapter_config.json").is_file()
    if local_root.exists() or raw.startswith(("/", "./", "../", "~")):
        return False
    # For remote repo IDs, check only local cache here to avoid unnecessary network calls.
    return (
        _locate_adapter_config_file(
            source,
            subfolder=subfolder,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=True,
            token=token,
        )
        is not None
    )


def load_adapter_config(
    source: str | os.PathLike[str],
    *,
    subfolder: str = "",
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
) -> LoraAdapterConfig:
    """Load and validate a PEFT ``adapter_config.json`` file.

    Args:
        source: Local adapter directory or HuggingFace repo ID.
        subfolder: Optional relative subfolder.
        revision: Optional HF revision.
        cache_dir: Optional HF cache directory.
        local_files_only: Restrict HF lookup to cached files.
        token: Optional HF auth token.

    Returns:
        Parsed :class:`LoraAdapterConfig`.

    Raises:
        FileNotFoundError: If ``adapter_config.json`` cannot be found.
        ValueError: If ``peft_type`` is not ``LORA``.
    """
    cfg_path = _locate_adapter_config_file(
        source,
        subfolder=subfolder,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
    )
    if cfg_path is None:
        raise FileNotFoundError(f"Could not locate adapter_config.json for {source!r}")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid adapter_config.json in {cfg_path}: expected JSON object")
    raw_type = str(raw.get("peft_type", "")).strip().upper()
    if raw_type != PeftType.LORA.value:
        raise ValueError(
            f"Unsupported PEFT adapter type {raw.get('peft_type')!r}; "
            f"densor currently supports {PeftType.LORA.value!r} adapters only"
        )
    raw_targets = raw.get("target_modules")
    targets: tuple[str, ...] | str | None
    if isinstance(raw_targets, str):
        targets = raw_targets
    elif isinstance(raw_targets, (list, tuple, set)):
        targets = tuple(str(t) for t in raw_targets if t)
    else:
        targets = None
    raw_save = raw.get("modules_to_save") or ()
    modules_to_save = tuple(str(m) for m in raw_save if m) if isinstance(raw_save, (list, tuple, set)) else ()
    raw_rp = raw.get("rank_pattern") or {}
    rank_pattern = {str(k): int(v) for k, v in raw_rp.items()} if isinstance(raw_rp, Mapping) else {}
    raw_ap = raw.get("alpha_pattern") or {}
    alpha_pattern = {str(k): float(v) for k, v in raw_ap.items()} if isinstance(raw_ap, Mapping) else {}
    base_name = raw.get("base_model_name_or_path")
    return LoraAdapterConfig(
        peft_type=PeftType.LORA,
        base_model_name_or_path=str(base_name) if base_name else None,
        r=int(raw.get("r", 8)),
        lora_alpha=float(raw.get("lora_alpha", 8.0)),
        lora_dropout=float(raw.get("lora_dropout", 0.0)),
        target_modules=targets,
        modules_to_save=modules_to_save,
        bias=str(raw.get("bias", "none")).lower(),
        fan_in_fan_out=bool(raw.get("fan_in_fan_out", False)),
        use_rslora=bool(raw.get("use_rslora", False)),
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
    )


class DensorLoraLinear(torch.nn.Module):
    """Multi-adapter LoRA wrapper supporting standard ``nn.Linear`` and quantized Densor layers."""

    def __init__(self, base_layer: torch.nn.Module) -> None:
        """Wrap ``base_layer`` with multi-adapter LoRA containers.

        Args:
            base_layer: Underlying ``nn.Linear`` or Densor quantized linear module.
        """
        super().__init__()
        self.base_layer: torch.nn.Module = base_layer
        base_any: Any = base_layer
        self.in_features: int = int(base_any.in_features)
        self.out_features: int = int(base_any.out_features)
        self.lora_A: torch.nn.ModuleDict = torch.nn.ModuleDict()
        self.lora_B: torch.nn.ModuleDict = torch.nn.ModuleDict()
        self.lora_dropout: torch.nn.ModuleDict = torch.nn.ModuleDict()
        self.scaling: dict[str, float] = {}
        self.fan_in_fan_out: dict[str, bool] = {}
        self.active_adapters: list[str] = []
        self.merged_adapters: set[str] = set()
        self.disable_adapters_flag: bool = False

    def is_quantized_base(self) -> bool:
        """Return whether the wrapped base layer is a quantized Densor module.

        Returns:
            ``True`` when ``base_layer`` is quantized (QLoRA).
        """
        return isinstance(self.base_layer, _QUANTIZED_LINEAR_TYPES)

    def add_adapter(
        self,
        adapter_name: str,
        *,
        r: int,
        scaling: float,
        dropout: float = 0.0,
        fan_in_fan_out: bool = False,
        device: torch.device | str | None = Backend.META,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Register a named LoRA adapter pair on ``self``.

        Args:
            adapter_name: Adapter identifier (for example ``"default"``).
            r: LoRA bottleneck rank.
            scaling: Effective multiplier (``alpha / r`` or RSLoRA).
            dropout: Dropout probability applied before ``lora_A``.
            fan_in_fan_out: Transpose delta weight during ``merge()`` when ``True``.
            device: Initial parameter device (defaults to ``meta`` prior to loading).
            dtype: Optional adapter parameter dtype.
        """
        a_proj = torch.nn.Linear(self.in_features, r, bias=False, device=device, dtype=dtype)
        b_proj = torch.nn.Linear(r, self.out_features, bias=False, device=device, dtype=dtype)
        self.lora_A[adapter_name] = a_proj
        self.lora_B[adapter_name] = b_proj
        self.lora_dropout[adapter_name] = torch.nn.Dropout(p=dropout) if dropout > 0.0 else torch.nn.Identity()
        self.scaling[adapter_name] = float(scaling)
        self.fan_in_fan_out[adapter_name] = bool(fan_in_fan_out)
        if adapter_name not in self.active_adapters:
            self.active_adapters = [adapter_name]

    def merge(self, adapter_names: list[str] | None = None) -> None:
        """Merge active LoRA adapter deltas into a standard ``nn.Linear`` base weight.

        Args:
            adapter_names: Optional subset of adapters to merge (defaults to active adapters).

        Raises:
            ValueError: If the base layer is quantized (QLoRA cannot merge in-place).
        """
        if self.is_quantized_base():
            raise ValueError(
                f"Cannot merge LoRA adapter into quantized base layer {type(self.base_layer).__name__}; "
                "run unmerged QLoRA forward instead"
            )
        weight_param = getattr(self.base_layer, "weight", None)
        if not isinstance(weight_param, torch.nn.Parameter):
            raise ValueError("Base layer has no mergeable weight parameter")
        names = list(adapter_names) if adapter_names is not None else list(self.active_adapters)
        with torch.no_grad():
            for name in names:
                if name in self.merged_adapters or name not in self.lora_A:
                    continue
                a_mod = cast(torch.nn.Linear, self.lora_A[name])
                b_mod = cast(torch.nn.Linear, self.lora_B[name])
                delta = (b_mod.weight.to(weight_param.dtype) @ a_mod.weight.to(weight_param.dtype)) * self.scaling[name]
                if self.fan_in_fan_out.get(name, False):
                    delta = delta.transpose(0, 1)
                weight_param.data = weight_param.data + delta
                self.merged_adapters.add(name)

    def unmerge(self, adapter_names: list[str] | None = None) -> None:
        """Subtract previously merged LoRA adapter deltas from the base weight.

        Args:
            adapter_names: Optional subset of adapters to unmerge.
        """
        if self.is_quantized_base():
            return
        weight_param = getattr(self.base_layer, "weight", None)
        if not isinstance(weight_param, torch.nn.Parameter):
            return
        names = list(adapter_names) if adapter_names is not None else list(self.merged_adapters)
        with torch.no_grad():
            for name in names:
                if name not in self.merged_adapters or name not in self.lora_A:
                    continue
                a_mod = cast(torch.nn.Linear, self.lora_A[name])
                b_mod = cast(torch.nn.Linear, self.lora_B[name])
                delta = (b_mod.weight.to(weight_param.dtype) @ a_mod.weight.to(weight_param.dtype)) * self.scaling[name]
                if self.fan_in_fan_out.get(name, False):
                    delta = delta.transpose(0, 1)
                weight_param.data = weight_param.data - delta
                self.merged_adapters.discard(name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute base projection plus active unmerged LoRA adapter contributions.

        Args:
            x: Input tensor of shape ``(..., in_features)``.

        Returns:
            Output tensor of shape ``(..., out_features)``.
        """
        result = self.base_layer(x)
        if self.disable_adapters_flag or not self.active_adapters:
            return result
        for name in self.active_adapters:
            if name in self.merged_adapters or name not in self.lora_A:
                continue
            a_mod = cast(torch.nn.Linear, self.lora_A[name])
            b_mod = cast(torch.nn.Linear, self.lora_B[name])
            drop_mod = self.lora_dropout[name]
            target_dtype = a_mod.weight.dtype if a_mod.weight.dtype.is_floating_point else result.dtype
            inp = x.to(dtype=target_dtype) if x.dtype != target_dtype else x
            delta = b_mod(a_mod(drop_mod(inp))) * self.scaling[name]
            if delta.dtype != result.dtype:
                delta = delta.to(dtype=result.dtype)
            result = result + delta
        return result


class DensorLoraEmbedding(torch.nn.Module):
    """Multi-adapter LoRA wrapper for ``nn.Embedding`` and :class:`DensorFP8Embedding`."""

    def __init__(self, base_layer: torch.nn.Module) -> None:
        """Wrap an embedding base layer with LoRA parameter containers.

        Args:
            base_layer: Underlying embedding module.
        """
        super().__init__()
        self.base_layer: torch.nn.Module = base_layer
        base_any: Any = base_layer
        self.num_embeddings: int = int(base_any.num_embeddings)
        self.embedding_dim: int = int(base_any.embedding_dim)
        self.lora_embedding_A: torch.nn.ParameterDict = torch.nn.ParameterDict()
        self.lora_embedding_B: torch.nn.ParameterDict = torch.nn.ParameterDict()
        self.scaling: dict[str, float] = {}
        self.active_adapters: list[str] = []
        self.merged_adapters: set[str] = set()
        self.disable_adapters_flag: bool = False

    def add_adapter(
        self,
        adapter_name: str,
        *,
        r: int,
        scaling: float,
        device: torch.device | str | None = Backend.META,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Register named embedding LoRA parameters.

        Args:
            adapter_name: Adapter identifier.
            r: LoRA bottleneck rank.
            scaling: Effective scaling factor.
            device: Initial parameter device.
            dtype: Optional dtype.
        """
        self.lora_embedding_A[adapter_name] = torch.nn.Parameter(
            torch.empty((r, self.num_embeddings), device=device, dtype=dtype),
            requires_grad=False,
        )
        self.lora_embedding_B[adapter_name] = torch.nn.Parameter(
            torch.empty((self.embedding_dim, r), device=device, dtype=dtype),
            requires_grad=False,
        )
        self.scaling[adapter_name] = float(scaling)
        if adapter_name not in self.active_adapters:
            self.active_adapters = [adapter_name]

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute base embedding lookup plus active LoRA embedding deltas.

        Args:
            input_ids: Integer token ID tensor.

        Returns:
            Combined embedding tensor of shape ``(*input_ids.shape, embedding_dim)``.
        """
        result = self.base_layer(input_ids)
        if self.disable_adapters_flag or not self.active_adapters:
            return result
        for name in self.active_adapters:
            if name in self.merged_adapters or name not in self.lora_embedding_A:
                continue
            emb_a = self.lora_embedding_A[name]
            emb_b = self.lora_embedding_B[name]
            after_a = F.embedding(input_ids, emb_a.transpose(0, 1))
            delta = (after_a @ emb_b.transpose(0, 1)) * self.scaling[name]
            if delta.dtype != result.dtype:
                delta = delta.to(dtype=result.dtype)
            result = result + delta
        return result


def _normalize_adapter_key(raw_key: str) -> tuple[str, str, str | None, str | None]:
    """Parse a PEFT adapter state-dict key into ``(module_path, kind, adapter_name, attr)``.

    Examples:
        - ``"base_model.model.layers.0.q_proj.lora_A.weight"`` ->
          ``("layers.0.q_proj", "lora_A", None, "weight")``
        - ``"base_model.model.layers.0.q_proj.lora_A.my_adp.weight"`` ->
          ``("layers.0.q_proj", "lora_A", "my_adp", "weight")``
        - ``"model.layers.0.q_proj.lora_B.default.weight"`` ->
          ``("model.layers.0.q_proj", "lora_B", "default", "weight")``

    Args:
        raw_key: Raw tensor name stored in the adapter checkpoint.

    Returns:
        Tuple of ``(module_path, kind, explicit_adapter_name_or_none, attr_or_none)``.
    """
    key = raw_key
    for prefix in ("base_model.model.", "base_model."):
        if key.startswith(prefix):
            key = key[len(prefix) :]
            break
    for kind in ("lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B"):
        token = f".{kind}."
        if token in key:
            mod_path, rest = key.split(token, 1)
            parts = rest.split(".")
            if kind in ("lora_embedding_A", "lora_embedding_B"):
                if len(parts) == 1:
                    return mod_path, kind, parts[0], None
                return mod_path, kind, parts[0], parts[1]
            if len(parts) == 1:
                return mod_path, kind, None, parts[0]
            return mod_path, kind, parts[0], parts[-1]
    if ".modules_to_save." in key:
        mod_path, rest = key.split(".modules_to_save.", 1)
        parts = rest.split(".", 1)
        if len(parts) == 2:
            return mod_path, "modules_to_save", parts[0], parts[1]
    return key, "other", None, None


def _resolve_model_module_name(model: torch.nn.Module, candidate: str) -> str | None:
    """Match an adapter module path against ``model.named_modules()`` accounting for prefix.

    Args:
        model: Target base model.
        candidate: Normalized dotted module path from the adapter checkpoint.

    Returns:
        Matched module name inside ``model``, or ``None``.
    """
    names = {name for name, _ in model.named_modules() if name}
    if candidate in names:
        return candidate
    raw_prefix = str(getattr(model, "base_model_prefix", "") or "").strip(".")
    if raw_prefix:
        dot_prefix = f"{raw_prefix}."
        if candidate.startswith(dot_prefix):
            stripped = candidate[len(dot_prefix) :]
            if stripped in names:
                return stripped
        else:
            prefixed = f"{dot_prefix}{candidate}"
            if prefixed in names:
                return prefixed
    return None


def _can_adapt(module: torch.nn.Module, kind: str, attr: str | None) -> bool:
    """Return whether ``module`` can take an adapter tensor of ``kind``.

    Args:
        module: Base module, without a LoRA wrapper.
        kind: Tensor kind from :func:`_normalize_adapter_key`.
        attr: Attribute name of a ``modules_to_save`` tensor.

    Returns:
        ``True`` when densor can attach the tensor.
    """
    if kind in ("lora_A", "lora_B"):
        return isinstance(module, (torch.nn.Linear, *_QUANTIZED_LINEAR_TYPES))
    if kind in ("lora_embedding_A", "lora_embedding_B"):
        return isinstance(module, (torch.nn.Embedding, *_QUANTIZED_EMBEDDING_TYPES))
    return attr is not None and hasattr(module, attr)


def _infer_base_module_target(
    base_module: torch.nn.Module,
    mod_name: str,
    device_map: Mapping[str, str] | None,
) -> ParsedDeviceTarget:
    """Determine where adapter tensors for ``mod_name`` should live to match ``base_module``.

    Args:
        base_module: Underlying linear or embedding module.
        mod_name: Dotted module name in the model.
        device_map: Optional explicit or ``model.hf_device_map`` mapping.

    Returns:
        :class:`ParsedDeviceTarget` matching the base layer's device/worker placement.
    """
    if device_map:
        try:
            target = resolve_key_target(mod_name, device_map)
            return target
        except ValueError:
            pass
    for param in base_module.parameters():
        if param.device.type == Backend.DENSOR:
            pinned_w = RUNTIME.get_tensor_worker_idx(param)
            if pinned_w is not None:
                return ParsedDeviceTarget(
                    kind=DeviceTargetKind.DENSOR_WORKER,
                    canonical=f"{Backend.DENSOR}:worker:{pinned_w}",
                    torch_device=torch.device(f"{Backend.DENSOR}:0"),
                    worker_spec=pinned_w,
                )
            return parse_device_target(f"{Backend.DENSOR}:0")
        if param.device.type != Backend.META:
            return parse_device_target(param.device)
    return parse_device_target(f"{Backend.DENSOR}:0")


def _replace_submodule(root: torch.nn.Module, mod_name: str, new_mod: torch.nn.Module) -> None:
    """Replace submodule ``mod_name`` on ``root`` with ``new_mod``.

    Args:
        root: Root PyTorch model.
        mod_name: Dotted attribute path.
        new_mod: Replacement module instance.
    """
    if "." in mod_name:
        parent_name, attr = mod_name.rsplit(".", 1)
        parent = root.get_submodule(parent_name)
    else:
        parent = root
        attr = mod_name
    setattr(parent, attr, new_mod)


def _locate_adapter_weight_files(
    source: str | os.PathLike[str],
    *,
    subfolder: str = "",
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
    use_safetensors: bool | None = None,
) -> tuple[list[Path], bool]:
    """Locate ``adapter_model.safetensors`` or ``adapter_model.bin`` files.

    Args:
        source: Local adapter directory or HuggingFace repo ID.
        subfolder: Optional relative subfolder.
        revision: Optional HF revision.
        cache_dir: Optional HF cache directory.
        local_files_only: Restrict HF lookup to cached files.
        token: Optional HF auth token.
        use_safetensors: Explicit format preference (``True``, ``False``, or ``None``).

    Returns:
        Tuple of ``(paths, is_safetensors)``.

    Raises:
        FileNotFoundError: If no matching adapter weights file is found.
    """
    raw = str(os.fspath(source)).strip()
    local_root = Path(raw).expanduser()
    local_base = local_root / subfolder if subfolder else local_root
    if local_base.is_dir():
        st_path = local_base / "adapter_model.safetensors"
        bin_path = local_base / "adapter_model.bin"
        if use_safetensors is False:
            if bin_path.is_file():
                return [bin_path], False
            raise FileNotFoundError(f"No adapter_model.bin found in {local_base}")
        if use_safetensors is True:
            if st_path.is_file():
                return [st_path], True
            raise FileNotFoundError(f"No adapter_model.safetensors found in {local_base}")
        if st_path.is_file():
            return [st_path], True
        if bin_path.is_file():
            return [bin_path], False
        raise FileNotFoundError(f"No adapter weights file found in {local_base}")

    # HuggingFace Hub fallback
    if use_safetensors is not False:
        try:
            hf_hub: Any = importlib.import_module("huggingface_hub")
            fname = f"{subfolder.strip('/')}/adapter_model.safetensors" if subfolder else "adapter_model.safetensors"
            dl = hf_hub.hf_hub_download(
                repo_id=raw,
                filename=fname,
                revision=revision,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
                local_files_only=local_files_only,
                token=token,
            )
            return [Path(dl)], True
        except Exception:
            if use_safetensors is True:
                raise
    bin_paths = resolve_legacy_checkpoint_paths(
        source,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
        subfolder=subfolder,
    )
    return bin_paths, False


def _attach_peft_model_helpers(model: torch.nn.Module) -> None:
    """Attach convenience multi-adapter management methods to ``model``.

    Args:
        model: Base model wrapped with one or more LoRA adapters.
    """
    if not hasattr(model, "peft_config"):
        setattr(model, "peft_config", {})  # noqa: B010
    if not hasattr(model, "active_adapters"):
        setattr(model, "active_adapters", [])  # noqa: B010

    def _set_adapter(adapter_name: str | list[str]) -> None:
        """Activate one or more named LoRA adapters across all wrapped modules.

        Args:
            adapter_name: Single adapter name or list of adapter names.
        """
        names = [adapter_name] if isinstance(adapter_name, str) else list(adapter_name)
        setattr(model, "active_adapters", names)  # noqa: B010
        for mod in model.modules():
            if isinstance(mod, (DensorLoraLinear, DensorLoraEmbedding)):
                mod.active_adapters = [n for n in names if n in mod.scaling]

    def _enable_adapters() -> None:
        """Enable LoRA adapter deltas across all wrapped modules."""
        for mod in model.modules():
            if isinstance(mod, (DensorLoraLinear, DensorLoraEmbedding)):
                mod.disable_adapters_flag = False

    def _disable_adapters() -> None:
        """Temporarily disable LoRA adapter deltas across all wrapped modules."""
        for mod in model.modules():
            if isinstance(mod, (DensorLoraLinear, DensorLoraEmbedding)):
                mod.disable_adapters_flag = True

    def _load_adapter(
        adapter_path: str | os.PathLike[str],
        adapter_name: str = "default",
        **kw: Any,
    ) -> torch.nn.Module:
        """Load and attach an additional named LoRA adapter onto ``model``.

        Args:
            adapter_path: Local adapter directory or HuggingFace repo ID.
            adapter_name: Name assigned to the loaded adapter.
            **kw: Extra keyword arguments forwarded to :func:`load_lora_adapter`.

        Returns:
            The updated ``model``.
        """
        return load_lora_adapter(model, adapter_path, adapter_name=adapter_name, **kw)

    def _merge_and_unload(adapter_names: list[str] | None = None) -> torch.nn.Module:
        """Merge active LoRA adapters into base linear weights and unwrap layers.

        Args:
            adapter_names: Optional subset of adapters to merge.

        Returns:
            The unwrapped ``model``.
        """
        replacements: list[tuple[str, torch.nn.Module]] = []
        for mod_name, mod in model.named_modules():
            if isinstance(mod, DensorLoraLinear):
                mod.merge(adapter_names)
                replacements.append((mod_name, mod.base_layer))
        for mod_name, base_layer in replacements:
            _replace_submodule(model, mod_name, base_layer)
        return model

    setattr(model, "set_adapter", _set_adapter)  # noqa: B010
    setattr(model, "enable_adapters", _enable_adapters)  # noqa: B010
    setattr(model, "disable_adapters", _disable_adapters)  # noqa: B010
    setattr(model, "load_adapter", _load_adapter)  # noqa: B010
    setattr(model, "merge_and_unload", _merge_and_unload)  # noqa: B010


def load_lora_adapter(
    model: torch.nn.Module,
    adapter_source: str | os.PathLike[str],
    *,
    adapter_name: str = "default",
    device_map: Mapping[str, Any] | str | torch.device | None = None,
    subfolder: str = "",
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
    use_safetensors: bool | None = None,
    dtype: torch.dtype | str | None = None,
    key_mapping: Mapping[str, str] | None = None,
    unused_keys: list[str] | None = None,
) -> torch.nn.Module:
    """Attach and stream a PEFT/LoRA adapter directly onto ``model``.

    Each adapter's ``lora_A`` and ``lora_B`` tensors are routed to the exact same
    device or pinned worker as the wrapped base layer (including quantized QLoRA layers).
    Module names get the same renames as the base checkpoint. A warning names the adapter
    tensors that the model cannot use.

    Args:
        model: Loaded base model (on ``densor:0``, heterogeneous devices, or ``cpu``).
        adapter_source: Local adapter directory or HuggingFace repo ID.
        adapter_name: Name assigned to the loaded adapter (defaults to ``"default"``).
        device_map: Optional placement map overriding ``model.hf_device_map``.
        subfolder: Optional subfolder inside the adapter directory or repo.
        revision: Optional HF revision.
        cache_dir: Optional HF cache directory.
        local_files_only: Restrict HF lookup to cached files.
        token: Optional HF auth token.
        use_safetensors: Explicit format preference (``True``, ``False``, or ``None``).
        dtype: Optional floating-point dtype cast for adapter weights.
        key_mapping: Optional ``key_mapping`` argument of ``from_pretrained``.
        unused_keys: Optional list that receives the names of the adapter tensors without a module.

    Returns:
        The modified ``model`` with LoRA adapter layers attached and populated.

    Raises:
        FileNotFoundError: If ``adapter_config.json`` or adapter weights are missing.
        ValueError: If the adapter type is unsupported or has invalid shapes, or if the model
            can use no tensor of the adapter.
    """
    from .safetensors_loader import load_safetensors

    cfg = load_adapter_config(
        adapter_source,
        subfolder=subfolder,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
    )
    weight_paths, is_safetensors = _locate_adapter_weight_files(
        adapter_source,
        subfolder=subfolder,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
        use_safetensors=use_safetensors,
    )

    norm_map: dict[str, str] | None = None
    raw_map = device_map if device_map is not None else getattr(model, "hf_device_map", None)
    if raw_map is not None:
        try:
            norm_map = normalize_densor_device_map(raw_map)
        except ValueError:
            norm_map = None

    # Inspect adapter keys from headers only.
    raw_keys: list[str]
    key_file_map: dict[str, Path] = {}
    if is_safetensors:
        from .safetensors_loader import parse_safetensors_header

        raw_keys = []
        for p in weight_paths:
            resolved_p, infos = parse_safetensors_header(p)
            for info in infos:
                raw_keys.append(info.name)
                key_file_map[info.name] = resolved_p
    else:
        from .legacy_loader import inspect_legacy_checkpoint

        metas, all_zip = inspect_legacy_checkpoint(weight_paths)
        if all_zip and metas:
            raw_keys = [m.name for m in metas]
        else:
            raw_state = torch.load(str(weight_paths[0]), map_location=str(Backend.CPU), weights_only=True)
            raw_keys = [str(k) for k in raw_state]
            del raw_state

    # Parse keys and decide placement target per raw key.
    densor_keys: list[str] = []
    key_worker_map: dict[str, int | str] = {}
    non_densor_targets: dict[str, ParsedDeviceTarget] = {}
    disk_targets: list[str] = []
    parsed_entries: list[tuple[str, str, str, str | None]] = []
    module_targets: dict[str, ParsedDeviceTarget] = {}
    module_ranks: dict[str, int] = {}
    # The patterns in the adapter config use the module names of the adapter.
    config_names: dict[str, str] = {}
    unused: list[str] = []

    # The mapping table of transformers has names of base tensors, so rename the weight of each module.
    base_names: dict[str, str] = {}
    for rk in raw_keys:
        cand_mod, kind, _explicit_adp, attr = _normalize_adapter_key(rk)
        base_names[rk] = f"{cand_mod}.{attr if kind == 'modules_to_save' else 'weight'}"
    ckpt_names = resolve_checkpoint_names(model, set(base_names.values()), key_mapping=key_mapping)

    for rk in raw_keys:
        cand_mod, kind, _explicit_adp, attr = _normalize_adapter_key(rk)
        if kind == "other":
            unused.append(rk)
            continue
        mod_name: str | None = None
        # LoRA factors cannot follow a merge or a split of the base weight.
        if base_names[rk] not in ckpt_names.converters:
            new_mod, _, new_attr = ckpt_names.names[base_names[rk]].rpartition(".")
            mod_name = _resolve_model_module_name(model, new_mod)
            if mod_name is not None and kind == "modules_to_save":
                attr = new_attr
        if mod_name is None:
            mod_name = _resolve_model_module_name(model, cand_mod)
        if mod_name is None:
            unused.append(rk)
            continue
        mod = model.get_submodule(mod_name)
        base_mod = mod.base_layer if isinstance(mod, (DensorLoraLinear, DensorLoraEmbedding)) else mod
        if not _can_adapt(base_mod, kind, attr):
            unused.append(rk)
            continue
        config_names[mod_name] = cand_mod
        target = _infer_base_module_target(base_mod, mod_name, norm_map)
        module_targets[mod_name] = target
        parsed_entries.append((rk, mod_name, kind, attr))
        if target.kind == DeviceTargetKind.DENSOR:
            densor_keys.append(rk)
        elif target.kind == DeviceTargetKind.DENSOR_WORKER:
            densor_keys.append(rk)
            assert target.worker_spec is not None
            key_worker_map[rk] = target.worker_spec
        elif target.kind == DeviceTargetKind.DISK:
            disk_targets.append(rk)
        else:
            non_densor_targets[rk] = target

    if unused:
        shown = f"{unused[:10]}{'...' if len(unused) > 10 else ''}"
        if not parsed_entries:
            raise ValueError(f"The model can use no tensor of the adapter {adapter_source!r}: {shown}")
        logger.warning(
            "The model cannot use %d of %d tensor(s) of the adapter %r: %s",
            len(unused),
            len(raw_keys),
            adapter_source,
            shown,
        )
        if unused_keys is not None:
            unused_keys.extend(unused)

    # Stream adapter weights onto their matching device/worker targets.
    loaded_state: dict[str, torch.Tensor] = {}
    if is_safetensors:
        if densor_keys:
            loaded_state.update(
                load_safetensors(
                    weight_paths,
                    dtype=dtype,
                    keys=densor_keys,
                    key_worker_map=key_worker_map or None,
                )
            )
        if non_densor_targets or disk_targets:
            target_dtype_obj: torch.dtype | None = None
            if dtype is not None:
                from .protocol import normalize_dtype

                target_dtype_obj = normalize_dtype(dtype)
            for rk in [*non_densor_targets.keys(), *disk_targets]:
                p = key_file_map[rk]
                with safe_open(str(p), framework="pt", device=str(Backend.CPU)) as fh:
                    t = fh.get_tensor(rk)
                if target_dtype_obj is not None and t.is_floating_point():
                    t = t.to(dtype=target_dtype_obj)
                if rk in non_densor_targets:
                    dest = non_densor_targets[rk].torch_device or torch.device(Backend.CPU)
                    loaded_state[rk] = t.to(dest) if dest.type != Backend.CPU else t
                else:
                    loaded_state[rk] = t
    else:
        key_targets_map: dict[str, ParsedDeviceTarget] = {}
        for rk, mod_name, _kind, _attr in parsed_entries:
            key_targets_map[rk] = module_targets[mod_name]
        offload_store: DensorDiskOffloadStore | None = getattr(model, "_densor_offload_store", None)
        if disk_targets and offload_store is None:
            offload_store = DensorDiskOffloadStore()
            setattr(model, "_densor_offload_store", offload_store)  # noqa: B010
        loaded_state.update(
            stream_load_legacy_checkpoint(
                weight_paths,
                keys=[rk for rk, _, _, _ in parsed_entries],
                key_targets=key_targets_map,
                dtype=dtype,
                offload_store=offload_store,
            )
        )

    # Infer ranks from loaded lora_A / lora_embedding_A tensors.
    for rk, mod_name, kind, _attr in parsed_entries:
        if rk not in loaded_state:
            continue
        t = loaded_state[rk]
        if kind == "lora_A":
            module_ranks[mod_name] = int(t.shape[0])
        elif kind == "lora_embedding_A":
            module_ranks[mod_name] = int(t.shape[0])

    # Wrap target modules and assign streamed tensors.
    for rk, mod_name, kind, attr in parsed_entries:
        if rk not in loaded_state:
            continue
        tensor = loaded_state[rk]
        target = module_targets[mod_name]
        current_mod = model.get_submodule(mod_name)
        if kind == "modules_to_save" and attr is not None:
            setattr(current_mod, attr, torch.nn.Parameter(tensor, requires_grad=False))
            continue

        if kind in ("lora_A", "lora_B"):
            if not isinstance(current_mod, DensorLoraLinear):
                wrapper = DensorLoraLinear(current_mod)
                _replace_submodule(model, mod_name, wrapper)
                current_mod = wrapper
            if adapter_name not in current_mod.lora_A:
                rank = module_ranks.get(mod_name, cfg.rank_for(config_names[mod_name]))
                current_mod.add_adapter(
                    adapter_name,
                    r=rank,
                    scaling=cfg.scaling_for(config_names[mod_name]),
                    dropout=cfg.lora_dropout,
                    fan_in_fan_out=cfg.fan_in_fan_out,
                    device=Backend.META,
                    dtype=tensor.dtype,
                )
            proj_dict = current_mod.lora_A if kind == "lora_A" else current_mod.lora_B
            proj = cast(torch.nn.Linear, proj_dict[adapter_name])
            if target.kind == DeviceTargetKind.DISK:
                store: DensorDiskOffloadStore | None = getattr(model, "_densor_offload_store", None)
                if store is None:
                    store = DensorDiskOffloadStore()
                    setattr(model, "_densor_offload_store", store)  # noqa: B010
                full_key = f"{mod_name}.{kind}.{adapter_name}.weight"
                if tensor.device.type != Backend.META:
                    store.store_tensor(full_key, tensor)
                proj.weight = torch.nn.Parameter(
                    torch.empty(tuple(tensor.shape), dtype=tensor.dtype, device=Backend.META),
                    requires_grad=False,
                )
            else:
                if target.kind == DeviceTargetKind.DENSOR_WORKER and tensor.device.type != Backend.DENSOR:
                    cluster = RUNTIME._get_cluster() or RUNTIME.connect()
                    assert target.worker_spec is not None
                    w_idx = resolve_worker_index(target.worker_spec, cluster)
                    w_name = str(getattr(cluster.workers[w_idx], "name", f"worker-{w_idx}"))
                    cpu_t = tensor.detach().to(Backend.CPU).contiguous()
                    shards = RUNTIME._plan_shards(tuple(int(d) for d in cpu_t.shape), worker_idx=w_idx)
                    d_t = RUNTIME._wrap_shards(
                        tuple(int(d) for d in cpu_t.shape),
                        cpu_t.dtype,
                        shards,
                        placement=f"Worker({w_name})",
                    )
                    RUNTIME._scatter_base_cpu(RUNTIME._get_entry(d_t), cpu_t)
                    tensor = d_t
                proj.weight = torch.nn.Parameter(tensor, requires_grad=False)
        elif kind in ("lora_embedding_A", "lora_embedding_B"):
            if not isinstance(current_mod, DensorLoraEmbedding):
                emb_wrapper = DensorLoraEmbedding(current_mod)
                _replace_submodule(model, mod_name, emb_wrapper)
                current_mod = emb_wrapper
            if adapter_name not in current_mod.lora_embedding_A:
                rank = module_ranks.get(mod_name, cfg.rank_for(config_names[mod_name]))
                current_mod.add_adapter(
                    adapter_name,
                    r=rank,
                    scaling=cfg.scaling_for(config_names[mod_name]),
                    device=Backend.META,
                    dtype=tensor.dtype,
                )
            pdict = current_mod.lora_embedding_A if kind == "lora_embedding_A" else current_mod.lora_embedding_B
            pdict[adapter_name] = torch.nn.Parameter(tensor, requires_grad=False)

    _attach_peft_model_helpers(model)
    model_any: Any = model
    peft_cfgs: dict[str, LoraAdapterConfig] = model_any.peft_config
    peft_cfgs[adapter_name] = cfg
    setattr(model, "active_adapters", [adapter_name])  # noqa: B010
    for mod in model.modules():
        if isinstance(mod, (DensorLoraLinear, DensorLoraEmbedding)) and adapter_name in mod.scaling:
            mod.active_adapters = [adapter_name]
    return model


def load_peft_from_pretrained(
    cls: Any,
    adapter_source: str | os.PathLike[str],
    *model_args: Any,
    adapter_name: str = "default",
    **kwargs: Any,
) -> Any:
    """Load a base model directly onto Densor and attach a PEFT/LoRA adapter.

    Args:
        cls: Target ``PreTrainedModel`` class.
        adapter_source: Local adapter directory or HuggingFace repo ID.
        *model_args: Extra positional arguments forwarded to base model loading.
        adapter_name: Adapter name (defaults to ``"default"``).
        **kwargs: Keyword arguments forwarded to base model and adapter loading.

    Returns:
        Model with base weights and LoRA adapter loaded, or ``(model, loading_info)``
        when ``output_loading_info=True``.

    Raises:
        ValueError: If ``adapter_config.json`` lacks ``base_model_name_or_path``.
    """
    from .safetensors_loader import _from_pretrained_direct

    subfolder = str(kwargs.get("subfolder") or "")
    revision = kwargs.get("revision")
    cache_dir = kwargs.get("cache_dir")
    local_files_only = bool(kwargs.get("local_files_only", False))
    token = kwargs.get("token")
    cfg = load_adapter_config(
        adapter_source,
        subfolder=subfolder,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
    )
    base_path = kwargs.pop("base_model_name_or_path", None) or cfg.base_model_name_or_path
    if not base_path:
        raise ValueError(
            f"PEFT adapter {adapter_source!r} is missing base_model_name_or_path in adapter_config.json"
        )
    output_loading_info = bool(kwargs.get("output_loading_info", False))
    base_kwargs = dict(kwargs)
    base_kwargs.pop("subfolder", None)
    base_out = _from_pretrained_direct(cls, base_path, *model_args, **base_kwargs)
    if output_loading_info:
        model, loading_info = base_out
    else:
        model = base_out
        loading_info = None
    unused_keys: list[str] = []
    load_lora_adapter(
        model,
        adapter_source,
        adapter_name=adapter_name,
        device_map=kwargs.get("device_map"),
        subfolder=subfolder,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
        use_safetensors=kwargs.get("use_safetensors"),
        dtype=kwargs.get("dtype") if kwargs.get("dtype") is not None else kwargs.get("torch_dtype"),
        key_mapping=kwargs.get("key_mapping"),
        unused_keys=unused_keys,
    )
    if loading_info is not None:
        loading_info["unexpected_keys"] = [*loading_info["unexpected_keys"], *unused_keys]
        return model, loading_info
    return model


__all__ = [
    "DensorLoraEmbedding",
    "DensorLoraLinear",
    "LoraAdapterConfig",
    "is_peft_adapter_source",
    "load_adapter_config",
    "load_lora_adapter",
    "load_peft_from_pretrained",
]
