"""Checkpoint renames and conversions from the mapping table of ``transformers`` 5."""

from __future__ import annotations

import copy
import importlib
import sys
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch

from .protocol import FP8_DTYPES


@dataclass(frozen=True)
class ConversionPart:
    """One checkpoint tensor that is an input of a conversion."""

    ckpt_key: str
    source_pattern: str


def _expands(converter: Any) -> bool:
    """Return whether an entry of the table makes plain weights from a quantized format.

    Args:
        converter: Entry of the table of ``transformers``.

    Returns:
        ``True`` if one of its steps comes from a quantizer.
    """
    return any(hasattr(step, "hf_quantizer") for step in getattr(converter, "operations", None) or ())


@dataclass
class TensorConversion:
    """A merge, split, or other operation that makes model tensors from checkpoint tensors.

    For example, the parts ``experts.0.w1.weight`` and ``experts.1.w1.weight`` give one
    target ``experts.gate_up_proj``.

    Attributes:
        target_key: Model key of the first target.
        converter: Entry of the mapping table.
        parts: Checkpoint tensors in merge order.
        quantized: ``True`` when the load quantized a result.
    """

    target_key: str
    converter: Any
    parts: list[ConversionPart] = field(default_factory=list)
    quantized: bool = False

    @property
    def ckpt_keys(self) -> list[str]:
        """Return the checkpoint keys of all parts in merge order.

        Returns:
            Checkpoint tensor names.
        """
        return [part.ckpt_key for part in self.parts]

    def describe(self) -> str:
        """Describe the conversion for an error message.

        Returns:
            Text with the target, the operations, and the first checkpoint keys of each source pattern.
        """
        sources: list[str] = []
        for pattern in self.converter.source_patterns:
            keys = [part.ckpt_key for part in self.parts if part.source_pattern == pattern]
            sources.append(f"{len(keys)} checkpoint tensor(s) {keys[:3]}{'...' if len(keys) > 3 else ''} for {pattern!r}")
        return f"{self.target_key!r} with {self.converter.operations} from {', '.join(sources)}"


@dataclass(frozen=True)
class CheckpointNames:
    """Checkpoint tensor names after the renames of ``transformers``.

    Attributes:
        names: New name of each checkpoint key. Several parts of one conversion share a name.
        converters: ``(converter, source_pattern)`` of each checkpoint key that is a part.
        transforms: Entries of the mapping table, or ``None`` when no table applies.
    """

    names: dict[str, str]
    converters: dict[str, tuple[Any, str]] = field(default_factory=dict)
    transforms: list[Any] | None = None

    def direct_keys_by_name(self) -> dict[str, str]:
        """Map each new name back to its checkpoint key, without the parts of conversions.

        Returns:
            ``{new_name: checkpoint_key}``. The first key wins when two keys get one name.
        """
        by_name: dict[str, str] = {}
        for key, name in self.names.items():
            if key not in self.converters:
                by_name.setdefault(name, key)
        return by_name

    def raw_keys(self, names: Collection[str]) -> set[str]:
        """Return the checkpoint keys whose new name is in ``names``.

        Args:
            names: New names.

        Returns:
            Matching checkpoint keys.
        """
        return {key for key, name in self.names.items() if name in names}

    def transforms_for_save(self, conversions: Collection[TensorConversion]) -> list[Any]:
        """Return the entries that ``save_pretrained`` must revert.

        An entry with a quantized result is not in the list. Quantized tensors cannot be merged,
        so they keep their new names in the saved files. An entry that expands a quantized format is not
        in the list either, because the model has plain weights now.

        Args:
            conversions: Conversions of the load.

        Returns:
            Entries that matched a checkpoint tensor, or all entries when this version of
            ``transformers`` does not track them.
        """
        quantized = [conversion.converter for conversion in conversions if conversion.quantized]
        return [
            entry
            for entry in self.transforms or []
            if getattr(entry, "was_used", lambda: True)() and not _expands(entry) and not any(entry is other for other in quantized)
        ]

    def renamed_metadata(
        self,
        model: torch.nn.Module,
        metadata: Mapping[str, tuple[tuple[int, ...], torch.dtype]],
    ) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
        """Return checkpoint metadata as if the checkpoint had the names of the model.

        Args:
            model: Model skeleton that gives the shapes of converted tensors.
            metadata: ``{checkpoint_key: (shape, dtype)}``.

        Returns:
            ``{new_name: (shape, dtype)}``, with the results of conversions in place of their parts.
        """
        state = model.state_dict() if self.converters else {}
        prefix = _base_prefix(model)
        renamed: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
        for key, meta in metadata.items():
            name = self.names.get(key, key)
            if key not in self.converters:
                renamed[name] = meta
                continue
            targets = self.converters[key][0].target_patterns
            for target in targets:
                target_name = name.replace(targets[0], target)
                model_key = next((c for c in prefix_variants(target_name, prefix) if c in state), None)
                if model_key is not None:
                    renamed[target_name] = (tuple(state[model_key].shape), meta[1])
        return renamed


def _base_prefix(model: torch.nn.Module) -> str:
    """Return ``model.base_model_prefix`` with a trailing dot.

    Args:
        model: Target model.

    Returns:
        Prefix such as ``"model."``, or an empty string.
    """
    raw = str(getattr(model, "base_model_prefix", "") or "").strip(".")
    return f"{raw}." if raw else ""


def prefix_variants(name: str, dot_prefix: str) -> list[str]:
    """Return ``name`` as it is, without the base model prefix, and with it.

    Args:
        name: Tensor name.
        dot_prefix: Base model prefix with a trailing dot, or an empty string.

    Returns:
        Candidate names in order of preference.
    """
    if not dot_prefix:
        return [name]
    if name.startswith(dot_prefix):
        return [name, name[len(dot_prefix) :], dot_prefix + name]
    return [name, dot_prefix + name]


def _natural_key(name: str) -> list[tuple[int, int, str, int]]:
    """Build a sort key that puts ``experts.2`` before ``experts.10``.

    ``transformers`` visits the checkpoint in this order, and merged experts depend on it.

    Args:
        name: Dotted tensor name.

    Returns:
        Comparable key with one entry for each part of the name.
    """
    key: list[tuple[int, int, str, int]] = []
    for part in name.split("."):
        if part.isdigit():
            key.append((0, int(part), "", -1))
        else:
            text = part.rstrip("0123456789")
            number = part[len(text) :]
            key.append((1, 0, text, int(number) if number else -1))
    return key


def model_weight_transforms(
    model: torch.nn.Module,
    key_mapping: Mapping[str, str] | None = None,
    quantizer: Any | None = None,
) -> list[Any] | None:
    """Read the renames and conversions of ``transformers`` for ``model``.

    Args:
        model: Target model.
        key_mapping: Optional ``key_mapping`` argument of ``from_pretrained``.
        quantizer: Optional quantizer of ``transformers`` that adds the steps to expand its format.

    Returns:
        Ordered entries, or ``None`` when ``model`` is not a ``transformers`` model or the
        installed version has no mapping table.
    """
    # A transformers model exists only if transformers is already imported.
    pretrained_model = getattr(sys.modules.get("transformers"), "PreTrainedModel", None)
    if not isinstance(pretrained_model, type) or not isinstance(model, pretrained_model):
        return None
    try:
        mapping: Any = importlib.import_module("transformers.conversion_mapping")
    except ImportError:
        return None
    get_mapping = getattr(mapping, "get_model_conversion_mapping", None)
    if not callable(get_mapping):
        return None
    options = {} if quantizer is None else {"hf_quantizer": quantizer}
    transforms: Any = get_mapping(model, dict(key_mapping) if key_mapping else None, **options)
    return list(transforms)


def resolve_checkpoint_names(
    model: torch.nn.Module,
    ckpt_keys: Collection[str],
    *,
    key_mapping: Mapping[str, str] | None = None,
    quantizer: Any | None = None,
) -> CheckpointNames:
    """Apply the renames and conversions of ``transformers`` to checkpoint names.

    This follows ``transformers``: all renames in turn, then at most one conversion. A key
    keeps its old name when only the old name exists in the model.

    Args:
        model: Target model skeleton, before quantization replaces modules.
        ckpt_keys: Tensor names in the checkpoint.
        key_mapping: Optional ``key_mapping`` argument of ``from_pretrained``.
        quantizer: Optional quantizer of ``transformers`` that adds the steps to expand its format.

    Returns:
        New names and the conversion of each part.
    """
    transforms = model_weight_transforms(model, key_mapping, quantizer)
    if transforms is None:
        return CheckpointNames({key: key for key in ckpt_keys})
    renames = [entry for entry in transforms if not hasattr(entry, "operations")]
    conversions = [entry for entry in transforms if hasattr(entry, "operations")]
    model_keys = set(model.state_dict().keys())
    prefix = _base_prefix(model)

    def in_model(name: str) -> bool:
        """Return whether the model has ``name``, with or without the base prefix.

        Args:
            name: Candidate tensor name.

        Returns:
            ``True`` when a model tensor matches.
        """
        return any(variant in model_keys for variant in prefix_variants(name, prefix))

    names: dict[str, str] = {}
    converters: dict[str, tuple[Any, str]] = {}
    for key in sorted(ckpt_keys, key=_natural_key):
        name = key
        for entry in renames:
            name, _ = entry.rename_source_key(name)
        match: tuple[Any, str] | None = None
        for entry in conversions:
            name, pattern = entry.rename_source_key(name)
            if pattern is not None:
                match = (entry, pattern)
                break
        if not in_model(name) and in_model(key):
            name, match = key, None
        names[key] = name
        if match is not None:
            converters[key] = match
    return CheckpointNames(names, converters, transforms)


def convert_parts(
    model: torch.nn.Module,
    conversion: TensorConversion,
    parts: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Run the operations of one conversion on CPU tensors.

    Args:
        model: Target model skeleton.
        conversion: Conversion to run.
        parts: CPU tensor of each part. The function empties it, so that memory is free early.

    Returns:
        ``{model_key: tensor}`` for each target.

    Raises:
        ValueError: If the parts are quantized or an operation of ``transformers`` fails.
    """
    expected = model.state_dict()[conversion.target_key].dtype
    quantized = [
        key for key, part in parts.items() if part.dtype in FP8_DTYPES or not part.is_floating_point()
    ]
    expands = _expands(conversion.converter)
    if quantized and not expands and expected.is_floating_point and expected not in FP8_DTYPES:
        raise ValueError(
            "densor cannot merge or split quantized checkpoint tensors: "
            f"{quantized[:3]}. Conversion: {conversion.describe()}"
        )
    converter = copy.deepcopy(conversion.converter)
    for part in conversion.parts:
        converter.add_tensor(
            conversion.target_key,
            part.ckpt_key,
            part.source_pattern,
            parts.pop(part.ckpt_key),
        )
    try:
        results = converter.convert(conversion.target_key, model=model, config=getattr(model, "config", None))
    except Exception as exc:
        raise ValueError(f"The conversion of transformers failed for {conversion.describe()}: {exc}") from exc
    return {key: value if isinstance(value, torch.Tensor) else value[0] for key, value in results.items()}


__all__ = [
    "CheckpointNames",
    "ConversionPart",
    "TensorConversion",
    "convert_parts",
    "model_weight_transforms",
    "prefix_variants",
    "resolve_checkpoint_names",
]
