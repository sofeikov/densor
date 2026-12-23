"""Choose the worker of each model layer from measured costs."""

from __future__ import annotations

import contextlib
import copy
import gc
import importlib
import inspect
import itertools
import math
import re
import statistics
import time
import traceback
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import torch

from .client import WorkerError
from .enums import Backend, RpcCommand
from .hf_placement import (
    _OFFLOAD_STORE_ATTR,
    _clear_existing_device_hooks,
    _estimate_module_bytes,
    _parse_memory_budget_bytes,
    apply_heterogeneous_dispatch,
    parse_device_target,
    resolve_key_target,
    resolve_worker_index,
)
from .hf_quant import resolve_dequantizer, resolve_quant_spec
from .logging_utils import get_logger
from .p2p.controller import is_link_failure
from .protocol import FP8_DTYPES, dtype_to_name
from .replay import StepReplay
from .runtime import RUNTIME
from .safetensors_loader import _recompute_rope_inv_freq
from .worker.hardware import DEFAULT_CUDA_VRAM_RESERVE

logger = get_logger(__name__)

_SHORT_STAGE: int = 2
_LONG_STAGE: int = 6
_PROMPT_TOKENS: int = 16
_WARM_STEPS: int = 3
_EMPTY_SYNCS: int = 4
# A prompt up to this length runs without a shorter one before it.
_SHORT_PROMPT: int = 64
_TIMED_STEPS: int = 16
_MAX_RECORDED_STEPS: int = 12
_MEASURED_STEPS: int = _MAX_RECORDED_STEPS + _WARM_STEPS + _TIMED_STEPS + 1
_MAX_CACHE_TOKENS: int = 4096
_MAX_TOKENS: int = 2048
# More kinds of layers than this need too much time to measure.
_MAX_KINDS: int = 6
# Smaller singular values than this part of the largest one count as zero.
_RANK_TOLERANCE: float = 1e-3
# A worker sends the class and the text of its error.
_MEMORY_ERROR: re.Pattern[str] = re.compile(r"\b\w*MemoryError\b|out of memory|can't allocate memory", re.IGNORECASE)
_USE_A_MAP: str = 'Give a device_map in place of a plan, for example {"model.layers.0": "densor:worker:1", "": "densor:worker:0"}'


@dataclass(frozen=True)
class ModelBlocks:
    """Parts of a model in the order in which they run.

    For example, Qwen2 has the embedding in ``first``, one entry in ``layers`` for each decoder
    layer, and the norm and the head in ``last``. ``layer_windows`` has the most tokens that the
    cache of a layer keeps, or ``None`` for a layer that keeps all tokens. It can be empty.

    ``layer_kinds`` has the number of the kind of each layer. Kind 0 has the most layers. For example, a
    model with two Mamba layers and then one attention layer has ``(0, 0, 1)``. It is empty when all layers
    are of one kind.
    """

    first: tuple[str, ...]
    layers: tuple[str, ...]
    last: tuple[str, ...]
    first_bytes: int
    layer_bytes: tuple[int, ...]
    last_bytes: int
    shared_bytes: int = 0
    layer_windows: tuple[int | None, ...] = ()
    layer_kinds: tuple[int, ...] = ()


@dataclass(frozen=True)
class LayerKind:
    """Size of the layers of one kind, and of their cache for one token of one sequence.

    A layer whose state does not grow with the sequence has a ``cache_token_bytes`` of 0.
    """

    layer_bytes: int
    cache_token_bytes: int


@dataclass(frozen=True)
class PromptCosts:
    """Measured cost of one worker for one prompt, in milliseconds.

    ``message_ms`` is the time to move the hidden states of the prompt to the worker. ``step_bytes`` is
    the memory for the temporary tensors of the prompt. ``extra_bytes`` is the memory that the
    device holds in addition to the tensors, for example free parts of blocks of the CUDA allocator.
    ``layer_ms`` is for kind 0, and ``other_layer_ms`` is for the kinds 1, 2, and so on.
    """

    stage_ms: float
    layer_ms: float
    head_ms: float
    message_ms: float
    step_bytes: int = 0
    extra_bytes: int = 0
    other_layer_ms: tuple[float, ...] = ()


@dataclass(frozen=True)
class WorkerCosts:
    """Measured cost of one worker, in milliseconds for one decode step.

    ``stage_token_ms`` and ``layer_token_ms`` are the additional times of a stage and of one layer for
    each token in the cache. ``step_bytes``
    and ``step_token_bytes`` give the memory for the temporary tensors of a step, which grows with the
    number of tokens in the cache.

    ``layer_ms`` and ``layer_token_ms`` are for the most common kind of layer. ``other_layer_ms`` and
    ``other_layer_token_ms`` are for the kinds 1, 2, and so on.

    ``excludes`` has the workers that use the same physical memory. A plan uses only one of them.
    ``prompt`` has the costs of a prompt, if they were measured.
    """

    worker: int
    name: str
    capacity_bytes: int
    stage_ms: float
    layer_ms: float
    head_ms: float
    message_ms: float
    stage_token_ms: float = 0.0
    layer_token_ms: float = 0.0
    step_bytes: int = 0
    step_token_bytes: float = 0.0
    excludes: tuple[int, ...] = ()
    prompt: PromptCosts | None = None
    other_layer_ms: tuple[float, ...] = ()
    other_layer_token_ms: tuple[float, ...] = ()


@dataclass(frozen=True)
class PlacementStage:
    """Consecutive layers ``start`` to ``stop - 1`` on one worker.

    ``used_bytes`` counts the weights, the cache, and the temporary tensors of a step. ``prompt_ms`` is
    ``None`` in a plan without ``new_tokens``.
    """

    worker: int
    name: str
    start: int
    stop: int
    used_bytes: int
    step_ms: float
    prompt_ms: float | None = None


@dataclass(frozen=True)
class PlacementPlan:
    """Chosen ``device_map`` with its predicted time for one decode step.

    ``prompt_ms`` is the time to the first new token, and ``total_ms`` the time to the last one. They are
    ``None`` in a plan without ``new_tokens``.
    """

    device_map: dict[str, str]
    step_ms: float
    stages: tuple[PlacementStage, ...]
    prompt_ms: float | None = None
    total_ms: float | None = None


@dataclass(frozen=True)
class StageSample:
    """Measured stage of a short test model.

    ``tokens`` is the length of the cache, and ``step_bytes`` is the memory for temporary tensors.
    ``layers`` is the number of layers of kind 0, and ``other_layers`` has those of the kinds 1, 2, and so on.
    A layer that is larger than the mean of its kind counts more. For example, two layers of kind 0 with 100
    and 200 bytes and a mean of 100 bytes are ``layers=3.0``.
    """

    worker: int
    layers: float
    head: bool
    run_ms: float
    message_ms: float
    tokens: float = 0.0
    step_bytes: int = 0
    other_layers: tuple[float, ...] = ()


@dataclass(frozen=True)
class PromptSample:
    """Measured stage of a short test model for one prompt.

    ``message_ms`` is ``None`` for the first stage, because it gets only the token numbers. The layers are
    counted as in :class:`StageSample`.
    """

    worker: int
    layers: float
    head: bool
    run_ms: float
    message_ms: float | None
    step_bytes: int = 0
    extra_bytes: int = 0
    other_layers: tuple[float, ...] = ()


@dataclass(frozen=True)
class _Lengths:
    """Lengths of the sequences for which a plan is made.

    ``mean`` is the length at which a decode step has its mean time.
    """

    prompt: int
    longest: int
    mean: float
    new: int | None = None

    def total_ms(self, stage: PlacementStage) -> float:
        """Return the time that the search makes as short as possible.

        Args:
            stage: Stage with its times.

        Returns:
            Time of the stage for all new tokens, or for one step without a number of new tokens.
        """
        if self.new is None or stage.prompt_ms is None:
            return stage.step_ms
        return stage.prompt_ms + (self.new - 1) * stage.step_ms


@dataclass(frozen=True)
class PlacementCosts:
    """Costs of a model on the connected workers.

    ``cache_token_bytes`` is the size of the key-value cache of one layer for one token of one
    sequence. ``batch_size`` is the batch size of the measurement. ``prompt_tokens`` is the length of
    the measured prompt, or 0. ``reference_layer_bytes`` is the mean size of a layer. It and
    ``cache_token_bytes`` are for the most common kind of layer, and ``other_kinds`` has the sizes of the
    kinds 1, 2, and so on.
    """

    blocks: ModelBlocks
    workers: tuple[WorkerCosts, ...]
    reference_layer_bytes: int
    cache_token_bytes: int
    batch_size: int = 1
    samples: tuple[StageSample, ...] = field(default=(), repr=False)
    prompt_tokens: int = 0
    prompt_samples: tuple[PromptSample, ...] = field(default=(), repr=False)
    other_kinds: tuple[LayerKind, ...] = ()

    def _by_kind(self, start: int, stop: int, values: Sequence[float]) -> list[float]:
        """Add the values of some layers for each kind of layer.

        Args:
            start: First layer.
            stop: Layer after the last one.
            values: Value of each layer from ``start`` to ``stop - 1``.

        Returns:
            Sum of each kind.
        """
        if not self.other_kinds:
            return [sum(values)]
        sums = [0.0] * (1 + len(self.other_kinds))
        for kind, value in zip(self.blocks.layer_kinds[start:stop], values, strict=True):
            sums[kind] += value
        return sums

    def _cache_bytes(self, start: int, stop: int, tokens: float) -> int:
        """Return the size of the cache of some layers.

        Args:
            start: First layer.
            stop: Layer after the last one.
            tokens: Length of the sequence.

        Returns:
            Bytes for all sequences.
        """
        sizes = (self.cache_token_bytes, *(kind.cache_token_bytes for kind in self.other_kinds))
        found = self._by_kind(start, stop, self._cached_tokens(start, stop, tokens))
        return sum(int(count) * size for count, size in zip(found, sizes, strict=True)) * self.batch_size

    def _lengths(self, max_tokens: int | None, prompt_tokens: int, new_tokens: int | None) -> _Lengths:
        """Check the lengths that the caller wants.

        Args:
            max_tokens: Longest sequence, including the prompt, or ``None`` for the usual one.
            prompt_tokens: Length of the prompt.
            new_tokens: Number of new tokens, or ``None`` for a plan of the decode steps only.

        Returns:
            Lengths.

        Raises:
            ValueError: If the lengths do not match each other or the measurement.
        """
        longest = _longest_sequence(max_tokens, prompt_tokens, new_tokens)
        if new_tokens is None:
            prompt = min(prompt_tokens, longest)
            return _Lengths(prompt, longest, (prompt + longest) / 2)
        if prompt_tokens != self.prompt_tokens:
            measured = f"a prompt of {self.prompt_tokens} tokens" if self.prompt_tokens else "no prompt"
            raise ValueError(f"A plan for a prompt of {prompt_tokens} tokens needs its costs, but {measured} was measured")
        return _Lengths(prompt_tokens, longest, prompt_tokens + new_tokens / 2, new_tokens)

    def _cached_tokens(self, start: int, stop: int, tokens: float) -> list[float]:
        """Return how many tokens the cache of some layers holds.

        Args:
            start: First layer.
            stop: Layer after the last one.
            tokens: Length of the sequence.

        Returns:
            Number of tokens of each layer.
        """
        windows = self.blocks.layer_windows[start:stop] or (None,) * (stop - start)
        return [tokens if window is None else min(window, tokens) for window in windows]

    def _worker(self, spec: int | str) -> WorkerCosts:
        """Find a worker by its index or name.

        Args:
            spec: Worker index or name.

        Returns:
            Costs of the worker.

        Raises:
            ValueError: If the worker was not measured.
        """
        for costs in self.workers:
            if spec in (costs.worker, costs.name):
                return costs
        raise ValueError(f"Worker {spec!r} was not measured")

    def _stage(
        self, costs: WorkerCosts, start: int, stop: int, *, first: bool, last: bool, tokens: _Lengths
    ) -> PlacementStage:
        """Calculate the time and the memory of one stage.

        Args:
            costs: Worker of the stage.
            start: First layer.
            stop: Layer after the last one.
            first: Whether the stage holds the embedding.
            last: Whether the stage holds the norm and the head.
            tokens: Lengths of the sequences.

        Returns:
            Stage.
        """
        blocks = self.blocks
        weights = sum(blocks.layer_bytes[start:stop])
        sizes = (self.reference_layer_bytes, *(kind.layer_bytes for kind in self.other_kinds))
        shares = _layer_shares(blocks, sizes, range(start, stop))
        counts = self._by_kind(start, stop, shares)
        longest = self._cached_tokens(start, stop, tokens.longest)
        cache = self._cache_bytes(start, stop, tokens.longest)
        cache += costs.step_bytes + math.ceil(costs.step_token_bytes * max(longest, default=0))
        prompt_ms: float | None = None
        if tokens.new is not None and (prompt := costs.prompt) is not None:
            cache = max(cache, self._cache_bytes(start, stop, tokens.prompt) + prompt.step_bytes)
            prompt_ms = prompt.stage_ms + _dot((prompt.layer_ms, *prompt.other_layer_ms), counts)
            prompt_ms += (0.0 if first else prompt.message_ms) + (prompt.head_ms if last else 0.0)
        used = weights + cache + (blocks.first_bytes if first else 0) + (blocks.last_bytes if last else 0)
        if first and last:
            used -= blocks.shared_bytes
        if tokens.new is not None and costs.prompt is not None:
            used += costs.prompt.extra_bytes
        run_ms = costs.stage_ms + _dot((costs.layer_ms, *costs.other_layer_ms), counts)
        # The time grows evenly with the length, so its mean is the time at the mean length.
        mean = self._cached_tokens(start, stop, tokens.mean)
        run_ms += costs.stage_token_ms * max(mean, default=0.0)
        kept = [share * held for share, held in zip(shares, mean, strict=True)]
        run_ms += _dot((costs.layer_token_ms, *costs.other_layer_token_ms), self._by_kind(start, stop, kept))
        run_ms += costs.head_ms if last else 0.0
        return PlacementStage(costs.worker, costs.name, start, stop, used, run_ms + costs.message_ms, prompt_ms)

    def _plan_from(self, stages: Sequence[PlacementStage], tokens: _Lengths) -> PlacementPlan:
        """Create the plan for a list of stages.

        Args:
            stages: Stages in the order of the layers.
            tokens: Lengths of the sequences.

        Returns:
            Plan with the ``device_map``.
        """
        device_map = _device_map(self.blocks, [(stage.worker, stage.stop - stage.start) for stage in stages])
        plan = PlacementPlan(device_map, sum(stage.step_ms for stage in stages), tuple(stages))
        if tokens.new is None:
            return plan
        prompt_ms = sum(stage.prompt_ms or 0.0 for stage in stages)
        return replace(plan, prompt_ms=prompt_ms, total_ms=sum(tokens.total_ms(stage) for stage in stages))

    def predict(
        self,
        split: Sequence[tuple[int | str, int]],
        *,
        max_tokens: int | None = None,
        prompt_tokens: int = 0,
        new_tokens: int | None = None,
    ) -> PlacementPlan:
        """Predict the time of a split that the caller chose.

        Args:
            split: Worker and number of layers of each stage. For example, ``[("mac", 10), ("rtx", 30)]``.
                Only the first and the last stage can be without layers.
            max_tokens: Longest sequence, including the prompt. The default is 2048 tokens, or the
                prompt and the new tokens.
            prompt_tokens: Length of the prompt.
            new_tokens: Number of new tokens. The plan then has ``prompt_ms`` and ``total_ms``.

        Returns:
            Plan for this split, with the mean time from the prompt to the longest sequence. It can need more memory than a worker has.

        Raises:
            ValueError: If the split does not have the number of layers of the model, or if the lengths
                do not match each other or the measured prompt.
        """
        tokens = self._lengths(max_tokens, prompt_tokens, new_tokens)
        total = len(self.blocks.layers)
        if not split or sum(count for _worker, count in split) != total or any(count < 0 for _worker, count in split):
            raise ValueError(f"The split must have {total} layers")
        parts: list[tuple[WorkerCosts, int]] = []
        for pos, (spec, count) in enumerate(split):
            costs = self._worker(spec)
            if count == 0 and 0 < pos < len(split) - 1:
                continue
            if parts and parts[-1][0] is costs:
                count += parts.pop()[1]
            parts.append((costs, count))
        stages: list[PlacementStage] = []
        start = 0
        for pos, (costs, count) in enumerate(parts):
            first, last = pos == 0, pos == len(parts) - 1
            stages.append(self._stage(costs, start, start + count, first=first, last=last, tokens=tokens))
            start += count
        return self._plan_from(stages, tokens)

    def plan(
        self, *, max_tokens: int | None = None, prompt_tokens: int = 0, new_tokens: int | None = None
    ) -> PlacementPlan:
        """Find the fastest split in which each stage fits into the fast memory of its worker.

        Each worker gets at most one stage. The first stage can hold only the embedding, and the
        last stage only the norm and the head.

        Args:
            max_tokens: Longest sequence, including the prompt. The default is 2048 tokens, or the
                prompt and the new tokens.
            prompt_tokens: Length of the prompt.
            new_tokens: Number of new tokens, or ``None`` to count only the decode steps.

        Returns:
            Plan with the shortest mean time from the prompt to the longest sequence, or with the
            shortest time for the prompt and all new tokens.

        Raises:
            RuntimeError: If no split fits.
            ValueError: If the lengths do not match each other or the measured prompt.
        """
        total = len(self.blocks.layers)
        tokens = self._lengths(max_tokens, prompt_tokens, new_tokens)
        # A worker also blocks the workers that share its memory.
        bits = {costs.worker: 1 << pos for pos, costs in enumerate(self.workers)}
        blocked = [bits[c.worker] | sum(bits.get(other, 0) for other in c.excludes) for c in self.workers]
        # The key is (set of blocked workers, number of placed layers). Stages that hold the head end a split.
        states: dict[tuple[int, int], tuple[float, tuple[PlacementStage, ...]]] = {(0, 0): (0.0, ())}
        best: tuple[float, tuple[PlacementStage, ...]] | None = None
        for _depth in range(len(self.workers)):
            following: dict[tuple[int, int], tuple[float, tuple[PlacementStage, ...]]] = {}
            for (used, start), (before_ms, stages) in states.items():
                for bit, costs in enumerate(self.workers):
                    if used & (1 << bit):
                        continue
                    first = not stages
                    stage = self._stage(costs, start, total, first=first, last=True, tokens=tokens)
                    sum_ms = before_ms + tokens.total_ms(stage)
                    if stage.used_bytes <= costs.capacity_bytes and (best is None or sum_ms < best[0]):
                        best = (sum_ms, (*stages, stage))
                    for stop in range(start if first else start + 1, total + 1):
                        stage = self._stage(costs, start, stop, first=first, last=False, tokens=tokens)
                        if stage.used_bytes > costs.capacity_bytes:
                            break
                        key = (used | blocked[bit], stop)
                        sum_ms = before_ms + tokens.total_ms(stage)
                        if key not in following or sum_ms < following[key][0]:
                            following[key] = (sum_ms, (*stages, stage))
            states = following
        if best is None:
            need = self.blocks.first_bytes + sum(self.blocks.layer_bytes) + self.blocks.last_bytes - self.blocks.shared_bytes
            need += self._cache_bytes(0, total, tokens.longest)
            have = ", ".join(f"{costs.name} {costs.capacity_bytes / 1e9:.1f} GB" for costs in self.workers)
            raise RuntimeError(
                f"No split fits: the weights and the cache need {need / 1e9:.1f} GB, "
                f"and the workers have this free fast memory: {have}"
            )
        return self._plan_from(best[1], tokens)


def _dot(costs: Sequence[float], counts: Sequence[float]) -> float:
    """Add the costs of the layers of all kinds.

    Args:
        costs: Cost of one layer of each kind.
        counts: Number of layers of each kind.

    Returns:
        Sum of the products.
    """
    return sum(cost * count for cost, count in zip(costs, counts, strict=True))


def _layer_shares(blocks: ModelBlocks, sizes: Sequence[int], layers: Sequence[int]) -> list[float]:
    """Compare the size of some layers with the mean size of their kind.

    The time of a layer is in proportion to this value. For example, a layer with 150 bytes counts as 1.5
    layers of 100 bytes. Layers of one kind have different sizes only if a model has very many shapes.

    Args:
        blocks: Parts of the model.
        sizes: Mean size of the layers of each kind.
        layers: Positions of the layers.

    Returns:
        Size of each layer divided by the mean size of its kind.
    """
    kinds = blocks.layer_kinds
    return [blocks.layer_bytes[idx] / max(1, sizes[kinds[idx] if kinds else 0]) for idx in layers]


def _longest_sequence(max_tokens: int | None, prompt_tokens: int, new_tokens: int | None) -> int:
    """Choose the longest sequence of a plan.

    Args:
        max_tokens: Longest sequence that the caller wants, or ``None``.
        prompt_tokens: Length of the prompt.
        new_tokens: Number of new tokens, or ``None``.

    Returns:
        Number of tokens, including the prompt.

    Raises:
        ValueError: If the prompt and the new tokens are not possible.
    """
    if new_tokens is None:
        return _MAX_TOKENS if max_tokens is None else max_tokens
    if new_tokens < 1 or prompt_tokens < 1:
        raise ValueError("A plan with new_tokens needs one or more new tokens, and one or more prompt_tokens")
    longest = prompt_tokens + new_tokens
    if max_tokens is not None and max_tokens < longest:
        raise ValueError(f"The prompt and the new tokens need {longest} tokens, but max_tokens is {max_tokens}")
    return longest if max_tokens is None else max_tokens


def _device_map(blocks: ModelBlocks, split: Sequence[tuple[int, int]]) -> dict[str, str]:
    """Write a split as a ``device_map``.

    Args:
        blocks: Parts of the model.
        split: Worker and number of layers of each stage.

    Returns:
        Target of each block.
    """
    targets = [f"{Backend.DENSOR}:worker:{worker}" for worker, _count in split]
    layer_targets = [target for target, (_worker, count) in zip(targets, split, strict=True) for _ in range(count)]
    return {
        **dict.fromkeys(blocks.first, targets[0]),
        **dict(zip(blocks.layers, layer_targets, strict=True)),
        **dict.fromkeys(blocks.last, targets[-1]),
    }


def _text_config(model: torch.nn.Module) -> Any:
    """Return the configuration of the decoder.

    Args:
        model: Model.

    Returns:
        Text part of the configuration, or ``None``.
    """
    config = getattr(model, "config", None)
    get_text_config = getattr(config, "get_text_config", None)
    return get_text_config() if callable(get_text_config) else config


def _position_limit(model: torch.nn.Module) -> int | None:
    """Return the longest sequence of a model.

    Args:
        model: Model.

    Returns:
        Number of positions, or ``None`` if the configuration does not have it.
    """
    config = _text_config(model)
    found = [getattr(config, name, None) for name in ("max_position_embeddings", "n_positions", "max_seq_len")]
    return min((int(value) for value in found if isinstance(value, int) and value > 0), default=None)


def _layer_list(model: torch.nn.Module) -> tuple[str, torch.nn.ModuleList]:
    """Find the list of decoder layers.

    This is the list with the number of layers in the configuration. If there is no such list, or
    more than one, it is the list with the most weights.

    Args:
        model: Model.

    Returns:
        Name and module of the list.

    Raises:
        ValueError: If the model has no module list with weights.
    """
    lists = [(name, module) for name, module in model.named_modules() if isinstance(module, torch.nn.ModuleList)]
    lists = [(name, module) for name, module in lists if _estimate_module_bytes(module) > 0]
    if not lists:
        raise ValueError(f"{type(model).__name__} has no list of layers that the planner can divide. {_USE_A_MAP}")
    count = getattr(_text_config(model), "num_hidden_layers", None)
    expected = [(name, module) for name, module in lists if len(module) == count]
    return max(expected or lists, key=lambda item: _estimate_module_bytes(item[1]))


def _layer_windows(model: torch.nn.Module, count: int) -> tuple[int | None, ...]:
    """Read from the configuration how many tokens the cache of each layer keeps.

    Args:
        model: Model.
        count: Number of layers.

    Returns:
        Limit of each layer, or ``None`` for a layer that keeps all tokens.
    """
    config = _text_config(model)
    types, window = getattr(config, "layer_types", None), getattr(config, "sliding_window", None)
    if types is None and window:
        return (int(window),) * count
    if not isinstance(types, (list, tuple)) or len(types) != count or not window:
        return (None,) * count
    return tuple(int(window) if kind == "sliding_attention" else None for kind in types)


def _layer_kinds(
    model: torch.nn.Module, layers: Sequence[torch.nn.Module], windows: Sequence[int | None]
) -> tuple[int, ...]:
    """Find which layers of a model are of the same kind.

    Two layers are of the same kind if they have the same modules with the same shapes of the weights, and
    the same type in the configuration. A sliding window alone makes no new kind, because such a layer runs
    the same operations with fewer tokens.

    Args:
        model: Model with the configuration.
        layers: Layers.
        windows: Most tokens that the cache of each layer keeps. Empty if no layer has a window.

    Returns:
        Kind of each layer. Kind 0 has the most layers. Empty if all layers are of one kind.
    """
    types = getattr(_text_config(model), "layer_types", None)
    if not isinstance(types, (list, tuple)) or len(types) != len(layers):
        types = ("full_attention",) * len(layers)
    windows = windows or (None,) * len(layers)

    def _keys(shapes: bool) -> list[Any]:
        """Describe each layer.

        Args:
            shapes: Whether the shapes of the weights are a part of the description.

        Returns:
            Values that are equal for layers of the same kind.
        """
        return [
            (
                kind if window is None else "full_attention",
                tuple(
                    (name, type(m).__qualname__, *((key, p.shape if shapes else None) for key, p in m._parameters.items() if p is not None))
                    for name, m in layer.named_modules()
                ),
            )
            for layer, kind, window in zip(layers, types, windows, strict=True)
        ]

    keys = _keys(shapes=True)
    if len(set(keys)) > _MAX_KINDS:
        # For example, each layer can have another width. Its time is then in proportion to its bytes.
        keys = _keys(shapes=False)
    common = [key for key, _count in Counter(keys).most_common(_MAX_KINDS)]
    if len(set(keys)) > _MAX_KINDS:
        logger.warning("The model has more than %d kinds of layers. The planner counts the rare ones as the most common kind", _MAX_KINDS)
    if len(common) == 1:
        return ()
    return tuple(common.index(key) if key in common else 0 for key in keys)


def model_blocks(
    model: torch.nn.Module, list_name: str | None = None, after: Mapping[str, bool] | None = None
) -> ModelBlocks:
    """Divide a model into the parts before the layers, the layers, and the parts after them.

    Args:
        model: Model. It can be on the ``meta`` device.
        list_name: Name of the list of layers, or ``None`` to find it.
        after: Whether a part runs after the layers. The order in the model decides for other parts.

    Returns:
        Blocks with their sizes.
    """
    if list_name is None:
        list_name, _layers = _layer_list(model)
    layers = model.get_submodule(list_name)
    assert isinstance(layers, torch.nn.ModuleList)
    first: list[tuple[str, list[torch.Tensor]]] = []
    last: list[tuple[str, list[torch.Tensor]]] = []

    def _walk(prefix: str, module: torch.nn.Module) -> None:
        """Collect the largest modules that do not contain the layer list.

        Args:
            prefix: Name of ``module`` with a dot at its end, or an empty string.
            module: Module that contains the layer list.
        """
        for name, tensor in (*module._parameters.items(), *module._buffers.items()):
            if tensor is not None:
                first.append((f"{prefix}{name}", [tensor]))
        passed = False
        for name, child in module.named_children():
            full = f"{prefix}{name}"
            if full == list_name:
                passed = True
            elif list_name.startswith(f"{full}."):
                _walk(f"{full}.", child)
                passed = True
            else:
                # A rotary embedding has no weights and is used before the first layer.
                is_last = passed and bool(list(child.parameters()))
                if after is not None:
                    is_last = after.get(full, is_last)
                (last if is_last else first).append((full, [*child.parameters(), *child.buffers()]))

    _walk("", model)

    def _sizes(parts: Sequence[tuple[str, list[torch.Tensor]]]) -> dict[int, int]:
        """Return the size of each parameter and buffer.

        Args:
            parts: Names and tensors.

        Returns:
            Bytes by the identity of the tensor.
        """
        return {id(t): int(t.numel()) * int(t.element_size()) for _name, tensors in parts for t in tensors}

    first_sizes, last_sizes = _sizes(first), _sizes(last)
    return ModelBlocks(
        first=tuple(name for name, _tensors in first),
        layers=tuple(f"{list_name}.{idx}" for idx in range(len(layers))),
        last=tuple(name for name, _tensors in last),
        first_bytes=sum(first_sizes.values()),
        layer_bytes=tuple(_estimate_module_bytes(layer) for layer in layers),
        last_bytes=sum(last_sizes.values()),
        shared_bytes=sum(size for key, size in last_sizes.items() if key in first_sizes),
        layer_windows=_layer_windows(model, len(layers)),
    )


def _cache_name(model: torch.nn.Module) -> str:
    """Return the name that a model uses for its cache.

    Args:
        model: Model.

    Returns:
        Argument of the model and field of its result.
    """
    return "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"


def _output_hook(outputs: dict[int, int | None], layers: Sequence[int]) -> Callable[[torch.nn.Module, Any, Any], None]:
    """Create a hook that finds what a layer returns.

    Args:
        outputs: Number of values by layer, which the hook fills. ``None`` is for only a tensor.
        layers: Positions of the layers that return the same as the layer with this hook.

    Returns:
        Forward hook.
    """

    def _hook(_module: torch.nn.Module, _args: Any, output: Any) -> None:
        """Remember how many values the layer returns.

        Args:
            _module: Layer.
            _args: Unused.
            output: Result of the layer.
        """
        outputs.update(dict.fromkeys(layers, len(output) if isinstance(output, (tuple, list)) else None))

    return _hook


def _run_order(
    model: torch.nn.Module, blocks: ModelBlocks
) -> tuple[dict[str, bool], tuple[int | None, ...] | None, dict[int, int | None]]:
    """Find which parts of a model run after its layers, the windows of its cache, and what a layer returns.

    A model can define its last norm before the layers. This runs a prompt on the ``meta`` device,
    which calculates nothing.

    Args:
        model: Model without weights. Its buffers can move to the ``meta`` device.
        blocks: Parts of ``model`` in the order in which it defines them.

    Returns:
        Whether a part runs after the layers, the window of each layer, and the number of values that a
        layer returns, which is ``None`` for only a tensor. Parts and layers that did not run are not in the
        first and in the last value. The second value is ``None`` if the cache has no entry for each layer.
    """
    modules = dict(model.named_modules())
    after: dict[str, bool] = {}
    outputs: dict[int, int | None] = {}
    layers_done = False

    def _layer_hook(_module: torch.nn.Module, _args: Any) -> None:
        """Remember that the layers started.

        Args:
            _module: Layer.
            _args: Unused.
        """
        nonlocal layers_done
        layers_done = True

    def _part_hook(name: str) -> Any:
        """Create the hook of one part.

        Args:
            name: Name of the part.

        Returns:
            Hook that records the first call.
        """

        def _hook(_module: torch.nn.Module, _args: Any) -> None:
            """Remember whether the layers ran before this part.

            Args:
                _module: Part of the model.
                _args: Unused.
            """
            after.setdefault(name, layers_done)

        return _hook

    handles = [modules[blocks.layers[-1]].register_forward_pre_hook(_layer_hook)]
    handles += [modules[name].register_forward_hook(_output_hook(outputs, (idx,))) for idx, name in enumerate(blocks.layers)]
    handles += [modules[n].register_forward_pre_hook(_part_hook(n)) for n in (*blocks.first, *blocks.last) if n in modules]
    buffers = [(m, name, b) for m in model.modules() for name, b in m._buffers.items() if b is not None]
    error: Exception | None = None
    try:
        # Most models calculate with their buffers, which must be on the same device. Some read a value from a buffer.
        for device in (Backend.META, None):
            for module, name, buffer in buffers:
                module._buffers[name] = buffer if device is None else buffer.to(device)
            after.clear()
            layers_done = False
            try:
                with torch.no_grad():
                    out = model(input_ids=torch.zeros((1, 2), dtype=torch.int64, device=Backend.META), use_cache=True)
                entries = getattr(getattr(out, _cache_name(model), None), "layers", None) or ()
                windows = tuple(getattr(entry, "sliding_window", None) for entry in entries)
                return after, windows if len(windows) == len(blocks.layers) else None, outputs
            except Exception as exc:  # noqa: BLE001 - a model can need real values
                error = error or exc
        logger.warning(
            "The planner uses the order in which the model defines its parts, because it cannot run it: %s", error
        )
    finally:
        for handle in handles:
            handle.remove()
    return after, None, outputs


def _free_physical_memory(info: Mapping[str, Any]) -> int | None:
    """Return the free bytes of the memory that holds the fast tier of a worker.

    Args:
        info: Entry of ``densor.cluster_info()``.

    Returns:
        Free bytes without the reserve, or ``None`` if the worker does not report them.
    """
    if info.get("backend") == Backend.CUDA:
        total = int(info.get("total_vram", 0))
        # Other programs can use the same GPU. The allocator of the worker can use its own free blocks again.
        unused = int(info.get("torch_reserved", 0)) - int(info.get("torch_allocated", 0))
        free = total - int(info.get("used_vram", 0)) + max(0, unused) - DEFAULT_CUDA_VRAM_RESERVE
    else:
        # The GPU of a Mac and a CPU worker share the memory with all other programs.
        total = int(info.get("host_ram_total", 0))
        free = total - int(info.get("host_ram_used", 0))
    return max(0, free) if total > 0 else None


def free_fast_memory(info: Mapping[str, Any]) -> int:
    """Return the bytes that a worker can use for a model without moving data to slower memory.

    Args:
        info: Entry of ``densor.cluster_info()``.

    Returns:
        Free bytes.
    """
    budget = info.get("vram_budget")
    limit = int(info.get("tier0_total", 0)) if budget is None else int(budget)
    free = limit - int(info.get("tier0_shard_bytes", 0))
    physical = _free_physical_memory(info)
    return max(0, free if physical is None else min(free, physical))


@dataclass(frozen=True)
class _Candidate:
    """Worker that a plan can use."""

    worker: int
    name: str
    capacity_bytes: int
    memory_id: str | None = None
    memory_bytes: int = 0
    has_limit: bool = False


def _candidates(max_memory: Mapping[Any, Any] | None) -> list[_Candidate]:
    """List the workers that a plan can use.

    Args:
        max_memory: Optional limit for each worker. Workers that are not in it are not used.

    Returns:
        Workers with their free bytes.

    Raises:
        ValueError: If ``max_memory`` names a target that is not a worker.
    """
    cluster = RUNTIME._get_cluster()
    names = [str(worker.name) for worker in cluster.workers]
    limits: dict[int, int | None] = {} if max_memory is not None else dict.fromkeys(range(len(names)))
    for key, value in (max_memory or {}).items():
        # The default name of a worker is "host:port".
        is_target = isinstance(key, str) and ":" in key and key not in names
        spec = parse_device_target(key).worker_spec if is_target else key
        if spec is None:
            raise ValueError(f"max_memory entry {key!r} is not a densor worker")
        limits[resolve_worker_index(spec, cluster)] = None if value is None else _parse_memory_budget_bytes(value)
    found: list[_Candidate] = []
    for idx, info in enumerate(RUNTIME.cluster_info()):
        if idx not in limits:
            continue
        capacity, limit = free_fast_memory(info), limits[idx]
        if limit is not None:
            if limit > capacity:
                logger.warning("max_memory of %s is more than its %.1f GB of free fast memory", names[idx], capacity / 1e9)
            capacity = min(capacity, limit)
        has_limit = limit is not None or bool(info.get("explicit_vram_budget"))
        physical = _free_physical_memory(info)
        memory = capacity if physical is None else physical
        found.append(_Candidate(idx, names[idx], capacity, info.get("memory_id"), memory, has_limit))
    return found


def _excluded_workers(candidate: _Candidate, candidates: Sequence[_Candidate]) -> tuple[int, ...]:
    """Find the workers that count the same free memory as another one.

    Workers with limits from the user can work together when the memory has space for all these limits.

    Args:
        candidate: Worker.
        candidates: All workers.

    Returns:
        Workers that a plan cannot use together with ``candidate``.
    """
    if candidate.memory_id is None:
        return ()
    same = [c for c in candidates if c.memory_id == candidate.memory_id]
    limited = [c for c in same if c.has_limit]
    if candidate.has_limit and sum(c.capacity_bytes for c in limited) <= min(c.memory_bytes for c in limited):
        same = [c for c in same if not c.has_limit]
    return tuple(c.worker for c in same if c.worker != candidate.worker)


def _probe_lengths(
    candidates: Sequence[_Candidate], blocks: ModelBlocks, layer_bytes: int, *, prompt: bool = False
) -> dict[int, tuple[int, int]]:
    """Choose the number of layers of the short and the long stage of each worker.

    Args:
        candidates: Workers.
        blocks: Parts of the model.
        layer_bytes: Size of one layer.
        prompt: Keep the space of one layer free for a prompt, if a worker has space for three layers.

    Returns:
        Short and long stage by worker. Workers without space for two layers are not in it.
    """
    # In a chain, a stage holds the embedding or the head. A single worker holds both.
    chain = max(blocks.first_bytes, blocks.last_bytes)
    single = blocks.first_bytes + blocks.last_bytes - blocks.shared_bytes
    lengths: dict[int, tuple[int, int]] = {}
    for other_bytes in (chain, single):
        fits = {c.worker: (c.capacity_bytes - other_bytes) // max(1, layer_bytes) for c in candidates}
        if prompt:
            fits = {w: n - 1 if n >= 3 else n for w, n in fits.items()}
        lengths = {w: (min(_SHORT_STAGE, n - 1), min(_LONG_STAGE, n)) for w, n in fits.items() if n >= 2}
        if len(lengths) != 1:
            break
        candidates = [c for c in candidates if c.worker in lengths]
    return lengths


@dataclass(frozen=True)
class _ProbeStage:
    """Stage of a test model.

    ``layers`` has the positions of the layers that run. ``counts`` has the number of these layers of each
    kind, as in :class:`StageSample`.
    """

    worker: int
    layers: tuple[int, ...]
    counts: tuple[float, ...] = ()


def _probe_orders(lengths: Mapping[int, tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """Choose short test models that separate the costs of each worker.

    Each worker has a stage with few and with many layers, and with and without the head.

    Args:
        lengths: Number of layers of the short and the long stage by worker.

    Returns:
        One list of ``(worker, layers)`` for each test model.
    """
    workers = list(lengths)
    count = len(workers)
    if count == 1:
        return [[(workers[0], layers)] for layers in lengths[workers[0]]]
    if count == 2:
        one, two = workers
        (one_short, one_long), (two_short, two_long) = lengths[one], lengths[two]
        return [[(one, one_short), (two, two_long)], [(two, two_short), (one, one_long)], [(one, one_long), (two, two_short)]]
    # Each worker is last in one turn. In its other turns it needs both lengths, so three workers need one more.
    turns = count + 1 if count == 3 else count
    orders: list[list[tuple[int, int]]] = []
    for turn in range(turns):
        shift = turn % count
        orders.append([(worker, lengths[worker][turn % 2]) for worker in (*workers[shift:], *workers[:shift])])
    return orders


def _probe_pools(blocks: ModelBlocks, workers: int) -> list[list[int]]:
    """Choose which layers of each kind can run in the test models.

    Args:
        blocks: Parts of the model.
        workers: Number of workers.

    Returns:
        Positions of the layers of each kind, without the layers with a sliding window if there are
        enough other ones.
    """
    count = len(blocks.layers)
    kinds = blocks.layer_kinds or (0,) * count
    windows = blocks.layer_windows or (None,) * count
    pools: list[list[int]] = []
    for kind in range(max(kinds) + 1):
        same = [idx for idx in range(count) if kinds[idx] == kind]
        full = [idx for idx in same if windows[idx] is None]
        pools.append(full if len(full) >= 2 * workers else same)
    return pools


def _probe_models(pools: Sequence[Sequence[int]], lengths: Sequence[Mapping[int, tuple[int, int]]]) -> list[list[_ProbeStage]]:
    """Choose the layers of the short test models.

    The layers of a stage come after the layers of the stage before, as in the model. The first test models
    use only the most common kind. They give the costs of a stage, of such a layer, and of the head. Each
    other kind needs one more test model, in which each stage has only layers of this kind. If the model
    has fewer such layers than workers, each worker gets them in its own test model.

    *Example:* a model has 3 dense layers and then 58 layers with experts. Two workers need the three
    test models with layers 3 to 10, and one with layer 0 on the first worker and layer 1 on the second one.

    Args:
        pools: Positions of the layers of each kind.
        lengths: Number of layers of the short and the long stage by worker, for each kind.

    Returns:
        Stages of each test model.
    """
    workers = list(lengths[0])
    every = sorted(itertools.chain(*pools))
    models: list[list[_ProbeStage]] = []
    for kind, pool in enumerate(pools):
        share = len(pool) // len(workers)
        if share:
            orders = [[(worker, min(long, share)) for worker, (_short, long) in lengths[kind].items()]]
            if kind == 0:
                # A model with few layers has shorter stages. A chain of two workers has only one long stage.
                short_most = min(_SHORT_STAGE, max(1, len(pool) // 4))
                long_most = len(pool) - short_most if len(workers) == 2 else share
                short_most = min(short_most, max(1, long_most - 1))
                orders = _probe_orders({w: (min(short, short_most), min(long, long_most)) for w, (short, long) in lengths[0].items()})
            for order in orders:
                following = iter(pool)
                models.append([_ProbeStage(worker, tuple(itertools.islice(following, count))) for worker, count in order])
            continue
        for pos, worker in enumerate(workers):
            layers = pool[: lengths[kind][worker][1]]
            model = [_ProbeStage(worker, tuple(layers))]
            if len(workers) > 1:
                # A worker that waits for another one is slower, so a second worker runs in this test too.
                partner = workers[(pos + 1) % len(workers)]
                most = min(by_worker[partner][0] for by_worker in lengths)
                if after := [idx for idx in every if idx > layers[-1]][:most]:
                    model.append(_ProbeStage(partner, tuple(after)))
                elif before := [idx for idx in every if idx < layers[0]][-most:]:
                    model.insert(0, _ProbeStage(partner, tuple(before)))
            models.append(model)
    return models


def _sample_row(sample: StageSample | PromptSample) -> list[float]:
    """Write which costs are in a measured stage.

    Args:
        sample: Stage.

    Returns:
        One for the stage, the number of layers of kind 0, one for the head, and the number of layers of
        the kinds 1, 2, and so on.
    """
    return [1.0, float(sample.layers), float(sample.head), *map(float, sample.other_layers)]


def _kind_count(row: Sequence[float], kind: int) -> float:
    """Read the number of layers of one kind.

    Args:
        row: Result of :func:`_sample_row`.
        kind: Kind of layer.

    Returns:
        Number of layers.
    """
    return row[1] if kind == 0 else row[2 + kind]


def solve_worker_costs(costs: WorkerCosts, samples: Sequence[StageSample], cache_step_bytes: int) -> WorkerCosts:
    """Calculate the costs of one worker from its measured stages.

    The additional time for a longer cache belongs to the layers, if the samples cannot divide it between
    the layers and the stage. For example, all samples with a long cache have two attention layers.

    Args:
        costs: Worker with its name and its free memory.
        samples: Stages of this worker.
        cache_step_bytes: Memory of the temporary tensors for each token, when the samples have only
            one cache length.

    Returns:
        Worker with its costs.
    """
    lengths = sorted({s.tokens for s in samples})
    both = len(lengths) > 1
    kinds = 1 + max(len(s.other_layers) for s in samples)
    rows = [_sample_row(s) for s in samples]
    # The cache of some layers does not grow. Then their samples have only one length.
    growing = [k for k in range(kinds) if len({s.tokens for s, row in zip(samples, rows, strict=True) if _kind_count(row, k)}) > 1]
    parts = [s.tokens / lengths[-1] if both else 0.0 for s in samples]
    table = torch.tensor(
        [[*row, *(_kind_count(row, k) * part for k in growing)] for row, part in zip(rows, parts, strict=True)], dtype=torch.float64
    )
    with_stage = torch.cat([table, torch.tensor(parts, dtype=torch.float64).unsqueeze(1)], dim=1)
    ranks = [int(torch.linalg.matrix_rank(t, rtol=_RANK_TOLERANCE)) for t in (table, with_stage)]
    if ranks[1] > ranks[0]:
        table = with_stage
    times = torch.tensor([[s.run_ms] for s in samples], dtype=torch.float64)
    solution = torch.linalg.lstsq(table, times, driver="gelsd").solution
    stage_ms, layer_ms, head_ms, *more = (float(v) for v in solution.flatten().clamp(min=0.0))
    others, growth = more[: kinds - 1], more[kinds - 1 :]
    token_ms = [0.0] * kinds
    for kind, value in zip(growing, growth, strict=False):
        token_ms[kind] = value / lengths[-1]
    short = max(s.step_bytes for s in samples if s.tokens == lengths[0])
    long = max(s.step_bytes for s in samples if s.tokens == lengths[-1])
    token_bytes = max(0.0, (long - short) / (lengths[-1] - lengths[0])) if both else float(cache_step_bytes)
    return replace(
        costs,
        stage_ms=stage_ms,
        layer_ms=layer_ms,
        head_ms=head_ms,
        message_ms=statistics.median(s.message_ms for s in samples),
        stage_token_ms=growth[-1] / lengths[-1] if len(growth) > len(growing) else 0.0,
        layer_token_ms=token_ms[0],
        # The kinds can have different lengths, so each sample counts.
        step_bytes=max(0, *(math.ceil(s.step_bytes - token_bytes * s.tokens) for s in samples)),
        step_token_bytes=token_bytes,
        other_layer_ms=tuple(others),
        other_layer_token_ms=tuple(token_ms[1:]),
    )


def solve_prompt_costs(samples: Sequence[PromptSample]) -> PromptCosts:
    """Calculate the costs of a prompt on one worker from its measured stages.

    Args:
        samples: Stages of this worker, all with the same length of the prompt.

    Returns:
        Costs that are zero or more, with the smallest squared error.
    """
    rows = torch.tensor([_sample_row(s) for s in samples], dtype=torch.float64)
    times = torch.tensor([[s.run_ms] for s in samples], dtype=torch.float64)
    columns = int(rows.shape[1])
    best = [0.0] * columns
    best_error = math.inf
    # A long first run can give a negative cost. Then the best solution is without this cost.
    for used in (c for size in range(columns, 0, -1) for c in itertools.combinations(range(columns), size)):
        part = rows[:, list(used)]
        solution = torch.linalg.lstsq(part, times, driver="gelsd").solution
        error = float((part @ solution - times).square().sum())
        if float(solution.min()) >= -1e-6 and error < best_error - 1e-6:
            best_error = error
            best = [0.0] * columns
            for column, value in zip(used, solution.flatten().tolist(), strict=True):
                best[column] = max(0.0, value)
    messages = [s.message_ms for s in samples if s.message_ms is not None]
    message_ms = statistics.median(messages) if messages else 0.0
    step_bytes, extra_bytes = max(s.step_bytes for s in samples), max(s.extra_bytes for s in samples)
    return PromptCosts(best[0], best[1], best[2], message_ms, step_bytes, extra_bytes, tuple(best[3:]))


def _copy_without_weights(model: torch.nn.Module) -> torch.nn.Module:
    """Copy the structure of a model, with parameters on the ``meta`` device.

    Args:
        model: Model with or without weights.

    Returns:
        New model. Tied parameters stay tied.
    """
    memo: dict[int, Any] = {}
    for param in model.parameters():
        empty = torch.empty(tuple(param.shape), dtype=param.dtype, device=Backend.META)
        memo[id(param)] = torch.nn.Parameter(empty, requires_grad=False)
    for buffer in model.buffers():
        memo[id(buffer)] = buffer if buffer.device.type == Backend.META else buffer.detach().cpu()
    store = getattr(model, _OFFLOAD_STORE_ATTR, None)
    if store is not None:
        # The store has open files and a lock. The copy does not read weights.
        memo[id(store)] = store
    new = copy.deepcopy(model, memo)
    _clear_existing_device_hooks(new)
    for name in (_OFFLOAD_STORE_ATTR, "hf_device_map"):
        new.__dict__.pop(name, None)
    return new.eval()


def _meta_model(model: Any, dtype: torch.dtype | None) -> torch.nn.Module:
    """Create the structure of a model without weights.

    Args:
        model: Model, ``transformers`` configuration, or name of a checkpoint.
        dtype: Type of the weights, or ``None`` for the type in the configuration.

    Returns:
        Model with parameters on the ``meta`` device.

    Raises:
        ValueError: If the checkpoint is quantized, or if ``dtype`` is given for a model.
    """
    if isinstance(model, torch.nn.Module):
        if dtype is not None:
            raise ValueError("dtype is for a configuration or the name of a checkpoint. A model has its own types")
        return _copy_without_weights(model)
    transformers = importlib.import_module("transformers")
    config = transformers.AutoConfig.from_pretrained(model) if isinstance(model, str) else model
    if resolve_dequantizer(config, {}) is None and resolve_quant_spec(config, {}) is not None:
        raise ValueError("The planner cannot size a quantized checkpoint from its name or configuration. Use a device_map")
    get_text_config = getattr(config, "get_text_config", None)
    parts = (config, get_text_config()) if callable(get_text_config) else (config,)
    dtype = dtype or next((d for part in parts if (d := getattr(part, "dtype", None))), torch.bfloat16)
    error: ValueError | None = None
    # A model for text and images has its own class, and the sizes of its decoder are in a part of the configuration.
    for name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        try:
            with torch.device(Backend.META):
                return getattr(transformers, name).from_config(copy.deepcopy(config), dtype=dtype).eval()
        except ValueError as exc:
            error = error or exc
    assert error is not None
    raise error


def _skip_layer(outputs: Mapping[int, int | None], idx: int) -> Callable[..., Any]:
    """Create the forward pass of a layer that does nothing.

    Args:
        outputs: Number of values that each layer returns, or ``None`` if it returns only a tensor. It can
            get the value of this layer before this layer runs.
        idx: Position of the layer.

    Returns:
        Function that returns its first argument, and ``None`` for the other values.
    """

    def _forward(*args: Any, **kwargs: Any) -> Any:
        """Return the hidden states without a change.

        Args:
            args: Arguments of the layer.
            kwargs: Named arguments of the layer.

        Returns:
            Hidden states in the form that the model expects.
        """
        hidden = args[0] if args else kwargs["hidden_states"]
        parts = outputs[idx]
        return hidden if parts is None else (hidden, *(None,) * (parts - 1))

    return _forward


def _test_model(
    model: torch.nn.Module, list_name: str, run: Collection[int], outputs: Mapping[int, int | None]
) -> torch.nn.Module:
    """Create a short model, in which only some layers of a model run.

    The other layers stay in the list without weights, and give their input to the next layer. So each
    layer keeps its position, and the configuration and the cache stay valid for all kinds of layers.

    Args:
        model: Model without weights.
        list_name: Name of the list of layers.
        run: Positions of the layers that run.
        outputs: Number of values that each layer returns, or ``None`` for only a tensor.

    Returns:
        New model without weights.
    """
    new = _copy_without_weights(model)
    layers = new.get_submodule(list_name)
    assert isinstance(layers, torch.nn.ModuleList)
    # Layers can share a module.
    used = {id(module) for idx in run for module in layers[idx].modules()}
    for idx, layer in enumerate(layers):
        if idx in run:
            continue
        for module in layer.modules():
            if id(module) not in used:
                module._parameters.update(dict.fromkeys(module._parameters))
                module._buffers.update(dict.fromkeys(module._buffers))
        layer.forward = _skip_layer(outputs, idx)
    return new


def _fill_weights(model: torch.nn.Module, device_map: Mapping[str, str]) -> None:
    """Create random weights on the workers and place the buffers.

    Args:
        model: Model without weights.
        device_map: Target of each block.
    """
    cluster = RUNTIME._get_cluster()
    memo: dict[tuple[int, int], torch.nn.Parameter] = {}
    cpu = torch.device(Backend.CPU)
    inits: dict[str, Any] = {}
    for prefix, module in model.named_modules():
        # Each part of a model can have its own function, which uses the configuration of this part.
        init_module = getattr(module, "_init_weights", None) or inits.get(prefix.rpartition(".")[0])
        inits[prefix] = init_module
        for name, param in list(module._parameters.items()):
            if param is None:
                continue
            target = resolve_key_target(f"{prefix}.{name}" if prefix else name, device_map)
            worker = resolve_worker_index(target.worker_spec if target.worker_spec is not None else 0, cluster)
            key = (id(param), worker)
            if key not in memo:
                shape = tuple(int(d) for d in param.shape)
                shards = RUNTIME._plan_shards(shape, worker_idx=worker)
                weight = RUNTIME._wrap_shards(shape, param.dtype, shards, placement=f"Worker({cluster.workers[worker].name})")
                RUNTIME._alloc_shards(RUNTIME._get_entry(weight).storage_id, shape, dtype_to_name(param.dtype), shards)
                if param.dtype in FP8_DTYPES:
                    with RUNTIME.whole_tensors(worker):
                        weight.copy_(torch.empty(shape, dtype=torch.float32, device=Backend.DENSOR).normal_(0.0, 0.02))
                elif param.dtype.is_floating_point:
                    weight.normal_(0.0, 0.02)
                else:
                    weight.zero_()
                memo[key] = torch.nn.Parameter(weight, requires_grad=False)
            module._parameters[name] = memo[key]
        for name, buffer in list(module._buffers.items()):
            if buffer is None or buffer.device.type != Backend.META or _recompute_rope_inv_freq(module, name, cpu, cpu):
                continue
            module._buffers[name] = torch.zeros(tuple(buffer.shape), dtype=buffer.dtype)
            if callable(init_module):
                # This copy has the same buffers, and its parameters have no data.
                shell = copy.copy(module)
                shell._parameters = {
                    key: None if p is None else torch.nn.Parameter(torch.empty(p.shape, device=Backend.META), requires_grad=False)
                    for key, p in module._parameters.items()
                }
                init_module(shell)
    apply_heterogeneous_dispatch(model, device_map)


def _find_outputs(
    model: torch.nn.Module, list_name: str, kinds: Sequence[int], outputs: dict[int, int | None], worker: int
) -> None:
    """Find what each layer returns with a run on a worker, for a model that cannot run on the ``meta`` device.

    The first layer of each class and kind runs. The other layers come after it, and return the same as it.

    Args:
        model: Model without weights.
        list_name: Name of the list of layers.
        kinds: Kind of each layer.
        outputs: Number of values that each layer returns. This function fills it.
        worker: Worker index.
    """
    layers = model.get_submodule(list_name)
    assert isinstance(layers, torch.nn.ModuleList)
    same: dict[tuple[type, int], list[int]] = {}
    for idx, (layer, kind) in enumerate(zip(layers, kinds, strict=True)):
        same.setdefault((type(layer), kind), []).append(idx)
    test = _test_model(model, list_name, {found[0] for found in same.values()}, outputs)
    layers = test.get_submodule(list_name)
    assert isinstance(layers, torch.nn.ModuleList)
    for found in same.values():
        layers[found[0]].register_forward_hook(_output_hook(outputs, found))
    _fill_weights(test, {"": f"{Backend.DENSOR}:worker:{worker}"})
    with torch.no_grad(), RUNTIME.whole_tensors(worker):
        test(input_ids=torch.tensor([[0, 1]]), use_cache=True)
    del layers, layer, test
    gc.collect()


def _new_cache(model: torch.nn.Module) -> Any:
    """Create a cache for a model that does not return one.

    Args:
        model: Model of ``transformers``.

    Returns:
        Empty cache with an entry for each layer.

    Raises:
        RuntimeError: If the cache cannot be created.
    """
    try:
        return importlib.import_module("transformers").DynamicCache(config=_text_config(model))
    except Exception as exc:
        raise RuntimeError(f"the model returns no {_cache_name(model)}") from exc


def _cache_entries(cache: Any, run: Collection[int]) -> dict[int, Any]:
    """Return the entries of a cache that have keys and values.

    Args:
        cache: Cache of a model.
        run: Positions of the layers that ran.

    Returns:
        Entry of each layer that keeps tokens. The states of other layers do not grow.
    """
    layers = getattr(cache, "layers", None) or []
    found = {idx: layers[idx] for idx in sorted(run) if idx < len(layers)}
    return {i: e for i, e in found.items() if all(isinstance(getattr(e, n, None), torch.Tensor) and getattr(e, n).ndim > 1 for n in ("keys", "values"))}


def _share_entries(cache: Any, run: Collection[int]) -> None:
    """Give the layers that do not run the cache entries of layers that run.

    A model reads the length of the sequence from one entry, for example from the first one.

    Args:
        cache: Cache of a model after the prompt.
        run: Positions of the layers that ran.
    """
    layers = getattr(cache, "layers", None)
    if not isinstance(layers, list):
        return
    ran = [idx for idx in sorted(run) if idx < len(layers)]
    keep_tokens = list(_cache_entries(cache, run))
    for idx in set(range(len(layers))) - set(ran):
        same = [other for other in ran if type(layers[other]) is type(layers[idx])] or keep_tokens
        if same:
            layers[idx] = layers[min(same, key=lambda other: abs(other - idx))]


def _lengthen_cache(cache: Any, copies: int, run: Collection[int]) -> bool:
    """Add copies of the prompt to a cache, which is faster than a long prompt.

    Args:
        cache: Cache of a model, with the ``update`` method of ``transformers``.
        copies: Number of copies to add.
        run: Positions of the layers that ran.

    Returns:
        Whether the cache is longer now.
    """
    entries = _cache_entries(cache, run)
    if not callable(getattr(cache, "update", None)) or not entries or any(e.keys.ndim != 4 or e.values.ndim != 4 for e in entries.values()):
        return False
    for idx, entry in entries.items():
        # The result of cat stays on the worker of its inputs.
        cache.update(torch.cat([entry.keys] * copies, dim=2), torch.cat([entry.values] * copies, dim=2), idx)
    return True


def _time_stages(
    model: torch.nn.Module,
    split: Sequence[_ProbeStage],
    batch_size: int,
    vocab_size: int,
    max_tokens: int,
    spare_layer_bytes: int,
    prompt_tokens: int,
) -> tuple[list[StageSample], dict[int, int]]:
    """Decode some tokens with a short and with a long cache, and measure each stage.

    Args:
        model: Test model with weights.
        split: Stages.
        batch_size: Number of sequences.
        vocab_size: Number of token IDs.
        max_tokens: Longest cache that the model allows.
        spare_layer_bytes: Free memory for each layer. The long cache is shorter if it does not fit.
        prompt_tokens: Length of the prompt.

    Returns:
        Samples, and the cache bytes of each layer for one token of one sequence. Layers with a state that
        does not grow are not in it.

    Raises:
        RuntimeError: If replay does not support the model.
    """
    generator = torch.Generator().manual_seed(0)

    def _tokens(count: int) -> torch.Tensor:
        """Choose random tokens. A constant token would look like a fixed value to the replay.

        Args:
            count: Number of tokens of each sequence.

        Returns:
            Token IDs.
        """
        return torch.randint(0, vocab_size, (batch_size, count), generator=generator)

    cache_name = _cache_name(model)
    run = [idx for stage in split for idx in stage.layers]
    samples: list[StageSample] = []
    cache_bytes: dict[int, int] = {}
    copies = 0
    while True:
        with torch.no_grad(), RUNTIME.whole_tensors(split[0].worker):
            prompt = _tokens(prompt_tokens)
            cache = getattr(model(input_ids=prompt, use_cache=True), cache_name, None)
            if cache is None:
                cache = _new_cache(model)
                model(input_ids=prompt, use_cache=True, **{cache_name: cache})
            if copies and not _lengthen_cache(cache, copies, run):
                logger.info("The planner measures only a short sequence, because it cannot make this cache longer")
                return samples, cache_bytes
            entries = _cache_entries(cache, run)
            # A layer with a sliding window keeps fewer tokens than it got.
            length = max((int(e.keys.shape[-2]) for e in entries.values()), default=prompt_tokens * (1 + copies))
            if not copies:
                for idx, entry in entries.items():
                    used = sum(int(t.numel()) * int(t.element_size()) for t in (entry.keys, entry.values))
                    cache_bytes[idx] = used // (int(entry.keys.shape[-2]) * batch_size)
            _share_entries(cache, run)
            samples.extend(_time_steps(model, cache_name, cache, split, _tokens, length))
        # A step needs space for the cache, for its old tensors, and for other temporary tensors.
        most = max(cache_bytes.values(), default=0)
        fits = spare_layer_bytes // max(1, 4 * most * batch_size)
        if copies or not most or min(max_tokens, fits) < 4 * _PROMPT_TOKENS:
            return samples, cache_bytes
        copies = int(min(max_tokens, fits, _MAX_CACHE_TOKENS)) // prompt_tokens - 1


def _time_steps(
    model: torch.nn.Module,
    cache_name: str,
    cache: Any,
    split: Sequence[_ProbeStage],
    tokens: Callable[[int], torch.Tensor],
    length: int,
) -> list[StageSample]:
    """Decode some tokens with replay and measure each stage.

    Args:
        model: Test model with weights.
        cache_name: Argument of the model for the cache.
        cache: Cache of all layers. It cannot be used after this.
        split: Stages.
        tokens: Function that chooses the tokens of a step.
        length: Number of tokens in the cache.

    Returns:
        One sample for each stage.

    Raises:
        RuntimeError: If replay does not support the model.
    """

    def _step(token: torch.Tensor) -> torch.Tensor:
        """Decode one token.

        Args:
            token: Token IDs.

        Returns:
            Next token of each sequence.
        """
        result = model(input_ids=token, use_cache=True, **{cache_name: cache})
        return result.logits[:, -1].argmax(dim=-1).cpu()

    times: list[tuple[list[tuple[int, float]], list[tuple[int, float]]]] = []
    recorded = 0
    with StepReplay(_step, max_record=_MAX_RECORDED_STEPS, max_steps=1024) as step:
        while recorded < _MAX_RECORDED_STEPS and not step.replaying:
            step(tokens(1))
            recorded += 1
        if not step.replaying:
            raise RuntimeError(f"The decode step cannot be measured, because replay does not support it: {step.reason}")
        for turn in range(_WARM_STEPS + _TIMED_STEPS):
            step(tokens(1))
            if turn >= _WARM_STEPS:
                times.append((step.segment_ms, step.message_ms))
        step.track_memory = True
        step(tokens(1))
        step_bytes = step.segment_bytes

    samples: list[StageSample] = []
    for pos, stage in enumerate(split):
        worker = stage.worker
        run_ms = statistics.median(sum(ms for w, ms in segments if w == worker) for segments, _messages in times)
        message_ms = statistics.median(sum(ms for w, ms in messages if w == worker) for _segments, messages in times)
        used = max((size for w, size in step_bytes if w == worker), default=0)
        last = pos == len(split) - 1
        samples.append(StageSample(worker, stage.counts[0], last, run_ms, message_ms, length, used, stage.counts[1:]))
    return samples


def _memory_peaks(workers: Sequence[int]) -> dict[int, dict[str, int]]:
    """Wait for all work, and start a new measurement of the largest memory use.

    Args:
        workers: Indices of the workers.

    Returns:
        Bytes now and the most bytes since the last call, by worker. The ``tier0`` values are the
        tensors, and the ``device`` values are the memory that the device needs for them. A worker with
        an older version reports nothing.
    """
    RUNTIME.synchronize()
    cluster = RUNTIME._get_cluster()
    names = ("tier0_bytes", "tier0_peak_bytes", "device_bytes", "device_peak_bytes")
    found: dict[int, dict[str, int]] = {}
    for worker in workers:
        resp, _payload = cluster.workers[worker].call({"cmd": RpcCommand.SYNC, "reset_peak": True})
        tier0, tier0_peak = (int(resp.get(name, 0)) for name in names[:2])
        # Only CUDA reports the memory of the device.
        found[worker] = {
            "tier0": tier0,
            "device": int(resp.get(names[2], tier0)),
            "peak": max(tier0_peak, int(resp.get(names[3], 0))),
        }
    return found


def _time_prompt(
    model: torch.nn.Module,
    list_name: str,
    split: Sequence[_ProbeStage],
    input_ids: torch.Tensor,
    cache_bytes: Sequence[int],
) -> list[PromptSample]:
    """Run one prompt and measure each stage.

    The prompt runs one time, because the first run of a new length is slower on some devices, and a
    real prompt also has a new length. So ``input_ids`` must have a length that did not run before.

    Args:
        model: Test model with weights. It must have run before.
        list_name: Name of the list of layers.
        split: Stages.
        input_ids: Token IDs of the prompt.
        cache_bytes: Size of the cache of each stage after the prompt.

    Returns:
        One sample for each stage.
    """
    layers = model.get_submodule(list_name)
    assert isinstance(layers, torch.nn.ModuleList)
    marks: list[float] = []
    cluster = RUNTIME._get_cluster()

    def _mark(worker: int) -> None:
        """Wait for the work of one worker and read the clock. Other workers can be slow or busy.

        Args:
            worker: Worker index.
        """
        cluster.workers[worker].call({"cmd": RpcCommand.SYNC})
        marks.append(time.perf_counter())

    def _receive(source: int, worker: int) -> Callable[[torch.nn.Module, tuple[Any, ...]], None]:
        """Create a hook that moves the input of a stage and reads the clock before and after.

        Args:
            source: Worker of the stage before.
            worker: Worker of the stage.

        Returns:
            Forward pre-hook.
        """

        def _hook(_module: torch.nn.Module, args: tuple[Any, ...]) -> None:
            """Move the input. The operations of the stage then use this replica.

            Args:
                _module: First layer of the stage.
                args: Positional arguments of the layer.
            """
            _mark(source)
            if args and isinstance(args[0], torch.Tensor) and args[0].device.type == Backend.DENSOR:
                RUNTIME._tensor_on_worker(args[0], worker)
            _mark(worker)

        return _hook

    handles: list[torch.utils.hooks.RemovableHandle] = []
    for before_stage, stage in itertools.pairwise(split):
        layer = layers[stage.layers[0]]
        handles.append(layer.register_forward_pre_hook(_receive(before_stage.worker, stage.worker)))
    keep = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}
    workers = [stage.worker for stage in split]
    try:
        before = _memory_peaks(workers)
        # The time of an empty SYNC is not a part of a stage or of a message.
        sync_ms: dict[int, float] = {}
        for worker in workers:
            _mark(worker)
            for _ in range(_EMPTY_SYNCS):
                _mark(worker)
            sync_ms[worker] = min(b - a for a, b in zip(marks, marks[1:], strict=False)) * 1e3
            marks.clear()
        _mark(workers[0])
        with torch.no_grad(), RUNTIME.whole_tensors(workers[0]):
            out = model(input_ids=input_ids, use_cache=True, **keep)
            out.logits[:, -1].argmax(dim=-1).cpu()
        marks.append(time.perf_counter())
        after = _memory_peaks(workers)
    finally:
        for handle in handles:
            handle.remove()
    samples: list[PromptSample] = []
    for pos, stage in enumerate(split):
        worker, last = stage.worker, pos == len(split) - 1
        message_ms = max(0.0, (marks[2 * pos] - marks[2 * pos - 1]) * 1e3 - sync_ms[worker]) if pos else None
        run_ms = max(0.0, (marks[2 * pos + 1] - marks[2 * pos]) * 1e3 - (0.0 if last else sync_ms[worker]))
        start_bytes = before[worker]
        used = max(0, after[worker]["peak"] - start_bytes["device"] - cache_bytes[pos])
        extra = max(0, start_bytes["device"] - start_bytes["tier0"])
        samples.append(PromptSample(worker, stage.counts[0], last, run_ms, message_ms, used, extra, stage.counts[1:]))
    return samples


def _longer_prompt(short: PromptSample, long: PromptSample, ratio: float) -> PromptSample:
    """Calculate a stage for a prompt that is longer than the measured one.

    A part of the time does not grow with the prompt, for example the time to send the commands. So the
    result is on a line through two measurements, and is not a multiple of one of them.

    Args:
        short: Sample of a short prompt.
        long: Sample of the longest measured prompt, for the same stage.
        ratio: Distance from the short to the wanted length, divided by the distance between the two.

    Returns:
        Sample for the wanted length.
    """

    def _line(start: float, end: float) -> float:
        """Follow the line to the wanted length.

        Args:
            start: Value of the short prompt.
            end: Value of the long prompt.

        Returns:
            Value that is not smaller than ``end``.
        """
        return max(end, start + (end - start) * ratio)

    message_ms = None if long.message_ms is None else _line(short.message_ms or 0.0, long.message_ms)
    step_bytes = math.ceil(_line(short.step_bytes, long.step_bytes))
    return replace(long, run_ms=_line(short.run_ms, long.run_ms), message_ms=message_ms, step_bytes=step_bytes)


def _drop_locals(exc: BaseException) -> None:
    """Free the tensors that the traceback of an error keeps.

    Args:
        exc: Error of a measurement.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        traceback.clear_frames(current.__traceback__)
        current = current.__cause__ or current.__context__


class _NoSpaceError(RuntimeError):
    """A worker has too little free memory for the measurement."""


def _is_temporary(exc: Exception) -> bool:
    """Return whether an error says nothing about the model.

    Args:
        exc: Error of a measurement.

    Returns:
        ``True`` for an error of the connection or of the memory, on the controller or on a worker.
    """
    if isinstance(exc, WorkerError):
        return is_link_failure(exc) or _MEMORY_ERROR.search(exc.remote_error) is not None
    return isinstance(exc, (OSError, MemoryError, torch.OutOfMemoryError, _NoSpaceError))


def _probe_workers(
    candidates: Sequence[_Candidate], blocks: ModelBlocks, kinds: Sequence[int], *, prompt: bool
) -> tuple[list[_Candidate], list[dict[int, tuple[int, int]]]]:
    """Find the workers with space for the test models with each kind of layer.

    Args:
        candidates: Workers.
        blocks: Parts of the model.
        kinds: Kind of each layer.
        prompt: Whether a prompt is measured.

    Returns:
        Workers, and the number of layers of their short and long stage for each kind.
    """
    found = list(candidates)
    sizes = [max(size for size, k in zip(blocks.layer_bytes, kinds, strict=True) if k == kind) for kind in range(max(kinds) + 1)]
    while True:
        lengths = [_probe_lengths(found, blocks, size, prompt=prompt) for size in sizes]
        fit = [c for c in found if all(c.worker in by_worker for by_worker in lengths)]
        if len(fit) == len(found):
            return found, lengths
        # A worker that is alone holds the embedding and the head, and has less space for layers.
        found = fit


def _count_layers(blocks: ModelBlocks, sizes: Sequence[int], layers: Sequence[int]) -> tuple[float, ...]:
    """Count the layers of a stage for each kind, as the plan counts them.

    Args:
        blocks: Parts of the model.
        sizes: Mean size of the layers of each kind.
        layers: Positions of the layers.

    Returns:
        Number of layers of each kind. A layer that is larger than the mean of its kind counts more.
    """
    counts = [0.0] * len(sizes)
    for idx, share in zip(layers, _layer_shares(blocks, sizes, layers), strict=True):
        counts[blocks.layer_kinds[idx] if blocks.layer_kinds else 0] += share
    return tuple(counts)


def _cache_span(
    split: Sequence[_ProbeStage], windows: Sequence[int | None], kinds: Sequence[int], tested: Collection[int], max_tokens: int
) -> tuple[int, int]:
    """Choose the length of the prompt and of the long cache of a test model.

    The measured steps make the cache longer. A sliding window must not become full in these steps. All
    test models with the same kinds of layers get the same lengths.

    Args:
        split: Stages.
        windows: Most tokens that the cache of each layer keeps, or ``None``.
        kinds: Kind of each layer.
        tested: Layers that run in one of the test models.
        max_tokens: Longest sequence.

    Returns:
        Length of the prompt, and longest cache.
    """
    here = {kinds[idx] for stage in split for idx in stage.layers}
    window = min((size for idx in tested if kinds[idx] in here and (size := windows[idx]) is not None), default=None)
    if window is None:
        return _PROMPT_TOKENS, max_tokens
    short = window if window <= _PROMPT_TOKENS + _MEASURED_STEPS else _PROMPT_TOKENS
    return short, min(max_tokens, window - 1 - _MEASURED_STEPS)


def _probe_map(blocks: ModelBlocks, split: Sequence[_ProbeStage]) -> dict[str, str]:
    """Write the ``device_map`` of a test model.

    Args:
        blocks: Parts of the model.
        split: Stages. The layers that do not run belong to the stage before them.

    Returns:
        Target of each block.
    """
    starts = [0, *(stage.layers[0] for stage in split[1:]), len(blocks.layers)]
    return _device_map(blocks, [(stage.worker, stop - start) for stage, (start, stop) in zip(split, itertools.pairwise(starts), strict=True)])


def measure_placement(
    model: Any,
    *,
    max_tokens: int = _MAX_TOKENS,
    batch_size: int = 1,
    max_memory: Mapping[Any, Any] | None = None,
    dtype: torch.dtype | None = None,
    prompt_tokens: int = 0,
) -> PlacementCosts:
    """Measure what a layer, the head, and the messages cost on each worker.

    Short test models with random weights run on the workers, with a short and with a long cache.
    They are freed at the end.

    Args:
        model: Model, ``transformers`` configuration, or name of a checkpoint. No weights are read.
        max_tokens: Longest sequence. The long cache of the test has this length, but at most 4096 tokens.
        batch_size: Number of sequences that will run together.
        max_memory: Optional limit for each worker, for example ``{"rtx": "12GiB", "mac": None}``.
            ``None`` as a value is the free memory. Workers that are not in it are not used.
        dtype: Type of the weights, or ``None`` for the type in the configuration. A model has its own types.
        prompt_tokens: Length of a prompt to measure, or 0. A plan with ``new_tokens`` needs it.

    Returns:
        Costs, for :meth:`PlacementCosts.plan` and :meth:`PlacementCosts.predict`.

    Raises:
        RuntimeError: If no worker has space for the test, if a worker has too little free memory for a
            prompt, or if the model cannot be measured, for example because replay does not support it.
        WorkerError: If a worker has no memory or no connection during the measurement.
        ValueError: If the model has no list of layers, if its checkpoint is quantized, or if
            ``max_memory`` or ``dtype`` is not valid, or if the prompt is longer than the model allows.
    """
    full = _meta_model(model, dtype)
    list_name, layer_list = _layer_list(full)
    after, windows, outputs = _run_order(_copy_without_weights(full), model_blocks(full, list_name))
    blocks = model_blocks(full, list_name, after)
    if windows is not None:
        blocks = replace(blocks, layer_windows=windows)
    blocks = replace(blocks, layer_kinds=_layer_kinds(full, list(layer_list), blocks.layer_windows))
    kinds = blocks.layer_kinds or (0,) * len(blocks.layers)

    every = _candidates(max_memory)
    candidates, lengths = _probe_workers(every, blocks, kinds, prompt=prompt_tokens > 0)
    used = [c.worker for c in candidates]
    small = ", ".join(f"{c.name} ({c.capacity_bytes / 1e9:.1f} GB)" for c in every if c.worker not in used)
    if not candidates:
        raise RuntimeError(f"No worker has enough free fast memory for a short test model: {small}")
    if small:
        logger.warning("These workers are not used, because they have too little free fast memory: %s", small)
    models = _probe_models(_probe_pools(blocks, len(candidates)), lengths)
    kind_bytes = [
        round(statistics.fmean(size for size, k in zip(blocks.layer_bytes, kinds, strict=True) if k == kind)) for kind in range(max(kinds) + 1)
    ]
    models = [[replace(stage, counts=_count_layers(blocks, kind_bytes, stage.layers)) for stage in split] for split in models]
    tested = {idx for split in models for stage in split for idx in stage.layers}

    embedding = next((m for m in full.modules() if hasattr(m, "num_embeddings")), None)
    vocab_size = int(getattr(embedding, "num_embeddings", 2))
    samples: list[StageSample] = []
    prompts: list[PromptSample] = []
    prompt_length = 0
    # Workers and kinds of layers with a known size for a prompt. The first test model gives it for kind 0.
    sized: set[tuple[int, int]] = set()
    cache_bytes: dict[int, int] = {}
    windows: tuple[int | None, ...] = blocks.layer_windows or (None,) * len(blocks.layers)
    limit = _position_limit(full)
    spans = [_cache_span(split, windows, kinds, tested, max_tokens) for split in models]
    if limit is not None:
        if limit < (need := max(short for short, _long in spans) + _MEASURED_STEPS):
            raise ValueError(f"The model has {limit} positions, and the measurement needs {need} or more")
        if prompt_tokens > limit:
            raise ValueError(f"The model has {limit} positions, but the prompt has {prompt_tokens} tokens")
        spans = [(short, min(long, limit - _MEASURED_STEPS)) for short, long in spans]
    other_bytes = max(blocks.first_bytes, blocks.last_bytes)
    if len(candidates) == 1:
        other_bytes = blocks.first_bytes + blocks.last_bytes - blocks.shared_bytes
    capacity = {c.worker: c.capacity_bytes - other_bytes for c in candidates}
    stages = [stage for split in models for stage in split]
    # Free memory of each stage next to its weights.
    free = {stage: capacity[stage.worker] - sum(blocks.layer_bytes[idx] for idx in stage.layers) for stage in stages}
    spare = min(size // len(stage.layers) for stage, size in free.items())

    def _kept_bytes(split: Sequence[_ProbeStage], tokens: int) -> list[int]:
        """Return the size of the cache of each stage.

        Args:
            split: Stages of a test model.
            tokens: Length of the prompt.

        Returns:
            Bytes of each stage for all sequences.
        """
        kept = [tokens if size is None else min(size, tokens) for size in windows]
        return [batch_size * sum(cache_bytes.get(idx, 0) * kept[idx] for idx in stage.layers) for stage in split]

    for turn, split in enumerate(models):
        test: torch.nn.Module | None = None
        try:
            # The random weights do not change the random numbers of the caller.
            with torch.random.fork_rng(devices=[]):
                if not turn and len(outputs) < len(blocks.layers):
                    _find_outputs(full, list_name, kinds, outputs, split[0].worker)
                test = _test_model(full, list_name, {idx for stage in split for idx in stage.layers}, outputs)
                _fill_weights(test, _probe_map(blocks, split))
                test_tokens, longest = spans[turn]
                found, bytes_now = _time_stages(test, split, batch_size, vocab_size, longest, spare, test_tokens)
                cache_bytes.update(bytes_now)
                if prompt_tokens > 0:
                    # The first run of a length is slower on some devices. Each test model gets another
                    # length, so that this time is in all samples.
                    ids = torch.randint(0, vocab_size, (batch_size, prompt_tokens + len(models)))
                    short: list[PromptSample] = []
                    short_length = _PROMPT_TOKENS + 1 + turn
                    if not prompt_length:
                        prompt_length = min(prompt_tokens + len(models) - 1, _MAX_CACHE_TOKENS, limit or _MAX_CACHE_TOKENS)
                    if prompt_tokens > _SHORT_PROMPT:
                        short = _time_prompt(test, list_name, split, ids[:, :short_length], _kept_bytes(split, short_length))
                        # The memory of the short prompt shows how long a prompt can be. The first test model
                        # stands for all models with this kind of layer. Another kind can need more memory.
                        here = {(stage.worker, kinds[idx]) for stage in split for idx in stage.layers}
                        checked = [] if here <= sized else split if turn else stages
                        sized |= here
                        step_bytes = {sample.worker: sample.step_bytes for sample in short}
                        most = max(bytes_now.values(), default=0) * batch_size
                        room: dict[int, int] = {}
                        for stage in checked:
                            if stage.worker in step_bytes:
                                token_bytes = 2 * step_bytes[stage.worker] // short_length + len(stage.layers) * most
                                fits = free[stage] // max(1, token_bytes)
                                room[stage.worker] = min(fits, room.get(stage.worker, fits))
                        for worker, fits in room.items():
                            if fits < min(prompt_length, _SHORT_PROMPT + len(models)):
                                name = next(c.name for c in candidates if c.worker == worker)
                                raise _NoSpaceError(
                                    f"Worker {name} has too little free fast memory to measure a prompt of "
                                    f"{prompt_tokens} tokens. Leave it out with max_memory, or plan without new_tokens"
                                )
                        prompt_length = min((prompt_length, *room.values()))
                    length = max(1, prompt_length - turn)
                    long = _time_prompt(test, list_name, split, ids[:, :length], _kept_bytes(split, length))
                    if prompt_tokens > length and short:
                        ratio = (prompt_tokens - short_length) / (length - short_length)
                        long = [_longer_prompt(a, b, ratio) for a, b in zip(short, long, strict=True)]
                    prompts.extend(long)
            samples.extend(found)
            # The workers run the commands later, so an error can still wait here.
            RUNTIME.synchronize()
        except Exception as exc:
            _drop_locals(exc)
            if _is_temporary(exc):
                raise
            # The text of some errors is only a key, or is empty.
            reason = str(exc).rstrip(".") if type(exc) is RuntimeError else f"{type(exc).__name__}: {exc}".rstrip(".")
            raise RuntimeError(f"The planner cannot measure {type(full).__name__}: {reason}. {_USE_A_MAP}") from exc
        finally:
            del test
            gc.collect()
            # An operation that fails usually fails many times. The caller gets the first error.
            with contextlib.suppress(Exception):
                RUNTIME.synchronize()

    sizes: list[LayerKind] = []
    for kind, size in enumerate(kind_bytes):
        sizes.append(LayerKind(size, max(cache_bytes.get(idx, 0) for idx in tested if kinds[idx] == kind)))
    costs: list[WorkerCosts] = []
    most = max(size.cache_token_bytes for size in sizes)
    for c in candidates:
        excludes = _excluded_workers(c, candidates)
        empty = WorkerCosts(c.worker, c.name, c.capacity_bytes, 0.0, 0.0, 0.0, 0.0, excludes=excludes)
        solved = solve_worker_costs(empty, [s for s in samples if s.worker == c.worker], _LONG_STAGE * most * batch_size)
        if prompts:
            solved = replace(solved, prompt=solve_prompt_costs([s for s in prompts if s.worker == c.worker]))
        costs.append(solved)
    if prompts and prompt_length < prompt_tokens:
        logger.warning(
            "The planner measured a prompt of %d tokens, and calculated the time for %d from it", prompt_length, prompt_tokens
        )
    return PlacementCosts(
        blocks,
        tuple(costs),
        sizes[0].layer_bytes,
        sizes[0].cache_token_bytes,
        batch_size,
        tuple(samples),
        prompt_tokens if prompts else 0,
        tuple(prompts),
        tuple(sizes[1:]),
    )


def plan_placement(
    model: Any,
    *,
    max_tokens: int | None = None,
    prompt_tokens: int = 0,
    new_tokens: int | None = None,
    batch_size: int = 1,
    max_memory: Mapping[Any, Any] | None = None,
    dtype: torch.dtype | None = None,
) -> PlacementPlan:
    """Find the fastest ``device_map`` for a model.

    This measures the workers with short test models, which takes some seconds. With ``new_tokens`` it
    also measures one prompt of ``prompt_tokens`` in each test model.

    Args:
        model: Model, ``transformers`` configuration, or name of a checkpoint. No weights are read.
        max_tokens: Longest sequence, including the prompt. The default is 2048 tokens, or the prompt
            and the new tokens.
        prompt_tokens: Usual length of the prompt. The plan has the shortest mean time from there to ``max_tokens``.
        new_tokens: Usual number of new tokens. The plan then has the shortest time for the prompt and all
            new tokens, for example ``prompt_tokens=2000, new_tokens=256``.
        batch_size: Number of sequences that will run together.
        max_memory: Optional limit for each worker. Workers that are not in it are not used.
        dtype: Type of the weights, or ``None`` for the type in the configuration. A model has its own types.

    Returns:
        Plan with ``device_map``, the predicted ``step_ms``, and its ``stages``. With ``new_tokens`` it also
        has ``prompt_ms`` and ``total_ms``.

    Raises:
        RuntimeError: If no split fits into the fast memory, or if the model cannot be measured.
        ValueError: If the model has no list of layers, if its checkpoint is quantized, or if
            ``max_memory`` or ``dtype`` is not valid, or if the lengths do not match each other or the model.
    """
    longest = _longest_sequence(max_tokens, prompt_tokens, new_tokens)
    costs = measure_placement(
        model,
        max_tokens=longest,
        batch_size=batch_size,
        max_memory=max_memory,
        dtype=dtype,
        prompt_tokens=0 if new_tokens is None else prompt_tokens,
    )
    return costs.plan(max_tokens=longest, prompt_tokens=prompt_tokens, new_tokens=new_tokens)


__all__ = [
    "LayerKind",
    "ModelBlocks",
    "PlacementCosts",
    "PlacementPlan",
    "PlacementStage",
    "PromptCosts",
    "PromptSample",
    "StageSample",
    "WorkerCosts",
    "measure_placement",
    "model_blocks",
    "plan_placement",
    "solve_prompt_costs",
]
