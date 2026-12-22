"""Choose the worker of each model layer from measured costs."""

from __future__ import annotations

import copy
import gc
import importlib
import inspect
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from .enums import Backend
from .hf_placement import (
    _clear_existing_device_hooks,
    _estimate_module_bytes,
    _parse_memory_budget_bytes,
    apply_heterogeneous_dispatch,
    parse_device_target,
    resolve_key_target,
    resolve_worker_index,
)
from .logging_utils import get_logger
from .protocol import FP8_DTYPES, dtype_to_name
from .replay import StepReplay
from .runtime import RUNTIME
from .safetensors_loader import _recompute_rope_inv_freq

logger = get_logger(__name__)

_SHORT_STAGE: int = 2
_LONG_STAGE: int = 6
_PROMPT_TOKENS: int = 16
_WARM_STEPS: int = 3
_TIMED_STEPS: int = 16
_MAX_RECORDED_STEPS: int = 12


@dataclass(frozen=True)
class ModelBlocks:
    """Parts of a model in the order in which they run.

    For example, Qwen2 has the embedding in ``first``, one entry in ``layers`` for each decoder
    layer, and the norm and the head in ``last``.
    """

    first: tuple[str, ...]
    layers: tuple[str, ...]
    last: tuple[str, ...]
    first_bytes: int
    layer_bytes: tuple[int, ...]
    last_bytes: int
    shared_bytes: int = 0


@dataclass(frozen=True)
class WorkerCosts:
    """Measured cost of one worker, in milliseconds for one decode step."""

    worker: int
    name: str
    capacity_bytes: int
    stage_ms: float
    layer_ms: float
    head_ms: float
    message_ms: float


@dataclass(frozen=True)
class PlacementStage:
    """Consecutive layers ``start`` to ``stop - 1`` on one worker."""

    worker: int
    name: str
    start: int
    stop: int
    used_bytes: int
    step_ms: float


@dataclass(frozen=True)
class PlacementPlan:
    """Chosen ``device_map`` with its predicted time for one decode step."""

    device_map: dict[str, str]
    step_ms: float
    stages: tuple[PlacementStage, ...]


@dataclass(frozen=True)
class StageSample:
    """Measured stage of a short test model."""

    worker: int
    layers: int
    head: bool
    run_ms: float
    message_ms: float


@dataclass(frozen=True)
class PlacementCosts:
    """Costs of a model on the connected workers.

    ``cache_token_bytes`` is the size of the key-value cache of one layer for one token of one
    sequence. ``batch_size`` is the batch size of the measurement.
    """

    blocks: ModelBlocks
    workers: tuple[WorkerCosts, ...]
    reference_layer_bytes: int
    cache_token_bytes: int
    batch_size: int = 1
    samples: tuple[StageSample, ...] = field(default=(), repr=False)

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
        self, costs: WorkerCosts, start: int, stop: int, *, first: bool, last: bool, max_tokens: int
    ) -> PlacementStage:
        """Calculate the time and the memory of one stage.

        Args:
            costs: Worker of the stage.
            start: First layer.
            stop: Layer after the last one.
            first: Whether the stage holds the embedding.
            last: Whether the stage holds the norm and the head.
            max_tokens: Longest sequence, for the size of the cache.

        Returns:
            Stage.
        """
        blocks = self.blocks
        weights = sum(blocks.layer_bytes[start:stop])
        cache = (stop - start) * self.cache_token_bytes * max_tokens * self.batch_size
        used = weights + cache + (blocks.first_bytes if first else 0) + (blocks.last_bytes if last else 0)
        if first and last:
            used -= blocks.shared_bytes
        run_ms = costs.stage_ms + costs.layer_ms * weights / max(1, self.reference_layer_bytes)
        run_ms += costs.head_ms if last else 0.0
        return PlacementStage(costs.worker, costs.name, start, stop, used, run_ms + costs.message_ms)

    def _plan_from(self, stages: Sequence[PlacementStage]) -> PlacementPlan:
        """Create the plan for a list of stages.

        Args:
            stages: Stages in the order of the layers.

        Returns:
            Plan with the ``device_map``.
        """
        device_map = _device_map(self.blocks, [(stage.worker, stage.stop - stage.start) for stage in stages])
        return PlacementPlan(device_map, sum(stage.step_ms for stage in stages), tuple(stages))

    def predict(self, split: Sequence[tuple[int | str, int]], *, max_tokens: int = 2048) -> PlacementPlan:
        """Predict the time of a split that the caller chose.

        Args:
            split: Worker and number of layers of each stage. For example, ``[("mac", 10), ("rtx", 30)]``.
            max_tokens: Longest sequence, for the size of the cache.

        Returns:
            Plan for this split. It can need more memory than a worker has.

        Raises:
            ValueError: If the split does not have the number of layers of the model.
        """
        total = len(self.blocks.layers)
        if not split or sum(count for _worker, count in split) != total or any(count < 0 for _worker, count in split):
            raise ValueError(f"The split must have {total} layers")
        stages: list[PlacementStage] = []
        start = 0
        for pos, (spec, count) in enumerate(split):
            first, last = pos == 0, pos == len(split) - 1
            costs = self._worker(spec)
            stages.append(self._stage(costs, start, start + count, first=first, last=last, max_tokens=max_tokens))
            start += count
        return self._plan_from(stages)

    def plan(self, *, max_tokens: int = 2048) -> PlacementPlan:
        """Find the fastest split in which each stage fits into the fast memory of its worker.

        Each worker gets at most one stage. The first stage can hold only the embedding, and the
        last stage only the norm and the head.

        Args:
            max_tokens: Longest sequence, for the size of the cache.

        Returns:
            Fastest plan.

        Raises:
            RuntimeError: If no split fits.
        """
        total = len(self.blocks.layers)
        # The key is (set of used workers, number of placed layers). Stages that hold the head end a split.
        states: dict[tuple[int, int], tuple[float, tuple[PlacementStage, ...]]] = {(0, 0): (0.0, ())}
        best: tuple[float, tuple[PlacementStage, ...]] | None = None
        for _depth in range(len(self.workers)):
            following: dict[tuple[int, int], tuple[float, tuple[PlacementStage, ...]]] = {}
            for (used, start), (before_ms, stages) in states.items():
                for bit, costs in enumerate(self.workers):
                    if used & (1 << bit):
                        continue
                    first = not stages
                    stage = self._stage(costs, start, total, first=first, last=True, max_tokens=max_tokens)
                    step_ms = before_ms + stage.step_ms
                    if stage.used_bytes <= costs.capacity_bytes and (best is None or step_ms < best[0]):
                        best = (step_ms, (*stages, stage))
                    for stop in range(start if first else start + 1, total + 1):
                        stage = self._stage(costs, start, stop, first=first, last=False, max_tokens=max_tokens)
                        if stage.used_bytes > costs.capacity_bytes:
                            break
                        key = (used | (1 << bit), stop)
                        step_ms = before_ms + stage.step_ms
                        if key not in following or step_ms < following[key][0]:
                            following[key] = (step_ms, (*stages, stage))
            states = following
        if best is None:
            need = self.blocks.first_bytes + sum(self.blocks.layer_bytes) + self.blocks.last_bytes - self.blocks.shared_bytes
            need += total * self.cache_token_bytes * max_tokens * self.batch_size
            have = sum(costs.capacity_bytes for costs in self.workers)
            raise RuntimeError(
                f"No split fits: the weights and the cache need {need / 1e9:.1f} GB, "
                f"and the workers have {have / 1e9:.1f} GB of fast memory"
            )
        return self._plan_from(best[1])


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


def _layer_list(model: torch.nn.Module) -> tuple[str, torch.nn.ModuleList]:
    """Find the list of decoder layers, which is the module list with the most weights.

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
        raise ValueError(f"{type(model).__name__} has no list of layers")
    return max(lists, key=lambda item: _estimate_module_bytes(item[1]))


def model_blocks(model: torch.nn.Module) -> ModelBlocks:
    """Divide a model into the parts before the layers, the layers, and the parts after them.

    Args:
        model: Model. It can be on the ``meta`` device.

    Returns:
        Blocks with their sizes.
    """
    list_name, layers = _layer_list(model)
    first: list[tuple[str, torch.nn.Module]] = []
    last: list[tuple[str, torch.nn.Module]] = []

    def _walk(prefix: str, module: torch.nn.Module) -> None:
        """Collect the largest modules that do not contain the layer list.

        Args:
            prefix: Name of ``module`` with a dot at its end, or an empty string.
            module: Module that contains the layer list.
        """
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
                before = not passed or not list(child.parameters())
                (first if before else last).append((full, child))

    _walk("", model)

    def _weights(modules: Sequence[tuple[str, torch.nn.Module]]) -> dict[int, int]:
        """Return the size of each parameter and buffer.

        Args:
            modules: Named modules.

        Returns:
            Bytes by the identity of the tensor.
        """
        tensors = [t for _name, module in modules for t in (*module.parameters(), *module.buffers())]
        return {id(t): int(t.numel()) * int(t.element_size()) for t in tensors}

    first_sizes, last_sizes = _weights(first), _weights(last)
    return ModelBlocks(
        first=tuple(name for name, _module in first),
        layers=tuple(f"{list_name}.{idx}" for idx in range(len(layers))),
        last=tuple(name for name, _module in last),
        first_bytes=sum(first_sizes.values()),
        layer_bytes=tuple(_estimate_module_bytes(layer) for layer in layers),
        last_bytes=sum(last_sizes.values()),
        shared_bytes=sum(size for key, size in last_sizes.items() if key in first_sizes),
    )


def free_fast_memory(info: Mapping[str, Any]) -> int:
    """Return the bytes that a worker can use for a model without moving data to slower memory.

    Args:
        info: Entry of ``densor.cluster_info()``.

    Returns:
        Free bytes.
    """
    used = int(info.get("tier0_shard_bytes", 0))
    budget = info.get("vram_budget")
    if budget is not None:
        return max(0, int(budget) - used)
    free = int(info.get("tier0_total", 0)) - used
    ram_total = int(info.get("host_ram_total", 0))
    if ram_total > 0 and info.get("backend") != Backend.CUDA:
        # The GPU of a Mac and a CPU worker share the memory with all other programs.
        free = min(free, ram_total - int(info.get("host_ram_used", 0)))
    return max(0, free)


def _worker_capacities(max_memory: Mapping[Any, Any] | None) -> list[tuple[int, str, int]]:
    """List the workers that a plan can use.

    Args:
        max_memory: Optional limit for each worker. Workers that are not in it are not used.

    Returns:
        Index, name, and free bytes of each worker.

    Raises:
        ValueError: If ``max_memory`` names a target that is not a worker.
    """
    cluster = RUNTIME._get_cluster()
    infos = RUNTIME.cluster_info()
    found = [(idx, str(cluster.workers[idx].name), free_fast_memory(info)) for idx, info in enumerate(infos)]
    if max_memory is None:
        return found
    limits: dict[int, int | None] = {}
    for key, value in max_memory.items():
        spec = parse_device_target(key).worker_spec if isinstance(key, str) and ":" in key else key
        if spec is None:
            raise ValueError(f"max_memory entry {key!r} is not a densor worker")
        limits[resolve_worker_index(spec, cluster)] = None if value is None else _parse_memory_budget_bytes(value)
    return [(idx, name, free if (limit := limits[idx]) is None else limit) for idx, name, free in found if idx in limits]


def _probe_orders(workers: Sequence[int], short: int, long: int) -> list[list[tuple[int, int]]]:
    """Choose short test models that separate the costs of each worker.

    Each worker has a stage with few and with many layers, and with and without the head.

    Args:
        workers: Worker indices.
        short: Number of layers of a short stage.
        long: Number of layers of a long stage.

    Returns:
        One list of ``(worker, layers)`` for each test model.
    """
    count = len(workers)
    if count == 1:
        return [[(workers[0], short)], [(workers[0], long)]]
    if count == 2:
        one, two = workers
        return [[(one, short), (two, long)], [(two, short), (one, long)], [(one, long), (two, short)]]
    # Each worker is last in one turn. In its other turns it needs both lengths, so three workers need one more.
    turns = count + 1 if count == 3 else count
    orders: list[list[tuple[int, int]]] = []
    for turn in range(turns):
        shift = turn % count
        layers = long if turn % 2 else short
        orders.append([(worker, layers) for worker in (*workers[shift:], *workers[:shift])])
    return orders


def solve_worker_costs(samples: Sequence[StageSample]) -> tuple[float, float, float, float]:
    """Calculate the costs of one worker from its measured stages.

    Args:
        samples: Stages of one worker.

    Returns:
        Milliseconds for a stage, a layer, the head, and the messages.
    """
    rows = torch.tensor([[1.0, float(s.layers), float(s.head)] for s in samples], dtype=torch.float64)
    times = torch.tensor([[s.run_ms] for s in samples], dtype=torch.float64)
    solution = torch.linalg.lstsq(rows, times, driver="gelsd").solution.flatten().clamp(min=0.0)
    stage_ms, layer_ms, head_ms = (float(v) for v in solution)
    return stage_ms, layer_ms, head_ms, statistics.median(s.message_ms for s in samples)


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
    new = copy.deepcopy(model, memo)
    _clear_existing_device_hooks(new)
    return new.eval()


def _meta_model(model: Any, dtype: torch.dtype | None) -> torch.nn.Module:
    """Create the structure of a model without weights.

    Args:
        model: Model, ``transformers`` configuration, or name of a checkpoint.
        dtype: Type of the weights, or ``None`` for the type in the configuration.

    Returns:
        Model with parameters on the ``meta`` device.
    """
    if isinstance(model, torch.nn.Module):
        return _copy_without_weights(model)
    transformers = importlib.import_module("transformers")
    config = transformers.AutoConfig.from_pretrained(model) if isinstance(model, str) else model
    dtype = dtype or getattr(config, "dtype", None) or torch.bfloat16
    with torch.device(Backend.META):
        return transformers.AutoModelForCausalLM.from_config(copy.deepcopy(config), dtype=dtype).eval()


def _usual_layer(blocks: ModelBlocks) -> int:
    """Find a layer with the most common size.

    Args:
        blocks: Parts of the model.

    Returns:
        Index of the first such layer.
    """
    return blocks.layer_bytes.index(statistics.mode(blocks.layer_bytes))


def _test_model(model: torch.nn.Module, layer: int, count: int) -> torch.nn.Module:
    """Create a short model from copies of one layer.

    Args:
        model: Model without weights.
        layer: Layer to copy.
        count: Number of layers.

    Returns:
        New model without weights.
    """
    new = _copy_without_weights(model)
    _name, layers = _layer_list(new)
    source = layers[layer]
    copies = [_copy_without_weights(source) for _ in range(count)]
    for idx, item in enumerate(copies):
        for module in item.modules():
            if hasattr(module, "layer_idx"):
                setattr(module, "layer_idx", idx)  # noqa: B010
    del layers[:]
    layers.extend(copies)
    configs = {id(c): c for m in new.modules() if (c := getattr(m, "config", None)) is not None}
    for config in configs.values():
        types = getattr(config, "layer_types", None)
        if isinstance(types, (list, tuple)) and layer < len(types):
            config.layer_types = [types[layer]] * count
        if hasattr(config, "num_hidden_layers"):
            config.num_hidden_layers = count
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
    init_module = getattr(model, "_init_weights", None)
    for prefix, module in model.named_modules():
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
                if param.dtype.is_floating_point and param.dtype not in FP8_DTYPES:
                    weight.normal_(0.0, 0.02)
                else:
                    weight.zero_()
                memo[key] = torch.nn.Parameter(weight, requires_grad=False)
            module._parameters[name] = memo[key]
        for name, buffer in list(module._buffers.items()):
            if buffer is None or buffer.device.type != Backend.META or _recompute_rope_inv_freq(module, name, cpu, cpu):
                continue
            module._buffers[name] = torch.zeros(tuple(buffer.shape), dtype=buffer.dtype)
            if callable(init_module) and not list(module.parameters(recurse=False)):
                init_module(module)
    apply_heterogeneous_dispatch(model, device_map)


def _time_stages(
    model: torch.nn.Module, split: Sequence[tuple[int, int]], batch_size: int, vocab_size: int
) -> tuple[list[StageSample], int]:
    """Decode some tokens and measure each stage.

    Args:
        model: Test model with weights.
        split: Worker and number of layers of each stage.
        batch_size: Number of sequences.
        vocab_size: Number of token IDs.

    Returns:
        Samples and the cache bytes of one layer for one token of one sequence.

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

    cache_name = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    with torch.no_grad(), RUNTIME.whole_tensors(split[0][0]):
        out = model(input_ids=_tokens(_PROMPT_TOKENS), use_cache=True)
        cache = getattr(out, cache_name)
        cache_bytes = 0
        layer = cache.layers[0] if getattr(cache, "layers", None) else None
        for tensor in (getattr(layer, "keys", None), getattr(layer, "values", None)):
            if isinstance(tensor, torch.Tensor):
                cache_bytes += int(tensor.numel()) * int(tensor.element_size()) // (_PROMPT_TOKENS * batch_size)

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
        with StepReplay(_step, max_record=_MAX_RECORDED_STEPS, max_steps=1024) as step:
            for _ in range(_MAX_RECORDED_STEPS):
                step(_tokens(1))
                if step.replaying:
                    break
            if not step.replaying:
                raise RuntimeError(f"The decode step cannot be measured, because replay does not support it: {step.reason}")
            for turn in range(_WARM_STEPS + _TIMED_STEPS):
                step(_tokens(1))
                if turn >= _WARM_STEPS:
                    times.append((step.segment_ms, step.message_ms))

    samples: list[StageSample] = []
    for pos, (worker, layers) in enumerate(split):
        run_ms = statistics.median(sum(ms for w, ms in segments if w == worker) for segments, _messages in times)
        message_ms = statistics.median(sum(ms for w, ms in messages if w == worker) for _segments, messages in times)
        samples.append(StageSample(worker, layers, pos == len(split) - 1, run_ms, message_ms))
    return samples, cache_bytes


def measure_placement(
    model: Any,
    *,
    batch_size: int = 1,
    max_memory: Mapping[Any, Any] | None = None,
    dtype: torch.dtype | None = None,
) -> PlacementCosts:
    """Measure what a layer, the head, and the messages cost on each worker.

    Short test models with random weights run on the workers. They are freed at the end.

    Args:
        model: Model, ``transformers`` configuration, or name of a checkpoint. No weights are read.
        batch_size: Number of sequences that will run together.
        max_memory: Optional limit for each worker, for example ``{"rtx": "12GiB", "mac": None}``.
            ``None`` as a value is the free memory. Workers that are not in it are not used.
        dtype: Type of the weights, or ``None`` for the type in the configuration.

    Returns:
        Costs, for :meth:`PlacementCosts.plan` and :meth:`PlacementCosts.predict`.

    Raises:
        RuntimeError: If no worker has space for the test, or if replay does not support the model.
        ValueError: If the model has no list of layers, or if ``max_memory`` is not valid.
    """
    full = _meta_model(model, dtype)
    blocks = model_blocks(full)
    usual = _usual_layer(blocks)
    layer_bytes = blocks.layer_bytes[usual]
    capacities: list[tuple[int, str, int]] = []
    long = _LONG_STAGE
    for worker, name, capacity in _worker_capacities(max_memory):
        fits = (capacity - blocks.first_bytes - blocks.last_bytes) // max(1, layer_bytes)
        if fits <= _SHORT_STAGE:
            logger.warning("Worker %s is not used, because it has too little free memory", name)
            continue
        long = min(long, int(fits))
        capacities.append((worker, name, capacity))
    if not capacities:
        raise RuntimeError("No worker has enough free fast memory for a short test model")

    embedding = next((m for m in full.modules() if isinstance(m, torch.nn.Embedding)), None)
    vocab_size = int(embedding.num_embeddings) if embedding is not None else 2
    samples: list[StageSample] = []
    cache_bytes = 0
    for split in _probe_orders([worker for worker, _name, _capacity in capacities], _SHORT_STAGE, long):
        test = _test_model(full, usual, sum(count for _worker, count in split))
        try:
            _fill_weights(test, _device_map(model_blocks(test), split))
            found, cache_bytes = _time_stages(test, split, batch_size, vocab_size)
            samples.extend(found)
        finally:
            del test
            gc.collect()
            RUNTIME.synchronize()

    costs: list[WorkerCosts] = []
    for worker, name, capacity in capacities:
        solved = solve_worker_costs([sample for sample in samples if sample.worker == worker])
        costs.append(WorkerCosts(worker, name, capacity, *solved))
    return PlacementCosts(blocks, tuple(costs), layer_bytes, cache_bytes, batch_size, tuple(samples))


def plan_placement(
    model: Any,
    *,
    max_tokens: int = 2048,
    batch_size: int = 1,
    max_memory: Mapping[Any, Any] | None = None,
    dtype: torch.dtype | None = None,
) -> PlacementPlan:
    """Find the fastest ``device_map`` for the decode steps of a model.

    This measures the workers with short test models, which takes some seconds.

    Args:
        model: Model, ``transformers`` configuration, or name of a checkpoint. No weights are read.
        max_tokens: Longest sequence, including the prompt, for the size of the cache.
        batch_size: Number of sequences that will run together.
        max_memory: Optional limit for each worker. Workers that are not in it are not used.
        dtype: Type of the weights, or ``None`` for the type in the configuration.

    Returns:
        Plan with ``device_map``, the predicted ``step_ms``, and its ``stages``.

    Raises:
        RuntimeError: If no split fits into the fast memory, or if the model cannot be measured.
        ValueError: If the model has no list of layers, or if ``max_memory`` is not valid.
    """
    costs = measure_placement(model, batch_size=batch_size, max_memory=max_memory, dtype=dtype)
    return costs.plan(max_tokens=max_tokens)


__all__ = [
    "ModelBlocks",
    "PlacementCosts",
    "PlacementPlan",
    "PlacementStage",
    "StageSample",
    "WorkerCosts",
    "measure_placement",
    "model_blocks",
    "plan_placement",
]
