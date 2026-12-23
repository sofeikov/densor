"""Tests for the choice of a layer split from measured costs."""

from __future__ import annotations

import gc
import itertools
import random
import statistics
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest import mock

import torch
import torch.nn.functional as F

import densor
from densor import placement
from densor.enums import Backend
from densor.hf_placement import apply_heterogeneous_dispatch
from densor.hf_quant import DensorFP8Embedding
from densor.judge.cluster import LocalCluster
from densor.placement import (
    LayerKind,
    ModelBlocks,
    PlacementCosts,
    PromptCosts,
    PromptSample,
    StageSample,
    WorkerCosts,
    _probe_orders,
    free_fast_memory,
    model_blocks,
    solve_prompt_costs,
    solve_worker_costs,
)
from densor.replay import StepReplay, TraceMismatchError
from densor.worker import DensorWorker
from densor.worker.host_memory import HostMemoryError
from densor.worker.store import ByteCountedTier

_VOCAB = 53
_MIB = 1024 * 1024


class _Cache:
    """Cache with the methods of ``transformers`` that the planner uses."""

    def __init__(self, count: int) -> None:
        """Create an empty cache.

        Args:
            count: Number of layers.
        """
        self.layers: list[Any] = [SimpleNamespace(keys=None, values=None) for _ in range(count)]

    def update(self, keys: torch.Tensor, values: torch.Tensor, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Add tokens to one layer.

        Args:
            keys: New keys ``[B, H, S, D]``.
            values: New values.
            idx: Layer.

        Returns:
            All keys and values of the layer.
        """
        entry = self.layers[idx]
        entry.keys = keys if entry.keys is None else torch.cat([entry.keys, keys], dim=2)
        entry.values = values if entry.values is None else torch.cat([entry.values, values], dim=2)
        return entry.keys, entry.values


class _Layer(torch.nn.Module):
    """Attention layer that knows its position in the cache."""

    def __init__(self, dim: int, idx: int) -> None:
        """Create the layer.

        Args:
            dim: Hidden size.
            idx: Position of the layer.
        """
        super().__init__()
        self.layer_idx: int = idx
        self.qkv: torch.nn.Linear = torch.nn.Linear(dim, 3 * dim)
        self.out: torch.nn.Linear = torch.nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, cache: Any) -> torch.Tensor:
        """Run the layer.

        Args:
            x: Hidden state ``[B, S, D]``.
            cache: Cache of all layers.

        Returns:
            New hidden state.
        """
        q, k, v = self.qkv(x).unsqueeze(1).chunk(3, dim=-1)
        first = cache.layers[self.layer_idx].keys is None
        keys, values = cache.update(k, v, self.layer_idx)
        attended = F.scaled_dot_product_attention(q, keys, values, is_causal=first)
        return x + self.out(attended.squeeze(1))


class _TinyLM(torch.nn.Module):
    """Language model with the interface that the measurement uses."""

    def __init__(self, layers: int = 5, tied: bool = False) -> None:
        """Create the model with fixed weights.

        Args:
            layers: Number of layers.
            tied: Whether the head uses the weights of the embedding.
        """
        super().__init__()
        torch.manual_seed(3)
        self.config: Any = SimpleNamespace(num_hidden_layers=layers)
        self.model: Any = torch.nn.Module()
        self.model.embed = torch.nn.Embedding(_VOCAB, 16)
        self.model.layers = torch.nn.ModuleList(_Layer(16, i) for i in range(layers))
        self.model.norm = torch.nn.LayerNorm(16)
        self.head: torch.nn.Linear = torch.nn.Linear(16, _VOCAB, bias=False)
        if tied:
            self.head.weight = self.model.embed.weight

    def forward(self, input_ids: torch.Tensor, cache: Any = None, use_cache: bool = True) -> Any:
        """Compute logits.

        Args:
            input_ids: Token IDs.
            cache: Cache of all layers, or ``None`` for a new one.
            use_cache: Unused, because the model always uses a cache.

        Returns:
            Object with ``logits`` and ``cache``.
        """
        if cache is None:
            count = self.config.num_hidden_layers
            cache = _Cache(count)
        x = self.model.embed(input_ids.to(self.model.embed.weight.device))
        for layer in self.model.layers:
            x = layer(x, cache)
        return SimpleNamespace(logits=self.head(self.model.norm(x)), cache=cache)

    def decode(self, prompt: torch.Tensor, count: int) -> list[int]:
        """Choose tokens with the highest score.

        Args:
            prompt: Token IDs ``[1, S]``.
            count: Number of new tokens.

        Returns:
            New tokens.
        """
        out = self(prompt)
        tokens: list[int] = []
        for _ in range(count):
            tokens.append(int(out.logits[:, -1].argmax(dim=-1).cpu()))
            out = self(torch.tensor([[tokens[-1]]]), cache=out.cache)
        return tokens


class _PositionLM(_TinyLM):
    """Model with a table of positions, as in GPT-2."""

    def __init__(self, positions: int) -> None:
        """Create the model.

        Args:
            positions: Longest sequence.
        """
        super().__init__(layers=3)
        self.config.n_positions = positions
        self.model.register_buffer("table", torch.randn(positions, 16), persistent=False)

    def forward(self, input_ids: torch.Tensor, cache: Any = None, use_cache: bool = True) -> Any:
        """Compute logits.

        Args:
            input_ids: Token IDs.
            cache: Cache of all layers, or ``None`` for a new one.
            use_cache: Unused, because the model always uses a cache.

        Returns:
            Object with ``logits`` and ``cache``.
        """
        start = 0 if cache is None else int(cache.layers[0].keys.shape[2])
        cache = _Cache(self.config.num_hidden_layers) if cache is None else cache
        table = self.model.table
        if start + input_ids.shape[1] > table.shape[0]:
            raise IndexError("index out of range in self")
        positions = torch.arange(start, start + input_ids.shape[1], device=Backend.CPU).to(table.device)
        x = self.model.embed(input_ids.to(self.model.embed.weight.device)) + F.embedding(positions, table)
        for layer in self.model.layers:
            x = layer(x, cache)
        return SimpleNamespace(logits=self.head(self.model.norm(x)), cache=cache)


class _WindowCache(_Cache):
    """Cache in which some layers keep only the last tokens."""

    def __init__(self, windows: list[int | None]) -> None:
        """Create an empty cache.

        Args:
            windows: Sliding window of each layer.
        """
        super().__init__(len(windows))
        self.seen: int = 0
        for entry, window in zip(self.layers, windows, strict=True):
            entry.sliding_window = window

    def update(self, keys: torch.Tensor, values: torch.Tensor, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Add tokens to one layer.

        Args:
            keys: New keys ``[B, H, S, D]``.
            values: New values.
            idx: Layer.

        Returns:
            Keys and values before the oldest ones are removed.
        """
        found = super().update(keys, values, idx)
        self.seen += int(keys.shape[2]) if idx == 0 else 0
        entry = self.layers[idx]
        if entry.sliding_window is not None:
            entry.keys, entry.values = (t[:, :, 1 - entry.sliding_window :] for t in found)
        return found


class _WindowLM(_TinyLM):
    """Model with sliding windows and one attention mask for all of these layers."""

    def __init__(self, types: list[str], window: int) -> None:
        """Create the model.

        Args:
            types: Kind of each layer, as in ``transformers``.
            window: Size of the window.
        """
        super().__init__(layers=len(types))
        self.config.layer_types = types
        self.window: int = window

    def forward(self, input_ids: torch.Tensor, cache: Any = None, use_cache: bool = True) -> Any:
        """Compute logits.

        Args:
            input_ids: Token IDs.
            cache: Cache of all layers, or ``None`` for a new one.
            use_cache: Unused, because the model always uses a cache.

        Returns:
            Object with ``logits`` and ``cache``.
        """
        windows = [self.window if kind == "sliding_attention" else None for kind in self.config.layer_types]
        cache = _WindowCache(windows) if cache is None else cache
        x = self.model.embed(input_ids.to(self.model.embed.weight.device))
        size = min(cache.seen, self.window - 1) + 1
        # A full window needs a mask. The first worker creates it, and the other ones get a copy.
        mask = torch.arange(size, device=x.device) < size if size == self.window and x.shape[1] == 1 else None
        for layer, window in zip(self.model.layers, windows, strict=True):
            # All values are true, so the mask does not change the result.
            x = layer(x if mask is None or window is None else x * mask[: x.shape[-1]], cache)
        return SimpleNamespace(logits=self.head(self.model.norm(x)), cache=cache)


class _FlagLM(_TinyLM):
    """Model that reads a value from a buffer in each run."""

    def __init__(self, layers: int) -> None:
        """Create the model.

        Args:
            layers: Number of layers.
        """
        super().__init__(layers=layers)
        self.model.register_buffer("flag", torch.tensor(1))

    def forward(self, input_ids: torch.Tensor, cache: Any = None, use_cache: bool = True) -> Any:
        """Compute logits.

        Args:
            input_ids: Token IDs.
            cache: Cache of all layers, or ``None`` for a new one.
            use_cache: Whether to use a cache.

        Returns:
            Object with ``logits`` and ``cache``.

        Raises:
            ValueError: If the flag is not set.
        """
        if not int(self.model.flag):
            raise ValueError("The flag is not set")
        return super().forward(input_ids, cache, use_cache)


class _StateLayer(torch.nn.Module):
    """Layer with a state of a fixed size, as in a Mamba model."""

    def __init__(self, dim: int, idx: int) -> None:
        """Create the layer.

        Args:
            dim: Hidden size.
            idx: Position of the layer.
        """
        super().__init__()
        self.layer_id: int = idx
        self.mix: torch.nn.Linear = torch.nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, cache: Any) -> torch.Tensor:
        """Run the layer.

        Args:
            x: Hidden state ``[B, S, D]``.
            cache: Cache of all layers.

        Returns:
            New hidden state.
        """
        entry = cache.layers[self.layer_id]
        state = self.mix(x).sum(dim=1, keepdim=True)
        entry.state = state if entry.state is None else entry.state * 0.5 + state
        return x + entry.state


class _PairLayer(_Layer):
    """Attention layer that returns two values."""

    def forward(self, x: torch.Tensor, cache: Any) -> Any:
        """Run the layer.

        Args:
            x: Hidden state ``[B, S, D]``.
            cache: Cache of all layers.

        Returns:
            New hidden state, and ``None`` for the attention weights.
        """
        return super().forward(x, cache), None


class _OtherLayer(_Layer):
    """Attention layer of another class, which makes it another kind."""


class _MixedLM(_TinyLM):
    """Model with layers of two kinds, whose kind follows from the position."""

    def __init__(self, layers: int, period: int = 2) -> None:
        """Create the model.

        Args:
            layers: Number of layers.
            period: Each layer with ``position % period == 1`` is an attention layer.
        """
        super().__init__(layers=layers)
        self.period: int = period
        self.model.layers = torch.nn.ModuleList(
            _PairLayer(16, i) if self.is_attention(i) else _StateLayer(16, i) for i in range(layers)
        )

    def is_attention(self, idx: int) -> bool:
        """Calculate the kind of a layer.

        Args:
            idx: Position of the layer.

        Returns:
            Whether it is an attention layer.
        """
        return idx % self.period == 1

    def forward(self, input_ids: torch.Tensor, cache: Any = None, use_cache: bool = True) -> Any:
        """Compute logits.

        Args:
            input_ids: Token IDs.
            cache: Cache of all layers, or ``None`` for a new one.
            use_cache: Unused, because the model always uses a cache.

        Returns:
            Object with ``logits`` and ``cache``.
        """
        if cache is None:
            cache = _Cache(self.config.num_hidden_layers)
            cache.layers = [entry if self.is_attention(idx) else _State() for idx, entry in enumerate(cache.layers)]
        x = self.model.embed(input_ids.to(self.model.embed.weight.device))
        for idx, layer in enumerate(self.model.layers):
            out = layer(x, cache)
            x = out[0] if self.is_attention(idx) else out
        return SimpleNamespace(logits=self.head(self.model.norm(x)), cache=cache)


class _State:
    """Cache entry of a layer with a state."""

    def __init__(self) -> None:
        """Create an empty entry."""
        self.state: torch.Tensor | None = None


def _mixed_costs(rng: random.Random, workers: int, layers: int, prompt: bool = False) -> PlacementCosts:
    """Create a random problem with expensive layers between cheap ones.

    Args:
        rng: Random generator.
        workers: Number of workers.
        layers: Number of layers.
        prompt: Whether the workers have costs for a prompt of 8 tokens.

    Returns:
        Costs for two or three kinds of layers.
    """
    plain = _random_costs(rng, workers, layers)
    count = rng.choice((2, 3))
    kinds = tuple(rng.choice((0, 0, 0, *range(1, count))) for _ in range(layers))
    sizes = (100, 60, 250)
    blocks = replace(
        plain.blocks,
        layer_kinds=kinds,
        layer_bytes=tuple(sizes[kind] for kind in kinds),
        layer_windows=tuple(rng.choice((None, None, 4)) for _ in kinds),
    )
    found = []
    for worker in plain.workers:
        # One worker can be good for one kind and bad for another one.
        other = tuple(rng.choice((0.1, 4.0, 20.0)) * rng.uniform(0.5, 1.5) for _ in range(count - 1))
        stage, layer, head, message = (rng.uniform(0.0, 40.0) for _ in range(4))
        costs = PromptCosts(stage, layer, head, message, other_layer_ms=tuple(rng.uniform(0.0, 200.0) for _ in other))
        found.append(
            replace(
                worker,
                other_layer_ms=other,
                layer_token_ms=rng.uniform(0.0, 0.1),
                other_layer_token_ms=tuple(rng.uniform(0.0, 0.5) for _ in other),
                prompt=costs if prompt else None,
            )
        )
    kind_sizes = tuple(LayerKind(sizes[kind], rng.choice((0, 5))) for kind in range(1, count))
    return replace(plain, blocks=blocks, workers=tuple(found), other_kinds=kind_sizes, prompt_tokens=8 if prompt else 0)


def _random_costs(rng: random.Random, workers: int, layers: int) -> PlacementCosts:
    """Create a random problem.

    Args:
        rng: Random generator.
        workers: Number of workers.
        layers: Number of layers.

    Returns:
        Costs with limits that some splits exceed.
    """
    layer_bytes = tuple(rng.choice((80, 100, 100, 130)) for _ in range(layers))
    blocks = ModelBlocks(
        first=("embed",),
        layers=tuple(f"layers.{i}" for i in range(layers)),
        last=("norm", "head"),
        first_bytes=rng.choice((0, 150, 250)),
        layer_bytes=layer_bytes,
        last_bytes=rng.choice((0, 150, 250)),
    )
    found = tuple(
        WorkerCosts(
            worker=idx,
            name=f"w{idx}",
            capacity_bytes=rng.randrange(100, 100 * layers + 400),
            stage_ms=rng.uniform(0.0, 8.0),
            layer_ms=rng.uniform(0.2, 5.0),
            head_ms=rng.uniform(0.0, 6.0),
            message_ms=rng.uniform(0.0, 6.0),
        )
        for idx in range(workers)
    )
    return PlacementCosts(blocks, found, reference_layer_bytes=100, cache_token_bytes=1)


def _best_by_enumeration(
    costs: PlacementCosts, max_tokens: int, *, prompt_tokens: int = 0, new_tokens: int | None = None
) -> float | None:
    """Try all splits.

    Args:
        costs: Problem.
        max_tokens: Longest sequence.
        prompt_tokens: Length of the prompt.
        new_tokens: Number of new tokens, or ``None``.

    Returns:
        Shortest step time of a split that fits, or its total time with ``new_tokens``, or ``None``.
    """
    total = len(costs.blocks.layers)
    capacity = {w.worker: w.capacity_bytes for w in costs.workers}
    best: float | None = None
    for used in range(1, len(costs.workers) + 1):
        for order in itertools.permutations(capacity, used):
            for counts in itertools.product(range(total + 1), repeat=used):
                if sum(counts) != total or 0 in counts[1:-1]:
                    continue
                split = list(zip(order, counts, strict=True))
                plan = costs.predict(split, max_tokens=max_tokens, prompt_tokens=prompt_tokens, new_tokens=new_tokens)
                fits = all(stage.used_bytes <= capacity[stage.worker] for stage in plan.stages)
                time_ms = plan.step_ms if plan.total_ms is None else plan.total_ms
                if fits and (best is None or time_ms < best):
                    best = time_ms
    return best


class PlacementSearchTests(unittest.TestCase):
    """Tests without workers."""

    def test_search_finds_the_best_split(self) -> None:
        """The search has the same result as an enumeration of all splits."""
        rng = random.Random(7)
        solved = 0
        for workers, layers, repeats in ((1, 5, 10), (2, 7, 40), (3, 6, 25), (4, 4, 10)):
            for _ in range(repeats):
                costs = _random_costs(rng, workers, layers)
                expected = _best_by_enumeration(costs, max_tokens=10)
                with self.subTest(costs=costs):
                    if expected is None:
                        with self.assertRaisesRegex(RuntimeError, "No split fits"):
                            costs.plan(max_tokens=10)
                        continue
                    solved += 1
                    plan = costs.plan(max_tokens=10)
                    self.assertAlmostEqual(plan.step_ms, expected, places=6)
                    for stage in plan.stages:
                        self.assertLessEqual(stage.used_bytes, costs.workers[stage.worker].capacity_bytes)
                    self.assertEqual(set(plan.device_map), {"embed", "norm", "head", *costs.blocks.layers})
        self.assertGreater(solved, 40)

    def test_search_with_a_prompt(self) -> None:
        """The search finds the split with the shortest time for the prompt and all new tokens."""
        rng = random.Random(11)
        solved = 0
        for workers, layers, repeats in ((1, 5, 5), (2, 7, 30), (3, 5, 15)):
            for _ in range(repeats):
                plain = _random_costs(rng, workers, layers)
                found = tuple(
                    replace(w, prompt=PromptCosts(*[rng.uniform(0.0, 90.0) for _ in range(4)], step_bytes=rng.randrange(0, 150)))
                    for w in plain.workers
                )
                costs = replace(plain, workers=found, prompt_tokens=8)
                expected = _best_by_enumeration(costs, 10, prompt_tokens=8, new_tokens=2)
                with self.subTest(costs=costs):
                    # The costs of a prompt change nothing without new tokens.
                    if _best_by_enumeration(plain, 10) is not None:
                        self.assertEqual(costs.plan(max_tokens=10), plain.plan(max_tokens=10))
                    if expected is None:
                        with self.assertRaisesRegex(RuntimeError, "No split fits"):
                            costs.plan(prompt_tokens=8, new_tokens=2)
                        continue
                    solved += 1
                    plan = costs.plan(prompt_tokens=8, new_tokens=2)
                    assert plan.prompt_ms is not None and plan.total_ms is not None
                    self.assertAlmostEqual(plan.total_ms, expected, places=6)
                    self.assertAlmostEqual(plan.total_ms, plan.prompt_ms + plan.step_ms, places=6)
        self.assertGreater(solved, 25)

    def test_search_with_layers_of_different_kinds(self) -> None:
        """The search uses the time and the size of each layer in its order."""
        rng = random.Random(5)
        solved = 0
        for workers, layers, repeats in ((1, 5, 5), (2, 7, 40), (3, 5, 20)):
            for repeat in range(repeats):
                prompt = bool(repeat % 2)
                costs = _mixed_costs(rng, workers, layers, prompt)
                lengths: dict[str, Any] = {"prompt_tokens": 8, "new_tokens": 4} if prompt else {}
                expected = _best_by_enumeration(costs, 12, **lengths)
                with self.subTest(costs=costs):
                    if expected is None:
                        with self.assertRaisesRegex(RuntimeError, "No split fits"):
                            costs.plan(max_tokens=12, **lengths)
                        continue
                    solved += 1
                    plan = costs.plan(max_tokens=12, **lengths)
                    self.assertAlmostEqual(plan.total_ms if plan.total_ms is not None else plan.step_ms, expected, places=6)
        self.assertGreater(solved, 30)

    def test_expensive_layers_go_to_the_fast_worker(self) -> None:
        """The cut is behind the attention layers, and not at a number of layers that follows from a mean time."""
        kinds = (0, 0, 1, 0, 1, 0, 0, 0, 0, 0)
        blocks = ModelBlocks((), tuple(f"l.{i}" for i in range(10)), (), 0, (100,) * 10, 0, layer_kinds=kinds)
        fast = WorkerCosts(0, "fast", 500, 0.0, 1.0, 0.0, 0.0, other_layer_ms=(2.0,), other_layer_token_ms=(0.0,))
        slow = WorkerCosts(1, "slow", 900, 0.0, 1.5, 0.0, 0.0, other_layer_ms=(50.0,), other_layer_token_ms=(0.0,))
        costs = PlacementCosts(blocks, (fast, slow), 100, 0, other_kinds=(LayerKind(100, 0),))
        plan = costs.plan(max_tokens=8)
        self.assertEqual([(s.name, s.start, s.stop) for s in plan.stages], [("fast", 0, 5), ("slow", 5, 10)])
        self.assertAlmostEqual(plan.step_ms, 3 * 1.0 + 2 * 2.0 + 5 * 1.5)
        # Only the layers of a kind with a cache need memory for it.
        long = replace(costs, other_kinds=(LayerKind(100, 2),)).predict([("fast", 5), ("slow", 5)], max_tokens=10)
        self.assertEqual([stage.used_bytes for stage in long.stages], [500 + 2 * 2 * 10, 500])

    def test_new_tokens_choose_between_prompt_and_decode(self) -> None:
        """A worker with a fast prompt wins for a short answer, and one with fast steps for a long one."""
        blocks = ModelBlocks((), ("l.0", "l.1"), (), 0, (100, 100), 0)
        prompt = WorkerCosts(0, "prompt", 500, 0.0, 5.0, 0.0, 1.0, prompt=PromptCosts(0.0, 10.0, 0.0, 0.0))
        decode = WorkerCosts(1, "decode", 500, 0.0, 1.0, 0.0, 0.0, prompt=PromptCosts(5.0, 100.0, 7.0, 40.0, 300))
        costs = PlacementCosts(blocks, (prompt, decode), 100, 0, prompt_tokens=50)
        short, long = (costs.plan(prompt_tokens=50, new_tokens=n) for n in (1, 100))
        self.assertEqual([[s.name for s in p.stages] for p in (short, long)], [["prompt"], ["decode"]])
        self.assertEqual((short.prompt_ms, short.total_ms), (20.0, 20.0))
        self.assertEqual((long.prompt_ms, long.total_ms), (212.0, 212.0 + 99 * 2.0))
        # The temporary tensors of the prompt need more memory than a step, and a transfer counts once.
        self.assertEqual(long.stages[0].used_bytes, 500)
        self.assertEqual(costs.predict([(0, 1), (1, 1)], prompt_tokens=50, new_tokens=1).prompt_ms, 10 + 40 + 5 + 100 + 7)
        # The device holds more memory than the tensors need.
        padded = replace(decode, prompt=PromptCosts(5.0, 100.0, 7.0, 40.0, 300, extra_bytes=2))
        tight = replace(costs, workers=(prompt, padded))
        self.assertEqual(tight.predict([(1, 2)], prompt_tokens=50, new_tokens=100).stages[0].used_bytes, 502)
        self.assertNotEqual([s.name for s in tight.plan(prompt_tokens=50, new_tokens=100).stages], ["decode"])
        for bad in ({"new_tokens": 0}, {"new_tokens": 4, "prompt_tokens": 0}, {"new_tokens": 9, "max_tokens": 58}, {"prompt_tokens": 40}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                costs.plan(**{"prompt_tokens": 50, "new_tokens": 5, **bad})
        with self.assertRaisesRegex(ValueError, "no prompt was measured"):
            replace(costs, prompt_tokens=0).plan(prompt_tokens=50, new_tokens=5)

    def test_measured_prompts_give_the_costs(self) -> None:
        """The samples separate the stage, the layer, and the head, and no cost is negative."""
        shapes = ((2, False), (6, True), (6, False), (2, True))
        samples = [PromptSample(0, n, head, 7.0 + 3.0 * n + 5.0 * head, 4.0 if head else None, 10 * n) for n, head in shapes]
        found = solve_prompt_costs(samples[:3])
        for a, b in zip((found.stage_ms, found.layer_ms, found.head_ms, found.message_ms), (7.0, 3.0, 5.0, 4.0), strict=True):
            self.assertAlmostEqual(a, b, places=6)
        self.assertEqual(found.step_bytes, 60)
        # A slower first run that is in all stages belongs to the stage, and does not change the layer.
        slower = solve_prompt_costs([replace(s, run_ms=s.run_ms + 50.0) for s in samples[:3]])
        self.assertAlmostEqual(slower.stage_ms, 57.0, places=6)
        self.assertAlmostEqual(slower.layer_ms, 3.0, places=6)
        noisy = solve_prompt_costs([replace(samples[0], run_ms=2232.0), replace(samples[1], run_ms=88.0), replace(samples[2], run_ms=81.0)])
        self.assertTrue(all(v >= 0.0 for v in (noisy.stage_ms, noisy.layer_ms, noisy.head_ms)))

    def test_peak_of_a_tier(self) -> None:
        """The peak is the largest total since the last reset."""
        tier: ByteCountedTier[int] = ByteCountedTier(lambda value: value)
        tier[1], tier[2] = 10, 20
        del tier[1]
        tier[3] = 5
        self.assertEqual((tier.reset_peak(), tier.total_bytes), (30, 25))
        tier[3] = 1
        self.assertEqual((tier.peak_bytes, tier.reset_peak(), tier.peak_bytes), (25, 25, 21))

    def test_cache_and_tied_weights_count(self) -> None:
        """A longer sequence needs more memory, and a tied head on the same worker needs no copy."""
        blocks = ModelBlocks(("embed",), ("l.0", "l.1"), ("head",), 50, (100, 100), 50, shared_bytes=50)
        # A step needs 10 bytes and one more byte for each token.
        fast = WorkerCosts(0, "fast", 290, 0.0, 1.0, 0.0, 0.0, step_bytes=10, step_token_bytes=1.0)
        slow = WorkerCosts(1, "slow", 1000, 0.0, 9.0, 0.0, 0.0)
        costs = PlacementCosts(blocks, (fast, slow), 100, cache_token_bytes=1)
        self.assertEqual([s.name for s in costs.plan(max_tokens=10).stages], ["fast"])
        self.assertEqual({s.name for s in costs.plan(max_tokens=20).stages}, {"fast", "slow"})
        self.assertEqual(costs.predict([("fast", 2)], max_tokens=0).stages[0].used_bytes, 260)
        with self.assertRaisesRegex(ValueError, "2 layers"):
            costs.predict([("fast", 1)])
        with self.assertRaisesRegex(ValueError, "not measured"):
            costs.predict([("other", 2)])

    def test_sliding_window_limits_the_cache(self) -> None:
        """A layer with a window keeps only the tokens of the window."""
        model = _TinyLM(layers=3)
        model.config.layer_types = ["sliding_attention", "full_attention", "sliding_attention"]
        model.config.sliding_window = 16
        blocks = model_blocks(model)
        self.assertEqual(blocks.layer_windows, (16, None, 16))
        worker = WorkerCosts(0, "w", 0, 0.0, 0.0, 0.0, 0.0, layer_token_ms=1.0)
        costs = PlacementCosts(blocks, (worker,), blocks.layer_bytes[0], cache_token_bytes=1)
        none, long = (costs.predict([(0, 3)], max_tokens=n) for n in (0, 1000))
        self.assertEqual(long.stages[0].used_bytes - none.stages[0].used_bytes, 16 + 1000 + 16)
        # The mean time is the time at the mean length of 500 tokens.
        self.assertEqual(long.step_ms, 16 + 500 + 16)
        self.assertEqual(costs.predict([(0, 3)], max_tokens=1000, prompt_tokens=800).step_ms, 16 + 900 + 16)

    def test_window_without_layer_types(self) -> None:
        """A configuration that has only the size of a window has it in all layers."""
        model = _TinyLM(layers=3)
        model.config.sliding_window = 16
        self.assertEqual(model_blocks(model).layer_windows, (16, 16, 16))

    def test_workers_with_the_same_memory_are_not_added(self) -> None:
        """Two workers that count the same free memory cannot share a model."""
        blocks = ModelBlocks((), tuple(f"l.{i}" for i in range(4)), (), 0, (100,) * 4, 0)
        one = WorkerCosts(0, "one", 250, 0.0, 1.0, 0.0, 0.0, excludes=(1,))
        two = WorkerCosts(1, "two", 250, 0.0, 1.0, 0.0, 0.0, excludes=(0,))
        other = WorkerCosts(2, "other", 250, 0.0, 9.0, 0.0, 0.0)
        with self.assertRaisesRegex(RuntimeError, "No split fits.*one 0.0 GB, two"):
            PlacementCosts(blocks, (one, two), 100, 0).plan()
        plan = PlacementCosts(blocks, (one, two, other), 100, 0).plan()
        self.assertEqual(len({s.name for s in plan.stages} & {"one", "two"}), 1)
        self.assertIn("other", {s.name for s in plan.stages})

    def test_predict_ignores_empty_middle_stages(self) -> None:
        """Nothing runs on a worker without layers between two others."""
        costs = _random_costs(random.Random(1), 2, 5)
        self.assertEqual(costs.predict([(0, 2), (1, 0), (0, 3)]), costs.predict([(0, 5)]))
        self.assertEqual(len(costs.predict([(0, 0), (1, 5)]).stages), 2)

    def test_measured_stages_give_the_costs(self) -> None:
        """The test models separate the stage, the layer, and the head of each worker."""
        for count in range(2, 7):
            truth = {w: (2.0 + w, 0.5 * (w + 1), 3.0 - 0.4 * w) for w in range(count)}
            samples: list[StageSample] = []
            for split in _probe_orders({w: (2, 6 - w % 2) for w in range(count)}):
                self.assertEqual(sorted(w for w, _n in split), list(range(count)))
                for pos, (w, layers) in enumerate(split):
                    stage, layer, head = truth[w]
                    last = pos == count - 1
                    for tokens in (20, 2000):
                        run_ms = stage + 0.004 * tokens + layers * (layer + 0.001 * tokens) + head * last
                        samples.append(StageSample(w, layers, last, run_ms, 1.5, tokens, 50 + 3 * tokens - 10 * (layers < 6)))
            for w, expected in truth.items():
                empty = WorkerCosts(w, f"w{w}", 7, 0.0, 0.0, 0.0, 0.0)
                found = solve_worker_costs(empty, [s for s in samples if s.worker == w], 0)
                with self.subTest(count=count, worker=w):
                    times = (found.stage_ms, found.layer_ms, found.head_ms, found.message_ms, found.stage_token_ms, found.layer_token_ms)
                    for a, b in zip(times, (*expected, 1.5, 0.004, 0.001), strict=True):
                        self.assertAlmostEqual(a, b, places=6)
                    self.assertAlmostEqual(found.step_token_bytes, 3.0)
                    self.assertIn(found.step_bytes, (40, 50))

    def test_kinds_of_layers(self) -> None:
        """The structure and the type give the kind, and a sliding window alone does not."""
        model = _MixedLM(layers=5)
        layers = list(model.model.layers)
        # The most common kind is kind 0, also when it is not the first layer.
        self.assertEqual(placement._layer_kinds(model, layers, ()), (0, 1, 0, 1, 0))
        self.assertEqual(placement._layer_kinds(model, layers[1:4], ()), (0, 1, 0))
        plain = _TinyLM(layers=4)
        same = list(plain.model.layers)
        plain.config.layer_types = ["full_attention", "sliding_attention"] * 2
        self.assertEqual(placement._layer_kinds(plain, same, (None, 8, None, 8)), ())
        plain.config.layer_types = ["full_attention", "sparse_attention"] * 2
        self.assertEqual(placement._layer_kinds(plain, same, ()), (0, 1, 0, 1))
        # Layers that all have another width are of one kind, and the bytes give their time.
        widths = [_StateLayer(8 + idx, idx) for idx in range(9)]
        self.assertEqual(placement._layer_kinds(_TinyLM(layers=9), widths, ()), ())
        self.assertEqual(placement._layer_kinds(_TinyLM(layers=10), [*widths, _Layer(8, 9)], ()), (*[0] * 9, 1))

    def test_layers_of_the_test_models(self) -> None:
        """Each worker gets each kind, the layers keep their order, and one kind needs no more test models."""
        both = {0: (2, 6), 1: (2, 6)}

        def _layers(pools: list[list[int]], lengths: dict[int, tuple[int, int]]) -> list[list[tuple[int, list[int]]]]:
            """Choose the test models.

            Args:
                pools: Layers of each kind.
                lengths: Short and long stage of each worker.

            Returns:
                Worker and layers of each stage.
            """
            found = placement._probe_models(pools, [lengths] * len(pools))
            return [[(stage.worker, list(stage.layers)) for stage in split] for split in found]

        base = [[(0, [3, 4]), (1, [5, 6, 7, 8, 9, 10])], [(1, [3, 4]), (0, [5, 6, 7, 8, 9, 10])], [(0, [3, 4, 5, 6, 7, 8]), (1, [9, 10])]]
        experts = list(range(3, 61))
        self.assertEqual(_layers([experts], both), base)
        self.assertEqual(_layers([experts, [0, 1, 2]], both), [*base, [(0, [0]), (1, [1])]])
        self.assertEqual(_layers([experts, [0]], both), [*base, [(0, [0]), (1, [3, 4])], [(1, [0]), (0, [3, 4])]])
        # The last layer can be the special one.
        self.assertEqual(_layers([list(range(9)), [9]], both)[3:], [[(1, [7, 8]), (0, [9])], [(0, [7, 8]), (1, [9])]])
        self.assertEqual(_layers([[0, 1, 2, 3]], both)[0], [(0, [0]), (1, [1, 2, 3])])
        self.assertEqual(_layers([[0, 1], [2]], {0: (2, 6)}), [[(0, [0])], [(0, [0, 1])], [(0, [2])]])
        self.assertEqual([[n for _w, n in split] for split in _layers([[0]], both)], [[[0]], [[0]]])

    def test_measured_stages_give_the_costs_of_each_kind(self) -> None:
        """The test models separate the kinds, also when a kind has only one layer or no growing cache."""
        cases = [
            [list(range(3, 40)), [0, 1, 2]],
            [list(range(1, 40)), [0]],
            [[i for i in range(40) if i % 4], list(range(0, 40, 4))],
            [[i for i in range(39) if i % 4], list(range(0, 39, 4)), [39]],
        ]
        # The time of a stage grows only together with the time of the most common kind.
        growths = (((0.001, 0.0, 0.01), 0.004), ((0.0, 0.002, 0.01), 0.0))
        for count, pools, (growth, stage_token_ms) in itertools.product((1, 2, 3), cases, growths):
            kinds = len(pools)
            layer_ms, token_ms = (0.5, 4.0, 9.0)[:kinds], growth[:kinds]
            samples: list[StageSample] = []
            prompts: list[PromptSample] = []
            for split in placement._probe_models(pools, [dict.fromkeys(range(count), (2, 6))] * kinds):
                for pos, stage in enumerate(split):
                    amounts = [len(set(stage.layers) & set(pool)) for pool in pools]
                    last = pos == len(split) - 1
                    grows = any(amounts[k] and token_ms[k] for s in split for k, _ in enumerate(amounts))
                    for tokens in (16, 1000) if grows else (16,):
                        run_ms = 2.0 + 3.0 * last * (count > 1) + stage_token_ms * tokens
                        run_ms += sum(n * (a + b * tokens) for n, a, b in zip(amounts, layer_ms, token_ms, strict=True))
                        samples.append(StageSample(stage.worker, amounts[0], last, run_ms, 1.0, tokens, 0, tuple(amounts[1:])))
                    prompt_ms = 7.0 + 5.0 * last * (count > 1) + sum(n * 10 * a for n, a in zip(amounts, layer_ms, strict=True))
                    prompts.append(PromptSample(stage.worker, amounts[0], last, prompt_ms, 1.0, other_layers=tuple(amounts[1:])))
            for worker in range(count):
                with self.subTest(workers=count, pools=pools, worker=worker, growth=growth):
                    empty = WorkerCosts(worker, "w", 7, 0.0, 0.0, 0.0, 0.0)
                    found = solve_worker_costs(empty, [s for s in samples if s.worker == worker], 0)
                    times = (found.layer_ms, *found.other_layer_ms, found.layer_token_ms, *found.other_layer_token_ms)
                    for a, b in zip(times, (*layer_ms, *token_ms), strict=True):
                        self.assertAlmostEqual(a, b, places=5)
                    prompt = solve_prompt_costs([s for s in prompts if s.worker == worker])
                    for a, b in zip((prompt.layer_ms, *prompt.other_layer_ms), layer_ms, strict=True):
                        self.assertAlmostEqual(a, 10 * b, places=5)

    def test_growth_of_a_rare_kind_belongs_to_its_layers(self) -> None:
        """A stage without attention layers does not get a part of their growth."""
        # Layers with a state, and one stage of two attention layers with a short and with a long cache.
        shapes = [(2, 0, False, 16), (6, 0, True, 16), (6, 0, False, 16), (0, 2, False, 16), (0, 2, False, 2000)]
        samples = [
            StageSample(0, a, head, 1.0 + a + 4.0 * b + 0.002 * b * n + 2.0 * head, 0.0, n, 0, (b,)) for a, b, head, n in shapes
        ]
        found = solve_worker_costs(WorkerCosts(0, "w", 7, 0.0, 0.0, 0.0, 0.0), samples, 0)
        self.assertAlmostEqual(found.other_layer_token_ms[0], 0.002, places=8)
        self.assertEqual((found.stage_token_ms, found.layer_token_ms), (0.0, 0.0))
        self.assertAlmostEqual(found.stage_ms, 1.0, places=6)

    def test_layers_with_different_sizes_in_one_kind(self) -> None:
        """The plan finds the times of layers when each time is in proportion to the bytes."""
        rng = random.Random(1)
        sizes = tuple(rng.randrange(500, 1500) for _ in range(32))
        kinds = tuple(int(idx % 5 == 4) for idx in range(32))
        for layer_kinds in ((), kinds):
            blocks = ModelBlocks((), tuple(f"l.{i}" for i in range(32)), (), 0, sizes, 0, layer_kinds=layer_kinds)
            each = layer_kinds or (0,) * 32
            means = [round(statistics.fmean(s for s, k in zip(sizes, each, strict=True) if k == kind)) for kind in range(max(each) + 1)]
            samples: list[StageSample] = []
            for split in placement._probe_models(placement._probe_pools(blocks, 2), [{0: (2, 6), 1: (2, 6)}] * len(means)):
                for pos, stage in enumerate(split):
                    first, *others = placement._count_layers(blocks, means, stage.layers)
                    for tokens in (16, 1000):
                        run_ms = 1.0 + 2.0 * pos + sum(sizes[i] * (1 + 9 * each[i]) * (3e-3 + 1e-6 * tokens) for i in stage.layers)
                        samples.append(StageSample(stage.worker, first, pos == 1, run_ms, 0.0, tokens, 0, tuple(others)))
            workers = tuple(
                solve_worker_costs(WorkerCosts(w, f"w{w}", 7, 0.0, 0.0, 0.0, 0.0), [s for s in samples if s.worker == w], 0) for w in (0, 1)
            )
            costs = PlacementCosts(blocks, workers, means[0], 0, other_kinds=tuple(LayerKind(size, 0) for size in means[1:]))
            for count in (3, 16, 30):
                with self.subTest(kinds=len(means), count=count):
                    # The mean time from 0 to 1,000 tokens is the time at 500 tokens.
                    expected = 2 * 1.0 + 2.0 + sum(size * (1 + 9 * kind) * 3.5e-3 for size, kind in zip(sizes, each, strict=True))
                    self.assertAlmostEqual(costs.predict([(0, count), (1, 32 - count)], max_tokens=1000).step_ms, expected, places=4)

    def test_kinds_with_different_cache_lengths(self) -> None:
        """The memory of a step covers each sample, also when one kind has a shorter long cache."""
        shapes = [(2, 0, 16, 40), (2, 0, 2000, 4000), (6, 0, 16, 40), (6, 0, 2000, 4000), (0, 2, 20, 900)]
        samples = [StageSample(0, a, False, 1.0, 0.0, n, size, (b,)) for a, b, n, size in shapes]
        found = solve_worker_costs(WorkerCosts(0, "w", 7, 0.0, 0.0, 0.0, 0.0), samples, 0)
        for sample in samples:
            self.assertGreaterEqual(found.step_bytes + found.step_token_bytes * sample.tokens, sample.step_bytes)

    def test_layers_that_do_not_run_have_no_weights(self) -> None:
        """A test model needs memory only for the layers that run, and a shared module keeps its weights."""
        model = _TinyLM(layers=4)
        shared = model.model.layers[1].out
        model.model.layers[3].out = shared
        test: Any = placement._test_model(model, "model.layers", {1}, dict.fromkeys(range(4)))
        found = [sum(p.numel() for p in layer.parameters()) for layer in test.model.layers]
        full = sum(p.numel() for p in model.model.layers[1].parameters())
        self.assertEqual(found, [0, full, 0, sum(p.numel() for p in shared.parameters())])
        self.assertEqual([len(list(layer.parameters())) for layer in model.model.layers], [4] * 4)
        x = torch.ones(1, 2, 16)
        self.assertIs(test.model.layers[0](x, None), x)

    def test_largest_layer_of_a_kind_decides_the_size_of_the_test(self) -> None:
        """A worker gets only as many layers as it can hold, also if they are the largest ones."""
        blocks = ModelBlocks((), tuple(f"l.{i}" for i in range(8)), (), 0, (100, 300) * 4, 0)
        worker = placement._Candidate(0, "w", 1000)
        _found, lengths = placement._probe_workers([worker], blocks, (0,) * 8, prompt=False)
        self.assertEqual(lengths, [{0: (2, 3)}])

    def test_device_map_of_a_test_model(self) -> None:
        """A layer that does not run is on the worker of the stage before it."""
        blocks = ModelBlocks(("embed",), tuple(f"l.{i}" for i in range(7)), ("head",), 0, (1,) * 7, 0)
        found = placement._probe_map(blocks, [placement._ProbeStage(1, (2, 3)), placement._ProbeStage(0, (5,))])
        targets = {"embed": 1, **{f"l.{i}": int(i < 5) for i in range(7)}, "head": 0}
        self.assertEqual(found, {name: f"densor:worker:{worker}" for name, worker in targets.items()})

    def test_configuration_of_a_part(self) -> None:
        """A configuration for text and images has the type of the weights in the part for the text."""
        text = SimpleNamespace(dtype=torch.float16)
        config = SimpleNamespace(get_text_config=lambda: text)
        library = mock.MagicMock()
        library.AutoModelForCausalLM.from_config.side_effect = ValueError("Unrecognized configuration class")
        with mock.patch("densor.placement.importlib.import_module", return_value=library):
            placement._meta_model(config, None)
            self.assertEqual(library.AutoModelForImageTextToText.from_config.call_args.kwargs["dtype"], torch.float16)
            library.AutoModelForImageTextToText.from_config.side_effect = ValueError("another text")
            with self.assertRaisesRegex(ValueError, "Unrecognized"):
                placement._meta_model(config, None)

    def test_free_memory(self) -> None:
        """A budget is the limit. Without a budget, other programs on a shared memory count too."""
        cuda = {"backend": Backend.CUDA, "vram_budget": 100, "tier0_total": 160, "tier0_shard_bytes": 30}
        self.assertEqual(free_fast_memory(cuda), 70)
        gpu = {"total_vram": 1600 * _MIB, "torch_reserved": 90 * _MIB, "torch_allocated": 40 * _MIB}
        busy = {**cuda, **gpu, "vram_budget": 1400 * _MIB, "used_vram": 700 * _MIB, "tier0_shard_bytes": 0}
        self.assertEqual(free_fast_memory(busy), (900 + 50 - 384) * _MIB)
        self.assertEqual(free_fast_memory({**busy, "vram_budget": None, "tier0_total": 1600 * _MIB}), (900 + 50 - 384) * _MIB)
        mac = {"backend": Backend.MPS, "tier0_total": 250, "tier0_shard_bytes": 10, "host_ram_total": 320}
        self.assertEqual(free_fast_memory({**mac, "host_ram_used": 20}), 240)
        self.assertEqual(free_fast_memory({**mac, "host_ram_used": 200}), 120)

    def test_blocks_of_a_model(self) -> None:
        """The blocks are in the order in which the model runs them."""
        model = _TinyLM(layers=3, tied=True)
        blocks = model_blocks(model)
        self.assertEqual(blocks.first, ("model.embed",))
        self.assertEqual(blocks.layers, tuple(f"model.layers.{i}" for i in range(3)))
        self.assertEqual(blocks.last, ("model.norm", "head"))
        self.assertEqual(blocks.shared_bytes, _VOCAB * 16 * 4)
        with self.assertRaisesRegex(ValueError, "no list of layers"):
            model_blocks(torch.nn.Linear(2, 2))

    def test_tensors_of_a_container_are_in_the_first_stage(self) -> None:
        """A parameter or a buffer next to the layers has its own entry."""
        model = _TinyLM(layers=2)
        before = model_blocks(model).first_bytes
        model.model.register_buffer("scale", torch.ones(3), persistent=False)
        model.model.newline = torch.nn.Parameter(torch.ones(5))
        blocks = model_blocks(model)
        self.assertEqual(set(blocks.first), {"model.embed", "model.scale", "model.newline"})
        self.assertEqual(blocks.first_bytes, before + 8 * 4)

    def test_quantized_checkpoint_is_an_error(self) -> None:
        """The structure of a quantized checkpoint is not known from its configuration."""
        config = SimpleNamespace(quantization_config={"quant_method": "bitsandbytes", "load_in_4bit": True})
        with (
            mock.patch("densor.placement.importlib.import_module", return_value=mock.MagicMock()),
            self.assertRaisesRegex(ValueError, "quantized"),
        ):
            densor.measure_placement(config)


def _no_trace(_steps: Any) -> None:
    """Reject the recorded steps.

    Args:
        _steps: Recorded steps.

    Raises:
        TraceMismatchError: Always.
    """
    raise TraceMismatchError("no rule fits")


def _failing_attention(error: Exception) -> Any:
    """Let each attention operation on the workers fail.

    Args:
        error: Error of the worker.

    Returns:
        Context manager.
    """
    return mock.patch.object(DensorWorker, "_handle_attention_loss_opt_cmd_locked", side_effect=error)


class PlacementMeasurementTests(unittest.TestCase):
    """Tests with local workers."""

    def test_plan_runs_with_the_same_tokens(self) -> None:
        """The plan of a real measurement places the model, and the tokens do not change."""
        model = _TinyLM()
        prompt = torch.tensor([[4, 9, 2]])
        expected = model.decode(prompt, 6)
        with LocalCluster(num_workers=2, device=Backend.CPU):
            costs = densor.measure_placement(model, max_tokens=256)
            gc.collect()
            self.assertEqual(len(densor.RUNTIME._storages), 0)
            self.assertTrue(all(p.device.type == Backend.CPU for p in model.parameters()))
            self.assertEqual(costs.cache_token_bytes, 2 * 16 * 4)
            self.assertEqual([s.tokens for s in costs.samples], [16, 16, 256, 256] * 3)
            # The old and the new cache of a layer exist together, so a longer cache needs more memory in a step.
            for c in costs.workers:
                self.assertGreaterEqual(c.step_token_bytes, 2 * 16 * 4)
            self.assertTrue(all(s.run_ms > 0 and s.message_ms > 0 for s in costs.samples))

            split = costs.predict([(1, 2), (0, 3)])
            self.assertEqual(split.device_map["model.embed"], "densor:worker:1")
            self.assertEqual(split.device_map["head"], "densor:worker:0")
            for plan in (split, costs.plan(max_tokens=32)):
                placed: Any = apply_heterogeneous_dispatch(_TinyLM(), plan.device_map)
                with densor.RUNTIME.whole_tensors(plan.stages[0].worker):
                    self.assertEqual(placed.decode(prompt, 6), expected)

    def test_layers_of_different_kinds(self) -> None:
        """Each layer runs at its real position, and each kind has its own time and cache."""
        model = _MixedLM(layers=9, period=3)
        prompt = torch.tensor([[4, 9, 2]])
        expected = model.decode(prompt, 6)
        with LocalCluster(num_workers=2, device=Backend.CPU):
            costs = densor.measure_placement(model, max_tokens=64, prompt_tokens=20)
            gc.collect()
            self.assertEqual(len(densor.RUNTIME._storages), 0)
            self.assertEqual(costs.blocks.layer_kinds, (0, 1, 0) * 3)
            self.assertEqual((costs.cache_token_bytes, costs.other_kinds[0].cache_token_bytes), (0, 2 * 16 * 4))
            self.assertEqual(costs.other_kinds[0].layer_bytes, costs.blocks.layer_bytes[1])
            # Three test models for the layers with a state, and one for the attention layers.
            self.assertEqual([(s.layers, s.other_layers) for s in costs.prompt_samples[-2:]], [(0, (1,)), (0, (1,))])
            self.assertEqual(len(costs.prompt_samples), 4 * 2)
            self.assertEqual({s.tokens for s in costs.samples if sum(s.other_layers)}, {16, 64})
            for c in costs.workers:
                assert c.prompt is not None
                self.assertEqual([len(v) for v in (c.other_layer_ms, c.other_layer_token_ms, c.prompt.other_layer_ms)], [1, 1, 1])
            plan = costs.predict([(1, 4), (0, 5)])
            placed: Any = apply_heterogeneous_dispatch(_MixedLM(layers=9, period=3), plan.device_map)
            with densor.RUNTIME.whole_tensors(1):
                self.assertEqual(placed.decode(prompt, 6), expected)

    def test_a_layer_that_does_not_run_gives_the_length(self) -> None:
        """A model reads the length from the first cache entry, and the first layer does not run in each test."""
        model: Any = _PositionLM(positions=256)
        model.config.num_hidden_layers = 9
        model.model.layers = torch.nn.ModuleList(_OtherLayer(16, 0) if i == 0 else _Layer(16, i) for i in range(9))
        starts: list[int] = []
        real = placement._time_steps

        def _spy(*args: Any) -> list[StageSample]:
            """Remember the length that the model reads at the first step.

            Args:
                args: Arguments of the measurement.

            Returns:
                Samples.
            """
            starts.append(int(args[2].layers[0].keys.shape[2]))
            return real(*args)

        with LocalCluster(num_workers=1, device=Backend.CPU), mock.patch.object(placement, "_time_steps", _spy):
            costs = densor.measure_placement(model, max_tokens=64)
        self.assertEqual(costs.blocks.layer_kinds, (1, *[0] * 8))
        self.assertEqual(starts, [16, 64] * 3)

    def test_model_that_cannot_run_without_values(self) -> None:
        """The planner finds what the layers return with a run on a worker."""

        class _CheckLM(_MixedLM):
            """Model that reads the token numbers before the layers."""

            def forward(self, input_ids: torch.Tensor, cache: Any = None, use_cache: bool = True) -> Any:
                """Compute logits.

                Args:
                    input_ids: Token IDs.
                    cache: Cache of all layers, or ``None`` for a new one.
                    use_cache: Unused.

                Returns:
                    Object with ``logits`` and ``cache``.

                Raises:
                    ValueError: If a token number is not valid.
                """
                if cache is None and int(input_ids.min()) < 0:
                    raise ValueError("A token number is negative")
                return super().forward(input_ids, cache, use_cache)

        with LocalCluster(num_workers=2, device=Backend.CPU), self.assertLogs("densor.placement", "WARNING"):
            costs = densor.measure_placement(_CheckLM(layers=9, period=3), max_tokens=8)
            gc.collect()
            self.assertEqual(len(densor.RUNTIME._storages), 0)
        self.assertEqual(costs.blocks.layer_kinds, (0, 1, 0) * 3)
        self.assertEqual(costs.other_kinds[0].cache_token_bytes, 2 * 16 * 4)

    def test_a_window_limits_only_its_own_kind(self) -> None:
        """Layers without a window are measured with a long cache, also when another kind has a window."""
        model: Any = _WindowLM(["full_attention"] * 8 + ["sliding_attention"] * 4, 128)
        for idx in range(8, 12):
            model.model.layers[idx] = _OtherLayer(16, idx)
        with LocalCluster(num_workers=1, device=Backend.CPU):
            costs = densor.measure_placement(model, max_tokens=512)
        self.assertEqual({s.tokens for s in costs.samples if s.layers}, {16, 512})
        self.assertEqual({s.tokens for s in costs.samples if sum(s.other_layers)}, {16, 80})

    def test_model_that_returns_no_cache(self) -> None:
        """The planner creates the cache, or tells the user what to do."""

        class _NoCacheLM(_TinyLM):
            """Model that does not return its cache."""

            def forward(self, input_ids: torch.Tensor, cache: Any = None, use_cache: bool = True) -> Any:
                """Compute logits.

                Args:
                    input_ids: Token IDs.
                    cache: Cache of all layers, or ``None`` for a new one.
                    use_cache: Unused.

                Returns:
                    Object with ``logits``.
                """
                return SimpleNamespace(logits=super().forward(input_ids, cache, use_cache).logits)

        library = SimpleNamespace(DynamicCache=lambda config: _Cache(config.num_hidden_layers))
        with LocalCluster(num_workers=1, device=Backend.CPU):
            with mock.patch("densor.placement.importlib.import_module", return_value=library):
                costs = densor.measure_placement(_NoCacheLM(layers=2), max_tokens=8)
                self.assertEqual(costs.cache_token_bytes, 2 * 16 * 4)
            with (
                mock.patch("densor.placement.importlib.import_module", side_effect=ImportError("no library")),
                self.assertRaisesRegex(RuntimeError, "cannot measure _NoCacheLM: the model returns no cache. Give a device_map"),
            ):
                densor.measure_placement(_NoCacheLM(layers=2), max_tokens=8)

    def test_plan_with_a_prompt(self) -> None:
        """One prompt of the wanted length runs in each test model, and the plan has its time."""
        with LocalCluster(num_workers=2, device=Backend.CPU):
            costs = densor.measure_placement(_TinyLM(), max_tokens=64, prompt_tokens=100)
            self.assertEqual((costs.prompt_tokens, len(costs.prompt_samples)), (100, 6))
            self.assertEqual([s.message_ms is None for s in costs.prompt_samples], [True, False] * 3)
            self.assertTrue(all(s.run_ms > 0 and s.step_bytes > 0 for s in costs.prompt_samples))
            plan = costs.plan(prompt_tokens=100, new_tokens=8)
            assert plan.prompt_ms is not None and plan.total_ms is not None
            self.assertGreater(plan.prompt_ms, 0.0)
            self.assertAlmostEqual(plan.total_ms, plan.prompt_ms + 7 * plan.step_ms, places=6)
            with self.assertRaisesRegex(ValueError, "max_tokens is 10"):
                densor.plan_placement(_TinyLM(), prompt_tokens=8, new_tokens=8, max_tokens=10)

    def test_each_test_model_runs_a_new_prompt_length(self) -> None:
        """A slower first run is in all samples."""
        shapes: list[int] = []
        real = placement._time_prompt

        def _spy(*args: Any) -> list[PromptSample]:
            """Remember the length of the prompt.

            Args:
                args: Arguments of the measurement.

            Returns:
                Samples.
            """
            shapes.append(int(args[3].shape[1]))
            return real(*args)

        with LocalCluster(num_workers=2, device=Backend.CPU), mock.patch.object(placement, "_time_prompt", _spy):
            densor.measure_placement(_TinyLM(), max_tokens=64, prompt_tokens=100)
            self.assertEqual(shapes, [17, 102, 18, 101, 19, 100])
            shapes.clear()
            densor.measure_placement(_TinyLM(), max_tokens=64, prompt_tokens=8)
            self.assertEqual(shapes, [10, 9, 8])

    def test_longer_prompt_is_on_a_line(self) -> None:
        """The fixed part of the time does not grow with the prompt."""
        short = PromptSample(0, 2, True, 50.0 + 20, 30.0 + 2, 200)
        long = PromptSample(0, 2, True, 50.0 + 100, 30.0 + 10, 1000)
        found = placement._longer_prompt(short, long, (1000 - 20) / (100 - 20))
        self.assertAlmostEqual(found.run_ms, 1050.0)
        self.assertAlmostEqual(found.message_ms or 0.0, 130.0)
        self.assertEqual(found.step_bytes, 10000)

    def test_little_memory_for_a_prompt(self) -> None:
        """A worker without space for a prompt gives an error with its name, and not a wrong time."""
        model = _TinyLM()
        blocks = model_blocks(model)
        size = max(blocks.first_bytes, blocks.last_bytes) + 2 * blocks.layer_bytes[0]
        with LocalCluster(num_workers=2, device=Backend.CPU):
            with self.assertRaisesRegex(RuntimeError, "judge-cpu-1 has too little"):
                densor.measure_placement(model, max_tokens=8, prompt_tokens=1000, max_memory={0: None, 1: size + 40_000})
            with self.assertRaisesRegex(ValueError, "256 positions"):
                densor.measure_placement(_PositionLM(positions=256), max_tokens=8, prompt_tokens=257)

    def test_each_kind_limits_the_prompt(self) -> None:
        """A kind with a cache gets a shorter prompt than a kind without one, and stays inside the free memory."""
        limit = 3_500_000
        used: list[tuple[int, int]] = []
        real = placement._time_prompt

        def _spy(*args: Any) -> list[PromptSample]:
            """Remember the length of the prompt and the memory that it needs.

            Args:
                args: Arguments of the measurement.

            Returns:
                Samples.
            """
            found = real(*args)
            used.append((int(args[3].shape[1]), found[0].step_bytes + args[4][0]))
            return found

        model = _MixedLM(layers=9, period=3)
        with LocalCluster(num_workers=1, device=Backend.CPU), mock.patch.object(placement, "_time_prompt", _spy):
            with self.assertLogs("densor.placement", "WARNING"):
                costs = densor.measure_placement(model, max_tokens=16, prompt_tokens=1000, batch_size=4, max_memory={0: limit})
        # Two test models of the layers with a state, and then one of the attention layers.
        lengths = [length for length, _bytes in used]
        self.assertEqual(lengths[:5], [17, 1002, 18, 1001, 19])
        self.assertLess(lengths[5], 1000)
        self.assertLess(max(size for _length, size in used), limit)
        self.assertEqual(costs.prompt_tokens, 1000)

    def test_free_memory_of_the_smallest_stage(self) -> None:
        """The long cache fits next to the weights of each stage."""
        model = _TinyLM()
        blocks = model_blocks(model)
        spare: list[int] = []
        real = placement._time_stages

        def _spy(*args: Any) -> Any:
            """Remember the free memory for each layer.

            Args:
                args: Arguments of the measurement.

            Returns:
                Samples and sizes.
            """
            spare.append(args[5])
            return real(*args)

        small = max(blocks.first_bytes, blocks.last_bytes) + 5 * blocks.layer_bytes[0]
        with LocalCluster(num_workers=2, device=Backend.CPU), mock.patch.object(placement, "_time_stages", _spy):
            densor.measure_placement(model, max_tokens=8, max_memory={0: "1MiB", 1: small})
        # The small worker has 4 layers in one test model, so one layer is free for 4 of them.
        self.assertEqual(spare, [blocks.layer_bytes[0] // 4] * 3)

    def test_position_table_limits_the_long_cache(self) -> None:
        """The measured steps stay inside the positions of the model."""
        model: Any = _PositionLM(positions=256)
        with LocalCluster(num_workers=1, device=Backend.CPU):
            for max_tokens in (256, 2048):
                costs = densor.measure_placement(model, max_tokens=max_tokens)
                self.assertEqual({s.tokens for s in costs.samples}, {16, 224})

    def test_early_norm_with_a_buffer(self) -> None:
        """A buffer with values does not stop the run that finds the order."""
        model: Any = _PositionLM(positions=64)
        parts = model.model._modules
        model.model._modules = {"embed": parts["embed"], "norm": parts["norm"], "layers": parts["layers"]}
        with LocalCluster(num_workers=1, device=Backend.CPU), self.assertNoLogs("densor.placement", "WARNING"):
            costs = densor.measure_placement(model, max_tokens=8)
        self.assertEqual(costs.blocks.last, ("model.norm", "head"))
        self.assertTrue(all(b.device.type == Backend.CPU for b in model.buffers()))

    def test_sliding_windows(self) -> None:
        """No window becomes full during the measured steps, and the samples have the real length of the cache."""
        slide, full = "sliding_attention", "full_attention"

        def _no_steps(*args: Any) -> list[StageSample]:
            """Return a sample without running a step."""
            return [StageSample(0, len(args[3][0].layers), True, 1.0, 1.0, args[5], 1)]

        cases: list[tuple[list[str], int, set[int]]] = [
            ([slide] * 2, 49, {16}),
            ([slide] * 2, 200, {16, 160}),
            ([slide, slide, full, full], 20, {16, 256}),
        ]
        with LocalCluster(num_workers=2, device=Backend.CPU):
            # The mask of a full window moves from the first worker to the second one.
            costs = densor.measure_placement(_WindowLM([slide] * 2, 20), max_tokens=256)
            self.assertEqual({s.tokens for s in costs.samples}, {19})
            for types, window, lengths in cases:
                with self.subTest(types=types, window=window), mock.patch("densor.placement._time_steps", _no_steps):
                    costs = densor.measure_placement(_WindowLM(types, window), max_tokens=256, max_memory={0: None})
                    self.assertEqual({s.tokens for s in costs.samples}, lengths)
                    self.assertEqual(costs.blocks.layer_windows, tuple(window if t == slide else None for t in types))
                    self.assertEqual(costs.cache_token_bytes, 2 * 16 * 4)

    def test_calculated_buffer_next_to_a_weight(self) -> None:
        """A buffer that the model calculates gets its value, and the weight of the same module stays random."""
        model: Any = _TinyLM(layers=1)

        def _init(module: torch.nn.Module) -> None:
            """Set the start values of a module.

            Args:
                module: Module of the model.
            """
            if isinstance(module, torch.nn.Embedding):
                torch.nn.init.zeros_(module.weight)
                assert isinstance(module.scale, torch.Tensor)
                torch.nn.init.constant_(module.scale, 4.0)

        # The function of the nearest part counts, because it uses the values of this part.
        model._init_weights = mock.Mock(side_effect=AttributeError("no hidden_size"))
        model.model._init_weights = _init
        model.model.embed.register_buffer("scale", torch.empty((), device=Backend.META), persistent=False)
        with LocalCluster(num_workers=1, device=Backend.CPU):
            device_map = dict.fromkeys(("model.embed", "model.layers.0", "model.norm", "head"), "densor:worker:0")
            placement._fill_weights(model, device_map)
            self.assertEqual(float(model.model.embed.scale), 4.0)
            self.assertGreater(float(model.model.embed.weight.cpu().std()), 0.0)

    def test_too_few_positions_is_an_error(self) -> None:
        """The measured steps do not run past the last position."""
        with LocalCluster(num_workers=1, device=Backend.CPU), self.assertRaisesRegex(ValueError, "47 positions"):
            densor.measure_placement(_PositionLM(positions=47), max_tokens=8)

    def test_limits_that_fit_into_the_host_memory(self) -> None:
        """Workers with limits work together when the RAM has space for both limits."""
        limits = {0: "6GiB", 1: "6GiB"}
        for free_gib, excludes in ((56, [(), ()]), (10, [(1,), (0,)])):
            ram = ((64 - free_gib) << 30, 64 << 30)
            with (
                self.subTest(free_gib=free_gib),
                mock.patch("densor.worker._query_host_ram", return_value=ram),
                LocalCluster(num_workers=2, device=Backend.CPU),
            ):
                costs = densor.measure_placement(_TinyLM(layers=2), max_memory=limits)
                self.assertEqual([c.excludes for c in costs.workers], excludes)

    def test_early_norm_with_a_value_in_a_buffer(self) -> None:
        """A model can read a value from a buffer in the run that finds the order."""
        model: Any = _FlagLM(layers=2)
        parts = model.model._modules
        model.model._modules = {"embed": parts["embed"], "norm": parts["norm"], "layers": parts["layers"]}
        model = placement._copy_without_weights(model)
        blocks = placement.model_blocks(model)
        self.assertIn("model.norm", blocks.first)
        self.assertTrue(placement._run_order(model, blocks)[0]["model.norm"])

    def test_many_light_layers_fit(self) -> None:
        """The memory of a step does not grow with the number of layers, also for layers with few operations."""
        model = _TinyLM(layers=30)
        with LocalCluster(num_workers=1, device=Backend.CPU):
            costs = densor.measure_placement(model, max_tokens=256)
            plan = costs.plan(max_tokens=256)
            placed: Any = apply_heterogeneous_dispatch(model, plan.device_map)
            with densor.RUNTIME.whole_tensors(0), torch.no_grad():
                out = placed(torch.randint(0, _VOCAB, (1, 200)))

                def _step(token: torch.Tensor) -> torch.Tensor:
                    """Decode one token.

                    Args:
                        token: Token IDs.

                    Returns:
                        Next token.
                    """
                    return placed(token, cache=out.cache).logits[:, -1].argmax(dim=-1).cpu()

                with StepReplay(_step) as step:
                    for number in range(12):
                        step.track_memory = True
                        step(torch.tensor([[number * 7 % _VOCAB]]))
                    self.assertTrue(step.replaying)
                    used = max(size for _worker, size in step.segment_bytes)
        found = costs.workers[0]
        self.assertLessEqual(used, 1.05 * (found.step_bytes + found.step_token_bytes * 256))

    def test_dtype_of_a_model_is_an_error(self) -> None:
        """The planner does not ignore the argument."""
        with self.assertRaisesRegex(ValueError, "dtype"):
            densor.measure_placement(_TinyLM(layers=2), dtype=torch.bfloat16)

    def test_unusual_models(self) -> None:
        """Other parts of a model do not change which modules are the layers and where the last norm goes."""
        vision = _TinyLM(layers=12)
        vision.vision = torch.nn.ModuleList(torch.nn.Linear(16, 60) for _ in range(12))
        early_norm = _TinyLM()
        parts = early_norm.model._modules
        early_norm.model._modules = {"embed": parts["embed"], "norm": parts["norm"], "layers": parts["layers"]}
        extra = _TinyLM()
        extra.model.register_buffer("scale", torch.ones(3), persistent=False)
        extra.model.newline = torch.nn.Parameter(torch.ones(5))
        self.assertEqual(model_blocks(early_norm).first, ("model.embed", "model.norm"))
        with LocalCluster(num_workers=1, device=Backend.CPU):
            for name, model in (("vision", vision), ("early norm", early_norm), ("extra", extra)):
                with self.subTest(model=name):
                    plan = densor.plan_placement(model, max_tokens=8)
                    self.assertIn("model.layers.0", plan.device_map)
            costs = densor.measure_placement(early_norm)
            self.assertEqual(costs.blocks.last, ("model.norm", "head"))

    def test_planning_does_not_change_random_numbers(self) -> None:
        """A script with a seed gets the same numbers with and without the planner."""
        model = _TinyLM(layers=2)
        with LocalCluster(num_workers=1, device=Backend.CPU):
            torch.manual_seed(5)
            expected = torch.rand(3)
            torch.manual_seed(5)
            densor.measure_placement(model)
            torch.testing.assert_close(torch.rand(3), expected, rtol=0, atol=0)

    def test_small_worker_is_used(self) -> None:
        """A worker that cannot hold the embedding and the head together can still get layers."""
        model = _TinyLM(layers=10)
        blocks = model_blocks(model)
        layer = blocks.layer_bytes[0]
        # The small worker has space for the embedding, the head, and less than three layers.
        small = blocks.first_bytes + blocks.last_bytes + 3 * layer - 100
        with LocalCluster(num_workers=2, device=Backend.CPU):
            for limits in ({0: "1MiB", 1: small}, {0: small}, {0: 10, 1: small}):
                with self.subTest(limits=limits):
                    costs = densor.measure_placement(model, max_tokens=1, max_memory=limits)
                    self.assertEqual([c.worker for c in costs.workers], [w for w, limit in limits.items() if limit != 10])

    def test_local_workers_share_the_memory(self) -> None:
        """Workers on one host are not added, unless the user gives each one a limit."""
        ram = mock.patch("densor.worker._query_host_ram", return_value=(54 << 30, 64 << 30))
        with ram, LocalCluster(num_workers=2, device=Backend.CPU):
            costs = densor.measure_placement(_TinyLM(layers=2))
            self.assertEqual([c.excludes for c in costs.workers], [(1,), (0,)])
            costs = densor.measure_placement(_TinyLM(layers=2), max_memory={0: "1MiB", 1: "1MiB"})
            self.assertEqual([c.excludes for c in costs.workers], [(), ()])
            with self.assertLogs("densor.placement", "WARNING"):
                costs = densor.measure_placement(_TinyLM(layers=2), max_memory={0: "4TiB", 1: "4TiB"})
            self.assertEqual([c.excludes for c in costs.workers], [(1,), (0,)])

    def test_offloaded_model(self) -> None:
        """A model with layers on disk can be planned again."""
        model: Any = _TinyLM()
        with LocalCluster(num_workers=1, device=Backend.CPU), tempfile.TemporaryDirectory() as folder:
            device_map = {"": "densor:worker:0", "model.layers.0": "disk"}
            apply_heterogeneous_dispatch(model, device_map, offload_dir=folder)
            plan = densor.plan_placement(model, max_tokens=8)
            self.assertEqual(len(plan.stages), 1)

    def test_fp8_embedding(self) -> None:
        """Weights with FP8 values are random too, so replay can follow the token."""
        model: Any = _TinyLM(layers=2)
        model.model.embed = DensorFP8Embedding(_VOCAB, 16)
        with LocalCluster(num_workers=1, device=Backend.CPU):
            self.assertEqual(len(densor.plan_placement(model, max_tokens=8).stages), 1)

    def test_memory_limits(self) -> None:
        """Limits select the workers, and a limit that is too small is an error."""
        model = _TinyLM()
        with LocalCluster(num_workers=2, device=Backend.CPU):
            plan = densor.plan_placement(model, max_tokens=8, max_memory={1: "1MiB"})
            self.assertEqual([stage.worker for stage in plan.stages], [1])
            name = densor.RUNTIME._get_cluster().workers[0].name
            free = free_fast_memory(densor.cluster_info()[0])
            with self.assertLogs("densor.placement", "WARNING"):
                costs = densor.measure_placement(model, max_memory={name: "4TiB"})
            self.assertLess(costs.workers[0].capacity_bytes, 2 * free)
            with self.assertRaisesRegex(RuntimeError, "enough free fast memory"):
                densor.plan_placement(model, max_memory={0: 10, "densor:worker:1": 10})
            with self.assertRaisesRegex(ValueError, "not a densor worker"):
                densor.plan_placement(model, max_memory={"cuda:0": "1GiB"})

    def test_a_model_that_cannot_run_is_an_error(self) -> None:
        """The error names the model and the reason, also when the text of the reason is only a key."""
        with (
            LocalCluster(num_workers=1, device=Backend.CPU),
            mock.patch("densor.placement._time_steps", side_effect=KeyError("full_attention")),
            self.assertRaisesRegex(RuntimeError, "cannot measure _TinyLM: KeyError: 'full_attention'. Give a device_map"),
        ):
            densor.measure_placement(_TinyLM(layers=2), max_tokens=8)

    def test_an_operation_that_always_fails_is_one_error(self) -> None:
        """The first error of a worker reaches the caller with the advice, and no later error replaces it."""
        library = "TypeError: BFloat16 is not supported"
        for count in (1, 2):
            with self.subTest(workers=count), LocalCluster(num_workers=count, device=Backend.CPU):
                with _failing_attention(TypeError("BFloat16 is not supported")):
                    with self.assertRaisesRegex(RuntimeError, f"cannot measure _TinyLM: .*(?s:{library}.*)Give a device_map") as caught:
                        densor.measure_placement(_TinyLM(layers=8), max_tokens=8)
                self.assertIsInstance(caught.exception.__cause__, densor.WorkerError)
                # No error waits for the next operation of the caller.
                densor.RUNTIME.synchronize()

    def test_errors_of_the_memory_and_the_connection_keep_their_type(self) -> None:
        """These errors say nothing about the model, so the planner does not change them."""
        errors = (torch.OutOfMemoryError("CUDA out of memory"), HostMemoryError("no free RAM"), ConnectionError("reset"))
        with LocalCluster(num_workers=1, device=Backend.CPU):
            for error in errors:
                with self.subTest(error=type(error).__name__), _failing_attention(error):
                    with self.assertRaisesRegex(densor.WorkerError, type(error).__name__):
                        densor.measure_placement(_TinyLM(layers=2), max_tokens=8)
            for error in (ConnectionError("closed"), MemoryError(), torch.OutOfMemoryError("full")):
                with (
                    self.subTest(controller=type(error).__name__),
                    mock.patch("densor.placement._time_steps", side_effect=error),
                    self.assertRaises(type(error)),
                ):
                    densor.measure_placement(_TinyLM(layers=2), max_tokens=8)

    def test_a_model_without_replay_is_an_error_and_frees_its_memory(self) -> None:
        """The reason of the replay reaches the caller."""
        with (
            LocalCluster(num_workers=1, device=Backend.CPU),
            mock.patch("densor.replay.build_trace", side_effect=_no_trace),
        ):
            with self.assertRaisesRegex(RuntimeError, "cannot measure _TinyLM: .*no rule fits. Give a device_map"):
                try:
                    densor.measure_placement(_TinyLM(layers=2))
                except RuntimeError:
                    # The memory is free while the error is still alive.
                    gc.collect()
                    self.assertEqual(len(densor.RUNTIME._storages), 0)
                    raise


if __name__ == "__main__":
    unittest.main()
