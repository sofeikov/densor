"""Tests for the choice of a layer split from measured costs."""

from __future__ import annotations

import gc
import itertools
import random
import unittest
from types import SimpleNamespace
from typing import Any
from unittest import mock

import torch
import torch.nn.functional as F

import densor
from densor.enums import Backend
from densor.hf_placement import apply_heterogeneous_dispatch
from densor.judge.cluster import LocalCluster
from densor.placement import (
    ModelBlocks,
    PlacementCosts,
    StageSample,
    WorkerCosts,
    _probe_orders,
    free_fast_memory,
    model_blocks,
    solve_worker_costs,
)
from densor.replay import TraceMismatchError

_VOCAB = 53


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
        entry = cache.layers[self.layer_idx]
        first = entry.keys is None
        entry.keys = k if first else torch.cat([entry.keys, k], dim=2)
        entry.values = v if first else torch.cat([entry.values, v], dim=2)
        attended = F.scaled_dot_product_attention(q, entry.keys, entry.values, is_causal=first)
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
            cache = SimpleNamespace(layers=[SimpleNamespace(keys=None, values=None) for _ in range(count)])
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


def _best_by_enumeration(costs: PlacementCosts, max_tokens: int) -> float | None:
    """Try all splits.

    Args:
        costs: Problem.
        max_tokens: Longest sequence.

    Returns:
        Shortest step time of a split that fits, or ``None``.
    """
    total = len(costs.blocks.layers)
    capacity = {w.worker: w.capacity_bytes for w in costs.workers}
    best: float | None = None
    for used in range(1, len(costs.workers) + 1):
        for order in itertools.permutations(capacity, used):
            for counts in itertools.product(range(total + 1), repeat=used):
                if sum(counts) != total or 0 in counts[1:-1]:
                    continue
                plan = costs.predict(list(zip(order, counts, strict=True)), max_tokens=max_tokens)
                fits = all(stage.used_bytes <= capacity[stage.worker] for stage in plan.stages)
                if fits and (best is None or plan.step_ms < best):
                    best = plan.step_ms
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

    def test_cache_and_tied_weights_count(self) -> None:
        """A longer sequence needs more memory, and a tied head on the same worker needs no copy."""
        blocks = ModelBlocks(("embed",), ("l.0", "l.1"), ("head",), 50, (100, 100), 50, shared_bytes=50)
        fast = WorkerCosts(0, "fast", 270, 0.0, 1.0, 0.0, 0.0)
        slow = WorkerCosts(1, "slow", 1000, 0.0, 9.0, 0.0, 0.0)
        costs = PlacementCosts(blocks, (fast, slow), 100, cache_token_bytes=1)
        self.assertEqual([s.name for s in costs.plan(max_tokens=10).stages], ["fast"])
        self.assertEqual({s.name for s in costs.plan(max_tokens=20).stages}, {"fast", "slow"})
        self.assertEqual(costs.predict([("fast", 2)], max_tokens=0).stages[0].used_bytes, 250)
        with self.assertRaisesRegex(ValueError, "2 layers"):
            costs.predict([("fast", 1)])
        with self.assertRaisesRegex(ValueError, "not measured"):
            costs.predict([("other", 2)])

    def test_measured_stages_give_the_costs(self) -> None:
        """The test models separate the stage, the layer, and the head of each worker."""
        for count in range(2, 7):
            truth = {w: (2.0 + w, 0.5 * (w + 1), 3.0 - 0.4 * w) for w in range(count)}
            samples: list[StageSample] = []
            for split in _probe_orders(list(range(count)), 2, 6):
                self.assertEqual(sorted(w for w, _n in split), list(range(count)))
                for pos, (w, layers) in enumerate(split):
                    stage, layer, head = truth[w]
                    last = pos == count - 1
                    samples.append(StageSample(w, layers, last, stage + layers * layer + head * last, 1.5))
            for w, expected in truth.items():
                found = solve_worker_costs([s for s in samples if s.worker == w])
                with self.subTest(count=count, worker=w):
                    for a, b in zip(found, (*expected, 1.5), strict=True):
                        self.assertAlmostEqual(a, b, places=6)

    def test_free_memory(self) -> None:
        """A budget is the limit. Without a budget, other programs on a shared memory count too."""
        cuda = {"backend": Backend.CUDA, "vram_budget": 100, "tier0_total": 160, "tier0_shard_bytes": 30}
        self.assertEqual(free_fast_memory(cuda), 70)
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


def _no_trace(_steps: Any) -> None:
    """Reject the recorded steps.

    Args:
        _steps: Recorded steps.

    Raises:
        TraceMismatchError: Always.
    """
    raise TraceMismatchError("no rule fits")


class PlacementMeasurementTests(unittest.TestCase):
    """Tests with local workers."""

    def test_plan_runs_with_the_same_tokens(self) -> None:
        """The plan of a real measurement places the model, and the tokens do not change."""
        model = _TinyLM()
        prompt = torch.tensor([[4, 9, 2]])
        expected = model.decode(prompt, 6)
        with LocalCluster(num_workers=2, device=Backend.CPU):
            costs = densor.measure_placement(model)
            gc.collect()
            self.assertEqual(len(densor.RUNTIME._storages), 0)
            self.assertTrue(all(p.device.type == Backend.CPU for p in model.parameters()))
            self.assertEqual(costs.cache_token_bytes, 2 * 16 * 4)
            self.assertEqual(len(costs.samples), 6)
            self.assertTrue(all(s.run_ms > 0 and s.message_ms > 0 for s in costs.samples))

            split = costs.predict([(1, 2), (0, 3)])
            self.assertEqual(split.device_map["model.embed"], "densor:worker:1")
            self.assertEqual(split.device_map["head"], "densor:worker:0")
            for plan in (split, costs.plan(max_tokens=32)):
                placed: Any = apply_heterogeneous_dispatch(_TinyLM(), plan.device_map)
                with densor.RUNTIME.whole_tensors(plan.stages[0].worker):
                    self.assertEqual(placed.decode(prompt, 6), expected)

    def test_memory_limits(self) -> None:
        """Limits select the workers, and a limit that is too small is an error."""
        model = _TinyLM()
        with LocalCluster(num_workers=2, device=Backend.CPU):
            plan = densor.plan_placement(model, max_tokens=8, max_memory={1: "1MiB"})
            self.assertEqual([stage.worker for stage in plan.stages], [1])
            with self.assertRaisesRegex(RuntimeError, "enough free fast memory"):
                densor.plan_placement(model, max_memory={0: 10, "densor:worker:1": 10})
            with self.assertRaisesRegex(ValueError, "not a densor worker"):
                densor.plan_placement(model, max_memory={"cuda:0": "1GiB"})

    def test_a_model_without_replay_is_an_error_and_frees_its_memory(self) -> None:
        """The reason of the replay reaches the caller."""
        with (
            LocalCluster(num_workers=1, device=Backend.CPU),
            mock.patch("densor.replay.build_trace", side_effect=_no_trace),
        ):
            with self.assertRaisesRegex(RuntimeError, "no rule fits"):
                densor.measure_placement(_TinyLM(layers=2))
            gc.collect()
            self.assertEqual(len(densor.RUNTIME._storages), 0)


if __name__ == "__main__":
    unittest.main()
