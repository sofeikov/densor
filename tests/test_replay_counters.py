"""Tests for replayed steps whose sequence length grows by a different number each time."""

from __future__ import annotations

import copy
import json
import random
import unittest
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any
from unittest import mock

import torch
import torch.nn.functional as F

import densor
from densor.client import ClusterClient
from densor.enums import Backend, RpcCommand
from densor.hf_placement import apply_heterogeneous_dispatch
from densor.judge.cluster import LocalCluster
from densor.replay import RecordedStep, TraceCache, TraceMismatchError, _Counters, build_trace, rebase_trace

_VOCAB = 61
_GUESSES = 3


def _rotate(x: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of values, as a rotary embedding does.

    Args:
        x: Tensor with an even last dimension.

    Returns:
        Rotated tensor.
    """
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


class _Layer(torch.nn.Module):
    """Attention layer with two heads and a rotary embedding."""

    def __init__(self, dim: int) -> None:
        """Create the layer.

        Args:
            dim: Hidden size.
        """
        super().__init__()
        self.q: torch.nn.Linear = torch.nn.Linear(dim, dim)
        self.k: torch.nn.Linear = torch.nn.Linear(dim, dim)
        self.v: torch.nn.Linear = torch.nn.Linear(dim, dim)
        self.up: torch.nn.Linear = torch.nn.Linear(dim, dim, bias=False)

    def forward(
        self, x: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor, past: tuple[torch.Tensor, torch.Tensor] | None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Run the layer.

        Args:
            x: Hidden state ``[B, S, D]``.
            pos: Angles ``[S, D / 2]``.
            mask: Attention mask ``[S, T]``.
            past: Cut keys and values.

        Returns:
            Hidden state and the new cache.
        """
        q, k, v = (f(x).view(x.shape[0], x.shape[1], 2, -1).transpose(1, 2) for f in (self.q, self.k, self.v))
        q, k = (t * torch.cos(pos) + _rotate(t) * torch.sin(pos) for t in (q, k))
        # As in transformers, the cache of the prompt is contiguous too.
        k, v = (torch.cat([old, new], dim=2) for old, new in zip(past or (k[:, :, :0], v[:, :, :0]), (k, v), strict=True))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + out.transpose(1, 2).reshape(x.shape)
        return x + F.silu(self.up(x)), (k, v)


class _Decoder(torch.nn.Module):
    """Small language model with a cache that can be cut."""

    def __init__(self) -> None:
        """Create the model with fixed weights."""
        super().__init__()
        torch.manual_seed(5)
        self.embed: torch.nn.Embedding = torch.nn.Embedding(_VOCAB, 16)
        self.layers: torch.nn.ModuleList = torch.nn.ModuleList(_Layer(16) for _ in range(2))
        self.head: torch.nn.Linear = torch.nn.Linear(16, _VOCAB, bias=False)
        self.cache: list[tuple[torch.Tensor, torch.Tensor] | None] = [None, None]

    def crop(self, count: int) -> None:
        """Remove the last tokens of the cache.

        Args:
            count: Number of tokens.
        """
        if count:
            self.cache = [(k[:, :, :-count], v[:, :, :-count]) for k, v in (kv for kv in self.cache if kv is not None)]

    def forward(self, ids: torch.Tensor, start: int) -> torch.Tensor:
        """Compute logits and add the tokens to the cache.

        Args:
            ids: Token IDs ``[B, S]``.
            start: Number of tokens in the cache.

        Returns:
            Logits ``[B, S, V]``.
        """
        end = start + ids.shape[1]
        pos = torch.arange(start, end, device=ids.device)
        mask = pos[:, None] >= torch.arange(end, device=ids.device)[None]
        angles = pos.to(torch.float32)[:, None] * (torch.arange(1, 9, device=ids.device).to(torch.float32) * 0.12)[None]
        x = self.embed(ids)
        for i, layer in enumerate(self.layers):
            x, self.cache[i] = layer(x, angles, mask, self.cache[i])
        return self.head(x)


class _Loop:
    """Loop that gives the model tokens and then cuts some of them, as speculative decoding does."""

    def __init__(self, model: Any, device: str, prompt: int, batch: int = 1) -> None:
        """Read a prompt.

        Args:
            model: Language model.
            device: Device of the token IDs.
            prompt: Number of tokens in the prompt.
            batch: Batch size.
        """
        self.model: Any = model
        self.device: str = device
        self.length: int = prompt
        self.physical: int = prompt
        self.calls: int = 0
        self.batch: int = batch
        with torch.no_grad(), densor.RUNTIME.whole_tensors(0):
            ids = torch.arange(prompt * batch).view(batch, prompt) % _VOCAB
            model.cache = [None, None]
            model(ids.to(device), 0).cpu()

    def step(self, tokens: torch.Tensor, length: int, physical: int) -> torch.Tensor:
        """Cut the cache and run the tokens.

        Args:
            tokens: Token IDs ``[B, K + 1]``.
            length: Valid tokens in the cache.
            physical: Tokens in the cache before the cut.

        Returns:
            Logits on the CPU.
        """
        self.calls += 1
        with torch.no_grad(), densor.RUNTIME.whole_tensors(0):
            self.model.crop(physical - length)
            return self.model(tokens.to(self.device), length).cpu()

    def run(self, step: Callable[..., torch.Tensor], accepted: Sequence[int], *, seed: int = 0) -> list[torch.Tensor]:
        """Run several steps.

        Args:
            step: Step function that takes ``counters``.
            accepted: Number of tokens that stay in the cache after each step.
            seed: Seed of the tokens.

        Returns:
            Logits of each step.
        """
        generator = torch.Generator().manual_seed(seed)
        out = []
        for count in accepted:
            tokens = torch.randint(0, _VOCAB, (self.batch, _GUESSES + 1), generator=generator)
            out.append(step(tokens, counters=(self.length, self.physical)))
            self.physical = self.length + _GUESSES + 1
            self.length += count
        return out


def _plain(loop: _Loop) -> Callable[..., torch.Tensor]:
    """Return the step of a loop with the call form of ``StepReplay``.

    Args:
        loop: Loop on the CPU.

    Returns:
        Function that takes ``counters``.
    """
    return lambda tokens, counters: loop.step(tokens, *counters)


def _placed(model: _Decoder) -> _Decoder:
    """Place a copy of the model on two workers.

    Args:
        model: CPU model.

    Returns:
        Placed model.
    """
    device_map = {"embed": "densor:worker:0", "layers.0": "densor:worker:0", "layers.1": "densor:worker:1", "head": "densor:worker:1"}
    placed = apply_heterogeneous_dispatch(copy.deepcopy(model), device_map)
    assert isinstance(placed, _Decoder)
    return placed


def _accepted(count: int, seed: int) -> list[int]:
    """Choose random numbers of accepted tokens.

    Args:
        count: Number of steps.
        seed: Seed.

    Returns:
        Values from 1 to ``K + 1``.
    """
    rng = random.Random(seed)
    return [rng.randint(1, _GUESSES + 1) for _ in range(count)]


class CounterReplayTests(unittest.TestCase):
    """End-to-end tests on CPU workers."""

    def _check(self, got: list[torch.Tensor], want: list[torch.Tensor]) -> None:
        """Compare the results of all steps.

        Args:
            got: Results from densor.
            want: Results from plain CPU torch.
        """
        self.assertEqual(len(got), len(want))
        for number, (a, b) in enumerate(zip(got, want, strict=True)):
            with self.subTest(step=number):
                torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)

    def test_random_cuts_match_the_cpu(self) -> None:
        """Steps with random cuts replay with one message for each segment and with direct kernels."""
        model = _Decoder()
        sent: list[dict[str, Any]] = []
        original = ClusterClient.call_rpc

        def _spy(self: ClusterClient, items: list[Any], **kw: Any) -> Any:
            """Record the messages of replayed steps."""
            sent.extend(req for _, req, _ in items if req["cmd"] == RpcCommand.REPLAY_RUN)
            return original(self, items, **kw)

        with LocalCluster(num_workers=2, device=Backend.CPU) as cluster:
            placed = _placed(model)
            for seed, batch in ((1, 1), (2, 2)):
                accepted = _accepted(30, seed)
                self.assertEqual(set(accepted), {1, 2, 3, 4})
                cpu = _Loop(model, "cpu", 9, batch)
                loop = _Loop(placed, "densor:0", 9, batch)
                sent.clear()
                with densor.StepReplay(loop.step) as step, mock.patch.object(ClusterClient, "call_rpc", _spy):
                    self._check(loop.run(step, accepted), cpu.run(_plain(cpu), accepted))
                    assert step._trace is not None, step.reason
                    self.assertLessEqual(loop.calls, 7)
                    self.assertEqual(len(sent), len(step._trace.segments) * (30 - loop.calls))
                    self.assertTrue(all(len(req["advance"]) == 2 for req in sent))
                    commands = [c for w in cluster.workers for t in w.replay_traces.values() for s in t.segments.values() for c in s.commands]
                    viewed = [c.kernel for c in commands if c.req.get("out_view") is not None]
                    self.assertGreaterEqual(len(viewed), 12)
                    self.assertNotIn(None, viewed)

    def test_counters_must_vary(self) -> None:
        """Replay starts only when the counters give one answer, and the results are right in all cases."""
        model = _Decoder()
        with LocalCluster(num_workers=2, device=Backend.CPU):
            placed = _placed(model)
            # The accepted tokens, the cut before the first step, the counters that never change, and the
            # most recorded steps: the same cut in each step, no cut, a fixed counter, and a late change.
            cases: list[tuple[list[int], int, int, int | None]] = [
                ([1] * 8, 3, 0, None),
                ([4] * 8, 0, 0, None),
                ([1, 3, 2, 4, 1, 2, 3, 4], 0, 1, None),
                ([2] * 5 + [1, 4, 3, 1, 2], 2, 0, 8),
            ]
            for accepted, cut, fixed, recorded in cases:
                with self.subTest(accepted=accepted, fixed=fixed):
                    cpu, loop = _Loop(model, "cpu", 9), _Loop(placed, "densor:0", 9)
                    cpu.length = loop.length = 9 - cut
                    with densor.StepReplay(lambda tokens, a, b, *_rest, _loop=loop: _loop.step(tokens, a, b)) as step:

                        def _step(tokens: torch.Tensor, counters: tuple[int, int], _step: Any = step, _fixed: int = fixed) -> torch.Tensor:
                            """Add counters that never change."""
                            return _step(tokens, counters=(*counters, *([7] * _fixed)))

                        self._check(loop.run(_step, accepted), cpu.run(_plain(cpu), accepted))
                        if recorded is None:
                            self.assertFalse(step.replaying)
                            self.assertRegex(str(step.reason), "do not vary enough")
                        else:
                            self.assertTrue(step.replaying)
                            self.assertLessEqual(loop.calls, recorded)

    def test_numbers_that_do_not_follow_the_counters(self) -> None:
        """A number that is not a sum of whole multiples of the counters keeps the step in Python."""
        with LocalCluster(num_workers=1, device=Backend.CPU):
            data = torch.arange(200.0).to("densor:0")
            calls = [0]

            def _square(n: int) -> torch.Tensor:
                """Read the row of a square."""
                return (data[n * n : n * n + 2] * 2).cpu()

            def _half(n: int) -> torch.Tensor:
                """Read the row of a half."""
                return (data[n // 2 : n // 2 + 2] * 2).cpu()

            def _calls(_n: int) -> torch.Tensor:
                """Read the row of the number of calls."""
                calls[0] += 1
                return (data[calls[0] : calls[0] + 2] * 2).cpu()

            def _upload(n: int) -> torch.Tensor:
                """Upload a position that is not linear."""
                return (data[:2] + torch.tensor([n * n, n]).to("densor:0")).cpu()

            def _linear(n: int) -> torch.Tensor:
                """Read a row and upload a position, both linear in the counter."""
                return (data[3 * n + 1 : 3 * n + 3] + torch.tensor([100 - 2 * n, 5]).to("densor:0")).cpu()

            values = [3, 4, 6, 9, 13, 2, 7, 5, 11, 8]
            for fn in (_square, _half, _calls, _upload, _linear):
                with self.subTest(fn=fn.__name__):
                    want = [fn(n).tolist() for n in values]
                    calls[0] = 0
                    with densor.StepReplay(fn) as step:
                        self.assertEqual([step(counters=(n,)).tolist() for n in values], want)
                        self.assertEqual(step.replaying, fn is _linear)

    def test_one_step_checks_the_rates(self) -> None:
        """A number that fits the equations but not one more different step does not start a replay."""
        with LocalCluster(num_workers=1, device=Backend.CPU):
            data = torch.arange(60.0).to("densor:0")

            def _product(a: int, b: int, c: int) -> int:
                """Return a number that is not linear."""
                return a * b + c

            def _sum(a: int, b: int, c: int) -> int:
                """Return a number that is linear."""
                return a + 2 * b + 3 * c

            def _square(a: int) -> int:
                """Return a number that is linear for each pair of counters."""
                return a * a

            three = [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (3, 4, 1), (5, 2, 3)]
            # The row, the counters, the largest number of recorded steps, and the first replayed step.
            cases: list[tuple[Callable[..., int], list[tuple[int, ...]], int, int | None]] = [
                (_product, three, 12, None),
                (_sum, three, 12, 5),
                (_sum, three, 4, 5),
                (_square, [(1,), (2,), (1,), (2,), (3,), (4,)], 12, None),
            ]
            for number, (row, calls, limit, first) in enumerate(cases):
                with self.subTest(case=number):
                    starts = []
                    with densor.StepReplay(lambda *n, _row=row: (data[_row(*n)] * 1).cpu(), max_record=limit) as step:
                        for counters in calls:
                            starts.append(step.replaying)
                            self.assertEqual(int(step(counters=counters)), row(*counters))
                    self.assertEqual(starts.index(True) if True in starts else None, first)

    def test_default_device_is_densor(self) -> None:
        """The check of the counters sends no commands if new tensors go to densor by default."""
        with LocalCluster(num_workers=1, device=Backend.CPU), torch.device("densor:0"):
            data = torch.arange(40.0, device="cpu").to("densor:0")
            with densor.StepReplay(lambda n: (data[n : n + 1] * 2).cpu()) as step:
                for n in (1, 3, 4, 8):
                    self.assertEqual(step(counters=(n,)).tolist(), [2.0 * n])
                self.assertTrue(step.replaying, step.reason)
                self.assertEqual(step(counters=(6,)).tolist(), [12.0])

    def test_number_of_counters_is_fixed(self) -> None:
        """Another number of counters is an error before the step runs, and the replay goes on."""
        with LocalCluster(num_workers=1, device=Backend.CPU):
            data = torch.arange(40.0).to("densor:0")
            with densor.StepReplay(lambda n: (data[n : n + 1] * 2).cpu()) as step:
                for n in (1, 3, 4, 8, 6, 2):
                    self.assertEqual(float(step(counters=(n,))), 2.0 * n)
                    for wrong in ((), (n, n)):
                        with self.assertRaisesRegex(ValueError, "counters"):
                            step(counters=wrong)
                    half: Any = n + 0.5
                    with self.assertRaises(TypeError):
                        step(counters=(half,))
                self.assertTrue(step.replaying)

    def test_repeated_request_adds_the_advance_once(self) -> None:
        """A request that is sent again returns the same response and does not move the numbers again."""
        with LocalCluster(num_workers=1, device=Backend.CPU) as cluster:
            data = torch.arange(40.0).to("densor:0")
            original = ClusterClient.call_rpc

            def _twice(self: ClusterClient, items: list[Any], **kw: Any) -> Any:
                """Send each message two times."""
                original(self, items, **kw)
                return original(self, items, **kw)

            with densor.StepReplay(lambda n: (data[n : n + 1] * 2).cpu()) as step:
                for n in (1, 3, 4, 8):
                    step(counters=(n,))
                self.assertTrue(step.replaying)
                with mock.patch.object(ClusterClient, "call_rpc", _twice):
                    self.assertEqual([float(step(counters=(n,))) for n in (9, 2, 30)], [18.0, 4.0, 60.0])
            self.assertFalse(cluster.workers[0].replay_traces)

    def test_later_call_records_one_step(self) -> None:
        """A trace of an earlier call fits a call with another prompt, and each wrong number is found."""
        model, cache, found = _Decoder(), TraceCache(), []
        original = TraceCache.find

        def _find(self: TraceCache, step: RecordedStep) -> Any:
            """Keep each recorded step."""
            found.append(step)
            return original(self, step)

        with LocalCluster(num_workers=2, device=Backend.CPU), mock.patch.object(TraceCache, "find", _find):
            placed = _placed(model)
            for prompt, seed, limit in ((9, 1, 7), (4, 3, 1), (17, 4, 1)):
                with self.subTest(prompt=prompt):
                    accepted = _accepted(10, seed)
                    cpu, loop = _Loop(model, "cpu", prompt), _Loop(placed, "densor:0", prompt)
                    with densor.StepReplay(loop.step, trace_cache=cache) as step:
                        self._check(loop.run(step, accepted, seed=seed), cpu.run(_plain(cpu), accepted, seed=seed))
                    self.assertLessEqual(loop.calls, limit)
        (trace,), last = cache.traces, found[-1]
        rebase_trace(trace, last)
        for counters in ((last.counters[0] + 1, last.counters[1]), (last.counters[0], last.counters[1] + 1), last.counters[:1], ()):
            with self.subTest(counters=counters), self.assertRaisesRegex(TraceMismatchError, "counters"):
                rebase_trace(trace, replace(last, counters=counters))

    def test_one_changed_number_stops_the_trace(self) -> None:
        """Recorded steps in which one number has another rate do not give a trace."""
        found: list[RecordedStep] = []
        original = densor.StepReplay._find_trace

        def _find(self: densor.StepReplay, cluster: Any, step: RecordedStep, result: torch.Tensor) -> None:
            """Keep each recorded step."""
            found.append(step)
            original(self, cluster, step, result)

        with LocalCluster(num_workers=2, device=Backend.CPU), mock.patch.object(densor.StepReplay, "_find_trace", _find):
            loop = _Loop(_placed(_Decoder()), "densor:0", 9)
            with densor.StepReplay(loop.step) as step:
                loop.run(step, [2, 1, 3, 4, 2, 1])
        steps = found[-4:]
        trace = build_trace(steps)
        counted = [(pos, path) for pos, changes in enumerate(trace.changes) for path, rate in changes if isinstance(rate, tuple)]
        self.assertGreater(len(counted), 20)
        for pos, path in counted:
            for number in range(4):
                owner: Any = steps[number].folded[pos].req
                for key in path[:-1]:
                    owner = owner[key]
                owner[path[-1]] += 1
                with self.subTest(path=path, step=number), self.assertRaisesRegex(TraceMismatchError, "counters"):
                    build_trace(steps)
                owner[path[-1]] -= 1

    def test_steps_without_counters_send_the_old_messages(self) -> None:
        """A step without counters has no new field, and a complete cache has no view."""
        sent: list[tuple[dict[str, Any], bytes]] = []
        original = ClusterClient.call_rpc

        def _spy(self: ClusterClient, items: list[Any], **kw: Any) -> Any:
            """Record the messages of the replay."""
            sent.extend((req, bytes(data)) for _, req, data in items if str(req["cmd"]).startswith("REPLAY"))
            return original(self, items, **kw)

        with LocalCluster(num_workers=1, device=Backend.CPU):
            rows = torch.ones(1, 2, 3).to("densor:0")

            def _grow() -> torch.Tensor:
                """Add a row."""
                nonlocal rows
                rows = torch.cat([rows, rows[:, -1:] * 2], dim=1)
                return (rows[:, -1:] + 0).cpu()

            with mock.patch.object(ClusterClient, "call_rpc", _spy), densor.StepReplay(_grow) as step:
                self.assertEqual([float(step()[0, 0, 0]) for _ in range(7)], [2.0**i for i in range(1, 8)])
        define = json.loads(sent[0][1])
        records = [r for segment in define.values() for r in segment]
        self.assertTrue(all(isinstance(rate, int) for r in records for _path, rate in r["changes"]))
        views = [r["req"]["in_views"] for r in records if r["req"]["cmd"] == RpcCommand.CAT]
        self.assertEqual([v[0] for v in views], [None])
        self.assertEqual([set(req) for req, _ in sent[1:-1]], [{"cmd", "trace_id", "segment", "step", "sizes"}] * 3)


class CountersTests(unittest.TestCase):
    """Unit tests for the rates of the counters."""

    def test_rates_are_exact(self) -> None:
        """The rates are whole numbers that fit all steps, also for large values."""
        steps = [(28, 28), (29, 32), (31, 33), (34, 35)]
        counters = _Counters(steps)
        for rates in ((1, 0), (0, 32), (-3, 7), (10**9, 1 - 10**9), (0, 0)):
            self.assertEqual(counters.rates([5 + rates[0] * a + rates[1] * b for a, b in steps]), rates)
        self.assertIsNone(counters.rates([a // 2 for a, _ in steps]))
        self.assertIsNone(counters.rates([a * b for a, b in steps]))
        self.assertIsNone(counters.rates([28, 29, 31, 35]))

    def test_equations_need_one_solution(self) -> None:
        """Counters that never change, or that change together, are rejected."""
        for steps in ([(1, 5), (2, 6), (3, 7), (4, 8)], [(1, 5), (2, 5), (3, 5), (5, 5)], [(4,)] * 4, [(1, 2), (2, 4), (4, 8), (9, 18)]):
            with self.subTest(steps=steps), self.assertRaisesRegex(TraceMismatchError, "vary"):
                _Counters(steps)


if __name__ == "__main__":
    unittest.main()
