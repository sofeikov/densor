"""Tests for recording a repeated step and running it from the workers."""

from __future__ import annotations

import copy
import socket
import threading
import time
import unittest
from types import SimpleNamespace
from typing import Any
from unittest import mock

import torch
import torch.nn.functional as F

import densor
from densor.client import ClusterClient
from densor.enums import Backend, BinaryOp, RpcCommand, UnaryOp
from densor.hf_placement import apply_heterogeneous_dispatch
from densor.judge.cluster import LocalCluster
from densor.protocol import pack_tensor
from densor.replay import DataSource, RecordedCommand, _find_unused, fold_step
from densor.worker.rpc import _poll_until_readable

_VOCAB = 97


class _Layer(torch.nn.Module):
    """Attention layer with a key-value cache that grows."""

    def __init__(self, dim: int) -> None:
        """Create the layer.

        Args:
            dim: Hidden size.
        """
        super().__init__()
        self.q: torch.nn.Linear = torch.nn.Linear(dim, dim)
        self.k: torch.nn.Linear = torch.nn.Linear(dim, dim)
        self.v: torch.nn.Linear = torch.nn.Linear(dim, dim)
        self.up: torch.nn.Linear = torch.nn.Linear(dim, 2 * dim, bias=False)
        self.down: torch.nn.Linear = torch.nn.Linear(2 * dim, dim, bias=False)

    def forward(self, x: torch.Tensor, past: tuple[torch.Tensor, torch.Tensor] | None) -> tuple[torch.Tensor, Any]:
        """Run the layer.

        Args:
            x: Hidden state ``[B, S, D]``.
            past: Cached keys and values.

        Returns:
            Hidden state and the new cache.
        """
        q, k, v = (f(x).unsqueeze(1) for f in (self.q, self.k, self.v))
        if past is not None:
            k, v = torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
        x = x + F.scaled_dot_product_attention(q, k, v, is_causal=past is None).squeeze(1)
        return x + self.down(F.silu(self.up(x))), (k, v)


class _Decoder(torch.nn.Module):
    """Small language model whose tokens depend on the position."""

    def __init__(self) -> None:
        """Create the model with fixed weights."""
        super().__init__()
        torch.manual_seed(3)
        self.embed: torch.nn.Embedding = torch.nn.Embedding(_VOCAB, 16)
        self.layers: torch.nn.ModuleList = torch.nn.ModuleList(_Layer(16) for _ in range(4))
        self.head: torch.nn.Linear = torch.nn.Linear(16, _VOCAB, bias=False)

    def forward(self, ids: torch.Tensor, cache: list[Any] | None) -> tuple[torch.Tensor, list[Any]]:
        """Compute logits.

        Args:
            ids: Token IDs ``[B, S]``.
            cache: Cached keys and values of each layer.

        Returns:
            Logits and the new cache.
        """
        start = 0 if cache is None else cache[0][0].shape[2]
        pos = torch.arange(start, start + ids.shape[1], device=ids.device).to(torch.float32)
        x = self.embed(ids) + torch.sin(pos * 0.7).unsqueeze(-1)
        new: list[Any] = []
        for i, layer in enumerate(self.layers):
            x, kv = layer(x, None if cache is None else cache[i])
            new.append(kv)
        return self.head(x), new


class _MoeDecoder(_Decoder):
    """Small language model with experts, which are chosen for each token."""

    def __init__(self, loop: bool = False) -> None:
        """Create the model with fixed weights.

        Args:
            loop: Whether Python reads the chosen experts and runs a loop.
        """
        super().__init__()
        self.loop: bool = loop
        self.experts: int = 5
        for layer in self.layers:
            layer.gate = torch.nn.Linear(16, self.experts, bias=False)
            layer.expert_up = torch.nn.Parameter(torch.randn(self.experts, 16, 24) * 0.3)
            layer.expert_down = torch.nn.Parameter(torch.randn(self.experts, 24, 16) * 0.3)
            layer.register_forward_hook(self._run_experts)

    def _run_experts(self, layer: Any, _args: Any, output: tuple[torch.Tensor, Any]) -> tuple[torch.Tensor, Any]:
        """Add the results of the two best experts to the hidden state.

        Args:
            layer: Layer with the weights of its experts.
            _args: Unused.
            output: Hidden state and cache.

        Returns:
            New hidden state and the same cache.
        """
        x, cache = output
        flat = x.reshape(-1, 16)
        weights, chosen = torch.topk(torch.softmax(layer.gate(flat), dim=-1), 2, dim=-1)
        if self.loop:
            hits = torch.nn.functional.one_hot(chosen, self.experts).sum(dim=(0, 1)).nonzero().flatten()
            return x + layer.expert_up[hits].mean(dim=(0, 2)), cache
        experts, perm = torch.sort(chosen.reshape(-1))
        offs = torch.cumsum(torch.histc(experts.float(), bins=self.experts, min=0, max=self.experts - 1), 0, dtype=torch.int32)
        rows = self._grouped_mm(flat[perm // 2], layer.expert_up, offs)
        rows = self._grouped_mm(F.silu(rows), layer.expert_down, offs)
        inverse = torch.empty_like(perm)
        inverse[perm] = torch.arange(perm.numel(), device=perm.device)
        return x + (rows[inverse].view(-1, 2, 16) * weights.unsqueeze(-1)).sum(1).view_as(x), cache

    @staticmethod
    def _grouped_mm(rows: torch.Tensor, weights: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        """Multiply sorted rows with the weights of their experts.

        Args:
            rows: Rows in the order of the experts.
            weights: Weights of all experts.
            offs: Last row of each expert.

        Returns:
            Result for each row.
        """
        if rows.device.type != "cpu":
            return torch.ops.aten._grouped_mm.default(rows, weights, offs, None, None)
        # The CPU kernel does not exist in all versions of PyTorch.
        ends = offs.tolist()
        return torch.cat([rows[a:b] @ weights[i] for i, (a, b) in enumerate(zip([0, *ends], ends, strict=False))])


class _SliceDecoder(_Decoder):
    """Small language model that writes into slices and copies transposed tensors, like some rotary embeddings."""

    def __init__(self) -> None:
        """Create the model with fixed weights."""
        super().__init__()
        for layer in self.layers:
            layer.register_forward_hook(self._rotate)

    @staticmethod
    def _rotate(_layer: Any, _args: Any, output: tuple[torch.Tensor, Any]) -> tuple[torch.Tensor, Any]:
        """Change two halves of the hidden state in two ways.

        Args:
            _layer: Layer of the hook.
            _args: Input of the layer.
            output: Hidden state and cache.

        Returns:
            New output of the layer.
        """
        x, cache = output
        y = torch.zeros_like(x)
        y[..., :8].copy_(x[..., :8])
        y[..., 8:] = x[..., 8:] * 1.5
        y[..., 3] = 0.25
        return y.transpose(1, 2).double().transpose(1, 2).float(), cache


class _Greedy:
    """Step function that decodes one token."""

    def __init__(self, model: torch.nn.Module, device: str) -> None:
        """Start with a fixed prompt.

        Args:
            model: Language model.
            device: Device of the token IDs.
        """
        self.model: torch.nn.Module = model
        self.ids: torch.Tensor = torch.tensor([[5, 11, 2, 60, 7]]).to(device)
        self.cache: list[Any] | None = None
        self.calls: int = 0

    def __call__(self) -> torch.Tensor:
        """Decode one token.

        Returns:
            Token ID as a CPU tensor.
        """
        self.calls += 1
        with torch.no_grad():
            logits, self.cache = self.model(self.ids, self.cache)
            self.ids = logits[:, -1, :].argmax(-1, keepdim=True)
        return self.ids.cpu()


def _placed(model: _Decoder, workers: int) -> torch.nn.Module:
    """Place a copy of the model on the workers.

    Args:
        model: CPU model.
        workers: Number of workers.

    Returns:
        Placed model.
    """
    last = workers - 1
    device_map = {"embed": "densor:worker:0", "head": f"densor:worker:{last}"}
    device_map |= {f"layers.{i}": f"densor:worker:{0 if i < 2 else last}" for i in range(4)}
    placed = apply_heterogeneous_dispatch(copy.deepcopy(model), device_map)
    assert isinstance(placed, torch.nn.Module)
    return placed


def _shard_ids(cluster: LocalCluster) -> list[set[int]]:
    """Return the shard IDs on each worker.

    Args:
        cluster: Running cluster.

    Returns:
        One set for each worker.
    """
    densor.RUNTIME.sweep_freed()
    densor.synchronize()
    return [set(w.shards) for w in cluster.workers]


class StepReplayTests(unittest.TestCase):
    """End-to-end tests on CPU workers."""

    def test_tokens_match_and_only_segments_are_sent(self) -> None:
        """Replay gives the CPU tokens, sends one message per segment, and frees its shards."""
        model = _Decoder()
        reference = _Greedy(model, "cpu")
        expected = [int(reference()) for _ in range(40)]
        self.assertGreater(len(set(expected)), 5)
        for workers in (1, 2):
            with self.subTest(workers=workers), LocalCluster(num_workers=workers, device=Backend.CPU) as cluster:
                placed = _placed(model, workers)
                before = _shard_ids(cluster)
                step_fn = _Greedy(placed, "densor:0")
                sent: list[str] = []
                original = ClusterClient.call_rpc

                def _spy(self: ClusterClient, items: list[Any], _original: Any = original, _sent: list[str] = sent, **kw: Any) -> Any:
                    """Record the commands of synchronous calls."""
                    _sent.extend(str(req["cmd"]) for _, req, _ in items)
                    return _original(self, items, **kw)

                with densor.StepReplay(step_fn) as step:
                    tokens: list[int] = []
                    while not step.replaying:
                        self.assertLess(len(tokens), 12, step.reason)
                        tokens.append(int(step()))
                    calls = step_fn.calls
                    assert step._trace is not None
                    segments = len(step._trace.segments)
                    self.assertLessEqual(segments, 1 if workers == 1 else 3)
                    with mock.patch.object(ClusterClient, "call_rpc", _spy), mock.patch.object(ClusterClient, "enqueue_rpc") as enqueue:
                        tokens += [int(step()) for _ in range(40 - len(tokens))]
                    enqueue.assert_not_called()
                self.assertEqual(tokens, expected)
                self.assertEqual(step_fn.calls, calls)
                self.assertEqual(sent, [RpcCommand.REPLAY_RUN] * (segments * (40 - calls)))
                del step_fn, step
                self.assertEqual(_shard_ids(cluster), before)
                self.assertFalse(any(w.replay_traces for w in cluster.workers))

    def test_experts_are_chosen_on_the_worker(self) -> None:
        """A model with experts replays, and the chosen experts change during replay."""
        model = _MoeDecoder()
        chosen: list[tuple[int, ...]] = []
        hook = model.get_submodule("layers.3.gate").register_forward_hook(lambda _m, _a, out: chosen.append(tuple(out[-1].topk(2).indices.tolist())))
        reference = _Greedy(model, "cpu")
        expected = [int(reference()) for _ in range(30)]
        hook.remove()
        self.assertGreater(len(set(chosen[12:])), 3)
        for workers in (1, 2):
            with self.subTest(workers=workers), LocalCluster(num_workers=workers, device=Backend.CPU):
                step_fn = _Greedy(_placed(model, workers), "densor:0")
                with densor.RUNTIME.whole_tensors(0), densor.StepReplay(step_fn) as step:
                    tokens: list[int] = []
                    while not step.replaying:
                        self.assertLess(len(tokens), 12, step.reason)
                        tokens.append(int(step()))
                    assert step._trace is not None
                    self.assertLessEqual(len(step._trace.segments), 1 if workers == 1 else 3)
                    tokens += [int(step()) for _ in range(30 - len(tokens))]
                self.assertEqual(tokens, expected)
                del step_fn, step

    def test_writes_into_slices_replay(self) -> None:
        """A step that writes into slices has no payload of its own, so it replays."""
        model = _SliceDecoder()
        reference = _Greedy(model, "cpu")
        expected = [int(reference()) for _ in range(20)]
        self.assertGreater(len(set(expected)), 5)
        with LocalCluster(num_workers=2, device=Backend.CPU):
            step_fn = _Greedy(_placed(model, 2), "densor:0")
            with densor.StepReplay(step_fn) as step:
                tokens = [int(step()) for _ in range(20)]
                self.assertTrue(step.replaying, step.reason)
            self.assertEqual(tokens, expected)
            self.assertLess(step_fn.calls, 12)
            del step_fn, step

    def test_reason_names_a_data_dependent_operation(self) -> None:
        """The reason tells which operation reads the chosen experts, and which options work."""
        with LocalCluster(num_workers=1, device=Backend.CPU):
            step_fn = _Greedy(_placed(_MoeDecoder(loop=True), 1), "densor:0")
            with densor.StepReplay(step_fn, max_record=6) as step:
                for _ in range(6):
                    step()
                self.assertFalse(step.replaying)
                self.assertRegex(str(step.reason), "aten::nonzero.*experts_implementation='grouped_mm'")
            del step_fn, step

    def test_other_tensors_stay_valid_during_replay(self) -> None:
        """Tensors created while replay is active do not share shard IDs with it."""
        model = _Decoder()
        reference = _Greedy(model, "cpu")
        expected = [int(reference()) for _ in range(20)]
        with LocalCluster(num_workers=1, device=Backend.CPU):
            with densor.StepReplay(_Greedy(_placed(model, 1), "densor:0")) as step:
                tokens: list[int] = []
                others: list[torch.Tensor] = []
                for i in range(20):
                    tokens.append(int(step()))
                    if step.replaying:
                        others.append(torch.full((3,), float(i)).to("densor:0") + 1)
            self.assertEqual(tokens, expected)
            self.assertGreater(len(others), 5)
            first = 20 - len(others)
            for i, t in enumerate(others):
                self.assertEqual(t.cpu().tolist(), [first + i + 1.0] * 3)

    def test_overwritten_shard_does_not_stay_in_the_store(self) -> None:
        """A temporary result replaces the shard that the same step filled before."""
        with LocalCluster(num_workers=1, device=Backend.CPU) as cluster:
            state = torch.ones(256).to("densor:0")

            def _step(token: torch.Tensor) -> torch.Tensor:
                """Fill a tensor, overwrite it, and free it.

                Args:
                    token: Unused input.

                Returns:
                    New state.
                """
                nonlocal state
                buffer = torch.zeros(256, device="densor:0")
                torch.add(state, 1, out=buffer)
                state = buffer * 0.5
                return state.cpu()

            expected = torch.ones(256)
            counts = []
            with densor.StepReplay(_step) as step:
                for _ in range(16):
                    expected = (expected + 1) * 0.5
                    torch.testing.assert_close(step(torch.zeros(1)), expected)
                    if step.replaying:
                        counts.append(len(cluster.workers[0].store))
            self.assertGreater(len(counts), 4)
            self.assertEqual(len(set(counts)), 1)

    def test_transposed_results_use_direct_kernels(self) -> None:
        """An elementwise result in a transposed memory order has the right values and shape, also in the normal handler."""

        def _make(device: str) -> Any:
            """Create a step that keeps the memory order of a transposed input.

            Args:
                device: Device of the tensors.

            Returns:
                Step function.
            """
            state = torch.arange(24.0).view(1, 2, 3, 4).to(device)
            scale = torch.linspace(0.5, 1.5, 8).view(2, 4).to(device)
            half = torch.tensor(0.5).to(device)

            def _step() -> torch.Tensor:
                nonlocal state
                x = state.transpose(1, 2)
                y = -(x * scale * half) + x.tril()
                # The memory order of ``y`` is that of ``state``, but its base shape is ``[1, 3, 2, 4]``.
                same_shape = y.transpose(1, 2).contiguous().view(1, 3, 2, 4)
                state = (y + same_shape).transpose(1, 2) * 0.25 + 1
                return state.cpu()

            return _step

        for in_vram in (True, False):
            with self.subTest(in_vram=in_vram), LocalCluster(num_workers=1, device=Backend.CPU) as cluster:
                reference = _make("cpu")
                handled: list[tuple[str, bool]] = []
                with densor.StepReplay(_make("densor:0")) as step:
                    while not step.replaying:
                        torch.testing.assert_close(step(), reference())
                    worker = cluster.workers[0]
                    (trace,) = worker.replay_traces.values()
                    commands = [c for s in trace.segments.values() for c in s.commands]
                    viewed = [c for c in commands if c.req.get("out_view") is not None]
                    self.assertGreaterEqual(len(viewed), 4)
                    self.assertTrue(all(c.kernel is not None for c in viewed))
                    if not in_vram:
                        for command in commands:
                            command.kernel = None
                    original = worker._handle_command

                    def _spy(req: dict[str, Any], data: bytes, _original: Any = original, _handled: Any = handled) -> Any:
                        """Record the commands of the normal handler."""
                        _handled.append((str(req["cmd"]), req.get("out_view") is not None))
                        return _original(req, data)

                    with mock.patch.object(worker, "_handle_command", _spy):
                        for _ in range(3):
                            torch.testing.assert_close(step(), reference())
                writes = sum(has_view for _cmd, has_view in handled)
                self.assertEqual(writes, 0 if in_vram else 3 * len(viewed))

    def test_steps_without_a_trace_run_from_python(self) -> None:
        """Controller sampling and changing operations never start a replay and stay correct."""
        with LocalCluster(num_workers=1, device=Backend.CPU):
            state: dict[str, Any] = {"x": torch.ones(4).to("densor:0"), "n": 0}
            generator = torch.Generator().manual_seed(1)

            def _sampled() -> torch.Tensor:
                """Add noise that only the controller knows."""
                state["x"] = state["x"] + torch.rand(4, generator=generator).to("densor:0")
                return state["x"].cpu()

            def _changing() -> torch.Tensor:
                """Use one more operation in each step."""
                state["n"] += 1
                x: torch.Tensor = state["x"]
                for _ in range(state["n"]):
                    x = x * 0.5
                return x.cpu()

            for fn in (_sampled, _changing):
                with self.subTest(fn=fn.__name__), densor.StepReplay(fn, max_record=6) as step:
                    for _ in range(8):
                        step()
                        self.assertFalse(step.replaying)
                    self.assertTrue(step.reason)

    def test_changed_guard_value_raises(self) -> None:
        """A value that Python reads for a branch is checked in each replayed step."""
        with LocalCluster(num_workers=1, device=Backend.CPU):
            state = {"x": torch.zeros(1).to("densor:0")}

            def _branching() -> torch.Tensor:
                """Count up and take another path from 8 on."""
                state["x"] = state["x"] + 1
                if bool((state["x"] < 8).item()):
                    return state["x"].cpu()
                return (state["x"] * 100).cpu()

            step = densor.StepReplay(_branching)
            values = [float(step()) for _ in range(7)]
            self.assertTrue(step.replaying)
            self.assertEqual(values, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
            with self.assertRaisesRegex(densor.ReplayError, "changed"):
                step()
            with self.assertRaisesRegex(densor.ReplayError, "closed"):
                step()

    def test_equal_bytes_on_two_workers(self) -> None:
        """A tensor that moves between workers and does not change is sent once, and a later change is an error."""
        for limit in (100, 9):
            with self.subTest(limit=limit), LocalCluster(num_workers=2, device=Backend.CPU):
                with densor.RUNTIME.whole_tensors(1):
                    total = torch.ones(3).to("densor:0")
                count = 0

                def _step(limit: int = limit) -> torch.Tensor:
                    """Double a tensor on the second worker while the position on the first one is small."""
                    nonlocal count, total
                    count += 1
                    with densor.RUNTIME.whole_tensors(0):
                        mask = torch.arange(3, device="densor:0") + count < limit + 2
                    total = total + total * mask
                    return total.cpu()

                with densor.StepReplay(_step) as step:
                    value = 1.0
                    for _ in range(8 if limit == 9 else 12):
                        value *= 2
                        self.assertEqual(step().tolist(), [value] * 3)
                    assert step._trace is not None
                    self.assertEqual([len(s.inputs) for s in step._trace.segments], [0, 0])
                    self.assertEqual(sum(len(s.outputs) for s in step._trace.segments), 1)
                    if limit == 9:
                        with self.assertRaisesRegex(densor.ReplayError, "changed"):
                            step()

    def test_repeated_token_is_not_a_constant(self) -> None:
        """A token that moves between workers and repeats by chance does not start a replay with an old value."""
        tokens = [3] * 6 + [5, 7, 9, 2, 4, 8, 1, 6, 11, 0]
        table = torch.randn(12, 12, generator=torch.Generator().manual_seed(0))
        for in_place in (False, True):
            with self.subTest(in_place=in_place), LocalCluster(num_workers=2, device=Backend.CPU):
                with densor.RUNTIME.whole_tensors(0):
                    embed, start = table.to("densor:0"), torch.tensor([[3]]).to("densor:0")
                with densor.RUNTIME.whole_tensors(1):
                    bias = (10.0 * F.one_hot(torch.tensor(tokens), 12)).to("densor:0")
                    token = torch.tensor([[3]]).to("densor:0") if in_place else start
                calls = 0

                def _step(in_place: bool = in_place, embed: torch.Tensor = embed, bias: torch.Tensor = bias) -> torch.Tensor:
                    """Look up the token on the first worker, and choose the next one on the second worker."""
                    nonlocal token, calls
                    x = F.embedding(token, embed)[:, 0]
                    with densor.RUNTIME.whole_tensors(1):
                        logits = F.embedding(torch.tensor([calls]).to("densor:0"), bias) + x * 0.01
                    calls += 1
                    new = logits.argmax(-1, keepdim=True)
                    token = token.copy_(new) if in_place else new
                    return logits.cpu()

                with densor.StepReplay(_step) as step:
                    last = 3
                    for i, now in enumerate(tokens):
                        want = table[last] * 0.01 + 10.0 * F.one_hot(torch.tensor(now), 12)
                        torch.testing.assert_close(step()[0], want)
                        self.assertFalse(step.replaying and i < 6)
                        last = now
                    self.assertTrue(step.replaying, step.reason)

    def test_limit_counts_recorded_and_replayed_calls(self) -> None:
        """The call after ``max_calls`` is an error, also when it is the first one that would be replayed."""
        with LocalCluster(num_workers=1, device=Backend.CPU):
            for max_calls in (4, 7):
                state = {"x": torch.zeros(1).to("densor:0")}

                def _count(state: dict[str, torch.Tensor] = state) -> torch.Tensor:
                    """Count up."""
                    state["x"] = state["x"] + 1
                    return state["x"].cpu()

                with self.subTest(max_calls=max_calls), densor.StepReplay(_count, max_calls=max_calls) as step:
                    self.assertEqual([float(step()) for _ in range(max_calls)], [i + 1.0 for i in range(max_calls)])
                    with self.assertRaisesRegex(densor.ReplayError, "max_calls"):
                        step()

    def test_one_element_with_a_stride(self) -> None:
        """The bytes of one element do not depend on its stride."""
        for tensor in (torch.arange(6)[1:3:2], torch.arange(6).view(3, 2)[1:2, 1], torch.tensor(1)):
            self.assertEqual(pack_tensor(tensor), (int(tensor)).to_bytes(8, "little"))
        self.assertEqual(pack_tensor(torch.arange(6).view(2, 3).t()), pack_tensor(torch.tensor([0, 3, 1, 4, 2, 5])))

    def test_uncertain_values_do_not_give_wrong_results(self) -> None:
        """Values that fit a rule only by chance in the recorded steps give the right result or an error."""
        with LocalCluster(num_workers=1, device=Backend.CPU):
            x = torch.arange(3.0).to("densor:0")
            zero, flags = torch.zeros(1, dtype=torch.int64), {"n": 0}
            ones = torch.ones(1, dtype=torch.float64).to("densor:0")
            count: dict[str, torch.Tensor] = {}

            def _float_ramp() -> torch.Tensor:
                """Upload a float whose bits grow by a constant for four steps."""
                flags["n"] += 1
                ramp = torch.tensor([0.5 + 0.25 * flags["n"]], dtype=torch.float64)
                return (ramp.to("densor:0") + ones).cpu()

            def _int32_pair() -> torch.Tensor:
                """Upload two int32 values that share eight bytes."""
                flags["n"] += 1
                return (torch.tensor([flags["n"] - 6, 100], dtype=torch.int32).to("densor:0") * 2).cpu()

            def _constant_index() -> torch.Tensor:
                """Read a check value that equals a constant upload until step 8."""
                flags["n"] += 1
                bad = int((zero + int(flags["n"] >= 8)).to("densor:0").cpu())
                return (x + zero.to("densor:0") + 1000 * bad + flags["n"]).cpu()

            def _two_reads() -> torch.Tensor:
                """Read two flags and return the first one. The second one changes at step 8."""
                count["x"] = (x[:1] * 0 if flags["n"] == 0 else count["x"]) + 1
                flags["n"] += 1
                first = (count["x"] < 0).cpu()
                (count["x"] >= 8).cpu()
                return first

            for fn in (_float_ramp, _int32_pair, _constant_index, _two_reads):
                with self.subTest(fn=fn.__name__):
                    flags["n"] = 0
                    expected = [fn().tolist() for _ in range(12)]
                    flags["n"] = 0
                    with densor.StepReplay(fn) as step:
                        self.assertEqual([step().tolist() for _ in range(12)], expected)

    def test_worker_polls_only_after_a_replay_message(self) -> None:
        """A worker stays awake after each replayed segment, and reports the time of the segment."""
        for poll_ms, expected in (("50", 6), ("0", 0)):
            with (
                self.subTest(poll_ms=poll_ms),
                mock.patch.dict("os.environ", {"DENSOR_REPLAY_POLL_MS": poll_ms}),
                mock.patch("densor.worker.rpc._poll_until_readable") as poll,
                LocalCluster(num_workers=1, device=Backend.CPU),
            ):
                state = {"x": torch.zeros(1).to("densor:0")}

                def _count(state: dict[str, torch.Tensor] = state) -> torch.Tensor:
                    """Count up on the worker."""
                    state["x"] = state["x"] + 1
                    return state["x"].cpu()

                with densor.StepReplay(_count) as step:
                    while not step.replaying:
                        step()
                    self.assertEqual(poll.call_count, 0)
                    for _ in range(6):
                        step()
                    densor.synchronize()
                    self.assertEqual([w for w, _ms in step.segment_ms], [0])
                    self.assertGreater(step.segment_ms[0][1], 0.0)
                self.assertEqual(poll.call_count, expected)

    def test_polling_ends_with_data_a_closed_socket_or_the_limit(self) -> None:
        """Polling does not block a worker."""
        ours, theirs = socket.socketpair()
        with ours, theirs:
            started = time.perf_counter()
            _poll_until_readable(ours, 0.02)
            self.assertGreaterEqual(time.perf_counter() - started, 0.02)
            theirs.sendall(b"x")
            _poll_until_readable(ours, 60.0)
            self.assertEqual(ours.recv(1), b"x")
            theirs.close()
            _poll_until_readable(ours, 60.0)
            self.assertEqual(ours.recv(1), b"")

    def test_another_thread_does_not_keep_the_recorder(self) -> None:
        """A read in another thread is not recorded and does not leave recording on."""
        with LocalCluster(num_workers=1, device=Backend.CPU):
            other = torch.ones(2).to("densor:0")
            state = {"x": torch.zeros(1).to("densor:0")}
            cluster = densor.RUNTIME._cluster
            assert cluster is not None
            original = cluster.workers[0].call
            started, release = threading.Event(), threading.Event()

            def _wait(req: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
                """Hold the read of the other thread until the step ends."""
                if threading.current_thread() is thread:
                    started.set()
                    release.wait(5)
                return original(req, *args, **kwargs)

            thread = threading.Thread(target=other.cpu)

            def _count() -> torch.Tensor:
                """Count up while the other thread reads."""
                if not started.is_set():
                    thread.start()
                    started.wait(5)
                state["x"] = state["x"] + 1
                return state["x"].cpu()

            with mock.patch.object(cluster.workers[0], "call", side_effect=_wait), densor.StepReplay(_count) as step:
                self.assertEqual(float(step()), 1.0)
                release.set()
                thread.join(5)
                self.assertIsNone(cluster.recorder)
                self.assertEqual([float(step()) for _ in range(8)], [2.0 + i for i in range(8)])

    def test_repeated_request_runs_once_and_wrong_step_fails(self) -> None:
        """A request that is sent again returns the same response and does not run again."""
        with LocalCluster(num_workers=1, device=Backend.CPU) as cluster:
            state = {"x": torch.zeros(1).to("densor:0")}

            def _count() -> torch.Tensor:
                """Count up."""
                state["x"] = state["x"] + 1
                return state["x"].cpu()

            with densor.StepReplay(_count) as step:
                while not step.replaying:
                    step()
                before = float(step())
                worker = cluster.workers[0]
                (trace_id,) = worker.replay_traces
                req = {"cmd": RpcCommand.REPLAY_RUN, "trace_id": trace_id, "segment": 0, "step": 1, "sizes": []}
                for _ in range(2):
                    resp, raw = worker.handle(dict(req), b"")
                    self.assertTrue(resp["ok"])
                    self.assertEqual(float(torch.frombuffer(bytearray(raw), dtype=torch.float32)), before)
                self.assertEqual(float(step()), before + 1)
                with self.assertRaisesRegex(ValueError, "cannot run step"):
                    worker.handle({**req, "step": 9}, b"")

    def test_worker_failure_raises_and_frees(self) -> None:
        """An error during replay closes it and reports the reason."""
        with LocalCluster(num_workers=1, device=Backend.CPU) as cluster:
            state = {"x": torch.zeros(1).to("densor:0")}

            def _count() -> torch.Tensor:
                """Count up."""
                state["x"] = state["x"] + 1
                return state["x"].cpu()

            step = densor.StepReplay(_count)
            while not step.replaying:
                step()
            step()
            worker = cluster.workers[0]
            for sid in list(worker.shards):
                worker._remove_shard_locked(sid)
            with self.assertRaisesRegex(densor.ReplayError, "failed"):
                step()
            self.assertFalse(worker.replay_traces)


class FoldStepTests(unittest.TestCase):
    """Unit tests for the shortened command list."""

    def test_fold_keeps_order_rules(self) -> None:
        """Allocations fold over other commands only when the shard is replaced as a whole."""

        def _cmd(cmd: RpcCommand, **fields: Any) -> RecordedCommand:
            """Build a command for worker 0."""
            return RecordedCommand(0, {"cmd": cmd, **fields})

        def _alloc(sid: int) -> RecordedCommand:
            """Build an allocation."""
            return _cmd(RpcCommand.ALLOC_EMPTY, shard_id=sid, shape=[2], dtype="float32", storage_id=sid)

        view = {"shape": [1], "stride": [1], "offset": 0}
        out = fold_step(
            [
                _alloc(1),
                _alloc(2),
                _alloc(3),
                _cmd(RpcCommand.UNARY, in_id=9, out_id=1),
                _cmd(RpcCommand.UNARY, in_id=9, out_id=2, out_view=view),
                _cmd(RpcCommand.FREE, shard_ids=[3]),
                _cmd(RpcCommand.FREE, shard_ids=[1]),
                _cmd(RpcCommand.GET, shard_id=2),
                _cmd(RpcCommand.FREE, shard_ids=[2]),
            ]
        )
        kinds = [c.req["cmd"] for c in out]
        self.assertEqual(kinds, [RpcCommand.UNARY, RpcCommand.ALLOC_EMPTY, RpcCommand.UNARY, RpcCommand.GET, RpcCommand.FREE])
        self.assertEqual(out[0].req["alloc_shape"], [2])
        self.assertEqual(out[1].req["shard_id"], 2)
        self.assertEqual(out[-1].req["shard_ids"], [1, 2])

    def test_fold_accepts_only_views_of_the_whole_shard(self) -> None:
        """An elementwise command that fills the shard in another memory order replaces the allocation."""
        alloc = RecordedCommand(0, {"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": 1, "shape": [1, 3, 2, 4], "dtype": "float32"})
        whole = {"shape": [1, 3, 2, 4], "stride": [24, 4, 12, 1], "offset": 0}
        add = {"cmd": RpcCommand.BINARY, "op": BinaryOp.ADD, "a_id": 8, "b_id": 9, "out_id": 1, "out_view": whole}
        (folded,) = fold_step([alloc, RecordedCommand(0, add)])
        self.assertEqual(folded.req, {**add, "alloc_shape": [1, 3, 2, 4], "alloc_dtype": "float32"})
        others: list[dict[str, Any]] = [
            {**add, "out_view": {**whole, "offset": 4}},
            {**add, "out_view": {**whole, "shape": [1, 2, 2, 4]}},
            {**add, "out_view": {**whole, "stride": [24, 8, 24, 1]}},
            {**add, "out_view": {**whole, "stride": [24, 4, 4, 1]}},
            {**add, "b_id": 1},
            {**add, "cmd": RpcCommand.UNARY, "op": UnaryOp.TRIU},
            {**add, "cmd": RpcCommand.CUMSUM},
        ]
        for req in others:
            with self.subTest(req=req):
                self.assertEqual(len(fold_step([alloc, RecordedCommand(0, req)])), 2)



def _sent_commands(step: densor.StepReplay) -> list[RpcCommand]:
    """Return the commands that the workers run in each step.

    Args:
        step: Replay with a trace.

    Returns:
        Kinds of the commands.
    """
    assert step._trace is not None
    return [record["req"]["cmd"] for plan in step._trace.segments for record in plan.records]


class UnusedResultTests(unittest.TestCase):
    """The workers do not run commands that the result of a step does not need."""

    def test_commands_that_nothing_needs(self) -> None:
        """A chain of unused results goes away. A result stays if it is read, sent, or alive after the step."""

        def _cmd(cmd: RpcCommand, response: bytes = b"", **fields: Any) -> RecordedCommand:
            """Build a command for worker 0."""
            return RecordedCommand(0, {"cmd": cmd, **fields}, response=response)

        commands = [
            _cmd(RpcCommand.ALLOC_EMPTY, shard_id=1),  # 0: only read by an unused result
            _cmd(RpcCommand.PUT, shard_id=1),
            _cmd(RpcCommand.UNARY, in_id=1, out_id=2),
            _cmd(RpcCommand.UNARY, in_id=90, out_id=3),  # 3: read by the next one, which stays alive
            _cmd(RpcCommand.UNARY, in_id=3, out_id=4),
            _cmd(RpcCommand.UNARY, in_id=90, out_id=5),  # 5: a cumulative sum cannot disappear
            _cmd(RpcCommand.CUMSUM, in_id=5, out_id=6),
            _cmd(RpcCommand.UNARY, in_id=90, out_id=80),  # 7: an unused write to a shard of an earlier step
            _cmd(RpcCommand.UNARY, in_id=90, out_id=7),
            _cmd(RpcCommand.GET, b"x", shard_id=7),  # 9: only an unused result gets this value
            _cmd(RpcCommand.BINARY, a_id=90, out_id=8),
            _cmd(RpcCommand.GET, b"y", shard_id=90),  # 11: Python reads it
            _cmd(RpcCommand.GET, b"z", shard_id=90),  # 12: the next step needs it
            _cmd(RpcCommand.GET, b"r", shard_id=4),
            _cmd(RpcCommand.FREE, shard_ids=[1, 2, 3, 5, 6, 7, 8, 80]),
        ]
        sources = {10: DataSource(command=9), 0: DataSource(command=12, previous_step=True)}
        trace: Any = SimpleNamespace(commands=commands, result=13, guards={11: b"y"}, sources=sources)
        self.assertEqual(_find_unused(trace), {0, 1, 2, 7, 8, 9, 10})

    def test_unused_values_keep_the_checks(self) -> None:
        """Steps with unused uploads and lookups replay, and Python values that change are still found."""
        weight = torch.arange(6.0) + 1.0
        def _layers(x: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
            """Copy an argument for each layer, but read only the first copy."""
            y = x.to("densor:0")
            for layer in range(3):
                place = extra.to("densor:0")
                y = y * remote + (place if layer == 0 else 1.0)
            return y.cpu()

        def _copied(x: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
            """Copy an argument and do not read the copy."""
            extra.to("densor:0")
            return (x.to("densor:0") * remote).cpu()

        def _looked_up(x: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
            """Look up rows and do not read them."""
            torch.nn.functional.embedding(extra, table)
            return (x.to("densor:0") * remote).cpu()

        def _read_back(x: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
            """Send a result back to the worker and do not read it there."""
            y = x.to("densor:0") * remote
            extra.to("densor:0")
            (y * 2.0).cpu().to("densor:0")
            return y.cpu()

        def _scaled(x: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
            """Use an argument in Python that also has an unused copy."""
            extra.to("densor:0")
            return (x.to("densor:0") * remote * float(extra)).cpu()

        with LocalCluster(num_workers=1, device=Backend.CPU):
            remote = weight.to("densor:0")
            table = torch.randn(6, 4).to("densor:0")
            for step_fn, puts in ((_layers, 2), (_copied, 1), (_looked_up, 1), (_read_back, 1)):
                with self.subTest(step=step_fn.__name__), densor.StepReplay(step_fn) as step:
                    for i in range(8):
                        x, extra = torch.randn(6), torch.randint(6, (3,)) if step_fn is _looked_up else torch.tensor([i * i % 6.0])
                        want = (((x * weight + extra) * weight + 1.0) * weight + 1.0) if step_fn is _layers else x * weight
                        torch.testing.assert_close(step(x, extra), want)
                    self.assertTrue(step.replaying, step.reason)
                    kinds = _sent_commands(step)
                    self.assertEqual((kinds.count(RpcCommand.PUT), kinds.count(RpcCommand.GET)), (puts, 1))
                    self.assertNotIn(RpcCommand.INDEX_SELECT, kinds)
            with densor.StepReplay(_scaled) as step:
                for scale in (2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0):
                    x = torch.randn(6)
                    if scale == 3.0 and step.replaying:
                        with self.assertRaises(densor.ReplayGuardError):
                            step(x, torch.tensor([scale]))
                    else:
                        torch.testing.assert_close(step(x, torch.tensor([scale])), x * weight * scale)
            with densor.StepReplay(_scaled) as step:
                # A value that grows by a constant must not continue without a look at the argument.
                for scale in (1, 2, 3, 4, 5, 6, 2):
                    x = torch.randn(6)
                    torch.testing.assert_close(step(x, torch.tensor([scale])), x * weight * scale)
                self.assertFalse(step.replaying)


if __name__ == "__main__":
    unittest.main()
