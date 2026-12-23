"""Tests for step replay with step arguments and for generation with replay."""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import unittest
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest import mock

import torch
import torch.nn.functional as F

import densor
from densor.enums import Backend
from densor.hf_placement import apply_heterogeneous_dispatch
from densor.judge.cluster import LocalCluster
from densor.replay import RecordedStep, StepTrace, TraceCache, TraceMismatchError, build_trace, rebase_trace

_VOCAB = 61
_HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


class DynamicLayer:
    """Growing key-value cache of one layer, with the class name that ``transformers`` uses."""

    def __init__(self) -> None:
        """Create an empty layer."""
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None

    def update(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append keys and values.

        Args:
            k: New keys.
            v: New values.

        Returns:
            All keys and values.
        """
        # As in ``transformers``, the first update also makes a new tensor.
        self.keys = torch.cat([k[:, :, :0] if self.keys is None else self.keys, k], dim=2)
        self.values = torch.cat([v[:, :, :0] if self.values is None else self.values, v], dim=2)
        return self.keys, self.values


class DynamicSlidingWindowLayer(DynamicLayer):
    """Cache of one layer that keeps the last tokens of a window, with the rules of ``transformers``."""

    def __init__(self, sliding_window: int) -> None:
        """Create an empty layer.

        Args:
            sliding_window: Size of the window.
        """
        super().__init__()
        self.sliding_window: int = sliding_window
        self.cumulative_length: int = 0

    def update(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append keys and values, and keep one token less than the window.

        Args:
            k: New keys.
            v: New values.

        Returns:
            Keys and values before the oldest ones are removed.
        """
        keys, values = super().update(k, v)
        self.cumulative_length += k.shape[2]
        self.keys, self.values = (t[:, :, 1 - self.sliding_window :] for t in (keys, values))
        return keys, values

    def mask(self, count: int, device: torch.device) -> torch.Tensor | None:
        """Create the attention mask before an update.

        Args:
            count: Number of new tokens.
            device: Device of the mask.

        Returns:
            Mask ``[1, 1, count, keys]``, or ``None`` if the window is not full.
        """
        kept = min(self.cumulative_length, self.sliding_window - 1)
        if kept + count < self.sliding_window:
            return None
        new = (torch.arange(count, device=device) + self.cumulative_length).unsqueeze(1)
        old = (torch.arange(kept + count, device=device) + self.cumulative_length - kept).unsqueeze(0)
        return ((old <= new) & (old > new - self.sliding_window))[None, None]


class _Cache:
    """List of growing layers."""

    def __init__(self, count: int, windows: tuple[int | None, ...] = ()) -> None:
        """Create the cache.

        Args:
            count: Number of layers.
            windows: Sliding window of each layer, or nothing for layers that keep all tokens.
        """
        found = windows or (None,) * count
        self.layers: list[Any] = [DynamicLayer() if w is None else DynamicSlidingWindowLayer(w) for w in found]

    def get_seq_length(self) -> int:
        """Return the number of cached positions.

        Returns:
            Sequence length.
        """
        length = getattr(self.layers[0], "cumulative_length", None)
        if length is not None:
            return int(length)
        keys = self.layers[0].keys
        return 0 if keys is None else int(keys.shape[2])


class _Layer(torch.nn.Module):
    """Attention layer with a small MLP."""

    def __init__(self, dim: int) -> None:
        """Create the layer.

        Args:
            dim: Hidden size.
        """
        super().__init__()
        self.qkv: torch.nn.ModuleList = torch.nn.ModuleList(torch.nn.Linear(dim, dim) for _ in range(3))
        self.mlp: torch.nn.Linear = torch.nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, cache: Any, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Run the layer.

        Args:
            x: Hidden state ``[B, S, D]``.
            cache: Cache of this layer.
            mask: Attention mask, or ``None`` for a layer that sees all earlier tokens.

        Returns:
            New hidden state.
        """
        q, k, v = (f(x).unsqueeze(1) for f in self.qkv)
        first = cache.keys is None
        k, v = cache.update(k, v)
        x = x + F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=first and mask is None).squeeze(1)
        return x + F.silu(self.mlp(x))


class _FakeLM(torch.nn.Module):
    """Language model with the generation interface that :func:`densor.replay_generate` uses."""

    def __init__(self) -> None:
        """Create the model with fixed weights."""
        super().__init__()
        torch.manual_seed(5)
        self.config: Any = SimpleNamespace(is_encoder_decoder=False)
        self.embed: torch.nn.Embedding = torch.nn.Embedding(_VOCAB, 16)
        self.layers: torch.nn.ModuleList = torch.nn.ModuleList(_Layer(16) for _ in range(2))
        self.head: torch.nn.Linear = torch.nn.Linear(16, _VOCAB, bias=False)
        self.calls: int = 0

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor, cache: Any, **_: Any) -> Any:
        """Compute logits.

        Args:
            input_ids: Token IDs.
            position_ids: Position of each token.
            cache: Key-value cache.
            **_: Unused arguments.

        Returns:
            Object with ``logits`` and ``cache``.
        """
        self.calls += 1
        device = self.embed.weight.device
        x = self.embed(input_ids.to(device))
        x = x + torch.sin(position_ids.to(device).to(torch.float32) * 0.7).unsqueeze(-1)
        # One mask on the first worker serves all layers with a window.
        sliding = next((kv for kv in cache.layers if isinstance(kv, DynamicSlidingWindowLayer)), None)
        mask = sliding.mask(input_ids.shape[1], x.device) if sliding is not None else None
        for layer, kv in zip(self.layers, cache.layers, strict=True):
            x = layer(x, kv, mask if isinstance(kv, DynamicSlidingWindowLayer) else None)
        return SimpleNamespace(logits=self.head(x), cache=cache)

    def _prefill(self, input_ids: torch.Tensor, _config: Any, kwargs: dict[str, Any], is_first_iteration: bool = True) -> Any:
        """Run the prompt."""
        return self(input_ids=input_ids, **kwargs)

    def _update_model_kwargs_for_generation(self, _outputs: Any, kwargs: dict[str, Any], **_: Any) -> dict[str, Any]:
        """Add one position."""
        pos = kwargs["position_ids"]
        kwargs["position_ids"] = torch.cat([pos, pos[:, -1:] + 1], dim=1)
        return kwargs

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, next_sequence_length: int, **kwargs: Any) -> dict[str, Any]:
        """Keep only the inputs of the new token.

        Args:
            input_ids: All token IDs.
            next_sequence_length: Number of new tokens.
            **kwargs: Other model arguments.

        Returns:
            Model arguments.
        """
        pos = kwargs.pop("position_ids")[:, -next_sequence_length:].clone()
        return {"input_ids": input_ids[:, -next_sequence_length:].clone(), "position_ids": pos, **kwargs}


class LinearAttentionLayer:
    """Cache of one layer with a state of fixed size, with the class name that ``transformers`` uses."""

    def __init__(self) -> None:
        """Create an empty layer."""
        self.state: torch.Tensor | None = None


class _StateLayer(torch.nn.Module):
    """Recurrent layer that keeps its state in the cache, or in an attribute of the module."""

    def __init__(self, dim: int, in_module: bool) -> None:
        """Create the layer.

        Args:
            dim: Hidden size.
            in_module: Whether the module keeps the state. Each step then replaces it.
        """
        super().__init__()
        self.mix: torch.nn.Linear = torch.nn.Linear(dim, dim)
        self.in_module: bool = in_module
        self.state: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, cache: Any, _mask: torch.Tensor | None = None) -> torch.Tensor:
        """Run the layer token by token.

        Args:
            x: Hidden state ``[B, S, D]``.
            cache: Cache of this layer.
            _mask: Not used.

        Returns:
            New hidden state.
        """
        old = cache.state
        if old is not None and self.in_module:
            old = self.state
        state, rows = old, []
        for row in x.unbind(1):
            state = torch.tanh(self.mix(row if state is None else row + state))
            rows.append(state)
        assert state is not None
        if self.in_module:
            self.state = state
        if cache.state is None:
            cache.state = state.clone()
        elif not self.in_module:
            cache.state.copy_(state)
        return x + torch.stack(rows, 1)


class _StateLM(_FakeLM):
    """Language model with recurrent layers."""

    def __init__(self, in_module: bool) -> None:
        """Create the model with fixed weights.

        Args:
            in_module: Whether the modules keep the state.
        """
        super().__init__()
        self.layers = torch.nn.ModuleList(_StateLayer(16, in_module) for _ in range(2))


class _StateCache:
    """Cache with recurrent layers."""

    def __init__(self) -> None:
        """Create the cache for two layers."""
        self.layers: list[Any] = [LinearAttentionLayer() for _ in range(2)]

    def get_seq_length(self) -> int:
        """Return the number of cached positions. The layers do not count them.

        Returns:
            Zero.
        """
        return 0


class _Criteria(list[Any]):
    """Stopping criteria list."""

    max_length: int = 0

    def __call__(self, ids: torch.Tensor, scores: Any) -> torch.Tensor:
        """Combine all criteria.

        Args:
            ids: All token IDs.
            scores: Scores of each step.

        Returns:
            Whether each row is finished.
        """
        done = torch.full((ids.shape[0],), ids.shape[1] >= self.max_length)
        for criteria in self:
            done = done | criteria(ids, scores)
        return done


class _Eos:
    """Stop a row after one token ID."""

    def __init__(self, token: int) -> None:
        """Create the criteria.

        Args:
            token: Token ID that ends a row.
        """
        self.eos_token_id: int = token

    def __call__(self, ids: torch.Tensor, _scores: Any) -> torch.Tensor:
        """Check the last token.

        Args:
            ids: All token IDs.

        Returns:
            Whether each row is finished.
        """
        return ids[:, -1] == self.eos_token_id


class _Processors(list[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]):
    """Logits processor list."""

    def __call__(self, ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """Run all processors.

        Args:
            ids: All token IDs.
            scores: Scores of the last position.

        Returns:
            New scores.
        """
        for processor in self:
            scores = processor(ids, scores)
        return scores


def _no_repeat(ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Forbid the last three tokens.

    Args:
        ids: All token IDs.
        scores: Scores of the last position.

    Returns:
        Scores with ``-inf`` for these tokens.
    """
    return scores.scatter(1, ids[:, -3:], float("-inf"))


class _Streamer:
    """Collect streamed tokens."""

    def __init__(self) -> None:
        """Create an empty streamer."""
        self.tokens: list[torch.Tensor] = []
        self.ended: bool = False

    def put(self, value: torch.Tensor) -> None:
        """Store tokens.

        Args:
            value: New tokens.
        """
        self.tokens.append(value.clone())

    def end(self) -> None:
        """Mark the end."""
        self.ended = True


def _run(model: _FakeLM, prompt: torch.Tensor, new: int, *, eos: int | None = None, processors: Any = (), **options: Any) -> torch.Tensor:
    """Generate with the replay loop.

    Args:
        model: Model on any device.
        prompt: Token IDs on the CPU.
        new: Maximum number of new tokens.
        eos: Token ID that ends a row.
        processors: Logits processors.
        **options: ``do_sample``, ``streamer``, and ``windows`` of the cache.

    Returns:
        All token IDs.
    """
    criteria = _Criteria([] if eos is None else [_Eos(eos)])
    criteria.max_length = prompt.shape[1] + new
    config: Any = SimpleNamespace(
        num_beams=1,
        do_sample=options.get("do_sample", False),
        return_dict_in_generate=False,
        output_scores=False,
        output_logits=False,
        _pad_token_tensor=torch.tensor(0),
    )
    torch.manual_seed(11)
    return densor.replay_generate(
        model,
        prompt,
        _Processors(processors),
        criteria,
        config,
        streamer=options.get("streamer"),
        use_cache=True,
        cache=_StateCache() if isinstance(model, _StateLM) else _Cache(2, options.get("windows", ())),
        position_ids=torch.arange(prompt.shape[1]).expand(prompt.shape[0], -1).clone(),
        attention_mask=None,
    )


def _reference(
    model: _FakeLM,
    prompt: torch.Tensor,
    new: int,
    *,
    eos: int | None = None,
    processors: Any = (),
    do_sample: bool = False,
    windows: tuple[int | None, ...] = (),
) -> torch.Tensor:
    """Generate on the CPU without a cache or replay.

    Args:
        model: CPU model.
        prompt: Token IDs.
        new: Maximum number of new tokens.
        eos: Token ID that ends a row.
        processors: Logits processors.
        do_sample: Whether to sample.
        windows: Sliding window of each layer.

    Returns:
        All token IDs.
    """
    torch.manual_seed(11)
    ids, live = prompt, torch.ones(prompt.shape[0], dtype=torch.long)
    with torch.no_grad():
        for _ in range(new):
            pos = torch.arange(ids.shape[1]).expand(ids.shape[0], -1)
            scores = _Processors(processors)(ids, model(ids, pos, _StateCache() if isinstance(model, _StateLM) else _Cache(2, windows)).logits[:, -1])
            token = torch.multinomial(scores.softmax(-1), 1).squeeze(1) if do_sample else scores.argmax(-1)
            token = token * live if eos is not None else token
            ids = torch.cat([ids, token[:, None]], dim=1)
            if eos is not None:
                live = live & (token != eos)
                if not live.any():
                    break
    return ids


def _placed(model: _FakeLM, workers: int) -> _FakeLM:
    """Place a copy of the model on the workers.

    Args:
        model: CPU model.
        workers: Number of workers.

    Returns:
        Placed model.
    """
    last = f"densor:worker:{workers - 1}"
    device_map = {"embed": "densor:worker:0", "layers.0": "densor:worker:0", "layers.1": last, "head": last}
    placed = apply_heterogeneous_dispatch(copy.deepcopy(model), device_map)
    assert isinstance(placed, _FakeLM)
    placed.calls = 0
    return placed


class ReplayGenerateTests(unittest.TestCase):
    """The replay loop gives the tokens of the CPU model."""

    def test_same_tokens_as_the_cpu_model(self) -> None:
        """Greedy, sampling, processors, batches, and an early end work on one and two workers."""
        model = _FakeLM()
        one = torch.tensor([[5, 11, 2, 60, 7]])
        two = torch.tensor([[5, 11, 2, 60, 7], [9, 3, 44, 1, 30]])
        greedy = _reference(model, two, 30, processors=[_no_repeat])
        eos = int(greedy[0, 5 + 14])
        cases: dict[str, tuple[torch.Tensor, dict[str, Any]]] = {
            "greedy": (one, {}),
            "processor": (one, {"processors": [_no_repeat]}),
            "sample": (one, {"do_sample": True}),
            "batch sample": (two, {"do_sample": True}),
            "batch eos": (two, {"processors": [_no_repeat], "eos": eos}),
        }
        for workers in (1, 2):
            segments: list[int] = []

            def _count(steps: list[RecordedStep], _segments: list[int] = segments) -> StepTrace:
                """Record the number of segments of each trace."""
                trace = build_trace(steps)
                _segments.append(len(trace.segments))
                return trace

            with LocalCluster(num_workers=workers, device=Backend.CPU) as cluster, mock.patch("densor.replay.build_trace", _count):
                placed = _placed(model, workers)
                for name, (prompt, options) in cases.items():
                    with self.subTest(case=name, workers=workers):
                        expected = _reference(model, prompt, 30, **options)
                        placed.calls = 0
                        streamer = _Streamer()
                        out = _run(placed, prompt, 30, streamer=streamer, **options)
                        self.assertEqual(out.tolist(), expected.tolist())
                        self.assertEqual(torch.stack(streamer.tokens, dim=1).tolist(), expected[:, 5:].tolist())
                        self.assertTrue(streamer.ended)
                        if name not in ("greedy", "batch eos"):
                            self.assertLess(placed.calls, 20)
                        self.assertFalse(any(w.replay_traces for w in cluster.workers))
            self.assertEqual(len(set(segments)), 1, segments)

    def test_sliding_windows(self) -> None:
        """Replay runs when no window becomes full during the call, and gives the tokens of the CPU model."""
        model = _FakeLM()
        prompts = torch.randint(0, _VOCAB, (2, 40), generator=torch.Generator().manual_seed(2))
        cases = (
            ("never full", 5, 11, (16, 16), True),
            ("one token too many", 5, 12, (16, 16), False),
            ("full after the first token", 14, 20, (16, None), False),
            ("full", 15, 20, (16, 16), True),
            ("full, and a layer without a window", 21, 20, (None, 16), True),
        )
        for workers in (1, 2):
            with LocalCluster(num_workers=workers, device=Backend.CPU):
                placed: Any = _placed(model, workers)
                placed._sample = mock.Mock(return_value="normal loop")
                for name, length, new, windows, replays in cases:
                    with self.subTest(case=name, workers=workers):
                        prompt = prompts[:, :length]
                        options: dict[str, Any] = {"do_sample": True, "windows": windows}
                        placed.calls = 0
                        if not replays:
                            with self.assertLogs("densor.hf_generate", "WARNING") as logs:
                                self.assertEqual(_run(placed, prompt, new, **options), "normal loop")
                            self.assertIn("max_length of 16 or less", logs.output[0])
                            continue
                        out = _run(placed, prompt, new, **options)
                        self.assertEqual(out.tolist(), _reference(model, prompt, new, **options).tolist())
                        self.assertLess(placed.calls, new - 1)

    def test_recurrent_state(self) -> None:
        """A state in the cache replays. A state that the modules replace runs each token from Python."""
        prompt = torch.tensor([[5, 11, 2, 60, 7], [9, 3, 44, 1, 30]])
        for workers in (1, 2):
            with LocalCluster(num_workers=workers, device=Backend.CPU):
                for in_module in (False, True):
                    model = _StateLM(in_module)
                    placed = _placed(model, workers)
                    # The second call starts after the state of the first call.
                    for ids in (prompt, prompt.flip(0)):
                        with self.subTest(workers=workers, in_module=in_module):
                            placed.calls = 0
                            context = self.assertLogs("densor.hf_generate", "WARNING") if in_module else contextlib.nullcontext()
                            with context as logs:
                                out = _run(placed, ids, 16, do_sample=True)
                            self.assertEqual(out.tolist(), _reference(model, ids, 16, do_sample=True).tolist())
                            if logs is not None:
                                self.assertEqual(len(logs.output), 1)
                                self.assertEqual(placed.calls, 16)
                            else:
                                self.assertLess(placed.calls, 8)

    def test_later_calls_record_one_step(self) -> None:
        """A second call with another prompt records one step, and a changed model or batch stays correct."""
        model = _FakeLM()
        other = copy.deepcopy(model)
        torch.nn.init.normal_(other.head.weight, generator=torch.Generator().manual_seed(8))
        ids = torch.randint(0, _VOCAB, (3, 40), generator=torch.Generator().manual_seed(4))
        sample: dict[str, Any] = {"do_sample": True}
        for workers in (1, 2):
            with LocalCluster(num_workers=workers, device=Backend.CPU):
                placed = _placed(model, workers)
                # Name, prompt, options, and the model calls: the prompt and the recorded steps.
                cases: list[tuple[str, torch.Tensor, dict[str, Any], int | None]] = [
                    ("first", ids[:1, :9], sample, 5),
                    ("same length", ids[1:2, :9], sample, 2),
                    ("longer", ids[:1, :23], sample, 2),
                    ("shorter", ids[:1, :2], sample, 2),
                    ("greedy", ids[:1, :9], {}, None),
                    ("batch", ids[:, :9], sample, 5),
                    ("same batch", ids[:, :12], sample, 2),
                    ("window not full", ids[:1, :5], {**sample, "windows": (20, 20)}, 2),
                    ("full window", ids[:1, :20], {**sample, "windows": (16, 16)}, None),
                    ("full window again", ids[:1, :25], {**sample, "windows": (16, 16)}, 3),
                    ("no window again", ids[1:2, :7], sample, 2),
                    ("new weight", ids[:1, :9], sample, 2),
                ]
                for name, prompt, options, calls in cases:
                    with self.subTest(case=name, workers=workers):
                        reference = model
                        if name == "new weight":
                            reference = other
                            placed.head.weight = _placed(other, workers).head.weight
                        placed.calls = 0
                        out = _run(placed, prompt, 14, **options)
                        self.assertEqual(out.tolist(), _reference(reference, prompt, 14, **options).tolist())
                        if calls is not None:
                            self.assertEqual(placed.calls, calls)

    def test_changes_after_the_first_token(self) -> None:
        """A hook of the user, a window that is just full, and a rotary embedding with two forms do not use an old trace."""
        model = _FakeLM()
        ids = torch.randint(0, _VOCAB, (1, 60), generator=torch.Generator().manual_seed(4))
        with LocalCluster(num_workers=1, device=Backend.CPU):
            placed: Any = _placed(model, 1)
            _run(placed, ids[:, :9], 14, do_sample=True)

            def _hook(module: torch.nn.Module, _args: Any, out: torch.Tensor) -> torch.Tensor:
                """Change the logits from the third call on."""
                count["n"] += 1
                return out if count["n"] < 3 else out * 0.25

            count = {"n": 0}
            handle = placed.head.register_forward_hook(_hook)
            out = _run(placed, ids[:, :9], 14, do_sample=True)
            handle.remove()
            count = {"n": 0}
            handle = model.head.register_forward_hook(_hook)
            expected = _reference(model, ids[:, :9], 14, do_sample=True)
            handle.remove()
            self.assertEqual(out.tolist(), expected.tolist())

            original = DynamicSlidingWindowLayer.mask

            def _no_mask(self: DynamicSlidingWindowLayer, count: int, device: torch.device) -> torch.Tensor | None:
                """Use no mask for one token."""
                return None if count == 1 else original(self, count, device)

            for length, new in ((5, 11), (15, 20), (22, 20), (15, 20)):
                with self.subTest(length=length), mock.patch.object(DynamicSlidingWindowLayer, "mask", _no_mask):
                    out = _run(placed, ids[:, :length], new, do_sample=True, windows=(16, 16))
                expected = _reference(model, ids[:, :length], new, do_sample=True, windows=(16, 16))
                self.assertEqual(out.tolist(), expected.tolist())

            placed._sample = mock.Mock(return_value="normal loop")
            rope = {"rope_type": "longrope", "original_max_position_embeddings": 32}
            for found in (rope, {"full_attention": rope, "sliding_attention": {"rope_type": "default"}}):
                placed.config.rope_parameters = found
                for length, new, replays in ((10, 23, True), (10, 24, False), (32, 2, False), (33, 20, True)):
                    with self.subTest(rope=len(found), length=length, new=new):
                        out = _run(placed, ids[:, :length], new, do_sample=True)
                        self.assertEqual(isinstance(out, torch.Tensor), replays)

    def test_weights_that_are_split_over_the_workers(self) -> None:
        """Only one worker looks up a token. A run of tokens on one worker is not a rule for later tokens."""
        model = _FakeLM()
        with LocalCluster(num_workers=2, device=Backend.CPU):
            placed: Any = copy.deepcopy(model).to("densor:0")
            prompt = torch.tensor([[9, 2, 3]])
            want = _reference(model, prompt, 24, do_sample=True)
            self.assertEqual(_run(placed, prompt, 24, do_sample=True).tolist(), want.tolist())

    def test_streamer_can_stop_the_loop(self) -> None:
        """A stop that the streamer requests ends the call at the same token."""
        model = _FakeLM()
        streamer = _Streamer()

        def _stop(ids: torch.Tensor, scores: Any, **_: Any) -> torch.Tensor:
            """Stop after the streamer has seen nine tokens."""
            return torch.full((ids.shape[0],), len(streamer.tokens) >= 9)

        with LocalCluster(num_workers=1, device=Backend.CPU), mock.patch.object(_Criteria, "__call__", side_effect=_stop):
            out = _run(_placed(model, 1), torch.tensor([[5, 11, 2, 60, 7]]), 30, streamer=streamer)
        self.assertEqual(out.shape[1], 5 + 9)

    def test_unsupported_calls_use_the_normal_loop(self) -> None:
        """Each unsupported option calls the loop of the model with the same arguments."""
        model: Any = _FakeLM()
        model._sample = mock.Mock(return_value="sample")
        model._beam_search = mock.Mock(return_value="beams")
        ids = torch.tensor([[1, 2]])
        static = _Cache(1)
        static.layers = [SimpleNamespace(is_sliding=True, sliding_window=8)]
        filled = _Cache(1)
        filled.layers[0].update(torch.zeros(1, 1, 2, 4), torch.zeros(1, 1, 2, 4))
        cases: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
            ("beam", {"num_beams": 2}, {}),
            ("padding", {}, {"attention_mask": torch.tensor([[0, 1]])}),
            ("no cache", {}, {"use_cache": False}),
            ("plain growing", {}, {"cache": static}),
            ("sliding window", {}, {"cache": _Cache(1, (8,))}),
            ("passed a cache", {}, {"cache": filled}),
            ("hidden states", {"output_hidden_states": True}, {}),
        ]
        for text, options, kwargs in cases:
            with self.subTest(text), self.assertLogs("densor.hf_generate", "WARNING") as logs:
                config = SimpleNamespace(**{"num_beams": 1, **options})
                call: dict[str, Any] = {"use_cache": True, "cache": _Cache(1), "attention_mask": None, **kwargs}
                out = densor.replay_generate(model, ids, _Processors(), SimpleNamespace(), config, **call)
                self.assertEqual(out, "beams" if text == "beam" else "sample")
                self.assertIn(text, logs.output[0])


class StepArgumentTests(unittest.TestCase):
    """Rules for the arguments of a step function."""

    def test_arguments_reach_the_workers(self) -> None:
        """Replayed steps use the new argument, and a changed shape is an error."""
        with LocalCluster(num_workers=1, device=Backend.CPU):
            state = {"x": torch.zeros(3).to("densor:0")}

            def _add(value: torch.Tensor) -> torch.Tensor:
                """Add the argument."""
                state["x"] = state["x"] + value.to("densor:0")
                return state["x"].cpu()

            values = [torch.tensor([float(i * i), 2.0**i, -float(i)]) for i in range(12)]
            total = torch.zeros(3)
            with densor.StepReplay(_add) as step:
                for value in values:
                    total = total + value
                    self.assertEqual(step(value).tolist(), total.tolist())
                self.assertTrue(step.replaying)
                with self.assertRaisesRegex(ValueError, "arguments"):
                    step(torch.zeros(2))

    def test_changed_arguments_never_give_a_wrong_result(self) -> None:
        """Arguments that look simple in the recorded steps give the right result or an error later."""
        with LocalCluster(num_workers=1, device=Backend.CPU):
            table = torch.arange(30.0).view(10, 3).to("densor:0")
            square = torch.tensor([[1.0, 2.0], [3.0, 4.0]]).to("densor:0")
            count = {"x": torch.zeros(1, dtype=torch.int64).to("densor:0")}
            zero = count["x"]

            def _scalar(value: torch.Tensor) -> torch.Tensor:
                """Use the argument as a Python number."""
                return (table[:1] * float(value)).cpu()

            def _cast(mask: torch.Tensor) -> torch.Tensor:
                """Upload the argument with another type."""
                return (table[:1] * mask.to(torch.float32).to("densor:0")).cpu()

            def _index(pos: torch.Tensor) -> torch.Tensor:
                """Use the argument as an index."""
                return (table[int(pos)] + 0).cpu()

            def _teacher(target: torch.Tensor) -> torch.Tensor:
                """Read a prediction that is equal to the argument for some steps."""
                count["x"] = count["x"] + 1
                count["x"].cpu()
                return (target.to("densor:0") * 2).cpu()

            def _slice(values: torch.Tensor) -> torch.Tensor:
                """Upload a part of the argument."""
                return (values[1:].to("densor:0") * 2).cpu()

            def _transposed(values: torch.Tensor) -> torch.Tensor:
                """Upload a tensor that is not in row order."""
                return (square * values.to("densor:0")).cpu()

            def _bool(values: torch.Tensor) -> torch.Tensor:
                """Upload a comparison that is equal to the low byte of the argument."""
                return torch.where((values != 0).to("densor:0"), table[0, :1], table[1, :1]).cpu()

            ones = torch.ones(2, 2)
            cases = [
                (_scalar, [torch.tensor(1.0)] * 8 + [torch.tensor(2.0)] * 2),
                (_cast, [torch.tensor([1, 1, 1])] * 8 + [torch.tensor([1, 0, 1])] * 2),
                (_index, [torch.tensor(i) for i in (0, 1, 2, 3, 4, 5, 6, 7, 2, 2)]),
                (_teacher, [torch.tensor([i + 1]) for i in range(8)] + [torch.tensor([50]), torch.tensor([7])]),
                (_slice, [torch.tensor([i, i, i], dtype=torch.int32) for i in (3, 9, 4, 1, 8, 2, 7, 5)] + [torch.tensor([4, 5, 6], dtype=torch.int32)] * 2),
                (_transposed, [(ones * i).t() for i in (3, 9, 4, 1, 8, 2, 7, 5)] + [torch.tensor([[4.0, 5.0], [6.0, 7.0]]).t()] * 2),
                (_bool, [torch.tensor([i]) for i in (0, 1, 1, 0, 1, 0, 0, 1, 256, 512)]),
            ]
            for fn, values in cases:
                with self.subTest(fn=fn.__name__):
                    count["x"] = zero
                    expected = [fn(v).tolist() for v in values]
                    count["x"] = zero
                    with densor.StepReplay(fn, max_record=20) as step:
                        for value, wanted in zip(values, expected, strict=True):
                            try:
                                self.assertEqual(step(value).tolist(), wanted)
                            except densor.ReplayError as exc:
                                self.assertIn("changed", str(exc))

    def test_each_changed_field_is_found(self) -> None:
        """A recorded step with one changed value does not fit a trace, so the trace is not used."""
        cache, steps = TraceCache(), []
        with LocalCluster(num_workers=1, device=Backend.CPU):
            weight = torch.arange(12.0).view(3, 4).to("densor:0")
            state: dict[str, torch.Tensor] = {}

            def _step(token: torch.Tensor) -> torch.Tensor:
                """Append a row to a cache and read it."""
                pos = torch.tensor([state["rows"].shape[0]])
                row = F.embedding(token.to("densor:0"), weight) + pos.to("densor:0").to(torch.float32)
                state["rows"] = torch.cat([state["rows"], row], dim=0)
                return (state["rows"][-1:] * 2).cpu()

            original = TraceCache.find

            def _find(self: TraceCache, step: RecordedStep) -> tuple[StepTrace, StepTrace] | None:
                """Keep each recorded step."""
                steps.append(step)
                return original(self, step)

            with mock.patch.object(TraceCache, "find", _find):
                for length in (3, 8):
                    state["rows"] = torch.ones(length, 4).to("densor:0")
                    with densor.StepReplay(_step, trace_cache=cache) as step:
                        for i, token in enumerate((2, 0, 1, 1, 2, 0, 2)):
                            out = step(torch.tensor([token]))
                            self.assertEqual(out[0, 0].item(), 2 * (4 * token + length + i))
            self.assertEqual(len(steps), 5)
            trace, step = cache.traces[0], steps[-1]
            self.assertEqual(len(rebase_trace(trace, step).commands), len(step.folded))

            def _leaves(value: Any, path: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
                """List the position of each number and each text in a request."""
                items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, (list, tuple)) else None
                return [path] if items is None else [leaf for key, v in items for leaf in _leaves(v, (*path, key))]

            changed = 0
            for pos, command in enumerate(step.folded):
                for path in _leaves(command.req):
                    if path[-1] == "storage_id" or path[0] == "session_id":
                        continue
                    bad = copy.deepcopy(step)
                    owner: Any = bad.folded[pos].req
                    for key in path[:-1]:
                        owner[key] = list(owner[key]) if isinstance(owner[key], tuple) else owner[key]
                        owner = owner[key]
                    value = owner[path[-1]]
                    if value is None:
                        continue
                    # A shard ID of this step in place of another one. For all other fields, a new value.
                    owner[path[-1]] = (not value) if isinstance(value, bool) else value + 1 if isinstance(value, (int, float)) else f"{value}x"
                    # An older shard can have a new ID, for example a weight that was replaced.
                    if str(next(k for k in reversed(path) if isinstance(k, str))).endswith(("id", "ids")) and value < step.first_shard_id:
                        continue
                    with self.subTest(command=str(command.req["cmd"]), path=path), self.assertRaises(TraceMismatchError):
                        rebase_trace(trace, bad)
                    changed += 1
                if command.payload:
                    bad = copy.deepcopy(step)
                    bad.folded[pos].payload = bytes([command.payload[0] ^ 1]) + command.payload[1:]
                    with self.subTest(command=str(command.req["cmd"]), part="payload"), self.assertRaises(TraceMismatchError):
                        rebase_trace(trace, bad)
            self.assertGreater(changed, 20)
            bad = copy.deepcopy(step)
            bad.result_bytes = bytes([bad.result_bytes[0] ^ 1]) + bad.result_bytes[1:]
            with self.assertRaisesRegex(TraceMismatchError, "result"):
                rebase_trace(trace, bad)

    def test_traces_that_one_step_cannot_check(self) -> None:
        """Later calls stay correct when a step uses old results, reads a value in Python, or changes a shard in place."""
        data = torch.arange(4.0)

        def _fibonacci(start: int, device: str) -> Callable[[], torch.Tensor]:
            """Use the results of two steps."""
            old = [data.to(device) + start, data.to(device) * start]

            def _step() -> torch.Tensor:
                old[:] = [old[1], (old[0] + old[1]) * 0.5]
                return old[1].cpu()

            return _step

        def _unread(start: int, device: str) -> Callable[[], torch.Tensor]:
            """Hold the last three results and read only the last one."""
            old = [data.to(device) + start]

            def _step() -> torch.Tensor:
                old[:] = [*old[-2:], old[-1] * 1.5]
                return old[-1].cpu()

            return _step

        def _branch(start: int, device: str) -> Callable[[], torch.Tensor]:
            """Choose the operation in Python. Only later calls change it, in step 3 or 2."""
            old = [data.to(device) + {3: -20, 5: 9, 8: 10}[start]]

            def _step() -> torch.Tensor:
                old[0] = old[0] + 1
                return (old[0] * 2 if bool((old[0][0] < 12).item()) else old[0]).cpu()

            return _step

        def _constants(start: int, device: str) -> Callable[[], torch.Tensor]:
            """Read a weight and a new constant in Python."""
            weight, old = data.to(device), [data.to(device) * start]

            def _step() -> torch.Tensor:
                if float(weight[1]) == 1.0 and float(torch.zeros((), device=device)) == 0.0:
                    old[0] = old[0] + weight
                return old[0].cpu()

            return _step

        def _position(start: int, device: str) -> Callable[[], torch.Tensor]:
            """Choose the operation from the position. Only later calls change it, in step 3 or 2."""
            old, count = [data.to(device)], [{3: -20, 5: 8, 8: 9}[start]]

            def _step() -> torch.Tensor:
                count[0] += 1
                small = torch.arange(count[0], count[0] + 1, device=device) < 11
                old[0] = old[0] + 1 if bool(small[0].item()) else old[0] * 2
                return old[0].cpu()

            return _step

        def _in_place(start: int, device: str) -> Callable[[], torch.Tensor]:
            """Count in place next to a cache that grows."""
            count, rows = torch.zeros(1, 4).to(device), [torch.ones(start, 4).to(device)]

            def _step() -> torch.Tensor:
                count.add_(1.0)
                rows[0] = torch.cat([rows[0], rows[0][-1:] * 0.5 + count])
                return (rows[0][-1:] * 2).cpu()

            return _step

        def _tail(start: int, device: str) -> Callable[[], torch.Tensor]:
            """Make one more unused tensor in each step of a later call."""
            old = [data.to(device)]

            def _step() -> torch.Tensor:
                old[0] = old[0] + 1
                out = old[0].cpu()
                if start > 3:
                    torch.empty(3, device=device)
                return out

            return _step

        # The most recorded steps of each call, or ``None`` if each step can run from Python.
        kinds: list[tuple[str, Callable[[int, str], Callable[[], torch.Tensor]], tuple[int | None, ...]]] = [
            ("two results", _fibonacci, (6, 6, 6)),
            ("unread results", _unread, (7, 7, 7)),
            ("branch", _branch, (4, None, None)),
            ("constants", _constants, (4, 1, 1)),
            ("position", _position, (4, None, None)),
            ("in place", _in_place, (4, 1, 1)),
            ("unused tensor", _tail, (4, 7, 1)),
        ]
        with LocalCluster(num_workers=1, device=Backend.CPU) as cluster:
            for name, make, limits in kinds:
                cache = TraceCache()
                for start, limit in zip((3, 5, 8), limits, strict=True):
                    with self.subTest(step=name, start=start):
                        others = [torch.full((2,), float(i)).to("densor:0") for i in range(8)]
                        fn = mock.Mock(side_effect=make(start, "densor:0"))
                        reference = make(start, "cpu")
                        with densor.StepReplay(fn, trace_cache=cache) as step:
                            for _ in range(10):
                                torch.testing.assert_close(step(), reference())
                            count = len(cluster.workers[0].shards)
                            step()
                            self.assertLessEqual(len(cluster.workers[0].shards), count)
                        if limit is not None:
                            self.assertLessEqual(fn.call_count, limit)
                        self.assertEqual([float(t.cpu()[1]) for t in others], [float(i) for i in range(8)])

    def test_first_step_with_another_constant(self) -> None:
        """The first step counts only if it has the constants of the later steps."""
        for factor, recorded in ((2.0, 4), (3.0, 5)):
            with self.subTest(factor=factor), LocalCluster(num_workers=1, device=Backend.CPU):
                state = {"x": torch.ones(3).to("densor:0"), "n": torch.zeros(1)}

                def _step(state: dict[str, torch.Tensor] = state, factor: float = factor) -> torch.Tensor:
                    """Add an uploaded constant."""
                    state["n"] += 1
                    state["x"] = state["x"] + torch.full((3,), factor if state["n"] == 1 else 2.0).to("densor:0")
                    return state["x"].cpu()

                with densor.StepReplay(_step) as step:
                    values = [float(step()[0]) for _ in range(9)]
                self.assertEqual(values, [1 + factor + 2 * i for i in range(9)])
                self.assertEqual(int(state["n"]), recorded)

    def test_cache_keeps_the_last_used_traces(self) -> None:
        """The cache has at most four traces, and a worker error removes the trace that it used."""
        cache = TraceCache()

        def _run_size(size: int, steps: int = 7) -> int:
            """Run one kind of step and count the recorded steps."""
            state = {"x": torch.ones(size).to("densor:0"), "n": torch.zeros(1)}

            def _step() -> torch.Tensor:
                state["n"] += 1
                state["x"] = state["x"] * 2
                return state["x"].cpu()

            with densor.StepReplay(_step, trace_cache=cache) as step:
                for i in range(steps):
                    self.assertEqual(step().tolist(), [2.0 ** (i + 1)] * size)
            return int(state["n"])

        with LocalCluster(num_workers=1, device=Backend.CPU):
            self.assertEqual([_run_size(n) for n in (1, 2, 3, 4)], [4] * 4)
            self.assertEqual(_run_size(1), 1)
            self.assertEqual(_run_size(5), 4)
            self.assertEqual(len(cache.traces), 4)
            self.assertFalse(any(c.payload or c.response for t in cache.traces for c in t.commands))
            self.assertEqual(_run_size(1), 1)
            with mock.patch("densor.worker.replay.ReplayTrace.run", side_effect=ValueError("broken")), self.assertRaises(densor.ReplayError):
                _run_size(1)
            self.assertEqual(len(cache.traces), 3)
            self.assertEqual([_run_size(1), _run_size(2)], [4, 4])

    def test_new_tensors_avoid_an_offline_worker(self) -> None:
        """During generation, a new tensor does not go to a worker that is offline."""
        with LocalCluster(num_workers=2, device=Backend.CPU):
            cluster = densor.RUNTIME._cluster
            assert cluster is not None
            with densor.RUNTIME.whole_tensors(0):
                self.assertEqual([s.worker_idx for s in densor.RUNTIME._plan_shards((4, 2))], [0])
                with mock.patch.object(cluster.workers[0], "is_degraded", return_value=True):
                    self.assertEqual([s.worker_idx for s in densor.RUNTIME._plan_shards((4, 2))], [1])
            self.assertEqual(len(densor.RUNTIME._plan_shards((4, 2))), 2)

    def test_ambiguous_arguments_wait_for_one_answer(self) -> None:
        """Arguments that look like a position do not start a replay until they differ from it."""
        with LocalCluster(num_workers=1, device=Backend.CPU):
            state = {"pos": 0}

            def _mix(token: torch.Tensor) -> torch.Tensor:
                """Combine a token and a position in a way that shows an exchange."""
                pos = torch.tensor([state["pos"]])
                state["pos"] += 1
                return (token.to("densor:0") * 100 + pos.to("densor:0")).cpu()

            tokens = [0, 1, 2, 3, 4, 5, 9, 2, 7, 1, 1, 8]
            started: list[int] = []
            with densor.StepReplay(_mix, max_record=20) as step:
                for pos, token in enumerate(tokens):
                    if step.replaying:
                        started.append(pos)
                    self.assertEqual(int(step(torch.tensor([token]))), token * 100 + pos)
            self.assertTrue(started)
            self.assertGreater(started[0], 6)


@unittest.skipUnless(_HAS_TRANSFORMERS, "transformers is not installed")
class TransformersTests(unittest.TestCase):
    """Same results as ``model.generate()`` with a real model class."""

    def test_same_result_as_generate(self) -> None:
        """Greedy, sampling, penalties, batches, streaming, scores, and fallbacks match."""
        transformers: Any = importlib.import_module("transformers")
        torch.manual_seed(0)
        config = transformers.Qwen2Config(
            vocab_size=200, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2
        )
        cpu = transformers.Qwen2ForCausalLM(config).eval()
        ids = torch.tensor([[5, 11, 2, 60, 7], [9, 3, 44, 1, 30]])
        padded = {"input_ids": ids, "attention_mask": torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])}
        eos = int(cpu.generate(ids, max_new_tokens=20, do_sample=False, pad_token_id=0)[0, 18])
        cases: dict[str, dict[str, Any]] = {
            "greedy": {"input_ids": ids[:1]},
            "sample": {"input_ids": ids, "do_sample": True, "top_p": 0.9, "temperature": 0.8, "repetition_penalty": 1.1},
            "eos": {"input_ids": ids, "eos_token_id": eos, "min_new_tokens": 3},
            "scores": {"input_ids": ids, "do_sample": True, "return_dict_in_generate": True, "output_scores": True, "output_logits": True},
            "sequences": {"input_ids": ids[:1], "do_sample": True, "num_return_sequences": 3},
            "padding": padded,
            "beams": {"input_ids": ids[:1], "num_beams": 2},
        }
        densor.enable_hf()
        self.addCleanup(densor.disable_hf)
        for workers in (1, 2):
            last = f"densor:worker:{workers - 1}"
            device_map = {"model.embed_tokens": "densor:worker:0", "model.rotary_emb": "densor:worker:0", "model.norm": last, "lm_head": last}
            device_map |= {f"model.layers.{i}": "densor:worker:0" if i < 2 else last for i in range(4)}
            with LocalCluster(num_workers=workers, device=Backend.CPU):
                placed: Any = apply_heterogeneous_dispatch(copy.deepcopy(cpu), device_map)
                for name, options in cases.items():
                    with self.subTest(case=name, workers=workers):
                        call: dict[str, Any] = {"max_new_tokens": 24, "pad_token_id": 0, "do_sample": False, **options}
                        torch.manual_seed(4)
                        expected = cpu.generate(**call)
                        torch.manual_seed(4)
                        calls: list[int] = []
                        hook = placed.register_forward_hook(lambda *_args, calls=calls: calls.append(1))
                        self.addCleanup(hook.remove)
                        streamer = _Streamer() if name != "beams" else None
                        out = densor.generate(placed, streamer=streamer, **call)
                        if name == "scores":
                            for a, b in zip(out.scores, expected.scores, strict=True):
                                torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
                            self.assertEqual(len(out.logits), len(expected.logits))
                            self.assertIsNone(out.cache)
                            out, expected = out.sequences, expected.sequences
                        hook.remove()
                        self.assertEqual(out.tolist(), expected.tolist())
                        if name in ("sample", "scores", "sequences"):
                            self.assertLess(len(calls), 16)
                        if streamer is not None:
                            self.assertEqual(len(streamer.tokens), 1 + expected.shape[1] - 5)
                            self.assertTrue(streamer.ended)


if __name__ == "__main__":
    unittest.main()
