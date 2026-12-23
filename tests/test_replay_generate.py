"""Tests for step replay with step arguments and for generation with replay."""

from __future__ import annotations

import contextlib
import copy
import functools
import importlib.util
import logging
import math
import unittest
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import torch
import torch.nn.functional as F

import densor
from densor.client import WorkerError
from densor.enums import Backend
from densor.hf_generate import _MASK_TYPES
from densor.hf_guesses import DraftModel, PromptLookup
from densor.hf_placement import apply_heterogeneous_dispatch
from densor.judge.cluster import LocalCluster
from densor.replay import (
    RecordedStep,
    ReplayError,
    StepTrace,
    TraceCache,
    TraceMismatchError,
    build_trace,
    rebase_trace,
)
from densor.worker.replay import ReplayTrace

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

    def crop(self, count: int) -> None:
        """Remove the last tokens.

        Args:
            count: Number of tokens as a negative number, or 0.
        """
        if count and self.keys is not None and self.values is not None:
            self.keys, self.values = self.keys[:, :, :count], self.values[:, :, :count]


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
        self.record_past: bool = False

    def activate_past_recording(self) -> None:
        """Keep all tokens until the next :meth:`crop`."""
        self.record_past = True

    def crop(self, count: int) -> None:
        """Remove the last tokens, and then the ones before the window.

        Args:
            count: Number of tokens as a negative number, or 0.

        Raises:
            RuntimeError: If the window dropped tokens that are necessary now.
        """
        if self.cumulative_length >= self.sliding_window and not self.record_past:
            raise RuntimeError("the window dropped old tokens")
        super().crop(count)
        self.cumulative_length += count
        if self.keys is not None and self.values is not None:
            self.keys, self.values = (t[:, :, 1 - self.sliding_window :] for t in (self.keys, self.values))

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
        if self.record_past:
            return keys, values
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


class DummyLayer:
    """Layer without data, as ``transformers`` has for a model layer that needs no cache of its own."""

    def __init__(self) -> None:
        """Create the layer."""
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None

    def crop(self, count: int) -> None:
        """Do nothing.

        Args:
            count: Number of tokens as a negative number, or 0.
        """


class _Cache:
    """List of growing layers."""

    def __init__(self, count: int, windows: tuple[int | None, ...] = ()) -> None:
        """Create the cache.

        Args:
            count: Number of layers.
            windows: Sliding window of each layer, or nothing for layers that keep all tokens. A window of 0 gives
                a layer without data.
        """
        found = windows or (None,) * count
        self.layers: list[Any] = [
            DynamicLayer() if w is None else DynamicSlidingWindowLayer(w) if w else DummyLayer() for w in found
        ]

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

    def crop(self, count: int) -> None:
        """Remove the last tokens from each layer.

        Args:
            count: Number of tokens as a negative number, or 0.
        """
        for layer in self.layers:
            layer.crop(count)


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
        new, seen = q.shape[2], k.shape[2]
        if mask is None and not first and new > 1:
            # As in ``transformers``, each worker makes the mask, because its size changes.
            last = torch.arange(new, device=x.device).unsqueeze(1) + (seen - new)
            mask = (torch.arange(seen, device=x.device).unsqueeze(0) <= last)[None, None]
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
        # Tokens that the model looks for in Python in each step, as GPT-2 does for its padding token.
        self.watched: tuple[int, ...] = ()
        # What the model does with a mask with four dimensions: "use", "add" to the scores also if it is
        # ``bool``, "ignore", "reject", or "fail" because of a worker.
        self.wide_mask: str = "use"
        # Number of positions that the model has.
        self.positions: int = 1 << 20

    def get_input_embeddings(self) -> torch.nn.Embedding:
        """Return the table of the tokens.

        Returns:
            Embedding.
        """
        return self.embed

    def _attention_mask(self, mask: torch.Tensor, count: int, device: torch.device) -> torch.Tensor | None:
        """Create the mask of the layers, with the rules of ``transformers``.

        Args:
            mask: Mask ``[B, S]`` or ``[B, 1, 1, S]``.
            count: Number of new tokens.
            device: Device of the hidden state.

        Returns:
            Mask with four dimensions, or ``None`` if each token sees all earlier ones.

        Raises:
            ValueError: If the model does not accept the mask.
            WorkerError: If the test asks for an error of a worker.
        """
        if mask.ndim == 4:
            if self.wide_mask == "fail":
                raise WorkerError("worker:0", "OutOfMemoryError: no memory")
            if self.wide_mask == "add":
                return mask.to(self.embed.weight.dtype)
            if self.wide_mask == "reject":
                raise ValueError("the mask needs two dimensions")
            return mask if self.wide_mask == "use" else None
        mask = mask.to(device)
        if int(mask.sum().item()) == mask.numel():
            return None
        length = mask.shape[1]
        causal = torch.ones(length, length, dtype=torch.bool).tril()[-count:]
        return causal[None, None].to(device) & mask.bool()[:, None, None, :]

    def forward(
        self, input_ids: torch.Tensor, position_ids: torch.Tensor | None = None, cache: Any = None, attention_mask: torch.Tensor | None = None, **_: Any
    ) -> Any:
        """Compute logits.

        Args:
            input_ids: Token IDs.
            position_ids: Position of each token. ``None`` continues after the cache.
            cache: Key-value cache.
            attention_mask: Mask of the padding, or ``None``.
            **_: Unused arguments.

        Returns:
            Object with ``logits`` and ``cache``.

        Raises:
            IndexError: If a position is too large.
        """
        self.calls += 1
        if cache.get_seq_length() + input_ids.shape[1] > self.positions:
            raise IndexError("the model has no such position")
        device = self.embed.weight.device
        input_ids = input_ids.to(device)
        for token in self.watched:
            (input_ids[:, -1:] == token).any().item()
        if position_ids is None:
            start = cache.get_seq_length()
            position_ids = torch.arange(start, start + input_ids.shape[1])[None]
        x = self.embed(input_ids)
        x = x + torch.sin(position_ids.to(device).to(torch.float32) * 0.7).unsqueeze(-1)
        # One mask on the first worker serves all layers with a window.
        sliding = next((kv for kv in cache.layers if isinstance(kv, DynamicSlidingWindowLayer)), None)
        mask = sliding.mask(input_ids.shape[1], x.device) if sliding is not None else None
        padding = self._attention_mask(attention_mask, input_ids.shape[1], x.device) if attention_mask is not None else None
        for layer, kv in zip(self.layers, cache.layers, strict=True):
            if isinstance(kv, DummyLayer):
                x = x + F.silu(cast(_Layer, layer).mlp(x))
            else:
                x = layer(x, kv, mask if isinstance(kv, DynamicSlidingWindowLayer) else padding)
        return SimpleNamespace(logits=self.head(x), cache=cache)

    def _prefill(self, input_ids: torch.Tensor, config: Any, kwargs: dict[str, Any], is_first_iteration: bool = True) -> Any:
        """Run the prompt. Only the new tokens run if the cache has a part of it."""
        mask = kwargs.get("attention_mask")
        length = mask.shape[1] if mask is not None else getattr(config, "_mask_length", -1)
        if length == input_ids.shape[1]:
            input_ids = input_ids[:, kwargs["cache"].get_seq_length() :]
        return self(input_ids=input_ids, **{**kwargs, "position_ids": kwargs["position_ids"][:, -input_ids.shape[1] :]})

    def _update_model_kwargs_for_generation(self, _outputs: Any, kwargs: dict[str, Any], **_: Any) -> dict[str, Any]:
        """Add one position."""
        pos = kwargs["position_ids"]
        kwargs["position_ids"] = torch.cat([pos, pos[:, -1:] + 1], dim=1)
        if kwargs.get("attention_mask") is not None:
            mask = kwargs["attention_mask"]
            kwargs["attention_mask"] = torch.cat([mask, mask[:, -1:]], dim=1)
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
        inputs = {"input_ids": input_ids[:, -next_sequence_length:].clone(), **kwargs}
        if "position_ids" in kwargs:
            inputs["position_ids"] = kwargs["position_ids"][:, -next_sequence_length:].clone()
        return inputs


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
        **options: ``do_sample``, ``streamer``, number of guesses for the ``lookup``, ``guesser``, ``windows`` of the cache, ``mask`` of the padding, and the
            ``cache`` of an earlier call.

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
        _mask_length=options.get("length", prompt.shape[1]),
        prompt_lookup_num_tokens=options.get("lookup"),
    )
    torch.manual_seed(11)
    mask: torch.Tensor | None = options.get("mask")
    cache = options.get("cache")
    if cache is not None:
        cache._is_user_defined = True
    return densor.replay_generate(
        model,
        prompt,
        _Processors(processors),
        criteria,
        config,
        streamer=options.get("streamer"),
        guesser=options.get("guesser"),
        use_cache=True,
        cache=cache if cache is not None else _StateCache() if isinstance(model, _StateLM) else _Cache(2, options.get("windows", ())),
        position_ids=_positions(torch.ones(prompt.shape[0], config._mask_length) if mask is None else mask)[:, -prompt.shape[1] :],
        attention_mask=mask,
    )


def _positions(mask: torch.Tensor) -> torch.Tensor:
    """Count the tokens of each row without the padding.

    Args:
        mask: Attention mask ``[B, S]``.

    Returns:
        Position IDs ``[B, S]``.
    """
    return (mask.long().cumsum(-1) - 1).clamp(min=0)


def _reference(
    model: _FakeLM,
    prompt: torch.Tensor,
    new: int,
    *,
    eos: int | None = None,
    processors: Any = (),
    do_sample: bool = False,
    windows: tuple[int | None, ...] = (),
    mask: torch.Tensor | None = None,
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
        mask: Attention mask of the padding.

    Returns:
        All token IDs.
    """
    torch.manual_seed(11)
    ids, live = prompt, torch.ones(prompt.shape[0], dtype=torch.long)
    with torch.no_grad():
        for _ in range(new):
            seen = torch.ones(ids.shape, dtype=torch.long)
            if mask is not None:
                seen[:, : mask.shape[1]] = mask
            cache = _StateCache() if isinstance(model, _StateLM) else _Cache(2, windows)
            logits = model(ids, _positions(seen), cache, attention_mask=None if mask is None else seen).logits
            scores = _Processors(processors)(ids, logits[:, -1])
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
            ("a layer without data", 5, 20, (None, 0), True),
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
        model.config.sliding_window = 8
        config_length = {"_mask_length": 6}
        window = _Cache(1, (10,))
        window.layers[0].update(torch.zeros(1, 1, 4, 4), torch.zeros(1, 1, 4, 4))
        other: Any = _Cache(1)
        other._is_user_defined = True
        filled = _Cache(1)
        filled.layers[0].update(torch.zeros(1, 1, 2, 4), torch.zeros(1, 1, 2, 4))
        cases: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
            ("beam", {"num_beams": 2}, {}),
            ("padding", {}, {"attention_mask": torch.tensor([[0, 1]]), "cache": _Cache(1, (3,))}),
            ("no cache", {}, {"use_cache": False}),
            ("plain growing", {}, {"cache": static}),
            ("sliding window", {}, {"cache": _Cache(1, (8,))}),
            # The cache has 4 tokens, and the call gets 2 tokens and makes 6. The window is full with 9 tokens.
            ("a max_length of 6 or less", config_length, {"cache": window}),
            ("passed a cache with other layers", {}, {"cache": other}),
            ("passed a cache without the sliding window", {}, {"cache": filled}),
            ("hidden states", {"output_hidden_states": True}, {}),
        ]
        for text, options, kwargs in cases:
            # Another change can add a known kind of layer that holds more than keys and values.
            plain = frozenset() if "other layers" in text else frozenset({"DynamicLayer", "DynamicSlidingWindowLayer"})
            with (
                self.subTest(text),
                self.assertLogs("densor.hf_generate", "WARNING") as logs,
                mock.patch("densor.hf_generate._PLAIN_LAYERS", plain),
            ):
                limit = 8 if options is config_length else None
                config = SimpleNamespace(**{"num_beams": 1, **options})
                call: dict[str, Any] = {"use_cache": True, "cache": _Cache(1), "attention_mask": None, **kwargs}
                out = densor.replay_generate(model, ids, _Processors(), SimpleNamespace(max_length=limit), config, **call)
                self.assertEqual(out, "beams" if text == "beam" else "sample")
                self.assertIn(text, logs.output[0])

    def test_left_padding(self) -> None:
        """A batch with left padding replays, or runs from Python if the model has no use for a 4D mask."""
        model = _FakeLM()
        ids = torch.randint(1, _VOCAB, (3, 12), generator=torch.Generator().manual_seed(4))
        mask = torch.ones_like(ids)
        mask[1, :3], mask[2, :7] = 0, 0
        for workers, cases in (
            (1, (("use", torch.float64),)),
            (2, (("use", torch.float32), ("ignore", torch.float32), ("reject", torch.float32))),
        ):
            with LocalCluster(num_workers=workers, device=Backend.CPU):
                for kind, dtype in cases:
                    source = copy.deepcopy(model).to(dtype)
                    placed = _placed(source, workers)
                    placed.wide_mask = kind
                    # The prompt, the comparison of the masks in the first call, and the recorded steps.
                    for length, options, calls in ((12, {"do_sample": True}, 8), (10, {"processors": [_no_repeat]}, 2)):
                        with self.subTest(kind=kind, dtype=dtype, workers=workers, length=length):
                            call: dict[str, Any] = {**options, "mask": mask[:, -length:]}
                            expected = _reference(source, ids[:, -length:], 11, **call)
                            placed.calls = 0
                            with self.assertLogs("densor.hf_generate", "WARNING") as logs:
                                logging.getLogger("densor.hf_generate").warning("no other message")
                                out = _run(placed, ids[:, -length:], 11, **call)
                            self.assertEqual(out.tolist(), expected.tolist())
                            if kind == "use":
                                self.assertEqual((placed.calls, len(logs.output)), (calls, 1))
                            else:
                                self.assertGreaterEqual(placed.calls, 11)
                                self.assertIn("4D attention mask", logs.output[1])

    def test_first_padded_batch_does_not_decide(self) -> None:
        """One padding token in a long prompt does not change the logits. The mask of later batches is still right."""
        model = _FakeLM()
        ids = torch.randint(1, _VOCAB, (2, 3000), generator=torch.Generator().manual_seed(4))
        mask = torch.ones_like(ids)
        mask[1, 0] = 0
        short = torch.ones(2, 12, dtype=torch.long)
        short[1, :8] = 0
        with LocalCluster(num_workers=2, device=Backend.CPU):
            placed = _placed(model, 2)
            placed.wide_mask = "add"
            for first, second, new, sample in ((ids, mask, 2, False), (ids[:, :12], short, 12, True)):
                expected = _reference(model, first, new, mask=second, do_sample=sample)
                out = _run(placed, first, new, mask=second, do_sample=sample)
                self.assertEqual(out.tolist(), expected.tolist())
                self.assertEqual(list(_MASK_TYPES[placed].values()), [torch.float32])
            # Without attention, no mask changes the logits. Such a test has no answer.
            state = model.state_dict()
            for i in range(2):
                state[f"layers.{i}.qkv.2.weight"].zero_()
            placed = _placed(model, 2)
            with self.assertLogs("densor.hf_generate", "WARNING") as logs:
                out = _run(placed, ids[:, :12], 6, mask=short)
            self.assertEqual(out.tolist(), _reference(model, ids[:, :12], 6, mask=short).tolist())
            self.assertIn("almost no effect", logs.output[0])
            self.assertEqual(_MASK_TYPES[placed], {})

    def test_padded_prompt_that_uses_each_position(self) -> None:
        """The test of the mask does not run a step that the call does not need."""
        model = _FakeLM()
        ids = torch.randint(1, _VOCAB, (2, 12), generator=torch.Generator().manual_seed(4))
        mask = torch.ones_like(ids)
        mask[1, :5] = 0
        with LocalCluster(num_workers=2, device=Backend.CPU):
            placed = _placed(model, 2)
            placed.positions = 12
            self.assertEqual(_run(placed, ids, 1, mask=mask).tolist(), _reference(model, ids, 1, mask=mask).tolist())
            self.assertEqual(placed.calls, 1)

    def test_worker_errors(self) -> None:
        """A worker error is no answer of the model about the mask, and it is no changed value."""
        model = _FakeLM()
        ids = torch.randint(1, _VOCAB, (2, 12), generator=torch.Generator().manual_seed(4))
        mask = torch.ones_like(ids)
        mask[1, :5] = 0
        options: dict[str, Any] = {"mask": mask, "do_sample": True}
        expected = _reference(model, ids, 11, **options).tolist()
        run = ReplayTrace.run

        def _fail(trace: ReplayTrace, *args: Any, **kwargs: Any) -> Any:
            """Fail in the third replayed step."""
            if any(segment.step >= 2 for segment in trace.segments.values()):
                raise RuntimeError("no memory")
            return run(trace, *args, **kwargs)

        with LocalCluster(num_workers=2, device=Backend.CPU) as cluster:
            placed = _placed(model, 2)
            placed.wide_mask = "fail"
            with self.assertLogs("densor.hf_generate", "WARNING") as logs:
                self.assertEqual(_run(placed, ids, 11, **options).tolist(), expected)
            self.assertIn("OutOfMemoryError: no memory", logs.output[0])
            placed.wide_mask, placed.calls = "use", 0
            self.assertEqual(_run(placed, ids, 11, **options).tolist(), expected)
            self.assertLess(placed.calls, 11)
            placed.calls = 0
            with mock.patch.object(ReplayTrace, "run", _fail), self.assertRaises(ReplayError) as caught:
                _run(placed, ids, 11, **options)
            self.assertIs(type(caught.exception), ReplayError)
            self.assertLess(placed.calls, 11)
            self.assertFalse(any(w.replay_traces for w in cluster.workers))

    def test_changed_value_in_python(self) -> None:
        """A value that the model reads in Python changes. The call goes on with the same tokens and random numbers."""
        model = _FakeLM()
        ids = torch.randint(0, _VOCAB, (2, 9), generator=torch.Generator().manual_seed(4))
        sample: dict[str, Any] = {"do_sample": True}
        expected = _reference(model, ids, 40, **sample)
        after = torch.rand(1)
        steps = expected[:, 9:].T.tolist()
        # Tokens that no row has before, with enough steps between them to start replay again.
        late = [(i, row[0]) for i, row in enumerate(steps) if i > 7 and all(row[0] not in old for old in steps[:i])]
        first, second = late[0][1], next(token for i, token in late if i > late[0][0] + 6)
        with LocalCluster(num_workers=2, device=Backend.CPU) as cluster:
            for restarts, tokens, limit in ((2, [first, second], 3), (1, [first], 0)):
                placed = _placed(model, 2)
                placed.watched = tuple(tokens)
                streamer = _Streamer()
                cache = _Cache(2)
                with (
                    mock.patch("densor.hf_generate._MAX_RESTARTS", limit),
                    self.assertLogs("densor.hf_generate", "WARNING") as logs,
                ):
                    out = _run(placed, ids, 40, streamer=streamer, cache=cache, **sample)
                self.assertEqual(out.tolist(), expected.tolist())
                self.assertEqual(torch.rand(1).tolist(), after.tolist())
                self.assertEqual(torch.stack(streamer.tokens, dim=1).tolist(), expected[:, 9:].tolist())
                self.assertGreaterEqual(len(logs.output), restarts)
                self.assertFalse(any(w.replay_traces for w in cluster.workers))
                self.assertEqual(cache.get_seq_length(), 48)
                if limit:
                    self.assertLess(placed.calls, 36)

    def test_chat_turns_with_one_cache(self) -> None:
        """Each turn runs only the new tokens, replays, and leaves the cache of the CPU model."""
        model = _FakeLM()
        text = torch.randint(1, _VOCAB, (2, 60), generator=torch.Generator().manual_seed(4))
        padding = torch.ones(2, 9, dtype=torch.long)
        padding[1, :4] = 0
        cases: tuple[tuple[str, tuple[int | None, ...], torch.Tensor | None, bool], ...] = (
            ("whole sequence", (), None, False),
            ("only new tokens", (), None, True),
            ("padding", (), padding, False),
            ("layer without data", (None, 0), None, False),
            ("full window", (8, None), None, False),
        )
        with LocalCluster(num_workers=2, device=Backend.CPU) as cluster:
            placed = _placed(model, 2)
            for name, windows, mask, only_new in cases:
                with self.subTest(case=name):
                    cache, ids = _Cache(2, windows), text[:, :9]
                    for turn in range(3):
                        seen = cache.get_seq_length() if only_new else 0
                        options: dict[str, Any] = {"do_sample": True, "mask": mask}
                        expected = _reference(model, ids, 10, windows=windows, **options)
                        placed.calls = 0
                        out = _run(placed, ids[:, seen:], 10, cache=cache, length=ids.shape[1], **options)
                        self.assertEqual(out.tolist(), expected[:, seen:].tolist())
                        self.assertLess(placed.calls, 9)
                        # The last token is not in the cache.
                        wanted = _Cache(2, windows)
                        full = torch.ones(2, expected.shape[1] - 1, dtype=torch.long)
                        if mask is not None:
                            full[:, : mask.shape[1]] = mask
                        with torch.no_grad():
                            model(expected[:, :-1], _positions(full), wanted, attention_mask=None if mask is None else full)
                        self.assertEqual(cache.get_seq_length(), wanted.get_seq_length())
                        for worker, (a, b) in enumerate(zip(cache.layers, wanted.layers, strict=True)):
                            if b.keys is None:
                                self.assertIsNone(a.keys)
                                continue
                            torch.testing.assert_close(a.keys.cpu(), b.keys)
                            torch.testing.assert_close(a.values.cpu(), b.values)
                            # On another worker, each later step would move data between the workers.
                            shards = [sh for t in (a.keys, a.values) for sh in densor.RUNTIME._get_entry(t).shards]
                            self.assertEqual({sh.worker_idx for sh in shards}, {worker})
                        ids = torch.cat([expected, text[:, 9 + 5 * turn : 14 + 5 * turn]], dim=1)
                        if mask is not None:
                            mask = torch.cat([full, torch.ones(2, 6, dtype=torch.long)], dim=1)
            # An error during a replayed step gives the cache of the last turn back.
            before, keys = cache.get_seq_length(), cache.layers[1].keys.cpu()
            streamer = _Streamer()
            with mock.patch.object(streamer, "put", side_effect=[None] * 7 + [KeyError("stop")]), self.assertRaises(KeyError):
                _run(placed, ids, 10, cache=cache, streamer=streamer, windows=windows)
            self.assertEqual(cache.get_seq_length(), before)
            self.assertEqual(cache.layers[1].keys.cpu().tolist(), keys.tolist())
            self.assertFalse(any(w.replay_traces for w in cluster.workers))

    def test_changed_value_in_a_chat_turn(self) -> None:
        """A restart in a later turn keeps the tokens of the earlier turns."""
        model = _FakeLM()
        first = torch.randint(0, _VOCAB, (2, 9), generator=torch.Generator().manual_seed(4))
        ids = torch.cat([_reference(model, first, 10, do_sample=True), first[:, :4]], dim=1)
        expected = _reference(model, ids, 20, do_sample=True)
        steps = expected[:, ids.shape[1] :].T.tolist()
        token = next(row[0] for i, row in enumerate(steps) if i > 7 and all(row[0] not in old for old in steps[:i]))
        with LocalCluster(num_workers=2, device=Backend.CPU):
            for only_new in (False, True):
                with self.subTest(only_new=only_new):
                    placed, cache = _placed(model, 2), _Cache(2)
                    _run(placed, first, 10, cache=cache, do_sample=True)
                    placed.watched = (token,)
                    seen = cache.get_seq_length() if only_new else 0
                    with self.assertLogs("densor.hf_generate", "WARNING") as logs:
                        out = _run(placed, ids[:, seen:], 20, cache=cache, length=ids.shape[1], do_sample=True)
                    self.assertEqual(out.tolist(), expected[:, seen:].tolist())
                    self.assertIn("runs its", logs.output[0])
                    self.assertEqual(cache.get_seq_length(), expected.shape[1] - 1)

    def test_inputs_of_generate(self) -> None:
        """Keyword inputs keep their names, and floating inputs go to the workers."""

        class _Vision(torch.nn.Linear):
            """Model whose first input is an image."""

            def generate(self, pixel_values: torch.Tensor | None = None, streamer: Any = None, **kwargs: Any) -> dict[str, Any]:
                """Return the inputs."""
                return {"pixel_values": pixel_values, **kwargs}

        image, ids = torch.rand(3, 4), torch.tensor([[1, 2]])
        with LocalCluster(num_workers=2, device=Backend.CPU):
            model = apply_heterogeneous_dispatch(_Vision(4, 2), {"": "densor:worker:1"})
            for args, kwargs in (((), {"pixel_values": image}), ((image,), {})):
                got = densor.generate(model, *args, input_ids=ids, attention_mask=ids, assistant_model=_FakeLM(), **kwargs)
                self.assertEqual(got["pixel_values"].device.type, Backend.DENSOR)
                self.assertEqual(got["pixel_values"].cpu().tolist(), image.tolist())
                self.assertEqual((got["input_ids"].device.type, got["attention_mask"].device.type), ("cpu", "cpu"))
                self.assertNotIn("assistant_model", got)
            places = torch.zeros(3, 2, 2, dtype=torch.long)
            got = densor.generate(model, input_ids=ids, pixel_values=image, image_position_ids=places)
            self.assertEqual((got["input_ids"].device.type, got["image_position_ids"].device.type), ("cpu", Backend.DENSOR))
            # These describe the text, also when they are longer than the token IDs.
            longer = {name: torch.ones(1, 5, dtype=torch.long) for name in ("attention_mask", "decoder_input_ids")}
            got = densor.generate(model, input_ids=ids, **longer)
            self.assertEqual({got[name].device.type for name in ("input_ids", *longer)}, {"cpu"})
            got = densor.generate(model, pixel_values=image, attention_mask=ids, decoder_input_ids=ids)
            self.assertEqual({v.device.type for v in got.values() if isinstance(v, torch.Tensor)}, {Backend.DENSOR})

    def test_whole_batches(self) -> None:
        """A forward and a backward step give the CPU values, and each hidden state stays on one worker."""
        model = _FakeLM()
        ids = torch.randint(0, _VOCAB, (4, 6), generator=torch.Generator().manual_seed(4))
        pos = torch.arange(6).expand(4, -1)
        model(ids, pos, _Cache(2)).logits.square().mean().backward()
        with LocalCluster(num_workers=2, device=Backend.CPU):
            placed = _placed(model, 2)
            placed.zero_grad()
            shards: list[int] = []
            for layer in placed.layers:
                layer.register_forward_hook(lambda _m, _a, out: shards.append(len(densor.RUNTIME._get_entry(out).shards)))
            planned: list[int] = []
            plan = densor.RUNTIME._plan_shards

            def _count(*args: Any, **kwargs: Any) -> Any:
                """Record the number of shards of each new tensor."""
                found = plan(*args, **kwargs)
                planned.append(len(found))
                return found

            with densor.whole_batches(placed):
                loss = placed(ids, pos, _Cache(2)).logits.square().mean()
                with mock.patch.object(densor.RUNTIME, "_plan_shards", _count):
                    loss.backward()
            self.assertEqual(shards, [1, 1])
            # Autograd runs the backward pass in another thread.
            self.assertEqual(set(planned), {1})
            # The normal loop of ``transformers`` has the same rule. It ends with the context.
            placed_model: Any = placed
            placed_model._sample = lambda *_args, **_kwargs: len(plan((4, 2)))
            config = SimpleNamespace(num_beams=1)
            self.assertEqual(densor.replay_generate(placed, ids, _Processors(), SimpleNamespace(), config, use_cache=False), 1)
            self.assertEqual(len(plan((4, 2))), 2)
            for a, b in zip(placed.parameters(), model.parameters(), strict=True):
                assert a.grad is not None and b.grad is not None
                torch.testing.assert_close(a.grad.cpu(), b.grad)
            split = copy.deepcopy(model).to("densor:0")
            with densor.whole_batches(split):
                self.assertEqual(len(densor.RUNTIME._plan_shards((4, 2))), 2)


class _KnownText:
    """Source that knows the right text and gives wrong guesses in a part of it."""

    def __init__(self, text: torch.Tensor, count: int, wrong: range = range(0)) -> None:
        """Create the source.

        Args:
            text: Right tokens of the whole call.
            count: Number of guesses for each row.
            wrong: Positions at which all guesses are wrong.
        """
        self.text: torch.Tensor = torch.cat([text, text[:, :count]], dim=1)
        self.count: int = count
        self.free: bool = True
        self.wrong: range = wrong
        self.closed: int = 0

    def start(self, ids: torch.Tensor, max_length: int | None) -> str | None:
        """Do nothing.

        Args:
            ids: Prompt.
            max_length: Longest result.

        Returns:
            ``None``.
        """
        return None

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        """Guess.

        Args:
            ids: All token IDs so far.

        Returns:
            Guesses.
        """
        length = ids.shape[1]
        guesses = self.text[:, length : length + self.count]
        return (guesses + 1) % _VOCAB if length in self.wrong else guesses.clone()

    def close(self) -> None:
        """Count the calls."""
        self.closed += 1


def _ends_first_row(length: int, call: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """Make criteria that also end the first row at one length.

    Args:
        length: Number of tokens at which the row ends.
        call: Method that combines the other criteria.

    Returns:
        New method.
    """

    def _call(self: _Criteria, ids: torch.Tensor, scores: Any) -> torch.Tensor:
        """Combine the criteria."""
        done = call(self, ids, scores)
        done[0] |= ids.shape[1] >= length and len(self) == 0
        return done

    return _call


class SpeculativeTests(unittest.TestCase):
    """The model checks several guessed tokens in one step, and the result does not change."""

    def setUp(self) -> None:
        """Create a model, a prompt, and the cache of a draft model without ``transformers``."""
        self.model: _FakeLM = _FakeLM()
        self.ids: torch.Tensor = torch.randint(1, _VOCAB, (2, 14), generator=torch.Generator().manual_seed(4))
        patch = mock.patch("densor.hf_guesses._new_cache", lambda config: _Cache(2, getattr(config, "windows", ())))
        patch.start()
        self.addCleanup(patch.stop)

    def test_prompt_lookup(self) -> None:
        """The longest match wins, a match near the end continues with its guesses, and other rows repeat a token."""
        source = PromptLookup(4, 2)
        ids = torch.tensor([[1, 2, 3, 9, 2, 5, 6, 1, 2], [7, 8, 7, 8, 7, 8, 7, 8, 7], [1, 2, 3, 4, 5, 6, 7, 8, 9]])
        self.assertIsNone(source.start(ids[:, :5], None))
        self.assertEqual(source(ids).tolist(), [[3, 9, 2, 5], [8, 7, 8, 7], [9, 9, 9, 9]])
        ids = torch.cat([ids, torch.tensor([[3], [8], [4]])], dim=1)
        self.assertEqual(source(ids).tolist(), [[9, 2, 5, 6], [7, 8, 7, 8], [5, 6, 7, 8]])
        self.assertEqual(PromptLookup(2).max_ngram, 3)

    def test_same_tokens_with_fewer_steps(self) -> None:
        """Greedy and sampled tokens, ended rows, processors, and full windows give the tokens of the CPU model."""
        new, start = 30, self.ids.shape[1]
        cases: list[tuple[str, dict[str, Any], tuple[int | None, ...]]] = [
            ("greedy", {}, ()),
            ("sample", {"do_sample": True}, ()),
            ("processors", {"processors": [_no_repeat], "do_sample": True}, ()),
            ("eos", {"do_sample": True, "eos": 0}, ()),
            ("full window", {"do_sample": True}, (8, None)),
        ]
        with LocalCluster(num_workers=2, device=Backend.CPU) as cluster:
            for name, options, windows in cases:
                placed = _placed(self.model, 2)
                if name == "eos":
                    text = _reference(self.model, self.ids, new, do_sample=True)
                    options["eos"] = int(text[0, start + 11])
                want = _reference(self.model, self.ids, new, windows=windows, **options)
                for count, wrong in ((3, range(start + 5, start + 9)), (1, range(0)), (6, range(0, 100, 5))):
                    with self.subTest(name, count=count):
                        padded = torch.cat([want, torch.zeros(2, new, dtype=torch.long)], dim=1)
                        source, streamer = _KnownText(padded, count, wrong), _Streamer()
                        placed.calls = 0
                        out = _run(placed, self.ids, new, guesser=source, streamer=streamer, windows=windows, **options)
                        self.assertEqual(out.tolist(), want.tolist())
                        self.assertEqual(torch.stack(streamer.tokens, dim=1).tolist(), want[:, start:].tolist())
                        # The prompt and the recorded steps run from Python. All others run on the workers.
                        self.assertLess(placed.calls, 10)
                        self.assertGreater(source.closed, 0)
                self.assertEqual(_run(placed, self.ids, new, lookup=3, windows=windows, **options).tolist(), want.tolist())
            self.assertFalse(any(w.replay_traces for w in cluster.workers))

    def test_draft_model(self) -> None:
        """A draft model on one worker, on both workers, or on the CPU gives the same tokens."""
        want = _reference(self.model, self.ids, 30)
        other = copy.deepcopy(self.model)
        torch.nn.init.normal_(other.head.weight, generator=torch.Generator().manual_seed(1))
        with LocalCluster(num_workers=2, device=Backend.CPU) as cluster:
            placed = _placed(self.model, 2)
            for name, small, right in (
                ("one worker", _placed(self.model, 1), True),
                ("two workers", _placed(self.model, 2), True),
                ("cpu", copy.deepcopy(self.model), True),
                ("other weights", _placed(other, 1), False),
            ):
                for count, lengths in ((1, (14,)), (4, (14, 2))):
                    with self.subTest(name, count=count):
                        for length in lengths:
                            placed.calls = 0
                            expected = want if length == 14 else _reference(self.model, self.ids[:, :2], 30)
                            source = DraftModel(small, count)
                            asked = mock.Mock(side_effect=source._guess)
                            with mock.patch.object(source, "_guess", asked):
                                out = _run(placed, self.ids[:, :length], 30, guesser=source)
                            self.assertEqual(out.tolist(), expected.tolist())
                            if right:
                                # At most eight steps read the prompt, and each later step gives all its tokens.
                                self.assertLessEqual(asked.call_count, 8 + math.ceil(30 / (count + 1)) + 2)
            self.assertFalse(any(w.replay_traces for w in cluster.workers))

    def test_draft_model_that_cannot_guess(self) -> None:
        """The call goes on without guesses and gives the reason."""
        want = _reference(self.model, self.ids, 20).tolist()
        with LocalCluster(num_workers=2, device=Backend.CPU):
            placed = _placed(self.model, 2)
            cases: list[tuple[str, dict[str, Any]]] = [
                ("sliding window of the draft model", {"windows": (20, None)}),
                ("only 30 positions", {"max_position_embeddings": 30}),
                ("rotary embedding", {"rope_scaling": {"rope_type": "dynamic", "original_max_position_embeddings": 16}}),
                ("an encoder and a decoder", {"is_encoder_decoder": True}),
            ]
            for text, config in cases:
                small = _placed(self.model, 1)
                small.config = SimpleNamespace(**{"is_encoder_decoder": False, **config})
                with self.subTest(text), self.assertLogs("densor.hf_generate", "WARNING") as logs:
                    self.assertEqual(_run(placed, self.ids, 20, guesser=DraftModel(small, 3)).tolist(), want)
                    self.assertIn(text, logs.output[0])

    def test_calls_without_guesses(self) -> None:
        """Padding and states that cannot go back switch the guesses off. Short calls do so without a warning."""
        mask = torch.ones_like(self.ids)
        mask[1, :5] = 0
        with LocalCluster(num_workers=2, device=Backend.CPU):
            placed = _placed(self.model, 2)
            with self.assertLogs("densor.hf_generate", "WARNING") as logs:
                out = _run(placed, self.ids, 12, lookup=3, mask=mask)
                self.assertEqual(out.tolist(), _reference(self.model, self.ids, 12, mask=mask).tolist())
                self.assertIn("padding", logs.output[0])
                for in_module in (False, True):
                    state = _StateLM(in_module)
                    out = _run(_placed(state, 2), self.ids, 12, lookup=3)
                    self.assertEqual(out.tolist(), _reference(state, self.ids, 12).tolist())
                    self.assertTrue(any(("not in the cache" if in_module else "cannot go back") in line for line in logs.output))
            with self.assertNoLogs("densor", "WARNING"):
                for new in (1, 2, 3, 4):
                    out = _run(placed, self.ids[:, :1], new, lookup=4)
                    self.assertEqual(out.tolist(), _reference(self.model, self.ids[:, :1], new).tolist())

    def test_stop_and_resume(self) -> None:
        """A call stops guessing if the guesses are wrong, tests them, and guesses again."""
        want = _reference(self.model, self.ids, 150, do_sample=True)
        with LocalCluster(num_workers=2, device=Backend.CPU):
            placed = _placed(self.model, 2)
            for windows in ((), (8, None)):
                want = _reference(self.model, self.ids, 150, do_sample=True, windows=windows)
                source, cache = _KnownText(want, 3, range(20, 80)), _Cache(2, windows)
                with self.subTest(windows=windows), self.assertLogs("densor.hf_generate", "INFO") as logs:
                    out = _run(placed, self.ids, 150, guesser=source, do_sample=True, cache=cache)
                self.assertEqual(out.tolist(), want.tolist())
                self.assertIn("without guesses", logs.output[0])
                self.assertIn("guesses again", logs.output[1])
                self.assertEqual((len(logs.output), cache.get_seq_length()), (2, want.shape[1] - 1))

    def test_cache_after_guesses(self) -> None:
        """The cache has all tokens except the last one, also if the last guesses were wrong."""
        with LocalCluster(num_workers=2, device=Backend.CPU):
            placed = _placed(self.model, 2)
            for windows in ((), (8, None), (None, 0)):
                for new in (3, 17, 18):
                    with self.subTest(windows=windows, new=new):
                        want = _reference(self.model, self.ids, new, windows=windows)
                        cache, wanted = _Cache(2, windows), _Cache(2, windows)
                        out = _run(placed, self.ids, new, guesser=_KnownText(want, 3, range(0, 100, 3)), cache=cache)
                        self.assertEqual(out.tolist(), want.tolist())
                        with torch.no_grad():
                            self.model(want[:, :-1], None, wanted)
                        self.assertEqual(cache.get_seq_length(), wanted.get_seq_length())
                        for a, b in zip(cache.layers, wanted.layers, strict=True):
                            self.assertFalse(getattr(a, "record_past", False))
                            if b.keys is None:
                                self.assertIsNone(a.keys)
                                continue
                            torch.testing.assert_close(a.keys.cpu(), b.keys)
                            torch.testing.assert_close(a.values.cpu(), b.values)

    def test_rows_that_ended(self) -> None:
        """Rows end at different steps. With an end token they get padding, and else they go on with their own tokens."""
        new, start = 40, self.ids.shape[1]
        with LocalCluster(num_workers=2, device=Backend.CPU):
            placed = _placed(self.model, 2)
            text = _reference(self.model, self.ids, new)
            for eos in (None, next(t for t in text[0, start + 4 :].tolist() if t not in text[1])):
                want = _reference(self.model, self.ids, new, eos=eos)
                self.assertEqual(want.shape[1], start + new)
                # The guesses for the row that ends first are always wrong.
                source = _KnownText(torch.stack([(text[0] + 1) % _VOCAB, want[1]]), 3)
                cache, wanted = _Cache(2), _Cache(2)
                with self.subTest(eos=eos), mock.patch.object(_Criteria, "__call__", _ends_first_row(start + 9, _Criteria.__call__)):
                    out = _run(placed, self.ids, new, guesser=source, eos=eos, cache=cache)
                    self.assertEqual(out.tolist(), want.tolist())
                    with torch.no_grad():
                        self.model(want[:, :-1], None, wanted)
                    for a, b in zip(cache.layers, wanted.layers, strict=True):
                        torch.testing.assert_close(a.keys.cpu(), b.keys)

    def test_source_that_fails(self) -> None:
        """An error of the source costs only the guesses, and a token that the large model does not have is no error."""
        want = _reference(self.model, self.ids, 30).tolist()
        with LocalCluster(num_workers=2, device=Backend.CPU):
            placed = _placed(self.model, 2)
            for call in (0, 1, 6):
                source = _KnownText(torch.tensor(want), 3)
                steps = iter(range(1, 100))

                def _guess(ids: torch.Tensor, steps: Any = steps, call: int = call, source: _KnownText = source) -> torch.Tensor:
                    """Fail at one call."""
                    if next(steps) == call:
                        raise RuntimeError("no memory\nstack")
                    return source.text[:, ids.shape[1] : ids.shape[1] + 3]

                failing = mock.Mock(count=3, free=True, side_effect=_guess)
                failing.start.side_effect = RuntimeError("no memory\nstack") if call == 0 else None
                failing.start.return_value = None
                with self.subTest(call=call), self.assertLogs("densor.hf_generate", "WARNING") as logs:
                    self.assertEqual(_run(placed, self.ids, 30, guesser=failing).tolist(), want)
                    self.assertEqual(len(logs.output), 1)
                    self.assertTrue(logs.output[0].endswith("RuntimeError: no memory"))
            source = _KnownText(torch.full((2, 60), _VOCAB + 5), 3)
            self.assertEqual(_run(placed, self.ids, 30, guesser=source).tolist(), want)
            # The source fails in the tests after the call stopped guessing.
            text = _reference(self.model, self.ids, 60)
            for limit in (33, 34, 36):
                source = _KnownText(torch.full_like(text, _VOCAB + 5), 3)
                guesses = [source(self.ids)] * limit
                failing = mock.Mock(count=3, free=True, side_effect=[*guesses, ZeroDivisionError("stop")])
                failing.start.return_value = None
                with self.subTest(limit=limit), self.assertLogs("densor.hf_generate", "WARNING") as logs:
                    self.assertEqual(_run(placed, self.ids, 60, guesser=failing).tolist(), text.tolist())
                    self.assertIn("ZeroDivisionError", logs.output[-1])

    def test_changed_value_in_python(self) -> None:
        """A failed guard in a step with guesses starts the call again without guesses."""
        want = _reference(self.model, self.ids, 40, do_sample=True)
        steps = want[:, 14:].T.tolist()
        token = next(row[0] for i, row in enumerate(steps) if i > 24 and all(row[0] not in old for old in steps[:i]))
        with LocalCluster(num_workers=2, device=Backend.CPU) as cluster:
            placed = _placed(self.model, 2)
            placed.watched = (token,)
            with self.assertLogs("densor.hf_generate", "WARNING") as logs:
                out = _run(placed, self.ids, 40, guesser=_KnownText(want, 3), do_sample=True)
            self.assertEqual(out.tolist(), want.tolist())
            self.assertIn("runs its", logs.output[0])
            self.assertFalse(any(w.replay_traces for w in cluster.workers))

    def test_text_that_repeats_one_token(self) -> None:
        """Equal blocks in each step do not prevent the replay."""
        with torch.no_grad():
            self.model.head.weight.zero_()
            self.model.head.weight[7] = self.model.embed.weight[7]
            self.model.embed.weight[7] *= 50
            self.model.head.weight[7] *= 50
        ids = torch.full((1, 9), 7)
        want = _reference(self.model, ids, 40)
        self.assertEqual(want.unique().tolist(), [7])
        with LocalCluster(num_workers=2, device=Backend.CPU):
            placed = _placed(self.model, 2)
            cases: list[dict[str, Any]] = [{"lookup": 3}, {"guesser": DraftModel(_placed(self.model, 1), 3)}]
            for options in cases:
                placed.calls = 0
                self.assertEqual(_run(placed, ids, 40, **options).tolist(), want.tolist())
                self.assertLess(placed.calls, 8)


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
            "padding": {**padded, "do_sample": True},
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
                            for a, b in zip(out.cache.layers, expected.cache.layers, strict=True):
                                torch.testing.assert_close(a.keys.cpu(), b.keys, atol=1e-5, rtol=1e-4)
                            out, expected = out.sequences, expected.sequences
                        hook.remove()
                        self.assertEqual(out.tolist(), expected.tolist())
                        if name in ("sample", "scores", "sequences", "padding"):
                            self.assertLess(len(calls), 16)
                        if streamer is not None:
                            self.assertEqual(len(streamer.tokens), 1 + expected.shape[1] - 5)
                            self.assertTrue(streamer.ended)

    def test_chat_turns(self) -> None:
        """Turns with one ``DynamicCache`` give the tokens and the length of the CPU model."""
        transformers: Any = importlib.import_module("transformers")
        torch.manual_seed(0)
        config = transformers.Qwen2Config(
            vocab_size=200, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2
        )
        cpu = transformers.Qwen2ForCausalLM(config).eval()
        densor.enable_hf()
        self.addCleanup(densor.disable_hf)
        with LocalCluster(num_workers=1, device=Backend.CPU):
            placed: Any = apply_heterogeneous_dispatch(copy.deepcopy(cpu), {"": "densor:worker:0"})
            ids = torch.tensor([[5, 11, 2, 60, 7], [9, 3, 44, 1, 30]])
            caches = [transformers.DynamicCache(), transformers.DynamicCache()]
            for _ in range(3):
                found = []
                for run, cache in zip((cpu.generate, functools.partial(densor.generate, placed)), caches, strict=True):
                    torch.manual_seed(4)
                    found.append(run(ids, cache=cache, max_new_tokens=8, do_sample=True, pad_token_id=0, eos_token_id=None))
                self.assertEqual(found[0].tolist(), found[1].tolist())
                self.assertEqual(caches[0].get_seq_length(), caches[1].get_seq_length())
                ids = torch.cat([found[0], ids[:, :3]], dim=1)

    def test_guesses(self) -> None:
        """Guesses from the text and from a draft model give the tokens, the scores, and the cache of ``generate``."""
        transformers: Any = importlib.import_module("transformers")

        sizes: dict[str, Any] = {"vocab_size": 97, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4}
        sizes |= {"num_key_value_heads": 2, "head_dim": 8, "max_position_embeddings": 256, "sliding_window": 16}
        ids = torch.randint(3, 97, (1, 24), generator=torch.Generator().manual_seed(1))
        for name in ("Qwen2", "Gemma2"):
            torch.manual_seed(0)
            model = getattr(transformers, f"{name}ForCausalLM")(getattr(transformers, f"{name}Config")(**sizes)).eval()
            model.generation_config.eos_token_id = None
            with LocalCluster(num_workers=2, device=Backend.CPU):
                last = {"model.norm": "densor:worker:1", "lm_head": "densor:worker:1", "model.layers.1": "densor:worker:1"}
                placed = apply_heterogeneous_dispatch(copy.deepcopy(model), {"model": "densor:worker:0", **last})
                small = apply_heterogeneous_dispatch(copy.deepcopy(model), {"": "densor:worker:1"})
                for source in ({"prompt_lookup_num_tokens": 3}, {"assistant_model": small}, {"assistant_model": small, "num_assistant_tokens": 2}):
                    for sample in (False, True):
                        with self.subTest(name, source=list(source), sample=sample):
                            options: dict[str, Any] = {"max_new_tokens": 30, "do_sample": sample, "return_dict_in_generate": True, "output_scores": True}
                            torch.manual_seed(3)
                            want = model.generate(ids, **options)
                            torch.manual_seed(3)
                            out = densor.generate(placed, ids, **source, **options)
                            self.assertEqual(out.sequences.tolist(), want.sequences.tolist())
                            self.assertEqual(len(out.scores), 30)
                            torch.testing.assert_close(torch.stack(out.scores), torch.stack(want.scores), atol=1e-3, rtol=1e-3)
                            for a, b in zip(out.cache.layers, want.cache.layers, strict=True):
                                torch.testing.assert_close(a.keys.cpu(), b.keys, atol=1e-3, rtol=1e-3)

    def test_guesses_at_the_limits_of_a_model(self) -> None:
        """Borders of positions and rotary embeddings, short prompts, and a model without a cache give the right tokens."""
        transformers: Any = importlib.import_module("transformers")
        sizes: dict[str, Any] = {"vocab_size": 97, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4}
        sizes |= {"num_key_value_heads": 2, "bos_token_id": 1, "eos_token_id": None, "pad_token_id": 0}
        long = {"rope_type": "longrope", "short_factor": [1.0] * 4, "long_factor": [2.0] * 4, "original_max_position_embeddings": 40}
        text = torch.randint(3, 97, (1, 80), generator=torch.Generator().manual_seed(1))
        lookup, draft = {"prompt_lookup_num_tokens": 4}, {"assistant_model": None}
        cases: list[tuple[str, dict[str, Any], dict[str, Any], tuple[tuple[int, int], ...]]] = [
            ("Phi3", {"rope_parameters": {"rope_theta": 1e4, **long}, "max_position_embeddings": 200}, lookup, ((41, 4), (43, 20), (50, 60))),
            ("Llama", {"rope_parameters": {"rope_type": "dynamic", "factor": 2.0, "rope_theta": 1e4}, "max_position_embeddings": 32}, lookup, ((40, 20), (57, 30), (10, 15))),
            ("GPT2LMHead", {"n_positions": 64, "n_embd": 32, "n_layer": 2, "n_head": 4}, lookup, ((50, 14), (30, 34))),
            ("OpenAIGPTLMHead", {"n_positions": 64, "n_embd": 32, "n_layer": 2, "n_head": 4}, lookup, ((24, 20),)),
            ("Gemma3", {"head_dim": 8, "sliding_window": 128}, draft, ((1, 20), (7, 20), (20, 20))),
        ]
        for name, options, source, calls in cases:
            torch.manual_seed(0)
            kind = name.removesuffix("LMHead")
            config = getattr(transformers, f"{kind}{'Text' if kind == 'Gemma3' else ''}Config")(**{**sizes, **options})
            model = getattr(transformers, f"{name}Model" if name != kind else f"{name}ForCausalLM")(config).eval()
            with LocalCluster(num_workers=1, device=Backend.CPU):
                placed = apply_heterogeneous_dispatch(copy.deepcopy(model), {"": "densor:worker:0"})
                small = apply_heterogeneous_dispatch(copy.deepcopy(model), {"": "densor:worker:0"})
                for prompt, new in calls:
                    with self.subTest(name, prompt=prompt, new=new):
                        ids = text[:, :prompt]
                        want = model.generate(ids, max_new_tokens=new, do_sample=False)
                        given = {"assistant_model": small} if source is draft else source
                        self.assertEqual(densor.generate(placed, ids, max_new_tokens=new, do_sample=False, **given).tolist(), want.tolist())

    def test_chat_turn_near_the_last_position(self) -> None:
        """A turn that passes only its new token goes on without guesses if a block would start before this token."""
        transformers: Any = importlib.import_module("transformers")

        class _Stop(transformers.StoppingCriteria):
            """End the call after three new tokens."""

            def __call__(self, ids: torch.Tensor, scores: Any, **kwargs: Any) -> torch.Tensor:
                """Tell which rows ended."""
                return torch.full((ids.shape[0],), ids.shape[1] >= 4)

        torch.manual_seed(0)
        sizes: dict[str, Any] = {"vocab_size": 97, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4}
        model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**sizes, max_position_embeddings=64, eos_token_id=None, pad_token_id=0)).eval()
        text = torch.arange(3, 64)[None]
        with LocalCluster(num_workers=1, device=Backend.CPU):
            placed = apply_heterogeneous_dispatch(copy.deepcopy(model), {"": "densor:worker:0"})
            for past, count in ((56, 8), (59, 8), (60, 7), (56, 4)):
                found = []
                for run, options in ((model.generate, {}), (functools.partial(densor.generate, placed), {"prompt_lookup_num_tokens": count})):
                    cache = transformers.DynamicCache(config=model.config)
                    model(input_ids=text[:, :past], cache=cache, use_cache=True)
                    turn = {"cache": cache, "attention_mask": torch.ones(1, past + 1, dtype=torch.long), "max_new_tokens": 50, **options}
                    stop = transformers.StoppingCriteriaList([_Stop()])
                    found.append(run(text[:, past : past + 1], do_sample=False, stopping_criteria=stop, **turn).tolist())
                with self.subTest(past=past, count=count):
                    self.assertEqual(found[1], found[0])

    def test_lookup_settings(self) -> None:
        """The call decides before its configuration, and 0 or ``None`` in the call switches the guesses off."""
        transformers: Any = importlib.import_module("transformers")
        config = transformers.Qwen2Config(
            vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, eos_token_id=None
        )
        model = transformers.Qwen2ForCausalLM(config).eval()
        given = transformers.GenerationConfig(prompt_lookup_num_tokens=4, max_matching_ngram_size=5, max_new_tokens=4, eos_token_id=None)
        cases: tuple[tuple[dict[str, Any], tuple[int, int] | None], ...] = (
            ({}, (4, 5)),
            ({"prompt_lookup_num_tokens": 0}, None),
            ({"prompt_lookup_num_tokens": None}, None),
            ({"prompt_lookup_num_tokens": 3}, (3, 5)),
            ({"prompt_lookup_num_tokens": 3, "max_matching_ngram_size": 2}, (3, 2)),
        )
        with LocalCluster(num_workers=1, device=Backend.CPU):
            placed = apply_heterogeneous_dispatch(model, {"": "densor:worker:0"})
            for options, want in cases:
                with self.subTest(options=options), mock.patch("densor.hf_generate.PromptLookup", wraps=PromptLookup) as made:
                    densor.generate(placed, torch.arange(3, 15)[None], generation_config=given, **options)
                    self.assertEqual([call.args for call in made.call_args_list], [] if want is None else [want])

    def test_number_of_guesses(self) -> None:
        """The number comes from the call, from its configuration, or from the draft model. A prompt needs one row of logits."""
        transformers: Any = importlib.import_module("transformers")
        config = transformers.Qwen2Config(
            vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2
        )
        small = transformers.Qwen2ForCausalLM(config).eval()
        given = transformers.GenerationConfig(num_assistant_tokens=2)
        with mock.patch.object(small, "generate") as called:
            for options, own, count in (({}, None, 4), ({}, 7, 7), ({"generation_config": given}, 7, 2), ({"generation_config": given, "num_assistant_tokens": 3}, 7, 3)):
                small.generation_config.num_assistant_tokens = own
                densor.generate(small, torch.ones(1, 3, dtype=torch.long), assistant_model=small, **options)
                self.assertEqual(called.call_args.kwargs["custom_generate"].keywords["guesser"].count, count)
        hook = small.register_forward_hook(lambda _module, _args, out: self.assertEqual(out.logits.shape[1], 1))
        self.addCleanup(hook.remove)
        self.assertIsNone(DraftModel(small, 3).start(torch.randint(3, 97, (2, 30)), None))



if __name__ == "__main__":
    unittest.main()
