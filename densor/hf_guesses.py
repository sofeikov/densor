"""Guess the next tokens of a text, so that a large model can check several of them in one step."""

from __future__ import annotations

import importlib
import weakref
from typing import Any, Protocol

import torch

from .enums import Backend
from .hf_cache import _can_go_back, _kept_tokens, _rope_border, _text_config, whole_batches
from .logging_utils import get_logger
from .replay import StepReplay, TraceCache

logger = get_logger(__name__)

DEFAULT_GUESSES: int = 4
"""Number of guesses of a draft model when the caller gives none."""

_MAX_NGRAM: int = 3
# A draft model reads this many tokens at the end of the prompt again to record its trace.
_RECORDED_TOKENS: int = 6
_MAX_RECORDED_STEPS: int = 8
_MAX_STEPS: int = 1 << 20
# Traces of the draft steps of earlier calls, for each model, number of guesses, and full windows.
_DRAFT_TRACES: weakref.WeakKeyDictionary[Any, dict[tuple[int, tuple[bool, ...]], TraceCache]] = weakref.WeakKeyDictionary()


def _new_cache(config: Any) -> Any:
    """Create an empty cache.

    Args:
        config: Configuration of the text model.

    Returns:
        Cache with the layers that the model needs.
    """
    return importlib.import_module("transformers").DynamicCache(config=config)


class Guesser(Protocol):
    """Source of guesses for one call."""

    count: int
    free: bool
    """Whether guesses cost almost nothing, so that a call can test them while it does not use them."""

    def start(self, ids: torch.Tensor, max_length: int | None) -> str | None:
        """Prepare the guesses.

        Args:
            ids: Prompt token IDs ``[B, S]`` on the CPU.
            max_length: Longest result with the prompt, or ``None`` if it is not known.

        Returns:
            Reason why this source has no guesses for the call, or ``None``.
        """
        ...

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        """Guess the next tokens.

        Args:
            ids: All token IDs so far ``[B, S]`` on the CPU.

        Returns:
            Guesses ``[B, count]`` on the CPU.
        """
        ...

    def close(self) -> None:
        """Free the memory of the source."""
        ...


class PromptLookup:
    """Guess the tokens that followed the last occurrence of the newest tokens.

    *Example:* the text ``a b c d e a b`` ends with ``a b``, so the next guesses are ``c d``.
    """

    def __init__(self, count: int, max_ngram: int | None = None) -> None:
        """Create the source.

        Args:
            count: Number of guesses for each row.
            max_ngram: Largest number of newest tokens to look for. ``None`` is 3.
        """
        self.count: int = count
        self.free: bool = True
        self.max_ngram: int = max_ngram or _MAX_NGRAM
        self._rows: list[list[int]] = []
        # Position behind the last occurrence of each group of tokens.
        self._tables: list[dict[tuple[int, ...], int]] = []

    def start(self, ids: torch.Tensor, max_length: int | None) -> str | None:
        """Read the prompt.

        Args:
            ids: Prompt token IDs ``[B, S]`` on the CPU.
            max_length: Not used.

        Returns:
            ``None``. This source works for each text.
        """
        self._rows, self._tables = [[] for _ in ids], [{} for _ in ids]
        self._read(ids)
        return None

    def _read(self, ids: torch.Tensor) -> None:
        """Add the new tokens to the rows and to the tables.

        Args:
            ids: All token IDs so far ``[B, S]`` on the CPU.
        """
        known = len(self._rows[0])
        for row, table, new in zip(self._rows, self._tables, ids[:, known:].tolist(), strict=True):
            row.extend(new)
            # The group at the end of the text is added later, so it never finds itself.
            for end in range(max(1, known), len(row)):
                for size in range(1, min(self.max_ngram, end) + 1):
                    table[tuple(row[end - size : end])] = end

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        """Copy the tokens that followed the longest match.

        Args:
            ids: All token IDs so far ``[B, S]`` on the CPU.

        Returns:
            Guesses ``[B, count]``. A row without a match repeats its last token.
        """
        self._read(ids)
        guesses: list[list[int]] = []
        for row, table in zip(self._rows, self._tables, strict=True):
            sizes = range(min(self.max_ngram, len(row)), 0, -1)
            start = next((table[key] for size in sizes if (key := tuple(row[-size:])) in table), None)
            # A match near the end goes on with its own guesses, so the row has them for a moment.
            known = len(row)
            for step in range(self.count):
                row.append(row[known - 1 if start is None else start + step])
            guesses.append(row[known:])
            del row[known:]
        return torch.tensor(guesses, dtype=torch.long)

    def close(self) -> None:
        """Do nothing. The tables are plain Python objects."""


class DraftModel:
    """Guess with a small model. All guesses of one call come from one trace, so they need one message.

    The model gets the last two tokens and then its own guesses. If all guesses of the last call were
    right, its cache does not have the last guess, and the first of the two tokens adds it.
    """

    def __init__(self, model: Any, count: int) -> None:
        """Create the source.

        Args:
            model: Small ``transformers`` model on densor workers or on another device.
            count: Number of guesses for each row.
        """
        self.model: Any = model
        self.count: int = count
        self.free: bool = False
        self.device: torch.device = next(model.parameters()).device
        self.vocab_size: int = int(model.get_input_embeddings().weight.shape[0])
        # Without this, a long prompt needs the logits of all its tokens.
        keeps = getattr(model, "_supports_logits_to_keep", None)
        self.arguments: dict[str, int] = {"logits_to_keep": 1} if keeps is not None and keeps() else {}
        self.cache: Any = None
        self.replay: StepReplay | None = None
        self.physical: int = 0

    def start(self, ids: torch.Tensor, max_length: int | None) -> str | None:
        """Read the prompt and record the trace.

        The recording runs before the large model records its own trace, because both cannot record at
        the same time. It uses the last tokens of the prompt.

        Args:
            ids: Prompt token IDs ``[B, S]`` on the CPU.
            max_length: Longest result with the prompt, or ``None`` if it is not known.

        Returns:
            Reason why the model cannot guess for this call, or ``None``.
        """
        # The first real call needs a cache with all tokens of the prompt except the last one.
        length = ids.shape[1] - 1
        at = max(length - _RECORDED_TOKENS, 0)
        reason = self._why_not(at, None if max_length is None else max(max_length, length + _MAX_RECORDED_STEPS * 2) + self.count + 2)
        if reason is not None:
            return reason
        ids = ids.clamp(max=self.vocab_size - 1)
        if self.device.type != Backend.DENSOR:
            at = length
        if at:
            with whole_batches(self.model):
                self._forward(ids[:, :at])
            if self.cache.get_seq_length() != at:
                return "the draft model does not use the cache"
        for layer in self.cache.layers:
            if hasattr(layer, "activate_past_recording"):
                layer.activate_past_recording()
        self.physical = at
        if self.device.type != Backend.DENSOR:
            return None
        text = torch.cat([ids, ids[:, -1:].expand(-1, 2 * _MAX_RECORDED_STEPS)], dim=-1)
        full = tuple(count is not None and at >= count for count in _kept_tokens(self.cache))
        traces = _DRAFT_TRACES.setdefault(self.model, {}).setdefault((self.count, full), TraceCache())
        self.replay = StepReplay(self._run, max_record=_MAX_RECORDED_STEPS, max_steps=_MAX_STEPS, trace_cache=traces)
        for number in range(_MAX_RECORDED_STEPS):
            tokens, kept = text[:, at : at + 2], 2
            if number % 2 == 0 and not self.replay.replaying:
                # The next step replaces the second token. So steps of one and two tokens show how the numbers
                # depend on both counters, and the steps differ also if the prompt repeats one token.
                tokens, kept = torch.stack([tokens[:, 0], torch.full_like(tokens[:, 1], number % self.vocab_size)], dim=1), 1
            self._guess(tokens, at)
            if number == 0 and self.cache.get_seq_length() != self.physical:
                return "the draft model does not use the cache"
            at += kept
            # The guesses of this step are also in the cache, so only the kept tokens count.
            if self.replay.replaying and at >= length:
                return None
            if any(full) and at > length:
                break
        return f"replay does not support the steps of the draft model: {self.replay.reason or 'there are too few tokens'}"

    def _why_not(self, length: int, max_length: int | None) -> str | None:
        """Create the cache and find a reason why the model cannot guess.

        Args:
            length: Number of tokens in the cache before the first step.
            max_length: Largest number of tokens in the cache, or ``None`` if it is not known.

        Returns:
            Reason, or ``None``.
        """
        if getattr(self.model.config, "is_encoder_decoder", False):
            return "the draft model has an encoder and a decoder"
        config = _text_config(self.model.config)
        self.cache = _new_cache(config)
        if not _can_go_back(self.cache):
            return "the cache of the draft model has layers with a state that cannot go back to an earlier token"
        if any(count is not None and length <= count and (max_length is None or max_length > count) for count in _kept_tokens(self.cache)):
            return "a sliding window of the draft model becomes full during the call"
        positions = getattr(config, "max_position_embeddings", None)
        if max_length is not None and positions is not None and max_length > positions:
            return f"the draft model has only {positions} positions"
        if _rope_border(config, length, max_length) is not None:
            return "the rotary embedding of the draft model changes during the call"
        return None

    def _forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Run the model for the next tokens.

        Args:
            tokens: Token IDs ``[B, N]``.

        Returns:
            Best next token ``[B]`` on the device of the model.
        """
        if self.device.type != Backend.DENSOR:
            tokens = tokens.to(self.device)
        logits = self.model(input_ids=tokens, cache=self.cache, use_cache=True, return_dict=True, **self.arguments).logits
        return logits[:, -1].argmax(dim=-1)

    def _run(self, tokens: torch.Tensor, length: int, physical: int) -> torch.Tensor:
        """Cut the cache, read two tokens, and guess.

        Args:
            tokens: The last two tokens ``[B, 2]``.
            length: Number of tokens that stay in the cache.
            physical: Number of tokens in the cache.

        Returns:
            Guesses ``[B, count]`` on the CPU.
        """
        if physical:
            # The sliding layers of an empty cache have no tensors to cut.
            self.cache.crop(length - physical)
        guesses = [self._forward(tokens)]
        while len(guesses) < self.count:
            guesses.append(self._forward(guesses[-1][:, None]))
        return torch.stack(guesses, dim=1).cpu()

    def _guess(self, tokens: torch.Tensor, length: int) -> torch.Tensor:
        """Run one step, from the workers if a trace exists.

        Args:
            tokens: The last two tokens ``[B, 2]`` on the CPU.
            length: Number of tokens that stay in the cache.

        Returns:
            Guesses ``[B, count]`` on the CPU.
        """
        with whole_batches(self.model):
            if self.replay is None:
                guesses = self._run(tokens, length, self.physical)
            else:
                guesses = self.replay(tokens, counters=(length, self.physical))
        self.physical = length + self.count + 1
        return guesses

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        """Guess the tokens after the text.

        Args:
            ids: All token IDs so far ``[B, S]`` on the CPU.

        Returns:
            Guesses ``[B, count]`` on the CPU.
        """
        return self._guess(ids[:, -2:].clamp(max=self.vocab_size - 1), ids.shape[1] - 2)

    def close(self) -> None:
        """Free the results of the replayed steps on the workers."""
        if self.replay is not None:
            self.replay.close()
        self.cache = None


__all__ = ["DEFAULT_GUESSES", "DraftModel", "Guesser", "PromptLookup"]
