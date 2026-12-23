"""Decode ``transformers`` models with step trace replay."""

from __future__ import annotations

import copy
import functools
import importlib
import weakref
from collections import deque
from dataclasses import dataclass
from typing import Any

import torch

from .client import WorkerError
from .enums import Backend
from .hf_cache import (
    _KNOWN_LAYERS,
    _PLAIN_LAYERS,
    _calls_before_full,
    _can_go_back,
    _copy_layers,
    _kept_tokens,
    _layer_names,
    _rope_border,
    _text_config,
    whole_batches,
)
from .hf_guesses import DEFAULT_GUESSES, DraftModel, Guesser, PromptLookup
from .logging_utils import get_logger
from .replay import ReplayGuardError, StepReplay, TraceCache

logger = get_logger(__name__)

_MAX_RECORD: int = 32
_MAX_STEPS: int = 1 << 20
# After this number of failed guards, a call runs from Python to its end.
_MAX_RESTARTS: int = 3
# Largest difference between logits that count as equal, relative to the largest logit.
_SAME_LOGITS: float = 1e-4
# A mask must change the logits this many times more, or its form cannot be tested.
_CLEAR_EFFECT: float = 10.0
# These errors do not show that a model rejects an input. The same step can work later.
_WORKER_ERRORS: tuple[type[Exception], ...] = (WorkerError, OSError, EOFError, MemoryError, torch.OutOfMemoryError)
# Traces of earlier calls for each model, number of guesses, and answer to "which windows are full?".
_TRACES: weakref.WeakKeyDictionary[Any, dict[tuple[int, tuple[bool, ...]], TraceCache]] = weakref.WeakKeyDictionary()
# A call stops guessing if the model accepted too few guesses in this number of steps. The limit for each step
# is this part of the guesses, but not more than the second number, because a longer block costs little more.
_CHECKED_STEPS: int = 32
_MIN_ACCEPTED: tuple[float, float] = (0.1, 0.3)
# It guesses again if this number of tests in a row would have had at least one right guess for each test.
_TESTS: int = 8
# These inputs describe the text. Their length can differ from the length of the token IDs. *Example:* in a chat turn
# with a filled cache, the IDs are only the new tokens, and the mask covers the whole text.
_TEXT_INPUTS: frozenset[str] = frozenset(
    {"input_ids", "attention_mask", "position_ids", "decoder_input_ids", "decoder_attention_mask", "decoder_position_ids"}
)
# Hooks from these packages do the same operations for each new token.
_KNOWN_HOOKS: tuple[str, ...] = ("densor.", "transformers.")
# Type of the 4D attention mask that a model accepts, or ``None``, for each attention kernel and weight type.
_MASK_TYPES: weakref.WeakKeyDictionary[Any, dict[tuple[str, torch.dtype], torch.dtype | None]] = weakref.WeakKeyDictionary()
# Whether a model puts new tensors into its modules in each step.
_REPLACES_STATE: weakref.WeakKeyDictionary[Any, bool] = weakref.WeakKeyDictionary()


def _earlier_tokens(input_ids: torch.Tensor, config: Any, kwargs: dict[str, Any]) -> int:
    """Count the cached tokens that are not part of ``input_ids``.

    ``transformers`` accepts the whole sequence or only the new tokens together with a filled cache. The
    length of the attention mask shows the form.

    Args:
        input_ids: Token IDs of the call.
        config: Generation configuration.
        kwargs: Model arguments that ``generate`` prepared.

    Returns:
        Number of tokens.
    """
    mask = kwargs.get("attention_mask")
    length = mask.shape[1] if mask is not None else getattr(config, "_mask_length", -1)
    return 0 if length == input_ids.shape[1] else int(kwargs["cache"].get_seq_length())


def _held_tensors(model: Any) -> dict[tuple[int, str, Any], torch.Tensor]:
    """Collect the tensors that the modules of a model hold in attributes, lists, or dictionaries.

    Args:
        model: Model that generates.

    Returns:
        Tensors by module, attribute name, and position.
    """
    held: dict[tuple[int, str, Any], torch.Tensor] = {}
    for module in model.modules():
        for name, value in vars(module).items():
            if isinstance(value, torch.Tensor):
                held[id(module), name, None] = value
            elif isinstance(value, (dict, list, tuple)):
                items = value.items() if isinstance(value, dict) else enumerate(value)
                held.update({(id(module), name, key): item for key, item in items if isinstance(item, torch.Tensor)})
    return held


def _replaced(before: dict[tuple[int, str, Any], torch.Tensor], after: dict[tuple[int, str, Any], torch.Tensor]) -> bool:
    """Return whether the modules hold other tensors than before.

    Args:
        before: Result of :func:`_held_tensors` before a model call.
        after: Result after the call.

    Returns:
        ``True`` if a tensor is new, gone, or replaced.
    """
    return after.keys() != before.keys() or any(after[key] is not tensor for key, tensor in before.items())


def _trace_cache(model: Any, cache: Any, length: int, guesses: int = 0) -> TraceCache | None:
    """Return the traces of earlier calls that can go on in the same way as this call.

    Args:
        model: Model that generates.
        cache: Cache of the call.
        length: Length of the prompt, with the tokens that the cache has.
        guesses: Number of guesses in each step.

    Returns:
        Traces, or ``None`` if the model has a hook of the user. Such a hook can start to change the
        operations after the first token, and one recorded step does not show this.
    """
    hooks = [*torch.nn.modules.module._global_forward_hooks.values(), *torch.nn.modules.module._global_forward_pre_hooks.values()]
    for module in model.modules():
        hooks += [*module._forward_hooks.values(), *module._forward_pre_hooks.values()]
    for hook in hooks:
        owner = getattr(hook, "__self__", hook)
        name = getattr(owner, "__module__", None) or type(owner).__module__
        if not f"{name}.".startswith(_KNOWN_HOOKS):
            return None
    full = tuple(count is not None and length >= count for count in _kept_tokens(cache))
    return _TRACES.setdefault(model, {}).setdefault((guesses, full if any(full) else ()), TraceCache())


def _why_not_replay(
    model: Any,
    input_ids: torch.Tensor,
    processors: Any,
    config: Any,
    synced_gpus: bool,
    kwargs: dict[str, Any],
    max_length: int | None,
) -> str | None:
    """Find a reason why a generation call cannot use replay.

    Args:
        model: Model that generates.
        input_ids: Prompt token IDs.
        processors: Logits processors of the call.
        config: Generation configuration.
        synced_gpus: Whether other processes must run the same number of steps.
        kwargs: Model arguments that ``generate`` prepared.
        max_length: Longest result with the prompt, or ``None`` if it is not known.

    Returns:
        Reason, or ``None`` when replay can run.
    """
    if getattr(config, "num_beams", 1) not in (None, 1):
        return "beam search changes the order of the cache"
    if getattr(model.config, "is_encoder_decoder", False):
        return "the model has an encoder and a decoder"
    if synced_gpus:
        return "synced_gpus is set"
    if getattr(config, "output_attentions", False) or getattr(config, "output_hidden_states", False):
        return "attentions or hidden states are part of the result"
    if kwargs.get("inputs_embeds") is not None:
        return "the prompt is inputs_embeds"
    if not all(hasattr(model, name) for name in ("_prefill", "_update_model_kwargs_for_generation")):
        return "this version of transformers has another generation interface"
    cache = kwargs.get("cache")
    if not kwargs.get("use_cache") or cache is None:
        return "the call uses no cache"
    names = _layer_names(cache)
    if not names or not names <= _KNOWN_LAYERS or any(getattr(layer, "record_past", False) for layer in cache.layers):
        return "the cache has layers that are not plain growing or sliding layers"
    earlier = _earlier_tokens(input_ids, config, kwargs)
    length = input_ids.shape[1] + earlier
    max_length = None if max_length is None else max_length + earlier
    if getattr(cache, "_is_user_defined", False) or cache.get_seq_length() > 0:
        if not names <= _PLAIN_LAYERS:
            return "the caller passed a cache with other layers than growing or sliding layers"
        text = _text_config(model.config)
        window = getattr(text, "sliding_window", None)
        if window is not None and all(count is None for count in _kept_tokens(cache)) and (max_length is None or max_length > window):
            return "the caller passed a cache without the sliding window of the model. Create it with DynamicCache(config=model.config)"
    mask = kwargs.get("attention_mask")
    if mask is not None:
        if mask.ndim != 2 or not names <= _PLAIN_LAYERS:
            return "the batch has padding, and the model has other layers than growing or sliding layers"
        if any(count is not None and length >= count for count in _kept_tokens(cache)):
            return "the batch has padding, and a sliding window of the cache is full"
    calls = _calls_before_full(cache, length)
    if calls is not None and (max_length is None or max_length - length - 1 > calls):
        return (
            f"a sliding window of the cache becomes full during the call. Replay needs a max_length of {length - earlier + calls + 1} "
            "or less, or a prompt that fills the window"
        )
    border = _rope_border(model.config, length, max_length)
    if border is not None:
        return f"the rotary embedding of the model changes when the sequence has more than {border} tokens"
    if input_ids.device.type != "cpu" and len(processors) > 0:
        return "the inputs are not on the CPU and the call uses logits processors"
    return None


@dataclass
class _Padding:
    """Mask and position IDs of a batch with padding. Both are on a worker, so a step uploads neither.

    *Example:* two rows with 3 and 1 tokens have the mask ``[[1, 1, 1], [0, 0, 1]]`` and the positions
    ``[[2], [0]]``. The next step uses the mask ``[[1, 1, 1, 1], [0, 0, 1, 1]]`` and the positions ``[[3], [1]]``.
    """

    mask: torch.Tensor
    column: torch.Tensor
    position: torch.Tensor | None
    one: torch.Tensor | None

    def add_token(self, inputs: dict[str, Any]) -> None:
        """Add one token to each row, and put the result into the model arguments.

        Args:
            inputs: Arguments of the next model call.
        """
        self.mask = inputs["attention_mask"] = torch.cat([self.mask, self.column], dim=-1)
        if self.position is not None and self.one is not None:
            self.position = inputs["position_ids"] = self.position + self.one


class _ModelStep:
    """Run the model for one token and read what the controller needs to choose the next token."""

    def __init__(self, model: Any, input_ids: torch.Tensor, kwargs: dict[str, Any], worker_argmax: bool) -> None:
        """Create the step.

        Args:
            model: Model that generates.
            input_ids: Prompt token IDs on the CPU.
            kwargs: Model arguments that ``generate`` prepared.
            worker_argmax: Whether the worker chooses the token.
        """
        self.model: Any = model
        self.input_ids: torch.Tensor = input_ids
        self.kwargs: dict[str, Any] = kwargs
        self.worker_argmax: bool = worker_argmax
        self.padding: _Padding | None = None
        # Whether a step puts new tensors into the modules. The first step finds it out.
        self.replaces_state: bool | None = None
        self.prompt_replaces_state: bool = False

    def prefill(self, config: Any) -> torch.Tensor:
        """Run the model for the prompt.

        Args:
            config: Generation configuration.

        Returns:
            Same as :meth:`read`.
        """
        first = not getattr(config, "is_assistant", False)
        held = _held_tensors(self.model)
        result = self.read(self.model._prefill(self.input_ids, config, self.kwargs, is_first_iteration=first))
        self.prompt_replaces_state = _replaced(held, _held_tensors(self.model))
        return result

    def keep_mask(self) -> str | None:
        """Keep the attention mask of a batch with padding on a worker during the next steps.

        ``transformers`` reads a 2D mask in Python in each step, and its size changes. It does not read a
        4D mask. The first call for a model tests that the model gives the same logits with both masks.

        Returns:
            Reason why the steps must use the 2D mask, or ``None`` if they use the 4D mask.
        """
        weight = next(p for p in self.model.parameters() if p.is_floating_point())
        key = (str(getattr(self.model.config, "_attn_implementation", "")), weight.dtype)
        known = _MASK_TYPES.setdefault(self.model, {})
        if key not in known:
            try:
                dtype, clear = self._find_mask_type(weight)
            except _WORKER_ERRORS as exc:
                return f"the test of a 4D attention mask failed: {str(exc).partition(chr(10))[0]}"
            if not clear:
                return "the attention mask has almost no effect on the logits of this prompt, so densor cannot test a 4D attention mask"
            known[key] = dtype
        dtype = known[key]
        if dtype is None:
            return "the model does not accept a 4D attention mask"
        self.padding = self._make_padding(dtype, weight.device)
        return None

    def _find_mask_type(self, weight: torch.Tensor) -> tuple[torch.dtype | None, bool]:
        """Find the type of the 4D mask that gives the logits of the 2D mask.

        The padding of the batch can be too small to change the logits. So the test also hides the first
        half of the tokens of each row.

        Args:
            weight: Weight of the model.

        Returns:
            Type, or ``None`` if the model accepts no 4D mask, and whether the mask changes the logits
            enough for a clear answer.
        """
        # The model arguments already have the column of the next token, which stays visible.
        mask = self.kwargs["attention_mask"].cpu()
        seen = mask[:, :-1].bool()
        half = seen.cumsum(-1) > seen.sum(-1, keepdim=True) // 2
        hidden = torch.cat([seen & half, mask[:, -1:].bool()], dim=-1).to(mask.dtype)
        wanted = self._try_mask(hidden)
        limit = _SAME_LOGITS * float(wanted.abs().max())
        for dtype in (torch.bool, weight.dtype):
            try:
                found = self._try_mask(hidden, dtype, weight.device)
            except _WORKER_ERRORS:
                raise
            except Exception as exc:
                logger.debug("The model does not accept a 4D mask of the type %s: %s", dtype, exc)
                continue
            if float((found - wanted).abs().max()) <= limit:
                every = self._try_mask(hidden, dtype, weight.device, hide=False)
                return dtype, float((every - found).abs().max()) > _CLEAR_EFFECT * limit
        return None, True

    def _make_padding(self, dtype: torch.dtype, device: torch.device, hide: bool = True) -> _Padding:
        """Create the 4D mask and the positions of the cached tokens.

        Args:
            dtype: ``bool`` for ``True`` at each token, or a floating type for a value that is added to the scores.
            device: Device of the model.
            hide: Whether the 4D mask hides the padding. The positions are the same in both cases.

        Returns:
            Tensors on the workers.
        """
        # The model arguments already have the column of the next token.
        seen = self.kwargs["attention_mask"].cpu().bool()[:, None, None, :-1]
        seen = seen if hide else torch.ones_like(seen)
        column = torch.ones(seen.shape[0], 1, 1, 1, dtype=torch.bool)
        if dtype != torch.bool:
            seen = torch.zeros(seen.shape, dtype=dtype).masked_fill(~seen, torch.finfo(dtype).min)
            column = torch.zeros(column.shape, dtype=dtype)
        # The model can change the positions of ``transformers``, so take them from its next inputs.
        position = self.model.prepare_inputs_for_generation(self.input_ids, next_sequence_length=1, **self.kwargs).get("position_ids")
        one = None if position is None else torch.ones(position.shape, dtype=position.dtype).to(device)
        position = None if position is None else position.to(device) - one
        return _Padding(seen.contiguous().to(device), column.to(device), position, one)

    def _try_mask(
        self, mask: torch.Tensor, dtype: torch.dtype | None = None, device: torch.device | None = None, hide: bool = True
    ) -> torch.Tensor:
        """Run one step on a copy of the cache.

        Args:
            mask: 2D mask with the column of the next token.
            dtype: Type of the 4D mask, or ``None`` to use the 2D mask.
            device: Device of the 4D mask.
            hide: Whether the 4D mask hides the tokens that ``mask`` hides.

        Returns:
            Logits ``[B, V]`` on the CPU, with zero for values that are not finite.
        """
        step = copy.copy(self)
        cache = copy.copy(self.kwargs["cache"])
        cache.layers = _copy_layers(cache)
        step.kwargs, step.worker_argmax = {**self.kwargs, "cache": cache, "attention_mask": mask}, False
        if dtype is not None and device is not None:
            step.padding = step._make_padding(dtype, device, hide)
        return step(self.input_ids[:, -1:]).to(torch.float32).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)

    def read(self, outputs: Any) -> torch.Tensor:
        """Update the model arguments and read the result of one model call.

        Args:
            outputs: Result of the model.

        Returns:
            Chosen tokens ``[B]``, or the logits ``[B, V]`` of the last position, on the CPU.
        """
        self.kwargs = self.model._update_model_kwargs_for_generation(outputs, self.kwargs, is_encoder_decoder=False)
        last = outputs.logits[:, -1]
        return (last.argmax(dim=-1) if self.worker_argmax else last).cpu()

    def __call__(self, token: torch.Tensor) -> torch.Tensor:
        """Run the model for the next token.

        Args:
            token: Token IDs ``[B, 1]`` on the CPU.

        Returns:
            Same as :meth:`read`.
        """
        self.input_ids = torch.cat([self.input_ids, token], dim=-1)
        kwargs = self.kwargs
        if self.padding is not None:
            kwargs = {k: v for k, v in kwargs.items() if k not in ("attention_mask", "position_ids")}
        inputs = self.model.prepare_inputs_for_generation(self.input_ids, next_sequence_length=1, **kwargs)
        if self.padding is not None:
            self.padding.add_token(inputs)
        held = _held_tensors(self.model) if self.replaces_state is None else None
        result = self.read(self.model(**inputs, return_dict=True))
        if held is not None:
            self.replaces_state = _replaced(held, _held_tensors(self.model))
            _REPLACES_STATE[self.model] = self.replaces_state
        return result


class _GuessStep(_ModelStep):
    """Run the model for a block with the last correct tokens and the guesses after them."""

    def __init__(self, first: _ModelStep, earlier: int) -> None:
        """Create the step from the step that ran the prompt.

        Args:
            first: Step after the prompt.
            earlier: Number of cached tokens that are not part of its token IDs.
        """
        super().__init__(first.model, first.input_ids, first.kwargs, first.worker_argmax)
        self.earlier: int = earlier
        # The model arguments already have the next token.
        self.total: int = first.input_ids.shape[1] + 1

    def run_block(self, block: torch.Tensor, length: int, physical: int) -> torch.Tensor:
        """Cut the wrong guesses from the cache and run the next block.

        Args:
            block: Token IDs ``[B, N]`` on the CPU.
            length: Number of tokens that stay in the cache.
            physical: Number of tokens in the cache.

        Returns:
            Chosen tokens ``[B, N]`` or logits ``[B, N, V]`` on the CPU.
        """
        self.kwargs["cache"].crop(length - physical)
        rows, count = block.shape
        total = length - self.earlier + count
        for _ in range(total - self.total):
            self.kwargs = self.model._update_model_kwargs_for_generation({}, dict(self.kwargs), is_encoder_decoder=False)
        self.total = max(self.total, total)
        # The model reads only the block. The tokens before it have no effect.
        ids = torch.cat([torch.zeros(rows, total - count, dtype=block.dtype), block], dim=-1)
        kwargs = {**self.kwargs, "logits_to_keep": count} if "logits_to_keep" in self.kwargs else self.kwargs
        inputs = self.model.prepare_inputs_for_generation(ids, next_sequence_length=count, **kwargs)
        logits = self.model(**inputs, return_dict=True).logits[:, -count:]
        return (logits.argmax(dim=-1) if self.worker_argmax else logits).cpu()


class _Decoder:
    """Run the prompt and the steps of one call, with replay where it is possible.

    A step can read a value in Python that later changes. Replay then stops with a failed guard, and the
    decoder runs all tokens so far again with a new cache.
    """

    def __init__(self, model: Any, input_ids: torch.Tensor, config: Any, kwargs: dict[str, Any], worker_argmax: bool, max_length: int | None) -> None:
        """Create the decoder without running the model.

        Args:
            model: Model that generates.
            input_ids: Prompt token IDs on the CPU.
            config: Generation configuration.
            kwargs: Model arguments that ``generate`` prepared.
            worker_argmax: Whether the worker chooses the token.
            max_length: Longest result with the prompt, or ``None`` if it is not known.
        """
        self.model: Any = model
        self.config: Any = config
        self.kwargs: dict[str, Any] = kwargs
        self.worker_argmax: bool = worker_argmax
        self.max_length: int | None = max_length
        self.prompt_length: int = input_ids.shape[1]
        self.earlier: int = _earlier_tokens(input_ids, config, kwargs)
        self.cache: Any = kwargs["cache"]
        self.plain: bool = _layer_names(self.cache) <= _PLAIN_LAYERS
        # The layers before the call. For a filled cache, they keep its tensors until the call ends.
        # Layers of another kind are empty here, but they can hold containers that the model changes.
        self.first_layers: list[Any] = _copy_layers(self.cache) if self.plain else copy.deepcopy(self.cache.layers)
        self.restarts: int = 0
        self.step: _ModelStep | None = None
        self.replay: StepReplay | None = None
        self.full: list[bool] = []
        self.prepared: bool = False
        # Guess for each position of the last result except the last one.
        self.guesses: torch.Tensor | None = None
        # Rows that ended, and the token that they get from now on.
        self.ended: tuple[torch.Tensor, torch.Tensor] | None = None

    def start(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run all tokens from Python.

        Args:
            input_ids: Prompt, and the new tokens after a failed guard.

        Returns:
            Chosen tokens ``[B, 1]``, or the logits ``[B, 1, V]`` of the last position, on the CPU.
        """
        config, kwargs = self.config, dict(self.kwargs)
        added = input_ids.shape[1] - self.prompt_length
        if added:
            self.restore()
            kwargs = self._add_tokens(kwargs, added)
            if hasattr(config, "_mask_length"):
                config = copy.copy(config)
                config._mask_length += added
        if kwargs.get("attention_mask") is not None:
            kwargs["attention_mask"] = kwargs["attention_mask"].cpu()
        self.step = step = _ModelStep(self.model, input_ids, kwargs, self.worker_argmax)
        self.replay, self.prepared, self.guesses = None, False, None
        result = step.prefill(config)[:, None]
        # Phi-3 makes another cache for a prompt behind the border of its rotary embedding.
        if (cache := step.kwargs.get("cache")) is not None and cache is not self.cache:
            self.cache = cache
            self.plain = self.plain and _layer_names(cache) <= _PLAIN_LAYERS
        return result

    def _add_tokens(self, kwargs: dict[str, Any], count: int) -> dict[str, Any]:
        """Add new tokens to the model arguments.

        Args:
            kwargs: Model arguments.
            count: Number of new tokens.

        Returns:
            Other dictionary with the new arguments.
        """
        kwargs = dict(kwargs)
        for _ in range(count):
            kwargs = self.model._update_model_kwargs_for_generation({}, kwargs, is_encoder_decoder=False)
        return kwargs

    def _prepare(self, step: _ModelStep) -> None:
        """Prepare the replay of the next steps, if it is possible.

        This runs before the first step and not after the prompt. The test of the mask runs the model for one
        more token, and a call that ends after the prompt can have no position for it.

        Args:
            step: Step after the prompt.
        """
        self.prepared = True
        if self.restarts > _MAX_RESTARTS:
            return
        if step.kwargs.get("attention_mask") is not None and _REPLACES_STATE.get(self.model):
            logger.warning("Each token runs from Python, because the modules of the model keep a state that is not in the cache")
            return
        if step.kwargs.get("attention_mask") is not None and (reason := step.keep_mask()) is not None:
            logger.warning("Each token runs from Python, because the batch has padding, and %s", reason)
            return
        tokens = step.input_ids.shape[1]
        length = tokens + self.earlier
        self.full = [count is not None and length >= count for count in _kept_tokens(self.cache)]
        self.replay = StepReplay(
            step,
            max_record=_MAX_RECORD,
            max_steps=max(1, self.max_length - tokens) if self.max_length is not None else _MAX_STEPS,
            max_calls=_calls_before_full(self.cache, length),
            trace_cache=_trace_cache(self.model, self.cache, length),
        )

    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run the model for the last token.

        Args:
            input_ids: All token IDs on the CPU.

        Returns:
            Same as :meth:`start`. A decoder with guesses can return more positions.

        Raises:
            ReplayError: If a worker fails.
        """
        assert self.step is not None
        token = input_ids[:, -1:]
        if self.step.kwargs.get("attention_mask") is not None and self.step.prompt_replaces_state and self.model not in _REPLACES_STATE:
            # The test of the mask runs the model, which can change a state in the modules. So find out first.
            return self.step(token)[:, None]
        if not self.prepared:
            self._prepare(self.step)
        if self.replay is None:
            return self.step(token)[:, None]
        try:
            result = self.replay(token)
            if self.step.replaces_state:
                logger.warning("Each token runs from Python, because the modules of the model keep a state that is not in the cache")
                self.close()
                self.replay = None
            return result[:, None]
        except ReplayGuardError as exc:
            return self._restart(input_ids, exc)

    def _restart(self, input_ids: torch.Tensor, error: ReplayGuardError) -> torch.Tensor:
        """Run all tokens again after a failed guard.

        Args:
            input_ids: All token IDs on the CPU.
            error: Error of the replay.

        Returns:
            Same as :meth:`start`.
        """
        logger.warning("Replay stopped, because the model reads a value in Python that changed. The call runs its %d tokens again and goes on", input_ids.shape[1])
        logger.debug("Failed guard: %s", error)
        self.close()
        self.restarts += 1
        return self.start(input_ids)

    def finish_cache(self, input_ids: torch.Tensor) -> Any:
        """Give the Python cache the tokens of the replayed steps.

        Args:
            input_ids: All token IDs on the CPU.

        Returns:
            Cache with all tokens except the last one, or ``None`` if a layer has other tensors than keys and values.
        """
        if not self.plain:
            return None
        steps = self.replay.replayed_steps if self.replay is not None else 0
        if self.replay is not None and steps:
            for layer, full in zip(self.cache.layers, self.full, strict=True):
                keys = layer.keys
                if keys is None:
                    continue
                layer.keys = self.replay.latest(keys, 2, 0 if full else steps)
                layer.values = self.replay.latest(layer.values, 2, 0 if full else steps)
                if layer.keys is not keys and hasattr(layer, "cumulative_length"):
                    layer.cumulative_length += steps
        return self.cache

    def restore(self) -> None:
        """Give the cache of the caller the layers that it had before the call."""
        self.cache = self.kwargs["cache"]
        self.cache.layers = [copy.copy(layer) for layer in self.first_layers] if self.plain else copy.deepcopy(self.first_layers)

    def close(self) -> None:
        """Free the results of the replayed steps on the workers."""
        if self.replay is not None:
            self.replay.close()


def _first_line(error: Exception) -> str:
    """Return the first line of an error message, without the stack of a worker.

    Args:
        error: Error.

    Returns:
        Type and first line.
    """
    return f"{type(error).__name__}: {str(error).partition(chr(10))[0]}"


class _GuessDecoder(_Decoder):
    """Let the model check several guesses in each step.

    A step runs the last correct token and ``K`` guesses. The next step first cuts the wrong guesses from
    the cache. A step can also start some tokens earlier and calculate known tokens again, so that the
    block has always ``K + 1`` tokens.
    """

    def __init__(self, guesser: Guesser, *args: Any) -> None:
        """Create the decoder without running the model.

        Args:
            guesser: Source of the guesses.
            *args: Arguments of :class:`_Decoder`.
        """
        super().__init__(*args)
        self.guesser: Guesser | None = guesser
        self.block_step: _GuessStep | None = None
        # Tokens in the cache, and the same number after the last recorded step.
        self.physical: int = 0
        self.recorded: int = 0
        # Last position that a block can have.
        self.border: int | None = None
        self.known: int = 0
        self.cuts: list[int] = []
        # Last recorded block that has all its guesses.
        self.block: torch.Tensor | None = None
        self.accepted: deque[int] = deque(maxlen=_CHECKED_STEPS)
        # Source of a call that stopped guessing, its last guesses, their position, and the results of the tests.
        self.idle: Guesser | None = None
        self.test: tuple[int, torch.Tensor] | None = None
        self.tests: deque[int] = deque(maxlen=_TESTS)

    def _prepare_guesses(self, input_ids: torch.Tensor) -> str | None:
        """Prepare the steps with guesses, if they are possible.

        Args:
            input_ids: Prompt and its first new token on the CPU.

        Returns:
            Reason why the call cannot use guesses, or ``None``. The reason is empty if the call is too short.
        """
        step, guesser = self.step, self.guesser
        assert step is not None and guesser is not None
        if self.max_length is not None and self.max_length < guesser.count + 2:
            return ""
        if not self.plain or not _can_go_back(self.cache):
            return "the cache has layers with a state that cannot go back to an earlier token"
        if step.kwargs.get("attention_mask") is not None:
            return "the batch has padding"
        if step.prompt_replaces_state and _REPLACES_STATE.get(self.model, True):
            return "the modules of the model keep a state that is not in the cache"
        length = input_ids.shape[1] - 1 + self.earlier
        last = None if self.max_length is None else self.max_length + self.earlier - 1
        positions = getattr(_text_config(self.model.config), "max_position_embeddings", None)
        self.full = [count is not None and length >= count for count in _kept_tokens(self.cache)]
        if self.cache.get_seq_length() != length:
            return "the model does not use the cache"
        if _rope_border(self.model.config, length - guesser.count, length + 1) is not None:
            return "a step could start before the token at which the rotary embedding changes"
        self.border = min((count for count in (last, positions) if count is not None), default=None)
        if any(self.full):
            # A full window keeps only the tokens of the last block, so a block cannot start earlier.
            self.border, longest = None, None if last is None else last + guesser.count + 1
            if (positions is not None and (longest is None or longest > positions)) or _rope_border(self.model.config, length, longest) is not None:
                return "a sliding window is full, and the model has no positions for guesses after the end of the call"
        elif self.border is not None and length >= self.border:
            return "the text already has all positions of the model"
        try:
            reason = guesser.start(input_ids[:, :-1], self.max_length)
        except Exception as exc:
            reason = f"their source failed: {_first_line(exc)}"
        if reason is not None:
            return reason
        for layer in self.cache.layers:
            if hasattr(layer, "activate_past_recording"):
                layer.activate_past_recording()
        self.block_step = _GuessStep(step, self.earlier)
        self.physical = self.recorded = length
        self.replay = StepReplay(
            self.block_step.run_block,
            max_record=_MAX_RECORD,
            max_steps=_MAX_STEPS if self.max_length is None else self.max_length,
            trace_cache=_trace_cache(self.model, self.cache, length, guesser.count),
        )
        self.prepared = True
        return None

    def _without_guesses(self, input_ids: torch.Tensor, *, resume: bool = False) -> torch.Tensor:
        """Go on with one token in each step.

        Args:
            input_ids: All token IDs on the CPU.
            resume: Whether the call can guess again later, if the source costs almost nothing.

        Returns:
            Same as :meth:`start`.
        """
        assert self.guesser is not None
        if self.block_step is not None:
            self._change_steps(input_ids)
            self.idle = self.guesser if resume and self.guesser.free else None
        self.guesser.close()
        self.guesser = self.guesses = None
        return super().__call__(input_ids)

    def _change_steps(self, input_ids: torch.Tensor) -> None:
        """Give the cache back to Python, so that the next step can have another number of tokens.

        Args:
            input_ids: All token IDs on the CPU.
        """
        assert self.step is not None
        self.finish_cache(input_ids)
        self.close()
        known = input_ids[:, :-1]
        kwargs = self._add_tokens(self.step.kwargs, known.shape[1] - self.step.input_ids.shape[1])
        step = _ModelStep(self.model, known, kwargs, self.worker_argmax)
        step.prompt_replaces_state = self.step.prompt_replaces_state
        self.step, self.replay, self.prepared, self.block_step = step, None, False, None

    def _guess_again(self, input_ids: torch.Tensor) -> bool:
        """Test the guesses of a call that stopped guessing.

        Args:
            input_ids: All token IDs on the CPU.

        Returns:
            Whether the call must guess again from this step on.
        """
        if self.idle is None or self.replay is None or not self.replay.replaying:
            return False
        try:
            return self._test_guesses(self.idle, input_ids)
        except Exception as exc:
            logger.warning("The call goes on without guesses, because their source failed: %s", _first_line(exc))
            self.idle = None
            return False

    def _test_guesses(self, source: Guesser, input_ids: torch.Tensor) -> bool:
        """Compare the guesses of the last test with the text, and start the next test.

        Args:
            source: Source of the guesses.
            input_ids: All token IDs on the CPU.

        Returns:
            Whether enough guesses were right.
        """
        length = input_ids.shape[1]
        if self.test is not None:
            start, guesses = self.test
            count = length - start
            if count < guesses.shape[1] and torch.equal(input_ids[:, start:], guesses[:, :count]):
                return False
            equal = (input_ids[:, start:] == guesses[:, :count]).all(dim=0).tolist()
            self.tests.append(equal.index(False) if False in equal else count)
        elif not self.tests:
            source.start(input_ids, self.max_length)
        self.test = (length, source(input_ids))
        return len(self.tests) == _TESTS and sum(self.tests) >= _TESTS and (self.max_length is None or self.max_length - length > _CHECKED_STEPS)

    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run the model for the last token and the guesses after it.

        Args:
            input_ids: All token IDs on the CPU.

        Returns:
            Chosen tokens ``[B, N]`` or logits ``[B, N, V]`` on the CPU. ``guesses`` has the guess for each
            position except the last one. A position counts only if all guesses before it are right.
        """
        if self.guesser is None:
            if not self._guess_again(input_ids):
                return super().__call__(input_ids)
            logger.info("The call guesses again, because the last %d tests had %d right guesses", _TESTS, sum(self.tests))
            self._change_steps(input_ids)
            self.guesser, self.idle, self.test, self.block = self.idle, None, None, None
            self.tests.clear()
            self.cuts.clear()
            self.accepted.clear()
        assert self.guesser is not None
        count = self.guesser.count
        if self.block_step is None:
            if (reason := self._prepare_guesses(input_ids)) is not None:
                if reason:
                    logger.warning("The call uses no guesses, because %s", reason)
                return self._without_guesses(input_ids)
        elif self.border is not None and input_ids.shape[1] + self.earlier > self.border:
            # A stopping criterion can still end the call before the model needs a position that it does not have.
            return self._without_guesses(input_ids)
        else:
            self.accepted.append(input_ids.shape[1] - self.known - 1)
            limit = min(_MIN_ACCEPTED[0] * count, _MIN_ACCEPTED[1]) * _CHECKED_STEPS
            if len(self.accepted) == _CHECKED_STEPS and sum(self.accepted) < limit:
                logger.info("The call goes on without guesses, because the model accepted only %d of the last %d", sum(self.accepted), count * _CHECKED_STEPS)
                return self._without_guesses(input_ids, resume=True)
        assert self.replay is not None
        self.known = input_ids.shape[1]
        length = self.known - 1 + self.earlier
        # The recorder needs steps with different cuts.
        cut = self.physical - length
        again = int(not self.replay.replaying and self.cuts[-2:] == [cut, cut] and len(self.cuts) < _MAX_RECORD)
        if self.border is not None:
            again = max(again, length + count + 1 - self.border)
        if again >= self.known:
            # In a chat turn, the tokens before the new ones are only in the cache.
            return self._without_guesses(input_ids)
        try:
            guesses = self.guesser(input_ids)[:, : count - again]
        except Exception as exc:
            logger.warning("The call goes on without guesses, because their source failed: %s", _first_line(exc))
            return self._without_guesses(input_ids)
        self.cuts.append(cut + again)
        vocab_size = self.model.get_input_embeddings().weight.shape[0]
        # A draft model can have more tokens than the large model.
        guesses = guesses.clamp(max=vocab_size - 1)
        if self.ended is not None:
            guesses = torch.where(self.ended[0][:, None], self.ended[1], guesses)
        self.guesses = guesses
        block = torch.cat([input_ids[:, self.known - 1 - again :], self.guesses], dim=-1)
        replayed = self.replay.replaying
        if not replayed:
            if self.guesses.shape[1] and self.block is not None and torch.equal(block, self.block):
                # A text can repeat one token. The recorder needs different blocks, so change the last guess.
                # The new value must not be a linear function of the counters.
                block = block.clone()
                block[:, -1] = len(self.cuts) ** 2 % vocab_size
                self.guesses = block[:, again + 1 :]
            else:
                self.block = block
        try:
            result = self.replay(block, counters=(length - again, self.physical))
        except ReplayGuardError as exc:
            self.guesser.close()
            self.guesser = self.block_step = self.idle = None
            return self._restart(input_ids, exc)
        self.physical = length - again + count + 1
        if not replayed:
            self.recorded = self.physical
        return result[:, again:]

    def finish_cache(self, input_ids: torch.Tensor) -> Any:
        """Give the Python cache all tokens except the last one, and cut the wrong guesses.

        Args:
            input_ids: All token IDs on the CPU.

        Returns:
            Cache.
        """
        if self.block_step is None or self.replay is None:
            return super().finish_cache(input_ids)
        length = input_ids.shape[1] - 1 + self.earlier
        for layer, full in zip(self.cache.layers, self.full, strict=True):
            if layer.keys is None:
                continue
            if self.replay.replayed_steps:
                grown = 0 if full else self.physical - self.recorded
                layer.keys, layer.values = (self.replay.latest(t, 2, grown) for t in (layer.keys, layer.values))
                if hasattr(layer, "cumulative_length"):
                    layer.cumulative_length = self.physical
            layer.crop(length - self.physical)
            if hasattr(layer, "record_past"):
                layer.record_past = False
        self.physical = length
        return self.cache

    def close(self) -> None:
        """Free the results of the replayed steps on the workers, also those of the guesses."""
        super().close()
        if self.guesser is not None:
            self.guesser.close()


@torch.no_grad()
def replay_generate(
    model: Any,
    input_ids: torch.Tensor,
    logits_processor: Any,
    stopping_criteria: Any,
    generation_config: Any,
    synced_gpus: bool = False,
    streamer: Any = None,
    guesser: Guesser | None = None,
    **model_kwargs: Any,
) -> Any:
    """Decode with step trace replay. Pass this as ``custom_generate`` of ``model.generate()``.

    The normal loop of ``transformers`` runs when replay does not support the call.

    Args:
        model: Model that generates.
        input_ids: Prompt token IDs ``[B, S]``.
        logits_processor: Processors that change the scores.
        stopping_criteria: Criteria that end the generation.
        generation_config: Generation configuration.
        synced_gpus: Whether other processes must run the same number of steps.
        streamer: Object that receives each token. ``transformers`` does not pass it to a custom
            function, so use :func:`generate` for streaming.
        guesser: Source of guesses that the model checks. Without it, ``prompt_lookup_num_tokens`` of the
            configuration selects guesses from the text.
        **model_kwargs: Model arguments that ``generate`` prepared.

    Returns:
        Token IDs, or a ``GenerateDecoderOnlyOutput``.

    Raises:
        ReplayError: If a replayed step fails.
    """
    config = generation_config
    limit = getattr(stopping_criteria, "max_length", None)
    reason = _why_not_replay(model, input_ids, logits_processor, config, synced_gpus, model_kwargs, limit)
    count = getattr(config, "prompt_lookup_num_tokens", None)
    if guesser is None and count:
        guesser = PromptLookup(int(count), getattr(config, "max_matching_ngram_size", None))
    if reason is not None:
        logger.warning("Each token runs from Python, because %s", reason)
        loop = model._sample if getattr(config, "num_beams", 1) in (None, 1) else model._beam_search
        with whole_batches(model):
            return loop(
                input_ids,
                logits_processor=logits_processor,
                stopping_criteria=stopping_criteria,
                generation_config=config,
                synced_gpus=synced_gpus,
                streamer=streamer,
                **model_kwargs,
            )

    as_dict = bool(config.return_dict_in_generate)
    scores: tuple[torch.Tensor, ...] | None = () if as_dict and config.output_scores else None
    raw_logits: tuple[torch.Tensor, ...] | None = () if as_dict and config.output_logits else None
    worker_argmax = not config.do_sample and len(logits_processor) == 0 and scores is None and raw_logits is None
    has_eos = any(hasattr(criteria, "eos_token_id") for criteria in stopping_criteria)
    pad = config._pad_token_tensor.cpu() if config._pad_token_tensor is not None else None

    ids = input_ids.cpu()
    unfinished = torch.ones(ids.shape[0], dtype=torch.long)
    own_cache = getattr(model_kwargs["cache"], "_is_user_defined", False)
    cache = None
    settings = (model, ids, config, model_kwargs, worker_argmax, limit)
    decoder = _Decoder(*settings) if guesser is None else _GuessDecoder(guesser, *settings)
    try:
        with whole_batches(model):
            result, position = decoder.start(ids), 0
            while True:
                if worker_argmax:
                    tokens = result[:, position]
                else:
                    logits = result[:, position].to(torch.float32)
                    token_scores = logits_processor(ids, logits)
                    if scores is not None:
                        scores += (token_scores,)
                    if raw_logits is not None:
                        raw_logits += (logits,)
                    if config.do_sample:
                        tokens = torch.multinomial(torch.softmax(token_scores, dim=-1), num_samples=1).squeeze(1)
                    else:
                        tokens = token_scores.argmax(dim=-1)
                if has_eos and pad is not None:
                    tokens = tokens * unfinished + pad * (1 - unfinished)
                right = decoder.guesses is not None and position < decoder.guesses.shape[1]
                right = right and torch.equal(tokens, decoder.guesses[:, position])
                ids = torch.cat([ids, tokens[:, None]], dim=-1)
                if streamer is not None:
                    streamer.put(tokens)
                unfinished = unfinished & ~stopping_criteria(ids, scores)
                if int(unfinished.max()) == 0:
                    break
                if has_eos and pad is not None:
                    decoder.ended = (unfinished == 0, pad)
                if right:
                    # The model already ran with this token, so the next position is valid too.
                    position += 1
                else:
                    result, position = decoder(ids), 0
            if as_dict or own_cache:
                cache = decoder.finish_cache(ids)
    except BaseException:
        if own_cache:
            # The tensors of the last steps can be gone. The cache of the caller must stay valid.
            decoder.restore()
        raise
    finally:
        decoder.close()
    if streamer is not None:
        streamer.end()
    sequences = ids.to(input_ids.device)
    if not as_dict:
        return sequences
    output_type = importlib.import_module("transformers.generation.utils").GenerateDecoderOnlyOutput
    return output_type(sequences=sequences, scores=scores, logits=raw_logits, cache=cache)


def _first_setting(name: str, *configs: Any) -> Any:
    """Return a setting from the first configuration that has it.

    Args:
        name: Name of the setting.
        *configs: Generation configurations or ``None``.

    Returns:
        Value, or ``None``.
    """
    return next((value for config in configs if (value := getattr(config, name, None))), None)


def generate(model: Any, inputs: torch.Tensor | None = None, *, streamer: Any = None, **kwargs: Any) -> Any:
    """Run ``model.generate()`` with step trace replay.

    Args:
        model: ``transformers`` model on densor workers.
        inputs: First input of the model, for example the token IDs, if it is not in ``kwargs``.
        streamer: Object that receives the prompt and each new token.
        **kwargs: Other arguments of ``model.generate()``.

    Returns:
        Result of ``model.generate()`` on the CPU.

    Raises:
        ReplayError: If a replayed step fails.
        ValueError: If ``custom_generate`` is set.
    """
    if "custom_generate" in kwargs:
        raise ValueError("densor.generate sets custom_generate itself")
    guesser: Guesser | None = None
    small = kwargs.pop("assistant_model", None)
    given = kwargs.get("generation_config")
    if kwargs.get("prompt_lookup_num_tokens"):
        count = int(kwargs.pop("prompt_lookup_num_tokens"))
        size = kwargs.pop("max_matching_ngram_size", None) or _first_setting("max_matching_ngram_size", given, getattr(model, "generation_config", None))
        guesser = PromptLookup(count, size)
    elif small is not None:
        chosen = kwargs.get("num_assistant_tokens") or _first_setting("num_assistant_tokens", given, getattr(small, "generation_config", None))
        guesser = DraftModel(small, int(chosen or DEFAULT_GUESSES))
    device = next(model.parameters()).device
    # Without token IDs, the model makes them on the device of the sound or the images, and all inputs stay there.
    ids = kwargs.get("input_ids")
    if ids is None and inputs is not None and not inputs.is_floating_point():
        ids = inputs

    def _move(name: str, value: Any) -> Any:
        """Put an argument where the call needs it.

        Args:
            name: Name of the argument.
            value: Value of the argument.

        Returns:
            Tensor on another device, or the same value.
        """
        if not isinstance(value, torch.Tensor):
            return value
        # The controller chooses the tokens, so values for each token are on the CPU. Other values, such as the
        # positions of the parts of an image, belong to an input on the workers.
        if ids is not None and (name in _TEXT_INPUTS or (name.endswith(("_ids", "_mask")) and value.shape[:2] == ids.shape[:2])):
            return value.cpu()
        return value.to(device) if device.type == Backend.DENSOR else value

    with whole_batches(model):
        kwargs = {name: _move(name, value) for name, value in kwargs.items()}
        # The first parameter has another name in each model, so a missing value must not take its place.
        first = () if inputs is None else (_move("inputs" if inputs.is_floating_point() else "input_ids", inputs),)
        return model.generate(*first, streamer=streamer, custom_generate=functools.partial(replay_generate, streamer=streamer, guesser=guesser), **kwargs)


__all__ = ["generate", "replay_generate", "whole_batches"]
