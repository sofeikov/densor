"""Decode ``transformers`` models with step trace replay."""

from __future__ import annotations

import copy
import functools
import importlib
import weakref
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import torch

from .client import WorkerError
from .enums import Backend
from .logging_utils import get_logger
from .replay import ReplayGuardError, StepReplay, TraceCache
from .runtime import RUNTIME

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
# Traces of earlier calls for each model, and for each answer to "which windows are full?".
_TRACES: weakref.WeakKeyDictionary[Any, dict[tuple[bool, ...], TraceCache]] = weakref.WeakKeyDictionary()
# Hooks from these packages do the same operations for each new token.
_KNOWN_HOOKS: tuple[str, ...] = ("densor.", "transformers.")
# A linear attention layer updates a state of fixed size in place.
_KNOWN_LAYERS: frozenset[str] = frozenset(
    {"DynamicLayer", "DynamicSlidingWindowLayer", "LinearAttentionLayer", "LinearAttentionAndFullAttentionLayer"}
)
# These layers hold only keys and values, and each update makes new tensors.
_PLAIN_LAYERS: frozenset[str] = frozenset({"DynamicLayer", "DynamicSlidingWindowLayer"})
# Type of the 4D attention mask that a model accepts, or ``None``, for each attention kernel and weight type.
_MASK_TYPES: weakref.WeakKeyDictionary[Any, dict[tuple[str, torch.dtype], torch.dtype | None]] = weakref.WeakKeyDictionary()
# Whether a model puts new tensors into its modules in each step.
_REPLACES_STATE: weakref.WeakKeyDictionary[Any, bool] = weakref.WeakKeyDictionary()


def whole_batches(model: torch.nn.Module) -> AbstractContextManager[None]:
    """Keep each new tensor whole while a model with pinned weights runs.

    densor splits a new tensor with several rows over all workers. If each weight is on one worker, as
    with a ``device_map``, each layer must then collect the rows again. In this context, the rows stay
    together on the worker of the current layer. The rule also applies to a backward pass that starts in
    this context.

    Args:
        model: Model on densor workers.

    Returns:
        Context manager. It does nothing if a weight is not pinned to one worker.
    """
    workers = [RUNTIME.get_tensor_worker_idx(p) for p in model.parameters()]
    return nullcontext() if not workers or workers[0] is None or None in workers else RUNTIME.whole_tensors(workers[0])


def _layer_names(cache: Any) -> set[str]:
    """Return the class names of the layers of a cache.

    Args:
        cache: Cache of the call. ``DynamicCache()`` creates its layers during the first model call.

    Returns:
        Class names, or an empty set for a cache without layers.
    """
    names = {type(layer).__name__ for layer in getattr(cache, "layers", None) or ()}
    later = getattr(cache, "layer_class_to_replicate", None)
    return names if names or later is None else {later.__name__}


def _copy_layers(cache: Any) -> list[Any]:
    """Copy the layers of a cache, but not their tensors.

    Args:
        cache: Cache with plain layers.

    Returns:
        Layers that do not change when the cache gets new tokens.
    """
    return [copy.copy(layer) for layer in cache.layers]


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


def _calls_before_full(cache: Any, length: int) -> int | None:
    """Count the calls with one token until a sliding window becomes full.

    A layer with a window of ``W`` tokens keeps ``W - 1`` tokens. A step does other operations when
    the layer has them.

    Args:
        cache: Cache of the call.
        length: Length of the prompt, with the tokens that the cache has.

    Returns:
        Number of calls, or ``None`` if each window is full after the prompt or if there is none.
    """
    return min((count - length for count in _kept_tokens(cache) if count is not None and count > length), default=None)


def _kept_tokens(cache: Any) -> list[int | None]:
    """Return the largest number of tokens that each layer of a cache keeps.

    Args:
        cache: Cache of the call.

    Returns:
        One number for each layer, or ``None`` for a layer without a window.
    """
    windows = [getattr(layer, "sliding_window", None) for layer in cache.layers]
    return [None if window is None else int(window) - 1 for window in windows]


def _rope_border(config: Any, length: int, max_length: int | None) -> int | None:
    """Find a sequence length at which the rotary embedding changes during the call.

    Args:
        config: Model configuration.
        length: Length of the prompt.
        max_length: Longest result with the prompt, or ``None`` if it is not known.

    Returns:
        Longest sequence with the first form of the embedding, or ``None`` if the form does not change.
    """
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    found = getattr(text, "rope_parameters", None) or getattr(text, "rope_scaling", None)
    if not isinstance(found, dict):
        return None
    for rope in (found, *(v for v in found.values() if isinstance(v, dict))):
        kind = str(rope.get("rope_type", rope.get("type", "")))
        if "dynamic" not in kind and kind != "longrope":
            continue
        limits = (rope.get("original_max_position_embeddings"), getattr(text, "max_position_embeddings", None))
        for limit in limits:
            # The model does not get the last token of the result.
            if limit is not None and length <= limit and (max_length is None or max_length - 1 > limit):
                return int(limit)
    return None


def _trace_cache(model: Any, cache: Any, length: int) -> TraceCache | None:
    """Return the traces of earlier calls that can go on in the same way as this call.

    Args:
        model: Model that generates.
        cache: Cache of the call.
        length: Length of the prompt, with the tokens that the cache has.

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
    return _TRACES.setdefault(model, {}).setdefault(full if any(full) else (), TraceCache())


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
        text = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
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

    def start(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run all tokens from Python.

        Args:
            input_ids: Prompt, and the new tokens after a failed guard.

        Returns:
            Same as :meth:`_ModelStep.read`.
        """
        config, kwargs = self.config, dict(self.kwargs)
        added = input_ids.shape[1] - self.prompt_length
        if added:
            self.restore()
            for _ in range(added):
                kwargs = self.model._update_model_kwargs_for_generation({}, kwargs, is_encoder_decoder=False)
            if hasattr(config, "_mask_length"):
                config = copy.copy(config)
                config._mask_length += added
        if kwargs.get("attention_mask") is not None:
            kwargs["attention_mask"] = kwargs["attention_mask"].cpu()
        self.step = step = _ModelStep(self.model, input_ids, kwargs, self.worker_argmax)
        self.replay, self.prepared = None, False
        return step.prefill(config)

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
            Same as :meth:`_ModelStep.read`.

        Raises:
            ReplayError: If a worker fails.
        """
        assert self.step is not None
        token = input_ids[:, -1:]
        if self.step.kwargs.get("attention_mask") is not None and self.step.prompt_replaces_state and self.model not in _REPLACES_STATE:
            # The test of the mask runs the model, which can change a state in the modules. So find out first.
            return self.step(token)
        if not self.prepared:
            self._prepare(self.step)
        if self.replay is None:
            return self.step(token)
        try:
            result = self.replay(token)
            if self.step.replaces_state:
                logger.warning("Each token runs from Python, because the modules of the model keep a state that is not in the cache")
                self.close()
                self.replay = None
            return result
        except ReplayGuardError as exc:
            logger.warning("Replay stopped, because the model reads a value in Python that changed. The call runs its %d tokens again and goes on", input_ids.shape[1])
            logger.debug("Failed guard: %s", exc)
        self.close()
        self.restarts += 1
        return self.start(input_ids)

    def finish_cache(self) -> Any:
        """Give the Python cache the tokens of the replayed steps.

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
                layer.keys = self.replay.latest(keys, 2, 0 if full else 1)
                layer.values = self.replay.latest(layer.values, 2, 0 if full else 1)
                if layer.keys is not keys and hasattr(layer, "cumulative_length"):
                    layer.cumulative_length += steps
        return self.cache

    def restore(self) -> None:
        """Give the cache the layers that it had before the call."""
        self.cache.layers = [copy.copy(layer) for layer in self.first_layers] if self.plain else copy.deepcopy(self.first_layers)

    def close(self) -> None:
        """Free the results of the replayed steps on the workers."""
        if self.replay is not None:
            self.replay.close()


@torch.no_grad()
def replay_generate(
    model: Any,
    input_ids: torch.Tensor,
    logits_processor: Any,
    stopping_criteria: Any,
    generation_config: Any,
    synced_gpus: bool = False,
    streamer: Any = None,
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
        **model_kwargs: Model arguments that ``generate`` prepared.

    Returns:
        Token IDs, or a ``GenerateDecoderOnlyOutput``.

    Raises:
        ReplayError: If a replayed step fails.
    """
    config = generation_config
    limit = getattr(stopping_criteria, "max_length", None)
    reason = _why_not_replay(model, input_ids, logits_processor, config, synced_gpus, model_kwargs, limit)
    if getattr(config, "prompt_lookup_num_tokens", None):
        logger.warning("densor ignores prompt_lookup_num_tokens. Each model call gives one token")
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
    decoder = _Decoder(model, ids, config, model_kwargs, worker_argmax, limit)
    try:
        with whole_batches(model):
            result = decoder.start(ids)
            while True:
                if worker_argmax:
                    tokens = result
                else:
                    logits = result.to(torch.float32)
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
                ids = torch.cat([ids, tokens[:, None]], dim=-1)
                if streamer is not None:
                    streamer.put(tokens)
                unfinished = unfinished & ~stopping_criteria(ids, scores)
                if int(unfinished.max()) == 0:
                    break
                result = decoder(ids)
            if as_dict or own_cache:
                cache = decoder.finish_cache()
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
    if kwargs.pop("assistant_model", None) is not None:
        logger.warning("densor ignores assistant_model. Each model call gives one token")
    device = next(model.parameters()).device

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
        # Processors keep tensors on the device of the token IDs, and the controller chooses the tokens.
        if name.endswith(("_ids", "_mask")):
            return value.cpu()
        return value.to(device) if device.type == Backend.DENSOR else value

    with whole_batches(model):
        kwargs = {name: _move(name, value) for name, value in kwargs.items()}
        # The first parameter has another name in each model, so a missing value must not take its place.
        first = () if inputs is None else (_move("inputs" if inputs.is_floating_point() else "input_ids", inputs),)
        return model.generate(*first, streamer=streamer, custom_generate=functools.partial(replay_generate, streamer=streamer), **kwargs)


__all__ = ["generate", "replay_generate", "whole_batches"]
