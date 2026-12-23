"""Decode ``transformers`` models with step trace replay."""

from __future__ import annotations

import functools
import importlib
import weakref
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch

from .logging_utils import get_logger
from .replay import StepReplay, TraceCache
from .runtime import RUNTIME

logger = get_logger(__name__)

_MAX_RECORD: int = 32
_MAX_STEPS: int = 1 << 20
# Traces of earlier calls for each model, and for each answer to "which windows are full?".
_TRACES: weakref.WeakKeyDictionary[Any, dict[tuple[bool, ...], TraceCache]] = weakref.WeakKeyDictionary()
# Hooks from these packages do the same operations for each new token.
_KNOWN_HOOKS: tuple[str, ...] = ("densor.", "transformers.")
# A linear attention layer updates a state of fixed size in place.
_KNOWN_LAYERS: frozenset[str] = frozenset(
    {"DynamicLayer", "DynamicSlidingWindowLayer", "LinearAttentionLayer", "LinearAttentionAndFullAttentionLayer"}
)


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


def _calls_before_full(cache: Any, length: int) -> int | None:
    """Count the calls with one token until a sliding window becomes full.

    A layer with a window of ``W`` tokens keeps ``W - 1`` tokens. A step does other operations when
    the layer has them.

    Args:
        cache: Empty cache of the call.
        length: Length of the prompt.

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
        cache: Empty cache of the call.
        length: Length of the prompt.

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
    if kwargs.get("attention_mask") is not None:
        return "the batch has padding, or the attention mask is not constant"
    if not all(hasattr(model, name) for name in ("_prefill", "_update_model_kwargs_for_generation")):
        return "this version of transformers has another generation interface"
    cache = kwargs.get("cache")
    if not kwargs.get("use_cache") or cache is None:
        return "the call uses no cache"
    layers = getattr(cache, "layers", None)
    if not layers or any(type(layer).__name__ not in _KNOWN_LAYERS or getattr(layer, "record_past", False) for layer in layers):
        return "the cache has layers that are not plain growing or sliding layers"
    if getattr(cache, "_is_user_defined", False) or cache.get_seq_length() > 0:
        return "the caller passed a cache"
    length = input_ids.shape[1]
    calls = _calls_before_full(cache, length)
    if calls is not None and (max_length is None or max_length - length - 1 > calls):
        return (
            f"a sliding window of the cache becomes full during the call. Replay needs a max_length of {length + calls + 1} "
            "or less, or a prompt that fills the window"
        )
    border = _rope_border(model.config, length, max_length)
    if border is not None:
        return f"the rotary embedding of the model changes when the sequence has more than {border} tokens"
    if input_ids.device.type != "cpu" and len(processors) > 0:
        return "the inputs are not on the CPU and the call uses logits processors"
    return None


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
        # Whether a step puts new tensors into the modules. The first step finds it out.
        self.replaces_state: bool | None = None
        workers = [RUNTIME.get_tensor_worker_idx(p) for p in model.parameters()]
        # When each weight is on one worker, a batch stays whole on the worker of the current layer.
        self.first_worker: int | None = workers[0] if workers and None not in workers else None

    def prefill(self, config: Any) -> torch.Tensor:
        """Run the model for the prompt.

        Args:
            config: Generation configuration.

        Returns:
            Same as :meth:`read`.
        """
        first = not getattr(config, "is_assistant", False)
        with self._placement():
            return self.read(self.model._prefill(self.input_ids, config, self.kwargs, is_first_iteration=first))

    def _placement(self) -> AbstractContextManager[None]:
        """Return the context for the tensors that the model creates.

        Returns:
            Context manager.
        """
        return nullcontext() if self.first_worker is None else RUNTIME.whole_tensors(self.first_worker)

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
        held = _held_tensors(self.model) if self.replaces_state is None else None
        with self._placement():
            inputs = self.model.prepare_inputs_for_generation(self.input_ids, next_sequence_length=1, **self.kwargs)
            result = self.read(self.model(**inputs, return_dict=True))
        if held is not None:
            now = _held_tensors(self.model)
            self.replaces_state = now.keys() != held.keys() or any(now[key] is not t for key, t in held.items())
        return result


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
        Token IDs, or a ``GenerateDecoderOnlyOutput`` without a cache.

    Raises:
        ReplayError: If a replayed step fails.
    """
    config = generation_config
    limit = getattr(stopping_criteria, "max_length", None)
    reason = _why_not_replay(model, input_ids, logits_processor, config, synced_gpus, model_kwargs, limit)
    if reason is not None:
        logger.warning("Each token runs from Python, because %s", reason)
        loop = model._sample if getattr(config, "num_beams", 1) in (None, 1) else model._beam_search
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
    calls = _calls_before_full(model_kwargs["cache"], ids.shape[1])
    traces = _trace_cache(model, model_kwargs["cache"], ids.shape[1])
    model_step = _ModelStep(model, ids, model_kwargs, worker_argmax)
    result = model_step.prefill(config)
    warned = False
    steps = max(1, limit - ids.shape[1]) if limit is not None else _MAX_STEPS
    with StepReplay(model_step, max_record=_MAX_RECORD, max_steps=steps, max_calls=calls, trace_cache=traces) as step:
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
            result = model_step(tokens[:, None]) if model_step.replaces_state else step(tokens[:, None])
            if model_step.replaces_state and not warned:
                warned = True
                logger.warning("Each token runs from Python, because the modules of the model keep a state that is not in the cache")
    if streamer is not None:
        streamer.end()
    sequences = ids.to(input_ids.device)
    if not as_dict:
        return sequences
    output_type = importlib.import_module("transformers.generation.utils").GenerateDecoderOnlyOutput
    return output_type(sequences=sequences, scores=scores, logits=raw_logits)


def generate(model: Any, inputs: torch.Tensor | None = None, *, streamer: Any = None, **kwargs: Any) -> Any:
    """Run ``model.generate()`` with step trace replay.

    Args:
        model: ``transformers`` model on densor workers.
        inputs: Prompt token IDs, if they are not in ``kwargs`` as ``input_ids``.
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
    # Processors keep tensors on the device of the inputs, and the controller chooses the tokens.
    on_cpu = {k: v.cpu() if isinstance(v, torch.Tensor) and k.endswith(("_ids", "_mask")) else v for k, v in kwargs.items()}
    return model.generate(
        inputs.cpu() if inputs is not None else None,
        streamer=streamer,
        custom_generate=functools.partial(replay_generate, streamer=streamer),
        **on_cpu,
    )


__all__ = ["generate", "replay_generate"]
