"""Facts about the key-value caches and the weights of ``transformers`` models."""

from __future__ import annotations

import copy
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch

from .runtime import RUNTIME

# A linear attention layer updates a state of fixed size in place.
_KNOWN_LAYERS: frozenset[str] = frozenset(
    {"DynamicLayer", "DynamicSlidingWindowLayer", "LinearAttentionLayer", "LinearAttentionAndFullAttentionLayer"}
)
# These layers hold only keys and values, and each update makes new tensors.
_PLAIN_LAYERS: frozenset[str] = frozenset({"DynamicLayer", "DynamicSlidingWindowLayer"})
# This layer holds no data. Its model layer has no attention, or it uses the keys of an earlier layer.
_EMPTY_LAYER: str = "DummyLayer"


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
    """Return the class names of the layers of a cache that hold data.

    *Example:* the last layers of Gemma 4 use the keys of earlier layers. The cache has a ``DummyLayer`` for each of them.

    Args:
        cache: Cache of the call. ``DynamicCache()`` creates its layers during the first model call.

    Returns:
        Class names, or an empty set for a cache without such layers.
    """
    names = {type(layer).__name__ for layer in getattr(cache, "layers", None) or ()} - {_EMPTY_LAYER}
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


def _can_go_back(cache: Any) -> bool:
    """Return whether the last tokens can be cut from a cache after its next steps.

    Args:
        cache: Cache with layers.

    Returns:
        ``False`` for other layers than plain ones, and for a sliding window that always drops old tokens.
    """
    layers = getattr(cache, "layers", None) or ()
    windows = (layer for layer in layers if type(layer).__name__ == "DynamicSlidingWindowLayer")
    return bool(layers) and _layer_names(cache) <= _PLAIN_LAYERS and all(hasattr(layer, "activate_past_recording") for layer in windows)


def _kept_tokens(cache: Any) -> list[int | None]:
    """Return the largest number of tokens that each layer of a cache keeps.

    Args:
        cache: Cache of the call.

    Returns:
        One number for each layer, or ``None`` for a layer without a window.
    """
    windows = [getattr(layer, "sliding_window", None) for layer in cache.layers]
    return [None if window is None else int(window) - 1 for window in windows]


def _text_config(config: Any) -> Any:
    """Return the part of a configuration that describes the text model.

    Args:
        config: Model configuration.

    Returns:
        Configuration of the text model, or the same object if there are no parts.
    """
    return config.get_text_config() if hasattr(config, "get_text_config") else config


def _rope_border(config: Any, length: int, max_length: int | None) -> int | None:
    """Find a sequence length at which the rotary embedding changes during the call.

    Args:
        config: Model configuration.
        length: Length of the prompt.
        max_length: Longest result with the prompt, or ``None`` if it is not known.

    Returns:
        Longest sequence with the first form of the embedding, or ``None`` if the form does not change.
    """
    text = _text_config(config)
    found = getattr(text, "rope_parameters", None) or getattr(text, "rope_scaling", None)
    if not isinstance(found, dict):
        return None
    for rope in (found, *(v for v in found.values() if isinstance(v, dict))):
        kind = str(rope.get("rope_type", rope.get("type", "")))
        if "dynamic" not in kind and kind != "longrope":
            continue
        limits = (rope.get("original_max_position_embeddings"), getattr(text, "max_position_embeddings", None))
        for limit in limits:
            # A dynamic embedding changes again with each longest text, and the modules keep the new form.
            # The model does not get the last token of the result.
            changes = limit is not None and (length <= limit or "dynamic" in kind)
            if changes and (max_length is None or max_length - 1 > limit):
                return int(limit)
    return None


__all__ = ["whole_batches"]
