#!/usr/bin/env python3
"""Compare real checkpoints on densor workers with plain PyTorch. See docs/design/checkpoint-compatibility.md."""

from __future__ import annotations

import contextlib
import gc
import importlib
import json
import math
import os
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import torch
import typer

import densor
from densor.cli_utils import run_typer_cli
from densor.enums import Backend
from densor.hf_placement import _collect_placement_blocks, apply_heterogeneous_dispatch
from densor.logging_utils import configure_logging, get_logger

logger = get_logger("densor.check_models")

app = typer.Typer(
    name="check-models",
    help="Compare real checkpoints on densor workers with plain PyTorch.",
    add_completion=False,
    rich_markup_mode=None,
    context_settings={"help_option_names": ["-h", "--help"]},
)

_NEW_TOKENS: int = 32
_LIMIT: float = 1e-4
_SPOKEN: str = "The quick brown fox jumps over the lazy dog, and then it sleeps under a tree."
_QUESTION: str = "What can you see in this picture? Answer in one sentence."
_SCENE: str = "A red fox sits in fresh snow, a photo in warm evening light."
_PROMPT: str = "Explain in three sentences why the sky is blue."


class Mode(StrEnum):
    """Place where a case runs."""

    REFERENCE = "reference"
    SECOND = "second"
    RTX = "rtx"
    MAC = "mac"
    SPLIT = "split"


class Task(StrEnum):
    """Kind of input and output of a case."""

    TEXT = "text"
    IMAGE_TEXT = "image-text"
    SPEECH = "speech"
    AUDIO_CHAT = "audio-chat"
    CLASSES = "classes"
    DETECTION = "detection"
    SEGMENTATION = "segmentation"
    DEPTH = "depth"
    MASK = "mask"
    IMAGE_TEXT_PAIR = "image-text-pair"
    FEATURES = "features"
    VIDEO = "video"
    EMBEDDING = "embedding"
    FILL_MASK = "fill-mask"
    TRANSLATION = "translation"
    FORECAST = "forecast"
    IMAGE_GENERATION = "image-generation"
    VIDEO_GENERATION = "video-generation"


@dataclass(frozen=True)
class Case:
    """A checkpoint with its task.

    Attributes:
        repo: Name on the Hugging Face Hub.
        task: Kind of input and output.
        auto: Class of ``transformers`` that loads the model.
        dtype: Type of the weights.
        large: Whether the model is too large for a run on the CPU.
        call: More arguments for the call of a pipeline.
        config: Changed values of the config. *Example:* fewer layers, if the plain program has too little memory.
    """

    repo: str
    task: Task
    auto: str
    dtype: torch.dtype = torch.float32
    large: bool = False
    call: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)


_16: torch.dtype = torch.bfloat16
CASES: dict[str, Case] = {
    "qwen3-14b": Case("Qwen/Qwen3-14B", Task.TEXT, "AutoModelForCausalLM", _16, True),
    "hy-mt3-7b": Case("tencent/Hy-MT3-7B", Task.TEXT, "AutoModelForCausalLM", _16, True),
    "gpt-oss-20b": Case("openai/gpt-oss-20b", Task.TEXT, "AutoModelForCausalLM", _16, True, config={"num_hidden_layers": 4, "experts_implementation": "grouped_mm"}),
    "qwen3.5-9b": Case("Qwen/Qwen3.5-9B", Task.IMAGE_TEXT, "AutoModelForImageTextToText", _16, True),
    "gemma-4-12b": Case("google/gemma-4-12B-it", Task.IMAGE_TEXT, "AutoModelForImageTextToText", _16, True),
    "gemma-4-e2b": Case("google/gemma-4-E2B-it", Task.IMAGE_TEXT, "AutoModelForImageTextToText", _16, True),
    "cohere-transcribe-2": Case("CohereLabs/cohere-transcribe-2.0", Task.SPEECH, "AutoModelForSpeechSeq2Seq", _16),
    "whisper-large-v3-turbo": Case("openai/whisper-large-v3-turbo", Task.SPEECH, "AutoModelForSpeechSeq2Seq"),
    "nemotron-asr": Case("nvidia/nemotron-3.5-asr-streaming-0.6b", Task.SPEECH, "Nemotron3_5AsrForRNNT"),
    "voxtral-mini-3b": Case("mistralai/Voxtral-Mini-3B-2507", Task.AUDIO_CHAT, "VoxtralForConditionalGeneration", _16, True),
    "rf-detr-nano": Case("Roboflow/rf-detr-nano", Task.DETECTION, "AutoModelForObjectDetection"),
    "rt-detr-r101": Case("PekingU/rtdetr_r101vd_coco_o365", Task.DETECTION, "AutoModelForObjectDetection"),
    "sam2.1-large": Case("facebook/sam2.1-hiera-large", Task.MASK, "Sam2Model"),
    "mask2former": Case("facebook/mask2former-swin-large-ade-semantic", Task.SEGMENTATION, "AutoModelForUniversalSegmentation"),
    "depth-anything-v2": Case("depth-anything/Depth-Anything-V2-Small-hf", Task.DEPTH, "AutoModelForDepthEstimation"),
    "siglip2": Case("google/siglip2-base-patch16-224", Task.IMAGE_TEXT_PAIR, "AutoModel"),
    "dinov2-large": Case("facebook/dinov2-large", Task.FEATURES, "AutoModel"),
    "vjepa2": Case("facebook/vjepa2-vitl-fpc64-256", Task.VIDEO, "AutoModel"),
    "resnet50": Case("timm/resnet50.a1_in1k", Task.CLASSES, "AutoModelForImageClassification"),
    "embeddinggemma-2": Case("google/embeddinggemma-2", Task.EMBEDDING, "AutoModel"),
    "modernbert": Case("answerdotai/ModernBERT-base", Task.FILL_MASK, "AutoModelForMaskedLM"),
    "t5-base": Case("google-t5/t5-base", Task.TRANSLATION, "AutoModelForSeq2SeqLM"),
    "timesfm-2.5": Case("google/timesfm-2.5-200m-transformers", Task.FORECAST, "TimesFm2_5ModelForPrediction"),
    "stable-diffusion-1.5": Case(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        Task.IMAGE_GENERATION,
        "DiffusionPipeline",
        torch.float16,
        call={"num_inference_steps": 20, "height": 512, "width": 512},
    ),
    "flux2-klein-4b": Case(
        "black-forest-labs/FLUX.2-klein-4B",
        Task.IMAGE_GENERATION,
        "DiffusionPipeline",
        _16,
        True,
        call={"num_inference_steps": 4, "height": 512, "width": 512},
    ),
    "qwen-image-2.1": Case(
        "Qwen/Qwen-Image-2.1",
        Task.IMAGE_GENERATION,
        "DiffusionPipeline",
        _16,
        True,
        call={"num_inference_steps": 10, "height": 512, "width": 512},
    ),
    "wan2.1-1.3b": Case(
        "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        Task.VIDEO_GENERATION,
        "DiffusionPipeline",
        _16,
        True,
        call={"num_inference_steps": 10, "height": 256, "width": 448, "num_frames": 17},
    ),
}


@dataclass
class Prepared:
    """Input of a case and the way to its final result.

    Attributes:
        inputs: Arguments of the model.
        finish: Makes the final result from the output of the model on the CPU.
        decode: Makes text from new tokens, or ``None`` if the model does not generate.
    """

    inputs: dict[str, Any]
    finish: Callable[[Any], Any] = field(default=lambda _output: None)
    decode: Callable[[torch.Tensor], str] | None = None


def _photo() -> Any:
    """Return a photo of a temple from scikit-learn.

    Returns:
        Image of Pillow.
    """
    image: Any = importlib.import_module("PIL.Image")
    return image.fromarray(importlib.import_module("sklearn.datasets").load_sample_image("china.jpg"))


def _speech(path: Path, rate: int) -> Any:
    """Read the spoken sentence.

    Args:
        path: Audio file.
        rate: Samples for each second.

    Returns:
        Array with one channel.
    """
    return importlib.import_module("librosa").load(path, sr=rate, mono=True)[0]


def _first_logits(output: Any) -> torch.Tensor:
    """Return the first tensor of an output that has the name of scores.

    Args:
        output: Output of a model.

    Returns:
        Scores.
    """
    return output.logits if getattr(output, "logits", None) is not None else output[0]


def prepare(case: Case, audio: Path) -> Prepared:
    """Make the real input of a case.

    Args:
        case: Checkpoint and task.
        audio: File with the spoken sentence.

    Returns:
        Input and functions for the final result.
    """
    tf: Any = importlib.import_module("transformers")
    task, repo = case.task, case.repo
    if task in (Task.TEXT, Task.EMBEDDING, Task.FILL_MASK, Task.TRANSLATION):
        tokenizer = tf.AutoTokenizer.from_pretrained(repo)
        if task == Task.TEXT:
            chat = [{"role": "user", "content": _PROMPT}]
            inputs = tokenizer.apply_chat_template(chat, add_generation_prompt=True, return_tensors="pt", return_dict=True)
            return Prepared(dict(inputs), lambda o: o.logits[0, -1].topk(5).indices.tolist(), lambda ids: tokenizer.decode(ids))
        if task == Task.TRANSLATION:
            inputs = dict(tokenizer("translate English to German: The house is wonderful and the garden is large.", return_tensors="pt"))
            return Prepared(inputs, decode=lambda ids: tokenizer.decode(ids))
        if task == Task.FILL_MASK:
            inputs = dict(tokenizer(f"The capital of France is {tokenizer.mask_token}.", return_tensors="pt"))
            at = int((inputs["input_ids"][0] == tokenizer.mask_token_id).nonzero()[0])
            return Prepared(inputs, lambda o: tokenizer.convert_ids_to_tokens(o.logits[0, at].topk(5).indices.tolist()))
        texts = ["A cat sleeps on the sofa.", "A kitten takes a nap on the couch.", "The stock market fell by two percent today."]
        return Prepared(dict(tokenizer(texts, padding=True, return_tensors="pt")), lambda o: _ranking(o, inputs=None))
    if task == Task.FORECAST:
        t = torch.arange(512, dtype=torch.float32)
        series = torch.sin(t / 12) * 10 + t / 50 + torch.sin(t / 3)
        return Prepared({"past_values": [series, series[100:] * 2]}, lambda o: o.mean_predictions[0, :4].round(decimals=1).tolist())
    if task in (Task.SPEECH, Task.AUDIO_CHAT):
        processor = tf.AutoProcessor.from_pretrained(repo)
        rate = processor.feature_extractor.sampling_rate
        if task == Task.AUDIO_CHAT:
            content = [{"type": "audio", "path": str(audio)}, {"type": "text", "text": "What does the speaker say?"}]
            inputs = processor.apply_chat_template([{"role": "user", "content": content}])
        elif hasattr(processor, "apply_transcription_request"):
            inputs = processor.apply_transcription_request(_speech(audio, rate), language="en")
        else:
            inputs = processor(_speech(audio, rate), sampling_rate=rate, return_tensors="pt")
        return Prepared(dict(inputs), decode=lambda ids: processor.batch_decode(ids[None], skip_special_tokens=True)[0])
    photo = _photo()
    if task == Task.IMAGE_TEXT:
        processor = tf.AutoProcessor.from_pretrained(repo)
        content = [{"type": "image", "image": photo}, {"type": "text", "text": _QUESTION}]
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        return Prepared(dict(inputs), lambda o: o.logits[0, -1].topk(5).indices.tolist(), lambda ids: processor.decode(ids))
    if task == Task.VIDEO:
        numpy: Any = importlib.import_module("numpy")
        frames = numpy.stack([numpy.asarray(photo)[:400, 8 * i : 8 * i + 400] for i in range(16)])
        return Prepared(dict(tf.AutoVideoProcessor.from_pretrained(repo)(frames, return_tensors="pt")))
    if task == Task.IMAGE_TEXT_PAIR:
        texts = ["a photo of a temple", "a photo of a dog", "a photo of a car", "a photo of a building in Asia"]
        inputs = tf.AutoProcessor.from_pretrained(repo)(text=texts, images=photo, padding="max_length", max_length=64, return_tensors="pt")
        return Prepared(dict(inputs), lambda o: o.logits_per_image[0].argsort(descending=True).tolist())
    if task == Task.MASK:
        processor = tf.AutoProcessor.from_pretrained(repo)
        inputs = processor(images=photo, input_points=[[[[320, 200]]]], input_labels=[[[1]]], return_tensors="pt")
        return Prepared(dict(inputs), lambda o: (o.pred_masks > 0).float().mean(dim=(-1, -2)).flatten().mul(1000).round().tolist())
    processor = tf.AutoImageProcessor.from_pretrained(repo)
    size = torch.tensor([photo.size[::-1]])

    def _objects(output: Any) -> list[Any]:
        """Return the labels as text, because a label must be equal, and the boxes in pixels."""
        found = processor.post_process_object_detection(output, target_sizes=size, threshold=0.4)[0]
        return sorted([str(int(label)), *(round(float(edge), 2) for edge in box)] for label, box in zip(found["labels"], found["boxes"], strict=True))

    finish: dict[Task, Callable[[Any], Any]] = {
        Task.CLASSES: lambda o: o.logits[0].topk(5).indices.tolist(),
        Task.DETECTION: _objects,
        Task.SEGMENTATION: lambda o: processor.post_process_semantic_segmentation(o, target_sizes=[(107, 160)])[0].flatten().bincount().tolist(),
        Task.DEPTH: lambda o: o.predicted_depth[0, ::200, ::200].round(decimals=1).tolist(),
        Task.FEATURES: lambda _output: None,
    }
    return Prepared(dict(processor(images=photo, return_tensors="pt")), finish[task])


def _ranking(output: Any, inputs: Any) -> list[int]:
    """Rank the other sentences by their distance to the first one.

    Args:
        output: Output of an embedding model.
        inputs: Not used.

    Returns:
        Indices, the nearest first.
    """
    found = output.pooler_output if getattr(output, "pooler_output", None) is not None else output[0].mean(dim=1)
    return torch.nn.functional.cosine_similarity(found[:1].float(), found.float()).argsort(descending=True).tolist()


_PLAIN_GPU: str = "cuda:0"
_PLAIN_GPU_BYTES: int = 10 * 2**30  # The plain run also needs room for the layers that visit the GPU.


def split_map(model: torch.nn.Module, first: str, second: str, part: float) -> dict[str, str]:
    """Give the first blocks of a model to one device, and the others to another one.

    Args:
        model: Model, which can be on the ``meta`` device.
        first: Name of the first device.
        second: Name of the second device.
        part: Part of the bytes for the first device.

    Returns:
        ``device_map``.
    """
    blocks = _collect_placement_blocks(model)
    limit, used, found = part * sum(size for _, size in blocks), 0, {}
    for name, size in blocks:
        found[name] = first if used + size / 2 < limit else second
        used += size
    return found


def _tensors(output: Any, name: str = "") -> dict[str, torch.Tensor]:
    """Collect the floating-point tensors of an output.

    Args:
        output: Output of a model.
        name: Name of this part.

    Returns:
        Tensors by name on the CPU.
    """
    if isinstance(output, torch.Tensor):
        return {name: output.detach().cpu()} if output.is_floating_point() else {}
    if isinstance(output, dict):
        parts = list(output.items())
    elif isinstance(output, list | tuple):
        parts = list(enumerate(output))
    else:
        return {}
    return {key: value for at, part in parts for key, value in _tensors(part, f"{name}.{at}".strip(".")).items()}


def _on_cpu(output: Any) -> Any:
    """Copy an output to the CPU and keep its class.

    Args:
        output: Output of a model.

    Returns:
        The same structure on the CPU.
    """
    if isinstance(output, torch.Tensor):
        return output.detach().cpu()
    if isinstance(output, dict):
        done = {key: _on_cpu(value) for key, value in output.items()}
        return type(output)(**done) if type(output) is not dict else done
    if isinstance(output, list | tuple) and type(output) in (list, tuple):
        return type(output)(_on_cpu(value) for value in output)
    return output


def _worker(name: str) -> int:
    """Return the index of a worker.

    Args:
        name: Name in ``DENSOR_WORKERS``.

    Returns:
        Index.
    """
    return next(i for i, info in enumerate(densor.cluster_info()) if info.get("name") == name)


def _load(case: Case, mode: Mode, part: float) -> tuple[Any, str]:
    """Load the model of a case.

    Args:
        case: Checkpoint and task.
        mode: Place for the model.
        part: Part of the bytes on the Mac in the ``split`` mode.

    Returns:
        Model and the device of its inputs.
    """
    tf: Any = importlib.import_module("transformers")
    loader = getattr(tf, case.auto)
    options: dict[str, Any] = {"dtype": case.dtype, **case.config}

    def _empty() -> torch.nn.Module:
        """Create the model without data, to read the sizes of its blocks."""
        config = tf.AutoConfig.from_pretrained(case.repo, **case.config)
        with torch.device("meta"):
            return loader.from_config(config) if hasattr(loader, "from_config") else loader(config)

    if mode == Mode.REFERENCE or (mode == Mode.SECOND and case.large):
        if mode == Mode.SECOND:
            options["attn_implementation"] = "eager"
        # A device map with the number 0 would mean densor, because densor is an accelerator of PyTorch too.
        options["device_map"] = {"": _PLAIN_GPU}
        if case.large:
            empty = _empty()
            size = sum(p.numel() for p in empty.parameters()) * case.dtype.itemsize
            options["device_map"] = split_map(empty, Backend.CPU, _PLAIN_GPU, max(0.0, 1 - _PLAIN_GPU_BYTES / size))
        return loader.from_pretrained(case.repo, **options).eval(), "cuda"
    if mode == Mode.SECOND:
        return loader.from_pretrained(case.repo, **options).eval(), Backend.CPU
    densor.enable_hf()
    if mode == Mode.SPLIT:
        mac, rtx = (f"densor:worker:{_worker(place)}" for place in (Mode.MAC, Mode.RTX))
        device_map: dict[str, str] = split_map(_empty(), mac, rtx, part)
    else:
        device_map = {"": f"densor:worker:{_worker(mode)}"}
    return loader.from_pretrained(case.repo, device_map=device_map, **options).eval(), "densor:0"


class _PromptReadyError(Exception):
    """Stops the first call of a pipeline when the text encoder is done."""


def _place(module: torch.nn.Module, mode: Mode, part: float) -> tuple[torch.nn.Module, str]:
    """Move a part of a pipeline to the place of a mode.

    Args:
        module: Part on the CPU.
        mode: Place for the part.
        part: Part of the bytes on the Mac in the ``split`` mode.

    Returns:
        Module and the device of its inputs.
    """
    if mode in (Mode.REFERENCE, Mode.SECOND):
        size = sum(p.numel() * p.element_size() for p in module.parameters())
        if size <= _PLAIN_GPU_BYTES:
            return module.to(_PLAIN_GPU), _PLAIN_GPU
        device_map = split_map(module, Backend.CPU, _PLAIN_GPU, 1 - _PLAIN_GPU_BYTES / size)
        return importlib.import_module("accelerate").dispatch_model(module, device_map, main_device=_PLAIN_GPU), _PLAIN_GPU
    if mode == Mode.SPLIT:
        mac, rtx = (f"densor:worker:{_worker(place)}" for place in (Mode.MAC, Mode.RTX))
        device_map = split_map(module, mac, rtx, part)
    else:
        device_map = {"": f"densor:worker:{_worker(mode)}"}
    return apply_heterogeneous_dispatch(module, device_map), "densor:0"


def generate_media(case: Case, mode: Mode, part: float, counts: Counter[str]) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Make an image or a video from a text.

    The text encoder runs first and leaves the memory. Then the image model and the decoder run. So the plain
    program needs no more memory than its largest part. All modes start from the same noise.

    Args:
        case: Checkpoint and arguments.
        mode: Place for the parts.
        part: Part of the bytes on the Mac in the ``split`` mode.
        counts: Counter of the fallbacks.

    Returns:
        Fields for the summary, and the tensors to compare.
    """
    diffusers: Any = importlib.import_module("diffusers")
    # Only the files on this machine count, so a missing file cannot start a download.
    folder = Path(importlib.import_module("huggingface_hub").hf_hub_download(case.repo, "model_index.json", local_files_only=True)).parent
    parts: dict[str, Any] = json.loads((folder / "model_index.json").read_text())
    if mode != Mode.REFERENCE and mode != Mode.SECOND:
        densor.enable_hf()

    def _component(name: str, empty: bool) -> torch.nn.Module:
        """Load a part on the CPU, or create it without data."""
        library, class_name = parts[name]
        loader = getattr(importlib.import_module(library), class_name)
        # The video decoder is not exact enough in 16 bits.
        dtype = torch.float32 if name == "vae" and case.task == Task.VIDEO_GENERATION else case.dtype
        options: dict[str, Any] = {"subfolder": name}
        if empty and library == "diffusers":
            with torch.device("meta"):
                return loader.from_config(loader.load_config(folder, subfolder=name)).to(dtype)
        if empty:
            with torch.device("meta"):
                return loader(loader.config_class.from_pretrained(folder, subfolder=name)).to(dtype)
        if any((folder / name).glob("*.fp16.safetensors")):
            options["variant"] = "fp16"
        options["dtype" if library == "transformers" else "torch_dtype"] = dtype
        return loader.from_pretrained(folder, **options).eval()

    models = [name for name in ("text_encoder", "transformer", "unet", "vae") if name in parts]
    main = "unet" if "unet" in parts else "transformer"
    pipe: Any = diffusers.DiffusionPipeline.from_pretrained(folder, **{name: None for name in (*models, "safety_checker") if name in parts})
    pipe = type(pipe)(**{**pipe.components, **{name: _component(name, True) for name in models}}, **_flags(parts))
    device = "densor:0" if mode not in (Mode.REFERENCE, Mode.SECOND) else _PLAIN_GPU
    pipe.__class__ = type("_Pipeline", (type(pipe),), {"_execution_device": property(lambda _self: torch.device(device))})
    pipe.set_progress_bar_config(disable=True)
    encode, prompts, times, first = pipe.encode_prompt, [], [], {}

    def _encode(*args: Any, **kwargs: Any) -> Any:
        """Remember the result of the text encoder."""
        prompts.append(encode(*args, **kwargs))
        return prompts[-1]

    def _stop(*_args: Any, **_kwargs: Any) -> None:
        """End the first call."""
        raise _PromptReadyError

    def _after(_module: torch.nn.Module, _args: Any, output: Any) -> None:
        """Keep the result of the first step, and note the time when the step is ready."""
        ready = _on_cpu(output)
        if not first:
            first.update(_tensors(ready, "step 1"))
        times.append(time.perf_counter())

    def _call() -> torch.Tensor:
        """Run the pipeline from fixed noise."""
        noise = torch.Generator(Backend.CPU).manual_seed(0)
        return pipe(prompt=_SCENE, generator=noise, output_type="pt", **case.call)[0]

    record: dict[str, Any] = {}
    start = time.perf_counter()
    pipe.text_encoder, _ = _place(_component("text_encoder", False), mode, part)
    record["encoder_load_s"] = round(time.perf_counter() - start, 1)
    pipe.encode_prompt = _encode
    stopper = getattr(pipe, main).register_forward_pre_hook(_stop)
    start = time.perf_counter()
    try:
        _call()
    except _PromptReadyError:
        record["encode_s"] = round(time.perf_counter() - start, 2)
    stopper.remove()
    encoder, pipe.text_encoder = pipe.text_encoder, _component("text_encoder", True)
    del encoder
    gc.collect()
    (torch.cuda if device == _PLAIN_GPU else densor).empty_cache()
    found = iter(list(prompts))
    pipe.encode_prompt = lambda *_args, **_kwargs: next(found)
    start = time.perf_counter()
    for name in (main, "vae"):
        setattr(pipe, name, _place(_component(name, False), mode, part)[0])
    record["load_s"] = round(time.perf_counter() - start, 1)
    getattr(pipe, main).register_forward_hook(_after)
    counts.clear()
    start = time.perf_counter()
    image = _on_cpu(_call()).float()
    end = time.perf_counter()
    steps = [round(b - a, 3) for a, b in zip([start, *times], times, strict=False)]
    record |= {"forward_s": steps, "decode_s": round(end - times[-1], 2), "generate_s": round(end - start, 2)}
    record |= {"fallbacks": dict(counts), "result": list(image.shape)}
    return record, {**{key: value.float() for key, value in first.items()}, "image": image}


def _flags(parts: dict[str, Any]) -> dict[str, Any]:
    """Return the plain values of a pipeline, such as ``is_distilled``.

    Args:
        parts: Content of ``model_index.json``.

    Returns:
        Arguments for the class of the pipeline.
    """
    return {key: value for key, value in parts.items() if not key.startswith("_") and not isinstance(value, list)}


def _count_fallbacks() -> Counter[str]:
    """Count the operations that run on the CPU of the controller from now on.

    Returns:
        Counter that changes with each fallback.
    """
    runtime: Any = type(densor.RUNTIME)
    original, found = runtime._cpu_fallback, Counter()

    def _counted(self: Any, op_name: str, *args: Any, **kwargs: Any) -> Any:
        """Count the operation and run it."""
        found[op_name] += 1
        return original(self, op_name, *args, **kwargs)

    runtime._cpu_fallback = _counted
    return found


@app.command("list")
def list_cases() -> None:
    """Show the cases."""
    for name, case in CASES.items():
        typer.echo(f"{name:24} {case.task:16} {case.repo}")


@app.command()
def run(
    name: Annotated[str, typer.Argument(help="Name of the case.")],
    mode: Annotated[Mode, typer.Argument(help="Place where the case runs.")],
    out: Annotated[Path, typer.Option(help="Directory for the results.")] = Path("model-checks"),
    audio: Annotated[Path, typer.Option(help="File with the spoken sentence.")] = Path("speech.wav"),
    part: Annotated[float, typer.Option(help="Part of the bytes on the Mac in the split mode.")] = 0.4,
) -> None:
    """Run one case in one mode, and write its tensors and a summary."""
    configure_logging()
    # The result of an earlier run must not hide that this one failed, also if the process is killed.
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.{mode}.pt").unlink(missing_ok=True)
    summary = out / f"{name}.{mode}.json"
    summary.write_text(json.dumps({"case": name, "mode": mode, "failed": "the process stopped"}))
    try:
        _run_case(name, mode, out, audio, part)
    except Exception as exc:
        reason = (str(exc).strip().splitlines() or [""])[0][:200]
        summary.write_text(json.dumps({"case": name, "mode": mode, "failed": f"{type(exc).__name__}: {reason}"}))
        raise


def _run_case(name: str, mode: Mode, out: Path, audio: Path, part: float) -> None:
    """Run one case in one mode, and write its result.

    Args:
        name: Name of the case.
        mode: Place where the case runs.
        out: Directory for the results.
        audio: File with the spoken sentence.
        part: Part of the bytes on the Mac in the split mode.
    """
    case = CASES[name]
    if case.task in (Task.IMAGE_GENERATION, Task.VIDEO_GENERATION):
        plain = mode in (Mode.REFERENCE, Mode.SECOND)
        attention: Any = importlib.import_module("torch.nn.attention")
        slow = attention.sdpa_kernel(attention.SDPBackend.MATH) if mode == Mode.SECOND else contextlib.nullcontext()
        with torch.inference_mode() if plain else torch.no_grad(), slow:
            made, tensors = generate_media(case, mode, part, _count_fallbacks())
        _write(out, name, mode, {"case": name, "mode": mode, **made}, tensors)
        return
    ready = prepare(case, audio)
    start = time.perf_counter()
    model, device = _load(case, mode, part)
    record: dict[str, Any] = {"case": name, "mode": mode, "load_s": round(time.perf_counter() - start, 1)}
    counts = _count_fallbacks()

    def _move(value: Any) -> Any:
        """Copy an input to the device of the model."""
        if isinstance(value, list):
            return [_move(item) for item in value]
        if not isinstance(value, torch.Tensor):
            return value
        return value.to(device, case.dtype) if value.is_floating_point() and case.task != Task.FORECAST else value.to(device)

    inputs = {key: _move(value) for key, value in ready.inputs.items()}
    generates = ready.decode is not None
    with torch.inference_mode() if mode in (Mode.REFERENCE, Mode.SECOND) else torch.no_grad():
        given = dict(inputs)
        if case.task in (Task.SPEECH, Task.TRANSLATION):
            first = getattr(model.config, "blank_token_id", None) or getattr(model.config, "decoder_start_token_id", None) or 0
            given.setdefault("decoder_input_ids", torch.full((1, 1), first, device=device))
        times: list[float] = []
        output: Any = None
        for _ in range(3):
            counts.clear()
            start = time.perf_counter()
            output = _on_cpu(model(**given))
            times.append(round(time.perf_counter() - start, 3))
        record |= {"forward_s": times, "fallbacks": dict(counts), "result": ready.finish(output)}
        tensors = {key: value.float() for key, value in _tensors(output).items() if "cache" not in key and "past" not in key}
        if generates:
            call = model.generate if mode in (Mode.REFERENCE, Mode.SECOND) else lambda **k: densor.generate(model, **k)
            for _ in range(2):
                counts.clear()
                start = time.perf_counter()
                limit = {} if "RNNT" in case.auto else {"max_new_tokens": _NEW_TOKENS, "do_sample": False}
                ids = call(**inputs, **limit)
                record["generate_s"] = round(time.perf_counter() - start, 2)
            ids = getattr(ids, "sequences", ids)[0].cpu()
            # An encoder-decoder model returns only the text of the decoder.
            skip = 0 if case.task in (Task.SPEECH, Task.TRANSLATION) else inputs["input_ids"].shape[1]
            assert ready.decode is not None
            record |= {"tokens": ids[skip:].tolist(), "text": ready.decode(ids[skip:]), "generate_fallbacks": dict(counts)}
    _write(out, name, mode, record, tensors)


def _write(out: Path, name: str, mode: Mode, record: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    """Write the result of one run.

    Args:
        out: Directory for the results.
        name: Name of the case.
        mode: Place where the case ran.
        record: Summary.
        tensors: Tensors to compare.

    Raises:
        RuntimeError: If a plain run used densor.
    """
    if mode in (Mode.REFERENCE, Mode.SECOND) and densor.RUNTIME._storages:
        raise RuntimeError("A plain run used densor, so its result is not a reference")
    torch.save(tensors, out / f"{name}.{mode}.pt")
    (out / f"{name}.{mode}.json").write_text(json.dumps(record))
    typer.echo(json.dumps(record))
    sys.stdout.flush()


def errors_of(found: dict[str, torch.Tensor], wanted: dict[str, torch.Tensor]) -> dict[str, float]:
    """Return the relative error of each tensor.

    The error of a tensor is the length of the difference, divided by the length of the reference. The largest
    single difference is no good measure: in 16 bits, one unusual value can differ by half in two correct programs.

    Args:
        found: Tensors of a mode.
        wanted: Tensors of the reference.

    Returns:
        Error of each name. It is infinite if a tensor is missing, or if the shapes or the infinite values differ.
    """
    errors = dict.fromkeys(found.keys() ^ wanted.keys(), math.inf)
    for name in found.keys() & wanted.keys():
        have, want = found[name], wanted[name]
        ok = want.isfinite()
        same = have.shape == want.shape and torch.equal(have.isfinite(), ok)
        if not same or not torch.equal(have[~ok].nan_to_num(nan=0.0), want[~ok].nan_to_num(nan=0.0)):
            errors[name] = math.inf
            continue
        length = float(want[ok].double().norm())
        errors[name] = float((have[ok].double() - want[ok].double()).norm()) / (length or 1.0)
    return errors


def too_large(errors: dict[str, float], noise: dict[str, float]) -> list[str]:
    """Return the tensors with a larger error than two correct programs have.

    Each tensor has its own limit, so that a side output with much noise cannot hide an error of the main output.

    Args:
        errors: Error of each tensor of a mode.
        noise: Error of each tensor of the second plain run.

    Returns:
        Names, the largest error first.
    """
    limits = {name: max(2 * noise.get(name, 0.0), _LIMIT) if math.isfinite(noise.get(name, 0.0)) else _LIMIT for name in errors}
    return sorted((name for name, error in errors.items() if not error <= limits[name]), key=lambda name: -errors[name])


def difference(found: Any, wanted: Any, task: Task) -> str:
    """Describe how a final result differs from the reference.

    Args:
        found: Result of a mode.
        wanted: Result of the reference.
        task: Kind of the case. The edges of a box can differ by one pixel.

    Returns:
        Empty text if the results are equal.
    """
    if isinstance(found, list) and isinstance(wanted, list) and len(found) == len(wanted):
        return next((text for a, b in zip(found, wanted, strict=True) if (text := difference(a, b, task))), "")
    if task in (Task.DETECTION, Task.SEGMENTATION, Task.DEPTH) and isinstance(found, int | float) and isinstance(wanted, int | float):
        room = {Task.DETECTION: 1.0, Task.SEGMENTATION: 0.002 * max(abs(wanted), 500), Task.DEPTH: 0.11}[task]
        return "" if abs(found - wanted) < room else f"{found} in place of {wanted}"
    return "" if found == wanted else f"{found} in place of {wanted}"


def _seconds(record: dict[str, Any] | None) -> str:
    """Return the time of the last forward pass, and of the generation if there is one.

    Args:
        record: Summary of a run, or ``None``.

    Returns:
        Text for the table.
    """
    if record is None or "failed" in record:
        return "-" if record is None else "failed"
    last = f"{record['forward_s'][-1]:.3g} s"
    return f"{last} / {record['generate_s']:.3g} s" if "generate_s" in record else last


@app.command()
def report(out: Annotated[Path, typer.Option(help="Directory with the results.")] = Path("model-checks")) -> None:
    """Compare all results with the reference and write two tables."""
    configure_logging()
    exact = ["| Checkpoint | Task | Noise | rtx | mac | split | Final result | CPU fallbacks |", "|---|---|---|---|---|---|---|---|"]
    times = ["| Checkpoint | plain CUDA | rtx | mac | split |", "|---|---|---|---|---|"]
    for name, case in CASES.items():
        records = {mode: json.loads(path.read_text()) for mode in Mode if (path := out / f"{name}.{mode}.json").exists()}
        layers = case.config.get("num_hidden_layers")
        label = f"`{case.repo}`{f' (only {layers} layers)' if layers else ''}"
        failed = {mode: str(record["failed"]) for mode, record in records.items() if "failed" in record}
        if Mode.REFERENCE not in records or Mode.REFERENCE in failed:
            exact.append(f"| {label} | {case.task} | - | - | - | - | {failed.get(Mode.REFERENCE, 'no reference')} | - |")
            continue
        wanted = torch.load(out / f"{name}.{Mode.REFERENCE}.pt")
        errors = {m: errors_of(torch.load(out / f"{name}.{m}.pt"), wanted) for m in records if m != Mode.REFERENCE and m not in failed}
        noise = errors.get(Mode.SECOND, {})
        shown_noise = f"{max(noise.values(), default=0.0):.1e}" if Mode.SECOND in errors else "-"
        first = records[Mode.REFERENCE]
        cells: list[str] = []
        notes = [f"{mode}: {reason}" for mode, reason in failed.items()]
        for mode in (Mode.SECOND, Mode.RTX, Mode.MAC, Mode.SPLIT):
            if mode not in errors:
                cells += [] if mode == Mode.SECOND else ["FAILED" if mode in failed else "-"]
                continue
            if mode != Mode.SECOND:
                high = too_large(errors[mode], noise)
                cells.append(f"{max(errors[mode].values(), default=0.0):.1e}{' HIGH' if high else ''}")
                notes += [f"{mode}: error of `{high[0]}` is {errors[mode][high[0]]:.1e}"] if high else []
            if text := difference(records[mode].get("result"), first.get("result"), case.task):
                notes.append(f"{mode}: {text}")
            have, want = records[mode].get("tokens", []), first.get("tokens", [])
            if have != want:
                same = next((at for at, (a, b) in enumerate(zip(have, want, strict=False)) if a != b), min(len(have), len(want)))
                notes.append(f"{mode}: another token at {same}")
        if not errors.keys() & {Mode.RTX, Mode.MAC, Mode.SPLIT} and not notes:
            notes.append("not run")
        used = Counter[str]()
        for mode in (Mode.RTX, Mode.MAC, Mode.SPLIT):
            used |= Counter(records.get(mode, {}).get("fallbacks", {})) | Counter(records.get(mode, {}).get("generate_fallbacks", {}))
        shown = ", ".join(f"{op.removeprefix('aten::')} {n}" for op, n in used.most_common(4)) or "none"
        exact.append(f"| {label} | {case.task} | {shown_noise} | {' | '.join(cells)} | {'; '.join(notes) or 'equal'} | {shown} |")
        shown_times = " | ".join(_seconds(records.get(mode)) for mode in (Mode.REFERENCE, Mode.RTX, Mode.MAC, Mode.SPLIT))
        times.append(f"| {label} | {shown_times} |")
    typer.echo("\n".join([*exact, "", *times]))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.exit(run_typer_cli(app, argv=None, prog_name="check-models"))
