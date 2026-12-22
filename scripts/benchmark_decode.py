#!/usr/bin/env python3
"""Benchmark KV-cached decoding of a HuggingFace causal LM on several densor placements."""

from __future__ import annotations

import importlib
import json
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import torch
import typer

import densor
from densor.cli_utils import run_typer_cli
from densor.logging_utils import configure_logging, get_logger

logger = get_logger("densor.benchmark_decode")

app = typer.Typer(
    name="benchmark-decode",
    help="Measure prefill time and cached time per token for each placement.",
    add_completion=False,
    rich_markup_mode=None,
    context_settings={"help_option_names": ["-h", "--help"]},
)

_NATIVE_CHILD_CODE = """
import json, sys, time, torch
from transformers import AutoModelForCausalLM
a = json.loads(sys.argv[1])
model = AutoModelForCausalLM.from_pretrained(a["model"], dtype=torch.bfloat16).to("cuda:0").eval()
start = torch.tensor([a["ids"]], device="cuda:0")
for _ in range(2):
    tokens, step_ms, past, ids = [], [], None, start
    with torch.no_grad():
        for _ in range(a["new_tokens"] + 1):
            t0 = time.perf_counter()
            out = model(input_ids=ids, past_key_values=past, use_cache=True)
            past = out.past_key_values
            ids = out.logits[:, -1, :].argmax(-1, keepdim=True)
            tokens.append(int(ids.item()))
            step_ms.append((time.perf_counter() - t0) * 1000.0)
print(json.dumps({"tokens": tokens, "step_ms": step_ms}))
"""


class DecodePlacement(StrEnum):
    """Selectable model placements."""

    NATIVE = "native"
    EVEN = "even"
    SINGLE = "single"
    PIPELINE = "pipeline"


@dataclass
class DecodeResult:
    """Timings and per-token transfer counts for one placement."""

    placement: DecodePlacement
    prefill_ms: float
    ms_per_token: float
    p90_ms_per_token: float
    tokens: list[int] = field(default_factory=list)
    payload_mb_per_token: float = 0.0
    rpcs_per_token: float = 0.0
    fallback_ops_per_token: float = 0.0


def build_device_map(placement: DecodePlacement, *, num_layers: int, num_workers: int) -> str | dict[str, str]:
    """Build the ``device_map`` for a densor placement of a Llama-style model.

    Args:
        placement: Placement to build.
        num_layers: Number of decoder layers.
        num_workers: Number of connected workers.

    Returns:
        ``device_map`` value for ``from_pretrained``.

    Raises:
        ValueError: If ``placement`` does not run on densor.
    """
    if placement == DecodePlacement.EVEN:
        return "densor:0"
    if placement == DecodePlacement.SINGLE:
        return {"": "densor:worker:0"}
    if placement != DecodePlacement.PIPELINE:
        raise ValueError(f"Placement {placement!r} has no densor device map")
    last = num_workers - 1
    device_map = {
        "model.embed_tokens": "densor:worker:0",
        "model.rotary_emb": "densor:worker:0",
        "model.norm": f"densor:worker:{last}",
        "lm_head": f"densor:worker:{last}",
    }
    for idx in range(num_layers):
        device_map[f"model.layers.{idx}"] = f"densor:worker:{idx * num_workers // num_layers}"
    return device_map


def greedy_decode(
    model: Callable[..., Any],
    input_ids: torch.Tensor,
    new_tokens: int,
    *,
    past: Any = None,
) -> tuple[list[int], list[float], Any]:
    """Run greedy cached decoding and time each forward pass.

    Reading the token back is part of each step, so asynchronous work is included.

    Args:
        model: Causal LM that accepts ``past_key_values`` and ``use_cache``.
        input_ids: Prompt token IDs with shape ``[1, length]``.
        new_tokens: Number of forward passes.
        past: Optional KV cache to continue from.

    Returns:
        Tuple of ``(tokens, step_ms, past)``. The first step is the prefill when ``past`` is ``None``.
    """
    tokens: list[int] = []
    step_ms: list[float] = []
    ids = input_ids
    with torch.no_grad():
        for _ in range(new_tokens):
            start = time.perf_counter()
            out = model(input_ids=ids, past_key_values=past, use_cache=True)
            past = out.past_key_values
            ids = out.logits[:, -1, :].argmax(-1, keepdim=True)
            tokens.append(int(ids.cpu().item()))
            step_ms.append((time.perf_counter() - start) * 1000.0)
    return tokens, step_ms, past


def summarize_steps(placement: DecodePlacement, tokens: list[int], step_ms: list[float]) -> DecodeResult:
    """Split step timings into prefill and per-token statistics.

    Args:
        placement: Measured placement.
        tokens: Generated token IDs.
        step_ms: Prefill time followed by at least one cached step time.

    Returns:
        Result without transfer counts.
    """
    decode = sorted(step_ms[1:])
    return DecodeResult(
        placement=placement,
        prefill_ms=round(step_ms[0], 2),
        ms_per_token=round(statistics.median(decode), 2),
        p90_ms_per_token=round(decode[min(len(decode) - 1, int(0.9 * len(decode)))], 2),
        tokens=tokens,
    )


def run_native(model_id: str, prompt_ids: list[int], new_tokens: int) -> DecodeResult:
    """Measure native ``cuda:0`` decoding in a subprocess that does not import densor.

    Args:
        model_id: HuggingFace model ID or local path.
        prompt_ids: Prompt token IDs.
        new_tokens: Number of cached decode steps.

    Returns:
        Native timings and tokens.
    """
    child_args = json.dumps({"model": model_id, "ids": prompt_ids, "new_tokens": new_tokens})
    raw = subprocess.check_output([sys.executable, "-c", _NATIVE_CHILD_CODE, child_args], text=True, timeout=600.0)
    data = json.loads(raw.strip().splitlines()[-1])
    return summarize_steps(DecodePlacement.NATIVE, data["tokens"], data["step_ms"])


def run_densor(placement: DecodePlacement, model_id: str, prompt_ids: list[int], new_tokens: int) -> DecodeResult:
    """Measure one densor placement on the connected cluster.

    The first pass warms up the workers. The second pass is timed. One more token runs
    under the profiler, so its overhead does not change the timings.

    Args:
        placement: Densor placement to measure.
        model_id: HuggingFace model ID or local path.
        prompt_ids: Prompt token IDs.
        new_tokens: Number of cached decode steps.

    Returns:
        Timings, tokens, and per-token transfer counts.
    """
    transformers = importlib.import_module("transformers")
    config = transformers.AutoConfig.from_pretrained(model_id)
    device_map = build_device_map(
        placement,
        num_layers=int(config.num_hidden_layers),
        num_workers=len(densor.cluster_info()),
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, device_map=device_map, dtype=torch.bfloat16
    ).eval()
    input_ids = torch.tensor([prompt_ids]).to("densor:0")
    greedy_decode(model, input_ids, 2)
    tokens, step_ms, past = greedy_decode(model, input_ids, new_tokens + 1)
    result = summarize_steps(placement, tokens, step_ms)

    next_ids = torch.tensor([[tokens[-1]]]).to("densor:0")
    with densor.profile(print_summary=False) as prof:
        greedy_decode(model, next_ids, 1, past=past)
    counts = prof.result.to_dict()
    result.payload_mb_per_token = round((counts["network_tx_bytes"] + counts["network_rx_bytes"]) / 1e6, 3)
    result.rpcs_per_token = float(counts["rpc_count"])
    result.fallback_ops_per_token = float(counts["fallback_ops"])
    return result


def find_token_mismatches(results: Sequence[DecodeResult]) -> list[DecodePlacement]:
    """Return placements whose tokens differ from the first result.

    Args:
        results: Results for the same prompt and token count.

    Returns:
        Placements with different tokens.
    """
    return [r.placement for r in results[1:] if r.tokens != results[0].tokens]


@app.command(help="Measure prefill time and cached time per token for each placement.")
def run_benchmark(
    model: Annotated[str, typer.Option("--model", help="HuggingFace model ID or local path.")] = "Qwen/Qwen2.5-0.5B",
    placement: Annotated[
        list[DecodePlacement] | None,
        typer.Option("--placement", help="Placement to measure. Repeat for several. Default: native and single."),
    ] = None,
    prompt: Annotated[str, typer.Option("--prompt", help="Prompt text.")] = "Hello, distributed GPU world!",
    prompt_tokens: Annotated[
        int, typer.Option("--prompt-tokens", min=0, help="Repeat the prompt to this token count (0 keeps it as is).")
    ] = 0,
    new_tokens: Annotated[int, typer.Option("--new-tokens", min=1, help="Cached decode steps to time.")] = 16,
    json_out: Annotated[Path | None, typer.Option("--json-out", help="Optional path to write JSON results.")] = None,
    json_stdout: Annotated[bool, typer.Option("--json", help="Emit JSON results to stdout.")] = False,
) -> None:
    """Run the selected placements and compare their tokens.

    Args:
        model: HuggingFace model ID or local path.
        placement: Placements to measure.
        prompt: Prompt text.
        prompt_tokens: Target prompt length in tokens, or ``0``.
        new_tokens: Number of cached decode steps.
        json_out: Optional JSON output path.
        json_stdout: Emit JSON instead of a table.

    Raises:
        Exit: With code 1 when placements generate different tokens.
    """
    configure_logging()
    tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(model)
    prompt_ids: list[int] = tokenizer(prompt)["input_ids"]
    if prompt_tokens > 0:
        prompt_ids = (prompt_ids * (prompt_tokens // len(prompt_ids) + 1))[:prompt_tokens]

    results: list[DecodeResult] = []
    for item in placement or [DecodePlacement.NATIVE, DecodePlacement.SINGLE]:
        if item == DecodePlacement.NATIVE:
            if not torch.cuda.is_available():
                logger.warning("Skipping native placement: no local CUDA GPU")
                continue
            results.append(run_native(model, prompt_ids, new_tokens))
            continue
        densor.enable_hf()
        results.append(run_densor(item, model, prompt_ids, new_tokens))

    mismatches = find_token_mismatches(results)
    report = {
        "model": model,
        "prompt_tokens": len(prompt_ids),
        "new_tokens": new_tokens,
        "tokens_match": not mismatches,
        "results": [asdict(r) for r in results],
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if json_stdout:
        typer.echo(json.dumps(report, indent=2))
    else:
        typer.echo(f"{'placement':<10}{'prefill ms':>12}{'ms/token':>10}{'p90':>10}{'payload MB/tok':>16}{'RPC/tok':>9}{'fallback':>10}")
        for r in results:
            typer.echo(
                f"{r.placement:<10}{r.prefill_ms:>12.1f}{r.ms_per_token:>10.1f}{r.p90_ms_per_token:>10.1f}"
                f"{r.payload_mb_per_token:>16.3f}{r.rpcs_per_token:>9.0f}{r.fallback_ops_per_token:>10.0f}"
            )
    if mismatches:
        logger.error("Tokens differ from %s for: %s", results[0].placement, ", ".join(mismatches))
        raise typer.Exit(code=1)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``scripts/benchmark_decode.py``.

    Args:
        argv: Optional sequence of CLI arguments. Uses ``sys.argv[1:]`` when ``None``.

    Returns:
        Process exit code (``0`` on success).
    """
    return run_typer_cli(app, argv=argv, prog_name="benchmark-decode")


if __name__ == "__main__":
    raise SystemExit(main())
