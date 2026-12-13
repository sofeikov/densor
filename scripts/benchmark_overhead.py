#!/usr/bin/env python3
"""Benchmark transport, dispatch, Transformer, and Tier-0/Tier-1 DMA overhead in densor."""

from __future__ import annotations

import gc
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import typer

import densor
from densor.cli_utils import run_typer_cli
from densor.client import WorkerClient
from densor.enums import Backend, RpcCommand, StrictMode
from densor.logging_utils import configure_logging, get_logger
from densor.protocol import pack_tensor, unpack_tensor
from densor.runtime import discover_endpoints
from densor.worker import DensorWorker, _serve_client

logger = get_logger("densor.benchmark_overhead")

app = typer.Typer(
    name="benchmark-overhead",
    help="Measure transport, dispatch/BATCH, Transformer, and Tier-0/Tier-1 DMA overhead.",
    add_completion=False,
    rich_markup_mode=None,
    context_settings={"help_option_names": ["-h", "--help"]},
)


class BenchmarkSuite(StrEnum):
    """Selectable overhead benchmark suites."""

    ALL = "all"
    TRANSPORT = "transport"
    CHAIN = "chain"
    TRANSFORMER = "transformer"
    DMA = "dma"


@dataclass(frozen=True)
class _TransformerCase:
    """Configuration for a Transformer benchmark workload."""

    name: str
    n_layers: int
    dim: int
    n_heads: int
    mlp_dim: int
    vocab_size: int
    batch_size: int
    seq_len: int
    iters: int


class _RMSNorm(nn.Module):
    """Minimal RMSNorm module using native ``F.rms_norm``."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        """Initialize learnable RMSNorm scale weights.

        Args:
            dim: Hidden dimension size.
            eps: Numerical stability epsilon.
        """
        super().__init__()
        self.weight: nn.Parameter = nn.Parameter(torch.ones(dim))
        self.eps: float = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize the trailing dimension by its root mean square.

        Args:
            x: Input activation tensor ``[..., dim]``.

        Returns:
            Normalized activation tensor of matching shape.
        """
        return F.rms_norm(x, (int(x.shape[-1]),), self.weight, self.eps)


class _DecoderBlock(nn.Module):
    """Pre-norm causal self-attention + SwiGLU MLP block exercising native LLM ops."""

    def __init__(self, dim: int, n_heads: int, mlp_dim: int) -> None:
        """Initialize attention and SwiGLU linear layers.

        Args:
            dim: Hidden dimension size.
            n_heads: Number of attention heads.
            mlp_dim: SwiGLU intermediate dimension.
        """
        super().__init__()
        self.n_heads: int = n_heads
        self.head_dim: int = dim // n_heads
        self.norm1: _RMSNorm = _RMSNorm(dim)
        self.qkv: nn.Linear = nn.Linear(dim, 3 * dim, bias=False)
        self.proj: nn.Linear = nn.Linear(dim, dim, bias=False)
        self.norm2: _RMSNorm = _RMSNorm(dim)
        self.w_gate: nn.Linear = nn.Linear(dim, mlp_dim, bias=False)
        self.w_up: nn.Linear = nn.Linear(dim, mlp_dim, bias=False)
        self.w_down: nn.Linear = nn.Linear(mlp_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute causal self-attention and SwiGLU MLP residual blocks.

        Args:
            x: Input tensor ``[B, T, D]``.

        Returns:
            Output tensor ``[B, T, D]``.
        """
        bsz, seq_len, hidden = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, hidden)
        x = x + self.proj(attn)
        h2 = self.norm2(x)
        return x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))


class _MiniTransformer(nn.Module):
    """Compact multi-layer Transformer model for native-vs-densor step benchmarks."""

    def __init__(self, vocab_size: int, dim: int, n_layers: int, n_heads: int, mlp_dim: int) -> None:
        """Initialize embedding, decoder stack, final RMSNorm, and LM head.

        Args:
            vocab_size: Vocabulary size.
            dim: Model hidden dimension.
            n_layers: Number of decoder layers.
            n_heads: Attention head count per layer.
            mlp_dim: SwiGLU intermediate dimension.
        """
        super().__init__()
        self.emb: nn.Embedding = nn.Embedding(vocab_size, dim)
        self.layers: nn.ModuleList = nn.ModuleList([_DecoderBlock(dim, n_heads, mlp_dim) for _ in range(n_layers)])
        self.norm_f: _RMSNorm = _RMSNorm(dim)
        self.head: nn.Linear = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Compute causal language-model logits for token IDs ``idx``.

        Args:
            idx: Integer token indices ``[B, T]``.

        Returns:
            Logits tensor ``[B, T, vocab_size]``.
        """
        h = self.emb(idx)
        for layer in self.layers:
            h = layer(h)
        return self.head(self.norm_f(h))


def _sync_device(device_str: str) -> None:
    """Synchronize the given local or densor execution device.

    Args:
        device_str: Target device string (for example ``"cuda:0"``, ``"mps:0"``, or ``"densor:0"``).
    """
    if device_str.startswith(Backend.CUDA):
        torch.cuda.synchronize()
    elif device_str.startswith(Backend.MPS):
        torch.mps.synchronize()
    elif device_str.startswith("densor"):
        densor.synchronize()


def _percentile(values: list[float], pct: float) -> float:
    """Compute a linear-interpolated percentile on sorted or unsorted values.

    Args:
        values: Non-empty sequence of numeric samples.
        pct: Percentile in ``[0.0, 100.0]``.

    Returns:
        Interpolated percentile value.
    """
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _pick_local_gpu_device() -> str | None:
    """Return the primary local hardware accelerator string, if any.

    Returns:
        ``"cuda:0"``, ``"mps:0"``, or ``None`` if only CPU is available.
    """
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps:0"
    return None


def _pick_local_endpoint(endpoints: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the local loopback endpoint matching this host's GPU when present.

    Args:
        endpoints: Discovered cluster endpoint dictionaries.

    Returns:
        Single endpoint dictionary suitable for 1-worker local comparison.
    """
    if torch.cuda.is_available():
        for ep in endpoints:
            if "cuda" in str(ep.get("name", "")).lower():
                return ep
    if torch.backends.mps.is_available():
        for ep in endpoints:
            if "mps" in str(ep.get("name", "")).lower():
                return ep
    for ep in endpoints:
        if str(ep.get("host", "")) in ("127.0.0.1", "localhost", "::1"):
            return ep
    return endpoints[0]


def benchmark_transport(endpoints: list[dict[str, Any]], ping_iters: int = 50) -> list[dict[str, Any]]:
    """Measure per-worker TCP ``PING`` RTT and bulk ``PUT``/``GET`` payload bandwidth.

    Args:
        endpoints: List of cluster worker endpoint dicts.
        ping_iters: Number of ``PING`` RPC round trips per worker.

    Returns:
        List of per-worker transport measurement dictionaries.
    """
    results: list[dict[str, Any]] = []
    payload_sizes_mb = (1, 16, 64)

    for ep in endpoints:
        name = str(ep["name"])
        host = str(ep["host"])
        port = int(ep["port"])
        client = WorkerClient(name=name, host=host, port=port)
        try:
            info = client.info()
            # Warmup pings
            for _ in range(5):
                client.call({"cmd": RpcCommand.PING})

            rtts_ms: list[float] = []
            for _ in range(ping_iters):
                t0 = time.perf_counter()
                client.call({"cmd": RpcCommand.PING})
                rtts_ms.append((time.perf_counter() - t0) * 1000.0)

            transfers: list[dict[str, Any]] = []
            for size_mb in payload_sizes_mb:
                numel = (size_mb * 1024 * 1024) // 4
                src = torch.empty((numel,), dtype=torch.float32)
                src.fill_(1.25)
                raw = pack_tensor(src)
                nbytes = len(raw)
                shard_id = 900_000_000 + size_mb

                t_put0 = time.perf_counter()
                client.call(
                    {
                        "cmd": RpcCommand.PUT,
                        "shard_id": shard_id,
                        "storage_id": shard_id,
                        "shape": [numel],
                        "dtype": "float32",
                    },
                    payload=raw,
                )
                client.call({"cmd": RpcCommand.SYNC})
                put_s = time.perf_counter() - t_put0

                t_get0 = time.perf_counter()
                _, got_raw = client.call({"cmd": RpcCommand.GET, "shard_id": shard_id})
                _ = unpack_tensor(got_raw, [numel], "float32")
                get_s = time.perf_counter() - t_get0

                client.call({"cmd": RpcCommand.FREE, "shard_ids": [shard_id], "empty_cache": True})

                transfers.append(
                    {
                        "size_mib": size_mb,
                        "nbytes": nbytes,
                        "put_ms": round(put_s * 1000.0, 2),
                        "put_mb_s": round((nbytes / (1024.0 * 1024.0)) / max(put_s, 1e-9), 2),
                        "get_ms": round(get_s * 1000.0, 2),
                        "get_mb_s": round((nbytes / (1024.0 * 1024.0)) / max(get_s, 1e-9), 2),
                    }
                )

            results.append(
                {
                    "worker": name,
                    "host": host,
                    "port": port,
                    "backend": str(info.get("backend", "unknown")),
                    "device_name": str(info.get("device_name", "unknown")),
                    "ping_iters": ping_iters,
                    "rtt_median_ms": round(statistics.median(rtts_ms), 3),
                    "rtt_mean_ms": round(statistics.mean(rtts_ms), 3),
                    "rtt_p95_ms": round(_percentile(rtts_ms, 95.0), 3),
                    "rtt_p99_ms": round(_percentile(rtts_ms, 99.0), 3),
                    "transfers": transfers,
                }
            )
        finally:
            client.close()

    return results


def _run_op_chain_once(device_str: str, steps: int) -> float:
    """Execute a ``steps``-long static elementwise chain and return elapsed milliseconds.

    Args:
        device_str: Execution device (``"cuda:0"``, ``"mps:0"``, or ``"densor:0"``).
        steps: Number of elementwise iterations in the chain.

    Returns:
        Synchronized wall-clock duration in milliseconds.
    """
    dev = torch.device(device_str)
    x = torch.ones((64, 64), dtype=torch.float32, device=dev)
    _sync_device(device_str)
    t0 = time.perf_counter()
    y = x
    for _ in range(steps):
        y = (y * 1.0001 + 0.0001).relu()
    _ = float(y.sum().item())
    _sync_device(device_str)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    del x, y
    gc.collect()
    if device_str.startswith("densor"):
        densor.synchronize()
    return elapsed_ms


def benchmark_op_chain(endpoints: list[dict[str, Any]], steps: int = 500) -> dict[str, Any]:
    """Compare a 500-op elementwise chain across native GPU and sync/async ``densor:0``.

    Args:
        endpoints: Full cluster endpoint dictionaries.
        steps: Number of chained elementwise iterations.

    Returns:
        Dictionary of latency and speedup measurements per configuration.
    """
    rows: list[dict[str, Any]] = []
    local_gpu = _pick_local_gpu_device()
    if local_gpu is not None:
        _ = _run_op_chain_once(local_gpu, 32)
        samples = [_run_op_chain_once(local_gpu, steps) for _ in range(3)]
        med_ms = round(statistics.median(samples), 2)
        rows.append(
            {
                "mode": f"native ({local_gpu})",
                "async_dispatch": None,
                "workers": 1,
                "median_ms": med_ms,
                "ops_per_sec": round((steps * 3) / (med_ms / 1000.0), 1),
                "rpc_count": 0,
            }
        )

    local_ep = _pick_local_endpoint(endpoints)
    configs: list[tuple[str, list[dict[str, Any]], str]] = [
        ("densor 1-worker (sync)", [local_ep], "0"),
        ("densor 1-worker (async BATCH)", [local_ep], "1"),
    ]
    if len(endpoints) > 1:
        configs.extend(
            [
                (f"densor {len(endpoints)}-worker (sync)", endpoints, "0"),
                (f"densor {len(endpoints)}-worker (async BATCH)", endpoints, "1"),
            ]
        )

    prev_async = os.environ.get("DENSOR_ASYNC")
    try:
        for label, eps, async_flag in configs:
            os.environ["DENSOR_ASYNC"] = async_flag
            densor.connect(eps)
            _ = _run_op_chain_once("densor:0", 20)
            samples_ms: list[float] = []
            rpc_count = 0
            for i in range(3):
                with densor.profile(print_summary=False) as prof:
                    ms = _run_op_chain_once("densor:0", steps)
                samples_ms.append(ms)
                if i == 0:
                    rpc_count = prof.result.rpc_count
            med_ms = round(statistics.median(samples_ms), 2)
            rows.append(
                {
                    "mode": label,
                    "async_dispatch": async_flag == "1",
                    "workers": len(eps),
                    "median_ms": med_ms,
                    "ops_per_sec": round((steps * 3) / (med_ms / 1000.0), 1),
                    "rpc_count": rpc_count,
                }
            )
    finally:
        if prev_async is None:
            os.environ.pop("DENSOR_ASYNC", None)
        else:
            os.environ["DENSOR_ASYNC"] = prev_async
        densor.connect(endpoints)

    native_ms = rows[0]["median_ms"] if rows and rows[0]["mode"].startswith("native") else None
    for row in rows:
        row["vs_native_x"] = round(row["median_ms"] / native_ms, 2) if native_ms else None
        row["added_ms_vs_native"] = round(row["median_ms"] - native_ms, 2) if native_ms else None
    return {"steps": steps, "ops_in_loop": steps * 3, "results": rows}


def _run_transformer_step(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    idx: torch.Tensor,
    targets: torch.Tensor,
    vocab_size: int,
    device_str: str,
) -> float:
    """Execute one forward, backward, and AdamW optimizer step.

    Args:
        model: Target Transformer module.
        opt: Optimizer bound to ``model`` parameters.
        idx: Input token indices ``[B, T]``.
        targets: Target token indices ``[B, T]``.
        vocab_size: Vocabulary size for cross-entropy flattening.
        device_str: Target execution device string.

    Returns:
        Scalar training loss value.
    """
    opt.zero_grad(set_to_none=True)
    logits = model(idx)
    loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
    loss.backward()
    opt.step()
    _sync_device(device_str)
    return float(loss.detach().item())


def _bench_transformer_target(
    *,
    label: str,
    device_str: str,
    n_layers: int,
    dim: int,
    n_heads: int,
    mlp_dim: int,
    vocab_size: int,
    batch_size: int,
    seq_len: int,
    iters: int,
) -> dict[str, Any]:
    """Run forward + backward + ``AdamW.step()`` benchmarks on a target device.

    Args:
        label: Human-readable row label.
        device_str: Target execution device string.
        n_layers: Number of decoder layers.
        dim: Hidden dimension.
        n_heads: Number of attention heads.
        mlp_dim: SwiGLU intermediate dimension.
        vocab_size: Vocabulary size.
        batch_size: Microbatch size.
        seq_len: Sequence length.
        iters: Number of timed iterations after warmup.

    Returns:
        Dictionary of step timings and profiler telemetry.
    """
    torch.manual_seed(7)
    dev = torch.device(device_str)
    model = _MiniTransformer(vocab_size, dim, n_layers, n_heads, mlp_dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    idx = torch.randint(0, vocab_size, (batch_size, seq_len), device=dev)
    targets = torch.randint(0, vocab_size, (batch_size, seq_len), device=dev)
    _sync_device(device_str)

    # Warmup
    for _ in range(2):
        _ = _run_transformer_step(model, opt, idx, targets, vocab_size, device_str)

    step_times_ms: list[float] = []
    prof_snapshot: dict[str, Any] | None = None
    for i in range(iters):
        if device_str.startswith("densor"):
            with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
                t0 = time.perf_counter()
                _ = _run_transformer_step(model, opt, idx, targets, vocab_size, device_str)
                step_times_ms.append((time.perf_counter() - t0) * 1000.0)
            if i == 0:
                prof_snapshot = prof.result.to_dict()
        else:
            t0 = time.perf_counter()
            _ = _run_transformer_step(model, opt, idx, targets, vocab_size, device_str)
            step_times_ms.append((time.perf_counter() - t0) * 1000.0)

    del model, opt, idx, targets
    gc.collect()
    if device_str.startswith("densor"):
        densor.synchronize()

    return {
        "mode": label,
        "n_layers": n_layers,
        "dim": dim,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "median_step_ms": round(statistics.median(step_times_ms), 2),
        "mean_step_ms": round(statistics.mean(step_times_ms), 2),
        "profile": prof_snapshot,
    }


def _bench_native_transformer_subprocess(
    *,
    label: str,
    device_str: str,
    n_layers: int,
    dim: int,
    n_heads: int,
    mlp_dim: int,
    vocab_size: int,
    batch_size: int,
    seq_len: int,
    iters: int,
) -> dict[str, Any]:
    """Run the native ``cuda:0`` / ``mps:0`` Transformer baseline in an isolated subprocess.

    PyTorch hits an internal autograd assertion (``opt_ready_stream && opt_parent_stream``)
    when multi-branch ``cuda:0`` / ``mps:0`` backward runs in a process that has already
    registered a ``PrivateUse1`` guard via ``import densor``. Spawning a fresh Python
    subprocess without importing ``densor`` yields clean uncontaminated native timings.

    Args:
        label: Human-readable row label.
        device_str: Native accelerator string (``"cuda:0"`` or ``"mps:0"``).
        n_layers: Number of decoder layers.
        dim: Hidden dimension.
        n_heads: Number of attention heads.
        mlp_dim: SwiGLU intermediate dimension.
        vocab_size: Vocabulary size.
        batch_size: Microbatch size.
        seq_len: Sequence length.
        iters: Number of timed iterations after warmup.

    Returns:
        Dictionary of native Transformer step timings.
    """
    sync_call = "torch.cuda.synchronize()" if device_str.startswith(Backend.CUDA) else "torch.mps.synchronize()"
    script = f"""
import json, statistics, time, torch, torch.nn as nn, torch.nn.functional as F
class _RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
    def forward(self, x):
        return F.rms_norm(x, (int(x.shape[-1]),), self.weight, 1e-6)
class _Block(nn.Module):
    def __init__(self, d, h, m):
        super().__init__()
        self.h, self.hd = h, d // h
        self.norm1, self.norm2 = _RMSNorm(d), _RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.w_gate = nn.Linear(d, m, bias=False)
        self.w_up = nn.Linear(d, m, bias=False)
        self.w_down = nn.Linear(m, d, bias=False)
    def forward(self, x):
        b, s, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, s, 3, self.h, self.hd).unbind(dim=2)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        x = x + self.proj(a.transpose(1, 2).contiguous().view(b, s, d))
        h2 = self.norm2(x)
        return x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
class _Model(nn.Module):
    def __init__(self, v, d, l, h, m):
        super().__init__()
        self.emb = nn.Embedding(v, d)
        self.layers = nn.ModuleList([_Block(d, h, m) for _ in range(l)])
        self.norm_f = _RMSNorm(d)
        self.head = nn.Linear(d, v, bias=False)
    def forward(self, idx):
        h = self.emb(idx)
        for layer in self.layers:
            h = layer(h)
        return self.head(self.norm_f(h))
torch.manual_seed(7)
dev = torch.device({device_str!r})
model = _Model({vocab_size}, {dim}, {n_layers}, {n_heads}, {mlp_dim}).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
idx = torch.randint(0, {vocab_size}, ({batch_size}, {seq_len}), device=dev)
targets = torch.randint(0, {vocab_size}, ({batch_size}, {seq_len}), device=dev)
{sync_call}
for _ in range(2):
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(idx).view(-1, {vocab_size}), targets.view(-1))
    loss.backward()
    opt.step()
    {sync_call}
ts = []
for _ in range({iters}):
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(idx).view(-1, {vocab_size}), targets.view(-1))
    loss.backward()
    opt.step()
    {sync_call}
    ts.append((time.perf_counter() - t0) * 1000.0)
print(json.dumps({{"median_step_ms": round(statistics.median(ts), 2), "mean_step_ms": round(statistics.mean(ts), 2)}}))
"""
    raw = subprocess.check_output([sys.executable, "-c", script], text=True, timeout=120.0)
    parsed = json.loads(raw.strip().splitlines()[-1])
    return {
        "mode": label,
        "n_layers": n_layers,
        "dim": dim,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "median_step_ms": parsed["median_step_ms"],
        "mean_step_ms": parsed["mean_step_ms"],
        "profile": None,
    }


def benchmark_transformer(endpoints: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare 1-layer and 4-layer Transformer train steps across native GPU and densor.

    Args:
        endpoints: Full cluster endpoint dictionaries.

    Returns:
        Dictionary summarizing per-configuration Transformer step latency and RPC counts.
    """
    local_gpu = _pick_local_gpu_device()
    local_ep = _pick_local_endpoint(endpoints)
    cases = (
        _TransformerCase(name="1L-d512", n_layers=1, dim=512, n_heads=8, mlp_dim=1408, vocab_size=4096, batch_size=4, seq_len=64, iters=5),
        _TransformerCase(name="4L-d1024", n_layers=4, dim=1024, n_heads=16, mlp_dim=2816, vocab_size=8192, batch_size=4, seq_len=64, iters=5),
    )

    out_cases: list[dict[str, Any]] = []
    for cfg in cases:
        rows: list[dict[str, Any]] = []
        if local_gpu is not None:
            try:
                rows.append(
                    _bench_native_transformer_subprocess(
                        label=f"native ({local_gpu})",
                        device_str=local_gpu,
                        n_layers=cfg.n_layers,
                        dim=cfg.dim,
                        n_heads=cfg.n_heads,
                        mlp_dim=cfg.mlp_dim,
                        vocab_size=cfg.vocab_size,
                        batch_size=cfg.batch_size,
                        seq_len=cfg.seq_len,
                        iters=cfg.iters,
                    )
                )
            except (RuntimeError, subprocess.CalledProcessError) as exc:
                logger.warning("Native %s Transformer baseline failed on %s: %s", local_gpu, cfg.name, exc)
                rows.append(
                    {
                        "mode": f"native ({local_gpu})",
                        "n_layers": cfg.n_layers,
                        "dim": cfg.dim,
                        "batch_size": cfg.batch_size,
                        "seq_len": cfg.seq_len,
                        "median_step_ms": None,
                        "mean_step_ms": None,
                        "error": str(exc),
                        "profile": None,
                    }
                )
        densor.connect([local_ep])
        rows.append(
            _bench_transformer_target(
                label="densor 1-worker (async)",
                device_str="densor:0",
                n_layers=cfg.n_layers,
                dim=cfg.dim,
                n_heads=cfg.n_heads,
                mlp_dim=cfg.mlp_dim,
                vocab_size=cfg.vocab_size,
                batch_size=cfg.batch_size,
                seq_len=cfg.seq_len,
                iters=cfg.iters,
            )
        )
        if len(endpoints) > 1:
            densor.connect(endpoints)
            rows.append(
                _bench_transformer_target(
                    label=f"densor {len(endpoints)}-worker (async)",
                    device_str="densor:0",
                    n_layers=cfg.n_layers,
                    dim=cfg.dim,
                    n_heads=cfg.n_heads,
                    mlp_dim=cfg.mlp_dim,
                    vocab_size=cfg.vocab_size,
                    batch_size=cfg.batch_size,
                    seq_len=cfg.seq_len,
                    iters=cfg.iters,
                )
            )

        native_ms = rows[0]["median_step_ms"] if rows and rows[0]["mode"].startswith("native") and rows[0].get("median_step_ms") is not None else None
        for r in rows:
            step_ms = r.get("median_step_ms")
            r["vs_native_x"] = round(step_ms / native_ms, 2) if (native_ms and step_ms is not None) else None
            r["added_ms_vs_native"] = round(step_ms - native_ms, 2) if (native_ms and step_ms is not None) else None

        out_cases.append({"case": cfg.name, "rows": rows})

    densor.connect(endpoints)
    return {"cases": out_cases}


def benchmark_tier_dma(endpoints: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure Tier-0 VRAM <-> Tier-1 pinned host RAM eviction and promotion latency.

    Runs an isolated in-process worker on the local CUDA GPU (when available) with a
    controlled 512 MiB Tier-0 budget so exact eviction and promotion timings and DMA
    throughput can be measured cleanly without disturbing the main cluster state.

    Args:
        endpoints: Original cluster endpoints to restore upon completion.

    Returns:
        Dictionary describing Tier-0 <-> Tier-1 eviction and promotion measurements.
    """
    if not torch.cuda.is_available():
        return {"skipped": True, "reason": "Local CUDA GPU required for Tier-0 <-> Tier-1 pinned RAM DMA benchmark"}

    worker = DensorWorker(
        name="dma-bench-cuda",
        device=torch.device("cuda:0"),
        vram_budget=512 * 1024 * 1024,
        ram_budget=4 * 1024 * 1024 * 1024,
    )
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = int(srv.getsockname()[1])
    srv.listen(32)

    def _accept() -> None:
        """Accept client connections for the temporary DMA benchmark worker."""
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            threading.Thread(target=_serve_client, args=(conn, worker), daemon=True).start()

    threading.Thread(target=_accept, daemon=True).start()

    try:
        densor.connect([{"name": "dma-bench-cuda", "host": "127.0.0.1", "port": port}])
        # Allocate three 256 MiB tensors (768 MiB > 512 MiB Tier-0 cap) -> forces 256 MiB eviction.
        t0_evict_start = time.perf_counter()
        with densor.profile(print_summary=False) as prof_evict:
            a = torch.full((64 * 1024 * 1024,), 1.0, dtype=torch.float32, device="densor:0")
            b = torch.full((64 * 1024 * 1024,), 2.0, dtype=torch.float32, device="densor:0")
            c = torch.full((64 * 1024 * 1024,), 3.0, dtype=torch.float32, device="densor:0")
            densor.synchronize()
        evict_wall_ms = (time.perf_counter() - t0_evict_start) * 1000.0

        # Touch evicted tensor `a` -> forces promotion back to Tier-0 and evicts LRU `b`.
        t0_promo = time.perf_counter()
        with densor.profile(print_summary=False) as prof_promo:
            val = float((a * 2.0).sum().item())
            densor.synchronize()
        promo_wall_ms = (time.perf_counter() - t0_promo) * 1000.0

        evict_bytes = prof_evict.result.tier0_to_tier1_bytes
        promo_bytes = prof_promo.result.tier1_to_tier0_bytes + prof_promo.result.tier0_to_tier1_bytes

        del a, b, c
        gc.collect()
        densor.synchronize()

        return {
            "skipped": False,
            "vram_budget_mib": 512.0,
            "tensor_size_mib": 256.0,
            "evict_phase": {
                "wall_ms": round(evict_wall_ms, 2),
                "evictions": prof_evict.result.tier1_evictions,
                "tier0_to_tier1_bytes": evict_bytes,
            },
            "promote_phase": {
                "wall_ms": round(promo_wall_ms, 2),
                "evictions": prof_promo.result.tier1_evictions,
                "promotions": prof_promo.result.tier1_promotions,
                "tier0_to_tier1_bytes": prof_promo.result.tier0_to_tier1_bytes,
                "tier1_to_tier0_bytes": prof_promo.result.tier1_to_tier0_bytes,
                "combined_dma_gb_s": round((promo_bytes / (1024.0**3)) / max(promo_wall_ms / 1000.0, 1e-9), 2),
                "checksum_value": val,
            },
        }
    finally:
        try:
            srv.close()
        except OSError:
            pass
        densor.connect(endpoints)


def _log_summary(report: dict[str, Any]) -> None:
    """Log a human-readable summary of all collected overhead benchmarks.

    Args:
        report: Complete benchmark report dictionary.
    """
    logger.info("=== Host: %s (%s) | PyTorch %s ===", report["hostname"], report["platform"], report["torch_version"])
    if "transport" in report:
        logger.info("--- Transport RTT & Throughput ---")
        for row in report["transport"]:
            bw_parts = [f"{t['size_mib']}MiB put={t['put_mb_s']}MB/s get={t['get_mb_s']}MB/s" for t in row["transfers"]]
            logger.info(
                "  %s (%s:%d, %s): rtt_med=%.3fms p95=%.3fms p99=%.3fms | %s",
                row["worker"],
                row["host"],
                row["port"],
                row["backend"],
                row["rtt_median_ms"],
                row["rtt_p95_ms"],
                row["rtt_p99_ms"],
                " ; ".join(bw_parts),
            )
    if "chain" in report:
        logger.info("--- %d-Op Elementwise Chain ---", report["chain"]["steps"])
        for row in report["chain"]["results"]:
            logger.info(
                "  %-30s: %8.2f ms | %9.1f ops/s | rpcs=%d | vs_native=%sx",
                row["mode"],
                row["median_ms"],
                row["ops_per_sec"],
                row["rpc_count"],
                row["vs_native_x"],
            )
    if "transformer" in report:
        logger.info("--- Transformer Fwd+Bwd+AdamW Step ---")
        for case in report["transformer"]["cases"]:
            logger.info("  Case %s:", case["case"])
            for row in case["rows"]:
                if row.get("median_step_ms") is None:
                    logger.info("    %-26s: ERROR (%s)", row["mode"], row.get("error", "unknown"))
                    continue
                prof = row.get("profile") or {}
                logger.info(
                    "    %-26s: %7.2f ms | vs_native=%sx (+%sms) | native_ops=%s fallback=%s rpcs=%s",
                    row["mode"],
                    row["median_step_ms"],
                    row["vs_native_x"],
                    row["added_ms_vs_native"],
                    prof.get("native_ops", "-"),
                    prof.get("fallback_ops", "-"),
                    prof.get("rpc_count", "-"),
                )
    if "dma" in report:
        dma = report["dma"]
        if dma.get("skipped"):
            logger.info("--- Tier-0 <-> Tier-1 DMA: skipped (%s) ---", dma.get("reason"))
        else:
            logger.info(
                "--- Tier-0 <-> Tier-1 DMA (256 MiB shard): evict_phase=%.2fms | promote+evict=%.2fms (%.2f GiB/s combined) ---",
                dma["evict_phase"]["wall_ms"],
                dma["promote_phase"]["wall_ms"],
                dma["promote_phase"]["combined_dma_gb_s"],
            )


@app.command()
def run_benchmarks(
    suite: Annotated[BenchmarkSuite, typer.Option("--suite", help="Benchmark suite to run.")] = BenchmarkSuite.ALL,
    ping_iters: Annotated[int, typer.Option("--ping-iters", help="PING iterations per worker.")] = 50,
    chain_steps: Annotated[int, typer.Option("--chain-steps", help="Iterations in the elementwise op chain.")] = 500,
    json_out: Annotated[Path | None, typer.Option("--json-out", help="Optional path to write JSON results.")] = None,
    json_stdout: Annotated[bool, typer.Option("--json", help="Emit JSON results to stdout.")] = False,
) -> None:
    """Measure densor transport, dispatch, Transformer, and Tier-0/Tier-1 DMA overhead.

    Args:
        suite: Suite selector (``all``, ``transport``, ``chain``, ``transformer``, ``dma``).
        ping_iters: Number of ``PING`` RPC samples per worker.
        chain_steps: Elementwise chain length.
        json_out: Optional path to write the JSON benchmark report.
        json_stdout: Emit the JSON benchmark report to stdout when ``True``.
    """
    configure_logging()
    endpoints = discover_endpoints()
    densor.connect(endpoints)

    report: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "endpoints": endpoints,
    }

    if suite in (BenchmarkSuite.ALL, BenchmarkSuite.TRANSPORT):
        report["transport"] = benchmark_transport(endpoints, ping_iters=ping_iters)
    if suite in (BenchmarkSuite.ALL, BenchmarkSuite.CHAIN):
        report["chain"] = benchmark_op_chain(endpoints, steps=chain_steps)
    if suite in (BenchmarkSuite.ALL, BenchmarkSuite.TRANSFORMER):
        report["transformer"] = benchmark_transformer(endpoints)
    if suite in (BenchmarkSuite.ALL, BenchmarkSuite.DMA):
        report["dma"] = benchmark_tier_dma(endpoints)

    _log_summary(report)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if json_stdout:
        typer.echo(json.dumps(report, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``scripts/benchmark_overhead.py``.

    Args:
        argv: Optional sequence of CLI arguments. Uses ``sys.argv[1:]`` when ``None``.

    Returns:
        Process exit code (``0`` on success).
    """
    return run_typer_cli(app, argv=argv, prog_name="benchmark-overhead")


if __name__ == "__main__":
    raise SystemExit(main())
