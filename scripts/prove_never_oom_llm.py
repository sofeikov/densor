#!/usr/bin/env python3
"""Prove in-principle >16 GiB Transformer inference + LoRA training on densor:0 without OOM."""

from __future__ import annotations

import gc
import json
import platform
import socket
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import typer

import densor
from densor.cli_utils import run_typer_cli
from densor.enums import StrictMode
from densor.logging_utils import configure_logging, get_logger
from densor.protocol import name_to_dtype

logger = get_logger("densor.prove_never_oom_llm")

app = typer.Typer(
    name="prove-never-oom-llm",
    help="Prove >16 GiB Transformer forward + LoRA backward + AdamW.step() on densor:0.",
    add_completion=False,
    rich_markup_mode=None,
    context_settings={"help_option_names": ["-h", "--help"]},
)


class _RMSNorm(nn.Module):
    """RMSNorm layer backed by native ``F.rms_norm``."""

    def __init__(self, dim: int, *, eps: float = 1e-6, device: torch.device, dtype: torch.dtype) -> None:
        """Initialize RMSNorm scale parameter directly on ``device``.

        Args:
            dim: Hidden dimension size.
            eps: Numerical stability epsilon.
            device: Target parameter device.
            dtype: Target parameter dtype.
        """
        super().__init__()
        self.weight: nn.Parameter = nn.Parameter(torch.ones((dim,), device=device, dtype=dtype))
        self.eps: float = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply root-mean-square normalization along the final axis.

        Args:
            x: Input tensor ``[..., dim]``.

        Returns:
            Normalized tensor of matching shape.
        """
        return F.rms_norm(x, (int(x.shape[-1]),), self.weight, self.eps)


class _LoRALinear(nn.Module):
    """Frozen base linear projection augmented with trainable low-rank LoRA adapters."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int,
        alpha: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        """Initialize frozen base weight and trainable LoRA ``A``/``B`` matrices on ``device``.

        Args:
            in_features: Input feature dimension.
            out_features: Output feature dimension.
            rank: Low-rank LoRA bottleneck dimension.
            alpha: LoRA scaling numerator.
            device: Target parameter device.
            dtype: Target parameter dtype.
        """
        super().__init__()
        self.scaling: float = float(alpha) / float(rank)
        base = torch.empty((out_features, in_features), device=device, dtype=dtype)
        with torch.no_grad():
            base.normal_(0.0, 0.02)
        self.base_weight: nn.Parameter = nn.Parameter(base, requires_grad=False)

        lora_a = torch.empty((rank, in_features), device=device, dtype=dtype)
        lora_b = torch.empty((out_features, rank), device=device, dtype=dtype)
        with torch.no_grad():
            lora_a.normal_(0.0, 0.02)
            lora_b.normal_(0.0, 0.02)
        self.lora_a: nn.Parameter = nn.Parameter(lora_a, requires_grad=True)
        self.lora_b: nn.Parameter = nn.Parameter(lora_b, requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute ``F.linear(x, base_weight) + scaling * ((x @ A^T) @ B^T)``.

        Args:
            x: Input tensor ``[..., in_features]``.

        Returns:
            Projected tensor ``[..., out_features]``.
        """
        base_out = F.linear(x, self.base_weight)
        lora_out = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
        return base_out + lora_out


class _FrozenLinear(nn.Module):
    """Frozen linear projection initialized directly on the target device."""

    def __init__(self, in_features: int, out_features: int, *, device: torch.device, dtype: torch.dtype) -> None:
        """Allocate and initialize a frozen weight matrix on ``device``.

        Args:
            in_features: Input feature dimension.
            out_features: Output feature dimension.
            device: Target parameter device.
            dtype: Target parameter dtype.
        """
        super().__init__()
        w = torch.empty((out_features, in_features), device=device, dtype=dtype)
        with torch.no_grad():
            w.normal_(0.0, 0.02)
        self.weight: nn.Parameter = nn.Parameter(w, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply linear projection without bias.

        Args:
            x: Input tensor ``[..., in_features]``.

        Returns:
            Projected tensor ``[..., out_features]``.
        """
        return F.linear(x, self.weight)


class _LoRADecoderBlock(nn.Module):
    """Transformer decoder layer with frozen base weights and LoRA QKV/O adapters."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        mlp_dim: int,
        *,
        lora_rank: int,
        lora_alpha: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        """Construct a pre-norm causal attention + SwiGLU block on ``device``.

        Args:
            dim: Hidden dimension size.
            n_heads: Number of attention heads.
            mlp_dim: SwiGLU intermediate dimension.
            lora_rank: LoRA adapter rank.
            lora_alpha: LoRA scaling numerator.
            device: Target parameter device.
            dtype: Target parameter dtype.
        """
        super().__init__()
        self.n_heads: int = n_heads
        self.head_dim: int = dim // n_heads
        self.norm1: _RMSNorm = _RMSNorm(dim, device=device, dtype=dtype)
        self.qkv: _LoRALinear = _LoRALinear(
            dim,
            3 * dim,
            rank=lora_rank,
            alpha=lora_alpha,
            device=device,
            dtype=dtype,
        )
        self.proj: _LoRALinear = _LoRALinear(
            dim,
            dim,
            rank=lora_rank,
            alpha=lora_alpha,
            device=device,
            dtype=dtype,
        )
        self.norm2: _RMSNorm = _RMSNorm(dim, device=device, dtype=dtype)
        self.w_gate: _FrozenLinear = _FrozenLinear(dim, mlp_dim, device=device, dtype=dtype)
        self.w_up: _FrozenLinear = _FrozenLinear(dim, mlp_dim, device=device, dtype=dtype)
        self.w_down: _FrozenLinear = _FrozenLinear(mlp_dim, dim, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute pre-norm causal self-attention and SwiGLU MLP residuals.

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


class _LoRATransformer(nn.Module):
    """Decoder Transformer with sparse PLE tables initialized directly on target device."""

    def __init__(
        self,
        *,
        vocab_size: int,
        dim: int,
        n_layers: int,
        n_heads: int,
        mlp_dim: int,
        ple_tables: int,
        ple_vocab_size: int,
        lora_rank: int,
        lora_alpha: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        """Build the PLE + Transformer stack directly on ``device``.

        Args:
            vocab_size: Token vocabulary size.
            dim: Model hidden dimension.
            n_layers: Number of decoder layers.
            n_heads: Attention head count.
            mlp_dim: SwiGLU intermediate dimension.
            ple_tables: Number of cold per-layer embedding tables (0 disables PLE).
            ple_vocab_size: Row count per PLE embedding table.
            lora_rank: LoRA rank for attention projections.
            lora_alpha: LoRA alpha scale.
            device: Target device (for example ``densor:0`` or ``cuda:0``).
            dtype: Parameter dtype.
        """
        super().__init__()
        self.ple_vocab_size: int = ple_vocab_size
        emb_w = torch.empty((vocab_size, dim), device=device, dtype=dtype)
        with torch.no_grad():
            emb_w.normal_(0.0, 0.02)
        self.emb_weight: nn.Parameter = nn.Parameter(emb_w, requires_grad=False)
        self.ple_weights: nn.ParameterList = nn.ParameterList()
        for _ in range(ple_tables):
            pw = torch.empty((ple_vocab_size, dim), device=device, dtype=dtype)
            with torch.no_grad():
                pw.normal_(0.0, 0.01)
            self.ple_weights.append(nn.Parameter(pw, requires_grad=False))
        self.layers: nn.ModuleList = nn.ModuleList(
            [
                _LoRADecoderBlock(
                    dim,
                    n_heads,
                    mlp_dim,
                    lora_rank=lora_rank,
                    lora_alpha=lora_alpha,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm_f: _RMSNorm = _RMSNorm(dim, device=device, dtype=dtype)
        self.head: _LoRALinear = _LoRALinear(
            dim,
            vocab_size,
            rank=lora_rank,
            alpha=lora_alpha,
            device=device,
            dtype=dtype,
        )

    def forward(self, idx: torch.Tensor, ple_idx: torch.Tensor | None = None) -> torch.Tensor:
        """Compute causal language-model logits for token IDs and optional PLE indices.

        Args:
            idx: Token IDs ``[B, T]``.
            ple_idx: Optional per-layer embedding lookup indices ``[B, T]``.

        Returns:
            Logits ``[B, T, vocab_size]``.
        """
        h = F.embedding(idx, self.emb_weight)
        for layer_idx, layer in enumerate(self.layers):
            if ple_idx is not None and layer_idx < len(self.ple_weights):
                h = h + F.embedding(ple_idx, self.ple_weights[layer_idx])
            h = layer(h)
        if ple_idx is not None and len(self.ple_weights) > len(self.layers):
            for extra_pw in self.ple_weights[len(self.layers) :]:
                h = h + F.embedding(ple_idx, extra_pw)
        return self.head(self.norm_f(h))


def _capture_cmd(cmd: list[str]) -> str | None:
    """Run a CLI tool and return stripped stdout if it succeeds.

    Args:
        cmd: Argument vector to execute.

    Returns:
        Captured command output, or ``None`` if execution fails.
    """
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=15.0)
        return out.strip()
    except Exception:
        return None


def _attempt_single_cuda_oom(
    *,
    vocab_size: int,
    dim: int,
    n_layers: int,
    n_heads: int,
    mlp_dim: int,
    ple_tables: int,
    ple_vocab_size: int,
    lora_rank: int,
    lora_alpha: float,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Verify that allocating the exact model on single-GPU ``cuda:0`` raises ``OutOfMemoryError``.

    Args:
        vocab_size: Vocabulary size.
        dim: Hidden dimension.
        n_layers: Number of decoder layers.
        n_heads: Attention head count.
        mlp_dim: SwiGLU intermediate dimension.
        ple_tables: Number of PLE embedding tables.
        ple_vocab_size: Row count per PLE table.
        lora_rank: LoRA rank.
        lora_alpha: LoRA alpha.
        dtype: Parameter dtype.

    Returns:
        Dictionary recording whether ``OutOfMemoryError`` occurred and how many objects fit.
    """
    if not torch.cuda.is_available():
        return {"checked": False, "reason": "No local CUDA GPU available on controller host"}

    dev = torch.device("cuda:0")
    allocated_objs: list[Any] = []
    oom_hit = False
    oom_msg = ""
    allocated_bytes = 0
    try:
        emb = torch.empty((vocab_size, dim), device=dev, dtype=dtype)
        allocated_bytes += emb.numel() * emb.element_size()
        allocated_objs.append(nn.Parameter(emb, requires_grad=False))
        for _ple_idx in range(ple_tables):
            pw = torch.empty((ple_vocab_size, dim), device=dev, dtype=dtype)
            allocated_bytes += pw.numel() * pw.element_size()
            allocated_objs.append(nn.Parameter(pw, requires_grad=False))
        for _layer_idx in range(n_layers):
            blk = _LoRADecoderBlock(
                dim,
                n_heads,
                mlp_dim,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                device=dev,
                dtype=dtype,
            )
            allocated_bytes += sum(p.numel() * p.element_size() for p in blk.parameters())
            allocated_objs.append(blk)
    except torch.OutOfMemoryError as exc:
        oom_hit = True
        oom_msg = str(exc)
    finally:
        allocated_objs.clear()
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "checked": True,
        "oom_raised": oom_hit,
        "allocated_gib_before_oom": round(allocated_bytes / (1024.0**3), 3),
        "total_ple_tables": ple_tables,
        "total_layers": n_layers,
        "error": oom_msg,
    }


@app.command()
def run_proof(
    dim: Annotated[int, typer.Option("--dim", help="Model hidden dimension.")] = 2048,
    n_layers: Annotated[int, typer.Option("--layers", help="Number of Transformer decoder layers.")] = 8,
    n_heads: Annotated[int, typer.Option("--heads", help="Number of attention heads.")] = 16,
    mlp_dim: Annotated[int, typer.Option("--mlp-dim", help="SwiGLU intermediate dimension.")] = 5632,
    vocab_size: Annotated[int, typer.Option("--vocab-size", help="Vocabulary size.")] = 32768,
    ple_tables: Annotated[int, typer.Option("--ple-tables", help="Number of PLE cold embedding tables.")] = 15,
    ple_vocab_size: Annotated[int, typer.Option("--ple-vocab-size", help="Rows per PLE embedding table.")] = 524288,
    lora_rank: Annotated[int, typer.Option("--lora-rank", help="LoRA adapter rank.")] = 8,
    lora_alpha: Annotated[float, typer.Option("--lora-alpha", help="LoRA alpha scale.")] = 16.0,
    dtype_name: Annotated[str, typer.Option("--dtype", help="Model dtype (bfloat16, float16, float32).")] = "bfloat16",
    batch_size: Annotated[int, typer.Option("--batch-size", help="Microbatch size.")] = 2,
    seq_len: Annotated[int, typer.Option("--seq-len", help="Sequence length.")] = 32,
    skip_cuda_oom_check: Annotated[bool, typer.Option("--skip-cuda-oom-check", help="Skip the single-GPU cuda:0 OOM check.")] = False,
    json_out: Annotated[Path | None, typer.Option("--json-out", help="Optional path to write JSON proof output.")] = None,
) -> None:
    """Allocate a >16 GiB PLE + Transformer + LoRA model on ``densor:0`` and run fwd + bwd + AdamW.

    Args:
        dim: Transformer hidden dimension.
        n_layers: Number of decoder layers.
        n_heads: Attention head count.
        mlp_dim: SwiGLU intermediate dimension.
        vocab_size: Vocabulary size.
        ple_tables: Number of cold per-layer embedding tables.
        ple_vocab_size: Row count per PLE table.
        lora_rank: LoRA bottleneck rank.
        lora_alpha: LoRA alpha scale.
        dtype_name: Tensor dtype name.
        batch_size: Microbatch size.
        seq_len: Sequence length.
        skip_cuda_oom_check: When ``True``, skip attempting the baseline allocation on ``cuda:0``.
        json_out: Optional path to persist the structured JSON proof report.
    """
    configure_logging()
    dtype = name_to_dtype(dtype_name)
    densor.connect()

    per_layer_params = (4 * dim * dim) + (3 * dim * mlp_dim) + (2 * dim) + (lora_rank * (4 * dim + dim + 3 * dim))
    total_params_est = (2 * vocab_size * dim) + (ple_tables * ple_vocab_size * dim) + (n_layers * per_layer_params)
    est_gib = (total_params_est * torch.empty((), dtype=dtype).element_size()) / (1024.0**3)
    logger.info(
        "Target model: %dL d=%d mlp=%d ple=%dx(%d,%d) dtype=%s (~%.2f GiB parameter footprint)",
        n_layers,
        dim,
        mlp_dim,
        ple_tables,
        ple_vocab_size,
        dim,
        dtype_name,
        est_gib,
    )

    cuda_oom_result: dict[str, Any] = {"checked": False, "reason": "Skipped by flag"}
    if not skip_cuda_oom_check:
        logger.info("Step 1: Verifying single-GPU cuda:0 OOMs on the exact model...")
        cuda_oom_result = _attempt_single_cuda_oom(
            vocab_size=vocab_size,
            dim=dim,
            n_layers=n_layers,
            n_heads=n_heads,
            mlp_dim=mlp_dim,
            ple_tables=ple_tables,
            ple_vocab_size=ple_vocab_size,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            dtype=dtype,
        )
        logger.info("Single-GPU cuda:0 check: %s", cuda_oom_result)

    logger.info("Step 2: Materializing >16 GiB PLE + Transformer + LoRA adapters on densor:0...")
    t_load0 = time.perf_counter()
    dev = torch.device("densor:0")
    with densor.strict(StrictMode.ERROR):
        model = _LoRATransformer(
            vocab_size=vocab_size,
            dim=dim,
            n_layers=n_layers,
            n_heads=n_heads,
            mlp_dim=mlp_dim,
            ple_tables=ple_tables,
            ple_vocab_size=ple_vocab_size,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            device=dev,
            dtype=dtype,
        )
        densor.synchronize()
    load_s = time.perf_counter() - t_load0

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    total_param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    trainable_count = sum(p.numel() for p in trainable_params)
    logger.info(
        "Materialized %.2f GiB (%d params, %d trainable LoRA params) on densor:0 in %.2fs",
        total_param_bytes / (1024.0**3),
        total_params,
        trainable_count,
        load_s,
    )

    opt = torch.optim.AdamW(trainable_params, lr=1e-2)
    idx = torch.randint(0, vocab_size, (batch_size, seq_len), device=dev)
    ple_idx = torch.randint(0, ple_vocab_size, (batch_size, seq_len), device=dev) if ple_tables > 0 else None
    targets = torch.randint(0, vocab_size, (batch_size, seq_len), device=dev)
    before_lora = [p.detach().cpu().clone() for p in trainable_params]

    logger.info("Step 3: Running Forward + LoRA Backward + AdamW.step() under densor.strict('error')...")
    with densor.strict(StrictMode.ERROR), densor.profile(print_summary=False) as prof:
        t_step0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        logits = model(idx, ple_idx)
        loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
        loss.backward()
        opt.step()
        densor.synchronize()
        step_s = time.perf_counter() - t_step0

    loss_val = float(loss.detach().item())
    lora_delta = max(
        float((p.detach().cpu() - b).abs().max().item())
        for p, b in zip(trainable_params, before_lora, strict=True)
    )
    assert torch.isfinite(torch.tensor(loss_val)), f"Non-finite loss: {loss_val}"
    assert prof.result.fallback_ops == 0, f"Unexpected CPU fallback ops: {prof.result.fallback_ops}"
    assert lora_delta > 0.0, "LoRA weights did not update after AdamW.step()"

    during_info = densor.cluster_info()
    densor_smi_bin = Path(__file__).resolve().parent.parent / "nvml_shim" / "densor-smi"
    smi_cli = _capture_cmd([sys.executable, "-m", "densor.smi"])
    nvidia_smi_shim = _capture_cmd([str(densor_smi_bin)]) if densor_smi_bin.exists() else None

    logger.info(
        "Step complete in %.2fs | loss=%.4f | max_lora_delta=%.6e | native_ops=%d | fallback_ops=%d | evictions=%d | promotions=%d",
        step_s,
        loss_val,
        lora_delta,
        prof.result.native_ops,
        prof.result.fallback_ops,
        prof.result.tier1_evictions,
        prof.result.tier1_promotions,
    )

    logger.info("Step 4: Releasing model and verifying zero leaked shards...")
    del logits, loss, idx, ple_idx, targets, opt, trainable_params, before_lora, model
    gc.collect()
    densor.empty_cache()
    densor.synchronize()
    time.sleep(0.3)

    after_info = densor.cluster_info()
    for w in after_info:
        assert int(w.get("num_shards", 0)) == 0, f"Leaked shards on {w['name']}: {w}"
        assert int(w.get("shard_bytes", 0)) == 0, f"Leaked shard_bytes on {w['name']}: {w}"
        assert int(w.get("tier1_used", 0)) == 0, f"Leaked tier1_used on {w['name']}: {w}"

    report: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "config": {
            "dim": dim,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "mlp_dim": mlp_dim,
            "vocab_size": vocab_size,
            "ple_tables": ple_tables,
            "ple_vocab_size": ple_vocab_size,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "dtype": dtype_name,
            "batch_size": batch_size,
            "seq_len": seq_len,
        },
        "total_params": total_params,
        "total_param_bytes": total_param_bytes,
        "total_param_gib": round(total_param_bytes / (1024.0**3), 3),
        "trainable_lora_params": trainable_count,
        "cuda_single_gpu_oom": cuda_oom_result,
        "load_sec": round(load_s, 3),
        "train_step_sec": round(step_s, 3),
        "loss": loss_val,
        "lora_param_max_delta": lora_delta,
        "profile": prof.result.to_dict(),
        "cluster_during": during_info,
        "cluster_after": after_info,
        "densor_smi_during": smi_cli,
        "nvidia_smi_shim_during": nvidia_smi_shim,
    }

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        logger.info("Saved JSON proof report to %s", json_out)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``scripts/prove_never_oom_llm.py``.

    Args:
        argv: Optional CLI argument sequence. Uses ``sys.argv[1:]`` when ``None``.

    Returns:
        Process exit code (``0`` on success).
    """
    return run_typer_cli(app, argv=argv, prog_name="prove-never-oom-llm")


if __name__ == "__main__":
    raise SystemExit(main())
