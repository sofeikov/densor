#!/usr/bin/env python3
"""Prove that a single ``densor:0`` allocation occupies real VRAM on both CUDA and MPS GPUs."""

from __future__ import annotations

import gc
import json
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

import torch
import typer

import densor
from densor.cli_utils import run_typer_cli
from densor.enums import Backend
from densor.logging_utils import configure_logging, get_logger

logger = get_logger("densor.prove_allocation")

app = typer.Typer(
    name="prove-allocation",
    help="Prove heterogeneous GPU VRAM allocation via densor:0.",
    add_completion=False,
    rich_markup_mode=None,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def _mib(nbytes: int | float) -> float:
    """Convert a byte count to mebibytes (MiB).

    Args:
        nbytes: Size in bytes.

    Returns:
        Equivalent size in MiB as a float.
    """
    return float(nbytes) / (1024.0 * 1024.0)


def _snapshot(label: str) -> dict[str, Any]:
    """Synchronize the cluster and log a per-worker VRAM snapshot.

    Args:
        label: Section header label (for example ``"BEFORE"`` or ``"DURING"``).

    Returns:
        Dictionary containing ``label`` and the raw ``workers`` telemetry list.
    """
    densor.synchronize()
    infos = densor.cluster_info()
    logger.info("=== [%s] Cluster VRAM Snapshot ===", label)
    for idx, w in enumerate(infos):
        extra = ""
        if w["backend"] == Backend.MPS:
            extra = (
                f" | driver_vram={_mib(w['driver_vram']):.1f} MiB"
                f" | ioreg_in_use={_mib(w['ioreg_in_use']):.1f} MiB"
            )
        logger.info(
            "  [%d] %s (%s: %s): torch_alloc=%.1f MiB | used_vram=%.1f MiB / %.1f MiB | shards=%d%s",
            idx,
            w["name"],
            w["backend"].upper(),
            w["device_name"],
            _mib(w["torch_allocated"]),
            _mib(w["used_vram"]),
            _mib(w["total_vram"]),
            w["num_shards"],
            extra,
        )
    return {"label": label, "workers": infos}


def _capture_smi(remote_host: str | None) -> str | None:
    """Capture live ``densor-smi`` output locally or over SSH.

    Args:
        remote_host: Optional SSH target hosting ``~/densor/nvml_shim/densor-smi``.

    Returns:
        Captured command output string, or ``None`` if no shim binary is configured.
    """
    local_smi = Path.home() / "densor" / "nvml_shim" / "densor-smi"
    if local_smi.exists():
        return subprocess.check_output([str(local_smi)], text=True, timeout=10)
    if remote_host:
        return subprocess.check_output(
            ["ssh", "-o", "BatchMode=yes", remote_host, "~/densor/nvml_shim/densor-smi"],
            text=True,
            timeout=10,
        )
    return None


@app.command(help="Prove heterogeneous GPU VRAM allocation via densor:0.")
def run_proof(
    rows: Annotated[
        int,
        typer.Option("--rows", help="Rows of float32 matrix (16384x16384 = 1024 MiB)."),
    ] = 16384,
    cols: Annotated[
        int,
        typer.Option("--cols", help="Columns of float32 matrix."),
    ] = 16384,
    remote_smi_host: Annotated[
        str,
        typer.Option(
            "--remote-smi-host",
            envvar="DENSOR_REMOTE",
            help="Optional SSH target for capturing Linux nvml_shim/densor-smi output.",
        ),
    ] = "",
    json_out: Annotated[
        str,
        typer.Option("--json-out", help="Optional path to save a JSON proof report."),
    ] = "",
    log_level: Annotated[
        str,
        typer.Option(
            "--log-level",
            envvar="DENSOR_LOG_LEVEL",
            help="Logging level (DEBUG, INFO, WARNING, ERROR).",
        ),
    ] = "INFO",
) -> None:
    """Execute the end-to-end heterogeneous VRAM allocation, op, and autograd proof.

    Args:
        rows: Number of rows in the test ``float32`` allocation.
        cols: Number of columns in the test ``float32`` allocation.
        remote_smi_host: Optional SSH target for capturing ``densor-smi`` output.
        json_out: Optional output path for the JSON proof report.
        log_level: Logging severity level name.
    """
    configure_logging(level=log_level)

    host_label = f"{platform.node()} ({sys.platform}, torch {torch.__version__})"
    logger.info("Running proof from controller: %s", host_label)
    torch_mod: Any = torch
    logger.info("Registered device: %s | available=%s", torch.device("densor:0"), torch_mod.densor.is_available())

    before = _snapshot("BEFORE")

    alloc_mib = _mib(rows * cols * 4)
    logger.info(
        "Allocating single tensor: x = torch.randn(%d, %d, device='densor:0') (%.1f MiB)...",
        rows,
        cols,
        alloc_mib,
    )
    t0 = time.perf_counter()
    x = torch.randn(rows, cols, device="densor:0")
    densor.synchronize()
    alloc_sec = time.perf_counter() - t0
    time.sleep(0.6)  # allow NVML state_updater to refresh /tmp/densor_cluster_state.json

    during = _snapshot("DURING")

    deltas = []
    for _b, d in zip(before["workers"], during["workers"], strict=True):
        d_torch = _mib(d["torch_allocated"] - _b["torch_allocated"])
        d_used = _mib(d["used_vram"] - _b["used_vram"])
        deltas.append(
            {
                "name": d["name"],
                "backend": d["backend"],
                "delta_torch_mib": d_torch,
                "delta_used_mib": d_used,
            }
        )
        logger.info("  DELTA %s: torch_alloc=%+.1f MiB, used_vram=%+.1f MiB", d["name"], d_torch, d_used)

    # Verify BOTH CUDA and MPS workers gained ~512 MiB each
    expected_per_worker = alloc_mib / len(during["workers"])
    for item in deltas:
        assert item["delta_torch_mib"] >= expected_per_worker * 0.90, (
            f"Expected >= {expected_per_worker * 0.90:.1f} MiB on {item['name']}, got {item['delta_torch_mib']:.1f} MiB"
        )

    smi_during = _capture_smi(None if sys.platform.startswith("linux") else remote_smi_host)
    if smi_during:
        logger.info("=== Live densor-smi (nvidia-smi) DURING 1 GiB Allocation ===\n%s", smi_during.rstrip())

    # Verify transparent UX + distributed ops + autograd accuracy
    logger.info("Testing torch.set_default_device('densor') + torch.tensor([1,2,3,4])...")
    with densor.default():
        t = torch.tensor([1.0, 2.0, 3.0, 4.0])
        assert t.device == torch.device("densor:0")
        t_res = (t * 2.0 + 1.0).sum()
        assert abs(t_res.item() - 24.0) < 1e-4, f"Unexpected result: {t_res.item()}"
        logger.info("  t=%s (device=%s), (t*2+1).sum()=%s", t, t.device, t_res.item())

    logger.info("Testing distributed nn.Linear forward + backward against CPU reference...")
    torch.manual_seed(42)
    a_cpu = torch.randn(128, 64, requires_grad=True)
    lin_cpu = torch.nn.Linear(64, 32)
    out_cpu = (lin_cpu(a_cpu).relu() * 1.5).sum()
    out_cpu.backward()

    a_d = a_cpu.detach().to("densor:0").requires_grad_(True)
    lin_d = torch.nn.Linear(64, 32)
    lin_d.load_state_dict(lin_cpu.state_dict())
    lin_d = lin_d.to("densor:0")
    out_d = (lin_d(a_d).relu() * 1.5).sum()
    out_d.backward()

    assert a_d.grad is not None and a_cpu.grad is not None
    assert lin_d.weight.grad is not None and lin_cpu.weight.grad is not None
    assert lin_d.bias.grad is not None and lin_cpu.bias.grad is not None
    assert torch.allclose(out_d.cpu(), out_cpu, atol=1e-3, rtol=1e-3), (
        f"Forward mismatch: {out_d.item()} vs {out_cpu.item()}"
    )
    assert torch.allclose(a_d.grad.cpu(), a_cpu.grad, atol=1e-3, rtol=1e-3), "Input grad mismatch"
    assert torch.allclose(lin_d.weight.grad.cpu(), lin_cpu.weight.grad, atol=1e-3, rtol=1e-3), "Weight grad mismatch"
    assert torch.allclose(lin_d.bias.grad.cpu(), lin_cpu.bias.grad, atol=1e-3, rtol=1e-3), "Bias grad mismatch"
    logger.info("  Forward/backward match CPU! out_densor=%.4f, out_cpu=%.4f", out_d.item(), out_cpu.item())

    # Release everything and verify VRAM drops on both GPUs
    del x, t, t_res, a_d, lin_d, out_d
    gc.collect()
    time.sleep(0.2)
    densor.empty_cache()
    densor.synchronize()
    time.sleep(0.5)

    after = _snapshot("AFTER")
    for w in after["workers"]:
        assert w["num_shards"] == 0, f"Expected 0 shards on {w['name']}, got {w['num_shards']}"
        assert w["shard_bytes"] == 0, f"Expected 0 shard_bytes on {w['name']}, got {w['shard_bytes']}"
        # Note: CUDA retains a small (~8.5 MiB) cuBLAS workspace once matmul runs; tensor shards are 0 B.
        assert _mib(w["torch_allocated"]) < 16.0, (
            f"Expected <16 MiB torch_allocated on {w['name']}, got {_mib(w['torch_allocated']):.1f} MiB"
        )

    smi_after = _capture_smi(None if sys.platform.startswith("linux") else remote_smi_host)

    logger.info("ALL CHECKS PASSED: Single allocation occupied VRAM on BOTH GPUs and freed cleanly!")

    if json_out:
        report = {
            "controller": host_label,
            "alloc_shape": [rows, cols],
            "alloc_mib": alloc_mib,
            "alloc_sec": alloc_sec,
            "before": before,
            "during": during,
            "after": after,
            "deltas": deltas,
            "smi_during": smi_during,
            "smi_after": smi_after,
            "forward_densor": float(out_cpu.item()),
        }
        Path(json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Saved JSON proof report to %s", json_out)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``scripts/prove_allocation.py``.

    Args:
        argv: Optional sequence of CLI arguments. Uses ``sys.argv[1:]`` when ``None``.

    Returns:
        Process exit code (``0`` on success or interrupt, non-zero on error).
    """
    return run_typer_cli(app, argv=argv, prog_name="prove-allocation")


if __name__ == "__main__":
    raise SystemExit(main())
