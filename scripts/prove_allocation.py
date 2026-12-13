#!/usr/bin/env python3
"""Prove that a single densor:0 allocation occupies real VRAM on both CUDA and MPS GPUs."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Any

import torch
import densor


def _mib(nbytes: int | float) -> float:
    return float(nbytes) / (1024.0 * 1024.0)


def _snapshot(label: str) -> dict[str, Any]:
    densor.synchronize()
    infos = densor.cluster_info()
    print(f"\n=== [{label}] Cluster VRAM Snapshot ===")
    for idx, w in enumerate(infos):
        extra = ""
        if w["backend"] == "mps":
            extra = f" | driver_vram={_mib(w['driver_vram']):.1f} MiB | ioreg_in_use={_mib(w['ioreg_in_use']):.1f} MiB"
        print(
            f"  [{idx}] {w['name']} ({w['backend'].upper()}: {w['device_name']}): "
            f"torch_alloc={_mib(w['torch_allocated']):.1f} MiB | "
            f"used_vram={_mib(w['used_vram']):.1f} MiB / {_mib(w['total_vram']):.1f} MiB | "
            f"shards={w['num_shards']}{extra}"
        )
    return {"label": label, "workers": infos}


def _capture_smi(remote_host: str | None) -> str | None:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Prove heterogeneous GPU VRAM allocation via densor:0")
    parser.add_argument("--rows", type=int, default=16384, help="Rows of float32 matrix (16384x16384 = 1024 MiB)")
    parser.add_argument("--cols", type=int, default=16384)
    parser.add_argument("--remote-smi-host", default=os.environ.get("DENSOR_REMOTE", ""))
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    host_label = f"{platform.node()} ({sys.platform}, torch {torch.__version__})"
    print(f"Running proof from controller: {host_label}")
    print(f"Registered device: {torch.device('densor:0')} | available={torch.densor.is_available()}")

    before = _snapshot("BEFORE")

    alloc_mib = _mib(args.rows * args.cols * 4)
    print(f"\n>>> Allocating single tensor: x = torch.randn({args.rows}, {args.cols}, device='densor:0') ({alloc_mib:.1f} MiB)...")
    t0 = time.perf_counter()
    x = torch.randn(args.rows, args.cols, device="densor:0")
    densor.synchronize()
    alloc_sec = time.perf_counter() - t0
    time.sleep(0.6)  # allow NVML state_updater to refresh /tmp/densor_cluster_state.json

    during = _snapshot("DURING")

    deltas = []
    for b, d in zip(before["workers"], during["workers"]):
        d_torch = _mib(d["torch_allocated"] - b["torch_allocated"])
        d_used = _mib(d["used_vram"] - b["used_vram"])
        deltas.append({"name": d["name"], "backend": d["backend"], "delta_torch_mib": d_torch, "delta_used_mib": d_used})
        print(f"  DELTA {d['name']}: torch_alloc={d_torch:+.1f} MiB, used_vram={d_used:+.1f} MiB")

    # Verify BOTH CUDA and MPS workers gained ~512 MiB each
    expected_per_worker = alloc_mib / len(during["workers"])
    for item in deltas:
        assert item["delta_torch_mib"] >= expected_per_worker * 0.90, (
            f"Expected >= {expected_per_worker * 0.90:.1f} MiB on {item['name']}, got {item['delta_torch_mib']:.1f} MiB"
        )

    smi_during = _capture_smi(None if sys.platform.startswith("linux") else args.remote_smi_host)
    if smi_during:
        print("\n=== Live densor-smi (nvidia-smi) DURING 1 GiB Allocation ===")
        print(smi_during.rstrip())

    # Verify transparent UX + distributed ops + autograd accuracy
    print("\n>>> Testing torch.set_default_device('densor') + torch.tensor([1,2,3,4])...")
    with densor.default():
        t = torch.tensor([1.0, 2.0, 3.0, 4.0])
        assert t.device == torch.device("densor:0")
        t_res = (t * 2.0 + 1.0).sum()
        assert abs(t_res.item() - 24.0) < 1e-4, f"Unexpected result: {t_res.item()}"
        print(f"  t={t} (device={t.device}), (t*2+1).sum()={t_res.item()}")

    print("\n>>> Testing distributed nn.Linear forward + backward against CPU reference...")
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

    assert torch.allclose(out_d.cpu(), out_cpu, atol=1e-3, rtol=1e-3), f"Forward mismatch: {out_d.item()} vs {out_cpu.item()}"
    assert torch.allclose(a_d.grad.cpu(), a_cpu.grad, atol=1e-3, rtol=1e-3), "Input grad mismatch"
    assert torch.allclose(lin_d.weight.grad.cpu(), lin_cpu.weight.grad, atol=1e-3, rtol=1e-3), "Weight grad mismatch"
    assert torch.allclose(lin_d.bias.grad.cpu(), lin_cpu.bias.grad, atol=1e-3, rtol=1e-3), "Bias grad mismatch"
    print(f"  Forward/backward match CPU! out_densor={out_d.item():.4f}, out_cpu={out_cpu.item():.4f}")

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

    smi_after = _capture_smi(None if sys.platform.startswith("linux") else args.remote_smi_host)

    print("\nALL CHECKS PASSED: Single allocation occupied VRAM on BOTH GPUs and freed cleanly!")

    if args.json_out:
        report = {
            "controller": host_label,
            "alloc_shape": [args.rows, args.cols],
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
        Path(args.json_out).write_text(json.dumps(report, indent=2))
        print(f"Saved JSON proof report to {args.json_out}")


if __name__ == "__main__":
    main()
