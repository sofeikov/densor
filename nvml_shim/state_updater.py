#!/usr/bin/env python3
"""Poll all densor workers and publish aggregated VRAM state for the NVML nvidia-smi shim."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from typing import Any

from densor.client import ClusterClient
from densor.runtime import discover_endpoints


def _worker_int(info: dict[str, Any], primary: str, fallback: str | None = None) -> int:
    val = info.get(primary)
    if val is None and fallback is not None:
        val = info.get(fallback)
    return int(val or 0)


def build_cluster_state_payload(
    infos: list[dict[str, Any]], now: float | None = None
) -> dict[str, Any]:
    """Aggregate worker INFO responses into the NVML shim state JSON payload."""
    tier0_total = sum(_worker_int(i, "tier0_total", "total_vram") for i in infos)
    tier0_used = sum(_worker_int(i, "tier0_used", "used_vram") for i in infos)
    tier1_total = sum(_worker_int(i, "tier1_total") for i in infos)
    tier1_used = sum(_worker_int(i, "tier1_used") for i in infos)
    evictions = sum(_worker_int(i, "evictions") for i in infos)
    total_bytes = tier0_total + tier1_total
    used_bytes = tier0_used + tier1_used
    util_gpu = max((int(i.get("util_gpu", 0) or 0) for i in infos), default=0)

    # Keep top-level summary fields before "workers" so shim_overrides.c's 4 KiB buffer captures them.
    return {
        "name": "Densor Unified (CUDA+MPS)",
        "total_bytes": total_bytes,
        "used_bytes": used_bytes,
        "tier0_total": tier0_total,
        "tier0_used": tier0_used,
        "tier1_total": tier1_total,
        "tier1_used": tier1_used,
        "evictions": evictions,
        "util_gpu": util_gpu,
        "updated_at": time.time() if now is None else float(now),
        "workers": [
            {
                "name": i.get("name"),
                "backend": i.get("backend"),
                "device_name": i.get("device_name"),
                "total_vram": i.get("total_vram"),
                "used_vram": i.get("used_vram"),
                "tier0_total": _worker_int(i, "tier0_total", "total_vram"),
                "tier0_used": _worker_int(i, "tier0_used", "used_vram"),
                "tier1_total": _worker_int(i, "tier1_total"),
                "tier1_used": _worker_int(i, "tier1_used"),
                "evictions": _worker_int(i, "evictions"),
                "torch_allocated": i.get("torch_allocated"),
                "num_shards": i.get("num_shards"),
            }
            for i in infos
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Densor NVML state updater")
    parser.add_argument("--out", default="/tmp/densor_cluster_state.json")
    parser.add_argument("--interval", type=float, default=0.5)
    args = parser.parse_args()

    out_path = Path(args.out)
    tmp_path = out_path.with_suffix(".json.tmp")
    cluster: ClusterClient | None = None

    while True:
        try:
            endpoints = discover_endpoints()
            if cluster is None or len(cluster.workers) != len(endpoints):
                if cluster is not None:
                    cluster.close()
                cluster = ClusterClient(endpoints)

            infos = cluster.info()
            payload = build_cluster_state_payload(infos)
            tmp_path.write_text(json.dumps(payload))
            os.replace(tmp_path, out_path)
        except Exception as exc:
            err_payload = {
                "name": "Densor Unified (CUDA+MPS)",
                "total_bytes": 41862 * 1024 * 1024,
                "used_bytes": 0,
                "util_gpu": 0,
                "error": str(exc),
            }
            try:
                tmp_path.write_text(json.dumps(err_payload))
                os.replace(tmp_path, out_path)
            except Exception:
                pass
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
