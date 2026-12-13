#!/usr/bin/env python3
"""Poll all densor workers and publish aggregated VRAM state for the NVML nvidia-smi shim."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from densor.client import ClusterClient
from densor.runtime import discover_endpoints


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
            total_bytes = sum(int(i.get("total_vram", 0)) for i in infos)
            # Combine GPU-allocated VRAM across CUDA + MPS workers
            used_bytes = sum(int(i.get("used_vram", 0)) for i in infos)
            util_gpu = max((int(i.get("util_gpu", 0)) for i in infos), default=0)
            payload = {
                "name": "Densor Unified (CUDA+MPS)",
                "total_bytes": total_bytes,
                "used_bytes": used_bytes,
                "util_gpu": util_gpu,
                "updated_at": time.time(),
                "workers": [
                    {
                        "name": i.get("name"),
                        "backend": i.get("backend"),
                        "device_name": i.get("device_name"),
                        "total_vram": i.get("total_vram"),
                        "used_vram": i.get("used_vram"),
                        "torch_allocated": i.get("torch_allocated"),
                        "num_shards": i.get("num_shards"),
                    }
                    for i in infos
                ],
            }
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
