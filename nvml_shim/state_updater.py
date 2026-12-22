#!/usr/bin/env python3
"""Poll all densor workers and publish aggregated VRAM state for the NVML ``nvidia-smi`` shim."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

import typer

from densor.cli_utils import run_typer_cli
from densor.client import ClusterClient
from densor.enums import ClusterHealth, WorkerStatus
from densor.logging_utils import configure_logging, get_logger
from densor.runtime import discover_endpoints

logger = get_logger("densor.nvml_shim.state_updater")

app = typer.Typer(
    name="densor-state-updater",
    help="Poll densor workers and publish aggregated cluster state for the NVML shim.",
    add_completion=False,
    rich_markup_mode=None,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def _worker_int(info: dict[str, Any], primary: str, fallback: str | None = None) -> int:
    """Extract an integer field from worker telemetry with an optional fallback key.

    Args:
        info: Per-worker telemetry dictionary.
        primary: Preferred dictionary key.
        fallback: Secondary dictionary key checked when ``primary`` is ``None``.

    Returns:
        Integer value of the selected field, defaulting to ``0``.
    """
    val = info.get(primary)
    if val is None and fallback is not None:
        val = info.get(fallback)
    return int(val or 0)


def build_cluster_state_payload(
    infos: list[dict[str, Any]], now: float | None = None
) -> dict[str, Any]:
    """Aggregate worker INFO responses into the NVML shim state JSON payload.

    Args:
        infos: List of per-worker telemetry dictionaries.
        now: Optional Unix timestamp override for deterministic tests.

    Returns:
        JSON-serializable dictionary matching ``shim_overrides.c`` expectations.
    """
    online_infos = [
        i
        for i in infos
        if i.get("status", WorkerStatus.ONLINE) in (WorkerStatus.ONLINE, WorkerStatus.LOCAL)
    ]
    configured_nodes = len(infos)
    online_nodes = len(online_infos)
    degraded_nodes = configured_nodes - online_nodes
    if configured_nodes == 0 or online_nodes == 0:
        cluster_health = ClusterHealth.OFFLINE
    elif degraded_nodes > 0:
        cluster_health = ClusterHealth.DEGRADED
    else:
        cluster_health = ClusterHealth.HEALTHY

    tier0_total = sum(_worker_int(i, "tier0_total", "total_vram") for i in online_infos)
    tier0_used = sum(_worker_int(i, "tier0_used", "used_vram") for i in online_infos)
    tier1_total = sum(_worker_int(i, "tier1_total") for i in online_infos)
    tier1_used = sum(_worker_int(i, "tier1_used") for i in online_infos)
    tier2_total = sum(_worker_int(i, "tier2_total") for i in online_infos)
    tier2_used = sum(_worker_int(i, "tier2_used") for i in online_infos)
    evictions = sum(_worker_int(i, "evictions") for i in online_infos)
    promotions = sum(_worker_int(i, "promotions") for i in online_infos)
    total_bytes = tier0_total + tier1_total + tier2_total
    used_bytes = tier0_used + tier1_used + tier2_used
    util_gpu = max((int(i.get("util_gpu", 0) or 0) for i in online_infos), default=0)

    # Keep top-level summary fields before "workers" so shim_overrides.c's 4 KiB buffer captures them.
    return {
        "name": "Densor Unified (CUDA+MPS)",
        "total_bytes": total_bytes,
        "used_bytes": used_bytes,
        "tier0_total": tier0_total,
        "tier0_used": tier0_used,
        "tier1_total": tier1_total,
        "tier1_used": tier1_used,
        "tier2_total": tier2_total,
        "tier2_used": tier2_used,
        "evictions": evictions,
        "promotions": promotions,
        "util_gpu": util_gpu,
        "updated_at": time.time() if now is None else float(now),
        "online_nodes": online_nodes,
        "configured_nodes": configured_nodes,
        "degraded_nodes": degraded_nodes,
        "cluster_health": cluster_health.value,
        "workers": [
            {
                "name": i.get("name"),
                "backend": i.get("backend"),
                "device_name": i.get("device_name"),
                "status": str(i.get("status", WorkerStatus.ONLINE)),
                "error": i.get("error"),
                "total_vram": i.get("total_vram"),
                "used_vram": i.get("used_vram"),
                "tier0_total": _worker_int(i, "tier0_total", "total_vram"),
                "tier0_used": _worker_int(i, "tier0_used", "used_vram"),
                "tier1_total": _worker_int(i, "tier1_total"),
                "tier1_used": _worker_int(i, "tier1_used"),
                "tier2_total": _worker_int(i, "tier2_total"),
                "tier2_used": _worker_int(i, "tier2_used"),
                "evictions": _worker_int(i, "evictions"),
                "promotions": _worker_int(i, "promotions"),
                "tier0_shards": _worker_int(i, "tier0_shards"),
                "tier1_shards": _worker_int(i, "tier1_shards"),
                "tier2_shards": _worker_int(i, "tier2_shards"),
                "torch_allocated": i.get("torch_allocated"),
                "num_shards": i.get("num_shards"),
            }
            for i in infos
        ],
    }


@app.command(help="Poll densor workers and write the NVML shim state JSON file.")
def run_state_updater(
    out: Annotated[
        Path,
        typer.Option("--out", help="Output path for the NVML cluster state JSON file."),
    ] = Path("/tmp/densor_cluster_state.json"),
    interval: Annotated[
        float,
        typer.Option("--interval", help="Polling interval in seconds."),
    ] = 0.5,
    timeout: Annotated[
        float,
        typer.Option("--timeout", help="Per-worker probe timeout in seconds."),
    ] = 2.0,
    log_level: Annotated[
        str,
        typer.Option(
            "--log-level",
            envvar="DENSOR_LOG_LEVEL",
            help="Logging level (DEBUG, INFO, WARNING, ERROR).",
        ),
    ] = "INFO",
) -> None:
    """Continuously poll workers and atomically refresh the NVML state JSON file.

    Args:
        out: Destination JSON path read by ``libnvidia-ml.so.1``.
        interval: Polling period in seconds.
        timeout: Per-worker probe timeout in seconds.
        log_level: Logging severity level name.
    """
    configure_logging(level=log_level)
    tmp_path = out.with_suffix(".json.tmp")
    cluster: ClusterClient | None = None
    logger.info("Starting NVML state updater writing to %s every %.2fs (timeout=%.2fs)", out, interval, timeout)

    try:
        while True:
            try:
                endpoints = discover_endpoints()
                if cluster is None or len(cluster.workers) != len(endpoints):
                    if cluster is not None:
                        cluster.close()
                    cluster = ClusterClient(
                        endpoints,
                        timeout=timeout,
                        connect_timeout=timeout,
                        probe_timeout=timeout,
                    )

                infos = cluster.info(allow_degraded=True, timeout=timeout)
                payload = build_cluster_state_payload(infos)
                tmp_path.write_text(json.dumps(payload), encoding="utf-8")
                os.replace(tmp_path, out)
            except Exception as exc:
                logger.warning("Failed to refresh worker telemetry for %s: %s", out, exc)
                err_payload = {
                    "name": "Densor Unified (CUDA+MPS)",
                    "total_bytes": 41862 * 1024 * 1024,
                    "used_bytes": 0,
                    "util_gpu": 0,
                    "error": str(exc),
                }
                try:
                    tmp_path.write_text(json.dumps(err_payload), encoding="utf-8")
                    os.replace(tmp_path, out)
                except Exception as write_exc:
                    logger.error("Failed to write fallback error state to %s: %s", out, write_exc)
            time.sleep(interval)
    except KeyboardInterrupt:
        logger.info("NVML state updater shutting down on interrupt")
    finally:
        if cluster is not None:
            cluster.close()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``nvml_shim/state_updater.py``.

    Args:
        argv: Optional sequence of CLI arguments. Uses ``sys.argv[1:]`` when ``None``.

    Returns:
        Process exit code (``0`` on clean exit or interrupt, non-zero on error).
    """
    return run_typer_cli(app, argv=argv, prog_name="densor-state-updater")


if __name__ == "__main__":
    raise SystemExit(main())
