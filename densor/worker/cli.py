"""Typer CLI entrypoint and process lifecycle helpers for densor workers."""

from __future__ import annotations

import contextlib
import ipaddress
import os
import re
import signal
import socket
import sys
import threading
from collections.abc import Sequence
from typing import Annotated, Any, NoReturn

try:
    import resource as _resource
except ImportError:  # pragma: no cover - Windows
    _resource = None

import typer

from ..cli_utils import run_typer_cli
from ..enums import (
    Backend,
    P2PAlgorithm,
    WireCompression,
    WireDtype,
)
from ..logging_utils import configure_logging, get_logger
from ..resilience import (
    DEFAULT_REJOIN_PORT,
    RejoinAnnouncer,
    SleepWakeWatcher,
    parse_rejoin_targets,
)
from ..transport import parse_byte_size
from .hardware import (
    _select_device,
)
from .rpc import DensorWorker, _serve_client

logger = get_logger(__name__)

# ``run_process`` sets this, so that SIGTERM and SIGINT stay ignored until the process ends.
_process_ends_with_worker: bool = False


def _is_loopback_host(host: str) -> bool:
    """Return whether ``host`` resolves syntactically to a loopback interface.

    Args:
        host: Bind address or hostname string.

    Returns:
        ``True`` for ``localhost``, ``127.0.0.0/8``, ``::1``, or ``[::1]``; ``False`` otherwise.
    """
    cleaned = host.strip().lower()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if not cleaned:
        return False
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _parse_allowed_load_roots(spec: str | None) -> list[str] | None:
    """Parse a comma- or colon-separated ``--allowed-load-roots`` specification.

    Args:
        spec: Raw CLI or environment variable string.

    Returns:
        List of non-empty root directory strings, or ``None`` when unset.
    """
    if spec is None or not spec.strip():
        return None
    roots = [part.strip() for part in re.split(r"[,:]", spec) if part.strip()]
    return roots or None


def _parse_allowed_http_hosts(spec: str | None) -> list[str] | None:
    """Parse a comma-separated ``--allowed-http-hosts`` specification.

    Args:
        spec: Raw CLI or environment variable string.

    Returns:
        List of non-empty lowercase host patterns, or ``None`` when unset.
    """
    if spec is None or not spec.strip():
        return None
    hosts = [part.strip().lower() for part in spec.split(",") if part.strip()]
    return hosts or None


_DEFAULT_NOFILE_TARGET: int = 65536
_NOFILE_WARN_THRESHOLD: int = 4096
_MACOS_NOFILE_FALLBACK: int = 10240


def _raise_nofile_soft_limit(target_soft: int = _DEFAULT_NOFILE_TARGET) -> tuple[int, int, bool]:
    """Raise the process ``RLIMIT_NOFILE`` soft limit on POSIX when below ``target_soft``.

    Args:
        target_soft: Desired minimum soft limit for open file descriptors.

    Returns:
        Tuple of ``(effective_soft, hard_limit, raised)``. Returns ``(0, 0, False)``
        when POSIX ``resource`` is unavailable.
    """
    if _resource is None or not hasattr(_resource, "RLIMIT_NOFILE"):
        return 0, 0, False
    try:
        soft, hard = _resource.getrlimit(_resource.RLIMIT_NOFILE)
    except (OSError, ValueError) as exc:
        logger.warning("Unable to query RLIMIT_NOFILE: %s", exc)
        return 0, 0, False

    if soft >= target_soft:
        return soft, hard, False

    desired = target_soft if hard == _resource.RLIM_INFINITY else min(target_soft, hard)
    raised = False
    new_soft = soft
    if desired > soft:
        try:
            _resource.setrlimit(_resource.RLIMIT_NOFILE, (desired, hard))
            new_soft = desired
            raised = True
        except (OSError, ValueError):
            # On macOS, hard can be RLIM_INFINITY while setrlimit rejects values
            # above kern.maxfilesperproc (commonly 10240).
            fallback = min(desired, _MACOS_NOFILE_FALLBACK)
            if fallback > soft:
                try:
                    _resource.setrlimit(_resource.RLIMIT_NOFILE, (fallback, hard))
                    new_soft = fallback
                    raised = True
                except (OSError, ValueError) as exc:
                    logger.warning(
                        "Failed to raise RLIMIT_NOFILE soft limit from %d to %d (hard=%s): %s",
                        soft,
                        desired,
                        "unlimited" if hard == _resource.RLIM_INFINITY else str(hard),
                        exc,
                    )

    if raised:
        logger.info(
            "Raised RLIMIT_NOFILE soft limit from %d to %d (hard=%s)",
            soft,
            new_soft,
            "unlimited" if hard == _resource.RLIM_INFINITY else str(hard),
        )
    if new_soft < _NOFILE_WARN_THRESHOLD:
        logger.warning(
            "Low RLIMIT_NOFILE soft limit (%d, hard=%s); large checkpoints may hit EMFILE. "
            "Increase with `ulimit -n %d` or systemd LimitNOFILE.",
            new_soft,
            "unlimited" if hard == _resource.RLIM_INFINITY else str(hard),
            target_soft,
        )
    return new_soft, hard, raised


def _ignore_stop_signals() -> None:
    """Ignore ``SIGTERM`` and ``SIGINT``, so that a further signal cannot stop the cleanup."""
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, signal.SIG_IGN)


def _sigterm_shutdown_handler(signum: int, frame: Any) -> None:
    """Convert ``SIGTERM`` or ``SIGINT`` into ``SystemExit`` so worker ``finally`` blocks close cleanly.

    The handler ignores both signals before it raises. ``signal.signal`` first runs the handlers of
    pending signals, so the cleanup itself is too late for this step.

    Args:
        signum: Received POSIX signal number.
        frame: Interrupted stack frame.

    Raises:
        SystemExit: Always raised to trigger graceful worker cleanup.
    """
    del signum, frame
    _ignore_stop_signals()
    raise SystemExit(0)


app = typer.Typer(
    name="densor-worker",
    help="Densor heterogeneous GPU worker.",
    add_completion=False,
    rich_markup_mode=None,
    context_settings={"help_option_names": ["-h", "--help"]},
)


@app.command(help="Start the Densor heterogeneous GPU worker TCP daemon.")
def run_worker(
    host: Annotated[str, typer.Option("--host", help="Bind address for the worker TCP server.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="TCP port to listen on.")] = 7701,
    device: Annotated[str, typer.Option("--device", help="Execution device (auto, cpu, mps, cuda:0).")] = Backend.AUTO,
    name: Annotated[
        str | None,
        typer.Option("--name", help="Human-readable worker name (defaults to local hostname)."),
    ] = None,
    vram_budget: Annotated[
        str | None,
        typer.Option(
            "--vram-budget",
            envvar="DENSOR_VRAM_BUDGET",
            help="Tier-0 VRAM high-water budget before LRU eviction to Tier-1 RAM (default on CUDA: free memory at start minus 384 MiB, at least 85% of the card; off on MPS/CPU; 0 disables).",
        ),
    ] = None,
    ram_budget: Annotated[
        str | None,
        typer.Option(
            "--ram-budget",
            envvar="DENSOR_RAM_BUDGET",
            help="Tier-1 host RAM capacity budget (default: 75% of host RAM on CUDA, off on MPS; 0 disables).",
        ),
    ] = None,
    ram_reserve: Annotated[
        str | None,
        typer.Option(
            "--ram-reserve",
            envvar="DENSOR_RAM_RESERVE",
            help="Host RAM that a CUDA worker leaves free for other programs (default: 2GiB, or 10% of the RAM if that is less; 0 turns the check off).",
        ),
    ] = None,
    nvme_cache_dir: Annotated[
        str | None,
        typer.Option(
            "--nvme-cache-dir",
            envvar="DENSOR_NVME_CACHE_DIR",
            help="Optional directory enabling Tier-2 mmap-ed NVMe spill backing.",
        ),
    ] = None,
    nvme_budget: Annotated[
        str | None,
        typer.Option(
            "--nvme-budget",
            envvar="DENSOR_NVME_BUDGET",
            help="Tier-2 NVMe capacity budget (default: unbounded; e.g. 256GiB; 0 disables Tier-2).",
        ),
    ] = None,
    nvme_arena_bytes: Annotated[
        str | None,
        typer.Option(
            "--nvme-arena-bytes",
            envvar="DENSOR_NVME_ARENA_BYTES",
            help="Tier-2 NVMe shared arena file size (default: 256MiB, capped by --nvme-budget).",
        ),
    ] = None,
    allowed_load_roots: Annotated[
        str | None,
        typer.Option(
            "--allowed-load-roots",
            envvar="DENSOR_ALLOWED_LOAD_ROOTS",
            help="Optional comma- or colon-separated directory allowlist restricting LOAD_SHARDS file paths.",
        ),
    ] = None,
    allow_unrestricted_load_roots: Annotated[
        bool,
        typer.Option(
            "--allow-unrestricted-load-roots",
            envvar="DENSOR_ALLOW_UNRESTRICTED_LOAD_ROOTS",
            help="Allow LOAD_SHARDS filesystem reads without --allowed-load-roots even on non-loopback binds.",
        ),
    ] = False,
    allowed_http_hosts: Annotated[
        str | None,
        typer.Option(
            "--allowed-http-hosts",
            envvar="DENSOR_ALLOWED_HTTP_HOSTS",
            help="Optional comma-separated exact or *.suffix host allowlist for HTTP Range LOAD_SHARDS reads.",
        ),
    ] = None,
    auth_token: Annotated[
        str | None,
        typer.Option(
            "--auth-token",
            envvar="DENSOR_AUTH_TOKEN",
            show_default=False,
            help="Optional shared secret required from controller RPC clients via frame-0 AUTH.",
        ),
    ] = None,
    default_lease_ttl: Annotated[
        float,
        typer.Option(
            "--default-lease-ttl",
            envvar="DENSOR_LEASE_TTL_S",
            help="Default controller session lease TTL in seconds before reaping orphaned shards.",
        ),
    ] = 15.0,
    reap_interval: Annotated[
        float,
        typer.Option(
            "--reap-interval",
            envvar="DENSOR_REAP_INTERVAL_S",
            help="Worker background reaper check interval in seconds.",
        ),
    ] = 0.5,
    compress: Annotated[
        str,
        typer.Option(
            "--compress",
            envvar="DENSOR_WIRE_COMPRESS",
            help="Optional response payload compression codec (off or lz4).",
        ),
    ] = WireCompression.OFF.value,
    wire_dtype: Annotated[
        str,
        typer.Option(
            "--wire-dtype",
            envvar="DENSOR_WIRE_DTYPE",
            help="Optional lossy response wire dtype casting (off, bf16, fp8_e4m3fn, fp8_e5m2).",
        ),
    ] = WireDtype.OFF.value,
    staging_pool_bytes: Annotated[
        str | None,
        typer.Option(
            "--staging-pool-bytes",
            envvar="DENSOR_STAGING_POOL_BYTES",
            help="Native pinned staging buffer pool budget in bytes (for example 64MiB).",
        ),
    ] = None,
    advertise_host: Annotated[
        str | None,
        typer.Option(
            "--advertise-host",
            envvar="DENSOR_ADVERTISE_HOST",
            help="Peer-reachable host advertised for direct worker-to-worker P2P links.",
        ),
    ] = None,
    advertise_port: Annotated[
        int | None,
        typer.Option(
            "--advertise-port",
            envvar="DENSOR_ADVERTISE_PORT",
            help="Peer-reachable TCP port advertised for direct worker-to-worker P2P links.",
        ),
    ] = None,
    p2p_chunk_bytes: Annotated[
        str | None,
        typer.Option(
            "--p2p-chunk-bytes",
            envvar="DENSOR_P2P_CHUNK_BYTES",
            help="Streaming chunk size in bytes for P2P transfers (for example 4MiB).",
        ),
    ] = None,
    p2p_timeout_s: Annotated[
        float | None,
        typer.Option(
            "--p2p-timeout-s",
            envvar="DENSOR_P2P_TIMEOUT_S",
            help="Per-chunk peer send/receive timeout in seconds.",
        ),
    ] = None,
    p2p_algo: Annotated[
        str,
        typer.Option(
            "--p2p-algo",
            envvar="DENSOR_P2P_ALGO",
            help="P2P collective algorithm (ring or tree).",
        ),
    ] = P2PAlgorithm.RING.value,
    wake_detect: Annotated[
        bool,
        typer.Option(
            "--wake-detect/--no-wake-detect",
            envvar="DENSOR_WAKE_DETECT",
            help="Detect laptop sleep/wake and IP changes to emit wake logs and rejoin beacons.",
        ),
    ] = True,
    rejoin_targets: Annotated[
        str | None,
        typer.Option(
            "--rejoin-targets",
            envvar="DENSOR_REJOIN_TARGETS",
            help="Optional comma-separated host[:port] UDP targets or 'auto' (Tailscale peers) for rejoin beacons.",
        ),
    ] = None,
    rejoin_multicast: Annotated[
        bool,
        typer.Option(
            "--rejoin-multicast/--no-rejoin-multicast",
            envvar="DENSOR_REJOIN_MULTICAST",
            help="Broadcast LAN UDP multicast rejoin beacons on startup and wake.",
        ),
    ] = False,
    rejoin_port: Annotated[
        int,
        typer.Option(
            "--rejoin-port",
            envvar="DENSOR_REJOIN_PORT",
            help="UDP port used for rejoin beacons.",
        ),
    ] = DEFAULT_REJOIN_PORT,
    log_level: Annotated[
        str,
        typer.Option(
            "--log-level",
            envvar="DENSOR_LOG_LEVEL",
            help="Logging level (DEBUG, INFO, WARNING, ERROR).",
        ),
    ] = "INFO",
) -> None:
    """Start the Densor worker TCP daemon and serve incoming controller RPCs.

    Args:
        host: Bind address for the worker TCP listener.
        port: TCP port to listen on.
        device: Requested device specification (``auto``, ``cpu``, ``mps``, or ``cuda:0``).
        name: Worker display name; defaults to ``socket.gethostname()`` when omitted.
        vram_budget: Optional Tier-0 VRAM cap string (for example ``"128MiB"``).
        ram_budget: Optional Tier-1 RAM cap string (for example ``"48GiB"``).
        ram_reserve: Optional host RAM that stays free for other programs (for example ``"4GiB"``).
        nvme_cache_dir: Optional directory path enabling Tier-2 NVMe mmap spill.
        nvme_budget: Optional Tier-2 NVMe capacity cap string (for example ``"256GiB"``).
        nvme_arena_bytes: Optional Tier-2 shared arena file size string (for example ``"256MiB"``).
        allowed_load_roots: Optional comma/colon-separated root directory allowlist for ``LOAD_SHARDS``.
        allow_unrestricted_load_roots: Explicitly permit unrestricted ``LOAD_SHARDS`` reads on non-loopback binds.
        allowed_http_hosts: Optional comma-separated exact or ``*.suffix`` host allowlist for HTTP Range reads.
        auth_token: Optional shared secret required from controller RPC clients.
        default_lease_ttl: Default controller session lease TTL in seconds.
        reap_interval: Background session-reaper polling interval in seconds.
        compress: Optional response wire compression codec (``off`` or ``lz4``).
        wire_dtype: Optional lossy response wire dtype (``off``, ``bf16``, ``fp8_e4m3fn``, ``fp8_e5m2``).
        staging_pool_bytes: Optional native staging pool budget string (for example ``"64MiB"``).
        advertise_host: Optional peer-reachable hostname advertised for P2P links.
        advertise_port: Optional peer-reachable port advertised for P2P links.
        p2p_chunk_bytes: Optional P2P streaming chunk size string (for example ``"4MiB"``).
        p2p_timeout_s: Optional per-chunk P2P timeout in seconds.
        p2p_algo: Optional P2P collective algorithm (``"ring"`` or ``"tree"``).
        wake_detect: Enable sleep/wake and IP-roaming detection when ``True``.
        rejoin_targets: Optional comma-separated UDP targets or ``"auto"`` for Tailscale peers.
        rejoin_multicast: Enable LAN multicast rejoin beacons when ``True``.
        rejoin_port: UDP port for rejoin beacons.
        log_level: Logging severity level name.
    """
    configure_logging(level=log_level)
    _raise_nofile_soft_limit()

    resolved_name = name if name is not None else socket.gethostname()
    selected_device = _select_device(device)
    parsed_vram_budget = parse_byte_size(vram_budget) if vram_budget is not None else None
    parsed_ram_budget = parse_byte_size(ram_budget) if ram_budget is not None else None
    parsed_ram_reserve = parse_byte_size(ram_reserve) if ram_reserve is not None else None
    parsed_nvme_budget = parse_byte_size(nvme_budget) if nvme_budget is not None else None
    parsed_nvme_arena = parse_byte_size(nvme_arena_bytes) if nvme_arena_bytes is not None else None
    effective_nvme_dir = (
        nvme_cache_dir if parsed_nvme_budget != 0 else None
    )
    parsed_staging_budget = parse_byte_size(staging_pool_bytes) if staging_pool_bytes is not None else None
    parsed_p2p_chunk = parse_byte_size(p2p_chunk_bytes) if p2p_chunk_bytes is not None else None
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(64)
    bound_port = int(srv.getsockname()[1])

    wildcard_hosts = {"", "0.0.0.0", "::", "[::]"}
    cleaned_adv_host = advertise_host.strip() if advertise_host is not None else ""
    effective_advertise_host = cleaned_adv_host if cleaned_adv_host not in wildcard_hosts else None
    effective_advertise_port = advertise_port if (advertise_port is not None and advertise_port > 0) else bound_port
    parsed_allowed_roots = _parse_allowed_load_roots(allowed_load_roots)
    parsed_allowed_http_hosts = _parse_allowed_http_hosts(allowed_http_hosts)
    cleaned_auth = auth_token.strip() if auth_token is not None else ""
    normalized_auth_token: str | None = cleaned_auth if cleaned_auth else None
    is_loopback = _is_loopback_host(host)
    require_allowed_load_roots = (not is_loopback) and (parsed_allowed_roots is None) and (not allow_unrestricted_load_roots)
    if not is_loopback:
        if normalized_auth_token is None:
            logger.warning(
                "Worker %s is binding to non-loopback host %s without --auth-token / DENSOR_AUTH_TOKEN; "
                "controller RPCs are unauthenticated until densord mTLS (#15).",
                resolved_name,
                host,
            )
        if require_allowed_load_roots:
            logger.warning(
                "Worker %s is binding to non-loopback host %s without --allowed-load-roots; "
                "filesystem LOAD_SHARDS reads are disabled (pass --allowed-load-roots <dirs> or "
                "--allow-unrestricted-load-roots to allow).",
                resolved_name,
                host,
            )
        elif parsed_allowed_roots is None and allow_unrestricted_load_roots:
            logger.warning(
                "Worker %s is binding to non-loopback host %s with --allow-unrestricted-load-roots; "
                "any reachable client can request arbitrary .safetensors file reads.",
                resolved_name,
                host,
            )
    try:
        worker = DensorWorker(
            name=resolved_name,
            device=selected_device,
            vram_budget=parsed_vram_budget,
            ram_budget=parsed_ram_budget,
            ram_reserve=parsed_ram_reserve,
            nvme_cache_dir=effective_nvme_dir,
            nvme_budget=parsed_nvme_budget if parsed_nvme_budget != 0 else None,
            nvme_arena_bytes=parsed_nvme_arena,
            default_lease_ttl_s=default_lease_ttl,
            reap_interval_s=reap_interval,
            wire_compress=compress,
            wire_dtype=wire_dtype,
            staging_pool_bytes=parsed_staging_budget,
            advertise_host=effective_advertise_host,
            advertise_port=effective_advertise_port,
            p2p_chunk_bytes=parsed_p2p_chunk,
            p2p_timeout_s=p2p_timeout_s,
            p2p_algo=p2p_algo,
            allowed_load_roots=parsed_allowed_roots,
            allowed_http_hosts=parsed_allowed_http_hosts,
            auth_token=normalized_auth_token,
            require_allowed_load_roots=require_allowed_load_roots,
        )
    except Exception:
        srv.close()
        raise

    logger.info(
        "Worker %s (%s: %s) listening on %s:%d (lease_ttl=%.1fs, tier1=%s, tier2=%s, vram_budget=%s, ram_budget=%s, nvme_budget=%s, nvme_arena=%s, compress=%s, wire_dtype=%s, auth=%s)",
        worker.name,
        worker.device,
        worker.device_name,
        host,
        bound_port,
        worker.default_lease_ttl_s,
        "enabled" if worker.store.tier1_enabled else "disabled",
        str(worker.store.nvme_cache_dir) if worker.store.tier2_enabled else "disabled",
        f"{worker.vram_budget // (1024 * 1024)}MiB" if worker.vram_budget is not None else "unbounded",
        f"{worker.ram_budget // (1024 * 1024)}MiB" if worker.ram_budget is not None else "unbounded",
        f"{worker.store.nvme_budget // (1024 * 1024)}MiB"
        if worker.store.nvme_budget is not None
        else "unbounded",
        f"{worker.store.nvme_arena_bytes // (1024 * 1024)}MiB"
        if worker.store.tier2_enabled and worker.store.nvme_arena_bytes >= 1024 * 1024
        else (f"{worker.store.nvme_arena_bytes}B" if worker.store.tier2_enabled else "disabled"),
        worker.wire_compress.value,
        worker.wire_dtype.value,
        "enabled" if worker.auth_token is not None else "disabled",
    )

    is_main = threading.current_thread() is threading.main_thread()
    previous_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)} if is_main else {}
    wake_watcher: SleepWakeWatcher | None = None
    try:
        if is_main:
            signal.signal(signal.SIGTERM, _sigterm_shutdown_handler)
            # A shell starts a background job with SIGINT ignored. Keep it so.
            if previous_handlers[signal.SIGINT] is not signal.SIG_IGN:
                signal.signal(signal.SIGINT, _sigterm_shutdown_handler)
        parsed_targets, include_tailscale = parse_rejoin_targets(rejoin_targets, default_port=rejoin_port)
        announcer: RejoinAnnouncer | None = None
        if parsed_targets or include_tailscale or rejoin_multicast:
            announcer = RejoinAnnouncer(
                worker_name=worker.name,
                worker_port=effective_advertise_port,
                instance_id=worker.instance_id,
                worker_host=effective_advertise_host,
                targets=parsed_targets,
                multicast=rejoin_multicast,
                port=rejoin_port,
                auth_token=normalized_auth_token,
                include_tailscale_peers=include_tailscale,
            )
            announcer.announce(reason="startup", wake_count=worker.wake_count)
        if wake_detect:
            def _on_wake(reason: str) -> None:
                count = worker.record_wake(reason)
                if announcer is not None:
                    announcer.announce(reason=reason, wake_count=count)

            wake_watcher = SleepWakeWatcher(on_wake=_on_wake)
            wake_watcher.start()
        while True:
            conn, _ = srv.accept()
            t = threading.Thread(target=_serve_client, args=(conn, worker), daemon=True)
            t.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Worker %s shutting down", worker.name)
    finally:
        if is_main:
            # After an error from accept(), the first signal can still be pending here. Its handler
            # ignores the signals and raises, and the cleanup must go on.
            with contextlib.suppress(SystemExit):
                _ignore_stop_signals()
        srv.close()
        if wake_watcher is not None:
            wake_watcher.stop()
        if not worker.close():
            logger.warning("Worker %s did not stop all threads in time", worker.name)
        if not _process_ends_with_worker:
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m densor.worker``.

    Args:
        argv: Optional sequence of CLI arguments. Uses ``sys.argv[1:]`` when ``None``.

    Returns:
        Process exit code (``0`` on clean exit, non-zero on CLI parse or runtime error).
    """
    return run_typer_cli(app, argv=argv, prog_name="densor-worker")


def _exit_process(code: int) -> NoReturn:
    """End the process without a crash when a thread did not stop.

    Python and the C++ libraries clean up in a normal exit. This can abort the process while another
    thread runs torch code, so the function skips the cleanup in that case.

    Args:
        code: Process exit code.
    """
    names = [t.name for t in threading.enumerate() if t is not threading.main_thread()]
    if not names:
        sys.exit(code)
    logger.warning("Threads that still run at exit: %s", ", ".join(names))
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(OSError, ValueError):
            stream.flush()
    os._exit(code)


def run_process() -> NoReturn:
    """Run the worker CLI as the only job of this process, and end the process."""
    global _process_ends_with_worker
    _process_ends_with_worker = True
    try:
        code = main()
    except Exception:
        logger.exception("Worker stopped after an unexpected error")
        code = 1
    _exit_process(code)
