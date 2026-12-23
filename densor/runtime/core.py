"""Core runtime state, cluster lifecycle, shard registry, and view resolution."""

from __future__ import annotations

import gc
import itertools
import os
import secrets
import socket
import threading
import time
import uuid
import weakref
from collections import deque
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from typing import Any

import torch

from .. import p2p as p2p_mod
from .. import transport
from ..client import CallSite, ClusterClient, capture_call_site, is_debug_enabled
from ..enums import (
    Backend,
    MemoryTier,
    NodeEventKind,
    OpPath,
    RpcCommand,
    SessionStatus,
    ShardSource,
    ShardTierSummary,
    StrictMode,
    WireCompression,
    WireDtype,
)
from ..formatting import compute_corner_plan
from ..logging_utils import get_logger
from ..protocol import (
    cast_storage,
    dtype_to_name,
    pack_tensor,
    pack_tensor_payload,
    unpack_tensor,
)
from ..resilience import BackoffPolicy, NodeTransitionEvent, RejoinListener
from .config import (
    ShardSpec,
    StorageEntry,
    _dtype_nbytes,
    _find_shard_for_row,
    _is_async_enabled,
    _is_densor,
    _num_elements,
    _resolve_ephemeral_session,
    _resolve_heartbeat_interval_s,
    _resolve_lease_ttl_s,
    _resolve_strict_mode,
    discover_endpoints,
)

logger = get_logger(__name__)

# Name of the rule of ``whole_tensors`` in the thread state of PyTorch.
_WHOLE_KEY: str = "densor.whole_on"


def _first_shard_id() -> int:
    """Return a random start for the shard IDs of this controller.

    A worker stores the shards of all controllers by their ID. If each controller started at 1, two of
    them would overwrite the data of each other. The start is below 2**52, so JavaScript in the
    dashboard still reads each ID exactly.

    Returns:
        First shard ID, at least 1.
    """
    return secrets.randbelow(1 << 52) + 1


class _RuntimeCore:
    """Core state and lifecycle helpers for ``DensorRuntime``."""

    def __init__(self) -> None:
        """Initialize the global Densor runtime state, locks, and telemetry buffers."""
        self._lock: threading.RLock = threading.RLock()
        self._storages: dict[int, StorageEntry] = {}
        self._shard_counter: itertools.count[int] = itertools.count(_first_shard_id())
        self._cluster: ClusterClient | None = None
        self._p2p_controller: p2p_mod.ControllerP2P | None = None
        self._p2p_fallback_count: int = 0
        self._endpoints: list[dict[str, Any]] | None = None
        self._current_device: int = 0
        self._closed: bool = False
        self._sweeper_started: bool = False
        self._sweeper_thread: threading.Thread | None = None
        self._sweeper_wakeup: threading.Event = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._heartbeat_wakeup: threading.Event = threading.Event()
        self._rejoin_listener: RejoinListener | None = None
        self._p2p_reconfig_pending: bool = False
        self._p2p_reconfig_lock: threading.Lock = threading.Lock()
        self._p2p_reconfig_thread: threading.Thread | None = None
        self._c_mod: Any = None
        self.session_id: str = f"ctrl-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.lease_ttl_s: float = _resolve_lease_ttl_s()
        self.heartbeat_interval_s: float = _resolve_heartbeat_interval_s(self.lease_ttl_s)
        self.ephemeral: bool = _resolve_ephemeral_session()
        self._started_at: float = time.time()
        self._last_heartbeat_mono: float = time.monotonic()
        self._last_heartbeat_at: float | None = None
        self._hostname: str = socket.gethostname()
        self._op_lock: threading.Lock = threading.Lock()
        self._op_history: deque[dict[str, Any]] = deque(maxlen=500)
        self._op_seq: itertools.count[int] = itertools.count(1)
        self._op_stats: dict[str, int] = {
            "total": 0,
            "native": 0,
            "cpu_fallback": 0,
            "wire_bytes_total": 0,
            "evictions_total": 0,
        }
        self._profiler_lock: threading.Lock = threading.Lock()
        self._profilers: list[Any] = []
        self._tls: threading.local = threading.local()
        self._strict_mode: StrictMode = _resolve_strict_mode()
        self._has_pinned: bool = False
        self._stage_epoch: int = 0
        self._replica_lock: threading.Lock = threading.Lock()
        self._seen_async_failures: int = 0
        self._replicated: list[weakref.ref[StorageEntry]] = []


    def get_strict_mode(self) -> StrictMode:
        """Return the current CPU-fallback strict mode (``'off'``, ``'warn'``, or ``'error'``).

        Returns:
            Active :class:`StrictMode` value.
        """
        return self._strict_mode


    def set_strict_mode(self, mode: str | StrictMode) -> StrictMode:
        """Set the runtime CPU-fallback strict mode and return the previous mode.

        Args:
            mode: Target strict mode (``StrictMode.OFF``, ``WARN``, or ``ERROR``).

        Returns:
            Previous :class:`StrictMode` value.

        Raises:
            ValueError: If ``mode`` is not one of ``"off"``, ``"warn"``, or ``"error"``.
        """
        resolved = _resolve_strict_mode(mode)
        prev = self._strict_mode
        self._strict_mode = resolved
        return prev


    def bind_c_module(self, c_mod: Any) -> None:
        """Attach the compiled ``densor._C`` PyBind11 extension module.

        Args:
            c_mod: Imported ``densor._C`` module object.
        """
        self._c_mod = c_mod


    def register_profiler(self, profiler: Any) -> None:
        """Register an active :class:`DensorProfiler` to receive op and RPC events.

        Args:
            profiler: Profiler instance entering its context block.
        """
        with self._profiler_lock:
            self._profilers.append(profiler)


    def unregister_profiler(self, profiler: Any) -> None:
        """Unregister a :class:`DensorProfiler` upon context exit.

        Args:
            profiler: Profiler instance leaving its context block.
        """
        with self._profiler_lock:
            self._profilers = [p for p in self._profilers if p is not profiler]


    def _active_profilers(self) -> list[Any]:
        """Return a snapshot list of currently registered profilers.

        Returns:
            List of active profiler objects.
        """
        with self._profiler_lock:
            return list(self._profilers)


    def _on_rpc_complete(
        self,
        worker_name: str,
        cmd: RpcCommand,
        tx_bytes: int,
        rx_bytes: int,
        resp: dict[str, Any],
    ) -> None:
        """Forward completed RPC metrics to all active profilers.

        Args:
            worker_name: Target worker name.
            cmd: RPC command name.
            tx_bytes: Request payload byte count.
            rx_bytes: Response payload byte count.
            resp: Parsed worker response dictionary.
        """
        for prof in self._active_profilers():
            prof.record_rpc(worker_name, cmd, tx_bytes, rx_bytes, resp)


    def _snapshot_tier_stats(self) -> dict[str, dict[str, int]]:
        """Poll per-worker Tier-0/Tier-1 DMA counters across the connected cluster.

        Returns:
            Mapping from worker name to cumulative eviction and promotion counters.
        """
        if self._cluster is None:
            return {}
        infos = self._cluster.info()
        out: dict[str, dict[str, int]] = {}
        for info in infos:
            name = str(info.get("name", info.get("endpoint", "worker")))
            out[name] = {
                "tier0_to_tier1_bytes": int(info.get("tier0_to_tier1_bytes", info.get("dma_evict_bytes", 0))),
                "tier1_to_tier0_bytes": int(info.get("tier1_to_tier0_bytes", info.get("dma_promote_bytes", 0))),
                "evictions": int(info.get("evictions", 0)),
                "promotions": int(info.get("promotions", 0)),
                "tier1_used": int(info.get("tier1_used", 0)),
                "tier2_used": int(info.get("tier2_used", 0)),
                "tier0_to_tier2_bytes": int(info.get("tier0_to_tier2_bytes", 0)),
                "tier1_to_tier2_bytes": int(info.get("tier1_to_tier2_bytes", 0)),
                "tier2_to_tier1_bytes": int(info.get("tier2_to_tier1_bytes", 0)),
                "tier2_to_tier0_bytes": int(info.get("tier2_to_tier0_bytes", 0)),
                "tier2_spills": int(info.get("tier2_spills", 0)),
                "tier2_promotions": int(info.get("tier2_promotions", 0)),
            }
        return out


    def _dispatch_rpc(
        self,
        items: list[tuple[int, dict[str, Any], bytes]],
        *,
        fire_and_forget: bool = False,
        op_name: str | None = None,
        call_site: CallSite | None = None,
    ) -> list[tuple[dict[str, Any], bytes]]:
        """Dispatch targeted worker RPCs either synchronously or via async enqueue.

        Args:
            items: List of ``(worker_idx, req_dict, payload_bytes)`` tuples.
            fire_and_forget: Enqueue asynchronously when ``DENSOR_ASYNC=1`` if ``True``.
            op_name: Optional ATen op name override for error attribution.
            call_site: Optional originating Python call site override.

        Returns:
            List of ``(resp, payload)`` pairs when synchronous, or ``[]`` when queued.
        """
        cluster = self._get_cluster()
        resolved_op = op_name if op_name is not None else getattr(self._tls, "current_op", None)
        resolved_site = call_site if call_site is not None else getattr(self._tls, "current_call_site", None)
        if fire_and_forget and _is_async_enabled():
            cluster.enqueue_rpc(items, op_name=resolved_op, call_site=resolved_site)
            return []
        return cluster.call_rpc(items, op_name=resolved_op, call_site=resolved_site)


    def _flush_cluster(self) -> None:
        """Drain all queued async worker RPCs and propagate any deferred errors."""
        cluster = self._cluster
        if cluster is not None:
            try:
                cluster.flush()
            except Exception:
                self._end_stage()
                raise


    def connect(
        self,
        endpoints: list[dict[str, Any]] | None = None,
        *,
        lease_ttl_s: float | None = None,
        heartbeat_interval_s: float | None = None,
        ephemeral: bool | None = None,
        wire_compress: WireCompression | str | None = None,
        wire_dtype: WireDtype | str | None = None,
        staging_pool_bytes: int | str | None = None,
        auth_token: str | None = None,
        connect_timeout: float | None = None,
        probe_timeout: float | None = None,
        reconnect_initial_s: float | None = None,
        reconnect_max_s: float | None = None,
        rejoin_listen_port: int | None = None,
    ) -> ClusterClient:
        """Connect to worker endpoints, register session lease, and start the GC sweeper.

        Args:
            endpoints: Optional explicit list of ``{"name", "host", "port"}`` dicts.
            lease_ttl_s: Optional session lease TTL in seconds.
            heartbeat_interval_s: Optional background heartbeat interval in seconds.
            ephemeral: Optional flag enabling immediate disconnect reaping.
            wire_compress: Optional wire compression mode for new worker clients.
            wire_dtype: Optional lossy wire dtype mode for new worker clients.
            staging_pool_bytes: Optional native staging buffer pool budget override.
            auth_token: Optional shared secret for worker RPC authentication.
            connect_timeout: Optional bounded TCP dial timeout in seconds.
            probe_timeout: Optional bounded liveness/``INFO`` probe timeout in seconds.
            reconnect_initial_s: Optional initial exponential reconnect backoff in seconds.
            reconnect_max_s: Optional maximum exponential reconnect backoff in seconds.
            rejoin_listen_port: Optional UDP port to listen for worker rejoin beacons
                (defaults to ``DENSOR_REJOIN_PORT`` when set and ``> 0``).

        Returns:
            Active :class:`ClusterClient` bound to the runtime.
        """
        backoff_policy: BackoffPolicy | None = (
            BackoffPolicy.from_env(initial_s=reconnect_initial_s, max_s=reconnect_max_s)
            if (reconnect_initial_s is not None or reconnect_max_s is not None)
            else None
        )
        with self._lock:
            self._closed = False
            if endpoints is not None or lease_ttl_s is not None or self._cluster is None:
                self.lease_ttl_s = _resolve_lease_ttl_s(
                    lease_ttl_s if lease_ttl_s is not None else (self.lease_ttl_s if self._cluster is not None else None)
                )
            if endpoints is not None or lease_ttl_s is not None or heartbeat_interval_s is not None or self._cluster is None:
                self.heartbeat_interval_s = _resolve_heartbeat_interval_s(
                    self.lease_ttl_s,
                    heartbeat_interval_s,
                )
            if endpoints is not None or ephemeral is not None or self._cluster is None:
                self.ephemeral = _resolve_ephemeral_session(
                    ephemeral if ephemeral is not None else (self.ephemeral if self._cluster is not None else None)
                )

            owner_pid = os.getpid()
            cluster_changed = False
            if endpoints is not None:
                if self._cluster is not None:
                    self._storages.clear()
                    if self._c_mod is not None:
                        self._c_mod.drain_freed_storage_ids()
                    self._cluster.unregister_session()
                    self._cluster.close()
                self._endpoints = endpoints
                cluster_changed = True
                self._has_pinned = False
                self._end_stage()
                self._cluster = ClusterClient(
                    endpoints,
                    rpc_observer=self._on_rpc_complete,
                    session_id=self.session_id,
                    lease_ttl_s=self.lease_ttl_s,
                    ephemeral=self.ephemeral,
                    owner_pid=owner_pid,
                    hostname=self._hostname,
                    wire_compress=wire_compress,
                    wire_dtype=wire_dtype,
                    staging_pool_bytes=staging_pool_bytes,
                    auth_token=auth_token,
                    connect_timeout=connect_timeout,
                    probe_timeout=probe_timeout,
                    backoff=backoff_policy,
                    on_node_event=self._on_node_event,
                )
            elif self._cluster is None:
                self._endpoints = discover_endpoints()
                cluster_changed = True
                self._has_pinned = False
                self._end_stage()
                self._cluster = ClusterClient(
                    self._endpoints,
                    rpc_observer=self._on_rpc_complete,
                    session_id=self.session_id,
                    lease_ttl_s=self.lease_ttl_s,
                    ephemeral=self.ephemeral,
                    owner_pid=owner_pid,
                    hostname=self._hostname,
                    wire_compress=wire_compress,
                    wire_dtype=wire_dtype,
                    staging_pool_bytes=staging_pool_bytes,
                    auth_token=auth_token,
                    connect_timeout=connect_timeout,
                    probe_timeout=probe_timeout,
                    backoff=backoff_policy,
                    on_node_event=self._on_node_event,
                )
            elif lease_ttl_s is not None or heartbeat_interval_s is not None or ephemeral is not None:
                self._cluster.lease_ttl_s = self.lease_ttl_s
                self._cluster.ephemeral = self.ephemeral
                for w in self._cluster.workers:
                    w.lease_ttl_s = self.lease_ttl_s
                    w.ephemeral = self.ephemeral
                self._cluster.register_session(best_effort=True)

            if endpoints is None and self._cluster is not None:
                if staging_pool_bytes is not None:
                    transport.configure_staging_pool(staging_pool_bytes)
                if wire_compress is not None:
                    req_compress = transport.resolve_wire_compression(wire_compress)
                    if any(w.wire_compress != req_compress for w in self._cluster.workers):
                        logger.warning(
                            "Ignoring wire_compress=%s on existing cluster connection; pass endpoints to reconnect",
                            req_compress.value,
                        )
                if wire_dtype is not None:
                    req_dtype = transport.resolve_wire_dtype(wire_dtype)
                    if any(w.wire_dtype != req_dtype for w in self._cluster.workers):
                        logger.warning(
                            "Ignoring wire_dtype=%s on existing cluster connection; pass endpoints to reconnect",
                            req_dtype.value,
                        )
                if auth_token is not None:
                    req_auth = auth_token.strip() or None
                    if any(w.auth_token != req_auth for w in self._cluster.workers):
                        logger.warning(
                            "Ignoring auth_token change on existing cluster connection; pass endpoints to reconnect",
                        )

            self._last_heartbeat_mono = time.monotonic()
            self._last_heartbeat_at = time.time()
            self._sweeper_wakeup.set()

            if not self._sweeper_started or self._sweeper_thread is None or not self._sweeper_thread.is_alive():
                self._sweeper_started = True
                t = threading.Thread(target=self._gc_sweeper_loop, name="densor-gc", daemon=True)
                self._sweeper_thread = t
                t.start()
            if self._heartbeat_thread is None or not self._heartbeat_thread.is_alive():
                self._heartbeat_thread = threading.Thread(
                    target=self._heartbeat_loop, name="densor-heartbeat", daemon=True
                )
                self._heartbeat_thread.start()
            if cluster_changed or self._p2p_controller is None or self._p2p_controller.cluster is not self._cluster:
                self._configure_p2p()
            self._ensure_rejoin_listener(rejoin_listen_port, auth_token=auth_token)
            return self._cluster

    def _on_node_event(self, event: NodeTransitionEvent) -> None:
        """React to worker state transitions outside cluster/runtime locks.

        Args:
            event: Emitted :class:`NodeTransitionEvent`.
        """
        if event.kind in (NodeEventKind.DEGRADED, NodeEventKind.REJOINED):
            # A restarted worker no longer holds its replicas.
            self._end_stage()
        if event.kind == NodeEventKind.REJOINED:
            logger.info("Worker %s (%s) rejoined; scheduling P2P reconfigure", event.worker_name, event.endpoint)
            self._schedule_p2p_reconfigure()

    def _schedule_p2p_reconfigure(self) -> None:
        """Reconfigure P2P asynchronously after a worker hot-rejoins.

        This does not take the runtime lock. ``connect()`` can hold that lock while it waits for the
        reply that caused this call.
        """
        with self._p2p_reconfig_lock:
            if self._closed or self._cluster is None:
                return
            self._p2p_reconfig_pending = True
            if self._p2p_reconfig_thread is not None and self._p2p_reconfig_thread.is_alive():
                return

            def _run_reconfig() -> None:
                while True:
                    with self._p2p_reconfig_lock:
                        if not self._p2p_reconfig_pending or self._closed:
                            self._p2p_reconfig_thread = None
                            return
                        self._p2p_reconfig_pending = False
                    try:
                        self._configure_p2p()
                    except Exception as exc:
                        logger.debug("Async P2P reconfigure after rejoin failed: %s", exc)

            thr = threading.Thread(target=_run_reconfig, name="densor-p2p-rejoin", daemon=True)
            self._p2p_reconfig_thread = thr
            thr.start()

    def _ensure_rejoin_listener(
        self,
        explicit_port: int | None,
        *,
        auth_token: str | None = None,
    ) -> None:
        """Start or stop the optional UDP rejoin beacon listener.

        Args:
            explicit_port: Explicit UDP port override (``> 0`` enables listener).
            auth_token: Optional shared secret for verifying signed beacons.
        """
        port = 0
        if explicit_port is not None:
            port = int(explicit_port)
        else:
            raw_port = os.environ.get("DENSOR_REJOIN_PORT", "").strip()
            if raw_port:
                try:
                    port = int(raw_port)
                except ValueError:
                    port = 0
        if port <= 0:
            return
        if self._rejoin_listener is not None and self._rejoin_listener.requested_port == port:
            return
        if self._rejoin_listener is not None:
            self._rejoin_listener.close()
            self._rejoin_listener = None

        resolved_token = auth_token if auth_token is not None else os.environ.get("DENSOR_AUTH_TOKEN")

        def _on_beacon(beacon: dict[str, Any], _addr: tuple[str, int]) -> None:
            """Forward a verified rejoin beacon to the active cluster client.

            Args:
                beacon: Decoded and verified beacon dictionary.
                _addr: Sender ``(ip, port)`` tuple (unused).
            """
            cluster = self._cluster
            if cluster is not None and not self._closed:
                cluster.handle_rejoin_beacon(beacon, allow_endpoint_update=False)

        listener = RejoinListener(
            on_beacon=_on_beacon,
            port=port,
            auth_token=resolved_token,
        )
        try:
            listener.start()
            self._rejoin_listener = listener
        except OSError as exc:
            logger.debug("Unable to start RejoinListener on UDP port %d: %s", port, exc)


    def _configure_p2p(self) -> p2p_mod.ControllerP2P | None:
        """Configure the P2P topology on the active cluster, falling back silently on failure.

        Returns:
            Ready :class:`ControllerP2P` instance, or ``None`` when unavailable/disabled.
        """
        cluster = self._cluster
        if cluster is None or p2p_mod.p2p_disabled():
            self._p2p_controller = None
            return None
        controller = p2p_mod.ControllerP2P(cluster)
        try:
            controller.configure()
            self._p2p_controller = controller
            cluster._p2p_controller = controller
            return controller
        except Exception as exc:
            self._p2p_controller = None
            try:
                cluster._p2p_controller = None
            except Exception:
                pass
            self._p2p_fallback_count += 1
            logger.debug("P2P topology configuration unavailable; using controller data plane: %s", exc)
            return None


    def _p2p_ready(self, workers: Iterable[int] | None = None) -> p2p_mod.ControllerP2P | None:
        """Return the configured P2P controller if it matches the active cluster.

        Args:
            workers: Optional group of workers that must not be paused after a failed transfer.

        Returns:
            Ready controller or ``None``.
        """
        controller = self._p2p_controller
        cluster = self._cluster
        if controller is None or cluster is None or controller.cluster is not cluster or not controller.ready or cluster.recorder is not None:
            return None
        if workers is not None and not controller.group_usable(frozenset(workers)):
            return None
        return controller


    def _p2p_safe_dispatch(
        self,
        jobs: list[tuple[int, dict[str, Any]]],
        *,
        ignore_pause: bool = False,
    ) -> list[dict[str, Any]]:
        """Dispatch P2P jobs with fallback accounting on failure.

        Args:
            jobs: Worker-indexed job descriptors.
            ignore_pause: Try the transfer although an earlier one failed.

        Returns:
            Per-job result dictionaries.

        Raises:
            Exception: Propagates P2P job failures to the caller.
        """
        controller = self._p2p_ready()
        if controller is None:
            raise RuntimeError("P2P controller not ready")
        group = frozenset(int(worker_idx) for worker_idx, _ in jobs)
        if not ignore_pause and not controller.group_usable(group):
            raise RuntimeError(f"P2P is paused for workers {sorted(group)} after a failed transfer")
        started_at = time.monotonic()
        try:
            results = controller.dispatch_jobs(jobs)
        except Exception as exc:
            if p2p_mod.is_link_failure(exc):
                controller.pause_group(group, started_at)
            raise
        controller.resume_group(group)
        return results


    def _free_temp_shards(self, by_worker: dict[int, list[int]], *, fire_and_forget: bool = True) -> None:
        """Schedule FREE RPCs for temporary P2P shards in worker FIFO order.

        Args:
            by_worker: Mapping from worker index to temporary shard IDs.
            fire_and_forget: Enqueue asynchronously when async dispatch is enabled.
        """
        items = [
            (w_idx, {"cmd": RpcCommand.FREE, "shard_ids": sids}, b"")
            for w_idx, sids in by_worker.items()
            if sids
        ]
        if items:
            try:
                if fire_and_forget:
                    self._dispatch_rpc(items, fire_and_forget=True, op_name="densor::p2p_free")
                else:
                    self._get_cluster().call_rpc(items, op_name="densor::p2p_free", flush_first=False)
            except Exception:
                pass


    def _get_cluster(self) -> ClusterClient:
        """Return the active :class:`ClusterClient`, connecting automatically if needed.

        Returns:
            Connected :class:`ClusterClient` instance.
        """
        if self._cluster is None:
            return self.connect()
        return self._cluster


    def send_heartbeat(self) -> int:
        """Send a session lease heartbeat to all connected workers.

        Returns:
            Number of workers acknowledging the heartbeat.
        """
        cluster = self._cluster
        if self._closed or cluster is None:
            return 0
        acked = cluster.heartbeat()
        if acked > 0:
            self._last_heartbeat_at = time.time()
        return acked


    def _gc_sweeper_loop(self) -> None:
        """Background daemon loop draining freed C++ storage IDs."""
        while not self._closed:
            self._sweeper_wakeup.wait(timeout=0.05)
            self._sweeper_wakeup.clear()
            if self._closed:
                break
            if self._cluster is not None and self._cluster.recorder is not None:
                continue
            try:
                self.sweep_freed()
            except Exception:
                pass


    def _heartbeat_loop(self) -> None:
        """Background daemon loop sending lease heartbeats and probing degraded workers.

        This is not part of the sweeper, because a ``FREE`` can wait behind a long operation. A worker
        frees all shards of a session that sends no heartbeat within its lease.
        """
        while not self._closed:
            self._heartbeat_wakeup.wait(timeout=0.05)
            self._heartbeat_wakeup.clear()
            if self._closed:
                break
            try:
                if self._cluster is not None:
                    now_mono = time.monotonic()
                    if (now_mono - self._last_heartbeat_mono) >= self.heartbeat_interval_s:
                        self._last_heartbeat_mono = now_mono
                        self.send_heartbeat()
                    if self._cluster.is_degraded():
                        self._cluster.probe_degraded(force=False)
            except Exception:
                pass


    def sweep_freed(self) -> int:
        """Drain freed storage IDs from C++ and enqueue worker ``FREE`` RPCs.

        Returns:
            Total number of worker shards scheduled for freeing.
        """
        if self._closed or self._c_mod is None or self._cluster is None:
            return 0
        freed_ids = self._c_mod.drain_freed_storage_ids()
        if not freed_ids:
            return 0

        by_worker: dict[int, list[int]] = {}
        while freed_ids:
            with self._lock:
                entries = [self._storages.pop(int(sid), None) for sid in freed_ids]
            for shards in [e.shards for e in entries if e is not None]:
                for sh in shards:
                    by_worker.setdefault(sh.worker_idx, []).append(sh.shard_id)
            # Dropping an entry also drops its replicas, so drain again.
            entries.clear()
            freed_ids = self._c_mod.drain_freed_storage_ids()

        if not by_worker:
            return 0

        cluster = self._get_cluster()
        n_workers = len(cluster.workers)
        items = [
            (w_idx, {"cmd": RpcCommand.FREE, "shard_ids": shard_ids}, b"")
            for w_idx, shard_ids in by_worker.items()
            if 0 <= w_idx < n_workers and not cluster.workers[w_idx].is_degraded()
        ]
        if not items:
            return 0
        self._dispatch_rpc(items, fire_and_forget=True, op_name="densor::gc_free")
        return sum(len(req["shard_ids"]) for _, req, _ in items)


    def shutdown(self) -> None:
        """Flush pending frees, stop the background threads, and close worker connections."""
        try:
            self.sweep_freed()
        except Exception:
            pass
        self._closed = True
        self._sweeper_started = False
        self._sweeper_wakeup.set()
        self._heartbeat_wakeup.set()
        if self._rejoin_listener is not None:
            try:
                self._rejoin_listener.close()
            except Exception:
                pass
            self._rejoin_listener = None
        try:
            if self._cluster is not None:
                self._cluster.unregister_session()
                self._cluster.close()
        except Exception:
            pass
        finally:
            if self._cluster is not None:
                try:
                    self._cluster._p2p_controller = None
                except Exception:
                    pass
            self._cluster = None
            self._p2p_controller = None
            self._storages.clear()
            self._has_pinned = False


    def _plan_shards(self, shape: tuple[int, ...], *, worker_idx: int | None = None) -> list[ShardSpec]:
        """Partition a tensor shape along dimension 0 across available workers.

        Args:
            shape: Logical tensor shape dimensions.
            worker_idx: Optional explicit worker index to pin the entire tensor as a single shard.

        Returns:
            List of :class:`ShardSpec` descriptors assigned to workers.

        Raises:
            ValueError: If ``worker_idx`` is outside ``[0, len(cluster.workers))``.
        """
        cluster = self._get_cluster()
        n_workers = len(cluster.workers)
        if worker_idx is None and (whole := self._whole_worker()) is not None:
            stage = self._stage_worker()
            worker_idx = whole if stage is None else stage
            if cluster.workers[worker_idx].is_degraded():
                worker_idx = next(iter(cluster.online_worker_indices()), worker_idx)
        if worker_idx is not None:
            if isinstance(worker_idx, bool) or worker_idx < 0 or worker_idx >= n_workers:
                raise ValueError(
                    f"worker_idx {worker_idx!r} out of range for {n_workers} connected worker(s)"
                )
            return [
                ShardSpec(
                    worker_idx=int(worker_idx),
                    shard_id=next(self._shard_counter),
                    start=0,
                    end=int(shape[0]) if len(shape) >= 1 else 0,
                )
            ]
        if len(shape) >= 1 and n_workers > 1:
            active_indices = cluster.online_worker_indices()
            if not active_indices:
                active_indices = list(range(n_workers))
            if len(active_indices) == 1:
                return [
                    ShardSpec(
                        worker_idx=active_indices[0],
                        shard_id=next(self._shard_counter),
                        start=0,
                        end=int(shape[0]),
                    )
                ]
            if shape[0] >= len(active_indices):
                total = int(shape[0])
                n_active = len(active_indices)
                base = total // n_active
                rem = total % n_active
                shards: list[ShardSpec] = []
                cursor = 0
                for pos, w_idx in enumerate(active_indices):
                    length = base + (1 if pos < rem else 0)
                    shards.append(
                        ShardSpec(
                            worker_idx=w_idx,
                            shard_id=next(self._shard_counter),
                            start=cursor,
                            end=cursor + length,
                        )
                    )
                    cursor += length
                return shards
            return [
                ShardSpec(
                    worker_idx=active_indices[0],
                    shard_id=next(self._shard_counter),
                    start=0,
                    end=int(shape[0]),
                )
            ]

        return [
            ShardSpec(
                worker_idx=0,
                shard_id=next(self._shard_counter),
                start=0,
                end=int(shape[0]) if len(shape) >= 1 else 0,
            )
        ]


    @contextmanager
    def whole_tensors(self, worker_idx: int) -> Generator[None]:
        """Keep each new tensor of this thread, and of a backward pass that it starts, on one worker.

        Use this while a model with pinned layers runs and all new tensors are its results. For
        example, a hidden state with two rows is then not split over two workers.

        Args:
            worker_idx: Worker for new tensors when no stage is active.

        Yields:
            ``None`` while the rule is active.
        """
        before = self._whole_worker()
        torch._C._stash_obj_in_tls(_WHOLE_KEY, int(worker_idx))
        try:
            yield
        finally:
            torch._C._stash_obj_in_tls(_WHOLE_KEY, before)


    def start_model_run(self, worker_idx: int) -> None:
        """Start the rule of :meth:`whole_tensors` for one call of a pinned model.

        Args:
            worker_idx: Worker of the first layers.
        """
        rules: list[tuple[bool, int | None]] = self._tls.__dict__.setdefault("model_runs", [])
        before = self._whole_worker()
        # A caller that already set the rule, such as ``densor.generate``, keeps its choice.
        own = before is None
        rules.append((own, before))
        if own:
            torch._C._stash_obj_in_tls(_WHOLE_KEY, int(worker_idx))
            # The stage of an earlier call is the worker of its last layers.
            self._tls.stage = (-1, -1)


    def move_model_run(self, worker_idx: int) -> None:
        """Use the worker of the next layers for new tensors, if a call of a pinned model set the rule.

        Args:
            worker_idx: Worker of the layers that run next.
        """
        if any(own for own, _ in getattr(self._tls, "model_runs", ())):
            torch._C._stash_obj_in_tls(_WHOLE_KEY, int(worker_idx))


    def end_model_run(self) -> None:
        """End the rule of the last :meth:`start_model_run`."""
        rules = getattr(self._tls, "model_runs", None)
        if rules:
            own, before = rules.pop()
            if own:
                torch._C._stash_obj_in_tls(_WHOLE_KEY, before)


    def clone_in_place(self, tensor: torch.Tensor) -> torch.Tensor:
        """Copy a tensor on the worker that has it.

        A new tensor usually goes to the worker of the last pinned operation. That is the wrong worker for
        the cache of an earlier layer.

        Args:
            tensor: Densor tensor to copy.

        Returns:
            Copy on the same worker, or a normal copy if several workers have the tensor.
        """
        shards = self._get_entry(tensor).shards
        if len(shards) != 1:
            return tensor.clone()
        worker = int(shards[0].worker_idx)
        before = getattr(self._tls, "stage", None)
        self._set_stage(worker)
        try:
            with self.whole_tensors(worker):
                return tensor.clone()
        finally:
            if before is None:
                del self._tls.stage
            else:
                self._tls.stage = before

    def _whole_worker(self) -> int | None:
        """Return the worker that :meth:`whole_tensors` set for this thread.

        Autograd runs a backward pass in its own thread. It copies the thread state of PyTorch from the thread
        that starts the pass, but not a ``threading.local``. So the rule is in the state of PyTorch.

        Returns:
            Worker index, or ``None`` when no rule is active.
        """
        return torch._C._get_obj_in_tls(_WHOLE_KEY) if torch._C._is_key_in_tls(_WHOLE_KEY) else None


    def _stage_worker(self) -> int | None:
        """Return the worker of the last pinned operation in this thread.

        Returns:
            Worker index, or ``None`` when no stage is active or its worker is unreachable.
        """
        epoch, stage = getattr(self._tls, "stage", (-1, -1))
        cluster = self._cluster
        if (
            epoch != self._stage_epoch
            or cluster is None
            or stage >= len(cluster.workers)
            or cluster.workers[stage].is_degraded()
        ):
            return None
        return int(stage)


    def _set_stage(self, worker_idx: int) -> None:
        """Record the worker of a pinned operation for this thread.

        Args:
            worker_idx: Worker that holds the pinned tensor.
        """
        self._tls.stage = (self._stage_epoch, int(worker_idx))


    def _end_stage(self) -> None:
        """End the stage of every thread and drop all replicas.

        This runs when the controller reads a value, when an operation fails, and on a new connection.
        A worker can report a failed upload late, so no replica is kept after an error.
        """
        with self._replica_lock:
            self._stage_epoch += 1
            refs, self._replicated = self._replicated, []
            for ref in refs:
                entry = ref()
                if entry is not None:
                    entry.replicas.clear()


    def _check_async_failures(self) -> None:
        """End the stage when a queued command has failed since the last call.

        The failed command can be the upload of a replica. Its error can surface in any call that
        waits for the workers, so this check does not depend on that call.
        """
        cluster = self._cluster
        failures = sum(w.async_failures for w in cluster.workers) if cluster is not None else 0
        if failures != self._seen_async_failures:
            self._seen_async_failures = failures
            self._end_stage()


    def _note_write(self, entry: StorageEntry) -> None:
        """Drop the replicas of a storage because its values change.

        Args:
            entry: Storage entry that an operation writes.
        """
        with self._replica_lock:
            entry.writes += 1
            entry.replicas.clear()


    def _plan_new_tensor(self, shape: tuple[int, ...]) -> list[ShardSpec]:
        """Plan the shards of a new tensor during a stage.

        A tensor that is split by default stays split, so that a large user tensor or optimizer
        state does not fill one worker. A tensor with one shard goes to the stage worker.

        Args:
            shape: Logical tensor shape.

        Returns:
            Planned shard descriptors.
        """
        shards = self._plan_shards(shape)
        stage = self._stage_worker()
        if stage is not None and len(shards) == 1:
            shards[0].worker_idx = stage
        return shards


    def _register_entry(
        self,
        storage_id: int,
        shape: tuple[int, ...],
        dtype_name: str,
        shards: list[ShardSpec],
        *,
        placement: str | None = None,
    ) -> StorageEntry:
        """Register or replace a :class:`StorageEntry`, freeing any previous shards.

        Args:
            storage_id: Unique C++ ``DensorStorageMeta`` identifier.
            shape: Base tensor shape.
            dtype_name: Wire dtype name string.
            shards: Planned list of worker shards.
            placement: Optional explicit placement label (for example ``"Worker(w0)"``).

        Returns:
            Registered :class:`StorageEntry` record.
        """
        nbytes = _num_elements(shape) * _dtype_nbytes(dtype_name)
        resolved_placement = placement if placement is not None else ("Shard(dim=0)" if len(shards) > 1 else "Single")
        entry = StorageEntry(
            storage_id=storage_id,
            base_shape=shape,
            dtype_name=dtype_name,
            shards=shards,
            nbytes=nbytes,
            placement=resolved_placement,
            session_id=self.session_id,
            created_at=time.time(),
        )
        if entry.pinned:
            self._has_pinned = True
        old_entry: StorageEntry | None = None
        with self._lock:
            old_entry = self._storages.get(storage_id)
            self._storages[storage_id] = entry

        if old_entry is not None and old_entry.shards:
            by_worker: dict[int, list[int]] = {}
            for sh in old_entry.shards:
                by_worker.setdefault(sh.worker_idx, []).append(sh.shard_id)
            items = [
                (w_idx, {"cmd": RpcCommand.FREE, "shard_ids": sids}, b"")
                for w_idx, sids in by_worker.items()
            ]
            self._dispatch_rpc(items, fire_and_forget=True, op_name="densor::rebind_free")

        return entry


    def _shard_shape(self, base_shape: tuple[int, ...], shard: ShardSpec) -> tuple[int, ...]:
        """Compute the local tensor shape for a single worker shard.

        Args:
            base_shape: Full logical storage shape.
            shard: Target :class:`ShardSpec`.

        Returns:
            Shard-local shape tuple.
        """
        if len(base_shape) == 0:
            return ()
        return (shard.end - shard.start,) + base_shape[1:]


    def _wire_bytes_snapshot(self) -> tuple[int, int]:
        """Snapshot cumulative ``(tx_bytes, rx_bytes)`` from the active cluster client.

        Returns:
            Tuple of transmitted and received byte totals.
        """
        cluster = self._cluster
        if cluster is None:
            return 0, 0
        return cluster.wire_bytes_total()


    def _evictions_snapshot(self) -> int:
        """Snapshot cumulative client-observed worker eviction count.

        Returns:
            Sum of ``evictions_observed`` across connected workers.
        """
        cluster = self._cluster
        if cluster is None:
            return 0
        return sum(w.evictions_observed for w in cluster.workers)


    def _record_op(
        self,
        *,
        op_name: str,
        overload_name: str,
        path: OpPath,
        t0: float,
        tx0: int,
        rx0: int,
        ev0: int,
        input_shapes: list[str],
        output_shape: list[str],
        dtype_name: str | None,
        error: str | None = None,
    ) -> None:
        """Append a completed ATen operation record to the dashboard ring buffer.

        Args:
            op_name: Base ATen operation name.
            overload_name: Overload name string.
            path: Execution path (``"native"`` or ``"cpu_fallback"``).
            t0: Monotonic start timestamp from ``time.perf_counter()``.
            tx0: Baseline transmitted bytes before the op.
            rx0: Baseline received bytes before the op.
            ev0: Baseline observed eviction count before the op.
            input_shapes: Summarized input tensor shape/device strings.
            output_shape: Summarized output tensor shape/device strings.
            dtype_name: Primary wire dtype name if known.
            error: Optional formatted error string when the op raised.
        """
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        tx1, rx1 = self._wire_bytes_snapshot()
        ev1 = self._evictions_snapshot()
        tx_delta = max(0, tx1 - tx0)
        rx_delta = max(0, rx1 - rx0)
        wire_delta = tx_delta + rx_delta
        ev_delta = max(0, ev1 - ev0)
        full_op = f"{op_name}.{overload_name}" if overload_name and overload_name != "default" else op_name
        entry = {
            "seq": next(self._op_seq),
            "timestamp": time.time(),
            "op": op_name,
            "overload": overload_name or "default",
            "full_op": full_op,
            "path": path,
            "latency_ms": latency_ms,
            "wire_bytes": wire_delta,
            "tx_bytes": tx_delta,
            "rx_bytes": rx_delta,
            "evictions": ev_delta,
            "input_shapes": input_shapes,
            "output_shape": output_shape,
            "dtype": dtype_name,
            "session_id": self.session_id,
            "error": error,
        }
        with self._op_lock:
            self._op_history.append(entry)
            self._op_stats["total"] += 1
            if path == OpPath.NATIVE:
                self._op_stats["native"] += 1
            else:
                self._op_stats["cpu_fallback"] += 1
            self._op_stats["wire_bytes_total"] += wire_delta
            self._op_stats["evictions_total"] += ev_delta


    def _alloc_shards(self, storage_id: int, shape: tuple[int, ...], dtype_name: str, shards: list[ShardSpec]) -> None:
        """Ask the workers to allocate uninitialized shards.

        Args:
            storage_id: Storage that owns the shards.
            shape: Base shape of the storage.
            dtype_name: Wire dtype name.
            shards: Planned shards.
        """
        call_site = getattr(self._tls, "current_call_site", None)
        if call_site is None and is_debug_enabled():
            call_site = capture_call_site()

        owner_pid = os.getpid()
        items = []
        for sh in shards:
            sh_shape = list(self._shard_shape(shape, sh))
            items.append(
                (
                    sh.worker_idx,
                    {
                        "cmd": RpcCommand.ALLOC_EMPTY,
                        "shard_id": sh.shard_id,
                        "shape": sh_shape,
                        "dtype": dtype_name,
                        "storage_id": storage_id,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": sh.start,
                        "end": sh.end,
                    },
                    b"",
                )
            )
        self._dispatch_rpc(items, fire_and_forget=True, op_name="aten::empty", call_site=call_site)


    def on_alloc(self, storage_id: int, shape: list[int], dtype_name: str) -> None:
        """Handle C++ PrivateUse1 tensor allocation callbacks by provisioning shards.

        Args:
            storage_id: Unique storage identifier assigned by ``csrc/densor_backend.cpp``.
            shape: Requested tensor shape dimensions.
            dtype_name: Requested wire dtype name.
        """
        t0 = time.perf_counter()
        tx0, rx0 = self._wire_bytes_snapshot()
        ev0 = self._evictions_snapshot()
        err: str | None = None
        shape_t = tuple(int(d) for d in shape)
        try:
            self.sweep_freed()
            shards = self._plan_new_tensor(shape_t)
            self._register_entry(int(storage_id), shape_t, dtype_name, shards)

            self._alloc_shards(int(storage_id), shape_t, dtype_name, shards)
            if self._has_pinned:
                self._tls.new_storages = {*getattr(self._tls, "new_storages", ()), int(storage_id)}
        except Exception as exc:
            self._end_stage()
            err = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            dims = ",".join(str(d) for d in shape_t)
            self._record_op(
                op_name="densor::alloc",
                overload_name="default",
                path=OpPath.NATIVE,
                t0=t0,
                tx0=tx0,
                rx0=rx0,
                ev0=ev0,
                input_shapes=[],
                output_shape=[f"[{dims}]@densor"],
                dtype_name=dtype_name,
                error=err,
            )


    def _get_entry(self, t: torch.Tensor) -> StorageEntry:
        """Look up the :class:`StorageEntry` backing densor tensor ``t``.

        Args:
            t: Densor tensor to resolve.

        Returns:
            Registered :class:`StorageEntry`.

        Raises:
            KeyError: If ``t``'s storage ID is unknown to this runtime.
        """
        sid = int(self._c_mod.storage_id(t))
        with self._lock:
            entry = self._storages.get(sid)
        if entry is None:
            raise KeyError(f"Unknown densor storage_id={sid}")
        return entry


    def _is_base_view(self, t: torch.Tensor, entry: StorageEntry) -> bool:
        """Return whether ``t`` is an un-strided, full-storage view of ``entry``.

        Args:
            t: Densor tensor to inspect.
            entry: Backing :class:`StorageEntry`.

        Returns:
            ``True`` when ``t`` matches ``entry``'s shape, offset 0, contiguity, and dtype.
        """
        return bool(
            tuple(t.shape) == entry.base_shape
            and int(t.storage_offset()) == 0
            and t.is_contiguous()
            and dtype_to_name(t.dtype) == entry.dtype_name
        )


    def _gather_base_cpu(self, entry: StorageEntry) -> torch.Tensor:
        """Fetch all shards of ``entry`` from workers and concatenate on CPU.

        Args:
            entry: Storage entry to gather.

        Returns:
            Contiguous CPU tensor containing the full storage contents.
        """
        items = [
            (sh.worker_idx, {"cmd": RpcCommand.GET, "shard_id": sh.shard_id}, b"")
            for sh in entry.shards
        ]
        results = self._dispatch_rpc(items, fire_and_forget=False)
        for sh, (resp, _) in zip(entry.shards, results, strict=True):
            if "tier" in resp:
                sh.tier = MemoryTier(resp["tier"])
        if len(results) == 1:
            resp, raw = results[0]
            return unpack_tensor(raw, resp["shape"], resp["dtype"])
        parts = [unpack_tensor(raw, resp["shape"], resp["dtype"]) for resp, raw in results]
        return torch.cat(parts, dim=0)


    def _gather_corner_cpu(
        self,
        t: torch.Tensor,
        edgeitems: int,
    ) -> tuple[torch.Tensor | None, Any, StorageEntry, dict[int, MemoryTier]]:
        """Fetch only edge/corner elements of ``t`` for fast ``print()`` formatting.

        Args:
            t: Target densor tensor.
            edgeitems: Requested number of edge items per summarized axis.

        Returns:
            Tuple of ``(corner_cpu_tensor_or_none, corner_plan, entry, fetched_tiers)``.
        """
        self._flush_cluster()
        entry = self._get_entry(t)
        plan = compute_corner_plan(tuple(t.shape), edgeitems)
        if plan.summary_only:
            return None, plan, entry, {}

        if self._is_base_view(t, entry):
            if len(t.shape) == 0:
                return self._gather_base_cpu(entry), plan, entry, {sh.shard_id: sh.tier for sh in entry.shards}
            dim0_spans = plan.dim_spans[0]
            tail_ranges = [[list(sp) for sp in spans] for spans in plan.dim_spans[1:]]
            items: list[tuple[int, dict[str, Any], bytes]] = []
            touched_shards: list[ShardSpec] = []
            for sh in entry.shards:
                local_spans: list[list[int]] = []
                for g_start, g_len in dim0_spans:
                    g_end = g_start + g_len
                    ov_start = max(g_start, sh.start)
                    ov_end = min(g_end, sh.end)
                    if ov_end > ov_start:
                        local_spans.append([ov_start - sh.start, ov_end - ov_start])
                if local_spans:
                    touched_shards.append(sh)
                    items.append(
                        (
                            sh.worker_idx,
                            {
                                "cmd": RpcCommand.GET_SLICE,
                                "shard_id": sh.shard_id,
                                "ranges": [local_spans] + tail_ranges,
                            },
                            b"",
                        )
                    )
            results = self._dispatch_rpc(items, fire_and_forget=False, op_name="densor::print_slice")
            fetched_tiers: dict[int, MemoryTier] = {}
            parts: list[torch.Tensor] = []
            for sh, (resp, raw) in zip(touched_shards, results, strict=True):
                tier = MemoryTier(resp["tier"]) if "tier" in resp else sh.tier
                sh.tier = tier
                fetched_tiers[sh.shard_id] = tier
                parts.append(unpack_tensor(raw, resp["shape"], resp["dtype"]))
            corner = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            return corner, plan, entry, fetched_tiers

        # General strided / transposed / sliced view: fetch exact corner flat offsets per shard
        dim_indices = [
            [idx for start, length in spans for idx in range(start, start + length)]
            for spans in plan.dim_spans
        ]
        strides = tuple(int(s) for s in t.stride())
        base_off = int(t.storage_offset())
        t_elem_size = t.element_size()
        base_elem_size = _dtype_nbytes(entry.dtype_name)
        same_dtype = dtype_to_name(t.dtype) == entry.dtype_name
        row_elems = _num_elements(entry.base_shape[1:]) if len(entry.base_shape) > 1 else 1

        by_shard: dict[int, tuple[ShardSpec, list[int], dict[int, int]]] = {}
        ordered_refs: list[tuple[int, int]] = []
        can_use_flat = True
        for coords in itertools.product(*dim_indices):
            storage_off = base_off + sum(c * s for c, s in zip(coords, strides, strict=True))
            if same_dtype:
                global_row = 0 if len(entry.base_shape) == 0 else storage_off // row_elems
                target_sh = _find_shard_for_row(entry.shards, global_row)
                local_off = storage_off if len(entry.base_shape) == 0 else storage_off - target_sh.start * row_elems
            else:
                byte_off = storage_off * t_elem_size
                row_bytes = row_elems * base_elem_size
                global_row = 0 if len(entry.base_shape) == 0 else byte_off // row_bytes
                target_sh = _find_shard_for_row(entry.shards, global_row)
                local_byte_off = byte_off if len(entry.base_shape) == 0 else byte_off - target_sh.start * row_bytes
                if local_byte_off < 0 or local_byte_off % t_elem_size != 0:
                    can_use_flat = False
                    break
                local_off = local_byte_off // t_elem_size

            bucket = by_shard.get(target_sh.shard_id)
            if bucket is None:
                bucket = (target_sh, [], {})
                by_shard[target_sh.shard_id] = bucket
            _, unique_offs, off_to_idx = bucket
            if local_off not in off_to_idx:
                off_to_idx[local_off] = len(unique_offs)
                unique_offs.append(local_off)
            ordered_refs.append((target_sh.shard_id, off_to_idx[local_off]))

        if not can_use_flat:
            cpu_val = self._gather_cpu_tensor(t)
            sub = cpu_val
            for d, spans in enumerate(plan.dim_spans):
                if len(spans) == 1:
                    sub = sub.narrow(d, spans[0][0], spans[0][1])
                else:
                    sub = torch.cat([sub.narrow(d, s, span_len) for s, span_len in spans], dim=d)
            return sub, plan, entry, {sh.shard_id: sh.tier for sh in entry.shards}

        shard_list = list(by_shard.values())
        items = []
        for sh, unique_offs, _ in shard_list:
            req: dict[str, Any] = {
                "cmd": RpcCommand.GET_SLICE,
                "shard_id": sh.shard_id,
                "flat_offsets": unique_offs,
            }
            if not same_dtype:
                req["view_dtype"] = dtype_to_name(t.dtype)
            items.append((sh.worker_idx, req, b""))

        results = self._dispatch_rpc(items, fire_and_forget=False, op_name="densor::print_slice")
        fetched_tiers: dict[int, MemoryTier] = {}
        shard_vecs: dict[int, list[Any]] = {}
        for (sh, _, _), (resp, raw) in zip(shard_list, results, strict=True):
            tier = MemoryTier(resp["tier"]) if "tier" in resp else sh.tier
            sh.tier = tier
            fetched_tiers[sh.shard_id] = tier
            vec = unpack_tensor(raw, resp["shape"], resp["dtype"])
            shard_vecs[sh.shard_id] = vec.tolist()

        flat_vals = [shard_vecs[sid][pos] for sid, pos in ordered_refs]
        corner = torch.tensor(flat_vals, dtype=t.dtype).reshape(plan.corner_shape)
        return corner, plan, entry, fetched_tiers


    def _gather_cpu_tensor(self, t: torch.Tensor) -> torch.Tensor:
        """Gather a densor tensor (including strided/cast views) onto controller CPU.

        Args:
            t: Densor tensor or view to materialize on CPU.

        Returns:
            CPU tensor matching ``t``'s shape, strides, and dtype.
        """
        self._flush_cluster()
        entry = self._get_entry(t)
        base_cpu = self._gather_base_cpu(entry)
        if self._is_base_view(t, entry):
            return base_cpu
        # View may interpret raw storage with matching or reinterpreted dtype
        return cast_storage(base_cpu, t.dtype).as_strided(tuple(t.size()), tuple(t.stride()), int(t.storage_offset()))


    def _scatter_base_cpu(self, entry: StorageEntry, cpu_tensor: torch.Tensor) -> None:
        """Upload slices of a contiguous CPU tensor to all shards of ``entry``.

        Args:
            entry: Destination :class:`StorageEntry`.
            cpu_tensor: Source CPU tensor matching ``entry.base_shape``.
        """
        self._note_write(entry)
        src = cpu_tensor.detach().to(Backend.CPU).contiguous()
        owner_pid = os.getpid()
        if len(entry.shards) == 1:
            sh = entry.shards[0]
            raw = pack_tensor_payload(src, copy=True)
            self._dispatch_rpc(
                [
                    (
                        sh.worker_idx,
                        {
                            "cmd": RpcCommand.PUT,
                            "shard_id": sh.shard_id,
                            "shape": list(src.shape),
                            "dtype": dtype_to_name(src.dtype),
                            "storage_id": entry.storage_id,
                            "session_id": self.session_id,
                            "owner_pid": owner_pid,
                            "start": sh.start,
                            "end": sh.end,
                        },
                        raw,
                    )
                ],
                fire_and_forget=True,
            )
            return

        items = []
        for sh in entry.shards:
            sl = src[sh.start : sh.end]
            raw = pack_tensor_payload(sl, copy=True)
            items.append(
                (
                    sh.worker_idx,
                    {
                        "cmd": RpcCommand.PUT,
                        "shard_id": sh.shard_id,
                        "shape": list(sl.shape),
                        "dtype": dtype_to_name(sl.dtype),
                        "storage_id": entry.storage_id,
                        "session_id": self.session_id,
                        "owner_pid": owner_pid,
                        "start": sh.start,
                        "end": sh.end,
                    },
                    raw,
                )
            )
        self._dispatch_rpc(items, fire_and_forget=True)


    def _wrap_shards(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        shards: list[ShardSpec],
        *,
        placement: str | None = None,
    ) -> torch.Tensor:
        """Create a Python densor tensor bound to existing worker ``shards``.

        Args:
            shape: Logical tensor shape.
            dtype: Tensor scalar dtype.
            shards: Worker shard descriptors backing the new tensor.
            placement: Optional explicit placement label (for example ``"Worker(w0)"``).

        Returns:
            Newly created ``densor`` tensor.
        """
        t = self._c_mod.make_empty_unmaterialized(list(shape), dtype)
        sid = int(self._c_mod.storage_id(t))
        self._register_entry(sid, shape, dtype_to_name(dtype), shards, placement=placement)
        return t


    def get_tensor_worker_idx(self, tensor: torch.Tensor) -> int | None:
        """Return the pinned worker index for a single-worker-pinned densor tensor.

        Args:
            tensor: Target tensor to inspect.

        Returns:
            Integer worker index when ``tensor`` is pinned to one worker, otherwise ``None``.
        """
        if tensor.device.type != Backend.DENSOR or self._c_mod is None:
            return None
        try:
            sid = int(self._c_mod.storage_id(tensor))
        except Exception:
            return None
        with self._lock:
            entry = self._storages.get(sid)
        if entry is None or len(entry.shards) != 1:
            return None
        if entry.placement.startswith("Worker("):
            return int(entry.shards[0].worker_idx)
        return None


    def _wrap_cpu_tensor(self, cpu_tensor: torch.Tensor) -> torch.Tensor:
        """Allocate shards for a CPU tensor and scatter its contents to workers.

        Args:
            cpu_tensor: Source CPU tensor to upload.

        Returns:
            Newly provisioned ``densor`` tensor.
        """
        src = cpu_tensor.detach().to(Backend.CPU).contiguous()
        shape_t = tuple(int(d) for d in src.shape)
        shards = self._plan_shards(shape_t)
        t = self._wrap_shards(shape_t, src.dtype, shards)
        entry = self._get_entry(t)
        self._scatter_base_cpu(entry, src)
        return t


    def _make_matching_shards(self, ref_entry: StorageEntry) -> list[ShardSpec]:
        """Create fresh shard IDs mirroring the worker partitioning of ``ref_entry``.

        Args:
            ref_entry: Reference :class:`StorageEntry` whose row split is copied.

        Returns:
            List of new :class:`ShardSpec` objects with unique shard IDs.
        """
        return [
            ShardSpec(
                worker_idx=sh.worker_idx,
                shard_id=next(self._shard_counter),
                start=sh.start,
                end=sh.end,
            )
            for sh in ref_entry.shards
        ]


    def _make_shards_from_views(self, views: list[dict[str, Any]]) -> list[ShardSpec]:
        """Create fresh shard IDs matching the logical ``[start, end)`` split of ``views``.

        Args:
            views: Per-shard view descriptors returned by :meth:`_resolve_shard_views`.

        Returns:
            List of new :class:`ShardSpec` descriptors for an output tensor.
        """
        return [
            ShardSpec(
                worker_idx=int(v["shard"].worker_idx),
                shard_id=next(self._shard_counter),
                start=int(v["start"]),
                end=int(v["end"]),
            )
            for v in views
        ]


    def _shards_match_split(self, a_shards: list[ShardSpec], b_shards: list[ShardSpec]) -> bool:
        """Return whether two shard plans cover identical worker indices and row ranges.

        Args:
            a_shards: First shard plan.
            b_shards: Second shard plan.

        Returns:
            ``True`` if every shard pair matches in worker index and ``[start, end)``.
        """
        return len(a_shards) == len(b_shards) and all(
            sa.worker_idx == sb.worker_idx and sa.start == sb.start and sa.end == sb.end
            for sa, sb in zip(a_shards, b_shards, strict=True)
        )


    def _views_match_split(self, a_views: list[dict[str, Any]], b_views: list[dict[str, Any]]) -> bool:
        """Return whether two resolved view lists align on worker indices and logical ranges.

        Args:
            a_views: First resolved shard-view list.
            b_views: Second resolved shard-view list.

        Returns:
            ``True`` if every pair targets the same worker and ``[start, end)`` span.
        """
        return len(a_views) == len(b_views) and all(
            int(va["shard"].worker_idx) == int(vb["shard"].worker_idx)
            and int(va["start"]) == int(vb["start"])
            and int(va["end"]) == int(vb["end"])
            for va, vb in zip(a_views, b_views, strict=True)
        )


    def _shards_match_views_split(self, ref_views: list[dict[str, Any]], out_shards: list[ShardSpec]) -> bool:
        """Return whether ``out_shards`` matches the worker and logical range split of ``ref_views``.

        Args:
            ref_views: Resolved reference shard-view descriptors.
            out_shards: Candidate output :class:`ShardSpec` list.

        Returns:
            ``True`` when worker indices and ``[start, end)`` spans match elementwise.
        """
        return len(ref_views) == len(out_shards) and all(
            int(v["shard"].worker_idx) == sh.worker_idx
            and int(v["start"]) == sh.start
            and int(v["end"]) == sh.end
            for v, sh in zip(ref_views, out_shards, strict=True)
        )


    def _resolve_shard_views(self, t: torch.Tensor) -> list[dict[str, Any]] | None:
        """Map a densor tensor or shard-local view onto per-worker shard view specs.

        Supports base tensors, arbitrary views on single-shard tensors, contiguous
        multi-shard reshapes whose shard boundaries align with new dim-0 rows, and
        multi-shard strided views (e.g., ``qkv.view(B, S, 3, H, Dh).unbind(2).transpose(1, 2)``)
        where every dim-0 slice resides wholly within a single shard.

        Args:
            t: Densor tensor or view to inspect.

        Returns:
            List of ``{"shard", "view", "start", "end"}`` dicts, or ``None`` if the
            view crosses worker shard boundaries or reinterprets storage dtype.
        """
        entry = self._rebind_if_resized(t, self._get_entry(t))
        if dtype_to_name(t.dtype) != entry.dtype_name:
            return self._resolve_cast_views(t, entry)

        t_shape = tuple(int(d) for d in t.shape)
        t_strides = tuple(int(s) for s in t.stride())
        t_offset = int(t.storage_offset())
        is_contig = bool(t.is_contiguous())

        # Case 1: un-strided base view
        if t_shape == entry.base_shape and t_offset == 0 and is_contig:
            return [
                {"shard": sh, "view": None, "start": sh.start, "end": sh.end}
                for sh in entry.shards
            ]

        # Case 2: single-shard storage supports any local reshape/stride/slice
        if len(entry.shards) == 1:
            sh = entry.shards[0]
            local_start = 0
            local_end = int(t_shape[0]) if len(t_shape) >= 1 else 0
            return [
                {
                    "shard": sh,
                    "view": {"shape": list(t_shape), "stride": list(t_strides), "offset": t_offset},
                    "start": local_start,
                    "end": local_end,
                }
            ]

        # Case 3: contiguous multi-shard reshape with aligned dim-0 element counts
        if (
            t_offset == 0
            and is_contig
            and len(t_shape) >= 1
            and len(entry.base_shape) >= 1
            and _num_elements(t_shape) == _num_elements(entry.base_shape)
        ):
            base_row_elems = _num_elements(entry.base_shape[1:])
            new_row_elems = _num_elements(t_shape[1:])
            if new_row_elems > 0 and base_row_elems > 0:
                aligned = all(((sh.end - sh.start) * base_row_elems) % new_row_elems == 0 for sh in entry.shards)
                if aligned:
                    out_views: list[dict[str, Any]] = []
                    cursor = 0
                    for sh in entry.shards:
                        local_rows = ((sh.end - sh.start) * base_row_elems) // new_row_elems
                        out_views.append(
                            {
                                "shard": sh,
                                "view": {"shape": [local_rows, *t_shape[1:]], "stride": None, "offset": 0},
                                "start": cursor,
                                "end": cursor + local_rows,
                            }
                        )
                        cursor += local_rows
                    if cursor == t_shape[0]:
                        return out_views

        # Case 4: strided multi-shard view where each dim-0 slice stays within one shard
        if len(t_shape) >= 1 and len(entry.base_shape) >= 1 and t_shape[0] > 0:
            base_row_elems = _num_elements(entry.base_shape[1:])
            s0 = t_strides[0]
            if base_row_elems > 0 and s0 > 0 and s0 % base_row_elems == 0:
                min_tail = 0
                max_tail = 0
                for d_sz, d_st in zip(t_shape[1:], t_strides[1:], strict=True):
                    if d_sz <= 0:
                        return None
                    if d_sz > 1:
                        span = (d_sz - 1) * d_st
                        if d_st >= 0:
                            max_tail += span
                        else:
                            min_tail += span
                if t_offset + min_tail < 0:
                    return None
                out_views = []
                cursor = 0
                for sh in entry.shards:
                    if cursor >= t_shape[0]:
                        break
                    lo = sh.start * base_row_elems
                    hi = sh.end * base_row_elems
                    if hi <= lo:
                        continue
                    elem_min = t_offset + cursor * s0 + min_tail
                    elem_max = t_offset + cursor * s0 + max_tail
                    if elem_min < lo or elem_max >= hi:
                        continue
                    rem_elems = (hi - 1) - elem_max
                    count = min(t_shape[0] - cursor, 1 + rem_elems // s0)
                    local_offset = (t_offset + cursor * s0) - lo
                    out_views.append(
                        {
                            "shard": sh,
                            "view": {"shape": [count, *t_shape[1:]], "stride": list(t_strides), "offset": local_offset},
                            "start": cursor,
                            "end": cursor + count,
                        }
                    )
                    cursor += count
                if cursor == t_shape[0]:
                    return out_views

        # Case 5: arbitrary view contained wholly within a single shard's storage span
        if len(entry.shards) > 1 and len(entry.base_shape) >= 1 and all(d > 0 for d in t_shape):
            base_row_elems = _num_elements(entry.base_shape[1:])
            if base_row_elems > 0:
                min_span = 0
                max_span = 0
                for d_sz, d_st in zip(t_shape, t_strides, strict=True):
                    if d_sz > 1:
                        span = (d_sz - 1) * d_st
                        if d_st >= 0:
                            max_span += span
                        else:
                            min_span += span
                elem_min = t_offset + min_span
                elem_max = t_offset + max_span
                if elem_min >= 0:
                    for sh in entry.shards:
                        lo = sh.start * base_row_elems
                        hi = sh.end * base_row_elems
                        if hi > lo and elem_min >= lo and elem_max < hi:
                            return [
                                {
                                    "shard": sh,
                                    "view": {
                                        "shape": list(t_shape),
                                        "stride": list(t_strides),
                                        "offset": t_offset - lo,
                                    },
                                    "start": 0,
                                    "end": int(t_shape[0]) if len(t_shape) >= 1 else 0,
                                }
                            ]

        return None


    def _resolve_cast_views(self, t: torch.Tensor, entry: StorageEntry) -> list[dict[str, Any]] | None:
        """Map a view with another number type, such as ``torch.view_as_complex(x)``, onto the shards.

        Args:
            t: View whose number type is not the one of its storage.
            entry: Storage of the view.

        Returns:
            The same form as :meth:`_resolve_shard_views`, with the number type in each view, or ``None``.
        """
        shape, name = [int(d) for d in t.shape], dtype_to_name(t.dtype)
        if len(entry.shards) == 1:
            view = {"shape": shape, "stride": [int(s) for s in t.stride()], "offset": int(t.storage_offset()), "dtype": name}
            return [{"shard": entry.shards[0], "view": view, "start": 0, "end": shape[0] if shape else 0}]
        same_rows = bool(shape) and shape[0] == entry.base_shape[0] and int(t.storage_offset()) == 0 and t.is_contiguous()
        if not same_rows or t.numel() * t.element_size() != _num_elements(entry.base_shape) * _dtype_nbytes(entry.dtype_name):
            return None
        return [
            {
                "shard": sh,
                "view": {"shape": [sh.end - sh.start, *shape[1:]], "stride": None, "offset": 0, "dtype": name},
                "start": sh.start,
                "end": sh.end,
            }
            for sh in entry.shards
        ]


    def _materialize_densor(self, t: torch.Tensor) -> torch.Tensor:
        """Gather a cross-shard densor view and wrap it as a fresh contiguous densor tensor.

        Args:
            t: Source densor tensor or non-shard-aligned view.

        Returns:
            Contiguous densor tensor with standard dim-0 shard placement.
        """
        return self._wrap_cpu_tensor(self._gather_cpu_tensor(t).contiguous())


    def _resolve_transposed_2d_shard_views(self, t: torch.Tensor) -> list[dict[str, Any]] | None:
        """Resolve a 2-D transposed densor view whose original dim-0 is sharded across workers.

        Args:
            t: Candidate 2-D densor tensor (e.g. ``x.t()`` in linear backward).

        Returns:
            Resolved shard views of ``t.transpose(0, 1)``, or ``None`` if incompatible.
        """
        if t.ndim != 2:
            return None
        return self._resolve_shard_views(t.transpose(0, 1))


    @staticmethod
    def _can_broadcast_small(
        target_shape: tuple[int, ...],
        small: torch.Tensor,
        *,
        allow_expand_trailing: bool = False,
    ) -> bool:
        """Return whether ``small`` broadcasts cleanly across every dim-0 shard of ``target_shape``.

        Args:
            target_shape: Full logical shape of the sharded operand.
            small: Candidate scalar or trailing-axis broadcast tensor.
            allow_expand_trailing: When ``True``, allow ``small`` to expand size-1 trailing
                dimensions of ``target_shape`` (while still never expanding dim 0).

        Returns:
            ``True`` when ``small`` has a single value along dim 0 (or lower rank) and
            broadcasts against ``target_shape``.
        """
        s_shape = tuple(int(d) for d in small.shape)
        if small.numel() == 1 and len(s_shape) <= len(target_shape):
            return True
        if len(s_shape) > len(target_shape):
            return False
        if len(s_shape) == len(target_shape) and len(s_shape) > 0 and s_shape[0] != 1:
            if small.stride()[0] != 0:
                return False
        if allow_expand_trailing:
            return all(
                sd == 1 or td == 1 or sd == td
                for td, sd in zip(reversed(target_shape), reversed(s_shape), strict=False)
            )
        return all(sd == 1 or sd == td for td, sd in zip(reversed(target_shape), reversed(s_shape), strict=False))


    def _rebind_if_resized(self, t: torch.Tensor, entry: StorageEntry) -> StorageEntry:
        """Sync ``StorageEntry`` metadata/shards when C++ ``densor_resize_`` grew a contiguous base tensor.

        Args:
            t: Densor tensor that may have been resized in C++.
            entry: Existing :class:`StorageEntry` for ``t``.

        Returns:
            Updated or original :class:`StorageEntry`.
        """
        # Without the element check, a view of an empty tensor would get shards that no worker knows.
        if (
            t.numel() > 0
            and int(t.storage_offset()) == 0
            and bool(t.is_contiguous())
            and tuple(int(d) for d in t.shape) != entry.base_shape
            and (t.numel() * t.element_size() > entry.nbytes or _num_elements(entry.base_shape) == 0)
        ):
            shape_t = tuple(int(d) for d in t.shape)
            new_shards = self._plan_shards(shape_t)
            return self._register_entry(entry.storage_id, shape_t, dtype_to_name(t.dtype), new_shards)
        return entry


    @staticmethod
    def _shards_to_views(shards: list[ShardSpec]) -> list[dict[str, Any]]:
        """Convert a list of :class:`ShardSpec` descriptors into view dictionaries.

        Args:
            shards: Shard descriptors to wrap.

        Returns:
            List of ``{"shard", "view", "start", "end"}`` dictionaries.
        """
        return [{"shard": sh, "view": None, "start": sh.start, "end": sh.end} for sh in shards]


    @staticmethod
    def _is_non_overlapping_strided(t: torch.Tensor) -> bool:
        """Return whether ``t``'s layout maps distinct logical indices to distinct storage offsets.

        Args:
            t: Tensor to inspect.

        Returns:
            ``True`` if ``t`` is contiguous or non-overlapping with positive strides.
        """
        if t.is_contiguous():
            return True
        dims = [(int(st), int(sz)) for sz, st in zip(t.shape, t.stride(), strict=True) if int(sz) > 1]
        if any(st <= 0 for st, _ in dims):
            return False
        dims.sort(key=lambda pair: pair[0])
        for i in range(len(dims) - 1):
            st_cur, sz_cur = dims[i]
            st_nxt, _ = dims[i + 1]
            if st_nxt < st_cur * sz_cur:
                return False
        return True


    def _resolve_out_views(
        self,
        ref: StorageEntry | list[dict[str, Any]],
        out: torch.Tensor,
        expected_shape: tuple[int, ...],
        expected_dtype: torch.dtype,
        *,
        input_sids: set[int] | None = None,
    ) -> list[dict[str, Any]] | None:
        """Validate ``out=`` and return per-worker shard/view specs (including strided views).

        Args:
            ref: Reference :class:`StorageEntry` or resolved shard-view list.
            out: Caller-supplied ``out=`` tensor.
            expected_shape: Required output tensor shape.
            expected_dtype: Required output tensor dtype.
            input_sids: Optional set of input storage IDs to guard against aliasing
                when rebinding shards.

        Returns:
            Matching output view descriptor list ``{"shard", "view", "start", "end"}``,
            or ``None`` if CPU fallback is required.
        """
        if not _is_densor(out) or out.dtype != expected_dtype:
            return None
        out_shards = self._resolve_out_shards(ref, out, expected_shape, expected_dtype, input_sids=input_sids)
        if out_shards is not None:
            return self._shards_to_views(out_shards)
        if tuple(int(d) for d in out.shape) != expected_shape or not self._is_non_overlapping_strided(out):
            return None
        ref_views: list[dict[str, Any]] = (
            ref if isinstance(ref, list) else self._shards_to_views(ref.shards)
        )
        out_views = self._resolve_shard_views(out)
        if out_views is None or not self._views_match_split(ref_views, out_views):
            return None
        return out_views


    def _resolve_out_shards(
        self,
        ref: StorageEntry | list[dict[str, Any]],
        out: torch.Tensor,
        expected_shape: tuple[int, ...],
        expected_dtype: torch.dtype,
        *,
        input_sids: set[int] | None = None,
    ) -> list[ShardSpec] | None:
        """Validate and optionally resize/rebind an ``out=`` tensor for native shard execution.

        Args:
            ref: Reference :class:`StorageEntry` or resolved shard-view list.
            out: Caller-supplied ``out=`` tensor.
            expected_shape: Required output tensor shape.
            expected_dtype: Required output tensor dtype.
            input_sids: Optional set of input storage IDs to guard against aliasing
                when rebinding shards.

        Returns:
            Matching output :class:`ShardSpec` list, or ``None`` to fall back to CPU.
        """
        if not _is_densor(out) or out.dtype != expected_dtype:
            return None
        out_entry = self._rebind_if_resized(out, self._get_entry(out))
        ref_views: list[dict[str, Any]] = (
            ref
            if isinstance(ref, list)
            else [{"shard": sh, "view": None, "start": sh.start, "end": sh.end} for sh in ref.shards]
        )
        can_rebind = input_sids is None or out_entry.storage_id not in input_sids
        if tuple(int(d) for d in out.shape) != expected_shape:
            if not self._is_base_view(out, out_entry):
                return None
            out.resize_(list(expected_shape))
            new_shards = self._make_shards_from_views(ref_views) if can_rebind else self._plan_shards(expected_shape)
            out_entry = self._register_entry(
                out_entry.storage_id,
                expected_shape,
                dtype_to_name(out.dtype),
                new_shards,
            )
        if not self._is_base_view(out, out_entry):
            return None
        if not self._shards_match_views_split(ref_views, out_entry.shards):
            if not can_rebind:
                return None
            new_shards = self._make_shards_from_views(ref_views)
            out_entry = self._register_entry(
                out_entry.storage_id,
                expected_shape,
                dtype_to_name(out.dtype),
                new_shards,
            )
        return out_entry.shards


    def _shard_on_worker(self, t: torch.Tensor, worker_idx: int) -> dict[str, Any] | None:
        """Find the shard of a tensor that is whole on one worker.

        Args:
            t: Source tensor (densor or CPU).
            worker_idx: Worker that must hold all elements of ``t``.

        Returns:
            Shard view, or ``None`` if ``t`` is on another device, on another worker, or split.
        """
        views = self._resolve_shard_views(t) if _is_densor(t) else None
        if views is None or len(views) != 1 or int(views[0]["shard"].worker_idx) != worker_idx:
            return None
        return views[0]


    def _pack_worker_tensor_arg(
        self,
        t: torch.Tensor,
        worker_idx: int,
        row_start: int | None = None,
        row_end: int | None = None,
    ) -> tuple[dict[str, Any], bytes, set[int]]:
        """Encode a tensor argument for a single worker as a co-located shard ref or packed slice.

        Args:
            t: Source tensor (densor or CPU).
            worker_idx: Target worker index.
            row_start: Optional dim-0 slice start when slicing a multi-shard tensor for ``worker_idx``.
            row_end: Optional dim-0 slice end when slicing a multi-shard tensor for ``worker_idx``.

        Returns:
            Tuple of ``(descriptor_dict, payload_bytes, storage_ids_used)``.
        """
        if _is_densor(t):
            local = self._shard_on_worker(t, worker_idx)
            if local is not None and (
                (row_start is None and row_end is None)
                or (int(local["start"]) == row_start and int(local["end"]) == row_end)
            ):
                return {"id": local["shard"].shard_id, "view": local["view"]}, b"", {self._get_entry(t).storage_id}
            cpu_t = self._gather_cpu_tensor(t)
            sids: set[int] = set()
        else:
            cpu_t = t.detach().to(Backend.CPU)
            sids = set()
        if row_start is not None and row_end is not None and cpu_t.ndim >= 1:
            cpu_t = cpu_t[row_start:row_end].contiguous()
        raw = pack_tensor(cpu_t)
        return (
            {"id": None, "shape": list(cpu_t.shape), "dtype": dtype_to_name(cpu_t.dtype), "nbytes": len(raw)},
            raw,
            sids,
        )


    def memory_allocated(self, device: Any = None) -> int:
        """Return total logical bytes allocated across active storages.

        Args:
            device: Optional virtual device selector (unused; single ``densor:0`` pool).

        Returns:
            Total allocated storage bytes.
        """
        del device
        self.sweep_freed()
        with self._lock:
            return sum(e.nbytes for e in self._storages.values())


    def cluster_info(
        self,
        *,
        allow_degraded: bool = True,
        timeout: float | None = None,
        force_probe: bool = False,
    ) -> list[dict[str, Any]]:
        """Flush pending frees and query live telemetry from all configured workers.

        Args:
            allow_degraded: Return ``WorkerStatus.DEGRADED`` rows for unreachable workers
                instead of hanging or raising transport errors.
            timeout: Optional bounded per-worker probe timeout in seconds.
            force_probe: Bypass exponential backoff cooldowns and probe immediately.

        Returns:
            List of per-worker telemetry dictionaries.
        """
        self.sweep_freed()
        return self._get_cluster().info(
            allow_degraded=allow_degraded,
            timeout=timeout,
            force_probe=force_probe,
        )

    def reconnect(
        self,
        *,
        force: bool = True,
        timeout: float | None = None,
    ) -> list[str]:
        """Probe degraded workers immediately and reconfigure P2P if any hot-rejoin.

        Args:
            force: Bypass backoff timers when ``True``.
            timeout: Optional bounded probe timeout in seconds.

        Returns:
            Names of workers that transitioned back to ``WorkerStatus.ONLINE``.
        """
        cluster = self._get_cluster()
        rejoined = cluster.probe_degraded(force=force, timeout=timeout)
        if rejoined:
            self._configure_p2p()
        return rejoined


    def synchronize(self, device: Any = None) -> None:
        """Flush pending frees and synchronize all online GPU workers.

        Args:
            device: Optional virtual device selector (unused; single ``densor:0`` pool).
        """
        del device
        self.sweep_freed()
        try:
            self._get_cluster().synchronize()
        except Exception:
            self._end_stage()
            raise


    def empty_cache(self) -> None:
        """Flush pending frees and trigger ``empty_cache()`` on all online workers."""
        self.sweep_freed()
        cluster = self._get_cluster()
        self._flush_cluster()
        online = cluster.online_worker_indices()
        if not online:
            return
        cluster.map_subset([(idx, lambda w: w.call({"cmd": RpcCommand.FREE, "shard_ids": []})) for idx in online])


    def snapshot_shards(self) -> list[dict[str, Any]]:
        """Return a lock-free snapshot of all active ``StorageEntry`` objects and shard placements.

        Returns:
            Sorted list of per-storage snapshot dictionaries.
        """
        with self._lock:
            entries = list(self._storages.values())
            endpoints = list(self._endpoints or [])
            cluster = self._cluster

        worker_meta: list[dict[str, Any]] = []
        if cluster is not None:
            for idx, w in enumerate(cluster.workers):
                worker_meta.append(
                    {
                        "worker_idx": idx,
                        "name": w.name,
                        "endpoint": f"{w.host}:{w.port}",
                    }
                )
        else:
            for idx, ep in enumerate(endpoints):
                host = ep.get("host", "127.0.0.1")
                port = ep.get("port", 0)
                worker_meta.append(
                    {
                        "worker_idx": idx,
                        "name": ep.get("name", f"{host}:{port}"),
                        "endpoint": f"{host}:{port}",
                    }
                )

        owner_pid = os.getpid()
        rows: list[dict[str, Any]] = []
        for entry in sorted(entries, key=lambda e: e.storage_id):
            elem_size = _dtype_nbytes(entry.dtype_name)
            shard_rows: list[dict[str, Any]] = []
            tiers: set[MemoryTier] = set()
            for sh in entry.shards:
                sh_shape = list(self._shard_shape(entry.base_shape, sh))
                sh_nbytes = _num_elements(tuple(sh_shape)) * elem_size
                w_info = worker_meta[sh.worker_idx] if sh.worker_idx < len(worker_meta) else {}
                tier = sh.tier
                tiers.add(tier)
                shard_rows.append(
                    {
                        "worker_idx": sh.worker_idx,
                        "worker_name": w_info.get("name", f"worker-{sh.worker_idx}"),
                        "endpoint": w_info.get("endpoint", ""),
                        "backend": None,
                        "shard_id": sh.shard_id,
                        "start": sh.start,
                        "end": sh.end,
                        "rows": max(0, sh.end - sh.start),
                        "shape": sh_shape,
                        "nbytes": sh_nbytes,
                        "tier": tier,
                    }
                )
            if not tiers:
                tier_summary = ShardTierSummary.TIER0
            elif len(tiers) == 1:
                tier_summary = ShardTierSummary(next(iter(tiers)))
            else:
                tier_summary = ShardTierSummary.MIXED
            rows.append(
                {
                    "storage_id": entry.storage_id,
                    "shape": list(entry.base_shape),
                    "dtype": entry.dtype_name,
                    "nbytes": entry.nbytes,
                    "placement": entry.placement,
                    "tier": tier_summary,
                    "tiers": sorted(tiers),
                    "session_id": entry.session_id or self.session_id,
                    "owner_pid": owner_pid,
                    "created_at": entry.created_at,
                    "source": ShardSource.RUNTIME,
                    "shards": shard_rows,
                }
            )
        return rows


    def recent_ops(
        self,
        limit: int = 100,
        path: OpPath | None = None,
        query: str | None = None,
    ) -> dict[str, Any]:
        """Return newest-first ring-buffer ATen ops and aggregate dispatch stats.

        Args:
            limit: Maximum number of op records to return (``< 0`` for all).
            path: Optional filter (``"native"`` or ``"cpu_fallback"``).
            query: Optional case-insensitive substring filter over op/dtype/shapes.

        Returns:
            Dictionary with ``timestamp``, ``stats``, and ``ops`` entries.
        """
        with self._op_lock:
            items = list(self._op_history)
            stats = dict(self._op_stats)

        if path in (OpPath.NATIVE, OpPath.CPU_FALLBACK):
            filtered = [op for op in items if op["path"] == path]
        else:
            filtered = items

        if query:
            q = query.strip().lower()
            if q:
                filtered = [
                    op
                    for op in filtered
                    if q in op["full_op"].lower()
                    or q in str(op.get("dtype") or "").lower()
                    or any(q in s.lower() for s in op.get("input_shapes", []))
                ]

        newest_first = list(reversed(filtered))
        if limit >= 0:
            newest_first = newest_first[:limit]

        total = stats["total"]
        native = stats["native"]
        fallback = stats["cpu_fallback"]
        latencies = sorted(float(op["latency_ms"]) for op in items)
        p50 = latencies[len(latencies) // 2] if latencies else 0.0
        p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0

        return {
            "timestamp": time.time(),
            "stats": {
                "total": total,
                "native": native,
                "cpu_fallback": fallback,
                "native_pct": round((native * 100.0 / total), 1) if total > 0 else 0.0,
                "fallback_pct": round((fallback * 100.0 / total), 1) if total > 0 else 0.0,
                "wire_bytes_total": stats["wire_bytes_total"],
                "evictions_total": stats["evictions_total"],
                "p50_latency_ms": round(p50, 3),
                "p95_latency_ms": round(p95, 3),
                "buffer_size": len(items),
                "buffer_capacity": self._op_history.maxlen or 500,
            },
            "ops": newest_first,
        }


    def session_info(self) -> dict[str, Any]:
        """Return metadata and live allocation totals for this controller session.

        Returns:
            Session metadata and memory usage dictionary.
        """
        with self._lock:
            num_storages = len(self._storages)
            num_shards = sum(len(e.shards) for e in self._storages.values())
            allocated_bytes = sum(e.nbytes for e in self._storages.values())
        with self._op_lock:
            op_count = self._op_stats["total"]
        now = time.time()
        return {
            "session_id": self.session_id,
            "pid": os.getpid(),
            "hostname": self._hostname,
            "status": SessionStatus.ACTIVE,
            "is_local": True,
            "started_at": self._started_at,
            "uptime_s": round(max(0.0, now - self._started_at), 1),
            "num_storages": num_storages,
            "num_shards": num_shards,
            "allocated_bytes": allocated_bytes,
            "op_count": op_count,
            "lease_ttl_s": self.lease_ttl_s,
            "heartbeat_interval_s": self.heartbeat_interval_s,
            "ephemeral": self.ephemeral,
            "last_heartbeat_at": self._last_heartbeat_at,
        }


    def trigger_gc(self, empty_cache: bool = True) -> dict[str, Any]:
        """Run Python GC, flush C++ deleter frees, and optionally empty worker caches.

        Args:
            empty_cache: Also call :meth:`empty_cache` when a cluster is connected.

        Returns:
            Dictionary reporting freed shards, remaining storages, and allocated bytes.
        """
        gc.collect()
        freed = self.sweep_freed()
        if empty_cache and self._cluster is not None:
            self.empty_cache()
        with self._lock:
            remaining = len(self._storages)
            allocated_bytes = sum(e.nbytes for e in self._storages.values())
        return {
            "freed_shards": freed,
            "remaining_storages": remaining,
            "allocated_bytes": allocated_bytes,
            "timestamp": time.time(),
        }

