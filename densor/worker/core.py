"""Core worker state, session leases, tiered storage hooks, and P2P shard helpers."""

from __future__ import annotations

import contextlib
import gc
import itertools
import socket
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

import torch

from .. import p2p, transport
from ..enums import (
    Backend,
    MemoryTier,
    P2PAlgorithm,
    SessionStatus,
    WireCompression,
    WireDtype,
)
from ..logging_utils import get_logger
from ..protocol import (
    FP8_DTYPES,
    cast_storage,
    dtype_to_name,
    name_to_dtype,
    unpack_tensor,
)
from ..safetensors_http import (
    HttpRangeClient,
    parse_allowed_http_hosts,
)
from .hardware import (
    _MPS_UNSUPPORTED_DTYPES,
    _is_oom_error,
)
from .host_memory import HostMemoryError
from .metal_ops import metal_copy
from .replay import ReplayTrace
from .store import (
    ShardStore,
    TierMoveStats,
)

if TYPE_CHECKING:
    from .rpc import DensorWorker

logger = get_logger(__name__)

_T = TypeVar("_T")

IDLE_RELEASE_MIN_BYTES: int = 1024 * 1024
CLOSE_TIMEOUT_S: float = 5.0


_CONN_COUNTER = itertools.count(1)


@dataclass
class SessionLease:
    """Tracks an active controller lease and its associated TCP connections."""

    session_id: str
    lease_ttl_s: float
    ephemeral: bool = False
    owner_pid: int | None = None
    hostname: str | None = None
    registered_at: float = 0.0
    last_heartbeat_at: float = 0.0
    last_heartbeat_mono: float = 0.0
    expires_at_mono: float = 0.0
    conn_ids: set[int] = field(default_factory=set)



class _WorkerCore:
    """Core state, lifecycle, and shard helpers for ``DensorWorker``."""

    def __init__(
        self,
        name: str,
        device: torch.device,
        *,
        vram_budget: int | None = None,
        ram_budget: int | None = None,
        ram_reserve: int | None = None,
        default_lease_ttl_s: float = 15.0,
        reap_interval_s: float = 0.5,
        idle_release_s: float = 1.0,
        nvme_cache_dir: str | Path | None = None,
        nvme_budget: int | None = None,
        nvme_arena_bytes: int | None = None,
        wire_compress: WireCompression | str | None = None,
        wire_dtype: WireDtype | str | None = None,
        staging_pool_bytes: int | str | None = None,
        advertise_host: str | None = None,
        advertise_port: int | None = None,
        p2p_chunk_bytes: int | None = None,
        p2p_timeout_s: float | None = None,
        p2p_algo: P2PAlgorithm | str | None = None,
        allowed_load_roots: Sequence[str | Path] | None = None,
        allowed_http_hosts: Sequence[str] | None = None,
        auth_token: str | None = None,
        require_allowed_load_roots: bool = False,
    ) -> None:
        """Initialize a worker tiered shard store and launch its lease-reaper thread.

        Args:
            name: Human-readable worker identifier.
            device: Target PyTorch execution device (CUDA, MPS, or CPU).
            vram_budget: Optional Tier-0 VRAM cap in bytes (``None`` uses backend
                default; ``0`` disables Tier-1 offloading).
            ram_budget: Optional Tier-1 host RAM cap in bytes (``None`` uses backend
                default; ``0`` disables Tier-1 offloading).
            ram_reserve: Host RAM in bytes that a CUDA worker leaves free for other programs
                (``None`` uses 2 GiB, or 10% of the RAM if that is less; ``0`` turns the check off).
            default_lease_ttl_s: Default controller session lease TTL in seconds.
            reap_interval_s: Background reaper polling interval in seconds.
            idle_release_s: Idle time in seconds before freed memory returns to the driver.
            nvme_cache_dir: Optional NVMe cache directory enabling Tier-2 mmap spill.
            nvme_budget: Optional Tier-2 NVMe capacity cap in bytes.
            nvme_arena_bytes: Optional Tier-2 NVMe arena file size in bytes (defaults
                to 256 MiB, capped by ``nvme_budget`` when smaller).
            wire_compress: Optional response compression mode (defaults to env/off).
            wire_dtype: Optional response wire dtype casting mode (defaults to env/off).
            staging_pool_bytes: Optional native staging buffer pool budget override.
            advertise_host: Optional peer-reachable advertised host for P2P mesh links.
            advertise_port: Optional peer-reachable advertised port for P2P mesh links.
            p2p_chunk_bytes: Optional streaming chunk size for P2P transfers.
            p2p_timeout_s: Optional per-chunk peer timeout in seconds.
            p2p_algo: Optional collective algorithm override (``"ring"`` or ``"tree"``).
            allowed_load_roots: Optional sequence of root directories permitted for
                ``LOAD_SHARDS`` safetensors files.
            allowed_http_hosts: Optional exact or ``*.suffix`` host patterns allowed for
                HTTP Range ``LOAD_SHARDS`` reads.
            auth_token: Optional shared secret required from controller RPC clients
                via frame-0 ``AUTH`` handshake before issuing commands.
            require_allowed_load_roots: When ``True`` and ``allowed_load_roots`` is
                ``None``, reject all ``LOAD_SHARDS`` filesystem reads.
        """
        self.name: str = name
        self.device: torch.device = device
        self.backend: Backend = Backend(device.type)
        self.instance_id: str = uuid.uuid4().hex[:12]
        self.wake_count: int = 0
        self.last_wake_at: float | None = None
        self.advertise_host: str | None = advertise_host
        self.advertise_port: int | None = advertise_port
        self.wire_compress: WireCompression = transport.resolve_wire_compression(wire_compress)
        self.wire_dtype: WireDtype = transport.resolve_wire_dtype(wire_dtype)
        self.wire_compress_min_bytes: int = transport.resolve_wire_compress_min_bytes()
        if self.wire_compress != WireCompression.OFF or self.wire_dtype != WireDtype.OFF:
            transport.require_native_feature("wire compression/wire dtype")
        if staging_pool_bytes is not None:
            transport.configure_staging_pool(staging_pool_bytes)
        self.peer_table: p2p.PeerTable = p2p.PeerTable(
            cast("DensorWorker", self),
            chunk_bytes=p2p_chunk_bytes,
            timeout_s=p2p_timeout_s,
            algo=p2p_algo,
            compression=self.wire_compress,
        )
        self._p2p_futures: dict[str, p2p.P2PJobFuture] = {}
        self._p2p_futures_lock: threading.RLock = threading.RLock()
        self._p2p_futures_cond: threading.Condition = threading.Condition(self._p2p_futures_lock)
        self._p2p_active_threads: set[threading.Thread] = set()
        self._p2p_scratch_counter: int = 0
        self._p2p_scratch_sids: set[int] = set()
        self.default_lease_ttl_s: float = max(0.05, float(default_lease_ttl_s))
        self.reap_interval_s: float = max(0.02, float(reap_interval_s))
        self.idle_release_s: float = max(0.0, float(idle_release_s))
        self._last_activity_mono: float = time.monotonic()
        self.replay_traces: dict[str, ReplayTrace] = {}
        self._unreleased_bytes: int = 0
        self.allowed_load_roots: tuple[Path, ...] | None = (
            tuple(Path(r).expanduser().resolve() for r in allowed_load_roots)
            if allowed_load_roots is not None
            else None
        )
        self.allowed_http_hosts: tuple[str, ...] | None = parse_allowed_http_hosts(allowed_http_hosts)
        self._http_range_client: HttpRangeClient = HttpRangeClient()
        self.http_range_requests: int = 0
        self.http_range_bytes: int = 0
        cleaned_auth = auth_token.strip() if auth_token is not None else ""
        self.auth_token: str | None = cleaned_auth if cleaned_auth else None
        self.require_allowed_load_roots: bool = bool(require_allowed_load_roots)
        self._hf_file_cache: dict[tuple[str, str | None, str, bool], Path] = {}

        free_vram = 0
        if self.backend == Backend.CUDA:
            free_vram, total_vram = torch.cuda.mem_get_info(self.device)
            device_name = torch.cuda.get_device_name(self.device)
        elif self.backend == Backend.MPS:
            total_vram = int(torch.mps.recommended_max_memory())
            import densor.worker as _worker_pkg

            device_name = _worker_pkg._get_mac_chip_name()
        else:
            total_vram = 8 * 1024 * 1024 * 1024
            device_name = "CPU"
        self.device_name: str = device_name
        import densor.worker as _worker_pkg

        _, host_ram_total = _worker_pkg._query_host_ram()

        self.shard_meta: dict[int, dict[str, Any]] = {}
        self.tier1_shards: set[int] = set()
        self.store: ShardStore = ShardStore(
            device=self.device,
            total_vram=int(total_vram),
            host_ram_total=int(host_ram_total),
            free_vram=int(free_vram),
            vram_budget=vram_budget,
            ram_budget=ram_budget,
            ram_reserve=ram_reserve,
            sync_fn=self._sync_device,
            empty_cache_fn=self._empty_cache,
            target_device_fn=self._target_device,
            on_tier_change=self._on_shard_tier_change_locked,
            nvme_cache_dir=nvme_cache_dir,
            nvme_budget=nvme_budget,
            nvme_arena_bytes=nvme_arena_bytes,
        )
        self.shards: ShardStore = self.store
        self.sessions: dict[str, SessionLease] = {}
        self.reaped_sessions: int = 0
        self.reaped_shards: int = 0
        self.reaped_bytes: int = 0
        self.lock: threading.RLock = threading.RLock()
        self._conn_tls: threading.local = threading.local()
        self._stop_event: threading.Event = threading.Event()
        self._clients: dict[socket.socket, threading.Thread] = {}
        self._clients_lock: threading.Lock = threading.Lock()
        self._reaper_wakeup: threading.Event = threading.Event()
        self._prefetch_queue: deque[int] = deque()
        self._prefetch_queued_set: set[int] = set()
        self._prefetch_cond: threading.Condition = threading.Condition()
        self._prefetch_thread: threading.Thread | None = None
        self._reaper_thread: threading.Thread = threading.Thread(
            target=self._reaper_loop,
            name=f"densor-reaper-{name}",
            daemon=True,
        )
        self._reaper_thread.start()
        if self.store.tier2_enabled:
            self._prefetch_thread = threading.Thread(
                target=self._prefetch_loop,
                name=f"densor-prefetch-{name}",
                daemon=True,
            )
            self._prefetch_thread.start()


    def wire_capabilities(self) -> dict[str, list[str]]:
        """Return negotiated wire extensions enabled on this worker.

        Returns:
            Dictionary with ``compression`` and ``wire_dtypes`` capability lists.
        """
        return {
            "compression": [self.wire_compress.value] if self.wire_compress != WireCompression.OFF else [],
            "wire_dtypes": [self.wire_dtype.value] if self.wire_dtype != WireDtype.OFF else [],
        }

    def record_wake(self, reason: str = "sleep_wake") -> int:
        """Record a detected sleep/wake or network-roaming transition.

        Args:
            reason: Short wake trigger description.

        Returns:
            Updated cumulative wake count.
        """
        with self.lock:
            self.wake_count += 1
            self.last_wake_at = time.time()
            count = self.wake_count
        logger.info("Worker %s detected wake event #%d (%s)", self.name, count, reason)
        return count


    @property
    def vram_budget(self) -> int | None:
        """Return the active Tier-0 VRAM high-water budget in bytes, or ``None``.

        Returns:
            Tier-0 VRAM budget in bytes or ``None`` if unbounded.
        """
        return self.store.vram_budget


    @property
    def ram_budget(self) -> int | None:
        """Return the active Tier-1 host RAM capacity budget in bytes, or ``None``.

        Returns:
            Tier-1 host RAM budget in bytes or ``None``.
        """
        return self.store.ram_budget


    @property
    def tier0_order(self) -> OrderedDict[int, torch.Tensor]:
        """Expose the underlying Tier-0 LRU ``OrderedDict`` for inspection.

        Returns:
            Tier-0 ``OrderedDict`` mapping shard IDs to resident tensors.
        """
        return self.store.tier0


    @property
    def evictions(self) -> int:
        """Return cumulative Tier-0 -> Tier-1 shard eviction count.

        Returns:
            Cumulative eviction count.
        """
        return self.store.evictions


    @evictions.setter
    def evictions(self, value: int) -> None:
        """Update cumulative Tier-0 -> Tier-1 shard eviction count.

        Args:
            value: New eviction count.
        """
        self.store.evictions = int(value)


    @property
    def promotions(self) -> int:
        """Return cumulative Tier-1 -> Tier-0 shard promotion count.

        Returns:
            Cumulative promotion count.
        """
        return self.store.promotions


    @promotions.setter
    def promotions(self, value: int) -> None:
        """Update cumulative Tier-1 -> Tier-0 shard promotion count.

        Args:
            value: New promotion count.
        """
        self.store.promotions = int(value)


    @property
    def tier0_to_tier1_bytes(self) -> int:
        """Return cumulative bytes evicted from Tier-0 VRAM to Tier-1 RAM.

        Returns:
            Cumulative D2H eviction byte volume.
        """
        return self.store.tier0_to_tier1_bytes


    @tier0_to_tier1_bytes.setter
    def tier0_to_tier1_bytes(self, value: int) -> None:
        """Update cumulative Tier-0 -> Tier-1 eviction byte volume.

        Args:
            value: New byte total.
        """
        self.store.tier0_to_tier1_bytes = int(value)


    @property
    def tier1_to_tier0_bytes(self) -> int:
        """Return cumulative bytes promoted from Tier-1 RAM to Tier-0 VRAM.

        Returns:
            Cumulative H2D promotion byte volume.
        """
        return self.store.tier1_to_tier0_bytes


    @tier1_to_tier0_bytes.setter
    def tier1_to_tier0_bytes(self, value: int) -> None:
        """Update cumulative Tier-1 -> Tier-0 promotion byte volume.

        Args:
            value: New byte total.
        """
        self.store.tier1_to_tier0_bytes = int(value)


    def _on_shard_tier_change_locked(self, sid: int, tier: MemoryTier) -> None:
        """Synchronize ``shard_meta`` and legacy override sets when ``ShardStore`` moves ``sid``.

        Args:
            sid: Shard identifier whose tier changed.
            tier: New tier label (``MemoryTier.TIER0``, ``TIER1``, or ``TIER2``).
        """
        if tier != MemoryTier.TIER1:
            self.tier1_shards.discard(sid)
        if sid in self.shard_meta:
            self.shard_meta[sid]["tier"] = tier


    def _prefetch_loop(self) -> None:
        """Background worker thread promoting queued Tier-2 shard IDs into Tier-1 RAM."""
        while not self._stop_event.is_set():
            sid: int | None = None
            with self._prefetch_cond:
                while not self._prefetch_queue and not self._stop_event.is_set():
                    self._prefetch_cond.wait(timeout=0.2)
                if self._stop_event.is_set():
                    break
                if self._prefetch_queue:
                    sid = self._prefetch_queue.popleft()
                    self._prefetch_queued_set.discard(sid)
            if sid is None:
                continue
            try:
                with self.lock:
                    self.store.promote_tier2_to_tier1(sid, count_prefetch=True)
            except Exception as exc:
                logger.warning("Worker %s prefetch failed for shard %d: %s", self.name, sid, exc)


    def prefetch_shards(self, shard_ids: Sequence[int]) -> int:
        """Enqueue Tier-2 shard IDs for asynchronous read-ahead into Tier-1 RAM.

        Args:
            shard_ids: Shard identifiers to prefetch.

        Returns:
            Number of shard IDs queued for read-ahead.
        """
        max_queue_len = 512
        with self.lock:
            if not self.store.tier1_enabled:
                return 0
            with self._prefetch_cond:
                queued_bytes = sum(
                    self.store.tier2[q_sid].nbytes
                    for q_sid in self._prefetch_queue
                    if q_sid in self.store.tier2
                )
                added = 0
                for raw_sid in shard_ids:
                    sid = int(raw_sid)
                    entry = self.store.tier2.get(sid)
                    if entry is None or sid in self._prefetch_queued_set:
                        continue
                    if not self.store.fits_in_tier1(entry.nbytes):
                        continue
                    if len(self._prefetch_queue) >= max_queue_len:
                        break
                    if (
                        self.store.ram_budget is not None
                        and queued_bytes + entry.nbytes > self.store.ram_budget
                    ):
                        continue
                    self._prefetch_queue.append(sid)
                    self._prefetch_queued_set.add(sid)
                    queued_bytes += entry.nbytes
                    added += 1
                if added > 0:
                    self._prefetch_cond.notify_all()
                return added


    def add_client(self, conn: socket.socket) -> bool:
        """Register the current thread as the server of a client socket.

        Args:
            conn: Accepted client socket.

        Returns:
            ``False`` when the worker is closing. The caller must then close the socket and stop.
        """
        with self._clients_lock:
            if self._stop_event.is_set():
                return False
            self._clients[conn] = threading.current_thread()
            return True


    def remove_client(self, conn: socket.socket) -> None:
        """Close a client socket and forget it.

        The lock keeps :meth:`close` from a shutdown of a file number that the system already reused.

        Args:
            conn: Client socket of the current thread.
        """
        with self._clients_lock:
            self._clients.pop(conn, None)
            with contextlib.suppress(OSError):
                conn.close()


    def _raise_if_closing(self) -> None:
        """Stop a long request when the worker is closing.

        Raises:
            RuntimeError: If :meth:`close` was called.
        """
        if self._stop_event.is_set():
            raise RuntimeError(f"Worker {self.name} is closing")


    def close(self, timeout_s: float = CLOSE_TIMEOUT_S) -> bool:
        """Stop all threads of the worker and release its shards.

        Python can abort the process if a thread still runs torch code when the interpreter shuts down.
        A second call is safe.

        Args:
            timeout_s: Time limit in seconds for the complete method.

        Returns:
            ``True`` if all threads stopped and the store closed.
        """
        deadline = time.monotonic() + timeout_s
        with self._clients_lock:
            self._stop_event.set()
            client_threads = list(self._clients.values())
            for conn in self._clients:
                with contextlib.suppress(OSError):
                    conn.shutdown(socket.SHUT_RDWR)
        self._reaper_wakeup.set()
        with self._prefetch_cond:
            self._prefetch_cond.notify_all()
        self.peer_table.close_all(timeout_s)
        p2p.abort_all_p2p_jobs(cast("DensorWorker", self), "worker closing")
        self._http_range_client.close()

        # Client threads start P2P jobs, so they stop first.
        stopped = p2p.join_threads(client_threads, deadline)
        stopped &= p2p.join_p2p_jobs(cast("DensorWorker", self), deadline)
        background = [t for t in (self._reaper_thread, self._prefetch_thread) if t is not None]
        stopped &= p2p.join_threads(background, deadline)
        if self.backend != Backend.CPU:
            # A normal process exit waits for all queued GPU work without a limit.
            sync = threading.Thread(target=self._drain_device, name="densor-final-sync", daemon=True)
            sync.start()
            stopped &= p2p.join_threads([sync], deadline)
        if not self.lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            self.store.unlink_tier2_files()
            return False
        try:
            self.replay_traces.clear()
            self.store.close()
        finally:
            self.lock.release()
        return stopped


    def _current_conn_id(self) -> int | None:
        """Return the active connection ID bound to the current server thread.

        Returns:
            Numeric connection ID or ``None`` for direct in-process calls.
        """
        return getattr(self._conn_tls, "conn_id", None)


    def _register_or_refresh_session_locked(
        self,
        session_id: str,
        *,
        lease_ttl_s: float | None = None,
        ephemeral: bool | None = None,
        owner_pid: int | None = None,
        hostname: str | None = None,
        create_if_missing: bool = True,
    ) -> SessionLease | None:
        """Register a new controller session lease or refresh its expiration deadline.

        Args:
            session_id: Unique controller session identifier.
            lease_ttl_s: Optional lease TTL override in seconds.
            ephemeral: Optional flag enabling immediate reaping on TCP disconnect.
            owner_pid: Optional controller process ID.
            hostname: Optional controller host name.
            create_if_missing: When ``False``, return ``None`` if ``session_id``
                is not already registered.

        Returns:
            Active :class:`SessionLease` or ``None`` if missing and not created.
        """
        now_wall = time.time()
        now_mono = time.monotonic()
        conn_id = self._current_conn_id()
        lease = self.sessions.get(session_id)
        if lease is None:
            if not create_if_missing:
                return None
            ttl = self.default_lease_ttl_s if lease_ttl_s is None else max(0.05, float(lease_ttl_s))
            lease = SessionLease(
                session_id=session_id,
                lease_ttl_s=ttl,
                ephemeral=bool(ephemeral) if ephemeral is not None else False,
                owner_pid=int(owner_pid) if owner_pid is not None else None,
                hostname=str(hostname) if hostname is not None else None,
                registered_at=now_wall,
                last_heartbeat_at=now_wall,
                last_heartbeat_mono=now_mono,
                expires_at_mono=now_mono + ttl,
            )
            if conn_id is not None:
                lease.conn_ids.add(conn_id)
            self.sessions[session_id] = lease
            self._reaper_wakeup.set()
            return lease

        if lease_ttl_s is not None:
            lease.lease_ttl_s = max(0.05, float(lease_ttl_s))
        if ephemeral is not None:
            lease.ephemeral = bool(ephemeral)
        if owner_pid is not None:
            lease.owner_pid = int(owner_pid)
        if hostname is not None:
            lease.hostname = str(hostname)
        lease.last_heartbeat_at = now_wall
        lease.last_heartbeat_mono = now_mono
        lease.expires_at_mono = now_mono + lease.lease_ttl_s
        if conn_id is not None:
            lease.conn_ids.add(conn_id)
        self._reaper_wakeup.set()
        return lease


    @staticmethod
    def _nbytes(tensor: torch.Tensor) -> int:
        """Compute total byte footprint of a tensor shard.

        Args:
            tensor: PyTorch tensor shard.

        Returns:
            Number of occupied bytes.
        """
        return int(tensor.numel() * tensor.element_size())


    def _tier0_shard_bytes_locked(self) -> int:
        """Return sum of bytes across shards currently resident in Tier-0 VRAM.

        Returns:
            Total Tier-0 resident shard bytes.
        """
        return sum(
            self._nbytes(t)
            for sid, t in self.store.tier0.items()
            if self._shard_tier(sid) == MemoryTier.TIER0
        )


    def _evict_to_tier1_locked(self, sid: int) -> None:
        """Spill a specific Tier-0 shard ``sid`` to Tier-1 host CPU memory or Tier-2 NVMe.

        Args:
            sid: Shard identifier to evict.
        """
        t = self.store.tier0[sid]
        nbytes = self._nbytes(t)
        cpu_t: torch.Tensor | None = None
        if self.store.tier1_enabled and self.store.fits_in_tier1(nbytes):
            self.store._make_ram_room(nbytes, protect={sid})
            try:
                cpu_t, _ = self.store._to_tier1_tensor(t, protect={sid})
            except HostMemoryError:
                if not self.store.tier2_enabled:
                    raise
        if cpu_t is not None:
            self.store.tier0.pop(sid, None)
            self.store._discard_tier2_entry(sid)
            self.store.tier1[sid] = cpu_t
            self.store.tier1.move_to_end(sid)
            self._on_shard_tier_change_locked(sid, MemoryTier.TIER1)
            self.store.evictions += 1
            self.store.tier0_to_tier1_bytes += nbytes
            del t
            self._sync_device()
            return
        if self.store.tier2_enabled:
            if not self.store.fits_in_tier2(nbytes):
                raise MemoryError(
                    f"Tier-2 NVMe budget exceeded: tier2_used={self.store.tier2_bytes()} + need={nbytes} > "
                    f"nvme_budget={self.store.nvme_budget}"
                )
            self.store.put_tier2(sid, t)
            self.store.evictions += 1
            self.store.tier0_to_tier2_bytes += nbytes
            self.store.tier2_spills += 1
            del t
            self._sync_device()
            return
        self.store._check_ram_budget(nbytes)


    def _evict_for_budget_locked(self, need_bytes: int, protect: set[int]) -> TierMoveStats:
        """Evict LRU Tier-0 shards until ``need_bytes`` fits within ``vram_budget``.

        Args:
            need_bytes: Additional Tier-0 bytes required.
            protect: Set of shard IDs pinned for the current operation.

        Returns:
            :class:`TierMoveStats` describing evicted shards and byte volume.
        """
        return self.store.evict_for_budget(need_bytes, protect=protect)


    def _ensure_in_tier0_locked(
        self,
        sid: int,
        protect: set[int],
        *,
        allow_tier1_fallback: bool = True,
    ) -> tuple[torch.Tensor, TierMoveStats]:
        """Promote a shard from Tier-1 to Tier-0 if needed and refresh LRU order.

        Args:
            sid: Shard identifier to access.
            protect: Set of shard IDs pinned against eviction during promotion.
            allow_tier1_fallback: Keep oversized shards in Tier-1 for CPU execution.

        Returns:
            Tuple of ``(tensor, movement_stats)``.
        """
        return self.store.ensure_in_vram(
            sid,
            protect=protect,
            allow_tier1_fallback=allow_tier1_fallback,
        )


    def _run_with_oom_retry_locked(
        self,
        fn: Callable[[], _T],
        *,
        protect: set[int],
    ) -> tuple[_T, TierMoveStats]:
        """Execute ``fn`` and retry after evicting additional LRU shards on OOM.

        Args:
            fn: Zero-argument callable executing a GPU allocation or ATen op.
            protect: Shard IDs pinned against eviction during OOM recovery.

        Returns:
            Tuple of ``(fn_result, extra_eviction_stats)``.
        """
        stats = TierMoveStats()
        while True:
            try:
                return fn(), stats
            except Exception as exc:
                if not self.store.host_tier_enabled or not _is_oom_error(exc):
                    raise
                self._sync_device()
                self._empty_cache()
                extra = self.store.evict_one_lru(protect=protect, sync_and_clear=True)
                stats = stats + extra
                if extra.evictions == 0:
                    raise
                self.store.oom_retries += 1


    def _is_host_tier_locked(self, sid: int) -> bool:
        """Return whether ``sid`` currently resides in a host-backed tier (Tier-1/Tier-2).

        Args:
            sid: Shard identifier.

        Returns:
            ``True`` if the shard is stored in Tier-1 RAM or Tier-2 NVMe mapping.
        """
        return sid in self.store.tier1 or sid in self.store.tier2


    def _choose_target_tier_locked(self, nbytes: int, requested: str | MemoryTier | None = None) -> MemoryTier:
        """Select the storage tier for an incoming shard of ``nbytes``.

        Args:
            nbytes: Shard byte footprint.
            requested: Optional explicit tier request from RPC metadata.

        Returns:
            Target :class:`MemoryTier`.
        """
        if requested is not None:
            req_tier = MemoryTier(str(requested))
            if req_tier == MemoryTier.TIER2:
                if not self.store.tier2_enabled:
                    raise ValueError("Tier-2 NVMe tier is not enabled on this worker")
                return MemoryTier.TIER2
            if req_tier == MemoryTier.TIER1:
                if self.store.tier1_enabled and self.store.fits_in_tier1(nbytes):
                    return MemoryTier.TIER1
                if self.store.tier2_enabled:
                    return MemoryTier.TIER2
                return MemoryTier.TIER1
            if req_tier == MemoryTier.TIER0:
                if self.store.fits_in_tier0(nbytes):
                    return MemoryTier.TIER0
                if self.store.tier1_enabled and self.store.fits_in_tier1(nbytes):
                    return MemoryTier.TIER1
                if self.store.tier2_enabled:
                    return MemoryTier.TIER2
                return MemoryTier.TIER1 if self.store.tier1_enabled else MemoryTier.TIER0
        if self.store.tier1_enabled and not self.store.fits_in_tier0(nbytes):
            if self.store.fits_in_tier1(nbytes):
                return MemoryTier.TIER1
            if self.store.tier2_enabled:
                return MemoryTier.TIER2
            return MemoryTier.TIER1
        if not self.store.tier1_enabled and not self.store.fits_in_tier0(nbytes) and self.store.tier2_enabled:
            return MemoryTier.TIER2
        return MemoryTier.TIER0


    def _store_shard_locked(
        self,
        sid: int,
        tensor: torch.Tensor,
        req: dict[str, Any] | None = None,
        *,
        src_sid: int | None = None,
        protect: set[int] | None = None,
        force_tier1: bool = False,
        count_direct_tier1: bool = False,
        force_tier2: bool = False,
    ) -> TierMoveStats:
        """Insert or replace a shard in Tier-0, Tier-1, or Tier-2 based on size and policy.

        Args:
            sid: Destination shard identifier.
            tensor: Materialized tensor shard.
            req: Optional originating RPC metadata dictionary.
            src_sid: Optional source shard ID whose metadata should be inherited.
            protect: Optional set of shard IDs protected from eviction.
            force_tier1: Place ``tensor`` in a host tier even if it fits in Tier-0.
            count_direct_tier1: Increment ``direct_tier1_allocs`` when placed in Tier-1.
            force_tier2: Place ``tensor`` directly in Tier-2 NVMe storage.

        Returns:
            :class:`TierMoveStats` describing any LRU evictions triggered.
        """
        nbytes = self._nbytes(tensor)
        explicit_tier = req.get("tier") if req else None
        if sid in self.store.tier2 and self.store._shares_tier2_storage(tensor, sid=sid):
            if explicit_tier not in (MemoryTier.TIER0, MemoryTier.TIER1):
                self._record_shard_meta(sid, self.store[sid], req, src_sid=src_sid, tier=MemoryTier.TIER2)
                return TierMoveStats()
        if force_tier2 or explicit_tier == MemoryTier.TIER2:
            if not self.store.tier2_enabled:
                if explicit_tier == MemoryTier.TIER2:
                    raise ValueError("Tier-2 NVMe tier is not enabled on this worker")
            else:
                self.store.put_tier2(sid, tensor)
                self._record_shard_meta(sid, self.store[sid], req, src_sid=src_sid, tier=MemoryTier.TIER2)
                return TierMoveStats()
        if force_tier1 or explicit_tier == MemoryTier.TIER1:
            computed = self._choose_target_tier_locked(nbytes, MemoryTier.TIER1)
            if computed == MemoryTier.TIER2:
                self.store.put_tier2(sid, tensor)
                self._record_shard_meta(sid, self.store[sid], req, src_sid=src_sid, tier=MemoryTier.TIER2)
            else:
                self.store.put_tier1(sid, tensor, count_direct=count_direct_tier1)
                self._record_shard_meta(sid, self.store[sid], req, src_sid=src_sid, tier=self.store.tier_of(sid))
            return TierMoveStats()
        target = self._choose_target_tier_locked(nbytes, explicit_tier)
        if target == MemoryTier.TIER2:
            self.store.put_tier2(sid, tensor)
            self._record_shard_meta(sid, self.store[sid], req, src_sid=src_sid, tier=MemoryTier.TIER2)
            return TierMoveStats()
        if target == MemoryTier.TIER1:
            self.store.put_tier1(sid, tensor, count_direct=count_direct_tier1)
            self._record_shard_meta(sid, self.store[sid], req, src_sid=src_sid, tier=self.store.tier_of(sid))
            return TierMoveStats()

        try:
            stats = self.store.put_tier0(sid, tensor, protect=protect)
            self._record_shard_meta(
                sid,
                self.store[sid],
                req,
                src_sid=src_sid,
                tier=MemoryTier.TIER0,
            )
            return stats
        except Exception as exc:
            if self.store.host_tier_enabled and _is_oom_error(exc):
                if self.store.tier1_enabled and self.store.fits_in_tier1(nbytes):
                    self.store.put_tier1(sid, tensor, count_direct=count_direct_tier1)
                    self._record_shard_meta(sid, self.store[sid], req, src_sid=src_sid, tier=self.store.tier_of(sid))
                elif self.store.tier2_enabled:
                    self.store.put_tier2(sid, tensor)
                    self._record_shard_meta(sid, self.store[sid], req, src_sid=src_sid, tier=MemoryTier.TIER2)
                else:
                    raise
                return TierMoveStats()
            raise


    def _shard_tier(self, sid: int) -> MemoryTier:
        """Determine the current memory tier label for ``sid``.

        Args:
            sid: Shard identifier.

        Returns:
            Current :class:`MemoryTier` residency label.
        """
        if sid in self.store.tier2:
            return MemoryTier.TIER2
        if self._is_host_tier_locked(sid) or sid in self.tier1_shards:
            return MemoryTier.TIER1
        meta_tier = self.shard_meta.get(sid, {}).get("tier")
        if meta_tier:
            return MemoryTier(str(meta_tier))
        return MemoryTier.TIER0


    def _infer_tier(self, tensor: torch.Tensor, req: dict[str, Any] | None = None) -> MemoryTier:
        """Infer initial memory tier from request metadata or tensor placement.

        Args:
            tensor: Tensor stored on the worker.
            req: Optional RPC request metadata dictionary.

        Returns:
            Inferred :class:`MemoryTier` value.
        """
        if req and req.get("tier") is not None:
            return MemoryTier(str(req["tier"]))
        if tensor.device.type in (Backend.CUDA, Backend.MPS):
            return MemoryTier.TIER0
        if self.backend in (Backend.CUDA, Backend.MPS) and tensor.device.type == Backend.CPU:
            return MemoryTier.TIER1
        return MemoryTier.TIER0


    def _record_shard_meta(
        self,
        sid: int,
        tensor: torch.Tensor,
        req: dict[str, Any] | None = None,
        *,
        src_sid: int | None = None,
        tier: MemoryTier | None = None,
    ) -> None:
        """Store ownership, slice range, and tier metadata for shard ``sid``.

        Args:
            sid: Shard identifier.
            tensor: Stored shard tensor.
            req: Optional RPC request carrying ``storage_id``, ``session_id``, and range info.
            src_sid: Optional source shard ID to inherit metadata from.
            tier: Explicit tier override string.
        """
        req = req or {}
        src_meta = self.shard_meta.get(src_sid) if src_sid is not None else None
        prev_meta = self.shard_meta.get(sid)
        # An allocated output keeps its own identity when a result replaces its data.
        base_meta = prev_meta or src_meta or {}
        session_id = req.get("session_id", base_meta.get("session_id"))
        owner_pid = req.get("owner_pid", base_meta.get("owner_pid"))
        self.shard_meta[sid] = {
            "storage_id": req.get("storage_id", base_meta.get("storage_id")),
            "session_id": session_id,
            "owner_pid": owner_pid,
            "start": req.get("start", base_meta.get("start")),
            "end": req.get("end", base_meta.get("end")),
            "tier": tier if tier is not None else self._infer_tier(tensor, req),
            "created_at": base_meta.get("created_at") or time.time(),
        }
        if session_id:
            self._register_or_refresh_session_locked(
                str(session_id),
                owner_pid=int(owner_pid) if owner_pid is not None else None,
                create_if_missing=False,
            )


    def _list_shards_locked(self) -> list[dict[str, Any]]:
        """Build a sorted telemetry list of all shards currently held by this worker.

        Returns:
            List of per-shard metadata dictionaries.
        """
        rows: list[dict[str, Any]] = []
        for sid, tensor in sorted(self.shards.items()):
            if sid in self._p2p_scratch_sids:
                continue
            meta = self.shard_meta.get(sid, {})
            nbytes = int(tensor.numel() * tensor.element_size())
            tier = meta.get("tier")
            if not tier:
                tier = self._shard_tier(sid)
                if tier == MemoryTier.TIER0:
                    tier = self._infer_tier(tensor)
            rows.append(
                {
                    "shard_id": sid,
                    "storage_id": meta.get("storage_id"),
                    "shape": [int(d) for d in tensor.shape],
                    "dtype": dtype_to_name(tensor.dtype),
                    "nbytes": nbytes,
                    "device": str(tensor.device),
                    "tier": tier,
                    "session_id": meta.get("session_id"),
                    "owner_pid": meta.get("owner_pid"),
                    "start": meta.get("start"),
                    "end": meta.get("end"),
                    "created_at": meta.get("created_at"),
                }
            )
        return rows


    def _sessions_summary_locked(self) -> list[dict[str, Any]]:
        """Summarize active and untracked session leases and their shard usage.

        Returns:
            List of per-session summary dictionaries.
        """
        now_mono = time.monotonic()
        by_session: dict[str, dict[str, Any]] = {}
        for sess_id, lease in self.sessions.items():
            by_session[sess_id] = {
                "session_id": sess_id,
                "owner_pid": lease.owner_pid,
                "hostname": lease.hostname,
                "num_shards": 0,
                "bytes": 0,
                "lease_ttl_s": round(lease.lease_ttl_s, 3),
                "ephemeral": lease.ephemeral,
                "registered_at": lease.registered_at,
                "last_heartbeat_at": lease.last_heartbeat_at,
                "expires_in_s": round(max(0.0, lease.expires_at_mono - now_mono), 3),
                "status": SessionStatus.ACTIVE,
            }
        for sid, tensor in self.shards.items():
            if sid in self._p2p_scratch_sids:
                continue
            meta = self.shard_meta.get(sid, {})
            session_id = str(meta.get("session_id") or "untracked")
            entry: dict[str, Any] | None = by_session.get(session_id)
            if entry is None:
                new_entry: dict[str, Any] = {
                    "session_id": session_id,
                    "owner_pid": meta.get("owner_pid"),
                    "hostname": None,
                    "num_shards": 0,
                    "bytes": 0,
                    "lease_ttl_s": None,
                    "ephemeral": False,
                    "registered_at": None,
                    "last_heartbeat_at": None,
                    "expires_in_s": None,
                    "status": SessionStatus.UNTRACKED if session_id == SessionStatus.UNTRACKED else SessionStatus.ACTIVE,
                }
                by_session[session_id] = new_entry
                entry = new_entry
            if entry["owner_pid"] is None and meta.get("owner_pid") is not None:
                entry["owner_pid"] = meta.get("owner_pid")
            entry["num_shards"] += 1
            entry["bytes"] += int(tensor.numel() * tensor.element_size())
        return list(by_session.values())


    def p2p_read_flat_cpu(
        self,
        sid: int,
        view: dict[str, Any] | None,
        start: int,
        count: int,
    ) -> torch.Tensor:
        """Read a contiguous CPU slice from a stored shard under ``self.lock``.

        Args:
            sid: Source shard identifier.
            view: Optional shard-local view descriptor.
            start: Flat element start offset.
            count: Number of elements to read.

        Returns:
            Detached contiguous CPU tensor clone of length ``count``.

        Raises:
            ValueError: If the source view is non-contiguous or the range is out of bounds.
        """
        start_i = int(start)
        count_i = int(count)
        if start_i < 0 or count_i < 0:
            raise ValueError(f"Invalid P2P read range start={start_i}, count={count_i}")
        with self.lock:
            base = self.store[sid]
            if not base.is_contiguous():
                raise ValueError("P2P source shard storage must be contiguous")
            if view is not None:
                base = self._materialize_view(base, view)
            if not base.is_contiguous():
                raise ValueError("P2P source shard view must be contiguous")
            flat = base.reshape(-1)
            total = int(flat.numel())
            if start_i + count_i > total:
                raise ValueError(
                    f"P2P read range [{start_i}, {start_i + count_i}) out of bounds for {total} elements"
                )
            if count_i == 0:
                return torch.empty(0, dtype=flat.dtype, device=Backend.CPU)
            sub = flat[start_i : start_i + count_i].detach()
            if sub.device.type != Backend.CPU:
                return sub.to(device=Backend.CPU).contiguous()
            return sub.clone()


    def p2p_write_flat_cpu(
        self,
        sid: int,
        view: dict[str, Any] | None,
        start: int,
        chunk: torch.Tensor,
    ) -> None:
        """Write a CPU chunk into a stored shard slice under ``self.lock``.

        Args:
            sid: Destination shard identifier.
            view: Optional shard-local view descriptor.
            start: Flat element start offset.
            chunk: Source CPU chunk tensor.

        Raises:
            ValueError: If the destination storage is non-contiguous or range is out of bounds.
        """
        start_i = int(start)
        n = int(chunk.numel())
        if start_i < 0:
            raise ValueError(f"Invalid P2P write offset start={start_i}")
        with self.lock:
            base = self.store[sid]
            if not base.is_contiguous():
                raise ValueError("P2P destination shard storage must be contiguous")
            if view is not None:
                base = self._materialize_view(base, view)
            if not base.is_contiguous():
                raise ValueError("P2P destination shard storage must be contiguous")
            flat = base.reshape(-1)
            total = int(flat.numel())
            if start_i + n > total:
                raise ValueError(
                    f"P2P write range [{start_i}, {start_i + n}) out of bounds for {total} elements"
                )
            if n == 0:
                return
            sub = flat[start_i : start_i + n]
            cast = chunk.detach().to(device=sub.device, dtype=sub.dtype)
            sub.copy_(cast.reshape(-1))


    def _p2p_validate_existing_shard_locked(
        self,
        sid: int,
        shape: tuple[int, ...] | None,
        dtype: torch.dtype,
        req: dict[str, Any],
    ) -> None:
        """Validate that an already-present shard matches expected shape and dtype.

        Args:
            sid: Shard identifier present in ``self.store``.
            shape: Expected shape tuple, or ``None`` when shape checking is skipped.
            dtype: Expected scalar dtype.
            req: Originating RPC descriptor.

        Raises:
            ValueError: If the existing shard shape or dtype does not match.
        """
        existing = self.store[sid]
        if existing.dtype != dtype:
            raise ValueError(
                f"Existing P2P shard {sid} has dtype {dtype_to_name(existing.dtype)}, "
                f"expected {dtype_to_name(dtype)}"
            )
        if req.get("out_view") is None and shape is not None:
            existing_shape = tuple(int(d) for d in existing.shape)
            if existing_shape != tuple(int(d) for d in shape):
                raise ValueError(
                    f"Existing P2P shard {sid} has shape {existing_shape}, expected {shape}"
                )


    def p2p_validate_out_shard(
        self,
        req: dict[str, Any],
        sid: int | None,
        shape: tuple[int, ...] | None,
        dtype_name: str,
    ) -> None:
        """Validate an existing destination shard without allocating if absent.

        Args:
            req: Originating RPC descriptor.
            sid: Destination shard ID or ``None``.
            shape: Expected shape tuple, or ``None`` when unspecified.
            dtype_name: Expected dtype name.
        """
        if sid is None:
            return
        dtype = name_to_dtype(dtype_name)
        with self.lock:
            if int(sid) in self.store:
                self._p2p_validate_existing_shard_locked(int(sid), shape, dtype, req)


    def p2p_alloc_shard_locked(
        self,
        sid: int,
        shape: tuple[int, ...] | None,
        dtype_name: str,
        req: dict[str, Any],
    ) -> None:
        """Allocate a P2P destination shard if absent, validating existing shards.

        Args:
            sid: Target shard identifier.
            shape: Shard shape dimensions, or ``None`` if shard must already exist.
            dtype_name: Canonical dtype name.
            req: Originating RPC descriptor containing optional tier/session metadata.

        Raises:
            ValueError: If an existing shard mismatches or a missing shard lacks shape.
        """
        dtype = name_to_dtype(dtype_name)
        if sid in self.store:
            self._p2p_validate_existing_shard_locked(sid, shape, dtype, req)
            return
        if shape is None:
            raise ValueError(f"Cannot allocate missing P2P destination shard {sid} without out_shape")
        nbytes = 1
        for dim in shape:
            nbytes *= int(dim)
        nbytes *= torch.empty((), dtype=dtype).element_size()
        explicit_tier = req.get("tier")
        target = self._choose_target_tier_locked(nbytes, explicit_tier)
        if target == MemoryTier.TIER2 and self.store.tier2_enabled:
            tensor = self.store.alloc_tier2(sid, shape, dtype)
            tier = MemoryTier.TIER2
        elif target == MemoryTier.TIER1:
            tensor = self.store.alloc_tier1(sid, shape, dtype)
            tier = self._shard_tier(sid)
        else:
            self.store.evict_for_budget(nbytes, protect={sid})
            device = self._target_device(dtype)
            try:
                tensor, _ = self._run_with_oom_retry_locked(
                    lambda: torch.empty(shape, dtype=dtype, device=device),
                    protect={sid},
                )
                self.store.put_tier0(sid, tensor, protect={sid})
                tier = MemoryTier.TIER0
            except Exception as exc:
                if (self.store.host_tier_enabled or self.store.tier2_enabled) and _is_oom_error(exc):
                    tensor = self.store.alloc_tier1(sid, shape, dtype)
                    tier = self._shard_tier(sid)
                else:
                    raise
        self._record_shard_meta(sid, tensor, req, tier=tier)


    def p2p_ensure_out_shard(
        self,
        req: dict[str, Any],
        sid: int | None,
        shape: tuple[int, ...] | None,
        dtype_name: str,
    ) -> None:
        """Ensure a destination shard exists on the worker and matches shape/dtype.

        Args:
            req: Originating RPC descriptor.
            sid: Destination shard ID or ``None`` for an empty rank slice.
            shape: Destination shard shape, or ``None`` when unspecified.
            dtype_name: Destination dtype name.
        """
        if sid is None:
            return
        with self.lock:
            self.p2p_alloc_shard_locked(int(sid), shape, dtype_name, req)


    def p2p_alloc_scratch_locked(
        self,
        shape: tuple[int, ...],
        dtype_name: str,
        req: dict[str, Any],
    ) -> int:
        """Allocate an unregistered temporary scratch shard for collective accumulation.

        Args:
            shape: Scratch shard shape.
            dtype_name: Canonical dtype name.
            req: Originating RPC descriptor containing optional tier hints.

        Returns:
            Negative scratch shard identifier excluded from user telemetry.
        """
        self._p2p_scratch_counter -= 1
        sid = self._p2p_scratch_counter
        self._p2p_scratch_sids.add(sid)
        dtype = name_to_dtype(dtype_name)
        nbytes = 1
        for dim in shape:
            nbytes *= int(dim)
        nbytes *= torch.empty((), dtype=dtype).element_size()
        target = self._choose_target_tier_locked(nbytes, req.get("tier"))
        try:
            if target == MemoryTier.TIER2 and self.store.tier2_enabled:
                self.store.alloc_tier2(sid, shape, dtype)
            elif target == MemoryTier.TIER1:
                self.store.alloc_tier1(sid, shape, dtype)
            else:
                self.store.evict_for_budget(nbytes, protect={sid})
                device = self._target_device(dtype)
                try:
                    tensor, _ = self._run_with_oom_retry_locked(
                        lambda: torch.empty(shape, dtype=dtype, device=device),
                        protect={sid},
                    )
                    self.store.put_tier0(sid, tensor, protect={sid})
                except Exception as exc:
                    if (self.store.host_tier_enabled or self.store.tier2_enabled) and _is_oom_error(exc):
                        self.store.alloc_tier1(sid, shape, dtype)
                    else:
                        raise
        except Exception:
            self._p2p_scratch_sids.discard(sid)
            raise
        return sid


    def p2p_free_scratch_locked(self, sid: int) -> None:
        """Remove a temporary scratch shard and release its backing storage.

        Args:
            sid: Scratch shard identifier.
        """
        self._p2p_scratch_sids.discard(sid)
        try:
            self.store.discard(sid)
        except Exception:
            pass


    def _release_gpu_memory_locked(self) -> None:
        """Run Python GC, synchronize, and flush the caches of the backend driver and of the host memory pool."""
        self._unreleased_bytes = 0
        gc.collect()
        self._sync_device()
        self._empty_cache()
        self.store.release_host_cache()
        self._sync_device()


    def _remove_shard_locked(self, sid: int) -> int | None:
        """Discard ``sid`` from ``ShardStore``, metadata, and legacy Tier-1 tracking.

        Args:
            sid: Shard identifier to remove.

        Returns:
            Discarded shard byte footprint, or ``None`` if absent.
        """
        nbytes = self.store.discard(sid)
        self.shard_meta.pop(sid, None)
        self.tier1_shards.discard(sid)
        if nbytes is not None:
            self._unreleased_bytes += nbytes
        return nbytes


    def _release_idle_memory(self) -> bool:
        """Return freed memory to the driver and the system when the worker is idle.

        Returns:
            ``True`` when a release ran.
        """
        with self.lock:
            if self._unreleased_bytes + self.store.host_idle_bytes() < IDLE_RELEASE_MIN_BYTES:
                return False
            if time.monotonic() - self._last_activity_mono < self.idle_release_s:
                return False
            self._release_gpu_memory_locked()
            return True


    def _free_session_shards_locked(
        self,
        session_ids: list[str],
        *,
        remove_sessions: bool = True,
    ) -> tuple[int, int]:
        """Free all shards owned by ``session_ids`` while holding ``self.lock``.

        Args:
            session_ids: List of session IDs whose shards should be freed.
            remove_sessions: Whether to also delete the session entries from ``self.sessions``.

        Returns:
            Tuple of ``(freed_shard_count, freed_bytes)``.
        """
        if not session_ids:
            return 0, 0
        target_set = set(session_ids)
        p2p.abort_session_p2p_jobs(cast("DensorWorker", self), target_set)
        target_sids = [
            sid
            for sid in list(self.shards.keys())
            if self.shard_meta.get(sid, {}).get("session_id") is not None
            and str(self.shard_meta[sid]["session_id"]) in target_set
        ]
        freed_shards = 0
        freed_bytes = 0
        for sid in target_sids:
            nbytes = self._remove_shard_locked(sid)
            if nbytes is not None:
                freed_shards += 1
                freed_bytes += nbytes
        if remove_sessions:
            for sess_id in session_ids:
                self.sessions.pop(sess_id, None)
        if freed_shards > 0:
            self._release_gpu_memory_locked()
        return freed_shards, freed_bytes


    def reap_expired_sessions(self, *, now_mono: float | None = None) -> dict[str, Any]:
        """Free all shards owned by sessions whose lease TTL has elapsed.

        Args:
            now_mono: Optional monotonic timestamp override used in tests.

        Returns:
            Dictionary containing ``reaped_sessions``, ``freed_shards``,
            ``freed_bytes``, and ``session_ids``.
        """
        check_mono = time.monotonic() if now_mono is None else float(now_mono)
        with self.lock:
            expired = [
                sess_id
                for sess_id, lease in list(self.sessions.items())
                if check_mono >= lease.expires_at_mono
            ]
            if not expired:
                return {"reaped_sessions": 0, "freed_shards": 0, "freed_bytes": 0, "session_ids": []}
            freed_shards, freed_bytes = self._free_session_shards_locked(expired, remove_sessions=True)
            self.reaped_sessions += len(expired)
            self.reaped_shards += freed_shards
            self.reaped_bytes += freed_bytes
        if freed_shards > 0:
            logger.info(
                "Worker %s reaped %d expired session(s): freed %d shard(s) (%d bytes)",
                self.name,
                len(expired),
                freed_shards,
                freed_bytes,
            )
        return {
            "reaped_sessions": len(expired),
            "freed_shards": freed_shards,
            "freed_bytes": freed_bytes,
            "session_ids": expired,
        }


    def on_connection_closed(self, conn_id: int) -> dict[str, Any]:
        """Drop a closed socket and immediately reap ephemeral sessions with no open connections.

        Args:
            conn_id: Numeric connection identifier assigned by ``_serve_client``.

        Returns:
            Dictionary containing ``reaped_sessions``, ``freed_shards``,
            ``freed_bytes``, and ``session_ids``.
        """
        if self._stop_event.is_set():
            return {"reaped_sessions": 0, "freed_shards": 0, "freed_bytes": 0, "session_ids": []}
        with self.lock:
            to_reap: list[str] = []
            for sess_id, lease in list(self.sessions.items()):
                if conn_id in lease.conn_ids:
                    lease.conn_ids.discard(conn_id)
                    if lease.ephemeral and not lease.conn_ids:
                        to_reap.append(sess_id)
            if not to_reap:
                return {"reaped_sessions": 0, "freed_shards": 0, "freed_bytes": 0, "session_ids": []}
            freed_shards, freed_bytes = self._free_session_shards_locked(to_reap, remove_sessions=True)
            self.reaped_sessions += len(to_reap)
            self.reaped_shards += freed_shards
            self.reaped_bytes += freed_bytes
        if freed_shards > 0:
            logger.info(
                "Worker %s reaped %d ephemeral session(s) on disconnect: freed %d shard(s) (%d bytes)",
                self.name,
                len(to_reap),
                freed_shards,
                freed_bytes,
            )
        return {
            "reaped_sessions": len(to_reap),
            "freed_shards": freed_shards,
            "freed_bytes": freed_bytes,
            "session_ids": to_reap,
        }


    def _reaper_loop(self) -> None:
        """Periodically reap expired session leases and release idle memory."""
        while not self._stop_event.is_set():
            wait_s = self.reap_interval_s
            with self.lock:
                if self.sessions:
                    now_mono = time.monotonic()
                    min_rem = min(lease.expires_at_mono - now_mono for lease in self.sessions.values())
                    wait_s = min(self.reap_interval_s, max(0.01, min_rem))
            self._reaper_wakeup.wait(timeout=wait_s)
            self._reaper_wakeup.clear()
            if self._stop_event.is_set():
                break
            try:
                self.reap_expired_sessions()
            except Exception:
                pass
            try:
                self._release_idle_memory()
            except Exception:
                logger.exception("Worker %s failed to release idle memory", self.name)


    def _target_device(self, dtype: torch.dtype) -> torch.device:
        """Select the storage device for ``dtype`` (falling back to CPU for unsupported MPS dtypes).

        Args:
            dtype: Tensor scalar dtype to store.

        Returns:
            Target :class:`torch.device`.
        """
        # Apple MPS does not support float64 or FP8 compute/casts; store those shards on CPU.
        if self.backend == Backend.MPS and dtype in _MPS_UNSUPPORTED_DTYPES:
            return torch.device(Backend.CPU)
        return self.device


    def _sync_device(self) -> None:
        """Wait for all queued GPU work, and let other threads run during the wait."""
        if self.backend == Backend.CUDA:
            torch.cuda.synchronize(self.device)
        elif self.backend == Backend.MPS:
            # torch.mps.synchronize() keeps the GIL. The worker could not answer a heartbeat during a
            # long prompt, and the controller would treat it as unreachable.
            event = torch.mps.event.Event()
            event.record()
            started = time.perf_counter()
            while not event.query():
                time.sleep(min(0.002, 0.00005 + (time.perf_counter() - started) / 50))


    def _restart_memory_peaks(self) -> dict[str, int]:
        """Report the largest memory use, free idle device memory, and start a new measurement.

        On CUDA the allocator holds more memory than the shards need, because it rounds sizes and
        keeps free blocks. The ``device`` values are this memory.

        Returns:
            Tier-0 bytes now and at the peak, and on CUDA also the bytes that the allocator holds.
        """
        found = {"tier0_bytes": self.store.tier0.total_bytes, "tier0_peak_bytes": self.store.tier0.reset_peak()}
        if self.backend == Backend.CUDA:
            found["device_peak_bytes"] = int(torch.cuda.max_memory_reserved(self.device))
            self._empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
            found["device_bytes"] = int(torch.cuda.memory_reserved(self.device))
        return found


    def _drain_device(self) -> None:
        """Wait for all queued GPU work before the worker stops. A failure is only logged."""
        try:
            self._sync_device()
        except Exception as exc:
            logger.warning("Worker %s could not wait for its GPU work: %s", self.name, exc)


    def _empty_cache(self) -> None:
        """Release cached allocator memory back to the GPU driver."""
        if self.backend == Backend.CUDA:
            torch.cuda.empty_cache()
        elif self.backend == Backend.MPS:
            torch.mps.empty_cache()


    @staticmethod
    def _materialize_view(base: torch.Tensor, view_spec: dict[str, Any] | None) -> torch.Tensor:
        """Apply an optional shard-local shape/stride/offset view specification onto ``base``.

        Args:
            base: Contiguous or strided base shard tensor stored on the worker.
            view_spec: Optional dictionary containing ``shape``, optional ``stride``,
                and optional ``offset``.

        Returns:
            Tensor view (or ``base`` unchanged when ``view_spec`` is ``None``).
        """
        if not view_spec or view_spec.get("shape") is None:
            return base
        shape = tuple(int(d) for d in view_spec["shape"])
        stride = view_spec.get("stride")
        offset = int(view_spec.get("offset", 0))
        src = base if base.is_contiguous() else base.contiguous()
        if view_spec.get("dtype") is not None:
            # The view reads the bytes as another number type. Its offset and strides count its own elements.
            src = cast_storage(src, name_to_dtype(str(view_spec["dtype"])))
        if stride is None:
            if offset == 0:
                return src.reshape(shape)
            numel = 1
            for d in shape:
                numel *= d
            return src.reshape(-1)[offset : offset + numel].reshape(shape)
        # as_strided counts from the start of the storage, so keep the offset of the shard itself.
        return src.as_strided(shape, tuple(int(s) for s in stride), int(src.storage_offset()) + offset)


    @staticmethod
    def _unpack_payload_part(
        payload: bytes,
        offset: int,
        nbytes: int,
        shape: Sequence[int] | None,
        dtype_name: str | None,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, int]:
        """Unpack an optional tensor slice from a concatenated binary RPC payload.

        Args:
            payload: Raw binary RPC payload buffer.
            offset: Byte offset at which this slice begins.
            nbytes: Byte length of this slice (``0`` when absent, or when the tensor has no elements).
            shape: Target tensor shape dimensions when present.
            dtype_name: Canonical wire dtype name when present.
            device: Target PyTorch device to move the unpacked tensor onto.

        Returns:
            Tuple of ``(tensor_or_none, next_offset)``.
        """
        if shape is None or dtype_name is None or (nbytes <= 0 and 0 not in shape):
            return None, offset
        chunk = payload[offset : offset + nbytes]
        tensor = unpack_tensor(chunk, list(shape), dtype_name).to(device=device)
        return tensor, offset + nbytes


    def _ensure_many_locked(
        self,
        sids: Sequence[int],
        protect: set[int],
    ) -> TierMoveStats:
        """Ensure multiple shards are ready for compute while protecting all of them.

        Args:
            sids: Sequence of shard identifiers required by an operation.
            protect: Shard IDs pinned against mutual eviction.

        Returns:
            Aggregated :class:`TierMoveStats` across any evictions and promotions.
        """
        if not sids:
            return TierMoveStats()
        _, stats = self.store.ensure_many_in_vram(list(sids), protect=protect)
        return stats


    def _promote_with_view_locked(
        self,
        sid: int,
        view_spec: dict[str, Any] | None,
        protect: set[int],
    ) -> tuple[torch.Tensor, torch.Tensor, TierMoveStats]:
        """Promote shard ``sid`` into Tier-0 (when it fits) and apply an optional local view spec.

        Args:
            sid: Shard identifier to promote.
            view_spec: Optional shard-local view descriptor.
            protect: Set of shard IDs protected from eviction.

        Returns:
            Tuple of ``(materialized_tensor, base_shard_tensor, movement_stats)``.
        """
        base, stats = self._ensure_in_tier0_locked(sid, protect)
        return self._materialize_view(base, view_spec), base, stats


    def _store_and_resp_locked(
        self,
        out_id: int,
        out: torch.Tensor,
        req: dict[str, Any],
        *,
        src_sid: int | None,
        protect: set[int],
        stats: TierMoveStats,
        store_tensor: torch.Tensor | None = None,
        force_tier1: bool = False,
        count_direct_tier1: bool = False,
    ) -> tuple[dict[str, Any], bytes]:
        """Persist ``store_tensor`` (or ``out``) into ``out_id`` and build a standard OK header.

        Args:
            out_id: Destination shard identifier.
            out: Logical operation output tensor (used for response shape/dtype).
            req: Originating RPC request dictionary.
            src_sid: Optional source shard ID whose metadata is inherited.
            protect: Set of protected shard IDs during budget eviction.
            stats: Prior tier movement stats accumulated during input promotion.
            store_tensor: Optional explicit tensor to store instead of ``out``
                (used when mutating a base shard in place through a view).
            force_tier1: Place ``to_store`` in Tier-1 even if it fits in Tier-0.
            count_direct_tier1: Increment ``direct_tier1_allocs`` when placed in Tier-1.

        Returns:
            Tuple of ``(response_header_dict, b"")``.
        """
        to_store = store_tensor if store_tensor is not None else out
        total_stats = stats + self._store_shard_locked(
            out_id,
            to_store,
            req,
            src_sid=src_sid,
            protect=protect | {out_id},
            force_tier1=force_tier1,
            count_direct_tier1=count_direct_tier1,
        )
        resp: dict[str, Any] = {
            "ok": True,
            "shape": list(out.shape),
            "dtype": dtype_to_name(out.dtype),
            **total_stats.to_rpc_fields(),
        }
        return resp, b""


    def _write_result_to_out_locked(
        self,
        out_id: int,
        res: torch.Tensor,
        req: dict[str, Any],
        *,
        out_view: dict[str, Any] | None,
        src_sid: int | None,
        protect: set[int],
        stats: TierMoveStats,
        store_tensor: torch.Tensor | None = None,
        force_tier1: bool = False,
        count_direct_tier1: bool = False,
    ) -> tuple[dict[str, Any], bytes]:
        """Store ``res`` into ``out_id`` directly or through a non-overlapping ``out_view``.

        Args:
            out_id: Destination shard identifier.
            res: Computed result tensor for this shard.
            req: Originating RPC request dictionary.
            out_view: Optional shard-local view descriptor on ``out_id``.
            src_sid: Optional source shard ID whose metadata is inherited.
            protect: Set of protected shard IDs during budget eviction.
            stats: Accumulated tier movement stats.
            store_tensor: Optional explicit tensor to store when ``out_view is None``.
            force_tier1: Place result in Tier-1 even if it fits in Tier-0.
            count_direct_tier1: Increment ``direct_tier1_allocs`` when placed in Tier-1.

        Returns:
            Tuple of ``(response_header_dict, b"")``.

        Raises:
            KeyError: If ``out_view`` is provided for an unknown ``out_id``.
        """
        if out_view is None:
            return self._store_and_resp_locked(
                out_id,
                res,
                req,
                src_sid=src_sid,
                protect=protect,
                stats=stats,
                store_tensor=store_tensor,
                force_tier1=force_tier1,
                count_direct_tier1=count_direct_tier1,
            )
        if out_id not in self.shards:
            raise KeyError(f"out_view destination shard {out_id} not found")
        out_protect = protect | {out_id}
        if not force_tier1 and self._is_host_tier_locked(out_id) and self.store.fits_in_tier0(self._nbytes(self.shards[out_id])):
            _, promo_stats = self._ensure_in_tier0_locked(out_id, out_protect)
            stats = stats + promo_stats
        # A view counts the elements in the normal order. The shard itself is stored again below.
        base_out = self.shards[out_id].contiguous()
        dst = self._materialize_view(base_out, out_view)
        if dst.dtype in FP8_DTYPES and dst.device.type == Backend.CPU and res.device.type != Backend.CPU:
            res_cast = res.detach().to(device=dst.device).to(dtype=dst.dtype)
        else:
            res_cast = res.to(device=dst.device, dtype=dst.dtype)
        dst.copy_(res_cast)
        return self._store_and_resp_locked(
            out_id,
            res,
            req,
            src_sid=src_sid,
            protect=out_protect,
            stats=stats,
            store_tensor=base_out,
            force_tier1=(self._is_host_tier_locked(out_id)),
            count_direct_tier1=False,
        )


    @staticmethod
    def _owned_copy(x: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """Convert ``x`` into a contiguous tensor that never shares storage with it.

        Args:
            x: Source tensor or view.
            dtype: Target dtype.
            device: Target device.

        Returns:
            Contiguous tensor with its own storage.
        """
        if device.type == x.device.type == Backend.MPS:
            copied = metal_copy(x, dtype)
            if copied is not None:
                return copied
        if device.type == Backend.CPU and x.device.type != Backend.CPU:
            out = x.to(device=device).to(dtype=dtype).contiguous()
        else:
            out = x.to(dtype=dtype).to(device=device).contiguous()
        if out.device == x.device and out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr():
            out = out.clone()
        return out


    def _shard_for_exec(
        self,
        sid: int,
        view_spec: dict[str, Any] | None,
        *,
        target_dev: torch.device | None = None,
        cpu_only: bool = False,
    ) -> torch.Tensor:
        """Load and materialize a shard view, moving it to CPU or ``target_dev`` if needed.

        Args:
            sid: Shard identifier.
            view_spec: Optional shard-local view descriptor.
            target_dev: Optional target execution device when ``cpu_only`` is ``False``.
            cpu_only: Force CPU placement when ``True``.

        Returns:
            Materialized tensor view on the requested device.
        """
        raw = self.shards[sid]
        if cpu_only and raw.device.type != Backend.CPU:
            raw = raw.detach().to(Backend.CPU)
        mat = self._materialize_view(raw, view_spec)
        if not cpu_only and target_dev is not None and mat.device != target_dev:
            mat = mat.to(device=target_dev)
        return mat


    def _load_tensor_or_payload_locked(
        self,
        sid: int | None,
        view_spec: dict[str, Any] | None,
        payload: bytes,
        offset: int,
        nbytes: int,
        shape: Sequence[int] | None,
        dtype_name: str | None,
        *,
        target_dev: torch.device,
        cpu_only: bool,
    ) -> tuple[torch.Tensor | None, int]:
        """Load a tensor either from local shard storage or a binary payload slice.

        Args:
            sid: Optional local shard identifier.
            view_spec: Optional shard-local view descriptor when ``sid`` is set.
            payload: Binary RPC payload buffer.
            offset: Current byte cursor within ``payload``.
            nbytes: Byte length of the payload slice when ``sid is None``.
            shape: Target tensor shape when unpacking from ``payload``.
            dtype_name: Canonical wire dtype name when unpacking from ``payload``.
            target_dev: Device to place the loaded tensor on when ``cpu_only`` is ``False``.
            cpu_only: Keep the returned tensor on CPU when ``True``.

        Returns:
            Tuple of ``(tensor_or_none, next_payload_offset)``.
        """
        if sid is not None:
            raw = self.shards[int(sid)]
            if cpu_only and raw.device.type != Backend.CPU:
                raw = raw.detach().to(Backend.CPU)
            mat = self._materialize_view(raw, view_spec)
            dest_dev = torch.device(Backend.CPU) if cpu_only else target_dev
            if mat.device != dest_dev:
                mat = mat.to(device=dest_dev)
            return mat, offset
        dest_dev = torch.device(Backend.CPU) if cpu_only else target_dev
        return self._unpack_payload_part(payload, offset, nbytes, shape, dtype_name, dest_dev)


    def _load_operand_locked(
        self, name: str, req: dict[str, Any], payload: bytes, offset: int, device: torch.device
    ) -> tuple[torch.Tensor | None, int]:
        """Load an optional operand that a request gives as a shard ID or as payload bytes.

        Args:
            name: Prefix of the request fields, such as ``"weight"`` for ``weight_id``.
            req: Request dictionary.
            payload: Binary RPC payload buffer.
            offset: Current byte cursor within ``payload``.
            device: Device that needs the operand.

        Returns:
            Tuple of ``(tensor_or_none, next_payload_offset)``.
        """
        return self._load_tensor_or_payload_locked(
            req.get(f"{name}_id"),
            req.get(f"{name}_view"),
            payload,
            offset,
            int(req.get(f"{name}_nbytes", 0)),
            req.get(f"{name}_shape"),
            req.get(f"{name}_dtype"),
            target_dev=device,
            cpu_only=False,
        )


    def _load_indices_locked(
        self,
        indices_spec: Sequence[dict[str, Any] | None],
        payload: bytes,
        offset: int,
        *,
        target_dev: torch.device,
        cpu_only: bool,
    ) -> tuple[list[torch.Tensor | None], int]:
        """Load a sequence of optional index tensors from shards or payload slices.

        Args:
            indices_spec: Sequence of ``None`` or index source descriptors.
            payload: Binary RPC payload buffer.
            offset: Starting byte cursor within ``payload``.
            target_dev: Target compute device when ``cpu_only`` is ``False``.
            cpu_only: Keep loaded index tensors on CPU when ``True``.

        Returns:
            Tuple of ``(loaded_indices, next_payload_offset)``.
        """
        loaded: list[torch.Tensor | None] = []
        cursor = offset
        for spec in indices_spec:
            if spec is None:
                loaded.append(None)
                continue
            idx_t, cursor = self._load_tensor_or_payload_locked(
                spec.get("id"),
                spec.get("view"),
                payload,
                cursor,
                int(spec.get("nbytes", 0)),
                spec.get("shape"),
                spec.get("dtype"),
                target_dev=target_dev,
                cpu_only=cpu_only,
            )
            loaded.append(idx_t)
        return loaded, cursor


    def _write_pair_to_out_locked(
        self,
        val_out_id: int,
        idx_out_id: int,
        vals: torch.Tensor,
        idxs: torch.Tensor,
        req: dict[str, Any],
        *,
        val_out_view: dict[str, Any] | None,
        idx_out_view: dict[str, Any] | None,
        src_sid: int,
        protect: set[int],
        stats: TierMoveStats,
        force_tier1: bool = False,
    ) -> tuple[dict[str, Any], bytes]:
        """Persist a ``(values, indices)`` tensor pair to worker output shards/views.

        Args:
            val_out_id: Destination shard ID for ``vals``.
            idx_out_id: Destination shard ID for ``idxs``.
            vals: Values result tensor.
            idxs: Indices result tensor.
            req: Originating RPC request dictionary.
            val_out_view: Optional non-overlapping view descriptor for ``val_out_id``.
            idx_out_view: Optional non-overlapping view descriptor for ``idx_out_id``.
            src_sid: Source shard ID for session metadata inheritance.
            protect: Protected shard IDs during eviction.
            stats: Accumulated tier movement statistics.
            force_tier1: Store outputs on Tier-1 CPU when ``True``.

        Returns:
            Standard OK response tuple ``(header_dict, b"")``.
        """
        pair_protect = set(protect)
        if val_out_view is not None:
            pair_protect.add(val_out_id)
        if idx_out_view is not None:
            pair_protect.add(idx_out_id)
        val_tier1 = force_tier1 or (
            val_out_view is None and self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(vals))
        )
        resp_v, _ = self._write_result_to_out_locked(
            val_out_id,
            vals,
            req,
            out_view=val_out_view,
            src_sid=src_sid,
            protect=pair_protect | {idx_out_id},
            stats=stats,
            force_tier1=val_tier1,
            count_direct_tier1=val_tier1 and val_out_view is None,
        )
        idx_tier1 = force_tier1 or (
            idx_out_view is None and self.store.host_tier_enabled and not self.store.fits_in_tier0(self._nbytes(idxs))
        )
        resp_i, _ = self._write_result_to_out_locked(
            idx_out_id,
            idxs,
            req,
            out_view=idx_out_view,
            src_sid=src_sid,
            protect=pair_protect | {val_out_id},
            stats=TierMoveStats(),
            force_tier1=idx_tier1,
            count_direct_tier1=idx_tier1 and idx_out_view is None,
        )
        for stat_key in (
            "evicted",
            "evictions_delta",
            "promotions_delta",
            "dma_to_tier1_bytes",
            "dma_to_tier0_bytes",
            "tier0_to_tier2_bytes",
            "tier2_to_tier0_bytes",
        ):
            val_i = resp_i.get(stat_key)
            if isinstance(val_i, int) and not isinstance(val_i, bool) and val_i > 0:
                prev_v = resp_v.get(stat_key, 0)
                resp_v[stat_key] = (prev_v if isinstance(prev_v, int) and not isinstance(prev_v, bool) else 0) + val_i
        return resp_v, b""

