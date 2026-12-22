"""Authenticated persistent worker-to-worker TCP peer links and demultiplexing."""

from __future__ import annotations

import hmac
import socket
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .. import protocol, transport
from ..enums import P2PAlgorithm, PeerFrameKind, WireCompression, WireDtype
from ..resilience import BackoffPolicy, enable_tcp_keepalive, resolve_connect_timeout_s
from .config import (
    p2p_disabled,
    resolve_p2p_algo,
    resolve_p2p_chunk_bytes,
    resolve_p2p_timeout_s,
)
from .jobs import _MAX_PENDING_CHUNKS, P2PJob

if TYPE_CHECKING:
    from ..worker import DensorWorker

_MAX_PENDING_JOBS: int = 64
_MAX_ABORT_CACHE: int = 2048
_HANDSHAKE_TIMEOUT_S: float = 5.0


def _shutdown_socket_quietly(sock: socket.socket) -> None:
    """Shut down a socket to wake its threads, and ignore a socket that is already closed.

    Args:
        sock: Socket handle to shut down.
    """
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def _close_socket_quietly(sock: socket.socket, *, shutdown: bool = False) -> None:
    """Close a socket while suppressing expected teardown ``OSError`` exceptions.

    Args:
        sock: Socket handle to close.
        shutdown: Whether to attempt ``SHUT_RDWR`` before closing to unblock readers.
    """
    if shutdown:
        _shutdown_socket_quietly(sock)
    try:
        sock.close()
    except OSError:
        pass


class PeerLink:
    """Persistent unidirectional outbound TCP link to one peer worker."""

    def __init__(
        self,
        *,
        peer_id: int,
        host: str,
        port: int,
        epoch: int,
        token: str,
        self_id: int,
        self_name: str,
        timeout_s: float,
        compression: WireCompression,
        compress_min_bytes: int | None = None,
    ) -> None:
        """Initialize link metadata without connecting.

        Args:
            peer_id: Destination peer worker ID.
            host: Destination hostname or IP.
            port: Destination TCP port.
            epoch: Topology epoch.
            token: Shared-secret peer handshake token.
            self_id: Local worker ID.
            self_name: Local worker name.
            timeout_s: Socket/connect timeout in seconds.
            compression: Locally configured wire compression mode.
            compress_min_bytes: Minimum payload bytes before applying wire compression.
        """
        self.peer_id: int = peer_id
        self.host: str = host
        self.port: int = int(port)
        self.epoch: int = int(epoch)
        self.token: str = token
        self.self_id: int = int(self_id)
        self.self_name: str = self_name
        self.timeout_s: float = max(0.05, float(timeout_s))
        self.compression: WireCompression = compression
        self.compress_min_bytes: int = transport.resolve_wire_compress_min_bytes(compress_min_bytes)
        self.peer_compression: WireCompression = WireCompression.OFF
        self.sock: socket.socket | None = None
        self.send_lock: threading.Lock = threading.Lock()
        self._handshake_sock: socket.socket | None = None
        self._closed: bool = False
        self.backoff: BackoffPolicy = BackoffPolicy.from_env()
        self.reconnect_count: int = 0
        self.degraded: bool = False
        self.last_error: str | None = None
        self._reconnect_attempts: int = 0
        self._next_retry_mono: float = 0.0

    def shutdown(self) -> None:
        """Mark the link closed and wake a thread that waits for the peer."""
        self._closed = True
        for active in (self._handshake_sock, self.sock):
            if active is not None:
                _shutdown_socket_quietly(active)

    def close(self, timeout_s: float = -1) -> None:
        """Close the underlying socket, if open.

        A thread can hold ``send_lock`` while it waits for a peer that does not answer. The shutdown
        wakes that thread, so that this method does not wait for the socket timeout.

        Args:
            timeout_s: Time limit for ``send_lock``, or ``-1`` for no limit. After the limit, the thread
                that holds the lock closes the socket.
        """
        self.shutdown()
        if not self.send_lock.acquire(timeout=timeout_s):
            return
        try:
            sock = self.sock
            self.sock = None
            if sock is not None:
                _close_socket_quietly(sock, shutdown=True)
        finally:
            self.send_lock.release()

    def _connect_locked(self) -> socket.socket:
        """Dial the peer with keepalive and bounded connect timeout, then handshake.

        Returns:
            Connected socket after a successful handshake.

        Raises:
            OSError: If connection or handshake fails.
            ValueError: If the peer rejects the handshake.
        """
        connect_timeout_s = min(self.timeout_s, resolve_connect_timeout_s())
        sock = socket.create_connection((self.host, self.port), timeout=max(0.05, connect_timeout_s))
        self._handshake_sock = sock
        try:
            if self._closed:
                raise OSError(f"P2P link to peer {self.peer_id} is closed")
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            enable_tcp_keepalive(sock)
            sock.settimeout(self.timeout_s)
            hello = {
                "cmd": PeerFrameKind.HELLO.value,
                "epoch": self.epoch,
                "token": self.token,
                "from_id": self.self_id,
                "from_name": self.self_name,
                "capabilities": {
                    "compression": [self.compression.value] if self.compression != WireCompression.OFF else [],
                },
            }
            protocol.send_frame(sock, hello, b"")
            ack, _ = protocol.recv_frame(sock)
            if ack.get("cmd") != PeerFrameKind.HELLO_ACK.value or not ack.get("ok", False):
                raise ValueError(f"Peer {self.peer_id} rejected P2P handshake: {ack.get('error', 'unknown error')}")
            if int(ack.get("epoch", -1)) != self.epoch:
                raise ValueError(f"Peer {self.peer_id} handshake epoch mismatch: {ack.get('epoch')} != {self.epoch}")
            caps = ack.get("capabilities") or {}
            compressions = caps.get("compression", []) if isinstance(caps, dict) else []
            if self.compression != WireCompression.OFF and self.compression.value in compressions:
                self.peer_compression = self.compression
            else:
                self.peer_compression = WireCompression.OFF
            self.degraded = False
            self.last_error = None
            self._reconnect_attempts = 0
            self._next_retry_mono = 0.0
            return sock
        except EOFError as exc:
            _close_socket_quietly(sock)
            raise ConnectionError(f"Peer {self.peer_id} closed the connection during the handshake") from exc
        except Exception:
            _close_socket_quietly(sock)
            raise
        finally:
            self._handshake_sock = None

    def connect(self) -> None:
        """Establish the outbound peer connection if not already open.

        Raises:
            OSError: If connection or handshake fails.
        """
        with self.send_lock:
            if self._closed:
                raise OSError(f"P2P link to peer {self.peer_id} is closed")
            if self.sock is None:
                self.sock = self._connect_locked()

    def connect_with_backoff(self, *, force: bool = False) -> bool:
        """Attempt to connect while respecting exponential backoff cooldowns.

        Args:
            force: Bypass backoff timer and dial immediately when ``True``.

        Returns:
            ``True`` if the link is connected, otherwise ``False``.
        """
        with self.send_lock:
            if self._closed:
                return False
            if self.sock is not None:
                return True
            if not force and time.monotonic() < self._next_retry_mono:
                return False
            try:
                self.sock = self._connect_locked()
                self.reconnect_count += 1
                return True
            except (OSError, ValueError) as exc:
                self.degraded = True
                self.last_error = str(exc)
                self._reconnect_attempts += 1
                self._next_retry_mono = time.monotonic() + self.backoff.compute_delay(self._reconnect_attempts)
                return False

    def send(self, header: dict[str, Any], payload: Any) -> int:
        """Send one framed peer message, transparently reconnecting once on stale socket.

        Args:
            header: JSON-serializable frame header.
            payload: Binary payload bytes or native WirePayload.

        Returns:
            Total wire bytes transmitted.

        Raises:
            OSError: If the link cannot connect or the write fails after reconnect.
        """
        with self.send_lock:
            if self._closed:
                raise OSError(f"P2P link to peer {self.peer_id} is closed")
            was_existing = self.sock is not None
            if self.sock is None:
                try:
                    self.sock = self._connect_locked()
                except (OSError, ValueError) as exc:
                    self.degraded = True
                    self.last_error = str(exc)
                    self._reconnect_attempts += 1
                    self._next_retry_mono = time.monotonic() + self.backoff.compute_delay(self._reconnect_attempts)
                    raise
            wire_header = dict(header)
            wire_payload = payload
            if (
                self.peer_compression != WireCompression.OFF
                and "shape" in wire_header
                and "dtype" in wire_header
                and wire_payload
            ):
                wire_header, wire_payload = transport.encode_frame_payload(
                    wire_header,
                    wire_payload,
                    compression=self.peer_compression,
                    wire_dtype=WireDtype.OFF,
                    min_bytes=self.compress_min_bytes,
                )
            for attempt in range(2):
                sock = self.sock
                if sock is None:
                    try:
                        sock = self._connect_locked()
                        self.sock = sock
                        self.reconnect_count += 1
                    except (OSError, ValueError) as exc:
                        self.degraded = True
                        self.last_error = str(exc)
                        self._reconnect_attempts += 1
                        self._next_retry_mono = time.monotonic() + self.backoff.compute_delay(self._reconnect_attempts)
                        raise
                try:
                    sent = protocol.send_frame_counted(sock, wire_header, wire_payload)
                    self.degraded = False
                    self.last_error = None
                    return sent
                except OSError as exc:
                    handle = self.sock
                    self.sock = None
                    if handle is not None:
                        _close_socket_quietly(handle)
                    if attempt == 0 and was_existing and not self._closed:
                        was_existing = False
                        continue
                    self.degraded = True
                    self.last_error = str(exc)
                    self._reconnect_attempts += 1
                    self._next_retry_mono = time.monotonic() + self.backoff.compute_delay(self._reconnect_attempts)
                    raise
            raise OSError(f"P2P send failed to peer {self.peer_id}")


class PeerTable:
    """Worker-side peer topology, authenticated links, and job frame demultiplexer."""

    def __init__(
        self,
        worker: DensorWorker,
        *,
        chunk_bytes: int | None = None,
        timeout_s: float | None = None,
        algo: P2PAlgorithm | str | None = None,
        compression: WireCompression = WireCompression.OFF,
    ) -> None:
        """Initialize an unconfigured peer table bound to ``worker``.

        Args:
            worker: Owning :class:`DensorWorker` instance.
            chunk_bytes: Optional default chunk size override.
            timeout_s: Optional timeout override.
            algo: Optional collective algorithm override.
            compression: Local wire compression mode to offer peers.
        """
        self.worker: DensorWorker = worker
        self.lock: threading.RLock = threading.RLock()
        self.epoch: int = 0
        self.topology_id: str = ""
        self.token: str = ""
        self.self_id: int = 0
        self.self_name: str = str(getattr(worker, "name", "worker"))
        self.peers: dict[int, dict[str, Any]] = {}
        self.links: dict[int, PeerLink] = {}
        self.jobs: dict[str, P2PJob] = {}
        self.pending: OrderedDict[str, deque[tuple[int, dict[str, Any], Any]]] = OrderedDict()
        self._early_aborts: OrderedDict[str, str] = OrderedDict()
        self._aborted_jobs: OrderedDict[str, None] = OrderedDict()
        self._abort_notified: OrderedDict[tuple[str, int], None] = OrderedDict()
        self._inbound_socks: dict[tuple[int, int], set[socket.socket]] = {}
        self.chunk_bytes: int = resolve_p2p_chunk_bytes(chunk_bytes)
        self.timeout_s: float = resolve_p2p_timeout_s(timeout_s)
        self.algo: P2PAlgorithm = resolve_p2p_algo(algo)
        self.compression: WireCompression = compression
        self.disabled: bool = p2p_disabled()
        self._closed: bool = False
        self._helpers: list[threading.Thread] = []
        self.stats: dict[str, int] = {
            "bytes_sent": 0,
            "bytes_received": 0,
            "frames_sent": 0,
            "frames_received": 0,
            "jobs_completed": 0,
            "jobs_failed": 0,
            "handshake_failures": 0,
        }

    def start_helper(self, target: Callable[..., None], *args: Any) -> threading.Thread | None:
        """Start a helper thread that ``join_p2p_jobs`` can join.

        Args:
            target: Function to run.
            *args: Arguments of ``target``.

        Returns:
            Started thread, or ``None`` when the table is closed.
        """
        with self.lock:
            if self._closed:
                return None
            thread = threading.Thread(target=target, args=args, daemon=True)
            self._helpers = [t for t in self._helpers if t.is_alive()]
            self._helpers.append(thread)
            thread.start()
        return thread

    def helper_threads(self) -> list[threading.Thread]:
        """Return the helper threads that can still run.

        Returns:
            Copy of the helper thread list.
        """
        with self.lock:
            return list(self._helpers)

    def _record_early_abort_locked(self, job_id: str, message: str) -> None:
        """Record an early or overflow abort under ``self.lock``.

        Args:
            job_id: Job identifier.
            message: Abort reason text.
        """
        self._early_aborts[job_id] = message
        self._early_aborts.move_to_end(job_id)
        while len(self._early_aborts) > _MAX_ABORT_CACHE:
            self._early_aborts.popitem(last=False)

    def _record_aborted_job_locked(self, job_id: str) -> None:
        """Remember an aborted job ID so late frames arriving after unregister are dropped.

        Args:
            job_id: Job identifier.
        """
        self._aborted_jobs[job_id] = None
        self._aborted_jobs.move_to_end(job_id)
        while len(self._aborted_jobs) > _MAX_ABORT_CACHE:
            self._aborted_jobs.popitem(last=False)

    def configure(self, req: dict[str, Any]) -> dict[str, Any]:
        """Install a controller-distributed topology map and reset old links/jobs.

        Args:
            req: ``P2P_CONFIGURE`` request dictionary.

        Returns:
            Status dictionary describing the configured self identity and peers.

        Raises:
            ValueError: If epoch is non-positive/stale or token is empty.
            RuntimeError: If another controller topology currently has active P2P jobs.
        """
        old_links: list[PeerLink] = []
        old_jobs: list[P2PJob] = []
        with self.lock:
            epoch = int(req.get("epoch", self.epoch + 1))
            token = str(req.get("token", ""))
            req_topology_id = str(req.get("topology_id") or "")
            if epoch <= 0:
                raise ValueError(f"P2P_CONFIGURE requires epoch > 0, got {epoch}")
            if epoch <= self.epoch:
                raise ValueError(f"Stale P2P_CONFIGURE epoch {epoch} <= current {self.epoch}")
            if not token:
                raise ValueError("P2P_CONFIGURE requires a non-empty shared token")
            if self.jobs and self.topology_id and req_topology_id != self.topology_id:
                raise RuntimeError(
                    f"Conflicting P2P_CONFIGURE from topology {req_topology_id!r} "
                    f"while {len(self.jobs)} job(s) are active on topology {self.topology_id!r}"
                )
            self.epoch = epoch
            self.topology_id = req_topology_id
            self.token = token
            self.self_id = int(req.get("self_id", 0))
            self.self_name = str(req.get("self_name", self.self_name))
            if req.get("chunk_bytes") is not None:
                self.chunk_bytes = resolve_p2p_chunk_bytes(int(req["chunk_bytes"]))
            if req.get("timeout_s") is not None:
                self.timeout_s = resolve_p2p_timeout_s(float(req["timeout_s"]))
            if req.get("algo") is not None:
                self.algo = resolve_p2p_algo(str(req["algo"]))
            peers: dict[int, dict[str, Any]] = {}
            raw_peers = req.get("peers", [])
            if isinstance(raw_peers, list):
                for entry in raw_peers:
                    if not isinstance(entry, dict):
                        continue
                    pid = int(entry["id"])
                    peers[pid] = {
                        "id": pid,
                        "name": str(entry.get("name", f"worker-{pid}")),
                        "host": str(entry.get("host", "127.0.0.1")),
                        "port": int(entry.get("port", 7701)),
                    }
            self.peers = peers
            old_links = list(self.links.values())
            self.links = {}
            for key, socks in list(self._inbound_socks.items()):
                if key[1] != epoch:
                    # The serving thread takes this lock before it closes its socket, so the file
                    # numbers are still valid here.
                    for sock in socks:
                        _shutdown_socket_quietly(sock)
                    self._inbound_socks.pop(key, None)
            old_jobs = list(self.jobs.values())
            self.jobs.clear()
            self.pending.clear()
            self._early_aborts.clear()
            self._aborted_jobs.clear()
            self._abort_notified.clear()
        for job in old_jobs:
            job.abort(f"topology epoch changed to {epoch}")
        for link in old_links:
            link.close()
        status = self.status()
        if not self.disabled and peers:
            self.start_helper(self._warm_links)
        return {"ok": True, **status}

    def close_all(self, timeout_s: float = 5.0) -> None:
        """Abort active jobs, close the outbound links, and shut down the inbound sockets.

        The thread that serves an inbound socket closes it.

        Args:
            timeout_s: Total time limit in seconds for the send locks of the links.
        """
        deadline = time.monotonic() + timeout_s
        with self.lock:
            self._closed = True
            links = list(self.links.values())
            self.links = {}
            for socks in self._inbound_socks.values():
                for sock in socks:
                    _shutdown_socket_quietly(sock)
            self._inbound_socks.clear()
            jobs = list(self.jobs.values())
            self.jobs.clear()
            self.pending.clear()
            self._early_aborts.clear()
            self._aborted_jobs.clear()
            self._abort_notified.clear()
        for job in jobs:
            job.abort("worker closing")
        for link in links:
            link.shutdown()
        for link in links:
            link.close(max(0.0, deadline - time.monotonic()))

    def _warm_links(self) -> None:
        """Best-effort background connection establishment for configured peers."""
        with self.lock:
            if self._closed or self.disabled:
                return
            peer_ids = list(self.peers.keys())
        for peer_id in peer_ids:
            try:
                self._get_link(peer_id).connect()
            except Exception:
                pass

    def status(self) -> dict[str, Any]:
        """Return topology, link, and cumulative traffic telemetry.

        Returns:
            JSON-serializable status dictionary.
        """
        with self.lock:
            peers = []
            for pid, info in sorted(self.peers.items()):
                link = self.links.get(pid)
                peers.append(
                    {
                        "id": pid,
                        "name": info.get("name", f"worker-{pid}"),
                        "host": info.get("host"),
                        "port": info.get("port"),
                        "connected": bool(link is not None and link.sock is not None),
                        "reconnect_count": int(link.reconnect_count) if link is not None else 0,
                        "degraded": bool(link.degraded) if link is not None else False,
                        "last_error": link.last_error if link is not None else None,
                    }
                )
            return {
                "enabled": not self.disabled,
                "epoch": self.epoch,
                "topology_id": self.topology_id,
                "self_id": self.self_id,
                "self_name": self.self_name,
                "self_host": getattr(self.worker, "advertise_host", None),
                "self_port": getattr(self.worker, "advertise_port", None),
                "algo": self.algo.value,
                "chunk_bytes": self.chunk_bytes,
                "timeout_s": self.timeout_s,
                "peers": peers,
                "stats": dict(self.stats),
                "active_jobs": len(self.jobs),
            }

    def _get_link(self, peer_id: int) -> PeerLink:
        """Return a connected link for ``peer_id``, creating it if necessary.

        Args:
            peer_id: Peer worker ID.

        Returns:
            :class:`PeerLink` instance.

        Raises:
            RuntimeError: If P2P transport is disabled.
            ValueError: If ``peer_id`` is this worker's own ID.
            KeyError: If the peer is unknown in the topology.
        """
        with self.lock:
            if self._closed:
                raise RuntimeError("P2P peer table is closed")
            if self.disabled:
                raise RuntimeError("P2P transport is disabled")
            info = self.peers.get(int(peer_id))
            if info is None:
                if int(peer_id) == self.self_id:
                    raise ValueError(f"Cannot open a peer link to self worker {peer_id}")
                raise KeyError(f"Unknown P2P peer_id={peer_id}")
            link = self.links.get(int(peer_id))
            if link is None:
                link = PeerLink(
                    peer_id=int(peer_id),
                    host=str(info["host"]),
                    port=int(info["port"]),
                    epoch=self.epoch,
                    token=self.token,
                    self_id=self.self_id,
                    self_name=self.self_name,
                    timeout_s=self.timeout_s,
                    compression=self.compression,
                    compress_min_bytes=getattr(self.worker, "wire_compress_min_bytes", None),
                )
                self.links[int(peer_id)] = link
        return link

    def send_frame(self, peer_id: int, header: dict[str, Any], payload: Any) -> int:
        """Send a framed peer message, update traffic counters, and return wire bytes.

        Args:
            peer_id: Destination peer worker ID.
            header: Frame header dictionary.
            payload: Binary payload.

        Returns:
            Actual wire bytes transmitted.

        Raises:
            Exception: Propagates link connection/write failures.
        """
        link = self._get_link(peer_id)
        frame_header = dict(header)
        frame_header.setdefault("epoch", self.epoch)
        wire_bytes = link.send(frame_header, payload)
        with self.lock:
            self.stats["bytes_sent"] += wire_bytes
            self.stats["frames_sent"] += 1
        return wire_bytes

    def register_job(self, job_id: str, timeout_s: float, peer_ids: set[int] | None = None) -> P2PJob:
        """Create and register a job inbox, draining early frames or applying early aborts.

        Args:
            job_id: Unique job identifier.
            timeout_s: Per-frame timeout in seconds.
            peer_ids: Optional expected peer set.

        Returns:
            Registered :class:`P2PJob`.

        Raises:
            RuntimeError: If the table is closed.
        """
        job = P2PJob(job_id, timeout_s, peer_ids)
        with self.lock:
            if self._closed:
                raise RuntimeError("P2P peer table is closed")
            early_abort = self._early_aborts.pop(job_id, None)
            if early_abort is not None:
                self.pending.pop(job_id, None)
                job.abort(early_abort)
                self.jobs[job_id] = job
                return job
            early = self.pending.pop(job_id, None)
            self.jobs[job_id] = job
            if early:
                for peer_id, header, payload in early:
                    overflow = job.put_frame(peer_id, header, payload)
                    if overflow is not None:
                        break
        return job

    def get_job(self, job_id: str) -> P2PJob | None:
        """Return a registered job by ID.

        Args:
            job_id: Job identifier.

        Returns:
            The job or ``None`` if absent.
        """
        with self.lock:
            return self.jobs.get(job_id)

    def unregister_job(self, job_id: str) -> None:
        """Remove a completed or aborted job from the registry.

        Args:
            job_id: Job identifier.
        """
        with self.lock:
            job = self.jobs.pop(job_id, None)
            if job is not None and job.aborted is not None:
                self._record_aborted_job_locked(job_id)

    def deliver(
        self,
        peer_id: int,
        header: dict[str, Any],
        payload: Any,
        *,
        conn_epoch: int | None = None,
    ) -> None:
        """Route a received peer frame to its job inbox or bounded pending buffer.

        Args:
            peer_id: Source peer worker ID.
            header: Frame JSON header.
            payload: Binary payload.
            conn_epoch: Epoch negotiated on the inbound socket, if known.
        """
        cmd = str(header.get("cmd", ""))
        job_id = str(header.get("job_id", ""))
        peer_len = len(payload) if payload is not None else 0
        target_job: P2PJob | None = None
        with self.lock:
            if conn_epoch is not None and conn_epoch != self.epoch:
                return
            if header.get("epoch") is not None and int(header["epoch"]) != self.epoch:
                return
            self.stats["bytes_received"] += peer_len
            self.stats["frames_received"] += 1
            job = self.jobs.get(job_id)
            if cmd == PeerFrameKind.ABORT.value:
                err_msg = f"Peer {peer_id} aborted job: {header.get('error', 'unknown error')}"
                self._record_aborted_job_locked(job_id)
                if job is not None:
                    job.abort(err_msg)
                else:
                    self.pending.pop(job_id, None)
                    self._record_early_abort_locked(job_id, err_msg)
                return
            if job is not None:
                target_job = job
            else:
                if job_id in self._early_aborts or job_id in self._aborted_jobs:
                    return
                q = self.pending.get(job_id)
                if q is None:
                    while len(self.pending) >= _MAX_PENDING_JOBS:
                        self.pending.popitem(last=False)
                    q = deque()
                    self.pending[job_id] = q
                else:
                    self.pending.move_to_end(job_id)
                if len(q) >= _MAX_PENDING_CHUNKS:
                    self.pending.pop(job_id, None)
                    self._record_early_abort_locked(
                        job_id,
                        f"P2P job {job_id}: early frame queue overflow (>={_MAX_PENDING_CHUNKS})",
                    )
                    return
                q.append((int(peer_id), dict(header), payload))
                return
        overflow_msg = target_job.put_frame(int(peer_id), header, payload)
        if overflow_msg is not None:
            self.abort_job(job_id, overflow_msg)

    def abort_job(self, job_id: str, error: str) -> None:
        """Abort a local job and send deduplicated ``ABORT`` frames to linked peers.

        Args:
            job_id: Job identifier.
            error: Human-readable error description.
        """
        peers_to_notify: list[int] = []
        with self.lock:
            job = self.jobs.get(job_id)
            self._record_aborted_job_locked(job_id)
            raw_peers = list(job.peer_ids) if job is not None else []
            for peer_id in raw_peers:
                if peer_id == self.self_id:
                    continue
                key = (job_id, int(peer_id))
                if key in self._abort_notified:
                    continue
                self._abort_notified[key] = None
                self._abort_notified.move_to_end(key)
                while len(self._abort_notified) > _MAX_ABORT_CACHE:
                    self._abort_notified.popitem(last=False)
                peers_to_notify.append(int(peer_id))
        if job is not None:
            job.abort(error)
        for peer_id in peers_to_notify:
            self.start_helper(self._send_abort, peer_id, job_id, error)

    def _send_abort(self, peer_id: int, job_id: str, error: str) -> None:
        """Best-effort send of one ABORT frame to a peer.

        Args:
            peer_id: Destination peer worker ID.
            job_id: Job identifier.
            error: Error text.
        """
        try:
            self.send_frame(
                peer_id,
                {"cmd": PeerFrameKind.ABORT.value, "job_id": job_id, "error": error},
                b"",
            )
        except Exception:
            pass

    def fail_peer(self, peer_id: int, error: str, *, conn_epoch: int | None = None) -> None:
        """Fail active current-epoch jobs involving a disconnected inbound peer.

        Args:
            peer_id: Disconnected peer worker ID.
            error: Error description.
            conn_epoch: Epoch of the disconnected inbound socket, if known.
        """
        with self.lock:
            if conn_epoch is not None and conn_epoch != self.epoch:
                return
            targets = [job for job in self.jobs.values() if peer_id in job.peer_ids or not job.peer_ids]
        for job in targets:
            job.abort(f"Peer {peer_id} disconnected: {error}")

    def _send_handshake_rejection(self, sock: socket.socket, error: str) -> None:
        """Send ``PEER_HELLO_ACK {ok: False, error}`` best-effort before closing.

        Args:
            sock: Accepted peer socket.
            error: Human-readable rejection reason.
        """
        try:
            enable_tcp_keepalive(sock)
            sock.settimeout(min(_HANDSHAKE_TIMEOUT_S, self.timeout_s))
            protocol.send_frame(
                sock,
                {"cmd": PeerFrameKind.HELLO_ACK.value, "ok": False, "error": error},
                b"",
            )
        except OSError:
            pass

    def serve_inbound(self, sock: socket.socket, hello: dict[str, Any]) -> None:
        """Validate a peer handshake and consume frames from an inbound peer connection.

        The caller closes ``sock``.

        Args:
            sock: Accepted TCP socket.
            hello: First decoded frame containing ``PEER_HELLO`` metadata.

        Raises:
            ValueError: If the peer handshake is invalid.
            OSError: If socket I/O fails.
        """
        if str(hello.get("cmd")) != PeerFrameKind.HELLO.value:
            self._send_handshake_rejection(sock, "Expected PEER_HELLO handshake frame")
            raise ValueError("Expected PEER_HELLO handshake frame")

        conn_epoch: int
        peer_id: int
        ack: dict[str, Any]
        err_msg: str | None = None
        with self.lock:
            expected_token = self.token
            epoch = self.epoch
            if self.disabled:
                err_msg = "P2P transport is disabled"
            elif epoch <= 0 or not expected_token:
                self.stats["handshake_failures"] += 1
                err_msg = "P2P peer table is not configured"
            elif not hmac.compare_digest(str(hello.get("token", "")), expected_token):
                self.stats["handshake_failures"] += 1
                err_msg = "Invalid P2P handshake token"
            elif int(hello.get("epoch", -1)) != epoch:
                self.stats["handshake_failures"] += 1
                err_msg = f"P2P handshake epoch mismatch: {hello.get('epoch')} != {epoch}"
            else:
                peer_id = int(hello.get("from_id", -1))
                if peer_id == self.self_id:
                    self.stats["handshake_failures"] += 1
                    err_msg = "P2P peer handshake from self ID"
                elif self.peers and peer_id not in self.peers:
                    self.stats["handshake_failures"] += 1
                    err_msg = f"Unknown P2P peer_id={peer_id}"
            if err_msg is None:
                conn_epoch = epoch
                self._inbound_socks.setdefault((peer_id, conn_epoch), set()).add(sock)
                ack = {
                    "cmd": PeerFrameKind.HELLO_ACK.value,
                    "ok": True,
                    "epoch": epoch,
                    "self_id": self.self_id,
                    "self_name": self.self_name,
                    "capabilities": {
                        "compression": [self.compression.value] if self.compression != WireCompression.OFF else [],
                    },
                }

        if err_msg is not None:
            self._send_handshake_rejection(sock, err_msg)
            raise ValueError(err_msg)

        try:
            enable_tcp_keepalive(sock)
            sock.settimeout(min(_HANDSHAKE_TIMEOUT_S, self.timeout_s))
            protocol.send_frame(sock, ack, b"")
            # Poll with a bounded read timeout so epoch changes or close_all()
            # wake blocked readers cleanly across macOS and Linux.
            sock.settimeout(0.5)
            while True:
                if self._closed or self.epoch != conn_epoch:
                    break
                try:
                    header, payload = protocol.recv_frame(sock)
                except TimeoutError:
                    continue
                if not isinstance(header, dict):
                    raise ValueError("Malformed peer frame header")
                self.deliver(peer_id, header, payload, conn_epoch=conn_epoch)
                header = {}
                payload = b""
        except (EOFError, OSError, RuntimeError, ValueError) as exc:
            if not self._closed:
                self.fail_peer(peer_id, str(exc), conn_epoch=conn_epoch)
        finally:
            with self.lock:
                socks = self._inbound_socks.get((peer_id, conn_epoch))
                if socks is not None:
                    socks.discard(sock)
                    if not socks:
                        self._inbound_socks.pop((peer_id, conn_epoch), None)
