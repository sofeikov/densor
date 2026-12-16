"""Direct worker-to-worker P2P mesh links, jobs, and controller planning helpers."""

from __future__ import annotations

import hmac
import itertools
import os
import socket
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import torch

from . import protocol, transport
from .enums import (
    Backend,
    MemoryTier,
    P2PAlgorithm,
    P2PCollectiveOp,
    PeerFrameKind,
    RpcCommand,
    WireCompression,
    WireDtype,
)
from .logging_utils import get_logger

logger = get_logger(__name__)

_DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024
_DEFAULT_TIMEOUT_S = 60.0
_MAX_PENDING_CHUNKS = 8
_MAX_PENDING_JOBS = 64


def resolve_p2p_chunk_bytes(explicit: int | None = None) -> int:
    """Resolve the default P2P streaming chunk size in bytes.

    Args:
        explicit: Optional explicit chunk byte size.

    Returns:
        Positive chunk size in bytes.
    """
    if explicit is not None:
        return max(1, int(explicit))
    raw = os.environ.get("DENSOR_P2P_CHUNK_BYTES", "").strip()
    if not raw:
        return _DEFAULT_CHUNK_BYTES
    try:
        return max(1, int(raw))
    except ValueError:
        return _DEFAULT_CHUNK_BYTES


def resolve_p2p_timeout_s(explicit: float | None = None) -> float:
    """Resolve the per-chunk P2P receive/send timeout in seconds.

    Args:
        explicit: Optional explicit timeout.

    Returns:
        Positive timeout in seconds.
    """
    if explicit is not None:
        return max(0.05, float(explicit))
    raw = os.environ.get("DENSOR_P2P_TIMEOUT_S", "").strip()
    if not raw:
        return _DEFAULT_TIMEOUT_S
    try:
        return max(0.05, float(raw))
    except ValueError:
        return _DEFAULT_TIMEOUT_S


def resolve_p2p_algo(explicit: P2PAlgorithm | str | None = None) -> P2PAlgorithm:
    """Resolve the collective algorithm selection from an explicit value or environment.

    Args:
        explicit: Optional algorithm enum or string.

    Returns:
        Canonical :class:`P2PAlgorithm` member.

    Raises:
        ValueError: If an unknown algorithm string is supplied.
    """
    raw = explicit if explicit is not None else os.environ.get("DENSOR_P2P_ALGO", "")
    if isinstance(raw, P2PAlgorithm):
        return raw
    text = str(raw).strip().lower()
    if text in ("", "ring"):
        return P2PAlgorithm.RING
    if text == "tree":
        return P2PAlgorithm.TREE
    raise ValueError(f"Unsupported P2P algorithm: {raw!r}")


def p2p_disabled() -> bool:
    """Return whether P2P transport is explicitly disabled via environment.

    Returns:
        ``True`` when ``DENSOR_P2P_DISABLE`` is set to a truthy value.
    """
    raw = os.environ.get("DENSOR_P2P_DISABLE", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


class P2PJob:
    """Per-job peer frame inbox with bounded buffering and abort propagation."""

    def __init__(self, job_id: str, timeout_s: float, peer_ids: set[int] | None = None) -> None:
        """Initialize a job inbox.

        Args:
            job_id: Unique job identifier.
            timeout_s: Per-frame receive timeout in seconds.
            peer_ids: Optional set of expected peer worker IDs.
        """
        self.job_id: str = job_id
        self.timeout_s: float = float(timeout_s)
        self.peer_ids: set[int] = set(peer_ids or set())
        self.cond: threading.Condition = threading.Condition()
        self.incoming: dict[int, deque[tuple[int, dict[str, Any], Any]]] = {}
        self.aborted: str | None = None
        self.send_seq: dict[int, int] = {}
        self.recv_seq: dict[int, int] = {}
        self.bytes_sent: int = 0
        self.bytes_received: int = 0
        self.chunks_sent: int = 0
        self.chunks_received: int = 0

    def next_send_seq(self, peer_id: int) -> int:
        """Allocate and return the next outgoing streaming sequence number.

        Args:
            peer_id: Destination peer worker ID.

        Returns:
            Monotonic per-(job, peer) sequence number starting at zero.
        """
        seq = self.send_seq.get(peer_id, 0)
        self.send_seq[peer_id] = seq + 1
        return seq

    def put_frame(self, peer_id: int, header: dict[str, Any], payload: Any) -> None:
        """Enqueue a received chunk frame with bounded backpressure.

        Args:
            peer_id: Source peer worker ID.
            header: Frame JSON dictionary.
            payload: Frame binary payload.

        Raises:
            RuntimeError: If the job has been aborted.
        """
        with self.cond:
            while self.aborted is None and len(self.incoming.get(peer_id, ())) >= _MAX_PENDING_CHUNKS:
                self.cond.wait(timeout=0.1)
            if self.aborted is not None:
                raise RuntimeError(self.aborted)
            self.incoming.setdefault(peer_id, deque()).append((int(header.get("seq", 0)), header, payload))
            self.bytes_received += len(payload) if payload is not None else 0
            self.chunks_received += 1
            self.cond.notify_all()

    def recv_frame(self, peer_id: int, timeout_s: float | None = None) -> tuple[dict[str, Any], Any]:
        """Receive the next in-order chunk frame from ``peer_id``.

        Args:
            peer_id: Source peer worker ID.
            timeout_s: Optional receive timeout override.

        Returns:
            Tuple of ``(header, payload)``.

        Raises:
            RuntimeError: If the job was aborted.
            TimeoutError: If no frame arrives before the timeout.
        """
        limit = self.timeout_s if timeout_s is None else max(0.01, float(timeout_s))
        deadline = time.monotonic() + limit
        with self.cond:
            queue = self.incoming.setdefault(peer_id, deque())
            while True:
                if self.aborted is not None:
                    raise RuntimeError(self.aborted)
                if queue:
                    seq, header, payload = queue.popleft()
                    expected = self.recv_seq.get(peer_id, 0)
                    if seq != expected:
                        msg = f"P2P job {self.job_id}: out-of-order chunk from peer {peer_id}: got {seq}, expected {expected}"
                        self.aborted = msg
                        self.cond.notify_all()
                        raise RuntimeError(msg)
                    self.recv_seq[peer_id] = expected + 1
                    self.cond.notify_all()
                    return header, payload
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    msg = f"P2P job {self.job_id}: timed out waiting for chunk from peer {peer_id}"
                    self.aborted = msg
                    self.cond.notify_all()
                    raise TimeoutError(msg)
                self.cond.wait(timeout=min(remaining, 0.1))

    def abort(self, message: str) -> None:
        """Mark the job aborted and wake any waiters.

        Args:
            message: Human-readable error description.
        """
        with self.cond:
            if self.aborted is None:
                self.aborted = message
            self.cond.notify_all()


class P2PJobFuture:
    """Waitable handle for a worker-side P2P job thread."""

    def __init__(self, job: P2PJob) -> None:
        """Initialize a future bound to ``job``.

        Args:
            job: Underlying P2P job state.
        """
        self.job: P2PJob = job
        self.job_id: str = job.job_id
        self.done: threading.Event = threading.Event()
        self.result: dict[str, Any] | None = None
        self.error: BaseException | None = None
        self.thread: threading.Thread | None = None

    def set_result(self, result: dict[str, Any]) -> None:
        """Record a successful job result.

        Args:
            result: Result dictionary returned by the worker job.
        """
        self.result = result
        self.done.set()

    def set_error(self, error: BaseException) -> None:
        """Record a failed job error.

        Args:
            error: Exception raised by the job.
        """
        self.error = error
        self.done.set()

    def wait(self, timeout_s: float | None = None) -> dict[str, Any]:
        """Wait for job completion and return its result or raise its error.

        Args:
            timeout_s: Optional overall wait timeout in seconds.

        Returns:
            Job result dictionary.

        Raises:
            TimeoutError: If the job does not complete before ``timeout_s``.
            Exception: The job's error when execution failed.
        """
        if not self.done.wait(timeout=timeout_s):
            raise TimeoutError(f"P2P job {self.job_id} did not complete within {timeout_s}s")
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return self.result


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
        self.peer_compression: WireCompression = WireCompression.OFF
        self.sock: socket.socket | None = None
        self.send_lock: threading.Lock = threading.Lock()
        self._closed: bool = False

    def close(self) -> None:
        """Close the underlying socket, if open."""
        self._closed = True
        with self.send_lock:
            sock = self.sock
            self.sock = None
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    def _connect_locked(self) -> socket.socket:
        """Dial the peer, perform the authenticated handshake, and return the socket.

        Returns:
            Connected socket after a successful handshake.

        Raises:
            OSError: If connection or handshake fails.
            ValueError: If the peer rejects the handshake.
        """
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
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
            return sock
        except Exception:
            try:
                sock.close()
            except OSError:
                pass
            raise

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

    def send(self, header: dict[str, Any], payload: Any) -> int:
        """Send one framed peer message, connecting lazily if needed.

        Args:
            header: JSON-serializable frame header.
            payload: Binary payload bytes or native WirePayload.

        Returns:
            Total wire bytes transmitted.

        Raises:
            OSError: If the link cannot connect or the write fails.
        """
        with self.send_lock:
            if self._closed:
                raise OSError(f"P2P link to peer {self.peer_id} is closed")
            if self.sock is None:
                self.sock = self._connect_locked()
            wire_header = dict(header)
            wire_payload = payload
            if (
                self.peer_compression != WireCompression.OFF
                and isinstance(wire_header, dict)
                and "shape" in wire_header
                and "dtype" in wire_header
                and wire_payload
            ):
                wire_header, wire_payload = transport.encode_frame_payload(
                    wire_header,
                    wire_payload,
                    compression=self.peer_compression,
                    wire_dtype=WireDtype.OFF,
                    min_bytes=4096,
                )
            try:
                return protocol.send_frame_counted(self.sock, wire_header, wire_payload)
            except OSError:
                handle = self.sock
                self.sock = None
                if handle is not None:
                    try:
                        handle.close()
                    except OSError:
                        pass
                raise


class PeerTable:
    """Worker-side peer topology, authenticated links, and job frame demultiplexer."""

    def __init__(
        self,
        worker: Any,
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
        self.worker: Any = worker
        self.lock: threading.RLock = threading.RLock()
        self.epoch: int = 0
        self.token: str = ""
        self.self_id: int = 0
        self.self_name: str = str(getattr(worker, "name", "worker"))
        self.peers: dict[int, dict[str, Any]] = {}
        self.links: dict[int, PeerLink] = {}
        self.jobs: dict[str, P2PJob] = {}
        self.pending: dict[str, deque[tuple[int, dict[str, Any], Any]]] = {}
        self.chunk_bytes: int = resolve_p2p_chunk_bytes(chunk_bytes)
        self.timeout_s: float = resolve_p2p_timeout_s(timeout_s)
        self.algo: P2PAlgorithm = resolve_p2p_algo(algo)
        self.compression: WireCompression = compression
        self.disabled: bool = p2p_disabled()
        self.stats: dict[str, int] = {
            "bytes_sent": 0,
            "bytes_received": 0,
            "frames_sent": 0,
            "frames_received": 0,
            "jobs_completed": 0,
            "jobs_failed": 0,
            "handshake_failures": 0,
        }
        self._counter: itertools.count[int] = itertools.count(1)

    def configure(self, req: dict[str, Any]) -> dict[str, Any]:
        """Install a controller-distributed topology map and reset old links/jobs.

        Args:
            req: ``P2P_CONFIGURE`` request dictionary.

        Returns:
            Status dictionary describing the configured self identity and peers.
        """
        old_links: list[PeerLink] = []
        with self.lock:
            epoch = int(req.get("epoch", self.epoch + 1))
            token = str(req.get("token", ""))
            self.epoch = epoch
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
            for job in self.jobs.values():
                job.abort(f"topology epoch changed to {epoch}")
            self.jobs.clear()
            self.pending.clear()
        for link in old_links:
            link.close()
        status = self.status()
        if not self.disabled and peers:
            threading.Thread(target=self._warm_links, daemon=True).start()
        return {"ok": True, **status}

    def close_all(self) -> None:
        """Abort active jobs and close all outbound peer links."""
        with self.lock:
            links = list(self.links.values())
            self.links = {}
            jobs = list(self.jobs.values())
            self.jobs.clear()
            self.pending.clear()
        for job in jobs:
            job.abort("worker closing")
        for link in links:
            link.close()

    def _warm_links(self) -> None:
        """Best-effort background connection establishment for configured peers."""
        with self.lock:
            peer_ids = list(self.peers.keys())
        for peer_id in peer_ids:
            try:
                self._get_link(peer_id).connect()
            except Exception as exc:
                logger.debug("P2P warm link to peer %s failed: %s", peer_id, exc)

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
                    }
                )
            return {
                "enabled": not self.disabled,
                "epoch": self.epoch,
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
            PeerLink instance.

        Raises:
            KeyError: If the peer is unknown in the topology.
        """
        with self.lock:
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
                )
                self.links[int(peer_id)] = link
        return link

    def send_frame(self, peer_id: int, header: dict[str, Any], payload: Any) -> None:
        """Send a framed peer message and update traffic counters.

        Args:
            peer_id: Destination peer worker ID.
            header: Frame header dictionary.
            payload: Binary payload.

        Raises:
            Exception: Propagates link connection/write failures.
        """
        link = self._get_link(peer_id)
        payload_len = len(payload) if payload is not None else 0
        link.send(header, payload)
        with self.lock:
            self.stats["bytes_sent"] += payload_len
            self.stats["frames_sent"] += 1

    def register_job(self, job_id: str, timeout_s: float, peer_ids: set[int] | None = None) -> P2PJob:
        """Create and register a job inbox, draining any early-arriving frames.

        Args:
            job_id: Unique job identifier.
            timeout_s: Per-frame timeout in seconds.
            peer_ids: Optional expected peer set.

        Returns:
            Registered :class:`P2PJob`.
        """
        job = P2PJob(job_id, timeout_s, peer_ids)
        with self.lock:
            early = self.pending.pop(job_id, None)
            self.jobs[job_id] = job
            if early:
                for peer_id, header, payload in early:
                    job.incoming.setdefault(peer_id, deque()).append((int(header.get("seq", 0)), header, payload))
                    job.bytes_received += len(payload) if payload is not None else 0
                    job.chunks_received += 1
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
        """Remove a completed job from the registry.

        Args:
            job_id: Job identifier.
        """
        with self.lock:
            self.jobs.pop(job_id, None)

    def deliver(self, peer_id: int, header: dict[str, Any], payload: Any) -> None:
        """Route a received peer frame to its job inbox or pending buffer.

        Args:
            peer_id: Source peer worker ID.
            header: Frame JSON header.
            payload: Binary payload.
        """
        cmd = str(header.get("cmd", ""))
        job_id = str(header.get("job_id", ""))
        peer_len = len(payload) if payload is not None else 0
        with self.lock:
            self.stats["bytes_received"] += peer_len
            self.stats["frames_received"] += 1
            job = self.jobs.get(job_id)
            if cmd == PeerFrameKind.ABORT.value:
                if job is not None:
                    job.abort(f"Peer {peer_id} aborted job: {header.get('error', 'unknown error')}")
                return
            if job is not None:
                target_job: P2PJob | None = job
            else:
                target_job = None
                q = self.pending.get(job_id)
                if q is None:
                    if len(self.pending) >= _MAX_PENDING_JOBS:
                        oldest = next(iter(self.pending))
                        self.pending.pop(oldest, None)
                    q = deque()
                    self.pending[job_id] = q
                q.append((int(peer_id), dict(header), payload))
        if target_job is not None:
            target_job.put_frame(int(peer_id), header, payload)

    def abort_job(self, job_id: str, error: str) -> None:
        """Abort a local job and asynchronously notify its linked peers.

        Args:
            job_id: Job identifier.
            error: Human-readable error description.
        """
        with self.lock:
            job = self.jobs.get(job_id)
            peers = list(job.peer_ids) if job is not None else []
        if job is not None:
            job.abort(error)
        for peer_id in peers:
            if peer_id == self.self_id:
                continue
            threading.Thread(
                target=self._send_abort,
                args=(peer_id, job_id, error),
                daemon=True,
            ).start()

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

    def fail_peer(self, peer_id: int, error: str) -> None:
        """Fail local jobs involving a disconnected inbound peer.

        Args:
            peer_id: Disconnected peer worker ID.
            error: Error description.
        """
        with self.lock:
            targets = [job for job in self.jobs.values() if peer_id in job.peer_ids or not job.peer_ids]
        for job in targets:
            job.abort(f"Peer {peer_id} disconnected: {error}")

    def serve_inbound(self, sock: socket.socket, hello: dict[str, Any]) -> None:
        """Validate a peer handshake and consume frames from an inbound peer connection.

        Args:
            sock: Accepted TCP socket.
            hello: First decoded frame containing ``PEER_HELLO`` metadata.

        Raises:
            ValueError: If the peer handshake is invalid.
            OSError: If socket I/O fails.
        """
        if str(hello.get("cmd")) != PeerFrameKind.HELLO.value:
            raise ValueError("Expected PEER_HELLO handshake frame")
        with self.lock:
            expected_token = self.token
            epoch = self.epoch
            if self.disabled:
                raise ValueError("P2P transport is disabled")
            if expected_token and not hmac.compare_digest(str(hello.get("token", "")), expected_token):
                self.stats["handshake_failures"] += 1
                raise ValueError("Invalid P2P handshake token")
            if int(hello.get("epoch", -1)) != epoch:
                self.stats["handshake_failures"] += 1
                raise ValueError(f"P2P handshake epoch mismatch: {hello.get('epoch')} != {epoch}")
            peer_id = int(hello.get("from_id", -1))
            if peer_id == self.self_id:
                raise ValueError("P2P peer handshake from self ID")
            if self.peers and peer_id not in self.peers:
                raise ValueError(f"Unknown P2P peer_id={peer_id}")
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
        protocol.send_frame(sock, ack, b"")
        sock.settimeout(None)
        try:
            while True:
                header, payload = protocol.recv_frame(sock)
                if not isinstance(header, dict):
                    raise ValueError("Malformed peer frame header")
                self.deliver(peer_id, header, payload)
        except (EOFError, OSError, RuntimeError, ValueError) as exc:
            self.fail_peer(peer_id, str(exc))
        finally:
            try:
                sock.close()
            except OSError:
                pass


def _num_elements(shape: tuple[int, ...]) -> int:
    """Return the product of shape dimensions.

    Args:
        shape: Shape tuple.

    Returns:
        Element count.
    """
    n = 1
    for dim in shape:
        n *= int(dim)
    return n


def _chunk_elems_for(chunk_bytes: int, dtype_name: str) -> int:
    """Compute the aligned maximum element count per streaming chunk.

    Args:
        chunk_bytes: Target chunk byte size.
        dtype_name: Canonical dtype name.

    Returns:
        Positive element count.
    """
    itemsize = torch.empty((), dtype=protocol.name_to_dtype(dtype_name)).element_size()
    return max(1, int(chunk_bytes) // max(1, int(itemsize)))


def _read_flat_cpu(worker: Any, sid: int, view: dict[str, Any] | None, start: int, count: int) -> torch.Tensor:
    """Read a contiguous CPU tensor slice from a stored shard without full materialization.

    Args:
        worker: Owning :class:`DensorWorker`.
        sid: Shard identifier.
        view: Optional shard-local view descriptor.
        start: Flat element start offset.
        count: Element count.

    Returns:
        CPU tensor view or chunk copy of length ``count``.
    """
    with worker.lock:
        base = worker.store[sid]
        if view is not None:
            base = worker._materialize_view(base, view)
        flat = base.reshape(-1)
        sub = flat[int(start) : int(start) + int(count)].detach()
        if sub.device.type != Backend.CPU:
            return sub.to(device=Backend.CPU).contiguous()
        return sub


def _write_flat_cpu(worker: Any, sid: int, view: dict[str, Any] | None, start: int, chunk: torch.Tensor) -> None:
    """Write a CPU chunk into a stored shard slice, converting dtype/device as needed.

    Args:
        worker: Owning :class:`DensorWorker`.
        sid: Destination shard identifier.
        view: Optional shard-local view descriptor.
        start: Flat element start offset.
        chunk: Source CPU chunk tensor.

    Raises:
        ValueError: If the destination storage is not contiguous.
    """
    with worker.lock:
        base = worker.store[sid]
        if view is not None:
            base = worker._materialize_view(base, view)
        if not base.is_contiguous():
            raise ValueError("P2P destination shard storage must be contiguous")
        flat = base.reshape(-1)
        n = int(chunk.numel())
        sub = flat[int(start) : int(start) + n]
        cast = chunk.detach().to(device=sub.device, dtype=sub.dtype)
        sub.copy_(cast.reshape(-1))


def _alloc_shard_locked(worker: Any, sid: int, shape: tuple[int, ...], dtype_name: str, req: dict[str, Any]) -> None:
    """Allocate a shard if absent, honoring Tier-0/Tier-1/Tier-2 budgets.

    Args:
        worker: Owning :class:`DensorWorker`.
        sid: Target shard identifier.
        shape: Shard shape dimensions.
        dtype_name: Canonical dtype name.
        req: Originating RPC descriptor containing optional tier/session metadata.
    """
    if sid in worker.store:
        return
    dtype = protocol.name_to_dtype(dtype_name)
    nbytes = _num_elements(shape) * torch.empty((), dtype=dtype).element_size()
    explicit_tier = req.get("tier")
    target = worker._choose_target_tier_locked(nbytes, explicit_tier)
    if target == MemoryTier.TIER2 and worker.store.tier2_enabled:
        tensor = worker.store.alloc_tier2(sid, shape, dtype)
        tier = MemoryTier.TIER2
    elif target == MemoryTier.TIER1:
        tensor = worker.store.alloc_tier1(sid, shape, dtype)
        tier = worker._shard_tier(sid)
    else:
        worker.store.evict_for_budget(nbytes, protect={sid})
        device = worker._target_device(dtype)
        tensor = torch.empty(shape, dtype=dtype, device=device)
        worker.store.put_tier0(sid, tensor, protect={sid})
        tier = MemoryTier.TIER0
    worker._record_shard_meta(sid, tensor, req, tier=tier)


def _alloc_scratch_locked(worker: Any, shape: tuple[int, ...], dtype_name: str, req: dict[str, Any]) -> int:
    """Allocate an unregistered temporary scratch shard for collective accumulation.

    Args:
        worker: Owning :class:`DensorWorker`.
        shape: Scratch shard shape.
        dtype_name: Canonical dtype name.
        req: Originating RPC descriptor containing optional tier hints.

    Returns:
        Negative scratch shard ID.
    """
    counter = int(getattr(worker, "_p2p_scratch_counter", 0))
    counter -= 1
    worker._p2p_scratch_counter = counter
    sid = counter
    dtype = protocol.name_to_dtype(dtype_name)
    nbytes = _num_elements(shape) * torch.empty((), dtype=dtype).element_size()
    target = worker._choose_target_tier_locked(nbytes, req.get("tier"))
    if target == MemoryTier.TIER2 and worker.store.tier2_enabled:
        worker.store.alloc_tier2(sid, shape, dtype)
    elif target == MemoryTier.TIER1:
        worker.store.alloc_tier1(sid, shape, dtype)
    else:
        worker.store.evict_for_budget(nbytes, protect={sid})
        device = worker._target_device(dtype)
        tensor = torch.empty(shape, dtype=dtype, device=device)
        worker.store.put_tier0(sid, tensor, protect={sid})
    return sid


def _free_scratch_locked(worker: Any, sid: int) -> None:
    """Remove a temporary scratch shard and release its backing storage.

    Args:
        worker: Owning :class:`DensorWorker`.
        sid: Scratch shard identifier.
    """
    try:
        worker.store.remove(sid)
    except Exception:
        pass


def _ensure_out_shard(worker: Any, req: dict[str, Any], sid: int | None, shape: tuple[int, ...], dtype_name: str) -> None:
    """Ensure a destination shard exists on the worker.

    Args:
        worker: Owning :class:`DensorWorker`.
        req: Originating RPC descriptor.
        sid: Destination shard ID or ``None`` for an empty rank slice.
        shape: Destination shard shape.
        dtype_name: Destination dtype name.
    """
    if sid is None:
        return
    with worker.lock:
        _alloc_shard_locked(worker, int(sid), shape, dtype_name, req)


def _send_stream(
    table: PeerTable,
    job: P2PJob,
    worker: Any,
    peer_id: int,
    src_sid: int,
    src_view: dict[str, Any] | None,
    src_elem_start: int,
    elem_count: int,
    chunk_elems: int,
) -> None:
    """Stream a flat shard range to a peer as bounded chunks.

    Args:
        table: Worker peer table.
        job: Owning job state.
        worker: Owning worker.
        peer_id: Destination peer ID.
        src_sid: Source shard ID.
        src_view: Optional source view descriptor.
        src_elem_start: Flat element start offset in the source.
        elem_count: Total elements to send.
        chunk_elems: Maximum elements per frame.
    """
    if elem_count <= 0:
        return
    offset = 0
    while offset < elem_count:
        count = min(chunk_elems, elem_count - offset)
        chunk = _read_flat_cpu(worker, src_sid, src_view, src_elem_start + offset, count)
        payload = protocol.pack_tensor_payload(chunk, copy=True)
        header = {
            "cmd": PeerFrameKind.CHUNK.value,
            "job_id": job.job_id,
            "seq": job.next_send_seq(peer_id),
            "shape": [int(count)],
            "dtype": protocol.dtype_to_name(chunk.dtype),
        }
        table.send_frame(peer_id, header, payload)
        job.bytes_sent += len(payload)
        job.chunks_sent += 1
        offset += count


def _recv_stream_to_shard(
    table: PeerTable,
    job: P2PJob,
    worker: Any,
    peer_id: int,
    dst_sid: int,
    dst_view: dict[str, Any] | None,
    dst_elem_start: int,
    elem_count: int,
    chunk_elems: int,
) -> None:
    """Receive a streamed range from a peer into a destination shard.

    Args:
        table: Worker peer table.
        job: Owning job state.
        worker: Owning worker.
        peer_id: Source peer ID.
        dst_sid: Destination shard ID.
        dst_view: Optional destination view descriptor.
        dst_elem_start: Flat element start offset in the destination.
        elem_count: Total elements expected.
        chunk_elems: Maximum elements per frame.
    """
    _ = table
    if elem_count <= 0:
        return
    offset = 0
    while offset < elem_count:
        count = min(chunk_elems, elem_count - offset)
        header, payload = job.recv_frame(peer_id)
        shape = [int(d) for d in header.get("shape", [count])]
        dtype_name = str(header.get("dtype", "float32"))
        tensor = protocol.unpack_tensor(payload, shape, dtype_name)
        if int(tensor.numel()) != count:
            raise ValueError(f"Unexpected P2P chunk size {tensor.numel()} != {count}")
        _write_flat_cpu(worker, dst_sid, dst_view, dst_elem_start + offset, tensor)
        offset += count


def _recv_stream_add_local(
    table: PeerTable,
    job: P2PJob,
    worker: Any,
    peer_id: int,
    dst_sid: int,
    dst_view: dict[str, Any] | None,
    dst_elem_start: int,
    local_sid: int,
    local_view: dict[str, Any] | None,
    local_elem_start: int,
    elem_count: int,
    chunk_elems: int,
    compute_dtype_name: str,
) -> None:
    """Receive a streamed chunk and add the local source slice into a destination slice.

    Args:
        table: Worker peer table.
        job: Owning job state.
        worker: Owning worker.
        peer_id: Source peer ID.
        dst_sid: Destination shard ID.
        dst_view: Optional destination view descriptor.
        dst_elem_start: Destination flat element start offset.
        local_sid: Local contribution shard ID.
        local_view: Optional local contribution view descriptor.
        local_elem_start: Local contribution flat element start offset.
        elem_count: Total elements in the logical chunk.
        chunk_elems: Maximum elements per frame.
        compute_dtype_name: Dtype used for addition.
    """
    _ = table
    if elem_count <= 0:
        return
    compute_dtype = protocol.name_to_dtype(compute_dtype_name)
    offset = 0
    while offset < elem_count:
        count = min(chunk_elems, elem_count - offset)
        header, payload = job.recv_frame(peer_id)
        shape = [int(d) for d in header.get("shape", [count])]
        dtype_name = str(header.get("dtype", compute_dtype_name))
        recv_tensor = protocol.unpack_tensor(payload, shape, dtype_name)
        local_tensor = _read_flat_cpu(worker, local_sid, local_view, local_elem_start + offset, count)
        if int(recv_tensor.numel()) != count:
            raise ValueError(f"Unexpected P2P chunk size {recv_tensor.numel()} != {count}")
        try:
            result = recv_tensor.to(dtype=compute_dtype) + local_tensor.to(dtype=compute_dtype)
        except Exception as exc:
            raise ValueError(f"P2P reduction failed for dtype {compute_dtype_name}: {exc}") from exc
        _write_flat_cpu(worker, dst_sid, dst_view, dst_elem_start + offset, result)
        offset += count


def _scale_flat_range(
    worker: Any,
    sid: int,
    view: dict[str, Any] | None,
    elem_start: int,
    elem_count: int,
    factor: float,
    chunk_elems: int,
) -> None:
    """Scale a flat shard range by ``factor`` using bounded chunks.

    Args:
        worker: Owning worker.
        sid: Shard ID.
        view: Optional shard view.
        elem_start: Flat element start offset.
        elem_count: Element count.
        factor: Multiplicative factor.
        chunk_elems: Maximum elements per chunk.
    """
    if elem_count <= 0 or factor == 1.0:
        return
    offset = 0
    while offset < elem_count:
        count = min(chunk_elems, elem_count - offset)
        chunk = _read_flat_cpu(worker, sid, view, elem_start + offset, count)
        _write_flat_cpu(worker, sid, view, elem_start + offset, chunk * factor)
        offset += count


def _copy_flat_local(
    worker: Any,
    src_sid: int,
    src_view: dict[str, Any] | None,
    src_elem_start: int,
    dst_sid: int,
    dst_view: dict[str, Any] | None,
    dst_elem_start: int,
    elem_count: int,
    chunk_elems: int,
) -> None:
    """Copy a flat shard range locally using bounded chunks.

    Args:
        worker: Owning worker.
        src_sid: Source shard ID.
        src_view: Optional source view.
        src_elem_start: Source flat element start.
        dst_sid: Destination shard ID.
        dst_view: Optional destination view.
        dst_elem_start: Destination flat element start.
        elem_count: Element count.
        chunk_elems: Maximum elements per chunk.
    """
    offset = 0
    while offset < elem_count:
        count = min(chunk_elems, elem_count - offset)
        chunk = _read_flat_cpu(worker, src_sid, src_view, src_elem_start + offset, count)
        _write_flat_cpu(worker, dst_sid, dst_view, dst_elem_start + offset, chunk)
        offset += count


def _run_parallel_send_recv(
    table: PeerTable,
    job: P2PJob,
    send_fn: Any,
    recv_fn: Any,
) -> None:
    """Run one send and one receive concurrently to avoid full-duplex ring deadlock.

    Args:
        table: Worker peer table.
        job: Owning job state.
        send_fn: Zero-argument callable performing the send stream.
        recv_fn: Zero-argument callable performing the receive stream.

    Raises:
        Exception: First send or receive error.
    """
    send_errors: list[BaseException] = []

    def _sender() -> None:
        """Run send_fn and abort the job on failure."""
        try:
            send_fn()
        except BaseException as exc:  # pragma: no cover - defensive propagation
            send_errors.append(exc)
            msg = f"P2P send failed: {exc}"
            job.abort(msg)
            table.abort_job(job.job_id, msg)

    thread = threading.Thread(target=_sender, daemon=True)
    thread.start()
    recv_exc: BaseException | None = None
    try:
        recv_fn()
    except BaseException as exc:
        recv_exc = exc
        job.abort(str(exc))
    thread.join(timeout=max(1.0, table.timeout_s))
    if recv_exc is not None:
        raise recv_exc
    if send_errors:
        raise send_errors[0]
    if thread.is_alive():
        raise TimeoutError(f"P2P job {job.job_id}: send thread did not finish")


@dataclass
class _CollectiveGeometry:
    """Normalized element ranges for one collective group."""

    group: list[int]
    rank: int
    full_shape: tuple[int, ...]
    rank_rows: list[int]
    row_elems: int
    offsets: list[int] = field(default_factory=list)
    elems: list[int] = field(default_factory=list)
    chunk_elems: int = 1
    dtype_name: str = "float32"

    @property
    def n_ranks(self) -> int:
        """Return group size."""
        return len(self.group)


def _build_geometry(worker: Any, job: P2PJob, req: dict[str, Any]) -> _CollectiveGeometry:
    """Parse and validate collective geometry from a worker descriptor.

    Args:
        worker: Owning worker.
        job: Owning job (unused, reserved for logging).
        req: Collective request dictionary.

    Returns:
        Normalized geometry.

    Raises:
        ValueError: If the descriptor is malformed or the worker is not in the group.
    """
    _ = job
    group = [int(x) for x in req.get("group", [])]
    if not group:
        raise ValueError("Collective requires a non-empty group")
    self_id = int(worker.peer_table.self_id)
    if self_id not in group:
        raise ValueError(f"Worker {self_id} is not in collective group {group}")
    rank = group.index(self_id)
    raw_shape = req.get("full_shape", [])
    full_shape = tuple(int(d) for d in raw_shape)
    rank_rows = [int(r) for r in req.get("rank_rows", [])]
    if len(rank_rows) != len(group):
        raise ValueError(f"rank_rows length {len(rank_rows)} != group size {len(group)}")
    if len(full_shape) == 0:
        total_rows = 1
        row_elems = 1
    else:
        total_rows = int(full_shape[0])
        row_elems = _num_elements(full_shape[1:])
    if any(r < 0 for r in rank_rows) or sum(rank_rows) != total_rows:
        raise ValueError(f"rank_rows {rank_rows} must sum to {total_rows} for full_shape {full_shape}")
    dtype_name = str(req.get("dtype", "float32"))
    chunk_bytes = int(req.get("chunk_bytes") or worker.peer_table.chunk_bytes)
    chunk_elems = _chunk_elems_for(chunk_bytes, dtype_name)
    offsets: list[int] = []
    elems: list[int] = []
    cursor = 0
    for rows in rank_rows:
        count = rows * row_elems
        offsets.append(cursor)
        elems.append(count)
        cursor += count
    return _CollectiveGeometry(
        group=group,
        rank=rank,
        full_shape=full_shape,
        rank_rows=rank_rows,
        row_elems=row_elems,
        offsets=offsets,
        elems=elems,
        chunk_elems=chunk_elems,
        dtype_name=dtype_name,
    )


def _reduce_scale(job: P2PJob, req: dict[str, Any], n_ranks: int) -> float:
    """Resolve the post-reduction scaling factor for SUM/MEAN collectives.

    Args:
        job: Owning job.
        req: Collective descriptor.
        n_ranks: Group size.

    Returns:
        Scaling factor applied to reduced chunks.
    """
    _ = job
    if "scale" in req and req.get("scale") is not None:
        return float(req["scale"])
    op = str(req.get("op", P2PCollectiveOp.SUM.value)).lower()
    if op == P2PCollectiveOp.MEAN.value:
        return 1.0 / max(1, n_ranks)
    return 1.0


def _collective_all_gather(worker: Any, req: dict[str, Any], job: P2PJob) -> dict[str, Any]:
    """Execute a ring ALL_GATHER over row-sharded local inputs into replicated outputs.

    Args:
        worker: Owning worker.
        req: Collective descriptor.
        job: Registered job state.

    Returns:
        Job result metadata dictionary.
    """
    table: PeerTable = worker.peer_table
    geom = _build_geometry(worker, job, req)
    if geom.n_ranks == 1:
        # Local copy input to output when single rank.
        out_id = req.get("out_id")
        if out_id is not None:
            out_shape = tuple(int(d) for d in req.get("out_shape", geom.full_shape))
            out_dtype = str(req.get("out_dtype", geom.dtype_name))
            _ensure_out_shard(worker, req, int(out_id), out_shape, out_dtype)
            if req.get("in_id") is not None:
                in_id = int(req["in_id"])
                in_view = req.get("in_view")
                _copy_flat_local(
                    worker,
                    in_id,
                    in_view,
                    0,
                    int(out_id),
                    req.get("out_view"),
                    0,
                    geom.elems[0],
                    geom.chunk_elems,
                )
        return {"ok": True, "job_id": job.job_id, "rank": 0, "bytes_sent": 0, "bytes_received": 0, "chunks": 0}
    if geom.n_ranks <= 0:
        raise ValueError("Invalid P2P group")
    out_id_any = req.get("out_id")
    if out_id_any is None:
        raise ValueError("ALL_GATHER requires out_id")
    out_id = int(out_id_any)
    out_shape = tuple(int(d) for d in req.get("out_shape", geom.full_shape))
    out_dtype = str(req.get("out_dtype", geom.dtype_name))
    _ensure_out_shard(worker, req, out_id, out_shape, out_dtype)
    rank = geom.rank
    own_rows = geom.rank_rows[rank]
    in_id = req.get("in_id")
    in_view = req.get("in_view")
    if own_rows > 0:
        if in_id is None:
            raise ValueError(f"Rank {rank} has {own_rows} rows but ALL_GATHER in_id is missing")
        _copy_flat_local(
            worker,
            int(in_id),
            in_view,
            0,
            out_id,
            req.get("out_view"),
            geom.offsets[rank],
            geom.elems[rank],
            geom.chunk_elems,
        )
    next_rank = (rank + 1) % geom.n_ranks
    prev_rank = (rank - 1) % geom.n_ranks
    next_peer = geom.group[next_rank]
    prev_peer = geom.group[prev_rank]
    for step in range(geom.n_ranks - 1):
        p_send = (rank - step) % geom.n_ranks
        p_recv = (rank - step - 1) % geom.n_ranks
        s_start = geom.offsets[p_send]
        s_count = geom.elems[p_send]
        r_start = geom.offsets[p_recv]
        r_count = geom.elems[p_recv]

        def _send(p_send: int = p_send, s_start: int = s_start, s_count: int = s_count) -> None:
            """Send one logical ring chunk to the successor."""
            _ = p_send
            _send_stream(
                table,
                job,
                worker,
                next_peer,
                out_id,
                req.get("out_view"),
                s_start,
                s_count,
                geom.chunk_elems,
            )

        def _recv(r_start: int = r_start, r_count: int = r_count) -> None:
            """Receive one logical ring chunk from the predecessor."""
            _recv_stream_to_shard(
                table,
                job,
                worker,
                prev_peer,
                out_id,
                req.get("out_view"),
                r_start,
                r_count,
                geom.chunk_elems,
            )

        _run_parallel_send_recv(table, job, _send, _recv)
    return {
        "ok": True,
        "job_id": job.job_id,
        "rank": rank,
        "bytes_sent": job.bytes_sent,
        "bytes_received": job.bytes_received,
        "chunks": job.chunks_sent,
    }


def _reduce_scatter_phase(
    worker: Any,
    req: dict[str, Any],
    job: P2PJob,
    geom: _CollectiveGeometry,
    scratch_sid: int,
    in_id: int,
    in_view: dict[str, Any] | None,
    scratch_view: dict[str, Any] | None = None,
) -> None:
    """Run the ring reduce-scatter phase into ``scratch_sid`` slices.

    Args:
        worker: Owning worker.
        req: Collective descriptor.
        job: Owning job state.
        geom: Collective geometry.
        scratch_sid: Full-shape scratch/output shard ID.
        in_id: Local full partial input shard ID.
        in_view: Optional input view descriptor.
        scratch_view: Optional scratch view descriptor.
    """
    table: PeerTable = worker.peer_table
    rank = geom.rank
    n = geom.n_ranks
    next_peer = geom.group[(rank + 1) % n]
    prev_peer = geom.group[(rank - 1) % n]
    active_p: int | None = None
    for step in range(n - 1):
        p_recv = (rank - step - 2) % n
        r_start = geom.offsets[p_recv]
        r_count = geom.elems[p_recv]
        if active_p is None:
            p_send = (rank - 1) % n
            s_start = geom.offsets[p_send]
            s_count = geom.elems[p_send]
            send_sid = in_id
            send_view = in_view
            send_start = s_start
        else:
            p_send = active_p
            s_start = geom.offsets[p_send]
            s_count = geom.elems[p_send]
            send_sid = scratch_sid
            send_view = scratch_view
            send_start = s_start

        def _send(
            send_sid: int = send_sid,
            send_view: dict[str, Any] | None = send_view,
            send_start: int = send_start,
            s_count: int = s_count,
        ) -> None:
            """Send the active logical chunk to the successor."""
            _send_stream(table, job, worker, next_peer, send_sid, send_view, send_start, s_count, geom.chunk_elems)

        def _recv(
            r_start: int = r_start,
            r_count: int = r_count,
            p_recv: int = p_recv,
        ) -> None:
            """Receive the predecessor's chunk, add own slice, and store it."""
            _recv_stream_add_local(
                table,
                job,
                worker,
                prev_peer,
                scratch_sid,
                scratch_view,
                r_start,
                in_id,
                in_view,
                geom.offsets[p_recv],
                r_count,
                geom.chunk_elems,
                geom.dtype_name,
            )

        _run_parallel_send_recv(table, job, _send, _recv)
        active_p = p_recv


def _execute_reduce_scatter(
    worker: Any,
    req: dict[str, Any],
    job: P2PJob,
    geom: _CollectiveGeometry,
) -> dict[str, Any]:
    """Execute REDUCE_SCATTER for partial-input mode and write rank slices.

    Args:
        worker: Owning worker.
        req: Collective descriptor.
        job: Owning job state.
        geom: Collective geometry.

    Returns:
        Job result metadata dictionary.
    """
    if "in_id" not in req or req.get("in_id") is None:
        raise ValueError("REDUCE_SCATTER requires in_id")
    in_id = int(req["in_id"])
    in_view = req.get("in_view")
    rank = geom.rank
    n = geom.n_ranks
    scale = _reduce_scale(job, req, n)
    out_id_any = req.get("out_id")
    out_dtype = str(req.get("out_dtype", geom.dtype_name))
    rank_rows = geom.rank_rows[rank]
    if "out_shape" in req and req.get("out_shape") is not None:
        rank_shape = tuple(int(d) for d in req["out_shape"])
    else:
        if len(geom.full_shape) == 0:
            rank_shape = ()
        else:
            rank_shape = (rank_rows, *geom.full_shape[1:])
    if n == 1:
        if out_id_any is not None:
            _ensure_out_shard(worker, req, int(out_id_any), rank_shape, out_dtype)
            _copy_flat_local(
                worker,
                in_id,
                in_view,
                0,
                int(out_id_any),
                req.get("out_view"),
                0,
                geom.elems[0],
                geom.chunk_elems,
            )
            if scale != 1.0:
                _scale_flat_range(
                    worker,
                    int(out_id_any),
                    req.get("out_view"),
                    0,
                    geom.elems[0],
                    scale,
                    geom.chunk_elems,
                )
        return {"ok": True, "job_id": job.job_id, "rank": 0, "bytes_sent": 0, "bytes_received": 0, "chunks": 0}
    with worker.lock:
        scratch_sid = _alloc_scratch_locked(worker, geom.full_shape if geom.full_shape else (), geom.dtype_name, req)
    try:
        _reduce_scatter_phase(worker, req, job, geom, scratch_sid, in_id, in_view)
        final_start = geom.offsets[rank]
        final_count = geom.elems[rank]
        if scale != 1.0:
            _scale_flat_range(worker, scratch_sid, None, final_start, final_count, scale, geom.chunk_elems)
        if out_id_any is not None:
            out_id = int(out_id_any)
            _ensure_out_shard(worker, req, out_id, rank_shape, out_dtype)
            _copy_flat_local(
                worker,
                scratch_sid,
                None,
                final_start,
                out_id,
                req.get("out_view"),
                0,
                final_count,
                geom.chunk_elems,
            )
    finally:
        with worker.lock:
            _free_scratch_locked(worker, scratch_sid)
    return {
        "ok": True,
        "job_id": job.job_id,
        "rank": rank,
        "bytes_sent": job.bytes_sent,
        "bytes_received": job.bytes_received,
        "chunks": job.chunks_sent,
    }


def _execute_all_reduce(
    worker: Any,
    req: dict[str, Any],
    job: P2PJob,
    geom: _CollectiveGeometry,
) -> dict[str, Any]:
    """Execute ring ALL_REDUCE (reduce-scatter + all-gather) into a full output shard.

    Args:
        worker: Owning worker.
        req: Collective descriptor.
        job: Owning job state.
        geom: Collective geometry.

    Returns:
        Job result metadata dictionary.
    """
    if "in_id" not in req or req.get("in_id") is None:
        raise ValueError("ALL_REDUCE requires in_id")
    in_id = int(req["in_id"])
    in_view = req.get("in_view")
    out_any = req.get("out_id")
    if out_any is None:
        raise ValueError("ALL_REDUCE requires out_id")
    out_id = int(out_any)
    out_shape = tuple(int(d) for d in req.get("out_shape", geom.full_shape))
    out_dtype = str(req.get("out_dtype", geom.dtype_name))
    _ensure_out_shard(worker, req, out_id, out_shape, out_dtype)
    rank = geom.rank
    n = geom.n_ranks
    scale = _reduce_scale(job, req, n)
    if n == 1:
        _copy_flat_local(
            worker,
            in_id,
            in_view,
            0,
            out_id,
            req.get("out_view"),
            0,
            geom.elems[0],
            geom.chunk_elems,
        )
        if scale != 1.0:
            _scale_flat_range(worker, out_id, req.get("out_view"), 0, geom.elems[0], scale, geom.chunk_elems)
        return {"ok": True, "job_id": job.job_id, "rank": 0, "bytes_sent": 0, "bytes_received": 0, "chunks": 0}
    # Use out_id as scratch for the reduce-scatter phase.
    _reduce_scatter_phase(worker, req, job, geom, out_id, in_id, in_view, req.get("out_view"))
    final_start = geom.offsets[rank]
    final_count = geom.elems[rank]
    if scale != 1.0:
        _scale_flat_range(worker, out_id, req.get("out_view"), final_start, final_count, scale, geom.chunk_elems)
    table: PeerTable = worker.peer_table
    next_peer = geom.group[(rank + 1) % n]
    prev_peer = geom.group[(rank - 1) % n]
    for step in range(n - 1):
        p_send = (rank - step) % n
        p_recv = (rank - step - 1) % n
        s_start = geom.offsets[p_send]
        s_count = geom.elems[p_send]
        r_start = geom.offsets[p_recv]
        r_count = geom.elems[p_recv]

        def _send(s_start: int = s_start, s_count: int = s_count) -> None:
            """Send one reduced/allgather chunk to the successor."""
            _send_stream(
                table,
                job,
                worker,
                next_peer,
                out_id,
                req.get("out_view"),
                s_start,
                s_count,
                geom.chunk_elems,
            )

        def _recv(r_start: int = r_start, r_count: int = r_count) -> None:
            """Receive one allgather chunk from the predecessor."""
            _recv_stream_to_shard(
                table,
                job,
                worker,
                prev_peer,
                out_id,
                req.get("out_view"),
                r_start,
                r_count,
                geom.chunk_elems,
            )

        _run_parallel_send_recv(table, job, _send, _recv)
    return {
        "ok": True,
        "job_id": job.job_id,
        "rank": rank,
        "bytes_sent": job.bytes_sent,
        "bytes_received": job.bytes_received,
        "chunks": job.chunks_sent,
    }


def _execute_send_shard(worker: Any, req: dict[str, Any], job: P2PJob) -> dict[str, Any]:
    """Execute a SEND_SHARD local or remote streaming transfer.

    Args:
        worker: Owning worker.
        req: Request descriptor.
        job: Owning job state.

    Returns:
        Job result metadata dictionary.
    """
    table: PeerTable = worker.peer_table
    src_id = int(req["src_id"])
    src_view = req.get("src_view")
    src_elem_start = int(req.get("src_elem_start", 0))
    elem_count = int(req.get("elem_count", 0))
    chunk_elems = int(req.get("chunk_elems") or _chunk_elems_for(table.chunk_bytes, str(req.get("dtype", "float32"))))
    peer_raw = req.get("peer_id")
    if peer_raw is None or int(peer_raw) == table.self_id:
        out_id = req.get("out_id")
        if out_id is None:
            raise ValueError("Local SEND_SHARD requires out_id")
        _ensure_out_shard(
            worker,
            req,
            int(out_id),
            tuple(int(d) for d in req.get("out_shape", [])),
            str(req.get("out_dtype", req.get("dtype", "float32"))),
        )
        _copy_flat_local(
            worker,
            src_id,
            src_view,
            src_elem_start,
            int(out_id),
            req.get("out_view"),
            int(req.get("dest_elem_start", 0)),
            elem_count,
            chunk_elems,
        )
        return {"ok": True, "job_id": job.job_id, "local": True, "bytes_sent": 0, "bytes_received": 0, "chunks": 0}
    peer_id = int(peer_raw)
    _send_stream(
        table,
        job,
        worker,
        peer_id,
        src_id,
        src_view,
        src_elem_start,
        elem_count,
        chunk_elems,
    )
    return {
        "ok": True,
        "job_id": job.job_id,
        "peer_id": peer_id,
        "bytes_sent": job.bytes_sent,
        "bytes_received": job.bytes_received,
        "chunks": job.chunks_sent,
    }


def _execute_recv_shard(worker: Any, req: dict[str, Any], job: P2PJob) -> dict[str, Any]:
    """Execute a RECV_SHARD streaming receive into a destination shard.

    Args:
        worker: Owning worker.
        req: Request descriptor.
        job: Owning job state.

    Returns:
        Job result metadata dictionary.
    """
    table: PeerTable = worker.peer_table
    peer_id = int(req["peer_id"])
    out_id = int(req["out_id"])
    out_shape = tuple(int(d) for d in req.get("out_shape", []))
    out_dtype = str(req.get("out_dtype", req.get("dtype", "float32")))
    _ensure_out_shard(worker, req, out_id, out_shape, out_dtype)
    dst_elem_start = int(req.get("dest_elem_start", 0))
    elem_count = int(req.get("elem_count", 0))
    chunk_elems = int(req.get("chunk_elems") or _chunk_elems_for(table.chunk_bytes, out_dtype))
    _recv_stream_to_shard(
        table,
        job,
        worker,
        peer_id,
        out_id,
        req.get("out_view"),
        dst_elem_start,
        elem_count,
        chunk_elems,
    )
    return {
        "ok": True,
        "job_id": job.job_id,
        "peer_id": peer_id,
        "bytes_sent": job.bytes_sent,
        "bytes_received": job.bytes_received,
        "chunks": job.chunks_received,
    }


def execute_p2p_job(worker: Any, cmd: RpcCommand, req: dict[str, Any], job: P2PJob) -> dict[str, Any]:
    """Dispatch one worker-side P2P job body.

    Args:
        worker: Owning worker.
        cmd: P2P job command.
        req: Request descriptor.
        job: Registered job state.

    Returns:
        Result metadata dictionary.

    Raises:
        ValueError: If the command is unsupported or descriptor invalid.
    """
    if req.get("epoch") is not None and int(req["epoch"]) != worker.peer_table.epoch:
        raise ValueError(f"Stale P2P epoch {req['epoch']} != {worker.peer_table.epoch}")
    if cmd == RpcCommand.ALL_GATHER:
        result = _collective_all_gather(worker, req, job)
    elif cmd == RpcCommand.ALL_REDUCE:
        geom = _build_geometry(worker, job, req)
        result = _execute_all_reduce(worker, req, job, geom)
    elif cmd == RpcCommand.REDUCE_SCATTER:
        geom = _build_geometry(worker, job, req)
        result = _execute_reduce_scatter(worker, req, job, geom)
    elif cmd == RpcCommand.SEND_SHARD:
        result = _execute_send_shard(worker, req, job)
    elif cmd == RpcCommand.RECV_SHARD:
        result = _execute_recv_shard(worker, req, job)
    else:
        raise ValueError(f"Unsupported P2P job command: {cmd}")
    if worker.backend in (Backend.CUDA, Backend.MPS):
        with worker.lock:
            worker._sync_device()
    return result


def _job_peer_ids(cmd: RpcCommand, req: dict[str, Any]) -> set[int]:
    """Extract expected peer IDs for a job descriptor.

    Args:
        cmd: Job command.
        req: Descriptor dictionary.

    Returns:
        Set of peer IDs.
    """
    peers: set[int] = set()
    if cmd in (RpcCommand.ALL_GATHER, RpcCommand.ALL_REDUCE, RpcCommand.REDUCE_SCATTER):
        peers.update(int(x) for x in req.get("group", []))
    elif cmd in (RpcCommand.SEND_SHARD, RpcCommand.RECV_SHARD):
        if req.get("peer_id") is not None:
            peers.add(int(req["peer_id"]))
    return peers


def launch_p2p_job(worker: Any, cmd: RpcCommand, req: dict[str, Any]) -> P2PJobFuture:
    """Register and start a worker P2P job thread.

    Args:
        worker: Owning worker.
        cmd: P2P job command.
        req: Request descriptor.

    Returns:
        Future handle for the launched job.
    """
    table: PeerTable = worker.peer_table
    job_id = str(req.get("job_id") or uuid.uuid4().hex)
    req = dict(req)
    req["job_id"] = job_id
    timeout_s = float(req.get("timeout_s") or table.timeout_s)
    peer_ids = _job_peer_ids(cmd, req)
    peer_ids.discard(int(table.self_id))
    job = table.register_job(job_id, timeout_s, peer_ids)
    future = P2PJobFuture(job)

    def _run() -> None:
        """Execute the job and settle its future handle."""
        try:
            result = execute_p2p_job(worker, cmd, req, job)
            result.setdefault("job_id", job_id)
            with table.lock:
                table.stats["jobs_completed"] += 1
            future.set_result(result)
        except BaseException as exc:
            with table.lock:
                table.stats["jobs_failed"] += 1
            msg = f"{type(exc).__name__}: {exc}"
            job.abort(msg)
            table.abort_job(job_id, msg)
            future.set_error(exc)
        finally:
            table.unregister_job(job_id)

    thread = threading.Thread(target=_run, name=f"densor-p2p-{job_id[:8]}", daemon=True)
    future.thread = thread
    with worker._p2p_futures_lock:
        worker._p2p_futures[job_id] = future
    thread.start()
    return future


def wait_p2p_jobs(worker: Any, job_ids: list[str], timeout_s: float | None = None) -> dict[str, Any]:
    """Wait for one or more previously launched worker P2P jobs.

    Args:
        worker: Owning worker.
        job_ids: Job identifiers to wait for.
        timeout_s: Optional overall wait timeout.

    Returns:
        Dictionary with per-job results in ``results`` list.

    Raises:
        TimeoutError: If a job exceeds the timeout.
        Exception: First job execution error.
    """
    results: list[dict[str, Any]] = []
    for job_id in job_ids:
        with worker._p2p_futures_lock:
            future = worker._p2p_futures.pop(str(job_id), None)
        if future is None:
            raise KeyError(f"Unknown P2P job_id={job_id}")
        results.append(future.wait(timeout_s))
    return {"ok": True, "results": results}


def abort_p2p_jobs(worker: Any, job_ids: list[str], error: str = "aborted") -> dict[str, Any]:
    """Abort locally launched P2P jobs and notify their peers.

    Args:
        worker: Owning worker.
        job_ids: Job IDs to abort.
        error: Error description propagated to peers.

    Returns:
        Status dictionary with number of targeted jobs.
    """
    table: PeerTable = worker.peer_table
    count = 0
    for job_id in job_ids:
        with worker._p2p_futures_lock:
            future = worker._p2p_futures.get(str(job_id))
        if future is not None:
            count += 1
            future.job.abort(error)
            table.abort_job(str(job_id), error)
    return {"ok": True, "aborted": count}


def _p2p_request_error(worker: Any, exc: BaseException) -> str:
    """Format a worker P2P error string.

    Args:
        worker: Owning worker.
        exc: Exception to format.

    Returns:
        Formatted error string.
    """
    return f"{getattr(worker, 'name', 'worker')}: {type(exc).__name__}: {exc}"


class ControllerP2P:
    """Controller-side topology distributor and P2P job scheduler."""

    def __init__(self, cluster: Any, *, epoch: int = 1) -> None:
        """Initialize controller P2P state for a cluster client.

        Args:
            cluster: :class:`ClusterClient` instance.
            epoch: Initial topology epoch.
        """
        self.cluster: Any = cluster
        self.epoch: int = int(epoch)
        self.ready: bool = False
        self.disabled: bool = p2p_disabled()
        self.chunk_bytes: int = resolve_p2p_chunk_bytes()
        self.timeout_s: float = resolve_p2p_timeout_s()
        self.algo: P2PAlgorithm = resolve_p2p_algo()
        self._counter: itertools.count[int] = itertools.count(1)
        self.stats: dict[str, int] = {
            "configure_calls": 0,
            "jobs_launched": 0,
            "controller_payload_bytes": 0,
            "fallbacks": 0,
        }
        self.last_error: str | None = None

    def new_job_id(self, prefix: str = "p2p") -> str:
        """Generate a controller-unique P2P job identifier.

        Args:
            prefix: Human-readable prefix.

        Returns:
            Unique job ID string.
        """
        return f"{prefix}-{next(self._counter)}-{uuid.uuid4().hex[:8]}"

    def configure(self) -> bool:
        """Distribute the peer topology map to all workers in parallel.

        Returns:
            ``True`` when all workers accepted the topology.

        Raises:
            Exception: If any worker rejects configuration.
        """
        if self.disabled:
            self.ready = False
            return False
        workers = list(self.cluster.workers)
        if not workers:
            self.ready = False
            return False
        self.epoch += 1
        token = uuid.uuid4().hex + uuid.uuid4().hex
        n = len(workers)
        advertised: dict[int, tuple[str | None, int | None]] = {}
        try:
            status_items = [(idx, {"cmd": RpcCommand.P2P_STATUS}, b"") for idx in range(n)]
            status_results = self.cluster.call_rpc(status_items, op_name="densor::p2p_status")
            self.stats["controller_payload_bytes"] += sum(len(payload) for _resp, payload in status_results)
            for idx, (status_resp, _payload) in enumerate(status_results):
                if status_resp.get("ok", True):
                    adv_host = status_resp.get("self_host")
                    adv_port = status_resp.get("self_port")
                    advertised[idx] = (
                        str(adv_host) if adv_host else None,
                        int(adv_port) if adv_port is not None else None,
                    )
        except Exception:
            advertised = {}
        endpoints: list[tuple[str, str, int]] = []
        for idx, w in enumerate(workers):
            adv_host, adv_port = advertised.get(idx, (None, None))
            host = str(adv_host or getattr(w, "p2p_host", None) or getattr(w, "host", "127.0.0.1"))
            port = int(adv_port or getattr(w, "p2p_port", None) or getattr(w, "port", 7701))
            endpoints.append((str(w.name), host, port))
        items: list[tuple[int, dict[str, Any], bytes]] = []
        for idx, _w in enumerate(workers):
            peers = [
                {"id": j, "name": endpoints[j][0], "host": endpoints[j][1], "port": endpoints[j][2]}
                for j in range(n)
                if j != idx
            ]
            req = {
                "cmd": RpcCommand.P2P_CONFIGURE,
                "epoch": self.epoch,
                "token": token,
                "self_id": idx,
                "self_name": endpoints[idx][0],
                "self_host": endpoints[idx][1],
                "self_port": endpoints[idx][2],
                "peers": peers,
            }
            if os.environ.get("DENSOR_P2P_CHUNK_BYTES", "").strip() or self.chunk_bytes != resolve_p2p_chunk_bytes():
                req["chunk_bytes"] = self.chunk_bytes
            if os.environ.get("DENSOR_P2P_TIMEOUT_S", "").strip() or self.timeout_s != resolve_p2p_timeout_s():
                req["timeout_s"] = self.timeout_s
            if os.environ.get("DENSOR_P2P_ALGO", "").strip() or self.algo != resolve_p2p_algo():
                req["algo"] = self.algo.value
            items.append((idx, req, b""))
        self.stats["configure_calls"] += 1
        self.stats["controller_payload_bytes"] += sum(len(payload) for _, _, payload in items)
        try:
            results = self.cluster.call_rpc(items, op_name="densor::p2p_configure")
        except Exception as exc:
            self.ready = False
            self.last_error = str(exc)
            raise
        worker_chunks: list[int] = []
        worker_timeouts: list[float] = []
        worker_algos: list[str] = []
        for resp, payload in results:
            if not resp.get("ok", False):
                self.ready = False
                err = str(resp.get("error", "P2P configure failed"))
                self.last_error = err
                raise RuntimeError(err)
            self.stats["controller_payload_bytes"] += len(payload)
            if resp.get("chunk_bytes") is not None:
                worker_chunks.append(int(resp["chunk_bytes"]))
            if resp.get("timeout_s") is not None:
                worker_timeouts.append(float(resp["timeout_s"]))
            if resp.get("algo") is not None:
                worker_algos.append(str(resp["algo"]))
        if not os.environ.get("DENSOR_P2P_CHUNK_BYTES", "").strip() and worker_chunks:
            self.chunk_bytes = min(worker_chunks)
        if not os.environ.get("DENSOR_P2P_TIMEOUT_S", "").strip() and worker_timeouts:
            self.timeout_s = max(0.05, min(worker_timeouts))
        if not os.environ.get("DENSOR_P2P_ALGO", "").strip() and worker_algos:
            self.algo = resolve_p2p_algo(worker_algos[0])
        self.ready = True
        self.last_error = None
        return True

    def dispatch_jobs(self, jobs: list[tuple[int, dict[str, Any]]]) -> list[dict[str, Any]]:
        """Launch a batch of P2P jobs in parallel and wait for all completions.

        Args:
            jobs: List of ``(worker_idx, request_dict)`` pairs. Requests must include
                ``cmd`` and may include a shared ``job_id`` across workers.

        Returns:
            List of per-job result dictionaries in input order.

        Raises:
            Exception: If launching or waiting for any job fails.
        """
        if not self.ready:
            raise RuntimeError("P2P controller is not configured")
        prepared: list[tuple[int, dict[str, Any]]] = []
        launched_ids: set[str] = set()
        shared_job_ids: dict[tuple[str, tuple[int, ...]], str] = {}
        for worker_idx, raw_req in jobs:
            req = dict(raw_req)
            explicit_id = req.get("job_id")
            if explicit_id:
                job_id = str(explicit_id)
            else:
                cmd_text = str(req.get("cmd", "job"))
                if cmd_text in (
                    RpcCommand.ALL_GATHER.value,
                    RpcCommand.ALL_REDUCE.value,
                    RpcCommand.REDUCE_SCATTER.value,
                ):
                    key = (cmd_text, tuple(int(x) for x in req.get("group", [])))
                    if key not in shared_job_ids:
                        shared_job_ids[key] = self.new_job_id(cmd_text.lower())
                    job_id = shared_job_ids[key]
                else:
                    job_id = self.new_job_id(cmd_text.lower())
            req["job_id"] = job_id
            req["async"] = True
            req.setdefault("epoch", self.epoch)
            req.setdefault("chunk_bytes", self.chunk_bytes)
            req.setdefault("timeout_s", self.timeout_s)
            prepared.append((int(worker_idx), req))
            launched_ids.add(job_id)
        launch_items = [(idx, req, b"") for idx, req in prepared]
        self.stats["jobs_launched"] += len(launch_items)
        self.stats["controller_payload_bytes"] += sum(len(payload) for _, _, payload in launch_items)
        try:
            self.cluster.call_rpc(launch_items, op_name="densor::p2p_launch")
        except Exception:
            self.abort_jobs(launched_ids)
            raise
        per_worker: dict[int, list[tuple[int, str]]] = {}
        for prep_idx, (idx, req) in enumerate(prepared):
            per_worker.setdefault(idx, []).append((prep_idx, str(req["job_id"])))
        wait_order: list[tuple[int, dict[str, Any], bytes]] = []
        for idx, entries in per_worker.items():
            ids = [job_id for _prep_idx, job_id in entries]
            wait_limit = max(60.0, self.timeout_s * 10.0)
            wait_order.append((idx, {"cmd": RpcCommand.P2P_WAIT, "job_ids": ids, "timeout_s": wait_limit}, b""))
        self.stats["controller_payload_bytes"] += sum(len(payload) for _, _, payload in wait_order)
        try:
            wait_results = self.cluster.call_rpc(wait_order, op_name="densor::p2p_wait")
        except Exception:
            self.abort_jobs(launched_ids)
            raise
        out: list[dict[str, Any]] = [{"ok": True} for _ in prepared]
        for worker_pos, (resp, payload) in enumerate(wait_results):
            self.stats["controller_payload_bytes"] += len(payload)
            idx = wait_order[worker_pos][0]
            worker_entries = per_worker[idx]
            results = resp.get("results", [])
            for res_pos, (prep_idx, job_id) in enumerate(worker_entries):
                if res_pos < len(results):
                    out[prep_idx] = results[res_pos]
                else:
                    out[prep_idx] = {"ok": True, "job_id": job_id}
        return out

    def abort_jobs(self, job_ids: set[str]) -> None:
        """Best-effort abort of previously launched jobs across all workers.

        Args:
            job_ids: Job identifiers to abort.
        """
        if not job_ids or not getattr(self.cluster, "workers", None):
            return
        ids = sorted(job_ids)
        try:
            self.cluster.call_rpc(
                [
                    (idx, {"cmd": RpcCommand.P2P_ABORT, "job_ids": ids, "error": "controller aborted"}, b"")
                    for idx in range(len(self.cluster.workers))
                ],
                op_name="densor::p2p_abort",
            )
        except Exception:
            pass

    def worker_status(self) -> list[dict[str, Any]]:
        """Fetch P2P status telemetry from every worker in parallel.

        Returns:
            List of worker P2P status dictionaries.
        """
        items = [(idx, {"cmd": RpcCommand.P2P_STATUS}, b"") for idx in range(len(self.cluster.workers))]
        if not items:
            return []
        results = self.cluster.call_rpc(items, op_name="densor::p2p_status")
        return [resp for resp, _payload in results]

    def snapshot(self) -> dict[str, Any]:
        """Return controller-side P2P readiness and zero-payload counters.

        Returns:
            Telemetry dictionary.
        """
        return {
            "ready": self.ready,
            "disabled": self.disabled,
            "epoch": self.epoch,
            "chunk_bytes": self.chunk_bytes,
            "timeout_s": self.timeout_s,
            "algo": self.algo.value,
            "stats": dict(self.stats),
            "last_error": self.last_error,
        }


def rows_for_row_shards(shards: list[tuple[int, int, int]], n_workers: int) -> list[int] | None:
    """Aggregate row spans per worker assuming at most one shard per worker.

    Args:
        shards: List of ``(worker_idx, start_row, end_row)`` tuples.
        n_workers: Total worker count.

    Returns:
        Per-worker row counts, or ``None`` if the placement is not one contiguous shard per worker.
    """
    rank_rows = [0] * n_workers
    seen: set[int] = set()
    ordered = sorted(shards, key=lambda item: int(item[1]))
    cursor = 0
    for worker_idx, start, end in ordered:
        w = int(worker_idx)
        s = int(start)
        e = int(end)
        if s != cursor or w in seen or w < 0 or w >= n_workers:
            return None
        seen.add(w)
        rank_rows[w] = e - s
        cursor = e
    return rank_rows
