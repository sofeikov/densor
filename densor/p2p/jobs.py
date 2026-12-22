"""Worker-side P2P job inbox, future registry, and lifecycle helpers."""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from ..enums import RpcCommand

if TYPE_CHECKING:
    from ..worker import DensorWorker

_MAX_PENDING_CHUNKS: int = 512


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

    def put_frame(self, peer_id: int, header: dict[str, Any], payload: Any) -> str | None:
        """Enqueue a received chunk frame without blocking the inbound socket reader.

        Late frames arriving after the job is already aborted are silently dropped
        so a single aborted job never tears down the shared persistent peer link.
        If a peer queue exceeds ``_MAX_PENDING_CHUNKS``, the job is aborted locally
        and the overflow message is returned so the caller can notify peers.

        Args:
            peer_id: Source peer worker ID.
            header: Frame JSON dictionary.
            payload: Frame binary payload.

        Returns:
            Overflow abort reason if the inbox overflowed, otherwise ``None``.
        """
        with self.cond:
            if self.aborted is not None:
                return None
            queue = self.incoming.setdefault(peer_id, deque())
            if len(queue) >= _MAX_PENDING_CHUNKS:
                msg = (
                    f"P2P job {self.job_id}: receive queue overflow "
                    f"(>={_MAX_PENDING_CHUNKS} pending chunks from peer {peer_id})"
                )
                self.aborted = msg
                self.incoming.clear()
                self.cond.notify_all()
                return msg
            queue.append((int(header.get("seq", 0)), header, payload))
            self.bytes_received += len(payload) if payload is not None else 0
            self.chunks_received += 1
            self.cond.notify_all()
            return None

    def recv_frame(self, peer_id: int, timeout_s: float | None = None) -> tuple[dict[str, Any], Any]:
        """Receive the next in-order chunk frame from ``peer_id``.

        Args:
            peer_id: Source peer worker ID.
            timeout_s: Optional receive timeout override.

        Returns:
            Tuple of ``(header, payload)``.

        Raises:
            RuntimeError: If the job was aborted or receives an out-of-order frame.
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
                        msg = (
                            f"P2P job {self.job_id}: out-of-order chunk from peer {peer_id}: "
                            f"got {seq}, expected {expected}"
                        )
                        self.aborted = msg
                        self.incoming.clear()
                        self.cond.notify_all()
                        raise RuntimeError(msg)
                    self.recv_seq[peer_id] = expected + 1
                    self.cond.notify_all()
                    return header, payload
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    msg = f"P2P job {self.job_id}: timed out waiting for chunk from peer {peer_id}"
                    self.aborted = msg
                    self.incoming.clear()
                    self.cond.notify_all()
                    raise TimeoutError(msg)
                self.cond.wait(timeout=min(remaining, 0.1))

    def abort(self, message: str) -> None:
        """Mark the job aborted, release buffered frames, and wake any waiters.

        Args:
            message: Human-readable error description.
        """
        with self.cond:
            if self.aborted is None:
                self.aborted = message
            self.incoming.clear()
            self.cond.notify_all()


class P2PJobFuture:
    """Waitable handle for a worker-side P2P job thread."""

    def __init__(
        self,
        job: P2PJob,
        *,
        session_id: str = "",
        notify_cond: threading.Condition | None = None,
    ) -> None:
        """Initialize a future bound to ``job``.

        Args:
            job: Underlying P2P job state.
            session_id: Owning controller session identifier.
            notify_cond: Optional worker-level condition notified upon settlement.
        """
        self.job: P2PJob = job
        self.job_id: str = job.job_id
        self.session_id: str = session_id
        self.done: threading.Event = threading.Event()
        self.result: dict[str, Any] | None = None
        self.error: BaseException | None = None
        self.thread: threading.Thread | None = None
        self._notify_cond: threading.Condition | None = notify_cond

    def set_result(self, result: dict[str, Any]) -> None:
        """Record a successful job result and notify waiters.

        Args:
            result: Result dictionary returned by the worker job.
        """
        self.result = result
        self.done.set()
        if self._notify_cond is not None:
            with self._notify_cond:
                self._notify_cond.notify_all()

    def set_error(self, error: BaseException) -> None:
        """Record a failed job error and notify waiters.

        Args:
            error: Exception raised by the job.
        """
        self.error = error
        self.done.set()
        if self._notify_cond is not None:
            with self._notify_cond:
                self._notify_cond.notify_all()

    def wait(self, timeout_s: float | None = None) -> dict[str, Any]:
        """Wait for job completion and return its result or raise its error.

        Args:
            timeout_s: Optional overall wait timeout in seconds.

        Returns:
            Job result dictionary.

        Raises:
            TimeoutError: If the job does not complete before ``timeout_s``.
            BaseException: The job's error when execution failed.
        """
        if not self.done.wait(timeout=timeout_s):
            raise TimeoutError(f"P2P job {self.job_id} did not complete within {timeout_s}s")
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return self.result


def job_peer_ids(cmd: RpcCommand, req: dict[str, Any]) -> set[int]:
    """Extract expected peer IDs for a job descriptor.

    Args:
        cmd: Job command.
        req: Descriptor dictionary.

    Returns:
        Set of expected peer worker IDs.
    """
    peers: set[int] = set()
    if cmd in (RpcCommand.ALL_GATHER, RpcCommand.ALL_REDUCE, RpcCommand.REDUCE_SCATTER):
        peers.update(int(x) for x in req.get("group", []))
    elif cmd in (RpcCommand.SEND_SHARD, RpcCommand.RECV_SHARD):
        if req.get("peer_id") is not None:
            peers.add(int(req["peer_id"]))
    return peers


def _run_p2p_job_thread(
    worker: DensorWorker,
    cmd: RpcCommand,
    req: dict[str, Any],
    job: P2PJob,
    future: P2PJobFuture,
) -> None:
    """Execute one P2P job on its worker thread and settle ``future``.

    Args:
        worker: Owning :class:`DensorWorker`.
        cmd: P2P job command.
        req: Request descriptor.
        job: Registered job inbox.
        future: Future handle to settle.
    """
    from .executors import execute_p2p_job

    table = worker.peer_table
    try:
        result = execute_p2p_job(worker, cmd, req, job)
        result.setdefault("job_id", job.job_id)
        with table.lock:
            table.stats["jobs_completed"] += 1
        future.set_result(result)
    except BaseException as exc:
        with table.lock:
            table.stats["jobs_failed"] += 1
        msg = f"{type(exc).__name__}: {exc}"
        job.abort(msg)
        table.abort_job(job.job_id, msg)
        future.set_error(exc)
    finally:
        table.unregister_job(job.job_id)
        with worker._p2p_futures_lock:
            worker._p2p_active_threads.discard(threading.current_thread())


def launch_p2p_job(worker: DensorWorker, cmd: RpcCommand, req: dict[str, Any]) -> P2PJobFuture:
    """Register and start a worker P2P job thread.

    Args:
        worker: Owning :class:`DensorWorker`.
        cmd: P2P job command.
        req: Request descriptor.

    Returns:
        Future handle for the launched job.
    """
    table = worker.peer_table
    job_id = str(req.get("job_id") or uuid.uuid4().hex)
    req_copy = dict(req)
    req_copy["job_id"] = job_id
    timeout_s = float(req_copy.get("timeout_s") or table.timeout_s)
    peer_ids = job_peer_ids(cmd, req_copy)
    peer_ids.discard(int(table.self_id))
    job = table.register_job(job_id, timeout_s, peer_ids)
    session_id = str(req_copy.get("session_id") or "")
    future = P2PJobFuture(job, session_id=session_id, notify_cond=worker._p2p_futures_cond)
    thread = threading.Thread(
        target=_run_p2p_job_thread,
        args=(worker, cmd, req_copy, job, future),
        name=f"densor-p2p-{job_id[:8]}",
        daemon=True,
    )
    future.thread = thread
    with worker._p2p_futures_lock:
        worker._p2p_futures[job_id] = future
        worker._p2p_active_threads.add(thread)
    thread.start()
    return future


def wait_p2p_jobs(
    worker: DensorWorker,
    job_ids: list[str],
    timeout_s: float | None = None,
    *,
    poll_s: float | None = None,
) -> dict[str, Any]:
    """Wait for launched worker P2P jobs, optionally returning after a bounded poll slice.

    When ``poll_s`` is provided and some jobs are still running at the end of the slice,
    already-completed jobs are popped and returned while pending job IDs remain registered
    and are listed in ``pending`` with ``done: False``. Whenever any targeted job fails,
    its error is raised immediately without waiting for remaining jobs.

    Args:
        worker: Owning :class:`DensorWorker`.
        job_ids: Job identifiers to wait for.
        timeout_s: Optional blocking overall wait timeout in seconds.
        poll_s: Optional bounded poll slice duration in seconds.

    Returns:
        Dictionary with ``ok``, ``done``, ``pending``, and ``results`` entries.

    Raises:
        KeyError: If any requested job ID is unknown.
        TimeoutError: If blocking ``timeout_s`` elapses before completion.
        BaseException: First job execution error when any job fails.
    """
    ordered_ids = [str(jid) for jid in job_ids]
    if not ordered_ids:
        return {"ok": True, "done": True, "pending": [], "results": []}
    limit = poll_s if poll_s is not None else timeout_s
    deadline = (time.monotonic() + max(0.01, float(limit))) if limit is not None else None
    to_abort: list[tuple[str, P2PJobFuture]] = []
    err_to_raise: BaseException | None = None
    timeout_msg: str | None = None

    with worker._p2p_futures_cond:
        futures: dict[str, P2PJobFuture] = {}
        for jid in ordered_ids:
            fut = worker._p2p_futures.get(jid)
            if fut is None:
                raise KeyError(f"Unknown P2P job_id={jid}")
            futures[jid] = fut
        while True:
            for jid in ordered_ids:
                fut = futures[jid]
                if fut.error is not None:
                    err_to_raise = fut.error
                    break
            if err_to_raise is not None:
                for jid in ordered_ids:
                    popped = worker._p2p_futures.pop(jid, None)
                    if popped is not None and not popped.done.is_set():
                        to_abort.append((jid, popped))
                break

            if all(futures[jid].done.is_set() for jid in ordered_ids):
                results: list[dict[str, Any]] = []
                for jid in ordered_ids:
                    worker._p2p_futures.pop(jid, None)
                    res = dict(futures[jid].result or {"ok": True})
                    res.setdefault("job_id", jid)
                    results.append(res)
                return {"ok": True, "done": True, "pending": [], "results": results}

            remaining = (deadline - time.monotonic()) if deadline is not None else None
            if remaining is not None and remaining <= 0:
                if poll_s is not None:
                    done_results: list[dict[str, Any]] = []
                    pending_ids: list[str] = []
                    for jid in ordered_ids:
                        fut = futures[jid]
                        if fut.done.is_set():
                            worker._p2p_futures.pop(jid, None)
                            res = dict(fut.result or {"ok": True})
                            res.setdefault("job_id", jid)
                            done_results.append(res)
                        else:
                            pending_ids.append(jid)
                    return {
                        "ok": True,
                        "done": False,
                        "pending": pending_ids,
                        "results": done_results,
                    }
                pending_names: list[str] = []
                for jid in ordered_ids:
                    popped = worker._p2p_futures.pop(jid, None)
                    if popped is not None and not popped.done.is_set():
                        pending_names.append(jid)
                        to_abort.append((jid, popped))
                timeout_msg = f"P2P job(s) {pending_names} did not complete within {timeout_s}s"
                break

            wait_slice = min(remaining, 0.2) if remaining is not None else 0.2
            worker._p2p_futures_cond.wait(timeout=wait_slice)

    abort_reason = timeout_msg if timeout_msg is not None else f"{type(err_to_raise).__name__}: {err_to_raise}"
    for jid, fut in to_abort:
        fut.job.abort(abort_reason)
        worker.peer_table.abort_job(jid, abort_reason)
    if err_to_raise is not None:
        raise err_to_raise
    raise TimeoutError(timeout_msg or "P2P wait timed out")


def abort_p2p_jobs(worker: DensorWorker, job_ids: list[str], error: str = "aborted") -> dict[str, Any]:
    """Abort locally launched P2P jobs, pop their futures, and notify linked peers.

    Args:
        worker: Owning :class:`DensorWorker`.
        job_ids: Job IDs to abort.
        error: Error description propagated to peers.

    Returns:
        Status dictionary with number of targeted jobs.
    """
    table = worker.peer_table
    targets: list[tuple[str, P2PJobFuture | None]] = []
    with worker._p2p_futures_lock:
        for raw_id in job_ids:
            jid = str(raw_id)
            future = worker._p2p_futures.pop(jid, None)
            if future is not None or table.get_job(jid) is not None:
                targets.append((jid, future))
    for jid, future in targets:
        if future is not None:
            future.job.abort(error)
        table.abort_job(jid, error)
    return {"ok": True, "aborted": len(targets)}


def abort_session_p2p_jobs(worker: DensorWorker, session_ids: set[str]) -> int:
    """Abort and remove all tracked P2P jobs owned by ``session_ids``.

    Args:
        worker: Owning :class:`DensorWorker`.
        session_ids: Session identifiers being reaped or unregistered.

    Returns:
        Number of P2P jobs aborted.
    """
    if not session_ids:
        return 0
    targets: list[tuple[str, P2PJobFuture]] = []
    with worker._p2p_futures_lock:
        for jid, fut in list(worker._p2p_futures.items()):
            if fut.session_id in session_ids:
                worker._p2p_futures.pop(jid, None)
                targets.append((jid, fut))
    for jid, fut in targets:
        fut.job.abort("session expired")
        worker.peer_table.abort_job(jid, "session expired")
    return len(targets)


def abort_all_p2p_jobs(worker: DensorWorker, error: str = "worker closing") -> int:
    """Abort and pop all tracked P2P jobs on ``worker``.

    Args:
        worker: Owning :class:`DensorWorker`.
        error: Abort reason string.

    Returns:
        Number of P2P jobs aborted.
    """
    with worker._p2p_futures_lock:
        items = list(worker._p2p_futures.items())
        worker._p2p_futures.clear()
    for jid, fut in items:
        fut.job.abort(error)
        worker.peer_table.abort_job(jid, error)
    return len(items)


def join_threads(threads: Iterable[threading.Thread], deadline: float) -> bool:
    """Join threads against one shared deadline.

    Args:
        threads: Threads to join. The current thread is skipped.
        deadline: ``time.monotonic()`` value after which this function does not wait.

    Returns:
        ``True`` if all threads stopped.
    """
    others = [t for t in threads if t is not threading.current_thread() and t.is_alive()]
    for thread in others:
        thread.join(timeout=max(0.0, deadline - time.monotonic()))
    return not any(t.is_alive() for t in others)


def join_p2p_jobs(worker: DensorWorker, deadline: float) -> bool:
    """Wait for the P2P job threads of a worker and for their helper threads.

    Args:
        worker: Owning :class:`DensorWorker`.
        deadline: ``time.monotonic()`` value after which this function does not wait.

    Returns:
        ``True`` if all threads stopped.
    """
    with worker._p2p_futures_lock:
        jobs = list(worker._p2p_active_threads)
    jobs_stopped = join_threads(jobs, deadline)
    return join_threads(worker.peer_table.helper_threads(), deadline) and jobs_stopped
