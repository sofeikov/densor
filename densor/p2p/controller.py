"""Controller-side P2P topology distribution, job dispatch, and row placement helpers."""

from __future__ import annotations

import itertools
import os
import re
import threading
import time
import uuid
from concurrent.futures import Future, as_completed
from typing import TYPE_CHECKING, Any

from ..enums import P2PAlgorithm, RpcCommand
from ..logging_utils import get_logger
from .config import (
    p2p_disabled,
    resolve_p2p_algo,
    resolve_p2p_chunk_bytes,
    resolve_p2p_timeout_s,
)

if TYPE_CHECKING:
    from ..client import ClusterClient

_WILDCARD_HOSTS: frozenset[str] = frozenset({"", "0.0.0.0", "::", "[::]"})
_COLLECTIVE_COMMANDS: frozenset[str] = frozenset(
    {
        RpcCommand.ALL_GATHER.value,
        RpcCommand.ALL_REDUCE.value,
        RpcCommand.REDUCE_SCATTER.value,
    }
)


def _non_wildcard_host(value: Any) -> str | None:
    """Return a trimmed non-wildcard host string, or ``None`` if empty or wildcard.

    Args:
        value: Candidate host value.

    Returns:
        Usable dialable host string, or ``None``.
    """
    if value is None:
        return None
    text = str(value).strip()
    if text in _WILDCARD_HOSTS:
        return None
    return text


logger = get_logger(__name__)

_PAUSE_INITIAL_S = 30.0
_LINK_ERROR_RE = re.compile(r"\b(?:Timeout|Connection\w*|BrokenPipe|OS|EOF|gai)[Ee]rror\b|P2P handshake|\bdisconnected:")
_PAUSE_MAX_S = 600.0


def is_link_failure(exc: BaseException) -> bool:
    """Return whether a failed transfer means that workers cannot reach each other.

    Other errors, such as a full memory or a missing shard, say nothing about the link.

    Args:
        exc: Exception raised by :meth:`ControllerP2P.dispatch_jobs`.

    Returns:
        ``True`` for connection errors and timeouts, on the controller or reported by a worker.
    """
    if isinstance(exc, (OSError, EOFError)):
        return True
    return _LINK_ERROR_RE.search(str(getattr(exc, "remote_error", exc))) is not None


class ControllerP2P:
    """Controller-side topology distributor and P2P job scheduler."""

    def __init__(self, cluster: ClusterClient, *, epoch: int = 1) -> None:
        """Initialize controller P2P state for a cluster client.

        Args:
            cluster: :class:`ClusterClient` instance.
            epoch: Initial topology epoch seed.
        """
        self.cluster: ClusterClient = cluster
        self.epoch: int = int(epoch)
        self.topology_id: str = uuid.uuid4().hex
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
        self._paused: dict[frozenset[int], tuple[float, float]] = {}
        self._pause_lock: threading.Lock = threading.Lock()

    def group_usable(self, workers: frozenset[int]) -> bool:
        """Return whether direct transfers in a group of workers may be tried now.

        Args:
            workers: Indices of the workers that take part in a transfer.

        Returns:
            ``False`` while the group is paused after a failed transfer.
        """
        paused = self._paused.get(workers)
        return paused is None or time.monotonic() >= paused[0]

    def pause_group(self, workers: frozenset[int], started_at: float) -> None:
        """Stop direct transfers in a group for some time after a failure.

        Workers that cannot reach each other make every transfer wait for a timeout. The pause
        starts at 30 seconds and doubles with each failure, up to 10 minutes. Several transfers can
        fail for the same reason, so a transfer that started before the end of a pause does not
        change it.

        Args:
            workers: Indices of the workers that took part in the failed transfer.
            started_at: ``time.monotonic()`` value from the start of the failed transfer.
        """
        with self._pause_lock:
            paused = self._paused.get(workers)
            if paused is not None and started_at < paused[0]:
                return
            delay = _PAUSE_INITIAL_S if paused is None else min(_PAUSE_MAX_S, paused[1] * 2.0)
            self._paused[workers] = (time.monotonic() + delay, delay)
        logger.warning(
            "Direct transfer between workers %s failed; the controller relays the data for %.0f s", sorted(workers), delay
        )

    def resume_group(self, workers: frozenset[int]) -> None:
        """Forget earlier failures of a group after a transfer succeeds.

        Args:
            workers: Indices of the workers that took part in the transfer.
        """
        self._paused.pop(workers, None)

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
            RuntimeError: If any worker rejects configuration.
        """
        if self.disabled:
            self.ready = False
            return False
        workers = list(self.cluster.workers)
        if not workers:
            self.ready = False
            return False
        online_fn = getattr(self.cluster, "online_worker_indices", None)
        if callable(online_fn):
            online_indices = list(online_fn())
            if len(online_indices) < 2 and len(workers) >= 2:
                self.ready = False
                self.last_error = f"Only {len(online_indices)}/{len(workers)} workers online; deferring P2P configure"
                return False
        token = uuid.uuid4().hex + uuid.uuid4().hex
        n = len(workers)
        advertised: dict[int, tuple[str | None, int | None]] = {}
        max_worker_epoch = 0
        try:
            status_items = [(idx, {"cmd": RpcCommand.P2P_STATUS}, b"") for idx in range(n)]
            # This can run on a background thread, which must not consume the deferred error of a user
            # operation.
            status_results = self.cluster.call_rpc(status_items, op_name="densor::p2p_status", flush_first=False)
            self.stats["controller_payload_bytes"] += sum(len(payload) for _resp, payload in status_results)
            for idx, (status_resp, _payload) in enumerate(status_results):
                if status_resp.get("ok", True):
                    w_epoch = int(status_resp.get("epoch") or 0)
                    if w_epoch > max_worker_epoch:
                        max_worker_epoch = w_epoch
                    adv_host = _non_wildcard_host(status_resp.get("self_host"))
                    adv_port = status_resp.get("self_port")
                    advertised[idx] = (
                        adv_host,
                        int(adv_port) if adv_port is not None and int(adv_port) > 0 else None,
                    )
        except Exception:
            advertised = {}
        self.epoch = max(self.epoch + 1, max_worker_epoch + 1)

        endpoints: list[tuple[str, str, int]] = []
        for idx, w in enumerate(workers):
            adv_host, adv_port = advertised.get(idx, (None, None))
            host = str(
                _non_wildcard_host(getattr(w, "p2p_host", None))
                or adv_host
                or _non_wildcard_host(getattr(w, "host", None))
                or "127.0.0.1"
            )
            explicit_port = getattr(w, "p2p_port", None)
            port = int(
                (explicit_port if explicit_port is not None and int(explicit_port) > 0 else None)
                or adv_port
                or getattr(w, "port", 7701)
            )
            endpoints.append((str(w.name), host, port))

        items: list[tuple[int, dict[str, Any], bytes]] = []
        for idx, _w in enumerate(workers):
            peers = [
                {"id": j, "name": endpoints[j][0], "host": endpoints[j][1], "port": endpoints[j][2]}
                for j in range(n)
                if j != idx
            ]
            req: dict[str, Any] = {
                "cmd": RpcCommand.P2P_CONFIGURE,
                "epoch": self.epoch,
                "topology_id": self.topology_id,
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
            results = self.cluster.call_rpc(items, op_name="densor::p2p_configure", flush_first=False)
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
        self._paused.clear()
        return True

    def _poll_slice_seconds(self) -> float:
        """Compute a bounded ``P2P_WAIT`` poll slice shorter than lease TTL and RPC timeout.

        Returns:
            Poll slice duration in seconds.
        """
        lease_ttl_s = float(getattr(self.cluster, "lease_ttl_s", 15.0) or 15.0)
        worker_timeouts = [float(getattr(w, "timeout", 60.0) or 60.0) for w in self.cluster.workers]
        min_rpc_timeout = min(worker_timeouts) if worker_timeouts else 60.0
        return max(0.05, min(lease_ttl_s / 3.0, min_rpc_timeout / 3.0, 2.0))

    def dispatch_jobs(self, jobs: list[tuple[int, dict[str, Any]]]) -> list[dict[str, Any]]:
        """Launch P2P jobs in parallel and poll bounded wait slices with fail-fast abort.

        A deferred error of an earlier operation is not raised here. It stays recorded for the
        next synchronization point, so that it is not mistaken for a failed transfer.

        Args:
            jobs: List of ``(worker_idx, request_dict)`` pairs. Requests must include
                ``cmd`` and may include a shared ``job_id`` across workers.

        Returns:
            List of per-job result dictionaries in input order.

        Raises:
            RuntimeError: If the P2P controller is not configured.
            TimeoutError: If the overall collective deadline expires.
            Exception: First error reported by any worker.
        """
        if not self.ready:
            raise RuntimeError("P2P controller is not configured")
        prepared: list[tuple[int, dict[str, Any]]] = []
        launched_ids: set[str] = set()
        active_collectives: dict[tuple[str, tuple[int, ...]], tuple[str, set[int]]] = {}
        for worker_idx, raw_req in jobs:
            w_idx = int(worker_idx)
            req = dict(raw_req)
            explicit_id = req.get("job_id")
            if explicit_id:
                job_id = str(explicit_id)
            else:
                cmd_text = str(req.get("cmd", "job"))
                if cmd_text in _COLLECTIVE_COMMANDS:
                    key = (cmd_text, tuple(int(x) for x in req.get("group", [])))
                    existing = active_collectives.get(key)
                    if existing is None or w_idx in existing[1]:
                        job_id = self.new_job_id(cmd_text.lower())
                        active_collectives[key] = (job_id, {w_idx})
                    else:
                        job_id = existing[0]
                        existing[1].add(w_idx)
                else:
                    job_id = self.new_job_id(cmd_text.lower())
            req["job_id"] = job_id
            req["async"] = True
            req.setdefault("epoch", self.epoch)
            req.setdefault("topology_id", self.topology_id)
            req.setdefault("chunk_bytes", self.chunk_bytes)
            req.setdefault("timeout_s", self.timeout_s)
            prepared.append((w_idx, req))
            launched_ids.add(job_id)

        launch_items = [(idx, req, b"") for idx, req in prepared]
        self.stats["jobs_launched"] += len(launch_items)
        self.stats["controller_payload_bytes"] += sum(len(payload) for _, _, payload in launch_items)
        try:
            self.cluster.call_rpc(launch_items, op_name="densor::p2p_launch", flush_first=False)
        except Exception:
            self.abort_jobs(launched_ids)
            raise

        pending_by_worker: dict[int, list[str]] = {}
        prep_by_worker_job: dict[tuple[int, str], int] = {}
        for prep_idx, (idx, req) in enumerate(prepared):
            jid = str(req["job_id"])
            pending_by_worker.setdefault(idx, []).append(jid)
            prep_by_worker_job[(idx, jid)] = prep_idx

        out: list[dict[str, Any]] = [{"ok": True} for _ in prepared]
        poll_slice_s = self._poll_slice_seconds()
        overall_deadline = time.monotonic() + max(60.0, self.timeout_s * 10.0)

        try:
            while pending_by_worker:
                if time.monotonic() > overall_deadline:
                    raise TimeoutError(f"P2P jobs timed out waiting for workers {sorted(pending_by_worker)}")
                worker_list = sorted(pending_by_worker.keys())
                if len(worker_list) == 1:
                    idx = worker_list[0]
                    ids = pending_by_worker[idx]
                    wait_req: dict[str, Any] = {
                        "cmd": RpcCommand.P2P_WAIT,
                        "job_ids": ids,
                        "poll_s": poll_slice_s,
                    }
                    resp, payload = self.cluster.workers[idx].call(
                        wait_req, b"", op_name="densor::p2p_wait", flush_first=False
                    )
                    self.stats["controller_payload_bytes"] += len(payload)
                    self._apply_wait_response(idx, ids, resp, pending_by_worker, prep_by_worker_job, out)
                    continue

                future_to_req: dict[Future[tuple[dict[str, Any], bytes]], tuple[int, list[str]]] = {}
                for idx in worker_list:
                    ids = pending_by_worker[idx]
                    wait_req = {
                        "cmd": RpcCommand.P2P_WAIT,
                        "job_ids": ids,
                        "poll_s": poll_slice_s,
                    }
                    fut = self.cluster._pool.submit(
                        self.cluster.workers[idx].call,
                        wait_req,
                        b"",
                        op_name="densor::p2p_wait",
                        flush_first=False,
                    )
                    future_to_req[fut] = (idx, ids)

                for fut in as_completed(future_to_req):
                    idx, ids = future_to_req[fut]
                    resp, payload = fut.result()
                    self.stats["controller_payload_bytes"] += len(payload)
                    self._apply_wait_response(idx, ids, resp, pending_by_worker, prep_by_worker_job, out)
        except Exception:
            self.abort_jobs(launched_ids)
            raise
        return out

    @staticmethod
    def _apply_wait_response(
        worker_idx: int,
        requested_ids: list[str],
        resp: dict[str, Any],
        pending_by_worker: dict[int, list[str]],
        prep_by_worker_job: dict[tuple[int, str], int],
        out: list[dict[str, Any]],
    ) -> None:
        """Apply one worker's ``P2P_WAIT`` response to ``out`` and ``pending_by_worker``.

        Args:
            worker_idx: Responding worker index.
            requested_ids: Job IDs sent in the ``P2P_WAIT`` request.
            resp: Worker response dictionary.
            pending_by_worker: Mutable map of worker index to remaining pending job IDs.
            prep_by_worker_job: Map from ``(worker_idx, job_id)`` to output list index.
            out: Output results list updated in place.
        """
        results = resp.get("results", [])
        for res_pos, res in enumerate(results):
            if not isinstance(res, dict):
                continue
            jid = str(res.get("job_id") or (requested_ids[res_pos] if res_pos < len(requested_ids) else ""))
            prep_idx = prep_by_worker_job.get((worker_idx, jid))
            if prep_idx is not None:
                out[prep_idx] = res
        if resp.get("done", True):
            pending_by_worker.pop(worker_idx, None)
        else:
            rem = [str(jid) for jid in resp.get("pending", [])]
            if rem:
                pending_by_worker[worker_idx] = rem
            else:
                pending_by_worker.pop(worker_idx, None)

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
                flush_first=False,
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
            "topology_id": self.topology_id,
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
