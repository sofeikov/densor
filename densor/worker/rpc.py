"""Composed DensorWorker RPC dispatcher and TCP client serving loop."""

from __future__ import annotations

import hmac
import os
import select
import socket
import time
import traceback
from typing import Any

import torch

from .. import p2p, transport
from ..enums import (
    NON_BATCHABLE_COMMANDS,
    P2P_JOB_COMMANDS,
    PASSIVE_COMMANDS,
    Backend,
    BinaryOp,
    InplaceInitOp,
    MatmulOp,
    MemoryTier,
    PeerFrameKind,
    ReduceOp,
    RpcCommand,
    TernaryOp,
    UnaryOp,
    WireCompression,
    WireDtype,
)
from ..logging_utils import get_logger
from ..protocol import (
    dtype_to_name,
    name_to_dtype,
    pack_tensor,
    pack_tensor_payload,
    recv_raw_frame,
    send_frame,
    unpack_tensor,
)
from ..resilience import enable_tcp_keepalive
from .core import _CONN_COUNTER
from .hardware import (
    _is_oom_error,
)
from .matmul import matrix_product
from .ops_aten import _WorkerAtenOpsMixin
from .ops_core import _WorkerCoreOpsMixin
from .ops_llm import _WorkerLlmOpsMixin
from .replay import ReplayTrace
from .safetensors import _WorkerSafetensorsMixin
from .store import (
    ShardStore,
    TierMoveStats,
)
from .telemetry import _WorkerTelemetryMixin

logger = get_logger(__name__)

_DEFAULT_REPLAY_POLL_MS: float = 250.0


def _replay_poll_seconds() -> float:
    """Return how long a worker polls for the next message of a replay before it sleeps.

    Returns:
        Seconds from ``DENSOR_REPLAY_POLL_MS``, or the default for a missing or invalid value.
    """
    raw = os.environ.get("DENSOR_REPLAY_POLL_MS", "").strip()
    try:
        return max(0.0, float(raw)) / 1000.0 if raw else _DEFAULT_REPLAY_POLL_MS / 1000.0
    except ValueError:
        return _DEFAULT_REPLAY_POLL_MS / 1000.0


def _poll_until_readable(conn: socket.socket, seconds: float) -> None:
    """Wait for data without letting the CPU sleep.

    An idle CPU core lowers its clock. The next replay segment then launches its GPU work up to three
    times slower.

    Args:
        conn: Client socket.
        seconds: Time after which the caller waits in the normal way.
    """
    poller = select.poll()
    poller.register(conn, select.POLLIN)
    end = time.perf_counter() + seconds
    while not poller.poll(0) and time.perf_counter() < end:
        pass


class DensorWorker(
    _WorkerTelemetryMixin,
    _WorkerCoreOpsMixin,
    _WorkerLlmOpsMixin,
    _WorkerAtenOpsMixin,
    _WorkerSafetensorsMixin,
):
    """Heterogeneous GPU worker executing sharded ATen ops and P2P transfers."""

    def _verify_auth_token(self, token: Any) -> bool:
        """Verify ``token`` against ``self.auth_token`` in constant time.

        Args:
            token: Candidate token from an ``AUTH`` frame.

        Returns:
            ``True`` when auth is disabled or ``token`` matches ``self.auth_token``.
        """
        if self.auth_token is None:
            return True
        return isinstance(token, str) and hmac.compare_digest(token, self.auth_token)

    def _bench_dma(self, req: dict[str, Any]) -> dict[str, Any]:
        """Measure temporary Host-RAM to device DMA bandwidth without touching ``self.store``.

        Args:
            req: RPC header dict with optional ``nbytes`` and ``iters`` fields.

        Returns:
            Telemetry dictionary containing ``h2d_gb_s``, ``d2h_gb_s``, ``pinned``,
            ``backend``, ``device_name``, ``nbytes``, ``iters``, and ``tier1_enabled``.
        """
        raw_nbytes = int(req.get("nbytes", 4 * 1024 * 1024))
        raw_iters = int(req.get("iters", 3))
        iters = max(1, min(10, raw_iters))
        min_bytes = 65536
        max_bytes = 16 * 1024 * 1024

        with self.lock:
            tier1_enabled = bool(self.store.tier1_enabled)
            vram_budget = self.store.vram_budget
            if self.backend == Backend.CUDA:
                free_b, _total_b = torch.cuda.mem_get_info(self.device)
                avail_bytes = int(free_b)
            elif self.backend == Backend.MPS:
                avail_bytes = max(
                    0,
                    int(torch.mps.recommended_max_memory()) - int(torch.mps.current_allocated_memory()),
                )
            else:
                avail_bytes = 16 * 1024 * 1024
            if vram_budget is not None and vram_budget > 0:
                avail_bytes = min(avail_bytes, int(vram_budget))

        cap_bytes = max(min_bytes, avail_bytes // 8)
        nbytes = max(min_bytes, min(raw_nbytes, max_bytes, cap_bytes))
        if self.backend == Backend.CPU:
            nbytes = min(nbytes, 2 * 1024 * 1024)

        pinned = False
        host_t: torch.Tensor | None = None
        dev_t: torch.Tensor | None = None
        try:
            with self.lock:
                if self.backend == Backend.CUDA:
                    try:
                        host_t = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
                        pinned = True
                    except Exception:
                        host_t = torch.empty((nbytes,), dtype=torch.uint8)
                        pinned = False
                    dev_t = torch.empty((nbytes,), dtype=torch.uint8, device=self.device)
                    dev_t.copy_(host_t, non_blocking=pinned)
                    host_t.copy_(dev_t, non_blocking=pinned)
                    self._sync_device()

                    t0 = time.perf_counter()
                    for _ in range(iters):
                        dev_t.copy_(host_t, non_blocking=pinned)
                    self._sync_device()
                    h2d_s = max(time.perf_counter() - t0, 1e-9)

                    t1 = time.perf_counter()
                    for _ in range(iters):
                        host_t.copy_(dev_t, non_blocking=pinned)
                    self._sync_device()
                    d2h_s = max(time.perf_counter() - t1, 1e-9)
                elif self.backend == Backend.MPS:
                    host_t = torch.empty((nbytes,), dtype=torch.uint8)
                    dev_t = torch.empty((nbytes,), dtype=torch.uint8, device=self.device)
                    dev_t.copy_(host_t)
                    host_t.copy_(dev_t)
                    self._sync_device()

                    t0 = time.perf_counter()
                    for _ in range(iters):
                        dev_t.copy_(host_t)
                    self._sync_device()
                    h2d_s = max(time.perf_counter() - t0, 1e-9)

                    t1 = time.perf_counter()
                    for _ in range(iters):
                        host_t.copy_(dev_t)
                    self._sync_device()
                    d2h_s = max(time.perf_counter() - t1, 1e-9)
                else:
                    host_t = torch.empty((nbytes,), dtype=torch.uint8)
                    dev_t = torch.empty((nbytes,), dtype=torch.uint8)
                    dev_t.copy_(host_t)
                    host_t.copy_(dev_t)

                    t0 = time.perf_counter()
                    for _ in range(iters):
                        dev_t.copy_(host_t)
                    h2d_s = max(time.perf_counter() - t0, 1e-9)

                    t1 = time.perf_counter()
                    for _ in range(iters):
                        host_t.copy_(dev_t)
                    d2h_s = max(time.perf_counter() - t1, 1e-9)
        finally:
            del dev_t, host_t

        total_bytes = float(nbytes * iters)
        h2d_gb_s = (total_bytes / h2d_s) / 1e9
        d2h_gb_s = (total_bytes / d2h_s) / 1e9
        return {
            "ok": True,
            "name": self.name,
            "backend": self.backend,
            "device_name": self.device_name,
            "nbytes": nbytes,
            "iters": iters,
            "pinned": pinned,
            "h2d_gb_s": round(h2d_gb_s, 3),
            "d2h_gb_s": round(d2h_gb_s, 3),
            "tier1_enabled": tier1_enabled,
        }

    def _heartbeat_locked(self, req: dict[str, Any]) -> dict[str, Any]:
        """Register or refresh a session lease while holding the worker lock.

        Args:
            req: ``HEARTBEAT`` request.

        Returns:
            Response header with the lease state.

        Raises:
            ValueError: If the session id is empty or the lease TTL is not positive.
        """
        session_id = str(req.get("session_id") or "").strip()
        if not session_id:
            raise ValueError("HEARTBEAT requires a non-empty session_id")
        raw_ttl = req.get("lease_ttl_s")
        lease_ttl_s = float(raw_ttl) if raw_ttl is not None else None
        if lease_ttl_s is not None and lease_ttl_s <= 0:
            raise ValueError(f"lease_ttl_s must be > 0, got {lease_ttl_s}")
        raw_eph = req.get("ephemeral")
        ephemeral = bool(raw_eph) if raw_eph is not None else None
        owner_pid = req.get("owner_pid")
        hostname = req.get("hostname")
        lease = self._register_or_refresh_session_locked(
            session_id,
            lease_ttl_s=lease_ttl_s,
            ephemeral=ephemeral,
            owner_pid=int(owner_pid) if owner_pid is not None else None,
            hostname=str(hostname) if hostname is not None else None,
            create_if_missing=True,
        )
        assert lease is not None
        return {
            "ok": True,
            "instance_id": self.instance_id,
            "session_id": lease.session_id,
            "lease_ttl_s": lease.lease_ttl_s,
            "ephemeral": lease.ephemeral,
            "expires_in_s": round(max(0.0, lease.expires_at_mono - time.monotonic()), 3),
        }

    def _heartbeat_while_busy(self, req: dict[str, Any]) -> dict[str, Any]:
        """Extend a session lease while another thread holds the worker lock.

        The lease must not expire during a long operation, because the reaper would then free
        the tensors of a live controller as soon as the operation ends.

        Args:
            req: ``HEARTBEAT`` request.

        Returns:
            Response header with ``"busy": True``.

        Raises:
            ValueError: If the request has no session id.
        """
        session_id = str(req.get("session_id") or "").strip()
        if not session_id:
            raise ValueError("HEARTBEAT requires a non-empty session_id")
        resp: dict[str, Any] = {"ok": True, "busy": True, "instance_id": self.instance_id, "session_id": session_id}
        lease = self.sessions.get(session_id)
        if lease is not None:
            now_mono = time.monotonic()
            lease.last_heartbeat_at = time.time()
            lease.last_heartbeat_mono = now_mono
            lease.expires_at_mono = now_mono + lease.lease_ttl_s
            resp.update(lease_ttl_s=lease.lease_ttl_s, ephemeral=lease.ephemeral, expires_in_s=lease.lease_ttl_s)
        return resp

    def _free_after_failure(self, commands: list[Any]) -> None:
        """Run only the ``FREE`` commands behind a failed command of a ``BATCH``.

        The controller sends the ``FREE`` of a shard one time, so a lost one keeps its memory in use.

        Args:
            commands: Commands of the batch that do not run.
        """
        for req in commands:
            if isinstance(req, dict) and req.get("cmd") == RpcCommand.FREE:
                self.handle(req, b"")


    def handle(self, req: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
        """Execute one RPC request and record worker activity for the idle memory release.

        Args:
            req: Parsed JSON command dictionary containing ``"cmd"`` and arguments.
            payload: Optional binary tensor payload accompanying ``req``.

        Returns:
            Tuple of ``(response_header_dict, response_payload_bytes)``.

        Raises:
            ValueError: If the command or any required argument is invalid.
        """
        try:
            return self._handle_command(req, payload)
        except Exception:
            if "alloc_shape" in req:
                self._restore_folded_alloc(req)
            raise
        finally:
            if req.get("cmd") not in PASSIVE_COMMANDS:
                self._last_activity_mono = time.monotonic()

    def _restore_folded_alloc(self, req: dict[str, Any]) -> None:
        """Create the empty output shard that a failed command was going to replace.

        The client drops ``ALLOC_EMPTY`` when the next command replaces the shard. If that
        command fails, the controller still holds a tensor for the shard, so it must exist.

        Args:
            req: Failed request with ``alloc_shape`` and ``alloc_dtype``.
        """
        try:
            self._alloc_folded_output(req)
        except Exception:
            logger.exception("Worker %s could not restore the output shard of %s", self.name, req.get("cmd"))

    def _alloc_folded_output(self, req: dict[str, Any]) -> None:
        """Run the ``ALLOC_EMPTY`` that the controller merged into a command.

        Args:
            req: Request with ``alloc_shape`` and ``alloc_dtype``.
        """
        sid = int(req["out_id"] if "out_id" in req else req["dst_id"])
        meta = {key: req[key] for key in ("storage_id", "session_id", "owner_pid", "start", "end") if key in req}
        with self.lock:
            if sid not in self.store:
                alloc = {"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": sid, "shape": req["alloc_shape"], "dtype": req["alloc_dtype"]}
                self._handle_command({**alloc, **meta}, b"")

    def _handle_command(self, req: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
        """Dispatch a single decoded RPC request and return response header and payload.

        Args:
            req: Parsed JSON command dictionary containing ``"cmd"`` and arguments.
            payload: Optional binary tensor payload accompanying ``req``.

        Returns:
            Tuple of ``(response_header_dict, response_payload_bytes)``.

        Raises:
            ValueError: If the command or any required argument is invalid.
        """
        try:
            cmd = RpcCommand(req["cmd"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Unknown RPC command: {req.get('cmd')}") from exc

        if cmd == RpcCommand.AUTH:
            if self.auth_token is None:
                return {"ok": True, "authenticated": False, "auth_required": False}, b""
            if not self._verify_auth_token(req.get("token")):
                raise PermissionError("Authentication failed: invalid auth token")
            return {"ok": True, "authenticated": True, "auth_required": True}, b""

        if cmd == RpcCommand.PING:
            return {
                "ok": True,
                "name": self.name,
                "backend": self.backend,
                "auth_required": self.auth_token is not None,
                "wire_capabilities": self.wire_capabilities(),
                "instance_id": self.instance_id,
                "wake_count": int(self.wake_count),
                "last_wake_at": self.last_wake_at,
            }, b""

        if cmd == RpcCommand.INFO:
            return self._info(), b""

        if cmd == RpcCommand.HEARTBEAT:
            if not self.lock.acquire(blocking=False):
                return self._heartbeat_while_busy(req), b""
            try:
                return self._heartbeat_locked(req), b""
            finally:
                self.lock.release()

        if cmd == RpcCommand.BENCH_DMA:
            return self._bench_dma(req), b""

        if cmd == RpcCommand.LOAD_SHARDS:
            return self._load_shards_locked(req), b""
        if cmd == RpcCommand.P2P_CONFIGURE:
            return self.peer_table.configure(req), b""
        if cmd == RpcCommand.P2P_STATUS:
            return {"ok": True, **self.peer_table.status()}, b""
        if cmd in P2P_JOB_COMMANDS:
            future = p2p.launch_p2p_job(self, cmd, req)
            if bool(req.get("async", False)):
                return {"ok": True, "accepted": True, "job_id": future.job_id}, b""
            try:
                wait_timeout = req.get("wait_timeout_s")
                result = future.wait(timeout_s=float(wait_timeout) if wait_timeout is not None else None)
                return result, b""
            finally:
                with self._p2p_futures_lock:
                    self._p2p_futures.pop(future.job_id, None)
        if cmd == RpcCommand.P2P_WAIT:
            raw_ids = req.get("job_ids", [])
            if not isinstance(raw_ids, list):
                raise ValueError("P2P_WAIT requires a list of job_ids")
            wait_timeout = req.get("timeout_s")
            poll_s = req.get("poll_s")
            result = p2p.wait_p2p_jobs(
                self,
                [str(job_id) for job_id in raw_ids],
                timeout_s=float(wait_timeout) if wait_timeout is not None else None,
                poll_s=float(poll_s) if poll_s is not None else None,
            )
            return result, b""
        if cmd == RpcCommand.P2P_ABORT:
            raw_ids = req.get("job_ids", [])
            if not isinstance(raw_ids, list):
                raise ValueError("P2P_ABORT requires a list of job_ids")
            return p2p.abort_p2p_jobs(
                self,
                [str(job_id) for job_id in raw_ids],
                str(req.get("error", "aborted")),
            ), b""

        with self.lock:
            if cmd == RpcCommand.BATCH:
                commands = req.get("commands")
                if not isinstance(commands, list):
                    raise ValueError("BATCH requires a list of command dicts")
                completed = 0
                stat_keys = (
                    "evicted",
                    "evictions_delta",
                    "promotions_delta",
                    "dma_to_tier1_bytes",
                    "dma_to_tier0_bytes",
                    "tier0_to_tier2_bytes",
                    "tier2_to_tier0_bytes",
                )
                agg_stats: dict[str, int] = {}
                for idx, sub_req in enumerate(commands):
                    self._raise_if_closing()
                    if not isinstance(sub_req, dict) or "cmd" not in sub_req:
                        raise ValueError(f"BATCH entry {idx} must be a dict with 'cmd'")
                    try:
                        sub_cmd = RpcCommand(sub_req["cmd"])
                    except ValueError:
                        sub_cmd = None
                    if sub_cmd in NON_BATCHABLE_COMMANDS or sub_cmd == RpcCommand.BATCH:
                        raise ValueError(f"Command {sub_req['cmd']!r} is not allowed inside BATCH")
                    try:
                        sub_resp, _ = self.handle(sub_req, b"")
                    except Exception as exc:
                        err_resp: dict[str, Any] = {
                            "ok": False,
                            "batch_error": True,
                            "failed_index": idx,
                            "completed": completed,
                            "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(),
                            **agg_stats,
                        }
                        self._free_after_failure(commands[idx + 1 :])
                        return err_resp, b""
                    for skey in stat_keys:
                        sval = sub_resp.get(skey, 0)
                        if isinstance(sval, int) and not isinstance(sval, bool) and sval > 0:
                            agg_stats[skey] = agg_stats.get(skey, 0) + sval
                    if not sub_resp.get("ok", True):
                        err_resp = {
                            "ok": False,
                            "batch_error": True,
                            "failed_index": idx,
                            "completed": completed,
                            "error": str(sub_resp.get("error", "unknown error")),
                            "traceback": str(sub_resp.get("traceback", "")),
                            **agg_stats,
                        }
                        self._free_after_failure(commands[idx + 1 :])
                        return err_resp, b""
                    completed += 1
                batch_resp: dict[str, Any] = {"ok": True, "batch": True, "count": completed, **agg_stats}
                return batch_resp, b""

            if cmd == RpcCommand.REPLAY_RUN:
                trace = self.replay_traces.get(str(req["trace_id"]))
                if trace is None:
                    raise ValueError(f"Unknown replay trace {req['trace_id']}")
                sizes = [int(n) for n in req.get("sizes", [])]
                track = bool(req.get("track_memory", False))
                advance = tuple(int(n) for n in req.get("advance", ()))
                return trace.run(int(req["segment"]), int(req["step"]), sizes, payload, advance=advance, track_memory=track)
            if cmd == RpcCommand.REPLAY_DEFINE:
                # A controller that stopped without REPLAY_DROP leaves its traces behind.
                live = {key: t for key, t in self.replay_traces.items() if t.session_id in self.sessions}
                live[str(req["trace_id"])] = ReplayTrace.from_payload(self, payload, str(req.get("session_id", "")))
                self.replay_traces = live
                return {"ok": True}, b""
            if cmd == RpcCommand.REPLAY_DROP:
                dropped = self.replay_traces.pop(str(req["trace_id"]), None)
                first, last = (int(n) for n in req["shard_range"])
                left = [sid for sid in list(self.shards) if first <= sid < last]
                freed = sum(self._remove_shard_locked(sid) is not None for sid in left)
                return {"ok": True, "dropped": dropped is not None, "freed": freed}, b""

            if cmd == RpcCommand.PREFETCH:
                raw_ids = req.get("shard_ids", [])
                if not isinstance(raw_ids, list):
                    raise ValueError("PREFETCH requires a list of shard_ids")
                shard_ids = [int(s) for s in raw_ids]
                queued = self.prefetch_shards(shard_ids)
                return {"ok": True, "queued": queued}, b""

            if cmd == RpcCommand.REGISTER_SESSION:
                session_id = str(req.get("session_id") or "").strip()
                if not session_id:
                    raise ValueError("REGISTER_SESSION requires a non-empty session_id")
                raw_ttl = req.get("lease_ttl_s")
                lease_ttl_s = self.default_lease_ttl_s if raw_ttl is None else float(raw_ttl)
                if lease_ttl_s <= 0:
                    raise ValueError(f"lease_ttl_s must be > 0, got {lease_ttl_s}")
                ephemeral = bool(req.get("ephemeral", False))
                owner_pid = req.get("owner_pid")
                hostname = req.get("hostname")
                session_existed = session_id in self.sessions
                lease = self._register_or_refresh_session_locked(
                    session_id,
                    lease_ttl_s=lease_ttl_s,
                    ephemeral=ephemeral,
                    owner_pid=int(owner_pid) if owner_pid is not None else None,
                    hostname=str(hostname) if hostname is not None else None,
                    create_if_missing=True,
                )
                assert lease is not None
                existing_shards = sum(
                    1 for meta in self.shard_meta.values() if meta.get("session_id") == lease.session_id
                )
                return {
                    "ok": True,
                    "session_id": lease.session_id,
                    "session_existed": session_existed,
                    "existing_shards": existing_shards,
                    "instance_id": self.instance_id,
                    "wake_count": int(self.wake_count),
                    "last_wake_at": self.last_wake_at,
                    "lease_ttl_s": lease.lease_ttl_s,
                    "ephemeral": lease.ephemeral,
                    "expires_in_s": round(max(0.0, lease.expires_at_mono - time.monotonic()), 3),
                }, b""

            if cmd == RpcCommand.UNREGISTER_SESSION:
                session_id = str(req.get("session_id") or "").strip()
                if not session_id:
                    raise ValueError("UNREGISTER_SESSION requires a non-empty session_id")
                freed_shards, freed_bytes = self._free_session_shards_locked([session_id], remove_sessions=True)
                return {
                    "ok": True,
                    "session_id": session_id,
                    "freed": freed_shards,
                    "freed_bytes": freed_bytes,
                    "remaining_shards": len(self.shards),
                }, b""

            if cmd == RpcCommand.LIST_SHARDS:
                return {
                    "ok": True,
                    "worker": self.name,
                    "backend": self.backend,
                    "pid": os.getpid(),
                    "shards": self._list_shards_locked(),
                    "sessions": self._sessions_summary_locked(),
                }, b""

            if cmd == RpcCommand.GC:
                freed = 0
                freed_bytes = 0
                target_ids: list[int] = []
                if "shard_ids" in req:
                    target_ids = [int(s) for s in req.get("shard_ids", [])]
                elif req.get("session_id") is not None:
                    sess_id = str(req["session_id"])
                    target_ids = [
                        sid
                        for sid in list(self.shards.keys())
                        if self.shard_meta.get(sid, {}).get("session_id") is not None
                        and str(self.shard_meta[sid]["session_id"]) == sess_id
                    ]
                    if bool(req.get("unregister", False)):
                        self.sessions.pop(sess_id, None)
                for sid in target_ids:
                    nbytes = self._remove_shard_locked(sid)
                    if nbytes is not None:
                        freed += 1
                        freed_bytes += nbytes
                if bool(req.get("empty_cache", True)) or freed > 0:
                    self._release_gpu_memory_locked()
                return {
                    "ok": True,
                    "freed": freed,
                    "freed_bytes": freed_bytes,
                    "remaining_shards": len(self.shards),
                }, b""

            if cmd == RpcCommand.ALLOC_EMPTY:
                sid = int(req["shard_id"])
                shape = tuple(int(d) for d in req["shape"])
                dtype = name_to_dtype(req["dtype"])
                self._remove_shard_locked(sid)
                need_bytes = ShardStore._shape_nbytes(shape, dtype)
                stats = TierMoveStats()
                target_tier = self._choose_target_tier_locked(need_bytes, req.get("tier"))
                if target_tier == MemoryTier.TIER2:
                    tensor = self.store.alloc_tier2(sid, shape, dtype)
                    self._record_shard_meta(sid, tensor, req, tier=MemoryTier.TIER2)
                elif target_tier == MemoryTier.TIER1:
                    tensor = self.store.alloc_tier1(sid, shape, dtype)
                    actual = self.store.tier_of(sid)
                    self._record_shard_meta(sid, tensor, req, tier=actual)
                else:
                    stats = self.store.evict_for_budget(need_bytes, protect={sid})
                    dev = self._target_device(dtype)
                    try:
                        tensor, oom_stats = self._run_with_oom_retry_locked(
                            lambda: torch.empty(shape, dtype=dtype, device=dev),
                            protect={sid},
                        )
                        stats = stats + oom_stats
                        stats = stats + self._store_shard_locked(sid, tensor, req, protect={sid})
                    except Exception as exc:
                        if self.store.host_tier_enabled and _is_oom_error(exc):
                            tensor = self.store.alloc_tier1(sid, shape, dtype)
                            self._record_shard_meta(sid, tensor, req, tier=self.store.tier_of(sid))
                        else:
                            raise
                resp: dict[str, Any] = {"ok": True, **stats.to_rpc_fields()}
                return resp, b""

            if cmd == RpcCommand.PUT:
                sid = int(req["shard_id"])
                shape = tuple(int(d) for d in req["shape"])
                dtype = name_to_dtype(req["dtype"])
                cpu_t = unpack_tensor(payload, shape, req["dtype"])
                self._remove_shard_locked(sid)
                need_bytes = self._nbytes(cpu_t)
                from_wire_payload = (
                    transport.WirePayload is not None
                    and isinstance(payload, transport.WirePayload)
                    and len(payload) > 0
                )
                oversized_cpu = need_bytes > 0 and cpu_t.untyped_storage().nbytes() > need_bytes
                detach_cpu = from_wire_payload or oversized_cpu
                stats = TierMoveStats()
                target_tier = self._choose_target_tier_locked(need_bytes, req.get("tier"))
                if target_tier == MemoryTier.TIER2:
                    self.store.put_tier2(sid, cpu_t)
                    self._record_shard_meta(sid, self.store[sid], req, tier=MemoryTier.TIER2)
                elif target_tier == MemoryTier.TIER1:
                    self.store.put_tier1(sid, cpu_t, count_direct=True, detach_staging=detach_cpu)
                    self._record_shard_meta(sid, self.store[sid], req, tier=self.store.tier_of(sid))
                else:
                    stats = self.store.evict_for_budget(need_bytes, protect={sid})
                    dev = self._target_device(dtype)
                    need_cpu_clone = dev.type == Backend.CPU and detach_cpu
                    try:
                        tensor, oom_stats = self._run_with_oom_retry_locked(
                            lambda: cpu_t.clone() if need_cpu_clone else cpu_t.to(device=dev),
                            protect={sid},
                        )
                        stats = stats + oom_stats
                        stats = stats + self._store_shard_locked(sid, tensor, req, protect={sid})
                    except Exception as exc:
                        if self.store.host_tier_enabled and _is_oom_error(exc):
                            self.store.put_tier1(sid, cpu_t, count_direct=True, detach_staging=detach_cpu)
                            self._record_shard_meta(sid, self.store[sid], req, tier=self.store.tier_of(sid))
                        else:
                            raise
                resp = {"ok": True, "tier": str(self._shard_tier(sid)), **stats.to_rpc_fields()}
                return resp, b""

            if cmd == RpcCommand.GET:
                sid = int(req["shard_id"])
                t = self.store[sid]
                if sid in self.store.tier0:
                    self.store.tier0.move_to_end(sid)
                    self.store.note_use(sid)
                    self._sync_device()
                raw = pack_tensor_payload(t, copy=True)
                return {
                    "ok": True,
                    "shape": list(t.shape),
                    "dtype": dtype_to_name(t.dtype),
                    "tier": self._shard_tier(sid),
                }, raw

            if cmd == RpcCommand.GET_SLICE:
                sid = int(req["shard_id"])
                t = self.store[sid]
                if "ranges" in req:
                    sub = t
                    for dim_idx, spans in enumerate(req["ranges"]):
                        if not spans:
                            sub = sub.narrow(dim_idx, 0, 0)
                        elif len(spans) == 1:
                            start, length = int(spans[0][0]), int(spans[0][1])
                            sub = sub.narrow(dim_idx, start, length)
                        else:
                            parts = [sub.narrow(dim_idx, int(s), int(span_len)) for s, span_len in spans]
                            sub = torch.cat(parts, dim=dim_idx)
                elif "flat_offsets" in req:
                    offsets = [int(o) for o in req["flat_offsets"]]
                    view_dtype_name = req.get("view_dtype")
                    target_dtype = name_to_dtype(view_dtype_name) if view_dtype_name else t.dtype
                    if not offsets:
                        sub = torch.empty((0,), dtype=target_dtype)
                    elif t.is_contiguous():
                        flat = t.reshape(-1)
                        if target_dtype != t.dtype:
                            flat = flat.view(target_dtype)
                        idx = torch.tensor(offsets, dtype=torch.long, device=t.device)
                        sub = flat.index_select(0, idx)
                    elif target_dtype == t.dtype:
                        shape = tuple(t.shape)
                        vals = []
                        for off in offsets:
                            rem = off
                            coords: list[int] = []
                            for d in reversed(shape):
                                coords.append(rem % d)
                                rem //= d
                            coords.reverse()
                            elem = t[tuple(coords)] if coords else t
                            vals.append(elem.item())
                        sub = torch.tensor(vals, dtype=t.dtype)
                    else:
                        flat = t.contiguous().reshape(-1).view(target_dtype)
                        idx = torch.tensor(offsets, dtype=torch.long, device=t.device)
                        sub = flat.index_select(0, idx)
                else:
                    raise ValueError("GET_SLICE requires 'ranges' or 'flat_offsets'")

                return {
                    "ok": True,
                    "shape": list(sub.shape),
                    "dtype": dtype_to_name(sub.dtype),
                    "tier": self._shard_tier(sid),
                }, pack_tensor_payload(sub, copy=True)

            if cmd == RpcCommand.FREE:
                freed = 0
                shard_ids = req.get("shard_ids", [])
                for sid in shard_ids:
                    if self._remove_shard_locked(int(sid)) is not None:
                        freed += 1
                # Freed blocks stay in the allocator for reuse. The reaper thread returns them
                # to the driver once the worker is idle (see _release_idle_memory).
                if len(shard_ids) == 0 or req.get("empty_cache"):
                    self._release_gpu_memory_locked()
                return {"ok": True, "freed": freed}, b""

            if cmd == RpcCommand.COPY_SHARD:
                src_id = int(req["src_id"])
                dst_id = int(req["dst_id"])
                src, stats = self.store.ensure_in_vram(src_id, protect={src_id})
                src_nbytes = self._nbytes(src)
                if self._is_host_tier_locked(src_id) or (
                    self.store.host_tier_enabled and not self.store.fits_in_tier0(src_nbytes)
                ):
                    out = src.detach().clone()
                    stats = stats + self._store_shard_locked(
                        dst_id,
                        out,
                        req,
                        src_sid=src_id,
                        protect={src_id, dst_id},
                        force_tier1=True,
                        count_direct_tier1=True,
                    )
                else:
                    stats = stats + self.store.evict_for_budget(src_nbytes, protect={src_id, dst_id})
                    try:
                        out, oom_stats = self._run_with_oom_retry_locked(
                            lambda: self.store[src_id].clone(),
                            protect={src_id, dst_id},
                        )
                        stats = stats + oom_stats
                        stats = stats + self._store_shard_locked(
                            dst_id,
                            out,
                            req,
                            src_sid=src_id,
                            protect={src_id, dst_id},
                        )
                    except Exception as exc:
                        if self.store.host_tier_enabled and _is_oom_error(exc):
                            out = self.store[src_id].detach().to(Backend.CPU).clone()
                            stats = stats + self._store_shard_locked(
                                dst_id,
                                out,
                                req,
                                src_sid=src_id,
                                protect={src_id, dst_id},
                                force_tier1=True,
                                count_direct_tier1=True,
                            )
                        else:
                            raise
                resp = {"ok": True, **stats.to_rpc_fields()}
                return resp, b""

            if cmd == RpcCommand.INPLACE_INIT:
                sid = int(req["shard_id"])
                try:
                    init_op = InplaceInitOp(req["op"])
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"Unknown INPLACE_INIT op: {req.get('op')}") from exc
                t, stats = self.store.ensure_in_vram(sid, protect={sid})
                view = req.get("view")
                if view is not None:
                    if not t.is_contiguous():
                        t = t.contiguous()
                        stats = stats + self._store_shard_locked(
                            sid, t, src_sid=sid, protect={sid}, force_tier1=self._is_host_tier_locked(sid)
                        )
                    t = self._materialize_view(t, view)
                if init_op == InplaceInitOp.ZERO:
                    t.zero_()
                elif init_op == InplaceInitOp.FILL:
                    t.fill_(req["value"])
                elif init_op == InplaceInitOp.NORMAL:
                    t.normal_(mean=float(req.get("mean", 0.0)), std=float(req.get("std", 1.0)))
                elif init_op == InplaceInitOp.UNIFORM:
                    t.uniform_(float(req.get("a", 0.0)), float(req.get("b", 1.0)))
                else:
                    raise ValueError(f"Unknown INPLACE_INIT op: {init_op}")
                resp = {"ok": True, **stats.to_rpc_fields()}
                return resp, b""

            if cmd == RpcCommand.UNARY:
                in_id = int(req["in_id"])
                out_id = int(req["out_id"])
                try:
                    unary_op = UnaryOp(req["op"])
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"Unknown UNARY op: {req.get('op')}") from exc
                in_view = req.get("in_view")
                out_view = req.get("out_view")
                inplace = bool(req.get("inplace", False))
                op_protect = {in_id} | ({out_id} if out_view is not None else set())
                x, base_x, stats = self._promote_with_view_locked(in_id, in_view, op_protect)
                if inplace and in_view is not None and not base_x.is_contiguous():
                    raise ValueError("In-place UNARY on a view requires contiguous base shard storage")
                in_tier1 = self._is_host_tier_locked(in_id)
                out_elem_sz = torch.empty((), dtype=name_to_dtype(req["dtype"])).element_size() if unary_op == UnaryOp.CAST else x.element_size()
                est_out_bytes = 0 if ((inplace and out_id == in_id) or out_view is not None) else int(x.numel() * out_elem_sz)

                if in_tier1 or (not inplace and out_view is None and self.store.host_tier_enabled and not self.store.fits_in_tier0(est_out_bytes)):
                    base_cpu = base_x if base_x.device.type == Backend.CPU else base_x.detach().to(Backend.CPU)
                    x_cpu = self._materialize_view(base_cpu, in_view)
                    out = self._exec_unary_op(unary_op, x_cpu, req, cpu_target=True)
                    keep_tier1 = self.store.host_tier_enabled and (
                        (in_tier1 and inplace and out_id == in_id)
                        or (out_view is not None and self._is_host_tier_locked(out_id))
                        or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                    )
                    store_t = base_cpu if (inplace and in_view is not None and out_id == in_id) else out
                    if out_view is None and not keep_tier1 and store_t.device.type == Backend.CPU:
                        target_dev = self._target_device(out.dtype)
                        if target_dev.type != Backend.CPU:
                            store_t = store_t.to(device=target_dev)
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=in_id,
                        protect=op_protect,
                        stats=stats,
                        store_tensor=store_t,
                        force_tier1=keep_tier1,
                        count_direct_tier1=keep_tier1 and not (inplace and out_id == in_id) and out_view is None,
                    )

                if est_out_bytes > 0:
                    stats = stats + self.store.evict_for_budget(est_out_bytes, protect={in_id, out_id})

                def _run_unary_gpu() -> tuple[torch.Tensor, torch.Tensor]:
                    cur_base = self.store[in_id]
                    cur_x = self._materialize_view(cur_base, in_view)
                    return self._exec_unary_op(unary_op, cur_x, req, cpu_target=False), cur_base

                try:
                    (out, cur_base), oom_stats = self._run_with_oom_retry_locked(
                        _run_unary_gpu,
                        protect={in_id, out_id},
                    )
                    stats = stats + oom_stats
                    store_t = cur_base if (inplace and in_view is not None and out_id == in_id) else out
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=in_id,
                        protect=op_protect,
                        stats=stats,
                        store_tensor=store_t,
                    )
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        base_cpu = self.store[in_id].detach().to(Backend.CPU)
                        x_cpu = self._materialize_view(base_cpu, in_view)
                        out = self._exec_unary_op(unary_op, x_cpu, req, cpu_target=True)
                        store_t = base_cpu if (inplace and in_view is not None and out_id == in_id) else out
                        return self._write_result_to_out_locked(
                            out_id,
                            out,
                            req,
                            out_view=out_view,
                            src_sid=in_id,
                            protect=op_protect,
                            stats=stats,
                            store_tensor=store_t,
                            force_tier1=True,
                            count_direct_tier1=not (inplace and out_id == in_id) and out_view is None,
                        )
                    raise

            if cmd == RpcCommand.BINARY:
                a_id = req.get("a_id")
                b_id = req.get("b_id")
                out_id = int(req["out_id"])
                try:
                    bin_op = BinaryOp(req["op"])
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"Unknown BINARY op: {req.get('op')}") from exc
                inplace = bool(req.get("inplace", False))
                a_view = req.get("a_view")
                b_view = req.get("b_view")
                out_view = req.get("out_view")
                protect = ({int(a_id)} if a_id is not None else set()) | ({int(b_id)} if b_id is not None else set())
                op_protect = protect | ({out_id} if out_view is not None else set())
                stats = self._ensure_many_locked(sorted(protect), op_protect)
                any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

                a_base: torch.Tensor | None = None
                a_mat: torch.Tensor | None = None
                if a_id is not None:
                    a_base = self.shards[int(a_id)]
                    if inplace and a_view is not None and not a_base.is_contiguous():
                        raise ValueError("In-place BINARY on a view requires contiguous base shard storage")
                    a_mat = self._materialize_view(a_base, a_view)
                b_mat: torch.Tensor | None = None
                if b_id is not None:
                    b_mat = self._materialize_view(self.shards[int(b_id)], b_view)

                if a_id is not None:
                    src_sid = int(a_id)
                else:
                    assert b_id is not None
                    src_sid = int(b_id)
                ref_tensor = max(
                    (m for m in (a_mat, b_mat) if m is not None),
                    key=lambda m: m.numel(),
                )
                est_out_bytes = 0 if ((inplace and a_id is not None and out_id == int(a_id)) or out_view is not None) else self._nbytes(ref_tensor)
                est_need = est_out_bytes + (len(payload) if (a_id is None or b_id is None) else 0)

                if any_tier1 or (not inplace and out_view is None and (self.store.host_tier_enabled or self.store.tier2_enabled) and not self.store.fits_in_tier0(est_out_bytes)):
                    a_cpu_base = (
                        a_base if a_base.device.type == Backend.CPU else a_base.detach().to(Backend.CPU)
                    ) if a_base is not None else None
                    a_cpu = (
                        self._materialize_view(a_cpu_base, a_view)
                        if a_cpu_base is not None
                        else unpack_tensor(payload, req["a_shape"], req["a_dtype"])
                    )
                    if b_id is not None:
                        b_base_cur = self.shards[int(b_id)]
                        b_cpu_base = b_base_cur if b_base_cur.device.type == Backend.CPU else b_base_cur.detach().to(Backend.CPU)
                        b_cpu = self._materialize_view(b_cpu_base, b_view)
                    else:
                        b_cpu = unpack_tensor(payload, req["b_shape"], req["b_dtype"])
                    out = self._exec_binary_op(bin_op, a_cpu, b_cpu, req)
                    keep_tier1 = (self.store.host_tier_enabled or self.store.tier2_enabled) and (
                        (a_id is not None and (self._is_host_tier_locked(int(a_id))) and inplace and out_id == int(a_id))
                        or (out_view is not None and self._is_host_tier_locked(out_id))
                        or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                    )
                    store_t = (
                        a_cpu_base
                        if (inplace and a_view is not None and a_id is not None and out_id == int(a_id) and a_cpu_base is not None)
                        else out
                    )
                    if out_view is None and not keep_tier1 and store_t.device.type == Backend.CPU:
                        target_dev = self._target_device(out.dtype)
                        if target_dev.type != Backend.CPU:
                            store_t = store_t.to(device=target_dev)
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=src_sid,
                        protect=op_protect,
                        stats=stats,
                        store_tensor=store_t,
                        force_tier1=keep_tier1,
                        count_direct_tier1=keep_tier1 and not (inplace and a_id is not None and out_id == int(a_id)) and out_view is None,
                    )

                if est_need > 0:
                    stats = stats + self.store.evict_for_budget(est_need, protect=op_protect | {out_id})

                def _run_binary_gpu() -> tuple[torch.Tensor, torch.Tensor | None]:
                    cur_a_base: torch.Tensor | None = None
                    if a_id is not None:
                        cur_a_base = self.shards[int(a_id)]
                        cur_a = self._materialize_view(cur_a_base, a_view)
                    else:
                        cur_a = None
                    if b_id is not None:
                        cur_b = self._materialize_view(self.shards[int(b_id)], b_view)
                    else:
                        cur_b = None
                    if self.backend == Backend.MPS:
                        # Some MPS integer kernels ignore the storage offset of a 0-D operand.
                        if cur_a is not None and cur_a.ndim == 0 and not inplace:
                            cur_a = cur_a.clone()
                        if cur_b is not None and cur_b.ndim == 0:
                            cur_b = cur_b.clone()
                    if cur_a is None:
                        assert cur_b is not None
                        cur_a = unpack_tensor(payload, req["a_shape"], req["a_dtype"]).to(device=cur_b.device)
                    elif cur_b is None:
                        cur_b = unpack_tensor(payload, req["b_shape"], req["b_dtype"]).to(device=cur_a.device)
                    if cur_a.device != cur_b.device:
                        if bin_op == BinaryOp.MASKED_FILL_SCALAR:
                            cur_b = cur_b.to(cur_a.device)
                        else:
                            target_dev = self._target_device(torch.result_type(cur_a, cur_b))
                            if cur_a.device != target_dev:
                                cur_a = cur_a.to(target_dev)
                            if cur_b.device != target_dev:
                                cur_b = cur_b.to(target_dev)
                    return self._exec_binary_op(bin_op, cur_a, cur_b, req), cur_a_base

                try:
                    (out, cur_a_base), oom_stats = self._run_with_oom_retry_locked(
                        _run_binary_gpu,
                        protect=op_protect | {out_id},
                    )
                    stats = stats + oom_stats
                    store_t = (
                        cur_a_base
                        if (inplace and a_view is not None and a_id is not None and out_id == int(a_id) and cur_a_base is not None)
                        else out
                    )
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=src_sid,
                        protect=op_protect,
                        stats=stats,
                        store_tensor=store_t,
                    )
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        a_cpu_base = (
                            self.shards[int(a_id)].detach().to(Backend.CPU) if a_id is not None else None
                        )
                        a_cpu = (
                            self._materialize_view(a_cpu_base, a_view)
                            if a_cpu_base is not None
                            else unpack_tensor(payload, req["a_shape"], req["a_dtype"])
                        )
                        if b_id is not None:
                            b_cpu = self._materialize_view(self.shards[int(b_id)].detach().to(Backend.CPU), b_view)
                        else:
                            b_cpu = unpack_tensor(payload, req["b_shape"], req["b_dtype"])
                        out = self._exec_binary_op(bin_op, a_cpu, b_cpu, req)
                        store_t = (
                            a_cpu_base
                            if (inplace and a_view is not None and a_id is not None and out_id == int(a_id) and a_cpu_base is not None)
                            else out
                        )
                        return self._write_result_to_out_locked(
                            out_id,
                            out,
                            req,
                            out_view=out_view,
                            src_sid=src_sid,
                            protect=op_protect,
                            stats=stats,
                            store_tensor=store_t,
                            force_tier1=True,
                            count_direct_tier1=not (inplace and a_id is not None and out_id == int(a_id)) and out_view is None,
                        )
                    raise

            if cmd == RpcCommand.TERNARY:
                a_id = req.get("a_id")
                b_id = req.get("b_id")
                c_id = req.get("c_id")
                out_id = int(req["out_id"])
                try:
                    ternary_op = TernaryOp(req["op"])
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"Unknown TERNARY op: {req.get('op')}") from exc
                inplace = bool(req.get("inplace", False))
                a_view = req.get("a_view")
                out_view = req.get("out_view")
                protect = {int(s) for s in (a_id, b_id, c_id) if s is not None}
                op_protect = protect | ({out_id} if out_view is not None else set())
                stats = self._ensure_many_locked(sorted(protect), op_protect)
                sent = [name_to_dtype(req[key]) for key in ("a_dtype", "b_dtype", "c_dtype") if req.get(key)]
                types = [self.shards[sid].dtype for sid in protect] + sent
                # A type that MPS does not have, such as float64, moves the operation to the CPU of the worker.
                any_host = any(self._is_host_tier_locked(sid) for sid in protect) or any(
                    self._target_device(dtype).type != self.device.type for dtype in types
                )

                def _exec_ternary(*, cpu_only: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
                    comp_dev = torch.device(Backend.CPU) if cpu_only else self.shards[next(iter(protect))].device
                    a_base_cur: torch.Tensor | None = None
                    offset = 0
                    if a_id is not None:
                        a_base_cur = self.shards[int(a_id)]
                        if cpu_only and a_base_cur.device.type != Backend.CPU:
                            a_base_cur = a_base_cur.detach().to(Backend.CPU)
                        if inplace and a_view is not None and not a_base_cur.is_contiguous():
                            raise ValueError("In-place TERNARY on a view requires contiguous base shard storage")
                        a_t = self._materialize_view(a_base_cur, a_view)
                        if not cpu_only and a_t.device != comp_dev:
                            a_t = a_t.to(device=comp_dev)
                    else:
                        a_loaded, offset = self._unpack_payload_part(
                            payload, offset, int(req["a_nbytes"]), req["a_shape"], req["a_dtype"], comp_dev
                        )
                        assert a_loaded is not None
                        a_t = a_loaded

                    b_t, offset = self._load_tensor_or_payload_locked(
                        int(b_id) if b_id is not None else None,
                        req.get("b_view"),
                        payload,
                        offset,
                        int(req.get("b_nbytes", 0)),
                        req.get("b_shape"),
                        req.get("b_dtype"),
                        target_dev=a_t.device,
                        cpu_only=cpu_only,
                    )
                    c_t, _ = self._load_tensor_or_payload_locked(
                        int(c_id) if c_id is not None else None,
                        req.get("c_view"),
                        payload,
                        offset,
                        int(req.get("c_nbytes", 0)),
                        req.get("c_shape"),
                        req.get("c_dtype"),
                        target_dev=a_t.device,
                        cpu_only=cpu_only,
                    )
                    assert b_t is not None and c_t is not None
                    if ternary_op == TernaryOp.ADDCMUL:
                        val = req.get("value", 1)
                        res = a_t.addcmul_(b_t, c_t, value=val) if inplace else torch.addcmul(a_t, b_t, c_t, value=val)
                    elif ternary_op == TernaryOp.ADDCDIV:
                        val = req.get("value", 1)
                        res = a_t.addcdiv_(b_t, c_t, value=val) if inplace else torch.addcdiv(a_t, b_t, c_t, value=val)
                    elif ternary_op == TernaryOp.WHERE:
                        res = torch.where(a_t, b_t, c_t)
                    else:
                        raise ValueError(f"Unknown TERNARY op: {ternary_op}")
                    return res, a_base_cur

                ref_sid = next(iter(protect))
                src_sid = int(a_id) if a_id is not None else ref_sid
                ref_t = self.shards[ref_sid]
                est_out_bytes = (
                    0
                    if ((inplace and a_id is not None and out_id == int(a_id)) or out_view is not None)
                    else self._nbytes(ref_t)
                )
                if any_host or (
                    not inplace
                    and out_view is None
                    and self.store.host_tier_enabled
                    and not self.store.fits_in_tier0(est_out_bytes)
                ):
                    out, a_base = _exec_ternary(cpu_only=True)
                    keep_host = self.store.host_tier_enabled and (
                        (a_id is not None and self._is_host_tier_locked(int(a_id)) and inplace and out_id == int(a_id))
                        or (out_view is not None and self._is_host_tier_locked(out_id))
                        or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                    )
                    store_t = (
                        a_base
                        if (inplace and a_view is not None and a_id is not None and out_id == int(a_id) and a_base is not None)
                        else out
                    )
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=src_sid,
                        protect=op_protect,
                        stats=stats,
                        store_tensor=store_t,
                        force_tier1=keep_host,
                        count_direct_tier1=keep_host and not (inplace and a_id is not None and out_id == int(a_id)) and out_view is None,
                    )

                if est_out_bytes > 0:
                    stats = stats + self.store.evict_for_budget(est_out_bytes, protect=op_protect | {out_id})
                try:
                    (out, a_base), oom_stats = self._run_with_oom_retry_locked(
                        lambda: _exec_ternary(cpu_only=False),
                        protect=op_protect | {out_id},
                    )
                    stats = stats + oom_stats
                    store_t = (
                        a_base
                        if (inplace and a_view is not None and a_id is not None and out_id == int(a_id) and a_base is not None)
                        else out
                    )
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=src_sid,
                        protect=op_protect,
                        stats=stats,
                        store_tensor=store_t,
                    )
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        out, a_base = _exec_ternary(cpu_only=True)
                        store_t = (
                            a_base
                            if (inplace and a_view is not None and a_id is not None and out_id == int(a_id) and a_base is not None)
                            else out
                        )
                        return self._write_result_to_out_locked(
                            out_id,
                            out,
                            req,
                            out_view=out_view,
                            src_sid=src_sid,
                            protect=op_protect,
                            stats=stats,
                            store_tensor=store_t,
                            force_tier1=True,
                            count_direct_tier1=not (inplace and a_id is not None and out_id == int(a_id)) and out_view is None,
                        )
                    raise

            if cmd == RpcCommand.REDUCE:
                in_id = int(req["in_id"])
                in_view = req.get("in_view")
                with_values = bool(req.get("with_values", False))
                _, _, stats = self._promote_with_view_locked(in_id, in_view, {in_id})
                if with_values:
                    try:
                        reduce_op = ReduceOp(req["op"])
                    except (KeyError, ValueError) as exc:
                        raise ValueError(f"Unknown REDUCE op: {req.get('op')}") from exc
                    if reduce_op not in (ReduceOp.ARGMAX, ReduceOp.ARGMIN):
                        raise ValueError(f"with_values=True only supported for ARGMAX/ARGMIN, got {reduce_op}")
                    dim = req.get("dim")

                    def _run_arg_with_vals(cur_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                        if dim is None:
                            flat = cur_x.reshape(-1)
                            idx = torch.argmax(flat) if reduce_op == ReduceOp.ARGMAX else torch.argmin(flat)
                            return flat[idx], idx
                        dim_int = int(dim[0]) if isinstance(dim, list) else int(dim)
                        if reduce_op == ReduceOp.ARGMAX:
                            return torch.max(cur_x, dim=dim_int, keepdim=True)
                        return torch.min(cur_x, dim=dim_int, keepdim=True)

                    try:
                        (vals, idxs), oom_stats = self._run_with_oom_retry_locked(
                            lambda: _run_arg_with_vals(self._materialize_view(self.store[in_id], in_view)),
                            protect={in_id},
                        )
                        stats = stats + oom_stats
                    except Exception as exc:
                        if self.store.host_tier_enabled and _is_oom_error(exc):
                            x_cpu = self._materialize_view(self.store[in_id].detach().to(Backend.CPU), in_view)
                            vals, idxs = _run_arg_with_vals(x_cpu)
                        else:
                            raise
                    if vals.device.type in (Backend.CUDA, Backend.MPS) or idxs.device.type in (Backend.CUDA, Backend.MPS):
                        self._sync_device()
                    val_raw = pack_tensor(vals)
                    idx_raw = pack_tensor(idxs)
                    resp = {
                        "ok": True,
                        "val_shape": list(vals.shape),
                        "val_dtype": dtype_to_name(vals.dtype),
                        "val_nbytes": len(val_raw),
                        "idx_shape": list(idxs.shape),
                        "idx_dtype": dtype_to_name(idxs.dtype),
                        "idx_nbytes": len(idx_raw),
                        **stats.to_rpc_fields(),
                    }
                    return resp, val_raw + idx_raw

                try:
                    out, oom_stats = self._run_with_oom_retry_locked(
                        lambda: self._run_reduce_op(self._materialize_view(self.store[in_id], in_view), req),
                        protect={in_id},
                    )
                    stats = stats + oom_stats
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        x_cpu = self._materialize_view(self.store[in_id].detach().to(Backend.CPU), in_view)
                        out = self._run_reduce_op(x_cpu, req)
                    else:
                        raise
                if out.device.type in (Backend.CUDA, Backend.MPS):
                    self._sync_device()
                resp = {
                    "ok": True,
                    "shape": list(out.shape),
                    "dtype": dtype_to_name(out.dtype),
                    **stats.to_rpc_fields(),
                }
                return resp, pack_tensor(out)

            if cmd == RpcCommand.REDUCE_TO_SHARD:
                in_id = int(req["in_id"])
                out_id = int(req["out_id"])
                in_view = req.get("in_view")
                out_view = req.get("out_view")
                op_protect = {in_id} | ({out_id} if out_view is not None else set())
                x, _, stats = self._promote_with_view_locked(in_id, in_view, op_protect)
                out = self._run_reduce_op(x, req)
                return self._write_result_to_out_locked(
                    out_id,
                    out,
                    req,
                    out_view=out_view,
                    src_sid=in_id,
                    protect=op_protect,
                    stats=stats,
                )

            if cmd == RpcCommand.MM:
                a_id = int(req["a_id"])
                b_id = req.get("b_id")
                bias_id = req.get("bias_id")
                out_id = int(req["out_id"])
                try:
                    mm_op = MatmulOp(req.get("op", MatmulOp.MM))
                except ValueError as exc:
                    raise ValueError(f"Unknown MM op: {req.get('op')}") from exc
                a_view = req.get("a_view")
                b_view = req.get("b_view")
                bias_view = req.get("bias_view")
                out_view = req.get("out_view")
                protect = (
                    {a_id}
                    | ({int(b_id)} if b_id is not None else set())
                    | ({int(bias_id)} if bias_id is not None else set())
                )
                op_protect = protect | ({out_id} if out_view is not None else set())
                stats = self._ensure_many_locked(sorted(protect), op_protect)
                any_tier1 = any(self._is_host_tier_locked(sid) for sid in protect)

                a_mat = self._materialize_view(self.shards[a_id], a_view)
                b_nbytes = int(req.get("b_nbytes", 0))
                if b_id is not None:
                    b_mat = self._materialize_view(self.shards[int(b_id)], b_view)
                    b_cols = int(b_mat.shape[1]) if b_mat.ndim >= 2 else 1
                else:
                    b_shape = req["b_shape"]
                    b_cols = int(b_shape[1]) if len(b_shape) >= 2 else 1
                est_out_bytes = 0 if out_view is not None else int(a_mat.shape[0]) * b_cols * a_mat.element_size()
                est_need = est_out_bytes + (len(payload) if b_id is None else 0)

                def _resolve_bias(target_dev: torch.device, target_dtype: torch.dtype) -> torch.Tensor:
                    if bias_id is not None:
                        raw_bias = self.shards[int(bias_id)]
                        bias_t = self._materialize_view(
                            raw_bias if raw_bias.device.type == target_dev.type else raw_bias.detach().to(target_dev),
                            bias_view,
                        )
                        if bias_t.device != target_dev or bias_t.dtype != target_dtype:
                            bias_t = bias_t.to(device=target_dev, dtype=target_dtype)
                        return bias_t
                    bias_raw = payload[b_nbytes:]
                    return unpack_tensor(bias_raw, req["bias_shape"], req["bias_dtype"]).to(device=target_dev)

                def _run_mm_on(a_cur: torch.Tensor, b_cur: torch.Tensor, target_dev: torch.device) -> torch.Tensor:
                    if mm_op == MatmulOp.MM:
                        return matrix_product(a_cur, b_cur)
                    if mm_op == MatmulOp.ADDMM:
                        bias = _resolve_bias(target_dev, a_cur.dtype)
                        beta = req.get("beta", 1)
                        alpha = req.get("alpha", 1)
                        return matrix_product(a_cur, b_cur, bias, beta=beta, alpha=alpha)
                    raise ValueError(f"Unknown MM op: {mm_op}")

                if any_tier1 or (out_view is None and self.store.host_tier_enabled and not self.store.fits_in_tier0(est_out_bytes)):
                    a_cpu = self._materialize_view(
                        self.shards[a_id] if self.shards[a_id].device.type == Backend.CPU else self.shards[a_id].detach().to(Backend.CPU),
                        a_view,
                    )
                    if b_id is not None:
                        b_raw_t = self.shards[int(b_id)]
                        b_cpu = self._materialize_view(
                            b_raw_t if b_raw_t.device.type == Backend.CPU else b_raw_t.detach().to(Backend.CPU),
                            b_view,
                        )
                    else:
                        b_cpu = unpack_tensor(payload[:b_nbytes], req["b_shape"], req["b_dtype"])
                    out = _run_mm_on(a_cpu, b_cpu, torch.device(Backend.CPU))
                    keep_tier1 = self.store.host_tier_enabled and (
                        (out_view is not None and self._is_host_tier_locked(out_id))
                        or (out_view is None and not self.store.fits_in_tier0(self._nbytes(out)))
                    )
                    if out_view is None and not keep_tier1:
                        out = out.to(device=self._target_device(out.dtype))
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=a_id,
                        protect=op_protect,
                        stats=stats,
                        force_tier1=keep_tier1,
                        count_direct_tier1=keep_tier1 and out_view is None,
                    )

                if est_need > 0:
                    stats = stats + self.store.evict_for_budget(est_need, protect=op_protect | {out_id})

                def _run_mm_gpu() -> torch.Tensor:
                    cur_a = self._materialize_view(self.shards[a_id], a_view)
                    if b_id is not None:
                        cur_b = self._materialize_view(self.shards[int(b_id)], b_view)
                        if cur_b.device != cur_a.device:
                            cur_b = cur_b.to(cur_a.device)
                    else:
                        cur_b = unpack_tensor(payload[:b_nbytes], req["b_shape"], req["b_dtype"]).to(device=cur_a.device)
                    return _run_mm_on(cur_a, cur_b, cur_a.device)

                try:
                    out, oom_stats = self._run_with_oom_retry_locked(
                        _run_mm_gpu,
                        protect=op_protect | {out_id},
                    )
                    stats = stats + oom_stats
                    return self._write_result_to_out_locked(
                        out_id,
                        out,
                        req,
                        out_view=out_view,
                        src_sid=a_id,
                        protect=op_protect,
                        stats=stats,
                    )
                except Exception as exc:
                    if self.store.host_tier_enabled and _is_oom_error(exc):
                        a_cpu = self._materialize_view(self.shards[a_id].detach().to(Backend.CPU), a_view)
                        if b_id is not None:
                            b_cpu = self._materialize_view(self.shards[int(b_id)].detach().to(Backend.CPU), b_view)
                        else:
                            b_cpu = unpack_tensor(payload[:b_nbytes], req["b_shape"], req["b_dtype"])
                        out = _run_mm_on(a_cpu, b_cpu, torch.device(Backend.CPU))
                        return self._write_result_to_out_locked(
                            out_id,
                            out,
                            req,
                            out_view=out_view,
                            src_sid=a_id,
                            protect=op_protect,
                            stats=stats,
                            force_tier1=True,
                            count_direct_tier1=out_view is None,
                        )
                    raise

            llm_resp = (
                self._handle_shape_index_cmd_locked(cmd, req, payload)
                or self._handle_norm_softmax_cmd_locked(cmd, req, payload)
                or self._handle_attention_loss_opt_cmd_locked(cmd, req, payload)
                or self._handle_conv_fp8_cmd_locked(cmd, req, payload)
                or self._handle_qwen4_moe_ops_cmd_locked(cmd, req, payload)
                or self._handle_aten_cmd_locked(cmd, req, payload)
            )
            if llm_resp is not None:
                return llm_resp

            if cmd == RpcCommand.SYNC:
                self._sync_device()
                if req.get("reset_peak"):
                    return {"ok": True, **self._restart_memory_peaks()}, b""
                return {"ok": True}, b""

            raise ValueError(f"Unknown RPC command: {cmd}")



def _encode_response_for_peer(
    worker: DensorWorker,
    req: dict[str, Any],
    resp: dict[str, Any],
    resp_payload: Any,
) -> tuple[dict[str, Any], Any]:
    """Encode a response payload when the peer advertised compatible wire extensions.

    Args:
        worker: Sending worker carrying configured wire modes.
        req: Incoming request header containing optional ``accept_wire`` hints.
        resp: Response header dictionary.
        resp_payload: Response payload bytes or native payload.

    Returns:
        Tuple of ``(response_header, response_payload)``.
    """
    accept = req.get("accept_wire")
    if not isinstance(accept, dict) or not resp_payload:
        return resp, resp_payload
    compression = (
        worker.wire_compress
        if accept.get("compress") == worker.wire_compress.value and worker.wire_compress != WireCompression.OFF
        else WireCompression.OFF
    )
    wire_dtype = (
        worker.wire_dtype
        if accept.get("dtype") == worker.wire_dtype.value and worker.wire_dtype != WireDtype.OFF
        else WireDtype.OFF
    )
    if compression == WireCompression.OFF and wire_dtype == WireDtype.OFF:
        return resp, resp_payload
    return transport.encode_frame_payload(
        resp,
        resp_payload,
        compression=compression,
        wire_dtype=wire_dtype,
        min_bytes=worker.wire_compress_min_bytes,
    )


def _serve_client(conn: socket.socket, worker: DensorWorker) -> None:
    """Serve framed RPC requests for a single accepted TCP client connection.

    Args:
        conn: Accepted client TCP socket.
        worker: Target :class:`DensorWorker` instance handling requests.
    """
    if not worker.add_client(conn):
        conn.close()
        return
    conn_id = next(_CONN_COUNTER)
    worker._conn_tls.conn_id = conn_id
    peer_connection = False
    try:
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        if hasattr(socket, "SO_NOSIGPIPE"):
            try:
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_NOSIGPIPE, 1)
            except OSError:
                pass
        enable_tcp_keepalive(conn)
        frame_idx = 0
        authenticated = worker.auth_token is None
        poll_seconds = _replay_poll_seconds() if hasattr(select, "poll") else 0.0
        poll_next = False
        while not worker._stop_event.is_set():
            if poll_next:
                _poll_until_readable(conn, poll_seconds)
            try:
                req, payload = recv_raw_frame(conn)
            except (EOFError, ConnectionResetError, BrokenPipeError, OSError):
                break
            except Exception as exc:
                logger.warning("Closing worker connection %s due to framing error: %s", conn_id, exc)
                break
            if not isinstance(req, dict):
                logger.warning("Closing worker connection %s due to non-dict frame header", conn_id)
                break
            if req.get("cmd") == PeerFrameKind.HELLO.value:
                if frame_idx != 0:
                    try:
                        send_frame(
                            conn,
                            {
                                "cmd": PeerFrameKind.HELLO_ACK.value,
                                "ok": False,
                                "error": "PEER_HELLO is only accepted on frame 0",
                            },
                            b"",
                        )
                    except OSError:
                        pass
                    break
                peer_connection = True
                try:
                    worker.peer_table.serve_inbound(conn, req)
                except (EOFError, OSError, ValueError):
                    pass
                break
            frame_idx += 1
            seq = req.get("seq")
            poll_next = poll_seconds > 0 and req.get("cmd") == RpcCommand.REPLAY_RUN.value
            if req.get("cmd") == RpcCommand.AUTH.value:
                if worker.auth_token is not None and not worker._verify_auth_token(req.get("token")):
                    logger.warning("Closing worker connection %s: invalid AUTH token", conn_id)
                    err_resp: dict[str, Any] = {
                        "ok": False,
                        "error": "PermissionError: Authentication failed: invalid auth token",
                    }
                    if seq is not None:
                        err_resp["seq"] = seq
                    try:
                        send_frame(conn, err_resp, b"")
                    except OSError:
                        pass
                    break
                authenticated = True
                auth_resp: dict[str, Any] = {
                    "ok": True,
                    "authenticated": worker.auth_token is not None,
                    "auth_required": worker.auth_token is not None,
                }
                if seq is not None:
                    auth_resp["seq"] = seq
                try:
                    send_frame(conn, auth_resp, b"")
                except (EOFError, ConnectionResetError, BrokenPipeError, OSError):
                    break
                continue
            if not authenticated:
                logger.warning(
                    "Closing unauthenticated worker connection %s on command %s",
                    conn_id,
                    req.get("cmd"),
                )
                unauth_resp: dict[str, Any] = {
                    "ok": False,
                    "error": "PermissionError: Authentication required: send AUTH with valid token first",
                }
                if seq is not None:
                    unauth_resp["seq"] = seq
                try:
                    send_frame(conn, unauth_resp, b"")
                except OSError:
                    pass
                break
            try:
                if "wire" in req:
                    req, payload = transport.decode_frame_payload(req, payload)
                resp, resp_payload = worker.handle(req, payload)
                payload = b""
                resp, resp_payload = _encode_response_for_peer(worker, req, resp, resp_payload)
            except Exception as exc:
                payload = b""
                resp = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
                resp_payload = b""
            if seq is not None and "seq" not in resp:
                resp["seq"] = seq
            try:
                send_frame(conn, resp, resp_payload)
                resp_payload = b""
            except (EOFError, ConnectionResetError, BrokenPipeError, OSError):
                break
            except Exception as exc:
                logger.warning("Closing worker connection %s due to send error: %s", conn_id, exc)
                break
    except (EOFError, ConnectionResetError, BrokenPipeError, OSError):
        pass
    finally:
        if not peer_connection:
            try:
                worker.on_connection_closed(conn_id)
            except Exception:
                pass
        worker._conn_tls.conn_id = None
        worker.remove_client(conn)

