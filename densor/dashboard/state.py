"""Thread-safe coordinator state powering the Densor debug dashboard."""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch

from ..client import WorkerClient, WorkerError
from ..enums import (
    Backend,
    MemoryTier,
    NodeEventKind,
    OpPath,
    ProbeAction,
    RpcCommand,
    SessionStatus,
    ShardSource,
    ShardTierSummary,
    TelemetrySource,
    TierFilter,
    TopologyEdgeKind,
    TopologyLayout,
    TopologyNodeKind,
    TransportKind,
    WorkerStatus,
)
from ..runtime import RUNTIME, DensorRuntime, discover_endpoints
from ..smi import ClusterPoller, collect_snapshot

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _is_loopback(host: str) -> bool:
    """Return whether ``host`` is a local loopback address.

    Args:
        host: Hostname or IP string.

    Returns:
        ``True`` if ``host`` is ``127.0.0.1``, ``localhost``, or ``::1``.
    """
    return host.strip().lower() in _LOOPBACK_HOSTS


def _telemetry_source(backend: Backend | str, status: WorkerStatus | str) -> TelemetrySource:
    """Return a display label describing the telemetry source for a worker.

    Args:
        backend: Worker device backend (``"cuda"``, ``"mps"``, ``"cpu"``).
        status: Worker connection status (``"online"``, ``"offline"``, etc.).

    Returns:
        Telemetry source enum value.
    """
    if status == WorkerStatus.OFFLINE:
        return TelemetrySource.OFFLINE
    if status == WorkerStatus.DEGRADED:
        return TelemetrySource.DEGRADED
    b = str(backend).lower()
    if b == Backend.CUDA:
        return TelemetrySource.NVIDIA_SMI
    if b == Backend.MPS:
        return TelemetrySource.IOREG_MPS
    return TelemetrySource.CPU


class DashboardState:
    """Thread-safe coordinator state powering the dashboard Web UI, JSON API, and SSE stream."""

    def __init__(
        self,
        *,
        runtime: DensorRuntime | None = None,
        endpoints: list[dict[str, Any]] | None = None,
        state_file: str | Path | None = None,
        timeout: float = 2.0,
        enable_probe: bool = True,
    ) -> None:
        """Initialize dashboard state, endpoint discovery settings, and locks.

        Args:
            runtime: Optional :class:`DensorRuntime` instance (defaults to global ``RUNTIME``).
            endpoints: Optional explicit worker endpoint override list.
            state_file: Optional NVML cluster state JSON file path.
            timeout: Per-worker TCP polling timeout in seconds.
            enable_probe: Allow diagnostic ``POST /api/probe`` operations when ``True``.
        """
        self.runtime: DensorRuntime = runtime if runtime is not None else RUNTIME
        self.explicit_endpoints: list[dict[str, Any]] | None = endpoints
        self.state_file: Path | None = Path(state_file) if state_file is not None else None
        self.timeout: float = float(timeout)
        self.enable_probe: bool = bool(enable_probe)
        self.started_at: float = time.time()

        self._lock: threading.Lock = threading.Lock()
        self._shutdown_event: threading.Event = threading.Event()
        self._poller: ClusterPoller | None = None
        self._poller_key: str | None = None
        self._probe_tensors: list[torch.Tensor] = []
        self._last_worker_statuses: dict[str, WorkerStatus] = {}
        self._node_events: deque[dict[str, Any]] = deque(maxlen=50)
        self._node_event_seq: int = 0

    def request_shutdown(self) -> None:
        """Signal any active SSE generators to exit promptly."""
        self._shutdown_event.set()

    def is_closing(self) -> bool:
        """Return whether dashboard shutdown has been requested.

        Returns:
            ``True`` once :meth:`request_shutdown` or :meth:`close` has been called.
        """
        return self._shutdown_event.is_set()

    def _effective_endpoints(self) -> list[dict[str, Any]]:
        """Resolve the active list of worker endpoints to poll.

        Returns:
            List of ``{"name", "host", "port"}`` endpoint dictionaries.
        """
        if self.explicit_endpoints is not None:
            return list(self.explicit_endpoints)
        if self.runtime._endpoints:
            return list(self.runtime._endpoints)
        return discover_endpoints()

    def _get_poller(self) -> ClusterPoller | None:
        """Return or lazily rebuild a :class:`ClusterPoller` matching active endpoints.

        Returns:
            Active :class:`ClusterPoller`, or ``None`` when reading from ``state_file``.
        """
        if self.state_file is not None:
            return None
        endpoints = self._effective_endpoints()
        key = json.dumps(endpoints, sort_keys=True)
        with self._lock:
            if self._poller is None or self._poller_key != key:
                if self._poller is not None:
                    self._poller.close()
                self._poller = ClusterPoller(endpoints, timeout=self.timeout)
                self._poller_key = key
            return self._poller

    def close(self) -> None:
        """Release held probe tensors and close any cached worker pollers."""
        self._shutdown_event.set()
        with self._lock:
            self._probe_tensors.clear()
            if self._poller is not None:
                self._poller.close()
                self._poller = None
                self._poller_key = None

    def get_health(self, *, host: str = "127.0.0.1", port: int = 7700) -> dict[str, Any]:
        """Return dashboard health metadata and probe policy status.

        Args:
            host: Bound HTTP host address.
            port: Bound HTTP port number.

        Returns:
            Health payload dictionary matching :class:`HealthResponse`.
        """
        return {
            "ok": True,
            "framework": "fastapi",
            "host": host,
            "port": port,
            "enable_probe": self.enable_probe,
            "uptime_s": round(max(0.0, time.time() - self.started_at), 1),
            "session_id": self.runtime.session_id,
        }

    def get_cluster(self) -> dict[str, Any]:
        """Collect cluster telemetry merged with wire stats and topology graph.

        Returns:
            Cluster payload dictionary matching :class:`ClusterResponse`.
        """
        poller = self._get_poller()
        snapshot = collect_snapshot(
            poller=poller,
            state_file=self.state_file,
            include_local_probe=True,
        )

        rt_stats: dict[str, dict[str, Any]] = {}
        tx_total = 0
        rx_total = 0
        if self.runtime._cluster is not None:
            rt_stats = self.runtime._cluster.worker_stats_by_endpoint()
            tx_total, rx_total = self.runtime._cluster.wire_bytes_total()

        poller_stats: dict[str, dict[str, Any]] = {}
        if poller is not None:
            for client in poller.clients:
                poller_stats[f"{client.host}:{client.port}"] = client.wire_stats()

        rtts: list[float] = []
        for w in snapshot.get("workers", []):
            ep = str(w.get("endpoint") or "")
            rs = rt_stats.get(ep, {})
            ps = poller_stats.get(ep, {})

            rtt = w.get("rtt_ms")
            if rtt is None:
                rtt = rs.get("rtt_ms") if rs.get("rtt_ms") is not None else ps.get("rtt_ms")
            w["rtt_ms"] = rtt
            if isinstance(rtt, (int, float)) and w.get("status") in (WorkerStatus.ONLINE, WorkerStatus.LOCAL):
                rtts.append(float(rtt))

            bw = rs.get("bandwidth_mb_s")
            if bw is None:
                bw = ps.get("bandwidth_mb_s")
            w["bandwidth_mb_s"] = bw
            w["tx_bytes_total"] = int(rs.get("tx_bytes_total", 0)) + int(ps.get("tx_bytes_total", 0))
            w["rx_bytes_total"] = int(rs.get("rx_bytes_total", 0)) + int(ps.get("rx_bytes_total", 0))
            w["telemetry_source"] = _telemetry_source(str(w.get("backend") or ""), str(w.get("status") or ""))
            w_name = str(w.get("name") or ep or "worker")
            try:
                cur_status = WorkerStatus(str(w.get("status") or WorkerStatus.OFFLINE))
            except ValueError:
                cur_status = WorkerStatus.OFFLINE
            with self._lock:
                prev_status = self._last_worker_statuses.get(ep or w_name)
                self._last_worker_statuses[ep or w_name] = cur_status
                if prev_status is not None and prev_status != cur_status:
                    self._node_event_seq += 1
                    evt_kind = (
                        NodeEventKind.REJOINED
                        if cur_status == WorkerStatus.ONLINE
                        else NodeEventKind.DEGRADED
                    )
                    self._node_events.append(
                        {
                            "seq": self._node_event_seq,
                            "timestamp": time.time(),
                            "worker_name": w_name,
                            "endpoint": ep,
                            "kind": evt_kind,
                            "previous_status": prev_status,
                            "status": cur_status,
                            "reason": str(w.get("error") or ("reconnected" if evt_kind == NodeEventKind.REJOINED else "unreachable")),
                            "attempt": int(w.get("reconnect_attempts") or 0),
                            "next_retry_in_s": w.get("next_retry_in_s"),
                            "worker_instance_id": w.get("worker_instance_id"),
                        }
                    )

        unified = snapshot.setdefault("unified", {})
        unified["avg_rtt_ms"] = round(sum(rtts) / len(rtts), 2) if rtts else None
        unified["wire_bytes_total"] = tx_total + rx_total
        unified["tx_bytes_total"] = tx_total
        unified["rx_bytes_total"] = rx_total
        snapshot["topology"] = self.build_topology(snapshot.get("workers", []))
        merged_events: list[dict[str, Any]] = []
        if self.runtime._cluster is not None:
            merged_events.extend(self.runtime._cluster.recent_node_events(limit=20))
        with self._lock:
            merged_events.extend(reversed(self._node_events))
        merged_events.sort(key=lambda e: float(e.get("timestamp") or 0.0), reverse=True)
        snapshot["events"] = merged_events[:25]
        return snapshot

    def build_topology(self, workers: list[dict[str, Any]]) -> dict[str, Any]:
        """Build an extensible hub-and-spoke (Controller -> parallel Workers) topology graph.

        Args:
            workers: List of normalized worker telemetry dictionaries.

        Returns:
            Topology graph dictionary with ``layout``, ``nodes``, and ``edges``.
        """
        sess = self.runtime.session_info()
        ctrl_id = f"controller:{self.runtime.session_id}"
        ctrl_node = {
            "id": ctrl_id,
            "kind": TopologyNodeKind.CONTROLLER,
            "label": f"Controller ({self.runtime._hostname})",
            "subtitle": f"densor:0 · PID {os.getpid()}",
            "backend": Backend.CONTROLLER,
            "status": WorkerStatus.ONLINE,
            "endpoint": None,
            "metrics": {
                "session_id": self.runtime.session_id,
                "num_storages": sess.get("num_storages", 0),
                "allocated_bytes": sess.get("allocated_bytes", 0),
                "op_count": sess.get("op_count", 0),
            },
        }
        nodes: list[dict[str, Any]] = [ctrl_node]
        edges: list[dict[str, Any]] = []
        worker_ids_by_p2p_id: dict[int, str] = {}
        worker_online_by_p2p_id: dict[int, bool] = {}
        worker_hosts_by_p2p_id: dict[int, str] = {}
        peer_connected: dict[tuple[int, int], bool] = {}
        src_p2p_ids: list[int] = []

        for idx, w in enumerate(workers):
            w_name = str(w.get("name") or f"worker-{idx}")
            w_id = f"worker:{idx}:{w_name}"
            try:
                w_status = WorkerStatus(str(w.get("status") or WorkerStatus.OFFLINE))
            except ValueError:
                w_status = WorkerStatus.OFFLINE
            try:
                w_backend = Backend(str(w.get("backend") or Backend.UNKNOWN).lower())
            except ValueError:
                w_backend = Backend.UNKNOWN
            host = str(w.get("host") or "")
            endpoint = str(w.get("endpoint") or "")
            transport = TransportKind.LOOPBACK if (_is_loopback(host) or endpoint == "local") else TransportKind.TCP
            raw_p2p = w.get("p2p")
            p2p_info: dict[str, Any] = raw_p2p if isinstance(raw_p2p, dict) else {}
            raw_p2p_stats = p2p_info.get("stats")
            p2p_stats: dict[str, Any] = raw_p2p_stats if isinstance(raw_p2p_stats, dict) else {}
            raw_self_id = p2p_info.get("self_id")
            p2p_self_id = int(raw_self_id) if raw_self_id is not None and int(p2p_info.get("epoch") or 0) > 0 else idx
            src_p2p_ids.append(p2p_self_id)
            worker_ids_by_p2p_id[p2p_self_id] = w_id
            worker_online_by_p2p_id[p2p_self_id] = w_status not in (WorkerStatus.OFFLINE, WorkerStatus.DEGRADED)
            worker_hosts_by_p2p_id[p2p_self_id] = host
            raw_peers = p2p_info.get("peers")
            if isinstance(raw_peers, list):
                for peer in raw_peers:
                    if not isinstance(peer, dict):
                        continue
                    try:
                        pid = int(peer.get("id", -1))
                    except (TypeError, ValueError):
                        continue
                    if pid >= 0:
                        peer_connected[(p2p_self_id, pid)] = bool(peer.get("connected", False))

            nodes.append(
                {
                    "id": w_id,
                    "kind": TopologyNodeKind.WORKER,
                    "label": w_name,
                    "subtitle": str(w.get("device_name") or w.get("backend") or "Unknown"),
                    "backend": w_backend,
                    "status": w_status,
                    "endpoint": endpoint or None,
                    "metrics": {
                        "num_shards": int(w.get("num_shards") or 0),
                        "tier0_used_bytes": int(w.get("tier0_used_bytes") or 0),
                        "tier0_total_bytes": int(w.get("tier0_total_bytes") or 0),
                        "tier1_used_bytes": int(w.get("tier1_used_bytes") or 0),
                        "tier1_total_bytes": int(w.get("tier1_total_bytes") or 0),
                        "tier2_used_bytes": int(w.get("tier2_used_bytes") or 0),
                        "tier2_total_bytes": int(w.get("tier2_total_bytes") or 0),
                        "tier2_enabled": bool(w.get("tier2_enabled") or False),
                        "tier2_arenas": int(w.get("tier2_arenas") or 0),
                        "tier2_arena_bytes": int(w.get("tier2_arena_bytes") or 0),
                        "tier2_shards": int(w.get("tier2_shards") or 0),
                        "tier2_spills": int(w.get("tier2_spills") or 0),
                        "tier2_promotions": int(w.get("tier2_promotions") or 0),
                        "tier2_prefetches": int(w.get("tier2_prefetches") or 0),
                        "vram_budget_bytes": w.get("vram_budget_bytes"),
                        "ram_budget_bytes": w.get("ram_budget_bytes"),
                        "nvme_cache_dir": w.get("nvme_cache_dir"),
                        "nvme_budget_bytes": w.get("nvme_budget_bytes"),
                        "util_gpu": int(w.get("util_gpu") or 0),
                        "evictions": int(w.get("evictions") or 0),
                        "p2p_epoch": int(p2p_info.get("epoch") or 0),
                        "p2p_bytes_sent": int(p2p_stats.get("bytes_sent") or 0),
                        "p2p_bytes_received": int(p2p_stats.get("bytes_received") or 0),
                        "p2p_jobs_completed": int(p2p_stats.get("jobs_completed") or 0),
                        "p2p_jobs_failed": int(p2p_stats.get("jobs_failed") or 0),
                        "p2p_peers": len(p2p_info.get("peers") or []) if isinstance(p2p_info.get("peers"), list) else 0,
                        "auth_enabled": bool(w.get("auth_enabled") or False),
                    },
                }
            )
            edges.append(
                {
                    "id": f"ctrl->{w_id}",
                    "source": ctrl_id,
                    "target": w_id,
                    "kind": TopologyEdgeKind.CONTROL,
                    "bidirectional": True,
                    "status": (
                        WorkerStatus.DEGRADED
                        if w_status == WorkerStatus.DEGRADED
                        else (WorkerStatus.OFFLINE if w_status == WorkerStatus.OFFLINE else WorkerStatus.ONLINE)
                    ),
                    "rtt_ms": w.get("rtt_ms"),
                    "bandwidth_mb_s": w.get("bandwidth_mb_s"),
                    "transport": transport,
                }
            )

        p2p_edges_added = 0
        for idx, w in enumerate(workers):
            raw_p2p = w.get("p2p")
            if not isinstance(raw_p2p, dict):
                continue
            p2p_info: dict[str, Any] = raw_p2p
            raw_peers = p2p_info.get("peers")
            if not isinstance(raw_peers, list):
                continue
            src_p2p_id = src_p2p_ids[idx]
            src_id = worker_ids_by_p2p_id.get(src_p2p_id)
            if src_id is None:
                continue
            for peer in raw_peers:
                if not isinstance(peer, dict):
                    continue
                try:
                    peer_p2p_id = int(peer.get("id", -1))
                except (TypeError, ValueError):
                    continue
                if peer_p2p_id <= src_p2p_id or peer_p2p_id not in worker_ids_by_p2p_id:
                    continue
                dst_id = worker_ids_by_p2p_id[peer_p2p_id]
                both_online = bool(worker_online_by_p2p_id.get(src_p2p_id)) and bool(
                    worker_online_by_p2p_id.get(peer_p2p_id)
                )
                is_connected = bool(peer.get("connected", False)) or peer_connected.get(
                    (peer_p2p_id, src_p2p_id), False
                )
                host = worker_hosts_by_p2p_id.get(src_p2p_id, "")
                peer_host = worker_hosts_by_p2p_id.get(peer_p2p_id, "")
                edge_transport = (
                    TransportKind.LOOPBACK
                    if (_is_loopback(host) and _is_loopback(peer_host))
                    else TransportKind.TCP
                )
                edges.append(
                    {
                        "id": f"p2p:{src_id}->{dst_id}",
                        "source": src_id,
                        "target": dst_id,
                        "kind": TopologyEdgeKind.P2P,
                        "bidirectional": True,
                        "status": WorkerStatus.ONLINE if (both_online and is_connected) else WorkerStatus.OFFLINE,
                        "transport": edge_transport,
                    }
                )
                p2p_edges_added += 1

        return {
            "layout": TopologyLayout.MESH if p2p_edges_added > 0 else TopologyLayout.HUB_AND_SPOKE,
            "nodes": nodes,
            "edges": edges,
        }

    def _poll_worker_shards(self) -> list[dict[str, Any]]:
        """Query ``LIST_SHARDS`` from each connected worker in parallel.

        Returns:
            List of per-worker shard report dictionaries.
        """
        poller = self._get_poller()
        if poller is None or not poller.clients:
            return []

        def _fetch_one(idx: int) -> dict[str, Any] | None:
            """Query ``LIST_SHARDS`` from a single worker client.

            Args:
                idx: Worker client index.

            Returns:
                Parsed worker response dictionary, or ``None`` on error.
            """
            client: WorkerClient = poller.clients[idx]
            ep_meta = poller.endpoints[idx]
            if client.is_degraded():
                return None
            try:
                resp, _ = client.call({"cmd": RpcCommand.LIST_SHARDS})
                resp.setdefault("worker", ep_meta["name"])
                resp["endpoint"] = f"{client.host}:{client.port}"
                return resp
            except (WorkerError, OSError, ConnectionError, TimeoutError):
                return None

        if len(poller.clients) == 1:
            one = _fetch_one(0)
            return [one] if one is not None else []

        with ThreadPoolExecutor(max_workers=len(poller.clients), thread_name_prefix="densor-dash-sh") as pool:
            res = [f.result() for f in [pool.submit(_fetch_one, i) for i in range(len(poller.clients))]]
        return [r for r in res if r is not None]

    def get_shards(
        self,
        *,
        worker: str | None = None,
        tier: TierFilter | str | None = None,
        dtype: str | None = None,
        session: str | None = None,
    ) -> dict[str, Any]:
        """Merge runtime storage entries with live worker shard listings and filter them.

        Args:
            worker: Optional worker name/endpoint substring filter.
            tier: Optional residency tier filter.
            dtype: Optional dtype substring filter.
            session: Optional session ID substring filter.

        Returns:
            Shard inventory payload matching :class:`ShardsResponse`.
        """
        runtime_entries = self.runtime.snapshot_shards()
        poller = self._get_poller()
        poller_workers = poller.poll() if poller is not None else []
        worker_reports = self._poll_worker_shards()

        by_name_sid: dict[tuple[str, int], dict[str, Any]] = {}
        by_ep_sid: dict[tuple[str, int], dict[str, Any]] = {}
        backend_by_name: dict[str, Backend] = {}
        backend_by_ep: dict[str, Backend] = {}
        for pw in poller_workers:
            if pw.get("status") == WorkerStatus.ONLINE:
                pw_name = str(pw.get("name") or "")
                pw_ep = str(pw.get("endpoint") or "")
                pw_backend_raw = str(pw.get("backend") or "").lower()
                if pw_backend_raw:
                    try:
                        pw_backend = Backend(pw_backend_raw)
                    except ValueError:
                        pw_backend = Backend.UNKNOWN
                    if pw_name:
                        backend_by_name[pw_name] = pw_backend
                    if pw_ep:
                        backend_by_ep[pw_ep] = pw_backend
        for rep in worker_reports:
            w_name = str(rep.get("worker") or "")
            ep = str(rep.get("endpoint") or "")
            backend_raw = str(rep.get("backend") or "").lower()
            try:
                backend = Backend(backend_raw) if backend_raw else Backend.UNKNOWN
            except ValueError:
                backend = Backend.UNKNOWN
            if w_name:
                backend_by_name[w_name] = backend
            if ep:
                backend_by_ep[ep] = backend
            for sh in rep.get("shards", []):
                sid = int(sh["shard_id"])
                enriched = {**sh, "worker_name": w_name, "endpoint": ep, "backend": backend}
                if w_name:
                    by_name_sid[(w_name, sid)] = enriched
                if ep:
                    by_ep_sid[(ep, sid)] = enriched

        known_worker_sids: set[tuple[str, int]] = set()
        merged_entries: list[dict[str, Any]] = []

        for entry in runtime_entries:
            tiers: set[MemoryTier] = set()
            for sh in entry["shards"]:
                w_name = str(sh.get("worker_name") or "")
                ep = str(sh.get("endpoint") or "")
                sid = int(sh["shard_id"])
                known_worker_sids.add((ep or w_name, sid))
                if w_name:
                    known_worker_sids.add((w_name, sid))

                w_sh = by_ep_sid.get((ep, sid)) or by_name_sid.get((w_name, sid))
                if w_sh is not None:
                    raw_tier = str(w_sh.get("tier") or sh.get("tier") or MemoryTier.TIER0)
                    sh["backend"] = w_sh.get("backend")
                    if w_sh.get("nbytes") is not None:
                        sh["nbytes"] = int(w_sh["nbytes"])
                else:
                    raw_tier = str(sh.get("tier") or MemoryTier.TIER0)
                    sh["backend"] = backend_by_ep.get(ep) or backend_by_name.get(w_name)
                try:
                    coerced_tier = MemoryTier(raw_tier)
                except ValueError:
                    coerced_tier = MemoryTier.TIER0
                sh["tier"] = coerced_tier
                tiers.add(coerced_tier)

            if tiers:
                entry["tiers"] = sorted(tiers)
                entry["tier"] = ShardTierSummary(next(iter(tiers))) if len(tiers) == 1 else ShardTierSummary.MIXED
            merged_entries.append(entry)

        remote_groups: dict[tuple[str, str], dict[str, Any]] = {}
        for rep in worker_reports:
            w_name = str(rep.get("worker") or "")
            ep = str(rep.get("endpoint") or "")
            backend_raw = str(rep.get("backend") or "").lower()
            try:
                backend = Backend(backend_raw) if backend_raw else Backend.UNKNOWN
            except ValueError:
                backend = Backend.UNKNOWN
            for sh in rep.get("shards", []):
                sid = int(sh["shard_id"])
                if (ep, sid) in known_worker_sids or (w_name, sid) in known_worker_sids:
                    continue
                raw_storage_id = sh.get("storage_id")
                sess = str(sh.get("session_id") or "external")
                group_key = (
                    (sess, f"sid:{raw_storage_id}")
                    if raw_storage_id is not None
                    else (sess, f"worker:{w_name}:{sid}")
                )
                grp = remote_groups.get(group_key)
                sh_shape = [int(d) for d in sh.get("shape", [])]
                start = sh.get("start")
                end = sh.get("end")
                rows = (int(end) - int(start)) if start is not None and end is not None else (sh_shape[0] if sh_shape else 0)
                try:
                    sh_tier = MemoryTier(str(sh.get("tier") or MemoryTier.TIER0))
                except ValueError:
                    sh_tier = MemoryTier.TIER0
                sh_row = {
                    "worker_idx": None,
                    "worker_name": w_name,
                    "endpoint": ep,
                    "backend": backend,
                    "shard_id": sid,
                    "start": start,
                    "end": end,
                    "rows": rows,
                    "shape": sh_shape,
                    "nbytes": int(sh.get("nbytes") or 0),
                    "tier": sh_tier,
                }
                if grp is None:
                    grp = {
                        "storage_id": raw_storage_id if raw_storage_id is not None else f"shard:{sid}",
                        "shape": sh_shape,
                        "dtype": str(sh.get("dtype") or "unknown"),
                        "nbytes": int(sh.get("nbytes") or 0),
                        "placement": "Remote",
                        "tier": ShardTierSummary(sh_row["tier"]),
                        "tiers": [sh_row["tier"]],
                        "session_id": sess,
                        "owner_pid": sh.get("owner_pid") or rep.get("pid"),
                        "created_at": sh.get("created_at") or 0.0,
                        "source": ShardSource.WORKER,
                        "shards": [sh_row],
                    }
                    remote_groups[group_key] = grp
                else:
                    grp["shards"].append(sh_row)
                    grp["nbytes"] += int(sh.get("nbytes") or 0)
                    if len(grp["shards"]) > 1:
                        grp["placement"] = "Shard(dim=0)"
                    tiers_set: set[MemoryTier] = {s["tier"] for s in grp["shards"]}
                    grp["tiers"] = sorted(tiers_set)
                    grp["tier"] = ShardTierSummary(next(iter(tiers_set))) if len(tiers_set) == 1 else ShardTierSummary.MIXED

        all_entries = merged_entries + list(remote_groups.values())

        if worker:
            w_q = worker.strip().lower()
            all_entries = [
                e
                for e in all_entries
                if any(
                    w_q in str(s.get("worker_name") or "").lower() or w_q in str(s.get("endpoint") or "").lower()
                    for s in e.get("shards", [])
                )
            ]
        if tier and tier != TierFilter.ALL:
            t_q = str(tier).strip().lower()
            all_entries = [e for e in all_entries if str(e.get("tier") or "").lower() == t_q]
        if dtype:
            d_q = dtype.strip().lower()
            all_entries = [e for e in all_entries if d_q in str(e.get("dtype") or "").lower()]
        if session:
            s_q = session.strip().lower()
            all_entries = [e for e in all_entries if s_q in str(e.get("session_id") or "").lower()]

        tier0_bytes = 0
        tier0_shards = 0
        tier1_bytes = 0
        tier1_shards = 0
        tier2_bytes = 0
        tier2_shards = 0
        for e in all_entries:
            for sh in e.get("shards", []):
                if sh.get("tier") == MemoryTier.TIER1:
                    tier1_bytes += int(sh.get("nbytes") or 0)
                    tier1_shards += 1
                elif sh.get("tier") == MemoryTier.TIER2:
                    tier2_bytes += int(sh.get("nbytes") or 0)
                    tier2_shards += 1
                else:
                    tier0_bytes += int(sh.get("nbytes") or 0)
                    tier0_shards += 1

        evictions_total = sum(
            int(w.get("evictions") or 0)
            for w in poller_workers
            if w.get("status") == WorkerStatus.ONLINE
        )

        return {
            "timestamp": time.time(),
            "count": len(all_entries),
            "tier_summary": {
                "tier0_bytes": tier0_bytes,
                "tier0_shards": tier0_shards,
                "tier1_bytes": tier1_bytes,
                "tier1_shards": tier1_shards,
                "tier2_bytes": tier2_bytes,
                "tier2_shards": tier2_shards,
            },
            "evictions_total": evictions_total,
            "shards": all_entries,
        }

    def get_ops_recent(
        self,
        *,
        limit: int = 100,
        path: OpPath | None = None,
        query: str | None = None,
    ) -> dict[str, Any]:
        """Return recent ATen operations and dispatch statistics from the runtime.

        Args:
            limit: Maximum number of operations to include.
            path: Optional execution path filter (``"native"`` or ``"cpu_fallback"``).
            query: Optional substring query over op names, dtypes, and shapes.

        Returns:
            Recent operations dictionary matching :class:`OpsRecentResponse`.
        """
        return self.runtime.recent_ops(limit=limit, path=path, query=query)

    def get_sessions(self) -> dict[str, Any]:
        """Aggregate local controller and remote worker session lease summaries.

        Returns:
            Sessions payload dictionary matching :class:`SessionsResponse`.
        """
        local = self.runtime.session_info()
        sessions: dict[str, dict[str, Any]] = {local["session_id"]: local}

        for rep in self._poll_worker_shards():
            w_name = str(rep.get("worker") or "")
            for ws in rep.get("sessions", []):
                sid = str(ws.get("session_id") or "untracked")
                existing = sessions.get(sid)
                if existing is None:
                    sessions[sid] = {
                        "session_id": sid,
                        "pid": ws.get("owner_pid"),
                        "hostname": ws.get("hostname") or w_name or "remote",
                        "status": ws.get("status") or SessionStatus.ACTIVE,
                        "is_local": False,
                        "started_at": ws.get("registered_at"),
                        "num_storages": None,
                        "num_shards": int(ws.get("num_shards") or 0),
                        "allocated_bytes": int(ws.get("bytes") or 0),
                        "lease_ttl_s": ws.get("lease_ttl_s"),
                        "ephemeral": ws.get("ephemeral"),
                        "expires_in_s": ws.get("expires_in_s"),
                        "last_heartbeat_at": ws.get("last_heartbeat_at"),
                        "workers": [w_name] if w_name else [],
                    }
                else:
                    existing.setdefault("workers", [])
                    if w_name and w_name not in existing["workers"]:
                        existing["workers"].append(w_name)
                    if existing.get("lease_ttl_s") is None and ws.get("lease_ttl_s") is not None:
                        existing["lease_ttl_s"] = ws.get("lease_ttl_s")
                    if existing.get("ephemeral") is None and ws.get("ephemeral") is not None:
                        existing["ephemeral"] = ws.get("ephemeral")
                    if ws.get("expires_in_s") is not None:
                        prev_exp = existing.get("expires_in_s")
                        cur_exp = ws.get("expires_in_s")
                        existing["expires_in_s"] = cur_exp if prev_exp is None else min(float(prev_exp), float(cur_exp))
                    if existing.get("last_heartbeat_at") is None and ws.get("last_heartbeat_at") is not None:
                        existing["last_heartbeat_at"] = ws.get("last_heartbeat_at")
                    if not existing.get("is_local"):
                        existing["num_shards"] += int(ws.get("num_shards") or 0)
                        existing["allocated_bytes"] += int(ws.get("bytes") or 0)

        return {
            "timestamp": time.time(),
            "count": len(sessions),
            "sessions": list(sessions.values()),
        }

    def snapshot_all(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 7700,
        ops_limit: int = 150,
    ) -> dict[str, Any]:
        """Collect a complete dashboard snapshot for SSE streaming.

        Args:
            host: Bound dashboard host string.
            port: Bound dashboard HTTP port.
            ops_limit: Maximum number of recent ops to include.

        Returns:
            Combined snapshot dictionary matching :class:`DashboardSnapshot`.
        """
        return {
            "health": self.get_health(host=host, port=port),
            "cluster": self.get_cluster(),
            "shards": self.get_shards(),
            "ops": self.get_ops_recent(limit=ops_limit),
            "sessions": self.get_sessions(),
        }

    def run_gc(
        self,
        *,
        empty_cache: bool = True,
        release_demo: bool = True,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Trigger controller and worker garbage collection and cache flushing.

        Args:
            empty_cache: Also release backend driver allocator caches when ``True``.
            release_demo: Release tensors retained by ``POST /api/probe`` when ``True``.
            session_id: Optional target session ID forwarded to workers.

        Returns:
            GC summary dictionary matching :class:`GcResponse`.
        """
        released_probe = 0
        if release_demo:
            with self._lock:
                released_probe = len(self._probe_tensors)
                self._probe_tensors.clear()

        rt_res = self.runtime.trigger_gc(empty_cache=empty_cache)
        poller = self._get_poller()
        worker_results: list[dict[str, Any]] = []
        worker_freed_shards = 0
        worker_freed_bytes = 0

        if poller is not None:
            req: dict[str, Any] = {"cmd": RpcCommand.GC, "empty_cache": bool(empty_cache)}
            if session_id is not None:
                req["session_id"] = session_id

            def _gc_one(idx: int) -> dict[str, Any]:
                """Execute ``GC`` (falling back to ``FREE``) on a single worker.

                Args:
                    idx: Worker client index.

                Returns:
                    Per-worker GC outcome dictionary.
                """
                client = poller.clients[idx]
                ep_name = poller.endpoints[idx]["name"]
                try:
                    resp, _ = client.call(req)
                    return {
                        "worker": ep_name,
                        "ok": True,
                        "freed": int(resp.get("freed", 0)),
                        "freed_bytes": int(resp.get("freed_bytes", 0)),
                    }
                except WorkerError:
                    try:
                        resp, _ = client.call({"cmd": RpcCommand.FREE, "shard_ids": []})
                        return {
                            "worker": ep_name,
                            "ok": True,
                            "freed": int(resp.get("freed", 0)),
                            "freed_bytes": 0,
                        }
                    except Exception as exc:
                        return {"worker": ep_name, "ok": False, "error": str(exc)}
                except Exception as exc:
                    return {"worker": ep_name, "ok": False, "error": str(exc)}

            if len(poller.clients) == 1:
                worker_results = [_gc_one(0)]
            elif len(poller.clients) > 1:
                with ThreadPoolExecutor(max_workers=len(poller.clients), thread_name_prefix="densor-gc") as pool:
                    worker_results = [f.result() for f in [pool.submit(_gc_one, i) for i in range(len(poller.clients))]]

            for wr in worker_results:
                worker_freed_shards += int(wr.get("freed", 0))
                worker_freed_bytes += int(wr.get("freed_bytes", 0))

        return {
            "ok": True,
            "released_probe_tensors": released_probe,
            "freed_shards": int(rt_res["freed_shards"]),
            "worker_freed_shards": worker_freed_shards,
            "worker_freed_bytes": worker_freed_bytes,
            "remaining_storages": int(rt_res["remaining_storages"]),
            "allocated_bytes": int(rt_res["allocated_bytes"]),
            "workers": worker_results,
            "timestamp": time.time(),
        }

    def run_probe(self, action: ProbeAction | str, size_mb: int = 16) -> dict[str, Any]:
        """Run a loopback diagnostic probe action (``alloc``, ``native_op``, ``fallback_op``, ``clear_probe``).

        Args:
            action: Probe action identifier.
            size_mb: Allocation size in MiB when ``action == "alloc"``.

        Returns:
            Probe outcome dictionary matching :class:`ProbeResponse`.

        Raises:
            PermissionError: If probe actions are disabled on this server instance.
            ValueError: If ``action`` is not a recognized probe command.
        """
        if not self.enable_probe:
            raise PermissionError("Probe endpoint is disabled on non-loopback binds (pass --enable-probe to allow).")

        if self.runtime._cluster is None:
            self.runtime.connect(self._effective_endpoints())

        if action == ProbeAction.CLEAR_PROBE:
            gc_res = self.run_gc(empty_cache=True, release_demo=True)
            return {**gc_res, "action": action, "message": "Cleared probe tensors and ran GC"}

        if action == ProbeAction.ALLOC:
            clamped_mb = max(1, min(int(size_mb), 512))
            cols = 1024
            rows = max(2, (clamped_mb * 1024 * 1024) // (4 * cols))
            if rows % 2 != 0:
                rows += 1
            t = torch.randn(rows, cols, device="densor:0")
            self.runtime.synchronize()
            with self._lock:
                self._probe_tensors.append(t)
                if len(self._probe_tensors) > 16:
                    self._probe_tensors.pop(0)
            actual_mb = round((t.numel() * t.element_size()) / (1024 * 1024), 1)
            return {
                "ok": True,
                "action": action,
                "shape": list(t.shape),
                "nbytes": int(t.numel() * t.element_size()),
                "message": f"Allocated {actual_mb} MiB [{rows}x{cols}] on densor:0",
            }

        if action == ProbeAction.NATIVE_OP:
            a = torch.randn(256, 128, device="densor:0")
            b = torch.randn(128, 64, device="densor:0")
            out = (a @ b).relu().sum()
            val = float(out.item())
            self.runtime.synchronize()
            del a, b, out
            self.runtime.sweep_freed()
            return {
                "ok": True,
                "action": action,
                "result": val,
                "message": f"Native GPU matmul + relu + sum = {val:.2f}",
            }

        if action == ProbeAction.FALLBACK_OP:
            x = torch.randn(32, 64, device="densor:0")
            cum_vals = torch.cumprod(x, dim=-1)
            normed = torch.nn.functional.layer_norm(cum_vals, (64,))
            val = float(normed.abs().sum().item())
            self.runtime.synchronize()
            del x, cum_vals, normed
            self.runtime.sweep_freed()
            return {
                "ok": True,
                "action": action,
                "result": val,
                "message": f"CPU fallback cumprod + layer_norm completed (sum={val:.2f})",
            }

        raise ValueError(f"Unknown probe action: {action!r}")
