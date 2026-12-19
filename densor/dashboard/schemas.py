"""Typed Pydantic v2 request and response schemas for the Densor dashboard API."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from ..enums import (
        Backend,
        ClusterHealth,
        ClusterMode,
        MemoryTier,
        NodeEventKind,
        OpPath,
        ProbeAction,
        SessionStatus,
        ShardSource,
        ShardTierSummary,
        TelemetrySource,
        TopologyEdgeKind,
        TopologyLayout,
        TopologyNodeKind,
        TransportKind,
        WorkerStatus,
    )
elif __package__:
    from ..enums import (
        Backend,
        ClusterHealth,
        ClusterMode,
        MemoryTier,
        NodeEventKind,
        OpPath,
        ProbeAction,
        SessionStatus,
        ShardSource,
        ShardTierSummary,
        TelemetrySource,
        TopologyEdgeKind,
        TopologyLayout,
        TopologyNodeKind,
        TransportKind,
        WorkerStatus,
    )
else:
    import importlib.util
    from pathlib import Path

    _enums_path = Path(__file__).resolve().parent.parent / "enums.py"
    _enums_spec = importlib.util.spec_from_file_location("_densor_enums_isolated", _enums_path)
    if _enums_spec is None or _enums_spec.loader is None:
        raise RuntimeError(f"Failed to load enums module from {_enums_path}")
    _enums_mod = importlib.util.module_from_spec(_enums_spec)
    _enums_spec.loader.exec_module(_enums_mod)
    Backend = _enums_mod.Backend
    ClusterHealth = _enums_mod.ClusterHealth
    ClusterMode = _enums_mod.ClusterMode
    MemoryTier = _enums_mod.MemoryTier
    NodeEventKind = _enums_mod.NodeEventKind
    OpPath = _enums_mod.OpPath
    ProbeAction = _enums_mod.ProbeAction
    SessionStatus = _enums_mod.SessionStatus
    ShardSource = _enums_mod.ShardSource
    ShardTierSummary = _enums_mod.ShardTierSummary
    TelemetrySource = _enums_mod.TelemetrySource
    TopologyEdgeKind = _enums_mod.TopologyEdgeKind
    TopologyLayout = _enums_mod.TopologyLayout
    TopologyNodeKind = _enums_mod.TopologyNodeKind
    TransportKind = _enums_mod.TransportKind
    WorkerStatus = _enums_mod.WorkerStatus


class _ExtensibleModel(BaseModel):
    """Base model allowing forward-compatible telemetry fields."""

    model_config = ConfigDict(extra="allow")


class HealthResponse(BaseModel):
    """Server health, uptime, and probe configuration summary."""

    ok: bool
    framework: Literal["fastapi"] = "fastapi"
    host: str
    port: int
    enable_probe: bool
    uptime_s: float
    session_id: str


class UnifiedPoolInfo(_ExtensibleModel):
    """Aggregated unified ``densor:0`` memory pool and wire telemetry."""

    device: str = "densor:0"
    name: str = "Densor Unified (CUDA+MPS)"
    tier0_total_bytes: int = 0
    tier0_used_bytes: int = 0
    tier1_total_bytes: int = 0
    tier1_used_bytes: int = 0
    tier2_total_bytes: int = 0
    tier2_used_bytes: int = 0
    tier0_shards: int = 0
    tier1_shards: int = 0
    tier2_shards: int = 0
    pool_total_bytes: int = 0
    pool_used_bytes: int = 0
    util_gpu: int = 0
    evictions: int = 0
    promotions: int = 0
    num_shards: int = 0
    torch_allocated_bytes: int = 0
    shard_bytes: int = 0
    active_nodes: int = 0
    configured_nodes: int = 0
    degraded_nodes: int = 0
    cluster_health: ClusterHealth = ClusterHealth.HEALTHY
    avg_rtt_ms: float | None = None
    wire_bytes_total: int = 0
    tx_bytes_total: int = 0
    rx_bytes_total: int = 0


class WorkerInfo(_ExtensibleModel):
    """Per-worker GPU/CPU memory, tiering, and network link telemetry."""

    name: str
    endpoint: str
    host: str
    port: int
    status: WorkerStatus
    backend: Backend
    device_name: str
    auth_enabled: bool = False
    pid: int | None = None
    total_vram_bytes: int = 0
    used_vram_bytes: int = 0
    tier0_total_bytes: int = 0
    tier0_used_bytes: int = 0
    tier0_shards: int = 0
    tier1_total_bytes: int = 0
    tier1_used_bytes: int = 0
    tier1_shards: int = 0
    tier1_pinned_bytes: int = 0
    tier1_enabled: bool = False
    tier2_total_bytes: int = 0
    tier2_used_bytes: int = 0
    tier2_shards: int = 0
    tier2_enabled: bool = False
    tier2_arenas: int = 0
    tier2_arena_bytes: int = 0
    tier2_spills: int = 0
    tier2_promotions: int = 0
    tier2_prefetches: int = 0
    vram_budget_bytes: int | None = None
    ram_budget_bytes: int | None = None
    nvme_cache_dir: str | None = None
    nvme_budget_bytes: int | None = None
    evictions: int = 0
    promotions: int = 0
    host_ram_total_bytes: int = 0
    host_ram_used_bytes: int = 0
    torch_allocated_bytes: int = 0
    torch_reserved_bytes: int = 0
    driver_vram_bytes: int = 0
    shard_bytes: int = 0
    num_shards: int = 0
    util_gpu: int = 0
    ioreg_in_use_bytes: int = 0
    ioreg_alloc_bytes: int = 0
    error: str | None = None
    last_seen_at: float | None = None
    degraded_since: float | None = None
    reconnect_attempts: int = 0
    reconnect_count: int = 0
    next_retry_in_s: float | None = None
    wake_count: int = 0
    rtt_ms: float | None = None
    bandwidth_mb_s: float | None = None
    tx_bytes_total: int = 0
    rx_bytes_total: int = 0
    telemetry_source: TelemetrySource = TelemetrySource.UNKNOWN


class TopologyNode(_ExtensibleModel):
    """Controller or worker node rendered in the cluster topology graph."""

    id: str
    kind: TopologyNodeKind
    label: str
    subtitle: str = ""
    backend: Backend = Backend.CONTROLLER
    status: WorkerStatus = WorkerStatus.ONLINE
    endpoint: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class TopologyEdge(_ExtensibleModel):
    """Control or transport link connecting topology graph nodes."""

    id: str
    source: str
    target: str
    kind: TopologyEdgeKind = TopologyEdgeKind.CONTROL
    bidirectional: bool = True
    status: WorkerStatus = WorkerStatus.ONLINE
    rtt_ms: float | None = None
    bandwidth_mb_s: float | None = None
    transport: TransportKind = TransportKind.TCP


class TopologyGraph(_ExtensibleModel):
    """Cluster topology graph layout, nodes, and edges."""

    layout: TopologyLayout = TopologyLayout.HUB_AND_SPOKE
    nodes: list[TopologyNode] = Field(default_factory=list)
    edges: list[TopologyEdge] = Field(default_factory=list)


class NodeEvent(_ExtensibleModel):
    """Worker connectivity transition event emitted during degrade/reconnect cycles."""

    seq: int = 0
    timestamp: float
    worker_name: str
    endpoint: str = ""
    kind: NodeEventKind
    previous_status: WorkerStatus
    status: WorkerStatus
    reason: str = ""
    attempt: int = 0
    next_retry_in_s: float | None = None
    worker_instance_id: str | None = None


class ClusterResponse(_ExtensibleModel):
    """Full ``/api/cluster`` snapshot payload."""

    timestamp: float
    platform: str
    mode: ClusterMode
    unified: UnifiedPoolInfo
    workers: list[WorkerInfo]
    topology: TopologyGraph | None = None
    events: list[NodeEvent] = Field(default_factory=list)
    local_host: dict[str, Any] | None = None
    state_file: str | None = None


class ShardPlacement(_ExtensibleModel):
    """Per-worker slice placement metadata for a single tensor shard."""

    worker_idx: int | None = None
    worker_name: str
    endpoint: str = ""
    backend: Backend | None = None
    shard_id: int
    start: int | None = None
    end: int | None = None
    rows: int = 0
    shape: list[int] = Field(default_factory=list)
    nbytes: int = 0
    tier: MemoryTier = MemoryTier.TIER0


class StorageShardEntry(_ExtensibleModel):
    """Logical tensor storage record and its constituent worker shards."""

    storage_id: int | str
    shape: list[int]
    dtype: str
    nbytes: int
    placement: str
    tier: ShardTierSummary
    tiers: list[MemoryTier]
    session_id: str
    owner_pid: int | None = None
    created_at: float = 0.0
    source: ShardSource = ShardSource.RUNTIME
    shards: list[ShardPlacement]


class TierSummary(BaseModel):
    """Aggregate byte and shard counts split by Tier-0 VRAM, Tier-1 RAM, and Tier-2 NVMe."""

    tier0_bytes: int = 0
    tier0_shards: int = 0
    tier1_bytes: int = 0
    tier1_shards: int = 0
    tier2_bytes: int = 0
    tier2_shards: int = 0


class ShardsResponse(BaseModel):
    """Response payload for ``GET /api/shards``."""

    timestamp: float
    count: int
    tier_summary: TierSummary
    evictions_total: int
    shards: list[StorageShardEntry]


class OpStats(BaseModel):
    """Aggregate native-vs-fallback dispatch counts and latency percentiles."""

    total: int
    native: int
    cpu_fallback: int
    native_pct: float
    fallback_pct: float
    wire_bytes_total: int
    evictions_total: int
    p50_latency_ms: float
    p95_latency_ms: float
    buffer_size: int
    buffer_capacity: int


class OpRecord(_ExtensibleModel):
    """Single ATen dispatch entry from the runtime ring buffer."""

    seq: int
    timestamp: float
    op: str
    overload: str
    full_op: str
    path: OpPath
    latency_ms: float
    wire_bytes: int
    tx_bytes: int
    rx_bytes: int
    evictions: int
    input_shapes: list[str]
    output_shape: list[str]
    dtype: str | None = None
    session_id: str
    error: str | None = None


class OpsRecentResponse(BaseModel):
    """Response payload for ``GET /api/ops/recent``."""

    timestamp: float
    stats: OpStats
    ops: list[OpRecord]


class SessionInfo(_ExtensibleModel):
    """Controller or worker-tracked session lease and allocation summary."""

    session_id: str
    pid: int | None = None
    hostname: str = "unknown"
    status: SessionStatus = SessionStatus.ACTIVE
    is_local: bool = False
    started_at: float | None = None
    uptime_s: float | None = None
    num_storages: int | None = None
    num_shards: int = 0
    allocated_bytes: int = 0
    op_count: int | None = None
    lease_ttl_s: float | None = None
    heartbeat_interval_s: float | None = None
    ephemeral: bool | None = None
    expires_in_s: float | None = None
    last_heartbeat_at: float | None = None
    workers: list[str] = Field(default_factory=list)


class SessionsResponse(BaseModel):
    """Response payload for ``GET /api/sessions``."""

    timestamp: float
    count: int
    sessions: list[SessionInfo]


class GcRequest(BaseModel):
    """Optional parameters for triggering distributed garbage collection."""

    empty_cache: bool = True
    release_demo: bool = True
    session_id: str | None = None


class WorkerGcResult(BaseModel):
    """Per-worker garbage-collection execution result."""

    worker: str
    ok: bool
    freed: int = 0
    freed_bytes: int = 0
    error: str | None = None


class GcResponse(BaseModel):
    """Response payload for ``POST /api/gc``."""

    ok: bool
    released_probe_tensors: int
    freed_shards: int
    worker_freed_shards: int
    worker_freed_bytes: int
    remaining_storages: int
    allocated_bytes: int
    workers: list[WorkerGcResult]
    timestamp: float


class ProbeRequest(BaseModel):
    """Loopback debug probe action payload."""

    action: ProbeAction
    size_mb: int = Field(default=16, ge=1, le=512)


class ProbeResponse(_ExtensibleModel):
    """Response payload for ``POST /api/probe``."""

    ok: bool
    action: str
    message: str = ""


class DashboardSnapshot(BaseModel):
    """Combined payload emitted on SSE `snapshot` events."""

    health: HealthResponse
    cluster: ClusterResponse
    shards: ShardsResponse
    ops: OpsRecentResponse
    sessions: SessionsResponse
