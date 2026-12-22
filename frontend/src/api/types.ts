import type { components } from "./schema";

export type HealthResponse = components["schemas"]["HealthResponse"];
export type UnifiedPoolInfo = components["schemas"]["UnifiedPoolInfo"];
export type WorkerInfo = components["schemas"]["WorkerInfo"];
export type TopologyNode = components["schemas"]["TopologyNode"];
export type TopologyEdge = components["schemas"]["TopologyEdge"];
export type TopologyGraph = components["schemas"]["TopologyGraph"];
export type NodeEvent = components["schemas"]["NodeEvent"];
export type ClusterResponse = components["schemas"]["ClusterResponse"];
export type ShardPlacement = components["schemas"]["ShardPlacement"];
export type StorageShardEntry = components["schemas"]["StorageShardEntry"];
export type TierSummary = components["schemas"]["TierSummary"];
export type ShardsResponse = components["schemas"]["ShardsResponse"];
export type OpStats = components["schemas"]["OpStats"];
export type OpRecord = components["schemas"]["OpRecord"];
export type OpsRecentResponse = components["schemas"]["OpsRecentResponse"];
export type SessionInfo = components["schemas"]["SessionInfo"];
export type SessionsResponse = components["schemas"]["SessionsResponse"];
export type GcRequest = components["schemas"]["GcRequest"];
export type WorkerGcResult = components["schemas"]["WorkerGcResult"];
export type GcResponse = components["schemas"]["GcResponse"];
export type ProbeRequest = components["schemas"]["ProbeRequest"];
export type ProbeResponse = components["schemas"]["ProbeResponse"];
export type DashboardSnapshot = components["schemas"]["DashboardSnapshot"];

export type PartialDashboardSnapshot = {
  health?: HealthResponse;
  cluster?: ClusterResponse;
  shards?: ShardsResponse;
  sessions?: SessionsResponse;
  ops?: OpsRecentResponse;
};

export type LiveStatusKind = "live" | "paused" | "error";

export interface ToastState {
  message: string;
  kind: "" | "ok" | "err";
}

export type TierFilter = "all" | "tier0" | "tier1" | "tier2" | "mixed";
export type OpPathFilter = "all" | "native" | "cpu_fallback";
