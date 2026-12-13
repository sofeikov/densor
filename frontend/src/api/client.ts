import type {
  ClusterResponse,
  GcRequest,
  GcResponse,
  HealthResponse,
  OpsRecentResponse,
  PartialDashboardSnapshot,
  ProbeRequest,
  ProbeResponse,
  SessionsResponse,
  ShardsResponse,
} from "./types";

export async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  let body: unknown = null;
  try {
    body = await res.json();
  } catch {
    body = null;
  }
  if (!res.ok) {
    let detail: unknown =
      body && typeof body === "object"
        ? (body as Record<string, unknown>).detail ?? (body as Record<string, unknown>).error
        : null;
    if (detail !== null && detail !== undefined && typeof detail !== "string") {
      detail = JSON.stringify(detail);
    }
    throw new Error(typeof detail === "string" && detail ? detail : `HTTP ${res.status}`);
  }
  return body as T;
}

export async function fetchFullSnapshot(includeOps: boolean): Promise<PartialDashboardSnapshot> {
  const [health, cluster, shards, sessions, ops] = await Promise.all([
    fetchJson<HealthResponse>("/api/health"),
    fetchJson<ClusterResponse>("/api/cluster"),
    fetchJson<ShardsResponse>("/api/shards"),
    fetchJson<SessionsResponse>("/api/sessions"),
    includeOps ? fetchJson<OpsRecentResponse>("/api/ops/recent?limit=150") : Promise.resolve(undefined),
  ]);
  return { health, cluster, shards, sessions, ops };
}

export function postProbe(payload: ProbeRequest): Promise<ProbeResponse> {
  return fetchJson<ProbeResponse>("/api/probe", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function postGc(payload: GcRequest = { empty_cache: true, release_demo: true, session_id: null }): Promise<GcResponse> {
  return fetchJson<GcResponse>("/api/gc", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}
