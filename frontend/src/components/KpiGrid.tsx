import type { ClusterResponse, OpsRecentResponse } from "../api/types";
import { fmtBytes } from "../lib/format";

export interface KpiGridProps {
  cluster: ClusterResponse | null;
  ops: OpsRecentResponse | null;
}

export function KpiGrid({ cluster, ops }: KpiGridProps) {
  const unified = cluster?.unified;
  const workers = cluster?.workers ?? [];

  const t0Used = Number(unified?.tier0_used_bytes ?? 0);
  const t0Total = Number(unified?.tier0_total_bytes ?? 0);
  const t1Used = Number(unified?.tier1_used_bytes ?? 0);
  const t1Total = Number(unified?.tier1_total_bytes ?? 0);
  const t2Used = Number(unified?.tier2_used_bytes ?? 0);
  const t2Total = Number(unified?.tier2_total_bytes ?? 0);
  const hasTier2 =
    t2Total > 0 || t2Used > 0 || workers.some((w) => Boolean(w.tier2_enabled));
  const poolUsed = Number(unified?.pool_used_bytes ?? t0Used + t1Used + t2Used);
  const poolTotal = Number(unified?.pool_total_bytes ?? t0Total + t1Total + t2Total);
  const pct = poolTotal > 0 ? ((poolUsed * 100) / poolTotal).toFixed(1) : "0.0";

  const poolVal = cluster ? `${fmtBytes(poolUsed)} / ${fmtBytes(poolTotal)}` : "--";
  const tierSub = `T0 ${fmtBytes(t0Used)} · T1 ${fmtBytes(t1Used)}${
    hasTier2 ? ` · T2 ${fmtBytes(t2Used)}` : ""
  }`;
  const poolSub = cluster ? `${pct}% pool · ${tierSub}` : `Tier-0 + Tier-1${hasTier2 ? " + Tier-2" : ""}`;

  const active = Number(unified?.active_nodes ?? 0);
  const configured = Number(unified?.configured_nodes ?? workers.length);
  const degraded = Number(unified?.degraded_nodes ?? 0);
  const avgRtt =
    unified?.avg_rtt_ms !== undefined && unified?.avg_rtt_ms !== null
      ? `${unified.avg_rtt_ms} ms`
      : "--";

  const nodesVal = cluster
    ? degraded > 0
      ? `${active} / ${configured} online (DEGRADED)`
      : `${active} / ${configured} online`
    : "--";
  const nodesSub = cluster
    ? degraded > 0
      ? `${degraded} degraded · Avg RTT: ${avgRtt}`
      : `Avg worker RTT: ${avgRtt}`
    : "Waiting for telemetry";

  const evictions = Number(unified?.evictions ?? 0);
  const numShards = Number(unified?.num_shards ?? 0);
  const shardsVal = cluster ? `${numShards} shards` : "--";
  const shardsSub = cluster
    ? `PyTorch alloc: ${fmtBytes(unified?.torch_allocated_bytes ?? 0)} · evictions: ${evictions}`
    : "0 tensors · 0 evictions";

  const stats = ops?.stats;
  const nativePct = Number(stats?.native_pct ?? 0);
  const opsVal = ops ? `${nativePct.toFixed(1)}% native` : "--";
  const opsSub = ops
    ? `${Number(stats?.native ?? 0)} GPU · ${Number(stats?.cpu_fallback ?? 0)} fallback · p50 ${stats?.p50_latency_ms ?? 0}ms`
    : "Native GPU vs _cpu_fallback";

  const cards = [
    { id: "kpi-pool", title: "Unified densor:0 Pool", val: poolVal, sub: poolSub },
    { id: "kpi-nodes", title: "Cluster Nodes & RTT", val: nodesVal, sub: nodesSub },
    { id: "kpi-shards", title: "Live Shards & Evictions", val: shardsVal, sub: shardsSub },
    { id: "kpi-ops", title: "ATen Op Dispatch", val: opsVal, sub: opsSub },
  ];

  return (
    <section
      className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3"
      aria-label="Cluster summary metrics"
    >
      {cards.map((c) => (
        <div
          key={c.id}
          className="bg-bg-raised border border-rule rounded-[10px] px-4 py-3.5 shadow-card"
        >
          <div className="text-[11px] uppercase tracking-[0.06em] text-muted font-semibold">
            {c.title}
          </div>
          <div
            id={c.id}
            className="font-mono text-[22px] font-bold mt-1 mb-0.5 tracking-[-0.02em] tabular-nums truncate"
            title={c.val}
          >
            {c.val}
          </div>
          <div
            id={`${c.id}-sub`}
            className="text-xs text-muted font-mono tabular-nums truncate"
            title={c.sub}
          >
            {c.sub}
          </div>
        </div>
      ))}
    </section>
  );
}
