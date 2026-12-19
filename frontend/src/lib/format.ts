import type {
  OpPathFilter,
  OpRecord,
  StorageShardEntry,
  TierFilter,
  TopologyEdge,
} from "../api/types";

export function fmtBytes(bytes: number | null | undefined): string {
  const b = Number(bytes ?? 0);
  if (!Number.isFinite(b) || b <= 0) return "0 B";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"] as const;
  const idx = Math.min(units.length - 1, Math.floor(Math.log(b) / Math.log(1024)));
  const val = b / 1024 ** idx;
  const formatted = idx <= 1 ? String(Math.round(val)) : val.toFixed(val >= 100 ? 0 : 1);
  return `${formatted} ${units[idx]}`;
}

export function trunc(str: string | null | undefined, maxLen: number): string {
  const s = String(str ?? "");
  if (s.length <= maxLen) return s;
  return `${s.slice(0, Math.max(1, maxLen - 3))}...`;
}

export function edgeLabelText(edge: Pick<TopologyEdge, "status" | "rtt_ms" | "bandwidth_mb_s" | "transport">): string {
  if (edge.status === "offline") return "OFFLINE";
  if (edge.status === "degraded") return "DEGRADED";
  const parts: string[] = [];
  if (edge.rtt_ms !== undefined && edge.rtt_ms !== null) {
    parts.push(`${edge.rtt_ms} ms`);
  }
  if (edge.bandwidth_mb_s !== undefined && edge.bandwidth_mb_s !== null) {
    parts.push(`${edge.bandwidth_mb_s} MB/s`);
  }
  const tp = String(edge.transport || "tcp").toUpperCase();
  parts.push(tp);
  return parts.join(" · ");
}

export function filterShards(
  rows: readonly StorageShardEntry[],
  tier: TierFilter,
  query: string,
): StorageShardEntry[] {
  const q = query.trim().toLowerCase();
  return rows.filter((row) => {
    if (tier !== "all" && String(row.tier || "tier0") !== tier) {
      return false;
    }
    if (!q) return true;
    const blob = [
      row.storage_id,
      row.dtype,
      row.placement,
      row.tier,
      row.session_id,
      JSON.stringify(row.shape ?? []),
      JSON.stringify(row.shards ?? []),
    ]
      .join(" ")
      .toLowerCase();
    return blob.includes(q);
  });
}

export function filterOps(
  ops: readonly OpRecord[],
  path: OpPathFilter,
  query: string,
): OpRecord[] {
  const q = query.trim().toLowerCase();
  return ops.filter((op) => {
    if (path !== "all" && op.path !== path) {
      return false;
    }
    if (!q) return true;
    const blob = [
      op.full_op,
      op.dtype ?? "",
      (op.input_shapes ?? []).join(" "),
      (op.output_shape ?? []).join(" "),
    ]
      .join(" ")
      .toLowerCase();
    return blob.includes(q);
  });
}
