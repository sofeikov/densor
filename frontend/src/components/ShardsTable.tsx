import { Fragment, useState } from "react";
import type { ShardsResponse, TierFilter } from "../api/types";
import { filterShards, fmtBytes } from "../lib/format";
import { Badge } from "./Badge";

export interface ShardsTableProps {
  data: ShardsResponse | null;
  tierFilter: TierFilter;
  onTierFilterChange: (tier: TierFilter) => void;
  searchQuery: string;
  onSearchQueryChange: (q: string) => void;
}

const TIER_OPTIONS: readonly { value: TierFilter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "tier0", label: "Tier-0" },
  { value: "tier1", label: "Tier-1" },
  { value: "tier2", label: "Tier-2" },
  { value: "mixed", label: "Mixed" },
];

const TIER_TAG: Record<string, string> = {
  tier0: "T0",
  tier1: "T1",
  tier2: "T2",
};

export function ShardsTable({
  data,
  tierFilter,
  onTierFilterChange,
  searchQuery,
  onSearchQueryChange,
}: ShardsTableProps) {
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});

  const rows = data?.shards ?? [];
  const filtered = filterShards(rows, tierFilter, searchQuery);
  const tierSum = data?.tier_summary;

  const metaText = data
    ? `${filtered.length} / ${rows.length} tensors · T0 ${fmtBytes(
        tierSum?.tier0_bytes ?? 0,
      )} (${tierSum?.tier0_shards ?? 0} sh) · T1 ${fmtBytes(
        tierSum?.tier1_bytes ?? 0,
      )} (${tierSum?.tier1_shards ?? 0} sh) · T2 ${fmtBytes(
        tierSum?.tier2_bytes ?? 0,
      )} (${tierSum?.tier2_shards ?? 0} sh)`
    : "0 tensors";

  const toggleExpanded = (sid: string) => {
    setExpandedIds((prev) => ({ ...prev, [sid]: !prev[sid] }));
  };

  return (
    <section
      className="bg-bg-raised border border-rule rounded-xl shadow-card overflow-hidden"
      aria-labelledby="heading-shards"
    >
      <div className="flex flex-wrap items-center gap-2.5 px-4 py-3 border-b border-rule bg-panel/55">
        <h2 id="heading-shards" className="m-0 text-[15px] font-bold tracking-[-0.01em]">
          Live StorageEntry Shards
        </h2>
        <span id="shards-meta" className="font-mono text-xs text-muted">
          {metaText}
        </span>

        <div className="ml-auto flex flex-wrap items-center gap-1.5">
          {TIER_OPTIONS.map((opt) => {
            const active = tierFilter === opt.value;
            return (
              <button
                key={opt.value}
                type="button"
                onClick={() => onTierFilterChange(opt.value)}
                className={`font-medium cursor-pointer inline-flex items-center gap-1.5 rounded-[7px] px-2.5 py-[5px] border transition-colors ${
                  active
                    ? "bg-hot-soft border-hot text-hot"
                    : "text-ink bg-bg-raised border-rule-strong hover:bg-panel hover:border-ink-soft"
                }`}
              >
                {opt.label}
              </button>
            );
          })}
          <input
            type="search"
            id="shard-search"
            value={searchQuery}
            onChange={(e) => onSearchQueryChange(e.target.value)}
            placeholder="Filter id, dtype, worker..."
            aria-label="Filter shards"
            className="font-sans text-ink bg-bg-raised border border-rule-strong rounded-[7px] px-2.5 py-[5px]"
          />
        </div>
      </div>

      <div className="overflow-x-auto max-h-[360px] overflow-y-auto">
        <table className="w-full border-collapse text-[13px]">
          <thead>
            <tr>
              {["storage_id", "Shape & dtype", "Bytes", "Placement", "Worker Shard Residency", "Tier", "Session Owner"].map(
                (col) => (
                  <th
                    key={col}
                    className="sticky top-0 z-[2] text-left text-[11px] uppercase tracking-[0.05em] text-muted bg-panel border-b border-rule px-2.5 py-2 whitespace-nowrap"
                  >
                    {col}
                  </th>
                ),
              )}
            </tr>
          </thead>
          <tbody id="shards-tbody">
            {filtered.length === 0 ? (
              <tr>
                <td colSpan={7} className="text-center py-[26px] px-4 text-muted text-[13px]">
                  No active StorageEntry shards match the current filter. Try allocating a tensor
                  above or running a PyTorch workload on <code>densor:0</code>.
                </td>
              </tr>
            ) : (
              filtered.map((r) => {
                const sid = String(r.storage_id);
                const isExpanded = Boolean(expandedIds[sid]);
                const tier = String(r.tier || "tier0");

                return (
                  <Fragment key={sid}>
                    <tr
                      onClick={() => toggleExpanded(sid)}
                      className="cursor-pointer hover:bg-panel/50"
                    >
                      <td className="font-mono tabular-nums whitespace-nowrap px-2.5 py-2 border-b border-rule align-top">
                        <strong>#{sid}</strong>
                      </td>
                      <td className="font-mono px-2.5 py-2 border-b border-rule align-top">
                        [{(r.shape ?? []).join(", ")}] · {r.dtype}
                      </td>
                      <td className="font-mono tabular-nums whitespace-nowrap px-2.5 py-2 border-b border-rule align-top">
                        {fmtBytes(r.nbytes ?? 0)}
                      </td>
                      <td className="font-mono px-2.5 py-2 border-b border-rule align-top">
                        {r.placement || "Single"}
                      </td>
                      <td className="px-2.5 py-2 border-b border-rule align-top">
                        <div className="flex flex-wrap gap-[5px]">
                          {(r.shards ?? []).map((sh) => {
                            const sliceStr =
                              sh.start !== null &&
                              sh.start !== undefined &&
                              sh.end !== null &&
                              sh.end !== undefined
                                ? `[${sh.start}:${sh.end}]`
                                : `#${sh.shard_id}`;
                            const tTag = TIER_TAG[String(sh.tier || "tier0")] ?? "T0";
                            return (
                              <span
                                key={`${sid}-${sh.shard_id}-${sh.worker_name}`}
                                className="inline-flex items-center gap-[5px] font-mono text-[11px] px-[7px] py-[2px] rounded-[5px] bg-code-bg border border-rule-strong"
                              >
                                <strong>{sh.worker_name || `w${sh.worker_idx ?? 0}`}</strong>
                                <span>{sliceStr}</span>
                                <span className="text-muted">
                                  #{sh.shard_id} · {tTag}
                                </span>
                              </span>
                            );
                          })}
                        </div>
                      </td>
                      <td className="px-2.5 py-2 border-b border-rule align-top">
                        {tier === "tier1" ? (
                          <Badge variant="warn">Tier-1 RAM</Badge>
                        ) : tier === "tier2" ? (
                          <Badge variant="warn">Tier-2 NVMe</Badge>
                        ) : tier === "mixed" ? (
                          <Badge variant="hot">
                            {(r.tiers ?? []).includes("tier2") ? "Mixed T0/T1/T2" : "Mixed T0+T1"}
                          </Badge>
                        ) : (
                          <Badge variant="cuda">Tier-0 VRAM</Badge>
                        )}
                      </td>
                      <td className="font-mono text-xs px-2.5 py-2 border-b border-rule align-top">
                        <div>{r.session_id || "--"}</div>
                        {r.owner_pid !== null && r.owner_pid !== undefined && (
                          <div className="text-muted">PID {r.owner_pid}</div>
                        )}
                      </td>
                    </tr>
                    {isExpanded && (
                      <tr>
                        <td
                          colSpan={7}
                          className="bg-code-bg px-3.5 py-2.5 border-b border-rule"
                        >
                          <pre className="m-0 text-xs whitespace-pre-wrap break-words">
                            {JSON.stringify(r, null, 2)}
                          </pre>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
