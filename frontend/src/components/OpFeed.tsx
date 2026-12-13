import type { OpPathFilter, OpsRecentResponse } from "../api/types";
import { filterOps, fmtBytes } from "../lib/format";
import { Badge } from "./Badge";

export interface OpFeedProps {
  data: OpsRecentResponse | null;
  opPath: OpPathFilter;
  onOpPathChange: (path: OpPathFilter) => void;
  searchQuery: string;
  onSearchQueryChange: (q: string) => void;
  pauseOps: boolean;
  onTogglePauseOps: () => void;
}

const PATH_OPTIONS: readonly { value: OpPathFilter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "native", label: "Native GPU" },
  { value: "cpu_fallback", label: "CPU Fallback" },
];

export function OpFeed({
  data,
  opPath,
  onOpPathChange,
  searchQuery,
  onSearchQueryChange,
  pauseOps,
  onTogglePauseOps,
}: OpFeedProps) {
  const stats = data?.stats;
  const total = Number(stats?.total ?? 0);
  const nativePct = Number(stats?.native_pct ?? 0);
  const fallbackPct = Number(stats?.fallback_pct ?? 0);

  const ops = data?.ops ?? [];
  const filtered = filterOps(ops, opPath, searchQuery);

  const metaText = data
    ? `${filtered.length} shown · ${total} total · wire ${fmtBytes(stats?.wire_bytes_total ?? 0)}`
    : "0 ops";

  return (
    <section
      className="bg-bg-raised border border-rule rounded-xl shadow-card overflow-hidden"
      aria-labelledby="heading-ops"
    >
      <div className="flex flex-wrap items-center gap-2.5 px-4 py-3 border-b border-rule bg-panel/55">
        <h2 id="heading-ops" className="m-0 text-[15px] font-bold tracking-[-0.01em]">
          ATen Op Feed (Native GPU vs CPU Fallback)
        </h2>

        <div
          className="h-2 rounded bg-panel overflow-hidden flex w-[140px] border border-rule"
          title="Native GPU (green) vs CPU Fallback (red)"
        >
          <div
            id="ratio-native"
            className="bg-good"
            style={{ width: `${total > 0 ? nativePct : 100}%` }}
          />
          <div
            id="ratio-fallback"
            className="bg-bad"
            style={{ width: `${total > 0 ? fallbackPct : 0}%` }}
          />
        </div>

        <span id="ops-meta" className="font-mono text-xs text-muted">
          {metaText}
        </span>

        <div className="ml-auto flex flex-wrap items-center gap-1.5">
          {PATH_OPTIONS.map((opt) => {
            const active = opPath === opt.value;
            return (
              <button
                key={opt.value}
                type="button"
                onClick={() => onOpPathChange(opt.value)}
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
            id="op-search"
            value={searchQuery}
            onChange={(e) => onSearchQueryChange(e.target.value)}
            placeholder="Search op..."
            aria-label="Search ATen ops"
            className="font-sans text-ink bg-bg-raised border border-rule-strong rounded-[7px] px-2.5 py-[5px]"
          />

          <button
            type="button"
            id="btn-pause-ops"
            onClick={onTogglePauseOps}
            className={`font-medium cursor-pointer inline-flex items-center gap-1.5 rounded-[7px] px-2.5 py-[5px] border transition-colors ${
              pauseOps
                ? "bg-hot-soft border-hot text-hot"
                : "text-ink bg-bg-raised border-rule-strong hover:bg-panel hover:border-ink-soft"
            }`}
          >
            {pauseOps ? "Resume Feed" : "Pause Feed"}
          </button>
        </div>
      </div>

      <div className="overflow-x-auto max-h-[360px] overflow-y-auto">
        <table className="w-full border-collapse text-[13px]">
          <thead>
            <tr>
              {["#", "Path", "ATen Op", "Shapes & dtype", "Latency", "Wire", "Evict"].map((col) => (
                <th
                  key={col}
                  className="sticky top-0 z-[2] text-left text-[11px] uppercase tracking-[0.05em] text-muted bg-panel border-b border-rule px-2.5 py-2 whitespace-nowrap"
                >
                  {col}
                </th>
              ))}
            </tr>
          </thead>
          <tbody id="ops-tbody">
            {filtered.length === 0 ? (
              <tr>
                <td colSpan={7} className="text-center py-[26px] px-4 text-muted text-[13px]">
                  No ATen operations recorded yet. Click &quot;Native MatMul + ReLU&quot; or
                  &quot;Trigger CPU Fallback&quot; above.
                </td>
              </tr>
            ) : (
              filtered.map((op) => {
                const isFb = op.path === "cpu_fallback";
                const inStr = op.input_shapes?.length ? op.input_shapes.join(", ") : "[]";
                const outStr = op.output_shape?.length ? op.output_shape.join(", ") : "scalar";
                return (
                  <tr
                    key={op.seq}
                    className={isFb ? "bg-bad-soft/38 hover:bg-bad-soft/55" : undefined}
                  >
                    <td className="font-mono tabular-nums whitespace-nowrap text-muted px-2.5 py-2 border-b border-rule align-top">
                      #{op.seq}
                    </td>
                    <td className="px-2.5 py-2 border-b border-rule align-top">
                      {isFb ? (
                        <Badge variant="offline">CPU Fallback</Badge>
                      ) : (
                        <Badge variant="cuda">Native GPU</Badge>
                      )}
                    </td>
                    <td className="font-mono px-2.5 py-2 border-b border-rule align-top">
                      <strong>{op.full_op || op.op}</strong>
                      {op.error && (
                        <div className="text-bad text-[11px]">{op.error}</div>
                      )}
                    </td>
                    <td className="font-mono text-xs px-2.5 py-2 border-b border-rule align-top">
                      {inStr} → {outStr}
                      {op.dtype && <span className="text-muted"> ({op.dtype})</span>}
                    </td>
                    <td className="font-mono tabular-nums whitespace-nowrap px-2.5 py-2 border-b border-rule align-top">
                      {op.latency_ms} ms
                    </td>
                    <td className="font-mono tabular-nums whitespace-nowrap px-2.5 py-2 border-b border-rule align-top">
                      {fmtBytes(op.wire_bytes ?? 0)}
                    </td>
                    <td className="font-mono tabular-nums whitespace-nowrap px-2.5 py-2 border-b border-rule align-top">
                      {op.evictions ?? 0}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
