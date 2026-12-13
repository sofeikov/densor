import type { SessionsResponse } from "../api/types";
import { fmtBytes } from "../lib/format";
import { Badge } from "./Badge";

export interface SessionsPanelProps {
  data: SessionsResponse | null;
  gcSummary: string | null;
  onRunGc: () => void;
}

export function SessionsPanel({ data, gcSummary, onRunGc }: SessionsPanelProps) {
  const sessions = data?.sessions ?? [];

  return (
    <section
      className="bg-bg-raised border border-rule rounded-xl shadow-card overflow-hidden"
      aria-labelledby="heading-sessions"
    >
      <div className="flex flex-wrap items-center gap-2.5 px-4 py-3 border-b border-rule bg-panel/55">
        <h2 id="heading-sessions" className="m-0 text-[15px] font-bold tracking-[-0.01em]">
          Active Sessions &amp; GC
        </h2>
        <span id="sessions-meta" className="font-mono text-xs text-muted tabular-nums">
          {sessions.length} active
        </span>
        <div className="ml-auto flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            id="btn-gc-panel"
            onClick={onRunGc}
            className="font-medium cursor-pointer inline-flex items-center gap-1.5 rounded-[7px] px-2.5 py-[5px] border bg-bad-soft border-bad/40 text-bad hover:brightness-95 transition-colors"
          >
            Run GC
          </button>
        </div>
      </div>

      <div className="px-4 py-3.5">
        <div id="sessions-list">
          {sessions.length === 0 ? (
            <div className="text-center py-[26px] px-4 text-muted text-[13px]">
              No active controller sessions.
            </div>
          ) : (
            sessions.map((s) => {
              const extra = s as Record<string, unknown>;
              const host = s.hostname || "worker";
              const pidText =
                s.pid !== null && s.pid !== undefined
                  ? String(s.pid)
                  : extra.owner_pid !== null && extra.owner_pid !== undefined
                    ? String(extra.owner_pid)
                    : "--";
              const uptimeText =
                s.uptime_s !== null && s.uptime_s !== undefined
                  ? `${Number(s.uptime_s).toFixed(1)}s`
                  : "--";
              const ttlText =
                s.lease_ttl_s !== null && s.lease_ttl_s !== undefined
                  ? `${s.lease_ttl_s}s`
                  : "--";
              const expiresText =
                s.expires_in_s !== null && s.expires_in_s !== undefined
                  ? `${Number(s.expires_in_s).toFixed(1)}s`
                  : "--";
              const allocText = fmtBytes(
                s.allocated_bytes ?? Number(extra.bytes ?? 0),
              );

              return (
                <div
                  key={s.session_id}
                  className="border border-rule rounded-lg px-3 py-[11px] bg-bg mb-2.5 last:mb-0"
                >
                  <div className="flex justify-between items-center gap-2 mb-2">
                    <strong
                      className="font-mono min-w-0 truncate"
                      title={s.session_id}
                    >
                      {s.session_id}
                    </strong>
                    <div className="shrink-0">
                      <Badge variant={s.is_local ? "cuda" : "hot"}>
                        {s.is_local ? "Controller" : "Remote Lease"}
                        {s.ephemeral ? " · Ephemeral" : ""}
                      </Badge>
                    </div>
                  </div>

                  <div className="grid grid-cols-3 gap-x-3 gap-y-2 pt-2 border-t border-rule font-mono text-[11px] tabular-nums">
                    <div className="col-span-2 min-w-0">
                      <span className="block text-muted text-[10px] uppercase">Host</span>
                      <span className="block truncate text-ink-soft" title={host}>
                        {host}
                      </span>
                    </div>
                    <div className="min-w-0">
                      <span className="block text-muted text-[10px] uppercase">PID</span>
                      <span className="block truncate text-ink-soft">{pidText}</span>
                    </div>

                    <div className="whitespace-nowrap">
                      <span className="block text-muted text-[10px] uppercase">Uptime</span>
                      <span className="text-ink-soft">{uptimeText}</span>
                    </div>
                    <div className="whitespace-nowrap">
                      <span className="block text-muted text-[10px] uppercase">Lease TTL</span>
                      <span className="text-ink-soft">{ttlText}</span>
                    </div>
                    <div className="whitespace-nowrap">
                      <span className="block text-muted text-[10px] uppercase">Expires</span>
                      <span className="text-ink-soft">{expiresText}</span>
                    </div>

                    <div className="whitespace-nowrap">
                      <span className="block text-muted text-[10px] uppercase">Storages</span>
                      <span className="text-ink-soft">{s.num_storages ?? "--"}</span>
                    </div>
                    <div className="whitespace-nowrap">
                      <span className="block text-muted text-[10px] uppercase">Shards</span>
                      <span className="text-ink-soft">{s.num_shards ?? 0}</span>
                    </div>
                    <div className="whitespace-nowrap">
                      <span className="block text-muted text-[10px] uppercase">Alloc</span>
                      <span className="text-ink-soft">{allocText}</span>
                    </div>
                  </div>
                </div>
              );
            })
          )}
        </div>

        <div
          id="gc-summary"
          className="font-mono text-xs text-muted mt-2.5 pt-2.5 border-t border-rule"
        >
          {gcSummary ?? (
            <>
              Manual GC flushes Python cycles, C++ <code>densor_deleter</code> frees, and worker
              VRAM caches.
            </>
          )}
        </div>
      </div>
    </section>
  );
}
