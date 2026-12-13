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
        <span id="sessions-meta" className="font-mono text-xs text-muted">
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
            sessions.map((s) => (
              <div
                key={s.session_id}
                className="border border-rule rounded-lg px-3 py-[11px] bg-bg mb-2.5 last:mb-0"
              >
                <div className="flex justify-between items-center gap-2 mb-1.5">
                  <strong className="font-mono">{s.session_id}</strong>
                  <Badge variant={s.is_local ? "cuda" : "hot"}>
                    {s.is_local ? "Controller" : "Remote Lease"}
                    {s.ephemeral ? " · Ephemeral" : ""}
                  </Badge>
                </div>

                <div className="font-mono text-xs text-muted">
                  <div>
                    PID: {s.pid ?? (s as Record<string, unknown>).owner_pid?.toString() ?? "--"} ·
                    Host: {s.hostname || "worker"}
                    {s.uptime_s !== undefined && s.uptime_s !== null ? ` · Up ${s.uptime_s}s` : ""}
                    {s.lease_ttl_s !== undefined && s.lease_ttl_s !== null
                      ? ` · TTL: ${s.lease_ttl_s}s`
                      : ""}
                    {s.expires_in_s !== undefined && s.expires_in_s !== null
                      ? ` · Expires: ${s.expires_in_s}s`
                      : ""}
                  </div>
                  <div>
                    Storages: {s.num_storages ?? "--"} · Shards: {s.num_shards ?? 0} · Alloc:{" "}
                    {fmtBytes(
                      s.allocated_bytes ?? Number((s as Record<string, unknown>).bytes ?? 0),
                    )}
                  </div>
                </div>
              </div>
            ))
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
