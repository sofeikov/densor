import type { WorkerInfo } from "../api/types";
import { fmtBytes } from "../lib/format";
import { Badge, backendBadgeVariant } from "./Badge";

export interface WorkerGridProps {
  workers: readonly WorkerInfo[];
}

export function WorkerGrid({ workers }: WorkerGridProps) {
  if (workers.length === 0) {
    return (
      <div id="workers-grid" className="grid grid-cols-1 gap-3">
        <div className="text-center py-[26px] px-4 text-muted text-[13px]">
          No workers configured.
        </div>
      </div>
    );
  }

  return (
    <div
      id="workers-grid"
      className="grid gap-3 grid-cols-[repeat(auto-fit,minmax(340px,1fr))]"
    >
      {workers.map((wk) => {
        const isDegraded = wk.status === "degraded";
        const isOffline = wk.status === "offline";
        const isUnavailable = isOffline || isDegraded;
        const backend = String(wk.backend || "cpu").toLowerCase();
        const t0Used = Number(wk.tier0_used_bytes ?? 0);
        const t0Tot = Number(wk.tier0_total_bytes ?? 0);
        const t1Used = Number(wk.tier1_used_bytes ?? 0);
        const t1Tot = Number(wk.tier1_total_bytes ?? 0);
        const t2Used = Number(wk.tier2_used_bytes ?? 0);
        const t2Tot = Number(wk.tier2_total_bytes ?? 0);
        const tier2Enabled = Boolean(wk.tier2_enabled) || t2Tot > 0 || t2Used > 0;
        const usedTotal = Math.max(1, t0Used + t1Used + t2Used);
        const pctT0 = Math.min(100, (t0Used * 100) / usedTotal).toFixed(2);
        const pctT1 = Math.min(100 - Number(pctT0), (t1Used * 100) / usedTotal).toFixed(2);
        const pctT2 = Math.min(100 - Number(pctT0) - Number(pctT1), (t2Used * 100) / usedTotal).toFixed(2);
        const capOrOff = (val: number | null | undefined, offLabel: string) =>
          val !== null && val !== undefined ? fmtBytes(val) : offLabel;

        const rttText =
          wk.rtt_ms !== undefined && wk.rtt_ms !== null ? `${wk.rtt_ms} ms` : "--";
        const bwText =
          wk.bandwidth_mb_s !== undefined && wk.bandwidth_mb_s !== null
            ? `${wk.bandwidth_mb_s} MB/s`
            : "--";
        const hostRam =
          Number(wk.host_ram_total_bytes ?? 0) > 0
            ? `${fmtBytes(wk.host_ram_used_bytes ?? 0)} / ${fmtBytes(wk.host_ram_total_bytes)}`
            : "--";
        const driverText =
          backend === "mps" && Number(wk.ioreg_in_use_bytes ?? 0) > 0
            ? `io:${fmtBytes(wk.ioreg_in_use_bytes)}`
            : fmtBytes(wk.driver_vram_bytes ?? 0);

        const t0ColorClass =
          backend === "cuda" ? "bg-good" : backend === "mps" ? "bg-np" : "bg-hot";

        return (
          <article
            key={`${wk.name}-${wk.endpoint}`}
            className={`rounded-[10px] p-3.5 flex flex-col gap-2.5 border ${
              isDegraded
                ? "border-warn/50 bg-warn-soft/25"
                : isOffline
                  ? "border-bad/45 bg-bad-soft/25"
                  : "border-rule bg-bg"
            }`}
          >
            <div className="flex items-start justify-between gap-2">
              <div>
                <div className="font-bold text-[15px] flex items-center gap-2">
                  <span>{wk.name}</span>
                  <Badge variant={backendBadgeVariant(backend, isOffline, isDegraded)}>
                    {isDegraded ? "DEGRADED" : backend.toUpperCase()}
                  </Badge>
                  {tier2Enabled && <Badge variant="warn">Tier-2 NVMe</Badge>}
                  {Number(wk.evictions ?? 0) > 0 && (
                    <Badge variant="warn">ev:{wk.evictions}</Badge>
                  )}
                </div>
                <div className="text-xs text-muted font-mono mt-0.5">
                  {wk.device_name || "Unknown"} · {wk.endpoint || ""}
                  {wk.pid ? ` · PID ${wk.pid}` : ""}
                </div>
              </div>

              <div className="text-right font-mono text-xs shrink-0 whitespace-nowrap tabular-nums">
                <div>
                  RTT: <strong>{rttText}</strong>
                </div>
                <div className="text-muted">BW: {bwText}</div>
              </div>
            </div>

            {isUnavailable ? (
              <div className={`font-mono text-xs ${isDegraded ? "text-warn" : "text-bad"}`}>
                <div>
                  {isDegraded ? "Degraded" : "Offline"}: {wk.error || "unreachable"}
                </div>
                {isDegraded && (
                  <div className="text-[11px] text-muted mt-1 tabular-nums">
                    Retry attempt #{wk.reconnect_attempts ?? 0}
                    {wk.next_retry_in_s !== null && wk.next_retry_in_s !== undefined && wk.next_retry_in_s > 0
                      ? ` · next probe in ${wk.next_retry_in_s.toFixed(1)}s`
                      : " · reconnecting..."}
                    {Number(wk.reconnect_count ?? 0) > 0
                      ? ` · prior reconnects: ${wk.reconnect_count}`
                      : ""}
                  </div>
                )}
              </div>
            ) : (
              <>
                <div className="flex flex-col gap-[5px]">
                  <div className="flex justify-between gap-2 font-mono text-xs tabular-nums">
                    <span className="whitespace-nowrap">
                      Tier-0 VRAM: <strong>{fmtBytes(t0Used)}</strong> / {fmtBytes(t0Tot)}
                    </span>
                    <span className="whitespace-nowrap">
                      Util: <strong>{wk.util_gpu ?? 0}%</strong>
                    </span>
                  </div>

                  <div
                    className="h-3.5 rounded-[7px] bg-panel border border-rule-strong overflow-hidden flex"
                    title="Per-tier resident usage binning: Tier-0 VRAM + Tier-1 Pinned RAM + Tier-2 NVMe mmap"
                  >
                    <div
                      className={`h-full transition-[width] duration-[250ms] ease-out ${t0ColorClass}`}
                      style={{ width: `${pctT0}%` }}
                    />
                    <div
                      className="h-full bg-[#8b5cf6] transition-[width] duration-[250ms] ease-out"
                      style={{ width: `${pctT1}%` }}
                    />
                    {tier2Enabled && (
                      <div
                        className="h-full bg-[#f59e0b] transition-[width] duration-[250ms] ease-out"
                        style={{ width: `${pctT2}%` }}
                      />
                    )}
                  </div>

                  <div className="flex flex-wrap gap-2.5 font-mono text-[11px] text-muted">
                    <span>
                      <span
                        className={`inline-block w-[9px] h-[9px] rounded-[2px] mr-1 align-middle ${t0ColorClass}`}
                      />
                      Tier-0 VRAM ({fmtBytes(t0Used)})
                    </span>
                    <span>
                      <span className="inline-block w-[9px] h-[9px] rounded-[2px] mr-1 align-middle bg-[#8b5cf6]" />
                      Tier-1 Pinned RAM ({fmtBytes(t1Used)}
                      {t1Tot > 0 ? ` / ${fmtBytes(t1Tot)}` : ""})
                    </span>
                    <span>
                      <span className="inline-block w-[9px] h-[9px] rounded-[2px] mr-1 align-middle bg-[#f59e0b]" />
                      Tier-2 NVMe (
                      {tier2Enabled
                        ? `${fmtBytes(t2Used)}${t2Tot > 0 ? ` / ${fmtBytes(t2Tot)}` : ""} · ${wk.tier2_shards ?? 0} sh`
                        : "disabled"}
                      )
                    </span>
                  </div>

                  <div className="flex flex-wrap gap-x-3 gap-y-1 font-mono text-[10px] text-muted">
                    <span>VRAM cap: {capOrOff(wk.vram_budget_bytes, "auto/off")}</span>
                    <span>RAM cap: {capOrOff(wk.ram_budget_bytes, "auto/off")}</span>
                    <span>
                      NVMe cap: {tier2Enabled ? capOrOff(wk.nvme_budget_bytes, "unbounded") : "off"}
                    </span>
                    <span>NVMe cache: {wk.nvme_cache_dir || "disabled"}</span>
                    {tier2Enabled && (
                      <span>
                        spills {wk.tier2_spills ?? 0} · promos {wk.tier2_promotions ?? 0} · prefetch{" "}
                        {wk.tier2_prefetches ?? 0}
                      </span>
                    )}
                  </div>
                </div>

                <div className="grid grid-cols-3 gap-1.5 pt-1 border-t border-rule font-mono text-[11px] tabular-nums">
                  <div>
                    <span className="block text-muted text-[10px] uppercase">Torch Alloc</span>
                    {fmtBytes(wk.torch_allocated_bytes ?? 0)}
                  </div>
                  <div>
                    <span className="block text-muted text-[10px] uppercase">
                      Shards ({wk.num_shards ?? 0})
                    </span>
                    {fmtBytes(wk.shard_bytes ?? 0)}
                  </div>
                  <div>
                    <span className="block text-muted text-[10px] uppercase">Driver / IO</span>
                    {driverText}
                  </div>
                  <div>
                    <span className="block text-muted text-[10px] uppercase">Host RAM</span>
                    {hostRam}
                  </div>
                  <div>
                    <span className="block text-muted text-[10px] uppercase">Evictions</span>
                    {wk.evictions ?? 0}
                  </div>
                  <div>
                    <span className="block text-muted text-[10px] uppercase">Source</span>
                    {wk.telemetry_source || backend}
                  </div>
                </div>
              </>
            )}
          </article>
        );
      })}
    </div>
  );
}
