import { useCallback, useState } from "react";
import { postGc, postProbe } from "./api/client";
import type {
  OpPathFilter,
  ProbeRequest,
  TierFilter,
  ToastState,
  TopologyNode,
} from "./api/types";
import { ActionBar } from "./components/ActionBar";
import { CurlPanel } from "./components/CurlPanel";
import { KpiGrid } from "./components/KpiGrid";
import { OpFeed } from "./components/OpFeed";
import { SessionsPanel } from "./components/SessionsPanel";
import { ShardsTable } from "./components/ShardsTable";
import { Topbar } from "./components/Topbar";
import { TopologyGraph } from "./components/TopologyGraph";
import { WorkerGrid } from "./components/WorkerGrid";
import { useDashboardStream } from "./hooks/useDashboardStream";
import { useTheme } from "./hooks/useTheme";

export function App() {
  const { theme, toggleTheme } = useTheme();
  const {
    health,
    cluster,
    shards,
    sessions,
    ops,
    pollMs,
    setPollMs,
    pauseOps,
    togglePauseOps,
    liveStatus,
    refreshAll,
  } = useDashboardStream();

  const [toast, setToast] = useState<ToastState>({ message: "Ready", kind: "" });
  const [gcSummary, setGcSummary] = useState<string | null>(null);
  const [selectedWorker, setSelectedWorker] = useState<string | null>(null);
  const [shardTier, setShardTier] = useState<TierFilter>("all");
  const [shardQuery, setShardQuery] = useState<string>("");
  const [opPath, setOpPath] = useState<OpPathFilter>("all");
  const [opQuery, setOpQuery] = useState<string>("");

  const enableProbe = health ? Boolean(health.enable_probe) : true;

  const handleSelectTopologyNode = useCallback(
    (nodeInfo: Pick<TopologyNode, "kind" | "label">) => {
      const next =
        nodeInfo.kind === "controller"
          ? null
          : selectedWorker === nodeInfo.label
            ? null
            : nodeInfo.label;
      setSelectedWorker(next);
      setShardQuery(next ?? "");
    },
    [selectedWorker],
  );

  const handleShardSearchChange = useCallback((q: string) => {
    setShardQuery(q);
    if (!q) {
      setSelectedWorker(null);
    }
  }, []);

  const handleRunProbe = useCallback(
    async (action: ProbeRequest["action"], sizeMb = 16) => {
      setToast({ message: `Running ${action}...`, kind: "" });
      try {
        const res = await postProbe({ action, size_mb: sizeMb });
        setToast({ message: res.message || `${action} ok`, kind: "ok" });
        await refreshAll();
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setToast({ message: `Probe error: ${msg}`, kind: "err" });
      }
    },
    [refreshAll],
  );

  const handleRunGc = useCallback(async () => {
    setToast({ message: "Running GC + empty_cache...", kind: "" });
    try {
      const res = await postGc({ empty_cache: true, release_demo: true, session_id: null });
      const summary = `GC freed ${res.freed_shards ?? 0} runtime + ${
        res.worker_freed_shards ?? 0
      } worker shards · remaining: ${res.remaining_storages ?? 0}`;
      setToast({ message: summary, kind: "ok" });
      setGcSummary(`${summary} (${new Date().toLocaleTimeString()})`);
      await refreshAll();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setToast({ message: `GC failed: ${msg}`, kind: "err" });
    }
  }, [refreshAll]);

  const handleCopyCurl = useCallback(async (cmd: string) => {
    if (navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(cmd);
        setToast({ message: "Copied curl command", kind: "ok" });
      } catch {
        setToast({ message: "Clipboard copy failed", kind: "err" });
      }
    }
  }, []);

  const clusterMeta = cluster
    ? `mode=${cluster.mode || "cluster"} · health=${cluster.unified?.cluster_health || "healthy"} · updated ${new Date(
        (cluster.timestamp || Date.now() / 1000) * 1000,
      ).toLocaleTimeString()}`
    : "--";
  const degradedCount = Number(cluster?.unified?.degraded_nodes ?? 0);
  const recentEvents = cluster?.events ?? [];
  const latestEvent = recentEvents.length > 0 ? recentEvents[0] : null;

  return (
    <>
      <Topbar
        liveStatus={liveStatus}
        pollMs={pollMs}
        onPollMsChange={setPollMs}
        onRefresh={() => void refreshAll()}
        theme={theme}
        onToggleTheme={toggleTheme}
      />

      <main className="max-w-[1440px] mx-auto px-5 pt-[18px] pb-11 flex flex-col gap-[18px]">
        <ActionBar
          enableProbe={enableProbe}
          toast={toast}
          onRunProbe={(action, sizeMb) => void handleRunProbe(action, sizeMb)}
          onRunGc={() => void handleRunGc()}
        />

        {(degradedCount > 0 || (latestEvent && latestEvent.kind === "rejoined")) && (
          <div
            id="cluster-health-banner"
            className={`rounded-[10px] border px-4 py-2.5 font-mono text-xs flex flex-wrap items-center justify-between gap-2 ${
              degradedCount > 0
                ? "border-warn/50 bg-warn-soft/35 text-warn"
                : "border-good/40 bg-good-soft/30 text-good"
            }`}
          >
            <span>
              {degradedCount > 0
                ? `DEGRADED MODE: ${cluster?.unified?.active_nodes ?? 0}/${
                    cluster?.unified?.configured_nodes ?? 0
                  } nodes online — auto-reconnecting sleeping/unreachable workers.`
                : `HOT REJOIN: ${latestEvent?.worker_name} (${latestEvent?.endpoint}) rejoined the cluster.`}
            </span>
            {latestEvent && (
              <span className="text-[11px] text-muted tabular-nums">
                Latest: {latestEvent.worker_name} → {latestEvent.kind} ({latestEvent.reason || "ok"})
              </span>
            )}
          </div>
        )}

        <KpiGrid cluster={cluster} ops={ops} />

        <section
          className="bg-bg-raised border border-rule rounded-xl shadow-card overflow-hidden"
          aria-labelledby="heading-cluster"
        >
          <div className="flex flex-wrap items-center gap-2.5 px-4 py-3 border-b border-rule bg-panel/55">
            <h2 id="heading-cluster" className="m-0 text-[15px] font-bold tracking-[-0.01em]">
              Cluster Topology, Worker Config &amp; Memory Tiers
            </h2>
            <span id="cluster-mode-meta" className="font-mono text-xs text-muted">
              {clusterMeta}
            </span>
            <div className="ml-auto flex flex-wrap items-center gap-1.5">
              <span id="topo-hint" className="font-mono text-[11px] text-muted">
                Parallel RPC · T0 VRAM / T1 RAM / T2 NVMe bins · Click worker to filter shards
              </span>
            </div>
          </div>

          <div className="px-4 py-3.5">
            <TopologyGraph
              topology={cluster?.topology}
              selectedWorkerName={selectedWorker}
              onSelectNode={handleSelectTopologyNode}
            />
            <WorkerGrid workers={cluster?.workers ?? []} />
          </div>
        </section>

        <ShardsTable
          data={shards}
          tierFilter={shardTier}
          onTierFilterChange={setShardTier}
          searchQuery={shardQuery}
          onSearchQueryChange={handleShardSearchChange}
        />

        <div className="grid grid-cols-1 min-[1041px]:grid-cols-[minmax(0,1.8fr)_minmax(300px,1fr)] gap-4 items-start">
          <OpFeed
            data={ops}
            opPath={opPath}
            onOpPathChange={setOpPath}
            searchQuery={opQuery}
            onSearchQueryChange={setOpQuery}
            pauseOps={pauseOps}
            onTogglePauseOps={togglePauseOps}
          />
          <SessionsPanel
            data={sessions}
            gcSummary={gcSummary}
            onRunGc={() => void handleRunGc()}
          />
        </div>

        <CurlPanel onCopy={(cmd) => void handleCopyCurl(cmd)} />
      </main>
    </>
  );
}
