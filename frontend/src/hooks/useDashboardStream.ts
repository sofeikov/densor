import { useCallback, useEffect, useRef, useState } from "react";
import { fetchFullSnapshot } from "../api/client";
import type {
  ClusterResponse,
  HealthResponse,
  LiveStatusKind,
  OpsRecentResponse,
  PartialDashboardSnapshot,
  SessionsResponse,
  ShardsResponse,
} from "../api/types";

export interface DashboardStreamState {
  health: HealthResponse | null;
  cluster: ClusterResponse | null;
  shards: ShardsResponse | null;
  sessions: SessionsResponse | null;
  ops: OpsRecentResponse | null;
  pollMs: number;
  setPollMs: (ms: number) => void;
  pauseOps: boolean;
  togglePauseOps: () => void;
  liveStatus: { kind: LiveStatusKind; label: string };
  refreshAll: () => Promise<void>;
}

export function useDashboardStream(): DashboardStreamState {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [cluster, setCluster] = useState<ClusterResponse | null>(null);
  const [shards, setShards] = useState<ShardsResponse | null>(null);
  const [sessions, setSessions] = useState<SessionsResponse | null>(null);
  const [ops, setOps] = useState<OpsRecentResponse | null>(null);

  const [pollMs, setPollMs] = useState<number>(1500);
  const [pauseOps, setPauseOps] = useState<boolean>(false);
  const [liveStatus, setLiveStatus] = useState<{ kind: LiveStatusKind; label: string }>({
    kind: "live",
    label: "Connecting...",
  });

  const pauseOpsRef = useRef(pauseOps);
  pauseOpsRef.current = pauseOps;

  const pollMsRef = useRef(pollMs);
  pollMsRef.current = pollMs;

  const inFlightRef = useRef(false);

  const applySnapshot = useCallback((snap: PartialDashboardSnapshot | null | undefined) => {
    if (!snap) return;
    if (snap.health) setHealth(snap.health);
    if (snap.cluster) setCluster(snap.cluster);
    if (snap.shards) setShards(snap.shards);
    if (snap.sessions) setSessions(snap.sessions);
    if (!pauseOpsRef.current && snap.ops) setOps(snap.ops);
  }, []);

  const refreshAll = useCallback(async () => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    try {
      const snap = await fetchFullSnapshot(!pauseOpsRef.current);
      applySnapshot(snap);
      const timeStr = new Date().toLocaleTimeString();
      const paused = pollMsRef.current === 0;
      setLiveStatus({
        kind: paused ? "paused" : "live",
        label: `${paused ? "Paused · " : "Live · "}${timeStr}`,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setLiveStatus({ kind: "error", label: `Disconnected: ${msg}` });
    } finally {
      inFlightRef.current = false;
    }
  }, [applySnapshot]);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  useEffect(() => {
    if (pollMs <= 0) {
      setLiveStatus({ kind: "paused", label: "Stream paused" });
      return;
    }
    if (typeof window === "undefined" || typeof window.EventSource !== "function") {
      return;
    }

    const intervalSec = Math.max(0.25, pollMs / 1000).toFixed(2);
    const es = new window.EventSource(`/api/events?interval=${intervalSec}&ops_limit=150`);

    const onSnapshot = (ev: MessageEvent<string>) => {
      try {
        const snap = JSON.parse(ev.data) as PartialDashboardSnapshot;
        applySnapshot(snap);
        setLiveStatus({
          kind: "live",
          label: `SSE Live · ${new Date().toLocaleTimeString()}`,
        });
      } catch {
        // Ignore malformed frame
      }
    };

    es.addEventListener("snapshot", onSnapshot as EventListener);
    es.onerror = () => {
      setLiveStatus({ kind: "error", label: "Reconnecting SSE..." });
    };

    return () => {
      es.removeEventListener("snapshot", onSnapshot as EventListener);
      es.close();
    };
  }, [applySnapshot, pollMs]);

  const togglePauseOps = useCallback(() => {
    setPauseOps((prev) => {
      const next = !prev;
      pauseOpsRef.current = next;
      if (!next) {
        void refreshAll();
      }
      return next;
    });
  }, [refreshAll]);

  return {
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
  };
}
