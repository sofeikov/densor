import type { TopologyGraph as TopologyGraphModel, TopologyNode } from "../api/types";
import { fmtBytes, trunc } from "../lib/format";
import { computeTopologyLayout } from "../lib/topologyLayout";

export interface TopologyGraphProps {
  topology: TopologyGraphModel | null | undefined;
  selectedWorkerName: string | null;
  onSelectNode?: (node: Pick<TopologyNode, "kind" | "label">) => void;
}

export function TopologyGraph({
  topology,
  selectedWorkerName,
  onSelectNode,
}: TopologyGraphProps) {
  const layout = computeTopologyLayout(topology);

  if (!layout) {
    return (
      <div className="p-3 mb-3.5 border border-dashed border-rule-strong rounded-[10px] bg-code-bg overflow-x-auto">
        <div className="text-center py-6 px-4 text-muted text-[13px]">
          {topology ? "No topology nodes discovered yet." : "Loading cluster topology..."}
        </div>
      </div>
    );
  }

  return (
    <div
      id="topo-canvas"
      className="p-3 mb-3.5 border border-dashed border-rule-strong rounded-[10px] bg-code-bg overflow-x-auto"
    >
      <svg
        className="block w-full max-w-[1040px] min-w-[560px] h-auto mx-auto"
        viewBox={`0 0 ${layout.totalW} ${layout.totalH}`}
        role="img"
        aria-label="Cluster Topology Graph"
      >
        <defs>
          {(["online", "degraded", "offline", "p2p"] as const).map((kind) => (
            <marker
              key={kind}
              id={`topo-arrow-${kind}`}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.5 L 9 5 L 0 8.5 z" className={`topo-arrow-fill ${kind}`} />
            </marker>
          ))}
        </defs>

        {layout.edges.map((e) => (
          <g key={e.edge.id} className="topo-edge-group">
            <path
              d={e.pathD}
              className={`topo-edge ${e.kindClass}`}
              markerEnd={`url(#${e.markerId})`}
              markerStart={e.edge.bidirectional ? `url(#${e.markerId})` : undefined}
            />
            <rect
              x={e.labelX - e.pillW / 2}
              y={e.labelY - e.pillH / 2}
              width={e.pillW}
              height={e.pillH}
              rx={6}
              className={`topo-edge-pill ${e.kindClass}`}
            />
            <text
              x={e.labelX}
              y={e.labelY + 3.5}
              textAnchor="middle"
              className={`topo-edge-text ${e.kindClass}`}
            >
              {e.label}
            </text>
          </g>
        ))}

        {layout.nodes.map(({ node, x, y, w, h }) => {
          const m = (node.metrics ?? {}) as Record<string, unknown>;
          const isCtrl = node.kind === "controller";
          const isDegraded = node.status === "degraded";
          const isOff = node.status === "offline";
          const isUnavailable = isOff || isDegraded;
          const backend = String(node.backend || "cpu").toLowerCase();
          const roleClass = isCtrl ? "controller" : isDegraded ? "degraded" : isOff ? "offline" : backend;
          const isSelected = !isCtrl && selectedWorkerName === node.label;

          const tagText = isCtrl ? "PYTHON" : isDegraded ? "DEGRADED" : backend.toUpperCase();
          const tagW = Math.max(44, tagText.length * 6.8 + 14);

          const barX = x + 14;
          const barY = y + 76;
          const barW = w - 28;
          const barH = 8;
          const t0U = Number(m.tier0_used_bytes ?? 0);
          const t1U = Number(m.tier1_used_bytes ?? 0);
          const t2U = Number(m.tier2_used_bytes ?? 0);
          const t2T = Number(m.tier2_total_bytes ?? 0);
          const denom = Math.max(1, t0U + t1U + t2U);
          const wT0 = Math.min(barW, Math.max(0, (t0U / denom) * barW));
          const wT1 = Math.min(barW - wT0, Math.max(0, (t1U / denom) * barW));
          const wT2 = Math.min(barW - wT0 - wT1, Math.max(0, (t2U / denom) * barW));

          const evictions = Number(m.evictions ?? 0);
          const tier2Txt = t2U > 0 || t2T > 0 ? ` · T2 ${fmtBytes(t2U)}` : "";
          const shardsTxt = `${Number(m.num_shards ?? 0)} shards · util ${Number(m.util_gpu ?? 0)}%${
            evictions > 0 ? ` · ev:${evictions}` : ""
          }${tier2Txt}`;
          const ctrlMeta = `${Number(m.num_storages ?? 0)} tensors · ${fmtBytes(
            Number(m.allocated_bytes ?? 0),
          )} · ${Number(m.op_count ?? 0)} ops`;

          return (
            <g
              key={node.id}
              className={`topo-node-group${onSelectNode ? " clickable" : ""}`}
              role={onSelectNode ? "button" : undefined}
              tabIndex={onSelectNode ? 0 : undefined}
              onClick={
                onSelectNode
                  ? () => onSelectNode({ kind: node.kind, label: node.label })
                  : undefined
              }
              onKeyDown={
                onSelectNode
                  ? (ev) => {
                      if (ev.key === "Enter" || ev.key === " ") {
                        ev.preventDefault();
                        onSelectNode({ kind: node.kind, label: node.label });
                      }
                    }
                  : undefined
              }
            >
              <rect
                x={x}
                y={y}
                width={w}
                height={h}
                rx={10}
                className={`topo-node-card ${roleClass}${isSelected ? " selected" : ""}`}
              />
              <circle cx={x + 16} cy={y + 22} r={4.5} className={`topo-dot ${roleClass}`} />
              <text x={x + 28} y={y + 26} className="topo-node-title">
                {trunc(node.label, 21)}
              </text>

              <rect
                x={x + w - tagW - 12}
                y={y + 12}
                width={tagW}
                height={19}
                rx={5}
                className={`topo-badge-bg ${roleClass}`}
              />
              <text
                x={x + w - 12 - tagW / 2}
                y={y + 24.5}
                textAnchor="middle"
                className={`topo-badge-txt ${roleClass}`}
              >
                {tagText}
              </text>

              <text x={x + 14} y={y + 45} className="topo-node-sub">
                {trunc(node.subtitle ?? "", 34)}
              </text>

              {isCtrl ? (
                <text x={x + 14} y={y + 69} className="topo-node-meta">
                  {trunc(ctrlMeta, 36)}
                </text>
              ) : isUnavailable ? (
                <>
                  <text x={x + 14} y={y + 66} className="topo-node-meta">
                    {trunc(node.endpoint || "unreachable", 34)}
                  </text>
                  <text
                    x={x + 14}
                    y={y + 84}
                    className={`topo-node-meta ${isDegraded ? "degraded" : "offline"}`}
                  >
                    {isDegraded ? "Degraded (reconnecting)" : "Offline"}
                  </text>
                </>
              ) : (
                <>
                  <text x={x + 14} y={y + 64} className="topo-node-meta">
                    {trunc(`${node.endpoint || ""} · ${shardsTxt}`, 36)}
                  </text>
                  <rect
                    x={barX}
                    y={barY}
                    width={barW}
                    height={barH}
                    rx={4}
                    className="topo-mem-track"
                  />
                  {wT0 > 0 && (
                    <rect
                      x={barX}
                      y={barY}
                      width={Number(wT0.toFixed(1))}
                      height={barH}
                      rx={4}
                      className={`topo-mem-t0 ${backend}`}
                    />
                  )}
                  {wT1 > 0 && (
                    <rect
                      x={Number((barX + wT0).toFixed(1))}
                      y={barY}
                      width={Number(wT1.toFixed(1))}
                      height={barH}
                      rx={3}
                      className="topo-mem-t1"
                    />
                  )}
                  {wT2 > 0 && (
                    <rect
                      x={Number((barX + wT0 + wT1).toFixed(1))}
                      y={barY}
                      width={Number(wT2.toFixed(1))}
                      height={barH}
                      rx={3}
                      className="topo-mem-t2"
                    />
                  )}
                </>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
