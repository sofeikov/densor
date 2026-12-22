import type { TopologyEdge, TopologyGraph, TopologyNode } from "../api/types";
import { edgeLabelText } from "./format";

export interface PositionedNode {
  node: TopologyNode;
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface PositionedEdge {
  edge: TopologyEdge;
  kindClass: "online" | "degraded" | "offline" | "p2p";
  markerId: string;
  pathD: string;
  label: string;
  labelX: number;
  labelY: number;
  pillW: number;
  pillH: number;
}

export interface TopologyLayout {
  totalW: number;
  totalH: number;
  nodes: PositionedNode[];
  edges: PositionedEdge[];
}

export function computeTopologyLayout(topology: TopologyGraph | null | undefined): TopologyLayout | null {
  if (!topology || !Array.isArray(topology.nodes) || topology.nodes.length === 0) {
    return null;
  }

  const controllers: TopologyNode[] = [];
  const workers: TopologyNode[] = [];
  for (const n of topology.nodes) {
    if (n.kind === "controller") controllers.push(n);
    else workers.push(n);
  }
  if (controllers.length === 0) {
    controllers.push({
      id: "controller:local",
      kind: "controller",
      label: "Controller",
      subtitle: "densor:0",
      backend: "controller",
      status: "online",
      endpoint: null,
      metrics: {},
    });
  }

  const nodeW = 264;
  const ctrlH = 92;
  const wkH = 100;
  const gapY = 22;
  const padX = 28;
  const padY = 22;
  const rawEdges = topology.edges ?? [];
  const hasP2P = rawEdges.some((e) => e.kind === "p2p");
  const rightReserve = hasP2P ? 88 : 28;

  const useTwoWorkerCols = workers.length > 6;
  const colGapX = useTwoWorkerCols ? 210 : 280;
  const wkCols = useTwoWorkerCols ? 2 : 1;
  const wkRowsPerCol = useTwoWorkerCols ? Math.ceil(workers.length / 2) : Math.max(1, workers.length);

  const workersTotalH = wkRowsPerCol * wkH + Math.max(0, wkRowsPerCol - 1) * gapY;
  const ctrlsTotalH = controllers.length * ctrlH + Math.max(0, controllers.length - 1) * gapY;
  const innerH = Math.max(180, workersTotalH, ctrlsTotalH);
  const totalH = innerH + padY * 2;
  const totalW = padX + nodeW + colGapX + (wkCols === 2 ? nodeW + 170 + nodeW : nodeW) + rightReserve;

  const posById = new Map<string, PositionedNode>();
  const positionedNodes: PositionedNode[] = [];

  const ctrlStartY = padY + (innerH - ctrlsTotalH) / 2;
  controllers.forEach((cn, c) => {
    const box: PositionedNode = {
      node: cn,
      x: padX,
      y: ctrlStartY + c * (ctrlH + gapY),
      w: nodeW,
      h: ctrlH,
    };
    posById.set(cn.id, box);
    positionedNodes.push(box);
  });

  const wkStartX = padX + nodeW + colGapX;
  workers.forEach((wn, w) => {
    const colIdx = useTwoWorkerCols ? Math.floor(w / wkRowsPerCol) : 0;
    const rowIdx = useTwoWorkerCols ? w % wkRowsPerCol : w;
    const colCount = useTwoWorkerCols
      ? colIdx === 0
        ? wkRowsPerCol
        : Math.max(1, workers.length - wkRowsPerCol)
      : workers.length;
    const colH = colCount * wkH + Math.max(0, colCount - 1) * gapY;
    const colStartY = padY + (innerH - colH) / 2;
    const wx = wkStartX + colIdx * (nodeW + 170);
    const wy = colStartY + rowIdx * (wkH + gapY);
    const box: PositionedNode = {
      node: wn,
      x: wx,
      y: wy,
      w: nodeW,
      h: wkH,
    };
    posById.set(wn.id, box);
    positionedNodes.push(box);
  });

  const positionedEdges: PositionedEdge[] = [];
  for (const edge of rawEdges) {
    const src = posById.get(edge.source);
    const dst = posById.get(edge.target);
    if (!src || !dst) continue;

    const isOffline = edge.status === "offline";
    const isDegraded = edge.status === "degraded";
    const isP2P = edge.kind === "p2p";
    let pathD = "";
    let labelX = 0;
    let labelY = 0;

    if (isP2P) {
      const sx = src.x + src.w;
      const sy = src.y + src.h / 2;
      const dx = dst.x + dst.w;
      const dy = dst.y + dst.h / 2;
      const arcOffset = Math.max(46, Math.abs(dy - sy) * 0.28);
      const cx = Math.max(sx, dx) + arcOffset;
      pathD = `M ${sx} ${sy} C ${cx} ${sy}, ${cx} ${dy}, ${dx} ${dy}`;
      labelX = 0.125 * sx + 0.75 * cx + 0.125 * dx;
      labelY = (sy + dy) / 2;
    } else {
      const x1 = src.x + src.w;
      const y1 = src.y + src.h / 2;
      const x2 = dst.x;
      const y2 = dst.y + dst.h / 2;
      const dxSpan = (x2 - x1) * 0.48;
      pathD = `M ${x1} ${y1} C ${x1 + dxSpan} ${y1}, ${x2 - dxSpan} ${y2}, ${x2} ${y2}`;
      labelX = (x1 + x2) / 2;
      labelY = (y1 + y2) / 2;
    }

    const kindClass: "online" | "degraded" | "offline" | "p2p" = isP2P
      ? "p2p"
      : isDegraded
        ? "degraded"
        : isOffline
          ? "offline"
          : "online";
    const markerId = isP2P
      ? "topo-arrow-p2p"
      : isDegraded
        ? "topo-arrow-degraded"
        : isOffline
          ? "topo-arrow-offline"
          : "topo-arrow-online";
    const label = edgeLabelText(edge);
    const pillW = Math.max(76, label.length * 6.8 + 18);
    const pillH = 21;

    positionedEdges.push({
      edge,
      kindClass,
      markerId,
      pathD,
      label,
      labelX,
      labelY,
      pillW,
      pillH,
    });
  }

  return {
    totalW,
    totalH,
    nodes: positionedNodes,
    edges: positionedEdges,
  };
}
