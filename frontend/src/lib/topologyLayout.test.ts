import { describe, expect, test } from "bun:test";
import type { TopologyGraph, TopologyNode } from "../api/types";
import { computeTopologyLayout } from "./topologyLayout";

describe("computeTopologyLayout", () => {
  test("returns null for empty or missing topology", () => {
    expect(computeTopologyLayout(null)).toBeNull();
    expect(computeTopologyLayout({ layout: "hub-and-spoke", nodes: [], edges: [] })).toBeNull();
  });

  test("injects default controller when only workers exist", () => {
    const graph: TopologyGraph = {
      layout: "hub-and-spoke",
      nodes: [
        {
          id: "worker:w0",
          kind: "worker",
          label: "w0",
          subtitle: "CPU",
          backend: "cpu",
          status: "online",
          endpoint: "127.0.0.1:7701",
          metrics: {},
        },
      ],
      edges: [],
    };
    const layout = computeTopologyLayout(graph);
    expect(layout).not.toBeNull();
    expect(layout?.nodes).toHaveLength(2);
    expect(layout?.nodes[0]?.node.kind).toBe("controller");
    expect(layout?.nodes[1]?.node.label).toBe("w0");
  });

  test("switches to two worker columns when more than 6 workers exist", () => {
    const nodes: TopologyNode[] = [
      {
        id: "controller:local",
        kind: "controller" as const,
        label: "Controller",
        subtitle: "densor:0",
        backend: "controller",
        status: "online",
        endpoint: null,
        metrics: {},
      },
      ...Array.from({ length: 7 }, (_, i): TopologyNode => ({
        id: `worker:w${i}`,
        kind: "worker" as const,
        label: `w${i}`,
        subtitle: "GPU",
        backend: "cuda",
        status: "online",
        endpoint: `127.0.0.1:${7701 + i}`,
        metrics: {},
      })),
    ];
    const layout = computeTopologyLayout({ layout: "hub-and-spoke", nodes, edges: [] });
    expect(layout).not.toBeNull();
    const workerNodes = layout!.nodes.filter((n) => n.node.kind === "worker");
    const uniqueXs = new Set(workerNodes.map((n) => n.x));
    expect(uniqueXs.size).toBe(2);
  });

  test("computes control and p2p edge geometry", () => {
    const graph: TopologyGraph = {
      layout: "mesh",
      nodes: [
        {
          id: "ctrl",
          kind: "controller",
          label: "Controller",
          subtitle: "densor:0",
          backend: "controller",
          status: "online",
          endpoint: null,
          metrics: {},
        },
        {
          id: "w0",
          kind: "worker",
          label: "w0",
          subtitle: "CUDA",
          backend: "cuda",
          status: "online",
          endpoint: "127.0.0.1:7701",
          metrics: {},
        },
        {
          id: "w1",
          kind: "worker",
          label: "w1",
          subtitle: "MPS",
          backend: "mps",
          status: "online",
          endpoint: "127.0.0.1:7702",
          metrics: {},
        },
      ],
      edges: [
        {
          id: "e-ctrl-w0",
          source: "ctrl",
          target: "w0",
          kind: "control",
          bidirectional: true,
          status: "online",
          rtt_ms: 0.5,
          bandwidth_mb_s: 1000,
          transport: "tcp",
        },
        {
          id: "e-p2p",
          source: "w0",
          target: "w1",
          kind: "p2p",
          bidirectional: true,
          status: "online",
          rtt_ms: 1.1,
          bandwidth_mb_s: 800,
          transport: "tcp",
        },
      ],
    };
    const layout = computeTopologyLayout(graph);
    expect(layout?.edges).toHaveLength(2);
    expect(layout?.edges[0]?.kindClass).toBe("online");
    expect(layout?.edges[1]?.kindClass).toBe("p2p");
    expect(layout?.edges[1]?.markerId).toBe("topo-arrow-p2p");
    expect(layout?.totalW).toBeGreaterThan(800);
  });
});
