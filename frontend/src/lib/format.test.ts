import { describe, expect, test } from "bun:test";
import type { OpRecord, StorageShardEntry } from "../api/types";
import { edgeLabelText, filterOps, filterShards, fmtBytes, trunc } from "./format";

describe("fmtBytes", () => {
  test("formats zero and non-positive values", () => {
    expect(fmtBytes(0)).toBe("0 B");
    expect(fmtBytes(-10)).toBe("0 B");
    expect(fmtBytes(null)).toBe("0 B");
  });

  test("formats binary units accurately", () => {
    expect(fmtBytes(512)).toBe("512 B");
    expect(fmtBytes(1024)).toBe("1 KiB");
    expect(fmtBytes(16 * 1024 * 1024)).toBe("16.0 MiB");
    expect(fmtBytes(512 * 1024 * 1024)).toBe("512 MiB");
    expect(fmtBytes(2.5 * 1024 * 1024 * 1024)).toBe("2.5 GiB");
  });
});

describe("trunc", () => {
  test("leaves short strings intact and adds ellipsis on overflow", () => {
    expect(trunc("worker-0", 12)).toBe("worker-0");
    expect(trunc("very-long-worker-hostname", 10)).toBe("very-lo...");
  });
});

describe("edgeLabelText", () => {
  test("formats online and offline edges", () => {
    expect(
      edgeLabelText({
        status: "offline",
        rtt_ms: 1.2,
        bandwidth_mb_s: 500,
        transport: "tcp",
      }),
    ).toBe("OFFLINE");

    expect(
      edgeLabelText({
        status: "online",
        rtt_ms: 0.4,
        bandwidth_mb_s: 1200,
        transport: "tcp",
      }),
    ).toBe("0.4 ms · 1200 MB/s · TCP");
  });
});

describe("filterShards", () => {
  const sample: StorageShardEntry[] = [
    {
      storage_id: 1,
      shape: [128, 64],
      dtype: "torch.float32",
      nbytes: 32768,
      placement: "Dim0Sharded",
      tier: "tier0",
      tiers: ["tier0"],
      session_id: "sess-a",
      owner_pid: 100,
      created_at: 1,
      source: "runtime",
      shards: [
        {
          worker_idx: 0,
          worker_name: "cuda-0",
          endpoint: "127.0.0.1:7701",
          backend: "cuda",
          shard_id: 10,
          start: 0,
          end: 64,
          rows: 64,
          shape: [64, 64],
          nbytes: 16384,
          tier: "tier0",
        },
      ],
    },
    {
      storage_id: 2,
      shape: [32, 32],
      dtype: "torch.float16",
      nbytes: 2048,
      placement: "Single",
      tier: "tier1",
      tiers: ["tier1"],
      session_id: "sess-b",
      owner_pid: 200,
      created_at: 2,
      source: "runtime",
      shards: [
        {
          worker_idx: 1,
          worker_name: "mps-1",
          endpoint: "127.0.0.1:7702",
          backend: "mps",
          shard_id: 20,
          start: 0,
          end: 32,
          rows: 32,
          shape: [32, 32],
          nbytes: 2048,
          tier: "tier1",
        },
      ],
    },
    {
      storage_id: 3,
      shape: [64, 64],
      dtype: "torch.bfloat16",
      nbytes: 8192,
      placement: "Single",
      tier: "tier2",
      tiers: ["tier2"],
      session_id: "sess-c",
      owner_pid: 300,
      created_at: 3,
      source: "worker",
      shards: [
        {
          worker_idx: 2,
          worker_name: "nvme-2",
          endpoint: "127.0.0.1:7703",
          backend: "cpu",
          shard_id: 30,
          start: 0,
          end: 64,
          rows: 64,
          shape: [64, 64],
          nbytes: 8192,
          tier: "tier2",
        },
      ],
    },
  ];

  test("filters by tier and search query across T0/T1/T2 bins", () => {
    expect(filterShards(sample, "all", "")).toHaveLength(3);
    expect(filterShards(sample, "tier1", "")).toHaveLength(1);
    expect(filterShards(sample, "tier2", "")).toHaveLength(1);
    expect(filterShards(sample, "tier2", "nvme-2")).toHaveLength(1);
    expect(filterShards(sample, "all", "cuda-0")).toHaveLength(1);
    expect(filterShards(sample, "tier0", "mps-1")).toHaveLength(0);
  });
});

describe("filterOps", () => {
  const sample: OpRecord[] = [
    {
      seq: 1,
      timestamp: 1,
      op: "mm",
      overload: "",
      full_op: "aten::mm",
      path: "native",
      latency_ms: 0.4,
      wire_bytes: 128,
      tx_bytes: 64,
      rx_bytes: 64,
      evictions: 0,
      input_shapes: ["[64, 64]", "[64, 32]"],
      output_shape: ["[64, 32]"],
      dtype: "float32",
      session_id: "sess-a",
      error: null,
    },
    {
      seq: 2,
      timestamp: 2,
      op: "linalg_svd",
      overload: "",
      full_op: "aten::_linalg_svd",
      path: "cpu_fallback",
      latency_ms: 4.1,
      wire_bytes: 8192,
      tx_bytes: 4096,
      rx_bytes: 4096,
      evictions: 1,
      input_shapes: ["[16, 16]"],
      output_shape: ["[16, 16]"],
      dtype: "float32",
      session_id: "sess-a",
      error: null,
    },
  ];

  test("filters by path and query", () => {
    expect(filterOps(sample, "all", "")).toHaveLength(2);
    expect(filterOps(sample, "native", "")).toHaveLength(1);
    expect(filterOps(sample, "cpu_fallback", "svd")).toHaveLength(1);
    expect(filterOps(sample, "native", "svd")).toHaveLength(0);
  });
});
