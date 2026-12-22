# Design Doc 0010: Direct Worker-to-Worker P2P Mesh & Ring Collectives

- **Issue:** [#10 — Direct worker-to-worker (P2P) mesh & ring collectives](https://github.com/sofeikov/densor/issues/10)
- **Milestone:** [#8 — Lazy Graph Fusion, Prefetching & P2P Data Plane](https://github.com/sofeikov/densor/issues/8)
- **Status:** Accepted (Implemented in [#10](https://github.com/sofeikov/densor/issues/10))
- **Stacked on:** [#11 — Native data-plane transport, pinned staging, wire codecs](0011-native-transport-pinned-staging-wire-compression.md)

---

## 1. Problem & Motivation

In v0.1/v0.2, cross-worker tensor movement is hub-and-spoke through the controller process:

- `aten::mm` gathers a sharded RHS `B` onto the controller (`_gather_cpu_tensor`) and re-sends it to every worker.
- `MM_PARTIAL` and multi-shard reductions gather per-worker partials onto the controller, sum on CPU, and scatter the result back.
- `aten::_copy_from` between two `densor` tensors with different worker placements falls back to controller `GET`/`PUT` payloads.

Over Wi-Fi/Tailscale this doubles latency, saturates the controller uplink, and materializes full tensors in controller memory. Issue #11 provides the native framing/staging/wire-codec data plane; this document adds the topology, peer mesh, and collective primitives on top so large tensors never traverse the controller.

Acceptance criterion: `ALL_REDUCE`, `ALL_GATHER`, and cross-worker resharding transfer **0 tensor payload bytes through the controller process**.

---

## 2. Goals & Non-Goals

### Goals

- Distribute a controller-owned peer topology map to all workers and maintain authenticated direct TCP links between workers.
- Add worker RPC primitives `P2P_CONFIGURE`, `SEND_SHARD`, `RECV_SHARD`, `ALL_GATHER`, `ALL_REDUCE`, and `REDUCE_SCATTER` with tiny controller schedules and zero controller tensor payloads.
- Reuse the issue #11 `!QQ` framing, `densor._net` GIL-free `send_frame_fd`/`recv_frame_fd`, pooled pinned staging buffers, and lossless LZ4 wire codec.
- Route cross-worker `copy_`/reshard, `aten::mm` RHS broadcast, `MM_PARTIAL` partial sums, and multi-shard reductions through P2P where layouts permit, preserving controller fallback for unsupported layouts or legacy workers.
- Preserve async pipeline FIFO ordering, `BATCH` behavior, session leases, Tier-0/Tier-1/Tier-2 eviction, and deferred error propagation.
- Handle transfers larger than a worker's memory budget and larger than the staging pool by streaming bounded chunks while source/destination shards spill to Tier-1/Tier-2.

### Non-Goals

- NAT traversal, relay servers, or TLS. Workers assume direct reachability over LAN, Tailscale, or SSH tunnels; operators can supply explicit advertised peer addresses. A shared-secret handshake rejects unauthenticated peers.
- Arbitrary strided/transposed cross-worker resharding. Contiguous/row-slice views and dtype conversion are supported directly; unsupported layouts fall back to the controller path.
- Replacing the controller as coordinator or changing existing controller `PUT`/`GET`/CPU materialization semantics.
- Lossy wire dtype casting for reductions by default (raw or lossless LZ4 only unless explicitly enabled).

---

## 3. Architecture & Wire Design

### 3.1 Topology distribution (`P2P_CONFIGURE`)

The controller derives a `TopologyMap` from configured worker endpoints:

```json
{
  "epoch": 3,
  "topology_id": "hex-controller-topology-id",
  "token": "hex-shared-secret",
  "self_id": 0,
  "self_name": "worker-a",
  "peers": [
    {"id": 1, "name": "worker-b", "host": "10.0.0.2", "port": 7701}
  ],
  "chunk_bytes": 4194304,
  "timeout_s": 60.0
}
```

`P2P_CONFIGURE` is a tiny JSON RPC (<~1 KB for small clusters) sent to every worker in parallel on cluster connect and on topology refresh. Endpoint selection follows strict precedence: explicit controller `p2p_host`/`p2p_port` > non-wildcard worker `advertise_host`/`advertise_port` > control `host`/`port`. `run_worker` resolves `advertise_port` after socket bind (supporting `--port 0`) and never defaults `advertise_host` to wildcard addresses (`0.0.0.0`, `::`, `""`). Workers reject non-monotonic/stale epochs and conflicting `P2P_CONFIGURE` requests from a second controller topology while another topology has active P2P jobs. Workers return their effective peer endpoint and `topology_id` in `INFO` / `P2P_STATUS`.

The `densor/p2p/` package is structured into focused modules:

- `densor/p2p/config.py`: environment/config resolvers (`resolve_p2p_chunk_bytes`, `resolve_p2p_timeout_s`, `resolve_p2p_algo`, `p2p_disabled`) and `_CollectiveGeometry` validation (including rejecting duplicate rank IDs).
- `densor/p2p/jobs.py`: `P2PJob`, `P2PJobFuture`, job registry, `launch_p2p_job`, bounded-slice `wait_p2p_jobs`, `abort_p2p_jobs`, session-expiration abort cleanup, and thread join on worker close.
- `densor/p2p/links.py`: `PeerLink` and `PeerTable` persistent authenticated TCP links, handshake rejection (`PEER_HELLO_ACK {ok: false}`), per-`(peer_id, conn_epoch)` inbound socket tracking, and non-blocking frame demultiplexing.
- `densor/p2p/executors.py`: ring `ALL_GATHER`, `ALL_REDUCE`, `REDUCE_SCATTER`, `SEND_SHARD`, `RECV_SHARD`, sharing `_all_gather_phase()` and `_reduce_scatter_phase()`, plus `float32` scratch accumulation for `float16`/`bfloat16` reductions with atomic output commit.
- `densor/p2p/controller.py`: `ControllerP2P` (topology distribution, bounded `P2P_WAIT` polling with fail-fast abort) and `rows_for_row_shards`.
- `densor/p2p/__init__.py`: public/internal package re-exports.

Each worker keeps a `PeerTable` / `PeerLink` layer:

- One persistent directional TCP stream per ordered pair (`self -> peer`), dialed lazily and warmed in the background.
- On connect, sender sends `PEER_HELLO {epoch, from_id, from_name, token, capabilities}` on frame 0; unconfigured workers (`epoch <= 0` or empty token) or invalid handshakes receive `PEER_HELLO_ACK {ok: false, error}` and are closed. Valid peers receive `PEER_HELLO_ACK {ok: true, epoch, self_id, self_name, capabilities}`.
- Inbound sockets are tracked per `(peer_id, conn_epoch)`; old-epoch inbound sockets are shut down on reconfiguration and closed by the thread that serves them, and stale-epoch frames or disconnects never abort new-epoch jobs.
- `PeerTable.deliver()` / `P2PJob.put_frame()` never block the inbound socket reader: `ABORT` frames are processed immediately, late frames for already-aborted jobs are silently dropped without closing the shared peer link, and queue overflows fast-abort only the affected job.
- Peer links are independent of controller connections: workers continue serving controller RPCs on their existing listener using a frame-0 peer handshake on the same port, avoiding a second firewall port.

### 3.2 Control/data separation and job lifecycle

Collectives are executed on a dedicated per-worker collective executor, never while holding `worker.lock` during peer I/O.

Controller dispatch is two-phase and metadata-only:

1. **Launch:** Each primitive instruction (`ALL_GATHER`, `ALL_REDUCE`, `REDUCE_SCATTER`, `SEND_SHARD`, `RECV_SHARD`) is fanned out in parallel through the existing per-worker RPC FIFOs with `async: true`. Each worker registers `(job_id, epoch)`, starts a dedicated daemon job thread, and immediately returns `{ok, accepted, job_id}`. Prior operations on each worker finish before launch; subsequent commands queue behind it.
2. **Wait/abort:** `ControllerP2P.dispatch_jobs()` polls workers with bounded `P2P_WAIT` slices (`poll_s = max(0.05, min(lease_ttl_s / 3, rpc_timeout / 3, 2.0))`) so `HEARTBEAT` and `P2P_ABORT` interleave freely on the control TCP socket without exceeding `WorkerClient.timeout` or starving session leases. As soon as any worker reports an error, the controller immediately issues `P2P_ABORT` across all workers. `P2P_STATUS` exposes per-worker peer/traffic/job telemetry used by dashboard and tests.

All P2P command RPCs are explicitly rejected inside `BATCH` (`NON_BATCHABLE_COMMANDS`). Controller dispatch to participants is always parallel so a ring never deadlocks waiting for a participant that has not received its schedule. Early peer frames and early `ABORT` frames for not-yet-registered jobs are tracked in bounded caches; unknown/stale epochs are dropped.

Peer frame kinds: `PEER_HELLO`, `PEER_HELLO_ACK`, `P2P_CHUNK` (header + payload), `P2P_ABORT`. Every job enforces per-frame timeouts. On any failure the worker sends deduplicated `P2P_ABORT` notifications to linked peers, fails all local job waiters, frees scratch shards, and returns a structured `WorkerError`. Destination shards for `ALL_REDUCE` and `REDUCE_SCATTER` are accumulated in unregistered negative-ID scratch shards (excluded from user `LIST_SHARDS`/`INFO` telemetry) and committed atomically to `out_id` only after the collective succeeds (`float16`/`bfloat16` reductions accumulate in `float32`).

### 3.3 Chunked streaming and memory safety

All bulk transfers use `DENSOR_P2P_CHUNK_BYTES` (default 4 MiB) aligned to element size:

- The chunk size is independent of total tensor size, so a tensor larger than worker VRAM/RAM or the staging pool still transfers.
- Source data is sliced chunk-by-chunk as cloned CPU tensors under `worker.lock` via `DensorWorker.p2p_read_flat_cpu` (never returning uncopied Tier-1/Tier-2 mmap views outside `worker.lock`, and rejecting non-contiguous views without per-chunk full-shard copies). Only the current chunk is copied into a pooled staging snapshot for the wire; it is freed after send.
- Received chunks reuse `recv_frame_fd`'s pooled `WirePayload` lease and are written into destination shards chunk-by-chunk via `DensorWorker.p2p_write_flat_cpu`. Reductions accumulate chunk-wise into scratch storage (allocated via `DensorWorker.p2p_alloc_scratch_locked` with `_run_with_oom_retry_locked` and Tier-1/Tier-2 spill support), so peak extra memory is O(chunk + metadata), not O(tensor).
- Job metadata carries per-rank chunk byte lengths so uneven row splits, non-divisible sizes, and zero-length shards work without padding corruption.
- Bounded per-job chunk queues provide backpressure; staging pool exhaustion falls back to non-pooled allocations exactly as in #11.

### 3.4 Primitives & algorithms

- `SEND_SHARD` / `RECV_SHARD`: point-to-point transfer of a shard slice (`shard_id`, optional view/range, dtype) to a destination shard offset on a named peer. Supports dtype conversion on the receiver. Used for resharding and direct tests.
- `ALL_GATHER`: ring all-gather over N ranks with per-rank chunk metadata. Each rank contributes its local shard and ends with the full gathered tensor replicated on every participant (or an explicit output shard per rank). Group size 1 is a no-op/copy.
- `ALL_REDUCE`: ring reduce-scatter followed by all-gather. Initially supports `ReduceOp.SUM` and `MEAN` (plus an explicit post-sum `scale` for runtime mean denominators); each rank ends with the full reduced tensor. `DENSOR_P2P_ALGO=ring|tree` is accepted as the algorithm selector; the current implementation executes the ring transport/streaming schedule for both values, with a dedicated tree schedule reserved as a follow-up.
- `REDUCE_SCATTER`: ring reduce-scatter producing one reduced row slice per rank, used when partial outputs should become row-sharded storage; zero-row ranks are supported for single-shard output placements.
- Ring steps overlap send and receive on opposite directional links (separate threads/native GIL-free I/O), with zero-length rank chunks skipped cleanly. Full-duplex send/recv avoids large-chunk TCP deadlock.
- Lossless LZ4 is reused from #11 when negotiated via `PEER_HELLO_ACK` capabilities; lossy wire dtype is off by default and never silently enabled for reductions.
- Controller-side public helpers live in `densor.collectives` (`all_gather`, `all_reduce`, `reduce_scatter`, `send_shard`, `recv_shard`, `reshard_shard`).

### 3.5 Controller integration

- **Cross-worker resharding:** The controller computes source/destination row-overlap plans and allocates destination shards with metadata-only RPCs. Each overlapping piece is scheduled directly `SEND_SHARD`/`RECV_SHARD` between workers (including dtype casts and contiguous views). Same-worker `COPY_SHARD`/`COPY_VIEW` fast paths remain. Unsupported layouts use the existing controller gather/scatter and increment a fallback counter.
- **`aten::mm` RHS broadcast:** Instead of `_gather_cpu_tensor(b)` + payload fan-out, P2P all-gather replicates `B` to the workers that need it; output `A` shards stay in place. Densor-origin `B` uses zero controller tensor payload. CPU-origin `B` is uploaded once to one worker and then distributed P2P (one unavoidable ingress copy).
- **`MM_PARTIAL` and distributed reductions:** Replace controller-side partial summation with `ALL_REDUCE`/`REDUCE_SCATTER` SUM executed on workers; metadata-only responses return to the controller.
- **Public helpers:** `densor.collectives` exposes controller-side helpers (`all_reduce`, `all_gather`, `reduce_scatter`, `send_shard`, `recv_shard`, `reshard`) for direct use and verification.

### 3.6 Telemetry & dashboard

- Workers report `p2p` counters in `INFO`: topology epoch, peer IDs/status, bytes sent/received, frames, active/completed/failed jobs, and zero-copy/chunk stats.
- `INFO`/cluster snapshots populate real `p2p` topology edges (existing dashboard schema already supports `TopologyEdgeKind.P2P` and `TopologyLayout.MESH`).
- Runtime tracks `p2p_controller_payload_bytes` and fallback counters for acceptance assertions.

### 3.7 Configuration

- Worker CLI: `--advertise-host`, `--advertise-port`, `--p2p-chunk-bytes`, `--p2p-timeout-s`, `--p2p-algo ring|tree`.
- Environment: `DENSOR_P2P_CHUNK_BYTES`, `DENSOR_P2P_TIMEOUT_S`, `DENSOR_P2P_ALGO`, `DENSOR_P2P_DISABLE`.
- Endpoint entries may include `p2p_host`/`p2p_port` for NAT/Tailscale/SSH-tunnel addresses.

---

## 4. Concurrency, Error Propagation & Lifetime Invariants

1. **No lock during network I/O:** `worker.lock` guards shard metadata/store access only; peer sends/receives and job waits happen outside it.
2. **Parallel controller dispatch:** plan/start calls fan out concurrently; no participant blocks another's schedule delivery.
3. **FIFO ordering:** P2P control commands travel through the existing per-worker RPC queues in order with local ops. `BATCH` never contains P2P commands.
4. **Streaming memory bound:** peak transfer memory is bounded by O(chunk) plus one shard destination, independent of tensor size and staging budget; shards larger than Tier-0 memory can spill through normal `ShardStore` paths.
5. **Failure atomicity:** timeouts, disconnects, bad frames, or worker errors abort the job, send `ABORT` to peers, free temporary buffers, and leave destination shards either absent or unchanged (no partial commit). Deferred `WorkerError` propagation matches existing async semantics.
6. **Epoch/stale jobs:** job IDs and topology epochs are validated; stale frames fail cleanly.
7. **Buffer lifetime:** sent payloads hold pooled staging leases until `send_frame_fd` returns; received payload tensors retain their lease until copied into destination storage.
8. **Backward compatibility:** legacy workers without P2P reply with an unsupported-command error; the controller falls back to existing hub-spoke paths. Missing `densor._net` uses pure-Python framing. Existing RPC payloads/order are unchanged.

---

## 5. Edge Cases & Tradeoffs

- Group size 1: collectives are local no-op/copy and never open peer links.
- Uneven dim-0 splits, zero-length shards, 0-D tensors, FP8/FP16/BF16/int/bool payloads follow existing `ShardStore`/dtype support; unsupported reduction dtypes fall back or raise clear errors.
- Ring floating-point summation order differs from controller left-to-right sum; tests use standard tolerances and document non-determinism.
- Workers unreachable from each other (NAT without overlay): topology prepare fails fast with a clear peer-endpoint error and controller fallback remains available when enabled.
- Transfers larger than worker memory/staging pool: chunk streaming plus Tier-1/Tier-2 spill must complete without OOM or holding the full tensor in controller or staging memory.
- Temporary replicated/output shards are session-owned (`session_id`, `owner_pid`) so lease GC/reaping reclaims them if a worker dies.

---

## 6. Verification Plan

1. **Topology & peer handshake:** topology distribution/epoch refresh, peer auth rejection, stale epoch rejection, reconnect, frame demux.
2. **Collective correctness:** 1/2/3/5-worker local clusters; `ALL_GATHER`, `ALL_REDUCE`, `REDUCE_SCATTER`, `SEND_SHARD`/`RECV_SHARD` vs CPU reference; uneven/zero-size shards; chunk size and LZ4 variations; ring and tree where enabled.
3. **Zero controller tensor payload proof:** assert controller RPC payload bytes are 0 for `ALL_REDUCE`, `ALL_GATHER`, cross-worker resharding, densor-origin `mm` RHS broadcast, and `MM_PARTIAL` while worker P2P byte counters increase.
4. **Larger-than-memory / larger-than-staging streaming:** configure tiny worker Tier-0/Tier-1/Tier-2 budgets and a small staging pool, then run collectives/reshard on tensors exceeding both worker memory and the staging budget; verify chunked streaming completes (forced spills/promotions or Tier-2 backing observed), peak staging usage stays O(chunk), and results are correct.
5. **Integration/regression:** async pipeline, `BATCH`, deferred errors, session lease GC, eviction, fallback with P2P disabled / `_net` missing; peer disconnect/timeout fault injection leaves no leaks or partial commits.
6. **Telemetry/docs:** dashboard topology p2p edges and counters, benchmark/proof script, and updates to `README.md`, all GitHub Pages (`index`, `architecture`, `quickstart`, `proof`, `slides`, widgets), and this design doc in the same PR.
7. **CI gates:** `uvx ruff check`, `uvx ty check`, non-judge and judge pytest suites; parallel-safe ephemeral ports and bounded test durations.

---

## 7. Implementation Order

1. Design doc commit.
2. Enums/protocol P2P commands + topology config + worker peer listener/handshake/peer table.
3. Peer framing/staging/chunking + `SEND_SHARD`/`RECV_SHARD` + prepare/run job lifecycle.
4. Ring collectives (`ALL_GATHER`, `ALL_REDUCE`, `REDUCE_SCATTER`) with abort/timeout handling and larger-than-memory streaming.
5. Controller planner, cross-worker reshard integration, `mm` broadcast, `MM_PARTIAL`/reduce integration.
6. Telemetry/dashboard, tests (including >memory proof), benchmarks, docs.
