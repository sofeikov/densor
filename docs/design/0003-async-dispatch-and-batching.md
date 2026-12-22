# Design Doc 0003: Async Fire-and-Forget Dispatch & TCP Command Batching

- **Issue:** [#3 — Async fire-and-forget dispatch & TCP command batching](https://github.com/sofeikov/densor/issues/3)
- **Milestone:** [#1 — Unified Tiered Memory + Async Execution ("Never OOM")](https://github.com/sofeikov/densor/issues/1)
- **Status:** Accepted (Design-First Commit)

---

## 1. Problem & Motivation

In Densor v0.1, almost every operation in `densor/runtime.py` called `ClusterClient.call_rpc(...)`, which acquired `WorkerClient._lock` and blocked synchronously on `send_frame_counted` + `recv_frame_counted` — paying a full network round-trip per ATen operation. Over Tailscale (~1–2 ms RTT), a 1,000-op eager forward pass stalls ~1–2 seconds solely waiting on network acknowledgments.

An earlier intermediate step (`enqueue` via `ThreadPoolExecutor(max_workers=1)`) offloaded waiting off the Python thread, but each worker task still ran `_send_and_recv` sequentially (`send` -> wait for `recv` -> next `send`). As a result:
1. The TCP stream still stalled for 1 RTT between consecutive commands (no pipelining).
2. Every non-payload RPC header (`ALLOC_EMPTY`, `INPLACE_INIT`, `UNARY`, `BINARY`, `COPY_SHARD`, `FREE`, co-located `MM`) incurred its own `sendall`/`recv` syscalls and worker lock acquire/release cycle.
3. `DENSOR_ASYNC` defaulted to off (`0`), `PUT` / `_scatter_base_cpu` and co-located `MM` blocked needlessly, `INPLACE_INIT` and `PUT` forced per-op `_sync_device()`, and data-dependent-shape ops (e.g., `nonzero`, `unique`, `masked_select`, boolean-mask indexing) lacked automatic sync barriers.

Because PyTorch already knows output `shape`, `dtype`, `StorageEntry`, and `shard_id`s on the controller before workers finish executing, Densor can decouple submission from completion: dispatch asynchronously with full-duplex TCP pipelining, coalesce consecutive non-payload RPCs into `BATCH` frames, and drain worker queues only at explicit host synchronization points.

---

## 2. Goals & Non-Goals

### Goals
- **Full-duplex per-worker pipelining (`densor/client.py`):** Decouple socket writing from response reading with dedicated background writer and reader threads per `WorkerClient` (lazily started on first async use), indexed by monotonic sequence IDs.
- **TCP command micro-batching (`densor/client.py`, `densor/worker.py`, `densor/protocol.py`):** Coalesce queued zero-payload RPCs (`ALLOC_EMPTY`, `INPLACE_INIT`, `UNARY`, `BINARY`, `COPY_SHARD`, `FREE`, co-located `MM`) into a single `BATCH` frame and single-`sendall` framing, cutting syscalls and RTT stalls by `>= 10x`.
- **Zero-payload co-located `MM` & async `PUT` (`densor/runtime.py`, `densor/worker.py`):** Allow single-worker co-located `MM` / `addmm` to reference worker-local `b_id` / `bias_id` shards with zero payload bytes, and allow `_scatter_base_cpu` (`PUT`) to pipeline asynchronously.
- **Explicit sync barriers & `shaperules` integration (`densor/sync_barriers.py`, `densor/runtime.py`):** Drain all worker queues before host synchronization points (`densor.synchronize()`, `.cpu()` / `aten::_copy_from` to CPU / `aten::_to_copy` non-densor, `.item()` / `aten::_local_scalar_dense`, `aten::equal`, `densor.cluster_info()`, `print()` / `repr()`, and data-dependent-shape ops detected with `shaperules.library("torch")`).
- **Deterministic async error attribution (`DENSOR_DEBUG=1`):** Attribute `BATCH` failures via `failed_index` to the exact failing sub-command's `op_name` and Python `call_site`, and surface the first async error on the next sync barrier.
- **Default-on async execution:** Enable `DENSOR_ASYNC` by default (`DENSOR_ASYNC=0` opts out to synchronous execution).

### Non-Goals
- Out-of-order / multi-stream execution across a single worker's shards (FIFO per worker preserves data-dependency ordering without distributed hazard tracking).
- Changing the `!QQ` wire frame header layout or breaking backward compatibility with legacy workers lacking `BATCH`.

---

## 3. Architecture & Wire Design

### 3.1 Single-`sendall` Framing (`densor/protocol.py`)
`send_frame_counted(sock, header, payload=b"")` currently issues up to three `sock.sendall(...)` calls (`prefix`, `header_bytes`, `payload`), each triggering a separate kernel write / TCP packet boundary under `TCP_NODELAY`.
- Coalesce `prefix + header_bytes` (and `+ payload` when `0 < len(payload) <= 65536`) into one `sock.sendall(...)` call.
- For large payloads (`> 65536` bytes), coalesce `prefix + header_bytes` in one `sendall` followed by `sendall(payload)` to avoid copying multi-megabyte buffers.
- Wire format (`!QQ` `header_len, payload_len` + UTF-8 JSON + raw `uint8` payload) remains unchanged.

### 3.2 `BATCH` Wire Command & Worker Execution (`densor/worker.py`)

**Request frame:**
```json
{
  "cmd": "BATCH",
  "seq": 42,
  "commands": [
    {"cmd": "ALLOC_EMPTY", ...},
    {"cmd": "INPLACE_INIT", ...},
    {"cmd": "UNARY", ...}
  ]
}
```
Binary payload for `BATCH` is always empty (`b""`); only zero-payload commands are coalesced.

**Worker execution (`DensorWorker.handle`):**
- `DensorWorker.lock` becomes `threading.RLock()` so `"BATCH"` holds `self.lock` across the entire batch while invoking `self.handle(sub_req, b"")` for each sub-command (preserving subclass/spy hooks such as `_SpyWorker.handle` in tests).
- **Stop-on-error semantics:** Iterate `enumerate(commands)`. If any sub-command raises or returns `ok=False`, halt immediately (do not execute trailing commands, except `FREE`) and return the response below. The controller sends the `FREE` of a shard only one time, so a skipped one would keep its memory in use until the end of the session.
  ```json
  {
    "ok": false,
    "batch_error": true,
    "failed_index": 3,
    "completed": 3,
    "evicted": 1,
    "error": "RuntimeError: ...",
    "traceback": "..."
  }
  ```
- **Success response:** Aggregate positive `evicted` counts across sub-commands and return:
  ```json
  {"ok": true, "batch": true, "count": 12, "evicted": 1}
  ```
- **Sequence echo (`_serve_client`):** If `req.get("seq")` is present and `"seq"` is not already in `resp`, echo `resp["seq"] = seq` on the response frame.
- **Co-located `MM` (`b_id` / `bias_id`):** In `MM`, if `req.get("b_id")` (and optionally `req.get("bias_id")`) is set instead of binary payload, promote `a`, `b`, and `bias` via `_ensure_in_tier0_locked` with all involved shard IDs in `protect` so promoting one cannot evict another.
- **Stream sync cleanup:** Remove unnecessary `self._sync_device()` calls in `INPLACE_INIT` and `PUT`. GPU operations on the worker's stream naturally serialize in order; host synchronization only happens on `GET`, `REDUCE`, `SYNC`, and `_release_gpu_memory_locked`.

### 3.3 Full-Duplex `WorkerClient` Pipeline (`densor/client.py`)

Each `WorkerClient` uses two background daemon threads (`_writer_loop` and `_reader_loop`), **lazily spawned** on the first `enqueue()` (or pipeline call once active), so purely synchronous clients (`densor-smi`, pollers) spawn zero extra threads.

```text
Caller thread(s)
  │ enqueue() / call()
  ▼
_send_queue (deque[_QueuedCommand])  <-- guarded by _state_lock
  │
  ├─► _writer_loop: flush-aware linger + BATCH coalescing -> send_frame_counted(sock)
  │                                                               │
  │                                                               ▼
  │                                                   _inflight (deque[_InflightFrame])
  │                                                               │
  └─◄ _reader_loop: recv_frame_counted(frame.sock) ◄──────────────┘
                    updates _completed_cmd_seq / _async_error / notifies _caller_cond
```

#### Configuration Environment Variables
| Env Var | Default | Meaning |
|---|---|---|
| `DENSOR_ASYNC` | `1` (enabled) | Set `0`/`false`/`no`/`off` to force synchronous `call_rpc` dispatch |
| `DENSOR_BATCH_MAX_SIZE` | `64` | Max zero-payload commands coalesced into one `BATCH` frame |
| `DENSOR_BATCH_LINGER_US` | `200` | Writer micro-linger window (µs) when queue is idle and no flush is pending |
| `DENSOR_ASYNC_MAX_INFLIGHT` | `4096` | Max queued + in-flight commands before `enqueue()` applies backpressure |
| `DENSOR_ASYNC_MAX_INFLIGHT_BYTES` | `67108864` (64 MiB) | Max queued + in-flight binary payload bytes before backpressure |

#### Sequence Tracking & Flush-Aware Coalescing
- Every enqueued command and synchronous pipeline op gets a monotonic `_cmd_seq_counter` (`cmd_seq >= 1`).
- Out-of-band `HEARTBEAT` frames sent while the pipeline is active use `cmd_seq = 0` and are pushed via `appendleft` onto `_send_queue`. Because `cmd_seq == 0`, completing a heartbeat never advances `_completed_cmd_seq` past queued ops, and never touches `_async_error`.
- **Flush-aware linger:** `_writer_loop` waits up to `batch_linger_s` *only* when:
  1. `head.batchable` (`len(payload) == 0`) and `self._batch_supported` and `batch_max_size > 1` and `batch_linger_s > 0`,
  2. `_flush_target_seq < head.cmd_seq` (no caller has requested a flush covering `head`),
  3. `len(_send_queue) < batch_max_size` and the tail of `_send_queue` is also batchable.
  As soon as `flush()` / `request_flush()` runs, `batch_max_size` items accumulate, or a non-batchable item arrives, the writer wakes immediately with zero artificial linger delay.
- **Parallel multi-worker flush (`ClusterClient.flush`):** Calls `w.request_flush()` across all workers first (waking every worker's writer simultaneously so there is zero cross-worker stagger), then awaits `w.flush()` on each worker and re-raises the first error encountered.

#### Concurrency, Error & Reconnect Invariants
1. **Single socket owner after pipeline startup:** `_ensure_pipeline()` acquires `self._lock` while transitioning `_pipeline_started = True`. Once active, **only** `_writer_loop` writes to `self._sock` and **only** `_reader_loop` reads from `frame.sock`. Synchronous `call()`, `heartbeat()`, `register_session()`, and `unregister_session()` route through `_call_via_pipeline(...)` so frames never interleave on the wire.
2. **Reconnect drain invariant:** If `self._sock is None` in `_writer_loop`, the writer waits until `_inflight` is empty before opening a new socket and running `_register_session_on_sock(sock)`. `_InflightFrame` carries the exact `sock` reference it was written to.
3. **Async error deferral & recovery:** Async errors are stored in `self._async_error` (preserving the **first** error) and never raised inside `enqueue()`. The next `flush()` (called by `call()`, `synchronize()`, `cluster_info()`, or runtime sync barriers) waits for queued commands up to `target_seq` to finish settling, pops `self._async_error = None`, and raises it — allowing the session to recover cleanly if the caller catches `WorkerError`.
4. **Legacy-worker `BATCH` fallback:** If a worker replies to a `BATCH` frame with `ok=False` and `"Unknown RPC command" in error`, `_reader_loop` marks `self._batch_supported = False`, re-prepends the frame's `cmds` onto `_send_queue` in original order without advancing `_completed_cmd_seq`, and wakes `_writer_loop` to send them individually.

---

## 4. Explicit Sync Barriers & `shaperules` Integration

### 4.1 `densor/sync_barriers.py`
A dedicated helper module wraps `shaperules.library("torch")` (gracefully degrading if unavailable) to classify sync barriers and data-dependent-shape operations:

- **O(1) fast static allowlist (`_FAST_STATIC_OPS`):** Native elementwise, reduction, init, and `mm`/`addmm` ops skip reflection overhead completely.
- **Explicit host sync ops:** `aten::_local_scalar_dense` (`.item()`), `aten::equal`, `aten::_copy_from` (when copying `densor -> cpu`), `aten::_to_copy` (when target device is not `densor`).
- **`shaperules.library("torch")` data-dependent checks (`check_shaperules_static_shape`):**
  - Evaluates `lib.argwhere(sr.Mask(shape))` (`nonzero` / `nonzero_numpy` / `argwhere`) and `lib.index(src_shape, key)` (`masked_select` / `index` with `sr.Mask` vs `sr.IntArray`).
  - Checks whether the resulting `Known.value` dimensions are all concrete `int`s or contain symbolic `PolyForm` tokens (indicating a data-dependent output shape).
  - Covers additional data-dependent ATen ops (`aten::_unique`, `aten::_unique2`, `aten::unique_dim`, `aten::unique_consecutive`, `aten::unique_dim_consecutive`, `aten::bincount`, `aten::repeat_interleave` with tensor counts).

### 4.2 Runtime Barrier Wiring (`densor/runtime.py` & `densor/profiler.py`)
`DensorRuntime._flush_cluster()` is invoked before:
1. `_handle_copy_from` when `src_is_d and not dst_is_d` (`.cpu()` / `.numpy()`).
2. `_handle_to_copy` when `target_dev.type != "densor"`.
3. `aten::_local_scalar_dense` (`.item()`).
4. `aten::equal` (`torch.equal`).
5. `_gather_corner_cpu` (`print()` / `repr()`).
6. `on_fallback` whenever `is_data_dependent_op(op_name, overload_name, args)` is `True`.
7. `ClusterClient.info()` calls `self.flush()` before querying worker telemetry (`densor.cluster_info()`).
8. `DensorProfiler.__exit__` calls `self._runtime.synchronize()` **before** `unregister_profiler(self)` (in a `try...finally`) so async pipelined/batched RPC counts and bytes are captured before the profiler detaches.

> **Why cluster-wide `flush()` on every barrier?** If an op fails asynchronously on worker 1, a subsequent `.item()` on a scalar residing on worker 0 (or `torch.nonzero()` on worker 0) must still surface worker 1's `WorkerError` deterministically rather than hanging or silently continuing with corrupt state.

---

## 5. Edge Cases & Tradeoffs

- **CPU fallback aliasing / multi-worker ops:** `_cpu_fallback` gathers inputs via `GET` (which calls `w.call`, flushing that worker) and scatters outputs via `_scatter_base_cpu` (now async `fire_and_forget=True`!). Because any subsequent op on the same worker runs in FIFO order after the `PUT`, dependencies on that worker see the scattered tensor immediately, while any host sync barrier flushes all workers.
- **Profiler / test expectations:** `WorkerClient.wire_stats()` adds `commands_sent`, `batches_sent`, and `batched_commands` alongside `rpc_count` (wire frames). Existing tests that clear `recorded_rpcs` immediately after `.to("densor:0")` or `torch.zeros(...)` must call `densor.synchronize()` before clearing recorded RPCs now that `DENSOR_ASYNC` is on by default.
- **Shutdown:** `WorkerClient.close()` flushes pending ops (best-effort), wakes and joins writer/reader threads cleanly with bounded timeouts so Python exit never hangs.

---

## 6. Verification Plan

1. **500-op dispatch latency & batching benchmark (`tests/test_async_dispatch_and_batching.py`):**
   - Run 500 chained eager elementwise + matmul ops against workers with a simulated 0.5 ms per-frame RTT delay, comparing `DENSOR_ASYNC=0` vs default async+batched mode.
   - Assert `>= 10x` lower controller dispatch latency, `>= 10x` fewer wire RPC frames (`rpc_count`), `batches_sent >= 1`, and `torch.allclose` numerical parity with CPU PyTorch.
2. **Mixed payload + non-payload ordering & zero leaks:** Interleave `ALLOC_EMPTY`, `INPLACE_INIT`, `UNARY`, `BINARY`, `COPY_SHARD`, `FREE`, `PUT`, and multi-worker `MM`, checking exact results and zero leaked shards.
3. **Async error propagation & debug attribution:** Inject mid-batch errors on worker 1 and verify `WorkerError` propagates cleanly on `synchronize()`, `.cpu()`, `.item()`, `torch.equal()`, `cluster_info()`, and `torch.nonzero()`, with exact `op_name` and `call_site` attribution under `DENSOR_DEBUG=1`, plus clean post-error recovery.
4. **`shaperules` classification & e2e data-dependent ops:** Verify `shaperules_is_available()`, static vs data-dependent classification (`nonzero`, `argwhere`, `masked_select`, bool vs int `index`, `unique`, `bincount`, `relu`, `mm`), and e2e parity on `densor:0`.
5. **Legacy worker `BATCH` fallback, concurrent `HEARTBEAT`, and worker stop-on-error + eviction aggregation:** Direct unit tests covering every protocol edge case.
6. **Full CI gate:** `uvx ruff check`, `uvx ty check`, `pytest tests --ignore=tests/test_judge.py`, and `tests/test_judge.py` across Linux and macOS CI runners.
