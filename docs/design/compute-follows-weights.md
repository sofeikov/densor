# Compute Follows the Weights

## 1. Problem

A pipeline placement puts some layers on one worker and the other layers on another worker. Today the weights stay where they are placed, but the compute does not follow them.

Each operation runs on the worker of its first operand. After the first layers, the hidden state is on worker 0. When a layer on worker 1 multiplies the hidden state by its weight, the controller downloads the weight from worker 1 and uploads it to worker 0. The result is on worker 0 again, so the next layer does the same.

Measured on one cached token of Qwen2.5-0.5B with 12 layers on each of two workers:

| Operation | Payload through the controller |
|---|---|
| `aten::mm` | 1,210.6 MB |
| `aten::addmm` | 49.6 MB |
| All other operations | 0.1 MB |

Worker 1 runs no operation. It only sends its weights. The hidden state for one token is 1.8 KB.

## 2. Goals and Limits

Goals:

- An operation runs on the worker that holds its weight.
- Inputs move between workers directly, and only once for each stage.
- User code does not change. `device_map` with `densor:worker:N` targets is enough.
- Clusters without pinned tensors keep the current behavior.

Limits:

- This change does not choose a placement. A planner is separate work.
- Tensors that are split over several workers stay split when no pinned tensor is involved.
- Two stages do not run at the same time for one token. The second stage needs the result of the first.

## 3. Terms

- **Pinned tensor:** a tensor that the user placed on one worker. Its `StorageEntry.placement` starts with `Worker(`. *Example:* `model.layers.12.mlp.up_proj.weight` with `device_map` target `densor:worker:1`.
- **Home worker:** the worker that runs an operation.
- **Stage worker:** the worker of the pinned tensor in the last such operation of the current thread, until the stage ends. *Example:* after the first `rms_norm` of layer 12, the stage worker is 1.
- **Replica:** a cached copy of a tensor on another worker.

## 4. Alignment Step

`DensorRuntime` aligns the operands before a native handler runs. The step is in one place, so the handlers do not change. When all operands are on one worker, each handler already uses its fast path without payloads.

The step does nothing when the cluster has one worker or when no tensor was ever pinned.

### 4.1 Choice of the home worker

The first rule that applies is used:

1. The operation writes into a tensor on one worker: that worker. The write must reach the original tensor. PyTorch sends `a.add_(b)` as `add(a, b, out=a)`, so an `out=` tensor counts as written in place when it is pinned, is a partial view, shares storage with an operand, or is a view with another layout of a buffer that has values. A new output buffer does not count. If an operand is split and larger than the target, there is no home worker: each worker reduces its part, and only the results move.
2. An operand is pinned: the worker of the largest pinned operand.
3. All operands together have at most 64 KiB, and the new result has more on one worker: the stage worker. The small operands move, and not the large result. *Example:* a layer of an image model on the Mac selects a scale for each token with `torch.where(mask, scale, zero)`. The operands on the RTX have 17 KB, and the result has 8.6 MB. Without this rule, four such results crossed the link in each layer. An expanded view counts with its stored values only. The rule needs a stage worker. For an operator without `out=`, it applies only if PyTorch marks the operator as element-wise, because only then the shapes of the operands give the size of the result. An `out=` buffer that already has values stays on its worker. The rule assumes that the current layer uses the result. *Example:* if a result is made after a layer on the Mac, and only a layer on the RTX uses it, the large result crosses the link once.
4. All operands are on one worker: that worker. Nothing moves.
5. An operand is split, and nothing is pinned: a worker that holds an operand at least as large as each split one. The stage worker is preferred, then the worker of the largest such operand. If there is none, there is no home worker, and the handler runs as before. This keeps a large split table, such as an embedding, split.
6. Each operand is on one worker, but not on the same one: the worker that needs the fewest bytes moved. The stage worker is preferred when it holds an operand and needs at most 64 KiB, or at most 4 times the bytes of the best worker.

*Example:* `mm(hidden, weight)` has `hidden` on worker 0 and the pinned `weight` on worker 1. Rule 2 selects worker 1. `hidden` moves, and the stage worker becomes 1. The later `add(residual, mlp_out)` has no pinned operand. Rule 6 selects worker 1, and only `residual` moves. If a user keeps a 1 MB key-value cache on worker 0, attention runs there, and only the small query moves.

### 4.2 Moving an operand

`_tensor_on_worker(t, worker)` returns a tensor with the same shape and values on `worker`:

1. If `t` is a view that uses its whole storage (a transpose, a reshape, or an expanded view), the step copies the storage and applies the same view to the copy. Later views of that storage use the same replica.
2. If `t` is a smaller slice, the source worker makes a contiguous copy, and only the slice moves.
3. The bytes move with `SEND_SHARD` and `RECV_SHARD` between the workers. When P2P is not available, the controller relays them.

### 4.3 Replica cache

Replicas are stored on the `StorageEntry` of the source. The residual connection, the rotary `cos` and `sin`, and the attention mask are used by several operations of a stage, but each one moves once.

- A replica is freed with its source, or when the stage ends (section 4.6). A long-lived tensor does not hold extra memory on other workers.
- A source has at most 8 cached slices. The oldest one is dropped first.
- An explicit copy between workers does not leave a replica.
- An operation that writes into a storage drops its replicas before and after the write is queued. A write count on the `StorageEntry` shows whether another thread wrote the source during a copy. Such a copy is used once and is not cached.
- A replica is not used after a queued command of any worker fails, because that command can be the upload of the replica.
- The operator schema tells which arguments are written, so this includes in-place operations, `out=` arguments, and list arguments of `_foreach` and fused optimizer operations.
- A rebind of the storage creates a new `StorageEntry`, which has no replicas.

### 4.4 New tensors

During a stage, a new tensor that would have one shard goes to the stage worker. In cached decode of one sequence, almost all outputs have one row, so they are allocated in the right place.

A tensor that is split by default stays split. The allocation callback cannot tell an output buffer from a tensor that the user creates. If all new tensors went to the stage worker, a second model or the optimizer state could fill that worker. The cost is small: a multi-row output buffer is allocated split, and the alignment step then allocates it again on the home worker. This applies only to a buffer that no operation has used, so user data is not lost.

An output that is much larger than each operand stays split when nothing is pinned. *Example:* `torch.cat` of 3,072 rows of 16 KB gives 48 MB. Each row is on worker 0, but the result is split evenly.

The rows that a lookup reads from a table on one worker stay on this worker. *Example:* the token embedding of a prompt with 1,000 tokens and a hidden size of 3,584 has 7 MB. If the first layer is on the same worker, nothing moves. Before, only a cluster with one worker did this. Otherwise the rows went to the controller and back, which took about 0.3 s of the prompt on a link with 50 MB/s. A table that is split over several workers still uses the controller, which adds the parts.

### 4.5 Input of the next stage

The rules of section 4.1 look at one operation at a time. The first operations of a layer often have no weight. *Example:* many models calculate the RMS norm with `pow`, `mean`, `rsqrt` and `mul`, and only the last `mul` uses the weight. The first ones then run on the previous worker. Their result moves to the new worker, and later the residual `add` moves the input too. So two tensors with the size of the hidden state cross the link.

`apply_heterogeneous_dispatch` therefore adds a pre-hook to each module that has its own `densor:worker:N` entry in the `device_map` and has weights. The hook makes this worker the stage worker and marks the first positional argument as the input of the stage. An operation that reads only this input, and reads all of it, then runs on the stage worker. *Example:* `x.pow(2)` in the first norm of layer 26 moves `x` to the Mac. The residual `add` uses the same replica.

- The mark moves nothing by itself. *Example:* a pooler reads only `x[:, 0]`, so only this part moves.
- The module gets the original tensor. A write to it changes the original and drops the replica, as for all other tensors (section 4.3), and gradients work as before.
- A module without weights gets no hook. *Example:* a rotary embedding uses only the type of the hidden state.
- An explicit copy of the marked input, such as `x.float()`, keeps the replica, because the residual still needs it.

A first version gave the module a private copy. It was wrong for a module that writes to its input, because the caller kept the old values.

Measured with Qwen2.5-7B, 26 layers on the RTX 5070 Ti and 2 layers on the Mac (M1 Pro), over Tailscale, without replay. Each prompt has a new length:

| Prompt | Prompt before | Prompt after | Per token before | Per token after |
|---|---|---|---|---|
| 1,000 tokens | 1,049 ms | 1,042 ms | 294 ms | 257 ms |
| 1,100 tokens | 1,469 ms | 1,005 ms | 294 ms | 232 ms |
| 1,500 tokens | 1,475 ms | 1,915 ms | 276 ms | 247 ms |
| 1,900 tokens | 1,793 ms | 1,730 ms | 275 ms | 247 ms |
| 1,980 tokens | 2,188 ms | 1,751 ms | 297 ms | 251 ms |
| Mean | 1,595 ms | 1,489 ms | 287 ms | 247 ms |

Each value is one run. The time of a run varies by some hundred milliseconds, because the link and the first run of a new length on the Mac vary, so one length got slower. The hidden state always crossed the link once in place of twice. One copy for 1,980 tokens has 14 MB and takes 250 to 500 ms.

Faster matrix products on the Mac were also tested, with 32-bit pieces in place of `bfloat16`. They are up to 23% faster for 2,000 rows after the first run. The first run of each new length is about 140 ms slower for each shape, and the down projection is two times slower. So this was not built.

### 4.6 End of a stage

A stage ends for all threads, and all replicas are dropped, when:

- the controller reads a tensor value, which ends a decode step;
- an operation or a queued command fails;
- a worker becomes unreachable or comes back;
- the runtime connects to a cluster.

The runtime keeps one epoch number. Each thread stores its stage worker together with the epoch, and a stage with an old epoch is ignored. This also ends the stage of the autograd thread.

## 5. Errors and Concurrency

- Each thread has its own stage worker, so two threads can run different models. A value read in one thread also ends the stage of the other. This can cause an extra move, but it does not change results.
- A worker can report a failed upload after the replica is cached. Replicas are dropped after each error, so the next try sends the data again.
- A P2P transfer waits for the queued operations of both workers. An error of an earlier operation is raised at that point, as at every synchronization point.
- When a P2P transfer fails, the controller path is used. Workers that cannot reach each other make each try wait for about 2 seconds. P2P is therefore paused for that group of workers for 30 seconds, and the pause doubles with each new failure, up to 10 minutes. Failures at the same time count once. A successful transfer or a new topology ends the pause.
- Only connection errors and timeouts pause P2P. An out-of-memory error or a missing shard does not. A checkpoint load tries P2P also during a pause.
- A P2P transfer does not consume the deferred error of an earlier operation. That error is raised at the next synchronization point.
- Alignment happens below autograd. Gradients go to the original tensors.
- If the native handler does not support the operation, the CPU fallback gets the original arguments, so its write-back reaches the original tensors.

## 6. Edge Cases

- **Tied weights:** `lm_head` can share its weight with `embed_tokens`. When both have the same target, the final hidden state moves to that worker. When the targets differ, the loader makes a copy, as before.
- **Batch input:** an input with two or more rows can be split over the workers. It is collected on the home worker when a pinned operation uses it.
- **Dtype views:** a view with another dtype than its storage is not moved. The handler runs as before.
- **Write target on several workers:** the operation is not aligned.
- **Optimizer state:** `zeros_like(param)` follows the default split, not the worker of `param`. Training gives correct results, but the state update still crosses workers.

## 7. Compatibility

There is no change to the wire format or the worker. Even splits and single-worker clusters do not use the new step.

## 8. Verification

1. **Placement:** in a two-stage model, every compute command of a layer runs on the worker of its weights, and the controller sends no weight.
2. **Results:** forward, cached decode, and backward results equal the CPU results.
3. **Replicas:** a tensor used by several operations moves once. A write to the source is visible in the next operation.
4. **No regression:** an unpinned model sends the same commands as before. A second model and optimizer state stay split.
5. **Faults:** a failed upload does not break the next try, and unreachable peers cost one failed try per pause.
6. **Real model:** `scripts/benchmark_decode.py --placement pipeline` on two CUDA workers and on the RTX + Mac cluster. Tokens must equal native CUDA with 0 CPU fallbacks.

## 9. Results

Measured with `scripts/benchmark_decode.py` on `Qwen/Qwen2.5-0.5B` (`bfloat16`, 6-token prompt), with 12 layers on each worker. "Before" is the parent change, [worker hot path](worker-hot-path-and-cached-decode.md). All tokens equal native CUDA, with 0 CPU fallbacks.

| Placement | Before, ms/token | After, ms/token | Before, prefill ms | After, prefill ms | Payload per token |
|---|---|---|---|---|---|
| Native `cuda:0` | 6.4 | 6.4 | 7.1 | 7.4 | - |
| One RTX worker | 82-84 | 88-92 | 152-158 | 156-163 | < 0.01 MB |
| Pinned pipeline, two loopback CUDA workers | 675-678 | 118-119 | 687-711 | 197-209 | 1,260 MB to 0.004 MB |
| Pinned pipeline, RTX and Mac | 20,106 | 204-234 | 20,648 | 239-295 | 1,260 MB to 0.004 MB |
| Even split, two loopback CUDA workers | 1,597 | 1,619 | 1,700 | 1,658 | 1,976 MB |

The one-worker and two-worker rows are ranges of two or three runs, before and after on the same day. The RTX and Mac "before" value is one cached step.

The remaining time is Python dispatch on the controller. The one-worker run has no tensor to move, but it is 4-8 ms per token slower than before. The probable cause is the extra bookkeeping for each operation. The even split does not change beyond the measurement noise.
