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
- **Stage worker:** the home worker of the last operation that used a pinned tensor in the current thread. *Example:* after the first `rms_norm` of layer 12, the stage worker is 1.
- **Replica:** a cached copy of a tensor on another worker.

## 4. Alignment Step

`DensorRuntime` aligns the operands before a native handler runs. The step is in one place, so the handlers do not change. When all operands are on one worker, each handler already uses its fast path without payloads.

The step does nothing when the cluster has one worker or when no tensor was ever pinned.

### 4.1 Choice of the home worker

The first rule that applies is used:

1. The operation writes into a tensor on one worker: that worker. The write must reach the original tensor.
2. An operand is pinned: the worker of the largest pinned operand.
3. All operands are on one worker: that worker. Nothing moves.
4. A stage worker is set and an operand is on it: the stage worker.
5. No home worker. The handler runs as before.

*Example:* `mm(hidden, weight)` has `hidden` on worker 0 and the pinned `weight` on worker 1. Rule 2 selects worker 1. `hidden` moves, and the stage worker becomes 1. The later `add(residual, mlp_out)` has no pinned operand. Rule 4 selects worker 1, and only `residual` moves.

### 4.2 Moving an operand

`_tensor_on_worker(t, worker)` returns a tensor with the same shape and values on `worker`:

1. If `t` is a view that uses its whole storage (a transpose, a reshape, or an expanded view), the step copies the storage and applies the same view to the copy. Later views of that storage use the same replica.
2. If `t` is a smaller slice, the source worker makes a contiguous copy, and only the slice moves.
3. The bytes move with `SEND_SHARD` and `RECV_SHARD` between the workers. When P2P is not available, the controller relays them.

### 4.3 Replica cache

Replicas are stored on the `StorageEntry` of the source. The residual connection, the rotary `cos` and `sin`, and the attention mask are used by several operations of a stage, but each one moves once.

- A replica is freed with its source.
- An operation that writes into a storage drops its replicas first. The operator schema tells which arguments are written, so this includes in-place operations, `out=` arguments, and list arguments of `_foreach` and fused optimizer operations.
- A rebind of the storage creates a new `StorageEntry`, which has no replicas.

### 4.4 New tensors

While a stage worker is set, a new tensor goes to the stage worker. Without this rule, each output buffer is allocated on worker 0, freed, and allocated again on worker 1.

The stage worker is cleared when the controller reads a tensor value, which ends a decode step. A tensor that the user creates after that is placed as before.

## 5. Errors and Concurrency

- The stage worker is thread-local. Two threads that run different models do not affect each other.
- A P2P transfer waits for the queued operations of both workers. An error of an earlier operation is raised at that point, as at every synchronization point.
- When a P2P transfer fails, the controller path is used.
- Alignment happens below autograd. Gradients go to the original tensors.
- If the native handler does not support the operation, the CPU fallback gets the original arguments, so its write-back reaches the original tensors.

## 6. Edge Cases

- **Tied weights:** `lm_head` can share its weight with `embed_tokens` on worker 0. The weight is pinned, so the final hidden state moves back to worker 0. This costs a few KB per token and no extra memory.
- **Batch input:** an input with two or more rows can be split over the workers. It is collected on the home worker when a pinned operation uses it.
- **Dtype views:** a view with another dtype than its storage is not moved. The handler runs as before.
- **Write target on several workers:** the operation is not aligned.

## 7. Compatibility

There is no change to the wire format or the worker. Even splits and single-worker clusters do not use the new step.

## 8. Verification

1. **Placement:** in a two-stage model, every compute command of a layer runs on the worker of its weights, and the controller sends no weight.
2. **Results:** forward, cached decode, and backward results equal the CPU results.
3. **Replicas:** a tensor used by several operations moves once. A write to the source is visible in the next operation.
4. **No regression:** an unpinned model sends the same commands as before.
5. **Real model:** `scripts/benchmark_decode.py --placement pipeline` on two CUDA workers and on the RTX + Mac cluster. Tokens must equal native CUDA with 0 CPU fallbacks.
