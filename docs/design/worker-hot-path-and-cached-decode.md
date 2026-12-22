# Worker Hot Path and Cached-Decode Benchmark

- **Related issues:** [#14](https://github.com/sofeikov/densor/issues/14) (estimator and planner), [#4](https://github.com/sofeikov/densor/issues/4) (placement algebra)
- **Scope:** worker bookkeeping cost, colocated broadcast operands, `cat` with an empty first tensor, and a KV-cached decode benchmark. No placement rule changes.

## 1. Problem

A placement planner chooses between layouts by comparing their run time. Today, worker bookkeeping hides that difference. `Qwen/Qwen2.5-0.5B` needs about 620-680 ms per cached token on one RTX 5070 Ti worker with no network in the path. Native CUDA needs 6.4 ms.

Per-command timing on the worker found these causes:

1. **Flush on free.** A `FREE` of 1 MiB or more runs `gc.collect()`, two device syncs, and `empty_cache()`. A 512-token prefill frees many such buffers. This took 7.3 s of an 8.1 s prefill.
2. **Byte totals by full scan.** `ShardStore.tier0_bytes()` adds up every live shard. Each `ALLOC_EMPTY` calls it twice. The free-VRAM check also builds the full `torch.cuda` statistics dictionary twice. `ALLOC_EMPTY` costs about 0.35 ms, and one token needs about 970 of them.
3. **Small operands travel through the controller.** `weight * x` in an RMSNorm gathers `weight` to the controller and sends it back, even when `weight` and `x` are on the same worker. This blocks for a flush and a `GET`, 49 times per token on a 24-layer model.
4. **An allocation before almost every op.** The worker allocates an output tensor that the next command replaces.

Two gaps also stop us from measuring the right thing:

5. **Cached decode fails on a one-worker cluster.** `torch.cat([empty(0), k], dim=-2)` returns shape `(1,)`. HuggingFace `DynamicCache` makes this call on the first update.
6. **No cached-decode benchmark.** `scripts/diagnose_qwen.py` uses `use_cache=False`, so its decode numbers are full forward passes.

## 2. Design

### 2.1 Release driver memory when idle

`FREE` returns freed blocks to the PyTorch allocator only. The next allocation reuses them without a driver call.

The worker still gives memory back to the driver in these cases:

- The controller asks for it: `densor.empty_cache()` sends `FREE` with no shard IDs, or a request sets `empty_cache`.
- A session is reaped or collected with `GC`.
- An eviction or an out-of-memory retry needs it. This is unchanged.
- **New:** the worker has been idle for `idle_release_s` (default 1 s) and at least 1 MiB was freed since the last release. The existing reaper thread does this check.

For example, `del x` on a 1 GiB tensor returns the memory to the driver one to two seconds later, not at once. During a decode loop the worker is never idle that long, so no release runs.

Heartbeats, `PING`, and `INFO` do not count as activity. A dashboard that polls the worker does not block the release.

### 2.2 Running byte totals

`ByteCountedTier` is an `OrderedDict` that keeps the byte size of each entry and a running total. All three tiers use it. `tier0_bytes()`, `tier1_bytes()`, and `tier2_bytes()` become O(1).

The counter is inside the mapping, not beside it. Code in `core.py` and `safetensors.py` writes to `store.tier0`, `store.tier1`, and `store.tier2` directly, and those writes stay correct with no change at the call site.

Example: `tier[7] = t` with a 256-byte tensor adds 256. A second `tier[7] = u` with a 100-byte tensor subtracts 256 and adds 100.

### 2.3 Cheap free-VRAM check

`evict_for_budget` asks the driver for free memory first (`torch.cuda.mem_get_info`, about 3 us). If the request fits, the check ends. Only a possible shortage reads the allocator's cached headroom, with one `memory_stats_as_nested_dict` call. The eviction decision does not change.

### 2.4 Broadcast operands by reference

`_handle_binary` sends the shard ID of a small operand when all of these are true:

- the large operand has exactly one shard view;
- the small operand has exactly one shard view, on the same worker;
- both dtypes match, or the op is `masked_fill`;
- the op does not write to the storage of the small operand.

The `BINARY` command already accepts both `a_id` and `b_id`, so the wire format does not change and older workers keep working. In every other case the current gather path runs.

Passing operands by reference needs shards that own their memory. A clone of a slice did not: `COPY_VIEW` returned an alias of the source shard. `r = x[2].clone(); r.zero_()` then cleared row 2 of `x`, and views of `r` read from the start of `x`. `COPY_VIEW` and `CAST` now always return a tensor with its own storage, and views add the storage offset of the shard.

On MPS, the worker clones 0-D operands first, because some integer kernels in PyTorch 2.8 ignore their storage offset.

The worker now sizes the output from the larger operand. Before, it used `a`, which can now be the small one.

`aten::rms_norm` and `aten::native_layer_norm` still gather their weights. They need a new request field, and an older worker would ignore it and skip the weight. HuggingFace Llama and Qwen models use the `weight * x` form.

### 2.5 No allocation for replaced outputs

PyTorch allocates the output tensor before each `out=` kernel. densor sent an `ALLOC_EMPTY` for it, and the worker then stored the kernel result as a new tensor. The empty tensor was never used. These allocations were about 40% of all commands in a decode step.

`WorkerClient.enqueue` now looks at the last command in the queue. If it is an unsent `ALLOC_EMPTY` and the new command replaces the whole shard, the client drops the allocation and copies its shard metadata, shape, and dtype into the new command.

For example, `ALLOC_EMPTY(7)` followed by `UNARY(neg, in=1, out=7)` becomes one `UNARY` command.

The rule applies to `UNARY`, `BINARY`, `MM`, `CAT`, `REDUCE_TO_SHARD`, and `COPY_VIEW`. The allocation stays when the command writes through a view, works in place, or reads the same shard. It also stays when the writer thread already sent it, so folding never delays a command.

### 2.6 `cat` with empty 1-D tensors

PyTorch ignores 1-D tensors of size 0 in `cat`, whatever the other shapes are. `_handle_cat` now removes them before it reads the rank and the split, if at least one other tensor remains. The dtype check still covers every input.

### 2.7 Benchmark

`scripts/benchmark_decode.py` loads a HuggingFace causal LM and reports prefill time and cached time per token.

- **Placements:** `native`, `even`, `single`, and `pipeline`.
- **Per case:** median and p90 ms per token, tensor payload bytes, RPC frames, and fallback ops, all per token, plus the token IDs. One extra token runs under the profiler for the counts, so the timings have no profiler cost.
- **Check:** all placements of the same prompt must produce the same tokens. A mismatch gives exit code 1.
- **Isolation:** the native case runs in a subprocess without `import densor`.

## 3. Concurrency and errors

- `ByteCountedTier` has no lock. `DensorWorker.lock` guards every write, as before.
- The idle release takes `DensorWorker.lock` and checks the idle time again under it. A command that arrives during a release waits for it, once per idle period.
- Folding runs under the client's queue lock. A dropped `ALLOC_EMPTY` has a lower sequence number than the command that replaces it, so `flush()` still waits for the right point.
- If a folded command fails, the worker creates the empty output shard from the copied shape and dtype. The next `flush()` raises the original error, and the output tensor stays usable, as before.
- An error in the idle release does not stop the reaper thread. It is logged.
- `BINARY` with two shard IDs protects both shards from eviction. This is existing behavior.

## 4. Edge cases

- **In-place tensors.** Shards do not change size in place, so the size stored at insert stays correct.
- **Another process needs the GPU.** Cached blocks stay reserved during active work. `densor.empty_cache()` releases them at once.
- **0-D operands.** They pass by reference like other small operands, and PyTorch promotion rules apply on the worker.
- **In-place op whose small operand shares storage with the target.** The gather path runs. PyTorch already rejects most of these calls.
- **All `cat` inputs are empty.** The current path runs.

## 5. Compatibility

No wire change and no public API change. The visible difference is that `nvidia-smi` shows freed memory after a short idle period.

## 6. Verification

1. **Accounting:** random insert, replace, pop, evict, and promote operations keep each total equal to a full scan.
2. **Free path:** a large `FREE` runs no release. Idle time runs exactly one. `densor.empty_cache()` runs one at once. `INFO` polling does not delay it.
3. **Broadcast:** colocated `weight * x` sends no `GET` and matches CPU, for both operand orders, views, 0-D, `out=`, in-place, and `masked_fill`. An operand that shares storage with the in-place target is not passed by reference.
4. **`cat`:** an empty first tensor matches CPU on one and two workers, with no `GET` when pinned.
5. **Memory ownership:** a cloned slice does not share memory with its source, and views of it read the right elements.
6. **Folding:** a chain of ops sends fewer allocations and keeps the shard metadata. `torch.empty` alone still allocates.
7. **Real model:** `scripts/benchmark_decode.py` on the RTX 5070 Ti, before and after, and on the RTX and Mac pair. Target: at most 110 ms per cached token on one RTX worker, with tokens equal to native.

## 7. Results

`Qwen/Qwen2.5-0.5B`, `bfloat16`, 6-token prompt unless noted. All runs had 0 fallbacks. After the change, all runs on the Ubuntu host gave the same tokens as native. The RTX and Mac row is one cached step and was not compared with native.

| Placement | Before, ms/token | After, ms/token | Before, prefill ms | After, prefill ms |
|---|---|---|---|---|
| Native `cuda:0` | 6.4 | 6.4 | 7.3 | 7.1 |
| One RTX worker | 626.4 | 79.8-85.2 | 639.7 | 146-164 |
| One RTX worker, 512-token prompt | 638.3 | 82.6 | 9,573.0 | 166.6 |
| Pinned pipeline, two loopback CUDA workers | 1,149.6 | 674.1 | 1,207.7 | 889.9 |
| Even split, two loopback CUDA workers | 2,570.4 | 1,598.2 | 2,552.0 | 1,497.9 |
| Pinned pipeline, RTX and Mac | not measured | 20,106 | not measured | 20,648 |

On one worker, the controller waits less than 1 ms for the worker at the end of each token. The rest is Python dispatch on the controller, about 80 us for each of about 960 ops. Op-trace replay ([#9](https://github.com/sofeikov/densor/issues/9)) addresses that cost.

Split placements move weights through the controller on every token: 1.26 GB for the pinned pipeline and 1.98 GB for the even split. Placement rules ([#4](https://github.com/sofeikov/densor/issues/4)) address that cost.

On CUDA, `nvidia-smi` showed 1,644 MiB after a 1 GiB tensor was deleted, and 620 MiB about 1.5 s later.
