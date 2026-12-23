# Shorter Replayed Steps

## 1. Problem

A trace has all commands of the recorded step, also those that the result does not need. Two groups cost time in each step.

**Copies of key heads.** Many models have fewer key heads than query heads. *Example:* 4 key heads for 28 query heads, so 7 query heads share one key head. With more than one token in a step, `transformers` repeats each key and value head 7 times before the attention. For 1,000 tokens in the cache, this copies 7 MB for the keys and 7 MB for the values in each layer. The attention kernels of densor can share the heads without a copy.

**Results that nothing reads.** `accelerate` moves each argument of a layer to the device of the layer. *Example:* the caller gives `position_ids`. A model with 40 layers then uploads the same small tensor 40 times in each step. Most models use only the rotary embedding that they made from the positions, so no layer reads these copies.

## 2. Goals

- A replayed step does only the work that its result needs.
- The rules use the commands only. They do not know a model or a library.
- The results do not change, except for rounding in attention.

## 3. Design

`fold_step` in `densor/replay.py` shortens the commands of each recorded step. It gets two new rules. The same rules apply to each recorded step, so the steps still fit one trace.

### 3.1 Attention shares the heads

The rule looks at each `SDPA_FWD` command. It replaces keys and values by the source of their copy if all of these points are true:

- A `COPY_VIEW` made the shard from a view that repeats only the dimension of the shared heads. *Example:* the shape `[1, 4, 7, 1000, 128]` with the stride `0` for the dimension of size 7.
- The attention reads the copy as `[1, 28, 1000, 128]` in the same order.
- The keys and the values repeat their heads the same number of times.
- The step made the source, and the copy does not change its type.
- No command between the copy and the attention writes to the copy or to its source, or frees them.
- The attention has no dropout, because its random mask has one value for each query head.

The command then has `enable_gqa=True`. The next rule removes the copy, unless another command reads it.

The worker selects the kernel. On CUDA, the kernels of PyTorch for shared heads do not support a mask, and PyTorch would use its slow general kernel. *Example:* 1,000 queries with a mask need 2.4 ms with shared heads and 0.5 ms with copies. So a CUDA worker makes the copies itself if there is a mask. All other workers share the heads.

### 3.2 Unused results disappear

The rule goes from the last command to the first. A command disappears if it only fills one shard, and the step frees this shard before another command reads it. The inputs of this command then count as not read, so a chain of unused results disappears as a whole.

Only commands without other effects can disappear: `ALLOC_EMPTY`, `PUT`, `COPY_VIEW`, `UNARY`, `BINARY`, `CAT`, `MM`, and `INDEX_SELECT`. A shard that is still alive after the step always stays, for example a new cache.

A `PUT` that disappears needs no source for its data. So a value that nothing uses cannot stop a replay any more.

The recorder still looks at these uploads for one check. An argument of the step function that changes must be uploaded as it is, because otherwise Python can use its value. An upload that nothing reads also counts.

## 4. Edge cases

- **The recorded steps still run all commands.** Only the replayed steps are shorter.
- **A write to a shard of an earlier step.** The write disappears if nothing reads the shard before its `FREE`. The `FREE` stays.
- **A layer that reads its copy of the positions.** The copies stay.
- **An operation that would fail.** An unused operation that worked in the recorded steps does not run later, so it also cannot fail later.

## 5. Compatibility

The wire format does not change. Without replay, the only change is the kernel for shared heads with a mask on CUDA.

## 6. Verification

`tests/test_shared_heads.py` and `tests/test_step_replay.py` check these points on CPU workers. The first file also passed with an MPS and a CUDA worker.

1. The copies disappear for the normal case, and attention gets the right views.
2. They stay when something writes to the copy or its source, when the type changes or is not known, when the heads have another order, and with dropout.
3. A cache that is cut by a changing number gives the attention of plain torch.
4. A chain of unused results disappears. A result that is read or alive after the step stays.
5. Steps with an argument that is copied three times and read once replay with the right results and send it once.
6. An argument that is only copied to a worker can change. A number that Python reads from an argument still stops the replay.

## 7. Results

The model has 20.8 GB of weights and fits on neither GPU. A Mac M1 Pro has 10 layers and an RTX 5070 Ti has 30. The prompt has 1,000 tokens. The loop gives `position_ids`, and each step cuts the cache by a changing number. The table has the median of 28 or 29 replayed steps from one run of each version:

| Tokens per step | Before | After |
|---|---|---|
| 1 | 80 ms | 66 ms |
| 3 | 119 ms | 85 ms |
| 5 | 122 ms | 89 ms |
| 9 | 145 ms | 102 ms |

`densor.generate` with one token per step does not change: 67 ms per token. It gives no `position_ids` to a batch without padding, and a step with one token never copied the heads.

*Example:* a step that checks 4 guessed tokens now costs 1.3 times as much as a step with one token. Before, it cost 1.8 times as much as a token of `densor.generate`.
