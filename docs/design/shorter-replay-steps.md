# Shorter Replayed Steps

## 1. Problem

A trace has all commands of the recorded step, also those that the result does not need. Two groups cost time in each step.

**Copies of key heads.** Many models have fewer key heads than query heads. *Example:* 4 key heads for 28 query heads, so 7 query heads share one key head. With more than one token in a step, `transformers` repeats each key and value head 7 times before the attention. For 1,000 tokens in the cache, this copies 7 MB for the keys and 7 MB for the values in each layer. Many attention kernels can share the heads without a copy.

**Results that nothing reads.** `accelerate` moves each argument of a layer to the device of the layer. *Example:* the caller gives `position_ids`. A model with 40 layers then uploads the same small tensor 40 times in each step. Most models use only the rotary embedding that they made from the positions, so no layer reads these copies.

## 2. Goals

- A replayed step does only the work that its result needs.
- The rules use the commands only. They do not know a model or a library.
- The results do not change, except for rounding in attention.

## 3. Design

Two rules in `densor/replay.py` make the replayed step shorter. They work at different times:

- `fold_step` changes the attention commands of each recorded step. It changes fields only, so the number of commands stays the same.
- `_assemble` leaves the unused commands out of the plan that the workers get. The trace on the controller keeps all commands.

All checks of the recorded steps use the full list of commands. So a check cannot miss an argument because its upload is unused.

### 3.1 Attention shares the heads

The rule looks at each `SDPA_FWD` command. It replaces keys and values by the source of their copy if all of these points are true:

- A `COPY_VIEW` made the shard from a view that repeats only the dimension of the shared heads. *Example:* the shape `[1, 4, 7, 1000, 128]` with the stride `0` for the dimension of size 7.
- The attention reads all heads of the copy in the same order. It can read a part of the positions. *Example:* `[1, 28, 900, 128]` without the last 100 positions.
- The keys and the values repeat their heads the same number of times.
- The step made the source, and the copy does not change its type.
- No command between the copy and the attention writes to the copy or to its source, or frees them.
- The attention has no dropout, because its random mask has one value for each query head.

The command then has `enable_gqa=True`. The next rule leaves the copy out, unless another command reads it.

The worker selects the kernel. The fast kernels of PyTorch do not support shared heads in all cases, and then PyTorch uses its slow general kernel. In these cases the worker makes the copies itself:

| Worker | The worker copies the heads for |
|---|---|
| CUDA, 16-bit numbers | attention with a mask |
| CUDA, other types | more than 64 queries |
| CPU | `float32` |
| MPS | more than 16 queries, see `mac-layer-speed.md` |

*Example:* on an RTX 5070 Ti, 1,000 queries with a mask need 2.3 ms with shared heads and 0.5 ms with copies in `bfloat16`. In `float32`, 5 queries need 0.09 ms with shared heads and 0.20 ms with copies.

### 3.2 Unused results disappear

The rule goes from the last command to the first. A command is unused if it only fills one shard, and the step frees this shard before another command reads it. The inputs of this command then count as not read, so a chain of unused results disappears as a whole.

Only commands without other effects can disappear: `ALLOC_EMPTY`, `PUT`, `COPY_VIEW`, `UNARY`, `BINARY`, `CAT`, `MM`, and `INDEX_SELECT`. A shard that is still alive after the step always stays, for example a new cache.

A `GET` disappears if only unused commands get its value. It stays if Python reads its value, if the next step needs it, or if it is the result.

A `FREE` always stays. A free of a missing shard does nothing.

## 4. Edge cases

- **The recorded steps still run all commands.** Only the replayed steps are shorter.
- **A write to a shard of an earlier step.** The write disappears if nothing reads the shard before its `FREE`. The `FREE` stays.
- **Python uses an argument that also has an unused copy.** *Example:* the step copies a scale to the worker and also multiplies by `float(scale)`. The checks see the upload and the fixed number, so the step does not replay.
- **A layer that reads its copy of the positions.** The copies stay.
- **An operation that would fail.** An unused operation that worked in the recorded steps does not run later, so it also cannot fail later.

## 5. Compatibility

The wire format does not change. Without replay, the only change is the choice between shared heads and copies on CPU and CUDA workers.

## 6. Verification

`tests/test_shared_heads.py` and `tests/test_step_replay.py` check these points on CPU workers. The first file also passed with an MPS and a CUDA worker.

1. Attention gets the right views of the shared heads, also for a part of the positions.
2. It reads the copies when something writes to the copy or its source, when the type changes or is not known, when the heads have another order, and with dropout.
3. A cache that is cut by a changing number gives the attention of plain torch. The cut can come before or after the copies.
4. A chain of unused results disappears, also with a `GET` between two workers. A result that is read, sent, or alive after the step stays.
5. Steps with an argument that is copied three times and read once replay with the right results and send it once.
6. An argument that is only copied to a worker can change. A number that Python reads from an argument still stops the replay, also if the argument has an unused copy.

A script also compared 1,129 random step functions with plain torch and with the version before this change. There was no wrong result, and the same functions replayed.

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
