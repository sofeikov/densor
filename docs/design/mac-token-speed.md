# Faster Tokens on a Mac Worker

## 1. Problem

A Mac worker takes most of the time of a token. *Example:* a model of 20.8 GB has 10 layers on a Mac M1 Pro and 30 layers on an RTX 5070 Ti. One token needs about 78 ms, and the Mac needs 55 ms of it.

A local test repeats one step of 10 such layers (hidden size 3,584, 28 query heads, 4 key heads, `bfloat16`) with 1,000 tokens in the cache. The GPU is always busy, so the CPU is not the limit:

| Part of the step | Time |
|---|---|
| All matrix products | 33 ms (139 GB/s) |
| About 360 small operations and attention | 13 ms |
| Whole step | 47 ms |

**Why small operations take long.** PyTorch has two ways to run an operation on MPS. A Metal kernel uses the open command encoder again. A graph ends the encoder (`MPSStream::executeMPSGraph` calls `endKernelCoalescing`), and the GPU waits between two encoders. The table shows the time of one operation in a long chain with 3,584 values:

| Operation | Runs as | Time |
|---|---|---|
| `mul`, `neg`, `rsqrt` | Metal kernel | 3-5 us |
| `pow(x, 2)` | graph | 38 us |
| mean of a row | graph | 43 us |
| `float32` to `bfloat16` | graph | 30 us |
| `cat` | graph | 45 us |

*Example:* one RMS norm in `transformers` has two casts, a power, and a mean. This is about 140 us, and a layer has two of them.

## 2. Goals

- A step with one or a few tokens is faster for each model. There is no rule for one model family.
- The values stay as exact as before.
- No change to the controller or the wire format.

## 3. Design

### 3.1 Small operations

`densor/worker/metal_ops.py` has Metal kernels for the frequent operations that PyTorch runs as graphs:

- `metal_copy` copies a view into new memory and can change the type between `bfloat16`, `float16`, and `float32`.
- `metal_cat` joins tensors with the same copy kernel. It does not compile again when a cache grows.
- `metal_mean` calculates the mean of the last dimension.
- The square `pow(x, 2)` becomes `x * x`, for which PyTorch has a Metal kernel.

The normal commands and the replayed commands use them. Each function returns `None` for a tensor that it does not support, and then PyTorch does the work. Large tensors also go to PyTorch, because its graphs are faster there: more than 1 million values for a copy, more than 4 million for a join, and more than 8,192 values in a row or more than 4,096 rows for a mean.

### 3.2 Products of few rows

`metal_product` calculates `a @ b` for at most 12 rows of `a`. Each SIMD group calculates four outputs, and it reads each part of the weight only once for all rows. The memory is the limit of these products, so more rows cost almost nothing. The table shows one weight of 3,584 x 18,944 in `bfloat16`:

| Rows | PyTorch | Kernel |
|---|---|---|
| 1 | 1.04 ms | 0.90 ms |
| 3 | 0.95 ms | 0.86 ms |
| 5 | 1.28 ms | 0.90 ms |
| 9 | 2.14 ms | 0.96 ms |

The sums have 32 bits, as in PyTorch. For `bfloat16`, all values of the tests were equal to the PyTorch product. The weight must have contiguous outputs, as in a `Linear` layer.

This helps also a step that checks several guessed tokens at the same time.

### 3.3 Attention with a mask

`metal_attention` now supports a boolean mask and an additive mask. It also runs for at most 16 queries when query heads share a key head and the joined form needs more than 8 queries. Before, the worker copied the keys and values for each query head. *Example:* a step with 5 tokens, 28 query heads, and 4 key heads with 300 keys needs 0.22 ms. The copies alone take 0.23 ms for each of keys and values, and the attention after them 0.44 ms.

## 4. Edge Cases

- A tensor without values, an integer cast, a complex tensor, and a view with more than four separate dimensions go to PyTorch.
- `beta = 0` ignores the bias, also if it has a NaN.
- A query without any allowed key gives zeros, as in PyTorch on CPU and CUDA. See [exact attention scores](mac-attention-precision.md).
- An additive mask with another type than the queries becomes `float32`. *Example:* the smallest `float32` value would become minus infinity in `bfloat16`, and a query that has it for all keys would give NaN.
- A NaN keeps its meaning in a cast, but not its bits.
- A PyTorch version without `torch.mps.compile_shader`, or a GPU with another SIMD width, uses the kernels of PyTorch.

## 5. Options that were not used

- **One kernel for a chain of operations.** The generated kernel would save some more microseconds for each operation. It needs an analysis of the commands, and the products now take most of the time.
- **`float16` weights.** See [faster layers on a Mac worker](mac-layer-speed.md), section 5.

## 6. Verification

1. Each kernel gives the values of the CPU: types, views, special numbers, sizes around the SIMD width, masks, and bias.
2. An MPS worker uses the kernels in the normal commands and in replay.
3. A CPU or CUDA worker does not change.
4. Real weights give the same tokens, except where two tokens have almost the same score.
5. Times for a model that does not fit on one device.

For item 4, four prompts of about 1,000 tokens gave 64 tokens each with a model of 20.8 GB. Three calls gave the same tokens as before. In the other call, the two best tokens had the scores 10.0 and 9.9375, which are neighbours in `bfloat16`, and they changed places.

## 7. Results

The local step of section 1, median of 30 replayed steps:

| Tokens in the cache | Before | After |
|---|---|---|
| 30 | 45 ms | 35 ms |
| 1,000 | 47-48 ms | 37 ms |
| 3,000 | 53-58 ms | 42 ms |

A model of 20.8 GB that does not fit on one device, with 10 layers on the Mac and 30 on the RTX 5070 Ti. Each call has 1,000 + 64 tokens. The old and the new Mac worker ran in turns, two runs of four calls each. Other programs used a part of the Mac CPU, so the ranges are wide:

| | Before | After |
|---|---|---|
| One token | 80-90 ms | 68-75 ms |
| Whole call, without the first call of a run | 7.8-8.4 s | 7.1-7.6 s |

The prompt did not change.
