# Exact Attention Scores on a Mac Worker

- **Related:** [faster tokens on a Mac worker](mac-token-speed.md), [faster layers on a Mac worker](mac-layer-speed.md)

## 1. Problem

A model with some layers on a Mac gave other logits than the same model on CUDA. The test runs `Qwen/Qwen2.5-7B` in `bfloat16` with a text of 1,700 tokens and compares 48 positions with plain PyTorch on an RTX 5070 Ti:

| Layers on the Mac | Largest difference of a logit | Median of the positions |
|---|---|---|
| 0 of 28 | 0.00 | 0.00 |
| 4 of 28 | 4.58 | 1.28 |

These numbers are for one pass over the whole text. On CUDA alone, one pass and single tokens differ by at most 0.50. So 4.58 is much more than the normal rounding.

The reason is the attention of PyTorch 2.8 on MPS. It has a fast kernel for a few queries without a mask, and a general one. The general kernel rounds the scores to the type of the inputs before softmax. A `bfloat16` number has 8 significant bits. *Example:* the real score is 100.24, and `bfloat16` near 100 has only multiples of 0.5. The kernel uses 100.0. Softmax is an exponential function, so the weight of this key changes by 21%.

The table shows the relative error of the attention output, with the real queries, keys, and values of the first layer:

| Case with 300 queries | MPS before | MPS now |
|---|---|---|
| `bfloat16`, 300 keys | 14% | 0.2% |
| `bfloat16`, 1,500 keys | 32% | 0.2% |
| `float16`, 300 keys | 0.7% | less than 0.2% |
| `float16`, 1,500 keys | 6.8% | less than 0.2% |

CUDA has an error of 0.13% in the first case. A decode step without a mask was exact for this model, because it uses the fast kernel or the Metal kernel of densor. So the error was in the prompt, in steps with several tokens, and in batches with a mask.

The fast kernel exists only for heads with 64, 96, or 128 numbers. *Example:* with 256 numbers for each head, as in Gemma, also each decode step had an error of 5% to 13%.

## 2. Goals

- The attention of a Mac worker is as exact as the attention on CUDA, for each model, mask, and number of tokens.
- A step does not get slower, except for a small and known cost, and a long prompt does not need more memory.
- A query without any allowed key gives zeros, as on CPU and CUDA.

## 3. Design

`attention_with_matmul` already calculates the scores with 32 bits. It now runs all cases with 16-bit inputs for which PyTorch rounds the scores:

- a mask, or
- `is_causal`, or
- more than 8 queries, or more queries than keys, after query heads that share a key head are joined, or
- a head width other than 64, 96, or 128.

The Metal kernel `metal_attention` also has 32-bit scores. It runs for at most 16 queries and at most 16,384 scores of one head. MPS compiles the matrix products for each new number of keys, and a decode step always has a new number. This costs about 5 ms for each step, and the Metal kernel does not have this cost. *Example:* ten layers with 5 tokens and 900 keys take 7 to 8 ms with the Metal kernel and 13 ms with matrix products.

**Parts.** All scores of 8,000 tokens with 28 heads need 7 GB in `float32`. So `attention_with_matmul` calculates at most 2^27 scores (0.5 GB) at one time, for some of the queries. With `is_causal`, a part does not read the keys after its last query. This saves up to half of the work.

**Masks.** Two small Metal kernels in `metal_ops.py` handle the mask. `metal_add_mask` adds a boolean or additive mask to the scores in place. For 28 x 1,500 x 3,000 scores and a `bfloat16` mask it needs 8 ms, and the addition of PyTorch needs 24 ms. `metal_allowed_rows` tells for each query if the mask allows any key. PyTorch compiles its operations again for each new number of keys. In a decode step with a growing mask, they need 3 to 4 ms for each layer when nothing else runs, and the kernel needs 0.25 ms. A mask that the kernels do not support, for example with a stride, uses PyTorch.

One causal attention call on a worker, with 28 query heads and 4 key heads of width 128:

| Prompt | Before | Now |
|---|---|---|
| 10 tokens | 0.4 ms | 0.3 ms |
| 30 tokens | 0.4 ms | 0.7 ms |
| 100 tokens | 0.7 ms | 0.8 ms |
| 300 tokens | 2.0 ms | 2.0 ms |
| 1,000 tokens | 14.5 ms | 14.5 ms |
| 3,000 tokens | 96 ms | 80 ms |
| 6,000 tokens | 354 ms | 227 ms |

So a prompt of 17 to 200 tokens needs 0.1 to 0.3 ms more for each layer, once for each prompt.

The same call with a mask of shape `[1, 1, L, L]`:

| Case | Before | Now |
|---|---|---|
| Additive mask, 300 tokens | 2.0 ms | 2.4 ms |
| Additive mask, 1,000 tokens | 12.6 ms | 12.2 ms |
| Additive mask, 3,000 tokens | 93 ms | 95 ms |
| Boolean mask, 3,000 tokens | 93 ms | 93 ms |
| Additive mask, 4 texts of 1,000 tokens, 16 heads of width 64 | 18.0 ms | 19.4 ms |
| Additive mask, 8 texts of 300 tokens, 16 heads of width 64 | 4.6 ms | 5.7 ms |

A decode step of a `float32` model with a mask needs about 2 ms more for 28 layers, because the worker looks for queries without an allowed key.

## 4. Edge cases

- `float32` inputs keep the kernels of PyTorch where these are fast, because their scores are exact.
- Dropout keeps its own way. With a seed, it already has 32-bit scores.
- A mask with one row for all queries stays whole in each part.
- **A query without any allowed key.** `transformers` makes such rows for the padding at the start of a shorter text in a batch. PyTorch gives zeros on CPU and CUDA, but NaN on MPS. In the next layer, one NaN reaches all other tokens of the text. The worker now finds these queries in the mask and gives zeros, for each type.
- A number of key heads that does not divide the number of query heads raises an error. Before, PyTorch stopped the worker process if there were more key heads than query heads.

## 5. Options that were not used

- **The PyTorch kernel with `float32` inputs.** It is also exact, and 25% faster for 1,000 tokens. But it needs a copy of each shared key head, and it keeps memory for each new shape: 14 GB in place of 7 GB for 8,000 tokens in parts.
- **`float16` in place of `bfloat16`.** Its scores are also rounded, and large values become infinite.

## 6. Results

The largest difference of a logit to plain PyTorch on CUDA:

| Layers on the Mac | One pass over the text, before | Now | Single tokens, before | Now |
|---|---|---|---|---|
| 0 of 28 | 0.00 | 0.00 | 0.00 | 0.00 |
| 4 of 28 | 4.58 | 0.38 | 2.74 | 0.62 |
| 12 of 28 | not measured | 0.32 | not measured | 0.56 |

The 20.8 GB model that does not fit on one device (10 layers on a Mac M1 Pro, 30 on the RTX) keeps its speed: 67 to 70 ms per token, and 7.1 to 7.3 s for a prompt of 1,000 tokens and 64 new tokens. Before, a call took 7.2 to 7.6 s.

## 7. Tests

- Random tensors give scores near zero, so the older tests did not find the error. The new test adds one large common direction to the queries and the keys. It runs each mask, both 16-bit types, shared and separate heads, 1 to 60 queries, and four head widths. With the old code, 61 of its 128 cases fail.
- Parts of 1, 7, 19, and 20 queries give the result of one call for each kind of mask.
- A query without an allowed key gives zeros in each kernel, and a NaN in the inputs stays.
- The two mask kernels give the same bits as PyTorch for each type, seven shapes, and a mask that is part of a larger tensor.
- The routing tests check which kernel runs for each shape.
