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

CUDA has an error of 0.13% in the first case. A decode step without a mask was exact, because it uses the fast kernel or the Metal kernel of densor. So the error was in the prompt, in steps with several tokens, and in batches with a mask.

## 2. Goals

- The attention of a Mac worker is as exact as the attention on CUDA, for each model, mask, and number of tokens.
- No step gets slower, and a long prompt does not need more memory.

## 3. Design

`attention_with_matmul` already calculates the scores with 32 bits. It now runs all cases with 16-bit inputs for which PyTorch rounds the scores:

- a mask, or
- `is_causal`, or
- more than 8 queries, after query heads that share a key head are joined.

The Metal kernel `metal_attention` also has 32-bit scores, and it is faster for small steps. It runs for one query, and for at most 16 queries if the queries times the keys are at most 4,096. *Example:* a step with 9 tokens and 1,000 keys takes 0.53 ms with matrix products and 0.86 ms with the Metal kernel. With 100 keys, the times are 0.40 and 0.15 ms.

**Parts.** All scores of 8,000 tokens with 28 heads need 7 GB in `float32`. So `attention_with_matmul` calculates at most 2^27 scores (0.5 GB) at one time, for some of the queries. With `is_causal`, a part does not read the keys after its last query. This saves up to half of the work.

| Prompt | Before | Now |
|---|---|---|
| 300 tokens | 1.7 ms | 1.6 ms |
| 1,000 tokens | 11.5 ms | 11.4 ms |
| 3,000 tokens | 87 ms | 71 ms |
| 6,000 tokens | 338 ms | 214 ms |

## 4. Edge cases

- `float32` inputs keep the kernels of PyTorch.
- Dropout keeps its own way. With a seed, it already has 32-bit scores.
- A mask with one row for all queries stays whole in each part.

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

- Random tensors give scores near zero, so the older tests did not find the error. The new test adds one large common direction to the queries and the keys. It runs each mask, both 16-bit types, shared and separate heads, and 1 to 60 queries. With the old code, 50 of its 96 cases fail.
- Parts of 1, 7, 19, and 20 queries give the result of one call for each kind of mask.
- The routing tests check which kernel runs for each shape.
