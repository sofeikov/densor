# Faster Layers on a Mac Worker

## 1. Problem

A Mac worker takes most of the time of a model that is split over an NVIDIA GPU and a Mac. *Example:* a model of 20.8 GB has 30 layers on an RTX 5070 Ti and 10 layers on a Mac M1 Pro. The planner measured 1 ms per layer for a prompt of 1,000 tokens on the RTX, and 204 ms per layer on the Mac.

A timer around each command of the Mac worker (`Qwen/Qwen2.5-7B`, `bfloat16`, 1,000 tokens) shows two causes:

| Phase | Largest part | Time per layer | Reason |
|---|---|---|---|
| Each new token | attention | 2.6 ms | The worker copies each key and value 7 times, because 28 query heads share 4 key heads. |
| Prompt | matrix products | about 200 ms | The M1 has no `bfloat16` arithmetic. The `bfloat16` product of MPS is slower than the `float32` product. |

## 2. Goals

- Make both phases faster for each model on MPS. There is no rule for one model family.
- Keep the results. The weights and the activations stay `bfloat16`.
- Keep the additional memory small, because the layers on a Mac can fill its memory.

## 3. Design

### 3.1 Attention with shared key heads

The worker joins the queries of all heads that share one key head. *Example:* 28 query heads with one query each and 4 key heads become 4 heads with 7 queries each. The keys and values are not copied. A mask for each head is joined in the same way.

Three kernels do not copy the keys when there are few queries, as in a step for one token:

| Keys | Kernel | Reason |
|---|---|---|
| Fewer than 1,024 | The kernel of PyTorch, if at most 8 queries are joined (`attention_with_joined_heads`) | It is the fastest one, and it gives the same error as with copies. For more than 8 queries, MPS uses another kernel, which is less exact with 16 bits. |
| 1,024 to 8,192, no mask, 16 bits | A Metal kernel of densor (`densor/worker/metal_attention.py`, section 3.2) | The kernel of PyTorch 2.8 can give wrong values here. |
| 1,024 or more, all other cases | Matrix products (`attention_with_matmul`) | They support each mask and each size. |

Time for one new token, in ms per layer, with 28 query heads and 4 key heads of 128 values:

| Keys | Copies (before) | Joined heads, kernel of PyTorch | Joined heads, matrix products |
|---|---|---|---|
| 30 | 0.14 | 0.04 | 0.35 |
| 400 | 0.63 | 0.05 | 0.31 |
| 1,023 | 1.49 | 0.10 | 0.34 |

All other cases, such as a prompt or a head that more than 8 queries share, copy the keys as before.

An MPS worker now also raises an error for an integer mask, and for a mask together with `is_causal`. Without this check, the matrix products give wrong values. An additive mask gets the type of the queries, because the kernel of MPS stops the process if the types differ. An empty batch gives an empty result.

**Inputs for the kernels of PyTorch.** The attention kernels of PyTorch 2.8 on MPS give wrong values, without an error, in some cases. Most of them are older than this change. `prepare_for_mps_attention` and the choice of the kernel now avoid them:

| Case | Solution |
|---|---|
| Few queries, and a tensor whose rows are not in the usual order. *Example:* one key head from `x.view(2, 30, 1, 64).transpose(1, 2)`: the second batch entry reads the keys of the first. | Copy the tensor into the usual order. |
| A slice with gaps between its rows, or an expanded tensor | The same copy |
| The batch sizes of queries and keys differ | Expand them to one size |
| A `scale` that differs from an earlier call with the same shapes | Multiply the queries by the factor, and call the kernel without `scale` |
| Values that are wider or narrower than the queries | Matrix products |

A prompt with a transposed tensor needs no copy, because the kernel for many queries reads it correctly.

### 3.2 A Metal kernel for a growing cache

MPS compiles a graph for the matrix products, and it compiles again for each new shape. The cache grows by one key with each token, so each token has a new shape. Attention with 1,100 keys needs 0.7 ms when the shape is known and 6.9 ms when it is new. All layers of one step have the same shape, so a step pays this once.

`metal_attention` is a small Metal kernel, which `torch.mps.compile_shader` compiles once for each type. The number of keys is an argument, not a part of the compiled code.

- One threadgroup calculates one query of one head, and it finds the key head by its number. So shared keys need no copies.
- The scores and the sums have 32 bits. Each group of threads keeps its largest score, so `exp` does not overflow. The values are divided by 8,192 for the sum, so that the sum of very large values does not overflow.
- Its time grows with the number of queries. *Example:* for 8 queries and more than 2,048 keys, the matrix products are faster, and they run.
- It returns `None` if it does not support the tensors: a mask, a type other than `bfloat16` and `float16`, more than 256 numbers for each head, more than 8,192 keys, more than 16,384 scores for each head, or a PyTorch version without `compile_shader`. Then the matrix products run.

Attention of 10 layers with 28 query heads and 4 key heads, for one new token and a cache that grows:

| Keys | Before | After |
|---|---|---|
| 900 | 13.8 ms | 1.0 ms |
| 1,100 | 28.5 ms | 2.1 ms |
| 4,000 | 77 ms | 6.1 ms |
| 8,000 | 142 ms | 11.7 ms |

### 3.3 Matrix products in blocks

`matrix_product(a, b)` in `densor/worker/matmul.py` replaces `torch.mm` and `torch.addmm` in the `MM` command, in the partial products of a sharded matrix (`MM_PARTIAL`), in replay, and in the loop over the experts of a mixture-of-experts model. For large `bfloat16` operands on MPS, it does this:

1. Divide the product into blocks of at most 2,048 rows, 3,584 inputs, and 4,096 outputs.
2. Convert the two parts of a block to `float32` and multiply them. The part of the weight keeps the numbers of one output next to each other, because MPS is slower with the other order (68 ms in place of 44 ms for one large product).
3. Add the blocks that have the same rows and outputs. Then apply `alpha`, `beta`, and the bias.
4. Round the result to `bfloat16`, and write it into the output.

All other cases call `torch.mm` or `torch.addmm` as before.

**Why blocks.** The `float32` product of MPS becomes slow for more than about 3,584 inputs. The table shows the product of 1,000 rows with a weight of 3,584 outputs and 18,944 inputs:

| Form | Time |
|---|---|
| `bfloat16` | 66 ms |
| `float32`, one block | 150-210 ms |
| `float32`, blocks of 3,584 inputs | 44 ms |

Blocks also limit the additional memory. One block has at most 2,048 x 3,584 inputs, 3,584 x 4,096 weights, and two results of 2,048 x 4,096. This is about 200 MB, and the next block uses the same memory again. *Example:* the largest product of the 7B model has a weight of 68 million values. Its full `float32` copy would need 272 MB.

**When blocks run.** The conversion of the weight takes time, so blocks need enough rows: 512 rows if the numbers of one output are contiguous, as in a `Linear` layer, and 1,024 rows for the other order. A step for one token always uses the `bfloat16` product.

The weight also needs at least 512 inputs, 512 outputs, and 1,048,576 values. *Example:* a LoRA adapter with 8 inputs has too little work in the product, and blocks would make it two times slower. If the left matrix is transposed, as in the gradient of a weight, the weight needs at least 1,024 inputs and outputs.

## 4. Results of the product

MPS already calculates a `bfloat16` product with `float32` sums. One `float32` block gives the same bits. With several blocks, the order of the sum changes, and about 0.06% of the values differ in the last bit. This is the same type of difference as between two devices.

## 5. Options that were not used

- **`float16` weights on the Mac.** A layer would take about 10% less time than with this design. But about 6% of the output values change, and a value above 65,504 overflows.
- **An own Metal kernel for the products of one token.** It reads the weights with 170 to 185 GB/s, and MPS reads them with 145 to 165 GB/s. The gain is about 0.4 ms per layer, and these products do not compile again, because their shapes stay the same.
- **A cache update without `torch.cat`.** MPS also compiles `torch.cat` for each new length, which costs about 1.5 ms per token. A copy of the parts does not compile, but it takes more time in each layer for a long cache.

## 6. Results

An RTX 5070 Ti (16 GB) and a Mac M1 Pro (32 GB), connected with Tailscale. Real weights in `bfloat16`, greedy decoding with replay. The values are ranges of the later calls. The first call of each run is not in the table.

| Model | Prompt + new tokens | Prompt, before | Prompt, after | Token, before | Token, after | Call, before | Call, after |
|---|---|---|---|---|---|---|---|
| 40 layers, 20.8 GB, does not fit on one device (Mac 10, RTX 30) | 1,000 + 64 | 3.7-3.8 s | 3.2-3.3 s | 106-107 ms | 79-80 ms | 10.6-10.8 s | 8.6-8.8 s |
| 7B (RTX 24, Mac 4 and the head) | 1,000 + 60 | 1.4-1.8 s | 1.2-1.3 s | 91-101 ms | 76-78 ms | 7.1-7.7 s | 5.9-6.2 s |

- The 7B row has three runs of the old version and one run of the final version. In two runs of an earlier version of this change, the time per token was 70 to 93 ms, so it can change between runs.
- With a prompt of 30 tokens, an earlier version of this change needed 66-67 ms per token for the 7B model, as before. Short prompts do not profit.
- **Tokens.** The four calls of the 7B model gave the same tokens as before. Of three calls of the 20.8 GB model, one is equal, and two differ from token 5. In both, the old worker gave two tokens the same score there (10.0 and 8.9375). Before that token, no best score changed by more than 0.125.

## 7. Limits

- The rules come from measurements on an M1 Pro. A newer chip with `bfloat16` arithmetic can have another best form.
- Prompts of fewer than 512 tokens keep the old products.
- A prompt still copies the shared keys, because all its queries are too many for the joined form.

## 8. Verification

1. `matrix_product` gives the values of a `float64` product within the rounding of `bfloat16`: several shapes around the block borders, transposed views, views with an offset, a bias, `alpha`, and `beta`. The normal command, a replayed command, and the loop over experts use it. So do the partial products. Narrow products do not use blocks.
2. The Metal kernel gives the values of `float64` attention: several sizes, views, shared heads, large scores, large values, NaN, and infinity. It refuses all tensors that it does not support.
3. Attention with shared heads gives the values of attention with copied heads: causal, with a boolean mask, with an additive mask, with one mask per head, and with more than one query. An empty batch and a wrong mask are checked too. A worker test uses `scale` and `is_causal` with each kernel, and another test uses each layout of the table in section 3.1.
4. Real weights give the tokens of the version before this change, except where two tokens have almost the same score.
5. Times for a 7B model and for a model that does not fit on one device.
