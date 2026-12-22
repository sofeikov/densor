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

`attention_with_matmul` handles attention with at most 8 queries and at least 1,024 keys, because the native kernel of PyTorch 2.8 can give wrong values there. It now does two things differently:

- It joins the queries of all heads that share one key head. *Example:* 28 query heads with one query each and 4 key heads become 4 heads with 7 queries each. The key and value tensors are not copied. The scores get their normal shape back before the mask and the softmax.
- It also runs for fewer than 1,024 keys if heads share keys, because the native kernel needs the copies too.

### 3.2 Matrix products in blocks

`matrix_product(a, b)` in `densor/worker/matmul.py` replaces `torch.mm` and `torch.addmm` in the `MM` command, in replay, and in the loop over the experts of a mixture-of-experts model. For large `bfloat16` operands on MPS, it does this:

1. Divide the product into blocks of at most 2,048 rows, 3,584 inputs, and 4,096 outputs.
2. Convert the two parts of a block to `float32` and multiply them. The part of the weight keeps the numbers of one output next to each other, because MPS is slower with the other order (68 ms in place of 44 ms for one large product).
3. Add the blocks that have the same rows and outputs. Then apply `alpha`, `beta`, and the bias.
4. Round the result to `bfloat16`, and write it into the output.

All other cases call `torch.mm` or `torch.addmm` as before.

**Why blocks.** The `float32` product of MPS becomes slow for more than about 3,584 inputs. The table shows the product of 1,000 rows with a weight of 3,584 outputs and 18,944 inputs:

| Form | Time |
|---|---|
| `bfloat16` | 66 ms |
| `float32`, one block | 150 ms |
| `float32`, blocks of 3,584 inputs | 44 ms |

Blocks also limit the memory. One block needs at most 59 MB for its part of the weight.

**When blocks run.** The conversion of the weight takes time, so blocks need enough rows: 512 rows if the numbers of one output are contiguous, as in a `Linear` layer, and 1,024 rows for the other order. A step for one token always uses the `bfloat16` product.

## 4. Results of the product

MPS already calculates a `bfloat16` product with `float32` sums. One `float32` block gives the same bits. With several blocks, the order of the sum changes, and about 0.06% of the values differ in the last bit. This is the same type of difference as between two devices.

## 5. Options that were not used

- **`float16` weights on the Mac.** A layer would take about 10% less time than with this design. But about 6% of the output values change, and a value above 65,504 overflows.
- **An own Metal kernel for one token.** It reads the weights with 170 to 185 GB/s, and MPS reads them with 145 to 165 GB/s. The gain is about 0.4 ms per layer.

## 6. Limits

- The rules come from measurements on an M1 Pro. A newer chip with `bfloat16` arithmetic can have another best form.
- Prompts of fewer than 512 tokens keep the old products.

## 7. Verification

1. `matrix_product` gives the values of a `float64` product within the rounding of `bfloat16`: several shapes around the block borders, transposed views, views with an offset, a bias, `alpha`, and `beta`.
2. Attention with shared heads gives the values of attention with copied heads: causal, with a boolean mask, with an additive mask, with one mask per head, and with more than one query.
3. Real weights give the tokens of the version before this change.
4. Times for a 7B model and for a model that does not fit on one device.
