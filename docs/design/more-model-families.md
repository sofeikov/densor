# More Model Families on the Workers

- **Related:** [LLM core operations](issue-5-llm-core-ops.md), [step trace replay](0009-step-trace-replay.md), [trace replay for `model.generate()`](replay-generate.md)
- **Scope:** worker versions of common operations, recurrent and transformer layers, `copy.deepcopy`, `torch.autocast`, and replay for models with a linear attention cache.

## 1. Problem

An operation without a worker version uses the CPU fallback. The controller reads the operands, calculates on its CPU, and sends the result back. *Example:* `floor` of a tensor of 1 MB moves 2 MB over the network. A step with a fallback whose data changes also cannot replay.

Many model families need one or two such operations. *Example:* GPT-OSS divides one integer tensor by another one, and Apertus uses `expm1` and `maximum`.

Four more things did not work:

- `nn.LSTM`, `nn.GRU`, `nn.MultiheadAttention`, and `nn.TransformerEncoder` in evaluation mode call an operation that PyTorch has only for its own devices.
- `densor.generate` ran each token of a state-space model from Python, because it did not know the cache layer.
- `copy.deepcopy` of a densor tensor failed.
- `torch.autocast("densor")` failed.

## 2. Goals

- The result is the same as on the CPU: values, `NaN`, type, shape, `out=`, in-place writes, and gradients.
- There is no rule for one model family.
- A new operation uses existing worker commands where this is possible.

## 3. Operations

### 3.1 New worker kernels

| Kind | Operations |
|---|---|
| Unary | `floor`, `ceil`, `round`, `trunc`, `expm1`, `reciprocal`, `leaky_relu` |
| Binary | `maximum`, `minimum`, `pow` with a tensor exponent |

Operands get the result type of PyTorch before the kernel runs. *Example:* `expm1` of an `int64` tensor first casts it to `float32`. An integer tensor divided by an integer tensor also gives `float32`.

### 3.2 Operations from other operations

`densor/runtime/ops_composite.py` builds these operations from existing ones, so they need no new worker command:

| Operation | Built from |
|---|---|
| `max(dim)`, `min(dim)` | `amax` and `argmax`, or `amin` and `argmin` |
| `clamp` with tensor limits | `maximum`, then `minimum` |
| `var`, `std`, `var_mean`, `std_mean` | two reductions, in `float32` for 16-bit numbers. New versions of PyTorch use `var_mean` for group norm |
| `baddbmm` | `bmm`, then `add` |
| `isin` with at most 64 values | `eq` with each value, then `any` |
| `logical_and`, `logical_or`, `logical_xor`, `logical_not` | comparison with zero, then the bitwise operation |
| `index_copy` | an index write |
| `native_batch_norm` | multiply and add in evaluation mode, `layer_norm` of each channel in training mode |
| `upsample_nearest` (1D, 2D, 3D, and `nearest-exact`) | one `index_select` for each image dimension |

*Example:* a static cache writes one position with `index_copy_(2, position, keys)`. The worker gets the position and writes the keys into its shard.

Group norm in PyTorch calls `native_batch_norm` in training mode, with one channel for each group. So it runs on the workers too.

### 3.3 Broadcasting on one worker

Operations with two operands and `where` now accept more shapes:

- Two tensors without dimensions, such as `loss_a + loss_b`.
- An operand that must be repeated on its worker. *Example:* `where(mask, scores, -inf)` with a mask `[1, 1, 4, 4]` and scores `[2, 8, 4, 4]`.
- An operand that `expand` made. The worker gets the small tensor and repeats it.

The stored result must have its full shape. So an expanded operand stays expanded when no other operand gives the shape of the result. *Example:* `where(mask, 0.0, -1.5)` with a mask `[1, 1, 12, 12]` that is expanded to `[2, 1, 12, 12]` stores two rows. If the worker stored one row, a read of the whole result would still look right, and a read of the second row would fail.

The operand that gives the layout of the result always stays on its worker, also when its type is not the type of the result. The worker converts it. The other operands go to that worker in the request if they are elsewhere. *Example:* `where(x > 0, x, n)` with `x` of shape `[5]` on two workers and an integer `n` of shape `[1, 1]` runs on the worker of `n`.

### 3.4 Types of `out=`

An operation calculates in the common type of its operands, and then writes to `out`. `clamp` with tensor limits follows this rule too. *Example:* `clamp` of the `int64` value `2**33` to the limits 0 and 10 with an `int32` destination gives 10. If PyTorch does not allow the conversion, for example from `float32` to `int64`, the call raises the PyTorch error.

### 3.5 Errors that this work fixes

- `any` over the first dimension of a tensor on several workers joined the results of the workers with `all`. *Example:* `[True, False, False, False].any()` on two workers gave `False`.
- `batch_norm` in training mode did not update the running mean and variance.

## 4. Recurrent and transformer layers

`densor/composite_ops.py` registers the operations that PyTorch sends to a device for these layers:

| Layer | Operation |
|---|---|
| `nn.LSTM`, `nn.LSTMCell` | `_thnn_fused_lstm_cell` |
| `nn.GRU`, `nn.GRUCell` | `_thnn_fused_gru_cell` |
| `nn.MultiheadAttention` in evaluation mode | `_native_multi_head_attention` |
| `nn.TransformerEncoderLayer` in evaluation mode | `_transformer_encoder_layer_fwd` |

Each function uses normal PyTorch operations on densor tensors. It is registered above autograd, so the gradients come from these operations.

Two details follow the CPU:

- The CPU gives `NaN` for a query whose keys are all masked, but the attention kernel gives zero. The function writes the `NaN`.
- `nn.TransformerEncoder` packs a padded batch into a nested tensor. densor has no nested tensors. `_nested_tensor_from_mask_left_aligned` returns `False`, so the encoder keeps the padded batch. The results of the real tokens are the same. The results of the padding are zero on the CPU, and other numbers on densor.

## 5. Copies and autocast

`copy.deepcopy` of a densor tensor copies the values on the workers. Tensors that share memory share it again after the copy. *Example:* in `copy.deepcopy([table, table[1:4]])`, the new slice is a view of the new table. A view with another type, such as `view(torch.int32)`, gets its own memory. The function replaces `torch.Tensor.__deepcopy__` for densor tensors only.

`torch.autocast("densor", dtype=torch.bfloat16)` has three groups of operations:

- Matrix products, convolutions, attention, recurrent cells, and `prelu` use the chosen type.
- `softmax`, `log_softmax`, `softplus`, `exp`, `expm1`, `log`, `pow`, `reciprocal`, `rsqrt`, layer norm, group norm, and the losses use `float32`.
- All other operations keep the types of their operands.

*Example:* a `float32` model in this context multiplies its weights in `bfloat16` and calculates the loss in `float32`. The weights and their gradients stay `float32`. A type that is not `bfloat16` or `float16` switches autocast off with a warning.

`torch.autocast("cpu")` has the same rules for products, convolutions, `prelu`, and losses, except for `mv` and `addmv`. densor also has these two, as GPU backends do. A rule belongs to one overload of an operation. *Example:* `nn.Conv1d(8, 4, 3, padding="same")` calls `conv1d.padding`, not `conv1d`, so both names are in the list.

## 6. Replay with a linear attention cache

A state-space layer such as Mamba keeps a state of fixed size. `transformers` updates it in place, in the cache layers `LinearAttentionLayer` and `LinearAttentionAndFullAttentionLayer`. The commands of each step are then the same, and `densor.generate` now replays them.

Some models keep their state in attributes of the modules, not in the cache. *Example:* RecurrentGemma sets `self.recurrent_states` to a new tensor in each step. A replayed step does not run Python, so the attribute would stay old. A second call would then start with a wrong state.

The check has no model names. In the first step after the prompt, `densor.generate` compares the tensors that the modules hold before and after the step. It looks at attributes, buffers, lists, tuples, and dictionaries. If a tensor object is new, each token runs from Python, with one warning.

*Limit:* the check does not see a state that a module updates in place, or that is in an object of another class. A module that updates its state in place is safe during one call, because the workers do the same update.

## 7. Limits

- These operations still use the CPU fallback: `round` with decimals, `isin` with an empty list or more than 64 values, and `multinomial`.
- A tensor that is split over several workers and transposed still uses the fallback for elementwise operations, because each worker has a part of each row.
- The gradients of batch norm, group norm, and `upsample_nearest` use the fallback.
- `index_copy_` accepts a negative index, and PyTorch raises an error.
- `plan_placement` still gives an error for Nemotron-H, Jamba, LFM2, Qwen3-Next, Zamba2, Granite MoE hybrid, and GPT-Neo. Its test models do not fit these families. `densor.generate` with a `device_map` works.
- `pickle` of a densor tensor still fails.
- On a Mac worker, `max(dim)` and `min(dim)` give the right value for a row with a `NaN`, but the index is not the one of the `NaN`. PyTorch does the same on MPS.
- A Mac worker has no `conv_transpose3d` in 16 bits, because PyTorch does not have it on MPS. `torch.autocast` selects 16 bits for it, so it raises an error there.

## 8. Verification

1. The new operations give the CPU result without a fallback, on one and two workers: with `NaN`, integers, mixed types, broadcasting, views, `out=`, and in-place writes. The tests also read single elements at the end of the stored data, to find a result with missing rows. `where`, `addcmul`, and `addcdiv` also run with operands of different types on different workers.
2. LSTM, GRU, multi-head attention, and the encoder give the CPU results and gradients.
3. Each autocast rule has a case that checks the type of the result. If `torch.autocast("cpu")` has the same rule, the test also compares the type and the values with the CPU.
4. `densor.judge` has cases for the new operations.
5. Small models with random weights from `transformers` 5.27.1 give the CPU tokens on two CPU workers, with greedy decoding, with sampling, with prompts of other lengths, and with a batch of two.

Results of check 5, with 16 or 24 new tokens in each call. In all of these calls the tokens are equal to the plain CPU model. The first three rows also ran with `bfloat16` weights.

| Families | Replay before | Replay now |
|---|---|---|
| Mamba, Mamba-2, Falcon-Mamba, Falcon-H1, Nemotron-H, Jamba, Bamba, LFM2, LFM2-MoE, Qwen3-Next, Zamba2, Granite MoE hybrid, OLMo hybrid | no | yes |
| GPT-OSS, Ministral 3, MiMo-V2-Flash, PhiMoE, Apertus, XGLM, GPT-Neo, Falcon with ALiBi | no | yes |
| RecurrentGemma | no | no, because its modules keep the state |
| BLOOM, DiffLlama, DeepSeek-V3, GLM-4 MoE Lite, Kimi Linear, Qwen3.5, Gemma 4 | no | yes, together with the rules in `local-data-stays-local.md` and `replay-counters.md` |
| Gemma 3n, DBRX, JetMoE | no | no, because the steps do not fit a trace |

Both columns come from the same script, with the code before and after this change. 52 families that replayed before still replay.

The final code ran with 106 families. 101 of them give the tokens of the plain CPU model on two CPU workers, and 89 replay. The other 5 do not run: Llama 4 and DeepSeek-V2 need complex numbers, and xLSTM, Zamba, and Mistral 4 already fail in plain `transformers` in this setup.

On two CUDA workers, 99 of the 101 families give the same tokens, and the same 89 replay. The greedy tokens of AFMoE and one sampled call of JetMoE differ from the CPU. For both models, the logits of densor are equal to the logits of plain PyTorch on CUDA in every bit, so the difference is between CUDA and the CPU.
