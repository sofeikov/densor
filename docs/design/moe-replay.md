# Replay for Mixture-of-Experts Models

- **Related:** [step trace replay](0009-step-trace-replay.md), [replay for `model.generate()`](replay-generate.md), [automatic placement](0014-automatic-placement.md), [native `_grouped_mm`](0048-qwen4-moe-gdn-ple-native-ops.md)
- **Scope:** run the decode steps of models with experts from the workers, and measure these models with the placement planner.

## 1. Problem

In a mixture-of-experts layer, a router chooses some experts for each token. *Example:* Mixtral has eight experts in each layer and uses two of them for a token. The choice changes from token to token.

Replay needs steps that send the same commands. The choice of experts is no problem if it stays in tensors on the worker. It is a problem if the controller reads it and puts it into a request.

`densor.generate` ran these models from Python, and `densor.plan_placement` raised an error.

## 2. What the library does

`transformers` 5.27.1 has one switch for the code of the experts, `experts_implementation`. I ran small Mixtral and Qwen3-MoE models with four layers on CPU workers with `torch` 2.9.1, before this change:

| `experts_implementation` | Code that runs on densor | Replay | Messages in a step, one worker |
|---|---|---|---|
| not set (`auto`) | `grouped_mm` | no: *the payload of command 59 is a constant and also equal to a response* | 18 from Python |
| `grouped_mm` | `grouped_mm` | no, same reason | 18 from Python |
| `batched_mm` | `batched_mm` | yes | 10 from Python, 1 in replay |
| `eager` | a Python loop over the chosen experts | no, the call fails: densor cannot serialize a one-element index with a stride | — |

- `auto` compares the memory speed of known devices. It does not know densor, so it always takes `grouped_mm`. This code calls `torch._grouped_mm`, and not its own fallback loop.
- `batched_mm` copies the weights of the chosen experts for each token. This is slow for large experts, so `grouped_mm` is the better default.

`grouped_mm` has fixed shapes. All data-dependent values in the requests come from densor itself. For each layer, the controller reads four small tensors that the worker already has:

1. Two indexes, in `hidden_states[perm // top_k]` and `rows[inv_perm]`. `_handle_index_select` reads the index and sends it back as a payload.
2. The offsets of the two `_grouped_mm` calls. `_handle_grouped_mm` reads them and writes them into the request as `local_offs`. *Example:* `[0, 1, 1, 1, 1, 2]` means that one token uses expert 1 and one token uses expert 5.

## 3. Design

**Index.** If the source of an index operation is on one worker, and the whole index is on the same worker, the request has `index_id` and `index_view`. The payload is empty, and the controller does not read the index. The worker already accepts these fields for embeddings.

**Offsets.** If all expert weights of a `_grouped_mm` call are on one worker, and the offsets are on the same worker, the request has `offs_id` and `offs_view` in place of `local_offs`. The output then has all rows of the input, so the controller needs no offset.

**Worker.** The native CUDA kernel takes the offsets as a tensor. CPU and MPS workers use a loop over the experts, which needs numbers. The worker reads the offsets only when this loop starts, after the attempt with the native kernel. This is one read on the worker, and it replaces a round trip to the controller.

Replay needs no rule for experts. The choice of experts is data in a shard on the worker.

**Unchanged cases.** The controller still reads the values in these cases:

- the source or the expert weights are split over workers, because each worker then needs its own part;
- the index or the offsets are on another worker, or split.

With split expert weights, all tokens of a step can use the experts of one worker. The other workers then get no rows and return an empty result. Before, this gave an error.

**Reason in the error.** Some operations give a result whose size depends on the data. *Example:* `nonzero` in the Python loop over the experts. densor already knows these operations, because they need a synchronization. The recorder now stores their names. If the steps do not fit a trace, `StepReplay.reason` names the operation and the two options that work. The planner error and the warning of `generate` contain this text. The rule uses only the operation, and not the model.

densor does not change `experts_implementation`. The default works, and another choice of the user stays.

## 4. Errors and order

- The index and the offsets are used by a queued command. A later free or write of these shards comes after it on the same connection, so the worker sees the correct values.
- An index out of range fails on the worker, and the error arrives at the next synchronization. This is the same as before, because the controller did not check the range.
- The worker converts the offsets to contiguous `int32` values, which the native kernel needs.

## 5. Compatibility

There is no new command. `offs_id`, `offs_view`, `index_id`, and `index_view` were already part of the worker requests. The loop of an old CPU or MPS worker does not read the offsets, and such a worker can give an error for `offs_id`. Update the workers and the controller together.

## 6. Limits

- `experts_implementation="eager"` cannot use replay. Python reads which experts are used and sends other commands. The model runs from Python, `densor.generate` gives a warning, and the planner gives an error.
- An index with one element and a stride still gives an error if the controller must read it. *Example:* the index is on another worker than a whole source.
- Expert weights that are split over several workers do not use replay. The model runs from Python. A `device_map` with whole layers on a worker does not split them.
- Other parts of a model can still need a read. Section 8 lists the families that were tried.
- A negative index in `x[index]` does not work, with and without this change. A whole source gives an error, and a source that is split over workers gives rows of zeros.
- The planner uses random weights. A random router uses all experts about equally, and a trained router may not. The planner also gives a layer without experts a time in proportion to its bytes ([automatic placement](0014-automatic-placement.md), section 8).
- The planner uses the `experts_implementation` of the configuration or the model that it gets. For a checkpoint name, it uses the default. For another choice, pass `AutoConfig.from_pretrained(name, experts_implementation="batched_mm")`.

## 7. Verification

1. Indexes on the same worker, on another worker, split, and on the CPU, for whole and split sources: plain, strided, empty, and `int32` indexes give the values of `torch`. An index on the worker of the source is not read by the controller. A negative index and an index that is too large give an error for `index_select` on a whole source.
2. `_grouped_mm` with the weights and offsets on one worker sends no payload and causes no read. An expert without tokens, rows after the last offset, offsets of type `int64`, strided offsets, and offsets on another worker give the correct rows. Split weights use the old path, also when one worker gets no rows.
3. A small model with experts gives the tokens of its CPU copy on one and two workers. It has at most three segments, and the chosen experts change during replay.
4. A step that uses `nonzero` does not replay, and the reason names the operation.
5. Mixtral and Qwen3-MoE from the real library, on one and two workers, with `densor.generate` and the planner.

## 8. Results

The models are small and have random weights: four layers, six experts in each layer, two experts for each token. They ran on CPU workers with `transformers` 5.27.1 and `torch` 2.9.1, with the default experts code. With two workers, each worker has two layers. Each call makes 44 tokens. A message is a request that the controller waits for.

| Model | Workers | Loop before | Messages before | Loop now | Messages in a recorded step | Messages in a replayed step | Tokens equal to `transformers` on the CPU |
|---|---|---|---|---|---|---|---|
| Mixtral | 1 | normal | 18 | replay | 2 | 1 | yes |
| Mixtral | 2 | normal | 23 | replay | 7 | 2 | yes |
| Qwen3-MoE | 1 | normal | 18 | replay | 2 | 1 | yes |
| Qwen3-MoE | 2 | normal | 23 | replay | 7 | 2 | yes |

- A batch of two, greedy and sampled, also replays on two workers with two messages for each step and equal tokens.
- `plan_placement` and `measure_placement` gave an error for all four rows before. Now they return a plan. The tokens are equal with the `device_map` that the planner makes for an even split over two workers.
- With `eager`, the planner error is now: *the payload of command 61 has no known source. The step uses aten::nonzero, so its commands depend on the data. If this chooses experts, load the model with experts_implementation='grouped_mm' or 'batched_mm'*. `densor.generate` runs these models from Python with 70 messages for each step on one worker and 89 on two, and the tokens are equal. Before, the call failed.
- With expert weights that are split over two workers, both models run from Python and the tokens are equal, with each of the three options.

Small versions of eight other families with the same experts code ran in the same way:

| Result | Families |
|---|---|
| Replay, planner result, and equal tokens on one and two workers | OLMoE, Qwen2-MoE, GLM-4-MoE, ERNIE 4.5 MoE, Granite MoE |
| Normal loop with equal tokens, and a planner error | DeepSeek-V3, gpt-oss, Phi-MoE |

In the second group, the controller no longer reads indexes or offsets. Other parts of these models cause the reads: `view_as_complex` for the positions in DeepSeek-V3, a scalar in `where` in gpt-oss, and the weights of `layer_norm` in Phi-MoE.

No GPU was used for the runs above.

I also ran a Mixtral and a Qwen3-MoE model with random weights (four layers, six experts, `float32`, two sequences, 52 tokens) on an RTX 5070 Ti, on an M1 Pro, and with two layers on each. All six runs replayed and gave the same tokens as the CPU, and the planner returned a plan for both models. This run found one error: a Metal worker converted the counts of the experts to `float64` before it copied them to the CPU, and Metal has no `float64`. The worker now copies them first.

There is no time for a large model with experts yet.
