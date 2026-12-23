# Trace Replay for `model.generate()`

- **Related:** [step trace replay](0009-step-trace-replay.md), [#9](https://github.com/sofeikov/densor/issues/9)
- **Scope:** run the decode steps of a `transformers` generation call with `StepReplay`, with greedy decoding, sampling, logits processors, stopping criteria, and streaming.

## 1. Problem

`StepReplay` needs a decoding loop that the user writes. Most programs call `model.generate()`. `StepReplay` also cannot sample: the controller chooses the token, so no response of a worker contains it, and the steps do not fit a trace.

## 2. API

```python
inputs = tok("The capital of France is", return_tensors="pt")
out = densor.generate(model, **inputs, max_new_tokens=128, do_sample=True, streamer=streamer)
```

`densor.generate(model, ...)` takes the arguments of `model.generate()` and returns the same result on the CPU. It calls `model.generate(custom_generate=densor.replay_generate)`, so `transformers` still prepares the configuration, the processors, and the stopping criteria.

`model.generate(..., custom_generate=densor.replay_generate)` also works directly. In this form `transformers` does not give the `streamer` to the custom function, so streaming needs `densor.generate`.

## 3. Inputs of a step

`StepReplay` now passes tensors to the step function:

```python
step = densor.StepReplay(forward)      # forward(token) returns logits
logits = step(token)                   # token is a CPU tensor
```

A payload that is equal to an argument, or to a part of it at a fixed position, comes from that argument. *Example:* `forward` uploads the token `[[785]]`. In each replayed step, the first segment gets the new token that the caller passed.

The recorder compares bytes, so a rule is needed when more than one source fits:

- A payload can come only from an argument of the same type.
- An argument that also fits a constant or a linear payload is ambiguous. *Example:* the tokens `17, 18, 19, 20` at the positions `17, 18, 19, 20`. The recorder cannot tell which payload is the token.
- An argument that fits at two positions is ambiguous. *Example:* a batch with two equal rows on two workers.
- An argument that also fits an earlier read of the same step is ambiguous. *Example:* a step reads its own prediction, and the caller passes the correct token, which is the same for some steps. The read of an uploaded argument is an exception, because it always gives the argument.
- An argument that also fits a read of the step before is not ambiguous. The payload comes from the argument, because a decoding loop passes the last token back. *Limit:* a step that uploads its own last result, and also gets the same value as an argument, follows the argument.

An ambiguous step does not start a replay. Recording continues until a window of four steps has one answer.

An argument must keep its shape and type.

Python can also use an argument without uploading it as it is, for example as a number, as an index, or after a cast. Replay cannot follow such a value. If it changes in the recorded steps, they do not fit a trace. If it is constant in these steps and changes later, the call raises `ReplayError` before the step runs. *Example:* `forward(token, temperature)` uses `float(temperature)`. Replay runs while the temperature stays `1.0`, and `2.0` raises an error.

## 4. Decoding loop

1. The prompt runs from Python and is not recorded.
2. The controller chooses the token from the logits, with the processors and the sampling of `transformers`.
3. `StepReplay` runs the model for this token. The first call for a model records four steps or more. A later call with the same kind of step records one step, because `densor.generate` keeps the traces of each model ([Fewer recorded steps](0009-step-trace-replay.md#44-fewer-recorded-steps)). The other steps are replayed.
4. The stopping criteria run on the controller after each token.

For greedy decoding without processors, the worker computes the `argmax`, and one token ID crosses the network. In all other cases the logits of the last position cross the network. *Example:* Qwen2.5 has 151,936 `bfloat16` logits, which are 304 KB for each token.

Sampling uses the CPU generator of the controller, so the same seed gives the same tokens with and without replay.

### 4.1 Batches on several workers

densor splits a new tensor with several rows over all workers, because it cannot know if the tensor is a temporary result ([compute follows the weights](compute-follows-weights.md), section 4.4). In a pipeline placement, the layers then collect these rows again. Each collection is a round trip through the controller.

Inside a generation call, all new tensors are results of the model. If each weight is on one worker, `RUNTIME.whole_tensors(worker)` keeps each new tensor of the thread on the worker of the current layer. *Example:* a batch of three rows with two layers on each of two workers needs two segments for each token, the same as one row. If that worker is offline, the new tensors go to the first worker that is online.

### 4.2 Sliding windows

Some models limit the cache of a layer to a window of `W` tokens. *Example:* Mistral with `sliding_window=4096`. The cache layer of `transformers` then keeps the last `W - 1` tokens.

The operations of a step depend on the state of the window:

| State before the step | Cache | Mask |
|---|---|---|
| Fewer than `W - 1` tokens | grows by one token | none |
| `W - 1` tokens | moves by one token and keeps its size | `W` values, all `True` |

Each state fits a trace, but no trace covers the change from one state to the other. Replay does not see the change. *Example:* with `W = 32`, a prompt of 12 tokens, and 40 new tokens, a trace from the first state continues without a mask after token 32, and gives wrong tokens.

So `densor.generate` looks at the window of each cache layer before the first token. Replay runs in these two cases:

- **The window is never full.** The longest result has `W` tokens or fewer. The end-of-sequence token can only make the call shorter, so `max_length` is the right limit.
- **The window is already full.** The prompt has `W - 1` tokens or more.

Each layer is checked alone. *Example:* one layer has a full window of 32 tokens, and another layer keeps all tokens. In all other cases the normal loop runs, and the warning names the longest `max_length` that works. The same is true when a window is not full and the call has no maximum length.

`StepReplay` also gets the number of calls until a window becomes full as `max_calls`. This is a second check.

## 5. Cases without replay

The normal loop of `transformers` runs, with one warning that tells the reason, in these cases:

- beam search, an encoder-decoder model, `use_cache=False`, or `synced_gpus`;
- a batch with padding, because its attention mask grows in each step;
- a sliding window that becomes full during the call (section 4.2);
- a `longrope` or `dynamic` rotary embedding that changes its form during the call. *Example:* the border is 4,096 tokens, the prompt has 4,000 tokens, and the call can make 200 new tokens;
- a cache with other layers than the growing, sliding-window, and linear attention layers of `transformers`, such as a static cache, or a cache that the caller passed;
- modules that keep a state outside the cache, such as RecurrentGemma ([more model families](more-model-families.md), section 6). Here the loop of `densor.generate` runs, and calls the model from Python for each token;
- `output_attentions` or `output_hidden_states`;
- `inputs_embeds`;
- inputs on densor together with logits processors, because these processors keep tensors on the device of the inputs. `densor.generate` moves the inputs to the CPU first.

If the model gives steps that do not fit a trace, `StepReplay` calls the model from Python for all steps. The result is the same. *Example:* a model on `densor:0` without a `device_map` is split evenly over two workers. Its token lookup does not fit a trace ([section 4.2 of step trace replay](0009-step-trace-replay.md)). For replay on several workers, put each weight on one worker with a `device_map`.

Another example is a mixture-of-experts model with `experts_implementation="eager"`, which reads the chosen experts in Python. The default of `transformers` replays ([replay for mixture-of-experts models](moe-replay.md)).

## 6. Limits

- With `return_dict_in_generate=True`, the `cache` of the result is `None`, because the Python cache does not follow the replayed steps.
- The first call for a model records four steps or more. For a short answer, most steps are then recorded, and replay gives little. Later calls record one step. A new batch size, another mode such as sampling after greedy decoding, or another kind of cache is a new kind of step. The last four kinds stay.
- A call for a model with a forward hook of the user always records four steps or more, because the hook can start later.
- The prompt of a call with a full sliding window leaves another view of the cache than a step does. Such a call records one step more.
- A worker error during replay raises `ReplayError`. The call does not continue from Python.
- Two equal best logits can give another token than the CPU `argmax`, because the devices choose differently. This is the same without replay when the inputs are on densor.

## 7. Verification

1. A small model with the generation interface of `transformers` gives the same tokens as its CPU copy on one and two workers: greedy, sampling with a seed, a batch with an early end, a processor, and a streamer. A batch has the same number of segments as one row.
2. Each case without replay calls the normal loop. A model with one mask for all layers gives the tokens of the CPU model on one and two workers, for a window that is never full, already full, and full during the call. A model that is split evenly over two workers also gives these tokens, without replay.
3. Ambiguous arguments do not start a replay, and later steps with one answer do. A changed argument gives the correct result or `ReplayError`, never an old value.
4. A real `transformers` model with random weights gives the same results as `model.generate()`. This test runs when `transformers` is installed.
5. A later call with a longer or shorter prompt runs the model from Python for one step only. A new batch size, sampling mode, window, or weight gives the tokens of the CPU model. If one number, text, or payload byte of a recorded step changes, the step does not fit the trace.
6. Real models on the RTX and the Mac, with a model that is larger than the RTX memory: ms per token and tokens, with and without replay, and CPU offload.

## 8. Results

The model does not fit on one device: 40 layers in `bfloat16`, 20.8 GB, on a 16 GB RTX 5070 Ti. It is Qwen2.5-7B with 12 layers repeated, so the speed is real but the text has no meaning. 26 layers run on the RTX, and 14 layers and the head run on a Mac M1 Pro. CPU offload uses `accelerate` with the same 26 layers on the RTX. All values are medians in ms per token, or per step for the batch.

| Call | CPU offload | densor without replay | densor with replay |
|---|---|---|---|
| Greedy | 556 | 394 | 119 |
| Sampling with top-p and repetition penalty | not measured | 379 | 163 |
| Sampling, batch of 2 | 557 | 3,840 | 180 |

- These values are from before [workers stayed awake](replay-awake-workers.md). A greedy token now needs 97 ms.
- The replay column shows the second half of an 80-token call. Over the whole call, with the recorded steps, the averages are 136, 173, and 203 ms.
- Sampling sends 304 KB of logits for each row and token from the Mac.
- Without replay, a batch of 2 is split over both workers in each layer. With replay it stays whole (section 4.1), so this row shows both changes.
- Replay gives bit-equal logits to the same loop and placement without replay. This was checked with Qwen2.5-0.5B on the RTX and the Mac: greedy, and a sampled batch of 2, with 40 tokens each.
- Plain `model.generate()` splits the rows of a batch over both devices. Its logits differ by up to 0.4 from the replay loop, because the devices round differently. A sampled batch can therefore give other tokens.

### 8.1 Sliding windows

The table is from `transformers` 5.27.1 on local CPU workers. The models are small, with random weights and a window of 32 tokens. Each case ran twice: greedy with one row, and sampling with two rows. All tokens are equal to the plain CPU model.

I also ran the three models with a full window (prompt of 40 tokens, 30 new tokens, two rows) on an RTX 5070 Ti, on an M1 Pro, and with two layers on each. All nine runs replayed and gave the same tokens as the CPU.

| Case | Prompt + new tokens | Gemma 2 | Gemma 3 | Mistral |
|---|---|---|---|---|
| Never full, 1 and 2 workers | 8 + 24 | replay | replay | replay |
| Full from the start, 1 and 2 workers | 40 + 30 | replay | replay | replay |
| Full during the call, 1 and 2 workers | 12 + 40 | normal loop | normal loop | normal loop |

The limits are exact. A result of 32 tokens replays, and a result of 33 tokens does not. A prompt of 31, 32, or 33 tokens replays, and a prompt of 30 tokens with 24 new tokens does not. When a test skips this check, `max_calls` stops the call before the first step with other operations.

Models that are split evenly over two workers run from Python. Seven small models (Mistral with windows of 200 and 4,096 tokens, Gemma 2, Gemma 3, Llama, Qwen3, and GPT-2) gave the tokens of the CPU model in 8 of 8 calls with 60 new tokens each.
