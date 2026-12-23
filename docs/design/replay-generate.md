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

The inputs keep their names. Many processors of `transformers` return only keyword inputs, and the first parameter of `generate()` is not the token IDs for each model. *Example:* Whisper gets `densor.generate(model, input_features=features)`. `densor.generate` keeps token IDs and masks on the CPU, because the controller chooses the tokens. It moves all other tensors, such as `input_features` or `pixel_values`, to the device of the model.

`prompt_lookup_num_tokens` and `assistant_model` do not change the tokens, but they make generation faster. With them, each step checks several guessed tokens: see [speculative decoding](speculative-decoding.md).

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

The same rule applies to a generation call that runs without replay, for example with beam search.

A normal forward call does not know if a new tensor is a temporary result, so this rule is not the default there. `densor.whole_batches(model)` turns it on:

```python
with torch.no_grad(), densor.whole_batches(model):
    logits = model(input_ids.to("densor:0")).logits     # 8 rows stay together in each layer
```

The context does nothing if a weight is not on one worker.

It also works for a training step, if `backward()` starts in the context. Autograd runs the backward pass in its own thread. It copies the thread state of PyTorch into this thread, but not a Python `threading.local`. So the rule is in the state of PyTorch. *Example:* one training step of a small Llama model with four rows on two workers. The backward pass needs 71 synchronous messages without the context and 35 with it. A backward pass that starts outside the context does not have the rule.

*Limit:* the results of all rows use the memory of one worker.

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

### 4.3 Batches with left padding

A batch of prompts with different lengths has padding on the left. *Example:* the attention mask of the prompts `[5, 11, 2]` and `[9]` is `[[1, 1, 1], [0, 0, 1]]`.

`transformers` gives this 2D mask to the model in each step. The model reads its sum in Python, because a mask of ones needs no operation. The sum changes in each step, so the steps do not fit a trace.

A mask with four dimensions, `[B, 1, 1, S]`, is already in the form of the attention scores. `transformers` uses it as it is and reads nothing. So `densor.generate` keeps such a mask on a worker. Each step adds one column to it. The position IDs also stay on a worker, and each step adds one to them. If they came from the controller, a later call with other padding would not fit the trace. *Example:* the next positions are `[3, 1]` in one call and `[4, 1]` in the next, so only one row moved.

Not each model accepts this mask. *Example:* a model with ALiBi positions computes them from the 2D mask. There is no attribute that tells this for all models. So `densor.generate` compares:

1. The prompt runs with the 2D mask, as in `transformers`.
2. A test mask hides the padding and also the first half of the tokens of each row. *Example:* for the mask `[[1, 1, 1, 1], [0, 0, 1, 1]]`, the test mask is `[[0, 0, 1, 1], [0, 0, 0, 1]]`.
3. One step runs on a copy of the cache with the test mask in the 2D form, and one step with it in the 4D form. The copy shares the tensors, because a growing layer makes new tensors in each step.
4. If the logits are equal, one more step runs with a 4D mask that hides nothing. The logits must now change by more than ten times the tolerance. Only then the test has a clear answer.
5. If the model passes, the call uses the 4D mask. If not, each token runs from Python with the 2D mask, and a warning tells the reason.

The 4D mask is first `True` and `False`, the form for `scaled_dot_product_attention`. If this form fails, the mask is `0` and the smallest number, the form for `attn_implementation="eager"`.

The padding of the batch alone cannot decide. *Example:* a prompt for GPT-2 with `eager` attention has 3,500 tokens and one padding token. With only this token hidden, the wrong form (`True` and `False`) changes the logits by a factor of 0.00005. That is below the tolerance of 0.0001, so the wrong form looks right. Later batches with more padding would give wrong tokens.

A clear answer stays for the model, so later calls do not repeat the test. These cases give no answer, so only the current call runs from Python, and the next call tests again:

- The mask has almost no effect on the logits of this prompt.
- A worker or its connection fails during the test. *Example:* a worker has no free memory. The warning contains this error.

The test runs before the first step that the call needs, and not directly after the prompt. *Example:* a prompt of 512 tokens fills the position table of a GPT-2 model with 512 positions. With `max_new_tokens=1`, there is no position for another step, and the test does not run.

A full sliding window needs another mask in each step. A batch with padding and a full window uses the normal loop.

### 4.4 A value that changes

A guard is a value that the model read in Python during the recorded steps. Replay checks that it stays the same. *Example:* GPT-2 asks in each step if the token is the padding token. The answer is `False` in the recorded steps. When one row of a batch ends, its next token is the padding token, and the answer is `True`.

A changed guard does not mean that a worker failed. It means that the recorded commands can be wrong. `StepReplay` raises `ReplayGuardError`, a kind of `ReplayError`. The controller still has all tokens, so `densor.generate` goes on:

1. The cache gets the state from before the call.
2. The model runs the prompt and all new tokens from Python, as one long prompt. The attention mask, the position IDs, and the other arguments grow with the rules of the model.
3. A new `StepReplay` records the next steps.

The controller chooses each token only once, after the model gives its logits. So a failed guard uses no random number, and a seed gives the same tokens. *Limit:* one long prompt can round differently from single steps, as in each cache of `transformers`.

After three restarts in one call, the other tokens run from Python. Each restart logs a warning. A worker error still raises `ReplayError`.

### 4.5 The cache of the caller

In a chat, the cache of one turn is the start of the next turn:

```python
cache = DynamicCache(config=model.config)
ids = densor.generate(model, ids, cache=cache, max_new_tokens=128)
ids = torch.cat([ids, next_question], dim=1)
ids = densor.generate(model, ids, cache=cache, max_new_tokens=128)   # runs only the new tokens
```

Replay records after a prompt of any length, so a filled cache is no problem. The checks of the sliding window and of the rotary embedding count the cached tokens too. The caller can pass the whole sequence, or only the new tokens with the attention mask of the whole sequence.

After replay, the Python cache does not have the tokens of the replayed steps. The workers have them. Each step makes the keys of a layer under a new shard ID, which grows by a constant (section 4.1 of [step trace replay](0009-step-trace-replay.md)). `StepReplay.latest()` uses this to find the keys of the last step. *Example:* the last recorded step made the keys as shard 1,040 with 12 tokens, and each step uses 50 shard IDs. After 6 replayed steps, the keys are shard 1,340 with 18 tokens. A copy of this shard goes into the Python cache, one tensor at a time. The copy stays on the worker of the layer. On another worker, each step of the next turn would move data between the workers for each layer.

This happens when the caller passed the cache, or when `return_dict_in_generate=True` returns it. The cache then has all tokens except the last one, as in `transformers`.

The cache of the caller stays valid after an error. It gets the state from before the call, and the error continues.

These caches use the normal loop:

- a cache with other layers than growing and sliding-window layers;
- a cache without windows for a model with a sliding window, if the sequence becomes longer than the window. *Example:* `DynamicCache()` in place of `DynamicCache(config=model.config)` for Mistral with a window of 4,096 tokens and a chat of 5,000 tokens.

*Limit:* until the call ends, the workers also keep the tensors that a filled cache had before the call. They are needed for a restart.

## 5. Cases without replay

The normal loop of `transformers` runs, with one warning that tells the reason, in these cases:

- beam search, an encoder-decoder model, `use_cache=False`, or `synced_gpus`;
- a batch with padding, if the model does not accept a 4D mask, if the test of the mask has no answer, or if a sliding window is full (section 4.3);
- a sliding window that becomes full during the call (section 4.2);
- a `longrope` or `dynamic` rotary embedding that changes its form during the call. *Example:* the border is 4,096 tokens, the prompt has 4,000 tokens, and the call can make 200 new tokens. A `dynamic` embedding changes with each longest text, so each call that goes beyond the border uses the normal loop;
- a cache with other layers than the growing, sliding-window, and linear attention layers of `transformers`, such as a static cache. Section 4.5 has the rules for a cache that the caller passed;
- modules that keep a state outside the cache, such as RecurrentGemma ([more model families](more-model-families.md), section 6). Here the loop of `densor.generate` runs, and calls the model from Python for each token;
- `output_attentions` or `output_hidden_states`;
- `inputs_embeds`;
- inputs on densor together with logits processors, because these processors keep tensors on the device of the inputs. `densor.generate` moves the inputs to the CPU first.

If the model gives steps that do not fit a trace, `StepReplay` calls the model from Python for all steps. The result is the same. *Example:* a model on `densor:0` without a `device_map` is split evenly over two workers. Its token lookup does not fit a trace ([section 4.2 of step trace replay](0009-step-trace-replay.md)). For replay on several workers, put each weight on one worker with a `device_map`.

Another example is a mixture-of-experts model with `experts_implementation="eager"`, which reads the chosen experts in Python. The default of `transformers` replays ([replay for mixture-of-experts models](moe-replay.md)).

## 6. Limits

- With `return_dict_in_generate=True`, the `cache` of the result is `None` if a layer has other tensors than keys and values.
- The first batch with padding for a model runs three or four more steps from Python, to test the mask.
- The first call for a model records four steps or more. For a short answer, most steps are then recorded, and replay gives little. Later calls record one step. A new batch size, another mode such as sampling after greedy decoding, or another kind of cache is a new kind of step. The last four kinds stay.
- A call for a model with a forward hook of the user always records four steps or more, because the hook can start later.
- The prompt of a call with a full sliding window leaves another view of the cache than a step does. Such a call records one step more.
- A worker error during replay raises `ReplayError`. The call does not continue from Python. A changed guard does (section 4.4).
- Two equal best logits can give another token than the CPU `argmax`, because the devices choose differently. This is the same without replay when the inputs are on densor.

## 7. Verification

1. A small model with the generation interface of `transformers` gives the same tokens as its CPU copy on one and two workers: greedy, sampling with a seed, a batch with an early end, a processor, and a streamer. A batch has the same number of segments as one row.
2. Each case without replay calls the normal loop. A model with one mask for all layers gives the tokens of the CPU model on one and two workers, for a window that is never full, already full, and full during the call. A model that is split evenly over two workers also gives these tokens, without replay.
3. Ambiguous arguments do not start a replay, and later steps with one answer do. A changed argument gives the correct result or `ReplayError`, never an old value.
4. A real `transformers` model with random weights gives the same results as `model.generate()`. This test runs when `transformers` is installed.
5. A later call with a longer or shorter prompt runs the model from Python for one step only. A new batch size, sampling mode, window, or weight gives the tokens of the CPU model. If one number, text, or payload byte of a recorded step changes, the step does not fit the trace.
6. Real models on the RTX and the Mac, with a model that is larger than the RTX memory: ms per token and tokens, with and without replay, and CPU offload.
7. A batch with padding gives the tokens of the CPU model with replay. A model that rejects a 4D mask, and a model that ignores it, give the same tokens without replay. A long first prompt with one padding token does not choose a wrong mask. A prompt that fills the position table works with one new token. A worker error during the test does not stop replay in later calls.
8. A model that reads a value in Python gives the same tokens and the same next random number when this value changes one time or many times, also in a later chat turn. A worker error raises `ReplayError` and does not start the call again.
9. Three chat turns with one cache give the tokens and the cache of the CPU model, with the whole sequence or only the new tokens as input. After a worker error, the cache has the state from before the call.
10. A forward and a backward step in `whole_batches` give the values of the CPU model, and no new tensor of the two passes is split.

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

### 8.2 Padding, changed values, and chat turns

A model of 20.8 GB that does not fit on one device, with 10 layers on a Mac M1 Pro and 30 on an RTX 5070 Ti. Each call gives 32 new tokens. The batch has prompts of 400 and 280 tokens. The first call of a run is not in the ranges for the batch.

| | Before | After |
|---|---|---|
| Batch of two prompts with padding | 17.7-22.6 s | 4.8-5.0 s |
| First chat turn, 400 tokens | 7.5-8.0 s | 3.7-4.3 s |
| Second chat turn, 30 new tokens | 6.5-6.6 s | 2.6-2.7 s |

All tokens are equal before and after. The other results of this section are from small models on CPU workers.

The next table is from `transformers` 5.27.1 on two local CPU workers. The models have four layers and random weights. Each batch has four rows of 30 tokens with 0, 3, 6, and 9 padding tokens, and 24 new tokens. That is the prompt and 23 steps. All tokens are equal to plain `transformers` on the CPU: greedy, sampling with top-p, and sampling with logits. The returned logits and caches are equal too.

| Model | Replayed steps, first sampled call | Replayed steps, later call |
|---|---|---|
| Llama, Qwen2, Mistral, Mixtral | 19 | 22 |
| Gemma 2, Gemma 3 (window not full) | 19 | 22 |
| GPT-2, OPT, Falcon, Phi, GPT-NeoX | 19 | 22 |
| Gemma 2 with a full window | 0, normal loop | 0, normal loop |
| Falcon with ALiBi, BLOOM | 0, no 4D mask | 0, no 4D mask |

- Later calls with other lengths and other padding also record one step. This was tested with Llama and with Qwen2-VL, which has three positions for each token.
- The numbers are the same without padding, except GPT-2 with 19 steps in the later call. Llama, Gemma 2, GPT-2, OPT, Falcon, and Mixtral were also tested with `attn_implementation="eager"`, and Llama, GPT-2, and Mixtral in `bfloat16`.
- Greedy decoding of a random model often repeats tokens. Such steps are ambiguous (section 3), so fewer steps replay. *Example:* GPT-2 with padding replays 6 of 23 greedy steps, and Falcon replays none, with or without padding.
- GPT-2 with a padding token that sampling chooses: the call stopped with `ReplayError` before. Now it restarts one or two times in 60 tokens and replays 47 to 51 of 59 steps. The tokens and the next random number are equal to the CPU.
- Three chat turns with 8 new tokens each: Llama replays 15 of 21 steps with one cache, and gives the tokens and the cache of the CPU. The same is true for a batch, for padding, and when only the new tokens are the input.
- Whisper and BLIP-2 with keyword inputs give the right tokens, without replay. LLaVA replays.
