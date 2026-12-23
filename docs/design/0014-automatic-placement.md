# Automatic layer placement

- **Related:** [heterogeneous device maps](0066-hf-quantized-peft-heterogeneous-device-map.md), [step trace replay](0009-step-trace-replay.md), [awake workers](replay-awake-workers.md), [tiered memory](unified-tiered-memory.md)

## 1. Problem

A model that does not fit on one GPU needs a split. Today the user writes the `device_map` by hand, or `infer_heterogeneous_device_map` fills the devices in order of memory. That function does not know how fast a device is, and it also counts host RAM as memory of the device.

*Example:* a model with 40 layers of `Qwen/Qwen2.5-7B` has 20.8 GB of weights. On a 16 GB RTX 5070 Ti and a Mac M1 Pro, the splits that fit need between 74 and 158 ms per token. When the weights of one worker are a little larger than its memory budget, weights move in each step, and a token needs more than 1,200 ms.

## 2. Goal

A function takes a model and the connected workers, and returns a `device_map` with the predicted time per token. When the caller gives the length of the prompt and the number of new tokens, it also returns the predicted time for the prompt and for all tokens together.

- The prediction is within 15% of the measured time.
- The chosen split is within 5% of the best split that we measured.
- The planner never chooses a split that moves weights between VRAM and RAM in each step, if another split fits.

## 3. Terms

A **block** is a part of the model that stays on one worker. *Example:* `model.layers.7` is one block, and `lm_head` is another one.

A **stage** is the group of consecutive blocks on one worker. *Example:* layers 0-23 on the RTX are one stage, and layers 24-27 with the head on the Mac are the next one.

A **kind** is a group of layers that run the same operations. Two layers are of the same kind if they have the same modules, the same shapes of the weights, and the same type in the configuration. *Example:* a model with a Mamba block in the layers 0 to 6 and an attention block in layer 7 has two kinds.

The **budget** of a worker is the number of bytes that it can keep in Tier-0. *Example:* the RTX worker has 16.6 GB of VRAM and a budget of 15.8 GB. A Mac shares its memory with other programs, so its budget is the free RAM.

## 4. Cost model

Decode steps run one stage after the other, so the times add up:

```
step  = sum of all stages
stage = message time + stage overhead + layers * layer time + (head time, only in the last stage)
        + tokens in the cache * (stage token time + layers * layer token time)
```

*Example:* the measured costs in milliseconds on the two workers, for layers of the 7B model:

| Worker | Message | Stage overhead | Layer | Head |
|---|---|---|---|---|
| RTX 5070 Ti | 0.3 | 1.0 | 0.65 | 1.2 |
| Mac M1 Pro | 6.2 | 7.7 | 4.1 | 5.4 |

Ten layers on the Mac and then 30 layers and the head on the RTX need `(6.2 + 7.7 + 41) + (0.3 + 1.0 + 19.5 + 1.2) = 77` ms.

When a model has layers of different kinds, each kind has its own layer time, its own layer token time, and its own size of the cache. The stage then has the sum over its layers in place of `layers * layer time`. *Example:* a stage has three Mamba layers of 1 ms and one attention layer of 4 ms. The layers need `3 * 1 + 1 * 4 = 7` ms.

The last line matters on the Mac. *Example:* a 7B layer on the Mac needs 4.1 ms with 16 tokens and about 8 ms with 2,000 tokens. On the RTX the difference is less than 0.1 ms. The time grows evenly, so the mean time from the prompt to the longest sequence is the time at the mean length. The planner looks for the split with the shortest mean time.

### Prompt

A prompt runs all its tokens in one pass, so it needs much more work in each layer than a decode step. *Example:* a 7B layer on the Mac needs about 290 ms for a prompt of 1,000 tokens and 4 ms for a decode step. On the RTX the prompt needs 8 ms per layer.

With `new_tokens`, the search makes this sum as small as possible:

```
total  = prompt + (new tokens - 1) * step
prompt = sum of all stages
stage  = message time + stage overhead + layers * layer time + (head time, only in the last stage)
```

The costs of the prompt are measured, and are not calculated from the decode costs. The prompt gives the first new token, so the steps make one token less.

*Example:* a worker with a slow GPU and a fast link can be good for many new tokens and bad for a long prompt with few new tokens. The two cases can get two different splits.

Without `new_tokens` the planner does not measure a prompt, and the plan is the same as before.

### Memory

A stage is valid when its weights, its KV cache, and the temporary tensors of a step are not larger than the free memory. The cache and the temporary tensors grow with the batch size and the longest sequence. *Example:* replay frees old tensors in groups, so the old and the new cache of some layers are in memory together. A group waits for at most 16 other commands, so this memory does not grow with the number of layers. The 7B model needs about 9 MB for this with 2,000 tokens.

A prompt needs more temporary memory than a step. The planner measures the largest memory use of each worker during the prompt. On CUDA it uses the memory that the PyTorch allocator holds, and not the size of the tensors, because the allocator rounds sizes and keeps free blocks. *Example:* on the RTX the allocator holds 20 to 140 MB more than the tensors, for 1 to 28 layers of the 7B model. This does not grow with the number of layers, so the planner adds the largest measured number of bytes, and not a percentage. Without the memory of the prompt, a plan for the 20.8 GB model had one layer too many on the RTX. The prompt then moved up to 11 GB of weights out of the VRAM and back, and took 5.2 s in place of the predicted 2.5 s.

The **free memory** of a worker is the smallest of these values:

- its budget minus the shards that it holds,
- on CUDA, the free VRAM and the free blocks of the PyTorch allocator, minus the reserve of 384 MiB, because other programs can use the same GPU,
- on a Mac or a CPU worker, the free RAM,
- the limit from `max_memory`.

Two workers can share one memory. *Example:* two CPU workers on one host each see the same free RAM. Each worker reports a `memory_id`, and a plan uses only one worker of each memory. When the user gave both workers a limit, and the memory has space for both limits, a plan can use both. The identity of a GPU is its UUID, so it is the same in two containers. Two CPU workers in different containers on one host have different identities, and need `max_memory`.

### Measurement

`measure_placement` builds short test models with random weights on the workers, and decodes some tokens with step trace replay. Each test model runs with a short cache of 16 tokens and with a long cache of up to 4,096 tokens. The long cache and the measured steps stay below the number of positions in the configuration. *Example:* GPT-2 has a table of 1,024 positions, so its long cache has 992 tokens or less. A model with fewer than 48 positions gives an error. The planner makes the long cache from copies of the short one, because a long prompt takes longer. One more step reports the memory of the temporary tensors. Time does not depend on the values of the weights. Each `REPLAY_RUN` returns the time of its stage, and the rest of the waiting time of the controller is the message time.

Each worker needs a short and a long stage without the head, and one stage with the head. Each test model uses all workers in a chain, so two workers need only three test models:

| Test model | First stage | Last stage, with the head |
|---|---|---|
| 1 | RTX, 2 layers | Mac, 6 layers |
| 2 | Mac, 2 layers | RTX, 6 layers |
| 3 | RTX, 6 layers | Mac, 2 layers |

### Layers of different kinds

A test model is a copy of the complete model in which only some layers run. The other layers stay in the list, but they have no weights. They give their input to the next layer. So each layer keeps its position, and the planner changes no value of the configuration. This is important, because a model uses the position and the configuration in many places. *Example:* Jamba calculates from the position whether a layer is a Mamba layer or an attention layer, and GPT-Neo keeps the position in `layer_id`.

A layer that does not run also has an entry in the cache. After the prompt, this entry becomes the entry of the nearest layer of the same type that ran. *Example:* many models read the length of the sequence from the cache entry of layer 0, and layer 0 does not run in each test model.

The planner finds the kinds from the classes of the modules, the shapes of the weights, and `layer_types` in the configuration. It has no list of model families. A sliding window alone makes no new kind, because the layer runs the same operations with fewer tokens. *Example:* Gemma 2 has full and sliding layers of the same structure, so it has one kind.

Kind 0 has the most layers. The three test models above use only kind 0. Each other kind needs one more test model, in which each stage has only layers of this kind. The costs of the stage and of the head are known from the first test models, so the additional time belongs to the layers.

The growth with the cache can need a rule. If all long caches of a worker are in stages with the same number of layers, the samples cannot divide the growth between the stage and its layers. All of it then belongs to the layers. *Example:* a model has 30 Mamba layers and 2 attention layers. Only the attention layers have a growing cache, and each worker runs one of them. A stage without attention layers then gets no growth.

*Example:* a model has 3 dense layers and then 58 layers with experts. Two workers need these test models:

| Test model | First stage | Last stage, with the head |
|---|---|---|
| 1 | RTX, layers 3-4 | Mac, layers 5-10 |
| 2 | Mac, layers 3-4 | RTX, layers 5-10 |
| 3 | RTX, layers 3-8 | Mac, layers 9-10 |
| 4 | RTX, layer 0 (dense) | Mac, layer 1 (dense) |

The layers of a test model are in the order of the real model. If a kind has fewer layers than there are workers, each worker gets these layers in its own test model, and a second worker runs one or two other layers. *Example:* with only one dense layer at the start, the test models 4 and 5 are `RTX layer 0, Mac layers 1-2` and `Mac layer 0, RTX layers 1-2`.

- A model with one kind of layer needs the same test models as before, and the same time.
- With `K` kinds and enough layers of each kind, two workers need `K + 2` test models.
- A model with fewer than 8 layers has shorter stages in the test. With fewer than 3 layers, two workers cannot get one time for the stage and another one for the layer. The planner then divides the time between them.
- When each layer has another size, there would be too many kinds. With more than 6 kinds, the shapes do not count, and a layer gets a time in proportion to its bytes. If there are still more than 6 kinds, the rare ones count as kind 0, and the planner logs a warning.
- The fit and the plan count a layer as its bytes divided by the mean size of its kind. *Example:* the mean is 100 MB. A layer of 150 MB counts as 1.5 layers, in the test and in the plan. The growth with the cache uses the same count.

### Sliding windows

A layer with a sliding window of `W` tokens runs other operations when the window is full ([replay for generate](replay-generate.md), section 4.2). A measurement must stay on one side of this change:

- For each kind, the test uses the layers without a window, if there are at least two of them for each worker.
- Otherwise the long cache of the test models with this kind ends before the window is full. The other test models keep their long cache. *Example:* 32 steps follow, so a window of 512 tokens allows a cache of 464 tokens, in groups of 16.
- A window of fewer than 97 tokens has no space for a long cache. For a window of 48 tokens or fewer, the prompt fills the window before the first step.

Each sample has the real number of tokens in the cache, and the bytes of the cache are divided by this number.

The windows come from the cache that the model creates in the pass on the `meta` device below. If this pass fails, they come from the configuration. A configuration with `sliding_window` and without `layer_types` has the window in all layers.

### Fit

A least squares fit gives the costs of each worker. The chain matters: a worker that waits for another one is slower than a worker that runs all the time, and this wait is part of the real split.

A forward pass on the `meta` device finds which parts run after the layers. *Example:* OPT defines its last norm before the layers, but it runs after them, so it belongs to the last stage. The same pass shows whether a layer returns only the hidden states or also other values. A layer that does not run must return the same form.

Some models cannot run on the `meta` device. *Example:* a model reads the smallest token number in Python. The planner then uses the order in which the model defines its parts, and logs a warning. To find what the layers return, it runs one short prompt on a worker, with only the first layer of each class and kind. The other layers come after these layers, so their form is known when the prompt gets there. This run is not measured.

Some buffers are not in the checkpoint, and the model calculates them. The test model calculates them in the same way. *Example:* Gemma multiplies its embeddings by a buffer. With a zero in this buffer, all hidden states are zero, and replay cannot find the source of a payload. The values come from `_init_weights` of the nearest module around the buffer that has this function. *Example:* the function of the text decoder in Gemma 3n uses the hidden size of the decoder, and the class around the decoder does not have this size.

Some models return no cache. The planner then creates a `DynamicCache` of `transformers` for the configuration of the model. *Example:* RecurrentGemma creates a cache in its forward pass, but does not return it.

With `new_tokens`, each test model also runs one prompt after its decode steps. It has about the length that the caller gave, because the time does not grow evenly with the length. The first run with a new length is slower on some devices, and a real prompt also has a new length. So each test model runs the prompt one time, and each one uses another length. *Example:* for 1,000 tokens and three test models, the lengths are 1,002, 1,001, and 1,000. With the same length in all models, only the first model would have the additional time, and the fit would give a wrong time for a layer.

A hook waits for the work of the last worker at the start of each stage, and moves the input of the stage between two reads of the clock. This gives the message time and the run time of each stage. The time of an empty `SYNC` is subtracted. Other workers in the cluster have no effect.

For a prompt of more than 64 tokens, a prompt of 17 to 19 tokens runs first. Its memory shows how long the measured prompt can be, and the long stages keep the space of one layer free. The planner makes this check in the first test model, and again for each other kind of layer. *Example:* a Mamba layer keeps no tokens, so its prompt can have 2,000 tokens. The attention layers of the same model have a cache, and the memory has space for only 700 tokens of them. If the wanted prompt is too long for the test, the planner measures a shorter one and logs a warning. The result is then on a line through the short and the long measurement, because a part of the time does not grow with the prompt. If a worker has no space for a prompt of 64 tokens, the planner raises an error with the name of the worker.

The fit for the prompt gives no negative costs. A worker with an older version does not report its memory use. The plan then counts only the weights, the cache, and the temporary tensors of a decode step.

The largest memory use is one number for each worker, and not for each session. Other programs that use the same worker during the measurement change it, so run the planner when the workers are idle.

## 5. Search

The layers stay in order, so each worker gets one range. For each order of the workers, the planner looks for the best cut points.

- The embedding goes to the first stage and the final norm and the head go to the last stage. The controller sends token numbers and gets one token or the logits of one position, so these places add no message.
- The planner does not have to use all workers. A worker that costs more than it saves stays empty.
- The first stage can hold only the embedding, and the last stage only the norm and the head. This can make space for one more layer on a fast worker.
- Dynamic programming finds the best order and the best cuts together. A state is the set of used workers and the number of placed layers. The number of states doubles with each worker, so this is for a small number of workers.

*Example:* for two workers and 28 layers there are two orders with 27 cuts each, and two maps with only one worker.

Splitting one tensor over two workers is not part of the search. Each such layer needs at least two exchanges between the workers, and one exchange costs as much as some layers.

## 6. Results

An RTX 5070 Ti (16 GB) and a Mac M1 Pro (32 GB), connected with Tailscale. All runs use step trace replay. The times are medians in milliseconds per token. The weights are random unless the table says otherwise.

| Model | Prompt | Split | Predicted | Measured |
|---|---|---|---|---|
| 7B shape, 40 layers, 20.8 GB, real weights | 10 | Mac 9, RTX 31 (chosen) | 73 | 74-77 |
| 7B shape, 40 layers, 20.8 GB | 16 | 11 splits, 8 to 30 layers on the RTX | 76-152 | 79-158 |
| 7B shape, 40 layers, 20.8 GB | 2,000 | Mac 9, RTX 31 (chosen) | 111 | 109 |
| 7B shape, 40 layers, 20.8 GB | 2,000 | Mac 10, RTX 30 | 118 | 116 |
| 7B shape, 40 layers, link with 10 ms more delay | 16 | Mac 9, RTX 31 (chosen) | 93 | 98 |
| 14B shape, 36 layers, 22.9 GB | 16 | Mac 11, RTX 25 (chosen) | 86 | 85 |
| 14B shape, 36 layers, 22.9 GB | 4 x 1,024 | Mac 12, RTX 24 | 226 | 231 |
| 14B shape, 36 layers, 22.9 GB | 4 x 1,024 | RTX 23, Mac 13 | 249 | 250 |
| 3B shape, 36 layers, 6.8 GB | 16 | RTX only (chosen) | 13.9 | 13.7 |

- The 11 splits have a largest error of 3.9%, and the planner puts them in the measured order. Each split ran two or three times, in mixed order.
- The largest error of the runs in the table is 4.6%, with the slow link.
- **Repeated plans.** Nine plans for the 40-layer model gave 67 to 75 ms for the chosen split, and the measured time was 72 to 73 ms. Eight of them were within 5%, and one was 8% too low. For the split with 24 layers on the RTX, that one plan was 12% too low, because the Mac has more layers there. All nine chose the same split.
- CPU offload with `accelerate` needs 488 ms for the 20.8 GB model at its best setting, with 28 layers on the RTX.
- The time of a stage grows in a straight line from 1 to 24 layers.
- **Memory limit.** With one layer too many on the RTX, the weights moved in each step and a token needed more than 1,200 ms.
- **Order.** The Mac first is 4 to 5 ms faster than the RTX first, because the RTX then runs the head.
- A plan takes 8 seconds for a short sequence and about 14 seconds for 2,048 tokens.

### With a prompt

Plans with `new_tokens=64`. The time of the prompt is the time to the first token, and the total is one `densor.generate` call. The 7B model has the real weights. All times are in milliseconds.

| Model | Prompt | Split | Prompt, predicted | Prompt, measured | Step, predicted | Step, measured | Total, predicted | Total, measured |
|---|---|---|---|---|---|---|---|---|
| 7B shape, 40 layers, 20.8 GB, does not fit on one device | 1,000 | Mac 10, RTX 30 (chosen) | 2,684 | 3,228-3,282 | 103 | 105 | 9,150 | 11,409 |
| 7B, 28 layers | 1,980 | RTX 28 (chosen) | 321 | 343-362 | 21 | 22 | 1,634 | 2,519 |
| 7B, 28 layers | 1,980 | RTX 22, Mac 6 | 3,555 | 3,514-3,612 | 86 | - | 8,963 | 12,117 |

No weights moved between VRAM and RAM in the two chosen splits.

These runs are older than the [faster layers on a Mac worker](mac-layer-speed.md). With them, the planner chooses the same split for the first row, and the measured times are 3.2 s for the prompt and 80 ms per step. The planner predicts 2.2 s and 78 ms. The prompt still needs about 1 s that the planner does not count.

- **CPU offload** of the 20.8 GB model needs about 800 ms for the prompt and 597 ms per token. The 64 tokens then need about 38 s, and the plan needs 11.4 s. For an answer of fewer than about 9 tokens, CPU offload is faster, because the Mac is slow with a prompt.
- **Error of the prompt.** The prediction is within 1% for 6 layers on the Mac, 7% too low on the RTX alone, and 18% too low for 10 layers on the Mac. The last value is above the goal of 15%. The Mac needs more time for each layer when the stage is longer than in the test models, and I do not know the reason.
- **Error of the total.** The measured total is 0.9 to 3.2 s higher. At the time of this test, the first five steps of each call ran from Python, because replay recorded them. They need 0.13 to 0.3 s each on the RTX and 0.3 to 0.5 s on both workers. The planner does not count this. Now a later call for the same model records one step, and its additional time is 0.14 to 0.32 s ([Start of a call](0009-step-trace-replay.md#91-start-of-a-call)). The first call still needs 0.6 to 1.25 s more.
- **Time of the plan.** 20 to 24 s with a prompt of 1,000 to 1,980 tokens, and about 14 s without one.
- **Memory.** Without `new_tokens` the plan for the 20.8 GB model has 31 layers on the RTX. This is too many for a prompt of 1,000 tokens (see *Memory* in section 4). Use `new_tokens` when the prompt is long.


## 7. Errors and compatibility

- When no split fits into Tier-0, the planner raises an error with the bytes that the model needs and the free memory of each worker. It does not return a slow map without a warning.
- When a step of the test model fails, or when replay does not support it, the planner raises one `RuntimeError`. The text has the class of the model and the reason, and tells the user to give a `device_map`. The workers run the commands later, so an operation that fails usually fails many times. The caller gets the first error, and the planner drops the later ones.
- An error of the connection or of the memory says nothing about the model, so it keeps its own type. *Example:* when a worker has no free memory, the caller gets a `WorkerError` with `OutOfMemoryError` in its text.
- `new_tokens` needs `prompt_tokens`. If `max_tokens` is smaller than both together, the planner raises an error. `PlacementCosts.plan` also raises an error for a prompt length that was not measured.
- When a worker goes offline during the measurement, the error of the worker reaches the caller, and the temporary tensors are freed.
- The random weights do not change the random numbers of the caller.
- Existing `device_map` values do not change their meaning.

## 8. Other models

The planner must become generic. It has no rule for one model family: it reads the structure of the model and measures the rest. The measurements in section 6 use only Qwen2 shapes. In addition, small versions of 15 model families ran with two local CPU workers, a split in the middle, and a comparison of 12 tokens with `transformers`:

| Result | Families |
|---|---|
| Same tokens | Llama, Mistral, Mistral with a window, Gemma 2, Gemma 3, Qwen3, Phi-3, OLMo 2, GPT-2, OPT, GPT-NeoX, Falcon, Mamba, Mixtral, Qwen3-MoE |

Before, the planner gave an error for the three models with a window, on two workers. The errors had two causes, and replay reported the same text for both:

- **Mistral:** the mask of a full window is the same in each step, and it moves from the first worker to the second one. Replay did not accept such a payload ([step trace replay](0009-step-trace-replay.md), section 4.2).
- **Gemma 2 and Gemma 3:** the test model had a zero in the buffer that multiplies the embeddings, so all hidden states were zero. This error did not depend on the size of the window.

Mixtral and Qwen3-MoE gave an error before the choice of experts stayed on the worker ([replay for mixture-of-experts models](moe-replay.md)). That document also lists other families with experts. The planner uses the `experts_implementation` of the configuration that it gets.

These families have layers of different kinds. Small versions of them get a plan, with a configuration and with a model: Jamba, Bamba, Zamba2, Nemotron-H, Granite hybrid, LFM2, LFM2-MoE, Qwen3-Next, and OLMo-hybrid.

In a larger test, small versions of 106 families ran with two CPU workers and again with two CUDA workers. 92 of them get a plan. The others give one error with the reason:

| Families | Reason |
|---|---|
| DBRX, JetMoE, Gemma 3n, DeepSeek-V3.2, DeepSeek-V4, GLM MoE DSA, Qwen4, Qwen4-MoE | the steps do not fit one trace, so replay does not support them |
| Llama 4, DeepSeek-V2 | densor has no complex numbers |
| RWKV | the model changes the weights of layers that do not run in the test |
| xLSTM, Zamba, Mistral 4 | the model already fails in plain `transformers` in this setup |

Models with layers of different kinds also ran on real GPUs, an RTX 5070 Ti and a Mac M1 Pro. The models have 16 layers with a hidden size of 2,048, random weights, and 16-bit numbers. The prompt has 512 tokens. Each cell has the predicted and the measured time of one step in ms, for a number of layers on the Mac and on the RTX:

| Model | 3 + 13 layers | 8 + 8 layers | 13 + 3 layers |
|---|---|---|---|
| Llama (one kind) | 17.1 / 15.6 | 20.4 / 21.0 | 23.7 / 25.2 |
| LFM2 | 16.0 / 16.6 | 18.4 / 20.1 | 20.6 / 23.8 |
| Falcon-H1 (one kind) | 30.3 / 33.1 | 37.5 / 38.6 | 44.6 / 44.8 |
| Jamba | 37.1 / 41.4 | 46.6 / 51.9 | 54.4 / 60.5 |
| Qwen3-Next | 54.0 / 61.3 | 77.2 / 83.5 | 98.5 / 96.4 |

The largest difference is 13%, and the order of the splits is right for each model. The predicted prompt is longer than the fastest of three measured prompts: by about 150 ms for Llama (301 to 558 ms measured), and by 320 to 730 ms for Qwen3-Next (701 to 1,636 ms measured). The order of the splits is right here too.

These assumptions remain:

- **One list of layers.** The planner divides one list. *Example:* an encoder-decoder model has two lists, and the smaller one stays in the first stage as one block.
- **A layer needs only the layer before it.** A layer of a test model gets the hidden states of the last layer that ran. *Example:* in Gemma 3n with `num_kv_shared_layers`, the last layers use the keys and the values of an earlier layer. If this layer does not run in the test, the planner raises the error for a model that it cannot measure.
- **Shared weights count for each layer.** *Example:* all hybrid layers of Zamba2 can use one attention block. The planner counts its bytes for each layer, so it can find that a model does not fit although it fits.
- **One state of a window.** The test does not measure the mask of a full window that has more than 48 tokens. *Example:* a mask can select a slower attention kernel on CUDA. The planner does not see this time.
- **A step that replay supports.** The measurement uses replay. A model whose commands change from step to step gives an error.
- **A cache with keys and values.** The size of the cache comes from the keys and the values of one layer of each kind. *Example:* the state of a Mamba layer does not grow with the sequence. The planner does not count it.
- **No quantized checkpoint by name.** The planner gives an error, because it does not know the size of the weights.

The next step is a measurement without replay for models that replay does not support.

## 9. Verification

1. Unit tests compare the search with a complete enumeration on small random problems with two to four simulated workers.
2. A test with local workers applies the returned map and compares tokens with the CPU model.
3. Unit tests compare the search with a prompt to the complete enumeration, and check that the prompt changes the choice when it should.
4. Unit tests compare the search with the complete enumeration for layers of different kinds, for example one expensive attention layer after some cheap layers.
5. Unit tests calculate the times of the test models from known costs, and check that the fit finds these costs for one to three kinds. One case has layers of 32 different sizes, and one case has a cache that grows only in a rare kind.
6. A test lets an operation fail on each call on a worker, and checks that the caller gets the first error with the advice.
7. Unit tests check that layers that do not run have no weights, and that the prompt of each kind stays inside the free memory.
8. The runs of section 6 on the RTX 5070 Ti and the Mac M1 Pro.
