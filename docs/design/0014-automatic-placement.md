# Automatic layer placement

- **Related:** [heterogeneous device maps](0066-hf-quantized-peft-heterogeneous-device-map.md), [step trace replay](0009-step-trace-replay.md), [awake workers](replay-awake-workers.md), [tiered memory](unified-tiered-memory.md)

## 1. Problem

A model that does not fit on one GPU needs a split. Today the user writes the `device_map` by hand, or `infer_heterogeneous_device_map` fills the devices in order of memory. That function does not know how fast a device is, and it also counts host RAM as memory of the device.

*Example:* a model with 40 layers of `Qwen/Qwen2.5-7B` has 20.8 GB of weights. On a 16 GB RTX 5070 Ti and a Mac M1 Pro, the splits that fit need between 78 and 157 ms per token. When the weights of one worker are a little larger than its memory budget, weights move in each step, and a token needs more than 1,200 ms.

## 2. Goal

A function takes a model and the connected workers, and returns a `device_map` with the predicted time per token.

- The prediction is within 15% of the measured time.
- The chosen split is within 5% of the best split that we measured.
- The planner never chooses a split that moves weights between VRAM and RAM in each step, if another split fits.

## 3. Terms

A **block** is a part of the model that stays on one worker. *Example:* `model.layers.7` is one block, and `lm_head` is another one.

A **stage** is the group of consecutive blocks on one worker. *Example:* layers 0-23 on the RTX are one stage, and layers 24-27 with the head on the Mac are the next one.

The **budget** of a worker is the number of bytes that it can keep in Tier-0. *Example:* the RTX worker has 16.6 GB of VRAM and a budget of 15.6 GB. A Mac shares its memory with other programs, so its budget is the free RAM.

## 4. Cost model

Decode steps run one stage after the other, so the times add up:

```
step  = sum of all stages
stage = message time + stage overhead + layers * layer time + (head time, only in the last stage)
```

*Example:* the measured costs in milliseconds on the two workers, for layers of the 7B model:

| Worker | Message | Stage overhead | Layer | Head |
|---|---|---|---|---|
| RTX 5070 Ti | 0.3 | 1.0 | 0.65 | 1.2 |
| Mac M1 Pro | 6.2 | 7.7 | 4.1 | 5.4 |

Ten layers on the Mac and then 30 layers and the head on the RTX need `(6.2 + 7.7 + 41) + (0.3 + 1.0 + 19.5 + 1.2) = 77` ms.

A stage is valid when its weights and its KV cache are not larger than the budget. The CUDA budget already has a reserve for temporary tensors. The planner takes the longest sequence and the batch size as arguments, because the cache grows with both.

### Measurement

`measure_placement` builds short test models with random weights on the workers, and decodes some tokens with step trace replay. Time does not depend on the values of the weights. Each `REPLAY_RUN` returns the time of its stage, and the rest of the waiting time of the controller is the message time.

Each worker needs a short and a long stage without the head, and one stage with the head. Each test model uses all workers in a chain, so two workers need only three test models:

| Test model | First stage | Last stage, with the head |
|---|---|---|
| 1 | RTX, 2 layers | Mac, 6 layers |
| 2 | Mac, 2 layers | RTX, 6 layers |
| 3 | RTX, 6 layers | Mac, 2 layers |

A least squares fit gives the costs of each worker. The chain matters: a worker that waits for another one is slower than a worker that runs all the time, and this wait is part of the real split.

The layers of the test model are copies of the most common layer. A layer of another size gets a time in proportion to its bytes.

## 5. Search

The layers stay in order, so each worker gets one range. For each order of the workers, the planner looks for the best cut points.

- The embedding goes to the first stage and the final norm and the head go to the last stage. The controller sends token numbers and gets one token or the logits of one position, so these places add no message.
- The planner does not have to use all workers. A worker that costs more than it saves stays empty.
- The first stage can hold only the embedding, and the last stage only the norm and the head. This can make space for one more layer on a fast worker.
- Dynamic programming finds the best order and the best cuts together. A state is the set of used workers and the number of placed layers. The number of states doubles with each worker, so this is for a small number of workers.

*Example:* for two workers and 28 layers there are two orders with 27 cuts each, and two maps with only one worker.

Splitting one tensor over two workers is not part of the search. Each such layer needs at least two exchanges between the workers, and one exchange costs as much as some layers.

## 6. Experiments

1. **Costs.** Time a stage with 1 to 24 layers on each worker. Check that the time grows in a straight line. Repeat with another prompt length and batch size.
2. **Memory limit.** Add 7B layers to the RTX worker until the time jumps. Repeat with a larger budget.
3. **Order.** Compare RTX first with Mac first, and the head on each worker.
4. **Predictions.** Predict all splits before the measurement. Then measure the predicted best split, its neighbours, and some bad splits.
5. **New cases.** Use the same method on a model size, a prompt length, and a batch size that were not used to build it.

One of the models does not fit on one device. All measurements use replay and random weights, and one split is repeated with real weights as a control.

## 7. Errors and compatibility

- When no split fits into Tier-0, the planner raises an error that names the missing bytes. It does not return a slow map without a warning.
- When a worker goes offline during the measurement, the error of the worker reaches the caller, and the temporary tensors are freed.
- Existing `device_map` values do not change their meaning.

## 8. Other models

The planner must become generic. It has no rule for one model family: it reads the structure of the model and measures the rest. The measurements in this document use only Qwen2 shapes, and these assumptions remain:

- **One list of layers.** The planner divides one list. *Example:* an encoder-decoder model has two lists, and the smaller one stays in the first stage as one block.
- **Layers of one kind.** The test model has copies of the most common layer, and other layers get a time in proportion to their bytes. *Example:* a mixture-of-experts layer holds many experts but uses only some of them, so its time does not follow its bytes. A model that mixes such layers with dense layers needs one measurement for each kind of layer.
- **A step that replay supports.** The measurement uses replay. A model whose commands change from step to step gives an error.
- **A cache with keys and values.** The size of the cache comes from the keys and the values of the first layer. *Example:* the state of a Mamba layer does not grow with the sequence and is not counted.
- **No quantized checkpoint by name.** The planner gives an error, because it does not know the size of the weights.

The next step for this is a measurement for each kind of layer, where a kind is a group of layers with the same modules and shapes.

## 9. Verification

1. Unit tests compare the search with a complete enumeration on small random problems with two to four simulated workers.
2. A test with local workers applies the returned map and compares tokens with the CPU model.
3. The experiments of section 6 on the RTX 5070 Ti and the Mac M1 Pro.
