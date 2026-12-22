# Automatic layer placement

- **Related:** [heterogeneous device maps](0066-hf-quantized-peft-heterogeneous-device-map.md), [step trace replay](0009-step-trace-replay.md), [awake workers](replay-awake-workers.md), [tiered memory](unified-tiered-memory.md)

## 1. Problem

A model that does not fit on one GPU needs a split. Today the user writes the `device_map` by hand, or `infer_heterogeneous_device_map` fills the devices in order of memory. That function does not know how fast a device is, and it also counts host RAM as memory of the device.

*Example:* `Qwen/Qwen2.5-7B` needs 1,340 ms per token when all 28 layers are on a 16 GB RTX 5070 Ti, because the weights are a little larger than the memory budget of the worker. With four layers on a Mac, it needs about 70 ms.

## 2. Goal

A function takes a model and the connected workers, and returns a `device_map` with the predicted time per token.

- The prediction is within 15% of the measured time.
- The chosen split is within 5% of the best split that we measured.
- The planner never chooses a split that moves weights between VRAM and RAM in each step, if another split fits.

## 3. Terms

A **block** is a part of the model that stays on one worker. *Example:* `model.layers.7` is one block, and `lm_head` is another one.

A **stage** is the group of consecutive blocks on one worker. *Example:* layers 0-23 on the RTX are one stage, and layers 24-27 with the head on the Mac are the next one.

The **budget** of a worker is the number of bytes that it can keep in Tier-0. *Example:* the RTX worker has 16.6 GB of VRAM and a budget of 85% of it.

## 4. Cost model

Decode steps run one stage after the other, so the times add up:

```
step = sum over stages (stage overhead + sum over blocks (block time on this worker))
     + sum over messages (message time)
```

A stage is valid when its weights, its KV cache, and a reserve for temporary tensors are not larger than the budget.

- **Block time** is measured on each worker with random weights of the same shapes. Time does not depend on the values.
- **Message time** is measured with the worker, not calculated from the bandwidth. A hidden state of one token has only a few kilobytes, so latency decides.
- **KV cache** grows with the number of tokens. The planner takes the longest sequence and the batch size as arguments.

## 5. Search

The layers stay in order, so each worker gets one range. For each order of the workers, the planner looks for the best cut points.

- The embedding goes to the first stage and the final norm and the head go to the last stage. The controller sends token numbers and gets one token or the logits of one position, so these places add no message.
- All workers do not have to be used. A worker that costs more than it saves stays empty.
- With few workers, the planner tries all orders. For one order, dynamic programming over (layer, worker) finds the best cuts.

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

## 8. Verification

1. Unit tests compare the search with a complete enumeration on small random problems with two to four simulated workers.
2. A test with local workers applies the returned map and compares tokens with the CPU model.
3. The experiments of section 6 on the RTX 5070 Ti and the Mac M1 Pro.
