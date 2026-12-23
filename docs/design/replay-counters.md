# Trace Replay With Counters

- **Related:** [step trace replay](0009-step-trace-replay.md), [replay for `model.generate()`](replay-generate.md)
- **Scope:** the replay engine can run a step whose sequence length grows by a different number each time. The loop that guesses tokens is not part of this document.

## 1. Problem

Speculative decoding guesses `K` tokens and lets the model check all of them in one step. The step has always `K + 1` tokens: the last correct token and the guesses. The model accepts some of the guesses. The cache then holds the keys and values of wrong guesses, so the next step first cuts them off.

Two things stop replay for such a step:

1. **The numbers do not grow by a constant.** *Example:* `K = 3`, and the steps give 1, 2, and 3 new tokens. The end of the position range is 32, 33, 35, and 38. Replay accepts only a constant growth, for example 32, 33, 34, 35.
2. **A step with more than one token leaves the direct kernels.** With one token, a tensor after `transpose(1, 2)` is still contiguous. With `K + 1` tokens it is not. PyTorch then keeps the transposed memory order for the result of an elementwise operation. The worker gets an empty shard and a write through a view, and both use the slow command handler. In a 4-layer Qwen2 model, this is 48 more commands in each step. It also affects a step with a fixed number of tokens.

## 2. Counters

A **counter** is an integer that the caller knows before each step and that explains how the numbers of the step change. *Example:* for the step above, two counters are enough:

- `length`: the number of valid tokens in the cache before the step;
- `physical`: the number of tokens in the cache before the cut.

Each integer in the commands must be `base + rate_1 * counter_1 + rate_2 * counter_2 + ...` with whole rates. *Example:* the end of the position range is `length + 4`, so its rates are `(1, 0)`. The cut cache is a view into the larger old cache, so its stride depends on the old length. With 4 heads of 8 values, the stride of the batch is `32 * physical`, and its rates are `(0, 32)`.

Shard IDs are the exception. They still grow by a constant in each step, because each step makes the same number of tensors.

## 3. API

```python
step(*args, counters=(length, physical))
```

`step_fn` gets the counters as Python integers behind its tensors: `step_fn(*args, *counters)`. All calls of one `StepReplay` must have the same number of counters. Without counters, everything stays as before.

This example needs only `torch` and `densor`. The step cuts the cache, adds `K + 1` rows to it, and attends to all valid rows.

```python
import torch
import densor
from densor.judge.cluster import LocalCluster

K = 3

with LocalCluster(num_workers=1, device="cpu"):
    table = torch.randn(50, 32, generator=torch.Generator().manual_seed(0)).to("densor:0")
    cache = [torch.zeros(1, 4, 0, 8, device="densor:0")]

    def run(tokens: torch.Tensor, length: int, physical: int) -> torch.Tensor:
        """Cut the cache to ``length`` rows and run ``K + 1`` tokens."""
        past = cache[0][:, :, :length] if length < physical else cache[0]
        rows = table[tokens.to("densor:0")].view(1, K + 1, 4, 8).transpose(1, 2)
        position = torch.arange(length, length + K + 1, device="densor:0").to(torch.float32)
        rows = rows * torch.cos(position * 0.1)[None, None, :, None]
        cache[0] = torch.cat([past, rows], dim=2)
        return (rows @ cache[0].transpose(2, 3)).sum(-1).cpu()

    length = physical = 0
    with densor.StepReplay(run) as step:
        for accepted in (4, 1, 2, 4, 3, 1, 1, 4, 2):
            replayed = step.replaying
            step(torch.randint(0, 50, (K + 1,)), counters=(length, physical))
            print(length, physical, "replayed" if replayed else "recorded")
            physical = length + K + 1
            length += accepted
```

A loop for speculative decoding follows these rules:

- The number of tokens in a step is always `K + 1`. If there are fewer guesses, the loop adds any tokens as guesses, and the model rejects them.
- The step function cuts the cache before it runs the model, for example with `cache.crop(length - physical)`.
- During recording, both counters must vary (section 4.2). If a text always gives the same number of accepted tokens, the loop can cut one more token and calculate it again. *Example:* the loop calls the step with `length - 1` and gives the last two correct tokens and `K - 1` guesses. The result for the first of them is already known.
- If the operations change at a certain length, for example when a sliding window becomes full, the caller must stop there. This is the same rule as without counters.

## 4. Recording

### 4.1 Commands that do not depend on the counters

A trace has one list of commands, so the commands must not depend on the value of a counter. A base tensor needs no view in a command, and a cut cache needs one. *Example:* if the model accepts all guesses, nothing is cut, and `CAT` had `in_views = [None, ...]`. In the next step, it had `in_views = [{"shape": ..., "stride": ...}, ...]`.

While a step with counters is recorded, `CAT` always sends the view of each input. A step without counters sends the same commands as before.

### 4.2 Rates

For counters, the recorder needs `max(4, n + 2)` neighbouring steps, where `n` is the number of counters. With two counters this is four steps, as before. It compares each step with the first one:

1. The differences of the counters must have the rank `n`. If they do not, more than one answer is possible, and recording continues. *Example:* if `length` and `physical` both grow by 1 in each step, the recorder cannot tell them apart. A counter that never changes also gives no answer.
2. The recorder solves the linear equations for the rates of each integer, rounds them to whole numbers, and checks the result exactly in all steps. If an integer does not fit, the steps do not fit a trace. *Example:* the values 0, 1, 4, 9 for `length` 0, 1, 2, 3 have no whole rate.

The recorder solves the equations on the CPU, also if the default device of PyTorch is densor. A command to a worker would use shard IDs between two steps, and the steps would not fit.

The window has at least one more step than the equations need. A step with the same counters as another step checks nothing, so `n + 2` steps of the window must have different counters. Then at least one step checks the rates. *Example:* a step reads row `a * a`, and `a` is 1, 2, 1, 2. The rate 3 fits all four steps, but it gives row 7 for `a = 3`. The recorder waits for a third value of `a`.

`max_record` is never smaller than the window. *Example:* with 12 counters, the window has 14 steps, so the default `max_record` of 12 becomes 14.

The same rule applies to `int64` payloads, for example uploaded positions. A constant value has no rates.

A number that grows by a constant and does not depend on a counter does not fit either. *Example:* a step function that counts its own calls. The caller can pass this number as one more counter.

### 4.3 Traces of earlier calls

`TraceCache` and the check of the first step of a call compare one step with a trace ([fewer recorded steps](0009-step-trace-replay.md#44-fewer-recorded-steps)). Without counters, the number of steps between them is unknown, so all numbers must agree on one distance. With counters, the distance of each counter is known. Each number must have exactly the value that its rates give. The step must have the same number of counters as the trace.

## 5. Replay

`REPLAY_DEFINE` has a list of changes for each command. For a shard ID, the change is one integer, as before. For a number that depends on counters, it is the list of its rates. *Example:* `[["in_ids", 0], 412]` and `[["in_views", 0, "stride", 0], [0, 32]]`.

`REPLAY_RUN` has the field `advance`: the growth of each counter since the last step. The worker adds `rate * advance` to each number. *Example:* `advance = [2, 1]` adds 32 to the stride above. A counter can also become smaller. Without counters, the field does not exist and the messages are the same as before.

The worker calculates the sum once for each different list of rates. The controller calculates payloads such as positions with the same rates.

**Errors.** A second request for the same step returns the stored response, so an advance is never added twice. If a call has another number of counters, it raises `ValueError` before the step runs, and the replay continues to work.

## 6. Elementwise results in a transposed memory order

A view covers a whole shard in a **memory order** if it reaches each element of the shard once. The memory order is the order of its dimensions from the largest to the smallest stride. *Example:* `x` has the shape `[1, 4, 8, 16]`, and `x.transpose(1, 2)` has the shape `[1, 8, 4, 16]` and the strides `[512, 16, 128, 1]`. Its memory order is `(0, 2, 1, 3)`.

`fold_step` now also merges an `ALLOC_EMPTY` into a `UNARY` or `BINARY` command that writes the whole shard through such a view. The merged command keeps its `out_view`. This applies only to replay, and a command outside of replay is sent as before. The worker makes a direct kernel for the merged command:

1. It gives the dimensions of each operand the memory order. An operand with fewer dimensions first gets dimensions of size 1 at the front.
2. It runs the operation. The result is contiguous and has the bytes that the write through the view gives.
3. It gives the result the shape of the allocated shard. A later command can read the shard without a view, so this shape is necessary.

`TRIL` and `TRIU` depend on the position of the last two dimensions, so they do not change. All other `UNARY` and `BINARY` operations work on each element alone.

If the direct kernel cannot run, for example because an operand is not in Tier-0, the worker first allocates the shard and then uses the normal handler with the view.

A step with one token has no such view, so its commands do not change.

## 7. Compatibility

- A step without counters sends the same messages and records the same number of steps.
- The controller and the workers must have the same densor version, as for the rest of trace replay.
- `densor.generate` does not use counters yet.

## 8. Limits

- Replay trusts the counters. If the caller gives a wrong length in a replayed step, the result is wrong. *Example:* `physical` must be the length that the step before left in the cache.
- A number that depends on the product, the quotient, or the maximum of counters does not fit. *Example:* a cache that is filled up to a multiple of 64.
- Only `CAT` sends its views always. If another operation uses the cut cache directly, the commands of a step with a cut and a step without a cut are different. The steps then fit only if all recorded steps are of one kind. A later step of the other kind still gives the right result, because the stored command has the view, and a view of a complete cache is correct too. If all recorded steps have no cut, the counters are not independent, so no trace starts.
- The recorder checks only the recorded steps. A number that is linear in these steps and not linear later gives a wrong result. *Example:* a maximum that changes to its other side after the recording.
- The steps must do the same operations for all values of the counters. Replay does not see a branch in Python that a counter controls.

## 9. Verification

`tests/test_replay_counters.py` and `tests/test_step_replay.py` need only `torch` and CPU workers. They check points 1 to 5.

1. A small decoder with two layers, a rotary embedding, and a cache that grows and is cut runs on two CPU workers. The number of accepted tokens is random, with a batch of 1 and of 2. The logits of each step are equal to plain CPU torch within the rounding of `float32`. Each step after the recording sends one message for each segment.
2. A number with a wrong rate, counters that do not vary enough, a counter that never changes, counters that repeat, and a number that is not linear do not start a replay with wrong values.
3. A second call with a `TraceCache` and another prompt length records one step. A step whose numbers do not fit its counters is rejected.
4. Replay with counters also starts if densor is the default device of PyTorch.
5. A transposed elementwise result has the same values as before, also if a later operation reads the shard in its base shape, and also through the normal handler.
6. The replay messages and the direct kernels of a step with one token are the same as before the change. This was compared for small Qwen2, Llama, Gemma 2, and Mistral models with random weights, with a batch of 1 and of 2.
7. The same four models give the greedy tokens of `transformers` on the CPU in an experimental loop with three guesses, on two CPU workers. This includes full sliding windows, a batch of three, sampling, and a stop token.

*Example:* a 4-layer Qwen2 model on one CPU worker gets 5 tokens in each step, without counters. The change moves 24 operations to direct kernels and removes 24 allocations:

| Commands of one step | Before | After |
|---|---|---|
| `ALLOC_EMPTY` | 30 | 6 |
| `BINARY` and `UNARY` in the normal handler | 24 | 0 |
| `BINARY` and `UNARY` in a direct kernel | 77 | 101 |

**Times.** The model has 20.8 GB of weights and fits on neither GPU. The Mac (M1 Pro) has 10 layers and an RTX 5070 Ti has 30. The prompt has 1,000 tokens, and each step cuts the cache by a changing number. The table has the median of 28 or 29 replayed steps from one run:

| Tokens per step | Time of a step | Mac part | RTX part |
|---|---|---|---|
| 1 | 79.5 ms | 43 ms | 29 ms |
| 3 | 117 ms | 75 ms | 34 ms |
| 5 | 122 ms | 80 ms | 33 ms |
| 9 | 146 ms | 95 ms | 34 ms |

The table compares steps of one version, not two versions. A step with several tokens is slower on the Mac mostly because `transformers` then copies each key and value head for all of its query heads. A call of `densor.generate` uses one token per step, and its time did not change: 67 to 68 ms per token.
