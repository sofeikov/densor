# Step Trace Replay

- **Related issues:** [#9](https://github.com/sofeikov/densor/issues/9) (lazy DAG recording, prefetch, fusion), [#13](https://github.com/sofeikov/densor/issues/13) (auto-placement)
- **Scope:** a prototype that records a repeated step, such as one decode token, and runs later steps from the workers. Prefetch and kernel fusion are not part of it.

## 1. Problem

The controller runs the Python code of the model for every token. `Qwen/Qwen2.5-7B` with 24 layers on an RTX 5070 Ti and 4 layers and the head on a Mac M1 Pro needs about 40 ms of GPU time per token, but one token takes 301 ms.

A trace of one token (232 ms, 2,902 commands) shows where the time goes:

| Part | ms |
|---|---|
| Controller issues the commands for the 24 RTX layers | 136 |
| Controller waits for the Mac queue before each copy between workers (4 waits) | 28 |
| Controller issues the commands for the 4 Mac layers | 20 |
| Final read, mostly GPU time on the Mac | 26 |
| Other | 22 |

The RTX worker is busy for 75 ms of this token. Replay must therefore remove work on the controller and also make the commands cheaper on the worker.

## 2. Observation

The commands of two decode tokens have the same kinds in the same order. Every field that changes is an integer that grows by a constant. Three tokens of the 7B run had no exception in 2,902 commands.

*Example:* `CAT` for a key cache has `in_ids = [5000, 5100]`, `shape = [1, 28, 12, 128]` for one token, and `in_ids = [6149, 6249]`, `shape = [1, 28, 13, 128]` for the next. The step is `+1149` for new shards and `+1` for the sequence length. A weight shard has the step `0`.

A **trace** is the command list of one step plus the step size of each changing integer. It describes every later step.

## 3. API

```python
step = densor.StepReplay(decode_one)   # decode_one() runs one step and returns a CPU tensor
with step:
    tokens = [int(step()) for _ in range(256)]
```

The first calls run `decode_one` and record its commands. When four steps in a row fit one trace, later calls do not run `decode_one`. With a trace from an earlier loop, one recorded step is enough (section 4.4). They send the trace step to the workers and return the same tensor.

- `step.replaying` tells if the trace is in use.
- `step.reason` tells why the last recorded steps do not fit a trace.
- After `max_record` recorded steps without a fit, `StepReplay` calls `decode_one` for all later steps.
- `trace_cache` is for `densor.generate`. It keeps traces for later calls (section 4.4).
- `max_calls` is the number of calls for which the operations stay the same. It counts recorded and replayed calls together. The next call raises `ReplayError`. *Example:* a cache window of 32 tokens keeps 31 tokens. After a prompt of 12 tokens, the operations stay the same for 19 calls.

After replay starts, the Python objects that `decode_one` holds, such as `past_key_values`, stay at the last recorded step. Do not use them again. `close()` frees the shards that replay created.

## 4. Recording

`ClusterClient.recorder` sees each command in `enqueue_rpc` and `call_rpc`, with the payload and the response. While it is active:

- the background sweeper and the Python garbage collector are off, so `FREE` commands have a fixed position;
- worker-to-worker transfers are off, so activations pass through the controller. For one token this is 7 KB for each boundary.

### 4.1 Integers

For four steps `s1..s4`, each integer must have the same difference between neighbours. Every other value must be equal. A shard ID must have the step `0` or the number of shard IDs that one step uses. Otherwise the steps do not fit. `storage_id` is telemetry on the worker, so it stays fixed.

If the caller gives counters, an integer that is not a shard ID can also grow with them ([trace replay with counters](replay-counters.md)).

### 4.2 Payloads

A command can carry bytes that came from an earlier response, for example a `PUT` of an activation that a `GET` read on another worker. The recorder looks for the source of each payload by comparing bytes in all recorded steps:

1. a response of the same step or the step before with equal bytes in every step;
2. constant bytes;
3. `int64` values that grow by a constant. Other types can only be constant, because the bits of a float can grow by a constant for a few steps and then not.

If no rule fits, the steps do not fit a trace. Recording continues, and a later window can have one answer.

A constant payload can also be equal to an earlier response of the same step. The bytes do not show which one is the source. Replay then uses the constant, and checks the response in each step. A changed response raises `ReplayError`, so an old value is never used. *Example:* all layers of a model use one attention mask on the first worker. The controller reads the mask there and uploads it to the second worker. For one new token and a full sliding window, the mask is `True` for all 32 tokens in each step.

The steps still do not fit in these cases:

- The equal response is the result of the step. *Example:* a greedy loop that returns the same token four times.
- The equal response depends on data that can change, so it can be equal only by chance. Such data is an argument, or a shard that an earlier step made or that each step writes. The recorder follows it through the commands of the step. *Example:* a greedy loop keeps the new token on the last worker and returns the logits. The next step moves the token to the first worker. The token depends on the key-value cache, so four equal tokens are not a constant. The mask above depends only on the position, so it can be one.
- Only a response of the step before is equal.

The result of the step must be equal to one read. If two reads of different shards are equal to it in every step, the steps do not fit.

*Example:* the token ID that the last `GET` of step `n` returns is the payload of the embedding lookup in step `n+1`.

A step can also read a shard that the step before already read. The recorder removes this second `GET` when the shard ID and the bytes are equal in every step. *Example:* the step reads the new token to return it, and the next step reads it again for the embedding lookup. Without this rule, each token needs one more round trip.

A response that Python reads but that no command uses can control a branch, for example `if mask.all()`. If it was constant, replay checks it in each step and raises `ReplayGuardError`, a kind of `ReplayError`, when it changes. The workers have no error then, so `densor.generate` runs its tokens again and goes on ([a value that changes](replay-generate.md#44-a-value-that-changes)). If it was not constant, the steps do not fit.

The steps also do not fit if the command of such a response has a changing payload. *Example:* a model on `densor:0` is split evenly over two workers, and each worker has one half of the embedding table. Both workers get the token, and the worker without its row returns a fixed value. When four tokens in a row are in the same half, this value is constant, but the next token can be in the other half. A model with even splits therefore runs from Python.

### 4.3 Constant bytes stay on the workers

`REPLAY_DEFINE` carries each constant payload and each expected response once. The worker uses its copy of the payload, and compares the response itself. A replayed step does not send them. *Example:* small models on two workers, with a full window of 512 tokens. Without this rule, each step would send these bytes in each direction: 512 for Mistral and Gemma 3, and 2,064 for Gemma 2. The size grows with the window, so a window of 4,096 tokens saves about 4 KB or 16 KB. `REPLAY_DEFINE` becomes longer by the same bytes as Base64 text, once.

In each step, the first worker still reads the mask from its device, and the second worker still copies it to its device.

### 4.4 Fewer recorded steps

A recorded step runs from Python, so it is slow. *Example:* a 7B model on one RTX 5070 Ti needs about 135 ms for a recorded step and 22 ms for a replayed step. Two rules reduce the number of recorded steps.

**The first step counts.** The first step after a prompt reads shards that the prompt made. Later steps read shards that the step before made. *Example:* step 1 joins the new key with shard 812 of the prompt, and step 2 joins it with shard 2,450 of step 1. The four steps `s1..s4` therefore do not fit one trace with the rules of section 4.1. In this case, the recorder builds the trace from `s2..s4` and then compares it with `s1`. The comparison uses the rules below. Four steps still support the trace, and no fifth step is necessary.

**A trace from an earlier call.** A `TraceCache` keeps the four traces that were used last. It keeps constant payloads and expected responses, because the comparison needs them, and no other data. `StepReplay(trace_cache=...)` records one step and compares it with each trace. If one fits, the next step is a replay. If none fits, recording continues as before. *Example:* one call had a prompt of 1,000 tokens, and the next call has 700. The recorded step of the second call must have the same commands, and each length must be 300 lower, or a multiple of that for a field with a larger step size.

One step `r` fits a trace with the base step `b` if all of these are true:

- Both have the same commands on the same workers in the same order, without the `FREE` commands.
- One number `k` exists for all integers that are not shard IDs. Each one is `base + k * step_size`. An integer with the step size `0` is equal. For `s1` in the first rule, `k` must be `-3`.
- A shard that the step makes has the same position in the ID range of the step.
- A shard of an earlier step can have any ID below the ID range of `r`. One old ID always belongs to one new ID, and the other way round.
- Both steps free the same shards of their own ID range. They also free the same older shards, if a command uses them.
- Each payload has the value that its source gives. A constant payload, an expected response, and a fixed argument have the same bytes as before.
- The result of the step is the response that the trace names.

The new trace uses the requests of `r`, so a weight that has a new shard ID is not a problem. An ID that must point to a shard of the step before does not come from `r`, because `r` read a shard of the prompt there. It comes from the trace, moved to the ID range of `r`. The `FREE` commands also come from the trace.

A trace is not kept in these cases, because one step cannot show that it fits:

- It uses a response of the step before.
- It reads or frees a shard that is two steps old or older. *Example:* `x = a + b; a, b = b, x` reads the results of two steps. The recorded step shows two shards of the prompt, and the trace does not know which one the next step needs.
- Python reads a value that depends on the data, on the position, or on a length, or an argument has a fixed value. This value can be equal by chance in one step. A value that depends only on constants does not matter. *Example:* `if weight[0] == 1`.

If the trace fits but the replay cannot start, or if a replayed step fails, the cache removes this trace.

**What one step does not show.** One step does not show how the call goes on. *Example:* one call moves its position by 1 in each step and another call by 3, or a hook of the user starts to change the output at the third token. The recorded step is the same, but the later steps are not. For this reason `TraceCache` is not part of the public API. `densor.generate` uses it, because it knows the conditions:

- The position grows by one token in each step.
- Each model object has its own caches. There is one for each answer to the question "which sliding windows are full after the prompt?".
- A call does not use a trace if the model has a forward hook that is not from densor or `transformers`.
- If a window becomes full or a rotary embedding changes its form during the call, the normal loop runs ([Trace Replay for `model.generate()`](replay-generate.md)).

The cache disappears with the model. A trace of a 40-layer model needs about 3 MB.

## 5. Trace on the workers

Three new commands:

| Command | Meaning |
|---|---|
| `REPLAY_DEFINE` | Store the segments of a trace. The payload is JSON. |
| `REPLAY_RUN` | Run one segment for step `n`. The payload has the inputs, and the response has the outputs. With `track_memory`, the response also has `step_bytes`, the most memory that the segment used in addition to the memory at its start. |
| `REPLAY_DROP` | Remove the trace and free the shards in its ID range. |

A **segment** is the longest command list of one worker that needs no new data from another worker. *Example:* the 7B split has two segments: the 24 RTX layers, then the Mac layers with the head. One token needs two messages.

The controller also shortens the command list:

- it removes copies of key heads and results that nothing reads ([shorter replayed steps](shorter-replay-steps.md)),
- it folds an `ALLOC_EMPTY` into the later command that replaces the shard, even when other commands are between them. This includes an elementwise command that fills the shard in a transposed memory order ([details](replay-counters.md#6-elementwise-results-in-a-transposed-memory-order));
- it collects `FREE` commands into groups of up to 64 shards, and a group waits for at most 16 other commands. A later `FREE` is always correct, because shard IDs are not used twice.

### 5.1 Direct kernels

A normal command checks free memory, tiers, and metadata, and refreshes the session. This costs about 48 us for each command, more than the GPU launch. In a segment, the worker knows which results the same segment frees. It keeps them in a table and not in the shard store.

`UNARY`, `BINARY`, `MM`, `CAT`, `REDUCE_TO_SHARD`, `COPY_VIEW`, and `SDPA_FWD` have a direct kernel that calls the same helper as the command handler. The normal handler runs the command in these cases:

- the command works in place, writes through a view that does not fill the shard, or carries a payload;
- an operand is not in Tier-0;
- the kernel runs out of memory.

*Example:* the matrix product of an MLP layer goes into the table, and its `FREE` removes it. The new key cache stays after the segment, so it goes into the store.

A worker keeps the request dictionaries and adds the step sizes in place, so it parses no JSON during replay.

## 6. Errors and concurrency

- **Retry.** The client sends a request again after a connection error. A worker remembers the last finished step and response of each segment. It returns this response for the same step, and rejects any step that is not the next one.
- **Failure in a segment.** `StepReplay` drops the trace and raises the error. The cache on the workers is then incomplete, so the caller must start again.
- **Shard IDs.** Before replay starts, the runtime reserves the ID range for `max_steps` steps. Other tensors get IDs after this range.
- **Lost controller.** Commands keep the `session_id`, so the lease frees the shards as before.
- **Threads.** The recorder sees only the commands of its own thread. If another thread creates tensors while steps are recorded, the steps do not fit, and recording continues.

## 7. Limits

- A step must do the same operations each time. Replay does not see a change after the recording. In a later call of `densor.generate`, the recording is only one step. So Python code in the model must not count tokens and change the operations, except in a forward hook. *Example:* a sliding-window cache becomes full. The caller knows the window, so it must set `max_calls`, or use replay only when the window is already full.
- A value that moves between two workers, is equal in all recorded steps, and depends only on the position counts as a constant. If it changes later, the call raises `ReplayGuardError`. `StepReplay` does not continue from Python, but `densor.generate` does.
- Python can read bytes and send only a part of them. If this part is equal in all recorded steps and equal to no response, replay uses it as a constant and does not check it.
- The controller and the workers must have the same densor version. A worker without section 4.3 does not check the expected responses.
- A value that the controller creates must be an argument of the step function. For example, a sampled token is not in any response. [Trace replay for `model.generate()`](replay-generate.md) passes it as an argument.
- A payload source is found by equal bytes, not by tracking. Four recorded steps make a false match very unlikely, but not impossible. A kept trace has this support from its own call, and one more step from each later call.
- Temporary results of direct kernels do not count for the VRAM budget and are not in the shard list. For one decoded token they are small.
- Workers without the new commands return an error for `REPLAY_DEFINE`. `StepReplay` then stays with `decode_one`.

## 8. Verification

1. A small decoder with a growing cache gives the same tokens with and without replay on one and two CPU workers.
2. Replay sends one `REPLAY_RUN` for each segment and step, and no other compute command.
3. Changing operations, controller-side sampling, and a changed guard value are found. A mask that all layers share replays on two workers, and no step sends it. A token that repeats by chance does not start a replay with an old value.
4. A repeated `REPLAY_RUN` returns the same response and runs once.
5. `close()` leaves no shard of the trace on a worker.
   A second call with another prompt length records one step and gives the same tokens as a call without a trace cache. A changed batch size, window, or weight shard gives correct tokens. A step that uses old results, a value that Python reads, or a shard that changes in place gives correct values in later calls, and no other tensor of the caller is freed.
6. Qwen2.5-0.5B and Qwen2.5-7B on the RTX alone and on RTX and Mac: tokens equal native CUDA, with ms per token before and after.

## 9. Results

`bfloat16`, greedy decoding, medians in ms per token. In every row the tokens were equal to native CUDA (48 tokens for 0.5B, 64 for 7B).

| Model and placement | Without replay | With replay | Native `cuda:0` |
|---|---|---|---|
| Qwen2.5-0.5B, one RTX worker | 89-96 | 9.4 | 6.4 |
| Qwen2.5-7B, 24 layers on RTX, 4 layers and head on Mac | 258-303 | 67-78 | 20.8 |
| Qwen2.5-7B, all layers on one RTX worker | 1,379 | 1,339 | 20.8 |

- Replay gives the same tokens as the same placement without replay: 200 tokens for 0.5B on the RTX, and 100 tokens for the 7B split.
- The 7B split differs from native CUDA at token 81, with and without replay. The two best logits there are 26.875 and 26.75, which is one `bfloat16` step. The Mac rounds differently from CUDA.
- For comparison, `accelerate` with the same 24 layers on the RTX and the rest in CPU memory needs 225 ms.
- The 7B split ran three times. Other programs were using the Mac, with a load average up to 20. In the longest run (200 tokens), the RTX segment took 28 ms, the Mac segment took 41 ms, and the messages took about 8 ms.
- In the last row the weights almost fill the card, and the worker moves weights between Tier-0 and Tier-1 in each step. Replay does not change that. Prefetch and a better eviction order ([#9](https://github.com/sofeikov/densor/issues/9)) address it.

### 9.1 Start of a call

The table shows the additional time of a `densor.generate` call: the sum of all steps after the prompt, minus the same number of steps at the median time of the second half. The weights are real, and all tokens are equal with the old and the new code.

| Model and placement | Prompt / new tokens | Before, each call | Now, first call | Now, later calls |
|---|---|---|---|---|
| Qwen2.5-7B, all layers on the RTX | 1,000 / 40 | 0.70-0.81 s | 0.60 s | 0.14-0.16 s |
| Qwen2.5-7B, 24 layers on the RTX, 4 on the Mac | 300 / 40 | 1.02-1.24 s | 0.87-0.92 s | 0.22-0.30 s |
| 20.8 GB, does not fit on one device, 30 layers on the RTX, 10 on the Mac | 1,000 / 64 | 1.48-1.57 s | 0.98-1.25 s | 0.23-0.32 s |

*Example:* the second call of the 20.8 GB model went from 11.9 s to 10.7-10.8 s. The prompt takes 3.7-3.8 s of each.

The rest of a later call is one recorded step, about 15-30 ms for the comparison, and 10-45 ms to send the trace to the workers.
