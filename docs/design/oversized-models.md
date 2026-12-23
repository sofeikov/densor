# Models Larger Than the GPU

## 1. Problem

A worker can run a model that is larger than its GPU memory. The shard store keeps a part of the weights in host RAM (Tier-1) and moves them to the GPU (Tier-0) when an operation needs them. This works, but it is slow. On an RTX 5070 Ti with 16 GB:

| Model | Size | PyTorch with CPU offload, 32 tokens | densor on the RTX, 32 tokens |
|---|---|---|---|
| Qwen3-14B | 28 GB | 39.0 s | 88.7 s |
| gemma-4-12B | 24 GB | 21.9 s | 80.8 s |
| Qwen3.5-9B | 19 GB | 19.4 s | 71.6 s |

The copies take almost all of the time. The link copies 25 GB/s to the GPU and 22 GB/s back. For one token of Qwen3-14B, densor moves about 28 GB to the GPU and 28 GB back. That is 2.4 s of the measured 2.7 s.

There are three causes:

1. **The wrong shard leaves the GPU.** The store evicts the shard that was not used for the longest time. A model uses its layers in the same order in each step. So the oldest shard is the one that the model needs next, and in the end every weight moves in every step. *Example:* a GPU has room for 3 of 4 layers. After layers 1, 2, 3, the store evicts layer 1 to load layer 4. The next step needs layer 1, so the store evicts layer 2, and so on. All 4 layers move in each step, although only 2 must move.
2. **Unchanged weights are copied back.** An eviction always copies the shard to host RAM. A weight does not change during inference, and host RAM had the same bytes before.
3. **Each eviction waits for the GPU.** The worker waits for the copy and empties the allocator cache.

## 2. Goals and Limits

Goals:

- One step moves only the bytes that do not fit, and moves them in one direction.
- The rules are generic. They know shards and their uses, and not layers or model families.
- The results do not change. A write to a shard is never lost.
- A model that fits on the GPU does not become slower.

Limits:

- The bytes that do not fit must still cross the link in each step. *Example:* Qwen3-14B needs about 13 GB per token, which takes at least 0.5 s.
- The weights that do not fit must be in host RAM, or on the NVMe drive.
- Copies do not overlap with compute. For one cached token, compute takes much less time than the copies.

## 3. Terms

- **Use:** an operation reads or writes a shard. *Example:* a matrix product uses the input, the weight, and the output.
- **Clock:** a counter that grows when a shard gets new data, and with each replayed command. The operands of one command have the same time.
- **Gap:** the time between two uses of one shard. *Example:* in a step with 900 commands, a weight that is used once has the gap 900.
- **Due time:** the expected time of the next use.
- **Host copy:** bytes in host RAM or in a Tier-2 file that are equal to a shard on the GPU.

## 4. Which Shard Leaves the GPU

The store evicts the shard with the largest distance between now and its due time: `abs(due - now)`.

- The due time is in the future: the distance is the time until the next use. A weight that was just used has the largest distance, because the model needs it again only in the next step.
- The due time is in the past: the expected use did not come. The distance grows with time, so an unused shard leaves the GPU. *Example:* the text encoder of an image model is used once per image. During the image steps, it becomes the first candidate.

The due time comes from the last uses:

1. The store keeps the last five uses of each shard, which give up to four gaps.
2. If the gaps repeat with a period of one, two, or three, the due time is the last use plus the next gap in the pattern. All known gaps of the last period must agree. Two gaps are equal if they differ by at most one eighth. *Example:* a weight that serves as the embedding and as the output layer has the gaps 890, 10, 890. The next gap is 10.
3. If there is no pattern, the smallest gap counts. *Example:* a model runs two steps, waits while another model runs, and runs again. Its gaps are 900, 5,000, 900, and the next gap is 900.
4. A shard with one use is due at that use. So its distance is its age, which is the old rule. This applies to temporary results. A result with age 5 stays, and a weight with 900 commands until its next use leaves.

The first write of a shard counts as a use. If several shards have the same distance, the one that was not used for the longest time leaves.

A shard with the same size as the new one is preferred if its distance is at least seven eighths of the largest one. The new shard then gets exactly the memory block of the old one. *Example:* a layer has weights of 178 MB, 52 MB, and 13 MB. If three small weights leave for a large one, their blocks are not next to each other, and the GPU has enough free bytes but no block of 178 MB. Before this rule, Qwen3-14B had 2,652 out-of-memory retries in one test run. Now it has none.

The store looks at all shards in Tier-0 to find the victim. For the 443 shards of Qwen3-14B, this takes about 0.05 ms for each eviction, or about 2% of a step. For 3,000 shards, it takes 0.3 ms.

The history costs about one microsecond for each use. A store records it only when Tier-0 has more than half of its budget, and only when a host tier exists. So a small model does not pay for it.

The same rule selects the shard that moves from Tier-1 to Tier-2.

## 5. Host Copies

When a shard moves to the GPU, its bytes in host RAM stay as a host copy. When the shard leaves the GPU and did not change, the store drops the GPU tensor and uses the host copy again. Nothing is copied, and the worker does not wait. A shard from Tier-2 keeps its file in the same way, so the store does not write the same weights to the drive in each step. If Tier-1 has free room, the shard moves there instead, because RAM is faster than the drive.

### 5.1 A write makes the copy invalid

PyTorch counts the in-place writes to a tensor. All views of a tensor share the counter. The host copy stores the tensor object and the counter from the time of the copy. The copy is valid only if the shard is the same tensor object with the same counter.

*Example:* `kv[:, :, 7] = x` on a cache shard increases the counter. The next eviction sees another number and copies the shard back, as before.

After a shard left without a copy, the CPU can write into its host tensor. The upload of that tensor can still wait behind other GPU work and would then read the new bytes. So the worker waits for the GPU once before such a write.

A test of 21 kinds of writes on the RTX gave these exceptions:

- `torch._fused_adamw_` does not increase the counter. The worker uses it in one place, for the optimizer step. That place now increases the counter itself, for the weights, the states, and the gradients. With a gradient scale, the kernel also writes the gradients.
- Writes through `.data` or a raw storage do not increase it. The worker does not write a stored shard in this way. A new kernel must not do it, or must call `torch.autograd.graph.increment_version`.

### 5.2 Memory

A host copy uses RAM that the store can give back at any time.

- Tier-1 shards and host copies together stay inside `--ram-budget`. A promotion does not change the sum, because the same block changes its role.
- When Tier-1 needs room, or when the free RAM is too low, the store first drops host copies. It starts with the shard that is expected to stay on the GPU. Only then does it move shards to Tier-2.
- `--nvme-budget` works in the same way for Tier-2 files.
- `tier1_used` does not include host copies. The new field `host_copy_bytes` shows them, and `host_pool_bytes` already includes them.
- An idle worker drops the host copies if the free RAM is below `--ram-reserve`.
- There are no host copies in RAM without a RAM budget or a check of the free RAM, because nothing would limit them. There are also none on Apple GPUs, where both tiers are the same memory.

### 5.3 Waiting

The worker waits for the GPU and empties the allocator cache only when an eviction really copied bytes. A dropped tensor needs no wait: the allocator gives its memory to later work on the same stream, which runs after the earlier work.

### 5.4 The real limit

The budget is the free GPU memory at the start of the worker, minus a small reserve. Temporary tensors, other programs, and small free parts between the shards can use more than the reserve. Then an allocation fails although the shards are below the budget, and each retry is slow. So the store keeps the number of shard bytes at the last out-of-memory error as a lower limit. The limit ends when the worker is idle, and it is at least half of the budget. It is only a hint: if the host tiers are full, the store uses the whole budget and does not fail.

## 6. Loading

Before this change, the load of a large model filled the GPU, and then moved the first layers back to host RAM to make room for the last ones. Now a loaded shard goes directly to Tier-1 when Tier-0 is full and Tier-1 has room. An operation moves it to the GPU when it needs it. Several loads run at the same time. If another load took the last room in Tier-1, the shard goes to Tier-0 as before.

## 7. Errors and Edge Cases

- **A shard is replaced or freed:** the host copy is dropped. If a code path forgets this, the copy is still never used, because the tensor object is not the same.
- **The promoted tensor is the host tensor itself**, for example for a type that the GPU does not have: there is no host copy.
- **Out of memory:** the retry works as before. It evicts one shard, waits, and empties the cache.
- **Training:** weights change in each step, so an eviction copies them. The rule in section 4 still helps.
- **Explicit eviction** (`offload`) uses the same code, so it also uses a valid host copy.

## 8. Compatibility

There is no new command and no new option. `INFO` gets the fields `host_copy_bytes` and `dropped_bytes`, the bytes that left the GPU without a copy. An old controller ignores them.

## 9. Results

Times for 32 new tokens on the RTX alone, with the same tokens as PyTorch and an error of 0:

| Model | PyTorch with CPU offload | densor before | densor now |
|---|---|---|---|
| Qwen3-14B | 39.0 s | 88.7 s | 22.1 s |
| gemma-4-12B | 21.9 s | 80.8 s | 12.7 s |
| Qwen3.5-9B | 19.4 s | 71.6 s | 12.5 s |

One token of Qwen3-14B takes 0.62 s and moves 13.6 GB, and the link needs 0.55 s for that. The load is also faster: 10.5 s instead of 12.5 s, 9.2 s instead of 11.1 s, and 5.4 s instead of 9.2 s. Models that fit on the GPU are not slower.

## 10. Verification

- Unit tests of the due time: one use per step, two uses per step, no pattern, and an unused shard.
- A store with room for 3 of 4 shards that uses them in a circle: 2 moves per round, and no copies back.
- A write between promotion and eviction, for each kind of write that the worker uses, and for the optimizer step: the value survives.
- Limits: the store drops host copies before it uses Tier-2 or fails.
- `densor.judge` with a small budget, with a check that compares each dropped shard with its host copy.
- The three models above on the RTX: the same tokens as PyTorch, and the times before and after.
- A model that fits on the GPU: no slowdown.
