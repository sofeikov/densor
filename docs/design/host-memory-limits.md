# Exact host memory for Tier-1

## 1. Problem

A CUDA worker keeps weights that do not fit in VRAM in page-locked host RAM (Tier-1). The worker counted the bytes of the tensors. The memory came from the pinned allocator of PyTorch, which takes more:

- It rounds each block up to a power of two.
- It keeps each freed block for later use, and does not give it back to the system.

*Example:* the three MLP weights of a Qwen2.5-7B layer have 135.8 MB each in `bfloat16`. Each one takes 268 MB. Four of them need 518 MiB and take 1,024 MiB. After they are freed, PyTorch still holds the 1,024 MiB.

So a worker with a budget of 23 GB could take more than 30 GB. This happened on a machine with 30 GB: the system ended other programs of the user, and then the desktop session. The budget also came from the total RAM, not from the free RAM.

## 2. Goals

1. The RAM that the worker takes is the RAM that it counts.
2. Freed memory goes back to the system.
3. The worker never takes the last free RAM of the machine. It stops the operation with a clear error first.
4. Copies between host and GPU keep their speed.

## 3. Host memory pool

`densor/worker/host_memory.py` has a new class, `HostMemoryPool`. A CUDA worker uses it for each Tier-1 shard and for each staging buffer of the loader.

- **Block:** one anonymous memory map with a size that is a multiple of the page size. `cudaHostRegister` locks its pages. *Example:* a weight of 135,790,592 bytes gets a block of 135,790,592 bytes, which is 33,152 pages of 4 KiB.
- **Tensor:** `torch.frombuffer` makes a tensor on the block. The block returns to the pool when the last view of the tensor is gone.
- **Idle block:** a returned block that is not yet given back to the system. The pool uses it again for a request with the same size.

Idle blocks are necessary because a new block costs about 0.24 ms per MiB, more than the copy itself. When weights move in and out in each decode step, the sizes repeat, so idle blocks fit. Idle blocks count against the budget, and the oldest go back first. When the worker has nothing to do for one second, all idle blocks go back.

A separate small limit for idle blocks was tested and is slower. *Example:* the output weight of Qwen2.5-7B has 1.09 GB. With a limit of 1 GiB, each move of this weight pushed out all other idle blocks.

Measured on the RTX 5070 Ti machine with a block of 129 MiB:

| | Exact block | PyTorch pinned allocator |
|---|---|---|
| Host to GPU | 5.6 ms | 5.5 ms |
| GPU to host | 6.1 ms | 6.1 ms |
| New block and free | 31 ms | 61 ms |
| RAM taken for 518 MiB of weights | 518 MiB | 1,024 MiB |

If the driver cannot lock the pages, the pool gives a block without the lock and logs one warning. The size stays exact.

## 4. Limits

A request for a new block must pass two checks. The pool first gives back idle blocks if that helps.

1. **Budget:** used and idle blocks together stay under `--ram-budget` when idle blocks can be freed. The store still checks the budget for the shards.
2. **Free RAM:** after the request, the system must have at least the reserve left. The default reserve is 2 GiB, or 10% of the RAM if that is less. `--ram-reserve` and `DENSOR_RAM_RESERVE` change it, and `0` turns the check off. The worker reads `MemAvailable` from `/proc/meminfo`. On systems without this value there is no check.

*Example:* the machine has 30 GB, the desktop uses 8 GB, and the budget is 23 GB. The worker stops at about 20 GB, because 2 GiB must stay free.

The free RAM does not rise by the exact size of a freed block. So the pool frees idle blocks and reads the value again until check 2 passes or no idle block is left.

If check 2 still fails and Tier-2 is on, the store moves the oldest Tier-1 shard to NVMe and tries again. This happens at the allocation itself, so a block that already exists is never counted twice. If all Tier-1 shards are in use by the current operation, the new shard goes to NVMe. The same happens when the RAM is still too low after all spills.

A shard that is loaded into VRAM needs only a staging buffer. If the RAM is too low for it, the loader writes the shard to the GPU in pieces of 64 MiB, without the buffer. *Example:* a machine with 1.9 GiB of free RAM and 16 GB of free VRAM can still load a 2 GB model.

If Tier-2 is off, a Tier-1 shard that does not fit raises `HostMemoryError`, a `MemoryError`. The message names the needed size, the free RAM, the reserve, and three ways out: fewer layers on this worker, `--nvme-cache-dir`, or a smaller `--ram-reserve`.

`max_memory={"densor:worker:0": None}` now also uses the free RAM and not only the budget.

## 5. Order of GPU copies and free

A copy to the GPU can still run when the last view of the tensor goes away. The pool records a CUDA event on the default stream at that time. It waits for the event before it uses the block again or unlocks it. All copies of the worker use the default stream.

A copy from the GPU to Tier-1 can also still run when the next step starts. The store remembers this and waits for the copies before the CPU reads a Tier-1 shard to write it to NVMe. It also waits when an eviction stops with an error.

## 6. Threads

- Python can free a tensor at any point, also inside a pool function through the garbage collector. The free function therefore never waits for the pool lock. It puts the block in a queue. The thread that holds the lock empties the queue before it leaves.
- Loader threads can ask for blocks at the same time. The pool locks pages inside its lock, so the next free-RAM check sees the memory of the block before it.
- After `close()` of the store, or when the store is gone, the pool gives each returned block back at once. The pool does not keep the store alive.
- A long load is one request. Each loaded shard counts as activity, so the worker does not give back the staging buffers in the middle of a load.
- Programs outside the worker can take RAM at any time. The reserve covers this.

## 7. Compatibility

- MPS and CPU workers do not use the pool. Their host tensors never came from the pinned allocator.
- `tier1_used` still counts tensor bytes. Each block can be up to one page larger.
- The worker information has two new values: `host_pool_bytes`, the bytes of used and idle blocks, and `ram_reserve`.
- A load that took more RAM than its budget without a crash can now stop with `HostMemoryError`.

## 8. Verification

1. Unit tests with replaced CUDA calls: exact sizes, reuse, order of event and unlock, idle limit, both limits, free during a pool call, many threads, spill to Tier-2 with a delayed GPU copy, load with low RAM, and the error text.
2. RTX 5070 Ti: `MemAvailable` falls by the size of the weights and comes back after the free. A split that is too large stops with the error while the reserve is still free. The test uses a large reserve, so the machine keeps most of its RAM.
3. Decode speed with weights in Tier-1 is not lower than before. The oversized model keeps its time per token.

Results on the RTX 5070 Ti machine (30 GB RAM):

| Check | Before | After |
|---|---|---|
| Free RAM taken for 2,978 MiB of shards | not measured | 3,041 MiB |
| Free RAM missing after the free | not measured | 36 MiB |
| Qwen2.5-7B, `--vram-budget 12GiB`, weights move in each step | 1,350 ms per token | 1,351 ms per token |
| Largest fall of the free RAM in that run, with 2.2 GB in Tier-1 | 10.8 GB | 6.2 GB |
| 27 shards (6.4 GB) in VRAM, RAM and NVMe, two rotations through all of them, 1,536 MiB of RAM allowed | not measured | 0 wrong shards, at most 1,524 MiB taken |
| Qwen2.5-7B with 9 GiB of VRAM, 2.7 GiB in RAM and 2.6 GiB on NVMe | not measured | loads in 3.2 s, correct text |
