# Design Doc: Tier-0 VRAM ↔ Tier-1 Pinned Host RAM LRU Unified Memory

**Issue:** [#2](https://github.com/sofeikov/densor/issues/2) · **Milestone:** [#1 (v0.2 "Never OOM")](https://github.com/sofeikov/densor/issues/1)  
**Target module:** `densor/worker.py` (with telemetry integration in `densor/smi.py`, `densor/device_module.py`, and `nvml_shim/state_updater.py`)

---

## 1. Motivation & Problem Statement

In Densor's single-controller `PrivateUse1` architecture, each worker node manages a local shard store keyed by `shard_id`. Originally, `DensorWorker` stored every shard in a flat `dict[int, torch.Tensor]` directly on the target execution device.

On a heterogeneous cluster combining an Ubuntu workstation (**16 GiB NVIDIA RTX 5070 Ti** + **64 GiB DDR5 host RAM**) and a MacBook (**25.5 GiB Apple M1 Pro MPS** unified memory):
- **Apple Silicon (MPS)** already backs `torch.device("mps")` with unified system memory (`recommended_max_memory ≈ 25,559 MiB`), so moving tensors to CPU does not expand usable capacity.
- **Discrete CUDA GPUs (RTX 5070 Ti)** hit a hard `torch.OutOfMemoryError` once allocated tensors + PyTorch caching allocator + workspace buffers reach 16 GiB, even while tens of gigabytes of fast DDR5 host RAM sit completely idle.

Hardware CUDA Unified Virtual Memory (UVM / `cudaMallocManaged`) pages at 4 KB granularity over PCIe on demand, causing severe page-fault thrashing during dense linear algebra and elementwise sweeps. Because Densor owns the shard store and executes every op at tensor granularity inside `DensorWorker.handle()`, Densor can instead provide **software Unified Memory with tensor-granular bulk async DMA paging**:
- **Tier 0 (Hot VRAM):** `OrderedDict[int, torch.Tensor]` in device VRAM, ordered LRU → MRU.
- **Tier 1 (Warm Pinned Host RAM):** `dict[int, torch.Tensor]` in page-locked host DDR5 RAM on CUDA hosts, enabling full-speed PCIe bulk DMA transfers.

### Bonus: Automatic Zero-Config ZeRO-Offload
During `AdamW` training, optimizer state tensors (`exp_avg`, `exp_avg_sq`, `step`) are untouched throughout forward and backward passes. Under LRU eviction, optimizer states naturally age out to Tier-1 pinned RAM while activations and active layer weights occupy Tier-0 VRAM, then promote back once per parameter during `optimizer.step()` — giving automatic ZeRO-Offload behavior with zero user configuration.

---

## 2. `ShardStore` Architecture

`DensorWorker` replaces its flat shard dict and ad-hoc tier tracking with a cohesive `ShardStore(MutableMapping[int, torch.Tensor])` protected by `DensorWorker.lock`:

```text
  DensorWorker.lock (threading.Lock)
   └── ShardStore (aliased as worker.shards for MutableMapping compatibility)
        ├── tier0: OrderedDict[int, torch.Tensor]   # LRU at front, MRU at back
        ├── tier1: dict[int, torch.Tensor]          # CPU tensors (pinned on CUDA)
        ├── vram_budget: int | None                 # Tier-0 high-water cap
        ├── ram_budget: int | None                  # Tier-1 capacity cap
        ├── tier1_enabled: bool                     # Policy switch (CUDA default True; MPS/CPU opt-in)
        ├── explicit_vram_budget: bool              # True when positive --vram-budget was set
        └── Cumulative counters:
             evictions, promotions, tier0_to_tier1_bytes, tier1_to_tier0_bytes,
             oom_retries, direct_tier1_allocs
```

### `MutableMapping` Compatibility
Existing test helpers, `densor/judge` fault injectors, and `_SpyWorker` fixtures access `worker.shards[sid]` directly. Implementing `collections.abc.MutableMapping[int, torch.Tensor]` on `ShardStore` and aliasing `self.shards = self.store` lets all callers read, write, delete, iterate, and check `len(worker.shards)` transparently while keeping `tier0` and `tier1` internally consistent. Whenever `ShardStore` moves a shard between tiers, an `on_tier_change(sid, tier)` callback updates `DensorWorker.shard_meta[sid]["tier"]` immediately.

---

## 3. Backend Policies & Default Budgets

| Backend | `tier1_enabled` (default) | Default `vram_budget` (Tier-0 high-water) | Default `ram_budget` (Tier-1 capacity) | Override / Opt-out |
|---|---|---|---|---|
| **`cuda`** | `True` | `max(free_vram_at_start - 384 MiB, 0.85 * total_vram)` (e.g. 14.4 GiB on a 16 GiB RTX 5070 Ti) | `int(0.75 * host_ram_total)` (e.g. 48 GiB on 64 GiB host) | `--vram-budget` / `DENSOR_VRAM_BUDGET`, `--ram-budget` / `DENSOR_RAM_BUDGET`; `0` disables Tier-1 |
| **`mps`** | `False` (skips Tier-1; already unified memory) | `None` (unless explicit positive `--vram-budget`) | `0` (unless explicit `--ram-budget` with positive `--vram-budget`) | Pass positive `--vram-budget` for `densor.judge` eviction stress testing |
| **`cpu`** | `False` (unless explicit positive `--vram-budget`) | `None` (unless explicit positive `--vram-budget`) | `None` (or explicit `--ram-budget`) | Pass positive `--vram-budget` for local simulation & unit/judge tests |

The CUDA default uses the free memory because a small difference can decide if a model fits. *Example:* `Qwen/Qwen2.5-7B` needs 15.2 GB. A budget of 85% is 14.1 GB on a 16 GB RTX 5070 Ti, so every weight moved between VRAM and RAM in each decode step, and a token took 1,340 ms. With the default above, all weights stay in VRAM, and a token takes 22 ms with step trace replay.

The reserve of 384 MiB is for temporary tensors, which the budget does not count. With a prompt of 2,048 tokens, or a batch of four prompts with 256 tokens, the prompt step moves some weights to RAM. They come back, and the decode steps run at full speed. The lower limit of 85% applies when another program uses the card at start. The worker also checks the free memory before each allocation, so it still makes room when another program takes memory later.

On the reference heterogeneous cluster (**16 GiB RTX 5070 Ti + 64 GiB DDR5 Ubuntu host + 25.5 GiB Mac M1 Pro**):
- **Ubuntu CUDA node:** `tier0_total = 16 GiB` (eviction starts at the budget above), `tier1_total = 48 GiB`.
- **Mac MPS node:** `tier0_total = 25.5 GiB`, `tier1_total = 0` (`Unified (MPS)`).
- **Combined `densor:0` unified pool:** `16 + 48 + 25.5 ≈ 89.5 GiB`.

---

## 4. Tensor-Granular DMA Paging & OOM-Free Execution

### 4.1 Bulk Pinned D2H Eviction
When Tier-0 headroom is needed, `evict_one_lru(protect=..., sync_and_clear=False)` selects the least-recently-used shard in `tier0` that is:
1. Not in `protect` (all input and destination shard IDs for the active RPC are pinned for the duration of the op), and
2. Non-empty (`nbytes > 0` — zero-byte shards occupy no VRAM and are never evicted).

Before moving to Tier-1, `_check_ram_budget(victim_bytes)` verifies `tier1_bytes() + victim_bytes <= ram_budget`, raising `MemoryError` cleanly if Tier-1 capacity is exhausted.

On CUDA hosts, instead of `t.to("cpu").pin_memory()` (which allocates pageable host memory first and copies twice), `ShardStore` allocates a single page-locked buffer and performs one non-blocking D2H DMA copy:
```python
dst = self._host_pool.allocate(tuple(tensor.shape), tensor.dtype, nbytes)
dst.copy_(tensor.detach(), non_blocking=True)
```
The pool gives blocks with the exact size and keeps a RAM reserve free, see [host-memory-limits.md](host-memory-limits.md). If the driver cannot lock the pages, the pool logs a one-time warning and gives normal host memory. Multiple evictions in `evict_for_budget` batch their D2H transfers and issue a single `_sync_device()` + `_empty_cache()` at the end of the loop.

### 4.2 Bulk Async H2D Promotion (`ensure_in_vram` / `ensure_many_in_vram`)
Before executing `UNARY`, `BINARY`, `MM`, `REDUCE`, `INPLACE_INIT`, or `COPY_SHARD`:
- **`ensure_in_vram(sid, protect=...)`**:
  - If `sid` is already in `tier0`, `tier0.move_to_end(sid)` refreshes its MRU position in O(1) with zero transfers.
  - If `sid` is in `tier1`, `evict_for_budget(nbytes, protect=protect | {sid})` makes room in Tier-0, then promotes via `cpu_t.to(device=dev, non_blocking=cpu_t.is_pinned())`.
- **`ensure_many_in_vram(sids, protect=...)`** (used by `BINARY`):
  - Computes the combined byte footprint of all Tier-1 inputs, runs one `evict_for_budget` pass protecting all inputs together, and promotes them without evicting one input while promoting the next.
- **`GET` & `GET_SLICE`**:
  - Read directly from whichever tier currently holds the shard (`tier0` or `tier1`) without promoting Tier-1 shards into VRAM, so `print(tensor)` or controller CPU fallbacks do not cause unnecessary VRAM thrashing.

### 4.3 Pre-Op Headroom, OOM Retry, and Oversized (> `vram_budget`) Shards
1. **Pre-op output headroom:** `ALLOC_EMPTY`, `PUT`, `COPY_SHARD`, `UNARY`, `BINARY`, and `MM` estimate output and temporary payload bytes and call `evict_for_budget` *before* launching the GPU allocation/kernel. On CUDA with default budgets, `evict_for_budget` also checks real free driver VRAM (`torch.cuda.mem_get_info` + cached-allocator headroom) so external GPU allocations or cuBLAS/MPS workspace growth still trigger timely eviction.
2. **OOM recovery (`_run_with_oom_retry_locked`):** If an allocation or kernel still raises `torch.OutOfMemoryError` (or an out-of-memory `RuntimeError`), the worker synchronizes, calls `empty_cache()`, evicts another LRU shard to Tier-1, increments `oom_retries`, and retries automatically.
3. **Oversized shards (`nbytes > vram_budget`):** A single shard larger than Tier-0 (e.g., allocating a 24+ GiB tensor on a 16 GiB GPU) cannot fit in Tier-0 alone. `ShardStore` allocates/stores it directly in Tier-1 (`direct_tier1_allocs += 1`) and executes worker-side ops (`INPLACE_INIT`, `UNARY`, `BINARY`, `REDUCE`, `MM`, `COPY_SHARD`) on the host CPU tensor, storing outputs in Tier-1 if oversized or Tier-0 if they fit — eliminating `OutOfMemoryError` even for single huge tensors while still enforcing `ram_budget`.

---

## 5. Telemetry, Profiler & NVML Integration

- **`DensorWorker._info()`**: reports `tier0_used`, `tier0_total`, `tier0_shards`, `tier1_used`, `tier1_total`, `tier1_shards`, `tier1_pinned_bytes`, `tier1_enabled`, `vram_budget`, `ram_budget`, `ram_reserve`, `host_pool_bytes`, `evictions`, `promotions`, `tier0_to_tier1_bytes`, `tier1_to_tier0_bytes`, `tier1_dma_bytes`, `oom_retries`, and `direct_tier1_allocs`.
  - When `tier1_enabled` is `True` (default CUDA or explicit `vram_budget`), `tier0_used` reports `tier0_shard_bytes` (so idle leak checks see `0` even with CUDA context overhead) and `tier0_total` reports physical VRAM (or the explicit `vram_budget` cap when explicitly specified).
- **Per-RPC DMA deltas (`TierMoveStats.to_rpc_fields()`)**: RPC responses include `evicted`, `evictions_delta`, `promotions_delta`, `dma_to_tier1_bytes`, and `dma_to_tier0_bytes`, feeding `WorkerClient.evictions_observed` and `densor.profile()` inline telemetry.
- **`nvml_shim/state_updater.py` & `densor/smi.py`**: aggregate `total_bytes = tier0_total + tier1_total` and `used_bytes = tier0_used + tier1_used` with top-level summary fields placed within the first 512 bytes (for `shim_overrides.c`'s 4 KiB read buffer), so `nvidia-smi` and `densor-smi` display the unified ~90 GiB pool live.
- **`densor.device_module.format_status()`**: surfaces per-worker Tier-0 / Tier-1 residency and eviction counts in `densor.print_status()`.

---

## 6. Verification Plan

1. **Unit & Integration (`tests/test_tiered_memory.py`):**
   - `ShardStore` LRU ordering, `protect` sets, batch `ensure_many_in_vram`, zero-byte shard retention, `ram_budget` enforcement, and `MutableMapping` parity.
   - Mocked CUDA backend defaults (free memory minus the reserve, the `0.85 * total_vram` lower limit, `0.75 * host_ram`), `--vram-budget 0` / `--ram-budget 0` opt-outs, single-copy pinned D2H eviction, and `non_blocking=True` H2D promotion; MPS default skip vs. explicit budget override.
   - Pre-op output eviction, `torch.OutOfMemoryError` retry recovery, oversized (`> vram_budget`) direct-to-Tier-1 allocation + ops, `GET`/`GET_SLICE` non-promotion, and `AdamW` ZeRO-Offload parity.
   - Telemetry parity across `densor.cluster_info()`, `densor.profile()`, `densor.print_status()`, `nvml_shim/state_updater.py`, and `densor-smi`.
2. **Existing Suites & Static Checks:**
   - `uvx ruff check densor nvml_shim scripts tests`
   - `uvx ty check --python .venv/bin/python densor nvml_shim scripts tests`
   - Full `pytest` unit + `densor.judge` (`ops`, `autograd`, `eviction`) suites on Linux and macOS CI runners.
