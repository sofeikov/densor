# Direct Parallel `safetensors` Loading & Tier-2 NVMe `mmap` Backing

**Issue:** [#12](https://github.com/sofeikov/densor/issues/12) · **Milestone:** [#8 (v0.3)](https://github.com/sofeikov/densor/issues/8)  
**Target modules:** `densor/safetensors_loader.py`, `densor/worker.py`, `densor/runtime.py`, `densor/protocol.py`, `densor/enums.py`, telemetry (`densor/smi.py`, `nvml_shim/state_updater.py`, `densor/device_module.py`, `densor/dashboard/schemas.py`, `densor/dashboard/state.py`)

---

## 1. Motivation & Problem Statement

`torch.load(...)` and `AutoModelForCausalLM.from_pretrained(...).to("densor:0")` materialize the entire checkpoint in controller RAM before scattering shards across workers. A 60+ GiB checkpoint therefore exceeds a 16–32 GiB controller's RAM and swaps or crashes even though the aggregate cluster VRAM + pinned RAM is large enough.

In addition, Tier-0 VRAM + Tier-1 pinned host RAM is still bounded by the sum of all node RAM. A 70B+ checkpoint or optimizer state can exceed that combined capacity and currently raises `MemoryError` from `ShardStore._check_ram_budget`.

This change adds two orthogonal capabilities:

1. **Metadata-only parallel `safetensors` loading** (`densor.load_safetensors` plus a `transformers` `from_pretrained` hook / `densor.from_pretrained`). The controller parses only the tiny JSON header and metadata, plans dim-0 shards, and instructs each worker to slice/stream **only its assigned dim-0 rows** with `safetensors.safe_open` directly from the file into Tier-0 VRAM or Tier-1 pinned RAM (or Tier-2 when configured).
2. **Tier-2 NVMe `mmap` spill** (`--nvme-cache-dir`, `--nvme-budget`) as an optional third memory tier backed by `mmap`-ed files under the cache directory, with asynchronous read-ahead from Tier-2 into Tier-1 and lazy promotion into Tier-0.

---

## 2. `safetensors` Wire Format & Direct Loader API

### 2.1 Controller header parse + worker `safetensors.safe_open` slices

The loader uses the official `safetensors` Rust-backed package on workers and a minimal controller-side header reader for metadata planning. We intentionally do **not** call `safe_open` on the controller because it mmaps the entire file (a 60+ GiB checkpoint fails with `ENOMEM` on Linux hosts with strict overcommit / address-space limits). The controller:

- reads only the 8-byte length + JSON header, validates tensor offsets/lengths, and closes the file immediately (no payload bytes, no full-file mmap);
- sorts tensors by `data_offsets` and plans dim-0 shards;
- sends each worker `(path, tensor_name, start, end, local_shape, dtype)`, letting the worker call `safetensors.safe_open(...).get_slice(name)[start:end]` (mmap-backed slice) before copying into the selected tier.

For 0-d tensors (read via `get_tensor(name)`) and tensors whose dim-0 is smaller than the worker count, the existing `_plan_shards` policy is reused (single shard on worker 0).

### 2.2 Public API (`densor/safetensors_loader.py`)

- `densor.load_safetensors(source, *, device="densor:0", dtype=None, tier=None, prefetch=False, revision=None, cache_dir=None, local_files_only=False, token=None, chunk_size=512, keys=None, worker_path_map=None) -> dict[str, torch.Tensor]`
  - Accepts a single file, a directory containing `model.safetensors` / `model.safetensors.index.json` / `*.safetensors`, a sequence of files, a `model.safetensors.index.json` path, or a HuggingFace repo id (resolved via `huggingface_hub.snapshot_download(..., allow_patterns=["*.safetensors", "model.safetensors.index.json"])`).
  - Validates `torch.device(device).type == "densor"`, enforces a `100 MiB` header-size cap and non-negative integer dimensions/offsets in `parse_safetensors_header`, and validates `model.safetensors.index.json` entries stay strictly within the index directory (`is_relative_to`, rejecting `..` and absolute paths).
  - Accepts a shard link out of the index directory only when it points into the blob directories of the same HuggingFace cache: `models--<id>/blobs/<hash>`, or `blobs/<xx>/<hash>` for files that newer `huggingface_hub` versions share between models. *Example:* `Qwen2.5-7B` has four shard files, and each one links to `hub/blobs/<xx>/<hash>`.
  - Optional `dtype` converts only floating-point non-FP8 tensors on workers (preserving `float8_e4m3fn` / `float8_e5m2` quantized weights alongside integer/boolean buffers unless `dtype` itself is FP8).
  - Optional `keys` filters tensors before planning shards or dispatching `LOAD_SHARDS`.
  - Multi-host resolution:
    1. **HF logical coordinates:** Repo-sourced descriptors carry optional `hf_repo_id`, `hf_revision`, `hf_filename`, and `hf_local_files_only`; if the controller path does not exist on a worker, the worker resolves and caches it locally via `huggingface_hub.hf_hub_download(...)`.
    2. **Explicit `worker_path_map`:** Optional `{worker_idx_or_name: dst_path | (src_prefix, dst_prefix)}` remaps paths per worker without resolving local symlinks before prefix matching.
    3. **Chunked streaming fallback:** If a worker still lacks local access to the file (`{"missing_file": True}`), the controller opens its local file via `safe_open`, reads only that worker's assigned `[start:end]` slice one tensor slice at a time (releasing each buffer immediately), and uploads via `PUT` with the target `tier` hint.
  - Returns an ordered mapping of tensor names to `densor:0` tensors backed by freshly registered `StorageEntry` + `ShardSpec` records.
- `densor.from_pretrained(repo_or_path, *, model_cls=None, device="densor:0", dtype=None, ...)` and `densor.install_transformers_from_pretrained_hook()`
  - The hook wraps `transformers.PreTrainedModel.from_pretrained` (and therefore `AutoModel*.from_pretrained`) when `device_map`, `torch_device`, or `device` targets `densor*`.
  - It instantiates the model skeleton under `torch.device("meta")` (zero controller RAM), loads tensors directly on workers via `load_safetensors(..., keys=model_keys)`, then assigns them via `load_state_dict(..., assign=True)` and ties weights.
  - Non-`densor` calls pass through to the original `from_pretrained` unchanged.
- `densor.prefetch(tensors)` dispatches a `PREFETCH` RPC to schedule Tier-2 -> Tier-1 read-ahead.

### 2.3 Worker RPC protocol

New `RpcCommand` members:

- `LOAD_SHARDS`: request body `{"cmd": "LOAD_SHARDS", "shards": [ShardLoadSpec, ...]}` where each spec carries `shard_id`, `path`, `name`, `start`, `end`, `shape`, `dtype`, optional `tier`, optional `hf_*` coordinates, plus standard `storage_id` / `session_id` / `owner_pid`. Workers validate regular-file `.safetensors` (or resolved HF blob) paths and optional `--allowed-load-roots` / `DENSOR_ALLOWED_LOAD_ROOTS`, group specs by resolved file path, open each file **once** per chunk with `safe_open`, perform slicing/casting/Tier-2 file writes **outside `DensorWorker.lock`** (never starving `HEARTBEAT`/`INFO`), and acquire `DensorWorker.lock` only for budget checks and `ShardStore` commits. Missing local files return `{"shard_id": sid, "missing_file": True, "path": path}` so the controller streams only those slices.
- The worker looks up each file once for each request, not once for each tensor. *Example:* macOS asks the automounter about every path below `/home`, which takes about 100 ms. A Mac worker that gets 146 tensors in four files under `/home/user/.cache` does four lookups.
- `PREFETCH`: request body `{"cmd": "PREFETCH", "shard_ids": [...]}` deduplicates and bounds Tier-2 shard IDs against Tier-1 `ram_budget` in the worker's background prefetch queue and returns immediately.

Loader dispatch groups specs per worker in bounded chunks (`chunk_size=512` shards, and at most 1 GiB to read from the source type or to store; a larger shard gets its own request). The request carries `read_bytes`, and the client waits 60 s plus the time to read these bytes at 4 MB/s. *Example:* a 1 GiB request can take 328 s. When a worker without the file can download it from the HuggingFace Hub, the size of the file is added. The dispatcher issues the requests in parallel through `ClusterClient.call_rpc`, so controller-side memory stays proportional to header metadata only (~a few MiB even for 60k+ tensors).

---

## 3. Tier-2 NVMe `mmap` Tier

### 3.1 Data model

`MemoryTier` gains `TIER2 = "tier2"`; telemetry enums (`ShardTierSummary`, `TierFilter`) gain matching `TIER2` members.

`ShardStore` gains:

- `nvme_cache_dir: Path | None`, `nvme_budget: int | None = None` (new worker CLI flags `--nvme-cache-dir` / `DENSOR_NVME_CACHE_DIR`, `--nvme-budget` / `DENSOR_NVME_BUDGET`, plus `--allowed-load-roots` / `DENSOR_ALLOWED_LOAD_ROOTS`).
- `tier2: dict[int, Tier2Entry]` where `Tier2Entry` owns the cache file path, `mmap` handle, and a CPU tensor view (`torch.frombuffer` over the mapping, shaped/dtyped). `alloc_tier2` uses sparse `ftruncate`; materialized Tier-2 writes (`put_tier2`, `put_tier2_from_source`, `LOAD_SHARDS`) call `os.posix_fallocate` on POSIX when available so `ENOSPC` raises a catchable `OSError` instead of `SIGBUS`, close the backing file descriptor immediately after `mmap` on POSIX, and write via bounded 64 MiB row chunks.
- Tier-2-only mode (`--ram-budget 0 --nvme-cache-dir ...`): keeps `vram_budget` intact while disabling Tier-1 (`tier1_enabled=False`) so Tier-0 spills directly to Tier-2.
- `tier1` becomes an `OrderedDict[int, torch.Tensor]` so LRU spill to Tier-2 is deterministic.

`ShardStore` remains a `MutableMapping[int, torch.Tensor]`; `__getitem__`/`__contains__`/`__len__`/`__iter__`/`tier_of`/`discard`/`remove`/`__delitem__` include Tier-2 and delete/unmap cache files immediately (`discard` closes `mmap` without exporting `entry.tensor`) when a shard leaves Tier-2.

### 3.2 Spill & promotion policy

- `fits_in_tier1(nbytes)` checks `ram_budget`; `fits_in_tier2(nbytes)` checks `nvme_budget`.
- `_make_ram_room(add_bytes, protect)` spills LRU Tier-1 shards to Tier-2 when `tier2_enabled`, preserving protection sets. Without Tier-2 the existing `MemoryError` behavior for `ram_budget` overflow is unchanged.
- `evict_one_lru`: a Tier-0 victim goes to Tier-1 when it fits after spilling older Tier-1 shards to Tier-2; if Tier-1 is disabled or the victim exceeds `ram_budget`, it spills directly to Tier-2 (incrementing `tier0_to_tier2_bytes` and `tier2_spills`). `DensorProfiler` tracks `tier0_to_tier2_bytes` and `tier2_to_tier0_bytes` separately from Tier-1 DMA.
- In-place ops on Tier-2 shards avoid re-writing or aliasing mmap views; promoting a Tier-2 shard to Tier-1 (`put_tier1` / `promote_tier2_to_tier1`) copies to a real host RAM tensor and reclaims the Tier-2 `nvme_budget` before spilling Tier-1 victims.
- Oversized allocations (`vram_budget` and `ram_budget` both exceeded) allocate directly in Tier-2 (`alloc_tier2`) with sparse backing files, and `GET` / `GET_SLICE` read mapped slices without promoting to VRAM or loading the whole shard into RAM. This satisfies allocating/inspecting weights larger than combined cluster VRAM + RAM.
- `ensure_in_vram`:
  - Tier-2 shards that fit in Tier-0 are copied (via pinned host staging on CUDA) to Tier-0, after which the Tier-2 mapping is removed.
  - Oversized Tier-2 shards remain in Tier-2 (mapped CPU tensor) for CPU-side execution fallback across all worker ops (`UNARY`, `BINARY`, `TERNARY`, `COPY_VIEW`, `CAT`, `INDEX_SELECT`, `MM`, `LAYER_NORM_BWD`, `RMS_NORM_BWD`, `SDPA_FWD/BWD`, etc.), matching Tier-1 oversized semantics.
- Async read-ahead: `DensorWorker` runs a daemon prefetch thread when Tier-2 is enabled. `PREFETCH` RPCs / `densor.prefetch()` enqueue deduplicated, `ram_budget`-bounded shard IDs; `store.promote_tier2_to_tier1(sid)` copies a Tier-2 shard into pinned Tier-1 host memory ahead of compute (reclaiming its NVMe file first, then spilling other Tier-1 shards as needed) and records read-ahead counters.

### 3.3 Concurrency & error invariants

- `ShardStore` mutations execute under `DensorWorker.lock`, while `LOAD_SHARDS` performs `safe_open` reads, slicing, dtype casts, and Tier-2 file copies outside `self.lock` so `HEARTBEAT`/`INFO` are never starved.
- `load_safetensors` validates safetensors headers/bounds, tensor slice shapes on workers, and dispatches only metadata descriptors (falling back to single-slice `PUT` streaming only for workers missing the local file). Failures roll back created worker shards and clean `RUNTIME._storages` entries only for workers whose `FREE` succeeded.
- Tier-2 writes respect `nvme_budget` with `MemoryError`; mmap/file handles are closed and cache files unlinked on `discard`, `FREE`, `GC`, session reap, or worker close / `SIGTERM`.
- No payload bytes traverse the controller sockets during worker-local direct loading; responses contain only JSON metadata.

---

## 4. Backward Compatibility

- Default behavior without `--nvme-cache-dir` is identical to v0.2 two-tier behavior; all existing Tier-0/Tier-1 budgets, error messages, and tests remain valid.
- Existing RPCs, `ShardStore` constructor defaults, and telemetry keys are preserved; new Tier-2 keys are additive.
- The `transformers` hook is explicit (`install_transformers_from_pretrained_hook()` or `densor.from_pretrained`) and never alters imports or non-densor calls.

---

## 5. Verification Plan

1. **Unit tests (`tests/test_safetensors_tier2.py`):**
   - Metadata-only `load_safetensors` across multi-worker CPU cluster: values match `safetensors.torch.load_file`, `safe_open` metadata only, no payload RPC traffic to controller, shard row slices match dim-0 split, dtype conversion, index.json/multi-file directory.
   - Large sparse synthetic checkpoint (e.g. 60+ GiB header with tiny/dummy allocation or multi-hundred-MiB file) confirms controller RSS delta stays `< 512 MiB` while workers stream assigned slices.
   - `ShardStore` Tier-2 spills under tight `ram_budget`: LRU spill to mapped files, budget enforcement, promotion/readahead, `GET`/`GET_SLICE` from Tier-2 without promotion, oversized allocation beyond VRAM+RAM, cleanup/unlink, `MemoryError` when Tier-2 budget exceeded.
   - Worker RPC `LOAD_SHARDS`, `PREFETCH`, async read-ahead, and telemetry keys.
2. **Existing suites & static checks:** full pytest unit suite, `ruff`, `ty`.
3. **Real Qwen rerun (`scripts/diagnose_qwen.py` on `sofeikov@100.68.165.35`):** sync branch to `~/densor`, rebuild `densor._C` if `csrc/` changed (not changed here), run against a temporary 2-worker CUDA cluster via `DENSOR_WORKERS="cuda-w0=127.0.0.1:7711,cuda-w1=127.0.0.1:7712"` without touching `~/.densor/cluster.json`, clean up workers on exit, measure controller RSS during `load_safetensors`/`from_pretrained` for `Qwen/Qwen2.5-0.5B` and audit `Qwen/Qwen4-35B-A3B-FP8`, verify `0` fallbacks, `token_match_with_native_cuda == true`, `leaked_workers_after_cleanup == []`. Record measured numbers in `README.md` and GitHub Pages docs, or file follow-up issues for gaps (e.g. missing cached Qwen4 weights).
4. **Docs audit:** update `README.md`, `docs/index.html`, `docs/architecture.html`, `docs/proof.html`, `docs/quickstart.html`, `docs/slides.html`, root `slides.html`, and `docs/assets/widgets.js`.

---

## 6. Implementation Notes & Measured Verification

- `LOAD_SHARDS` uses `safetensors.safe_open(...).get_slice(name)[start:end]`, which returns an mmap-backed slice without copying the full file, and copies into Tier-0/Tier-1/Tier-2 in bounded 64 MiB row chunks. `safetensors>=0.4` is a package dependency (`pyproject.toml` + CI setup action). The controller keeps a tiny header-only parser because `safe_open` itself mmaps the full file and fails on 60+ GiB sparse files under strict overcommit.
- The `from_pretrained` hook initializes the HuggingFace model skeleton under `torch.device("meta")`, assigns directly loaded densor tensors with `load_state_dict(..., assign=True)`, and lets `model.initialize_weights()` materialize non-persistent buffers (such as RoPE `inv_freq`) while marking loaded parameters initialized.
- **Measured on `sofeikov@100.68.165.35` (2-worker RTX 5070 Ti CUDA cluster, `PyTorch 2.9.1+cu128`, `transformers 5.27.1`, `DENSOR_WORKERS="cuda-w0=127.0.0.1:7711,cuda-w1=127.0.0.1:7712"`):**
  - `Qwen/Qwen2.5-0.5B`: 290 tensors loaded directly in `1.153 s`, controller RSS `793.4 → 794.8 MiB` (`+1.4 MiB`) in `diagnose_qwen.py` (standalone `load_safetensors`: `506.3 → 516.9 MiB`, `+1.6 MiB` after connect), `966/966` prefill + `4,845/4,845` decode native ops (`0` fallbacks), `token_match_with_native_cuda == true`, `leaked_workers_after_cleanup == []`.
  - `Qwen/Qwen4-35B-A3B-FP8`: cached metadata/index audit confirms `60.16 GB`, `64,361` tensors, `33` shards; remote HF cache contains only `7.1 MB` metadata (weights not downloaded), so full 60.16 GB weight validation is a follow-up. The 4-layer synthetic Qwen4 forward remains `861/861` native ops (`0` fallbacks).
  - Tier-2 NVMe proof: two CUDA workers with `--vram-budget 64MiB --ram-budget 64MiB --nvme-cache-dir /tmp/densor_nvme_proof --nvme-budget 512MiB` (256 MiB combined Tier-0+Tier-1) allocated/inspected a `512 MiB` `bfloat16` tensor (`268,435,456` Tier-2 bytes/worker, `tier2_shards=1`), rendered `repr()` via `GET_SLICE`, and returned to `0` shards / `0` Tier-2 bytes after cleanup.
  - Synthetic 64 GiB sparse safetensors file test asserts controller RSS delta `< 512 MiB` with metadata-only dispatch.
