# Tier-2 NVMe mmap File-Descriptor Bounding (Issue #53)

## Problem and Motivation

Large checkpoints such as `Qwen/Qwen4-35B-A3B-FP8` contain more than 64,000 tensors. Previously, `ShardStore._create_tier2_entry` created one backing file and one `mmap.mmap` object for each Tier-2 shard.

PR #54 reduced the cost on POSIX from two open file descriptors per shard to one by closing the Python file handle immediately after `mmap.mmap()`. However, three limits still break 10k+ tensor checkpoints:

1. **CPython `< 3.13` `mmap` descriptor duplication:** On Python 3.11 and 3.12, `mmap.mmap` duplicates the passed file descriptor and keeps that copy open until `mm.close()`. With the default soft `RLIMIT_NOFILE = 1024`, a worker hits `OSError: [Errno 24] Too many open files` after ~1,000 Tier-2 shards.
2. **Linux `vm.max_map_count`:** The default Linux limit is 65,530 virtual memory mappings per process. One `mmap` per shard can exhaust this limit even when `RLIMIT_NOFILE` is high or `trackfd=False` is available.
3. **Filesystem inode churn:** Creating and unlinking tens of thousands of tiny shard files adds metadata overhead during model load, GC, and session reaping.

For example, a 64,361-tensor checkpoint totaling 60.16 GiB uses ~64,361 open FDs and ~64,361 VMA mappings with one-file-per-shard storage. Packing those tensors into 256 MiB arenas reduces both counts to ~241 (or 0 open FDs on Python 3.13+ with `trackfd=False`).

## Goals and Non-Goals

Goals:

- Bound open file descriptors, `mmap` mappings, and backing files for Tier-2 workloads with 10,000+ shards.
- Keep `ENOSPC` safe and catchable during materialized writes without preallocating unused full arenas.
- Preserve in-place Tier-2 ops, strict `nvme_budget` enforcement, and immediate unlink/close when an arena becomes empty.
- Raise low worker `RLIMIT_NOFILE` soft limits safely at startup on POSIX.
- Expose arena count and capacity in worker telemetry, `densor-smi`, and the dashboard.

Non-goals:

- Editing C++ extensions (`csrc/` or `setup.py`).
- Changing the RPC wire protocol for tensor payloads or `LOAD_SHARDS`.
- Adding a background defragmentation or compaction thread.

## Design

This change uses three complementary layers.

### 1. Arena-Backed Tier-2 NVMe Pool

`Tier2ArenaPool` manages shared `mmap`-backed arena files inside `nvme_cache_dir`. Multiple `Tier2Entry` objects carve non-overlapping, 64-byte-aligned slices from the same arena using `torch.frombuffer(arena.mm, dtype=torch.uint8, count=nbytes, offset=offset)`.

Constants in `densor/worker/store.py`:

- `DEFAULT_TIER2_ARENA_BYTES = 256 * 1024 * 1024` (256 MiB)
- `_TIER2_SLICE_ALIGN = 64` (64-byte slice alignment for SIMD and cache-line friendliness)
- `_TIER2_FALLOC_MIN_CHUNK = 64 * 1024` (64 KiB initial `posix_fallocate` chunk)
- `_TIER2_FALLOC_MAX_CHUNK = 16 * 1024 * 1024` (16 MiB maximum `posix_fallocate` chunk)

For example, when `nvme_budget` is `512` bytes and `nvme_arena_bytes` is not set, `ShardStore` caps the effective arena size to `_align_up(512) = 512` bytes. When `nvme_budget` is `64 MiB` and `nvme_arena_bytes` is not set, the effective arena size is `64 MiB`. When `nvme_budget` is `32 GiB` or unbounded, the effective arena size is `256 MiB`.

#### `Tier2Arena`

Each `Tier2Arena` owns one backing file (`tier2_arena_<id>_<hex>.bin`, mode `0o600`), one `mmap.mmap` object, and a sorted free list of byte extents:

- `free_extents: list[tuple[int, int]]`: sorted list of `(offset, length)` holes.
- `max_free_extent: int`: cached maximum hole length for O(1) rejection when an allocation cannot fit.
- `live_allocs: int`: number of active `Tier2Entry` slices in the arena.
- `used_bytes: int`: sum of aligned bytes currently allocated.
- `dedicated: bool`: `True` when the arena was created for a single shard larger than `arena_bytes`. Dedicated arenas never accept other shards.
- `fallocated_end: int` and `_next_falloc_chunk: int`: track geometric `os.posix_fallocate` growth.
- `fallocate_supported: bool`: flips to `False` if the filesystem returns `EOPNOTSUPP`, `EINVAL`, or `ENOTSUP`.
- `closed: bool`: prevents double-close or reuse after teardown.

`allocate(aligned_size)` rejects closed arenas, dedicated arenas, and requests larger than `max_free_extent` in O(1). Otherwise it performs a first-fit scan over `free_extents`, updates `live_allocs`, `used_bytes`, and `max_free_extent`, and returns the slice offset.

`free(offset, aligned_size, unlink=True)` inserts `(offset, aligned_size)` into `free_extents` using `bisect`, coalesces adjacent left and right holes, decrements `live_allocs` and `used_bytes`, and recomputes `max_free_extent`. When `live_allocs <= 0`, it calls `close(unlink=unlink)` immediately and returns `True` so the pool removes the arena.

#### Geometric Chunked `posix_fallocate`

Sparse allocations (`alloc_tier2`) use `os.ftruncate` and do not call `posix_fallocate`.

Materialized writes (`put_tier2`, `put_tier2_from_source`, `LOAD_SHARDS`) pass `fallocate=True`. Calling `os.posix_fallocate` on the full 256 MiB arena at creation would reserve 256 MiB of disk blocks for a single 64-byte shard. Instead, `ensure_fallocated(end_offset)` grows the reserved range geometrically:

```text
target = min(capacity, max(end_offset, fallocated_end + next_falloc_chunk))
next_falloc_chunk = min(next_falloc_chunk * 2, 16 MiB)
```

For example, a 256 MiB arena filled with small tensors allocates 64 KiB, then 128 KiB, then 256 KiB, up to 16 MiB steps. It never allocates past `capacity`, and it only reopens the file descriptor briefly when `open_fd` is `None`. On initial arena creation, `ensure_fallocated` reuses the already-open descriptor before closing it.

If `posix_fallocate` fails with `ENOSPC` (or any unexpected `OSError`), `allocate_slice` immediately rolls back the slice (closing and unlinking the arena if it had no other live slices) and re-raises the error.

#### `Tier2ArenaPool`

`allocate_slice(nbytes, fallocate=False)`:

1. Aligns `nbytes` up to a multiple of 64 bytes.
2. Acquires `self._lock`.
3. If `aligned_size <= self.arena_bytes`, scans `reversed(self._arenas)` so sequential loads hit the newest arena in O(1).
4. If an arena has space, runs `ensure_fallocated` when requested (rolling back on error) and returns `(arena, offset, aligned_size)`.
5. Otherwise creates a new arena with `capacity = aligned_size` (`dedicated=True`) if `aligned_size > self.arena_bytes`, or `capacity = self.arena_bytes` (`dedicated=False`).
6. Opens the file, calls `os.ftruncate`, runs initial `ensure_fallocated` if requested, maps it via `_mmap_file`, closes the file descriptor on POSIX (keeping `_file` only on Windows), reserves `(0, aligned_size)`, appends to `self._arenas`, and returns `(arena, 0, aligned_size)`.

### 2. `mmap.mmap(..., trackfd=False)` on POSIX Python 3.13+

CPython 3.13 added `trackfd=False` to `mmap.mmap` on POSIX. When `trackfd=False` is set, the kernel keeps the mapping valid after closing the passed descriptor, and Python does not duplicate or hold a descriptor for the `mmap` lifetime.

Helper `_mmap_file(fd, length)`:

- On POSIX with `sys.version_info >= (3, 13)`, calls `mmap.mmap(fd, length, trackfd=False)` via a kwargs dict (so type-checking targeting Python 3.11 stays clean).
- Catches `TypeError` and falls back to `mmap.mmap(fd, length)`.
- On Python 3.11, Python 3.12, and Windows, calls `mmap.mmap(fd, length)`.

For example, allocating 10,000 small shards on Python 3.14 leaves **0** open descriptors for the arena mapping, and on Python 3.12 leaves **1** open descriptor (for the single shared arena) instead of 10,000.

### 3. Worker Startup `RLIMIT_NOFILE` Soft-Limit Raising

On some Linux distributions and containers, the default `RLIMIT_NOFILE` soft limit is 1024 even when the hard limit is 524,288 or higher.

`_raise_nofile_soft_limit(target_soft=65536)` runs in `densor.worker.cli.run_worker` after `configure_logging()`:

- Returns `(0, 0, False)` if POSIX `resource` is unavailable.
- Queries `(soft, hard) = resource.getrlimit(resource.RLIMIT_NOFILE)`.
- If `soft >= target_soft`, does nothing.
- Computes desired limit: `target_soft` when `hard == resource.RLIM_INFINITY`, else `min(target_soft, hard)`.
- Attempts `resource.setrlimit(resource.RLIMIT_NOFILE, (desired, hard))`.
- On macOS, `hard` can be `RLIM_INFINITY` while `setrlimit` rejects values above `kern.maxfilesperproc` (typically 10,240 without kernel tuning). On `ValueError` or `OSError`, retries with `min(desired, 10240)`.
- Logs `INFO` when the soft limit is raised.
- Logs `WARNING` with `ulimit -n` guidance if the final effective soft limit remains below `4096`.

## CLI, API, and Telemetry Changes

- `ShardStore.__init__` accepts `nvme_arena_bytes: int | None = None` (raises `ValueError` if `<= 0`).
- `ShardStore` exposes `nvme_arena_bytes: int`, `tier2_arena_count() -> int`, and `tier2_arena_bytes() -> int`.
- `DensorWorker.__init__` accepts `nvme_arena_bytes: int | None = None` and forwards it to `ShardStore`.
- `densor.worker` CLI adds `--nvme-arena-bytes` (`envvar="DENSOR_NVME_ARENA_BYTES"`, default `None`), parsed with `parse_byte_size`.
- `DensorWorker._info()` includes:
  - `"tier2_arenas"`: active arena count (`int`).
  - `"tier2_arena_bytes"`: total mapped capacity across active arenas (`int`).
- `densor.smi`, `densor.dashboard.schemas.WorkerMetrics`, and `densor.dashboard.state` carry `tier2_arenas` and `tier2_arena_bytes`.
- `densor.worker.__init__` exports `DEFAULT_TIER2_ARENA_BYTES`, `Tier2Arena`, and `Tier2ArenaPool`.

No RPC command names, frame headers, or controller wire formats change.

## Concurrency and Error-Propagation Invariants

- **Lock hierarchy:** `DensorWorker.lock` -> `Tier2ArenaPool._lock` (leaf lock). `Tier2ArenaPool` never calls back into `DensorWorker` or `ShardStore`.
- **I/O outside locks:** `LOAD_SHARDS` still reads safetensors slices and copies tensor bytes into `entry.tensor` outside `DensorWorker.lock`. Because `allocate_slice` reserves unique byte ranges under `Tier2ArenaPool._lock`, concurrent threads safely copy into distinct slices of the same arena without overlapping writes.
- **Buffer-protocol lifetime:** `Tier2Entry.close()` sets `self.tensor = None` before calling `pool.release_slice(...)`. That releases the tensor's buffer export on `arena.mm` before `mm.close()` runs when `live_allocs` hits zero. If another caller still holds an external reference to the tensor when the last slice closes, `Tier2Arena.close()` catches `BufferError`, logs a warning, closes `_file` if present, and unlinks the path.
- **`store.remove(sid)` safety:** Previously, `ShardStore.remove(sid)` returned a Tier-2 entry's mapped tensor directly without closing `entry._mm`. With shared arenas, returning a live slice into a shared `mmap` would prevent `arena.mm.close()` or expose unmapped memory. `remove(sid)` now clones `entry.tensor.detach().clone()` to a detached CPU tensor, closes and releases the Tier-2 entry, and returns the clone.
- **Zero-copy scratch teardown:** `DensorWorker.p2p_free_scratch_locked(sid)` discards its result, so it calls `self.store.discard(sid)` instead of `self.store.remove(sid)` to avoid an unnecessary CPU clone.
- **Error rollback:** Any exception during `allocate_slice` or `_create_tier2_entry` closes/releases the partial slice or arena so no leaked files, mappings, or live counts remain.

## Edge Cases

- **Zero-byte shards:** Return a `Tier2Entry` backed by an empty CPU tensor with `_arena=None` and `_pool=None`. No arena is created.
- **In-place Tier-2 ops:** `ShardStore._shares_tier2_storage` compares `untyped_storage().data_ptr()`. On PyTorch, `torch.frombuffer(arena.mm, dtype=torch.uint8, count=nbytes, offset=offset)` produces a distinct `data_ptr()` equal to `base + offset` and `untyped_storage().nbytes() == nbytes`. Thus in-place ops on one shard never falsely alias another shard in the same arena, and `put_tier2(sid, store[sid])` remains a no-op.
- **Strict `nvme_budget`:** Budget checks remain based on logical `store.tier2_bytes()` (sum of live `entry.nbytes`). When `nvme_budget == 512` and a 512-byte shard is allocated, the arena capacity is capped at `512` bytes, and in-place ops never allocate a second file.
- **Cross-slice `free` and reuse:** When adjacent shards are freed, their holes merge into one larger extent so subsequent larger shards reuse the hole without growing the arena count.
- **Shutdown:** `ShardStore.close()` discards every `Tier2Entry` and then calls `self._tier2_pool.close()` so all arenas are closed and unlinked.

## Backward Compatibility

- Workers without `--nvme-cache-dir` behave identically.
- Existing `--nvme-cache-dir` and `--nvme-budget` flags work without requiring `--nvme-arena-bytes`.
- `tier2_arenas` and `tier2_arena_bytes` default to `0` in `WorkerMetrics` and `densor.smi`, so older workers remain compatible with newer dashboards and CLIs.
- Python 3.11 and 3.12 work seamlessly via the shared arena pool without requiring `trackfd=False`.

## Verification Plan

1. **Unit and integration tests (`tests/test_safetensors_tier2.py`):**
   - Update `test_tier2_mmap_closes_backing_fd_on_posix` to verify single-arena allocation and minimal FD delta.
   - `test_tier2_arena_10k_shards_bounded_fds`: allocate 10,000 Tier-2 shards, verify 1 arena file, FD delta `<= 4`, exact data on sampled shards, and clean unlink on close.
   - `test_tier2_arena_rollover_coalescing_reuse_and_reclaim`: verify rollover across small 512 B arenas, adjacent hole coalescing and reuse, and immediate close/unlink when an arena empties.
   - `test_tier2_dedicated_arena_for_oversized_shard`: verify dedicated arena lifecycle for a shard larger than `nvme_arena_bytes`.
   - `test_tier2_remove_returns_detached_tensor_and_releases_arena`: verify `remove()` returns a valid detached tensor and closes/unlinks the arena cleanly.
   - `test_tier2_arena_concurrent_alloc_and_discard`: 4 threads concurrently allocating and discarding Tier-2 entries with no races or overlapping pointers.
   - `test_mmap_file_trackfd_and_raise_nofile_soft_limit`: mock-test `trackfd=False` and `TypeError` fallback plus `_raise_nofile_soft_limit` edge cases (normal raise, hard cap, warning below 4,096, already-high no-op, macOS `RLIM_INFINITY` fallback).
   - `test_worker_info_reports_tier2_arenas_and_cli_option`: verify `DensorWorker._info()` fields and `--nvme-arena-bytes` CLI parsing.
2. **Quality and CI checks:**
   - `uvx ruff check densor nvml_shim scripts tests`
   - `uvx ty check --python .venv/bin/python densor nvml_shim scripts tests`
   - `.venv/bin/pytest -q tests/test_safetensors_tier2.py tests/test_cli_and_logging.py tests/test_smi.py tests/test_dashboard.py`
   - Full GitHub Actions CI matrix across Linux and macOS runners.
