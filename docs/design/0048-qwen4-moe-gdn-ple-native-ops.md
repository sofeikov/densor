# Design Doc 0048: Qwen4 MoE, GatedDeltaNet & PLE Native Dispatch Ops

- **Issue:** [#48 — Qwen4 MoE / GatedDeltaNet / PLE native dispatch gaps (122 remaining fallback ops)](https://github.com/sofeikov/densor/issues/48)
- **Base Branch:** `feat/issue-44-qwen4-fp8-conv-out` ([#44](0044-qwen4-fp8-conv-out-overloads.md) / PR #47)
- **Status:** Implemented

---

## 1. Problem & Motivation

Following `#44` (PR `#47`), `Qwen/Qwen2.5-0.5B` runs at **100.0% native** (`0 / 965` prefill and `0 / 4,840` decode fallbacks) with exact `cuda:0` token parity, and a 4-layer `Qwen/Qwen4-35B-A3B-FP8` synthetic `Qwen4MoeForCausalLM` forward passes end-to-end (`771 / 893 = 86.34%` native ops). However, **122 fallback calls** remain (`330.76 ms` out of `1,136.77 ms` total) across three Qwen4 subsystems:

1. **MoE Expert Routing & Grouped GEMMs (`grouped_mm_fallback`, 62 calls):**
   - `aten::mm.out` (32 calls): `transformers`'s `grouped_mm_experts_forward` falls back to `_grouped_mm_fallback` (or calls `torch._grouped_mm` which is `CompositeExplicitAutograd` and decomposes or falls back). Per-expert sliced `mm.out` receives a 2-D slice of `[E, K, N]` weights (`weight[i].T`, e.g., `[256, 256]` with `stride=[1, 256]`, `base=[4, 256, 256]`), zero-row slices (`[0, 256]`), and strided `out=output[start:end]` views. Meanwhile, `_handle_mm` currently requires `a_views` non-`None` and contiguous base `out_shards`.
   - `aten::index.Tensor_out` (9 calls) and `aten::_index_put_impl_` (4 calls) for token-to-expert permutation (`hidden_states[perm // num_top_k]`) and inverse permutation (`inv_perm[perm] = arange(S)`).
   - `aten::topk.values` (5 calls), `aten::sort.values_stable` (4 calls), `aten::floor_divide` (8 calls, including Python `int` scalars from C++ `toPyObject`), and `aten::histc` (4 calls, `int32` expert counts).

2. **GatedDeltaNet (`linear_attention`, 26 calls):**
   - `aten::linalg_solve_triangular` (6 calls, `[1, 4, 1, 64, 64]` lower/unitriangular solve).
   - `aten::masked_fill_.Scalar` (8 calls, including `[1, 4, 1, 64, 64]` with `[64, 64]` trailing bool mask and non-base views).
   - `aten::clamp_min.out` (5 calls), `aten::softplus.out` (3 calls), `aten::sign.out` (1 call).
   - `aten::mul.out` (3 calls): mixed `bfloat16 * float32 -> float32` (`_handle_binary` Case 1 previously required `a_dtype == b_dtype`).

3. **PLE N-gram Embedding, Indexer & Masking Helpers (34 calls):**
   - `aten::unfold` (3 calls): pure strided view creation on `[1, 4, 1024]`, `[1, 4, 1024, 1]`, and `[1, 1, 1024, 1, 4]`.
   - `aten::_cummax_helper` (3 calls) and `aten::gather.out` (2 calls).
   - `aten::bitwise_and.Tensor_out` (3), `aten::bitwise_xor.Tensor_out` (3), `aten::bitwise_not.out` (1), `aten::bitwise_or.Tensor_out` (1), `aten::remainder.Tensor_out` (2).
   - `aten::ge.Scalar_out` (2) and `aten::sub.out` (3): cross-shard views `[1, 6]` / `[1, 4]` sliced from `base=[6]` / `base=[5]` (`_resolve_shard_views` returns `None`).
   - `aten::add.out` (4): mismatched dim-0 shard splits (`[4, 256]` split `[0..2, 2..4]` vs `[4, 256]` single-shard `[0..4]`).
   - `aten::searchsorted.Tensor` (1), `aten::scatter.value_out` (1), `aten::scatter_add.out` (1, with 0-stride expanded index).

### Goals
- Eliminate **all 122** Qwen4 tiny-config fallback ops (**861 / 861 = 100.0% native**, `0` fallbacks under `densor.strict("error")` as native `_grouped_mm` fuses 32 per-expert `mm.out` calls into 8 `_grouped_mm` calls) in pure Python without modifying `csrc/densor_backend.cpp` or `setup.py` (preserving CI's cached `densor._C` binary).
- Support `aten::_grouped_mm` natively via `torch.library.Library` registration in `densor/llm_ops.py` backed by worker `RpcCommand.GROUPED_MM` (plus general single-shard sub-view and `out_view` support in `_handle_mm` for sliced fallback callers).
- Preserve `Qwen/Qwen2.5-0.5B` at **100.0% native** (`0 / 965` prefill, `0 / 4,840` decode) with exact `cuda:0` token parity and `0` leaked shards.

### Non-Goals
- Modifying `csrc/densor_backend.cpp` or `setup.py`.
- Rewriting capacity-weighted sharding (`#4`), streaming PLE loading (`#12`), or HuggingFace `device_map="densor:0"` (`#23`).

---

## 2. Wire, Enum, Runtime & Worker Design

### 2.1 Canonical Enums (`densor/enums.py`)
- **`RpcCommand`:** `GROUPED_MM`, `TOPK`, `SORT`, `HISTC`, `INDEX`, `INDEX_PUT`, `SOLVE_TRIANGULAR`, `CUMMAX`, `GATHER`, `SCATTER`, `SCATTER_ADD`, `SEARCHSORTED`.
- **`UnaryOp`:** `SIGN`, `SOFTPLUS`, `BITWISE_NOT`, `FLOOR_DIVIDE_SCALAR`, `REMAINDER_SCALAR`, `BITWISE_AND_SCALAR`, `BITWISE_OR_SCALAR`, `BITWISE_XOR_SCALAR`.
- **`BinaryOp`:** `FLOOR_DIVIDE`, `REMAINDER`, `BITWISE_AND`, `BITWISE_OR`, `BITWISE_XOR`, `MASKED_FILL_SCALAR`.

### 2.2 View Materialization, Mixed-Dtype Binary & Split-Mismatch Dispatch (`densor/runtime.py`)
1. **Single-shard storage-span containment in `_resolve_shard_views` (Case 3.5):**
   When a tensor has multiple dim-0 shards (`len(entry.shards) > 1`) but a view's exact `[min_offset, max_offset]` storage span (e.g., `expert_weights[e].T` for `[256, 256]` from `[4, 256, 256]`) fits wholly inside a single shard `[lo, hi)`, resolve it as a single-shard view with adjusted `offset = t_offset - lo` so zero data is moved.
2. **Materialization helper (`_materialize_densor`):**
   For genuinely cross-shard views (such as `[1, 6]` from `base=[6]` or `[1, 4]` from `base=[5]`) where `not inplace`, gather and re-wrap once as a contiguous tensor before dispatching natively—keeping execution off `_cpu_fallback`.
3. **Mixed-dtype & mismatched-split `_handle_binary`:**
   - Remove the `a_dtype == b_dtype` restriction in Case 1 when `not inplace`, outputting `res_dtype = torch.result_type(a, b)` (covering `bfloat16 * float32 -> float32`).
   - Add **Case 1b** when `a_shape[0] == b_shape[0]` with mismatched dim-0 shard splits: choose reference views (`a_views` for `inplace` or default, `b_views` if `out` matches `b_views`), gather only the non-reference operand, and ship per-worker `[start:end]` slices via `RpcCommand.BINARY` (`fire_and_forget=True`).
   - Support Python scalars on `FLOOR_DIVIDE`, `REMAINDER`, `BITWISE_{AND,OR,XOR}`, and `DIV` with `rounding_mode`, plus `MASKED_FILL_SCALAR` on resolved strided views.
4. **Pure-view `aten::unfold`:**
   Compute exact `out_shape` and `out_strides` via `t.as_strided(out_shape, out_strides, int(t.storage_offset()))` with zero RPCs.
5. **Upgraded `_handle_mm`:**
   - Zero-size early return (`out_shape[0] == 0` or `out_shape[1] == 0`), `K == 0` zero-fill + bias.
   - Use `_resolve_out_views` + worker `out_view` support in `RpcCommand.MM` so `torch.mm(a, b, out=output[start:end])` runs natively on workers.

### 2.3 Native LLM & Worker RPC Operators
- **`RpcCommand.GROUPED_MM` + `aten::_grouped_mm` (`densor/llm_ops.py`):**
  - Registered on `PrivateUse1` via `torch.library.Library("aten", "IMPL")`.
  - For 2-D `mat_a [S, K]` × 3-D `mat_b [E, K, N]` with `offs [E]`: checks expert-weight locality and activation shard locality, partitions `mat_a` slices (`local_offs`) per worker (handling empty experts and EP sentinel rows `offs[-1] < S`), and executes `torch._grouped_mm` on CUDA (catching unsupported dtype/alignment errors and falling back locally on the worker to per-expert `torch.mm` without any host round-trip). Co-located second GEMM (`down_proj`) runs with zero activation or weight transfer. When all expert weights and `offs` are on one worker, the request has `offs_id` in place of `local_offs`, and the controller does not read the offsets ([replay for mixture-of-experts models](moe-replay.md)).
  - Non-2D×3D shapes (3D×3D, etc.) are also handled natively via worker/controller execution.
- **`RpcCommand.TOPK` & `RpcCommand.SORT`:**
  - `norm_dim != 0` or single-shard: worker-local `fire_and_forget=True` with `_resolve_out_views` preserving `(values, indices)` identities.
  - Multi-shard `dim == 0`: 2-stage distributed top-k (gathering only `<= k` candidates per worker) and exact-tie-breaking `dim=0` sort.
- **`RpcCommand.HISTC`:**
  - Single-shard: `fire_and_forget=True`. Multi-shard: sums worker partial histograms (`return_result=True`), auto-resolving global `[min, max]` via `REDUCE` when `min == 0 and max == 0`.
  - Worker runs native `torch.histc` on CUDA and `float64` CPU shim on CPU/MPS for integer inputs (since MPS rejects integer `histogram_mps`).
- **`RpcCommand.INDEX` & `RpcCommand.INDEX_PUT`:**
  - Single-shard and multi-shard trailing-axis (`indices[0] is None`) run worker-local (`fire_and_forget=True` when non-bool-mask).
  - Multi-shard single dim-0 integer `INDEX_PUT` (e.g., `inv_perm[perm] = arange(S)`) partitions indices and values to owning shard workers with zero gather of `self_t` (`fire_and_forget=True`).
- **`RpcCommand.SOLVE_TRIANGULAR`:**
  - Batch-parallel (`ndim >= 3`) or single-shard worker execution (`fire_and_forget=True`) using `torch.linalg.solve_triangular` (with MPS fallback to CPU if unsupported).
- **`RpcCommand.CUMMAX`, `RpcCommand.GATHER`, `RpcCommand.SCATTER`, `RpcCommand.SCATTER_ADD`, `RpcCommand.SEARCHSORTED`:**
  - `norm_dim != 0` / batched / single-shard execute natively on workers (`fire_and_forget=True`); `aten::_cummax_helper` mutates `(values, indices)` in place and returns `None` (`-> ()` ATen schema).
  - Multi-shard `dim == 0` paths execute natively without triggering `_cpu_fallback`.

---

## 3. Concurrency, Sync Barriers & Memory-Tier Invariants

1. **FIFO ordering & `out_view` aliasing:** All new fire-and-forget RPCs travel on per-worker FIFO streams/batches. Worker writes through `out_view` use `_write_result_to_out_locked`, protecting `out_id` during eviction and materializing fresh `res` before `.copy_()`.
2. **`shaperules` sync barriers (`densor/sync_barriers.py`):** All static-shape ops (`unfold`, `sign`, `softplus`, `clamp_min`, bitwise, `remainder`, `floor_divide`, `masked_fill`, `linalg_solve_triangular`, `topk`, `sort`, `histc`, `_cummax_helper`, `cummax`, `gather`, `scatter`, `scatter_add`, `searchsorted`, `_grouped_mm`) are added to `_FAST_STATIC_OPS`. `aten::index` and `aten::_index_put_impl_` intentionally remain excluded so bool-mask indexing still enforces host sync barriers.
3. **MPS & Tier-0/Tier-1 resilience:** Every new worker command uses `_ensure_many_locked` / `_run_with_oom_retry_locked` with Tier-1 CPU fallback, and `_run_binary_gpu` aligns mixed-device operands (`float64` on CPU vs `float32` on MPS) via `_target_device(torch.result_type(a, b))`.

---

## 4. Backward Compatibility & Verification Plan

- **Wire & C++ compatibility:** Zero edits to `csrc/densor_backend.cpp` or `setup.py`; all existing RPC command schemas remain unchanged.
- **Verification:**
  1. `uvx ruff check densor nvml_shim scripts tests` & `uvx ty check --python .venv/bin/python densor nvml_shim scripts tests`.
  2. Unit & strict-mode integration suite (`tests/test_qwen4_native_ops.py` + existing `tests/` via `pytest -n 3`).
  3. Real HuggingFace diagnostics on `sofeikov@100.68.165.35` (`scripts/diagnose_qwen.py` against a 2-worker RTX 5070 Ti CUDA cluster, `PyTorch 2.9.1+cu128`, `transformers 5.27.1`):
     - `Qwen/Qwen4-35B-A3B-FP8` 4-layer tiny-config forward: `forward_ok == true`, **`861 / 861` (`100.0%` native, `0` fallbacks)** in `1,312.8 ms` (`32` per-expert `mm.out` calls fused into `8` native `_grouped_mm` calls), and passes under `densor.strict(StrictMode.ERROR)` with `max_diff = 0.00293` vs CPU `bfloat16` reference and `0` leaked shards.
     - `Qwen/Qwen2.5-0.5B`: **`965 / 965` prefill and `4,840 / 4,840` decode ops (`100.0%` native, `0` fallbacks)**, `token_match_with_native_cuda == true` (`" I'm trying to use"`), and `leaked_workers_after_cleanup == []`.
  4. Full GitHub Actions CI (`lint`, `linux-unit`, `linux-judge`, `macos-unit`, `macos-judge`) green, plus `README.md` and GitHub Pages (`docs/`) updated with measured results.
