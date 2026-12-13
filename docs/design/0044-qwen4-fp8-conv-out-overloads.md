# Design Doc 0044: Qwen4 / HF LLM Runtime Gaps (`Float8_e4m3fn`, `PrivateUse1` `convolution_overrideable`, Native `.out` Overloads)

- **Issue:** [#44 — Qwen4 / HF LLM runtime gaps: Float8_e4m3fn dtype, PrivateUse1 convolution_overrideable, and native .out overloads](https://github.com/sofeikov/densor/issues/44)
- **Milestone:** [#8 — Milestone v0.3: Lazy Graph Fusion, Prefetching & P2P Data Plane ("Actually Fast")](https://github.com/sofeikov/densor/issues/8)
- **Status:** Implemented

---

## 1. Problem & Motivation

During Milestone v0.2 real-model bring-up (`scripts/diagnose_qwen.py`, documented in `docs/reports/v0.2-validation-report.md`), auditing `Qwen/Qwen4-35B-A3B-FP8` and running `Qwen/Qwen2.5-0.5B` end-to-end on `densor:0` uncovered three concrete runtime gaps:

1. **`Float8_e4m3fn` (and `Float8_e5m2`) unsupported on wire, C++ backend, and Apple MPS:**
   `torch.empty((4, 4), dtype=torch.float8_e4m3fn, device="densor:0")` raises `RuntimeError: Unsupported densor scalar type: Float8_e4m3fn` in `csrc/densor_backend.cpp` (`scalar_type_to_name`), and `densor/protocol.py` lacks FP8 entries in `DTYPE_BY_NAME`, `NAME_BY_DTYPE`, and `DTYPE_BY_SCALAR_TYPE_ID`. Furthermore, Apple MPS in PyTorch 2.8.0 rejects FP8 dtype conversions (`TypeError: Trying to convert Float8_e4m3fn to the MPS backend...`) and lacks native `aten::_scaled_mm`, while `torch._tensor_str._Formatter` (`isfinite`) and `torch.allclose` (`mul_cpu_reduced_float`) raise `NotImplementedError` on FP8 CPU tensors.
2. **Missing `PrivateUse1` `convolution_overrideable` & `convolution_backward_overrideable`:**
   Running a 4-layer `bfloat16` `Qwen4MoeForCausalLM` configuration on `densor:0` fails inside `linear_attn` / `ple` `conv1d` with `NotImplementedError: convolution_overrideable not implemented`. PyTorch's `CompositeExplicitAutograd` `aten::convolution` routes custom `PrivateUse1` tensors through `aten::convolution_overrideable` (forward) and `aten::convolution_backward_overrideable` (backward), neither of which is registered in `densor/llm_ops.py`.
3. **15.6% `.out` overload fallbacks in `Qwen/Qwen2.5-0.5B` (`755 / 4,840` decode ops):**
   Even though `mul`, `neg`, `add`, `all`, and reductions already exist natively in functional form, `Qwen/Qwen2.5-0.5B` hits `_cpu_fallback` on:
   - RoPE (`aten::mul.out`, `aten::neg.out`, `aten::add.out`) whenever `q = qkv.transpose(1, 2)` or `x2 = x[..., half:]` produces a non-contiguous strided `out=` buffer from PyTorch structured kernels (currently rejected by `_resolve_out_shards` requiring `_is_base_view`), or when both `q` and `cos`/`sin` share `dim=0` (`B >= 2`) with broadcast trailing dims (`[B, H, S, D]` vs `[B, 1, S, D]`).
   - Greedy logits selection (`aten::argmax.out` on `[1, 151936]` transferring `12.15 MB`).
   - Mask/position helpers (`aten::ne.Scalar_out`, `aten::eq.Scalar_out`, `aten::arange.start_out`, `aten::cumsum.out`, `aten::all.all_out`) and `.Scalar_out` / `sum.out` / `mean.dtype_out` variants.

---

## 2. Goals & Non-Goals

### Goals
- Support `torch.float8_e4m3fn` and `torch.float8_e5m2` end-to-end across C++, wire serialization, `densor.formatting`, `densor.judge.tolerances`, CPU/CUDA/MPS worker residency (`_MPS_UNSUPPORTED_DTYPES`), native `UNARY` `CAST` (dequant/requant), and native `RpcCommand.SCALED_MM` (`aten::_scaled_mm` / `aten::_scaled_mm.out`).
- Register `aten::convolution_overrideable` and `aten::convolution_backward_overrideable` on `PrivateUse1` in `densor/llm_ops.py` backed by batch-parallel `RpcCommand.CONV_FWD` and `RpcCommand.CONV_BWD` (1D/2D/3D, grouped/depthwise, transposed, with/without bias).
- Eliminate `.out` fallbacks across RoPE, logits `argmax`, and causal/padding mask helpers by adding strided non-overlapping `out_view` support (`_resolve_out_views` + worker `_write_result_to_out_locked`), same-`dim=0` trailing broadcast in `_handle_binary`, comparison ops (`eq`/`ne`/`lt`/`le`/`gt`/`ge`), `argmax`/`argmin`, `arange`, `cumsum`, `any`, and missing `.out` / `.Scalar_out` / `.all_out` / `.dtype_out` overloads.

### Non-Goals
- Changing the dim-0 sharding strategy or implementing capacity-weighted placement algebra (tracked in `#4`).
- Implementing native Metal FP8 GEMM kernels in Objective-C++/MPS (instead, MPS workers store FP8 shards on Tier-1/CPU and dequantize to `float32`/`bfloat16`/`float16` for Metal `torch.mm`).

---

## 3. Wire, API & Runtime Design

### 3.1 FP8 Dtype Support (`Float8_e4m3fn`, `Float8_e5m2`) & `SCALED_MM`

- **C++ (`csrc/densor_backend.cpp`):** Add `c10::ScalarType::Float8_e4m3fn -> "float8_e4m3fn"` and `c10::ScalarType::Float8_e5m2 -> "float8_e5m2"` in `scalar_type_to_name`.
- **Protocol (`densor/protocol.py`):**
  - Register `"float8_e4m3fn"` (`ScalarType` ID `24`) and `"float8_e5m2"` (`ScalarType` ID `23`) in `DTYPE_BY_NAME`, `NAME_BY_DTYPE`, and `DTYPE_BY_SCALAR_TYPE_ID`.
  - Expose `FP8_DTYPES: frozenset[torch.dtype] = frozenset({torch.float8_e4m3fn, torch.float8_e5m2})`.
  - `pack_tensor` / `unpack_tensor` already view contiguous buffers as `uint8`, preserving raw FP8 bit patterns without pickle.
- **Formatting & Judge (`densor/formatting.py`, `densor/judge/tolerances.py`):**
  - Convert FP8 corner slices with `.float()` before passing to `torch._tensor_str._Formatter` (which otherwise fails on `torch.isfinite`).
  - Add FP8 entries to `DTYPE_TOLERANCES` (`float8_e4m3fn: (1.5e-1, 1.5e-1)`, `float8_e5m2: (2.5e-1, 2.5e-1)`) and run `isnan`/`isinf`/`torch.allclose` on `.float()` copies in `compare_tensors`.
- **Worker MPS Residency (`densor/worker.py`):**
  - Generalize `_MPS_UNSUPPORTED_DTYPES = frozenset({torch.float64}) | FP8_DTYPES` in `_target_device(dtype)`.
  - On MPS workers, FP8 shards stay on CPU (`Backend.CPU`) cleanly while `COPY_VIEW` / `UnaryOp.CAST` convert between FP8 (CPU) and `bfloat16`/`float16`/`float32` (MPS) in the right device order.
  - In `INDEX_SELECT` `VOCAB_PARTIAL`, mask via `torch.where` for `FP8_DTYPES` instead of `gathered * mask_view`.
- **Runtime Guards (`densor/runtime.py`):**
  - `_handle_unary` (except `UnaryOp.CAST`), `_handle_binary`, `_handle_ternary`, `_handle_reduce`, `_handle_mm`, and `_handle_argreduce` return `None` early when any operand has `dtype in FP8_DTYPES` so unsupported arithmetic never triggers worker kernel errors.
- **`RpcCommand.SCALED_MM` (`aten::_scaled_mm`, `aten::_scaled_mm.out`):**
  - Supports 2-D `a` (row-sharded) and `b` with `scale_a` (scalar or broadcastable `[M, 1]` / `[1, 1]`), `scale_b`, optional `bias`, optional `scale_result`, `out_dtype` (default `a.dtype`), `use_fast_accum`, and `out=`.
  - Single-worker co-located fast path keeps `b`, scales, and `bias` on worker with zero payload bytes; multi-worker row-sharded path slices `scale_a` per shard when `scale_a.shape[0] == M` and broadcasts `b`, `scale_b`, `bias`, and `scale_result`.
  - Worker execution tries native `torch._scaled_mm` on CUDA/CPU first and transparently falls back on `(RuntimeError, NotImplementedError, TypeError)` (and always on MPS) to dequantized GEMM (`(a.float() * scale_a.float()) @ (b.float() * scale_b.float()) + bias`, divided by `scale_result`, clamped to `torch.finfo(out_dtype).max` if FP8, cast to `out_dtype` on `_target_device(out_dtype)`).

### 3.2 `PrivateUse1` `convolution_overrideable` & `convolution_backward_overrideable`

- **Registration (`densor/llm_ops.py`):**
  - Register `convolution_overrideable` and `convolution_backward_overrideable` on `PrivateUse1` inside `register_native_llm_ops(runtime)`.
  - Both route through `runtime.run_registered_native_op("aten::convolution", ...)` and `runtime.run_registered_native_op("aten::convolution_backward", ...)`, ensuring profiler tracking, `densor.strict()` enforcement, and safe CPU fallback (calling `aten::convolution` / `aten::convolution_backward` on CPU tensors if unhandleable natively, e.g., unbatched non-4D/3D fallback edge cases, instead of re-entering `NotImplementedError`).
- **Batch-Parallel Native Execution (`RpcCommand.CONV_FWD`, `RpcCommand.CONV_BWD`):**
  - When `input` (and `grad_output` in backward) is batched (`ndim >= 3` for 1D/2D/3D conv) and sharded along `dim=0` (batch dimension) with `N >= 1`:
    - **Co-located 1-worker fast path:** Reference `weight_id` / `bias_id` directly on the worker (zero payload bytes) and, for backward, store `grad_input`, `grad_weight`, and `grad_bias` directly on the worker (`fire_and_forget=True`!).
    - **Multi-worker batch-sharded path:** Forward broadcasts `weight` (and optional `bias`) to each worker holding batch slices of `input`, runs `torch.ops.aten.convolution.default`, and stores local output slices (`fire_and_forget=True`). Backward runs `torch.ops.aten.convolution_backward.default` on each worker's batch slice (using local `go_id` when splits match or slicing expanded/0-stride `grad_output` such as `sum().backward()`), stores `grad_input` shards locally (`gi_id`), returns partial `grad_weight` / `grad_bias` bytes, and sums partials in `float32` on the controller before casting to `weight.dtype` and wrapping on `densor`.
    - **Unbatched / `N=1` channel-sharded inputs:** When `F.conv1d` unsqueezes an unbatched `[C, L]` tensor across 2 workers into `[1, C, 1, L]` (`in_views is None` with `input_t.shape[0] == 1`), the runtime executes `aten::convolution` / `aten::convolution_backward` natively via controller gather/wrap so unbatched convolutions still succeed under `densor.strict("error")`.

### 3.3 Native `.out` Overloads, Strided `out_view`, Comparisons, `argmax`/`argmin`, `arange`, `cumsum`

- **Strided Non-Overlapping `out_view` (`_resolve_out_views` & `_write_result_to_out_locked`):**
  - PyTorch structured kernels allocate `out` using `empty_strided` preserving input strides (e.g., `[1, 14, 6, 64]` transposed from `[1, 6, 14, 64]`).
  - `_is_non_overlapping_strided(out)` verifies all dimensions with `size > 1` have strictly positive, non-overlapping strides (`next_stride >= prev_stride * prev_size` when sorted ascending).
  - `_resolve_out_views` returns `[{"shard", "view": None, ...}]` for contiguous base views (rebinding/resizing if needed) and falls back to `_resolve_shard_views(out)` when `out` is a non-overlapping strided view matching `ref_views`'s split and expected shape/dtype.
  - Worker `_write_result_to_out_locked` writes `res` into `self._materialize_view(self.shards[out_id], out_view).copy_(...)` when `out_view` is present, protecting `out_id` from eviction during computation so aliased `out=x` works safely.
- **Same-`dim=0` Trailing, Rank-Expanded & 0-Stride Broadcast (`_handle_binary`):**
  - Case 1 allows `len(a_shape) == len(b_shape) >= 1 and a_shape[0] == b_shape[0]` with broadcastable trailing dimensions (`out_shape[0] == a_shape[0]`) and `_views_match_split(a_views, b_views)`, covering RoPE `q * cos` and `rotate_half(q) * sin` for arbitrary batch sizes `B >= 1`.
  - `_can_broadcast_small` adds `allow_expand_trailing: bool = False` so Cases 2/3 can expand size-1 trailing dimensions of a sharded tensor against a small operand (such as Qwen2.5 RoPE `position_ids[:, :, None] * inv_freq` `[1, S, 1] * [D] -> [1, S, D]` and Qwen4 `[3, 1, 4, 1] * [8]`), while never expanding `dim=0`. Cases 2/3 also slice `[:1]` on 0-stride `dim=0` expanded operands (such as `SumBackward0` scalar expansions during `.backward()`).
- **Integer `aten::histc` Fallback Shim (`_cpu_fallback`):**
  - HuggingFace `transformers`'s MoE router (`grouped_mm_experts_forward`) passes `int32` expert IDs to `torch.histc` for any non-CPU/non-MPS device (`device.type == "densor"`). Because PyTorch's CPU `histogram_cpu` kernel rejects integer tensors (unlike CUDA `histc`), `_cpu_fallback` evaluates integer `aten::histc` / `aten::histc.out` in `float64` on CPU and casts back to the input integer dtype (or `out.dtype`), preserving exact counts and CUDA dtype semantics.
- **Scalar & Tensor Comparisons (`eq`, `ne`, `lt`, `le`, `gt`, `ge`):**
  - `UnaryOp.{EQ,NE,LT,LE,GT,GE}_SCALAR` and `BinaryOp.{EQ,NE,LT,LE,GT,GE}` producing `torch.bool` outputs, wired for `.Scalar`, `.Scalar_out`, `.Tensor`, and `.Tensor_out` overloads.
- **`.out` Overload Coverage in `_dispatch_native`:**
  - `mul.Scalar_out`, `add.Scalar_out`, `sub.Scalar_out`, `div.Scalar_out`
  - `sum.out`, `mean.dtype_out`, `all.all_out`, `any` (`default`, `dim`, `out`, `dims`, `dims_out`, `all_out`)
- **`argmax` / `argmin` (`ReduceOp.ARGMAX`, `ReduceOp.ARGMIN`):**
  - For `dim != 0`: zero-gather worker-local `REDUCE_TO_SHARD` (`fire_and_forget=True`, eliminating the `12.15 MB` logits transfer in Qwen decode!).
  - For single-shard `dim == 0` / `dim is None`: worker-local `REDUCE_TO_SHARD` (`fire_and_forget=True`) when `out` is `None` or on the same worker.
  - For multi-shard `dim == 0` / `dim is None`: `RpcCommand.REDUCE` with `with_values=True` returns `(vals, idxs)` per shard; controller adds global row/flat offsets and selects the winning index with exact first-index tie-breaking (`argmax`/`argmin` on `[W, ...]`).
- **`arange.out` / `arange.start_out` (`RpcCommand.ARANGE`):**
  - Computes exact PyTorch element count, plans/resizes `out` shards, and dispatches per-shard `[shard_start, shard_end)` index ranges to workers (`fire_and_forget=True`).
- **`cumsum` / `cumsum.out` (`RpcCommand.CUMSUM`):**
  - Preserves PyTorch integral promotion (`bool`/`uint8`/`int8`/`int16`/`int32` → `int64` when `dtype is None`).
  - For `dim != 0` or single-shard: single `RpcCommand.CUMSUM` (`fire_and_forget=True`).
  - For multi-shard `dim == 0`: 2-step distributed prefix scan — Step 1 computes local `cumsum` and returns each shard's last slice (`return_tail=True`); Step 2 adds cumulative prior-shard tails to shards `1..W-1` via `RpcCommand.BINARY` (`BinaryOp.ADD`, `fire_and_forget=True`).

---

## 4. Concurrency, Aliasing, Error-Propagation & Tier-0/Tier-1 Invariants

1. **FIFO ordering per worker:** All async ops (`SCALED_MM`, `CONV_FWD`, single-worker `CONV_BWD`, `ARANGE`, `CUMSUM` local/step-2, `.out` unary/binary/ternary/reduce) preserve causal dependencies via per-worker FIFO TCP streams and `BATCH` coalescing.
2. **Data-dependent barriers (`densor/sync_barriers.py`):** All new static-shape ops are listed in `_FAST_STATIC_OPS` so they never force premature pipeline drains.
3. **Aliasing safety for `out_view`:** Worker handlers compute `res` into a fresh tensor before copying into `dst = _materialize_view(base_out, out_view)` and keep `out_id` in `protect`, guaranteeing `torch.mul(x, y, out=x)` on strided views never corrupts inputs or triggers self-eviction.
4. **Tier-0 ↔ Tier-1 resilience:** `CONV_FWD`, `CONV_BWD`, `SCALED_MM`, `ARANGE`, `CUMSUM`, and `out_view` writes follow existing `_run_with_oom_retry_locked` and Tier-1 CPU fallback patterns.

---

## 5. Backward Compatibility & Verification Plan

- **Wire compatibility:** Existing RPC commands remain unchanged; `out_view` defaults to `None` when omitted; `REDUCE` `with_values` defaults to `False`.
- **Verification:**
  1. Static checks: `uvx ruff check densor nvml_shim scripts tests` and `uvx ty check --python .venv/bin/python densor nvml_shim scripts tests`.
  2. Unit & integration tests (`tests/test_qwen4_runtime_gaps.py`):
     - `Float8_e4m3fn` & `Float8_e5m2` alloc, bit-exact roundtrip, corner `repr()`, casts, block-FP8 dequant linear, `torch._scaled_mm` / `_scaled_mm.out` (CPU + conditional MPS) under `densor.strict(StrictMode.ERROR)`.
     - `F.conv1d` (depthwise causal `groups=C`), `nn.Conv1d`, `nn.Conv2d`, `nn.Conv3d`, `nn.ConvTranspose1d`, unbatched 2-D input, and partial `output_mask` backward under `densor.strict(StrictMode.ERROR)`.
     - Qwen2.5 RoPE (`qkv.transpose(1, 2)` + `rotate_half`), strided/aliased `out=`, zero-`GET` `argmax` (`_SpyWorker`), `ne`/`eq`/`lt`/`le`/`gt`/`ge`, `arange`, `cumsum`, `all.all_out`, `any`, `sum.out`, `mean.dtype_out`, `.Scalar_out`, and an end-to-end Qwen2.5 decode block under `densor.strict(StrictMode.ERROR)` with `0` fallbacks and `0` leaked shards.
  3. Real HuggingFace diagnostics on a 2-worker RTX 5070 Ti CUDA cluster (`scripts/diagnose_qwen.py`, PyTorch `2.9.1+cu128`, `transformers 5.27.1`):
     - `Qwen/Qwen2.5-0.5B`: **965 / 965** prefill ops and **4,840 / 4,840** decode ops executed natively (**100.0% native**, **0 fallbacks**, `0` leaked shards) with 100% greedy token match against native `cuda:0`.
     - `Qwen/Qwen4-35B-A3B-FP8` (4-layer synthetic `Qwen4MoeForCausalLM` tiny config): `fp8_probe.densor_alloc_ok == true` and `tiny_config_probe.forward_ok == true` (**771 / 893 = 86.34%** native ops; remaining 122 non-fatal GatedDeltaNet/PLE/MoE fallback ops tracked in [#48](https://github.com/sofeikov/densor/issues/48)).
  4. Full GitHub Actions CI (`lint`, `linux-unit`, `linux-judge`, `macos-unit`, `macos-judge`) compiling `densor._C` on both Linux and macOS.
