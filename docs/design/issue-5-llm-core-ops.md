# Design Doc — Issue #5: Native Distributed LLM Core Ops & `densor.strict()` Fallback Guard

**Issue:** [sofeikov/densor#5](https://github.com/sofeikov/densor/issues/5)  
**Milestone:** v0.2 Unified Tiered Memory + Async Execution ("Never OOM")  
**Status:** Proposed / Implementing on `feat/llm-core-ops-strict`

---

## 1. Motivation

`densor` provides a unified virtual `torch.device("densor:0")` over heterogeneous GPU workers (e.g., CUDA + Apple MPS) via PyTorch's `PrivateUse1` dispatcher (`csrc/densor_backend.cpp`) and a Python shard runtime (`densor/runtime.py`). Currently, only elementwise ops, `mm`/`addmm`, `sum`/`mean`/`amax`/`amin`, and `threshold_backward` execute natively on worker shards, while every other ATen operator drops into `_cpu_fallback`:

1. **Silent controller OOM & network bottlenecks:** `_cpu_fallback` gathers every shard of every input tensor into controller CPU RAM, runs PyTorch CPU, and scatters the full output back over TCP. For a 32B-class Transformer, even a single missing forward/backward op or view-induced fallback breaks the "Never OOM" pooled-VRAM guarantee.
2. **Dispatcher decomposition & `Composite*` kernels:**
   - Ops like `aten::scaled_dot_product_attention` and `aten::rms_norm` are registered in PyTorch as `CompositeImplicitAutograd` math kernels. Left un-overridden, PyTorch decomposes them *before* `PrivateUse1` sees them into dozens of intermediate ops (`mean`, `rsqrt`, `bmm`, `_softmax`, `tril`, `where`, `isneginf`, `all`, `silu`, etc.) — many of which operate on non-contiguous transposed/sliced views.
   - Ops like `aten::native_layer_norm`, `aten::embedding`, `aten::_softmax`, `aten::_log_softmax`, `aten::bmm`, `aten::cat`, and `aten::nll_loss_forward` are `CompositeExplicitAutograd` / `CompositeExplicitAutogradNonFunctional`, while backward ops (`native_layer_norm_backward`, `embedding_dense_backward`, `_fused_adamw_`) dispatch straight to `PrivateUse1`.
   - PyTorch 2.8/2.9 structured kernels also route many ops (`mul`, `add`, `div`, `mm`, `bmm`, `silu`, `gelu`, `rsqrt`, `mean`, `lerp`, `addcmul`, `addcdiv`, `where`, `_softmax`, `_log_softmax`, `cat`, `nll_loss_*`) to `.out` / `.output` / `.grad_input` overloads.
3. **Silent regressions:** Without a strict guard, any unexpected overload, unsupported view stride, or autograd kernel quietly executes on controller CPU.

To preserve the cached C++ extension (`densor._C*.so`) across all CI runners, **no edits are made to `csrc/densor_backend.cpp` or `setup.py`**. All `CompositeImplicitAutograd` / `CompositeExplicitAutograd` overrides are registered purely in Python via `torch.library.Library("aten", "IMPL")` (`densor/llm_ops.py`).

---

## 2. `densor.strict()` Fallback Guard API

`densor` exposes a runtime fallback policy controller and context manager:

```python
densor.strict(mode: str = "error") -> _StrictModeGuard
densor.get_strict_mode() -> str
densor.StrictFallbackError  # subclass of RuntimeError
```

- **Supported modes:**
  - `"off"` (default, or `DENSOR_STRICT=off`): allow `_cpu_fallback` transparently.
  - `"warn"` (`DENSOR_STRICT=warn`): emit a structured warning via `densor.logging_utils` logging the exact `op_name.overload` and input tensor shapes/devices before falling back.
  - `"error"` (`DENSOR_STRICT=error`): raise `StrictFallbackError` immediately *before* `_cpu_fallback` gathers any shards to controller CPU RAM.
- **Usage as setter or context manager:**
  - `densor.strict("error")` sets the active mode globally and returns a guard object.
  - `with densor.strict():` (defaults to `"error"`) or `with densor.strict("warn"):` enters the requested mode and restores the previous mode on `__exit__` (including nested scopes).
  - Invalid mode strings raise `ValueError`.
- **`StrictFallbackError` attributes:** `.op_name`, `.overload_name`, `.full_op` (`f"{op_name}.{overload_name or 'default'}"`), and `.input_shapes`.
- **Telemetry integrity:** In `DensorRuntime.on_fallback`, when `_dispatch_native` returns `(False, None)` and `strict_mode == "error"`, `StrictFallbackError` is raised before `_cpu_fallback`, while the `finally:` block still records the failed op in the runtime ring buffer.

---

## 3. Shard-Preserving View Resolution (`_resolve_shard_views`)

Transformer blocks constantly create views (`qkv.view(B, S, 3, H, Dh).unbind(2)` followed by `.transpose(1, 2)`, `W.t()`, `(B, S, D) <-> (B*S, D)`). Previously, `_is_base_view` rejected every view, forcing `_cpu_fallback`.

`_resolve_shard_views(t: torch.Tensor) -> list[dict[str, Any]] | None` maps a logical `densor` tensor or view onto per-worker shard view descriptors (`{"shard": ShardSpec, "view": dict | None}`) without moving data when all referenced elements stay local to each shard:

1. **Base view fast path:** `t.shape == entry.base_shape`, `storage_offset == 0`, contiguous, matching dtype → `view = None`.
2. **Single-shard arbitrary view:** When `len(entry.shards) == 1` and dtype matches, any valid strided/reshaped view (`shape`, `stride`, `offset`) executes locally on the single owning worker.
3. **Multi-shard contiguous reshape:** When `storage_offset == 0`, `t.is_contiguous()`, `t.numel() == base_numel`, and every shard's element count is divisible by `new_row_elems = prod(t.shape[1:])` (e.g., `(B, S, D) <-> (B*S, D)` or `(B, S, 3*D)`), each shard receives a contiguous local view `[local_rows, *t.shape[1:]]` with `stride = None`.
4. **Multi-shard strided shard-local view:** When `t.ndim >= 1` and dtype matches, let `base_row = prod(entry.base_shape[1:])` (or `1` if 1D), `s0 = t.stride(0)`. If `s0 > 0` and `s0 % base_row == 0`:
   - `row_step = s0 // base_row`.
   - Compute the global row range `[first_base_row, last_base_row]` touched by `t[0, ...]` and verify every shard boundary aligns on `row_step` (`sh.start % row_step == 0` or shard covers aligned slices) and all tail offsets `(storage_offset + sum(i_k * s_k))` fall strictly within `[sh.start * base_row, sh.end * base_row)` for each shard's local slice of `dim=0`.
   - Specifically, for `qkv = self.qkv(h)` of base shape `(B * S, 3 * D)`, `qkv.view(B, S, 3, H, Dh)` has `s0 = S * 3 * D = S * base_row` (`row_step = S`). After `.unbind(2)` and `.transpose(1, 2)` → `(B, H, S, Dh)`, `s0` remains `S * base_row` and all head/sequence offsets stay inside the shard's `S` rows (`[0, S * 3 * D)`), so **Q, K, V stay 100% shard-local across workers with zero RPC data movement**.
5. **2D transposed view detection (`_resolve_transposed_2d_shard_views`):** For `A^T @ B` in `nn.Linear` backward (`dW = grad_out.t() @ x`), if `t.ndim == 2` and `t.transpose(0, 1)` resolves via `_resolve_shard_views`, `MM_PARTIAL` computes each worker's local `A_w^T @ B_w` and sums the `[out_features, in_features]` partials on the controller (or reduces across workers).

---

## 4. Distributed Execution Strategies by Op Group

| Op Group | Strategy | Cross-Node Comm |
|---|---|---|
| **Views & shape ops** (`view`, `reshape`, `slice`, `select`, `unbind`, `transpose`, `permute`) | Metadata-only on controller + `_resolve_shard_views` in downstream ops; `.contiguous()` / `_to_copy` uses `COPY_VIEW` when shard-local or native scatter/gather only for cross-shard transposes. | **0 B** when shard-local |
| **`aten::cat` / `cat.out`** | `dim != 0` with matching shard splits → worker-local `CAT`. `dim == 0` → shard-preserving native concat across workers. | **0 B** for `dim != 0` |
| **`aten::index_select` / `aten::embedding` (+ `embedding_dense_backward`)** | `dim != 0` or single-shard → local `INDEX_SELECT`. Sharded vocab (`dim == 0` across multiple workers) → `INDEX_SELECT` (`vocab_partial`) masks indices to `[row_start, row_end)` per worker and sums partials; `EMBEDDING_BWD` dispatches masked `embedding_dense_backward` per vocab shard directly onto worker shards. | Indices + partial `[N, D]` only (never `[V, D]` weight table) |
| **`aten::native_layer_norm` (+ backward)** | When `normalized_shape` covers trailing non-sharded dims (or single shard), workers run `LAYER_NORM_FWD` (`out`, `mean`, `rstd` stored as sharded outputs) and `LAYER_NORM_BWD` (`grad_in` stored sharded, small `[D]` `grad_weight`/`grad_bias` partials summed). | **0 B** for activations; small `[D]` partials for affine params |
| **`aten::rms_norm` (+ backward)** | Registered on both `AutogradPrivateUse1` and `PrivateUse1` via `_DensorRMSNormFn`. Workers run `RMS_NORM_FWD` and analytical float32 `RMS_NORM_BWD`, storing `out`, `rstd`, and `grad_in` sharded on workers and summing `[D]` `grad_weight` partials. | **0 B** for activations; small `[D]` partials for weight |
| **`aten::_softmax` / `aten::_log_softmax` (+ backward)** | Non-sharded `dim != 0` (or single shard) → worker-local `SOFTMAX` / `SOFTMAX_BWD` with **0 B** comm. Multi-shard `dim == 0` → distributed 2-pass log-sum-exp reduction (`REDUCE` amax/sum + shard broadcast). | **0 B** for `dim != 0` |
| **`aten::scaled_dot_product_attention` (+ backward)** | Registered on both `AutogradPrivateUse1` and `PrivateUse1` via `_DensorSDPAFn`. Both 4D batch-sharded `[B, H, S, Dh]` and 3D head-sharded `[H, S, Dh]` have matching `dim=0` shard splits → `SDPA_FWD` and analytical `torch.no_grad()` `SDPA_BWD` run completely on workers (including `is_causal`, `attn_mask`, `scale`, `enable_gqa`, and seeded dropout) without re-entering PyTorch's autograd engine. Single-batch `[1, H, S, Dh]` aligns natively onto worker shards. | **0 B** |
| **`aten::bmm` / `bmm.out`** | Matching `dim=0` shards → worker-local `BMM`; mismatched/expanded operands (e.g. scalar-expanded backward grads) slice natively per worker. | **0 B** when aligned |
| **`aten::nll_loss_forward` / `nll_loss2d_forward` (+ backward)** | Workers compute local shard losses & `total_weight`; controller combines scalar totals (`sum`/`mean`) or keeps `reduction="none"` sharded, then `NLL_LOSS_BWD` computes `grad_input` sharded using global `total_weight`. | Scalar totals only |
| **Elementwise / ternary / reduction helpers** | Extend `UNARY` (`rsqrt`, `isneginf`, `tril`, `triu`, `silu_`), `BINARY` (`silu_backward`, `gelu_backward`, `sigmoid_backward`, `tanh_backward`, `lerp.Scalar`, CPU scalar & small broadcast tensors, `swap_operands`), `TERNARY` (`addcmul`, `addcdiv`, `where`), and `REDUCE_TO_SHARD` (non-dim-0 `sum`, `mean`, `amax`, `amin`, `all` staying sharded on workers). For a matrix with split rows, `tril` and `triu` add the first row of the shard to the diagonal. *Example:* `triu(x, 1)` on a shard that starts at row 4 uses diagonal 5. | **0 B** for shard-aligned / non-dim-0 ops |
| **`aten::_fused_adamw_` (`.default`, `.tensor_lr`)** | Groups all `(param, grad, exp_avg, exp_avg_sq, max_exp_avg_sq, state_step)` shards by worker and dispatches **one `FUSED_ADAMW` RPC per worker** (grouped internally on the worker by `p.device` for MPS `float64`-on-CPU compatibility). Standard `foreach` / scalar `AdamW` also run natively via `lerp_`, `addcmul_`, `addcdiv_`, `mul`, `div`, `add`, `sqrt`. | Scalar `step` / `lr` only |

---

## 5. Worker RPC Commands Summary

| Command | Purpose |
|---|---|
| `COPY_VIEW` | Materialize a shard-local view (with optional cast) into a contiguous shard. |
| `TERNARY` | Shard-local `addcmul`, `addcdiv`, `where` (supporting broadcast/scalar operands). |
| `REDUCE_TO_SHARD` | Non-dim-0 reduction (`sum`, `mean`, `amax`, `amin`, `all`) storing result on worker. |
| `CAT` | Worker-local concatenation along `dim != 0` across matching shards. |
| `INDEX_SELECT` | Local `index_select` or sharded `vocab_partial` lookup over `[row_start, row_end)`. |
| `EMBEDDING_BWD` | Masked `embedding_dense_backward` restricted to shard `[row_start, row_end)`. |
| `LAYER_NORM_FWD` / `LAYER_NORM_BWD` | Distributed `native_layer_norm` forward (3 sharded outputs) and backward. |
| `RMS_NORM_FWD` / `RMS_NORM_BWD` | Distributed `rms_norm` forward and float32 analytical backward. |
| `SOFTMAX` / `SOFTMAX_BWD` | Worker-local `_softmax` / `_log_softmax` and `_softmax_backward_data` / `_log_softmax_backward_data`. |
| `SDPA_FWD` / `SDPA_BWD` | Distributed `scaled_dot_product_attention` forward and analytical `torch.no_grad()` backward. |
| `BMM` | Worker-local batched matrix multiply. |
| `MM_PARTIAL` | Worker-local partial `A^T @ B` (or `A @ B`) for weight gradients. |
| `NLL_LOSS_FWD` / `NLL_LOSS_BWD` | Distributed 1D/2D negative log likelihood forward and backward. |
| `FUSED_ADAMW` | Batched per-worker `aten::_fused_adamw_` across all parameter shards. |

---

### Attention with many keys on MPS

PyTorch uses another MPS kernel for `scaled_dot_product_attention` when there are at most 8 queries and at least 1024 keys. In PyTorch 2.8 this kernel can return NaN or wrong values for `bfloat16` and `float16`. The error comes and goes, probably because the kernel reads memory that it did not write. This is the decode step of a language model with a long sequence, so each token after a prompt of 1024 tokens could be wrong.

*Example:* `Qwen/Qwen2.5-7B` with its first 9 layers on a Mac continued a prompt of 2,000 tokens with `!!!!`.

An MPS worker calculates this case with matrix products (`attention_with_matmul`). The scores have 32 bits: with scores of 16 bits, the error of the result was 2 to 7 times larger. For 16-bit types without a mask and at most 8,192 keys, a Metal kernel of densor now replaces these products, because MPS compiles them again for each new number of keys ([Faster Layers on a Mac Worker](mac-layer-speed.md)). All other shapes keep the kernel of PyTorch.

### Dropout of attention weights

The controller sends one seed with `SDPA_FWD` and with the related `SDPA_BWD`. Both steps call `_dropout_mask` with this seed, so they drop the same weights. *Example:* if the forward step drops the weight of key 3 for query 0, then key 3 gets no gradient from query 0.

The kernels of PyTorch do not tell which weights they drop, and their random numbers differ from `torch.rand` with the same seed. So an attention step with dropout and a seed does not use these kernels. It calculates the weights, the mask, and the product with separate operations. An earlier version used the kernel for the forward step only. The backward step then had another mask, and the gradients of the queries, keys, and values were wrong.

The random numbers always come from the device of the worker, also when a step runs on the CPU because the GPU memory is full. Each type of device has other numbers for one seed.

## 6. Verification & Acceptance Criteria

- **Unit & integration tests (`tests/test_llm_ops_and_strict.py`):**
  - `densor.strict("off" | "warn" | "error")` + context manager nesting + `StrictFallbackError` verification.
  - Per-op forward + backward numerical equivalence (`torch.allclose`) vs CPU PyTorch on 2-worker clusters under `densor.strict("error")` for all ops listed in Scope.
  - Spy-worker RPC assertions confirming **zero `GET` RPCs** during 4D batch-sharded and 3D head-sharded SDPA forward + backward.
  - **End-to-end Transformer block:** Multi-layer Transformer (`Embedding -> 2x (RMSNorm -> QKV Linear -> SDPA -> Proj -> SwiGLU MLP) -> Final RMSNorm -> LM Head -> CrossEntropy -> backward -> AdamW`) passes forward + backward + optimizer step under `with densor.strict("error"):` with `prof.result.fallback_ops == 0` and full `torch.allclose` parity against CPU.
- **Static & CI checks:** `ruff check`, `ty check`, `linux-unit`, `linux-judge`, `macos-unit`, and `macos-judge` green.
