# Design Doc 0004: Placement Algebra & VRAM-Proportional Sharding

- **Issue:** [sofeikov/densor#4](https://github.com/sofeikov/densor/issues/4)
- **Parent Milestone:** [sofeikov/densor#1](https://github.com/sofeikov/densor/issues/1) (`[Milestone v0.2] Unified Tiered Memory + Async Execution ("Never OOM")`)
- **Status:** Draft — Design Review
- **Target Branch:** `feat/placement-algebra`

---

## 1. Readiness & Context

### 1.1 Are We Ready to Start?
**Yes.** All prerequisite infrastructure for issue `#4` is already present on `main`:

1. **Worker Memory Capacity Telemetry (`densor/worker.py`)**: `DensorWorker._info()` already reports per-worker `total_vram`, `used_vram`, `tier0_total`, `tier0_used`, `tier1_total`, `tier1_used`, `vram_budget`, and `ram_budget`.
2. **Tier-0 ↔ Tier-1 LRU Offload (`densor/worker.py`)**: `_ensure_in_tier0_locked()`, `_evict_for_budget_locked()`, and `_store_shard_locked()` already page shards between GPU VRAM and pinned host RAM on demand.
3. **Async Pipelined Dispatch (`densor/client.py`, `densor/runtime.py`)**: `_dispatch_rpc(..., fire_and_forget=...)` and `ClusterClient.enqueue_rpc` / `call_rpc` already support asynchronous pipelining and parallel multi-worker fan-out.
4. **Zero C++ Extension Changes Required (`csrc/densor_backend.cpp`)**: All storage placement metadata resides in Python `StorageEntry` records (`densor/runtime.py`). PyTorch C++ `PrivateUse1` hooks (`densor_as_strided`, `densor_view`, `densor_alias`) already construct zero-copy view tensors sharing the underlying `storage_id` — including `weight.t()` in `torch.nn.Linear` / `torch.mm`. Preserving `csrc/densor_backend.cpp` also keeps the CI `densor._C` build cache warm.
5. **Verification & Observability Stack**: `densor.judge`, `densor.profile()`, corner-only `print()`, session-lease GC, `densor-smi`, and the embedded debug dashboard are all merged on `main`.

### 1.2 Problems with the Current Implementation
Today, `DensorRuntime` (`densor/runtime.py`) has two structural bottlenecks:

1. **Hardcoded 50/50 Dimension-0 Splits**:
   `DensorRuntime._plan_shards(shape)` divides `shape[0]` equally across all workers (`base = total // n_workers`). On heterogeneous clusters (e.g., 16 GiB RTX 5070 Ti + 25.5 GiB Apple M1 Pro, or 64 GiB host DDR5 Tier-1 + 25.5 GiB MPS), equal splitting leaves capacity stranded on larger workers and hits `2 * min_worker_capacity` OOM/eviction cliffs prematurely.
2. **Full RHS Matrix Gather on Every `mm` / `addmm`**:
   `DensorRuntime._handle_mm(a, b, ...)` assumes `a` is `Shard(dim=0)` and unconditionally calls `self._gather_cpu_tensor(b)` (and `bias`), serializing the entire `B` matrix to controller CPU and transmitting `B` to every worker on every matmul. This defeats tensor parallelism, saturates controller CPU RAM and network bandwidth, and blocks native Megatron-style `Linear_col -> GELU/SiLU -> Linear_row` execution.

### 1.3 Goals & Non-Goals
**Goals:**
- Introduce a first-class placement algebra (`Shard`, `Replicate`, `Partial`, `Single`) stored on `StorageEntry` and resolved through zero-copy view transforms (including 2-D transposes).
- Replace hardcoded equal splits in `_plan_shards` with capacity-weighted splits proportional to worker memory budgets (with deterministic alignment across operands).
- Implement placement propagation rules across `mm`/`addmm`, unary, binary, reductions, and initializers so Megatron-style Column-Parallel → Activation → Row-Parallel MLPs execute with zero weight gathering to controller CPU and only one deferred reduction at the block boundary.
- Expose clean public Python APIs (`densor.Shard`, `densor.Replicate`, `densor.Partial`, `densor.redistribute`, `densor.placement_of`, `densor.shard_linear`, `densor.parallelize_mlp`, `densor.default_placement`, `densor.refresh_capacity`).

**Non-Goals (Deferred to Follow-Up Issues):**
- Direct worker-to-worker P2P transport / NCCL / Gloo ring collectives ([sofeikov/densor#10](https://github.com/sofeikov/densor/issues/10)) — v0.2 routes collectives through a clean internal collectives boundary over the existing hub-and-spoke TCP RPC layer.
- Full Transformer op suite (`embedding`, `rms_norm`, `sdpa`, `softmax`, `adamw`) and `densor.strict()` ([sofeikov/densor#5](https://github.com/sofeikov/densor/issues/5)).
- C++ extension changes in `csrc/densor_backend.cpp`.

---

## 2. Placement Algebra Data Model (`densor/placement.py`)

We introduce a dedicated module `densor/placement.py` defining immutable, hashable placement descriptors and pure geometry helpers.

### 2.1 Placement Types

```python
@dataclass(frozen=True)
class Shard:
    """Tensor partitioned across workers along ``dim`` with explicit or planned splits."""
    dim: int = 0
    splits: tuple[tuple[int, int], ...] | None = None
    weights: tuple[float, ...] | None = None
    worker_indices: tuple[int, ...] | None = None

@dataclass(frozen=True)
class Replicate:
    """Identical full tensor copy held on every participating worker."""
    worker_indices: tuple[int, ...] | None = None

@dataclass(frozen=True)
class Partial:
    """Unreduced per-worker contributions whose logical value is their reduction."""
    reduce_op: Literal["sum", "max", "min"] = "sum"
    worker_indices: tuple[int, ...] | None = None

@dataclass(frozen=True)
class Single:
    """Tensor stored unsharded on a single worker (e.g., scalars or tiny dims)."""
    worker_idx: int = 0

Placement = Shard | Replicate | Partial | Single
```

**Design Rationale:**
- **Dual role of `Shard`**: Users and APIs can express *intent* without knowing cluster worker count or tensor size (`Shard(dim=1)` or `Shard(dim=0, weights=(0.4, 0.6))`), while `StorageEntry.placement` holds the *resolved* placement (`Shard(dim=1, splits=((0, 128), (128, 320)), worker_indices=(0, 1))`).
- **Backwards-compatible `label()` method**: Every placement implements `label() -> str`:
  - `Shard(dim=0, ...)` -> `"Shard(dim=0)"`
  - `Shard(dim=k, ...)` -> `f"Shard(dim={k})"`
  - `Replicate(...)` -> `"Replicate()"`
  - `Partial(reduce_op="sum", ...)` -> `"Partial(sum)"`
  - `Single(...)` -> `"Single"`
  This keeps existing dashboard API schemas (`StorageShardEntry.placement: str`), `tests/test_dashboard.py` assertions (`"Shard(dim=0)"`), and frontend UI components (`ShardsTable.tsx`) working without schema regeneration.

### 2.2 `ShardSpec` and `StorageEntry` Updates (`densor/runtime.py`)

```python
@dataclass
class ShardSpec:
    worker_idx: int
    shard_id: int
    start: int
    end: int
    tier: str = "tier0"
    dim: int = 0

@dataclass
class StorageEntry:
    storage_id: int
    base_shape: tuple[int, ...]
    dtype_name: str
    shards: list[ShardSpec]
    nbytes: int
    placement: Placement = Single(0)
    session_id: str = ""
    created_at: float = 0.0
```

- For `Shard(dim, splits)`: `len(shards) <= len(workers)` (zero-length slices are omitted so workers never allocate empty/stale shards); each `ShardSpec` records `dim`, `start`, `end`.
- For `Replicate` and `Partial`: every participating worker holds a shard with `start=0, end=base_shape[0] if base_shape else 0, dim=0`, and local shape equal to `base_shape`.
- For `Single(worker_idx)`: one `ShardSpec` on `worker_idx` with local shape `base_shape`.
- `_shard_shape(base_shape, placement, shard)`:
  - If `isinstance(placement, Shard)` and `len(base_shape) > 0`: replace `base_shape[placement.dim]` with `shard.end - shard.start`.
  - Otherwise (`Replicate`, `Partial`, `Single`): return `base_shape`.

### 2.3 Zero-Copy View & Transpose Resolution

`torch.nn.Linear.forward` computes `F.linear(x, weight, bias)`, which dispatches `aten::t` (a `view`/`as_strided` transpose in C++) followed by `aten::addmm(bias, x, weight_t)`. Because `weight.t()` shares `weight`'s `storage_id` without copying data, `DensorRuntime` must interpret the view's *logical placement* rather than rejecting non-contiguous views to `_cpu_fallback`.

We introduce `_resolve_logical_view(t: torch.Tensor, entry: StorageEntry) -> LogicalView | None`:

```python
@dataclass(frozen=True)
class LogicalView:
    entry: StorageEntry
    placement: Placement
    transposed_2d: bool
```

1. **Contiguous Base View**: `tuple(t.shape) == entry.base_shape`, `storage_offset == 0`, `t.is_contiguous()`, matching dtype -> `LogicalView(entry, entry.placement, transposed_2d=False)`.
2. **2-D Transpose View**: `t.ndim == 2`, `len(entry.base_shape) == 2`, `tuple(t.shape) == (entry.base_shape[1], entry.base_shape[0])`, `tuple(t.stride()) == (1, entry.base_shape[1])`, `storage_offset == 0`, matching dtype:
   - If `entry.placement` is `Shard(dim=0, splits=S, ...)`: logical placement becomes `Shard(dim=1, splits=S, ...)`.
   - If `entry.placement` is `Shard(dim=1, splits=S, ...)`: logical placement becomes `Shard(dim=0, splits=S, ...)`.
   - If `entry.placement` is `Replicate`, `Partial`, or `Single`: logical placement is unchanged.
   - `transposed_2d=True` instructs the worker `MM` handler to apply `.t()` locally on the cached shard before matrix multiplication — **zero extra memory, zero copy RPC, zero weight gather**.
3. Any other strided/offset view returns `None` and cleanly routes through `_cpu_fallback` (with materialized `entry` if `Partial`).

---

## 3. Capacity-Weighted Sharding (`_plan_shards`)

### 3.1 Worker Capacity Discovery & Budget Modes
When `DensorRuntime._plan_shards` needs worker weights for the first time on a connected `ClusterClient`, it fetches `cluster.info()` lazily (once per connection, cached in `self._worker_capacities`, invalidated on `connect()`, and refreshable via `densor.refresh_capacity()`).

Two budget modes control how each worker's capacity is computed (`DENSOR_SHARD_BUDGET_MODE`):

| Mode | Formula per Worker `w` | Fallback | Use Case |
|---|---|---|---|
| `"unified"` *(default)* | `tier0_total + tier1_total` (using `vram_budget` if set, else `total_vram`) | `total_vram` | Pools GPU VRAM + pinned DDR5 Tier-1 RAM (e.g., RTX 5070 Ti 16 GiB + 48 GiB DDR5 = 64 GiB vs M1 Pro 25.5 GiB). |
| `"vram"` | `tier0_total` (`vram_budget` if set, else `total_vram`) | `total_vram` | Pure Tier-0 GPU VRAM proportional sharding (`~38.6% / ~61.4%` for 16 GiB vs 25.5 GiB). |

### 3.2 Weight Policy & Deterministic Operand Alignment
Why `"total"` capacity is the default weight policy (`DENSOR_SHARD_POLICY="total"`):
- Native elementwise binary ops (`A + B`) and matmuls (`A @ B`) require matching `splits` across operands to avoid cross-worker resharding.
- Using **total budget** (`"total"`) ensures every tensor of shape `(M, ...)` allocated on the cluster automatically receives the exact same `(start, end)` split boundaries, guaranteeing zero-communication elementwise ops out of the box.
- Optional policies:
  - `DENSOR_SHARD_POLICY="free"`: weights proportional to `max(0, total_budget - tier0_used - tier1_used)` (useful for dynamic unbalanced allocation; mismatches are handled automatically by redistribution).
  - Explicit weights via `DENSOR_WORKER_WEIGHTS="0.4,0.6"`, `densor.connect(endpoints, weights=...)`, or per-tensor `Shard(dim=0, weights=(0.4, 0.6))`.

### 3.3 Exact Largest-Remainder (Hamilton) Integer Split Algorithm
Given dimension length `total_len`, positive normalized weights `w[0..n-1]`, and optional alignment granularity `align >= 1` (default `1`):

1. Work in units of blocks: `blocks = total_len // align` (if `align > 1` and `total_len >= align`, distribute remainder elements to the highest-weight non-empty worker or fall back to `align=1` when `total_len < n_workers`).
2. Compute exact quotas `q_i = (w_i / sum(w)) * total_len`.
3. Assign integer floors `len_i = floor(q_i)` and remainders `rem_i = q_i - len_i`.
4. Distribute remaining `R = total_len - sum(len_i)` units (+1 each) to the `R` workers with largest `(rem_i, w_i, -i)` tie-broken deterministically.
5. Skip any worker with `len_i == 0` when building `ShardSpec` and `splits` so tiny tensors (`shape[dim] < n_workers`) never allocate zero-row shards.

### 3.4 Worked Capacity Examples

| Cluster Configuration | Mode | Worker Weights | `N = 1000` Splits |
|---|---|---|---|
| RTX 5070 Ti (16 GiB) + M1 Pro (25.5 GiB) | `"vram"` | `0.3855 / 0.6145` | `[0:386), [386:1000)` |
| RTX 5070 Ti (16 GiB + 48 GiB DDR5) + M1 Pro (25.5 GiB) | `"unified"` | `0.7151 / 0.2849` | `[0:715), [715:1000)` |
| Symmetric 2x CPU/GPU workers | either | `0.5000 / 0.5000` | `[0:500), [500:1000)` |
| Asymmetric test workers (`vram_budget`: 2 MiB + 6 MiB) | `"vram"` | `0.2500 / 0.7500` | 5 MiB tensor -> `1.25 MiB` + `3.75 MiB` (fits Tier-0 with **0 evictions**, despite `5 MiB > 2 * 2 MiB`) |

### 3.5 Default Placement Heuristic
For `on_alloc` / `_wrap_cpu_tensor` when no `default_placement` override is active:
- `len(shape) >= 1 and shape[0] >= 1 and n_workers > 1`:
  - If `shape[0] >= n_workers` (or total tensor bytes `>= DENSOR_SHARD_MIN_BYTES` and `shape[0] > 1`): plan `Shard(dim=0, splits=capacity_weighted_splits)`.
  - Otherwise (`ndim == 0` or `shape[0] == 1` or `n_workers == 1`): `Single(worker_idx=0)` (preserving current small/scalar tensor behavior without breaking existing tests).
- Explicit `with densor.default_placement(Replicate()):` or `Shard(dim=1)` context manager overrides default planning for model construction (`nn.Linear`, biases, norms, etc.).

---

## 4. Placement Propagation Algebra

All native ATen operators inspect the logical placements of their inputs and either execute locally with zero cross-worker communication, materialize `Partial` / redistribute when strictly required, or delegate to `_cpu_fallback`.

### 4.1 Matrix Multiplication (`aten::mm` and `aten::addmm`)

Let `A` have shape `(M, K)` and `B` have shape `(K, N)`. Matching splits along a contracted or output dimension `S` means identical `(worker_idx, start, end)` intervals across operands.

| Case | `A` Placement | `B` Placement | Output Placement | Worker Execution & Communication |
|---|---|---|---|---|
| **1** | `Shard(0, S)` | `Replicate()` | `Shard(0, S)` | **0 comm**: worker `i` runs `A_i @ B_i` using local `b_id` (`B` stays on workers, **never gathered**). |
| **2** | `Replicate()` | `Shard(1, S)` | `Shard(1, S)` | **0 comm (Megatron Col-Parallel)**: worker `i` runs `A_i @ B_i`. |
| **3** | `Shard(1, S)` | `Shard(0, S)` *(matching `S`)* | `Partial("sum")` | **0 comm (Megatron Row-Parallel)**: worker `i` runs `A_i @ B_i`; reduction deferred. |
| **4** | `Replicate()` | `Replicate()` | `Replicate()` | **0 comm**: each worker computes `A_i @ B_i`. |
| **5** | `Partial("sum")` | `Replicate()` | `Partial("sum")` | **0 comm (linearity)**: `(sum_i A_i) @ B = sum_i (A_i @ B)`. |
| **6** | `Replicate()` | `Partial("sum")` | `Partial("sum")` | **0 comm (linearity)**: `A @ (sum_i B_i) = sum_i (A @ B_i)`. |
| **7** | `Shard(0, S)` | `Single` / unsharded `B` | `Shard(0, S)` | Legacy path: if `B` is CPU or non-replicated small tensor, transmit `B` (or replicate `B` once). |
| **8** | `Shard(1, S1)` | `Shard(0, S2)` *(mismatched splits)* | `Partial("sum")` | Redistribute smaller operand (`min(bytes(A), bytes(B))`) to match splits, then Case 3. |
| **9** | `Shard(0, S)` | `Shard(0\|1, ...)` *(non-contracting)* | `Shard(0, S)` | Replicate `B` if `bytes(B) <= bytes(A)` (Case 1); else reduce/gather. |
| **10** | `Partial` | `Shard(...)` / `Partial` | Respective | Materialize `Partial -> Replicate` on the smaller/partial operand, then apply Cases 1–4. |

**`aten::addmm(bias, a, b, beta, alpha)` Bias Rules:**
- Output `Shard(0, S)`:
  - If `bias` is `Replicate()` or `1-D (N,)` / `(1, N)`: each worker adds `beta * bias` locally.
  - If `bias` is `Shard(0, S)` matching `(M, N)`: each worker adds its local `bias_i`.
- Output `Shard(1, S)` *(Column-Parallel)*:
  - If `bias` is `Shard(0, S)` (1-D bias `(N,)`): each worker adds its local `bias_i` (`len = end - start`).
  - If `bias` is `Replicate()` (1-D `(N,)` or `(1, N)`): worker `i` narrows `bias` locally via `bias[..., start:end]` (`bias_slice=(start, end)`) — **0 comm**.
- Output `Partial("sum")` *(Row-Parallel)*:
  - Bias must be added **exactly once** across the sum! Worker 0 executes `torch.addmm(bias, A_0, B_0, beta=beta, alpha=alpha)` while workers `1..W-1` execute `torch.mm(A_i, B_i) * alpha` (if `alpha != 1`), preserving exact mathematical equivalence to `(sum_i A_i @ B_i) * alpha + beta * bias` with **0 comm**.
- Output `Replicate()`: every worker runs `torch.addmm(bias, A_i, B_i, beta=beta, alpha=alpha)`.

### 4.2 Elementwise Unary & Scalar Ops
- `Shard(dim, S)` (any `dim`): preserved as `Shard(dim, S)` locally on every worker (**0 comm**).
- `Replicate()`: preserved as `Replicate()` locally on every worker (**0 comm**).
- `Single(w)`: preserved as `Single(w)`.
- `Partial("sum")`:
  - **Linear ops** (`neg`, `mul_scalar`, `div_scalar`): applied to every worker's shard, output stays `Partial("sum")` (**0 comm**).
  - **Affine scalar ops** (`add_scalar`, `sub_scalar`): applied to worker 0's shard only (other workers clone/pass through), output stays `Partial("sum")` (**0 comm**).
  - **Non-linear ops** (`relu`, `gelu`, `silu`, `exp`, `log`, `tanh`, `sigmoid`, `sqrt`, `abs`, `pow_scalar`, `clamp`, `cast`): materialize `Partial("sum") -> Replicate()` first (note: `cast` from low precision could lose accuracy if done before summing, so materializing first guarantees numerical exactness).

### 4.3 Elementwise Binary Ops (`add`, `sub`, `mul`, `div`, `threshold_backward`)
Let `A` and `B` have compatible broadcast shapes:
1. **Matching `Shard(dim, S)` + `Shard(dim, S)`**: local per-worker execution -> `Shard(dim, S)` (**0 comm**).
2. **`Replicate()` + `Replicate()`**: local per-worker execution -> `Replicate()` (**0 comm**).
3. **`Shard(dim, S)` + `Replicate()`** (or vice-versa):
   - If `B` is broadcastable along `dim` (e.g., `B.ndim <= dim` or `B.shape[dim] == 1`): worker `i` executes directly against local `b_id` (**0 comm**).
   - If `B.shape[dim] == A.shape[dim]`: worker `i` narrows `b_id` locally using `b_slice=(dim, start, end)` inside `BINARY` (**0 comm** — critical for `gelu_backward` / `silu_backward` or bias adds on column-sharded activations!).
4. **`Partial("sum")` + `Partial("sum")` (`add` / `sub`)**: local per-worker execution -> `Partial("sum")` (**0 comm**).
5. **`Partial("sum")` + `Replicate()` (`add` / `sub`)**: worker 0 adds/subtracts `B_0`, workers `1..W-1` pass through `A_i` (or negate `B_i` if `B - Partial`), output stays `Partial("sum")` (**0 comm** — supports Transformer residual connections without premature all-reduce!).
6. **`Partial("sum")` * `Replicate()` / scalar**: distributive! Each worker multiplies locally -> `Partial("sum")` (**0 comm**).
7. **0-D scalar densor tensor**: existing scalar broadcast works with `Shard` and `Replicate`; for `Partial`, materialize `Partial` unless `mul`/`div` by scalar.
8. **Mismatched `Shard` placements** (e.g., `Shard(0)` + `Shard(1)`): redistribute the smaller tensor to match the larger tensor's placement (or `Replicate`), then execute locally.

### 4.4 Reductions (`sum`, `mean`, `amax`, `amin`)
- **`Replicate()`**: each worker executes `REDUCE(out_id=...)` locally and stores the result -> `Replicate()` (**0 comm**).
- **`Shard(dim=d, S)` when `d` is NOT in `norm_dims`** (and `norm_dims is not None`):
  - Workers run `REDUCE(out_id=...)` locally without sending payloads back to controller (**0 comm**).
  - New sharded dim is `d_out = d if keepdim else d - sum(1 for r in norm_dims if r < d)`.
  - Output placement is `Shard(dim=d_out, splits=S)`!
- **`Shard(dim=d, S)` when `d` IS in `norm_dims`** (or `norm_dims is None`):
  - For `sum` / `amax` / `amin`: workers reduce locally along `norm_dims` with `REDUCE(out_id=...)` -> output is `Partial(reduce_op)` (or gathered if `norm_dims is None` scalar).
  - For `mean`: workers reduce `sum`, controller divides by reduced element count (or divides `Partial("sum")` by `N` via `div_scalar`!).
- **`Partial("sum")`**: if `op == "sum"` (sum commutes with sum!), workers reduce locally -> `Partial("sum")` (**0 comm**); otherwise materialize `Partial -> Replicate` first.

### 4.5 In-Place Initializers (`zero_`, `fill_`, `normal_`, `uniform_`)
- `zero_` and `fill_`: deterministic per-element, safe to run locally on `Shard`, `Replicate`, `Single`, and `Partial` (`zero_` only; `fill_(v)` sets worker 0 to `v` and others to `0` if `Partial`, or resets placement to `Replicate`).
- **Stochastic initializers (`normal_`, `uniform_`)**:
  - `Shard` / `Single`: independent RNG per worker shard is valid.
  - **`Replicate()`**: running `normal_()` independently on CUDA and MPS workers produces **different random numbers**, silently breaking the `Replicate` invariant! Therefore, for `Replicate`, worker 0 generates the tensor (or controller generates/broadcasts via `PUT` or worker 0 `GET` -> `PUT` to workers `1..W-1`) so all replicas are bit-identical.

### 4.6 Gather, Scatter, `_cpu_fallback`, and Corner Formatting
- **`_gather_base_cpu(entry)`**:
  - `Shard(dim, splits)`: `GET` all shards, `torch.cat(parts, dim=dim)`.
  - `Replicate`: `GET` from **only one worker** (preferring Tier-0 or lowest-index worker, `worker_idx = 0`) — saves `(W - 1)x` wire traffic!
  - `Partial(reduce_op)`: `GET` all shards, reduce (`sum`, `amax`, or `amin`) across workers in float/native dtype.
  - `Single`: `GET` single shard.
- **`_scatter_base_cpu(entry, cpu_tensor)`**:
  - `Shard(dim, splits)`: slice `cpu_tensor.narrow(dim, sh.start, sh.end - sh.start)` per shard and `PUT`.
  - `Replicate`: `PUT` full `cpu_tensor` to every participating worker.
  - `Partial("sum")`: `PUT` full `cpu_tensor` to worker 0 and zeros to workers `1..W-1` (or convert entry to `Replicate` if semantics allow, preserving exact value).
  - `Single`: `PUT` to `shards[0]`.
- **`_cpu_fallback` writeback**: if an in-place op modifies a `Partial` tensor through CPU fallback, update shards via `_scatter_base_cpu` so the logical value on workers matches CPU output.
- **`_gather_corner_cpu` (`densor/runtime.py`) & `densor/formatting.py`**:
  - `Replicate`: slice corners from a single Tier-0 worker (`shards[0]`).
  - `Shard(dim=d, splits)`: apply `plan.dim_spans[d]` overlap clipping against `[sh.start, sh.end)` on dimension `d` (generalizing current `dim == 0` logic).
  - `Partial`: gather corner slices from all workers at identical coordinates and reduce locally on controller CPU before formatting!
  - `_format_placement_summary`: display `Replicate()`, `Partial(sum)`, or `Shard(dim=d)` slices clearly.

---

## 5. Redistribution & Collectives Architecture

`densor.redistribute(tensor: torch.Tensor, placement: Placement) -> torch.Tensor` converts any densor tensor (or view) to a target `Placement`. Internally, collectives live in `densor/collectives.py` so v0.3 P2P collectives (`#10`) can drop in without touching `runtime.py` propagation rules.

### 5.1 Transition Matrix

| Source -> Target | Implementation Strategy (v0.2 Hub-and-Spoke) | Wire Cost |
|---|---|---|
| Same placement & matching splits | Return tensor (or `COPY_SHARD` if forced) | **0** |
| `Replicate -> Shard(dim, splits)` | Send `SLICE_SHARD(dim, start, end)` to each worker | **0 payload bytes** (local narrow!) |
| `Partial(op) -> Replicate` | `GET` shards -> reduce on controller -> `PUT` reduced tensor to workers | `2 * W * bytes` |
| `Partial(op) -> Shard(dim, S)` | Reduce-scatter: `GET` shards -> reduce -> scatter slices `PUT` (or slice-level `GET_SLICE` per target range!) | `W * bytes + bytes` |
| `Shard(dim, S) -> Replicate` | All-gather: `GET` shards -> `torch.cat(dim=dim)` -> `PUT` full tensor | `bytes + W * bytes` |
| `Shard(d1, S1) -> Shard(d2, S2)` | `GET_SLICE` exact intersections or `GET` -> `cat(d1)` -> `narrow(d2)` -> `PUT` | `~2 * bytes` |
| `Single(w) -> Replicate / Shard` | `GET` from `w` -> `PUT` slices/full to target workers | `bytes + W * bytes` |

Note on `Partial -> Shard(dim, S)`: using `GET_SLICE` for each target worker's range `[start, end)` along `dim`, the controller reduces only the slices belonging to worker `i` and sends `1/W` back, keeping peak controller RAM bounded by `bytes` rather than `W * bytes`.

---

## 6. Megatron-Style MLP End-to-End Trace & Public Python API

### 6.1 End-to-End Dataflow Diagram

```mermaid
flowchart LR
    X["X: Replicate() (B, H)"] --> MM1["Linear_col: mm(X, W1_t) + b1"]
    W1["W1_t: Shard(dim=1, S)"] --> MM1
    MM1 -->|"H1: Shard(dim=1, S) [0 comm]"| ACT["GELU / SiLU (local)"]
    ACT -->|"H2: Shard(dim=1, S) [0 comm]"| MM2["Linear_row: mm(H2, W2_t) + b2 (w0 only)"]
    W2["W2_t: Shard(dim=0, S)"] --> MM2
    MM2 -->|"Y_partial: Partial(sum) [0 comm]"| RED["Boundary All-Reduce (Partial -> Replicate)"]
    RED -->|"Y: Replicate() (B, H)"| LOSS["Next Block / Loss"]
```

### 6.2 Full Forward + Backward Trace (Zero Weight Gathering)
Suppose hidden size is `H`, intermediate size is `4H`, and capacity weights give splits `S = ((0, k), (k, 4H))` across 2 workers:
- **Setup**:
  - `W1` (`nn.Linear(H, 4H)`): `weight` shape `(4H, H)` stored as `Shard(dim=0, splits=S)` (so `W1.weight.t()` has logical placement `Shard(dim=1, splits=S)`!), `bias` shape `(4H,)` stored as `Shard(dim=0, splits=S)`.
  - `W2` (`nn.Linear(4H, H)`): `weight` shape `(H, 4H)` stored as `Shard(dim=1, splits=S)` (so `W2.weight.t()` has logical placement `Shard(dim=0, splits=S)`!), `bias` shape `(H,)` stored as `Replicate()`.
  - Input `X` shape `(B, H)`: `Replicate()`.

**Forward Pass:**
1. `h1 = F.linear(x, w1, b1)` -> `aten::t(w1)` is `Shard(dim=1, S)` -> `aten::addmm(b1, x, w1_t)` -> **Case 2 (Col-Parallel)** -> `h1` is `Shard(dim=1, S)`. **(0 weight gather, 0 comm)**
2. `h2 = F.gelu(h1)` (or `F.silu(h1)`) -> unary on `Shard(dim=1, S)` -> `h2` is `Shard(dim=1, S)`. **(0 comm)**
3. `y_p = F.linear(h2, w2, b2)` -> `aten::t(w2)` is `Shard(dim=0, S)` -> `aten::addmm(b2, h2, w2_t)` -> **Case 3 (Row-Parallel)** -> worker 0 includes `b2`, workers `1..W-1` omit `b2` -> `y_p` is `Partial("sum")`. **(0 weight gather, 0 comm)**
4. Boundary `y = densor.redistribute(y_p, densor.Replicate())` -> **1 partial reduction** -> `y` is `Replicate()`.

**Backward Pass (PyTorch Autograd through standard ATen ops!):**
Assume `dY` arrives as `Replicate()` (gradient of `y`):
1. Through `redistribute(y_p, Replicate)` (implemented with a custom `torch.autograd.Function` whose `backward(grad_out)` returns `grad_out` as `Replicate()`, since `d/dy_p sum_i y_i = I`): `dY_p` is `Replicate()`.
2. Backward of `y_p = h2 @ w2_t + b2`:
   - `d_h2 = dY_p @ w2` -> `Replicate() @ Shard(dim=1, S)` -> **Case 2** -> `Shard(dim=1, S)`! **(0 comm)**
   - `d_w2_t = h2.t() @ dY_p` -> `Shard(dim=0, S) @ Replicate()` -> **Case 1** -> `Shard(dim=0, S)` -> transposed back to `d_w2`: `Shard(dim=1, S)` (matches `w2.placement`!) **(0 comm)**
   - `d_b2 = dY_p.sum(dim=0)` -> reduction on `Replicate()` -> `Replicate()` (matches `b2.placement`!) **(0 comm)**
3. Backward of `h2 = gelu(h1)` / `silu(h1)`:
   - Native `gelu_backward` / `silu_backward` (added to `BINARY` or unary-backward worker handler) on `(d_h2: Shard(1, S), h1: Shard(1, S))` -> `d_h1` is `Shard(dim=1, S)`. **(0 comm)**
4. Backward of `h1 = x @ w1_t + b1`:
   - `d_x = d_h1 @ w1` -> `Shard(dim=1, S) @ Shard(dim=0, S)` -> **Case 3** -> `Partial("sum")`! (All-reduced at block input boundary if needed: 1 backward reduction).
   - `d_w1_t = x.t() @ d_h1` -> `Replicate() @ Shard(dim=1, S)` -> **Case 2** -> `Shard(dim=1, S)` -> transposed back to `d_w1`: `Shard(dim=0, S)` (matches `w1.placement`!) **(0 comm)**
   - `d_b1 = d_h1.sum(dim=0)` -> `Shard(dim=1, S)` summed along dim 0 (non-sharded dim!) -> `Shard(dim=0, S)` (matches `b1.placement`!) **(0 comm)**

Every weight gradient (`d_w1`, `d_b1`, `d_w2`, `d_b2`) automatically lands in the exact same placement as its parameter with **zero weight gathers** and **zero CPU fallbacks**!

### 6.3 Public Python API (`densor/__init__.py`)

```python
import torch
import torch.nn as nn
import densor

# 1. Placement algebra primitives & inspection
p1 = densor.Shard(dim=1)
p2 = densor.Shard(dim=0, weights=(0.39, 0.61))
r = densor.Replicate()
partial = densor.Partial("sum")

x = torch.randn(16, 1024, device="densor:0")
x = densor.redistribute(x, densor.Replicate())
print(densor.placement_of(x))  # Replicate(worker_indices=(0, 1))

# 2. Default placement context manager
with densor.default_placement(densor.Replicate()):
    rms_weight = torch.ones(1024, device="densor:0")

# 3. Megatron-style Column-Parallel -> GELU/SiLU -> Row-Parallel on standard nn.Linear
mlp = nn.Sequential(
    nn.Linear(1024, 4096, device="densor:0"),
    nn.GELU(),
    nn.Linear(4096, 1024, device="densor:0"),
)
densor.parallelize_mlp(mlp[0], mlp[2])  # shards fc1 col-parallel, fc2 row-parallel + boundary hook

y = mlp(x)            # fc1 -> GELU -> fc2 -> single boundary Partial->Replicate
y.sum().backward()    # full autograd parity with zero weight gathers
```

- `densor.shard_linear(linear: nn.Linear, style: Literal["col", "row"], *, gather_output: bool = False) -> nn.Linear`:
  - `"col"`: redistributes `weight` to `Shard(dim=0)` (with capacity-weighted splits) and `bias` (if present) to matching `Shard(dim=0)`.
  - `"row"`: redistributes `weight` to `Shard(dim=1)` (matching splits) and `bias` (if present) to `Replicate()`. If `gather_output=True`, registers a forward hook calling `densor.redistribute(out, densor.Replicate())` (using an autograd-aware `Function`).
- `densor.parallelize_mlp(fc1: nn.Linear, fc2: nn.Linear, *, reduce_output: bool = True) -> None`:
  - Validates/computes shared hidden-dim `splits` via `_plan_splits(fc1.out_features)`.
  - Shards `fc1` as `"col"` and `fc2` as `"row"` with identical `splits` and `gather_output=reduce_output`.
  - Requires **zero wrapper classes** — works directly on unmodified `torch.nn.Linear` instances so `state_dict()`, optimizer parameter lists, and HuggingFace modules stay intact.

---

## 7. Worker Wire Protocol Extensions (`densor/worker.py`)

All RPC additions are additive and backwards-compatible with existing tests and workers:

1. **`MM` Command**:
   - Accept optional `"b_id": int` (fetch `b` shard from `self.shards[b_id]` via `_ensure_in_tier0_locked` instead of unpacking inline `payload`).
   - Accept `"a_transpose": bool` and `"b_transpose": bool` (apply `.t()` locally on the promoted shard without mutating stored weights).
   - Accept `"bias_id": int` and optional `"bias_slice": [start, end]` (narrowing 1-D replicated bias locally on worker).
   - Respect `"alpha"` in both `mm` (`torch.mm(a, b) * alpha` if `alpha != 1`) and `addmm`.
2. **`REDUCE` Command**:
   - Accept optional `"out_id": int`. When set, store the reduced tensor into `self.shards[out_id]` via `_store_shard_locked` and return `{ok, shape, dtype}` with `b""` payload (instead of serializing the tensor back to controller CPU).
3. **`SLICE_SHARD` Command**:
   - Inputs: `in_id`, `out_id`, `dim`, `start`, `end`, plus standard lease metadata (`storage_id`, `session_id`, `owner_pid`).
   - Executes `out = x.narrow(dim, start, end - start).contiguous()` and stores in `out_id`. Enables zero-wire-byte `Replicate -> Shard`.
4. **`BINARY` Command**:
   - Accept optional `"b_slice": [dim, start, end]` to narrow a replicated `b_id` locally along `dim` before applying the binary op.
   - Add `"gelu_backward"` (`torch.ops.aten.gelu_backward.default(a, b, approximate=...)`) and `"silu_backward"` (`torch.ops.aten.silu_backward.default(a, b)`) so Megatron MLP backward passes execute 100% natively without hitting `_cpu_fallback`.
5. **Shard Metadata (`shard_meta`)**:
   - Store `"dim"` and `"placement"` in `self.shard_meta[sid]` and include them in `_list_shards_locked()` so `GET /api/shards` remote worker aggregation reports accurate `Shard(dim=k)` / `Replicate()` / `Partial(...)` labels.

---

## 8. Observability, Formatting & Documentation Impact

- **`densor/formatting.py`**: Update `_format_placement_summary` and `DensorRuntime._gather_corner_cpu` to handle `Shard(dim != 0)`, `Replicate()`, and `Partial(...)` cleanly without full gathers.
- **`densor/runtime.py` (`snapshot_shards`)**: Emit `placement.label()` and per-shard `dim` / `start` / `end` / `shape`.
- **`densor/dashboard/state.py`**: Preserve `placement` string from worker `LIST_SHARDS` when aggregating remote sessions.
- **GitHub Pages (`docs/`) & `README.md`** *(per `AGENTS.md` Documentation Rule)*: When implementation lands on this branch, update `docs/architecture.html`, `docs/quickstart.html`, `docs/index.html`, and `README.md` in the same PR to document capacity-weighted sharding, `Shard`/`Replicate`/`Partial`, and Megatron MLP support.

---

## 9. Pitfalls, Edge Cases & Open Questions

### 9.1 Identified Edge Cases
1. **Stochastic Initializer Divergence on `Replicate()`**: `normal_()` / `uniform_()` run independently on CUDA and MPS produce different values. Mitigation: generate on worker 0 and broadcast to replicas.
2. **`Partial("sum")` + Precision Casting**: Casting a `Partial("sum")` tensor (e.g., `float32 -> float16`) before summing loses precision differently than casting after summing. Mitigation: always materialize `Partial -> Replicate` before non-linear unary ops and `cast`.
3. **In-Place Writeback & `out=` Buffers**: Writing into an `out=` tensor whose placement differs from the op's natural output placement must either redistribute/rebind `out` (if it's a base tensor with matching shape) or fall back cleanly.
4. **Reshapes & Arbitrary Views**: Non-transpose views (`view`, `reshape`, `as_strided` other than 2-D `.t()`) on `Shard` tensors return `None` from `_resolve_logical_view` and safely use `_cpu_fallback` until `#5` adds native `view`/`slice`/`permute`.
5. **Small Dimensions & Zero-Length Shards**: If `shape[dim] < n_workers`, Hamilton apportionment assigns `0` to trailing workers; those workers are omitted from `shards` so no empty GPU allocations or zero-row RPC errors occur.
6. **`aten::gelu_backward` / `aten::silu_backward` Overload Signatures**: Verify exact boxed `args` order (`grad_output, self, approximate` for `gelu_backward`; `grad_output, self` for `silu_backward`) against installed PyTorch ATen schemas on both Linux CUDA/CPU and macOS MPS.

### 9.2 Open Questions for Design Review
1. **Default Budget Mode (`"unified"` vs `"vram"`)**: Should `DENSOR_SHARD_BUDGET_MODE` default to `"unified"` (`tier0_total + tier1_total` when Tier-1 is configured, else `total_vram`) so discrete GPUs with Tier-1 RAM take full advantage of their memory pool, or `"vram"`? *(Current proposal: `"unified"` default, `"vram"` opt-in.)*
2. **Residual Connections & `Partial` Laziness**: In `parallelize_mlp(fc1, fc2, reduce_output=True)`, reducing at `fc2`'s forward hook gives exact `Replicate()` drop-in compatibility with existing `nn.Module` layers. Should we keep `reduce_output=True` by default while allowing `reduce_output=False` to carry `Partial("sum")` lazily across `x + mlp(x)` residual adds? *(Current proposal: yes, `reduce_output=True` default, `False` opt-in.)*
3. **Public Module-Sharding Helpers**: Confirm whether `densor.shard_linear` and `densor.parallelize_mlp` belong in top-level `densor/__init__.py` now, or under a submodule (e.g., `densor.distributed` / `densor.tp`) re-exported at top level.

---

## 10. Phased Implementation & Verification Plan

Once this design doc is approved, implementation proceeds in four incremental commits on `feat/placement-algebra`:

1. **Phase 1 — Placement Types & Capacity-Weighted `_plan_shards`**:
   - Add `densor/placement.py` (`Shard`, `Replicate`, `Partial`, `Single`, Hamilton splitter, `_resolve_logical_view`).
   - Wire capacity discovery and weighted `_plan_shards` into `densor/runtime.py`; update `densor/formatting.py` and `densor/dashboard/state.py`.
   - Unit test Acceptance Criterion #1: asymmetric `LocalCluster` (`2 MiB` + `6 MiB` `vram_budget`), allocate `5 MiB` tensor (`> 2 * min_worker_capacity`), assert 25%/75% split and **0 Tier-1 evictions**.
2. **Phase 2 — Worker Protocol Extensions**:
   - Extend `MM` (`b_id`, `a_transpose`, `b_transpose`, `bias_id`, `bias_slice`, `alpha`), `REDUCE` (`out_id`), `SLICE_SHARD`, `BINARY` (`b_slice`, `gelu_backward`, `silu_backward`), and `shard_meta` in `densor/worker.py`.
3. **Phase 3 — Collectives & Native Placement Propagation**:
   - Add `densor/collectives.py` (`redistribute` + autograd `Function` wrapper).
   - Update `_handle_mm`, `_handle_unary`, `_handle_binary`, `_handle_reduce`, `_handle_inplace_init`, `_gather_base_cpu`, `_scatter_base_cpu`, `_gather_corner_cpu` in `densor/runtime.py`.
   - Export public API and `shard_linear` / `parallelize_mlp` in `densor/__init__.py`.
   - Unit + `densor.judge` tests for Acceptance Criterion #2: 2-layer `Linear_col -> GELU/SiLU -> Linear_row` MLP forward + backward matching CPU `allclose`, asserting **0 weight `GET` RPCs**, **0 controller CPU fallbacks**, and **exactly 1 forward boundary reduction**.
4. **Phase 4 — Documentation & CI Verification**:
   - Update `README.md`, `docs/architecture.html`, `docs/quickstart.html`, `docs/index.html`.
   - Run `uvx ruff check`, `uvx ty check --python .venv/bin/python`, `pytest -n 3`, and verify all GitHub Actions CI checks pass green (keeping new tests fast `< 2 s` and parallel-safe per `AGENTS.md`).
