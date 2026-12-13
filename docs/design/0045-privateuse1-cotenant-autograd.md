# Design Doc 0045: PrivateUse1 Co-Tenancy Autograd Executor

- **Issue:** [#45 — Fix PyTorch PrivateUse1 co-tenancy autograd stream assertion (`opt_ready_stream && opt_parent_stream`) on native `cuda:0`/`mps:0`](https://github.com/sofeikov/densor/issues/45)
- **Milestone:** v0.3
- **Status:** Accepted (Design-First Commit)

---

## 1. Problem & Motivation

In Milestone v0.2 ([validation report](../reports/v0.2-validation-report.md#53-pytorch-privateuse1-co-tenancy-autograd-bug)), importing `densor` in the same Python process as native `cuda:0` (PyTorch `2.9.1+cu128`) or native `mps:0` (PyTorch `2.8.0`) caused autograd `.backward()` on native GPU tensors to fail with an internal assertion crash inside PyTorch's C++ autograd engine:

```text
RuntimeError: opt_ready_stream && opt_parent_stream INTERNAL ASSERT FAILED at "torch/csrc/autograd/engine.cpp":1084
```

Even a single linear chain on native `mps:0` or `cuda:0` (`(x * 2 + 1).sum().backward()`) triggers this assertion whenever `import densor` has already run in the process, forcing `scripts/benchmark_overhead.py` to spawn isolated subprocesses for native GPU baselines and breaking mixed or co-resident native-GPU + `densor:0` workloads.

### Verified Root Cause in PyTorch 2.8.0 & 2.9.1

Disassembling `at::accelerator::getAccelerator(bool)`, `torch::autograd::Node::stream()`, `torch::autograd::Engine::evaluate_function()`, and `torch::autograd::InputBuffer::add()` in `libtorch_cpu` + `libc10` establishes the exact mechanism:

1. Calling `torch.utils.rename_privateuse1_backend("densor")` in `densor/__init__.py` sets `c10::privateuse1_backend_name_set = true` in `libc10`.
2. In PyTorch 2.8 and 2.9 (`aten/src/ATen/DeviceAccelerator.cpp`), `at::accelerator::getAccelerator()` checks `c10::is_privateuse1_backend_registered()` **first** and immediately returns `c10::DeviceType::PrivateUse1`, eclipsing `CUDA`, `MPS`, `XPU`, `HIP`, `MTIA`, and `HPU` (even though `PrivateUse1` is supposed to be mutually exclusive with other accelerators under PyTorch's single-accelerator model).
3. In `torch/csrc/autograd/function.h:246`, `Node::stream()` queries `at::getAccelerator()` and searches `input_metadata_` for a tensor whose `metadata.device().type() == at::getAccelerator().value()`. Because `getAccelerator()` now returns `PrivateUse1`, every native `cuda:0` or `mps:0` autograd `Node` returns `std::nullopt` from `func->stream()`.
4. Meanwhile, `Engine::evaluate_function()` (`torch/csrc/autograd/engine.cpp:1084`) and `InputBuffer::add()` (`torch/csrc/autograd/input_buffer.cpp`) check `at::accelerator::isAccelerator(device.type())` — which is a bitmask returning `true` for **all** accelerator device types including `CUDA`, `MPS`, and `PrivateUse1`.
5. `InputBuffer::add()` also calls `at::accelerator::getCurrentStream(device.index())` when `opt_producer_stream` is unset, querying `PrivateUse1`'s guard impl instead of the tensor's actual device guard impl, and records a `PrivateUse1` stream (or `std::nullopt` parent stream).
6. When `Engine::evaluate_function()` sees an accelerator gradient tensor with `opt_parent_stream == std::nullopt` (from `func->stream()` returning `nullopt`), `TORCH_INTERNAL_ASSERT(opt_ready_stream && opt_parent_stream)` aborts immediately.

---

## 2. Rejected Alternatives

1. **Lazy `rename_privateuse1_backend` on first `densor.connect()` / `device="densor:0"`:**
   Breaks as soon as `densor` is used once in the process; mixed or interleaved `cuda:0` / `mps:0` and `densor:0` sessions still crash. Moreover, `torch.device("densor:0")` and tensor `.densor()` methods require `rename_privateuse1_backend("densor")` at import time.
2. **Changing `DensorGuardImpl::getStream` / `DensorHooksInterface::hasPrimaryContext`:**
   `Node::stream()` never even inspects `DensorGuardImpl` for `cuda:0` / `mps:0` nodes — it returns `std::nullopt` because `metadata.device().type() != DeviceType::PrivateUse1`. No `DensorGuardImpl` or `DensorHooksInterface` override can make `Node::stream()` match `kCUDA` or `kMPS` while `at::getAccelerator()` returns `kPrivateUse1`.
3. **Binary/memory-patching `c10::privateuse1_backend_name_set` inside `libc10`:**
   Non-portable across OSes/PyTorch builds, non-exported symbol, unsafe under concurrent `torch.device("densor:0")` / `densor:0` autograd execution, and breaks `torch.accelerator` checks for `densor` itself.

---

## 3. Architecture & Runtime Design

Install a thin, 100% public-C++-API co-tenant autograd execution path (`densor._C.cotenant_run_backward` in `csrc/densor_backend.cpp` + `densor/autograd_cotenant.py`) hooked into `torch.autograd.variable.Variable._execution_engine`:

### 3.1 Fast-Path Delegation (`densor:0` and `cpu`)

When `Variable._execution_engine.run_backward(...)` runs:
- If `at::accelerator::getAccelerator(false)` is not `PrivateUse1`, or if a fast BFS over the reachable autograd graph finds **zero** non-`PrivateUse1` accelerator tensors/nodes (`CUDA`, `MPS`, `XPU`, `HIP`, `MTIA`, `HPU`), `cotenant_run_backward` returns `py::none()`.
- `_CoTenantExecutionEngine` then immediately delegates to the original PyTorch `ImperativeEngine.run_backward(...)`, preserving 100% of PyTorch's native multithreaded engine behavior and zero overhead for `densor:0` and `cpu` workloads.

### 3.2 Co-Tenant C++ Backward Executor (`densor::cotenant_run_backward`)

When the graph touches any non-`PrivateUse1` accelerator (`cuda:0`, `mps:0`, etc.) — including pure native `cuda:0`/`mps:0` graphs as well as mixed `cuda:0`/`mps:0` ↔ `densor:0` graphs — `densor::cotenant_run_backward` executes the backward DAG using **only exported `TORCH_API` symbols** (explicitly avoiding non-exported `GraphTask` / `GraphTaskGuard` symbols):

- **Per-node stream resolution:** Instead of filtering `input_metadata_` by `at::getAccelerator()`, `get_node_stream(const Node& fn)` iterates `fn.input_metadata(i)` (`0 .. fn.num_inputs() - 1`) and returns the stream of the first valid metadata entry whose device satisfies `at::accelerator::isAccelerator(meta.device().type())`.
- **Stream & event synchronization:**
  - Every `c10::Stream` recorded for a produced tensor is preserved alongside the tensor in a per-node pending input buffer.
  - Before accumulating two gradients into the same input slot or invoking a consumer `Node` on `opt_node_stream`, `sync_streams_if_needed(src_stream, dst_stream)` checks whether both streams are present, share the same `device_type()`, and differ (`*src != *dst`). When they differ, it records a `c10::Event(src->device_type())` on `*src` and blocks `*dst` (`event.block(*dst)`).
  - Before returning from `cotenant_run_backward`, every tracked leaf stream (from sink nodes such as `AccumulateGrad` with no valid outgoing edges) is synchronized against the caller's initial current stream on that device (`c10::impl::getDeviceGuardImpl(dev.type())->getStream(dev)`).
- **Safe gradient accumulation (`accumulate_grad_tensor`):**
  - If an input slot is undefined, move the incoming tensor directly.
  - Otherwise, synchronize streams, enter `c10::OptionalStreamGuard` on the consumer stream (or `c10::OptionalDeviceGuard` if no stream), and compute out-of-place `slot = (slot.is_sparse() && !incoming.is_sparse()) ? (incoming + slot) : (slot + incoming)`, avoiding in-place `.add_()` hazards on stride-0 / broadcast views.
- **`DensorGuardImpl` event hooks:**
  - Implement `destroyEvent`, `record`, `block`, `queryEvent` (returning `true`), and `synchronizeEvent` overrides on `DensorGuardImpl` in `csrc/densor_backend.cpp` (using a non-null sentinel pointer `reinterpret_cast<void*>(1)` as the recorded event handle) so `c10::Event(DeviceType::PrivateUse1)` never throws `"Backend doesn't support events."` in mixed `cuda`/`mps` ↔ `densor:0` graphs.

### 3.3 Full Autograd Feature Parity

1. **Output & root parsing:** Supports both `torch.Tensor` (via `impl::gradient_edge(t)` for roots and `t.grad_fn()` / `impl::try_get_grad_accumulator(t)` for `inputs`) and `torch.autograd.graph.GradientEdge` (via `THPCppFunction_Check` / `THPFunction_Check`).
2. **`exec_info` / `torch.autograd.grad` / `backward(inputs=...)`:**
   - Prunes BFS discovery by `min_topo_nr` when `outputs` (`inputs=` in Python) is non-empty.
   - Verifies every requested output edge is reachable (raising the standard `RuntimeError` when unused and `allow_unused == false`).
   - Marks `needed = true` on `AccumulateGrad` targets when `accumulate_grad == true`, else records `(input_nr, output_idx)` captures, and propagates `needed` upward along reverse edges built during discovery.
   - Counts internal edge `dependencies` strictly across edges participating in the active subgraph so unneeded branches never block or run.
3. **Priority & defined-input gating:** Ready nodes run from a max-heap ordered by `Node::sequence_nr()` descending. Nodes whose incoming slots are all undefined cascade-decrement child dependencies (and release variables when `!keep_graph`) without calling `apply()`.
4. **Hooks & `retain_graph` / `create_graph`:**
   - Runs `tensor_pre_hooks()`, `pre_hooks()`, and `retains_grad_hooks()` in PyTorch order prior to capture / `(*fn)(...)`, and `post_hooks()` after `validate_outputs(...)`.
   - Enters `torch::autograd::AutoGradMode(create_graph)` per node evaluation.
   - Calls `fn->will_release_variables()` and `fn->release_variables()` when `!keep_graph`.
5. **Python wrapper (`densor/autograd_cotenant.py`):**
   - `_CoTenantExecutionEngine` wraps `torch.autograd.variable.Variable._execution_engine` idempotently during `densor._register_backend()`.
   - Maintains a thread-local stack of `_CoTenantFrame(can_checkpoint: bool, callbacks: list[Callable[[], Any]])` so reentrant backward (`torch.utils.checkpoint.checkpoint`), `is_checkpoint_valid()`, and `queue_callback(...)` execute cleanly in LIFO frame order even if a co-tenant backward raises.

---

## 4. Concurrency, Safety & Edge Cases

- **GIL release:** `cotenant_run_backward` releases the Python GIL (`py::gil_scoped_release`) across the entire C++ graph walk and kernel execution, matching `PythonEngine::execute` (so Python `PyNode` / hook callbacks re-acquire the GIL cleanly without deadlocking).
- **Thread safety:** Because co-tenant execution runs its ready-queue loop sequentially on the calling thread while guarding per-node streams with `c10::OptionalStreamGuard` and `c10::Event`, it avoids multi-thread races on `GraphTask` while supporting concurrent `backward()` calls from independent Python threads (each with its own local ready queue and thread-local `_CoTenantFrame` stack).
- **Mixed-device graphs:** Cross-device transfers (`cuda:0` ↔ `densor:0`, `mps:0` ↔ `densor:0`, `cpu` ↔ `cuda:0`) receive per-slot producer streams; stream-to-stream event sync only triggers when `src.device_type() == dst.device_type()` and `*src != *dst`, matching PyTorch's cross-device contract.
- **Backward compatibility:** Pure `densor:0` and pure `cpu` graphs take the 1-line `return py::none()` fast path into `ImperativeEngine`. Existing `densor` APIs and wire protocols are untouched.

---

## 5. Verification Plan

1. **Unit & regression tests (`tests/test_cotenant_autograd.py`):**
   - Exact issue #45 reproduction (`qkv(x).view(...).unbind(dim=2)` + `F.scaled_dot_product_attention` backward) on native `mps:0` / `cuda:0` after `import densor`.
   - Full 1-layer Transformer (`RMSNorm`, QKV, causal `SDPA`, SwiGLU, `cross_entropy`, `AdamW.step()`) on native `mps:0` / `cuda:0` matching isolated subprocess reference output.
   - Interleaved `densor:0` (`LocalCluster`) and native `mps:0`/`cuda:0` forward+backward, plus mixed `densor:0` ↔ `mps:0`/`cuda:0` autograd graph.
   - `torch.autograd.grad`, `backward(inputs=...)`, `allow_unused=True/False`, `materialize_grads=True`, `retain_graph=True/False`, `create_graph=True` double backward.
   - Tensor/module/post-accumulate hooks, `retain_grad()`, `queue_callback()`, `torch.utils.checkpoint.checkpoint`, custom `torch.autograd.Function`, `GradientEdge`, multi-stream CUDA event sync, and pure `cpu`/`densor:0` fast-path checks.
2. **Benchmark cleanup (`scripts/benchmark_overhead.py`):**
   - Run native `cuda:0` / `mps:0` Transformer baselines directly in-process via `_bench_transformer_target` and remove `_bench_native_transformer_subprocess`.
3. **Static & CI checks:**
   - Rebuild `densor._C` locally, run `pytest tests/test_cotenant_autograd.py`, `uvx ruff check`, and `uvx ty check`.
   - Verify on both macOS (`mps:0`, PyTorch 2.8.0), GitHub Actions (`linux-unit`, `linux-judge`, `macos-unit`, `macos-judge`), and remote Ubuntu x86 host (`cuda:0`, RTX 5070 Ti, PyTorch 2.9.1+cu128).
