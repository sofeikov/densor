# Design: Refactor `densor/runtime.py` and `densor/worker.py` into Focused Packages

## 1. Problem and Motivation

`densor/runtime.py` (9,532 lines) and `densor/worker.py` (8,587 lines) have grown into large single-file modules. That makes code navigation, review, and targeted changes slow, especially ahead of placement algebra (`#4`) and lazy DAG recording (`#9`).

In PR #63, we split `densor/p2p.py` into a `densor/p2p/` package (`config`, `controller`, `executors`, `jobs`, `links`). This design applies the same package structure to `densor/runtime/` and `densor/worker/` with zero wire-protocol, API, or runtime behavior changes.

## 2. Package Layouts and Mixin Layering

Both monoliths contain one large coordinator class (`DensorRuntime` and `DensorWorker`). Rather than introduce a separate delegation layer or change internal call sites, each class is composed from an acyclic stack of focused mixin classes. Every method keeps its exact signature, lock discipline, and docstring.

### 2.1 `densor/runtime/`

| Module | Contents |
| :--- | :--- |
| `densor/runtime/__init__.py` | Package logger (`densor.runtime`) and full `__all__` re-exports preserving all public and test-imported symbols, including the `RUNTIME` singleton. |
| `densor/runtime/config.py` | Op-set constants, `StrictFallbackError`, `_StrictModeGuard`, strict/async/lease env helpers, `discover_endpoints`, `ShardSpec`, `StorageEntry`, and pure tensor/metadata helpers. |
| `densor/runtime/core.py` | `_RuntimeCore`: initialization, profiler hooks, cluster connect/P2P setup, RPC dispatch/flush, heartbeat & GC sweeper, shard planning/registration, gather/scatter/view resolution, out-view helpers, `_pack_worker_tensor_arg`, and inspection/GC methods. |
| `densor/runtime/collectives.py` | `_CollectivesOpsMixin(_RuntimeCore)`: P2P reshard/reduce/replicate/MM-partial helpers plus `_handle_copy_from`, `_handle_to_copy`, `_copy_cpu_to_out`, and `_handle_inplace_init`. |
| `densor/runtime/ops_elementwise.py` | `_ElementwiseOpsMixin(_CollectivesOpsMixin)`: unary, binary, ternary, reduce, argreduce, arange, cumsum, cat, and index_select handlers. |
| `densor/runtime/ops_matmul_conv.py` | `_MatmulConvOpsMixin(_CollectivesOpsMixin)`: `mm`, `bmm`, `scaled_mm`, convolution shape helper, and convolution forward/backward handlers. |
| `densor/runtime/ops_llm.py` | `_LlmOpsMixin(_ElementwiseOpsMixin)`: embedding, layer norm, RMS norm, softmax, SDPA, NLL loss, and fused AdamW handlers. |
| `densor/runtime/ops_qwen4.py` | `_Qwen4OpsMixin(_ElementwiseOpsMixin)`: unfold, grouped_mm, topk, sort, histc, index, index_put_impl_, linalg_solve_triangular, cummax, gather, scatter, scatter_add, and searchsorted handlers. |
| `densor/runtime/dispatch.py` | `DensorRuntime(_Qwen4OpsMixin, _LlmOpsMixin, _MatmulConvOpsMixin)`: `run_registered_native_op`, `on_fallback`, `_dispatch_native`, `_write_back_cpu`, `_cpu_fallback`, and the `RUNTIME` singleton. |

MRO order for `DensorRuntime`:
`DensorRuntime -> _Qwen4OpsMixin -> _LlmOpsMixin -> _ElementwiseOpsMixin -> _MatmulConvOpsMixin -> _CollectivesOpsMixin -> _RuntimeCore -> object`.

### 2.2 `densor/worker/`

| Module | Contents |
| :--- | :--- |
| `densor/worker/__init__.py` | Sets `PYTORCH_ENABLE_MPS_FALLBACK=1` before importing `torch` or submodules; defines package logger (`densor.worker`) and full `__all__` re-exports. |
| `densor/worker/__main__.py` | Calls `main()` under `if __name__ == "__main__":` so `python -m densor.worker` continues to work. |
| `densor/worker/hardware.py` | Device/VRAM constants (`_MPS_UNSUPPORTED_DTYPES`, `DEFAULT_CUDA_VRAM_HIGH_WATER`, `DEFAULT_CUDA_RAM_FRACTION`), `_is_oom_error`, `_select_device`, and host/GPU probe helpers (`_query_nvidia_smi`, `_query_ioreg_gpu`, `_get_mac_chip_name`, `_query_host_ram`). |
| `densor/worker/store.py` | `TierMoveStats`, `Tier2Entry`, and `ShardStore` (Tier-0 VRAM, Tier-1 pinned host RAM, Tier-2 NVMe mmap). |
| `densor/worker/core.py` | `_T`, `_CONN_COUNTER`, `SessionLease`, and `_WorkerCore`: init, budget/tier properties, prefetch loop, session registration/reaping, P2P buffer hooks, shard storage helpers, view materialization, and payload loaders. |
| `densor/worker/telemetry.py` | `_WorkerTelemetryMixin(_WorkerCore)`: `_info()` hardware and memory telemetry. |
| `densor/worker/ops_core.py` | `_WorkerCoreOpsMixin(_WorkerCore)`: unary, binary, reduce, shape/index, and norm/softmax executors. |
| `densor/worker/ops_llm.py` | `_WorkerLlmOpsMixin(_WorkerCore)`: SDPA, attention/loss/optimizer, scaled_mm, and conv/FP8 executors. |
| `densor/worker/ops_qwen4.py` | `_WorkerQwen4OpsMixin(_WorkerCore)`: grouped_mm, histc, and Qwen4 MoE/GatedDeltaNet/PLE executors. |
| `densor/worker/safetensors.py` | `_WorkerSafetensorsMixin(_WorkerCore)`: path/root validation, shard resolution, and `LOAD_SHARDS` handling. |
| `densor/worker/rpc.py` | `DensorWorker(_WorkerTelemetryMixin, _WorkerCoreOpsMixin, _WorkerLlmOpsMixin, _WorkerQwen4OpsMixin, _WorkerSafetensorsMixin)` with `handle()`, plus `_encode_response_for_peer` and `_serve_client`. |
| `densor/worker/cli.py` | `_parse_allowed_load_roots`, `_sigterm_shutdown_handler`, Typer `app`, `run_worker`, and `main`. |

MRO order for `DensorWorker`:
`DensorWorker -> _WorkerTelemetryMixin -> _WorkerCoreOpsMixin -> _WorkerLlmOpsMixin -> _WorkerQwen4OpsMixin -> _WorkerSafetensorsMixin -> _WorkerCore -> object`.

## 3. Backward Compatibility Invariants

1. **Import surface:** Every symbol imported by `densor/`, `nvml_shim/`, `scripts/`, and `tests/` from `densor.runtime` or `densor.worker` remains re-exported from the corresponding package `__init__.py` and listed in `__all__`.
2. **CLI entrypoint:** `densor/worker/__main__.py` invokes `main()` so `python -m densor.worker ...` works identically.
3. **MPS fallback env ordering:** `densor/worker/__init__.py` sets `os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")` before importing `torch` or any submodule.
4. **Singleton identity:** `densor.runtime.RUNTIME` is constructed once in `densor/runtime/dispatch.py` and re-exported by `densor/runtime/__init__.py`.
5. **Monkeypatch targets:** Existing tests patch module attributes directly on `densor.runtime` and `densor.worker`. Those call sites look up the target through the package namespace instead of a frozen submodule binding.

Example:

```python
# Inside densor/worker/telemetry.py
import densor.worker as _worker_pkg

free_ram, total_ram = _worker_pkg._query_host_ram()
```

Because `_info()` resolves `_query_host_ram` on `densor.worker`, `mock.patch("densor.worker._query_host_ram", ...)` continues to intercept telemetry calls without changing tests. The same pattern applies to:
- `densor.worker._query_host_ram` (called in `_WorkerCore.__init__` and `_WorkerTelemetryMixin._info`)
- `densor.worker._query_nvidia_smi`, `densor.worker._get_mac_chip_name`, `densor.worker._query_ioreg_gpu` (called in `_WorkerTelemetryMixin._info`)
- `densor.runtime._resolve_cpu_op` (called in `DensorRuntime._cpu_fallback`)

## 4. Concurrency, Logging, and Error Invariants

- All locks (`_lock`, `lock`, `RLock` reentrancy), background threads (GC sweeper, prefetch, session reaper), async dispatch queues, `BATCH` error attribution, and P2P future handling remain unchanged.
- Submodule loggers use `get_logger(__name__)` (e.g., `densor.worker.cli`, `densor.worker.rpc`). Python logging propagates child records to the `densor.worker` and `densor.runtime` parent loggers, so existing `caplog.at_level(..., logger="densor.worker")` filters keep matching.
- No C++ (`csrc/` or `setup.py`) files are touched, so the cached `densor._C` and `densor._net` binaries remain valid across CI runners.

## 5. Edge Cases

- **Circular imports:** Package `__init__.py` imports submodules in bottom-up order (`config` -> `dispatch` for runtime; `hardware` -> `store` -> `core` -> mixins -> `rpc` -> `cli` for worker). Runtime package-namespace lookups for monkeypatchable helpers happen inside method bodies, avoiding import-time cycles.
- **Typer runtime annotations:** `densor/worker/cli.py` imports `Annotated`, `Path`, `typer`, and enum types used in Typer parameter annotations unconditionally at runtime (not under `TYPE_CHECKING`).
- **Missing imports after slicing:** Every submodule gets only the exact imports it references, verified by `ruff` (`F401`/`F821`) and `ty`.

## 6. Verification Plan

1. Add `tests/test_package_exports.py` checking package structure (`__path__`), `RUNTIME` singleton identity, full `__all__` export availability, `densor.worker.__main__` spec, Typer CLI `--help`, and monkeypatch routing on `densor.runtime._resolve_cpu_op` and `densor.worker._query_host_ram`.
2. Run `uvx ruff check densor nvml_shim scripts tests` and `uvx ty check --python .venv/bin/python densor nvml_shim scripts tests`.
3. Run targeted tests locally: `tests/test_package_exports.py`, `tests/test_tiered_memory.py`, `tests/test_cpu_fallback_writeback.py`, and `tests/test_cli_and_logging.py`.
4. Verify full Linux and macOS unit, judge, and CLI smoke-test suites on GitHub Actions CI, and inspect `pytest --durations=10` for any regressions.
