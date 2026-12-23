# HuggingFace `transformers` / `accelerate` `device_map="densor:0"` Compatibility Hook

**Issue:** [#23](https://github.com/sofeikov/densor/issues/23) · **Milestone:** [#8 (v0.3)](https://github.com/sofeikov/densor/issues/8)
**Target modules:** `densor/hf_compat.py`, `densor/safetensors_loader.py`, `densor/__init__.py`, `scripts/diagnose_qwen.py`, tests, README/GitHub Pages docs

---

## 1. Problem & Motivation

Issue [#12](https://github.com/sofeikov/densor/issues/12) added controller-header-only parallel `safetensors` loading (`densor.load_safetensors`), a meta-device `from_pretrained` hook (`densor.from_pretrained` / `densor.install_transformers_from_pretrained_hook`), and Tier-2 NVMe `mmap` backing. That proves controller RAM stays bounded when `densor` owns the loading loop, but it does not let standard HuggingFace code run unmodified:

```python
from transformers import AutoModelForCausalLM

import densor

densor.enable_hf()
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-32B", device_map="densor:0")
```

`transformers` and `accelerate` validate `device_map` values against a hard-coded accelerator allowlist, call `get_max_memory` / `infer_auto_device_map` / `set_module_tensor_to_device`, and otherwise materialize checkpoints through controller RAM and `torch.load`. Users should not have to rewrite loading code to use `densor:0`, nor should `device_map="densor:0"` route weights through controller CPU memory.

### Scope

- Explicit opt-in via `densor.enable_hf()`; importing `densor` never mutates HuggingFace behavior.
- Support all-`densor` device maps (string `"densor"`/`"densor:0"`, `torch.device("densor:0")`, or a device-map dict whose values all target `densor:0`) through both `transformers.AutoModel*.from_pretrained(...)` and `accelerate` checkpoint-loading/dispatch APIs.
- Bridge safetensors loading directly into issue #12's parallel worker-side `LOAD_SHARDS` loader so controller RSS stays flat.
- Mixed `densor` + other-device maps, `densor:1`, and runtime quantization hooks are rejected with actionable errors rather than silently falling back to CPU materialization (future placement issues can lift these limits).

---

## 2. Public API

### 2.1 `densor.enable_hf() -> bool`

- Exported from `densor/__init__.py`.
- Lazily imports optional `transformers` / `accelerate`; a missing dependency logs a warning and returns `False` rather than breaking `import densor`.
- Idempotently installs both patches using sentinel attributes on wrapped callables, so repeated calls and repeated `densor.from_pretrained(...)` calls never double-wrap or change pass-through behavior.
- `densor.is_hf_enabled() -> bool` reports whether the transformers hook is installed.
- `densor.disable_hf() -> bool` cleanly restores all patched `transformers` / `accelerate` targets and resets hook state.
- Existing `densor.from_pretrained(...)` and `densor.install_transformers_from_pretrained_hook()` remain supported and live in `densor/hf_compat.py` alongside `enable_hf()` (keeping imports strictly one-way from `hf_compat` to `safetensors_loader`).

### 2.2 Device specification normalization

A shared helper in `densor/hf_compat.py` (also used by `safetensors_loader.py`):

- Recognizes `"densor"`, `"densor:0"`, `torch.device("densor:0")`, dict device maps containing densor values, and accelerate `max_memory` keys for densor.
- Canonicalizes to `torch.device("densor:0")` / `"densor:0"` uniformly.
- Rejects `densor:1+`, malformed densor strings, and maps mixing `densor` with `cpu`/`cuda`/`disk`/`meta` with a clear `ValueError` naming the unsupported entries.
- Non-densor specs are never rewritten and always pass through to original HF/accelerate code.

---

## 3. `transformers` Integration

`enable_hf()` wraps `transformers.PreTrainedModel.from_pretrained` (covering `AutoModel*` and remote-code subclasses):

1. Inspect `device_map`, then `torch_device`, then `device`.
2. If not densor-targeted, call the original method with the original arguments and untouched kwargs.
3. If densor-targeted, route to `_from_pretrained_direct`.

### 3.1 Direct meta-skeleton loading (`_from_pretrained_direct`)

The direct path must avoid every controller-side full-checkpoint allocation while preserving standard HF semantics:

- Resolve config from `config` kwarg (`PretrainedConfig` or `str | PathLike`) / `cls.config_class.from_pretrained` / `AutoConfig` honoring `subfolder`, `revision`, `cache_dir`, `local_files_only`, `token`, `trust_remote_code`, and applying `use_cache`/`sliding_window` directly on `config` (while keeping `attn_implementation`, `experts_implementation`, and `dtype` in `_from_config`).
- Resolve checkpoint files through `resolve_safetensors_paths`, supporting `subfolder` and `variant` (`model.safetensors.index.{variant}.json`, `model.{variant}.safetensors.index.json`, `model.{variant}.safetensors`, raising `FileNotFoundError` if an explicit `variant` has no matching files and failing locally on missing filesystem paths rather than calling `snapshot_download`).
- Instantiate the model skeleton under `torch.device("meta")`, inspect safetensors JSON headers to align keys via `base_model_prefix` (stripping or prepending `<prefix>.` as needed) while preserving `unexpected_keys` from headers without allocating unused worker shards, and apply the renames and conversions of transformers 5 ([checkpoint-conversion.md](checkpoint-conversion.md)). Without the mapping table of transformers, reject non-empty `_checkpoint_conversion_mapping` / `_weight_conversions`.
- Load only needed checkpoint keys directly into worker shards via `load_safetensors(..., keys=needed_ckpt_keys, dtype=target_dtype, keep_dtype_patterns=...)` (preserving FP8 and `_keep_in_fp32_modules` / `_keep_in_fp32_modules_strict` dtypes).
- Assign tensors with `load_state_dict(filtered, strict=False, assign=True)`, mark loaded tensors and fully-loaded modules `_is_hf_initialized = True`, and run `tie_weights(missing_keys=...)` (when supported by signature) before pruning tied keys from `missing_keys` and checking `strict`.
- Never materialize missing **parameters** on controller CPU RAM (`torch.empty(..., device="cpu")`); raise an actionable `RuntimeError` if any parameter or persistent buffer remains on `meta` after `tie_weights()`. Materialize only non-persistent `meta` buffers (such as RoPE `inv_freq`) directly on `densor:0`, run `initialize_weights()` (`transformers 5.x`) or `init_weights()` (`transformers 4.x`) without swallowing errors when buffers were materialized, and recompute RoPE `inv_freq` (`rope_init_fn` / `compute_default_rope_parameters`) if left unpopulated.
- Set `model.hf_device_map`, load optional `generation_config.json` via `GenerationConfig.from_pretrained` when `model.can_generate()`, and support `output_loading_info=True`.
- Reject unsupported runtime-only options (`quantization_config`, `load_in_4bit`, `load_in_8bit`, `gguf_file`, `use_safetensors=False`, `offload_folder`/`offload_state_dict`/`offload_buffers`, `state_dict=`, and PEFT `adapter_config.json` checkpoints) with clear `ValueError` messages.

### 3.2 Checkpoint files

- Local files, directories, `model.safetensors.index.json`, sequences of files, and HuggingFace repo ids are supported.
- Direct loading assumes checkpoint files exist on worker-local paths (true for local/LocalCluster workers and mirrored cache paths). Missing worker-local files surface a `WorkerError` and partial shards are cleaned up.

---

## 4. `accelerate` Integration

`enable_hf()` imports `accelerate` when installed and installs idempotent wrappers:

| Surface | Behavior |
| --- | --- |
| `accelerate.utils.modeling.normalize_device` (or equivalent) | Canonicalize densor specs to `"densor:0"`. |
| `accelerate.utils.modeling.set_module_tensor_to_device` | Accept densor device without forcing CPU; preserve parameter/buffer class, tied-parameter map, and `_is_hf_initialized`. |
| `accelerate.utils.modeling.get_max_memory` / `accelerate.utils.get_max_memory` | Accept `"densor"` / `"densor:0"` keys, resolve byte strings via accelerate's converter, order `"densor:0"` before `"cpu"`/`"disk"`, and use connected cluster aggregate capacity (Tier-0 + Tier-1 + Tier-2) when not explicitly provided. |
| `accelerate.big_modeling.dispatch_model` | Normalize densor map values and set `model.hf_device_map`. For an all-densor map, verify every parameter/buffer is non-`meta` and ensure the model is on `densor:0` (`.to("densor:0")` only if needed) without attaching CPU/disk offload hooks; reject mixed maps clearly. |
| `accelerate.utils.modeling.load_checkpoint_in_model` | When `device_map` targets densor and checkpoint resolves to safetensors, call `load_and_assign_into_model` directly (with resolved paths, single pass) so no shard is read into controller RAM, then return; apply tied-weight/buffer init consistent with the direct loader. Non-safetensors `.bin` checkpoints log a clear warning, fall back to the original loader (without swallowing validation errors), and ensure weights move to `densor:0`. |
| `accelerate.big_modeling.load_checkpoint_and_dispatch` | Normalize string `"densor:0"` (and `device_map="auto"` with densor-only `max_memory`) into a full device map and route through the patched `load_checkpoint_in_model` + `dispatch_model`, preserving checkpoint path/index/dtype/strict arguments. |

Wrapper ordering preserves original behavior for non-densor arguments and never raises from patching when accelerate internals differ across versions; optional hooks are feature-detected by attribute presence.

---

## 5. Concurrency, Error Propagation & Edge Cases

- `enable_hf()` is idempotent and protected by a process-wide lock; sentinel markers live on the wrapper functions.
- Patches only affect calls whose device specification targets densor; non-densor calls execute original code with unmodified arguments.
- Every direct load failure cleans up newly created `StorageEntry` records and best-effort `FREE`s worker shards (existing #12 invariant), propagating the original `ValueError`/`WorkerError`/`OSError`.
- Controller never receives tensor payload bytes during direct loading; only JSON headers and metadata RPCs are exchanged.
- Missing config/checkpoint files, duplicate tensor names, malformed headers, shape mismatches, and unsupported dtypes raise before or during dispatch with actionable errors.
- Missing non-persistent buffers and tied weights are handled after assignment; `model.eval()` is preserved.
- For accelerate direct loading, `strict=True` validates key coverage and raises on missing/unexpected keys; default `strict=False` reports key differences via logging/loading info consistent with HF/accelerate.

---

## 6. Backward Compatibility

- `import densor` does not import or patch `transformers`/`accelerate`.
- Existing `densor.load_safetensors`, `densor.prefetch`, `densor.load_and_assign_into_model`, `densor.from_pretrained`, and `install_transformers_from_pretrained_hook` signatures and behavior remain valid.
- Existing #12 tests, worker RPC protocol, and Tier-0/Tier-1/Tier-2 behavior are unchanged.
- New diagnostics fields are additive; legacy `--legacy-cpu-load` remains available for comparison.

---

## 7. Verification Plan

1. **Unit tests (`tests/test_hf_compat.py`, extended `tests/test_safetensors_tier2.py`):**
   - Device spec normalization for densor forms, invalid `densor:1`, mixed maps, accelerate `max_memory` keys.
   - `enable_hf()` idempotency, non-densor pass-through (kwargs unchanged), fake-module pytest/unittest coverage for accelerate wrappers without requiring HF in CI.
   - Direct-loader meta skeleton test with LocalCluster: assigned parameters are `densor` tensors, tied weights share storage, dtype cast preserves integer buffers, missing non-persistent buffer lives on `densor:0` (no CPU tensors), controller wire bytes remain metadata-only, failure cleans up shards.
   - Optional real `transformers`/`accelerate` integration test guarded by availability, exercising `AutoModelForCausalLM.from_pretrained(..., device_map="densor:0")` against a tiny local checkpoint and accelerate `load_checkpoint_and_dispatch`.
2. **Existing suites & static checks:** full pytest unit suite, `ruff check`, `ty check`.
3. **Diagnostics update (`scripts/diagnose_qwen.py`):** use `densor.enable_hf()` + standard `AutoModelForCausalLM.from_pretrained(..., device_map="densor:0")`, report truthful `device_map_probe.supported`, controller RSS, direct-loader flag, fallback counts, token parity, and worker leak check.
4. **Real Qwen rerun on `sofeikov@100.68.165.35`:** sync branch to `~/densor`, rebuild `densor._C` if `csrc/` changed, run against temporary 2-worker CUDA cluster via `DENSOR_WORKERS="cuda-w0=127.0.0.1:7711,cuda-w1=127.0.0.1:7712"` without touching `~/.densor/cluster.json`, clean up workers on exit. Verify:
   - `device_map_probe.supported == true`
   - `Qwen/Qwen2.5-0.5B`: `token_match_with_native_cuda == true`, `0` fallbacks, `leaked_workers_after_cleanup == []`, minimal controller RSS delta
   - `Qwen/Qwen4-35B-A3B-FP8`: `tiny_config_probe.forward_ok == true`
   - `enable_hf()` idempotency and non-densor pass-through.
5. **Docs audit:** update `README.md`, `docs/index.html`, `docs/architecture.html`, `docs/proof.html`, `docs/quickstart.html`, `docs/slides.html`, root `slides.html`, and `docs/assets/widgets.js` with measured results.

---

## 8. Implementation Notes & Measured Verification

- `densor/hf_compat.py` installs idempotent, `RLock`-protected patches (and restores them via `densor.disable_hf()`) on `transformers.PreTrainedModel.from_pretrained` (non-densor calls with unchanged args), `transformers.integrations.accelerate` (`get_max_memory`, `dispatch_model`), and `accelerate` (`accelerate.utils.modeling`, `accelerate.big_modeling`, `accelerate.hooks`, `accelerate.utils.operations`, `accelerate.utils.bnb`, plus `accelerate` / `accelerate.utils` re-exports) for `normalize_device`, `set_module_tensor_to_device`, `get_max_memory`, `dispatch_model`, `load_checkpoint_in_model`, and `load_checkpoint_and_dispatch`.
- `resolve_safetensors_paths` preserves HuggingFace cache snapshot symlink paths (only resolving the underlying file at open time), supports `subfolder` and `variant`, and rejects non-`.safetensors` local files.
- `_from_pretrained_direct` resolves config/checkpoint kwargs (`config`, `subfolder`, `variant`, `revision`, `cache_dir`, `local_files_only`, `token`, `trust_remote_code`, `dtype`/`torch_dtype`, `ignore_mismatched_sizes`, `output_loading_info`), loads weights directly on workers with floating-only dtype cast, reports missing/unexpected/mismatched keys, ties weights, initializes missing non-persistent buffers briefly on CPU, and migrates every remaining parameter/buffer to `densor:0` before returning.
- **Measured on `sofeikov@100.68.165.35`** (temporary 2-worker RTX 5070 Ti CUDA cluster via `DENSOR_WORKERS="cuda-w0=127.0.0.1:7711,cuda-w1=127.0.0.1:7712"`, `PyTorch 2.9.1+cu128`, `transformers 5.27.1`, `accelerate 1.16.0`; `~/.densor/cluster.json` untouched; workers cleaned up on exit):
  - Standard unmodified HF path `import densor; densor.enable_hf(); AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", device_map="densor:0", dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True)`:
    - `device_map_probe.supported == true` (`loader: "hf_auto_device_map_direct"`, `enable_hf: true`, `hf_hook_enabled: true`, `accelerate_patched: true`)
    - Load time `1.097 s`; controller RSS `795.8 → 796.9 MiB` (`+1.1 MiB`, peak `796.9 MiB`)
    - Prefill `965/965` native + decode `4,840/4,840` native (`0` fallbacks), `token_match_with_native_cuda == true` (`[358, 2776, 4460, 311, 990]`, `" I'm trying to use"`), `leaked_workers_after_cleanup == []`
  - `Qwen/Qwen4-35B-A3B-FP8` tiny-config probe: `tiny_config_probe.forward_ok == true`, `861/861` native ops (`0` fallbacks), `fp8_probe.densor_alloc_ok == true`, cached metadata `60.16 GB` / `64,361` tensors / `33` shards.
  - Synthetic tiny `Qwen2ForCausalLM` tests: standard `AutoModelForCausalLM.from_pretrained(..., device_map="densor:0")` and `accelerate.load_checkpoint_and_dispatch(model, dir, device_map="densor:0")` both produce all-`densor` parameters/buffers with matching tensor values; `enable_hf()` idempotency and non-densor pass-through verified.
  - **Large-model capacity proofs on the same 2-worker host (each worker constrained to `--vram-budget 4GiB --ram-budget 4GiB --nvme-budget 32GiB`):**
    - `Qwen/Qwen2.5-14B` (`29.54 GB` / `27.51 GiB`, 579 tensors, 8 shards): direct-loaded in `16.662 s`, controller RSS peak `770.8 MiB` (`+6.6 MiB` from `764.2 MiB`), `1,853/1,853` prefill + `3,760/3,760` decode native ops (`0` fallbacks), generated `" I am"` in `93.19 s` prefill / `89.98 s/token`, Tier-2 residency `14,046,556,160` bytes (`13.08 GiB`), `leaked_workers_after_cleanup == []`.
    - `Qwen/Qwen2.5-32B` (`65.53 GB` / `61.03 GiB`, 771 tensors, 17 shards — larger than the 16 GB GPU, the host's 30 GiB RAM, and the documented Mac's 32 GiB unified memory): direct-loaded in `86.088 s`, controller RSS `762.6 -> 769.0 MiB peak` (`+6.4 MiB`), `2,461/2,461` prefill + `2,464/2,464` decode native ops (`0` fallbacks), generated token `358` (`" I"`) in `207.31 s` prefill / `203.92 s/token`, Tier-2 residency `50,097,486,848` bytes (`46.66 GiB`) + Tier-1 `8,417,735,944` bytes (`7.84 GiB`), `leaked_workers_after_cleanup == []` (`--skip-native-baseline` used because the 61 GiB checkpoint cannot fit a single 16 GB GPU).
  - The 32B run exposed a Tier-2 `RLIMIT_NOFILE=1024` failure: `ShardStore._create_tier2_entry` kept both the Python backing handle and the `mmap` object open (~2 fds/tier2 shard). The backing handle is now closed immediately after `mmap()` on POSIX (mapping remains valid; one fd per `mmap` remains on CPython <3.13), with a regression test; remaining 10k+ tensor fd scaling is tracked in [#53](https://github.com/sofeikov/densor/issues/53).
  - Existing `tests/test_safetensors_tier2.py` direct loader/Tier-2 suite and new `tests/test_hf_compat.py` pass (`ruff check` clean).
