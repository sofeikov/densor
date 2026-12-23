# Quantized Checkpoints, PEFT/LoRA Adapters, Heterogeneous `device_map`, and Streamed Legacy `.bin` Loading

**Issue:** [#66](https://github.com/sofeikov/densor/issues/66)
**Target modules:** `densor/enums.py`, `densor/runtime/core.py`, `densor/hf_placement.py`, `densor/hf_quant.py`, `densor/hf_peft.py`, `densor/legacy_loader.py`, `densor/safetensors_loader.py`, `densor/hf_compat.py`, `densor/__init__.py`, tests, README/GitHub Pages docs

## 1. Problem and Motivation

PR #54 ([#23](https://github.com/sofeikov/densor/issues/23)) added direct meta-device `from_pretrained(..., device_map="densor:0")` loading by rejecting configurations it did not handle. Those fail-fast checks block real workloads:

- Quantized checkpoints such as `Qwen/Qwen4-35B-A3B-FP8` ([#51](https://github.com/sofeikov/densor/issues/51)), bitsandbytes 4-bit/8-bit, GPTQ, and AWQ fail before reading headers.
- PEFT/LoRA adapter directories containing `adapter_config.json` fail immediately instead of loading adapters onto the base model's workers.
- Mixed `device_map` dictionaries that split modules across `densor:0`, individual Densor workers, `cpu`, and `disk` offload fail with `ValueError`.
- Legacy PyTorch `.bin` checkpoints (`use_safetensors=False`) are rejected in `from_pretrained` and fall back to full controller-RAM materialization in `accelerate`.

This design removes those limits while keeping controller memory bounded during weight loading and preserving zero-leak cleanup on failure.

## 2. Public API and Canonical Enums

### 2.1 New Enums (`densor/enums.py`)

Four `StrEnum` types are added and exported from `densor`:

- `QuantMethod`: `fp8`, `fbgemm_fp8`, `compressed-tensors`, `bitsandbytes`, `gptq`, `awq`.
- `DeviceTargetKind`: `densor`, `densor_worker`, `cpu`, `disk`, `other`.
- `PeftType`: `LORA`.
- `CheckpointFormat`: `safetensors`, `legacy_bin`.

For example, `QuantMethod.FP8 == "fp8"` and `DeviceTargetKind.DENSOR_WORKER == "densor_worker"`.

### 2.2 Device Target Syntax

A device target in `device_map` or `max_memory` may be:

- `"densor"` or `"densor:0"` (or `torch.device("densor:0")`): unified virtual device sharded across all connected workers.
- `"densor:worker:<idx-or-name>"`: pins a module's tensors as a single unsharded tensor on one worker, resolved by integer index or worker name.
- `"cpu"`: standard host RAM placement.
- `"disk"`: lazy on-demand disk offload backed by `DensorDiskOffloadStore`.
- Local accelerators such as `"cuda:0"` or `"mps"`, or integer GPU indices normalized to `"cuda:<n>"`.

For example, a single `device_map` can place embeddings in RAM, pin two transformer blocks to separate workers, shard a third block across the whole cluster, and keep the LM head on disk:

```python
device_map = {
    "model.embed_tokens": "cpu",
    "model.layers.0": "densor:worker:0",
    "model.layers.1": "densor:worker:cuda-w1",
    "model.layers.2": "densor:0",
    "lm_head": "disk",
}
```

Invalid targets such as `"densor:1"`, `"meta"`, empty maps, or maps containing no Densor entry raise `ValueError`.

### 2.3 Top-Level Helpers

- `densor.load_lora_adapter(model, adapter_source, *, adapter_name="default", ...)`: attaches and streams a LoRA adapter onto a loaded Densor, CPU, or heterogeneous model. Works with or without `peft` installed.
- `densor.is_peft_enabled() -> bool`: reports whether `densor.enable_hf()` installed the optional `peft` compatibility hook.
- `densor.enable_hf()` installs `transformers`, `accelerate`, and (when present) `peft` hooks; `densor.disable_hf()` restores all of them.

## 3. Quantized Checkpoints (`densor/hf_quant.py`)

### 3.1 Spec Resolution

`resolve_quant_spec(config, kwargs)` inspects `kwargs["quantization_config"]`, `config.quantization_config`, `load_in_4bit`, and `load_in_8bit`. Conflicting `load_in_4bit=True` and `load_in_8bit=True` flags and unknown `quant_method` values raise `ValueError`.

Aliases map cleanly to canonical methods: `finegrained_fp8` maps to `QuantMethod.FP8`, `bnb` / `bitsandbytes_4bit` / `bitsandbytes_8bit` map to `QuantMethod.BITS_AND_BYTES`, and `gptq_marlin` maps to `QuantMethod.GPTQ`.

### 3.2 Densor-Native Quantized Modules

Each module uses pure PyTorch operations so it runs on `densor:0`, `densor:worker:*`, and `cpu` for 2-D and higher-rank inputs:

- **`DensorFP8Linear`**: stores `weight` (`float8_e4m3fn` or `float8_e5m2`), scale parameter (`weight_scale_inv` or `weight_scale`), optional `activation_scale`, and optional `bias`. Supports scalar, per-channel `(out, 1)`/`(out,)`, and 2-D block-wise `(ceil(out / bn), ceil(in / bk))` scales, slicing padded block tiles when dimensions are not multiples of `(bn, bk)`. Dequantization casts via `UnaryOp.CAST`, applies the broadcast scale with `BinaryOp.MUL`, and runs `F.linear`, staying native under `densor.strict("error")`.
- **`DensorFP8Embedding`**: supports `modules_to_convert` FP8 embeddings (such as `ple.ple_embedding.ngram_embedding` in `Qwen/Qwen4-35B-A3B-FP8`). It looks up FP8 rows and multiplies by the matching `weight_scale_inv` values.
- **`DensorBNB8bitLinear`**: stores `weight` (`int8`, `[out, in]`), `SCB` (`float32`, `[out]`), and optional `bias`. Forward computes `weight.to(compute_dtype) * (SCB.to(compute_dtype).unsqueeze(1) / 127.0)` and runs `F.linear`.
- **`DensorBNB4bitLinear`**: stores packed `weight` (`uint8`, two 4-bit nibbles per byte: high nibble for even elements, low nibble for odd elements), `weight_absmax` (`float32` or `uint8` for double quantization), `weight_quant_map` (`float32`, `[16]`), optional nested quantization tensors, optional `weight_quant_state` (UTF-8 JSON metadata stored as `uint8`), and optional `bias`. Forward unpacks nibbles, performs table lookup against the standard NF4 or FP4 codebook, applies single or double absmax scaling, reshapes to `[out, in]`, and runs `F.linear`.
- **`DensorGPTQLinear`**: stores `qweight` (`int32`, `[in // pack_factor, out]`), `qzeros` (`int32`, `[num_groups, out // pack_factor]`), `scales` (`[num_groups, out]`), optional `g_idx` (`int32`, `[in]`), and optional `bias`. Supports 2-bit, 4-bit, and 8-bit layouts, GPTQ v1 (`zeros = unpacked + 1`), GPTQ v2 (`zeros = unpacked`), and `g_idx` input-channel permutation.
- **`DensorAWQLinear`**: stores `qweight`, `qzeros`, `scales`, and optional `bias`. Supports both `gemm` (4-bit interleaved order `[0, 2, 4, 6, 1, 3, 5, 7]`, no `+1` offset on `qzeros`) and `gemv` layouts.

For example, a pre-quantized FP8 block-wise layer in `Qwen/Qwen4-35B-A3B-FP8` has `weight` shaped `(out, in)` in `float8_e4m3fn` and `weight_scale_inv` shaped `(ceil(out / 128), ceil(in / 128))` in `float32`. `prepare_model_for_quantization` reads only tensor headers to replace that `nn.Linear` with `DensorFP8Linear` and marks `weight_scale_inv` in `keep_dtype_keys` so `dtype=torch.bfloat16` does not cast the scale tensor.

### 3.3 Pre-Quantized vs. On-the-Fly Loading

When checkpoint headers already contain quantized tensors (`weight_scale_inv`, `SCB`, `weight.absmax`, `qweight`), weights stream directly into the matching `Densor*Linear` module. When `load_in_8bit=True`, `load_in_4bit=True`, or a quantization config is passed over a full-precision checkpoint, each target module is quantized one tensor at a time during loading using `quantize_linear_to_bnb8` or `quantize_linear_to_bnb4` (or FP8 cast/scale) without holding the full model in RAM.

## 4. PEFT / LoRA Adapters (`densor/hf_peft.py`)

### 4.1 Detection and Configuration

`is_peft_adapter_source` checks for `adapter_config.json` in a local directory, subfolder, or cached HuggingFace snapshot. `load_adapter_config` validates `peft_type == "LORA"` and parses `base_model_name_or_path`, `r`, `lora_alpha`, `lora_dropout`, `target_modules` (list, regex, or `"all-linear"`), `modules_to_save`, `bias`, `fan_in_fan_out`, `use_rslora`, `rank_pattern`, and `alpha_pattern`. Unsupported PEFT types raise `ValueError`.

### 4.2 Adapter Modules and Placement Routing

`DensorLoraLinear` wraps `nn.Linear` and all `Densor*Linear` quantized layers (QLoRA). `DensorLoraEmbedding` wraps `nn.Embedding` and `DensorFP8Embedding`. Each wrapper tracks multiple named adapters (`lora_A`, `lora_B`, `lora_dropout`, `scaling`, `active_adapters`, `merged_adapters`).

Forward computes:

```text
out = base_layer(x) + sum(scaling[a] * lora_B[a](lora_A[a](dropout[a](x))))
```

For each adapted module, `load_lora_adapter` resolves placement from `device_map`, `model.hf_device_map`, or the base parameter's device and `RUNTIME.get_tensor_worker_idx(base_weight)`. If `model.layers.0.q_proj` is pinned to `densor:worker:0`, its `lora_A` and `lora_B` tensors are pinned to `densor:worker:0` via `load_safetensors(..., key_worker_map=...)`.

Key normalization handles standard PEFT layouts (`base_model.model.<mod>.lora_A.weight`, `base_model.model.<mod>.lora_A.<adapter>.weight`, `<mod>.lora_A.weight`, and `modules_to_save`). Module names get the renames of transformers 5 ([checkpoint-conversion.md](checkpoint-conversion.md)). Adapter tensors that the model cannot use are in a warning and in `unexpected_keys`; if the model can use none of them, the load raises `ValueError`. `merge()` and `unmerge()` work on standard `nn.Linear` layers and raise `ValueError` on quantized base layers.

The loader attaches helper attributes and methods to the model: `peft_config`, `active_adapters`, `set_adapter(name)`, `enable_adapters()`, `disable_adapters()`, `load_adapter(path, adapter_name=...)`, and `merge_and_unload()`.

### 4.3 Optional `peft` Hook

When `peft` is installed, `densor.enable_hf()` patches `peft.PeftModel.from_pretrained` and `peft.auto._BaseAutoPeftModel.from_pretrained`. Calls targeting Densor base models or Densor `device_map` specs route through `load_lora_adapter` / `load_peft_from_pretrained`. Non-Densor calls pass through unchanged. `densor.disable_hf()` restores the original functions.

## 5. Heterogeneous `device_map` and Disk Offload (`densor/hf_placement.py`, `densor/runtime/core.py`)

### 5.1 Single-Worker Pinning

`DensorRuntime._plan_shards(shape, *, worker_idx=None)` accepts an optional `worker_idx`. When set, it validates `0 <= worker_idx < len(cluster.workers)` and returns a single `ShardSpec` covering `[0, shape[0])` on that worker. `_register_entry` and `_wrap_shards` record `placement=f"Worker({worker_name})"` instead of `"Shard(dim=0)"`.

`DensorRuntime.get_tensor_worker_idx(tensor)` returns the pinned integer worker index for single-worker-pinned tensors and `None` otherwise.

### 5.2 Prefix Matching and `auto` Map Inference

`resolve_key_target(key, normalized_map)` uses longest module-prefix matching (exact key or `prefix + "."`, falling back to `""`).

For `device_map="auto"`, `"balanced"`, `"balanced_low_0"`, or `"sequential"` paired with mixed `max_memory` (for example `{"densor:0": "2GiB", "cpu": "1GiB", "disk": "8GiB"}`), `infer_heterogeneous_device_map(model, max_memory)` estimates per-block byte sizes from the meta skeleton and greedily assigns blocks across Densor targets first, then `cpu`, then `disk`.

### 5.3 Disk Offload Store

`DensorDiskOffloadStore` handles `"disk"`-offloaded tensors in two modes:

1. **Zero-copy safetensors reference:** records `(path, ckpt_key, shape, dtype)` and loads on demand via `safe_open(..., framework="pt", device="cpu")`.
2. **Materialized offload folder:** stores tensors via `safetensors.torch.save_file` inside `offload_folder` (or a managed temporary directory removed on `close()` / garbage collection). Used for legacy `.bin`, remote checkpoints, on-the-fly quantized tensors, and `accelerate.dispatch_model(..., offload_dir=...)`.

### 5.4 Execution Hooks and Tied Weights

`DensorDeviceAlignHook` registers forward pre-hooks and post-hooks on modules whose target device differs from their parent or equals `"disk"`:

- **Pre-hook:** materializes `"disk"` module parameters (and buffers when `offload_buffers=True`) onto `execution_device` (`main_device`, defaulting to `"densor:0"` or the first non-CPU/disk target), and recursively moves tensor inputs in `args`/`kwargs` (respecting `skip_keys`) to `execution_device`.
- **Post-hook:** restores `"disk"` module tensors to `meta` placeholders with identical shape and dtype, then calls `RUNTIME.sweep_freed()` when `execution_device.type == "densor"` so worker shards are released immediately.

If tied weights live on different devices (for example `embed_tokens` on `cpu` and `lm_head` on `densor:0`), the secondary module receives a copy on its own target device instead of a cross-device pointer. Re-dispatching removes previous `_densor_device_hook` handles cleanly.

## 6. Safe Streamed Legacy `.bin` Loading (`densor/legacy_loader.py`)

`resolve_legacy_checkpoint_paths` resolves single `.bin`/`.pt`/`.pth` files, `pytorch_model.bin.index.json` (plus variant names, enforcing the same path-traversal checks as safetensors indexes), directories (ignoring `optimizer.bin`, `scheduler.bin`, and `training_args.bin`), and HuggingFace repo IDs.

For PyTorch zip archives (`zipfile.is_zipfile`):

- `inspect_legacy_checkpoint` parses `<prefix>/data.pkl` with `_SafeMetadataUnpickler`, which allowlists only `collections.OrderedDict`, `torch._utils._rebuild_tensor_v2`, `torch._utils._rebuild_tensor`, `torch._utils._rebuild_parameter`, `torch.Size`, `torch.*Storage`, `builtins.tuple`, `builtins.set`, `builtins.frozenset`, and `builtins.slice`. Any other global raises `ValueError` without executing code.
- `persistent_load` returns a lightweight `_LazyZipStorageRef` without reading tensor payload bytes.
- For `ZIP_STORED` contiguous tensors, the inspector parses the 30-byte local file header (`PK\x03\x04`) to record `data_file_offset`, letting `stream_load_legacy_checkpoint` read only each worker's dim-0 byte range using `seek` and `read`.

For non-zip legacy pickle files, loading falls back to shard-by-shard `torch.load(..., map_location="cpu", weights_only=True)`.

Each tensor routes immediately to its target (`DENSOR`, `DENSOR_WORKER`, `CPU`, `DISK`, or `OTHER`). For Densor targets, each shard is cast if needed (respecting `keep_dtype_patterns` and `FP8_DTYPES`), sent via `RpcCommand.PUT`, and dropped from controller memory before reading the next slice.

## 7. Concurrency, Error Propagation, and Backward Compatibility

- **Zero-leak invariant:** any failure during header inspection, quantization, state assignment, adapter loading, finalization, or legacy streaming frees newly created worker shards, removes orphaned `RUNTIME._storages` entries, and closes any temporary `DensorDiskOffloadStore` directory.
- **No unexpected CPU materialization:** unsupported options that still fail fast (`state_dict=`, `gguf_file=`, `weight_conversions=`, and `_checkpoint_conversion_mapping` when transformers has no mapping table) raise `ValueError` before allocating shards.
- **Backward compatibility:**
  - `import densor` does not import or patch `transformers`, `accelerate`, or `peft`.
  - Uniform `device_map="densor:0"` takes the existing direct safetensors path with no forward hooks attached.
  - Existing `canonical_densor_device`, `load_safetensors`, `load_and_assign_into_model`, `prefetch`, `from_pretrained`, and `densor.judge` signatures remain compatible.
  - No `csrc/` or `setup.py` changes are required.

## 8. Edge Cases

- **Non-divisible FP8 blocks:** when `out_features` or `in_features` is not divisible by `block_size`, the expanded scale tensor is sliced to `[out_features, in_features]`.
- **Quantized `dtype=` casts:** scale tensors (`weight_scale_inv`, `weight_scale`, `scales`, `SCB`, `weight_absmax`, `weight_quant_map`, `weight_nested_absmax`, `weight_nested_quant_map`, `activation_scale`) and integer packed weights are excluded from floating-point target dtype casts.
- **Disk-offloaded missing check:** parameters legitimately assigned to `"disk"` remain on `meta` at rest and do not trigger the uninitialized-meta `RuntimeError`.
- **Malformed/malicious legacy `.bin`:** non-allowlisted pickle globals raise `ValueError` before touching tensor data; index path traversal raises `ValueError`.
- **Worker-pinned tensors out of range:** `"densor:worker:99"` or `"densor:worker:unknown"` raises `ValueError` clearly.

## 9. Verification Plan

1. Unit and `LocalCluster` integration tests in `tests/test_hf_compat.py` and `tests/test_hf_followups.py`:
   - Quantized FP8 (per-tensor, block-wise, `modules_to_not_convert`, `modules_to_convert` embedding, zero fallback under `densor.strict("error")`), bitsandbytes 8-bit & 4-bit (NF4, FP4, double quant, pre-quantized and on-the-fly), GPTQ (v1, v2, `g_idx`), and AWQ (`gemm`, `gemv`).
   - PEFT/LoRA loading via `from_pretrained` and `load_lora_adapter`, QLoRA over quantized base layers, multi-adapter switching/merge, heterogeneous worker parameter routing, and fake `peft` hook installation/restore.
   - Heterogeneous `device_map` mixing `cpu`, `densor:worker:0`, `densor:worker:1`, `densor:0`, and `disk` (verifying shard placement, lazy disk materialize/free, cross-device tied weights, `device_map="auto"` with mixed `max_memory`, `accelerate` hooks, and zero shard leaks on error).
   - Legacy `.bin` single/sharded streamed loading, `ZIP_STORED` byte-range reads, heterogeneous/disk/quantized/LoRA `.bin` loads, malicious pickle rejection, index traversal rejection, and zero shard leaks.
2. Static checks and test suites: `ruff check`, `ty check`, and `pytest -n 3` (local) plus full GitHub Actions CI (`lint`, `linux-unit`, `linux-judge`, `macos-unit`, `macos-judge`).
3. Optional remote x86 check with `transformers 5.27.1` and `accelerate 1.16.0` on a temporary 2-worker cluster for tiny synthetic `Qwen2ForCausalLM` checkpoints across FP8, LoRA, heterogeneous `device_map`, and `use_safetensors=False`.
4. Full README and GitHub Pages audit (`README.md`, `docs/index.html`, `docs/architecture.html`, `docs/proof.html`, `docs/quickstart.html`, `docs/slides.html`, `slides.html`, and `docs/assets/widgets.js`).

## 10. Measured Verification

Verified on `sofeikov@100.68.165.35` (`PyTorch 2.9.1+cu128`, `transformers 5.27.1`, `accelerate 1.16.0`, 2-worker `LocalCluster`, `~/.densor/cluster.json` untouched) using a synthetic tiny `Qwen2ForCausalLM` (`vocab_size=32`, `hidden_size=8`, `intermediate_size=16`, 1 layer):

- Pre-quantized block-wise FP8 (`weight_block_size=[4, 4]`, `modules_to_not_convert=["lm_head"]`) via `AutoModelForCausalLM.from_pretrained(..., device_map="densor:0")`: `cosine_similarity = 0.999988` vs unquantized reference.
- PEFT/LoRA adapter (`r=2`, `lora_alpha=4`, `target_modules=["q_proj"]`) via `Qwen2ForCausalLM.from_pretrained(adapter_dir, device_map="densor:0")`: `DensorLoraLinear` attached with `max_delta = 0.000015`.
- Heterogeneous `device_map` (`model.embed_tokens: "cpu"`, `model.layers.0: "densor:worker:0"`, `model.rotary_emb: "densor:0"`, `model.norm: "densor:0"`, `lm_head: "disk"`): `max_diff = 0.000000` vs reference, `lm_head.weight` returned to `meta` after forward, and worker pinning verified.
- Legacy `.bin` checkpoint (`use_safetensors=False`) via `AutoModelForCausalLM.from_pretrained(..., device_map="densor:0", use_safetensors=False)`: `max_diff = 0.000000` vs reference.
- Teardown: `leaked_shards = 0` across both workers.

Note: `transformers.AutoModelForCausalLM.from_pretrained` resolves `AutoConfig` before calling `PreTrainedModel.from_pretrained`, so adapter directories without `config.json` should be loaded through the concrete model class (`Qwen2ForCausalLM.from_pretrained`), `densor.load_lora_adapter(base_model, adapter_dir)`, `PeftModel.from_pretrained`, or `AutoPeftModelForCausalLM.from_pretrained`.

In CI, `densor/runtime/ops_llm.py` sums multi-worker `VOCAB_PARTIAL` FP8 embedding results in `float32` before casting back to the FP8 dtype to avoid PyTorch's missing `add_stub` kernel for `Float8_e4m3fn`.
