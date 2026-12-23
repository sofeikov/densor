# Densor

**One PyTorch device. Two machines' GPUs. Even `nvidia-smi` believes it.**

[![PyTorch PrivateUse1](https://img.shields.io/badge/PyTorch-PrivateUse1%20Backend-ee4c2c?style=flat-square&logo=pytorch)](https://sofeikov.github.io/densor/architecture.html)
[![CUDA + Apple MPS](https://img.shields.io/badge/GPUs-CUDA%2013.2%20%2B%20Apple%20MPS-76b900?style=flat-square)](https://sofeikov.github.io/densor/proof.html)
[![NVML Shim](https://img.shields.io/badge/nvidia--smi-Unmodified%20Binary%20Shim-38bdf8?style=flat-square)](https://sofeikov.github.io/densor/nvml-shim.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-a78bfa?style=flat-square)](LICENSE)

> **Documentation:** [sofeikov.github.io/densor](https://sofeikov.github.io/densor/) · **Interactive 5-Slide Deck:** [sofeikov.github.io/densor/slides.html](https://sofeikov.github.io/densor/slides.html)

Densor is a native PyTorch C++ `PrivateUse1` backend + userspace NVML proxy that fuses an **Ubuntu NVIDIA RTX 5070 Ti (CUDA 13.2)** and a **macOS Apple Silicon M1 Pro (MPS)** over TCP into a single addressable PyTorch accelerator: **`torch.device("densor:0")`** (**41,863 MiB** unified VRAM pool).

No `torchrun`. No SPMD boilerplate. No rewriting your model. Just allocate a tensor on `densor:0` from *either* machine and watch both GPUs light up at the same time.

---

## What It Feels Like

### 1. Write normal PyTorch (on Mac OR Linux)

```python
import torch
import densor  # registers PrivateUse1 as "densor"

# 1 GiB allocation -> 512 MiB RTX 5070 Ti + 512 MiB Apple MPS
x = torch.randn(16384, 16384, device="densor:0")

# Or make every bare tensor allocation distributed
with densor.default():
    t = torch.tensor([1.0, 2.0, 3.0, 4.0])  # densor:0

# Standard nn.Module + Autograd just work
lin = torch.nn.Linear(64, 32).to("densor:0")
loss = (lin(a).relu() * 1.5).sum()
loss.backward()
```

### 2. Watch real `/usr/bin/nvidia-smi` on Ubuntu (and `densor-smi` on macOS)

Allocating **32 GiB** across an **Ubuntu RTX 5070 Ti (16 GiB VRAM + 23.5 GiB Tier-1 pinned DDR5)** and a **Mac M1 Pro (25.5 GiB MPS)** automatically spills 4 GiB to pinned host RAM once CUDA passes its Tier-0 budget, while `/usr/bin/nvidia-smi` displays the unified **65,362 MiB (63.8 GiB)** pool live:

```text
Sun Dec 13 19:31:47 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 595.112.07             Driver Version: 595.112.07     CUDA Version: 13.2     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 5070 Ti     Off |   00000000:01:00.0  On |                  N/A |
|  0%   39C    P1             51W /  300W |   12945MiB /  16303MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
|   1  Densor Unified (CUDA+MPS)      On  |   00000000:DE:00.0 Off |                  N/A |
| N/A   N/A    P0            N/A  /  N/A  |   32777MiB /  65362MiB |     10%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A            5742      G   /usr/bin/gnome-shell                    249MiB |
|    0   N/A  N/A            6024      G   /usr/bin/Xwayland                         4MiB |
|    0   N/A  N/A            6777    C+G   ...88185955192 --disable-logging         27MiB |
|    0   N/A  N/A          125064      C   ...eikov/densor/.venv/bin/python      12556MiB |
+-----------------------------------------------------------------------------------------+
```

```text
Sun Dec 13 19:31:48 2026                                                                   
+-----------------------------------------------------------------------------------------+
| DENSOR-SMI 0.1.0    Device: densor:0    Mode: CLUSTER (2/2 online)                      |
+-----------------------------------------+------------------------+----------------------+
| Idx  Device / Worker            Backend | Tier-0 VRAM (Used/Tot) |  Tier-1 RAM / Status |
|      Endpoint / Shards                  |  Alloc / Driver Detail | Util / Evict / State |
+=========================================+========================+======================+
|   0  NVIDIA GeForce RTX 5070 Ti    CUDA |    12288MiB / 16303MiB |   4096MiB / 23500MiB |
|      ubuntu-rtx5070ti (100.68.1... sh:8 |      pt:12.0G sh:16.0G |       0% ev:2 ONLINE |
+-----------------------------------------+------------------------+----------------------+
|   1  Apple M1 Pro (MPS)             MPS |    16392MiB / 25559MiB |        Unified (MPS) |
|      mac-mps (127.0.0.1:7702)      sh:8 |     mps:16.0G io:1164M |          64%  ONLINE |
+-----------------------------------------+------------------------+----------------------+
|   *  Densor Unified (densor:0)  UNIFIED |    28680MiB / 41862MiB |   4096MiB / 23500MiB |
|      2/2 nodes, 16 shards               | Pool:32.0GiB / 63.8GiB |       64% ev:2 50.1% |
+-----------------------------------------+------------------------+----------------------+
| Host: Apple M1 Pro (14c GPU) | Host RAM: 22259MiB / 32768MiB | IOAccel: 1164M           |
+-----------------------------------------------------------------------------------------+
```

---

## Why Densor Exists

Most distributed tensor systems force you into **homogeneous Linux + NCCL + SPMD (`torchrun`)** and treat your laptop's Apple Silicon GPU as if it doesn't exist.

Densor flips the constraint: **what if you stop caring about network bandwidth and optimize 100% for developer UX?**

- **True Heterogeneous Bridging:** Runs simultaneously across `macOS arm64` (`torch 2.8.0` + Metal MPS) and `Ubuntu x86_64` (`torch 2.9.1+cu128` + NVIDIA CUDA) — different OSes, CPU architectures, GPU vendors, and PyTorch minor versions.
- **First-Class PyTorch Device (`PrivateUse1`):** Not a fragile Python `Tensor` subclass wrapper. `x.device` is literally `device(type='densor', index=0)`, `model.to("densor")` works natively, and PyTorch's C++ autograd engine records and dispatches `backward()` automatically.
- **100% Op Coverage + Native LLM, MoE, FP8 & Conv Core Ops:** Elementwise math, comparisons (`eq`/`ne`/`lt`/`le`/`gt`/`ge`), bitwise & modulo ops (`bitwise_not`/`and`/`or`/`xor`, `remainder`, `floor_divide`), `clamp`/`clamp_min`/`clamp_max`, `floor`/`ceil`/`round`/`trunc`, `expm1`, `reciprocal`, `pow`, `maximum`/`minimum`, logical ops, `softplus`, `leaky_relu`, `sign`, `masked_fill_`, reductions (`var`/`std`, `sum`, `mean`, `amax`, `amin`, `max(dim)`, `min(dim)`, `all`, `any`, `argmax`, `argmin`), `topk`, `sort`, `histc`, `arange`, `cumsum`, `cummax`, `gather`, `scatter`, `scatter_add`, `searchsorted`, `mm`/`addmm` (including transposed-`A` partial weight grads and sliced `out_view`), expert-parallel `_grouped_mm`, `Float8_e4m3fn`/`Float8_e5m2` + `_scaled_mm`, `bmm`, `linalg_solve_triangular`, `PrivateUse1` `convolution_overrideable`/`convolution_backward_overrideable` (1D/2D/3D & transposed), shard-preserving views + strided `out_view` `.out` overloads (`view`, `unfold`, `slice`, `select`, `permute`, `transpose`, `cat`, `index_select`, `index`, `_index_put_impl_`, `index_copy`), `embedding` (+ backward), `native_layer_norm`, `rms_norm`, batch and group norm, `upsample_nearest`, `baddbmm`, `_softmax`/`_log_softmax`, `scaled_dot_product_attention` (batch- & head-sharded with zero cross-node comm), `nll_loss`/`cross_entropy`, and `AdamW`/`_fused_adamw_` run natively in parallel across CUDA & MPS VRAM (with FP8 transparently stored/cast on CPU and dequantized to Metal `mm` on MPS). Pooling, resizing, Fourier transforms, and about 100 other operations run on the workers by their name. All other ATen ops transparently route through a schema-aware CPU fallback, and `densor.strict("error" | "warn" | "off")` catches any unexpected fallback immediately.
- **Zero-Leak C++ Deleter & Crash-Safe Session Leases:** `DensorAllocator` returns opaque `DensorStorageMeta*` handles; when Python or autograd drops a tensor, the C++ deleter queues its ID for batched `FREE` RPCs across every GPU. Freed blocks stay in the worker's allocator for reuse and return to the driver after about one idle second, or at once with `densor.empty_cache()`. If a controller is `SIGKILL`ed or disconnects, a 3s `HEARTBEAT` session-lease GC (`REGISTER_SESSION` with 15s default TTL, or immediate `ephemeral=True` TCP disconnect reaping) automatically frees orphaned shards and empties VRAM caches. Several programs can use one worker at the same time: each controller starts its shard IDs at a random number, so they do not overwrite each other.
- **Pre-`densord` RPC Auth & Safe Non-Loopback Defaults:** Workers support optional shared-token frame-0 `AUTH` verification (`--auth-token` / `DENSOR_AUTH_TOKEN`, constant-time `hmac.compare_digest`, matched by `densor.connect(..., auth_token=...)` / `DENSOR_AUTH_TOKEN` / per-endpoint JSON `auth_token`) before `densord` mTLS lands (`#15`). Non-loopback binds without `--allowed-load-roots` fail closed on `LOAD_SHARDS` filesystem reads unless `--allow-unrestricted-load-roots` (`DENSOR_ALLOW_UNRESTRICTED_LOAD_ROOTS`) is explicitly passed, and emit clear startup warnings. See [docs/design/0069-worker-rpc-auth-and-safe-load-roots.md](docs/design/0069-worker-rpc-auth-and-safe-load-roots.md).
- **Single-Command Diagnostics (`densor doctor`):** Run `densor doctor` (or `densor-doctor`, `python -m densor doctor`, `densor.doctor()`) to verify local GPU/PyTorch, `densor._C` PrivateUse1 ABI & `densor._net` transport integrity, mTLS certificates & RPC auth posture, worker reachability, TCP RTT + `PUT`/`GET` throughput, local and remote Tier-1 DMA bandwidth (`BENCH_DMA` RPC), and Linux `nvml_shim` driver symbol parity + `densor-smi -L` in `< 3s` with exact remediation commands. See [docs/design/0025-doctor-diagnostics-cli.md](docs/design/0025-doctor-diagnostics-cli.md).
- **Auto-Reconnect, Graceful Node Degradation & Supervised Tunnel (`#24`):** OS TCP keepalive, bounded `connect_timeout` / `probe_timeout` (separate from the 60s compute RPC timeout), a separate control connection for heartbeats and probes (so a worker that is busy with a long operation stays `ONLINE`), exponential backoff with jitter, and non-blocking `WorkerStatus.DEGRADED` reporting prevent `densor.cluster_info()`, `densor-smi`, `nvml_shim/state_updater.py`, and `densor-dashboard` from hanging when a laptop sleeps or Wi-Fi drops. New allocations schedule on surviving online workers, `densor.reconnect()` and wake-triggered UDP/Tailscale rejoin beacons hot-rejoin workers with automatic session re-registration and P2P mesh reconfiguration, and `densor tunnel` supervises the SSH reverse tunnel inside `scripts/start_cluster.sh`. See [docs/design/0024-laptop-sleep-reconnect-and-degradation.md](docs/design/0024-laptop-sleep-reconnect-and-degradation.md).
- **Tier-0 VRAM ↔ Tier-1 Pinned Host RAM Unified Memory:** `ShardStore` in `densor/worker/store.py` automatically spills untouched shards from discrete CUDA VRAM (default budget: free memory at start minus 384 MiB, at least 85% of the card) to page-locked DDR5 host RAM (75% host RAM default, e.g., 48 GiB on a 64 GiB Ubuntu host — skipped on Apple Silicon MPS since macOS already uses unified memory) via bulk `non_blocking=True` DMA, recovers from `torch.OutOfMemoryError`, and routes oversized (> VRAM) shards directly to Tier-1 CPU — expanding the pooled `densor:0` capacity to ~90 GiB and giving `AdamW` automatic ZeRO-Offload with zero user config. The worker takes the exact size of each shard and leaves 2 GiB of host RAM free for other programs (`--ram-reserve`, or `DENSOR_CUDA_RAM_RESERVE` for `scripts/start_cluster.sh`); a model part that does not fit stops with a clear `HostMemoryError`. See [docs/design/unified-tiered-memory.md](docs/design/unified-tiered-memory.md) and [docs/design/host-memory-limits.md](docs/design/host-memory-limits.md).
- **Models Larger Than the GPU:** The worker evicts the shard whose next use is the farthest away, and keeps the host RAM bytes of a promoted shard. A weight that did not change then leaves the GPU without a copy. `Qwen3-14B` (28 GB) on one 16 GB RTX needs 22 s for 32 new tokens, against 89 s before and 39 s in plain PyTorch with CPU offload. This needs no setting. See [docs/design/oversized-models.md](docs/design/oversized-models.md).
- **Direct Parallel `safetensors` Loading, HTTP Range, P2P Scatter & Tier-2 NVMe `mmap`:** `densor.load_safetensors(...)` / `densor.from_pretrained(...)` parses only the tiny JSON header on the controller (locally or via HTTP Range, with no full-file mmap), plans dim-0 row slices, and instructs each worker to read only its assigned rows into Tier-0/Tier-1/Tier-2 via `LOAD_SHARDS` (preserving FP8 and non-float dtypes during `dtype=` casts). Remote `http://`/`https://` URLs, `s3://` URIs (lazy `boto3` presigning), and uncached HuggingFace repo IDs (`HfApi.list_repo_files` + `hf_hub_url`) stream only each worker's byte range via coalesced, parallel HTTP Range requests (`--allowed-http-hosts` / `DENSOR_ALLOWED_HTTP_HOSTS`, cross-origin redirect auth stripping, metadata-IP blocking, streams that continue at the same byte after a broken connection, and bounded chunk streaming for oversized shards). Local-only checkpoints missing on remote workers default to `scatter="auto"`, using donor-worker P2P scatter (0 controller payload bytes when one worker has the file) or seed-worker P2P scatter (bounded `PUT` waves to one seed worker + parallel `SEND_SHARD`/`RECV_SHARD` fanout; `scatter="controller"` preserves legacy single-slice `PUT` streaming). Optional `--nvme-cache-dir` / `DENSOR_NVME_CACHE_DIR` adds a third `mmap`-backed NVMe tier (`--nvme-budget` / `DENSOR_NVME_BUDGET`, including Tier-2-only mode with `--ram-budget 0`) backed by a shared arena pool (`--nvme-arena-bytes` / `DENSOR_NVME_ARENA_BYTES`, default `256 MiB`, capped by `nvme_budget`, using `trackfd=False` on POSIX Python 3.13+ and raising low `RLIMIT_NOFILE` soft limits at worker startup) so 10,000+ tensor checkpoints keep open file descriptors and `mmap` counts bounded, with spill of the shard that is needed last, sparse oversized allocations, `PREFETCH` async read-ahead into Tier-1, and `GET`/`GET_SLICE` inspection without full materialization. See [docs/design/issue-12-direct-safetensors-tier2-nvme.md](docs/design/issue-12-direct-safetensors-tier2-nvme.md), [docs/design/0053-tier2-nvme-fd-bound.md](docs/design/0053-tier2-nvme-fd-bound.md), and [docs/design/0067-multihost-safetensors-http-range-and-p2p-scatter.md](docs/design/0067-multihost-safetensors-http-range-and-p2p-scatter.md).
- **Recurrent and Transformer Layers, Copies, and Autocast:** `nn.LSTM`, `nn.GRU`, `nn.MultiheadAttention`, and `nn.TransformerEncoder` run on the workers and give the CPU result. `copy.deepcopy` copies a densor tensor or model on the workers. `torch.autocast("densor", dtype=torch.bfloat16)` runs products in 16 bits, and losses and `softmax` in `float32`. See [the design](docs/design/more-model-families.md).
- **Operations of Image, Speech, and Video Models:** Pooling, resizing, `grid_sample`, Fourier transforms, norms, and about 100 other operations run on the workers through one command with a fixed list of names. Complex numbers (`complex64`, `complex128`, `view_as_complex`, `polar`, `conj`) work on all workers; an MPS device has no `complex128`. See [the design](docs/design/operations-by-name.md).
- **Direct Calls of Pinned Models:** `model(**inputs)` keeps the new tensors of a pinned model whole on the worker of the current layers, as `densor.generate` does. Module outputs keep their class between devices, and a layer that the checkpoint leaves out gets new values with a warning. See [the design](docs/design/pinned-model-calls.md).
- **Tested with Real Checkpoints:** `scripts/check_models.py` runs 27 checkpoints for text, images, speech, video, time series, and generation of images and video on densor, and compares each result with plain PyTorch. 26 of them pass, and one speech model gives the same text with a larger error inside its encoder. `Qwen3-14B` (28 GB) does not fit on the 16 GB RTX: 32 new tokens take 5.2 s split over the RTX and a Mac, 22 s on the RTX alone, and 39 s in plain PyTorch with CPU offload. The table is in [docs/reports/checkpoint-compatibility.md](docs/reports/checkpoint-compatibility.md), and the method is in [the design](docs/design/checkpoint-compatibility.md).
- **Unmodified HuggingFace `device_map`, Quantized Checkpoints, PEFT/LoRA & Streamed Legacy `.bin`:** `densor.enable_hf()` installs idempotent `transformers` / `accelerate` / `peft` compatibility hooks (`densor.disable_hf()` restores them; non-densor calls pass through untouched). Beyond uniform `device_map="densor:0"` (`Qwen/Qwen2.5-0.5B`: **1.097 s**, controller RSS **795.8 → 796.9 MiB (+1.1 MiB)**, `965/965` prefill + `4,840/4,840` decode native ops, `0` fallbacks, exact `cuda:0` token parity, `0` leaked workers), `#66` adds:
  - **Quantized checkpoints (`quantization_config`, `load_in_4bit`, `load_in_8bit`):** Densor-native `DensorFP8Linear`/`DensorFP8Embedding` (per-tensor, per-channel, and 2-D block scales including `weight_scale_inv`, zero fallback under `densor.strict("error")`), `DensorBNB8bitLinear`, `DensorBNB4bitLinear` (NF4/FP4 + double quant, pre-quantized & on-the-fly), `DensorGPTQLinear` (2/4/8-bit v1/v2 + `g_idx`), and `DensorAWQLinear` (`gemm`/`gemv`). A format that densor has no layers for, such as `mxfp4` of `gpt-oss-20b`, becomes plain weights during the load if `transformers` has the steps for it. The model then needs the memory of the plain weights.
  - **PEFT / LoRA & QLoRA adapters:** `densor.load_lora_adapter(...)`, `adapter_config.json` auto-detection, multi-adapter switching/merge, parameter routing matching each base module's device or pinned worker, and optional `peft` hooks (`densor.is_peft_enabled()`).
  - **Heterogeneous `device_map` dicts & disk offload:** Mix `"densor:0"`, pinned single workers `"densor:worker:<idx-or-name>"`, `"cpu"`, `"disk"` (lazy materialize/free via `DensorDiskOffloadStore` with zero-copy safetensors references or `offload_folder`), and local accelerators — plus `device_map="auto"` with mixed `max_memory`.
  - **Safe streamed legacy `.bin` loading (`use_safetensors=False`):** Allowlisted zip-pickle header inspection (blocks arbitrary code execution) with direct `ZIP_STORED` byte-range slicing and single-slice `PUT` uploads.
  - **Checkpoints with old names or single experts:** transformers 5 renamed the tensors of many models, and it merges the experts of MoE models. Densor reads the same mapping table as transformers, so checkpoints of ViT, DINOv2, LLaVA, Qwen2-VL, Qwen2.5-VL, Mixtral, Qwen3-MoE, and other models load. Renamed tensors still go directly from the file to the worker. Merged and split tensors go through the controller, one at a time: the peak was at most about 520 MiB for results of 256 MiB, with one layer and with four. LoRA adapters with old module names load too, and a warning names each adapter tensor that the model cannot use ([docs/design/checkpoint-conversion.md](docs/design/checkpoint-conversion.md)).
  See [docs/design/0023-hf-device-map-accelerate-hook.md](docs/design/0023-hf-device-map-accelerate-hook.md) and [docs/design/0066-hf-quantized-peft-heterogeneous-device-map.md](docs/design/0066-hf-quantized-peft-heterogeneous-device-map.md).
- **Local Data Stays on Its Worker:** An operand that is already on the right worker is named by its shard ID, and the controller does not read it. This applies to writes into slices, casts of transposed tensors, layer norm and RMS norm weights, attention masks, and embedding indices. For example, `y[..., :8].copy_(z)` sends no tensor data when `y` and `z` are on one worker. An embedding index that is out of range gives an error at the next synchronization. Design: [docs/design/local-data-stays-local.md](docs/design/local-data-stays-local.md).
- **Compute Follows the Weights:** When a `device_map` pins layers to workers (`"densor:worker:<idx-or-name>"`), each operation runs on the worker that holds its weights. Only the activations move, directly between workers, and each one moves once per stage. All operations of a pinned module share one copy of its input, so it crosses the link once (Qwen2.5-7B on RTX + Mac without replay: 247 ms per token in place of 287 ms, and 7% less time for prompts of 1,000 to 1,980 tokens). The KV cache of a sequence stays with its layer. If two workers cannot reach each other, or if the controller runs on the machine of one of them, the controller relays the data. Python does not wait for the relay, so the operations of the next layers are ready when the data arrives ([docs/design/relay-without-waiting.md](docs/design/relay-without-waiting.md)). If small operands give a large result, for example a scale vector that is expanded to all tokens, the operation runs where the result is needed, so only the small operands move. Clusters without pinned tensors keep the even split. See [docs/design/compute-follows-weights.md](docs/design/compute-follows-weights.md).
- **Fast Layers on a Mac:** A Mac worker shares the keys of grouped-query attention without copies, has its own Metal kernel for a long cache, and multiplies large `bfloat16` matrices in `float32` blocks. A 20.8 GB model with 10 of its 40 layers on an M1 Pro needs **80 ms per token** in place of 106 ms after a prompt of 1,000 tokens, and the prompt needs about 15% less time. The weights stay `bfloat16`. See [docs/design/mac-layer-speed.md](docs/design/mac-layer-speed.md).
- **Exact Attention on a Mac:** PyTorch rounds the attention scores to `bfloat16` on MPS, which changed the logits of Qwen2.5-7B by up to 4.6 with 4 layers on a Mac. Workers now use 32-bit scores for prompts, masks, and several tokens. The largest difference to CUDA is now 0.4 for a prompt and 0.6 for single tokens. On CUDA alone, these two ways differ by 0.5. A batch with padding also gives no NaN on a Mac any more. Decode steps and long prompts keep their speed. A prompt of 17 to 200 tokens, or a batch of short prompts, needs up to about 1 ms more for each Mac layer. See [the design](docs/design/mac-attention-precision.md).
- **Fast Tokens on a Mac:** A step with one or a few tokens uses Metal kernels for casts, joins, means, matrix products of at most 12 rows, and attention with a mask. PyTorch runs most of these as graphs, and the GPU waits between two graphs. Ten test layers with 1,000 tokens in the cache need **37 ms** in place of 47 ms on an M1 Pro. The 20.8 GB model above now needs **68-75 ms per token** in place of 80-90 ms in the same test. See [docs/design/mac-token-speed.md](docs/design/mac-token-speed.md).
- **Automatic Layer Placement (prototype):** `densor.plan_placement(model)` measures each worker with short test models and returns the fastest `device_map` that fits into fast memory, with its predicted time. This takes about 15 seconds and reads no weights. A 20.8 GB model on a 16 GB RTX 5070 Ti and a Mac M1 Pro needs **74–77 ms per token** with the plan, and 488 ms with CPU offload. The predicted times are usually within 5% of the measured times. With `prompt_tokens` and `new_tokens`, the plan also counts the time of the prompt. The planner has no rule for one model family, but it needs a model that step trace replay supports. Small versions of many families work, such as Llama, Qwen3, Phi-3, and GPT-2, also with a sliding window (Gemma 2, Gemma 3, Mistral) and with experts (Mixtral, Qwen3-MoE). A model can have layers of different kinds, for example Mamba layers and attention layers. The planner then measures each kind, and counts the time and the size of each layer. Small versions of 92 of 106 tested families get a plan, also Jamba, Bamba, Zamba2, Nemotron-H, Granite hybrid, LFM2, Qwen3-Next, and OLMo-hybrid. For a model that it cannot measure, the planner raises one error with the reason. See [the design](docs/design/0014-automatic-placement.md).

  ```python
  plan = densor.plan_placement("Qwen/Qwen2.5-7B", max_tokens=2048)
  print(plan.step_ms, [(s.name, s.stop - s.start) for s in plan.stages])

  # A long prompt and a short answer can need another split.
  plan = densor.plan_placement("Qwen/Qwen2.5-7B", prompt_tokens=2000, new_tokens=64)
  print(plan.prompt_ms, plan.step_ms, plan.total_ms)
  model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B", device_map=plan.device_map, dtype="auto")
  ```
- **Step Trace Replay (prototype):** `densor.StepReplay(step_fn)` records a repeated step, such as one decode token, and then runs later steps from the workers with one message for each worker segment. Greedy tokens stay the same. `Qwen/Qwen2.5-7B` split over an RTX 5070 Ti and a Mac M1 Pro goes from **258–303 ms to 67–78 ms per token**. `densor.generate(model, ...)` uses it for `model.generate()`, with sampling, batches, and streaming. Batches with left padding replay when the model accepts a 4D attention mask, which `densor.generate` tests. A cache from an earlier chat turn (`cache=DynamicCache(config=model.config)`) replays too, and gets the new tokens. If a value that the model reads in Python changes, the call runs its tokens again and goes on. `with densor.whole_batches(model):` keeps the rows of a batch together in normal forward calls of a model with a `device_map`. It keeps the recorded trace of each model, so a later call records one step from Python in place of five. Models with a sliding attention window also replay when the window is never full during the call, or when the prompt fills it. If the window becomes full during the call, the normal loop runs, with a warning. On several workers, replay needs a `device_map`; a model that is split evenly runs from Python. A 20.8 GB model that does not fit on the RTX needs **97 ms per token** with replay and 394 ms without it, with 26 of 40 layers on the RTX. Workers poll for the next step for up to 250 ms (`DENSOR_REPLAY_POLL_MS`), because a sleeping CPU core launches GPU work more slowly. Mixture-of-experts models (Mixtral, Qwen3-MoE, and many others with the same experts code) replay too, because the choice of experts stays on the worker. State-space and hybrid models (Mamba, Falcon-H1, Jamba, LFM2, Qwen3-Next, Zamba2) also replay. A model that keeps its state in its modules, such as RecurrentGemma, runs each token from Python, with a warning. A step can also process several tokens and cut its cache by a different number each time, as speculative decoding does: `step(tokens, counters=(length, physical))`. `densor.generate(..., prompt_lookup_num_tokens=4)` guesses the next tokens from the text, and `assistant_model=small` guesses them with a small model. The model checks all guesses in one step, and the tokens stay the same. With the 20.8 GB model above, which does not fit on one device, a token needs **17-25 ms** in place of 77 ms for a code edit with guesses from the text, and **29-34 ms** in place of 72 ms for new code or prose with a draft model of 0.5B. Replayed steps leave out results that nothing reads and the copy commands for shared key heads. See [the design](docs/design/0009-step-trace-replay.md), [counters](docs/design/replay-counters.md), [shorter steps](docs/design/shorter-replay-steps.md), [speculative decoding](docs/design/speculative-decoding.md), [generation](docs/design/replay-generate.md), [experts](docs/design/moe-replay.md), and [more families](docs/design/more-model-families.md) for the limits and the tested model families.
- **Real Unmodified `nvidia-smi` Integration:** `nvml_shim` intercepts `dlopen("libnvidia-ml.so.1")` with 413 x86_64 assembly trampolines and `nvmlInternalGetExportTable` wrapping — so `/usr/bin/nvidia-smi` renders your pooled virtual GPU (VRAM + Tier-1 pinned RAM + Tier-2 NVMe) live with `EXIT=0`.

---

## Measured Bidirectional Proof

Allocating **one** `1 GiB` float32 tensor (`x = torch.randn(16384, 16384, device="densor:0")`) simultaneously allocates **512 MiB on Ubuntu's RTX 5070 Ti** and **512 MiB on Mac's M1 Pro MPS** — regardless of which machine runs the Python script:

| Initiated From | GPU Node | `torch_allocated` Delta | OS / Driver Telemetry (`nvidia-smi` / `ioreg`) | After `del x` |
|---|---|---|---|---|
| **macOS** (`torch 2.8.0`) | Ubuntu RTX 5070 Ti (`cuda`) | `0.0 → 512.0 MiB` (`+512.0 MiB`) | `1504 → 2018 MiB` (`+514 MiB`) | `0` shards |
| **macOS** (`torch 2.8.0`) | Mac M1 Pro (`mps`) | `0.0 → 512.0 MiB` (`+512.0 MiB`) | `driver: 0.4 → 512.4 MiB` · `ioreg: +537.5 MiB` | `0` shards |
| **Ubuntu** (`torch 2.9.1+cu128`) | Ubuntu RTX 5070 Ti (`cuda`) | `9.1 → 521.1 MiB` (`+512.0 MiB`) | `1582 → 2094 MiB` (`+512 MiB`) | `0` shards |
| **Ubuntu** (`torch 2.9.1+cu128`) | Mac M1 Pro (`mps`) | `0.0 → 512.0 MiB` (`+512.0 MiB`) | `driver: 0.7 → 512.7 MiB` · `ioreg: +579.1 MiB` | `0` shards |

Both runs also verified `with densor.default(): torch.tensor([1., 2., 3., 4.])` and `nn.Linear(64, 32).to("densor:0")` forward + `.backward()` matching CPU PyTorch (`out = 1354.1453`, `torch.allclose` on outputs and all gradients). See [the full proof report](https://sofeikov.github.io/densor/proof.html) and [the Milestone v0.2 Validation Report](docs/reports/v0.2-validation-report.md).

### Milestone v0.2 Validation Highlights (31.02 GiB LoRA + Overhead + Qwen)

- **31.02 GiB "Never OOM" PLE + Transformer + LoRA (`scripts/prove_never_oom_llm.py`):** A 16.65B-param `bfloat16` PLE + 8L Decoder + rank-8 LoRA model crashes single-GPU `cuda:0` with `torch.OutOfMemoryError` at `14.125 GiB`, yet materializes on `densor:0` in `4.09 s` and runs Forward + LoRA Backward + `AdamW.step()` in `82.62 s` under `densor.strict("error")` (`991` native ops, `0` fallbacks, `max_lora_delta=1.17e-2`, `12.29 GiB` RTX 5070 Ti Tier-0 + `3.22 GiB` Tier-1 DDR5 + `16.06 GiB` Mac MPS, `67` evictions / `56` promotions, `0` leaked shards).
- **Async `BATCH` & Tier-0↔Tier-1 DMA (`scripts/benchmark_overhead.py`):** Pipelined `BATCH` execution speeds up a 500-op chain by **29.6×** from Ubuntu (`14,220.67 ms → 479.60 ms`) and **33.5×** from macOS (`15,875.74 ms → 473.56 ms`), completely hiding the `2.80–3.45 ms` WAN RTT. RTX 5070 Ti Tier-0 ↔ Tier-1 pinned DDR5 DMA measures **3.56 GiB/s** (`280.71 ms` for `1.07 GB`).
- **Native data-plane transport, pinned staging & wire codecs (`densor._net`, `#11`):** C++ `!QQ` framing and socket I/O run with the GIL released, pooled pinned host staging buffers back zero-copy `WirePayload` transfers, and opt-in LZ4 / BF16 / FP8 wire casting is negotiated per worker via `PING`. Two-machine measurements (Mac M1 Pro ↔ Ubuntu RTX 5070 Ti Tailscale, `3.17 ms` RTT): local loopback 64 MiB `GET` improved **26.0 ms → 19.1 ms (1.37×)** and `PUT` **86.3 ms → 74.0 ms (1.17×)**; on WAN raw frames remain bandwidth-bound (`~31 MB/s`), while opt-in codecs cut payload bytes **2× (BF16)** / **4× (FP8)** and compressible 64 MiB WAN `PUT` **2,042 ms → 143 ms** (`LZ4+BF16`). Codecs are opt-in because CPU cost hurts fast loopback; legacy/incompressible frames fall back to raw automatically.
- **KV-Cached Decode (`scripts/benchmark_decode.py`):** `Qwen/Qwen2.5-0.5B` (`bfloat16`) on one RTX 5070 Ti worker decodes at **88–92 ms per token** (`626–638 ms` before [the worker hot-path change](docs/design/worker-hot-path-and-cached-decode.md)), and a 512-token prefill takes **89–167 ms** (`9,573 ms` before). Tokens match native `cuda:0`, which needs `6.4 ms` per token. With layers pinned to two workers, [compute follows the weights](docs/design/compute-follows-weights.md): **118–119 ms per token** on two loopback workers (`675–678 ms` before) and **204–234 ms** on the RTX + Mac pair (`20.1 s` before). The controller payload is `4 KB` per token (`1.26 GB` before). An even dim-0 split still moves `1.98 GB` per token and takes `1.6 s`.
- **Decode with Step Trace Replay:** `Qwen/Qwen2.5-0.5B` on one RTX 5070 Ti worker decodes at **9.4 ms per token** with `densor.StepReplay` (89–96 ms without it, 6.4 ms native). `Qwen/Qwen2.5-7B` (15.2 GB) on the RTX worker alone needs **22 ms** (20.8 ms native). Before the default VRAM budget used the free memory, it did not fit and needed about 1,340 ms, because weights moved between VRAM and RAM in each step.
- **Real Qwen Bring-Up (`scripts/diagnose_qwen.py`):** In Milestone v0.2, `Qwen/Qwen2.5-0.5B` matched native `cuda:0` greedy tokens **100%** (`" I'm trying to use"`, `0` leaked shards) while hitting `755 / 4,840` `.out` RoPE/mask/`argmax` fallbacks (`84.4%` native) and `1.98 GB/pass` `_handle_mm` RHS weight gathers, and `Qwen/Qwen4-35B-A3B-FP8` (`60.16 GB`) blocked on `Float8_e4m3fn` and `convolution_overrideable`. With [`#44`](docs/design/0044-qwen4-fp8-conv-out-overloads.md), [`#48`](docs/design/0048-qwen4-moe-gdn-ple-native-ops.md), and [`#12`](docs/design/issue-12-direct-safetensors-tier2-nvme.md) shipped, rerunning `scripts/diagnose_qwen.py` on a 2-worker RTX 5070 Ti CUDA cluster (`PyTorch 2.9.1+cu128`, `transformers 5.27.1`) loads 290 tensors directly from safetensors in **1.153 s** (controller RSS `793.4 → 794.8 MiB`, **+1.4 MiB**, zero payload bytes through the controller; standalone `load_safetensors` RSS `506.3 → 516.9 MiB`, **+1.6 MiB after connect**) and achieves **100.0% native execution (`0 / 966` prefill, `0 / 4,845` decode fallbacks, `0` leaked shards)** with exact `cuda:0` token parity, while the 4-layer synthetic `Qwen4MoeForCausalLM` forward runs **861 / 861 native ops (0 fallbacks)** under `densor.strict("error")` with `max_diff=0.00293` vs CPU `bfloat16`. On the same 2-worker RTX 5070 Ti host, Tier-2 NVMe `mmap` backing allocated and inspected a **512 MiB** `bfloat16` tensor above `2 × (64 MiB VRAM + 64 MiB host RAM)` = `256 MiB` combined Tier-0/Tier-1 capacity (`268,435,456` Tier-2 bytes per worker; `0` shards and `0` Tier-2 bytes after cleanup). The 60.16 GB `Qwen4` weights were not present in the remote HuggingFace cache (only 7.1 MB of config/index metadata), so full 60.16 GB weight loading remains a follow-up validation item (#51). With [`#23`](docs/design/0023-hf-device-map-accelerate-hook.md), the same model loaded through unmodified `densor.enable_hf()` + `AutoModelForCausalLM.from_pretrained(..., device_map="densor:0")` in **1.097 s** with controller RSS `795.8 → 796.9 MiB` (**+1.1 MiB**), `965/965` prefill + `4,840/4,840` decode native ops (`0` fallbacks), exact token parity, `0` leaked workers, and the Qwen4 4-layer tiny-config probe `forward_ok == true` (`861/861` native ops).

---

## 61 GiB Qwen2.5-32B: Larger Than Any Single Machine's Memory, Running End-to-End on `densor:0`

On a single Ubuntu host with one **16 GB RTX 5070 Ti** and **30 GiB RAM (~19 GiB available)**, two `densor.worker` processes were deliberately constrained to `--vram-budget 4GiB --ram-budget 4GiB --nvme-budget 32GiB` each. Their combined Tier-0 + Tier-1 memory budget was only **16 GiB**, yet `Qwen/Qwen2.5-32B` — **65.53 GB / 61.03 GiB**, 771 tensors across 17 safetensors shards — loaded and generated through **unmodified HuggingFace code** with `densor.enable_hf()` + `AutoModelForCausalLM.from_pretrained(..., device_map="densor:0")`:

```python
import densor
from transformers import AutoModelForCausalLM

densor.enable_hf()  # idempotent transformers + accelerate device_map="densor:0" hook
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-32B",
    device_map="densor:0",
    dtype=torch.bfloat16,
)
```

- **Beyond any single machine's memory:** the 61.03 GiB checkpoint is larger than the 16 GB GPU, larger than the host's 30 GiB total RAM, and larger than the documented Mac's 32 GiB unified memory. Workers held **46.66 GiB in Tier-2 NVMe `mmap` files** (`50,097,486,848` bytes), **7.84 GiB in Tier-1 pinned host RAM** (`8,417,735,944` bytes), and the remainder in Tier-0 VRAM within the 2 × 4 GiB worker budgets.
- **Controller stayed tiny:** unmodified `AutoModelForCausalLM.from_pretrained` direct-loaded 771 tensors in **86.09 s** via metadata-only `LOAD_SHARDS` row descriptors; controller RSS was **762.6 → 769.0 MiB peak (+6.4 MiB)** while the 65.53 GB checkpoint never passed through controller RAM (`device_map_probe.supported == true`).
- **Ran end-to-end natively on `densor:0`:** prompt `"Hi"` + 1 generated token (`358`, `" I"`); **2,461 / 2,461 prefill ops** and **2,464 / 2,464 decode ops executed natively (0 fallbacks)**, with **`leaked_workers_after_cleanup == []`**. This was a capacity proof, not a speed proof: prefill took **207.31 s** and decode **203.92 s/token** because dense 32B inference is currently dominated by weight gathers over loopback/TCP and Tier-2 paging rather than GPU compute.
- **14B comparison:** `Qwen/Qwen2.5-14B` (**29.54 GB / 27.51 GiB**, 579 tensors, 8 shards) under the same 4 GiB VRAM + 4 GiB RAM per-worker budgets loaded in **16.66 s** (controller peak RSS **770.8 MiB**, +6.6 MiB), ran **1,853 / 1,853** prefill + **3,760 / 3,760** decode ops natively (**0 fallbacks**), generated **`" I am"`** in **93.19 s** prefill / **89.98 s/token**, and leaked **0 workers**.

---

## Architecture at a Glance

```text
  User PyTorch Code (Mac OR Ubuntu)
  x = torch.randn(16384, 16384, device="densor:0")
         │
         ▼
  C++ PrivateUse1 Extension (csrc/densor_backend.cpp)
  ├─ DensorAllocator -> opaque DensorStorageMeta* (0 bytes local VRAM)
  ├─ Co-tenant autograd executor -> safe native cuda:0/mps:0 + densor:0 backward
  └─ TORCH_LIBRARY_IMPL(_, PrivateUse1) -> densor_boxed_fallback
         │
         ▼
  Python Runtime & Shard Table (densor/runtime/)
  ├─ Dim-0 shard splitter + 50 ms C++ deleter GC sweeper
  ├─ Full-duplex async pipelining, TCP BATCH coalescing & shaperules sync barriers
  ├─ Native C++ data plane (densor._net): GIL-free !QQ framing, pinned staging pool, optional LZ4 / BF16 / FP8 wire codecs
  ├─ P2P peer mesh (densor/p2p/): authenticated worker-to-worker links, ring ALL_GATHER / ALL_REDUCE / REDUCE_SCATTER, SEND_SHARD / RECV_SHARD, chunked Tier-2 streaming
  ├─ 3s session-lease HEARTBEAT + crash-safe worker reaper
  └─ Native distributed kernels + schema-aware CPU fallback
         │
         ▼  Native TCP (!QQ + JSON + uint8 bytes/WirePayload, zero pickle)
   ┌─────┴───────────────────────────┐
   ▼                                 ▼
  Worker 0: Ubuntu CUDA (7701)      Worker 1: macOS MPS (7702)
  RTX 5070 Ti (16 GiB VRAM)         Apple M1 Pro (25.5 GiB Unified)
  └─► Tier-1 Pinned DDR5 (48 GiB)
  └─► Tier-2 NVMe mmap cache (optional --nvme-cache-dir)
  └─► Direct safetensors LOAD_SHARDS + PREFETCH read-ahead
  └─► Direct peer data plane (P2P mesh) -> other workers (0 controller tensor payload)
  └─► nvml_shim/libnvidia-ml.so.1 -> real /usr/bin/nvidia-smi (~89.5 GiB+)
```

---

## Quickstart

### 1. Build the C++ `PrivateUse1` backend on both machines

```bash
# On Mac (PyTorch + MPS) and on Ubuntu (PyTorch + CUDA)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch numpy fastapi uvicorn typer shaperules safetensors setuptools ninja
.venv/bin/python setup.py build_ext --inplace
DENSOR_SKIP_EXT_BUILD=1 uv pip install --python .venv/bin/python --no-deps --no-build-isolation --config-settings editable_mode=compat -e .

# Run lint, type checks, and the test suite in parallel:
uv pip install --python .venv/bin/python pytest pytest-xdist
uvx ruff check densor nvml_shim scripts tests
uvx ty check --python .venv/bin/python densor nvml_shim scripts tests
.venv/bin/pytest -n auto tests
```

### 2. Build the `nvidia-smi` NVML shim on Ubuntu

```bash
cd nvml_shim && chmod +x build.sh densor-smi && ./build.sh
```

### 3. Launch the heterogeneous cluster & run the live proof

```bash
# From Mac (requires passwordless SSH to your Linux GPU host)
export DENSOR_REMOTE=user@your-gpu-host
./scripts/start_cluster.sh

# Prove 1 GiB allocation hits BOTH GPUs simultaneously
.venv/bin/python scripts/prove_allocation.py

# Benchmark transport RTT/BW, sync vs async BATCH, Transformer step, and Tier-1 DMA
.venv/bin/python scripts/benchmark_overhead.py

# Measure prefill and KV-cached time per token (needs transformers); exits 1 if tokens differ
.venv/bin/python scripts/benchmark_decode.py --placement native --placement single

# Run the >16 GiB PLE + Transformer + LoRA Never-OOM proof under densor.strict("error")
.venv/bin/python scripts/prove_never_oom_llm.py

# Audit Qwen4-35B-A3B-FP8 metadata and profile a real HuggingFace Qwen checkpoint
.venv/bin/python scripts/diagnose_qwen.py
# Force the legacy CPU-materialize-then-.to() path for A/B comparison:
.venv/bin/python scripts/diagnose_qwen.py --legacy-cpu-load
# Large checkpoints exceeding one GPU's VRAM (skip the native cuda:0 baseline subprocess):
.venv/bin/python scripts/diagnose_qwen.py --checkpoint Qwen/Qwen2.5-32B --skip-moe-audit --skip-native-baseline --max-new-tokens 1

# Compare a real checkpoint on densor with plain PyTorch (needs transformers; "list" shows the 27 cases)
.venv/bin/python scripts/check_models.py run dinov2-large reference
.venv/bin/python scripts/check_models.py run dinov2-large rtx
.venv/bin/python scripts/check_models.py report

# Direct parallel safetensors loading (controller reads only JSON header; workers stream safe_open row slices)
#   from Python:
#   import densor
#   from transformers import AutoModelForCausalLM
#   densor.enable_hf()  # idempotent transformers + accelerate device_map="densor:0" hook
#   model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", device_map="densor:0")
#   # also: accelerate.load_checkpoint_and_dispatch(model, path, device_map="densor:0")
#   tensors = densor.load_safetensors("Qwen/Qwen2.5-0.5B")
#   # legacy helper remains available: densor.from_pretrained("Qwen/Qwen2.5-0.5B")
#   densor.prefetch(tensors)  # async Tier-2 -> Tier-1 read-ahead
# Enable Tier-2 NVMe mmap backing (spill from full RAM + oversized allocations/inspection beyond VRAM+RAM):
#   .venv/bin/python -m densor.worker --vram-budget 64MiB --ram-budget 64MiB \
#       --nvme-cache-dir /mnt/nvme/densor --nvme-budget 512GiB
# (env: DENSOR_NVME_CACHE_DIR, DENSOR_NVME_BUDGET)

# Supervise an auto-reconnecting SSH reverse tunnel directly (used by scripts/start_cluster.sh)
.venv/bin/densor tunnel --remote "$DENSOR_REMOTE" -R 7702:127.0.0.1:7702 --worker-name mac-mps --worker-port 7702

# Diagnose GPU, PyTorch/C++ ABI, cluster links, RTT/throughput, Tier-1 DMA, mTLS/auth, and NVML shim (< 3s)
.venv/bin/densor doctor              # or: .venv/bin/densor-doctor
.venv/bin/densor doctor --skip-network --json
.venv/bin/densor doctor --strict     # exit 1 on warnings too

# Monitor unified VRAM + Tier-1 RAM live on macOS or Ubuntu (zero SIP changes)
.venv/bin/densor-smi                 # macOS table or Linux nvidia-smi via nvml_shim
.venv/bin/densor-smi -l 1            # live 1s refresh (or `densor-smi watch`)
.venv/bin/densor-smi --json          # structured JSON telemetry

# Launch the FastAPI + Uvicorn cluster debug dashboard (pre-built React/TS/Tailwind Web UI + SSE + OpenAPI)
# Cluster panel shows worker config (VRAM/RAM/NVMe caps + cache dir) and T0/T1/T2 per-tier binning/shards:
.venv/bin/python -m densor.dashboard --port 7700   # or: .venv/bin/densor-dashboard
# (No Node/Bun needed to run; for frontend development: `cd frontend && bun install && bun run dev`)
# Open http://localhost:7700 (Web UI) or http://localhost:7700/docs (OpenAPI), or query JSON / SSE:
curl -s http://localhost:7700/api/cluster
curl -s http://localhost:7700/api/shards
curl -s http://localhost:7700/api/ops/recent
curl -s http://localhost:7700/api/sessions
curl -sN 'http://localhost:7700/api/events?max_events=3'
curl -s -X POST http://localhost:7700/api/gc

# Or embed inside any controller script:
#   srv = densor.serve_dashboard(port=7700)

# Or invoke the NVML shim directly on Ubuntu
ssh "$DENSOR_REMOTE" '~/densor/nvml_shim/densor-smi'

# Run the automated correctness, eviction-boundary, and shard-leak verifier
.venv/bin/python -m densor.judge                # or: .venv/bin/densor-judge
.venv/bin/densor-judge --local --quick          # fast smoke run on local workers
.venv/bin/python -m densor.judge --suite eviction --eviction-budget 128MiB
# Start a worker with explicit Tier-0 VRAM / Tier-1 RAM budgets (CUDA defaults: free VRAM at start minus 384 MiB / 75% RAM; pass 0 to disable):
#   .venv/bin/python -m densor.worker --vram-budget 128MiB --ram-budget 48GiB
#   (a CUDA worker takes no Tier-1 or staging RAM below 2 GiB free, or 10% of a small RAM; change it with --ram-reserve 4GiB)
# Optional wire codecs (both worker and controller opt in via env/connect kwargs):
#   .venv/bin/python -m densor.worker --compress lz4 --wire-dtype bf16 --staging-pool-bytes 64MiB
#   DENSOR_WIRE_COMPRESS=lz4 DENSOR_WIRE_DTYPE=bf16 python train.py
#   (or set DENSOR_CUDA_VRAM_BUDGET / DENSOR_CUDA_RAM_BUDGET before ./scripts/start_cluster.sh)
# Direct worker-to-worker P2P mesh (issue #10; wired automatically when the controller connects;
# disable with DENSOR_P2P_DISABLE=1 and endpoints may include p2p_host/p2p_port):
#   .venv/bin/python -m densor.worker --advertise-host 100.x.y.z --advertise-port 7701 \
#       --p2p-chunk-bytes 4MiB --p2p-timeout-s 60 --p2p-algo ring
#   env: DENSOR_P2P_CHUNK_BYTES, DENSOR_P2P_TIMEOUT_S, DENSOR_P2P_ALGO=ring|tree
#   Python controller helpers: densor.collectives.{all_gather,all_reduce,reduce_scatter,send_shard,recv_shard,reshard_shard}

# Stop workers and SSH tunnel when finished. The script waits until the worker processes are gone.
# On SIGTERM a worker stops its threads, deletes its Tier-2 files, and exits with code 0 after about 5 s at most.
./scripts/stop_cluster.sh
```

### 4. Safe `print()`, `densor.profile()`, `densor.strict()`, and `DENSOR_DEBUG=1`

```python
import torch, densor

# Corner-only print(): fetches only edge slices (< 50 ms even on 20+ GiB tensors)
x = torch.randn(16384, 16384, device="densor:0")
print(x)  # annotates size=(16384, 16384) and placement='2 shards: ...@tier0'

# Guard against silent CPU fallbacks during Transformer training or profiling
with densor.strict("error"), densor.profile() as prof:
    y = block(x)                  # raises StrictFallbackError if any op hits _cpu_fallback
    loss = y.sum()
    loss.backward()
# densor.strict("warn") logs the exact op_name.overload instead of raising

# Async pipelining + TCP BATCH coalescing are enabled by default (set DENSOR_ASYNC=0 to force sync).
# Tuning knobs: DENSOR_BATCH_MAX_SIZE (64), DENSOR_BATCH_LINGER_US (200), DENSOR_ASYNC_MAX_INFLIGHT (4096).
# Wire codecs / staging: DENSOR_WIRE_COMPRESS=lz4, DENSOR_WIRE_DTYPE=bf16|fp8_e4m3fn|fp8_e5m2,
#   DENSOR_WIRE_COMPRESS_MIN_BYTES=4096, DENSOR_STAGING_POOL_BYTES=64MiB (native densor._net).
# Sync barriers flush automatically on .cpu(), .item(), torch.equal(), print(), cluster_info(),
# densor.synchronize(), and data-dependent-shape ops flagged via shaperules.library("torch").
#
# Capture originating Python call sites for async or remote worker errors
# DENSOR_DEBUG=1 python train.py
# -> WorkerError on mac-mps during aten::mm (enqueued at train.py:42 -> "y = x @ w")
```

---

## Honest Tradeoffs & Roadmap

- **UX-first prototype, not speed-first:** Shipping tensors over TCP and falling back to controller CPU for unimplemented ops trades latency for 100% PyTorch transparency. Over Tailscale / SSH `-R` (`2.80–3.45 ms` RTT, `35–55 MB/s`), dense 50/50 `_handle_mm` weight gathers dominate latency (`27.07 s` vs `12.23 ms` native CUDA on `4L-d1024`).
- **Why `densor:0` instead of `cuda:0`?** Literal `cuda:0` dispatches precompiled NVIDIA PTX/SASS and flat 64-bit VRAM pointers — Apple Metal cannot execute SASS, and Ethernet isn't NVLink. Intercepting one level higher at ATen (`PrivateUse1`) unlocks true cross-vendor execution.
- **Shipped in v0.3 so far:** Native `.out` overloads, `convolution_overrideable`, `Float8_e4m3fn`/`_scaled_mm`, Qwen4 MoE/GatedDeltaNet/PLE kernels (`#44`, `#48`), co-tenant autograd (`#45`), direct parallel `safetensors` loading + HuggingFace `device_map="densor:0"` hook (`#12`), unmodified `transformers`/`accelerate` `densor.enable_hf()` compatibility (`#23`), Tier-2 NVMe `mmap` spill with async read-ahead (`#12`), the native `densor._net` transport/compression layer (`#11`), and the direct worker-to-worker P2P mesh & ring collectives (`#10`). **Next up:** Capacity-weighted & zero-gather placement algebra (`#4` — unlocking >`53.6 GB` asymmetric pools), lazy DAG fusion & prefetching (`#9`). See [docs/reports/v0.2-validation-report.md](docs/reports/v0.2-validation-report.md).
- **Shipped data-plane upgrades (`#11`):** Native `densor._net` framing/socket I/O with GIL released, pooled pinned staging buffers (`DENSOR_STAGING_POOL_BYTES`), zero-copy `WirePayload` views, and opt-in LZ4 / BF16 / FP8 wire casting negotiated through `PING` with automatic raw fallback. See [docs/design/0011-native-transport-pinned-staging-wire-compression.md](docs/design/0011-native-transport-pinned-staging-wire-compression.md).
- **Shipped P2P mesh & ring collectives (`#10`):** Controller distributes an authenticated peer topology (`P2P_CONFIGURE`, topology epochs + shared token) and sends only tiny zero-payload schedule instructions; workers open persistent direct TCP links on their existing listener and execute `ALL_GATHER`, `ALL_REDUCE`, `REDUCE_SCATTER`, and `SEND_SHARD`/`RECV_SHARD` with bounded `DENSOR_P2P_CHUNK_BYTES` streaming over the `#11` native framing/staging/LZ4 data plane. `aten::mm` RHS broadcasts, transpose-A `MM_PARTIAL` sums, multi-shard reductions, and cross-worker `copy_`/resharding move **0 tensor payload bytes through the controller** (verified in `tests/test_p2p_collectives.py`), including tensors larger than Tier-0/Tier-1 and the staging pool that stream through Tier-2 NVMe. Dashboard topology now renders real `p2p` mesh edges and per-worker P2P counters. See [docs/design/0010-p2p-mesh-ring-collectives.md](docs/design/0010-p2p-mesh-ring-collectives.md).

## License

[MIT](LICENSE)
