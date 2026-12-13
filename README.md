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

Allocating **32 GiB** across an **Ubuntu RTX 5070 Ti (16 GiB VRAM + 23.5 GiB Tier-1 pinned DDR5)** and a **Mac M1 Pro (25.5 GiB MPS)** automatically spills 4 GiB to pinned host RAM once CUDA passes its 85% high-water mark, while `/usr/bin/nvidia-smi` displays the unified **65,362 MiB (63.8 GiB)** pool live:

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
- **100% Op Coverage + Native LLM Core Ops:** Elementwise math, reductions, `mm`/`addmm` (including transposed-`A` partial weight grads), `bmm`, shard-preserving views (`view`, `slice`, `select`, `permute`, `transpose`, `cat`, `index_select`), `embedding` (+ backward), `native_layer_norm`, `rms_norm`, `_softmax`/`_log_softmax`, `scaled_dot_product_attention` (batch- & head-sharded with zero cross-node comm), `nll_loss`/`cross_entropy`, and `AdamW`/`_fused_adamw_` run natively in parallel across CUDA & MPS VRAM. All other ~1,900 ATen ops transparently route through a schema-aware CPU fallback, and `densor.strict("error" | "warn" | "off")` catches any unexpected fallback immediately.
- **Zero-Leak C++ Deleter & Crash-Safe Session Leases:** `DensorAllocator` returns opaque `DensorStorageMeta*` handles; when Python or autograd drops a tensor, the C++ deleter queues its ID for batched `FREE` + `empty_cache()` RPCs across every GPU. If a controller is `SIGKILL`ed or disconnects, a 3s `HEARTBEAT` session-lease GC (`REGISTER_SESSION` with 15s default TTL, or immediate `ephemeral=True` TCP disconnect reaping) automatically frees orphaned shards and empties VRAM caches.
- **Tier-0 VRAM ↔ Tier-1 Pinned Host RAM Unified Memory:** `ShardStore` in `densor/worker.py` automatically spills untouched shards from discrete CUDA VRAM (85% high-water default) to page-locked DDR5 host RAM (75% host RAM default, e.g., 48 GiB on a 64 GiB Ubuntu host — skipped on Apple Silicon MPS since macOS already uses unified memory) via bulk `non_blocking=True` DMA, recovers from `torch.OutOfMemoryError`, and routes oversized (> VRAM) shards directly to Tier-1 CPU — expanding the pooled `densor:0` capacity to ~90 GiB and giving `AdamW` automatic ZeRO-Offload with zero user config. See [docs/design/unified-tiered-memory.md](docs/design/unified-tiered-memory.md).
- **Real Unmodified `nvidia-smi` Integration:** `nvml_shim` intercepts `dlopen("libnvidia-ml.so.1")` with 413 x86_64 assembly trampolines and `nvmlInternalGetExportTable` wrapping — so `/usr/bin/nvidia-smi` renders your pooled virtual GPU (VRAM + Tier-1 pinned RAM) live with `EXIT=0`.

---

## Measured Bidirectional Proof

Allocating **one** `1 GiB` float32 tensor (`x = torch.randn(16384, 16384, device="densor:0")`) simultaneously allocates **512 MiB on Ubuntu's RTX 5070 Ti** and **512 MiB on Mac's M1 Pro MPS** — regardless of which machine runs the Python script:

| Initiated From | GPU Node | `torch_allocated` Delta | OS / Driver Telemetry (`nvidia-smi` / `ioreg`) | After `del x` |
|---|---|---|---|---|
| **macOS** (`torch 2.8.0`) | Ubuntu RTX 5070 Ti (`cuda`) | `0.0 → 512.0 MiB` (`+512.0 MiB`) | `1504 → 2018 MiB` (`+514 MiB`) | `0` shards |
| **macOS** (`torch 2.8.0`) | Mac M1 Pro (`mps`) | `0.0 → 512.0 MiB` (`+512.0 MiB`) | `driver: 0.4 → 512.4 MiB` · `ioreg: +537.5 MiB` | `0` shards |
| **Ubuntu** (`torch 2.9.1+cu128`) | Ubuntu RTX 5070 Ti (`cuda`) | `9.1 → 521.1 MiB` (`+512.0 MiB`) | `1582 → 2094 MiB` (`+512 MiB`) | `0` shards |
| **Ubuntu** (`torch 2.9.1+cu128`) | Mac M1 Pro (`mps`) | `0.0 → 512.0 MiB` (`+512.0 MiB`) | `driver: 0.7 → 512.7 MiB` · `ioreg: +579.1 MiB` | `0` shards |

Both runs also verified `with densor.default(): torch.tensor([1., 2., 3., 4.])` and `nn.Linear(64, 32).to("densor:0")` forward + `.backward()` matching CPU PyTorch (`out = 1354.1453`, `torch.allclose` on outputs and all gradients). See [the full proof report](https://sofeikov.github.io/densor/proof.html).

---

## Architecture at a Glance

```text
  User PyTorch Code (Mac OR Ubuntu)
  x = torch.randn(16384, 16384, device="densor:0")
         │
         ▼
  C++ PrivateUse1 Extension (csrc/densor_backend.cpp)
  ├─ DensorAllocator -> opaque DensorStorageMeta* (0 bytes local VRAM)
  └─ TORCH_LIBRARY_IMPL(_, PrivateUse1) -> densor_boxed_fallback
         │
         ▼
  Python Runtime & Shard Table (densor/runtime.py)
  ├─ Dim-0 shard splitter + 50 ms C++ deleter GC sweeper
  ├─ Full-duplex async pipelining, TCP BATCH coalescing & shaperules sync barriers
  ├─ 3s session-lease HEARTBEAT + crash-safe worker reaper
  └─ Native distributed kernels + schema-aware CPU fallback
         │
         ▼  Raw TCP (!QQ + JSON + uint8 bytes, zero pickle)
   ┌─────┴───────────────────────────┐
   ▼                                 ▼
  Worker 0: Ubuntu CUDA (7701)      Worker 1: macOS MPS (7702)
  RTX 5070 Ti (16 GiB VRAM)         Apple M1 Pro (25.5 GiB Unified)
  └─► Tier-1 Pinned DDR5 (48 GiB)
  └─► nvml_shim/libnvidia-ml.so.1 -> real /usr/bin/nvidia-smi (~89.5 GiB)
```

---

## Quickstart

### 1. Build the C++ `PrivateUse1` backend on both machines

```bash
# On Mac (PyTorch + MPS) and on Ubuntu (PyTorch + CUDA)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch numpy fastapi uvicorn typer shaperules setuptools ninja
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

# Monitor unified VRAM + Tier-1 RAM live on macOS or Ubuntu (zero SIP changes)
.venv/bin/densor-smi                 # macOS table or Linux nvidia-smi via nvml_shim
.venv/bin/densor-smi -l 1            # live 1s refresh (or `densor-smi watch`)
.venv/bin/densor-smi --json          # structured JSON telemetry

# Launch the FastAPI + Uvicorn cluster debug dashboard (pre-built React/TS/Tailwind Web UI + SSE + OpenAPI)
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
# Start a worker with explicit Tier-0 VRAM / Tier-1 RAM budgets (CUDA defaults: 85% VRAM / 75% RAM; pass 0 to disable):
#   .venv/bin/python -m densor.worker --vram-budget 128MiB --ram-budget 48GiB
#   (or set DENSOR_CUDA_VRAM_BUDGET / DENSOR_CUDA_RAM_BUDGET before ./scripts/start_cluster.sh)

# Stop workers and SSH tunnel when finished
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
# Sync barriers flush automatically on .cpu(), .item(), torch.equal(), print(), cluster_info(),
# densor.synchronize(), and data-dependent-shape ops flagged via shaperules.library("torch").
#
# Capture originating Python call sites for async or remote worker errors
# DENSOR_DEBUG=1 python train.py
# -> WorkerError on mac-mps during aten::mm (enqueued at train.py:42 -> "y = x @ w")
```

---

## Honest Tradeoffs & Roadmap

- **UX-first prototype, not speed-first:** Shipping tensors over TCP and falling back to controller CPU for unimplemented ops trades latency for 100% PyTorch transparency.
- **Why `densor:0` instead of `cuda:0`?** Literal `cuda:0` dispatches precompiled NVIDIA PTX/SASS and flat 64-bit VRAM pointers — Apple Metal cannot execute SASS, and Ethernet isn't NVLink. Intercepting one level higher at ATen (`PrivateUse1`) unlocks true cross-vendor execution.
- **Next up:** VRAM-proportional sharding (61% MPS / 39% CUDA to use the full ~41.9 GiB pool), async tensor-level weight prefetching, and multi-node discovery.

## License

[MIT](LICENSE)
