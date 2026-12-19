# `densor doctor` Diagnostics CLI and Python API

## Problem and Motivation

Densor combines heterogeneous machines with different PyTorch builds, compiled C++ extensions (`densor._C` and `densor._net`), TCP workers (with optional RPC authentication and upcoming `densord` mTLS certificates), and a Linux userspace NVML shim (`nvml_shim/libnvidia-ml.so.1`). When any layer drifts or breaks, onboarding fails with unclear `ConnectionError`, `ImportError`, or missing-symbol errors.

This design adds a single fast diagnostic command (`densor doctor`) and Python API (`densor.doctor()`) that verifies the full local and cluster stack in under 3 seconds on macOS and Ubuntu. Every failing or warning check prints a clear reason and an exact remediation command.

## CLI Entrypoints and Python API

### CLI Entrypoints

The diagnostics command is exposed through four entrypoints backed by one shared Typer command:

- `densor doctor` (top-level console script via `densor.cli:main`)
- `densor-doctor` (standalone console script via `densor.diagnostics:main`)
- `python -m densor doctor` (via `densor/__main__.py`)
- `python -m densor.diagnostics` (via `densor/diagnostics.py`)

Supported flags:

- `--workers TEXT` — override worker endpoints (`[name=]host:port,...` or JSON array).
- `--timeout FLOAT` — per-worker TCP/RPC timeout in seconds (default `1.0`).
- `--probe-bytes INT` — TCP `PUT`/`GET` probe payload size in bytes (default `524288`, 512 KiB).
- `--dma-bytes INT` — Tier-1 Host-RAM to GPU DMA probe buffer size in bytes (default `4194304`, 4 MiB).
- `--ping-samples INT` — number of `PING` RTT samples per worker (default `5`).
- `--certs-dir PATH` — override mTLS certificate directory (defaults to `DENSOR_CERTS_DIR` or `~/.densor/certs`).
- `--auth-token TEXT` — shared RPC auth token override (defaults to `DENSOR_AUTH_TOKEN`).
- `--skip-network` — run only local checks and skip worker reachability, RTT, TCP throughput, and remote DMA probes.
- `--skip-bandwidth` — skip TCP `PUT`/`GET` throughput and local/remote Tier-1 DMA benchmarks.
- `--skip-nvml` — skip Linux NVML shim checks.
- `--json` — emit a structured JSON report to stdout.
- `--strict` — return exit code `1` on warnings as well as failures.
- `--no-color` — disable ANSI colors in text output.
- `--log-level TEXT` — logging severity level (default `WARNING`, env `DENSOR_LOG_LEVEL`).

### Exit Codes

- `0` — all checks passed, warned (without `--strict`), or were skipped.
- `1` — at least one check failed, or at least one check warned with `--strict`.

### Python API

```python
import densor

report = densor.doctor(
    workers=None,
    timeout=1.0,
    probe_bytes=524288,
    dma_bytes=4194304,
    ping_samples=5,
    certs_dir=None,
    auth_token=None,
    skip_network=False,
    skip_bandwidth=False,
    skip_nvml=False,
)
print(report.ok, report.status, report.counts)
payload = report.to_dict()
text = report.format_text(color=False)
```

## Data Model

Two canonical `StrEnum` types in `densor.enums` classify every check result:

- `DoctorStatus`: `PASS` (`"pass"`), `WARN` (`"warn"`), `FAIL` (`"fail"`), `SKIP` (`"skip"`).
- `DoctorCategory`: `ENVIRONMENT` (`"environment"`), `EXTENSION` (`"extension"`), `CLUSTER` (`"cluster"`), `BANDWIDTH` (`"bandwidth"`), `NVML` (`"nvml"`).

Each check produces an immutable `DoctorCheck` record containing `id`, `category`, `title`, `status`, `summary`, `duration_ms`, optional `remediation`, and a JSON-safe `details` dict.

All checks are collected into a `DoctorReport` containing `checks`, `duration_ms`, `platform`, `python_version`, `torch_version`, and `hostname`, with convenience properties `.ok`, `.status`, `.counts`, `.exit_code(strict=False)`, `.to_dict()`, and `.format_text(color=False)`.

Example `DoctorCheck` JSON object:

```json
{
  "id": "ext.privateuse1",
  "category": "extension",
  "title": "densor._C PrivateUse1 ABI",
  "status": "pass",
  "summary": "densor._C loaded, PrivateUse1 registered as 'densor', libtorch match ok",
  "duration_ms": 14.2,
  "remediation": null,
  "details": {
    "so_path": "densor/_C.cpython-312-darwin.so",
    "registered_backend": "densor",
    "storage_id_smoke": 1
  }
}
```

## Diagnostic Check Groups

### 1. Environment (`environment`)

- `env.pytorch`: verifies Python >= 3.11, reads `torch.__version__`, checks that `torch.utils.rename_privateuse1_backend` exists, and records `cuda_build`, `mps_built`, and `cxx11_abi`. Fails if Python < 3.11 or PrivateUse1 support is missing.
- `env.gpu`:
  - CUDA available: queries device count, device 0 name, `torch.cuda.mem_get_info(0)`, compute capability, and runs a 1-element smoke allocation and sync. Fails if allocation or sync raises an error.
  - MPS available: queries chip name (`sysctl`), `torch.mps.recommended_max_memory()`, and runs a 1-element smoke allocation and `torch.mps.synchronize()`. Fails if allocation or sync raises an error.
  - No GPU detected: warns with CUDA wheel install guidance on Linux hosts that have `/usr/bin/nvidia-smi` and a CPU-only PyTorch wheel; otherwise warns that local execution will use CPU mode.

### 2. C++ Extensions and ABI (`extension`)

- `ext.privateuse1`:
  - Imports `densor._C` and checks required symbols (`set_callbacks`, `clear_callbacks`, `storage_id`, `make_empty_unmaterialized`, `drain_freed_storage_ids`, `cotenant_run_backward`). Missing module or symbols fails with `python setup.py build_ext --inplace`.
  - Verifies PrivateUse1 registration (`torch._C._get_privateuse1_backend_name() == "densor"` when exposed, plus `torch.densor.is_available()`).
  - Runs a safe smoke check via `make_empty_unmaterialized((1,), torch.float32)` and confirms `device.type == "densor"` and `storage_id(t) > 0`.
  - Inspects shared library dependencies (`otool -L` on macOS, `ldd` on Linux with a 1-second timeout). Any `"not found"` library or absolute `libtorch` path outside `dirname(torch.__file__)` fails with rebuild remediation.
  - Checks source staleness against `csrc/densor_backend.cpp`. When source mtime exceeds `.so` mtime by more than 1 second inside a git checkout, doctor checks `git status --porcelain` and `git log -1 --format=%ct` for the source file so CI cache restores do not emit false warnings while local edits and stale pulls still warn.
- `ext.native_transport`:
  - Checks `densor.transport.native_available()`. If unavailable, warns with `python setup.py build_ext --inplace`.
  - Verifies required symbols (`WirePayload`, `payload_from_bytes`, `send_frame_fd`, `recv_frame_fd`, `lz4_compress`, `lz4_decompress`, `cast_to_wire`, `cast_from_wire`, `staging_stats`) and runs a 64-byte in-memory LZ4 compress/decompress round-trip.
  - Runs the same git-aware staleness check against `csrc/densor_net.cpp`.

### 3. Cluster Discovery, mTLS/Auth, Reachability, RTT, and Throughput (`cluster`)

- Endpoint discovery (`cluster.config` on invalid config):
  - Resolves endpoints in order: explicit `workers` argument, `DENSOR_WORKERS`, `DENSOR_CLUSTER_FILE` / `~/.densor/cluster.json`, then loopback default `127.0.0.1:7701`.
  - Validates that every endpoint has a non-empty `host` and integer `port` in `1..65535`. Malformed JSON or invalid fields fail with the exact file path and fix instruction.
- mTLS certificates and RPC auth posture (`cluster.auth_mtls`):
  - Resolves certificates from `--certs-dir`, `DENSOR_CERTS_DIR`, `DENSOR_TLS_CERT`/`DENSOR_TLS_KEY`/`DENSOR_TLS_CA`, or `~/.densor/certs`.
  - Explicitly configured missing or empty cert directories fail.
  - When certificate files exist, inspects X.509 validity dates, subject, and issuer using `openssl x509` (falling back to Python's `ssl._ssl._test_decode_cert` if `openssl` is missing), verifies the leaf cert against `ca.crt`/`ca.pem` with `openssl verify` when present, checks that a matching private key exists, and checks POSIX key permissions (`(mode & 0o077) == 0`).
  - Expired, not-yet-valid, unparseable, or CA-invalid certs fail. Certs expiring within 14 days or world/group-readable keys warn with renewal or `chmod 600` commands.
  - When no certs exist and any configured worker is non-loopback without `DENSOR_AUTH_TOKEN` or per-endpoint `auth_token`, warns with instructions to set `DENSOR_AUTH_TOKEN`. Otherwise skips with a concise auth status note.
- Per-worker probes (`cluster.worker.<name>`):
  - Probes all endpoints concurrently via `ThreadPoolExecutor(max_workers=min(8, len(endpoints)))`.
  - Uses a temporary `WorkerClient` with `session_id=None` and closes it in `finally:`.
  - Runs `ping_samples` `PING` RPCs and computes `min_ms`, `median_ms`, `p95_ms`, and `max_ms`.
  - Calls `INFO` to record backend, device name, VRAM totals/usage, `tier1_enabled`, `tier2_enabled`, `auth_enabled`, and wire capabilities.
  - Maps failures to actionable causes: DNS (`socket.gaierror`), timeout/tunnel/firewall (`TimeoutError`), listener down (`ConnectionRefusedError`), and auth mismatch (`WorkerError` mentioning auth/token).
  - Unless `--skip-bandwidth`, runs a `PUT` + `GET` probe using a random 60-bit high shard ID (`secrets.randbits(60) | (1 << 60)`) capped to `min(probe_bytes, max(65536, avail_vram // 8))`, always deleting the probe shard in `finally:` via `FREE`.
  - Warns when `median_ms >= 100.0` or `min(tx_mb_s, rx_mb_s) < 5.0`, suggesting `DENSOR_WIRE_COMPRESS=lz4` or a direct LAN/Tailscale link.

Example failure for a broken tunnel:

```text
[FAIL] cluster.worker.rtx-5070 (1002.4 ms)
       TCP connection timed out to 127.0.0.1:7701 (possible broken tunnel or firewall)
       Fix: Check tunnel/firewall with: nc -zv 127.0.0.1 7701
```

### 4. Tier-1 DMA Bandwidth (`bandwidth`)

- Local DMA (`bandwidth.local_dma`):
  - Skipped when `--skip-bandwidth` is set or when no local CUDA/MPS GPU is available.
  - CUDA: allocates temporary pinned host `uint8` and CUDA `uint8` buffers (capped to `<= free_vram // 8`), runs 1 warmup and 4 timed H2D and D2H copies with `torch.cuda.synchronize()`. Warns if `min(h2d_gb_s, d2h_gb_s) < 2.0` GB/s with `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv`.
  - MPS: allocates host and MPS `uint8` buffers, runs 1 warmup and 4 timed H2D and D2H copies with `torch.mps.synchronize()`, and reports measured GB/s.
- Remote worker DMA (`BENCH_DMA` RPC and `bandwidth.worker.<name>`):
  - Adds `RpcCommand.BENCH_DMA` to `densor.enums`, included in `CONTROL_NO_DELAY_COMMANDS` and `NON_BATCHABLE_COMMANDS`.
  - Worker allocates temporary buffers outside `self.store` (never touching user shards), clamps `iters` to `[1, 10]` and `nbytes` to `[65536, 16 MiB]` (further capped to `<= avail_bytes // 8`, and `<= 2 MiB` on CPU workers), runs 1 warmup plus `iters` H2D and D2H transfers, frees temporary buffers in `finally:`, and returns `h2d_gb_s`, `d2h_gb_s`, `pinned`, `backend`, `nbytes`, `iters`, and `tier1_enabled`.
  - Older workers that return `"Unknown RPC command"` produce a `SKIP` check so `densor doctor` remains backward compatible.
  - CUDA workers below `2.0 GB/s` in either direction warn for possible PCIe link downgrade or unpinned fallback.

### 5. Linux NVML Shim (`nvml`)

- On non-Linux hosts, with `--skip-nvml`, or on Linux hosts without real NVML, `/usr/bin/nvidia-smi`, or `DENSOR_NVML_SHIM_DIR`, emits a single `SKIP` check.
- Otherwise runs three checks:
  - `nvml.shim_lib`: verifies both `libnvidia-ml.so.1` and `densor-smi` exist in the shim directory (`DENSOR_NVML_SHIM_DIR`, `<repo_root>/nvml_shim`, or `~/densor/nvml_shim`).
  - `nvml.symbols`: compares defined dynamic `T`/`W` identifier symbols from `nm -D --defined-only` between real system `libnvidia-ml.so.1` and the shim library. Missing symbols (`real - shim`) fail with count and up to 5 sample names; extra stale `nvml*` symbols (`shim - real`) warn; exact parity passes.
  - `nvml.densor_smi`: runs `<shim_dir>/densor-smi -L` with a 2-second timeout and verifies exit code `0` and at least one `"GPU "` line in stdout.

## Concurrency, Wall-Time Budget, and Isolation Invariants

- **Budget:** Worker probes execute concurrently with a bounded default timeout (`1.0 s`). Subprocess checks (`otool`/`ldd`, `openssl`, `nm`, `densor-smi -L`) each enforce short timeouts (`1.0–2.0 s`). Local checks typically complete in under `0.5 s`.
- **No C++ rebuilds:** This feature does not modify `csrc/densor_backend.cpp`, `csrc/densor_net.cpp`, or `setup.py`.
- **Global runtime isolation:** `densor.doctor()` never connects, resets, or mutates `densor.RUNTIME._cluster`.
- **Zero shard leaks:** TCP `PUT`/`GET` probe shards use random 60-bit high shard IDs and are freed in `finally:`. `BENCH_DMA` uses ephemeral local tensors outside `ShardStore`.
- **Secret hygiene:** `auth_token` values are never logged or placed in `DoctorCheck.summary`, `details`, `remediation`, text output, or JSON output.

## Edge Cases and Backward Compatibility

- Workers running an older version without `BENCH_DMA` return `Unknown RPC command`, which doctor records as `SKIP` without failing the run.
- Missing `openssl`, `otool`, `ldd`, or `nm` binaries degrade gracefully without unhandled exceptions.
- Empty or malformed `~/.densor/cluster.json` files report `cluster.config` as `FAIL` rather than crashing with a traceback.
- CI cache restores preserve older `.so` mtimes than checked-out `csrc/` files; git-aware staleness checking avoids false warnings in CI while still catching local edits and stale checkouts.

## Verification Plan

1. Unit and integration tests in `tests/test_doctor.py`:
   - Local checks complete under 3 seconds and serialize to dict/JSON/text.
   - Mocked missing `_C`, mismatched `libtorch`, stale `csrc/densor_backend.cpp`, and missing `_net`.
   - Live in-process `DensorWorker` tests for RTT, TCP `PUT`/`GET` throughput, `BENCH_DMA`, zero shard leak, runtime isolation, and auth token success/failure without secret leakage.
   - Unreachable port, timeout, DNS failure, and legacy worker (`Unknown RPC command: BENCH_DMA`).
   - mTLS cert validation with generated `openssl` certs in `tmp_path` (valid, broad key permissions, expired, missing dir, non-loopback no-auth warning).
   - Platform-injected Linux NVML checks (missing shim, missing driver symbols, stale extra symbols, matching symbols, failing `densor-smi -L`, macOS skip).
   - Typer CLI tests for `densor doctor`, `densor-doctor`, `--json`, `--strict`, and exit codes.
2. CI smoke checks in `.github/workflows/ci.yml` for `densor --help`, `densor doctor --help`, `densor doctor --skip-network --json`, and `densor-doctor --skip-network --json`.
3. Static checks: `uvx ruff check`, `uvx ty check`, and AST guardrail tests in `tests/test_cli_and_logging.py`.
