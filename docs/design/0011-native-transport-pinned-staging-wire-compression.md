# Design Doc 0011: Native Data-Plane Transport, Pinned Staging Buffers, and Wire Compression

- **Issue:** [#11 — C++ / Rust data-plane transport engine with pinned staging buffers & wire compression](https://github.com/sofeikov/densor/issues/11)
- **Milestone:** [#8 — v0.3](https://github.com/sofeikov/densor/issues/8)
- **Status:** Accepted (Design-First Commit)

---

## 1. Problem & Motivation

`densor/protocol.py` implements `!QQ` frame encoding and blocking socket I/O in Python. `pack_tensor()` converts a tensor through `.contiguous().numpy().tobytes()`, and `unpack_tensor()` copies every received payload into a fresh `bytearray(raw)` before wrapping it with `torch.frombuffer()`. On multi-hundred-megabyte transfers this means:

1. Python writer/reader threads hold the GIL while acquiring/releasing buffers and performing framing bookkeeping, serializing concurrent worker streams.
2. Every large upload/download allocates and copies through Python `bytes`/`bytearray` objects, in addition to the unavoidable device/host copy.
3. Host staging allocations are freed and re-allocated per transfer, defeating reusable pinned host memory for CUDA D2H/H2D copies.
4. There is no way to trade a little lossy floating-point precision or spend CPU cycles on compression to reduce traffic over WAN/Wi-Fi links.

This document defines a native C++ data-plane extension (`densor._net`), reusable pinned staging buffers, and opt-in wire compression/dtype conversion while preserving all async pipelining, `BATCH` coalescing, session-lease, and backward-compatibility guarantees from Design Doc 0003.

---

## 2. Goals & Non-Goals

### Goals
- Implement `!QQ` framing, blocking send/recv loops, and payload buffer ownership in C++ with the GIL released during socket I/O.
- Use `densor._net.WirePayload` as a zero-copy, buffer-protocol host buffer for large RPC payloads; avoid Python `bytes`/`bytearray` copies in the `PUT`/`GET` hot path.
- Maintain a process-wide native staging buffer pool (`StagingPool`) with reusable pinned host allocations (via PyTorch's pinned CPU allocator, equivalent to `cudaHostAlloc` on CUDA builds) and unified/page-aligned buffers on MPS/CPU.
- Support opt-in LZ4 framing and BF16/FP8 (`fp8_e4m3fn`, `fp8_e5m2`) wire casting with per-frame capability negotiation and automatic raw fallback.
- Keep the existing Python protocol implementation as a fallback when `densor._net` is not built (`DENSOR_SKIP_EXT_BUILD=1` or unsupported platforms).

### Non-Goals
- Changing the `!QQ` frame header layout or requiring new RPC commands. All wire extensions are optional JSON header fields negotiated through `PING`.
- Replacing the existing Python FIFO request/response scheduler, `BATCH` coalescer, or session lease state machine.
- Supporting Windows in the native extension; Python fallback remains available.
- Backing PyTorch MPS tensor storage directly with `MTLResourceStorageModeShared`. The native MPS/CPU pool uses reusable shared host buffers; direct Metal resource tensor integration is deferred because PyTorch does not expose MPS storage allocation hooks.
- Lossless semantics for wire dtype casting: BF16/FP8 casting is explicitly opt-in and lossy by design.

---

## 3. Architecture & Wire Design

### 3.1 Native Extension (`densor._net`, `csrc/densor_net.cpp`)

The extension is built by `setup.py` as a separate `CppExtension` alongside `densor._C`, using the already-required Torch/pybind11 toolchain. C++ (rather than C) is used for RAII ownership of buffers/tensors and `std::shared_ptr` lifetime management, `std::mutex`/`std::atomic` synchronization, exception-safe cleanup, and pybind11's buffer-protocol integration that already ships with Torch extensions. Pure C would require manual CPython refcounting/buffer-protocol boilerplate and custom RAII equivalents without reducing build dependencies.

Exposed API:

| Symbol | Purpose |
|---|---|
| `WirePayload` | Ref-counted contiguous byte buffer exposing Python buffer protocol, `len()`, slicing views, truthiness, and `bytes()` compatibility. |
| `send_frame_fd(fd, header_bytes, payload, timeout)` | Sends `!QQ` + JSON header + payload using `sendmsg`/`send` loops with `MSG_DONTWAIT` + `poll` timeout handling, GIL released. |
| `recv_frame_fd(fd, timeout)` | Reads header and payload with GIL released; receives directly into a pooled staging lease when possible; enforces header/payload bounds. |
| `payload_from_tensor(tensor)` | Zero-copy `WirePayload` view for contiguous CPU tensors; otherwise copies into a pooled CPU/pinned buffer and returns a view. |
| `payload_copy_from_tensor(tensor)` | Snapshot copy into a pooled CPU/pinned staging buffer (used for asynchronous PUT and mutable worker shards so later source mutation cannot race with the wire). |
| `tensor_from_payload(payload)` | Zero-copy `uint8` Torch tensor backed by the payload buffer with a custom deleter retaining the buffer/lease until the tensor is collected. |
| `cast_to_wire(payload, orig_dtype, wire_dtype)` / `cast_from_wire(payload, wire_dtype, orig_dtype, scale)` | Native floating-point conversion including BF16 and FP8 E4M3FN/E5M2 with per-segment scale. |
| `lz4_compress(payload)` / `lz4_decompress(payload, raw_nbytes)` | Minimal LZ4 block-format compatible encoder/decoder operating natively on `WirePayload` buffers with `kMaxPayloadBytes` (16 GiB) bounds enforcement. |
| `concat_payloads(payloads)` | Single native copy concatenating encoded segments into one pooled buffer. |
| `configure_staging_budget(bytes)` / `staging_stats()` / `codec_stats()` | Staging pool configuration, pool telemetry, and wire codec counters. |

Python facade `densor/transport.py` wraps optional import, configuration resolution, wire encoding/decoding metadata, and fallback behavior.

### 3.2 Staging Buffer Pool

- Process-global `StagingPool` with size-class reuse, configurable byte budget (`DENSOR_STAGING_POOL_BYTES`, default 64 MiB; supports integer bytes or human-readable sizes such as `"128MiB"`), and thread-safe free lists.
- Uses `at::hasCUDA()` (with an atomic fallback latch) to allocate pinned host buffers via `at::empty(..., pinned_memory(true))` on CUDA builds while avoiding C++ exception overhead on CPU/macOS builds.
- Returned `std::shared_ptr` blocks carry a release hook that returns the block to the pool (or frees it immediately outside the mutex when the budget was lowered or set to `0`) when the last `WirePayload` or tensor view is destroyed. When a new size class would exceed the budget, idle cached blocks from other classes are evicted first (`staging_stats()["freed"]`) outside the pool mutex so large transfers can reuse the budget without GC re-entrancy deadlocks; blocks still exceeding the budget are served as non-pooled allocations so correctness never depends on pool capacity.
- Large receive buffers are allocated directly from the pool; payloads are filled in-place by the native recv loop, avoiding intermediate byte strings. Long-lived CPU worker Tier-0 and Tier-1 shard storage clones incoming `WirePayload`-backed CPU tensors into tightly-sized regular/pinned tensors so persistent shards do not pin `StagingPool` blocks.
- Large `GET`/`GET_SLICE` responses and `PUT` uploads use `WirePayload` snapshot copies backed by pooled buffers; contiguous CPU views are available through `payload_from_tensor()` where caller ownership guarantees immutability. `unpack_tensor()` wraps native payloads via `tensor_from_payload()` and zero-copy dtype/shape views instead of copying into `bytearray`.
- Telemetry reports pooled bytes, in-use bytes, allocation count, reuse hits, and budget fallback count.

### 3.3 Wire Codec Metadata & Negotiation

The frame layout remains `!QQ` (`header_len`, `payload_len`) + UTF-8 JSON header + payload bytes. All extensions are optional fields in the JSON header.

**Capability negotiation:** `PING` responses add `"wire_capabilities": {"compression": ["lz4"], "wire_dtypes": ["bf16", "fp8_e4m3fn", "fp8_e5m2"]}` reflecting the worker's configured enabled features. When a `WorkerClient` has wire features configured, it probes `PING` once per new connection before using extensions; legacy workers omit the field, so the client stays raw. Requests advertise accepted response encodings in `"accept_wire": {"compress": "...", "dtype": "..."}`.

**Header metadata:** encoded frames include:
```json
"wire": {
  "codec": "lz4" | "none",
  "wire_dtype": "bf16" | "fp8_e4m3fn" | "fp8_e5m2",
  "raw_nbytes": 4194304,
  "segments": [
    {
      "dtype": "float32",
      "wire_dtype": "fp8_e4m3fn",
      "scale": 0.001234,
      "nbytes": 4194304,
      "wire_nbytes": 1048576
    }
  ]
}
```
`raw_nbytes` is present when `codec == "lz4"` and equals the uncompressed byte length of the (possibly cast) payload. When dtype casting is applied, `wire_dtype` and `segments` are emitted; each segment records its original `dtype`, target `wire_dtype` (or `""` if uncast, such as `float16`/`bfloat16` under `wire_dtype="bf16"`), positive finite FP8 absmax `scale`, original `nbytes`, and `wire_nbytes`. The receiver validates all sizes, decompresses, and casts back to the original dtype; `wire` is removed from the header before Python dispatch so handlers observe the unchanged logical request/response.

**Ordering:** cast → compress. Compression is attempted only for payloads at least `DENSOR_WIRE_COMPRESS_MIN_BYTES` (default 4096); if LZ4 output is not smaller than the input, the frame falls back to `codec: "none"`. Cast is applied only to floating-point tensor descriptors (`float16`, `bfloat16`, `float32`, `float64`); int/bool/complex/unknown payloads skip casting. If neither layer applies, no `wire` metadata is emitted and raw bytes are sent.

**Single-tensor hot paths:** `PUT` request and `GET`/`GET_SLICE` response headers already carry `shape` and `dtype`; these derive a one-segment descriptor automatically. Multi-tensor payload frames can supply `wire_segments` metadata; otherwise they remain eligible for LZ4 only (no dtype casting without descriptors).

### 3.4 Configuration

- Worker CLI: `--compress off|lz4`, `--wire-dtype off|bf16|fp8_e4m3fn|fp8_e5m2`, `--staging-pool-bytes SIZE`.
- Environment: `DENSOR_WIRE_COMPRESS`, `DENSOR_WIRE_DTYPE`, `DENSOR_WIRE_COMPRESS_MIN_BYTES`, `DENSOR_STAGING_POOL_BYTES`.
- `WorkerClient` / `ClusterClient` kwargs: `wire_compress`, `wire_dtype`, `staging_pool_bytes`; controller-side environment defaults resolved at construction.
- Canonical `WireCompression` and `WireDtype` `StrEnum` members live in `densor/enums.py`.

---

## 4. Concurrency, Lifetime & Error Invariants

1. **GIL-free I/O:** Native send/recv hold the GIL only to acquire/release Python buffer views; all polling and socket syscalls run with the GIL released, so concurrent worker streams do not serialize in Python.
2. **Socket ownership unchanged:** Existing `WorkerClient` writer/reader threads remain the sole owners of each socket direction; there is exactly one in-flight `send_frame_fd` call per socket at a time per direction, matching the existing pipeline invariants.
3. **Buffer lifetime:** A `WirePayload` or tensor owning a staging lease keeps the pool block alive until collected. Native send completes before returning, so a payload sent synchronously cannot be recycled mid-wire. `tensor_from_payload` transfers ownership into PyTorch via a custom deleter. Asynchronous `PUT` and worker `GET` paths snapshot source data into a staging lease while holding the required worker/client semantics, preventing mutation races with later ops.
4. **Timeout/error mapping:** Native `poll` deadlines map to Python `OSError` timeouts; EOF maps to `EOFError`; connection resets/EPIPE map to `OSError`/`BrokenPipeError`-compatible errors caught by existing reconnect logic. Partial reads/writes and `EINTR` are retried; malformed/negative/oversized frame lengths raise before allocation.
5. **Async/batch compatibility:** Wire encoding never changes `cmd_seq`/`wire_seq` ordering, response FIFO matching, `BATCH` stop-on-error behavior, legacy `BATCH` fallback, session registration, or deferred async error propagation.
   - **Daemon-thread shutdown safety:** Native blocking calls release the GIL through a custom `GilRelease` guard whose destructor is `noexcept(false)`. CPython terminates daemon threads during interpreter finalization via `pthread_exit()` forced unwinding from `take_gil()`; allowing that unwind out of the guard prevents `std::terminate` when worker/server daemon threads are still in native socket I/O at exit. torch has no such guard, so a worker stops all its threads before the interpreter shuts down (see [worker-shutdown.md](worker-shutdown.md)).
6. **Backward compatibility:** Legacy peers exchange raw frames. New workers decode wire-tagged frames transparently; unknown/invalid `wire` metadata raises an RPC error rather than corrupting payloads. Compression/dtype flags default off.
7. **No regression when native extension absent:** Python fallback implements identical raw framing; wire codec helpers report unavailable and skip extension metadata unless explicitly requested (then raise clear error).

---

## 5. Edge Cases & Tradeoffs

- Zero-length payloads bypass the pool and stay `b""` on the Python boundary.
- Sliced `WirePayload` views share the underlying lease; creating many small slices does not copy.
- Pool exhaustion serves regular allocations; high-water telemetry records fallback.
- `bytes(payload)` remains available for explicit legacy conversions/tests but is not used in hot paths.
- Incompressible payloads fall back to raw without failing; invalid LZ4 streams or mismatched `raw_nbytes` are rejected before casting.
- FP8 scaling uses per-segment absmax with representable max 448 (`e4m3fn`) / 57344 (`e5m2`); all-zero tensors use scale 1.0. Native scaling divides directly by `scale` (`v / scale`) to avoid reciprocal overflow on tiny `float64` values, and `e4m3fn` maps `±Inf` to NaN (`sign | 0x7f`) matching OCP E4M3FN / `torch.float8_e4m3fn`.
- Lossy cast is opt-in; both controller and worker must enable compatible settings and negotiate via `PING`.
- Pin memory allocation may fail on some CI environments; the pool transparently falls back to page-aligned regular CPU storage.

---

## 6. Verification Plan

1. **Native framing parity (`tests/test_native_transport.py`):** byte-for-byte parity with Python framing for empty/large/multi-chunk payloads, partial reads/writes, EOF/timeout errors, and malformed length rejection.
2. **Zero-copy & staging lifecycle:** `WirePayload` buffer protocol/slicing, `payload_from_tensor` view lifetime while source tensor is alive, `tensor_from_payload` lease return to pool after GC, pool budget/reuse/fallback stats, and no Python `bytes`/`bytearray` payload allocation on the PUT/GET hot path.
3. **Wire codecs:** LZ4 roundtrip/compressibility fallback/invalid stream rejection; BF16/FP8 cast accuracy, scale metadata, dtype/shape restoration, non-float skip, threshold behavior; negotiation with legacy `PING` lacking capabilities; fallback to raw.
4. **Integration:** `DensorWorker` + `WorkerClient` PUT/GET/op parity with wire compression/dtype enabled, async batching/error tests unchanged with native protocol, and Python fallback path.
5. **Existing gates:** `uvx ruff check densor nvml_shim scripts tests`, `uvx ty check`, full pytest non-judge and judge suites.
6. **Documentation:** update `README.md`, `docs/index.html`, `docs/architecture.html`, `docs/quickstart.html`, `docs/proof.html`, `docs/slides.html` (and root `slides.html`), and relevant widget/telemetry references.

---

## 7. Implementation Order

1. Design doc commit.
2. `csrc/densor_net.cpp` + `setup.py` build wiring + `densor/transport.py`.
3. Native framing/buffer integration in `densor/protocol.py`, `densor/worker.py`, `densor/runtime.py`.
4. Staging pool + zero-copy tensor payload paths.
5. Wire negotiation, LZ4/BF16/FP8 codecs, CLI/env configuration.
6. Tests, telemetry, docs.
