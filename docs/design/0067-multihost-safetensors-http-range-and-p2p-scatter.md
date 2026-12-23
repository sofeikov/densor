# Multi-Host `safetensors`: HTTP Range Shard Reads and P2P Scatter (Issue #67)

## Problem and Motivation

`densor.load_safetensors(...)` (PR #52, #12) parses only the JSON header on the controller and dispatches `LOAD_SHARDS` descriptors to workers. Two multi-host bottlenecks remain:

1. **Full-file downloads on remote HuggingFace workers.** When a worker does not have a shard file locally, `_resolve_worker_shard_path` calls `huggingface_hub.hf_hub_download(...)` and downloads the entire `.safetensors` file even when that worker owns only a `1/N` dim-0 row slice.
2. **Controller-routed `PUT` fallback for local-only checkpoints.** When a checkpoint exists only on the controller host (for example, a freshly fine-tuned checkpoint with no shared filesystem), `_stream_missing_shards` sends every missing slice over controller `PUT` RPCs. On multi-worker clusters over LAN or Tailscale, the controller uplink becomes the bottleneck.

For example, with 4 workers loading a 40 GB checkpoint, each worker needs only ~10 GB of rows. Full-file downloads transfer 160 GB total from HuggingFace. Controller `PUT` streaming sends 40 GB out of the controller even when one worker already owns the file or can fan slices out over direct worker-to-worker links.

## Goals and Non-Goals

Goals:

- Fetch only each worker's assigned dim-0 byte ranges for HTTP/HTTPS URLs, `s3://` URIs, and HuggingFace Hub repo IDs.
- Coalesce nearby small byte ranges per shard URL and fetch disjoint spans in parallel with bounded concurrency and memory.
- Stream oversized single-shard HTTP Range reads in bounded chunks directly into Tier-2 NVMe or host memory.
- Scatter local-only checkpoints over direct P2P (`SEND_SHARD` / `RECV_SHARD`):
  - **Donor-worker scatter** when at least one worker already has the file locally (0 controller payload bytes).
  - **Seed-worker scatter** when no worker has the file locally (controller uploads bounded staging batches to one seed worker, then fans slices out over P2P).
- Keep zero new mandatory runtime dependencies (`http.client` / `ssl` / `urllib.parse` stdlib only; `boto3` imported lazily only for `s3://` URIs).
- Preserve PR #73's fail-closed `require_allowed_load_roots` behavior for local filesystem reads and enforce strict URL/host/redirect guards for HTTP Range reads.
- Keep backward compatibility with existing `load_safetensors(...)`, `resolve_safetensors_paths(...)`, and `LOAD_SHARDS` callers.

Non-goals:

- Editing C++ extensions (`csrc/` or `setup.py`).
- Full mTLS or daemon-managed credentials (tracked in #15 for `densord`).
- Quantized checkpoint unpacking or PEFT adapter loading (tracked in #66).

## Design

### 1. New Enums and Public API

Add two `StrEnum` types to `densor/enums.py` (re-exported from `densor`):

- `SafetensorsSourceKind`: `LOCAL = "local"`, `HTTP = "http"`, `S3 = "s3"`, `HF = "hf"`.
- `SafetensorsScatterMode`: `AUTO = "auto"`, `P2P = "p2p"`, `CONTROLLER = "controller"`.

Extend `load_safetensors(...)` and `load_and_assign_into_model(...)` with four keyword arguments:

- `http_range: bool = True` — enable HTTP Range header parsing and worker byte-range reads for HTTP, S3, and HF sources.
- `http_headers: Mapping[str, str] | None = None` — optional extra HTTP headers (for example `Authorization: Bearer ...` for private endpoints).
- `scatter: SafetensorsScatterMode | str = SafetensorsScatterMode.AUTO` — fallback strategy for missing local shard files:
  - `auto`: use P2P scatter when P2P is ready and at least 2 workers exist; fall back to controller `PUT` on transient P2P failure or single-worker missing groups.
  - `p2p`: require P2P scatter and raise `RuntimeError` if P2P is unavailable or fails.
  - `controller`: always use the legacy single-slice controller `PUT` streaming path.
- `scatter_seed_worker: int | str | None = None` — optional seed worker (index or name) used when no worker has the file locally.

For example, loading a private checkpoint over HTTP Range or scattering a local-only directory uses:

```python
import densor

# Remote HTTP/HTTPS or S3 checkpoint: workers fetch only their assigned row slices.
tensors = densor.load_safetensors("https://models.example.com/qwen/model.safetensors.index.json")
s3_tensors = densor.load_safetensors("s3://my-bucket/checkpoints/model/")

# Local-only checkpoint on the controller: stage on one seed worker and scatter via P2P.
local_tensors = densor.load_safetensors("./finetuned_ckpt", scatter="p2p", scatter_seed_worker=0)
```

### 2. Remote Source Resolution and Header Parsing

Add `densor/safetensors_http.py` containing URL validation, coalescing, a keep-alive stdlib `HttpRangeClient`, HTTP index resolution, and lazy `s3://` presigning.

`parse_safetensors_header_http(url, ...)` reads only the JSON header over HTTP Range:

1. Probe bytes `[0, 65536)` with `allow_clamp=True`.
2. Unpack the little-endian `<Q` header length prefix and validate `0 < header_len <= 100 MiB` and `8 + header_len <= total_size` (when `Content-Range` reports total size).
3. If `8 + header_len` exceeds the initial probe, fetch `[len(probe), 8 + header_len)` in one additional Range request.
4. Parse and validate tensor entries using the shared `_parse_safetensors_header_bytes(...)` helper.

For example, a 4 GiB shard with a 180 KiB header requires two small Range requests (64 KiB + 124 KiB) instead of downloading 4 GiB.

Remote source resolution in `_resolve_safetensors_entries(...)`:

- **`http://` / `https://` URLs:** If the URL ends in `.json`, fetch and validate the `weight_map` index via `resolve_http_index_urls(...)` (rejecting absolute paths, schemes, `..` segments, and cross-origin resolution). Otherwise treat it as a single `.safetensors` shard.
- **`s3://bucket/key` URIs:** Lazily import `boto3`, resolve a single `.safetensors` key, `.json` index, or prefix directory (honoring `subfolder` and `variant`), and generate presigned HTTPS URLs (`DENSOR_S3_PRESIGN_EXPIRES_S`, default `3600`).
- **HuggingFace repo IDs (`http_range=True`):**
  1. Check the local HF cache first (`snapshot_download(..., local_files_only=True)`). If cached locally, keep local `path` and attach `url = hf_hub_url(...)` (plus `Authorization: Bearer <token>` when a token is provided). Remote workers without local cache then use HTTP Range reads instead of full-file `hf_hub_download`.
  2. If not cached locally and `local_files_only=False`, list repository files via `HfApi(token=token).list_repo_files(...)`, resolve `subfolder`, `variant`, and any index JSON over HTTP, and construct `_ResolvedSafetensorsFile(path=None, source_kind=SafetensorsSourceKind.HF, url=hf_hub_url(...))`. Neither controller nor workers download full shard files.
  3. Fall back to `snapshot_download` only if `HfApi` is unavailable on the installed library or test mock.

`resolve_safetensors_paths(...)` passes `allow_remote_http=False` so its return type remains `list[Path]`.

### 3. `LOAD_SHARDS` Protocol Extension and Worker HTTP Range Loader

When `file_entry.url` is set and `http_range=True`, each `LOAD_SHARDS` descriptor adds:

- `http_url`: target HTTP/HTTPS URL string.
- `byte_start`: inclusive byte offset of this worker's shard slice inside the file.
- `byte_end`: exclusive byte offset of this worker's shard slice inside the file.
- `src_dtype`: original wire dtype name stored in the `.safetensors` file (used when casting to `dtype`).
- `http_headers` (optional): extra request headers dictionary.

For a `float32` tensor of shape `(64, 16)` starting at `data_offset=128`, worker 1 owning rows `[32, 64)` receives `byte_start = 128 + 32 * 16 * 4 = 2176` and `byte_end = 128 + 64 * 16 * 4 = 4224`.

On the worker (`densor/worker/safetensors.py`):

- Descriptors **without** `http_url` follow the exact existing `_resolve_worker_shard_path` path, preserving PR #73's fail-closed check before `Path.exists()` or `hf_hub_download()`.
- Descriptors **with** `http_url`:
  - If `path` is non-empty and local filesystem reads are permitted (`not (self.allowed_load_roots is None and self.require_allowed_load_roots)`), prefer local `safe_open` when the file exists and passes `allowed_load_roots`. If the local path is missing or outside `allowed_load_roots`, continue to the HTTP Range path instead of failing.
  - Validate `http_url` with `validate_http_url(http_url, allowed_http_hosts=self.allowed_http_hosts)` before sending any network request.
- `_load_http_range_group(...)` runs outside `self.lock`:
  - Zero-byte slices (`byte_end == byte_start` or empty shape) allocate an empty tensor directly with 0 HTTP requests.
  - Remaining slices are sorted and merged by `coalesce_byte_ranges(...)` when the gap is at most `DENSOR_HTTP_RANGE_MERGE_GAP_BYTES` (default `64 KiB`) and the merged span is at most `DENSOR_HTTP_RANGE_MAX_SPAN_BYTES` (default `32 MiB`).
  - Coalesced spans run in parallel in a bounded `ThreadPoolExecutor` (`DENSOR_HTTP_RANGE_CONCURRENCY`, default `4`, clamped `1..16`).
  - Normal spans (`<= max_span_bytes`) fetch into one buffer, slice out each descriptor's bytes, unpack via `protocol.unpack_tensor`, cast if `src_dtype != final_dtype`, and commit to Tier-0, Tier-1, or Tier-2.
  - Oversized single-shard spans (`> max_span_bytes`) allocate the target Tier-2 or host tensor up front and stream bytes in bounded chunks through `fetch_range_into(...)` so peak RAM stays bounded.
  - If the server replies `200 OK` without Range support (`HttpRangeNotSupportedError`) and the descriptor carries `hf_repo_id` + `hf_filename` with local HF reads allowed, log a warning and fall back to `hf_hub_download` + `safe_open`. Otherwise propagate the error.

Workers expose cumulative `http_range_requests` and `http_range_bytes` counters in `INFO` telemetry and in `LOAD_SHARDS` responses.

### 4. Security Guards for HTTP Range

- **Scheme check:** Allow only `http` and `https`. Reject `file://`, `ftp://`, and other schemes with `PermissionError` or `ValueError`.
- **Metadata/link-local block:** Reject IP literals in `169.254.0.0/16` and `fe80::/10` unless explicitly matched by `--allowed-http-hosts`.
- **Host allowlist:** Workers accept `--allowed-http-hosts` (env `DENSOR_ALLOWED_HTTP_HOSTS`), supporting comma-separated exact hostnames and `*.suffix` wildcards (matching `suffix` and `*.suffix`). Check the initial URL and every redirect target.
- **Redirect handling:** Follow `301`/`302`/`303`/`307`/`308` up to 10 hops. Strip `Authorization`, `Cookie`, and `Proxy-Authorization` whenever `(scheme, host, port)` changes.
- **Identity encoding:** Always send `Accept-Encoding: identity` so servers do not gzip-compress raw tensor byte slices.
- **Redaction:** `redact_url(url)` removes userinfo, query strings (for example presigned S3 signatures), and fragments from logs and error messages.
- **Local guard preservation:** Non-loopback workers without `--allowed-load-roots` still fail closed on local/HF-only `LOAD_SHARDS` reads while permitting validated `http_url` descriptors without touching the local filesystem.

### 5. Local-Only P2P Scatter

When `_dispatch_load_chunks(...)` records `missing_file` results for local checkpoints, it tracks `file_donors: dict[Path, tuple[int, str]]` for any worker that successfully loaded that file locally.

- **Path A: Donor-worker scatter.** When a donor worker `(donor_w, donor_path)` exists for a file, the controller sends zero tensor payload bytes:
  1. Group missing shards for that file into bounded waves (`DENSOR_SCATTER_BATCH_BYTES`, default `64 MiB`; `scatter_max_jobs = 32`).
  2. Allocate temporary shard IDs on `donor_w` and load the missing slices from local disk via `LOAD_SHARDS`.
  3. Dispatch paired `SEND_SHARD` (on `donor_w`) and `RECV_SHARD` (on each missing worker) jobs in parallel via `RUNTIME._p2p_safe_dispatch(jobs)`.
  4. Update shard tier tracking and `tier2_sids` from the `"tier"` field returned by `_execute_recv_shard` (and local `_execute_send_shard`).
  5. `FREE` all temporary donor shards in a `finally:` block.
- **Path B: Seed-worker scatter.** When no worker has the file locally (controller-only checkpoint):
  1. Select `seed_w` from `scatter_seed_worker` (index or worker name), or worker `0` if present in the missing set, or the lowest missing worker index.
  2. If `scatter == SafetensorsScatterMode.AUTO` and only one distinct worker is missing shards for that file, use `_stream_missing_shards` directly.
  3. Open `safe_open` once per file and group missing slices by tensor sorted by `(start, end)`.
  4. For a single slice owned only by `seed_w`, send one direct `PUT` to its final `shard_id`.
  5. For multi-worker slices, pack contiguous row slices into bounded `scatter_batch_bytes` waves, send one `PUT` to `seed_w` at a temporary `stage_sid`, and dispatch paired local/remote `SEND_SHARD` (with `src_elem_start` / `elem_count`) and `RECV_SHARD` jobs in parallel via `RUNTIME._p2p_safe_dispatch(jobs)`.
  6. Update shard tier tracking and `tier2_sids` from job result `"tier"` fields, and `FREE` `stage_sid` on `seed_w` in a `finally:` block.

For example, with 3 workers and a controller-only 120 MiB tensor sharded as 40 MiB per worker, the controller uploads one 120 MiB staging tensor to worker 0 (0 `PUT`s to workers 1 and 2). Worker 0 copies its 40 MiB locally and streams 40 MiB each to workers 1 and 2 over P2P, then frees the staging shard.

## Concurrency, Error Propagation, and Backward Compatibility

- **Locking:** Both HTTP Range network I/O and local `safe_open` run outside `DensorWorker.lock`. The worker acquires `self.lock` only for budget checks, shard commits, and telemetry counter updates.
- **Connection reuse and retries:** `HttpRangeClient` pools keep-alive sockets per `(scheme, host, port)` with a lock and retries transient HTTP/socket failures (`429`, `500`, `502`, `503`, `504`, `ConnectionResetError`, `RemoteDisconnected`, `TimeoutError`, `BrokenPipeError`) up to 3 attempts with short bounded backoff (`0.05 s`, `0.15 s`, honoring capped `Retry-After`). A stream into a tensor continues at the byte where it stopped, and gives up after five attempts without new data.
- **Cleanup:** Both donor-worker and seed-worker scatter paths free temporary shards in `finally:` blocks, including on P2P failure.
- **Explicit vs. auto scatter:** `scatter="p2p"` raises immediately when P2P is unavailable or fails. `scatter="auto"` falls back to `_stream_missing_shards` and increments `RUNTIME._p2p_fallback_count`.
- **Tier tracking:** `_execute_send_shard` (local branch) and `_execute_recv_shard` include `"tier"` in their result dicts so `load_safetensors(..., prefetch=True)` queues Tier-2 shards received via P2P scatter.
- **Backward compatibility:** Older `LOAD_SHARDS` callers omit `http_url` and work unchanged. Existing `resolve_safetensors_paths(...)` callers continue receiving `list[Path]`. Existing `load_safetensors(..., scatter="controller")` preserves exact single-slice controller `PUT` streaming behavior.

## Environment Variables and Worker Flags

- `--allowed-http-hosts` / `DENSOR_ALLOWED_HTTP_HOSTS`: comma-separated exact hostnames or `*.suffix` wildcards allowed for worker HTTP Range reads.
- `DENSOR_HTTP_RANGE_CONCURRENCY`: per-worker parallel Range span workers (default `4`, clamped `1..16`).
- `DENSOR_HTTP_RANGE_MERGE_GAP_BYTES`: maximum gap merged between adjacent Range requests (default `65536`).
- `DENSOR_HTTP_RANGE_MAX_SPAN_BYTES`: maximum size of one merged Range span before streaming individually (default `33554432`).
- `DENSOR_HTTP_RANGE_TIMEOUT_S`: per-request HTTP timeout in seconds (default `30.0`).
- `DENSOR_S3_PRESIGN_EXPIRES_S`: presigned URL lifetime in seconds for `s3://` URIs (default `3600`).
- `DENSOR_SCATTER_BATCH_BYTES`: maximum staging tensor bytes per P2P scatter wave (default `67108864`).

## Verification Plan

1. Unit and integration tests in `tests/test_safetensors_multihost.py` using a local `ThreadingHTTPServer` supporting `Range`, redirects, auth-header inspection, and no-Range mode:
   - Single-probe and multi-request HTTP Range header parsing, malformed/oversized rejection, and `416` clamping.
   - Multi-worker HTTP Range `load_safetensors` parity across `float32`, `bfloat16`, `float8_e4m3fn`, `int64`, 0-D scalars, empty tensors, and dtype casting, verifying byte-range efficiency (`total_bytes_served < file_size` and worker `http_range_bytes` counters).
   - Range coalescing and oversized single-shard streaming directly into Tier-2 NVMe.
   - HTTP `.safetensors.index.json` resolution plus traversal and cross-origin rejection.
   - Same-origin and cross-origin redirects with `Authorization` stripping on origin change.
   - HTTP `200 OK` without Range support raising `HttpRangeNotSupportedError` and falling back to `hf_hub_download` only when HF coordinates are present and local reads are permitted.
   - Security checks: scheme rejection, link-local metadata IP blocking, `--allowed-http-hosts` exact and wildcard rules, URL redaction, and preserving `require_allowed_load_roots=True` for local/HF-only reads.
   - `s3://` resolution with mocked `boto3` and clear error when `boto3` is absent.
   - HF repo ID HTTP Range path with mocked `HfApi.list_repo_files` and `hf_hub_url`, confirming zero calls to `snapshot_download` or `hf_hub_download`.
   - Donor-worker P2P scatter (0 controller `PUT` bytes, 0 leaked temp shards, Tier-2 + `prefetch=True`).
   - Seed-worker P2P scatter (controller `PUT` only to seed worker, custom seed by index and name, dtype casting, scalars, empty tensors, Tier-2 spill, cleanup on simulated P2P error).
   - `scatter="p2p"` error when P2P is disabled, `scatter="auto"` fallback on P2P failure, and CLI `--help` exposure of `--allowed-http-hosts`.
2. Update `tests/test_safetensors_tier2.py` to test explicit `scatter=SafetensorsScatterMode.CONTROLLER`.
3. Run `ruff`, `ty`, targeted `pytest`, update `README.md` and GitHub Pages docs (`docs/` and `slides.html`), push, mark PR ready, and verify all GitHub Actions CI checks pass.
