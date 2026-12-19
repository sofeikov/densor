# Worker RPC Authentication and Safe Non-Loopback `LOAD_SHARDS` Defaults (Issue #69)

## Problem and Motivation

Full mTLS authentication and auto-discovery are planned for `densord` in v0.4 (#15). Today, `densor.worker` accepts unauthenticated controller RPCs such as `LOAD_SHARDS`, `P2P_CONFIGURE`, `PUT`, and `GET`. When a worker binds to a non-loopback address (for example `0.0.0.0`) without `--allowed-load-roots`, any reachable client can ask the worker to read local `.safetensors` files from arbitrary paths.

For example, running `python -m densor.worker --host 0.0.0.0 --port 7701` currently allows any host on the LAN or Tailscale tailnet to send `P2P_CONFIGURE` or `LOAD_SHARDS` without a shared secret or path restriction.

## Goals and Non-Goals

Goals:

- Add optional shared-token authentication (`--auth-token` / `DENSOR_AUTH_TOKEN`) for controller-to-worker RPC connections.
- Reject missing or invalid tokens on frame 0 before any controller RPC runs, without logging or echoing the token.
- Default non-loopback workers to fail closed on `LOAD_SHARDS` filesystem reads unless `--allowed-load-roots` or `--allow-unrestricted-load-roots` is explicitly configured.
- Warn clearly at startup when a worker binds to a non-loopback address without authentication or with unrestricted load roots.
- Keep zero overhead and full backward compatibility for unauthenticated loopback clusters.

Non-goals:

- Transport encryption or mutual TLS (tracked in #15 for `densord`).
- Changing the P2P `PEER_HELLO` peer-to-peer handshake token flow from #10.
- Editing C++ extensions (`csrc/` or `setup.py`).

## Design

### 1. Connection-Level `RpcCommand.AUTH` Handshake

Add `RpcCommand.AUTH = "AUTH"` to `densor/enums.py` and include it in `CONTROL_NO_DELAY_COMMANDS` and `NON_BATCHABLE_COMMANDS`.

Each controller TCP connection to a worker runs the following frame-0 rule in `_serve_client`:

- Initialize `authenticated = (worker.auth_token is None)`.
- Keep frame-0 `PEER_HELLO` unchanged for direct P2P worker-to-worker links (which already authenticate via their `P2P_CONFIGURE` token).
- If `req.get("cmd") == RpcCommand.AUTH.value`:
  - When `worker.auth_token is None`, reply `{"ok": True, "authenticated": False, "auth_required": False}` (preserving `seq`) and continue.
  - When `worker.auth_token is not None`, compare `req.get("token")` with `hmac.compare_digest` (requiring `isinstance(token, str)`).
  - On mismatch, reply `{"ok": False, "error": "PermissionError: Authentication failed: invalid auth token"}` (preserving `seq`), log a warning without the token value, and close the socket.
  - On match, set `authenticated = True`, reply `{"ok": True, "authenticated": True, "auth_required": True}` (preserving `seq`), increment `frame_idx`, and continue.
- For any other command when `not authenticated`, reply `{"ok": False, "error": "PermissionError: Authentication required: send AUTH with valid token first"}`, log a warning with `conn_id` and `cmd`, and close the socket.

For example, an authenticated controller opens a TCP socket, sends `{"cmd": "AUTH", "token": "<secret>"}` as frame 0, waits for `{"ok": true, "authenticated": true, "auth_required": true}`, and then sends `REGISTER_SESSION`, `PING`, or op RPCs on the same socket.

`DensorWorker.handle()` also handles `RpcCommand.AUTH` for direct in-process calls, includes `"auth_required": self.auth_token is not None` in `PING`, and rejects `AUTH` nested inside `BATCH` with `ValueError`.

### 2. Token Resolution and Propagation

- Helper `resolve_auth_token(auth_token=None)` in `densor/client.py` returns the stripped token if provided, otherwise reads `DENSOR_AUTH_TOKEN` from the environment (returning `None` for empty/whitespace values).
- `densor.worker` accepts `--auth-token` (env `DENSOR_AUTH_TOKEN`, `show_default=False`) and forwards it to `DensorWorker(..., auth_token=...)`.
- `WorkerClient` accepts `auth_token: str | None = None` and calls `_authenticate_on_sock(new_sock)` immediately after opening every socket in both `_send_and_recv_direct_locked` and `_writer_loop`, before `_register_session_on_sock` and `_probe_wire_on_sock`.
- `ClusterClient`, `DensorRuntime.connect`, `densor.connect`, and `LocalCluster` accept `auth_token: str | None = None` and forward it to workers/clients.
- `discover_endpoints()` and `parse_workers_spec()` preserve an optional `"auth_token"` field on JSON `DENSOR_WORKERS` or `cluster.json` entries.
- `ClusterClient` prefers per-endpoint `"auth_token"` over the cluster-level default.
- `ClusterPoller` forwards per-endpoint `"auth_token"` to each `WorkerClient` while keeping `self.endpoints` sanitized to `{"name", "host", "port"}` so tokens never appear in dashboard state or logs.
- `scripts/start_cluster.sh` forwards `DENSOR_AUTH_TOKEN` via environment variable (never on the command line argv) and forwards `DENSOR_ALLOWED_LOAD_ROOTS` / `DENSOR_ALLOW_UNRESTRICTED_LOAD_ROOTS` when set.

### 3. Safe Non-Loopback `LOAD_SHARDS` Defaults

Helper `_is_loopback_host(host: str) -> bool` in `densor/worker/cli.py`:

- Strips whitespace and optional IPv6 brackets (`[::1]` -> `::1`).
- Returns `True` for `"localhost"` or any address where `ipaddress.ip_address(cleaned).is_loopback` is `True` (`127.0.0.0/8`, `::1`).
- Returns `False` for `0.0.0.0`, `::`, `""`, LAN/Tailscale IPs, and hostnames.

`densor.worker` adds `--allow-unrestricted-load-roots` (env `DENSOR_ALLOW_UNRESTRICTED_LOAD_ROOTS`, default `False`). At startup:

```text
require_allowed_load_roots = (not is_loopback) and (allowed_load_roots is None) and (not allow_unrestricted_load_roots)
```

For example, starting a worker with `--host 0.0.0.0 --port 7701` and no root allowlist sets `require_allowed_load_roots = True` and logs a warning. Starting the same worker with `--allowed-load-roots /models` sets `require_allowed_load_roots = False` and restricts reads to `/models`. Starting with `--host 127.0.0.1` keeps local developer workflows unrestricted.

In `densor/worker/safetensors.py`:

- At the top of `_resolve_worker_shard_path`, before calling `cand.exists()` or `hf_hub_download()`, fail closed via `_check_allowed_load_roots` when `self.allowed_load_roots is None and self.require_allowed_load_roots`.
- `_check_allowed_load_roots` raises `PermissionError` explaining how to pass `--allowed-load-roots` or `--allow-unrestricted-load-roots`.

On non-loopback binds, `run_worker` also emits clear warnings when:

- no `--auth-token` / `DENSOR_AUTH_TOKEN` is configured,
- `LOAD_SHARDS` filesystem reads are disabled pending `--allowed-load-roots`, or
- `--allow-unrestricted-load-roots` is explicitly enabled.

Startup `INFO` logs report `auth=enabled` or `auth=disabled` and never print the token value.

## Telemetry and Dashboard

- `DensorWorker._info()` includes `"auth_enabled": self.auth_token is not None` and `"require_allowed_load_roots": bool(self.require_allowed_load_roots)`.
- `densor.smi._normalize_worker_info()` propagates `"auth_enabled"`.
- `densor.dashboard.schemas.WorkerMetrics` adds `auth_enabled: bool = False` (populated in `densor/dashboard/state.py`).
- `frontend/src/api/schema.d.ts` is regenerated with `bun run gen:types`.

## Concurrency, Reconnect, and Error-Propagation Invariants

- **Reconnect safety:** `_authenticate_on_sock` runs on every new TCP socket before session registration or wire probing, in both sync and async writer paths.
- **No silent auth failures:** `_probe_wire_on_sock` raises `WorkerError` if `PING` returns `ok=False`. `ClusterClient.register_session(best_effort=True)` only catches `(ConnectionError, OSError)`, so `WorkerError` from failed auth propagates immediately.
- **No transient retry on bad token:** `_send_and_recv_direct_locked` and `_writer_loop` only retry `(EOFError, OSError, BrokenPipeError, ConnectionResetError)`, so `WorkerError` from `AUTH` fails fast on the first attempt.
- **Token secrecy:** Token strings never appear in exception messages, `INFO` telemetry, startup logs, warning logs, or `ClusterPoller.endpoints`.
- **No `BATCH` smuggling:** `AUTH` is in `NON_BATCHABLE_COMMANDS` and is explicitly rejected inside `DensorWorker.handle()`'s `BATCH` loop.

## Backward Compatibility

- Workers without `--auth-token` require zero extra frames from clients.
- Workers without `--auth-token` still accept a frame-0 `AUTH` request cleanly (`ok=True, authenticated=False, auth_required=False`).
- Loopback workers (`127.0.0.1`, `::1`, `localhost`) keep existing `LOAD_SHARDS` behavior unchanged.
- `auth_enabled` defaults to `False` in `WorkerMetrics` and `densor.smi` for older workers.

## Verification Plan

1. **Tests (`tests/test_worker_auth_and_load_roots.py`):**
   - Valid token handshake across `PING`, `INFO`, `PUT`/`GET`, `BATCH`, `LOAD_SHARDS`, `P2P_CONFIGURE`, and reconnect.
   - Wrong token rejected on frame 0 with `WorkerError` and closed socket; token value absent from error and logs.
   - Missing token rejected on frame 0 in both sync and async pipeline paths (and with `wire_compress`).
   - `DENSOR_AUTH_TOKEN` environment pickup across `WorkerClient`, `ClusterClient`, `densor.connect`, and `ClusterPoller`.
   - Per-endpoint `auth_token` override with sanitized `ClusterPoller.endpoints`.
   - Unauthenticated worker accepts both plain clients and `AUTH`-sending clients.
   - `AUTH` rejected inside `BATCH`.
   - Two-worker authenticated `densor.connect(..., auth_token=...)` + P2P `mm` end-to-end.
   - `_is_loopback_host` matrix (`127.0.0.1`, `127.0.0.2`, `localhost`, `::1`, `[::1]`, `0.0.0.0`, `::`, `""`, LAN/Tailscale IP, hostname).
   - `require_allowed_load_roots=True` fails closed on both local paths and HF coordinates before `cand.exists()` or `hf_hub_download()`.
   - Explicit `allowed_load_roots` permits inside and rejects outside.
   - CLI `--help` exposes `--auth-token`, `DENSOR_AUTH_TOKEN`, `--allow-unrestricted-load-roots`, and `DENSOR_ALLOW_UNRESTRICTED_LOAD_ROOTS`.
   - Startup warnings on non-loopback binds never log the token value.
2. **Checks:**
   - `uvx ruff check densor nvml_shim scripts tests`
   - `uvx ty check --python .venv/bin/python densor nvml_shim scripts tests`
   - `cd frontend && bun run typecheck && bun test`
   - `.venv/bin/pytest -q --durations=10 tests/test_worker_auth_and_load_roots.py tests/test_cli_and_logging.py tests/test_smi.py`
   - Full GitHub Actions CI matrix across Linux and macOS runners.
