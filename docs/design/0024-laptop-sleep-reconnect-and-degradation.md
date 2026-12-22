# Design: Laptop Sleep / Flaky Wi-Fi Auto-Reconnect & Graceful Node Degradation

**Issue:** `#24`

## 1. Problem and Motivation

Bridging a MacBook Pro and a desktop GPU workstation introduces consumer-network failures that datacenter clusters rarely see. When a laptop lid closes, Wi-Fi roams across access points, or a Tailscale tunnel drops:

1. **Stale SSH reverse tunnels:** `scripts/start_cluster.sh` starts a single `ssh -fN -R 7702:127.0.0.1:7702` process. Once the laptop sleeps or the network changes, that SSH process dies or freezes and never restarts until the user re-runs `start_cluster.sh`.
2. **Half-open TCP connections:** Neither `WorkerClient`, `DensorWorker`, nor P2P `PeerLink` enables OS TCP keepalives. After a silent drop, socket calls can hang for the full 60 s RPC timeout (or 120 s across retry attempts).
3. **Hard hangs on status and monitoring:** `ClusterClient.info()`, `densor.cluster_info()`, `densor-smi`, `nvml_shim/state_updater.py`, and `densor-dashboard` assume every configured worker answers promptly. A sleeping laptop blocks status queries, stalls NVML updates for the entire cluster, or crashes `format_status()` when one worker fails.
4. **No hot-rejoin lifecycle:** When the MacBook wakes up, there is no wake detector, no UDP/Tailscale rejoin beacon, no bounded exponential backoff loop, and no automatic session re-registration or P2P mesh reconfiguration.

This design adds transport resilience, graceful degraded mode, automatic hot-rejoin, and a supervised SSH reverse tunnel directly into Densor so the same primitives plug straight into `densord` (`#15`) later.

## 2. Goals and Non-Goals

### Goals

- Detect half-open links quickly with OS TCP keepalive and bounded `connect_timeout` / `probe_timeout` values separate from the 60 s compute RPC timeout.
- Transition unreachable workers cleanly between `WorkerStatus.ONLINE` and `WorkerStatus.DEGRADED` with exponential backoff and jitter.
- Never hang `densor.cluster_info()`, `densor-smi`, `nvml_shim/state_updater.py`, or `densor-dashboard` for 60 s when a worker sleeps or drops.
- Keep `densor` usable in degraded mode: surviving online workers remain visible (`1/2 nodes online, DEGRADED`), and new allocations schedule across online workers.
- Restore workers automatically when connectivity returns (via backoff probes, wake-triggered beacons, or `densor.reconnect()`), re-authenticating, re-registering the session lease, re-negotiating wire capabilities, and reconfiguring P2P.
- Replace the fragile one-shot `ssh -fN` tunnel in `scripts/start_cluster.sh` with a supervised `densor tunnel` process that detects sleep/wake and respawns the reverse tunnel automatically.

### Non-Goals

- Full `densord` systemd/launchd daemon, mDNS cluster formation, or mTLS certificate authority (tracked in `#15`).
- Erasure coding, replication, or automatic migration of existing shards off a worker that unexpectedly disappears. Shards already owned by a sleeping worker still require that worker to wake up before they can be read.

## 3. Architecture Overview

```mermaid
flowchart LR
    subgraph Laptop["MacBook Pro (mac-mps)"]
        W["DensorWorker"]
        SW["SleepWakeWatcher"]
        RA["RejoinAnnouncer"]
        TS["densor tunnel (SshTunnelSupervisor)"]
        SW --> RA
        SW --> TS
    end

    subgraph Controller["Controller / Workstation"]
        RL["RejoinListener (UDP)"]
        CC["ClusterClient"]
        WC0["WorkerClient (ONLINE)"]
        WC1["WorkerClient (DEGRADED -> ONLINE)"]
        RT["DensorRuntime + sweeper"]
        OBS["densor-smi / nvml_shim / dashboard"]
        RL -->|wake hint| CC
        CC --> WC0
        CC --> WC1
        RT --> CC
        OBS --> CC
    end

    TS -->|"-R 7702:127.0.0.1:7702 (keepalive + backoff)"| WC1
    RA -.->|"UDP / Tailscale beacon (optional HMAC)"| RL
```

## 4. Shared Resilience Primitives (`densor/resilience.py`)

A dedicated `densor/resilience.py` module holds primitives reused by `WorkerClient`, `ClusterClient`, `DensorWorker`, P2P `PeerLink`, `densor tunnel`, and future `densord` (`#15`):

- **Timeout resolvers:**
  - `resolve_connect_timeout_s()` reads `DENSOR_CONNECT_TIMEOUT_S` (default `3.0` s, clamped `>= 0.05` s).
  - `resolve_probe_timeout_s()` reads `DENSOR_PROBE_TIMEOUT_S` (default `2.0` s, clamped `>= 0.05` s).
  - Compute RPCs continue using the 60 s `timeout` so long GPU matmuls or checkpoint loads do not time out prematurely.
- **`BackoffPolicy`:** A dataclass storing `initial_s=0.5`, `max_s=30.0`, `factor=2.0`, and `jitter=0.2`. `BackoffPolicy.from_env()` reads `DENSOR_RECONNECT_INITIAL_S`, `DENSOR_RECONNECT_MAX_S`, `DENSOR_RECONNECT_FACTOR`, and `DENSOR_RECONNECT_JITTER`. `compute_delay(attempt, rng=None)` returns `min(max_s, initial_s * factor**max(0, attempt - 1))` multiplied by a uniform jitter factor in `[1 - jitter, 1 + jitter]`.
  - *Example:* With defaults (`0.5` s, factor `2.0`, jitter `0.0`), attempts 1, 2, 3, and 4 wait `0.5` s, `1.0` s, `2.0` s, and `4.0` s before probing again, capping at `30.0` s.
- **`KeepaliveConfig` and `enable_tcp_keepalive()`:** Reads `DENSOR_KEEPALIVE` (default enabled), `DENSOR_KEEPALIVE_IDLE_S` (default `10`), `DENSOR_KEEPALIVE_INTVL_S` (default `3`), and `DENSOR_KEEPALIVE_CNT` (default `3`). Sets `SO_KEEPALIVE` plus platform-specific options (`TCP_KEEPIDLE`, `TCP_KEEPINTVL`, `TCP_KEEPCNT`, and `TCP_USER_TIMEOUT` on Linux; `TCP_KEEPALIVE`, `TCP_KEEPINTVL`, and `TCP_KEEPCNT` on macOS). Unsupported socket options fail silently and never crash the connection.
- **`NodeTransitionEvent`:** Structured event emitted when a worker changes state (`NodeEventKind.DEGRADED`, `RECONNECTING`, `REJOINED`, `WAKE_DETECTED`, `ENDPOINT_UPDATED`). Includes `seq`, `timestamp`, `worker_name`, `endpoint`, `kind`, `previous_status`, `status`, `reason`, `attempt`, `next_retry_in_s`, and `worker_instance_id`.
- **`SleepWakeWatcher`:** Daemon thread polling every `poll_interval_s` (default `1.0` s). It fires `on_wake(reason)` when either:
  - wall-clock time jumps ahead of monotonic time (or wall-clock delta exceeds `poll_interval_s + wake_threshold_s`, default threshold `5.0` s), indicating OS sleep/suspend, or
  - the local outbound route IP returned by `ip_probe()` changes, indicating Wi-Fi roaming or Tailscale reconnect.
  - Clocks and `ip_probe` are injectable for fast deterministic unit tests.
- **`discover_tailscale_peers()`:** Best-effort parses `tailscale status --json` to find peer IPv4 addresses. Returns `[]` when Tailscale is absent or offline.
- **Rejoin beacons (`RejoinAnnouncer`, `RejoinListener`, HMAC signing):**
  - Default UDP multicast group `239.255.77.24` and default port `7709`.
  - `sign_rejoin_beacon(payload, auth_token)` adds `ts` and an HMAC-SHA256 `sig` over canonical JSON when `auth_token` is configured.
  - `verify_rejoin_beacon(payload, auth_token, max_age_s=30.0)` checks timestamp freshness and constant-time HMAC equality when `auth_token` is set (or checks freshness when no token is configured).
  - *Example:* When `mac-mps` wakes on a home LAN, it sends `{"cmd": "REJOIN", "worker_name": "mac-mps", "port": 7702, "instance_id": "a1b2c3d4e5f6", "wake_count": 1, "ts": ..., "sig": ...}` over UDP.
- **`SshTunnelSupervisor` and `densor tunnel`:** Supervises `ssh -N` with `ExitOnForwardFailure=yes`, `ServerAliveInterval=5`, `ServerAliveCountMax=3`, `ConnectTimeout=5`, and `TCPKeepAlive=yes`. Restarts crashed tunnels using `BackoffPolicy`, resets backoff after stable uptime, and on sleep/wake immediately kills the stale `ssh` child, resets backoff, respawns the tunnel, and optionally triggers a `RejoinAnnouncer` beacon. Exposed via the `densor tunnel` Typer CLI command.

## 5. Enums (`densor/enums.py`)

Add typed `StrEnum` values so all APIs, schemas, CLI outputs, and tests share canonical identifiers:

- `WorkerStatus`: add `DEGRADED = "degraded"` (preserving `ONLINE`, `OFFLINE`, `LOCAL`).
- `TelemetrySource`: add `DEGRADED = "degraded"`.
- `ClusterHealth`: new enum with `HEALTHY = "healthy"`, `DEGRADED = "degraded"`, `OFFLINE = "offline"`, `LOCAL = "local"`.
- `NodeEventKind`: new enum with `DEGRADED = "degraded"`, `RECONNECTING = "reconnecting"`, `REJOINED = "rejoined"`, `WAKE_DETECTED = "wake_detected"`, `ENDPOINT_UPDATED = "endpoint_updated"`.

Re-export `ClusterHealth` and `NodeEventKind` from `densor/__init__.py`.

## 6. Wire and Client State Machine (`densor/client.py`)

### WorkerClient

Each `WorkerClient` tracks a two-state reachability machine: `ONLINE` and `DEGRADED`.

- **Connection setup:** `_connect(timeout_override=None)` dials with `connect_timeout` (not 60 s), sets `TCP_NODELAY`, `SO_NOSIGPIPE`, and `enable_tcp_keepalive(sock, self.keepalive)`, then applies the requested read/write timeout.
- **Health metadata (under `_state_lock`):** `status`, `last_seen_at`, `degraded_since`, `last_error`, `disconnect_count`, `reconnect_count`, `reconnect_attempts`, `_next_retry_mono`, `next_retry_at`, `worker_instance_id`, `_last_good_info`, `_last_backend`, `_last_device_name`.
- **Disconnect handling:** On `EOFError`, `OSError`, `BrokenPipeError`, `ConnectionResetError`, or `TimeoutError` in `_send_and_recv_direct_locked`, `_writer_loop`, or `_reader_loop`:
  1. Close the stale socket and clear `_session_registered`.
  2. For a single previously online synchronous RPC (`attempt == 0`), perform one fast reconnect retry using `connect_timeout`.
  3. If the retry fails (or an async frame fails), transition to `DEGRADED`, increment `disconnect_count` and `reconnect_attempts`, compute `_next_retry_mono` via `BackoffPolicy`, and emit `NodeEventKind.DEGRADED`.
- **Control connection:** `heartbeat()`, `probe_info()`, and liveness checks use a second TCP connection per worker (`_control_call`). It is opened on first use and sends `AUTH` when a token is set.
  - A busy worker is not a degraded worker. The compute connection answers in order, so a probe on it waits behind the running operation. If that probe times out and closes the socket, the operation and its result are lost.
  - *Example:* A checkpoint load holds the worker for 20 s. The heartbeat still gets an answer in milliseconds, the worker stays `ONLINE`, and the load completes.
  - When a control RPC fails, the client closes both connections, fails the pending operations, and marks the worker `DEGRADED`.
  - When a control RPC shows a new `instance_id`, or the idle control connection was dropped and had to be opened again, the client closes the compute connection. The next operation then opens a new one.
- **Bounded probe (`probe_info(timeout=None, force=False)`):**
  - Uses `effective_timeout = timeout if timeout is not None else self.probe_timeout`.
  - If already `DEGRADED`, `not force`, and `time.monotonic() < _next_retry_mono`, returns `degraded_info()` immediately (sub-millisecond, zero socket I/O).
  - Otherwise sends `INFO` on the control connection and waits at most `effective_timeout`. On a transport error, marks the worker `DEGRADED` and returns `degraded_info()`.
  - If the worker is `DEGRADED` with no open compute socket and no pending operations, dials a direct socket with `effective_timeout`, runs `AUTH` + `REGISTER_SESSION` + `PING` + `INFO`, installs the socket on success, marks `ONLINE` (emitting `NodeEventKind.REJOINED` if previously `DEGRADED`), resets `reconnect_attempts`, increments `reconnect_count`, and returns the enriched `INFO` payload.
  - Application errors (`WorkerError`) are never swallowed or converted into `DEGRADED`.
- **Helpers:** `degraded_info()`, `try_reconnect(timeout=None, force=False)`, `trigger_reconnect_now()`, `update_endpoint(host, port)`.
- **Extended `wire_stats()`:** Adds `status`, `degraded`, `disconnect_count`, `reconnect_count`, `reconnect_attempts`, `next_retry_in_s`, `last_seen_at`, `degraded_since`, `last_error`, and `worker_instance_id`.

### ClusterClient

- Maintains a bounded ring buffer (`deque(maxlen=100)`) of `NodeTransitionEvent` records returned by `recent_node_events()`.
- Exposes `online_worker_indices()`, `degraded_worker_indices()`, `is_degraded()`, and `cluster_health() -> ClusterHealth`.
- `info(allow_degraded=True, timeout=None, force_probe=False)`:
  1. Flushes all workers so deferred async errors still fire. While a worker still answers `PING`, the flush keeps waiting for its operations, so `cluster_info()` stays a barrier. **Always re-raises `WorkerError`.** When `allow_degraded=True`, transport/timeout errors during flush mark that worker `DEGRADED` and let polling continue.
  2. Queries all workers concurrently via `w.probe_info(timeout=timeout, force=force_probe)` (or `w.info()` when `allow_degraded=False`).
- `heartbeat()` uses `probe_timeout` on `ONLINE` workers and calls `try_reconnect(timeout=probe_timeout)` on `DEGRADED` workers whose backoff timer has elapsed.
- Heartbeats and reconnect probes use their own thread pool (`_control_pool`). *Example:* eight user threads wait for slow transfers and fill the compute pool. In a shared pool, no heartbeat goes out, the lease ends after 15 s, and the workers free the data of a live session.
- A reconnect probe always opens its own socket. It never reads from the compute socket, because the reader thread waits there for replies.
- A failed probe shuts the compute socket down. The last thread that uses the socket closes it (`_release_sock`). If another thread closes it first, the reader can stay blocked and `flush()` does not return.
- `PeerLink.close()` shuts the socket down before it takes the send lock. A worker therefore stops at once, also when a peer accepted the connection and does not answer.
- A lost write is always reported. `cluster_info()` shows the worker as degraded and keeps the deferred error for the next read. The P2P setup and the cleanup of temporary P2P shards use `call_rpc(..., flush_first=False)`, so they do not consume the error. *Example:* the link breaks during `x.add_(1)` and the worker rejoins after 0.1 s. `x.cpu()` raises an error and does not return the old values.
- `probe_degraded(force=False, timeout=None)` probes only degraded workers and returns the names of workers that hot-rejoined.
- `handle_rejoin_beacon(beacon, allow_endpoint_update=False)` matches a worker by name or endpoint, resets its backoff timer, optionally updates `(host, port)` only when explicitly allowed and HMAC-verified, and triggers an immediate reconnect attempt.
- `synchronize()` skips degraded workers that have no pending async operations so it does not stall for 60 s (while still raising pending errors or raising `ConnectionError` when every worker is degraded).

## 7. Runtime, Worker, and P2P Integration

### DensorRuntime and Top-Level API

- `densor.connect()` and `RUNTIME.connect()` accept optional `connect_timeout`, `probe_timeout`, `reconnect_initial_s`, `reconnect_max_s`, and `rejoin_listen_port` keyword arguments.
- `densor.cluster_info(allow_degraded=True, timeout=None, force_probe=False)` forwards to `ClusterClient.info(...)`.
- `densor.reconnect(force=True, timeout=None) -> list[str]` triggers an immediate probe of degraded workers, reconfigures P2P if any rejoined, and returns the rejoined worker names.
- `_plan_shards()` partitions new tensor allocations across `cluster.online_worker_indices()` when at least one worker is online. Once a sleeping worker hot-rejoins, new allocations automatically expand back across all online workers.
- `sweep_freed()` and `empty_cache()` skip degraded workers so garbage collection never stalls or fills dead queues.
- `_heartbeat_loop()` sends the heartbeats and drives `cluster.probe_degraded()` when any worker is degraded. It has its own thread, because the sweeper can wait behind a long operation to send a `FREE`.
- `_schedule_p2p_reconfigure()` uses its own lock. `connect(lease_ttl_s=...)` holds the runtime lock while it waits for the reply that calls this method.
- A node-event callback schedules asynchronous `_configure_p2p()` whenever a worker emits `NodeEventKind.REJOINED`.
- When `rejoin_listen_port` (or `DENSOR_REJOIN_PORT`) is `> 0`, the runtime starts a background `RejoinListener` wired to `cluster.handle_rejoin_beacon(...)`.

### DensorWorker

- Answers `HEARTBEAT` and `INFO` while an operation holds the worker lock. `HEARTBEAT` extends the lease without the lock, so the reaper cannot free the tensors of a live controller after a long operation. `INFO` waits 0.1 s for the lock, then reads the counters without it and returns `"busy": true`.
- Lets other threads run while it waits for the GPU. On Metal, `torch.mps.synchronize()` keeps the GIL, so no thread could answer during a long operation. The worker records an event and asks for its state again and again, with pauses of 0.05 to 2 ms. *Example:* a prompt of 1,000 tokens needs about 3 s on 10 layers of a 7B model on an M1 Pro. Before, the controller got no answer for 2 s, marked the Mac as unreachable, and connected again after almost each prompt. The new connection also cleared the pause for direct transfers, so workers that cannot reach each other lost 2 s more.
- Adds `instance_id` (12-hex UUID), `wake_count`, `last_wake_at`, and `record_wake(reason)`.
- Includes `instance_id`, `wake_count`, and `last_wake_at` in `PING`, `INFO`, and `REGISTER_SESSION` responses. `REGISTER_SESSION` also returns `session_existed` and `existing_shards` so controllers can detect worker restarts.
- Enables `enable_tcp_keepalive(conn)` on every accepted client socket in `_serve_client()`.
- `densor/worker/cli.py` adds `--wake-detect/--no-wake-detect` (default `True`), `--rejoin-targets` (`DENSOR_REJOIN_TARGETS`), `--rejoin-multicast/--no-rejoin-multicast` (`DENSOR_REJOIN_MULTICAST`, default `False`), and `--rejoin-port` (`DENSOR_REJOIN_PORT`, default `7709`).

### P2P Links and ControllerP2P

- `PeerLink` enables `enable_tcp_keepalive` on outbound and inbound peer sockets, bounds dial time to `min(timeout_s, resolve_connect_timeout_s())`, tracks `reconnect_count` / `degraded` / `last_error` with `BackoffPolicy`, and performs a single transparent reconnect retry on a dropped idle socket during `send()`.
- `PeerTable.status()` exposes `reconnect_count`, `degraded`, and `last_error`.
- `ControllerP2P.configure()` inspects `online_worker_indices()` first. If fewer than 2 workers are online, it sets `ready = False` immediately without blocking for 60 s.

## 8. Observability Surfaces

- **`densor/device_module.py`:** `format_status()` prints `CLUSTER (1/2 online, DEGRADED)` when any worker is degraded and renders degraded rows with error text and retry status instead of raising `KeyError`. `total_vram()` sums only online/local workers.
- **`densor/smi.py`:**
  - `ClusterPoller` uses `connect_timeout=timeout` and `probe_timeout=timeout` and calls `probe_info(timeout=timeout, force=True)`.
  - Unreachable workers in `ClusterPoller` report `WorkerStatus.DEGRADED` (preserving `_offline_worker_info` and `WorkerStatus.OFFLINE` rendering for compatibility).
  - `_compute_unified_totals()` adds `degraded_nodes` and `cluster_health: ClusterHealth`.
  - `render_table()` maintains the strict 91-column width invariant for `DEGRADED` rows, showing `DEGRADED` and `retry #N / X.Xs` (or `Reconnecting...`).
  - `load_snapshot_from_state_file()` preserves per-worker `status` and `error` when present.
- **`nvml_shim/state_updater.py`:**
  - Adds `--timeout` (default `2.0` s) and calls `cluster.info(allow_degraded=True, timeout=timeout)`.
  - Preserves `total_bytes`, `used_bytes`, `util_gpu` inside the first 512 bytes and `updated_at` before `"workers"` so `shim_overrides.c`'s 4 KiB fast-parse header continues to work.
  - Adds `online_nodes`, `configured_nodes`, `degraded_nodes`, and `cluster_health` before `"workers"`, plus per-worker `status` and `error`.
- **`densor-dashboard` (`schemas.py`, `state.py`, `frontend/`):**
  - Adds `ClusterHealth`, `NodeEventKind`, `NodeEvent`, `degraded_nodes`, `cluster_health`, `events`, and per-worker reconnect telemetry fields to `schemas.py` (bound across all three import branches including the isolated loader).
  - Maps degraded workers to `TelemetrySource.DEGRADED`, marks degraded topology nodes and control edges with `WorkerStatus.DEGRADED` (and treats P2P edges touching degraded workers as offline), skips degraded workers during `_poll_worker_shards()`, and merges dashboard-detected transitions with `runtime._cluster.recent_node_events()`.
  - Updates the React UI with an amber `degraded` badge variant, degraded worker card details, degraded KPI status, dashed amber topology edges/nodes, and a degraded/hot-rejoin event banner.
- **Cluster scripts:**
  - `scripts/start_cluster.sh` runs `python -m densor tunnel` instead of `ssh -fN`, saves its PID in `~/.densor/tunnel.pid`, waits briefly for the reverse tunnel port to come up, and passes `--timeout 2.0` to `nvml_shim/state_updater.py`.
  - `scripts/stop_cluster.sh` stops `~/.densor/tunnel.pid` cleanly.

## 9. Concurrency and Error-Propagation Invariants

1. **No lock-held callbacks:** `WorkerClient` never invokes `on_status_change` while holding `_state_lock`, and `DensorRuntime` never runs `_configure_p2p()` while holding `_lock` or `_state_lock`.
2. **Application errors always surface:** `cluster_info(allow_degraded=True)` catches only transport and timeout errors (`ConnectionError`, `OSError`, `TimeoutError`, `EOFError`). It always re-raises `WorkerError` from prior async operations so `DENSOR_DEBUG=1` error attribution and strict sync barriers stay intact.
3. **Bounded failure latency:** Connect and probe timeouts limit how long status and telemetry calls wait for a worker that does not answer (`probe_timeout`, default `2.0` s), even against a blackholed socket that accepts TCP connections but never sends bytes.
4. **Safe rejoin beacons:** Unauthenticated UDP beacons only reset backoff and trigger a probe to the worker's already-configured `(host, port)`. They never rewrite a worker's endpoint unless `allow_endpoint_update=True` and HMAC-SHA256 verification succeeds with a non-empty `auth_token` and a fresh timestamp.
5. **Backward compatibility:** Existing `WorkerStatus.OFFLINE` rendering, 4 KiB NVML header ordering, default 60 s compute RPC timeouts, and `allow_degraded=False` strict `ClusterClient.info()` calls continue to work unchanged.

## 10. Edge Cases

- **Worker restarts with the same port:** `worker_instance_id` changes and `session_existed` returns `False`. The client records the new instance ID, re-registers its session lease, emits `NodeEventKind.REJOINED`, and triggers P2P reconfiguration.
- **All workers degraded simultaneously:** `cluster_health()` returns `ClusterHealth.OFFLINE`; `cluster_info()` still returns quickly with degraded rows; `_plan_shards()` falls back to the full worker list so subsequent allocations fail fast with a clear `ConnectionError`.
- **Worker disappears while the pipeline is busy:** The control connection stops answering. Shutting down the compute socket unblocks `_reader_loop`, settles in-flight frames with `ConnectionError`, and lets the next retry establish a fresh socket cleanly.
- **Zero-value backoff or disabled keepalive:** `DENSOR_KEEPALIVE=0` cleanly skips socket option setup without error.

## 11. Verification Plan

Add `tests/test_reconnect_degradation.py` covering:

1. `BackoffPolicy` growth, max cap, jitter bounds, and environment parsing.
2. `KeepaliveConfig` and `enable_tcp_keepalive()` on a live loopback socket.
3. `SleepWakeWatcher` simulated wall-clock jump and IP-roam detection via injected clocks/probes.
4. `RejoinAnnouncer` and `RejoinListener` UDP round-trip, HMAC acceptance/rejection, replay rejection, and endpoint-update security guard.
5. `SshTunnelSupervisor` auto-restart with backoff, wake-triggered stale-process kill and backoff reset, and graceful stop using a mock `Popen`.
6. End-to-end `WorkerClient` / `ClusterClient` / `DensorRuntime` resilience:
   - Stopped worker returns `DEGRADED` in `< 1.5` s while surviving worker stays `ONLINE`.
   - Blackholed listening socket returns `DEGRADED` in `< 1.0` s with `timeout=0.3`.
   - New tensor allocations succeed on surviving online workers during degradation.
   - Restarting the worker triggers automatic reconnect / `densor.reconnect()` / beacon hot-rejoin, re-registers the session, reconfigures P2P, and resumes sharding across both workers.
   - A worker that computes for longer than `probe_timeout` and the lease TTL stays `ONLINE`, keeps its lease, and returns the correct result.
   - A heartbeat after a restart replaces the dead idle compute socket before the next operation.
   - Heartbeats continue while the compute pool is full and while the sweeper is blocked.
   - A write that is lost in a short network break raises an error after the automatic rejoin.
   - `connect(lease_ttl_s=...)` returns while a worker is degraded.
   - `flush()` ends with an error when a probe gives up on a worker that holds a request.
   - A worker shuts down at once while a peer link waits for a silent peer.
   - `WorkerError` propagates through `densor.cluster_info()` even with `allow_degraded=True`.
7. P2P `PeerLink` single transparent reconnect on stale socket and `ControllerP2P.configure()` degraded mode + recovery.
8. `densor-smi` (91-column `DEGRADED` invariants), `device_module.format_status()`, `nvml_shim/state_updater.py` (4 KiB header ordering and degraded counts), and `densor-dashboard` (`/api/cluster`, `/api/events`, topology graph).
9. `densor tunnel --help` CLI smoke test.

Also run `ruff`, `ty`, `frontend` (`gen:types`, `typecheck`, `test`, `build`), and full CI checks on the pull request.
