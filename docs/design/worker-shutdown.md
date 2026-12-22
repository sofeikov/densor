# Clean Worker Shutdown

## Problem

A worker must stop cleanly when it receives `SIGTERM`. A CUDA worker often aborts with a core dump instead.

Each client connection has a daemon thread that runs `_serve_client`. The old `DensorWorker.close()` did not stop these threads. After `close()`, `main()` returned and Python started to shut down while client threads still ran torch code.

This is the cause that the source code shows:

1. torch releases the GIL while it runs an operation. A C++ guard object takes the GIL again at the end.
2. In Python 3.12, a daemon thread that asks for the GIL during shutdown is ended with `pthread_exit()`.
3. On Linux, `pthread_exit()` unwinds the C++ stack. The unwind reaches the destructor of the guard, which must not throw. C++ then calls `std::terminate`, and the process aborts.

The mechanism follows from the source code of pybind11 and from the note in `csrc/densor_net.cpp`. `densor._net` has its own guard that permits the unwind (see [0011](0011-native-transport-pinned-staging-wire-compression.md)). torch has no such guard. A thread that is still inside a CUDA call while the C++ libraries clean up can also crash.

So the rule is: **no thread may run torch code when Python starts to shut down.**

The old code had more faults:

- `close()` cleared the store while client threads still used it. A late request could put new shards in the store, or create a Tier-2 file that nobody deleted.
- `close()` waited for `worker.lock` without a limit.
- A second `SIGTERM` stopped the cleanup, and the Tier-2 files stayed on disk. `scripts/stop_cluster.sh` sends the signal two times.
- `python -m densor.worker --bad-flag` returned exit code 0.
- A stop during an HTTP load could take up to 90 s, because Python waits for the download threads.

## Design

### The worker knows its clients

`_serve_client` calls `worker.add_client(conn)` first and `worker.remove_client(conn)` last. All accept loops (CLI, `LocalCluster`, tests, benchmark) use `_serve_client`, so they need no code of their own.

`add_client` returns `False` when the worker is closing. The thread then closes the socket and runs no torch code.

Only the client thread closes its socket, and it does so under the client lock. `close()` only shuts the socket down, under the same lock. The native code uses the raw file number, and the system can give a closed number to another file. For this reason `PeerTable.serve_inbound` leaves the socket open for `_serve_client`. `PeerTable` also only shuts down its inbound sockets, when it closes and when it gets a new epoch. It does this under its own lock. The client thread takes that lock before it closes the socket.

### `DensorWorker.close(timeout_s=5.0) -> bool`

All steps share one deadline. The default is the constant `CLOSE_TIMEOUT_S`, 5 s in total.

1. Set the stop event and shut down all client sockets. This wakes a thread that waits in receive, in send, or in the replay poll.
2. Mark the peer table closed. New P2P jobs then fail. Shut down all peer sockets, and only then take the send locks. Abort the P2P jobs.
3. Close the HTTP client. This shuts down the connections in use and stops the retries.
4. Join the client threads. Then join the P2P job threads and their helper threads. Client threads start P2P jobs, so they must stop first. Then join the reaper and the prefetch thread.
5. Wait for the queued GPU work in a separate thread. A normal process exit waits for this work without a limit. If the work does not end in time, the thread is still alive at the exit, and the process leaves through `os._exit` (see below). On Metal a worker always waits by polling an event, because `torch.mps.synchronize()` keeps the GIL.
6. Take `worker.lock` with the time that remains. Clear the replay traces and close the store. If the lock is not free, delete the Tier-2 files but keep their memory maps, because a thread can still use them.

`close()` returns `True` only if all threads stopped and the store closed. A second call is safe.

For example, a client waits for its next request and a second client runs a matrix product of 100 ms. The first thread stops at once. The second thread finishes the product, fails to send the reply, and stops. `close()` returns `True` after about 100 ms.

### Long requests stop early

- The request loop, the `BATCH` loop, and the `LOAD_SHARDS` loops check the stop event. A closing worker raises an error there.
- `LOAD_SHARDS` waits for its HTTP spans in slices of 0.1 s and checks the stop event after each slice. It cancels the spans that did not start.
- `on_connection_closed` does nothing while the worker closes. The store is cleared anyway.

One replay segment is short, and that path is hot, so it has no extra check.

### The process entry

`run_worker` installs one handler for `SIGTERM` and `SIGINT` just after it creates the worker, inside the `try` block. A signal during the rejoin announcement then also reaches the cleanup. If `SIGINT` was already ignored at the start, it stays ignored. A shell does this for a background job.

The handler ignores both signals first, and only then raises `SystemExit(0)`. The cleanup cannot do this safely: `signal.signal()` first runs the handlers of pending signals. If two signals arrive close together, the second one would raise inside the cleanup and skip the rest of it.

An error from `accept()` starts the cleanup without a signal. The cleanup therefore also ignores both signals. If the first signal is pending at that moment, its `SystemExit` is suppressed and the cleanup continues.

Then the listener closes, the wake watcher stops, and `close()` runs.

`python -m densor.worker` calls `run_process()`:

1. It runs the CLI. It logs an unexpected error and uses exit code 1 for it.
2. It keeps `SIGTERM` and `SIGINT` ignored until the process ends. A caller that uses `run_worker` or `main` inside its own process gets its signal handlers back.
3. If only the main thread is alive, it calls `sys.exit(code)`. Exit hooks, coverage, and profilers then work as usual.
4. If another thread is alive, it logs the names of the threads, flushes the output, and calls `os._exit(code)`. This skips the Python shutdown and the C++ cleanup, which are the two places that can crash. The driver frees the GPU memory.

| Exit code | Meaning |
| :--- | :--- |
| `0` | The stop was requested. A warning in the log names the threads that did not stop, if any. |
| `1` | An unexpected error, for example `accept()` failed. |
| `2` | Bad command line. |
| `143` | `SIGTERM` arrived before the worker was ready. |

### Callers

- `LocalCluster` shuts down each listener before it closes it, because `close()` alone does not wake `accept()` on Linux. It joins the accept threads and closes all workers against one shared deadline.
- `scripts/stop_cluster.sh` waits for the old worker processes, at most 10 s, and only then sends `SIGKILL`. A new CUDA worker reads the free VRAM once at start. If the old process still exists, the new worker gets a budget that is too small.

## Measurement

A Metal worker (Apple M1 Pro) got about 6,000 products of two 2048 x 2048 matrices without a wait, and then `SIGTERM`. The old code needed 26 s to exit, because the exit waits for the queue. The new code needs 5 s.

## Limits

- A long kernel or driver call cannot be interrupted. `hf_hub_download`, a DNS lookup, and an HTTP connection that is not yet open cannot be interrupted either. After 5 s the process then leaves through `os._exit`.
- `os._exit` loses exit hooks and coverage data.
- Python drops an exception that a signal handler raises inside a finalizer, for example during garbage collection. The worker then ignores further `SIGTERM` signals and needs `SIGKILL`. The main thread almost always waits in `accept()`, so this is very unlikely.
- There is no watchdog for a stuck main thread. `stop_cluster.sh`, Docker, and systemd send `SIGKILL` in that case.
- A request that runs at the time of the signal loses its reply. This was already so.

## Compatibility

There are no changes to the wire format and no new options. `close()` had no result before, so old callers still work. The controller sees a closed connection, as it did before when the process ended.

## Rejected options

- **Always `os._exit`:** it hides thread leaks and loses exit hooks at each normal stop.
- **Client threads that are not daemons:** Python then waits for them without a limit.
- **Join in the CLI only:** `LocalCluster` and the test servers keep the fault.

## Verification

`tests/test_worker_shutdown.py` checks:

- A real worker process with busy clients and a Tier-2 file gets `SIGTERM` more than once. It returns 0, prints no abort message, and leaves an empty cache directory.
- `close()` stops idle clients, a client in the replay poll, and a client that cannot send its reply.
- `close()` returns `False` in time when another thread holds `worker.lock`, and a second call then succeeds.
- `close()` returns `False` in time when the queued GPU work does not end.
- An HTTP load from a server that never answers stops in less than 1 s.
- A P2P job with a peer that never answers stops in less than 1 s, and a new job fails.
- Signals that are pending when the handlers change do not skip the cleanup. An ignored `SIGINT` stays ignored.
- A new P2P epoch shuts down the old inbound sockets, and the thread that serves a socket closes it.
- An error from `accept()` closes the worker and gives exit code 1. A live thread selects `os._exit`.

Measured on an RTX 5070 Ti with Linux. Each run starts a CUDA worker, keeps it busy with step trace replay or with matrix products, and sends one `SIGTERM` at a random time. Five workers run at the same time:

| Version | Runs | Exit code 0 | Aborted (`terminate called without an active exception`) |
|---|---|---|---|
| Before | 30 | 22 | 8 |
| After | 50 | 50 | 0 |

The test did not cover `BENCH_DMA` and `LOAD_SHARDS`, and did not record the GPU memory after each stop.
