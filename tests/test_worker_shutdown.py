"""Tests for a clean and bounded stop of a worker and of its process."""

from __future__ import annotations

import re
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch

from densor import p2p
from densor.enums import Backend, PeerFrameKind, RpcCommand
from densor.judge.cluster import LocalCluster
from densor.protocol import recv_frame, send_frame
from densor.worker import DensorWorker, _serve_client
from densor.worker import cli as worker_cli

_MIB = 1024 * 1024


def _make_worker(**kwargs: Any) -> DensorWorker:
    """Create a CPU worker.

    Args:
        **kwargs: Extra :class:`DensorWorker` arguments.

    Returns:
        Running worker.
    """
    return DensorWorker(name="shutdown-cpu", device=torch.device(Backend.CPU), **kwargs)


def _connect(worker: DensorWorker) -> tuple[socket.socket, threading.Thread]:
    """Connect one client to an in-process worker.

    Args:
        worker: Worker that serves the client.

    Returns:
        Client socket and the thread that serves it.
    """
    with socket.create_server(("127.0.0.1", 0)) as srv:
        client = socket.create_connection(srv.getsockname())
        conn, _ = srv.accept()
    client.settimeout(10.0)
    thread = threading.Thread(target=_serve_client, args=(conn, worker), daemon=True)
    thread.start()
    return client, thread


def _call(client: socket.socket, req: dict[str, Any], payload: bytes = b"") -> dict[str, Any]:
    """Send one request and wait for its reply.

    Args:
        client: Client socket.
        req: Request header.
        payload: Request payload.

    Returns:
        Reply header.
    """
    send_frame(client, req, payload)
    return recv_frame(client)[0]


def _wait_until(condition: Callable[[], bool], timeout_s: float = 5.0) -> None:
    """Wait for a condition.

    Args:
        condition: Function that returns ``True`` when the wait is over.
        timeout_s: Time limit in seconds.
    """
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "condition not reached in time"
        time.sleep(0.005)


def _close_fast(worker: DensorWorker) -> None:
    """Close a worker and check that all its threads stop at once.

    Args:
        worker: Worker to close.
    """
    start = time.monotonic()
    assert worker.close()
    assert time.monotonic() - start < 1.0


def _silent_server() -> socket.socket:
    """Open a server that accepts connections but never answers.

    Returns:
        Listening socket. The system completes connections without ``accept()``.
    """
    return socket.create_server(("127.0.0.1", 0))


def test_close_stops_waiting_clients(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Clients that wait in receive, in the replay poll, and in send stop; later requests are refused."""
    monkeypatch.setenv("DENSOR_REPLAY_POLL_MS", "60000")
    worker = _make_worker(nvme_cache_dir=str(tmp_path))
    idle, t_idle = _connect(worker)
    assert _call(idle, {"cmd": RpcCommand.PING})["ok"]
    polling, t_polling = _connect(worker)
    assert not _call(polling, {"cmd": RpcCommand.REPLAY_RUN})["ok"]
    sending, t_sending = _connect(worker)
    shape = {"shape": [16 * _MIB], "dtype": "uint8", "shard_id": 1}
    assert _call(sending, {"cmd": RpcCommand.ALLOC_EMPTY, **shape})["ok"]
    send_frame(sending, {"cmd": RpcCommand.GET, "shard_id": 1}, b"")
    assert sending.recv(4)

    _close_fast(worker)
    assert not any(t.is_alive() for t in (t_idle, t_polling, t_sending))
    assert idle.recv(1) == b""

    late, t_late = _connect(worker)
    with mock.patch.object(worker, "handle") as handle:
        assert late.recv(1) == b""
        t_late.join(timeout=1.0)
    handle.assert_not_called()
    with pytest.raises(RuntimeError, match="closing"):
        worker.handle({"cmd": RpcCommand.BATCH, "commands": [{"cmd": RpcCommand.PING}]}, b"")
    with pytest.raises(RuntimeError, match="closed"):
        worker.store.put_tier2(2, torch.ones(8))
    for sock in (idle, polling, sending, late):
        sock.close()


def test_close_is_bounded_when_the_lock_is_busy(tmp_path: Path) -> None:
    """A busy worker lock gives ``False`` in time and no Tier-2 files; a second call succeeds."""
    worker = _make_worker(nvme_cache_dir=str(tmp_path))
    worker.store.put_tier2(1, torch.ones(8))
    assert list(tmp_path.iterdir())
    held, release = threading.Event(), threading.Event()

    def _hold() -> None:
        """Keep the worker lock like a long operation."""
        with worker.lock:
            held.set()
            release.wait(10.0)

    holder = threading.Thread(target=_hold)
    holder.start()
    held.wait(5.0)
    start = time.monotonic()
    assert not worker.close(timeout_s=0.1)
    assert time.monotonic() - start < 1.0
    assert not list(tmp_path.iterdir())
    release.set()
    holder.join()
    assert worker.close()


def test_close_does_not_wait_for_a_long_gpu_queue() -> None:
    """Queued GPU work that does not end in time gives ``False``, and its thread stays visible."""
    worker = _make_worker()
    worker.backend = Backend.CUDA
    release = threading.Event()
    with mock.patch.object(worker, "_sync_device", side_effect=lambda: release.wait(10.0)):
        assert not worker.close(timeout_s=0.1)
        waiting = [t for t in threading.enumerate() if t.name == "densor-final-sync"]
        assert waiting
        release.set()
        assert worker.close()
        for thread in waiting:
            thread.join(5.0)
    assert not any(t.is_alive() for t in waiting)


@pytest.mark.parametrize(("spans", "nbytes"), [(1, 1024), (3, 1024), (1, 2 * _MIB)])
def test_close_stops_an_http_load(monkeypatch: pytest.MonkeyPatch, spans: int, nbytes: int) -> None:
    """A load from a server that never answers stops for one span, parallel spans, and a streamed span.

    Args:
        monkeypatch: Pytest helper.
        spans: Number of separate HTTP spans.
        nbytes: Size of each span.
    """
    monkeypatch.setenv("DENSOR_HTTP_RANGE_MAX_SPAN_BYTES", str(_MIB))
    worker = _make_worker()
    before = set(threading.enumerate())
    with _silent_server() as server:
        url = f"http://127.0.0.1:{server.getsockname()[1]}/model.safetensors"
        shards = [
            {
                "shard_id": i + 1,
                "name": f"w{i}",
                "path": "",
                "shape": [nbytes],
                "dtype": "uint8",
                "http_url": url,
                "byte_start": i * 16 * _MIB,
                "byte_end": i * 16 * _MIB + nbytes,
            }
            for i in range(spans)
        ]
        client, _ = _connect(worker)
        send_frame(client, {"cmd": RpcCommand.LOAD_SHARDS, "shards": shards}, b"")
        _wait_until(lambda: len(worker._http_range_client._borrowed) == spans)
        load_threads = set(threading.enumerate()) - before
        _close_fast(worker)
        assert not any(t.is_alive() for t in load_threads)
        client.close()


def test_close_stops_a_p2p_job() -> None:
    """A job and its helper threads stop when the peer never answers, and a new job fails."""
    worker = _make_worker(p2p_timeout_s=30.0)
    with _silent_server() as peer:
        worker.peer_table.configure(
            {
                "epoch": 1,
                "token": "secret",
                "self_id": 0,
                "peers": [{"id": 1, "host": "127.0.0.1", "port": peer.getsockname()[1]}],
            }
        )
        worker.handle({"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": 1, "shape": [2, 4], "dtype": "float32"}, b"")
        req = {
            "cmd": RpcCommand.ALL_GATHER,
            "job_id": "stuck",
            "epoch": 1,
            "group": [0, 1],
            "full_shape": [4, 4],
            "rank_rows": [2, 2],
            "dtype": "float32",
            "in_id": 1,
            "out_id": 2,
            "async": True,
        }
        job = p2p.launch_p2p_job(worker, RpcCommand.ALL_GATHER, req).thread
        assert job is not None
        _wait_until(lambda: any("_parallel_send" in t.name for t in worker.peer_table.helper_threads()))
        helpers = worker.peer_table.helper_threads()
        _close_fast(worker)
        assert not any(t.is_alive() for t in (job, *helpers))
        with pytest.raises(RuntimeError, match="closed"):
            p2p.launch_p2p_job(worker, RpcCommand.ALL_GATHER, req)


def test_new_epoch_leaves_the_close_to_the_serving_thread() -> None:
    """A new epoch only shuts down an old inbound socket; the thread that serves it closes it."""
    worker = _make_worker()
    table = worker.peer_table
    table.configure({"epoch": 1, "token": "secret", "self_id": 0})
    client, thread = _connect(worker)
    hello = {"cmd": PeerFrameKind.HELLO, "epoch": 1, "token": "secret", "from_id": 1}
    assert _call(client, hello)["ok"]
    (inbound,) = table._inbound_socks[(1, 1)]
    closed_by: list[threading.Thread] = []
    remove_client = worker.remove_client

    def _remove_client(conn: socket.socket) -> None:
        """Record the state of the socket when its thread is about to close it.

        Args:
            conn: Client socket of the current thread.
        """
        if conn.fileno() >= 0:
            closed_by.append(threading.current_thread())
        remove_client(conn)

    with mock.patch.object(worker, "remove_client", side_effect=_remove_client):
        table.configure({"epoch": 2, "token": "secret", "self_id": 0})
        thread.join(timeout=5.0)
    assert closed_by == [thread]
    assert inbound.fileno() == -1
    assert client.recv(1) == b""
    client.close()
    _close_fast(worker)


def test_local_cluster_leaves_no_threads() -> None:
    """``LocalCluster`` stops its accept threads, client threads, and worker threads."""
    before = set(threading.enumerate())
    with LocalCluster(num_workers=2, device=Backend.CPU):
        pass
    left = [t.name for t in set(threading.enumerate()) - before if re.search("_serve_client|judge|reaper", t.name)]
    assert not left


def test_accept_error_closes_the_worker() -> None:
    """An unexpected error closes the worker, restores the handlers, and gives exit code 1."""
    fake_sock = mock.MagicMock()
    fake_sock.getsockname.return_value = ("127.0.0.1", 7799)
    fake_sock.accept.side_effect = OSError(24, "Too many open files")
    handlers = [signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)]
    argv = ["densor-worker", "--device", "cpu", "--name", "accept-error", "--no-wake-detect"]
    with (
        mock.patch.object(worker_cli.socket, "socket", return_value=fake_sock),
        mock.patch.object(sys, "argv", argv),
        pytest.raises(OSError, match="Too many open files"),
    ):
        worker_cli.main()
    assert [signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)] == handlers
    assert not [t for t in threading.enumerate() if "accept-error" in t.name]

    with (
        mock.patch.object(worker_cli, "_process_ends_with_worker", False),
        mock.patch.object(worker_cli, "main", side_effect=OSError(24, "Too many open files")),
        mock.patch.object(worker_cli, "_exit_process") as exit_process,
    ):
        worker_cli.run_process()
    exit_process.assert_called_once_with(1)


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
@pytest.mark.parametrize("accept_fails", [False, True])
def test_pending_signals_do_not_skip_the_cleanup(sig: signal.Signals, accept_fails: bool) -> None:
    """Signals that are pending when the handlers change do not stop the cleanup.

    Args:
        sig: Signal to send.
        accept_fails: Whether an ``accept()`` error starts the cleanup, and not a signal.
    """
    set_handler = signal.signal
    # A background job of a shell starts with SIGINT ignored, and the worker keeps that.
    previous = set_handler(signal.SIGINT, signal.default_int_handler)
    handlers = [signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)]
    pending = 3

    def _set_handler(signum: int, handler: Any) -> Any:
        """Send ``sig`` just before a handler changes to ``SIG_IGN``.

        Args:
            signum: Signal number to change.
            handler: New handler.

        Returns:
            Previous handler.
        """
        nonlocal pending
        if handler is signal.SIG_IGN and pending:
            pending -= 1
            signal.raise_signal(sig)
        return set_handler(signum, handler)

    def _accept() -> None:
        """Fail, or receive the first signal.

        Raises:
            OSError: If ``accept_fails`` is set.
        """
        if accept_fails:
            raise OSError(24, "Too many open files")
        signal.raise_signal(sig)

    fake_sock = mock.MagicMock()
    fake_sock.getsockname.return_value = ("127.0.0.1", 7799)
    fake_sock.accept.side_effect = _accept
    argv = ["--device", "cpu", "--name", "pending-signal", "--no-wake-detect"]
    try:
        with (
            mock.patch.object(worker_cli.socket, "socket", return_value=fake_sock),
            mock.patch.object(worker_cli.signal, "signal", side_effect=_set_handler),
        ):
            if accept_fails:
                with pytest.raises(OSError, match="Too many open files"):
                    worker_cli.main(argv)
            else:
                assert worker_cli.main(argv) == 0
        assert not pending
        assert [signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)] == handlers
    finally:
        for signum, handler in zip((signal.SIGTERM, signal.SIGINT), handlers, strict=True):
            set_handler(signum, handler)
        set_handler(signal.SIGINT, previous)
    # The patch is for the whole process, so a thread of an earlier test can also get and close this socket.
    fake_sock.close.assert_called()
    assert not [t for t in threading.enumerate() if "pending-signal" in t.name]


def test_ignored_sigint_stays_ignored() -> None:
    """A worker that starts with ``SIGINT`` ignored, as a shell background job does, keeps it ignored."""
    seen: list[Any] = []

    def _accept() -> None:
        """Record the ``SIGINT`` handler, and stop the worker."""
        seen.append(signal.getsignal(signal.SIGINT))
        signal.raise_signal(signal.SIGTERM)

    fake_sock = mock.MagicMock()
    fake_sock.getsockname.return_value = ("127.0.0.1", 7799)
    fake_sock.accept.side_effect = _accept
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        with mock.patch.object(worker_cli.socket, "socket", return_value=fake_sock):
            assert worker_cli.main(["--device", "cpu", "--no-wake-detect"]) == 0
        seen.append(signal.getsignal(signal.SIGINT))
    finally:
        signal.signal(signal.SIGINT, previous)
    assert seen == [signal.SIG_IGN, signal.SIG_IGN]


def test_exit_process_skips_the_cleanup_for_live_threads() -> None:
    """A live thread selects ``os._exit``; without one, the process exits in the normal way."""
    main_thread = threading.main_thread()
    stuck = threading.Thread(name="stuck-kernel")
    with (
        mock.patch.object(worker_cli.threading, "enumerate", return_value=[main_thread, stuck]),
        mock.patch.object(worker_cli.os, "_exit") as hard_exit,
        mock.patch.object(worker_cli.logger, "warning") as warning,
    ):
        worker_cli._exit_process(0)
    hard_exit.assert_called_once_with(0)
    assert "stuck-kernel" in str(warning.call_args)
    with (
        mock.patch.object(worker_cli.threading, "enumerate", return_value=[main_thread]),
        pytest.raises(SystemExit) as exc,
    ):
        worker_cli._exit_process(2)
    assert exc.value.code == 2


def test_process_stops_cleanly_with_busy_clients(tmp_path: Path) -> None:
    """A real worker process returns 0 for repeated ``SIGTERM`` signals while clients run operations.

    Args:
        tmp_path: Tier-2 cache directory.
    """
    cmd = [sys.executable, "-m", "densor.worker", "--device", "cpu", "--port", "0", "--nvme-cache-dir", str(tmp_path)]
    proc = subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
    try:
        assert proc.stderr is not None
        port = 0
        while not port:
            line = proc.stderr.readline()
            assert line, "the worker did not start"
            match = re.search(r"listening on 127\.0\.0\.1:(\d+)", line)
            port = int(match.group(1)) if match else 0

        busy = threading.Barrier(4)

        def _client(index: int) -> None:
            """Run matrix products until the worker closes the connection.

            Args:
                index: Client number, used for the shard IDs.
            """
            shard = {"shape": [256, 256], "dtype": "float32"}
            a, out = 10 * index + 1, 10 * index + 2
            product = {"cmd": RpcCommand.MM, "a_id": a, "b_id": a, "out_id": out}
            with socket.create_connection(("127.0.0.1", port)) as sock:
                assert _call(sock, {"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": a, **shard})["ok"]
                tier2 = {"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": out + 1, "tier": "tier2", **shard}
                assert _call(sock, tier2)["ok"]
                assert _call(sock, product)["ok"]
                busy.wait(10.0)
                try:
                    while True:
                        _call(sock, product)
                except (EOFError, OSError):
                    pass

        clients = [threading.Thread(target=_client, args=(i,), daemon=True) for i in range(3)]
        for thread in clients:
            thread.start()
        busy.wait(10.0)
        assert list(tmp_path.iterdir())
        deadline = time.monotonic() + 10.0
        while proc.poll() is None and time.monotonic() < deadline:
            proc.send_signal(signal.SIGTERM)
            time.sleep(0.01)
        stderr = proc.stderr.read()
        assert proc.returncode == 0, stderr
        assert "terminate called" not in stderr
        assert "did not stop" not in stderr
        assert "still run at exit" not in stderr
        assert not list(tmp_path.iterdir())
        for thread in clients:
            thread.join(timeout=5.0)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        if proc.stderr is not None:
            proc.stderr.close()
