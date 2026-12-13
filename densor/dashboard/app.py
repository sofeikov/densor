"""FastAPI application factory, Uvicorn lifecycle server, and CLI entrypoint."""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from pathlib import Path
import signal
import socket
import sys
import threading
import time
from typing import Any, AsyncIterator, Callable
import webbrowser

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
import uvicorn

from ..runtime import DensorRuntime
from ..smi import parse_workers_spec
from .routes import STATIC_DIR, api_router, ui_router
from .state import DashboardState, _is_loopback


def create_app(
    state: DashboardState | None = None,
    *,
    host_ref: Callable[[], tuple[str, int]] | None = None,
    manage_state_lifecycle: bool | None = None,
) -> FastAPI:
    """Create the FastAPI application serving static UI assets, JSON API, SSE, and OpenAPI."""
    dash_state = state if state is not None else DashboardState()
    owns_state = (state is None) if manage_state_lifecycle is None else bool(manage_state_lifecycle)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            dash_state.request_shutdown()
            if owns_state:
                dash_state.close()

    app = FastAPI(
        title="Densor Cluster Debug Dashboard",
        version="0.1.0",
        description=(
            "Live heterogeneous GPU cluster telemetry, StorageEntry shard residency, "
            "native-vs-fallback ATen op feed, SSE streaming, active sessions, and GC controls."
        ),
        lifespan=_lifespan,
    )
    app.state.dashboard = dash_state
    app.state.host_ref = host_ref

    @app.middleware("http")
    async def _no_store_headers(request: Request, call_next: Callable[[Request], Any]) -> Any:
        response = await call_next(request)
        path = request.url.path
        if path in ("/", "/index.html") or (path.startswith("/api/") and path != "/api/events"):
            response.headers["Cache-Control"] = "no-store"
        return response

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.include_router(ui_router)
    app.include_router(api_router)
    return app


class DashboardServer:
    """Lifecycle wrapper around the embedded FastAPI + Uvicorn dashboard server."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 7700,
        state: DashboardState,
        quiet: bool = True,
    ) -> None:
        self.state = state
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        self._sock = socket.socket(family, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, int(port)))
        self._sock.listen(128)
        self.host, self.port = self._sock.getsockname()[:2]

        self.app = create_app(
            state,
            host_ref=lambda: (self.host, self.port),
            manage_state_lifecycle=False,
        )
        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="warning" if quiet else "info",
            access_log=not quiet,
        )
        self._server = uvicorn.Server(config)
        self._server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._thread: threading.Thread | None = None
        self._stopped = threading.Event()

    @property
    def url(self) -> str:
        disp_host = "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
        return f"http://{disp_host}:{self.port}"

    def start(self) -> DashboardServer:
        if self._thread is not None:
            return self
        self._thread = threading.Thread(
            target=self._server.run,
            kwargs={"sockets": [self._sock]},
            name="densor-dashboard",
            daemon=True,
        )
        self._thread.start()
        deadline = time.monotonic() + 5.0
        while not self._server.started and self._thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        return self

    def wait(self) -> None:
        while not self._stopped.is_set():
            self._stopped.wait(0.5)

    def stop(self) -> None:
        if self._stopped.is_set():
            return
        self._stopped.set()
        self.state.request_shutdown()
        self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        try:
            self._sock.close()
        except OSError:
            pass
        self.state.close()

    def __enter__(self) -> DashboardServer:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()


def serve_dashboard(
    host: str = "127.0.0.1",
    port: int = 7700,
    *,
    endpoints: list[dict[str, Any]] | None = None,
    runtime: DensorRuntime | None = None,
    state_file: str | Path | None = None,
    timeout: float = 2.0,
    open_browser: bool = False,
    block: bool = False,
    enable_probe: bool | None = None,
    quiet: bool = True,
) -> DashboardServer:
    """Start the embedded Densor FastAPI debug dashboard server."""
    if enable_probe is None:
        enable_probe = _is_loopback(host)

    state = DashboardState(
        runtime=runtime,
        endpoints=endpoints,
        state_file=state_file,
        timeout=timeout,
        enable_probe=enable_probe,
    )
    server = DashboardServer(host=host, port=port, state=state, quiet=quiet).start()
    if open_browser:
        try:
            webbrowser.open(server.url)
        except Exception:
            pass
    if block:
        try:
            server.wait()
        except KeyboardInterrupt:
            pass
        finally:
            server.stop()
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="densor-dashboard",
        description="Embedded Densor FastAPI cluster debug dashboard (Web UI + JSON API + SSE).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7700, help="HTTP port (default: 7700)")
    parser.add_argument(
        "--workers",
        default=None,
        help="Worker endpoints override: [name=]host:port,... or JSON array",
    )
    parser.add_argument(
        "--state-file",
        default=None,
        help="Optional NVML cluster state JSON file instead of live TCP polling",
    )
    parser.add_argument("--timeout", type=float, default=2.0, help="Worker RPC timeout in seconds (default: 2.0)")
    parser.add_argument("--open", action="store_true", help="Open the dashboard URL in your default browser")
    probe_grp = parser.add_mutually_exclusive_group()
    probe_grp.add_argument("--enable-probe", action="store_true", help="Allow POST /api/probe actions")
    probe_grp.add_argument("--no-probe", action="store_true", help="Disable POST /api/probe actions")
    args = parser.parse_args(argv)

    endpoints = parse_workers_spec(args.workers) if args.workers else None
    if args.enable_probe:
        enable_probe: bool | None = True
    elif args.no_probe:
        enable_probe = False
    else:
        enable_probe = None

    server = serve_dashboard(
        host=args.host,
        port=args.port,
        endpoints=endpoints,
        state_file=args.state_file,
        timeout=args.timeout,
        open_browser=args.open,
        block=False,
        enable_probe=enable_probe,
        quiet=True,
    )

    def _on_signal(_signum: int, _frame: object) -> None:
        server.stop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _on_signal)
        except (OSError, ValueError):
            pass

    print(f"[densor.dashboard] Web UI:  {server.url}/", flush=True)
    print(f"[densor.dashboard] OpenAPI: {server.url}/docs  |  {server.url}/openapi.json", flush=True)
    print(f"[densor.dashboard] Stream:  {server.url}/api/events (SSE)", flush=True)
    print(f"[densor.dashboard] JSON:    {server.url}/api/cluster  |  /api/shards  |  /api/ops/recent  |  /api/sessions", flush=True)
    print(f"[densor.dashboard] Control: POST {server.url}/api/gc (probe={'enabled' if server.state.enable_probe else 'disabled'})", flush=True)

    try:
        server.wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0
