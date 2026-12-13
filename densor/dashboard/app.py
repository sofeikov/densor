"""FastAPI application factory, Uvicorn lifecycle server, and CLI entrypoint."""

from __future__ import annotations

import signal
import socket
import threading
import time
import webbrowser
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import typer
import uvicorn
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles

from ..cli_utils import run_typer_cli
from ..logging_utils import configure_logging, get_logger
from ..runtime import DensorRuntime
from ..smi import parse_workers_spec
from .routes import STATIC_DIR, api_router, ui_router
from .state import DashboardState, _is_loopback

logger = get_logger(__name__)


def create_app(
    state: DashboardState | None = None,
    *,
    host_ref: Callable[[], tuple[str, int]] | None = None,
    manage_state_lifecycle: bool | None = None,
) -> FastAPI:
    """Create the FastAPI application serving static UI assets, JSON API, SSE, and OpenAPI.

    Args:
        state: Optional pre-built :class:`DashboardState` instance.
        host_ref: Optional callable returning ``(host, port)`` of the bound socket.
        manage_state_lifecycle: Override whether the FastAPI lifespan closes ``state``.

    Returns:
        Configured :class:`FastAPI` application instance.
    """
    dash_state = state if state is not None else DashboardState()
    owns_state = (state is None) if manage_state_lifecycle is None else bool(manage_state_lifecycle)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        """Manage FastAPI startup/shutdown lifecycle and close owned dashboard state.

        Args:
            _app: FastAPI application instance.

        Yields:
            ``None`` for the active application lifetime.
        """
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
        """Disable browser/proxy caching for HTML UI and live JSON API routes.

        Args:
            request: Incoming Starlette/FastAPI request.
            call_next: Next ASGI middleware or route handler.

        Returns:
            HTTP response with ``Cache-Control: no-store`` when applicable.
        """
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
        """Bind the listening socket and configure the embedded Uvicorn server.

        Args:
            host: Bind address (IPv4, IPv6, or hostname).
            port: TCP port (``0`` selects an ephemeral free port).
            state: Shared :class:`DashboardState` backing the API routes.
            quiet: Suppress Uvicorn access logs and lower log verbosity when ``True``.
        """
        self.state: DashboardState = state
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        self._sock: socket.socket = socket.socket(family, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, int(port)))
        self._sock.listen(128)
        sockname = self._sock.getsockname()
        self.host: str = str(sockname[0])
        self.port: int = int(sockname[1])

        self.app: FastAPI = create_app(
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
        self._server: uvicorn.Server = uvicorn.Server(config)
        self._thread: threading.Thread | None = None
        self._stopped: threading.Event = threading.Event()

    @property
    def url(self) -> str:
        """Return the base HTTP URL for connecting to this dashboard server.

        Returns:
            Base HTTP URL string.
        """
        disp_host = "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
        return f"http://{disp_host}:{self.port}"

    def start(self) -> DashboardServer:
        """Start serving HTTP requests in a background daemon thread.

        Returns:
            ``self`` once Uvicorn reports readiness (or timeout elapses).
        """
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
        """Block until :meth:`stop` is called."""
        while not self._stopped.is_set():
            self._stopped.wait(0.5)

    def stop(self) -> None:
        """Signal shutdown, join the Uvicorn thread, close the socket, and release state."""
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
        """Start the dashboard server when entering a context manager block.

        Returns:
            Started :class:`DashboardServer` instance.
        """
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        """Stop the dashboard server upon exiting the context manager block.

        Args:
            *_exc: Exception tuple ignored during cleanup.
        """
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
    """Start the embedded Densor FastAPI debug dashboard server.

    Args:
        host: Bind address (defaults to ``"127.0.0.1"``).
        port: HTTP port (defaults to ``7700``; ``0`` selects an ephemeral port).
        endpoints: Optional explicit list of worker endpoint dictionaries.
        runtime: Optional :class:`DensorRuntime` instance to inspect.
        state_file: Optional NVML cluster state JSON file path.
        timeout: Per-worker RPC timeout in seconds.
        open_browser: Open the dashboard URL in the system browser when ``True``.
        block: Block the calling thread until interrupted when ``True``.
        enable_probe: Override ``POST /api/probe`` policy (defaults to loopback-only).
        quiet: Suppress Uvicorn access logs when ``True``.

    Returns:
        Started :class:`DashboardServer` instance.
    """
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


app = typer.Typer(
    name="densor-dashboard",
    help="Embedded Densor FastAPI cluster debug dashboard (Web UI + JSON API + SSE).",
    add_completion=False,
    rich_markup_mode=None,
    context_settings={"help_option_names": ["-h", "--help"]},
)


@app.command(help="Embedded Densor FastAPI cluster debug dashboard (Web UI + JSON API + SSE).")
def dashboard_cli(
    host: Annotated[str, typer.Option("--host", help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="HTTP port.")] = 7700,
    workers: Annotated[
        str | None,
        typer.Option("--workers", help="Worker endpoints override: [name=]host:port,... or JSON array."),
    ] = None,
    state_file: Annotated[
        str | None,
        typer.Option("--state-file", help="Optional NVML cluster state JSON file instead of live TCP polling."),
    ] = None,
    timeout: Annotated[float, typer.Option("--timeout", help="Worker RPC timeout in seconds.")] = 2.0,
    open_browser: Annotated[
        bool,
        typer.Option("--open", help="Open the dashboard URL in your default browser."),
    ] = False,
    enable_probe: Annotated[
        bool | None,
        typer.Option("--enable-probe/--no-probe", help="Allow or disable POST /api/probe actions."),
    ] = None,
    log_level: Annotated[
        str,
        typer.Option(
            "--log-level",
            envvar="DENSOR_LOG_LEVEL",
            help="Logging level (DEBUG, INFO, WARNING, ERROR).",
        ),
    ] = "INFO",
) -> None:
    """Run the standalone Densor debug dashboard server until interrupted.

    Args:
        host: Bind IP or hostname for the HTTP server.
        port: HTTP port to bind.
        workers: Optional ``[name=]host:port,...`` or JSON worker override string.
        state_file: Optional NVML cluster state JSON file path.
        timeout: Per-worker RPC timeout in seconds.
        open_browser: Whether to open the dashboard URL in the default browser.
        enable_probe: Tri-state flag overriding ``POST /api/probe`` availability
            (defaults to enabled only on loopback hosts when ``None``).
        log_level: Logging severity level name.
    """
    configure_logging(level=log_level)
    endpoints = parse_workers_spec(workers) if workers else None

    server = serve_dashboard(
        host=host,
        port=port,
        endpoints=endpoints,
        state_file=state_file,
        timeout=timeout,
        open_browser=open_browser,
        block=False,
        enable_probe=enable_probe,
        quiet=True,
    )

    def _on_signal(_signum: int, _frame: object) -> None:
        """Stop the embedded server on SIGINT or SIGTERM.

        Args:
            _signum: POSIX signal number.
            _frame: Interrupted stack frame object.
        """
        server.stop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _on_signal)
        except (OSError, ValueError):
            pass

    logger.info("Web UI:  %s/", server.url)
    logger.info("OpenAPI: %s/docs  |  %s/openapi.json", server.url, server.url)
    logger.info("Stream:  %s/api/events (SSE)", server.url)
    logger.info("JSON:    %s/api/cluster  |  /api/shards  |  /api/ops/recent  |  /api/sessions", server.url)
    logger.info(
        "Control: POST %s/api/gc (probe=%s)",
        server.url,
        "enabled" if server.state.enable_probe else "disabled",
    )

    try:
        server.wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m densor.dashboard`` and ``densor-dashboard``.

    Args:
        argv: Optional sequence of CLI arguments. Uses ``sys.argv[1:]`` when ``None``.

    Returns:
        Process exit code (``0`` on clean exit).

    Raises:
        SystemExit: Raised with code ``0`` when ``-h`` or ``--help`` is passed.
    """
    return run_typer_cli(app, argv=argv, prog_name="densor-dashboard", exit_on_help=True)
