"""FastAPI routers for the Densor cluster debug dashboard (UI, JSON API, and SSE)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Annotated, Any

import anyio
from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse

from ..enums import OpPath, TierFilter
from .schemas import (
    ClusterResponse,
    DashboardSnapshot,
    GcRequest,
    GcResponse,
    HealthResponse,
    OpsRecentResponse,
    ProbeRequest,
    ProbeResponse,
    SessionsResponse,
    ShardsResponse,
)
from .state import DashboardState

STATIC_DIR = Path(__file__).resolve().parent / "static"

ui_router = APIRouter()
api_router = APIRouter(prefix="/api")


def get_dashboard_state(request: Request) -> DashboardState:
    """Resolve the shared :class:`DashboardState` from FastAPI app state.

    Args:
        request: Incoming FastAPI request object.

    Returns:
        Bound :class:`DashboardState` instance.
    """
    return request.app.state.dashboard


def get_host_port(request: Request) -> tuple[str, int]:
    """Resolve the bound ``(host, port)`` tuple for the active dashboard server.

    Args:
        request: Incoming FastAPI request object.

    Returns:
        Tuple of ``(host, port)``.
    """
    host_ref = getattr(request.app.state, "host_ref", None)
    if host_ref is not None:
        return host_ref()
    return ("127.0.0.1", 7700)


@ui_router.get("/", include_in_schema=False)
@ui_router.get("/index.html", include_in_schema=False)
def get_index() -> FileResponse:
    """Serve the zero-build static Web UI entrypoint.

    Returns:
        :class:`FileResponse` pointing to ``static/index.html``.
    """
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")


@api_router.get("/health", response_model=HealthResponse, tags=["cluster"])
def get_health(
    state: Annotated[DashboardState, Depends(get_dashboard_state)],
    host_port: Annotated[tuple[str, int], Depends(get_host_port)],
) -> dict[str, Any]:
    """Return server health, uptime, probe policy, and local session metadata.

    Args:
        state: Injected dashboard coordinator state.
        host_port: Injected ``(host, port)`` tuple.

    Returns:
        Health response payload dictionary.
    """
    return state.get_health(host=host_port[0], port=host_port[1])


@api_router.get("/cluster", response_model=ClusterResponse, tags=["cluster"])
def get_cluster(state: Annotated[DashboardState, Depends(get_dashboard_state)]) -> dict[str, Any]:
    """Return live cluster telemetry, unified pool totals, and topology graph.

    Args:
        state: Injected dashboard coordinator state.

    Returns:
        Cluster telemetry dictionary.
    """
    return state.get_cluster()


@api_router.get("/shards", response_model=ShardsResponse, tags=["memory"])
def get_shards(
    state: Annotated[DashboardState, Depends(get_dashboard_state)],
    worker: Annotated[str | None, Query()] = None,
    tier: Annotated[TierFilter | None, Query()] = None,
    dtype: Annotated[str | None, Query()] = None,
    session: Annotated[str | None, Query()] = None,
) -> dict[str, Any]:
    """Return live ``StorageEntry`` shard placements with optional filters.

    Args:
        state: Injected dashboard coordinator state.
        worker: Optional worker name/endpoint substring filter.
        tier: Optional residency tier filter (``"tier0"``, ``"tier1"``, ``"tier2"``, ``"mixed"``).
        dtype: Optional dtype substring filter.
        session: Optional session ID substring filter.

    Returns:
        Filtered shard summary and placement response dictionary.
    """
    return state.get_shards(worker=worker, tier=tier, dtype=dtype, session=session)


@api_router.get("/ops/recent", response_model=OpsRecentResponse, tags=["dispatch"])
def get_ops_recent(
    state: Annotated[DashboardState, Depends(get_dashboard_state)],
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    path: Annotated[OpPath | None, Query()] = None,
    q: Annotated[str | None, Query()] = None,
    query: Annotated[str | None, Query()] = None,
) -> dict[str, Any]:
    """Return recent ATen operations and dispatch breakdown statistics.

    Args:
        state: Injected dashboard coordinator state.
        limit: Maximum number of operations to return.
        path: Optional execution path filter (``"native"`` or ``"cpu_fallback"``).
        q: Optional search query alias.
        query: Optional search query string over op name, dtype, and shapes.

    Returns:
        Recent operations and summary stats dictionary.
    """
    return state.get_ops_recent(limit=limit, path=path, query=q if q is not None else query)


@api_router.get("/sessions", response_model=SessionsResponse, tags=["sessions"])
def get_sessions(state: Annotated[DashboardState, Depends(get_dashboard_state)]) -> dict[str, Any]:
    """Return active controller and worker-tracked session lease telemetry.

    Args:
        state: Injected dashboard coordinator state.

    Returns:
        Sessions summary dictionary.
    """
    return state.get_sessions()


@api_router.post("/gc", response_model=GcResponse, tags=["sessions"])
def post_gc(
    state: Annotated[DashboardState, Depends(get_dashboard_state)],
    body: Annotated[GcRequest | None, Body()] = None,
) -> dict[str, Any]:
    """Trigger distributed garbage collection on controller and connected workers.

    Args:
        state: Injected dashboard coordinator state.
        body: Optional GC parameters controlling cache release and session scope.

    Returns:
        GC execution summary dictionary.
    """
    req = body or GcRequest()
    return state.run_gc(
        empty_cache=req.empty_cache,
        release_demo=req.release_demo,
        session_id=req.session_id,
    )


@api_router.post("/probe", response_model=ProbeResponse, tags=["debug"])
def post_probe(
    body: ProbeRequest,
    state: Annotated[DashboardState, Depends(get_dashboard_state)],
) -> dict[str, Any]:
    """Execute a diagnostic probe tensor allocation or op when probe actions are enabled.

    Args:
        body: Probe action request payload.
        state: Injected dashboard coordinator state.

    Returns:
        Probe action result dictionary.

    Raises:
        HTTPException: With status ``403`` if probe is disabled or ``400`` for invalid action.
    """
    try:
        return state.run_probe(action=body.action, size_mb=body.size_mb)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.get(
    "/events",
    tags=["stream"],
    summary="Server-Sent Events stream of live dashboard snapshots",
    responses={
        200: {
            "description": "SSE stream emitting `event: snapshot` JSON frames matching DashboardSnapshot.",
            "content": {"text/event-stream": {"schema": DashboardSnapshot.model_json_schema()}},
        }
    },
)
async def stream_events(
    request: Request,
    state: Annotated[DashboardState, Depends(get_dashboard_state)],
    host_port: Annotated[tuple[str, int], Depends(get_host_port)],
    interval: Annotated[float, Query(ge=0.25, le=30.0)] = 1.5,
    ops_limit: Annotated[int, Query(ge=1, le=500)] = 150,
    max_events: Annotated[int | None, Query(ge=1, le=10000)] = None,
) -> StreamingResponse:
    """Stream periodic :class:`DashboardSnapshot` payloads as Server-Sent Events.

    Args:
        request: Incoming FastAPI request used to detect client disconnect.
        state: Injected dashboard coordinator state.
        host_port: Injected ``(host, port)`` tuple.
        interval: Refresh period in seconds between emitted snapshots.
        ops_limit: Maximum recent ops included in each snapshot.
        max_events: Optional upper bound on emitted SSE events.

    Returns:
        ``text/event-stream`` :class:`StreamingResponse`.
    """
    async def _event_generator() -> AsyncGenerator[str, None]:
        """Yield formatted SSE ``snapshot`` frames until disconnect or shutdown.

        Yields:
            SSE frame strings formatted with ``id``, ``event``, and JSON ``data``.
        """
        seq = 0
        while not state.is_closing():
            if await request.is_disconnected():
                break
            payload = await anyio.to_thread.run_sync(
                lambda: state.snapshot_all(host=host_port[0], port=host_port[1], ops_limit=ops_limit)
            )
            seq += 1
            encoded = json.dumps(payload, separators=(",", ":"))
            yield f"id: {seq}\nevent: snapshot\ndata: {encoded}\n\n"
            if max_events is not None and seq >= max_events:
                break

            remaining = float(interval)
            while remaining > 0.0 and not state.is_closing():
                if await request.is_disconnected():
                    return
                step = min(0.1, remaining)
                await asyncio.sleep(step)
                remaining -= step

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
