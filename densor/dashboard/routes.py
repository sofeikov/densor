"""FastAPI routers for the Densor cluster debug dashboard (UI, JSON API, and SSE)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator, Literal

import anyio
from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse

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
    return request.app.state.dashboard


def get_host_port(request: Request) -> tuple[str, int]:
    host_ref = getattr(request.app.state, "host_ref", None)
    if host_ref is not None:
        return host_ref()
    return ("127.0.0.1", 7700)


@ui_router.get("/", include_in_schema=False)
@ui_router.get("/index.html", include_in_schema=False)
def get_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")


@api_router.get("/health", response_model=HealthResponse, tags=["cluster"])
def get_health(
    state: DashboardState = Depends(get_dashboard_state),
    host_port: tuple[str, int] = Depends(get_host_port),
) -> dict[str, Any]:
    return state.get_health(host=host_port[0], port=host_port[1])


@api_router.get("/cluster", response_model=ClusterResponse, tags=["cluster"])
def get_cluster(state: DashboardState = Depends(get_dashboard_state)) -> dict[str, Any]:
    return state.get_cluster()


@api_router.get("/shards", response_model=ShardsResponse, tags=["memory"])
def get_shards(
    worker: str | None = Query(default=None),
    tier: str | None = Query(default=None),
    dtype: str | None = Query(default=None),
    session: str | None = Query(default=None),
    state: DashboardState = Depends(get_dashboard_state),
) -> dict[str, Any]:
    return state.get_shards(worker=worker, tier=tier, dtype=dtype, session=session)


@api_router.get("/ops/recent", response_model=OpsRecentResponse, tags=["dispatch"])
def get_ops_recent(
    limit: int = Query(default=100, ge=1, le=500),
    path: Literal["native", "cpu_fallback"] | None = Query(default=None),
    q: str | None = Query(default=None),
    query: str | None = Query(default=None),
    state: DashboardState = Depends(get_dashboard_state),
) -> dict[str, Any]:
    return state.get_ops_recent(limit=limit, path=path, query=q if q is not None else query)


@api_router.get("/sessions", response_model=SessionsResponse, tags=["sessions"])
def get_sessions(state: DashboardState = Depends(get_dashboard_state)) -> dict[str, Any]:
    return state.get_sessions()


@api_router.post("/gc", response_model=GcResponse, tags=["sessions"])
def post_gc(
    body: GcRequest | None = Body(default=None),
    state: DashboardState = Depends(get_dashboard_state),
) -> dict[str, Any]:
    req = body or GcRequest()
    return state.run_gc(
        empty_cache=req.empty_cache,
        release_demo=req.release_demo,
        session_id=req.session_id,
    )


@api_router.post("/probe", response_model=ProbeResponse, tags=["debug"])
def post_probe(
    body: ProbeRequest,
    state: DashboardState = Depends(get_dashboard_state),
) -> dict[str, Any]:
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
    interval: float = Query(default=1.5, ge=0.25, le=30.0),
    ops_limit: int = Query(default=150, ge=1, le=500),
    max_events: int | None = Query(default=None, ge=1, le=10000),
    state: DashboardState = Depends(get_dashboard_state),
    host_port: tuple[str, int] = Depends(get_host_port),
) -> StreamingResponse:
    async def _event_generator() -> AsyncIterator[str]:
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
