"""Embedded FastAPI cluster debug dashboard package for Densor."""

from __future__ import annotations

from . import schemas
from .app import DashboardServer, create_app, main, serve_dashboard
from .state import DashboardState, _is_loopback

__all__ = [
    "DashboardServer",
    "DashboardState",
    "create_app",
    "serve_dashboard",
    "main",
    "schemas",
]
