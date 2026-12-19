"""Structured logging configuration and logger helpers for densor."""

from __future__ import annotations

import logging
import os
import sys
from typing import TextIO

DENSOR_LOGGER_NAME = "densor"
DEFAULT_LOG_FORMAT = "%(asctime)s %(levelname)-7s [%(name)s] %(message)s"
DEFAULT_DATE_FORMAT = "%H:%M:%S"

_LOG_LEVEL_MAP: dict[str, int] = {
    "CRITICAL": logging.CRITICAL,
    "FATAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARN": logging.WARNING,
    "WARNING": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
    "NOTSET": logging.NOTSET,
}


class _DensorStreamHandler(logging.StreamHandler[TextIO]):
    """Marker stream handler owned by :func:`configure_logging`."""


def _ensure_null_handler(logger_name: str = DENSOR_LOGGER_NAME) -> None:
    """Attach a ``NullHandler`` to the root package logger when no handlers exist.

    Args:
        logger_name: Name of the package logger to guard against unconfigured
            ``lastResort`` warnings.
    """
    pkg_logger = logging.getLogger(logger_name)
    if not pkg_logger.handlers:
        pkg_logger.addHandler(logging.NullHandler())


def resolve_log_level(level: str | int | None = None, *, default: int = logging.INFO) -> int:
    """Resolve a logging level from an explicit value, environment variable, or default.

    Args:
        level: Explicit numeric level or case-insensitive level name (such as
            ``"DEBUG"``, ``"INFO"``, ``"WARNING"``, ``"WARN"``, ``"ERROR"``, or
            ``"CRITICAL"``). When ``None``, checks ``DENSOR_LOG_LEVEL``.
        default: Fallback numeric logging level when neither ``level`` nor
            ``DENSOR_LOG_LEVEL`` is set.

    Returns:
        Numeric ``logging`` level constant.

    Raises:
        ValueError: If ``level`` or ``DENSOR_LOG_LEVEL`` is not a recognized
            level name or valid integer level.
    """
    candidate: str | int | None = level
    if candidate is None:
        env_val = os.environ.get("DENSOR_LOG_LEVEL", "").strip()
        if not env_val:
            return default
        candidate = env_val

    if isinstance(candidate, bool):
        raise ValueError(f"Invalid log level: {candidate!r}")
    if isinstance(candidate, int):
        return candidate

    normalized = candidate.strip().upper()
    if normalized in _LOG_LEVEL_MAP:
        return _LOG_LEVEL_MAP[normalized]
    raise ValueError(
        f"Invalid log level {candidate!r}; expected one of {', '.join(sorted(_LOG_LEVEL_MAP))} or an integer"
    )


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the ``densor`` hierarchy with a ``NullHandler`` guard.

    Args:
        name: Logger name, typically ``__name__``.

    Returns:
        Configured :class:`logging.Logger` instance for ``name``.
    """
    _ensure_null_handler()
    return logging.getLogger(name)


def configure_logging(
    level: str | int | None = None,
    *,
    stream: TextIO | None = None,
    fmt: str = DEFAULT_LOG_FORMAT,
    datefmt: str = DEFAULT_DATE_FORMAT,
    logger_name: str = DENSOR_LOGGER_NAME,
    force: bool = False,
) -> logging.Logger:
    """Configure structured logging for densor CLIs and applications.

    Attaches or updates a dedicated stream handler writing to ``stderr`` by
    default so ``stdout`` remains clean for structured JSON or table output.
    Propagation to the root logger is preserved so test frameworks such as
    pytest ``caplog`` continue to observe emitted records.

    Args:
        level: Explicit logging level or name. Defaults to ``DENSOR_LOG_LEVEL``
            or ``INFO`` when unset.
        stream: Target output text stream. Defaults to ``sys.stderr``.
        fmt: Logging formatter string.
        datefmt: Timestamp format string passed to ``logging.Formatter``.
        logger_name: Target logger name to configure (defaults to ``"densor"``).
        force: When ``True``, replace any existing densor stream handler instead
            of updating it in place.

    Returns:
        The configured :class:`logging.Logger` instance.

    Raises:
        ValueError: If ``level`` is invalid.
    """
    resolved_level = resolve_log_level(level)
    target_stream: TextIO = stream if stream is not None else sys.stderr
    logger = logging.getLogger(logger_name)
    logger.setLevel(resolved_level)
    logger.propagate = True

    formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)
    existing = [h for h in logger.handlers if isinstance(h, _DensorStreamHandler)]

    if force:
        for handler in existing:
            logger.removeHandler(handler)
            handler.close()
        existing = []

    if existing:
        handler = existing[0]
        handler.setLevel(resolved_level)
        handler.setFormatter(formatter)
        if getattr(handler.stream, "closed", False):
            handler.stream = target_stream
        else:
            handler.setStream(target_stream)
    else:
        handler = _DensorStreamHandler(target_stream)
        handler.setLevel(resolved_level)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def _has_real_handler(logger: logging.Logger) -> bool:
    """Return whether ``logger`` has any real output handler attached.

    Args:
        logger: Logger instance whose handlers should be inspected.

    Returns:
        ``True`` if at least one non-``NullHandler``, non-pytest
        ``LogCaptureHandler`` handler is present; otherwise ``False``.
    """
    for handler in logger.handlers:
        if isinstance(handler, logging.NullHandler):
            continue
        if type(handler).__name__ == "LogCaptureHandler":
            continue
        return True
    return False


def ensure_logging(
    level: str | int | None = None,
    *,
    logger_name: str = DENSOR_LOGGER_NAME,
) -> logging.Logger:
    """Ensure ``logger_name`` emits to a real handler when no app logging is configured.

    Intended for library helpers (such as :func:`densor.print_status` or
    :class:`densor.profile`) so output is visible in interactive sessions without
    overriding host application logging configuration.

    Args:
        level: Logging level used only when configuring a new handler.
        logger_name: Target package logger name to check and optionally configure.

    Returns:
        The target :class:`logging.Logger` instance.
    """
    target = logging.getLogger(logger_name)
    root = logging.getLogger()
    if _has_real_handler(target) or _has_real_handler(root):
        return target
    return configure_logging(level=level, logger_name=logger_name)


_ensure_null_handler()

__all__ = [
    "DEFAULT_DATE_FORMAT",
    "DEFAULT_LOG_FORMAT",
    "DENSOR_LOGGER_NAME",
    "configure_logging",
    "ensure_logging",
    "get_logger",
    "resolve_log_level",
]
