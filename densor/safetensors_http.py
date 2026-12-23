"""HTTP Range client, range coalescing, URL guards, and lazy S3 resolution for safetensors."""

from __future__ import annotations

import http.client
import importlib
import ipaddress
import json
import os
import re
import socket
import ssl
import threading
import urllib.parse
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from typing import Any

from .logging_utils import get_logger

logger = get_logger(__name__)

DEFAULT_HTTP_RANGE_CONCURRENCY: int = 4
DEFAULT_HTTP_RANGE_MERGE_GAP_BYTES: int = 64 * 1024
DEFAULT_HTTP_RANGE_MAX_SPAN_BYTES: int = 32 * 1024 * 1024
DEFAULT_HTTP_RANGE_TIMEOUT_S: float = 30.0
DEFAULT_S3_PRESIGN_EXPIRES_S: int = 3600
DEFAULT_HTTP_INITIAL_HEADER_PROBE_BYTES: int = 64 * 1024

_MIN_RANGE_SPAN_BYTES: int = 64 * 1024
_MAX_RANGE_CONCURRENCY: int = 16
_MAX_REDIRECTS: int = 10
_MAX_RETRIES: int = 3
_RETRY_BACKOFF_S: tuple[float, ...] = (0.05, 0.15)
# A stream takes longer than a small read, so it also survives a longer break of the connection.
_STREAM_BACKOFF_S: tuple[float, ...] = (0.05, 0.25, 1.0, 3.0)
_RETRYABLE_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_REDIRECT_STATUSES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_SENSITIVE_REDIRECT_HEADERS: frozenset[str] = frozenset({"authorization", "cookie", "proxy-authorization"})
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
_CONTENT_RANGE_TOTAL_RE = re.compile(r"^bytes\s+\*/(\d+)$", re.IGNORECASE)
_LINK_LOCAL_V4 = ipaddress.IPv4Network("169.254.0.0/16")
_LINK_LOCAL_V6 = ipaddress.IPv6Network("fe80::/10")


class HttpRangeError(RuntimeError):
    """Raised when an HTTP Range read fails or returns an invalid byte range."""


class HttpRangeNotSupportedError(HttpRangeError):
    """Raised when a remote HTTP server ignores ``Range`` and responds with full ``200 OK``."""


@dataclass(frozen=True)
class RangeRequest:
    """One logical byte-range slice requested from a remote safetensors URL."""

    key: int
    byte_start: int
    byte_end: int


@dataclass(frozen=True)
class CoalescedRangeSpan:
    """One contiguous HTTP Range span serving one or more :class:`RangeRequest` items."""

    byte_start: int
    byte_end: int
    items: tuple[RangeRequest, ...]


def resolve_http_range_concurrency(value: int | None = None) -> int:
    """Resolve per-worker parallel HTTP Range concurrency clamped to ``[1, 16]``.

    Args:
        value: Optional explicit override; falls back to ``DENSOR_HTTP_RANGE_CONCURRENCY``.

    Returns:
        Clamped worker thread count for HTTP Range spans.
    """
    raw = str(value) if value is not None else os.environ.get("DENSOR_HTTP_RANGE_CONCURRENCY", "").strip()
    if not raw:
        return DEFAULT_HTTP_RANGE_CONCURRENCY
    try:
        parsed = int(raw)
    except ValueError:
        return DEFAULT_HTTP_RANGE_CONCURRENCY
    return max(1, min(_MAX_RANGE_CONCURRENCY, parsed))


def resolve_http_range_merge_gap_bytes(value: int | None = None) -> int:
    """Resolve the maximum byte gap merged between adjacent HTTP Range requests.

    Args:
        value: Optional explicit override; falls back to ``DENSOR_HTTP_RANGE_MERGE_GAP_BYTES``.

    Returns:
        Non-negative merge gap in bytes.
    """
    raw = str(value) if value is not None else os.environ.get("DENSOR_HTTP_RANGE_MERGE_GAP_BYTES", "").strip()
    if not raw:
        return DEFAULT_HTTP_RANGE_MERGE_GAP_BYTES
    try:
        parsed = int(raw)
    except ValueError:
        return DEFAULT_HTTP_RANGE_MERGE_GAP_BYTES
    return max(0, parsed)


def resolve_http_range_max_span_bytes(value: int | None = None) -> int:
    """Resolve the maximum merged HTTP Range span size in bytes.

    Args:
        value: Optional explicit override; falls back to ``DENSOR_HTTP_RANGE_MAX_SPAN_BYTES``.

    Returns:
        Span size cap in bytes (at least 64 KiB).
    """
    raw = str(value) if value is not None else os.environ.get("DENSOR_HTTP_RANGE_MAX_SPAN_BYTES", "").strip()
    if not raw:
        return DEFAULT_HTTP_RANGE_MAX_SPAN_BYTES
    try:
        parsed = int(raw)
    except ValueError:
        return DEFAULT_HTTP_RANGE_MAX_SPAN_BYTES
    return max(_MIN_RANGE_SPAN_BYTES, parsed)


def resolve_http_range_timeout_s(value: float | None = None) -> float:
    """Resolve per-request HTTP Range timeout in seconds.

    Args:
        value: Optional explicit override; falls back to ``DENSOR_HTTP_RANGE_TIMEOUT_S``.

    Returns:
        Positive timeout in seconds.
    """
    raw = str(value) if value is not None else os.environ.get("DENSOR_HTTP_RANGE_TIMEOUT_S", "").strip()
    if not raw:
        return DEFAULT_HTTP_RANGE_TIMEOUT_S
    try:
        parsed = float(raw)
    except ValueError:
        return DEFAULT_HTTP_RANGE_TIMEOUT_S
    return parsed if parsed > 0 else DEFAULT_HTTP_RANGE_TIMEOUT_S


def resolve_s3_presign_expires_s(value: int | None = None) -> int:
    """Resolve presigned URL expiration time in seconds for ``s3://`` URIs.

    Args:
        value: Optional explicit override; falls back to ``DENSOR_S3_PRESIGN_EXPIRES_S``.

    Returns:
        Presigned URL TTL in seconds (at least 60).
    """
    raw = str(value) if value is not None else os.environ.get("DENSOR_S3_PRESIGN_EXPIRES_S", "").strip()
    if not raw:
        return DEFAULT_S3_PRESIGN_EXPIRES_S
    try:
        parsed = int(raw)
    except ValueError:
        return DEFAULT_S3_PRESIGN_EXPIRES_S
    return max(60, parsed)


def is_http_url(raw: str) -> bool:
    """Return whether ``raw`` uses an ``http://`` or ``https://`` scheme.

    Args:
        raw: Candidate path or URL string.

    Returns:
        ``True`` if ``raw`` starts with ``http://`` or ``https://`` (case-insensitive).
    """
    lower = raw.strip().lower()
    return lower.startswith("http://") or lower.startswith("https://")


def is_s3_url(raw: str) -> bool:
    """Return whether ``raw`` uses an ``s3://`` scheme.

    Args:
        raw: Candidate path or URI string.

    Returns:
        ``True`` if ``raw`` starts with ``s3://`` (case-insensitive).
    """
    return raw.strip().lower().startswith("s3://")


def redact_url(url: str) -> str:
    """Strip userinfo, query parameters, and fragments from a URL for safe logging.

    Args:
        url: Raw URL string.

    Returns:
        Sanitized URL string containing only scheme, host, optional port, and path.
    """
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return "<invalid-url>"
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parsed.port}" if parsed.port is not None else host
    return urllib.parse.urlunsplit((parsed.scheme.lower(), netloc, parsed.path, "", ""))


def parse_allowed_http_hosts(spec: str | Sequence[str] | None) -> tuple[str, ...] | None:
    """Parse an HTTP host allowlist from a comma-separated string or sequence.

    Entries are normalized to lowercase hostnames or ``*.suffix`` wildcards.

    Args:
        spec: Comma-separated allowlist string, sequence of host patterns, or ``None``.

    Returns:
        Tuple of normalized allowlist entries, or ``None`` when unset.
    """
    if spec is None:
        return None
    raw_items: list[str]
    if isinstance(spec, str):
        stripped = spec.strip()
        if not stripped:
            return None
        raw_items = stripped.split(",")
    else:
        raw_items = [str(item) for item in spec]
    cleaned: list[str] = []
    for item in raw_items:
        token = item.strip().lower()
        if not token:
            continue
        if token.startswith("[") and token.endswith("]"):
            token = token[1:-1]
        cleaned.append(token)
    return tuple(cleaned) if cleaned else None


def _host_matches_pattern(hostname: str, pattern: str) -> bool:
    """Return whether lowercase ``hostname`` matches an exact host or ``*.suffix`` pattern.

    Args:
        hostname: Lowercase host without brackets.
        pattern: Lowercase exact host or ``*.suffix`` wildcard.

    Returns:
        ``True`` if ``hostname`` matches ``pattern``.
    """
    if pattern.startswith("*."):
        suffix = pattern[2:]
        return bool(suffix) and (hostname == suffix or hostname.endswith("." + suffix))
    return hostname == pattern


def _is_link_local_ip(hostname: str) -> bool:
    """Return whether ``hostname`` is a link-local or cloud metadata IP literal.

    Args:
        hostname: Lowercase hostname or IP literal without brackets.

    Returns:
        ``True`` for ``169.254.0.0/16`` and ``fe80::/10`` IP addresses.
    """
    try:
        addr = ipaddress.ip_address(hostname)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv4Address):
        return addr in _LINK_LOCAL_V4
    if addr.ipv4_mapped is not None and addr.ipv4_mapped in _LINK_LOCAL_V4:
        return True
    return addr in _LINK_LOCAL_V6


def validate_http_url(
    url: str,
    *,
    allowed_http_hosts: Sequence[str] | None = None,
) -> urllib.parse.ParseResult:
    """Validate an HTTP/HTTPS URL against scheme, metadata IP, and host allowlist rules.

    Args:
        url: Candidate HTTP/HTTPS URL.
        allowed_http_hosts: Optional exact or ``*.suffix`` host allowlist.

    Returns:
        Parsed URL result object.

    Raises:
        PermissionError: If the scheme is unsupported, hostname is missing, host is a
            blocked link-local/metadata IP, or host does not match ``allowed_http_hosts``.
    """
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise PermissionError(f"Unsupported URL scheme {parsed.scheme!r} for HTTP Range read: only http/https allowed")
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise PermissionError(f"HTTP Range URL is missing a hostname: {redact_url(url)}")

    allowlist = parse_allowed_http_hosts(allowed_http_hosts)
    explicitly_allowed = allowlist is not None and any(_host_matches_pattern(hostname, pat) for pat in allowlist)
    if _is_link_local_ip(hostname) and not explicitly_allowed:
        raise PermissionError(
            f"HTTP Range URL targets blocked link-local/metadata IP {hostname!r} "
            "(pass --allowed-http-hosts to allow explicitly)"
        )
    if allowlist is not None and not explicitly_allowed:
        raise PermissionError(
            f"HTTP Range host {hostname!r} is not in allowed_http_hosts ({', '.join(allowlist)})"
        )
    return parsed


def coalesce_byte_ranges(
    requests: Sequence[RangeRequest],
    *,
    merge_gap_bytes: int | None = None,
    max_span_bytes: int | None = None,
) -> list[CoalescedRangeSpan]:
    """Coalesce sorted adjacent or overlapping byte ranges into bounded HTTP Range spans.

    Requests whose individual size exceeds ``max_span_bytes`` are kept standalone so
    callers can stream them directly in bounded chunks without allocating a huge buffer.

    Args:
        requests: Non-empty byte-range requests targeting a single shard URL.
        merge_gap_bytes: Optional maximum gap between consecutive ranges to merge.
        max_span_bytes: Optional maximum size of a merged span.

    Returns:
        Ordered list of :class:`CoalescedRangeSpan` objects covering all non-empty requests.

    Raises:
        ValueError: If any request has negative or inverted bounds.
    """
    gap_cap = resolve_http_range_merge_gap_bytes(merge_gap_bytes)
    span_cap = resolve_http_range_max_span_bytes(max_span_bytes)
    valid: list[RangeRequest] = []
    for req in requests:
        if req.byte_start < 0 or req.byte_end < req.byte_start:
            raise ValueError(f"Invalid byte range [{req.byte_start}, {req.byte_end})")
        if req.byte_end > req.byte_start:
            valid.append(req)
    if not valid:
        return []
    valid.sort(key=lambda r: (r.byte_start, r.byte_end))

    spans: list[CoalescedRangeSpan] = []
    cur_start: int | None = None
    cur_end: int = 0
    cur_items: list[RangeRequest] = []

    def _flush() -> None:
        """Emit the current accumulated range span and reset cursor state."""
        nonlocal cur_start, cur_end, cur_items
        if cur_start is not None and cur_items:
            spans.append(CoalescedRangeSpan(byte_start=cur_start, byte_end=cur_end, items=tuple(cur_items)))
        cur_start = None
        cur_end = 0
        cur_items = []

    for req in valid:
        req_len = req.byte_end - req.byte_start
        if req_len > span_cap:
            _flush()
            spans.append(CoalescedRangeSpan(byte_start=req.byte_start, byte_end=req.byte_end, items=(req,)))
            continue
        if cur_start is None:
            cur_start = req.byte_start
            cur_end = req.byte_end
            cur_items = [req]
            continue
        gap = req.byte_start - cur_end
        merged_end = max(cur_end, req.byte_end)
        if gap <= gap_cap and (merged_end - cur_start) <= span_cap:
            cur_end = merged_end
            cur_items.append(req)
        else:
            _flush()
            cur_start = req.byte_start
            cur_end = req.byte_end
            cur_items = [req]
    _flush()
    return spans


def _build_ssl_context() -> ssl.SSLContext:
    """Create a default TLS context honoring ``SSL_CERT_FILE`` and ``REQUESTS_CA_BUNDLE``.

    Returns:
        Configured :class:`ssl.SSLContext` instance.
    """
    cafile = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE") or None
    if cafile and os.path.isfile(cafile):
        return ssl.create_default_context(cafile=cafile)
    return ssl.create_default_context()


class _BrokenStreamError(ConnectionError):
    """A stream stopped, and another request can read the rest."""

    def __init__(self, message: str, delay: float | None = None) -> None:
        """Create the error.

        Args:
            message: Description.
            delay: Seconds that the server asks to wait, or ``None``.
        """
        super().__init__(message)
        self.delay: float | None = delay


def _origin_key(parsed: urllib.parse.ParseResult) -> tuple[str, str, int]:
    """Return canonical ``(scheme, host, port)`` origin tuple for a parsed URL.

    Args:
        parsed: Parsed HTTP/HTTPS URL.

    Returns:
        Canonical origin tuple.
    """
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    return (scheme, host, int(port))


def _request_target(parsed: urllib.parse.ParseResult) -> str:
    """Format the HTTP request path and optional query string from a parsed URL.

    Args:
        parsed: Parsed HTTP/HTTPS URL.

    Returns:
        Request target suitable for ``HTTPConnection.request``.
    """
    path = parsed.path or "/"
    if parsed.query:
        return f"{path}?{parsed.query}"
    return path


def _parse_content_range(header: str | None) -> tuple[int, int, int | None] | None:
    """Parse an HTTP ``Content-Range: bytes S-E/T`` header value.

    Args:
        header: Raw ``Content-Range`` header value.

    Returns:
        Tuple ``(start, end_inclusive, total_or_none)``, or ``None`` if absent or unparseable.
    """
    if not header:
        return None
    m = _CONTENT_RANGE_RE.match(header.strip())
    if not m:
        return None
    start = int(m.group(1))
    end_incl = int(m.group(2))
    total_raw = m.group(3)
    total = None if total_raw == "*" else int(total_raw)
    return (start, end_incl, total)


def _parse_416_total(header: str | None) -> int | None:
    """Extract total resource size from a ``416`` ``Content-Range: bytes */TOTAL`` header.

    Args:
        header: Raw ``Content-Range`` header value.

    Returns:
        Total resource byte size if present, otherwise ``None``.
    """
    if not header:
        return None
    m = _CONTENT_RANGE_TOTAL_RE.match(header.strip())
    return int(m.group(1)) if m else None


def _retry_after_delay(header: str | None, fallback: float) -> float:
    """Compute a bounded retry sleep duration from an optional ``Retry-After`` header.

    Args:
        header: Raw ``Retry-After`` header value.
        fallback: Default backoff duration in seconds.

    Returns:
        Bounded delay in seconds (capped at 1.0 s).
    """
    if not header:
        return fallback
    try:
        delay = float(header.strip())
    except ValueError:
        return fallback
    return max(0.01, min(1.0, delay))


class HttpRangeClient:
    """Thread-safe keep-alive stdlib HTTP/HTTPS Range client with redirect and retry support."""

    def __init__(self, *, timeout_s: float | None = None) -> None:
        """Initialize the connection pool.

        Args:
            timeout_s: Optional per-request socket timeout in seconds.
        """
        self.timeout_s: float = resolve_http_range_timeout_s(timeout_s)
        self._ssl_context: ssl.SSLContext | None = None
        self._pool_lock: threading.Lock = threading.Lock()
        self._pool: dict[tuple[str, str, int], list[http.client.HTTPConnection]] = {}
        self._borrowed: dict[http.client.HTTPConnection, socket.socket] = {}
        self._closed: threading.Event = threading.Event()

    def _get_ssl_context(self) -> ssl.SSLContext:
        """Lazily initialize and return the shared TLS context.

        Returns:
            Shared :class:`ssl.SSLContext`.
        """
        with self._pool_lock:
            if self._ssl_context is None:
                self._ssl_context = _build_ssl_context()
            return self._ssl_context

    def _acquire_conn(self, origin: tuple[str, str, int]) -> http.client.HTTPConnection:
        """Borrow a pooled keep-alive connection or open a new one for ``origin``.

        Args:
            origin: Tuple of ``(scheme, host, port)``.

        Returns:
            Open or newly constructed HTTP(S) connection.

        Raises:
            HttpRangeError: If the client is closed.
        """
        with self._pool_lock:
            if self._closed.is_set():
                raise HttpRangeError("HTTP Range client is closed")
            bucket = self._pool.get(origin)
            if bucket:
                conn = bucket.pop()
                conn.timeout = self.timeout_s
                return conn
        scheme, host, port = origin
        if scheme == "https":
            return http.client.HTTPSConnection(host, port, timeout=self.timeout_s, context=self._get_ssl_context())
        return http.client.HTTPConnection(host, port, timeout=self.timeout_s)

    def _track_conn(self, conn: http.client.HTTPConnection) -> None:
        """Remember the socket of a connection in use, so that :meth:`close` can wake its thread.

        Args:
            conn: Connection that sent a request.

        Raises:
            HttpRangeError: If the client is closed.
        """
        with self._pool_lock:
            if self._closed.is_set():
                raise HttpRangeError("HTTP Range client is closed")
            if conn.sock is not None:
                self._borrowed[conn] = conn.sock

    def _release_conn(self, origin: tuple[str, str, int], conn: http.client.HTTPConnection, *, reusable: bool) -> None:
        """Return a healthy connection to the pool or close it immediately.

        Args:
            origin: Tuple of ``(scheme, host, port)``.
            conn: Connection instance to release.
            reusable: Whether the connection is clean and safe to keep alive.
        """
        with self._pool_lock:
            self._borrowed.pop(conn, None)
        if not reusable:
            try:
                conn.close()
            except Exception:
                pass
            return
        with self._pool_lock:
            if self._closed.is_set():
                try:
                    conn.close()
                except Exception:
                    pass
                return
            bucket = self._pool.setdefault(origin, [])
            if len(bucket) < _MAX_RANGE_CONCURRENCY:
                bucket.append(conn)
                return
        try:
            conn.close()
        except Exception:
            pass

    def close(self) -> None:
        """Close all pooled connections, wake the threads that use a connection, and stop retries."""
        with self._pool_lock:
            self._closed.set()
            for sock in self._borrowed.values():
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            buckets = list(self._pool.values())
            self._pool.clear()
        for bucket in buckets:
            for conn in bucket:
                try:
                    conn.close()
                except Exception:
                    pass

    def _send_with_redirects(
        self,
        url: str,
        *,
        req_headers: Mapping[str, str] | None,
        range_header: str | None,
        allowed_http_hosts: Sequence[str] | None,
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse, tuple[str, str, int], str, dict[str, str]]:
        """Execute GET with redirect following, host validation, and cross-origin auth stripping.

        Returns an open response whose caller must release the connection via :meth:`_release_conn`.

        Args:
            url: Initial target HTTP/HTTPS URL.
            req_headers: Optional extra request headers.
            range_header: Optional HTTP ``Range`` header value.
            allowed_http_hosts: Optional host allowlist enforced on every hop.

        Returns:
            Tuple of ``(conn, response, origin, final_url, effective_headers)``.

        Raises:
            PermissionError: If any URL or redirect target fails validation.
            HttpRangeError: If redirects exceed ``_MAX_REDIRECTS`` or lack ``Location``.
        """
        current_url = url
        headers: dict[str, str] = {"Accept-Encoding": "identity"}
        if req_headers:
            for k, v in req_headers.items():
                if k.lower() == "accept-encoding":
                    continue
                headers[str(k)] = str(v)
        if range_header is not None:
            headers["Range"] = range_header

        for hop in range(_MAX_REDIRECTS + 1):
            parsed = validate_http_url(current_url, allowed_http_hosts=allowed_http_hosts)
            origin = _origin_key(parsed)
            conn = self._acquire_conn(origin)
            try:
                conn.request("GET", _request_target(parsed), headers=headers)
                self._track_conn(conn)
                resp = conn.getresponse()
            except Exception:
                self._release_conn(origin, conn, reusable=False)
                raise

            if resp.status in _REDIRECT_STATUSES:
                location = resp.getheader("Location")
                resp.read()
                self._release_conn(origin, conn, reusable=not resp.will_close)
                if not location:
                    raise HttpRangeError(f"HTTP {resp.status} redirect without Location header from {redact_url(current_url)}")
                if hop >= _MAX_REDIRECTS:
                    raise HttpRangeError(f"Too many HTTP redirects (>{_MAX_REDIRECTS}) from {redact_url(url)}")
                next_url = urllib.parse.urljoin(current_url, location)
                next_parsed = validate_http_url(next_url, allowed_http_hosts=allowed_http_hosts)
                if _origin_key(next_parsed) != origin:
                    headers = {k: v for k, v in headers.items() if k.lower() not in _SENSITIVE_REDIRECT_HEADERS}
                current_url = next_url
                continue
            return conn, resp, origin, current_url, headers

        raise HttpRangeError(f"Too many HTTP redirects (>{_MAX_REDIRECTS}) from {redact_url(url)}")

    def fetch_range(
        self,
        url: str,
        byte_start: int,
        byte_end: int,
        *,
        headers: Mapping[str, str] | None = None,
        allowed_http_hosts: Sequence[str] | None = None,
        allow_clamp: bool = False,
    ) -> tuple[bytes, int | None]:
        """Fetch an exact byte slice ``[byte_start, byte_end)`` using HTTP ``Range``.

        Args:
            url: Target HTTP/HTTPS URL.
            byte_start: Inclusive starting byte offset.
            byte_end: Exclusive ending byte offset.
            headers: Optional extra HTTP request headers.
            allowed_http_hosts: Optional host allowlist checked on initial URL and redirects.
            allow_clamp: Allow short responses clamped at EOF (used for header probing).

        Returns:
            Tuple of ``(payload_bytes, total_file_size_or_none)``.

        Raises:
            ValueError: If ``byte_start < 0`` or ``byte_end < byte_start``.
            PermissionError: If URL validation fails.
            HttpRangeNotSupportedError: If server responds ``200 OK`` without honoring ``Range``.
            HttpRangeError: If the server responds with an unexpected status or byte length.
        """
        start = int(byte_start)
        end = int(byte_end)
        if start < 0 or end < start:
            raise ValueError(f"Invalid HTTP byte range [{start}, {end})")
        if end == start:
            return b"", None
        expected = end - start
        range_hdr = f"bytes={start}-{end - 1}"
        last_exc: Exception | None = None

        for attempt in range(_MAX_RETRIES):
            conn: http.client.HTTPConnection | None = None
            origin: tuple[str, str, int] | None = None
            reusable = False
            try:
                conn, resp, origin, final_url, _eff_headers = self._send_with_redirects(
                    url,
                    req_headers=headers,
                    range_header=range_hdr,
                    allowed_http_hosts=allowed_http_hosts,
                )
                status = resp.status
                if status in _RETRYABLE_STATUSES and attempt + 1 < _MAX_RETRIES:
                    delay = _retry_after_delay(resp.getheader("Retry-After"), _RETRY_BACKOFF_S[attempt])
                    resp.read()
                    reusable = not resp.will_close
                    self._release_conn(origin, conn, reusable=reusable)
                    conn = None
                    self._closed.wait(delay)
                    continue

                if status == 416 and allow_clamp and start == 0:
                    total_416 = _parse_416_total(resp.getheader("Content-Range"))
                    resp.read()
                    reusable = not resp.will_close
                    self._release_conn(origin, conn, reusable=reusable)
                    conn = None
                    if total_416 is not None and total_416 > 0 and total_416 < end:
                        return self.fetch_range(
                            final_url,
                            0,
                            total_416,
                            headers=headers,
                            allowed_http_hosts=allowed_http_hosts,
                            allow_clamp=True,
                        )
                    raise HttpRangeError(f"HTTP 416 Range Not Satisfiable for {redact_url(final_url)}")

                if status == 206:
                    cr_raw = resp.getheader("Content-Range")
                    cr = _parse_content_range(cr_raw)
                    total_size: int | None = None
                    if cr is not None:
                        cr_start, cr_end_incl, total_size = cr
                        if cr_start != start or cr_end_incl < cr_start:
                            raise HttpRangeError(
                                f"Invalid Content-Range {cr_raw!r} for requested bytes={start}-{end - 1} "
                                f"from {redact_url(final_url)}"
                            )
                    data = resp.read()
                    reusable = not resp.will_close
                    if allow_clamp:
                        if len(data) == 0 or len(data) > expected:
                            raise HttpRangeError(
                                f"Unexpected clamped range length {len(data)} (expected 1..{expected}) "
                                f"from {redact_url(final_url)}"
                            )
                    elif len(data) != expected:
                        raise HttpRangeError(
                            f"HTTP Range length mismatch for {redact_url(final_url)}: "
                            f"got {len(data)} bytes, expected {expected}"
                        )
                    return data, total_size

                if status == 200:
                    cl_raw = resp.getheader("Content-Length")
                    cl_val = int(cl_raw) if cl_raw is not None and cl_raw.strip().isdigit() else None
                    can_accept = (
                        start == 0
                        and cl_val is not None
                        and (cl_val == expected or (allow_clamp and 0 < cl_val <= expected))
                    )
                    if can_accept:
                        data = resp.read()
                        reusable = not resp.will_close
                        if len(data) != cl_val:
                            raise HttpRangeError(
                                f"Truncated HTTP 200 body from {redact_url(final_url)}: "
                                f"got {len(data)} bytes, expected {cl_val}"
                            )
                        return data, cl_val
                    # Close immediately without reading a multi-GB full body.
                    raise HttpRangeNotSupportedError(
                        f"Server did not honor HTTP Range request (status 200) for {redact_url(final_url)}"
                    )

                resp.read()
                raise HttpRangeError(f"HTTP {status} for Range {range_hdr} from {redact_url(final_url)}")
            except (PermissionError, HttpRangeNotSupportedError, ValueError):
                raise
            except (OSError, http.client.HTTPException) as exc:
                last_exc = exc
                if attempt + 1 >= _MAX_RETRIES:
                    raise HttpRangeError(
                        f"HTTP Range request failed for {redact_url(url)} after {_MAX_RETRIES} attempts: {exc}"
                    ) from exc
                self._closed.wait(_RETRY_BACKOFF_S[attempt])
            finally:
                if conn is not None and origin is not None:
                    self._release_conn(origin, conn, reusable=reusable)

        raise HttpRangeError(f"HTTP Range request failed for {redact_url(url)}: {last_exc}")

    def fetch_range_into(
        self,
        url: str,
        byte_start: int,
        byte_end: int,
        sink_fn: Callable[[bytes], None],
        *,
        headers: Mapping[str, str] | None = None,
        allowed_http_hosts: Sequence[str] | None = None,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> int:
        """Stream byte range ``[byte_start, byte_end)`` in bounded chunks into ``sink_fn``.

        Args:
            url: Target HTTP/HTTPS URL.
            byte_start: Inclusive starting byte offset.
            byte_end: Exclusive ending byte offset.
            sink_fn: Callback invoked sequentially with non-empty byte chunks.
            headers: Optional extra HTTP request headers.
            allowed_http_hosts: Optional host allowlist checked on initial URL and redirects.
            chunk_size: Maximum bytes read per callback invocation.

        Returns:
            Total bytes streamed to ``sink_fn``.

        Raises:
            ValueError: If ``byte_start < 0`` or ``byte_end < byte_start``.
            PermissionError: If URL validation fails.
            HttpRangeNotSupportedError: If server responds ``200 OK`` without honoring ``Range``.
            HttpRangeError: If the streamed byte count mismatches or the request fails.
        """
        start = int(byte_start)
        end = int(byte_end)
        if start < 0 or end < start:
            raise ValueError(f"Invalid HTTP byte range [{start}, {end})")
        if end == start:
            return 0
        step = max(64 * 1024, int(chunk_size))
        received = attempt = 0
        while start + received < end:
            before = received
            with closing(
                self._read_chunks(url, start + received, end, step, headers=headers, allowed_http_hosts=allowed_http_hosts)
            ) as chunks:
                while True:
                    try:
                        chunk = next(chunks, None)
                    except PermissionError:
                        raise
                    except (OSError, http.client.HTTPException) as exc:
                        broken: Exception = exc
                        break
                    if chunk is None:
                        return received
                    # An error of the receiver must stop the stream: a second request would give it the same bytes again.
                    sink_fn(chunk)
                    received += len(chunk)
            # A long load can break several times, so only failures without new data count together.
            attempt = 0 if received - before >= step else attempt
            if attempt >= len(_STREAM_BACKOFF_S):
                raise HttpRangeError(
                    f"HTTP Range stream failed for {redact_url(url)} after {received} of {end - start} bytes "
                    f"and {attempt + 1} attempts: {broken}"
                ) from broken
            logger.warning(
                "The HTTP stream from %s stopped after %d of %d bytes (%s); it continues there",
                redact_url(url), received, end - start, broken,
            )  # fmt: skip
            self._closed.wait(getattr(broken, "delay", None) or _STREAM_BACKOFF_S[attempt])
            attempt += 1
        return received

    def _read_chunks(
        self,
        url: str,
        start: int,
        end: int,
        step: int,
        *,
        headers: Mapping[str, str] | None,
        allowed_http_hosts: Sequence[str] | None,
    ) -> Generator[bytes]:
        """Read a byte range with one request.

        Args:
            url: Target HTTP/HTTPS URL.
            start: First byte.
            end: Byte after the last one.
            step: Maximum number of bytes of a chunk.
            headers: Optional extra HTTP request headers.
            allowed_http_hosts: Optional host allowlist checked on initial URL and redirects.

        Yields:
            Chunks in their order.

        Raises:
            HttpRangeNotSupportedError: If the server ignores the range.
            HttpRangeError: If the server gives another status or another range.
            _BrokenStreamError: If the server is busy, or if it ends the stream too early.
        """
        expected = end - start
        range_hdr = f"bytes={start}-{end - 1}"
        conn, resp, origin, final_url, _eff_headers = self._send_with_redirects(
            url,
            req_headers=headers,
            range_header=range_hdr,
            allowed_http_hosts=allowed_http_hosts,
        )
        reusable = False
        try:
            status = resp.status
            if status == 206:
                cr_raw = resp.getheader("Content-Range")
                cr = _parse_content_range(cr_raw)
                if cr is not None and (cr[0] != start or cr[1] < cr[0]):
                    raise HttpRangeError(
                        f"Invalid Content-Range {cr_raw!r} for requested bytes={start}-{end - 1} "
                        f"from {redact_url(final_url)}"
                    )
            elif status == 200:
                cl_raw = resp.getheader("Content-Length")
                cl_val = int(cl_raw) if cl_raw is not None and cl_raw.strip().isdigit() else None
                if not (start == 0 and cl_val == expected):
                    raise HttpRangeNotSupportedError(
                        f"Server did not honor HTTP Range request (status 200) for {redact_url(final_url)}"
                    )
            elif status in _RETRYABLE_STATUSES:
                raise _BrokenStreamError(f"HTTP {status}", _retry_after_delay(resp.getheader("Retry-After"), 0.0))
            else:
                raise HttpRangeError(f"HTTP {status} for Range {range_hdr} from {redact_url(final_url)}")
            received = 0
            while received < expected:
                chunk = resp.read(min(step, expected - received))
                if not chunk:
                    raise _BrokenStreamError(f"stream length mismatch: got {received} bytes, expected {expected}")
                received += len(chunk)
                reusable = received == expected and not resp.will_close
                yield chunk
        finally:
            self._release_conn(origin, conn, reusable=reusable)

    def fetch_json(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        allowed_http_hosts: Sequence[str] | None = None,
        max_bytes: int = 64 * 1024 * 1024,
    ) -> Any:
        """Fetch and parse a JSON document over HTTP/HTTPS GET.

        Args:
            url: Target HTTP/HTTPS JSON URL.
            headers: Optional extra HTTP request headers.
            allowed_http_hosts: Optional host allowlist checked on initial URL and redirects.
            max_bytes: Maximum accepted response size in bytes.

        Returns:
            Parsed JSON value.

        Raises:
            PermissionError: If URL validation fails.
            HttpRangeError: If the HTTP status is not 200, body exceeds ``max_bytes``, or JSON is invalid.
        """
        conn: http.client.HTTPConnection | None = None
        origin: tuple[str, str, int] | None = None
        reusable = False
        try:
            conn, resp, origin, final_url, _eff_headers = self._send_with_redirects(
                url,
                req_headers=headers,
                range_header=None,
                allowed_http_hosts=allowed_http_hosts,
            )
            if resp.status != 200:
                raise HttpRangeError(f"HTTP {resp.status} fetching JSON from {redact_url(final_url)}")
            cl_raw = resp.getheader("Content-Length")
            if cl_raw is not None and cl_raw.strip().isdigit() and int(cl_raw) > max_bytes:
                raise HttpRangeError(
                    f"JSON response exceeds limit ({cl_raw} > {max_bytes} bytes) from {redact_url(final_url)}"
                )
            raw = resp.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise HttpRangeError(f"JSON response exceeds limit ({max_bytes} bytes) from {redact_url(final_url)}")
            reusable = not resp.will_close
        finally:
            if conn is not None and origin is not None:
                self._release_conn(origin, conn, reusable=reusable)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HttpRangeError(f"Malformed JSON from {redact_url(url)}: {exc}") from exc


def resolve_http_index_urls(
    index_url: str,
    *,
    client: HttpRangeClient,
    headers: Mapping[str, str] | None = None,
    allowed_http_hosts: Sequence[str] | None = None,
) -> list[str]:
    """Fetch a remote ``safetensors.index.json`` and return validated same-origin shard URLs.

    Args:
        index_url: HTTP/HTTPS URL of the safetensors index JSON file.
        client: Active :class:`HttpRangeClient` instance.
        headers: Optional extra HTTP request headers.
        allowed_http_hosts: Optional host allowlist enforced on all URLs.

    Returns:
        Sorted list of validated shard URLs belonging to the same origin.

    Raises:
        ValueError: If ``weight_map`` is missing or any shard entry attempts traversal or origin escape.
    """
    base_parsed = validate_http_url(index_url, allowed_http_hosts=allowed_http_hosts)
    base_origin = _origin_key(base_parsed)
    raw = client.fetch_json(index_url, headers=headers, allowed_http_hosts=allowed_http_hosts)
    weight_map = raw.get("weight_map") if isinstance(raw, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Invalid remote safetensors index (missing weight_map): {redact_url(index_url)}")
    names = sorted({str(v) for v in weight_map.values()})
    urls: list[str] = []
    for name in names:
        if not name or name.startswith("/") or "\\" in name or "://" in name:
            raise ValueError(f"Remote safetensors index contains invalid shard path: {name!r}")
        parts = name.split("/")
        if any(seg in {"", ".", ".."} for seg in parts):
            raise ValueError(f"Remote safetensors index shard path escapes index directory: {name!r}")
        quoted = "/".join(urllib.parse.quote(seg, safe="-_.~") for seg in parts)
        shard_url = urllib.parse.urljoin(index_url, quoted)
        shard_parsed = validate_http_url(shard_url, allowed_http_hosts=allowed_http_hosts)
        if _origin_key(shard_parsed) != base_origin:
            raise ValueError(f"Remote safetensors index shard path escapes index origin: {name!r}")
        urls.append(shard_url)
    return urls


def _split_s3_uri(s3_uri: str) -> tuple[str, str]:
    """Parse ``s3://bucket/key`` into ``(bucket, key)``.

    Args:
        s3_uri: S3 URI string.

    Returns:
        Tuple of ``(bucket, key)`` with leading slash stripped from ``key``.

    Raises:
        ValueError: If the URI is not a valid ``s3://bucket/...`` address.
    """
    parsed = urllib.parse.urlparse(s3_uri.strip())
    if parsed.scheme.lower() != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {s3_uri!r}")
    return parsed.netloc, parsed.path.lstrip("/")


def _presign_s3_object(s3_client: Any, bucket: str, key: str, expires_in: int) -> str:
    """Generate a presigned HTTPS GET URL for one S3 object.

    Args:
        s3_client: ``boto3`` S3 client instance.
        bucket: S3 bucket name.
        key: S3 object key.
        expires_in: Expiration time in seconds.

    Returns:
        Presigned HTTPS URL string.
    """
    return str(
        s3_client.generate_presigned_url(
            "get_object",
            Params={"Bucket": bucket, "Key": key},
            ExpiresIn=expires_in,
        )
    )


def resolve_s3_safetensors_urls(
    s3_uri: str,
    *,
    subfolder: str = "",
    variant: str | None = None,
    expires_in: int | None = None,
) -> list[tuple[str, str]]:
    """Resolve an ``s3://`` shard, index JSON, or prefix directory to presigned HTTPS URLs.

    ``boto3`` is imported lazily so environments that do not use ``s3://`` URIs require
    no extra dependencies.

    Args:
        s3_uri: ``s3://bucket/key`` pointing to a ``.safetensors`` file, index JSON, or prefix.
        subfolder: Optional relative subfolder appended to prefix URIs.
        variant: Optional HuggingFace weight variant suffix.
        expires_in: Optional presigned URL lifetime in seconds.

    Returns:
        Ordered list of ``(display_s3_uri, presigned_https_url)`` tuples.

    Raises:
        RuntimeError: If ``boto3`` is not installed.
        ValueError: If the URI or index JSON is invalid.
        FileNotFoundError: If no matching ``.safetensors`` keys are found under the prefix.
    """
    try:
        boto3: Any = importlib.import_module("boto3")
    except ImportError as exc:
        raise RuntimeError(
            "Loading checkpoints from s3:// URIs requires optional dependency 'boto3' "
            "(install with: pip install boto3)"
        ) from exc

    ttl = resolve_s3_presign_expires_s(expires_in)
    bucket, key = _split_s3_uri(s3_uri)
    s3_client = boto3.client("s3")

    if key.lower().endswith(".safetensors"):
        return [(f"s3://{bucket}/{key}", _presign_s3_object(s3_client, bucket, key, ttl))]

    if key.lower().endswith(".json"):
        obj = s3_client.get_object(Bucket=bucket, Key=key)
        raw = json.loads(obj["Body"].read().decode("utf-8"))
        weight_map = raw.get("weight_map") if isinstance(raw, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid S3 safetensors index (missing weight_map): {s3_uri}")
        parent = key.rsplit("/", 1)[0] + "/" if "/" in key else ""
        out: list[tuple[str, str]] = []
        for name in sorted({str(v) for v in weight_map.values()}):
            if not name or name.startswith("/") or ".." in name.split("/") or "\\" in name:
                raise ValueError(f"S3 safetensors index contains invalid shard path: {name!r}")
            full_key = f"{parent}{name}"
            out.append((f"s3://{bucket}/{full_key}", _presign_s3_object(s3_client, bucket, full_key, ttl)))
        return out

    prefix = key.rstrip("/")
    if subfolder:
        sub = subfolder.strip("/")
        prefix = f"{prefix}/{sub}" if prefix else sub
    list_prefix = f"{prefix}/" if prefix else ""

    keys: list[str] = []
    token: str | None = None
    while True:
        params: dict[str, Any] = {"Bucket": bucket, "Prefix": list_prefix}
        if token is not None:
            params["ContinuationToken"] = token
        resp = s3_client.list_objects_v2(**params)
        for item in resp.get("Contents", []):
            obj_key = str(item.get("Key", ""))
            if not obj_key:
                continue
            rel = obj_key[len(list_prefix) :]
            if "/" not in rel:
                keys.append(obj_key)
        if not resp.get("IsTruncated"):
            break
        token = str(resp.get("NextContinuationToken", "")) or None
        if token is None:
            break

    key_set = set(keys)
    if variant:
        for idx_name in (
            f"{list_prefix}model.safetensors.index.{variant}.json",
            f"{list_prefix}model.{variant}.safetensors.index.json",
        ):
            if idx_name in key_set:
                return resolve_s3_safetensors_urls(f"s3://{bucket}/{idx_name}", expires_in=ttl)
        for direct_name in (
            f"{list_prefix}model.{variant}.safetensors",
            f"{list_prefix}model-{variant}.safetensors",
        ):
            if direct_name in key_set:
                return [(f"s3://{bucket}/{direct_name}", _presign_s3_object(s3_client, bucket, direct_name, ttl))]
        matched = sorted(
            k for k in keys if k.endswith(".safetensors") and (f".{variant}." in k or k.endswith(f".{variant}.safetensors"))
        )
        if not matched:
            raise FileNotFoundError(f"No .safetensors files matching variant {variant!r} under s3://{bucket}/{list_prefix}")
        return [(f"s3://{bucket}/{k}", _presign_s3_object(s3_client, bucket, k, ttl)) for k in matched]

    default_idx = f"{list_prefix}model.safetensors.index.json"
    if default_idx in key_set:
        return resolve_s3_safetensors_urls(f"s3://{bucket}/{default_idx}", expires_in=ttl)
    default_direct = f"{list_prefix}model.safetensors"
    if default_direct in key_set:
        return [(f"s3://{bucket}/{default_direct}", _presign_s3_object(s3_client, bucket, default_direct, ttl))]
    matched = sorted(k for k in keys if k.endswith(".safetensors"))
    if not matched:
        raise FileNotFoundError(f"No .safetensors files found under s3://{bucket}/{list_prefix}")
    return [(f"s3://{bucket}/{k}", _presign_s3_object(s3_client, bucket, k, ttl)) for k in matched]


__all__ = [
    "CoalescedRangeSpan",
    "DEFAULT_HTTP_INITIAL_HEADER_PROBE_BYTES",
    "DEFAULT_HTTP_RANGE_CONCURRENCY",
    "DEFAULT_HTTP_RANGE_MAX_SPAN_BYTES",
    "DEFAULT_HTTP_RANGE_MERGE_GAP_BYTES",
    "DEFAULT_HTTP_RANGE_TIMEOUT_S",
    "DEFAULT_S3_PRESIGN_EXPIRES_S",
    "HttpRangeClient",
    "HttpRangeError",
    "HttpRangeNotSupportedError",
    "RangeRequest",
    "coalesce_byte_ranges",
    "is_http_url",
    "is_s3_url",
    "parse_allowed_http_hosts",
    "redact_url",
    "resolve_http_index_urls",
    "resolve_http_range_concurrency",
    "resolve_http_range_max_span_bytes",
    "resolve_http_range_merge_gap_bytes",
    "resolve_http_range_timeout_s",
    "resolve_s3_presign_expires_s",
    "resolve_s3_safetensors_urls",
    "validate_http_url",
]
