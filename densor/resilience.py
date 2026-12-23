"""Shared transport resilience, wake detection, rejoin beacons, and SSH tunnel supervision."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import random
import signal
import socket
import struct
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import typer

from .enums import NodeEventKind, WorkerStatus
from .logging_utils import configure_logging, get_logger

logger = get_logger(__name__)

DEFAULT_CONNECT_TIMEOUT_S: float = 3.0
DEFAULT_PROBE_TIMEOUT_S: float = 2.0
DEFAULT_REJOIN_MULTICAST_GROUP: str = "239.255.77.24"
DEFAULT_REJOIN_PORT: int = 7709
_MIN_TIMEOUT_S: float = 0.05


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    """Parse a float environment variable with clamping and fallback.

    Args:
        name: Environment variable name.
        default: Default value when unset or invalid.
        minimum: Lower clamp bound.

    Returns:
        Clamped float value.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return max(minimum, float(default))
    try:
        return max(minimum, float(raw))
    except ValueError:
        return max(minimum, float(default))


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    """Parse an integer environment variable with clamping and fallback.

    Args:
        name: Environment variable name.
        default: Default value when unset or invalid.
        minimum: Lower clamp bound.

    Returns:
        Clamped integer value.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return max(minimum, int(default))
    try:
        return max(minimum, int(raw))
    except ValueError:
        return max(minimum, int(default))


def _env_bool(name: str, default: bool) -> bool:
    """Parse a boolean environment variable.

    Args:
        name: Environment variable name.
        default: Default boolean when unset or unrecognized.

    Returns:
        Parsed boolean value.
    """
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def resolve_connect_timeout_s(explicit: float | None = None) -> float:
    """Resolve the bounded TCP connect timeout in seconds.

    Args:
        explicit: Optional explicit timeout override in seconds.

    Returns:
        Connect timeout in seconds (clamped to at least ``0.05``).
    """
    if explicit is not None:
        return max(_MIN_TIMEOUT_S, float(explicit))
    return _env_float("DENSOR_CONNECT_TIMEOUT_S", DEFAULT_CONNECT_TIMEOUT_S, minimum=_MIN_TIMEOUT_S)


def resolve_probe_timeout_s(explicit: float | None = None) -> float:
    """Resolve the bounded liveness/INFO probe timeout in seconds.

    Args:
        explicit: Optional explicit timeout override in seconds.

    Returns:
        Probe timeout in seconds (clamped to at least ``0.05``).
    """
    if explicit is not None:
        return max(_MIN_TIMEOUT_S, float(explicit))
    return _env_float("DENSOR_PROBE_TIMEOUT_S", DEFAULT_PROBE_TIMEOUT_S, minimum=_MIN_TIMEOUT_S)


@dataclass(frozen=True)
class BackoffPolicy:
    """Exponential reconnect backoff policy with bounded symmetric jitter."""

    initial_s: float = 0.5
    max_s: float = 30.0
    factor: float = 2.0
    jitter: float = 0.2

    def __post_init__(self) -> None:
        """Validate and normalize backoff parameters."""
        init = max(0.01, float(self.initial_s))
        cap = max(init, float(self.max_s))
        fac = max(1.0, float(self.factor))
        jit = min(0.9, max(0.0, float(self.jitter)))
        object.__setattr__(self, "initial_s", init)
        object.__setattr__(self, "max_s", cap)
        object.__setattr__(self, "factor", fac)
        object.__setattr__(self, "jitter", jit)

    @classmethod
    def from_env(
        cls,
        *,
        initial_s: float | None = None,
        max_s: float | None = None,
        factor: float | None = None,
        jitter: float | None = None,
    ) -> BackoffPolicy:
        """Build a :class:`BackoffPolicy` from explicit overrides or environment variables.

        Args:
            initial_s: Optional initial delay override (env ``DENSOR_RECONNECT_INITIAL_S``).
            max_s: Optional max delay override (env ``DENSOR_RECONNECT_MAX_S``).
            factor: Optional multiplier override (env ``DENSOR_RECONNECT_FACTOR``).
            jitter: Optional jitter fraction override (env ``DENSOR_RECONNECT_JITTER``).

        Returns:
            Normalized :class:`BackoffPolicy` instance.
        """
        resolved_init = (
            max(0.01, float(initial_s))
            if initial_s is not None
            else _env_float("DENSOR_RECONNECT_INITIAL_S", 0.5, minimum=0.01)
        )
        resolved_max = (
            max(resolved_init, float(max_s))
            if max_s is not None
            else max(resolved_init, _env_float("DENSOR_RECONNECT_MAX_S", 30.0, minimum=0.01))
        )
        resolved_factor = (
            max(1.0, float(factor))
            if factor is not None
            else _env_float("DENSOR_RECONNECT_FACTOR", 2.0, minimum=1.0)
        )
        resolved_jitter = (
            min(0.9, max(0.0, float(jitter)))
            if jitter is not None
            else min(0.9, _env_float("DENSOR_RECONNECT_JITTER", 0.2, minimum=0.0))
        )
        return cls(
            initial_s=resolved_init,
            max_s=resolved_max,
            factor=resolved_factor,
            jitter=resolved_jitter,
        )

    def compute_delay(self, attempt: int, rng: random.Random | None = None) -> float:
        """Compute the delay in seconds before the next reconnect attempt.

        Args:
            attempt: 1-based reconnect attempt number (values ``<= 0`` are treated as ``1``).
            rng: Optional random number generator for deterministic tests.

        Returns:
            Delay duration in seconds with optional jitter applied.
        """
        try:
            base = min(self.max_s, self.initial_s * float(self.factor) ** max(0, int(attempt) - 1))
        except OverflowError:
            # A client that failed very often leaves the range of a float.
            base = self.max_s
        if self.jitter <= 0.0:
            return base
        generator = rng if rng is not None else random
        scale = generator.uniform(1.0 - self.jitter, 1.0 + self.jitter)
        return max(0.001, base * scale)


@dataclass(frozen=True)
class KeepaliveConfig:
    """OS-level TCP keepalive settings for detecting half-open peer links."""

    enabled: bool = True
    idle_s: int = 10
    interval_s: int = 3
    count: int = 3

    @classmethod
    def from_env(
        cls,
        *,
        enabled: bool | None = None,
        idle_s: int | None = None,
        interval_s: int | None = None,
        count: int | None = None,
    ) -> KeepaliveConfig:
        """Build a :class:`KeepaliveConfig` from overrides or environment variables.

        Args:
            enabled: Optional enable override (env ``DENSOR_KEEPALIVE``).
            idle_s: Optional idle seconds override (env ``DENSOR_KEEPALIVE_IDLE_S``).
            interval_s: Optional probe interval seconds override (env ``DENSOR_KEEPALIVE_INTVL_S``).
            count: Optional failed probe count override (env ``DENSOR_KEEPALIVE_CNT``).

        Returns:
            Normalized :class:`KeepaliveConfig` instance.
        """
        return cls(
            enabled=_env_bool("DENSOR_KEEPALIVE", True) if enabled is None else bool(enabled),
            idle_s=max(1, int(idle_s)) if idle_s is not None else _env_int("DENSOR_KEEPALIVE_IDLE_S", 10, minimum=1),
            interval_s=(
                max(1, int(interval_s))
                if interval_s is not None
                else _env_int("DENSOR_KEEPALIVE_INTVL_S", 3, minimum=1)
            ),
            count=max(1, int(count)) if count is not None else _env_int("DENSOR_KEEPALIVE_CNT", 3, minimum=1),
        )


def enable_tcp_keepalive(sock: socket.socket, config: KeepaliveConfig | None = None) -> bool:
    """Enable OS-level TCP keepalive probes on ``sock``.

    Args:
        sock: Connected or accepted TCP socket.
        config: Optional :class:`KeepaliveConfig` (defaults to ``KeepaliveConfig.from_env()``).

    Returns:
        ``True`` if ``SO_KEEPALIVE`` was enabled successfully, ``False`` if disabled or unsupported.
    """
    cfg = config if config is not None else KeepaliveConfig.from_env()
    if not cfg.enabled:
        return False
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    except OSError:
        return False

    idle_opt = getattr(socket, "TCP_KEEPIDLE", None)
    if idle_opt is None:
        # macOS exposes TCP_KEEPALIVE as the idle time option (0x10).
        idle_opt = getattr(socket, "TCP_KEEPALIVE", None)
    if idle_opt is not None:
        try:
            sock.setsockopt(socket.IPPROTO_TCP, idle_opt, int(cfg.idle_s))
        except OSError:
            pass

    intvl_opt = getattr(socket, "TCP_KEEPINTVL", None)
    if intvl_opt is not None:
        try:
            sock.setsockopt(socket.IPPROTO_TCP, intvl_opt, int(cfg.interval_s))
        except OSError:
            pass

    cnt_opt = getattr(socket, "TCP_KEEPCNT", None)
    if cnt_opt is not None:
        try:
            sock.setsockopt(socket.IPPROTO_TCP, cnt_opt, int(cfg.count))
        except OSError:
            pass

    user_timeout_opt = getattr(socket, "TCP_USER_TIMEOUT", None)
    if user_timeout_opt is not None:
        timeout_ms = (int(cfg.idle_s) + int(cfg.interval_s) * int(cfg.count)) * 1000
        try:
            sock.setsockopt(socket.IPPROTO_TCP, user_timeout_opt, timeout_ms)
        except OSError:
            pass
    return True


@dataclass(frozen=True)
class NodeTransitionEvent:
    """Structured event recorded when a worker changes connectivity state."""

    seq: int
    timestamp: float
    worker_name: str
    endpoint: str
    kind: NodeEventKind
    previous_status: WorkerStatus
    status: WorkerStatus
    reason: str = ""
    attempt: int = 0
    next_retry_in_s: float | None = None
    worker_instance_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this transition event into a JSON-compatible dictionary.

        Returns:
            Dictionary matching the dashboard ``NodeEvent`` schema.
        """
        return {
            "seq": int(self.seq),
            "timestamp": float(self.timestamp),
            "worker_name": self.worker_name,
            "endpoint": self.endpoint,
            "kind": self.kind,
            "previous_status": self.previous_status,
            "status": self.status,
            "reason": self.reason,
            "attempt": int(self.attempt),
            "next_retry_in_s": self.next_retry_in_s,
            "worker_instance_id": self.worker_instance_id,
        }


def probe_local_ip(target_host: str = "1.1.1.1", target_port: int = 53) -> str | None:
    """Determine the primary local outbound IPv4 address without sending packets.

    Args:
        target_host: Remote IP used for OS route lookup.
        target_port: Dummy UDP destination port.

    Returns:
        Local IPv4 address string, or ``None`` if no route is available.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect((target_host, target_port))
        return str(sock.getsockname()[0])
    except OSError:
        return None
    finally:
        try:
            sock.close()
        except OSError:
            pass


class SleepWakeWatcher:
    """Detects laptop sleep/wake wall-clock jumps and local IP roaming events."""

    def __init__(
        self,
        on_wake: Callable[[str], None],
        *,
        poll_interval_s: float = 1.0,
        wake_threshold_s: float = 5.0,
        check_ip_change: bool = True,
        wall_clock: Callable[[], float] | None = None,
        mono_clock: Callable[[], float] | None = None,
        ip_probe: Callable[[], str | None] | None = None,
    ) -> None:
        """Initialize the wake detector without starting its background thread.

        Args:
            on_wake: Callback invoked with a short reason string (e.g. ``"sleep_wake"``).
            poll_interval_s: Polling interval in seconds.
            wake_threshold_s: Minimum unexpected wall-clock jump in seconds treated as sleep/wake.
            check_ip_change: Emit ``"ip_changed"`` when the primary outbound IP changes.
            wall_clock: Optional injectable wall-clock function returning Unix seconds.
            mono_clock: Optional injectable monotonic clock function returning seconds.
            ip_probe: Optional injectable local IP probe returning an IP string or ``None``.
        """
        self._on_wake: Callable[[str], None] = on_wake
        self.poll_interval_s: float = max(0.01, float(poll_interval_s))
        self.wake_threshold_s: float = max(0.05, float(wake_threshold_s))
        self.check_ip_change: bool = bool(check_ip_change)
        self._wall_clock: Callable[[], float] = wall_clock if wall_clock is not None else time.time
        self._mono_clock: Callable[[], float] = mono_clock if mono_clock is not None else time.monotonic
        self._ip_probe: Callable[[], str | None] = ip_probe if ip_probe is not None else probe_local_ip
        self._last_wall: float = float(self._wall_clock())
        self._last_mono: float = float(self._mono_clock())
        self._last_ip: str | None = self._ip_probe() if self.check_ip_change else None
        self._stop_event: threading.Event = threading.Event()
        self._thread: threading.Thread | None = None
        self.wake_events: int = 0
        self.last_reason: str | None = None

    def check_once(self) -> str | None:
        """Perform a single clock-jump and route-IP check.

        Returns:
            Detected wake reason string, or ``None`` if no transition occurred.
        """
        now_wall = float(self._wall_clock())
        now_mono = float(self._mono_clock())
        wall_delta = now_wall - self._last_wall
        mono_delta = now_mono - self._last_mono
        self._last_wall = now_wall
        self._last_mono = now_mono

        reason: str | None = None
        drift = wall_delta - mono_delta
        if drift >= self.wake_threshold_s or wall_delta >= (self.poll_interval_s + self.wake_threshold_s):
            reason = "sleep_wake"

        if self.check_ip_change:
            cur_ip = self._ip_probe()
            if self._last_ip is not None and cur_ip is not None and cur_ip != self._last_ip:
                reason = "ip_changed" if reason is None else f"{reason}+ip_changed"
            if cur_ip is not None:
                self._last_ip = cur_ip

        if reason is not None:
            self.trigger_wake(reason)
        return reason

    def trigger_wake(self, reason: str = "manual_wake") -> None:
        """Immediately record and dispatch a wake event to ``on_wake``.

        Args:
            reason: Human-readable reason describing the wake trigger.
        """
        self.wake_events += 1
        self.last_reason = reason
        try:
            self._on_wake(reason)
        except Exception as exc:
            logger.warning("SleepWakeWatcher callback failed (%s): %s", reason, exc)

    def start(self) -> None:
        """Start the background wake-watcher daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._last_wall = float(self._wall_clock())
        self._last_mono = float(self._mono_clock())
        if self.check_ip_change:
            self._last_ip = self._ip_probe()
        self._thread = threading.Thread(target=self._loop, name="densor-wake-watcher", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 1.0) -> None:
        """Stop the background watcher thread cleanly.

        Args:
            timeout_s: Maximum seconds to wait for thread shutdown.
        """
        self._stop_event.set()
        thr = self._thread
        if thr is not None and thr.is_alive() and threading.current_thread() is not thr:
            thr.join(timeout=timeout_s)
        self._thread = None

    def _loop(self) -> None:
        """Background polling loop checking sleep/wake and IP changes."""
        while not self._stop_event.wait(timeout=self.poll_interval_s):
            self.check_once()


def discover_tailscale_peers(timeout_s: float = 1.0) -> list[str]:
    """Return IPv4 addresses of peers visible in ``tailscale status --json``.

    Args:
        timeout_s: Subprocess timeout in seconds.

    Returns:
        Sorted list of unique IPv4 peer addresses, or ``[]`` if unavailable.
    """
    try:
        raw = subprocess.check_output(
            ["tailscale", "status", "--json"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=max(0.1, float(timeout_s)),
        )
        data = json.loads(raw)
    except Exception:
        return []
    peers = data.get("Peer")
    if not isinstance(peers, dict):
        return []
    found: set[str] = set()
    for peer in peers.values():
        if not isinstance(peer, dict):
            continue
        ips = peer.get("TailscaleIPs")
        if not isinstance(ips, list):
            continue
        for raw_ip in ips:
            try:
                addr = ipaddress.ip_address(str(raw_ip))
            except ValueError:
                continue
            if addr.version == 4:
                found.add(str(addr))
    return sorted(found)


def _canonical_beacon_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize beacon fields excluding ``sig`` into canonical UTF-8 JSON bytes.

    Args:
        payload: Beacon dictionary to sign or verify.

    Returns:
        Canonical JSON bytes used for HMAC-SHA256 authentication.
    """
    filtered = {k: v for k, v in payload.items() if k != "sig"}
    return json.dumps(filtered, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_rejoin_beacon(
    payload: dict[str, Any],
    auth_token: str | None = None,
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """Timestamp and optionally HMAC-SHA256 sign a UDP rejoin beacon.

    Args:
        payload: Base beacon fields.
        auth_token: Optional shared secret; when non-empty, appends ``sig``.
        now: Optional Unix timestamp override for deterministic tests.

    Returns:
        New signed beacon dictionary.
    """
    out = dict(payload)
    out["ts"] = float(time.time() if now is None else now)
    token = auth_token.strip() if auth_token is not None else ""
    if token:
        digest = hmac.new(token.encode("utf-8"), _canonical_beacon_bytes(out), hashlib.sha256).hexdigest()
        out["sig"] = digest
    else:
        out.pop("sig", None)
    return out


def verify_rejoin_beacon(
    payload: dict[str, Any],
    auth_token: str | None = None,
    *,
    max_age_s: float = 30.0,
    now: float | None = None,
) -> bool:
    """Verify freshness and optional HMAC-SHA256 signature of a rejoin beacon.

    Args:
        payload: Decoded JSON beacon dictionary.
        auth_token: Expected shared secret, or ``None`` for unsigned hint mode.
        max_age_s: Maximum allowed clock skew/age in seconds.
        now: Optional Unix timestamp override for deterministic tests.

    Returns:
        ``True`` if the beacon passes freshness and signature checks.
    """
    if not isinstance(payload, dict):
        return False
    ts = payload.get("ts")
    if isinstance(ts, bool) or not isinstance(ts, (int, float)):
        return False
    ref_now = float(time.time() if now is None else now)
    if abs(ref_now - float(ts)) > max(0.5, float(max_age_s)):
        return False
    token = auth_token.strip() if auth_token is not None else ""
    if not token:
        return True
    sig = payload.get("sig")
    if not isinstance(sig, str) or not sig:
        return False
    expected = hmac.new(token.encode("utf-8"), _canonical_beacon_bytes(payload), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected)


def parse_rejoin_targets(
    spec: str | None,
    *,
    default_port: int = DEFAULT_REJOIN_PORT,
) -> tuple[list[tuple[str, int]], bool]:
    """Parse a comma-separated ``--rejoin-targets`` specification.

    Args:
        spec: Comma-separated list of ``host[:port]`` entries or ``"auto"``.
        default_port: UDP port used when an entry omits ``:port``.

    Returns:
        Tuple of ``(explicit_targets, include_tailscale_auto)``.
    """
    if spec is None or not spec.strip():
        return [], False
    targets: list[tuple[str, int]] = []
    include_auto = False
    for raw_item in spec.split(","):
        item = raw_item.strip()
        if not item:
            continue
        if item.lower() == "auto":
            include_auto = True
            continue
        if ":" in item and not item.startswith("["):
            host, port_str = item.rsplit(":", 1)
            try:
                port = int(port_str)
            except ValueError:
                port = default_port
                host = item
        else:
            host = item.strip("[]")
            port = default_port
        cleaned_host = host.strip()
        if cleaned_host:
            targets.append((cleaned_host, max(1, int(port))))
    return targets, include_auto


class RejoinAnnouncer:
    """Broadcasts UDP multicast and/or unicast worker rejoin beacons."""

    def __init__(
        self,
        worker_name: str,
        worker_port: int,
        *,
        instance_id: str | None = None,
        worker_host: str | None = None,
        targets: Sequence[tuple[str, int]] | None = None,
        multicast: bool = False,
        multicast_group: str = DEFAULT_REJOIN_MULTICAST_GROUP,
        port: int = DEFAULT_REJOIN_PORT,
        auth_token: str | None = None,
        include_tailscale_peers: bool = False,
    ) -> None:
        """Initialize a UDP rejoin beacon announcer.

        Args:
            worker_name: Logical worker name advertised in beacons.
            worker_port: Worker TCP port advertised in beacons.
            instance_id: Optional worker process instance identifier.
            worker_host: Optional reachable host override.
            targets: Optional explicit unicast ``(host, port)`` targets.
            multicast: Enable LAN multicast announcement when ``True``.
            multicast_group: IPv4 multicast group address.
            port: Destination UDP port for multicast and Tailscale peer announcements.
            auth_token: Optional shared secret used to HMAC-sign beacons.
            include_tailscale_peers: Discover Tailscale peers via ``tailscale status --json``.
        """
        self.worker_name: str = worker_name
        self.worker_port: int = int(worker_port)
        self.instance_id: str | None = instance_id
        self.worker_host: str | None = worker_host
        self.targets: list[tuple[str, int]] = list(targets or [])
        self.multicast: bool = bool(multicast)
        self.multicast_group: str = multicast_group
        self.port: int = int(port)
        self.auth_token: str | None = auth_token.strip() if auth_token and auth_token.strip() else None
        self.include_tailscale_peers: bool = bool(include_tailscale_peers)
        self.sent_count: int = 0

    def announce(self, *, reason: str = "wake", wake_count: int = 0) -> int:
        """Send a single signed or unsigned rejoin beacon to all configured targets.

        Args:
            reason: Short trigger label (for example ``"startup"`` or ``"sleep_wake"``).
            wake_count: Cumulative worker wake count.

        Returns:
            Number of UDP datagrams sent successfully.
        """
        payload: dict[str, Any] = {
            "cmd": "REJOIN",
            "worker_name": self.worker_name,
            "port": self.worker_port,
            "reason": reason,
            "wake_count": int(wake_count),
        }
        if self.instance_id:
            payload["instance_id"] = self.instance_id
        if self.worker_host:
            payload["host"] = self.worker_host
        signed = sign_rejoin_beacon(payload, self.auth_token)
        wire = json.dumps(signed, separators=(",", ":")).encode("utf-8")

        destinations: list[tuple[str, int]] = list(self.targets)
        if self.include_tailscale_peers:
            for ip in discover_tailscale_peers():
                pair = (ip, self.port)
                if pair not in destinations:
                    destinations.append(pair)
        if self.multicast:
            mcast_dest = (self.multicast_group, self.port)
            if mcast_dest not in destinations:
                destinations.append(mcast_dest)

        if not destinations:
            return 0

        sent = 0
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        try:
            if self.multicast:
                try:
                    sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, struct.pack("b", 2))
                except OSError:
                    pass
            for dest in destinations:
                try:
                    sock.sendto(wire, dest)
                    sent += 1
                except OSError as exc:
                    logger.debug("Failed to send rejoin beacon to %s:%d: %s", dest[0], dest[1], exc)
        finally:
            try:
                sock.close()
            except OSError:
                pass
        self.sent_count += sent
        return sent


class RejoinListener:
    """Listens for UDP rejoin beacons and invokes a callback for valid messages."""

    def __init__(
        self,
        on_beacon: Callable[[dict[str, Any], tuple[str, int]], None],
        *,
        bind_host: str = "0.0.0.0",
        port: int = DEFAULT_REJOIN_PORT,
        multicast_group: str | None = None,
        auth_token: str | None = None,
        max_age_s: float = 30.0,
    ) -> None:
        """Initialize a UDP rejoin listener without binding until :meth:`start`.

        Args:
            on_beacon: Callback invoked with ``(decoded_beacon, sender_addr)``.
            bind_host: Local IPv4 interface to bind.
            port: UDP port to bind (``0`` selects an ephemeral port).
            multicast_group: Optional IPv4 multicast group to join.
            auth_token: Optional shared secret required to accept beacons.
            max_age_s: Maximum allowed beacon age/skew in seconds.
        """
        self._on_beacon: Callable[[dict[str, Any], tuple[str, int]], None] = on_beacon
        self.bind_host: str = bind_host
        self.requested_port: int = int(port)
        self.port: int = int(port)
        self.multicast_group: str | None = multicast_group
        self.auth_token: str | None = auth_token.strip() if auth_token and auth_token.strip() else None
        self.max_age_s: float = float(max_age_s)
        self._sock: socket.socket | None = None
        self._stop_event: threading.Event = threading.Event()
        self._thread: threading.Thread | None = None
        self.received_count: int = 0
        self.rejected_count: int = 0

    def start(self) -> int:
        """Bind the UDP socket and start the background listener thread.

        Returns:
            Actual bound UDP port number.
        """
        if self._sock is not None:
            return self.port
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.bind_host, self.requested_port))
        sock.settimeout(0.2)
        if self.multicast_group:
            try:
                mreq = struct.pack(
                    "4s4s",
                    socket.inet_aton(self.multicast_group),
                    socket.inet_aton("0.0.0.0"),
                )
                sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
            except OSError as exc:
                logger.debug("Unable to join multicast group %s: %s", self.multicast_group, exc)
        self._sock = sock
        self.port = int(sock.getsockname()[1])
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name=f"densor-rejoin-{self.port}", daemon=True)
        self._thread.start()
        return self.port

    def close(self, timeout_s: float = 1.0) -> None:
        """Stop the listener thread and close the bound UDP socket.

        Args:
            timeout_s: Maximum seconds to wait for thread shutdown.
        """
        self._stop_event.set()
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        thr = self._thread
        if thr is not None and thr.is_alive() and threading.current_thread() is not thr:
            thr.join(timeout=timeout_s)
        self._thread = None

    def _loop(self) -> None:
        """Receive UDP beacons, verify them, and dispatch valid hints."""
        while not self._stop_event.is_set():
            sock = self._sock
            if sock is None:
                break
            try:
                raw, addr = sock.recvfrom(4096)
            except TimeoutError:
                continue
            except OSError:
                break
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self.rejected_count += 1
                continue
            if not verify_rejoin_beacon(data, self.auth_token, max_age_s=self.max_age_s):
                self.rejected_count += 1
                continue
            self.received_count += 1
            try:
                self._on_beacon(data, (str(addr[0]), int(addr[1])))
            except Exception as exc:
                logger.warning("RejoinListener callback failed: %s", exc)


class SshTunnelSupervisor:
    """Supervises an auto-reconnecting SSH port-forward tunnel with sleep/wake recovery."""

    def __init__(
        self,
        remote: str,
        *,
        reverse_forwards: Sequence[str] = (),
        local_forwards: Sequence[str] = (),
        backoff: BackoffPolicy | None = None,
        stable_uptime_s: float = 30.0,
        server_alive_interval_s: int = 5,
        server_alive_count_max: int = 3,
        connect_timeout_s: int = 5,
        wake_watcher: SleepWakeWatcher | None = None,
        announcer: RejoinAnnouncer | None = None,
        popen_fn: Callable[..., Any] | None = None,
        mono_clock: Callable[[], float] | None = None,
        ssh_bin: str = "ssh",
        extra_ssh_options: Sequence[str] = (),
    ) -> None:
        """Initialize the SSH tunnel supervisor.

        Args:
            remote: SSH destination (for example ``user@gpu-host``).
            reverse_forwards: Reverse forward specs (``RPORT:LHOST:LPORT``).
            local_forwards: Local forward specs (``LPORT:RHOST:RPORT``).
            backoff: Optional :class:`BackoffPolicy` (defaults to env policy).
            stable_uptime_s: Uptime threshold after which backoff resets to attempt 0.
            server_alive_interval_s: SSH ``ServerAliveInterval`` value in seconds.
            server_alive_count_max: SSH ``ServerAliveCountMax`` value.
            connect_timeout_s: SSH ``ConnectTimeout`` value in seconds.
            wake_watcher: Optional external :class:`SleepWakeWatcher` instance.
            announcer: Optional :class:`RejoinAnnouncer` notified after wake/tunnel restore.
            popen_fn: Optional injectable ``subprocess.Popen`` callable for tests.
            mono_clock: Optional injectable monotonic clock function.
            ssh_bin: SSH executable name or path.
            extra_ssh_options: Optional additional ``-o KEY=VAL`` options.
        """
        self.remote: str = remote
        self.reverse_forwards: list[str] = list(reverse_forwards)
        self.local_forwards: list[str] = list(local_forwards)
        self.backoff: BackoffPolicy = backoff if backoff is not None else BackoffPolicy.from_env()
        self.stable_uptime_s: float = max(0.0, float(stable_uptime_s))
        self.server_alive_interval_s: int = max(1, int(server_alive_interval_s))
        self.server_alive_count_max: int = max(1, int(server_alive_count_max))
        self.connect_timeout_s: int = max(1, int(connect_timeout_s))
        self.wake_watcher: SleepWakeWatcher | None = wake_watcher
        self.announcer: RejoinAnnouncer | None = announcer
        self._popen_fn: Callable[..., Any] = popen_fn if popen_fn is not None else subprocess.Popen
        self._mono_clock: Callable[[], float] = mono_clock if mono_clock is not None else time.monotonic
        self.ssh_bin: str = ssh_bin
        self.extra_ssh_options: list[str] = list(extra_ssh_options)
        self._lock: threading.Lock = threading.Lock()
        self._stop_event: threading.Event = threading.Event()
        self._wake_event: threading.Event = threading.Event()
        self._proc: Any = None
        self.restart_count: int = 0
        self.wake_restart_count: int = 0
        self._attempt: int = 0
        self._last_wake_reason: str | None = None

    def build_command(self) -> list[str]:
        """Build the supervised ``ssh`` command-line argument list.

        Returns:
            Command list suitable for ``subprocess.Popen``.
        """
        cmd: list[str] = [
            self.ssh_bin,
            "-N",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            f"ServerAliveInterval={self.server_alive_interval_s}",
            "-o",
            f"ServerAliveCountMax={self.server_alive_count_max}",
            "-o",
            f"ConnectTimeout={self.connect_timeout_s}",
            "-o",
            "TCPKeepAlive=yes",
            "-o",
            "BatchMode=yes",
        ]
        for opt in self.extra_ssh_options:
            cmd.extend(["-o", opt])
        for spec in self.reverse_forwards:
            cmd.extend(["-R", spec])
        for spec in self.local_forwards:
            cmd.extend(["-L", spec])
        cmd.append(self.remote)
        return cmd

    def _terminate_proc(self, proc: Any) -> None:
        """Terminate a running SSH child process cleanly.

        Args:
            proc: Process handle returned by ``popen_fn``.
        """
        if proc is None:
            return
        try:
            if proc.poll() is not None:
                return
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except Exception:
                if hasattr(proc, "kill"):
                    proc.kill()
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
        except OSError:
            pass

    def handle_wake(self, reason: str = "sleep_wake") -> None:
        """Kill any stale SSH process, reset backoff, and trigger immediate respawn.

        Args:
            reason: Human-readable wake trigger label.
        """
        with self._lock:
            self._last_wake_reason = reason
            self._attempt = 0
            self.wake_restart_count += 1
            proc = self._proc
        logger.info("SSH tunnel wake trigger (%s); recycling tunnel to %s", reason, self.remote)
        self._terminate_proc(proc)
        self._wake_event.set()

    def stop(self) -> None:
        """Stop supervising and terminate any active SSH child process."""
        self._stop_event.set()
        self._wake_event.set()
        with self._lock:
            proc = self._proc
            self._proc = None
        self._terminate_proc(proc)

    def run_forever(self, *, max_restarts: int | None = None, poll_interval_s: float = 0.2) -> int:
        """Run the supervision loop until :meth:`stop` is called or ``max_restarts`` is reached.

        Args:
            max_restarts: Optional upper bound on respawn cycles (useful for deterministic tests).
            poll_interval_s: Interval in seconds between child ``poll()`` checks.

        Returns:
            Exit code ``0`` on graceful shutdown.
        """
        cmd = self.build_command()
        logger.info("Starting supervised SSH tunnel: %s", " ".join(cmd))
        runs = 0
        try:
            while not self._stop_event.is_set():
                if max_restarts is not None and runs >= max_restarts:
                    break
                runs += 1
                self._wake_event.clear()
                started_mono = float(self._mono_clock())
                try:
                    proc = self._popen_fn(cmd)
                except OSError as exc:
                    logger.warning("Failed to spawn SSH tunnel to %s: %s", self.remote, exc)
                    proc = None

                with self._lock:
                    self._proc = proc
                    if runs > 1:
                        self.restart_count += 1

                if proc is not None and self.announcer is not None:
                    reason = self._last_wake_reason or ("startup" if runs == 1 else "reconnect")
                    self._last_wake_reason = None
                    self.announcer.announce(reason=reason, wake_count=self.wake_restart_count)

                if proc is not None:
                    while not self._stop_event.is_set():
                        if self._wake_event.is_set():
                            self._terminate_proc(proc)
                            break
                        if proc.poll() is not None:
                            break
                        self._wake_event.wait(timeout=max(0.01, float(poll_interval_s)))

                with self._lock:
                    if self._proc is proc:
                        self._proc = None

                if self._stop_event.is_set():
                    break
                if max_restarts is not None and runs >= max_restarts:
                    break

                if self._wake_event.is_set():
                    self._wake_event.clear()
                    self._attempt = 0
                    continue

                uptime = float(self._mono_clock()) - started_mono
                if uptime >= self.stable_uptime_s:
                    self._attempt = 0
                self._attempt += 1
                delay = self.backoff.compute_delay(self._attempt)
                rc = proc.returncode if proc is not None and hasattr(proc, "returncode") else None
                logger.warning(
                    "SSH tunnel to %s exited (rc=%s, uptime=%.1fs); retrying in %.2fs (attempt %d)",
                    self.remote,
                    rc,
                    uptime,
                    delay,
                    self._attempt,
                )
                self._wake_event.wait(timeout=delay)
        finally:
            self.stop()
        return 0


def tunnel_command(
    remote: Annotated[str, typer.Option("--remote", help="SSH destination (for example user@gpu-host).")],
    reverse: Annotated[
        list[str] | None,
        typer.Option("--reverse", "-R", help="Reverse forward spec RPORT:LHOST:LPORT (repeatable)."),
    ] = None,
    local: Annotated[
        list[str] | None,
        typer.Option("--local", "-L", help="Local forward spec LPORT:RHOST:RPORT (repeatable)."),
    ] = None,
    rejoin_host: Annotated[
        str | None,
        typer.Option("--rejoin-host", help="Optional UDP rejoin beacon destination host after wake/reconnect."),
    ] = None,
    rejoin_port: Annotated[
        int,
        typer.Option("--rejoin-port", envvar="DENSOR_REJOIN_PORT", help="UDP rejoin beacon port."),
    ] = DEFAULT_REJOIN_PORT,
    worker_name: Annotated[
        str,
        typer.Option("--worker-name", help="Worker name included in optional rejoin beacons."),
    ] = "mac-mps",
    worker_port: Annotated[
        int,
        typer.Option("--worker-port", help="Worker port included in optional rejoin beacons."),
    ] = 7702,
    auth_token: Annotated[
        str | None,
        typer.Option(
            "--auth-token",
            envvar="DENSOR_AUTH_TOKEN",
            show_default=False,
            help="Optional shared secret used to HMAC-sign rejoin beacons.",
        ),
    ] = None,
    backoff_initial: Annotated[
        float,
        typer.Option("--backoff-initial", help="Initial tunnel restart backoff delay in seconds."),
    ] = 0.5,
    backoff_max: Annotated[
        float,
        typer.Option("--backoff-max", help="Maximum tunnel restart backoff delay in seconds."),
    ] = 30.0,
    wake_threshold: Annotated[
        float,
        typer.Option("--wake-threshold", help="Wall-clock jump threshold in seconds treated as sleep/wake."),
    ] = 5.0,
    pid_file: Annotated[
        Path | None,
        typer.Option("--pid-file", help="Optional path where this supervisor writes its PID."),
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
    """Supervise an SSH reverse/local tunnel with sleep/wake detection and backoff.

    Args:
        remote: SSH target host (``user@host``).
        reverse: Repeatable reverse port-forward specs.
        local: Repeatable local port-forward specs.
        rejoin_host: Optional host receiving UDP rejoin beacons after wake/restore.
        rejoin_port: UDP port for rejoin beacons.
        worker_name: Worker name sent in rejoin beacons.
        worker_port: Worker TCP port sent in rejoin beacons.
        auth_token: Optional shared secret for signing rejoin beacons.
        backoff_initial: Initial exponential backoff delay in seconds.
        backoff_max: Maximum exponential backoff delay in seconds.
        wake_threshold: Wall-clock jump threshold indicating system sleep/wake.
        pid_file: Optional file path to record the supervisor PID.
        log_level: Logging severity level name.
    """
    configure_logging(level=log_level)
    if pid_file is not None:
        pid_file.parent.mkdir(parents=True, exist_ok=True)
        pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    announcer: RejoinAnnouncer | None = None
    if rejoin_host:
        announcer = RejoinAnnouncer(
            worker_name=worker_name,
            worker_port=worker_port,
            targets=[(rejoin_host, rejoin_port)],
            port=rejoin_port,
            auth_token=auth_token,
        )

    policy = BackoffPolicy.from_env(initial_s=backoff_initial, max_s=backoff_max)
    supervisor = SshTunnelSupervisor(
        remote=remote,
        reverse_forwards=reverse or (),
        local_forwards=local or (),
        backoff=policy,
        announcer=announcer,
    )
    watcher = SleepWakeWatcher(
        on_wake=supervisor.handle_wake,
        wake_threshold_s=wake_threshold,
    )
    supervisor.wake_watcher = watcher

    def _handle_stop(signum: int, _frame: Any) -> None:
        """Stop the SSH tunnel supervisor cleanly upon termination signal.

        Args:
            signum: Received POSIX signal number.
            _frame: Interrupted stack frame (unused).
        """
        logger.info("Received signal %d; stopping SSH tunnel supervisor", signum)
        supervisor.stop()

    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)
    watcher.start()
    try:
        supervisor.run_forever()
    finally:
        watcher.stop()
        supervisor.stop()
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
        if pid_file is not None:
            try:
                if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                    pid_file.unlink()
            except OSError:
                pass


__all__ = [
    "BackoffPolicy",
    "DEFAULT_CONNECT_TIMEOUT_S",
    "DEFAULT_PROBE_TIMEOUT_S",
    "DEFAULT_REJOIN_MULTICAST_GROUP",
    "DEFAULT_REJOIN_PORT",
    "KeepaliveConfig",
    "NodeTransitionEvent",
    "RejoinAnnouncer",
    "RejoinListener",
    "SleepWakeWatcher",
    "SshTunnelSupervisor",
    "discover_tailscale_peers",
    "enable_tcp_keepalive",
    "parse_rejoin_targets",
    "probe_local_ip",
    "resolve_connect_timeout_s",
    "resolve_probe_timeout_s",
    "sign_rejoin_beacon",
    "tunnel_command",
    "verify_rejoin_beacon",
]
