"""Diagnostics engine and Typer CLI for ``densor doctor`` and ``densor.doctor()``."""

from __future__ import annotations

import importlib
import json
import math
import os
import platform
import secrets
import socket
import ssl
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import torch
import typer

from . import transport
from .cli_utils import run_typer_cli
from .client import WorkerClient, WorkerError, resolve_auth_token
from .enums import Backend, DoctorCategory, DoctorStatus, RpcCommand
from .logging_utils import configure_logging, get_logger
from .smi import parse_workers_spec
from .worker.hardware import _get_mac_chip_name

logger = get_logger(__name__)

_REQUIRED_C_SYMBOLS: tuple[str, ...] = (
    "set_callbacks",
    "clear_callbacks",
    "storage_id",
    "make_empty_unmaterialized",
    "drain_freed_storage_ids",
    "cotenant_run_backward",
)

_REQUIRED_NET_SYMBOLS: tuple[str, ...] = (
    "WirePayload",
    "payload_from_bytes",
    "send_frame_fd",
    "recv_frame_fd",
    "lz4_compress",
    "lz4_decompress",
    "cast_to_wire",
    "cast_from_wire",
    "staging_stats",
)

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

_STATUS_BADGE: dict[DoctorStatus, str] = {
    DoctorStatus.PASS: "PASS",
    DoctorStatus.WARN: "WARN",
    DoctorStatus.FAIL: "FAIL",
    DoctorStatus.SKIP: "SKIP",
}

_STATUS_ANSI: dict[DoctorStatus, str] = {
    DoctorStatus.PASS: "\033[32m",
    DoctorStatus.WARN: "\033[33m",
    DoctorStatus.FAIL: "\033[31m",
    DoctorStatus.SKIP: "\033[90m",
}
_ANSI_RESET = "\033[0m"


@dataclass(frozen=True)
class DoctorCheck:
    """Single diagnostic check outcome produced by :func:`doctor`."""

    id: str
    category: DoctorCategory
    title: str
    status: DoctorStatus
    summary: str
    duration_ms: float = 0.0
    remediation: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this check into a JSON-compatible dictionary.

        Returns:
            Dictionary containing all check fields with enum values as strings.
        """
        return {
            "id": self.id,
            "category": self.category.value,
            "title": self.title,
            "status": self.status.value,
            "summary": self.summary,
            "duration_ms": round(float(self.duration_ms), 3),
            "remediation": self.remediation,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class DoctorReport:
    """Aggregated diagnostic report returned by :func:`doctor`."""

    checks: tuple[DoctorCheck, ...]
    duration_ms: float
    platform: str
    python_version: str
    torch_version: str
    hostname: str

    @property
    def counts(self) -> dict[str, int]:
        """Count checks grouped by :class:`DoctorStatus` value.

        Returns:
            Dictionary with ``pass``, ``warn``, ``fail``, and ``skip`` counts.
        """
        totals: dict[str, int] = {status.value: 0 for status in DoctorStatus}
        for chk in self.checks:
            totals[chk.status.value] = totals.get(chk.status.value, 0) + 1
        return totals

    @property
    def status(self) -> DoctorStatus:
        """Compute the worst aggregate status across all checks.

        Returns:
            ``FAIL`` if any check failed, ``WARN`` if any warned, else ``PASS``
            (or ``SKIP`` when all checks were skipped).
        """
        statuses = {chk.status for chk in self.checks}
        if DoctorStatus.FAIL in statuses:
            return DoctorStatus.FAIL
        if DoctorStatus.WARN in statuses:
            return DoctorStatus.WARN
        if DoctorStatus.PASS in statuses:
            return DoctorStatus.PASS
        return DoctorStatus.SKIP

    @property
    def ok(self) -> bool:
        """Return ``True`` when no check failed.

        Returns:
            ``True`` if zero checks have status :attr:`DoctorStatus.FAIL`.
        """
        return all(chk.status != DoctorStatus.FAIL for chk in self.checks)

    def exit_code(self, *, strict: bool = False) -> int:
        """Return the process exit code corresponding to this report.

        Args:
            strict: When ``True``, treat warnings as failures (exit code ``1``).

        Returns:
            ``0`` on success, or ``1`` if any check failed (or warned when ``strict=True``).
        """
        if not self.ok:
            return 1
        if strict and self.status == DoctorStatus.WARN:
            return 1
        return 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full diagnostic report into a JSON-compatible dictionary.

        Returns:
            Dictionary containing summary status, counts, host metadata, and checks.
        """
        return {
            "ok": self.ok,
            "status": self.status.value,
            "counts": self.counts,
            "duration_ms": round(float(self.duration_ms), 3),
            "platform": self.platform,
            "python_version": self.python_version,
            "torch_version": self.torch_version,
            "hostname": self.hostname,
            "checks": [chk.to_dict() for chk in self.checks],
        }

    def format_text(self, *, color: bool = False) -> str:
        """Render a human-readable diagnostic summary with remediation commands.

        Args:
            color: When ``True``, wrap status badges in ANSI color escapes.

        Returns:
            Multi-line formatted report string.
        """
        lines: list[str] = [
            f"densor doctor ({self.platform}, Python {self.python_version}, PyTorch {self.torch_version})",
            "",
        ]
        for chk in self.checks:
            badge = _STATUS_BADGE[chk.status]
            if color:
                badge = f"{_STATUS_ANSI[chk.status]}{badge}{_ANSI_RESET}"
            lines.append(f"[{badge}] {chk.id} ({chk.duration_ms:.1f} ms)")
            lines.append(f"       {chk.summary}")
            if chk.remediation:
                lines.append(f"       Fix: {chk.remediation}")
        counts = self.counts
        lines.append("")
        lines.append(
            "Summary: "
            f"{counts[DoctorStatus.PASS.value]} passed, "
            f"{counts[DoctorStatus.WARN.value]} warned, "
            f"{counts[DoctorStatus.FAIL.value]} failed, "
            f"{counts[DoctorStatus.SKIP.value]} skipped "
            f"in {self.duration_ms:.1f} ms"
        )
        return "\n".join(lines)


def _repo_root() -> Path:
    """Return the repository root directory inferred from this module path.

    Returns:
        Resolved repository root :class:`Path`.
    """
    return Path(__file__).resolve().parent.parent


def _elapsed_ms(start_s: float) -> float:
    """Return elapsed milliseconds since ``start_s`` from :func:`time.perf_counter`.

    Args:
        start_s: Start timestamp captured via :func:`time.perf_counter`.

    Returns:
        Elapsed non-negative duration in milliseconds.
    """
    return max(0.0, (time.perf_counter() - start_s) * 1000.0)


def _percentile(values: Sequence[float], pct: float) -> float:
    """Compute a nearest-rank percentile for a non-empty numeric sequence.

    Args:
        values: Non-empty sequence of numeric samples.
        pct: Percentile in the range ``[0.0, 100.0]``.

    Returns:
        Interpolated percentile value.
    """
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _run_cmd(cmd: Sequence[str], *, timeout: float = 1.5, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str] | None:
    """Execute a subprocess safely with a strict timeout and text capture.

    Args:
        cmd: Command and arguments list.
        timeout: Maximum execution duration in seconds.
        env: Optional environment mapping override.

    Returns:
        Completed process result, or ``None`` if execution fails or times out.
    """
    try:
        return subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
    except Exception:
        return None


def _is_loopback_host(host: str) -> bool:
    """Return whether ``host`` resolves to a loopback address literal.

    Args:
        host: Hostname or IP address string.

    Returns:
        ``True`` if ``host`` is ``localhost``, ``127.0.0.1``, or ``::1``.
    """
    return host.strip().lower().strip("[]") in _LOOPBACK_HOSTS


def _check_pytorch() -> DoctorCheck:
    """Verify Python version, PyTorch build metadata, and PrivateUse1 registration API.

    Returns:
        :class:`DoctorCheck` describing the local Python/PyTorch environment.
    """
    t0 = time.perf_counter()
    py_ver = platform.python_version()
    torch_ver = str(getattr(torch, "__version__", "unknown"))
    has_pu1 = callable(getattr(getattr(torch, "utils", None), "rename_privateuse1_backend", None))
    cuda_build = getattr(getattr(torch, "version", None), "cuda", None)
    mps_built = bool(getattr(getattr(torch.backends, "mps", None), "is_built", lambda: False)())
    cxx11_abi: bool | None = None
    compiled_with_cxx11 = getattr(torch, "compiled_with_cxx11_abi", None)
    if callable(compiled_with_cxx11):
        try:
            cxx11_abi = bool(compiled_with_cxx11())
        except Exception:
            cxx11_abi = None

    details: dict[str, Any] = {
        "python_version": py_ver,
        "torch_version": torch_ver,
        "cuda_build": cuda_build,
        "mps_built": mps_built,
        "cxx11_abi": cxx11_abi,
        "privateuse1_api": has_pu1,
    }
    if sys.version_info < (3, 11):  # noqa: UP036 - runtime diagnostic for unsupported interpreters
        return DoctorCheck(
            id="env.pytorch",
            category=DoctorCategory.ENVIRONMENT,
            title="Python & PyTorch Environment",
            status=DoctorStatus.FAIL,
            summary=f"Python {py_ver} is below required >=3.11",
            duration_ms=_elapsed_ms(t0),
            remediation="Install Python 3.11+ and recreate .venv: uv venv --python 3.12 .venv",
            details=details,
        )
    if not has_pu1:
        return DoctorCheck(
            id="env.pytorch",
            category=DoctorCategory.ENVIRONMENT,
            title="Python & PyTorch Environment",
            status=DoctorStatus.FAIL,
            summary=f"PyTorch {torch_ver} lacks torch.utils.rename_privateuse1_backend",
            duration_ms=_elapsed_ms(t0),
            remediation="Upgrade PyTorch: uv pip install --upgrade torch",
            details=details,
        )
    accel = f"cuda={cuda_build}" if cuda_build else ("mps=built" if mps_built else "cpu-only")
    return DoctorCheck(
        id="env.pytorch",
        category=DoctorCategory.ENVIRONMENT,
        title="Python & PyTorch Environment",
        status=DoctorStatus.PASS,
        summary=f"Python {py_ver}, PyTorch {torch_ver} ({accel}), PrivateUse1 API available",
        duration_ms=_elapsed_ms(t0),
        details=details,
    )


def _check_local_gpu() -> DoctorCheck:
    """Probe the local CUDA or MPS accelerator and run a 1-element smoke allocation.

    Returns:
        :class:`DoctorCheck` summarizing local GPU health and memory.
    """
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        try:
            count = int(torch.cuda.device_count())
            name = str(torch.cuda.get_device_name(0))
            free_b, total_b = torch.cuda.mem_get_info(0)
            cap = torch.cuda.get_device_capability(0)
            probe = torch.ones(1, device=f"{Backend.CUDA.value}:0")
            torch.cuda.synchronize(0)
            del probe
            return DoctorCheck(
                id="env.gpu",
                category=DoctorCategory.ENVIRONMENT,
                title="Local GPU Accelerator",
                status=DoctorStatus.PASS,
                summary=(
                    f"CUDA ready: {name} (count={count}, sm_{cap[0]}{cap[1]}, "
                    f"{free_b / (1024**3):.1f}/{total_b / (1024**3):.1f} GiB free)"
                ),
                duration_ms=_elapsed_ms(t0),
                details={
                    "backend": Backend.CUDA.value,
                    "device_count": count,
                    "device_name": name,
                    "capability": f"{cap[0]}.{cap[1]}",
                    "free_bytes": int(free_b),
                    "total_bytes": int(total_b),
                },
            )
        except Exception as exc:
            return DoctorCheck(
                id="env.gpu",
                category=DoctorCategory.ENVIRONMENT,
                title="Local GPU Accelerator",
                status=DoctorStatus.FAIL,
                summary=f"CUDA reported available but smoke allocation failed: {exc}",
                duration_ms=_elapsed_ms(t0),
                remediation="Verify driver and CUDA runtime with: nvidia-smi",
                details={"backend": Backend.CUDA.value, "error": str(exc)},
            )

    if torch.backends.mps.is_available():
        try:
            name = _get_mac_chip_name()
            rec_bytes = int(torch.mps.recommended_max_memory())
            probe = torch.ones(1, device=Backend.MPS.value)
            torch.mps.synchronize()
            del probe
            return DoctorCheck(
                id="env.gpu",
                category=DoctorCategory.ENVIRONMENT,
                title="Local GPU Accelerator",
                status=DoctorStatus.PASS,
                summary=f"MPS ready: {name} ({rec_bytes / (1024**3):.1f} GiB recommended max)",
                duration_ms=_elapsed_ms(t0),
                details={
                    "backend": Backend.MPS.value,
                    "device_name": name,
                    "recommended_max_bytes": rec_bytes,
                },
            )
        except Exception as exc:
            return DoctorCheck(
                id="env.gpu",
                category=DoctorCategory.ENVIRONMENT,
                title="Local GPU Accelerator",
                status=DoctorStatus.FAIL,
                summary=f"MPS reported available but smoke allocation failed: {exc}",
                duration_ms=_elapsed_ms(t0),
                remediation="Check macOS Metal availability and reinstall PyTorch: uv pip install --upgrade torch",
                details={"backend": Backend.MPS.value, "error": str(exc)},
            )

    if sys.platform.startswith("linux") and os.access("/usr/bin/nvidia-smi", os.X_OK) and torch.version.cuda is None:
        return DoctorCheck(
            id="env.gpu",
            category=DoctorCategory.ENVIRONMENT,
            title="Local GPU Accelerator",
            status=DoctorStatus.WARN,
            summary="NVIDIA driver detected, but PyTorch is a CPU-only build",
            duration_ms=_elapsed_ms(t0),
            remediation="Install a CUDA PyTorch wheel matching your driver from https://pytorch.org/get-started/locally/",
            details={"backend": Backend.CPU.value, "nvidia_smi_present": True},
        )

    return DoctorCheck(
        id="env.gpu",
        category=DoctorCategory.ENVIRONMENT,
        title="Local GPU Accelerator",
        status=DoctorStatus.WARN,
        summary="No local CUDA or MPS GPU detected; local operations will use CPU mode",
        duration_ms=_elapsed_ms(t0),
        details={"backend": Backend.CPU.value},
    )


def _inspect_shared_lib_deps(so_path: Path) -> tuple[list[str], list[str]]:
    """Inspect linked dynamic libraries for a compiled extension ``.so``.

    Args:
        so_path: Path to the compiled shared library.

    Returns:
        Tuple of ``(missing_libs, mismatched_libtorch_paths)``.
    """
    torch_root = Path(torch.__file__).resolve().parent
    missing: list[str] = []
    mismatched: list[str] = []

    if sys.platform == "darwin":
        proc = _run_cmd(["otool", "-L", str(so_path)], timeout=1.0)
        if proc is None or proc.returncode != 0:
            return missing, mismatched
        lines = proc.stdout.splitlines()[1:]
    elif sys.platform.startswith("linux"):
        ldd_env: dict[str, str] | None = None
        torch_lib = torch_root / "lib"
        if torch_lib.is_dir():
            ldd_env = dict(os.environ)
            prev_ld = ldd_env.get("LD_LIBRARY_PATH", "")
            ldd_env["LD_LIBRARY_PATH"] = f"{torch_lib}:{prev_ld}" if prev_ld else str(torch_lib)
        proc = _run_cmd(["ldd", str(so_path)], timeout=1.0, env=ldd_env)
        if proc is None or proc.returncode != 0:
            return missing, mismatched
        lines = proc.stdout.splitlines()
    else:
        return missing, mismatched

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if "not found" in line.lower():
            missing.append(line)
            continue
        candidate_path = ""
        if "=>" in line:
            rhs = line.split("=>", 1)[1].strip()
            candidate_path = rhs.split(" (", 1)[0].strip()
        else:
            candidate_path = line.split(" (", 1)[0].strip()
        if not candidate_path.startswith("/"):
            continue
        base = os.path.basename(candidate_path)
        if base.startswith("libtorch"):
            resolved = Path(candidate_path).resolve()
            if torch_root not in resolved.parents and resolved != torch_root:
                mismatched.append(candidate_path)

    return missing, mismatched


def _is_extension_stale(so_path: Path, src_path: Path) -> tuple[bool, str | None]:
    """Determine whether a compiled extension appears older than its C++ source.

    Uses git dirty status and commit timestamp when inside a git checkout so
    CI cache restores do not produce false staleness warnings.

    Args:
        so_path: Path to the compiled extension ``.so`` file.
        src_path: Path to the corresponding C++ source file.

    Returns:
        Tuple of ``(is_stale, reason_string_or_none)``.
    """
    if not so_path.is_file() or not src_path.is_file():
        return False, None
    try:
        so_mtime = so_path.stat().st_mtime
        src_mtime = src_path.stat().st_mtime
    except OSError:
        return False, None
    if src_mtime <= so_mtime + 1.0:
        return False, None

    repo_root = _repo_root()
    if (repo_root / ".git").exists():
        try:
            rel_src = str(src_path.resolve().relative_to(repo_root))
        except ValueError:
            rel_src = str(src_path)
        status_proc = _run_cmd(["git", "-C", str(repo_root), "status", "--porcelain", "--", rel_src], timeout=1.0)
        if status_proc is not None and status_proc.returncode == 0:
            if status_proc.stdout.strip():
                return True, f"{rel_src} has uncommitted modifications newer than {so_path.name}"
            log_proc = _run_cmd(
                ["git", "-C", str(repo_root), "log", "-1", "--format=%ct", "--", rel_src],
                timeout=1.0,
            )
            if log_proc is not None and log_proc.returncode == 0:
                ts_raw = log_proc.stdout.strip()
                if ts_raw.isdigit():
                    commit_ts = float(int(ts_raw))
                    if commit_ts > so_mtime + 1.0:
                        return True, f"{rel_src} commit is newer than {so_path.name}"
                    return False, None

    return True, f"{src_path.name} is newer than {so_path.name}"


def _check_privateuse1_extension() -> DoctorCheck:
    """Verify ``densor._C`` symbols, PrivateUse1 registration, ABI deps, and staleness.

    Returns:
        :class:`DoctorCheck` for the compiled PrivateUse1 C++ extension.
    """
    t0 = time.perf_counter()
    rebuild_cmd = "python setup.py build_ext --inplace"
    try:
        c_mod = importlib.import_module("densor._C")
    except Exception as exc:
        return DoctorCheck(
            id="ext.privateuse1",
            category=DoctorCategory.EXTENSION,
            title="densor._C PrivateUse1 ABI",
            status=DoctorStatus.FAIL,
            summary=f"Failed to import densor._C: {exc}",
            duration_ms=_elapsed_ms(t0),
            remediation=rebuild_cmd,
            details={"error": str(exc)},
        )

    missing_syms = [sym for sym in _REQUIRED_C_SYMBOLS if not hasattr(c_mod, sym)]
    if missing_syms:
        return DoctorCheck(
            id="ext.privateuse1",
            category=DoctorCategory.EXTENSION,
            title="densor._C PrivateUse1 ABI",
            status=DoctorStatus.FAIL,
            summary=f"densor._C is missing required symbols: {', '.join(missing_syms)}",
            duration_ms=_elapsed_ms(t0),
            remediation=rebuild_cmd,
            details={"missing_symbols": missing_syms},
        )

    reg_name: str | None = None
    get_name = getattr(getattr(torch, "_C", None), "_get_privateuse1_backend_name", None)
    if callable(get_name):
        try:
            reg_name = str(get_name())
        except Exception:
            reg_name = None
    if reg_name is not None and reg_name != Backend.DENSOR.value:
        return DoctorCheck(
            id="ext.privateuse1",
            category=DoctorCategory.EXTENSION,
            title="densor._C PrivateUse1 ABI",
            status=DoctorStatus.FAIL,
            summary=f"PrivateUse1 backend registered as {reg_name!r}, expected {Backend.DENSOR.value!r}",
            duration_ms=_elapsed_ms(t0),
            remediation="Ensure no conflicting PrivateUse1 backend is imported before densor",
            details={"registered_backend": reg_name},
        )

    densor_mod = getattr(torch, Backend.DENSOR.value, None)
    if densor_mod is None or not bool(getattr(densor_mod, "is_available", lambda: False)()):
        return DoctorCheck(
            id="ext.privateuse1",
            category=DoctorCategory.EXTENSION,
            title="densor._C PrivateUse1 ABI",
            status=DoctorStatus.FAIL,
            summary="torch.densor device module is not registered or unavailable",
            duration_ms=_elapsed_ms(t0),
            remediation="Reinstall densor cleanly: uv pip install --no-deps --no-build-isolation -e .",
            details={"registered_backend": reg_name},
        )

    try:
        smoke_t = c_mod.make_empty_unmaterialized((1,), torch.float32)
        smoke_dev = smoke_t.device.type
        smoke_sid = int(c_mod.storage_id(smoke_t))
        del smoke_t
        if smoke_dev != Backend.DENSOR.value or smoke_sid <= 0:
            return DoctorCheck(
                id="ext.privateuse1",
                category=DoctorCategory.EXTENSION,
                title="densor._C PrivateUse1 ABI",
                status=DoctorStatus.FAIL,
                summary=f"Unexpected smoke tensor state (device={smoke_dev!r}, storage_id={smoke_sid})",
                duration_ms=_elapsed_ms(t0),
                remediation=rebuild_cmd,
                details={"device_type": smoke_dev, "storage_id": smoke_sid},
            )
    except Exception as exc:
        return DoctorCheck(
            id="ext.privateuse1",
            category=DoctorCategory.EXTENSION,
            title="densor._C PrivateUse1 ABI",
            status=DoctorStatus.FAIL,
            summary=f"densor._C smoke allocation failed: {exc}",
            duration_ms=_elapsed_ms(t0),
            remediation=rebuild_cmd,
            details={"error": str(exc)},
        )

    so_file = getattr(c_mod, "__file__", None)
    details: dict[str, Any] = {
        "so_path": str(so_file) if so_file else None,
        "registered_backend": reg_name or Backend.DENSOR.value,
        "storage_id_smoke": smoke_sid,
    }
    if so_file:
        so_path = Path(so_file)
        missing_libs, mismatched_libs = _inspect_shared_lib_deps(so_path)
        if missing_libs:
            details["missing_libs"] = missing_libs
            return DoctorCheck(
                id="ext.privateuse1",
                category=DoctorCategory.EXTENSION,
                title="densor._C PrivateUse1 ABI",
                status=DoctorStatus.FAIL,
                summary=f"densor._C has unresolved shared libraries: {missing_libs[0]}",
                duration_ms=_elapsed_ms(t0),
                remediation=rebuild_cmd,
                details=details,
            )
        if mismatched_libs:
            details["mismatched_libtorch"] = mismatched_libs
            return DoctorCheck(
                id="ext.privateuse1",
                category=DoctorCategory.EXTENSION,
                title="densor._C PrivateUse1 ABI",
                status=DoctorStatus.FAIL,
                summary=f"densor._C links libtorch outside active PyTorch install: {mismatched_libs[0]}",
                duration_ms=_elapsed_ms(t0),
                remediation="Rebuild against active PyTorch: uv pip install --no-build-isolation --no-deps -e .",
                details=details,
            )
        stale, reason = _is_extension_stale(so_path, _repo_root() / "csrc" / "densor_backend.cpp")
        if stale:
            details["stale_reason"] = reason
            return DoctorCheck(
                id="ext.privateuse1",
                category=DoctorCategory.EXTENSION,
                title="densor._C PrivateUse1 ABI",
                status=DoctorStatus.WARN,
                summary=f"densor._C may be stale ({reason})",
                duration_ms=_elapsed_ms(t0),
                remediation=rebuild_cmd,
                details=details,
            )

    return DoctorCheck(
        id="ext.privateuse1",
        category=DoctorCategory.EXTENSION,
        title="densor._C PrivateUse1 ABI",
        status=DoctorStatus.PASS,
        summary="densor._C loaded, PrivateUse1 registered as 'densor', ABI checks passed",
        duration_ms=_elapsed_ms(t0),
        details=details,
    )


def _check_native_transport() -> DoctorCheck:
    """Verify ``densor._net`` symbols, LZ4 round-trip integrity, and staleness.

    Returns:
        :class:`DoctorCheck` for the optional native transport extension.
    """
    t0 = time.perf_counter()
    rebuild_cmd = "python setup.py build_ext --inplace"
    if not transport.native_available():
        return DoctorCheck(
            id="ext.native_transport",
            category=DoctorCategory.EXTENSION,
            title="densor._net Native Transport",
            status=DoctorStatus.WARN,
            summary="densor._net is not built; falling back to pure-Python TCP framing",
            duration_ms=_elapsed_ms(t0),
            remediation=rebuild_cmd,
            details={"available": False},
        )

    net_mod = transport.native_module()
    missing_syms = [sym for sym in _REQUIRED_NET_SYMBOLS if not hasattr(net_mod, sym)]
    if missing_syms:
        return DoctorCheck(
            id="ext.native_transport",
            category=DoctorCategory.EXTENSION,
            title="densor._net Native Transport",
            status=DoctorStatus.FAIL,
            summary=f"densor._net is missing required symbols: {', '.join(missing_syms)}",
            duration_ms=_elapsed_ms(t0),
            remediation=rebuild_cmd,
            details={"available": True, "missing_symbols": missing_syms},
        )

    try:
        sample = b"densor-doctor-lz4" * 4
        payload = net_mod.payload_from_bytes(sample)
        compressed = net_mod.lz4_compress(payload)
        restored = net_mod.lz4_decompress(compressed, len(sample))
        if bytes(restored) != sample:
            return DoctorCheck(
                id="ext.native_transport",
                category=DoctorCategory.EXTENSION,
                title="densor._net Native Transport",
                status=DoctorStatus.FAIL,
                summary="densor._net LZ4 round-trip returned corrupted bytes",
                duration_ms=_elapsed_ms(t0),
                remediation=rebuild_cmd,
                details={"available": True},
            )
    except Exception as exc:
        return DoctorCheck(
            id="ext.native_transport",
            category=DoctorCategory.EXTENSION,
            title="densor._net Native Transport",
            status=DoctorStatus.FAIL,
            summary=f"densor._net LZ4 smoke check failed: {exc}",
            duration_ms=_elapsed_ms(t0),
            remediation=rebuild_cmd,
            details={"available": True, "error": str(exc)},
        )

    so_file = getattr(net_mod, "__file__", None)
    details: dict[str, Any] = {
        "available": True,
        "so_path": str(so_file) if so_file else None,
        "lz4_smoke": "ok",
    }
    if so_file:
        stale, reason = _is_extension_stale(Path(so_file), _repo_root() / "csrc" / "densor_net.cpp")
        if stale:
            details["stale_reason"] = reason
            return DoctorCheck(
                id="ext.native_transport",
                category=DoctorCategory.EXTENSION,
                title="densor._net Native Transport",
                status=DoctorStatus.WARN,
                summary=f"densor._net may be stale ({reason})",
                duration_ms=_elapsed_ms(t0),
                remediation=rebuild_cmd,
                details=details,
            )

    return DoctorCheck(
        id="ext.native_transport",
        category=DoctorCategory.EXTENSION,
        title="densor._net Native Transport",
        status=DoctorStatus.PASS,
        summary="densor._net loaded with staging pool and verified LZ4 codec",
        duration_ms=_elapsed_ms(t0),
        details=details,
    )


def _validate_endpoints(raw_endpoints: Sequence[dict[str, Any]], source: str) -> tuple[list[dict[str, Any]], str | None]:
    """Validate normalized worker endpoint entries.

    Args:
        raw_endpoints: Sequence of endpoint dictionaries.
        source: Human-readable discovery source label for error reporting.

    Returns:
        Tuple of ``(validated_endpoints, error_message_or_none)``.
    """
    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_endpoints):
        if not isinstance(item, dict):
            return [], f"Invalid endpoint at index {idx} in {source}: expected object"
        host = str(item.get("host", "")).strip()
        if not host:
            return [], f"Invalid endpoint at index {idx} in {source}: missing host"
        try:
            port = int(item["port"])
        except Exception:
            return [], f"Invalid endpoint at index {idx} in {source}: missing or non-integer port"
        if not (1 <= port <= 65535):
            return [], f"Invalid endpoint at index {idx} in {source}: port {port} out of range 1..65535"
        ep: dict[str, Any] = {
            "name": str(item.get("name") or f"{host}:{port}").strip(),
            "host": host,
            "port": port,
        }
        if item.get("auth_token") is not None:
            ep["auth_token"] = str(item["auth_token"])
        validated.append(ep)
    if not validated:
        return [], f"No worker endpoints configured in {source}"
    return validated, None


def _resolve_endpoints_with_source(
    workers: Sequence[dict[str, Any]] | str | None,
) -> tuple[list[dict[str, Any]], str, str | None]:
    """Resolve and validate worker endpoints along with their discovery source.

    Args:
        workers: Optional explicit worker list or CLI spec string.

    Returns:
        Tuple of ``(endpoints, source_label, error_message_or_none)``.
    """
    if workers is not None:
        if isinstance(workers, str):
            try:
                parsed = parse_workers_spec(workers)
            except Exception as exc:
                return [], "--workers", f"Failed to parse --workers spec: {exc}"
            eps, err = _validate_endpoints(parsed, "--workers")
            return eps, "--workers", err
        eps, err = _validate_endpoints(workers, "workers argument")
        return eps, "workers argument", err

    env_val = os.environ.get("DENSOR_WORKERS", "").strip()
    if env_val:
        try:
            parsed = parse_workers_spec(env_val)
        except Exception as exc:
            return [], "DENSOR_WORKERS", f"Failed to parse DENSOR_WORKERS: {exc}"
        eps, err = _validate_endpoints(parsed, "DENSOR_WORKERS")
        return eps, "DENSOR_WORKERS", err

    cfg_path = Path(os.environ.get("DENSOR_CLUSTER_FILE", str(Path.home() / ".densor" / "cluster.json"))).expanduser()
    if cfg_path.exists():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return [], str(cfg_path), f"Failed to parse cluster config {cfg_path}: {exc}"
        raw_workers = raw.get("workers") if isinstance(raw, dict) else raw
        if not isinstance(raw_workers, list):
            return [], str(cfg_path), f"Cluster config {cfg_path} must contain a JSON array or 'workers' list"
        eps, err = _validate_endpoints(raw_workers, str(cfg_path))
        return eps, str(cfg_path), err

    return [{"name": "local-worker", "host": "127.0.0.1", "port": 7701}], "default (127.0.0.1:7701)", None


def _parse_openssl_date(raw: str) -> datetime | None:
    """Parse an OpenSSL ``notBefore`` / ``notAfter`` timestamp into UTC ``datetime``.

    Args:
        raw: Date string returned by ``openssl x509 -dates``.

    Returns:
        Timezone-aware UTC :class:`datetime`, or ``None`` if parsing fails.
    """
    cleaned = " ".join(raw.strip().split())
    for fmt in ("%b %d %H:%M:%S %Y %Z", "%b %d %H:%M:%S %Y"):
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    return None


def _inspect_x509_cert(cert_path: Path) -> dict[str, Any] | None:
    """Extract subject, issuer, and validity timestamps from a PEM X.509 certificate.

    Args:
        cert_path: Filesystem path to a PEM-encoded certificate.

    Returns:
        Metadata dictionary containing ``subject``, ``issuer``, ``not_before``, and
        ``not_after``, or ``None`` if the file cannot be parsed.
    """
    proc = _run_cmd(["openssl", "x509", "-in", str(cert_path), "-noout", "-dates", "-subject", "-issuer"], timeout=1.5)
    if proc is not None and proc.returncode == 0:
        info: dict[str, Any] = {"subject": "", "issuer": "", "not_before": None, "not_after": None}
        for line in proc.stdout.splitlines():
            if line.startswith("notBefore="):
                info["not_before"] = _parse_openssl_date(line.split("=", 1)[1])
            elif line.startswith("notAfter="):
                info["not_after"] = _parse_openssl_date(line.split("=", 1)[1])
            elif line.startswith("subject="):
                info["subject"] = line.split("=", 1)[1].strip()
            elif line.startswith("issuer="):
                info["issuer"] = line.split("=", 1)[1].strip()
        if info["not_after"] is not None:
            return info

    # Fallback using CPython's internal decoder when openssl CLI is unavailable.
    decode = getattr(getattr(ssl, "_ssl", None), "_test_decode_cert", None)
    if callable(decode):
        try:
            parsed = decode(str(cert_path))
            if isinstance(parsed, dict):
                return {
                    "subject": str(parsed.get("subject", "")),
                    "issuer": str(parsed.get("issuer", "")),
                    "not_before": _parse_openssl_date(str(parsed.get("notBefore", ""))),
                    "not_after": _parse_openssl_date(str(parsed.get("notAfter", ""))),
                }
        except Exception:
            return None
    return None


def _check_mtls_and_auth(
    certs_dir: str | Path | None,
    endpoints: Sequence[dict[str, Any]],
    auth_token: str | None,
    worker_infos: Sequence[dict[str, Any]],
) -> DoctorCheck:
    """Validate optional mTLS certificates and RPC authentication posture.

    Never records or returns any ``auth_token`` secret value.

    Args:
        certs_dir: Optional explicit mTLS certificate directory override.
        endpoints: Resolved cluster worker endpoints.
        auth_token: Optional global RPC authentication token override.
        worker_infos: Collected ``INFO`` payloads from reachable workers.

    Returns:
        :class:`DoctorCheck` summarizing mTLS cert validity and RPC auth posture.
    """
    t0 = time.perf_counter()
    env_certs_dir = os.environ.get("DENSOR_CERTS_DIR", "").strip()
    env_tls_cert = os.environ.get("DENSOR_TLS_CERT", "").strip()
    env_tls_key = os.environ.get("DENSOR_TLS_KEY", "").strip()
    env_tls_ca = os.environ.get("DENSOR_TLS_CA", "").strip()

    explicit_cert_requested = bool(certs_dir is not None or env_certs_dir or env_tls_cert)
    resolved_dir = Path(certs_dir if certs_dir is not None else (env_certs_dir or Path.home() / ".densor" / "certs")).expanduser()

    cert_paths: list[Path] = []
    ca_path: Path | None = Path(env_tls_ca).expanduser() if env_tls_ca else None
    key_paths: list[Path] = []

    if env_tls_cert:
        cert_candidate = Path(env_tls_cert).expanduser()
        if not cert_candidate.is_file():
            return DoctorCheck(
                id="cluster.auth_mtls",
                category=DoctorCategory.CLUSTER,
                title="mTLS Certificates & RPC Auth",
                status=DoctorStatus.FAIL,
                summary=f"DENSOR_TLS_CERT does not exist: {cert_candidate}",
                duration_ms=_elapsed_ms(t0),
                remediation="Set DENSOR_TLS_CERT to a valid PEM certificate file or unset it",
                details={"cert_path": str(cert_candidate)},
            )
        cert_paths.append(cert_candidate)
        if env_tls_key:
            key_paths.append(Path(env_tls_key).expanduser())
    elif resolved_dir.is_dir():
        for entry in sorted(resolved_dir.iterdir()):
            if not entry.is_file():
                continue
            low = entry.name.lower()
            if low in ("ca.crt", "ca.pem"):
                if ca_path is None:
                    ca_path = entry
            elif low.endswith((".crt", ".pem")):
                if "key" in low:
                    key_paths.append(entry)
                else:
                    cert_paths.append(entry)
            elif low.endswith(".key"):
                key_paths.append(entry)
    elif explicit_cert_requested:
        return DoctorCheck(
            id="cluster.auth_mtls",
            category=DoctorCategory.CLUSTER,
            title="mTLS Certificates & RPC Auth",
            status=DoctorStatus.FAIL,
            summary=f"Configured mTLS certs directory does not exist: {resolved_dir}",
            duration_ms=_elapsed_ms(t0),
            remediation=f"Create {resolved_dir} with cluster CA/cert/key files or unset DENSOR_CERTS_DIR",
            details={"certs_dir": str(resolved_dir)},
        )

    if explicit_cert_requested and not cert_paths:
        return DoctorCheck(
            id="cluster.auth_mtls",
            category=DoctorCategory.CLUSTER,
            title="mTLS Certificates & RPC Auth",
            status=DoctorStatus.FAIL,
            summary=f"No .crt/.pem certificate files found in {resolved_dir}",
            duration_ms=_elapsed_ms(t0),
            remediation=f"Populate {resolved_dir} with client/node certificates and private keys",
            details={"certs_dir": str(resolved_dir)},
        )

    if cert_paths:
        now = datetime.now(UTC)
        issues_fail: list[str] = []
        issues_warn: list[str] = []
        remediation_hint: str | None = None
        min_days_left: float | None = None
        ca_verified = False

        for cpath in cert_paths:
            info = _inspect_x509_cert(cpath)
            if info is None or info.get("not_after") is None:
                issues_fail.append(f"unparseable certificate {cpath.name}")
                remediation_hint = remediation_hint or f"Regenerate invalid certificate: {cpath}"
                continue
            not_before: datetime | None = info.get("not_before")
            not_after: datetime = info["not_after"]
            if not_before is not None and not_before > now:
                issues_fail.append(f"{cpath.name} is not valid yet ({not_before.isoformat()})")
                remediation_hint = remediation_hint or f"Check system clock or regenerate {cpath.name}"
            days_left = (not_after - now).total_seconds() / 86400.0
            if min_days_left is None or days_left < min_days_left:
                min_days_left = days_left
            if days_left <= 0:
                issues_fail.append(f"{cpath.name} expired on {not_after.date().isoformat()}")
                remediation_hint = remediation_hint or f"Renew expired certificate: {cpath}"
            elif days_left <= 14:
                issues_warn.append(f"{cpath.name} expires in {days_left:.1f} days")
                remediation_hint = remediation_hint or f"Renew expiring certificate: {cpath}"
            if ca_path is not None and ca_path.is_file():
                ver = _run_cmd(["openssl", "verify", "-CAfile", str(ca_path), str(cpath)], timeout=1.5)
                if ver is not None:
                    if ver.returncode == 0:
                        ca_verified = True
                    else:
                        issues_fail.append(f"{cpath.name} failed CA verification against {ca_path.name}")
                        remediation_hint = remediation_hint or f"Re-issue {cpath.name} signed by {ca_path}"

        if not key_paths:
            issues_fail.append(f"no private key found alongside {cert_paths[0].name}")
            remediation_hint = remediation_hint or f"Place the matching private key in {resolved_dir}"
        elif os.name == "posix":
            for kpath in key_paths:
                if not kpath.is_file():
                    issues_fail.append(f"private key does not exist: {kpath}")
                    remediation_hint = remediation_hint or f"Restore missing key file: {kpath}"
                    continue
                mode = kpath.stat().st_mode & 0o777
                if (mode & 0o077) != 0:
                    issues_warn.append(f"key {kpath.name} has overly broad permissions ({oct(mode)})")
                    remediation_hint = remediation_hint or f"chmod 600 {kpath}"

        details: dict[str, Any] = {
            "certs_dir": str(resolved_dir),
            "cert_count": len(cert_paths),
            "key_count": len(key_paths),
            "ca_present": bool(ca_path is not None and ca_path.is_file()),
            "ca_verified": ca_verified,
            "min_days_remaining": round(min_days_left, 1) if min_days_left is not None else None,
        }
        if issues_fail:
            return DoctorCheck(
                id="cluster.auth_mtls",
                category=DoctorCategory.CLUSTER,
                title="mTLS Certificates & RPC Auth",
                status=DoctorStatus.FAIL,
                summary="; ".join(issues_fail),
                duration_ms=_elapsed_ms(t0),
                remediation=remediation_hint,
                details=details,
            )
        if issues_warn:
            return DoctorCheck(
                id="cluster.auth_mtls",
                category=DoctorCategory.CLUSTER,
                title="mTLS Certificates & RPC Auth",
                status=DoctorStatus.WARN,
                summary="; ".join(issues_warn),
                duration_ms=_elapsed_ms(t0),
                remediation=remediation_hint,
                details=details,
            )
        days_msg = f"{min_days_left:.0f} days left" if min_days_left is not None else "valid"
        ca_msg = ", CA verified" if ca_verified else ""
        return DoctorCheck(
            id="cluster.auth_mtls",
            category=DoctorCategory.CLUSTER,
            title="mTLS Certificates & RPC Auth",
            status=DoctorStatus.PASS,
            summary=f"{len(cert_paths)} mTLS cert(s) valid ({days_msg}{ca_msg}), key permissions restricted",
            duration_ms=_elapsed_ms(t0),
            details=details,
        )

    global_tok = resolve_auth_token(auth_token)
    any_non_loopback = any(not _is_loopback_host(str(ep["host"])) for ep in endpoints)
    all_have_token = all(bool(resolve_auth_token(ep.get("auth_token") or global_tok)) for ep in endpoints)
    worker_auth_count = sum(1 for info in worker_infos if bool(info.get("auth_enabled", False)))

    if any_non_loopback and not all_have_token:
        return DoctorCheck(
            id="cluster.auth_mtls",
            category=DoctorCategory.CLUSTER,
            title="mTLS Certificates & RPC Auth",
            status=DoctorStatus.WARN,
            summary="No mTLS certs in ~/.densor/certs and no DENSOR_AUTH_TOKEN configured for non-loopback workers",
            duration_ms=_elapsed_ms(t0),
            remediation="Set DENSOR_AUTH_TOKEN (matching worker --auth-token) or configure ~/.densor/certs",
            details={
                "certs_present": False,
                "non_loopback": True,
                "auth_token_configured": bool(global_tok),
                "workers_with_auth": worker_auth_count,
            },
        )

    note = "RPC auth token configured" if global_tok else "loopback/no mTLS certs configured"
    return DoctorCheck(
        id="cluster.auth_mtls",
        category=DoctorCategory.CLUSTER,
        title="mTLS Certificates & RPC Auth",
        status=DoctorStatus.SKIP,
        summary=f"No mTLS certs found ({note}; {worker_auth_count}/{len(worker_infos)} reachable worker(s) enforce auth)",
        duration_ms=_elapsed_ms(t0),
        details={
            "certs_present": False,
            "non_loopback": any_non_loopback,
            "auth_token_configured": bool(global_tok),
            "workers_with_auth": worker_auth_count,
        },
    )


def _classify_worker_error(name: str, host: str, port: int, exc: BaseException) -> tuple[str, str]:
    """Map a worker connection or RPC failure to a clear message and remediation.

    Args:
        name: Worker logical name.
        host: Worker host address.
        port: Worker TCP port.
        exc: Raised exception instance.

    Returns:
        Tuple of ``(concise_summary, remediation_command)``.
    """
    if isinstance(exc, socket.gaierror):
        return (
            f"DNS resolution failed for {host}:{port} ({exc})",
            f"Check hostname or Tailscale/DNS configuration for {host}",
        )
    if isinstance(exc, (TimeoutError, socket.timeout)) or "timed out" in str(exc).lower():
        return (
            f"TCP connection timed out to {host}:{port} (possible broken tunnel or firewall)",
            f"Check tunnel/firewall with: nc -zv {host} {port}",
        )
    if isinstance(exc, ConnectionRefusedError) or "connection refused" in str(exc).lower():
        return (
            f"Connection refused at {host}:{port} (worker or tunnel not listening)",
            f"Start worker: python -m densor.worker --name {name} --port {port} (or scripts/start_cluster.sh)",
        )
    msg = str(exc)
    low = msg.lower()
    if isinstance(exc, WorkerError) and ("auth" in low or "token" in low):
        return (
            f"Worker authentication failed at {host}:{port}",
            "Set matching DENSOR_AUTH_TOKEN on client and worker (or pass --auth-token)",
        )
    return (
        f"Failed to probe worker {name} ({host}:{port}): {msg}",
        f"Verify connectivity with: nc -zv {host} {port}",
    )


def _probe_worker(
    ep: dict[str, Any],
    *,
    timeout: float,
    ping_samples: int,
    probe_bytes: int,
    dma_bytes: int,
    auth_token: str | None,
    skip_bandwidth: bool,
) -> tuple[DoctorCheck, DoctorCheck | None, dict[str, Any] | None]:
    """Probe a single worker for reachability, RTT, INFO, TCP throughput, and DMA.

    Args:
        ep: Validated endpoint dictionary with ``name``, ``host``, ``port``.
        timeout: TCP/RPC timeout in seconds.
        ping_samples: Number of ``PING`` RTT samples to gather.
        probe_bytes: Requested TCP ``PUT``/``GET`` payload size in bytes.
        dma_bytes: Requested remote ``BENCH_DMA`` buffer size in bytes.
        auth_token: Optional global RPC auth token override.
        skip_bandwidth: When ``True``, skip TCP throughput and ``BENCH_DMA`` probes.

    Returns:
        Tuple of ``(worker_check, optional_dma_check, optional_info_dict)``.
    """
    t0 = time.perf_counter()
    name = str(ep["name"])
    host = str(ep["host"])
    port = int(ep["port"])
    eff_token = resolve_auth_token(ep.get("auth_token") if ep.get("auth_token") is not None else auth_token)
    samples = max(1, int(ping_samples))

    client = WorkerClient(
        name=name,
        host=host,
        port=port,
        timeout=timeout,
        session_id=None,
        auth_token=eff_token,
    )
    info: dict[str, Any] | None = None
    dma_check: DoctorCheck | None = None
    try:
        rtts_ms: list[float] = []
        for _ in range(samples):
            p0 = time.perf_counter()
            client.call({"cmd": RpcCommand.PING})
            rtts_ms.append(_elapsed_ms(p0))

        info = client.info()
        backend_str = str(info.get("backend", Backend.UNKNOWN.value))
        device_name = str(info.get("device_name") or backend_str)
        total_vram = int(info.get("total_vram") or 0)
        used_vram = int(info.get("used_vram") or 0)
        vram_budget = info.get("vram_budget")
        avail_vram = max(0, total_vram - used_vram)
        if isinstance(vram_budget, (int, float)) and vram_budget > 0:
            avail_vram = min(avail_vram, int(vram_budget)) if avail_vram > 0 else int(vram_budget)

        min_ms = min(rtts_ms)
        median_ms = _percentile(rtts_ms, 50.0)
        p95_ms = _percentile(rtts_ms, 95.0)
        max_ms = max(rtts_ms)

        details: dict[str, Any] = {
            "name": name,
            "endpoint": f"{host}:{port}",
            "backend": backend_str,
            "device_name": device_name,
            "auth_enabled": bool(info.get("auth_enabled", False)),
            "tier1_enabled": bool(info.get("tier1_enabled", False)),
            "tier2_enabled": bool(info.get("tier2_enabled", False)),
            "ping_samples": samples,
            "rtt_min_ms": round(min_ms, 3),
            "rtt_median_ms": round(median_ms, 3),
            "rtt_p95_ms": round(p95_ms, 3),
            "rtt_max_ms": round(max_ms, 3),
        }

        tx_mb_s: float | None = None
        rx_mb_s: float | None = None
        if not skip_bandwidth and probe_bytes > 0:
            cap_bytes = max(65536, avail_vram // 8) if avail_vram > 0 else probe_bytes
            eff_bytes = min(int(probe_bytes), cap_bytes)
            eff_bytes = max(4, (eff_bytes // 4) * 4)
            probe_sid = secrets.randbits(60) | (1 << 60)
            payload = bytes(eff_bytes)
            try:
                tp0 = time.perf_counter()
                client.call(
                    {
                        "cmd": RpcCommand.PUT,
                        "shard_id": probe_sid,
                        "shape": [eff_bytes],
                        "dtype": "uint8",
                    },
                    payload,
                )
                tx_s = max(time.perf_counter() - tp0, 1e-9)
                tx_mb_s = (eff_bytes / (1024.0 * 1024.0)) / tx_s

                tg0 = time.perf_counter()
                _resp, recv_payload = client.call(
                    {
                        "cmd": RpcCommand.GET,
                        "shard_id": probe_sid,
                    }
                )
                rx_s = max(time.perf_counter() - tg0, 1e-9)
                rx_mb_s = (len(recv_payload) / (1024.0 * 1024.0)) / rx_s
            finally:
                try:
                    client.call({"cmd": RpcCommand.FREE, "shard_ids": [probe_sid]})
                except Exception:
                    pass
            details["probe_bytes"] = eff_bytes
            details["tx_mb_s"] = round(tx_mb_s, 2)
            details["rx_mb_s"] = round(rx_mb_s, 2)

        parts = [f"{device_name} ({backend_str}), RTT median={median_ms:.2f} ms (p95={p95_ms:.2f} ms)"]
        if tx_mb_s is not None and rx_mb_s is not None:
            parts.append(f"TCP TX={tx_mb_s:.1f} MiB/s RX={rx_mb_s:.1f} MiB/s")

        status = DoctorStatus.PASS
        remediation: str | None = None
        if median_ms >= 100.0 or (
            tx_mb_s is not None and rx_mb_s is not None and min(tx_mb_s, rx_mb_s) < 5.0
        ):
            status = DoctorStatus.WARN
            remediation = "Slow/relayed link detected; consider DENSOR_WIRE_COMPRESS=lz4 or a direct LAN/Tailscale path"

        worker_check = DoctorCheck(
            id=f"cluster.worker.{name}",
            category=DoctorCategory.CLUSTER,
            title=f"Worker {name} ({host}:{port})",
            status=status,
            summary=", ".join(parts),
            duration_ms=_elapsed_ms(t0),
            remediation=remediation,
            details=details,
        )

        if not skip_bandwidth and dma_bytes > 0:
            td0 = time.perf_counter()
            try:
                dma_resp, _ = client.call(
                    {
                        "cmd": RpcCommand.BENCH_DMA,
                        "nbytes": min(int(dma_bytes), 4 * 1024 * 1024),
                        "iters": 3,
                    }
                )
                h2d = float(dma_resp.get("h2d_gb_s", 0.0))
                d2h = float(dma_resp.get("d2h_gb_s", 0.0))
                pinned = bool(dma_resp.get("pinned", False))
                w_backend = str(dma_resp.get("backend", backend_str))
                dma_status = DoctorStatus.PASS
                dma_fix: str | None = None
                if w_backend == Backend.CUDA.value and min(h2d, d2h) < 2.0:
                    dma_status = DoctorStatus.WARN
                    dma_fix = "Check PCIe link speed on worker: nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv"
                dma_check = DoctorCheck(
                    id=f"bandwidth.worker.{name}",
                    category=DoctorCategory.BANDWIDTH,
                    title=f"Tier-1 DMA {name}",
                    status=dma_status,
                    summary=f"{w_backend} H2D={h2d:.2f} GB/s, D2H={d2h:.2f} GB/s (pinned={pinned})",
                    duration_ms=_elapsed_ms(td0),
                    remediation=dma_fix,
                    details={
                        "name": name,
                        "backend": w_backend,
                        "nbytes": int(dma_resp.get("nbytes", 0)),
                        "iters": int(dma_resp.get("iters", 0)),
                        "pinned": pinned,
                        "h2d_gb_s": h2d,
                        "d2h_gb_s": d2h,
                    },
                )
            except WorkerError as exc:
                if "Unknown RPC command" in exc.remote_error:
                    dma_check = DoctorCheck(
                        id=f"bandwidth.worker.{name}",
                        category=DoctorCategory.BANDWIDTH,
                        title=f"Tier-1 DMA {name}",
                        status=DoctorStatus.SKIP,
                        summary="Worker does not support BENCH_DMA; upgrade worker to measure remote Tier-1 DMA",
                        duration_ms=_elapsed_ms(td0),
                    )
                else:
                    dma_check = DoctorCheck(
                        id=f"bandwidth.worker.{name}",
                        category=DoctorCategory.BANDWIDTH,
                        title=f"Tier-1 DMA {name}",
                        status=DoctorStatus.WARN,
                        summary=f"Remote BENCH_DMA failed on {name}: {exc.remote_error}",
                        duration_ms=_elapsed_ms(td0),
                        details={"name": name, "error": exc.remote_error},
                    )
        return worker_check, dma_check, info
    except Exception as exc:
        summary, remediation = _classify_worker_error(name, host, port, exc)
        return (
            DoctorCheck(
                id=f"cluster.worker.{name}",
                category=DoctorCategory.CLUSTER,
                title=f"Worker {name} ({host}:{port})",
                status=DoctorStatus.FAIL,
                summary=summary,
                duration_ms=_elapsed_ms(t0),
                remediation=remediation,
                details={"name": name, "endpoint": f"{host}:{port}", "error_type": type(exc).__name__},
            ),
            None,
            None,
        )
    finally:
        client.close()


def _check_local_dma(*, dma_bytes: int, skip_bandwidth: bool) -> DoctorCheck:
    """Measure local Host-RAM to GPU Tier-1 DMA bandwidth for CUDA or MPS.

    Args:
        dma_bytes: Target transfer buffer size in bytes.
        skip_bandwidth: When ``True``, skip the benchmark.

    Returns:
        :class:`DoctorCheck` summarizing local H2D and D2H bandwidth.
    """
    t0 = time.perf_counter()
    if skip_bandwidth:
        return DoctorCheck(
            id="bandwidth.local_dma",
            category=DoctorCategory.BANDWIDTH,
            title="Local Tier-1 DMA Bandwidth",
            status=DoctorStatus.SKIP,
            summary="Skipped (--skip-bandwidth)",
            duration_ms=_elapsed_ms(t0),
        )

    iters = 4
    min_bytes = 65536
    if torch.cuda.is_available():
        host_t: torch.Tensor | None = None
        dev_t: torch.Tensor | None = None
        try:
            free_b, _ = torch.cuda.mem_get_info(0)
            nbytes = max(min_bytes, min(int(dma_bytes), max(min_bytes, int(free_b) // 8)))
            pinned = False
            try:
                host_t = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
                pinned = True
            except Exception:
                host_t = torch.empty((nbytes,), dtype=torch.uint8)
            dev_t = torch.empty((nbytes,), dtype=torch.uint8, device=f"{Backend.CUDA.value}:0")
            dev_t.copy_(host_t, non_blocking=pinned)
            host_t.copy_(dev_t, non_blocking=pinned)
            torch.cuda.synchronize(0)

            s0 = time.perf_counter()
            for _ in range(iters):
                dev_t.copy_(host_t, non_blocking=pinned)
            torch.cuda.synchronize(0)
            h2d_s = max(time.perf_counter() - s0, 1e-9)

            s1 = time.perf_counter()
            for _ in range(iters):
                host_t.copy_(dev_t, non_blocking=pinned)
            torch.cuda.synchronize(0)
            d2h_s = max(time.perf_counter() - s1, 1e-9)

            h2d_gb_s = (nbytes * iters) / h2d_s / 1e9
            d2h_gb_s = (nbytes * iters) / d2h_s / 1e9
            status = DoctorStatus.WARN if min(h2d_gb_s, d2h_gb_s) < 2.0 else DoctorStatus.PASS
            fix = (
                "Check PCIe link speed: nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv"
                if status == DoctorStatus.WARN
                else None
            )
            return DoctorCheck(
                id="bandwidth.local_dma",
                category=DoctorCategory.BANDWIDTH,
                title="Local Tier-1 DMA Bandwidth",
                status=status,
                summary=f"CUDA H2D={h2d_gb_s:.2f} GB/s, D2H={d2h_gb_s:.2f} GB/s (pinned={pinned})",
                duration_ms=_elapsed_ms(t0),
                remediation=fix,
                details={
                    "backend": Backend.CUDA.value,
                    "nbytes": nbytes,
                    "iters": iters,
                    "pinned": pinned,
                    "h2d_gb_s": round(h2d_gb_s, 3),
                    "d2h_gb_s": round(d2h_gb_s, 3),
                },
            )
        except Exception as exc:
            return DoctorCheck(
                id="bandwidth.local_dma",
                category=DoctorCategory.BANDWIDTH,
                title="Local Tier-1 DMA Bandwidth",
                status=DoctorStatus.WARN,
                summary=f"Local CUDA DMA benchmark failed: {exc}",
                duration_ms=_elapsed_ms(t0),
                details={"backend": Backend.CUDA.value, "error": str(exc)},
            )
        finally:
            del dev_t, host_t

    if torch.backends.mps.is_available():
        host_t = None
        dev_t = None
        try:
            rec_b = int(torch.mps.recommended_max_memory())
            nbytes = max(min_bytes, min(int(dma_bytes), max(min_bytes, rec_b // 8)))
            host_t = torch.empty((nbytes,), dtype=torch.uint8)
            dev_t = torch.empty((nbytes,), dtype=torch.uint8, device=Backend.MPS.value)
            dev_t.copy_(host_t)
            host_t.copy_(dev_t)
            torch.mps.synchronize()

            s0 = time.perf_counter()
            for _ in range(iters):
                dev_t.copy_(host_t)
            torch.mps.synchronize()
            h2d_s = max(time.perf_counter() - s0, 1e-9)

            s1 = time.perf_counter()
            for _ in range(iters):
                host_t.copy_(dev_t)
            torch.mps.synchronize()
            d2h_s = max(time.perf_counter() - s1, 1e-9)

            h2d_gb_s = (nbytes * iters) / h2d_s / 1e9
            d2h_gb_s = (nbytes * iters) / d2h_s / 1e9
            return DoctorCheck(
                id="bandwidth.local_dma",
                category=DoctorCategory.BANDWIDTH,
                title="Local Tier-1 DMA Bandwidth",
                status=DoctorStatus.PASS,
                summary=f"MPS H2D={h2d_gb_s:.2f} GB/s, D2H={d2h_gb_s:.2f} GB/s (unified memory)",
                duration_ms=_elapsed_ms(t0),
                details={
                    "backend": Backend.MPS.value,
                    "nbytes": nbytes,
                    "iters": iters,
                    "pinned": False,
                    "h2d_gb_s": round(h2d_gb_s, 3),
                    "d2h_gb_s": round(d2h_gb_s, 3),
                },
            )
        except Exception as exc:
            return DoctorCheck(
                id="bandwidth.local_dma",
                category=DoctorCategory.BANDWIDTH,
                title="Local Tier-1 DMA Bandwidth",
                status=DoctorStatus.WARN,
                summary=f"Local MPS DMA benchmark failed: {exc}",
                duration_ms=_elapsed_ms(t0),
                details={"backend": Backend.MPS.value, "error": str(exc)},
            )
        finally:
            del dev_t, host_t

    return DoctorCheck(
        id="bandwidth.local_dma",
        category=DoctorCategory.BANDWIDTH,
        title="Local Tier-1 DMA Bandwidth",
        status=DoctorStatus.SKIP,
        summary="No local CUDA or MPS GPU for local Tier-1 DMA benchmark",
        duration_ms=_elapsed_ms(t0),
    )


def _find_real_nvml_linux() -> Path | None:
    """Locate the real system ``libnvidia-ml.so.1`` library on Linux.

    Returns:
        Resolved :class:`Path` if present outside ``nvml_shim``, else ``None``.
    """
    env_path = os.environ.get("REAL_NVML", "").strip()
    if env_path:
        cand = Path(env_path).expanduser()
        return cand if cand.exists() else None
    for raw in (
        "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
        "/usr/lib64/libnvidia-ml.so.1",
        "/usr/lib/libnvidia-ml.so.1",
    ):
        resolved = Path(os.path.realpath(raw))
        if resolved.exists() and "nvml_shim" not in str(resolved):
            return resolved
    return None


def _list_defined_dynamic_symbols(lib_path: Path) -> set[str] | None:
    """Read defined ``T``/``W`` identifier symbols from a shared library via ``nm``.

    Matches the symbol selection used by ``nvml_shim/generate_shim.py``.

    Args:
        lib_path: Path to the shared object file.

    Returns:
        Set of exported symbol names, or ``None`` if ``nm`` fails or is missing.
    """
    proc = _run_cmd(["nm", "-D", "--defined-only", str(lib_path)], timeout=2.0)
    if proc is None or proc.returncode != 0:
        return None
    symbols: set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        _addr, sym_type, sym = parts[0], parts[1], parts[2]
        if sym_type not in ("T", "W"):
            continue
        if sym.isidentifier():
            symbols.add(sym)
    return symbols


def _default_nvml_smi_runner(launcher: Path) -> subprocess.CompletedProcess[str] | None:
    """Invoke ``<shim_dir>/densor-smi -L`` with a 2-second timeout.

    Args:
        launcher: Path to ``nvml_shim/densor-smi``.

    Returns:
        Completed process result, or ``None`` on execution failure or timeout.
    """
    return _run_cmd([str(launcher), "-L"], timeout=2.0)


def _locate_nvml_shim_dir() -> Path | None:
    """Locate the candidate ``nvml_shim`` directory on Linux.

    Returns:
        First existing candidate directory path, or ``None`` if none exist.
    """
    candidates: list[Path] = []
    env_dir = os.environ.get("DENSOR_NVML_SHIM_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(_repo_root() / "nvml_shim")
    candidates.append(Path.home() / "densor" / "nvml_shim")
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def _check_nvml_shim(
    *,
    skip_nvml: bool = False,
    platform_name: str | None = None,
    shim_dir_override: Path | None = None,
    real_nvml_override: Path | None = None,
    symbol_lister: Callable[[Path], set[str] | None] | None = None,
    smi_runner: Callable[[Path], subprocess.CompletedProcess[str] | None] | None = None,
) -> list[DoctorCheck]:
    """Verify Linux ``nvml_shim`` presence, symbol parity, and ``densor-smi -L``.

    Args:
        skip_nvml: Skip all NVML checks when ``True``.
        platform_name: Optional platform name override for testing.
        shim_dir_override: Optional shim directory override for testing.
        real_nvml_override: Optional real ``libnvidia-ml.so.1`` path override.
        symbol_lister: Optional callable returning defined dynamic symbols.
        smi_runner: Optional callable running ``densor-smi -L``.

    Returns:
        List of one or three :class:`DoctorCheck` entries for the NVML category.
    """
    t0 = time.perf_counter()
    if skip_nvml:
        return [
            DoctorCheck(
                id="nvml.shim",
                category=DoctorCategory.NVML,
                title="Linux NVML Shim",
                status=DoctorStatus.SKIP,
                summary="Skipped (--skip-nvml)",
                duration_ms=_elapsed_ms(t0),
            )
        ]

    plat = platform_name if platform_name is not None else sys.platform
    if not plat.startswith("linux"):
        return [
            DoctorCheck(
                id="nvml.shim",
                category=DoctorCategory.NVML,
                title="Linux NVML Shim",
                status=DoctorStatus.SKIP,
                summary="Linux-only check (macOS uses native Python densor-smi)",
                duration_ms=_elapsed_ms(t0),
            )
        ]

    real_nvml = real_nvml_override if real_nvml_override is not None else _find_real_nvml_linux()
    has_nvidia_smi = os.access("/usr/bin/nvidia-smi", os.X_OK)
    env_shim_dir = os.environ.get("DENSOR_NVML_SHIM_DIR", "").strip()
    if real_nvml is None and not has_nvidia_smi and not env_shim_dir and shim_dir_override is None:
        return [
            DoctorCheck(
                id="nvml.shim",
                category=DoctorCategory.NVML,
                title="Linux NVML Shim",
                status=DoctorStatus.SKIP,
                summary="No NVIDIA driver detected on this Linux host",
                duration_ms=_elapsed_ms(t0),
            )
        ]

    shim_dir = shim_dir_override if shim_dir_override is not None else _locate_nvml_shim_dir()
    checks: list[DoctorCheck] = []
    if shim_dir is None:
        checks.append(
            DoctorCheck(
                id="nvml.shim_lib",
                category=DoctorCategory.NVML,
                title="NVML Shim Library",
                status=DoctorStatus.FAIL,
                summary="nvml_shim directory not found",
                duration_ms=_elapsed_ms(t0),
                remediation="cd nvml_shim && chmod +x build.sh densor-smi && ./build.sh",
            )
        )
        return checks

    shim_lib = shim_dir / "libnvidia-ml.so.1"
    shim_launcher = shim_dir / "densor-smi"
    build_fix = f"cd {shim_dir} && chmod +x build.sh densor-smi && ./build.sh"
    if not shim_lib.is_file() or not shim_launcher.is_file():
        missing_parts: list[str] = []
        if not shim_lib.is_file():
            missing_parts.append("libnvidia-ml.so.1")
        if not shim_launcher.is_file():
            missing_parts.append("densor-smi")
        checks.append(
            DoctorCheck(
                id="nvml.shim_lib",
                category=DoctorCategory.NVML,
                title="NVML Shim Library",
                status=DoctorStatus.FAIL,
                summary=f"Missing {', '.join(missing_parts)} in {shim_dir}",
                duration_ms=_elapsed_ms(t0),
                remediation=build_fix,
                details={"shim_dir": str(shim_dir), "missing": missing_parts},
            )
        )
        return checks

    checks.append(
        DoctorCheck(
            id="nvml.shim_lib",
            category=DoctorCategory.NVML,
            title="NVML Shim Library",
            status=DoctorStatus.PASS,
            summary=f"Found {shim_lib} and {shim_launcher.name}",
            duration_ms=_elapsed_ms(t0),
            details={"shim_dir": str(shim_dir), "shim_lib": str(shim_lib)},
        )
    )

    ts = time.perf_counter()
    list_syms = symbol_lister if symbol_lister is not None else _list_defined_dynamic_symbols
    if real_nvml is None:
        checks.append(
            DoctorCheck(
                id="nvml.symbols",
                category=DoctorCategory.NVML,
                title="NVML Symbol Parity",
                status=DoctorStatus.WARN,
                summary="Could not locate system libnvidia-ml.so.1 to verify symbol parity",
                duration_ms=_elapsed_ms(ts),
                remediation="Set REAL_NVML=/path/to/libnvidia-ml.so.1 and rerun densor doctor",
            )
        )
    else:
        real_syms = list_syms(real_nvml)
        shim_syms = list_syms(shim_lib)
        if real_syms is None or shim_syms is None:
            checks.append(
                DoctorCheck(
                    id="nvml.symbols",
                    category=DoctorCategory.NVML,
                    title="NVML Symbol Parity",
                    status=DoctorStatus.WARN,
                    summary="Could not inspect NVML symbols (ensure binutils `nm` is installed)",
                    duration_ms=_elapsed_ms(ts),
                    remediation="Install binutils: sudo apt-get install -y binutils",
                )
            )
        else:
            missing_syms = sorted(real_syms - shim_syms)
            extra_nvml = sorted(s for s in (shim_syms - real_syms) if s.startswith("nvml"))
            sym_details: dict[str, Any] = {
                "real_count": len(real_syms),
                "shim_count": len(shim_syms),
                "missing_count": len(missing_syms),
                "extra_nvml_count": len(extra_nvml),
                "missing_sample": missing_syms[:5],
                "extra_nvml_sample": extra_nvml[:5],
            }
            if missing_syms:
                sample = ", ".join(missing_syms[:5])
                checks.append(
                    DoctorCheck(
                        id="nvml.symbols",
                        category=DoctorCategory.NVML,
                        title="NVML Symbol Parity",
                        status=DoctorStatus.FAIL,
                        summary=(
                            f"NVML shim is missing {len(missing_syms)} driver symbol(s) "
                            f"(e.g. {sample}); rebuild after driver update"
                        ),
                        duration_ms=_elapsed_ms(ts),
                        remediation=f"cd {shim_dir} && ./build.sh",
                        details=sym_details,
                    )
                )
            elif extra_nvml:
                sample = ", ".join(extra_nvml[:5])
                checks.append(
                    DoctorCheck(
                        id="nvml.symbols",
                        category=DoctorCategory.NVML,
                        title="NVML Symbol Parity",
                        status=DoctorStatus.WARN,
                        summary=f"NVML shim exports {len(extra_nvml)} stale nvml* symbol(s) (e.g. {sample})",
                        duration_ms=_elapsed_ms(ts),
                        remediation=f"cd {shim_dir} && ./build.sh",
                        details=sym_details,
                    )
                )
            else:
                checks.append(
                    DoctorCheck(
                        id="nvml.symbols",
                        category=DoctorCategory.NVML,
                        title="NVML Symbol Parity",
                        status=DoctorStatus.PASS,
                        summary=f"{len(real_syms)}/{len(real_syms)} driver NVML symbols matched",
                        duration_ms=_elapsed_ms(ts),
                        details=sym_details,
                    )
                )

    tl = time.perf_counter()
    run_smi = smi_runner if smi_runner is not None else _default_nvml_smi_runner
    proc = run_smi(shim_launcher)
    if proc is None:
        checks.append(
            DoctorCheck(
                id="nvml.densor_smi",
                category=DoctorCategory.NVML,
                title="densor-smi -L Probe",
                status=DoctorStatus.FAIL,
                summary=f"{shim_launcher} -L failed to execute or timed out",
                duration_ms=_elapsed_ms(tl),
                remediation=build_fix,
            )
        )
    elif proc.returncode != 0 or not any(line.strip().startswith("GPU ") for line in proc.stdout.splitlines()):
        err_snip = (proc.stderr or proc.stdout).strip().splitlines()
        detail = err_snip[0][:120] if err_snip else f"exit code {proc.returncode}"
        checks.append(
            DoctorCheck(
                id="nvml.densor_smi",
                category=DoctorCategory.NVML,
                title="densor-smi -L Probe",
                status=DoctorStatus.FAIL,
                summary=f"{shim_launcher.name} -L failed ({detail})",
                duration_ms=_elapsed_ms(tl),
                remediation=build_fix,
                details={"returncode": proc.returncode},
            )
        )
    else:
        gpu_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip().startswith("GPU ")]
        checks.append(
            DoctorCheck(
                id="nvml.densor_smi",
                category=DoctorCategory.NVML,
                title="densor-smi -L Probe",
                status=DoctorStatus.PASS,
                summary=f"{shim_launcher.name} -L reported {len(gpu_lines)} GPU(s)",
                duration_ms=_elapsed_ms(tl),
                details={"gpu_count": len(gpu_lines)},
            )
        )
    return checks


def doctor(
    *,
    workers: Sequence[dict[str, Any]] | str | None = None,
    timeout: float = 1.0,
    probe_bytes: int = 524288,
    dma_bytes: int = 4 * 1024 * 1024,
    ping_samples: int = 5,
    certs_dir: str | Path | None = None,
    auth_token: str | None = None,
    skip_network: bool = False,
    skip_bandwidth: bool = False,
    skip_nvml: bool = False,
) -> DoctorReport:
    """Run local and cluster diagnostics and return a structured :class:`DoctorReport`.

    Does not mutate ``densor.RUNTIME._cluster`` and cleans up all temporary probe
    shards on workers.

    Args:
        workers: Optional list of endpoint dicts or ``[name=]host:port,...`` spec string.
        timeout: Per-worker TCP/RPC timeout in seconds.
        probe_bytes: TCP ``PUT``/``GET`` throughput probe payload size in bytes.
        dma_bytes: Local and remote Tier-1 DMA benchmark buffer size in bytes.
        ping_samples: Number of ``PING`` RTT samples per worker.
        certs_dir: Optional override directory for mTLS certificates.
        auth_token: Optional RPC authentication token override (never logged or returned).
        skip_network: Skip worker reachability, mTLS/auth, RTT, TCP throughput, and remote DMA checks.
        skip_bandwidth: Skip TCP throughput and local/remote Tier-1 DMA benchmarks.
        skip_nvml: Skip Linux NVML shim checks.

    Returns:
        Completed :class:`DoctorReport` covering all executed checks.
    """
    overall_start = time.perf_counter()
    checks: list[DoctorCheck] = [
        _check_pytorch(),
        _check_local_gpu(),
        _check_privateuse1_extension(),
        _check_native_transport(),
    ]

    remote_dma_checks: list[DoctorCheck] = []
    if skip_network:
        checks.append(
            DoctorCheck(
                id="cluster.network",
                category=DoctorCategory.CLUSTER,
                title="Cluster Connectivity & RTT",
                status=DoctorStatus.SKIP,
                summary="Skipped (--skip-network)",
                duration_ms=0.0,
            )
        )
    else:
        tc0 = time.perf_counter()
        endpoints, source, cfg_err = _resolve_endpoints_with_source(workers)
        if cfg_err is not None:
            checks.append(
                DoctorCheck(
                    id="cluster.config",
                    category=DoctorCategory.CLUSTER,
                    title="Cluster Endpoint Configuration",
                    status=DoctorStatus.FAIL,
                    summary=cfg_err,
                    duration_ms=_elapsed_ms(tc0),
                    remediation=f"Fix or remove {source} (or pass --workers name=host:port)",
                    details={"source": source},
                )
            )
        else:
            worker_checks: list[DoctorCheck] = []
            worker_infos: list[dict[str, Any]] = []
            max_workers = min(8, max(1, len(endpoints)))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [
                    pool.submit(
                        _probe_worker,
                        ep,
                        timeout=max(0.05, float(timeout)),
                        ping_samples=max(1, int(ping_samples)),
                        probe_bytes=max(0, int(probe_bytes)),
                        dma_bytes=max(0, int(dma_bytes)),
                        auth_token=auth_token,
                        skip_bandwidth=skip_bandwidth,
                    )
                    for ep in endpoints
                ]
                for fut in futures:
                    w_chk, d_chk, info = fut.result()
                    worker_checks.append(w_chk)
                    if d_chk is not None:
                        remote_dma_checks.append(d_chk)
                    if info is not None:
                        worker_infos.append(info)
            checks.append(_check_mtls_and_auth(certs_dir, endpoints, auth_token, worker_infos))
            checks.extend(worker_checks)

    checks.append(_check_local_dma(dma_bytes=max(0, int(dma_bytes)), skip_bandwidth=skip_bandwidth))
    checks.extend(remote_dma_checks)
    checks.extend(_check_nvml_shim(skip_nvml=skip_nvml))

    return DoctorReport(
        checks=tuple(checks),
        duration_ms=_elapsed_ms(overall_start),
        platform=platform.platform(),
        python_version=platform.python_version(),
        torch_version=str(getattr(torch, "__version__", "unknown")),
        hostname=socket.gethostname(),
    )


app = typer.Typer(
    help="Run Densor environment, ABI, cluster, bandwidth, and NVML diagnostics.",
    add_completion=False,
    rich_markup_mode=None,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def doctor_command(
    workers: Annotated[
        str | None,
        typer.Option("--workers", help="Override worker endpoints ([name=]host:port,... or JSON array)."),
    ] = None,
    timeout: Annotated[
        float,
        typer.Option("--timeout", help="Per-worker TCP/RPC timeout in seconds."),
    ] = 1.0,
    probe_bytes: Annotated[
        int,
        typer.Option("--probe-bytes", help="TCP PUT/GET probe payload size in bytes."),
    ] = 524288,
    dma_bytes: Annotated[
        int,
        typer.Option("--dma-bytes", help="Tier-1 Host-RAM to GPU DMA buffer size in bytes."),
    ] = 4 * 1024 * 1024,
    ping_samples: Annotated[
        int,
        typer.Option("--ping-samples", help="Number of PING RTT samples per worker."),
    ] = 5,
    certs_dir: Annotated[
        Path | None,
        typer.Option("--certs-dir", help="Override mTLS certificates directory (default: ~/.densor/certs)."),
    ] = None,
    auth_token: Annotated[
        str | None,
        typer.Option("--auth-token", help="Shared RPC authentication token override (defaults to DENSOR_AUTH_TOKEN)."),
    ] = None,
    skip_network: Annotated[
        bool,
        typer.Option("--skip-network", help="Skip worker reachability, mTLS/auth, RTT, TCP, and remote DMA checks."),
    ] = False,
    skip_bandwidth: Annotated[
        bool,
        typer.Option("--skip-bandwidth", help="Skip TCP throughput and local/remote Tier-1 DMA benchmarks."),
    ] = False,
    skip_nvml: Annotated[
        bool,
        typer.Option("--skip-nvml", help="Skip Linux NVML shim checks."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON report to stdout."),
    ] = False,
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Exit with code 1 on warnings as well as failures."),
    ] = False,
    no_color: Annotated[
        bool,
        typer.Option("--no-color", help="Disable ANSI color escapes in text output."),
    ] = False,
    log_level: Annotated[
        str,
        typer.Option("--log-level", envvar="DENSOR_LOG_LEVEL", help="Logging level (DEBUG, INFO, WARNING, ERROR)."),
    ] = "WARNING",
) -> None:
    """Execute ``densor doctor`` diagnostics and write text or JSON output.

    Args:
        workers: Optional worker endpoints override string.
        timeout: Per-worker TCP/RPC timeout in seconds.
        probe_bytes: TCP ``PUT``/``GET`` payload size in bytes.
        dma_bytes: Local/remote Tier-1 DMA buffer size in bytes.
        ping_samples: Number of ``PING`` RTT samples per worker.
        certs_dir: Optional override directory for mTLS certificates.
        auth_token: Optional RPC authentication token override.
        skip_network: Skip remote worker and mTLS/auth checks.
        skip_bandwidth: Skip TCP throughput and Tier-1 DMA benchmarks.
        skip_nvml: Skip Linux NVML shim checks.
        json_output: Emit JSON report instead of formatted text.
        strict: Treat warnings as exit code ``1``.
        no_color: Disable ANSI color escapes in text output.
        log_level: Logging severity level name.
    """
    configure_logging(log_level)
    report = doctor(
        workers=workers,
        timeout=timeout,
        probe_bytes=probe_bytes,
        dma_bytes=dma_bytes,
        ping_samples=ping_samples,
        certs_dir=certs_dir,
        auth_token=auth_token,
        skip_network=skip_network,
        skip_bandwidth=skip_bandwidth,
        skip_nvml=skip_nvml,
    )
    if json_output:
        typer.echo(json.dumps(report.to_dict(), indent=2))
    else:
        use_color = (not no_color) and bool(sys.stdout.isatty()) and not os.environ.get("NO_COLOR")
        typer.echo(report.format_text(color=use_color))
    code = report.exit_code(strict=strict)
    if code != 0:
        raise typer.Exit(code=code)


app.callback(invoke_without_command=True)(doctor_command)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``densor-doctor`` and ``python -m densor.diagnostics``.

    Args:
        argv: Optional CLI arguments sequence; uses ``sys.argv[1:]`` when ``None``.

    Returns:
        Process exit code (``0`` on pass/warn, ``1`` on fail or strict warning).
    """
    return run_typer_cli(app, argv=argv, prog_name="densor-doctor")


if __name__ == "__main__":
    raise SystemExit(main())
