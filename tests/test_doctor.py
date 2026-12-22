"""Tests for ``densor doctor`` diagnostics CLI, ``densor.doctor()``, and ``BENCH_DMA`` RPC."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import torch
from typer.testing import CliRunner

import densor
import densor.cli as cli_mod
import densor.diagnostics as doctor_mod
from densor.client import WorkerError
from densor.enums import Backend, DoctorCategory, DoctorStatus, RpcCommand
from densor.worker import DensorWorker
from densor.worker.rpc import _serve_client


def _start_inprocess_worker(
    *,
    name: str = "doc-w0",
    auth_token: str | None = None,
) -> tuple[DensorWorker, int, socket.socket, threading.Thread, threading.Event]:
    """Start an in-process CPU ``DensorWorker`` bound to an ephemeral loopback port.

    Args:
        name: Logical worker name.
        auth_token: Optional shared secret for frame-0 ``AUTH`` verification.

    Returns:
        Tuple of ``(worker, port, listening_socket, server_thread, stop_event)``.
    """
    worker = DensorWorker(
        name=name,
        device=torch.device(Backend.CPU),
        auth_token=auth_token,
    )
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    port = int(srv.getsockname()[1])
    stop_evt = threading.Event()
    srv.settimeout(0.1)

    def _accept_loop() -> None:
        """Accept client sockets until ``stop_evt`` is set."""
        while not stop_evt.is_set():
            try:
                conn, _addr = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            t = threading.Thread(
                target=_serve_client,
                args=(conn, worker),
                daemon=True,
            )
            t.start()

    thread = threading.Thread(target=_accept_loop, name=f"test-{name}", daemon=True)
    thread.start()
    return worker, port, srv, thread, stop_evt


def _stop_inprocess_worker(
    worker: DensorWorker,
    srv: socket.socket,
    thread: threading.Thread,
    stop_evt: threading.Event,
) -> None:
    """Shut down a temporary in-process worker and its accept loop.

    Args:
        worker: Worker instance to close.
        srv: Listening socket to close.
        thread: Accept-loop thread to join.
        stop_evt: Event signaling the accept loop to terminate.
    """
    stop_evt.set()
    try:
        srv.close()
    except OSError:
        pass
    thread.join(timeout=1.0)
    worker.close()


def _check_by_id(report: doctor_mod.DoctorReport, check_id: str) -> doctor_mod.DoctorCheck:
    """Return the single :class:`DoctorCheck` matching ``check_id``.

    Args:
        report: Completed diagnostic report.
        check_id: Target check identifier.

    Returns:
        Matching :class:`DoctorCheck`.

    Raises:
        AssertionError: If no check with ``check_id`` exists.
    """
    for chk in report.checks:
        if chk.id == check_id:
            return chk
    raise AssertionError(f"Check {check_id!r} not found in {[c.id for c in report.checks]}")


def test_local_doctor_under_3s_and_serialization() -> None:
    """Verify local-only diagnostics complete in under 3s and serialize cleanly."""
    prev_cluster = densor.RUNTIME._cluster
    assert callable(densor.doctor)
    report = densor.doctor(skip_network=True)
    assert densor.RUNTIME._cluster is prev_cluster
    assert report.ok is True
    assert report.duration_ms < 3000.0

    ids = {chk.id for chk in report.checks}
    assert {"env.pytorch", "env.gpu", "ext.privateuse1", "ext.native_transport", "cluster.network", "bandwidth.local_dma"} <= ids

    as_dict = report.to_dict()
    encoded = json.dumps(as_dict)
    decoded = json.loads(encoded)
    assert decoded["ok"] is True
    assert decoded["counts"]["fail"] == 0

    text = report.format_text(color=False)
    assert "densor doctor" in text
    assert "Summary:" in text


def test_privateuse1_broken_import_and_missing_symbol() -> None:
    """Verify missing or incomplete ``densor._C`` fails with rebuild remediation."""
    with mock.patch.object(doctor_mod.importlib, "import_module", side_effect=ImportError("no _C")):
        chk = doctor_mod._check_privateuse1_extension()
    assert chk.status == DoctorStatus.FAIL
    assert chk.remediation is not None
    assert "setup.py build_ext --inplace" in chk.remediation

    fake_c = SimpleNamespace(set_callbacks=lambda *_a: None)
    with mock.patch.object(doctor_mod.importlib, "import_module", return_value=fake_c):
        chk_syms = doctor_mod._check_privateuse1_extension()
    assert chk_syms.status == DoctorStatus.FAIL
    assert "missing required symbols" in chk_syms.summary


def test_privateuse1_mismatched_libtorch_and_stale_source() -> None:
    """Verify mismatched ``libtorch`` fails and stale C++ source warns."""
    with mock.patch.object(
        doctor_mod,
        "_inspect_shared_lib_deps",
        return_value=([], ["/opt/other-torch/lib/libtorch_cpu.so"]),
    ):
        chk_abi = doctor_mod._check_privateuse1_extension()
    assert chk_abi.status == DoctorStatus.FAIL
    assert "libtorch" in chk_abi.summary
    assert chk_abi.remediation is not None

    with (
        mock.patch.object(doctor_mod, "_inspect_shared_lib_deps", return_value=([], [])),
        mock.patch.object(doctor_mod, "_is_extension_stale", return_value=(True, "csrc/densor_backend.cpp is newer")),
    ):
        chk_stale = doctor_mod._check_privateuse1_extension()
    assert chk_stale.status == DoctorStatus.WARN
    assert "stale" in chk_stale.summary
    assert chk_stale.remediation == "python setup.py build_ext --inplace"


def test_native_transport_unavailable_warns() -> None:
    """Verify missing ``densor._net`` reports a warning with rebuild remediation."""
    with mock.patch.object(doctor_mod.transport, "native_available", return_value=False):
        chk = doctor_mod._check_native_transport()
    assert chk.status == DoctorStatus.WARN
    assert chk.remediation == "python setup.py build_ext --inplace"


def test_live_worker_rtt_throughput_dma_and_zero_leak() -> None:
    """Verify live worker probe measures RTT, TCP throughput, and BENCH_DMA with no leaked shards."""
    worker, port, srv, thread, stop_evt = _start_inprocess_worker(name="doc-live")
    prev_cluster = densor.RUNTIME._cluster
    try:
        report = doctor_mod.doctor(
            workers=[{"name": "doc-live", "host": "127.0.0.1", "port": port}],
            timeout=1.5,
            probe_bytes=64 * 1024,
            dma_bytes=128 * 1024,
            ping_samples=3,
            skip_nvml=True,
        )
        assert densor.RUNTIME._cluster is prev_cluster
        assert report.ok is True

        # A busy test machine can be slow enough for a speed warning.
        measured = (DoctorStatus.PASS, DoctorStatus.WARN)
        w_chk = _check_by_id(report, "cluster.worker.doc-live")
        assert w_chk.status in measured
        assert w_chk.details["rtt_median_ms"] >= 0.0
        assert w_chk.details["tx_mb_s"] > 0.0
        assert w_chk.details["rx_mb_s"] > 0.0

        d_chk = _check_by_id(report, "bandwidth.worker.doc-live")
        assert d_chk.status in measured
        assert d_chk.details["h2d_gb_s"] > 0.0
        assert d_chk.details["d2h_gb_s"] > 0.0

        # Probe shards must be freed and BENCH_DMA must not touch ShardStore.
        assert len(worker.store.tier0) == 0
        assert len(worker.store.tier1) == 0
        assert len(worker.shard_meta) == 0
    finally:
        _stop_inprocess_worker(worker, srv, thread, stop_evt)


def test_authenticated_worker_and_secret_hygiene() -> None:
    """Verify auth failures are pinpointed and tokens never appear in reports."""
    secret = "secret-doctor-token-9f8e7d"
    worker, port, srv, thread, stop_evt = _start_inprocess_worker(name="doc-auth", auth_token=secret)
    try:
        bad = doctor_mod.doctor(
            workers=[{"name": "doc-auth", "host": "127.0.0.1", "port": port}],
            timeout=1.0,
            ping_samples=1,
            skip_bandwidth=True,
            skip_nvml=True,
        )
        bad_chk = _check_by_id(bad, "cluster.worker.doc-auth")
        assert bad_chk.status == DoctorStatus.FAIL
        assert "auth" in bad_chk.summary.lower()
        assert secret not in bad.format_text()
        assert secret not in json.dumps(bad.to_dict())

        good = doctor_mod.doctor(
            workers=[{"name": "doc-auth", "host": "127.0.0.1", "port": port}],
            timeout=1.0,
            ping_samples=2,
            auth_token=secret,
            skip_bandwidth=True,
            skip_nvml=True,
        )
        assert good.ok is True
        assert _check_by_id(good, "cluster.worker.doc-auth").status == DoctorStatus.PASS
        assert secret not in good.format_text()
        assert secret not in json.dumps(good.to_dict())
    finally:
        _stop_inprocess_worker(worker, srv, thread, stop_evt)


def test_unreachable_timeout_dns_and_legacy_worker_handling() -> None:
    """Verify clear error classification for refused, timeout, DNS, and legacy workers."""
    # Reserve and immediately close an ephemeral port to guarantee ConnectionRefusedError.
    tmp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tmp_sock.bind(("127.0.0.1", 0))
    closed_port = int(tmp_sock.getsockname()[1])
    tmp_sock.close()

    refused_chk, _, _ = doctor_mod._probe_worker(
        {"name": "down", "host": "127.0.0.1", "port": closed_port},
        timeout=0.5,
        ping_samples=1,
        probe_bytes=0,
        dma_bytes=0,
        auth_token=None,
        skip_bandwidth=True,
    )
    assert refused_chk.status == DoctorStatus.FAIL
    assert "refused" in refused_chk.summary.lower()
    assert refused_chk.remediation is not None

    with mock.patch.object(doctor_mod.WorkerClient, "call", side_effect=TimeoutError("timed out")):
        timeout_chk, _, _ = doctor_mod._probe_worker(
            {"name": "tunnel", "host": "127.0.0.1", "port": closed_port},
            timeout=0.5,
            ping_samples=1,
            probe_bytes=0,
            dma_bytes=0,
            auth_token=None,
            skip_bandwidth=True,
        )
    assert timeout_chk.status == DoctorStatus.FAIL
    assert "timed out" in timeout_chk.summary.lower()

    with mock.patch.object(doctor_mod.WorkerClient, "call", side_effect=socket.gaierror("bad host")):
        dns_chk, _, _ = doctor_mod._probe_worker(
            {"name": "bad-dns", "host": "invalid.local", "port": 7701},
            timeout=0.5,
            ping_samples=1,
            probe_bytes=0,
            dma_bytes=0,
            auth_token=None,
            skip_bandwidth=True,
        )
    assert dns_chk.status == DoctorStatus.FAIL
    assert "dns" in dns_chk.summary.lower()

    def _legacy_call(req: dict[str, Any], payload: bytes = b"") -> tuple[dict[str, Any], bytes]:
        """Simulate an older worker that does not implement ``BENCH_DMA``."""
        del payload
        if req["cmd"] == RpcCommand.BENCH_DMA:
            raise WorkerError("legacy", "Unknown RPC command: BENCH_DMA")
        if req["cmd"] == RpcCommand.PING:
            return {"ok": True}, b""
        if req["cmd"] == RpcCommand.PUT:
            return {"ok": True}, b""
        if req["cmd"] == RpcCommand.GET:
            return {"ok": True}, b"x" * (64 * 1024)
        if req["cmd"] == RpcCommand.FREE:
            return {"ok": True}, b""
        return {"ok": True}, b""

    with (
        mock.patch.object(doctor_mod.WorkerClient, "call", side_effect=_legacy_call),
        mock.patch.object(
            doctor_mod.WorkerClient,
            "info",
            return_value={"ok": True, "backend": Backend.CPU.value, "device_name": "CPU", "total_vram": 1024 * 1024, "used_vram": 0},
        ),
        mock.patch.object(doctor_mod.WorkerClient, "close", return_value=None),
    ):
        leg_w, leg_d, _ = doctor_mod._probe_worker(
            {"name": "legacy", "host": "127.0.0.1", "port": 7701},
            timeout=0.5,
            ping_samples=1,
            probe_bytes=64 * 1024,
            dma_bytes=65536,
            auth_token=None,
            skip_bandwidth=False,
        )
    assert leg_w.status == DoctorStatus.PASS
    assert leg_d is not None and leg_d.status == DoctorStatus.SKIP


def test_mtls_cert_validation_and_auth_warning(tmp_path: Path) -> None:
    """Verify mTLS certificate validity, key permissions, expiry, and no-auth warnings."""
    missing = doctor_mod._check_mtls_and_auth(tmp_path / "does-not-exist", [], None, [])
    assert missing.status == DoctorStatus.FAIL

    non_loopback_warn = doctor_mod._check_mtls_and_auth(
        None,
        [{"name": "remote", "host": "10.0.0.2", "port": 7701}],
        None,
        [],
    )
    assert non_loopback_warn.status == DoctorStatus.WARN
    assert "DENSOR_AUTH_TOKEN" in (non_loopback_warn.remediation or "")

    # Fake expired certificate check via mocked _inspect_x509_cert.
    cert_dir = tmp_path / "certs-exp"
    cert_dir.mkdir()
    (cert_dir / "client.crt").write_text("dummy", encoding="utf-8")
    (cert_dir / "client.key").write_text("dummy", encoding="utf-8")
    os.chmod(cert_dir / "client.key", 0o600)
    past = doctor_mod.datetime(2020, 1, 1, tzinfo=doctor_mod.UTC)
    with mock.patch.object(
        doctor_mod,
        "_inspect_x509_cert",
        return_value={"subject": "CN=test", "issuer": "CN=ca", "not_before": past, "not_after": past},
    ):
        expired = doctor_mod._check_mtls_and_auth(cert_dir, [], None, [])
    assert expired.status == DoctorStatus.FAIL
    assert "expired" in expired.summary.lower()

    if shutil.which("openssl") is not None:
        real_dir = tmp_path / "certs-real"
        real_dir.mkdir()
        ca_key = real_dir / "ca.key"
        ca_crt = real_dir / "ca.crt"
        leaf_key = real_dir / "client.key"
        leaf_csr = real_dir / "client.csr"
        leaf_crt = real_dir / "client.crt"
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(ca_key), "-out", str(ca_crt), "-days", "30", "-subj", "/CN=densor-test-ca"],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["openssl", "req", "-newkey", "rsa:2048", "-nodes", "-keyout", str(leaf_key), "-out", str(leaf_csr), "-subj", "/CN=densor-test-client"],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["openssl", "x509", "-req", "-in", str(leaf_csr), "-CA", str(ca_crt), "-CAkey", str(ca_key), "-CAcreateserial", "-out", str(leaf_crt), "-days", "30"],
            check=True,
            capture_output=True,
        )
        os.chmod(ca_key, 0o600)
        os.chmod(leaf_key, 0o600)
        valid = doctor_mod._check_mtls_and_auth(real_dir, [], None, [])
        assert valid.status == DoctorStatus.PASS
        assert valid.details["ca_verified"] is True

        os.chmod(leaf_key, 0o644)
        broad = doctor_mod._check_mtls_and_auth(real_dir, [], None, [])
        assert broad.status == DoctorStatus.WARN
        assert "chmod 600" in (broad.remediation or "")


def test_nvml_shim_checks_across_platforms(tmp_path: Path) -> None:
    """Verify NVML shim skip, missing lib, symbol drift, exact match, and smi -L failure."""
    mac = doctor_mod._check_nvml_shim(platform_name="darwin")
    assert len(mac) == 1 and mac[0].status == DoctorStatus.SKIP

    no_drv = doctor_mod._check_nvml_shim(platform_name="linux", real_nvml_override=None)
    assert len(no_drv) == 1 and no_drv[0].status == DoctorStatus.SKIP

    shim_dir = tmp_path / "nvml_shim"
    shim_dir.mkdir()
    real_nvml = tmp_path / "libnvidia-ml.so.1"
    real_nvml.write_bytes(b"real")

    missing = doctor_mod._check_nvml_shim(
        platform_name="linux",
        shim_dir_override=shim_dir,
        real_nvml_override=real_nvml,
    )
    assert missing[0].id == "nvml.shim_lib"
    assert missing[0].status == DoctorStatus.FAIL
    assert "./build.sh" in (missing[0].remediation or "")

    (shim_dir / "libnvidia-ml.so.1").write_bytes(b"shim")
    (shim_dir / "densor-smi").write_text("#!/bin/sh\n", encoding="utf-8")

    # Missing symbol drift -> FAIL.
    drift = doctor_mod._check_nvml_shim(
        platform_name="linux",
        shim_dir_override=shim_dir,
        real_nvml_override=real_nvml,
        symbol_lister=lambda p: {"nvmlInit_v2", "nvmlNewFunc"} if p == real_nvml else {"nvmlInit_v2"},
        smi_runner=lambda _p: subprocess.CompletedProcess([], 0, stdout="GPU 0: RTX 5070 Ti\n", stderr=""),
    )
    sym_drift = next(c for c in drift if c.id == "nvml.symbols")
    assert sym_drift.status == DoctorStatus.FAIL
    assert "nvmlNewFunc" in sym_drift.summary

    # Matching symbols + passing densor-smi -L -> all PASS.
    ok_checks = doctor_mod._check_nvml_shim(
        platform_name="linux",
        shim_dir_override=shim_dir,
        real_nvml_override=real_nvml,
        symbol_lister=lambda _p: {"nvmlInit_v2", "nvmlDeviceGetCount_v2"},
        smi_runner=lambda _p: subprocess.CompletedProcess([], 0, stdout="GPU 0: RTX 5070 Ti\nGPU 1: Densor\n", stderr=""),
    )
    assert all(c.status == DoctorStatus.PASS for c in ok_checks)

    # Failing densor-smi -L -> FAIL.
    bad_smi = doctor_mod._check_nvml_shim(
        platform_name="linux",
        shim_dir_override=shim_dir,
        real_nvml_override=real_nvml,
        symbol_lister=lambda _p: {"nvmlInit_v2"},
        smi_runner=lambda _p: subprocess.CompletedProcess([], 1, stdout="", stderr="NVML error"),
    )
    smi_chk = next(c for c in bad_smi if c.id == "nvml.densor_smi")
    assert smi_chk.status == DoctorStatus.FAIL


def test_doctor_cli_entrypoints_and_exit_codes() -> None:
    """Verify ``densor doctor``, ``densor-doctor``, ``--json``, and ``--strict`` exit codes."""
    runner = CliRunner()
    res_sub = runner.invoke(cli_mod.app, ["doctor", "--skip-network", "--json"])
    assert res_sub.exit_code == 0, res_sub.output
    data_sub = json.loads(res_sub.output)
    assert data_sub["ok"] is True

    res_direct = runner.invoke(doctor_mod.app, ["--skip-network", "--json"])
    assert res_direct.exit_code == 0, res_direct.output
    data_direct = json.loads(res_direct.output)
    assert data_direct["ok"] is True

    warn_report = doctor_mod.DoctorReport(
        checks=(
            doctor_mod.DoctorCheck(
                id="test.warn",
                category=DoctorCategory.ENVIRONMENT,
                title="Warn",
                status=DoctorStatus.WARN,
                summary="warning only",
            ),
        ),
        duration_ms=1.0,
        platform="test",
        python_version="3.12",
        torch_version="2.0",
        hostname="host",
    )
    assert warn_report.exit_code(strict=False) == 0
    assert warn_report.exit_code(strict=True) == 1

    fail_report = doctor_mod.DoctorReport(
        checks=(
            doctor_mod.DoctorCheck(
                id="test.fail",
                category=DoctorCategory.ENVIRONMENT,
                title="Fail",
                status=DoctorStatus.FAIL,
                summary="boom",
            ),
        ),
        duration_ms=1.0,
        platform="test",
        python_version="3.12",
        torch_version="2.0",
        hostname="host",
    )
    assert fail_report.exit_code(strict=False) == 1
    with mock.patch.object(doctor_mod, "doctor", return_value=fail_report):
        rc = doctor_mod.main(["--skip-network"])
    assert rc == 1

    # Confirm module-level timing stays fast under strict mocked-time bounds.
    t0 = time.perf_counter()
    assert cli_mod.main(["doctor", "--help"]) == 0
    assert (time.perf_counter() - t0) < 1.0
