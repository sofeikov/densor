"""Tests and pytest/unittest integration for densor.judge."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

import torch

from densor.enums import Backend, RpcCommand, UnaryOp
from densor.judge import (
    EXIT_FAILED,
    EXIT_OK,
    SHARD_LEAK,
    WRONG_RESULT,
    LocalCluster,
    assert_no_leaks,
    capture_leak_baseline,
    run_judge,
)
from densor.judge import main as judge_main
from densor.judge.eviction import run_eviction_suite


def _free_port() -> int:
    """Return an available ephemeral TCP port on loopback."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_tcp(host: str, port: int, timeout: float = 10.0) -> None:
    """Poll until a TCP connection succeeds or ``timeout`` expires."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for {host}:{port}")


class JudgeSuiteTests(unittest.TestCase):
    """Integration tests covering ``densor.judge`` suites, leak checks, and CLI outputs."""

    def test_single_worker_judge_passes_with_zero_leaks(self) -> None:
        """Verify quick judge run on 1 worker passes without leaks."""
        report = run_judge(
            suites=("ops", "autograd", "eviction"),
            force_local=True,
            num_workers=1,
            device=Backend.AUTO,
            seed=101,
            fuzz_cases=4,
            quick=True,
            eviction_budget="1MiB",
        )
        self.assertTrue(report.ok, [r.to_dict() for r in report.results if not r.ok])
        self.assertGreater(len(report.results), 20)
        self.assertEqual(len(report.cluster_info), 1)

    def test_two_worker_heterogeneous_judge_passes_with_zero_leaks(self) -> None:
        """Verify quick judge run on 2 workers passes without leaks."""
        report = run_judge(
            suites=("ops", "autograd", "eviction"),
            force_local=True,
            num_workers=2,
            device=Backend.AUTO,
            seed=202,
            fuzz_cases=4,
            quick=True,
            eviction_budget="1MiB",
        )
        self.assertTrue(report.ok, [r.to_dict() for r in report.results if not r.ok])
        self.assertEqual(len(report.cluster_info), 2)

    def test_forced_eviction_triggers_dma_and_frees_all_tiers(self) -> None:
        """Verify constrained VRAM budget forces Tier-1 eviction and cleans up shards."""
        with LocalCluster(num_workers=2, device=Backend.CPU, vram_budget=1024 * 1024) as lc:
            results = run_eviction_suite(budget_spec="1MiB", quick=True)
            self.assertEqual(len(results), 3)
            for res in results:
                self.assertTrue(res.ok, res.to_dict())
            total_ev = sum(int(r.meta.get("evictions", 0)) for r in results)
            total_pr = sum(int(r.meta.get("promotions", 0)) for r in results)
            total_t01 = sum(int(r.meta.get("t0_to_t1_bytes", 0)) for r in results)
            total_t10 = sum(int(r.meta.get("t1_to_t0_bytes", 0)) for r in results)
            self.assertGreater(total_ev, 0)
            self.assertGreater(total_pr, 0)
            self.assertGreater(total_t01, 0)
            self.assertGreater(total_t10, 0)

            for w in lc.workers:
                info = w._info()
                self.assertEqual(info["num_shards"], 0)
                self.assertEqual(info["shard_bytes"], 0)
                self.assertEqual(info["tier0_used"], 0)
                self.assertEqual(info["tier1_used"], 0)

    def test_subprocess_worker_vram_budget_and_cli_json_end_to_end(self) -> None:
        """Verify ``densor.judge`` CLI connects to subprocess workers and emits valid JSON."""
        port0 = _free_port()
        port1 = _free_port()
        procs = [
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "densor.worker",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port0),
                    "--device",
                    Backend.CPU,
                    "--name",
                    "sub-cpu-0",
                    "--vram-budget",
                    "1MiB",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ),
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "densor.worker",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port1),
                    "--device",
                    Backend.CPU,
                    "--name",
                    "sub-cpu-1",
                    "--vram-budget",
                    "1MiB",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ),
        ]
        try:
            _wait_tcp("127.0.0.1", port0)
            _wait_tcp("127.0.0.1", port1)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "densor.judge",
                    "--workers",
                    f"sub-cpu-0=127.0.0.1:{port0},sub-cpu-1=127.0.0.1:{port1}",
                    "--suite",
                    "eviction",
                    "--quick",
                    "--json",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["failed"], 0)
            ev_suite = next(s for s in payload["suites"] if s["name"] == "eviction")
            self.assertGreater(ev_suite["meta"]["evictions"], 0)
            self.assertGreater(ev_suite["meta"]["promotions"], 0)
        finally:
            for p in procs:
                p.terminate()
            codes: list[int | None] = []
            for p in procs:
                try:
                    codes.append(p.wait(timeout=8))
                except subprocess.TimeoutExpired:
                    p.kill()
                    codes.append(None)
        self.assertEqual(codes, [0, 0])

    def test_fails_loudly_on_numerical_mismatch(self) -> None:
        """Verify judge flags numerical output mismatches as ``WRONG_RESULT``."""
        with LocalCluster(num_workers=1, device=Backend.CPU) as lc:
            orig_handle = lc.workers[0].handle

            def _corrupt_relu(req: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
                resp, resp_payload = orig_handle(req, payload)
                if req.get("cmd") == RpcCommand.UNARY and req.get("op") == UnaryOp.RELU:
                    out_id = int(req["out_id"])
                    with lc.workers[0].lock:
                        lc.workers[0].shards[out_id].add_(42.0)
                return resp, resp_payload

            lc.workers[0].handle = _corrupt_relu  # type: ignore[method-assign]
            ep = f"{lc.endpoints[0]['name']}={lc.endpoints[0]['host']}:{lc.endpoints[0]['port']}"
            rc = judge_main(["--workers", ep, "--suite", "ops", "--case", "ops/unary/relu", "--quick"])
            self.assertEqual(rc, EXIT_FAILED)

            report = run_judge(
                suites=("ops",),
                endpoints=lc.endpoints,
                case_filter="ops/unary/relu",
                quick=True,
                seed=7,
            )
            self.assertFalse(report.ok)
            self.assertEqual(len(report.results), 1)
            self.assertIsNotNone(report.results[0].failure)
            assert report.results[0].failure is not None
            self.assertEqual(report.results[0].failure.category, WRONG_RESULT)

    def test_fails_loudly_on_shard_leak(self) -> None:
        """Verify judge flags lingering shards as ``SHARD_LEAK`` and fails CLI exit code."""
        with LocalCluster(num_workers=1, device=Backend.CPU) as lc:
            baseline = capture_leak_baseline()
            leaked_tensor = torch.ones((4, 4), device="densor:0")
            leak = assert_no_leaks(baseline)
            self.assertIsNotNone(leak)
            assert leak is not None
            self.assertEqual(leak.category, SHARD_LEAK)
            del leaked_tensor
            self.assertIsNone(assert_no_leaks(baseline))

            # Also verify CLI returns EXIT_FAILED when an orphan shard leaks on a worker
            orig_handle = lc.workers[0].handle

            def _leak_shard_on_unary(req: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
                resp, resp_payload = orig_handle(req, payload)
                if req.get("cmd") == RpcCommand.UNARY:
                    with lc.workers[0].lock:
                        lc.workers[0].shards[999999] = torch.zeros((8, 8))
                return resp, resp_payload

            lc.workers[0].handle = _leak_shard_on_unary  # type: ignore[method-assign]
            ep = f"{lc.endpoints[0]['name']}={lc.endpoints[0]['host']}:{lc.endpoints[0]['port']}"
            rc = judge_main(["--workers", ep, "--suite", "ops", "--case", "ops/unary/neg", "--quick"])
            self.assertEqual(rc, EXIT_FAILED)

    def test_cli_help_and_json_file_output(self) -> None:
        """Verify ``--help`` output and ``--json <path>`` report file creation."""
        help_proc = subprocess.run(
            [sys.executable, "-m", "densor.judge", "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(help_proc.returncode, 0)
        self.assertIn("--eviction-budget", help_proc.stdout)
        self.assertIn("--fuzz-cases", help_proc.stdout)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "judge_report.json"
            rc = judge_main(
                [
                    "--local",
                    "--num-workers",
                    "1",
                    "--device",
                    Backend.CPU,
                    "--suite",
                    "ops",
                    "--case",
                    "ops/copy_cast_equal_item",
                    "--seed",
                    "42",
                    "--json",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, EXIT_OK)
            data = json.loads(out_path.read_text())
            self.assertTrue(data["ok"])
            self.assertEqual(data["seed"], 42)
            self.assertEqual(data["passed"], 1)

    def test_runtime_edge_case_regressions(self) -> None:
        """Verify reduction, dtype promotion, scalar resize, and integer matmul edge cases."""
        with LocalCluster(num_workers=2, device=Backend.AUTO):
            baseline = capture_leak_baseline()

            def _checks() -> None:
                # 1. Multi-dim reduction across dim 0 with keepdim=False and empty dim=[] with keepdim=True
                x = torch.randn(7, 4, 5)
                xd = x.to("densor:0")
                self.assertTrue(torch.allclose(xd.sum(dim=[0, 2]).cpu(), x.sum(dim=[0, 2]), atol=1e-4, rtol=1e-4))
                self.assertEqual(tuple(xd.sum(dim=[], keepdim=True).shape), (1, 1, 1))
                self.assertTrue(
                    torch.allclose(
                        xd.sum(dim=[], keepdim=True).cpu(),
                        x.sum(dim=[], keepdim=True),
                        atol=1e-4,
                        rtol=1e-4,
                    )
                )

                # 2. ScalarType int enum + float64 sum on MPS+CPU
                s64_c = x.sum(dim=[0, 2], dtype=torch.float64)
                s64_d = xd.sum(dim=[0, 2], dtype=torch.float64)
                self.assertEqual(s64_d.dtype, torch.float64)
                self.assertTrue(torch.allclose(s64_d.cpu(), s64_c, atol=1e-10, rtol=1e-10))

                # 3. Higher-rank 1-element broadcast
                a = torch.randn(5, 4)
                b = torch.tensor([[[2.0]]])
                res_d = a.to("densor:0") + b.to("densor:0")
                self.assertEqual(tuple(res_d.shape), (1, 5, 4))
                self.assertTrue(torch.allclose(res_d.cpu(), a + b))

                # 4. C++ densor_resize_ rebinding on aten::relu.out(scalar_0d, out=empty_0)
                sc = torch.tensor(1.5)
                out_d = torch.empty((0,), dtype=torch.float32, device="densor:0")
                ret = torch.ops.aten.relu.out(sc.to("densor:0"), out=out_d)
                self.assertIs(ret, out_d)
                self.assertEqual(tuple(out_d.shape), ())
                self.assertTrue(torch.allclose(out_d.cpu(), torch.relu(sc)))

                # 5. int64/bool dtype promotions & integer mm fallback
                xi = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64)
                xid = xi.to("densor:0")
                self.assertEqual(torch.exp(xid).dtype, torch.float32)
                self.assertTrue(torch.allclose(torch.exp(xid).cpu(), torch.exp(xi)))
                self.assertEqual((xid / 2).dtype, torch.float32)
                self.assertTrue(torch.allclose((xid / 2).cpu(), xi / 2))
                self.assertEqual((xid + 1.5).dtype, torch.float32)
                self.assertTrue(torch.allclose((xid + 1.5).cpu(), xi + 1.5))

                mi_a = torch.randint(-3, 4, (5, 3), dtype=torch.int64)
                mi_b = torch.randint(-3, 4, (3, 4), dtype=torch.int64)
                self.assertTrue(torch.equal(torch.mm(mi_a.to("densor:0"), mi_b.to("densor:0")).cpu(), torch.mm(mi_a, mi_b)))

            _checks()
            self.assertIsNone(assert_no_leaks(baseline))


if __name__ == "__main__":
    unittest.main()
