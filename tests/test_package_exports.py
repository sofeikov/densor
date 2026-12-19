"""Regression tests for the ``densor.runtime`` and ``densor.worker`` package splits."""

from __future__ import annotations

import importlib.util
import unittest
from unittest import mock

import torch
from typer.testing import CliRunner

import densor
import densor.runtime as runtime_pkg
import densor.worker as worker_pkg
from densor.enums import Backend
from densor.runtime import RUNTIME, DensorRuntime
from densor.worker import DensorWorker


class PackageExportsTests(unittest.TestCase):
    """Verify backward-compatible exports, CLI entrypoint, and monkeypatch routing."""

    def test_runtime_and_worker_are_packages_with_all_exports(self) -> None:
        """Verify both modules are packages and every name in ``__all__`` resolves."""
        self.assertTrue(hasattr(runtime_pkg, "__path__"))
        self.assertTrue(hasattr(worker_pkg, "__path__"))
        self.assertIsInstance(RUNTIME, DensorRuntime)
        self.assertIs(densor.RUNTIME, RUNTIME)

        for name in runtime_pkg.__all__:
            self.assertTrue(hasattr(runtime_pkg, name), f"Missing densor.runtime.{name}")
        for name in worker_pkg.__all__:
            self.assertTrue(hasattr(worker_pkg, name), f"Missing densor.worker.{name}")

    def test_worker_module_main_and_cli_help(self) -> None:
        """Verify ``python -m densor.worker`` spec and Typer CLI ``--help`` work."""
        spec = importlib.util.find_spec("densor.worker.__main__")
        self.assertIsNotNone(spec)

        runner = CliRunner()
        result = runner.invoke(worker_pkg.app, ["--help"])
        self.assertEqual(result.exit_code, 0)

    def test_worker_monkeypatch_routes_through_package_namespace(self) -> None:
        """Verify patching ``densor.worker._query_host_ram`` intercepts worker init and telemetry."""
        fake_ram = (3 * 1024 * 1024 * 1024, 16 * 1024 * 1024 * 1024)
        with mock.patch("densor.worker._query_host_ram", return_value=fake_ram) as patched:
            worker = DensorWorker(name="cpu-export-test", device=torch.device(Backend.CPU))
            try:
                info = worker._info()
            finally:
                worker.close()
        self.assertGreaterEqual(patched.call_count, 2)
        self.assertEqual(info["host_ram_total"], fake_ram[1])
        self.assertEqual(info["host_ram_used"], fake_ram[0])

    def test_runtime_monkeypatch_routes_through_package_namespace(self) -> None:
        """Verify patching ``densor.runtime._resolve_cpu_op`` intercepts ``_cpu_fallback``."""
        sentinel_called: list[str] = []
        real_relu = torch.ops.aten.relu.default

        class _FakeRelu:
            _schema = real_relu._schema

            def __call__(self, x: torch.Tensor) -> torch.Tensor:
                sentinel_called.append("called")
                return x + 1.0

        runtime = DensorRuntime()
        src = torch.tensor([1.0, 2.0])
        with (
            mock.patch.object(runtime_pkg, "_resolve_cpu_op", return_value=_FakeRelu()) as patched,
            mock.patch.object(runtime, "_wrap_cpu_tensor", side_effect=lambda t: t),
        ):
            out = runtime._cpu_fallback("aten::relu", "", (src,), None)
        patched.assert_called_once_with("aten::relu", "")
        self.assertEqual(sentinel_called, ["called"])
        torch.testing.assert_close(out, torch.tensor([2.0, 3.0]))


if __name__ == "__main__":
    unittest.main()
