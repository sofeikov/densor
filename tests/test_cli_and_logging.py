"""Tests for Typer CLI interfaces, structured logging, and AST code-quality guardrails."""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import logging
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest import mock

import pytest
import torch
import typer

import densor
from densor import cli_utils, device_module, logging_utils, smi
from densor.dashboard import app as dashboard_app
from densor.enums import Backend, RpcCommand
from densor.judge import cli as judge_cli
from densor.worker import DensorWorker
from densor.worker import main as worker_main

REPO_ROOT = Path(__file__).resolve().parent.parent


def _iter_source_files() -> list[Path]:
    """Collect all Python source files under ``densor/``, ``nvml_shim/``, and ``scripts/``.

    Returns:
        Sorted list of Python source file paths.
    """
    files: list[Path] = []
    for folder in ("densor", "nvml_shim", "scripts"):
        root = REPO_ROOT / folder
        if root.exists():
            files.extend(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)
    return sorted(files)


def _load_module_from_path(module_name: str, path: Path) -> ModuleType:
    """Dynamically load a standalone Python script module from ``path``.

    Args:
        module_name: Name to register in ``sys.modules``.
        path: Filesystem path to the Python file.

    Returns:
        Loaded module object.
    """
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_no_argparse_imports_in_repo_sources() -> None:
    """Ensure ``argparse`` is never imported anywhere in ``densor/``, ``nvml_shim/``, or ``scripts/``."""
    offenders: list[str] = []
    for path in _iter_source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(alias.name == "argparse" or alias.name.startswith("argparse.") for alias in node.names):
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and (node.module == "argparse" or node.module.startswith("argparse.")):
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert not offenders, f"Found forbidden argparse imports: {offenders}"


def test_all_functions_and_methods_have_docstrings_and_annotations() -> None:
    """Ensure every function, method, and helper under ``densor/``, ``nvml_shim/``, and ``scripts/`` has docstrings and full annotations."""
    missing_docs: list[str] = []
    missing_anns: list[str] = []

    def _visit(node: ast.AST, rel: Path, *, is_class_body: bool = False) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                if ast.get_docstring(child) is None:
                    missing_docs.append(f"{rel}:{child.lineno} class {child.name}")
                _visit(child, rel, is_class_body=True)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if ast.get_docstring(child) is None:
                    missing_docs.append(f"{rel}:{child.lineno} def {child.name}")
                pos_args = list(child.args.posonlyargs) + list(child.args.args)
                for idx, arg in enumerate(pos_args):
                    if is_class_body and idx == 0 and arg.arg in ("self", "cls"):
                        continue
                    if arg.annotation is None:
                        missing_anns.append(f"{rel}:{child.lineno} {child.name} param {arg.arg}")
                for arg in child.args.kwonlyargs:
                    if arg.annotation is None:
                        missing_anns.append(f"{rel}:{child.lineno} {child.name} kwarg {arg.arg}")
                if child.args.vararg is not None and child.args.vararg.annotation is None:
                    missing_anns.append(f"{rel}:{child.lineno} {child.name} *{child.args.vararg.arg}")
                if child.args.kwarg is not None and child.args.kwarg.annotation is None:
                    missing_anns.append(f"{rel}:{child.lineno} {child.name} **{child.args.kwarg.arg}")
                if child.returns is None:
                    missing_anns.append(f"{rel}:{child.lineno} {child.name} -> return")
                _visit(child, rel, is_class_body=False)

    for path in _iter_source_files():
        rel = path.relative_to(REPO_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        _visit(tree, rel)

    assert not missing_docs, f"Missing docstrings: {missing_docs}"
    assert not missing_anns, f"Missing annotations: {missing_anns}"


def test_all_class_init_attributes_are_annotated() -> None:
    """Ensure every ``self.<attr>`` assigned inside ``__init__`` is explicitly type-annotated."""
    unannotated: list[str] = []

    for path in _iter_source_files():
        rel = path.relative_to(REPO_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for cls_node in ast.walk(tree):
            if not isinstance(cls_node, ast.ClassDef):
                continue
            class_annotated: set[str] = {
                stmt.target.id
                for stmt in cls_node.body
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
            }
            for stmt in cls_node.body:
                if not (isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "__init__"):
                    continue
                init_annotated: set[str] = set(class_annotated)
                for node in ast.walk(stmt):
                    if (
                        isinstance(node, ast.AnnAssign)
                        and isinstance(node.target, ast.Attribute)
                        and isinstance(node.target.value, ast.Name)
                        and node.target.value.id == "self"
                    ):
                        init_annotated.add(node.target.attr)
                for node in ast.walk(stmt):
                    if isinstance(node, ast.Assign):
                        for target in node.targets:
                            if (
                                isinstance(target, ast.Attribute)
                                and isinstance(target.value, ast.Name)
                                and target.value.id == "self"
                                and target.attr not in init_annotated
                            ):
                                unannotated.append(f"{rel}:{node.lineno} {cls_node.name}.{target.attr}")

    assert not unannotated, f"Unannotated __init__ attributes: {unannotated}"


def test_no_bare_print_calls_in_repo_sources() -> None:
    """Ensure bare ``print(...)`` calls are absent across ``densor/``, ``nvml_shim/``, and ``scripts/``."""
    offenders: list[str] = []
    for path in _iter_source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert not offenders, f"Found forbidden bare print() calls: {offenders}"


def test_resolve_log_level_variants() -> None:
    """Verify explicit, env-var, numeric, and invalid inputs to ``resolve_log_level``."""
    assert logging_utils.resolve_log_level("debug") == logging.DEBUG
    assert logging_utils.resolve_log_level("WARNING") == logging.WARNING
    assert logging_utils.resolve_log_level("warn") == logging.WARNING
    assert logging_utils.resolve_log_level(logging.ERROR) == logging.ERROR

    with mock.patch.dict(os.environ, {"DENSOR_LOG_LEVEL": "debug"}, clear=False):
        assert logging_utils.resolve_log_level() == logging.DEBUG
    with mock.patch.dict(os.environ, {"DENSOR_LOG_LEVEL": ""}, clear=False):
        assert logging_utils.resolve_log_level(default=logging.WARNING) == logging.WARNING

    with pytest.raises(ValueError, match="Invalid log level"):
        logging_utils.resolve_log_level("not-a-level")
    with pytest.raises(ValueError, match="Invalid log level"):
        logging_utils.resolve_log_level(True)


def test_configure_logging_is_idempotent_and_uses_stderr(caplog: pytest.LogCaptureFixture) -> None:
    """Verify ``configure_logging`` avoids duplicate handlers, writes to stderr, and propagates."""
    logger_name = "densor.test_configure_logging"
    test_logger = logging.getLogger(logger_name)
    test_logger.handlers.clear()
    try:
        buf1 = io.StringIO()
        buf2 = io.StringIO()
        with contextlib.redirect_stderr(buf1):
            configured = logging_utils.configure_logging("INFO", logger_name=logger_name)
            assert configured is test_logger
            assert sum(isinstance(h, logging_utils._DensorStreamHandler) for h in configured.handlers) == 1
            logging_utils.configure_logging("DEBUG", stream=buf2, logger_name=logger_name)
            assert sum(isinstance(h, logging_utils._DensorStreamHandler) for h in configured.handlers) == 1
            with caplog.at_level(logging.DEBUG, logger=logger_name):
                configured.debug("structured-debug-line")

        assert "structured-debug-line" in buf2.getvalue()
        assert "structured-debug-line" not in buf1.getvalue()
        assert any(rec.message == "structured-debug-line" for rec in caplog.records)
    finally:
        for handler in list(test_logger.handlers):
            test_logger.removeHandler(handler)
            handler.close()


def test_print_status_and_profiler_use_logging_and_custom_stream(caplog: pytest.LogCaptureFixture) -> None:
    """Verify ``densor.print_status`` logs and ``densor.profile`` respects ``stream`` vs logging."""
    fake_infos = [
        {
            "name": "node-0",
            "backend": Backend.CPU,
            "device_name": "CPU",
            "used_vram": 1024 * 1024,
            "total_vram": 8 * 1024 * 1024,
            "torch_allocated": 512 * 1024,
            "num_shards": 1,
        }
    ]
    with mock.patch.object(device_module, "cluster_info", return_value=fake_infos):
        with caplog.at_level(logging.INFO, logger=device_module.__name__):
            densor.print_status()
    assert any("Densor Unified Device (densor:0)" in rec.message for rec in caplog.records)
    assert any("node-0" in rec.message for rec in caplog.records)

    # Profiler writes directly to custom stream when supplied
    custom_stream = io.StringIO()
    with mock.patch.object(densor.RUNTIME, "_cluster", None):
        with densor.profile(print_summary=True, stream=custom_stream, sync=False):
            pass
    assert "densor.profile" in custom_stream.getvalue()

    # Profiler logs via structured logger when stream is None
    caplog.clear()
    with mock.patch.object(densor.RUNTIME, "_cluster", None):
        with caplog.at_level(logging.INFO, logger="densor.profiler"):
            with densor.profile(print_summary=True, stream=None, sync=False):
                pass
    assert any("densor.profile" in rec.message for rec in caplog.records)


def test_worker_reap_logs_at_info(caplog: pytest.LogCaptureFixture) -> None:
    """Verify ``DensorWorker.reap_expired_sessions`` emits an ``INFO`` log record."""
    worker = DensorWorker(name="log-test-worker", device=torch.device(Backend.CPU))
    try:
        worker.handle(
            {"cmd": RpcCommand.REGISTER_SESSION, "session_id": "sess-1", "lease_ttl_s": 5.0},
            b"",
        )
        worker.handle(
            {"cmd": RpcCommand.ALLOC_EMPTY, "shard_id": 1, "shape": [4, 4], "dtype": "float32", "session_id": "sess-1"},
            b"",
        )
        with caplog.at_level(logging.INFO, logger="densor.worker"):
            res = worker.reap_expired_sessions(now_mono=1e18)
        assert res["reaped_sessions"] == 1
        assert res["freed_shards"] == 1
        assert any("reaped 1 expired session(s)" in rec.message for rec in caplog.records)
    finally:
        worker.close()


def test_typer_help_across_all_clis() -> None:
    """Verify ``--help`` works cleanly via Typer across all repository CLIs."""
    # densor.worker
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert worker_main(["--help"]) == 0
    assert "--vram-budget" in buf.getvalue()
    assert "--log-level" in buf.getvalue()

    # densor.smi (root and watch subcommand)
    for argv, expected in ((["--help"], "watch"), (["watch", "--help"], "--no-clear")):
        buf = io.StringIO()
        with mock.patch.object(smi, "can_use_nvml_shim", return_value=None), contextlib.redirect_stdout(buf):
            assert smi.main(argv) == 0
        assert expected in buf.getvalue()

    # densor.dashboard
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        with pytest.raises(SystemExit) as exc_info:
            dashboard_app.main(["--help"])
    assert exc_info.value.code == 0
    assert "--enable-probe / --no-probe" in buf.getvalue()

    # densor.judge
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert judge_cli.main(["--help"]) == 0
    assert "--json-out" in buf.getvalue()
    assert "--log-level" in buf.getvalue()

    # nvml_shim/state_updater.py
    state_updater = _load_module_from_path("densor_test_state_updater", REPO_ROOT / "nvml_shim" / "state_updater.py")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert state_updater.main(["--help"]) == 0
    assert "--interval" in buf.getvalue()

    # scripts/prove_allocation.py
    prove_mod = _load_module_from_path("densor_test_prove_allocation", REPO_ROOT / "scripts" / "prove_allocation.py")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert prove_mod.main(["--help"]) == 0
    assert "--remote-smi-host" in buf.getvalue()


def test_smi_typer_validation_and_root_before_watch(tmp_path: Path) -> None:
    """Verify ``densor-smi`` rejects invalid bounds and supports options before ``watch``."""
    err_buf = io.StringIO()
    with mock.patch.object(smi, "can_use_nvml_shim", return_value=None), contextlib.redirect_stderr(err_buf):
        assert smi.main(["--count", "0"]) == 2
        assert smi.main(["-l", "-1"]) == 2

    state_file = tmp_path / "state.json"
    state_file.write_text(
        json.dumps({"total_bytes": 1024 * 1024 * 1024, "used_bytes": 0, "util_gpu": 0, "workers": []}),
        encoding="utf-8",
    )
    out_buf = io.StringIO()
    with mock.patch.object(smi, "can_use_nvml_shim", return_value=None), contextlib.redirect_stdout(out_buf):
        rc = smi.main(["--state-file", str(state_file), "--count", "2", "--json", "watch", "0.01"])
    assert rc == 0
    rows = [json.loads(line) for line in out_buf.getvalue().strip().splitlines()]
    assert len(rows) == 2


def test_dashboard_enable_probe_tristate_and_judge_json_normalization() -> None:
    """Verify tri-state ``--enable-probe/--no-probe`` and ``densor-judge --json`` normalization."""
    captured: list[bool | None] = []

    class _FakeServer:
        url = "http://127.0.0.1:7700"

        class _State:
            enable_probe = True

        state = _State()

        def wait(self) -> None:
            """Return immediately in tests."""

        def stop(self) -> None:
            """Return immediately in tests."""

    def _fake_serve(**kwargs: Any) -> _FakeServer:
        captured.append(kwargs.get("enable_probe"))
        return _FakeServer()

    with mock.patch.object(dashboard_app, "serve_dashboard", side_effect=_fake_serve):
        assert dashboard_app.main([]) == 0
        assert dashboard_app.main(["--enable-probe"]) == 0
        assert dashboard_app.main(["--no-probe"]) == 0
    assert captured == [None, True, False]

    assert judge_cli._normalize_judge_argv(["--json"]) == ["--json"]
    assert judge_cli._normalize_judge_argv(["--json", "-"]) == ["--json"]
    assert judge_cli._normalize_judge_argv(["--json", "--quick"]) == ["--json", "--quick"]
    assert judge_cli._normalize_judge_argv(["--json", "out.json"]) == ["--json-out", "out.json"]
    assert judge_cli._normalize_judge_argv(["--json=-"]) == ["--json"]
    assert judge_cli._normalize_judge_argv(["--json=out.json"]) == ["--json-out=out.json"]
    assert judge_cli._normalize_judge_argv(["--json-out", "out.json"]) == ["--json-out", "out.json"]


def test_run_typer_cli_propagates_exit_codes() -> None:
    """Verify ``run_typer_cli`` and ``judge_cli.main`` preserve non-zero ``typer.Exit`` codes."""
    exit_app = typer.Typer(add_completion=False, rich_markup_mode=None)

    @exit_app.command()
    def _fail() -> None:
        """Exit with status 1."""
        raise typer.Exit(code=1)

    assert cli_utils.run_typer_cli(exit_app, argv=[], prog_name="exit-test") == 1
    assert judge_cli.main(["--suite", "invalid-suite"]) == judge_cli.EXIT_ERROR
