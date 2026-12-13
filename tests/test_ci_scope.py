"""Tests for .github/scripts/ci-scope.sh path scoping rules."""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

SCOPE_SCRIPT = Path(__file__).resolve().parent.parent / ".github" / "scripts" / "ci-scope.sh"


def _run_scope(paths: list[str]) -> dict[str, str]:
    """Execute `.github/scripts/ci-scope.sh` with `paths` and parse `key=value` output lines.

    Args:
        paths: List of repository-relative file paths.

    Returns:
        Mapping of output keys (`tests`, `frontend`) to string values (`true`, `false`).
    """
    proc = subprocess.run(
        ["bash", str(SCOPE_SCRIPT)],
        input="\n".join(paths) + ("\n" if paths else ""),
        capture_output=True,
        text=True,
        check=True,
    )
    result: dict[str, str] = {}
    for line in proc.stdout.strip().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            result[k.strip()] = v.strip()
    return result


class CiScopeTests(unittest.TestCase):
    """Tests covering docs-only skip, Python/C++ scoping, and frontend CI triggers."""

    def test_docs_only_changes_skip_tests_and_frontend(self) -> None:
        """Verify documentation and workflow page edits skip both test and frontend jobs."""
        out = _run_scope([
            "README.md",
            "AGENTS.md",
            "docs/quickstart.html",
            "docs/index.html",
            "slides.html",
            "LICENSE",
            ".github/workflows/pages.yml",
        ])
        self.assertEqual(out, {"tests": "false", "frontend": "false"})

    def test_python_and_cpp_changes_skip_frontend(self) -> None:
        """Verify backend Python and C++ edits trigger tests while skipping frontend jobs."""
        self.assertEqual(
            _run_scope(["README.md", "densor/runtime.py"]),
            {"tests": "true", "frontend": "false"},
        )
        self.assertEqual(
            _run_scope(["csrc/densor_backend.cpp"]),
            {"tests": "true", "frontend": "false"},
        )

    def test_frontend_and_schema_changes_run_frontend(self) -> None:
        """Verify frontend, schema, static bundle, and CI workflow changes trigger frontend jobs."""
        self.assertEqual(
            _run_scope(["frontend/src/App.tsx"]),
            {"tests": "true", "frontend": "true"},
        )
        self.assertEqual(
            _run_scope(["densor/dashboard/schemas.py"]),
            {"tests": "true", "frontend": "true"},
        )
        self.assertEqual(
            _run_scope(["densor/dashboard/static/index.html"]),
            {"tests": "true", "frontend": "true"},
        )
        self.assertEqual(
            _run_scope(["scripts/export_dashboard_schema.py"]),
            {"tests": "true", "frontend": "true"},
        )
        self.assertEqual(
            _run_scope([".github/workflows/ci.yml"]),
            {"tests": "true", "frontend": "true"},
        )

    def test_empty_input_runs_all(self) -> None:
        """Verify empty changed-file input triggers both tests and frontend CI jobs."""
        self.assertEqual(_run_scope([]), {"tests": "true", "frontend": "true"})


if __name__ == "__main__":
    unittest.main()
