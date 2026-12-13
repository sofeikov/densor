"""Tests for .github/scripts/ci-scope.sh path scoping rules."""

from __future__ import annotations

from pathlib import Path
import subprocess
import unittest

SCOPE_SCRIPT = Path(__file__).resolve().parent.parent / ".github" / "scripts" / "ci-scope.sh"


def _run_scope(paths: list[str]) -> str:
    proc = subprocess.run(
        ["bash", str(SCOPE_SCRIPT)],
        input="\n".join(paths) + ("\n" if paths else ""),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


class CiScopeTests(unittest.TestCase):
    def test_docs_only_changes_skip_tests(self) -> None:
        out = _run_scope([
            "README.md",
            "AGENTS.md",
            "docs/quickstart.html",
            "docs/index.html",
            "slides.html",
            "LICENSE",
            ".github/workflows/pages.yml",
        ])
        self.assertEqual(out, "tests=false")

    def test_code_and_mixed_changes_run_tests(self) -> None:
        self.assertEqual(_run_scope(["README.md", "densor/runtime.py"]), "tests=true")
        self.assertEqual(_run_scope(["csrc/densor_backend.cpp"]), "tests=true")
        self.assertEqual(_run_scope([".github/workflows/ci.yml"]), "tests=true")

    def test_empty_input_runs_tests(self) -> None:
        self.assertEqual(_run_scope([]), "tests=true")


if __name__ == "__main__":
    unittest.main()
