# Densor Project Rules

## GitHub Pages Documentation Rule

Every time a user-facing change is made in this repository—including CLI commands or flags, Python APIs, installation or build steps, monitoring tools (such as `densor-smi`), cluster scripts, architecture changes, or observable runtime behavior—you **must** update the corresponding GitHub Pages documentation under `docs/` (deployed automatically from `docs/` by `.github/workflows/pages.yml`) alongside `README.md` in the same PR.

### GitHub Pages Map

- `docs/index.html` — Landing page overview, hero examples, and feature cards.
- `docs/quickstart.html` — Installation, build commands, cluster launch, CLI reference, and Python API reference.
- `docs/nvml-shim.html` — Linux NVML `nvidia-smi` shim internals and cross-platform `densor-smi` CLI usage.
- `docs/architecture.html` — `PrivateUse1` C++ backend, runtime sharding, transport, and execution design.
- `docs/proof.html` — Measured benchmarks and live allocation proof.
- `docs/slides.html` — 5-slide deck (update when core narrative or capabilities change).

## CI/CD Speed & Test Efficiency Rules

Treat CI wall time as a first-class engineering constraint. Every PR and push to `main` runs through `.github/workflows/ci.yml`, `.github/actions/setup-densor/action.yml`, and `.github/workflows/pick-runner.yml` (which routes macOS jobs to the self-hosted Apple Silicon `densor-mac` runners when online and `RUNNER_STATUS_TOKEN` is configured, falling back to `macos-latest` otherwise).

### 1. Wall-time budgets & profiling
- **Target budgets**:
  - Docs-only changes (`.md`, `docs/`, `slides.html`, `LICENSE`, `pages.yml`): `< 10 s` (skipped via `.github/scripts/ci-scope.sh`).
  - Python-only PRs (cached `densor._C`): `< 45 s` on hosted runners, `< 25 s` on `densor-mac`.
  - `csrc/` or `setup.py` changes (cold `densor._C` build): `< 60 s`.
- Inspect `pytest --durations=10` in CI job logs before merging any PR that adds or modifies tests. Investigate and trim any new test exceeding ~2–3 s.

### 2. Write parallel-safe tests (`pytest -n auto` / `-n 3`)
- CI runs `tests/` in parallel (`pytest -n auto` on Linux, `pytest -n 3` on macOS) split across `*-unit` and `*-judge` jobs.
- **Never** hardcode TCP ports, fixed `/tmp` filenames, or shared `~/.densor` paths; always bind `("127.0.0.1", 0)` and use `tempfile.TemporaryDirectory` / `tmp_path`.
- Keep tests process-isolated and stateless: reset `densor.RUNTIME` in `setUp`/`tearDown` when mutating cluster state.
- Prefer in-process `LocalCluster` / `DensorWorker` instances over spawning cold `python -c "import torch ..."` subprocesses (~0.8–1.5 s each) unless specifically testing CLI entry points or `SIGKILL` crash reaping.

### 3. Avoid sleeps, GC churn, and oversized stress loops
- Never put long `time.sleep(...)` calls in tests. For lease/heartbeat/reap tests, use short TTLs (`<= 0.6 s`) and tight reap intervals (`0.03 s`) with generous upper-bound poll deadlines.
- Never call `gc.collect()` unconditionally inside per-case loops (as in `densor/judge/leaks.py`: check `len(densor.RUNTIME._storages)` after `sweep_freed()` first, and only invoke `gc.collect()` if storages remain).
- Keep eviction stress budgets minimal (e.g., `1MiB`) so forced Tier-0 ↔ Tier-1 DMA triggers quickly without multi-second CPU/GPU compute.

### 4. No duplicate test execution in CI
- Do not run full `densor.judge` suites inside CLI smoke-test steps when `tests/test_judge.py` already executes them; smoke steps should only verify CLI argument parsing and a single fast case (e.g., `--case ops/unary/relu --quick`) in parallel subshells.

### 5. Protect the `densor._C` extension cache & build speed
- `setup.py` pins single-arch `ARCHFLAGS` on macOS, passes `-g0` unless `DENSOR_BUILD_DEBUG=1`, and supports `DENSOR_SKIP_EXT_BUILD=1` for editable metadata/script installs without recompiling C++.
- Never run `setup.py build_ext --inplace` followed by `pip install -e .` without `DENSOR_SKIP_EXT_BUILD=1` (that compiles `densor._C` twice).
- Avoid gratuitous edits to `csrc/densor_backend.cpp` or `setup.py`, which invalidate the cached `densor._C*.so` binary across all CI runners.

### 6. Scoping, self-hosted Mac concurrency, and security
- When adding new top-level directories, keep `.github/scripts/ci-scope.sh` accurate so docs-only PRs continue skipping build/test jobs.
- Keep macOS CI bounded to at most 2 concurrent jobs (`macos-unit` and `macos-judge`) with `-n 3` workers each so the 10-core `densor-mac` host and MPS GPU are never oversubscribed.
- Never route pull requests from forks or release tags onto `densor-mac` (enforced by `.github/workflows/pick-runner.yml`).
