# Densor Project Rules

## Design-Doc-First Workflow

For any non-trivial feature, architectural change, or GitHub issue implementation in this repository, write the design document **first** and then implement it in the **same PR**, unless explicitly instructed otherwise.

- **Location & naming:** Place design documents under `docs/design/<issue-or-slug>.md` (for example `docs/design/0003-async-dispatch-and-batching.md`) and commit the design document as the initial commit on the feature branch before writing implementation code.
- **Required contents:** Cover problem/motivation, wire/API/runtime design, concurrency and error-propagation invariants, edge cases, backward compatibility, and the verification plan.
- **Keep in sync:** If implementation details evolve during the PR, update the design document in the same PR before marking it ready for review.

## GitHub Pages Documentation Rule

The GitHub Pages site under `docs/` (deployed automatically from `docs/` by `.github/workflows/pages.yml`) is the **complete, canonical public description of the project**. Every shipped subsystem, runtime/wire behavior, CLI command and flag, environment variable, Python API, verification benchmark/proof, interactive widget, and slide deck entry must be thoroughly and accurately described there alongside `README.md` in the same PR whenever any user-facing, behavioral, architectural, or performance change is made.

A single-line mention in one file is **not** sufficient. Whenever a PR modifies user-facing APIs, CLI tools, runtime architecture, memory/GC/dispatch mechanics, benchmarks, or roadmap capabilities, audit **every** page and asset below and update all affected files in the same PR:

### GitHub Pages Map

- `docs/index.html` — Landing page overview, hero metrics, complete platform capabilities grid, code examples, and engineering-note cards.
- `docs/architecture.html` — Full system architecture (`PrivateUse1` C++ backend, dim-0 sharding, Tier-0/Tier-1 LRU memory, native LLM kernels + `densor.strict()`, wire protocol, async pipelining & TCP `BATCH` coalescing, `shaperules` sync barriers, safe `print()` / profiler / `DENSOR_DEBUG`, dashboard telemetry, session-lease GC, and links to `docs/design/`).
- `docs/nvml-shim.html` — Linux NVML `nvidia-smi` shim internals and cross-platform `densor-smi` CLI usage.
- `docs/proof.html` — Measured hardware allocation proofs, async/`BATCH` throughput & error-barrier verification, `densor.judge` & LLM strict-mode verification, and design boundaries.
- `docs/quickstart.html` — Installation, build commands, cluster launch, every CLI (`densor-smi`, `densor-dashboard`, `densor-judge`, `densor.worker`), environment variables, and full Python API reference.
- `docs/slides.html` (and root `slides.html`, kept identical except for the `← Docs` footer link in `docs/slides.html`) — 5-slide deck reflecting current shipped capabilities and accurate roadmap (never leave shipped features listed under "Next Steps").
- `docs/assets/widgets.js` — Interactive figures (`dispatch-tracer`, `vram-pool`, `nvml-router`, `proof-explorer`) kept accurate whenever dispatch, batching, memory, or telemetry change.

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

## Python Code Quality, CLI & Logging Rules

All Python modules across `densor/`, `nvml_shim/`, `scripts/`, and `tests/` must follow these standards:

### 1. Function, Class & Attribute Annotations, Docstrings, Ruff & `ty`
- Include `from __future__ import annotations` at the top of Python modules (keeping runtime-evaluated annotations such as `Annotated`, `Path`, and `typer` imported unconditionally for Typer CLIs).
- Annotate **every** function and method (public APIs, internal helpers, class methods, properties, and CLI commands) with complete parameter and return type annotations.
- Explicitly type-annotate **every** class and instance attribute (`self.<attr>: Type = ...` inside `__init__` or class-level attribute annotations).
- Document **every** module, class, function, and method with a Google-style docstring that includes:
  - A concise summary line (plus extended behavioral context when helpful).
  - `Args:` explaining every parameter (excluding `self` and `cls`).
  - `Returns:` explaining the return value whenever the return type is not `None`.
  - `Raises:` documenting notable exceptions raised by the function.
- Keep `uvx ruff check densor nvml_shim scripts tests` and `uvx ty check --python .venv/bin/python densor nvml_shim scripts tests` passing with zero errors or warnings.

### 2. CLI Interfaces with Typer (No `argparse`)
- Never import or use `argparse` anywhere in `densor/`, `nvml_shim/`, or `scripts/`.
- Build all CLI entry points using `typer` (`typer.Typer`, `Annotated[..., typer.Option(...)]`, `Annotated[..., typer.Argument(...)]`) at module top level (never nested inside `main()`), configured with `add_completion=False`, `rich_markup_mode=None`, and `context_settings={"help_option_names": ["-h", "--help"]}`.

### 3. Structured Logging (No Bare `print()`)
- Never use bare `print(...)` calls in `densor/`, `nvml_shim/`, or `scripts/`.
- Use `densor.logging_utils.get_logger(__name__)` (or standard-library `logging` for zero-dependency build scripts like `nvml_shim/generate_shim.py`) with appropriate severity levels (`DEBUG`, `INFO`, `WARNING`, `ERROR`).
- Reserve `typer.echo` / `sys.stdout.write` strictly for primary structured or formatted CLI stdout output (e.g. `--json`, `densor-smi` tables, `densor-judge` reports), and write directly to user-supplied `TextIO` streams when provided.

### 4. Typed Enums for Backends, Commands, Ops, and Modes (No Magic String Literals)
- Define and import canonical `StrEnum` types from `densor.enums` (`Backend`, `RpcCommand`, `InplaceInitOp`, `UnaryOp`, `BinaryOp`, `TernaryOp`, `ReduceOp`, `MatmulOp`, `IndexSelectMode`, `MemoryTier`, `StrictMode`, `WorkerStatus`, `TelemetrySource`, `TopologyNodeKind`, `TopologyEdgeKind`, `TopologyLayout`, `TransportKind`, `ClusterMode`, `ShardTierSummary`, `TierFilter`, `ShardSource`, `OpPath`, `SessionStatus`, `ProbeAction`, and command sets such as `SESSION_COMMANDS`, `SESSION_LIFECYCLE_COMMANDS`, and `CONTROL_NO_DELAY_COMMANDS`) rather than repeating raw string literals across `densor/`, `scripts/`, and `tests/`.
- Whenever a new backend, RPC command, worker op, memory tier, or telemetry/execution mode is added, add its member to `densor/enums.py`, reference the enum member in all comparisons, dispatch tables, RPC payloads, and tests, and **type-annotate all fields, Pydantic schemas, class/dataclass attributes, function/method parameters, return types, and typed collections with the enum type itself** (never `str` with an enum default; only widen to `EnumType | str` when an external/CLI/PyTorch boundary legitimately accepts arbitrary non-enum strings such as `"cuda:0"`).
