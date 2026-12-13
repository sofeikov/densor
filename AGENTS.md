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
