# Contributing to ORBITGUARD

Contributions are welcome — especially astrodynamics verification cases, CCSDS parser improvements, benchmarks, and bug reports.

## Local Setup

Requires **Python 3.11+** (and **Node.js 20+** if touching `web/`).

```bash
git clone https://github.com/ackerman23/OrbitGuard.git
cd OrbitGuard
uv sync --extra dev
```

## Verification Before Opening a PR

All core tests must run **100% offline** (`--disable-socket`) and preserve the 9-module one-way dependency boundary verified by `tests/unit/test_package_layout.py`:

```bash
uv run --offline ruff format --check src tests scripts
uv run --offline ruff check src tests scripts
uv run --offline mypy src
uv run --offline pytest --disable-socket -q
```

If you modify anything under `web/`:

```bash
npm --prefix web ci
npm --prefix web run build
```

## Guidelines

- **Keep core modules pure:** `propagator.py`, `screening.py`, and `risk.py` must never import HTTP, CLI, or plotting libraries.
- **Prove physics changes with tests:** Any change to propagation, frame rotations, screening, or $P_c$ math needs an offline unit or validation test with an analytical or published reference.
- **Respect data licenses:** Only commit synthetic fixtures or explicitly public, redistributable snapshots (never Space-Track restricted CDMs or proprietary OEMs).
- **Keep diffs focused:** One concern per PR, with concise commit messages (`fix(core): ...`, `feat(web): ...`, `docs: ...`).
