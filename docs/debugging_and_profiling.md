# Debugging, Offline Fixtures & Profiling Guide

Quick contributor reference for debugging and profiling ORBITGUARD locally without hitting live CelesTrak endpoints.

## 1. Logging Conventions
- Every library module uses `logger = logging.getLogger(__name__)` under the `orbitguard` namespace.
- **No `print()` in `src/orbitguard/`** (enforced by unit tests). CLI output goes through `typer.echo(...)`; diagnostics go through `logging`.
- Control verbosity via CLI flags:
  - Default: `WARNING`
  - `orbitguard --verbose ...` (`-v`): `INFO` (stage timings, pair counts, snapshot SHA-256)
  - `orbitguard --debug ...`: `DEBUG` (per-bracket solver traces, skipped records, SGP4 error codes)

## 2. Offline Debugging & Fixtures
- Keep all tests and local debugging **100% offline** (`pytest --disable-socket` is enabled by default in `pyproject.toml`).
- Store small, frozen inputs in `tests/fixtures/` (e.g., Vallado `SGP4-VER.TLE` / `tcppver.out`, small OMM JSON/CSV snapshots, matched SOCRATES Plus CSVs).
- Use `.vscode/launch.json` to step through a single test file or CLI command in the IDE debugger with `.venv/bin/python`.

## 3. CPU & Memory Profiling
- **CPU hotspots (`cProfile`):**
  ```bash
  .venv/bin/python -m cProfile -s cumtime -m pytest tests/unit
  ```
- **Peak memory (`tracemalloc`):**
  ```bash
  .venv/bin/python -c "import tracemalloc; tracemalloc.start(); import orbitguard; print(tracemalloc.get_traced_memory())"
  ```
  When benchmarking `screening.py` in M4 (`OG-16`), always verify peak RAM stays well below **512 MB** for $N=200$ over 7 days (guarding against accidental 4D `(N, N, T, 3)` NumPy broadcasts).
