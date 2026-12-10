# Milestone M0 — Ground Floor, Architecture & CI/CD

**Goal:** Go from a fresh published repository to a clean, installable Python package with working offline tests, automated CI/CD, and a smooth local debugging/profiling loop—before writing any astrodynamics logic.

Keep M0 lightweight (~2–4 hours). The layout and tooling below are designed to stay out of your way while catching real regressions early; details like linter rules, lockfile tool (`uv` vs. `pip`), or editor configs can evolve as the codebase grows.

---

## 1. Starting From the Ground Floor

### 1.1 Repository Skeleton (`src/` Layout)
Use a standard `src/` layout so `pytest` always imports the installed package rather than accidental local paths:

```text
OrbitGuard/
├── .github/workflows/
│   ├── ci.yml                 # Push/PR checks (lint, type, offline tests)
│   └── release.yml            # Tag-triggered wheel/sdist build & GitHub Release
├── .vscode/
│   └── launch.json            # Local CLI & single-test debug configs
├── src/orbitguard/
│   ├── __init__.py            # Package version only
│   ├── models.py              # Pydantic schemas, ScreeningConfig, typed exceptions
│   ├── catalog.py             # CelesTrak client, 2h SQLite cache, SHA-256 snapshots
│   ├── propagator.py          # Propagator protocol + SGP4Propagator
│   ├── screening.py           # Hoots shell filter, cKDTree, brentq/minimize_scalar, RIC
│   ├── reporting.py           # CDM-inspired JSON/CSV export, run summary, SOCRATES check
│   ├── plotting.py            # Standalone Plotly HTML encounter figures
│   └── cli.py                 # Typer CLI entry point
├── tests/
│   ├── unit/
│   │   └── test_architecture.py   # Enforces one-way import boundaries
│   ├── validation/
│   └── fixtures/                  # Small frozen snapshots & Vallado/SOCRATES files
├── data/
│   ├── cache/                     # Disposable requests-cache SQLite DB (gitignored)
│   └── snapshots/                 # Local experiment snapshots (gitignored)
├── docs/
├── pyproject.toml
├── .gitignore
├── README.md
└── LICENSE
```

In M0, stub only `__init__.py`, `cli.py` (minimal `orbitguard --version`), and `tests/unit/test_architecture.py`. Do not create empty placeholder files for modules you haven't reached yet unless you want the structure visible upfront.

### 1.2 Packaging (`pyproject.toml`)
- **Python version:** `requires-python = ">=3.11"` (native `datetime.UTC`, `tomllib`, modern typing).
- **Package manager:** Use either **`uv`** (fast, handles venv + `uv.lock` cleanly) or standard **`pip`** with a virtual environment (`python -m venv .venv && pip install -e ".[dev]"`). Both consume the same standard `pyproject.toml`.
- **Entry point:** `[project.scripts] orbitguard = "orbitguard.cli:app"`.
- **Dependencies:** Add runtime dependencies as each milestone needs them (or declare the core stack upfront with compatible bounds: `sgp4`, `numpy`, `scipy`, `pydantic`, `pydantic-settings`, `requests-cache`, `typer`, `pandas`, `plotly`) and dev dependencies under `[project.optional-dependencies] dev` (`pytest`, `pytest-socket`, `hypothesis`, `ruff`, `mypy`).

### 1.3 `.gitignore`, `README.md` & `LICENSE`
- **`.gitignore` essentials:**
  ```gitignore
  .venv/
  __pycache__/
  *.egg-info/
  dist/
  build/
  .pytest_cache/
  .mypy_cache/
  .ruff_cache/
  htmlcov/
  .coverage
  data/cache/
  data/snapshots/*
  !data/snapshots/.gitkeep
  ```
  Keep real downloaded catalogs out of Git history; only small curated files under `tests/fixtures/` should be committed.
- **`README.md` & `LICENSE`:** Start with a concise project summary (honest non-operational scope, install command, `pytest` command) and an OSI license (e.g., MIT). Polish examples and screenshots in M5.

---

## 2. Architecture & Adaptable Boundaries

Enforce a single one-way dependency DAG across the 7 modules:

```text
models.py  <--  {catalog.py, propagator.py}  <--  screening.py  <--  {reporting.py, plotting.py}  <--  cli.py
```

**Only two boundaries are strict; everything inside each module stays flexible:**
1. **No I/O or UI in the math core:** `propagator.py` and `screening.py` must never import `requests`, `requests_cache`, `plotly`, `typer`, or `pandas`. This guarantees the screening engine is fast, deterministic, and testable offline without mocking HTTP or filesystems.
2. **Thin `Propagator` protocol:** `screening.py` talks to `propagator.py` through a minimal protocol (`propagate_grid` and `propagate_pair`) returning plain NumPy arrays. That lets M1 test screening math with an exact `AnalyticalPropagator`, M2 plug in `SGP4Propagator`, and future versions swap or add propagators without rewriting `screening.py`.

Keep the boundary check automated from Day 1 via a ~25-line AST test in `tests/unit/test_architecture.py` so accidental cross-imports fail immediately in CI.

---

## 3. CI/CD Pipelines (GitHub Actions)

### 3.1 Continuous Integration (`.github/workflows/ci.yml`)
Triggers on `push` and `pull_request` to `main`. Keep it fast (<1–2 minutes) on a lightweight Python **3.11** and **3.12** matrix:

1. Checkout repo and install package + `[dev]` dependencies (with pip/`uv` cache).
2. `ruff check src tests` — lint & import hygiene.
3. `ruff format --check src tests` — consistent formatting without bike-shedding.
4. `mypy src/orbitguard` — static type check (tighten to `--strict` as modules land, or start strict from M0 while the codebase is small).
5. `pytest --disable-socket` — runs unit tests, import-boundary check, and (in later milestones) validation tests **100% offline**. Any accidental live network call to CelesTrak fails the build immediately.

### 3.2 Release Workflow (`.github/workflows/release.yml`)
Triggers only when you push a version tag (`v*.*.*`):

1. Run the same lint, type, and offline test checks as CI.
2. Build source distribution and wheel (`python -m build` or `uv build`).
3. Create a GitHub Release for the tag and attach the built `dist/*` artifacts (skip automated PyPI publishing until you actually want public PyPI releases).

### 3.3 Optional Local Hygiene (`pre-commit`)
If you want feedback before pushing, add a minimal `.pre-commit-config.yaml` running `ruff` (lint + format) and trailing-whitespace/YAML checks. Keep `mypy` and `pytest` fast enough to run manually or in CI rather than slowing down every commit.

---

## 4. Debugging, Logging & Profiling Workflow

### 4.1 Logging Discipline
- Use Python's standard `logging` module (`logger = logging.getLogger(__name__)`) in every module; never use `print()` inside library code.
- Configure logging once in `cli.py` with `--verbose` (`INFO`) and `--debug` (`DEBUG`) flags so inner-loop diagnostics (e.g., bracket sign changes, skipped SGP4 `e != 0` records, cache hits vs. misses) are opt-in and clean.

### 4.2 Offline Debugging With Frozen Snapshots
- **Never hit CelesTrak inside a debug loop**—repeated queries trigger CelesTrak's automated ~2-hour HTTP 403 IP ban.
- Fetch once (or use a committed fixture under `tests/fixtures/`), then pass `--snapshot <dir>` to every debug run so every breakpoint reproduces the exact same orbital state.

### 4.3 Editor Debug Configurations (`.vscode/launch.json`)
Commit two lightweight debug configurations (works in VS Code and Antigravity):
1. **Debug CLI (`orbitguard screen`):** Launches module `orbitguard.cli` with `args: ["screen", "--snapshot", "tests/fixtures/sample_snapshot", "--debug"]` and `justMyCode: true`.
2. **Debug Current Pytest File:** Launches module `pytest` with `args: ["${file}", "--disable-socket", "-s", "-vv"]` for stepping straight into a failing synthetic or Vallado test.

### 4.4 Performance & Memory Profiling Toolkit
Catch scaling regressions (such as accidental `(N, N, T, 3)` 4D NumPy broadcasts or slow Python loops) early using built-in tools plus optional `pytest-benchmark`:
- **CPU hotspots:** `python -m cProfile -s cumtime -m orbitguard.cli screen --snapshot ...` (or `py-spy` if you prefer flamegraphs).
- **Peak memory:** Wrap a screening run in Python's stdlib `tracemalloc` (or `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss`) to verify peak RAM stays well under the 512 MB budget for $N=200$, 7 days.
- **Repeatable timings (optional in M4):** `pytest-benchmark` on the `SatrecArray` + `cKDTree` path.

---

## 5. Lightweight M0 Checkpoints

M0 is ready—and you can move straight into **Milestone M1 (Iteration 1: Synthetic 2-Sat MVP)**—when:

- [ ] Package installs cleanly in editable mode (`pip install -e ".[dev]"` or `uv sync`) on Python 3.11+.
- [ ] `orbitguard --help` runs from the terminal.
- [ ] `ruff check`, `ruff format --check`, `mypy src/orbitguard`, and `pytest --disable-socket` all pass locally.
- [ ] `.github/workflows/ci.yml` is green on `main` for Python 3.11 and 3.12, and `release.yml` is in place.
- [ ] `.gitignore` excludes `data/cache/` and `data/snapshots/*`, and `.vscode/launch.json` can step into a pytest test.

*Adaptability note:* Do not over-polish M0. If you decide later to switch from `pip` to `uv`, tweak `ruff` rules, or add a helper module, those are low-cost adjustments—the only things worth keeping steady from M0 onward are offline tests (`--disable-socket`) and keeping I/O out of `propagator.py` / `screening.py`.
