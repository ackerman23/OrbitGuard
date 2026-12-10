# 04 — GitHub Issue Backlog & Milestones (`OG-01`–`OG-22`)

This backlog breaks ORBITGUARD into **22 ordered, right-sized GitHub issues** grouped under Milestones `M0`–`M5` (core `v1.0` framework) and `M6` (post-`v1.0` `v1.1` Live 3D Globe Web UI). Each issue is scoped to be small enough for a focused branch and PR, while leaving low-level implementation choices flexible.

---

## How to Work Chunk-by-Chunk

1. **Create the 7 Milestones** in GitHub (`M0`–`M5` for `v1.0`, plus `M6` for `v1.1` Web UI) and a small set of labels: `setup`, `ci`, `core`, `astro`, `cli`, `ui`, `testing`, `docs`.
2. **One issue = one branch = one PR** (e.g., `og-04-models-and-protocol`). Keep PRs focused so CI and review stay fast.
3. **Adapt freely as you go:** These checkpoints are starting points, not rigid gates. If real CelesTrak data or profiling reveals a better approach (e.g., splitting an issue in two, merging two small ones, or tweaking a schema field), update the open issue before coding—don't force code to fit an outdated bullet.

---

## Milestone M0 — Ground Floor, Architecture & CI/CD

### `OG-01` — Initialize `src/orbitguard/` repo skeleton, `pyproject.toml` & dev tooling
- **Milestone:** `M0 — Ground Floor, Architecture & CI/CD`
- **Labels:** `setup`
- **Depends On:** None
- **Goal:** Set up a clean, installable Python 3.11+ package layout with the 7 flat modules and local code-quality tooling (`ruff`, `mypy`, `pytest`).
- **Key Outcomes / Checkpoints:**
  - `src/orbitguard/` with `__init__.py` and stub files (`models.py`, `catalog.py`, `propagator.py`, `screening.py`, `reporting.py`, `plotting.py`, `cli.py`), plus `tests/` (`unit/`, `validation/`, `fixtures/`) and `data/` folders.
  - `pyproject.toml` with core + `[dev]` dependencies (`uv` or `pip install -e ".[dev]"` works cleanly) and `ruff` / `mypy` / `pytest` config.
  - `.gitignore` excluding `data/cache/`, runtime `data/snapshots/*` (keeping small test fixtures tracked), build artifacts, and caches.

### `OG-02` — Configure GitHub Actions CI and tag-based Release workflows
- **Milestone:** `M0 — Ground Floor, Architecture & CI/CD`
- **Labels:** `ci`
- **Depends On:** `OG-01`
- **Goal:** Automate linting, type-checking, offline testing, and package builds on every PR and release tag.
- **Key Outcomes / Checkpoints:**
  - `.github/workflows/ci.yml` on push/PR to `main` (Python 3.11 & 3.12): runs `ruff check`, `ruff format --check`, `mypy src/`, `pytest --disable-socket`, and an import-boundary test verifying `propagator.py` and `screening.py` have no HTTP/plotting/CLI imports.
  - `.github/workflows/release.yml` triggered on `v*.*.*` tags: runs CI checks, builds sdist/wheel, and attaches artifacts to a GitHub Release.
  - Optional lightweight `.pre-commit-config.yaml` for local hygiene.

### `OG-03` — Add structured logging, offline fixture convention & VS Code debug config
- **Milestone:** `M0 — Ground Floor, Architecture & CI/CD`
- **Labels:** `setup`, `docs`
- **Depends On:** `OG-01`
- **Goal:** Establish a consistent logging setup and local debugging/profiling workflow so every later iteration is easy to inspect offline.
- **Key Outcomes / Checkpoints:**
  - Standard library `logging` helper configured for CLI verbosity (`--verbose` / `--debug`), with zero `print()` calls in library modules.
  - `.vscode/launch.json` with ready-to-use debug configs (run a single `pytest` test, run an `orbitguard` CLI command against a local fixture).
  - Brief contributor note on offline debugging (`--snapshot`) and profiling (`cProfile` / `tracemalloc`).

---

## Milestone M1 — Iteration 1: Synthetic 2-Sat MVP

### `OG-04` — Define initial Pydantic schemas (`models.py`) and `Propagator` protocol
- **Milestone:** `M1 — Iteration 1: Synthetic 2-Sat MVP`
- **Labels:** `core`
- **Depends On:** `OG-01`, `OG-02`
- **Goal:** Create the minimal data models and propagation interface needed to run and test conjunction refinement without coupling to SGP4 yet.
- **Key Outcomes / Checkpoints:**
  - Initial Pydantic v2 models in `models.py`: `OMMRecord` (unbounded `int`/`str` `NORAD_CAT_ID`, element bounds, ISO-8601 `EPOCH`), `ScreeningConfig`, `ConjunctionCandidate`, and `SnapshotManifest`.
  - Minimal `Propagator` protocol in `propagator.py` (`propagate_grid` and `propagate_pair`) using TEME `km` / `km/s` conventions.
  - Unit tests verifying valid/invalid `OMMRecord` and `ScreeningConfig` inputs.

### `OG-05` — Implement `AnalyticalPropagator`, `brentq` TCA refinement & RIC decomposition
- **Milestone:** `M1 — Iteration 1: Synthetic 2-Sat MVP`
- **Labels:** `astro`, `core`
- **Depends On:** `OG-04`
- **Goal:** Build the first working synthetic 2-satellite MVP that locates closest approach accurately and decomposes miss distance into primary-frame RIC coordinates.
- **Key Outcomes / Checkpoints:**
  - Test-only `AnalyticalPropagator` supporting linear and circular 2-body orbits with closed-form ground-truth TCA.
  - Pair refinement solving $\mathbf{r}_{\text{rel}}(t)\cdot\mathbf{v}_{\text{rel}}(t) = 0$ via `scipy.optimize.brentq` (`xtol=1e-4` s), with `minimize_scalar` on $d^2(t)$ fallback and window-boundary checks ($t_{\text{start}}$, $t_{\text{end}}$).
  - Primary-frame RIC (Radial / In-track / Cross-track) decomposition at TCA.

### `OG-06` — Build Tier-2 synthetic close-approach validation suite
- **Milestone:** `M1 — Iteration 1: Synthetic 2-Sat MVP`
- **Labels:** `testing`, `astro`
- **Depends On:** `OG-05`
- **Goal:** Prove the core TCA and RIC math recovers exact ground truth across stressing encounter geometries before adding real SGP4 data.
- **Key Outcomes / Checkpoints:**
  - Synthetic test cases in `tests/validation/`: 15 km/s head-on mid-step encounter ($t^* = t_k + \Delta t/2$), exact $d = 0$ crossing, window-boundary TCA, slow-drift encounter, and non-intersecting pair.
  - Quantitative assertions: $|\Delta\text{TCA}| \le 0.01\text{ s}$, $|\Delta d_{\min}| \le 10^{-4}\text{ km}$, $|\Delta v_{\text{rel}}| \le 10^{-6}\text{ km/s}$, 0% FN/FP.
  - RIC vector sanity checks ($\|\mathbf{r}_{\text{RIC}}\| = \|\mathbf{r}_{\text{TEME}}\|$, orthonormal basis).

---

## Milestone M2 — Iteration 2: Real Data & SGP4

### `OG-07` — Implement CelesTrak OMM JSON/CSV client, 2h cache & SHA-256 snapshots (`catalog.py`)
- **Milestone:** `M2 — Iteration 2: Real Data & SGP4`
- **Labels:** `core`
- **Depends On:** `OG-04`
- **Goal:** Fetch, validate, cache, and snapshot real CelesTrak GP records safely while respecting CelesTrak's usage policy and 6+ digit catalog IDs.
- **Key Outcomes / Checkpoints:**
  - `requests-cache` SQLite session (2-hour TTL), identifying `User-Agent`, `Accept-Encoding: gzip`, and fast-abort (zero retries) on HTTP `403`/`429` or any non-200 status.
  - OMM JSON primary loader and OMM CSV secondary loader (using stdlib `csv.DictReader` so `sgp4` stays isolated in `propagator.py`), rejecting malformed records cleanly and flagging stale elements (`> 7` days).
  - Immutable snapshot writer (`raw.json`/`raw.csv` + `manifest.json` with SHA-256) and offline snapshot loader.

### `OG-08` — Implement `SGP4Propagator` wrapping `python-sgp4` (`propagator.py`)
- **Milestone:** `M2 — Iteration 2: Real Data & SGP4`
- **Labels:** `astro`, `core`
- **Depends On:** `OG-04`
- **Goal:** Wrap `python-sgp4` (`omm.initialize`, `SatrecArray`, `jday_datetime`) behind the `Propagator` protocol with explicit WGS-72 and error-code handling.
- **Key Outcomes / Checkpoints:**
  - Locked `WGS72` gravity constants and vectorized `SatrecArray.sgp4` propagation over split Julian Dates `(jd, fr)`.
  - Explicit inspection of SGP4 error array `e != 0` (`1–6`): log and mask/exclude errored states instead of propagating silent `NaN`s.
  - Legacy TLE loader helper scoped strictly to the offline Vallado test fixture.

### `OG-09` — Add Tier-1 Vallado `SGP4-VER.TLE` verification & mocked HTTP tests
- **Milestone:** `M2 — Iteration 2: Real Data & SGP4`
- **Labels:** `testing`, `astro`
- **Depends On:** `OG-07`, `OG-08`
- **Goal:** Validate `SGP4Propagator` against Vallado's 33-satellite reference output and verify `catalog.py` HTTP/cache behavior 100% offline.
- **Key Outcomes / Checkpoints:**
  - Frozen `SGP4-VER.TLE` and `tcppver.out` fixtures in `tests/fixtures/` with `tests/validation/test_vallado.py` asserting pos $\le 10^{-6}\text{ km}$, vel $\le 10^{-9}\text{ km/s}$, and 100% error-code match.
  - Mocked HTTP unit tests for `catalog.py`: HTTP 200 JSON/CSV parsing, 6-digit `NORAD_CAT_ID` support, cache hit, HTTP 403/429 fast-abort, corrupt record rejection, and stale-element flagging.
  - End-to-end offline 2-real-satellite propagation smoke test from a small frozen OMM snapshot.

---

## Milestone M3 — Iteration 3: Multi-Satellite Screening & CLI

### `OG-10` — Implement multi-satellite screening pipeline (`screening.py`)
- **Milestone:** `M3 — Iteration 3: Multi-Satellite Screening & CLI`
- **Labels:** `astro`, `core`
- **Depends On:** `OG-05`, `OG-08`
- **Goal:** Scale conjunction screening from a single pair to multi-satellite catalogs without missing fast encounters or blowing up memory.
- **Key Outcomes / Checkpoints:**
  - Stage 0 Hoots apogee/perigee shell filter ($\Delta r_{\text{pert}} = 50\text{ km}$).
  - Stage 1 per-epoch `scipy.spatial.cKDTree.query_pairs(r=R_coarse)` using $R_{\text{coarse}} = D_{\text{thresh}} + v_{\text{rel,max}}\frac{\Delta t}{2} + \delta_{\text{curv}}$ (never allocating a 4D `(N, N, T, 3)` array).
  - Stage 2 refinement integration + grid-boundary deduplication (`1e-2` s) preserving distinct multi-orbit encounters per pair.

### `OG-11` — Implement CDM-inspired JSON/CSV reporting & run summary (`reporting.py`)
- **Milestone:** `M3 — Iteration 3: Multi-Satellite Screening & CLI`
- **Labels:** `core`
- **Depends On:** `OG-04`, `OG-10`
- **Goal:** Export reproducible, clearly labeled non-operational screening results and run diagnostics in both JSON and flat CSV formats.
- **Key Outcomes / Checkpoints:**
  - JSON and flat CSV writers with CCSDS 508.0-B-1–inspired fields (`MISS_DISTANCE_KM`, `RELATIVE_SPEED_KMS`, TEME & RIC vectors, `ELEMENT_AGE_DAYS`, `STALE_WARNING`, `OPERATIONAL_STATUS: NON_OPERATIONAL_SCREENING_CANDIDATE`).
  - Provenance hashes (`INPUT_CATALOG_SHA256`, `CONFIG_SHA256`) and run summary metrics (object count, pairs filtered, candidates, propagation evaluations, wall-clock time, peak RSS).
  - Unit tests verifying schema serialization, unit suffixes, and deterministic output ordering.

### `OG-12` — Build Typer CLI for `fetch` and `screen` (`cli.py`)
- **Milestone:** `M3 — Iteration 3: Multi-Satellite Screening & CLI`
- **Labels:** `cli`
- **Depends On:** `OG-07`, `OG-11`
- **Goal:** Expose the data-fetch and conjunction-screening pipeline through a clean, configurable command-line interface.
- **Key Outcomes / Checkpoints:**
  - `orbitguard fetch` supporting CelesTrak group selection, format (`json`/`csv`), and snapshot output directory.
  - `orbitguard screen` supporting `--snapshot`, window start/duration, coarse step $\Delta t$, screening threshold, output paths, and `--verbose`/`--debug`.
  - Clean exit codes and helpful error messages on invalid config, missing snapshots, or HTTP 403/429 aborts.

### `OG-13` — Add 25–50 sat offline integration, reproducibility & Hypothesis property tests
- **Milestone:** `M3 — Iteration 3: Multi-Satellite Screening & CLI`
- **Labels:** `testing`
- **Depends On:** `OG-10`, `OG-11`, `OG-12`
- **Goal:** Verify end-to-end multi-satellite screening correctness, determinism, and mathematical invariants offline.
- **Key Outcomes / Checkpoints:**
  - Frozen 25–50 satellite OMM snapshot fixture tested end-to-end via CLI/library offline.
  - Reproducibility test confirming two runs on the same snapshot + config produce bit-for-bit identical `TCA`, `MISS_DISTANCE_KM`, and `RELATIVE_SPEED_KMS`.
  - `hypothesis` property tests checking pair symmetry (`screen(A, B) == screen(B, A)`), coarse-step invariance ($\Delta t = 30\text{ s}$ vs. $60\text{ s}$), and multi-encounter recovery.

---

## Milestone M4 — Iteration 4: Scale, Interactive UI & SOCRATES Benchmark

### `OG-14` — Build standalone Plotly HTML encounter reports & `orbitguard plot` (`plotting.py`)
- **Milestone:** `M4 — Iteration 4: Scale, Interactive UI & SOCRATES Benchmark`
- **Labels:** `ui`, `cli`
- **Depends On:** `OG-11`, `OG-12`
- **Goal:** Provide a zero-server, interactive browser visualization for inspecting any detected conjunction candidate.
- **Key Outcomes / Checkpoints:**
  - `plotting.py` generating standalone Plotly HTML reports with: relative distance $d(t)$ around TCA (with threshold line), 3D TEME/RIC encounter geometry, and clear candidate metadata (including non-operational banner).
  - `orbitguard plot` CLI subcommand accepting screening JSON + candidate selection and writing HTML output.
  - Offline unit test verifying HTML generation without opening a browser or hitting the network.

### `OG-15` — Implement CelesTrak SOCRATES Plus reconciliation & `orbitguard validate-socrates`
- **Milestone:** `M4 — Iteration 4: Scale, Interactive UI & SOCRATES Benchmark`
- **Labels:** `astro`, `cli`, `testing`
- **Depends On:** `OG-11`, `OG-12`
- **Goal:** Reconcile OrbitGuard screening results against public CelesTrak SOCRATES Plus CSV reports as the Tier-3 real-data validation benchmark.
- **Key Outcomes / Checkpoints:**
  - SOCRATES CSV loader and reconciliation logic in `reporting.py` matching pairs by catalog IDs and filtering to epoch-matched records.
  - `orbitguard validate-socrates` CLI command outputting recall and $|\Delta\text{TCA}|$, $|\Delta d_{\min}|$, $|\Delta v_{\text{rel}}|$ summary statistics (target: $\ge 95\%$ recall, $|\Delta\text{TCA}| \le 1.0\text{ s}$, $|\Delta d_{\min}| \le 0.1\text{ km}$, $|\Delta v_{\text{rel}}| \le 0.01\text{ km/s}$).
  - Offline Tier-3 validation test in `tests/validation/` using a frozen GP snapshot + matched SOCRATES Plus CSV fixture.

### `OG-16` — Benchmark laptop-scale performance & memory (200–1,000+ LEO)
- **Milestone:** `M4 — Iteration 4: Scale, Interactive UI & SOCRATES Benchmark`
- **Labels:** `testing`, `core`
- **Depends On:** `OG-10`, `OG-13`
- **Goal:** Measure runtime and peak RAM at 200+ satellite scale, verify performance targets, and profile bottlenecks before release.
- **Key Outcomes / Checkpoints:**
  - Reproducible benchmark script (`cProfile` + `tracemalloc`) measuring $N = 200$ over 24 h and 7 d ($\Delta t = 30\text{ s}$) and a stretch run at $N = 1{,}000$ LEO objects.
  - Verify target: $N = 200$ / 7 d completes in $\le 15\text{ s}$ (24 h in $\le 2\text{ s}$) and $< 512\text{ MB}$ peak RSS on a laptop CPU.
  - Add optional time-window chunking only if profiling shows memory pressure at $N \ge 1{,}000$.

---

## Milestone M5 — v1.0.0 Release

### `OG-17` — Finalize `README.md` quickstart & `docs/validation_report.md`
- **Milestone:** `M5 — v1.0.0 Release`
- **Labels:** `docs`
- **Depends On:** `OG-14`, `OG-15`, `OG-16`
- **Goal:** Document how to install and run ORBITGUARD, and publish the quantitative results from all three validation tiers and benchmarks.
- **Key Outcomes / Checkpoints:**
  - Concise `README.md` with honest non-operational positioning, installation steps, 2 reproducible CLI examples, and screenshots of the Plotly HTML encounter report.
  - `docs/validation_report.md` recording Tier-1 (Vallado), Tier-2 (synthetic/Hypothesis), Tier-3 (SOCRATES Plus recall + residual deltas), and `OG-16` performance/RAM numbers.
  - Link check across `README.md`, `description.md`, and `docs/`.

### `OG-18` — Run final release verification, clean-env packaging test & tag `v1.0.0`
- **Milestone:** `M5 — v1.0.0 Release`
- **Labels:** `ci`, `docs`
- **Depends On:** `OG-17`
- **Goal:** Confirm a fresh install passes every check offline and cut the `v1.0.0` release via GitHub Actions.
- **Key Outcomes / Checkpoints:**
  - Clean virtual-environment install (`pip install .`) passes `ruff`, `mypy`, and full offline `pytest --disable-socket` across all 3 tiers.
  - Verify all 7 Definition of Done items in `description.md` Section 11.
  - Create annotated tag `v1.0.0` and verify `.github/workflows/release.yml` publishes sdist/wheel artifacts cleanly on GitHub Releases.

---

## Milestone M6 — v1.1: Live 3D Globe Web UI & Scheduled Refresh *(Post-v1.0)*

### `OG-19` — Add scheduled GitHub Actions catalog refresh & static JSON bundle export
- **Milestone:** `M6 — v1.1: Live 3D Globe Web UI & Scheduled Refresh`
- **Labels:** `ci`, `core`
- **Depends On:** `OG-18`
- **Goal:** Automate periodic CelesTrak catalog updates and screening so newly launched satellites appear automatically with zero backend server and zero visitor hits on CelesTrak.
- **Key Outcomes / Checkpoints:**
  - `.github/workflows/refresh-catalog.yml` running on a 6-hour cron (plus manual trigger) that runs `orbitguard fetch` and `orbitguard screen` and outputs static `catalog.json` + `conjunctions.json` (with update timestamp & SHA-256).
  - Clean handling of transient CelesTrak errors (keep previous published bundle intact rather than deploying empty data).
  - Verified locally with a dry-run script before enabling cron.

### `OG-20` — Scaffold 3D orbital globe webpage (`web/` with CesiumJS or Three.js + `satellite.js`)
- **Milestone:** `M6 — v1.1: Live 3D Globe Web UI & Scheduled Refresh`
- **Labels:** `ui`, `setup`
- **Depends On:** `OG-19`
- **Goal:** Create a clean static frontend that loads `catalog.json` and renders live moving satellites and orbital tracks on a 3D Earth at 60 FPS in the browser.
- **Key Outcomes / Checkpoints:**
  - Minimal `web/` static app (Vite + TypeScript, CesiumJS or Three.js) using `satellite.js` for smooth client-side SGP4 propagation from `catalog.json`.
  - Clean time controls (live UTC clock, play/pause, time-warp) and responsive layout.
  - Zero changes to `src/orbitguard/`; `web/` consumes static JSON artifacts only.

### `OG-21` — Build interactive conjunction inspector, RIC math panel & catalog search UI
- **Milestone:** `M6 — v1.1: Live 3D Globe Web UI & Scheduled Refresh`
- **Labels:** `ui`
- **Depends On:** `OG-20`
- **Goal:** Connect ORBITGUARD's verified conjunction math (`conjunctions.json`) to the 3D globe so users can explore encounters and inspect exact orbital geometry.
- **Key Outcomes / Checkpoints:**
  - Conjunction list sorted by miss distance; clicking an event flies the 3D camera to the pair, highlights both orbits, and marks TCA.
  - Math detail panel displaying Python-verified `TCA`, `MISS_DISTANCE_KM`, `RELATIVE_SPEED_KMS`, **RIC** breakdown, $d(t)$ chart, `ELEMENT_AGE_DAYS`, and a clear non-operational badge.
  - Searchable/filterable satellite catalog (by name, NORAD ID, altitude band, or stale flag).

### `OG-22` — Deploy live 3D web UI to GitHub Pages & document in `README.md`
- **Milestone:** `M6 — v1.1: Live 3D Globe Web UI & Scheduled Refresh`
- **Labels:** `ci`, `ui`, `docs`
- **Depends On:** `OG-21`
- **Goal:** Publish the live 3D globe and auto-updating conjunction feed on GitHub Pages for \$0 hosting and tag `v1.1.0`.
- **Key Outcomes / Checkpoints:**
  - GitHub Pages deployment workflow publishing `web/` + latest `catalog.json` & `conjunctions.json`.
  - Verify live URL loads cleanly on desktop browsers with no console errors and displays the last-updated UTC timestamp.
  - Update `README.md` with live demo link + screenshots and tag `v1.1.0`.

---

## Quick Dependency Summary

```text
M0: OG-01 -> OG-02, OG-03
M1: OG-01, OG-02 -> OG-04 -> OG-05 -> OG-06
M2: OG-04 -> OG-07, OG-08 -> OG-09
M3: OG-05, OG-08 -> OG-10 -> OG-11 -> OG-12 -> OG-13
M4: OG-11, OG-12 -> OG-14, OG-15;  OG-10, OG-13 -> OG-16
M5: OG-14, OG-15, OG-16 -> OG-17 -> OG-18
M6: OG-18 -> OG-19 -> OG-20 -> OG-21 -> OG-22
```
