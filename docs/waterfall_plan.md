# ORBITGUARD v1.0 — Waterfall Development Plan

**Baseline Specification:** [`description.md`](../description.md)  
**Target Release:** `v1.0.0` (non-operational, benchmark-validated SGP4 conjunction screening CLI & Python library)  
**Estimated Effort:** 24–44 core engineering hours (~40–60 total hours / 4 weeks at 10–15 hrs/week including astrodynamics verification and documentation)

---

## Overview & Phase Map

ORBITGUARD v1.0 follows a **5-phase Waterfall lifecycle** with strict, measurable entry and exit gates. Nothing moves to the next phase until the current exit gate passes.

To avoid building a large broken pipeline before verifying the core math, **Phase 3 (Implementation)** is split into **4 sequential iterations** that start with a small working 2-satellite synthetic MVP prototype and only scale to 200+ real satellites after each smaller stage is verified:

| Phase | Scope | Est. Effort | Gate Artifact |
|---|---|---:|---|
| **Phase 1** | Requirements & Environment Freeze | 2–3 hrs | Locked `pyproject.toml`, tooling config, frozen test fixtures |
| **Phase 2** | Architecture & Interface Freeze | 2–3 hrs | 7-module stubs, `Propagator` protocol, Pydantic schemas, CLI contract |
| **Phase 3** | Staged Implementation (Iterations 1–4: 2 sat synthetic → 2 sat real → 25–50 → 200+) | 24–44 hrs | Working package passing Stages A–D unit, property, and benchmark gates |
| **Phase 4** | System Verification & Validation Gate | 3–5 hrs | All 3 validation tiers green, offline CI green, bit-for-bit reproducibility check |
| **Phase 5** | Packaging, Docs & `v1.0.0` Release | 3–5 hrs | Clean editable/wheel install, `docs/validation_report.md`, git tag `v1.0.0` |

---

## Phase 1: Requirements & Environment Freeze

**Objective:** Lock the v1.0 scope, Python toolchain, dependency bounds, and offline validation fixtures before writing production code.

### Entry Gate
- `description.md` (FR-01–FR-09, NFR-01–NFR-07, and Section 11 Definition of Done) is approved and frozen.
- Target environment is confirmed: Python 3.11+ on a standard laptop CPU (no GPU, no `astropy`, no `Skyfield`).

### Deliverables
1. **Repository & Packaging Skeleton:** `pyproject.toml` (`src/` layout), `.gitignore` (ignoring `data/cache/` and non-fixture `data/snapshots/`), and `LICENSE`.
2. **Pinned Runtime & Dev Dependencies:**
   - Runtime: `sgp4`, `numpy`, `scipy`, `pydantic>=2`, `pydantic-settings`, `requests-cache`, `typer`, `pandas`, `plotly`.
   - Dev: `pytest`, `pytest-socket`, `hypothesis`, `ruff`, `mypy`, `responses` (or mocking utility for offline HTTP tests).
3. **Quality Tooling Config:** `ruff` (lint + format), `mypy --strict`, and `pytest` configured in `pyproject.toml`.
4. **Frozen Test Fixtures (`tests/fixtures/`):**
   - Vallado official verification inputs and reference outputs: `SGP4-VER.TLE` and `tcppver.out` (33 satellites, AIAA 2006-6753).
   - One frozen CelesTrak OMM JSON snapshot (`active` or LEO group, 200+ objects) + one OMM CSV snapshot, saved with `manifest.json` and SHA-256 digest.
   - One epoch-matched CelesTrak SOCRATES Plus CSV report downloaded from the same GP update window.

### Exit Gate (Pass/Fail)
- `pip install -e ".[dev]"` succeeds in a clean virtual environment.
- `ruff check .`, `mypy src/`, and `pytest` all execute cleanly (0 errors).
- All four fixture files exist under `tests/fixtures/` and their SHA-256 hashes are recorded.
- `astropy` and `Skyfield` do **not** appear anywhere in `pyproject.toml`.

---

## Phase 2: Architecture & Interface Freeze

**Objective:** Freeze module boundaries, data schemas, and CLI contracts so Phase 3 implementation stays decoupled and testable.

### Entry Gate
- Phase 1 Exit Gate passed.

### Deliverables
1. **7-Module One-Way Dependency DAG (`src/orbitguard/`):**
   - `models.py` ← `{catalog.py, propagator.py}` ← `screening.py` ← `{reporting.py, plotting.py}` ← `cli.py`
   - Module stubs created with docstrings and explicit physical units (`km`, `km/s`, `s`, UTC) in all public signatures.
2. **Core Protocol Freeze (`propagator.py`):**
   - `Propagator` protocol defining `propagate_grid(times)` and `propagate_pair(i, j, t)` returning TEME position (`km`), velocity (`km/s`), and error flags.
3. **Data & Output Schema Freeze (`models.py`):**
   - `OMMRecord` (Pydantic v2, unbounded `int`/`str` `NORAD_CAT_ID` supporting 6+ digit IDs post–July 11, 2026, `0 <= eccentricity < 1`, `0 <= inclination <= 180`, `mean_motion > 0`, ISO-8601 `EPOCH`).
   - `ScreeningConfig` (`t_start`, `t_end`, `coarse_step_s=30.0`, `threshold_km=5.0`, `max_element_age_days=7.0`, `v_rel_max_kms=16.0`, `curv_margin_km=15.0`).
   - `ConjunctionCandidate` (CCSDS 508.0-B-1–inspired JSON/CSV fields with explicit `_KM` / `_KMS` suffixes, `RELATIVE_POSITION_RIC_KM`, `OPERATIONAL_STATUS="NON_OPERATIONAL_SCREENING_CANDIDATE"`, `INPUT_CATALOG_SHA256`, `CONFIG_SHA256`, `STALE_WARNING`).
   - `SnapshotManifest` (`source_url`, `fetched_utc`, `sha256`, `record_count`, `http_etag`, `orbitguard_version`).
4. **CLI Contract Freeze (`cli.py`):**
   - Four subcommands defined with Typer signatures: `orbitguard fetch`, `orbitguard screen`, `orbitguard plot`, `orbitguard validate-socrates`.
5. **Import-Boundary Test (`tests/unit/test_architecture.py`):**
   - Automated AST/import test enforcing NFR-06 (`screening.py` and `propagator.py` import zero HTTP, plotting, or CLI modules).

### Exit Gate (Pass/Fail)
- `mypy --strict src/` passes on all stubs and Pydantic models.
- `pytest tests/unit/test_architecture.py` passes (verifying the one-way DAG and NFR-06 isolation).
- `orbitguard --help` prints all 4 subcommands and their flags.

---

## Phase 3: Staged Implementation (4 Sequential Iterations)

**Objective:** Build the working system incrementally—proving mathematical correctness on a 2-satellite synthetic prototype first, then real SGP4 propagation, then small-catalog screening, then 200+ object scale and SOCRATES benchmarking.

### Iteration 1 — Stage A: Synthetic 2-Sat MVP Prototype (4–8 hrs)

**Goal:** Deliver the first working prototype that proves the TCA root-finder, boundary handling, and RIC decomposition against closed-form analytical ground truth—before touching CelesTrak or SGP4.

- **Entry Gate:** Phase 2 Exit Gate passed.
- **Implementation:**
  - Complete `models.py` (`ScreeningConfig`, `ConjunctionCandidate`).
  - Implement `Propagator` protocol in `propagator.py` plus an `AnalyticalPropagator` test helper supporting linear crossing trajectories and circular 2-body orbits with known exact TCA, miss distance, and relative velocity.
  - Implement Stage 2 refinement in `screening.py`:
    - Range-rate numerator $f(t) = \mathbf{r}_{\text{rel}}(t)\cdot\mathbf{v}_{\text{rel}}(t)$ solved with `scipy.optimize.brentq(..., xtol=1e-4)` on sign-change brackets.
    - Fallback to `scipy.optimize.minimize_scalar(..., method="bounded", options={"xatol": 1e-4})` on $d^2(t)$ when sign-change bracketing fails on a small-distance interval.
    - Window boundary checks at $t_{\text{start}}$ (if $f(t_0) > 0$) and $t_{\text{end}}$ (if $f(t_{T-1}) < 0$).
    - Grid-boundary deduplication within `1e-2` s while preserving distinct multi-orbit encounters.
    - Primary-object **RIC** ($\hat{\mathbf{R}}, \hat{\mathbf{I}}, \hat{\mathbf{C}}$) decomposition at TCA.
  - Write Tier-2 synthetic tests (`tests/validation/test_synthetic.py`): head-on mid-step ($15\text{ km/s}$, $t^* = t_k + \Delta t/2$ at $\Delta t = 60\text{ s}$), boundary TCAs, slow overtaking drift, multi-encounter per pair, and non-intersecting shells.
- **Exit Gate (Pass/Fail):**
  - All Tier-2 synthetic scenarios pass NFR-02: $|\Delta\text{TCA}| \le 0.01\text{ s}$, $|\Delta d_{\min}| \le 10^{-4}\text{ km}$ (0.1 m), $|\Delta v_{\text{rel}}| \le 10^{-6}\text{ km/s}$, **0% false negatives**, **0% false positives**.
  - RIC unit vectors satisfy orthonormality ($\|\hat{\mathbf{R}}\|=\|\hat{\mathbf{I}}\|=\|\hat{\mathbf{C}}\|=1$, pairwise dot products $< 10^{-12}$) and $\|\mathbf{r}_{\text{RIC}}\| = \|\mathbf{r}_{\text{TEME}}\|$ within $10^{-12}\text{ km}$.

---

### Iteration 2 — Stage B: Real 2-Sat Pipeline & Vallado Verification (4–6 hrs)

**Goal:** Connect real CelesTrak OMM ingestion, caching, snapshot provenance, and `SGP4Propagator`, and verify propagation accuracy against Vallado's official 33-satellite reference suite.

- **Entry Gate:** Iteration 1 Exit Gate passed.
- **Implementation:**
  - Complete `catalog.py`:
    - CelesTrak GP fetcher (`FORMAT=json` primary, `FORMAT=csv` secondary) using `requests_cache.CachedSession(backend="sqlite", expire_after=timedelta(hours=2))`, identifying `User-Agent`, `Accept-Encoding: gzip`, and immediate fail-fast abort (zero retries) on HTTP `403`/`429` or any non-200 status.
    - Immutable snapshot writer (`data/snapshots/<YYYYMMDDTHHMMSSZ>_<group>/raw.json` + `manifest.json` with SHA-256).
    - OMM JSON/CSV parser into validated `OMMRecord` objects (rejecting malformed rows with structured error logs; flagging `STALE_WARNING=True` when `|TCA - EPOCH| > 7 days`).
    - Test-only TLE loader for `SGP4-VER.TLE`.
  - Complete `SGP4Propagator` in `propagator.py`:
    - Initialize via `sgp4.omm.initialize` with explicit **WGS-72** constants.
    - Vectorized grid propagation via `SatrecArray.sgp4` using split Julian Dates `(jd, fr)` (`jday_datetime` at boundaries, `fr0 + dt/86400.0` in inner loops).
    - Explicit SGP4 error-code inspection (`e != 0`): log object ID/epoch and exclude errored states rather than emitting `NaN`s.
  - Write unit tests for `catalog.py` (100% mocked HTTP: 200, 403, 429, cache hit, malformed OMM, 6-digit `NORAD_CAT_ID` e.g. `100123`, stale flag).
  - Write Tier-1 validation test (`tests/validation/test_vallado.py`) comparing `SGP4Propagator` against `SGP4-VER.TLE` and `tcppver.out` across all 33 satellites.
- **Exit Gate (Pass/Fail):**
  - `pytest tests/validation/test_vallado.py` passes NFR-01: max position error $\le 10^{-6}\text{ km}$ (1 mm), max velocity error $\le 10^{-9}\text{ km/s}$, 100% SGP4 error-code match across all 33 satellites.
  - Mocked HTTP tests verify 0 retries on 403/429 and SHA-256 manifest integrity.
  - Two real satellites from the frozen OMM JSON fixture propagate and compute relative TEME/RIC separation end-to-end offline.

---

### Iteration 3 — Stage C: Small Catalog (25–50 Objects) & End-to-End CLI (8–14 hrs)

**Goal:** Add multi-object spatial screening (Stages 0 & 1), structured CDM-inspired reporting, CLI commands, and property-based tests on 25–50 real satellites.

- **Entry Gate:** Iteration 2 Exit Gate passed.
- **Implementation:**
  - Complete `screening.py`:
    - **Stage 0 (Hoots Apogee/Perigee Shell Filter):** Compute $a = (\mu/n^2)^{1/3}$, $r_p = a(1-e)$, $r_a = a(1+e)$; prune pairs where $\max(r_{p,A}, r_{p,B}) - \min(r_{a,A}, r_{a,B}) > D_{\text{thresh}} + 50\text{ km}$.
    - **Stage 1 (`cKDTree` Coarse Screening):** Query `cKDTree(R[:, k, :]).query_pairs(r=R_coarse, output_type="ndarray")` per epoch using:
      $$R_{\text{coarse}} = D_{\text{thresh}} + v_{\text{rel,max}}\frac{\Delta t}{2} + \delta_{\text{curv}}$$
      ($260\text{ km}$ at $\Delta t = 30\text{ s}$ or $500\text{ km}$ at $\Delta t = 60\text{ s}$ for LEO $v_{\text{rel,max}} = 16\text{ km/s}$, $\delta_{\text{curv}} = 15\text{ km}$; $v_{\text{rel,max}} = 22\text{ km/s}$ for eccentric/GTO).
    - Wire Stages 0 → 1 → 2 end-to-end with multi-encounter deduplication and run metrics (objects, pairs filtered, candidates, propagation evaluations, wall-clock seconds, peak RSS).
  - Complete `reporting.py`:
    - Export JSON and flattened CSV candidate reports conforming to the Section 6 schema (`OPERATIONAL_STATUS: NON_OPERATIONAL_SCREENING_CANDIDATE`, `_KM` / `_KMS` units, `INPUT_CATALOG_SHA256`, `CONFIG_SHA256`).
  - Wire `orbitguard fetch` and `orbitguard screen` in `cli.py` (supporting `--snapshot <dir>` / `--offline` and config file / CLI flag overrides).
  - Add `hypothesis` property-based tests: pair-order symmetry (`screen(A, B) == screen(B, A)` in distance/TCA) and coarse-step invariance ($\Delta t = 15\text{ s}, 30\text{ s}, 60\text{ s}$ find the exact same encounters).
- **Exit Gate (Pass/Fail):**
  - `orbitguard screen --snapshot tests/fixtures/<small_50>` runs end-to-end offline and outputs valid JSON and CSV matching the Pydantic schema.
  - All `hypothesis` property tests pass (symmetry and step invariance).
  - Brute-force pairwise check on a 25-object / 6-hour slice confirms 0 missed candidates compared to the Hoots + `cKDTree` pipeline.

---

### Iteration 4 — Stage D: Expanded Scale (200+ Objects), Plotting & SOCRATES Benchmark (8–16 hrs)

**Goal:** Verify laptop-scale performance at 200–1,000+ LEO objects, build interactive Plotly encounter reports, and implement `orbitguard validate-socrates`.

- **Entry Gate:** Iteration 3 Exit Gate passed.
- **Implementation:**
  - Benchmark and profile `screening.py` + `SatrecArray` on $N = 200$ LEO objects over 7 days ($\Delta t = 30\text{ s}$, $T = 20{,}161$ epochs) and stress-test at $N = 1{,}000+$ LEO objects. Eliminate any hot-loop Python overhead or excessive temporary allocations.
  - Complete `plotting.py` and `orbitguard plot`:
    - Generate standalone interactive Plotly HTML files: (1) relative distance $d(t)$ around TCA with the `D_thresh` line, and (2) 3D TEME/RIC encounter trajectory geometry around TCA.
  - Complete SOCRATES reconciliation in `reporting.py` and `orbitguard validate-socrates`:
    - Parse local CelesTrak SOCRATES Plus CSV, match pairs by NORAD IDs + TCA window on epoch-matched snapshots, and compute recall, $|\Delta\text{TCA}|$, $|\Delta d_{\min}|$, and $|\Delta v_{\text{rel}}|$ summary statistics.
  - Write Tier-3 validation test (`tests/validation/test_socrates.py`) against the frozen SOCRATES CSV fixture.
- **Exit Gate (Pass/Fail):**
  - **Performance Gate (NFR-03):** $N = 200$ LEO objects over 7 days at $\Delta t = 30\text{ s}$ completes in **$\le 15\text{ s}$** (24 h in **$\le 2\text{ s}$**) with **$< 512\text{ MB}$** peak RSS on laptop CPU.
  - **Tier-3 Gate:** `orbitguard validate-socrates` achieves **$\ge 95\%$ recall** on epoch-matched pairs with $|\Delta\text{TCA}| \le 1.0\text{ s}$, $|\Delta d_{\min}| \le 0.1\text{ km}$, and $|\Delta v_{\text{rel}}| \le 0.01\text{ km/s}$.
  - `orbitguard plot` generates valid, non-empty HTML files for detected candidates.

---

## Phase 4: System Verification & Validation Gate

**Objective:** Run a full, frozen, offline verification pass across all requirements before release preparation.

### Entry Gate
- Phase 3 (Iterations 1–4) Exit Gates all passed. Feature code is frozen (bug fixes only).

### Deliverables
1. Full offline test suite run (`pytest --disable-socket`) covering unit tests, Tier-1 Vallado, Tier-2 Synthetic + `hypothesis`, Tier-3 SOCRATES, and NFR-06 import-boundary checks.
2. Bit-for-bit reproducibility check (NFR-04): two back-to-back runs of `orbitguard screen` on the same snapshot + config produce identical `TCA`, `MISS_DISTANCE_KM`, and `RELATIVE_SPEED_KMS` values.
3. Static analysis pass (`ruff check .`, `ruff format --check .`, `mypy --strict src/`).
4. GitHub Actions CI workflow (`.github/workflows/ci.yml`) running lint, type-check, and 100% offline `pytest`.

### Exit Gate (Pass/Fail)
- 100% of unit, integration, property, and Tier 1–3 validation tests pass offline.
- `ruff` and `mypy --strict` report 0 warnings/errors.
- Reproducibility check shows exact match on all numerical fields across repeated runs.
- CI pipeline is green on a clean checkout.

---

## Phase 5: Packaging, Docs & `v1.0.0` Release

**Objective:** Finalize user-facing documentation, record validation evidence, verify clean installation, and tag `v1.0.0`.

### Entry Gate
- Phase 4 Exit Gate passed.

### Deliverables
1. `README.md`: honest non-operational positioning, quickstart CLI examples (`fetch`, `screen`, `plot`, `validate-socrates`), and SGP4/TEME limitations.
2. `docs/validation_report.md`: recorded results from Tier-1 Vallado (max pos/vel error, error-code match), Tier-2 Synthetic + `hypothesis`, Tier-3 SOCRATES recall/deltas (with residual differences explained), and $N=200$ / $N=1{,}000$ runtime + peak RSS benchmarks.
3. Clean package build (`python -m build` / `pip install .` in a fresh venv) confirming CLI entry points work outside the repo directory.
4. Annotated git tag `v1.0.0` and release notes summarizing verified capabilities and explicit exclusions.

### Exit Gate (Pass/Fail)
- All 7 items in `description.md` Section 11 (v1.0 Definition of Done) are checked off with verifiable command outputs.
- Fresh-venv install passes `orbitguard screen --snapshot ...` and `orbitguard plot`.

---

## What to Watch Out For (Phase-by-Phase Pitfalls)

Every pitfall below is a real failure mode in SGP4 conjunction screening. Check these explicitly at the phase where they arise:

### Phase 1 & Phase 2
- **CCSDS `m` vs. `km` unit confusion:** Strict CCSDS 508.0-B-1 CDMs mandate `MISS_DISTANCE` in **meters** and `RELATIVE_SPEED` in **m/s**, whereas SGP4 outputs **km** and **km/s**. Never reuse bare CCSDS field names for km values—always keep the `_KM` / `_KMS` suffixes (`MISS_DISTANCE_KM`, `RELATIVE_SPEED_KMS`) and document the unit difference in `reporting.py`.
- **5-digit NORAD catalog exhaustion (July 11, 2026):** Legacy TLE feeds omit objects with catalog numbers `100000+`. Never type `NORAD_CAT_ID` as a 5-char fixed string or depend on `FORMAT=tle` in production—use OMM JSON/CSV and unbounded `int`/`str` IDs from Day 1.

### Phase 3 — Iteration 1 (Stage A)
- **Cartesian $(\mathbf{r}_0, \mathbf{v}_0)$ vs. SGP4 Brouwer mean elements trap:** You cannot feed arbitrary osculating Cartesian states into SGP4 and expect an analytical 2-body TCA, because SGP4 requires Brouwer mean elements and applies $J_2$–$J_4$ + drag. Always run Stage A against `AnalyticalPropagator` behind the `Propagator` protocol—do not try to "hack" SGP4 into matching a Keplerian test case.
- **Optimizer chatter below the ~20.1 µs split-JD precision floor:** Setting `brentq` or `minimize_scalar` tolerances tighter than `1e-4` s (0.1 ms) hits `python-sgp4`'s `(jd, fr)` floating-point floor (~20.1 µs), causing wasted evaluations or convergence failures. Lock `xtol = 1e-4` s.

### Phase 3 — Iteration 2 (Stage B)
- **CelesTrak HTTP 403 IP bans:** Polling CelesTrak repeatedly or retrying non-200 responses triggers automated ~2-hour IP blocks. Enforce `requests-cache` with a 2-hour SQLite TTL, abort immediately on `403`/`429`, and run all development/tests via `--snapshot` / `--offline`.
- **Silent `NaN` states from SGP4 error codes (`e != 0`):** Decayed satellites or malformed GP elements produce non-zero SGP4 error codes (`1–6`) and `NaN` positions/velocities. Always inspect the `e` array returned by `SatrecArray.sgp4`, log the object ID and epoch, and mask errored states before passing arrays into `cKDTree` (which will raise or misbehave on `NaN`s).
- **WGS-72 vs. WGS-84 mismatch:** NORAD GP elements are fit with WGS-72 constants (`python-sgp4` default when initialized via `omm.initialize` with `WGS72`). Mixing WGS-84 into `SGP4Propagator` will fail Tier-1 Vallado checks.

### Phase 3 — Iteration 3 (Stage C)
- **60 s fast-encounter skipping (>98% false negatives):** Two counter-rotating 500 km LEO satellites close at $v_{\text{rel}} \approx 15.2\text{ km/s}$, crossing a 5 km sphere's 10 km chord in **0.66 s** while a 60 s coarse step covers **~912 km**. Checking $d(t_k) \le 5\text{ km}$ on coarse samples will miss nearly every head-on encounter. Always enforce $R_{\text{coarse}} = D_{\text{thresh}} + v_{\text{rel,max}}\frac{\Delta t}{2} + \delta_{\text{curv}}$ ($260\text{ km}$ at $\Delta t = 30\text{ s}$, $500\text{ km}$ at $\Delta t = 60\text{ s}$ for LEO).
- **Grid-boundary duplicate TCAs vs. multi-orbit encounters:** When a true TCA lands right on a coarse grid point $t_k$, both $[t_{k-1}, t_k]$ and $[t_k, t_{k+1}]$ can report the same event. Deduplicate per-pair TCAs within `1e-2` s—do **not** collapse a pair to a single minimum over the whole 7-day window, or you will drop legitimate repeat encounters on subsequent orbits.

### Phase 3 — Iteration 4 (Stage D) & Phase 4
- **19.35 GB 4D NumPy broadcast OOM:** Computing all pairwise differences at once with `R[:, None, :, :] - R[None, :, :, :]` for $N=200$, $T=20{,}161$ allocates `(200, 200, 20161, 3)` × 8 bytes = **19.35 GB** and crashes a laptop. Never build a 4D pairwise tensor; loop over epochs $k$ and query `cKDTree(R[:, k, :])` (peak RAM stays under ~250–512 MB).
- **Astropy-in-loop slowdown:** Never pull `astropy.time.Time` into inner propagation or root-finding loops (~100–500 µs per call adds minutes of overhead). Keep `astropy` out of v1.0 entirely and use `jday_datetime` at boundaries + float second offsets `fr0 + dt/86400.0` inside `brentq`.
- **SOCRATES epoch mismatch in Tier-3 validation:** CelesTrak updates GP elements every 2 hours and runs SOCRATES Plus 3×/day. Comparing an OrbitGuard snapshot fetched hours apart from the SOCRATES CSV run will produce multi-kilometer in-track discrepancies (~1–3 km/day SGP4 drift) that look like bugs in your screener. Always pair `validate-socrates` with a GP snapshot fetched from the same update window, filter comparisons to epoch-matched OMMs, and document any residual catalog-update deltas in `docs/validation_report.md`.
