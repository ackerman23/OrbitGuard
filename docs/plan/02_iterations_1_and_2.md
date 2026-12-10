# Iterations 1 & 2 — Synthetic 2-Sat MVP and Real SGP4 Pipeline (M1 & M2)

This guide covers the first two implementation milestones after the M0 ground floor is in place:

- **Milestone M1 (Iteration 1 — Synthetic 2-Sat MVP):** Prove the core TCA, miss-distance, and RIC math end-to-end on controlled synthetic orbits before introducing CelesTrak or SGP4.
- **Milestone M2 (Iteration 2 — Real Data & SGP4):** Connect real CelesTrak OMM catalogs safely and verify `SGP4Propagator` against Vallado's official 33-satellite reference suite.

These are working guidelines, not rigid contracts. Adjust field names, helper layouts, or edge-case heuristics as you learn from real data.

---

## Iteration 1 — Milestone M1: Synthetic 2-Sat MVP

**Estimated effort:** ~4–8 hours  
**Prerequisite:** M0 (repo layout, `pyproject.toml`, offline `pytest --disable-socket`, `ruff`/`mypy` passing).

### Objective
Build the smallest working prototype of ORBITGUARD's core mathematics: given two satellites with known trajectories, bracket the closest approach, refine TCA accurately, and compute miss distance, relative speed, and primary-frame RIC components.

Using an analytical propagator first avoids the classic SGP4 trap: SGP4 expects Brouwer mean elements and applies $J_2$–$J_4$ + drag perturbations, so arbitrary Cartesian initial states $(\mathbf{r}_0, \mathbf{v}_0)$ will not match a 2-body analytical ground truth. Separating propagation from screening lets you verify the screening math to near machine precision first.

### Components to Build

1. **`models.py` (Minimal Initial Schemas)**
   - Start with only the Pydantic v2 models needed for two-satellite screening:
     - `ScreeningConfig` (time window `[t_start, t_end]`, `coarse_step_s`, `threshold_km`, `v_rel_max_kms`, `curv_margin_km`).
     - `ConjunctionCandidate` (object identifiers, `tca`, `miss_distance_km`, `relative_speed_kms`, TEME relative position/velocity vectors, primary-frame RIC position vector, and non-operational status tag).
   - Defer OMM catalog ingestion fields (`OMMRecord`, `SnapshotManifest`) to M2 so M1 stays small.

2. **`propagator.py` (`Propagator` Protocol + `AnalyticalPropagator`)**
   - Define a thin `Propagator` protocol with two core methods:
     - Batch propagation onto a coarse time grid (`propagate_grid`), returning `(R, V)` arrays of shape `(N, T, 3)` in `km` and `km/s` plus validity flags.
     - Single-pair evaluation at an arbitrary scalar time `t` (`propagate_pair`) for live TCA refinement.
   - Implement an `AnalyticalPropagator` (in tests or a small test helper) supporting:
     - Constant-velocity straight-line trajectories (exact closed-form TCA, ideal for testing head-on 15 km/s crossings and exact $d=0$ collisions).
     - Simple circular 2-body orbits (tests orbital curvature and non-zero angular momentum for RIC basis vectors).

3. **Core Pair Refinement & Geometry (early `screening.py`)**
   - Coarse sampling of a single pair over `[t_start, t_end]` at `coarse_step_s`.
   - Interval bracketing via the range-rate numerator $f(t) = \mathbf{r}_{\text{rel}}(t) \cdot \mathbf{v}_{\text{rel}}(t)$:
     - When $f(t_k) < 0$ and $f(t_{k+1}) > 0$, solve $f(t) = 0$ on live `propagate_pair` calls using `scipy.optimize.brentq(..., xtol=1e-4)`.
     - Fallback to `scipy.optimize.minimize_scalar` on $d^2(t) = \mathbf{r}_{\text{rel}}\cdot\mathbf{r}_{\text{rel}}$ (`method="bounded"`, `options={"xatol": 1e-4}`) if a flagged interval lacks a clean sign change.
   - Window boundary checks at $t_{\text{start}}$ (if $f(t_0) > 0$) and $t_{\text{end}}$ (if $f(t_{T-1}) < 0$).
   - Primary-frame RIC decomposition at TCA ($\hat{\mathbf{R}}, \hat{\mathbf{C}}, \hat{\mathbf{I}}$) and threshold filtering ($d(\text{TCA}) \le D_{\text{thresh}}$).

*(See [calculations_and_math.md](../calculations_and_math.md) Sec. 5–6 for the full equations.)*

### Tests & Debugging Focus

- **Tier-2 Synthetic Scenarios (`tests/validation/test_synthetic.py`):**
  - **Mid-step head-on encounter:** $v_{\text{rel}} = 15\text{ km/s}$ with $t^*$ placed exactly at the midpoint $t_k + \Delta t/2$ at $\Delta t = 60\text{ s}$ (verifies fast encounters aren't skipped).
  - **Exact collision ($d_{\min} = 0$):** confirms `brentq` on $f(t)$ handles the $d=0$ case smoothly without a cusp failure.
  - **Boundary TCAs:** encounters occurring at $t_{\text{start}}$ or $t_{\text{end}}$.
  - **Slow parallel drift:** low relative velocity ($< 0.1\text{ km/s}$) grazing inside $D_{\text{thresh}}$.
  - **Non-encounter control:** two orbits staying safely above $D_{\text{thresh}}$ produce zero candidates.
  - **RIC norm check:** $\|\mathbf{r}_{\text{rel,RIC}}\|_2 \approx \|\mathbf{r}_{\text{rel,TEME}}\|_2$ to floating-point precision.
- **Target accuracy:** $|\Delta\text{TCA}| \le 0.01\text{ s}$, $|\Delta d_{\min}| \le 10^{-4}\text{ km}$, $|\Delta v_{\text{rel}}| \le 10^{-6}\text{ km/s}$, 0% false negatives / false positives.
- **Debugging tips:**
  - If `brentq` raises `ValueError: f(a) and f(b) must have different signs`, log `(t_k, t_{k+1}, d(t_k), d(t_{k+1}), f(t_k), f(t_{k+1}))` — usually caused by either a boundary minimum or a bracket missing the coarse-radius trigger.
  - For any surprising miss, write a 10-line temporary script (or quick matplotlib/plotly plot) sampling $d(t)$ and $f(t)$ at 0.1 s resolution across `[t_k, t_{k+1}]` to visually inspect the root before touching solver tolerances.

### Adaptable Checkpoints (What Might Change)
- **Ready to move to M2 when:** You have a working two-satellite prototype passing all Tier-2 synthetic tests offline with `ruff` and `mypy` green.
- **Expected to evolve:** Exact `ConjunctionCandidate` / `ScreeningConfig` field names, how `propagate_pair` takes time (float seconds offset vs. `datetime`), and whether the `minimize_scalar` fallback is rarely or frequently triggered. Don't lock these prematurely.

---

## Iteration 2 — Milestone M2: Real Data & SGP4

**Estimated effort:** ~4–6 hours  
**Prerequisite:** M1 passing.

### Objective
Connect real orbital data from CelesTrak (respecting its 2-hour update policy and 6+ digit NORAD IDs) and implement `SGP4Propagator`, verifying it against Vallado's official 33-satellite SGP4 reference suite.

### Components to Build

1. **`models.py` (Catalog & Provenance Additions)**
   - Add `OMMRecord` validating required CCSDS OMM fields (`0 <= eccentricity < 1`, `0 <= inclination <= 180`, `mean_motion > 0`, ISO-8601 `EPOCH`, unbounded `int`/`str` `NORAD_CAT_ID` to support 6+ digit objects following the July 11, 2026 5-digit catalog exhaustion).
   - Add `SnapshotManifest` (`source_url`, `fetched_utc`, `sha256`, `record_count`, `http_etag`, `orbitguard_version`) and stale-age check (`|TCA - EPOCH| > 7 days` $\to$ `STALE_WARNING = true`).

2. **`catalog.py` (CelesTrak Client, Caching & Snapshots)**
   - Fetch CelesTrak GP feeds via `requests-cache` (`CachedSession`, SQLite backend, `expire_after=timedelta(hours=2)`), sending an identifying `User-Agent` and `Accept-Encoding: gzip`.
   - **Fail fast on non-200 HTTP responses** (especially `403` / `429`): zero automatic retries, raising a typed exception so scripts never trigger a CelesTrak IP ban.
   - Support **OMM JSON** (`FORMAT=json`) as primary and **OMM CSV** (`FORMAT=csv`) via stdlib `csv.DictReader` as secondary (keeping `sgp4` strictly isolated inside `propagator.py`).
   - Write unmodified raw bytes + `manifest.json` with SHA-256 digest into `data/snapshots/<timestamp>_<group>/`, and support loading directly from local `--snapshot` directories offline.

3. **`propagator.py` (`SGP4Propagator`)**
   - Wrap `python-sgp4` (`Satrec`, `SatrecArray`, `omm.initialize(..., WGS72)`, `jday_datetime`) behind the `Propagator` protocol from M1.
   - Lock **WGS-72** constants explicitly.
   - Check the SGP4 error array `e` on every propagation call; log and mask/exclude any state with `e != 0` (`1–6`, e.g., decayed satellites or invalid elements) so `NaN`s never reach downstream screening.
   - Convert timestamps to `(jd, fr)` at boundaries and step inner loops with float second offsets (`fr0 + dt / 86400.0`), keeping `xtol = 1e-4` s safely above the ~20.1 µs split-JD precision floor.
   - Include a small TLE loader strictly for the `SGP4-VER.TLE` test fixture.

### Tests & Debugging Focus

- **Mocked HTTP & Snapshot Tests (`tests/unit/test_catalog.py`):**
  - Test HTTP `200` (JSON & CSV), cache hit on second call, hard abort on `403`/`429` with zero retries, SHA-256 manifest verification, 6-digit `NORAD_CAT_ID` parsing (e.g., `100123`), malformed-record rejection, and stale-element flagging (`> 7 days`).
- **Tier-1 Vallado Reference Test (`tests/validation/test_vallado.py`):**
  - Run `SGP4Propagator` against frozen `SGP4-VER.TLE` and compare every timestamp against `tcppver.out` (33 satellites).
  - **Target accuracy:** position error $\le 10^{-6}\text{ km}$ ($1\text{ mm}$), velocity error $\le 10^{-9}\text{ km/s}$, and 100% SGP4 error-code match.
- **Real 2-Sat Smoke Test:**
  - Propagate two frozen real OMM records (e.g., ISS + another LEO object from a small local snapshot fixture) through the M1 pair screener to verify the full `catalog` $\to$ `SGP4Propagator` $\to$ `screening` seam works end-to-end.
- **Debugging tips:**
  - If Vallado tests fail by ~100 m–1 km over a few days, check the gravity model first—accidentally passing `WGS84` instead of `WGS72` is the #1 cause.
  - If Vallado tests fail by a few metres at every step, check how `EPOCH` or `(jd, fr)` is constructed (UTC vs. local timezone, or `jday` rounding).
  - Inspect `sat.error` / `e` array values directly if real CelesTrak records produce `NaN`s—decayed objects (`e == 6`) are common in debris groups.

### Adaptable Checkpoints (What Might Change)
- **Ready to move to M3 when:** `catalog.py` fetches/caches/loads snapshots cleanly offline, `SGP4Propagator` passes all 33 Vallado reference satellites within tolerance, and two real satellites propagate cleanly through the M1 screener.
- **Expected to evolve:** Additional CelesTrak query selectors (`CATNR`, `INTDES`, `NAME` beyond `GROUP`), extra fields in `manifest.json`, or how `SGP4Propagator` represents masked/errored epochs (boolean mask vs. filtered object list) once you scale to 25–200 satellites in M3.
