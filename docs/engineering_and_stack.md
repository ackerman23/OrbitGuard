# Engineering Standards & Stack Architecture

How I structured ORBITGUARD to keep the astrodynamics math clean, testable offline, and isolated from HTTP, plotting, and CLI code.

---

## 1. Python Package Layout (22 Modules, One-Way DAG)

Everything under `src/orbitguard/` follows a flat **22-module** layout with a strict one-way dependency graph:

```text
models.py  <--  {_native.py, frames.py, ccsds.py, catalog.py, ephemeris.py, propagator.py, numerical.py, risk.py}  <--  {screening.py, events.py, maneuver.py, intelligence.py}  <--  reporting.py  <--  {plotting.py, connectors.py, api.py, archive.py, mcp_server.py, widget.py, server.py, cli.py}
```

**The main rule I enforce:** Third-party libraries stay inside the single module that owns them. `sgp4`, `requests_cache`, `plotly`, and `typer` never leak across boundaries. Between modules, data moves strictly as Pydantic v2 models (`models.py`) or plain NumPy `float64` arrays. In `tests/unit/test_package_layout.py`, AST import checks verify that the core math/data modules (`frames.py`, `ccsds.py`, `propagator.py`, `screening.py`, `risk.py`) never import HTTP, plotting, or CLI libraries (`requests`, `requests_cache`, `plotly`, `typer`, `pandas`), and that `frames.py`, `ccsds.py`, `screening.py`, and `risk.py` never import `sgp4`.

---

## 2. Module-by-Module Breakdown

### `models.py` — Data Contracts & Config (`pydantic` v2, `pydantic-settings`)
Pure validated schemas with zero I/O, HTTP, or propagation code:
- `OMMRecord`: Pinned to the CCSDS 502.0-B-3 OMM schema with unbounded string `NORAD_CAT_ID` (ready for 6-digit catalog IDs after the July 11, 2026 rollover), freshness tier helpers (`FRESH`, `MODERATE`, `AGING`, `STALE`), and empirical SGP4 in-track drift estimates.
- `EphemerisState` & `EphemerisSegment`: Tabulated inertial state vectors and optional 6×6 symmetric `CovarianceMatrix` blocks from CCSDS OEM/OCM files, with `to_proxy_omm()` for Hoots shell bounds.
- `ScreeningConfig`: Loads window bounds, `coarse_step_s`, `threshold_km`, `xtol_s`, `dedup_tol_s`, `hbr_km`, `primary_ids`, and maneuver thresholds, and computes canonical `config_sha256()` across all of them.
- `ConjunctionCandidate`: CDM-inspired output tagged `NON_OPERATIONAL_SCREENING_CANDIDATE` with explicit `_KM`/`_KMS` units, RIC decomposition, drift bands, maneuver flags, and $P_c$ / $P_{c,\max}$ fields.

### `catalog.py` — CelesTrak Client & Frozen Snapshots (`requests-cache`)
- Enforces CelesTrak's 2-hour update cadence via SQLite `requests-cache` (`data/cache/celestrak`), URL-encodes and validates group names, sends an identifying `User-Agent`, and aborts immediately with zero retries on any non-200 status.
- Writes unmodified raw bytes + `manifest.json` (SHA-256, ETag, record count) under `data/snapshots/`.
- Enforces configurable payload size (100 MiB) and record-count (250k) safety caps before reading untrusted snapshots.
- Includes `detect_maneuver_jumps()` to compare semi-major axis and mean motion against a previous snapshot.

### `ephemeris.py` & `ccsds.py` — Full CCSDS CDM (508.0-B-1) & ODM (502.0-B-3) KVN/XML
- `ephemeris.py`: Pure-Python parser for KVN OEM 2.0/3.0 (including 4-column position-only tables and `LINEAR` interpolation) and OCM 3.0 (`TRAJ`, `COV`, `PHYS`, `MAN` in any order), with 50 MiB / 500k-line safety caps enforced before parsing.
- `ccsds.py`: Full KVN and SANA NDM/XML (`505.0-B-2`) read/write for **CDM**, **OEM**, **OCM**, **OPM**, and **OMM**, `candidate_to_cdm()` export, XXE/DOCTYPE blocking, PSD covariance checks, and `validate_ccsds_xml()` (structural SANA check + optional `lxml` `.xsd` hook).

### `frames.py` — IAU-2000A/2006 CIO Frames, Time Scales & IERS EOP (`pyerfa`, `numpy`)
- Isolated astrodynamics frame & time module (zero HTTP, UI, or SGP4 imports, enforced in `tests/unit/test_package_layout.py`).
- Wraps `pyerfa` (SOFA/ERFA C library) for `UTC`, `TAI`, `TT`, `TDB`, `GPS`, and `UT1` conversions, IAU-2006/2000A CIO frame transforms (`GCRF`, `EME2000`/`J2000`, `MOD`, `TOD`, `TEME`, `ITRF`/`ECEF` with $\boldsymbol{\omega}_E \times \mathbf{r}$ Coriolis velocity term), local orbital frames (`RTN`/`UVW`/`NTW`/`TNW`/`VNC`), and offline-safe `EOPTable` (`finals2000A.all` + CSV).

### `_native.py` & `rust/orbitguard-core/` — Optional Rust Core (`pyo3` + `wasm32`)
- Single-source-of-truth Rust crate (`rust/orbitguard-core/`) compiling to both native Python wheels (`pyo3` + `rayon` + `rust-numpy` via `maturin`) and browser WebAssembly (`wasm32-unknown-unknown` + `wasm-bindgen`).
- Accelerates WGS-72 SGP4 batch propagation (`propagate_sgp4_batch`), multi-epoch 3D spatial-hash + Hoots + range-rate broad-phase (`screen_chunk_broadphase`), and Serra 2D $P_c$ / Alfano $P_{c,\max}$, with automatic fallback to pure Python (`ORBITGUARD_BACKEND=auto|rust|python`) and CI wheel builds in `.github/workflows/rust-core.yml`.

### `propagator.py` — Pluggable `Propagator` Protocol (`python-sgp4`)
Wraps all propagation behind a minimal `Propagator` protocol (`num_objects`, `propagate_grid`, `propagate_pair`):
- `SGP4Propagator`: Compiled C++ `SatrecArray` locked to `WGS72`, stepping split Julian Dates `(jd0, fr0 + dt / 86400.0)` and masking any non-zero SGP4 error codes (`e != 0`).
- `EphemerisPropagator`: Cached local cubic Hermite / high-order Lagrange interpolation over `EphemerisSegment` tables with optional IAU-76/FK5 `EME2000` $\to$ `TEME` rotation; returns error code `101` + `NaN` outside the valid span.
- `CompositePropagator`: Mixes operator OEM/OCM ephemerides with CelesTrak SGP4 objects in one screening run with zero changes to `screening.py`.
- `AnalyticalPropagator`: Exact closed-form two-body / linear orbits used by Tier-2 tests.
- `numerical.py` (`NumericalPropagator` & `OrekitPropagator`): Built-in zero-JVM Special Perturbations propagation uses SciPy `DOP853` (J2–J4 zonal gravity, $F_{10.7}/A_p$-scaled rotating drag, conical-eclipse SRP, Sun/Moon third-body), 42-state variational STM + SNC process-noise covariance propagation, and a CelesTrak space-weather CSV parser. `OrekitPropagator` implements direct lazy-imported Orekit 12.x (`orekit-jpype`) JVM bindings (`HolmesFeatherstoneAttractionModel`, `NRLMSISE00` + `DragForce`, conical `SolarRadiationPressure`, `ThirdBodyAttraction` Sun/Moon, `SolidTides`, `EphemerisGenerator` caching, and `MatricesHarvester` STM) while keeping core `pip install orbitguard` zero-JVM.

### `risk.py` — Isolated 2D Collision Probability Engine (`numpy`, `scipy`)
Strictly isolated (no `sgp4`, no HTTP, no UI). Implements:
- `project_to_bplane()`, `ensure_psd_covariance()` (Higham 1988 nearest-PSD repair), and `rotate_covariance_to_inertial()` (`TEME`, `EME2000`/`J2000`/`GCRF`/`ICRF`, `RTN`/`RSW`/`RIC`/`UVW`, `TNW`/`VNC`, `ITRF`/`ECEF`)
- Full 2D $P_c$ suite via `compute_pc_2d(..., method=...)`: Foster (`compute_pc_2d_principal`), Chan (`compute_pc_2d_chan`), Elrod (`compute_pc_2d_elrod`), Hall (`compute_pc_2d_hall`), and Serra et al. (`compute_pc_2d_serra`)
- `combine_covariances_casali()` (Casali 2018 scalar $\rho$ and CCSDS DCP cross-correlation), `compute_pc_dilution_curve()`, `resolve_missing_covariance()`, and `compute_alfano_pc_max()`
- 3D & statistical suite: `assess_rectilinear_validity()` (`2D_RECTILINEAR_INVALID` gate), `compute_pc_3d_hall()` (Coppola 2012 / Hall 2019 boundary-flux $N_c$ & $P_{c,3D}$ with curvilinear CW STM), `compute_pc_monte_carlo()` (crude + origin-shifted importance-sampled 3D MC with 95% CIs), and `assess_covariance_realism()` / `calibrate_covariance_scale()` (Mahalanobis $\chi^2$, KS, Cramér-von Mises)

### `screening.py` — Three-Stage Conjunction Screener (`numpy`, `scipy`)
Depends only on `models.py`, `propagator.py`, `risk.py`, `numpy`, and `scipy`:
- **Stage 0:** Full Hoots (1984) 3-filter pre-screening (regime-aware apsis shells + J2-safe geometric line-of-nodes distance + node-passage time-window overlap), $O(N \log N)$ pair counter, and pre-propagation Hoots subset pruning for 1-vs-all / M-vs-all screening (`propagate_subset_grid`).
- **Stage 1:** Exact 3D spatial-hash broad-phase (`_spatial_hash_pairs`) for all-vs-all and chunk-wide vectorized distance checks for `primary_indices`, with auto-chunking (~120 MB grid budget) and incremental delta-catalog rescreening (`screen_catalog_delta`).
- **Stage 2:** Vectorized range-rate endpoint pre-filter + `brentq` root-finding on $\mathbf{r}_{\text{rel}} \cdot \mathbf{v}_{\text{rel}} = 0$ (`xtol = 1e-4` s, optional `ThreadPoolExecutor` via `max_workers`), anisotropic RIC box/ellipsoid and Mahalanobis $k\sigma$ volumes (`evaluate_screening_volume`), and primary-frame RIC position + velocity decomposition (`RELATIVE_VELOCITY_RIC_KMS`).

### `events.py`, `maneuver.py`, `api.py`, `connectors.py`, `server.py`, `reporting.py`, `plotting.py`, and `cli.py`
- `events.py`: Multi-CDM and multi-run conjunction lifecycle tracker. Assigns deterministic `CONJUNCTION_EVENT_ID`s (`OG-EVT-<id1>-<id2>-<bucket>`), tracks time-series evolution of TCA, miss distance, RTN covariance shrinkage, $P_c(t_{\text{creation}})$, and Mahalanobis distance (`CONVERGING_THREAT` vs. `DILUTING_FALSE_ALARM`), and delivers deduplicated Green/Amber/Red alerts with hysteresis through pluggable stdlib-only `AlertSink` adapters (`WebhookAlertSink`, `SlackAlertSink`, `DiscordAlertSink`, `PagerDutyAlertSink`, `EmailSMTPSink`, `MemoryAlertSink`).
- `maneuver.py`: End-to-end "Should I Burn?" impulsive, continuous low-thrust EP, and propellantless differential-drag CAM optimizer. Implements the Yamanaka-Ankersen (2002) eccentric STM, re-solved post-burn TCA, Gates (1963) burn-execution covariance dispersion, single/multi-burn `scipy.optimize` (`SLSQP`) minimum-$\Delta v$ optimization + Pareto tradespace, `optimize_low_thrust_cam()` (with orbital eclipse shutdowns & thrust-arc covariance), `optimize_differential_drag_cam()` (CubeSat attitude-modulation zero-propellant CAM), `BurnPerturbedPropagator` secondary catalog re-screening (`< 5 km`), ground-station Go/No-Go commit deadlines, and SHA-256 signed JSON briefings.
- `api.py` & `__init__.py`: Top-level ergonomic Python SDK (`import orbitguard as og; og.screen(...)`, `og.pc(...)`, `og.pc_max(...)`, `og.load_catalog(...)`, `og.EventTracker`, `og.dispatch_alerts`, `.to_polars()`, `.to_arrow()`). Core `pip install orbitguard` stays lean (`sgp4`, `numpy`, `scipy`, `pydantic`, `pydantic-settings`, `pyerfa`) with optional extras (`[fetch]`, `[plot]`, `[cli]`, `[server]`, `[archive]`, `[mcp]`, `[notebook]`, `[dev]`).
- `connectors.py`: Hexagonal `CatalogSource` protocol with `LocalFileSource`, `CelesTrakSource`, and strictly local BYO-credential connectors (`SpaceTrackSource`, `TraCSSSource`, `EUSSTSource`) that read env credentials only and never persist or redistribute data (10 U.S.C. § 2274).
- `server.py`: Optional `orbitguard[server]` FastAPI REST + SSE API (`GET /health`, `/api/v1/meta`, `/api/v1/catalog`, `/api/v1/conjunctions`, `/api/v1/shards/{regime}`, `POST /api/v1/screen`, `POST /api/v1/pc`, `GET /api/v1/stream`) backed by multi-stage non-root `Dockerfile`, `docker-compose.yml` (`VITE_API_BASE_URL`), and starter Helm chart (`deploy/helm/orbitguard/`).
- `reporting.py`: Pure stdlib `json`/`csv` export (no `pandas` dependency), run telemetry (wall time, peak RSS, Python/library versions, platform, chunking, and checksum verification status), and `reconcile_socrates()`. The canonical JSON Schema lives in `schemas/orbitguard_report_v1.schema.json` (generated by `scripts/export_schemas.py`) and is locked against `web/src/types.ts` by unit tests.
- `plotting.py`: Standalone interactive Plotly HTML reports (`d(t)` curve, 3D TEME/RIC encounter plot, freshness badges, drift bands, maneuver banner, and $P_c$ / $P_{c,\max}$ cards with HTML-escaped object names).
- `intelligence.py`: Pluggable ML CDM evolution forecasting (`LogLinearCdmForecaster` with zero ML dependencies, ESA Kelvins feature extractor, and a pluggable `PyTorchCdmForecaster` `nn.Module` hook) and SSA/OD bridge (`batch_wls_od` Gauss-Newton OD via variational STM, `associate_uct_tracks` Mahalanobis UCT gating, `generate_breakup_cloud` NASA Standard Breakup Model fragment generator, and `screen_launch_corridor` launch COLA screener).
- `archive.py`, `mcp_server.py`, & `widget.py`: Optional zero-server fleet ops and AI/notebook extensions. `ParquetArchive` writes date-partitioned Parquet (`catalog.parquet`, `candidates.parquet`, `cdms.parquet`) queryable via `query_archive_duckdb()` (plus `PostgresTimescaleSink`); `mcp_server.py` exposes five provenance-hashed MCP tools (`screen_catalog`, `compute_pc`, `track_cdms`, `plan_cam`, `predict_pass`) behind `orbitguard mcp`; `widget.py` renders an interactive drag-to-rotate 3D RIC B-plane in JupyterLab via `anywidget` (`orbitguard[notebook]`). Root `action.yml` + `examples/workflows/private-fleet-ops.yml` ship the reusable zero-upload `orbitguard-action`.
- `cli.py` (`typer`): Exposes `version`, `fetch`, `screen` (with `--ephemeris`, `--previous-snapshot`, `--chunk-hours`, `--hbr`), `plot`, `validate-socrates`, `track-cdms`, `cam`, and `mcp`.

---

## 3. Live 3D Web Observatory (`web/`)

A completely static frontend deployed to GitHub Pages via `.github/workflows/deploy-pages.yml` (refreshed every 2 hours UTC) and excluded from PyPI wheel/sdist builds in `pyproject.toml`:
- **Stack:** Vite + React + TypeScript + Three.js + `satellite.js`.
- **60 FPS Performance:** Fleet SGP4 propagation, orbit-track sampling, custom TLE screening, and watchlist screening share a single singleton Web Worker (`web/src/lib/workerPool.ts` + `sgp4Worker.ts`) initialized from zero-copy transferable Struct-of-Arrays TypedArrays (`PackedCatalogSoA` in `shardLoader.ts`). Hover/click selection uses an O(1) 24-bit GPU Color-ID Picking FBO (`9×9` pixel patch in `OrbitalGlobe.tsx` + `picking.ts`) instead of linear CPU raycasting, and `OrbitalGlobe` stays mounted (paused) across `RicEncounterView` toggles to preserve the WebGL context. The simulation clock (`SimClockStore`) updates HUDs without triggering root React re-renders.
- **Experimental WebGPU prototype:** `web/src/lib/webgpuCompute.ts` contains an experimental WGSL compute shader prototype (`f32x2` double-float emulation + spatial-hash binning) with a CPU fallback; it is not yet wired into the live Three.js globe.
- **Features:** NASA Black Marble night city lights blended across the live UTC solar terminator, 1-orbit ECEF ground track & geodesic horizon footprint, interactive **3D RIC / B-plane** view with adjustable $1\sigma$/$3\sigma$ uncertainty ellipsoid (`RicEncounterView.tsx`), browser **CCSDS OEM overlay** (`oemParser.ts`), and local **Screen TLE**.

---

## 4. Quality Gates & Testing Discipline

Every PR passes all checks locally and in GitHub Actions (`.github/workflows/ci.yml`, with all Actions pinned to immutable commit SHAs across Python 3.11 / 3.12 / 3.13 and Node 22):
1. `uv run --offline python scripts/export_schemas.py --check` (zero drift between Pydantic models, `schemas/orbitguard_report_v1.schema.json`, `schemas/benchmark_result_v1.schema.json`, and `web/src/types.ts`)
2. `uv run --offline ruff format --check src tests scripts benchmarks`
3. `uv run --offline ruff check src tests scripts benchmarks`
4. `uv run --offline mypy src` (`strict = true`)
5. `uv run --offline pytest --disable-socket -q` (100% offline, 223+ tests across unit + 4 validation tiers + 5-pillar benchmark schema/regression checks)
6. `npm --prefix web test` (CARA `cara_01`–`cara_08` Python-to-TypeScript $P_c$ / $P_{c,\max}$ parity + CDM/OEM parser safety-cap + SoA/GPU-picking tests)
7. `npm --prefix web run build` (`tsc --noEmit && vite build`) + `npm --prefix web audit --audit-level=high` in CI + nightly `.github/workflows/benchmarks.yml` (`>15%` regression gate)
