# ORBITGUARD

A Python conjunction screening engine and reference implementation built on public CelesTrak General Perturbations (GP / OMM) catalogs and SGP4 propagation.

> **Scope note:** ORBITGUARD is **not** an operational Space Situational Awareness (SSA) or collision-avoidance system. Public GP elements propagated with SGP4 drift roughly 1–3 km/day in LEO (mostly in-track) and carry no covariance matrices. Satellite operators already receive operational Conjunction Data Messages (CDMs) with Special Perturbations ephemerides and covariance from USSPACECOM/18th SDS (Space-Track) and NOAA TraCSS. ORBITGUARD is built as a transparent, verifiable, reproducible screening engine—for learning, benchmarking, and as a clean library foundation.

---

## What It Does

Given a snapshot of CelesTrak OMM records (JSON or CSV), a time window, and a miss-distance threshold (default `5.0 km`), ORBITGUARD screens pairs of Earth-orbiting objects and reports every detected close approach with:

- **Time of Closest Approach (TCA)** in UTC
- **Minimum separation (`MISS_DISTANCE_KM`)** and **relative speed (`RELATIVE_SPEED_KMS`)**
- **Relative position & velocity in TEME** (`km`, `km/s`)
- **Primary-frame RIC decomposition** (Radial, In-track, Cross-track in `km`)
- **Element age & stale-data warnings** (`> 7 days`)
- **Standalone interactive Plotly HTML plots** (`d(t)` curve + 3D encounter geometry)
- **SOCRATES reconciliation** (`orbitguard validate-socrates`) comparing results against public CelesTrak SOCRATES Plus CSV reports

---

## How the Core Engine Works

Naive SGP4 screeners check pairwise distances on a fixed 60-second grid. At LEO head-on speeds (~15.2 km/s), two satellites cross a 5 km sphere in **0.66 seconds** while moving **~912 km** per step—meaning fixed-step sampling silently misses over 98% of fast encounters.

ORBITGUARD avoids this with a three-stage pipeline in TEME (using locked `WGS72` constants):

1. **Stage 0 — Hoots Apogee/Perigee Shell Filter**  
   Computes perigee and apogee radii from mean motion and eccentricity and drops pairs whose altitude bands cannot overlap (with a 50 km perturbation margin). Eliminates 60–90% of pairs in under a millisecond.
2. **Stage 1 — Vectorized SGP4 + Per-Epoch `cKDTree`**  
   Propagates all objects once onto a coarse grid (default 30 s) using compiled C++ `SatrecArray`, masks any non-zero SGP4 error codes (`e != 0`), and queries `scipy.spatial.cKDTree` at each step using a conservative non-skipping radius:
   $$R_{\text{coarse}} = D_{\text{thresh}} + v_{\text{rel,max}}\frac{\Delta t}{2} + \delta_{\text{curv}}$$
   (e.g., `260 km` at 30 s for LEO). No 4D `(N, N, T, 3)` distance arrays are ever allocated, keeping memory under ~200 MB for 200 objects over 7 days.
3. **Stage 2 — Range-Rate Root-Finding & RIC Decomposition**  
   For each bracketed interval, solves $\mathbf{r}_{\text{rel}}(t) \cdot \mathbf{v}_{\text{rel}}(t) = 0$ on live propagator states with `scipy.optimize.brentq` (`xtol = 1e-4 s`, safely above `python-sgp4`'s ~20.1 µs split-JD floor), falling back to bounded `minimize_scalar` on $d^2(t)$ when needed. Checks window boundaries, deduplicates grid-boundary hits while keeping distinct multi-orbit passes, and projects the miss vector into the primary object's **RIC** frame.

---

## Why the Engineering Is Reliable

Instead of wrapping ad-hoc scripts in heavy infrastructure, reliability is enforced at the code, data, and testing boundaries:

- **Three-tier automated validation (100% offline in CI):**
  1. **Propagation (Tier 1):** Checked against David Vallado's 33-satellite `SGP4-VER.TLE` / `tcppver.out` reference suite (position $\le 10^{-6}\text{ km}$, velocity $\le 10^{-9}\text{ km/s}$, 100% error-code match).
  2. **Screening & TCA (Tier 2):** Tested against exact closed-form synthetic orbits via a pluggable `Propagator` protocol—including 15 km/s mid-step head-on crossings, exact `0 km` hits, boundary TCAs, and `hypothesis` symmetry/step-invariance checks (0% false negatives/positives).
  3. **Real-Data Benchmark (Tier 3):** Reconciled against frozen CelesTrak SOCRATES Plus CSV reports on epoch-matched real satellites ($\ge 95\%$ recall target).
- **Strict module isolation:** `propagator.py` and `screening.py` have zero imports of HTTP, plotting, or CLI packages. The test suite runs with `pytest --disable-socket` so tests can never hit the network or trigger CelesTrak IP blocks.
- **Reproducible data provenance:** Raw CelesTrak downloads are cached via `requests-cache` (2-hour SQLite TTL, zero retries on HTTP 403/429) and stored as immutable snapshots with `manifest.json` SHA-256 digests. Every output file records `INPUT_CATALOG_SHA256`, `CONFIG_SHA256`, and `NON_OPERATIONAL_SCREENING_CANDIDATE`, with explicit `_KM` / `_KMS` unit suffixes.
- **Post–July 2026 catalog ready:** Uses CelesTrak OMM JSON (primary) and CSV (secondary) with unbounded catalog IDs—legacy 5-digit TLE feeds omit 6-digit NORAD objects (`100000+`).
- **Built on proven libraries:** Reuses `python-sgp4`, `numpy`, `scipy`, `pydantic` v2, `requests-cache`, `typer`, `pandas`, and `plotly` behind thin module wrappers—no hand-rolled SGP4, spatial trees, or HTTP caching, and no Docker or database overhead for kilobyte-scale snapshots.

---

## Architecture

ORBITGUARD uses a flat 7-module package with a one-way dependency graph:

```text
models.py  <--  catalog.py, propagator.py  <--  screening.py  <--  reporting.py, plotting.py  <--  cli.py
```

Because `screening.py` depends only on a minimal `Propagator` protocol (`propagate_grid` and `propagate_pair`), the core engine can be imported directly in notebooks or scripts, tested with analytical trajectories, or extended later with other propagators (e.g., CCSDS OCM ephemerides or `satkit`) without changing the screening logic.

---

## Roadmap & Current Status

Development is tracked chunk-by-chunk across Milestones `M0`–`M6` ([Issues #1–#22](https://github.com/ackerman23/OrbitGuard/issues)):

- **v1.0 Core Python Framework (`M0`–`M5`, Issues `#1`–`#18`):** Repo setup & CI/CD → Synthetic 2-sat MVP → Real CelesTrak OMM & Vallado-verified SGP4 → Multi-satellite screening & CLI → Laptop benchmarks, Plotly HTML reports & SOCRATES validation → `v1.0.0` release.
- **v1.1 Live 3D Orbital Globe UI (`M6`, Issues `#19`–`#22`):** Static `web/` frontend (CesiumJS / Three.js + `satellite.js` 60 FPS client-side orbits + clickable conjunction/RIC panel) hosted on GitHub Pages, fed by a 6-hourly GitHub Actions refresh of `catalog.json` and `conjunctions.json`.
- **Future (Post-v1.1):** Optional CCSDS OCM ephemeris mode for the CC0 TraCSS dataset (`v1.5`) and a NASA CARA–validated pure-Python 2D $P_c$ module (`v2.0`).

---

## Documentation

- [Project Specification](description.md) — Scope, prior art, measurable requirements, schema, and Definition of Done
- [System & Architecture Diagrams](orbitguard_diagrams.md) — Data pipeline, 7-module DAG, 3-stage screening flow, and validation tiers
- [Documentation Index](docs/README.md) — Calculations & math, stack wrapping & engineering standards, data sources & references, and the ordered iteration plan (`docs/plan/`)
