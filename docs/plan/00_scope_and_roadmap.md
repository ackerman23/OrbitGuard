# 00 — Scope, Roadmap & Stack

This is the top-level entry point for building [ORBITGUARD](../../description.md) chunk-by-chunk. It defines what is in scope for the core Python framework (`v1.0`, Milestones `M0`–`M5`) plus the planned **Live 3D Globe Web UI** (`v1.1`, Milestone `M6`) that plugs straight on top of `v1.0`'s JSON outputs once the math engine is validated.

> **Working principle:** Treat this plan as a living guide, not a rigid contract. Milestones and checkpoints keep each increment verifiable without locking down low-level details that may evolve once real data and benchmarks come in.

---

## 1. v1.0 Scope Definition

### Honest Positioning
ORBITGUARD v1.0 is an **open-source, benchmark-validated Python conjunction screening engine and reference implementation** over public CelesTrak General Perturbations (GP / OMM) catalogs using SGP4 in TEME.

It is **strictly non-operational**. Public GP elements propagated with SGP4 drift ~1–3 km/day in LEO and contain no covariance; real satellite operators already receive free operational CDMs from Space-Track (18th SDS) and NOAA TraCSS.

### Three Standout Differentiators
1. **Glass-Box SOCRATES Benchmark (`orbitguard validate-socrates`):** Reconciles OrbitGuard output against public CelesTrak SOCRATES Plus CSV reports on epoch-matched snapshots instead of treating SGP4 screening as an unverified black box.
2. **Provably Non-Skipping Fast Screening + RIC Geometry:** Hoots apogee/perigee shell filter + `SatrecArray` + per-epoch `cKDTree` with explicit non-skipping $R_{\text{coarse}}$ + `brentq` range-rate root-finding + primary-frame RIC decomposition at TCA.
3. **Bit-for-Bit Reproducibility & CDM-Inspired Outputs:** Immutable SHA-256 catalog snapshots paired with CCSDS 508.0-B-1–inspired JSON/CSV outputs (explicitly suffixed `_KM`/`_KMS` and tagged `NON_OPERATIONAL_SCREENING_CANDIDATE`) and standalone Plotly HTML encounter reports.

### In Scope vs. Out of Scope (v1.0)

| In Scope (v1.0) | Out of Scope (v1.0) |
|---|---|
| CelesTrak GP OMM **JSON** (primary) & **CSV** (secondary), 6+ digit NORAD ID safe (post–July 11, 2026) | Space-Track API integration / authenticated feeds |
| 2-hour SQLite HTTP cache, non-200 fast abort, immutable SHA-256 snapshots | Live polling daemons, cron services, or databases (PostgreSQL) |
| SGP4 (`WGS72`, TEME, `e != 0` error handling) + pluggable `Propagator` protocol | Numerical force-model propagation, atmospheric drag models, or `astropy` frame transforms |
| Multi-stage screening (Hoots $\to$ `cKDTree` $R_{\text{coarse}}$ $\to$ `brentq` / `minimize_scalar` + dedup + RIC) | Covariance propagation, collision probability ($P_c$, deferred to v2.0), orbit determination |
| CLI (`fetch`, `screen`, `plot`, `validate-socrates`) + standalone Plotly HTML encounter reports | Web backends (FastAPI), frontend apps (React/Streamlit), Docker/Kubernetes, GPU/ML |
| 3-tier offline validation (Vallado `SGP4-VER.TLE`, synthetic + Hypothesis, SOCRATES Plus CSV) | Operational collision warnings or manoeuvre optimization |

---

## 2. Milestone Roadmap (`M0`–`M5`)

Total estimated effort: **~28–52 hours** (24–44 core coding hours across `M1`–`M4`, plus 4–8 hours for `M0` setup and `M5` release—roughly 4 weeks at 10–15 hrs/week including astrodynamics study and docs). Effort ranges are rough guides—adjust freely as you build.

| Milestone | Focus | Rough Effort | Lightweight Checkpoint ("Good Enough to Move On") | Detailed Guide |
|---|---|---|---|---|
| **M0 — Ground Floor, Architecture & CI/CD** | Repo skeleton (7 flat modules), `pyproject.toml`, `ruff`/`mypy`/`pytest`, GitHub Actions CI & release workflow, logging & VS Code debug config. | 2–4 hrs | Editable install works; `ruff`, `mypy`, and offline `pytest --disable-socket` pass locally and in GitHub Actions. | [01_ground_floor_setup_and_cicd.md](./01_ground_floor_setup_and_cicd.md) |
| **M1 — Iteration 1: Synthetic 2-Sat MVP** | First working prototype: initial Pydantic models, `Propagator` protocol + `AnalyticalPropagator`, `brentq` TCA + fallback + boundary checks + RIC, Tier-2 synthetic tests. | 4–8 hrs | Analytic head-on (15 km/s mid-step), grazing/boundary, and slow-drift encounters recover TCA ($\le 0.01\text{ s}$) and miss distance ($\le 10^{-4}\text{ km}$) with 0% FN. | [02_iterations_1_and_2.md](./02_iterations_1_and_2.md) |
| **M2 — Iteration 2: Real Data & SGP4** | `catalog.py` (CelesTrak OMM JSON/CSV, 2h `requests-cache`, 403/429 abort, SHA-256 snapshots, >7 d stale flag) + `SGP4Propagator` (WGS-72, `e != 0`, split-JD) + Tier-1 Vallado test. | 4–6 hrs | Mocked HTTP tests pass; Tier-1 Vallado 33-sat test passes ($\le 10^{-6}\text{ km}$ pos, $\le 10^{-9}\text{ km/s}$ vel, 100% error-code match). | [02_iterations_1_and_2.md](./02_iterations_1_and_2.md) |
| **M3 — Iteration 3: Multi-Satellite Screening & CLI** | Full `screening.py` (Hoots shell filter, per-epoch `cKDTree` with $R_{\text{coarse}}$, multi-encounter dedup), `reporting.py` (CDM-inspired JSON/CSV + summary), `cli.py` (`fetch`, `screen`), Hypothesis tests. | 8–14 hrs | `orbitguard screen` runs offline on a frozen 25–50 sat snapshot, exports reproducible JSON/CSV, and passes Hypothesis symmetry & step-invariance checks. | [03_iterations_3_and_4.md](./03_iterations_3_and_4.md) |
| **M4 — Iteration 4: Scale, Interactive UI & SOCRATES Benchmark** | Standalone Plotly HTML encounter UI (`plotting.py` + `orbitguard plot`), `orbitguard validate-socrates` Tier-3 reconciliation, laptop benchmarks ($N = 200$–$1{,}000+$ LEO). | 8–16 hrs | $N = 200$ / 7 d ($\Delta t = 30\text{ s}$) runs in $\le 15\text{ s}$ and $< 512\text{ MB}$ RAM; SOCRATES recall $\ge 95\%$ on epoch-matched pairs; HTML plot opens cleanly in a browser. | [03_iterations_3_and_4.md](./03_iterations_3_and_4.md) |
| **M5 — v1.0.0 Release** | Polish `README.md` with reproducible CLI examples & plot screenshots, finalize `docs/validation_report.md`, verify green CI, tag `v1.0.0`. | 2–4 hrs | Clean install from scratch passes all 3 validation tiers offline; `v1.0.0` tag builds release artifacts via GitHub Actions. | [03_iterations_3_and_4.md](./03_iterations_3_and_4.md) |
| **M6 — v1.1: Live 3D Globe Web UI & Scheduled Refresh** *(Post-v1.0)* | Static `web/` 3D globe (CesiumJS or Three.js + `satellite.js` 60 FPS orbits) + clickable conjunction/RIC/Plotly panel + 6-hourly GitHub Actions cron deploying `catalog.json` & `conjunctions.json` to GitHub Pages. | 10–16 hrs | Live GitHub Pages URL renders moving satellite catalog at 60 FPS, auto-updates on schedule with new launches, and flies camera to any verified conjunction with RIC & $d(t)$ details. | [03_iterations_3_and_4.md](./03_iterations_3_and_4.md) |

---

## 3. Suggested Stack & Frameworks (Fixed vs. Swappable)

Keep third-party libraries wrapped behind thin module boundaries so swappable choices stay cheap to change later.

| Layer | Suggested Choice | Fixed or Swappable? | Notes |
|---|---|---|---|
| **Propagation** | `python-sgp4` (`SatrecArray`, `omm.initialize`, `jday_datetime`) | **Fixed** (for v1.0) | Isolated inside `propagator.py` behind the `Propagator` protocol (allowing future OCM or `satkit` backends). |
| **Spatial & Optimization** | `numpy` + `scipy` (`cKDTree`, `brentq`, `minimize_scalar`) | **Fixed** | Standard scientific Python; isolated inside `screening.py`. |
| **Data & Validation** | `pydantic` v2 + `pydantic-settings`, stdlib `csv.DictReader` | **Mostly fixed** | Keeps `sgp4` out of `catalog.py`; config file format (CLI/env/TOML) can adapt as needed. |
| **HTTP & Caching** | `requests-cache` (SQLite, 2h TTL) | **Swappable** | Easy to swap for `httpx` + `hishel` if async fetching is ever wanted; 2h TTL & non-200 abort rule is fixed. |
| **Reporting** | stdlib `json` + `pandas` (CSV export & SOCRATES table joins) | **Swappable** | `pandas` is convenient for CSV/SOCRATES comparison; stdlib `csv` works too if you want fewer deps. |
| **CLI** | `typer` | **Swappable** | Clean type-annotated CLI; `click` or `argparse` are fine equivalents if preferred. |
| **UI / Visualization (v1.0)** | `plotly` (standalone interactive HTML files) | **Swappable** | Zero-server browser UI for v1.0; portable HTML files attached to runs. |
| **Live 3D Web UI (v1.1 / M6)** | `CesiumJS` (or `Three.js`) + `satellite.js` + Vite + GitHub Pages | **Swappable** | Static frontend reading `catalog.json` & `conjunctions.json` refreshed every 6 h by GitHub Actions; zero backend server or DB required. |
| **Packaging & Env** | `pyproject.toml` + `uv` (or `pip` + `venv`) | **Swappable** | `uv` is faster for local dev & CI, while standard `pip install -e ".[dev]"` works anywhere. |
| **Testing & Quality** | `pytest`, `pytest-socket`, `hypothesis`, `ruff`, `mypy` | **Mostly fixed** | `pytest --disable-socket` guarantees 100% offline tests; `ruff` + `mypy` keep code hygiene cheap. |
| **Explicitly Excluded** | `astropy`, `Skyfield` | **Excluded in v1.0** | `astropy` adds heavy install/inner-loop `Time` overhead unneeded in TEME-only v1.0; `Skyfield` wraps `python-sgp4`'s exact same C++ engine. |

---

## 4. Plan Navigation

- **Next:** [01 — Ground Floor, Architecture & CI/CD (`M0`)](./01_ground_floor_setup_and_cicd.md)
- **Iterations 1 & 2:** [02 — Synthetic MVP & Real SGP4 (`M1`–`M2`)](./02_iterations_1_and_2.md)
- **Iterations 3, 4, Release & v1.1 Web UI:** [03 — Screening, CLI, UI, SOCRATES, Release & M6 Web UI (`M3`–`M6`)](./03_iterations_3_and_4.md)
- **GitHub Issue Backlog:** [04 — Ordered Issues & Milestones (`OG-01`–`OG-22`)](./04_issue_backlog_and_milestones.md)
