# ORBITGUARD

[![PyPI version](https://img.shields.io/pypi/v/orbitguard.svg)](https://pypi.org/project/orbitguard/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://pypi.org/project/orbitguard/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

I built ORBITGUARD as a fast, verifiable Python engine for screening satellite close approaches from public CelesTrak GP (OMM) catalogs and SGP4, with a live 3D globe in the browser.

**Live 3D Globe (auto-refreshed every 2 hours):** https://ackerman23.github.io/OrbitGuard/

![ORBITGUARD Live 3D Orbital Globe Web UI](docs/assets/web_globe_ui.png)

> **A quick reality check:** This is **not** an operational collision-avoidance or Space Situational Awareness (SSA) tool. Public GP elements propagated with SGP4 drift roughly 1–3 km/day in LEO (mostly in-track) and do not include covariance matrices. Real satellite operators rely on operational Conjunction Data Messages (CDMs) with Special Perturbations ephemerides from USSPACECOM/18th SDS (Space-Track) and NOAA TraCSS. I built ORBITGUARD as a readable reference engine so you can poke at the astrodynamics math yourself instead of trusting a black box.

---

## Why I Built It This Way

If you write a naive SGP4 screener that checks pairwise distances every 60 seconds, it looks like it works, until you do the math. At LEO head-on speeds (~15.2 km/s), two satellites cross a 5 km sphere in **0.66 seconds** while moving **~912 km** between time steps. Fixed-step sampling silently misses over 98% of fast close approaches.

ORBITGUARD fixes that with a straightforward three-stage pipeline in TEME (locked to `WGS72` gravity constants):

1. **Stage 0 — Hoots Apogee/Perigee Shell Filter:** Computes perigee and apogee radii from mean motion and eccentricity and drops any pair whose altitude shells cannot get within the threshold plus a 50 km perturbation margin. That alone clears out 60–90% of pairs in under a millisecond.
2. **Stage 1 — Vectorized SGP4 + Per-Epoch 3D Spatial-Hash Broad-Phase:** Propagates the whole catalog once onto a coarse grid (default 30 s) using compiled C++ `SatrecArray` (or the optional Rust `rayon` backend), masks any non-zero SGP4 error codes (`e != 0`), and queries an exact 3D integer spatial hash (cell size `R_coarse`) at each epoch with a conservative non-skipping radius:
   $$R_{\text{coarse}} = D_{\text{thresh}} + v_{\text{rel,max}}\frac{\Delta t}{2} + \delta_{\text{curv}}$$
   At 30 s in LEO, that gives `R_coarse = 260 km`. It never allocates giant 4D `(N, N, T, 3)` distance arrays, and for large catalogs it can chunk time windows (e.g., 24 hours at a time) so peak RAM stays well below 512 MiB even for 1,000 satellites over 7 days.
3. **Stage 2 — Range-Rate Root-Finding & RIC Frame:** For every bracketed encounter, it solves $\mathbf{r}_{\text{rel}}(t) \cdot \mathbf{v}_{\text{rel}}(t) = 0$ directly on live propagator states with `scipy.optimize.brentq` (`xtol = 1e-4 s`, safely above `python-sgp4`'s ~20.1 µs split-JD floor), falling back to bounded `minimize_scalar` when a bracket doesn't change sign. It also checks window edges, merges duplicate hits at grid boundaries without collapsing separate orbits, and projects the miss vector into the primary satellite's **RIC** (Radial, In-track, Cross-track) frame.

---

## Quickstart

Requires **Python 3.11+**.

Install the pure-Python engine from PyPI (no web assets or notebooks bundled):

```bash
pip install orbitguard
# or
uv add orbitguard
```

Or clone the repo for local development and the frozen test fixtures:

```bash
git clone https://github.com/ackerman23/OrbitGuard.git
cd OrbitGuard

# Using uv (what I use for local dev)
uv sync --extra dev

# Or standard pip
pip install -e .
```

Check that the CLI works:

```bash
orbitguard version
```

### 1. Screen a Frozen Catalog Offline & Plot the Closest Pass

The repo ships with a frozen 30-satellite LEO snapshot so you can run the full pipeline right away without touching the network:

```bash
# Screen 30 satellites over 6 hours (dt = 30 s, threshold = 5 km)
orbitguard screen \
  --snapshot tests/fixtures/omm_30sat_snapshot \
  --start 2026-12-10T12:00:00Z \
  --hours 6 \
  --step 30 \
  --threshold 5.0 \
  --out-json out/report.json \
  --out-csv out/candidates.csv

# Render a standalone interactive Plotly HTML report for the closest encounter
orbitguard plot \
  --report out/report.json \
  --snapshot tests/fixtures/omm_30sat_snapshot \
  --index 0 \
  --frame ric \
  --window-s 30 \
  --out out/encounter_ric.html
```

Here is what that produces:

```text
ORBITGUARD 1.1.0 — NON_OPERATIONAL_SCREENING_CANDIDATE
Window:       2026-12-10T12:00:00+00:00 -> 2026-12-10T18:00:00+00:00 (dt=30 s, thresh=5 km, R_coarse=260 km)
Catalog:      30 objects, 721 epochs, 435 pairs
Hoots filter: 339 pruned (77.9%), 96 surviving
Screening:    101 coarse brackets -> 16 candidates (0 with stale elements)
Propagations: 22122 total (grid=21630, refine=492, errored=0)
Performance:  0.019 s wall, 91.6 MiB peak RSS
Provenance:   catalog=bbf651f52944..., config=ea227dfd789d...
JSON report:  out/report.json
CSV report:   out/candidates.csv

Plotted LEO550-CROSS-A (90101) vs LEO550-CROSS-B (90102) [d_min=0.0453 km, source=SGP4_PROPAGATED]
HTML report:  out/encounter_ric.html
```

If you want to pull live CelesTrak data instead, `orbitguard fetch` saves an immutable SHA-256 snapshot and enforces a 2-hour SQLite cache (with immediate abort on HTTP 403/429 so you never hammer CelesTrak):

```bash
orbitguard fetch --group stations --format json --output-dir data/snapshots
```

#### What the HTML Report Looks Like

`out/encounter_ric.html` is a single self-contained file you can open directly in any browser, with no web server needed. It shows the miss-distance curve $d(t)$, the 3D encounter geometry in RIC (or TEME), element-age warnings (`> 7 days`), and the SHA-256 hashes of the input catalog and config:

![ORBITGUARD Interactive Plotly HTML Encounter Report](docs/assets/encounter_report.png)

### 2. Reconcile Against CelesTrak SOCRATES Plus

To check screening results against a local CelesTrak SOCRATES Plus CSV export, run `validate-socrates`. It matches pairs by NORAD ID and TCA, and separates epoch-matched pairs from epoch-mismatched ones so SGP4 catalog drift doesn't get confused with a screening bug. The command below runs against the bundled **synthetic schema-matched** 30-satellite fixture (`tests/fixtures/socrates_30sat_fixture.csv`) for offline CI verification; swap in a simultaneous live CelesTrak OMM snapshot + SOCRATES Plus CSV export to benchmark against real orbital catalogs:

```bash
orbitguard validate-socrates \
  --socrates tests/fixtures/socrates_30sat_fixture.csv \
  --snapshot tests/fixtures/omm_30sat_snapshot
```

```text
ORBITGUARD SOCRATES Plus Reconciliation — Tier-3 Status: PASS
Events:       18 total, 17 in-catalog (16 epoch-matched, 1 epoch-mismatched)
Recall:       100.00% (16/16 epoch-matched; target >= 95%)
|dTCA|:       max=0.0059 s, median=0.0048 s (target <= 1 s)
|dMiss|:      max=0.00049 km, median=0.00037 km (target <= 0.1 km)
|dVrel|:      max=0.000492 km/s, median=0.000248 km/s (target <= 0.01 km/s)
```

### 3. Screen High-Accuracy Operator Ephemerides (CCSDS OEM / OCM)

When you have Special Perturbations ephemerides (CCSDS OEM or OCM files from NASA ISS, SpaceX, or NOAA TraCSS), pass `--ephemeris <file-or-dir>` to screen them directly with high-order Hermite/Lagrange interpolation, either standalone or mixed against an SGP4 background `--snapshot`:

```bash
# Pure OEM/OCM directory screening
orbitguard screen \
  --ephemeris tests/fixtures/operator_ephemerides \
  --start 2026-12-10T12:00:00Z \
  --hours 0.5 \
  --step 30 \
  --threshold 5.0 \
  --out-json out/ephemeris_report.json

# Mixed mode: high-accuracy OEM/OCM primaries vs. SGP4 background catalog
orbitguard screen \
  --ephemeris tests/fixtures/operator_ephemerides \
  --snapshot tests/fixtures/omm_2sat_snapshot \
  --start 2026-12-10T12:00:00Z \
  --hours 0.5 \
  --out-json out/mixed_report.json
```

For GP (SGP4) catalogs, every candidate also includes a freshness tier (`FRESH` / `MODERATE` / `AGING` / `STALE`), an empirical `1–3 km/day` in-track drift band, an Alfano upper-bound collision probability (`PC_MAX` for a default `20 m` hard-body radius), and optional snapshot-to-snapshot maneuver-jump detection via `--previous-snapshot <prior-snapshot>`.

### 4. Collision Probability ($P_c$ & Alfano $P_{c,\max}$)

Miss distance alone isn't enough. A 500 m pass with 2 km uncertainty means something very different from a 500 m pass with 10 m uncertainty. I added an isolated pure-Python risk module (`orbitguard.risk`) that projects encounters onto the 2D conjunction plane (B-plane) and computes:

- **2D Foster/Alfano $P_c$ (`compute_pc_2d`):** Integrates the bivariate Gaussian over the combined hard-body radius whenever 3×3 position covariance is available (tested offline against NASA CARA / Alfano benchmark regimes up to 200:1 aspect ratio).
- **Alfano $P_{c,\max}$ (`compute_alfano_pc_max`):** Computes the worst-case upper bound when covariance is missing, so GP/SGP4 candidates still report `PC_MAX` alongside `HBR_KM` and `COVARIANCE_SOURCE` in JSON/CSV exports, Plotly HTML reports, and the 3D web inspector.

### 5. AI-Agent MCP Server (`orbitguard mcp`)

Connect OrbitGuard directly to Claude Desktop, Cursor, or any Model Context Protocol (MCP) client so AI agents call the real physics engine locally with SHA-256 provenance instead of guessing orbital math:

```bash
# Install the optional MCP + CLI extras
uv sync --extra cli --extra mcp
# Or from GitHub via pip:
pip install "orbitguard[cli,mcp] @ git+https://github.com/ackerman23/OrbitGuard.git"

# Inspect the 5 registered typed tools
orbitguard mcp --list-tools
```

Add to `claude_desktop_config.json` or `.cursor/mcp.json` (use `--allowed-root` to confine `screen_catalog` reads to your data directory; defaults to the current working directory):

```json
{
  "mcpServers": {
    "orbitguard": {
      "command": "orbitguard",
      "args": ["mcp", "--allowed-root", "/path/to/your/catalogs"]
    }
  }
}
```

Exposed tools: `screen_catalog`, `compute_pc`, `track_cdms`, `plan_cam`, and `predict_pass`.

---

## Validation & Benchmarks

I didn't want to just assume the numbers looked right, so the test suite verifies the engine offline across three validation tiers plus laptop-scale benchmarks (`macOS arm64`, Python 3.12, `dt = 30 s`, `threshold = 5 km`). All the numbers and commands to reproduce them are in the [Validation & Benchmark Report](docs/validation_report.md).

| Check | Target | Measured | Status |
|---|---|---|---|
| **Tier 1 — Vallado SGP4 (`SGP4-VER.TLE`)** | Pos $\le 10^{-6}\text{ km}$, Vel $\le 10^{-9}\text{ km/s}$, 100% errors | Max pos `1.203e-07 km`, max vel `4.997e-10 km/s`, `7/7` errors | **PASS** |
| **Tier 2 — Synthetic & Hypothesis** | $\|\Delta\text{TCA}\| \le 0.01\text{ s}$, $\|\Delta d_{\min}\| \le 10^{-4}\text{ km}$, 0% FN/FP | Max $\|\Delta\text{TCA}\| = 1.14 \times 10^{-13}\text{ s}$, 0% FN/FP | **PASS** |
| **Tier 3 — SOCRATES Plus Reconciliation** | Recall $\ge 95\%$, $\|\Delta\text{TCA}\| \le 1.0\text{ s}$, $\|\Delta d_{\min}\| \le 0.1\text{ km}$ | **100.00% (`16/16`)**, max $\|\Delta\text{TCA}\| = 0.0059\text{ s}$, max $\|\Delta d_{\min}\| = 0.00049\text{ km}$ | **PASS** |
| **Scale — `N = 200` LEO, 24 h / 7 d** | $\le 2\text{ s}$ / $\le 15\text{ s}$, $< 512\text{ MiB}$ | **`0.533 s`** (`114.4 MiB`) / **`3.799 s`** (`305.0 MiB`) | **PASS** |
| **Scale — `N = 1,000` LEO, 24 h / 7 d (`24 h` chunk)** | $< 512\text{ MiB}$ | **`6.796 s`** (`300.8 MiB`) / **`47.265 s`** (`409.1 MiB`) | **PASS** |

---

## Project Structure & Design Choices

The package is intentionally flat (22 modules, one-way dependency graph):

```text
models.py  <--  {_native.py, frames.py, ccsds.py, catalog.py, ephemeris.py, propagator.py, numerical.py, risk.py}  <--  {screening.py, events.py, maneuver.py, intelligence.py}  <--  reporting.py  <--  {plotting.py, connectors.py, api.py, archive.py, mcp_server.py, widget.py, server.py, cli.py}
```

A few choices I kept strict throughout:
- **No network or UI leaks in the math layer:** `propagator.py`, `screening.py`, and `risk.py` never import HTTP, plotting, or CLI libraries (enforced by automated tests), and the whole test suite runs with `pytest --disable-socket`.
- **Pluggable `Propagator` protocol:** `screening.py` only depends on `propagate_grid` and `propagate_pair`. That lets me test against exact analytical orbits and plug in CCSDS OEM/OCM ephemerides without touching the core screener.
- **Ready for 6-digit NORAD IDs:** Uses CelesTrak OMM JSON (primary) and CSV (secondary) with unbounded catalog IDs instead of legacy 5-digit TLEs.
- **Explicit provenance & units:** Every JSON/CSV report tags `NON_OPERATIONAL_SCREENING_CANDIDATE`, uses `_KM` / `_KMS` unit suffixes, flags stale elements (`> 7 days`), and pins `INPUT_CATALOG_SHA256` and `CONFIG_SHA256`.

---

## Live 3D Web UI (GitHub Pages)

The `web/` app (Vite, React, Three.js, `satellite.js`) renders the live catalog at 60 FPS with NASA Black Marble night city lights blended across the live UTC solar terminator and loads `conjunctions.json` directly. Click any satellite to inspect its 1-orbit ECEF ground track and live horizon visibility footprint ($\arccos(R_E / (R_E + h))$), load a CCSDS OEM ephemeris via **OEM overlay** to compare SGP4 GP against Special Perturbations live on the globe, or click any conjunction pass to fly the camera in, open the interactive **3D RIC / B-plane** view with an adjustable $3\sigma$ uncertainty ellipsoid, replay `TCA ± 45 s` in slow motion, or scrub the miss-distance curve.

- **Zero backend server & zero visitor hits on CelesTrak:** GitHub Actions refreshes priority groups (`stations`, `visual`, `last-30-days`) plus the full 10,000+ `active` catalog (as background columnar regime shards) every **2 hours** and deploys static files to GitHub Pages (with Cloudflare Pages `_headers` ready to go).
- **Pure Python PyPI builds:** `web/` is excluded from both the wheel and `sdist` in `pyproject.toml`, so `pip install orbitguard` stays 100% pure Python.
- **Run locally:** `npm --prefix web install && npm --prefix web run dev` (or refresh live data first with `uv run python scripts/export_web_bundle.py --out-dir web/public/data`).

---

## Roadmap

Work is tracked across Milestones `M0`–`M15` ([Issues](https://github.com/ackerman23/OrbitGuard/issues)):

- **v1.0 Core Python Engine (`M0`–`M5`, shipped):** Setup & CI → synthetic 2-sat prototype → CelesTrak OMM & Vallado-verified SGP4 → multi-satellite screening & CLI → laptop benchmarks, Plotly HTML reports & SOCRATES reconciliation → [`v1.0.0` release](https://github.com/ackerman23/OrbitGuard/releases/tag/v1.0.0).
- **v1.1 Live 3D Orbital Observatory (`M6`, shipped):** Static `web/` frontend (Three.js + Web Worker `satellite.js` 60 FPS orbits, clickable conjunction replay, RIC + `d(t)` scrubber, ECEF/ECI toggle, in-browser TLE screening) deployed to GitHub Pages.
- **v1.5 High-Accuracy Ephemerides (`M7`, shipped):** GP freshness grading, empirical drift bands, snapshot maneuver-jump detection (`--previous-snapshot`), CCSDS OEM/OCM parser, `EphemerisPropagator`, `CompositePropagator`, and CLI `--ephemeris` mode.
- **v2.0 Collision Probability (`M8`, shipped):** Pure-Python 2D B-plane collision probability ($P_c$ + unbounded Alfano $P_{c,\max}$) in `risk.py`, validated offline against NASA CARA / Alfano benchmark regimes and surfaced across JSON/CSV, Plotly HTML, and the 3D web inspector.
- **v2.1 Observatory Visuals & 10k+ Scale (`M9`, shipped):** NASA Black Marble night city lights, 1-orbit ground tracks & horizon coverage cones, 3D RIC B-plane / GP-vs-OEM overlay, 17k+ active regime shards with density slider & constellation filters, WebP textures, baked skydome, and 2-hour live refresh.
- **PyPI Packaging (`M10`, shipped):** Pure-Python wheel/sdist checks and automated OIDC Trusted Publishing workflow for `pip install orbitguard`.
- **v2.2 Ground Visibility, Satellite Dossier & Sky Analytics (`M11`, shipped):** City/ground-station pass predictor (AOS/MAX/LOS, visibility, Doppler, CSV/iCal), on-demand Satellite Dossier (SATCAT + mission metadata), altitude congestion histogram, and re-entry watchlist.
- **v2.3 Professional Conjunction Ops & Fleet Tools (`M12`, shipped):** Client-side CCSDS CDM drag-and-drop inspector, impulsive $\Delta v$ maneuver trade-space calculator, and 1-to-many custom fleet screening.
- **Core Astrodynamics, CCSDS & Scale (`M13`, shipped):** Full 2D $P_c$ suite (Foster/Chan/Elrod/Hall/Serra) with Casali cross-correlation, `pyerfa` IAU-2000A/2006 CIO frames & EOP, full CCSDS CDM/ODM KVN+XML read/write, Hoots 3-filter & 3D spatial-hash broad-phase (`17k`–`50k` scale), ergonomic `orbitguard` SDK + FastAPI/Docker server + BYO connectors, and packed SoA + GPU color-ID picking in `web/`.
- **Benchmarks, Rust Core, 3D $P_c$ & Conjunction Ops (`M14`, shipped):** 5-pillar benchmark suite, optional Rust core (`pyo3` + `wasm32`, `3.1–5.4×` measured CPU speedup), 3D boundary-flux $P_c$/$N_c$ & importance-sampled MC, multi-CDM event tracker & deduplicated alerting, impulsive CAM optimizer (`orbitguard cam`) with secondary re-screening, Parquet/DuckDB archive, MCP server, and Jupyter `anywidget`.
- **Numerical SP, Low-Thrust/Drag CAM & Intelligence Modules (`M15`, shipped):** SciPy `DOP853` Special Perturbations propagator + 42-state variational STM covariance (plus lazy `orekit-jpype` JVM bindings in `OrekitPropagator`), low-thrust EP & differential-drag CAM, experimental `webgpuCompute.ts` WGSL prototype, and `intelligence.py` (`LogLinearCdmForecaster`, `PyTorchCdmForecaster` hook, WLS OD, UCT gating, breakup clouds, launch COLA).

See [docs/roadmap.md](docs/roadmap.md) for the full milestone history and remaining hardening items.

---

## Documentation

- [Documentation Index](docs/README.md) — Full guide to the math, architecture, references, and planning archive
- [Calculations & Math Reference](docs/calculations_and_math.md) — All formulas (Hoots, $R_{\text{coarse}}$, `brentq`, RIC, OEM/OCM interpolation, Foster/Alfano $P_c$, horizon footprint) with paper citations
- [Validation & Benchmark Report](docs/validation_report.md) — Measured Tier 1–4 validation results (Vallado, Synthetic, SOCRATES Plus, NASA CARA $P_c$) and laptop benchmarks
- [Engineering & Stack Architecture](docs/engineering_and_stack.md) — The 22-module Python DAG, `Propagator` protocol, and static Three.js web architecture
- [Sources & References](docs/sources_and_references.md) — CelesTrak, CCSDS standards, NASA CARA, and academic papers
- [Roadmap](docs/roadmap.md) — Completed milestones (`M0`–`M15`) and experimental/future hardening items
- [System Diagrams](orbitguard_diagrams.md) — Mermaid diagrams of the module DAG, screening pipeline, and validation tiers
