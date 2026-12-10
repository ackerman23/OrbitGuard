# ORBITGUARD v1.0 — Engineering Specification

**Project:** ORBITGUARD (v1.0)  
**Type:** Open-source Python conjunction screening engine & benchmark-validated reference implementation  
**Domain:** Astrodynamics (SGP4 / GP Catalog Conjunction Screening)  
**Status:** Non-operational — designed for reproducible scientific analysis, learning, and technical reference

---

## 1. Purpose, Positioning & Standout Niche

ORBITGUARD v1.0 is an open-source, CLI-driven Python library and reference implementation for **deterministic satellite conjunction screening** over public CelesTrak General Perturbations (GP / OMM) catalogs using SGP4 propagation in the TEME frame.

**What ORBITGUARD is NOT:** It is **not** an operational Space Situational Awareness (SSA) or Space Traffic Management (STM) service. Satellite operators already receive authoritative Conjunction Data Messages (CDMs) with Special Perturbations (SP) ephemerides and 6×6 covariance matrices for free from USSPACECOM/18th SDS (Space-Track) and NOAA TraCSS. Public GP elements propagated with SGP4 have typical errors of **~1 km at epoch** growing at **~1–3 km/day** (predominantly in-track in LEO; Vallado et al. 2006 / Kelso 2007) and carry no covariance, making any TLE/GP screener strictly non-operational.

**Why build ORBITGUARD (Three Standout Differentiators):**
1. **Glass-Box SOCRATES Benchmark (`orbitguard validate-socrates`):** Automatically reconciles OrbitGuard's screening output against public CelesTrak SOCRATES Plus CSV reports on epoch-matched snapshots, quantifying TCA, miss-distance, and relative-speed agreement rather than treating SGP4 screening as an unverified black box.
2. **Provably Non-Skipping Fast Screening + RIC Geometry:** Combines a Hoots apogee/perigee shell filter, compiled C++ `SatrecArray` propagation, per-step `cKDTree` spatial indexing with an explicit non-skipping radius $R_{\text{coarse}}$, range-rate root-finding (`brentq` on $\mathbf{r}_{\text{rel}}\cdot\mathbf{v}_{\text{rel}} = 0$), and **RIC (Radial / In-track / Cross-track)** miss-distance decomposition at TCA—scaling cleanly from 200 to 1,000–5,000+ LEO objects on a standard laptop CPU.
3. **Bit-for-Bit Reproducibility & CDM-Inspired Outputs:** Immutable, SHA-256 hash-pinned catalog snapshots paired with CCSDS 508.0-B-1–inspired JSON/CSV screening records (explicitly tagged `NON_OPERATIONAL_SCREENING_CANDIDATE`) and interactive Plotly HTML encounter reports.

---

## 2. Prior Art & Reuse Strategy

ORBITGUARD reuses mature astrodynamics and scientific-Python libraries rather than reinventing them, and explicitly situates itself against existing tools:

| Existing Tool / Service | License / Access | What It Already Does | Role Relative to ORBITGUARD v1.0 |
|---|---|---|---|
| **CelesTrak SOCRATES Plus** | Free public web & CSV | Screens active payloads vs. full public GP catalog 3×/day (SGP4, 5 km, 7 days, Alfano Max $P_c$). | **Primary Tier-3 real-data validation oracle.** |
| **Space-Track (`cdm_public` / O/O CDMs)** | Free account (full CDMs O/O-only) | Operational SP ephemeris + covariance CDMs from 18th SDS. | Operational authority; out of scope for v1.0. |
| **NOAA / OSC TraCSS Verification Dataset** | Public CC0-1.0 (~20.73 GB) | Pre-computed **CCSDS OCM** ephemerides + screening answer keys. | Format mismatch for SGP4-only v1.0 (OCM ephemerides, not GP/OMM). |
| **NASA CARA Analysis Tools** | Open-source NOSA (**MATLAB**) | Gold-standard 2D/3D/Monte Carlo $P_c$ & covariance realism. | Not a v1.0 SGP4 screener; reference for potential v2.0 $P_c$. |
| **OrbVeil** (`ncdrone/orbveil`) | Open-source (`pip install orbveil`) | Python SGP4 + KD-tree screening + Foster 2D $P_c$ + CDM parsing. | Closest Python prior art; OrbitGuard differentiates via transparent validation & reproducible CLI benchmarks. |
| **`python-sgp4`** (`sgp4`) | MIT | Compiled C++ Vallado SGP4, `omm.parse_csv`, `omm.initialize`, `SatrecArray`, `jday_datetime`. | **Core v1.0 runtime propagator & OMM initializer.** |
| **`SatKit`** / **`Orekit 13`** | MIT / Apache-2.0 | Rust+Python (`satkit`) and Java+Python (`orekit_jpype`) full astrodynamics suites. | Optional independent SGP4 cross-check (`Orekit`); not required in v1.0 runtime. |

---

## 3. Requirements

### 3.1 Functional Requirements

| ID | Requirement | Measurable Verification Criterion |
|---|---|---|
| **FR-01** | **CelesTrak GP Acquisition & Caching** | `orbitguard fetch` downloads CelesTrak OMM **JSON** (primary) or **CSV** (secondary) via `requests-cache` SQLite with a 2-hour TTL, sends an identifying `User-Agent` and `Accept-Encoding: gzip`, and aborts cleanly (zero retries) on HTTP `403`/`429` or non-200 responses. |
| **FR-02** | **Immutable Snapshots** | Every fetch writes unmodified raw bytes + `manifest.json` (`source_url`, `fetched_utc`, `sha256`, `record_count`, `http_etag`, `orbitguard_version`) under `data/snapshots/`. |
| **FR-03** | **OMM Parsing, Validation & Stale Flagging** | Validates records with Pydantic v2 (`0 <= eccentricity < 1`, `0 <= inclination <= 180`, `mean_motion > 0`, valid ISO-8601 `EPOCH`, unbounded `int`/`str` `NORAD_CAT_ID` supporting 6+ digits); rejects malformed records with explicit error logs; flags `STALE_WARNING=true` when `|TCA - EPOCH| > max_element_age_days` (default: **7 days**). |
| **FR-04** | **Vectorized SGP4 Propagation (TEME / WGS-72)** | Propagates via `python-sgp4` `SatrecArray` using explicit **WGS-72** constants in TEME (`km`, `km/s`); checks SGP4 error codes (`e != 0`) and flags/excludes decayed or errored states rather than propagating `NaN`s. |
| **FR-05** | **Provably Non-Skipping Multi-Stage Screening** | Screens satellite pairs over configurable `[t_start, t_end]`, coarse step $\Delta t$ (default 30 s), and threshold $D_{\text{thresh}}$ (default 5.0 km) using: (0) apogee/perigee shell filter, (1) per-step `cKDTree.query_pairs(r=R_coarse)`, and (2) interval range-rate sign-change bracketing + boundary checks. |
| **FR-06** | **High-Precision TCA, Miss Distance & RIC State** | Refines every bracketed interval on live propagator evaluations using `scipy.optimize.brentq` on $\mathbf{r}_{\text{rel}}\cdot\mathbf{v}_{\text{rel}} = 0$ (fallback: `minimize_scalar` on $d^2(t)$), deduplicates multi-encounter pairs, and computes TCA (UTC), `MISS_DISTANCE_KM`, `RELATIVE_SPEED_KMS`, TEME relative vectors, and primary-frame **RIC** components. |
| **FR-07** | **CDM-Inspired Structured Reports** | `orbitguard screen` exports JSON and flat CSV candidate records tagged `NON_OPERATIONAL_SCREENING_CANDIDATE` with `INPUT_CATALOG_SHA256`, `CONFIG_SHA256`, and a run summary (objects, pairs filtered, candidates, propagation count, wall-clock time, peak RSS). |
| **FR-08** | **Interactive Encounter Visualization** | `orbitguard plot` generates standalone Plotly HTML figures showing relative distance $d(t)$ around TCA (with threshold line) and 3D TEME/RIC encounter geometry for any detected candidate. |
| **FR-09** | **SOCRATES Reconciliation Command** | `orbitguard validate-socrates` compares an OrbitGuard screening output against a local CelesTrak SOCRATES Plus CSV report, reporting recall and $|\Delta\text{TCA}|$, $|\Delta d_{\min}|$, $|\Delta v_{\text{rel}}|$ statistics on epoch-matched pairs. |

### 3.2 Non-Functional Requirements

| ID | Category | Measurable Criterion |
|---|---|---|
| **NFR-01** | **Propagation Accuracy** | Max error vs. Vallado `SGP4-VER.TLE` / `tcppver.out` (33 satellites): position $\le 10^{-6}\text{ km}$ (1 mm), velocity $\le 10^{-9}\text{ km/s}$, 100% error-code match. |
| **NFR-02** | **Screening Accuracy** | On analytic synthetic crossing orbits: $|\Delta\text{TCA}| \le 0.01\text{ s}$, $|\Delta d_{\min}| \le 10^{-4}\text{ km}$ (0.1 m), $|\Delta v_{\text{rel}}| \le 10^{-6}\text{ km/s}$; **0% false negatives** for $v_{\text{rel}} \le 15.5\text{ km/s}$ and $d^* \le 0.99 D_{\text{thresh}}$ at $\Delta t = 60\text{ s}$. |
| **NFR-03** | **Performance & Memory** | Screening $N=200$ LEO objects over 7 days at $\Delta t = 30\text{ s}$ ($T = 20{,}161$ epochs) completes in **$\le 15\text{ s}$** (and 24 h in **$\le 2\text{ s}$**) with **$< 512\text{ MB}$** peak RAM on a standard laptop CPU (no GPU, no naive 4D NumPy broadcast). |
| **NFR-04** | **Reproducibility** | Re-running `orbitguard screen` on the same snapshot directory and config produces bit-for-bit identical numerical results (`TCA`, `MISS_DISTANCE_KM`, `RELATIVE_SPEED_KMS`). |
| **NFR-05** | **Offline Testability** | `pytest` runs 100% offline with zero live network calls; HTTP behavior is tested with mocked responses. |
| **NFR-06** | **Module Isolation** | `screening.py` and `propagator.py` have **zero** imports of HTTP (`requests`/`requests_cache`), plotting (`plotly`), or CLI (`typer`) packages. |
| **NFR-07** | **Configurability & Rate Hygiene** | All run parameters are configurable via CLI flags / env / config file without editing source code; default HTTP cache TTL is $\ge 2\text{ h}$ to comply with CelesTrak policy. |

---

## 4. Data Pipeline & CelesTrak Compliance

- **Why OMM JSON/CSV Is Mandatory:** The legacy 5-digit NORAD catalog number limit was officially exhausted on **July 11, 2026** (crossing `100000+`). CelesTrak **omits 6-digit objects from legacy `FORMAT=tle` feeds**. Therefore:
  - **Primary format:** CelesTrak OMM JSON (`https://celestrak.org/NORAD/elements/gp.php?GROUP=<group>&FORMAT=json`) — native numeric types, direct `json.loads()` $\to$ Pydantic $\to$ `sgp4.omm.initialize(sat, fields)`.
  - **Secondary format:** CelesTrak OMM CSV (`FORMAT=csv`) via `sgp4.omm.parse_csv()`.
  - **Legacy TLE:** Supported **only** as a test-fixture loader for Vallado's `SGP4-VER.TLE` verification suite.
- **Rate-Limit Enforcement:** CelesTrak updates GP data every 2 hours and issues automated **HTTP 403 Forbidden** IP blocks (~2 h) on repeated polling or retrying non-200 responses. `catalog.py` enforces `requests_cache.CachedSession(backend="sqlite", expire_after=timedelta(hours=2))` and fails fast on any non-200 status. Development and tests run via `--snapshot <dir>` / `--offline`.
- **Snapshot Provenance:** `data/cache/` is disposable HTTP cache; `data/snapshots/<YYYYMMDDTHHMMSSZ>_<group>/` holds immutable `raw.json` (or `raw.csv`) + `manifest.json` with SHA-256 digest.

---

## 5. Astrodynamics & Screening Algorithm

### 5.1 Reference Frame, Gravity Model & Precision Floor
- **Frame (TEME):** SGP4 outputs Cartesian position ($\text{km}$) and velocity ($\text{km/s}$) in TEME. At a common epoch $t$, TEME is an orthogonal Cartesian frame, so $\|\mathbf{r}_B(t) - \mathbf{r}_A(t)\|$ and $\|\mathbf{v}_B(t) - \mathbf{v}_A(t)\|$ are invariant under rotation to GCRS/J2000 (the TEME precession term $\boldsymbol{\omega}_{\text{TEME}}\times\mathbf{r}_{\text{rel}}$ is $\sim 10^{-10}\text{ km/s}$, negligible).
- **Gravity Model & Errors:** Lock `WGS72` (standard for NORAD GP elements). Always inspect the SGP4 error array `e`; non-zero codes (`1–6`, e.g. decayed orbit or invalid mean elements) are logged and excluded from affected epochs.
- **Time Precision Floor:** `python-sgp4` split Julian Dates `(jd, fr)` (built via `sgp4.conveniences.jday_datetime` at boundaries and float second offsets `fr0 + dt/86400.0` inside inner loops) have a **~20.1 µs** resolution floor (~0.30 m at 15 km/s). Set optimizer `xtol = 1e-4` s (0.1 ms) to stay safely above the precision floor without solver chatter.

### 5.2 Pluggable `Propagator` Protocol (Solving the Stage A Synthetic Trap)
SGP4 accepts **Brouwer mean elements** (not osculating Cartesian $(\mathbf{r}_0, \mathbf{v}_0)$) and applies $J_2$–$J_4$ + drag, so feeding arbitrary Cartesian states into SGP4 will not match an analytical 2-body TCA. `propagator.py` therefore defines a minimal `Propagator` protocol (`propagate_grid(times)` and `propagate_pair(i, j, t)`):
- `SGP4Propagator`: production implementation wrapping `python-sgp4` `SatrecArray` / `Satrec`.
- `AnalyticalPropagator` (test utility): exact linear and circular 2-body orbits with closed-form TCA, isolating screening/TCA math from SGP4 perturbations in Stage A.

### 5.3 Provably Non-Skipping Three-Stage Screening Pipeline
At 500 km LEO ($v \approx 7.61\text{ km/s}$), head-on crossings reach $v_{\text{rel}} \approx 15.2\text{ km/s}$ (traversing a 5 km sphere's 10 km chord in **0.66 s**, while a 60 s step covers **~912 km**). Checking $d(t_k) \le D_{\text{thresh}}$ alone misses >98% of fast encounters. ORBITGUARD uses three stages:

1. **Stage 0 — Hoots Apogee/Perigee Shell Filter:** From each OMM's mean motion $n$ and eccentricity $e$, compute $a = (\mu/n^2)^{1/3}$, $r_p = a(1-e)$, $r_a = a(1+e)$. Reject any pair where $\max(r_{p,A}, r_{p,B}) - \min(r_{a,A}, r_{a,B}) > D_{\text{thresh}} + \Delta r_{\text{pert}}$ ($\Delta r_{\text{pert}} = 50\text{ km}$ bounds 7-day $J_2$ radius oscillations). Eliminates 60–90% of pairs in <1 ms.
2. **Stage 1 — Per-Epoch Spatial Indexing (`scipy.spatial.cKDTree`):** Propagate all $N$ satellites once onto the coarse grid $t_0, \dots, t_{T-1}$ ($\Delta t = 30\text{ s}$ default). At each epoch $t_k$, query `cKDTree(R[:, k, :]).query_pairs(r=R_coarse, output_type='ndarray')` with the non-skipping radius:
   $$R_{\text{coarse}} = D_{\text{thresh}} + v_{\text{rel,max}}\frac{\Delta t}{2} + \delta_{\text{curv}}$$
   For LEO ($v_{\text{rel,max}} = 16\text{ km/s}$, $D_{\text{thresh}} = 5\text{ km}$, close-approach curvature sagitta $\frac{1}{8}a_{\text{rel}}\Delta t^2 \approx 0.12\text{–}0.50\text{ km}$ with conservative buffer $\delta_{\text{curv}} = 15\text{ km}$): **$R_{\text{coarse}} = 260\text{ km}$ at $\Delta t = 30\text{ s}$** (or **$500\text{ km}$ at $\Delta t = 60\text{ s}$**; use $v_{\text{rel,max}} = 22\text{ km/s}$ for eccentric/GTO). Because every $t^* \in [t_k, t_{k+1}]$ is within $\Delta t/2$ of an endpoint, no true encounter can escape both endpoints.
3. **Stage 2 — Root-Finding TCA Refinement, Boundary Checks & RIC Decomposition:**
   - For each flagged pair $(i, j)$ on $[t_k, t_{k+1}]$, evaluate the range-rate numerator $f(t) = \mathbf{r}_{\text{rel}}(t)\cdot\mathbf{v}_{\text{rel}}(t)$ (using $\mathbf{v}_{\text{rel}}$ returned by SGP4 at zero extra cost).
   - If $f(t_k) < 0$ and $f(t_{k+1}) > 0$, solve $f(t) = 0$ on live propagator states with `scipy.optimize.brentq(..., xtol=1e-4)` — smooth through $d=0$ (no cusp) and superlinearly convergent in ~6–10 calls.
   - Fallback: if a bracket contains multiple extrema or fails sign-change bracketing while $d(t_k)$ or $d(t_{k+1})$ is small, refine $d^2(t)$ via `scipy.optimize.minimize_scalar(..., method='bounded', options={'xatol': 1e-4})`.
   - Always check window boundaries $t_{\text{start}}$ (if $f(t_0) > 0$) and $t_{\text{end}}$ (if $f(t_{T-1}) < 0$), deduplicate identical TCAs landing on a grid point $t_k$ (within `1e-2` s) while preserving distinct multi-orbit encounters, and retain only candidates with $d(\text{TCA}) \le D_{\text{thresh}}$.
   - At TCA, compute primary-object **RIC (Radial / In-track / Cross-track)** components (~10 lines of NumPy):
     $$\hat{\mathbf{R}} = \frac{\mathbf{r}_A}{\|\mathbf{r}_A\|}, \quad \hat{\mathbf{C}} = \frac{\mathbf{r}_A \times \mathbf{v}_A}{\|\mathbf{r}_A \times \mathbf{v}_A\|}, \quad \hat{\mathbf{I}} = \hat{\mathbf{C}} \times \hat{\mathbf{R}}$$

---

## 6. Output Schema (CCSDS 508.0-B-1–Inspired, Non-Operational)

Field names mirror **CCSDS 508.0-B-1 (CDM)** conventions for forward compatibility, while explicitly suffixing `_KM` / `_KMS` (since strict CCSDS CDMs mandate `m` and `m/s`) and marking every record non-operational:

```json
{
  "SCHEMA_VERSION": "orbitguard-screening-v1",
  "OPERATIONAL_STATUS": "NON_OPERATIONAL_SCREENING_CANDIDATE",
  "ORIGINATOR": "ORBITGUARD",
  "CREATION_DATE": "2026-12-10T15:00:00Z",
  "PROPAGATOR": "SGP4_WGS72",
  "REF_FRAME": "TEME",
  "SCREENING_THRESHOLD_KM": 5.0,
  "INPUT_CATALOG_SHA256": "<sha256>",
  "CONFIG_SHA256": "<sha256>",
  "TCA": "2026-12-12T04:18:22.417Z",
  "MISS_DISTANCE_KM": 1.842,
  "RELATIVE_SPEED_KMS": 14.217,
  "RELATIVE_POSITION_TEME_KM": [0.912, -1.420, 0.735],
  "RELATIVE_VELOCITY_TEME_KMS": [-10.11, 8.42, 5.38],
  "RELATIVE_POSITION_RIC_KM": [0.104, 1.812, -0.314],
  "OBJECT1": {
    "OBJECT_DESIGNATOR": "25544",
    "OBJECT_NAME": "ISS (ZARYA)",
    "INTERNATIONAL_DESIGNATOR": "1998-067A",
    "EPOCH": "2026-12-10T12:00:00Z",
    "ELEMENT_AGE_DAYS": 1.68,
    "STALE_WARNING": false
  },
  "OBJECT2": {
    "OBJECT_DESIGNATOR": "100123",
    "OBJECT_NAME": "EXAMPLE-DEB",
    "INTERNATIONAL_DESIGNATOR": "2026-045B",
    "EPOCH": "2026-12-10T09:30:00Z",
    "ELEMENT_AGE_DAYS": 1.78,
    "STALE_WARNING": false
  }
}
```
CSV export flattens each candidate to one row (`OBJECT1_*`, `OBJECT2_*`, `TCA`, `MISS_DISTANCE_KM`, `RELATIVE_SPEED_KMS`, `REL_POS_R_KM`, `REL_POS_I_KM`, `REL_POS_C_KM`, `STALE_WARNING`, `INPUT_CATALOG_SHA256`).

---

## 7. Technology Stack & Minimal Architecture

### 7.1 Reuse Stack (No Hand-Rolling)
- **Core runtime:** `python-sgp4` (`omm`, `SatrecArray`, `jday_datetime`), `numpy`, `scipy` (`spatial.cKDTree`, `optimize.brentq`, `optimize.minimize_scalar`), `pydantic` v2 + `pydantic-settings`, `requests-cache` (SQLite, 2h TTL), `typer`, `pandas`, `plotly`.
- **Testing:** `pytest`, `hypothesis` (property-based symmetry & coarse-step invariance tests).
- **Explicitly excluded from v1.0:** `astropy` (heavy dependency; ~100–500 µs/call `Time` overhead in inner loops; TEME-only v1 needs no frame transforms), `Skyfield` (wraps `python-sgp4`'s exact same C++ engine), FastAPI, PostgreSQL, React, Docker, Kubernetes, GPU libraries, ML frameworks.

### 7.2 Flat 7-Module Architecture (One-Way Dependency DAG)

```text
ORBITGUARD/
├── src/orbitguard/
│   ├── __init__.py
│   ├── models.py        # Pydantic models: OMMRecord, ScreeningConfig, ConjunctionCandidate, SnapshotManifest
│   ├── catalog.py       # CelesTrak client (requests-cache 2h TTL, non-200 abort), SHA-256 snapshots, OMM JSON/CSV loader
│   ├── propagator.py    # Propagator protocol + SGP4Propagator (SatrecArray, WGS-72, error-code checks)
│   ├── screening.py     # Hoots shell filter -> cKDTree coarse screen -> brentq/minimize_scalar TCA + RIC
│   ├── reporting.py     # CDM-inspired JSON/CSV export, run summary, SOCRATES CSV reconciliation
│   ├── plotting.py      # Plotly HTML d(t) & 3D TEME/RIC encounter plots
│   └── cli.py           # Typer CLI: fetch, screen, plot, validate-socrates
├── tests/
│   ├── unit/            # models, catalog (mocked HTTP), propagator, screening, reporting
│   ├── validation/      # Vallado SGP4-VER, analytic synthetic + Hypothesis, SOCRATES snapshot comparison
│   └── fixtures/        # Frozen OMM JSON/CSV snapshots, SGP4-VER.TLE, tcppver.out, SOCRATES CSV
├── data/                # cache/ (gitignored) & snapshots/ (gitignored except small test fixtures)
├── docs/                # math_and_assumptions.md, validation_report.md
├── pyproject.toml
├── README.md
└── LICENSE
```

**Dependency DAG:** `models` $\leftarrow$ `{catalog, propagator}` $\leftarrow$ `screening` $\leftarrow$ `{reporting, plotting}` $\leftarrow$ `cli`.

---

## 8. Three-Tier Validation Strategy

| Tier | Public Oracle | What It Verifies | Quantitative Pass Criteria |
|---|---|---|---|
| **Tier 1: Propagation** | Vallado `SGP4-VER.TLE` + `tcppver.out` (AIAA 2006-6753, 33 satellites) | `SGP4Propagator` wrapper, WGS-72 constants, time conversion, error-code handling. | Max pos error $\le 10^{-6}\text{ km}$; max vel error $\le 10^{-9}\text{ km/s}$; 100% SGP4 error-code match. |
| **Tier 2: Screening & TCA** | Analytic synthetic orbits (`AnalyticalPropagator`) + `hypothesis` | Mid-step head-on ($15\text{ km/s}$, $t^* = t_k + \Delta t/2$), boundary TCAs, slow drift, multi-encounter per pair, non-intersecting shells, symmetry & step invariance. | $|\Delta\text{TCA}| \le 0.01\text{ s}$; $|\Delta d_{\min}| \le 10^{-4}\text{ km}$; $|\Delta v_{\text{rel}}| \le 10^{-6}\text{ km/s}$; 0% FN, 0% FP. |
| **Tier 3: Real-Data E2E** | CelesTrak **SOCRATES Plus** CSV report on a frozen GP snapshot (~50–200 matched objects) | Full pipeline on real GP records against an independent public SGP4 screener. | $\ge 95\%$ recall on epoch-matched pairs; $|\Delta\text{TCA}| \le 1.0\text{ s}$; $|\Delta d_{\min}| \le 0.1\text{ km}$; $|\Delta v_{\text{rel}}| \le 0.01\text{ km/s}$; residual deltas documented. |

---

## 9. Staged MVP Roadmap & Effort Estimate

Estimated effort for one competent Python developer: **24–44 core hours** (~40–60 hours / 4 weeks at 10–15 hrs/week including astrodynamics study and documentation).

| Stage | Scope | Deliverable | Est. Core Effort |
|---|---|---|---|
| **Stage A — Synthetic 2-Sat MVP** | `models.py`, `Propagator` protocol + `AnalyticalPropagator`, `brentq` TCA + RIC, Tier-2 synthetic tests | Exact analytic TCA & miss distance recovered on head-on, boundary, and slow encounters | 4–8 hrs |
| **Stage B — Real 2-Sat Pipeline** | `catalog.py` (CelesTrak + `requests-cache` + SHA-256 snapshot + OMM JSON/CSV), `SGP4Propagator`, Tier-1 Vallado test | Validated real-satellite propagation passing `SGP4-VER.TLE` / `tcppver.out` | 4–6 hrs |
| **Stage C — Small Catalog (25–50 objs)** | `screening.py` (Hoots shell filter + `cKDTree` with $R_{\text{coarse}}$ + multi-encounter dedup), `reporting.py`, `cli.py` | End-to-end CLI screening exporting CDM-inspired JSON/CSV with `hypothesis` tests | 8–14 hrs |
| **Stage D — Expanded Catalog (200+ objs) & Release** | `SatrecArray` benchmarks (200–1,000+ LEO), `plotting.py`, `validate-socrates`, `docs/validation_report.md` | Verified v1.0 release meeting all 7 DoD criteria | 8–16 hrs |

---

## 10. Risks & Explicit Scope Exclusions

### 10.1 Technical & Operational Risks

| Risk | Impact | Concrete Mitigation |
|---|---|---|
| **Fast-encounter skipping** | Silent false negatives (>98% missed at 60 s without margin) | Enforce $R_{\text{coarse}} = D_{\text{thresh}} + v_{\text{rel,max}}\frac{\Delta t}{2} + \delta_{\text{curv}}$ + Tier-2 mid-step head-on test. |
| **CelesTrak HTTP 403 IP ban** | Data fetch blocked for ~2 h | `requests-cache` 2h SQLite TTL, hard abort on non-200, offline `--snapshot` mode. |
| **Naive 4D NumPy broadcast OOM** | 19.35 GB allocation for $N=200, T=20{,}161$ | Strictly forbid `(N, N, T, 3)` arrays; use per-epoch `cKDTree` (<512 MB RAM). |
| **SGP4 propagation errors (`e != 0`)** | Silent `NaN` states from decayed/corrupt OMMs | Inspect `e != 0` on every `SatrecArray.sgp4` call; log and exclude errored states. |
| **Stale GP elements** | Multi-km in-track SGP4 drift | Record `ELEMENT_AGE_DAYS` and emit `STALE_WARNING` above 7 days. |
| **Live-network test flakiness** | Broken CI & CelesTrak rate violations | 100% offline `pytest` using frozen fixtures and mocked HTTP. |

### 10.2 Explicit Scope Exclusions (v1.0)
Excluded from v1.0: covariance propagation, collision probability ($P_c$), orbit determination / Kalman filtering, atmospheric density modeling, manoeuvre detection or avoidance optimization, Space-Track API integration, web APIs/frontends, and operational collision warnings.

---

## 11. v1.0 Definition of Done

1. **Data & Compliance:** `orbitguard fetch` ingests CelesTrak OMM JSON & CSV (6+ digit safe), enforces a 2h SQLite cache with non-200 abort, validates via Pydantic, flags stale elements (>7 d), and writes immutable SHA-256 snapshots; `pytest` runs 100% offline.
2. **Tier-1 Propagation:** `pytest tests/validation/test_vallado.py` passes against `SGP4-VER.TLE` / `tcppver.out` ($\le 10^{-6}\text{ km}$ pos, $\le 10^{-9}\text{ km/s}$ vel, 100% error-code match).
3. **Tier-2 Synthetic & Property Tests:** Passes head-on mid-step ($15\text{ km/s}$), boundary, slow-drift, multi-encounter, and non-intersecting scenarios ($|\Delta\text{TCA}| \le 0.01\text{ s}$, $|\Delta d_{\min}| \le 10^{-4}\text{ km}$, 0% FN/FP) plus `hypothesis` symmetry and step-invariance checks.
4. **Tier-3 SOCRATES Benchmark:** `orbitguard validate-socrates` achieves $\ge 95\%$ recall on epoch-matched pairs ($|\Delta\text{TCA}| \le 1.0\text{ s}$, $|\Delta d_{\min}| \le 0.1\text{ km}$, $|\Delta v_{\text{rel}}| \le 0.01\text{ km/s}$) with results documented in `docs/validation_report.md`.
5. **Performance & Memory:** Screens $N \ge 200$ LEO objects over 7 days at $\Delta t = 30\text{ s}$ in $\le 15\text{ s}$ and $< 512\text{ MB}$ peak RAM on a laptop CPU.
6. **Outputs & Visualization:** `orbitguard screen` produces reproducible, hash-pinned CDM-inspired JSON/CSV (with RIC components and `NON_OPERATIONAL_SCREENING_CANDIDATE` tag); `orbitguard plot` generates interactive Plotly HTML encounter reports.
7. **Packaging & Docs:** Clean `pyproject.toml` install (`pip install -e .`), green CI, and concise `README.md`, `docs/math_and_assumptions.md`, and `docs/validation_report.md`.

---

## 12. Planned Post-v1.0 Extensions

- **v1.1 — Live 3D Orbital Globe Web UI (GitHub Pages):** After the Python framework (`v1.0`) is validated and released, add a static `web/` frontend (**CesiumJS** or **Three.js** + **`satellite.js`** for 60 FPS client-side SGP4 orbit rendering + Plotly $d(t)$ charts) hosted for free on **GitHub Pages**. A scheduled GitHub Actions workflow (every 6 hours) runs `orbitguard fetch` + `orbitguard screen` and publishes static `catalog.json` + `conjunctions.json`—automatically picking up newly launched satellites with zero backend servers, zero databases, and zero visitor hits on CelesTrak. Zero changes to `src/orbitguard/` are required.
- **v2.0 — Collision Probability Engine (`risk.py`):** Add a self-contained **NASA CARA–validated pure-Python 2D collision probability ($P_c$)** engine (Foster/Alfano encounter-plane integration) over public sample/synthetic CCSDS CDMs (e.g., CARA test cases or ESA Kelvins) without altering any v1.0 module interfaces.
