# ORBITGUARD v1.0 — System & Architecture Diagrams

Complete visual reference for [description.md](file:///Users/jihadgarti/Documents/GitHub/OrbitGuard/description.md). All diagrams use vertical layouts and compact multi-line labels so they stay large and readable.

---

## 1. End-to-End System & Data Pipeline

```mermaid
flowchart TD
    subgraph EXT["1. External Public Data"]
        CT["CelesTrak GP API
OMM JSON primary / CSV secondary"]
        SOC["SOCRATES Plus CSV
Tier-3 Public Oracle"]
    end

    subgraph ING["2. Acquisition and Provenance - catalog.py"]
        RC["requests-cache SQLite
2h TTL, 403/429 fast-abort"]
        SNAP["Immutable Snapshot
raw.json + manifest.json SHA-256"]
        PYD["Pydantic v2 Validation
6+ digit IDs, range checks, stale > 7d"]
        RC --> SNAP --> PYD
    end

    subgraph CORE["3. Pure Astrodynamics Core - Zero I/O"]
        PROP["SGP4Propagator
SatrecArray, TEME, WGS-72, e != 0"]
        S0["Stage 0: Hoots Shell Filter
Apogee / Perigee overlap"]
        S1["Stage 1: Per-Epoch cKDTree
Non-skipping R_coarse bound"]
        S2["Stage 2: brentq + RIC
r_rel . v_rel = 0, boundaries, dedup"]
        PROP --> S0 --> S1 --> S2
    end

    subgraph OUT["4. Outputs and Verification"]
        CDM["CDM-Inspired JSON and CSV
NON_OPERATIONAL tag"]
        PLOT["Plotly HTML Plots
d(t) curve + 3D TEME/RIC"]
        VAL["validate-socrates
Recall, dTCA, dMiss, dVrel"]
    end

    CT --> RC
    PYD --> PROP
    S2 --> CDM
    S2 --> PLOT
    CDM --> VAL
    SOC --> VAL
```

---

## 2. Flat 7-Module Architecture & One-Way Dependency DAG

Enforces **NFR-06**: `propagator.py` and `screening.py` have **zero** imports of HTTP, plotting, or CLI packages.

```mermaid
flowchart TD
    CLI["cli.py
Typer: fetch, screen, plot, validate-socrates"]

    subgraph IO["Presentation and Export Layer"]
        REP["reporting.py
JSON/CSV + SOCRATES diff"]
        PLT["plotting.py
Plotly HTML figures"]
    end

    subgraph DATA["Data Layer"]
        CAT["catalog.py
requests-cache + SHA-256 snapshots"]
    end

    subgraph PURE["Pure Astrodynamics Core - Zero I/O"]
        SCR["screening.py
Hoots + cKDTree + brentq + RIC"]
        PRP["propagator.py
Propagator protocol + SGP4Propagator"]
        SCR --> PRP
    end

    MOD["models.py
Pydantic v2: OMMRecord, Config, Candidate, Manifest"]
    V11["Post-v1.0 (v1.1): web/ Live 3D Globe
CesiumJS or Three.js + satellite.js on GitHub Pages"]
    V2["Future v2.0: risk.py
NASA CARA 2D Pc on sample CDMs"]

    CLI --> CAT
    CLI --> SCR
    CLI --> REP
    CLI --> PLT

    REP --> SCR
    PLT --> SCR

    CAT --> MOD
    PRP --> MOD
    SCR --> MOD
    REP --> MOD
    PLT --> MOD

    V11 -.-> REP
    V2 -.-> SCR
    V2 -.-> MOD
```

---

## 3. Pluggable `Propagator` Protocol & Core Data Models

### 3a. Propagator Protocol (Solves the Stage A Synthetic Trap)

`screening.py` talks only to `Propagator`, allowing exact analytical trajectories in Stage A tests and `SGP4Propagator` in production.

```mermaid
classDiagram
    class Propagator {
        <<Protocol>>
        +propagate_grid(times_utc) GridState
        +propagate_pair(i, j, t_sec) PairState
    }

    class SGP4Propagator {
        -satrec_array: SatrecArray
        -gravity: WGS72
        +from_omm_records(records) SGP4Propagator
        +propagate_grid(times_utc) GridState
        +propagate_pair(i, j, t_sec) PairState
    }

    class AnalyticalPropagator {
        <<TestUtility>>
        +linear_crossing() AnalyticalPropagator
        +circular_two_body() AnalyticalPropagator
        +propagate_grid(times_utc) GridState
        +propagate_pair(i, j, t_sec) PairState
    }

    Propagator <|.. SGP4Propagator : implements
    Propagator <|.. AnalyticalPropagator : implements
```

### 3b. Core Pydantic v2 Models (`models.py`)

```mermaid
classDiagram
    class OMMRecord {
        +OBJECT_NAME: str
        +NORAD_CAT_ID: str
        +EPOCH: datetime
        +MEAN_MOTION: float
        +ECCENTRICITY: float
        +INCLINATION: float
        +is_stale(ref_time, max_days) bool
    }

    class ScreeningConfig {
        +t_start: datetime
        +t_end: datetime
        +dt_sec: float
        +threshold_km: float
        +v_rel_max_kms: float
        +max_element_age_days: float
    }

    class ConjunctionCandidate {
        +OPERATIONAL_STATUS: str
        +TCA: datetime
        +MISS_DISTANCE_KM: float
        +RELATIVE_SPEED_KMS: float
        +RELATIVE_POSITION_TEME_KM: list
        +RELATIVE_POSITION_RIC_KM: list
        +INPUT_CATALOG_SHA256: str
        +STALE_WARNING: bool
    }

    ConjunctionCandidate --> OMMRecord : OBJECT1 and OBJECT2
    ConjunctionCandidate ..> ScreeningConfig : configured by
```

---

## 4. Provably Non-Skipping 3-Stage Conjunction Screening Pipeline

At 500 km LEO ($v_{\text{rel}} \approx 15.2\text{ km/s}$), a 5 km sphere is crossed in **0.66 s** while a 30 s step spans **456 km**. Sizing $R_{\text{coarse}} = D_{\text{thresh}} + v_{\text{rel,max}}\frac{\Delta t}{2} + \delta_{\text{curv}}$ guarantees **0% missed encounters**.

```mermaid
flowchart TD
    IN["Input: N Validated OMM Records
Config: dt = 30s, D_thresh = 5 km"]

    subgraph ST0["Stage 0 - Hoots Shell Filter"]
        AP["Compute perigee r_p and apogee r_a
for all N satellites"]
        FLT["Drop pair if
max(r_p) - min(r_a) > D_thresh + 50 km"]
        AP --> FLT
    end

    subgraph ST1["Stage 1 - Batch SGP4 + cKDTree"]
        GRID["SatrecArray.sgp4 on T epochs
R, V shape (N, T, 3) (~194 MB for N=200, 7d)"]
        ERR["Mask timestamps where SGP4 error e != 0"]
        KD["Per epoch t_k: cKDTree.query_pairs(r = R_coarse)
R_coarse = 260 km at 30s, or 500 km at 60s"]
        GRID --> ERR --> KD
    end

    subgraph ST2["Stage 2 - TCA Refinement, Boundaries and RIC"]
        BRK["Evaluate f(t) = r_rel(t) . v_rel(t)
at t_k and t_next"]
        SIGN{"f(t_k) < 0 AND
f(t_next) > 0 ?"}
        BRENT["scipy.optimize.brentq(f, t_k, t_next)
xtol = 1e-4 s on live propagator"]
        FALL["Fallback: minimize_scalar(d^2)
plus check boundaries t_start, t_end"]
        DEDUP["Deduplicate grid-boundary hits (1e-2 s)
Keep distinct multi-orbit passes"]
        THRESH{"d(TCA) <= D_thresh ?"}
        RIC["Compute primary-frame RIC (R, I, C)
Emit ConjunctionCandidate"]
        DROP["Discard pair"]

        BRK --> SIGN
        SIGN -- "Yes" --> BRENT --> DEDUP
        SIGN -- "No" --> FALL --> DEDUP
        DEDUP --> THRESH
        THRESH -- "Yes" --> RIC
        THRESH -- "No" --> DROP
    end

    IN --> ST0 --> ST1 --> ST2
```

---

## 5. CLI Execution & CelesTrak Rate-Limit Sequence

Compact 5-participant flow showing 2-hour SQLite caching, HTTP 403/429 fast-abort, offline screening, and Plotly reporting.

```mermaid
sequenceDiagram
    actor User
    participant CLI as cli.py
    participant CAT as catalog.py
    participant CT as CelesTrak API
    participant ENG as Core and Output

    User->>CLI: orbitguard fetch --group active
    CLI->>CAT: fetch_catalog("active", "json")
    alt SQLite Cache Hit (age under 2h)
        CAT-->>CLI: Cached bytes (no network)
    else Cache Miss
        CAT->>CT: GET gp.php?GROUP=active&FORMAT=json
        alt HTTP 200 OK
            CT-->>CAT: Raw OMM JSON
            CAT->>CAT: Write snapshot + SHA-256 manifest
            CAT-->>CLI: Snapshot ready
        else HTTP 403 / 429 / Error
            CT-->>CAT: Non-200 status
            CAT-->>CLI: Fast abort (0 retries)
            CLI-->>User: Error + suggest --snapshot
        end
    end

    User->>CLI: orbitguard screen --snapshot SNAPSHOT_DIR
    CLI->>CAT: Load and Pydantic-validate OMMs
    CAT-->>CLI: Valid records + SHA-256
    CLI->>ENG: Run Stages 0, 1, 2 and export
    ENG-->>User: results.json, results.csv, summary

    User->>CLI: orbitguard plot --results results.json
    CLI->>ENG: Render Plotly HTML
    ENG-->>User: event_0.html (d(t) + 3D RIC)
```

---

## 6. Three-Tier Public Validation Oracle Hierarchy

Zero registration required, 100% offline in CI, with concrete quantitative pass/fail gates.

```mermaid
flowchart TD
    subgraph T1["Tier 1 - Propagation Oracle"]
        O1["Vallado SGP4-VER.TLE + tcppver.out
33 sats: LEO, MEO, GEO, Molniya, decay"]
        G1["Pass Gate: Pos <= 1e-6 km (1 mm),
Vel <= 1e-9 km/s, 100% error-code match"]
        O1 --> G1
    end

    subgraph T2["Tier 2 - Screening and TCA Oracle"]
        O2["AnalyticalPropagator + Hypothesis
15 km/s mid-step head-on, boundary, slow drift"]
        G2["Pass Gate: |dTCA| <= 0.01 s,
|dMiss| <= 0.1 m, 0% FN and 0% FP"]
        O2 --> G2
    end

    subgraph T3["Tier 3 - Real-Data E2E Oracle"]
        O3["CelesTrak SOCRATES Plus CSV
Frozen GP snapshot, 50-200 matched objects"]
        G3["Pass Gate: >= 95% recall,
|dTCA| <= 1.0 s, |dMiss| <= 0.1 km"]
        O3 --> G3
    end

    REL["Verified ORBITGUARD v1.0 Release
docs/validation_report.md"]

    G1 --> O2
    G2 --> O3
    G3 --> REL
```

---

## 7. Staged MVP Progression (Stage A → B → C → D)

```mermaid
flowchart TD
    A["Stage A - Synthetic 2-Sat MVP (4-8 hrs)
models.py + Propagator + AnalyticalPropagator + brentq + RIC
Exit Gate: Tier-2 analytic tests pass (0% FN, |dTCA| <= 0.01 s)"]

    B["Stage B - Real 2-Sat Pipeline (4-6 hrs)
catalog.py (requests-cache + SHA-256) + SGP4Propagator (WGS-72)
Exit Gate: Tier-1 Vallado 33-sat test passes (<= 1 mm)"]

    C["Stage C - Small Catalog 25-50 Objs (8-14 hrs)
screening.py (Hoots + cKDTree + dedup) + reporting.py + cli.py
Exit Gate: Offline CLI + Hypothesis symmetry/invariance pass"]

    D["Stage D - Expanded 200+ Objs and Release (8-16 hrs)
SatrecArray benchmarks + plotting.py + validate-socrates + docs
Exit Gate: Tier-3 >= 95% recall, <= 15s and < 512 MB RAM"]

    A --> B --> C --> D
```

---

## 8. Incremental Build & Module Integration Flow (`M0` → `M3`)

Shows how `models.py` and the `Propagator` protocol (`OG-04`) connect the completed `M0` foundation to the synthetic MVP (`M1`), real SGP4 pipeline (`M2`), and full screening CLI (`M3`).

```mermaid
flowchart TD
    M0["Already Built - M0
pyproject.toml, cli.py, CI/CD, offline pytest"]

    subgraph NEXT["Issue #4 - OG-04"]
        MOD["models.py
OMMRecord, ScreeningConfig,
ConjunctionCandidate, SnapshotManifest"]
        PROT["propagator.py
Propagator Protocol
propagate_grid + propagate_pair"]
    end

    subgraph M1["Issue #5 and #6 - Synthetic MVP"]
        ANA["AnalyticalPropagator
exact linear and circular orbits"]
        TCA["screening.py (pair core)
brentq TCA + RIC + Tier-2 tests"]
    end

    subgraph M2["Issue #7, #8 and #9 - Real Data"]
        CAT["catalog.py
CelesTrak OMM JSON/CSV
2h cache + SHA-256 snapshot"]
        SGP["SGP4Propagator
python-sgp4 SatrecArray
WGS-72 + Tier-1 Vallado test"]
    end

    subgraph M3["Issue #10 to #12 - Full Engine and CLI"]
        SCR["screening.py (multi-sat)
Hoots filter + cKDTree R_coarse + dedup"]
        OUT["reporting.py + cli.py
JSON/CSV export + fetch / screen"]
    end

    M0 --> MOD
    MOD --> PROT
    PROT --> ANA --> TCA
    MOD --> CAT --> SGP
    PROT --> SGP
    TCA --> SCR
    SGP --> SCR
    SCR --> OUT
```
