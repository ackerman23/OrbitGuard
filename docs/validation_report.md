# Validation & Benchmark Report

> **Scope note:** ORBITGUARD is a non-operational conjunction screening engine built on public CelesTrak GP (OMM) elements and SGP4, plus optional CCSDS OEM/OCM ephemerides. All outputs are tagged `NON_OPERATIONAL_SCREENING_CANDIDATE` and must not be used for operational collision avoidance or flight safety decisions.

Offline verification numbers across all four validation tiers (Vallado SGP4, synthetic/Hypothesis, SOCRATES Plus, and NASA CARA 2D $P_c$), plus laptop-scale runtime and memory benchmarks.

---

## 1. Test Machine & Versions

All results below were measured 100% offline (`pytest --disable-socket`) on a single laptop CPU:

| Component | Value |
|---|---|
| **Platform** | `macOS-26.6-arm64` (Apple Silicon) |
| **Python** | `3.12.15` |
| **Core Libraries** | `sgp4 2.27`, `numpy 2.5.5`, `scipy 1.18.1`, `pydantic 2.14.4`, `plotly 6.9.0`, `typer 0.29.3` |
| **Testing & QA** | `pytest` (`--disable-socket`), `hypothesis 6.170.40`, `ruff`, `mypy --strict` |
| **Gravity / Frame Lock** | `WGS72` gravity constants, inertial `TEME` frame (`km`, `km/s`) |

---

## 2. Summary

| Validation Gate | Target | Measured Result | Status |
|---|---|---|---|
| **Tier 1 — Vallado SGP4 (`SGP4-VER.TLE`)** | Pos $\le 10^{-6}\text{ km}$, Vel $\le 10^{-9}\text{ km/s}$, 100% error codes | Max pos `1.203e-07 km`, max vel `4.997e-10 km/s`, `7/7` error codes matched (`666` valid rows) | **PASS** |
| **Tier 2 — Synthetic & Hypothesis** | $\|\Delta\text{TCA}\| \le 0.01\text{ s}$, $\|\Delta d_{\min}\| \le 10^{-4}\text{ km}$, 0% FN/FP | Max $\|\Delta\text{TCA}\| = 1.14 \times 10^{-13}\text{ s}$, max $\|\Delta d_{\min}\| = 1.19 \times 10^{-12}\text{ km}$, 0% FN/FP | **PASS** |
| **Tier 3 — SOCRATES Plus Reconciliation (Synthetic Schema Fixture)** | Recall $\ge 95\%$, $\|\Delta\text{TCA}\| \le 1.0\text{ s}$, $\|\Delta d_{\min}\| \le 0.1\text{ km}$, $\|\Delta v_{\text{rel}}\| \le 0.01\text{ km/s}$ | **100.00% recall (`16/16`)**, max $\|\Delta\text{TCA}\| = 0.0059\text{ s}$, max $\|\Delta d_{\min}\| = 0.00049\text{ km}$, max $\|\Delta v_{\text{rel}}\| = 0.000492\text{ km/s}$ *(synthetic 30-sat schema fixture; real archived CelesTrak snapshot tracked under benchmark Pillar 2)* | **PASS** |
| **Scale — `N = 200` LEO, 24 h (`dt = 30 s`)** | $\le 2.0\text{ s}$ wall, $< 512\text{ MiB}$ peak RSS | **`0.533 s`** wall, **`114.4 MiB`** peak RSS | **PASS** |
| **Scale — `N = 200` LEO, 7 d (`dt = 30 s`)** | $\le 15.0\text{ s}$ wall, $< 512\text{ MiB}$ peak RSS | **`3.799 s`** wall, **`305.0 MiB`** peak RSS | **PASS** |
| **Scale — `N = 1,000` LEO, 7 d (`chunk = 24 h`)** | $< 512\text{ MiB}$ peak RSS | **`47.265 s`** wall, **`409.1 MiB`** peak RSS | **PASS** |

---

## 3. Tier 1 — Propagation Accuracy (Vallado SGP4 Verification)

**Test module:** [`tests/validation/test_vallado.py`](../tests/validation/test_vallado.py)  
**Fixtures:** [`tests/fixtures/SGP4-VER.TLE`](../tests/fixtures/SGP4-VER.TLE) and [`tests/fixtures/tcppver.out`](../tests/fixtures/tcppver.out) (David Vallado's 33-entry official SGP4 verification suite).

### Measured Residuals

| Metric | Target | Measured | Margin |
|---|---|---|---|
| Valid state vectors checked | All 666 reference rows | **666 / 666** | Exact |
| Max position residual ($\max \| \mathbf{r} - \mathbf{r}_{\text{ref}} \|_\infty$) | $\le 1.0 \times 10^{-6}\text{ km}$ (`1 mm`) | **`1.203e-07 km`** (`0.12 mm`) | 8.3× below limit |
| Median position residual | — | **`4.072e-09 km`** (`4.1 µm`) | — |
| Max velocity residual ($\max \| \mathbf{v} - \mathbf{v}_{\text{ref}} \|_\infty$) | $\le 1.0 \times 10^{-9}\text{ km/s}$ | **`4.997e-10 km/s`** | 2.0× below limit |
| Median velocity residual | — | **`3.980e-10 km/s`** | — |
| `propagate_grid(datetime, offsets_s)` (Vanguard 1) | $\le 1.5 \times 10^{-5}\text{ km}$ | Pos **`4.731e-09 km`**, Vel **`4.983e-10 km/s`** | Within ~20.1 µs split-JD floor |
| Error-code match (decayed / corrupt orbits) | 100% (`7/7`) | **7 / 7 exact match** | Exact |

### Errored / Decayed Cases Verified (`e != 0` Masked to `NaN`)

All 7 non-zero SGP4 error codes in `SGP4-VER.TLE` are matched identically and masked to `NaN` in `PropagationGrid`:

- `NORAD 22312` → error code `1`
- `NORAD 28350` → error code `1`
- `NORAD 28872` → error code `6`
- `NORAD 29141` → error code `6`
- `NORAD 33333` → error code `4`
- `NORAD 33334` → error code `3`
- `NORAD 20413` → error code `6`

Additionally, `test_vallado_vanguard_wgs72_gravity_lock` confirms `SGP4Propagator` locks `WGS72` (matching `Satrec(..., WGS72)` to `< 1e-7 km` while diverging from `WGS84` by `> 5 m`).

---

## 4. Tier 2 — Screening, TCA Refinement & Invariants

**Test modules:**
- [`tests/validation/test_synthetic_tier2.py`](../tests/validation/test_synthetic_tier2.py) — closed-form analytical trajectories via `AnalyticalPropagator`
- [`tests/validation/test_property_invariants.py`](../tests/validation/test_property_invariants.py) — `hypothesis` property-based tests
- [`tests/validation/test_integration_m3.py`](../tests/validation/test_integration_m3.py) — 30-satellite offline integration, brute-force cross-check, and CLI reproducibility

### Closed-Form Synthetic Scenarios

Targets: $|\Delta\text{TCA}| \le 0.01\text{ s}$, $|\Delta d_{\min}| \le 10^{-4}\text{ km}$, $|\Delta v_{\text{rel}}| \le 10^{-6}\text{ km/s}$, 0% false negatives / 0% false positives.

| Scenario | Ground Truth | Measured $\|\Delta\text{TCA}\|$ | Measured $\|\Delta d_{\min}\|$ | Measured $\|\Delta v_{\text{rel}}\|$ | Outcome |
|---|---|---|---|---|---|
| Head-on polar LEO (`15.2 km/s`, `dt = 60 s`, mid-step `t* = 90 s`) | `d_min = 0.0 km` | `5.684e-14 s` | `1.191e-12 km` | `0.000e+00 km/s` | **PASS** |
| Head-on polar LEO (`15.2 km/s`, `dt = 60 s`, mid-step `t* = 90 s`) | `d_min = 0.5 km` | `0.000e+00 s` | `0.000e+00 km` | `0.000e+00 km/s` | **PASS** |
| Head-on polar LEO (`15.2 km/s`, `dt = 60 s`, mid-step `t* = 90 s`) | `d_min = 4.95 km` | `1.137e-13 s` | `1.821e-13 km` | `0.000e+00 km/s` | **PASS** |
| Head-on polar LEO just outside threshold (`1.01 × D_thresh`) | `d_min = 5.05 km` | — | 0 candidates | — | **PASS (0 FP)** |
| Window boundary TCAs (`t_start = 0 s`, `t_end = 120 s`) | `d_min = 2.0 km` | $\le 10^{-12}\text{ s}$ | $\le 10^{-12}\text{ km}$ | $\le 10^{-12}\text{ km/s}$ | **PASS** |
| Slow formation drift (`0.02 km/s`, >400 s inside 5 km sphere) | `d_min = 1.25 km` (pure Cross-Track) | `0.000e+00 s` | `0.000e+00 km` | `4.614e-16 km/s` | **PASS (1 clean TCA)** |
| Full-orbit opposing polar pair (~95 min) | 2 encounters (North & South Pole) | $\le 0.01\text{ s}$ | $\le 10^{-4}\text{ km}$ | $\le 10^{-6}\text{ km/s}$ | **PASS (both recovered)** |
| Non-intersecting shells (500 km LEO vs. 20,200 km MEO) | 0 encounters | — | 0 candidates | — | **PASS (0 FP)** |

### Property-Based & Integration Invariants

- **Pair Symmetry (`hypothesis`):** Swapping `(A, B)` to `(B, A)` recovers identical `TCA` and `MISS_DISTANCE_KM` with exact sign inversion on `RELATIVE_POSITION_TEME_KM` and `RELATIVE_VELOCITY_TEME_KMS`.
- **Coarse-Step Invariance (`hypothesis` + real SGP4):** Screening across `dt = 15 s, 30 s, 60 s` recovers the exact same set of encounters with consistent `TCA` and `MISS_DISTANCE_KM`.
- **Brute-Force Cross-Check (`test_integration_m3.py`):** On the 30-satellite, 4-shell LEO snapshot (`6 h`, `threshold = 5 km`), Stage 0 Hoots shell pruning (`77.9%` of 435 pairs eliminated) + Stage 1 `cKDTree` matches naive all-pairs screening with **0 missed candidates** (`16/16`).
- **Bit-for-Bit Reproducibility:** Back-to-back `orbitguard screen` runs on the same snapshot and config emit identical `TCA`, `MISS_DISTANCE_KM`, `RELATIVE_SPEED_KMS`, `INPUT_CATALOG_SHA256`, and `CONFIG_SHA256`.

---

## 5. Tier 3 — SOCRATES Plus Reconciliation Harness (Synthetic Schema-Matched Fixture)

> **Fixture honesty note:** `tests/fixtures/socrates_30sat_fixture.csv` and `tests/fixtures/omm_30sat_snapshot/` are **synthetic**, schema-matched 30-satellite fixtures (`LEO550-CROSS-A/B`, `LEO420-CROSS-A/B`, placeholder `MAX_PROB`) created to verify the `validate-socrates` CSV parser, epoch-mismatch classifier, and recall/residual gates deterministically offline. They are **not** a live CelesTrak SOCRATES Plus production export; archiving simultaneous real CelesTrak GP + SOCRATES Plus snapshots is part of the open 5-pillar benchmark roadmap.

**Test module:** [`tests/validation/test_socrates.py`](../tests/validation/test_socrates.py)  
**Fixtures:**
- Synthetic catalog snapshot: [`tests/fixtures/omm_30sat_snapshot/`](../tests/fixtures/omm_30sat_snapshot/) (`SHA-256: bbf651f52944e3f94486e7fd96eb13eeba06ca7eb77d06a48bd2e6313f2cb29a`, 30 synthetic LEO objects across 4 altitude shells, 1 stale element `> 7 d`)
- Synthetic SOCRATES-format CSV: [`tests/fixtures/socrates_30sat_fixture.csv`](../tests/fixtures/socrates_30sat_fixture.csv) (18 rows: 16 epoch-matched in-catalog, 1 epoch-mismatched in-catalog, 1 out-of-catalog)

### Measured Reconciliation Output

```text
ORBITGUARD SOCRATES Plus Reconciliation — Tier-3 Status: PASS
Events:       18 total, 17 in-catalog (16 epoch-matched, 1 epoch-mismatched)
Recall:       100.00% (16/16 epoch-matched; target >= 95%)
|dTCA|:       max=0.0059 s, median=0.0048 s (target <= 1 s)
|dMiss|:      max=0.00049 km, median=0.00037 km (target <= 0.1 km)
|dVrel|:      max=0.000492 km/s, median=0.000248 km/s (target <= 0.01 km/s)
```

### Handling Epoch-Mismatched GP Elements

CelesTrak updates public GP (OMM) element sets roughly every 2 hours and runs SOCRATES Plus 3×/day. Because SGP4 propagation in LEO drifts ~1–3 km/day primarily in-track, even a few hours of element-epoch difference between a local snapshot and a SOCRATES run can shift TCA and miss distance across the 5 km threshold.

`orbitguard validate-socrates` explicitly inspects the GP `EPOCH` timestamps of both objects when a `--snapshot` is supplied, separating **epoch-matched** pairs (`|Δepoch| <= 60 s`, used for the Tier-3 accuracy gate) from **epoch-mismatched** pairs (flagged separately rather than misclassified as algorithmic false negatives).

---

## 6. Laptop-Scale Performance & Memory Benchmarks (`OG-16`)

**Benchmark harness:** [`scripts/benchmark_scale.py`](../scripts/benchmark_scale.py)  
**Configuration:** `dt = 30.0 s`, `threshold = 5.0 km`, `v_rel_max = 16.0 km/s`, `R_coarse = 260.0 km`, `--isolate` (fresh subprocess per scenario for true OS peak RSS via `resource.getrusage`).

| Scenario | Epochs ($T$) | Hoots Pruned | Encounters Found | Chunking | Wall-Clock Time | Peak RSS | Target | Status |
|---|---:|---:|---:|---|---:|---:|---|---|
| **`N = 200`, 24 h** | 2,881 | 70.7% | 3 | None | **`0.533 s`** | **`114.4 MiB`** | $\le 2.0\text{ s}$, $< 512\text{ MiB}$ | **PASS** |
| **`N = 200`, 7 d** | 20,161 | 70.7% | 39 | None | **`3.799 s`** | **`305.0 MiB`** | $\le 15.0\text{ s}$, $< 512\text{ MiB}$ | **PASS** |
| **`N = 1,000`, 24 h** | 2,881 | 70.8% | 102 | None | **`6.796 s`** | **`300.8 MiB`** | $< 512\text{ MiB}$ | **PASS** |
| **`N = 1,000`, 7 d** | 20,161 | 70.8% | 709 | `24 h` | **`47.265 s`** | **`409.1 MiB`** | $< 512\text{ MiB}$ | **PASS** |

### How I Cut `N = 200 / 7 d` from 239 s to 3.8 s

The first profile of `N = 200 / 7 d` took `239.06 s` because `refine_interval` was calling `scipy.optimize.minimize_scalar` unconditionally. Four fixes got it down to `3.799 s` (**63× faster**) with identical outputs:

1. **Gated `minimize_scalar` fallback:** Only invoke bounded scalar minimization when the `brentq` range-rate sign-change bracket fails or step width exceeds `300 s`.
2. **Monotonic-interval prefiltering & threshold early-exit:** Skip strictly receding/approaching brackets and defer `compute_ric` until a refined candidate passes `miss_distance_km <= threshold_km`.
3. **Cached split-JD base epoch:** Precompute `(jd0, fr0)` once per `SGP4Propagator` instance in `propagate_pair`.
4. **Overlapping time-window chunking (`chunk_hours`):** Propagates and screens one chunk at a time with explicit `del grid, r_grid, v_grid` between chunks (verified bit-for-bit identical to unchunked screening in `tests/unit/test_screening_catalog.py`), capping `N = 1,000 / 7 d` at `409.1 MiB` peak RSS (`< 512 MiB`).

---

## 7. High-Accuracy Ephemeris Validation (CCSDS OEM/OCM, `OG-24`–`OG-25`)

**Test modules:**
- [`tests/unit/test_ephemeris.py`](../tests/unit/test_ephemeris.py) — CCSDS OEM/OCM parser, `EphemerisPropagator` Hermite/Lagrange accuracy, `EME2000 → TEME` rotation, and mixed OEM+SGP4 screening
- [`tests/validation/test_ephemeris_validation.py`](../tests/validation/test_ephemeris_validation.py) — frozen operator-format fixtures (`NASA-JSC` ISS OEM, `SPACEX` Starlink OEM, `NOAA-TRACSS` OCM) and CLI `--ephemeris` verification

### SGP4 (GP / OMM) vs. Operator Ephemeris (CCSDS OEM / OCM)

| Property | Public GP (OMM + SGP4) | Operator Ephemeris (CCSDS OEM / OCM) |
|---|---|---|
| **Typical LEO Position Error** | ~1–3 km/day (mostly in-track; graded via `FRESH`/`MODERATE`/`AGING`/`STALE` & empirical drift band) | Tens of meters (Special Perturbations + GPS + planned maneuvers) |
| **Interpolation Error (60 s table)** | N/A (analytical model) | **`<= 1e-5 km`** (Hermite / Lagrange degree 7; verified offline on off-grid 7 s queries) |
| **Maneuver Awareness** | Post-hoc snapshot-to-snapshot jump detection (`--previous-snapshot`, $\|\Delta a\| / \|\Delta n\|$) | Planned burns baked directly into the ephemeris table |
| **Covariance Blocks** | Not included in public GP | Parsed & symmetry-validated 6×6 `CovarianceMatrix` blocks (`COVARIANCE_START` / `COV_START`) |
| **Screening Pipeline** | `SGP4Propagator` | `EphemerisPropagator` or `CompositePropagator` (OEM/OCM primary + SGP4 background) with **zero changes to `screening.py`** |

### Frozen Operator Ephemeris Fixture Results (`tests/fixtures/operator_ephemerides/`)

- **Directory contents:** `nasa_iss_sample.oem` (OEM 2.0, `EME2000`), `spacex_starlink_sample.oem` (OEM 2.0, `TEME`), and `noaa_tracss_sample.ocm` (OCM 3.0, `EPOCH_TZERO` relative timestamps, `TEME`), each with a validated 6×6 covariance block.
- **Pure ephemeris screening (`--ephemeris`):** Across coarse steps `dt = 15 s, 30 s, 60 s`, Stage 0 Hoots prunes the 2 ISS vs. 550 km shell pairs and Stage 2 `brentq` recovers the exact `STARLINK-30124` vs. `TRACSS-DEMO-1` close approach (`TCA = T0 + 900.0 s` within `<= 1e-3 s`, `d_min = 0.85 km` within `<= 1e-4 km`) with identical SHA-256 provenance.
- **Mixed ephemeris + SGP4 screening (`--ephemeris ... --snapshot ...`):** Combines `EphemerisPropagator` and `SGP4Propagator` via `CompositePropagator` (`PROPAGATOR = COMPOSITE_EPHEMERIS_SGP4`) with a composite SHA-256 provenance hash covering both inputs.

---

## 8. Tier 4 — 2D Collision Probability ($P_c$) Validation (`OG-26`–`OG-27`)

**Module:** [`src/orbitguard/risk.py`](../src/orbitguard/risk.py) (strictly isolated pure `numpy`/`scipy`, zero HTTP/UI/CLI/`sgp4` imports)  
**Test modules:**
- [`tests/unit/test_risk.py`](../tests/unit/test_risk.py) — B-plane orthonormality, closed-form isotropic $P_c$, 400k-sample Monte Carlo rotated-covariance cross-check, 200:1 aspect ratio, 8-sigma tail stability, and Alfano $P_{c,\max}$ upper bound
- [`tests/validation/test_cara_pc.py`](../tests/validation/test_cara_pc.py) — 8 NASA CARA / Alfano-style 2D $P_c$ benchmark regimes cross-checked against independent 2D polar `dblquad` integration plus 3D frame-rotation invariance

### Benchmark Regimes Verified

| Case | Regime | Aspect Ratio ($\sigma_x / \sigma_y$) | HBR | Target vs. Independent 2D Polar `dblquad` | Alfano $P_{c,\max}$ Bound | Status |
|---|---|---:|---:|---|---|---|
| `cara_01` | Nominal LEO moderate aspect | `5:1` | `20 m` | Relative error $\le 10^{-6}$ | $P_c \le P_{c,\max}$ | **PASS** |
| `cara_02` | High aspect ratio in-track | `50:1` | `15 m` | Relative error $\le 10^{-6}$ | $P_c \le P_{c,\max}$ | **PASS** |
| `cara_03` | Extreme LEO along-track ellipse | `200:1` | `10 m` | Relative error $\le 10^{-6}$ | $P_c \le P_{c,\max}$ | **PASS** |
| `cara_04` | Head-on zero miss, anisotropic | `10:1` | `25 m` | Relative error $\le 10^{-6}$ | $P_c \le P_{c,\max}$ | **PASS** |
| `cara_05` | Grazing HBR boundary ($d = R$) | `5:1` | `20 m` | Relative error $\le 10^{-6}$ | $P_c \le P_{c,\max}$ | **PASS** |
| `cara_06` | Large HBR (ISS-scale `60 m`) | `10:1` | `60 m` | Relative error $\le 10^{-6}$ | $P_c \le P_{c,\max}$ | **PASS** |
| `cara_07` | Deep tail ($P_c \sim 10^{-9}$) | `14:1` | `10 m` | Relative error $\le 10^{-6}$ | $P_c \le P_{c,\max}$ | **PASS** |
| `cara_08` | GEO large-covariance dilution | `5:1` | `25 m` | Relative error $\le 10^{-6}$ | $P_c \le P_{c,\max}$ | **PASS** |
| 3D Rotation | Arbitrary $SO(3)$ frame rotation | `20:1` | `20 m` | Relative invariance $\le 10^{-11}$ | — | **PASS** |

Every candidate includes `HBR_KM` (default `20 m`), `PC_MAX`, optional `COLLISION_PROBABILITY`, and `COVARIANCE_SOURCE` in JSON, CSV, HTML, and the web inspector.

---

## 9. Reproducing All Results Offline

```bash
# 1. Full offline test suite (unit + Tier-1/2/3/4 + ephemeris validation tests)
uv run pytest --disable-socket -v

# 2. Individual validation tiers
uv run pytest --disable-socket tests/validation/test_vallado.py -v
uv run pytest --disable-socket tests/validation/test_synthetic_tier2.py tests/validation/test_property_invariants.py -v
uv run pytest --disable-socket tests/validation/test_socrates.py -v
uv run pytest --disable-socket tests/validation/test_ephemeris_validation.py -v
uv run pytest --disable-socket tests/validation/test_cara_pc.py -v

# 3. Tier-3 SOCRATES reconciliation CLI
uv run orbitguard validate-socrates \
  --socrates tests/fixtures/socrates_30sat_fixture.csv \
  --snapshot tests/fixtures/omm_30sat_snapshot

# 4. Operator ephemeris CLI screening (standalone or mixed with SGP4 background)
uv run orbitguard screen \
  --ephemeris tests/fixtures/operator_ephemerides \
  --start 2026-12-10T12:00:00Z \
  --hours 0.5 \
  --step 30 \
  --threshold 5.0 \
  --out-json out/ephemeris_report.json

# 5. Isolated laptop-scale benchmarks
uv run python scripts/benchmark_scale.py --scenario 200:24 --scenario 200:168 --scenario 1000:24 --isolate
uv run python scripts/benchmark_scale.py --scenario 1000:168 --chunk-hours 24 --isolate
```
