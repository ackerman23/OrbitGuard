# Iterations 3 & 4 + Release — Milestones M3, M4 & M5

**Scope:** Multi-satellite screening & CLI (`M3`), laptop-scale performance, interactive Plotly HTML UI & SOCRATES validation (`M4`), and `v1.0.0` release (`M5`).  
**Baseline:** Builds on the working 2-satellite synthetic prototype (`M1`) and Vallado-verified SGP4 + CelesTrak pipeline (`M2`).  
**Style Note:** Targets and checkpoints below are practical guides, not rigid contracts—adjust CLI ergonomics, output layouts, and helper structure as real data reveals what works best.

---

## Iteration 3 — Milestone M3: Multi-Satellite Screening & CLI (~8–14 hrs)

### Objective
Scale from 2 satellites to a real 25–50 object catalog with fast, non-skipping spatial screening, a clean CLI (`fetch`, `screen`), and reproducible CDM-inspired JSON/CSV outputs.

### Components to Build
- **`screening.py` (Full 3-Stage Pipeline):**
  - **Stage 0 — Hoots Apogee/Perigee Shell Filter:** Compute $r_p, r_a$ from each OMM's mean motion and eccentricity; skip pairs whose radial bands cannot come within $D_{\text{thresh}} + 50\text{ km}$.
  - **Stage 1 — Per-Epoch `cKDTree` Coarse Screening:** Propagate all $N$ satellites onto the coarse grid (`coarse_step_s = 30.0` s default) and query `cKDTree(R[:, k, :]).query_pairs(r=R_coarse)` per epoch with:
    $$R_{\text{coarse}} = D_{\text{thresh}} + v_{\text{rel,max}}\frac{\Delta t}{2} + \delta_{\text{curv}}$$
    ($260\text{ km}$ at $\Delta t = 30\text{ s}$ or $500\text{ km}$ at $\Delta t = 60\text{ s}$ for LEO $v_{\text{rel,max}} = 16\text{ km/s}$, `curv_margin_km = 15.0`; use $22\text{ km/s}$ if eccentric/GTO objects are included).
  - **Stage 2 — Refinement & Multi-Encounter Deduplication:** Feed candidate intervals into the `M1` `brentq` / `minimize_scalar` refiner, check window boundaries, deduplicate grid-boundary duplicates within `1e-2` s (while keeping distinct repeat encounters on later orbits), and track run stats (objects, pairs filtered, candidates, propagation calls, wall-clock time, peak RSS).
- **`reporting.py` (Structured Exports):**
  - Export detected candidates to JSON and flat CSV using CCSDS 508.0-B-1–inspired field names with explicit `_KM` / `_KMS` suffixes (`MISS_DISTANCE_KM`, `RELATIVE_SPEED_KMS`, `RELATIVE_POSITION_RIC_KM`), `OPERATIONAL_STATUS: "NON_OPERATIONAL_SCREENING_CANDIDATE"`, `STALE_WARNING`, and provenance hashes (`INPUT_CATALOG_SHA256`, `CONFIG_SHA256`), plus a concise run summary.
- **`cli.py` (`typer`):**
  - `orbitguard fetch`: download CelesTrak OMM JSON/CSV (respecting 2h SQLite cache and fast-abort on HTTP 403/429) and write an immutable SHA-256 snapshot.
  - `orbitguard screen`: run screening against a local `--snapshot` (or cached group) with configurable window, `coarse_step_s`, `threshold_km`, and output path.

### Tests & Debugging Focus
- **Offline Integration Test (`pytest --disable-socket`):** Run `orbitguard screen` end-to-end on a frozen 25–50 satellite snapshot and verify JSON/CSV schema validity and run-summary counts.
- **Brute-Force Cross-Check:** On a small 25-object / 6-hour slice, compare Hoots + `cKDTree` results against naive all-pairs screening to confirm 0 missed candidates.
- **Property Tests (`hypothesis`):**
  - *Pair symmetry:* swapping `(A, B)` to `(B, A)` yields identical TCA and miss distance (with negated TEME relative vectors).
  - *Coarse-step invariance:* screening the same snapshot at $\Delta t = 15\text{ s}, 30\text{ s}, 60\text{ s}$ finds the same set of encounters.
- **Reproducibility Test:** Two back-to-back CLI runs on the same snapshot + config produce identical `TCA`, `MISS_DISTANCE_KM`, and `RELATIVE_SPEED_KMS`.
- **Debugging Tips:**
  - *Missed encounter?* Log which stage dropped the pair (Stage 0 shell filter, Stage 1 `cKDTree` radius, or Stage 2 bracket sign-change). Check whether the object is eccentric (needs $v_{\text{rel,max}} = 22\text{ km/s}$) or hit an SGP4 `e != 0` mask.
  - *Duplicate TCAs?* Inspect encounters landing right on a grid boundary $t_k$ where both $[t_{k-1}, t_k]$ and $[t_k, t_{k+1}]$ converge to $t_k$; confirm `1e-2` s dedup merges them without collapsing separate orbits (~90 min apart in LEO).

### Adaptable Checkpoints & What Might Change
- **Checkpoint:** `orbitguard screen` runs offline on 25–50 real satellites, exports valid JSON/CSV, matches brute-force screening, and passes `hypothesis` symmetry + step-invariance tests.
- **Keep flexible:** Exact CLI flag names, config file format (TOML vs. YAML vs. env-only via `pydantic-settings`), CSV column ordering, and terminal summary formatting can evolve naturally as you use the CLI.

---

## Iteration 4 — Milestone M4: Scale, Interactive UI & SOCRATES Benchmark (~8–16 hrs)

### Objective
Verify laptop-scale performance on 200–1,000+ LEO objects, build the interactive Plotly HTML encounter UI, and benchmark OrbitGuard end-to-end against CelesTrak SOCRATES Plus.

### Components to Build
- **Interactive UI / Visualization (`plotting.py` + `orbitguard plot`):**
  - Generate standalone, interactive **Plotly HTML** encounter reports that open directly in any browser with zero web server required:
    1. **Miss-distance profile $d(t)$ vs. time** around TCA (e.g., $\pm 5\text{ min}$), marking exact TCA, `MISS_DISTANCE_KM`, and the `threshold_km` reference line.
    2. **3D encounter geometry** showing both trajectories in TEME (or primary-centered RIC) around TCA, with hover tooltips for time, separation, and relative speed.
    3. **Readable summary header/table** displaying object IDs/names, element ages (`STALE_WARNING`), RIC breakdown, `INPUT_CATALOG_SHA256`, and the non-operational disclaimer.
  - *Why no web server in v1.0:* FastAPI, React, or Streamlit add deployment and state overhead without improving astrodynamics correctness. Self-contained HTML files are portable, archivable alongside CSV/JSON outputs, and easy to attach to GitHub releases or portfolios.
- **SOCRATES Benchmark (`reporting.py` + `orbitguard validate-socrates`):**
  - Parse a local CelesTrak SOCRATES Plus CSV report and match events against OrbitGuard's screening output on an epoch-matched GP snapshot (by NORAD ID pair + TCA proximity).
  - Report recall (%) and summary statistics ($|\Delta\text{TCA}|$, $|\Delta d_{\min}|$, $|\Delta v_{\text{rel}}|$), flagging pairs where GP epochs differ between the snapshot and SOCRATES run.
- **Performance & Memory Profiling:**
  - Benchmark $N = 200$ LEO objects over 7 days ($\Delta t = 30\text{ s}$, $T = 20{,}161$ epochs) using `cProfile` and `tracemalloc`.
  - Target: **$\le 15\text{ s}$** wall-clock (24 h in **$\le 2\text{ s}$**) and **$< 512\text{ MB}$** peak RSS on a laptop CPU.
  - Stress-test at $N = 1{,}000+$ LEO objects; if memory approaches budget at high $N$, add simple **1-day time chunking** (propagate and `cKDTree`-screen one 24-hour slice at a time with a 1-step overlap at day boundaries).

### Tests & Debugging Focus
- **Tier-3 Validation Test (`tests/validation/test_socrates.py`):** Run offline against the frozen SOCRATES CSV + matched GP snapshot; target **$\ge 95\%$ recall** on epoch-matched pairs with $|\Delta\text{TCA}| \le 1.0\text{ s}$, $|\Delta d_{\min}| \le 0.1\text{ km}$, and $|\Delta v_{\text{rel}}| \le 0.01\text{ km/s}$.
- **Plotting Smoke Test:** Confirm `orbitguard plot` generates non-empty, valid HTML for a detected candidate without opening a browser or requiring network access.
- **Debugging Tips:**
  - *SOCRATES recall below 95%?* Almost always caused by **epoch mismatch** (CelesTrak updates GP elements every 2 h and runs SOCRATES 3×/day; even a few hours' difference causes ~1–3 km/day in-track drift). Always compare epoch-matched pairs first and inspect unmatched pairs' `EPOCH` timestamps before suspecting a screening bug.
  - *Memory spike during benchmarks?* Check with `tracemalloc` that no helper accidentally broadcasts `(N, N, T, 3)` (19.35 GB at $N=200, T=20{,}161$) or retains full propagation arrays across chunks.

### Adaptable Checkpoints & What Might Change
- **Checkpoint:** 200-object 7-day benchmark meets $\le 15\text{ s}$ / $< 512\text{ MB}$, `orbitguard plot` produces clean interactive HTML reports, and `orbitguard validate-socrates` hits Tier-3 targets on epoch-matched pairs.
- **Keep flexible:** Plot color themes/layout, whether `plot` outputs one combined HTML per run or one file per candidate, 1-day chunking implementation (only add if $N \ge 1{,}000$ needs it), and optional SOCRATES error-histogram plots.

---

## Milestone M5 — `v1.0.0` Release (~2–4 hrs)

### Objective
Turn the verified codebase into a clean, reproducible, well-documented `v1.0.0` public release.

### Tasks
1. **Finalize `README.md`:** Honest non-operational positioning, quickstart install, 2 reproducible offline CLI examples (`fetch` → `screen` → `plot`, and `validate-socrates`), and embedded screenshots of the Plotly HTML encounter report.
2. **Write `docs/validation_report.md`:** Record actual numbers from your machine—Tier-1 Vallado max pos/vel error, Tier-2 synthetic + `hypothesis` summary, Tier-3 SOCRATES recall/deltas (with residual epoch differences explained), and $N=200$ / $N=1{,}000$ runtime + peak RSS table.
3. **Final Verification Pass:** Confirm `ruff check`, `ruff format --check`, `mypy src/`, `pytest --disable-socket`, and fresh-venv `pip install .` all pass cleanly, and GitHub Actions CI is green.
4. **Tag & Release:** Create annotated git tag `v1.0.0` (triggering the release workflow to build sdist/wheel artifacts) and publish concise release notes linking the validation report.

### Checkpoint
All 7 items in [`description.md`](../../description.md) Section 11 (v1.0 Definition of Done) are verified with recorded outputs, and a fresh checkout installs and runs the CLI cleanly.

---

## Post-v1.0 Milestone M6 — `v1.1` Live 3D Globe Web UI & Scheduled Refresh (~10–16 hrs)

### Objective
Build a live, interactive 3D orbital globe webpage hosted for free on **GitHub Pages** on top of the already-validated `v1.0` engine—with zero backend server, zero database, and automatic catalog updates as new satellites launch.

### Architecture & Key Components
- **Scheduled Static Data Refresh (`.github/workflows/refresh-catalog.yml`):**
  - Runs on a 6-hour cron schedule (plus `workflow_dispatch`): executes `orbitguard fetch` + `orbitguard screen` and writes static `catalog.json` (active OMM records) + `conjunctions.json` (verified candidates + metadata + SHA-256) into the GitHub Pages build.
  - Automatically picks up newly launched satellites from CelesTrak's `active` / `last-30-days` feeds while making only 1 CelesTrak request per 6 hours regardless of website traffic.
- **3D Orbital Globe (`web/` — CesiumJS or Three.js + `satellite.js`):**
  - Propagates the loaded `catalog.json` client-side at 60 FPS using `satellite.js` (JavaScript SGP4) to render live moving satellites and orbital tracks around a 3D Earth.
  - Zero changes to `src/orbitguard/`; `web/` is strictly a static consumer of `v1.0`'s JSON outputs.
- **Interactive Conjunction Inspector & Catalog UI:**
  - Searchable/filterable satellite catalog (by name, NORAD ID, altitude regime, or stale status).
  - Conjunction list sorted by miss distance; clicking any event flies the 3D camera to the two objects, highlights their orbits, and opens a math panel showing exact Python-verified **TCA, miss distance, relative speed, RIC breakdown, and $d(t)$ curve** (with a clear non-operational banner).

### Adaptable Checkpoints & What Might Change
- **Checkpoint:** Live GitHub Pages site renders the satellite catalog smoothly in 3D, auto-refreshes via GitHub Actions, and displays verified ORBITGUARD conjunction geometry & RIC math on click.
- **Keep flexible:** Choice between CesiumJS (built-in globe/sun/time slider) vs. Three.js (lighter bundle, custom aesthetics), frontend bundler (Vite + vanilla TS or React), and how many satellites are rendered simultaneously vs. filtered by shell.
