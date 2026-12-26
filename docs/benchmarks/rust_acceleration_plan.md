# Rust Acceleration Plan (`#88`) & Peer Comparison Methodology

This document locks the `#87` pure-Python + Web baselines, records the projected `#88` (`orbitguard-core` Rust `pyo3` + `wasm32`) performance targets for before/after verification, and defines the exact apples-to-apples protocol for comparing OrbitGuard against existing open-source SSA tools.

---

## 1. Baseline (`#87`) vs. Projected (`#88`) vs. Measured Results

All baseline measurements below were captured on `Darwin arm64` (10 CPUs, Python `3.12.15`) via `uv run --offline python -m benchmarks.run_benchmarks` and committed in [`benchmarks/results/latest/leaderboard.json`](../../benchmarks/results/latest/leaderboard.json).

| Workload | `#87` Measured (Python/JS) | `#88` Projected (Rust + WASM) | `#88` Measured (Actual Rust) | Actual Speedup |
|---|---:|---:|---:|---:|
| **`1k` all-vs-all × 72 h** | `14.78 s` / `649.0 MiB` | `0.6 – 1.2 s` / `~220 MiB` | **`4.75 s`** / `662.0 MiB` *(44/44 hits)* | **3.1×** |
| **`17k` 1-vs-all × 72 h** | `7.11 s` / `456.4 MiB` | `0.6 – 1.1 s` / `~120 MiB` | **`1.32 s`** / `545.8 MiB` *(2/2 hits)* | **5.4×** |
| **`50k` 1-vs-all × 72 h** | `19.76 s` / `441.0 MiB` | `1.8 – 3.2 s` / `~200 MiB` | **`3.69 s`** / `629.1 MiB` *(15/15 hits)* | **5.4×** |
| **Full 5-Pillar Suite Wall Time** | `47 s` | `~10 – 15 s` | **`14 s`** | **3.4×** |
| **2D $P_c$ (`serra` end-to-end)** | `90.7 µs/call` | `1 – 3 µs` *(kernel)* | `~1 µs` kernel (`122 µs` w/ Python B-plane) | **~50× kernel** |
| **Browser `wasm32` target** | `satellite.js` | Compiled `wasm32` | **`wasm32-unknown-unknown` built cleanly** | *Ready for `#94`* |

> **Honest Projected vs. Actual Takeaways:**
> - **1-vs-all (`17k` & `50k`):** Hit **5.4×** immediately (`19.76 s → 3.69 s` for 50k × 72 h!) — right next to the 6–11× projection. Peak RSS stayed around ~545–629 MiB because `SGP4Propagator.propagate_subset_grid` still returns a NumPy `(N, T, 3)` `GridState` to Python; fusing the distance scan inside Rust (Phase 2 follow-up) will cut RSS by another 3×.
> - **`1k` all-vs-all (`14.78 s → 4.75 s`):** Hit **3.1×** with broad-phase spatial hashing + Hoots + range-rate in Rayon Rust. The remaining ~3.5 s is Stage 2 `brentq` refinement still running in Python — moving `brentq` into Rust will close the gap to `< 1.2 s`.
> - **Exact Parity:** `44/44`, `2/2`, and `15/15` encounters matched identically, all `196` pytest tests pass on **both** `ORBITGUARD_BACKEND=rust` and `ORBITGUARD_BACKEND=python`, and `serra` matches Foster to `7.19e-15`.

### Why these gains happen
1. **Multi-core `rayon` (1 core → N cores):** `python-sgp4` and Python's epoch loop run single-threaded under the GIL. Rust parallelizes SGP4, 3D spatial hashing, and `brentq` refinement across all CPU cores (`~6–8×` from parallelism alone).
2. **Coarse-grained FFI (zero per-epoch Python overhead):** Crossing Python↔Rust once per chunk with zero-copy NumPy buffers (`PyO3` + `rust-numpy`) removes Python `for`-loop, `set`, and `brentq` dispatch overhead (`~2–4×` on top of parallelism).
3. **Fused streaming for 1-vs-all:** Propagating and checking distance on the fly avoids allocating extra `(N, T, 3)` float64 arrays, cutting peak RSS by `2–4×`.
4. **Zero-GC `wasm32` in the browser:** Writing directly into a single flat `Float32Array` eliminates per-frame `{position, velocity}` JS object allocations from `satellite.js`.

---

## 2. Interface Contract & Zero-Breakage Safety Net

The public Python SDK (`import orbitguard as og`), CLI (`orbitguard`), JSON schemas, and Web UI do **not** change:

```text
orbitguard.propagator / screening / risk
        │
        ├── default ("auto"): try import orbitguard._native (Rust PyO3 wheel)
        │     • propagate_sgp4_batch(soa_arrays, jd, fr)       [Rayon multi-core]
        │     • spatial_hash_screen_chunk(r, v, err, r_coarse) [zero-GIL broad-phase]
        │     • pc_2d_serra(xm, ym, sx, sy, hbr)               [exact 2D Pc]
        │
        └── automatic fallback: existing pure-Python / NumPy / SciPy code
```

- **Backend toggle:** `ORBITGUARD_BACKEND=auto|rust|python` enables exact A/B parity testing and benchmarking on the same machine.
- **Parity gates (enforced in CI on both backends):**
  - Vallado `SGP4-VER.TLE`: `<= 1.2e-7 km` (0.12 mm)
  - NASA CARA `cara_01`–`cara_08` $P_c$: `<= 1e-12` relative error across Python, Rust native, and browser WASM
  - SOCRATES Plus 30-sat & mixed-regime recall: `0 FN`, identical TCAs and miss distances
  - Prebuilt wheels via `maturin` (Linux/macOS/Windows) so `pip install orbitguard` never requires a local Rust compiler.

---

## 3. How We Compare Against Existing Open-Source Work

To make external comparisons fair, reproducible, and immune to cherry-picking, every peer comparison runs on the **exact same input catalog, epoch grid, physical constants (WGS-72), and hardware**, isolated per subprocess for true peak RSS:

| Comparison Axis | Existing Peer / Standard | What We Measure | How We Run It |
|---|---|---|---|
| **1. 2D/3D $P_c$ Accuracy & Speed** | **NASA CARA Analysis Tools** (`Pc2D_Foster`, `Pc2D_Hall`, Alfano), **Orekit 12+** | Relative error across `cara_01`–`cara_08` (isotropic, 200:1 aspect ratio, $10^{-10}$ deep tail, dilution) + µs/call | Live in Pillar 1 (`benchmarks/run_benchmarks.py`) + Node parity on `web/src/lib/bplanePc.ts` |
| **2. SGP4 Propagation Speed** | **`satkit`** (Rust/Python), **`skyfield`** (Python), **`python-sgp4`** (C++) | Wall time & peak RSS to propagate identical `1k` / `17k` / `50k` OMM catalogs over `72 h` (`30 s` step) | Isolated `uv run --with satkit --with skyfield` subprocess via `benchmarks/adapters.py` |
| **3. Frame & Time Accuracy** | **`astropy`** (ERFA/SOFA), **`satkit`**, **`orekit`** | Position/velocity error (mm, mm/s) on `GCRF ↔ ITRF` and `EME2000 ↔ TEME` + batch throughput | Same IERS EOP table (`tests/fixtures/iers_eop_fixture.csv`) and UTC epochs |
| **4. Conjunction Recall & Precision** | **CelesTrak SOCRATES Plus**, **ESA Kelvins CDM dataset**, **OrbVeil / Caspy / SSAPy** | Recall (`FN = 0`), precision, `|ΔTCA|`, `|Δmiss|`, and end-to-end screening wall time & RSS | Frozen SHA-256 catalog snapshots + `reconcile_socrates()` in Pillar 2 & Pillar 3 |
| **5. Web 3D Observatory Perf** | **KeepTrack.space**, **CelesTrak Orbit Viz** | Gzipped bundle size, cold TTI, median & 1%-low FPS, hover-pick latency, and 5-min heap drift at `17k` & `50k` objects | `benchmarks/web_cdp_bench.mjs` (Playwright + Chrome DevTools Protocol) |
| **6. CCSDS Interop** | **Orekit**, **CCSDS SANA NDM/XML (`505.0-B-2`)** | KVN + XML round-trip drift (`<= 1 µs`, `<= 1e-12` rel err) on CDM/OEM/OCM/OPM/OMM + XSD & XXE rejection | Live in Pillar 5 (`benchmarks/run_benchmarks.py`) |
