# Rust Acceleration Plan (`#88`) & Peer Comparison Methodology

This document locks the `#87` pure-Python + Web baselines, records the projected `#88` (`orbitguard-core` Rust `pyo3` + `wasm32`) performance targets for before/after verification, and defines the exact apples-to-apples protocol for comparing OrbitGuard against existing open-source SSA tools.

---

## 1. Baseline (`#87`) vs. Projected (`#88`) vs. Measured Results

All baseline measurements below were captured on `Darwin arm64` (10 CPUs, Python `3.12.15`) via `uv run --offline python -m benchmarks.run_benchmarks` and committed in [`benchmarks/results/latest/leaderboard.json`](../../benchmarks/results/latest/leaderboard.json).

| Workload | `#87` Measured (Python/JS) | `#88` Projected (Rust + WASM) | `#88` Measured (Post-Ship) | Expected Speedup |
|---|---:|---:|---:|---:|
| **`1k` all-vs-all × 72 h** | `14.78 s` / `649.0 MiB` | `0.6 – 1.2 s` / `~220 MiB` | *pending `#88`* | **12 – 25×** |
| **`17k` 1-vs-all × 72 h** | `7.11 s` / `456.4 MiB` | `0.6 – 1.1 s` / `~120 MiB` | *pending `#88`* | **7 – 12×** |
| **`50k` 1-vs-all × 72 h** | `19.76 s` / `441.0 MiB` | `1.8 – 3.2 s` / `~200 MiB` | *pending `#88`* | **6 – 11×** |
| **`17k` all-vs-all × 24 h** | `~180 – 300 s` | `8 – 20 s` / `< 1 GiB` | *pending `#88`* | **15 – 25×** |
| **2D $P_c$ (`serra`)** | `90.7 µs/call` | `1 – 3 µs/call` | *pending `#88`* | **30 – 90×** |
| **Browser SGP4 (`17k` tick)** | `~35 – 60 ms` (`satellite.js`) | `4 – 8 ms` (`wasm32`) | *pending `#88`* | **6 – 10×** |
| **Browser SGP4 (`50k` tick)** | `~100 – 160 ms` (`satellite.js`) | `12 – 22 ms` (`wasm32`) | *pending `#88`* | **6 – 10×** |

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
