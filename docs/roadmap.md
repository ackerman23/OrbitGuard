# Roadmap

What's shipped and what I'm building next.

---

## Shipped

- **`v1.0.0` Core Python Engine (`M0`–`M5`):** Three-stage SGP4 conjunction screening (Hoots shell filter, non-skipping `cKDTree` radius, `brentq` range-rate root-finding), primary-frame RIC breakdown, SHA-256 provenance, standalone Plotly HTML reports, CLI, and 3-tier offline validation (Vallado, synthetic/Hypothesis, CelesTrak SOCRATES Plus).
- **`v1.1` Live 3D Web Observatory (`M6`, `#49`–`#50`):** Static Vite + React + Three.js + `satellite.js` globe on [GitHub Pages](https://ackerman23.github.io/OrbitGuard/) with Web Worker SGP4 propagation, `?pass=`/`?sat=` deep links, `ECEF`/`ECI` toggle, follow-craft camera, nadir projection, JSON/PNG encounter export, and local browser **Screen TLE**.
- **`v1.5` High-Accuracy Ephemerides & Maneuver Awareness (`M7`, `#41`–`#43`):** GP freshness grading (`FRESH`/`MODERATE`/`AGING`/`STALE`), empirical in-track drift bands, snapshot-to-snapshot maneuver-jump detection (`--previous-snapshot`), CCSDS OEM/OCM parser, `EphemerisPropagator`, `CompositePropagator`, and CLI `--ephemeris` mode.
- **`v2.0` Collision Probability Engine (`M8`, `#44`–`#45`):** Isolated pure-Python 2D B-plane collision probability ($P_c$) and Alfano $P_{c,\max}$ in `risk.py`, validated offline against NASA CARA / Alfano benchmark regimes and surfaced in JSON/CSV/HTML reports and the web inspector.
- **`v2.1` 3D Observatory Visuals & 10k+ Active Scale (`M9`, `#54`–`#56`):** NASA Black Marble night city lights blended across the solar terminator, 1-orbit ECEF ground track & horizon visibility footprint, interactive 3D RIC B-plane & $3\sigma$ uncertainty ellipsoid, browser CCSDS OEM vs. GP divergence overlay, 1-to-many `primary_indices` screening, 17,000+ active regime-sharded columnar catalog with density slider & constellation filters, WebP textures, baked Milky Way skydome, Cloudflare Pages `_headers`, and **2-hour live refresh**.
- **PyPI Packaging (`M10`, `#57`):** Pure-Python wheel/sdist metadata (`py.typed`, sdist excludes) and automated OIDC Trusted Publishing workflow for `pip install orbitguard`.
- **`v2.2` Ground Visibility, Satellite Dossier & Sky Analytics (`M11`, `#66`–`#68`):** City & ground-station pass predictor (AOS/MAX/LOS, azimuth, naked-eye visibility, Doppler shift, CSV/iCal export), on-demand Satellite Dossier (CelesTrak SATCAT + mission metadata + CelesTrak/N2YO/Wikipedia links), altitude congestion histogram, recent launches, and re-entry watchlist.
- **`v2.3` Professional Conjunction Ops & Fleet Tools (`M12`, `#69`–`#71`):** Client-side CCSDS CDM (`508.0-B-1`) inspector with B-plane $P_c$ sensitivity curves, impulsive Clohessy-Wiltshire $\Delta v$ trade study, and 1-to-many custom fleet screening (CLI `--primary-ids`/`--watchlist` + browser `My Fleet`).
- **`v1.1.0` Tier-0 Physics, Parity & Trust Hardening:** Unbounded closed-form Alfano $P_{c,\max}$, corrected per-epoch `EME2000 -> TEME` (`+EqE`) rotation, wired OEM/OCM covariance $P_c$ in `screening.py`, Newton divided-difference Hermite & barycentric Lagrange interpolation, multi-segment OCM `COV` attachment, `MEAN_ELEMENT_THEORY == "SGP4"` validation, strict watchlist validation, shared principal-axis `erfc` + Gauss-Legendre browser $P_c$, zero-teardown WebGL shard merging, and root `LICENSE`/`SECURITY.md`/`CONTRIBUTING.md`/`CHANGELOG.md`.
- **`#86` (`OG-46`) CI/Security Hardening, Schema Sync & Expanded Provenance (`M13` Step 01/16):** Committed `schemas/orbitguard_report_v1.schema.json` with drift and Python-to-TS contract tests, expanded `config_sha256()` and `RunSummary` runtime provenance, added file-size/row safety caps across Python and browser parsers, added `npm --prefix web test` (CARA Python-to-TS $P_c$ parity), pinned all GitHub Actions to commit SHAs, and expanded CI to Python 3.11–3.13 + web tests/audit.
- **`#80` (`OG-40`) Full 2D $P_c$ Suite, Covariance Frame Rotation & Casali Cross-Correlation (`M13` Step 02/16):** Added Chan (2008), Elrod (2019), Hall (`Pc2D_Hall`), and Serra et al. (2016) 2D $P_c$ methods in `risk.py` (all exact methods matching within $< 10^{-11}$ on NASA CARA `cara_01`–`cara_08`), Higham nearest-PSD repair, full `COV_REF_FRAME` rotation (`RTN`/`UVW`/`TNW`/`EME2000`/`ITRF`), Casali (2018) scalar $\rho$ & DCP cross-correlation, dilution sensitivity curves, and explicit missing-covariance policy.
- **`#81` (`OG-41`) IAU-2000A/2006 CIO Frame & Time Stack (`M13` Step 03/16):** Added isolated `src/orbitguard/frames.py` wrapping `pyerfa` (SOFA/ERFA) for `UTC`/`TAI`/`TT`/`TDB`/`GPS`/`UT1` time scales, `GCRF`/`EME2000`/`MOD`/`TOD`/`TEME`/`ITRF` + `RTN`/`UVW`/`NTW`/`TNW`/`VNC` frames (with exact $\boldsymbol{\omega}_E \times \mathbf{r}$ Coriolis velocity term), offline-safe IERS Bulletin A/B `EOPTable` + cached `fetch_iers_eop()`, and sub-meter 7-day LEO validation tests.
- **`#82` (`OG-42`) Full CCSDS CDM & ODM KVN+XML Read/Write + SANA Validation (`M13` Step 04/16):** Added isolated `src/orbitguard/ccsds.py` with KVN + SANA NDM/XML (`505.0-B-2`) read/write for CDM (`508.0-B-1`), OEM, OCM, OPM, and OMM (`502.0-B-3`), `candidate_to_cdm()`, position-only OEM + `LINEAR` interpolation, OCM `PHYS`/`MAN` block support, XXE protection, and sub-microsecond / $10^{-12}$ round-trip tests.
- **`#83` (`OG-43`) Hoots 3-Filter, Anisotropic RIC/Mahalanobis Volumes & 17k→50k Scale (`M13` Step 05/16):** Added full Hoots (1984) 3-filter pre-screening (apsis + J2-safe geometric line-of-nodes + time-window overlap), anisotropic RIC keep-out box / ellipsoid and Mahalanobis $k\sigma$ screening volumes, `RELATIVE_VELOCITY_RIC_KMS`, 3D spatial-hash broad-phase, Hoots subset propagation + vectorized primary chunking (`17k × 72 h` in `3.4 s` / `473 MiB` RSS; `50k × 72 h` in `10.0 s` / `1.1 GiB` RSS), in-place `propagate_jd` NaN masking, batch NumPy OMM ingestion (`parse_omm_arrays` / `from_omm_arrays`), incremental `screen_catalog_delta()`, and major CelesTrak debris groups (`cosmos-1408-debris`, `fengyun-1c-debris`, `iridium-33-debris`, `cosmos-2251-debris`) in `deploy-pages.yml`.
- **`#85` (`OG-45`) Ergonomic Python SDK, Lean Extras, FastAPI/Docker & BYO Connectors (`M13` Step 06/16):** Exported `import orbitguard as og` (`og.screen`, `og.pc`, `og.pc_max`, `og.load_catalog`, `.to_polars()`, `.to_arrow()`), split `pyproject.toml` into lean core + optional extras (`[fetch]`, `[plot]`, `[cli]`, `[server]`, `[archive]`, `[mcp]`, `[dev]`), added hexagonal `CatalogSource` + local BYO-credential connectors (`SpaceTrackSource`, `TraCSSSource`, `EUSSTSource`), and added optional FastAPI REST+SSE server (`orbitguard.server`), non-root `Dockerfile`, `docker-compose.yml`, starter Helm chart, and `VITE_API_BASE_URL` support in `web/`.
- **`#84` (`OG-44`) End-to-End Packed SoA Columnar Web Pipeline & GPU Color-ID Picking (`M13` Step 07/16 — completes `M13` / `v3.0`):** Added packed TypedArray `PackedCatalogSoA` + zero-copy transferable worker init (`init_soa`), consolidated fleet propagation / orbit-track sampling / TLE & watchlist screening onto a singleton shared Web Worker (`workerPool.ts`), replaced linear CPU `THREE.Points` raycasting with an O(1) 24-bit GPU Color-ID Picking FBO (`9×9` patch in `OrbitalGlobe.tsx` + `picking.ts`), offloaded `sampleOrbitTrack` to the worker, and preserved the WebGL context across `RicEncounterView` toggles.
- **`#87` (`OG-47`) Open 5-Pillar Conjunction Benchmark Suite & Verifiable Leaderboard (`M14` Step 08/16):** Added `benchmarks/` 5-pillar harness (`P_c` CARA accuracy + TS parity, mixed-regime 0-FN recall + SOCRATES Plus reconciliation, isolated-subprocess `1k`/`17k`/`50k` throughput & peak RSS, Web bundle/SoA/GPU-picking perf + Playwright CDP script, CCSDS 5-message KVN+XML conformance), committed `schemas/benchmark_result_v1.schema.json`, `benchmarks/results/latest/leaderboard.json`, `docs/benchmarks/leaderboard.md`, optional peer adapters, and nightly `>15%` regression CI (`.github/workflows/benchmarks.yml`).

---

## Up Next (Ordered by Dependency & Critical Path)

All earlier milestones (`M0`–`M12`, issues `#1`–`#79`) are shipped and closed. Open work is sequenced across `M13`–`M15` (`#80`–`#95`) in exact execution order:

### `M13` — Phase 1: Surpass All Open-Source Peers (`v3.0`)
1. ~~**[`#86` (`OG-46`)](https://github.com/ackerman23/OrbitGuard/issues/86)** — CI/security hardening, Python↔TS schema codegen & expanded provenance manifest~~ *(shipped)*
2. ~~**[`#80` (`OG-40`)](https://github.com/ackerman23/OrbitGuard/issues/80)** — Full 2D $P_c$ suite (Chan/Elrod/Hall/Serra), covariance frame rotation & Casali cross-correlation~~ *(shipped)*
3. ~~**[`#81` (`OG-41`)](https://github.com/ackerman23/OrbitGuard/issues/81)** — IAU-2000A/2006 CIO frame & time stack (`pyerfa` + cached IERS EOP)~~ *(shipped)*
4. ~~**[`#82` (`OG-42`)](https://github.com/ackerman23/OrbitGuard/issues/82)** — Full CCSDS CDM (`508.0-B-1`) & ODM (`502.0-B-3`) KVN+XML read/write + SANA XSD validation~~ *(shipped)*
5. ~~**[`#83` (`OG-43`)](https://github.com/ackerman23/OrbitGuard/issues/83)** — Hoots 3-filter, anisotropic RIC/Mahalanobis volumes, 17k→50k Python scale & debris-inclusive live screening~~ *(shipped)*
6. ~~**[`#85` (`OG-45`)](https://github.com/ackerman23/OrbitGuard/issues/85)** — Ergonomic Python SDK (`orbitguard.api`), lean extras, FastAPI server/Docker & BYO Space-Track/TraCSS connectors~~ *(shipped)*
7. ~~**[`#84` (`OG-44`)](https://github.com/ackerman23/OrbitGuard/issues/84)** — End-to-end packed SoA columnar Web pipeline & GPU color-ID picking~~ *(shipped — `M13` complete!)*

### `M14` — Phase 2: Category-Defining Moat & 5-Pillar Benchmarks (`v3.5`)
8. ~~**[`#87` (`OG-47`)](https://github.com/ackerman23/OrbitGuard/issues/87)** — Open 5-Pillar Conjunction Benchmark Suite & verifiable public leaderboard~~ *(shipped — baseline locked before `#88` Rust core!)*
9. **[`#88` (`OG-48`)](https://github.com/ackerman23/OrbitGuard/issues/88)** — Single-source-of-truth Rust core (`pyo3` + `wasm32`) for SGP4, spatial-hash screening & B-plane $P_c$ *(after `#87`)*
10. **[`#89` (`OG-49`)](https://github.com/ackerman23/OrbitGuard/issues/89)** — 3D $P_c$/$N_c$ (`Pc3D_Hall`/Coppola), importance-sampled Monte Carlo & covariance realism suite *(after `#80`, `#81`, `#88`)*
11. **[`#91` (`OG-51`)](https://github.com/ackerman23/OrbitGuard/issues/91)** — Multi-CDM sequence evolution tracker, stable event IDs & deduplicated alerting *(after `#82`, `#85`)*
12. **[`#90` (`OG-50`)](https://github.com/ackerman23/OrbitGuard/issues/90)** — End-to-end "Should I Burn?" workflow & impulsive CAM optimizer with secondary re-screening *(after `#80`, `#83`/`#88`, `#91`)*
13. **[`#92` (`OG-52`)](https://github.com/ackerman23/OrbitGuard/issues/92)** — Zero-upload fleet ops (`orbitguard-action`, DuckDB/Parquet archive) + MCP server & Jupyter `anywidget` *(after `#84`, `#85`, `#91`)*

### `M15` — Phase 3: Commercial-Parity Moonshots (`v4.0+`, Gated)
14. **[`#93` (`OG-53`)](https://github.com/ackerman23/OrbitGuard/issues/93)** — High-fidelity numerical (SP) propagator bridge (Orekit/Rust) & STM covariance *(after `#81`, `#82`)*
15. **[`#94` (`OG-54`)](https://github.com/ackerman23/OrbitGuard/issues/94)** — Continuous low-thrust & differential-drag CAM + WebGPU 100k compute engine *(after `#88`, `#90`, `#93`)*
16. **[`#95` (`OG-55`)](https://github.com/ackerman23/OrbitGuard/issues/95)** — ML CDM evolution forecasting (PyTorch) & OD/UCT/breakup screening bridge *(after `#87`, `#91`, `#93`)*

---

## Performance & Native Acceleration Timing

I'm keeping speed optimizations sequenced in four deliberate stages so every speedup is measured against a real baseline:
1. **Pure-Python Algorithmic Scaling (`#83`, Step 05/16):** Hoots 3-filter, anisotropic RIC/Mahalanobis volumes, and memory-bounded `17k -> 50k` screening in Python/NumPy/SciPy. *(shipped)*
2. **Baseline Benchmarks (`#87`, Step 08/16):** Lock reproducible pure-Python + peer-tool baselines in [`docs/benchmarks/leaderboard.md`](benchmarks/leaderboard.md) before any rewrite. *(shipped)*
3. **Single-Source-of-Truth Rust Core (`#88`, Step 09/16):** Build `orbitguard-core` (`pyo3` + `maturin` prebuilt wheels + `wasm32` for `web/`) for **10–50×** multi-core CPU screening speedup and **5–15×** faster browser propagation with zero Python-to-TS drift — see [`docs/benchmarks/rust_acceleration_plan.md`](benchmarks/rust_acceleration_plan.md) for projected vs. measured targets and peer comparison protocol.
4. **GPU Compute (`#94`, Step 15/16):** Add WebGPU/WGSL compute only once we target `50k–100k+` live objects and `10^6`-sample Monte Carlo $P_c$.
