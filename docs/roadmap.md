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

---

## Up Next

- **Phase 1 — Surpass Open-Source Peers:** Full 2D $P_c$ suite (Chan/Elrod/Hall/Serra + Casali cross-correlation), `pyerfa` IAU-2000A/2006 + IERS EOP frame/time stack, full CCSDS CDM/ODM KVN+XML read/write with SANA `ndmxml` XSD validation, ergonomic top-level Python SDK (`orbitguard.api`), BYO-cred Space-Track/TraCSS connectors, debris-inclusive live screening, and optional `orbitguard[server]` (`FastAPI` + Docker).
- **Phase 2 — Category-Defining Moat:** Open 5-Pillar Conjunction Benchmark Suite (real archived SOCRATES Plus, NASA CARA vectors, ESA Kelvins Zenodo CDMs, 17k–100k scaling, Playwright Web FPS), single-source-of-truth Rust (`pyo3` + `wasm32`) core, 3D $P_c$/$N_c$ & covariance realism diagnostics, multi-CDM evolution tracking & alerting, impulsive CAM optimizer with secondary re-screening, `orbitguard-action` + DuckDB archive, and `orbitguard[mcp]`.
