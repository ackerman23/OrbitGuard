# ORBITGUARD — Roadmap & Future Plans

This document tracks what has shipped and what is planned next across the Python astrodynamics engine, the live 3D web observatory (`web/`), and package distribution.

---

## Shipped Foundations

- **`v1.0.0` Core Python Engine (`M0`–`M5`, shipped):** Deterministic 3-stage SGP4 conjunction screening (Hoots apogee/perigee pruning, non-skipping `cKDTree` radius, `brentq` range-rate root-finding), primary-frame RIC decomposition, SHA-256 provenance, standalone Plotly HTML reports, CLI, and 3-tier validation (Vallado, synthetic/Hypothesis, CelesTrak SOCRATES Plus).
- **`v1.1` Live 3D Orbital Observatory (`M6` + `OG-28` `#49` + `OG-29` `#50`, shipped):**
  - Static Vite + React + Three.js + `satellite.js` frontend deployed to [GitHub Pages](https://ackerman23.github.io/OrbitGuard/) with a 6-hourly GitHub Actions refresh (`stations` + `visual` + `last-30-days`).
  - Photographic NASA Earth with balanced day/night solar terminator, Rayleigh atmospheric horizon, procedural Milky Way skybox + spectral diffraction-spike stars, typed aerospace fleet reticles, and procedural 3D miniature spacecraft on selection.
  - Web Worker SGP4 propagation (`Float32Array` zero-copy transfer), isolated simulation clock store (0 Hz root React re-renders), virtualized sidebar lists, code-split Vite chunks, and minified static JSON export.
  - Shareable `?pass=`/`?sat=` deep links, live `T-minus` & closing-distance `ReplayHud`, `ECEF` / `ECI (TEME)` frame toggle, follow-craft camera, nadir surface projection, JSON & 1200×630 PNG encounter card exports, and in-browser **Screen TLE** (24h Web Worker screening).

---

## Milestone M7 — `v1.5`: High-Accuracy Ephemerides & Maneuver Awareness

Tracked on GitHub (`#41`–`#43`):

| Issue | Scope | Key Deliverables |
|---|---|---|
| **[#41 (`OG-23`)](https://github.com/ackerman23/OrbitGuard/issues/41)** | GP freshness grading, empirical in-track drift band & maneuver-jump detector | Grade GP elements by age/regime, attach an empirical SGP4 in-track uncertainty band, and flag orbital jumps between consecutive snapshots that indicate recent maneuvers. |
| **[#42 (`OG-24`)](https://github.com/ackerman23/OrbitGuard/issues/42)** | CCSDS OEM/OCM ephemeris parser & `EphemerisPropagator` | Plug-in `EphemerisPropagator` implementing the existing `Propagator` protocol for operator-published Special Perturbations CCSDS OEM/OCM ephemerides. |
| **[#43 (`OG-25`)](https://github.com/ackerman23/OrbitGuard/issues/43)** | Public operator ephemeris validation & CLI `--ephemeris` mode | Validate `EphemerisPropagator` against public SpaceX / ISS / NOAA TraCSS ephemerides and expose `--ephemeris` in `orbitguard screen`. |

---

## Milestone M8 — `v2.0`: Collision Probability ($P_c$) Engine & Covariance Risk

Tracked on GitHub (`#44`–`#45`):

| Issue | Scope | Key Deliverables |
|---|---|---|
| **[#44 (`OG-26`)](https://github.com/ackerman23/OrbitGuard/issues/44)** | Pure-Python 2D collision probability ($P_c$ + Alfano $P_{c,\max}$) in `risk.py` | Implement encounter-plane 2D Gaussian collision probability ($P_c$) and worst-case Alfano $P_{c,\max}$ bounds without heavy external dependencies. |
| **[#45 (`OG-27`)](https://github.com/ackerman23/OrbitGuard/issues/45)** | Validate `risk.py` against NASA CARA test cases & expose $P_c$ in reports/UI | Benchmark $P_c$ against NASA CARA public reference test cases and surface risk metrics in JSON/CSV/HTML reports and the web inspector. |

---

## Milestone M9 — `v2.1`: 3D Observatory Visuals & 10,000+ Scale

Tracked on GitHub (`#54`–`#56`):

| Issue | Scope | Key Deliverables |
|---|---|---|
| **[#54 (`OG-30`)](https://github.com/ackerman23/OrbitGuard/issues/54)** | NASA Black Marble night city lights & 1-orbit ground track / coverage cone | Blend night-lights texture smoothly across the solar terminator; project 1-orbit ground track and horizon visibility circle ($\arccos(R_E / (R_E + h))$) onto Earth's surface on selection. |
| **[#55 (`OG-31`)](https://github.com/ackerman23/OrbitGuard/issues/55)** | Interactive 3D RIC B-plane, uncertainty ellipsoid & GP vs. OEM overlay | Toggleable encounter-plane view with 3-sigma covariance / SGP4 drift ellipsoid (`v2.0` bridge) and live GP vs. operator OEM position divergence overlay (`v1.5` bridge). |
| **[#56 (`OG-32`)](https://github.com/ackerman23/OrbitGuard/issues/56)** | Scale web data pipeline & assets to 10,000+ satellites | Tiered columnar/binary OMM shards by regime, WebP/KTX2 Earth textures, baked Milky Way skydome, and Cloudflare Pages hosting migration. |

---

## Milestone M10 — Packaging: PyPI Distribution

Tracked on GitHub (`#57`):

- **[#57 (`OG-33`)](https://github.com/ackerman23/OrbitGuard/issues/57) — Publish pure-Python `orbitguard` package to PyPI with Trusted Publishing:** Build configuration in [`pyproject.toml`](../pyproject.toml) already excludes `web/`, `docs/assets/`, `experiments/`, `out/`, and `data/` from both the `sdist` and `wheel`; automate OIDC Trusted Publishing in `.github/workflows/release.yml`.
