# Roadmap

What's shipped and what I'm building next.

---

## Shipped

- **`v1.0.0` Core Python Engine (`M0`–`M5`):** Three-stage SGP4 conjunction screening (Hoots shell filter, non-skipping `cKDTree` radius, `brentq` range-rate root-finding), primary-frame RIC breakdown, SHA-256 provenance, standalone Plotly HTML reports, CLI, and 3-tier offline validation (Vallado, synthetic/Hypothesis, CelesTrak SOCRATES Plus).
- **`v1.1` Live 3D Web Observatory (`M6`, `#49`–`#50`):** Static Vite + React + Three.js + `satellite.js` globe on [GitHub Pages](https://ackerman23.github.io/OrbitGuard/) with Web Worker SGP4 propagation, `?pass=`/`?sat=` deep links, `ECEF`/`ECI` toggle, follow-craft camera, nadir projection, JSON/PNG encounter export, and local browser **Screen TLE**.
- **`v1.5` High-Accuracy Ephemerides & Maneuver Awareness (`M7`, `#41`–`#43`):** GP freshness grading (`FRESH`/`MODERATE`/`AGING`/`STALE`), empirical in-track drift bands, snapshot-to-snapshot maneuver-jump detection (`--previous-snapshot`), CCSDS OEM/OCM parser, `EphemerisPropagator`, `CompositePropagator`, and CLI `--ephemeris` mode.
- **`v2.0` Collision Probability Engine (`M8`, `#44`–`#45`):** Isolated pure-Python 2D B-plane collision probability ($P_c$) and Alfano $P_{c,\max}$ in `risk.py`, validated offline against NASA CARA / Alfano benchmark regimes and surfaced in JSON/CSV/HTML reports and the web inspector.
- **`v2.1` 3D Observatory Visuals & 10k+ Active Scale (`M9`, `#54`–`#56`):** NASA Black Marble night city lights blended across the solar terminator, 1-orbit ECEF ground track & horizon visibility footprint, interactive 3D RIC B-plane & $3\sigma$ uncertainty ellipsoid, browser CCSDS OEM vs. GP divergence overlay, 1-to-many `primary_indices` screening, 10,000+ active regime-sharded columnar catalog with density slider & constellation filters, WebP textures, baked Milky Way skydome, Cloudflare Pages `_headers`, and **2-hour live refresh**.

---

## Up Next

### Milestone M10 — Packaging: PyPI Distribution
- **[#57 (`OG-33`)](https://github.com/ackerman23/OrbitGuard/issues/57)** — Publish the pure-Python `orbitguard` package to PyPI using OIDC Trusted Publishing (`pyproject.toml` already excludes `web/`, `docs/assets/`, `experiments/`, `out/`, and `data/`).

### Milestone M11 — `v2.2`: Ground Visibility, Satellite Dossier & Sky Analytics
- **[#66 (`OG-34`)](https://github.com/ackerman23/OrbitGuard/issues/66)** — City & ground-station pass predictor (e.g., Casablanca / any city or globe pin: AOS/MAX/LOS, azimuth, naked-eye visibility, Doppler shift, and 7-day CSV/iCal export).
- **[#67 (`OG-35`)](https://github.com/ackerman23/OrbitGuard/issues/67)** — On-demand Satellite Dossier (CelesTrak SATCAT + open mission metadata: launch/decay dates, country/owner, mission purpose, expected design lifetime & external links).
- **[#68 (`OG-36`)](https://github.com/ackerman23/OrbitGuard/issues/68)** — Altitude congestion histogram (`200–36,000 km`), "What just launched?" recent-deployments filter, and re-entry watchlist (`< 350 km` perigee / high `BSTAR`).

### Milestone M12 — `v2.3`: Professional Conjunction Ops & Fleet Tools
- **[#69 (`OG-37`)](https://github.com/ackerman23/OrbitGuard/issues/69)** — Client-side CCSDS CDM (`508.0-B-1`) drag-and-drop inspector (100% local, real 6×6 covariance B-plane ellipsoid, $P_c$ sensitivity curves, briefing export).
- **[#70 (`OG-38`)](https://github.com/ackerman23/OrbitGuard/issues/70)** — Impulsive maneuver trade-space ($\Delta v$ "what-if" burn calculator in RIC at $0.5\text{–}3$ orbits pre-TCA).
- **[#71 (`OG-39`)](https://github.com/ackerman23/OrbitGuard/issues/71)** — Custom fleet watchlist & 1-to-many catalog screening (Python CLI YAML/NORAD list + browser `localStorage` watchlist vs. full active catalog).
