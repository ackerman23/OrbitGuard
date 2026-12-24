# Roadmap

What's shipped and what I'm building next.

---

## Shipped

- **`v1.0.0` Core Python Engine (`M0`–`M5`):** Three-stage SGP4 conjunction screening (Hoots shell filter, non-skipping `cKDTree` radius, `brentq` range-rate root-finding), primary-frame RIC breakdown, SHA-256 provenance, standalone Plotly HTML reports, CLI, and 3-tier offline validation (Vallado, synthetic/Hypothesis, CelesTrak SOCRATES Plus).
- **`v1.1` Live 3D Web Observatory (`M6`, `#49`–`#50`):** Static Vite + React + Three.js + `satellite.js` globe on [GitHub Pages](https://ackerman23.github.io/OrbitGuard/) refreshed every 6 hours (`stations`, `visual`, `last-30-days`). Includes Web Worker SGP4 propagation, `?pass=`/`?sat=` deep links, `ECEF`/`ECI` toggle, follow-craft camera, nadir projection, JSON/PNG encounter export, and local browser **Screen TLE**.
- **`v1.5` High-Accuracy Ephemerides & Maneuver Awareness (`M7`, `#41`–`#43`):** GP freshness grading (`FRESH`/`MODERATE`/`AGING`/`STALE`), empirical in-track drift bands, snapshot-to-snapshot maneuver-jump detection (`--previous-snapshot`), CCSDS OEM/OCM parser, `EphemerisPropagator`, `CompositePropagator`, and CLI `--ephemeris` mode.
- **`v2.0` Collision Probability Engine (`M8`, `#44`–`#45`):** Isolated pure-Python 2D B-plane collision probability ($P_c$) and Alfano $P_{c,\max}$ in `risk.py`, validated offline against NASA CARA / Alfano benchmark regimes and surfaced in JSON/CSV/HTML reports and the web inspector.

---

## Up Next

### Milestone M9 — `v2.1`: 3D Observatory Visuals & 10,000+ Scale
- ~~**[#54 (`OG-30`)](https://github.com/ackerman23/OrbitGuard/issues/54)**~~ *(shipped)* — NASA Black Marble night city lights blended across the solar terminator, plus 1-orbit ECEF ground track and live horizon visibility footprint / coverage cone when a satellite is selected.
- ~~**[#55 (`OG-31`)](https://github.com/ackerman23/OrbitGuard/issues/55)**~~ *(shipped)* — Toggleable 3D RIC B-plane view with interactive 1σ/3σ uncertainty ellipsoid and live 2D $P_c$ estimate, plus browser CCSDS OEM loader and live GP vs. OEM divergence vector overlay on the 3D globe.
- **[#56 (`OG-32`)](https://github.com/ackerman23/OrbitGuard/issues/56)** — Scale the web data pipeline and assets to 10,000+ satellites (regime-sharded binary/columnar OMM payloads, WebP/KTX2 Earth textures, baked skydome, Cloudflare Pages).

### Milestone M10 — Packaging: PyPI Distribution
- **[#57 (`OG-33`)](https://github.com/ackerman23/OrbitGuard/issues/57)** — Publish the pure-Python `orbitguard` package to PyPI using OIDC Trusted Publishing (`pyproject.toml` already excludes `web/`, `docs/assets/`, `experiments/`, `out/`, and `data/`).
