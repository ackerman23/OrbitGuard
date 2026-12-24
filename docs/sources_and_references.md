# Data Sources, Validation Oracles & Technical References

Everything ORBITGUARD pulls data from, checks its math against, or cites, organized in one place.

---

## 1. Data Sources & Validation Oracles

### 1.1 CelesTrak General Perturbations (GP) API — Primary Catalog Feed
- **Portal & Format Docs:** <https://celestrak.org/> | <https://celestrak.org/NORAD/documentation/gp-data-formats.php>
- **Usage Policy:** <https://celestrak.org/usage-policy.php>
- **Endpoints:**
  - Primary (OMM JSON): `https://celestrak.org/NORAD/elements/gp.php?GROUP=<group>&FORMAT=json`
  - Secondary (OMM CSV): `https://celestrak.org/NORAD/elements/gp.php?GROUP=<group>&FORMAT=csv`
- **Why OMM JSON/CSV instead of TLE:** The 5-digit NORAD catalog limit (`99999`) was exhausted on **July 11, 2026**, and CelesTrak omits 6-digit IDs (`100000+`) from legacy `FORMAT=tle`. ORBITGUARD parses unbounded string IDs through Pydantic v2 `OMMRecord` and feeds them into `sgp4.omm.initialize()` inside `propagator.py`.
- **Rate-limit etiquette:** CelesTrak refreshes GP elements every **2 hours** and auto-bans hammering IPs with HTTP 403 for ~2 hours. `catalog.py` enforces a 2-hour SQLite `requests-cache` TTL, sends an identifying `User-Agent`, and aborts immediately (zero retries) on any non-200 response.

### 1.2 Vallado `SGP4-VER.TLE` & `tcppver.out` — Tier-1 Propagation Oracle
- **Source:** Published with Vallado et al. ([AIAA 2006-6753](https://celestrak.org/publications/AIAA/2006-6753/)) and bundled with [`python-sgp4`](https://github.com/brandon-rhodes/python-sgp4).
- **Use in ORBITGUARD:** `tests/validation/test_vallado.py` verifies `SGP4Propagator`, WGS-72 constants, split-JD precision, and all SGP4 error codes (`e = 1..6`) against the 33 reference satellites ($\le 10^{-6}\text{ km}$ pos, $\le 10^{-9}\text{ km/s}$ vel).

### 1.3 CelesTrak SOCRATES Plus — Tier-3 Real-Data Oracle
- **Portal:** <https://celestrak.org/SOCRATES/>
- **Use in ORBITGUARD:** `orbitguard validate-socrates` and `tests/validation/test_socrates.py` reconcile ORBITGUARD's screening output against frozen SOCRATES Plus reports (target: $\ge 95\%$ recall on epoch-matched pairs, $|\Delta\text{TCA}| \le 1.0\text{ s}$, $|\Delta d_{\min}| \le 0.1\text{ km}$).

### 1.4 NASA CARA Analysis Tools — Tier-4 Collision Probability Oracle (`v2.0`)
- **Repository:** <https://github.com/nasa/CARA_Analysis_Tools> (NASA Open Source Agreement / MATLAB)
- **Use in ORBITGUARD:** `tests/validation/test_cara_pc.py` validates `risk.py`'s 2D Foster/Alfano $P_c$ and Alfano $P_{c,\max}$ across 8 NASA CARA / Alfano benchmark regimes (including extreme 200:1 covariance aspect ratios and 3D $SO(3)$ rotation invariance).

### 1.5 Operator Ephemerides (CCSDS OEM / OCM) (`v1.5` & `v2.1`)
- **NOAA / OSC TraCSS Verification Dataset (CC0-1.0):** <https://space.commerce.gov/dataset-for-conjunction-assessment-verification/>
- **Public Operator OEMs:** NASA JSC ISS ephemerides and SpaceX Starlink OEMs follow **CCSDS 502.0-B-3** KVN format. ORBITGUARD parses OEM 2.0 and OCM 3.0 natively in `src/orbitguard/ephemeris.py` (CLI `--ephemeris`) and OEM 2.0 in the browser (`web/src/lib/oemParser.ts`) for live GP vs. OEM divergence overlays.

### 1.6 Earth Textures for the 3D Observatory (`v1.1` & `v2.1`)
- **Daylight / Normal / Clouds & Night City Lights:** NASA Visible Earth / Blue Marble & Black Marble equirectangular maps (2048×1024), compressed locally in `web/public/textures/` (`earth_day.jpg`, `earth_normal.jpg`, `earth_clouds.png`, `earth_night.webp`).

---

## 2. Prior Art & Where ORBITGUARD Fits

I did not build ORBITGUARD to compete with operational SSA systems or giant astrodynamics frameworks. It is a clean, readable, benchmark-tested Python engine with a live 3D observatory.

| Tool / Service | Maintainer | Access / License | What It Does | How ORBITGUARD Relates |
|---|---|---|---|---|
| **CelesTrak SOCRATES Plus** | T.S. Kelso | Free web/CSV (closed backend) | Full-catalog SGP4 screening + Alfano $P_{c,\max}$ | **Tier-3 oracle.** ORBITGUARD is an open, local, reproducible counterpart. |
| **Space-Track.org** | USSPACECOM / 18th SDS | Free account; full CDMs O/O-only | Authoritative SP ephemerides, covariance, operational CDMs | Operational authority for real missions; supersedes any GP screener. |
| **NOAA TraCSS** | Office of Space Commerce | Free civil service; dataset CC0-1.0 | Civil STM coordination & OCM verification dataset | Operational civil STM service; OCM format supported by `ephemeris.py`. |
| **NASA CARA Analysis Tools** | NASA Goddard | NOSA (MATLAB) | Reference 2D/3D/MC $P_c$ & covariance analysis | **Tier-4 oracle** for ORBITGUARD's pure-Python `risk.py`. |
| **OrbVeil** | `ncdrone/orbveil` | Open-source Python | SGP4 + KD-tree screening, Foster/MC $P_c$, CDM parsing | Closest Python prior art; ORBITGUARD focuses on strict non-skipping bounds, SOCRATES + CARA benchmarks, and a zero-backend 3D web globe. |
| **Orekit 13 / SatKit** | CS GROUP / S. Michael | Apache-2.0 / MIT | Full numerical propagation, OD (BLS/EKF), high-fidelity force models | Flight-proven suites for full orbit determination (permanently out of scope here). |

---

## 3. Academic Papers & CCSDS Standards

### Astrodynamics & Conjunction Math
1. **Vallado, D. A., Crawford, P., Hujsak, R., & Kelso, T. S. (2006).** *"Revisiting Spacetrack Report #3."* AIAA/AAS Astrodynamics Specialist Conference, AIAA 2006-6753. <https://celestrak.org/publications/AIAA/2006-6753/>
2. **Hoots, F. R., Crawford, L. L., & Roehrich, R. L. (1984).** *"An Analytic Method to Determine Future Close Approaches Between Satellites."* *Celestial Mechanics*, 33(2), 143–158. <https://doi.org/10.1007/BF01234152>
3. **Kelso, T. S. (2007).** *"Validation of SGP4 and IS-GPS-200D Against GPS Precision Ephemerides."* 17th AAS/AIAA Space Flight Mechanics Conference, AAS 07-127. <https://celestrak.org/publications/AAS/07-127/>
4. **Foster, J. L., & Estes, H. S. (1992).** *"A Parametric Analysis of Orbital Debris Collision Probability and Maneuver Rate for Space Vehicles."* NASA/JSC-25898.
5. **Alfano, S. (2005).** *"Relating Position Uncertainty to Maximum Conjunction Probability."* *Journal of the Astronautical Sciences*, 53(2), 193–205.
6. **Chan, F. K. (2008).** *Spacecraft Collision Probability.* Aerospace Press / AIAA.
7. **Vallado, D. A. (2013).** *Fundamentals of Astrodynamics and Applications* (4th ed.). Microcosm Press.

### CCSDS Standards
8. **CCSDS 508.0-B-1 (2013).** *Conjunction Data Message (CDM) — Blue Book.* <https://public.ccsds.org/Pubs/508x0b1e2c2.pdf>
9. **CCSDS 502.0-B-3 (2023).** *Orbit Data Messages (ODM: OMM, OEM, OCM) — Blue Book.* <https://public.ccsds.org/Pubs/502x0b3e2tc11.pdf>

---

## 4. Core Libraries Used

| Layer | Library | What It Does | Docs |
|---|---|---|---|
| Python core | **`python-sgp4`** | Compiled C++ Vallado SGP4 (`SatrecArray`, `omm.initialize`, `jday_datetime`) | <https://pypi.org/project/sgp4/> |
| Python core | **NumPy & SciPy** | State arrays, `cKDTree`, `brentq`, `minimize_scalar`, `quad` / `erfc` | <https://docs.scipy.org/doc/scipy/> |
| Python core | **Pydantic v2** | OMM/OEM/config/candidate schemas & validation | <https://docs.pydantic.dev/latest/> |
| Python I/O | **`requests-cache`** | SQLite HTTP cache enforcing CelesTrak's 2-hour TTL | <https://requests-cache.readthedocs.io/> |
| Python CLI/UI | **Typer & Plotly** | CLI commands & standalone interactive HTML encounter plots | <https://typer.tiangolo.com/> \| <https://plotly.com/python/> |
| Python QA | **pytest, Hypothesis, ruff, mypy** | Offline unit/validation tests, property tests, linting, strict typing | <https://docs.pytest.org/> |
| Web 3D UI | **React, Vite, Three.js, `satellite.js`** | 60 FPS WebGL globe, Web Worker SGP4, 3D RIC B-plane, OEM overlay | <https://threejs.org/docs/> |

---

## 5. Permanently Out of Scope

- **Orbit Determination (BLS / EKF from raw tracking observations):** Requires full force models (EGM2008, NRLMSISE-00 drag, SRP), STMs, and IERS EOPs. Already solved at flight quality by **Orekit 13** and **SatKit**.
- **Operational SSA / Collision-Avoidance Alerts:** Operational decisions require 40,000+ object SP catalogs, calibrated sensor networks, and real covariance (provided by Space-Track and NOAA TraCSS).
- **ML / Long-Term Debris Population Modelling:** Separate research domain covered by **ESA DRAMA / MASTER** and **Kessler**.
