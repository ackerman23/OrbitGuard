# ORBITGUARD — Data Sources, Validation Oracles, References & Future Plans

This document catalogues every external data feed, validation oracle, prior-art tool, and technical reference used by [ORBITGUARD v1.0](../description.md), followed by a grounded post-v1.0 extension roadmap and explicit permanent non-goals.

---

## 1. Primary & Validation Data Sources

### 1.1 CelesTrak General Perturbations (GP) API — Primary v1.0 Feed

- **Portal & Docs:** <https://celestrak.org/> | <https://celestrak.org/NORAD/documentation/gp-data-formats.php>
- **Usage Policy:** <https://celestrak.org/usage-policy.php>
- **Primary Endpoint (OMM JSON):**
  ```text
  https://celestrak.org/NORAD/elements/gp.php?GROUP=<group>&FORMAT=json
  ```
- **Secondary Endpoint (OMM CSV):**
  ```text
  https://celestrak.org/NORAD/elements/gp.php?GROUP=<group>&FORMAT=csv
  ```
- **Why OMM JSON/CSV Is Mandatory (July 11, 2026 Exhaustion):** The legacy 5-digit NORAD catalog number limit (`99999`) was exhausted on **July 11, 2026**. CelesTrak omits 6-digit catalog objects (`100000+`) from legacy `FORMAT=tle` responses. ORBITGUARD therefore treats OMM JSON as primary (native numeric fields fed directly into Pydantic v2 `OMMRecord` and then `sgp4.omm.initialize` inside `propagator.py`) and OMM CSV as secondary (`csv.DictReader` $\to$ `OMMRecord` $\to$ `sgp4.omm.initialize`, keeping `sgp4` isolated inside `propagator.py`). Legacy TLE parsing is restricted to the offline Vallado test fixture.
- **Update Cadence & Rate-Limit Compliance:**
  - CelesTrak refreshes GP data every **2 hours**.
  - Repeated polling or automated retry loops on non-200 responses trigger automated **HTTP 403 Forbidden** IP blocks (~2 hours).
  - `catalog.py` enforces `requests-cache` (SQLite backend, **2-hour minimum TTL**), sends an identifying `User-Agent` and `Accept-Encoding: gzip`, and **aborts immediately (zero retries)** on HTTP `403`, `429`, or any non-200 response.
  - Every successful fetch writes unmodified raw bytes + `manifest.json` (`source_url`, `fetched_utc`, `sha256`, `record_count`, `http_etag`, `orbitguard_version`) under `data/snapshots/<YYYYMMDDTHHMMSSZ>_<group>/`. All development and `pytest` runs operate offline against frozen snapshots (`--snapshot` / `--offline`).

### 1.2 Vallado `SGP4-VER.TLE` & `tcppver.out` — Tier-1 Propagation Oracle

- **Source:** Published alongside Vallado et al. (AIAA 2006-6753) via CelesTrak (<https://celestrak.org/publications/AIAA/2006-6753/>) and bundled in the `python-sgp4` test suite (<https://github.com/brandon-rhodes/python-sgp4>).
- **Contents:** 33 verification satellites spanning near-Earth (SGP4), deep-space (SDP4), high-eccentricity, and intentional error-code cases (`e = 1..6`), paired with reference TEME positions (`km`) and velocities (`km/s`) in `tcppver.out` computed under **WGS-72** constants.
- **Role in ORBITGUARD:** Verifies `SGP4Propagator`, WGS-72 initialization, split-JD time handling, and `e != 0` error-code propagation in `tests/validation/test_vallado.py` (pass criteria: max position error $\le 10^{-6}\text{ km}$, max velocity error $\le 10^{-9}\text{ km/s}$, 100% error-code match).

### 1.3 CelesTrak SOCRATES Plus CSV — Tier-3 Real-Data Oracle

- **Portal:** <https://celestrak.org/SOCRATES/>
- **What It Provides:** Public conjunction reports run **3×/day** by CelesTrak screening active payloads against the full public GP catalog (including 6-digit catalog IDs via SOCRATES Plus) over a **7-day** lookahead with a **5 km** spherical screening threshold. Outputs include object IDs, TCA (UTC), minimum range (`km`), relative speed (`km/s`), and Alfano Maximum $P_c$ / Dilution Threshold.
- **Role in ORBITGUARD:** Primary end-to-end real-data validation benchmark via `orbitguard validate-socrates` (pass criteria: $\ge 95\%$ recall on epoch-matched pairs, $|\Delta\text{TCA}| \le 1.0\text{ s}$, $|\Delta d_{\min}| \le 0.1\text{ km}$, $|\Delta v_{\text{rel}}| \le 0.01\text{ km/s}$).
- **Epoch-Matching Caveats:** Because CelesTrak updates GP elements every 2 hours while SOCRATES runs 3×/day, minor discrepancies arise if a snapshot's OMM `EPOCH` differs from the element set used in the SOCRATES run. `validate-socrates` therefore filters reconciliation statistics to **epoch-matched pairs** and explicitly reports any unmatched pairs and residual deltas in `docs/validation_report.md`.

### 1.4 Non-v1.0 Sources (Context & Why Excluded from v1.0)

| Source | Access / License | What It Contains | Why Excluded from v1.0 |
|---|---|---|---|
| **Space-Track.org** (`gp`, `cdm_public`, O/O CDMs) (<https://www.space-track.org/>) | Free account required; strict API rate limits (**30 req/min**, **300 req/hr**). Full CDMs with covariance restricted to registered Owner/Operators. | Authoritative USSPACECOM/18th SDS GP catalog and operational SP-ephemeris CDMs. | Requires account credentials; CelesTrak provides the same public GP OMMs without authentication, and operational CDMs are out of scope for v1.0. |
| **NOAA / OSC TraCSS Verification Dataset** (<https://space.commerce.gov/dataset-for-conjunction-assessment-verification/>) | Public **CC0-1.0** (~20.73 GB `AerospaceIVVDataset_20251009a.tar.gz` + spherical & SFSH CDM answer keys + User's Guide). | Pre-computed **CCSDS OCM (Orbit Comprehensive Message)** ephemerides and reference screening answer keys. | **Format mismatch for v1.0:** supplies numerical OCM ephemerides rather than GP/OMM mean elements for SGP4. Natural fit for optional **v1.5** ephemeris mode. |
| **NASA CARA Analysis Tools** (<https://github.com/nasa/CARA_Analysis_Tools>) | Open-source **NASA Open Source Agreement (NOSA)** (per-module PDFs; not MIT/Apache). | Gold-standard **MATLAB** (`DistributedMatlab/`) reference implementations and test vectors for 2D/3D/Monte Carlo $P_c$ (Foster, Elrod, Alfano) and covariance realism. | Not an SGP4 catalog screener; $P_c$ and covariance are out of scope for v1.0. Serves as the validation oracle for **v2.0**. |

---

## 2. Prior Art & Ecosystem Positioning

ORBITGUARD does not compete with operational SSA services or monolithic astrodynamics suites; it reuses proven building blocks and occupies the **transparent, benchmark-validated Python reference implementation** niche.

| Tool / Service | Maintainer & Status | License / Access | Core Capabilities | Relationship to ORBITGUARD |
|---|---|---|---|---|
| **CelesTrak SOCRATES Plus** (<https://celestrak.org/SOCRATES/>) | T.S. Kelso / CelesTrak. **Active.** | Free public web & CSV (closed backend). | Full-catalog SGP4 screening (3×/day, 7 d, 5 km) + Alfano Max $P_c$. | **Tier-3 validation oracle.** Closed web service; OrbitGuard provides an open, local, reproducible counterpart. |
| **Space-Track** (<https://www.space-track.org/>) | USSPACECOM / 18th SDS. **Operational.** | Free account; full CDMs O/O-only. | Authoritative operational SP ephemerides, covariance, and CDMs. | Operational authority; supersedes any TLE/GP screener for real mission safety. |
| **TraCSS** (<https://space.commerce.gov/traffic-coordination-system-for-space-tracss/>) | U.S. Office of Space Commerce (NOAA). **Active rollout.** | Free civil/commercial service; Verification Dataset is **CC0-1.0**. | Civil space traffic coordination, CDMs, and public OCM verification dataset. | Operational civil STM service; dataset is a v1.5 benchmark target. |
| **OrbVeil** (<https://github.com/ncdrone/orbveil>) | Community (`ncdrone/orbveil`). **Active** (`pip install orbveil`). | Open-source. | Python SGP4 + KD-tree catalog screening, Foster/MC $P_c$, CDM parsing. | Closest Python prior art. OrbitGuard differentiates via `validate-socrates` benchmarking, SHA-256 snapshot provenance, and strict non-skipping guarantees. |
| **CASPY** (<https://github.com/ut-astria/caspy>) | UT Austin AstriaGraph. **Research / open-source.** | **GPL-3.0** | Ephemeris screening (CCSDS OEM input $\to$ CDM output) built on `orbdetpy`. | Covers OEM-to-CDM workflows rather than CelesTrak GP/OMM SGP4 screening. |
| **NASA CARA Analysis Tools** (<https://github.com/nasa/CARA_Analysis_Tools>) | NASA Goddard CARA. **Active.** | **NOSA** (MATLAB). | Reference 2D/3D/MC $P_c$ and covariance analysis SDK + test cases. | No official Python port; primary mathematical oracle for a potential **v2.0** `risk.py`. |
| **`python-sgp4`** (<https://pypi.org/project/sgp4/>) | Brandon Rhodes. **Active.** | **MIT** | Compiled C++ Vallado SGP4, `omm.parse_csv`, `omm.initialize`, `SatrecArray`, `jday_datetime`. | **Core v1.0 runtime dependency** (wrapped in `propagator.py`). |
| **`SatKit`** (<https://satkit.dev/>) | Steven Michael. **Active** (Rust + PyO3 Python wheels). | **MIT / Apache-2.0** | Fast SGP4/OMM, high-precision numerical propagator (EGM2008, NRLMSISE-00, SRP, STM), ITRF/GCRF/TEME transforms. | Not required in v1.0; strong candidate propagator for **v2.5** manoeuvre trade studies. |
| **Orekit 13 / `orekit_jpype`** (<https://www.orekit.org/>) | CS GROUP / Orekit community. **Active** (v13, Java + JPype). | **Apache-2.0** | Flight-proven SGP4, numerical propagation, OD (BLS/EKF), SSA 2D $P_c$ (`Chan1997`, `Patera2005`, `Alfano2005`, `Laas2015`), CCSDS parsers. | Industry-standard Java/Python suite; optional independent SGP4 cross-check, not a v1.0 runtime dependency. |
| **`poliastro` $\to$ `hapsira`** (<https://github.com/poliastro/poliastro>, <https://github.com/hapsira/hapsira>) | `poliastro` **archived Oct 14, 2023** (read-only, v0.17.0); **`hapsira`** is the active fork. | **MIT** | Pure-Python interactive orbital mechanics (two-body, Lambert, plotting). | Not designed for TLE/GP catalog screening; do not depend on archived `poliastro`. |

---

## 3. Authoritative Technical & Academic References

### 3.1 Astrodynamics & Conjunction Screening Literature

1. **Vallado, D. A., Crawford, P., Hujsak, R., & Kelso, T. S. (2006).** *"Revisiting Spacetrack Report #3."* AIAA/AAS Astrodynamics Specialist Conference, AIAA 2006-6753, Keystone, CO.  
   - Reference SGP4/SDP4 formulation, WGS-72 constants, error codes, and the 33-satellite `SGP4-VER.TLE` verification suite.  
   - URL: <https://celestrak.org/publications/AIAA/2006-6753/>
2. **Hoots, F. R., Crawford, L. L., & Roehrich, R. L. (1984).** *"An Analytic Method to Determine Future Close Approaches Between Satellites."* *Celestial Mechanics*, 33(2), 143–158.  
   - Foundational apogee/perigee shell pre-filter and analytical close-approach screening methodology used in Stage 0.  
   - DOI: <https://doi.org/10.1007/BF01234152>
3. **Kelso, T. S. (2007).** *"Validation of SGP4 and IS-GPS-200D Against GPS Precision Ephemerides."* 17th AAS/AIAA Space Flight Mechanics Conference, AAS 07-127, Sedona, AZ.  
   - Empirical quantification of SGP4/TLE accuracy limits and absence of covariance in public GP data.  
   - URL: <https://celestrak.org/publications/AAS/07-127/>
4. **Foster, J. L., & Estes, H. S. (1992).** *"A Parametric Analysis of Orbital Debris Collision Probability and Maneuver Rate for Space Vehicles."* NASA/JSC-25898. *(Reference for v2.0 2D $P_c$.)*
5. **Alfano, S. (2005).** *"Relating Position Uncertainty to Maximum Conjunction Probability."* *Journal of the Astronautical Sciences*, 53(2), 193–205. *(Basis of SOCRATES Maximum $P_c$ and Dilution Threshold; reference for v2.0.)*

### 3.2 CCSDS Standards

6. **CCSDS 508.0-B-1 (2013).** *Conjunction Data Message (CDM) — Blue Book.* Consultative Committee for Space Data Systems.  
   - Basis for ORBITGUARD's CDM-inspired JSON/CSV output schema (with explicit `_KM`/`_KMS` suffixes to distinguish from strict CCSDS `m`/`m/s` units).  
   - URL: <https://public.ccsds.org/Pubs/508x0b1e2c2.pdf>
7. **CCSDS 502.0-B-3 (2023).** *Orbit Data Messages (ODM) — Blue Book.* Consultative Committee for Space Data Systems.  
   - Defines Orbit Mean-Elements Message (**OMM**), Orbit Ephemeris Message (**OEM**), and Orbit Comprehensive Message (**OCM**).  
   - URL: <https://public.ccsds.org/Pubs/502x0b3e2tc11.pdf>

### 3.3 Core Software Libraries

| Library | Role in ORBITGUARD | Documentation URL |
|---|---|---|
| **`python-sgp4`** | Compiled C++ Vallado SGP4, `omm`, `SatrecArray`, `jday_datetime` | <https://pypi.org/project/sgp4/> |
| **NumPy** | Vectorized state arrays, TEME relative vectors, RIC basis | <https://numpy.org/doc/> |
| **SciPy** | `scipy.spatial.cKDTree`, `scipy.optimize.brentq`, `minimize_scalar` | <https://docs.scipy.org/doc/scipy/> |
| **Pydantic v2** | OMM record validation, `ScreeningConfig`, `ConjunctionCandidate` | <https://docs.pydantic.dev/latest/> |
| **`requests-cache`** | SQLite HTTP cache enforcing CelesTrak's 2-hour TTL | <https://requests-cache.readthedocs.io/> |
| **Pandas** | Flat CSV export and SOCRATES table reconciliation | <https://pandas.pydata.org/docs/> |
| **Typer** | CLI (`fetch`, `screen`, `plot`, `validate-socrates`) | <https://typer.tiangolo.com/> |
| **Plotly** | Standalone interactive HTML encounter plots | <https://plotly.com/python/> |
| **pytest & Hypothesis** | Offline unit/validation tests and property-based invariants | <https://docs.pytest.org/> \| <https://hypothesis.readthedocs.io/> |

---

## 4. Grounded Future Plans (Post-v1.0)

Every post-v1.0 extension below is intentionally self-contained and preserves the v1.0 module boundaries (`Propagator` protocol, `models.py`, `screening.py`, `reporting.py`) without rewriting core code.

### v1.1 — Live 3D Orbital Globe Web UI (GitHub Pages)
- **Scope:** Add a zero-server static `web/` frontend built with **CesiumJS** (or **Three.js**) + **`satellite.js`** (client-side 60 FPS SGP4 orbit rendering) + Plotly $d(t)$ charts, deployed to **GitHub Pages**.
- **Automatic Live Catalog Updates:** A scheduled GitHub Actions cron workflow (every 6 hours) runs `orbitguard fetch` → `orbitguard screen` and publishes static `catalog.json` + `conjunctions.json`. Newly launched satellites in CelesTrak's `active` / `last-30-days` groups appear automatically with **\$0 hosting**, no backend server, no database, and zero visitor hits on CelesTrak.
- **Payoff:** Turns the validated Python engine into a live, clickable 3D orbital catalog & conjunction inspector (click any candidate to fly the camera to TCA and inspect miss distance, relative speed, and RIC geometry).

### v1.5 — Optional Ephemeris Mode (TraCSS Benchmark)
- **Scope:** Add an `OCMPropagator` implementing the existing `Propagator` protocol, backed by `ccsds-ndm-py` (<https://pypi.org/project/ccsds-ndm-py/>) for CCSDS OCM parsing and polynomial Lagrange/Hermite state interpolation.
- **Payoff:** Enables running `screening.py` directly against the public CC0-1.0 **NOAA/OSC TraCSS Conjunction Assessment Verification Dataset** (`AerospaceIVVDataset_20251009a.tar.gz`) and scoring recall/TCA accuracy against the official spherical screening answer key.

### v2.0 — Collision Probability Engine (`risk.py`)
- **Scope:** Add a single `risk.py` module implementing a pure-Python **2D short-term encounter $P_c$** engine (Foster 1992 encounter-plane quadrature + Alfano 2005 Maximum $P_c$ and dilution diagnostics) operating on public or synthetic CCSDS CDMs (parsed via `ccsds-ndm-py`).
- **Validation Oracles:**
  - **NASA CARA Analysis Tools** MATLAB 2D $P_c$ test vectors (<https://github.com/nasa/CARA_Analysis_Tools>) — fills a genuine gap because NASA CARA provides no official Python port.
  - **ESA Kelvins Collision Avoidance Challenge** public CDM dataset (<https://doi.org/10.5281/zenodo.4463683>).
- **Constraint:** Never compute operational $P_c$ from raw TLEs without explicit covariance; for GP/OMM inputs, only Alfano's upper-bound $P_{\max}$ (with explicit dilution warnings) is mathematically defensible.

### v2.5 — Optional Academic Extension: Impulsive-$\Delta v$ Trade Study
- **Scope:** Given a v2.0 CDM encounter, apply an impulsive burn $\Delta\mathbf{v}$ in the primary's RTN/RIC frame at lead time $t_{\text{TCA}} - \Delta t_{\text{lead}}$ (e.g., 0.5–3 orbits prior), propagate via `satkit` (numerical) or linearized Keplerian/Clohessy–Wiltshire dynamics, and plot post-manoeuvre miss distance and $P_c$ vs. $\|\Delta\mathbf{v}\|$.
- **Constraint:** Strictly an academic sensitivity study — excludes finite-burn thrust constraints, mission-keeping budgets, and secondary-conjunction re-screening.

### Permanently Out of Scope

| Excluded Capability | Why It Does Not Belong in ORBITGUARD |
|---|---|
| **Orbit Determination (BLS / EKF from tracking observations)** | Separate engineering discipline requiring full high-fidelity force models (geopotential, NRLMSISE-00 drag, SRP), State Transition Matrices, IERS EOPs, and station geodetics—not SGP4. Already solved at flight-proven quality by **Orekit 13** (<https://www.orekit.org/>), **NASA GMAT** (<https://sourceforge.net/projects/gmat/>), and **SatKit** (<https://satkit.dev/>). |
| **Operational SSA / STM Services** | Requires 40,000–100,000+ object SP catalogs, calibrated sensor networks, and real covariance. Provided free to civil/commercial operators by **Space-Track** and **TraCSS**. |
| **Machine Learning / Debris Population Modelling** | Manoeuvre detection, CDM time-series forecasting, and long-term debris environment modelling are independent research programs already covered by **ESA DRAMA / MASTER** (<https://sdup.esoc.esa.int/>) and **Kessler** (<https://github.com/kesslerlib/kessler>). |
