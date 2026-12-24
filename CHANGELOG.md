# Changelog

All notable changes to ORBITGUARD are documented in this file.

## [1.1.0] - 2026-12-24

### Fixed
- **Alfano `Pc_max` upper bound (`risk.py`, `screening.py`):** Replaced the default isotropic (`aspect_ratio=1.0`) upper bound with the exact closed-form unbounded 1D Alfano maximum over all 2D PSD covariance ellipses (`sigma* = sqrt(2 * d * R / ln((d + R)/(d - R)))`), fixing a 65.9× underestimation on high-aspect-ratio encounters while preserving explicit finite `aspect_ratio` support.
- **`EME2000 -> TEME` frame rotation (`propagator.py`, `web/src/lib/oemParser.ts`):** Corrected the Equation-of-the-Equinoxes rotation sign (`+EqE` passive rotation) and replaced the frozen segment-midpoint matrix with per-epoch vectorized rotation matrices.
- **OEM/OCM covariance wiring (`propagator.py`, `screening.py`, `cli.py`):** Wired parsed CCSDS OEM/OCM covariance blocks (with TEME, EME2000, and RIC/RTN frame rotation + PSD cleanup) into `build_conjunction_candidates` to compute real 2D B-plane `COLLISION_PROBABILITY`.
- **Ephemeris interpolation stability (`propagator.py`):** Replaced monomial Vandermonde solves with Newton divided-difference Hermite and barycentric Lagrange evaluation + derivatives.
- **OCM covariance block attachment (`ephemeris.py`):** Matched `COV` blocks to trajectory segments by `COV_BASIS_ID` / `TRAJ_ID` or epoch span instead of attaching all blocks to `raw_segments[0]`.
- **OMM `MEAN_ELEMENT_THEORY` validation (`models.py`):** Reject non-SGP4 mean-element theories (such as `DSST` or `SGP4-XP`) loudly on ingestion.
- **CLI watchlist validation (`cli.py`):** Replaced lenient line-splitting with strict `.json` / `.yaml` / `.txt` parsing that rejects unknown keys and non-numeric tokens.
- **Web math parity & WebGL stability (`web/src/`):** Replaced the 8×24 polar grid in `cdmParser.ts` and `RicEncounterView.tsx` with principal-axis `erfc` + 32-point Gauss-Legendre quadrature (`bplanePc.ts`), aligned `sgp4Worker.ts` to WGS-72 `mu = 398600.8`, added post-burn `Pc_max` to `maneuverTrade.ts`, fixed CDM RTN/TEME field labeling, fixed 3D hover/click raycasting bounding spheres, fixed dossier links (CelesTrak SATCAT table, N2YO, Wikipedia), and decoupled shard loading from WebGL renderer teardown in `OrbitalGlobe.tsx`.

### Added
- Root `LICENSE` (MIT), `SECURITY.md`, `CONTRIBUTING.md`, and `CHANGELOG.md`.
- Unified package version (`1.1.0`) across Python (`pyproject.toml`, `orbitguard.__version__`) and `web/package.json`.
- Honest relabeling of `tests/fixtures/socrates_30sat_fixture.csv` as a synthetic schema-matched verification fixture.

## [1.0.0] - 2026-12-22

### Added
- Core 9-module Python screening engine (`SGP4Propagator`, `EphemerisPropagator`, `CompositePropagator`, Hoots + `cKDTree` + `brentq` 3-stage screening, 2D B-plane $P_c$ & CW maneuver trade study, CLI, Plotly HTML reports).
- Static 3D Web Observatory (`web/`) with 17k+ columnar regime shards, pass predictor, mission dossier, sky analytics, client-side CCSDS CDM & OEM inspection, and 2-hour GitHub Pages refresh.
