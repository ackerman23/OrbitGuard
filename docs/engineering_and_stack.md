# ORBITGUARD v1.0 — Engineering Standards & Stack Architecture

This document defines how ORBITGUARD v1.0 wraps third-party libraries behind thin, testable boundaries and sets the concrete engineering standards (packaging, static checks, error handling, offline testing, and provenance) that govern the codebase. It is derived directly from [`description.md`](../description.md).

---

## 1. Architecture & Dependency Boundary Rules

ORBITGUARD uses a flat **7-module** package under `src/orbitguard/` with a strict one-way dependency DAG:

```text
models.py  <--  catalog.py, propagator.py  <--  screening.py  <--  reporting.py, plotting.py  <--  cli.py
```

**Core boundary rule:** Third-party libraries are confined to the single module that owns their responsibility. No `sgp4.api.Satrec`, `requests.Response`, `scipy.spatial.cKDTree`, `pandas.DataFrame`, or `plotly.graph_objects.Figure` leaks into unrelated modules. Inter-module data passes exclusively as typed Pydantic models (`models.py`) or plain NumPy `float64` arrays.

---

## 2. Stack Wrapping: Module-by-Module Interfaces

### 2.1 `models.py` — Domain Schemas & Config (`pydantic` v2, `pydantic-settings`)
Owns all validated data contracts and runtime configuration (5 small models). Pure validated data containers: no I/O, no HTTP, no SGP4 calls.

- **`OMMRecord`:** Single shared blueprint for every satellite in a catalog (`list[OMMRecord]`), pinned directly to the CCSDS 502.0-B-3 OMM / CelesTrak GP schema and `sgp4.omm.initialize()`'s 15 required fields (`extra="ignore"` so future informational columns never break parsing). Validates `0.0 <= ECCENTRICITY < 1.0`, `0.0 <= INCLINATION <= 180.0`, `MEAN_MOTION > 0.0`, angles in `[0, 360)`, valid UTC ISO-8601 `EPOCH`, and `NORAD_CAT_ID` coerced to unbounded `str` (required since 5-digit NORAD catalog numbers were exhausted on **July 11, 2026**). Exposes three pure helper methods: `element_age_days(ref_time)`, `is_stale(ref_time, max_days=7.0)`, and `to_sgp4_dict()`.
- **`ScreeningConfig(BaseSettings)`:** Loads `[t_start, t_end]` (`t_end > t_start`), `coarse_step_s` (default `30.0`), `threshold_km` (default `5.0`), `max_element_age_days` (default `7.0`), `v_rel_max_kms` (default `16.0` LEO / `22.0` GTO), `curv_margin_km` (default `15.0`), and `shell_margin_km` (default `50.0`) from CLI flags, environment variables (`ORBITGUARD_*`), or config files. Exposes computed property `coarse_radius_km` and canonical `config_sha256()`.
- **`ObjectSummary`:** Lightweight satellite snapshot embedded as `OBJECT1` and `OBJECT2` inside each `ConjunctionCandidate` (`OBJECT_DESIGNATOR`, `OBJECT_NAME`, `INTERNATIONAL_DESIGNATOR`, `EPOCH`, `ELEMENT_AGE_DAYS`, `STALE_WARNING`).
- **`SnapshotManifest`:** Captures `source_url`, `fetched_utc`, `format`, `sha256`, `record_count`, `http_etag`, and `orbitguard_version`.
- **`ConjunctionCandidate`:** Emits CCSDS 508.0-B-1–inspired fields with explicit `_KM` / `_KMS` unit suffixes (`MISS_DISTANCE_KM`, `RELATIVE_SPEED_KMS`, `RELATIVE_POSITION_TEME_KM`, `RELATIVE_VELOCITY_TEME_KMS`, `RELATIVE_POSITION_RIC_KM`), `OBJECT1`, `OBJECT2`, `INPUT_CATALOG_SHA256`, `CONFIG_SHA256`, and `OPERATIONAL_STATUS: Literal["NON_OPERATIONAL_SCREENING_CANDIDATE"]`.

### 2.2 `catalog.py` — CelesTrak Client & Immutable Snapshots (`requests-cache`)
Isolates all network access, caching, and file I/O for orbital catalogs.

- **Rate-limit compliant HTTP client:** Uses `requests_cache.CachedSession(cache_name="data/cache/celestrak", backend="sqlite", expire_after=timedelta(hours=2))` to respect CelesTrak's 2-hour GP update cadence. Sends `User-Agent: OrbitGuard/1.0 (+<repo-url>)` and `Accept-Encoding: gzip`.
- **Hard abort on non-200:** Any HTTP `403`, `429`, or non-200 status immediately raises `CatalogFetchError` with **zero automatic retries** (retrying triggers CelesTrak's automated ~2-hour IP firewall ban).
- **Immutable snapshots:** `fetch_snapshot(group, fmt="json")` writes exact unmodified response bytes to `data/snapshots/<YYYYMMDDTHHMMSSZ>_<group>/raw.<ext>` plus `manifest.json` containing the SHA-256 hash. Disposable HTTP cache (`data/cache/`) is strictly separated from reproducible experiment snapshots (`data/snapshots/`).
- **OMM loading:** Supports OMM **JSON** (primary, `json.loads()`) and OMM **CSV** (secondary, stdlib `csv.DictReader`—keeping `sgp4` 100% isolated inside `propagator.py`), validating every row through `OMMRecord`. Invalid records are logged and collected into a structured rejection summary rather than crashing silently. Legacy TLE parsing is exposed **only** as a test-fixture helper for Vallado's `SGP4-VER.TLE`.

### 2.3 `propagator.py` — Pluggable Propagation (`python-sgp4`)
Wraps `python-sgp4` behind a minimal `typing.Protocol` so `screening.py` never imports `sgp4` directly. This also resolves the Stage A synthetic-test trap (SGP4 takes Brouwer mean elements with $J_2$–$J_4$/drag, not osculating Cartesian states) by letting Stage A tests inject an exact `AnalyticalPropagator`.

```python
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int32]

@dataclass(frozen=True, slots=True)
class GridState:
    """TEME positions (km), velocities (km/s), and error codes on a coarse grid."""
    r: FloatArray       # shape (N, T, 3)
    v: FloatArray       # shape (N, T, 3)
    errors: IntArray    # shape (N, T), 0 = OK

@dataclass(frozen=True, slots=True)
class PairState:
    """TEME state vectors (km, km/s) and error codes for one pair at a single instant."""
    r_a: FloatArray     # shape (3,)
    v_a: FloatArray     # shape (3,)
    r_b: FloatArray     # shape (3,)
    v_b: FloatArray     # shape (3,)
    err_a: int
    err_b: int

class Propagator(Protocol):
    """Minimal propagation interface consumed by screening.py."""

    @property
    def num_objects(self) -> int: ...

    def propagate_grid(self, t0: datetime, offsets_s: FloatArray) -> GridState:
        """Propagate all N objects onto coarse grid t0 + offsets_s (Stage 1 cKDTree)."""
        ...

    def propagate_pair(
        self, idx_a: int, idx_b: int, t0: datetime, offset_s: float
    ) -> PairState:
        """Propagate pair (idx_a, idx_b) at exact instant t0 + offset_s (Stage 2 brentq)."""
        ...
```

- **`SGP4Propagator` internals:**
  - Initializes each `Satrec` via `sgp4.omm.initialize(sat, fields)` locked to **WGS-72** (`WGS72`). Rejects any record where `sat.error != 0` at initialization.
  - Builds a compiled C++ `SatrecArray` for vectorized `propagate_grid` evaluation.
  - Converts `t0` once at the boundary via `sgp4.conveniences.jday_datetime(t0)` into `(jd0, fr0)` and computes inner-loop timestamps via `fr0 + offset_s / 86400.0` (avoiding `datetime` overhead while respecting `python-sgp4`'s **~20.1 µs** split-JD precision floor).
  - Returns the raw SGP4 error array `errors` (`0` = OK; `1–6` = decayed/invalid) so `screening.py` excludes errored states instead of propagating `NaN`s.

### 2.4 `screening.py` — Multi-Stage Screening & TCA Refinement (`numpy`, `scipy`)
Pure numerical engine; depends **only** on `models.py`, `propagator.py`, `numpy`, and `scipy`.

- **Stage 0 (Hoots shell filter):** Vectorized apogee/perigee radius bounds from `OMMRecord` (`mean_motion`, `eccentricity`) reject non-overlapping altitude shells before propagation.
- **Stage 1 (Per-epoch spatial index):** Iterates over coarse grid indices $k = 0 \dots T-1$ calling `scipy.spatial.cKDTree(R[:, k, :]).query_pairs(r=R_coarse, output_type="ndarray")`. Never allocates an `(N, N, T, 3)` 4D broadcast array (which would consume 19.35 GB for $N=200, T=20{,}161$).
- **Stage 2 (Root-finding TCA & RIC):** Solves $f(t) = \mathbf{r}_{\text{rel}}(t)\cdot\mathbf{v}_{\text{rel}}(t) = 0$ via `scipy.optimize.brentq(..., xtol=1e-4)` on live `propagate_pair` calls whenever $f(t_k) < 0 < f(t_{k+1})$, falling back to `scipy.optimize.minimize_scalar(..., method="bounded", options={"xatol": 1e-4})` on $d^2(t)$. Checks window boundaries ($t_{\text{start}}, t_{\text{end}}$), deduplicates grid-boundary hits within `1e-2` s, and computes primary-frame **RIC** vectors at TCA.

### 2.5 `reporting.py`, `plotting.py`, and `cli.py`
- **`reporting.py` (`pandas`, `json`, `csv`):** Serializes `list[ConjunctionCandidate]` to CDM-inspired JSON and flat CSV, computes run summaries (object count, pairs filtered, candidates, propagation calls, wall-clock seconds, peak RSS via `resource.getrusage`), and implements `reconcile_socrates(candidates, socrates_csv_path)` for `validate-socrates`.
- **`plotting.py` (`plotly`):** Consumes `ConjunctionCandidate` + `Propagator` to write standalone HTML figures (relative separation $d(t)$ around TCA with threshold line, plus 3D TEME/RIC encounter geometry). Never imported by `screening.py`.
- **`cli.py` (`typer`):** Thin orchestration layer exposing four commands:
  - `orbitguard fetch --group <name> [--format json|csv]`
  - `orbitguard screen --snapshot <dir> [--start ... --end ... --step 30 --threshold 5.0 --out <dir>]`
  - `orbitguard plot --results <json> --snapshot <dir> --pair <id1,id2> --out <html|dir>`
  - `orbitguard validate-socrates --results <json> --socrates-csv <csv> [--out <json>]`

### 2.6 Explicitly Excluded Libraries (v1.0)
- **`astropy`:** Excluded from v1.0 runtime. All v1.0 states stay in SGP4's native TEME frame where Euclidean norms are frame-invariant. `astropy.time.Time` adds ~100–500 µs/call overhead (vs. ~1 µs for `jday_datetime` + float offset) plus IERS table dependencies with zero v1.0 benefit.
- **`Skyfield`:** Excluded from v1.0 runtime. Skyfield wraps `python-sgp4`'s exact same C++ engine underneath—using both duplicates functionality without providing an independent SGP4 propagator.

---

## 3. Production-Level Engineering Standards

### 3.1 Repository & Packaging (`pyproject.toml`)
- **Layout:** Standard `src/` layout (`src/orbitguard/`) so tests always import the installed package rather than accidental working-directory paths.
- **Python version:** `requires-python = ">=3.11"` (native `datetime.UTC`, `tomllib`, modern typing).
- **Dependency hygiene:** Pin compatible upper bounds in `pyproject.toml` (e.g., `sgp4>=2.23,<3`, `pydantic>=2.7,<3`, `scipy>=1.13,<2`, `numpy>=1.26,<3`, `requests-cache>=1.2,<2`, `typer>=0.12,<1`, `pandas>=2.2,<3`, `plotly>=5.22,<6`) and commit a lockfile (`uv.lock` or `requirements-lock.txt`) for reproducible builds. Separate dev tools into `[project.optional-dependencies] dev = ["pytest", "hypothesis", "ruff", "mypy", "pytest-socket"]`.
- **Console entry point:** `[project.scripts] orbitguard = "orbitguard.cli:app"`.

### 3.2 Automated Code Quality Gates
Every commit / pull request must pass all four local and CI checks:
1. **Lint & formatting:** `ruff check src tests` and `ruff format --check src tests` (line length 100, import sorting, bugbear, pyupgrade rules enabled).
2. **Strict static typing:** `mypy --strict src/orbitguard` with Pydantic plugin enabled. Every public function signature carries explicit parameter and return types.
3. **One-way DAG enforcement test:** A dedicated unit test (`tests/unit/test_architecture.py`) parses the AST of `src/orbitguard/screening.py` and `src/orbitguard/propagator.py` and asserts **zero** imports of `requests`, `requests_cache`, `plotly`, `typer`, or `pandas` (enforcing NFR-06).
4. **Test suite:** `pytest --disable-socket` (enforcing NFR-05).

### 3.3 Error Handling & Logging
- **Typed exception hierarchy** (in `models.py`):
  - `OrbitGuardError` (base)
    - `CatalogFetchError` (HTTP 403/429/non-200, network failure)
    - `CatalogValidationError` (malformed snapshot or zero valid OMM records)
    - `PropagationError` (invalid SGP4 initialization or unrecoverable propagation failure)
    - `ScreeningError` (invalid time window or solver failure)
- **No bare `except:` or swallowed errors:** Every caught exception must be typed, logged with context (`norad_cat_id`, `epoch`, `error_code`, or `url`), and either re-raised or explicitly recorded in the run summary's `skipped_records` / `propagation_errors` count.
- **Structured logging:** Use Python's standard `logging` module configured once in `cli.py` (`--verbose` / `--quiet`), never `print()` inside library modules.

### 3.4 Testing Standards & CI Workflow
- **100% offline test suite:** All `pytest` runs execute with `--disable-socket` (via `pytest-socket`). `catalog.py` HTTP tests mock `CachedSession.get` (covering 200 JSON, 200 CSV, 403 abort, 429 abort, and cache-hit behavior).
- **Frozen fixtures (`tests/fixtures/`):** Small curated OMM JSON & CSV snapshots (including 6-digit `NORAD_CAT_ID`s), Vallado `SGP4-VER.TLE` + `tcppver.out` (33 satellites), and a frozen SOCRATES Plus CSV + matched GP subset.
- **Property-based tests (`hypothesis`):** Verify pair symmetry (`screen(A, B) == screen(B, A)`), coarse-step invariance ($\Delta t = 10\text{ s}$ vs. $30\text{ s}$ vs. $60\text{ s}$), and zero false negatives across randomized crossing angles and mid-step TCA offsets.
- **CI pipeline (`.github/workflows/ci.yml`):** Runs on push and PR on Python 3.11 and 3.12: install $\to$ `ruff check` & `ruff format --check` $\to$ `mypy --strict` $\to$ `pytest --disable-socket`.

### 3.5 Reproducibility & Release Discipline
- **Provenance contract:** Every screening output embeds `SCHEMA_VERSION`, `OPERATIONAL_STATUS: "NON_OPERATIONAL_SCREENING_CANDIDATE"`, `INPUT_CATALOG_SHA256`, `CONFIG_SHA256`, and `orbitguard_version`. Re-running `orbitguard screen` on the same snapshot and config must produce bit-for-bit identical numerical fields (`TCA`, `MISS_DISTANCE_KM`, `RELATIVE_SPEED_KMS`).
- **Versioning & releases:** Follow Semantic Versioning (`v1.0.0`), tag releases in Git only when all 7 Definition of Done criteria pass, and maintain a concise `CHANGELOG.md`.
