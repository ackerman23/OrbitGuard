"""CelesTrak OMM JSON/CSV acquisition, 2-hour SQLite caching, and immutable SHA-256 snapshots."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol
from urllib.parse import quote

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from orbitguard import __version__
from orbitguard.models import ManeuverJump, OMMRecord, SnapshotManifest

if TYPE_CHECKING:
    import requests_cache

logger = logging.getLogger(__name__)

CELESTRAK_GP_BASE_URL = "https://celestrak.org/NORAD/elements/gp.php"
IERS_FINALS2000A_URL = "https://datacenter.iers.org/data/9/finals2000A.all"
DEFAULT_CACHE_TTL_HOURS = 2.0
DEFAULT_USER_AGENT = f"OrbitGuard/{__version__} (+https://github.com/ackerman23/OrbitGuard)"
DEFAULT_MANEUVER_DELTA_A_KM = 0.5
DEFAULT_MANEUVER_DELTA_N_REV_DAY = 0.001
DEFAULT_MAX_CATALOG_BYTES = 100 * 1024 * 1024  # 100 MiB safety cap
DEFAULT_MAX_CATALOG_RECORDS = 250_000

CatalogFormat = Literal["json", "csv"]


class CatalogFetchError(RuntimeError):
    """Raised when fetching orbital elements from CelesTrak fails or returns non-200."""

    def __init__(self, message: str, *, url: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.url = url
        self.status_code = status_code


class SnapshotLoadError(ValueError):
    """Raised when a local snapshot directory or file is missing, unreadable, or corrupted."""


class _HTTPResponse(Protocol):
    @property
    def status_code(self) -> int: ...

    @property
    def content(self) -> bytes: ...

    @property
    def headers(self) -> Mapping[str, str]: ...


class _HTTPSession(Protocol):
    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> _HTTPResponse: ...


@dataclass(frozen=True, slots=True)
class CatalogLoadResult:
    """Result of parsing/loading a CelesTrak OMM catalog with validation & stale diagnostics."""

    records: list[OMMRecord]
    raw_sha256: str
    manifest: SnapshotManifest | None = None
    rejected_count: int = 0
    rejected_reasons: tuple[str, ...] = ()
    stale_count: int = 0


@dataclass(frozen=True, slots=True)
class ColumnarCatalog:
    """Batch NumPy columnar OMM representation bypassing per-row Pydantic validation."""

    norad_ids: tuple[str, ...]
    object_names: tuple[str, ...]
    epoch_jd: NDArray[np.float64]
    epoch_fr: NDArray[np.float64]
    mean_motion: NDArray[np.float64]
    eccentricity: NDArray[np.float64]
    inclination: NDArray[np.float64]
    raan: NDArray[np.float64]
    argp: NDArray[np.float64]
    mean_anomaly: NDArray[np.float64]
    bstar: NDArray[np.float64]
    mean_motion_dot: NDArray[np.float64]
    mean_motion_ddot: NDArray[np.float64]
    raw_sha256: str
    rejected_count: int = 0

    def __len__(self) -> int:
        return len(self.norad_ids)


def _iso_to_split_jd(epoch_str: str) -> tuple[float, float]:
    """Convert an ISO-8601 UTC string to split Julian Date (jd, fr) without sgp4."""
    dt = datetime.fromisoformat(epoch_str.strip().replace("Z", "+00:00"))
    dt_utc = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    y, m, d = dt_utc.year, dt_utc.month, dt_utc.day
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4
    jd = float(int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + d + b - 1524.5)
    sec_of_day = (
        dt_utc.hour * 3600.0 + dt_utc.minute * 60.0 + dt_utc.second + dt_utc.microsecond * 1e-6
    )
    return jd, sec_of_day / 86400.0


def parse_omm_arrays(
    raw_bytes: bytes,
    fmt: CatalogFormat,
    *,
    max_bytes: int = DEFAULT_MAX_CATALOG_BYTES,
    max_records: int = DEFAULT_MAX_CATALOG_RECORDS,
) -> ColumnarCatalog:
    """Fast batch NumPy ingestion of OMM JSON/CSV bytes bypassing per-row Pydantic overhead."""
    if len(raw_bytes) > max_bytes:
        msg = f"Catalog payload size {len(raw_bytes)} bytes exceeds limit of {max_bytes} bytes"
        raise SnapshotLoadError(msg)

    digest = sha256_bytes(raw_bytes)
    text = raw_bytes.decode("utf-8-sig")

    raw_rows: list[object]
    if fmt == "json":
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError as exc:
            msg = f"Invalid OMM JSON payload: {exc}"
            raise SnapshotLoadError(msg) from exc
        if not isinstance(decoded, list):
            msg = "Expected OMM JSON payload to be a JSON array of records"
            raise SnapshotLoadError(msg)
        if len(decoded) > max_records:
            msg = f"Catalog record count {len(decoded)} exceeds limit of {max_records}"
            raise SnapshotLoadError(msg)
        raw_rows = decoded
    elif fmt == "csv":
        reader = csv.DictReader(io.StringIO(text))
        if reader.fieldnames is None:
            msg = "Empty or headerless OMM CSV payload"
            raise SnapshotLoadError(msg)
        raw_rows = []
        for csv_row in reader:
            if len(raw_rows) >= max_records:
                msg = f"Catalog CSV row count exceeds limit of {max_records}"
                raise SnapshotLoadError(msg)
            raw_rows.append(dict(csv_row))
    else:
        msg = f"Unsupported OMM format: {fmt!r}"
        raise ValueError(msg)

    n_raw = len(raw_rows)
    norad_ids: list[str] = []
    object_names: list[str] = []
    epoch_jd = np.empty(n_raw, dtype=np.float64)
    epoch_fr = np.empty(n_raw, dtype=np.float64)
    mean_motion = np.empty(n_raw, dtype=np.float64)
    eccentricity = np.empty(n_raw, dtype=np.float64)
    inclination = np.empty(n_raw, dtype=np.float64)
    raan = np.empty(n_raw, dtype=np.float64)
    argp = np.empty(n_raw, dtype=np.float64)
    mean_anomaly = np.empty(n_raw, dtype=np.float64)
    bstar = np.empty(n_raw, dtype=np.float64)
    ndot = np.empty(n_raw, dtype=np.float64)
    nddot = np.empty(n_raw, dtype=np.float64)

    k = 0
    rejected = 0
    for row in raw_rows:
        if not isinstance(row, dict):
            rejected += 1
            continue
        try:
            theory = row.get("MEAN_ELEMENT_THEORY")
            if (
                isinstance(theory, str)
                and theory.strip()
                and theory.strip().upper() not in {"SGP4", "SGP/SGP4"}
            ):
                rejected += 1
                continue
            nid_raw = row["NORAD_CAT_ID"]
            if isinstance(nid_raw, bool):
                rejected += 1
                continue
            nid = str(nid_raw).strip()
            if not nid.isdigit() or int(nid) <= 0:
                rejected += 1
                continue
            name = str(row["OBJECT_NAME"]).strip()
            if not name:
                rejected += 1
                continue
            mm = float(row["MEAN_MOTION"])
            ecc = float(row["ECCENTRICITY"])
            inc = float(row["INCLINATION"])
            ra = float(row["RA_OF_ASC_NODE"])
            ap = float(row["ARG_OF_PERICENTER"])
            ma = float(row["MEAN_ANOMALY"])
            if not (mm > 0.0 and 0.0 <= ecc < 1.0 and 0.0 <= inc <= 180.0):
                rejected += 1
                continue
            jd_val, fr_val = _iso_to_split_jd(str(row["EPOCH"]))
            bs = float(row.get("BSTAR", 0.0) or 0.0)
            nd = float(row.get("MEAN_MOTION_DOT", 0.0) or 0.0)
            ndd = float(row.get("MEAN_MOTION_DDOT", 0.0) or 0.0)
        except (KeyError, TypeError, ValueError):
            rejected += 1
            continue

        norad_ids.append(nid)
        object_names.append(name)
        epoch_jd[k] = jd_val
        epoch_fr[k] = fr_val
        mean_motion[k] = mm
        eccentricity[k] = ecc
        inclination[k] = inc
        raan[k] = ra
        argp[k] = ap
        mean_anomaly[k] = ma
        bstar[k] = bs
        ndot[k] = nd
        nddot[k] = ndd
        k += 1

    return ColumnarCatalog(
        norad_ids=tuple(norad_ids),
        object_names=tuple(object_names),
        epoch_jd=epoch_jd[:k],
        epoch_fr=epoch_fr[:k],
        mean_motion=mean_motion[:k],
        eccentricity=eccentricity[:k],
        inclination=inclination[:k],
        raan=raan[:k],
        argp=argp[:k],
        mean_anomaly=mean_anomaly[:k],
        bstar=bstar[:k],
        mean_motion_dot=ndot[:k],
        mean_motion_ddot=nddot[:k],
        raw_sha256=digest,
        rejected_count=rejected,
    )


def build_celestrak_url(group: str, fmt: CatalogFormat = "json") -> str:
    """Build a CelesTrak GP query URL with uppercase query parameters."""
    cleaned_group = group.strip()
    if not cleaned_group:
        msg = "CelesTrak group name must be non-empty"
        raise ValueError(msg)
    if any(ch in cleaned_group for ch in ("&", "?", "#", "/", " ", "\n", "\r")):
        msg = f"Invalid CelesTrak group name: {group!r}"
        raise ValueError(msg)
    return f"{CELESTRAK_GP_BASE_URL}?GROUP={quote(cleaned_group, safe='-_')}&FORMAT={fmt}"


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase 64-char SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def create_cached_session(
    cache_path: Path = Path("data/cache/celestrak"),
    *,
    ttl_hours: float = DEFAULT_CACHE_TTL_HOURS,
) -> requests_cache.CachedSession:
    """Create a SQLite-backed CachedSession respecting CelesTrak's 2-hour GP update policy."""
    try:
        import requests_cache as rc
    except ImportError as exc:
        msg = "Live HTTP fetching requires optional extra: pip install orbitguard[fetch]"
        raise RuntimeError(msg) from exc
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    return rc.CachedSession(
        cache_name=str(cache_path),
        backend="sqlite",
        expire_after=timedelta(hours=ttl_hours),
        allowable_codes=(200,),
    )


def parse_omm_bytes(
    raw_bytes: bytes,
    fmt: CatalogFormat,
    *,
    ref_time: datetime | None = None,
    max_element_age_days: float = 7.0,
    max_bytes: int = DEFAULT_MAX_CATALOG_BYTES,
    max_records: int = DEFAULT_MAX_CATALOG_RECORDS,
) -> CatalogLoadResult:
    """Parse raw OMM JSON or CSV bytes into validated OMMRecord objects (sgp4-free)."""
    if len(raw_bytes) > max_bytes:
        msg = f"Catalog payload size {len(raw_bytes)} bytes exceeds limit of {max_bytes} bytes"
        raise SnapshotLoadError(msg)

    digest = sha256_bytes(raw_bytes)
    text = raw_bytes.decode("utf-8-sig")

    raw_rows: list[object]
    if fmt == "json":
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError as exc:
            msg = f"Invalid OMM JSON payload: {exc}"
            raise SnapshotLoadError(msg) from exc
        if not isinstance(decoded, list):
            msg = "Expected OMM JSON payload to be a JSON array of records"
            raise SnapshotLoadError(msg)
        if len(decoded) > max_records:
            msg = f"Catalog record count {len(decoded)} exceeds limit of {max_records}"
            raise SnapshotLoadError(msg)
        raw_rows = decoded
    elif fmt == "csv":
        reader = csv.DictReader(io.StringIO(text))
        if reader.fieldnames is None:
            msg = "Empty or headerless OMM CSV payload"
            raise SnapshotLoadError(msg)
        raw_rows = []
        for csv_row in reader:
            if len(raw_rows) >= max_records:
                msg = f"Catalog CSV row count exceeds limit of {max_records}"
                raise SnapshotLoadError(msg)
            raw_rows.append(dict(csv_row))
    else:
        msg = f"Unsupported OMM format: {fmt!r}"
        raise ValueError(msg)

    records: list[OMMRecord] = []
    rejected_reasons: list[str] = []
    for idx, row in enumerate(raw_rows):
        if not isinstance(row, dict):
            reason = f"row {idx}: expected object, got {type(row).__name__}"
            logger.warning("Skipping malformed OMM record (%s)", reason)
            rejected_reasons.append(reason)
            continue
        try:
            records.append(OMMRecord.model_validate(row))
        except ValidationError as exc:
            first_err = exc.errors()[0]
            loc = ".".join(str(part) for part in first_err.get("loc", ()))
            reason = f"row {idx} ({loc}): {first_err.get('msg', 'validation error')}"
            logger.warning("Skipping invalid OMM record (%s)", reason)
            rejected_reasons.append(reason)

    check_time = ref_time if ref_time is not None else datetime.now(UTC)
    stale_count = sum(1 for rec in records if rec.is_stale(check_time, max_element_age_days))
    if stale_count > 0:
        logger.warning(
            "%d of %d OMM records exceed max_element_age_days=%.1f relative to %s",
            stale_count,
            len(records),
            max_element_age_days,
            check_time.isoformat(),
        )

    return CatalogLoadResult(
        records=records,
        raw_sha256=digest,
        rejected_count=len(rejected_reasons),
        rejected_reasons=tuple(rejected_reasons),
        stale_count=stale_count,
    )


def fetch_snapshot(
    group: str,
    fmt: CatalogFormat = "json",
    *,
    snapshot_root: Path = Path("data/snapshots"),
    cache_path: Path = Path("data/cache/celestrak"),
    ttl_hours: float = DEFAULT_CACHE_TTL_HOURS,
    timeout_s: float = 30.0,
    session: _HTTPSession | None = None,
    now_utc: datetime | None = None,
) -> tuple[Path, SnapshotManifest]:
    """Fetch a CelesTrak GP group and write an immutable raw file + SHA-256 manifest.

    Enforces a single request with zero automatic retries: HTTP 403/429 or any non-200
    status immediately raises CatalogFetchError to respect CelesTrak's firewall policy.
    """
    url = build_celestrak_url(group=group, fmt=fmt)
    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept-Encoding": "gzip",
    }

    owns_session = session is None
    http_session: _HTTPSession = (
        create_cached_session(cache_path=cache_path, ttl_hours=ttl_hours)
        if session is None
        else session
    )
    try:
        try:
            response = http_session.get(url, headers=headers, timeout=timeout_s)
        except Exception as exc:
            if isinstance(exc, CatalogFetchError):
                raise
            msg = f"Network error fetching {url}: {exc}"
            raise CatalogFetchError(msg, url=url, status_code=None) from exc
    finally:
        close_fn: Any = getattr(http_session, "close", None)
        if owns_session and callable(close_fn):
            close_fn()

    if response.status_code != 200:
        hint = (
            " CelesTrak enforces automated ~2-hour IP blocks on rapid polling; "
            "do not retry—use a cached --snapshot instead."
            if response.status_code in (403, 429)
            else ""
        )
        msg = f"CelesTrak returned HTTP {response.status_code} for {url}.{hint}"
        logger.error(msg)
        raise CatalogFetchError(msg, url=url, status_code=response.status_code)

    raw_bytes = response.content
    fetched_utc = now_utc.astimezone(UTC) if now_utc is not None else datetime.now(UTC)
    parsed = parse_omm_bytes(raw_bytes, fmt=fmt, ref_time=fetched_utc)

    safe_group = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in group.strip())
    stamp = fetched_utc.strftime("%Y%m%dT%H%M%SZ")
    snap_dir = snapshot_root / f"{stamp}_{safe_group}"
    snap_dir.mkdir(parents=True, exist_ok=True)

    raw_file = snap_dir / f"raw.{fmt}"
    raw_file.write_bytes(raw_bytes)

    manifest = SnapshotManifest(
        source_url=url,
        fetched_utc=fetched_utc,
        format=fmt,
        sha256=parsed.raw_sha256,
        record_count=len(parsed.records),
        http_etag=response.headers.get("ETag"),
        orbitguard_version=__version__,
    )
    (snap_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )

    logger.info(
        "Wrote snapshot %s (%d valid, %d rejected, sha256=%s)",
        snap_dir,
        len(parsed.records),
        parsed.rejected_count,
        parsed.raw_sha256[:12],
    )
    return snap_dir, manifest


def load_snapshot(
    path: Path | str,
    *,
    ref_time: datetime | None = None,
    max_element_age_days: float = 7.0,
    verify_checksum: bool = True,
    max_bytes: int = DEFAULT_MAX_CATALOG_BYTES,
    max_records: int = DEFAULT_MAX_CATALOG_RECORDS,
) -> CatalogLoadResult:
    """Load an immutable snapshot directory (raw.* + manifest.json) or direct OMM JSON/CSV file."""
    target = Path(path)
    if not target.exists():
        msg = f"Snapshot path does not exist: {target}"
        raise SnapshotLoadError(msg)

    if target.is_dir():
        manifest_path = target / "manifest.json"
        if not manifest_path.is_file():
            msg = f"Snapshot directory missing manifest.json: {target}"
            raise SnapshotLoadError(msg)
        try:
            manifest = SnapshotManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, ValidationError, ValueError) as exc:
            msg = f"Invalid manifest.json in {target}: {exc}"
            raise SnapshotLoadError(msg) from exc

        raw_path = target / f"raw.{manifest.format}"
        if not raw_path.is_file():
            msg = f"Snapshot directory missing {raw_path.name}: {target}"
            raise SnapshotLoadError(msg)

        file_size = raw_path.stat().st_size
        if file_size > max_bytes:
            msg = (
                f"Snapshot file {raw_path} size {file_size} bytes "
                f"exceeds limit of {max_bytes} bytes"
            )
            raise SnapshotLoadError(msg)

        raw_bytes = raw_path.read_bytes()
        actual_sha = sha256_bytes(raw_bytes)
        if verify_checksum and actual_sha != manifest.sha256:
            msg = f"SHA-256 mismatch for {raw_path}: expected {manifest.sha256}, got {actual_sha}"
            raise SnapshotLoadError(msg)

        parsed = parse_omm_bytes(
            raw_bytes,
            fmt=manifest.format,
            ref_time=ref_time,
            max_element_age_days=max_element_age_days,
            max_bytes=max_bytes,
            max_records=max_records,
        )
        return CatalogLoadResult(
            records=parsed.records,
            raw_sha256=parsed.raw_sha256,
            manifest=manifest,
            rejected_count=parsed.rejected_count,
            rejected_reasons=parsed.rejected_reasons,
            stale_count=parsed.stale_count,
        )

    suffix = target.suffix.lower().lstrip(".")
    if suffix not in ("json", "csv"):
        msg = f"Unsupported direct catalog file extension '.{suffix}'; expected .json or .csv"
        raise SnapshotLoadError(msg)
    file_size = target.stat().st_size
    if file_size > max_bytes:
        msg = f"Catalog file {target} size {file_size} bytes exceeds limit of {max_bytes} bytes"
        raise SnapshotLoadError(msg)
    fmt: CatalogFormat = "json" if suffix == "json" else "csv"
    return parse_omm_bytes(
        target.read_bytes(),
        fmt=fmt,
        ref_time=ref_time,
        max_element_age_days=max_element_age_days,
        max_bytes=max_bytes,
        max_records=max_records,
    )


def _index_latest_by_norad(records: Sequence[OMMRecord]) -> dict[str, OMMRecord]:
    """Index OMM records by NORAD_CAT_ID, retaining the newest EPOCH on duplicates."""
    indexed: dict[str, OMMRecord] = {}
    for rec in records:
        existing = indexed.get(rec.NORAD_CAT_ID)
        if existing is None or rec.EPOCH > existing.EPOCH:
            indexed[rec.NORAD_CAT_ID] = rec
    return indexed


def detect_maneuver_jumps(
    previous_records: Sequence[OMMRecord],
    current_records: Sequence[OMMRecord],
    *,
    delta_a_threshold_km: float = DEFAULT_MANEUVER_DELTA_A_KM,
    delta_n_threshold_rev_day: float = DEFAULT_MANEUVER_DELTA_N_REV_DAY,
    min_epoch_gap_s: float = 60.0,
) -> dict[str, ManeuverJump]:
    """Detect orbital-element jumps (|Δa| or |Δn|) between consecutive GP snapshots.

    Compares objects present in both ``previous_records`` and ``current_records`` whose
    element epoch advanced by at least ``min_epoch_gap_s`` seconds. Returns a mapping
    from ``NORAD_CAT_ID`` to ``ManeuverJump`` for every satellite exceeding either
    threshold.
    """
    if delta_a_threshold_km <= 0.0:
        msg = f"delta_a_threshold_km must be strictly positive, got {delta_a_threshold_km}"
        raise ValueError(msg)
    if delta_n_threshold_rev_day <= 0.0:
        msg = (
            f"delta_n_threshold_rev_day must be strictly positive, got {delta_n_threshold_rev_day}"
        )
        raise ValueError(msg)
    if min_epoch_gap_s < 0.0:
        msg = f"min_epoch_gap_s must be non-negative, got {min_epoch_gap_s}"
        raise ValueError(msg)

    prev_by_id = _index_latest_by_norad(previous_records)
    curr_by_id = _index_latest_by_norad(current_records)

    jumps: dict[str, ManeuverJump] = {}
    for norad_id, curr in curr_by_id.items():
        prev = prev_by_id.get(norad_id)
        if prev is None:
            continue
        gap_s = (curr.EPOCH - prev.EPOCH).total_seconds()
        if gap_s <= 0.0 or gap_s < min_epoch_gap_s:
            continue

        a_prev = prev.semi_major_axis_km()
        a_curr = curr.semi_major_axis_km()
        delta_a_km = a_curr - a_prev
        delta_n_rev_day = curr.MEAN_MOTION - prev.MEAN_MOTION

        triggers: list[Literal["DELTA_A", "DELTA_N"]] = []
        if abs(delta_a_km) >= delta_a_threshold_km:
            triggers.append("DELTA_A")
        if abs(delta_n_rev_day) >= delta_n_threshold_rev_day:
            triggers.append("DELTA_N")

        if triggers:
            jumps[norad_id] = ManeuverJump(
                NORAD_CAT_ID=norad_id,
                OBJECT_NAME=curr.OBJECT_NAME,
                PREV_EPOCH=prev.EPOCH,
                CURR_EPOCH=curr.EPOCH,
                EPOCH_GAP_HOURS=gap_s / 3600.0,
                PREV_SEMI_MAJOR_AXIS_KM=a_prev,
                CURR_SEMI_MAJOR_AXIS_KM=a_curr,
                DELTA_A_KM=delta_a_km,
                DELTA_N_REV_DAY=delta_n_rev_day,
                TRIGGERED_BY=tuple(triggers),
            )

    if jumps:
        logger.warning(
            "Detected %d maneuver-jump candidate(s) across snapshots "
            "(|dA|>=%.3f km or |dN|>=%.5f rev/day)",
            len(jumps),
            delta_a_threshold_km,
            delta_n_threshold_rev_day,
        )
    return jumps


def fetch_iers_eop(
    *,
    output_path: Path = Path("data/eop/finals2000A.all"),
    cache_path: Path = Path("data/cache/iers_eop"),
    url: str = IERS_FINALS2000A_URL,
    ttl_hours: float = 24.0,
    timeout_s: float = 30.0,
    session: _HTTPSession | None = None,
    fallback_path: Path | None = None,
) -> Path:
    """Fetch and cache IERS Bulletin A/B `finals2000A.all`, falling back to offline snapshot."""
    owns_session = session is None
    http_session: _HTTPSession = (
        create_cached_session(cache_path=cache_path, ttl_hours=ttl_hours)
        if session is None
        else session
    )
    try:
        response = http_session.get(
            url,
            headers={"User-Agent": DEFAULT_USER_AGENT},
            timeout=timeout_s,
        )
        if response.status_code != 200:
            msg = f"IERS EOP fetch returned HTTP {response.status_code} for {url}"
            raise CatalogFetchError(msg, url=url, status_code=response.status_code)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(response.content)
        return output_path
    except Exception as exc:
        if fallback_path is not None and fallback_path.is_file():
            logger.warning(
                "IERS EOP fetch failed (%s); using offline fallback %s", exc, fallback_path
            )
            return fallback_path
        if isinstance(exc, CatalogFetchError):
            raise
        msg = f"Network error fetching IERS EOP from {url}: {exc}"
        raise CatalogFetchError(msg, url=url, status_code=None) from exc
    finally:
        close_fn: Any = getattr(http_session, "close", None)
        if owns_session and callable(close_fn):
            close_fn()
