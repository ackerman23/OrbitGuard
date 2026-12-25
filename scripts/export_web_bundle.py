#!/usr/bin/env python3
"""Export static JSON bundle (catalog.json, conjunctions.json, meta.json) for OrbitGuard Web UI.

Supports both 100% offline local snapshots (--snapshot) and live multi-group CelesTrak
fetches (--group stations --group visual --group last-30-days) with:
- NORAD_CAT_ID deduplication (keeping newest EPOCH while merging group memberships)
- 24-hour SGP4 conjunction screening via ORBITGUARD's verified engine
- Atomic file replacement + fail-safe preservation (--keep-existing-on-error) so transient
  CelesTrak errors never overwrite a previously published valid bundle.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import logging
import os
import shutil
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from orbitguard import __version__
from orbitguard.catalog import (
    DEFAULT_CACHE_TTL_HOURS,
    CatalogFetchError,
    SnapshotLoadError,
    fetch_snapshot,
    load_snapshot,
)
from orbitguard.models import OMMRecord, ScreeningConfig
from orbitguard.propagator import SGP4Propagator
from orbitguard.reporting import build_screening_report
from orbitguard.screening import (
    build_conjunction_candidates,
    compute_apsis_bounds,
    screen_catalog,
)

logger = logging.getLogger("orbitguard.export_web_bundle")

EARTH_RADIUS_WGS72_KM = 6378.135
DEFAULT_GROUPS: tuple[str, ...] = ("stations", "visual", "last-30-days")
DEFAULT_DEBRIS_GROUPS: tuple[str, ...] = (
    "cosmos-1408-debris",
    "fengyun-1c-debris",
    "iridium-33-debris",
    "cosmos-2251-debris",
)
BUNDLE_FILENAMES: tuple[str, ...] = ("catalog.json", "conjunctions.json", "meta.json")
CELESTRAK_SATCAT_CSV_URL = "https://celestrak.org/pub/satcat.csv"


@dataclass(frozen=True, slots=True)
class ExportResult:
    """Summary returned by export_web_bundle."""

    out_dir: Path
    used_existing_fallback: bool
    object_count: int
    stale_count: int
    candidate_count: int
    catalog_sha256: str
    config_sha256: str
    generated_utc: str


def _parse_utc(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw.strip())
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _classify_regime(perigee_km: float, apogee_km: float, eccentricity: float) -> str:
    """Classify orbital regime for UI filtering (LEO / MEO / GEO / HEO)."""
    if eccentricity >= 0.25:
        return "HEO"
    mean_alt = 0.5 * (perigee_km + apogee_km)
    if mean_alt < 2000.0:
        return "LEO"
    if 34_000.0 <= mean_alt <= 37_500.0 and eccentricity < 0.05:
        return "GEO"
    return "MEO"


def deduplicate_records(
    grouped_records: Sequence[tuple[str, Sequence[OMMRecord]]],
) -> tuple[list[OMMRecord], dict[str, list[str]]]:
    """Deduplicate OMM records by NORAD_CAT_ID, keeping the newest EPOCH and merging groups."""
    by_id: dict[str, OMMRecord] = {}
    groups_by_id: dict[str, set[str]] = {}

    for group_name, records in grouped_records:
        for rec in records:
            nid = rec.NORAD_CAT_ID
            groups_by_id.setdefault(nid, set()).add(group_name)
            existing = by_id.get(nid)
            if existing is None or rec.EPOCH > existing.EPOCH:
                by_id[nid] = rec

    ordered_ids = sorted(by_id.keys(), key=int)
    ordered_records = [by_id[nid] for nid in ordered_ids]
    merged_groups = {nid: sorted(groups_by_id[nid]) for nid in ordered_ids}
    return ordered_records, merged_groups


def has_valid_bundle(out_dir: Path) -> bool:
    """Return True if out_dir already contains non-empty valid JSON for all bundle files."""
    for filename in BUNDLE_FILENAMES:
        path = out_dir / filename
        if not path.is_file() or path.stat().st_size == 0:
            return False
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
    return True


def _canonical_catalog_sha256(records: Sequence[OMMRecord]) -> str:
    payload = [rec.to_sgp4_dict() for rec in records]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _serialize_catalog_entry(
    rec: OMMRecord,
    *,
    groups: list[str],
    rp_km: float,
    ra_km: float,
    ref_time: datetime,
    max_age_days: float,
) -> dict[str, object]:
    """Serialize one OMMRecord with satellite.js-compatible fields plus lightweight UI metadata."""
    perigee_km = max(0.0, rp_km - EARTH_RADIUS_WGS72_KM)
    apogee_km = max(0.0, ra_km - EARTH_RADIUS_WGS72_KM)
    age_days = rec.element_age_days(ref_time)

    entry: dict[str, object] = dict(rec.to_sgp4_dict())
    entry["NORAD_CAT_ID_STR"] = rec.NORAD_CAT_ID
    entry["GROUPS"] = groups
    entry["PERIGEE_KM"] = round(perigee_km, 2)
    entry["APOGEE_KM"] = round(apogee_km, 2)
    entry["REGIME"] = _classify_regime(perigee_km, apogee_km, rec.ECCENTRICITY)
    entry["ELEMENT_AGE_DAYS"] = round(age_days, 3)
    entry["STALE_WARNING"] = rec.is_stale(ref_time, max_days=max_age_days)
    return entry


SHARD_COLUMNS: tuple[str, ...] = (
    "OBJECT_NAME",
    "OBJECT_ID",
    "EPOCH",
    "MEAN_MOTION",
    "ECCENTRICITY",
    "INCLINATION",
    "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER",
    "MEAN_ANOMALY",
    "EPHEMERIS_TYPE",
    "CLASSIFICATION_TYPE",
    "NORAD_CAT_ID",
    "NORAD_CAT_ID_STR",
    "ELEMENT_SET_NO",
    "REV_AT_EPOCH",
    "BSTAR",
    "MEAN_MOTION_DOT",
    "MEAN_MOTION_DDOT",
    "GROUPS",
    "PERIGEE_KM",
    "APOGEE_KM",
    "REGIME",
    "ELEMENT_AGE_DAYS",
    "STALE_WARNING",
)


def _serialize_columnar_shard(
    regime: str,
    entries: Sequence[dict[str, object]],
    *,
    generated_iso: str,
) -> bytes:
    """Serialize a regime shard as columnar parallel arrays (~55-65% smaller than row JSON)."""
    columns: dict[str, list[object]] = {
        col: [entry[col] for entry in entries] for col in SHARD_COLUMNS
    }
    payload: dict[str, object] = {
        "schema_version": "orbitguard-web-shard-v1",
        "regime": regime,
        "generated_utc": generated_iso,
        "count": len(entries),
        "columns": columns,
    }
    return (json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _parse_satcat_csv(
    csv_text: str,
    target_ids: set[str],
) -> dict[str, dict[str, object]]:
    """Parse CelesTrak satcat.csv and keep compact dossier records for target NORAD IDs."""
    records: dict[str, dict[str, object]] = {}
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        raw_id = (row.get("NORAD_CAT_ID") or "").strip().lstrip("0") or "0"
        if raw_id not in target_ids:
            continue
        entry: dict[str, object] = {}
        obj_type = (row.get("OBJECT_TYPE") or "").strip()
        if obj_type:
            entry["t"] = obj_type
        ops_status = (row.get("OPS_STATUS_CODE") or "").strip()
        if ops_status:
            entry["st"] = ops_status
        owner = (row.get("OWNER") or "").strip()
        if owner:
            entry["ow"] = owner
        launch_date = (row.get("LAUNCH_DATE") or "").strip()
        if launch_date:
            entry["ld"] = launch_date
        launch_site = (row.get("LAUNCH_SITE") or "").strip()
        if launch_site:
            entry["ls"] = launch_site
        decay_date = (row.get("DECAY_DATE") or "").strip()
        if decay_date:
            entry["dd"] = decay_date
        rcs_raw = (row.get("RCS") or "").strip()
        if rcs_raw:
            with contextlib.suppress(ValueError):
                entry["rcs"] = round(float(rcs_raw), 4)
        if entry:
            records[raw_id] = entry
    return records


def _load_satcat_records(
    *,
    satcat_csv: Path | None,
    fetch_satcat: bool,
    target_ids: set[str],
    cache_path: Path,
    timeout_s: float,
) -> dict[str, dict[str, object]]:
    """Load SATCAT metadata from local CSV or CelesTrak (24h cached, non-fatal on error)."""
    if satcat_csv is not None:
        return _parse_satcat_csv(satcat_csv.read_text(encoding="utf-8"), target_ids)
    if not fetch_satcat:
        return {}
    try:
        import requests_cache

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        session = requests_cache.CachedSession(
            str(cache_path),
            expire_after=timedelta(hours=24),
        )
        ua = f"OrbitGuard/{__version__} (+https://github.com/ackerman23/OrbitGuard)"
        resp = session.get(
            CELESTRAK_SATCAT_CSV_URL,
            timeout=timeout_s,
            headers={"User-Agent": ua},
        )
        if resp.status_code != 200:
            logger.warning("SATCAT fetch returned HTTP %s; skipping sidecar.", resp.status_code)
            return {}
        return _parse_satcat_csv(resp.text, target_ids)
    except Exception as exc:
        logger.warning("SATCAT fetch failed (%s); continuing without satcat_meta.json.", exc)
        return {}


def _write_bundle_atomically(out_dir: Path, raw_files: dict[str, bytes]) -> None:
    """Write all pre-serialized bundle JSON files to a temp dir and atomically replace targets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=".orbitguard-bundle-", dir=out_dir))
    try:
        staged_paths: dict[str, Path] = {}
        for rel_path, payload_bytes in raw_files.items():
            staged = staging_dir / rel_path
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(payload_bytes)
            staged_paths[rel_path] = staged

        for rel_path, staged in staged_paths.items():
            target = out_dir / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, target)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def export_web_bundle(
    *,
    out_dir: Path,
    snapshot: Path | None = None,
    groups: Sequence[str] = DEFAULT_GROUPS,
    background_groups: Sequence[str] = (),
    t_start: datetime | None = None,
    hours: float = 24.0,
    coarse_step_s: float = 30.0,
    threshold_km: float = 5.0,
    v_rel_max_kms: float = 16.0,
    max_element_age_days: float = 7.0,
    snapshot_root: Path = Path("data/snapshots"),
    cache_path: Path = Path("data/cache/celestrak"),
    ttl_hours: float = DEFAULT_CACHE_TTL_HOURS,
    timeout_s: float = 30.0,
    verify_checksum: bool = True,
    keep_existing_on_error: bool = False,
    satcat_csv: Path | None = None,
    fetch_satcat: bool = False,
) -> ExportResult:
    """Fetch or load OMM catalog, run OrbitGuard screening, and atomically export web JSON."""
    start_utc = t_start.astimezone(UTC) if t_start is not None else datetime.now(UTC)
    end_utc = start_utc + timedelta(hours=hours)

    try:
        grouped_records: list[tuple[str, Sequence[OMMRecord]]] = []
        source_labels: list[str] = []

        if snapshot is not None:
            loaded = load_snapshot(
                snapshot,
                ref_time=start_utc,
                max_element_age_days=max_element_age_days,
                verify_checksum=verify_checksum,
            )
            label = snapshot.stem
            grouped_records.append((label, loaded.records))
            source_labels.append(label)
            raw_sha256 = loaded.raw_sha256
        else:
            if not groups:
                msg = "At least one CelesTrak group must be provided when --snapshot is omitted."
                raise ValueError(msg)
            all_fetch_groups: list[str] = []
            for grp in [*groups, *background_groups]:
                if grp not in all_fetch_groups:
                    all_fetch_groups.append(grp)
            priority_set = set(groups)
            for grp in all_fetch_groups:
                try:
                    snap_dir, _ = fetch_snapshot(
                        group=grp,
                        fmt="json",
                        snapshot_root=snapshot_root,
                        cache_path=cache_path,
                        ttl_hours=ttl_hours,
                        timeout_s=timeout_s,
                    )
                    loaded = load_snapshot(
                        snap_dir,
                        ref_time=start_utc,
                        max_element_age_days=max_element_age_days,
                        verify_checksum=verify_checksum,
                    )
                except (CatalogFetchError, SnapshotLoadError) as exc:
                    if grp not in priority_set:
                        logger.warning(
                            "Optional background/debris group %r failed (%s); continuing.",
                            grp,
                            exc,
                        )
                        continue
                    raise
                grouped_records.append((grp, loaded.records))
                source_labels.append(grp)
            raw_sha256 = ""

        records, groups_by_id = deduplicate_records(grouped_records)
        if not records:
            msg = "Catalog contains 0 valid OMM records after loading."
            raise SnapshotLoadError(msg)

        priority_group_set = set(groups) if background_groups else None
        priority_indices: list[int] | None = None
        if priority_group_set is not None:
            priority_indices = [
                idx
                for idx, rec in enumerate(records)
                if any(g in priority_group_set for g in groups_by_id[rec.NORAD_CAT_ID])
            ]

        catalog_sha256 = raw_sha256 if snapshot is not None else _canonical_catalog_sha256(records)
        config = ScreeningConfig(
            t_start=start_utc,
            t_end=end_utc,
            coarse_step_s=coarse_step_s,
            threshold_km=threshold_km,
            v_rel_max_kms=v_rel_max_kms,
            max_element_age_days=max_element_age_days,
        )

        chunk_hours = 24.0 if len(records) >= 500 and hours > 24.0 else None
        propagator = SGP4Propagator.from_omm_records(records)
        screening_result = screen_catalog(
            propagator,
            config,
            records=records,
            primary_indices=priority_indices,
            chunk_hours=chunk_hours,
        )
        creation_utc = datetime.now(UTC)
        candidates = build_conjunction_candidates(
            screening_result.encounters,
            records,
            config,
            catalog_sha256=catalog_sha256,
            creation_date=creation_utc,
        )
        report = build_screening_report(
            candidates,
            screening_result.stats,
            config,
            catalog_sha256=catalog_sha256,
            creation_date=creation_utc,
            chunk_hours=chunk_hours,
            checksum_verified=verify_checksum,
        )

        rp_all, ra_all = compute_apsis_bounds(records)
        objects = [
            _serialize_catalog_entry(
                rec,
                groups=groups_by_id[rec.NORAD_CAT_ID],
                rp_km=float(rp_all[idx]),
                ra_km=float(ra_all[idx]),
                ref_time=start_utc,
                max_age_days=max_element_age_days,
            )
            for idx, rec in enumerate(records)
        ]
        stale_count = sum(1 for obj in objects if bool(obj["STALE_WARNING"]))
        generated_iso = creation_utc.isoformat()

        # Split priority objects (fast initial catalog.json) vs background columnar regime shards
        priority_index_set = set(priority_indices) if priority_indices is not None else None
        if priority_index_set is not None:
            priority_objects = [obj for idx, obj in enumerate(objects) if idx in priority_index_set]
            bg_by_regime: dict[str, list[dict[str, object]]] = {
                "LEO": [],
                "MEO": [],
                "GEO": [],
                "HEO": [],
            }
            for idx, obj in enumerate(objects):
                if idx not in priority_index_set:
                    regime = str(obj["REGIME"])
                    bg_by_regime.setdefault(regime, []).append(obj)
        else:
            priority_objects = objects
            bg_by_regime = {}

        catalog_payload: dict[str, object] = {
            "schema_version": "orbitguard-web-catalog-v1",
            "orbitguard_version": __version__,
            "operational_status": "NON_OPERATIONAL_SCREENING_CANDIDATE",
            "generated_utc": generated_iso,
            "source_groups": source_labels,
            "catalog_sha256": catalog_sha256,
            "record_count": len(priority_objects),
            "total_catalog_count": len(objects),
            "stale_count": stale_count,
            "objects": priority_objects,
        }
        conjunctions_payload: dict[str, object] = report.model_dump(mode="json")

        catalog_bytes = (
            json.dumps(catalog_payload, separators=(",", ":"), allow_nan=False) + "\n"
        ).encode("utf-8")
        conj_bytes = (
            json.dumps(conjunctions_payload, separators=(",", ":"), allow_nan=False) + "\n"
        ).encode("utf-8")

        raw_files: dict[str, bytes] = {
            "catalog.json": catalog_bytes,
            "conjunctions.json": conj_bytes,
        }
        bundle_files_meta: dict[str, dict[str, object]] = {
            "catalog.json": {
                "bytes": len(catalog_bytes),
                "sha256": hashlib.sha256(catalog_bytes).hexdigest(),
            },
            "conjunctions.json": {
                "bytes": len(conj_bytes),
                "sha256": hashlib.sha256(conj_bytes).hexdigest(),
            },
        }
        shards_meta: list[dict[str, object]] = []
        for regime in ("MEO", "GEO", "HEO", "LEO"):
            entries = bg_by_regime.get(regime, [])
            if not entries:
                continue
            rel_path = f"shards/{regime.lower()}.json"
            shard_bytes = _serialize_columnar_shard(regime, entries, generated_iso=generated_iso)
            shard_sha = hashlib.sha256(shard_bytes).hexdigest()
            raw_files[rel_path] = shard_bytes
            bundle_files_meta[rel_path] = {
                "bytes": len(shard_bytes),
                "sha256": shard_sha,
            }
            shards_meta.append(
                {
                    "regime": regime,
                    "path": rel_path,
                    "count": len(entries),
                    "bytes": len(shard_bytes),
                    "sha256": shard_sha,
                }
            )

        satcat_meta_info: dict[str, object] | None = None
        target_id_set = {rec.NORAD_CAT_ID for rec in records}
        satcat_records = _load_satcat_records(
            satcat_csv=satcat_csv,
            fetch_satcat=fetch_satcat,
            target_ids=target_id_set,
            cache_path=cache_path,
            timeout_s=timeout_s,
        )
        if satcat_records:
            satcat_payload: dict[str, object] = {
                "schema_version": "orbitguard-satcat-meta-v1",
                "generated_utc": generated_iso,
                "count": len(satcat_records),
                "records": satcat_records,
            }
            satcat_bytes = (
                json.dumps(satcat_payload, separators=(",", ":"), allow_nan=False) + "\n"
            ).encode("utf-8")
            satcat_sha = hashlib.sha256(satcat_bytes).hexdigest()
            raw_files["satcat_meta.json"] = satcat_bytes
            bundle_files_meta["satcat_meta.json"] = {
                "bytes": len(satcat_bytes),
                "sha256": satcat_sha,
            }
            satcat_meta_info = {
                "path": "satcat_meta.json",
                "count": len(satcat_records),
                "bytes": len(satcat_bytes),
                "sha256": satcat_sha,
            }

        meta_payload: dict[str, object] = {
            "schema_version": "orbitguard-web-meta-v2",
            "orbitguard_version": __version__,
            "operational_status": "NON_OPERATIONAL_SCREENING_CANDIDATE",
            "last_updated_utc": generated_iso,
            "window_start_utc": start_utc.isoformat(),
            "window_end_utc": end_utc.isoformat(),
            "coarse_step_s": coarse_step_s,
            "threshold_km": threshold_km,
            "source_groups": source_labels,
            "object_count": len(objects),
            "priority_object_count": len(priority_objects),
            "stale_count": stale_count,
            "candidate_count": len(report.CANDIDATES),
            "catalog_sha256": catalog_sha256,
            "config_sha256": config.config_sha256(),
            "shards": shards_meta,
            "bundle_files": bundle_files_meta,
        }
        if satcat_meta_info is not None:
            meta_payload["satcat_meta"] = satcat_meta_info
        meta_bytes = (
            json.dumps(meta_payload, separators=(",", ":"), allow_nan=False) + "\n"
        ).encode("utf-8")
        raw_files["meta.json"] = meta_bytes

        _write_bundle_atomically(out_dir, raw_files)
        return ExportResult(
            out_dir=out_dir,
            used_existing_fallback=False,
            object_count=len(objects),
            stale_count=stale_count,
            candidate_count=len(report.CANDIDATES),
            catalog_sha256=catalog_sha256,
            config_sha256=config.config_sha256(),
            generated_utc=generated_iso,
        )

    except (CatalogFetchError, SnapshotLoadError, OSError) as exc:
        if keep_existing_on_error and has_valid_bundle(out_dir):
            logger.warning(
                "Catalog refresh failed (%s); preserving existing valid bundle in %s",
                exc,
                out_dir,
            )
            existing_meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
            return ExportResult(
                out_dir=out_dir,
                used_existing_fallback=True,
                object_count=int(existing_meta.get("object_count", 0)),
                stale_count=int(existing_meta.get("stale_count", 0)),
                candidate_count=int(existing_meta.get("candidate_count", 0)),
                catalog_sha256=str(existing_meta.get("catalog_sha256", "")),
                config_sha256=str(existing_meta.get("config_sha256", "")),
                generated_utc=str(existing_meta.get("last_updated_utc", "")),
            )
        raise


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export static OrbitGuard web JSON bundle (catalog, conjunctions, meta)."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("web/public/data"),
        help="Output directory for catalog.json, conjunctions.json, and meta.json.",
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=None,
        help="Optional local snapshot directory or OMM file (100%% offline dry-run mode).",
    )
    parser.add_argument(
        "--group",
        dest="groups",
        action="append",
        default=None,
        help="Priority CelesTrak group(s) (repeatable; default: stations, visual, last-30-days).",
    )
    parser.add_argument(
        "--background-group",
        dest="background_groups",
        action="append",
        default=None,
        help="Optional background CelesTrak group(s) exported as columnar regime shards.",
    )
    parser.add_argument(
        "--include-debris",
        action="store_true",
        help="Include major CelesTrak debris groups (Cosmos-1408, FY-1C, Iridium-33, Cosmos-2251).",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help="Screening window start in ISO-8601 UTC (defaults to current UTC time).",
    )
    parser.add_argument(
        "--hours",
        type=float,
        default=24.0,
        help="Screening window duration in hours (default: 24.0).",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=30.0,
        help="Coarse propagation step dt in seconds (default: 30.0).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=5.0,
        help="Miss-distance threshold in km (default: 5.0).",
    )
    parser.add_argument(
        "--snapshot-root",
        type=Path,
        default=Path("data/snapshots"),
        help="Directory for fetched raw CelesTrak snapshots.",
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=Path("data/cache/celestrak"),
        help="SQLite cache path for 2-hour CelesTrak caching.",
    )
    parser.add_argument(
        "--keep-existing-on-error",
        action="store_true",
        help="Preserve existing valid bundle in --out-dir on transient fetch/load errors.",
    )
    parser.add_argument(
        "--no-verify-checksum",
        action="store_true",
        help="Skip SHA-256 verification when loading local snapshot.",
    )
    parser.add_argument(
        "--satcat-csv",
        type=Path,
        default=None,
        help="Optional local CelesTrak satcat.csv file to emit satcat_meta.json sidecar.",
    )
    parser.add_argument(
        "--fetch-satcat",
        action="store_true",
        help="Fetch CelesTrak satcat.csv (24h cached) to emit on-demand satcat_meta.json.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    args = _build_parser().parse_args(argv)
    if args.groups:
        groups: Sequence[str] = [
            part.strip() for raw in args.groups for part in raw.split(",") if part.strip()
        ]
    else:
        groups = DEFAULT_GROUPS
    background_groups_list: list[str] = (
        [part.strip() for raw in args.background_groups for part in raw.split(",") if part.strip()]
        if args.background_groups
        else []
    )
    if args.include_debris:
        for d_grp in DEFAULT_DEBRIS_GROUPS:
            if d_grp not in background_groups_list:
                background_groups_list.append(d_grp)
    background_groups: Sequence[str] = background_groups_list
    t_start = _parse_utc(args.start) if args.start else None

    try:
        result = export_web_bundle(
            out_dir=args.out_dir,
            snapshot=args.snapshot,
            groups=groups,
            background_groups=background_groups,
            t_start=t_start,
            hours=args.hours,
            coarse_step_s=args.step,
            threshold_km=args.threshold,
            snapshot_root=args.snapshot_root,
            cache_path=args.cache_path,
            verify_checksum=not args.no_verify_checksum,
            keep_existing_on_error=args.keep_existing_on_error,
            satcat_csv=args.satcat_csv,
            fetch_satcat=args.fetch_satcat,
        )
    except (CatalogFetchError, SnapshotLoadError, ValueError, OSError) as exc:
        logger.error("Web bundle export failed: %s", exc)
        return 1

    status = "PRESERVED_EXISTING" if result.used_existing_fallback else "EXPORTED"
    sys.stdout.write(
        f"ORBITGUARD web bundle [{status}] -> {result.out_dir}\n"
        f"Objects: {result.object_count} (stale={result.stale_count}) | "
        f"Candidates: {result.candidate_count}\n"
        f"Updated: {result.generated_utc} | "
        f"Catalog SHA-256: {result.catalog_sha256[:12]}...\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
