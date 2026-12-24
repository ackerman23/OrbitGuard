"""CDM-inspired JSON/CSV reporting, run summaries, and CelesTrak SOCRATES Plus reconciliation."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import logging
import platform
import statistics
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from orbitguard import __version__
from orbitguard.models import ConjunctionCandidate, OMMRecord, ScreeningConfig
from orbitguard.screening import ScreeningStats

logger = logging.getLogger(__name__)

CSV_COLUMNS: tuple[str, ...] = (
    "SCHEMA_VERSION",
    "OPERATIONAL_STATUS",
    "ORIGINATOR",
    "CREATION_DATE",
    "PROPAGATOR",
    "REF_FRAME",
    "SCREENING_THRESHOLD_KM",
    "INPUT_CATALOG_SHA256",
    "CONFIG_SHA256",
    "TCA",
    "MISS_DISTANCE_KM",
    "RELATIVE_SPEED_KMS",
    "REL_POS_TEME_X_KM",
    "REL_POS_TEME_Y_KM",
    "REL_POS_TEME_Z_KM",
    "REL_VEL_TEME_X_KMS",
    "REL_VEL_TEME_Y_KMS",
    "REL_VEL_TEME_Z_KMS",
    "REL_POS_RIC_R_KM",
    "REL_POS_RIC_I_KM",
    "REL_POS_RIC_C_KM",
    "COMBINED_INTRACK_DRIFT_LOW_KM",
    "COMBINED_INTRACK_DRIFT_HIGH_KM",
    "MANEUVER_WARNING",
    "HBR_KM",
    "COLLISION_PROBABILITY",
    "PC_MAX",
    "COVARIANCE_SOURCE",
    "OBJECT1_DESIGNATOR",
    "OBJECT1_NAME",
    "OBJECT1_INTERNATIONAL_DESIGNATOR",
    "OBJECT1_EPOCH",
    "OBJECT1_ELEMENT_AGE_DAYS",
    "OBJECT1_STALE_WARNING",
    "OBJECT1_FRESHNESS_TIER",
    "OBJECT1_INTRACK_DRIFT_LOW_KM",
    "OBJECT1_INTRACK_DRIFT_HIGH_KM",
    "OBJECT1_MANEUVER_FLAG",
    "OBJECT2_DESIGNATOR",
    "OBJECT2_NAME",
    "OBJECT2_INTERNATIONAL_DESIGNATOR",
    "OBJECT2_EPOCH",
    "OBJECT2_ELEMENT_AGE_DAYS",
    "OBJECT2_STALE_WARNING",
    "OBJECT2_FRESHNESS_TIER",
    "OBJECT2_INTRACK_DRIFT_LOW_KM",
    "OBJECT2_INTRACK_DRIFT_HIGH_KM",
    "OBJECT2_MANEUVER_FLAG",
)


def _normalize_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _runtime_python_version() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


def _runtime_platform() -> str:
    return f"{platform.system()}-{platform.machine()}"


def _runtime_library_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in ("numpy", "scipy", "sgp4", "pydantic"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


class RunSummary(BaseModel):
    """Reproducible diagnostics and provenance summary for a screening run."""

    model_config = ConfigDict(allow_inf_nan=False)

    SCHEMA_VERSION: Literal["orbitguard-run-summary-v1"] = "orbitguard-run-summary-v1"
    OPERATIONAL_STATUS: Literal["NON_OPERATIONAL_SCREENING_CANDIDATE"] = (
        "NON_OPERATIONAL_SCREENING_CANDIDATE"
    )
    ORBITGUARD_VERSION: str = Field(default=__version__, min_length=1)
    CREATION_DATE: datetime
    PROPAGATOR: str = "SGP4_WGS72"

    INPUT_CATALOG_SHA256: str = Field(min_length=1)
    CONFIG_SHA256: str = Field(min_length=1)

    WINDOW_START_UTC: datetime
    WINDOW_END_UTC: datetime
    COARSE_STEP_S: float = Field(gt=0.0)
    SCREENING_THRESHOLD_KM: float = Field(gt=0.0)
    COARSE_RADIUS_KM: float = Field(gt=0.0)
    SHELL_MARGIN_KM: float = Field(ge=0.0)

    NUM_OBJECTS: int = Field(ge=0)
    NUM_EPOCHS: int = Field(ge=0)
    TOTAL_PAIRS: int = Field(ge=0)
    HOOTS_PAIRS_SURVIVING: int = Field(ge=0)
    HOOTS_PAIRS_PRUNED: int = Field(ge=0)
    COARSE_CANDIDATE_INTERVALS: int = Field(ge=0)
    REFINED_ENCOUNTERS: int = Field(ge=0)
    STALE_CANDIDATE_COUNT: int = Field(ge=0)
    MANEUVER_FLAGGED_OBJECTS: int = Field(default=0, ge=0)
    MANEUVER_CANDIDATE_COUNT: int = Field(default=0, ge=0)
    ERRORED_GRID_STATES: int = Field(ge=0)
    GRID_PROPAGATIONS: int = Field(ge=0)
    REFINEMENT_PAIR_CALLS: int = Field(ge=0)
    TOTAL_PROPAGATIONS: int = Field(ge=0)
    WALL_TIME_S: float = Field(ge=0.0)
    PEAK_RSS_MB: float = Field(ge=0.0)
    PYTHON_VERSION: str = Field(default_factory=_runtime_python_version)
    LIBRARY_VERSIONS: dict[str, str] = Field(default_factory=_runtime_library_versions)
    PLATFORM: str = Field(default_factory=_runtime_platform)
    CHUNK_HOURS: float | None = Field(default=None, gt=0.0)
    CHECKSUM_VERIFIED: bool | None = None

    @field_validator("CREATION_DATE", "WINDOW_START_UTC", "WINDOW_END_UTC", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)


class ScreeningReport(BaseModel):
    """Top-level JSON screening report containing run summary and ranked candidates."""

    model_config = ConfigDict(allow_inf_nan=False)

    SCHEMA_VERSION: Literal["orbitguard-report-v1"] = "orbitguard-report-v1"
    OPERATIONAL_STATUS: Literal["NON_OPERATIONAL_SCREENING_CANDIDATE"] = (
        "NON_OPERATIONAL_SCREENING_CANDIDATE"
    )
    SUMMARY: RunSummary
    CANDIDATES: list[ConjunctionCandidate]


def sort_candidates(
    candidates: Sequence[ConjunctionCandidate],
) -> list[ConjunctionCandidate]:
    """Return candidates sorted deterministically by miss distance, TCA, and object IDs."""
    return sorted(
        candidates,
        key=lambda c: (
            c.MISS_DISTANCE_KM,
            c.TCA,
            c.OBJECT1.OBJECT_DESIGNATOR,
            c.OBJECT2.OBJECT_DESIGNATOR,
        ),
    )


def build_run_summary(
    stats: ScreeningStats,
    config: ScreeningConfig,
    *,
    catalog_sha256: str,
    candidates: Sequence[ConjunctionCandidate] = (),
    creation_date: datetime | None = None,
    propagator_name: str = "SGP4_WGS72",
    maneuver_flagged_objects: int = 0,
    chunk_hours: float | None = None,
    checksum_verified: bool | None = None,
) -> RunSummary:
    """Build a validated RunSummary from ScreeningStats, ScreeningConfig, and candidates."""
    created_utc = _normalize_utc(creation_date) if creation_date is not None else datetime.now(UTC)
    stale_count = sum(1 for c in candidates if c.OBJECT1.STALE_WARNING or c.OBJECT2.STALE_WARNING)
    maneuver_cand_count = sum(1 for c in candidates if c.MANEUVER_WARNING)
    return RunSummary(
        ORBITGUARD_VERSION=__version__,
        CREATION_DATE=created_utc,
        PROPAGATOR=propagator_name,
        INPUT_CATALOG_SHA256=catalog_sha256,
        CONFIG_SHA256=config.config_sha256(),
        WINDOW_START_UTC=config.t_start,
        WINDOW_END_UTC=config.t_end,
        COARSE_STEP_S=config.coarse_step_s,
        SCREENING_THRESHOLD_KM=config.threshold_km,
        COARSE_RADIUS_KM=config.coarse_radius_km,
        SHELL_MARGIN_KM=config.shell_margin_km,
        NUM_OBJECTS=stats.num_objects,
        NUM_EPOCHS=stats.num_epochs,
        TOTAL_PAIRS=stats.total_pairs,
        HOOTS_PAIRS_SURVIVING=stats.hoots_pairs_surviving,
        HOOTS_PAIRS_PRUNED=stats.hoots_pairs_pruned,
        COARSE_CANDIDATE_INTERVALS=stats.coarse_candidate_intervals,
        REFINED_ENCOUNTERS=stats.refined_encounters,
        STALE_CANDIDATE_COUNT=stale_count,
        MANEUVER_FLAGGED_OBJECTS=maneuver_flagged_objects,
        MANEUVER_CANDIDATE_COUNT=maneuver_cand_count,
        ERRORED_GRID_STATES=stats.errored_grid_states,
        GRID_PROPAGATIONS=stats.grid_propagations,
        REFINEMENT_PAIR_CALLS=stats.refinement_pair_calls,
        TOTAL_PROPAGATIONS=stats.total_propagations,
        WALL_TIME_S=stats.wall_time_s,
        PEAK_RSS_MB=stats.peak_rss_mb,
        CHUNK_HOURS=chunk_hours,
        CHECKSUM_VERIFIED=checksum_verified,
    )


def build_screening_report(
    candidates: Sequence[ConjunctionCandidate],
    stats: ScreeningStats,
    config: ScreeningConfig,
    *,
    catalog_sha256: str,
    creation_date: datetime | None = None,
    propagator_name: str = "SGP4_WGS72",
    maneuver_flagged_objects: int = 0,
    chunk_hours: float | None = None,
    checksum_verified: bool | None = None,
) -> ScreeningReport:
    """Assemble a deterministically ordered ScreeningReport ready for JSON export."""
    ordered = sort_candidates(candidates)
    summary = build_run_summary(
        stats,
        config,
        catalog_sha256=catalog_sha256,
        candidates=ordered,
        creation_date=creation_date,
        propagator_name=propagator_name,
        maneuver_flagged_objects=maneuver_flagged_objects,
        chunk_hours=chunk_hours,
        checksum_verified=checksum_verified,
    )
    return ScreeningReport(SUMMARY=summary, CANDIDATES=ordered)


def candidate_to_csv_row(candidate: ConjunctionCandidate) -> dict[str, object]:
    """Flatten a ConjunctionCandidate into a CSV row keyed by CSV_COLUMNS."""
    data = candidate.model_dump(mode="json")
    pos_teme = data["RELATIVE_POSITION_TEME_KM"]
    vel_teme = data["RELATIVE_VELOCITY_TEME_KMS"]
    pos_ric = data["RELATIVE_POSITION_RIC_KM"]
    combined_drift = data["COMBINED_INTRACK_DRIFT_KM"]
    obj1 = data["OBJECT1"]
    obj2 = data["OBJECT2"]
    obj1_drift = obj1["ESTIMATED_INTRACK_DRIFT_KM"]
    obj2_drift = obj2["ESTIMATED_INTRACK_DRIFT_KM"]

    return {
        "SCHEMA_VERSION": data["SCHEMA_VERSION"],
        "OPERATIONAL_STATUS": data["OPERATIONAL_STATUS"],
        "ORIGINATOR": data["ORIGINATOR"],
        "CREATION_DATE": data["CREATION_DATE"],
        "PROPAGATOR": data["PROPAGATOR"],
        "REF_FRAME": data["REF_FRAME"],
        "SCREENING_THRESHOLD_KM": data["SCREENING_THRESHOLD_KM"],
        "INPUT_CATALOG_SHA256": data["INPUT_CATALOG_SHA256"],
        "CONFIG_SHA256": data["CONFIG_SHA256"],
        "TCA": data["TCA"],
        "MISS_DISTANCE_KM": data["MISS_DISTANCE_KM"],
        "RELATIVE_SPEED_KMS": data["RELATIVE_SPEED_KMS"],
        "REL_POS_TEME_X_KM": pos_teme[0],
        "REL_POS_TEME_Y_KM": pos_teme[1],
        "REL_POS_TEME_Z_KM": pos_teme[2],
        "REL_VEL_TEME_X_KMS": vel_teme[0],
        "REL_VEL_TEME_Y_KMS": vel_teme[1],
        "REL_VEL_TEME_Z_KMS": vel_teme[2],
        "REL_POS_RIC_R_KM": pos_ric[0],
        "REL_POS_RIC_I_KM": pos_ric[1],
        "REL_POS_RIC_C_KM": pos_ric[2],
        "COMBINED_INTRACK_DRIFT_LOW_KM": combined_drift[0] if combined_drift else "",
        "COMBINED_INTRACK_DRIFT_HIGH_KM": combined_drift[1] if combined_drift else "",
        "MANEUVER_WARNING": data["MANEUVER_WARNING"],
        "HBR_KM": data["HBR_KM"] if data["HBR_KM"] is not None else "",
        "COLLISION_PROBABILITY": (
            data["COLLISION_PROBABILITY"] if data["COLLISION_PROBABILITY"] is not None else ""
        ),
        "PC_MAX": data["PC_MAX"] if data["PC_MAX"] is not None else "",
        "COVARIANCE_SOURCE": data["COVARIANCE_SOURCE"] or "",
        "OBJECT1_DESIGNATOR": obj1["OBJECT_DESIGNATOR"],
        "OBJECT1_NAME": obj1["OBJECT_NAME"],
        "OBJECT1_INTERNATIONAL_DESIGNATOR": obj1["INTERNATIONAL_DESIGNATOR"],
        "OBJECT1_EPOCH": obj1["EPOCH"],
        "OBJECT1_ELEMENT_AGE_DAYS": obj1["ELEMENT_AGE_DAYS"],
        "OBJECT1_STALE_WARNING": obj1["STALE_WARNING"],
        "OBJECT1_FRESHNESS_TIER": obj1["FRESHNESS_TIER"],
        "OBJECT1_INTRACK_DRIFT_LOW_KM": obj1_drift[0] if obj1_drift else "",
        "OBJECT1_INTRACK_DRIFT_HIGH_KM": obj1_drift[1] if obj1_drift else "",
        "OBJECT1_MANEUVER_FLAG": obj1["MANEUVER_FLAG"],
        "OBJECT2_DESIGNATOR": obj2["OBJECT_DESIGNATOR"],
        "OBJECT2_NAME": obj2["OBJECT_NAME"],
        "OBJECT2_INTERNATIONAL_DESIGNATOR": obj2["INTERNATIONAL_DESIGNATOR"],
        "OBJECT2_EPOCH": obj2["EPOCH"],
        "OBJECT2_ELEMENT_AGE_DAYS": obj2["ELEMENT_AGE_DAYS"],
        "OBJECT2_STALE_WARNING": obj2["STALE_WARNING"],
        "OBJECT2_FRESHNESS_TIER": obj2["FRESHNESS_TIER"],
        "OBJECT2_INTRACK_DRIFT_LOW_KM": obj2_drift[0] if obj2_drift else "",
        "OBJECT2_INTRACK_DRIFT_HIGH_KM": obj2_drift[1] if obj2_drift else "",
        "OBJECT2_MANEUVER_FLAG": obj2["MANEUVER_FLAG"],
    }


def write_json_report(report: ScreeningReport, path: Path | str) -> Path:
    """Write a ScreeningReport to a UTF-8 JSON file with deterministic candidate ordering."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_report = report.model_copy(update={"CANDIDATES": sort_candidates(report.CANDIDATES)})
    payload = json.dumps(ordered_report.model_dump(mode="json"), indent=2) + "\n"
    out_path.write_text(payload, encoding="utf-8")
    logger.info(
        "Wrote JSON screening report (%d candidates) to %s", len(report.CANDIDATES), out_path
    )
    return out_path


def load_json_report(path: Path | str) -> ScreeningReport:
    """Load and validate a ScreeningReport from a JSON file."""
    in_path = Path(path)
    raw = json.loads(in_path.read_text(encoding="utf-8"))
    return ScreeningReport.model_validate(raw)


def write_csv_report(
    candidates: Sequence[ConjunctionCandidate],
    path: Path | str,
) -> Path:
    """Write ConjunctionCandidate records to a deterministic flat CSV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sort_candidates(candidates)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(CSV_COLUMNS),
            lineterminator="\n",
        )
        writer.writeheader()
        for candidate in ordered:
            writer.writerow(candidate_to_csv_row(candidate))
    logger.info("Wrote CSV screening report (%d candidates) to %s", len(ordered), out_path)
    return out_path


def format_run_summary(summary: RunSummary) -> str:
    """Format a concise, human-readable multi-line run summary for CLI/log output."""
    prune_pct = (
        100.0 * summary.HOOTS_PAIRS_PRUNED / summary.TOTAL_PAIRS if summary.TOTAL_PAIRS > 0 else 0.0
    )
    lines = [
        f"ORBITGUARD {summary.ORBITGUARD_VERSION} — {summary.OPERATIONAL_STATUS}",
        (
            f"Window:       {summary.WINDOW_START_UTC.isoformat()} -> "
            f"{summary.WINDOW_END_UTC.isoformat()} "
            f"(dt={summary.COARSE_STEP_S:g} s, thresh={summary.SCREENING_THRESHOLD_KM:g} km, "
            f"R_coarse={summary.COARSE_RADIUS_KM:g} km)"
        ),
        (
            f"Catalog:      {summary.NUM_OBJECTS} objects, {summary.NUM_EPOCHS} epochs, "
            f"{summary.TOTAL_PAIRS} pairs"
        ),
        (
            f"Hoots filter: {summary.HOOTS_PAIRS_PRUNED} pruned ({prune_pct:.1f}%), "
            f"{summary.HOOTS_PAIRS_SURVIVING} surviving"
        ),
        (
            f"Screening:    {summary.COARSE_CANDIDATE_INTERVALS} coarse brackets -> "
            f"{summary.REFINED_ENCOUNTERS} candidates "
            f"({summary.STALE_CANDIDATE_COUNT} stale, "
            f"{summary.MANEUVER_CANDIDATE_COUNT} maneuver-flagged)"
            if (summary.MANEUVER_FLAGGED_OBJECTS > 0 or summary.MANEUVER_CANDIDATE_COUNT > 0)
            else (
                f"Screening:    {summary.COARSE_CANDIDATE_INTERVALS} coarse brackets -> "
                f"{summary.REFINED_ENCOUNTERS} candidates "
                f"({summary.STALE_CANDIDATE_COUNT} with stale elements)"
            )
        ),
        (
            f"Propagations: {summary.TOTAL_PROPAGATIONS} total "
            f"(grid={summary.GRID_PROPAGATIONS}, refine={2 * summary.REFINEMENT_PAIR_CALLS}, "
            f"errored={summary.ERRORED_GRID_STATES})"
        ),
        f"Performance:  {summary.WALL_TIME_S:.3f} s wall, {summary.PEAK_RSS_MB:.1f} MiB peak RSS",
        (
            f"Provenance:   catalog={summary.INPUT_CATALOG_SHA256[:12]}..., "
            f"config={summary.CONFIG_SHA256[:12]}..."
        ),
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CelesTrak SOCRATES Plus CSV loader & Tier-3 reconciliation (OG-15)
# ---------------------------------------------------------------------------

TIER3_MIN_RECALL: float = 0.95
TIER3_MAX_DTCA_S: float = 1.0
TIER3_MAX_DMISS_KM: float = 0.1
TIER3_MAX_DVREL_KMS: float = 0.01


class SocratesEvent(BaseModel):
    """Single close-approach row parsed from a CelesTrak SOCRATES Plus CSV report."""

    model_config = ConfigDict(allow_inf_nan=False)

    NORAD_CAT_ID_1: str = Field(min_length=1)
    OBJECT_NAME_1: str = ""
    DSE_1: float | None = None
    EPOCH_1: datetime | None = None
    NORAD_CAT_ID_2: str = Field(min_length=1)
    OBJECT_NAME_2: str = ""
    DSE_2: float | None = None
    EPOCH_2: datetime | None = None
    TCA: datetime
    MIN_RANGE_KM: float = Field(ge=0.0)
    REL_SPEED_KMS: float = Field(ge=0.0)
    MAX_PROB: float | None = None

    @field_validator("TCA", mode="after")
    @classmethod
    def _ensure_tca_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)

    @field_validator("EPOCH_1", "EPOCH_2", mode="after")
    @classmethod
    def _ensure_optional_epoch_utc(cls, value: datetime | None) -> datetime | None:
        return _normalize_utc(value) if value is not None else None


class SocratesMatch(BaseModel):
    """Paired OrbitGuard candidate vs. CelesTrak SOCRATES Plus reference event."""

    model_config = ConfigDict(allow_inf_nan=False)

    socrates: SocratesEvent
    candidate: ConjunctionCandidate
    dtca_s: float = Field(ge=0.0)
    dmiss_km: float = Field(ge=0.0)
    dvrel_kms: float = Field(ge=0.0)
    epoch_matched: bool
    max_epoch_diff_s: float | None = None


class SocratesValidationResult(BaseModel):
    """Aggregate Tier-3 SOCRATES Plus reconciliation metrics and matched events."""

    model_config = ConfigDict(allow_inf_nan=False)

    total_socrates_events: int = Field(ge=0)
    in_catalog_events: int = Field(ge=0)
    epoch_matched_events: int = Field(ge=0)
    epoch_mismatched_events: int = Field(ge=0)
    matched_count: int = Field(ge=0)
    epoch_matched_recalled: int = Field(ge=0)
    recall: float = Field(ge=0.0, le=1.0)
    overall_recall: float = Field(ge=0.0, le=1.0)
    max_dtca_s: float | None = None
    median_dtca_s: float | None = None
    max_dmiss_km: float | None = None
    median_dmiss_km: float | None = None
    max_dvrel_kms: float | None = None
    median_dvrel_kms: float | None = None
    passed_tier3_targets: bool
    matches: list[SocratesMatch]
    unmatched_epoch_matched: list[SocratesEvent]


def _parse_socrates_timestamp(raw: str) -> datetime:
    cleaned = raw.strip()
    if cleaned.endswith(" UTC"):
        cleaned = cleaned[:-4].strip()
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        msg = f"Invalid SOCRATES timestamp {raw!r}: {exc}"
        raise ValueError(msg) from exc
    return _normalize_utc(dt)


def _lookup_field(row: dict[str, str], aliases: tuple[str, ...]) -> str | None:
    for key in aliases:
        val = row.get(key)
        if val is not None and val.strip() != "":
            return val.strip()
    return None


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None or raw == "":
        return None
    return float(raw)


def load_socrates_csv(path: Path | str) -> list[SocratesEvent]:
    """Load close-approach events from a CelesTrak SOCRATES Plus CSV file."""
    in_path = Path(path)
    events: list[SocratesEvent] = []
    with in_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            msg = f"SOCRATES CSV {in_path} has no header row."
            raise ValueError(msg)

        for row_num, raw_row in enumerate(reader, start=2):
            norm = {
                k.strip().upper(): (v.strip() if v is not None else "")
                for k, v in raw_row.items()
                if k is not None
            }
            if not any(norm.values()):
                continue

            id1 = _lookup_field(norm, ("NORAD_CAT_ID_1", "CATNR_1", "OBJECT1_DESIGNATOR"))
            id2 = _lookup_field(norm, ("NORAD_CAT_ID_2", "CATNR_2", "OBJECT2_DESIGNATOR"))
            tca_raw = _lookup_field(norm, ("TCA", "TCA_UTC"))
            min_range_raw = _lookup_field(norm, ("MIN_RANGE", "MIN_RANGE_KM", "MISS_DISTANCE_KM"))
            rel_speed_raw = _lookup_field(
                norm, ("REL_SPEED", "REL_SPEED_KMS", "RELATIVE_SPEED_KMS")
            )

            missing = [
                name
                for name, val in (
                    ("NORAD_CAT_ID_1", id1),
                    ("NORAD_CAT_ID_2", id2),
                    ("TCA", tca_raw),
                    ("MIN_RANGE", min_range_raw),
                    ("REL_SPEED", rel_speed_raw),
                )
                if val is None
            ]
            if missing:
                msg = f"SOCRATES CSV row {row_num} missing required columns: {', '.join(missing)}"
                raise ValueError(msg)

            assert id1 is not None
            assert id2 is not None
            assert tca_raw is not None
            assert min_range_raw is not None
            assert rel_speed_raw is not None

            tca = _parse_socrates_timestamp(tca_raw)
            dse_1 = _parse_optional_float(_lookup_field(norm, ("DSE_1",)))
            dse_2 = _parse_optional_float(_lookup_field(norm, ("DSE_2",)))

            ep1_raw = _lookup_field(norm, ("EPOCH_1", "OBJECT1_EPOCH"))
            ep2_raw = _lookup_field(norm, ("EPOCH_2", "OBJECT2_EPOCH"))
            epoch_1 = (
                _parse_socrates_timestamp(ep1_raw)
                if ep1_raw is not None
                else (tca - timedelta(days=dse_1) if dse_1 is not None else None)
            )
            epoch_2 = (
                _parse_socrates_timestamp(ep2_raw)
                if ep2_raw is not None
                else (tca - timedelta(days=dse_2) if dse_2 is not None else None)
            )

            events.append(
                SocratesEvent(
                    NORAD_CAT_ID_1=id1,
                    OBJECT_NAME_1=_lookup_field(norm, ("OBJECT_NAME_1", "NAME_1")) or "",
                    DSE_1=dse_1,
                    EPOCH_1=epoch_1,
                    NORAD_CAT_ID_2=id2,
                    OBJECT_NAME_2=_lookup_field(norm, ("OBJECT_NAME_2", "NAME_2")) or "",
                    DSE_2=dse_2,
                    EPOCH_2=epoch_2,
                    TCA=tca,
                    MIN_RANGE_KM=float(min_range_raw),
                    REL_SPEED_KMS=float(rel_speed_raw),
                    MAX_PROB=_parse_optional_float(_lookup_field(norm, ("MAX_PROB",))),
                )
            )

    logger.info("Loaded %d SOCRATES Plus events from %s", len(events), in_path)
    return events


def _pair_key(id_a: str, id_b: str) -> tuple[str, str]:
    a, b = id_a.strip(), id_b.strip()
    return (a, b) if a <= b else (b, a)


def _compute_epoch_diff_s(
    event: SocratesEvent,
    epoch_by_id: dict[str, datetime],
) -> float | None:
    diffs: list[float] = []
    if event.EPOCH_1 is not None and event.NORAD_CAT_ID_1 in epoch_by_id:
        diffs.append(abs((epoch_by_id[event.NORAD_CAT_ID_1] - event.EPOCH_1).total_seconds()))
    if event.EPOCH_2 is not None and event.NORAD_CAT_ID_2 in epoch_by_id:
        diffs.append(abs((epoch_by_id[event.NORAD_CAT_ID_2] - event.EPOCH_2).total_seconds()))
    return max(diffs) if diffs else None


def reconcile_socrates(
    candidates: Sequence[ConjunctionCandidate],
    socrates_events: Sequence[SocratesEvent],
    *,
    catalog_records: Sequence[OMMRecord] | None = None,
    tca_match_window_s: float = 60.0,
    epoch_tol_s: float = 60.0,
) -> SocratesValidationResult:
    """Reconcile OrbitGuard candidates against CelesTrak SOCRATES Plus events."""
    if tca_match_window_s <= 0.0:
        msg = f"tca_match_window_s must be strictly positive, got {tca_match_window_s}"
        raise ValueError(msg)
    if epoch_tol_s < 0.0:
        msg = f"epoch_tol_s must be non-negative, got {epoch_tol_s}"
        raise ValueError(msg)

    catalog_ids: set[str] | None = None
    epoch_by_id: dict[str, datetime] = {}
    if catalog_records is not None:
        catalog_ids = {str(rec.NORAD_CAT_ID) for rec in catalog_records}
        epoch_by_id = {str(rec.NORAD_CAT_ID): rec.EPOCH for rec in catalog_records}
    else:
        for cand in candidates:
            epoch_by_id[cand.OBJECT1.OBJECT_DESIGNATOR] = cand.OBJECT1.EPOCH
            epoch_by_id[cand.OBJECT2.OBJECT_DESIGNATOR] = cand.OBJECT2.EPOCH

    by_pair: dict[tuple[str, str], list[tuple[int, ConjunctionCandidate]]] = {}
    for idx, cand in enumerate(candidates):
        key = _pair_key(cand.OBJECT1.OBJECT_DESIGNATOR, cand.OBJECT2.OBJECT_DESIGNATOR)
        by_pair.setdefault(key, []).append((idx, cand))

    in_catalog: list[SocratesEvent] = []
    for ev in socrates_events:
        if catalog_ids is not None and (
            ev.NORAD_CAT_ID_1 not in catalog_ids or ev.NORAD_CAT_ID_2 not in catalog_ids
        ):
            continue
        in_catalog.append(ev)

    used_candidate_indices: set[int] = set()
    matches: list[SocratesMatch] = []
    unmatched_epoch_matched: list[SocratesEvent] = []
    epoch_matched_events = 0
    epoch_mismatched_events = 0

    for ev in in_catalog:
        max_ep_diff = _compute_epoch_diff_s(ev, epoch_by_id)
        is_epoch_matched = max_ep_diff is None or max_ep_diff <= epoch_tol_s
        if is_epoch_matched:
            epoch_matched_events += 1
        else:
            epoch_mismatched_events += 1

        pair_cands = by_pair.get(_pair_key(ev.NORAD_CAT_ID_1, ev.NORAD_CAT_ID_2), [])
        best_idx: int | None = None
        best_cand: ConjunctionCandidate | None = None
        best_dtca = tca_match_window_s + 1.0

        for cand_idx, cand in pair_cands:
            if cand_idx in used_candidate_indices:
                continue
            dtca = abs((cand.TCA - ev.TCA).total_seconds())
            if dtca <= tca_match_window_s and dtca < best_dtca:
                best_dtca = dtca
                best_idx = cand_idx
                best_cand = cand

        if best_cand is not None and best_idx is not None:
            used_candidate_indices.add(best_idx)
            # If catalog_records wasn't provided, refine epoch diff from matched candidate directly
            if catalog_records is None and max_ep_diff is None:
                cand_epochs = {
                    best_cand.OBJECT1.OBJECT_DESIGNATOR: best_cand.OBJECT1.EPOCH,
                    best_cand.OBJECT2.OBJECT_DESIGNATOR: best_cand.OBJECT2.EPOCH,
                }
                max_ep_diff = _compute_epoch_diff_s(ev, cand_epochs)
                if max_ep_diff is not None and max_ep_diff > epoch_tol_s:
                    is_epoch_matched = False
                    epoch_matched_events -= 1
                    epoch_mismatched_events += 1

            matches.append(
                SocratesMatch(
                    socrates=ev,
                    candidate=best_cand,
                    dtca_s=best_dtca,
                    dmiss_km=abs(best_cand.MISS_DISTANCE_KM - ev.MIN_RANGE_KM),
                    dvrel_kms=abs(best_cand.RELATIVE_SPEED_KMS - ev.REL_SPEED_KMS),
                    epoch_matched=is_epoch_matched,
                    max_epoch_diff_s=max_ep_diff,
                )
            )
        elif is_epoch_matched:
            unmatched_epoch_matched.append(ev)

    em_matches = [m for m in matches if m.epoch_matched]
    epoch_matched_recalled = len(em_matches)
    recall = epoch_matched_recalled / epoch_matched_events if epoch_matched_events > 0 else 0.0
    overall_recall = len(matches) / len(in_catalog) if in_catalog else 0.0

    dtcas = [m.dtca_s for m in em_matches]
    dmisses = [m.dmiss_km for m in em_matches]
    dvrels = [m.dvrel_kms for m in em_matches]

    max_dtca = max(dtcas) if dtcas else None
    med_dtca = statistics.median(dtcas) if dtcas else None
    max_dmiss = max(dmisses) if dmisses else None
    med_dmiss = statistics.median(dmisses) if dmisses else None
    max_dvrel = max(dvrels) if dvrels else None
    med_dvrel = statistics.median(dvrels) if dvrels else None

    passed = (
        epoch_matched_events > 0
        and recall >= TIER3_MIN_RECALL
        and max_dtca is not None
        and max_dtca <= TIER3_MAX_DTCA_S
        and max_dmiss is not None
        and max_dmiss <= TIER3_MAX_DMISS_KM
        and max_dvrel is not None
        and max_dvrel <= TIER3_MAX_DVREL_KMS
    )

    return SocratesValidationResult(
        total_socrates_events=len(socrates_events),
        in_catalog_events=len(in_catalog),
        epoch_matched_events=epoch_matched_events,
        epoch_mismatched_events=epoch_mismatched_events,
        matched_count=len(matches),
        epoch_matched_recalled=epoch_matched_recalled,
        recall=recall,
        overall_recall=overall_recall,
        max_dtca_s=max_dtca,
        median_dtca_s=med_dtca,
        max_dmiss_km=max_dmiss,
        median_dmiss_km=med_dmiss,
        max_dvrel_kms=max_dvrel,
        median_dvrel_kms=med_dvrel,
        passed_tier3_targets=passed,
        matches=matches,
        unmatched_epoch_matched=unmatched_epoch_matched,
    )


def format_socrates_summary(result: SocratesValidationResult) -> str:
    """Format a concise CLI summary of SOCRATES Plus Tier-3 reconciliation metrics."""
    status = "PASS" if result.passed_tier3_targets else "FAIL"
    dtca_str = (
        f"max={result.max_dtca_s:.4f} s, median={result.median_dtca_s:.4f} s"
        if result.max_dtca_s is not None and result.median_dtca_s is not None
        else "n/a"
    )
    dmiss_str = (
        f"max={result.max_dmiss_km:.5f} km, median={result.median_dmiss_km:.5f} km"
        if result.max_dmiss_km is not None and result.median_dmiss_km is not None
        else "n/a"
    )
    dvrel_str = (
        f"max={result.max_dvrel_kms:.6f} km/s, median={result.median_dvrel_kms:.6f} km/s"
        if result.max_dvrel_kms is not None and result.median_dvrel_kms is not None
        else "n/a"
    )
    lines = [
        f"ORBITGUARD SOCRATES Plus Reconciliation — Tier-3 Status: {status}",
        (
            f"Events:       {result.total_socrates_events} total, "
            f"{result.in_catalog_events} in-catalog "
            f"({result.epoch_matched_events} epoch-matched, "
            f"{result.epoch_mismatched_events} epoch-mismatched)"
        ),
        (
            f"Recall:       {100.0 * result.recall:.2f}% "
            f"({result.epoch_matched_recalled}/{result.epoch_matched_events} epoch-matched; "
            f"target >= {100.0 * TIER3_MIN_RECALL:.0f}%)"
        ),
        f"|dTCA|:       {dtca_str} (target <= {TIER3_MAX_DTCA_S:g} s)",
        f"|dMiss|:      {dmiss_str} (target <= {TIER3_MAX_DMISS_KM:g} km)",
        f"|dVrel|:      {dvrel_str} (target <= {TIER3_MAX_DVREL_KMS:g} km/s)",
    ]
    return "\n".join(lines)
