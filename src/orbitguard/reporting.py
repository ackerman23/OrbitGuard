"""CDM-inspired JSON/CSV reporting, run summaries, and CelesTrak SOCRATES Plus reconciliation."""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from orbitguard import __version__
from orbitguard.models import ConjunctionCandidate, ScreeningConfig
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
    "OBJECT1_DESIGNATOR",
    "OBJECT1_NAME",
    "OBJECT1_INTERNATIONAL_DESIGNATOR",
    "OBJECT1_EPOCH",
    "OBJECT1_ELEMENT_AGE_DAYS",
    "OBJECT1_STALE_WARNING",
    "OBJECT2_DESIGNATOR",
    "OBJECT2_NAME",
    "OBJECT2_INTERNATIONAL_DESIGNATOR",
    "OBJECT2_EPOCH",
    "OBJECT2_ELEMENT_AGE_DAYS",
    "OBJECT2_STALE_WARNING",
)


def _normalize_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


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
    ERRORED_GRID_STATES: int = Field(ge=0)
    GRID_PROPAGATIONS: int = Field(ge=0)
    REFINEMENT_PAIR_CALLS: int = Field(ge=0)
    TOTAL_PROPAGATIONS: int = Field(ge=0)
    WALL_TIME_S: float = Field(ge=0.0)
    PEAK_RSS_MB: float = Field(ge=0.0)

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
) -> RunSummary:
    """Build a validated RunSummary from ScreeningStats, ScreeningConfig, and candidates."""
    created_utc = _normalize_utc(creation_date) if creation_date is not None else datetime.now(UTC)
    stale_count = sum(1 for c in candidates if c.OBJECT1.STALE_WARNING or c.OBJECT2.STALE_WARNING)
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
        ERRORED_GRID_STATES=stats.errored_grid_states,
        GRID_PROPAGATIONS=stats.grid_propagations,
        REFINEMENT_PAIR_CALLS=stats.refinement_pair_calls,
        TOTAL_PROPAGATIONS=stats.total_propagations,
        WALL_TIME_S=stats.wall_time_s,
        PEAK_RSS_MB=stats.peak_rss_mb,
    )


def build_screening_report(
    candidates: Sequence[ConjunctionCandidate],
    stats: ScreeningStats,
    config: ScreeningConfig,
    *,
    catalog_sha256: str,
    creation_date: datetime | None = None,
    propagator_name: str = "SGP4_WGS72",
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
    )
    return ScreeningReport(SUMMARY=summary, CANDIDATES=ordered)


def candidate_to_csv_row(candidate: ConjunctionCandidate) -> dict[str, object]:
    """Flatten a ConjunctionCandidate into a CSV row keyed by CSV_COLUMNS."""
    data = candidate.model_dump(mode="json")
    pos_teme = data["RELATIVE_POSITION_TEME_KM"]
    vel_teme = data["RELATIVE_VELOCITY_TEME_KMS"]
    pos_ric = data["RELATIVE_POSITION_RIC_KM"]
    obj1 = data["OBJECT1"]
    obj2 = data["OBJECT2"]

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
        "OBJECT1_DESIGNATOR": obj1["OBJECT_DESIGNATOR"],
        "OBJECT1_NAME": obj1["OBJECT_NAME"],
        "OBJECT1_INTERNATIONAL_DESIGNATOR": obj1["INTERNATIONAL_DESIGNATOR"],
        "OBJECT1_EPOCH": obj1["EPOCH"],
        "OBJECT1_ELEMENT_AGE_DAYS": obj1["ELEMENT_AGE_DAYS"],
        "OBJECT1_STALE_WARNING": obj1["STALE_WARNING"],
        "OBJECT2_DESIGNATOR": obj2["OBJECT_DESIGNATOR"],
        "OBJECT2_NAME": obj2["OBJECT_NAME"],
        "OBJECT2_INTERNATIONAL_DESIGNATOR": obj2["INTERNATIONAL_DESIGNATOR"],
        "OBJECT2_EPOCH": obj2["EPOCH"],
        "OBJECT2_ELEMENT_AGE_DAYS": obj2["ELEMENT_AGE_DAYS"],
        "OBJECT2_STALE_WARNING": obj2["STALE_WARNING"],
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
            f"({summary.STALE_CANDIDATE_COUNT} with stale elements)"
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
