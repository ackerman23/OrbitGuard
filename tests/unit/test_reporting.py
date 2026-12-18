"""Unit tests for CDM-inspired JSON/CSV reporting and run summaries (OG-11)."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from orbitguard import __version__
from orbitguard.models import ConjunctionCandidate, ObjectSummary, OMMRecord, ScreeningConfig
from orbitguard.propagator import SGP4Propagator
from orbitguard.reporting import (
    CSV_COLUMNS,
    build_run_summary,
    build_screening_report,
    format_run_summary,
    load_json_report,
    sort_candidates,
    write_csv_report,
    write_json_report,
)
from orbitguard.screening import (
    ScreeningStats,
    build_conjunction_candidates,
    screen_catalog,
)

T0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
CATALOG_SHA = "b" * 64


def _sample_config() -> ScreeningConfig:
    return ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(hours=2),
        coarse_step_s=30.0,
        threshold_km=5.0,
    )


def _sample_stats(*, total_pairs: int = 300, refined: int = 2) -> ScreeningStats:
    pruned = 140 if total_pairs == 300 else 0
    surviving = total_pairs - pruned
    return ScreeningStats(
        num_objects=25 if total_pairs == 300 else 1,
        num_epochs=241,
        total_pairs=total_pairs,
        hoots_pairs_surviving=surviving,
        hoots_pairs_pruned=pruned,
        coarse_candidate_intervals=18 if refined else 0,
        refined_encounters=refined,
        errored_grid_states=0,
        grid_propagations=6025,
        refinement_pair_calls=90,
        total_propagations=6205,
        wall_time_s=0.142,
        peak_rss_mb=118.4,
    )


def _make_candidate(
    *,
    miss_km: float,
    tca_offset_s: float,
    id1: str,
    id2: str,
    stale2: bool = False,
    cfg: ScreeningConfig | None = None,
) -> ConjunctionCandidate:
    config = cfg or _sample_config()
    tca = T0 + timedelta(seconds=tca_offset_s)
    return ConjunctionCandidate(
        CREATION_DATE=T0,
        SCREENING_THRESHOLD_KM=config.threshold_km,
        INPUT_CATALOG_SHA256=CATALOG_SHA,
        CONFIG_SHA256=config.config_sha256(),
        TCA=tca,
        MISS_DISTANCE_KM=miss_km,
        RELATIVE_SPEED_KMS=14.85,
        RELATIVE_POSITION_TEME_KM=(miss_km, 0.0, 0.0),
        RELATIVE_VELOCITY_TEME_KMS=(0.0, -14.85, 0.0),
        RELATIVE_POSITION_RIC_KM=(miss_km, 0.1, -0.2),
        OBJECT1=ObjectSummary(
            OBJECT_DESIGNATOR=id1,
            OBJECT_NAME=f"SAT-{id1}",
            INTERNATIONAL_DESIGNATOR="2026-001A",
            EPOCH=T0 - timedelta(days=1),
            ELEMENT_AGE_DAYS=1.0 + tca_offset_s / 86400.0,
            STALE_WARNING=False,
        ),
        OBJECT2=ObjectSummary(
            OBJECT_DESIGNATOR=id2,
            OBJECT_NAME=f"SAT-{id2}",
            INTERNATIONAL_DESIGNATOR="2026-002A",
            EPOCH=T0 - timedelta(days=10 if stale2 else 2),
            ELEMENT_AGE_DAYS=(10.0 if stale2 else 2.0) + tca_offset_s / 86400.0,
            STALE_WARNING=stale2,
        ),
    )


def test_build_run_summary_and_screening_report() -> None:
    cfg = _sample_config()
    stats = _sample_stats()
    c_far = _make_candidate(miss_km=3.5, tca_offset_s=120.0, id1="25544", id2="48274", stale2=False)
    c_close = _make_candidate(
        miss_km=1.1, tca_offset_s=450.0, id1="25544", id2="100123", stale2=True
    )

    report = build_screening_report(
        [c_far, c_close],
        stats,
        cfg,
        catalog_sha256=CATALOG_SHA,
        creation_date=T0,
    )

    assert report.SCHEMA_VERSION == "orbitguard-report-v1"
    assert report.OPERATIONAL_STATUS == "NON_OPERATIONAL_SCREENING_CANDIDATE"
    assert __version__ == report.SUMMARY.ORBITGUARD_VERSION
    assert report.SUMMARY.INPUT_CATALOG_SHA256 == CATALOG_SHA
    assert cfg.config_sha256() == report.SUMMARY.CONFIG_SHA256
    assert report.SUMMARY.NUM_OBJECTS == 25
    assert report.SUMMARY.HOOTS_PAIRS_PRUNED == 140
    assert report.SUMMARY.HOOTS_PAIRS_SURVIVING == 160
    assert report.SUMMARY.STALE_CANDIDATE_COUNT == 1
    assert report.SUMMARY.TOTAL_PROPAGATIONS == 6205
    # Candidates must be sorted closest-first
    assert [c.MISS_DISTANCE_KM for c in report.CANDIDATES] == [1.1, 3.5]


def test_json_report_roundtrip_and_deterministic_ordering(tmp_path: Path) -> None:
    cfg = _sample_config()
    stats = _sample_stats(refined=3)
    c1 = _make_candidate(miss_km=1.0, tca_offset_s=100.0, id1="25544", id2="100001")
    c2 = _make_candidate(miss_km=1.0, tca_offset_s=200.0, id1="25544", id2="100002")
    c3 = _make_candidate(miss_km=2.5, tca_offset_s=50.0, id1="25544", id2="100003")

    rep_a = build_screening_report(
        [c3, c2, c1], stats, cfg, catalog_sha256=CATALOG_SHA, creation_date=T0
    )
    rep_b = build_screening_report(
        [c1, c3, c2], stats, cfg, catalog_sha256=CATALOG_SHA, creation_date=T0
    )

    path_a = write_json_report(rep_a, tmp_path / "nested" / "report_a.json")
    path_b = write_json_report(rep_b, tmp_path / "report_b.json")

    raw_a = path_a.read_text(encoding="utf-8")
    raw_b = path_b.read_text(encoding="utf-8")
    assert raw_a == raw_b

    parsed = json.loads(raw_a)
    assert parsed["OPERATIONAL_STATUS"] == "NON_OPERATIONAL_SCREENING_CANDIDATE"
    assert "MISS_DISTANCE_KM" in parsed["CANDIDATES"][0]
    assert "RELATIVE_SPEED_KMS" in parsed["CANDIDATES"][0]
    assert "RELATIVE_POSITION_RIC_KM" in parsed["CANDIDATES"][0]

    loaded = load_json_report(path_a)
    assert loaded == rep_a
    assert [c.OBJECT2.OBJECT_DESIGNATOR for c in loaded.CANDIDATES] == [
        "100001",
        "100002",
        "100003",
    ]


def test_csv_report_schema_unit_suffixes_and_deterministic_ordering(tmp_path: Path) -> None:
    c1 = _make_candidate(miss_km=0.8, tca_offset_s=300.0, id1="25544", id2="100456", stale2=True)
    c2 = _make_candidate(miss_km=2.4, tca_offset_s=100.0, id1="25544", id2="48274", stale2=False)

    csv_a = write_csv_report([c2, c1], tmp_path / "out_a.csv")
    csv_b = write_csv_report([c1, c2], tmp_path / "out_b.csv")

    assert csv_a.read_text(encoding="utf-8") == csv_b.read_text(encoding="utf-8")

    with csv_a.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == CSV_COLUMNS
        rows = list(reader)

    assert len(rows) == 2
    first = rows[0]
    assert first["OPERATIONAL_STATUS"] == "NON_OPERATIONAL_SCREENING_CANDIDATE"
    assert first["INPUT_CATALOG_SHA256"] == CATALOG_SHA
    assert float(first["MISS_DISTANCE_KM"]) == 0.8
    assert float(first["RELATIVE_SPEED_KMS"]) == 14.85
    assert float(first["REL_POS_RIC_R_KM"]) == 0.8
    assert float(first["REL_POS_RIC_I_KM"]) == 0.1
    assert float(first["REL_POS_RIC_C_KM"]) == -0.2
    assert first["OBJECT1_DESIGNATOR"] == "25544"
    assert first["OBJECT2_DESIGNATOR"] == "100456"
    assert first["OBJECT1_STALE_WARNING"] == "False"
    assert first["OBJECT2_STALE_WARNING"] == "True"
    # Verify explicit unit suffixes on distance, speed, and age columns
    for col in (
        "SCREENING_THRESHOLD_KM",
        "MISS_DISTANCE_KM",
        "REL_POS_TEME_X_KM",
        "REL_POS_RIC_R_KM",
    ):
        assert col.endswith("_KM")
    for col in ("RELATIVE_SPEED_KMS", "REL_VEL_TEME_X_KMS"):
        assert col.endswith("_KMS")
    for col in ("OBJECT1_ELEMENT_AGE_DAYS", "OBJECT2_ELEMENT_AGE_DAYS"):
        assert col.endswith("_DAYS")


def test_empty_candidates_json_and_csv(tmp_path: Path) -> None:
    cfg = _sample_config()
    stats = _sample_stats(total_pairs=0, refined=0)
    report = build_screening_report([], stats, cfg, catalog_sha256=CATALOG_SHA, creation_date=T0)

    json_path = write_json_report(report, tmp_path / "empty.json")
    csv_path = write_csv_report([], tmp_path / "empty.csv")

    loaded = load_json_report(json_path)
    assert loaded.CANDIDATES == []
    assert loaded.SUMMARY.REFINED_ENCOUNTERS == 0

    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == CSV_COLUMNS
        assert list(reader) == []


def test_format_run_summary_contains_key_diagnostics() -> None:
    cfg = _sample_config()
    summary = build_run_summary(
        _sample_stats(),
        cfg,
        catalog_sha256=CATALOG_SHA,
        creation_date=T0,
    )
    text = format_run_summary(summary)
    assert "NON_OPERATIONAL_SCREENING_CANDIDATE" in text
    assert "25 objects" in text
    assert "140 pruned (46.7%)" in text
    assert "6205 total" in text
    assert "0.142 s wall" in text
    assert "118.4 MiB peak RSS" in text
    assert CATALOG_SHA[:12] in text

    # Zero-pair catalog must not divide by zero
    zero_summary = build_run_summary(
        _sample_stats(total_pairs=0, refined=0),
        cfg,
        catalog_sha256=CATALOG_SHA,
        creation_date=T0,
    )
    assert "0 pruned (0.0%)" in format_run_summary(zero_summary)


def test_end_to_end_screen_catalog_to_json_and_csv(tmp_path: Path) -> None:
    records = [
        OMMRecord.model_validate(
            {
                "OBJECT_NAME": "POLAR-A",
                "OBJECT_ID": "2026-001A",
                "NORAD_CAT_ID": 25544,
                "EPOCH": T0.isoformat(),
                "MEAN_MOTION": 15.15,
                "ECCENTRICITY": 0.0005,
                "INCLINATION": 90.0,
                "RA_OF_ASC_NODE": 0.0,
                "ARG_OF_PERICENTER": 0.0,
                "MEAN_ANOMALY": 0.0,
                "BSTAR": 0.0001,
            }
        ),
        OMMRecord.model_validate(
            {
                "OBJECT_NAME": "POLAR-B",
                "OBJECT_ID": "2026-002A",
                "NORAD_CAT_ID": 100482,
                "EPOCH": (T0 - timedelta(days=9)).isoformat(),
                "MEAN_MOTION": 15.15,
                "ECCENTRICITY": 0.0005,
                "INCLINATION": 90.0,
                "RA_OF_ASC_NODE": 180.0,
                "ARG_OF_PERICENTER": 0.0,
                "MEAN_ANOMALY": 0.0,
                "BSTAR": 0.0001,
            }
        ),
    ]
    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(hours=2),
        coarse_step_s=60.0,
        threshold_km=25.0,
    )
    prop = SGP4Propagator.from_omm_records(records)
    result = screen_catalog(prop, cfg, records=records)
    candidates = build_conjunction_candidates(
        result.encounters,
        records,
        cfg,
        catalog_sha256=CATALOG_SHA,
        creation_date=T0,
    )
    report = build_screening_report(
        candidates,
        result.stats,
        cfg,
        catalog_sha256=CATALOG_SHA,
        creation_date=T0,
    )
    json_path = write_json_report(report, tmp_path / "run.json")
    csv_path = write_csv_report(report.CANDIDATES, tmp_path / "run.csv")

    loaded = load_json_report(json_path)
    assert len(loaded.CANDIDATES) >= 1
    assert len(loaded.CANDIDATES) == loaded.SUMMARY.REFINED_ENCOUNTERS
    assert len(loaded.CANDIDATES) == loaded.SUMMARY.STALE_CANDIDATE_COUNT
    assert sort_candidates(candidates) == loaded.CANDIDATES

    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(loaded.CANDIDATES)
    assert rows[0]["OBJECT2_DESIGNATOR"] == "100482"
    assert rows[0]["OBJECT2_STALE_WARNING"] == "True"
