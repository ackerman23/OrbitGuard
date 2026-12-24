"""Offline unit tests for GP freshness grading, empirical drift band, and maneuver detection."""

from __future__ import annotations

import csv
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

import orbitguard.cli as cli_module
from orbitguard.catalog import detect_maneuver_jumps
from orbitguard.models import (
    ConjunctionCandidate,
    ObjectSummary,
    OMMRecord,
    ScreeningConfig,
    classify_freshness,
    combine_intrack_drift_km,
    estimate_intrack_drift_km,
)
from orbitguard.reporting import (
    CSV_COLUMNS,
    build_screening_report,
    format_run_summary,
    load_json_report,
    write_csv_report,
)
from orbitguard.screening import (
    PairEncounter,
    ScreeningStats,
    build_conjunction_candidates,
)

T0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
runner = CliRunner()


def _make_omm(
    *,
    norad_id: int = 25544,
    name: str = "ISS (ZARYA)",
    epoch: datetime = T0,
    mean_motion: float = 15.5,
    eccentricity: float = 0.0005,
    inclination: float = 51.64,
    raan: float = 120.0,
    argp: float = 45.0,
    mean_anomaly: float = 10.0,
) -> OMMRecord:
    return OMMRecord(
        OBJECT_NAME=name,
        OBJECT_ID="1998-067A",
        NORAD_CAT_ID=str(norad_id),
        EPOCH=epoch,
        MEAN_MOTION=mean_motion,
        ECCENTRICITY=eccentricity,
        INCLINATION=inclination,
        RA_OF_ASC_NODE=raan,
        ARG_OF_PERICENTER=argp,
        MEAN_ANOMALY=mean_anomaly,
    )


@pytest.mark.parametrize(
    ("age_days", "expected_tier"),
    [
        (0.0, "FRESH"),
        (0.25, "FRESH"),
        (-0.49, "FRESH"),
        (0.5, "MODERATE"),
        (1.5, "MODERATE"),
        (3.0, "MODERATE"),
        (3.01, "AGING"),
        (5.5, "AGING"),
        (7.0, "AGING"),
        (7.01, "STALE"),
        (-10.0, "STALE"),
    ],
)
def test_classify_freshness_tiers(age_days: float, expected_tier: str) -> None:
    assert classify_freshness(age_days) == expected_tier


def test_empirical_intrack_drift_band_and_combination() -> None:
    low, high = estimate_intrack_drift_km(2.0)
    assert low == pytest.approx(2.0)
    assert high == pytest.approx(6.0)

    # Negative age (future epoch relative to ref_time) uses |age_days|
    assert estimate_intrack_drift_km(-1.5) == pytest.approx((1.5, 4.5))

    # RSS combination of two independent bands
    comb_low, comb_high = combine_intrack_drift_km((3.0, 9.0), (4.0, 12.0))
    assert comb_low == pytest.approx(5.0)
    assert comb_high == pytest.approx(15.0)

    with pytest.raises(ValueError, match="Drift rates"):
        estimate_intrack_drift_km(1.0, low_rate_km_per_day=4.0, high_rate_km_per_day=2.0)
    with pytest.raises(ValueError, match="Drift rates"):
        estimate_intrack_drift_km(1.0, low_rate_km_per_day=-1.0, high_rate_km_per_day=2.0)


def test_omm_record_freshness_drift_and_sma() -> None:
    rec = _make_omm(mean_motion=15.5)
    # ISS-like ~418 km altitude -> semi-major axis ~6796 km
    sma_km = rec.semi_major_axis_km()
    assert 6780.0 < sma_km < 6815.0

    assert rec.freshness_tier(T0 + timedelta(hours=6)) == "FRESH"
    assert rec.freshness_tier(T0 + timedelta(hours=24)) == "MODERATE"
    assert rec.freshness_tier(T0 + timedelta(days=5)) == "AGING"
    assert rec.freshness_tier(T0 + timedelta(days=9)) == "STALE"

    drift = rec.estimated_intrack_drift_km(T0 + timedelta(hours=36))
    assert drift == pytest.approx((1.5, 4.5))


def test_detect_maneuver_jumps_synthetic_scenarios() -> None:
    prev_epoch = T0 - timedelta(hours=12)
    curr_epoch = T0

    # 1. LEO reboost: mean motion drops -> semi-major axis rises by ~2.9 km
    sat_reboost_prev = _make_omm(norad_id=25544, name="ISS", epoch=prev_epoch, mean_motion=15.5000)
    sat_reboost_curr = _make_omm(norad_id=25544, name="ISS", epoch=curr_epoch, mean_motion=15.4900)

    # 2. Quiet LEO satellite with tiny natural drag (< 0.05 km)
    sat_quiet_prev = _make_omm(norad_id=40001, name="QUIET-SAT", epoch=prev_epoch, mean_motion=15.0)
    sat_quiet_curr = _make_omm(
        norad_id=40001, name="QUIET-SAT", epoch=curr_epoch, mean_motion=15.0001
    )

    # 3. GEO station-keeping: |Δa| >= 0.5 km even though |Δn| is tiny (~1.8e-5 rev/day)
    geo_prev = _make_omm(norad_id=50001, name="GEO-SAT", epoch=prev_epoch, mean_motion=1.00270)
    geo_curr = _make_omm(norad_id=50001, name="GEO-SAT", epoch=curr_epoch, mean_motion=1.00265)

    # 4. Unchanged epoch (should be skipped even if elements differ)
    same_ep_prev = _make_omm(norad_id=60001, name="SAME-EP", epoch=curr_epoch, mean_motion=15.2)
    same_ep_curr = _make_omm(norad_id=60001, name="SAME-EP", epoch=curr_epoch, mean_motion=15.0)

    jumps = detect_maneuver_jumps(
        [sat_reboost_prev, sat_quiet_prev, geo_prev, same_ep_prev],
        [sat_reboost_curr, sat_quiet_curr, geo_curr, same_ep_curr],
        delta_a_threshold_km=0.5,
        delta_n_threshold_rev_day=0.001,
    )

    assert set(jumps.keys()) == {"25544", "50001"}

    iss_jump = jumps["25544"]
    assert iss_jump.DELTA_A_KM > 2.0
    assert pytest.approx(-0.01) == iss_jump.DELTA_N_REV_DAY
    assert pytest.approx(12.0) == iss_jump.EPOCH_GAP_HOURS
    assert set(iss_jump.TRIGGERED_BY) == {"DELTA_A", "DELTA_N"}

    geo_jump = jumps["50001"]
    assert abs(geo_jump.DELTA_A_KM) >= 0.5
    assert abs(geo_jump.DELTA_N_REV_DAY) < 0.001
    assert geo_jump.TRIGGERED_BY == ("DELTA_A",)

    with pytest.raises(ValueError, match="delta_a_threshold_km"):
        detect_maneuver_jumps([], [], delta_a_threshold_km=0.0)
    with pytest.raises(ValueError, match="delta_n_threshold_rev_day"):
        detect_maneuver_jumps([], [], delta_n_threshold_rev_day=-0.1)
    with pytest.raises(ValueError, match="min_epoch_gap_s"):
        detect_maneuver_jumps([], [], min_epoch_gap_s=-1.0)


def test_candidates_and_reporting_include_freshness_drift_and_maneuver(tmp_path: Path) -> None:
    prev_epoch = T0 - timedelta(hours=12)
    rec1_prev = _make_omm(norad_id=25544, name="ISS", epoch=prev_epoch, mean_motion=15.50)
    rec1_curr = _make_omm(
        norad_id=25544, name="ISS", epoch=T0 - timedelta(hours=6), mean_motion=15.48
    )
    rec2_curr = _make_omm(
        norad_id=48274, name="CSS", epoch=T0 - timedelta(days=4), mean_motion=15.60
    )

    jumps = detect_maneuver_jumps([rec1_prev], [rec1_curr, rec2_curr])
    assert "25544" in jumps

    cfg = ScreeningConfig(t_start=T0, t_end=T0 + timedelta(hours=2))
    tca = T0 + timedelta(hours=2)
    enc = PairEncounter(
        idx_a=0,
        idx_b=1,
        tca_offset_s=7200.0,
        tca_utc=tca,
        miss_distance_km=1.25,
        relative_speed_kms=14.1,
        rel_pos_teme_km=(1.0, 0.5, 0.5),
        rel_vel_teme_kms=(-10.0, 9.0, 4.0),
        rel_pos_ric_km=(0.2, 1.2, -0.3),
    )

    candidates = build_conjunction_candidates(
        [enc],
        [rec1_curr, rec2_curr],
        cfg,
        catalog_sha256="a" * 64,
        creation_date=T0,
        maneuver_jumps=jumps,
    )
    assert len(candidates) == 1
    cand = candidates[0]

    # Object 1: 8h old at TCA -> FRESH, maneuver flagged
    assert cand.OBJECT1.FRESHNESS_TIER == "FRESH"
    assert cand.OBJECT1.MANEUVER_FLAG is True
    assert cand.OBJECT1.MANEUVER_DELTA_A_KM is not None
    assert cand.OBJECT1.MANEUVER_DELTA_A_KM > 5.0
    assert pytest.approx((8.0 / 24.0, 1.0)) == cand.OBJECT1.ESTIMATED_INTRACK_DRIFT_KM

    # Object 2: 4d + 2h old at TCA -> AGING, not maneuvered
    assert cand.OBJECT2.FRESHNESS_TIER == "AGING"
    assert cand.OBJECT2.MANEUVER_FLAG is False
    assert cand.OBJECT2.MANEUVER_DELTA_A_KM is None
    age2 = 4.0 + 2.0 / 24.0
    assert pytest.approx((age2, 3.0 * age2)) == cand.OBJECT2.ESTIMATED_INTRACK_DRIFT_KM

    # Combined RSS drift band & maneuver warning
    assert cand.MANEUVER_WARNING is True
    assert (
        pytest.approx((math.hypot(8.0 / 24.0, age2), math.hypot(1.0, 3.0 * age2)))
        == cand.COMBINED_INTRACK_DRIFT_KM
    )

    stats = ScreeningStats(
        num_objects=2,
        num_epochs=241,
        total_pairs=1,
        hoots_pairs_surviving=1,
        hoots_pairs_pruned=0,
        coarse_candidate_intervals=1,
        refined_encounters=1,
        errored_grid_states=0,
        grid_propagations=482,
        refinement_pair_calls=5,
        total_propagations=492,
        wall_time_s=0.05,
        peak_rss_mb=50.0,
    )
    report = build_screening_report(
        candidates,
        stats,
        cfg,
        catalog_sha256="a" * 64,
        creation_date=T0,
        maneuver_flagged_objects=len(jumps),
    )
    assert report.SUMMARY.MANEUVER_FLAGGED_OBJECTS == 1
    assert report.SUMMARY.MANEUVER_CANDIDATE_COUNT == 1
    assert "maneuver-flagged" in format_run_summary(report.SUMMARY)

    csv_path = write_csv_report(report.CANDIDATES, tmp_path / "out.csv")
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == list(CSV_COLUMNS)
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["OBJECT1_FRESHNESS_TIER"] == "FRESH"
    assert rows[0]["OBJECT2_FRESHNESS_TIER"] == "AGING"
    assert rows[0]["OBJECT1_MANEUVER_FLAG"] == "True"
    assert rows[0]["MANEUVER_WARNING"] == "True"


def test_cli_screen_with_previous_snapshot_flags_maneuver(tmp_path: Path) -> None:
    prev_path = tmp_path / "prev.json"
    curr_path = tmp_path / "curr.json"
    out_json = tmp_path / "report.json"

    prev_records = [
        _make_omm(
            norad_id=25544,
            name="SAT-A",
            epoch=T0 - timedelta(hours=12),
            mean_motion=15.50,
            mean_anomaly=0.0,
        ).model_dump(mode="json"),
        _make_omm(
            norad_id=25545,
            name="SAT-B",
            epoch=T0 - timedelta(hours=12),
            mean_motion=15.48,
            mean_anomaly=0.01,
        ).model_dump(mode="json"),
    ]
    curr_records = [
        _make_omm(
            norad_id=25544,
            name="SAT-A",
            epoch=T0,
            mean_motion=15.48,  # jumped by -0.02 rev/day (~5.8 km Δa)
            mean_anomaly=0.0,
        ).model_dump(mode="json"),
        _make_omm(
            norad_id=25545,
            name="SAT-B",
            epoch=T0,
            mean_motion=15.48,
            mean_anomaly=0.01,
        ).model_dump(mode="json"),
    ]
    prev_path.write_text(json.dumps(prev_records), encoding="utf-8")
    curr_path.write_text(json.dumps(curr_records), encoding="utf-8")

    res = runner.invoke(
        cli_module.app,
        [
            "screen",
            "--snapshot",
            str(curr_path),
            "--previous-snapshot",
            str(prev_path),
            "--start",
            T0.isoformat(),
            "--hours",
            "1.0",
            "--step",
            "60",
            "--threshold",
            "20.0",
            "--out-json",
            str(out_json),
        ],
    )
    assert res.exit_code == 0, res.output
    report = load_json_report(out_json)
    assert report.SUMMARY.MANEUVER_FLAGGED_OBJECTS == 1
    assert len(report.CANDIDATES) == report.SUMMARY.MANEUVER_CANDIDATE_COUNT
    if report.CANDIDATES:
        assert report.CANDIDATES[0].MANEUVER_WARNING is True


def test_object_summary_backward_compatible_defaults() -> None:
    obj = ObjectSummary(
        OBJECT_DESIGNATOR="25544",
        OBJECT_NAME="ISS",
        EPOCH=T0,
        ELEMENT_AGE_DAYS=2.0,
        STALE_WARNING=False,
    )
    assert obj.FRESHNESS_TIER == "MODERATE"
    assert pytest.approx((2.0, 6.0)) == obj.ESTIMATED_INTRACK_DRIFT_KM
    assert obj.MANEUVER_FLAG is False

    cand = ConjunctionCandidate(
        CREATION_DATE=T0,
        SCREENING_THRESHOLD_KM=5.0,
        INPUT_CATALOG_SHA256="a" * 64,
        CONFIG_SHA256="b" * 64,
        TCA=T0 + timedelta(hours=1),
        MISS_DISTANCE_KM=1.0,
        RELATIVE_SPEED_KMS=10.0,
        RELATIVE_POSITION_TEME_KM=(1.0, 0.0, 0.0),
        RELATIVE_VELOCITY_TEME_KMS=(0.0, 10.0, 0.0),
        RELATIVE_POSITION_RIC_KM=(1.0, 0.0, 0.0),
        OBJECT1=obj,
        OBJECT2=obj,
    )
    assert (
        pytest.approx((math.hypot(2.0, 2.0), math.hypot(6.0, 6.0)))
        == cand.COMBINED_INTRACK_DRIFT_KM
    )
    assert cand.MANEUVER_WARNING is False
