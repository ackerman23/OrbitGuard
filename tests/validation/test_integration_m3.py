"""Offline M3 integration, brute-force cross-check, and reproducibility tests (OG-13).

Exercises the complete OrbitGuard pipeline end-to-end on a frozen 30-satellite
multi-shell OMM snapshot without any network access:
- CLI `orbitguard screen` -> JSON + CSV export -> Pydantic schema & CSV checks
- Stage 0 (Hoots) + Stage 1 (cKDTree) + Stage 2 (refinement) vs. all-pairs brute force
- Bit-for-bit reproducibility across back-to-back CLI runs
- Real-SGP4 coarse-step invariance across dt = 15 s, 30 s, and 60 s
"""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from orbitguard.catalog import load_snapshot
from orbitguard.cli import app
from orbitguard.models import ScreeningConfig
from orbitguard.propagator import SGP4Propagator
from orbitguard.reporting import CSV_COLUMNS, load_json_report
from orbitguard.screening import screen_catalog, screen_pair

FIXTURE_30SAT = Path(__file__).resolve().parents[1] / "fixtures" / "omm_30sat_snapshot"
T0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
T0_ISO = "2026-12-10T12:00:00Z"

runner = CliRunner()


def test_cli_screen_30sat_snapshot_offline_end_to_end(tmp_path: Path) -> None:
    """Run `orbitguard screen` end-to-end on the frozen 30-sat snapshot and validate outputs."""
    out_json = tmp_path / "m3_report.json"
    out_csv = tmp_path / "m3_candidates.csv"

    result = runner.invoke(
        app,
        [
            "screen",
            "--snapshot",
            str(FIXTURE_30SAT),
            "--start",
            T0_ISO,
            "--hours",
            "6",
            "--step",
            "30",
            "--threshold",
            "5.0",
            "--out-json",
            str(out_json),
            "--out-csv",
            str(out_csv),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "NON_OPERATIONAL_SCREENING_CANDIDATE" in result.output
    assert "Hoots filter:" in result.output
    assert out_json.exists()
    assert out_csv.exists()

    # Validate JSON report against Pydantic schema and manifest provenance
    manifest = json.loads((FIXTURE_30SAT / "manifest.json").read_text(encoding="utf-8"))
    report = load_json_report(out_json)

    assert report.SCHEMA_VERSION == "orbitguard-report-v1"
    assert report.OPERATIONAL_STATUS == "NON_OPERATIONAL_SCREENING_CANDIDATE"
    assert manifest["sha256"] == report.SUMMARY.INPUT_CATALOG_SHA256
    assert report.SUMMARY.NUM_OBJECTS == 30
    assert report.SUMMARY.TOTAL_PAIRS == 30 * 29 // 2  # 435
    assert report.SUMMARY.HOOTS_PAIRS_PRUNED > 0
    assert (
        report.SUMMARY.HOOTS_PAIRS_SURVIVING + report.SUMMARY.HOOTS_PAIRS_PRUNED
        == report.SUMMARY.TOTAL_PAIRS
    )
    assert report.SUMMARY.ERRORED_GRID_STATES == 0
    assert len(report.CANDIDATES) == report.SUMMARY.REFINED_ENCOUNTERS
    assert len(report.CANDIDATES) > 0

    # Verify sorting, threshold, window bounds, and provenance on every candidate
    miss_distances = [c.MISS_DISTANCE_KM for c in report.CANDIDATES]
    assert miss_distances == sorted(miss_distances)
    for cand in report.CANDIDATES:
        assert cand.OPERATIONAL_STATUS == "NON_OPERATIONAL_SCREENING_CANDIDATE"
        assert manifest["sha256"] == cand.INPUT_CATALOG_SHA256
        assert cand.CONFIG_SHA256 == report.SUMMARY.CONFIG_SHA256
        assert 0.0 <= cand.MISS_DISTANCE_KM <= 5.0
        assert report.SUMMARY.WINDOW_START_UTC <= cand.TCA <= report.SUMMARY.WINDOW_END_UTC

    # Validate CSV header, row count, and alignment with JSON candidates
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames is not None
        assert tuple(reader.fieldnames) == CSV_COLUMNS
        rows = list(reader)

    assert len(rows) == len(report.CANDIDATES)
    for row, cand in zip(rows, report.CANDIDATES, strict=True):
        assert row["OBJECT1_DESIGNATOR"] == cand.OBJECT1.OBJECT_DESIGNATOR
        assert row["OBJECT2_DESIGNATOR"] == cand.OBJECT2.OBJECT_DESIGNATOR
        assert float(row["MISS_DISTANCE_KM"]) == pytest.approx(
            cand.MISS_DISTANCE_KM, rel=0.0, abs=1e-12
        )
        assert float(row["RELATIVE_SPEED_KMS"]) == pytest.approx(
            cand.RELATIVE_SPEED_KMS, rel=0.0, abs=1e-12
        )


def test_30sat_snapshot_matches_brute_force_zero_missed_candidates() -> None:
    """Stage 0 Hoots + Stage 1 cKDTree must miss 0 candidates vs. all-pairs brute force."""
    loaded = load_snapshot(FIXTURE_30SAT, ref_time=T0, verify_checksum=True)
    assert len(loaded.records) == 30

    prop = SGP4Propagator.from_omm_records(loaded.records)
    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(hours=6),
        coarse_step_s=30.0,
        threshold_km=5.0,
    )

    catalog_result = screen_catalog(prop, cfg, records=loaded.records)
    assert catalog_result.stats.hoots_pairs_pruned > 0
    assert len(catalog_result.encounters) > 0

    brute_force = []
    n_obj = len(loaded.records)
    for idx_a in range(n_obj):
        for idx_b in range(idx_a + 1, n_obj):
            brute_force.extend(screen_pair(prop, idx_a, idx_b, cfg))

    def key(e):
        return (e.idx_a, e.idx_b, round(e.tca_offset_s, 3))

    cat_sorted = sorted(catalog_result.encounters, key=key)
    bf_sorted = sorted(brute_force, key=key)

    assert len(cat_sorted) == len(bf_sorted)
    for cat_e, bf_e in zip(cat_sorted, bf_sorted, strict=True):
        assert (cat_e.idx_a, cat_e.idx_b) == (bf_e.idx_a, bf_e.idx_b)
        assert cat_e.tca_offset_s == pytest.approx(bf_e.tca_offset_s, abs=1e-9)
        assert cat_e.miss_distance_km == pytest.approx(bf_e.miss_distance_km, abs=1e-12)
        assert cat_e.relative_speed_kms == pytest.approx(bf_e.relative_speed_kms, abs=1e-12)


def test_30sat_snapshot_cli_reproducibility_bit_for_bit(tmp_path: Path) -> None:
    """Two back-to-back CLI runs on identical snapshot + config must be bit-for-bit identical."""
    json_1, csv_1 = tmp_path / "run1.json", tmp_path / "run1.csv"
    json_2, csv_2 = tmp_path / "run2.json", tmp_path / "run2.csv"

    common_args = [
        "screen",
        "--snapshot",
        str(FIXTURE_30SAT),
        "--start",
        T0_ISO,
        "--hours",
        "6",
        "--step",
        "30",
        "--threshold",
        "5.0",
    ]
    res1 = runner.invoke(app, [*common_args, "--out-json", str(json_1), "--out-csv", str(csv_1)])
    res2 = runner.invoke(app, [*common_args, "--out-json", str(json_2), "--out-csv", str(csv_2)])
    assert res1.exit_code == 0, res1.output
    assert res2.exit_code == 0, res2.output

    rep1 = load_json_report(json_1)
    rep2 = load_json_report(json_2)

    assert rep1.SUMMARY.INPUT_CATALOG_SHA256 == rep2.SUMMARY.INPUT_CATALOG_SHA256
    assert rep1.SUMMARY.CONFIG_SHA256 == rep2.SUMMARY.CONFIG_SHA256
    assert len(rep1.CANDIDATES) == len(rep2.CANDIDATES) > 0

    for c1, c2 in zip(rep1.CANDIDATES, rep2.CANDIDATES, strict=True):
        assert c1.OBJECT1.OBJECT_DESIGNATOR == c2.OBJECT1.OBJECT_DESIGNATOR
        assert c1.OBJECT2.OBJECT_DESIGNATOR == c2.OBJECT2.OBJECT_DESIGNATOR
        assert c1.TCA == c2.TCA
        assert c1.MISS_DISTANCE_KM == c2.MISS_DISTANCE_KM
        assert c1.RELATIVE_SPEED_KMS == c2.RELATIVE_SPEED_KMS
        assert c1.RELATIVE_POSITION_TEME_KM == c2.RELATIVE_POSITION_TEME_KM
        assert c1.RELATIVE_VELOCITY_TEME_KMS == c2.RELATIVE_VELOCITY_TEME_KMS
        assert c1.RELATIVE_POSITION_RIC_KM == c2.RELATIVE_POSITION_RIC_KM

    with (
        csv_1.open("r", encoding="utf-8", newline="") as f1,
        csv_2.open("r", encoding="utf-8", newline="") as f2,
    ):
        rows1 = list(csv.DictReader(f1))
        rows2 = list(csv.DictReader(f2))

    assert len(rows1) == len(rows2) == len(rep1.CANDIDATES)
    for r1, r2 in zip(rows1, rows2, strict=True):
        assert r1["TCA"] == r2["TCA"]
        assert r1["MISS_DISTANCE_KM"] == r2["MISS_DISTANCE_KM"]
        assert r1["RELATIVE_SPEED_KMS"] == r2["RELATIVE_SPEED_KMS"]


def test_30sat_snapshot_coarse_step_invariance_sgp4() -> None:
    """Screening the 30-sat SGP4 snapshot at dt = 15 s, 30 s, 60 s finds identical encounters."""
    loaded = load_snapshot(FIXTURE_30SAT, ref_time=T0, verify_checksum=True)
    prop = SGP4Propagator.from_omm_records(loaded.records)

    results_by_step = {}
    for step_s in (15.0, 30.0, 60.0):
        cfg = ScreeningConfig(
            t_start=T0,
            t_end=T0 + timedelta(hours=6),
            coarse_step_s=step_s,
            threshold_km=5.0,
        )
        res = screen_catalog(prop, cfg, records=loaded.records)
        results_by_step[step_s] = sorted(
            res.encounters, key=lambda e: (e.idx_a, e.idx_b, round(e.tca_offset_s, 1))
        )

    baseline = results_by_step[15.0]
    assert len(baseline) > 0
    for step_s in (30.0, 60.0):
        other = results_by_step[step_s]
        assert len(other) == len(baseline), f"Count mismatch at dt={step_s}s"
        for e_base, e_other in zip(baseline, other, strict=True):
            assert (e_base.idx_a, e_base.idx_b) == (e_other.idx_a, e_other.idx_b)
            assert abs(e_base.tca_offset_s - e_other.tca_offset_s) <= 1e-3
            assert abs(e_base.miss_distance_km - e_other.miss_distance_km) <= 1e-5
