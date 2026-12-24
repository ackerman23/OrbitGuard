"""Offline validation for public operator ephemeris fixtures and CLI --ephemeris mode (OG-25)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

import orbitguard.cli as cli_module
from orbitguard.ephemeris import EphemerisParseError, load_ephemeris_path
from orbitguard.reporting import load_json_report

runner = CliRunner()
OPERATOR_EPH_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "operator_ephemerides"
SNAPSHOT_2SAT = Path(__file__).resolve().parents[1] / "fixtures" / "omm_2sat_snapshot"
T0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)


def test_load_operator_ephemerides_directory_and_provenance() -> None:
    loaded = load_ephemeris_path(OPERATOR_EPH_DIR)
    assert len(loaded.source_files) == 3
    assert len(loaded.segments) == 3
    assert len(loaded.raw_sha256) == 64

    names = {seg.OBJECT_NAME for seg in loaded.segments}
    assert names == {"ISS (ZARYA)", "STARLINK-30124", "TRACSS-DEMO-1"}

    formats = {seg.FORMAT for seg in loaded.segments}
    assert formats == {"OEM", "OCM"}
    assert all(len(seg.COVARIANCES) == 1 for seg in loaded.segments)

    # Deterministic provenance hash across repeated loads
    assert load_ephemeris_path(OPERATOR_EPH_DIR).raw_sha256 == loaded.raw_sha256


def test_cli_screen_pure_ephemeris_directory_and_step_stability(tmp_path: Path) -> None:
    reports = []
    for step_s in (15, 30, 60):
        out_json = tmp_path / f"report_{step_s}.json"
        res = runner.invoke(
            cli_module.app,
            [
                "screen",
                "--ephemeris",
                str(OPERATOR_EPH_DIR),
                "--start",
                "2026-12-10T12:00:00Z",
                "--hours",
                "0.5",
                "--step",
                str(step_s),
                "--threshold",
                "5.0",
                "--out-json",
                str(out_json),
            ],
        )
        assert res.exit_code == 0, res.output
        report = load_json_report(out_json)
        assert report.SUMMARY.PROPAGATOR == "CCSDS_EPHEMERIS"
        assert report.SUMMARY.NUM_OBJECTS == 3
        # Stage 0 Hoots prunes the 2 ISS (420 km) vs 550 km shell pairs
        assert report.SUMMARY.HOOTS_PAIRS_PRUNED == 2
        assert report.SUMMARY.HOOTS_PAIRS_SURVIVING == 1
        assert len(report.CANDIDATES) == 1
        reports.append(report)

    # Exact ground-truth encounter: STARLINK-30124 vs TRACSS-DEMO-1 at t = 900.0 s, d_min = 0.85 km
    ref_sha = reports[0].SUMMARY.INPUT_CATALOG_SHA256
    for rep in reports:
        assert ref_sha == rep.SUMMARY.INPUT_CATALOG_SHA256
        cand = rep.CANDIDATES[0]
        pair_names = {cand.OBJECT1.OBJECT_NAME, cand.OBJECT2.OBJECT_NAME}
        assert pair_names == {"STARLINK-30124", "TRACSS-DEMO-1"}
        tca_s = (cand.TCA - T0).total_seconds()
        assert abs(tca_s - 900.0) <= 1e-3
        assert abs(cand.MISS_DISTANCE_KM - 0.85) <= 1e-4


def test_cli_screen_mixed_ephemeris_and_sgp4_snapshot(tmp_path: Path) -> None:
    out_json = tmp_path / "mixed.json"
    out_csv = tmp_path / "mixed.csv"

    res = runner.invoke(
        cli_module.app,
        [
            "screen",
            "--ephemeris",
            str(OPERATOR_EPH_DIR),
            "--snapshot",
            str(SNAPSHOT_2SAT),
            "--start",
            "2026-12-10T12:00:00Z",
            "--hours",
            "0.5",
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
    assert res.exit_code == 0, res.output
    report = load_json_report(out_json)
    assert report.SUMMARY.PROPAGATOR == "COMPOSITE_EPHEMERIS_SGP4"
    assert report.SUMMARY.NUM_OBJECTS == 5  # 3 ephemerides + 2 SGP4 snapshot objects
    assert out_csv.is_file()
    # Mixed provenance hash differs from pure ephemeris hash
    pure_sha = load_ephemeris_path(OPERATOR_EPH_DIR).raw_sha256
    assert pure_sha != report.SUMMARY.INPUT_CATALOG_SHA256
    assert any(
        {c.OBJECT1.OBJECT_NAME, c.OBJECT2.OBJECT_NAME} == {"STARLINK-30124", "TRACSS-DEMO-1"}
        for c in report.CANDIDATES
    )


def test_cli_screen_invalid_ephemeris_path_exits_nonzero(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_eph"
    empty_dir.mkdir()
    with pytest.raises(EphemerisParseError, match="No ephemeris files"):
        load_ephemeris_path(empty_dir)

    res = runner.invoke(
        cli_module.app,
        [
            "screen",
            "--ephemeris",
            str(empty_dir),
            "--start",
            "2026-12-10T12:00:00Z",
            "--hours",
            "0.5",
        ],
    )
    assert res.exit_code == 1
    assert "Error loading ephemeris" in res.output
