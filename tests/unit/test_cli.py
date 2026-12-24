"""Offline unit tests for Typer CLI commands `fetch` and `screen` (OG-12)."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

import orbitguard.cli as cli_module
from orbitguard.catalog import CatalogFetchError
from orbitguard.models import SnapshotManifest
from orbitguard.reporting import CSV_COLUMNS, load_json_report

runner = CliRunner()
FIXTURE_2SAT = Path(__file__).resolve().parents[1] / "fixtures" / "omm_2sat_snapshot"


def test_fetch_success_mocked_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snap_dir = tmp_path / "20261210T120000Z_stations"
    snap_dir.mkdir(parents=True)
    manifest = SnapshotManifest(
        source_url="https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=csv",
        fetched_utc=datetime(2026, 12, 10, 12, 0, tzinfo=UTC),
        format="csv",
        sha256="a" * 64,
        record_count=42,
        orbitguard_version="0.1.0",
    )
    captured: dict[str, object] = {}

    def fake_fetch(**kwargs: object) -> tuple[Path, SnapshotManifest]:
        captured.update(kwargs)
        return snap_dir, manifest

    monkeypatch.setattr(cli_module, "fetch_snapshot", fake_fetch)

    res = runner.invoke(
        cli_module.app,
        [
            "fetch",
            "--group",
            "stations",
            "--format",
            "csv",
            "--output-dir",
            str(tmp_path),
            "--verbose",
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured["group"] == "stations"
    assert captured["fmt"] == "csv"
    assert captured["snapshot_root"] == tmp_path
    assert "Snapshot saved:" in res.output
    assert "Records: 42" in res.output
    assert "a" * 64 in res.output


def test_fetch_invalid_args_and_http_429_abort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_fmt = runner.invoke(cli_module.app, ["fetch", "--format", "xml"])
    assert bad_fmt.exit_code == 2
    assert "Unsupported format" in bad_fmt.output

    bad_ttl = runner.invoke(cli_module.app, ["fetch", "--ttl-hours", "-1"])
    assert bad_ttl.exit_code == 2
    assert "> 0" in bad_ttl.output

    def fake_429(**_kwargs: object) -> tuple[Path, SnapshotManifest]:
        msg = "CelesTrak returned HTTP 429 for test URL. Use a cached --snapshot instead."
        raise CatalogFetchError(msg, url="https://celestrak.org/test", status_code=429)

    monkeypatch.setattr(cli_module, "fetch_snapshot", fake_429)
    res_429 = runner.invoke(cli_module.app, ["fetch", "--group", "active"])
    assert res_429.exit_code == 1
    assert "HTTP 429" in res_429.output


def test_screen_end_to_end_offline_frozen_snapshot_and_exports(tmp_path: Path) -> None:
    out_json = tmp_path / "report.json"
    out_csv = tmp_path / "candidates.csv"

    res = runner.invoke(
        cli_module.app,
        [
            "screen",
            "--snapshot",
            str(FIXTURE_2SAT),
            "--start",
            "2026-12-10T12:00:00Z",
            "--hours",
            "1.0",
            "--step",
            "60",
            "--threshold",
            "5.0",
            "--out-json",
            str(out_json),
            "--out-csv",
            str(out_csv),
            "--verbose",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "NON_OPERATIONAL_SCREENING_CANDIDATE" in res.output
    assert "2 objects" in res.output
    assert out_json.is_file()
    assert out_csv.is_file()

    loaded = load_json_report(out_json)
    assert loaded.SUMMARY.NUM_OBJECTS == 2
    assert loaded.SUMMARY.SCREENING_THRESHOLD_KM == 5.0
    assert loaded.SUMMARY.COARSE_STEP_S == 60.0

    with out_csv.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == CSV_COLUMNS


def test_screen_detects_crossing_pair_from_direct_omm_json(tmp_path: Path) -> None:
    omm_file = tmp_path / "crossing.json"
    omm_payload = [
        {
            "OBJECT_NAME": "POLAR-1",
            "OBJECT_ID": "2026-001A",
            "NORAD_CAT_ID": 25544,
            "EPOCH": "2026-12-10T12:00:00Z",
            "MEAN_MOTION": 15.15,
            "ECCENTRICITY": 0.0005,
            "INCLINATION": 90.0,
            "RA_OF_ASC_NODE": 0.0,
            "ARG_OF_PERICENTER": 0.0,
            "MEAN_ANOMALY": 0.0,
            "BSTAR": 0.0001,
        },
        {
            "OBJECT_NAME": "POLAR-2",
            "OBJECT_ID": "2026-002A",
            "NORAD_CAT_ID": 100999,
            "EPOCH": "2026-12-10T12:00:00Z",
            "MEAN_MOTION": 15.15,
            "ECCENTRICITY": 0.0005,
            "INCLINATION": 90.0,
            "RA_OF_ASC_NODE": 180.0,
            "ARG_OF_PERICENTER": 0.0,
            "MEAN_ANOMALY": 0.0,
            "BSTAR": 0.0001,
        },
    ]
    omm_file.write_text(json.dumps(omm_payload), encoding="utf-8")

    out_json = tmp_path / "crossing_report.json"
    out_csv = tmp_path / "crossing_candidates.csv"
    res = runner.invoke(
        cli_module.app,
        [
            "screen",
            "--snapshot",
            str(omm_file),
            "--start",
            "2026-12-10T12:00:00Z",
            "--hours",
            "2.0",
            "--step",
            "60",
            "--threshold",
            "25.0",
            "--out-json",
            str(out_json),
            "--out-csv",
            str(out_csv),
        ],
    )
    assert res.exit_code == 0, res.output
    report = load_json_report(out_json)
    assert len(report.CANDIDATES) >= 1
    assert report.CANDIDATES[0].OBJECT2.OBJECT_DESIGNATOR == "100999"

    with out_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(report.CANDIDATES)
    assert rows[0]["OBJECT2_DESIGNATOR"] == "100999"


def test_screen_error_handling_and_exit_codes(tmp_path: Path) -> None:
    # Neither --snapshot, --group, nor --ephemeris
    res_none = runner.invoke(cli_module.app, ["screen"])
    assert res_none.exit_code == 2
    assert "provide --snapshot" in res_none.output
    assert "--ephemeris" in res_none.output

    # Both --snapshot and --group
    res_both = runner.invoke(
        cli_module.app,
        ["screen", "--snapshot", str(FIXTURE_2SAT), "--group", "stations"],
    )
    assert res_both.exit_code == 2
    assert "mutually exclusive" in res_both.output

    # Missing snapshot path
    res_missing = runner.invoke(
        cli_module.app,
        ["screen", "--snapshot", str(tmp_path / "does_not_exist")],
    )
    assert res_missing.exit_code == 1
    assert "does not exist" in res_missing.output

    # Invalid ISO-8601 start timestamp
    res_bad_start = runner.invoke(
        cli_module.app,
        ["screen", "--snapshot", str(FIXTURE_2SAT), "--start", "not-a-timestamp"],
    )
    assert res_bad_start.exit_code == 2
    assert "Invalid ISO-8601" in res_bad_start.output

    # Invalid threshold / hours
    res_bad_thresh = runner.invoke(
        cli_module.app,
        ["screen", "--snapshot", str(FIXTURE_2SAT), "--threshold", "-5"],
    )
    assert res_bad_thresh.exit_code == 2
    assert "invalid screening config" in res_bad_thresh.output

    res_bad_hours = runner.invoke(
        cli_module.app,
        ["screen", "--snapshot", str(FIXTURE_2SAT), "--hours", "0"],
    )
    assert res_bad_hours.exit_code == 2
    assert "--hours must be > 0" in res_bad_hours.output

    # Empty catalog JSON
    empty_file = tmp_path / "empty.json"
    empty_file.write_text("[]", encoding="utf-8")
    res_empty = runner.invoke(cli_module.app, ["screen", "--snapshot", str(empty_file)])
    assert res_empty.exit_code == 1
    assert "0 valid OMM records" in res_empty.output


def test_screen_with_group_flag_uses_fetch_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = SnapshotManifest(
        source_url="https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=json",
        fetched_utc=datetime(2026, 12, 10, 12, 0, tzinfo=UTC),
        format="json",
        sha256="b" * 64,
        record_count=2,
        orbitguard_version="0.1.0",
    )

    def fake_fetch(**_kwargs: object) -> tuple[Path, SnapshotManifest]:
        return FIXTURE_2SAT, manifest

    monkeypatch.setattr(cli_module, "fetch_snapshot", fake_fetch)

    res = runner.invoke(
        cli_module.app,
        [
            "screen",
            "--group",
            "stations",
            "--start",
            "2026-12-10T12:00:00Z",
            "--hours",
            "0.5",
            "--step",
            "60",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "2 objects" in res.output


def test_screen_primary_ids_and_watchlist_file(tmp_path: Path) -> None:
    fixture_30 = Path(__file__).resolve().parents[1] / "fixtures" / "omm_30sat_snapshot"
    out_json = tmp_path / "fleet.json"

    res = runner.invoke(
        cli_module.app,
        [
            "screen",
            "--snapshot",
            str(fixture_30),
            "--start",
            "2026-12-10T12:00:00Z",
            "--hours",
            "6.0",
            "--step",
            "30",
            "--threshold",
            "5.0",
            "--primary-ids",
            "90101",
            "--out-json",
            str(out_json),
        ],
    )
    assert res.exit_code == 0, res.output
    report = load_json_report(out_json)
    assert len(report.CANDIDATES) > 0
    for c in report.CANDIDATES:
        assert "90101" in (c.OBJECT1.OBJECT_DESIGNATOR, c.OBJECT2.OBJECT_DESIGNATOR)

    wl_file = tmp_path / "fleet.yaml"
    wl_file.write_text("# My fleet\nnorad_ids:\n  - 90101\n  - 90102\n", encoding="utf-8")
    out_wl = tmp_path / "fleet_yaml.json"
    res_wl = runner.invoke(
        cli_module.app,
        [
            "screen",
            "--snapshot",
            str(fixture_30),
            "--start",
            "2026-12-10T12:00:00Z",
            "--hours",
            "6.0",
            "--step",
            "30",
            "--threshold",
            "5.0",
            "--watchlist",
            str(wl_file),
            "--out-json",
            str(out_wl),
        ],
    )
    assert res_wl.exit_code == 0, res_wl.output
    wl_report = load_json_report(out_wl)
    assert len(wl_report.CANDIDATES) > 0
    for c in wl_report.CANDIDATES:
        assert c.OBJECT1.OBJECT_DESIGNATOR in {"90101", "90102"} or c.OBJECT2.OBJECT_DESIGNATOR in {
            "90101",
            "90102",
        }
