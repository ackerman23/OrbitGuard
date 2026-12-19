"""Offline unit tests for standalone Plotly HTML encounter reports and `orbitguard plot` (OG-14)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from orbitguard.catalog import load_snapshot
from orbitguard.cli import app
from orbitguard.models import ScreeningConfig
from orbitguard.plotting import (
    build_distance_figure,
    build_geometry_3d_figure,
    render_encounter_html,
    sample_encounter_trajectory,
    select_candidate,
    write_encounter_html,
)
from orbitguard.propagator import SGP4Propagator
from orbitguard.reporting import (
    ScreeningReport,
    build_screening_report,
    write_json_report,
)
from orbitguard.screening import build_conjunction_candidates, screen_catalog

FIXTURE_30SAT = Path(__file__).resolve().parents[1] / "fixtures" / "omm_30sat_snapshot"
T0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)

runner = CliRunner()


def _build_30sat_report() -> tuple[ScreeningReport, list]:
    loaded = load_snapshot(FIXTURE_30SAT, ref_time=T0, verify_checksum=True)
    prop = SGP4Propagator.from_omm_records(loaded.records)
    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(hours=6),
        coarse_step_s=30.0,
        threshold_km=5.0,
    )
    res = screen_catalog(prop, cfg, records=loaded.records)
    cands = build_conjunction_candidates(
        res.encounters,
        loaded.records,
        cfg,
        catalog_sha256=loaded.raw_sha256,
        creation_date=T0,
    )
    report = build_screening_report(
        cands,
        res.stats,
        cfg,
        catalog_sha256=loaded.raw_sha256,
        creation_date=T0,
    )
    return report, loaded.records


def test_select_candidate_by_index_and_pair() -> None:
    report, _ = _build_30sat_report()
    first = select_candidate(report, index=0)
    assert first == report.CANDIDATES[0]

    id1 = first.OBJECT1.OBJECT_DESIGNATOR
    id2 = first.OBJECT2.OBJECT_DESIGNATOR
    # Match in both orders
    assert select_candidate(report, pair=(id1, id2)) == first
    assert select_candidate(report, pair=(id2, id1)) == first

    with pytest.raises(ValueError, match="out of range"):
        select_candidate(report, index=len(report.CANDIDATES))
    with pytest.raises(ValueError, match="No conjunction candidate found"):
        select_candidate(report, pair=("999998", "999999"))


def test_sample_encounter_trajectory_sgp4_and_linearized() -> None:
    report, records = _build_30sat_report()
    cand = report.CANDIDATES[0]

    traj_sgp4 = sample_encounter_trajectory(cand, window_s=180.0, num_samples=61, records=records)
    assert traj_sgp4.source == "SGP4_PROPAGATED"
    assert len(traj_sgp4.offsets_s) == 61
    assert traj_sgp4.r1_teme_km is not None
    assert traj_sgp4.r2_teme_km is not None
    center = 30
    assert traj_sgp4.offsets_s[center] == pytest.approx(0.0, abs=1e-12)
    assert traj_sgp4.distances_km[center] == pytest.approx(cand.MISS_DISTANCE_KM, abs=1e-4)
    assert np.all(np.isfinite(traj_sgp4.distances_km))
    assert np.all(np.isfinite(traj_sgp4.rel_pos_ric_km))

    traj_lin = sample_encounter_trajectory(cand, window_s=180.0, num_samples=60)
    assert traj_lin.source == "LINEARIZED_FROM_TCA"
    # Even num_samples is promoted to odd so t=0.0 is included
    assert len(traj_lin.offsets_s) == 61
    assert traj_lin.r1_teme_km is None
    assert traj_lin.distances_km[30] == pytest.approx(cand.MISS_DISTANCE_KM, abs=1e-9)


def test_render_and_write_encounter_html_ric_and_teme(tmp_path: Path) -> None:
    report, records = _build_30sat_report()
    cand = report.CANDIDATES[0]
    traj = sample_encounter_trajectory(cand, window_s=120.0, num_samples=41, records=records)

    dist_fig = build_distance_figure(cand, traj)
    assert len(dist_fig.data) == 2

    geom_ric = build_geometry_3d_figure(cand, traj, frame="ric")
    assert len(geom_ric.data) == 3

    geom_teme = build_geometry_3d_figure(cand, traj, frame="teme")
    assert len(geom_teme.data) == 3

    html_ric = render_encounter_html(cand, traj, frame="ric", include_plotlyjs=False)
    assert "<!DOCTYPE html>" in html_ric
    assert "NON_OPERATIONAL_SCREENING_CANDIDATE" in html_ric
    assert cand.OBJECT1.OBJECT_NAME in html_ric
    assert cand.OBJECT2.OBJECT_NAME in html_ric
    assert cand.INPUT_CATALOG_SHA256 in html_ric
    assert cand.CONFIG_SHA256 in html_ric
    assert "SGP4_PROPAGATED" in html_ric
    assert "plotly-graph-div" in html_ric

    out_file = write_encounter_html(
        cand, traj, tmp_path / "encounter_teme.html", frame="teme", include_plotlyjs=False
    )
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "Inertial TEME Frame" in content


def test_cli_plot_linearized_and_sgp4_offline(tmp_path: Path) -> None:
    report, _ = _build_30sat_report()
    report_path = tmp_path / "screening_report.json"
    write_json_report(report, report_path)

    # 1. JSON-only mode (TCA-linearized fallback, default RIC frame)
    out_lin = tmp_path / "plot_linearized.html"
    res1 = runner.invoke(
        app,
        ["plot", "--report", str(report_path), "--out", str(out_lin), "--window-s", "120"],
    )
    assert res1.exit_code == 0, res1.output
    assert "LINEARIZED_FROM_TCA" in res1.output
    assert out_lin.exists()
    html_lin = out_lin.read_text(encoding="utf-8")
    assert "NON_OPERATIONAL_SCREENING_CANDIDATE" in html_lin
    assert "plotly" in html_lin.lower()

    # 2. Exact SGP4 mode with --snapshot, --pair, and --frame teme
    cand = report.CANDIDATES[0]
    pair_arg = f"{cand.OBJECT1.OBJECT_DESIGNATOR},{cand.OBJECT2.OBJECT_DESIGNATOR}"
    out_sgp4 = tmp_path / "plot_sgp4_teme.html"
    res2 = runner.invoke(
        app,
        [
            "plot",
            "--report",
            str(report_path),
            "--snapshot",
            str(FIXTURE_30SAT),
            "--pair",
            pair_arg,
            "--frame",
            "teme",
            "--window-s",
            "120",
            "--samples",
            "41",
            "--out",
            str(out_sgp4),
        ],
    )
    assert res2.exit_code == 0, res2.output
    assert "SGP4_PROPAGATED" in res2.output
    assert out_sgp4.exists()
    assert "Inertial TEME Frame" in out_sgp4.read_text(encoding="utf-8")


def test_cli_plot_error_exit_codes(tmp_path: Path) -> None:
    report, _ = _build_30sat_report()
    report_path = tmp_path / "report.json"
    write_json_report(report, report_path)

    # Invalid frame -> exit code 2
    bad_frame = runner.invoke(
        app,
        [
            "plot",
            "--report",
            str(report_path),
            "--frame",
            "ecef",
            "--out",
            str(tmp_path / "x.html"),
        ],
    )
    assert bad_frame.exit_code == 2

    # Invalid --pair format -> exit code 2
    bad_pair = runner.invoke(
        app,
        [
            "plot",
            "--report",
            str(report_path),
            "--pair",
            "25544",
            "--out",
            str(tmp_path / "x.html"),
        ],
    )
    assert bad_pair.exit_code == 2

    # Out-of-range --index -> exit code 2
    bad_idx = runner.invoke(
        app,
        [
            "plot",
            "--report",
            str(report_path),
            "--index",
            "999",
            "--out",
            str(tmp_path / "x.html"),
        ],
    )
    assert bad_idx.exit_code == 2

    # Missing report file -> exit code 1
    missing = runner.invoke(
        app,
        [
            "plot",
            "--report",
            str(tmp_path / "does_not_exist.json"),
            "--out",
            str(tmp_path / "x.html"),
        ],
    )
    assert missing.exit_code == 1
