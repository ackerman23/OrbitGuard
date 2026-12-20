"""Offline Tier-3 CelesTrak SOCRATES Plus reconciliation & CLI validation tests (OG-15).

Verifies:
- CelesTrak SOCRATES Plus CSV loading (including DSE -> EPOCH derivation and error handling)
- Pair matching, out-of-catalog filtering, and epoch-mismatch separation
- Tier-3 benchmark targets on epoch-matched pairs:
    recall >= 95%, |dTCA| <= 1.0 s, |dMiss| <= 0.1 km, |dVrel| <= 0.01 km/s
- `orbitguard validate-socrates` CLI in both `--snapshot` and `--report` + `--snapshot` modes
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from orbitguard.catalog import load_snapshot
from orbitguard.cli import app
from orbitguard.models import ScreeningConfig
from orbitguard.propagator import SGP4Propagator
from orbitguard.reporting import (
    TIER3_MAX_DMISS_KM,
    TIER3_MAX_DTCA_S,
    TIER3_MAX_DVREL_KMS,
    TIER3_MIN_RECALL,
    SocratesValidationResult,
    build_screening_report,
    format_socrates_summary,
    load_socrates_csv,
    reconcile_socrates,
    write_json_report,
)
from orbitguard.screening import build_conjunction_candidates, screen_catalog

FIXTURE_30SAT = Path(__file__).resolve().parents[1] / "fixtures" / "omm_30sat_snapshot"
FIXTURE_SOCRATES = Path(__file__).resolve().parents[1] / "fixtures" / "socrates_30sat_fixture.csv"
T0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)

runner = CliRunner()


def test_load_socrates_csv_parses_fixture_and_rejects_bad_headers(tmp_path: Path) -> None:
    events = load_socrates_csv(FIXTURE_SOCRATES)
    assert len(events) == 18
    first = events[0]
    assert first.TCA.tzinfo == UTC
    assert first.EPOCH_1 is not None
    assert first.EPOCH_2 is not None
    assert first.MIN_RANGE_KM >= 0.0
    assert first.REL_SPEED_KMS >= 0.0

    bad_csv = tmp_path / "bad_socrates.csv"
    bad_csv.write_text("NORAD_CAT_ID_1,TCA\n25544,2026-12-10 12:00:00\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_socrates_csv(bad_csv)


def test_tier3_socrates_reconciliation_meets_targets_offline() -> None:
    """Reconciling the 30-sat snapshot against the matched SOCRATES fixture hits Tier-3 targets."""
    loaded = load_snapshot(FIXTURE_30SAT, ref_time=T0, verify_checksum=True)
    prop = SGP4Propagator.from_omm_records(loaded.records)
    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(hours=6),
        coarse_step_s=30.0,
        threshold_km=5.0,
    )
    res = screen_catalog(prop, cfg, records=loaded.records)
    candidates = build_conjunction_candidates(
        res.encounters,
        loaded.records,
        cfg,
        catalog_sha256=loaded.raw_sha256,
        creation_date=T0,
    )
    socrates_events = load_socrates_csv(FIXTURE_SOCRATES)

    validation = reconcile_socrates(
        candidates,
        socrates_events,
        catalog_records=loaded.records,
        tca_match_window_s=60.0,
        epoch_tol_s=60.0,
    )

    # 18 total rows -> 1 out-of-catalog excluded, 1 epoch-mismatched flagged, 16 epoch-matched
    assert validation.total_socrates_events == 18
    assert validation.in_catalog_events == 17
    assert validation.epoch_matched_events == 16
    assert validation.epoch_mismatched_events == 1
    assert validation.epoch_matched_recalled == 16
    assert validation.unmatched_epoch_matched == []

    # Tier-3 accuracy & recall gates
    assert validation.recall >= TIER3_MIN_RECALL
    assert validation.max_dtca_s is not None
    assert validation.max_dtca_s <= TIER3_MAX_DTCA_S
    assert validation.max_dmiss_km is not None
    assert validation.max_dmiss_km <= TIER3_MAX_DMISS_KM
    assert validation.max_dvrel_kms is not None
    assert validation.max_dvrel_kms <= TIER3_MAX_DVREL_KMS
    assert validation.passed_tier3_targets is True

    summary_text = format_socrates_summary(validation)
    assert "Tier-3 Status: PASS" in summary_text
    assert "100.00%" in summary_text


def test_cli_validate_socrates_snapshot_and_report_modes(tmp_path: Path) -> None:
    """Exercise `orbitguard validate-socrates` with --snapshot alone and --report + --snapshot."""
    out_json = tmp_path / "socrates_validation.json"

    # Mode 1: auto-screen --snapshot directly over SOCRATES TCA span
    res_snap = runner.invoke(
        app,
        [
            "validate-socrates",
            "--socrates",
            str(FIXTURE_SOCRATES),
            "--snapshot",
            str(FIXTURE_30SAT),
            "--out-json",
            str(out_json),
        ],
    )
    assert res_snap.exit_code == 0, res_snap.output
    assert "Tier-3 Status: PASS" in res_snap.output
    assert out_json.exists()

    parsed = SocratesValidationResult.model_validate(
        json.loads(out_json.read_text(encoding="utf-8"))
    )
    assert parsed.passed_tier3_targets is True
    assert parsed.recall == pytest.approx(1.0)
    assert parsed.epoch_mismatched_events == 1

    # Mode 2: reconcile an existing JSON screening report alongside --snapshot
    loaded = load_snapshot(FIXTURE_30SAT, ref_time=T0, verify_checksum=True)
    prop = SGP4Propagator.from_omm_records(loaded.records)
    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(hours=6),
        coarse_step_s=30.0,
        threshold_km=5.0,
    )
    screen_res = screen_catalog(prop, cfg, records=loaded.records)
    cands = build_conjunction_candidates(
        screen_res.encounters, loaded.records, cfg, catalog_sha256=loaded.raw_sha256
    )
    rep = build_screening_report(cands, screen_res.stats, cfg, catalog_sha256=loaded.raw_sha256)
    report_path = tmp_path / "screening_report.json"
    write_json_report(rep, report_path)

    res_rep = runner.invoke(
        app,
        [
            "validate-socrates",
            "--socrates",
            str(FIXTURE_SOCRATES),
            "--report",
            str(report_path),
            "--snapshot",
            str(FIXTURE_30SAT),
        ],
    )
    assert res_rep.exit_code == 0, res_rep.output
    assert "Tier-3 Status: PASS" in res_rep.output


def test_cli_validate_socrates_error_exit_codes(tmp_path: Path) -> None:
    # Neither --report nor --snapshot -> exit code 2
    no_source = runner.invoke(app, ["validate-socrates", "--socrates", str(FIXTURE_SOCRATES)])
    assert no_source.exit_code == 2

    # Missing SOCRATES CSV -> exit code 1
    missing_csv = runner.invoke(
        app,
        [
            "validate-socrates",
            "--socrates",
            str(tmp_path / "nonexistent.csv"),
            "--snapshot",
            str(FIXTURE_30SAT),
        ],
    )
    assert missing_csv.exit_code == 1
