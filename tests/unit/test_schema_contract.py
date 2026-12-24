"""Contract tests for JSON Schema export, Python-TS type parity, provenance, and parser caps."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from orbitguard.catalog import SnapshotLoadError, load_snapshot, parse_omm_bytes
from orbitguard.ephemeris import (
    EphemerisParseError,
    load_ephemeris_file,
    parse_ocm_text,
    parse_oem_text,
)
from orbitguard.models import ConjunctionCandidate, ObjectSummary, ScreeningConfig
from orbitguard.reporting import RunSummary, ScreeningReport, build_run_summary
from orbitguard.screening import ScreeningStats

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "schemas" / "orbitguard_report_v1.schema.json"
WEB_TYPES_PATH = REPO_ROOT / "web" / "src" / "types.ts"


def _extract_ts_interface_fields(ts_text: str, interface_name: str) -> set[str]:
    pattern = rf"export interface {re.escape(interface_name)}\s*\{{(.*?)\n\}}"
    match = re.search(pattern, ts_text, flags=re.DOTALL)
    assert match is not None, f"Interface {interface_name} not found in {WEB_TYPES_PATH}"
    body = match.group(1)
    fields: set[str] = set()
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("/*"):
            continue
        field_match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\??:", stripped)
        if field_match:
            fields.add(field_match.group(1))
    return fields


def test_committed_report_json_schema_matches_pydantic() -> None:
    """REQ-20: Committed JSON Schema must match live ScreeningReport.model_json_schema()."""
    assert SCHEMA_PATH.is_file(), f"Missing committed schema at {SCHEMA_PATH}"
    committed = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    live = ScreeningReport.model_json_schema()
    live["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    live["$id"] = "https://orbitguard.dev/schemas/orbitguard-report-v1.schema.json"
    assert committed == live


def test_web_typescript_interfaces_match_python_models() -> None:
    """REQ-20: Every emitted field on RunSummary/ConjunctionCandidate/ObjectSummary is in TS."""
    ts_text = WEB_TYPES_PATH.read_text(encoding="utf-8")

    ts_summary = _extract_ts_interface_fields(ts_text, "ScreeningSummary")
    py_summary = set(RunSummary.model_fields.keys())
    missing_summary = py_summary - ts_summary
    assert not missing_summary, (
        f"RunSummary fields missing from TS ScreeningSummary: {missing_summary}"
    )
    assert "CANDIDATES_FOUND" not in ts_summary
    assert "OBJECTS_SCREENED" not in ts_summary

    ts_cand = _extract_ts_interface_fields(ts_text, "ConjunctionCandidate")
    py_cand = set(ConjunctionCandidate.model_fields.keys())
    missing_cand = py_cand - ts_cand
    assert not missing_cand, f"ConjunctionCandidate fields missing from TS: {missing_cand}"

    ts_obj = _extract_ts_interface_fields(ts_text, "ConjunctionObjectSummary")
    py_obj = set(ObjectSummary.model_fields.keys())
    missing_obj = py_obj - ts_obj
    assert not missing_obj, f"ObjectSummary fields missing from TS: {missing_obj}"


def test_expanded_config_sha256_reflects_refinement_and_risk_params() -> None:
    """REQ-21: config_sha256 changes when refinement, watchlist, HBR, or maneuver params change."""
    t0 = datetime(2026, 3, 1, 0, 0, tzinfo=UTC)
    t1 = t0 + timedelta(hours=24)
    base = ScreeningConfig(t_start=t0, t_end=t1)
    base_sha = base.config_sha256()

    variants = [
        ScreeningConfig(t_start=t0, t_end=t1, xtol_s=1e-5),
        ScreeningConfig(t_start=t0, t_end=t1, dedup_tol_s=5.0),
        ScreeningConfig(t_start=t0, t_end=t1, hbr_km=0.02),
        ScreeningConfig(t_start=t0, t_end=t1, primary_ids=("25544",)),
        ScreeningConfig(t_start=t0, t_end=t1, maneuver_delta_a_km=1.0),
        ScreeningConfig(t_start=t0, t_end=t1, maneuver_delta_n_rev_day=0.005),
    ]
    for cfg in variants:
        assert cfg.config_sha256() != base_sha


def test_run_summary_includes_runtime_provenance_fields() -> None:
    """REQ-21: RunSummary records Python/lib versions, platform, chunking, and checksum status."""
    t0 = datetime(2026, 3, 1, 0, 0, tzinfo=UTC)
    cfg = ScreeningConfig(t_start=t0, t_end=t0 + timedelta(hours=24))
    stats = ScreeningStats(
        num_objects=10,
        num_epochs=100,
        total_pairs=45,
        hoots_pairs_surviving=10,
        hoots_pairs_pruned=35,
        coarse_candidate_intervals=0,
        refined_encounters=0,
        errored_grid_states=0,
        grid_propagations=1000,
        refinement_pair_calls=0,
        total_propagations=1000,
        wall_time_s=0.1,
        peak_rss_mb=50.0,
    )
    summary = build_run_summary(
        stats,
        cfg,
        catalog_sha256="a" * 64,
        creation_date=t0,
        chunk_hours=24.0,
        checksum_verified=True,
    )
    assert summary.PYTHON_VERSION
    assert {"numpy", "scipy", "sgp4", "pydantic"}.issubset(summary.LIBRARY_VERSIONS.keys())
    assert "-" in summary.PLATFORM
    assert summary.CHUNK_HOURS == 24.0
    assert summary.CHECKSUM_VERIFIED is True


def test_catalog_parser_enforces_size_and_record_caps(tmp_path: Path) -> None:
    """REQ-30: Oversized OMM payloads and files fail loudly with SnapshotLoadError."""
    payload = b'[{"OBJECT_NAME":"A"}]'
    with pytest.raises(SnapshotLoadError, match="exceeds limit"):
        parse_omm_bytes(payload, fmt="json", max_bytes=10)

    many_rows = json.dumps([{"OBJECT_NAME": f"SAT-{i}"} for i in range(5)]).encode("utf-8")
    with pytest.raises(SnapshotLoadError, match="record count"):
        parse_omm_bytes(many_rows, fmt="json", max_records=3)

    csv_payload = b"OBJECT_NAME\nA\nB\nC\nD\n"
    with pytest.raises(SnapshotLoadError, match="CSV row count"):
        parse_omm_bytes(csv_payload, fmt="csv", max_records=2)

    big_file = tmp_path / "catalog.json"
    big_file.write_bytes(b"[]" + b" " * 100)
    with pytest.raises(SnapshotLoadError, match="exceeds limit"):
        load_snapshot(big_file, max_bytes=32)


def test_ephemeris_parser_enforces_size_and_row_caps(tmp_path: Path) -> None:
    """REQ-30: Oversized OEM/OCM payloads and files fail loudly with EphemerisParseError."""
    oem_text = "CCSDS_OEM_VERS = 2.0\n" + "COMMENT x\n" * 20
    with pytest.raises(EphemerisParseError, match="size limit"):
        parse_oem_text(oem_text, max_bytes=32)
    with pytest.raises(EphemerisParseError, match="line count"):
        parse_oem_text(oem_text, max_rows=5)

    ocm_text = "CCSDS_OCM_VERS = 3.0\n" + "COMMENT y\n" * 20
    with pytest.raises(EphemerisParseError, match="size limit"):
        parse_ocm_text(ocm_text, max_bytes=32)
    with pytest.raises(EphemerisParseError, match="line count"):
        parse_ocm_text(ocm_text, max_rows=5)

    oem_file = tmp_path / "sample.oem"
    oem_file.write_text(oem_text, encoding="utf-8")
    with pytest.raises(EphemerisParseError, match="exceeds limit"):
        load_ephemeris_file(oem_file, max_bytes=32)
