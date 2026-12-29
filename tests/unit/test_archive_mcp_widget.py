"""Unit tests for Parquet/DuckDB archive, MCP server tools, anywidget, and action.yml (#92)."""

from __future__ import annotations

import importlib
import inspect
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from orbitguard.archive import (
    ParquetArchive,
    PostgresTimescaleSink,
    cdm_to_archive_row,
    omm_to_archive_row,
    query_archive_duckdb,
)
from orbitguard.ccsds import CDMMessage, CDMObject, write_cdm_kvn
from orbitguard.cli import app
from orbitguard.mcp_server import create_mcp_server, invoke_mcp_tool, list_mcp_tools
from orbitguard.models import OMMRecord
from orbitguard.widget import RIC_BPLANE_ESM, RicBPlaneWidgetSpec, create_ric_bplane_widget

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sample_omm() -> OMMRecord:
    return OMMRecord(
        OBJECT_NAME="ISS (ZARYA)",
        OBJECT_ID="1998-067A",
        EPOCH=datetime(2026, 12, 25, 0, 0, 0, tzinfo=UTC),
        MEAN_MOTION=15.5,
        ECCENTRICITY=0.0005,
        INCLINATION=51.64,
        RA_OF_ASC_NODE=120.0,
        ARG_OF_PERICENTER=40.0,
        MEAN_ANOMALY=15.0,
        EPHEMERIS_TYPE=0,
        CLASSIFICATION_TYPE="U",
        NORAD_CAT_ID="25544",
        ELEMENT_SET_NO=999,
        REV_AT_EPOCH=50000,
        BSTAR=0.0001,
        MEAN_MOTION_DOT=0.00001,
        MEAN_MOTION_DDOT=0.0,
    )


def _sample_cdm() -> CDMMessage:
    tca = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
    cov = (
        (3600.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, 40000.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 3600.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.01, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.01, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.01),
    )
    return CDMMessage(
        CREATION_DATE=tca - timedelta(hours=12),
        ORIGINATOR="TEST",
        MESSAGE_ID="MCP-CDM-1",
        TCA=tca,
        MISS_DISTANCE_M=58.3,
        RELATIVE_SPEED_MS=14000.0,
        RELATIVE_POSITION_RTN_M=(30.0, 0.0, 50.0),
        RELATIVE_VELOCITY_RTN_MS=(0.0, -14000.0, 0.0),
        OBJECT1=CDMObject(
            OBJECT="OBJECT1",
            OBJECT_DESIGNATOR="25544",
            OBJECT_NAME="ISS (ZARYA)",
            POSITION_KM=(6800.0, 0.0, 0.0),
            VELOCITY_KMS=(0.0, 7.656, 0.0),
            COVARIANCE_RTN_M2=cov,
        ),
        OBJECT2=CDMObject(
            OBJECT="OBJECT2",
            OBJECT_DESIGNATOR="49863",
            OBJECT_NAME="COSMOS 1408 DEB",
            POSITION_KM=(6800.03, 0.0, 0.05),
            VELOCITY_KMS=(0.0, -6.344, 0.0),
            COVARIANCE_RTN_M2=cov,
        ),
    )


def test_parquet_archive_and_postgres_ddl(tmp_path: Path) -> None:
    run_utc = datetime(2026, 12, 25, 6, 0, 0, tzinfo=UTC)
    rec = _sample_omm()
    cdm = _sample_cdm()

    assert omm_to_archive_row(rec, run_utc=run_utc)["norad_cat_id"] == "25544"
    assert cdm_to_archive_row(cdm, event_id="EVT-1")["conjunction_event_id"] == "EVT-1"

    archive = ParquetArchive(tmp_path / "archive", allow_jsonl_fallback=True)
    cat_path = archive.write_catalog([rec], run_utc=run_utc)
    cdm_path = archive.write_cdms([cdm], run_utc=run_utc, event_ids=["EVT-1"])
    assert cat_path.exists()
    assert cdm_path.exists()
    assert "dt=2026-12-25" in str(cat_path)

    pg = PostgresTimescaleSink("postgresql://user:pass@localhost/orbitguard")
    ddl = pg.build_ddl(enable_timescale=True)
    assert any("orbitguard_candidates" in s for s in ddl)
    assert any("create_hypertable" in s for s in ddl)


def test_mcp_tools_typed_smoke_and_provenance(tmp_path: Path) -> None:
    tools = list_mcp_tools()
    names = {t["name"] for t in tools}
    assert {"screen_catalog", "compute_pc", "track_cdms", "plan_cam", "predict_pass"} <= names

    # 1. compute_pc
    pc_out = invoke_mcp_tool(
        "compute_pc",
        {
            "rel_pos_km": [0.03, 0.0, 0.05],
            "rel_vel_kms": [0.0, -14.0, 0.0],
            "combined_cov_km2": [[0.0036, 0, 0], [0, 0.04, 0], [0, 0, 0.0036]],
            "hbr_km": 0.02,
        },
    )
    assert pc_out["pc"] > 1e-4
    assert len(pc_out["provenance_sha256"]) == 64

    # 2. track_cdms
    cdm_kvn = write_cdm_kvn(_sample_cdm())
    track_out = invoke_mcp_tool("track_cdms", {"cdm_texts": [cdm_kvn]})
    assert track_out["event_count"] == 1
    assert len(track_out["provenance_sha256"]) == 64

    # 3. plan_cam
    cam_out = invoke_mcp_tool(
        "plan_cam",
        {
            "rel_pos_ric_km": [0.03, 0.0, 0.05],
            "rel_vel_ric_kms": [0.0, -14.0, 0.0],
            "combined_cov_ric_km2": [[0.0036, 0, 0], [0, 0.04, 0], [0, 0, 0.0036]],
            "tca_utc": "2026-12-25T12:00:00Z",
            "pc_req": 1e-5,
            "lead_time_s": 2700.0,
        },
    )
    assert cam_out["DECISION"] == "GO_BURN"
    assert len(cam_out["provenance_sha256"]) == 64

    # 4. predict_pass (ISS over Casablanca over 24h)
    rec = _sample_omm()
    pass_out = invoke_mcp_tool(
        "predict_pass",
        {
            "omm": rec.model_dump(mode="json"),
            "site_lat_deg": 33.5731,
            "site_lon_deg": -7.5898,
            "start_utc": "2026-12-25T00:00:00Z",
            "hours": 24.0,
            "min_elevation_deg": 10.0,
            "step_s": 60.0,
        },
    )
    assert pass_out["pass_count"] >= 1
    assert len(pass_out["provenance_sha256"]) == 64

    # 5. screen_catalog on a tiny local JSON catalog
    cat_file = tmp_path / "mini_cat.json"
    cat_file.write_text(json.dumps([rec.model_dump(mode="json")]), encoding="utf-8")
    scr_out = invoke_mcp_tool(
        "screen_catalog",
        {
            "catalog_path": str(cat_file),
            "hours": 1.0,
            "start_utc": "2026-12-25T00:00:00Z",
        },
    )
    assert scr_out["num_objects"] == 1
    assert len(scr_out["provenance_sha256"]) == 64

    with pytest.raises(KeyError):
        invoke_mcp_tool("does_not_exist", {})

    # CLI `orbitguard mcp --list-tools`
    runner = CliRunner()
    res = runner.invoke(app, ["mcp", "--list-tools"])
    assert res.exit_code == 0, res.output
    listed = json.loads(res.output)
    assert len(listed) == 5


def test_ric_bplane_widget_and_github_action_files() -> None:
    widget = create_ric_bplane_widget(
        rel_pos_ric_m=(30.0, 0.0, 50.0),
        sigma_rtn_m=(60.0, 200.0, 60.0),
        hbr_m=20.0,
        pc=2.5e-4,
    )
    assert "export function render" in RIC_BPLANE_ESM
    if isinstance(widget, RicBPlaneWidgetSpec):
        html = widget.to_html()
        assert "OrbitGuard 3D RIC B-Plane" in html
        assert "og-ric-canvas" in html

    action_yml = (REPO_ROOT / "action.yml").read_text(encoding="utf-8")
    assert 'using: "composite"' in action_yml
    assert "orbitguard screen" in action_yml
    assert "--output-dir" in action_yml
    assert "--out-dir" not in action_yml
    assert "ls -1dt" not in action_yml
    assert "tracker_state.json" in action_yml
    assert "ParquetArchive" in action_yml

    sample_wf = (REPO_ROOT / "examples/workflows/private-fleet-ops.yml").read_text(encoding="utf-8")
    assert "uses: ackerman23/OrbitGuard@v" in sample_wf
    assert "alert_state.json" in sample_wf
    assert "tracker_state.json" in sample_wf
    assert "slack-webhook-url" in sample_wf


def test_parquet_archive_timestamped_runs_and_duckdb_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = ParquetArchive(tmp_path / "archive", allow_jsonl_fallback=True)
    rec = _sample_omm()
    t1 = datetime(2026, 12, 25, 6, 0, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 25, 8, 0, 0, tzinfo=UTC)

    p1 = archive.write_catalog([rec], run_utc=t1)
    p2 = archive.write_catalog([rec], run_utc=t2)
    assert p1 != p2
    assert p1.exists() and p2.exists()

    p_det = archive.write_catalog([rec], run_utc=t2, overwrite=True)
    assert p_det.name in {"catalog.parquet", "catalog.jsonl"}

    # Mock duckdb to verify external access lockdown and JSONL fallback
    executed: list[str] = []

    class _FakeCursor:
        def __init__(self) -> None:
            self.description = [("cnt",)]

        def fetchall(self) -> list[tuple[int]]:
            return [(1,)]

    class _FakeConn:
        def execute(self, sql: str) -> _FakeCursor:
            executed.append(sql)
            return _FakeCursor()

        def close(self) -> None:
            pass

    real_import = importlib.import_module

    def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "duckdb":
            return SimpleNamespace(connect=lambda _: _FakeConn())
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _fake_import)
    rows = query_archive_duckdb(tmp_path / "archive", "SELECT COUNT(*) AS cnt FROM catalog")
    assert rows == [{"cnt": 1}]
    assert any("read_json_auto" in s for s in executed)
    assert "SET enable_external_access = false" in executed
    assert "SET allow_community_extensions = false" in executed


def test_mcp_path_confinement_input_caps_and_typed_fastmcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.json"
    rec = _sample_omm()
    outside.write_text(json.dumps([rec.model_dump(mode="json")]), encoding="utf-8")
    inside = allowed / "cat.json"
    inside.write_text(json.dumps([rec.model_dump(mode="json")]), encoding="utf-8")
    escape_link = allowed / "escape.json"
    escape_link.symlink_to(outside)

    # Inside allowed_root succeeds
    ok = invoke_mcp_tool(
        "screen_catalog",
        {"catalog_path": "cat.json", "hours": 1.0, "start_utc": "2026-12-25T00:00:00Z"},
        allowed_root=allowed,
    )
    assert ok["num_objects"] == 1

    # Traversal, outside absolute path, and escaping symlink all rejected
    for bad_path in ("../outside.json", str(outside), str(escape_link)):
        with pytest.raises(ValueError):
            invoke_mcp_tool(
                "screen_catalog",
                {"catalog_path": bad_path, "hours": 1.0},
                allowed_root=allowed,
            )

    # Input caps and 3x3 covariance validation
    with pytest.raises(ValidationError):
        invoke_mcp_tool("screen_catalog", {"catalog_path": str(inside), "threshold_km": 600.0})
    with pytest.raises(ValidationError):
        invoke_mcp_tool("track_cdms", {"cdm_texts": ["x"] * 51})
    with pytest.raises(ValidationError):
        invoke_mcp_tool(
            "compute_pc",
            {
                "rel_pos_km": [0.1, 0.0, 0.0],
                "rel_vel_kms": [0.0, -14.0, 0.0],
                "combined_cov_km2": [[1.0, 0.0], [0.0, 1.0]],
            },
        )
    with pytest.raises(ValidationError):
        invoke_mcp_tool(
            "plan_cam",
            {
                "rel_pos_ric_km": [0.1, 0.0, 0.0],
                "rel_vel_ric_kms": [0.0, -14.0, 0.0],
                "combined_cov_ric_km2": [[1.0, 0.0], [0.0, 1.0]],
                "tca_utc": "2026-12-25T12:00:00Z",
            },
        )

    # Verify create_mcp_server registers explicit typed tool signatures (not opaque `arguments`)
    registered: dict[str, Any] = {}

    class _FakeFastMCP:
        def __init__(self, name: str) -> None:
            self.name = name

        def tool(self, *, name: str, description: str) -> Any:
            def _dec(fn: Any) -> Any:
                registered[name] = fn
                return fn

            return _dec

    real_import = importlib.import_module

    def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "mcp.server.fastmcp":
            return SimpleNamespace(FastMCP=_FakeFastMCP)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _fake_import)
    create_mcp_server(allowed_root=allowed)
    assert set(registered) == {
        "screen_catalog",
        "compute_pc",
        "track_cdms",
        "plan_cam",
        "predict_pass",
    }
    for fn in registered.values():
        params = list(inspect.signature(fn).parameters)
        assert "arguments" not in params
    assert "catalog_path" in inspect.signature(registered["screen_catalog"]).parameters
    assert "combined_cov_km2" in inspect.signature(registered["compute_pc"]).parameters


def test_widget_xss_escaping_inline_script_and_cleanup() -> None:
    spec = RicBPlaneWidgetSpec(
        title='<script>alert("xss")</script>',
        rel_pos_ric_m=(30.0, 0.0, 50.0),
        sigma_rtn_m=(60.0, 200.0, 60.0),
        hbr_m=20.0,
        pc=None,
    )
    rendered = spec.to_html()
    assert '<script>alert("xss")</script>' not in rendered
    assert "&lt;script&gt;alert(" in rendered
    assert "<script>" in rendered
    assert "Pc=N/A" in rendered
    assert spec._repr_html_() == rendered
    assert "removeEventListener" in RIC_BPLANE_ESM
