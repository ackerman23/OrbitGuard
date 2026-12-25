"""Unit tests for OG-45: ergonomic Python SDK, lean extras, connectors, and server factory."""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest

import orbitguard as og
from orbitguard.connectors import (
    CatalogSource,
    ConnectorAuthError,
    EUSSTSource,
    LocalFileSource,
    SpaceTrackSource,
    TraCSSSource,
)
from orbitguard.server import create_app

T0 = datetime(2026, 6, 1, 0, 0, 0, tzinfo=UTC)


@dataclass
class _StubResponse:
    status_code: int
    content: bytes
    headers: dict[str, str]


class _StubSession:
    def __init__(self, payload: bytes, *, login_code: int = 200, get_code: int = 200) -> None:
        self._payload = payload
        self._login_code = login_code
        self._get_code = get_code
        self.calls: list[tuple[str, str]] = []

    def post(
        self,
        url: str,
        *,
        data: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> _StubResponse:
        self.calls.append(("POST", url))
        return _StubResponse(status_code=self._login_code, content=b"{}", headers={})

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> _StubResponse:
        self.calls.append(("GET", url))
        return _StubResponse(status_code=self._get_code, content=self._payload, headers={})


def _sample_omm_json(tmp_path: Path) -> Path:
    recs = [
        {
            "OBJECT_NAME": "SAT-ALPHA",
            "OBJECT_ID": "2026-001A",
            "NORAD_CAT_ID": 90001,
            "EPOCH": T0.strftime("%Y-%m-%dT%H:%M:%S.%f"),
            "MEAN_MOTION": 15.5,
            "ECCENTRICITY": 0.0005,
            "INCLINATION": 51.6,
            "RA_OF_ASC_NODE": 0.0,
            "ARG_OF_PERICENTER": 0.0,
            "MEAN_ANOMALY": 0.0,
        },
        {
            "OBJECT_NAME": "SAT-BETA",
            "OBJECT_ID": "2026-002A",
            "NORAD_CAT_ID": 90002,
            "EPOCH": T0.strftime("%Y-%m-%dT%H:%M:%S.%f"),
            "MEAN_MOTION": 15.5,
            "ECCENTRICITY": 0.0005,
            "INCLINATION": 98.0,
            "RA_OF_ASC_NODE": 0.0,
            "ARG_OF_PERICENTER": 0.0,
            "MEAN_ANOMALY": 0.0,
        },
    ]
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(recs), encoding="utf-8")
    return path


def test_sdk_five_line_offline_screening(tmp_path: Path) -> None:
    sample_path = _sample_omm_json(tmp_path)
    run = og.screen(sample_path, hours=3.0, threshold_km=25.0)
    assert len(run.candidates) >= 1
    assert run.stats.num_objects == 2
    assert len(run.to_dicts()) == len(run.candidates)
    parsed = json.loads(run.to_json())
    assert len(parsed["CANDIDATES"]) == len(run.candidates)
    assert parsed["SUMMARY"]["REFINED_ENCOUNTERS"] == len(run.candidates)


def test_sdk_pc_and_pc_max() -> None:
    res = og.pc(
        [0.05, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [[0.04, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.04]],
        hbr_km=0.02,
        method="serra",
    )
    assert 0.0 < res.pc < 1.0
    upper = og.pc_max(0.1, hbr_km=0.02)
    assert upper.pc_max > 0.0


def test_connectors_local_and_byo_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_path = _sample_omm_json(tmp_path)
    payload = sample_path.read_bytes()

    local_src = LocalFileSource(sample_path)
    assert isinstance(local_src, CatalogSource)
    assert len(local_src.fetch_omm()) == 2
    assert len(og.screen(local_src, hours=3.0, threshold_km=25.0).candidates) >= 1

    # Missing credentials fail clearly without any network call
    monkeypatch.delenv("SPACETRACK_IDENTITY", raising=False)
    monkeypatch.delenv("SPACETRACK_PASSWORD", raising=False)
    monkeypatch.delenv("TRACSS_API_KEY", raising=False)
    monkeypatch.delenv("EUSST_API_TOKEN", raising=False)
    with pytest.raises(ConnectorAuthError):
        SpaceTrackSource().fetch_omm()
    with pytest.raises(ConnectorAuthError):
        TraCSSSource().fetch_omm()
    with pytest.raises(ConnectorAuthError):
        EUSSTSource().fetch_omm()

    # Injected sessions exercise full auth + parse flow offline
    st_sess = _StubSession(payload)
    st_recs = SpaceTrackSource(identity="user", password="secret", session=st_sess).fetch_omm()
    assert len(st_recs) == 2
    assert st_sess.calls[0][0] == "POST" and st_sess.calls[1][0] == "GET"

    tr_sess = _StubSession(payload)
    assert len(TraCSSSource(api_key="tok", session=tr_sess).fetch_omm()) == 2

    eu_sess = _StubSession(payload)
    assert len(EUSSTSource(token="tok", session=eu_sess).fetch_omm()) == 2


def test_pyproject_lean_core_dependencies() -> None:
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    core_deps = {
        d.split(">")[0].split("<")[0].split("=")[0].strip() for d in data["project"]["dependencies"]
    }
    assert {"sgp4", "numpy", "scipy", "pydantic", "pydantic-settings", "pyerfa"}.issubset(core_deps)
    for forbidden in ("plotly", "fastapi", "requests", "requests-cache", "typer"):
        assert forbidden not in core_deps
    extras = data["project"]["optional-dependencies"]
    for extra in ("fetch", "plot", "cli", "server", "archive", "mcp", "dev"):
        assert extra in extras


def test_optional_server_raises_helpful_error_when_fastapi_absent() -> None:
    try:
        import fastapi  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match=r"orbitguard\[server\]"):
            create_app()
