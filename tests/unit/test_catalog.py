"""Offline unit tests for CelesTrak OMM JSON/CSV ingestion and SHA-256 snapshots (OG-07)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from orbitguard.catalog import (
    DEFAULT_USER_AGENT,
    CatalogFetchError,
    SnapshotLoadError,
    build_celestrak_url,
    fetch_snapshot,
    load_snapshot,
    parse_omm_bytes,
)


@dataclass
class FakeResponse:
    status_code: int
    content: bytes
    headers: dict[str, str] = field(default_factory=dict)


class FakeSession:
    def __init__(self, response: FakeResponse) -> None:
        self._response = response
        self.calls: list[tuple[str, dict[str, str] | None]] = []

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> FakeResponse:
        _ = timeout
        self.calls.append((url, headers))
        return self._response


def _sample_records() -> list[dict[str, object]]:
    return [
        {
            "OBJECT_NAME": "ISS (ZARYA)",
            "OBJECT_ID": "1998-067A",
            "NORAD_CAT_ID": 25544,
            "EPOCH": "2026-12-10T12:00:00.000000",
            "MEAN_MOTION": 15.5,
            "ECCENTRICITY": 0.0005,
            "INCLINATION": 51.64,
            "RA_OF_ASC_NODE": 120.0,
            "ARG_OF_PERICENTER": 45.0,
            "MEAN_ANOMALY": 10.0,
            "BSTAR": 0.0001,
        },
        {
            "OBJECT_NAME": "POST-2026-SAT",
            "OBJECT_ID": "2026-099A",
            "NORAD_CAT_ID": 100456,
            "EPOCH": "2026-12-01T00:00:00.000000",
            "MEAN_MOTION": 15.1,
            "ECCENTRICITY": 0.0012,
            "INCLINATION": 97.4,
            "RA_OF_ASC_NODE": 10.0,
            "ARG_OF_PERICENTER": 90.0,
            "MEAN_ANOMALY": 200.0,
            "BSTAR": 0.0002,
        },
    ]


def test_build_celestrak_url() -> None:
    url = build_celestrak_url("active", "json")
    assert url == "https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=json"
    with pytest.raises(ValueError, match="non-empty"):
        build_celestrak_url("   ")


def test_fetch_and_load_json_snapshot_with_six_digit_id_and_stale_flag(tmp_path: Path) -> None:
    payload = json.dumps(_sample_records()).encode("utf-8")
    session = FakeSession(FakeResponse(status_code=200, content=payload, headers={"ETag": '"v1"'}))
    now = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)

    snap_dir, manifest = fetch_snapshot(
        "stations",
        fmt="json",
        snapshot_root=tmp_path / "snapshots",
        session=session,
        now_utc=now,
    )

    assert len(session.calls) == 1
    req_url, req_headers = session.calls[0]
    assert req_url.endswith("GROUP=stations&FORMAT=json")
    assert req_headers is not None
    assert req_headers["User-Agent"] == DEFAULT_USER_AGENT
    assert req_headers["Accept-Encoding"] == "gzip"
    assert manifest.record_count == 2
    assert manifest.http_etag == '"v1"'
    assert (snap_dir / "raw.json").read_bytes() == payload

    loaded = load_snapshot(snap_dir, ref_time=now, max_element_age_days=7.0)
    assert len(loaded.records) == 2
    assert loaded.records[1].NORAD_CAT_ID == "100456"
    assert loaded.stale_count == 1  # 2026-12-01 is 10.5 days old
    assert loaded.manifest == manifest


def test_parse_csv_and_direct_file_load_skips_malformed_rows(tmp_path: Path) -> None:
    csv_text = (
        "OBJECT_NAME,OBJECT_ID,NORAD_CAT_ID,EPOCH,MEAN_MOTION,ECCENTRICITY,"
        "INCLINATION,RA_OF_ASC_NODE,ARG_OF_PERICENTER,MEAN_ANOMALY,BSTAR\n"
        "ISS (ZARYA),1998-067A,25544,2026-12-10T12:00:00.000000,15.5,0.0005,"
        "51.64,120.0,45.0,10.0,0.0001\n"
        "BAD-SAT,2026-001A,100999,2026-12-10T12:00:00.000000,15.5,1.5,"
        "51.64,120.0,45.0,10.0,0.0001\n"
    )
    csv_path = tmp_path / "stations.csv"
    csv_path.write_text(csv_text, encoding="utf-8")

    result = load_snapshot(csv_path, ref_time=datetime(2026, 12, 11, tzinfo=UTC))
    assert len(result.records) == 1
    assert result.records[0].NORAD_CAT_ID == "25544"
    assert result.rejected_count == 1
    assert "ECCENTRICITY" in result.rejected_reasons[0]


@pytest.mark.parametrize("status_code", [403, 429, 500])
def test_fetch_snapshot_fast_aborts_on_non_200_with_zero_retries(
    tmp_path: Path, status_code: int
) -> None:
    session = FakeSession(FakeResponse(status_code=status_code, content=b"Forbidden"))
    with pytest.raises(CatalogFetchError) as exc_info:
        fetch_snapshot("active", snapshot_root=tmp_path, session=session)
    assert exc_info.value.status_code == status_code
    assert len(session.calls) == 1  # Strictly zero retries!


def test_load_snapshot_detects_sha256_tampering(tmp_path: Path) -> None:
    payload = json.dumps(_sample_records()).encode("utf-8")
    session = FakeSession(FakeResponse(status_code=200, content=payload))
    snap_dir, _ = fetch_snapshot(
        "active",
        snapshot_root=tmp_path,
        session=session,
        now_utc=datetime(2026, 12, 11, tzinfo=UTC),
    )

    # Tamper with raw bytes on disk
    (snap_dir / "raw.json").write_bytes(payload + b" ")
    with pytest.raises(SnapshotLoadError, match="SHA-256 mismatch"):
        load_snapshot(snap_dir)


def test_parse_omm_bytes_rejects_invalid_json_and_non_list() -> None:
    with pytest.raises(SnapshotLoadError, match="Invalid OMM JSON"):
        parse_omm_bytes(b"{not valid json", fmt="json")
    with pytest.raises(SnapshotLoadError, match="JSON array"):
        parse_omm_bytes(b'{"not": "a list"}', fmt="json")
    assert timedelta(hours=2).total_seconds() == 7200.0
