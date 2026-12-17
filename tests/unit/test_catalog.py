"""Offline unit tests for CelesTrak OMM JSON/CSV ingestion and SHA-256 snapshots (OG-07)."""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import requests
from requests.adapters import BaseAdapter
from requests.models import PreparedRequest, Response
from urllib3.response import HTTPResponse

from orbitguard.catalog import (
    DEFAULT_USER_AGENT,
    CatalogFetchError,
    SnapshotLoadError,
    build_celestrak_url,
    create_cached_session,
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


class MockHTTPAdapter(BaseAdapter):
    """Offline requests.adapters.BaseAdapter compatible with requests_cache.CachedSession."""

    def __init__(
        self,
        status_code: int = 200,
        content: bytes = b"[]",
        headers: dict[str, str] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        super().__init__()
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}
        self.error = error
        self.calls: list[tuple[str, dict[str, str]]] = []

    def send(
        self,
        request: PreparedRequest,
        stream: bool = False,
        timeout: float | tuple[float, float] | tuple[float, None] | None = None,
        verify: bool | str = True,
        cert: bytes | str | tuple[bytes | str, bytes | str] | None = None,
        proxies: object = None,
    ) -> Response:
        _ = (stream, timeout, verify, cert, proxies)
        url = request.url or ""
        self.calls.append((url, dict(request.headers)))
        if self.error is not None:
            raise self.error

        resp = Response()
        resp.status_code = self.status_code
        resp._content = self.content
        resp.url = url
        resp.headers.update(self.headers)
        resp.request = request
        resp.raw = HTTPResponse(
            body=io.BytesIO(self.content),
            status=self.status_code,
            headers=self.headers,
            preload_content=False,
            request_url=url,
        )
        return resp

    def close(self) -> None:
        return None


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


def test_cached_session_2h_sqlite_cache_hit(tmp_path: Path) -> None:
    payload = json.dumps(_sample_records()).encode("utf-8")
    adapter = MockHTTPAdapter(status_code=200, content=payload, headers={"ETag": '"v2"'})
    session = create_cached_session(cache_path=tmp_path / "cache" / "celestrak")
    try:
        assert session.expire_after == timedelta(hours=2)
        session.mount("https://", adapter)

        t1 = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
        t2 = datetime(2026, 12, 11, 12, 0, 1, tzinfo=UTC)
        _, manifest1 = fetch_snapshot(
            "stations",
            fmt="json",
            snapshot_root=tmp_path / "snapshots",
            session=session,
            now_utc=t1,
        )
        _, manifest2 = fetch_snapshot(
            "stations",
            fmt="json",
            snapshot_root=tmp_path / "snapshots",
            session=session,
            now_utc=t2,
        )

        assert len(adapter.calls) == 1
        assert manifest1.sha256 == manifest2.sha256
        assert manifest2.record_count == 2
        assert manifest2.http_etag == '"v2"'
    finally:
        session.close()


def test_fetch_snapshot_csv_with_six_digit_norad_id(tmp_path: Path) -> None:
    csv_bytes = (
        b"OBJECT_NAME,OBJECT_ID,NORAD_CAT_ID,EPOCH,MEAN_MOTION,ECCENTRICITY,"
        b"INCLINATION,RA_OF_ASC_NODE,ARG_OF_PERICENTER,MEAN_ANOMALY,BSTAR\n"
        b"ISS (ZARYA),1998-067A,25544,2026-12-10T12:00:00.000000,15.5,0.0005,"
        b"51.64,120.0,45.0,10.0,0.0001\n"
        b"NEW-SAT,2026-101A,100123,2026-12-10T12:00:00.000000,15.2,0.0010,"
        b"97.4,10.0,90.0,200.0,0.0002\n"
    )
    adapter = MockHTTPAdapter(status_code=200, content=csv_bytes)
    session = create_cached_session(cache_path=tmp_path / "cache" / "celestrak")
    try:
        session.mount("https://", adapter)
        snap_dir, manifest = fetch_snapshot(
            "stations",
            fmt="csv",
            snapshot_root=tmp_path / "snapshots",
            session=session,
            now_utc=datetime(2026, 12, 11, 12, 0, tzinfo=UTC),
        )
    finally:
        session.close()

    assert len(adapter.calls) == 1
    assert adapter.calls[0][0].endswith("GROUP=stations&FORMAT=csv")
    assert manifest.format == "csv"
    assert manifest.record_count == 2
    assert (snap_dir / "raw.csv").read_bytes() == csv_bytes

    loaded = load_snapshot(snap_dir, ref_time=datetime(2026, 12, 11, 12, 0, tzinfo=UTC))
    assert [rec.NORAD_CAT_ID for rec in loaded.records] == ["25544", "100123"]


@pytest.mark.parametrize("status_code", [403, 429])
def test_cached_session_does_not_cache_403_or_429(tmp_path: Path, status_code: int) -> None:
    adapter = MockHTTPAdapter(status_code=status_code, content=b"Blocked")
    session = create_cached_session(cache_path=tmp_path / "cache" / "celestrak")
    try:
        session.mount("https://", adapter)
        for expected_calls in (1, 2):
            with pytest.raises(CatalogFetchError) as exc_info:
                fetch_snapshot("active", snapshot_root=tmp_path / "snapshots", session=session)
            assert exc_info.value.status_code == status_code
            assert "2-hour IP blocks" in str(exc_info.value)
            assert len(adapter.calls) == expected_calls
    finally:
        session.close()


def test_fetch_snapshot_network_error_fast_aborts(tmp_path: Path) -> None:
    adapter = MockHTTPAdapter(error=requests.ConnectionError("offline"))
    session = create_cached_session(cache_path=tmp_path / "cache" / "celestrak")
    try:
        session.mount("https://", adapter)
        with pytest.raises(CatalogFetchError, match="Network error") as exc_info:
            fetch_snapshot("active", snapshot_root=tmp_path / "snapshots", session=session)
        assert exc_info.value.status_code is None
        assert len(adapter.calls) == 1
    finally:
        session.close()


def test_load_snapshot_and_parse_error_paths(tmp_path: Path) -> None:
    with pytest.raises(SnapshotLoadError, match="does not exist"):
        load_snapshot(tmp_path / "missing")

    empty_dir = tmp_path / "empty_snap"
    empty_dir.mkdir()
    with pytest.raises(SnapshotLoadError, match=re.escape("missing manifest.json")):
        load_snapshot(empty_dir)

    (empty_dir / "manifest.json").write_text("{bad json", encoding="utf-8")
    with pytest.raises(SnapshotLoadError, match=re.escape("Invalid manifest.json")):
        load_snapshot(empty_dir)

    valid_manifest = {
        "source_url": "https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=json",
        "fetched_utc": "2026-12-11T12:00:00Z",
        "format": "json",
        "sha256": "0" * 64,
        "record_count": 0,
        "orbitguard_version": "0.1.0",
    }
    (empty_dir / "manifest.json").write_text(json.dumps(valid_manifest), encoding="utf-8")
    with pytest.raises(SnapshotLoadError, match=re.escape("missing raw.json")):
        load_snapshot(empty_dir)

    txt_file = tmp_path / "catalog.txt"
    txt_file.write_text("hello", encoding="utf-8")
    with pytest.raises(SnapshotLoadError, match="Unsupported direct catalog file"):
        load_snapshot(txt_file)

    with pytest.raises(SnapshotLoadError, match="Empty or headerless OMM CSV"):
        parse_omm_bytes(b"", fmt="csv")

    mixed_json = json.dumps([123, _sample_records()[0]]).encode("utf-8")
    parsed = parse_omm_bytes(mixed_json, fmt="json", ref_time=datetime(2026, 12, 11, tzinfo=UTC))
    assert len(parsed.records) == 1
    assert parsed.rejected_count == 1
    assert "expected object" in parsed.rejected_reasons[0]


def test_stale_element_age_boundary() -> None:
    rec = _sample_records()[0]  # EPOCH = 2026-12-10T12:00:00
    payload = json.dumps([rec]).encode("utf-8")
    epoch = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)

    fresh = parse_omm_bytes(payload, fmt="json", ref_time=epoch + timedelta(days=6.9))
    stale_past = parse_omm_bytes(payload, fmt="json", ref_time=epoch + timedelta(days=7.1))
    stale_future = parse_omm_bytes(payload, fmt="json", ref_time=epoch - timedelta(days=7.1))

    assert fresh.stale_count == 0
    assert stale_past.stale_count == 1
    assert stale_future.stale_count == 1
