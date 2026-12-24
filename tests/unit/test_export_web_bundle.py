"""Offline unit tests for scripts/export_web_bundle.py (OG-19)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from scripts.export_web_bundle import (
    BUNDLE_FILENAMES,
    deduplicate_records,
    export_web_bundle,
    has_valid_bundle,
    main,
)

from orbitguard.catalog import CatalogFetchError
from orbitguard.models import OMMRecord

FIXTURE_30SAT = Path(__file__).resolve().parents[1] / "fixtures" / "omm_30sat_snapshot"
START_UTC = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)


def _sample_omm(norad_id: str, epoch: datetime, name: str = "SAT-TEST") -> OMMRecord:
    return OMMRecord(
        OBJECT_NAME=name,
        OBJECT_ID="2026-001A",
        NORAD_CAT_ID=norad_id,
        EPOCH=epoch,
        MEAN_MOTION=15.05,
        ECCENTRICITY=0.0005,
        INCLINATION=51.6,
        RA_OF_ASC_NODE=10.0,
        ARG_OF_PERICENTER=20.0,
        MEAN_ANOMALY=30.0,
    )


def test_deduplicate_records_keeps_newest_epoch_and_merges_groups() -> None:
    t_old = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
    t_new = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)

    rec_old = _sample_omm("25544", t_old, name="ISS (OLD)")
    rec_new = _sample_omm("25544", t_new, name="ISS (ZARYA)")
    rec_other = _sample_omm("100005", t_new, name="NEW-6DIGIT")

    records, groups_by_id = deduplicate_records(
        [
            ("stations", [rec_old]),
            ("visual", [rec_new, rec_other]),
        ]
    )

    assert [r.NORAD_CAT_ID for r in records] == ["25544", "100005"]
    assert records[0].OBJECT_NAME == "ISS (ZARYA)"
    assert t_new == records[0].EPOCH
    assert groups_by_id["25544"] == ["stations", "visual"]
    assert groups_by_id["100005"] == ["visual"]


def test_export_web_bundle_offline_snapshot(tmp_path: Path) -> None:
    out_dir = tmp_path / "web_data"
    result = export_web_bundle(
        out_dir=out_dir,
        snapshot=FIXTURE_30SAT,
        t_start=START_UTC,
        hours=6.0,
        coarse_step_s=30.0,
        threshold_km=5.0,
    )

    assert not result.used_existing_fallback
    assert result.object_count == 30
    assert result.stale_count == 1
    assert result.candidate_count == 16
    assert has_valid_bundle(out_dir)

    for filename in BUNDLE_FILENAMES:
        assert (out_dir / filename).is_file()

    catalog = json.loads((out_dir / "catalog.json").read_text(encoding="utf-8"))
    conjunctions = json.loads((out_dir / "conjunctions.json").read_text(encoding="utf-8"))
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))

    assert catalog["schema_version"] == "orbitguard-web-catalog-v1"
    assert catalog["operational_status"] == "NON_OPERATIONAL_SCREENING_CANDIDATE"
    assert catalog["record_count"] == 30
    assert catalog["stale_count"] == 1
    first_obj = catalog["objects"][0]
    for key in ("OBJECT_NAME", "EPOCH", "MEAN_MOTION", "NORAD_CAT_ID", "PERIGEE_KM", "REGIME"):
        assert key in first_obj

    assert len(conjunctions["CANDIDATES"]) == 16
    assert meta["object_count"] == 30
    assert meta["candidate_count"] == 16
    assert meta["catalog_sha256"] == catalog["catalog_sha256"]

    # Verify recorded SHA-256 digests in meta.json match written files byte-for-byte.
    for fname in ("catalog.json", "conjunctions.json"):
        raw = (out_dir / fname).read_bytes()
        assert meta["bundle_files"][fname]["bytes"] == len(raw)
        assert meta["bundle_files"][fname]["sha256"] == hashlib.sha256(raw).hexdigest()


def test_export_web_bundle_preserves_existing_on_transient_fetch_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "web_data"
    initial = export_web_bundle(
        out_dir=out_dir,
        snapshot=FIXTURE_30SAT,
        t_start=START_UTC,
        hours=6.0,
    )
    before_bytes = {f: (out_dir / f).read_bytes() for f in BUNDLE_FILENAMES}

    def _boom(**_kwargs: object) -> tuple[Path, object]:
        msg = "HTTP 429 Too Many Requests from CelesTrak"
        raise CatalogFetchError(
            msg,
            url="https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=json",
            status_code=429,
        )

    monkeypatch.setattr("scripts.export_web_bundle.fetch_snapshot", _boom)

    preserved = export_web_bundle(
        out_dir=out_dir,
        snapshot=None,
        groups=("stations",),
        t_start=START_UTC + timedelta(hours=6),
        keep_existing_on_error=True,
    )

    assert preserved.used_existing_fallback
    assert preserved.object_count == initial.object_count
    assert preserved.candidate_count == initial.candidate_count
    assert {f: (out_dir / f).read_bytes() for f in BUNDLE_FILENAMES} == before_bytes


def test_export_web_bundle_fails_without_existing_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "empty_data"

    def _boom(**_kwargs: object) -> tuple[Path, object]:
        msg = "HTTP 503 Service Unavailable"
        raise CatalogFetchError(
            msg,
            url="https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=json",
            status_code=503,
        )

    monkeypatch.setattr("scripts.export_web_bundle.fetch_snapshot", _boom)

    exit_code = main(
        [
            "--out-dir",
            str(out_dir),
            "--group",
            "stations",
            "--keep-existing-on-error",
        ]
    )
    assert exit_code == 1
    assert not has_valid_bundle(out_dir)


def test_export_web_bundle_cli_dry_run_offline(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_bundle"
    exit_code = main(
        [
            "--out-dir",
            str(out_dir),
            "--snapshot",
            str(FIXTURE_30SAT),
            "--start",
            "2026-12-10T12:00:00Z",
            "--hours",
            "6",
        ]
    )
    assert exit_code == 0
    assert has_valid_bundle(out_dir)


def test_export_web_bundle_with_satcat_sidecar(tmp_path: Path) -> None:
    out_dir = tmp_path / "satcat_bundle"
    satcat_csv = tmp_path / "satcat.csv"
    satcat_csv.write_text(
        "OBJECT_NAME,OBJECT_ID,NORAD_CAT_ID,OBJECT_TYPE,OPS_STATUS_CODE,OWNER,"
        "LAUNCH_DATE,LAUNCH_SITE,DECAY_DATE,PERIOD,INCLINATION,APOGEE,PERIGEE,RCS\n"
        "LEO550-CROSS-A,2026-001A,90101,PAY,+,MA,2024-05-12,FRGUI,,95.6,97.6,550,550,2.45\n"
        "UNRELATED-SAT,1999-001A,999999,PAY,+,US,1999-01-01,AFETR,,96.0,51.6,400,400,1.0\n",
        encoding="utf-8",
    )

    result = export_web_bundle(
        out_dir=out_dir,
        snapshot=FIXTURE_30SAT,
        t_start=START_UTC,
        hours=6.0,
        satcat_csv=satcat_csv,
    )
    assert result.object_count == 30
    satcat_path = out_dir / "satcat_meta.json"
    assert satcat_path.is_file()

    satcat = json.loads(satcat_path.read_text(encoding="utf-8"))
    assert satcat["schema_version"] == "orbitguard-satcat-meta-v1"
    assert satcat["count"] == 1
    assert "90101" in satcat["records"]
    assert "999999" not in satcat["records"]
    assert satcat["records"]["90101"]["ow"] == "MA"
    assert satcat["records"]["90101"]["ld"] == "2024-05-12"
    assert satcat["records"]["90101"]["rcs"] == 2.45

    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["satcat_meta"]["path"] == "satcat_meta.json"
    assert meta["satcat_meta"]["count"] == 1
