"""Unit tests for Pydantic v2 domain models and Propagator protocol."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from pydantic import ValidationError

from orbitguard.models import (
    ConjunctionCandidate,
    ObjectSummary,
    OMMRecord,
    ScreeningConfig,
    SnapshotManifest,
)
from orbitguard.propagator import FloatArray, GridState, PairState, Propagator


def _sample_omm(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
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
        "EXTRA_CELESTRAK_FIELD": "ignored-cleanly",
    }
    base.update(overrides)
    return base


def test_omm_record_valid_and_six_digit_norad_id() -> None:
    rec = OMMRecord.model_validate(_sample_omm(NORAD_CAT_ID=100123))
    assert rec.NORAD_CAT_ID == "100123"
    assert rec.EPOCH.tzinfo == UTC

    sgp4_dict = rec.to_sgp4_dict()
    assert sgp4_dict["NORAD_CAT_ID"] == 100123
    assert sgp4_dict["EPOCH"] == "2026-12-10T12:00:00.000000"


@pytest.mark.parametrize(
    "bad_fields",
    [
        {"ECCENTRICITY": -0.01},
        {"ECCENTRICITY": 1.0},
        {"INCLINATION": -1.0},
        {"INCLINATION": 180.1},
        {"MEAN_MOTION": 0.0},
        {"MEAN_MOTION": float("nan")},
        {"NORAD_CAT_ID": 0},
        {"NORAD_CAT_ID": "ABC"},
        {"NORAD_CAT_ID": True},
        {"RA_OF_ASC_NODE": 360.0},
    ],
)
def test_omm_record_rejects_invalid_values(bad_fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        OMMRecord.model_validate(_sample_omm(**bad_fields))


def test_omm_record_stale_check() -> None:
    rec = OMMRecord.model_validate(_sample_omm())
    fresh_t = rec.EPOCH + timedelta(days=2)
    stale_t = rec.EPOCH + timedelta(days=7, seconds=1)
    assert rec.element_age_days(fresh_t) == pytest.approx(2.0)
    assert not rec.is_stale(fresh_t, max_days=7.0)
    assert rec.is_stale(stale_t, max_days=7.0)


def test_screening_config_coarse_radius_and_hash() -> None:
    t0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    t1 = t0 + timedelta(days=7)
    cfg = ScreeningConfig(t_start=t0, t_end=t1)
    # 5 + 16 * (30 / 2) + 15 = 260.0 km
    assert cfg.coarse_radius_km == pytest.approx(260.0)
    assert cfg.config_sha256() == ScreeningConfig(t_start=t0, t_end=t1).config_sha256()
    assert len(cfg.config_sha256()) == 64

    with pytest.raises(ValidationError):
        ScreeningConfig(t_start=t1, t_end=t0)


def test_conjunction_candidate_and_manifest_serialization() -> None:
    now = datetime(2026, 12, 10, 15, 0, tzinfo=UTC)
    obj1 = ObjectSummary(
        OBJECT_DESIGNATOR="25544",
        OBJECT_NAME="ISS (ZARYA)",
        INTERNATIONAL_DESIGNATOR="1998-067A",
        EPOCH=now,
        ELEMENT_AGE_DAYS=1.5,
        STALE_WARNING=False,
    )
    obj2 = ObjectSummary(
        OBJECT_DESIGNATOR="100123",
        OBJECT_NAME="EXAMPLE-DEB",
        INTERNATIONAL_DESIGNATOR="2026-045B",
        EPOCH=now,
        ELEMENT_AGE_DAYS=1.6,
        STALE_WARNING=False,
    )
    cand = ConjunctionCandidate(
        CREATION_DATE=now,
        SCREENING_THRESHOLD_KM=5.0,
        INPUT_CATALOG_SHA256="a" * 64,
        CONFIG_SHA256="b" * 64,
        TCA=now + timedelta(hours=12),
        MISS_DISTANCE_KM=1.842,
        RELATIVE_SPEED_KMS=14.217,
        RELATIVE_POSITION_TEME_KM=(0.912, -1.420, 0.735),
        RELATIVE_VELOCITY_TEME_KMS=(-10.11, 8.42, 5.38),
        RELATIVE_POSITION_RIC_KM=(0.104, 1.812, -0.314),
        OBJECT1=obj1,
        OBJECT2=obj2,
    )
    dumped = cand.model_dump(mode="json")
    assert dumped["OPERATIONAL_STATUS"] == "NON_OPERATIONAL_SCREENING_CANDIDATE"
    assert dumped["REF_FRAME"] == "TEME"
    assert dumped["OBJECT2"]["OBJECT_DESIGNATOR"] == "100123"

    manifest = SnapshotManifest(
        source_url="https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=json",
        fetched_utc=now,
        format="json",
        sha256="c" * 64,
        record_count=200,
        http_etag='"abc123"',
        orbitguard_version="0.1.0",
    )
    assert manifest.record_count == 200


def test_propagator_protocol_runtime_check() -> None:
    class DummyPropagator:
        @property
        def num_objects(self) -> int:
            return 2

        def propagate_grid(self, t0: datetime, offsets_s: FloatArray) -> GridState:
            n_times = len(offsets_s)
            return GridState(
                r=np.zeros((2, n_times, 3), dtype=np.float64),
                v=np.zeros((2, n_times, 3), dtype=np.float64),
                errors=np.zeros((2, n_times), dtype=np.int32),
            )

        def propagate_pair(
            self,
            idx_a: int,
            idx_b: int,
            t0: datetime,
            offset_s: float,
        ) -> PairState:
            z = np.zeros(3, dtype=np.float64)
            return PairState(r_a=z, v_a=z, r_b=z, v_b=z, err_a=0, err_b=0)

    prop = DummyPropagator()
    assert isinstance(prop, Propagator)
    grid = prop.propagate_grid(datetime(2026, 12, 10, tzinfo=UTC), np.array([0.0, 30.0]))
    assert grid.r.shape == (2, 2, 3)
    pair = prop.propagate_pair(0, 1, datetime(2026, 12, 10, tzinfo=UTC), 15.0)
    assert pair.err_a == 0 and pair.err_b == 0
