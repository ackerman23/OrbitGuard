"""Offline unit tests for SGP4Propagator (OG-08)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from orbitguard.models import OMMRecord
from orbitguard.propagator import Propagator, SGP4Propagator


def _sample_omm(**overrides: object) -> OMMRecord:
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
    }
    base.update(overrides)
    return OMMRecord.model_validate(base)


def test_sgp4_propagator_from_omm_and_grid_matches_pair() -> None:
    rec_a = _sample_omm()
    rec_b = _sample_omm(
        OBJECT_NAME="POST-2026-SAT",
        OBJECT_ID="2026-099A",
        NORAD_CAT_ID=100456,
        RA_OF_ASC_NODE=300.0,
    )
    prop = SGP4Propagator.from_omm_records([rec_a, rec_b])
    assert isinstance(prop, Propagator)
    assert prop.num_objects == 2

    t0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    offsets = np.array([0.0, 30.0, 60.0], dtype=np.float64)
    grid = prop.propagate_grid(t0, offsets)

    assert grid.r.shape == (2, 3, 3)
    assert grid.v.shape == (2, 3, 3)
    assert grid.errors.shape == (2, 3)
    assert np.all(grid.errors == 0)

    # Check physical LEO scales (~6700-7000 km radius, ~7.4-7.8 km/s speed)
    r_norm = float(np.linalg.norm(grid.r[0, 0]))
    v_norm = float(np.linalg.norm(grid.v[0, 0]))
    assert 6700.0 < r_norm < 7000.0
    assert 7.4 < v_norm < 7.8

    # Vectorized grid and scalar pair evaluations must agree to machine precision
    pair = prop.propagate_pair(0, 1, t0, 30.0)
    assert pair.err_a == 0 and pair.err_b == 0
    np.testing.assert_allclose(pair.r_a, grid.r[0, 1], atol=1e-12)
    np.testing.assert_allclose(pair.v_a, grid.v[0, 1], atol=1e-12)
    np.testing.assert_allclose(pair.r_b, grid.r[1, 1], atol=1e-12)
    np.testing.assert_allclose(pair.v_b, grid.v[1, 1], atol=1e-12)


def test_sgp4_multiday_split_jd_continuity() -> None:
    prop = SGP4Propagator.from_omm_records([_sample_omm()])
    t0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    seven_days_s = 7.0 * 86400.0

    grid_offset = prop.propagate_grid(t0, np.array([seven_days_s], dtype=np.float64))
    grid_direct = prop.propagate_grid(t0 + timedelta(days=7), np.array([0.0], dtype=np.float64))

    np.testing.assert_allclose(grid_offset.r[0, 0], grid_direct.r[0, 0], atol=1e-9)
    np.testing.assert_allclose(grid_offset.v[0, 0], grid_direct.v[0, 0], atol=1e-12)


def test_sgp4_from_tle_pairs_and_error_code_masking() -> None:
    iss_tle = (
        "1 25544U 98067A   26344.50000000  .00010000  00000-0  18000-3 0  9991",
        "2 25544  51.6400 120.0000 0005000  45.0000  10.0000 15.50000000000001",
    )
    # High mean motion + high positive BSTAR to force orbital decay far in the future
    decaying_omm = _sample_omm(
        OBJECT_NAME="DECAY-TEST",
        NORAD_CAT_ID=99999,
        MEAN_MOTION=16.5,
        BSTAR=0.5,
    )
    prop_tle = SGP4Propagator.from_tle_pairs([iss_tle])
    t0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    grid_tle = prop_tle.propagate_grid(t0, np.array([0.0], dtype=np.float64))
    assert grid_tle.errors[0, 0] == 0
    assert np.all(np.isfinite(grid_tle.r[0, 0]))

    prop_decay = SGP4Propagator.from_omm_records([_sample_omm(), decaying_omm])
    # Propagate 30 days ahead where decaying_omm has decayed (err != 0)
    far_offset_s = 30.0 * 86400.0
    grid_far = prop_decay.propagate_grid(t0, np.array([far_offset_s], dtype=np.float64))
    assert grid_far.errors[0, 0] == 0
    assert grid_far.errors[1, 0] != 0
    assert np.all(np.isnan(grid_far.r[1, 0]))
    assert np.all(np.isnan(grid_far.v[1, 0]))

    pair_far = prop_decay.propagate_pair(0, 1, t0, far_offset_s)
    assert pair_far.err_a == 0
    assert pair_far.err_b != 0
    assert np.all(np.isnan(pair_far.r_b))
    assert np.all(np.isnan(pair_far.v_b))


def test_sgp4_empty_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError, match="at least one"):
        SGP4Propagator([])
    with pytest.raises(ValueError, match="at least one"):
        SGP4Propagator.from_omm_records([])
    with pytest.raises(ValueError, match="at least one"):
        SGP4Propagator.from_tle_pairs([])
