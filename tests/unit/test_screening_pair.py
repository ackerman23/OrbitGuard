"""Unit tests for RIC decomposition, TCA refinement, and single-pair screening (OG-05)."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from tests.analytical import AnalyticalPropagator, CircularOrbit, LinearOrbit

from orbitguard.models import ScreeningConfig
from orbitguard.propagator import FloatArray, GridState, PairState, Propagator
from orbitguard.screening import compute_ric, refine_interval, screen_pair


def test_compute_ric_axes_and_norm_preservation() -> None:
    r_a = np.array([6878.135, 0.0, 0.0], dtype=np.float64)
    v_a = np.array([0.0, 7.61, 0.0], dtype=np.float64)

    assert compute_ric(r_a, v_a, np.array([2.5, 0.0, 0.0])) == pytest.approx((2.5, 0.0, 0.0))
    assert compute_ric(r_a, v_a, np.array([0.0, -1.2, 0.0])) == pytest.approx((0.0, -1.2, 0.0))
    assert compute_ric(r_a, v_a, np.array([0.0, 0.0, 0.8])) == pytest.approx((0.0, 0.0, 0.8))

    r_rel = np.array([0.912, -1.420, 0.735], dtype=np.float64)
    ric = compute_ric(r_a, v_a, r_rel)
    assert np.linalg.norm(ric) == pytest.approx(float(np.linalg.norm(r_rel)), rel=1e-12)

    with pytest.raises(ValueError, match="zero magnitude"):
        compute_ric(np.zeros(3), v_a, r_rel)
    with pytest.raises(ValueError, match="angular momentum"):
        compute_ric(r_a, np.array([1.0, 0.0, 0.0]), r_rel)


def test_refine_interval_brentq_exact_zero_collision_cusp() -> None:
    # Linear satellites colliding at t* = 15.0 s with d = 0.0 km (tests cusp-free brentq).
    t0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    r_meet = np.array([6878.135, 0.0, 0.0], dtype=np.float64)
    v_a = np.array([0.0, 7.5, 0.0], dtype=np.float64)
    v_b = np.array([0.0, -7.5, 0.0], dtype=np.float64)
    t_star = 15.0
    prop = AnalyticalPropagator(
        [
            LinearOrbit(r0_km=r_meet - v_a * t_star, v0_kms=v_a),
            LinearOrbit(r0_km=r_meet - v_b * t_star, v0_kms=v_b),
        ]
    )
    assert isinstance(prop, Propagator)

    enc = refine_interval(prop, 0, 1, t0, 0.0, 30.0)
    assert enc is not None
    assert enc.tca_offset_s == pytest.approx(15.0, abs=1e-4)
    assert enc.miss_distance_km == pytest.approx(0.0, abs=1e-6)
    assert enc.relative_speed_kms == pytest.approx(15.0, abs=1e-9)


def test_refine_interval_fallback_and_error_handling() -> None:
    t0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    r_a0 = np.array([6878.135, 0.0, 0.0], dtype=np.float64)
    v_a = np.array([0.0, 7.5, 0.0], dtype=np.float64)
    # Monotonically receding pair has no interior local minimum -> refine_interval returns None
    # (window-start boundary is handled explicitly by screen_pair).
    prop = AnalyticalPropagator(
        [
            LinearOrbit(r0_km=r_a0, v0_kms=v_a),
            LinearOrbit(
                r0_km=r_a0 + np.array([1.0, 1.0, 0.0]), v0_kms=v_a + np.array([0.0, 1.0, 0.0])
            ),
        ]
    )
    assert refine_interval(prop, 0, 1, t0, 0.0, 30.0) is None
    cfg = ScreeningConfig(t_start=t0, t_end=t0 + timedelta(seconds=30), coarse_step_s=30.0)
    boundary_hits = screen_pair(prop, 0, 1, cfg)
    assert len(boundary_hits) == 1
    assert boundary_hits[0].tca_offset_s == pytest.approx(0.0, abs=1e-4)
    assert boundary_hits[0].miss_distance_km == pytest.approx(np.sqrt(2.0), abs=1e-6)

    class ErrorPropagator:
        @property
        def num_objects(self) -> int:
            return 2

        def propagate_grid(self, t0: datetime, offsets_s: FloatArray) -> GridState:
            n = len(offsets_s)
            return GridState(
                np.zeros((2, n, 3)), np.zeros((2, n, 3)), np.ones((2, n), dtype=np.int32)
            )

        def propagate_pair(
            self, idx_a: int, idx_b: int, t0: datetime, offset_s: float
        ) -> PairState:
            z = np.zeros(3, dtype=np.float64)
            return PairState(z, z, z, z, err_a=6, err_b=0)

    assert refine_interval(ErrorPropagator(), 0, 1, t0, 0.0, 30.0) is None


def test_refine_interval_stationary_left_maximum_uses_interior_root() -> None:
    t0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    ra = 6878.135
    rb = ra + 500.0
    prop = AnalyticalPropagator(
        [
            CircularOrbit(radius_km=rb, inclination_rad=np.pi / 2, raan_rad=0.0, u0_rad=-np.pi),
            CircularOrbit(radius_km=ra, inclination_rad=np.pi / 2, raan_rad=np.pi, u0_rad=-np.pi),
        ]
    )

    cfg = ScreeningConfig(
        t_start=t0,
        t_end=t0 + timedelta(seconds=2000),
        coarse_step_s=30.0,
        threshold_km=1500.0,
    )
    hits = screen_pair(prop, 0, 1, cfg)

    assert len(hits) == 1
    assert hits[0].tca_offset_s == pytest.approx(1493.869158, abs=0.01)
    assert hits[0].miss_distance_km == pytest.approx(500.0, abs=1e-4)


def test_refine_interval_stationary_right_endpoint_minimum() -> None:
    t0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)

    class RightMinimumPropagator:
        @property
        def num_objects(self) -> int:
            return 2

        def propagate_grid(self, t0: datetime, offsets_s: FloatArray) -> GridState:
            n = len(offsets_s)
            r = np.zeros((2, n, 3), dtype=np.float64)
            v = np.zeros((2, n, 3), dtype=np.float64)
            r[0, :, 0] = 6878.135
            r[1, :, 1] = offsets_s - 60.0
            r[1, :, 0] = 6879.135
            v[1, :, 1] = 1.0
            return GridState(r=r, v=v, errors=np.zeros((2, n), dtype=np.int32))

        def propagate_pair(
            self, idx_a: int, idx_b: int, t0: datetime, offset_s: float
        ) -> PairState:
            r_a = np.array([6878.135, 0.0, 0.0], dtype=np.float64)
            v_a = np.array([0.0, -8.5, 0.0], dtype=np.float64)
            r_b = np.array([6879.135, float(offset_s) - 60.0, 0.0], dtype=np.float64)
            v_b = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            return PairState(r_a, v_a, r_b, v_b, err_a=0, err_b=0)

    enc = refine_interval(RightMinimumPropagator(), 0, 1, t0, 0.0, 60.0)
    assert enc is not None
    assert enc.tca_offset_s == pytest.approx(60.0, abs=1e-4)
    assert enc.miss_distance_km == pytest.approx(1.0, abs=1e-6)


def test_screen_pair_circular_leo_crossing_and_boundary_dedup() -> None:
    # Two 500 km circular polar orbits (i=90 deg, RAAN=0 vs 180 deg) crossing near north pole
    # with radial offset = 1.5 km, landing strictly on a coarse grid boundary t* = 30.0 s.
    t0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    r_a = 6878.135
    r_b = r_a + 1.5
    orb_a = CircularOrbit(radius_km=r_a, inclination_rad=np.pi / 2, raan_rad=0.0, u0_rad=0.0)
    orb_b = CircularOrbit(radius_km=r_b, inclination_rad=np.pi / 2, raan_rad=np.pi, u0_rad=0.0)

    # Set initial phases so both reach u = pi/2 (north pole) at exactly t* = 30.0 s.
    t_star = 30.0
    orb_a = CircularOrbit(
        radius_km=r_a,
        inclination_rad=np.pi / 2,
        raan_rad=0.0,
        u0_rad=np.pi / 2 - orb_a.angular_rate_rad_s * t_star,
    )
    orb_b = CircularOrbit(
        radius_km=r_b,
        inclination_rad=np.pi / 2,
        raan_rad=np.pi,
        u0_rad=np.pi / 2 - orb_b.angular_rate_rad_s * t_star,
    )

    prop = AnalyticalPropagator([orb_a, orb_b])
    cfg = ScreeningConfig(t_start=t0, t_end=t0 + timedelta(seconds=120), coarse_step_s=30.0)
    hits = screen_pair(prop, 0, 1, cfg)

    # Must deduplicate the grid-boundary hit at t=30 s into exactly 1 encounter.
    assert len(hits) == 1
    hit = hits[0]
    assert hit.tca_offset_s == pytest.approx(t_star, abs=1e-2)
    assert hit.miss_distance_km == pytest.approx(1.5, abs=1e-4)
    assert hit.relative_speed_kms == pytest.approx(orb_a.speed_kms + orb_b.speed_kms, rel=1e-4)
    # Separation at north pole is purely radial (+1.5 km in R).
    assert hit.rel_pos_ric_km[0] == pytest.approx(1.5, abs=1e-4)
    assert abs(hit.rel_pos_ric_km[1]) < 1e-3
    assert abs(hit.rel_pos_ric_km[2]) < 1e-3
