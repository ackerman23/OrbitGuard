"""Hypothesis property-based invariant tests for OrbitGuard screening (OG-13).

Verifies mathematical invariants over randomized orbital geometries:
1. Pair symmetry: screen_pair(A, B) == screen_pair(B, A) in TCA, miss distance,
   and relative speed, with negated TEME relative position/velocity vectors.
2. Coarse-step invariance: dt = 15 s, 30 s, and 60 s recover the exact same
   encounter set on crossing LEO orbits.
3. Multi-encounter recovery: multi-orbit windows recover every distinct polar
   crossing without collapsing separate encounters or creating duplicates.
"""

from __future__ import annotations

import itertools
from datetime import UTC, datetime, timedelta

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.analytical import AnalyticalPropagator, CircularOrbit

from orbitguard.models import ScreeningConfig
from orbitguard.screening import screen_catalog, screen_pair

T0 = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
R_EARTH_WGS72 = 6378.135


def _build_polar_crossing_pair(
    altitude_km: float,
    raan_a_deg: float,
    delta_raan_deg: float,
    radial_miss_km: float,
    t_star_s: float,
) -> tuple[CircularOrbit, CircularOrbit]:
    """Build two polar circular orbits crossing over the North Pole at t_star_s."""
    r_a = R_EARTH_WGS72 + altitude_km
    r_b = r_a + radial_miss_km
    raan_a = float(np.deg2rad(raan_a_deg))
    raan_b = float(np.deg2rad((raan_a_deg + delta_raan_deg) % 360.0))

    w_a = CircularOrbit(r_a, np.pi / 2.0, raan_a, 0.0).angular_rate_rad_s
    w_b = CircularOrbit(r_b, np.pi / 2.0, raan_b, 0.0).angular_rate_rad_s

    orb_a = CircularOrbit(r_a, np.pi / 2.0, raan_a, np.pi / 2.0 - w_a * t_star_s)
    orb_b = CircularOrbit(r_b, np.pi / 2.0, raan_b, np.pi / 2.0 - w_b * t_star_s)
    return orb_a, orb_b


@settings(max_examples=25, deadline=None, derandomize=True)
@given(
    altitude_km=st.floats(min_value=400.0, max_value=1000.0),
    raan_a_deg=st.floats(min_value=0.0, max_value=359.0),
    delta_raan_deg=st.floats(min_value=30.0, max_value=180.0),
    radial_miss_km=st.floats(min_value=0.0, max_value=3.5),
    t_star_s=st.floats(min_value=15.0, max_value=225.0),
)
def test_hypothesis_pair_symmetry(
    altitude_km: float,
    raan_a_deg: float,
    delta_raan_deg: float,
    radial_miss_km: float,
    t_star_s: float,
) -> None:
    """Swapping (A, B) -> (B, A) yields identical TCA/miss/v_rel and negated TEME vectors."""
    orb_a, orb_b = _build_polar_crossing_pair(
        altitude_km=altitude_km,
        raan_a_deg=raan_a_deg,
        delta_raan_deg=delta_raan_deg,
        radial_miss_km=radial_miss_km,
        t_star_s=t_star_s,
    )
    prop = AnalyticalPropagator([orb_a, orb_b])
    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(seconds=240),
        coarse_step_s=30.0,
        threshold_km=5.0,
    )

    hits_ab = screen_pair(prop, 0, 1, cfg)
    hits_ba = screen_pair(prop, 1, 0, cfg)

    assert len(hits_ab) == len(hits_ba) >= 1
    for e_ab, e_ba in zip(hits_ab, hits_ba, strict=True):
        assert abs(e_ab.tca_offset_s - e_ba.tca_offset_s) <= 1e-5
        assert abs(e_ab.miss_distance_km - e_ba.miss_distance_km) <= 1e-8
        assert abs(e_ab.relative_speed_kms - e_ba.relative_speed_kms) <= 1e-8

        rel_pos_ab = np.asarray(e_ab.rel_pos_teme_km, dtype=np.float64)
        rel_pos_ba = np.asarray(e_ba.rel_pos_teme_km, dtype=np.float64)
        rel_vel_ab = np.asarray(e_ab.rel_vel_teme_kms, dtype=np.float64)
        rel_vel_ba = np.asarray(e_ba.rel_vel_teme_kms, dtype=np.float64)

        assert np.allclose(rel_pos_ab, -rel_pos_ba, atol=1e-6)
        assert np.allclose(rel_vel_ab, -rel_vel_ba, atol=1e-6)


@settings(max_examples=25, deadline=None, derandomize=True)
@given(
    altitude_km=st.floats(min_value=400.0, max_value=1000.0),
    raan_a_deg=st.floats(min_value=0.0, max_value=359.0),
    delta_raan_deg=st.floats(min_value=30.0, max_value=180.0),
    radial_miss_km=st.floats(min_value=0.0, max_value=3.5),
    t_star_s=st.floats(min_value=30.0, max_value=330.0),
)
def test_hypothesis_coarse_step_invariance(
    altitude_km: float,
    raan_a_deg: float,
    delta_raan_deg: float,
    radial_miss_km: float,
    t_star_s: float,
) -> None:
    """Screening at dt = 15 s, 30 s, and 60 s must recover the identical encounter set."""
    orb_a, orb_b = _build_polar_crossing_pair(
        altitude_km=altitude_km,
        raan_a_deg=raan_a_deg,
        delta_raan_deg=delta_raan_deg,
        radial_miss_km=radial_miss_km,
        t_star_s=t_star_s,
    )
    prop = AnalyticalPropagator([orb_a, orb_b])

    hits_by_dt = {}
    for dt_s in (15.0, 30.0, 60.0):
        cfg = ScreeningConfig(
            t_start=T0,
            t_end=T0 + timedelta(seconds=360),
            coarse_step_s=dt_s,
            threshold_km=5.0,
        )
        hits_by_dt[dt_s] = screen_catalog(prop, cfg).encounters

    base = hits_by_dt[15.0]
    assert len(base) >= 1
    for dt_s in (30.0, 60.0):
        other = hits_by_dt[dt_s]
        assert len(other) == len(base)
        for e_base, e_other in zip(base, other, strict=True):
            assert abs(e_base.tca_offset_s - e_other.tca_offset_s) <= 1e-3
            # At an exact 0 km cusp, d(t) = v_rel * |dt| so brentq xtol=1e-4 s allows
            # up to v_rel * 1e-4 km (~1.5 m); for smooth misses (d* > 0) d'(t*)=0 gives <1e-4 km.
            miss_tol = 1e-4 if radial_miss_km > 0.0 else max(1e-4, e_base.relative_speed_kms * 1e-4)
            assert abs(e_base.miss_distance_km - e_other.miss_distance_km) <= miss_tol


@settings(max_examples=20, deadline=None, derandomize=True)
@given(
    altitude_km=st.floats(min_value=450.0, max_value=850.0),
    delta_raan_deg=st.floats(min_value=45.0, max_value=180.0),
    first_pass_s=st.floats(min_value=60.0, max_value=300.0),
    num_half_orbits=st.integers(min_value=3, max_value=5),
)
def test_hypothesis_multi_encounter_recovery(
    altitude_km: float,
    delta_raan_deg: float,
    first_pass_s: float,
    num_half_orbits: int,
) -> None:
    """Multi-orbit windows recover every distinct North/South pole crossing without duplicates."""
    r = R_EARTH_WGS72 + altitude_km
    raan_b = float(np.deg2rad(delta_raan_deg))
    w = CircularOrbit(r, np.pi / 2.0, 0.0, 0.0).angular_rate_rad_s
    half_period_s = float(np.pi / w)

    # Identical radii so both satellites cross at North and South poles every half-orbit
    orb_a = CircularOrbit(r, np.pi / 2.0, 0.0, np.pi / 2.0 - w * first_pass_s)
    orb_b = CircularOrbit(r, np.pi / 2.0, raan_b, np.pi / 2.0 - w * first_pass_s)
    prop = AnalyticalPropagator([orb_a, orb_b])

    # End window cleanly between the (num_half_orbits)-th and (num_half_orbits + 1)-th crossing
    window_s = first_pass_s + (num_half_orbits - 0.5) * half_period_s
    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(seconds=window_s),
        coarse_step_s=60.0,
        threshold_km=5.0,
    )

    pair_hits = sorted(screen_pair(prop, 0, 1, cfg), key=lambda e: e.tca_offset_s)
    cat_hits = sorted(screen_catalog(prop, cfg).encounters, key=lambda e: e.tca_offset_s)

    assert len(pair_hits) == num_half_orbits
    assert len(cat_hits) == num_half_orbits

    expected_tcas = [first_pass_s + k * half_period_s for k in range(num_half_orbits)]
    for p_hit, c_hit, exp_tca in zip(pair_hits, cat_hits, expected_tcas, strict=True):
        assert abs(p_hit.tca_offset_s - exp_tca) <= 1e-2
        assert p_hit.miss_distance_km <= 1e-4
        assert abs(p_hit.tca_offset_s - c_hit.tca_offset_s) <= 1e-6
        assert abs(p_hit.miss_distance_km - c_hit.miss_distance_km) <= 1e-9

    # Verify strict separation (no duplicate TCAs collapsed or left behind)
    for prev, curr in itertools.pairwise(pair_hits):
        assert curr.tca_offset_s - prev.tca_offset_s > 600.0
