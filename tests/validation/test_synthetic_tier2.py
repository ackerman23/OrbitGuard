"""Tier-2 synthetic close-approach validation suite (OG-06 / NFR-02).

Verifies ORBITGUARD's screening engine against closed-form analytical ground truth:
- |dTCA| <= 0.01 s
- |dMiss| <= 1e-4 km (0.1 m)
- |dVrel| <= 1e-6 km/s
- 0% false negatives (d* <= 0.99 * D_thresh at v_rel <= 15.5 km/s, dt = 60 s)
- 0% false positives (d* >= 1.01 * D_thresh and non-intersecting shells)
- RIC norm preservation and axis alignment
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from tests.analytical import AnalyticalPropagator, CircularOrbit, LinearOrbit

from orbitguard.models import ScreeningConfig
from orbitguard.screening import screen_pair

T0 = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
R_LEO_500 = 6378.135 + 500.0
R_MEO_GPS = 6378.135 + 20200.0

TCA_TOL_S = 1e-2
MISS_TOL_KM = 1e-4
VREL_TOL_KMS = 1e-6


def _head_on_polar_pair(
    miss_km: float,
    t_star_s: float,
    r_primary: float = R_LEO_500,
) -> tuple[AnalyticalPropagator, float]:
    """Build two opposing polar circular LEO orbits passing at North Pole at t_star_s."""
    r_secondary = r_primary + miss_km
    w_a = CircularOrbit(r_primary, np.pi / 2, 0.0, 0.0).angular_rate_rad_s
    w_b = CircularOrbit(r_secondary, np.pi / 2, np.pi, 0.0).angular_rate_rad_s
    orb_a = CircularOrbit(r_primary, np.pi / 2, 0.0, np.pi / 2 - w_a * t_star_s)
    orb_b = CircularOrbit(r_secondary, np.pi / 2, np.pi, np.pi / 2 - w_b * t_star_s)
    v_rel_true = orb_a.speed_kms + orb_b.speed_kms
    return AnalyticalPropagator([orb_a, orb_b]), v_rel_true


@pytest.mark.parametrize("miss_km", [0.0, 0.5, 4.95])
def test_tier2_head_on_midstep_60s_zero_false_negatives(miss_km: float) -> None:
    """15.2 km/s head-on LEO pass strictly halfway between 60 s steps (t* = 90.0 s)."""
    t_star = 90.0
    prop, v_rel_true = _head_on_polar_pair(miss_km=miss_km, t_star_s=t_star)
    assert 15.0 < v_rel_true <= 15.5

    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(seconds=180),
        coarse_step_s=60.0,
        threshold_km=5.0,
    )
    hits = screen_pair(prop, 0, 1, cfg)

    assert len(hits) == 1
    hit = hits[0]
    assert abs(hit.tca_offset_s - t_star) <= TCA_TOL_S
    assert abs(hit.miss_distance_km - miss_km) <= MISS_TOL_KM
    assert abs(hit.relative_speed_kms - v_rel_true) <= VREL_TOL_KMS
    # Purely radial offset at the North Pole; norm matches TEME identically.
    assert np.linalg.norm(hit.rel_pos_ric_km) == pytest.approx(hit.miss_distance_km, abs=1e-12)
    assert hit.rel_pos_ric_km[0] == pytest.approx(miss_km, abs=MISS_TOL_KM)


def test_tier2_head_on_just_outside_threshold_zero_false_positives() -> None:
    """Pass at 1.01 * D_thresh (5.05 km) must yield 0 false positives."""
    prop, _ = _head_on_polar_pair(miss_km=5.05, t_star_s=90.0)
    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(seconds=180),
        coarse_step_s=60.0,
        threshold_km=5.0,
    )
    assert screen_pair(prop, 0, 1, cfg) == []


def test_tier2_window_boundary_tca_start_and_end() -> None:
    """Recover exact closest approaches occurring right at t_start and t_end."""
    r_meet = np.array([R_LEO_500, 0.0, 0.0], dtype=np.float64)
    v_a = np.array([0.0, 7.6, 0.0], dtype=np.float64)
    v_b = np.array([0.0, -7.6, 0.0], dtype=np.float64)
    miss_vec = np.array([2.0, 0.0, 0.0], dtype=np.float64)

    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(seconds=120),
        coarse_step_s=30.0,
        threshold_km=5.0,
    )

    # Boundary at t_start = 0.0 s (receding throughout window)
    prop_start = AnalyticalPropagator(
        [
            LinearOrbit(r0_km=r_meet, v0_kms=v_a),
            LinearOrbit(r0_km=r_meet + miss_vec, v0_kms=v_b),
        ]
    )
    hits_start = screen_pair(prop_start, 0, 1, cfg)
    assert len(hits_start) == 1
    assert abs(hits_start[0].tca_offset_s - 0.0) <= TCA_TOL_S
    assert abs(hits_start[0].miss_distance_km - 2.0) <= MISS_TOL_KM

    # Boundary at t_end = 120.0 s (approaching throughout window)
    t_end_s = 120.0
    prop_end = AnalyticalPropagator(
        [
            LinearOrbit(r0_km=r_meet - v_a * t_end_s, v0_kms=v_a),
            LinearOrbit(r0_km=r_meet + miss_vec - v_b * t_end_s, v0_kms=v_b),
        ]
    )
    hits_end = screen_pair(prop_end, 0, 1, cfg)
    assert len(hits_end) == 1
    assert abs(hits_end[0].tca_offset_s - t_end_s) <= TCA_TOL_S
    assert abs(hits_end[0].miss_distance_km - 2.0) <= MISS_TOL_KM


def test_tier2_slow_formation_drift_single_clean_tca() -> None:
    """Slow relative drift (0.02 km/s) spends >400 s inside 5 km sphere; must emit 1 clean TCA."""
    t_star = 250.0
    r_meet = np.array([R_LEO_500, 0.0, 0.0], dtype=np.float64)
    v_a = np.array([0.0, 7.60, 0.0], dtype=np.float64)
    v_b = np.array([0.0, 7.62, 0.0], dtype=np.float64)  # v_rel = 0.02 km/s along-track
    cross_offset = np.array([0.0, 0.0, 1.25], dtype=np.float64)  # purely cross-track (C)

    prop = AnalyticalPropagator(
        [
            LinearOrbit(r0_km=r_meet - v_a * t_star, v0_kms=v_a),
            LinearOrbit(r0_km=r_meet + cross_offset - v_b * t_star, v0_kms=v_b),
        ]
    )
    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(seconds=500),
        coarse_step_s=30.0,
        threshold_km=5.0,
    )
    hits = screen_pair(prop, 0, 1, cfg)

    assert len(hits) == 1
    hit = hits[0]
    assert abs(hit.tca_offset_s - t_star) <= TCA_TOL_S
    assert abs(hit.miss_distance_km - 1.25) <= MISS_TOL_KM
    assert abs(hit.relative_speed_kms - 0.02) <= VREL_TOL_KMS
    # Purely cross-track separation at TCA: (R=0, I=0, C=+1.25)
    assert hit.rel_pos_ric_km[0] == pytest.approx(0.0, abs=MISS_TOL_KM)
    assert hit.rel_pos_ric_km[1] == pytest.approx(0.0, abs=MISS_TOL_KM)
    assert hit.rel_pos_ric_km[2] == pytest.approx(1.25, abs=MISS_TOL_KM)


def test_tier2_multiple_encounters_recovered_over_full_orbit() -> None:
    """Opposing polar orbits cross at BOTH North Pole and South Pole within one ~95 min orbit."""
    # Identical radius (exact 0.0 km crossings) so both poles occur at exact half-period intervals.
    t_north = 100.0
    orb_a0 = CircularOrbit(R_LEO_500, np.pi / 2, 0.0, 0.0)
    half_period_s = float(np.pi / orb_a0.angular_rate_rad_s)
    t_south = t_north + half_period_s

    prop, v_rel_true = _head_on_polar_pair(miss_km=0.0, t_star_s=t_north)
    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(seconds=t_south + 300.0),
        coarse_step_s=30.0,
        threshold_km=5.0,
    )
    hits = screen_pair(prop, 0, 1, cfg)

    assert len(hits) == 2
    tcas = sorted(h.tca_offset_s for h in hits)
    assert abs(tcas[0] - t_north) <= TCA_TOL_S
    assert abs(tcas[1] - t_south) <= TCA_TOL_S
    for h in hits:
        assert abs(h.miss_distance_km - 0.0) <= MISS_TOL_KM
        assert abs(h.relative_speed_kms - v_rel_true) <= VREL_TOL_KMS


def test_tier2_non_intersecting_shells_zero_false_positives() -> None:
    """500 km LEO vs. 20,200 km MEO must produce 0 candidates over 2 hours."""
    prop = AnalyticalPropagator(
        [
            CircularOrbit(R_LEO_500, np.radians(51.6), 0.0, 0.0),
            CircularOrbit(R_MEO_GPS, np.radians(55.0), 0.0, 0.0),
        ]
    )
    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(hours=2),
        coarse_step_s=60.0,
        threshold_km=5.0,
    )
    assert screen_pair(prop, 0, 1, cfg) == []
