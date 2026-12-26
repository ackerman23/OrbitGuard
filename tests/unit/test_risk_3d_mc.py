"""Validation and unit tests for OG-49: 3D Pc/Nc (Hall/Coppola), Importance MC & Realism."""

from __future__ import annotations

import numpy as np

from orbitguard.risk import (
    assess_covariance_realism,
    assess_rectilinear_validity,
    calibrate_covariance_scale,
    compute_pc_2d,
    compute_pc_3d_hall,
    compute_pc_monte_carlo,
)


def test_rectilinear_validity_flags_low_vrel_and_geo_drift() -> None:
    cov_leo = np.diag([0.04, 0.04, 0.04])
    res_fast = compute_pc_2d((0.05, 0.0, 0.0), (0.0, 10.0, 0.0), cov_leo, hbr_km=0.02)
    assert res_fast.rectilinear_warning is None

    # Low relative velocity (50 m/s = 0.05 km/s): must emit 2D_RECTILINEAR_INVALID
    res_slow = compute_pc_2d((0.05, 0.0, 0.0), (0.0, 0.05, 0.0), cov_leo, hbr_km=0.02)
    assert res_slow.rectilinear_warning == "2D_RECTILINEAR_INVALID"

    # High velocity uncertainty ratio (sigma_v / v_rel > 5%)
    cov6_vel = np.diag([0.04, 0.04, 0.04, 0.01, 0.01, 0.01])
    val = assess_rectilinear_validity((0.05, 0.0, 0.0), (0.0, 0.5, 0.0), cov6_vel, hbr_km=0.02)
    assert not val.is_valid
    assert "2D_RECTILINEAR_INVALID" in val.warnings


def test_pc_3d_hall_matches_2d_foster_in_high_vrel_short_term_limit() -> None:
    r0 = (0.05, 0.0, 0.0)
    v0 = (0.0, 0.0, 10.0)
    cov3 = np.diag([0.04, 0.01, 0.04])
    cov6 = np.zeros((6, 6))
    cov6[:3, :3] = cov3
    hbr = 0.02

    pc2 = compute_pc_2d(r0, v0, cov3, hbr_km=hbr, method="foster").pc
    res3 = compute_pc_3d_hall(r0, v0, cov6, hbr_km=hbr, n_time_nodes=64)
    assert res3.rectilinear_valid is True
    assert abs(res3.pc_3d - pc2) / pc2 < 0.02


def test_pc_3d_hall_matches_3d_mc_on_low_vrel_and_geo_curvilinear() -> None:
    # Low v_rel (50 m/s) with significant velocity uncertainty (where 2D rectilinear is invalid)
    r0 = (0.05, 0.02, 0.0)
    v0 = (0.0, 0.05, 0.0)
    cov6 = np.diag([0.04, 0.04, 0.04, 1e-4, 1e-4, 1e-4])
    hbr = 0.03

    res3 = compute_pc_3d_hall(r0, v0, cov6, hbr_km=hbr, window_half_s=30.0, n_time_nodes=64)
    assert not res3.rectilinear_valid
    assert "2D_RECTILINEAR_INVALID" in res3.warnings

    mc = compute_pc_monte_carlo(
        r0,
        v0,
        cov6,
        hbr_km=hbr,
        num_samples=80_000,
        method="importance",
        window_half_s=30.0,
        seed=123,
    )
    tol = max(0.02 * mc.pc, 2.5 * mc.std_error)
    assert abs(res3.pc_3d - mc.pc) <= tol, f"Pc3D={res3.pc_3d}, MC={mc.pc} +/- {mc.std_error}"

    # GEO curvilinear CW drift (n_geo ~ 7.292e-5 rad/s, v_rel = 20 m/s)
    n_geo = 7.292115e-5
    r_geo = (0.1, 0.0, 0.0)
    v_geo = (0.0, 0.02, 0.0)
    cov6_geo = np.diag([0.25, 0.25, 0.25, 1e-6, 1e-6, 1e-6])
    res_geo = compute_pc_3d_hall(
        r_geo, v_geo, cov6_geo, hbr_km=0.05, window_half_s=600.0, mean_motion_rad_s=n_geo
    )
    mc_geo = compute_pc_monte_carlo(
        r_geo,
        v_geo,
        cov6_geo,
        hbr_km=0.05,
        num_samples=40_000,
        method="importance",
        window_half_s=600.0,
        mean_motion_rad_s=n_geo,
        seed=7,
    )
    tol_geo = max(0.05 * mc_geo.pc, 3.0 * mc_geo.std_error)
    assert abs(res_geo.pc_3d - mc_geo.pc) <= tol_geo


def test_importance_sampled_mc_resolves_deep_tail_cara_07() -> None:
    # cara_07_low_prob_deep_tail: Pc ~ 2.607e-10 (crude MC would get 0 hits!)
    r0 = (1.5, 0.1, 0.0)
    v0 = (0.0, 0.0, 10.0)
    cov3 = np.diag([0.35**2, 0.025**2, 0.1**2])
    hbr = 0.01

    exact_pc = compute_pc_2d(r0, v0, cov3, hbr_km=hbr, method="foster").pc
    mc1 = compute_pc_monte_carlo(r0, v0, cov3, hbr_km=hbr, num_samples=60_000, seed=2026)
    mc2 = compute_pc_monte_carlo(r0, v0, cov3, hbr_km=hbr, num_samples=60_000, seed=2026)

    # Reproducible with same seed
    assert mc1.pc == mc2.pc
    assert mc1.hits > 100
    assert abs(mc1.pc - exact_pc) <= 3.0 * mc1.std_error


def test_covariance_realism_suite_and_scale_calibration() -> None:
    rng = np.random.default_rng(42)
    cov_true = np.diag([1.0, 4.0, 0.25])
    sqrt_c = np.sqrt(np.diag(cov_true))
    residuals = rng.standard_normal((400, 3)) * sqrt_c[None, :]

    # Realistic covariance passes KS and CvM
    good = assess_covariance_realism(residuals, cov_true)
    assert good.is_realistic is True
    assert 0.85 <= good.scale_factor_recommended <= 1.15

    # 2x underestimated covariance (P_pred = P_true / 4) fails realism and recommends k ~ 2.0
    cov_under = cov_true / 4.0
    bad = assess_covariance_realism(residuals, cov_under)
    assert bad.is_realistic is False
    k_cal = calibrate_covariance_scale(residuals, cov_under)
    assert 1.85 <= k_cal <= 2.15
