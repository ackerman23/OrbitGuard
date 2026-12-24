"""Offline unit tests for 2D B-plane collision probability (Pc) and Alfano Pc_max (OG-26)."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pytest

from orbitguard.risk import (
    PcMethod,
    combine_covariances_casali,
    compute_alfano_pc_max,
    compute_cw_maneuver_shift_ric_km,
    compute_pc_2d,
    compute_pc_2d_chan,
    compute_pc_2d_elrod,
    compute_pc_2d_hall,
    compute_pc_2d_principal,
    compute_pc_2d_serra,
    compute_pc_dilution_curve,
    ensure_psd_covariance,
    evaluate_maneuver_trade_study,
    project_to_bplane,
    resolve_missing_covariance,
    rotate_covariance_to_inertial,
)


def test_bplane_projection_orthonormality_and_miss_preservation() -> None:
    r_rel = np.array([0.0, 0.5, 0.0])  # orthogonal to v_rel (exact TCA)
    v_rel = np.array([10.0, 0.0, 0.0])
    cov = np.diag([0.25, 0.04, 0.01])

    bp = project_to_bplane(r_rel, v_rel, cov)
    basis = np.vstack((bp.basis_i, bp.basis_j, bp.basis_k))
    np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-12)
    assert math.hypot(*bp.miss_bplane_km) == pytest.approx(0.5, abs=1e-12)
    assert bp.sigma_major_km == pytest.approx(0.2, abs=1e-12)
    assert bp.sigma_minor_km == pytest.approx(0.1, abs=1e-12)
    assert bp.mahalanobis_distance == pytest.approx(0.5 / 0.2, abs=1e-12)


def test_centered_isotropic_pc_matches_exact_closed_form() -> None:
    # Exact analytical formula: Pc = 1 - exp(-R^2 / (2 * sigma^2))
    sigma = 0.25
    hbr = 0.05
    expected = 1.0 - math.exp(-0.5 * (hbr / sigma) ** 2)

    pc_principal = compute_pc_2d_principal(0.0, 0.0, sigma, sigma, hbr)
    assert pc_principal == pytest.approx(expected, rel=1e-12)

    # Full 3D B-plane API with zero miss distance
    res = compute_pc_2d(
        rel_pos_km=[0.0, 0.0, 0.0],
        rel_vel_kms=[0.0, 14.0, 0.0],
        combined_cov_km2=np.eye(3) * (sigma**2),
        hbr_km=hbr,
    )
    assert res.pc == pytest.approx(expected, rel=1e-12)


def test_pc_2d_matches_high_resolution_monte_carlo_for_rotated_anisotropic_cov() -> None:
    # Rotated anisotropic 3x3 covariance in TEME with non-zero miss distance
    rng = np.random.default_rng(42)
    v_rel = np.array([7.5, -10.0, 3.0])
    # Choose r_rel orthogonal to v_rel
    r_rel = np.array([0.08, 0.06, 0.0])
    r_rel = r_rel - (np.dot(r_rel, v_rel) / np.dot(v_rel, v_rel)) * v_rel

    # Build a well-conditioned rotated 3x3 covariance
    q_mat, _ = np.linalg.qr(np.array([[1.0, 2.0, -1.0], [0.5, -1.0, 3.0], [2.0, 0.0, 1.0]]))
    cov = q_mat @ np.diag([0.09, 0.01, 0.0025]) @ q_mat.T
    hbr = 0.04

    res = compute_pc_2d(r_rel, v_rel, cov, hbr_km=hbr)

    # Monte Carlo cross-check in B-plane (N = 400,000 samples -> std err ~ 0.0004)
    samples = rng.multivariate_normal(
        mean=np.array(res.bplane.miss_bplane_km),
        cov=res.bplane.cov_bplane_km2,
        size=400_000,
    )
    mc_pc = float(np.mean(np.sum(samples**2, axis=1) <= hbr**2))
    assert res.pc == pytest.approx(mc_pc, abs=2.5e-3)


def test_pc_2d_extreme_aspect_ratio_and_deep_tail_stability() -> None:
    # Extreme 200:1 aspect ratio (common in LEO along-track vs radial covariance)
    pc_aniso = compute_pc_2d_principal(
        x_m=1.0,
        y_m=0.01,
        sigma_x=2.0,
        sigma_y=0.01,
        hbr_km=0.02,
    )
    assert 0.0 < pc_aniso < 1.0

    # Deep tail (8-sigma miss) must remain finite, non-negative, and strictly > 0
    pc_tail = compute_pc_2d_principal(
        x_m=8.0,
        y_m=0.0,
        sigma_x=1.0,
        sigma_y=1.0,
        hbr_km=0.05,
    )
    assert 1e-18 < pc_tail < 1e-12

    # Wide HBR relative to sigma (peak well inside disk) -> Pc approaches 1.0
    pc_wide = compute_pc_2d_principal(
        x_m=0.2,
        y_m=-0.1,
        sigma_x=0.01,
        sigma_y=0.01,
        hbr_km=0.5,
    )
    assert pc_wide == pytest.approx(1.0, abs=1e-12)


def test_pc_2d_degenerate_zero_variance_limits() -> None:
    assert compute_pc_2d_principal(0.01, 0.01, 0.0, 0.0, 0.05) == 1.0
    assert compute_pc_2d_principal(0.10, 0.0, 0.0, 0.0, 0.05) == 0.0
    assert compute_pc_2d_principal(0.0, 0.10, 0.5, 0.0, 0.05) == 0.0
    assert compute_pc_2d_principal(0.0, 0.0, 0.05, 0.0, 0.05) == pytest.approx(
        math.erf(1.0 / math.sqrt(2.0)), rel=1e-12
    )


def test_alfano_pc_max_matches_analytical_bound_and_dominates_true_pc() -> None:
    miss_km = 1.0
    hbr_km = 0.01

    # Thin-HBR limit (R << d): Pc_max ≈ AR * R^2 / (e * d^2), sigma* ≈ d / sqrt(2)
    res_iso = compute_alfano_pc_max(miss_km, hbr_km, aspect_ratio=1.0)
    expected_iso = (hbr_km**2) / (math.e * miss_km**2)
    assert res_iso.pc_max == pytest.approx(expected_iso, rel=1e-3)
    assert res_iso.optimal_sigma_major_km == pytest.approx(miss_km / math.sqrt(2.0), rel=1e-3)

    # Higher aspect ratio (AR = 3.0) raises upper bound by ~3x in thin-HBR limit
    res_ar3 = compute_alfano_pc_max(miss_km, hbr_km, aspect_ratio=3.0)
    assert res_ar3.pc_max == pytest.approx(3.0 * expected_iso, rel=2e-3)

    # Upper bound property: for any isotropic sigma, true Pc <= Pc_max
    for sigma in (0.05, 0.2, 0.5, 0.707, 1.5, 5.0):
        pc = compute_pc_2d_principal(miss_km, 0.0, sigma, sigma, hbr_km)
        assert pc <= res_iso.pc_max + 1e-12

    # Inside HBR -> Pc_max = 1.0
    res_inside = compute_alfano_pc_max(0.005, 0.01)
    assert res_inside.pc_max == 1.0
    assert res_inside.optimal_sigma_major_km == 0.0


def test_risk_input_validation_errors() -> None:
    with pytest.raises(ValueError, match="non-zero"):
        project_to_bplane([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], np.eye(3))
    with pytest.raises(ValueError, match="symmetric"):
        asym_cov = [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        project_to_bplane([1.0, 0.0, 0.0], [0.0, 7.0, 0.0], asym_cov)
    with pytest.raises(ValueError, match="positive semi-definite"):
        project_to_bplane([1.0, 0.0, 0.0], [0.0, 7.0, 0.0], np.diag([1.0, -0.5, 1.0]))
    with pytest.raises(ValueError, match="hbr_km"):
        compute_pc_2d_principal(0.0, 0.0, 1.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="aspect_ratio"):
        compute_alfano_pc_max(1.0, 0.01, aspect_ratio=0.5)


def test_cw_maneuver_shift_and_trade_study() -> None:
    # Exact 1-orbit CW identity: theta = 2*pi -> dr_R = 0, dr_C = 0, dr_I = -(6*pi/n)*dv_I
    period_s = 5580.0
    n_rad_s = 2.0 * math.pi / period_s
    shift = compute_cw_maneuver_shift_ric_km((0.0, 0.5, 0.0), period_s, n_rad_s)
    expected_i_km = -(6.0 * math.pi / n_rad_s) * 0.0005
    assert shift[0] == pytest.approx(0.0, abs=1e-12)
    assert shift[1] == pytest.approx(expected_i_km, rel=1e-12)
    assert shift[2] == pytest.approx(0.0, abs=1e-12)

    cov = np.diag([0.04, 0.25, 0.09])
    base = evaluate_maneuver_trade_study(
        rel_pos_ric_km=(0.05, 0.05, 0.05),
        rel_vel_ric_kms=(0.0, -10.0, 10.0),
        delta_v_ric_ms=(0.0, 0.0, 0.0),
        lead_time_s=period_s,
        mean_motion_rad_s=n_rad_s,
        combined_cov_ric_km2=cov,
        hbr_km=0.02,
    )
    burned = evaluate_maneuver_trade_study(
        rel_pos_ric_km=(0.05, 0.05, 0.05),
        rel_vel_ric_kms=(0.0, -10.0, 10.0),
        delta_v_ric_ms=(0.0, 0.2, 0.0),
        lead_time_s=period_s,
        mean_motion_rad_s=n_rad_s,
        combined_cov_ric_km2=cov,
        hbr_km=0.02,
    )
    assert burned.status == "ACADEMIC_TRADE_STUDY_NON_OPERATIONAL"
    assert burned.new_miss_km > base.original_miss_km
    assert base.pc_after is not None and burned.pc_after is not None
    assert burned.pc_after < base.pc_after


def test_ensure_psd_covariance_repairs_roundoff_and_rejects_indefinite() -> None:
    # Slightly negative eigenvalue (-1e-9) and tiny asymmetry (1e-8) -> repaired cleanly
    noisy = np.array(
        [
            [1.0, 0.0, 0.0],
            [1e-8, 0.25, 0.0],
            [0.0, 0.0, -1e-9],
        ],
        dtype=np.float64,
    )
    res = ensure_psd_covariance(noisy, name="noisy_cov")
    assert res.was_repaired is True
    assert res.min_original_eigenvalue < 0.0
    np.testing.assert_allclose(res.matrix, res.matrix.T, atol=0.0)
    assert float(np.linalg.eigvalsh(res.matrix)[0]) >= 0.0

    # Genuinely indefinite matrix -> rejected loudly
    bad = np.diag([1.0, 0.5, -0.05])
    with pytest.raises(ValueError, match="genuinely indefinite"):
        ensure_psd_covariance(bad, name="bad_cov")


def test_rotate_covariance_to_inertial_all_frames() -> None:
    epoch = datetime(2026, 6, 15, 12, 0, 0, tzinfo=UTC)
    pos = np.array([7000.0, 0.0, 0.0])
    vel = np.array([0.0, 7.5, 0.0])
    cov_local = np.diag([0.04, 0.64, 0.16])  # distinct eigenvalues -> unique axes
    ref_eigs = np.sort(np.linalg.eigvalsh(cov_local))

    # RTN / UVW on equatorial +X position, +Y velocity: R=+X, T=+Y, N=+Z -> identity
    for frame in ("RTN", "RSW", "RIC", "UVW"):
        out = rotate_covariance_to_inertial(
            cov_local, frame, pos_inertial_km=pos, vel_inertial_kms=vel
        )
        np.testing.assert_allclose(out, cov_local, atol=1e-12)

    # TNW on +X pos, +Y vel: T=+Y, W=+Z, N=W x T = -X -> swaps X and Y variances
    out_tnw = rotate_covariance_to_inertial(
        cov_local, "TNW", pos_inertial_km=pos, vel_inertial_kms=vel
    )
    np.testing.assert_allclose(np.diag(out_tnw), [0.64, 0.04, 0.16], atol=1e-12)

    # EME2000 -> TEME and ITRF -> TEME preserve spectrum exactly
    for frame in ("EME2000", "J2000", "ITRF2014", "ECEF"):
        out = rotate_covariance_to_inertial(cov_local, frame, epoch_utc=epoch, target_frame="TEME")
        np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(out)), ref_eigs, rtol=1e-12)

    # Round-trip EME2000 -> TEME -> EME2000 recovers original covariance
    c_teme = rotate_covariance_to_inertial(cov_local, "EME2000", epoch_utc=epoch)
    c_back = rotate_covariance_to_inertial(c_teme, "TEME", epoch_utc=epoch, target_frame="EME2000")
    np.testing.assert_allclose(c_back, cov_local, atol=1e-12)

    with pytest.raises(ValueError, match="Unsupported COV_REF_FRAME"):
        rotate_covariance_to_inertial(cov_local, "MOON_FIXED")


def test_combine_covariances_casali_rho_and_dcp() -> None:
    c1 = np.diag([0.25, 4.0, 0.25])
    c2 = np.diag([0.25, 4.0, 0.25])

    # Uncorrelated (rho=0) -> standard sum
    c_uncorr = combine_covariances_casali(c1, c2, rho=0.0)
    np.testing.assert_allclose(c_uncorr, c1 + c2, atol=1e-12)

    # Positive correlation rho=0.5 -> C_comb = 2*(1-0.5)*C = C
    c_pos = combine_covariances_casali(c1, c2, rho=0.5)
    np.testing.assert_allclose(c_pos, c1, atol=1e-12)

    # Casali (2018) physical behavior:
    # 1) In dilution regime (sigma >> miss), positive rho shrinks sigma -> raises Pc
    r_dil = np.array([0.0, 0.2, 0.0])
    v_rel = np.array([14.0, 0.0, 0.0])
    pc_uncorr_dil = compute_pc_2d(r_dil, v_rel, c_uncorr, hbr_km=0.02).pc
    pc_pos_dil = compute_pc_2d(r_dil, v_rel, c_pos, hbr_km=0.02).pc
    assert pc_pos_dil > pc_uncorr_dil

    # 2) In deep tail (miss >> sigma), positive rho shrinks sigma -> lowers Pc
    r_tail = np.array([0.0, 12.0, 0.0])
    pc_uncorr_tail = compute_pc_2d(r_tail, v_rel, c_uncorr, hbr_km=0.02).pc
    pc_pos_tail = compute_pc_2d(r_tail, v_rel, c_pos, hbr_km=0.02).pc
    assert pc_pos_tail < pc_uncorr_tail

    # DCP sensitivity vectors (common along-track drag error)
    g1 = np.array([0.0, 1.0, 0.0])
    g2 = np.array([0.0, 1.0, 0.0])
    c_dcp = combine_covariances_casali(
        c1, c2, dcp_sensitivity_1_km=g1, dcp_sensitivity_2_km=g2, dcp_sigma=1.0
    )
    expected_dcp = c1 + c2 - 2.0 * np.outer(g1, g2)
    np.testing.assert_allclose(c_dcp, expected_dcp, atol=1e-12)

    with pytest.raises(ValueError, match="rho"):
        combine_covariances_casali(c1, c2, rho=1.0)


def test_pc_dilution_curve_and_missing_covariance_policy() -> None:
    v_rel = np.array([10.0, 0.0, 0.0])
    # Diluted GEO encounter: large sigma (10 km) vs 2 km miss -> shrinking sigma raises Pc
    dil = compute_pc_dilution_curve(
        [0.0, 2.0, 0.5], v_rel, np.diag([1.0, 100.0, 4.0]), hbr_km=0.025
    )
    assert dil.is_diluted is True
    assert dil.peak_pc > dil.nominal_pc
    assert dil.peak_scale < 1.0

    # Deep-tail encounter: miss >> sigma -> shrinking sigma lowers Pc (not diluted)
    tail = compute_pc_dilution_curve(
        [0.0, 3.0, 0.0], v_rel, np.diag([0.01, 0.09, 0.01]), hbr_km=0.01
    )
    assert tail.is_diluted is False

    # Missing covariance policy
    pc_max, cov_none = resolve_missing_covariance(1.0, 0.01, policy="pc_max")
    assert pc_max is not None and pc_max > 0.0 and cov_none is None
    pc_none, cov_def = resolve_missing_covariance(1.0, 0.01, policy="default_diagonal")
    assert pc_none is None and cov_def is not None and cov_def.shape == (3, 3)
    with pytest.raises(ValueError, match="Covariance is required"):
        resolve_missing_covariance(1.0, 0.01, policy="raise")


def test_compute_pc_2d_all_methods_isotropic_exact_match() -> None:
    # Isotropic case where all 5 methods (including Chan) are analytically exact
    r_rel = np.array([0.0, 0.15, 0.0])
    v_rel = np.array([12.0, 0.0, 0.0])
    cov = np.eye(3) * 0.09  # sigma = 0.3 km
    hbr = 0.025
    ref = compute_pc_2d(r_rel, v_rel, cov, hbr, method="foster").pc

    methods: tuple[PcMethod, ...] = ("foster", "chan", "elrod", "hall", "serra")
    for method in methods:
        res = compute_pc_2d(r_rel, v_rel, cov, hbr, method=method)
        assert res.method == method
        assert res.pc == pytest.approx(ref, rel=1e-10)

    # Also verify direct principal-axis helpers on degenerate zero-sigma case
    for fn in (compute_pc_2d_chan, compute_pc_2d_elrod, compute_pc_2d_hall, compute_pc_2d_serra):
        assert fn(0.01, 0.0, 0.0, 0.0, 0.05) == 1.0
        assert fn(0.10, 0.0, 0.0, 0.0, 0.05) == 0.0
