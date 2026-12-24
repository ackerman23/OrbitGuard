"""Pure-Python 2D collision probability (B-plane Foster/Alfano Pc & Alfano Pc_max).

Isolated mathematical module (NFR-06): depends only on stdlib, NumPy, and SciPy.
All distances are in km, velocities in km/s, and position covariances in km^2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import erf, erfc

FloatArray = NDArray[np.float64]

_SQRT2 = math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


@dataclass(frozen=True, slots=True)
class BPlaneProjection:
    """Conjunction geometry and combined 2x2 covariance projected onto the 2D B-plane."""

    basis_i: FloatArray  # shape (3,), unit vector in B-plane
    basis_j: FloatArray  # shape (3,), unit vector in B-plane (normal to r_rel x v_rel)
    basis_k: FloatArray  # shape (3,), unit vector along v_rel
    miss_bplane_km: tuple[float, float]  # (mu_i, mu_j) in B-plane
    cov_bplane_km2: FloatArray  # shape (2, 2), symmetric projected covariance
    miss_principal_km: tuple[float, float]  # (x_m, y_m) along covariance principal axes
    sigma_major_km: float  # major semi-axis std dev (>= sigma_minor_km >= 0)
    sigma_minor_km: float  # minor semi-axis std dev (>= 0)
    mahalanobis_distance: float | None  # sqrt(d_M^2) when both sigmas > 0


@dataclass(frozen=True, slots=True)
class CollisionProbabilityResult:
    """2D encounter-plane collision probability and B-plane diagnostics."""

    pc: float
    hbr_km: float
    miss_distance_km: float
    bplane: BPlaneProjection


@dataclass(frozen=True, slots=True)
class AlfanoMaxResult:
    """Alfano upper-bound collision probability (Pc_max) for covariance-free encounters."""

    pc_max: float
    optimal_sigma_major_km: float
    aspect_ratio: float | None
    hbr_km: float
    miss_distance_km: float


def _as_vec3(vec: ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.shape != (3,):
        msg = f"{name} must have shape (3,), got {arr.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    return arr


def _as_cov3(cov: ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(cov, dtype=np.float64)
    if arr.shape != (3, 3):
        msg = f"{name} must have shape (3, 3), got {arr.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    if not np.allclose(arr, arr.T, rtol=1e-7, atol=1e-12):
        msg = f"{name} must be symmetric"
        raise ValueError(msg)
    sym = 0.5 * (arr + arr.T)
    eigvals = np.linalg.eigvalsh(sym)
    min_eig = float(eigvals[0])
    scale = max(1.0, float(eigvals[-1]))
    if min_eig < -1e-10 * scale:
        msg = f"{name} must be positive semi-definite (min eigenvalue={min_eig:.3e})"
        raise ValueError(msg)
    return sym


def _gaussian_interval_prob(low: float, high: float, mean: float, sigma: float) -> float:
    """Compute P(low <= X <= high) for X ~ N(mean, sigma^2) without tail cancellation."""
    if high <= low:
        return 0.0
    if sigma <= 0.0:
        return 1.0 if low <= mean <= high else 0.0

    inv_denom = 1.0 / (_SQRT2 * sigma)
    u1 = (low - mean) * inv_denom
    u2 = (high - mean) * inv_denom
    if u1 >= 0.0:
        return float(max(0.0, 0.5 * (erfc(u1) - erfc(u2))))
    if u2 <= 0.0:
        return float(max(0.0, 0.5 * (erfc(-u2) - erfc(-u1))))
    return float(max(0.0, 0.5 * (erf(u2) - erf(u1))))


def project_to_bplane(
    rel_pos_km: ArrayLike,
    rel_vel_kms: ArrayLike,
    combined_cov_km2: ArrayLike,
) -> BPlaneProjection:
    """Project 3D relative position and combined 3x3 covariance onto the 2D B-plane.

    The encounter plane (B-plane) is orthogonal to ``rel_vel_kms`` (unit axis ``k``).
    Principal axes of the projected 2x2 covariance are ordered so
    ``sigma_major_km >= sigma_minor_km >= 0``.
    """
    r_rel = _as_vec3(rel_pos_km, "rel_pos_km")
    v_rel = _as_vec3(rel_vel_kms, "rel_vel_kms")
    cov3 = _as_cov3(combined_cov_km2, "combined_cov_km2")

    v_norm = float(np.linalg.norm(v_rel))
    if v_norm <= 0.0:
        msg = "rel_vel_kms must be non-zero to define the conjunction B-plane"
        raise ValueError(msg)
    k_hat = v_rel / v_norm

    r_norm = float(np.linalg.norm(r_rel))
    cross_vr = np.cross(k_hat, r_rel)
    cross_norm = float(np.linalg.norm(cross_vr))

    if r_norm > 0.0 and cross_norm > 1e-12 * r_norm:
        j_hat = cross_vr / cross_norm
        i_hat = np.cross(j_hat, k_hat)
        i_hat = i_hat / float(np.linalg.norm(i_hat))
    else:
        # Fallback orthonormal basis when r_rel == 0 or collinear with v_rel
        ref = np.zeros(3, dtype=np.float64)
        ref[int(np.argmin(np.abs(k_hat)))] = 1.0
        j_hat = np.cross(k_hat, ref)
        j_hat = j_hat / float(np.linalg.norm(j_hat))
        i_hat = np.cross(j_hat, k_hat)

    q_mat = np.vstack((i_hat, j_hat))  # shape (2, 3)
    mu_2d = q_mat @ r_rel
    cov_2d = q_mat @ cov3 @ q_mat.T
    cov_2d = 0.5 * (cov_2d + cov_2d.T)

    # Diagonalize 2x2 covariance; eigvalsh returns ascending order -> reverse to major first
    eigvals, eigvecs = np.linalg.eigh(cov_2d)
    var_major = max(0.0, float(eigvals[1]))
    var_minor = max(0.0, float(eigvals[0]))
    vec_major = eigvecs[:, 1]
    vec_minor = eigvecs[:, 0]

    x_m = float(np.dot(vec_major, mu_2d))
    y_m = float(np.dot(vec_minor, mu_2d))
    sigma_major = math.sqrt(var_major)
    sigma_minor = math.sqrt(var_minor)

    mahalanobis: float | None = None
    if sigma_major > 0.0 and sigma_minor > 0.0:
        d_m_sq = (x_m / sigma_major) ** 2 + (y_m / sigma_minor) ** 2
        mahalanobis = math.sqrt(d_m_sq)

    return BPlaneProjection(
        basis_i=i_hat,
        basis_j=j_hat,
        basis_k=k_hat,
        miss_bplane_km=(float(mu_2d[0]), float(mu_2d[1])),
        cov_bplane_km2=cov_2d,
        miss_principal_km=(x_m, y_m),
        sigma_major_km=sigma_major,
        sigma_minor_km=sigma_minor,
        mahalanobis_distance=mahalanobis,
    )


def compute_pc_2d_principal(
    x_m: float,
    y_m: float,
    sigma_x: float,
    sigma_y: float,
    hbr_km: float,
) -> float:
    """Integrate 2D Gaussian collision probability over a circular HBR in principal axes.

    Reduces the 2D disk integral analytically along ``x`` (via cancellation-free ``erf``/``erfc``)
    and integrates the smooth 1D marginal over ``y in [-hbr_km, +hbr_km]`` with adaptive
    Gauss-Kronrod quadrature (``scipy.integrate.quad``).
    """
    if hbr_km <= 0.0 or not math.isfinite(hbr_km):
        msg = f"hbr_km must be finite and strictly positive, got {hbr_km}"
        raise ValueError(msg)
    if sigma_x < 0.0 or sigma_y < 0.0 or not (math.isfinite(sigma_x) and math.isfinite(sigma_y)):
        msg = f"sigma_x and sigma_y must be finite and non-negative, got ({sigma_x}, {sigma_y})"
        raise ValueError(msg)
    if not (math.isfinite(x_m) and math.isfinite(y_m)):
        msg = f"x_m and y_m must be finite, got ({x_m}, {y_m})"
        raise ValueError(msg)

    r_sq = hbr_km * hbr_km

    # Degenerate zero-variance limits
    if sigma_x == 0.0 and sigma_y == 0.0:
        return 1.0 if (x_m * x_m + y_m * y_m) <= r_sq else 0.0
    if sigma_y == 0.0:
        if abs(y_m) > hbr_km:
            return 0.0
        half_x = math.sqrt(max(0.0, r_sq - y_m * y_m))
        return _gaussian_interval_prob(-half_x, half_x, x_m, sigma_x)
    if sigma_x == 0.0:
        if abs(x_m) > hbr_km:
            return 0.0
        half_y = math.sqrt(max(0.0, r_sq - x_m * x_m))
        return _gaussian_interval_prob(-half_y, half_y, y_m, sigma_y)

    # Exact closed-form shortcut for centered isotropic encounter
    if x_m == 0.0 and y_m == 0.0 and math.isclose(sigma_x, sigma_y, rel_tol=1e-14, abs_tol=0.0):
        return float(-math.expm1(-0.5 * r_sq / (sigma_x * sigma_x)))

    # Integrate analytically along the wider axis (sigma_a) and numerically along the narrower (b)
    if sigma_x >= sigma_y:
        a_m, b_m, sig_a, sig_b = x_m, y_m, sigma_x, sigma_y
    else:
        a_m, b_m, sig_a, sig_b = y_m, x_m, sigma_y, sigma_x

    inv_sig_b = 1.0 / sig_b

    def integrand(b_val: float) -> float:
        chord = math.sqrt(max(0.0, r_sq - b_val * b_val))
        p_a = _gaussian_interval_prob(-chord, chord, a_m, sig_a)
        if p_a == 0.0:
            return 0.0
        z = (b_val - b_m) * inv_sig_b
        pdf_b = _INV_SQRT2PI * inv_sig_b * math.exp(-0.5 * z * z)
        return pdf_b * p_a

    # Restrict window only when the disk is much wider than sig_b so quad never misses a narrow peak
    lo = -hbr_km
    hi = hbr_km
    if hbr_km > 16.0 * sig_b:
        w_lo = max(-hbr_km, b_m - 16.0 * sig_b)
        w_hi = min(hbr_km, b_m + 16.0 * sig_b)
        if w_lo < w_hi:
            lo, hi = w_lo, w_hi

    breakpoints = [b_m] if lo < b_m < hi else None
    val, _ = quad(
        integrand,
        lo,
        hi,
        points=breakpoints,
        epsabs=0.0,
        epsrel=1e-11,
        limit=200,
    )
    return float(min(1.0, max(0.0, val)))


def compute_pc_2d(
    rel_pos_km: ArrayLike,
    rel_vel_kms: ArrayLike,
    combined_cov_km2: ArrayLike,
    hbr_km: float,
) -> CollisionProbabilityResult:
    """Compute 2D Foster/Alfano collision probability in the conjunction B-plane."""
    bplane = project_to_bplane(rel_pos_km, rel_vel_kms, combined_cov_km2)
    x_m, y_m = bplane.miss_principal_km
    pc = compute_pc_2d_principal(
        x_m=x_m,
        y_m=y_m,
        sigma_x=bplane.sigma_major_km,
        sigma_y=bplane.sigma_minor_km,
        hbr_km=hbr_km,
    )
    miss_km = float(np.linalg.norm(_as_vec3(rel_pos_km, "rel_pos_km")))
    return CollisionProbabilityResult(
        pc=pc,
        hbr_km=hbr_km,
        miss_distance_km=miss_km,
        bplane=bplane,
    )


def compute_alfano_pc_max(
    miss_distance_km: float,
    hbr_km: float,
    *,
    aspect_ratio: float | None = None,
) -> AlfanoMaxResult:
    """Compute Alfano's upper-bound collision probability Pc_max without covariance.

    When ``aspect_ratio`` is ``None`` (default) or ``math.inf``, returns the true
    unbounded worst-case upper bound across all 2D positive-definite covariance
    ellipses (the 1D degenerate-ellipse limit along the miss vector):
    ``sigma* = sqrt(2 * d * R / ln((d + R) / (d - R)))``, approaching
    ``sqrt(2 / (pi * e)) * (R / d)`` for ``R << d``.

    When a finite ``aspect_ratio >= 1.0`` is supplied, maximizes the exact 2D
    encounter-plane probability over all ``sigma_major > 0`` with fixed ellipse
    aspect ratio ``AR = sigma_major / sigma_minor`` aligned along the miss vector.
    """
    if miss_distance_km < 0.0 or not math.isfinite(miss_distance_km):
        msg = f"miss_distance_km must be finite and non-negative, got {miss_distance_km}"
        raise ValueError(msg)
    if hbr_km <= 0.0 or not math.isfinite(hbr_km):
        msg = f"hbr_km must be finite and strictly positive, got {hbr_km}"
        raise ValueError(msg)
    if aspect_ratio is not None and (math.isnan(aspect_ratio) or aspect_ratio < 1.0):
        msg = f"aspect_ratio must be >= 1.0 or None, got {aspect_ratio}"
        raise ValueError(msg)

    unbounded = aspect_ratio is None or math.isinf(aspect_ratio)
    reported_ar: float | None = None if unbounded else aspect_ratio

    # Inside the combined hard-body sphere, worst-case Pc -> 1.0 as sigma -> 0
    if miss_distance_km <= hbr_km:
        return AlfanoMaxResult(
            pc_max=1.0,
            optimal_sigma_major_km=0.0,
            aspect_ratio=reported_ar,
            hbr_km=hbr_km,
            miss_distance_km=miss_distance_km,
        )

    if unbounded:
        # Exact closed-form maximum of P(d - R <= X <= d + R) over X ~ N(0, sigma^2):
        # d/dsigma = 0  <=>  sigma* = sqrt(2 * d * R / ln((d + R) / (d - R)))
        log_ratio = math.log1p((2.0 * hbr_km) / (miss_distance_km - hbr_km))
        opt_sigma = math.sqrt((2.0 * miss_distance_km * hbr_km) / log_ratio)
        pc_max = _gaussian_interval_prob(
            miss_distance_km - hbr_km,
            miss_distance_km + hbr_km,
            0.0,
            opt_sigma,
        )
        return AlfanoMaxResult(
            pc_max=float(min(1.0, max(0.0, pc_max))),
            optimal_sigma_major_km=opt_sigma,
            aspect_ratio=None,
            hbr_km=hbr_km,
            miss_distance_km=miss_distance_km,
        )

    assert aspect_ratio is not None
    # Optimize in log(sigma_major) around the analytical thin-HBR peak sigma* = d / sqrt(2)
    sigma_guess = miss_distance_km / _SQRT2
    log_lo = math.log(max(1e-6 * hbr_km, 1e-4 * sigma_guess))
    log_hi = math.log(10.0 * max(sigma_guess, hbr_km))

    def neg_pc(log_sig: float) -> float:
        sig_major = math.exp(log_sig)
        sig_minor = sig_major / aspect_ratio
        return -compute_pc_2d_principal(
            x_m=miss_distance_km,
            y_m=0.0,
            sigma_x=sig_major,
            sigma_y=sig_minor,
            hbr_km=hbr_km,
        )

    res = minimize_scalar(
        neg_pc,
        bounds=(log_lo, log_hi),
        method="bounded",
        options={"xatol": 1e-8},
    )
    opt_sigma = math.exp(float(res.x))
    pc_max = float(min(1.0, max(0.0, -float(res.fun))))
    return AlfanoMaxResult(
        pc_max=pc_max,
        optimal_sigma_major_km=opt_sigma,
        aspect_ratio=aspect_ratio,
        hbr_km=hbr_km,
        miss_distance_km=miss_distance_km,
    )


@dataclass(frozen=True, slots=True)
class ManeuverTradeResult:
    """Result of an academic Clohessy-Wiltshire impulsive avoidance trade study."""

    status: str
    delta_v_ric_ms: tuple[float, float, float]
    lead_time_s: float
    primary_shift_ric_km: tuple[float, float, float]
    new_rel_pos_ric_km: tuple[float, float, float]
    original_miss_km: float
    new_miss_km: float
    pc_after: float | None


def compute_cw_maneuver_shift_ric_km(
    delta_v_ric_ms: tuple[float, float, float],
    lead_time_s: float,
    mean_motion_rad_s: float,
) -> tuple[float, float, float]:
    """Compute primary-object RIC position shift (km) at TCA from an impulsive burn.

    Uses the linearized Clohessy-Wiltshire (Hill) velocity-to-position state transition
    matrix Phi_rv(dt) for a near-circular reference orbit (Vallado Ch. 6).
    """
    if lead_time_s < 0.0 or not math.isfinite(lead_time_s):
        msg = f"lead_time_s must be finite and >= 0, got {lead_time_s}"
        raise ValueError(msg)
    if mean_motion_rad_s <= 0.0 or not math.isfinite(mean_motion_rad_s):
        msg = f"mean_motion_rad_s must be finite and > 0, got {mean_motion_rad_s}"
        raise ValueError(msg)

    dvr, dvi, dvc = (v / 1000.0 for v in delta_v_ric_ms)  # m/s -> km/s
    theta = mean_motion_rad_s * lead_time_s
    sin_t = math.sin(theta)
    cos_t = math.cos(theta)
    inv_n = 1.0 / mean_motion_rad_s

    dr_r = (sin_t * dvr + 2.0 * (1.0 - cos_t) * dvi) * inv_n
    dr_i = (2.0 * (cos_t - 1.0) * dvr + (4.0 * sin_t - 3.0 * theta) * dvi) * inv_n
    dr_c = (sin_t * dvc) * inv_n
    return (dr_r, dr_i, dr_c)


def evaluate_maneuver_trade_study(
    rel_pos_ric_km: ArrayLike,
    rel_vel_ric_kms: ArrayLike,
    delta_v_ric_ms: tuple[float, float, float],
    lead_time_s: float,
    mean_motion_rad_s: float,
    *,
    combined_cov_ric_km2: ArrayLike | None = None,
    hbr_km: float = 0.02,
) -> ManeuverTradeResult:
    """Evaluate shifted miss distance and optional 2D B-plane Pc for an impulsive burn."""
    r0 = _as_vec3(rel_pos_ric_km, "rel_pos_ric_km")
    v0 = _as_vec3(rel_vel_ric_kms, "rel_vel_ric_kms")
    shift = compute_cw_maneuver_shift_ric_km(delta_v_ric_ms, lead_time_s, mean_motion_rad_s)
    r_new = r0 - np.array(shift, dtype=np.float64)

    pc_after: float | None = None
    if combined_cov_ric_km2 is not None:
        pc_after = compute_pc_2d(r_new, v0, combined_cov_ric_km2, hbr_km).pc

    return ManeuverTradeResult(
        status="ACADEMIC_TRADE_STUDY_NON_OPERATIONAL",
        delta_v_ric_ms=delta_v_ric_ms,
        lead_time_s=lead_time_s,
        primary_shift_ric_km=shift,
        new_rel_pos_ric_km=(float(r_new[0]), float(r_new[1]), float(r_new[2])),
        original_miss_km=float(np.linalg.norm(r0)),
        new_miss_km=float(np.linalg.norm(r_new)),
        pc_after=pc_after,
    )
