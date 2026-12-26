"""Pure-Python 2D collision probability suite, covariance frame rotation & Casali correlation.

Isolated mathematical module (NFR-06): depends only on stdlib, NumPy, and SciPy.
All distances are in km, velocities in km/s, and position covariances in km^2.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import erf, erfc

from orbitguard._native import rust_pc_2d_serra_principal

FloatArray = NDArray[np.float64]
PcMethod = Literal["foster", "chan", "elrod", "hall", "serra"]
MissingCovariancePolicy = Literal["raise", "pc_max", "default_diagonal"]

_SQRT2 = math.sqrt(2.0)
_SQRT_PI = math.sqrt(math.pi)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
_ARCSEC_TO_RAD = math.pi / (180.0 * 3600.0)
_DEG_TO_RAD = math.pi / 180.0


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
    method: PcMethod = "foster"


@dataclass(frozen=True, slots=True)
class CovarianceRepairResult:
    """Result of Higham (1988) nearest symmetric PSD covariance projection."""

    matrix: FloatArray
    was_repaired: bool
    min_original_eigenvalue: float


@dataclass(frozen=True, slots=True)
class DilutionCurveResult:
    """Collision probability dilution curve Pc(k * sigma) across covariance scale factors k."""

    points: tuple[tuple[float, float], ...]
    peak_scale: float
    peak_pc: float
    nominal_pc: float
    is_diluted: bool
    method: PcMethod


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


def ensure_psd_covariance(
    cov: ArrayLike,
    *,
    name: str = "cov",
    max_neg_eig_ratio: float = 1e-6,
    min_eig_floor: float = 0.0,
) -> CovarianceRepairResult:
    """Project a near-PSD symmetric matrix onto the nearest PSD matrix (Higham 1988).

    Accepts 3x3 or 6x6 covariance matrices. Small numerical asymmetry or slightly negative
    roundoff eigenvalues (``min_eig >= -max_neg_eig_ratio * max(1, max_eig)``) are repaired
    via spectral clamping of the symmetric part ``0.5 * (A + A.T)`` (the unique Frobenius-norm
    nearest symmetric PSD matrix). Genuinely indefinite matrices raise ``ValueError``.
    """
    arr = np.asarray(cov, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] not in (3, 6):
        msg = f"{name} must have shape (3, 3) or (6, 6), got {arr.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    max_abs = max(1.0, float(np.max(np.abs(arr))))
    if float(np.max(np.abs(arr - arr.T))) > 1e-5 * max_abs:
        msg = f"{name} must be symmetric within tolerance"
        raise ValueError(msg)

    sym = 0.5 * (arr + arr.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    min_eig = float(eigvals[0])
    scale = max(1.0, float(eigvals[-1]))
    if min_eig < -max_neg_eig_ratio * scale:
        msg = (
            f"{name} is genuinely indefinite (min eigenvalue={min_eig:.3e}, "
            f"limit=-{max_neg_eig_ratio * scale:.3e})"
        )
        raise ValueError(msg)

    needs_repair = bool(min_eig < min_eig_floor or not np.array_equal(arr, sym))
    if not needs_repair:
        return CovarianceRepairResult(
            matrix=sym,
            was_repaired=False,
            min_original_eigenvalue=min_eig,
        )

    clipped = np.maximum(eigvals, min_eig_floor)
    repaired = (eigvecs * clipped) @ eigvecs.T
    repaired = 0.5 * (repaired + repaired.T)
    return CovarianceRepairResult(
        matrix=repaired,
        was_repaired=True,
        min_original_eigenvalue=min_eig,
    )


def _gmst_rad_iau82(epoch_utc: datetime) -> float:
    """Compute Greenwich Mean Sidereal Time (rad) using IAU-82 polynomial from UTC."""
    utc = epoch_utc.replace(tzinfo=UTC) if epoch_utc.tzinfo is None else epoch_utc.astimezone(UTC)
    jd = utc.timestamp() / 86400.0 + 2440587.5
    t_ut1 = (jd - 2451545.0) / 36525.0
    gmst_sec = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * t_ut1
        + 0.093104 * (t_ut1**2)
        - 6.2e-6 * (t_ut1**3)
    )
    return float((gmst_sec % 86400.0) * (2.0 * math.pi / 86400.0))


def _eme2000_to_teme_rot(epoch_utc: datetime) -> FloatArray:
    """IAU-76/FK5 precession-nutation rotation matrix from EME2000/J2000 into TEME."""
    utc = epoch_utc.replace(tzinfo=UTC) if epoch_utc.tzinfo is None else epoch_utc.astimezone(UTC)
    jd = utc.timestamp() / 86400.0 + 2440587.5
    t = (jd - 2451545.0) / 36525.0

    zeta = (2306.2181 * t + 0.30188 * t * t + 0.017998 * t * t * t) * _ARCSEC_TO_RAD
    theta = (2004.3109 * t - 0.42665 * t * t - 0.041833 * t * t * t) * _ARCSEC_TO_RAD
    z = (2306.2181 * t + 1.09468 * t * t + 0.018203 * t * t * t) * _ARCSEC_TO_RAD

    eps0 = (84381.448 - 46.815 * t - 0.00059 * t * t + 0.001813 * t * t * t) * _ARCSEC_TO_RAD
    omega = (125.04452 - 1934.136261 * t) * _DEG_TO_RAD
    l_sun = (280.4665 + 36000.7698 * t) * _DEG_TO_RAD
    l_moon = (218.3165 + 481267.8813 * t) * _DEG_TO_RAD

    d_psi = (
        -17.20 * math.sin(omega)
        - 1.32 * math.sin(2.0 * l_sun)
        - 0.23 * math.sin(2.0 * l_moon)
        + 0.21 * math.sin(2.0 * omega)
    ) * _ARCSEC_TO_RAD
    d_eps = (
        9.20 * math.cos(omega)
        + 0.57 * math.cos(2.0 * l_sun)
        + 0.10 * math.cos(2.0 * l_moon)
        - 0.09 * math.cos(2.0 * omega)
    ) * _ARCSEC_TO_RAD
    eps_true = eps0 + d_eps
    eq_e = d_psi * math.cos(eps0)

    def _rx(a: float) -> FloatArray:
        c, s = math.cos(a), math.sin(a)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]], dtype=np.float64)

    def _ry(a: float) -> FloatArray:
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], dtype=np.float64)

    def _rz(a: float) -> FloatArray:
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    p_mat = _rz(-z) @ _ry(theta) @ _rz(-zeta)
    n_mat = _rx(-eps_true) @ _rz(-d_psi) @ _rx(eps0)
    return (_rz(eq_e) @ n_mat @ p_mat).astype(np.float64)


def rotate_covariance_to_inertial(
    cov_3x3_km2: ArrayLike,
    cov_ref_frame: str,
    *,
    pos_inertial_km: ArrayLike | None = None,
    vel_inertial_kms: ArrayLike | None = None,
    epoch_utc: datetime | None = None,
    target_frame: Literal["TEME", "EME2000"] = "TEME",
) -> FloatArray:
    """Rotate a 3x3 position covariance from a CCSDS ``COV_REF_FRAME`` to an inertial frame.

    Supported source frames:
    - ``TEME``
    - ``EME2000`` / ``J2000`` / ``GCRF`` / ``ICRF`` (requires ``epoch_utc`` for TEME)
    - ``RTN`` / ``RSW`` / ``RIC`` / ``UVW`` (radial/in-track/cross-track; needs pos/vel)
    - ``TNW`` / ``VNC`` (velocity-aligned tangent/normal/cross-track; needs pos/vel)
    - ``ITRF`` / ``ITRF93`` / ``ITRF2000`` / ``ITRF2014`` / ``ECEF`` (needs ``epoch_utc``)
    """
    cov_psd = ensure_psd_covariance(cov_3x3_km2, name="cov_3x3_km2").matrix
    if cov_psd.shape != (3, 3):
        msg = f"Expected 3x3 position covariance, got {cov_psd.shape}"
        raise ValueError(msg)

    frame = cov_ref_frame.strip().upper()
    if frame == target_frame:
        return cov_psd

    if frame in {"EME2000", "J2000", "GCRF", "ICRF"}:
        if target_frame == "EME2000":
            return cov_psd
        if epoch_utc is None:
            msg = f"epoch_utc is required to rotate covariance from {frame} to {target_frame}"
            raise ValueError(msg)
        rot = _eme2000_to_teme_rot(epoch_utc)
        out = rot @ cov_psd @ rot.T
        return ensure_psd_covariance(out, name="rotated_cov").matrix

    if frame == "TEME" and target_frame == "EME2000":
        if epoch_utc is None:
            msg = "epoch_utc is required to rotate covariance from TEME to EME2000"
            raise ValueError(msg)
        rot = _eme2000_to_teme_rot(epoch_utc).T
        out = rot @ cov_psd @ rot.T
        return ensure_psd_covariance(out, name="rotated_cov").matrix

    if frame in {"RTN", "RSW", "RIC", "UVW"}:
        if pos_inertial_km is None or vel_inertial_kms is None:
            msg = (
                f"pos_inertial_km and vel_inertial_kms are required for {frame} covariance rotation"
            )
            raise ValueError(msg)
        r = _as_vec3(pos_inertial_km, "pos_inertial_km")
        v = _as_vec3(vel_inertial_kms, "vel_inertial_kms")
        r_norm = float(np.linalg.norm(r))
        h = np.cross(r, v)
        h_norm = float(np.linalg.norm(h))
        if r_norm <= 0.0 or h_norm <= 0.0:
            msg = f"Degenerate orbital state for {frame} covariance rotation"
            raise ValueError(msg)
        r_hat = r / r_norm
        n_hat = h / h_norm
        t_hat = np.cross(n_hat, r_hat)
        q_mat = np.column_stack((r_hat, t_hat, n_hat))
        out = q_mat @ cov_psd @ q_mat.T
        return ensure_psd_covariance(out, name="rotated_cov").matrix

    if frame in {"TNW", "VNC"}:
        if pos_inertial_km is None or vel_inertial_kms is None:
            msg = (
                f"pos_inertial_km and vel_inertial_kms are required for {frame} covariance rotation"
            )
            raise ValueError(msg)
        r = _as_vec3(pos_inertial_km, "pos_inertial_km")
        v = _as_vec3(vel_inertial_kms, "vel_inertial_kms")
        v_norm = float(np.linalg.norm(v))
        h = np.cross(r, v)
        h_norm = float(np.linalg.norm(h))
        if v_norm <= 0.0 or h_norm <= 0.0:
            msg = f"Degenerate orbital state for {frame} covariance rotation"
            raise ValueError(msg)
        t_hat = v / v_norm
        w_hat = h / h_norm
        n_hat = np.cross(w_hat, t_hat)
        q_mat = (
            np.column_stack((t_hat, n_hat, w_hat))
            if frame == "TNW"
            else np.column_stack((t_hat, w_hat, np.cross(t_hat, w_hat)))
        )
        out = q_mat @ cov_psd @ q_mat.T
        return ensure_psd_covariance(out, name="rotated_cov").matrix

    if frame.startswith("ITRF") or frame in {"ECEF", "PEF"}:
        if epoch_utc is None:
            msg = f"epoch_utc is required to rotate covariance from {frame} to {target_frame}"
            raise ValueError(msg)
        gmst = _gmst_rad_iau82(epoch_utc)
        c, s = math.cos(gmst), math.sin(gmst)
        # Active rotation from ECEF/ITRF to TEME: Rz(-gmst)
        rot_teme = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        rot = rot_teme if target_frame == "TEME" else _eme2000_to_teme_rot(epoch_utc).T @ rot_teme
        out = rot @ cov_psd @ rot.T
        return ensure_psd_covariance(out, name="rotated_cov").matrix

    msg = (
        f"Unsupported COV_REF_FRAME {cov_ref_frame!r}; expected one of "
        "TEME, EME2000/J2000/GCRF/ICRF, RTN/RSW/RIC/UVW, TNW/VNC, ITRF/ECEF"
    )
    raise ValueError(msg)


def combine_covariances_casali(
    cov1_km2: ArrayLike,
    cov2_km2: ArrayLike,
    *,
    rho: float = 0.0,
    dcp_sensitivity_1_km: ArrayLike | None = None,
    dcp_sensitivity_2_km: ArrayLike | None = None,
    dcp_sigma: float = 1.0,
) -> FloatArray:
    """Combine two 3x3 position covariances with Casali (2018) cross-correlation.

    Supports two standard forms:
    1. **Scalar correlation ``rho in (-1, 1)``**: uses the symmetric matrix square-root
       cross-covariance ``C12 = rho * C1^(1/2) C2^(1/2)``, yielding
       ``C_comb = C1 + C2 - (C12 + C12.T)`` (guaranteed PSD for all ``|rho| < 1``).
    2. **CCSDS CDM Density Consider Parameter (DCP) sensitivity vectors** ``g1, g2``:
       ``C12 = dcp_sigma^2 * (g1 @ g2.T)``, yielding
       ``C_comb = C1 + C2 - dcp_sigma^2 * (g1 g2^T + g2 g1^T)``.
    """
    c1 = ensure_psd_covariance(cov1_km2, name="cov1_km2").matrix
    c2 = ensure_psd_covariance(cov2_km2, name="cov2_km2").matrix
    if c1.shape != (3, 3) or c2.shape != (3, 3):
        msg = "combine_covariances_casali requires 3x3 position covariances"
        raise ValueError(msg)

    if dcp_sensitivity_1_km is not None or dcp_sensitivity_2_km is not None:
        if dcp_sensitivity_1_km is None or dcp_sensitivity_2_km is None:
            msg = "Both dcp_sensitivity_1_km and dcp_sensitivity_2_km must be provided together"
            raise ValueError(msg)
        if dcp_sigma < 0.0 or not math.isfinite(dcp_sigma):
            msg = f"dcp_sigma must be finite and >= 0, got {dcp_sigma}"
            raise ValueError(msg)
        g1 = _as_vec3(dcp_sensitivity_1_km, "dcp_sensitivity_1_km")
        g2 = _as_vec3(dcp_sensitivity_2_km, "dcp_sensitivity_2_km")
        cross = (dcp_sigma * dcp_sigma) * (np.outer(g1, g2) + np.outer(g2, g1))
        combined = c1 + c2 - cross
        return ensure_psd_covariance(combined, name="casali_dcp_combined_cov").matrix

    if not math.isfinite(rho) or abs(rho) >= 1.0:
        msg = f"Casali correlation rho must satisfy -1 < rho < 1, got {rho}"
        raise ValueError(msg)

    if rho == 0.0:
        return ensure_psd_covariance(c1 + c2, name="combined_cov").matrix

    def _mat_sqrt(mat: FloatArray) -> FloatArray:
        vals, vecs = np.linalg.eigh(mat)
        return (vecs * np.sqrt(np.maximum(vals, 0.0))) @ vecs.T

    s1 = _mat_sqrt(c1)
    s2 = _mat_sqrt(c2)
    c12 = rho * (s1 @ s2)
    combined = c1 + c2 - (c12 + c12.T)
    return ensure_psd_covariance(combined, name="casali_combined_cov").matrix


def resolve_missing_covariance(
    miss_distance_km: float,
    hbr_km: float,
    *,
    policy: MissingCovariancePolicy = "pc_max",
    default_sigma_km: tuple[float, float, float] = (0.5, 2.0, 0.5),
) -> tuple[float | None, FloatArray | None]:
    """Explicit missing-covariance policy returning ``(pc_max_or_none, fallback_cov_or_none)``."""
    if policy == "raise":
        msg = "Covariance is required when missing_covariance_policy='raise'"
        raise ValueError(msg)
    if policy == "pc_max":
        return (compute_alfano_pc_max(miss_distance_km, hbr_km).pc_max, None)
    if policy == "default_diagonal":
        if any(s <= 0.0 or not math.isfinite(s) for s in default_sigma_km):
            msg = f"default_sigma_km entries must be finite and > 0, got {default_sigma_km}"
            raise ValueError(msg)
        cov = np.diag([s * s for s in default_sigma_km]).astype(np.float64)
        return (None, cov)
    msg = f"Unsupported MissingCovariancePolicy: {policy!r}"
    raise ValueError(msg)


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


def _validate_principal_inputs(
    x_m: float,
    y_m: float,
    sigma_x: float,
    sigma_y: float,
    hbr_km: float,
) -> float | None:
    """Validate principal-axis Pc inputs and return exact value for degenerate zero-sigma cases."""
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
    return None


def compute_pc_2d_chan(
    x_m: float,
    y_m: float,
    sigma_x: float,
    sigma_y: float,
    hbr_km: float,
    *,
    max_terms: int = 200,
    tol: float = 1e-14,
) -> float:
    """Chan (2008) equivalent-circle analytical series for 2D B-plane collision probability.

    Exact for isotropic covariances and highly accurate when ``hbr_km << min(sigma_x, sigma_y)``;
    note that Chan's equal-area circle mapping introduces a known geometric approximation error
    when ``hbr_km`` is comparable to ``sigma_minor`` at high aspect ratios.
    """
    degenerate = _validate_principal_inputs(x_m, y_m, sigma_x, sigma_y, hbr_km)
    if degenerate is not None:
        return degenerate

    u_half = 0.5 * (hbr_km * hbr_km) / (sigma_x * sigma_y)
    v_half = 0.5 * ((x_m / sigma_x) ** 2 + (y_m / sigma_y) ** 2)

    if v_half == 0.0:
        return float(-math.expm1(-u_half))

    # Accumulate Chan series in log-safe form:
    # Pc = sum_{m=0}^M [exp(-v/2) (v/2)^m / m!] * [1 - exp(-u/2) sum_{k=0}^m (u/2)^k / k!]
    # Using upper-tail regularized gamma recurrence avoids cancellation for large u/2 or v/2.
    exp_neg_u = math.exp(-u_half)
    exp_neg_v = math.exp(-v_half)

    # For very large v_half (> 700), exp(-v_half) underflows; use log-Poisson weights directly
    total = 0.0
    if v_half < 700.0 and u_half < 700.0:
        w_v = exp_neg_v
        w_u = exp_neg_u
        cdf_u = w_u  # exp(-u/2) * sum_{k=0}^m (u/2)^k / k!
        for m in range(max_terms):
            tail_u = max(0.0, 1.0 - cdf_u)
            term = w_v * tail_u
            total += term
            if m > v_half and term <= tol * max(total, 1e-300):
                break
            w_v *= v_half / (m + 1)
            w_u *= u_half / (m + 1)
            cdf_u += w_u
    else:
        log_u = math.log(u_half)
        log_v = math.log(v_half)
        log_fact = 0.0
        cdf_u = math.exp(-u_half)
        for m in range(max_terms):
            if m > 0:
                log_fact += math.log(m)
                cdf_u += math.exp(-u_half + m * log_u - log_fact)
            log_wv = -v_half + m * log_v - log_fact
            if log_wv > -745.0:
                term = math.exp(log_wv) * max(0.0, 1.0 - cdf_u)
                total += term
                if m > v_half and term <= tol * max(total, 1e-300):
                    break
    return float(min(1.0, max(0.0, total)))


def compute_pc_2d_elrod(
    x_m: float,
    y_m: float,
    sigma_x: float,
    sigma_y: float,
    hbr_km: float,
) -> float:
    """Elrod (2019) exact 2D polar-ray reduction for B-plane collision probability.

    Integrates the radial Gaussian analytically along each ray ``theta in [0, 2*pi]``
    using cancellation-free ``erf``/``erfc``, then integrates the smooth 1D periodic
    azimuthal profile with adaptive Gauss-Kronrod quadrature.
    """
    degenerate = _validate_principal_inputs(x_m, y_m, sigma_x, sigma_y, hbr_km)
    if degenerate is not None:
        return degenerate

    inv_2sx2 = 0.5 / (sigma_x * sigma_x)
    inv_2sy2 = 0.5 / (sigma_y * sigma_y)
    c0 = x_m * x_m * inv_2sx2 + y_m * y_m * inv_2sy2
    prefactor = 1.0 / (2.0 * math.pi * sigma_x * sigma_y)
    r_lim = hbr_km

    def ray_integrand(theta: float) -> float:
        ct = math.cos(theta)
        st = math.sin(theta)
        a = ct * ct * inv_2sx2 + st * st * inv_2sy2
        b = x_m * ct * inv_2sx2 + y_m * st * inv_2sy2
        sqrt_a = math.sqrt(a)
        r_peak = b / a
        # Exponent at r=0 is -c0; at r=R is -a*R^2 + 2*b*R - c0; peak is b^2/a - c0
        e0 = -c0
        e_r = -a * r_lim * r_lim + 2.0 * b * r_lim - c0
        e_peak = (b * b) / a - c0

        # Part 1: (exp(e0) - exp(e_r)) / (2*a)
        p1 = (math.exp(e0) - math.exp(e_r)) / (2.0 * a)

        # Part 2: (b / a) * sqrt(pi / a) * exp(e_peak) * 0.5 * (erf(u2) - erf(u1))
        # where u1 = -sqrt_a * r_peak, u2 = sqrt_a * (r_lim - r_peak)
        u1 = -sqrt_a * r_peak
        u2 = sqrt_a * (r_lim - r_peak)
        if u1 >= 0.0:
            erfc_diff = erfc(u1) - erfc(u2)
        elif u2 <= 0.0:
            erfc_diff = erfc(-u2) - erfc(-u1)
        else:
            erfc_diff = erf(u2) - erf(u1)

        if e_peak > -700.0:
            p2 = (0.5 * _SQRT_PI * b / (a * sqrt_a)) * math.exp(e_peak) * float(erfc_diff)
        else:
            p2 = 0.0
        return prefactor * (p1 + p2)

    # Split at principal axes and miss azimuth so extreme aspect ratios never lose narrow peaks
    pts = [0.5 * math.pi, math.pi, 1.5 * math.pi]
    if x_m != 0.0 or y_m != 0.0:
        ang = math.atan2(y_m, x_m) % (2.0 * math.pi)
        if 0.0 < ang < 2.0 * math.pi:
            pts.append(ang)
    pts.sort()

    val, _ = quad(
        ray_integrand,
        0.0,
        2.0 * math.pi,
        points=pts,
        epsabs=0.0,
        epsrel=1e-11,
        limit=250,
    )
    return float(min(1.0, max(0.0, val)))


def compute_pc_2d_hall(
    x_m: float,
    y_m: float,
    sigma_x: float,
    sigma_y: float,
    hbr_km: float,
) -> float:
    """Hall / Patera exact 2D whitened-plane contour integral (NASA CARA ``Pc2D_Hall``).

    Maps the hard-body disk into the standardized isotropic Gaussian plane and applies
    Green's theorem around the resulting ellipse boundary, using the tail-safe exterior
    form when the origin lies outside the HBR disk to prevent deep-tail cancellation.
    """
    degenerate = _validate_principal_inputs(x_m, y_m, sigma_x, sigma_y, hbr_km)
    if degenerate is not None:
        return degenerate

    inv_sx = 1.0 / sigma_x
    inv_sy = 1.0 / sigma_y
    origin_outside = (x_m * x_m + y_m * y_m) > (hbr_km * hbr_km) * (1.0 + 1e-12)
    inv_2pi = 1.0 / (2.0 * math.pi)

    def contour_integrand(theta: float) -> float:
        ct = math.cos(theta)
        st = math.sin(theta)
        ux = (x_m + hbr_km * ct) * inv_sx
        uy = (y_m + hbr_km * st) * inv_sy
        dux = -hbr_km * st * inv_sx
        duy = hbr_km * ct * inv_sy
        rho2 = ux * ux + uy * uy
        cross = ux * duy - uy * dux
        if origin_outside:
            # Exterior contour: integral of cross/rho2 vanishes -> zero tail cancellation
            return -inv_2pi * (math.exp(-0.5 * rho2) / rho2) * cross
        if rho2 < 1e-12:
            return inv_2pi * 0.5 * cross
        return inv_2pi * (-math.expm1(-0.5 * rho2) / rho2) * cross

    pts = [0.5 * math.pi, math.pi, 1.5 * math.pi]
    if x_m != 0.0 or y_m != 0.0:
        ang = math.atan2(-y_m, -x_m) % (2.0 * math.pi)
        if 0.0 < ang < 2.0 * math.pi:
            pts.append(ang)
    pts.sort()

    val, _ = quad(
        contour_integrand,
        0.0,
        2.0 * math.pi,
        points=pts,
        epsabs=0.0,
        epsrel=1e-10,
        limit=250,
    )
    return float(min(1.0, max(0.0, val)))


def compute_pc_2d_serra(
    x_m: float,
    y_m: float,
    sigma_x: float,
    sigma_y: float,
    hbr_km: float,
    *,
    max_terms: int = 2000,
    tol: float = 1e-14,
) -> float:
    """Serra et al. (2016) exact D-finite Laplace power-series for 2D collision probability.

    Uses the 3-term non-negative recurrence from Serra, Arzelier, Joldes, Lasserre,
    Rondepierre & Salvy (JGCD 2016, Theorem 1) with Laplace shift ``p = 1 / (2 * sigma_min^2)``.
    All series coefficients are strictly non-negative, avoiding alternating-sign cancellation.
    """
    degenerate = _validate_principal_inputs(x_m, y_m, sigma_x, sigma_y, hbr_km)
    if degenerate is not None:
        return degenerate

    rust_val = rust_pc_2d_serra_principal(x_m, y_m, sigma_x, sigma_y, hbr_km)
    if rust_val is not None:
        return rust_val

    # Order axes so sig_max >= sig_min > 0
    if sigma_x >= sigma_y:
        a_m, b_m, sig_max, sig_min = x_m, y_m, sigma_x, sigma_y
    else:
        a_m, b_m, sig_max, sig_min = y_m, x_m, sigma_y, sigma_x

    # Choose Laplace shift p = 1 / (2 * sig_min^2) => u_min = 0, u_max in [0, 1)
    p = 0.5 / (sig_min * sig_min)
    z = p * hbr_km * hbr_km
    exponent_0 = -0.5 * ((a_m / sig_max) ** 2 + (b_m / sig_min) ** 2) - z

    # Guard against extreme exponent underflow/overflow when z is huge (R >> sig_min)
    if z > 500.0 or exponent_0 < -700.0:
        return compute_pc_2d_principal(x_m, y_m, sigma_x, sigma_y, hbr_km)

    ux = 1.0 - (sig_min * sig_min) / (sig_max * sig_max)
    wx = (a_m * a_m) / (4.0 * p * (sig_max**4))
    wy = (b_m * b_m) / (4.0 * p * (sig_min**4))

    # Pre-scale by (sig_min / sig_max) * exp(exponent_0)
    scale = (sig_min / sig_max) * math.exp(exponent_0)

    # 3-term recurrence for c_k (coefficients of H(t)):
    # (k+1) c_{k+1} = (2*k*ux + ux/2 + wx + wy)*c_k
    #                 - ux*((k-1)*ux + ux/2 + 2*wy)*c_{k-1}
    #                 + ux^2 * wy * c_{k-2}
    # Maintain term_k = c_k * z^(k+1) / (k+1)! via scaled recurrence to avoid overflow.
    c_m2 = 0.0
    c_m1 = 0.0
    c_k = 1.0
    c_cum = 1.0  # S_k = sum_{j=0}^k c_j (CDF Laplace factor 1/(1 - tau))
    z_pow_over_fact = z  # z^(k+1) / (k+1)! for k = 0
    series_sum = c_cum * z_pow_over_fact

    for k in range(max_terms):
        c_next = (
            (2.0 * k * ux + 0.5 * ux + wx + wy) * c_k
            - ux * ((k - 1.0) * ux + 0.5 * ux + 2.0 * wy) * c_m1
            + (ux * ux * wy) * c_m2
        ) / (k + 1.0)
        c_cum += c_next
        z_pow_over_fact *= z / (k + 2.0)
        term = c_cum * z_pow_over_fact
        if not math.isfinite(term):
            return compute_pc_2d_principal(x_m, y_m, sigma_x, sigma_y, hbr_km)
        series_sum += term
        if k >= 4 and abs(term) <= tol * max(abs(series_sum), 1e-300):
            break
        c_m2, c_m1, c_k = c_m1, c_k, c_next

    return float(min(1.0, max(0.0, scale * series_sum)))


def compute_pc_2d(
    rel_pos_km: ArrayLike,
    rel_vel_kms: ArrayLike,
    combined_cov_km2: ArrayLike,
    hbr_km: float,
    *,
    method: PcMethod = "foster",
) -> CollisionProbabilityResult:
    """Compute 2D collision probability in the conjunction B-plane using ``method``.

    Supported methods: ``"foster"`` (default), ``"chan"``, ``"elrod"``, ``"hall"``, ``"serra"``.
    """
    bplane = project_to_bplane(rel_pos_km, rel_vel_kms, combined_cov_km2)
    x_m, y_m = bplane.miss_principal_km
    sx = bplane.sigma_major_km
    sy = bplane.sigma_minor_km

    if method == "foster":
        pc = compute_pc_2d_principal(x_m, y_m, sx, sy, hbr_km)
    elif method == "chan":
        pc = compute_pc_2d_chan(x_m, y_m, sx, sy, hbr_km)
    elif method == "elrod":
        pc = compute_pc_2d_elrod(x_m, y_m, sx, sy, hbr_km)
    elif method == "hall":
        pc = compute_pc_2d_hall(x_m, y_m, sx, sy, hbr_km)
    elif method == "serra":
        pc = compute_pc_2d_serra(x_m, y_m, sx, sy, hbr_km)
    else:
        msg = f"Unsupported 2D Pc method: {method!r}"
        raise ValueError(msg)

    miss_km = float(np.linalg.norm(_as_vec3(rel_pos_km, "rel_pos_km")))
    return CollisionProbabilityResult(
        pc=pc,
        hbr_km=hbr_km,
        miss_distance_km=miss_km,
        bplane=bplane,
        method=method,
    )


def compute_pc_dilution_curve(
    rel_pos_km: ArrayLike,
    rel_vel_kms: ArrayLike,
    combined_cov_km2: ArrayLike,
    hbr_km: float,
    *,
    scales: Sequence[float] = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0),
    method: PcMethod = "foster",
) -> DilutionCurveResult:
    """Evaluate Pc(k * sigma) across covariance scale factors k to detect probability dilution."""
    if not scales:
        msg = "scales must be non-empty"
        raise ValueError(msg)
    cov_base = ensure_psd_covariance(combined_cov_km2, name="combined_cov_km2").matrix
    bplane = project_to_bplane(rel_pos_km, rel_vel_kms, cov_base)
    x_m, y_m = bplane.miss_principal_km

    def _eval(scale: float) -> float:
        if scale <= 0.0 or not math.isfinite(scale):
            msg = f"Covariance scale factor must be finite and > 0, got {scale}"
            raise ValueError(msg)
        sx = bplane.sigma_major_km * scale
        sy = bplane.sigma_minor_km * scale
        if method == "foster":
            return compute_pc_2d_principal(x_m, y_m, sx, sy, hbr_km)
        if method == "chan":
            return compute_pc_2d_chan(x_m, y_m, sx, sy, hbr_km)
        if method == "elrod":
            return compute_pc_2d_elrod(x_m, y_m, sx, sy, hbr_km)
        if method == "hall":
            return compute_pc_2d_hall(x_m, y_m, sx, sy, hbr_km)
        if method == "serra":
            return compute_pc_2d_serra(x_m, y_m, sx, sy, hbr_km)
        msg = f"Unsupported 2D Pc method: {method!r}"
        raise ValueError(msg)

    points = tuple((float(k), _eval(float(k))) for k in scales)
    nominal_pc = _eval(1.0)
    peak_scale, peak_pc = max(points, key=lambda pair: pair[1])
    # In the dilution regime, shrinking sigma (k < 1) increases Pc above nominal
    is_diluted = any(k < 1.0 and pc > nominal_pc * (1.0 + 1e-6) for k, pc in points)
    return DilutionCurveResult(
        points=points,
        peak_scale=peak_scale,
        peak_pc=peak_pc,
        nominal_pc=nominal_pc,
        is_diluted=is_diluted,
        method=method,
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
