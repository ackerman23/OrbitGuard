"""Impulsive Collision Avoidance Maneuver (CAM) optimizer & 'Should I Burn?' workflow (OG-50 / #90).

Upgrades circular CW approximations into an auditable operator decision engine:
- Yamanaka-Ankersen (2002) eccentric relative-motion STM (0 <= e < 1, smooth CW limit as e -> 0).
- Re-solved post-burn TCA, updated B-plane relative velocity, and Gates (1963) burn-execution
  covariance dispersion propagated to TCA.
- Single-burn & multi-burn minimum-Delta-v optimizer (scipy SLSQP) + Pareto Delta-v vs. Pc trade.
- Secondary/tertiary catalog re-screening via a BurnPerturbedPropagator wrapper ("don't dodge
  into another debris object").
- Go/No-Go commit deadline tied to ground-station pass windows + SHA-256 signed JSON audit briefing.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy.optimize import minimize

from orbitguard.models import OMMRecord, ScreeningConfig
from orbitguard.propagator import GridState, PairState, Propagator
from orbitguard.risk import compute_pc_2d, ensure_psd_covariance
from orbitguard.screening import screen_catalog

FloatArray = NDArray[np.float64]

MU_EARTH_KM3_S2: float = 398600.4418
DecisionStatus = Literal[
    "GO_BURN",
    "NO_BURN_BELOW_THRESHOLD",
    "HOLD_SECONDARY_CONFLICT",
    "NO_FEASIBLE_PASS",
    "INFEASIBLE",
]


def _norm_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


# ---------------------------------------------------------------------------
# Orbital Elements & Yamanaka-Ankersen (2002) Eccentric STM
# ---------------------------------------------------------------------------


def state_to_kepler_planar(
    r_km: Sequence[float],
    v_kms: Sequence[float],
    *,
    mu: float = MU_EARTH_KM3_S2,
) -> tuple[float, float, float, float]:
    """Extract (a_km, ecc, true_anomaly_rad, mean_motion_rad_s) from inertial (r, v)."""
    r_vec = np.asarray(r_km, dtype=np.float64).reshape(3)
    v_vec = np.asarray(v_kms, dtype=np.float64).reshape(3)
    r = float(np.linalg.norm(r_vec))
    v2 = float(np.dot(v_vec, v_vec))
    if r <= 0.0:
        msg = "Position vector norm must be positive"
        raise ValueError(msg)

    inv_a = 2.0 / r - v2 / mu
    if inv_a <= 0.0:
        msg = "Only bound elliptical orbits (a > 0) are supported by Yamanaka-Ankersen STM"
        raise ValueError(msg)
    a = 1.0 / inv_a
    n = math.sqrt(mu / (a * a * a))

    h_vec = np.cross(r_vec, v_vec)
    e_vec = np.cross(v_vec, h_vec) / mu - r_vec / r
    ecc = float(np.linalg.norm(e_vec))
    if ecc >= 0.99:
        msg = f"Eccentricity {ecc:.4f} is too close to parabolic for YA STM"
        raise ValueError(msg)

    if ecc < 1e-8:
        nu = 0.0
    else:
        cos_nu = max(-1.0, min(1.0, float(np.dot(e_vec, r_vec)) / (ecc * r)))
        nu = math.acos(cos_nu)
        if float(np.dot(r_vec, v_vec)) < 0.0:
            nu = 2.0 * math.pi - nu

    return a, ecc, nu, n


def _true_to_mean_anomaly(nu: float, ecc: float) -> float:
    if ecc < 1e-10:
        return nu
    half = math.sqrt((1.0 - ecc) / (1.0 + ecc))
    e_anom = 2.0 * math.atan2(half * math.sin(0.5 * nu), math.cos(0.5 * nu))
    return e_anom - ecc * math.sin(e_anom)


def _solve_kepler(mean_anom: float, ecc: float) -> float:
    m_wrapped = math.atan2(math.sin(mean_anom), math.cos(mean_anom))
    e_anom = m_wrapped if ecc < 0.8 else math.pi
    for _ in range(30):
        f = e_anom - ecc * math.sin(e_anom) - m_wrapped
        fp = 1.0 - ecc * math.cos(e_anom)
        step = f / fp
        e_anom -= step
        if abs(step) < 1e-13:
            break
    return e_anom


def _mean_to_true_anomaly(mean_anom: float, ecc: float) -> float:
    if ecc < 1e-10:
        return mean_anom
    e_anom = _solve_kepler(mean_anom, ecc)
    half = math.sqrt((1.0 + ecc) / (1.0 - ecc))
    return 2.0 * math.atan2(half * math.sin(0.5 * e_anom), math.cos(0.5 * e_anom))


def _cw_stm_ric(n: float, dt: float) -> FloatArray:
    """Exact Clohessy-Wiltshire 6x6 STM in RIC (km, km/s) for e = 0."""
    nt = n * dt
    c = math.cos(nt)
    s = math.sin(nt)
    phi = np.zeros((6, 6), dtype=np.float64)
    # Position rows (R, I, C)
    phi[0, 0] = 4.0 - 3.0 * c
    phi[0, 3] = s / n
    phi[0, 4] = 2.0 * (1.0 - c) / n

    phi[1, 0] = 6.0 * (s - nt)
    phi[1, 1] = 1.0
    phi[1, 3] = 2.0 * (c - 1.0) / n
    phi[1, 4] = (4.0 * s - 3.0 * nt) / n

    phi[2, 2] = c
    phi[2, 5] = s / n

    # Velocity rows (vR, vI, vC)
    phi[3, 0] = 3.0 * n * s
    phi[3, 3] = c
    phi[3, 4] = 2.0 * s

    phi[4, 0] = 6.0 * n * (c - 1.0)
    phi[4, 3] = -2.0 * s
    phi[4, 4] = 4.0 * c - 3.0

    phi[5, 2] = -n * s
    phi[5, 5] = c
    return phi


def yamanaka_ankersen_stm(
    a_km: float,
    ecc: float,
    nu_initial_rad: float,
    dt_s: float,
    *,
    mu: float = MU_EARTH_KM3_S2,
) -> FloatArray:
    """Compute the 6x6 Yamanaka-Ankersen (2002) relative-motion STM in RIC (km, km/s).

    Maps state perturbation [dR, dI, dC, dvR, dvI, dvC] at `nu_initial_rad` forward by `dt_s`.
    Smoothly reduces to exact Clohessy-Wiltshire when `ecc < 1e-6`.
    """
    if a_km <= 0.0:
        msg = "Semi-major axis a_km must be positive"
        raise ValueError(msg)
    if not (0.0 <= ecc < 0.99):
        msg = f"ecc must be in [0, 0.99), got {ecc}"
        raise ValueError(msg)

    n = math.sqrt(mu / (a_km**3))
    if abs(dt_s) < 1e-12:
        return np.eye(6, dtype=np.float64)
    if ecc < 1e-6:
        return _cw_stm_ric(n, dt_s)

    p = a_km * (1.0 - ecc * ecc)
    h = math.sqrt(mu * p)
    k2 = h / (p * p)  # h / p^2 = n / (1 - e^2)^(3/2)

    m0 = _true_to_mean_anomaly(nu_initial_rad, ecc)
    m1 = m0 + n * dt_s
    nu1 = _mean_to_true_anomaly(m1, ecc)

    def _ya_basis(nu: float, j_val: float) -> tuple[FloatArray, FloatArray]:
        """Return (Phi_bar(nu), scaling_T(nu)) in YA normalized coordinates."""
        rho = 1.0 + ecc * math.cos(nu)
        s = rho * math.sin(nu)
        c = rho * math.cos(nu)
        sp = math.cos(nu) + ecc * math.cos(2.0 * nu)
        cp = -(math.sin(nu) + ecc * math.sin(2.0 * nu))

        # In-plane normalized fundamental matrix (4x4): [x_bar, y_bar, x_bar', y_bar']
        # following Yamanaka & Ankersen (2002), JGCD Vol. 25, No. 1, Eqs. (38)-(47).
        # Columns correspond to integration constants (K1, K2, K3, K4).
        # Here x_bar = radial, y_bar = along-track, prime = d/d(nu).
        r2 = rho * rho
        phi_ip = np.array(
            [
                [s, c, 2.0 - 3.0 * ecc * s * j_val, 0.0],
                [
                    c * (1.0 + 1.0 / rho),
                    -s * (1.0 + 1.0 / rho),
                    -3.0 * r2 * j_val,
                    1.0,
                ],
                [sp, cp, -3.0 * ecc * (sp * j_val + s / r2), 0.0],
                [
                    -2.0 * s,
                    ecc - 2.0 * c,
                    -3.0 * (1.0 - 2.0 * ecc * s * j_val),
                    0.0,
                ],
            ],
            dtype=np.float64,
        )
        # Note: y_bar' = d(y_bar)/d(nu) satisfies the exact YA identity:
        #   col 0: d/dnu [c*(1+1/rho)] = cp*(1+1/rho) + c*(e*sin(nu)/rho^2)
        #   col 1: d/dnu [-s*(1+1/rho)] = -sp*(1+1/rho) - s*(e*sin(nu)/rho^2)
        #   col 2: d/dnu [-3*rho^2*J] = 6*e*rho*sin(nu)*J - 3
        # Using exact derivatives of rows 0 & 1 guarantees Phi_ip(nu0)^-1 * Phi_ip(nu0) = I
        # and exact consistency with d/dt = k2 * rho^2 * d/d(nu).
        drho_dnu = -ecc * math.sin(nu)
        inv_rho_p = -drho_dnu / r2
        phi_ip[3, 0] = cp * (1.0 + 1.0 / rho) + c * inv_rho_p
        phi_ip[3, 1] = -sp * (1.0 + 1.0 / rho) - s * inv_rho_p
        phi_ip[3, 2] = -6.0 * rho * drho_dnu * j_val - 3.0
        phi_ip[3, 3] = 0.0

        # Physical (dR, dI, dvR, dvI) <-> YA normalized (x_bar, y_bar, x_bar', y_bar'):
        #   r = p / rho,  dR = x_bar / rho * (1/k_scale) -> standard normalization:
        #   x_bar = rho * dR, y_bar = rho * dI  (with d/dt = k2 * rho^2 * d/dnu)
        #   dvR = d/dt(x_bar / rho) = k2 * (rho * x_bar' - drho_dnu * x_bar)
        #   dvI = d/dt(y_bar / rho) = k2 * (rho * y_bar' - drho_dnu * y_bar)
        # So [dR, dI, dvR, dvI]^T = T_phys(nu) @ [x_bar, y_bar, x_bar', y_bar']^T
        t_phys = np.array(
            [
                [1.0 / rho, 0.0, 0.0, 0.0],
                [0.0, 1.0 / rho, 0.0, 0.0],
                [-k2 * drho_dnu, 0.0, k2 * rho, 0.0],
                [0.0, -k2 * drho_dnu, 0.0, k2 * rho],
            ],
            dtype=np.float64,
        )
        return phi_ip, t_phys

    j_delta = k2 * dt_s
    phi0, t0 = _ya_basis(nu_initial_rad, 0.0)
    phi1, t1 = _ya_basis(nu1, j_delta)

    # Full in-plane 4x4 physical STM: T1 @ Phi1 @ Phi0^-1 @ T0^-1
    stm_ip = t1 @ phi1 @ np.linalg.solve(phi0, np.linalg.inv(t0))

    # Exact out-of-plane (cross-track C) 2x2 STM: z_bar = rho * dC obeys z_bar'' + z_bar = 0
    dnu = nu1 - nu_initial_rad
    rho0 = 1.0 + ecc * math.cos(nu_initial_rad)
    rho1 = 1.0 + ecc * math.cos(nu1)
    drho0 = -ecc * math.sin(nu_initial_rad)
    drho1 = -ecc * math.sin(nu1)
    cd = math.cos(dnu)
    sd = math.sin(dnu)
    phi_oop_bar = np.array([[cd, sd], [-sd, cd]], dtype=np.float64)
    t0_oop = np.array([[1.0 / rho0, 0.0], [-k2 * drho0, k2 * rho0]], dtype=np.float64)
    t1_oop = np.array([[1.0 / rho1, 0.0], [-k2 * drho1, k2 * rho1]], dtype=np.float64)
    stm_oop = t1_oop @ phi_oop_bar @ np.linalg.inv(t0_oop)

    # Assemble 6x6 STM in [R, I, C, vR, vI, vC] order
    stm = np.zeros((6, 6), dtype=np.float64)
    ip_idx = [0, 1, 3, 4]
    for r_i, dst_r in enumerate(ip_idx):
        for c_i, dst_c in enumerate(ip_idx):
            stm[dst_r, dst_c] = stm_ip[r_i, c_i]
    oop_idx = [2, 5]
    for r_i, dst_r in enumerate(oop_idx):
        for c_i, dst_c in enumerate(oop_idx):
            stm[dst_r, dst_c] = stm_oop[r_i, c_i]
    return stm


# ---------------------------------------------------------------------------
# Gates (1963) Execution Error Model & Post-Burn Encounter Evaluation
# ---------------------------------------------------------------------------


class GatesModel(BaseModel):
    """Gates (1963) impulsive maneuver execution-error covariance parameters."""

    model_config = ConfigDict(allow_inf_nan=False)

    sigma_mag_fixed_ms: float = Field(default=0.005, ge=0.0)
    sigma_mag_prop: float = Field(default=0.02, ge=0.0)
    sigma_point_fixed_ms: float = Field(default=0.002, ge=0.0)
    sigma_point_prop_rad: float = Field(default=0.01, ge=0.0)


def gates_execution_covariance_kms2(
    dv_ric_ms: Sequence[float],
    gates: GatesModel | None = None,
) -> FloatArray:
    """Return 3x3 velocity covariance (km^2/s^2) in RIC at burn epoch using Gates (1963)."""
    g = gates or GatesModel()
    dv = np.asarray(dv_ric_ms, dtype=np.float64).reshape(3)
    dv_norm = float(np.linalg.norm(dv))
    if dv_norm <= 1e-12:
        return np.zeros((3, 3), dtype=np.float64)

    u = dv / dv_norm
    var_par_ms2 = g.sigma_mag_fixed_ms**2 + (g.sigma_mag_prop * dv_norm) ** 2
    var_perp_ms2 = g.sigma_point_fixed_ms**2 + (g.sigma_point_prop_rad * dv_norm) ** 2

    uu = np.outer(u, u)
    cov_ms2 = var_par_ms2 * uu + var_perp_ms2 * (np.eye(3, dtype=np.float64) - uu)
    return cov_ms2 * 1e-6  # (m/s)^2 -> (km/s)^2


class BurnCommand(BaseModel):
    """Single impulsive maneuver command in primary RIC frame."""

    model_config = ConfigDict(allow_inf_nan=False)

    lead_time_s: float = Field(gt=0.0)
    dv_ric_ms: tuple[float, float, float]
    burn_epoch_utc: datetime | None = None

    @property
    def dv_norm_ms(self) -> float:
        return math.hypot(*self.dv_ric_ms)


class PostBurnEvaluation(BaseModel):
    """Result of evaluating one or more impulsive burns on a conjunction."""

    model_config = ConfigDict(allow_inf_nan=False)

    burns: list[BurnCommand]
    total_dv_ms: float = Field(ge=0.0)
    nominal_miss_km: float = Field(ge=0.0)
    post_burn_miss_km: float = Field(ge=0.0)
    nominal_pc: float = Field(ge=0.0, le=1.0)
    post_burn_pc: float = Field(ge=0.0, le=1.0)
    tca_shift_s: float
    post_burn_tca_utc: datetime | None = None
    post_burn_rel_pos_ric_km: tuple[float, float, float]
    post_burn_rel_vel_ric_kms: tuple[float, float, float]
    primary_shift_ric_km: tuple[float, float, float]
    gates_cov_trace_km2: float = Field(ge=0.0)
    combined_cov_post_km2: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]


def evaluate_impulsive_burn(
    rel_pos_ric_km: Sequence[float],
    rel_vel_ric_kms: Sequence[float],
    combined_cov_ric_km2: Sequence[Sequence[float]] | FloatArray,
    burns: Sequence[BurnCommand],
    *,
    a_km: float = 6800.0,
    ecc: float = 0.001,
    nu_tca_rad: float = 0.0,
    hbr_km: float = 0.02,
    tca_utc: datetime | None = None,
    gates: GatesModel | None = None,
) -> PostBurnEvaluation:
    """Evaluate single or multi-burn CAM with YA STM, re-solved TCA, and Gates dispersion."""
    r_base = np.asarray(rel_pos_ric_km, dtype=np.float64).reshape(3)
    v_base = np.asarray(rel_vel_ric_kms, dtype=np.float64).reshape(3)
    cov_base = ensure_psd_covariance(
        np.asarray(combined_cov_ric_km2, dtype=np.float64).reshape(3, 3)
    ).matrix
    n = math.sqrt(MU_EARTH_KM3_S2 / (a_km**3))
    m_tca = _true_to_mean_anomaly(nu_tca_rad, ecc)
    g = gates or GatesModel()

    nom_pc = compute_pc_2d(r_base, v_base, cov_base, hbr_km=hbr_km, method="serra").pc

    def _propagate_all(extra_dt_s: float) -> tuple[FloatArray, FloatArray, FloatArray]:
        dr_tot = np.zeros(3, dtype=np.float64)
        dv_tot = np.zeros(3, dtype=np.float64)
        cov_gates = np.zeros((3, 3), dtype=np.float64)
        for b in burns:
            nu_b = _mean_to_true_anomaly(m_tca - n * b.lead_time_s, ecc)
            phi = yamanaka_ankersen_stm(a_km, ecc, nu_b, b.lead_time_s + extra_dt_s)
            phi_rv = phi[:3, 3:6]
            phi_vv = phi[3:6, 3:6]
            dv_kms = np.asarray(b.dv_ric_ms, dtype=np.float64) * 1e-3
            dr_tot += phi_rv @ dv_kms
            dv_tot += phi_vv @ dv_kms
            c_dv = gates_execution_covariance_kms2(b.dv_ric_ms, g)
            cov_gates += phi_rv @ c_dv @ phi_rv.T
        return dr_tot, dv_tot, cov_gates

    # Pass 1: propagate to nominal TCA, then solve exact rectilinear TCA shift
    dr0, dv0, _ = _propagate_all(0.0)
    r_at_nom = r_base - dr0
    v_post = v_base - dv0
    v2 = float(np.dot(v_post, v_post))
    dt_tca = -float(np.dot(r_at_nom, v_post)) / v2 if v2 > 1e-12 else 0.0
    # Clamp extreme shift to half an orbit for numerical hygiene
    max_shift = math.pi / n
    dt_tca = max(-max_shift, min(max_shift, dt_tca))

    # Pass 2: re-evaluate YA STM & Gates dispersion at the shifted TCA
    dr_final, dv_final, cov_gates = _propagate_all(dt_tca)
    v_final = v_base - dv_final
    r_final = r_base + v_base * dt_tca - dr_final
    # Project residual along-velocity component out for exact closest approach
    v_f2 = float(np.dot(v_final, v_final))
    if v_f2 > 1e-12:
        dt_corr = -float(np.dot(r_final, v_final)) / v_f2
        dt_tca += dt_corr
        r_final = r_final + v_final * dt_corr

    cov_post = ensure_psd_covariance(cov_base + cov_gates).matrix
    post_pc = compute_pc_2d(r_final, v_final, cov_post, hbr_km=hbr_km, method="serra").pc

    resolved_burns = [
        b.model_copy(
            update={
                "burn_epoch_utc": (
                    _norm_utc(tca_utc) - timedelta(seconds=b.lead_time_s)
                    if tca_utc is not None
                    else b.burn_epoch_utc
                )
            }
        )
        for b in burns
    ]
    post_tca = (_norm_utc(tca_utc) + timedelta(seconds=dt_tca)) if tca_utc is not None else None
    cov_tuple = (
        (float(cov_post[0, 0]), float(cov_post[0, 1]), float(cov_post[0, 2])),
        (float(cov_post[1, 0]), float(cov_post[1, 1]), float(cov_post[1, 2])),
        (float(cov_post[2, 0]), float(cov_post[2, 1]), float(cov_post[2, 2])),
    )
    return PostBurnEvaluation(
        burns=resolved_burns,
        total_dv_ms=sum(b.dv_norm_ms for b in resolved_burns),
        nominal_miss_km=float(np.linalg.norm(r_base)),
        post_burn_miss_km=float(np.linalg.norm(r_final)),
        nominal_pc=nom_pc,
        post_burn_pc=post_pc,
        tca_shift_s=dt_tca,
        post_burn_tca_utc=post_tca,
        post_burn_rel_pos_ric_km=(float(r_final[0]), float(r_final[1]), float(r_final[2])),
        post_burn_rel_vel_ric_kms=(float(v_final[0]), float(v_final[1]), float(v_final[2])),
        primary_shift_ric_km=(float(dr_final[0]), float(dr_final[1]), float(dr_final[2])),
        gates_cov_trace_km2=float(np.trace(cov_gates)),
        combined_cov_post_km2=cov_tuple,
    )


# ---------------------------------------------------------------------------
# Single-Burn & Multi-Burn Minimum-Delta-v Optimizer (SLSQP) + Pareto Trade
# ---------------------------------------------------------------------------


class CamConstraints(BaseModel):
    """Operational constraints for CAM optimization."""

    model_config = ConfigDict(allow_inf_nan=False)

    pc_req: float = Field(default=1e-5, gt=0.0, le=1.0)
    min_miss_km: float = Field(default=0.0, ge=0.0)
    max_dv_ms: float = Field(default=5.0, gt=0.0)
    max_radial_shift_km: float | None = Field(default=None, gt=0.0)
    in_track_only: bool = False


class CamOptimizationResult(BaseModel):
    """Result of minimum-Delta-v CAM optimization."""

    model_config = ConfigDict(allow_inf_nan=False)

    feasible: bool
    message: str
    evaluation: PostBurnEvaluation


def optimize_cam(
    rel_pos_ric_km: Sequence[float],
    rel_vel_ric_kms: Sequence[float],
    combined_cov_ric_km2: Sequence[Sequence[float]] | FloatArray,
    *,
    lead_times_s: Sequence[float] = (2700.0,),
    a_km: float = 6800.0,
    ecc: float = 0.001,
    nu_tca_rad: float = 0.0,
    hbr_km: float = 0.02,
    tca_utc: datetime | None = None,
    constraints: CamConstraints | None = None,
    gates: GatesModel | None = None,
) -> CamOptimizationResult:
    """Solve single-burn or multi-burn minimum-Delta-v CAM via scipy SLSQP."""
    if not lead_times_s:
        msg = "lead_times_s must contain at least one burn lead time"
        raise ValueError(msg)
    con = constraints or CamConstraints()
    k_burns = len(lead_times_s)

    def _vec_to_burns(x: FloatArray) -> list[BurnCommand]:
        out: list[BurnCommand] = []
        if con.in_track_only:
            for i, lt in enumerate(lead_times_s):
                out.append(BurnCommand(lead_time_s=float(lt), dv_ric_ms=(0.0, float(x[i]), 0.0)))
        else:
            for i, lt in enumerate(lead_times_s):
                out.append(
                    BurnCommand(
                        lead_time_s=float(lt),
                        dv_ric_ms=(float(x[3 * i]), float(x[3 * i + 1]), float(x[3 * i + 2])),
                    )
                )
        return out

    # Quick check: if zero burn already satisfies constraints, return 0 Delta-v!
    zero_eval = evaluate_impulsive_burn(
        rel_pos_ric_km,
        rel_vel_ric_kms,
        combined_cov_ric_km2,
        [BurnCommand(lead_time_s=float(lt), dv_ric_ms=(0.0, 0.0, 0.0)) for lt in lead_times_s],
        a_km=a_km,
        ecc=ecc,
        nu_tca_rad=nu_tca_rad,
        hbr_km=hbr_km,
        tca_utc=tca_utc,
        gates=gates,
    )
    if zero_eval.post_burn_pc <= con.pc_req and zero_eval.post_burn_miss_km >= con.min_miss_km:
        return CamOptimizationResult(
            feasible=True,
            message="Nominal trajectory already satisfies Pc and miss-distance limits.",
            evaluation=zero_eval,
        )

    dim = k_burns if con.in_track_only else 3 * k_burns
    log_pc_req = math.log10(max(con.pc_req, 1e-30))

    def _objective(x: FloatArray) -> float:
        if con.in_track_only:
            return float(np.sum(np.sqrt(x * x + 1e-10)))
        reshaped = x.reshape(k_burns, 3)
        return float(np.sum(np.sqrt(np.sum(reshaped * reshaped, axis=1) + 1e-10)))

    last_x: FloatArray | None = None
    last_ev: PostBurnEvaluation | None = None

    def _eval_cached(x: FloatArray) -> PostBurnEvaluation:
        nonlocal last_x, last_ev
        x_arr = np.asarray(x, dtype=np.float64)
        if last_x is not None and last_ev is not None and np.array_equal(x_arr, last_x):
            return last_ev
        ev = evaluate_impulsive_burn(
            rel_pos_ric_km,
            rel_vel_ric_kms,
            combined_cov_ric_km2,
            _vec_to_burns(x_arr),
            a_km=a_km,
            ecc=ecc,
            nu_tca_rad=nu_tca_rad,
            hbr_km=hbr_km,
            tca_utc=tca_utc,
            gates=gates,
        )
        last_x = x_arr.copy()
        last_ev = ev
        return ev

    ineq_constraints: list[dict[str, object]] = [
        {
            "type": "ineq",
            "fun": lambda x: log_pc_req - math.log10(max(_eval_cached(x).post_burn_pc, 1e-30)),
        },
        {
            "type": "ineq",
            "fun": lambda x: con.max_dv_ms - _objective(x),
        },
    ]
    if con.min_miss_km > 0.0:
        ineq_constraints.append(
            {
                "type": "ineq",
                "fun": lambda x: _eval_cached(x).post_burn_miss_km - con.min_miss_km,
            }
        )
    if con.max_radial_shift_km is not None:
        max_r = con.max_radial_shift_km
        ineq_constraints.append(
            {
                "type": "ineq",
                "fun": lambda x: max_r - abs(_eval_cached(x).primary_shift_ric_km[0]),
            }
        )

    bounds = [(-con.max_dv_ms, con.max_dv_ms)] * dim

    # Multi-start seeds: prograde, retrograde, plus radial/crosstrack when 3-axis
    seeds: list[FloatArray] = []
    init_mag = min(0.25, con.max_dv_ms * 0.25)
    if con.in_track_only:
        seeds.append(np.full(dim, init_mag, dtype=np.float64))
        seeds.append(np.full(dim, -init_mag, dtype=np.float64))
    else:
        for axis_idx, sign in ((1, 1.0), (1, -1.0), (0, 1.0), (2, 1.0)):
            s = np.zeros(dim, dtype=np.float64)
            s[axis_idx] = sign * init_mag
            seeds.append(s)

    best_eval: PostBurnEvaluation | None = None
    best_feasible = False
    best_msg = "Optimization did not converge to a feasible burn."

    for x0 in seeds:
        res = minimize(
            _objective,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=ineq_constraints,
            options={"maxiter": 80, "ftol": 1e-6},
        )
        ev = _eval_cached(np.asarray(res.x, dtype=np.float64))
        is_ok = (
            ev.post_burn_pc <= con.pc_req * 1.02
            and ev.post_burn_miss_km >= con.min_miss_km - 1e-6
            and ev.total_dv_ms <= con.max_dv_ms + 1e-6
            and (
                con.max_radial_shift_km is None
                or abs(ev.primary_shift_ric_km[0]) <= con.max_radial_shift_km + 1e-6
            )
        )
        if is_ok and (
            not best_feasible or (best_eval is not None and ev.total_dv_ms < best_eval.total_dv_ms)
        ):
            best_eval = ev
            best_feasible = True
            best_msg = f"Converged ({res.message})"
        elif not best_feasible and (best_eval is None or ev.post_burn_pc < best_eval.post_burn_pc):
            best_eval = ev
            best_msg = f"Infeasible ({res.message})"

    if best_eval is None:
        msg = "CAM optimization produced no candidate evaluations"
        raise RuntimeError(msg)
    return CamOptimizationResult(
        feasible=best_feasible,
        message=best_msg,
        evaluation=best_eval,
    )


class ParetoPoint(BaseModel):
    """Single point on the Delta-v vs. Pc Pareto frontier."""

    model_config = ConfigDict(allow_inf_nan=False)

    target_pc: float
    feasible: bool
    total_dv_ms: float
    post_burn_pc: float
    post_burn_miss_km: float
    tca_shift_s: float


def compute_cam_pareto(
    rel_pos_ric_km: Sequence[float],
    rel_vel_ric_kms: Sequence[float],
    combined_cov_ric_km2: Sequence[Sequence[float]] | FloatArray,
    *,
    target_pcs: Sequence[float] = (1e-4, 3e-5, 1e-5, 3e-6, 1e-6),
    lead_times_s: Sequence[float] = (2700.0,),
    a_km: float = 6800.0,
    ecc: float = 0.001,
    nu_tca_rad: float = 0.0,
    hbr_km: float = 0.02,
    max_dv_ms: float = 5.0,
    gates: GatesModel | None = None,
) -> list[ParetoPoint]:
    """Sweep target Pc thresholds to build a Delta-v vs. Pc Pareto tradespace."""
    points: list[ParetoPoint] = []
    for target in target_pcs:
        opt = optimize_cam(
            rel_pos_ric_km,
            rel_vel_ric_kms,
            combined_cov_ric_km2,
            lead_times_s=lead_times_s,
            a_km=a_km,
            ecc=ecc,
            nu_tca_rad=nu_tca_rad,
            hbr_km=hbr_km,
            constraints=CamConstraints(pc_req=float(target), max_dv_ms=max_dv_ms),
            gates=gates,
        )
        points.append(
            ParetoPoint(
                target_pc=float(target),
                feasible=opt.feasible,
                total_dv_ms=opt.evaluation.total_dv_ms,
                post_burn_pc=opt.evaluation.post_burn_pc,
                post_burn_miss_km=opt.evaluation.post_burn_miss_km,
                tca_shift_s=opt.evaluation.tca_shift_s,
            )
        )
    return points


# ---------------------------------------------------------------------------
# Secondary / Tertiary Conjunction Re-Screening ("Don't Dodge Into Debris")
# ---------------------------------------------------------------------------


def _ric_basis_from_rv(r_km: FloatArray, v_kms: FloatArray) -> FloatArray:
    """Return 3x3 matrix Q whose columns are [R_hat, I_hat, C_hat] in inertial frame."""
    r_hat = r_km / float(np.linalg.norm(r_km))
    h = np.cross(r_km, v_kms)
    c_hat = h / float(np.linalg.norm(h))
    i_hat = np.cross(c_hat, r_hat)
    return np.column_stack((r_hat, i_hat, c_hat))


def _apply_ric_perturbation(
    r_ref: FloatArray,
    v_ref: FloatArray,
    dr_ric: FloatArray,
    dv_ric: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Rotate RIC (dr, dv) to inertial frame including transport theorem omega_ric x dr_ric."""
    q = _ric_basis_from_rv(r_ref, v_ref)
    r_norm_sq = float(np.dot(r_ref, r_ref))
    h_norm = float(np.linalg.norm(np.cross(r_ref, v_ref)))
    omega_ric = np.array([0.0, 0.0, h_norm / r_norm_sq], dtype=np.float64)
    dv_inertial_ric = dv_ric + np.cross(omega_ric, dr_ric)
    return r_ref + q @ dr_ric, v_ref + q @ dv_inertial_ric


class BurnPerturbedPropagator:
    """Propagator wrapper applying impulsive YA burn perturbations to one primary object."""

    def __init__(
        self,
        base: Propagator,
        *,
        primary_index: int,
        burns: Sequence[BurnCommand],
        burn_reference_utc: datetime,
        a_km: float,
        ecc: float,
        nu_ref_rad: float = 0.0,
    ) -> None:
        self._base = base
        self._primary_index = primary_index
        self._burns = list(burns)
        self._ref_utc = _norm_utc(burn_reference_utc)
        self._a_km = float(a_km)
        self._ecc = float(ecc)
        self._nu_ref = float(nu_ref_rad)
        self._n = math.sqrt(MU_EARTH_KM3_S2 / (self._a_km**3))
        self._m_ref = _true_to_mean_anomaly(self._nu_ref, self._ecc)

    @property
    def num_objects(self) -> int:
        return self._base.num_objects

    def _perturbation_ric_at(self, epoch_utc: datetime) -> tuple[FloatArray, FloatArray]:
        dr = np.zeros(3, dtype=np.float64)
        dv = np.zeros(3, dtype=np.float64)
        for b in self._burns:
            b_epoch = (
                _norm_utc(b.burn_epoch_utc)
                if b.burn_epoch_utc is not None
                else (self._ref_utc - timedelta(seconds=b.lead_time_s))
            )
            dt_after_burn = (epoch_utc - b_epoch).total_seconds()
            if dt_after_burn <= 0.0:
                continue
            lead_from_ref = (self._ref_utc - b_epoch).total_seconds()
            nu_b = _mean_to_true_anomaly(self._m_ref - self._n * lead_from_ref, self._ecc)
            phi = yamanaka_ankersen_stm(self._a_km, self._ecc, nu_b, dt_after_burn)
            dv_kms = np.asarray(b.dv_ric_ms, dtype=np.float64) * 1e-3
            dr += phi[:3, 3:6] @ dv_kms
            dv += phi[3:6, 3:6] @ dv_kms
        return dr, dv

    def propagate_grid(self, t0: datetime, offsets_s: FloatArray) -> GridState:
        grid = self._base.propagate_grid(t0, offsets_s)
        r_out = grid.r.copy()
        v_out = grid.v.copy()
        p = self._primary_index
        t0_utc = _norm_utc(t0)
        for j, off in enumerate(offsets_s):
            if grid.errors[p, j] != 0:
                continue
            dr_ric, dv_ric = self._perturbation_ric_at(t0_utc + timedelta(seconds=float(off)))
            if float(np.dot(dr_ric, dr_ric)) == 0.0 and float(np.dot(dv_ric, dv_ric)) == 0.0:
                continue
            r_out[p, j], v_out[p, j] = _apply_ric_perturbation(
                r_out[p, j], v_out[p, j], dr_ric, dv_ric
            )
        return GridState(r=r_out, v=v_out, errors=grid.errors)

    def propagate_pair(
        self,
        idx_a: int,
        idx_b: int,
        t0: datetime,
        offset_s: float,
    ) -> PairState:
        ps = self._base.propagate_pair(idx_a, idx_b, t0, offset_s)
        if idx_a != self._primary_index and idx_b != self._primary_index:
            return ps
        epoch = _norm_utc(t0) + timedelta(seconds=float(offset_s))
        dr_ric, dv_ric = self._perturbation_ric_at(epoch)
        if float(np.dot(dr_ric, dr_ric)) == 0.0 and float(np.dot(dv_ric, dv_ric)) == 0.0:
            return ps
        r_a, v_a, r_b, v_b = ps.r_a.copy(), ps.v_a.copy(), ps.r_b.copy(), ps.v_b.copy()
        if idx_a == self._primary_index and ps.err_a == 0:
            r_a, v_a = _apply_ric_perturbation(r_a, v_a, dr_ric, dv_ric)
        if idx_b == self._primary_index and ps.err_b == 0:
            r_b, v_b = _apply_ric_perturbation(r_b, v_b, dr_ric, dv_ric)
        return PairState(r_a=r_a, v_a=v_a, r_b=r_b, v_b=v_b, err_a=ps.err_a, err_b=ps.err_b)


class SecondaryEncounterWarning(BaseModel):
    """Newly created or persisting < threshold_km encounter found during post-burn re-screening."""

    model_config = ConfigDict(allow_inf_nan=False)

    secondary_index: int
    secondary_designator: str
    secondary_name: str
    tca_utc: datetime
    miss_distance_km: float = Field(ge=0.0)
    relative_speed_kms: float = Field(ge=0.0)

    @field_validator("tca_utc", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _norm_utc(value)


def rescreen_post_burn_catalog(
    propagator: Propagator,
    *,
    primary_index: int,
    burns: Sequence[BurnCommand],
    tca_utc: datetime,
    window_end_utc: datetime,
    a_km: float,
    ecc: float = 0.001,
    nu_tca_rad: float = 0.0,
    threshold_km: float = 5.0,
    coarse_step_s: float = 30.0,
    records: Sequence[OMMRecord] | None = None,
    ignore_secondary_index: int | None = None,
    ignore_tca_window_s: float = 120.0,
) -> list[SecondaryEncounterWarning]:
    """Re-screen the post-burn primary trajectory against the catalog for < 5 km secondary hits."""
    tca_u = _norm_utc(tca_utc)
    earliest_burn = min(
        (
            _norm_utc(b.burn_epoch_utc)
            if b.burn_epoch_utc is not None
            else (tca_u - timedelta(seconds=b.lead_time_s))
        )
        for b in burns
    )
    t_end = _norm_utc(window_end_utc)
    if t_end <= earliest_burn:
        msg = "window_end_utc must be strictly after the earliest burn epoch"
        raise ValueError(msg)

    perturbed = BurnPerturbedPropagator(
        propagator,
        primary_index=primary_index,
        burns=burns,
        burn_reference_utc=tca_u,
        a_km=a_km,
        ecc=ecc,
        nu_ref_rad=nu_tca_rad,
    )
    cfg = ScreeningConfig(
        t_start=earliest_burn,
        t_end=t_end,
        coarse_step_s=coarse_step_s,
        threshold_km=threshold_km,
    )
    res = screen_catalog(
        perturbed,
        cfg,
        records=None,
        primary_indices=(primary_index,),
    )
    warnings: list[SecondaryEncounterWarning] = []
    for enc in res.encounters:
        other_idx = enc.idx_b if enc.idx_a == primary_index else enc.idx_a
        if (
            ignore_secondary_index is not None
            and other_idx == ignore_secondary_index
            and abs((enc.tca_utc - tca_u).total_seconds()) <= ignore_tca_window_s
        ):
            continue
        desig = records[other_idx].NORAD_CAT_ID if records is not None else str(other_idx)
        name = records[other_idx].OBJECT_NAME if records is not None else f"OBJ-{other_idx}"
        warnings.append(
            SecondaryEncounterWarning(
                secondary_index=other_idx,
                secondary_designator=desig,
                secondary_name=name,
                tca_utc=enc.tca_utc,
                miss_distance_km=enc.miss_distance_km,
                relative_speed_kms=enc.relative_speed_kms,
            )
        )
    warnings.sort(key=lambda w: (w.miss_distance_km, w.tca_utc))
    return warnings


# ---------------------------------------------------------------------------
# End-to-End 'Should I Burn?' Workflow & Signed Audit Briefing
# ---------------------------------------------------------------------------


class GroundPassWindow(BaseModel):
    """Ground-station uplink contact window for Go/No-Go command upload."""

    model_config = ConfigDict(allow_inf_nan=False)

    station_name: str = Field(min_length=1)
    aos_utc: datetime
    los_utc: datetime

    @field_validator("aos_utc", "los_utc", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _norm_utc(value)


class CamDecisionBriefing(BaseModel):
    """SHA-256 signed 'Should I Burn?' operator decision audit briefing."""

    model_config = ConfigDict(allow_inf_nan=False)

    SCHEMA_VERSION: Literal["orbitguard-cam-briefing-v1"] = "orbitguard-cam-briefing-v1"
    GENERATED_UTC: datetime
    DECISION: DecisionStatus
    RATIONALE: str
    CONJUNCTION_EVENT_ID: str | None = None
    OPTIMIZATION: CamOptimizationResult
    PARETO_TRADESPACE: list[ParetoPoint] = Field(default_factory=list)
    SECONDARY_WARNINGS: list[SecondaryEncounterWarning] = Field(default_factory=list)
    COMMIT_PASS: GroundPassWindow | None = None
    COMMIT_DEADLINE_UTC: datetime | None = None
    BRIEFING_SHA256: str = ""

    @field_validator("GENERATED_UTC", "COMMIT_DEADLINE_UTC", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime | None) -> datetime | None:
        return _norm_utc(value) if value is not None else None


def evaluate_should_i_burn(
    rel_pos_ric_km: Sequence[float],
    rel_vel_ric_kms: Sequence[float],
    combined_cov_ric_km2: Sequence[Sequence[float]] | FloatArray,
    *,
    tca_utc: datetime,
    lead_times_s: Sequence[float] = (2700.0,),
    a_km: float = 6800.0,
    ecc: float = 0.001,
    nu_tca_rad: float = 0.0,
    hbr_km: float = 0.02,
    constraints: CamConstraints | None = None,
    gates: GatesModel | None = None,
    ground_passes: Sequence[GroundPassWindow] = (),
    command_prep_minutes: float = 30.0,
    secondary_warnings: Sequence[SecondaryEncounterWarning] = (),
    include_pareto: bool = True,
    event_id: str | None = None,
    generated_utc: datetime | None = None,
) -> CamDecisionBriefing:
    """Run the end-to-end 'Should I Burn?' decision workflow and sign the audit briefing."""
    con = constraints or CamConstraints()
    tca_u = _norm_utc(tca_utc)
    gen_u = _norm_utc(generated_utc) if generated_utc is not None else datetime.now(UTC)

    opt = optimize_cam(
        rel_pos_ric_km,
        rel_vel_ric_kms,
        combined_cov_ric_km2,
        lead_times_s=lead_times_s,
        a_km=a_km,
        ecc=ecc,
        nu_tca_rad=nu_tca_rad,
        hbr_km=hbr_km,
        tca_utc=tca_u,
        constraints=con,
        gates=gates,
    )
    pareto = (
        compute_cam_pareto(
            rel_pos_ric_km,
            rel_vel_ric_kms,
            combined_cov_ric_km2,
            lead_times_s=lead_times_s,
            a_km=a_km,
            ecc=ecc,
            nu_tca_rad=nu_tca_rad,
            hbr_km=hbr_km,
            max_dv_ms=con.max_dv_ms,
            gates=gates,
        )
        if include_pareto
        else []
    )

    earliest_burn_utc = min(
        (b.burn_epoch_utc or (tca_u - timedelta(seconds=b.lead_time_s)))
        for b in opt.evaluation.burns
    )
    deadline_utc = earliest_burn_utc - timedelta(minutes=command_prep_minutes)

    feasible_passes = [p for p in ground_passes if p.los_utc <= deadline_utc]
    commit_pass = max(feasible_passes, key=lambda p: p.los_utc) if feasible_passes else None

    if opt.evaluation.total_dv_ms <= 1e-9 and opt.feasible:
        decision: DecisionStatus = "NO_BURN_BELOW_THRESHOLD"
        rationale = (
            f"Nominal Pc ({opt.evaluation.nominal_pc:.2e}) is already below "
            f"target ({con.pc_req:.2e}); no maneuver required."
        )
    elif not opt.feasible:
        decision = "INFEASIBLE"
        rationale = f"No feasible burn within max_dv={con.max_dv_ms:.2f} m/s ({opt.message})."
    elif secondary_warnings:
        decision = "HOLD_SECONDARY_CONFLICT"
        worst = min(secondary_warnings, key=lambda w: w.miss_distance_km)
        rationale = (
            f"Proposed {opt.evaluation.total_dv_ms:.3f} m/s burn creates {len(secondary_warnings)} "
            f"secondary encounter(s), closest {worst.miss_distance_km:.2f} km vs "
            f"{worst.secondary_name} ({worst.secondary_designator}). Re-plan lead time or axis."
        )
    elif ground_passes and commit_pass is None:
        decision = "NO_FEASIBLE_PASS"
        rationale = (
            f"No ground-station pass finishes before commit deadline "
            f"{deadline_utc.strftime('%Y-%m-%dT%H:%M:%SZ')}."
        )
    else:
        decision = "GO_BURN"
        pass_note = (
            f" Commit via {commit_pass.station_name} before "
            f"{commit_pass.los_utc.strftime('%Y-%m-%dT%H:%M:%SZ')}."
            if commit_pass is not None
            else ""
        )
        rationale = (
            f"Execute {opt.evaluation.total_dv_ms:.3f} m/s burn: Pc drops "
            f"{opt.evaluation.nominal_pc:.2e} -> {opt.evaluation.post_burn_pc:.2e}, "
            f"miss {opt.evaluation.nominal_miss_km:.3f} km -> "
            f"{opt.evaluation.post_burn_miss_km:.3f} km.{pass_note}"
        )

    briefing = CamDecisionBriefing(
        GENERATED_UTC=gen_u,
        DECISION=decision,
        RATIONALE=rationale,
        CONJUNCTION_EVENT_ID=event_id,
        OPTIMIZATION=opt,
        PARETO_TRADESPACE=pareto,
        SECONDARY_WARNINGS=list(secondary_warnings),
        COMMIT_PASS=commit_pass,
        COMMIT_DEADLINE_UTC=deadline_utc,
        BRIEFING_SHA256="",
    )
    canonical = json.dumps(
        briefing.model_dump(mode="json", exclude={"BRIEFING_SHA256"}),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return briefing.model_copy(update={"BRIEFING_SHA256": hashlib.sha256(canonical).hexdigest()})


# ---------------------------------------------------------------------------
# Continuous Low-Thrust EP & Propellantless Differential-Drag CAM (OG-54 / #94)
# ---------------------------------------------------------------------------


class LowThrustConfig(BaseModel):
    """Electric propulsion low-thrust arc configuration with eclipse shutdowns."""

    model_config = ConfigDict(allow_inf_nan=False)

    max_accel_ms2: float = Field(default=5e-4, gt=0.0)
    arc_duration_s: float = Field(default=10_800.0, gt=0.0)
    num_segments: int = Field(default=16, ge=4, le=128)
    eclipse_fraction: float = Field(default=0.35, ge=0.0, lt=0.9)
    pc_req: float = Field(default=1e-5, gt=0.0, le=1.0)
    thrust_sigma_rel: float = Field(default=0.03, ge=0.0, le=0.5)


class LowThrustSegment(BaseModel):
    """Single finite-thrust segment in an electric propulsion CAM schedule."""

    model_config = ConfigDict(allow_inf_nan=False)

    lead_time_s: float
    duration_s: float
    in_eclipse: bool
    accel_ric_ms2: tuple[float, float, float]
    dv_ms: float


class LowThrustCamResult(BaseModel):
    """Result of continuous low-thrust CAM optimization with eclipse shutdowns."""

    model_config = ConfigDict(allow_inf_nan=False)

    feasible: bool
    total_dv_ms: float
    active_thrust_s: float
    eclipse_shutdown_s: float
    nominal_pc: float
    post_burn_pc: float
    nominal_miss_km: float
    post_burn_miss_km: float
    tca_shift_s: float
    gates_cov_trace_km2: float
    segments: list[LowThrustSegment]


def _correlated_scale_cov_ric_km2(
    burns: Sequence[BurnCommand],
    *,
    sigma_rel: float,
    a_km: float,
    ecc: float,
    nu_tca_rad: float,
) -> FloatArray:
    """Compute correlated rank-1 execution covariance ``sigma_rel^2 * (J @ J^T)`` in km^2.

    For continuous low-thrust or differential-drag arcs split into N segments, a
    systematic thrust-scale or thermospheric-density bias is correlated across all
    segments. Summing ``J = sum_k (Phi_rv_k @ dv_k)`` before squaring keeps the
    resulting execution covariance invariant to the discretization ``num_segments``.
    """
    if sigma_rel <= 0.0:
        return np.zeros((3, 3), dtype=np.float64)
    n_rad_s = math.sqrt(MU_EARTH_KM3_S2 / (a_km**3))
    m_tca = _true_to_mean_anomaly(nu_tca_rad, ecc)
    j_vec = np.zeros(3, dtype=np.float64)
    for b in burns:
        dv_kms = np.asarray(b.dv_ric_ms, dtype=np.float64) * 1e-3
        if float(np.dot(dv_kms, dv_kms)) <= 0.0:
            continue
        nu_b = _mean_to_true_anomaly(m_tca - n_rad_s * b.lead_time_s, ecc)
        phi_rv = yamanaka_ankersen_stm(a_km, ecc, nu_b, b.lead_time_s)[:3, 3:6]
        j_vec += phi_rv @ dv_kms
    return (sigma_rel * sigma_rel) * np.outer(j_vec, j_vec)


def optimize_low_thrust_cam(
    rel_pos_ric_km: Sequence[float],
    rel_vel_ric_kms: Sequence[float],
    combined_cov_ric_km2: Sequence[Sequence[float]] | FloatArray,
    *,
    a_km: float = 6800.0,
    ecc: float = 0.001,
    nu_tca_rad: float = 0.0,
    hbr_km: float = 0.02,
    tca_utc: datetime | None = None,
    config: LowThrustConfig | None = None,
) -> LowThrustCamResult:
    """Optimize a continuous low-thrust EP arc with eclipse shutdowns and correlated covariance."""
    cfg = config or LowThrustConfig()
    n_rad_s = math.sqrt(MU_EARTH_KM3_S2 / (a_km**3))
    period_s = 2.0 * math.pi / n_rad_s
    dt_seg = cfg.arc_duration_s / cfg.num_segments
    cov_base = ensure_psd_covariance(
        np.asarray(combined_cov_ric_km2, dtype=np.float64).reshape(3, 3)
    ).matrix
    nominal_pc = compute_pc_2d(
        rel_pos_ric_km, rel_vel_ric_kms, cov_base, hbr_km=hbr_km, method="serra"
    ).pc

    # Mark segments falling inside the orbital-phase eclipse window as shutdown (thrust = 0)
    seg_leads: list[float] = []
    seg_eclipse: list[bool] = []
    for k in range(cfg.num_segments):
        lead_s = cfg.arc_duration_s - (k + 0.5) * dt_seg
        seg_leads.append(lead_s)
        phase = (lead_s % period_s) / period_s
        # Place eclipse centered around phase = 0.5 of each orbit
        half_ecl = 0.5 * cfg.eclipse_fraction
        seg_eclipse.append(abs(phase - 0.5) < half_ecl)

    zero_gates = GatesModel(
        sigma_mag_fixed_ms=0.0,
        sigma_mag_prop=0.0,
        sigma_point_fixed_ms=0.0,
        sigma_point_prop_rad=0.0,
    )

    def _eval_scale(u_scale: float) -> tuple[PostBurnEvaluation, list[LowThrustSegment], float]:
        """Evaluate along-track bang-bang/scaled thrust profile over sunlit segments."""
        burns: list[BurnCommand] = []
        segs: list[LowThrustSegment] = []
        a_cmd = max(-cfg.max_accel_ms2, min(cfg.max_accel_ms2, u_scale * cfg.max_accel_ms2))
        for lead_s, in_ecl in zip(seg_leads, seg_eclipse, strict=True):
            a_i = 0.0 if in_ecl else a_cmd
            dv_i = a_i * dt_seg
            segs.append(
                LowThrustSegment(
                    lead_time_s=lead_s,
                    duration_s=dt_seg,
                    in_eclipse=in_ecl,
                    accel_ric_ms2=(0.0, a_i, 0.0),
                    dv_ms=abs(dv_i),
                )
            )
            if not in_ecl and abs(dv_i) > 0.0:
                burns.append(BurnCommand(lead_time_s=lead_s, dv_ric_ms=(0.0, dv_i, 0.0)))
        if not burns:
            burns = [BurnCommand(lead_time_s=seg_leads[0], dv_ric_ms=(0.0, 0.0, 0.0))]
        cov_exec = _correlated_scale_cov_ric_km2(
            burns,
            sigma_rel=cfg.thrust_sigma_rel,
            a_km=a_km,
            ecc=ecc,
            nu_tca_rad=nu_tca_rad,
        )
        ev = evaluate_impulsive_burn(
            rel_pos_ric_km,
            rel_vel_ric_kms,
            cov_base + cov_exec,
            burns,
            a_km=a_km,
            ecc=ecc,
            nu_tca_rad=nu_tca_rad,
            hbr_km=hbr_km,
            tca_utc=tca_utc,
            gates=zero_gates,
        )
        return ev, segs, float(np.trace(cov_exec))

    # Pick better sign (+prograde vs -retrograde) and find minimum thrust fraction in [0, 1]
    ev_zero, segs_zero, tr_zero = _eval_scale(0.0)
    if ev_zero.post_burn_pc <= cfg.pc_req:
        best_ev, best_segs, best_tr, feasible = ev_zero, segs_zero, tr_zero, True
    else:
        ev_pos, _, _ = _eval_scale(1.0)
        ev_neg, _, _ = _eval_scale(-1.0)
        sign = 1.0 if ev_pos.post_burn_pc <= ev_neg.post_burn_pc else -1.0
        ev_full, segs_full, tr_full = _eval_scale(sign)
        if ev_full.post_burn_pc > cfg.pc_req:
            best_ev, best_segs, best_tr, feasible = ev_full, segs_full, tr_full, False
        else:
            lo, hi = 0.0, 1.0
            best_ev, best_segs, best_tr = ev_full, segs_full, tr_full
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                ev_m, segs_m, tr_m = _eval_scale(sign * mid)
                if ev_m.post_burn_pc <= cfg.pc_req:
                    hi = mid
                    best_ev, best_segs, best_tr = ev_m, segs_m, tr_m
                else:
                    lo = mid
            feasible = True

    active_s = sum(s.duration_s for s in best_segs if not s.in_eclipse and s.dv_ms > 0.0)
    eclipse_s = sum(s.duration_s for s in best_segs if s.in_eclipse)
    return LowThrustCamResult(
        feasible=feasible,
        total_dv_ms=best_ev.total_dv_ms,
        active_thrust_s=active_s,
        eclipse_shutdown_s=eclipse_s,
        nominal_pc=nominal_pc,
        post_burn_pc=best_ev.post_burn_pc,
        nominal_miss_km=best_ev.nominal_miss_km,
        post_burn_miss_km=best_ev.post_burn_miss_km,
        tca_shift_s=best_ev.tca_shift_s,
        gates_cov_trace_km2=best_tr,
        segments=best_segs,
    )


class DifferentialDragConfig(BaseModel):
    """Propellantless CubeSat differential-drag attitude modulation parameters."""

    model_config = ConfigDict(allow_inf_nan=False)

    mass_kg: float = Field(default=6.0, gt=0.0)
    area_min_m2: float = Field(default=0.01, gt=0.0)
    area_max_m2: float = Field(default=0.06, gt=0.0)
    cd: float = Field(default=2.2, gt=0.0)
    max_lead_hours: float = Field(default=24.0, gt=0.0, le=168.0)
    num_segments: int = Field(default=24, ge=4, le=128)
    f107: float = Field(default=150.0, ge=50.0, le=400.0)
    ap: float = Field(default=15.0, ge=0.0, le=400.0)
    pc_req: float = Field(default=1e-5, gt=0.0, le=1.0)


class DifferentialDragResult(BaseModel):
    """Result of propellantless CubeSat differential-drag CAM optimization."""

    model_config = ConfigDict(allow_inf_nan=False)

    feasible: bool
    propellant_dv_ms: float = 0.0
    effective_drag_dv_ms: float
    high_drag_hours: float
    altitude_loss_m: float
    rho_kg_m3: float
    nominal_pc: float
    post_burn_pc: float
    nominal_miss_km: float
    post_burn_miss_km: float
    tca_shift_s: float
    gates_cov_trace_km2: float = 0.0


def optimize_differential_drag_cam(
    rel_pos_ric_km: Sequence[float],
    rel_vel_ric_kms: Sequence[float],
    combined_cov_ric_km2: Sequence[Sequence[float]] | FloatArray,
    *,
    a_km: float = 6778.0,
    ecc: float = 0.001,
    nu_tca_rad: float = 0.0,
    hbr_km: float = 0.02,
    tca_utc: datetime | None = None,
    config: DifferentialDragConfig | None = None,
) -> DifferentialDragResult:
    """Optimize propellantless CubeSat high-drag attitude duration to meet Pc <= Pc_req."""
    from orbitguard.numerical import R_EARTH_KM, SpaceWeather, _atmosphere_density_kg_m3

    cfg = config or DifferentialDragConfig()
    cov_base = ensure_psd_covariance(
        np.asarray(combined_cov_ric_km2, dtype=np.float64).reshape(3, 3)
    ).matrix
    nominal_pc = compute_pc_2d(
        rel_pos_ric_km, rel_vel_ric_kms, cov_base, hbr_km=hbr_km, method="serra"
    ).pc

    alt_km = max(150.0, a_km - R_EARTH_KM)
    rho = _atmosphere_density_kg_m3(alt_km, SpaceWeather(f107=cfg.f107, ap=cfg.ap))
    v_orb_ms = math.sqrt(MU_EARTH_KM3_S2 / a_km) * 1000.0
    delta_area = max(0.0, cfg.area_max_m2 - cfg.area_min_m2)
    # Differential retrograde drag acceleration (m/s^2)
    a_drag_ms2 = 0.5 * rho * (cfg.cd * delta_area / cfg.mass_kg) * (v_orb_ms**2)

    max_lead_s = cfg.max_lead_hours * 3600.0
    # ~15% thermospheric density bias is correlated across all drag segments
    density_sigma_rel = 0.15
    zero_gates = GatesModel(
        sigma_mag_fixed_ms=0.0,
        sigma_mag_prop=0.0,
        sigma_point_fixed_ms=0.0,
        sigma_point_prop_rad=0.0,
    )

    def _eval_fraction(frac: float) -> tuple[PostBurnEvaluation, float]:
        dur_s = max(0.0, min(1.0, frac)) * max_lead_s
        if dur_s <= 1e-6 or a_drag_ms2 <= 0.0:
            burns = [BurnCommand(lead_time_s=max_lead_s, dv_ric_ms=(0.0, 0.0, 0.0))]
        else:
            dt_seg = dur_s / cfg.num_segments
            # Apply high-drag attitude as early as possible (highest leverage per meter lost)
            burns = [
                BurnCommand(
                    lead_time_s=max_lead_s - (k + 0.5) * dt_seg,
                    dv_ric_ms=(0.0, -a_drag_ms2 * dt_seg, 0.0),
                )
                for k in range(cfg.num_segments)
            ]
        cov_exec = _correlated_scale_cov_ric_km2(
            burns,
            sigma_rel=density_sigma_rel,
            a_km=a_km,
            ecc=ecc,
            nu_tca_rad=nu_tca_rad,
        )
        ev = evaluate_impulsive_burn(
            rel_pos_ric_km,
            rel_vel_ric_kms,
            cov_base + cov_exec,
            burns,
            a_km=a_km,
            ecc=ecc,
            nu_tca_rad=nu_tca_rad,
            hbr_km=hbr_km,
            tca_utc=tca_utc,
            gates=zero_gates,
        )
        return ev, float(np.trace(cov_exec))

    ev_zero, tr_zero = _eval_fraction(0.0)
    if ev_zero.post_burn_pc <= cfg.pc_req:
        best_frac, best_ev, best_tr, feasible = 0.0, ev_zero, tr_zero, True
    else:
        ev_full, tr_full = _eval_fraction(1.0)
        if ev_full.post_burn_pc > cfg.pc_req:
            best_frac, best_ev, best_tr, feasible = 1.0, ev_full, tr_full, False
        else:
            lo, hi = 0.0, 1.0
            best_frac, best_ev, best_tr = 1.0, ev_full, tr_full
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                ev_m, tr_m = _eval_fraction(mid)
                if ev_m.post_burn_pc <= cfg.pc_req:
                    hi = mid
                    best_frac, best_ev, best_tr = mid, ev_m, tr_m
                else:
                    lo = mid
            feasible = True

    high_drag_s = best_frac * max_lead_s
    eff_dv_ms = a_drag_ms2 * high_drag_s
    # Circular vis-viva altitude loss: da = 2 * a * dv / v_orb
    alt_loss_m = (2.0 * a_km * 1000.0 * eff_dv_ms) / max(v_orb_ms, 1.0)
    return DifferentialDragResult(
        feasible=feasible,
        propellant_dv_ms=0.0,
        effective_drag_dv_ms=eff_dv_ms,
        high_drag_hours=high_drag_s / 3600.0,
        altitude_loss_m=alt_loss_m,
        rho_kg_m3=rho,
        nominal_pc=nominal_pc,
        post_burn_pc=best_ev.post_burn_pc,
        nominal_miss_km=best_ev.nominal_miss_km,
        post_burn_miss_km=best_ev.post_burn_miss_km,
        tca_shift_s=best_ev.tca_shift_s,
        gates_cov_trace_km2=best_tr,
    )
