"""Three-stage non-skipping conjunction screening: Hoots filter, cKDTree, brentq TCA, and RIC."""

from __future__ import annotations

import logging
import math
import resource
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq, minimize_scalar

from orbitguard._native import rust_screen_chunk_broadphase
from orbitguard.models import (
    MU_WGS72_KM3_S2,
    ConjunctionCandidate,
    ManeuverJump,
    ObjectSummary,
    OMMRecord,
    ScreeningConfig,
    classify_freshness,
    combine_intrack_drift_km,
    estimate_intrack_drift_km,
)
from orbitguard.propagator import FloatArray, GridState, PairState, Propagator
from orbitguard.risk import (
    PcMethod,
    combine_covariances_casali,
    compute_alfano_pc_max,
    compute_pc_2d,
)

logger = logging.getLogger(__name__)

BoolArray = NDArray[np.bool_]
IntPArray = NDArray[np.intp]


@dataclass(frozen=True, slots=True)
class PairEncounter:
    """Refined closest-approach geometry for a single object pair at TCA."""

    idx_a: int
    idx_b: int
    tca_offset_s: float
    tca_utc: datetime
    miss_distance_km: float
    relative_speed_kms: float
    rel_pos_teme_km: tuple[float, float, float]
    rel_vel_teme_kms: tuple[float, float, float]
    rel_pos_ric_km: tuple[float, float, float]
    rel_vel_ric_kms: tuple[float, float, float] = (0.0, 0.0, 0.0)


def compute_ric(
    r_primary: FloatArray,
    v_primary: FloatArray,
    r_rel: FloatArray,
) -> tuple[float, float, float]:
    """Project TEME relative position r_rel into primary's orthonormal RIC (RTN) frame."""
    rx, ry, rz = float(r_primary[0]), float(r_primary[1]), float(r_primary[2])
    r_norm = float(np.sqrt(rx * rx + ry * ry + rz * rz))
    if r_norm == 0.0:
        msg = "Primary position vector has zero magnitude; RIC frame is undefined"
        raise ValueError(msg)
    rhx, rhy, rhz = rx / r_norm, ry / r_norm, rz / r_norm

    vx, vy, vz = float(v_primary[0]), float(v_primary[1]), float(v_primary[2])
    hx = ry * vz - rz * vy
    hy = rz * vx - rx * vz
    hz = rx * vy - ry * vx
    h_norm = float(np.sqrt(hx * hx + hy * hy + hz * hz))
    if h_norm == 0.0:
        msg = "Primary angular momentum (r x v) is zero; RIC frame is undefined"
        raise ValueError(msg)
    chx, chy, chz = hx / h_norm, hy / h_norm, hz / h_norm

    ihx = chy * rhz - chz * rhy
    ihy = chz * rhx - chx * rhz
    ihz = chx * rhy - chy * rhx

    dx, dy, dz = float(r_rel[0]), float(r_rel[1]), float(r_rel[2])
    return (
        rhx * dx + rhy * dy + rhz * dz,
        ihx * dx + ihy * dy + ihz * dz,
        chx * dx + chy * dy + chz * dz,
    )


def _pair_encounter_from_state(
    idx_a: int,
    idx_b: int,
    t0: datetime,
    offset_s: float,
    state: PairState,
) -> PairEncounter:
    r_rel = state.r_b - state.r_a
    v_rel = state.v_b - state.v_a
    miss_km = float(np.linalg.norm(r_rel))
    rel_speed_kms = float(np.linalg.norm(v_rel))
    ric_pos = compute_ric(state.r_a, state.v_a, r_rel)
    ric_vel = compute_ric(state.r_a, state.v_a, v_rel)
    return PairEncounter(
        idx_a=idx_a,
        idx_b=idx_b,
        tca_offset_s=offset_s,
        tca_utc=t0 + timedelta(seconds=offset_s),
        miss_distance_km=miss_km,
        relative_speed_kms=rel_speed_kms,
        rel_pos_teme_km=(float(r_rel[0]), float(r_rel[1]), float(r_rel[2])),
        rel_vel_teme_kms=(float(v_rel[0]), float(v_rel[1]), float(v_rel[2])),
        rel_pos_ric_km=ric_pos,
        rel_vel_ric_kms=ric_vel,
    )


def _range_rate_numerator(state: PairState) -> float:
    """Compute f(t) = r_rel . v_rel = 0.5 * d/dt(||r_rel||^2) in km^2/s."""
    r_rel = state.r_b - state.r_a
    v_rel = state.v_b - state.v_a
    return float(np.dot(r_rel, v_rel))


def refine_interval(
    propagator: Propagator,
    idx_a: int,
    idx_b: int,
    t0: datetime,
    t_left_s: float,
    t_right_s: float,
    *,
    xtol: float = 1e-4,
    threshold_km: float | None = None,
    state_left: PairState | None = None,
    state_right: PairState | None = None,
) -> PairEncounter | None:
    """Refine closest approach on [t_left_s, t_right_s] using live propagator states.

    Uses scipy.optimize.brentq on f(t) = r_rel . v_rel = 0 when f changes sign
    from negative (approaching) to positive (receding), falling back to bounded
    minimize_scalar on d^2(t) otherwise. Returns None if any evaluation reports
    a non-zero propagator error code.
    """
    if state_left is None:
        state_left = propagator.propagate_pair(idx_a, idx_b, t0, t_left_s)
    if state_right is None:
        state_right = propagator.propagate_pair(idx_a, idx_b, t0, t_right_s)
    if (
        state_left.err_a != 0
        or state_left.err_b != 0
        or state_right.err_a != 0
        or state_right.err_b != 0
    ):
        logger.debug(
            "Skipping interval [%.3f, %.3f] for pair (%d, %d): propagator error",
            t_left_s,
            t_right_s,
            idx_a,
            idx_b,
        )
        return None

    f_left = _range_rate_numerator(state_left)
    f_right = _range_rate_numerator(state_right)

    candidates: list[tuple[float, PairState]] = []
    span_s = t_right_s - t_left_s
    if span_s <= 0.0:
        return None
    near_s = min(span_s / 4.0, max(xtol * 10.0, span_s * 1e-6))
    zero_tol = 1e-8

    effective_left = f_left
    effective_right = f_right

    if abs(f_left) <= zero_tol:
        left_near = propagator.propagate_pair(idx_a, idx_b, t0, t_left_s + near_s)
        if left_near.err_a == 0 and left_near.err_b == 0:
            effective_left = _range_rate_numerator(left_near)
            if effective_left > zero_tol:
                candidates.append((t_left_s, state_left))

    if abs(f_right) <= zero_tol:
        right_near = propagator.propagate_pair(idx_a, idx_b, t0, t_right_s - near_s)
        if right_near.err_a == 0 and right_near.err_b == 0:
            effective_right = _range_rate_numerator(right_near)
            if effective_right < -zero_tol:
                candidates.append((t_right_s, state_right))

    if effective_left < -zero_tol and effective_right > zero_tol:
        errored = False
        brent_left = t_left_s + near_s if abs(f_left) <= zero_tol else t_left_s
        brent_right = t_right_s - near_s if abs(f_right) <= zero_tol else t_right_s

        def range_rate(t_s: float) -> float:
            nonlocal errored
            st = propagator.propagate_pair(idx_a, idx_b, t0, float(t_s))
            if st.err_a != 0 or st.err_b != 0:
                errored = True
                return 0.0
            return _range_rate_numerator(st)

        try:
            t_star = float(brentq(range_rate, brent_left, brent_right, xtol=xtol))
        except ValueError:
            t_star = None
        if t_star is None:
            pass
        elif not errored:
            star_state = propagator.propagate_pair(idx_a, idx_b, t0, t_star)
            if star_state.err_a == 0 and star_state.err_b == 0:
                candidates.append((t_star, star_state))

    # Fallback: bounded minimization of d^2(t) only if brentq failed to converge on a
    # sign-change bracket or if the step is wide enough (> 300 s) for multiple extrema.
    if not candidates and (
        (effective_left < -zero_tol and effective_right > zero_tol) or span_s > 300.0
    ):

        def dist_sq(t_s: float) -> float:
            st = propagator.propagate_pair(idx_a, idx_b, t0, float(t_s))
            if st.err_a != 0 or st.err_b != 0:
                return float("inf")
            r_rel = st.r_b - st.r_a
            return float(np.dot(r_rel, r_rel))

        res = minimize_scalar(
            dist_sq,
            bounds=(t_left_s, t_right_s),
            method="bounded",
            options={"xatol": xtol},
        )
        t_mid = float(res.x)
        d2_left = float(np.dot(state_left.r_b - state_left.r_a, state_left.r_b - state_left.r_a))
        d2_right = float(
            np.dot(state_right.r_b - state_right.r_a, state_right.r_b - state_right.r_a)
        )
        candidate_mid_state_raw = propagator.propagate_pair(idx_a, idx_b, t0, t_mid)
        if candidate_mid_state_raw.err_a == 0 and candidate_mid_state_raw.err_b == 0:
            d2_mid = float(
                np.dot(
                    candidate_mid_state_raw.r_b - candidate_mid_state_raw.r_a,
                    candidate_mid_state_raw.r_b - candidate_mid_state_raw.r_a,
                )
            )
            if d2_mid < min(d2_left, d2_right):
                candidates.append((t_mid, candidate_mid_state_raw))

    if not candidates:
        return None

    def candidate_d2(item: tuple[float, PairState]) -> float:
        _, state = item
        r_rel = state.r_b - state.r_a
        return float(np.dot(r_rel, r_rel))

    best_t, best_state = min(candidates, key=candidate_d2)
    if threshold_km is not None:
        r_rel_best = best_state.r_b - best_state.r_a
        if float(np.dot(r_rel_best, r_rel_best)) > threshold_km * threshold_km:
            return None
    return _pair_encounter_from_state(idx_a, idx_b, t0, best_t, best_state)


def build_time_grid(config: ScreeningConfig) -> FloatArray:
    """Build coarse grid offsets (seconds from config.t_start) covering [0, duration]."""
    duration_s = (config.t_end - config.t_start).total_seconds()
    step = config.coarse_step_s
    n_full_steps = int(np.floor(duration_s / step))
    offsets = np.arange(n_full_steps + 1, dtype=np.float64) * step
    if offsets[-1] < duration_s:
        offsets = np.append(offsets, duration_s)
    else:
        offsets[-1] = duration_s
    return offsets


def deduplicate_encounters(
    encounters: list[PairEncounter],
    *,
    tol_s: float = 1e-2,
) -> list[PairEncounter]:
    """Merge duplicate TCAs for the same pair within tol_s while preserving distinct passes."""
    if not encounters:
        return []

    by_pair: dict[tuple[int, int], list[PairEncounter]] = {}
    for enc in encounters:
        key = (min(enc.idx_a, enc.idx_b), max(enc.idx_a, enc.idx_b))
        by_pair.setdefault(key, []).append(enc)

    deduped: list[PairEncounter] = []
    for pair_list in by_pair.values():
        pair_list.sort(key=lambda e: e.tca_offset_s)
        merged: list[PairEncounter] = [pair_list[0]]
        for enc in pair_list[1:]:
            if abs(enc.tca_offset_s - merged[-1].tca_offset_s) <= tol_s:
                if enc.miss_distance_km < merged[-1].miss_distance_km:
                    merged[-1] = enc
            else:
                merged.append(enc)
        deduped.extend(merged)

    deduped.sort(key=lambda e: (e.miss_distance_km, e.tca_offset_s, e.idx_a, e.idx_b))
    return deduped


def _pair_state_from_grid(grid: GridState, idx_a: int, idx_b: int, k: int) -> PairState:
    return PairState(
        r_a=grid.r[idx_a, k],
        v_a=grid.v[idx_a, k],
        r_b=grid.r[idx_b, k],
        v_b=grid.v[idx_b, k],
        err_a=int(grid.errors[idx_a, k]),
        err_b=int(grid.errors[idx_b, k]),
    )


def screen_pair(
    propagator: Propagator,
    idx_a: int,
    idx_b: int,
    config: ScreeningConfig,
    *,
    xtol: float = 1e-4,
    dedup_tol_s: float = 1e-2,
) -> list[PairEncounter]:
    """Screen a single object pair (idx_a, idx_b) across [config.t_start, config.t_end]."""
    offsets_s = build_time_grid(config)
    grid = propagator.propagate_grid(config.t_start, offsets_s)
    r_coarse = config.coarse_radius_km
    thresh = config.threshold_km

    r_a = grid.r[idx_a]
    v_a = grid.v[idx_a]
    err_a = grid.errors[idx_a]
    r_b = grid.r[idx_b]
    v_b = grid.v[idx_b]
    err_b = grid.errors[idx_b]

    r_rel_grid = r_b - r_a
    dists = np.linalg.norm(r_rel_grid, axis=1)
    valid = (err_a == 0) & (err_b == 0)

    raw_hits: list[PairEncounter] = []
    n_times = len(offsets_s)

    for k in range(n_times - 1):
        if not (valid[k] and valid[k + 1]):
            continue
        if dists[k] > r_coarse and dists[k + 1] > r_coarse:
            continue
        enc = refine_interval(
            propagator,
            idx_a,
            idx_b,
            config.t_start,
            float(offsets_s[k]),
            float(offsets_s[k + 1]),
            xtol=xtol,
            state_left=_pair_state_from_grid(grid, idx_a, idx_b, k),
            state_right=_pair_state_from_grid(grid, idx_a, idx_b, k + 1),
        )
        if enc is not None and enc.miss_distance_km <= thresh:
            raw_hits.append(enc)

    # Explicit window boundary checks (t_start receding, t_end approaching).
    if valid[0] and dists[0] <= thresh:
        st0 = PairState(r_a[0], v_a[0], r_b[0], v_b[0], int(err_a[0]), int(err_b[0]))
        if _range_rate_numerator(st0) >= 0.0:
            raw_hits.append(
                _pair_encounter_from_state(idx_a, idx_b, config.t_start, float(offsets_s[0]), st0)
            )

    last = n_times - 1
    if last > 0 and valid[last] and dists[last] <= thresh:
        st_end = PairState(
            r_a[last], v_a[last], r_b[last], v_b[last], int(err_a[last]), int(err_b[last])
        )
        if _range_rate_numerator(st_end) <= 0.0:
            raw_hits.append(
                _pair_encounter_from_state(
                    idx_a, idx_b, config.t_start, float(offsets_s[last]), st_end
                )
            )

    return deduplicate_encounters(raw_hits, tol_s=dedup_tol_s)


EARTH_RADIUS_WGS72_KM: float = 6378.135
J2_WGS72: float = 0.001082616


def classify_orbit_regime(r_perigee_km: float, r_apogee_km: float, eccentricity: float) -> str:
    """Classify orbital regime as LEO, MEO, GEO, or HEO."""
    if eccentricity >= 0.25:
        return "HEO"
    mean_alt = 0.5 * (r_perigee_km + r_apogee_km) - EARTH_RADIUS_WGS72_KM
    if mean_alt < 2000.0:
        return "LEO"
    if 34_000.0 <= mean_alt <= 37_500.0 and eccentricity < 0.05:
        return "GEO"
    return "MEO"


def regime_shell_margin_km(regime_a: str, regime_b: str, base_margin_km: float = 50.0) -> float:
    """Return conservative apsis-shell margin (km) accounting for J2/drag/SRP by regime."""
    regime_margins = {"LEO": 50.0, "MEO": 120.0, "GEO": 150.0, "HEO": 250.0}
    return max(
        base_margin_km,
        regime_margins.get(regime_a, 50.0),
        regime_margins.get(regime_b, 50.0),
    )


def adaptive_screening_params(
    records: Sequence[OMMRecord],
    threshold_km: float = 5.0,
) -> tuple[float, float, float]:
    """Compute regime-aware (coarse_step_s, v_rel_max_kms, shell_margin_km) for a catalog."""
    if not records:
        return (30.0, 16.0, 50.0)
    r_p, r_a = compute_apsis_bounds(records)
    regimes = {
        classify_orbit_regime(float(r_p[i]), float(r_a[i]), records[i].ECCENTRICITY)
        for i in range(len(records))
    }
    if "HEO" in regimes:
        return (20.0, 22.0, max(250.0, threshold_km * 2.0))
    if "LEO" in regimes:
        return (30.0, 16.0, max(50.0, threshold_km * 2.0))
    if "MEO" in regimes:
        return (60.0, 10.0, max(120.0, threshold_km * 2.0))
    # Pure GEO catalog
    return (120.0, 3.5, max(150.0, threshold_km * 2.0))


def _j2_secular_rates_rad_s(rec: OMMRecord) -> tuple[float, float]:
    """Return secular J2 nodal and apsidal rates (Omega_dot, omega_dot) in rad/s."""
    n_rad_s = rec.MEAN_MOTION * (2.0 * math.pi / 86400.0)
    a_km = (MU_WGS72_KM3_S2 / (n_rad_s * n_rad_s)) ** (1.0 / 3.0)
    p_km = a_km * (1.0 - rec.ECCENTRICITY * rec.ECCENTRICITY)
    if p_km <= 0.0:
        return (0.0, 0.0)
    inc = math.radians(rec.INCLINATION)
    cos_i = math.cos(inc)
    factor = 1.5 * n_rad_s * J2_WGS72 * (EARTH_RADIUS_WGS72_KM / p_km) ** 2
    omega_dot_node = -factor * cos_i
    omega_dot_peri = 0.5 * factor * (5.0 * cos_i * cos_i - 1.0)
    return omega_dot_node, omega_dot_peri


def _orbit_plane_normal(inc_rad: float, raan_rad: float) -> tuple[float, float, float]:
    sin_i = math.sin(inc_rad)
    return (sin_i * math.sin(raan_rad), -sin_i * math.cos(raan_rad), math.cos(inc_rad))


def _argument_of_latitude_of_node(
    k_vec: tuple[float, float, float],
    inc_rad: float,
    raan_rad: float,
) -> float:
    """Compute argument of latitude u in [0, 2pi) of unit vector k_vec in orbital plane."""
    cos_o = math.cos(raan_rad)
    sin_o = math.sin(raan_rad)
    cos_i = math.cos(inc_rad)
    sin_i = math.sin(inc_rad)
    # Unit vector along ascending node N and 90 deg ahead in orbital plane Q
    nx, ny, nz = cos_o, sin_o, 0.0
    qx, qy, qz = -sin_o * cos_i, cos_o * cos_i, sin_i
    cos_u = k_vec[0] * nx + k_vec[1] * ny + k_vec[2] * nz
    sin_u = k_vec[0] * qx + k_vec[1] * qy + k_vec[2] * qz
    return math.atan2(sin_u, cos_u) % (2.0 * math.pi)


def hoots_geometric_distance_km(
    rec_a: OMMRecord,
    rec_b: OMMRecord,
    *,
    window_days: float = 7.0,
) -> float:
    """Hoots (1984) Filter 2: conservative minimum orbit-path distance at mutual line of nodes.

    Accounts for secular J2 precession of RAAN and argument of perigee over ``window_days``
    so non-coplanar pruning remains strictly conservative (zero false negatives).
    Returns 0.0 when orbits are nearly coplanar or when J2 drift could sweep the planes
    close to coplanarity.
    """
    inc_a = math.radians(rec_a.INCLINATION)
    raan_a = math.radians(rec_a.RA_OF_ASC_NODE)
    argp_a = math.radians(rec_a.ARG_OF_PERICENTER)
    inc_b = math.radians(rec_b.INCLINATION)
    raan_b = math.radians(rec_b.RA_OF_ASC_NODE)
    argp_b = math.radians(rec_b.ARG_OF_PERICENTER)

    ha = _orbit_plane_normal(inc_a, raan_a)
    hb = _orbit_plane_normal(inc_b, raan_b)
    kx = ha[1] * hb[2] - ha[2] * hb[1]
    ky = ha[2] * hb[0] - ha[0] * hb[2]
    kz = ha[0] * hb[1] - ha[1] * hb[0]
    sin_ir = math.sqrt(kx * kx + ky * ky + kz * kz)

    dt_s = max(0.0, window_days) * 86400.0
    odot_a, wdot_a = _j2_secular_rates_rad_s(rec_a)
    odot_b, wdot_b = _j2_secular_rates_rad_s(rec_b)
    # Conservative bound on relative plane rotation over [0, dt_s]
    max_plane_drift = (abs(odot_a) + abs(odot_b)) * dt_s + math.radians(2.0)
    if sin_ir <= math.sin(min(math.pi / 2.0, max_plane_drift + math.radians(5.0))):
        return 0.0

    k_unit = (kx / sin_ir, ky / sin_ir, kz / sin_ir)
    u_a0 = _argument_of_latitude_of_node(k_unit, inc_a, raan_a)
    u_b0 = _argument_of_latitude_of_node(k_unit, inc_b, raan_b)

    a_a = rec_a.semi_major_axis_km()
    e_a = rec_a.ECCENTRICITY
    p_a = a_a * (1.0 - e_a * e_a)
    a_b = rec_b.semi_major_axis_km()
    e_b = rec_b.ECCENTRICITY
    p_b = a_b * (1.0 - e_b * e_b)

    # Conservative J2 sweep of true anomaly at the mutual node
    dnu_a = (abs(wdot_a) + abs(odot_a) + abs(odot_b)) * dt_s + math.radians(2.0)
    dnu_b = (abs(wdot_b) + abs(odot_a) + abs(odot_b)) * dt_s + math.radians(2.0)

    def _radius_interval(
        p_km: float, ecc: float, nu_center: float, half_sweep: float
    ) -> tuple[float, float]:
        if half_sweep >= math.pi:
            return (p_km / (1.0 + ecc), p_km / (1.0 - ecc))
        lo_nu = nu_center - half_sweep
        hi_nu = nu_center + half_sweep
        cos_vals = [math.cos(lo_nu), math.cos(hi_nu)]
        # Check if 0 or pi lies inside [lo_nu, hi_nu]
        k0 = math.ceil(lo_nu / (2.0 * math.pi))
        if k0 * 2.0 * math.pi <= hi_nu:
            cos_vals.append(1.0)
        kpi = math.ceil((lo_nu - math.pi) / (2.0 * math.pi))
        if kpi * 2.0 * math.pi + math.pi <= hi_nu:
            cos_vals.append(-1.0)
        r_min = p_km / (1.0 + ecc * max(cos_vals))
        r_max = p_km / (1.0 + ecc * min(cos_vals))
        return (r_min, r_max)

    min_sep = float("inf")
    for offset in (0.0, math.pi):
        nu_a = (u_a0 + offset - argp_a) % (2.0 * math.pi)
        nu_b = (u_b0 + offset - argp_b) % (2.0 * math.pi)
        ra_min, ra_max = _radius_interval(p_a, e_a, nu_a, dnu_a)
        rb_min, rb_max = _radius_interval(p_b, e_b, nu_b, dnu_b)
        gap = max(0.0, max(ra_min, rb_min) - min(ra_max, rb_max))
        # Project radial separation by sin(I_R - drift) for minimum 3D line-of-nodes distance
        sin_eff = max(0.0, sin_ir - max_plane_drift)
        # At the exact node, separation is radial gap; away from node it grows as r*sin_eff
        min_sep = min(min_sep, gap * max(sin_eff, 0.25))
    return float(min_sep)


def _true_to_mean_anomaly(nu: float, ecc: float) -> float:
    """Convert true anomaly nu (rad) to mean anomaly M (rad) in [0, 2pi)."""
    half_nu = 0.5 * nu
    e_anom = 2.0 * math.atan2(
        math.sqrt(max(0.0, 1.0 - ecc)) * math.sin(half_nu),
        math.sqrt(1.0 + ecc) * math.cos(half_nu),
    )
    return (e_anom - ecc * math.sin(e_anom)) % (2.0 * math.pi)


def hoots_time_filter_overlap(
    rec_a: OMMRecord,
    rec_b: OMMRecord,
    t_start: datetime,
    t_end: datetime,
    threshold_km: float,
    *,
    geom_margin_km: float = 50.0,
) -> bool:
    """Hoots (1984) Filter 3: return True if node-passage time windows overlap in [t_start, t_end].

    Conservatively returns True for near-coplanar pairs, high-eccentricity orbits (e >= 0.25),
    or when secular drift widens the angular crossing window past pi/2.
    """
    if rec_a.ECCENTRICITY >= 0.25 or rec_b.ECCENTRICITY >= 0.25:
        return True
    inc_a = math.radians(rec_a.INCLINATION)
    raan_a = math.radians(rec_a.RA_OF_ASC_NODE)
    argp_a = math.radians(rec_a.ARG_OF_PERICENTER)
    inc_b = math.radians(rec_b.INCLINATION)
    raan_b = math.radians(rec_b.RA_OF_ASC_NODE)
    argp_b = math.radians(rec_b.ARG_OF_PERICENTER)

    ha = _orbit_plane_normal(inc_a, raan_a)
    hb = _orbit_plane_normal(inc_b, raan_b)
    kx = ha[1] * hb[2] - ha[2] * hb[1]
    ky = ha[2] * hb[0] - ha[0] * hb[2]
    kz = ha[0] * hb[1] - ha[1] * hb[0]
    sin_ir = math.sqrt(kx * kx + ky * ky + kz * kz)

    duration_s = max(0.0, (t_end - t_start).total_seconds())
    odot_a, wdot_a = _j2_secular_rates_rad_s(rec_a)
    odot_b, wdot_b = _j2_secular_rates_rad_s(rec_b)
    max_plane_drift = (abs(odot_a) + abs(odot_b)) * duration_s + math.radians(2.0)
    sin_eff = sin_ir - max_plane_drift
    if sin_eff <= math.sin(math.radians(10.0)):
        return True

    k_unit = (kx / sin_ir, ky / sin_ir, kz / sin_ir)
    u_a0 = _argument_of_latitude_of_node(k_unit, inc_a, raan_a)
    u_b0 = _argument_of_latitude_of_node(k_unit, inc_b, raan_b)

    n_a = rec_a.MEAN_MOTION * (2.0 * math.pi / 86400.0)
    n_b = rec_b.MEAN_MOTION * (2.0 * math.pi / 86400.0)
    r_min_a = rec_a.semi_major_axis_km() * (1.0 - rec_a.ECCENTRICITY)
    r_min_b = rec_b.semi_major_axis_km() * (1.0 - rec_b.ECCENTRICITY)
    d_eff = threshold_km + geom_margin_km

    # Angular half-width around each mutual node + conservative J2/drag padding
    ratio_a = d_eff / max(1.0, r_min_a * sin_eff)
    ratio_b = d_eff / max(1.0, r_min_b * sin_eff)
    if ratio_a >= 0.85 or ratio_b >= 0.85:
        return True

    du_a = math.asin(ratio_a) + (abs(wdot_a) + abs(odot_a) + abs(odot_b)) * duration_s + 0.05
    du_b = math.asin(ratio_b) + (abs(wdot_b) + abs(odot_a) + abs(odot_b)) * duration_s + 0.05
    if du_a >= 0.5 * math.pi or du_b >= 0.5 * math.pi:
        return True

    dt_a = du_a / n_a + 120.0
    dt_b = du_b / n_b + 120.0
    period_a = 2.0 * math.pi / n_a
    period_b = 2.0 * math.pi / n_b

    m_a0 = (math.radians(rec_a.MEAN_ANOMALY) + n_a * (t_start - rec_a.EPOCH).total_seconds()) % (
        2.0 * math.pi
    )
    m_b0 = (math.radians(rec_b.MEAN_ANOMALY) + n_b * (t_start - rec_b.EPOCH).total_seconds()) % (
        2.0 * math.pi
    )

    def _node_windows(
        u_node: float,
        argp: float,
        ecc: float,
        m0: float,
        n_rad_s: float,
        period_s: float,
        half_w: float,
    ) -> list[tuple[float, float]]:
        nu = (u_node - argp) % (2.0 * math.pi)
        m_node = _true_to_mean_anomaly(nu, ecc)
        first_t = ((m_node - m0) % (2.0 * math.pi)) / n_rad_s
        if first_t - half_w > period_s:
            first_t -= period_s
        windows: list[tuple[float, float]] = []
        t_c = first_t
        if t_c - period_s + half_w >= 0.0:
            windows.append(
                (max(0.0, t_c - period_s - half_w), min(duration_s, t_c - period_s + half_w))
            )
        while t_c - half_w <= duration_s:
            windows.append((max(0.0, t_c - half_w), min(duration_s, t_c + half_w)))
            t_c += period_s
        return windows

    for offset in (0.0, math.pi):
        win_a = _node_windows(u_a0 + offset, argp_a, rec_a.ECCENTRICITY, m_a0, n_a, period_a, dt_a)
        win_b = _node_windows(u_b0 + offset, argp_b, rec_b.ECCENTRICITY, m_b0, n_b, period_b, dt_b)
        i, j = 0, 0
        while i < len(win_a) and j < len(win_b):
            if win_a[i][0] <= win_b[j][1] and win_b[j][0] <= win_a[i][1]:
                return True
            if win_a[i][1] < win_b[j][1]:
                i += 1
            else:
                j += 1
    return False


def hoots_three_filter_pairs(
    records: Sequence[OMMRecord],
    candidate_pairs: Sequence[tuple[int, int]],
    t_start: datetime,
    t_end: datetime,
    threshold_km: float,
    *,
    shell_margin_km: float = 50.0,
) -> list[tuple[int, int]]:
    """Apply full Hoots (1984) 3-filter (apsis -> geometric -> time) to candidate index pairs."""
    if not candidate_pairs:
        return []
    r_p, r_a = compute_apsis_bounds(records)
    regimes = [
        classify_orbit_regime(float(r_p[i]), float(r_a[i]), records[i].ECCENTRICITY)
        for i in range(len(records))
    ]
    window_days = max(0.0, (t_end - t_start).total_seconds() / 86400.0)
    surviving: list[tuple[int, int]] = []
    for idx_a, idx_b in candidate_pairs:
        margin = regime_shell_margin_km(regimes[idx_a], regimes[idx_b], shell_margin_km)
        # Filter 1: Perigee-Apogee shell
        if max(float(r_p[idx_a]), float(r_p[idx_b])) - min(float(r_a[idx_a]), float(r_a[idx_b])) > (
            threshold_km + margin
        ):
            continue
        # Filter 2: Geometric line-of-nodes distance
        if (
            hoots_geometric_distance_km(records[idx_a], records[idx_b], window_days=window_days)
            > threshold_km + margin
        ):
            continue
        # Filter 3: Node-passage time-window overlap
        if not hoots_time_filter_overlap(
            records[idx_a],
            records[idx_b],
            t_start,
            t_end,
            threshold_km,
            geom_margin_km=margin,
        ):
            continue
        surviving.append((idx_a, idx_b))
    return surviving


def evaluate_screening_volume(
    enc: PairEncounter,
    config: ScreeningConfig,
    *,
    cov_teme_km2: FloatArray | None = None,
) -> bool:
    """Return True if encounter falls inside the configured screening volume.

    Supports spherical ``threshold_km``, anisotropic ``ric_box_km`` keep-out box,
    ``ric_ellipsoid_km`` ellipsoid, and ``mahalanobis_sigma`` k-sigma volume.
    """
    if config.mahalanobis_sigma is not None and cov_teme_km2 is not None:
        r_vec = np.asarray(enc.rel_pos_teme_km, dtype=np.float64)
        p_sym = 0.5 * (cov_teme_km2 + cov_teme_km2.T)
        try:
            sol = np.linalg.solve(p_sym, r_vec)
            d_m_sq = float(np.dot(r_vec, sol))
            if d_m_sq >= 0.0:
                return d_m_sq <= config.mahalanobis_sigma * config.mahalanobis_sigma
        except np.linalg.LinAlgError:
            pass
    if config.ric_box_km is not None:
        rx, ix, cx = config.ric_box_km
        dr, di, dc = enc.rel_pos_ric_km
        return abs(dr) <= rx and abs(di) <= ix and abs(dc) <= cx
    if config.ric_ellipsoid_km is not None:
        rx, ix, cx = config.ric_ellipsoid_km
        dr, di, dc = enc.rel_pos_ric_km
        return (dr / rx) ** 2 + (di / ix) ** 2 + (dc / cx) ** 2 <= 1.0
    return enc.miss_distance_km <= config.threshold_km


def compute_apsis_bounds(records: Sequence[OMMRecord]) -> tuple[FloatArray, FloatArray]:
    """Compute perigee and apogee radii (km) from OMM mean motion & eccentricity."""
    if not records:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy()

    n_rad_s = np.array([rec.MEAN_MOTION for rec in records], dtype=np.float64) * (
        2.0 * np.pi / 86400.0
    )
    ecc = np.array([rec.ECCENTRICITY for rec in records], dtype=np.float64)
    semi_major_km = np.cbrt(MU_WGS72_KM3_S2 / (n_rad_s * n_rad_s))
    r_perigee = semi_major_km * (1.0 - ecc)
    r_apogee = semi_major_km * (1.0 + ecc)
    return r_perigee, r_apogee


def build_hoots_mask(
    records: Sequence[OMMRecord],
    threshold_km: float,
    shell_margin_km: float = 50.0,
) -> BoolArray:
    """Return symmetric (N, N) boolean mask of pairs surviving Stage 0 Hoots shell filter."""
    r_p, r_a = compute_apsis_bounds(records)
    max_rp = np.maximum(r_p[:, None], r_p[None, :])
    min_ra = np.minimum(r_a[:, None], r_a[None, :])
    allowed: BoolArray = (max_rp - min_ra) <= (threshold_km + shell_margin_km)
    np.fill_diagonal(allowed, False)
    return allowed


@dataclass(frozen=True, slots=True)
class ScreeningStats:
    """Execution diagnostics and provenance counters for a catalog screening run."""

    num_objects: int
    num_epochs: int
    total_pairs: int
    hoots_pairs_surviving: int
    hoots_pairs_pruned: int
    coarse_candidate_intervals: int
    refined_encounters: int
    errored_grid_states: int
    grid_propagations: int
    refinement_pair_calls: int
    total_propagations: int
    wall_time_s: float
    peak_rss_mb: float


@dataclass(frozen=True, slots=True)
class ScreeningResult:
    """Output of multi-satellite catalog screening: encounters + run diagnostics."""

    encounters: list[PairEncounter]
    stats: ScreeningStats


class _CountingPropagator:
    """Lightweight Propagator wrapper that counts live propagate_pair calls."""

    def __init__(self, inner: Propagator) -> None:
        self._inner = inner
        self.pair_calls = 0

    @property
    def num_objects(self) -> int:
        return self._inner.num_objects

    def propagate_grid(self, t0: datetime, offsets_s: FloatArray) -> GridState:
        return self._inner.propagate_grid(t0, offsets_s)

    def propagate_pair(
        self,
        idx_a: int,
        idx_b: int,
        t0: datetime,
        offset_s: float,
    ) -> PairState:
        self.pair_calls += 1
        return self._inner.propagate_pair(idx_a, idx_b, t0, offset_s)


def _peak_rss_mb() -> float:
    """Return process peak resident set size in MiB across macOS and Linux."""
    ru_maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return ru_maxrss / (1024.0 * 1024.0)
    return ru_maxrss / 1024.0


def count_hoots_surviving_pairs(
    r_p: FloatArray,
    r_a: FloatArray,
    margin_km: float,
) -> int:
    """Count unordered pairs (i < j) surviving Stage 0 Hoots filter in O(N log N) time & O(N) RAM.

    Two shells [r_p[i], r_a[i]] and [r_p[j], r_a[j]] are disjoint (pruned) iff
    r_a[i] + margin_km < r_p[j] or r_a[j] + margin_km < r_p[i].
    """
    n = len(r_p)
    if n < 2:
        return 0
    total_pairs = n * (n - 1) // 2
    rp_sorted = np.sort(r_p)
    # For each object i, count objects j with r_p[j] > r_a[i] + margin_km (strictly above shell i).
    # Since r_p[i] <= r_a[i] <= r_a[i] + margin_km, object i is never counted in its own tail.
    above_counts = n - np.searchsorted(rp_sorted, r_a + margin_km, side="right")
    pruned_pairs = int(np.sum(above_counts))
    return total_pairs - pruned_pairs


_HASH_BIAS: int = 1 << 20
_HASH_STRIDE_Y: int = 1 << 21
_HASH_STRIDE_X: int = 1 << 42
_FORWARD_NEIGHBOR_DELTAS: tuple[int, ...] = tuple(
    dx * _HASH_STRIDE_X + dy * _HASH_STRIDE_Y + dz
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx, dy, dz) > (0, 0, 0)
)


def _spatial_hash_pairs(positions: FloatArray, r_coarse_km: float) -> IntPArray:
    """Exact 3D spatial-hash broad-phase returning unordered local pairs with ||r_i - r_j|| <= r."""
    n = positions.shape[0]
    if n < 2:
        return np.empty((0, 2), dtype=np.intp)

    r2 = r_coarse_km * r_coarse_km
    cell_size = max(r_coarse_km, 1e-6)
    coords = np.floor(positions / cell_size).astype(np.int64)
    # Guard against extreme outlier coordinates exceeding 21-bit packed key range
    if np.any(np.abs(coords) >= _HASH_BIAS - 2):
        # Fallback to direct pairwise check for tiny sets or clamp-safe dict hashing
        buckets: dict[tuple[int, int, int], list[int]] = {}
        for idx in range(n):
            key_t = (int(coords[idx, 0]), int(coords[idx, 1]), int(coords[idx, 2]))
            buckets.setdefault(key_t, []).append(idx)
        cand_a_fb: list[int] = []
        cand_b_fb: list[int] = []
        for (cx, cy, cz), members in buckets.items():
            m = len(members)
            for i in range(m):
                for j in range(i + 1, m):
                    cand_a_fb.append(members[i])
                    cand_b_fb.append(members[j])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if (dx, dy, dz) <= (0, 0, 0):
                            continue
                        nbs = buckets.get((cx + dx, cy + dy, cz + dz))
                        if nbs is not None:
                            for a_i in members:
                                for b_i in nbs:
                                    cand_a_fb.append(a_i)
                                    cand_b_fb.append(b_i)
        if not cand_a_fb:
            return np.empty((0, 2), dtype=np.intp)
        ia = np.asarray(cand_a_fb, dtype=np.intp)
        ib = np.asarray(cand_b_fb, dtype=np.intp)
        diff = positions[ib] - positions[ia]
        keep = np.einsum("ij,ij->i", diff, diff) <= r2
        ia, ib = ia[keep], ib[keep]
        if len(ia) == 0:
            return np.empty((0, 2), dtype=np.intp)
        return np.column_stack((np.minimum(ia, ib), np.maximum(ia, ib)))

    keys = (
        (coords[:, 0] + _HASH_BIAS) * _HASH_STRIDE_X
        + (coords[:, 1] + _HASH_BIAS) * _HASH_STRIDE_Y
        + (coords[:, 2] + _HASH_BIAS)
    )
    order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    uniq_keys, starts, counts = np.unique(sorted_keys, return_index=True, return_counts=True)
    n_cells = len(uniq_keys)

    pair_a_parts: list[IntPArray] = []
    pair_b_parts: list[IntPArray] = []

    # 1. Intra-cell pairs
    multi_cells = np.flatnonzero(counts >= 2)
    for c_idx in multi_cells:
        s = int(starts[c_idx])
        cnt = int(counts[c_idx])
        cell_members = order[s : s + cnt]
        ii, jj = np.triu_indices(cnt, k=1)
        pair_a_parts.append(cell_members[ii])
        pair_b_parts.append(cell_members[jj])

    # 2. Forward half-space neighbor cell pairs (13 offsets)
    for delta in _FORWARD_NEIGHBOR_DELTAS:
        target_keys = uniq_keys + delta
        pos = np.searchsorted(uniq_keys, target_keys)
        valid = pos < n_cells
        if not np.any(valid):
            continue
        v_src = np.flatnonzero(valid)
        v_dst = pos[v_src]
        match = uniq_keys[v_dst] == target_keys[v_src]
        if not np.any(match):
            continue
        for src_c, dst_c in zip(v_src[match], v_dst[match], strict=True):
            s1, c1 = int(starts[src_c]), int(counts[src_c])
            s2, c2 = int(starts[dst_c]), int(counts[dst_c])
            m1 = order[s1 : s1 + c1]
            m2 = order[s2 : s2 + c2]
            pair_a_parts.append(np.repeat(m1, c2))
            pair_b_parts.append(np.tile(m2, c1))

    if not pair_a_parts:
        return np.empty((0, 2), dtype=np.intp)

    ia = np.concatenate(pair_a_parts)
    ib = np.concatenate(pair_b_parts)
    diff = positions[ib] - positions[ia]
    dist2 = np.einsum("ij,ij->i", diff, diff)
    keep = dist2 <= r2
    ia = ia[keep]
    ib = ib[keep]
    if len(ia) == 0:
        return np.empty((0, 2), dtype=np.intp)
    lo = np.minimum(ia, ib)
    hi = np.maximum(ia, ib)
    return np.column_stack((lo, hi))


def _query_epoch_pairs(
    grid: GridState,
    epoch_idx: int,
    r_coarse_km: float,
    hoots_bounds: tuple[FloatArray, FloatArray, float] | None,
    primary_mask: NDArray[np.bool_] | None = None,
) -> IntPArray:
    """Run Stage 1 spatial-hash broad-phase query at epoch_idx, skipping errored/NaN states."""
    err_k = grid.errors[:, epoch_idx]
    has_errors = bool(np.any(err_k != 0))
    if has_errors:
        valid_idx = np.flatnonzero(err_k == 0)
        if len(valid_idx) < 2:
            return np.empty((0, 2), dtype=np.intp)
        positions = grid.r[valid_idx, epoch_idx, :]
    else:
        valid_idx = np.arange(grid.r.shape[0], dtype=np.intp)
        positions = grid.r[:, epoch_idx, :]

    if primary_mask is not None:
        valid_primaries = np.flatnonzero(primary_mask[valid_idx])
        if len(valid_primaries) == 0:
            return np.empty((0, 2), dtype=np.intp)
        r2 = r_coarse_km * r_coarse_km
        pair_a_list: list[IntPArray] = []
        pair_b_list: list[IntPArray] = []
        for p_local in valid_primaries:
            diff = positions - positions[p_local]
            dist2 = np.einsum("ij,ij->i", diff, diff)
            nbs = np.flatnonzero(dist2 <= r2)
            nbs = nbs[nbs != p_local]
            if len(nbs) == 0:
                continue
            g_p = int(valid_idx[p_local])
            g_nbs = valid_idx[nbs]
            p_arr = np.full(len(g_nbs), g_p, dtype=np.intp)
            pair_a_list.append(np.minimum(p_arr, g_nbs))
            pair_b_list.append(np.maximum(p_arr, g_nbs))
        if not pair_a_list:
            return np.empty((0, 2), dtype=np.intp)
        pairs: IntPArray = np.unique(
            np.column_stack((np.concatenate(pair_a_list), np.concatenate(pair_b_list))),
            axis=0,
        )
    else:
        local_pairs = _spatial_hash_pairs(positions, r_coarse_km)
        if len(local_pairs) == 0:
            return np.empty((0, 2), dtype=np.intp)
        pairs = valid_idx[local_pairs] if has_errors else local_pairs
        lo = np.minimum(pairs[:, 0], pairs[:, 1])
        hi = np.maximum(pairs[:, 0], pairs[:, 1])
        pairs = np.column_stack((lo, hi))

    if hoots_bounds is not None:
        r_p, r_a, margin_km = hoots_bounds
        keep = (
            np.maximum(r_p[pairs[:, 0]], r_p[pairs[:, 1]])
            - np.minimum(r_a[pairs[:, 0]], r_a[pairs[:, 1]])
        ) <= margin_km
        pairs = pairs[keep]
    return pairs


def _resolve_chunk_hours(
    n_obj: int,
    coarse_step_s: float,
    chunk_hours: float | None,
    *,
    target_grid_bytes: int = 120_000_000,
) -> float | None:
    """Return explicit chunk_hours, or auto-chunk large catalogs to bound GridState RAM."""
    if chunk_hours is not None:
        return chunk_hours
    if n_obj < 2000:
        return None
    # GridState uses ~52 bytes per (object, epoch) in float64 r/v + int32 errors.
    max_epochs = max(2, target_grid_bytes // max(1, 52 * n_obj))
    return max(0.5, (max_epochs * coarse_step_s) / 3600.0)


def _chunk_slices(n_epochs: int, max_steps_per_chunk: int) -> list[tuple[int, int]]:
    """Partition epoch indices [0, n_epochs) into overlapping chunks sharing 1 boundary epoch."""
    if n_epochs <= 1 or max_steps_per_chunk <= 0 or n_epochs <= max_steps_per_chunk + 1:
        return [(0, n_epochs)]
    slices: list[tuple[int, int]] = []
    start = 0
    while start < n_epochs - 1:
        end = min(start + max_steps_per_chunk + 1, n_epochs)
        slices.append((start, end))
        if end >= n_epochs:
            break
        start = end - 1
    return slices


def _refine_interval_task(
    args: tuple[
        _CountingPropagator,
        int,
        int,
        datetime,
        float,
        float,
        float,
        float,
        PairState,
        PairState,
    ],
) -> PairEncounter | None:
    prop, idx_a, idx_b, t0, t_l, t_r, xtol, thresh, st_l, st_r = args
    return refine_interval(
        prop,
        idx_a,
        idx_b,
        t0,
        t_l,
        t_r,
        xtol=xtol,
        threshold_km=thresh,
        state_left=st_l,
        state_right=st_r,
    )


def screen_catalog(
    propagator: Propagator,
    config: ScreeningConfig,
    records: Sequence[OMMRecord] | None = None,
    *,
    primary_indices: Sequence[int] | None = None,
    xtol: float = 1e-4,
    dedup_tol_s: float = 1e-2,
    chunk_hours: float | None = None,
    max_workers: int = 1,
) -> ScreeningResult:
    """Screen object pairs in propagator using Stage 0 Hoots, Stage 1 spatial-hash, Stage 2 TCA.

    Pass ``primary_indices`` to run 1-to-many / M-to-N screening (only pairs involving at
    least one primary object are evaluated against the full catalog; Hoots-pruned non-primaries
    are skipped before SGP4 propagation). Pass ``chunk_hours`` (e.g. ``24.0``) to propagate and
    screen in overlapping time chunks; catalogs with ``N >= 2,000`` auto-chunk to keep grid RAM
    under ~240 MB. Pass ``max_workers > 1`` to parallelize Stage 2 ``brentq`` refinement.
    """
    t_wall_start = time.perf_counter()
    n_obj = propagator.num_objects
    if records is not None and len(records) != n_obj:
        msg = f"records length ({len(records)}) does not match propagator.num_objects ({n_obj})"
        raise ValueError(msg)
    if chunk_hours is not None and chunk_hours <= 0.0:
        msg = f"chunk_hours must be strictly positive, got {chunk_hours}"
        raise ValueError(msg)
    if max_workers < 1:
        msg = f"max_workers must be >= 1, got {max_workers}"
        raise ValueError(msg)

    primary_mask: NDArray[np.bool_] | None = None
    unique_primaries: list[int] = []
    if primary_indices is not None:
        primary_mask = np.zeros(n_obj, dtype=bool)
        for p_idx in primary_indices:
            if p_idx < 0 or p_idx >= n_obj:
                msg = f"primary_indices entry {p_idx} out of bounds for {n_obj} objects"
                raise ValueError(msg)
            primary_mask[p_idx] = True
        unique_primaries = [int(i) for i in np.flatnonzero(primary_mask)]

    offsets_s = build_time_grid(config)
    n_epochs = len(offsets_s)
    total_pairs = n_obj * (n_obj - 1) // 2
    eff_thresh = config.effective_threshold_km

    if records is not None and n_obj >= 2:
        r_p, r_a = compute_apsis_bounds(records)
        hoots_margin = eff_thresh + config.shell_margin_km
        hoots_bounds: tuple[FloatArray, FloatArray, float] | None = (r_p, r_a, hoots_margin)
        hoots_surviving = count_hoots_surviving_pairs(r_p, r_a, hoots_margin)
        hoots_pruned = total_pairs - hoots_surviving
    else:
        hoots_bounds = None
        hoots_surviving = total_pairs
        hoots_pruned = 0

    if n_obj < 2 or hoots_surviving == 0 or (primary_mask is not None and not unique_primaries):
        grid = propagator.propagate_grid(config.t_start, offsets_s)
        errored_states = int(np.count_nonzero(grid.errors != 0))
        grid_props = n_obj * n_epochs
        wall_s = time.perf_counter() - t_wall_start
        return ScreeningResult(
            encounters=[],
            stats=ScreeningStats(
                num_objects=n_obj,
                num_epochs=n_epochs,
                total_pairs=total_pairs,
                hoots_pairs_surviving=hoots_surviving,
                hoots_pairs_pruned=hoots_pruned,
                coarse_candidate_intervals=0,
                refined_encounters=0,
                errored_grid_states=errored_states,
                grid_propagations=grid_props,
                refinement_pair_calls=0,
                total_propagations=grid_props,
                wall_time_s=wall_s,
                peak_rss_mb=_peak_rss_mb(),
            ),
        )

    # In M-vs-all mode, prune objects that cannot overlap ANY primary's Hoots shell BEFORE SGP4.
    subset_prop_fn = getattr(propagator, "propagate_subset_grid", None)
    active_global_idx: IntPArray | None = None
    active_primary_local: list[int] = []
    if primary_mask is not None and hoots_bounds is not None and callable(subset_prop_fn):
        r_p_all, r_a_all, h_margin = hoots_bounds
        keep_obj = primary_mask.copy()
        for p_idx in unique_primaries:
            overlaps_p = (
                np.maximum(r_p_all, r_p_all[p_idx]) - np.minimum(r_a_all, r_a_all[p_idx])
            ) <= h_margin
            keep_obj |= overlaps_p
        active_global_idx = np.flatnonzero(keep_obj)
        active_primary_local = [int(i) for i in np.flatnonzero(primary_mask[active_global_idx])]
        n_prop_obj = len(active_global_idx)
    else:
        n_prop_obj = n_obj

    effective_chunk_hours = _resolve_chunk_hours(n_prop_obj, config.coarse_step_s, chunk_hours)
    if effective_chunk_hours is not None:
        max_steps = max(1, round((effective_chunk_hours * 3600.0) / config.coarse_step_s))
        chunks = _chunk_slices(n_epochs, max_steps)
    else:
        chunks = [(0, n_epochs)]

    r_coarse = config.coarse_radius_km
    r_coarse_sq = r_coarse * r_coarse
    counting_prop = _CountingPropagator(propagator)
    cov_fn = getattr(propagator, "covariance_teme_at", None)
    raw_hits: list[PairEncounter] = []
    total_errored_states = 0
    total_grid_props = 0
    total_flagged_intervals = 0

    use_vectorized_primary_chunk = primary_mask is not None and len(unique_primaries) <= 64

    for chunk_idx, (c_start, c_end) in enumerate(chunks):
        chunk_offsets = offsets_s[c_start:c_end]
        chunk_len = len(chunk_offsets)
        if active_global_idx is not None and callable(subset_prop_fn):
            grid = subset_prop_fn(active_global_idx, config.t_start, chunk_offsets)
            local_to_global = active_global_idx
            primaries_local = active_primary_local
        else:
            grid = propagator.propagate_grid(config.t_start, chunk_offsets)
            local_to_global = np.arange(n_obj, dtype=np.intp)
            primaries_local = unique_primaries

        total_errored_states += int(np.count_nonzero(grid.errors != 0))
        total_grid_props += len(local_to_global) * chunk_len

        flagged_local_intervals: set[tuple[int, int, int]] = set()
        pairs_first_local: list[tuple[int, int]] = []
        pairs_last_local: list[tuple[int, int]] = []

        rust_chunk_intervals: list[tuple[int, int, int]] | None = None
        if use_vectorized_primary_chunk:
            # Vectorized chunk-wide distance check against each primary (zero cKDTree rebuilds)
            r_grid_all = grid.r  # (N_sub, T_chunk, 3)
            err_all = grid.errors  # (N_sub, T_chunk)
            valid_all = err_all == 0
            for p_loc in primaries_local:
                p_valid = valid_all[p_loc]
                if not np.any(p_valid):
                    continue
                rp0 = r_grid_all[p_loc, :, 0]
                rp1 = r_grid_all[p_loc, :, 1]
                rp2 = r_grid_all[p_loc, :, 2]
                dist2 = (r_grid_all[:, :, 0] - rp0) ** 2
                dist2 += (r_grid_all[:, :, 1] - rp1) ** 2
                dist2 += (r_grid_all[:, :, 2] - rp2) ** 2
                hit_mask = (dist2 <= r_coarse_sq) & valid_all & p_valid[None, :]
                hit_mask[p_loc, :] = False
                obj_hits, k_hits = np.nonzero(hit_mask)
                if len(obj_hits) == 0:
                    continue
                if hoots_bounds is not None:
                    r_p_h, r_a_h, h_m = hoots_bounds
                    g_p = int(local_to_global[p_loc])
                    g_o = local_to_global[obj_hits]
                    h_keep = (
                        np.maximum(r_p_h[g_p], r_p_h[g_o]) - np.minimum(r_a_h[g_p], r_a_h[g_o])
                    ) <= h_m
                    obj_hits = obj_hits[h_keep]
                    k_hits = k_hits[h_keep]
                for o_raw, k_raw in zip(obj_hits.tolist(), k_hits.tolist(), strict=True):
                    la, lb = (
                        (p_loc, o_raw)
                        if local_to_global[p_loc] < local_to_global[o_raw]
                        else (o_raw, p_loc)
                    )
                    if chunk_idx == 0 and k_raw == 0:
                        pairs_first_local.append((la, lb))
                    if chunk_idx == len(chunks) - 1 and k_raw == chunk_len - 1:
                        pairs_last_local.append((la, lb))
                    if k_raw > 0 and err_all[la, k_raw - 1] == 0 and err_all[lb, k_raw - 1] == 0:
                        flagged_local_intervals.add((la, lb, k_raw - 1))
                    if (
                        k_raw < chunk_len - 1
                        and err_all[la, k_raw + 1] == 0
                        and err_all[lb, k_raw + 1] == 0
                    ):
                        flagged_local_intervals.add((la, lb, k_raw))
        else:
            local_primary_mask = primary_mask[local_to_global] if primary_mask is not None else None
            local_hoots = (
                (
                    hoots_bounds[0][local_to_global],
                    hoots_bounds[1][local_to_global],
                    hoots_bounds[2],
                )
                if hoots_bounds is not None
                else None
            )
            rust_res = (
                rust_screen_chunk_broadphase(
                    grid.r, grid.v, grid.errors, chunk_offsets, r_coarse, local_hoots
                )
                if local_primary_mask is None
                else None
            )
            if rust_res is not None:
                rust_chunk_intervals, r_first, r_last = rust_res
                if chunk_idx == 0:
                    pairs_first_local = r_first
                if chunk_idx == len(chunks) - 1:
                    pairs_last_local = r_last
            else:
                for k in range(chunk_len):
                    pairs_k = _query_epoch_pairs(grid, k, r_coarse, local_hoots, local_primary_mask)
                    if chunk_idx == 0 and k == 0:
                        pairs_first_local = [(int(a), int(b)) for a, b in pairs_k]
                    if chunk_idx == len(chunks) - 1 and k == chunk_len - 1:
                        pairs_last_local = [(int(a), int(b)) for a, b in pairs_k]

                    for idx_a_raw, idx_b_raw in pairs_k:
                        la = int(idx_a_raw)
                        lb = int(idx_b_raw)
                        if k > 0 and grid.errors[la, k - 1] == 0 and grid.errors[lb, k - 1] == 0:
                            flagged_local_intervals.add((la, lb, k - 1))
                        if (
                            k < chunk_len - 1
                            and grid.errors[la, k + 1] == 0
                            and grid.errors[lb, k + 1] == 0
                        ):
                            flagged_local_intervals.add((la, lb, k))

        total_flagged_intervals += (
            len(rust_chunk_intervals)
            if rust_chunk_intervals is not None
            else len(flagged_local_intervals)
        )
        r_grid = grid.r
        v_grid = grid.v

        # Vectorized endpoint range-rate filter before launching brentq tasks
        refine_tasks: list[
            tuple[
                _CountingPropagator,
                int,
                int,
                datetime,
                float,
                float,
                float,
                float,
                PairState,
                PairState,
            ]
        ] = []
        if rust_chunk_intervals is not None:
            for la, lb, k in rust_chunk_intervals:
                ga = int(local_to_global[la])
                gb = int(local_to_global[lb])
                if ga > gb:
                    ga, gb = gb, ga
                    la, lb = lb, la
                refine_tasks.append(
                    (
                        counting_prop,
                        ga,
                        gb,
                        config.t_start,
                        float(chunk_offsets[k]),
                        float(chunk_offsets[k + 1]),
                        xtol,
                        eff_thresh,
                        _pair_state_from_grid(grid, la, lb, k),
                        _pair_state_from_grid(grid, la, lb, k + 1),
                    )
                )
        else:
            sorted_flagged = sorted(flagged_local_intervals)
            if sorted_flagged:
                arr_flag = np.asarray(sorted_flagged, dtype=np.intp)
                la_arr = arr_flag[:, 0]
                lb_arr = arr_flag[:, 1]
                k_arr = arr_flag[:, 2]
                dt_arr = chunk_offsets[k_arr + 1] - chunk_offsets[k_arr]
                dr_l_arr = r_grid[lb_arr, k_arr] - r_grid[la_arr, k_arr]
                dv_l_arr = v_grid[lb_arr, k_arr] - v_grid[la_arr, k_arr]
                f_l_arr = np.einsum("ij,ij->i", dr_l_arr, dv_l_arr)
                dr_r_arr = r_grid[lb_arr, k_arr + 1] - r_grid[la_arr, k_arr + 1]
                dv_r_arr = v_grid[lb_arr, k_arr + 1] - v_grid[la_arr, k_arr + 1]
                f_r_arr = np.einsum("ij,ij->i", dr_r_arr, dv_r_arr)

                skip_mask = (dt_arr <= 300.0) & (
                    ((f_l_arr < -1e-8) & (f_r_arr < -1e-8))
                    | ((f_l_arr > 1e-8) & (f_r_arr > 1e-8))
                    | ((f_l_arr > 1e-8) & (f_r_arr < -1e-8))
                )
                for idx_item in np.flatnonzero(~skip_mask):
                    la = int(la_arr[idx_item])
                    lb = int(lb_arr[idx_item])
                    k = int(k_arr[idx_item])
                    ga = int(local_to_global[la])
                    gb = int(local_to_global[lb])
                    if ga > gb:
                        ga, gb = gb, ga
                        la, lb = lb, la
                    refine_tasks.append(
                        (
                            counting_prop,
                            ga,
                            gb,
                            config.t_start,
                            float(chunk_offsets[k]),
                            float(chunk_offsets[k + 1]),
                            xtol,
                            eff_thresh,
                            _pair_state_from_grid(grid, la, lb, k),
                            _pair_state_from_grid(grid, la, lb, k + 1),
                        )
                    )

        if max_workers > 1 and len(refine_tasks) > 4:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                refined_results = list(pool.map(_refine_interval_task, refine_tasks))
        else:
            refined_results = [_refine_interval_task(task) for task in refine_tasks]

        for enc in refined_results:
            if enc is None:
                continue
            cov_tca: FloatArray | None = None
            if config.mahalanobis_sigma is not None and callable(cov_fn):
                st_tca = counting_prop.propagate_pair(enc.idx_a, enc.idx_b, enc.tca_utc, 0.0)
                if st_tca.err_a == 0 and st_tca.err_b == 0:
                    ca: FloatArray | None = cov_fn(enc.idx_a, enc.tca_utc, st_tca.r_a, st_tca.v_a)
                    cb: FloatArray | None = cov_fn(enc.idx_b, enc.tca_utc, st_tca.r_b, st_tca.v_b)
                    if ca is not None and cb is not None:
                        cov_tca = ca + cb
                    elif ca is not None:
                        cov_tca = ca
                    elif cb is not None:
                        cov_tca = cb
            if evaluate_screening_volume(enc, config, cov_teme_km2=cov_tca):
                raw_hits.append(enc)

        # Global window boundary checks (t_start receding, t_end approaching).
        if chunk_idx == 0:
            for la, lb in set(pairs_first_local):
                ga = int(local_to_global[la])
                gb = int(local_to_global[lb])
                if ga > gb:
                    ga, gb = gb, ga
                    la, lb = lb, la
                st0 = _pair_state_from_grid(grid, la, lb, 0)
                if (
                    st0.err_a == 0
                    and st0.err_b == 0
                    and float(np.linalg.norm(st0.r_b - st0.r_a)) <= eff_thresh
                    and _range_rate_numerator(st0) >= 0.0
                ):
                    enc0 = _pair_encounter_from_state(
                        ga, gb, config.t_start, float(chunk_offsets[0]), st0
                    )
                    if evaluate_screening_volume(enc0, config):
                        raw_hits.append(enc0)

        if chunk_idx == len(chunks) - 1 and n_epochs > 1:
            last = chunk_len - 1
            for la, lb in set(pairs_last_local):
                ga = int(local_to_global[la])
                gb = int(local_to_global[lb])
                if ga > gb:
                    ga, gb = gb, ga
                    la, lb = lb, la
                st_end = _pair_state_from_grid(grid, la, lb, last)
                if (
                    st_end.err_a == 0
                    and st_end.err_b == 0
                    and float(np.linalg.norm(st_end.r_b - st_end.r_a)) <= eff_thresh
                    and _range_rate_numerator(st_end) <= 0.0
                ):
                    enc_end = _pair_encounter_from_state(
                        ga, gb, config.t_start, float(chunk_offsets[last]), st_end
                    )
                    if evaluate_screening_volume(enc_end, config):
                        raw_hits.append(enc_end)

        del grid, r_grid, v_grid

    encounters = deduplicate_encounters(raw_hits, tol_s=dedup_tol_s)
    wall_s = time.perf_counter() - t_wall_start
    total_props = total_grid_props + 2 * counting_prop.pair_calls
    stats = ScreeningStats(
        num_objects=n_obj,
        num_epochs=n_epochs,
        total_pairs=total_pairs,
        hoots_pairs_surviving=hoots_surviving,
        hoots_pairs_pruned=hoots_pruned,
        coarse_candidate_intervals=total_flagged_intervals,
        refined_encounters=len(encounters),
        errored_grid_states=total_errored_states,
        grid_propagations=total_grid_props,
        refinement_pair_calls=counting_prop.pair_calls,
        total_propagations=total_props,
        wall_time_s=wall_s,
        peak_rss_mb=_peak_rss_mb(),
    )
    logger.info(
        "Screened %d objects (%d epochs): hoots %d/%d, intervals=%d, hits=%d in %.3fs",
        n_obj,
        n_epochs,
        hoots_surviving,
        total_pairs,
        total_flagged_intervals,
        len(encounters),
        wall_s,
    )
    return ScreeningResult(encounters=encounters, stats=stats)


def _omm_fingerprint(rec: OMMRecord) -> tuple[object, ...]:
    """Deterministic orbital-element fingerprint for delta-catalog change detection."""
    return (
        rec.EPOCH,
        rec.MEAN_MOTION,
        rec.ECCENTRICITY,
        rec.INCLINATION,
        rec.RA_OF_ASC_NODE,
        rec.ARG_OF_PERICENTER,
        rec.MEAN_ANOMALY,
        rec.BSTAR,
        rec.MEAN_MOTION_DOT,
        rec.MEAN_MOTION_DDOT,
    )


def screen_catalog_delta(
    propagator: Propagator,
    config: ScreeningConfig,
    prev_records: Sequence[OMMRecord],
    curr_records: Sequence[OMMRecord],
    prev_encounters: Sequence[PairEncounter],
    *,
    xtol: float = 1e-4,
    dedup_tol_s: float = 1e-2,
    chunk_hours: float | None = None,
    max_workers: int = 1,
) -> ScreeningResult:
    """Incrementally rescreen only objects whose OMM elements were added or updated.

    Preserves previous encounters between unchanged object pairs (remapped to their new
    indices in ``curr_records``) and screens ``changed_indices`` against the full updated
    catalog via M-vs-all screening, producing the exact same encounter set as a full rescreen
    for the same screening window and configuration.
    """
    prev_by_id = {rec.NORAD_CAT_ID: _omm_fingerprint(rec) for rec in prev_records}
    curr_id_to_idx = {rec.NORAD_CAT_ID: idx for idx, rec in enumerate(curr_records)}

    changed_indices: list[int] = []
    changed_ids: set[str] = set()
    for idx, rec in enumerate(curr_records):
        nid = rec.NORAD_CAT_ID
        if prev_by_id.get(nid) != _omm_fingerprint(rec):
            changed_indices.append(idx)
            changed_ids.add(nid)

    # Retain previous encounters where both objects still exist and neither changed
    preserved: list[PairEncounter] = []
    for enc in prev_encounters:
        if enc.idx_a >= len(prev_records) or enc.idx_b >= len(prev_records):
            continue
        id_a = prev_records[enc.idx_a].NORAD_CAT_ID
        id_b = prev_records[enc.idx_b].NORAD_CAT_ID
        if id_a in changed_ids or id_b in changed_ids:
            continue
        new_a = curr_id_to_idx.get(id_a)
        new_b = curr_id_to_idx.get(id_b)
        if new_a is None or new_b is None:
            continue
        if new_a > new_b:
            new_a, new_b = new_b, new_a
        preserved.append(
            PairEncounter(
                idx_a=new_a,
                idx_b=new_b,
                tca_offset_s=enc.tca_offset_s,
                tca_utc=enc.tca_utc,
                miss_distance_km=enc.miss_distance_km,
                relative_speed_kms=enc.relative_speed_kms,
                rel_pos_teme_km=enc.rel_pos_teme_km,
                rel_vel_teme_kms=enc.rel_vel_teme_kms,
                rel_pos_ric_km=enc.rel_pos_ric_km,
                rel_vel_ric_kms=enc.rel_vel_ric_kms,
            )
        )

    if not changed_indices:
        t0 = time.perf_counter()
        n_obj = len(curr_records)
        return ScreeningResult(
            encounters=deduplicate_encounters(preserved, tol_s=dedup_tol_s),
            stats=ScreeningStats(
                num_objects=n_obj,
                num_epochs=len(build_time_grid(config)),
                total_pairs=n_obj * (n_obj - 1) // 2,
                hoots_pairs_surviving=0,
                hoots_pairs_pruned=0,
                coarse_candidate_intervals=0,
                refined_encounters=len(preserved),
                errored_grid_states=0,
                grid_propagations=0,
                refinement_pair_calls=0,
                total_propagations=0,
                wall_time_s=time.perf_counter() - t0,
                peak_rss_mb=_peak_rss_mb(),
            ),
        )

    delta_res = screen_catalog(
        propagator,
        config,
        records=curr_records,
        primary_indices=changed_indices,
        xtol=xtol,
        dedup_tol_s=dedup_tol_s,
        chunk_hours=chunk_hours,
        max_workers=max_workers,
    )
    merged = deduplicate_encounters([*preserved, *delta_res.encounters], tol_s=dedup_tol_s)
    return ScreeningResult(encounters=merged, stats=delta_res.stats)


def _object_summary(
    record: OMMRecord,
    tca_utc: datetime,
    max_element_age_days: float,
    maneuver_jump: ManeuverJump | None = None,
) -> ObjectSummary:
    age_days = record.element_age_days(tca_utc)
    return ObjectSummary(
        OBJECT_DESIGNATOR=record.NORAD_CAT_ID,
        OBJECT_NAME=record.OBJECT_NAME,
        INTERNATIONAL_DESIGNATOR=record.OBJECT_ID,
        EPOCH=record.EPOCH,
        ELEMENT_AGE_DAYS=age_days,
        STALE_WARNING=abs(age_days) > max_element_age_days,
        FRESHNESS_TIER=classify_freshness(age_days),
        ESTIMATED_INTRACK_DRIFT_KM=estimate_intrack_drift_km(age_days),
        MANEUVER_FLAG=maneuver_jump is not None,
        MANEUVER_DELTA_A_KM=maneuver_jump.DELTA_A_KM if maneuver_jump is not None else None,
        MANEUVER_DELTA_N_REV_DAY=(
            maneuver_jump.DELTA_N_REV_DAY if maneuver_jump is not None else None
        ),
    )


def build_conjunction_candidates(
    encounters: Sequence[PairEncounter],
    records: Sequence[OMMRecord],
    config: ScreeningConfig,
    *,
    catalog_sha256: str,
    creation_date: datetime | None = None,
    propagator_name: str = "SGP4_WGS72",
    maneuver_jumps: Mapping[str, ManeuverJump] | None = None,
    hbr_km: float = 0.02,
    compute_pc_max: bool = True,
    propagator: Propagator | None = None,
    pc_method: PcMethod = "foster",
    cov_cross_correlation: float = 0.0,
) -> list[ConjunctionCandidate]:
    """Convert refined PairEncounter records into validated ConjunctionCandidate models."""
    created_utc = creation_date.astimezone(UTC) if creation_date is not None else datetime.now(UTC)
    cfg_sha = config.config_sha256()
    jumps = maneuver_jumps or {}
    cov_fn = getattr(propagator, "covariance_teme_at", None) if propagator is not None else None
    candidates: list[ConjunctionCandidate] = []
    for enc in encounters:
        rec1 = records[enc.idx_a]
        rec2 = records[enc.idx_b]
        obj1 = _object_summary(
            rec1,
            enc.tca_utc,
            config.max_element_age_days,
            maneuver_jump=jumps.get(rec1.NORAD_CAT_ID),
        )
        obj2 = _object_summary(
            rec2,
            enc.tca_utc,
            config.max_element_age_days,
            maneuver_jump=jumps.get(rec2.NORAD_CAT_ID),
        )
        combined_drift = (
            combine_intrack_drift_km(
                obj1.ESTIMATED_INTRACK_DRIFT_KM,
                obj2.ESTIMATED_INTRACK_DRIFT_KM,
            )
            if obj1.ESTIMATED_INTRACK_DRIFT_KM is not None
            and obj2.ESTIMATED_INTRACK_DRIFT_KM is not None
            else None
        )
        pc_val: float | None = None
        pc_max_val: float | None = None
        cov_source: str | None = None
        if propagator is not None and callable(cov_fn):
            pair_tca = propagator.propagate_pair(enc.idx_a, enc.idx_b, enc.tca_utc, 0.0)
            if pair_tca.err_a == 0 and pair_tca.err_b == 0:
                cov_a: FloatArray | None = cov_fn(
                    enc.idx_a, enc.tca_utc, pair_tca.r_a, pair_tca.v_a
                )
                cov_b: FloatArray | None = cov_fn(
                    enc.idx_b, enc.tca_utc, pair_tca.r_b, pair_tca.v_b
                )
                if cov_a is not None and cov_b is not None:
                    combined_cov = combine_covariances_casali(
                        cov_a, cov_b, rho=cov_cross_correlation
                    )
                    cov_source = (
                        "CCSDS_EPHEMERIS_COMBINED_CASALI"
                        if cov_cross_correlation != 0.0
                        else "CCSDS_EPHEMERIS_COMBINED"
                    )
                elif cov_a is not None:
                    combined_cov = cov_a
                    cov_source = "CCSDS_EPHEMERIS_PRIMARY_ONLY"
                elif cov_b is not None:
                    combined_cov = cov_b
                    cov_source = "CCSDS_EPHEMERIS_SECONDARY_ONLY"
                else:
                    combined_cov = None
                if combined_cov is not None and enc.relative_speed_kms > 0.0:
                    try:
                        pc_val = compute_pc_2d(
                            enc.rel_pos_teme_km,
                            enc.rel_vel_teme_kms,
                            combined_cov,
                            hbr_km=hbr_km,
                            method=pc_method,
                        ).pc
                    except ValueError:
                        pc_val = None
                        cov_source = None
        if compute_pc_max:
            pc_max_val = compute_alfano_pc_max(enc.miss_distance_km, hbr_km).pc_max
            if cov_source is None:
                cov_source = "NONE_ALFANO_UPPER_BOUND"
        candidates.append(
            ConjunctionCandidate(
                CREATION_DATE=created_utc,
                PROPAGATOR=propagator_name,
                SCREENING_THRESHOLD_KM=config.threshold_km,
                INPUT_CATALOG_SHA256=catalog_sha256,
                CONFIG_SHA256=cfg_sha,
                TCA=enc.tca_utc,
                MISS_DISTANCE_KM=enc.miss_distance_km,
                RELATIVE_SPEED_KMS=enc.relative_speed_kms,
                RELATIVE_POSITION_TEME_KM=enc.rel_pos_teme_km,
                RELATIVE_VELOCITY_TEME_KMS=enc.rel_vel_teme_kms,
                RELATIVE_POSITION_RIC_KM=enc.rel_pos_ric_km,
                RELATIVE_VELOCITY_RIC_KMS=enc.rel_vel_ric_kms,
                COMBINED_INTRACK_DRIFT_KM=combined_drift,
                MANEUVER_WARNING=obj1.MANEUVER_FLAG or obj2.MANEUVER_FLAG,
                HBR_KM=hbr_km if (compute_pc_max or pc_val is not None) else None,
                COLLISION_PROBABILITY=pc_val,
                PC_MAX=pc_max_val,
                COVARIANCE_SOURCE=cov_source,
                OBJECT1=obj1,
                OBJECT2=obj2,
            )
        )
    return candidates
