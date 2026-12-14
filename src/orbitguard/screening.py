"""Three-stage non-skipping conjunction screening: Hoots filter, cKDTree, brentq TCA, and RIC."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from orbitguard.models import ScreeningConfig
from orbitguard.propagator import FloatArray, PairState, Propagator

logger = logging.getLogger(__name__)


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


def compute_ric(
    r_primary: FloatArray,
    v_primary: FloatArray,
    r_rel: FloatArray,
) -> tuple[float, float, float]:
    """Project TEME relative position r_rel into primary's orthonormal RIC (RTN) frame."""
    r_norm = float(np.linalg.norm(r_primary))
    if r_norm == 0.0:
        msg = "Primary position vector has zero magnitude; RIC frame is undefined"
        raise ValueError(msg)
    r_hat = r_primary / r_norm

    h_vec = np.cross(r_primary, v_primary)
    h_norm = float(np.linalg.norm(h_vec))
    if h_norm == 0.0:
        msg = "Primary angular momentum (r x v) is zero; RIC frame is undefined"
        raise ValueError(msg)
    c_hat = h_vec / h_norm
    i_hat = np.cross(c_hat, r_hat)

    return (
        float(np.dot(r_hat, r_rel)),
        float(np.dot(i_hat, r_rel)),
        float(np.dot(c_hat, r_rel)),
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
    ric = compute_ric(state.r_a, state.v_a, r_rel)
    return PairEncounter(
        idx_a=idx_a,
        idx_b=idx_b,
        tca_offset_s=offset_s,
        tca_utc=t0 + timedelta(seconds=offset_s),
        miss_distance_km=miss_km,
        relative_speed_kms=rel_speed_kms,
        rel_pos_teme_km=(float(r_rel[0]), float(r_rel[1]), float(r_rel[2])),
        rel_vel_teme_kms=(float(v_rel[0]), float(v_rel[1]), float(v_rel[2])),
        rel_pos_ric_km=ric,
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
) -> PairEncounter | None:
    """Refine closest approach on [t_left_s, t_right_s] using live propagator states.

    Uses scipy.optimize.brentq on f(t) = r_rel . v_rel = 0 when f changes sign
    from negative (approaching) to positive (receding), falling back to bounded
    minimize_scalar on d^2(t) otherwise. Returns None if any evaluation reports
    a non-zero propagator error code.
    """
    state_left = propagator.propagate_pair(idx_a, idx_b, t0, t_left_s)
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

    # Fallback: check for a strictly interior local minimum (e.g., wide step with multiple extrema)
    # via bounded minimization of d^2(t). Monotonic endpoints are handled by screen_pair.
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
    d2_right = float(np.dot(state_right.r_b - state_right.r_a, state_right.r_b - state_right.r_a))
    candidate_mid_state_raw = propagator.propagate_pair(idx_a, idx_b, t0, t_mid)
    candidate_mid_state: PairState | None = None
    if candidate_mid_state_raw.err_a == 0 and candidate_mid_state_raw.err_b == 0:
        candidate_mid_state = candidate_mid_state_raw
    if candidate_mid_state is not None:
        d2_mid = float(
            np.dot(
                candidate_mid_state.r_b - candidate_mid_state.r_a,
                candidate_mid_state.r_b - candidate_mid_state.r_a,
            )
        )
        if d2_mid < min(d2_left, d2_right):
            candidates.append((t_mid, candidate_mid_state))

    if not candidates:
        return None

    def candidate_d2(item: tuple[float, PairState]) -> float:
        _, state = item
        r_rel = state.r_b - state.r_a
        return float(np.dot(r_rel, r_rel))

    best_t, best_state = min(candidates, key=candidate_d2)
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

    deduped.sort(key=lambda e: (e.miss_distance_km, e.tca_offset_s))
    return deduped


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
