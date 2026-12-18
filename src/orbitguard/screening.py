"""Three-stage non-skipping conjunction screening: Hoots filter, cKDTree, brentq TCA, and RIC."""

from __future__ import annotations

import logging
import resource
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq, minimize_scalar
from scipy.spatial import cKDTree

from orbitguard.models import ConjunctionCandidate, ObjectSummary, OMMRecord, ScreeningConfig
from orbitguard.propagator import FloatArray, GridState, PairState, Propagator

logger = logging.getLogger(__name__)

MU_WGS72_KM3_S2: float = 398600.8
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


def _query_epoch_pairs(
    grid: GridState,
    epoch_idx: int,
    r_coarse_km: float,
    allowed_mask: BoolArray | None,
) -> IntPArray:
    """Run Stage 1 cKDTree.query_pairs at epoch_idx, skipping errored/NaN states."""
    err_k = grid.errors[:, epoch_idx]
    if np.any(err_k != 0):
        valid_idx = np.flatnonzero(err_k == 0)
        if len(valid_idx) < 2:
            return np.empty((0, 2), dtype=np.intp)
        local_pairs = np.asarray(
            cKDTree(grid.r[valid_idx, epoch_idx, :]).query_pairs(
                r=r_coarse_km,
                output_type="ndarray",
            ),
            dtype=np.intp,
        )
        if len(local_pairs) == 0:
            return np.empty((0, 2), dtype=np.intp)
        pairs: IntPArray = valid_idx[local_pairs]
    else:
        pairs = np.asarray(
            cKDTree(grid.r[:, epoch_idx, :]).query_pairs(
                r=r_coarse_km,
                output_type="ndarray",
            ),
            dtype=np.intp,
        )
        if len(pairs) == 0:
            return np.empty((0, 2), dtype=np.intp)

    # Canonicalize so idx_a < idx_b and apply Stage 0 Hoots mask.
    lo = np.minimum(pairs[:, 0], pairs[:, 1])
    hi = np.maximum(pairs[:, 0], pairs[:, 1])
    pairs = np.column_stack((lo, hi))
    if allowed_mask is not None:
        pairs = pairs[allowed_mask[pairs[:, 0], pairs[:, 1]]]
    return pairs


def screen_catalog(
    propagator: Propagator,
    config: ScreeningConfig,
    records: Sequence[OMMRecord] | None = None,
    *,
    xtol: float = 1e-4,
    dedup_tol_s: float = 1e-2,
) -> ScreeningResult:
    """Screen all object pairs in propagator using Stage 0 Hoots, Stage 1 cKDTree, Stage 2 TCA."""
    t_wall_start = time.perf_counter()
    n_obj = propagator.num_objects
    if records is not None and len(records) != n_obj:
        msg = f"records length ({len(records)}) does not match propagator.num_objects ({n_obj})"
        raise ValueError(msg)

    offsets_s = build_time_grid(config)
    n_epochs = len(offsets_s)
    total_pairs = n_obj * (n_obj - 1) // 2

    if records is not None and n_obj >= 2:
        hoots_mask = build_hoots_mask(
            records,
            threshold_km=config.threshold_km,
            shell_margin_km=config.shell_margin_km,
        )
        allowed_mask: BoolArray | None = hoots_mask
        hoots_surviving = int(np.count_nonzero(np.triu(hoots_mask, k=1)))
        hoots_pruned = total_pairs - hoots_surviving
    else:
        allowed_mask = None
        hoots_surviving = total_pairs
        hoots_pruned = 0

    grid = propagator.propagate_grid(config.t_start, offsets_s)
    errored_states = int(np.count_nonzero(grid.errors != 0))
    grid_props = n_obj * n_epochs

    if n_obj < 2 or hoots_surviving == 0:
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

    r_coarse = config.coarse_radius_km
    thresh = config.threshold_km
    flagged_intervals: set[tuple[int, int, int]] = set()
    pairs_first = np.empty((0, 2), dtype=np.intp)
    pairs_last = np.empty((0, 2), dtype=np.intp)

    for k in range(n_epochs):
        pairs_k = _query_epoch_pairs(grid, k, r_coarse, allowed_mask)
        if k == 0:
            pairs_first = pairs_k
        if k == n_epochs - 1:
            pairs_last = pairs_k

        for idx_a_raw, idx_b_raw in pairs_k:
            idx_a = int(idx_a_raw)
            idx_b = int(idx_b_raw)
            if k > 0 and grid.errors[idx_a, k - 1] == 0 and grid.errors[idx_b, k - 1] == 0:
                flagged_intervals.add((idx_a, idx_b, k - 1))
            if (
                k < n_epochs - 1
                and grid.errors[idx_a, k + 1] == 0
                and grid.errors[idx_b, k + 1] == 0
            ):
                flagged_intervals.add((idx_a, idx_b, k))

    counting_prop = _CountingPropagator(propagator)
    raw_hits: list[PairEncounter] = []
    for idx_a, idx_b, k in sorted(flagged_intervals):
        enc = refine_interval(
            counting_prop,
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

    # Window boundary checks (t_start receding, t_end approaching).
    for idx_a_raw, idx_b_raw in pairs_first:
        idx_a = int(idx_a_raw)
        idx_b = int(idx_b_raw)
        st0 = _pair_state_from_grid(grid, idx_a, idx_b, 0)
        if (
            st0.err_a == 0
            and st0.err_b == 0
            and float(np.linalg.norm(st0.r_b - st0.r_a)) <= thresh
            and _range_rate_numerator(st0) >= 0.0
        ):
            raw_hits.append(
                _pair_encounter_from_state(idx_a, idx_b, config.t_start, float(offsets_s[0]), st0)
            )

    last = n_epochs - 1
    if last > 0:
        for idx_a_raw, idx_b_raw in pairs_last:
            idx_a = int(idx_a_raw)
            idx_b = int(idx_b_raw)
            st_end = _pair_state_from_grid(grid, idx_a, idx_b, last)
            if (
                st_end.err_a == 0
                and st_end.err_b == 0
                and float(np.linalg.norm(st_end.r_b - st_end.r_a)) <= thresh
                and _range_rate_numerator(st_end) <= 0.0
            ):
                raw_hits.append(
                    _pair_encounter_from_state(
                        idx_a, idx_b, config.t_start, float(offsets_s[last]), st_end
                    )
                )

    encounters = deduplicate_encounters(raw_hits, tol_s=dedup_tol_s)
    wall_s = time.perf_counter() - t_wall_start
    total_props = grid_props + 2 * counting_prop.pair_calls
    stats = ScreeningStats(
        num_objects=n_obj,
        num_epochs=n_epochs,
        total_pairs=total_pairs,
        hoots_pairs_surviving=hoots_surviving,
        hoots_pairs_pruned=hoots_pruned,
        coarse_candidate_intervals=len(flagged_intervals),
        refined_encounters=len(encounters),
        errored_grid_states=errored_states,
        grid_propagations=grid_props,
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
        len(flagged_intervals),
        len(encounters),
        wall_s,
    )
    return ScreeningResult(encounters=encounters, stats=stats)


def _object_summary(
    record: OMMRecord,
    tca_utc: datetime,
    max_element_age_days: float,
) -> ObjectSummary:
    age_days = record.element_age_days(tca_utc)
    return ObjectSummary(
        OBJECT_DESIGNATOR=record.NORAD_CAT_ID,
        OBJECT_NAME=record.OBJECT_NAME,
        INTERNATIONAL_DESIGNATOR=record.OBJECT_ID,
        EPOCH=record.EPOCH,
        ELEMENT_AGE_DAYS=age_days,
        STALE_WARNING=abs(age_days) > max_element_age_days,
    )


def build_conjunction_candidates(
    encounters: Sequence[PairEncounter],
    records: Sequence[OMMRecord],
    config: ScreeningConfig,
    *,
    catalog_sha256: str,
    creation_date: datetime | None = None,
    propagator_name: str = "SGP4_WGS72",
) -> list[ConjunctionCandidate]:
    """Convert refined PairEncounter records into validated ConjunctionCandidate models."""
    created_utc = creation_date.astimezone(UTC) if creation_date is not None else datetime.now(UTC)
    cfg_sha = config.config_sha256()
    candidates: list[ConjunctionCandidate] = []
    for enc in encounters:
        obj1 = _object_summary(records[enc.idx_a], enc.tca_utc, config.max_element_age_days)
        obj2 = _object_summary(records[enc.idx_b], enc.tca_utc, config.max_element_age_days)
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
                OBJECT1=obj1,
                OBJECT2=obj2,
            )
        )
    return candidates
