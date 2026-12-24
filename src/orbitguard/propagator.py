"""Propagator protocol, state containers, and SGP4Propagator (TEME km, km/s)."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from sgp4 import omm
from sgp4.api import WGS72, Satrec, SatrecArray
from sgp4.conveniences import jday_datetime

from orbitguard.models import EphemerisSegment, OMMRecord

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int32]
EPHEMERIS_OUT_OF_RANGE_ERROR: int = 101


@dataclass(frozen=True, slots=True)
class GridState:
    """TEME positions (km), velocities (km/s), and error codes on a coarse time grid."""

    r: FloatArray  # shape (N, T, 3)
    v: FloatArray  # shape (N, T, 3)
    errors: IntArray  # shape (N, T), 0 = OK


@dataclass(frozen=True, slots=True)
class PairState:
    """TEME state vectors (km, km/s) and error codes for one pair at a single instant."""

    r_a: FloatArray  # shape (3,)
    v_a: FloatArray  # shape (3,)
    r_b: FloatArray  # shape (3,)
    v_b: FloatArray  # shape (3,)
    err_a: int
    err_b: int


@runtime_checkable
class Propagator(Protocol):
    """Minimal propagation interface consumed by screening.py."""

    @property
    def num_objects(self) -> int:
        """Number of space objects loaded in this propagator."""
        ...

    def propagate_grid(self, t0: datetime, offsets_s: FloatArray) -> GridState:
        """Propagate all N objects onto coarse grid t0 + offsets_s (Stage 1 cKDTree)."""
        ...

    def propagate_pair(
        self,
        idx_a: int,
        idx_b: int,
        t0: datetime,
        offset_s: float,
    ) -> PairState:
        """Propagate pair (idx_a, idx_b) at exact instant t0 + offset_s (Stage 2 brentq)."""
        ...


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _split_jd(t0: datetime, offsets_s: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Convert t0 + offsets_s to split Julian Date arrays (jd, fr) with fr in [0, 1)."""
    jd0, fr0 = jday_datetime(_to_utc(t0))
    fr_total = fr0 + offsets_s / 86400.0
    day_shift = np.floor(fr_total)
    jd = (jd0 + day_shift).astype(np.float64)
    fr = (fr_total - day_shift).astype(np.float64)
    return jd, fr


def _split_jd_scalar(t0: datetime, offset_s: float) -> tuple[float, float]:
    """Convert t0 + offset_s to scalar split Julian Date (jd, fr) with fr in [0, 1)."""
    jd0, fr0 = jday_datetime(_to_utc(t0))
    fr_total = fr0 + offset_s / 86400.0
    day_shift = float(np.floor(fr_total))
    return float(jd0) + day_shift, float(fr_total - day_shift)


class SGP4Propagator:
    """Vectorized SGP4 propagator wrapping python-sgp4 with locked WGS-72 constants."""

    def __init__(self, sats: Sequence[Satrec]) -> None:
        if not sats:
            msg = "SGP4Propagator requires at least one Satrec object"
            raise ValueError(msg)
        self._sats: list[Satrec] = list(sats)
        self._sat_array = SatrecArray(self._sats)
        self._last_t0: datetime | None = None
        self._last_jd0: float = 0.0
        self._last_fr0: float = 0.0

    @classmethod
    def from_omm_records(cls, records: Sequence[OMMRecord]) -> SGP4Propagator:
        """Initialize SGP4Propagator from validated OMMRecord objects using WGS-72."""
        if not records:
            msg = "from_omm_records requires at least one OMMRecord"
            raise ValueError(msg)
        sats: list[Satrec] = []
        for rec in records:
            sat = Satrec()
            omm.initialize(sat, rec.to_sgp4_dict(), gravconst=WGS72)
            if sat.error != 0:
                logger.warning(
                    "SGP4 init error for NORAD_CAT_ID=%s (code=%d)",
                    rec.NORAD_CAT_ID,
                    sat.error,
                )
            sats.append(sat)
        return cls(sats)

    @classmethod
    def from_tle_pairs(cls, tle_pairs: Sequence[tuple[str, str]]) -> SGP4Propagator:
        """Initialize SGP4Propagator from legacy TLE line pairs (test-fixture helper only)."""
        if not tle_pairs:
            msg = "from_tle_pairs requires at least one TLE pair"
            raise ValueError(msg)
        sats = [Satrec.twoline2rv(line1, line2, WGS72) for line1, line2 in tle_pairs]
        return cls(sats)

    @property
    def num_objects(self) -> int:
        """Number of space objects loaded in this propagator."""
        return len(self._sats)

    def epoch_jd(self, idx: int = 0) -> tuple[float, float]:
        """Return exact SGP4 split-JD epoch (jdsatepoch, jdsatepochF) for object idx."""
        sat = self._sats[idx]
        return float(sat.jdsatepoch), float(sat.jdsatepochF)

    def propagate_jd(self, jd: FloatArray, fr: FloatArray) -> GridState:
        """Propagate all N objects at exact split Julian Dates (jd, fr) in TEME (km, km/s)."""
        jd_arr = np.asarray(jd, dtype=np.float64)
        fr_arr = np.asarray(fr, dtype=np.float64)
        e, r, v = self._sat_array.sgp4(jd_arr, fr_arr)

        errors = np.asarray(e, dtype=np.int32)
        r_arr = np.asarray(r, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)

        bad = errors != 0
        if np.any(bad):
            r_arr = r_arr.copy()
            v_arr = v_arr.copy()
            r_arr[bad] = np.nan
            v_arr[bad] = np.nan
            codes = sorted({int(code) for code in errors[bad]})
            logger.warning(
                "SGP4 propagation produced %d errored states (codes=%s)",
                int(np.count_nonzero(bad)),
                codes,
            )

        return GridState(r=r_arr, v=v_arr, errors=errors)

    def propagate_grid(self, t0: datetime, offsets_s: FloatArray) -> GridState:
        """Propagate all N objects onto coarse grid t0 + offsets_s in TEME (km, km/s)."""
        offsets_arr = np.asarray(offsets_s, dtype=np.float64)
        jd, fr = _split_jd(t0, offsets_arr)
        return self.propagate_jd(jd, fr)

    def propagate_pair(
        self,
        idx_a: int,
        idx_b: int,
        t0: datetime,
        offset_s: float,
    ) -> PairState:
        """Propagate pair (idx_a, idx_b) at exact instant t0 + offset_s in TEME (km, km/s)."""
        if self._last_t0 != t0:
            jd0, fr0 = jday_datetime(_to_utc(t0))
            self._last_t0 = t0
            self._last_jd0 = float(jd0)
            self._last_fr0 = float(fr0)
        fr_total = self._last_fr0 + offset_s / 86400.0
        day_shift = math.floor(fr_total)
        jd = self._last_jd0 + day_shift
        fr = fr_total - day_shift
        err_a, r_a_raw, v_a_raw = self._sats[idx_a].sgp4(jd, fr)
        err_b, r_b_raw, v_b_raw = self._sats[idx_b].sgp4(jd, fr)

        if err_a != 0:
            r_a = np.full(3, np.nan, dtype=np.float64)
            v_a = np.full(3, np.nan, dtype=np.float64)
        else:
            r_a = np.asarray(r_a_raw, dtype=np.float64)
            v_a = np.asarray(v_a_raw, dtype=np.float64)

        if err_b != 0:
            r_b = np.full(3, np.nan, dtype=np.float64)
            v_b = np.full(3, np.nan, dtype=np.float64)
        else:
            r_b = np.asarray(r_b_raw, dtype=np.float64)
            v_b = np.asarray(v_b_raw, dtype=np.float64)

        return PairState(
            r_a=r_a,
            v_a=v_a,
            r_b=r_b,
            v_b=v_b,
            err_a=int(err_a),
            err_b=int(err_b),
        )


def _rot_x(angle_rad: float) -> FloatArray:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]], dtype=np.float64)


def _rot_y(angle_rad: float) -> FloatArray:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], dtype=np.float64)


def _rot_z(angle_rad: float) -> FloatArray:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _eme2000_to_teme_matrix(jd_utc: float) -> FloatArray:
    """Compute IAU-76/FK5 rotation matrix from EME2000/GCRF/ICRF to TEME at Julian Date."""
    t_cent = (jd_utc - 2451545.0) / 36525.0
    arcsec_to_rad = math.pi / (180.0 * 3600.0)

    # IAU-76 precession angles (Vallado 4th ed. §3.7)
    zeta = (2306.2181 * t_cent + 0.30188 * t_cent**2 + 0.017998 * t_cent**3) * arcsec_to_rad
    theta = (2004.3109 * t_cent - 0.42665 * t_cent**2 - 0.041833 * t_cent**3) * arcsec_to_rad
    z_ang = (2306.2181 * t_cent + 1.09468 * t_cent**2 + 0.018203 * t_cent**3) * arcsec_to_rad
    prec = _rot_z(-z_ang) @ _rot_y(theta) @ _rot_z(-zeta)

    # Mean obliquity and principal nutation terms (IAU-80)
    deg_to_rad = math.pi / 180.0
    eps0 = (
        84381.448 - 46.8150 * t_cent - 0.00059 * t_cent**2 + 0.001813 * t_cent**3
    ) * arcsec_to_rad
    omega = (125.04452 - 1934.136261 * t_cent) * deg_to_rad
    l_sun = (280.4665 + 36000.7698 * t_cent) * deg_to_rad
    l_moon = (218.3165 + 481267.8813 * t_cent) * deg_to_rad

    d_psi = (
        -17.20 * math.sin(omega)
        - 1.32 * math.sin(2.0 * l_sun)
        - 0.23 * math.sin(2.0 * l_moon)
        + 0.21 * math.sin(2.0 * omega)
    ) * arcsec_to_rad
    d_eps = (
        9.20 * math.cos(omega)
        + 0.57 * math.cos(2.0 * l_sun)
        + 0.10 * math.cos(2.0 * l_moon)
        - 0.09 * math.cos(2.0 * omega)
    ) * arcsec_to_rad
    eps_true = eps0 + d_eps

    nut = _rot_x(-eps_true) @ _rot_z(-d_psi) @ _rot_x(eps0)
    # Remove equation of the equinoxes to arrive at TEME (True Equator, Mean Equinox)
    eq_equinoxes = d_psi * math.cos(eps0)
    return _rot_z(-eq_equinoxes) @ nut @ prec


def _horner_eval_pos_vel(
    coeffs: FloatArray,
    s: FloatArray,
    half_span: float,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate polynomial r(s) and derivative dr/dt = (dr/ds) / half_span via Horner's method."""
    deg = coeffs.shape[0] - 1
    r = np.broadcast_to(coeffs[deg], (len(s), 3)).copy()
    dr_ds = np.zeros((len(s), 3), dtype=np.float64)
    s_col = s[:, None]
    for p in range(deg - 1, -1, -1):
        dr_ds = dr_ds * s_col + r
        r = r * s_col + coeffs[p]
    return r, dr_ds / half_span


class _CompiledSegment:
    """Internal compiled ephemeris table with cached high-order Hermite/Lagrange stencils."""

    def __init__(
        self,
        segment: EphemerisSegment,
        *,
        target_frame: Literal["TEME", "NATIVE"] = "TEME",
    ) -> None:
        self.segment = segment
        self.target_frame = target_frame
        self.needs_teme_rot = target_frame == "TEME" and segment.REF_FRAME != "TEME"
        self.epoch0 = segment.STATES[0].EPOCH
        self.times_s = np.array(
            [(s.EPOCH - self.epoch0).total_seconds() for s in segment.STATES],
            dtype=np.float64,
        )
        self.positions = np.array(
            [s.POSITION_KM for s in segment.STATES],
            dtype=np.float64,
        )
        self.velocities = np.array(
            [s.VELOCITY_KMS for s in segment.STATES],
            dtype=np.float64,
        )
        self.valid_start_s = (segment.effective_start_time - self.epoch0).total_seconds()
        self.valid_stop_s = (segment.effective_stop_time - self.epoch0).total_seconds()
        self.interpolation = segment.INTERPOLATION
        self.num_states = len(segment.STATES)

        if self.interpolation == "HERMITE":
            # k nodes with (r, v) yields polynomial of degree 2k - 1
            desired_k = max(2, (segment.INTERPOLATION_DEGREE + 1) // 2)
            self.stencil_k = min(self.num_states, desired_k)
        else:
            self.stencil_k = min(self.num_states, max(2, segment.INTERPOLATION_DEGREE + 1))

        self._stencil_cache: dict[int, tuple[float, float, FloatArray]] = {}
        self._rot_matrix: FloatArray | None = None
        if self.needs_teme_rot:
            mid_s = 0.5 * (self.valid_start_s + self.valid_stop_s)
            jd_mid, fr_mid = _split_jd_scalar(self.epoch0, mid_s)
            self._rot_matrix = _eme2000_to_teme_matrix(jd_mid + fr_mid)

    def _get_stencil_coeffs(self, start: int) -> tuple[float, float, FloatArray]:
        cached = self._stencil_cache.get(start)
        if cached is not None:
            return cached

        end = start + self.stencil_k
        t_nodes = self.times_s[start:end]
        r_nodes = self.positions[start:end]
        v_nodes = self.velocities[start:end]

        t_mid = 0.5 * float(t_nodes[0] + t_nodes[-1])
        half_span = 0.5 * float(t_nodes[-1] - t_nodes[0])
        s_nodes = (t_nodes - t_mid) / half_span

        k = self.stencil_k
        if self.interpolation == "HERMITE":
            n_terms = 2 * k
            powers = np.arange(n_terms, dtype=np.float64)
            vander = np.zeros((n_terms, n_terms), dtype=np.float64)
            vander[:k, :] = s_nodes[:, None] ** powers[None, :]
            vander[k:, 1:] = powers[1:][None, :] * (s_nodes[:, None] ** (powers[1:] - 1.0)[None, :])
            rhs = np.vstack((r_nodes, v_nodes * half_span))
            coeffs = np.asarray(np.linalg.solve(vander, rhs), dtype=np.float64)
        else:
            powers = np.arange(k, dtype=np.float64)
            vander = s_nodes[:, None] ** powers[None, :]
            coeffs = np.asarray(np.linalg.solve(vander, r_nodes), dtype=np.float64)

        entry = (t_mid, half_span, coeffs)
        self._stencil_cache[start] = entry
        return entry

    def _stencil_start(self, interval_idx: int) -> int:
        max_start = self.num_states - self.stencil_k
        return max(0, min(max_start, interval_idx - (self.stencil_k - 2) // 2))

    def eval_array(
        self,
        t0: datetime,
        offsets_s: FloatArray,
    ) -> tuple[FloatArray, FloatArray, IntArray]:
        base_s = (_to_utc(t0) - self.epoch0).total_seconds()
        query_s = base_s + offsets_s
        n_q = len(query_s)

        r_out = np.full((n_q, 3), np.nan, dtype=np.float64)
        v_out = np.full((n_q, 3), np.nan, dtype=np.float64)
        err_out = np.full(n_q, EPHEMERIS_OUT_OF_RANGE_ERROR, dtype=np.int32)

        tol = 1e-9
        in_range = (query_s >= self.valid_start_s - tol) & (query_s <= self.valid_stop_s + tol)
        if not np.any(in_range):
            return r_out, v_out, err_out

        valid_idx = np.flatnonzero(in_range)
        t_valid = np.clip(query_s[valid_idx], self.valid_start_s, self.valid_stop_s)
        intervals = np.clip(
            np.searchsorted(self.times_s, t_valid, side="right") - 1,
            0,
            self.num_states - 2,
        )
        max_start = self.num_states - self.stencil_k
        starts = np.clip(intervals - (self.stencil_k - 2) // 2, 0, max_start)

        for start_raw in np.unique(starts):
            start = int(start_raw)
            mask = starts == start
            t_mid, half_span, coeffs = self._get_stencil_coeffs(start)
            s_q = (t_valid[mask] - t_mid) / half_span
            r_sub, v_sub = _horner_eval_pos_vel(coeffs, s_q, half_span)
            if self._rot_matrix is not None:
                r_sub = r_sub @ self._rot_matrix.T
                v_sub = v_sub @ self._rot_matrix.T
            target_idx = valid_idx[mask]
            r_out[target_idx] = r_sub
            v_out[target_idx] = v_sub
            err_out[target_idx] = 0

        return r_out, v_out, err_out

    def eval_scalar(self, t0: datetime, offset_s: float) -> tuple[FloatArray, FloatArray, int]:
        query_s = (_to_utc(t0) - self.epoch0).total_seconds() + offset_s
        tol = 1e-9
        if query_s < self.valid_start_s - tol or query_s > self.valid_stop_s + tol:
            nan_vec = np.full(3, np.nan, dtype=np.float64)
            return nan_vec, nan_vec.copy(), EPHEMERIS_OUT_OF_RANGE_ERROR

        t_clamped = min(max(query_s, self.valid_start_s), self.valid_stop_s)
        interval_idx = int(
            np.clip(
                np.searchsorted(self.times_s, t_clamped, side="right") - 1,
                0,
                self.num_states - 2,
            )
        )
        start = self._stencil_start(interval_idx)
        t_mid, half_span, coeffs = self._get_stencil_coeffs(start)
        s_val = np.array([(t_clamped - t_mid) / half_span], dtype=np.float64)
        r_arr, v_arr = _horner_eval_pos_vel(coeffs, s_val, half_span)
        r_vec = r_arr[0]
        v_vec = v_arr[0]
        if self._rot_matrix is not None:
            r_vec = self._rot_matrix @ r_vec
            v_vec = self._rot_matrix @ v_vec
        return r_vec, v_vec, 0


class EphemerisPropagator:
    """High-order Hermite/Lagrange ephemeris propagator conforming to Propagator."""

    def __init__(
        self,
        segments: Sequence[EphemerisSegment],
        *,
        target_frame: Literal["TEME", "NATIVE"] = "TEME",
    ) -> None:
        if not segments:
            msg = "EphemerisPropagator requires at least one EphemerisSegment"
            raise ValueError(msg)
        self._compiled: list[_CompiledSegment] = [
            _CompiledSegment(seg, target_frame=target_frame) for seg in segments
        ]
        self._target_frame = target_frame

    @property
    def num_objects(self) -> int:
        """Number of ephemeris objects loaded in this propagator."""
        return len(self._compiled)

    @property
    def segments(self) -> tuple[EphemerisSegment, ...]:
        """Validated EphemerisSegment records backing this propagator."""
        return tuple(comp.segment for comp in self._compiled)

    def propagate_grid(self, t0: datetime, offsets_s: FloatArray) -> GridState:
        """Interpolate all N ephemeris segments onto coarse grid t0 + offsets_s."""
        offsets_arr = np.asarray(offsets_s, dtype=np.float64)
        n_obj = len(self._compiled)
        n_times = len(offsets_arr)
        r = np.empty((n_obj, n_times, 3), dtype=np.float64)
        v = np.empty((n_obj, n_times, 3), dtype=np.float64)
        errors = np.empty((n_obj, n_times), dtype=np.int32)
        for idx, comp in enumerate(self._compiled):
            r[idx], v[idx], errors[idx] = comp.eval_array(t0, offsets_arr)
        return GridState(r=r, v=v, errors=errors)

    def propagate_pair(
        self,
        idx_a: int,
        idx_b: int,
        t0: datetime,
        offset_s: float,
    ) -> PairState:
        """Interpolate pair (idx_a, idx_b) at exact instant t0 + offset_s."""
        r_a, v_a, err_a = self._compiled[idx_a].eval_scalar(t0, offset_s)
        if idx_b == idx_a:
            return PairState(
                r_a=r_a,
                v_a=v_a,
                r_b=r_a.copy(),
                v_b=v_a.copy(),
                err_a=err_a,
                err_b=err_a,
            )
        r_b, v_b, err_b = self._compiled[idx_b].eval_scalar(t0, offset_s)
        return PairState(
            r_a=r_a,
            v_a=v_a,
            r_b=r_b,
            v_b=v_b,
            err_a=err_a,
            err_b=err_b,
        )


class CompositePropagator:
    """Combine heterogeneous Propagator instances (e.g. OEM primary + SGP4 background)."""

    def __init__(self, propagators: Sequence[Propagator]) -> None:
        if not propagators:
            msg = "CompositePropagator requires at least one child Propagator"
            raise ValueError(msg)
        self._propagators: list[Propagator] = list(propagators)
        self._offsets: list[int] = []
        total = 0
        for prop in self._propagators:
            if prop.num_objects <= 0:
                msg = "All child propagators must contain at least one object"
                raise ValueError(msg)
            self._offsets.append(total)
            total += prop.num_objects
        self._num_objects = total

    @property
    def num_objects(self) -> int:
        """Total number of space objects across all child propagators."""
        return self._num_objects

    def _locate(self, global_idx: int) -> tuple[int, int]:
        if global_idx < 0 or global_idx >= self._num_objects:
            msg = f"Object index {global_idx} out of range [0, {self._num_objects})"
            raise IndexError(msg)
        for prop_idx in range(len(self._propagators) - 1, -1, -1):
            start = self._offsets[prop_idx]
            if global_idx >= start:
                return prop_idx, global_idx - start
        raise IndexError(global_idx)

    def propagate_grid(self, t0: datetime, offsets_s: FloatArray) -> GridState:
        """Propagate all child propagators onto t0 + offsets_s and concatenate along axis 0."""
        grids = [prop.propagate_grid(t0, offsets_s) for prop in self._propagators]
        return GridState(
            r=np.concatenate([g.r for g in grids], axis=0),
            v=np.concatenate([g.v for g in grids], axis=0),
            errors=np.concatenate([g.errors for g in grids], axis=0),
        )

    def propagate_pair(
        self,
        idx_a: int,
        idx_b: int,
        t0: datetime,
        offset_s: float,
    ) -> PairState:
        """Propagate pair (idx_a, idx_b) seamlessly across the same or different propagators."""
        prop_idx_a, local_a = self._locate(idx_a)
        prop_idx_b, local_b = self._locate(idx_b)
        if prop_idx_a == prop_idx_b:
            return self._propagators[prop_idx_a].propagate_pair(local_a, local_b, t0, offset_s)

        state_a = self._propagators[prop_idx_a].propagate_pair(local_a, local_a, t0, offset_s)
        state_b = self._propagators[prop_idx_b].propagate_pair(local_b, local_b, t0, offset_s)
        return PairState(
            r_a=state_a.r_a,
            v_a=state_a.v_a,
            r_b=state_b.r_a,
            v_b=state_b.v_a,
            err_a=state_a.err_a,
            err_b=state_b.err_a,
        )
