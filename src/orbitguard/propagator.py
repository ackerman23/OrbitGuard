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

from orbitguard._native import rust_propagate_sgp4_batch
from orbitguard.frames import EOPTable, frame_rotation_matrices_jd, gcrf_to_frame_matrix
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
        self._soa_cache: (
            tuple[
                FloatArray,
                FloatArray,
                FloatArray,
                FloatArray,
                FloatArray,
                FloatArray,
                FloatArray,
                FloatArray,
                FloatArray,
            ]
            | None
        ) = None
        self._last_t0: datetime | None = None
        self._last_jd0: float = 0.0
        self._last_fr0: float = 0.0

    def _get_soa_elements(
        self,
    ) -> tuple[
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
    ]:
        """Lazily extract contiguous SoA OMM arrays from Satrec list for Rust Rayon batch SGP4."""
        if self._soa_cache is not None:
            return self._soa_cache
        rad2deg = 180.0 / math.pi
        rad_min_to_rev_day = 720.0 / math.pi
        n = len(self._sats)
        ep_jd = np.empty(n, dtype=np.float64)
        ep_fr = np.empty(n, dtype=np.float64)
        mm = np.empty(n, dtype=np.float64)
        ecc = np.empty(n, dtype=np.float64)
        inc = np.empty(n, dtype=np.float64)
        raan = np.empty(n, dtype=np.float64)
        argp = np.empty(n, dtype=np.float64)
        ma = np.empty(n, dtype=np.float64)
        bs = np.empty(n, dtype=np.float64)
        for i, s in enumerate(self._sats):
            ep_jd[i] = float(s.jdsatepoch)
            ep_fr[i] = float(s.jdsatepochF)
            mm[i] = float(s.no_kozai) * rad_min_to_rev_day
            ecc[i] = float(s.ecco)
            inc[i] = float(s.inclo) * rad2deg
            raan[i] = float(s.nodeo) * rad2deg
            argp[i] = float(s.argpo) * rad2deg
            ma[i] = float(s.mo) * rad2deg
            bs[i] = float(s.bstar)
        self._soa_cache = (ep_jd, ep_fr, mm, ecc, inc, raan, argp, ma, bs)
        return self._soa_cache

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
    def from_omm_arrays(
        cls,
        *,
        epoch_jd: FloatArray,
        epoch_fr: FloatArray,
        mean_motion_rev_day: FloatArray,
        eccentricity: FloatArray,
        inclination_deg: FloatArray,
        raan_deg: FloatArray,
        argp_deg: FloatArray,
        mean_anomaly_deg: FloatArray,
        bstar: FloatArray | None = None,
        mean_motion_dot: FloatArray | None = None,
        mean_motion_ddot: FloatArray | None = None,
        norad_ids: Sequence[int] | None = None,
    ) -> SGP4Propagator:
        """Initialize SGP4Propagator directly from columnar NumPy arrays (no Pydantic overhead)."""
        n = len(mean_motion_rev_day)
        if n == 0:
            msg = "from_omm_arrays requires at least one satellite"
            raise ValueError(msg)
        deg2rad = math.pi / 180.0
        rev_day_to_rad_min = 2.0 * math.pi / 1440.0
        ndot_scale = 2.0 * math.pi / (1440.0 * 1440.0)
        nddot_scale = 2.0 * math.pi / (1440.0 * 1440.0 * 1440.0)
        epoch_1949 = 2433281.5

        bstar_arr = np.zeros(n, dtype=np.float64) if bstar is None else np.asarray(bstar, float)
        ndot_arr = (
            np.zeros(n, dtype=np.float64)
            if mean_motion_dot is None
            else np.asarray(mean_motion_dot, float)
        )
        nddot_arr = (
            np.zeros(n, dtype=np.float64)
            if mean_motion_ddot is None
            else np.asarray(mean_motion_ddot, float)
        )

        sats: list[Satrec] = []
        for i in range(n):
            sat = Satrec()
            satnum = int(norad_ids[i]) if norad_ids is not None else i + 1
            epoch_days = (float(epoch_jd[i]) - epoch_1949) + float(epoch_fr[i])
            sat.sgp4init(
                WGS72,
                "i",
                satnum,
                epoch_days,
                float(bstar_arr[i]),
                float(ndot_arr[i]) * ndot_scale,
                float(nddot_arr[i]) * nddot_scale,
                float(eccentricity[i]),
                float(argp_deg[i]) * deg2rad,
                float(inclination_deg[i]) * deg2rad,
                float(mean_anomaly_deg[i]) * deg2rad,
                float(mean_motion_rev_day[i]) * rev_day_to_rad_min,
                float(raan_deg[i]) * deg2rad,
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
        if len(self._sats) >= 32:
            soa = self._get_soa_elements()
            rust_out = rust_propagate_sgp4_batch(*soa, jd_arr, fr_arr)
            if rust_out is not None:
                return GridState(r=rust_out[0], v=rust_out[1], errors=rust_out[2])
        e, r, v = self._sat_array.sgp4(jd_arr, fr_arr)

        errors = np.asarray(e, dtype=np.int32)
        r_arr = np.asarray(r, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)

        bad = errors != 0
        if np.any(bad):
            if not r_arr.flags.writeable:
                r_arr = r_arr.copy()
            if not v_arr.flags.writeable:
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

    def propagate_subset_grid(
        self,
        indices: Sequence[int] | NDArray[np.intp],
        t0: datetime,
        offsets_s: FloatArray,
    ) -> GridState:
        """Propagate only the specified object indices onto coarse grid t0 + offsets_s."""
        idx_list = [int(i) for i in indices]
        if not idx_list:
            n_t = len(offsets_s)
            return GridState(
                r=np.empty((0, n_t, 3), dtype=np.float64),
                v=np.empty((0, n_t, 3), dtype=np.float64),
                errors=np.empty((0, n_t), dtype=np.int32),
            )
        if len(idx_list) == len(self._sats):
            return self.propagate_grid(t0, offsets_s)
        jd, fr = _split_jd(t0, np.asarray(offsets_s, dtype=np.float64))
        if len(idx_list) >= 32:
            idx_arr = np.asarray(idx_list, dtype=np.intp)
            ep_jd, ep_fr, mm, ecc, inc, raan, argp, ma, bs = self._get_soa_elements()
            rust_out = rust_propagate_sgp4_batch(
                ep_jd[idx_arr],
                ep_fr[idx_arr],
                mm[idx_arr],
                ecc[idx_arr],
                inc[idx_arr],
                raan[idx_arr],
                argp[idx_arr],
                ma[idx_arr],
                bs[idx_arr],
                jd,
                fr,
            )
            if rust_out is not None:
                return GridState(r=rust_out[0], v=rust_out[1], errors=rust_out[2])
        sub_array = SatrecArray([self._sats[i] for i in idx_list])
        e, r, v = sub_array.sgp4(jd, fr)
        errors = np.asarray(e, dtype=np.int32)
        r_arr = np.asarray(r, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)
        bad = errors != 0
        if np.any(bad):
            if not r_arr.flags.writeable:
                r_arr = r_arr.copy()
            if not v_arr.flags.writeable:
                v_arr = v_arr.copy()
            r_arr[bad] = np.nan
            v_arr[bad] = np.nan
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


def _eme2000_to_teme_matrix(jd_utc: float, *, eop: EOPTable | None = None) -> FloatArray:
    """Compute IAU-2000A/2006 CIO rotation matrix from EME2000 to TEME via pyerfa."""
    jd1 = math.floor(float(jd_utc))
    jd2 = float(jd_utc) - jd1
    r_gcrf_to_eme = gcrf_to_frame_matrix("EME2000", jd1, jd2, eop=eop)
    r_gcrf_to_teme = gcrf_to_frame_matrix("TEME", jd1, jd2, eop=eop)
    return np.asarray(r_gcrf_to_teme @ r_gcrf_to_eme.T, dtype=np.float64)


def _eme2000_to_teme_matrices(jd_utc: FloatArray, *, eop: EOPTable | None = None) -> FloatArray:
    """Batch IAU-2000A/2006 CIO EME2000 -> TEME rotation matrices of shape (M, 3, 3)."""
    return frame_rotation_matrices_jd("EME2000", "TEME", jd_utc, eop=eop)


def _ric_to_inertial_matrix(r_vec: FloatArray, v_vec: FloatArray) -> FloatArray:
    """Return 3x3 orthogonal matrix Q mapping RIC/RTN vectors into the inertial frame."""
    r_norm = float(np.linalg.norm(r_vec))
    if r_norm == 0.0:
        msg = "Position vector has zero magnitude; RIC basis is undefined"
        raise ValueError(msg)
    u_r = r_vec / r_norm
    h_vec = np.cross(r_vec, v_vec)
    h_norm = float(np.linalg.norm(h_vec))
    if h_norm == 0.0:
        msg = "Angular momentum (r x v) is zero; RIC basis is undefined"
        raise ValueError(msg)
    u_c = h_vec / h_norm
    u_i = np.cross(u_c, u_r)
    return np.column_stack((u_r, u_i, u_c))


def _barycentric_weights(s_nodes: FloatArray) -> FloatArray:
    """Compute barycentric Lagrange weights w_j = 1 / prod_{m != j} (s_j - s_m)."""
    diff = s_nodes[:, None] - s_nodes[None, :]
    np.fill_diagonal(diff, 1.0)
    return np.asarray(1.0 / np.prod(diff, axis=1), dtype=np.float64)


def _barycentric_eval_pos_vel(
    s_nodes: FloatArray,
    r_nodes: FloatArray,
    weights: FloatArray,
    s_query: FloatArray,
    half_span: float,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate barycentric Lagrange polynomial r(s) and derivative dr/dt stably."""
    n_q = len(s_query)
    r_out = np.empty((n_q, 3), dtype=np.float64)
    v_out = np.empty((n_q, 3), dtype=np.float64)
    k = len(s_nodes)

    for q_idx, s_val in enumerate(s_query):
        diffs = float(s_val) - s_nodes
        exact = np.flatnonzero(np.abs(diffs) <= 1e-14)
        if len(exact) > 0:
            i = int(exact[0])
            r_out[q_idx] = r_nodes[i]
            # Exact barycentric derivative at node s_i:
            # p'(s_i) = -(1/w_i) * sum_{j != i} w_j * (r_i - r_j) / (s_i - s_j)
            deriv = np.zeros(3, dtype=np.float64)
            for j in range(k):
                if j == i:
                    continue
                deriv += weights[j] * (r_nodes[i] - r_nodes[j]) / (s_nodes[i] - s_nodes[j])
            v_out[q_idx] = (-deriv / weights[i]) / half_span
        else:
            inv_d = 1.0 / diffs
            term = weights * inv_d
            denom = float(np.sum(term))
            p_val = (term @ r_nodes) / denom
            r_out[q_idx] = p_val
            # Berrut & Trefethen (2004) barycentric derivative away from nodes:
            # p'(s) = sum_j [w_j / (s - s_j)^2 * (p(s) - r_j)] / sum_j [w_j / (s - s_j)]
            d_num = (term * inv_d) @ (p_val[None, :] - r_nodes)
            v_out[q_idx] = (d_num / denom) / half_span
    return r_out, v_out


def _hermite_newton_coeffs(
    s_nodes: FloatArray,
    r_nodes: FloatArray,
    v_nodes_scaled: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Build Newton divided-difference Hermite table (Burden & Faires Alg. 3.3)."""
    k = len(s_nodes)
    n = 2 * k
    z = np.empty(n, dtype=np.float64)
    dd = np.empty((n, 3), dtype=np.float64)
    for i in range(k):
        z[2 * i] = s_nodes[i]
        z[2 * i + 1] = s_nodes[i]
        dd[2 * i] = r_nodes[i]
        dd[2 * i + 1] = r_nodes[i]

    # Column 1 (first divided differences; repeated nodes use analytical derivative)
    for i in range(n - 1, 0, -1):
        if i % 2 == 1:
            dd[i] = v_nodes_scaled[i // 2]
        else:
            dd[i] = (dd[i] - dd[i - 1]) / (z[i] - z[i - 1])

    # Higher-order divided differences in place
    for order in range(2, n):
        for i in range(n - 1, order - 1, -1):
            dd[i] = (dd[i] - dd[i - 1]) / (z[i] - z[i - order])

    return z, dd


def _newton_hermite_eval_pos_vel(
    z_nodes: FloatArray,
    dd_coeffs: FloatArray,
    s_query: FloatArray,
    half_span: float,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate Newton-form Hermite polynomial r(s) and derivative dr/dt simultaneously."""
    n = len(z_nodes)
    r = np.broadcast_to(dd_coeffs[n - 1], (len(s_query), 3)).copy()
    dr_ds = np.zeros((len(s_query), 3), dtype=np.float64)
    for j in range(n - 2, -1, -1):
        factor = (s_query - z_nodes[j])[:, None]
        dr_ds = dr_ds * factor + r
        r = r * factor + dd_coeffs[j]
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
        self.jd0, self.fr0 = _split_jd_scalar(self.epoch0, 0.0)
        self.times_s = np.array(
            [(s.EPOCH - self.epoch0).total_seconds() for s in segment.STATES],
            dtype=np.float64,
        )
        self.positions = np.array(
            [s.POSITION_KM for s in segment.STATES],
            dtype=np.float64,
        )
        has_vel = all(s.VELOCITY_KMS is not None for s in segment.STATES)
        self.velocities = (
            np.array(
                [s.VELOCITY_KMS for s in segment.STATES if s.VELOCITY_KMS is not None],
                dtype=np.float64,
            )
            if has_vel
            else np.zeros((len(segment.STATES), 3), dtype=np.float64)
        )
        self.valid_start_s = (segment.effective_start_time - self.epoch0).total_seconds()
        self.valid_stop_s = (segment.effective_stop_time - self.epoch0).total_seconds()
        self.interpolation = (
            "LAGRANGE"
            if (segment.INTERPOLATION == "HERMITE" and not has_vel)
            else segment.INTERPOLATION
        )
        self.num_states = len(segment.STATES)

        if self.interpolation == "LINEAR":
            self.stencil_k = min(self.num_states, 2)
        elif self.interpolation == "HERMITE":
            # k nodes with (r, v) yields polynomial of degree 2k - 1
            desired_k = max(2, (segment.INTERPOLATION_DEGREE + 1) // 2)
            self.stencil_k = min(self.num_states, desired_k)
        else:
            self.stencil_k = min(self.num_states, max(2, segment.INTERPOLATION_DEGREE + 1))

        self._stencil_cache: dict[
            int, tuple[float, float, FloatArray, FloatArray, FloatArray | None]
        ] = {}

    def _get_stencil(
        self, start: int
    ) -> tuple[float, float, FloatArray, FloatArray, FloatArray | None]:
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

        if self.interpolation == "HERMITE":
            z_nodes, dd_coeffs = _hermite_newton_coeffs(s_nodes, r_nodes, v_nodes * half_span)
            entry: tuple[float, float, FloatArray, FloatArray, FloatArray | None] = (
                t_mid,
                half_span,
                z_nodes,
                dd_coeffs,
                None,
            )
        else:
            weights = _barycentric_weights(s_nodes)
            entry = (t_mid, half_span, s_nodes, r_nodes, weights)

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
            t_mid, half_span, nodes_arr, data_arr, weights = self._get_stencil(start)
            t_sub = t_valid[mask]
            s_q = (t_sub - t_mid) / half_span
            if weights is None:
                r_sub, v_sub = _newton_hermite_eval_pos_vel(nodes_arr, data_arr, s_q, half_span)
            else:
                r_sub, v_sub = _barycentric_eval_pos_vel(
                    nodes_arr, data_arr, weights, s_q, half_span
                )
            if self.needs_teme_rot:
                jd_sub = self.jd0 + (self.fr0 + t_sub / 86400.0)
                rot_mats = _eme2000_to_teme_matrices(jd_sub)
                r_sub = np.einsum("nij,nj->ni", rot_mats, r_sub)
                v_sub = np.einsum("nij,nj->ni", rot_mats, v_sub)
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
        t_mid, half_span, nodes_arr, data_arr, weights = self._get_stencil(start)
        s_val = np.array([(t_clamped - t_mid) / half_span], dtype=np.float64)
        if weights is None:
            r_arr, v_arr = _newton_hermite_eval_pos_vel(nodes_arr, data_arr, s_val, half_span)
        else:
            r_arr, v_arr = _barycentric_eval_pos_vel(nodes_arr, data_arr, weights, s_val, half_span)
        r_vec = r_arr[0]
        v_vec = v_arr[0]
        if self.needs_teme_rot:
            jd_val = self.jd0 + (self.fr0 + t_clamped / 86400.0)
            rot = _eme2000_to_teme_matrix(jd_val)
            r_vec = rot @ r_vec
            v_vec = rot @ v_vec
        return r_vec, v_vec, 0

    def covariance_teme_at(
        self,
        t_utc: datetime,
        r_teme: FloatArray,
        v_teme: FloatArray,
    ) -> FloatArray | None:
        """Return 3x3 position covariance (km^2) rotated into target/TEME frame at t_utc."""
        covs = self.segment.COVARIANCES
        if not covs:
            return None

        t_ref = _to_utc(t_utc)
        sorted_covs = sorted(covs, key=lambda c: c.EPOCH)
        cov_times = [c.EPOCH for c in sorted_covs]

        # Interpolate linearly between bracketing covariance epochs (preserves PSD),
        # or clamp to nearest endpoint if outside covariance table bounds.
        if len(sorted_covs) == 1 or t_ref <= cov_times[0]:
            chosen = sorted_covs[0]
            p_pos = np.asarray(chosen.MATRIX_6X6, dtype=np.float64)[:3, :3].copy()
            cov_frame = (chosen.COV_REF_FRAME or self.segment.REF_FRAME).upper()
        elif t_ref >= cov_times[-1]:
            chosen = sorted_covs[-1]
            p_pos = np.asarray(chosen.MATRIX_6X6, dtype=np.float64)[:3, :3].copy()
            cov_frame = (chosen.COV_REF_FRAME or self.segment.REF_FRAME).upper()
        else:
            hi_idx = 1
            while hi_idx < len(cov_times) and cov_times[hi_idx] < t_ref:
                hi_idx += 1
            lo_cov = sorted_covs[hi_idx - 1]
            hi_cov = sorted_covs[hi_idx]
            lo_frame = (lo_cov.COV_REF_FRAME or self.segment.REF_FRAME).upper()
            hi_frame = (hi_cov.COV_REF_FRAME or self.segment.REF_FRAME).upper()
            span_s = (hi_cov.EPOCH - lo_cov.EPOCH).total_seconds()
            if lo_frame == hi_frame and span_s > 0.0:
                alpha = (t_ref - lo_cov.EPOCH).total_seconds() / span_s
                p_lo = np.asarray(lo_cov.MATRIX_6X6, dtype=np.float64)[:3, :3]
                p_hi = np.asarray(hi_cov.MATRIX_6X6, dtype=np.float64)[:3, :3]
                p_pos = (1.0 - alpha) * p_lo + alpha * p_hi
                cov_frame = lo_frame
            else:
                nearest = (
                    lo_cov
                    if abs((t_ref - lo_cov.EPOCH).total_seconds())
                    <= abs((hi_cov.EPOCH - t_ref).total_seconds())
                    else hi_cov
                )
                p_pos = np.asarray(nearest.MATRIX_6X6, dtype=np.float64)[:3, :3].copy()
                cov_frame = (nearest.COV_REF_FRAME or self.segment.REF_FRAME).upper()

        p_pos = 0.5 * (p_pos + p_pos.T)

        if cov_frame in {"RTN", "RSW", "RIC", "UVW"}:
            q_mat = _ric_to_inertial_matrix(r_teme, v_teme)
            p_pos = q_mat @ p_pos @ q_mat.T
        elif cov_frame in {"EME2000", "J2000", "GCRF", "ICRF"} and self.target_frame == "TEME":
            jd_val, fr_val = _split_jd_scalar(t_ref, 0.0)
            rot = _eme2000_to_teme_matrix(jd_val + fr_val)
            p_pos = rot @ p_pos @ rot.T

        p_pos = 0.5 * (p_pos + p_pos.T)
        # Clip tiny numerical roundoff negative eigenvalues while preserving PSD
        eigvals, eigvecs = np.linalg.eigh(p_pos)
        scale = max(1.0, float(eigvals[-1]))
        if float(eigvals[0]) < -1e-8 * scale:
            return None
        if float(eigvals[0]) < 0.0:
            eigvals = np.maximum(eigvals, 0.0)
            p_pos = (eigvecs * eigvals) @ eigvecs.T
            p_pos = 0.5 * (p_pos + p_pos.T)
        return p_pos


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

    def covariance_teme_at(
        self,
        idx: int,
        t_utc: datetime,
        r_teme: FloatArray,
        v_teme: FloatArray,
    ) -> FloatArray | None:
        """Return 3x3 position covariance (km^2) in target/TEME frame for segment idx."""
        return self._compiled[idx].covariance_teme_at(t_utc, r_teme, v_teme)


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

    def covariance_teme_at(
        self,
        idx: int,
        t_utc: datetime,
        r_teme: FloatArray,
        v_teme: FloatArray,
    ) -> FloatArray | None:
        """Delegate covariance lookup to the owning child propagator if supported."""
        prop_idx, local_idx = self._locate(idx)
        child = self._propagators[prop_idx]
        cov_fn = getattr(child, "covariance_teme_at", None)
        if callable(cov_fn):
            result: FloatArray | None = cov_fn(local_idx, t_utc, r_teme, v_teme)
            return result
        return None
