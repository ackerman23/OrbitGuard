"""Propagator protocol, state containers, and SGP4Propagator (TEME km, km/s)."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from sgp4 import omm
from sgp4.api import WGS72, Satrec, SatrecArray
from sgp4.conveniences import jday_datetime

from orbitguard.models import OMMRecord

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int32]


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
