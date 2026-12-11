"""Propagator protocol and state containers (TEME km, km/s)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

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
