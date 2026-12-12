"""Analytical (closed-form) propagator for Stage A synthetic MVP and Tier-2 validation tests."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

import numpy as np

from orbitguard.propagator import FloatArray, GridState, PairState

MU_WGS72_KM3_S2 = 398600.8


class AnalyticalOrbit(Protocol):
    """Single synthetic trajectory with exact closed-form position and velocity."""

    def state_at(self, t_s: float) -> tuple[FloatArray, FloatArray]:
        """Return (r_km, v_kms) at offset t_s seconds."""
        ...

    def states_at(self, offsets_s: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return (r_km, v_kms) with shapes (T, 3) at offsets_s seconds."""
        ...


@dataclass(frozen=True, slots=True)
class LinearOrbit:
    """Constant-velocity trajectory r(t) = r0 + v0 * t (in km, km/s)."""

    r0_km: FloatArray
    v0_kms: FloatArray

    def state_at(self, t_s: float) -> tuple[FloatArray, FloatArray]:
        r = (self.r0_km + self.v0_kms * t_s).astype(np.float64)
        v = self.v0_kms.astype(np.float64)
        return r, v

    def states_at(self, offsets_s: FloatArray) -> tuple[FloatArray, FloatArray]:
        r = self.r0_km[None, :] + offsets_s[:, None] * self.v0_kms[None, :]
        v = np.broadcast_to(self.v0_kms[None, :], r.shape).copy()
        return r.astype(np.float64), v.astype(np.float64)


@dataclass(frozen=True, slots=True)
class CircularOrbit:
    """Exact two-body circular orbit around Earth in TEME-like inertial Cartesian coordinates."""

    radius_km: float
    inclination_rad: float
    raan_rad: float
    u0_rad: float
    mu_km3_s2: float = MU_WGS72_KM3_S2

    @property
    def angular_rate_rad_s(self) -> float:
        return float(np.sqrt(self.mu_km3_s2 / (self.radius_km**3)))

    @property
    def speed_kms(self) -> float:
        return float(np.sqrt(self.mu_km3_s2 / self.radius_km))

    def _basis(self) -> tuple[FloatArray, FloatArray]:
        cos_o = np.cos(self.raan_rad)
        sin_o = np.sin(self.raan_rad)
        cos_i = np.cos(self.inclination_rad)
        sin_i = np.sin(self.inclination_rad)
        p_hat = np.array([cos_o, sin_o, 0.0], dtype=np.float64)
        q_hat = np.array([-sin_o * cos_i, cos_o * cos_i, sin_i], dtype=np.float64)
        return p_hat, q_hat

    def state_at(self, t_s: float) -> tuple[FloatArray, FloatArray]:
        p_hat, q_hat = self._basis()
        u = self.u0_rad + self.angular_rate_rad_s * t_s
        cos_u = np.cos(u)
        sin_u = np.sin(u)
        r = self.radius_km * (cos_u * p_hat + sin_u * q_hat)
        v = self.speed_kms * (-sin_u * p_hat + cos_u * q_hat)
        return r.astype(np.float64), v.astype(np.float64)

    def states_at(self, offsets_s: FloatArray) -> tuple[FloatArray, FloatArray]:
        p_hat, q_hat = self._basis()
        u = self.u0_rad + self.angular_rate_rad_s * offsets_s
        cos_u = np.cos(u)[:, None]
        sin_u = np.sin(u)[:, None]
        r = self.radius_km * (cos_u * p_hat[None, :] + sin_u * q_hat[None, :])
        v = self.speed_kms * (-sin_u * p_hat[None, :] + cos_u * q_hat[None, :])
        return r.astype(np.float64), v.astype(np.float64)


class AnalyticalPropagator:
    """Test-only Propagator implementation backed by closed-form AnalyticalOrbit trajectories."""

    def __init__(self, orbits: list[AnalyticalOrbit]) -> None:
        self._orbits = orbits

    @property
    def num_objects(self) -> int:
        return len(self._orbits)

    def propagate_grid(self, t0: datetime, offsets_s: FloatArray) -> GridState:
        _ = t0
        n_obj = len(self._orbits)
        n_times = len(offsets_s)
        r = np.empty((n_obj, n_times, 3), dtype=np.float64)
        v = np.empty((n_obj, n_times, 3), dtype=np.float64)
        for idx, orbit in enumerate(self._orbits):
            r[idx], v[idx] = orbit.states_at(offsets_s)
        errors = np.zeros((n_obj, n_times), dtype=np.int32)
        return GridState(r=r, v=v, errors=errors)

    def propagate_pair(
        self,
        idx_a: int,
        idx_b: int,
        t0: datetime,
        offset_s: float,
    ) -> PairState:
        _ = t0
        r_a, v_a = self._orbits[idx_a].state_at(offset_s)
        r_b, v_b = self._orbits[idx_b].state_at(offset_s)
        return PairState(r_a=r_a, v_a=v_a, r_b=r_b, v_b=v_b, err_a=0, err_b=0)
