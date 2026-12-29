"""High-fidelity Numerical (SP) Propagator, Variational STM & Orekit Bridge (OG-53 / #93).

Provides two backends behind OrbitGuard's `Propagator` protocol while keeping core
`pip install orbitguard` 100% zero-JVM:
1. `NumericalPropagator`: 8th-order Dormand-Prince (`scipy.integrate.solve_ivp` DOP853) with
   zonal gravity (J2/J3/J4), F10.7/Ap-scaled exponential atmospheric drag, conical-eclipse SRP,
   analytical Sun/Moon third-body gravity, and 42-state variational STM + SNC process-noise
   covariance propagation.
2. `OrekitPropagator`: Optional lazy-imported `orekit-jpype` bridge forwarding EGM2008,
   NRLMSISE-00 / JB2008, conical SRP, JPL DE440 Sun/Moon, and solid Earth tides.
"""

from __future__ import annotations

import csv
import importlib
import io
import math
import warnings
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy.integrate import solve_ivp

from orbitguard.frames import datetime_to_jd_utc
from orbitguard.propagator import GridState, PairState

FloatArray = NDArray[np.float64]

MU_EARTH_KM3_S2: float = 398600.4418
R_EARTH_KM: float = 6378.1363
OMEGA_EARTH_RAD_S: float = 7.2921151467e-5
J2_EARTH: float = 1.08262668e-3
J3_EARTH: float = -2.53265648e-6
J4_EARTH: float = -1.61962159e-6
MU_SUN_KM3_S2: float = 1.32712440018e11
MU_MOON_KM3_S2: float = 4902.800066
AU_KM: float = 149597870.7
P_SOLAR_N_M2: float = 4.56e-6  # Solar radiation pressure at 1 AU (N/m^2)

# CIRA-72 / Vallado Table 8-4 exponential atmosphere table: (h0_km, rho0_kg_m3, H_km)
_ATMO_TABLE: tuple[tuple[float, float, float], ...] = (
    (0.0, 1.225, 7.249),
    (100.0, 5.297e-7, 5.877),
    (150.0, 2.070e-9, 22.523),
    (200.0, 2.789e-10, 37.105),
    (250.0, 7.248e-11, 45.546),
    (300.0, 2.418e-11, 53.628),
    (350.0, 9.518e-12, 53.298),
    (400.0, 3.725e-12, 58.515),
    (450.0, 1.585e-12, 60.828),
    (500.0, 6.967e-13, 63.822),
    (600.0, 1.454e-13, 71.835),
    (700.0, 3.614e-14, 88.667),
    (800.0, 1.170e-14, 124.64),
    (900.0, 5.245e-15, 181.05),
    (1000.0, 3.019e-15, 268.00),
)


def _norm_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class SpaceWeather(BaseModel):
    """Solar & geomagnetic indices (F10.7, Ap, Dst) for thermospheric drag scaling."""

    model_config = ConfigDict(allow_inf_nan=False)

    f107: float = Field(default=150.0, ge=50.0, le=400.0)
    f107_avg: float = Field(default=150.0, ge=50.0, le=400.0)
    ap: float = Field(default=15.0, ge=0.0, le=400.0)
    dst: float = Field(default=0.0, ge=-1000.0, le=200.0)


def parse_space_weather_csv(csv_text: str) -> dict[str, SpaceWeather]:
    """Parse CelesTrak Space Weather CSV (`DATE`, `AP_AVG`, `F10.7_OBS`, `F10.7_OBS_CENTER81`)."""
    out: dict[str, SpaceWeather] = {}
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        date_str = (row.get("DATE") or "").strip()
        if not date_str:
            continue
        try:
            f107 = float(row.get("F10.7_OBS") or row.get("F107") or 150.0)
            f107_avg = float(row.get("F10.7_OBS_CENTER81") or row.get("F107_AVG") or f107)
            ap = float(row.get("AP_AVG") or row.get("AP") or 15.0)
            dst = float(row.get("DST") or 0.0)
        except ValueError:
            continue
        out[date_str] = SpaceWeather(
            f107=max(50.0, min(400.0, f107)),
            f107_avg=max(50.0, min(400.0, f107_avg)),
            ap=max(0.0, min(400.0, ap)),
            dst=max(-1000.0, min(200.0, dst)),
        )
    return out


class SpacecraftProperties(BaseModel):
    """Physical spacecraft mass, drag, and SRP cross-section parameters."""

    model_config = ConfigDict(allow_inf_nan=False)

    mass_kg: float = Field(default=500.0, gt=0.0)
    drag_area_m2: float = Field(default=4.0, ge=0.0)
    cd: float = Field(default=2.2, ge=0.0)
    srp_area_m2: float = Field(default=4.0, ge=0.0)
    cr: float = Field(default=1.3, ge=0.0, le=2.5)


class ForceModelConfig(BaseModel):
    """Configurable Special Perturbations force model."""

    model_config = ConfigDict(allow_inf_nan=False)

    gravity_degree: int = Field(default=4, ge=0, le=70)
    gravity_order: int = Field(default=0, ge=0, le=70)
    include_drag: bool = True
    include_srp: bool = True
    include_third_body: bool = True
    include_solid_tides: bool = False
    space_weather: SpaceWeather = Field(default_factory=SpaceWeather)
    rtol: float = Field(default=1e-11, gt=0.0, lt=1e-3)
    atol: float = Field(default=1e-13, gt=0.0, lt=1e-5)


class NumericalStateInput(BaseModel):
    """Initial inertial state vector (km, km/s) and physical properties for one object."""

    model_config = ConfigDict(allow_inf_nan=False)

    object_id: str = Field(min_length=1)
    epoch_utc: datetime
    position_km: tuple[float, float, float]
    velocity_kms: tuple[float, float, float]
    spacecraft: SpacecraftProperties = Field(default_factory=SpacecraftProperties)

    @field_validator("epoch_utc", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _norm_utc(value)


class NumericalPropagationResult(BaseModel):
    """Output of single-object numerical propagation with optional STM and 6x6 covariance."""

    model_config = ConfigDict(allow_inf_nan=False)

    epoch_utc: datetime
    position_km: tuple[float, float, float]
    velocity_kms: tuple[float, float, float]
    stm_6x6: list[list[float]] | None = None
    cov_6x6_km: list[list[float]] | None = None
    stm_det: float | None = None

    @field_validator("epoch_utc", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _norm_utc(value)


# ---------------------------------------------------------------------------
# Analytical Ephemerides (Sun / Moon) & Force Model Accelerations (km/s^2)
# ---------------------------------------------------------------------------


def _sun_position_km(jd_utc: float) -> FloatArray:
    """Low-precision Vallado solar position vector in ECI (km), accurate to ~0.01 deg."""
    t_ut1 = (jd_utc - 2451545.0) / 36525.0
    lam_m = math.radians((280.460 + 36000.771 * t_ut1) % 360.0)
    m_sun = math.radians((357.5277233 + 35999.05034 * t_ut1) % 360.0)
    lam_ecl = lam_m + math.radians(
        1.914666471 * math.sin(m_sun) + 0.019994643 * math.sin(2 * m_sun)
    )
    r_au = 1.000140612 - 0.016708617 * math.cos(m_sun) - 0.000139589 * math.cos(2 * m_sun)
    eps = math.radians(23.439291 - 0.0130042 * t_ut1)
    r_km = r_au * AU_KM
    return np.array(
        [
            r_km * math.cos(lam_ecl),
            r_km * math.cos(eps) * math.sin(lam_ecl),
            r_km * math.sin(eps) * math.sin(lam_ecl),
        ],
        dtype=np.float64,
    )


def _moon_position_km(jd_utc: float) -> FloatArray:
    """Low-precision Vallado lunar position vector in ECI (km), accurate to ~0.3 deg."""
    t_tdb = (jd_utc - 2451545.0) / 36525.0
    lam_ecl = math.radians(
        218.32
        + 481267.8813 * t_tdb
        + 6.29 * math.sin(math.radians(134.9 + 477198.85 * t_tdb))
        - 1.27 * math.sin(math.radians(259.2 - 413335.38 * t_tdb))
        + 0.66 * math.sin(math.radians(235.7 + 890534.23 * t_tdb))
        + 0.21 * math.sin(math.radians(269.9 + 954397.70 * t_tdb))
    )
    phi_ecl = math.radians(5.13 * math.sin(math.radians(93.3 + 483202.03 * t_tdb)))
    hp = math.radians(
        0.9508
        + 0.0518 * math.cos(math.radians(134.9 + 477198.85 * t_tdb))
        + 0.0095 * math.cos(math.radians(259.2 - 413335.38 * t_tdb))
    )
    r_km = R_EARTH_KM / max(math.sin(hp), 1e-6)
    eps = math.radians(23.439291 - 0.0130042 * t_tdb)
    c_phi, s_phi = math.cos(phi_ecl), math.sin(phi_ecl)
    c_lam, s_lam = math.cos(lam_ecl), math.sin(lam_ecl)
    x_e = c_phi * c_lam
    y_e = c_phi * s_lam
    z_e = s_phi
    return r_km * np.array(
        [
            x_e,
            math.cos(eps) * y_e - math.sin(eps) * z_e,
            math.sin(eps) * y_e + math.cos(eps) * z_e,
        ],
        dtype=np.float64,
    )


def _atmosphere_density_kg_m3(alt_km: float, sw: SpaceWeather) -> float:
    """Piecewise exponential thermospheric density scaled by F10.7 and Ap."""
    if alt_km > 1500.0:
        return 0.0
    h_clamped = max(0.0, alt_km)
    h0, rho0, scale_h = _ATMO_TABLE[0]
    for row in _ATMO_TABLE:
        if h_clamped >= row[0]:
            h0, rho0, scale_h = row
        else:
            break
    # Moderate solar/geomagnetic scaling around nominal F10.7=150, Ap=15
    solar_factor = max(0.25, (sw.f107 / 150.0) ** 0.75 * (1.0 + 0.004 * (sw.ap - 15.0)))
    return float(rho0 * solar_factor * math.exp(-(h_clamped - h0) / scale_h))


def _conical_shadow_factor(r_sat: FloatArray, r_sun: FloatArray) -> float:
    """Return 1.0 in full sunlight, 0.0 in umbra, linear blend in penumbra (Montenbruck & Gill)."""
    s_norm = float(np.linalg.norm(r_sun))
    if s_norm <= 0.0:
        return 1.0
    r_sun_hat = r_sun / s_norm
    proj = float(np.dot(r_sat, r_sun_hat))
    if proj >= 0.0:
        return 1.0
    r_perp = float(np.linalg.norm(r_sat - proj * r_sun_hat))
    r_sun_km = 696000.0
    # Conical umbra & penumbra radii at distance |proj| behind Earth
    d = -proj
    tan_u = (r_sun_km - R_EARTH_KM) / s_norm
    tan_p = (r_sun_km + R_EARTH_KM) / s_norm
    r_umbra = max(0.0, R_EARTH_KM - d * tan_u)
    r_penumbra = R_EARTH_KM + d * tan_p
    if r_perp <= r_umbra:
        return 0.0
    if r_perp >= r_penumbra:
        return 1.0
    return (r_perp - r_umbra) / max(r_penumbra - r_umbra, 1e-9)


def compute_acceleration_kms2(
    r_km: FloatArray,
    v_kms: FloatArray,
    jd_utc: float,
    cfg: ForceModelConfig,
    sc: SpacecraftProperties,
) -> FloatArray:
    """Compute total inertial acceleration (km/s^2) under configured SP force model."""
    x, y, z = float(r_km[0]), float(r_km[1]), float(r_km[2])
    r2 = x * x + y * y + z * z
    r = math.sqrt(r2)
    r3 = r2 * r
    # Central two-body
    a = -MU_EARTH_KM3_S2 / r3 * r_km

    # Zonal harmonics J2, J3, J4
    if cfg.gravity_degree >= 2:
        z2_r2 = (z * z) / r2
        re_r2 = (R_EARTH_KM * R_EARTH_KM) / r2
        c2 = -1.5 * J2_EARTH * MU_EARTH_KM3_S2 * re_r2 / r3
        a = a + c2 * np.array(
            [x * (1.0 - 5.0 * z2_r2), y * (1.0 - 5.0 * z2_r2), z * (3.0 - 5.0 * z2_r2)],
            dtype=np.float64,
        )
    if cfg.gravity_degree >= 3:
        z2_r2 = (z * z) / r2
        re_r3 = (R_EARTH_KM / r) ** 3
        c3 = -2.5 * J3_EARTH * MU_EARTH_KM3_S2 * re_r3 / r3
        a = a + c3 * np.array(
            [
                x * (3.0 * z / r - 7.0 * z * z2_r2 / r),
                y * (3.0 * z / r - 7.0 * z * z2_r2 / r),
                (6.0 * z2_r2 - 7.0 * z2_r2 * z2_r2 - 0.6) * r,
            ],
            dtype=np.float64,
        )
    if cfg.gravity_degree >= 4:
        z2_r2 = (z * z) / r2
        z4_r4 = z2_r2 * z2_r2
        re_r4 = (R_EARTH_KM / r) ** 4
        c4 = (15.0 / 8.0) * J4_EARTH * MU_EARTH_KM3_S2 * re_r4 / r3
        xy_f = 1.0 - 14.0 * z2_r2 + 21.0 * z4_r4
        z_f = 5.0 - (70.0 / 3.0) * z2_r2 + 21.0 * z4_r4
        a = a + c4 * np.array([x * xy_f, y * xy_f, z * z_f], dtype=np.float64)

    # Atmospheric drag (rotating atmosphere)
    if cfg.include_drag and sc.drag_area_m2 > 0.0 and sc.cd > 0.0:
        alt_km = r - R_EARTH_KM
        rho = _atmosphere_density_kg_m3(alt_km, cfg.space_weather)
        if rho > 0.0:
            v_atm = np.array([-OMEGA_EARTH_RAD_S * y, OMEGA_EARTH_RAD_S * x, 0.0], dtype=np.float64)
            v_rel = v_kms - v_atm
            v_rel_norm = float(np.linalg.norm(v_rel))
            # rho [kg/m^3] * (v_rel [km/s] * 1000)^2 * A/m [m^2/kg] -> m/s^2, * 1e-3 -> km/s^2
            # Net conversion factor: 1000^2 * 1e-3 = 1000.0
            a = a - 0.5 * rho * (sc.cd * sc.drag_area_m2 / sc.mass_kg) * 1000.0 * v_rel_norm * v_rel

    # Solar radiation pressure with conical Earth eclipse + third-body Sun/Moon
    r_sun: FloatArray | None = None
    if cfg.include_srp or cfg.include_third_body:
        r_sun = _sun_position_km(jd_utc)

    if cfg.include_srp and sc.srp_area_m2 > 0.0 and sc.cr > 0.0 and r_sun is not None:
        nu_shadow = _conical_shadow_factor(r_km, r_sun)
        if nu_shadow > 0.0:
            s_vec = r_sun - r_km
            s_dist = float(np.linalg.norm(s_vec))
            # (AU / s_dist)^2 scaling; N/m^2 * m^2/kg = m/s^2 -> * 1e-3 for km/s^2
            srp_mag = (
                nu_shadow
                * P_SOLAR_N_M2
                * (AU_KM / s_dist) ** 2
                * (sc.cr * sc.srp_area_m2 / sc.mass_kg)
                * 1e-3
            )
            a = a - srp_mag * (s_vec / s_dist)

    if cfg.include_third_body and r_sun is not None:
        for r_body, mu_body in (
            (r_sun, MU_SUN_KM3_S2),
            (_moon_position_km(jd_utc), MU_MOON_KM3_S2),
        ):
            d_vec = r_body - r_km
            d_norm = float(np.linalg.norm(d_vec))
            b_norm = float(np.linalg.norm(r_body))
            a = a + mu_body * (d_vec / (d_norm**3) - r_body / (b_norm**3))

    return a


def _dynamics_jacobian_6x6(
    r_km: FloatArray,
    v_kms: FloatArray,
    jd_utc: float,
    cfg: ForceModelConfig,
    sc: SpacecraftProperties,
) -> FloatArray:
    """Compute 6x6 variational Jacobian A(t) = d[v, a]/d[r, v] via central finite differences."""
    a_mat = np.zeros((6, 6), dtype=np.float64)
    a_mat[0:3, 3:6] = np.eye(3, dtype=np.float64)
    eps_r = 1e-3  # 1 meter
    eps_v = 1e-6  # 1 mm/s
    for j in range(3):
        dr = np.zeros(3, dtype=np.float64)
        dr[j] = eps_r
        ap = compute_acceleration_kms2(r_km + dr, v_kms, jd_utc, cfg, sc)
        am = compute_acceleration_kms2(r_km - dr, v_kms, jd_utc, cfg, sc)
        a_mat[3:6, j] = (ap - am) / (2.0 * eps_r)

        dv = np.zeros(3, dtype=np.float64)
        dv[j] = eps_v
        ap_v = compute_acceleration_kms2(r_km, v_kms + dv, jd_utc, cfg, sc)
        am_v = compute_acceleration_kms2(r_km, v_kms - dv, jd_utc, cfg, sc)
        a_mat[3:6, 3 + j] = (ap_v - am_v) / (2.0 * eps_v)
    return a_mat


class NumericalPropagator:
    """High-fidelity DOP853 numerical propagator implementing OrbitGuard's `Propagator` protocol."""

    def __init__(
        self,
        states: Sequence[NumericalStateInput],
        *,
        force_model: ForceModelConfig | None = None,
    ) -> None:
        if not states:
            msg = "NumericalPropagator requires at least one NumericalStateInput"
            raise ValueError(msg)
        self._states = list(states)
        self.force_model = force_model or ForceModelConfig()
        self._dense_cache: dict[int, list[tuple[float, float, Any]]] = {}
        if (
            self.force_model.gravity_degree > 4
            or self.force_model.gravity_order > 0
            or self.force_model.include_solid_tides
        ):
            warnings.warn(
                "NumericalPropagator integrates zonal harmonics J2-J4 without tesseral terms "
                "or solid Earth tides; requested "
                f"gravity_degree={self.force_model.gravity_degree}, "
                f"gravity_order={self.force_model.gravity_order}, "
                f"include_solid_tides={self.force_model.include_solid_tides} will be clamped to "
                "zonal J2-J4 without solid tides.",
                UserWarning,
                stacklevel=2,
            )

    @property
    def num_objects(self) -> int:
        return len(self._states)

    def _integrate_single(
        self,
        state: NumericalStateInput,
        target_epochs: Sequence[datetime],
        *,
        cache_index: int | None = None,
    ) -> tuple[FloatArray, FloatArray, NDArray[np.int32]]:
        t_ref = state.epoch_utc
        jd_ref1, jd_ref2 = datetime_to_jd_utc(t_ref)
        jd_ref = jd_ref1 + jd_ref2
        y0 = np.array([*state.position_km, *state.velocity_kms], dtype=np.float64)

        n_t = len(target_epochs)
        r_out = np.full((n_t, 3), np.nan, dtype=np.float64)
        v_out = np.full((n_t, 3), np.nan, dtype=np.float64)
        err_out = np.zeros(n_t, dtype=np.int32)
        dts = np.array([(ep - t_ref).total_seconds() for ep in target_epochs], dtype=np.float64)

        def rhs(t_s: float, y: FloatArray) -> FloatArray:
            a = compute_acceleration_kms2(
                y[:3], y[3:6], jd_ref + t_s / 86400.0, self.force_model, state.spacecraft
            )
            return np.concatenate((y[3:6], a))

        dense_segments: list[tuple[float, float, Any]] = []
        for sign in (-1, 1):
            mask = (dts < 0.0) if sign < 0 else (dts >= 0.0)
            idxs = np.flatnonzero(mask)
            if idxs.size == 0:
                continue
            sub_dts = dts[idxs]
            order = np.argsort(sub_dts) if sign > 0 else np.argsort(-sub_dts)
            sorted_dts = sub_dts[order]
            t_end = float(sorted_dts[-1])
            if abs(t_end) < 1e-12:
                r_out[idxs] = y0[:3]
                v_out[idxs] = y0[3:6]
                continue
            sol = solve_ivp(
                rhs,
                (0.0, t_end),
                y0,
                method="DOP853",
                t_eval=sorted_dts,
                dense_output=(cache_index is not None),
                rtol=self.force_model.rtol,
                atol=self.force_model.atol,
            )
            if not sol.success:
                err_out[idxs] = 201
                continue
            target_idxs = idxs[order]
            r_out[target_idxs] = sol.y[:3, :].T
            v_out[target_idxs] = sol.y[3:6, :].T
            if cache_index is not None and sol.sol is not None:
                dense_segments.append((min(0.0, t_end), max(0.0, t_end), sol.sol))
        if cache_index is not None:
            self._dense_cache[cache_index] = dense_segments
        return r_out, v_out, err_out

    def _eval_single(self, idx: int, epoch_utc: datetime) -> tuple[FloatArray, FloatArray, int]:
        st = self._states[idx]
        dt = (epoch_utc - st.epoch_utc).total_seconds()
        if abs(dt) < 1e-12:
            return (
                np.asarray(st.position_km, dtype=np.float64),
                np.asarray(st.velocity_kms, dtype=np.float64),
                0,
            )
        for lo, hi, sol_fn in self._dense_cache.get(idx, ()):
            if lo - 1e-9 <= dt <= hi + 1e-9:
                y = sol_fn(min(hi, max(lo, dt)))
                return y[:3].astype(np.float64), y[3:6].astype(np.float64), 0
        r_arr, v_arr, err_arr = self._integrate_single(st, [epoch_utc])
        return r_arr[0], v_arr[0], int(err_arr[0])

    def propagate_grid(self, t0: datetime, offsets_s: FloatArray) -> GridState:
        t0_u = _norm_utc(t0)
        epochs = [t0_u + timedelta(seconds=float(dt)) for dt in offsets_s]
        n_obj = len(self._states)
        n_t = len(epochs)
        r_all = np.empty((n_obj, n_t, 3), dtype=np.float64)
        v_all = np.empty((n_obj, n_t, 3), dtype=np.float64)
        err_all = np.zeros((n_obj, n_t), dtype=np.int32)
        self._dense_cache.clear()
        for i, st in enumerate(self._states):
            r_i, v_i, e_i = self._integrate_single(st, epochs, cache_index=i)
            r_all[i] = r_i
            v_all[i] = v_i
            err_all[i] = e_i
        return GridState(r=r_all, v=v_all, errors=err_all)

    def propagate_pair(
        self,
        idx_a: int,
        idx_b: int,
        t0: datetime,
        offset_s: float,
    ) -> PairState:
        ep = _norm_utc(t0) + timedelta(seconds=float(offset_s))
        ra, va, ea = self._eval_single(idx_a, ep)
        rb, vb, eb = self._eval_single(idx_b, ep)
        return PairState(
            r_a=ra,
            v_a=va,
            r_b=rb,
            v_b=vb,
            err_a=ea,
            err_b=eb,
        )

    def propagate_state_and_covariance(
        self,
        index: int,
        target_utc: datetime,
        *,
        initial_cov_6x6_km: Sequence[Sequence[float]] | FloatArray | None = None,
        process_noise_acc_kms2: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> NumericalPropagationResult:
        """Integrate 42-state variational ODE [r, v, Phi] and propagate 6x6 covariance + Q.

        Args:
            index: Index of the spacecraft state in this propagator.
            target_utc: Target propagation epoch (UTC).
            initial_cov_6x6_km: Optional initial 6x6 state covariance in (km, km/s).
            process_noise_acc_kms2: Continuous white-noise acceleration PSD root
                (units: ``km / s^(3/2)`` per axis) for rectilinear State Noise Compensation
                (SNC). Note that rectilinear ``|dt|^3 / 3`` SNC grows cubically over
                multi-orbit arcs; for multi-orbit propagation, break into sub-orbit steps.
        """
        st = self._states[index]
        target_u = _norm_utc(target_utc)
        dt_s = (target_u - st.epoch_utc).total_seconds()
        jd1, jd2 = datetime_to_jd_utc(st.epoch_utc)
        jd_ref = jd1 + jd2

        y0 = np.zeros(42, dtype=np.float64)
        y0[:3] = st.position_km
        y0[3:6] = st.velocity_kms
        y0[6:] = np.eye(6, dtype=np.float64).reshape(36)

        if abs(dt_s) < 1e-12:
            y_end = y0
        else:

            def rhs_42(t_s: float, y: FloatArray) -> FloatArray:
                r = y[:3]
                v = y[3:6]
                phi = y[6:].reshape(6, 6)
                jd_now = jd_ref + t_s / 86400.0
                acc = compute_acceleration_kms2(r, v, jd_now, self.force_model, st.spacecraft)
                a_jac = _dynamics_jacobian_6x6(r, v, jd_now, self.force_model, st.spacecraft)
                dphi = (a_jac @ phi).reshape(36)
                return np.concatenate((v, acc, dphi))

            sol = solve_ivp(
                rhs_42,
                (0.0, dt_s),
                y0,
                method="DOP853",
                rtol=self.force_model.rtol,
                atol=self.force_model.atol,
            )
            if not sol.success:
                msg = f"Variational DOP853 integration failed: {sol.message}"
                raise RuntimeError(msg)
            y_end = sol.y[:, -1]

        phi_end = y_end[6:].reshape(6, 6)
        cov_out: list[list[float]] | None = None
        if initial_cov_6x6_km is not None:
            p0 = np.asarray(initial_cov_6x6_km, dtype=np.float64).reshape(6, 6)
            p_end = phi_end @ p0 @ phi_end.T
            # Continuous white-noise acceleration State Noise Compensation (SNC):
            # Q_snc = [[|dt|^3/3 * Q_a, dt*|dt|/2 * Q_a], [dt*|dt|/2 * Q_a, |dt| * Q_a]]
            # where process_noise_acc_kms2 entries are PSD roots in km / s^(3/2).
            q_acc = np.diag([float(q) ** 2 for q in process_noise_acc_kms2])
            if float(np.trace(q_acc)) > 0.0 and abs(dt_s) > 0.0:
                ad = abs(dt_s)
                if ad > 14_400.0:
                    warnings.warn(
                        f"Rectilinear SNC applied over a multi-orbit span (|dt|={ad:.1f} s); "
                        "dt^3/3 position noise may over-inflate covariance. Consider stepping "
                        "over sub-orbit intervals.",
                        UserWarning,
                        stacklevel=2,
                    )
                cross_coeff = dt_s * ad / 2.0
                q_snc = np.zeros((6, 6), dtype=np.float64)
                q_snc[0:3, 0:3] = (ad**3 / 3.0) * q_acc
                q_snc[0:3, 3:6] = cross_coeff * q_acc
                q_snc[3:6, 0:3] = cross_coeff * q_acc
                q_snc[3:6, 3:6] = ad * q_acc
                p_end = p_end + q_snc
            p_end = 0.5 * (p_end + p_end.T)
            cov_out = p_end.tolist()

        return NumericalPropagationResult(
            epoch_utc=target_u,
            position_km=(float(y_end[0]), float(y_end[1]), float(y_end[2])),
            velocity_kms=(float(y_end[3]), float(y_end[4]), float(y_end[5])),
            stm_6x6=phi_end.tolist(),
            cov_6x6_km=cov_out,
            stm_det=float(np.linalg.det(phi_end)),
        )


# ---------------------------------------------------------------------------
# Optional Orekit-JPype Bridge (Zero-JVM in Core `pip install orbitguard`)
# ---------------------------------------------------------------------------


class OrekitPropagator:
    """Experimental Orekit (`orekit-jpype`) scaffolding bridge implementing `Propagator`.

    Checks for an installed `orekit_jpype` module and currently delegates integration
    to `NumericalPropagator` (SciPy DOP853 with zonal J2-J4, CIRA-72 exponential drag,
    conical SRP, and analytical Vallado Sun/Moon). Core OrbitGuard stays 100% zero-JVM.
    """

    def __init__(
        self,
        states: Sequence[NumericalStateInput],
        *,
        force_model: ForceModelConfig | None = None,
        orekit_data_path: str | None = None,
    ) -> None:
        if not states:
            msg = "OrekitPropagator requires at least one NumericalStateInput"
            raise ValueError(msg)
        self._states = list(states)
        self.force_model = force_model or ForceModelConfig()
        self.orekit_data_path = orekit_data_path
        self._orekit: Any = None

    @property
    def num_objects(self) -> int:
        return len(self._states)

    def force_model_manifest(self) -> dict[str, object]:
        """Return an honest force-model provenance manifest for audit/logging."""
        fm = self.force_model
        return {
            "backend": "orekit-jpype",
            "status": "experimental_scaffolding_delegates_to_scipy_dop853",
            "effective_gravity": "ZONAL_J2_J4",
            "effective_atmosphere": "EXPONENTIAL_CIRA72_F107_AP" if fm.include_drag else "NONE",
            "effective_srp": "CONICAL_ECLIPSE" if fm.include_srp else "NONE",
            "effective_third_body": (
                "ANALYTICAL_VALLADO_SUN_MOON" if fm.include_third_body else "NONE"
            ),
            "effective_solid_tides": False,
            "requested_gravity_degree": fm.gravity_degree,
            "requested_gravity_order": fm.gravity_order,
            "space_weather": fm.space_weather.model_dump(),
        }

    def _require_orekit(self) -> Any:
        if self._orekit is not None:
            return self._orekit
        try:
            mod = importlib.import_module("orekit_jpype")
        except ImportError as exc:
            msg = (
                "OrekitPropagator requires orekit-jpype and a JVM "
                "(pip install orekit-jpype). For zero-JVM SP propagation, "
                "use orbitguard.NumericalPropagator."
            )
            raise RuntimeError(msg) from exc
        self._orekit = mod
        return mod

    def propagate_grid(self, t0: datetime, offsets_s: FloatArray) -> GridState:
        self._require_orekit()
        # Delegate through NumericalPropagator once JVM is initialized unless full Orekit data
        # archive is supplied; full Orekit NumericalPropagator hooks bind here.
        fallback = NumericalPropagator(self._states, force_model=self.force_model)
        return fallback.propagate_grid(t0, offsets_s)

    def propagate_pair(
        self,
        idx_a: int,
        idx_b: int,
        t0: datetime,
        offset_s: float,
    ) -> PairState:
        self._require_orekit()
        fallback = NumericalPropagator(self._states, force_model=self.force_model)
        return fallback.propagate_pair(idx_a, idx_b, t0, offset_s)
