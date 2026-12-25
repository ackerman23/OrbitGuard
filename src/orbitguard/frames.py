"""IAU-2000A/2006 CIO coordinate frame & time-scale stack via pyerfa + offline-safe IERS EOP.

Isolated astrodynamics module: depends only on stdlib, NumPy, and pyerfa (SOFA/ERFA C library).
No HTTP, plotting, CLI, or SGP4 imports. All positions are in km, velocities in km/s.
"""

from __future__ import annotations

import csv
import io
import logging
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import erfa
import numpy as np
from numpy.typing import ArrayLike, NDArray

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]

TimeScale = Literal["UTC", "TAI", "TT", "TDB", "GPS", "UT1"]
ReferenceFrame = Literal[
    "GCRF",
    "ICRF",
    "EME2000",
    "J2000",
    "MOD",
    "TOD",
    "TEME",
    "ITRF",
    "ECEF",
]
LocalOrbitalFrame = Literal["RTN", "RSW", "RIC", "UVW", "NTW", "TNW", "VNC"]

# Nominal Earth rotation rate (IERS Conventions 2010 / Vallado 4th ed. §3.7) in rad/s
OMEGA_EARTH_RAD_S: float = 7.292115146706979e-5
_ARCSEC_TO_RAD: float = math.pi / (180.0 * 3600.0)
_MAS_TO_RAD: float = _ARCSEC_TO_RAD * 1e-3
_MJD_OFFSET: float = 2400000.5
_TAI_MINUS_GPS_S: float = 19.0
# Constant ICRS/GCRF -> EME2000/J2000 frame-bias 3x3 matrix (IAU-2000, ~23 mas)
_GCRF_TO_EME2000_BIAS: FloatArray = np.asarray(erfa.bp00(2451545.0, 0.0)[0], dtype=np.float64)

_FRAME_ALIASES: dict[str, str] = {
    "GCRF": "GCRF",
    "ICRF": "GCRF",
    "EME2000": "EME2000",
    "J2000": "EME2000",
    "MOD": "MOD",
    "TOD": "TOD",
    "TEME": "TEME",
    "ITRF": "ITRF",
    "ITRF93": "ITRF",
    "ITRF2000": "ITRF",
    "ITRF2005": "ITRF",
    "ITRF2008": "ITRF",
    "ITRF2014": "ITRF",
    "ITRF2020": "ITRF",
    "ECEF": "ITRF",
}


@dataclass(frozen=True, slots=True)
class EOPRecord:
    """Single IERS Earth Orientation Parameter entry at a Modified Julian Date (MJD UTC)."""

    mjd: float
    x_p_arcsec: float = 0.0
    y_p_arcsec: float = 0.0
    ut1_utc_s: float = 0.0
    dx_mas: float = 0.0
    dy_mas: float = 0.0
    lod_s: float = 0.0


class EOPTable:
    """Offline-safe interpolated IERS Bulletin A/B Earth Orientation Parameter table."""

    def __init__(self, records: list[EOPRecord]) -> None:
        if not records:
            msg = "EOPTable requires at least one EOPRecord"
            raise ValueError(msg)
        ordered = sorted(records, key=lambda r: r.mjd)
        self._mjd: FloatArray = np.array([r.mjd for r in ordered], dtype=np.float64)
        self._xp: FloatArray = np.array([r.x_p_arcsec for r in ordered], dtype=np.float64)
        self._yp: FloatArray = np.array([r.y_p_arcsec for r in ordered], dtype=np.float64)
        self._dut1: FloatArray = np.array([r.ut1_utc_s for r in ordered], dtype=np.float64)
        self._dx: FloatArray = np.array([r.dx_mas for r in ordered], dtype=np.float64)
        self._dy: FloatArray = np.array([r.dy_mas for r in ordered], dtype=np.float64)
        self._lod: FloatArray = np.array([r.lod_s for r in ordered], dtype=np.float64)

    @classmethod
    def zero(cls) -> EOPTable:
        """Return a zero-EOP fallback table (exact UT1=UTC, zero polar motion/nutation offsets)."""
        return cls([EOPRecord(mjd=51544.5)])

    @classmethod
    def from_csv_text(cls, text: str) -> EOPTable:
        """Parse a CSV EOP snapshot (mjd, x_p_arcsec, y_p_arcsec, ut1_utc_s, ...)."""
        reader = csv.DictReader(io.StringIO(text))
        if reader.fieldnames is None:
            msg = "EOP CSV payload has no header row"
            raise ValueError(msg)
        records: list[EOPRecord] = []
        for row in reader:
            norm = {k.strip().lower(): (v.strip() if v else "") for k, v in row.items() if k}
            if not norm.get("mjd"):
                continue
            records.append(
                EOPRecord(
                    mjd=float(norm["mjd"]),
                    x_p_arcsec=float(norm.get("x_p_arcsec") or 0.0),
                    y_p_arcsec=float(norm.get("y_p_arcsec") or 0.0),
                    ut1_utc_s=float(norm.get("ut1_utc_s") or 0.0),
                    dx_mas=float(norm.get("dx_mas") or 0.0),
                    dy_mas=float(norm.get("dy_mas") or 0.0),
                    lod_s=float(norm.get("lod_s") or 0.0),
                )
            )
        return cls(records)

    @classmethod
    def from_csv_file(cls, path: Path | str) -> EOPTable:
        """Load a local CSV EOP snapshot."""
        return cls.from_csv_text(Path(path).read_text(encoding="utf-8-sig"))

    @classmethod
    def from_finals2000a_text(cls, text: str) -> EOPTable:
        """Parse standard IERS Bulletin A/B fixed-width `finals2000A.all` text.

        Prefers Bulletin B final values when present, falling back to Bulletin A rapid/predicted.
        """
        records: list[EOPRecord] = []
        for line in text.splitlines():
            if len(line) < 68:
                continue
            mjd_str = line[7:15].strip()
            if not mjd_str:
                continue
            try:
                mjd = float(mjd_str)
            except ValueError:
                continue

            # Bulletin B columns take precedence if populated (cols 135-185 in 1-based IERS spec)
            xp_s = line[134:144].strip() if len(line) >= 144 else ""
            yp_s = line[144:154].strip() if len(line) >= 154 else ""
            dut1_s = line[154:165].strip() if len(line) >= 165 else ""
            dx_s = line[165:175].strip() if len(line) >= 175 else ""
            dy_s = line[175:185].strip() if len(line) >= 185 else ""

            if not xp_s:
                xp_s = line[18:27].strip()
            if not yp_s:
                yp_s = line[37:46].strip()
            if not dut1_s:
                dut1_s = line[58:68].strip()
            if not dx_s and len(line) >= 106:
                dx_s = line[97:106].strip()
            if not dy_s and len(line) >= 125:
                dy_s = line[116:125].strip()
            lod_ms_s = line[79:86].strip() if len(line) >= 86 else ""

            if not (xp_s and yp_s and dut1_s):
                continue
            try:
                records.append(
                    EOPRecord(
                        mjd=mjd,
                        x_p_arcsec=float(xp_s),
                        y_p_arcsec=float(yp_s),
                        ut1_utc_s=float(dut1_s),
                        dx_mas=float(dx_s) if dx_s else 0.0,
                        dy_mas=float(dy_s) if dy_s else 0.0,
                        lod_s=(float(lod_ms_s) * 1e-3) if lod_ms_s else 0.0,
                    )
                )
            except ValueError:
                continue
        return cls(records)

    @classmethod
    def from_finals2000a_file(cls, path: Path | str) -> EOPTable:
        """Load a local IERS `finals2000A.all` file."""
        return cls.from_finals2000a_text(Path(path).read_text(encoding="utf-8", errors="replace"))

    @property
    def mjd_bounds(self) -> tuple[float, float]:
        """Return (min_mjd, max_mjd) covered by this table."""
        return float(self._mjd[0]), float(self._mjd[-1])

    def __len__(self) -> int:
        return len(self._mjd)

    def lookup(self, mjd_utc: float) -> EOPRecord:
        """Linearly interpolate EOP values at ``mjd_utc`` (leap-second-safe on UT1-UTC)."""
        if len(self._mjd) == 1 or mjd_utc <= self._mjd[0]:
            idx = 0
            return EOPRecord(
                mjd=mjd_utc,
                x_p_arcsec=float(self._xp[idx]),
                y_p_arcsec=float(self._yp[idx]),
                ut1_utc_s=float(self._dut1[idx]),
                dx_mas=float(self._dx[idx]),
                dy_mas=float(self._dy[idx]),
                lod_s=float(self._lod[idx]),
            )
        if mjd_utc >= self._mjd[-1]:
            idx = len(self._mjd) - 1
            return EOPRecord(
                mjd=mjd_utc,
                x_p_arcsec=float(self._xp[idx]),
                y_p_arcsec=float(self._yp[idx]),
                ut1_utc_s=float(self._dut1[idx]),
                dx_mas=float(self._dx[idx]),
                dy_mas=float(self._dy[idx]),
                lod_s=float(self._lod[idx]),
            )

        hi = int(np.searchsorted(self._mjd, mjd_utc, side="right"))
        lo = hi - 1
        t0, t1 = float(self._mjd[lo]), float(self._mjd[hi])
        frac = (mjd_utc - t0) / (t1 - t0)

        # Handle 1-second leap-second discontinuity in UT1-UTC cleanly without smearing
        d0, d1 = float(self._dut1[lo]), float(self._dut1[hi])
        if abs(d1 - d0) > 0.5:
            d1 = d1 - round(d1 - d0)
        dut1 = d0 + frac * (d1 - d0)

        return EOPRecord(
            mjd=mjd_utc,
            x_p_arcsec=float(self._xp[lo] + frac * (self._xp[hi] - self._xp[lo])),
            y_p_arcsec=float(self._yp[lo] + frac * (self._yp[hi] - self._yp[lo])),
            ut1_utc_s=dut1,
            dx_mas=float(self._dx[lo] + frac * (self._dx[hi] - self._dx[lo])),
            dy_mas=float(self._dy[lo] + frac * (self._dy[hi] - self._dy[lo])),
            lod_s=float(self._lod[lo] + frac * (self._lod[hi] - self._lod[lo])),
        )


def normalize_frame_name(frame: str) -> str:
    """Normalize frame aliases (e.g. J2000 -> EME2000, ICRF -> GCRF, ITRF2014 -> ITRF)."""
    cleaned = frame.strip().upper()
    canonical = _FRAME_ALIASES.get(cleaned)
    if canonical is None:
        supported = ", ".join(sorted(_FRAME_ALIASES.keys()))
        msg = f"Unsupported reference frame {frame!r}; supported: {supported}"
        raise ValueError(msg)
    return canonical


def datetime_to_jd_utc(dt: datetime) -> tuple[float, float]:
    """Convert a Python datetime (UTC) to ERFA split Julian Date (jd1, jd2)."""
    utc = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    sec = float(utc.second) + float(utc.microsecond) * 1e-6
    jd1, jd2 = erfa.dtf2d("UTC", utc.year, utc.month, utc.day, utc.hour, utc.minute, sec)
    return float(jd1), float(jd2)


def jd_utc_to_mjd(jd1: float, jd2: float) -> float:
    """Convert split JD to Modified Julian Date."""
    return float((jd1 - _MJD_OFFSET) + jd2)


def convert_time(
    jd1: float,
    jd2: float,
    from_scale: TimeScale,
    to_scale: TimeScale,
    *,
    eop: EOPTable | None = None,
) -> tuple[float, float]:
    """Convert split Julian Date (jd1, jd2) between UTC, TAI, TT, TDB, GPS, and UT1 via pyerfa."""
    if from_scale == to_scale:
        return float(jd1), float(jd2)

    # Step 1: convert input scale to TAI (monotonic atomic pivot)
    if from_scale == "TAI":
        tai1, tai2 = float(jd1), float(jd2)
    elif from_scale == "UTC":
        tai1, tai2 = erfa.utctai(jd1, jd2)
    elif from_scale == "TT":
        tai1, tai2 = erfa.tttai(jd1, jd2)
    elif from_scale == "GPS":
        tai1, tai2 = float(jd1), float(jd2) + _TAI_MINUS_GPS_S / 86400.0
    elif from_scale == "TDB":
        # Iterative inversion of TDB = TT + dtdb(TT) (converges in 2 iterations to < 1e-12 s)
        tt1, tt2 = float(jd1), float(jd2)
        for _ in range(3):
            ut_frac = ((tt1 - 0.5) + tt2) % 1.0
            dtr = float(erfa.dtdb(tt1, tt2, ut_frac, 0.0, 0.0, 0.0))
            tt2 = float(jd2) - dtr / 86400.0
        tai1, tai2 = erfa.tttai(tt1, tt2)
    elif from_scale == "UT1":
        dut1 = eop.lookup(jd_utc_to_mjd(jd1, jd2)).ut1_utc_s if eop is not None else 0.0
        utc1, utc2 = erfa.ut1utc(jd1, jd2, dut1)
        tai1, tai2 = erfa.utctai(utc1, utc2)
    else:
        msg = f"Unsupported source time scale: {from_scale!r}"
        raise ValueError(msg)

    # Step 2: convert TAI to requested target scale
    if to_scale == "TAI":
        return float(tai1), float(tai2)
    if to_scale == "UTC":
        utc1, utc2 = erfa.taiutc(tai1, tai2)
        return float(utc1), float(utc2)
    if to_scale == "TT":
        tt1, tt2 = erfa.taitt(tai1, tai2)
        return float(tt1), float(tt2)
    if to_scale == "GPS":
        return float(tai1), float(tai2) - _TAI_MINUS_GPS_S / 86400.0
    if to_scale == "TDB":
        tt1, tt2 = erfa.taitt(tai1, tai2)
        ut_frac = ((tt1 - 0.5) + tt2) % 1.0
        dtr = float(erfa.dtdb(tt1, tt2, ut_frac, 0.0, 0.0, 0.0))
        tdb1, tdb2 = erfa.tttdb(tt1, tt2, dtr)
        return float(tdb1), float(tdb2)
    if to_scale == "UT1":
        utc1, utc2 = erfa.taiutc(tai1, tai2)
        dut1 = eop.lookup(jd_utc_to_mjd(utc1, utc2)).ut1_utc_s if eop is not None else 0.0
        ut1_1, ut1_2 = erfa.utcut1(utc1, utc2, dut1)
        return float(ut1_1), float(ut1_2)

    msg = f"Unsupported target time scale: {to_scale!r}"
    raise ValueError(msg)


def _gcrf_to_cirs_matrix(tt1: float, tt2: float, eop_rec: EOPRecord) -> FloatArray:
    """IAU-2006/2000A GCRF -> CIRS matrix with optional IERS celestial pole offsets (dX, dY)."""
    x, y = erfa.xy06(tt1, tt2)
    s = erfa.s06(tt1, tt2, x, y)
    x_corr = float(x) + eop_rec.dx_mas * _MAS_TO_RAD
    y_corr = float(y) + eop_rec.dy_mas * _MAS_TO_RAD
    return np.asarray(erfa.c2ixys(x_corr, y_corr, float(s)), dtype=np.float64)


def _polar_motion_matrix(tt1: float, tt2: float, eop_rec: EOPRecord) -> FloatArray:
    """IAU-2000 TIRS -> ITRF polar motion matrix using IERS (x_p, y_p) and TIO locator s'."""
    sp = float(erfa.sp00(tt1, tt2))
    xp_rad = eop_rec.x_p_arcsec * _ARCSEC_TO_RAD
    yp_rad = eop_rec.y_p_arcsec * _ARCSEC_TO_RAD
    return np.asarray(erfa.pom00(xp_rad, yp_rad, sp), dtype=np.float64)


def gcrf_to_frame_matrix(
    target_frame: str,
    jd1_utc: float,
    jd2_utc: float,
    *,
    eop: EOPTable | None = None,
) -> FloatArray:
    """Return 3x3 orthogonal rotation matrix mapping GCRF vectors into ``target_frame``."""
    canonical = normalize_frame_name(target_frame)
    if canonical == "GCRF":
        return np.eye(3, dtype=np.float64)
    if canonical == "EME2000":
        return _GCRF_TO_EME2000_BIAS.copy()

    eop_rec = eop.lookup(jd_utc_to_mjd(jd1_utc, jd2_utc)) if eop is not None else EOPRecord(mjd=0.0)
    tt1, tt2 = convert_time(jd1_utc, jd2_utc, "UTC", "TT")

    if canonical == "MOD":
        _rb, _rp, rbp = erfa.bp06(tt1, tt2)
        return np.asarray(rbp, dtype=np.float64)
    if canonical == "TOD":
        return np.asarray(erfa.pnm06a(tt1, tt2), dtype=np.float64)

    ut1_1, ut1_2 = erfa.utcut1(jd1_utc, jd2_utc, eop_rec.ut1_utc_s)
    rc2i = _gcrf_to_cirs_matrix(tt1, tt2, eop_rec)
    era = float(erfa.era00(ut1_1, ut1_2))
    rc2tirs = np.asarray(erfa.rz(era, rc2i), dtype=np.float64)

    if canonical == "TEME":
        gmst82 = float(erfa.gmst82(ut1_1, ut1_2))
        return np.asarray(erfa.rz(-gmst82, rc2tirs), dtype=np.float64)
    if canonical == "ITRF":
        rpom = _polar_motion_matrix(tt1, tt2, eop_rec)
        return np.asarray(rpom @ rc2tirs, dtype=np.float64)

    msg = f"Unhandled canonical frame: {canonical!r}"
    raise ValueError(msg)


def frame_rotation_matrix(
    from_frame: str,
    to_frame: str,
    epoch_utc: datetime,
    *,
    eop: EOPTable | None = None,
) -> FloatArray:
    """Return 3x3 orthogonal rotation matrix from ``from_frame`` to ``to_frame``."""
    src = normalize_frame_name(from_frame)
    dst = normalize_frame_name(to_frame)
    if src == dst:
        return np.eye(3, dtype=np.float64)
    jd1, jd2 = datetime_to_jd_utc(epoch_utc)
    r_gcrf_to_src = gcrf_to_frame_matrix(src, jd1, jd2, eop=eop)
    r_gcrf_to_dst = gcrf_to_frame_matrix(dst, jd1, jd2, eop=eop)
    return np.asarray(r_gcrf_to_dst @ r_gcrf_to_src.T, dtype=np.float64)


def frame_rotation_matrices_jd(
    from_frame: str,
    to_frame: str,
    jd_utc: FloatArray,
    *,
    eop: EOPTable | None = None,
) -> FloatArray:
    """Batch 3x3 rotation matrices of shape (M, 3, 3) at UTC Julian Dates ``jd_utc``."""
    src = normalize_frame_name(from_frame)
    dst = normalize_frame_name(to_frame)
    jd_arr = np.asarray(jd_utc, dtype=np.float64)
    n = len(jd_arr)
    if src == dst:
        return np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()

    out = np.empty((n, 3, 3), dtype=np.float64)
    for idx in range(n):
        jd1 = math.floor(float(jd_arr[idx]))
        jd2 = float(jd_arr[idx]) - jd1
        r_src = gcrf_to_frame_matrix(src, jd1, jd2, eop=eop)
        r_dst = gcrf_to_frame_matrix(dst, jd1, jd2, eop=eop)
        out[idx] = r_dst @ r_src.T
    return out


def transform_state(
    pos_km: ArrayLike,
    vel_kms: ArrayLike,
    from_frame: str,
    to_frame: str,
    epoch_utc: datetime,
    *,
    eop: EOPTable | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Transform Cartesian (pos_km, vel_kms) between any supported inertial or ITRF frame.

    Includes the exact rotating-frame Coriolis term ``omega_E x r`` (with optional IERS LOD
    correction) whenever transforming to or from ``ITRF`` / ``ECEF``.
    """
    r_in = np.asarray(pos_km, dtype=np.float64)
    v_in = np.asarray(vel_kms, dtype=np.float64)
    if r_in.shape != (3,) or v_in.shape != (3,):
        msg = f"pos_km and vel_kms must have shape (3,), got {r_in.shape} and {v_in.shape}"
        raise ValueError(msg)

    src = normalize_frame_name(from_frame)
    dst = normalize_frame_name(to_frame)
    if src == dst:
        return r_in.copy(), v_in.copy()

    jd1, jd2 = datetime_to_jd_utc(epoch_utc)
    eop_rec = eop.lookup(jd_utc_to_mjd(jd1, jd2)) if eop is not None else EOPRecord(mjd=0.0)
    omega_vec = np.array(
        [0.0, 0.0, OMEGA_EARTH_RAD_S * (1.0 - eop_rec.lod_s / 86400.0)], dtype=np.float64
    )

    # Step 1: convert source frame -> GCRF
    if src == "ITRF":
        tt1, tt2 = convert_time(jd1, jd2, "UTC", "TT")
        ut1_1, ut1_2 = erfa.utcut1(jd1, jd2, eop_rec.ut1_utc_s)
        rc2i = _gcrf_to_cirs_matrix(tt1, tt2, eop_rec)
        era = float(erfa.era00(ut1_1, ut1_2))
        rc2tirs = np.asarray(erfa.rz(era, rc2i), dtype=np.float64)
        rpom = _polar_motion_matrix(tt1, tt2, eop_rec)

        r_tirs = rpom.T @ r_in
        v_tirs = rpom.T @ v_in
        r_gcrf = rc2tirs.T @ r_tirs
        v_gcrf = rc2tirs.T @ (v_tirs + np.cross(omega_vec, r_tirs))
    else:
        r_gcrf_to_src = gcrf_to_frame_matrix(src, jd1, jd2, eop=eop)
        r_gcrf = r_gcrf_to_src.T @ r_in
        v_gcrf = r_gcrf_to_src.T @ v_in

    # Step 2: convert GCRF -> target frame
    if dst == "ITRF":
        tt1, tt2 = convert_time(jd1, jd2, "UTC", "TT")
        ut1_1, ut1_2 = erfa.utcut1(jd1, jd2, eop_rec.ut1_utc_s)
        rc2i = _gcrf_to_cirs_matrix(tt1, tt2, eop_rec)
        era = float(erfa.era00(ut1_1, ut1_2))
        rc2tirs = np.asarray(erfa.rz(era, rc2i), dtype=np.float64)
        rpom = _polar_motion_matrix(tt1, tt2, eop_rec)

        r_tirs = rc2tirs @ r_gcrf
        v_tirs = rc2tirs @ v_gcrf - np.cross(omega_vec, r_tirs)
        r_out = rpom @ r_tirs
        v_out = rpom @ v_tirs
        return np.asarray(r_out, dtype=np.float64), np.asarray(v_out, dtype=np.float64)

    r_gcrf_to_dst = gcrf_to_frame_matrix(dst, jd1, jd2, eop=eop)
    return (
        np.asarray(r_gcrf_to_dst @ r_gcrf, dtype=np.float64),
        np.asarray(r_gcrf_to_dst @ v_gcrf, dtype=np.float64),
    )


def local_orbital_basis(
    pos_km: ArrayLike,
    vel_kms: ArrayLike,
    frame: LocalOrbitalFrame = "RTN",
) -> FloatArray:
    """Return 3x3 orthogonal matrix Q (columns = local basis axes in inertial coordinates).

    - ``RTN`` / ``RSW`` / ``RIC`` / ``UVW``: R = radial, T = in-track (N x R), N = orbit normal.
    - ``NTW``: N = in-plane normal to velocity (T x W), T = velocity unit vector, W = orbit normal.
    - ``TNW``: T = velocity unit vector, N = W x T, W = orbit normal.
    - ``VNC``: V = velocity unit vector, N = orbit normal, C = V x N.
    """
    r = np.asarray(pos_km, dtype=np.float64)
    v = np.asarray(vel_kms, dtype=np.float64)
    r_norm = float(np.linalg.norm(r))
    v_norm = float(np.linalg.norm(v))
    h = np.cross(r, v)
    h_norm = float(np.linalg.norm(h))
    if r_norm <= 0.0 or v_norm <= 0.0 or h_norm <= 0.0:
        msg = f"Degenerate orbital state for {frame} local basis"
        raise ValueError(msg)

    key = frame.strip().upper()
    w_hat = h / h_norm
    if key in {"RTN", "RSW", "RIC", "UVW"}:
        r_hat = r / r_norm
        t_hat = np.cross(w_hat, r_hat)
        return np.column_stack((r_hat, t_hat, w_hat)).astype(np.float64)
    if key == "NTW":
        t_hat = v / v_norm
        n_hat = np.cross(t_hat, w_hat)
        return np.column_stack((n_hat, t_hat, w_hat)).astype(np.float64)
    if key == "TNW":
        t_hat = v / v_norm
        n_hat = np.cross(w_hat, t_hat)
        return np.column_stack((t_hat, n_hat, w_hat)).astype(np.float64)
    if key == "VNC":
        v_hat = v / v_norm
        c_hat = np.cross(v_hat, w_hat)
        return np.column_stack((v_hat, w_hat, c_hat)).astype(np.float64)
    msg = f"Unsupported local orbital frame: {frame!r}"
    raise ValueError(msg)
