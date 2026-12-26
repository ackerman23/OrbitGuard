"""Optional compiled Rust PyO3 accelerator bridge with automatic pure-Python fallback.

Set ``ORBITGUARD_BACKEND=python`` to force the pure-Python reference implementation,
``ORBITGUARD_BACKEND=rust`` to require the compiled ``_orbitguard_core`` extension,
or leave unset / ``auto`` (default) to use Rust when installed and fall back seamlessly.
"""

from __future__ import annotations

import importlib
import os
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int32]

try:
    _CORE: Any | None = importlib.import_module("_orbitguard_core")
except ImportError:
    _CORE = None


def rust_available() -> bool:
    """Return True when the compiled Rust ``_orbitguard_core`` extension is importable."""
    return _CORE is not None


def active_backend() -> Literal["rust", "python"]:
    """Resolve the active compute backend respecting ``ORBITGUARD_BACKEND``."""
    mode = os.environ.get("ORBITGUARD_BACKEND", "auto").strip().lower()
    if mode == "python":
        return "python"
    if mode == "rust":
        if _CORE is None:
            msg = "ORBITGUARD_BACKEND=rust requested, but _orbitguard_core is not installed."
            raise RuntimeError(msg)
        return "rust"
    return "rust" if _CORE is not None else "python"


def rust_pc_2d_serra_principal(
    x_m: float,
    y_m: float,
    sigma_x: float,
    sigma_y: float,
    hbr_km: float,
) -> float | None:
    """Evaluate Serra 2D Pc in Rust when enabled; return None to fall back to Python."""
    if active_backend() != "rust" or _CORE is None:
        return None
    val = float(_CORE.pc_2d_serra_principal(x_m, y_m, sigma_x, sigma_y, hbr_km))
    return None if val < 0.0 else val


def rust_alfano_pc_max(miss_km: float, hbr_km: float) -> float | None:
    """Evaluate unbounded Alfano Pc_max in Rust when enabled."""
    if active_backend() != "rust" or _CORE is None:
        return None
    return float(_CORE.alfano_pc_max(miss_km, hbr_km))


def rust_screen_chunk_broadphase(
    r: FloatArray,
    v: FloatArray,
    errors: IntArray,
    offsets_s: FloatArray,
    r_coarse_km: float,
    hoots_bounds: tuple[FloatArray, FloatArray, float] | None,
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int]], list[tuple[int, int]]] | None:
    """Run Rayon-parallel 3D spatial-hash + Hoots + range-rate broad-phase in Rust."""
    if active_backend() != "rust" or _CORE is None:
        return None
    r_c = np.ascontiguousarray(r, dtype=np.float64)
    v_c = np.ascontiguousarray(v, dtype=np.float64)
    e_c = np.ascontiguousarray(errors, dtype=np.int32)
    t_c = np.ascontiguousarray(offsets_s, dtype=np.float64)
    if hoots_bounds is not None:
        rp_c = np.ascontiguousarray(hoots_bounds[0], dtype=np.float64)
        ra_c = np.ascontiguousarray(hoots_bounds[1], dtype=np.float64)
        margin = float(hoots_bounds[2])
        res: tuple[list[tuple[int, int, int]], list[tuple[int, int]], list[tuple[int, int]]] = (
            _CORE.screen_chunk_broadphase(
                r_c, v_c, e_c, t_c, float(r_coarse_km), rp_c, ra_c, margin
            )
        )
        return res
    res_no_h: tuple[list[tuple[int, int, int]], list[tuple[int, int]], list[tuple[int, int]]] = (
        _CORE.screen_chunk_broadphase(r_c, v_c, e_c, t_c, float(r_coarse_km), None, None, 0.0)
    )
    return res_no_h


def rust_propagate_sgp4_batch(
    epoch_jd: FloatArray,
    epoch_fr: FloatArray,
    mean_motion_rev_day: FloatArray,
    eccentricity: FloatArray,
    inclination_deg: FloatArray,
    raan_deg: FloatArray,
    argp_deg: FloatArray,
    mean_anomaly_deg: FloatArray,
    bstar: FloatArray,
    jd: FloatArray,
    fr: FloatArray,
) -> tuple[FloatArray, FloatArray, IntArray] | None:
    """Run Rayon-parallel WGS-72 SGP4 propagation in Rust when enabled."""
    if active_backend() != "rust" or _CORE is None:
        return None
    r_out, v_out, e_out = _CORE.propagate_sgp4_batch(
        np.ascontiguousarray(epoch_jd, dtype=np.float64),
        np.ascontiguousarray(epoch_fr, dtype=np.float64),
        np.ascontiguousarray(mean_motion_rev_day, dtype=np.float64),
        np.ascontiguousarray(eccentricity, dtype=np.float64),
        np.ascontiguousarray(inclination_deg, dtype=np.float64),
        np.ascontiguousarray(raan_deg, dtype=np.float64),
        np.ascontiguousarray(argp_deg, dtype=np.float64),
        np.ascontiguousarray(mean_anomaly_deg, dtype=np.float64),
        np.ascontiguousarray(bstar, dtype=np.float64),
        np.ascontiguousarray(jd, dtype=np.float64),
        np.ascontiguousarray(fr, dtype=np.float64),
    )
    return (
        np.asarray(r_out, dtype=np.float64),
        np.asarray(v_out, dtype=np.float64),
        np.asarray(e_out, dtype=np.int32),
    )
