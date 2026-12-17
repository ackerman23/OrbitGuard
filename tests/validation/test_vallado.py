"""Tier-1 Vallado SGP4-VER.TLE reference verification suite (OG-09 / NFR-02).

Validates SGP4Propagator against Vallado's 33-entry SGP4-VER.TLE and tcppver.out
reference output (100% offline):
- Position residual <= 1e-6 km (1 mm)
- Velocity residual <= 1e-9 km/s
- 100% SGP4 error-code match across all 7 errored/decayed test cases
- Explicit WGS-72 gravity constant lock
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sgp4.api import WGS72, WGS84, Satrec
from sgp4.conveniences import sat_epoch_datetime

from orbitguard.propagator import SGP4Propagator

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"
VALLADO_TLE_PATH = FIXTURES_DIR / "SGP4-VER.TLE"
VALLADO_OUT_PATH = FIXTURES_DIR / "tcppver.out"

POS_TOL_KM = 1e-6
VEL_TOL_KMS = 1e-9


@dataclass(frozen=True, slots=True)
class _ValladoTLEEntry:
    satnum: int
    line1: str
    line2: str
    tstart: float
    tend: float
    tstep: float


@dataclass(frozen=True, slots=True)
class _ValladoRefRow:
    tsince_min: float
    r_km: NDArray[np.float64]
    v_kms: NDArray[np.float64]


def _parse_vallado_tles(path: Path) -> list[_ValladoTLEEntry]:
    """Parse SGP4-VER.TLE into an ordered list (preserving duplicate satnum 20413)."""
    lines = path.read_text(encoding="ascii").splitlines()
    entries: list[_ValladoTLEEntry] = []
    it = iter(lines)
    for line1_raw in it:
        if not line1_raw.startswith("1"):
            continue
        line2_raw = next(it)
        line1 = line1_raw[:69]
        line2 = line2_raw[:69]
        tstart, tend, tstep = (float(field) for field in line2_raw[69:].split())
        satnum = Satrec.twoline2rv(line1, line2, WGS72).satnum
        entries.append(
            _ValladoTLEEntry(
                satnum=satnum,
                line1=line1,
                line2=line2,
                tstart=tstart,
                tend=tend,
                tstep=tstep,
            )
        )
    return entries


def _parse_tcppver_out(path: Path) -> list[tuple[int, list[_ValladoRefRow]]]:
    """Parse tcppver.out into an ordered list of (satnum, rows)."""
    text = path.read_text(encoding="ascii").replace("\r", "")
    entries: list[tuple[int, list[_ValladoRefRow]]] = []
    for line in text.splitlines():
        if "xx" in line:
            satnum = int(line.split()[0])
            entries.append((satnum, []))
        elif line.strip():
            fields = line.split()
            rows = entries[-1][1]
            rows.append(
                _ValladoRefRow(
                    tsince_min=float(fields[0]),
                    r_km=np.array([float(x) for x in fields[1:4]], dtype=np.float64),
                    v_kms=np.array([float(x) for x in fields[4:7]], dtype=np.float64),
                )
            )
    return entries


def _build_vallado_tsinces(tstart: float, tend: float, tstep: float) -> NDArray[np.float64]:
    """Reproduce the exact tsince (minutes) grid used by Vallado's testcpp.cpp."""
    tsinces = [0.0]
    t = tstart
    while t <= tend:
        if t == tstart == 0.0:
            t += tstep
            continue
        tsinces.append(t)
        t += tstep
    if t - tend < tstep - 1e-6:
        tsinces.append(tend)
    return np.asarray(tsinces, dtype=np.float64)


def test_tier1_vallado_33_entries_accuracy_and_error_codes() -> None:
    """Verify SGP4Propagator against all 33 Vallado SGP4-VER.TLE reference cases."""
    tle_entries = _parse_vallado_tles(VALLADO_TLE_PATH)
    ref_entries = _parse_tcppver_out(VALLADO_OUT_PATH)

    assert len(tle_entries) == 33
    assert len(ref_entries) == 33

    observed_errors: list[tuple[int, int]] = []
    total_valid = 0

    for tle, (ref_satnum, ref_rows) in zip(tle_entries, ref_entries, strict=True):
        assert tle.satnum == ref_satnum

        prop = SGP4Propagator.from_tle_pairs([(tle.line1, tle.line2)])
        tsinces = _build_vallado_tsinces(tle.tstart, tle.tend, tle.tstep)
        jd0, fr0 = prop.epoch_jd(0)
        whole, frac = np.divmod(tsinces / 1440.0, 1.0)
        grid = prop.propagate_jd(jd0 + whole, fr0 + frac)

        for k, ts in enumerate(tsinces):
            err = int(grid.errors[0, k])
            if err != 0:
                assert np.all(np.isnan(grid.r[0, k]))
                assert np.all(np.isnan(grid.v[0, k]))
                observed_errors.append((ref_satnum, err))
                break

            ref = ref_rows[k]
            assert abs(float(ts) - ref.tsince_min) <= 1e-6
            pos_err = float(np.max(np.abs(grid.r[0, k] - ref.r_km)))
            vel_err = float(np.max(np.abs(grid.v[0, k] - ref.v_kms)))
            assert pos_err <= POS_TOL_KM, (
                f"sat={ref_satnum} tsince={ts}: pos_err={pos_err:.3e} km > {POS_TOL_KM}"
            )
            assert vel_err <= VEL_TOL_KMS, (
                f"sat={ref_satnum} tsince={ts}: vel_err={vel_err:.3e} km/s > {VEL_TOL_KMS}"
            )
            total_valid += 1
        else:
            assert len(tsinces) == len(ref_rows)

    assert total_valid == 666
    assert observed_errors == [
        (22312, 1),
        (28350, 1),
        (28872, 6),
        (29141, 6),
        (33333, 4),
        (33334, 3),
        (20413, 6),
    ]


def test_vallado_vanguard_wgs72_gravity_lock() -> None:
    """Confirm SGP4Propagator locks WGS-72 and differs measurably from WGS-84."""
    tle0 = _parse_vallado_tles(VALLADO_TLE_PATH)[0]
    assert tle0.satnum == 5

    prop = SGP4Propagator.from_tle_pairs([(tle0.line1, tle0.line2)])
    jd0, fr0 = prop.epoch_jd(0)
    tsince_min = 309.67110720001529
    whole, frac = divmod(tsince_min / 1440.0, 1.0)
    grid = prop.propagate_jd(np.array([jd0 + whole]), np.array([fr0 + frac]))

    sat_wgs72 = Satrec.twoline2rv(tle0.line1, tle0.line2, WGS72)
    sat_wgs84 = Satrec.twoline2rv(tle0.line1, tle0.line2, WGS84)
    _, r72, _ = sat_wgs72.sgp4(jd0 + whole, fr0 + frac)
    _, r84, _ = sat_wgs84.sgp4(jd0 + whole, fr0 + frac)

    assert float(np.max(np.abs(grid.r[0, 0] - np.asarray(r72)))) < 1e-7
    assert float(np.linalg.norm(grid.r[0, 0] - np.asarray(r84))) > 5e-3


def test_vallado_vanguard_datetime_grid_api_accuracy() -> None:
    """Verify propagate_grid(datetime, offsets_s) matches tcppver.out to ~1 us floor."""
    tle0 = _parse_vallado_tles(VALLADO_TLE_PATH)[0]
    ref_satnum, ref_rows = _parse_tcppver_out(VALLADO_OUT_PATH)[0]
    assert tle0.satnum == ref_satnum == 5

    sat = Satrec.twoline2rv(tle0.line1, tle0.line2, WGS72)
    t0 = sat_epoch_datetime(sat)
    prop = SGP4Propagator.from_tle_pairs([(tle0.line1, tle0.line2)])

    offsets_s = np.array([row.tsince_min * 60.0 for row in ref_rows], dtype=np.float64)
    grid = prop.propagate_grid(t0, offsets_s)

    assert np.all(grid.errors == 0)
    for k, ref in enumerate(ref_rows):
        assert float(np.max(np.abs(grid.r[0, k] - ref.r_km))) <= 1.5e-5
        assert float(np.max(np.abs(grid.v[0, k] - ref.v_kms))) <= 1.5e-8
