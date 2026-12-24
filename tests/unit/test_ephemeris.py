"""Offline tests for CCSDS OEM/OCM parsing, EphemerisPropagator, and mixed screening (OG-24)."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from tests.analytical import CircularOrbit

from orbitguard.ephemeris import (
    EphemerisParseError,
    load_ephemeris_file,
    parse_ephemeris_text,
    parse_ocm_text,
    parse_oem_text,
)
from orbitguard.models import OMMRecord, ScreeningConfig
from orbitguard.propagator import (
    EPHEMERIS_OUT_OF_RANGE_ERROR,
    CompositePropagator,
    EphemerisPropagator,
    Propagator,
    SGP4Propagator,
)
from orbitguard.screening import screen_catalog

T0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)


def _format_oem_from_orbit(
    orbit: CircularOrbit,
    *,
    t0: datetime = T0,
    duration_s: float = 3600.0,
    step_s: float = 60.0,
    ref_frame: str = "TEME",
    interpolation: str = "HERMITE",
    degree: int = 7,
    include_covariance: bool = False,
    useable_margin_s: float = 0.0,
) -> str:
    offsets = np.arange(0.0, duration_s + 0.5 * step_s, step_s, dtype=np.float64)
    r_arr, v_arr = orbit.states_at(offsets)
    t_start = t0.strftime("%Y-%m-%dT%H:%M:%S.%f")
    t_stop = (t0 + timedelta(seconds=float(offsets[-1]))).strftime("%Y-%m-%dT%H:%M:%S.%f")

    lines = [
        "CCSDS_OEM_VERS = 2.0",
        f"CREATION_DATE  = {t_start}",
        "ORIGINATOR     = ORBITGUARD-TEST",
        "",
        "META_START",
        "OBJECT_NAME          = ANALYTICAL-SAT",
        "OBJECT_ID            = 2026-001A",
        "CENTER_NAME          = EARTH",
        f"REF_FRAME            = {ref_frame}",
        "TIME_SYSTEM          = UTC",
        f"START_TIME           = {t_start}",
    ]
    if useable_margin_s > 0.0:
        u_start = (t0 + timedelta(seconds=useable_margin_s)).strftime("%Y-%m-%dT%H:%M:%S.%f")
        u_stop = (t0 + timedelta(seconds=float(offsets[-1]) - useable_margin_s)).strftime(
            "%Y-%m-%dT%H:%M:%S.%f"
        )
        lines.append(f"USEABLE_START_TIME   = {u_start}")
        lines.append(f"USEABLE_STOP_TIME    = {u_stop}")
    lines.extend(
        [
            f"STOP_TIME            = {t_stop}",
            f"INTERPOLATION        = {interpolation}",
            f"INTERPOLATION_DEGREE = {degree}",
            "META_STOP",
            "",
        ]
    )
    for k, off in enumerate(offsets):
        ep = (t0 + timedelta(seconds=float(off))).strftime("%Y-%m-%dT%H:%M:%S.%f")
        rx, ry, rz = r_arr[k]
        vx, vy, vz = v_arr[k]
        lines.append(f"{ep} {rx:.12f} {ry:.12f} {rz:.12f} {vx:.12f} {vy:.12f} {vz:.12f}")

    if include_covariance:
        lines.extend(
            [
                "",
                "COVARIANCE_START",
                f"EPOCH = {t_start}",
                "COV_REF_FRAME = RTN",
                "1.0e-2",
                "1.0e-3 2.0e-2",
                "0.0 0.0 3.0e-2",
                "0.0 0.0 0.0 1.0e-6",
                "0.0 0.0 0.0 0.0 2.0e-6",
                "0.0 0.0 0.0 0.0 0.0 3.0e-6",
                "COVARIANCE_STOP",
            ]
        )
    return "\n".join(lines) + "\n"


def test_parse_oem_with_covariance_and_frame_normalization(tmp_path: Path) -> None:
    orbit = CircularOrbit(
        radius_km=6778.0,
        inclination_rad=math.radians(51.6),
        raan_rad=math.radians(30.0),
        u0_rad=0.0,
    )
    oem_text = _format_oem_from_orbit(
        orbit,
        duration_s=600.0,
        step_s=60.0,
        ref_frame="J2000",
        include_covariance=True,
        useable_margin_s=60.0,
    )
    oem_path = tmp_path / "sample.oem"
    oem_path.write_text(oem_text, encoding="utf-8")

    segments = load_ephemeris_file(oem_path)
    assert len(segments) == 1
    seg = segments[0]
    assert seg.FORMAT == "OEM"
    assert seg.OBJECT_NAME == "ANALYTICAL-SAT"
    assert seg.REF_FRAME == "EME2000"  # J2000 normalized to EME2000
    assert len(seg.STATES) == 11
    assert seg.effective_start_time == T0 + timedelta(seconds=60.0)
    assert seg.effective_stop_time == T0 + timedelta(seconds=540.0)

    assert len(seg.COVARIANCES) == 1
    cov = seg.COVARIANCES[0]
    assert cov.COV_REF_FRAME == "RTN"
    assert cov.MATRIX_6X6[0][0] == pytest.approx(1e-2)
    assert cov.MATRIX_6X6[1][0] == pytest.approx(1e-3)
    assert cov.MATRIX_6X6[0][1] == pytest.approx(1e-3)
    assert cov.MATRIX_6X6[5][5] == pytest.approx(3e-6)


def test_parse_ocm_with_meter_units_and_relative_epochs() -> None:
    ocm_text = """
CCSDS_OCM_VERS = 3.0
CREATION_DATE  = 2026-12-10T12:00:00Z
ORIGINATOR     = ORBITGUARD-TEST

META_START
OBJECT_NAME              = STARLINK-TEST
INTERNATIONAL_DESIGNATOR = 2026-042A
TIME_SYSTEM              = UTC
EPOCH_TZERO              = 2026-12-10T12:00:00.000000
META_STOP

TRAJ_START
CENTER_NAME          = EARTH
TRAJ_REF_FRAME       = TEME
TRAJ_TYPE            = CARTPV
TRAJ_UNITS           = [m, m, m, m/s, m/s, m/s]
INTERPOLATION        = HERMITE
INTERPOLATION_DEGREE = 5
0.0    6778000.0  0.0       0.0  0.0       7668.6  0.0
60.0   6762200.0  459800.0  0.0  -520.2    7650.7  0.0
120.0  6714900.0  917500.0  0.0  -1038.0   7597.2  0.0
TRAJ_STOP

COV_START
COV_REF_FRAME = RTN
COV_TYPE      = CARTPV
COV_UNITS     = [m, m, m, m/s, m/s, m/s]
0.0 100.0 0.0 200.0 0.0 0.0 300.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 2.0 0.0 0.0 0.0 0.0 0.0 3.0
COV_STOP
"""
    segments = parse_ephemeris_text(ocm_text)
    assert len(segments) == 1
    seg = segments[0]
    assert seg.FORMAT == "OCM"
    assert seg.OBJECT_NAME == "STARLINK-TEST"
    assert seg.OBJECT_ID == "2026-042A"
    assert len(seg.STATES) == 3
    # Meter -> km normalization
    assert pytest.approx((6778.0, 0.0, 0.0)) == seg.STATES[0].POSITION_KM
    assert pytest.approx((0.0, 7.6686, 0.0)) == seg.STATES[0].VELOCITY_KMS
    assert T0 + timedelta(seconds=60.0) == seg.STATES[1].EPOCH
    # m^2 -> km^2 (1e-6) covariance normalization
    assert len(seg.COVARIANCES) == 1
    assert seg.COVARIANCES[0].MATRIX_6X6[0][0] == pytest.approx(100.0 * 1e-6)
    assert seg.COVARIANCES[0].MATRIX_6X6[5][5] == pytest.approx(3.0 * 1e-6)


def test_parser_rejects_invalid_headers_timesystems_and_nonmonotonic_epochs() -> None:
    with pytest.raises(EphemerisParseError, match="Unrecognized ephemeris header"):
        parse_ephemeris_text("NOT_A_CCSDS_FILE = 1.0\n")

    bad_ts = """
CCSDS_OEM_VERS = 2.0
META_START
OBJECT_NAME = BAD-TS
REF_FRAME = TEME
TIME_SYSTEM = TAI
START_TIME = 2026-12-10T12:00:00
STOP_TIME = 2026-12-10T12:01:00
META_STOP
2026-12-10T12:00:00 6778.0 0.0 0.0 0.0 7.6 0.0
2026-12-10T12:01:00 6762.0 459.0 0.0 -0.5 7.6 0.0
"""
    with pytest.raises(EphemerisParseError, match="UTC"):
        parse_oem_text(bad_ts)

    non_mono = """
CCSDS_OCM_VERS = 3.0
META_START
OBJECT_NAME = NON-MONO
TIME_SYSTEM = UTC
EPOCH_TZERO = 2026-12-10T12:00:00
META_STOP
TRAJ_START
TRAJ_REF_FRAME = TEME
60.0 6778.0 0.0 0.0 0.0 7.6 0.0
30.0 6762.0 459.0 0.0 -0.5 7.6 0.0
TRAJ_STOP
"""
    with pytest.raises(EphemerisParseError, match="strictly increasing"):
        parse_ocm_text(non_mono)


@pytest.mark.parametrize("interpolation", ["HERMITE", "LAGRANGE"])
def test_ephemeris_propagator_analytical_accuracy_under_1e5_km(interpolation: str) -> None:
    orbit = CircularOrbit(
        radius_km=6778.0,
        inclination_rad=math.radians(51.64),
        raan_rad=math.radians(120.0),
        u0_rad=math.radians(15.0),
    )
    oem_text = _format_oem_from_orbit(
        orbit,
        duration_s=3600.0,
        step_s=60.0,
        ref_frame="TEME",
        interpolation=interpolation,
        degree=7,
    )
    segments = parse_oem_text(oem_text)
    prop = EphemerisPropagator(segments)
    assert isinstance(prop, Propagator)
    assert prop.num_objects == 1

    # Query densely at off-grid points (every 7 s, prime relative to 60 s table step)
    query_offsets = np.arange(0.0, 3600.0, 7.0, dtype=np.float64)
    grid = prop.propagate_grid(T0, query_offsets)
    assert np.all(grid.errors == 0)

    r_true, v_true = orbit.states_at(query_offsets)
    pos_err_km = np.linalg.norm(grid.r[0] - r_true, axis=1)
    vel_err_kms = np.linalg.norm(grid.v[0] - v_true, axis=1)

    assert float(np.max(pos_err_km)) <= 1e-5
    assert float(np.max(vel_err_kms)) <= 1e-6

    # Verify propagate_pair matches propagate_grid to machine precision
    pair = prop.propagate_pair(0, 0, T0, 1234.5)
    assert pair.err_a == 0
    r_exact, v_exact = orbit.state_at(1234.5)
    assert float(np.linalg.norm(pair.r_a - r_exact)) <= 1e-5
    assert float(np.linalg.norm(pair.v_a - v_exact)) <= 1e-6


def test_ephemeris_propagator_out_of_range_masking_and_eme2000_rotation() -> None:
    orbit = CircularOrbit(
        radius_km=6850.0,
        inclination_rad=math.radians(97.4),
        raan_rad=math.radians(45.0),
        u0_rad=0.0,
    )
    oem_text = _format_oem_from_orbit(
        orbit,
        duration_s=600.0,
        step_s=60.0,
        ref_frame="EME2000",
        useable_margin_s=60.0,
    )
    segments = parse_oem_text(oem_text)
    prop_teme = EphemerisPropagator(segments, target_frame="TEME")
    prop_native = EphemerisPropagator(segments, target_frame="NATIVE")

    # Query before useable start (30s), inside (300s), and after useable stop (570s)
    offsets = np.array([30.0, 300.0, 570.0], dtype=np.float64)
    grid_teme = prop_teme.propagate_grid(T0, offsets)
    grid_native = prop_native.propagate_grid(T0, offsets)

    assert grid_teme.errors[0, 0] == EPHEMERIS_OUT_OF_RANGE_ERROR
    assert grid_teme.errors[0, 1] == 0
    assert grid_teme.errors[0, 2] == EPHEMERIS_OUT_OF_RANGE_ERROR
    assert np.all(np.isnan(grid_teme.r[0, 0]))
    assert np.all(np.isnan(grid_teme.r[0, 2]))

    # Out-of-range scalar pair call
    pair_oor = prop_teme.propagate_pair(0, 0, T0, -10.0)
    assert pair_oor.err_a == EPHEMERIS_OUT_OF_RANGE_ERROR
    assert np.all(np.isnan(pair_oor.r_a))

    # EME2000 -> TEME rotation preserves vector norms while rotating coordinates
    assert float(np.linalg.norm(grid_teme.r[0, 1])) == pytest.approx(
        float(np.linalg.norm(grid_native.r[0, 1])), rel=1e-12
    )
    assert float(np.linalg.norm(grid_teme.v[0, 1])) == pytest.approx(
        float(np.linalg.norm(grid_native.v[0, 1])), rel=1e-12
    )
    # Precession from J2000 to 2026 (~26 years) shifts LEO vector by tens of km
    shift_km = float(np.linalg.norm(grid_teme.r[0, 1] - grid_native.r[0, 1]))
    assert 10.0 < shift_km < 200.0


def test_mixed_oem_primary_and_sgp4_background_screening() -> None:
    # Build 3 OMM records: primary LEO, crossing LEO secondary (distinct TCA), and distant GEO
    primary_omm = OMMRecord(
        OBJECT_NAME="PRIMARY-OEM",
        OBJECT_ID="2026-001A",
        NORAD_CAT_ID="25544",
        EPOCH=T0,
        MEAN_MOTION=15.5,
        ECCENTRICITY=0.0005,
        INCLINATION=51.64,
        RA_OF_ASC_NODE=120.0,
        ARG_OF_PERICENTER=0.0,
        MEAN_ANOMALY=340.0,
    )
    secondary_omm = OMMRecord(
        OBJECT_NAME="SECONDARY-SGP4",
        OBJECT_ID="2026-002A",
        NORAD_CAT_ID="48274",
        EPOCH=T0,
        MEAN_MOTION=15.5,
        ECCENTRICITY=0.0005,
        INCLINATION=75.0,
        RA_OF_ASC_NODE=120.0,
        ARG_OF_PERICENTER=0.0,
        MEAN_ANOMALY=340.005,  # crosses ascending node ~0.08 s apart at ~3 km/s
    )
    geo_omm = OMMRecord(
        OBJECT_NAME="DISTANT-GEO",
        OBJECT_ID="2026-003A",
        NORAD_CAT_ID="99901",
        EPOCH=T0,
        MEAN_MOTION=1.0027,
        ECCENTRICITY=0.0001,
        INCLINATION=0.1,
        RA_OF_ASC_NODE=0.0,
        ARG_OF_PERICENTER=0.0,
        MEAN_ANOMALY=0.0,
    )

    # Generate a CCSDS OEM table from SGP4 for primary_omm over 1 hour (60 s step)
    sgp4_primary = SGP4Propagator.from_omm_records([primary_omm])
    table_offsets = np.arange(0.0, 3601.0, 60.0, dtype=np.float64)
    primary_grid = sgp4_primary.propagate_grid(T0, table_offsets)

    oem_lines = [
        "CCSDS_OEM_VERS = 2.0",
        "META_START",
        "OBJECT_NAME = PRIMARY-OEM",
        "OBJECT_ID = 2026-001A",
        "CENTER_NAME = EARTH",
        "REF_FRAME = TEME",
        "TIME_SYSTEM = UTC",
        f"START_TIME = {T0.strftime('%Y-%m-%dT%H:%M:%S.%f')}",
        f"STOP_TIME = {(T0 + timedelta(hours=1)).strftime('%Y-%m-%dT%H:%M:%S.%f')}",
        "INTERPOLATION = HERMITE",
        "INTERPOLATION_DEGREE = 7",
        "META_STOP",
    ]
    for k, off in enumerate(table_offsets):
        ep = (T0 + timedelta(seconds=float(off))).strftime("%Y-%m-%dT%H:%M:%S.%f")
        rx, ry, rz = primary_grid.r[0, k]
        vx, vy, vz = primary_grid.v[0, k]
        oem_lines.append(f"{ep} {rx:.12f} {ry:.12f} {rz:.12f} {vx:.12f} {vy:.12f} {vz:.12f}")

    oem_seg = parse_oem_text("\n".join(oem_lines))[0]
    oem_prop = EphemerisPropagator([oem_seg], target_frame="TEME")
    bg_prop = SGP4Propagator.from_omm_records([secondary_omm, geo_omm])
    mixed_prop = CompositePropagator([oem_prop, bg_prop])
    assert isinstance(mixed_prop, Propagator)
    assert mixed_prop.num_objects == 3

    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(hours=1),
        coarse_step_s=30.0,
        threshold_km=5.0,
    )
    # Pure SGP4 reference run
    ref_prop = SGP4Propagator.from_omm_records([primary_omm, secondary_omm, geo_omm])
    ref_res = screen_catalog(ref_prop, cfg, records=[primary_omm, secondary_omm, geo_omm])

    # Mixed OEM + SGP4 run using proxy OMM for Stage 0 Hoots shell bounds
    proxy_primary = oem_seg.to_proxy_omm("25544")
    mixed_res = screen_catalog(mixed_prop, cfg, records=[proxy_primary, secondary_omm, geo_omm])

    # Stage 0 Hoots must prune the 2 GEO pairs, leaving only (0, 1)
    assert mixed_res.stats.hoots_pairs_pruned == 2
    assert mixed_res.stats.hoots_pairs_surviving == 1
    assert len(mixed_res.encounters) == len(ref_res.encounters)
    assert len(mixed_res.encounters) >= 1

    enc_ref = ref_res.encounters[0]
    enc_mix = mixed_res.encounters[0]
    assert abs((enc_mix.tca_utc - enc_ref.tca_utc).total_seconds()) <= 1e-2
    assert abs(enc_mix.miss_distance_km - enc_ref.miss_distance_km) <= 1e-4
    assert abs(enc_mix.relative_speed_kms - enc_ref.relative_speed_kms) <= 1e-5
