"""Offline unit & accuracy tests for IAU-2000A/2006 CIO frames, time scales, and IERS EOP."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import erfa
import numpy as np
import pytest

from orbitguard.frames import (
    OMEGA_EARTH_RAD_S,
    EOPRecord,
    EOPTable,
    LocalOrbitalFrame,
    TimeScale,
    convert_time,
    datetime_to_jd_utc,
    frame_rotation_matrices_jd,
    frame_rotation_matrix,
    gcrf_to_frame_matrix,
    jd_utc_to_mjd,
    local_orbital_basis,
    transform_state,
)

EOP_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "iers_eop_fixture.csv"


def test_time_scale_conversions_and_leap_seconds() -> None:
    eop = EOPTable.from_csv_file(EOP_FIXTURE)
    dt = datetime(2026, 6, 15, 12, 0, 0, tzinfo=UTC)
    jd1, jd2 = datetime_to_jd_utc(dt)

    # Known exact offsets in 2026: TAI - UTC = 37 s, TT - TAI = 32.184 s, TAI - GPS = 19 s
    tai1, tai2 = convert_time(jd1, jd2, "UTC", "TAI")
    tt1, tt2 = convert_time(jd1, jd2, "UTC", "TT")
    gps1, gps2 = convert_time(jd1, jd2, "UTC", "GPS")
    tdb1, tdb2 = convert_time(jd1, jd2, "UTC", "TDB")
    ut1_1, ut1_2 = convert_time(jd1, jd2, "UTC", "UT1", eop=eop)

    assert ((tai1 - jd1) + (tai2 - jd2)) * 86400.0 == pytest.approx(37.0, abs=1e-9)
    assert ((tt1 - tai1) + (tt2 - tai2)) * 86400.0 == pytest.approx(32.184, abs=1e-9)
    assert ((tai1 - gps1) + (tai2 - gps2)) * 86400.0 == pytest.approx(19.0, abs=1e-9)
    assert abs(((tdb1 - tt1) + (tdb2 - tt2)) * 86400.0) < 0.002

    expected_dut1 = eop.lookup(jd_utc_to_mjd(jd1, jd2)).ut1_utc_s
    assert ((ut1_1 - jd1) + (ut1_2 - jd2)) * 86400.0 == pytest.approx(expected_dut1, abs=1e-9)

    # Round-trip all scales back to UTC to < 1e-8 s
    scales: tuple[TimeScale, ...] = ("UTC", "TAI", "TT", "TDB", "GPS", "UT1")
    for scale in scales:
        s1, s2 = convert_time(jd1, jd2, "UTC", scale, eop=eop)
        b1, b2 = convert_time(s1, s2, scale, "UTC", eop=eop)
        err_s = abs(((b1 - jd1) + (b2 - jd2)) * 86400.0)
        assert err_s < 1e-8, f"Round-trip {scale} error {err_s} s"

    # Historical leap second jump: 2016-12-30 -> 36 s vs 2017-01-01 -> 37 s
    pre1, pre2 = datetime_to_jd_utc(datetime(2016, 12, 30, 12, 0, tzinfo=UTC))
    post1, post2 = datetime_to_jd_utc(datetime(2017, 1, 1, 12, 0, tzinfo=UTC))
    pt1, pt2 = convert_time(pre1, pre2, "UTC", "TAI")
    qt1, qt2 = convert_time(post1, post2, "UTC", "TAI")
    assert ((pt1 - pre1) + (pt2 - pre2)) * 86400.0 == pytest.approx(36.0, abs=1e-9)
    assert ((qt1 - post1) + (qt2 - post2)) * 86400.0 == pytest.approx(37.0, abs=1e-9)


def test_eop_finals2000a_parser_and_leap_second_interpolation() -> None:
    # Synthetic fixed-width IERS finals2000A.all line with both Bulletin A and Bulletin B fields
    line_a = (
        "26 615 61206.00 I  0.153400 0.000100  0.377350 0.000100  "
        "I -0.0502400 0.0000100  0.3900 0.0100  "
        "I    0.124    0.050   -0.075    0.050"
    )
    table = EOPTable.from_finals2000a_text(line_a)
    assert len(table) == 1
    rec = table.lookup(61206.0)
    assert rec.x_p_arcsec == pytest.approx(0.1534)
    assert rec.y_p_arcsec == pytest.approx(0.37735)
    assert rec.ut1_utc_s == pytest.approx(-0.05024)
    assert rec.dx_mas == pytest.approx(0.124)
    assert rec.dy_mas == pytest.approx(-0.075)
    assert rec.lod_s == pytest.approx(0.00039)

    # Leap-second discontinuity in UT1-UTC: -0.95 s -> +0.049 s across midnight
    ls_table = EOPTable(
        [
            EOPRecord(mjd=57753.0, ut1_utc_s=-0.950),
            EOPRecord(mjd=57754.0, ut1_utc_s=+0.049),
        ]
    )
    mid = ls_table.lookup(57753.5)
    assert mid.ut1_utc_s == pytest.approx(-0.9505, abs=1e-6)


def test_gcrf_itrf_and_eme2000_teme_submeter_over_7day_leo_span() -> None:
    """REQ-16: EME2000->TEME and GCRF->ITRF residuals <= 1 m over 7-day LEO span vs ERFA ref."""
    eop = EOPTable.from_csv_file(EOP_FIXTURE)
    t0 = datetime(2026, 6, 11, 0, 0, 0, tzinfo=UTC)
    r_leo = np.array([5100.0, -3400.0, 3200.0], dtype=np.float64)  # ~6915 km LEO

    max_itrf_err_m = 0.0
    max_teme_err_m = 0.0
    for hour in range(0, 7 * 24 + 1, 6):
        dt = t0 + timedelta(hours=hour)
        jd1, jd2 = datetime_to_jd_utc(dt)
        tt1, tt2 = convert_time(jd1, jd2, "UTC", "TT")
        rec = eop.lookup(jd_utc_to_mjd(jd1, jd2))
        ut1_1, ut1_2 = erfa.utcut1(jd1, jd2, rec.ut1_utc_s)

        # Independent ERFA reference: GCRF -> ITRF via c2t06a (with zero dX/dY) vs our CIO chain
        r_ours_itrf = gcrf_to_frame_matrix("ITRF", jd1, jd2, eop=EOPTable.zero())
        r_ref_itrf = erfa.c2t06a(tt1, tt2, jd1, jd2, 0.0, 0.0)
        itrf_err_m = float(np.linalg.norm((r_ours_itrf - r_ref_itrf) @ r_leo)) * 1000.0
        max_itrf_err_m = max(max_itrf_err_m, itrf_err_m)

        # Independent ERFA equinox-based EME2000 -> TEME reference vs our CIO-based chain
        r_ours_teme = frame_rotation_matrix("EME2000", "TEME", dt, eop=eop)
        rbpn = erfa.pnm06a(tt1, tt2)
        gst06a = float(erfa.gst06a(ut1_1, ut1_2, tt1, tt2))
        gmst82 = float(erfa.gmst82(ut1_1, ut1_2))
        r_ref_gcrf_to_teme = erfa.rz(gst06a - gmst82, rbpn)
        rb_bias = np.asarray(erfa.bp00(2451545.0, 0.0)[0], dtype=np.float64)
        r_ref_eme_to_teme = r_ref_gcrf_to_teme @ rb_bias.T
        teme_err_m = float(np.linalg.norm((r_ours_teme - r_ref_eme_to_teme) @ r_leo)) * 1000.0
        max_teme_err_m = max(max_teme_err_m, teme_err_m)

    assert max_itrf_err_m < 1e-4  # sub-millimeter vs ERFA c2t06a
    assert max_teme_err_m < 0.05  # < 5 cm (difference is EOP dX/dY celestial pole offsets)


def test_itrf_velocity_coriolis_term_and_roundtrip_exactness() -> None:
    """REQ-16: Rotating-frame ITRF velocity includes omega_E x r and round-trips exactly."""
    eop = EOPTable.from_csv_file(EOP_FIXTURE)
    dt = datetime(2026, 6, 15, 12, 0, 0, tzinfo=UTC)

    # Ideal equatorial GEO satellite: r = 42164.17 km, v = omega_E * r -> nearly stationary in ITRF
    r_geo = 42164.17
    v_geo = OMEGA_EARTH_RAD_S * r_geo
    # Place it in TIRS-aligned direction via inverse transform from ITRF [r_geo, 0, 0], v=[0, 0, 0]
    r_gcrf, v_gcrf = transform_state(
        [r_geo, 0.0, 0.0], [0.0, 0.0, 0.0], "ITRF", "GCRF", dt, eop=eop
    )
    assert float(np.linalg.norm(v_gcrf)) == pytest.approx(v_geo, rel=1e-4)

    # Round-trip back to ITRF recovers zero velocity and exact position
    r_back, v_back = transform_state(r_gcrf, v_gcrf, "GCRF", "ITRF", dt, eop=eop)
    np.testing.assert_allclose(r_back, [r_geo, 0.0, 0.0], atol=1e-10)
    np.testing.assert_allclose(v_back, [0.0, 0.0, 0.0], atol=1e-13)

    # Round-trip across MOD, TOD, EME2000, TEME, ITRF
    r0 = np.array([6800.0, 1200.0, -900.0])
    v0 = np.array([-1.2, 6.8, 3.1])
    for frame in ("EME2000", "MOD", "TOD", "TEME", "ITRF"):
        rf, vf = transform_state(r0, v0, "GCRF", frame, dt, eop=eop)
        rb, vb = transform_state(rf, vf, frame, "GCRF", dt, eop=eop)
        np.testing.assert_allclose(rb, r0, atol=1e-10)
        np.testing.assert_allclose(vb, v0, atol=1e-13)


def test_batch_frame_rotation_and_local_orbital_frames() -> None:
    dt = datetime(2026, 6, 15, 12, 0, 0, tzinfo=UTC)
    jd1, jd2 = datetime_to_jd_utc(dt)
    jds = np.array([jd1 + jd2, jd1 + jd2 + 1.0], dtype=np.float64)
    mats = frame_rotation_matrices_jd("EME2000", "TEME", jds)
    assert mats.shape == (2, 3, 3)
    np.testing.assert_allclose(mats[0], frame_rotation_matrix("EME2000", "TEME", dt), atol=1e-12)

    r = np.array([7000.0, 1000.0, 500.0])
    v = np.array([-1.0, 7.2, 1.5])
    frames: tuple[LocalOrbitalFrame, ...] = ("RTN", "RSW", "RIC", "UVW", "NTW", "TNW", "VNC")
    for frame in frames:
        q = local_orbital_basis(r, v, frame)
        np.testing.assert_allclose(q @ q.T, np.eye(3), atol=1e-13)
        assert math.isclose(float(np.linalg.det(q)), 1.0, abs_tol=1e-12)
