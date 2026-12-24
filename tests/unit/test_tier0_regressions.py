"""Offline regression tests for Tier-0 audit fixes (REQ-01 through REQ-08)."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from orbitguard.cli import _parse_watchlist_ids
from orbitguard.ephemeris import load_ephemeris_path, parse_ocm_text, parse_oem_text
from orbitguard.models import OMMRecord, ScreeningConfig
from orbitguard.propagator import EphemerisPropagator, _eme2000_to_teme_matrix
from orbitguard.risk import compute_alfano_pc_max, compute_pc_2d_principal
from orbitguard.screening import build_conjunction_candidates, screen_catalog

T0 = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)


def test_req01_unbounded_alfano_pc_max_dominates_extreme_aspect_ratio() -> None:
    """REQ-01: Default unbounded Pc_max must upper-bound 200:1 AR encounters (cara_03)."""
    x_m, y_m, sig_x, sig_y, hbr = 1.2, 0.005, 2.0, 0.01, 0.01
    true_pc = compute_pc_2d_principal(x_m, y_m, sig_x, sig_y, hbr)
    miss_km = math.hypot(x_m, y_m)

    unbounded = compute_alfano_pc_max(miss_km, hbr)
    assert unbounded.aspect_ratio is None
    assert unbounded.pc_max > true_pc
    # Thin-HBR asymptotic check: sqrt(2 / (pi * e)) * (R / d)
    asymptotic = math.sqrt(2.0 / (math.pi * math.e)) * (hbr / miss_km)
    assert unbounded.pc_max == pytest.approx(asymptotic, rel=1e-3)


def test_req02_req03_eme2000_to_teme_eqe_sign_and_per_epoch_rotation() -> None:
    """REQ-02 & REQ-03: Passive +EqE sign and per-epoch rotation across multi-day spans."""
    # Check matrix orthogonality and per-epoch precession evolution across 7 days
    jd0 = 2461385.0  # 2026-12-10T12:00:00Z
    jd7 = jd0 + 7.0
    r0 = _eme2000_to_teme_matrix(jd0)
    r7 = _eme2000_to_teme_matrix(jd7)
    np.testing.assert_allclose(r0 @ r0.T, np.eye(3), atol=1e-13)
    np.testing.assert_allclose(r7 @ r7.T, np.eye(3), atol=1e-13)

    # Build a 7-day static-vector EME2000 OEM to verify rotation changes per epoch (not frozen)
    lines = [
        "CCSDS_OEM_VERS = 2.0",
        "META_START",
        "OBJECT_NAME = ROT-TEST",
        "OBJECT_ID = 2026-099A",
        "CENTER_NAME = EARTH",
        "REF_FRAME = EME2000",
        "TIME_SYSTEM = UTC",
        f"START_TIME = {T0.strftime('%Y-%m-%dT%H:%M:%S.000')}",
        f"STOP_TIME = {(T0 + timedelta(days=7)).strftime('%Y-%m-%dT%H:%M:%S.000')}",
        "INTERPOLATION = LAGRANGE",
        "INTERPOLATION_DEGREE = 3",
        "META_STOP",
    ]
    for day in range(8):
        ts = (T0 + timedelta(days=day)).strftime("%Y-%m-%dT%H:%M:%S.000")
        lines.append(f"{ts} 6800.0 0.0 0.0 0.0 7.6 0.0")
    prop = EphemerisPropagator(parse_oem_text("\n".join(lines)), target_frame="TEME")
    grid = prop.propagate_grid(T0, np.array([0.0, 7.0 * 86400.0], dtype=np.float64))
    drift_km = float(np.linalg.norm(grid.r[0, 1] - grid.r[0, 0]))
    # 7 days of precession + nutation shifts a 6800 km vector by ~35-50 m (~0.035-0.05 km)
    assert 0.02 < drift_km < 0.15


def test_req04_oem_ocm_covariances_wired_into_candidates() -> None:
    """REQ-04: Parsed OEM/OCM covariances must populate COLLISION_PROBABILITY."""
    eph_dir = Path(__file__).resolve().parents[1] / "fixtures" / "operator_ephemerides"
    loaded = load_ephemeris_path(eph_dir)
    prop = EphemerisPropagator(loaded.segments, target_frame="TEME")
    records = [seg.to_proxy_omm(str(99000 + i)) for i, seg in enumerate(loaded.segments)]

    start = loaded.segments[1].effective_start_time
    stop = loaded.segments[1].effective_stop_time
    cfg = ScreeningConfig(t_start=start, t_end=stop, coarse_step_s=30.0, threshold_km=5.0)
    res = screen_catalog(prop, cfg, records=records)
    assert len(res.encounters) >= 1

    cands = build_conjunction_candidates(
        res.encounters,
        records,
        cfg,
        catalog_sha256=loaded.raw_sha256,
        propagator=prop,
    )
    assert len(cands) >= 1
    cand = cands[0]
    assert cand.COLLISION_PROBABILITY is not None
    assert 0.0 <= cand.COLLISION_PROBABILITY <= 1.0
    assert cand.PC_MAX is not None
    assert cand.COLLISION_PROBABILITY <= cand.PC_MAX + 1e-12
    assert cand.COVARIANCE_SOURCE == "CCSDS_EPHEMERIS_COMBINED"

    # Also verify a close-approach OEM pair with realistic ~200 m sigma gives strictly positive Pc
    def _oem_with_cov(name: str, y_offset_km: float, vy_kms: float) -> str:
        t1 = T0 + timedelta(seconds=60)
        t2 = T0 + timedelta(seconds=120)
        t3 = T0 + timedelta(seconds=180)
        rows = []
        for idx, dt_s in enumerate((-60.0, 0.0, 60.0)):
            ts = [t1, t2, t3][idx].strftime("%Y-%m-%dT%H:%M:%S.000")
            rows.append(
                f"{ts} {6800.0 + y_offset_km:.6f} {vy_kms * dt_s:.6f} 0.0 0.0 {vy_kms:.6f} 0.0"
            )
        return (
            "CCSDS_OEM_VERS = 2.0\nMETA_START\n"
            f"OBJECT_NAME = {name}\nOBJECT_ID = 2026-088A\nCENTER_NAME = EARTH\n"
            "REF_FRAME = TEME\nTIME_SYSTEM = UTC\n"
            f"START_TIME = {t1.strftime('%Y-%m-%dT%H:%M:%S.000')}\n"
            f"STOP_TIME = {t3.strftime('%Y-%m-%dT%H:%M:%S.000')}\n"
            "INTERPOLATION = HERMITE\nINTERPOLATION_DEGREE = 3\nMETA_STOP\n"
            + "\n".join(rows)
            + "\nCOVARIANCE_START\n"
            f"EPOCH = {t2.strftime('%Y-%m-%dT%H:%M:%S.000')}\n"
            "COV_REF_FRAME = RTN\n"
            "0.04\n0.0 0.09\n0.0 0.0 0.04\n"
            "0.0 0.0 0.0 1e-6\n0.0 0.0 0.0 0.0 1e-6\n0.0 0.0 0.0 0.0 0.0 1e-6\n"
            "COVARIANCE_STOP\n"
        )

    seg_a = parse_oem_text(_oem_with_cov("CLOSE-A", 0.0, 7.6))[0]
    seg_b = parse_oem_text(_oem_with_cov("CLOSE-B", 0.12, -7.6))[0]
    prop2 = EphemerisPropagator([seg_a, seg_b], target_frame="TEME")
    recs2 = [seg_a.to_proxy_omm("99101"), seg_b.to_proxy_omm("99102")]
    cfg2 = ScreeningConfig(
        t_start=T0 + timedelta(seconds=60),
        t_end=T0 + timedelta(seconds=180),
        coarse_step_s=10.0,
        threshold_km=5.0,
    )
    res2 = screen_catalog(prop2, cfg2, records=recs2)
    cands2 = build_conjunction_candidates(
        res2.encounters, recs2, cfg2, catalog_sha256="c" * 64, propagator=prop2
    )
    assert len(cands2) == 1
    assert cands2[0].COLLISION_PROBABILITY is not None
    assert cands2[0].COLLISION_PROBABILITY > 1e-4
    assert cands2[0].PC_MAX is not None
    assert cands2[0].COLLISION_PROBABILITY <= cands2[0].PC_MAX + 1e-12
    assert cands2[0].COVARIANCE_SOURCE == "CCSDS_EPHEMERIS_COMBINED"


def test_req05_high_degree_hermite_and_lagrange_stability() -> None:
    """REQ-05: Degree-15 Hermite & Lagrange interpolation remain stable without Vandermonde."""
    r_orb = 6778.0
    omega = math.sqrt(398600.8 / r_orb**3)
    for interp in ("HERMITE", "LAGRANGE"):
        lines = [
            "CCSDS_OEM_VERS = 2.0",
            "META_START",
            f"OBJECT_NAME = DEG15-{interp}",
            "OBJECT_ID = 2026-098A",
            "CENTER_NAME = EARTH",
            "REF_FRAME = TEME",
            "TIME_SYSTEM = UTC",
            f"START_TIME = {T0.strftime('%Y-%m-%dT%H:%M:%S.000')}",
            f"STOP_TIME = {(T0 + timedelta(seconds=1800)).strftime('%Y-%m-%dT%H:%M:%S.000')}",
            f"INTERPOLATION = {interp}",
            "INTERPOLATION_DEGREE = 15",
            "META_STOP",
        ]
        for k in range(31):
            t_s = k * 60.0
            ts = (T0 + timedelta(seconds=t_s)).strftime("%Y-%m-%dT%H:%M:%S.000")
            th = omega * t_s
            x, y = r_orb * math.cos(th), r_orb * math.sin(th)
            vx, vy = -r_orb * omega * math.sin(th), r_orb * omega * math.cos(th)
            lines.append(f"{ts} {x:.9f} {y:.9f} 0.0 {vx:.9f} {vy:.9f} 0.0")
        prop = EphemerisPropagator(parse_oem_text("\n".join(lines)), target_frame="TEME")
        pair = prop.propagate_pair(0, 0, T0, 923.5)
        th = omega * 923.5
        r_true = np.array([r_orb * math.cos(th), r_orb * math.sin(th), 0.0])
        assert float(np.linalg.norm(pair.r_a - r_true)) < 1e-6


def test_req06_ocm_cov_blocks_attach_to_matching_segments() -> None:
    """REQ-06: Multi-segment OCM binds COV blocks via COV_BASIS_ID / epoch containment."""
    ocm = """CCSDS_OCM_VERS = 3.0
META_START
OBJECT_NAME = MULTI-SEG-SAT
OBJECT_DESIGNATOR = 55555
TIME_SYSTEM = UTC
EPOCH_TZERO = 2026-12-10T12:00:00.000
META_STOP

TRAJ_START
TRAJ_ID = SEG_A
TRAJ_REF_FRAME = TEME
TRAJ_TYPE = CARTPV
0.0   6800.0 0.0 0.0 0.0 7.6 0.0
60.0  6795.0 456.0 0.0 -0.5 7.58 0.0
TRAJ_STOP

TRAJ_START
TRAJ_ID = SEG_B
TRAJ_REF_FRAME = TEME
TRAJ_TYPE = CARTPV
600.0 6400.0 2300.0 0.0 -2.5 7.1 0.0
660.0 6250.0 2720.0 0.0 -2.9 6.9 0.0
TRAJ_STOP

COV_START
COV_BASIS_ID = SEG_B
COV_REF_FRAME = RTN
630.0 0.04 0 0.16 0 0 0.09 0 0 0 1e-6 0 0 0 0 1e-6 0 0 0 0 0 1e-6
COV_STOP
"""
    segs = parse_ocm_text(ocm)
    assert len(segs) == 2
    assert len(segs[0].COVARIANCES) == 0
    assert len(segs[1].COVARIANCES) == 1
    assert segs[1].COVARIANCES[0].COV_REF_FRAME == "RTN"


def test_req07_omm_record_rejects_non_sgp4_mean_element_theory() -> None:
    """REQ-07: OMMRecord must reject DSST / SGP4-XP mean element theories."""
    base: dict[str, object] = {
        "OBJECT_NAME": "ISS (ZARYA)",
        "NORAD_CAT_ID": "25544",
        "EPOCH": T0,
        "MEAN_MOTION": 15.5,
        "ECCENTRICITY": 0.0005,
        "INCLINATION": 51.64,
        "RA_OF_ASC_NODE": 100.0,
        "ARG_OF_PERICENTER": 20.0,
        "MEAN_ANOMALY": 10.0,
    }
    rec_default = OMMRecord.model_validate(base)
    assert rec_default.MEAN_ELEMENT_THEORY is None

    rec_sgp4 = OMMRecord.model_validate({**base, "MEAN_ELEMENT_THEORY": "sgp4"})
    assert rec_sgp4.MEAN_ELEMENT_THEORY == "SGP4"

    with pytest.raises(ValidationError, match="MEAN_ELEMENT_THEORY"):
        OMMRecord.model_validate({**base, "MEAN_ELEMENT_THEORY": "DSST"})

    with pytest.raises(ValidationError, match="MEAN_ELEMENT_THEORY"):
        OMMRecord.model_validate({**base, "MEAN_ELEMENT_THEORY": "SGP4-XP"})


def test_req08_watchlist_strict_validation_fails_loudly(tmp_path: Path) -> None:
    """REQ-08: Watchlist parser must reject unknown YAML keys and malformed tokens."""
    good_json = tmp_path / "fleet.json"
    good_json.write_text('{"norad_ids": [25544, "48274"]}', encoding="utf-8")
    assert _parse_watchlist_ids(None, good_json) == {"25544", "48274"}

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("name: my-sat\nhbr_m: 20\nnorad_ids:\n  - 25544\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported YAML key"):
        _parse_watchlist_ids(None, bad_yaml)

    bad_txt = tmp_path / "bad.txt"
    bad_txt.write_text("25544\nnot-a-number\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid NORAD ID"):
        _parse_watchlist_ids(None, bad_txt)
