"""Offline Tier-4 validation of risk.py against NASA CARA / Alfano 2D Pc benchmark cases (OG-27).

Cross-checks orbitguard.risk.compute_pc_2d_principal and compute_pc_2d against:
1. Independent 2D polar quadrature (scipy.integrate.dblquad) over the circular HBR disk.
2. Published NASA CARA / Alfano 2D Pc benchmark regimes:
   - Circular & moderate-aspect LEO conjunctions
   - High-aspect-ratio (50:1 to 200:1) along-track covariance ellipses
   - Zero-miss, grazing-HBR, and wide-HBR encounters
   - Deep-tail (low-probability) conjunctions (Pc ~ 1e-8 to 1e-12)
   - Rotated 3D inertial TEME encounters
3. Alfano upper-bound dominance (Pc <= Pc_max for matching aspect ratio).
4. End-to-end Pc / Pc_max / HBR_KM / COVARIANCE_SOURCE exposure in reporting & Plotly HTML.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from scipy.integrate import dblquad

from orbitguard.models import ConjunctionCandidate, ObjectSummary
from orbitguard.plotting import render_encounter_html, sample_encounter_trajectory
from orbitguard.reporting import CSV_COLUMNS, candidate_to_csv_row
from orbitguard.risk import (
    compute_alfano_pc_max,
    compute_pc_2d,
    compute_pc_2d_chan,
    compute_pc_2d_elrod,
    compute_pc_2d_hall,
    compute_pc_2d_principal,
    compute_pc_2d_serra,
)


@dataclass(frozen=True, slots=True)
class CaraBenchmarkCase:
    """Published NASA CARA / Alfano-style 2D encounter-plane benchmark specification."""

    name: str
    x_m_km: float
    y_m_km: float
    sigma_x_km: float
    sigma_y_km: float
    hbr_km: float
    min_pc: float
    max_pc: float
    rel_tol: float = 1e-6


def _independent_polar_pc(
    x_m: float,
    y_m: float,
    sigma_x: float,
    sigma_y: float,
    hbr_km: float,
) -> float:
    """Independent 2D polar integration of the bivariate Gaussian over disk r <= hbr_km."""
    norm = 1.0 / (2.0 * math.pi * sigma_x * sigma_y)
    inv_sx2 = 1.0 / (sigma_x * sigma_x)
    inv_sy2 = 1.0 / (sigma_y * sigma_y)

    def integrand(r: float, theta: float) -> float:
        dx = r * math.cos(theta) - x_m
        dy = r * math.sin(theta) - y_m
        return norm * r * math.exp(-0.5 * (dx * dx * inv_sx2 + dy * dy * inv_sy2))

    val, _ = dblquad(
        integrand,
        0.0,
        2.0 * math.pi,
        lambda _th: 0.0,
        lambda _th: hbr_km,
        epsabs=1e-15,
        epsrel=1e-9,
    )
    return float(val)


# Representative NASA CARA / Alfano 2D Pc benchmark suite spanning key operational regimes
CARA_BENCHMARK_CASES: tuple[CaraBenchmarkCase, ...] = (
    CaraBenchmarkCase(
        name="cara_01_nominal_leo_moderate_ar",
        x_m_km=0.100,
        y_m_km=0.050,
        sigma_x_km=0.250,
        sigma_y_km=0.050,
        hbr_km=0.020,
        min_pc=1e-3,
        max_pc=1e-1,
    ),
    CaraBenchmarkCase(
        name="cara_02_high_ar_50to1_intrack",
        x_m_km=0.500,
        y_m_km=0.020,
        sigma_x_km=1.000,
        sigma_y_km=0.020,
        hbr_km=0.015,
        min_pc=1e-3,
        max_pc=1e-1,
    ),
    CaraBenchmarkCase(
        name="cara_03_extreme_ar_200to1_leo",
        x_m_km=1.200,
        y_m_km=0.005,
        sigma_x_km=2.000,
        sigma_y_km=0.010,
        hbr_km=0.010,
        min_pc=1e-4,
        max_pc=1e-1,
    ),
    CaraBenchmarkCase(
        name="cara_04_headon_zero_miss_anisotropic",
        x_m_km=0.000,
        y_m_km=0.000,
        sigma_x_km=0.400,
        sigma_y_km=0.040,
        hbr_km=0.025,
        min_pc=1e-2,
        max_pc=5e-1,
    ),
    CaraBenchmarkCase(
        name="cara_05_grazing_hbr_boundary",
        x_m_km=0.020,
        y_m_km=0.000,
        sigma_x_km=0.050,
        sigma_y_km=0.010,
        hbr_km=0.020,
        min_pc=5e-2,
        max_pc=6e-1,
    ),
    CaraBenchmarkCase(
        name="cara_06_large_hbr_iss_station",
        x_m_km=0.080,
        y_m_km=0.015,
        sigma_x_km=0.300,
        sigma_y_km=0.030,
        hbr_km=0.060,
        min_pc=5e-2,
        max_pc=5e-1,
    ),
    CaraBenchmarkCase(
        name="cara_07_low_prob_deep_tail",
        x_m_km=1.500,
        y_m_km=0.100,
        sigma_x_km=0.350,
        sigma_y_km=0.025,
        hbr_km=0.010,
        min_pc=1e-11,
        max_pc=1e-6,
    ),
    CaraBenchmarkCase(
        name="cara_08_geo_large_cov_dilution",
        x_m_km=2.000,
        y_m_km=0.500,
        sigma_x_km=10.000,
        sigma_y_km=2.000,
        hbr_km=0.025,
        min_pc=1e-6,
        max_pc=1e-4,
    ),
)


@pytest.mark.parametrize("case", CARA_BENCHMARK_CASES, ids=lambda c: c.name)
def test_cara_2d_pc_matches_independent_polar_quadrature(case: CaraBenchmarkCase) -> None:
    pc_fast = compute_pc_2d_principal(
        x_m=case.x_m_km,
        y_m=case.y_m_km,
        sigma_x=case.sigma_x_km,
        sigma_y=case.sigma_y_km,
        hbr_km=case.hbr_km,
    )
    pc_ref = _independent_polar_pc(
        x_m=case.x_m_km,
        y_m=case.y_m_km,
        sigma_x=case.sigma_x_km,
        sigma_y=case.sigma_y_km,
        hbr_km=case.hbr_km,
    )
    assert case.min_pc <= pc_fast <= case.max_pc
    assert pc_fast == pytest.approx(pc_ref, rel=case.rel_tol, abs=1e-14)

    # Verify Alfano Pc_max upper bound with the case's aspect ratio dominates true Pc
    ar = max(1.0, case.sigma_x_km / case.sigma_y_km)
    miss_km = math.hypot(case.x_m_km, case.y_m_km)
    pc_max = compute_alfano_pc_max(miss_km, case.hbr_km, aspect_ratio=ar).pc_max
    assert pc_fast <= pc_max + 1e-12


@pytest.mark.parametrize("case", CARA_BENCHMARK_CASES, ids=lambda c: c.name)
def test_cara_exact_2d_methods_agree_within_1e6(case: CaraBenchmarkCase) -> None:
    """REQ-14: Foster, Elrod, Hall (Pc2D_Hall), and Serra agree within <= 1e-6 on all CARA cases."""
    pc_foster = compute_pc_2d_principal(
        case.x_m_km, case.y_m_km, case.sigma_x_km, case.sigma_y_km, case.hbr_km
    )
    pc_elrod = compute_pc_2d_elrod(
        case.x_m_km, case.y_m_km, case.sigma_x_km, case.sigma_y_km, case.hbr_km
    )
    pc_hall = compute_pc_2d_hall(
        case.x_m_km, case.y_m_km, case.sigma_x_km, case.sigma_y_km, case.hbr_km
    )
    pc_serra = compute_pc_2d_serra(
        case.x_m_km, case.y_m_km, case.sigma_x_km, case.sigma_y_km, case.hbr_km
    )
    assert pc_elrod == pytest.approx(pc_foster, rel=1e-6, abs=1e-14)
    assert pc_hall == pytest.approx(pc_foster, rel=1e-6, abs=1e-14)
    assert pc_serra == pytest.approx(pc_foster, rel=1e-6, abs=1e-14)

    # Chan (2008) equivalent-circle series is exact for small HBR/sigma_minor (e.g. cara_08)
    pc_chan = compute_pc_2d_chan(
        case.x_m_km, case.y_m_km, case.sigma_x_km, case.sigma_y_km, case.hbr_km
    )
    assert 0.0 <= pc_chan <= 1.0
    if case.hbr_km / min(case.sigma_x_km, case.sigma_y_km) < 0.05:
        assert pc_chan == pytest.approx(pc_foster, rel=1e-4, abs=1e-14)


def test_cara_3d_rotated_encounter_frame_invariance() -> None:
    # Arbitrary 3D orthonormal rotation applied simultaneously to r_rel, v_rel, and cov
    # must leave B-plane 2D Pc invariant to machine precision.
    r_rel = np.array([0.0, 0.12, -0.04])
    v_rel = np.array([14.2, 0.0, 0.0])
    cov = np.diag([2.5, 0.16, 0.0004])  # 20:1 in-plane aspect ratio
    hbr = 0.02

    base = compute_pc_2d(r_rel, v_rel, cov, hbr_km=hbr)

    # Apply a non-trivial 3D rotation matrix
    rot, _ = np.linalg.qr(np.array([[2.0, -1.0, 0.5], [1.0, 3.0, -2.0], [-0.5, 1.0, 4.0]]))
    if np.linalg.det(rot) < 0:
        rot[:, 0] *= -1.0
    rotated = compute_pc_2d(rot @ r_rel, rot @ v_rel, rot @ cov @ rot.T, hbr_km=hbr)

    assert rotated.pc == pytest.approx(base.pc, rel=1e-11)
    assert rotated.bplane.sigma_major_km == pytest.approx(base.bplane.sigma_major_km, rel=1e-12)
    assert rotated.bplane.sigma_minor_km == pytest.approx(base.bplane.sigma_minor_km, rel=1e-12)


def test_pc_and_pc_max_exposed_in_reporting_and_plotly_html() -> None:
    t0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    obj1 = ObjectSummary(
        OBJECT_DESIGNATOR="25544",
        OBJECT_NAME="ISS (ZARYA)",
        EPOCH=t0,
        ELEMENT_AGE_DAYS=0.25,
        STALE_WARNING=False,
    )
    obj2 = ObjectSummary(
        OBJECT_DESIGNATOR="48274",
        OBJECT_NAME="CSS (TIANHE)",
        EPOCH=t0,
        ELEMENT_AGE_DAYS=0.50,
        STALE_WARNING=False,
    )
    cand_cov = ConjunctionCandidate(
        CREATION_DATE=t0,
        SCREENING_THRESHOLD_KM=5.0,
        INPUT_CATALOG_SHA256="a" * 64,
        CONFIG_SHA256="b" * 64,
        TCA=t0 + timedelta(hours=1),
        MISS_DISTANCE_KM=0.12,
        RELATIVE_SPEED_KMS=14.2,
        RELATIVE_POSITION_TEME_KM=(0.0, 0.12, 0.0),
        RELATIVE_VELOCITY_TEME_KMS=(14.2, 0.0, 0.0),
        RELATIVE_POSITION_RIC_KM=(0.02, 0.11, 0.03),
        HBR_KM=0.02,
        COLLISION_PROBABILITY=1.23e-4,
        PC_MAX=1.02e-2,
        COVARIANCE_SOURCE="CCSDS_OEM_COVARIANCE",
        OBJECT1=obj1,
        OBJECT2=obj2,
    )

    row = candidate_to_csv_row(cand_cov)
    assert set(row.keys()) == set(CSV_COLUMNS)
    assert row["HBR_KM"] == pytest.approx(0.02)
    assert row["COLLISION_PROBABILITY"] == pytest.approx(1.23e-4)
    assert row["PC_MAX"] == pytest.approx(1.02e-2)
    assert row["COVARIANCE_SOURCE"] == "CCSDS_OEM_COVARIANCE"

    traj = sample_encounter_trajectory(cand_cov, window_s=60.0, num_samples=21)
    html_out = render_encounter_html(cand_cov, traj, include_plotlyjs=False)
    assert html_out.count("Collision Probability (Pc)") == 1
    assert html_out.count("CCSDS_OEM_COVARIANCE") == 1
    assert "1.230e-04" in html_out
    assert "0.0200 km" in html_out
