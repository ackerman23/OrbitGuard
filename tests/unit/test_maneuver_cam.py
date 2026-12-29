"""Unit tests for impulsive CAM optimizer, YA STM, Gates dispersion, and rescreening (#90)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from orbitguard.ccsds import CDMMessage, CDMObject, write_cdm_kvn
from orbitguard.cli import app
from orbitguard.maneuver import (
    MU_EARTH_KM3_S2,
    BurnCommand,
    BurnPerturbedPropagator,
    CamConstraints,
    DifferentialDragConfig,
    GatesModel,
    GroundPassWindow,
    LowThrustConfig,
    _mean_to_true_anomaly,
    _true_to_mean_anomaly,
    compute_cam_pareto,
    evaluate_impulsive_burn,
    evaluate_should_i_burn,
    gates_execution_covariance_kms2,
    optimize_cam,
    optimize_differential_drag_cam,
    optimize_low_thrust_cam,
    rescreen_post_burn_catalog,
    state_to_kepler_planar,
    yamanaka_ankersen_stm,
)
from orbitguard.propagator import GridState, PairState
from orbitguard.risk import compute_pc_2d, compute_pc_3d_hall, compute_pc_monte_carlo


def test_yamanaka_ankersen_circular_limit_and_eccentric_semigroup() -> None:
    a_km = 7000.0
    dt = 1800.0
    # Circular limit: ecc=1e-5 should match exact CW (ecc=0) closely
    phi_cw = yamanaka_ankersen_stm(a_km, 0.0, 0.3, dt)
    phi_near_circ = yamanaka_ankersen_stm(a_km, 1e-5, 0.3, dt)
    assert np.allclose(phi_near_circ, phi_cw, rtol=1e-3, atol=1e-4)

    # Eccentric orbit (e = 0.25): real semigroup and inverse identities
    ecc = 0.25
    nu0 = 0.7
    n = math.sqrt(MU_EARTH_KM3_S2 / (a_km**3))
    m0 = _true_to_mean_anomaly(nu0, ecc)
    nu_mid = _mean_to_true_anomaly(m0 + n * (0.5 * dt), ecc)
    nu1 = _mean_to_true_anomaly(m0 + n * dt, ecc)

    phi_fwd = yamanaka_ankersen_stm(a_km, ecc, nu0, dt)
    phi_back = yamanaka_ankersen_stm(a_km, ecc, nu1, -dt)
    phi_half1 = yamanaka_ankersen_stm(a_km, ecc, nu0, 0.5 * dt)
    phi_half2 = yamanaka_ankersen_stm(a_km, ecc, nu_mid, 0.5 * dt)

    # Inverse check: Phi(nu1 -> nu0) @ Phi(nu0 -> nu1) == I_6
    assert np.allclose(phi_back @ phi_fwd, np.eye(6), rtol=1e-8, atol=1e-8)
    assert np.allclose(phi_fwd @ phi_back, np.eye(6), rtol=1e-8, atol=1e-8)
    # Semigroup check: Phi(nu_mid -> nu1) @ Phi(nu0 -> nu_mid) == Phi(nu0 -> nu1)
    assert np.allclose(phi_half2 @ phi_half1, phi_fwd, rtol=1e-8, atol=1e-8)
    assert abs(float(np.linalg.det(phi_fwd)) - 1.0) < 1e-9
    assert abs(float(np.linalg.det(phi_half1)) - 1.0) < 1e-9

    # Kepler extraction round-trip on circular LEO state
    r_vec = (6800.0, 0.0, 0.0)
    v_vec = (0.0, math.sqrt(MU_EARTH_KM3_S2 / 6800.0), 0.0)
    a_ext, e_ext, _, _ = state_to_kepler_planar(r_vec, v_vec)
    assert abs(a_ext - 6800.0) < 1e-6
    assert e_ext < 1e-10


def test_post_burn_pc_with_resolved_tca_and_gates_verified_by_monte_carlo() -> None:
    """Acceptance Criterion 1: post-burn Pc with re-solved TCA & Gates matches 3D Monte Carlo."""
    rel_pos = (0.04, 0.0, 0.08)  # km (~89 m miss)
    rel_vel = (0.0, -14.0, 0.0)  # km/s
    cov_base = np.diag([0.05**2, 0.25**2, 0.08**2])  # km^2
    tca = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
    gates = GatesModel(
        sigma_mag_fixed_ms=0.005,
        sigma_mag_prop=0.03,
        sigma_point_fixed_ms=0.002,
        sigma_point_prop_rad=0.015,
    )
    burn = BurnCommand(lead_time_s=2700.0, dv_ric_ms=(0.0, 0.12, 0.0))

    # Gates covariance must be symmetric PSD and non-zero for non-zero burn
    c_dv = gates_execution_covariance_kms2(burn.dv_ric_ms, gates)
    assert float(np.trace(c_dv)) > 0.0
    assert float(np.min(np.linalg.eigvalsh(c_dv))) >= -1e-18

    ev = evaluate_impulsive_burn(
        rel_pos,
        rel_vel,
        cov_base,
        [burn],
        a_km=6800.0,
        ecc=0.02,
        nu_tca_rad=0.4,
        hbr_km=0.02,
        tca_utc=tca,
        gates=gates,
    )
    assert ev.gates_cov_trace_km2 > 0.0
    assert ev.post_burn_pc < ev.nominal_pc
    assert ev.post_burn_miss_km > ev.nominal_miss_km
    assert abs(ev.tca_shift_s) > 1e-4

    # Cross-verify post-burn Pc against independent importance-sampled Monte Carlo
    cov6 = np.zeros((6, 6), dtype=np.float64)
    cov6[:3, :3] = np.asarray(ev.combined_cov_post_km2, dtype=np.float64)
    cov6[3:, 3:] = np.diag([1e-10, 1e-10, 1e-10])
    mc = compute_pc_monte_carlo(
        ev.post_burn_rel_pos_ric_km,
        ev.post_burn_rel_vel_ric_kms,
        cov6,
        hbr_km=0.02,
        num_samples=25_000,
        method="importance",
        mean_motion_rad_s=0.0,
        seed=42,
    )
    assert mc.ci_low_95 <= ev.post_burn_pc <= mc.ci_high_95 or abs(
        ev.post_burn_pc - mc.pc
    ) <= 0.15 * max(mc.pc, 1e-12)


def test_single_and_multi_burn_optimizer_and_pareto() -> None:
    rel_pos = (0.03, 0.0, 0.05)  # km
    rel_vel = (0.0, -13.5, 0.0)  # km/s
    cov_base = np.diag([0.06**2, 0.20**2, 0.06**2])

    # Single-burn in-track optimization (half-orbit lead gives max radial separation)
    opt1 = optimize_cam(
        rel_pos,
        rel_vel,
        cov_base,
        lead_times_s=(2700.0,),
        a_km=6800.0,
        ecc=0.01,
        hbr_km=0.02,
        constraints=CamConstraints(pc_req=1e-5, max_dv_ms=3.0, in_track_only=True),
    )
    assert opt1.feasible is True
    assert opt1.evaluation.post_burn_pc <= 1.02e-5
    assert opt1.evaluation.total_dv_ms > 0.0
    assert opt1.evaluation.burns[0].dv_ric_ms[0] == 0.0
    assert opt1.evaluation.burns[0].dv_ric_ms[2] == 0.0

    # Two-burn optimization
    opt2 = optimize_cam(
        rel_pos,
        rel_vel,
        cov_base,
        lead_times_s=(8100.0, 2700.0),
        a_km=6800.0,
        ecc=0.01,
        hbr_km=0.02,
        constraints=CamConstraints(pc_req=1e-5, max_dv_ms=3.0),
    )
    assert opt2.feasible is True
    assert len(opt2.evaluation.burns) == 2
    assert opt2.evaluation.post_burn_pc <= 1.02e-5

    # Pareto frontier: tighter Pc requires >= Delta-v
    pareto = compute_cam_pareto(
        rel_pos,
        rel_vel,
        cov_base,
        target_pcs=(1e-4, 1e-5, 1e-6),
        lead_times_s=(2700.0,),
    )
    assert len(pareto) == 3
    assert all(p.feasible for p in pareto)
    assert pareto[2].total_dv_ms >= pareto[0].total_dv_ms


def test_secondary_rescreen_flags_new_under_5km_debris_encounter() -> None:
    """Acceptance Criterion 2: secondary re-screen catches a newly created < 5 km encounter."""
    t0 = datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC)
    tca = t0 + timedelta(minutes=60)
    a_km = 6800.0
    n = math.sqrt(MU_EARTH_KM3_S2 / (a_km**3))

    # Burn 30 min before TCA: +0.5 m/s in-track shifts primary ~ -4.5 km in-track at TCA+30min
    burn = BurnCommand(
        lead_time_s=1800.0,
        dv_ric_ms=(0.0, 0.5, 0.0),
        burn_epoch_utc=tca - timedelta(seconds=1800.0),
    )
    # Predict exact YA shift at t_hit = tca + 1800s (dt_after_burn = 3600s)
    phi_hit = yamanaka_ankersen_stm(a_km, 0.0, 0.0, 3600.0)
    shift_ric = phi_hit[:3, 3:6] @ np.array([0.0, 0.5e-3, 0.0])

    # Place Object 0 (primary) in equatorial circular orbit; Object 1 (original threat at tca);
    # Object 2 (secondary debris) positioned right along primary's post-burn path at t_hit!
    theta_hit = n * 5400.0  # t_hit - t0 = 90 min = 5400 s
    r_p_hit = np.array([a_km * math.cos(theta_hit), a_km * math.sin(theta_hit), 0.0])
    r_hat = r_p_hit / np.linalg.norm(r_p_hit)
    c_hat = np.array([0.0, 0.0, 1.0])
    i_hat = np.cross(c_hat, r_hat)
    q = np.column_stack((r_hat, i_hat, c_hat))
    r_post_hit = r_p_hit + q @ shift_ric
    # Object 2 moves linearly to pass within ~0.5 km of r_post_hit at t_hit
    v_deb = np.array([0.0, 0.0, 7.5])
    r_deb_t0 = r_post_hit + np.array([0.5, 0.0, 0.0]) - v_deb * 5400.0

    class _MiniPropagator:
        @property
        def num_objects(self) -> int:
            return 3

        def _state_at(self, idx: int, dt_s: float) -> tuple[np.ndarray, np.ndarray]:
            if idx == 0:
                th = n * dt_s
                return (
                    np.array([a_km * math.cos(th), a_km * math.sin(th), 0.0]),
                    np.array([-a_km * n * math.sin(th), a_km * n * math.cos(th), 0.0]),
                )
            if idx == 1:
                th = n * dt_s
                return (
                    np.array([a_km * math.cos(th), 0.0, a_km * math.sin(th)]),
                    np.array([-a_km * n * math.sin(th), 0.0, a_km * n * math.cos(th)]),
                )
            return r_deb_t0 + v_deb * dt_s, v_deb.copy()

        def propagate_grid(self, t_start: datetime, offsets_s: np.ndarray) -> GridState:
            base_dt = (t_start - t0).total_seconds()
            r = np.zeros((3, len(offsets_s), 3), dtype=np.float64)
            v = np.zeros((3, len(offsets_s), 3), dtype=np.float64)
            errs = np.zeros((3, len(offsets_s)), dtype=np.int32)
            for j, off in enumerate(offsets_s):
                dt = base_dt + float(off)
                for i in range(3):
                    r[i, j], v[i, j] = self._state_at(i, dt)
            return GridState(r=r, v=v, errors=errs)

        def propagate_pair(
            self, idx_a: int, idx_b: int, t_start: datetime, offset_s: float
        ) -> PairState:
            dt = (t_start - t0).total_seconds() + float(offset_s)
            ra, va = self._state_at(idx_a, dt)
            rb, vb = self._state_at(idx_b, dt)
            return PairState(r_a=ra, v_a=va, r_b=rb, v_b=vb, err_a=0, err_b=0)

    prop = _MiniPropagator()

    warnings = rescreen_post_burn_catalog(
        prop,
        primary_index=0,
        burns=[burn],
        tca_utc=tca,
        window_end_utc=tca + timedelta(minutes=60),
        a_km=a_km,
        ecc=0.0,
        threshold_km=5.0,
        coarse_step_s=15.0,
        ignore_secondary_index=1,
    )
    assert any(w.secondary_index == 2 and w.miss_distance_km < 5.0 for w in warnings)

    # End-to-end decision must HOLD when secondary conflict exists
    briefing = evaluate_should_i_burn(
        (0.03, 0.0, 0.05),
        (0.0, -14.0, 0.0),
        np.diag([0.06**2, 0.20**2, 0.06**2]),
        tca_utc=tca,
        lead_times_s=(1800.0,),
        a_km=a_km,
        secondary_warnings=warnings,
        include_pareto=False,
    )
    assert briefing.DECISION == "HOLD_SECONDARY_CONFLICT"
    assert len(briefing.BRIEFING_SHA256) == 64


def test_ground_pass_commit_deadline_and_cli_cam(tmp_path: Path) -> None:
    tca = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
    # Burn at 10:30 UTC (lead=5400s), prep=30 min -> deadline 10:00 UTC
    passes = [
        GroundPassWindow(
            station_name="Svalbard",
            aos_utc=datetime(2026, 12, 25, 8, 10, tzinfo=UTC),
            los_utc=datetime(2026, 12, 25, 8, 22, tzinfo=UTC),
        ),
        GroundPassWindow(
            station_name="Casablanca",
            aos_utc=datetime(2026, 12, 25, 9, 40, tzinfo=UTC),
            los_utc=datetime(2026, 12, 25, 9, 52, tzinfo=UTC),
        ),
        GroundPassWindow(
            station_name="TooLate",
            aos_utc=datetime(2026, 12, 25, 10, 5, tzinfo=UTC),
            los_utc=datetime(2026, 12, 25, 10, 15, tzinfo=UTC),
        ),
    ]
    briefing = evaluate_should_i_burn(
        (0.03, 0.0, 0.05),
        (0.0, -14.0, 0.0),
        np.diag([0.06**2, 0.20**2, 0.06**2]),
        tca_utc=tca,
        lead_times_s=(5400.0,),
        ground_passes=passes,
        command_prep_minutes=30.0,
        include_pareto=False,
    )
    assert briefing.DECISION == "GO_BURN"
    assert briefing.COMMIT_PASS is not None
    assert briefing.COMMIT_PASS.station_name == "Casablanca"

    # CLI `orbitguard cam` end-to-end on a CDM KVN file
    cov = (
        (3600.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, 40000.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 3600.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.01, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.01, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.01),
    )
    cdm = CDMMessage(
        CREATION_DATE=tca - timedelta(hours=12),
        ORIGINATOR="TEST",
        MESSAGE_ID="CAM-CLI-1",
        TCA=tca,
        MISS_DISTANCE_M=58.3,
        RELATIVE_SPEED_MS=14000.0,
        RELATIVE_POSITION_RTN_M=(30.0, 0.0, 50.0),
        RELATIVE_VELOCITY_RTN_MS=(0.0, -14000.0, 0.0),
        OBJECT1=CDMObject(
            OBJECT="OBJECT1",
            OBJECT_DESIGNATOR="25544",
            OBJECT_NAME="ISS (ZARYA)",
            POSITION_KM=(6800.0, 0.0, 0.0),
            VELOCITY_KMS=(0.0, 7.656, 0.0),
            COVARIANCE_RTN_M2=cov,
        ),
        OBJECT2=CDMObject(
            OBJECT="OBJECT2",
            OBJECT_DESIGNATOR="49863",
            OBJECT_NAME="COSMOS 1408 DEB",
            POSITION_KM=(6800.03, 0.0, 0.05),
            VELOCITY_KMS=(0.0, -6.344, 0.0),
            COVARIANCE_RTN_M2=cov,
        ),
    )
    cdm_file = tmp_path / "event.kvn"
    cdm_file.write_text(write_cdm_kvn(cdm), encoding="utf-8")
    out_json = tmp_path / "cam_briefing.json"

    runner = CliRunner()
    res = runner.invoke(
        app,
        ["cam", str(cdm_file), "--pc-req", "1e-5", "--out-json", str(out_json)],
    )
    assert res.exit_code == 0, res.output
    assert "GO_BURN" in res.output
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["SCHEMA_VERSION"] == "orbitguard-cam-briefing-v1"
    assert len(payload["BRIEFING_SHA256"]) == 64


def test_continuous_low_thrust_with_eclipse_and_differential_drag_cam() -> None:
    rel_pos = (0.03, 0.0, 0.05)
    rel_vel = (0.0, -14.0, 0.0)
    cov_base = np.diag([0.06**2, 0.20**2, 0.06**2])

    # 1. Continuous EP low-thrust arc with 35% orbital eclipse shutdowns
    lt_res = optimize_low_thrust_cam(
        rel_pos,
        rel_vel,
        cov_base,
        a_km=6800.0,
        ecc=0.005,
        config=LowThrustConfig(
            max_accel_ms2=5e-4,
            arc_duration_s=10_800.0,
            num_segments=20,
            eclipse_fraction=0.35,
            pc_req=1e-5,
        ),
    )
    assert lt_res.feasible is True
    assert lt_res.post_burn_pc <= 1e-5
    assert lt_res.eclipse_shutdown_s > 0.0
    assert lt_res.active_thrust_s > 0.0
    assert lt_res.gates_cov_trace_km2 > 0.0
    # Every eclipse segment must strictly command zero thrust
    assert all(s.dv_ms == 0.0 for s in lt_res.segments if s.in_eclipse)

    # 2. Propellantless 6U CubeSat differential-drag CAM at ~380 km LEO
    dd_res = optimize_differential_drag_cam(
        rel_pos,
        rel_vel,
        cov_base,
        a_km=6758.0,  # ~380 km altitude
        ecc=0.001,
        config=DifferentialDragConfig(
            mass_kg=6.0,
            area_min_m2=0.01,
            area_max_m2=0.08,
            max_lead_hours=36.0,
            f107=170.0,
            pc_req=1e-5,
        ),
    )
    assert dd_res.propellant_dv_ms == 0.0
    assert dd_res.rho_kg_m3 > 0.0
    assert dd_res.feasible is True
    assert dd_res.post_burn_pc <= 1e-5
    assert dd_res.high_drag_hours > 0.0
    assert dd_res.altitude_loss_m > 0.0


def test_low_thrust_and_drag_covariance_invariant_to_num_segments() -> None:
    """Correlated scale/density execution covariance must not collapse as 1/N."""
    rel_pos = (0.03, 0.0, 0.05)
    rel_vel = (0.0, -14.0, 0.0)
    cov_base = np.diag([0.06**2, 0.20**2, 0.06**2])

    lt_8 = optimize_low_thrust_cam(
        rel_pos,
        rel_vel,
        cov_base,
        a_km=6800.0,
        ecc=0.005,
        config=LowThrustConfig(
            max_accel_ms2=5e-4,
            arc_duration_s=10_800.0,
            num_segments=8,
            eclipse_fraction=0.0,
            pc_req=1e-5,
            thrust_sigma_rel=0.03,
        ),
    )
    lt_24 = optimize_low_thrust_cam(
        rel_pos,
        rel_vel,
        cov_base,
        a_km=6800.0,
        ecc=0.005,
        config=LowThrustConfig(
            max_accel_ms2=5e-4,
            arc_duration_s=10_800.0,
            num_segments=24,
            eclipse_fraction=0.0,
            pc_req=1e-5,
            thrust_sigma_rel=0.03,
        ),
    )
    assert lt_8.feasible and lt_24.feasible
    assert lt_8.gates_cov_trace_km2 > 0.0
    rel_diff_lt = abs(lt_8.gates_cov_trace_km2 - lt_24.gates_cov_trace_km2) / max(
        lt_8.gates_cov_trace_km2, lt_24.gates_cov_trace_km2
    )
    assert rel_diff_lt < 0.10

    dd_16 = optimize_differential_drag_cam(
        rel_pos,
        rel_vel,
        cov_base,
        a_km=6758.0,
        ecc=0.001,
        config=DifferentialDragConfig(
            mass_kg=6.0,
            area_min_m2=0.01,
            area_max_m2=0.08,
            max_lead_hours=36.0,
            num_segments=16,
            f107=170.0,
            pc_req=1e-5,
        ),
    )
    dd_48 = optimize_differential_drag_cam(
        rel_pos,
        rel_vel,
        cov_base,
        a_km=6758.0,
        ecc=0.001,
        config=DifferentialDragConfig(
            mass_kg=6.0,
            area_min_m2=0.01,
            area_max_m2=0.08,
            max_lead_hours=36.0,
            num_segments=48,
            f107=170.0,
            pc_req=1e-5,
        ),
    )
    assert dd_16.feasible and dd_48.feasible
    assert dd_16.gates_cov_trace_km2 > 0.0
    rel_diff_dd = abs(dd_16.gates_cov_trace_km2 - dd_48.gates_cov_trace_km2) / max(
        dd_16.gates_cov_trace_km2, dd_48.gates_cov_trace_km2
    )
    assert rel_diff_dd < 0.10


def test_burn_perturbed_propagator_includes_ric_transport_velocity() -> None:
    """BurnPerturbedPropagator must include omega_ric x dr_ric when rotating dv to inertial."""
    t0 = datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC)
    a_km = 6800.0
    n = math.sqrt(MU_EARTH_KM3_S2 / (a_km**3))
    dt = 1800.0

    class _CircProp:
        @property
        def num_objects(self) -> int:
            return 1

        def _rv(self, s: float) -> tuple[np.ndarray, np.ndarray]:
            th = n * s
            return (
                np.array([a_km * math.cos(th), a_km * math.sin(th), 0.0]),
                np.array([-a_km * n * math.sin(th), a_km * n * math.cos(th), 0.0]),
            )

        def propagate_grid(self, t_start: datetime, offsets_s: np.ndarray) -> GridState:
            base = (t_start - t0).total_seconds()
            r = np.zeros((1, len(offsets_s), 3), dtype=np.float64)
            v = np.zeros((1, len(offsets_s), 3), dtype=np.float64)
            for j, off in enumerate(offsets_s):
                r[0, j], v[0, j] = self._rv(base + float(off))
            return GridState(r=r, v=v, errors=np.zeros((1, len(offsets_s)), dtype=np.int32))

        def propagate_pair(
            self, idx_a: int, idx_b: int, t_start: datetime, offset_s: float
        ) -> PairState:
            r, v = self._rv((t_start - t0).total_seconds() + offset_s)
            return PairState(r_a=r, v_a=v, r_b=r.copy(), v_b=v.copy(), err_a=0, err_b=0)

    burn = BurnCommand(lead_time_s=dt, dv_ric_ms=(0.0, 0.5, 0.0), burn_epoch_utc=t0)
    base = _CircProp()
    pert = BurnPerturbedPropagator(
        base,
        primary_index=0,
        burns=[burn],
        burn_reference_utc=t0 + timedelta(seconds=dt),
        a_km=a_km,
        ecc=0.0,
    )
    # Finite-difference inertial velocity of r_pert(t) must match v_pert(t)
    eps = 0.05
    g = pert.propagate_grid(t0, np.array([dt - eps, dt, dt + eps]))
    v_fd = (g.r[0, 2] - g.r[0, 0]) / (2.0 * eps)
    assert np.allclose(g.v[0, 1], v_fd, rtol=1e-4, atol=1e-5)


def test_pc_3d_hall_elongated_covariance_no_quadrature_aliasing() -> None:
    """3D Hall quadrature must not alias on narrow high-speed peaks with elongated cov."""
    rel_pos = (0.05, 0.0, 0.02)
    rel_vel = (0.0, 10.0, 0.0)  # 10 km/s along y
    # sigma_max = 5 km transverse (x), sigma_par = 0.05 km along velocity (y), 0.1 km along z
    cov3 = np.diag([5.0**2, 0.05**2, 0.1**2])
    cov6 = np.zeros((6, 6), dtype=np.float64)
    cov6[:3, :3] = cov3

    pc_2d = compute_pc_2d(rel_pos, rel_vel, cov3, hbr_km=0.02, method="serra").pc
    pc_3d = compute_pc_3d_hall(rel_pos, rel_vel, cov6, hbr_km=0.02, mean_motion_rad_s=0.0).pc_3d

    assert pc_2d > 0.0
    assert abs(pc_3d - pc_2d) / pc_2d < 0.05
