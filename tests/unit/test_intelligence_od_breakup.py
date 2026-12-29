"""Unit tests for ML CDM forecasting, batch WLS OD, UCT, breakup cloud & launch COLA (#95)."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from orbitguard.ccsds import CDMMessage, CDMObject
from orbitguard.events import EventTracker
from orbitguard.intelligence import (
    LogLinearCdmForecaster,
    PositionObservation,
    PyTorchCdmForecaster,
    associate_uct_tracks,
    batch_wls_od,
    extract_kelvins_features,
    generate_breakup_cloud,
    screen_launch_corridor,
)
from orbitguard.numerical import (
    MU_EARTH_KM3_S2,
    ForceModelConfig,
    NumericalPropagator,
    NumericalStateInput,
)


def _cdm_seq_event() -> EventTracker:
    tca = datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC)
    cov = (
        (10000.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, 90000.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 10000.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.01, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.01, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.01),
    )
    tracker = EventTracker()
    for idx, (hrs_before, miss_m, pc_val) in enumerate(
        [(72.0, 900.0, 2e-6), (48.0, 450.0, 2e-5), (24.0, 180.0, 1.5e-4)], start=1
    ):
        cdm = CDMMessage(
            CREATION_DATE=tca - timedelta(hours=hrs_before),
            ORIGINATOR="TEST",
            MESSAGE_ID=f"ML-{idx}",
            TCA=tca,
            MISS_DISTANCE_M=miss_m,
            RELATIVE_SPEED_MS=14000.0,
            RELATIVE_POSITION_RTN_M=(miss_m * 0.5, 0.0, miss_m * 0.866),
            RELATIVE_VELOCITY_RTN_MS=(0.0, -14000.0, 0.0),
            COLLISION_PROBABILITY=pc_val,
            OBJECT1=CDMObject(
                OBJECT="OBJECT1",
                OBJECT_DESIGNATOR="25544",
                OBJECT_NAME="ISS",
                POSITION_KM=(6800.0, 0.0, 0.0),
                VELOCITY_KMS=(0.0, 7.66, 0.0),
                COVARIANCE_RTN_M2=cov,
            ),
            OBJECT2=CDMObject(
                OBJECT="OBJECT2",
                OBJECT_DESIGNATOR="49863",
                OBJECT_NAME="DEB",
                POSITION_KM=(6800.0, 0.0, miss_m * 1e-3),
                VELOCITY_KMS=(0.0, -7.66, 0.0),
                COVARIANCE_RTN_M2=cov,
            ),
        )
        tracker.ingest_cdm(cdm)
    return tracker


def test_cdm_evolution_forecaster_and_pytorch_hook() -> None:
    ev = _cdm_seq_event().events()[0]
    feats = extract_kelvins_features(ev)
    assert feats.shape == (3, 6)

    fc = LogLinearCdmForecaster().forecast(ev)
    assert fc.CONJUNCTION_EVENT_ID == ev.CONJUNCTION_EVENT_ID
    assert fc.PREDICTED_FINAL_PC_P95 >= fc.PREDICTED_FINAL_PC_P50 >= 1e-4
    assert fc.PROB_EXCEED_RED > 0.5

    pt = PyTorchCdmForecaster(model=None)
    with pytest.raises(RuntimeError, match="PyTorch"):
        pt.forecast(ev)


def test_batch_wls_od_recovers_perturbed_state() -> None:
    t0 = datetime(2026, 12, 25, 0, 0, 0, tzinfo=UTC)
    a_km = 6800.0
    v_circ = math.sqrt(MU_EARTH_KM3_S2 / a_km)
    truth = NumericalStateInput(
        object_id="TRUTH",
        epoch_utc=t0,
        position_km=(a_km, 0.0, 0.0),
        velocity_kms=(0.0, v_circ, 0.0),
    )
    fm = ForceModelConfig(
        gravity_degree=2,
        include_drag=False,
        include_srp=False,
        include_third_body=False,
    )
    truth_prop = NumericalPropagator([truth], force_model=fm)
    obs: list[PositionObservation] = []
    for mins in (0, 5, 10, 15, 20):
        ep = t0 + timedelta(minutes=mins)
        st = truth_prop.propagate_state_and_covariance(0, ep)
        obs.append(PositionObservation(epoch_utc=ep, position_km=st.position_km, sigma_km=0.05))

    # Perturb initial guess by 5 km position & 5 m/s velocity
    guess = truth.model_copy(
        update={
            "position_km": (a_km + 5.0, -2.0, 1.0),
            "velocity_kms": (0.003, v_circ - 0.004, 0.002),
        }
    )
    od = batch_wls_od(guess, obs, force_model=fm)
    assert od.converged is True
    assert od.rms_residual_km < 1e-3
    assert math.hypot(od.position_km[0] - a_km, od.position_km[1], od.position_km[2]) < 1e-2


def test_uct_association_breakup_cloud_and_launch_corridor() -> None:
    # 1. UCT Mahalanobis gating
    cov = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]).tolist()
    cat = [("25544", [6800.0, 0.0, 0.0, 0.0, 7.66, 0.0])]
    tracks = [
        ("UCT-1", [6800.5, 0.2, 0.0, 0.0, 7.66, 0.0], cov),
        ("UCT-2", [7200.0, 50.0, 0.0, 0.0, 7.40, 0.0], cov),
    ]
    assoc = associate_uct_tracks(tracks, cat, gate_sigma=5.0)
    assert assoc[0].status == "CORRELATED"
    assert assoc[0].matched_object_id == "25544"
    assert assoc[1].status == "UNCORRELATED"

    # 2. NASA Standard Breakup Model fragment cloud
    t0 = datetime(2026, 12, 25, 0, 0, 0, tzinfo=UTC)
    parent = NumericalStateInput(
        object_id="PARENT",
        epoch_utc=t0,
        position_km=(6800.0, 0.0, 0.0),
        velocity_kms=(0.0, 7.656, 0.0),
    )
    frags = generate_breakup_cloud(parent, event_type="collision", max_fragments=25, seed=7)
    assert len(frags) == 25
    assert all(f.object_id.startswith("PARENT-DEB-") for f in frags)
    # Fragments have non-zero relative ejection velocity
    speeds = [
        math.hypot(
            f.velocity_kms[0] - parent.velocity_kms[0],
            f.velocity_kms[1] - parent.velocity_kms[1],
            f.velocity_kms[2] - parent.velocity_kms[2],
        )
        for f in frags
    ]
    assert max(speeds) > 0.005

    # 3. Launch-ascent corridor COLA screening
    prop = NumericalPropagator(
        [parent],
        force_model=ForceModelConfig(
            gravity_degree=0,
            include_drag=False,
            include_srp=False,
            include_third_body=False,
        ),
    )
    ascent_epochs = [t0, t0 + timedelta(seconds=10), t0 + timedelta(seconds=20)]
    ascent_pos = [(6798.5, 0.0, 0.0), (6850.0, 100.0, 0.0), (6900.0, 200.0, 0.0)]
    hits = screen_launch_corridor(ascent_epochs, ascent_pos, prop, threshold_km=5.0)
    assert len(hits) == 1
    assert hits[0].catalog_index == 0
    assert hits[0].miss_distance_km < 2.0


def test_screen_launch_corridor_catches_mid_segment_crossing() -> None:
    """Fast LEO satellite crossing a launch corridor midway between 10 s samples must be caught."""
    t0 = datetime(2026, 12, 25, 0, 0, 0, tzinfo=UTC)
    a_km = 6800.0
    v_circ = math.sqrt(MU_EARTH_KM3_S2 / a_km)
    sat = NumericalStateInput(
        object_id="FAST-LEO",
        epoch_utc=t0,
        position_km=(a_km, 0.0, 0.0),
        velocity_kms=(0.0, v_circ, 0.0),
    )
    prop = NumericalPropagator(
        [sat],
        force_model=ForceModelConfig(
            gravity_degree=0,
            include_drag=False,
            include_srp=False,
            include_third_body=False,
        ),
    )
    # Find satellite position at t0 + 5s (midpoint between t0 and t0 + 10s)
    mid_state = prop.propagate_state_and_covariance(0, t0 + timedelta(seconds=5))
    r_mid = np.asarray(mid_state.position_km, dtype=np.float64)
    # Launch vehicle crosses perpendicular to satellite velocity through r_mid + [0.5, 0, 0] at t=5s
    # At t=0s and t=10s, launch vehicle is ~50 km away, so discrete checks would miss!
    p_start = r_mid + np.array([0.5, 0.0, -50.0])
    p_end = r_mid + np.array([0.5, 0.0, 50.0])
    ascent_epochs = [t0, t0 + timedelta(seconds=10)]
    ascent_pos = [
        (float(p_start[0]), float(p_start[1]), float(p_start[2])),
        (float(p_end[0]), float(p_end[1]), float(p_end[2])),
    ]
    hits = screen_launch_corridor(ascent_epochs, ascent_pos, prop, threshold_km=5.0)
    assert len(hits) == 1
    assert hits[0].catalog_index == 0
    assert hits[0].miss_distance_km < 1.0
    assert abs((hits[0].epoch_utc - (t0 + timedelta(seconds=5))).total_seconds()) < 0.25


def test_uct_association_one_to_one_and_catalog_covariance() -> None:
    """Two UCTs near the same catalog object must assign 1-to-1 and include catalog covariance."""
    cov_track = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]).tolist()
    cov_cat = np.diag([3.0, 3.0, 3.0, 0.01, 0.01, 0.01]).tolist()
    cat = [("25544", [6800.0, 0.0, 0.0, 0.0, 7.66, 0.0])]
    # Track B is closer than Track A; both are within gate_sigma of 25544
    tracks = [
        ("UCT-FARTHER", [6801.0, 0.0, 0.0, 0.0, 7.66, 0.0], cov_track),
        ("UCT-CLOSER", [6800.2, 0.0, 0.0, 0.0, 7.66, 0.0], cov_track),
    ]
    assoc = associate_uct_tracks(tracks, cat, catalog_covariances=[cov_cat], gate_sigma=5.0)
    assert assoc[1].status == "CORRELATED"
    assert assoc[1].matched_object_id == "25544"
    # Innovation covariance S = P_track + P_cat has var = 4.0 -> sigma = 2.0, so d = 0.2 / 2.0 = 0.1
    assert assoc[1].mahalanobis_distance == pytest.approx(0.1, rel=1e-6)
    # Second track cannot also claim 25544
    assert assoc[0].status == "UNCORRELATED"
    assert assoc[0].matched_object_id is None
