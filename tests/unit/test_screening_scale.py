"""Unit and invariant tests for OG-43: Hoots 3-filter, RIC/Mahalanobis volumes, and 50k scale."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta

import numpy as np

from orbitguard.catalog import parse_omm_arrays, parse_omm_bytes
from orbitguard.models import OMMRecord, ScreeningConfig
from orbitguard.propagator import SGP4Propagator
from orbitguard.screening import (
    PairEncounter,
    _spatial_hash_pairs,
    adaptive_screening_params,
    build_conjunction_candidates,
    evaluate_screening_volume,
    hoots_geometric_distance_km,
    hoots_three_filter_pairs,
    hoots_time_filter_overlap,
    screen_catalog,
    screen_catalog_delta,
)

T0 = datetime(2026, 6, 1, 0, 0, 0, tzinfo=UTC)


def _make_omm(
    norad_id: int,
    *,
    mean_motion: float = 15.5,
    ecc: float = 0.001,
    inc: float = 51.6,
    raan: float = 100.0,
    argp: float = 45.0,
    ma: float = 0.0,
    epoch: datetime = T0,
    name: str | None = None,
) -> OMMRecord:
    return OMMRecord(
        OBJECT_NAME=name or f"SAT-{norad_id}",
        OBJECT_ID=f"2026-{norad_id:03d}A",
        NORAD_CAT_ID=str(norad_id),
        EPOCH=epoch,
        MEAN_MOTION=mean_motion,
        ECCENTRICITY=ecc,
        INCLINATION=inc,
        RA_OF_ASC_NODE=raan,
        ARG_OF_PERICENTER=argp,
        MEAN_ANOMALY=ma,
    )


def test_spatial_hash_exact_equivalence_with_bruteforce() -> None:
    rng = np.random.default_rng(42)
    pts = rng.uniform(-1000.0, 1000.0, size=(300, 3))
    r_query = 120.0

    hash_pairs = _spatial_hash_pairs(pts, r_query)
    hash_set = {(int(a), int(b)) for a, b in hash_pairs}

    diff = pts[:, None, :] - pts[None, :, :]
    dist2 = np.einsum("ijk,ijk->ij", diff, diff)
    ii, jj = np.where(np.triu(dist2 <= r_query * r_query, k=1))
    brute_set = {(int(a), int(b)) for a, b in zip(ii, jj, strict=True)}

    assert hash_set == brute_set


def test_hoots_three_filter_prunes_non_intersecting_and_keeps_conjunctions() -> None:
    # Two polar/equatorial orbits crossing at the exact same altitude and time
    sat_a = _make_omm(1, mean_motion=15.0, ecc=0.001, inc=51.6, raan=0.0, argp=0.0, ma=0.0)
    sat_b = _make_omm(2, mean_motion=15.0, ecc=0.001, inc=98.0, raan=0.0, argp=0.0, ma=0.0)
    # High-eccentricity orbit with low perigee but mutual node near apogee (~15000 km)
    sat_c = _make_omm(3, mean_motion=5.0, ecc=0.5, inc=90.0, raan=90.0, argp=180.0, ma=0.0)
    # GEO satellite (pruned by Filter 1 apsis)
    sat_geo = _make_omm(4, mean_motion=1.0027, ecc=0.0005, inc=0.1, raan=10.0, argp=0.0, ma=0.0)

    records = [sat_a, sat_b, sat_c, sat_geo]
    all_pairs = [(i, j) for i in range(len(records)) for j in range(i + 1, len(records))]
    surviving = hoots_three_filter_pairs(
        records, all_pairs, T0, T0 + timedelta(hours=24), threshold_km=5.0
    )
    assert (0, 1) in surviving
    assert (0, 3) not in surviving
    assert (1, 3) not in surviving
    # Geometric distance between crossing orbits is ~0 km
    assert hoots_geometric_distance_km(sat_a, sat_b, window_days=1.0) < 50.0
    # Time filter confirms crossing pair overlaps
    assert hoots_time_filter_overlap(sat_a, sat_b, T0, T0 + timedelta(hours=24), threshold_km=5.0)


def test_hoots_three_filter_zero_false_negatives_mixed_regime() -> None:
    rng = np.random.default_rng(123)
    records: list[OMMRecord] = [
        _make_omm(1000, mean_motion=15.49, ecc=0.0004, inc=51.6, raan=20.0, argp=30.0, ma=10.0),
        # Guaranteed close-approach partner to sat 1000
        _make_omm(1001, mean_motion=15.49, ecc=0.0004, inc=97.4, raan=20.0, argp=30.0, ma=10.0),
    ]
    # Mixed LEO, MEO, GEO, HEO catalog
    for k in range(2, 60):
        regime_pick = k % 4
        if regime_pick == 0:
            mm, ecc, inc = rng.uniform(14.0, 15.8), rng.uniform(0.0, 0.02), rng.uniform(20.0, 100.0)
        elif regime_pick == 1:
            mm, ecc, inc = rng.uniform(1.8, 2.2), rng.uniform(0.0, 0.02), rng.uniform(50.0, 65.0)
        elif regime_pick == 2:
            mm, ecc, inc = rng.uniform(0.99, 1.01), rng.uniform(0.0, 0.005), rng.uniform(0.0, 5.0)
        else:
            mm, ecc, inc = rng.uniform(1.9, 2.1), rng.uniform(0.55, 0.72), rng.uniform(62.0, 65.0)
        records.append(
            _make_omm(
                1000 + k,
                mean_motion=float(mm),
                ecc=float(ecc),
                inc=float(inc),
                raan=float(rng.uniform(0.0, 360.0)),
                argp=float(rng.uniform(0.0, 360.0)),
                ma=float(rng.uniform(0.0, 360.0)),
            )
        )

    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(hours=24),
        coarse_step_s=30.0,
        threshold_km=25.0,
    )
    prop = SGP4Propagator.from_omm_records(records)
    # Full reference screening (no Hoots geometric/time pruning)
    ref_res = screen_catalog(prop, cfg, records=None)
    ref_pairs = {(e.idx_a, e.idx_b) for e in ref_res.encounters}
    assert (0, 1) in ref_pairs

    all_pairs = [(i, j) for i in range(len(records)) for j in range(i + 1, len(records))]
    surviving = set(
        hoots_three_filter_pairs(records, all_pairs, cfg.t_start, cfg.t_end, cfg.threshold_km)
    )
    # 0% false negatives: every true encounter pair MUST survive Hoots 3-filter
    assert ref_pairs.issubset(surviving)


def test_adaptive_screening_params_by_regime() -> None:
    geo_only = [_make_omm(1, mean_motion=1.0027, ecc=0.0005, inc=0.1)]
    dt_geo, v_geo, _ = adaptive_screening_params(geo_only)
    assert dt_geo == 120.0
    assert v_geo < 5.0

    heo_mix = [
        _make_omm(1, mean_motion=15.5, ecc=0.001, inc=51.6),
        _make_omm(2, mean_motion=2.0, ecc=0.72, inc=63.4),
    ]
    dt_heo, v_heo, margin_heo = adaptive_screening_params(heo_mix)
    assert dt_heo == 20.0
    assert v_heo >= 20.0
    assert margin_heo >= 250.0


def test_anisotropic_ric_and_mahalanobis_volumes_and_ric_velocity() -> None:
    enc = PairEncounter(
        idx_a=0,
        idx_b=1,
        tca_offset_s=100.0,
        tca_utc=T0 + timedelta(seconds=100.0),
        miss_distance_km=math.hypot(0.8, 3.5),
        relative_speed_kms=10.0,
        rel_pos_teme_km=(0.8, 3.5, 0.0),
        rel_vel_teme_kms=(0.0, 0.0, 10.0),
        rel_pos_ric_km=(0.8, 3.5, 0.2),
        rel_vel_ric_kms=(0.0, 0.0, 10.0),
    )

    cfg_box_hit = ScreeningConfig(
        t_start=T0, t_end=T0 + timedelta(hours=1), ric_box_km=(1.0, 5.0, 1.0)
    )
    cfg_box_miss = ScreeningConfig(
        t_start=T0, t_end=T0 + timedelta(hours=1), ric_box_km=(0.5, 5.0, 1.0)
    )
    assert evaluate_screening_volume(enc, cfg_box_hit) is True
    assert evaluate_screening_volume(enc, cfg_box_miss) is False

    cfg_ellip = ScreeningConfig(
        t_start=T0, t_end=T0 + timedelta(hours=1), ric_ellipsoid_km=(2.0, 5.0, 2.0)
    )
    assert evaluate_screening_volume(enc, cfg_ellip) is True

    cov = np.diag([1.0, 4.0, 1.0])
    cfg_mahal = ScreeningConfig(t_start=T0, t_end=T0 + timedelta(hours=1), mahalanobis_sigma=2.0)
    # d_M^2 = 0.8^2/1 + 3.5^2/4 = 0.64 + 3.0625 = 3.7025 <= 4.0 -> True
    assert evaluate_screening_volume(enc, cfg_mahal, cov_teme_km2=cov) is True

    # Verify RELATIVE_VELOCITY_RIC_KMS is populated with invariant norm
    recs = [
        _make_omm(1, mean_motion=15.5, ecc=0.0005, inc=51.6, raan=0.0, argp=0.0, ma=0.0),
        _make_omm(2, mean_motion=15.5, ecc=0.0005, inc=98.0, raan=0.0, argp=0.0, ma=0.0),
    ]
    cfg_screen = ScreeningConfig(
        t_start=T0, t_end=T0 + timedelta(hours=3), ric_box_km=(15.0, 25.0, 15.0)
    )
    prop = SGP4Propagator.from_omm_records(recs)
    res = screen_catalog(prop, cfg_screen, records=recs)
    assert len(res.encounters) >= 1
    cands = build_conjunction_candidates(res.encounters, recs, cfg_screen, catalog_sha256="a" * 64)
    assert cands[0].RELATIVE_VELOCITY_RIC_KMS is not None
    v_ric_norm = math.sqrt(sum(v * v for v in cands[0].RELATIVE_VELOCITY_RIC_KMS))
    assert math.isclose(v_ric_norm, cands[0].RELATIVE_SPEED_KMS, rel_tol=1e-12)


def test_batch_numpy_ingestion_matches_pydantic_sgp4() -> None:
    recs = [
        _make_omm(25544, mean_motion=15.5, ecc=0.0006, inc=51.64, raan=120.0, argp=40.0, ma=15.0),
        _make_omm(48274, mean_motion=15.6, ecc=0.0008, inc=41.47, raan=210.0, argp=80.0, ma=300.0),
    ]
    raw_bytes = json.dumps([r.to_sgp4_dict() for r in recs]).encode("utf-8")

    pyd_cat = parse_omm_bytes(raw_bytes, fmt="json")
    arr_cat = parse_omm_arrays(raw_bytes, fmt="json")
    assert len(arr_cat) == len(pyd_cat.records) == 2
    assert arr_cat.raw_sha256 == pyd_cat.raw_sha256

    prop_pyd = SGP4Propagator.from_omm_records(pyd_cat.records)
    prop_arr = SGP4Propagator.from_omm_arrays(
        epoch_jd=arr_cat.epoch_jd,
        epoch_fr=arr_cat.epoch_fr,
        mean_motion_rev_day=arr_cat.mean_motion,
        eccentricity=arr_cat.eccentricity,
        inclination_deg=arr_cat.inclination,
        raan_deg=arr_cat.raan,
        argp_deg=arr_cat.argp,
        mean_anomaly_deg=arr_cat.mean_anomaly,
        bstar=arr_cat.bstar,
        mean_motion_dot=arr_cat.mean_motion_dot,
        mean_motion_ddot=arr_cat.mean_motion_ddot,
        norad_ids=[int(nid) for nid in arr_cat.norad_ids],
    )
    offsets = np.array([0.0, 1800.0, 3600.0], dtype=np.float64)
    g1 = prop_pyd.propagate_grid(T0, offsets)
    g2 = prop_arr.propagate_grid(T0, offsets)
    assert np.allclose(g1.r, g2.r, atol=1e-9)
    assert np.allclose(g1.v, g2.v, atol=1e-12)


def test_screen_catalog_delta_matches_full_rescreen() -> None:
    prev_recs = [
        _make_omm(1, mean_motion=15.5, ecc=0.0005, inc=51.6, raan=0.0, argp=0.0, ma=0.0),
        _make_omm(2, mean_motion=15.5, ecc=0.0005, inc=98.0, raan=0.0, argp=0.0, ma=0.0),
        _make_omm(3, mean_motion=14.2, ecc=0.001, inc=82.0, raan=45.0, argp=10.0, ma=20.0),
    ]
    cfg = ScreeningConfig(t_start=T0, t_end=T0 + timedelta(hours=3), threshold_km=5.0)
    prev_prop = SGP4Propagator.from_omm_records(prev_recs)
    prev_res = screen_catalog(prev_prop, cfg, records=prev_recs)

    # Add a 4th satellite that intersects sat 1, leave sats 1-3 unchanged
    curr_recs = [
        *prev_recs,
        _make_omm(4, mean_motion=15.5, ecc=0.0005, inc=70.0, raan=0.0, argp=0.0, ma=0.0),
    ]
    curr_prop = SGP4Propagator.from_omm_records(curr_recs)
    full_res = screen_catalog(curr_prop, cfg, records=curr_recs)
    delta_res = screen_catalog_delta(curr_prop, cfg, prev_recs, curr_recs, prev_res.encounters)

    full_keys = {(e.idx_a, e.idx_b, round(e.tca_offset_s, 2)) for e in full_res.encounters}
    delta_keys = {(e.idx_a, e.idx_b, round(e.tca_offset_s, 2)) for e in delta_res.encounters}
    assert delta_keys == full_keys
