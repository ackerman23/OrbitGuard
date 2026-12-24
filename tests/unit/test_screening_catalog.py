"""Unit tests for multi-satellite Stage 0-2 screening pipeline (OG-10)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from tests.analytical import AnalyticalPropagator, CircularOrbit, LinearOrbit

from orbitguard.models import OMMRecord, ScreeningConfig
from orbitguard.propagator import SGP4Propagator
from orbitguard.screening import (
    MU_WGS72_KM3_S2,
    build_conjunction_candidates,
    build_hoots_mask,
    compute_apsis_bounds,
    screen_catalog,
    screen_pair,
)

T0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
R_EARTH_WGS72 = 6378.135


def _omm(
    norad_id: int,
    *,
    name: str | None = None,
    epoch: datetime = T0,
    mean_motion: float = 15.2,
    eccentricity: float = 0.0005,
    inclination: float = 51.6,
    raan: float = 0.0,
    argp: float = 0.0,
    mean_anomaly: float = 0.0,
    bstar: float = 0.0001,
) -> OMMRecord:
    return OMMRecord.model_validate(
        {
            "OBJECT_NAME": name or f"SAT-{norad_id}",
            "OBJECT_ID": f"2026-{norad_id % 1000:03d}A",
            "NORAD_CAT_ID": norad_id,
            "EPOCH": epoch.isoformat(),
            "MEAN_MOTION": mean_motion,
            "ECCENTRICITY": eccentricity,
            "INCLINATION": inclination,
            "RA_OF_ASC_NODE": raan,
            "ARG_OF_PERICENTER": argp,
            "MEAN_ANOMALY": mean_anomaly,
            "BSTAR": bstar,
        }
    )


def test_stage0_hoots_shell_filter_worked_example() -> None:
    """Verify Stage 0 apogee/perigee bounds & pruning match calculations_and_math.md Sec 3."""
    # Object A: ISS-like (n=15.50 rev/day, e=0.0005) -> a ~ 6794.82 km
    rec_a = _omm(25544, name="ISS-LIKE", mean_motion=15.50, eccentricity=0.0005)
    # Object B: 600 km circular (r = 6978.135 km) -> separated by ~180 km > 55 km -> pruned
    r_b = R_EARTH_WGS72 + 600.0
    n_b_rev_day = float(np.sqrt(MU_WGS72_KM3_S2 / (r_b**3)) * 86400.0 / (2.0 * np.pi))
    rec_b = _omm(100001, name="LEO-600", mean_motion=n_b_rev_day, eccentricity=0.0)
    # Object C: co-altitude with Object A -> survives
    rec_c = _omm(100002, name="CO-ALT", mean_motion=15.50, eccentricity=0.001)

    r_p, r_a = compute_apsis_bounds([rec_a, rec_b, rec_c])
    assert r_p[0] == pytest.approx(6791.42, abs=0.05)
    assert r_a[0] == pytest.approx(6798.22, abs=0.05)
    assert r_p[1] == pytest.approx(6978.135, abs=0.01)

    mask = build_hoots_mask([rec_a, rec_b, rec_c], threshold_km=5.0, shell_margin_km=50.0)
    assert mask.shape == (3, 3)
    assert not np.any(np.diag(mask))
    assert not mask[0, 1]
    assert not mask[1, 0]
    assert mask[0, 2]
    assert mask[2, 0]


def test_screen_catalog_matches_brute_force_on_25_sgp4_satellites() -> None:
    """Hoots + cKDTree multi-sat screening must match all-pairs brute-force bit-for-bit."""
    rng = np.random.default_rng(7)
    records: list[OMMRecord] = []
    # 18 objects in a shared ~520 km shell (guaranteed crossing passes) + 7 in higher/lower shells
    for idx in range(25):
        if idx == 0:
            mm, ecc, inc, raan, ma = 15.15, 0.0005, 90.0, 0.0, 0.0
        elif idx == 1:
            mm, ecc, inc, raan, ma = 15.15, 0.0005, 90.0, 180.0, 0.0
        elif idx < 18:
            mm = float(rng.uniform(15.05, 15.25))
            ecc = float(rng.uniform(0.0001, 0.015))
            inc = float(rng.uniform(45.0, 98.0))
            raan = float(rng.uniform(0.0, 360.0))
            ma = float(rng.uniform(0.0, 360.0))
        else:
            mm = float(rng.uniform(12.8, 13.8))
            ecc = float(rng.uniform(0.0001, 0.005))
            inc = float(rng.uniform(30.0, 98.0))
            raan = float(rng.uniform(0.0, 360.0))
            ma = float(rng.uniform(0.0, 360.0))
        records.append(
            _omm(
                100100 + idx,
                mean_motion=mm,
                eccentricity=ecc,
                inclination=inc,
                raan=raan,
                argp=float(rng.uniform(0.0, 360.0)),
                mean_anomaly=ma,
                bstar=0.0002,
            )
        )

    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(hours=12),
        coarse_step_s=60.0,
        threshold_km=25.0,
    )
    prop = SGP4Propagator.from_omm_records(records)

    bf_hits = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            bf_hits.extend(screen_pair(prop, i, j, cfg))
    bf_hits.sort(key=lambda e: (e.miss_distance_km, e.tca_offset_s, e.idx_a, e.idx_b))

    result = screen_catalog(prop, cfg, records=records)
    assert len(bf_hits) >= 1
    assert result.stats.num_objects == 25
    assert result.stats.total_pairs == 300
    assert result.stats.hoots_pairs_pruned > 0
    assert result.stats.hoots_pairs_surviving + result.stats.hoots_pairs_pruned == 300
    assert result.stats.total_propagations == (
        result.stats.grid_propagations + 2 * result.stats.refinement_pair_calls
    )
    assert len(result.encounters) == len(bf_hits)

    for fast, bf in zip(result.encounters, bf_hits, strict=True):
        assert (fast.idx_a, fast.idx_b) == (bf.idx_a, bf.idx_b)
        assert fast.tca_offset_s == pytest.approx(bf.tca_offset_s, abs=1e-9)
        assert fast.miss_distance_km == pytest.approx(bf.miss_distance_km, abs=1e-12)
        assert fast.relative_speed_kms == pytest.approx(bf.relative_speed_kms, abs=1e-12)
        assert fast.rel_pos_ric_km == pytest.approx(bf.rel_pos_ric_km, abs=1e-12)


def test_screen_catalog_midstep_headon_15kms_in_20_sat_catalog() -> None:
    """Catch a 15.2 km/s head-on pass at t*=90.0 s (mid-step at dt=60 s) inside 20 sats."""
    r_500 = R_EARTH_WGS72 + 500.0
    t_star = 90.0
    miss_km = 1.2
    w_a = CircularOrbit(r_500, np.pi / 2, 0.0, 0.0).angular_rate_rad_s
    w_b = CircularOrbit(r_500 + miss_km, np.pi / 2, np.pi, 0.0).angular_rate_rad_s

    orbits = [
        CircularOrbit(r_500, np.pi / 2, 0.0, np.pi / 2 - w_a * t_star),
        CircularOrbit(r_500 + miss_km, np.pi / 2, np.pi, np.pi / 2 - w_b * t_star),
    ]
    # Add 18 well-separated background orbits at distinct altitudes (750-2450 km)
    for idx in range(18):
        r_bg = R_EARTH_WGS72 + 750.0 + idx * 100.0
        orbits.append(CircularOrbit(r_bg, np.radians(53.0), np.radians(idx * 20.0), 0.2 * idx))

    prop = AnalyticalPropagator(orbits)
    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(seconds=180),
        coarse_step_s=60.0,
        threshold_km=5.0,
    )
    result = screen_catalog(prop, cfg)

    assert len(result.encounters) == 1
    hit = result.encounters[0]
    assert (hit.idx_a, hit.idx_b) == (0, 1)
    assert abs(hit.tca_offset_s - t_star) <= 1e-2
    assert abs(hit.miss_distance_km - miss_km) <= 1e-4


def test_screen_catalog_grid_boundary_dedup_and_multiorbit_recovery() -> None:
    """Merge grid-boundary duplicate at t=60 s while preserving South Pole pass."""
    r_500 = R_EARTH_WGS72 + 500.0
    t_north = 60.0
    orb_a0 = CircularOrbit(r_500, np.pi / 2, 0.0, 0.0)
    half_period_s = float(np.pi / orb_a0.angular_rate_rad_s)
    t_south = t_north + half_period_s

    w_a = orb_a0.angular_rate_rad_s
    orbits = [
        CircularOrbit(r_500, np.pi / 2, 0.0, np.pi / 2 - w_a * t_north),
        CircularOrbit(r_500, np.pi / 2, np.pi, np.pi / 2 - w_a * t_north),
        CircularOrbit(R_EARTH_WGS72 + 1200.0, np.radians(40.0), 1.0, 0.0),
    ]
    prop = AnalyticalPropagator(orbits)
    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(seconds=t_south + 240.0),
        coarse_step_s=30.0,
        threshold_km=5.0,
    )
    result = screen_catalog(prop, cfg)

    assert len(result.encounters) == 2
    tcas = sorted(enc.tca_offset_s for enc in result.encounters)
    assert abs(tcas[0] - t_north) <= 1e-2
    assert abs(tcas[1] - t_south) <= 1e-2


def test_screen_catalog_skips_errored_nan_states_safely() -> None:
    """Decayed/errored SGP4 states (NaN) must not crash cKDTree or mask healthy hits."""
    healthy_a = _omm(25544, mean_motion=15.15, eccentricity=0.0005, inclination=90.0, raan=0.0)
    healthy_b = _omm(48274, mean_motion=15.15, eccentricity=0.0005, inclination=90.0, raan=180.0)
    decayed = _omm(99999, mean_motion=16.5, eccentricity=0.0005, bstar=0.5)
    records = [healthy_a, healthy_b, decayed]

    prop = SGP4Propagator.from_omm_records(records)
    # Screen 30-31 days out where decayed object produces SGP4 errors & NaNs
    cfg = ScreeningConfig(
        t_start=T0 + timedelta(days=30),
        t_end=T0 + timedelta(days=30, hours=2),
        coarse_step_s=60.0,
        threshold_km=200.0,
    )
    result = screen_catalog(prop, cfg, records=records)

    assert result.stats.errored_grid_states > 0
    assert len(result.encounters) >= 1
    assert all((e.idx_a, e.idx_b) == (0, 1) for e in result.encounters)


def test_screen_catalog_boundaries_edge_cases_and_candidate_builder() -> None:
    """Cover t_start/t_end boundaries, N=1, all-pruned, mismatched records, & candidate export."""
    r_meet = np.array([R_EARTH_WGS72 + 500.0, 0.0, 0.0], dtype=np.float64)
    v_a = np.array([0.0, 7.6, 0.0], dtype=np.float64)
    v_b = np.array([0.0, -7.6, 0.0], dtype=np.float64)
    miss = np.array([2.0, 0.0, 0.0], dtype=np.float64)
    t_end_s = 120.0

    # Pair (0, 1) receding at t_start=0; Pair (2, 3) approaching at t_end=120 s (shifted far away)
    far = np.array([0.0, 0.0, 2000.0], dtype=np.float64)
    prop = AnalyticalPropagator(
        [
            LinearOrbit(r0_km=r_meet, v0_kms=v_a),
            LinearOrbit(r0_km=r_meet + miss, v0_kms=v_b),
            LinearOrbit(r0_km=r_meet + far - v_a * t_end_s, v0_kms=v_a),
            LinearOrbit(r0_km=r_meet + far + miss - v_b * t_end_s, v0_kms=v_b),
        ]
    )
    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(seconds=t_end_s),
        coarse_step_s=30.0,
        threshold_km=5.0,
    )
    res = screen_catalog(prop, cfg)
    assert len(res.encounters) == 2
    by_pair = {(e.idx_a, e.idx_b): e for e in res.encounters}
    assert by_pair[(0, 1)].tca_offset_s == pytest.approx(0.0, abs=1e-4)
    assert by_pair[(2, 3)].tca_offset_s == pytest.approx(t_end_s, abs=1e-4)

    # Candidate builder checks stale flagging & provenance fields
    records = [
        _omm(25544, name="PRIMARY", epoch=T0 - timedelta(days=2)),
        _omm(100456, name="STALE-SEC", epoch=T0 - timedelta(days=10)),
        _omm(100457, name="OBJ-C", epoch=T0),
        _omm(100458, name="OBJ-D", epoch=T0),
    ]
    candidates = build_conjunction_candidates(
        res.encounters,
        records,
        cfg,
        catalog_sha256="a" * 64,
        creation_date=T0,
    )
    assert len(candidates) == 2
    c0 = next(c for c in candidates if c.OBJECT1.OBJECT_DESIGNATOR == "25544")
    assert c0.OPERATIONAL_STATUS == "NON_OPERATIONAL_SCREENING_CANDIDATE"
    assert c0.INPUT_CATALOG_SHA256 == "a" * 64
    expected_cfg_sha = cfg.config_sha256()
    assert expected_cfg_sha == c0.CONFIG_SHA256
    assert c0.OBJECT1.STALE_WARNING is False
    assert c0.OBJECT2.STALE_WARNING is True
    assert abs(c0.OBJECT2.ELEMENT_AGE_DAYS - 10.0) <= 1e-6

    # Single-object catalog
    single_prop = SGP4Propagator.from_omm_records([records[0]])
    single_res = screen_catalog(single_prop, cfg, records=[records[0]])
    assert single_res.encounters == []
    assert single_res.stats.total_pairs == 0

    # All-pruned catalog (420 km vs 1200 km)
    low = _omm(25544, mean_motion=15.5)
    high = _omm(100500, mean_motion=13.16)
    pruned_prop = SGP4Propagator.from_omm_records([low, high])
    pruned_res = screen_catalog(pruned_prop, cfg, records=[low, high])
    assert pruned_res.encounters == []
    assert pruned_res.stats.hoots_pairs_pruned == 1
    assert pruned_res.stats.hoots_pairs_surviving == 0

    # Mismatched records length
    with pytest.raises(ValueError, match="does not match"):
        screen_catalog(pruned_prop, cfg, records=[low])


def test_screen_catalog_chunk_hours_matches_unchunked_bit_for_bit() -> None:
    """Overlapping time-window chunking must match unchunked screening with 0 missed hits."""
    records = [
        _omm(
            90001,
            mean_motion=15.5000,
            eccentricity=0.0004,
            inclination=90.0,
            raan=20.0,
            mean_anomaly=15.0,
        ),
        _omm(
            90002,
            mean_motion=15.5002,
            eccentricity=0.0004,
            inclination=90.0,
            raan=200.0,
            mean_anomaly=15.02,
        ),
        _omm(
            90101,
            mean_motion=15.0640,
            eccentricity=0.0002,
            inclination=90.0,
            raan=0.0,
            mean_anomaly=45.0,
        ),
        _omm(
            90102,
            mean_motion=15.06415,
            eccentricity=0.0002,
            inclination=90.0,
            raan=180.0,
            mean_anomaly=45.015,
        ),
    ]
    prop = SGP4Propagator.from_omm_records(records)
    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(hours=6),
        coarse_step_s=30.0,
        threshold_km=5.0,
    )

    full = screen_catalog(prop, cfg, records=records)
    chunked = screen_catalog(prop, cfg, records=records, chunk_hours=2.0)

    assert len(full.encounters) > 0
    assert len(chunked.encounters) == len(full.encounters)
    for e_full, e_chunk in zip(full.encounters, chunked.encounters, strict=True):
        assert (e_full.idx_a, e_full.idx_b) == (e_chunk.idx_a, e_chunk.idx_b)
        assert e_chunk.tca_offset_s == pytest.approx(e_full.tca_offset_s, abs=1e-9)
        assert e_chunk.miss_distance_km == pytest.approx(e_full.miss_distance_km, abs=1e-12)

    with pytest.raises(ValueError, match="chunk_hours"):
        screen_catalog(prop, cfg, records=records, chunk_hours=0.0)


def test_screen_catalog_primary_indices_one_to_many() -> None:
    """1-to-many screening returns the exact subset of encounters involving primary_indices."""
    r_meet = np.array([R_EARTH_WGS72 + 500.0, 0.0, 0.0], dtype=np.float64)
    v_a = np.array([0.0, 7.6, 0.0], dtype=np.float64)
    v_b = np.array([0.0, -7.6, 0.0], dtype=np.float64)
    miss = np.array([1.5, 0.0, 0.0], dtype=np.float64)
    far = np.array([0.0, 0.0, 2000.0], dtype=np.float64)
    t_hit = 60.0

    # Pair (0, 1) meets at t=60s; Pair (2, 3) meets at t=60s far away.
    prop = AnalyticalPropagator(
        [
            LinearOrbit(r0_km=r_meet - v_a * t_hit, v0_kms=v_a),
            LinearOrbit(r0_km=r_meet + miss - v_b * t_hit, v0_kms=v_b),
            LinearOrbit(r0_km=r_meet + far - v_a * t_hit, v0_kms=v_a),
            LinearOrbit(r0_km=r_meet + far + miss - v_b * t_hit, v0_kms=v_b),
        ]
    )
    cfg = ScreeningConfig(
        t_start=T0,
        t_end=T0 + timedelta(seconds=120.0),
        coarse_step_s=30.0,
        threshold_km=5.0,
    )
    all_vs_all = screen_catalog(prop, cfg)
    assert len(all_vs_all.encounters) == 2

    only_obj0 = screen_catalog(prop, cfg, primary_indices=[0])
    assert len(only_obj0.encounters) == 1
    assert (only_obj0.encounters[0].idx_a, only_obj0.encounters[0].idx_b) == (0, 1)
    assert only_obj0.encounters[0].miss_distance_km == pytest.approx(1.5, abs=1e-6)

    with pytest.raises(ValueError, match="out of bounds"):
        screen_catalog(prop, cfg, primary_indices=[99])
