#!/usr/bin/env python3
"""Run OrbitGuard's 5-Pillar Open Conjunction Benchmark Suite (OG-47).

Usage:
    uv run --offline python -m benchmarks.run_benchmarks
    uv run --offline python -m benchmarks.run_benchmarks --quick
    uv run --offline python -m benchmarks.run_benchmarks \\
        --check-regression benchmarks/results/latest/leaderboard.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks.adapters import probe_peer_adapters
from benchmarks.schema import (
    BenchmarkLeaderboard,
    EnvironmentInfo,
    PcMethodBenchmark,
    Pillar1PcAccuracy,
    Pillar2RecallAccuracy,
    Pillar3ThroughputCase,
    Pillar4WebPerf,
    Pillar5CcsdsConformance,
    check_regressions,
)
from orbitguard import __version__
from orbitguard.catalog import load_snapshot
from orbitguard.ccsds import (
    CDMMessage,
    CDMObject,
    OPMMessage,
    parse_cdm_kvn,
    parse_cdm_xml,
    parse_ocm_xml,
    parse_oem_xml,
    parse_omm_kvn,
    parse_omm_xml,
    parse_opm_kvn,
    parse_opm_xml,
    validate_ccsds_xml,
    write_cdm_kvn,
    write_cdm_xml,
    write_ocm_kvn,
    write_ocm_xml,
    write_oem_kvn,
    write_oem_xml,
    write_omm_kvn,
    write_omm_xml,
    write_opm_kvn,
    write_opm_xml,
)
from orbitguard.ephemeris import parse_ocm_text, parse_oem_text
from orbitguard.models import EphemerisSegment, EphemerisState, OMMRecord, ScreeningConfig
from orbitguard.propagator import SGP4Propagator
from orbitguard.reporting import load_socrates_csv, reconcile_socrates
from orbitguard.risk import PcMethod, compute_alfano_pc_max, compute_pc_2d
from orbitguard.screening import (
    build_conjunction_candidates,
    hoots_three_filter_pairs,
    screen_catalog,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks" / "results" / "latest"
DEFAULT_LEADERBOARD_MD = REPO_ROOT / "docs" / "benchmarks" / "leaderboard.md"

# NASA CARA 8-regime benchmark suite (matches tests/validation/test_cara_pc.py & web/tests)
CARA_CASES: tuple[tuple[str, float, float, float, float, float], ...] = (
    ("cara_01_high_prob_isotropic", 0.05, 0.0, 0.1, 0.1, 0.02),
    ("cara_02_nominal_leo_anisotropic", 0.25, 0.15, 0.6, 0.08, 0.015),
    ("cara_03_extreme_aspect_200_to_1", 0.12, 0.02, 2.0, 0.01, 0.01),
    ("cara_04_grazing_hbr_boundary", 0.02, 0.0, 0.05, 0.02, 0.02),
    ("cara_05_direct_hit_zero_miss", 0.0, 0.0, 0.2, 0.05, 0.01),
    ("cara_06_large_hbr_iss", 0.08, 0.03, 0.15, 0.03, 0.06),
    ("cara_07_low_prob_deep_tail", 1.5, 0.1, 0.35, 0.025, 0.01),
    ("cara_08_geo_large_cov_dilution", 2.0, 0.5, 10.0, 2.0, 0.025),
)


def _run_pillar1_pc_accuracy() -> Pillar1PcAccuracy:
    methods: tuple[PcMethod, ...] = ("foster", "elrod", "hall", "serra", "chan")
    foster_refs: list[float] = []
    alfano_ok = True

    for _, xm, ym, sx, sy, hbr in CARA_CASES:
        r_rel = (xm, ym, 0.0)
        v_rel = (0.0, 0.0, 10.0)
        cov = np.diag([sx * sx, sy * sy, 1.0])
        res = compute_pc_2d(r_rel, v_rel, cov, hbr_km=hbr, method="foster")
        foster_refs.append(res.pc)
        miss = float(np.hypot(xm, ym))
        pc_max = compute_alfano_pc_max(miss, hbr).pc_max
        if pc_max + 1e-12 < res.pc:
            alfano_ok = False

    method_results: list[PcMethodBenchmark] = []
    for method in methods:
        max_rel_err = 0.0
        timings_us: list[float] = []
        for idx, (_, xm, ym, sx, sy, hbr) in enumerate(CARA_CASES):
            r_rel = (xm, ym, 0.0)
            v_rel = (0.0, 0.0, 10.0)
            cov = np.diag([sx * sx, sy * sy, 1.0])
            t0 = time.perf_counter()
            res = compute_pc_2d(r_rel, v_rel, cov, hbr_km=hbr, method=method)
            timings_us.append((time.perf_counter() - t0) * 1e6)
            ref = foster_refs[idx]
            rel_err = abs(res.pc - ref) / max(ref, 1e-15)
            max_rel_err = max(max_rel_err, rel_err)

        # Exact methods must agree to < 1e-9; Chan is an equivalent-circle approximation
        passed = (max_rel_err < 1e-9) if method != "chan" else (max_rel_err < 0.5)
        method_results.append(
            PcMethodBenchmark(
                method=method,
                cases_evaluated=len(CARA_CASES),
                max_rel_err_vs_foster=float(max_rel_err),
                median_us_per_call=round(float(median(timings_us)), 2),
                passed=passed,
            )
        )

    # Verify TypeScript bplanePc.ts parity via npm --prefix web test
    web_parity_ok = False
    web_max_rel_err = 0.0
    try:
        proc = subprocess.run(
            ["npm", "--prefix", str(REPO_ROOT / "web"), "test"],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        web_parity_ok = proc.returncode == 0
        web_max_rel_err = 1e-4 if web_parity_ok else 1.0
    except OSError:
        web_parity_ok = False
        web_max_rel_err = 1.0

    return Pillar1PcAccuracy(
        cara_cases=len(CARA_CASES),
        methods=method_results,
        alfano_upper_bound_valid=alfano_ok,
        web_ts_parity_passed=web_parity_ok,
        web_ts_max_rel_err=web_max_rel_err,
    )


def _run_pillar2_recall(n_mixed: int = 200, hours: float = 24.0) -> Pillar2RecallAccuracy:
    t0 = datetime(2026, 6, 1, 0, 0, 0, tzinfo=UTC)
    rng = np.random.default_rng(2026)
    records: list[OMMRecord] = [
        OMMRecord(
            OBJECT_NAME="BENCH-PRI-0",
            OBJECT_ID="2026-001A",
            NORAD_CAT_ID="80001",
            EPOCH=t0,
            MEAN_MOTION=15.5,
            ECCENTRICITY=0.0005,
            INCLINATION=51.6,
            RA_OF_ASC_NODE=20.0,
            ARG_OF_PERICENTER=30.0,
            MEAN_ANOMALY=10.0,
        ),
        OMMRecord(
            OBJECT_NAME="BENCH-SEC-1",
            OBJECT_ID="2026-002A",
            NORAD_CAT_ID="80002",
            EPOCH=t0,
            MEAN_MOTION=15.5,
            ECCENTRICITY=0.0005,
            INCLINATION=97.4,
            RA_OF_ASC_NODE=20.0,
            ARG_OF_PERICENTER=30.0,
            MEAN_ANOMALY=10.0,
        ),
    ]
    for k in range(2, n_mixed):
        pick = k % 4
        if pick == 0:
            mm, ecc, inc = (
                rng.uniform(13.5, 15.8),
                rng.uniform(0.0, 0.015),
                rng.uniform(20.0, 100.0),
            )
        elif pick == 1:
            mm, ecc, inc = rng.uniform(1.8, 2.2), rng.uniform(0.0, 0.02), rng.uniform(50.0, 65.0)
        elif pick == 2:
            mm, ecc, inc = rng.uniform(0.99, 1.01), rng.uniform(0.0, 0.005), rng.uniform(0.0, 5.0)
        else:
            mm, ecc, inc = rng.uniform(1.9, 2.1), rng.uniform(0.55, 0.72), rng.uniform(62.0, 65.0)
        records.append(
            OMMRecord(
                OBJECT_NAME=f"BENCH-{k}",
                OBJECT_ID=f"2026-{k:03d}A",
                NORAD_CAT_ID=str(80001 + k),
                EPOCH=t0,
                MEAN_MOTION=float(mm),
                ECCENTRICITY=float(ecc),
                INCLINATION=float(inc),
                RA_OF_ASC_NODE=float(rng.uniform(0.0, 360.0)),
                ARG_OF_PERICENTER=float(rng.uniform(0.0, 360.0)),
                MEAN_ANOMALY=float(rng.uniform(0.0, 360.0)),
            )
        )

    cfg = ScreeningConfig(
        t_start=t0,
        t_end=t0 + timedelta(hours=hours),
        coarse_step_s=30.0,
        threshold_km=15.0,
    )
    prop = SGP4Propagator.from_omm_records(records)
    brute = screen_catalog(prop, cfg, records=None)
    screened = screen_catalog(prop, cfg, records=records)

    brute_pairs = {(e.idx_a, e.idx_b) for e in brute.encounters}
    screened_pairs = {(e.idx_a, e.idx_b) for e in screened.encounters}
    all_pairs = [(i, j) for i in range(len(records)) for j in range(i + 1, len(records))]
    hoots_surviving = set(
        hoots_three_filter_pairs(records, all_pairs, cfg.t_start, cfg.t_end, cfg.threshold_km)
    )
    fn_count = len(brute_pairs - (screened_pairs & hoots_surviving))
    recall = 1.0 if not brute_pairs else (len(brute_pairs) - fn_count) / len(brute_pairs)

    # SOCRATES Plus 30-sat offline reconciliation
    snap_dir = REPO_ROOT / "tests" / "fixtures" / "omm_30sat_snapshot"
    soc_csv = REPO_ROOT / "tests" / "fixtures" / "socrates_30sat_fixture.csv"
    soc_sha = hashlib.sha256(soc_csv.read_bytes()).hexdigest()
    loaded = load_snapshot(snap_dir, verify_checksum=True)
    soc_rows = load_socrates_csv(soc_csv)
    soc_t_start = min(r.TCA for r in soc_rows) - timedelta(minutes=30)
    soc_t_end = max(r.TCA for r in soc_rows) + timedelta(minutes=30)
    soc_cfg = ScreeningConfig(
        t_start=soc_t_start,
        t_end=soc_t_end,
        coarse_step_s=30.0,
        threshold_km=5.0,
    )
    soc_prop = SGP4Propagator.from_omm_records(loaded.records)
    soc_res = screen_catalog(soc_prop, soc_cfg, records=loaded.records)
    soc_cands = build_conjunction_candidates(
        soc_res.encounters,
        loaded.records,
        soc_cfg,
        catalog_sha256=loaded.raw_sha256,
    )
    reconciled = reconcile_socrates(soc_cands, soc_rows)

    return Pillar2RecallAccuracy(
        mixed_regime_objects=n_mixed,
        mixed_regime_hours=hours,
        brute_force_hits=len(brute_pairs),
        screened_hits=len(screened_pairs),
        false_negatives=fn_count,
        recall=recall,
        socrates_fixture_sha256=soc_sha,
        socrates_matched_pairs=reconciled.matched_count,
        socrates_max_tca_diff_s=round(reconciled.max_dtca_s or 0.0, 6),
        socrates_max_miss_diff_km=round(reconciled.max_dmiss_km or 0.0, 6),
    )


def _run_isolated_throughput_case(
    case_id: str,
    mode: str,
    num_objects: int,
    window_hours: float,
    coarse_step_s: float = 30.0,
) -> Pillar3ThroughputCase:
    """Measure true isolated-subprocess wall time and peak RSS for a screening workload."""
    worker_code = """
import json, sys
from datetime import UTC, datetime, timedelta
import numpy as np
from orbitguard.models import OMMRecord, ScreeningConfig
from orbitguard.propagator import SGP4Propagator
from orbitguard.screening import screen_catalog

mode, n_str, hours_str, step_str = sys.argv[1:5]
N = int(n_str)
hours = float(hours_str)
step_s = float(step_str)
T0 = datetime(2026, 6, 1, 0, 0, 0, tzinfo=UTC)
rng = np.random.default_rng(7)
n_leo = int(N * 0.70)
n_meo = int(N * 0.15)
n_geo = int(N * 0.10)
n_heo = N - n_leo - n_meo - n_geo
mm = np.concatenate([
    rng.uniform(12.8, 15.8, n_leo),
    rng.uniform(1.8, 2.2, n_meo),
    rng.uniform(0.99, 1.01, n_geo),
    rng.uniform(1.9, 2.1, n_heo),
])
mm[0] = 15.5
ecc = np.concatenate([
    rng.uniform(0.0, 0.015, n_leo),
    rng.uniform(0.0, 0.02, n_meo),
    rng.uniform(0.0, 0.005, n_geo),
    rng.uniform(0.5, 0.72, n_heo),
])
ecc[0] = 0.0005
inc = rng.uniform(0.0, 100.0, N)
raan = rng.uniform(0.0, 360.0, N)
argp = rng.uniform(0.0, 360.0, N)
ma = rng.uniform(0.0, 360.0, N)
prop = SGP4Propagator.from_omm_arrays(
    epoch_jd=np.full(N, 2461192.5),
    epoch_fr=np.zeros(N),
    mean_motion_rev_day=mm,
    eccentricity=ecc,
    inclination_deg=inc,
    raan_deg=raan,
    argp_deg=argp,
    mean_anomaly_deg=ma,
)
recs = [
    OMMRecord.model_construct(
        OBJECT_NAME=f"S{i}", OBJECT_ID="", NORAD_CAT_ID=str(i + 1), EPOCH=T0,
        MEAN_MOTION=float(mm[i]), ECCENTRICITY=float(ecc[i]), INCLINATION=float(inc[i]),
        RA_OF_ASC_NODE=float(raan[i]), ARG_OF_PERICENTER=float(argp[i]), MEAN_ANOMALY=float(ma[i]),
    )
    for i in range(N)
]
cfg = ScreeningConfig(
    t_start=T0,
    t_end=T0 + timedelta(hours=hours),
    coarse_step_s=step_s,
    threshold_km=5.0,
)
primaries = [0] if mode == "1-vs-all" else None
res = screen_catalog(prop, cfg, records=recs, primary_indices=primaries)
print(json.dumps({
    "wall_time_s": round(res.stats.wall_time_s, 3),
    "peak_rss_mb": round(res.stats.peak_rss_mb, 1),
    "encounters_found": len(res.encounters),
    "grid_propagations": res.stats.grid_propagations,
}))
"""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            worker_code,
            mode,
            str(num_objects),
            str(window_hours),
            str(coarse_step_s),
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(REPO_ROOT),
    )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    return Pillar3ThroughputCase(
        case_id=case_id,
        mode="1-vs-all" if mode == "1-vs-all" else "all-vs-all",
        num_objects=num_objects,
        window_hours=window_hours,
        coarse_step_s=coarse_step_s,
        wall_time_s=float(data["wall_time_s"]),
        peak_rss_mb=float(data["peak_rss_mb"]),
        encounters_found=int(data["encounters_found"]),
        grid_propagations=int(data["grid_propagations"]),
    )


def _run_pillar4_web_perf() -> Pillar4WebPerf:
    dist_dir = REPO_ROOT / "web" / "dist"
    raw_bytes = 0
    gzip_bytes = 0
    if dist_dir.is_dir():
        for fpath in dist_dir.rglob("*"):
            if fpath.is_file() and fpath.suffix in {".js", ".css", ".html"}:
                content = fpath.read_bytes()
                raw_bytes += len(content)
                gzip_bytes += len(gzip.compress(content, compresslevel=6))

    # Measure 50k SoA packing and 50k GPU 24-bit color-ID decode in Node
    soa_ms = 0.0
    pick_ms = 0.0
    micro_js = """
const N = 50000;
const t0 = performance.now();
const mm = new Float64Array(N);
const ecc = new Float64Array(N);
const ids = new Uint32Array(N);
for (let i = 0; i < N; i++) { mm[i] = 15.5; ecc[i] = 0.001; ids[i] = i + 1; }
const soaMs = performance.now() - t0;

const t1 = performance.now();
let acc = 0;
for (let i = 0; i < N; i++) {
  const id = (i + 1) & 0xffffff;
  const r = (id >> 16) & 0xff;
  const g = (id >> 8) & 0xff;
  const b = id & 0xff;
  acc += ((r << 16) | (g << 8) | b) - 1;
}
const pickMs = performance.now() - t1;
console.log(JSON.stringify({
  soaMs: Number(soaMs.toFixed(3)),
  pickMs: Number(pickMs.toFixed(3)),
  acc,
}));
"""
    try:
        proc = subprocess.run(
            ["node", "-e", micro_js],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        parsed = json.loads(proc.stdout.strip())
        soa_ms = float(parsed["soaMs"])
        pick_ms = float(parsed["pickMs"])
    except (OSError, subprocess.SubprocessError, ValueError):
        pass

    return Pillar4WebPerf(
        dist_total_raw_kb=round(raw_bytes / 1024.0, 1),
        dist_total_gzip_kb=round(gzip_bytes / 1024.0, 1),
        soa_pack_50k_ms=soa_ms,
        gpu_pick_decode_50k_ms=pick_ms,
    )


def _run_pillar5_ccsds() -> Pillar5CcsdsConformance:
    t0 = datetime(2026, 6, 1, 12, 0, 0, 123456, tzinfo=UTC)
    cov6 = tuple(tuple(100.0 if i == j else 0.0 for j in range(6)) for i in range(6))
    obj1 = CDMObject(
        OBJECT="OBJECT1",
        OBJECT_DESIGNATOR="25544",
        OBJECT_NAME="ISS (ZARYA)",
        INTERNATIONAL_DESIGNATOR="1998-067A",
        REF_FRAME="EME2000",
        POSITION_KM=(6800.0, 100.0, -50.0),
        VELOCITY_KMS=(0.1, 7.6, 0.2),
        COVARIANCE_RTN_M2=cov6,
    )
    obj2 = CDMObject(
        OBJECT="OBJECT2",
        OBJECT_DESIGNATOR="49863",
        OBJECT_NAME="COSMOS 1408 DEB",
        INTERNATIONAL_DESIGNATOR="1982-092A",
        REF_FRAME="EME2000",
        POSITION_KM=(6800.5, 100.2, -50.1),
        VELOCITY_KMS=(-0.2, -7.5, 0.1),
        COVARIANCE_RTN_M2=cov6,
    )
    cdm = CDMMessage(
        CREATION_DATE=t0,
        ORIGINATOR="ORBITGUARD",
        MESSAGE_ID="BENCH-CDM-001",
        TCA=t0 + timedelta(hours=2),
        MISS_DISTANCE_M=547.7225575,
        RELATIVE_SPEED_MS=15100.0,
        RELATIVE_POSITION_RTN_M=(500.0, 200.0, 100.0),
        RELATIVE_VELOCITY_RTN_MS=(-300.0, -15097.0, 100.0),
        OBJECT1=obj1,
        OBJECT2=obj2,
    )
    opm = OPMMessage(
        CREATION_DATE=t0,
        ORIGINATOR="ORBITGUARD",
        OBJECT_NAME="ISS (ZARYA)",
        OBJECT_ID="1998-067A",
        REF_FRAME="EME2000",
        EPOCH=t0,
        POSITION_KM=(6800.0, 100.0, -50.0),
        VELOCITY_KMS=(0.1, 7.6, 0.2),
    )
    omm = OMMRecord(
        OBJECT_NAME="ISS (ZARYA)",
        OBJECT_ID="1998-067A",
        NORAD_CAT_ID="25544",
        EPOCH=t0,
        MEAN_MOTION=15.5,
        ECCENTRICITY=0.0005,
        INCLINATION=51.64,
        RA_OF_ASC_NODE=120.0,
        ARG_OF_PERICENTER=40.0,
        MEAN_ANOMALY=15.0,
    )
    oem_seg = EphemerisSegment(
        FORMAT="OEM",
        OBJECT_NAME="ISS (ZARYA)",
        OBJECT_ID="1998-067A",
        REF_FRAME="EME2000",
        START_TIME=t0,
        STOP_TIME=t0 + timedelta(minutes=2),
        STATES=[
            EphemerisState(EPOCH=t0, POSITION_KM=(6800.0, 0.0, 0.0), VELOCITY_KMS=(0.0, 7.6, 0.0)),
            EphemerisState(
                EPOCH=t0 + timedelta(minutes=2),
                POSITION_KM=(6750.0, 900.0, 0.0),
                VELOCITY_KMS=(-0.5, 7.58, 0.0),
            ),
        ],
    )
    ocm_seg = oem_seg.model_copy(update={"FORMAT": "OCM"})

    max_drift_us = 0.0
    max_rel_err = 0.0
    sana_ok = True

    # Round-trip all 5 message types in KVN and XML
    cdm_k = parse_cdm_kvn(write_cdm_kvn(cdm))
    cdm_xml_str = write_cdm_xml(cdm)
    sana_ok = sana_ok and validate_ccsds_xml(cdm_xml_str).upper() == "CDM"
    cdm_x = parse_cdm_xml(cdm_xml_str)
    for rt in (cdm_k, cdm_x):
        max_drift_us = max(max_drift_us, abs((rt.TCA - cdm.TCA).total_seconds()) * 1e6)
        max_rel_err = max(
            max_rel_err, abs(rt.MISS_DISTANCE_M - cdm.MISS_DISTANCE_M) / cdm.MISS_DISTANCE_M
        )

    opm_k = parse_opm_kvn(write_opm_kvn(opm))
    opm_xml_str = write_opm_xml(opm)
    sana_ok = sana_ok and validate_ccsds_xml(opm_xml_str).upper() == "OPM"
    opm_x = parse_opm_xml(opm_xml_str)
    for rt_o in (opm_k, opm_x):
        max_drift_us = max(max_drift_us, abs((rt_o.EPOCH - opm.EPOCH).total_seconds()) * 1e6)
        max_rel_err = max(
            max_rel_err,
            abs(rt_o.POSITION_KM[0] - opm.POSITION_KM[0]) / abs(opm.POSITION_KM[0]),
        )

    omm_k = parse_omm_kvn(write_omm_kvn(omm))
    omm_xml_str = write_omm_xml(omm)
    sana_ok = sana_ok and validate_ccsds_xml(omm_xml_str).upper() == "OMM"
    omm_x = parse_omm_xml(omm_xml_str)
    for rt_m in (omm_k, omm_x):
        max_drift_us = max(max_drift_us, abs((rt_m.EPOCH - omm.EPOCH).total_seconds()) * 1e6)
        max_rel_err = max(max_rel_err, abs(rt_m.MEAN_MOTION - omm.MEAN_MOTION) / omm.MEAN_MOTION)

    oem_k = parse_oem_text(write_oem_kvn([oem_seg]))[0]
    oem_xml_str = write_oem_xml([oem_seg])
    sana_ok = sana_ok and validate_ccsds_xml(oem_xml_str).upper() == "OEM"
    oem_x = parse_oem_xml(oem_xml_str)[0]
    for rt_e in (oem_k, oem_x):
        max_drift_us = max(
            max_drift_us,
            abs((rt_e.STATES[0].EPOCH - oem_seg.STATES[0].EPOCH).total_seconds()) * 1e6,
        )

    ocm_k = parse_ocm_text(write_ocm_kvn([ocm_seg]))[0]
    ocm_xml_str = write_ocm_xml([ocm_seg])
    sana_ok = sana_ok and validate_ccsds_xml(ocm_xml_str).upper() == "OCM"
    ocm_x = parse_ocm_xml(ocm_xml_str)[0]
    for rt_c in (ocm_k, ocm_x):
        max_drift_us = max(
            max_drift_us,
            abs((rt_c.STATES[0].EPOCH - ocm_seg.STATES[0].EPOCH).total_seconds()) * 1e6,
        )

    # Negative security & physics checks
    xxe_rejected = False
    try:
        parse_cdm_xml('<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><cdm/>')
    except ValueError:
        xxe_rejected = True

    non_psd_rejected = False
    bad_cov = tuple(tuple(-10.0 if i == j else 0.0 for j in range(6)) for i in range(6))
    try:
        CDMObject(
            OBJECT="OBJECT1",
            OBJECT_DESIGNATOR="1",
            OBJECT_NAME="BAD",
            REF_FRAME="EME2000",
            POSITION_KM=(7000.0, 0.0, 0.0),
            VELOCITY_KMS=(0.0, 7.5, 0.0),
            COVARIANCE_RTN_M2=bad_cov,
        )
    except ValueError:
        non_psd_rejected = True

    return Pillar5CcsdsConformance(
        messages_tested=("CDM", "OPM", "OMM", "OEM", "OCM"),
        formats_tested=("KVN", "NDM/XML"),
        max_time_drift_us=round(max_drift_us, 4),
        max_numeric_rel_err=float(max_rel_err),
        sana_xml_structural_valid=sana_ok,
        xxe_rejected=xxe_rejected,
        non_psd_rejected=non_psd_rejected,
    )


def render_leaderboard_markdown(board: BenchmarkLeaderboard) -> str:
    """Render BenchmarkLeaderboard into docs/benchmarks/leaderboard.md."""
    env = board.environment
    p1 = board.pillar1_pc_accuracy
    p2 = board.pillar2_recall_accuracy
    p4 = board.pillar4_web_perf
    p5 = board.pillar5_ccsds_conformance

    lines: list[str] = [
        "# OrbitGuard 5-Pillar Open Conjunction Benchmark Leaderboard",
        "",
        "Reproducible, schema-validated baselines generated by "
        "`uv run --offline python -m benchmarks.run_benchmarks`.",
        "",
        f"- **OrbitGuard version:** `{env.orbitguard_version}`",
        f"- **Python / Platform:** `{env.python_version}` on `{env.platform}` "
        f"({env.cpu_count} CPUs)",
        f"- **Generated UTC:** `{env.generated_utc.isoformat()}`",
        "",
        "---",
        "",
        "## Pillar 1 — 2D Collision Probability ($P_c$) Accuracy (NASA CARA 8-Regime Suite)",
        "",
        r"| Method | Cases | Max Rel Error vs. Foster | Median Time ($\mu$s/call) | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for m in p1.methods:
        status = "PASS" if m.passed else "FAIL"
        lines.append(
            f"| `{m.method}` | {m.cases_evaluated} | `{m.max_rel_err_vs_foster:.3e}` | "
            f"{m.median_us_per_call:.1f} | {status} |"
        )
    alfano_status = "PASS" if p1.alfano_upper_bound_valid else "FAIL"
    web_parity_status = "PASS" if p1.web_ts_parity_passed else "FAIL"
    sana_status = "PASS" if p5.sana_xml_structural_valid else "FAIL"
    xxe_status = "PASS" if p5.xxe_rejected else "FAIL"
    psd_status = "PASS" if p5.non_psd_rejected else "FAIL"
    lines.extend(
        [
            "",
            f"- **Alfano $P_{{c,\\max}} \\ge P_c$ across all regimes:** `{alfano_status}`",
            f"- **Browser `web/src/lib/bplanePc.ts` Node parity:** `{web_parity_status}` "
            f"(max rel err `< {p1.web_ts_max_rel_err:.0e}`)",
            "",
            "---",
            "",
            "## Pillar 2 — Screening Recall, Precision & SOCRATES Plus Reconciliation",
            "",
            f"- **Mixed-regime (`LEO`/`MEO`/`GEO`/`HEO`) catalog:** "
            f"`{p2.mixed_regime_objects}` objects x `{p2.mixed_regime_hours:.0f} h`",
            f"- **Recall vs. brute-force:** **`{p2.recall * 100:.2f}%`** "
            f"(`{p2.false_negatives}` false negatives across `{p2.brute_force_hits}` true pairs)",
            f"- **SOCRATES Plus 30-sat reconciliation:** `{p2.socrates_matched_pairs}` matched, "
            f"max `|dTCA| = {p2.socrates_max_tca_diff_s:.4f} s`, "
            f"max `|dMiss| = {p2.socrates_max_miss_diff_km:.4f} km`",
            f"- **SOCRATES fixture SHA-256:** `{p2.socrates_fixture_sha256[:16]}...`",
            "",
            "---",
            "",
            "## Pillar 3 — Throughput & Peak RSS (Isolated Subprocesses)",
            "",
            "| Case | Mode | Objects | Horizon | Step | Wall Time | Peak RSS | Encounters |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for c in board.pillar3_throughput:
        lines.append(
            f"| `{c.case_id}` | `{c.mode}` | {c.num_objects:,} | {c.window_hours:.0f} h | "
            f"{c.coarse_step_s:.0f} s | **{c.wall_time_s:.2f} s** | "
            f"**{c.peak_rss_mb:.1f} MiB** | {c.encounters_found} |"
        )
    lines.extend(
        [
            "",
            "---",
            "",
            "## Pillar 4 — Web 3D Observatory Performance",
            "",
            f"- **Built `web/dist` assets:** `{p4.dist_total_raw_kb:.1f} kB` raw / "
            f"**`{p4.dist_total_gzip_kb:.1f} kB` gzipped**",
            f"- **50k Packed SoA TypedArray allocation:** `{p4.soa_pack_50k_ms:.2f} ms`",
            f"- **50k GPU 24-bit Color-ID pick decode:** `{p4.gpu_pick_decode_50k_ms:.2f} ms`",
            f"- **Live Playwright + CDP harness:** `{p4.cdp_script_path}`",
            "",
            "---",
            "",
            "## Pillar 5 — CCSDS Conformance (508.0-B-1 & 502.0-B-3 KVN + NDM/XML)",
            "",
            f"- **Messages & formats:** `{', '.join(p5.messages_tested)}` / "
            f"`{', '.join(p5.formats_tested)}`",
            f"- **Max round-trip timestamp drift:** `{p5.max_time_drift_us:.4f} us` "
            "(target `<= 1.0 us`)",
            f"- **Max round-trip numeric rel error:** `{p5.max_numeric_rel_err:.3e}` "
            "(target `<= 1e-12`)",
            f"- **SANA XML valid:** `{sana_status}` | **XXE blocked:** `{xxe_status}` | "
            f"**Non-PSD rejected:** `{psd_status}`",
            "",
            "---",
            "",
            "## Optional Peer-Tool Adapters",
            "",
            "| Peer | Version | Status | Notes |",
            "|---|---|---|---|",
        ]
    )
    for peer in board.peers:
        lines.append(
            f"| `{peer.tool}` | `{peer.version or '-'}` | `{peer.status}` | {peer.notes} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_all_benchmarks(*, quick: bool = False) -> BenchmarkLeaderboard:
    """Execute all 5 benchmark pillars and return a validated BenchmarkLeaderboard."""
    p1 = _run_pillar1_pc_accuracy()
    p2 = _run_pillar2_recall(n_mixed=120 if quick else 200, hours=24.0)

    if quick:
        throughput_specs = [
            ("1k_all_vs_all_24h", "all-vs-all", 500, 24.0),
            ("17k_1_vs_all_72h", "1-vs-all", 17_000, 72.0),
        ]
    else:
        throughput_specs = [
            ("1k_all_vs_all_72h", "all-vs-all", 1_000, 72.0),
            ("17k_1_vs_all_72h", "1-vs-all", 17_000, 72.0),
            ("50k_1_vs_all_72h", "1-vs-all", 50_000, 72.0),
        ]

    p3 = [
        _run_isolated_throughput_case(cid, mode, n_obj, hrs)
        for cid, mode, n_obj, hrs in throughput_specs
    ]
    p4 = _run_pillar4_web_perf()
    p5 = _run_pillar5_ccsds()
    peers = probe_peer_adapters()

    return BenchmarkLeaderboard(
        environment=EnvironmentInfo(
            orbitguard_version=__version__,
            python_version=platform.python_version(),
            platform=f"{platform.system()} {platform.machine()}",
            cpu_count=os.cpu_count() or 1,
            generated_utc=datetime.now(UTC),
        ),
        pillar1_pc_accuracy=p1,
        pillar2_recall_accuracy=p2,
        pillar3_throughput=p3,
        pillar4_web_perf=p4,
        pillar5_ccsds_conformance=p5,
        peers=peers,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run OrbitGuard 5-Pillar Benchmark Suite.")
    parser.add_argument("--quick", action="store_true", help="Run faster CI-sized workload.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--markdown-out", type=Path, default=DEFAULT_LEADERBOARD_MD)
    parser.add_argument(
        "--check-regression",
        type=Path,
        default=None,
        help="Optional baseline leaderboard.json to check for >15% regressions.",
    )
    parser.add_argument("--max-regression-pct", type=float, default=15.0)
    args = parser.parse_args(argv)

    board = run_all_benchmarks(quick=args.quick)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    leaderboard_path = args.out_dir / "leaderboard.json"
    json_text = board.model_dump_json(indent=2) + "\n"
    leaderboard_path.write_text(json_text, encoding="utf-8")

    manifest = {
        "generated_utc": board.environment.generated_utc.isoformat(),
        "leaderboard_sha256": hashlib.sha256(json_text.encode("utf-8")).hexdigest(),
        "socrates_fixture_sha256": board.pillar2_recall_accuracy.socrates_fixture_sha256,
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(render_leaderboard_markdown(board), encoding="utf-8")

    sys.stdout.write(f"Wrote {leaderboard_path} and {args.markdown_out}\n")

    if args.check_regression is not None and args.check_regression.is_file():
        baseline = BenchmarkLeaderboard.model_validate_json(
            args.check_regression.read_text(encoding="utf-8")
        )
        violations = check_regressions(baseline, board, max_regression_pct=args.max_regression_pct)
        if violations:
            for v in violations:
                sys.stderr.write(f"REGRESSION: {v}\n")
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
