#!/usr/bin/env python3
"""Reproducible laptop-scale performance & memory benchmark for OrbitGuard (OG-16).

Measures wall-clock time, Python heap peak (tracemalloc), process peak RSS,
Hoots pruning ratio, and optional cProfile hotspots for N = 200 (24 h, 7 d)
and stretch N = 1,000 LEO catalogs at dt = 30 s.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import platform
import pstats
import resource
import subprocess
import sys
import time
import tracemalloc
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from orbitguard.models import OMMRecord, ScreeningConfig
from orbitguard.propagator import SGP4Propagator
from orbitguard.screening import screen_catalog

BASE_EPOCH = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
DEFAULT_SCENARIOS: tuple[tuple[int, float], ...] = (
    (200, 24.0),
    (200, 168.0),
    (1000, 24.0),
    (1000, 168.0),
)


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Single scenario performance and memory measurement."""

    num_objects: int
    hours: float
    coarse_step_s: float
    threshold_km: float
    chunk_hours: float | None
    num_epochs: int
    total_pairs: int
    hoots_pruned_pct: float
    coarse_brackets: int
    refined_encounters: int
    total_propagations: int
    wall_time_s: float
    tracemalloc_peak_mb: float | None
    peak_rss_mb: float
    target_wall_s: float | None
    target_rss_mb: float | None
    passed_targets: bool


def generate_synthetic_leo_catalog(num_objects: int, *, seed: int = 42) -> list[OMMRecord]:
    """Generate a deterministic, multi-shell LEO OMM catalog for benchmarking."""
    rng = np.random.default_rng(seed)
    # Realistic LEO shell mean motions (rev/day) and inclination ranges (deg):
    # ~420 km ISS/station, ~540 km constellation, ~780 km SSO, ~1200 km upper LEO
    shells = (
        (15.42, 15.60, 40.0, 55.0, 0.15),
        (14.95, 15.18, 52.0, 56.0, 0.40),
        (14.20, 14.48, 86.0, 99.0, 0.25),
        (12.60, 13.30, 80.0, 90.0, 0.20),
    )
    weights = np.array([s[4] for s in shells], dtype=np.float64)
    shell_indices = rng.choice(len(shells), size=num_objects, p=weights)

    records: list[OMMRecord] = []
    for idx in range(num_objects):
        mm_lo, mm_hi, inc_lo, inc_hi, _ = shells[int(shell_indices[idx])]
        norad_id = 100001 + idx
        records.append(
            OMMRecord.model_validate(
                {
                    "OBJECT_NAME": f"BENCH-LEO-{norad_id}",
                    "OBJECT_ID": f"2026-{idx % 999 + 1:03d}A",
                    "NORAD_CAT_ID": norad_id,
                    "EPOCH": BASE_EPOCH.isoformat(),
                    "MEAN_MOTION": float(rng.uniform(mm_lo, mm_hi)),
                    "ECCENTRICITY": float(rng.uniform(0.0001, 0.008)),
                    "INCLINATION": float(rng.uniform(inc_lo, inc_hi)),
                    "RA_OF_ASC_NODE": float(rng.uniform(0.0, 360.0)),
                    "ARG_OF_PERICENTER": float(rng.uniform(0.0, 360.0)),
                    "MEAN_ANOMALY": float(rng.uniform(0.0, 360.0)),
                    "BSTAR": float(rng.uniform(0.00005, 0.00025)),
                }
            )
        )
    return records


def _process_peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def _scenario_targets(num_objects: int, hours: float) -> tuple[float | None, float | None]:
    if num_objects == 200 and hours <= 24.0:
        return 2.0, 512.0
    if num_objects == 200 and hours <= 168.0:
        return 15.0, 512.0
    if num_objects >= 1000:
        return None, 512.0
    return None, 512.0


def run_single_benchmark(
    num_objects: int,
    hours: float,
    *,
    coarse_step_s: float = 30.0,
    threshold_km: float = 5.0,
    chunk_hours: float | None = None,
    seed: int = 42,
    enable_tracemalloc: bool = False,
    enable_profile: bool = False,
    profile_top: int = 15,
) -> tuple[BenchmarkResult, str | None]:
    """Execute one screening benchmark and return metrics plus optional cProfile report.

    Wall-clock time and peak RSS are measured in a clean, uninstrumented pass so
    tracemalloc/cProfile overhead never distorts production latency numbers.
    """
    records = generate_synthetic_leo_catalog(num_objects, seed=seed)
    prop = SGP4Propagator.from_omm_records(records)
    cfg = ScreeningConfig(
        t_start=BASE_EPOCH,
        t_end=BASE_EPOCH + timedelta(hours=hours),
        coarse_step_s=coarse_step_s,
        threshold_km=threshold_km,
    )

    t0 = time.perf_counter()
    result = screen_catalog(prop, cfg, records=records, chunk_hours=chunk_hours)
    wall_s = time.perf_counter() - t0
    peak_rss_mb = _process_peak_rss_mb()

    peak_tracemalloc_mb: float | None = None
    if enable_tracemalloc:
        tracemalloc.start()
        screen_catalog(prop, cfg, records=records, chunk_hours=chunk_hours)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_tracemalloc_mb = round(peak_bytes / (1024.0 * 1024.0), 2)

    profile_text: str | None = None
    if enable_profile:
        profiler = cProfile.Profile()
        profiler.enable()
        screen_catalog(prop, cfg, records=records, chunk_hours=chunk_hours)
        profiler.disable()
        buf = io.StringIO()
        pstats.Stats(profiler, stream=buf).sort_stats("cumulative").print_stats(profile_top)
        profile_text = buf.getvalue()

    stats = result.stats
    prune_pct = 100.0 * stats.hoots_pairs_pruned / stats.total_pairs if stats.total_pairs else 0.0

    target_wall_s, target_rss_mb = _scenario_targets(num_objects, hours)
    passed = True
    if target_wall_s is not None and wall_s > target_wall_s:
        passed = False
    if target_rss_mb is not None and peak_rss_mb >= target_rss_mb:
        passed = False

    bench = BenchmarkResult(
        num_objects=num_objects,
        hours=hours,
        coarse_step_s=coarse_step_s,
        threshold_km=threshold_km,
        chunk_hours=chunk_hours,
        num_epochs=stats.num_epochs,
        total_pairs=stats.total_pairs,
        hoots_pruned_pct=round(prune_pct, 2),
        coarse_brackets=stats.coarse_candidate_intervals,
        refined_encounters=stats.refined_encounters,
        total_propagations=stats.total_propagations,
        wall_time_s=round(wall_s, 4),
        tracemalloc_peak_mb=peak_tracemalloc_mb,
        peak_rss_mb=round(peak_rss_mb, 2),
        target_wall_s=target_wall_s,
        target_rss_mb=target_rss_mb,
        passed_targets=passed,
    )
    return bench, profile_text


def _parse_scenario(spec: str) -> tuple[int, float]:
    parts = spec.split(":")
    if len(parts) != 2:
        msg = f"Invalid scenario {spec!r}; expected 'N:HOURS' (e.g. '200:168')."
        raise ValueError(msg)
    return int(parts[0]), float(parts[1])


def _format_markdown_table(results: list[BenchmarkResult]) -> str:
    header = (
        "| Objects (N) | Window (h) | Chunk (h) | Epochs | Hoots Pruned | "
        "Encounters | Wall Time (s) | Py Peak (MiB) | Peak RSS (MiB) | Target |"
    )
    sep = "|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"
    lines = [header, sep]
    for r in results:
        chunk_str = f"{r.chunk_hours:g}" if r.chunk_hours is not None else "none"
        tm_str = f"{r.tracemalloc_peak_mb:.1f}" if r.tracemalloc_peak_mb is not None else "n/a"
        status = "PASS" if r.passed_targets else "FAIL"
        lines.append(
            f"| {r.num_objects} | {r.hours:g} | {chunk_str} | {r.num_epochs:,} | "
            f"{r.hoots_pruned_pct:.1f}% | {r.refined_encounters} | "
            f"{r.wall_time_s:.3f} | {tm_str} | "
            f"{r.peak_rss_mb:.1f} | {status} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="OrbitGuard laptop-scale performance benchmark.")
    parser.add_argument(
        "--scenario",
        action="append",
        help="Scenario as N:HOURS (repeatable). Defaults to 200:24, 200:168, 1000:24, 1000:168.",
    )
    parser.add_argument("--step", type=float, default=30.0, help="Coarse step dt in seconds.")
    parser.add_argument("--threshold", type=float, default=5.0, help="Threshold in km.")
    parser.add_argument(
        "--chunk-hours",
        type=float,
        default=None,
        help="Optional time-window chunk size in hours for low-RAM screening.",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for synthetic LEO catalog.")
    parser.add_argument(
        "--tracemalloc",
        action="store_true",
        help="Run a secondary tracemalloc pass to record Python heap peak (MiB).",
    )
    parser.add_argument("--profile", action="store_true", help="Print cProfile top hotspots.")
    parser.add_argument("--profile-top", type=int, default=15, help="Number of cProfile lines.")
    parser.add_argument(
        "--isolate",
        action="store_true",
        help="Run each scenario in a fresh subprocess for isolated peak RSS measurement.",
    )
    parser.add_argument("--single-json", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--out-json", type=Path, default=None, help="Write JSON results to file.")
    args = parser.parse_args()

    scenarios = (
        tuple(_parse_scenario(s) for s in args.scenario) if args.scenario else DEFAULT_SCENARIOS
    )

    if args.single_json:
        n_obj, hours = scenarios[0]
        bench, prof = run_single_benchmark(
            n_obj,
            hours,
            coarse_step_s=args.step,
            threshold_km=args.threshold,
            chunk_hours=args.chunk_hours,
            seed=args.seed,
            enable_tracemalloc=args.tracemalloc,
            enable_profile=args.profile,
            profile_top=args.profile_top,
        )
        print(json.dumps({"result": asdict(bench), "profile": prof}))
        return 0

    results: list[BenchmarkResult] = []
    profiles: list[tuple[tuple[int, float], str]] = []

    for n_obj, hours in scenarios:
        if args.isolate:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--scenario",
                f"{n_obj}:{hours}",
                "--step",
                str(args.step),
                "--threshold",
                str(args.threshold),
                "--seed",
                str(args.seed),
                "--single-json",
            ]
            if args.chunk_hours is not None:
                cmd.extend(["--chunk-hours", str(args.chunk_hours)])
            if args.tracemalloc:
                cmd.append("--tracemalloc")
            if args.profile:
                cmd.extend(["--profile", "--profile-top", str(args.profile_top)])
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            payload = json.loads(proc.stdout)
            results.append(BenchmarkResult(**payload["result"]))
            if payload["profile"]:
                profiles.append(((n_obj, hours), payload["profile"]))
        else:
            bench, prof = run_single_benchmark(
                n_obj,
                hours,
                coarse_step_s=args.step,
                threshold_km=args.threshold,
                chunk_hours=args.chunk_hours,
                seed=args.seed,
                enable_tracemalloc=args.tracemalloc,
                enable_profile=args.profile,
                profile_top=args.profile_top,
            )
            results.append(bench)
            if prof:
                profiles.append(((n_obj, hours), prof))

    print(f"Platform: {platform.platform()} | Python {platform.python_version()}")
    print(_format_markdown_table(results))

    for (n_obj, hours), prof_text in profiles:
        print(f"\n--- cProfile top {args.profile_top} (N={n_obj}, {hours:g}h) ---")
        print(prof_text)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(
                {
                    "platform": platform.platform(),
                    "python_version": platform.python_version(),
                    "results": [asdict(r) for r in results],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"\nSaved JSON benchmark results to {args.out_json}")

    return 0 if all(r.passed_targets for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
