"""Pydantic v2 schema and regression gate for OrbitGuard's 5-Pillar Benchmark Leaderboard."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class EnvironmentInfo(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    orbitguard_version: str
    python_version: str
    platform: str
    cpu_count: int = Field(ge=1)
    generated_utc: datetime


class PcMethodBenchmark(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    method: str
    cases_evaluated: int = Field(ge=1)
    max_rel_err_vs_foster: float = Field(ge=0.0)
    median_us_per_call: float = Field(ge=0.0)
    passed: bool


class Pillar1PcAccuracy(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    cara_cases: int = Field(ge=1)
    methods: list[PcMethodBenchmark]
    alfano_upper_bound_valid: bool
    web_ts_parity_passed: bool
    web_ts_max_rel_err: float = Field(ge=0.0)


class Pillar2RecallAccuracy(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    mixed_regime_objects: int = Field(ge=1)
    mixed_regime_hours: float = Field(gt=0.0)
    brute_force_hits: int = Field(ge=0)
    screened_hits: int = Field(ge=0)
    false_negatives: int = Field(ge=0)
    recall: float = Field(ge=0.0, le=1.0)
    socrates_fixture_sha256: str = Field(min_length=64, max_length=64)
    socrates_matched_pairs: int = Field(ge=0)
    socrates_max_tca_diff_s: float = Field(ge=0.0)
    socrates_max_miss_diff_km: float = Field(ge=0.0)


class Pillar3ThroughputCase(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    case_id: str
    mode: Literal["1-vs-all", "all-vs-all"]
    num_objects: int = Field(ge=1)
    window_hours: float = Field(gt=0.0)
    coarse_step_s: float = Field(gt=0.0)
    wall_time_s: float = Field(ge=0.0)
    peak_rss_mb: float = Field(ge=0.0)
    encounters_found: int = Field(ge=0)
    grid_propagations: int = Field(ge=0)


class Pillar4WebPerf(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    dist_total_raw_kb: float = Field(ge=0.0)
    dist_total_gzip_kb: float = Field(ge=0.0)
    soa_pack_50k_ms: float = Field(ge=0.0)
    gpu_pick_decode_50k_ms: float = Field(ge=0.0)
    cdp_script_path: str = "benchmarks/web_cdp_bench.mjs"


class Pillar5CcsdsConformance(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    messages_tested: tuple[str, ...]
    formats_tested: tuple[str, ...]
    max_time_drift_us: float = Field(ge=0.0)
    max_numeric_rel_err: float = Field(ge=0.0)
    sana_xml_structural_valid: bool
    xxe_rejected: bool
    non_psd_rejected: bool


class PeerComparisonEntry(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    tool: str
    version: str | None = None
    status: Literal["benchmarked", "not_installed", "error"]
    notes: str = ""
    metric_wall_s: float | None = None


class BenchmarkLeaderboard(BaseModel):
    """Canonical schema for benchmarks/results/latest/leaderboard.json."""

    model_config = ConfigDict(allow_inf_nan=False)

    schema_version: Literal["orbitguard-benchmark-v1"] = "orbitguard-benchmark-v1"
    environment: EnvironmentInfo
    pillar1_pc_accuracy: Pillar1PcAccuracy
    pillar2_recall_accuracy: Pillar2RecallAccuracy
    pillar3_throughput: list[Pillar3ThroughputCase]
    pillar4_web_perf: Pillar4WebPerf
    pillar5_ccsds_conformance: Pillar5CcsdsConformance
    peers: list[PeerComparisonEntry]


def render_benchmark_schema() -> str:
    """Return deterministic JSON Schema for BenchmarkLeaderboard."""
    schema = BenchmarkLeaderboard.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "https://orbitguard.dev/schemas/benchmark-result-v1.schema.json"
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


def check_regressions(
    baseline: BenchmarkLeaderboard,
    current: BenchmarkLeaderboard,
    *,
    max_regression_pct: float = 15.0,
) -> list[str]:
    """Compare Pillar 3 wall-time (same platform) and peak RSS against baseline."""
    base_by_id = {c.case_id: c for c in baseline.pillar3_throughput}
    violations: list[str] = []
    limit = 1.0 + max_regression_pct / 100.0
    same_platform = baseline.environment.platform == current.environment.platform

    for cur in current.pillar3_throughput:
        ref = base_by_id.get(cur.case_id)
        if ref is None:
            continue
        if same_platform and ref.wall_time_s > 0.05 and cur.wall_time_s > ref.wall_time_s * limit:
            pct = ((cur.wall_time_s - ref.wall_time_s) / ref.wall_time_s) * 100.0
            violations.append(
                f"{cur.case_id}: wall_time_s regressed by +{pct:.1f}% "
                f"({ref.wall_time_s:.2f}s -> {cur.wall_time_s:.2f}s, "
                f"limit +{max_regression_pct:.0f}%)"
            )
        if ref.peak_rss_mb > 10.0 and cur.peak_rss_mb > ref.peak_rss_mb * limit:
            pct = ((cur.peak_rss_mb - ref.peak_rss_mb) / ref.peak_rss_mb) * 100.0
            violations.append(
                f"{cur.case_id}: peak_rss_mb regressed by +{pct:.1f}% "
                f"({ref.peak_rss_mb:.1f} MiB -> {cur.peak_rss_mb:.1f} MiB, "
                f"limit +{max_regression_pct:.0f}%)"
            )
    return violations
