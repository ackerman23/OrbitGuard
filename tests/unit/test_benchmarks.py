"""Unit tests for OG-47: 5-pillar benchmark schema, leaderboard, and regression gate."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.adapters import probe_peer_adapters
from benchmarks.run_benchmarks import (
    _run_pillar1_pc_accuracy,
    _run_pillar5_ccsds,
    render_leaderboard_markdown,
)
from benchmarks.schema import (
    BenchmarkLeaderboard,
    check_regressions,
    render_benchmark_schema,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_committed_benchmark_schema_and_leaderboard_are_valid() -> None:
    schema_path = REPO_ROOT / "schemas" / "benchmark_result_v1.schema.json"
    assert schema_path.is_file()
    assert schema_path.read_text(encoding="utf-8") == render_benchmark_schema()

    lb_path = REPO_ROOT / "benchmarks" / "results" / "latest" / "leaderboard.json"
    assert lb_path.is_file()
    board = BenchmarkLeaderboard.model_validate_json(lb_path.read_text(encoding="utf-8"))
    assert board.schema_version == "orbitguard-benchmark-v1"
    assert board.pillar1_pc_accuracy.alfano_upper_bound_valid is True
    assert board.pillar2_recall_accuracy.false_negatives == 0
    assert board.pillar2_recall_accuracy.recall == 1.0
    assert board.pillar5_ccsds_conformance.sana_xml_structural_valid is True
    assert board.pillar5_ccsds_conformance.xxe_rejected is True
    assert board.pillar5_ccsds_conformance.non_psd_rejected is True

    manifest_path = REPO_ROOT / "benchmarks" / "results" / "latest" / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["leaderboard_sha256"]) == 64

    md = render_leaderboard_markdown(board)
    assert "Pillar 1" in md and "Pillar 5" in md


def test_regression_gate_flags_over_15_percent_wall_or_rss() -> None:
    lb_path = REPO_ROOT / "benchmarks" / "results" / "latest" / "leaderboard.json"
    baseline = BenchmarkLeaderboard.model_validate_json(lb_path.read_text(encoding="utf-8"))
    assert check_regressions(baseline, baseline, max_regression_pct=15.0) == []

    # Simulate a +25% wall-time regression on case 0
    regressed_cases = list(baseline.pillar3_throughput)
    first = regressed_cases[0]
    regressed_cases[0] = first.model_copy(update={"wall_time_s": first.wall_time_s * 1.25})
    regressed = baseline.model_copy(update={"pillar3_throughput": regressed_cases})
    violations = check_regressions(baseline, regressed, max_regression_pct=15.0)
    assert len(violations) == 1
    assert "wall_time_s" in violations[0]

    # Cross-platform runs (e.g., Linux x86_64 CI vs Darwin arm64 baseline) skip wall-time gate
    cross_env = baseline.environment.model_copy(update={"platform": "Linux x86_64"})
    cross_platform = regressed.model_copy(update={"environment": cross_env})
    assert check_regressions(baseline, cross_platform, max_regression_pct=15.0) == []


def test_pillar1_pillar5_and_peer_probes_run_offline() -> None:
    p1 = _run_pillar1_pc_accuracy()
    assert all(m.passed for m in p1.methods)
    p5 = _run_pillar5_ccsds()
    assert p5.max_time_drift_us <= 1.0
    assert p5.max_numeric_rel_err <= 1e-12
    peers = probe_peer_adapters()
    assert len(peers) >= 4
