#!/usr/bin/env python3
"""Export canonical JSON Schema(s) from OrbitGuard's Pydantic v2 report models.

Usage:
    uv run python scripts/export_schemas.py          # write schemas/orbitguard_report_v1...
    uv run python scripts/export_schemas.py --check  # fail with exit code 1 if schema drifted
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks.schema import render_benchmark_schema  # noqa: E402

from orbitguard.reporting import ScreeningReport  # noqa: E402

DEFAULT_SCHEMA_PATH = Path("schemas/orbitguard_report_v1.schema.json")
DEFAULT_BENCHMARK_SCHEMA_PATH = Path("schemas/benchmark_result_v1.schema.json")


def render_report_schema() -> str:
    """Return canonical, deterministically formatted JSON Schema for ScreeningReport."""
    schema = ScreeningReport.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "https://orbitguard.dev/schemas/orbitguard-report-v1.schema.json"
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export or verify OrbitGuard JSON Schemas.")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_SCHEMA_PATH,
        help="Destination path for the report JSON Schema.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check that the committed schema matches live Pydantic models without writing.",
    )
    args = parser.parse_args(argv)
    rendered = render_report_schema()
    rendered_bench = render_benchmark_schema()
    bench_out = args.out.parent / DEFAULT_BENCHMARK_SCHEMA_PATH.name

    if args.check:
        for target_path, expected in ((args.out, rendered), (bench_out, rendered_bench)):
            if not target_path.is_file():
                sys.stderr.write(f"Schema file missing: {target_path}\n")
                return 1
            existing = target_path.read_text(encoding="utf-8")
            if existing != expected:
                sys.stderr.write(
                    f"Schema drift detected in {target_path}. "
                    "Run `uv run python scripts/export_schemas.py`.\n"
                )
                return 1
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    bench_out.write_text(rendered_bench, encoding="utf-8")
    sys.stdout.write(f"Wrote {args.out} and {bench_out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
