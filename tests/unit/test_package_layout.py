"""Smoke and import-boundary tests for the ORBITGUARD package layout."""

import ast
from pathlib import Path

import orbitguard

SRC_DIR = Path(__file__).resolve().parents[2] / "src" / "orbitguard"
FORBIDDEN_CORE_IMPORTS = {
    "requests",
    "requests_cache",
    "plotly",
    "typer",
    "pandas",
    "polars",
    "pyarrow",
    "duckdb",
    "psycopg",
    "mcp",
    "anywidget",
    "traitlets",
    "fastapi",
    "uvicorn",
}
CORE_ISOLATED_MODULES = (
    "frames.py",
    "ccsds.py",
    "propagator.py",
    "screening.py",
    "risk.py",
    "maneuver.py",
    "numerical.py",
    "ephemeris.py",
    "models.py",
    "events.py",
    "archive.py",
    "mcp_server.py",
    "widget.py",
)


def _imported_top_level_modules(file_path: Path) -> set[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    return modules


def test_package_version() -> None:
    assert isinstance(orbitguard.__version__, str)
    assert orbitguard.__version__ != ""


def test_core_modules_have_no_io_or_ui_imports() -> None:
    for module_name in CORE_ISOLATED_MODULES:
        imports = _imported_top_level_modules(SRC_DIR / module_name)
        overlap = imports & FORBIDDEN_CORE_IMPORTS
        assert not overlap, f"{module_name} must not import {sorted(overlap)}"
    for module_name in ("frames.py", "ccsds.py", "screening.py", "risk.py", "events.py"):
        assert "sgp4" not in _imported_top_level_modules(SRC_DIR / module_name)
