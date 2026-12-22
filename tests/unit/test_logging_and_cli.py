"""Tests for CLI logging configuration and no-print hygiene in library modules."""

import ast
import logging
from pathlib import Path

from typer.testing import CliRunner

from orbitguard import __version__
from orbitguard.cli import app, configure_logging

SRC_DIR = Path(__file__).resolve().parents[2] / "src" / "orbitguard"
runner = CliRunner()


def test_configure_logging_levels() -> None:
    assert configure_logging().level == logging.WARNING
    assert configure_logging(verbose=True).level == logging.INFO
    assert configure_logging(debug=True).level == logging.DEBUG
    assert configure_logging(verbose=True, debug=True).level == logging.DEBUG


def test_cli_version_and_verbosity_flags() -> None:
    result = runner.invoke(app, ["--debug", "version"])
    assert result.exit_code == 0
    assert f"orbitguard {__version__}" in result.stdout


def test_no_print_calls_in_library_modules() -> None:
    for py_file in sorted(SRC_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "print"
            ):
                msg = f"Found forbidden print() call in {py_file.name}:{node.lineno}"
                raise AssertionError(msg)
