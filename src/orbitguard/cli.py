"""Typer command-line interface for ORBITGUARD."""

import typer

app = typer.Typer(
    name="orbitguard",
    help="Deterministic, benchmark-validated satellite conjunction screening (non-operational).",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """ORBITGUARD CLI."""


@app.command()
def version() -> None:
    """Print the installed ORBITGUARD version."""
    from orbitguard import __version__

    typer.echo(f"orbitguard {__version__}")
