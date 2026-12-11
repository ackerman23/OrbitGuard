"""Typer command-line interface and logging setup for ORBITGUARD."""

import logging

import typer

app = typer.Typer(
    name="orbitguard",
    help="Deterministic, benchmark-validated satellite conjunction screening (non-operational).",
    no_args_is_help=True,
)

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def configure_logging(*, verbose: bool = False, debug: bool = False) -> logging.Logger:
    """Configure stdlib logging for the orbitguard package namespace."""
    level = logging.DEBUG if debug else (logging.INFO if verbose else logging.WARNING)
    logger = logging.getLogger("orbitguard")
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt="%Y-%m-%dT%H:%M:%S"))
        logger.addHandler(handler)
    else:
        for existing_handler in logger.handlers:
            existing_handler.setLevel(level)

    logger.propagate = False
    return logger


@app.callback()
def main(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable INFO-level logging."),
    debug: bool = typer.Option(False, "--debug", help="Enable DEBUG-level logging."),
) -> None:
    """ORBITGUARD CLI."""
    configure_logging(verbose=verbose, debug=debug)


@app.command()
def version() -> None:
    """Print the installed ORBITGUARD version."""
    from orbitguard import __version__

    logging.getLogger("orbitguard.cli").debug("Reporting package version %s", __version__)
    typer.echo(f"orbitguard {__version__}")
