"""Typer command-line interface and logging setup for ORBITGUARD."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from orbitguard.catalog import (
    DEFAULT_CACHE_TTL_HOURS,
    DEFAULT_MANEUVER_DELTA_A_KM,
    DEFAULT_MANEUVER_DELTA_N_REV_DAY,
    CatalogFetchError,
    CatalogFormat,
    SnapshotLoadError,
    detect_maneuver_jumps,
    fetch_snapshot,
    load_snapshot,
)
from orbitguard.ephemeris import EphemerisParseError, load_ephemeris_path
from orbitguard.models import EphemerisSegment, OMMRecord, ScreeningConfig
from orbitguard.plotting import (
    PlotFrame,
    sample_encounter_trajectory,
    select_candidate,
    write_encounter_html,
)
from orbitguard.propagator import (
    CompositePropagator,
    EphemerisPropagator,
    Propagator,
    SGP4Propagator,
)
from orbitguard.reporting import (
    build_screening_report,
    format_run_summary,
    format_socrates_summary,
    load_json_report,
    load_socrates_csv,
    reconcile_socrates,
    write_csv_report,
    write_json_report,
)
from orbitguard.screening import build_conjunction_candidates, screen_catalog

app = typer.Typer(
    name="orbitguard",
    help=(
        "Screen satellite catalogs for close approaches using SGP4 or CCSDS ephemerides "
        "(non-operational)."
    ),
    no_args_is_help=True,
)

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
logger = logging.getLogger("orbitguard.cli")


def configure_logging(*, verbose: bool = False, debug: bool = False) -> logging.Logger:
    """Configure stdlib logging for the orbitguard package namespace."""
    level = logging.DEBUG if debug else (logging.INFO if verbose else logging.WARNING)
    pkg_logger = logging.getLogger("orbitguard")
    pkg_logger.setLevel(level)

    if not pkg_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt="%Y-%m-%dT%H:%M:%S"))
        pkg_logger.addHandler(handler)
    else:
        for existing_handler in pkg_logger.handlers:
            existing_handler.setLevel(level)

    pkg_logger.propagate = False
    return pkg_logger


def _apply_subcommand_verbosity(*, verbose: bool, debug: bool) -> None:
    """Apply subcommand --verbose/--debug flags if passed."""
    if verbose or debug:
        configure_logging(verbose=verbose, debug=debug)


def _parse_utc_timestamp(raw: str) -> datetime:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime."""
    cleaned = raw.strip()
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        msg = f"Invalid ISO-8601 timestamp {raw!r}: {exc}"
        raise ValueError(msg) from exc
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _validate_catalog_format(fmt: str) -> CatalogFormat:
    normalized = fmt.strip().lower()
    if normalized == "json":
        return "json"
    if normalized == "csv":
        return "csv"
    msg = f"Unsupported format {fmt!r}; expected 'json' or 'csv'"
    raise ValueError(msg)


def _validate_plot_frame(frame: str) -> PlotFrame:
    normalized = frame.strip().lower()
    if normalized == "ric":
        return "ric"
    if normalized == "teme":
        return "teme"
    msg = f"Unsupported frame {frame!r}; expected 'ric' or 'teme'"
    raise ValueError(msg)


def _parse_pair_selector(raw: str) -> tuple[str, str]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if len(parts) != 2:
        msg = f"Invalid --pair {raw!r}; expected 'NORAD1,NORAD2' (two comma-separated IDs)"
        raise ValueError(msg)
    return parts[0], parts[1]


@app.callback()
def main(
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Enable INFO-level logging."),
    ] = False,
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Enable DEBUG-level logging."),
    ] = False,
) -> None:
    """ORBITGUARD CLI."""
    configure_logging(verbose=verbose, debug=debug)


@app.command()
def version() -> None:
    """Print the installed ORBITGUARD version."""
    from orbitguard import __version__

    logger.debug("Reporting package version %s", __version__)
    typer.echo(f"orbitguard {__version__}")


@app.command()
def fetch(
    group: Annotated[
        str,
        typer.Option("--group", "-g", help="CelesTrak GP group name (e.g. stations, active)."),
    ] = "stations",
    fmt: Annotated[
        str,
        typer.Option("--format", "-f", help="OMM download format: json or csv."),
    ] = "json",
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Root directory for immutable snapshots."),
    ] = Path("data/snapshots"),
    cache_path: Annotated[
        Path,
        typer.Option("--cache-path", help="SQLite cache path for 2-hour CelesTrak caching."),
    ] = Path("data/cache/celestrak"),
    ttl_hours: Annotated[
        float,
        typer.Option("--ttl-hours", help="HTTP cache TTL in hours (default 2.0)."),
    ] = DEFAULT_CACHE_TTL_HOURS,
    timeout: Annotated[
        float,
        typer.Option("--timeout", help="HTTP request timeout in seconds."),
    ] = 30.0,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Enable INFO-level logging."),
    ] = False,
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Enable DEBUG-level logging."),
    ] = False,
) -> None:
    """Fetch a CelesTrak OMM group (2h SQLite cache) and write an immutable SHA-256 snapshot."""
    _apply_subcommand_verbosity(verbose=verbose, debug=debug)

    try:
        validated_fmt = _validate_catalog_format(fmt)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    if ttl_hours <= 0.0 or timeout <= 0.0:
        typer.echo("Error: --ttl-hours and --timeout must be > 0.", err=True)
        raise typer.Exit(code=2)

    try:
        snap_dir, manifest = fetch_snapshot(
            group=group,
            fmt=validated_fmt,
            snapshot_root=output_dir,
            cache_path=cache_path,
            ttl_hours=ttl_hours,
            timeout_s=timeout,
        )
    except (CatalogFetchError, SnapshotLoadError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    typer.echo(f"Snapshot saved: {snap_dir}")
    typer.echo(
        f"Records: {manifest.record_count} | Format: {manifest.format} | SHA-256: {manifest.sha256}"
    )


def _ephemeris_proxy_records(segments: list[EphemerisSegment]) -> list[OMMRecord]:
    """Build proxy OMMRecord metadata for ephemeris segments (Stage 0 Hoots & reporting)."""
    proxies: list[OMMRecord] = []
    for idx, seg in enumerate(segments):
        cleaned_id = seg.OBJECT_ID.strip()
        norad_id = cleaned_id if cleaned_id.isdigit() and int(cleaned_id) > 0 else str(990000 + idx)
        proxies.append(seg.to_proxy_omm(norad_id))
    return proxies


def _normalize_norad_token(tok: object, source: str) -> str:
    """Validate and normalize a single positive numeric NORAD ID."""
    if isinstance(tok, bool):
        msg = f"Invalid NORAD ID in {source}: {tok!r}"
        raise ValueError(msg)
    if isinstance(tok, int):
        if tok <= 0:
            msg = f"Invalid non-positive NORAD ID in {source}: {tok!r}"
            raise ValueError(msg)
        return str(tok)
    if isinstance(tok, str):
        raw = tok.strip()
        if not raw or not raw.isdigit() or int(raw) <= 0:
            msg = f"Invalid NORAD ID in {source}: {tok!r}"
            raise ValueError(msg)
        return raw.lstrip("0")
    msg = f"Invalid NORAD ID in {source}: {tok!r}"
    raise ValueError(msg)


def _extract_watchlist_from_mapping_or_seq(data: object, source: str) -> set[str]:
    """Validate a parsed JSON/YAML watchlist document strictly."""
    allowed_keys = {"norad_ids", "satellites", "watchlist"}
    raw_items: list[object]
    if isinstance(data, list):
        raw_items = data
    elif isinstance(data, dict):
        unknown = set(data.keys()) - allowed_keys
        if unknown:
            msg = (
                f"Unsupported keys in watchlist {source}: {sorted(unknown)}. "
                f"Allowed keys: {sorted(allowed_keys)}"
            )
            raise ValueError(msg)
        raw_items = []
        for key in allowed_keys:
            if key in data:
                val = data[key]
                if not isinstance(val, list):
                    msg = f"Watchlist key {key!r} in {source} must be a list of NORAD IDs"
                    raise ValueError(msg)
                raw_items.extend(val)
    else:
        msg = f"Watchlist {source} must be a list of NORAD IDs or a mapping with 'norad_ids'"
        raise ValueError(msg)
    return {_normalize_norad_token(item, source) for item in raw_items}


def _parse_watchlist_file(watchlist: Path) -> set[str]:
    """Strictly parse a .txt, .csv, .json, or .yaml/.yml watchlist file (fail loudly on errors)."""
    import json as _json

    if not watchlist.is_file():
        msg = f"Watchlist file not found: {watchlist}"
        raise ValueError(msg)

    text = watchlist.read_text(encoding="utf-8")
    suffix = watchlist.suffix.lower()
    src = str(watchlist)

    if suffix == ".json":
        try:
            parsed = _json.loads(text)
        except ValueError as exc:
            msg = f"Malformed JSON watchlist {src}: {exc}"
            raise ValueError(msg) from exc
        return _extract_watchlist_from_mapping_or_seq(parsed, src)

    if suffix in {".yaml", ".yml"}:
        import importlib

        _yaml: object | None
        try:
            _yaml = importlib.import_module("yaml")
        except ImportError:
            _yaml = None
        if _yaml is not None and hasattr(_yaml, "safe_load"):
            try:
                parsed = _yaml.safe_load(text)
            except Exception as exc:  # pragma: no cover - PyYAML parse error
                msg = f"Malformed YAML watchlist {src}: {exc}"
                raise ValueError(msg) from exc
            return _extract_watchlist_from_mapping_or_seq(parsed, src)

        # Strict subset-YAML fallback when PyYAML is absent: only allow recognized list keys
        # and explicit sequence items; reject unknown keys or malformed lines loudly.
        allowed_keys = {"norad_ids", "satellites", "watchlist"}
        ids: set[str] = set()
        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            if ":" in line and not line.startswith("-"):
                key, rest = line.split(":", 1)
                key_clean = key.strip()
                if key_clean not in allowed_keys:
                    msg = (
                        f"Unsupported YAML key {key_clean!r} at {src}:{line_no}. "
                        f"Allowed keys: {sorted(allowed_keys)}"
                    )
                    raise ValueError(msg)
                rest_clean = rest.strip()
                if rest_clean:
                    if not (rest_clean.startswith("[") and rest_clean.endswith("]")):
                        msg = (
                            f"Expected inline YAML list '[...]' for {key_clean!r} "
                            f"at {src}:{line_no}"
                        )
                        raise ValueError(msg)
                    inner = rest_clean[1:-1].strip()
                    if inner:
                        for tok in inner.split(","):
                            ids.add(
                                _normalize_norad_token(tok.strip().strip("\"'"), f"{src}:{line_no}")
                            )
                continue
            if line.startswith("-"):
                item = line[1:].strip().strip("\"'")
                ids.add(_normalize_norad_token(item, f"{src}:{line_no}"))
                continue
            msg = f"Malformed YAML line at {src}:{line_no}: {raw_line!r}"
            raise ValueError(msg)
        return ids

    # Plain-text / CSV watchlist: fail loudly on any non-numeric non-comment token
    ids = set()
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        for tok in line.replace(";", ",").split(","):
            t = tok.strip()
            if t:
                ids.add(_normalize_norad_token(t, f"{src}:{line_no}"))
    return ids


def _parse_watchlist_ids(primary_ids: str | None, watchlist: Path | None) -> set[str] | None:
    """Parse NORAD IDs from --primary-ids and/or a txt/json/yaml --watchlist file."""
    if primary_ids is None and watchlist is None:
        return None
    ids: set[str] = set()
    if primary_ids:
        for tok in primary_ids.replace(";", ",").split(","):
            if tok.strip():
                ids.add(_normalize_norad_token(tok, "--primary-ids"))
    if watchlist is not None:
        ids.update(_parse_watchlist_file(watchlist))
    if not ids:
        msg = "Watchlist resolved to 0 valid numeric NORAD IDs."
        raise ValueError(msg)
    return ids


@app.command()
def screen(
    snapshot: Annotated[
        Path | None,
        typer.Option(
            "--snapshot",
            "-s",
            help="Path to local snapshot directory (raw.* + manifest.json) or OMM JSON/CSV file.",
        ),
    ] = None,
    group: Annotated[
        str | None,
        typer.Option(
            "--group",
            "-g",
            help="Fetch and screen a CelesTrak group (uses 2h cache) if --snapshot is not set.",
        ),
    ] = None,
    ephemeris: Annotated[
        Path | None,
        typer.Option(
            "--ephemeris",
            "-e",
            help=(
                "Path to a CCSDS OEM/OCM file or directory of OEM/OCM files "
                "(standalone or combined with --snapshot / --group)."
            ),
        ),
    ] = None,
    start: Annotated[
        str | None,
        typer.Option(
            "--start",
            help="Screening window start in ISO-8601 UTC (defaults to current UTC time).",
        ),
    ] = None,
    hours: Annotated[
        float,
        typer.Option("--hours", help="Screening window duration in hours."),
    ] = 24.0,
    step: Annotated[
        float,
        typer.Option("--step", help="Coarse propagation time step dt in seconds."),
    ] = 30.0,
    threshold: Annotated[
        float,
        typer.Option("--threshold", help="Conjunction miss-distance threshold in km."),
    ] = 5.0,
    v_rel_max: Annotated[
        float,
        typer.Option(
            "--v-rel-max",
            help="Max relative speed in km/s for non-skipping R_coarse (16 LEO, 22 GTO).",
        ),
    ] = 16.0,
    shell_margin: Annotated[
        float,
        typer.Option("--shell-margin", help="Stage 0 Hoots shell margin in km."),
    ] = 50.0,
    max_age_days: Annotated[
        float,
        typer.Option("--max-age-days", help="Element age threshold in days for STALE_WARNING."),
    ] = 7.0,
    primary_ids: Annotated[
        str | None,
        typer.Option(
            "--primary-ids",
            help="Comma-separated NORAD IDs for 1-to-many fleet screening against the catalog.",
        ),
    ] = None,
    watchlist: Annotated[
        Path | None,
        typer.Option(
            "--watchlist",
            help=(
                "Path to a .txt, .csv, .json, or .yaml/.yml file of NORAD IDs for "
                "1-to-many fleet screening."
            ),
        ),
    ] = None,
    previous_snapshot: Annotated[
        Path | None,
        typer.Option(
            "--previous-snapshot",
            "-p",
            help=(
                "Optional prior snapshot/OMM file for snapshot-to-snapshot maneuver-jump "
                "detection (|Δa| / |Δn| check)."
            ),
        ),
    ] = None,
    maneuver_delta_a_km: Annotated[
        float,
        typer.Option(
            "--maneuver-delta-a-km",
            help="Semi-major axis jump threshold in km for maneuver detection.",
        ),
    ] = DEFAULT_MANEUVER_DELTA_A_KM,
    maneuver_delta_n: Annotated[
        float,
        typer.Option(
            "--maneuver-delta-n",
            help="Mean-motion jump threshold in rev/day for maneuver detection.",
        ),
    ] = DEFAULT_MANEUVER_DELTA_N_REV_DAY,
    hbr_km: Annotated[
        float,
        typer.Option(
            "--hbr",
            help="Combined hard-body radius in km for Alfano Pc_max (default 0.02 km = 20 m).",
        ),
    ] = 0.02,
    chunk_hours: Annotated[
        float | None,
        typer.Option(
            "--chunk-hours",
            help="Optional time-chunk size in hours to cap peak RAM on large multi-day runs.",
        ),
    ] = None,
    out_json: Annotated[
        Path | None,
        typer.Option("--out-json", help="Output path for CDM-inspired JSON screening report."),
    ] = None,
    out_csv: Annotated[
        Path | None,
        typer.Option("--out-csv", help="Output path for flat CSV screening candidates."),
    ] = None,
    snapshot_dir: Annotated[
        Path,
        typer.Option("--snapshot-dir", help="Snapshot root used when fetching via --group."),
    ] = Path("data/snapshots"),
    cache_path: Annotated[
        Path,
        typer.Option("--cache-path", help="SQLite cache path used when fetching via --group."),
    ] = Path("data/cache/celestrak"),
    no_verify_checksum: Annotated[
        bool,
        typer.Option("--no-verify-checksum", help="Skip SHA-256 verification on snapshot load."),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Enable INFO-level logging."),
    ] = False,
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Enable DEBUG-level logging."),
    ] = False,
) -> None:
    """Screen a satellite catalog snapshot (or CelesTrak group) for close approaches."""
    _apply_subcommand_verbosity(verbose=verbose, debug=debug)

    if snapshot is None and group is None and ephemeris is None:
        typer.echo(
            "Error: provide --snapshot <path>, --group <name>, and/or --ephemeris <path>.",
            err=True,
        )
        raise typer.Exit(code=2)
    if snapshot is not None and group is not None:
        typer.echo("Error: --snapshot and --group are mutually exclusive.", err=True)
        raise typer.Exit(code=2)
    if hours <= 0.0:
        typer.echo("Error: --hours must be > 0.", err=True)
        raise typer.Exit(code=2)
    if hbr_km <= 0.0:
        typer.echo("Error: --hbr must be > 0.", err=True)
        raise typer.Exit(code=2)
    if chunk_hours is not None and chunk_hours <= 0.0:
        typer.echo("Error: --chunk-hours must be > 0.", err=True)
        raise typer.Exit(code=2)
    if previous_snapshot is not None and snapshot is None and group is None:
        typer.echo(
            "Error: --previous-snapshot requires --snapshot or --group.",
            err=True,
        )
        raise typer.Exit(code=2)

    try:
        t_start = _parse_utc_timestamp(start) if start is not None else datetime.now(UTC)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    t_end = t_start + timedelta(hours=hours)
    try:
        config = ScreeningConfig(
            t_start=t_start,
            t_end=t_end,
            coarse_step_s=step,
            threshold_km=threshold,
            v_rel_max_kms=v_rel_max,
            shell_margin_km=shell_margin,
            max_element_age_days=max_age_days,
            hbr_km=hbr_km,
            maneuver_delta_a_km=maneuver_delta_a_km,
            maneuver_delta_n_rev_day=maneuver_delta_n,
        )
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(part) for part in first.get("loc", ()))
        msg = first.get("msg", str(exc))
        typer.echo(f"Error: invalid screening config ({loc}): {msg}", err=True)
        raise typer.Exit(code=2) from exc

    eph_result = None
    if ephemeris is not None:
        try:
            eph_result = load_ephemeris_path(ephemeris)
        except (EphemerisParseError, OSError) as exc:
            typer.echo(f"Error loading ephemeris {ephemeris}: {exc}", err=True)
            raise typer.Exit(code=1) from exc

    loaded = None
    if snapshot is not None or group is not None:
        try:
            if snapshot is not None:
                source_path = snapshot
            else:
                assert group is not None
                source_path, _ = fetch_snapshot(
                    group=group,
                    fmt="json",
                    snapshot_root=snapshot_dir,
                    cache_path=cache_path,
                )
            loaded = load_snapshot(
                source_path,
                ref_time=config.t_start,
                max_element_age_days=config.max_element_age_days,
                verify_checksum=not no_verify_checksum,
            )
        except (CatalogFetchError, SnapshotLoadError) as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=2) from exc

        if not loaded.records:
            typer.echo(f"Error: catalog at {source_path} contains 0 valid OMM records.", err=True)
            raise typer.Exit(code=1)

    maneuver_jumps = {}
    if previous_snapshot is not None and loaded is not None:
        try:
            prev_loaded = load_snapshot(
                previous_snapshot,
                ref_time=config.t_start,
                max_element_age_days=config.max_element_age_days,
                verify_checksum=not no_verify_checksum,
            )
            maneuver_jumps = detect_maneuver_jumps(
                prev_loaded.records,
                loaded.records,
                delta_a_threshold_km=maneuver_delta_a_km,
                delta_n_threshold_rev_day=maneuver_delta_n,
            )
        except (CatalogFetchError, SnapshotLoadError) as exc:
            typer.echo(f"Error loading previous snapshot {previous_snapshot}: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=2) from exc

    propagator: Propagator
    all_records: list[OMMRecord]
    if eph_result is not None and loaded is not None:
        eph_prop = EphemerisPropagator(eph_result.segments, target_frame="TEME")
        sgp4_prop = SGP4Propagator.from_omm_records(loaded.records)
        propagator = CompositePropagator([eph_prop, sgp4_prop])
        all_records = _ephemeris_proxy_records(eph_result.segments) + loaded.records
        catalog_sha256 = hashlib.sha256(
            f"ephemeris:{eph_result.raw_sha256}|catalog:{loaded.raw_sha256}".encode()
        ).hexdigest()
        propagator_name = "COMPOSITE_EPHEMERIS_SGP4"
    elif eph_result is not None:
        propagator = EphemerisPropagator(eph_result.segments, target_frame="TEME")
        all_records = _ephemeris_proxy_records(eph_result.segments)
        catalog_sha256 = eph_result.raw_sha256
        propagator_name = "CCSDS_EPHEMERIS"
    else:
        assert loaded is not None
        propagator = SGP4Propagator.from_omm_records(loaded.records)
        all_records = loaded.records
        catalog_sha256 = loaded.raw_sha256
        propagator_name = "SGP4_WGS72"

    primary_indices: list[int] | None = None
    try:
        watch_ids = _parse_watchlist_ids(primary_ids, watchlist)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if watch_ids is not None:
        config = config.model_copy(update={"primary_ids": tuple(sorted(watch_ids))})
        primary_indices = [
            idx
            for idx, rec in enumerate(all_records)
            if (rec.NORAD_CAT_ID.lstrip("0") or "0") in watch_ids
        ]
        if not primary_indices:
            typer.echo(
                f"Error: none of the watchlist NORAD IDs ({sorted(watch_ids)}) exist in catalog.",
                err=True,
            )
            raise typer.Exit(code=2)

    screening_result = screen_catalog(
        propagator,
        config,
        records=all_records,
        primary_indices=primary_indices,
        chunk_hours=chunk_hours,
    )
    creation_utc = datetime.now(UTC)
    candidates = build_conjunction_candidates(
        screening_result.encounters,
        all_records,
        config,
        catalog_sha256=catalog_sha256,
        creation_date=creation_utc,
        propagator_name=propagator_name,
        maneuver_jumps=maneuver_jumps,
        hbr_km=hbr_km,
        propagator=propagator,
    )
    report = build_screening_report(
        candidates,
        screening_result.stats,
        config,
        catalog_sha256=catalog_sha256,
        creation_date=creation_utc,
        propagator_name=propagator_name,
        maneuver_flagged_objects=len(maneuver_jumps),
        chunk_hours=chunk_hours,
        checksum_verified=not no_verify_checksum,
    )

    if out_json is not None:
        write_json_report(report, out_json)
    if out_csv is not None:
        write_csv_report(report.CANDIDATES, out_csv)

    typer.echo(format_run_summary(report.SUMMARY))
    if out_json is not None:
        typer.echo(f"JSON report:  {out_json}")
    if out_csv is not None:
        typer.echo(f"CSV report:   {out_csv}")


@app.command()
def plot(
    report: Annotated[
        Path,
        typer.Option("--report", "-r", help="Path to OrbitGuard JSON screening report."),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", "-o", help="Output path for standalone interactive HTML report."),
    ],
    index: Annotated[
        int,
        typer.Option("--index", "-i", help="0-based candidate index in the ranked report."),
    ] = 0,
    pair: Annotated[
        str | None,
        typer.Option(
            "--pair",
            help="Select candidate by NORAD ID pair 'ID1,ID2' (overrides --index).",
        ),
    ] = None,
    snapshot: Annotated[
        Path | None,
        typer.Option(
            "--snapshot",
            "-s",
            help="Optional local snapshot/OMM file to propagate SGP4 trajectories.",
        ),
    ] = None,
    frame: Annotated[
        str,
        typer.Option("--frame", help="3D geometry frame: 'ric' (default) or 'teme'."),
    ] = "ric",
    window_s: Annotated[
        float,
        typer.Option("--window-s", help="Half-window in seconds around TCA (default 300 s)."),
    ] = 300.0,
    samples: Annotated[
        int,
        typer.Option("--samples", help="Number of trajectory samples across +/-window_s."),
    ] = 241,
    no_verify_checksum: Annotated[
        bool,
        typer.Option("--no-verify-checksum", help="Skip SHA-256 verification on snapshot load."),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Enable INFO-level logging."),
    ] = False,
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Enable DEBUG-level logging."),
    ] = False,
) -> None:
    """Render a standalone interactive Plotly HTML report for a conjunction candidate."""
    _apply_subcommand_verbosity(verbose=verbose, debug=debug)

    try:
        validated_frame = _validate_plot_frame(frame)
        parsed_pair = _parse_pair_selector(pair) if pair is not None else None
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    if window_s <= 0.0 or samples < 3:
        typer.echo("Error: --window-s must be > 0 and --samples must be >= 3.", err=True)
        raise typer.Exit(code=2)

    try:
        screening_report = load_json_report(report)
    except (OSError, ValueError, ValidationError) as exc:
        typer.echo(f"Error loading report {report}: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if not screening_report.CANDIDATES:
        typer.echo(f"Error: report {report} contains 0 conjunction candidates.", err=True)
        raise typer.Exit(code=1)

    try:
        candidate = select_candidate(
            screening_report,
            index=None if parsed_pair is not None else index,
            pair=parsed_pair,
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    records = None
    if snapshot is not None:
        try:
            loaded = load_snapshot(
                snapshot,
                ref_time=candidate.TCA,
                verify_checksum=not no_verify_checksum,
            )
            records = loaded.records
        except (CatalogFetchError, SnapshotLoadError, OSError) as exc:
            typer.echo(f"Error loading snapshot {snapshot}: {exc}", err=True)
            raise typer.Exit(code=1) from exc

    trajectory = sample_encounter_trajectory(
        candidate,
        window_s=window_s,
        num_samples=samples,
        records=records,
    )
    out_path = write_encounter_html(candidate, trajectory, out, frame=validated_frame)
    typer.echo(
        f"Plotted {candidate.OBJECT1.OBJECT_NAME} ({candidate.OBJECT1.OBJECT_DESIGNATOR}) vs "
        f"{candidate.OBJECT2.OBJECT_NAME} ({candidate.OBJECT2.OBJECT_DESIGNATOR}) "
        f"[d_min={candidate.MISS_DISTANCE_KM:.4f} km, source={trajectory.source}]"
    )
    typer.echo(f"HTML report:  {out_path}")


@app.command(name="validate-socrates")
def validate_socrates(
    socrates: Annotated[
        Path,
        typer.Option("--socrates", "-c", help="Path to CelesTrak SOCRATES Plus CSV report."),
    ],
    report: Annotated[
        Path | None,
        typer.Option(
            "--report",
            "-r",
            help="Path to OrbitGuard JSON screening report (provide --report and/or --snapshot).",
        ),
    ] = None,
    snapshot: Annotated[
        Path | None,
        typer.Option(
            "--snapshot",
            "-s",
            help=(
                "Local GP snapshot directory or OMM file. Used for epoch-matching checks, "
                "or screened directly when --report is omitted."
            ),
        ),
    ] = None,
    tca_tol_s: Annotated[
        float,
        typer.Option("--tca-tol-s", help="TCA matching window in seconds (default 60 s)."),
    ] = 60.0,
    epoch_tol_s: Annotated[
        float,
        typer.Option("--epoch-tol-s", help="Element epoch match tolerance in seconds."),
    ] = 60.0,
    step: Annotated[
        float,
        typer.Option("--step", help="Coarse step dt (s) when screening --snapshot directly."),
    ] = 30.0,
    threshold: Annotated[
        float,
        typer.Option("--threshold", help="Threshold (km) when screening --snapshot directly."),
    ] = 5.0,
    out_json: Annotated[
        Path | None,
        typer.Option("--out-json", help="Optional output path for JSON reconciliation summary."),
    ] = None,
    no_verify_checksum: Annotated[
        bool,
        typer.Option("--no-verify-checksum", help="Skip SHA-256 verification on snapshot load."),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Enable INFO-level logging."),
    ] = False,
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Enable DEBUG-level logging."),
    ] = False,
) -> None:
    """Reconcile OrbitGuard screening results against a CelesTrak SOCRATES Plus CSV report."""
    _apply_subcommand_verbosity(verbose=verbose, debug=debug)

    if report is None and snapshot is None:
        typer.echo("Error: provide at least one of --report or --snapshot.", err=True)
        raise typer.Exit(code=2)
    if tca_tol_s <= 0.0 or epoch_tol_s < 0.0:
        typer.echo("Error: --tca-tol-s must be > 0 and --epoch-tol-s must be >= 0.", err=True)
        raise typer.Exit(code=2)

    try:
        socrates_events = load_socrates_csv(socrates)
    except (OSError, ValueError, ValidationError) as exc:
        typer.echo(f"Error loading SOCRATES CSV {socrates}: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if not socrates_events:
        typer.echo(f"Error: SOCRATES CSV {socrates} contains 0 events.", err=True)
        raise typer.Exit(code=1)

    loaded_records = None
    loaded_sha = ""
    if snapshot is not None:
        try:
            ref_t = min(ev.TCA for ev in socrates_events)
            loaded = load_snapshot(
                snapshot,
                ref_time=ref_t,
                verify_checksum=not no_verify_checksum,
            )
            loaded_records = loaded.records
            loaded_sha = loaded.raw_sha256
        except (CatalogFetchError, SnapshotLoadError, OSError) as exc:
            typer.echo(f"Error loading snapshot {snapshot}: {exc}", err=True)
            raise typer.Exit(code=1) from exc

    if report is not None:
        try:
            screening_report = load_json_report(report)
            candidates = screening_report.CANDIDATES
        except (OSError, ValueError, ValidationError) as exc:
            typer.echo(f"Error loading report {report}: {exc}", err=True)
            raise typer.Exit(code=1) from exc
    else:
        assert loaded_records is not None
        t_min = min(ev.TCA for ev in socrates_events) - timedelta(minutes=5)
        t_max = max(ev.TCA for ev in socrates_events) + timedelta(minutes=5)
        try:
            cfg = ScreeningConfig(
                t_start=t_min,
                t_end=t_max,
                coarse_step_s=step,
                threshold_km=threshold,
            )
        except ValidationError as exc:
            typer.echo(f"Error: invalid screening config: {exc}", err=True)
            raise typer.Exit(code=2) from exc

        prop = SGP4Propagator.from_omm_records(loaded_records)
        screen_res = screen_catalog(prop, cfg, records=loaded_records)
        candidates = build_conjunction_candidates(
            screen_res.encounters,
            loaded_records,
            cfg,
            catalog_sha256=loaded_sha,
        )

    validation = reconcile_socrates(
        candidates,
        socrates_events,
        catalog_records=loaded_records,
        tca_match_window_s=tca_tol_s,
        epoch_tol_s=epoch_tol_s,
    )

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(validation.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
        )

    typer.echo(format_socrates_summary(validation))
    if out_json is not None:
        typer.echo(f"JSON output:  {out_json}")


@app.command("track-cdms")
def track_cdms_command(
    paths: Annotated[
        list[Path],
        typer.Argument(
            help="One or more CCSDS CDM files (.cdm/.kvn/.xml) or directories containing CDMs."
        ),
    ],
    hbr_m: Annotated[
        float,
        typer.Option("--hbr-m", help="Hard-body radius in meters when CDM omits Pc."),
    ] = 20.0,
    tca_tol_s: Annotated[
        float,
        typer.Option("--tca-tol-s", help="Max TCA drift (seconds) to link CDMs into one event."),
    ] = 300.0,
    out_json: Annotated[
        Path | None,
        typer.Option("--out-json", help="Optional path to write tracked event evolution JSON."),
    ] = None,
    state_file: Annotated[
        Path | None,
        typer.Option("--state-file", help="Optional JSON state file for deduplicated alerting."),
    ] = None,
    webhook_url: Annotated[
        str | None,
        typer.Option("--webhook-url", help="Optional generic JSON webhook URL for alerts."),
    ] = None,
    slack_url: Annotated[
        str | None,
        typer.Option("--slack-url", help="Optional Slack Incoming Webhook URL for alerts."),
    ] = None,
    discord_url: Annotated[
        str | None,
        typer.Option("--discord-url", help="Optional Discord Webhook URL for alerts."),
    ] = None,
    skip_invalid: Annotated[
        bool,
        typer.Option(
            "--skip-invalid",
            help="Skip malformed CDM files with a warning instead of aborting the batch.",
        ),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Enable INFO-level logging."),
    ] = False,
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Enable DEBUG-level logging."),
    ] = False,
) -> None:
    """Ingest a sequence of CCSDS CDMs, track evolution per CONJUNCTION_EVENT_ID, and alert."""
    from orbitguard.ccsds import CCSDSParseError, CCSDSValidationError, parse_cdm_text
    from orbitguard.events import (
        AlertSink,
        AlertStateStore,
        DiscordAlertSink,
        EventTracker,
        SlackAlertSink,
        WebhookAlertSink,
        dispatch_alerts,
    )

    _apply_subcommand_verbosity(verbose=verbose, debug=debug)
    if hbr_m <= 0.0 or tca_tol_s <= 0.0:
        typer.echo("Error: --hbr-m and --tca-tol-s must be > 0.", err=True)
        raise typer.Exit(code=2)

    cdm_files: list[Path] = []
    for p in paths:
        if p.is_dir():
            cdm_files.extend(
                sorted(
                    f
                    for f in p.iterdir()
                    if f.is_file() and f.suffix.lower() in {".cdm", ".kvn", ".xml"}
                )
            )
        elif p.is_file():
            cdm_files.append(p)
        else:
            typer.echo(f"Error: CDM path not found: {p}", err=True)
            raise typer.Exit(code=1)

    if not cdm_files:
        typer.echo("Error: no CDM files found.", err=True)
        raise typer.Exit(code=1)

    cdms = []
    for fp in cdm_files:
        try:
            cdms.append(parse_cdm_text(fp.read_text(encoding="utf-8")))
        except (OSError, CCSDSParseError, CCSDSValidationError, ValueError) as exc:
            if skip_invalid:
                typer.echo(f"Warning: skipping invalid CDM {fp}: {exc}", err=True)
                continue
            typer.echo(f"Error parsing CDM {fp}: {exc}", err=True)
            raise typer.Exit(code=1) from exc

    if not cdms:
        typer.echo("Error: no valid CDM files could be parsed.", err=True)
        raise typer.Exit(code=1)

    tracker = EventTracker(tca_tolerance_s=tca_tol_s)
    events = tracker.ingest_cdms(cdms, hbr_m=hbr_m)

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(tracker.to_json(), encoding="utf-8")

    sinks: list[AlertSink] = []
    if webhook_url:
        sinks.append(WebhookAlertSink(webhook_url))
    if slack_url:
        sinks.append(SlackAlertSink(slack_url))
    if discord_url:
        sinks.append(DiscordAlertSink(discord_url))

    store = AlertStateStore.load(state_file) if state_file is not None else AlertStateStore()
    decisions = dispatch_alerts(events, sinks, state_store=store)
    if state_file is not None:
        store.save(state_file)

    for ev, dec in zip(events, decisions, strict=True):
        latest = ev.SNAPSHOTS[-1]
        pc_str = (
            f"{latest.COLLISION_PROBABILITY:.2e}"
            if latest.COLLISION_PROBABILITY is not None
            else "N/A"
        )
        typer.echo(
            f"{ev.CONJUNCTION_EVENT_ID} | {ev.CURRENT_TIER:5s} | "
            f"CDMs={len(ev.SNAPSHOTS):2d} | miss={latest.MISS_DISTANCE_M:7.1f}m | "
            f"Pc={pc_str} | {ev.TREND.CLASSIFICATION} | alert={dec.REASON}"
        )
    if out_json is not None:
        typer.echo(f"JSON output:  {out_json}")


@app.command("cam")
def cam_command(
    cdm_path: Annotated[
        Path,
        typer.Argument(help="CCSDS 508.0-B-1 CDM file (.cdm/.kvn/.xml) to plan a CAM against."),
    ],
    pc_req: Annotated[
        float,
        typer.Option("--pc-req", help="Target post-burn collision probability ceiling."),
    ] = 1e-5,
    lead_orbits: Annotated[
        float,
        typer.Option("--lead-orbits", help="Burn lead time in primary orbits before TCA."),
    ] = 0.5,
    hbr_m: Annotated[
        float,
        typer.Option("--hbr-m", help="Combined hard-body radius in meters."),
    ] = 20.0,
    max_dv_ms: Annotated[
        float,
        typer.Option("--max-dv-ms", help="Maximum allowed Delta-v budget in m/s."),
    ] = 5.0,
    in_track_only: Annotated[
        bool,
        typer.Option(
            "--in-track-only", help="Restrict thrust to along-track (prograde/retrograde)."
        ),
    ] = False,
    catalog: Annotated[
        Path | None,
        typer.Option(
            "--catalog", help="Optional catalog snapshot for secondary <5 km re-screening."
        ),
    ] = None,
    rescreen_hours: Annotated[
        float,
        typer.Option("--rescreen-hours", help="Post-TCA hours to re-screen against --catalog."),
    ] = 24.0,
    out_json: Annotated[
        Path | None,
        typer.Option(
            "--out-json", help="Optional path to write SHA-256 signed CAM audit briefing."
        ),
    ] = None,
    no_verify_checksum: Annotated[
        bool,
        typer.Option(
            "--no-verify-checksum",
            help="Skip SHA-256 verification when loading --catalog.",
        ),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Enable INFO-level logging."),
    ] = False,
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Enable DEBUG-level logging."),
    ] = False,
) -> None:
    """Optimize an impulsive CAM from a CCSDS CDM with Gates dispersion and optional re-screen."""
    import math

    import numpy as np

    from orbitguard.ccsds import CCSDSParseError, CCSDSValidationError, parse_cdm_text
    from orbitguard.events import conjunction_event_id
    from orbitguard.maneuver import (
        CamConstraints,
        evaluate_should_i_burn,
        rescreen_post_burn_catalog,
        state_to_kepler_planar,
    )

    _apply_subcommand_verbosity(verbose=verbose, debug=debug)

    if not (0.0 < pc_req < 1.0):
        typer.echo("Error: --pc-req must be strictly between 0 and 1.", err=True)
        raise typer.Exit(code=2)
    if lead_orbits <= 0.0 or hbr_m <= 0.0 or max_dv_ms <= 0.0 or rescreen_hours <= 0.0:
        typer.echo(
            "Error: --lead-orbits, --hbr-m, --max-dv-ms, and --rescreen-hours must be > 0.",
            err=True,
        )
        raise typer.Exit(code=2)

    try:
        cdm = parse_cdm_text(cdm_path.read_text(encoding="utf-8"))
    except (OSError, CCSDSParseError, CCSDSValidationError, ValueError) as exc:
        typer.echo(f"Error parsing CDM {cdm_path}: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    try:
        a_km, ecc, nu_tca, n_rad_s = state_to_kepler_planar(
            cdm.OBJECT1.POSITION_KM, cdm.OBJECT1.VELOCITY_KMS
        )
        constraints = CamConstraints(
            pc_req=pc_req,
            max_dv_ms=max_dv_ms,
            in_track_only=in_track_only,
        )
    except (ValueError, ValidationError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    period_s = 2.0 * math.pi / n_rad_s
    lead_s = max(60.0, lead_orbits * period_s)

    c1 = np.asarray(cdm.OBJECT1.COVARIANCE_RTN_M2, dtype=np.float64)[:3, :3]
    c2 = np.asarray(cdm.OBJECT2.COVARIANCE_RTN_M2, dtype=np.float64)[:3, :3]
    cov_km2 = (c1 + c2) * 1e-6
    rel_pos_km = tuple(v * 1e-3 for v in cdm.RELATIVE_POSITION_RTN_M)
    rel_vel_kms = tuple(v * 1e-3 for v in cdm.RELATIVE_VELOCITY_RTN_MS)

    event_id = conjunction_event_id(
        cdm.OBJECT1.OBJECT_DESIGNATOR, cdm.OBJECT2.OBJECT_DESIGNATOR, cdm.TCA
    )

    try:
        briefing = evaluate_should_i_burn(
            rel_pos_km,
            rel_vel_kms,
            cov_km2,
            tca_utc=cdm.TCA,
            lead_times_s=(lead_s,),
            a_km=a_km,
            ecc=ecc,
            nu_tca_rad=nu_tca,
            hbr_km=hbr_m * 1e-3,
            constraints=constraints,
            event_id=event_id,
        )
    except (ValueError, ValidationError) as exc:
        typer.echo(f"Error optimizing CAM: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    if catalog is not None:
        try:
            loaded = load_snapshot(
                catalog,
                ref_time=cdm.TCA,
                verify_checksum=not no_verify_checksum,
            )
        except (CatalogFetchError, SnapshotLoadError, OSError) as exc:
            typer.echo(f"Error loading catalog {catalog}: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=2) from exc

        id_to_idx = {
            (r.NORAD_CAT_ID.strip().lstrip("0") or "0"): i for i, r in enumerate(loaded.records)
        }
        obj1_norm = cdm.OBJECT1.OBJECT_DESIGNATOR.strip().lstrip("0") or "0"
        obj2_norm = cdm.OBJECT2.OBJECT_DESIGNATOR.strip().lstrip("0") or "0"
        p_idx = id_to_idx.get(obj1_norm)
        s_idx = id_to_idx.get(obj2_norm)
        if p_idx is None:
            typer.echo(
                f"Error: OBJECT1 NORAD ID {cdm.OBJECT1.OBJECT_DESIGNATOR!r} "
                f"(normalized {obj1_norm!r}) not found in catalog {catalog}; "
                "cannot perform secondary re-screening.",
                err=True,
            )
            raise typer.Exit(code=1)

        opt = briefing.OPTIMIZATION
        if opt.feasible and opt.evaluation.total_dv_ms > 0.0:
            try:
                prop = SGP4Propagator.from_omm_records(loaded.records)
                sec_warnings = rescreen_post_burn_catalog(
                    prop,
                    primary_index=p_idx,
                    burns=opt.evaluation.burns,
                    tca_utc=cdm.TCA,
                    window_end_utc=cdm.TCA + timedelta(hours=rescreen_hours),
                    a_km=a_km,
                    ecc=ecc,
                    nu_tca_rad=nu_tca,
                    records=loaded.records,
                    ignore_secondary_index=s_idx,
                )
            except (ValueError, ValidationError) as exc:
                typer.echo(f"Error during post-burn secondary re-screening: {exc}", err=True)
                raise typer.Exit(code=1) from exc

            if sec_warnings:
                worst = min(sec_warnings, key=lambda w: w.miss_distance_km)
                rationale = (
                    f"Proposed {opt.evaluation.total_dv_ms:.3f} m/s burn creates "
                    f"{len(sec_warnings)} secondary encounter(s), closest "
                    f"{worst.miss_distance_km:.2f} km vs {worst.secondary_name} "
                    f"({worst.secondary_designator}). Re-plan lead time or axis."
                )
                updated = briefing.model_copy(
                    update={
                        "DECISION": "HOLD_SECONDARY_CONFLICT",
                        "RATIONALE": rationale,
                        "SECONDARY_WARNINGS": sec_warnings,
                        "BRIEFING_SHA256": "",
                    }
                )
                canonical = json.dumps(
                    updated.model_dump(mode="json", exclude={"BRIEFING_SHA256"}),
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                briefing = updated.model_copy(
                    update={"BRIEFING_SHA256": hashlib.sha256(canonical).hexdigest()}
                )

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(briefing.model_dump_json(indent=2) + "\n", encoding="utf-8")

    ev = briefing.OPTIMIZATION.evaluation
    typer.echo(
        f"{event_id} | {briefing.DECISION} | dv={ev.total_dv_ms:.3f} m/s | "
        f"Pc {ev.nominal_pc:.2e} -> {ev.post_burn_pc:.2e} | "
        f"miss {ev.nominal_miss_km:.3f} -> {ev.post_burn_miss_km:.3f} km | "
        f"dTCA={ev.tca_shift_s:+.2f} s | secondary_hits={len(briefing.SECONDARY_WARNINGS)}"
    )
    if out_json is not None:
        typer.echo(f"Signed JSON:  {out_json} (sha256={briefing.BRIEFING_SHA256[:12]}...)")


@app.command("mcp")
def mcp_command(
    list_tools: Annotated[
        bool,
        typer.Option("--list-tools", help="Print registered MCP tools as JSON and exit."),
    ] = False,
    allowed_root: Annotated[
        Path | None,
        typer.Option(
            "--allowed-root",
            help=(
                "Directory confining screen_catalog file access "
                "(defaults to current working directory)."
            ),
        ),
    ] = None,
    allow_any_path: Annotated[
        bool,
        typer.Option(
            "--allow-any-path",
            help="Disable allowed-root filesystem confinement for screen_catalog (unsafe).",
        ),
    ] = False,
) -> None:
    """Run the OrbitGuard Model Context Protocol (MCP) stdio server for AI agents."""
    from orbitguard.mcp_server import list_mcp_tools, run_mcp_stdio

    if list_tools:
        typer.echo(json.dumps(list_mcp_tools(), indent=2))
        return
    effective_root = None if allow_any_path else (allowed_root or Path.cwd()).resolve()
    try:
        run_mcp_stdio(allowed_root=effective_root)
    except RuntimeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
