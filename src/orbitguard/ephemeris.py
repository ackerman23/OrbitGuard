"""CCSDS OEM (502.0-B-3) and OCM (502.0-B-3) KVN ephemeris parsers with unit normalization."""

from __future__ import annotations

import contextlib
import hashlib
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import ValidationError

from orbitguard.models import CovarianceMatrix, EphemerisSegment, EphemerisState

logger = logging.getLogger(__name__)

SUPPORTED_EPHEMERIS_SUFFIXES: frozenset[str] = frozenset({".oem", ".ocm", ".txt", ".e"})
DEFAULT_MAX_EPHEMERIS_BYTES: int = 50 * 1024 * 1024  # 50 MiB safety cap
DEFAULT_MAX_EPHEMERIS_ROWS: int = 500_000


@dataclass(frozen=True, slots=True)
class EphemerisLoadResult:
    """Loaded CCSDS OEM/OCM ephemeris segments with deterministic SHA-256 provenance."""

    segments: list[EphemerisSegment]
    raw_sha256: str
    source_files: tuple[Path, ...]


class EphemerisParseError(ValueError):
    """Raised when a CCSDS OEM or OCM file cannot be parsed or fails validation."""


def _parse_ccsds_timestamp(raw: str) -> datetime:
    """Parse a CCSDS ISO-8601 UTC timestamp (YYYY-MM-DDTHH:MM:SS[.fff][Z])."""
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        msg = f"Invalid CCSDS timestamp {raw!r}: {exc}"
        raise EphemerisParseError(msg) from exc
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _parse_epoch_or_offset(raw: str, epoch_tzero: datetime | None) -> datetime:
    """Parse either an absolute CCSDS ISO timestamp or a relative offset in seconds."""
    cleaned = raw.strip()
    if "T" in cleaned or "-" in cleaned[1:]:
        return _parse_ccsds_timestamp(cleaned)
    if epoch_tzero is None:
        msg = f"Relative epoch offset {raw!r} requires EPOCH_TZERO in OCM metadata"
        raise EphemerisParseError(msg)
    try:
        offset_s = float(cleaned)
    except ValueError as exc:
        msg = f"Invalid relative epoch offset {raw!r}: {exc}"
        raise EphemerisParseError(msg) from exc
    return epoch_tzero + timedelta(seconds=offset_s)


def _parse_kv(line: str) -> tuple[str, str] | None:
    """Parse a CCSDS KVN 'KEY = VALUE [unit]' line, returning (KEY, VALUE) or None."""
    if "=" not in line:
        return None
    key, value = line.split("=", 1)
    return key.strip().upper(), value.strip()


def _strip_unit_token(value: str) -> tuple[str, str | None]:
    """Split optional trailing '[unit]' from a KVN value string."""
    cleaned = value.strip()
    if cleaned.endswith("]") and "[" in cleaned:
        idx = cleaned.rfind("[")
        unit = cleaned[idx + 1 : -1].strip()
        return cleaned[:idx].strip(), unit
    return cleaned, None


def _parse_unit_list(raw: str) -> list[str]:
    """Parse CCSDS OCM unit bracket list like '[km, km, km, km/s, km/s, km/s]'."""
    cleaned = raw.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    return [part.strip().lower() for part in cleaned.split(",") if part.strip()]


def _position_velocity_scales(units: list[str] | None) -> tuple[float, float]:
    """Return (pos_scale_to_km, vel_scale_to_kms) from OCM TRAJ_UNITS."""
    if not units:
        return 1.0, 1.0
    if len(units) < 6:
        msg = f"TRAJ_UNITS must specify at least 6 entries (pos, vel), got {units}"
        raise EphemerisParseError(msg)
    pos_units = set(units[:3])
    vel_units = set(units[3:6])

    if pos_units == {"km"}:
        pos_scale = 1.0
    elif pos_units == {"m"}:
        pos_scale = 1e-3
    else:
        msg = f"Unsupported TRAJ_UNITS position units: {units[:3]}"
        raise EphemerisParseError(msg)

    if vel_units == {"km/s"}:
        vel_scale = 1.0
    elif vel_units == {"m/s"}:
        vel_scale = 1e-3
    else:
        msg = f"Unsupported TRAJ_UNITS velocity units: {units[3:6]}"
        raise EphemerisParseError(msg)

    return pos_scale, vel_scale


def _lower_tri_to_6x6(
    values: list[float],
    *,
    pos_scale: float = 1.0,
    vel_scale: float = 1.0,
) -> tuple[
    tuple[float, float, float, float, float, float],
    tuple[float, float, float, float, float, float],
    tuple[float, float, float, float, float, float],
    tuple[float, float, float, float, float, float],
    tuple[float, float, float, float, float, float],
    tuple[float, float, float, float, float, float],
]:
    """Convert 21 lower-triangular covariance entries into a symmetric 6x6 tuple matrix."""
    if len(values) != 21:
        msg = f"Expected 21 lower-triangular covariance entries, got {len(values)}"
        raise EphemerisParseError(msg)
    scales = (pos_scale, pos_scale, pos_scale, vel_scale, vel_scale, vel_scale)
    mat: list[list[float]] = [[0.0] * 6 for _ in range(6)]
    idx = 0
    for row in range(6):
        for col in range(row + 1):
            val = values[idx] * scales[row] * scales[col]
            mat[row][col] = val
            mat[col][row] = val
            idx += 1
    return (
        (mat[0][0], mat[0][1], mat[0][2], mat[0][3], mat[0][4], mat[0][5]),
        (mat[1][0], mat[1][1], mat[1][2], mat[1][3], mat[1][4], mat[1][5]),
        (mat[2][0], mat[2][1], mat[2][2], mat[2][3], mat[2][4], mat[2][5]),
        (mat[3][0], mat[3][1], mat[3][2], mat[3][3], mat[3][4], mat[3][5]),
        (mat[4][0], mat[4][1], mat[4][2], mat[4][3], mat[4][4], mat[4][5]),
        (mat[5][0], mat[5][1], mat[5][2], mat[5][3], mat[5][4], mat[5][5]),
    )


def _build_segment(
    *,
    fmt: str,
    meta: dict[str, str],
    states: list[EphemerisState],
    covariances: list[CovarianceMatrix],
    physical_properties: dict[str, float] | None = None,
    maneuvers: list[dict[str, object]] | None = None,
) -> EphemerisSegment:
    """Validate and construct an EphemerisSegment from parsed metadata and state rows."""
    if len(states) < 2:
        msg = f"CCSDS {fmt} segment requires at least 2 state vectors, got {len(states)}"
        raise EphemerisParseError(msg)

    start_raw = meta.get("START_TIME")
    stop_raw = meta.get("STOP_TIME")
    start_time = _parse_ccsds_timestamp(start_raw) if start_raw else states[0].EPOCH
    stop_time = _parse_ccsds_timestamp(stop_raw) if stop_raw else states[-1].EPOCH

    use_start_raw = meta.get("USEABLE_START_TIME")
    use_stop_raw = meta.get("USEABLE_STOP_TIME")
    use_start = _parse_ccsds_timestamp(use_start_raw) if use_start_raw else None
    use_stop = _parse_ccsds_timestamp(use_stop_raw) if use_stop_raw else None

    degree_raw = meta.get("INTERPOLATION_DEGREE")
    if degree_raw is not None:
        try:
            degree = int(degree_raw)
        except ValueError as exc:
            msg = f"Invalid INTERPOLATION_DEGREE {degree_raw!r}"
            raise EphemerisParseError(msg) from exc
    else:
        degree = 7

    try:
        return EphemerisSegment(
            FORMAT="OEM" if fmt == "OEM" else "OCM",
            OBJECT_NAME=meta.get("OBJECT_NAME", "UNKNOWN"),
            OBJECT_ID=meta.get("OBJECT_ID", ""),
            CENTER_NAME=meta.get("CENTER_NAME", "EARTH").upper(),
            REF_FRAME=meta.get("REF_FRAME", "TEME"),
            TIME_SYSTEM=meta.get("TIME_SYSTEM", "UTC"),
            START_TIME=start_time,
            STOP_TIME=stop_time,
            USEABLE_START_TIME=use_start,
            USEABLE_STOP_TIME=use_stop,
            INTERPOLATION=meta.get("INTERPOLATION", "HERMITE"),
            INTERPOLATION_DEGREE=degree,
            STATES=states,
            COVARIANCES=covariances,
            PHYSICAL_PROPERTIES=physical_properties or {},
            MANEUVERS=maneuvers or [],
        )
    except ValidationError as exc:
        msg = f"Invalid CCSDS {fmt} segment: {exc}"
        raise EphemerisParseError(msg) from exc


def parse_oem_text(
    text: str,
    *,
    max_bytes: int = DEFAULT_MAX_EPHEMERIS_BYTES,
    max_rows: int = DEFAULT_MAX_EPHEMERIS_ROWS,
) -> list[EphemerisSegment]:
    """Parse a CCSDS OEM KVN text payload into validated EphemerisSegment objects."""
    if len(text.encode("utf-8")) > max_bytes:
        msg = f"OEM payload exceeds size limit of {max_bytes} bytes"
        raise EphemerisParseError(msg)
    lines = text.splitlines()
    if len(lines) > max_rows:
        msg = f"OEM payload line count {len(lines)} exceeds limit of {max_rows}"
        raise EphemerisParseError(msg)
    segments: list[EphemerisSegment] = []

    mode = "HEADER"
    meta: dict[str, str] = {}
    states: list[EphemerisState] = []
    covariances: list[CovarianceMatrix] = []

    cov_epoch: datetime | None = None
    cov_frame: str | None = None
    cov_values: list[float] = []

    def _flush_cov() -> None:
        nonlocal cov_epoch, cov_frame, cov_values
        if cov_epoch is not None or cov_values:
            if cov_epoch is None:
                msg = "OEM COVARIANCE block missing EPOCH"
                raise EphemerisParseError(msg)
            covariances.append(
                CovarianceMatrix(
                    EPOCH=cov_epoch,
                    COV_REF_FRAME=cov_frame,
                    MATRIX_6X6=_lower_tri_to_6x6(cov_values),
                )
            )
            cov_epoch = None
            cov_frame = None
            cov_values = []

    def _flush_segment() -> None:
        nonlocal meta, states, covariances
        _flush_cov()
        if meta or states:
            segments.append(
                _build_segment(
                    fmt="OEM",
                    meta=meta,
                    states=states,
                    covariances=covariances,
                )
            )
            meta = {}
            states = []
            covariances = []

    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line.upper().startswith("COMMENT"):
            continue
        upper = line.upper()

        if upper == "META_START":
            if states or meta:
                _flush_segment()
            mode = "META"
            continue
        if upper == "META_STOP":
            if mode != "META":
                msg = f"Unexpected META_STOP at line {line_no}"
                raise EphemerisParseError(msg)
            mode = "DATA"
            continue
        if upper == "COVARIANCE_START":
            mode = "COVARIANCE"
            continue
        if upper == "COVARIANCE_STOP":
            _flush_cov()
            mode = "DATA"
            continue

        if mode == "HEADER":
            continue

        if mode == "META":
            kv = _parse_kv(line)
            if kv is None:
                msg = f"Malformed OEM metadata line {line_no}: {raw_line!r}"
                raise EphemerisParseError(msg)
            key, val = kv
            val_clean, _ = _strip_unit_token(val)
            meta[key] = val_clean
            continue

        if mode == "COVARIANCE":
            kv = _parse_kv(line)
            if kv is not None:
                key, val = kv
                if key == "EPOCH":
                    if cov_values:
                        _flush_cov()
                    cov_epoch = _parse_ccsds_timestamp(val)
                elif key == "COV_REF_FRAME":
                    cov_frame = val.strip().upper()
                continue
            try:
                nums = [float(tok) for tok in line.split()]
            except ValueError as exc:
                msg = f"Invalid OEM covariance row at line {line_no}: {raw_line!r}"
                raise EphemerisParseError(msg) from exc
            cov_values.extend(nums)
            continue

        if mode == "DATA":
            tokens = line.split()
            if len(tokens) < 4:
                msg = (
                    f"Expected at least 4 columns (epoch + XYZ) in OEM state row at line "
                    f"{line_no}: {raw_line!r}"
                )
                raise EphemerisParseError(msg)
            epoch = _parse_ccsds_timestamp(tokens[0])
            if len(tokens) >= 7:
                try:
                    vals = [float(tok) for tok in tokens[1:7]]
                except ValueError as exc:
                    msg = f"Invalid numeric values in OEM state row at line {line_no}: {raw_line!r}"
                    raise EphemerisParseError(msg) from exc
                states.append(
                    EphemerisState(
                        EPOCH=epoch,
                        POSITION_KM=(vals[0], vals[1], vals[2]),
                        VELOCITY_KMS=(vals[3], vals[4], vals[5]),
                    )
                )
            else:
                try:
                    pos_vals = [float(tok) for tok in tokens[1:4]]
                except ValueError as exc:
                    msg = f"Invalid numeric values in OEM state row at line {line_no}: {raw_line!r}"
                    raise EphemerisParseError(msg) from exc
                states.append(
                    EphemerisState(
                        EPOCH=epoch,
                        POSITION_KM=(pos_vals[0], pos_vals[1], pos_vals[2]),
                        VELOCITY_KMS=None,
                    )
                )

    _flush_segment()
    if not segments:
        msg = "No ephemeris segments found in CCSDS OEM payload"
        raise EphemerisParseError(msg)
    return segments


def parse_ocm_text(
    text: str,
    *,
    max_bytes: int = DEFAULT_MAX_EPHEMERIS_BYTES,
    max_rows: int = DEFAULT_MAX_EPHEMERIS_ROWS,
) -> list[EphemerisSegment]:
    """Parse a CCSDS OCM KVN text payload (TRAJ and optional COV blocks) into EphemerisSegments."""
    if len(text.encode("utf-8")) > max_bytes:
        msg = f"OCM payload exceeds size limit of {max_bytes} bytes"
        raise EphemerisParseError(msg)
    lines = text.splitlines()
    if len(lines) > max_rows:
        msg = f"OCM payload line count {len(lines)} exceeds limit of {max_rows}"
        raise EphemerisParseError(msg)

    mode = "HEADER"
    global_meta: dict[str, str] = {}
    epoch_tzero: datetime | None = None

    traj_meta: dict[str, str] = {}
    traj_states: list[EphemerisState] = []
    traj_pos_scale = 1.0
    traj_vel_scale = 1.0

    cov_meta: dict[str, str] = {}
    cov_blocks: list[tuple[dict[str, str], list[CovarianceMatrix]]] = []
    current_covs: list[CovarianceMatrix] = []
    cov_pos_scale = 1.0
    cov_vel_scale = 1.0

    phys_props: dict[str, float] = {}
    maneuvers: list[dict[str, object]] = []
    man_meta: dict[str, str] = {}
    man_rows: list[list[str]] = []

    raw_segments: list[tuple[dict[str, str], list[EphemerisState], str | None]] = []

    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line.upper().startswith("COMMENT"):
            continue
        upper = line.upper()

        if upper == "META_START":
            mode = "META"
            continue
        if upper == "META_STOP":
            if "EPOCH_TZERO" in global_meta:
                epoch_tzero = _parse_ccsds_timestamp(global_meta["EPOCH_TZERO"])
            mode = "BODY"
            continue
        if upper == "TRAJ_START":
            mode = "TRAJ"
            traj_meta = {}
            traj_states = []
            traj_pos_scale = 1.0
            traj_vel_scale = 1.0
            continue
        if upper == "TRAJ_STOP":
            merged_meta = {
                "OBJECT_NAME": global_meta.get("OBJECT_NAME", "UNKNOWN"),
                "OBJECT_ID": global_meta.get(
                    "INTERNATIONAL_DESIGNATOR",
                    global_meta.get("OBJECT_DESIGNATOR", ""),
                ),
                "TIME_SYSTEM": global_meta.get("TIME_SYSTEM", "UTC"),
                "CENTER_NAME": traj_meta.get("CENTER_NAME", "EARTH"),
                "REF_FRAME": traj_meta.get("TRAJ_REF_FRAME", "TEME"),
                "INTERPOLATION": traj_meta.get("INTERPOLATION", "HERMITE"),
            }
            if "INTERPOLATION_DEGREE" in traj_meta:
                merged_meta["INTERPOLATION_DEGREE"] = traj_meta["INTERPOLATION_DEGREE"]
            if "USEABLE_START_TIME" in traj_meta:
                merged_meta["USEABLE_START_TIME"] = _parse_epoch_or_offset(
                    traj_meta["USEABLE_START_TIME"], epoch_tzero
                ).isoformat()
            if "USEABLE_STOP_TIME" in traj_meta:
                merged_meta["USEABLE_STOP_TIME"] = _parse_epoch_or_offset(
                    traj_meta["USEABLE_STOP_TIME"], epoch_tzero
                ).isoformat()
            raw_segments.append((merged_meta, traj_states, traj_meta.get("TRAJ_ID")))
            mode = "BODY"
            continue
        if upper == "COV_START":
            mode = "COV"
            cov_meta = {}
            current_covs = []
            cov_pos_scale = 1.0
            cov_vel_scale = 1.0
            continue
        if upper == "COV_STOP":
            cov_blocks.append((cov_meta, current_covs))
            mode = "BODY"
            continue
        if upper == "PHYS_START":
            mode = "PHYS"
            continue
        if upper == "PHYS_STOP":
            mode = "BODY"
            continue
        if upper == "MAN_START":
            mode = "MAN"
            man_meta = {}
            man_rows = []
            continue
        if upper == "MAN_STOP":
            maneuvers.append({"meta": dict(man_meta), "rows": list(man_rows)})
            mode = "BODY"
            continue

        if mode == "META":
            kv = _parse_kv(line)
            if kv is not None:
                key, val = kv
                val_clean, _ = _strip_unit_token(val)
                global_meta[key] = val_clean
            continue

        if mode == "TRAJ":
            kv = _parse_kv(line)
            if kv is not None:
                key, val = kv
                if key == "TRAJ_UNITS":
                    traj_pos_scale, traj_vel_scale = _position_velocity_scales(
                        _parse_unit_list(val)
                    )
                else:
                    val_clean, _ = _strip_unit_token(val)
                    traj_meta[key] = val_clean
                continue

            traj_type = traj_meta.get("TRAJ_TYPE", "CARTPV").upper()
            if traj_type not in {"CARTPV", "CARTPVA"}:
                msg = f"Unsupported OCM TRAJ_TYPE {traj_type!r}; expected CARTPV or CARTPVA"
                raise EphemerisParseError(msg)

            tokens = line.split()
            if len(tokens) < 7:
                msg = f"Expected at least 7 columns in OCM TRAJ row at line {line_no}: {raw_line!r}"
                raise EphemerisParseError(msg)
            epoch = _parse_epoch_or_offset(tokens[0], epoch_tzero)
            try:
                vals = [float(tok) for tok in tokens[1:7]]
            except ValueError as exc:
                msg = f"Invalid numeric values in OCM TRAJ row at line {line_no}: {raw_line!r}"
                raise EphemerisParseError(msg) from exc
            traj_states.append(
                EphemerisState(
                    EPOCH=epoch,
                    POSITION_KM=(
                        vals[0] * traj_pos_scale,
                        vals[1] * traj_pos_scale,
                        vals[2] * traj_pos_scale,
                    ),
                    VELOCITY_KMS=(
                        vals[3] * traj_vel_scale,
                        vals[4] * traj_vel_scale,
                        vals[5] * traj_vel_scale,
                    ),
                )
            )
            continue

        if mode == "PHYS":
            kv = _parse_kv(line)
            if kv is not None:
                key, val = kv
                val_clean, _ = _strip_unit_token(val)
                with contextlib.suppress(ValueError):
                    phys_props[key] = float(val_clean)
            continue

        if mode == "MAN":
            kv = _parse_kv(line)
            if kv is not None:
                key, val = kv
                val_clean, _ = _strip_unit_token(val)
                man_meta[key] = val_clean
            else:
                man_rows.append(line.split())
            continue

        if mode == "COV":
            kv = _parse_kv(line)
            if kv is not None:
                key, val = kv
                if key == "COV_UNITS":
                    cov_pos_scale, cov_vel_scale = _position_velocity_scales(_parse_unit_list(val))
                else:
                    val_clean, _ = _strip_unit_token(val)
                    cov_meta[key] = val_clean
                continue

            tokens = line.split()
            if len(tokens) < 22:
                msg = (
                    f"Expected epoch + 21 lower-triangular values in OCM COV row at line {line_no}"
                )
                raise EphemerisParseError(msg)
            epoch = _parse_epoch_or_offset(tokens[0], epoch_tzero)
            try:
                cov_vals = [float(tok) for tok in tokens[1:22]]
            except ValueError as exc:
                msg = f"Invalid numeric values in OCM COV row at line {line_no}: {raw_line!r}"
                raise EphemerisParseError(msg) from exc
            current_covs.append(
                CovarianceMatrix(
                    EPOCH=epoch,
                    COV_REF_FRAME=cov_meta.get("COV_REF_FRAME"),
                    MATRIX_6X6=_lower_tri_to_6x6(
                        cov_vals,
                        pos_scale=cov_pos_scale,
                        vel_scale=cov_vel_scale,
                    ),
                )
            )

    if not raw_segments:
        msg = "No TRAJ blocks found in CCSDS OCM payload"
        raise EphemerisParseError(msg)

    # Match each COV block to its owning TRAJ segment via COV_BASIS_ID / TRAJ_ID first,
    # otherwise by epoch containment (with nearest-segment fallback).
    seg_covs: list[list[CovarianceMatrix]] = [[] for _ in raw_segments]
    traj_id_to_idx: dict[str, int] = {
        tid: idx for idx, (_m, _s, tid) in enumerate(raw_segments) if tid
    }
    seg_bounds: list[tuple[datetime, datetime]] = [
        (states[0].EPOCH, states[-1].EPOCH) for _m, states, _tid in raw_segments if states
    ]

    for c_meta, c_rows in cov_blocks:
        if not c_rows:
            continue
        basis_id = c_meta.get("COV_BASIS_ID")
        if basis_id and basis_id in traj_id_to_idx:
            seg_covs[traj_id_to_idx[basis_id]].extend(c_rows)
            continue
        for cov_row in c_rows:
            matched_any = False
            for idx, (seg_start, seg_stop) in enumerate(seg_bounds):
                if seg_start <= cov_row.EPOCH <= seg_stop:
                    seg_covs[idx].append(cov_row)
                    matched_any = True
            if not matched_any and seg_bounds:
                best_idx = min(
                    range(len(seg_bounds)),
                    key=lambda idx: min(
                        abs((cov_row.EPOCH - seg_bounds[idx][0]).total_seconds()),
                        abs((cov_row.EPOCH - seg_bounds[idx][1]).total_seconds()),
                    ),
                )
                seg_covs[best_idx].append(cov_row)

    segments: list[EphemerisSegment] = []
    for idx, (seg_meta, seg_states, _tid) in enumerate(raw_segments):
        segments.append(
            _build_segment(
                fmt="OCM",
                meta=seg_meta,
                states=seg_states,
                covariances=seg_covs[idx],
                physical_properties=phys_props,
                maneuvers=maneuvers,
            )
        )
    return segments


def parse_ephemeris_text(
    text: str,
    *,
    max_bytes: int = DEFAULT_MAX_EPHEMERIS_BYTES,
    max_rows: int = DEFAULT_MAX_EPHEMERIS_ROWS,
) -> list[EphemerisSegment]:
    """Auto-detect CCSDS OEM vs OCM KVN format and parse into EphemerisSegment objects."""
    if len(text.encode("utf-8")) > max_bytes:
        msg = f"Ephemeris payload exceeds size limit of {max_bytes} bytes"
        raise EphemerisParseError(msg)
    for raw_line in text.splitlines():
        line = raw_line.strip().upper()
        if not line or line.startswith("COMMENT"):
            continue
        if line.startswith("CCSDS_OEM_VERS"):
            return parse_oem_text(text, max_bytes=max_bytes, max_rows=max_rows)
        if line.startswith("CCSDS_OCM_VERS"):
            return parse_ocm_text(text, max_bytes=max_bytes, max_rows=max_rows)
        break
    msg = "Unrecognized ephemeris header; expected CCSDS_OEM_VERS or CCSDS_OCM_VERS"
    raise EphemerisParseError(msg)


def load_ephemeris_file(
    path: Path | str,
    *,
    max_bytes: int = DEFAULT_MAX_EPHEMERIS_BYTES,
    max_rows: int = DEFAULT_MAX_EPHEMERIS_ROWS,
) -> list[EphemerisSegment]:
    """Read and parse a local CCSDS OEM or OCM KVN file."""
    target = Path(path)
    if not target.is_file():
        msg = f"Ephemeris file does not exist: {target}"
        raise EphemerisParseError(msg)
    file_size = target.stat().st_size
    if file_size > max_bytes:
        msg = f"Ephemeris file {target} size {file_size} bytes exceeds limit of {max_bytes} bytes"
        raise EphemerisParseError(msg)
    return parse_ephemeris_text(
        target.read_text(encoding="utf-8-sig"), max_bytes=max_bytes, max_rows=max_rows
    )


def load_ephemeris_path(
    path: Path | str,
    *,
    max_bytes: int = DEFAULT_MAX_EPHEMERIS_BYTES,
    max_rows: int = DEFAULT_MAX_EPHEMERIS_ROWS,
) -> EphemerisLoadResult:
    """Load a single CCSDS OEM/OCM file or a directory of OEM/OCM files with SHA-256 hash."""
    target = Path(path)
    if not target.exists():
        msg = f"Ephemeris path does not exist: {target}"
        raise EphemerisParseError(msg)

    if target.is_file():
        file_size = target.stat().st_size
        if file_size > max_bytes:
            msg = (
                f"Ephemeris file {target} size {file_size} bytes exceeds limit of {max_bytes} bytes"
            )
            raise EphemerisParseError(msg)
        raw_bytes = target.read_bytes()
        segments = parse_ephemeris_text(
            raw_bytes.decode("utf-8-sig"), max_bytes=max_bytes, max_rows=max_rows
        )
        digest = hashlib.sha256(raw_bytes).hexdigest()
        return EphemerisLoadResult(
            segments=segments,
            raw_sha256=digest,
            source_files=(target,),
        )

    if target.is_dir():
        files = sorted(
            p
            for p in target.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EPHEMERIS_SUFFIXES
        )
        if not files:
            exts = ", ".join(sorted(SUPPORTED_EPHEMERIS_SUFFIXES))
            msg = f"No ephemeris files ({exts}) found in directory: {target}"
            raise EphemerisParseError(msg)

        all_segments: list[EphemerisSegment] = []
        hasher = hashlib.sha256()
        for file_path in files:
            file_size = file_path.stat().st_size
            if file_size > max_bytes:
                msg = (
                    f"Ephemeris file {file_path} size {file_size} bytes exceeds "
                    f"limit of {max_bytes} bytes"
                )
                raise EphemerisParseError(msg)
            raw_bytes = file_path.read_bytes()
            file_sha = hashlib.sha256(raw_bytes).hexdigest()
            hasher.update(f"{file_path.name}:{file_sha}\n".encode())
            all_segments.extend(
                parse_ephemeris_text(
                    raw_bytes.decode("utf-8-sig"), max_bytes=max_bytes, max_rows=max_rows
                )
            )

        logger.info(
            "Loaded %d ephemeris segment(s) from %d file(s) in %s",
            len(all_segments),
            len(files),
            target,
        )
        return EphemerisLoadResult(
            segments=all_segments,
            raw_sha256=hasher.hexdigest(),
            source_files=tuple(files),
        )

    msg = f"Unsupported ephemeris path (not a file or directory): {target}"
    raise EphemerisParseError(msg)
