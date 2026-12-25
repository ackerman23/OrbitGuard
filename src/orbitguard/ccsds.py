"""Full CCSDS CDM (508.0-B-1) & ODM (502.0-B-3) KVN/XML read/write + SANA NDM/XML validation.

Isolated I/O-free parser/serializer module: depends only on stdlib (xml.etree.ElementTree),
NumPy, Pydantic v2, orbitguard.models, and orbitguard.ephemeris.
"""

from __future__ import annotations

import importlib
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from orbitguard.ephemeris import EphemerisParseError, parse_ocm_text, parse_oem_text
from orbitguard.models import (
    ConjunctionCandidate,
    CovarianceMatrix,
    EphemerisSegment,
    EphemerisState,
    OMMRecord,
    normalize_ephemeris_frame,
)

NDMXML_NS = "urn:ccsds:schema:ndmxml"
DEFAULT_MAX_CCSDS_BYTES = 25 * 1024 * 1024

_CDM_COV_KEYS: tuple[str, ...] = (
    "CR_R",
    "CT_R",
    "CT_T",
    "CN_R",
    "CN_T",
    "CN_N",
    "CRDOT_R",
    "CRDOT_T",
    "CRDOT_N",
    "CRDOT_RDOT",
    "CTDOT_R",
    "CTDOT_T",
    "CTDOT_N",
    "CTDOT_RDOT",
    "CTDOT_TDOT",
    "CNDOT_R",
    "CNDOT_T",
    "CNDOT_N",
    "CNDOT_RDOT",
    "CNDOT_TDOT",
    "CNDOT_NDOT",
)
_ODM_COV_KEYS: tuple[str, ...] = (
    "CX_X",
    "CY_X",
    "CY_Y",
    "CZ_X",
    "CZ_Y",
    "CZ_Z",
    "CX_DOT_X",
    "CX_DOT_Y",
    "CX_DOT_Z",
    "CX_DOT_X_DOT",
    "CY_DOT_X",
    "CY_DOT_Y",
    "CY_DOT_Z",
    "CY_DOT_X_DOT",
    "CY_DOT_Y_DOT",
    "CZ_DOT_X",
    "CZ_DOT_Y",
    "CZ_DOT_Z",
    "CZ_DOT_X_DOT",
    "CZ_DOT_Y_DOT",
    "CZ_DOT_Z_DOT",
)
_NUM_UNIT_RE = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(?:\[([^\]]+)\])?$")


class CCSDSParseError(ValueError):
    """Raised when a CCSDS KVN or XML document cannot be parsed or fails model validation."""


class CCSDSValidationError(ValueError):
    """Raised when a CCSDS XML document violates SANA NDM/XML structure, XSD, or safety rules."""


def _norm_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _fmt_ccsds_time(dt: datetime) -> str:
    return _norm_utc(dt).strftime("%Y-%m-%dT%H:%M:%S.%f")


def _fmt_float(val: float) -> str:
    return f"{float(val):.17g}"


def _parse_ccsds_dt(raw: str) -> datetime:
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        msg = f"Invalid CCSDS timestamp {raw!r}: {exc}"
        raise CCSDSParseError(msg) from exc
    return _norm_utc(dt)


def _parse_num_unit(raw: str) -> tuple[float, str]:
    m = _NUM_UNIT_RE.match(raw.strip())
    if not m:
        msg = f"Invalid numeric CCSDS value {raw!r}"
        raise CCSDSParseError(msg)
    val = float(m.group(1))
    if not math.isfinite(val):
        msg = f"Non-finite CCSDS numeric value {raw!r}"
        raise CCSDSParseError(msg)
    return val, (m.group(2) or "").strip().lower()


def _to_meters(raw: str, default_unit: str = "m") -> float:
    val, unit = _parse_num_unit(raw)
    u = unit or default_unit
    if u == "km":
        return val * 1000.0
    if u == "m":
        return val
    msg = f"Unsupported distance unit {u!r} in {raw!r}"
    raise CCSDSParseError(msg)


def _to_ms(raw: str, default_unit: str = "m/s") -> float:
    val, unit = _parse_num_unit(raw)
    u = unit or default_unit
    if u == "km/s":
        return val * 1000.0
    if u == "m/s":
        return val
    msg = f"Unsupported velocity unit {u!r} in {raw!r}"
    raise CCSDSParseError(msg)


def _to_km(raw: str, default_unit: str = "km") -> float:
    val, unit = _parse_num_unit(raw)
    u = unit or default_unit
    if u == "m":
        return val * 1e-3
    if u == "km":
        return val
    msg = f"Unsupported position unit {u!r} in {raw!r}"
    raise CCSDSParseError(msg)


def _to_kms(raw: str, default_unit: str = "km/s") -> float:
    val, unit = _parse_num_unit(raw)
    u = unit or default_unit
    if u == "m/s":
        return val * 1e-3
    if u == "km/s":
        return val
    msg = f"Unsupported velocity unit {u!r} in {raw!r}"
    raise CCSDSParseError(msg)


def _lower21_to_6x6(
    vals: Sequence[float],
) -> tuple[
    tuple[float, float, float, float, float, float],
    tuple[float, float, float, float, float, float],
    tuple[float, float, float, float, float, float],
    tuple[float, float, float, float, float, float],
    tuple[float, float, float, float, float, float],
    tuple[float, float, float, float, float, float],
]:
    if len(vals) != 21:
        msg = f"Expected 21 lower-triangular covariance entries, got {len(vals)}"
        raise CCSDSParseError(msg)
    mat = [[0.0] * 6 for _ in range(6)]
    idx = 0
    for r in range(6):
        for c in range(r + 1):
            v = float(vals[idx])
            mat[r][c] = v
            mat[c][r] = v
            idx += 1
    return (
        (mat[0][0], mat[0][1], mat[0][2], mat[0][3], mat[0][4], mat[0][5]),
        (mat[1][0], mat[1][1], mat[1][2], mat[1][3], mat[1][4], mat[1][5]),
        (mat[2][0], mat[2][1], mat[2][2], mat[2][3], mat[2][4], mat[2][5]),
        (mat[3][0], mat[3][1], mat[3][2], mat[3][3], mat[3][4], mat[3][5]),
        (mat[4][0], mat[4][1], mat[4][2], mat[4][3], mat[4][4], mat[4][5]),
        (mat[5][0], mat[5][1], mat[5][2], mat[5][3], mat[5][4], mat[5][5]),
    )


def _mat6_to_lower21(
    mat: Sequence[Sequence[float]],
) -> list[float]:
    return [float(mat[r][c]) for r in range(6) for c in range(r + 1)]


def _check_psd_6x6(mat: Sequence[Sequence[float]], label: str) -> None:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (6, 6) or not np.all(np.isfinite(arr)):
        msg = f"{label} must be a finite 6x6 matrix"
        raise CCSDSParseError(msg)
    sym = 0.5 * (arr + arr.T)
    eigs = np.linalg.eigvalsh(sym)
    scale = max(1.0, float(eigs[-1]))
    if float(eigs[0]) < -1e-6 * scale:
        msg = f"{label} is not positive semi-definite (min eigenvalue={float(eigs[0]):.3e})"
        raise CCSDSParseError(msg)


# ---------------------------------------------------------------------------
# Pydantic v2 Models for CDM (508.0-B-1) and OPM (502.0-B-3)
# ---------------------------------------------------------------------------


class CDMObject(BaseModel):
    """Single object segment (OBJECT1 or OBJECT2) in a CCSDS 508.0-B-1 CDM."""

    model_config = ConfigDict(allow_inf_nan=False)

    OBJECT: Literal["OBJECT1", "OBJECT2"]
    OBJECT_DESIGNATOR: str = Field(min_length=1)
    CATALOG_NAME: str = "SATCAT"
    OBJECT_NAME: str = Field(min_length=1)
    INTERNATIONAL_DESIGNATOR: str = "UNKNOWN"
    OBJECT_TYPE: str = "PAYLOAD"
    OPERATOR_ORGANIZATION: str = "NONE"
    EPHEMERIS_NAME: str = "NONE"
    COVARIANCE_METHOD: str = "CALCULATED"
    MANEUVERABLE: str = "N/A"
    REF_FRAME: str = "EME2000"
    POSITION_KM: tuple[float, float, float]
    VELOCITY_KMS: tuple[float, float, float]
    COVARIANCE_RTN_M2: tuple[
        tuple[float, float, float, float, float, float],
        tuple[float, float, float, float, float, float],
        tuple[float, float, float, float, float, float],
        tuple[float, float, float, float, float, float],
        tuple[float, float, float, float, float, float],
        tuple[float, float, float, float, float, float],
    ]

    @field_validator("REF_FRAME", mode="before")
    @classmethod
    def _validate_ref_frame(cls, value: object) -> str:
        if not isinstance(value, str):
            msg = "REF_FRAME must be a string"
            raise ValueError(msg)
        return normalize_ephemeris_frame(value)

    @model_validator(mode="after")
    def _validate_cov_psd(self) -> CDMObject:
        _check_psd_6x6(self.COVARIANCE_RTN_M2, f"{self.OBJECT}.COVARIANCE_RTN_M2")
        return self


class CDMMessage(BaseModel):
    """Validated CCSDS 508.0-B-1 Conjunction Data Message (KVN & XML 505.0-B-2)."""

    model_config = ConfigDict(allow_inf_nan=False)

    CCSDS_CDM_VERS: str = "1.0"
    CREATION_DATE: datetime
    ORIGINATOR: str = Field(min_length=1)
    MESSAGE_ID: str = Field(min_length=1)
    TCA: datetime
    MISS_DISTANCE_M: float = Field(ge=0.0)
    RELATIVE_SPEED_MS: float = Field(ge=0.0)
    RELATIVE_POSITION_RTN_M: tuple[float, float, float]
    RELATIVE_VELOCITY_RTN_MS: tuple[float, float, float]
    COLLISION_PROBABILITY: float | None = Field(default=None, ge=0.0, le=1.0)
    COLLISION_PROBABILITY_METHOD: str | None = None
    OBJECT1: CDMObject
    OBJECT2: CDMObject

    @field_validator("CREATION_DATE", "TCA", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _norm_utc(value)


class OPMMessage(BaseModel):
    """Validated CCSDS 502.0-B-3 Orbit Parameter Message (KVN & XML 505.0-B-2)."""

    model_config = ConfigDict(allow_inf_nan=False)

    CCSDS_OPM_VERS: str = "3.0"
    CREATION_DATE: datetime
    ORIGINATOR: str = Field(min_length=1)
    OBJECT_NAME: str = Field(min_length=1)
    OBJECT_ID: str = ""
    CENTER_NAME: str = "EARTH"
    REF_FRAME: str = "EME2000"
    TIME_SYSTEM: str = "UTC"
    EPOCH: datetime
    POSITION_KM: tuple[float, float, float]
    VELOCITY_KMS: tuple[float, float, float]
    MASS_KG: float | None = Field(default=None, gt=0.0)
    SOLAR_RAD_AREA_M2: float | None = Field(default=None, ge=0.0)
    DRAG_AREA_M2: float | None = Field(default=None, ge=0.0)
    COVARIANCE: CovarianceMatrix | None = None

    @field_validator("REF_FRAME", mode="before")
    @classmethod
    def _validate_ref_frame(cls, value: object) -> str:
        if not isinstance(value, str):
            msg = "REF_FRAME must be a string"
            raise ValueError(msg)
        return normalize_ephemeris_frame(value)

    @field_validator("CREATION_DATE", "EPOCH", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _norm_utc(value)


# ---------------------------------------------------------------------------
# Safe XML Parsing & SANA NDM/XML 505.0-B-2 Validation
# ---------------------------------------------------------------------------


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _parse_xml_safe(xml_text: str, *, max_bytes: int = DEFAULT_MAX_CCSDS_BYTES) -> ET.Element:
    if len(xml_text.encode("utf-8")) > max_bytes:
        msg = f"CCSDS XML payload exceeds size limit of {max_bytes} bytes"
        raise CCSDSValidationError(msg)
    upper = xml_text.upper()
    if "<!DOCTYPE" in upper or "<!ENTITY" in upper:
        msg = "XML DOCTYPE/ENTITY declarations are forbidden in CCSDS documents (XXE protection)"
        raise CCSDSValidationError(msg)
    try:
        return ET.fromstring(xml_text)
    except ET.ParseError as exc:
        msg = f"Malformed CCSDS XML document: {exc}"
        raise CCSDSValidationError(msg) from exc


def _child_by_local(elem: ET.Element, name: str) -> ET.Element | None:
    for child in elem:
        if _local_tag(child.tag) == name:
            return child
    return None


def _children_by_local(elem: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in elem if _local_tag(child.tag) == name]


def _text_by_local(elem: ET.Element, name: str) -> str | None:
    node = _child_by_local(elem, name)
    if node is None or node.text is None:
        return None
    val = node.text.strip()
    return val if val else None


def _require_text(elem: ET.Element, name: str, context: str) -> str:
    val = _text_by_local(elem, name)
    if val is None:
        msg = f"Missing required XML element <{name}> in {context}"
        raise CCSDSValidationError(msg)
    return val


def validate_ccsds_xml(
    xml_text: str,
    *,
    expected_root: Literal["cdm", "oem", "ocm", "opm", "omm"] | None = None,
    xsd_path: Path | str | None = None,
) -> str:
    """Validate a CCSDS NDM/XML (505.0-B-2) document against SANA rules (and optional XSD).

    Returns the validated lowercase root message type (``cdm``, ``oem``, ``ocm``, ``opm``, ``omm``).
    """
    root = _parse_xml_safe(xml_text)
    root_name = _local_tag(root.tag)
    allowed = {"cdm", "oem", "ocm", "opm", "omm"}
    if root_name not in allowed:
        msg = f"Unexpected CCSDS XML root <{root_name}>; expected one of {sorted(allowed)}"
        raise CCSDSValidationError(msg)
    if expected_root is not None and root_name != expected_root:
        msg = f"Expected CCSDS XML root <{expected_root}>, got <{root_name}>"
        raise CCSDSValidationError(msg)

    if not root.tag.startswith(f"{{{NDMXML_NS}}}"):
        msg = f"CCSDS XML root must declare SANA namespace {NDMXML_NS!r}"
        raise CCSDSValidationError(msg)

    expected_id = f"CCSDS_{root_name.upper()}_VERS"
    if root.attrib.get("id") != expected_id:
        msg = f"CCSDS XML root attribute id must be {expected_id!r}, got {root.attrib.get('id')!r}"
        raise CCSDSValidationError(msg)
    if not root.attrib.get("version"):
        msg = f"CCSDS XML root <{root_name}> missing required 'version' attribute"
        raise CCSDSValidationError(msg)

    header = _child_by_local(root, "header")
    body = _child_by_local(root, "body")
    if header is None or body is None:
        msg = f"CCSDS <{root_name}> must contain both <header> and <body>"
        raise CCSDSValidationError(msg)

    _parse_ccsds_dt(_require_text(header, "CREATION_DATE", f"<{root_name}>/<header>"))
    _require_text(header, "ORIGINATOR", f"<{root_name}>/<header>")

    if root_name == "cdm":
        _require_text(header, "MESSAGE_ID", "<cdm>/<header>")
        rel_meta = _child_by_local(body, "relativeMetadataData")
        if rel_meta is None:
            msg = "CCSDS <cdm>/<body> missing <relativeMetadataData>"
            raise CCSDSValidationError(msg)
        _parse_ccsds_dt(_require_text(rel_meta, "TCA", "<relativeMetadataData>"))
        _require_text(rel_meta, "MISS_DISTANCE", "<relativeMetadataData>")
        segs = _children_by_local(body, "segment")
        if len(segs) != 2:
            msg = f"CCSDS <cdm>/<body> must contain exactly 2 <segment> blocks, got {len(segs)}"
            raise CCSDSValidationError(msg)
        for idx, seg in enumerate(segs, start=1):
            meta = _child_by_local(seg, "metadata")
            data = _child_by_local(seg, "data")
            if meta is None or data is None:
                msg = f"CDM <segment> #{idx} must contain <metadata> and <data>"
                raise CCSDSValidationError(msg)
            _require_text(meta, "OBJECT", f"CDM segment #{idx}/metadata")
            _require_text(meta, "OBJECT_DESIGNATOR", f"CDM segment #{idx}/metadata")
            if _child_by_local(data, "stateVector") is None:
                msg = f"CDM segment #{idx}/data missing <stateVector>"
                raise CCSDSValidationError(msg)
            if _child_by_local(data, "covarianceMatrix") is None:
                msg = f"CDM segment #{idx}/data missing <covarianceMatrix>"
                raise CCSDSValidationError(msg)
    else:
        segs = _children_by_local(body, "segment")
        if not segs:
            msg = f"CCSDS <{root_name}>/<body> must contain at least one <segment>"
            raise CCSDSValidationError(msg)
        for idx, seg in enumerate(segs, start=1):
            if _child_by_local(seg, "metadata") is None or _child_by_local(seg, "data") is None:
                msg = f"CCSDS <{root_name}> segment #{idx} must contain <metadata> and <data>"
                raise CCSDSValidationError(msg)

    if xsd_path is not None:
        try:
            lxml_etree = importlib.import_module("lxml.etree")
        except ImportError as exc:
            msg = "External XSD validation requires 'lxml' to be installed"
            raise CCSDSValidationError(msg) from exc
        schema_doc = lxml_etree.parse(str(xsd_path))
        schema = lxml_etree.XMLSchema(schema_doc)
        doc = lxml_etree.fromstring(xml_text.encode("utf-8"))
        if not schema.validate(doc):
            msg = f"SANA XSD validation failed: {schema.error_log.last_error}"
            raise CCSDSValidationError(msg)

    return root_name


# ---------------------------------------------------------------------------
# CDM (508.0-B-1) KVN & XML Read/Write + Candidate Export
# ---------------------------------------------------------------------------


def parse_cdm_kvn(text: str, *, max_bytes: int = DEFAULT_MAX_CCSDS_BYTES) -> CDMMessage:
    """Parse a CCSDS 508.0-B-1 CDM KVN payload into a validated CDMMessage."""
    if len(text.encode("utf-8")) > max_bytes:
        msg = f"CDM KVN payload exceeds size limit of {max_bytes} bytes"
        raise CCSDSParseError(msg)

    header: dict[str, str] = {}
    objs: list[dict[str, str]] = [{}, {}]
    current = -1

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.upper().startswith("COMMENT"):
            continue
        if "=" not in line:
            continue
        key, val = (part.strip() for part in line.split("=", 1))
        key_u = key.upper()
        if key_u == "OBJECT":
            val_u = val.upper()
            if val_u == "OBJECT1":
                current = 0
                objs[0]["OBJECT"] = "OBJECT1"
            elif val_u == "OBJECT2":
                current = 1
                objs[1]["OBJECT"] = "OBJECT2"
            else:
                msg = f"Unexpected CDM OBJECT value: {val!r}"
                raise CCSDSParseError(msg)
            continue
        if current == -1:
            header[key_u] = val
        else:
            objs[current][key_u] = val

    if "CCSDS_CDM_VERS" not in header:
        msg = "Missing CCSDS_CDM_VERS header in CDM KVN"
        raise CCSDSParseError(msg)
    for req in ("CREATION_DATE", "ORIGINATOR", "MESSAGE_ID", "TCA"):
        if req not in header:
            msg = f"Missing required CDM header field {req}"
            raise CCSDSParseError(msg)

    def _build_obj(m: dict[str, str], label: Literal["OBJECT1", "OBJECT2"]) -> CDMObject:
        for req in ("OBJECT_DESIGNATOR", "OBJECT_NAME", "X", "Y", "Z", "X_DOT", "Y_DOT", "Z_DOT"):
            if req not in m:
                msg = f"Missing required CDM {label} field {req}"
                raise CCSDSParseError(msg)
        cov_vals = []
        for ckey in _CDM_COV_KEYS:
            raw_c = m.get(ckey)
            if raw_c is None:
                cov_vals.append(0.0)
            else:
                v, unit = _parse_num_unit(raw_c)
                cov_vals.append(v * 1e6 if "km" in unit else v)
        try:
            return CDMObject(
                OBJECT=label,
                OBJECT_DESIGNATOR=m["OBJECT_DESIGNATOR"],
                CATALOG_NAME=m.get("CATALOG_NAME", "SATCAT"),
                OBJECT_NAME=m["OBJECT_NAME"],
                INTERNATIONAL_DESIGNATOR=m.get("INTERNATIONAL_DESIGNATOR", "UNKNOWN"),
                OBJECT_TYPE=m.get("OBJECT_TYPE", "PAYLOAD"),
                OPERATOR_ORGANIZATION=m.get("OPERATOR_ORGANIZATION", "NONE"),
                EPHEMERIS_NAME=m.get("EPHEMERIS_NAME", "NONE"),
                COVARIANCE_METHOD=m.get("COVARIANCE_METHOD", "CALCULATED"),
                MANEUVERABLE=m.get("MANEUVERABLE", "N/A"),
                REF_FRAME=m.get("REF_FRAME", "EME2000"),
                POSITION_KM=(_to_km(m["X"]), _to_km(m["Y"]), _to_km(m["Z"])),
                VELOCITY_KMS=(_to_kms(m["X_DOT"]), _to_kms(m["Y_DOT"]), _to_kms(m["Z_DOT"])),
                COVARIANCE_RTN_M2=_lower21_to_6x6(cov_vals),
            )
        except ValidationError as exc:
            msg = f"Invalid CDM {label}: {exc}"
            raise CCSDSParseError(msg) from exc

    rel_pos = (
        _to_meters(header.get("RELATIVE_POSITION_R", "0")),
        _to_meters(header.get("RELATIVE_POSITION_T", "0")),
        _to_meters(header.get("RELATIVE_POSITION_N", "0")),
    )
    rel_vel = (
        _to_ms(header.get("RELATIVE_VELOCITY_R", "0")),
        _to_ms(header.get("RELATIVE_VELOCITY_T", "0")),
        _to_ms(header.get("RELATIVE_VELOCITY_N", "0")),
    )
    miss_m = (
        _to_meters(header["MISS_DISTANCE"]) if "MISS_DISTANCE" in header else math.hypot(*rel_pos)
    )
    speed_ms = (
        _to_ms(header["RELATIVE_SPEED"]) if "RELATIVE_SPEED" in header else math.hypot(*rel_vel)
    )
    pc_raw = header.get("COLLISION_PROBABILITY")
    pc_val = _parse_num_unit(pc_raw)[0] if pc_raw is not None else None

    try:
        return CDMMessage(
            CCSDS_CDM_VERS=header["CCSDS_CDM_VERS"],
            CREATION_DATE=_parse_ccsds_dt(header["CREATION_DATE"]),
            ORIGINATOR=header["ORIGINATOR"],
            MESSAGE_ID=header["MESSAGE_ID"],
            TCA=_parse_ccsds_dt(header["TCA"]),
            MISS_DISTANCE_M=miss_m,
            RELATIVE_SPEED_MS=speed_ms,
            RELATIVE_POSITION_RTN_M=rel_pos,
            RELATIVE_VELOCITY_RTN_MS=rel_vel,
            COLLISION_PROBABILITY=pc_val,
            COLLISION_PROBABILITY_METHOD=header.get("COLLISION_PROBABILITY_METHOD"),
            OBJECT1=_build_obj(objs[0], "OBJECT1"),
            OBJECT2=_build_obj(objs[1], "OBJECT2"),
        )
    except ValidationError as exc:
        msg = f"Invalid CDM KVN message: {exc}"
        raise CCSDSParseError(msg) from exc


def parse_cdm_xml(xml_text: str) -> CDMMessage:
    """Validate and parse a CCSDS 508.0-B-1 CDM XML (505.0-B-2) payload."""
    validate_ccsds_xml(xml_text, expected_root="cdm")
    root = _parse_xml_safe(xml_text)
    header = _child_by_local(root, "header")
    body = _child_by_local(root, "body")
    assert header is not None and body is not None
    rel_meta = _child_by_local(body, "relativeMetadataData")
    assert rel_meta is not None
    rel_state = _child_by_local(rel_meta, "relativeStateVector")
    segs = _children_by_local(body, "segment")

    def _read_num_elem(parent: ET.Element | None, tag: str, default: str = "0") -> str:
        if parent is None:
            return default
        node = _child_by_local(parent, tag)
        if node is None or node.text is None:
            return default
        unit = node.attrib.get("units", "")
        return f"{node.text.strip()} [{unit}]" if unit else node.text.strip()

    def _read_obj(seg: ET.Element, label: Literal["OBJECT1", "OBJECT2"]) -> CDMObject:
        meta = _child_by_local(seg, "metadata")
        data = _child_by_local(seg, "data")
        assert meta is not None and data is not None
        sv = _child_by_local(data, "stateVector")
        cov = _child_by_local(data, "covarianceMatrix")
        assert sv is not None and cov is not None
        cov_vals = []
        for ckey in _CDM_COV_KEYS:
            node = _child_by_local(cov, ckey)
            if node is None or node.text is None:
                cov_vals.append(0.0)
            else:
                v = float(node.text.strip())
                unit = node.attrib.get("units", "").lower()
                cov_vals.append(v * 1e6 if "km" in unit else v)
        try:
            return CDMObject(
                OBJECT=label,
                OBJECT_DESIGNATOR=_require_text(meta, "OBJECT_DESIGNATOR", label),
                CATALOG_NAME=_text_by_local(meta, "CATALOG_NAME") or "SATCAT",
                OBJECT_NAME=_require_text(meta, "OBJECT_NAME", label),
                INTERNATIONAL_DESIGNATOR=(
                    _text_by_local(meta, "INTERNATIONAL_DESIGNATOR") or "UNKNOWN"
                ),
                OBJECT_TYPE=_text_by_local(meta, "OBJECT_TYPE") or "PAYLOAD",
                OPERATOR_ORGANIZATION=_text_by_local(meta, "OPERATOR_ORGANIZATION") or "NONE",
                EPHEMERIS_NAME=_text_by_local(meta, "EPHEMERIS_NAME") or "NONE",
                COVARIANCE_METHOD=_text_by_local(meta, "COVARIANCE_METHOD") or "CALCULATED",
                MANEUVERABLE=_text_by_local(meta, "MANEUVERABLE") or "N/A",
                REF_FRAME=_text_by_local(meta, "REF_FRAME") or "EME2000",
                POSITION_KM=(
                    _to_km(_read_num_elem(sv, "X")),
                    _to_km(_read_num_elem(sv, "Y")),
                    _to_km(_read_num_elem(sv, "Z")),
                ),
                VELOCITY_KMS=(
                    _to_kms(_read_num_elem(sv, "X_DOT")),
                    _to_kms(_read_num_elem(sv, "Y_DOT")),
                    _to_kms(_read_num_elem(sv, "Z_DOT")),
                ),
                COVARIANCE_RTN_M2=_lower21_to_6x6(cov_vals),
            )
        except ValidationError as exc:
            msg = f"Invalid CDM XML {label}: {exc}"
            raise CCSDSParseError(msg) from exc

    rel_pos = (
        _to_meters(_read_num_elem(rel_state, "RELATIVE_POSITION_R")),
        _to_meters(_read_num_elem(rel_state, "RELATIVE_POSITION_T")),
        _to_meters(_read_num_elem(rel_state, "RELATIVE_POSITION_N")),
    )
    rel_vel = (
        _to_ms(_read_num_elem(rel_state, "RELATIVE_VELOCITY_R")),
        _to_ms(_read_num_elem(rel_state, "RELATIVE_VELOCITY_T")),
        _to_ms(_read_num_elem(rel_state, "RELATIVE_VELOCITY_N")),
    )
    pc_text = _text_by_local(rel_meta, "COLLISION_PROBABILITY")

    try:
        return CDMMessage(
            CCSDS_CDM_VERS=root.attrib.get("version", "1.0"),
            CREATION_DATE=_parse_ccsds_dt(_require_text(header, "CREATION_DATE", "CDM header")),
            ORIGINATOR=_require_text(header, "ORIGINATOR", "CDM header"),
            MESSAGE_ID=_require_text(header, "MESSAGE_ID", "CDM header"),
            TCA=_parse_ccsds_dt(_require_text(rel_meta, "TCA", "CDM relativeMetadataData")),
            MISS_DISTANCE_M=_to_meters(_read_num_elem(rel_meta, "MISS_DISTANCE")),
            RELATIVE_SPEED_MS=_to_ms(_read_num_elem(rel_meta, "RELATIVE_SPEED")),
            RELATIVE_POSITION_RTN_M=rel_pos,
            RELATIVE_VELOCITY_RTN_MS=rel_vel,
            COLLISION_PROBABILITY=float(pc_text) if pc_text is not None else None,
            COLLISION_PROBABILITY_METHOD=_text_by_local(rel_meta, "COLLISION_PROBABILITY_METHOD"),
            OBJECT1=_read_obj(segs[0], "OBJECT1"),
            OBJECT2=_read_obj(segs[1], "OBJECT2"),
        )
    except ValidationError as exc:
        msg = f"Invalid CDM XML message: {exc}"
        raise CCSDSParseError(msg) from exc


def parse_cdm_text(text: str) -> CDMMessage:
    """Auto-detect CCSDS CDM KVN vs XML and return a validated CDMMessage."""
    stripped = text.lstrip()
    if stripped.startswith("<"):
        return parse_cdm_xml(text)
    return parse_cdm_kvn(text)


def write_cdm_kvn(cdm: CDMMessage) -> str:
    """Serialize a CDMMessage to CCSDS 508.0-B-1 KVN format."""
    lines = [
        f"CCSDS_CDM_VERS = {cdm.CCSDS_CDM_VERS}",
        f"CREATION_DATE = {_fmt_ccsds_time(cdm.CREATION_DATE)}",
        f"ORIGINATOR = {cdm.ORIGINATOR}",
        f"MESSAGE_ID = {cdm.MESSAGE_ID}",
        f"TCA = {_fmt_ccsds_time(cdm.TCA)}",
        f"MISS_DISTANCE = {_fmt_float(cdm.MISS_DISTANCE_M)} [m]",
        f"RELATIVE_SPEED = {_fmt_float(cdm.RELATIVE_SPEED_MS)} [m/s]",
        f"RELATIVE_POSITION_R = {_fmt_float(cdm.RELATIVE_POSITION_RTN_M[0])} [m]",
        f"RELATIVE_POSITION_T = {_fmt_float(cdm.RELATIVE_POSITION_RTN_M[1])} [m]",
        f"RELATIVE_POSITION_N = {_fmt_float(cdm.RELATIVE_POSITION_RTN_M[2])} [m]",
        f"RELATIVE_VELOCITY_R = {_fmt_float(cdm.RELATIVE_VELOCITY_RTN_MS[0])} [m/s]",
        f"RELATIVE_VELOCITY_T = {_fmt_float(cdm.RELATIVE_VELOCITY_RTN_MS[1])} [m/s]",
        f"RELATIVE_VELOCITY_N = {_fmt_float(cdm.RELATIVE_VELOCITY_RTN_MS[2])} [m/s]",
    ]
    if cdm.COLLISION_PROBABILITY is not None:
        lines.append(f"COLLISION_PROBABILITY = {_fmt_float(cdm.COLLISION_PROBABILITY)}")
    if cdm.COLLISION_PROBABILITY_METHOD:
        lines.append(f"COLLISION_PROBABILITY_METHOD = {cdm.COLLISION_PROBABILITY_METHOD}")

    for obj in (cdm.OBJECT1, cdm.OBJECT2):
        lines.extend(
            [
                "",
                f"OBJECT = {obj.OBJECT}",
                f"OBJECT_DESIGNATOR = {obj.OBJECT_DESIGNATOR}",
                f"CATALOG_NAME = {obj.CATALOG_NAME}",
                f"OBJECT_NAME = {obj.OBJECT_NAME}",
                f"INTERNATIONAL_DESIGNATOR = {obj.INTERNATIONAL_DESIGNATOR}",
                f"OBJECT_TYPE = {obj.OBJECT_TYPE}",
                f"OPERATOR_ORGANIZATION = {obj.OPERATOR_ORGANIZATION}",
                f"EPHEMERIS_NAME = {obj.EPHEMERIS_NAME}",
                f"COVARIANCE_METHOD = {obj.COVARIANCE_METHOD}",
                f"MANEUVERABLE = {obj.MANEUVERABLE}",
                f"REF_FRAME = {obj.REF_FRAME}",
                f"X = {_fmt_float(obj.POSITION_KM[0])} [km]",
                f"Y = {_fmt_float(obj.POSITION_KM[1])} [km]",
                f"Z = {_fmt_float(obj.POSITION_KM[2])} [km]",
                f"X_DOT = {_fmt_float(obj.VELOCITY_KMS[0])} [km/s]",
                f"Y_DOT = {_fmt_float(obj.VELOCITY_KMS[1])} [km/s]",
                f"Z_DOT = {_fmt_float(obj.VELOCITY_KMS[2])} [km/s]",
            ]
        )
        for key, val in zip(_CDM_COV_KEYS, _mat6_to_lower21(obj.COVARIANCE_RTN_M2), strict=True):
            lines.append(f"{key} = {_fmt_float(val)}")
    return "\n".join(lines) + "\n"


def _xml_sub(
    parent: ET.Element, tag: str, text: str | None = None, attrib: dict[str, str] | None = None
) -> ET.Element:
    elem = ET.SubElement(parent, f"{{{NDMXML_NS}}}{tag}", attrib or {})
    if text is not None:
        elem.text = text
    return elem


def _serialize_xml(root: ET.Element) -> str:
    ET.register_namespace("", NDMXML_NS)
    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def write_cdm_xml(cdm: CDMMessage) -> str:
    """Serialize a CDMMessage to SANA-compliant CCSDS 505.0-B-2 NDM/XML."""
    root = ET.Element(
        f"{{{NDMXML_NS}}}cdm",
        {"id": "CCSDS_CDM_VERS", "version": cdm.CCSDS_CDM_VERS},
    )
    header = _xml_sub(root, "header")
    _xml_sub(header, "CREATION_DATE", _fmt_ccsds_time(cdm.CREATION_DATE))
    _xml_sub(header, "ORIGINATOR", cdm.ORIGINATOR)
    _xml_sub(header, "MESSAGE_ID", cdm.MESSAGE_ID)

    body = _xml_sub(root, "body")
    rel = _xml_sub(body, "relativeMetadataData")
    _xml_sub(rel, "TCA", _fmt_ccsds_time(cdm.TCA))
    _xml_sub(rel, "MISS_DISTANCE", _fmt_float(cdm.MISS_DISTANCE_M), {"units": "m"})
    _xml_sub(rel, "RELATIVE_SPEED", _fmt_float(cdm.RELATIVE_SPEED_MS), {"units": "m/s"})
    rsv = _xml_sub(rel, "relativeStateVector")
    _xml_sub(rsv, "RELATIVE_POSITION_R", _fmt_float(cdm.RELATIVE_POSITION_RTN_M[0]), {"units": "m"})
    _xml_sub(rsv, "RELATIVE_POSITION_T", _fmt_float(cdm.RELATIVE_POSITION_RTN_M[1]), {"units": "m"})
    _xml_sub(rsv, "RELATIVE_POSITION_N", _fmt_float(cdm.RELATIVE_POSITION_RTN_M[2]), {"units": "m"})
    _xml_sub(
        rsv, "RELATIVE_VELOCITY_R", _fmt_float(cdm.RELATIVE_VELOCITY_RTN_MS[0]), {"units": "m/s"}
    )
    _xml_sub(
        rsv, "RELATIVE_VELOCITY_T", _fmt_float(cdm.RELATIVE_VELOCITY_RTN_MS[1]), {"units": "m/s"}
    )
    _xml_sub(
        rsv, "RELATIVE_VELOCITY_N", _fmt_float(cdm.RELATIVE_VELOCITY_RTN_MS[2]), {"units": "m/s"}
    )
    if cdm.COLLISION_PROBABILITY is not None:
        _xml_sub(rel, "COLLISION_PROBABILITY", _fmt_float(cdm.COLLISION_PROBABILITY))
    if cdm.COLLISION_PROBABILITY_METHOD:
        _xml_sub(rel, "COLLISION_PROBABILITY_METHOD", cdm.COLLISION_PROBABILITY_METHOD)

    for obj in (cdm.OBJECT1, cdm.OBJECT2):
        seg = _xml_sub(body, "segment")
        meta = _xml_sub(seg, "metadata")
        _xml_sub(meta, "OBJECT", obj.OBJECT)
        _xml_sub(meta, "OBJECT_DESIGNATOR", obj.OBJECT_DESIGNATOR)
        _xml_sub(meta, "CATALOG_NAME", obj.CATALOG_NAME)
        _xml_sub(meta, "OBJECT_NAME", obj.OBJECT_NAME)
        _xml_sub(meta, "INTERNATIONAL_DESIGNATOR", obj.INTERNATIONAL_DESIGNATOR)
        _xml_sub(meta, "OBJECT_TYPE", obj.OBJECT_TYPE)
        _xml_sub(meta, "OPERATOR_ORGANIZATION", obj.OPERATOR_ORGANIZATION)
        _xml_sub(meta, "EPHEMERIS_NAME", obj.EPHEMERIS_NAME)
        _xml_sub(meta, "COVARIANCE_METHOD", obj.COVARIANCE_METHOD)
        _xml_sub(meta, "MANEUVERABLE", obj.MANEUVERABLE)
        _xml_sub(meta, "REF_FRAME", obj.REF_FRAME)
        data = _xml_sub(seg, "data")
        sv = _xml_sub(data, "stateVector")
        _xml_sub(sv, "X", _fmt_float(obj.POSITION_KM[0]), {"units": "km"})
        _xml_sub(sv, "Y", _fmt_float(obj.POSITION_KM[1]), {"units": "km"})
        _xml_sub(sv, "Z", _fmt_float(obj.POSITION_KM[2]), {"units": "km"})
        _xml_sub(sv, "X_DOT", _fmt_float(obj.VELOCITY_KMS[0]), {"units": "km/s"})
        _xml_sub(sv, "Y_DOT", _fmt_float(obj.VELOCITY_KMS[1]), {"units": "km/s"})
        _xml_sub(sv, "Z_DOT", _fmt_float(obj.VELOCITY_KMS[2]), {"units": "km/s"})
        cov = _xml_sub(data, "covarianceMatrix")
        for key, val in zip(_CDM_COV_KEYS, _mat6_to_lower21(obj.COVARIANCE_RTN_M2), strict=True):
            _xml_sub(cov, key, _fmt_float(val))
    return _serialize_xml(root)


def candidate_to_cdm(
    candidate: ConjunctionCandidate,
    *,
    message_id: str | None = None,
    obj1_pos_km: tuple[float, float, float] = (0.0, 0.0, 0.0),
    obj1_vel_kms: tuple[float, float, float] = (0.0, 0.0, 0.0),
    obj2_pos_km: tuple[float, float, float] | None = None,
    obj2_vel_kms: tuple[float, float, float] | None = None,
) -> CDMMessage:
    """Convert an OrbitGuard ConjunctionCandidate into a standards-compliant CCSDS CDMMessage."""
    zero_cov = _lower21_to_6x6([0.0] * 21)
    r2 = (
        obj2_pos_km
        if obj2_pos_km is not None
        else (
            obj1_pos_km[0] + candidate.RELATIVE_POSITION_TEME_KM[0],
            obj1_pos_km[1] + candidate.RELATIVE_POSITION_TEME_KM[1],
            obj1_pos_km[2] + candidate.RELATIVE_POSITION_TEME_KM[2],
        )
    )
    v2 = (
        obj2_vel_kms
        if obj2_vel_kms is not None
        else (
            obj1_vel_kms[0] + candidate.RELATIVE_VELOCITY_TEME_KMS[0],
            obj1_vel_kms[1] + candidate.RELATIVE_VELOCITY_TEME_KMS[1],
            obj1_vel_kms[2] + candidate.RELATIVE_VELOCITY_TEME_KMS[2],
        )
    )
    msg_id = (
        message_id
        or f"ORBITGUARD-{candidate.OBJECT1.OBJECT_DESIGNATOR}-{candidate.OBJECT2.OBJECT_DESIGNATOR}"
    )
    return CDMMessage(
        CREATION_DATE=candidate.CREATION_DATE,
        ORIGINATOR=candidate.ORIGINATOR,
        MESSAGE_ID=msg_id,
        TCA=candidate.TCA,
        MISS_DISTANCE_M=candidate.MISS_DISTANCE_KM * 1000.0,
        RELATIVE_SPEED_MS=candidate.RELATIVE_SPEED_KMS * 1000.0,
        RELATIVE_POSITION_RTN_M=(
            candidate.RELATIVE_POSITION_RIC_KM[0] * 1000.0,
            candidate.RELATIVE_POSITION_RIC_KM[1] * 1000.0,
            candidate.RELATIVE_POSITION_RIC_KM[2] * 1000.0,
        ),
        RELATIVE_VELOCITY_RTN_MS=(0.0, 0.0, 0.0),
        COLLISION_PROBABILITY=candidate.COLLISION_PROBABILITY,
        COLLISION_PROBABILITY_METHOD=(
            "FOSTER-1992" if candidate.COLLISION_PROBABILITY is not None else None
        ),
        OBJECT1=CDMObject(
            OBJECT="OBJECT1",
            OBJECT_DESIGNATOR=candidate.OBJECT1.OBJECT_DESIGNATOR,
            OBJECT_NAME=candidate.OBJECT1.OBJECT_NAME,
            INTERNATIONAL_DESIGNATOR=candidate.OBJECT1.INTERNATIONAL_DESIGNATOR or "UNKNOWN",
            REF_FRAME=candidate.REF_FRAME,
            POSITION_KM=obj1_pos_km,
            VELOCITY_KMS=obj1_vel_kms,
            COVARIANCE_RTN_M2=zero_cov,
        ),
        OBJECT2=CDMObject(
            OBJECT="OBJECT2",
            OBJECT_DESIGNATOR=candidate.OBJECT2.OBJECT_DESIGNATOR,
            OBJECT_NAME=candidate.OBJECT2.OBJECT_NAME,
            INTERNATIONAL_DESIGNATOR=candidate.OBJECT2.INTERNATIONAL_DESIGNATOR or "UNKNOWN",
            REF_FRAME=candidate.REF_FRAME,
            POSITION_KM=r2,
            VELOCITY_KMS=v2,
            COVARIANCE_RTN_M2=zero_cov,
        ),
    )


# ---------------------------------------------------------------------------
# OPM (502.0-B-3) KVN & XML Read/Write
# ---------------------------------------------------------------------------


def parse_opm_kvn(text: str, *, max_bytes: int = DEFAULT_MAX_CCSDS_BYTES) -> OPMMessage:
    """Parse a CCSDS 502.0-B-3 OPM KVN payload into a validated OPMMessage."""
    if len(text.encode("utf-8")) > max_bytes:
        msg = f"OPM KVN payload exceeds size limit of {max_bytes} bytes"
        raise CCSDSParseError(msg)
    kv: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.upper().startswith("COMMENT") or "=" not in line:
            continue
        k, v = (part.strip() for part in line.split("=", 1))
        kv[k.upper()] = v

    if "CCSDS_OPM_VERS" not in kv:
        msg = "Missing CCSDS_OPM_VERS header in OPM KVN"
        raise CCSDSParseError(msg)
    for req in (
        "CREATION_DATE",
        "ORIGINATOR",
        "OBJECT_NAME",
        "EPOCH",
        "X",
        "Y",
        "Z",
        "X_DOT",
        "Y_DOT",
        "Z_DOT",
    ):
        if req not in kv:
            msg = f"Missing required OPM field {req}"
            raise CCSDSParseError(msg)

    cov_obj: CovarianceMatrix | None = None
    if any(k in kv for k in _ODM_COV_KEYS):
        cov_vals = [_parse_num_unit(kv.get(k, "0"))[0] for k in _ODM_COV_KEYS]
        mat6 = _lower21_to_6x6(cov_vals)
        _check_psd_6x6(mat6, "OPM.COVARIANCE")
        cov_obj = CovarianceMatrix(
            EPOCH=_parse_ccsds_dt(kv["EPOCH"]),
            COV_REF_FRAME=kv.get("COV_REF_FRAME"),
            MATRIX_6X6=mat6,
        )

    try:
        return OPMMessage(
            CCSDS_OPM_VERS=kv["CCSDS_OPM_VERS"],
            CREATION_DATE=_parse_ccsds_dt(kv["CREATION_DATE"]),
            ORIGINATOR=kv["ORIGINATOR"],
            OBJECT_NAME=kv["OBJECT_NAME"],
            OBJECT_ID=kv.get("OBJECT_ID", ""),
            CENTER_NAME=kv.get("CENTER_NAME", "EARTH"),
            REF_FRAME=kv.get("REF_FRAME", "EME2000"),
            TIME_SYSTEM=kv.get("TIME_SYSTEM", "UTC"),
            EPOCH=_parse_ccsds_dt(kv["EPOCH"]),
            POSITION_KM=(_to_km(kv["X"]), _to_km(kv["Y"]), _to_km(kv["Z"])),
            VELOCITY_KMS=(_to_kms(kv["X_DOT"]), _to_kms(kv["Y_DOT"]), _to_kms(kv["Z_DOT"])),
            MASS_KG=_parse_num_unit(kv["MASS"])[0] if "MASS" in kv else None,
            SOLAR_RAD_AREA_M2=(
                _parse_num_unit(kv["SOLAR_RAD_AREA"])[0] if "SOLAR_RAD_AREA" in kv else None
            ),
            DRAG_AREA_M2=_parse_num_unit(kv["DRAG_AREA"])[0] if "DRAG_AREA" in kv else None,
            COVARIANCE=cov_obj,
        )
    except ValidationError as exc:
        msg = f"Invalid OPM KVN message: {exc}"
        raise CCSDSParseError(msg) from exc


def parse_opm_xml(xml_text: str) -> OPMMessage:
    """Validate and parse a CCSDS 502.0-B-3 OPM XML (505.0-B-2) payload."""
    validate_ccsds_xml(xml_text, expected_root="opm")
    root = _parse_xml_safe(xml_text)
    header = _child_by_local(root, "header")
    body = _child_by_local(root, "body")
    assert header is not None and body is not None
    seg = _children_by_local(body, "segment")[0]
    meta = _child_by_local(seg, "metadata")
    data = _child_by_local(seg, "data")
    assert meta is not None and data is not None
    sv = _child_by_local(data, "stateVector")
    if sv is None:
        msg = "OPM XML missing <stateVector>"
        raise CCSDSParseError(msg)

    epoch = _parse_ccsds_dt(_require_text(sv, "EPOCH", "OPM stateVector"))
    sp = _child_by_local(data, "spacecraftParameters")
    cov_el = _child_by_local(data, "covarianceMatrix")
    cov_obj: CovarianceMatrix | None = None
    if cov_el is not None:
        cov_vals = [float(_text_by_local(cov_el, k) or "0") for k in _ODM_COV_KEYS]
        mat6 = _lower21_to_6x6(cov_vals)
        _check_psd_6x6(mat6, "OPM.COVARIANCE")
        cov_obj = CovarianceMatrix(
            EPOCH=epoch,
            COV_REF_FRAME=_text_by_local(cov_el, "COV_REF_FRAME"),
            MATRIX_6X6=mat6,
        )

    def _opt_float(el: ET.Element | None, tag: str) -> float | None:
        if el is None:
            return None
        val = _text_by_local(el, tag)
        return float(val) if val is not None else None

    try:
        return OPMMessage(
            CCSDS_OPM_VERS=root.attrib.get("version", "3.0"),
            CREATION_DATE=_parse_ccsds_dt(_require_text(header, "CREATION_DATE", "OPM header")),
            ORIGINATOR=_require_text(header, "ORIGINATOR", "OPM header"),
            OBJECT_NAME=_require_text(meta, "OBJECT_NAME", "OPM metadata"),
            OBJECT_ID=_text_by_local(meta, "OBJECT_ID") or "",
            CENTER_NAME=_text_by_local(meta, "CENTER_NAME") or "EARTH",
            REF_FRAME=_text_by_local(meta, "REF_FRAME") or "EME2000",
            TIME_SYSTEM=_text_by_local(meta, "TIME_SYSTEM") or "UTC",
            EPOCH=epoch,
            POSITION_KM=(
                float(_require_text(sv, "X", "OPM stateVector")),
                float(_require_text(sv, "Y", "OPM stateVector")),
                float(_require_text(sv, "Z", "OPM stateVector")),
            ),
            VELOCITY_KMS=(
                float(_require_text(sv, "X_DOT", "OPM stateVector")),
                float(_require_text(sv, "Y_DOT", "OPM stateVector")),
                float(_require_text(sv, "Z_DOT", "OPM stateVector")),
            ),
            MASS_KG=_opt_float(sp, "MASS"),
            SOLAR_RAD_AREA_M2=_opt_float(sp, "SOLAR_RAD_AREA"),
            DRAG_AREA_M2=_opt_float(sp, "DRAG_AREA"),
            COVARIANCE=cov_obj,
        )
    except ValidationError as exc:
        msg = f"Invalid OPM XML message: {exc}"
        raise CCSDSParseError(msg) from exc


def parse_opm_text(text: str) -> OPMMessage:
    """Auto-detect CCSDS OPM KVN vs XML and return a validated OPMMessage."""
    return parse_opm_xml(text) if text.lstrip().startswith("<") else parse_opm_kvn(text)


def write_opm_kvn(opm: OPMMessage) -> str:
    """Serialize an OPMMessage to CCSDS 502.0-B-3 KVN format."""
    lines = [
        f"CCSDS_OPM_VERS = {opm.CCSDS_OPM_VERS}",
        f"CREATION_DATE = {_fmt_ccsds_time(opm.CREATION_DATE)}",
        f"ORIGINATOR = {opm.ORIGINATOR}",
        f"OBJECT_NAME = {opm.OBJECT_NAME}",
        f"OBJECT_ID = {opm.OBJECT_ID}",
        f"CENTER_NAME = {opm.CENTER_NAME}",
        f"REF_FRAME = {opm.REF_FRAME}",
        f"TIME_SYSTEM = {opm.TIME_SYSTEM}",
        f"EPOCH = {_fmt_ccsds_time(opm.EPOCH)}",
        f"X = {_fmt_float(opm.POSITION_KM[0])} [km]",
        f"Y = {_fmt_float(opm.POSITION_KM[1])} [km]",
        f"Z = {_fmt_float(opm.POSITION_KM[2])} [km]",
        f"X_DOT = {_fmt_float(opm.VELOCITY_KMS[0])} [km/s]",
        f"Y_DOT = {_fmt_float(opm.VELOCITY_KMS[1])} [km/s]",
        f"Z_DOT = {_fmt_float(opm.VELOCITY_KMS[2])} [km/s]",
    ]
    if opm.MASS_KG is not None:
        lines.append(f"MASS = {_fmt_float(opm.MASS_KG)} [kg]")
    if opm.SOLAR_RAD_AREA_M2 is not None:
        lines.append(f"SOLAR_RAD_AREA = {_fmt_float(opm.SOLAR_RAD_AREA_M2)} [m**2]")
    if opm.DRAG_AREA_M2 is not None:
        lines.append(f"DRAG_AREA = {_fmt_float(opm.DRAG_AREA_M2)} [m**2]")
    if opm.COVARIANCE is not None:
        if opm.COVARIANCE.COV_REF_FRAME:
            lines.append(f"COV_REF_FRAME = {opm.COVARIANCE.COV_REF_FRAME}")
        for k, v in zip(_ODM_COV_KEYS, _mat6_to_lower21(opm.COVARIANCE.MATRIX_6X6), strict=True):
            lines.append(f"{k} = {_fmt_float(v)}")
    return "\n".join(lines) + "\n"


def write_opm_xml(opm: OPMMessage) -> str:
    """Serialize an OPMMessage to SANA-compliant CCSDS 505.0-B-2 NDM/XML."""
    root = ET.Element(
        f"{{{NDMXML_NS}}}opm",
        {"id": "CCSDS_OPM_VERS", "version": opm.CCSDS_OPM_VERS},
    )
    header = _xml_sub(root, "header")
    _xml_sub(header, "CREATION_DATE", _fmt_ccsds_time(opm.CREATION_DATE))
    _xml_sub(header, "ORIGINATOR", opm.ORIGINATOR)

    body = _xml_sub(root, "body")
    seg = _xml_sub(body, "segment")
    meta = _xml_sub(seg, "metadata")
    _xml_sub(meta, "OBJECT_NAME", opm.OBJECT_NAME)
    _xml_sub(meta, "OBJECT_ID", opm.OBJECT_ID)
    _xml_sub(meta, "CENTER_NAME", opm.CENTER_NAME)
    _xml_sub(meta, "REF_FRAME", opm.REF_FRAME)
    _xml_sub(meta, "TIME_SYSTEM", opm.TIME_SYSTEM)

    data = _xml_sub(seg, "data")
    sv = _xml_sub(data, "stateVector")
    _xml_sub(sv, "EPOCH", _fmt_ccsds_time(opm.EPOCH))
    _xml_sub(sv, "X", _fmt_float(opm.POSITION_KM[0]), {"units": "km"})
    _xml_sub(sv, "Y", _fmt_float(opm.POSITION_KM[1]), {"units": "km"})
    _xml_sub(sv, "Z", _fmt_float(opm.POSITION_KM[2]), {"units": "km"})
    _xml_sub(sv, "X_DOT", _fmt_float(opm.VELOCITY_KMS[0]), {"units": "km/s"})
    _xml_sub(sv, "Y_DOT", _fmt_float(opm.VELOCITY_KMS[1]), {"units": "km/s"})
    _xml_sub(sv, "Z_DOT", _fmt_float(opm.VELOCITY_KMS[2]), {"units": "km/s"})

    if any(x is not None for x in (opm.MASS_KG, opm.SOLAR_RAD_AREA_M2, opm.DRAG_AREA_M2)):
        sp = _xml_sub(data, "spacecraftParameters")
        if opm.MASS_KG is not None:
            _xml_sub(sp, "MASS", _fmt_float(opm.MASS_KG), {"units": "kg"})
        if opm.SOLAR_RAD_AREA_M2 is not None:
            _xml_sub(sp, "SOLAR_RAD_AREA", _fmt_float(opm.SOLAR_RAD_AREA_M2), {"units": "m**2"})
        if opm.DRAG_AREA_M2 is not None:
            _xml_sub(sp, "DRAG_AREA", _fmt_float(opm.DRAG_AREA_M2), {"units": "m**2"})

    if opm.COVARIANCE is not None:
        cov = _xml_sub(data, "covarianceMatrix")
        if opm.COVARIANCE.COV_REF_FRAME:
            _xml_sub(cov, "COV_REF_FRAME", opm.COVARIANCE.COV_REF_FRAME)
        for k, v in zip(_ODM_COV_KEYS, _mat6_to_lower21(opm.COVARIANCE.MATRIX_6X6), strict=True):
            _xml_sub(cov, k, _fmt_float(v))
    return _serialize_xml(root)


# ---------------------------------------------------------------------------
# OMM (502.0-B-3) KVN & XML Read/Write
# ---------------------------------------------------------------------------


def parse_omm_kvn(text: str, *, max_bytes: int = DEFAULT_MAX_CCSDS_BYTES) -> OMMRecord:
    """Parse a CCSDS 502.0-B-3 OMM KVN payload into a validated OMMRecord."""
    if len(text.encode("utf-8")) > max_bytes:
        msg = f"OMM KVN payload exceeds size limit of {max_bytes} bytes"
        raise CCSDSParseError(msg)
    kv: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.upper().startswith("COMMENT") or "=" not in line:
            continue
        k, v = (part.strip() for part in line.split("=", 1))
        kv[k.upper()] = v
    if "CCSDS_OMM_VERS" not in kv:
        msg = "Missing CCSDS_OMM_VERS header in OMM KVN"
        raise CCSDSParseError(msg)
    cleaned: dict[str, object] = {}
    for k, v in kv.items():
        if k in {
            "MEAN_MOTION",
            "ECCENTRICITY",
            "INCLINATION",
            "RA_OF_ASC_NODE",
            "ARG_OF_PERICENTER",
            "MEAN_ANOMALY",
            "BSTAR",
            "MEAN_MOTION_DOT",
            "MEAN_MOTION_DDOT",
        }:
            cleaned[k] = _parse_num_unit(v)[0]
        elif k in {"EPHEMERIS_TYPE", "ELEMENT_SET_NO", "REV_AT_EPOCH"}:
            cleaned[k] = int(_parse_num_unit(v)[0])
        else:
            cleaned[k] = v
    try:
        return OMMRecord.model_validate(cleaned)
    except ValidationError as exc:
        msg = f"Invalid OMM KVN message: {exc}"
        raise CCSDSParseError(msg) from exc


def parse_omm_xml(xml_text: str) -> OMMRecord:
    """Validate and parse a CCSDS 502.0-B-3 OMM XML (505.0-B-2) payload."""
    validate_ccsds_xml(xml_text, expected_root="omm")
    root = _parse_xml_safe(xml_text)
    body = _child_by_local(root, "body")
    assert body is not None
    seg = _children_by_local(body, "segment")[0]
    meta = _child_by_local(seg, "metadata")
    data = _child_by_local(seg, "data")
    assert meta is not None and data is not None
    me = _child_by_local(data, "meanElements")
    tle = _child_by_local(data, "tleParameters")
    if me is None:
        msg = "OMM XML missing <meanElements>"
        raise CCSDSParseError(msg)
    payload: dict[str, object] = {
        "OBJECT_NAME": _require_text(meta, "OBJECT_NAME", "OMM metadata"),
        "OBJECT_ID": _text_by_local(meta, "OBJECT_ID") or "",
        "MEAN_ELEMENT_THEORY": _text_by_local(meta, "MEAN_ELEMENT_THEORY") or "SGP4",
        "EPOCH": _require_text(me, "EPOCH", "OMM meanElements"),
        "MEAN_MOTION": float(_require_text(me, "MEAN_MOTION", "OMM meanElements")),
        "ECCENTRICITY": float(_require_text(me, "ECCENTRICITY", "OMM meanElements")),
        "INCLINATION": float(_require_text(me, "INCLINATION", "OMM meanElements")),
        "RA_OF_ASC_NODE": float(_require_text(me, "RA_OF_ASC_NODE", "OMM meanElements")),
        "ARG_OF_PERICENTER": float(_require_text(me, "ARG_OF_PERICENTER", "OMM meanElements")),
        "MEAN_ANOMALY": float(_require_text(me, "MEAN_ANOMALY", "OMM meanElements")),
    }
    if tle is not None:
        for k in ("NORAD_CAT_ID", "CLASSIFICATION_TYPE"):
            v = _text_by_local(tle, k)
            if v is not None:
                payload[k] = v
        for k in ("EPHEMERIS_TYPE", "ELEMENT_SET_NO", "REV_AT_EPOCH"):
            v = _text_by_local(tle, k)
            if v is not None:
                payload[k] = int(v)
        for k in ("BSTAR", "MEAN_MOTION_DOT", "MEAN_MOTION_DDOT"):
            v = _text_by_local(tle, k)
            if v is not None:
                payload[k] = float(v)
    try:
        return OMMRecord.model_validate(payload)
    except ValidationError as exc:
        msg = f"Invalid OMM XML message: {exc}"
        raise CCSDSParseError(msg) from exc


def parse_omm_text(text: str) -> OMMRecord:
    """Auto-detect CCSDS OMM KVN vs XML and return a validated OMMRecord."""
    return parse_omm_xml(text) if text.lstrip().startswith("<") else parse_omm_kvn(text)


def write_omm_kvn(
    rec: OMMRecord, *, originator: str = "ORBITGUARD", creation_date: datetime | None = None
) -> str:
    """Serialize an OMMRecord to CCSDS 502.0-B-3 KVN format."""
    created = creation_date or datetime.now(UTC)
    lines = [
        "CCSDS_OMM_VERS = 3.0",
        f"CREATION_DATE = {_fmt_ccsds_time(created)}",
        f"ORIGINATOR = {originator}",
        f"OBJECT_NAME = {rec.OBJECT_NAME}",
        f"OBJECT_ID = {rec.OBJECT_ID}",
        "CENTER_NAME = EARTH",
        "REF_FRAME = TEME",
        "TIME_SYSTEM = UTC",
        f"MEAN_ELEMENT_THEORY = {rec.MEAN_ELEMENT_THEORY or 'SGP4'}",
        f"EPOCH = {_fmt_ccsds_time(rec.EPOCH)}",
        f"MEAN_MOTION = {_fmt_float(rec.MEAN_MOTION)}",
        f"ECCENTRICITY = {_fmt_float(rec.ECCENTRICITY)}",
        f"INCLINATION = {_fmt_float(rec.INCLINATION)}",
        f"RA_OF_ASC_NODE = {_fmt_float(rec.RA_OF_ASC_NODE)}",
        f"ARG_OF_PERICENTER = {_fmt_float(rec.ARG_OF_PERICENTER)}",
        f"MEAN_ANOMALY = {_fmt_float(rec.MEAN_ANOMALY)}",
        f"EPHEMERIS_TYPE = {rec.EPHEMERIS_TYPE}",
        f"CLASSIFICATION_TYPE = {rec.CLASSIFICATION_TYPE}",
        f"NORAD_CAT_ID = {rec.NORAD_CAT_ID}",
        f"ELEMENT_SET_NO = {rec.ELEMENT_SET_NO}",
        f"REV_AT_EPOCH = {rec.REV_AT_EPOCH}",
        f"BSTAR = {_fmt_float(rec.BSTAR)}",
        f"MEAN_MOTION_DOT = {_fmt_float(rec.MEAN_MOTION_DOT)}",
        f"MEAN_MOTION_DDOT = {_fmt_float(rec.MEAN_MOTION_DDOT)}",
    ]
    return "\n".join(lines) + "\n"


def write_omm_xml(
    rec: OMMRecord, *, originator: str = "ORBITGUARD", creation_date: datetime | None = None
) -> str:
    """Serialize an OMMRecord to SANA-compliant CCSDS 505.0-B-2 NDM/XML."""
    created = creation_date or datetime.now(UTC)
    root = ET.Element(f"{{{NDMXML_NS}}}omm", {"id": "CCSDS_OMM_VERS", "version": "3.0"})
    header = _xml_sub(root, "header")
    _xml_sub(header, "CREATION_DATE", _fmt_ccsds_time(created))
    _xml_sub(header, "ORIGINATOR", originator)

    body = _xml_sub(root, "body")
    seg = _xml_sub(body, "segment")
    meta = _xml_sub(seg, "metadata")
    _xml_sub(meta, "OBJECT_NAME", rec.OBJECT_NAME)
    _xml_sub(meta, "OBJECT_ID", rec.OBJECT_ID)
    _xml_sub(meta, "CENTER_NAME", "EARTH")
    _xml_sub(meta, "REF_FRAME", "TEME")
    _xml_sub(meta, "TIME_SYSTEM", "UTC")
    _xml_sub(meta, "MEAN_ELEMENT_THEORY", rec.MEAN_ELEMENT_THEORY or "SGP4")

    data = _xml_sub(seg, "data")
    me = _xml_sub(data, "meanElements")
    _xml_sub(me, "EPOCH", _fmt_ccsds_time(rec.EPOCH))
    _xml_sub(me, "MEAN_MOTION", _fmt_float(rec.MEAN_MOTION))
    _xml_sub(me, "ECCENTRICITY", _fmt_float(rec.ECCENTRICITY))
    _xml_sub(me, "INCLINATION", _fmt_float(rec.INCLINATION))
    _xml_sub(me, "RA_OF_ASC_NODE", _fmt_float(rec.RA_OF_ASC_NODE))
    _xml_sub(me, "ARG_OF_PERICENTER", _fmt_float(rec.ARG_OF_PERICENTER))
    _xml_sub(me, "MEAN_ANOMALY", _fmt_float(rec.MEAN_ANOMALY))

    tle = _xml_sub(data, "tleParameters")
    _xml_sub(tle, "EPHEMERIS_TYPE", str(rec.EPHEMERIS_TYPE))
    _xml_sub(tle, "CLASSIFICATION_TYPE", rec.CLASSIFICATION_TYPE)
    _xml_sub(tle, "NORAD_CAT_ID", rec.NORAD_CAT_ID)
    _xml_sub(tle, "ELEMENT_SET_NO", str(rec.ELEMENT_SET_NO))
    _xml_sub(tle, "REV_AT_EPOCH", str(rec.REV_AT_EPOCH))
    _xml_sub(tle, "BSTAR", _fmt_float(rec.BSTAR))
    _xml_sub(tle, "MEAN_MOTION_DOT", _fmt_float(rec.MEAN_MOTION_DOT))
    _xml_sub(tle, "MEAN_MOTION_DDOT", _fmt_float(rec.MEAN_MOTION_DDOT))
    return _serialize_xml(root)


# ---------------------------------------------------------------------------
# OEM & OCM (502.0-B-3) KVN & XML Read/Write
# ---------------------------------------------------------------------------


def write_oem_kvn(
    segments: Sequence[EphemerisSegment],
    *,
    originator: str = "ORBITGUARD",
    creation_date: datetime | None = None,
) -> str:
    """Serialize EphemerisSegment(s) to CCSDS 502.0-B-3 OEM KVN format."""
    if not segments:
        msg = "write_oem_kvn requires at least one EphemerisSegment"
        raise ValueError(msg)
    created = creation_date or datetime.now(UTC)
    lines = [
        "CCSDS_OEM_VERS = 3.0",
        f"CREATION_DATE = {_fmt_ccsds_time(created)}",
        f"ORIGINATOR = {originator}",
    ]
    for seg in segments:
        lines.extend(
            [
                "",
                "META_START",
                f"OBJECT_NAME = {seg.OBJECT_NAME}",
                f"OBJECT_ID = {seg.OBJECT_ID}",
                f"CENTER_NAME = {seg.CENTER_NAME}",
                f"REF_FRAME = {seg.REF_FRAME}",
                f"TIME_SYSTEM = {seg.TIME_SYSTEM}",
                f"START_TIME = {_fmt_ccsds_time(seg.START_TIME)}",
                f"STOP_TIME = {_fmt_ccsds_time(seg.STOP_TIME)}",
            ]
        )
        if seg.USEABLE_START_TIME is not None:
            lines.append(f"USEABLE_START_TIME = {_fmt_ccsds_time(seg.USEABLE_START_TIME)}")
        if seg.USEABLE_STOP_TIME is not None:
            lines.append(f"USEABLE_STOP_TIME = {_fmt_ccsds_time(seg.USEABLE_STOP_TIME)}")
        lines.extend(
            [
                f"INTERPOLATION = {seg.INTERPOLATION}",
                f"INTERPOLATION_DEGREE = {seg.INTERPOLATION_DEGREE}",
                "META_STOP",
                "",
            ]
        )
        for st in seg.STATES:
            row = [
                _fmt_ccsds_time(st.EPOCH),
                _fmt_float(st.POSITION_KM[0]),
                _fmt_float(st.POSITION_KM[1]),
                _fmt_float(st.POSITION_KM[2]),
            ]
            if st.VELOCITY_KMS is not None:
                row.extend(
                    [
                        _fmt_float(st.VELOCITY_KMS[0]),
                        _fmt_float(st.VELOCITY_KMS[1]),
                        _fmt_float(st.VELOCITY_KMS[2]),
                    ]
                )
            lines.append(" ".join(row))
        if seg.COVARIANCES:
            lines.extend(["", "COVARIANCE_START"])
            for cov in seg.COVARIANCES:
                lines.append(f"EPOCH = {_fmt_ccsds_time(cov.EPOCH)}")
                if cov.COV_REF_FRAME:
                    lines.append(f"COV_REF_FRAME = {cov.COV_REF_FRAME}")
                for r in range(6):
                    row_vals = [_fmt_float(cov.MATRIX_6X6[r][c]) for c in range(r + 1)]
                    lines.append(" ".join(row_vals))
            lines.append("COVARIANCE_STOP")
    return "\n".join(lines) + "\n"


def write_oem_xml(
    segments: Sequence[EphemerisSegment],
    *,
    originator: str = "ORBITGUARD",
    creation_date: datetime | None = None,
) -> str:
    """Serialize EphemerisSegment(s) to SANA-compliant CCSDS 505.0-B-2 OEM XML."""
    if not segments:
        msg = "write_oem_xml requires at least one EphemerisSegment"
        raise ValueError(msg)
    created = creation_date or datetime.now(UTC)
    root = ET.Element(f"{{{NDMXML_NS}}}oem", {"id": "CCSDS_OEM_VERS", "version": "3.0"})
    header = _xml_sub(root, "header")
    _xml_sub(header, "CREATION_DATE", _fmt_ccsds_time(created))
    _xml_sub(header, "ORIGINATOR", originator)
    body = _xml_sub(root, "body")

    for seg in segments:
        seg_el = _xml_sub(body, "segment")
        meta = _xml_sub(seg_el, "metadata")
        _xml_sub(meta, "OBJECT_NAME", seg.OBJECT_NAME)
        _xml_sub(meta, "OBJECT_ID", seg.OBJECT_ID)
        _xml_sub(meta, "CENTER_NAME", seg.CENTER_NAME)
        _xml_sub(meta, "REF_FRAME", seg.REF_FRAME)
        _xml_sub(meta, "TIME_SYSTEM", seg.TIME_SYSTEM)
        _xml_sub(meta, "START_TIME", _fmt_ccsds_time(seg.START_TIME))
        if seg.USEABLE_START_TIME is not None:
            _xml_sub(meta, "USEABLE_START_TIME", _fmt_ccsds_time(seg.USEABLE_START_TIME))
        if seg.USEABLE_STOP_TIME is not None:
            _xml_sub(meta, "USEABLE_STOP_TIME", _fmt_ccsds_time(seg.USEABLE_STOP_TIME))
        _xml_sub(meta, "STOP_TIME", _fmt_ccsds_time(seg.STOP_TIME))
        _xml_sub(meta, "INTERPOLATION", seg.INTERPOLATION)
        _xml_sub(meta, "INTERPOLATION_DEGREE", str(seg.INTERPOLATION_DEGREE))

        data = _xml_sub(seg_el, "data")
        for st in seg.STATES:
            sv = _xml_sub(data, "stateVector")
            _xml_sub(sv, "EPOCH", _fmt_ccsds_time(st.EPOCH))
            _xml_sub(sv, "X", _fmt_float(st.POSITION_KM[0]), {"units": "km"})
            _xml_sub(sv, "Y", _fmt_float(st.POSITION_KM[1]), {"units": "km"})
            _xml_sub(sv, "Z", _fmt_float(st.POSITION_KM[2]), {"units": "km"})
            if st.VELOCITY_KMS is not None:
                _xml_sub(sv, "X_DOT", _fmt_float(st.VELOCITY_KMS[0]), {"units": "km/s"})
                _xml_sub(sv, "Y_DOT", _fmt_float(st.VELOCITY_KMS[1]), {"units": "km/s"})
                _xml_sub(sv, "Z_DOT", _fmt_float(st.VELOCITY_KMS[2]), {"units": "km/s"})
        for cov in seg.COVARIANCES:
            cm = _xml_sub(data, "covarianceMatrix")
            _xml_sub(cm, "EPOCH", _fmt_ccsds_time(cov.EPOCH))
            if cov.COV_REF_FRAME:
                _xml_sub(cm, "COV_REF_FRAME", cov.COV_REF_FRAME)
            for k, v in zip(_ODM_COV_KEYS, _mat6_to_lower21(cov.MATRIX_6X6), strict=True):
                _xml_sub(cm, k, _fmt_float(v))
    return _serialize_xml(root)


def parse_oem_xml(xml_text: str) -> list[EphemerisSegment]:
    """Validate and parse a CCSDS 505.0-B-2 OEM XML payload into EphemerisSegment objects."""
    validate_ccsds_xml(xml_text, expected_root="oem")
    root = _parse_xml_safe(xml_text)
    body = _child_by_local(root, "body")
    assert body is not None

    segments: list[EphemerisSegment] = []
    for seg_el in _children_by_local(body, "segment"):
        meta = _child_by_local(seg_el, "metadata")
        data = _child_by_local(seg_el, "data")
        assert meta is not None and data is not None
        states: list[EphemerisState] = []
        for sv in _children_by_local(data, "stateVector"):
            vx = _text_by_local(sv, "X_DOT")
            vy = _text_by_local(sv, "Y_DOT")
            vz = _text_by_local(sv, "Z_DOT")
            vel = (
                (float(vx), float(vy), float(vz))
                if (vx is not None and vy is not None and vz is not None)
                else None
            )
            states.append(
                EphemerisState(
                    EPOCH=_parse_ccsds_dt(_require_text(sv, "EPOCH", "OEM stateVector")),
                    POSITION_KM=(
                        float(_require_text(sv, "X", "OEM stateVector")),
                        float(_require_text(sv, "Y", "OEM stateVector")),
                        float(_require_text(sv, "Z", "OEM stateVector")),
                    ),
                    VELOCITY_KMS=vel,
                )
            )
        covs: list[CovarianceMatrix] = []
        for cm in _children_by_local(data, "covarianceMatrix"):
            c_epoch = _parse_ccsds_dt(_require_text(cm, "EPOCH", "OEM covarianceMatrix"))
            c_vals = [float(_text_by_local(cm, k) or "0") for k in _ODM_COV_KEYS]
            mat6 = _lower21_to_6x6(c_vals)
            _check_psd_6x6(mat6, "OEM.COVARIANCE")
            covs.append(
                CovarianceMatrix(
                    EPOCH=c_epoch,
                    COV_REF_FRAME=_text_by_local(cm, "COV_REF_FRAME"),
                    MATRIX_6X6=mat6,
                )
            )
        use_start = _text_by_local(meta, "USEABLE_START_TIME")
        use_stop = _text_by_local(meta, "USEABLE_STOP_TIME")
        try:
            segments.append(
                EphemerisSegment(
                    FORMAT="OEM",
                    OBJECT_NAME=_require_text(meta, "OBJECT_NAME", "OEM metadata"),
                    OBJECT_ID=_text_by_local(meta, "OBJECT_ID") or "",
                    CENTER_NAME=_text_by_local(meta, "CENTER_NAME") or "EARTH",
                    REF_FRAME=_text_by_local(meta, "REF_FRAME") or "TEME",
                    TIME_SYSTEM=_text_by_local(meta, "TIME_SYSTEM") or "UTC",
                    START_TIME=_parse_ccsds_dt(_require_text(meta, "START_TIME", "OEM metadata")),
                    STOP_TIME=_parse_ccsds_dt(_require_text(meta, "STOP_TIME", "OEM metadata")),
                    USEABLE_START_TIME=_parse_ccsds_dt(use_start) if use_start else None,
                    USEABLE_STOP_TIME=_parse_ccsds_dt(use_stop) if use_stop else None,
                    INTERPOLATION=_text_by_local(meta, "INTERPOLATION") or "HERMITE",
                    INTERPOLATION_DEGREE=int(_text_by_local(meta, "INTERPOLATION_DEGREE") or "7"),
                    STATES=states,
                    COVARIANCES=covs,
                )
            )
        except ValidationError as exc:
            msg = f"Invalid OEM XML segment: {exc}"
            raise CCSDSParseError(msg) from exc
    return segments


def write_ocm_kvn(
    segments: Sequence[EphemerisSegment],
    *,
    originator: str = "ORBITGUARD",
    creation_date: datetime | None = None,
) -> str:
    """Serialize EphemerisSegment(s) to CCSDS 502.0-B-3 OCM KVN format."""
    if not segments:
        msg = "write_ocm_kvn requires at least one EphemerisSegment"
        raise ValueError(msg)
    created = creation_date or datetime.now(UTC)
    first = segments[0]
    lines = [
        "CCSDS_OCM_VERS = 3.0",
        f"CREATION_DATE = {_fmt_ccsds_time(created)}",
        f"ORIGINATOR = {originator}",
        "",
        "META_START",
        f"OBJECT_NAME = {first.OBJECT_NAME}",
        f"INTERNATIONAL_DESIGNATOR = {first.OBJECT_ID}",
        f"TIME_SYSTEM = {first.TIME_SYSTEM}",
        f"EPOCH_TZERO = {_fmt_ccsds_time(first.STATES[0].EPOCH)}",
        "META_STOP",
    ]
    if first.PHYSICAL_PROPERTIES:
        lines.extend(["", "PHYS_START"])
        for pk, pv in sorted(first.PHYSICAL_PROPERTIES.items()):
            lines.append(f"{pk} = {_fmt_float(pv)}")
        lines.append("PHYS_STOP")

    for idx, seg in enumerate(segments, start=1):
        tid = f"TRAJ_{idx}"
        lines.extend(
            [
                "",
                "TRAJ_START",
                f"TRAJ_ID = {tid}",
                f"CENTER_NAME = {seg.CENTER_NAME}",
                f"TRAJ_REF_FRAME = {seg.REF_FRAME}",
                "TRAJ_TYPE = CARTPV",
                "TRAJ_UNITS = [km, km, km, km/s, km/s, km/s]",
                f"INTERPOLATION = {seg.INTERPOLATION}",
                f"INTERPOLATION_DEGREE = {seg.INTERPOLATION_DEGREE}",
            ]
        )
        for st in seg.STATES:
            vel = st.VELOCITY_KMS or (0.0, 0.0, 0.0)
            lines.append(
                " ".join(
                    [
                        _fmt_ccsds_time(st.EPOCH),
                        _fmt_float(st.POSITION_KM[0]),
                        _fmt_float(st.POSITION_KM[1]),
                        _fmt_float(st.POSITION_KM[2]),
                        _fmt_float(vel[0]),
                        _fmt_float(vel[1]),
                        _fmt_float(vel[2]),
                    ]
                )
            )
        lines.append("TRAJ_STOP")
        if seg.COVARIANCES:
            lines.extend(
                [
                    "",
                    "COV_START",
                    f"COV_BASIS_ID = {tid}",
                    f"COV_REF_FRAME = {seg.COVARIANCES[0].COV_REF_FRAME or seg.REF_FRAME}",
                    "COV_UNITS = [km, km, km, km/s, km/s, km/s]",
                ]
            )
            for cov in seg.COVARIANCES:
                vals = [_fmt_float(v) for v in _mat6_to_lower21(cov.MATRIX_6X6)]
                lines.append(" ".join([_fmt_ccsds_time(cov.EPOCH), *vals]))
            lines.append("COV_STOP")
    return "\n".join(lines) + "\n"


def write_ocm_xml(
    segments: Sequence[EphemerisSegment],
    *,
    originator: str = "ORBITGUARD",
    creation_date: datetime | None = None,
) -> str:
    """Serialize EphemerisSegment(s) to SANA-compliant CCSDS 505.0-B-2 OCM XML."""
    if not segments:
        msg = "write_ocm_xml requires at least one EphemerisSegment"
        raise ValueError(msg)
    created = creation_date or datetime.now(UTC)
    first = segments[0]
    root = ET.Element(f"{{{NDMXML_NS}}}ocm", {"id": "CCSDS_OCM_VERS", "version": "3.0"})
    header = _xml_sub(root, "header")
    _xml_sub(header, "CREATION_DATE", _fmt_ccsds_time(created))
    _xml_sub(header, "ORIGINATOR", originator)
    body = _xml_sub(root, "body")
    seg_el = _xml_sub(body, "segment")
    meta = _xml_sub(seg_el, "metadata")
    _xml_sub(meta, "OBJECT_NAME", first.OBJECT_NAME)
    _xml_sub(meta, "INTERNATIONAL_DESIGNATOR", first.OBJECT_ID)
    _xml_sub(meta, "TIME_SYSTEM", first.TIME_SYSTEM)
    _xml_sub(meta, "EPOCH_TZERO", _fmt_ccsds_time(first.STATES[0].EPOCH))

    data = _xml_sub(seg_el, "data")
    if first.PHYSICAL_PROPERTIES:
        phys = _xml_sub(data, "phys")
        for pk, pv in sorted(first.PHYSICAL_PROPERTIES.items()):
            _xml_sub(phys, pk, _fmt_float(pv))

    for idx, seg in enumerate(segments, start=1):
        tid = f"TRAJ_{idx}"
        traj = _xml_sub(data, "traj")
        _xml_sub(traj, "TRAJ_ID", tid)
        _xml_sub(traj, "CENTER_NAME", seg.CENTER_NAME)
        _xml_sub(traj, "TRAJ_REF_FRAME", seg.REF_FRAME)
        _xml_sub(traj, "TRAJ_TYPE", "CARTPV")
        _xml_sub(traj, "INTERPOLATION", seg.INTERPOLATION)
        _xml_sub(traj, "INTERPOLATION_DEGREE", str(seg.INTERPOLATION_DEGREE))
        for st in seg.STATES:
            vel = st.VELOCITY_KMS or (0.0, 0.0, 0.0)
            row = " ".join(
                [
                    _fmt_ccsds_time(st.EPOCH),
                    _fmt_float(st.POSITION_KM[0]),
                    _fmt_float(st.POSITION_KM[1]),
                    _fmt_float(st.POSITION_KM[2]),
                    _fmt_float(vel[0]),
                    _fmt_float(vel[1]),
                    _fmt_float(vel[2]),
                ]
            )
            _xml_sub(traj, "trajLine", row)
        if seg.COVARIANCES:
            cov_el = _xml_sub(data, "cov")
            _xml_sub(cov_el, "COV_BASIS_ID", tid)
            _xml_sub(cov_el, "COV_REF_FRAME", seg.COVARIANCES[0].COV_REF_FRAME or seg.REF_FRAME)
            for cov in seg.COVARIANCES:
                vals = [_fmt_float(v) for v in _mat6_to_lower21(cov.MATRIX_6X6)]
                _xml_sub(cov_el, "covLine", " ".join([_fmt_ccsds_time(cov.EPOCH), *vals]))
    return _serialize_xml(root)


def parse_ocm_xml(xml_text: str) -> list[EphemerisSegment]:
    """Validate and parse a CCSDS 505.0-B-2 OCM XML payload into EphemerisSegment objects."""
    validate_ccsds_xml(xml_text, expected_root="ocm")
    root = _parse_xml_safe(xml_text)
    body = _child_by_local(root, "body")
    assert body is not None
    seg_el = _children_by_local(body, "segment")[0]
    meta = _child_by_local(seg_el, "metadata")
    data = _child_by_local(seg_el, "data")
    assert meta is not None and data is not None

    obj_name = _require_text(meta, "OBJECT_NAME", "OCM metadata")
    obj_id = _text_by_local(meta, "INTERNATIONAL_DESIGNATOR") or ""
    time_sys = _text_by_local(meta, "TIME_SYSTEM") or "UTC"

    phys_props: dict[str, float] = {}
    phys_el = _child_by_local(data, "phys")
    if phys_el is not None:
        for child in phys_el:
            if child.text and child.text.strip():
                phys_props[_local_tag(child.tag)] = float(child.text.strip())

    cov_by_tid: dict[str, list[CovarianceMatrix]] = {}
    for cov_el in _children_by_local(data, "cov"):
        basis_id = _text_by_local(cov_el, "COV_BASIS_ID") or ""
        c_frame = _text_by_local(cov_el, "COV_REF_FRAME")
        for line_el in _children_by_local(cov_el, "covLine"):
            if not line_el.text:
                continue
            toks = line_el.text.strip().split()
            if len(toks) < 22:
                msg = "OCM XML <covLine> must contain epoch + 21 covariance entries"
                raise CCSDSParseError(msg)
            mat6 = _lower21_to_6x6([float(x) for x in toks[1:22]])
            _check_psd_6x6(mat6, "OCM.COVARIANCE")
            cov_by_tid.setdefault(basis_id, []).append(
                CovarianceMatrix(
                    EPOCH=_parse_ccsds_dt(toks[0]),
                    COV_REF_FRAME=c_frame,
                    MATRIX_6X6=mat6,
                )
            )

    segments: list[EphemerisSegment] = []
    for traj_el in _children_by_local(data, "traj"):
        tid = _text_by_local(traj_el, "TRAJ_ID") or ""
        states: list[EphemerisState] = []
        for line_el in _children_by_local(traj_el, "trajLine"):
            if not line_el.text:
                continue
            toks = line_el.text.strip().split()
            if len(toks) < 7:
                msg = "OCM XML <trajLine> must contain epoch + 6 state entries"
                raise CCSDSParseError(msg)
            vals = [float(x) for x in toks[1:7]]
            states.append(
                EphemerisState(
                    EPOCH=_parse_ccsds_dt(toks[0]),
                    POSITION_KM=(vals[0], vals[1], vals[2]),
                    VELOCITY_KMS=(vals[3], vals[4], vals[5]),
                )
            )
        if len(states) < 2:
            msg = "OCM XML <traj> requires at least 2 <trajLine> entries"
            raise CCSDSParseError(msg)
        segments.append(
            EphemerisSegment(
                FORMAT="OCM",
                OBJECT_NAME=obj_name,
                OBJECT_ID=obj_id,
                CENTER_NAME=_text_by_local(traj_el, "CENTER_NAME") or "EARTH",
                REF_FRAME=_text_by_local(traj_el, "TRAJ_REF_FRAME") or "TEME",
                TIME_SYSTEM=time_sys,
                START_TIME=states[0].EPOCH,
                STOP_TIME=states[-1].EPOCH,
                INTERPOLATION=_text_by_local(traj_el, "INTERPOLATION") or "HERMITE",
                INTERPOLATION_DEGREE=int(_text_by_local(traj_el, "INTERPOLATION_DEGREE") or "7"),
                STATES=states,
                COVARIANCES=cov_by_tid.get(tid, []),
                PHYSICAL_PROPERTIES=phys_props,
            )
        )
    if not segments:
        msg = "OCM XML contains no <traj> blocks"
        raise CCSDSParseError(msg)
    return segments


def parse_ephemeris_any(text: str) -> list[EphemerisSegment]:
    """Auto-detect OEM/OCM in KVN or XML format and return EphemerisSegment list."""
    stripped = text.lstrip()
    if stripped.startswith("<"):
        root_name = validate_ccsds_xml(text)
        if root_name == "oem":
            return parse_oem_xml(text)
        if root_name == "ocm":
            return parse_ocm_xml(text)
        msg = f"Expected OEM or OCM XML document, got <{root_name}>"
        raise CCSDSParseError(msg)
    try:
        for raw_line in text.splitlines():
            u = raw_line.strip().upper()
            if not u or u.startswith("COMMENT"):
                continue
            if u.startswith("CCSDS_OEM_VERS"):
                return parse_oem_text(text)
            if u.startswith("CCSDS_OCM_VERS"):
                return parse_ocm_text(text)
            break
    except EphemerisParseError as exc:
        raise CCSDSParseError(str(exc)) from exc
    msg = "Unrecognized ephemeris header; expected CCSDS_OEM_VERS, CCSDS_OCM_VERS, or NDM/XML"
    raise CCSDSParseError(msg)
