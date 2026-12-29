"""Typed Model Context Protocol (MCP) server for OrbitGuard AI-agent workflows (OG-52 / #92).

Exposes five deterministic, provenance-hashed astrodynamics tools:
- `screen_catalog`: screen a local catalog snapshot against optional primary IDs.
- `compute_pc`: compute 2D Serra/Foster Pc, Alfano Pc_max, and rectilinear validity gate.
- `track_cdms`: ingest CCSDS CDM KVN/XML texts and track CONJUNCTION_EVENT_ID evolution.
- `plan_cam`: run the 'Should I Burn?' YA/Gates/SLSQP impulsive CAM optimizer.
- `predict_pass`: predict ground-station visibility passes (AOS/MAX/LOS) from an OMM record.

Core dispatch (`list_mcp_tools`, `invoke_mcp_tool`) works with zero extra dependencies;
`create_mcp_server()` wraps the official `mcp` Python SDK (`pip install orbitguard[mcp]`).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from orbitguard.api import screen
from orbitguard.ccsds import parse_cdm_text
from orbitguard.events import EventTracker
from orbitguard.frames import datetime_to_jd_utc, gcrf_to_frame_matrix
from orbitguard.maneuver import CamConstraints, evaluate_should_i_burn
from orbitguard.models import OMMRecord
from orbitguard.propagator import SGP4Propagator
from orbitguard.risk import compute_alfano_pc_max, compute_pc_2d

WGS84_A_KM = 6378.137
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def _provenance_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _parse_utc(raw: str) -> datetime:
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _validate_cov_3x3(value: list[list[float]]) -> list[list[float]]:
    if len(value) != 3 or any(len(row) != 3 for row in value):
        msg = "Covariance matrix must be 3x3"
        raise ValueError(msg)
    for row in value:
        for entry in row:
            if not math.isfinite(float(entry)):
                msg = "Covariance matrix entries must be finite numbers"
                raise ValueError(msg)
    return value


class ScreenCatalogToolInput(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    catalog_path: str
    hours: float = Field(default=24.0, gt=0.0, le=168.0)
    threshold_km: float = Field(default=5.0, gt=0.0, le=500.0)
    primary_ids: list[str] | None = None
    start_utc: str | None = None


class ComputePcToolInput(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    rel_pos_km: tuple[float, float, float]
    rel_vel_kms: tuple[float, float, float]
    combined_cov_km2: list[list[float]] | None = None
    hbr_km: float = Field(default=0.02, gt=0.0)
    method: Literal["serra", "foster", "chan", "elrod", "hall"] = "serra"

    @field_validator("combined_cov_km2")
    @classmethod
    def _check_cov_3x3(cls, value: list[list[float]] | None) -> list[list[float]] | None:
        if value is None:
            return None
        return _validate_cov_3x3(value)


class TrackCdmsToolInput(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    cdm_texts: list[str] = Field(min_length=1, max_length=50)
    hbr_m: float = Field(default=20.0, gt=0.0)


class PlanCamToolInput(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    rel_pos_ric_km: tuple[float, float, float]
    rel_vel_ric_kms: tuple[float, float, float]
    combined_cov_ric_km2: list[list[float]]
    tca_utc: str
    pc_req: float = Field(default=1e-5, gt=0.0, le=1.0)
    lead_time_s: float = Field(default=2700.0, gt=0.0)
    a_km: float = Field(default=6800.0, gt=6400.0)
    ecc: float = Field(default=0.001, ge=0.0, lt=0.95)
    hbr_km: float = Field(default=0.02, gt=0.0)
    in_track_only: bool = False

    @field_validator("combined_cov_ric_km2")
    @classmethod
    def _check_cov_ric_3x3(cls, value: list[list[float]]) -> list[list[float]]:
        return _validate_cov_3x3(value)


class PredictPassToolInput(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    omm: dict[str, Any]
    site_lat_deg: float = Field(ge=-90.0, le=90.0)
    site_lon_deg: float = Field(ge=-180.0, le=180.0)
    site_alt_km: float = Field(default=0.0, ge=-1.0, le=20.0)
    start_utc: str
    hours: float = Field(default=24.0, gt=0.0, le=168.0)
    min_elevation_deg: float = Field(default=10.0, ge=0.0, le=89.0)
    step_s: float = Field(default=30.0, gt=1.0, le=300.0)


def _site_ecef_and_enu(
    lat_deg: float, lon_deg: float, alt_km: float
) -> tuple[np.ndarray, np.ndarray]:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    slat, clat = math.sin(lat), math.cos(lat)
    slon, clon = math.sin(lon), math.cos(lon)
    n_rad = WGS84_A_KM / math.sqrt(1.0 - WGS84_E2 * slat * slat)
    r_site = np.array(
        [
            (n_rad + alt_km) * clat * clon,
            (n_rad + alt_km) * clat * slon,
            (n_rad * (1.0 - WGS84_E2) + alt_km) * slat,
        ],
        dtype=np.float64,
    )
    # Rows are East, North, Up unit vectors in ECEF
    enu = np.array(
        [
            [-slon, clon, 0.0],
            [-slat * clon, -slat * slon, clat],
            [clat * clon, clat * slon, slat],
        ],
        dtype=np.float64,
    )
    return r_site, enu


def _resolve_confined_catalog_path(catalog_path: str, allowed_root: Path | None) -> str:
    if allowed_root is None:
        return catalog_path
    root_resolved = Path(allowed_root).resolve()
    raw_path = Path(catalog_path)
    if not raw_path.is_absolute() and ".." in raw_path.parts:
        msg = f"Path traversal ('..') is not allowed in catalog_path: {catalog_path!r}"
        raise ValueError(msg)
    candidate = raw_path if raw_path.is_absolute() else (root_resolved / raw_path)
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root_resolved):
        msg = f"catalog_path {catalog_path!r} resolves outside allowed_root {str(root_resolved)!r}"
        raise ValueError(msg)
    return str(resolved)


def _tool_screen_catalog(
    args: dict[str, Any],
    *,
    allowed_root: Path | None = None,
) -> dict[str, Any]:
    req = ScreenCatalogToolInput.model_validate(args)
    catalog_path = _resolve_confined_catalog_path(req.catalog_path, allowed_root)
    t0 = _parse_utc(req.start_utc) if req.start_utc else None
    run = screen(
        catalog_path,
        start=t0,
        hours=req.hours,
        threshold_km=req.threshold_km,
        primary_ids=req.primary_ids,
    )
    body: dict[str, Any] = {
        "num_objects": run.stats.num_objects,
        "candidate_count": len(run.candidates),
        "candidates": run.to_dicts()[:50],
        "catalog_sha256": run.report.SUMMARY.INPUT_CATALOG_SHA256,
        "config_sha256": run.report.SUMMARY.CONFIG_SHA256,
    }
    body["provenance_sha256"] = _provenance_hash(body)
    return body


def _tool_compute_pc(args: dict[str, Any]) -> dict[str, Any]:
    req = ComputePcToolInput.model_validate(args)
    miss_km = math.hypot(*req.rel_pos_km)
    pc_max_res = compute_alfano_pc_max(miss_km, req.hbr_km)
    pc_val: float | None = None
    warning: str | None = None
    if req.combined_cov_km2 is not None:
        res = compute_pc_2d(
            req.rel_pos_km,
            req.rel_vel_kms,
            np.asarray(req.combined_cov_km2, dtype=np.float64),
            hbr_km=req.hbr_km,
            method=req.method,
        )
        pc_val = res.pc
        warning = res.rectilinear_warning
    body: dict[str, Any] = {
        "miss_distance_km": miss_km,
        "pc": pc_val,
        "pc_max": pc_max_res.pc_max,
        "rectilinear_warning": warning,
        "method": req.method,
    }
    body["provenance_sha256"] = _provenance_hash(body)
    return body


def _tool_track_cdms(args: dict[str, Any]) -> dict[str, Any]:
    req = TrackCdmsToolInput.model_validate(args)
    cdms = [parse_cdm_text(txt) for txt in req.cdm_texts]
    tracker = EventTracker()
    events = tracker.ingest_cdms(cdms, hbr_m=req.hbr_m)
    body: dict[str, Any] = {
        "event_count": len(events),
        "events": [e.model_dump(mode="json") for e in events],
    }
    body["provenance_sha256"] = _provenance_hash(body)
    return body


def _tool_plan_cam(args: dict[str, Any]) -> dict[str, Any]:
    req = PlanCamToolInput.model_validate(args)
    briefing = evaluate_should_i_burn(
        req.rel_pos_ric_km,
        req.rel_vel_ric_kms,
        np.asarray(req.combined_cov_ric_km2, dtype=np.float64),
        tca_utc=_parse_utc(req.tca_utc),
        lead_times_s=(req.lead_time_s,),
        a_km=req.a_km,
        ecc=req.ecc,
        hbr_km=req.hbr_km,
        constraints=CamConstraints(pc_req=req.pc_req, in_track_only=req.in_track_only),
        include_pareto=True,
    )
    body = briefing.model_dump(mode="json")
    body["provenance_sha256"] = briefing.BRIEFING_SHA256
    return body


def _tool_predict_pass(args: dict[str, Any]) -> dict[str, Any]:
    req = PredictPassToolInput.model_validate(args)
    rec = OMMRecord.model_validate(req.omm)
    t0 = _parse_utc(req.start_utc)
    n_steps = math.ceil(req.hours * 3600.0 / req.step_s) + 1
    offsets = np.arange(n_steps, dtype=np.float64) * req.step_s

    prop = SGP4Propagator.from_omm_records([rec])
    grid = prop.propagate_grid(t0, offsets)
    r_site, enu = _site_ecef_and_enu(req.site_lat_deg, req.site_lon_deg, req.site_alt_km)

    passes: list[dict[str, Any]] = []
    in_pass = False
    aos_s = 0.0
    max_el = -90.0
    max_s = 0.0

    for j, off in enumerate(offsets):
        if grid.errors[0, j] != 0:
            continue
        epoch = t0 + timedelta(seconds=float(off))
        jd1, jd2 = datetime_to_jd_utc(epoch)
        r_teme_to_gcrf = gcrf_to_frame_matrix("TEME", jd1, jd2).T
        r_gcrf_to_itrf = gcrf_to_frame_matrix("ITRF", jd1, jd2)
        r_ecef = r_gcrf_to_itrf @ (r_teme_to_gcrf @ grid.r[0, j])
        rho = r_ecef - r_site
        top = enu @ rho
        rng = float(np.linalg.norm(top))
        el_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(top[2]) / max(rng, 1e-9)))))

        if el_deg >= req.min_elevation_deg:
            if not in_pass:
                in_pass = True
                aos_s = float(off)
                max_el = el_deg
                max_s = float(off)
            elif el_deg > max_el:
                max_el = el_deg
                max_s = float(off)
        elif in_pass:
            in_pass = False
            passes.append(
                {
                    "aos_utc": (t0 + timedelta(seconds=aos_s)).isoformat(),
                    "max_el_utc": (t0 + timedelta(seconds=max_s)).isoformat(),
                    "los_utc": (t0 + timedelta(seconds=float(off))).isoformat(),
                    "max_elevation_deg": round(max_el, 2),
                }
            )

    if in_pass:
        passes.append(
            {
                "aos_utc": (t0 + timedelta(seconds=aos_s)).isoformat(),
                "max_el_utc": (t0 + timedelta(seconds=max_s)).isoformat(),
                "los_utc": (t0 + timedelta(seconds=float(offsets[-1]))).isoformat(),
                "max_elevation_deg": round(max_el, 2),
            }
        )

    body: dict[str, Any] = {
        "object_name": rec.OBJECT_NAME,
        "norad_cat_id": rec.NORAD_CAT_ID,
        "site": {
            "lat_deg": req.site_lat_deg,
            "lon_deg": req.site_lon_deg,
            "alt_km": req.site_alt_km,
        },
        "pass_count": len(passes),
        "passes": passes,
    }
    body["provenance_sha256"] = _provenance_hash(body)
    return body


_TOOL_REGISTRY: dict[
    str, tuple[str, type[BaseModel], Callable[[dict[str, Any]], dict[str, Any]]]
] = {
    "screen_catalog": (
        "Screen a local OMM catalog snapshot for close approaches with SHA-256 provenance.",
        ScreenCatalogToolInput,
        _tool_screen_catalog,
    ),
    "compute_pc": (
        "Compute 2D Pc (Serra/Foster/Chan/Elrod/Hall), Alfano Pc_max, and 2D validity.",
        ComputePcToolInput,
        _tool_compute_pc,
    ),
    "track_cdms": (
        "Group CCSDS CDM texts by deterministic CONJUNCTION_EVENT_ID and classify threat trends.",
        TrackCdmsToolInput,
        _tool_track_cdms,
    ),
    "plan_cam": (
        "Optimize an impulsive CAM using Yamanaka-Ankersen STM, Gates dispersion, and SLSQP.",
        PlanCamToolInput,
        _tool_plan_cam,
    ),
    "predict_pass": (
        "Predict ground-station visibility passes (AOS/MAX EL/LOS) for an OMM record.",
        PredictPassToolInput,
        _tool_predict_pass,
    ),
}


def list_mcp_tools() -> list[dict[str, Any]]:
    """Return MCP-compatible tool descriptors (name, description, JSON Schema)."""
    return [
        {
            "name": name,
            "description": desc,
            "inputSchema": model.model_json_schema(),
        }
        for name, (desc, model, _) in _TOOL_REGISTRY.items()
    ]


def invoke_mcp_tool(
    name: str,
    arguments: dict[str, Any],
    *,
    allowed_root: Path | None = None,
) -> dict[str, Any]:
    """Validate arguments and invoke a registered OrbitGuard MCP tool."""
    if name == "screen_catalog":
        return _tool_screen_catalog(arguments, allowed_root=allowed_root)
    entry = _TOOL_REGISTRY.get(name)
    if entry is None:
        msg = f"Unknown OrbitGuard MCP tool: {name!r}"
        raise KeyError(msg)
    _, _, handler = entry
    return handler(arguments)


def create_mcp_server(
    *,
    name: str = "orbitguard",
    allowed_root: Path | None = None,
) -> Any:
    """Build an official FastMCP server exposing all OrbitGuard tools (`orbitguard[mcp]`)."""
    try:
        fastmcp_mod = importlib.import_module("mcp.server.fastmcp")
    except ImportError as exc:
        msg = "create_mcp_server() requires the official MCP SDK: pip install orbitguard[mcp]"
        raise RuntimeError(msg) from exc

    server = fastmcp_mod.FastMCP(name)

    def screen_catalog(
        catalog_path: str,
        hours: float = 24.0,
        threshold_km: float = 5.0,
        primary_ids: list[str] | None = None,
        start_utc: str | None = None,
    ) -> dict[str, Any]:
        return invoke_mcp_tool(
            "screen_catalog",
            {
                "catalog_path": catalog_path,
                "hours": hours,
                "threshold_km": threshold_km,
                "primary_ids": primary_ids,
                "start_utc": start_utc,
            },
            allowed_root=allowed_root,
        )

    def compute_pc(
        rel_pos_km: tuple[float, float, float],
        rel_vel_kms: tuple[float, float, float],
        combined_cov_km2: list[list[float]] | None = None,
        hbr_km: float = 0.02,
        method: str = "serra",
    ) -> dict[str, Any]:
        return invoke_mcp_tool(
            "compute_pc",
            {
                "rel_pos_km": rel_pos_km,
                "rel_vel_kms": rel_vel_kms,
                "combined_cov_km2": combined_cov_km2,
                "hbr_km": hbr_km,
                "method": method,
            },
        )

    def track_cdms(
        cdm_texts: list[str],
        hbr_m: float = 20.0,
    ) -> dict[str, Any]:
        return invoke_mcp_tool(
            "track_cdms",
            {
                "cdm_texts": cdm_texts,
                "hbr_m": hbr_m,
            },
        )

    def plan_cam(
        rel_pos_ric_km: tuple[float, float, float],
        rel_vel_ric_kms: tuple[float, float, float],
        combined_cov_ric_km2: list[list[float]],
        tca_utc: str,
        pc_req: float = 1e-5,
        lead_time_s: float = 2700.0,
        a_km: float = 6800.0,
        ecc: float = 0.001,
        hbr_km: float = 0.02,
        in_track_only: bool = False,
    ) -> dict[str, Any]:
        return invoke_mcp_tool(
            "plan_cam",
            {
                "rel_pos_ric_km": rel_pos_ric_km,
                "rel_vel_ric_kms": rel_vel_ric_kms,
                "combined_cov_ric_km2": combined_cov_ric_km2,
                "tca_utc": tca_utc,
                "pc_req": pc_req,
                "lead_time_s": lead_time_s,
                "a_km": a_km,
                "ecc": ecc,
                "hbr_km": hbr_km,
                "in_track_only": in_track_only,
            },
        )

    def predict_pass(
        omm: dict[str, Any],
        site_lat_deg: float,
        site_lon_deg: float,
        start_utc: str,
        site_alt_km: float = 0.0,
        hours: float = 24.0,
        min_elevation_deg: float = 10.0,
        step_s: float = 30.0,
    ) -> dict[str, Any]:
        return invoke_mcp_tool(
            "predict_pass",
            {
                "omm": omm,
                "site_lat_deg": site_lat_deg,
                "site_lon_deg": site_lon_deg,
                "site_alt_km": site_alt_km,
                "start_utc": start_utc,
                "hours": hours,
                "min_elevation_deg": min_elevation_deg,
                "step_s": step_s,
            },
        )

    tool_funcs: tuple[tuple[str, Callable[..., dict[str, Any]]], ...] = (
        ("screen_catalog", screen_catalog),
        ("compute_pc", compute_pc),
        ("track_cdms", track_cdms),
        ("plan_cam", plan_cam),
        ("predict_pass", predict_pass),
    )
    for t_name, t_fn in tool_funcs:
        t_desc = _TOOL_REGISTRY[t_name][0]
        t_fn.__doc__ = t_desc
        server.tool(name=t_name, description=t_desc)(t_fn)

    return server


def run_mcp_stdio(*, allowed_root: Path | None = None) -> None:
    """Start the OrbitGuard MCP server over stdio transport."""
    server = create_mcp_server(allowed_root=allowed_root)
    server.run(transport="stdio")
