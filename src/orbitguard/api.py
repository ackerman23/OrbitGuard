"""High-level ergonomic Python SDK facade (`import orbitguard as og`)."""

from __future__ import annotations

import hashlib
import importlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from orbitguard.catalog import CatalogLoadResult, load_snapshot
from orbitguard.connectors import CatalogSource
from orbitguard.models import ConjunctionCandidate, OMMRecord, ScreeningConfig
from orbitguard.propagator import SGP4Propagator
from orbitguard.reporting import ScreeningReport, build_screening_report
from orbitguard.risk import (
    AlfanoMaxResult,
    CollisionProbabilityResult,
    PcMethod,
    compute_alfano_pc_max,
    compute_pc_2d,
)
from orbitguard.screening import (
    ScreeningResult,
    ScreeningStats,
    build_conjunction_candidates,
    screen_catalog,
)


@dataclass(frozen=True, slots=True)
class ScreeningRun:
    """Ergonomic result returned by ``orbitguard.screen(...)``."""

    report: ScreeningReport
    result: ScreeningResult
    config: ScreeningConfig

    @property
    def candidates(self) -> list[ConjunctionCandidate]:
        return self.report.CANDIDATES

    @property
    def stats(self) -> ScreeningStats:
        return self.result.stats

    def to_dicts(self) -> list[dict[str, object]]:
        """Return flat per-candidate dictionaries ready for DataFrames or JSON serialization."""
        rows: list[dict[str, object]] = []
        for c in self.report.CANDIDATES:
            rows.append(
                {
                    "TCA": c.TCA.isoformat(),
                    "MISS_DISTANCE_KM": c.MISS_DISTANCE_KM,
                    "RELATIVE_SPEED_KMS": c.RELATIVE_SPEED_KMS,
                    "OBJECT1_ID": c.OBJECT1.OBJECT_DESIGNATOR,
                    "OBJECT1_NAME": c.OBJECT1.OBJECT_NAME,
                    "OBJECT2_ID": c.OBJECT2.OBJECT_DESIGNATOR,
                    "OBJECT2_NAME": c.OBJECT2.OBJECT_NAME,
                    "RIC_R_KM": c.RELATIVE_POSITION_RIC_KM[0],
                    "RIC_I_KM": c.RELATIVE_POSITION_RIC_KM[1],
                    "RIC_C_KM": c.RELATIVE_POSITION_RIC_KM[2],
                    "COLLISION_PROBABILITY": c.COLLISION_PROBABILITY,
                    "PC_MAX": c.PC_MAX,
                    "COVARIANCE_SOURCE": c.COVARIANCE_SOURCE,
                }
            )
        return rows

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the full ScreeningReport to JSON."""
        return self.report.model_dump_json(indent=indent)

    def to_polars(self) -> Any:
        """Convert candidates to a Polars DataFrame (requires ``orbitguard[archive]``)."""
        try:
            pl = importlib.import_module("polars")
        except ImportError as exc:
            msg = "to_polars() requires polars: pip install orbitguard[archive]"
            raise RuntimeError(msg) from exc
        return pl.DataFrame(self.to_dicts())

    def to_arrow(self) -> Any:
        """Convert candidates to a PyArrow Table (requires ``orbitguard[archive]``)."""
        try:
            pa = importlib.import_module("pyarrow")
        except ImportError as exc:
            msg = "to_arrow() requires pyarrow: pip install orbitguard[archive]"
            raise RuntimeError(msg) from exc
        rows = self.to_dicts()
        if not rows:
            return pa.table({})
        return pa.Table.from_pylist(rows)


def _canonical_sha256(records: Sequence[OMMRecord]) -> str:
    payload = [r.to_sgp4_dict() for r in records]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_catalog(
    path: Path | str,
    *,
    verify_checksum: bool = True,
    max_element_age_days: float = 7.0,
) -> CatalogLoadResult:
    """Load an immutable snapshot directory or OMM JSON/CSV file."""
    return load_snapshot(
        path,
        verify_checksum=verify_checksum,
        max_element_age_days=max_element_age_days,
    )


def screen(
    catalog: Path | str | Sequence[OMMRecord] | CatalogSource,
    *,
    hours: float = 24.0,
    threshold_km: float = 5.0,
    start: datetime | None = None,
    coarse_step_s: float = 30.0,
    primary_ids: Sequence[str] | None = None,
    hbr_km: float = 0.02,
    pc_method: PcMethod = "foster",
    ric_box_km: tuple[float, float, float] | None = None,
    ric_ellipsoid_km: tuple[float, float, float] | None = None,
    mahalanobis_sigma: float | None = None,
    chunk_hours: float | None = None,
    max_workers: int = 1,
    verify_checksum: bool = True,
) -> ScreeningRun:
    """Run a complete offline conjunction screening in a single call.

    Accepts a local JSON/CSV file or snapshot path, a sequence of ``OMMRecord`` objects,
    or any ``CatalogSource`` connector.
    """
    if isinstance(catalog, (Path, str)):
        loaded = load_snapshot(catalog, verify_checksum=verify_checksum)
        records: list[OMMRecord] = loaded.records
        catalog_sha = loaded.raw_sha256
    elif isinstance(catalog, CatalogSource):
        records = catalog.fetch_omm()
        catalog_sha = _canonical_sha256(records)
    else:
        records = list(catalog)
        catalog_sha = _canonical_sha256(records)

    if not records:
        msg = "Cannot screen an empty catalog"
        raise ValueError(msg)

    t_start = (
        start.astimezone(UTC)
        if start is not None and start.tzinfo is not None
        else (start.replace(tzinfo=UTC) if start is not None else max(r.EPOCH for r in records))
    )
    t_end = t_start + timedelta(hours=hours)

    primary_indices: list[int] | None = None
    primary_tuple: tuple[str, ...] | None = None
    if primary_ids is not None:
        wanted = {str(pid).strip() for pid in primary_ids if str(pid).strip()}
        primary_tuple = tuple(sorted(wanted))
        primary_indices = [i for i, r in enumerate(records) if r.NORAD_CAT_ID in wanted]

    config = ScreeningConfig(
        t_start=t_start,
        t_end=t_end,
        coarse_step_s=coarse_step_s,
        threshold_km=threshold_km,
        hbr_km=hbr_km,
        primary_ids=primary_tuple,
        ric_box_km=ric_box_km,
        ric_ellipsoid_km=ric_ellipsoid_km,
        mahalanobis_sigma=mahalanobis_sigma,
    )
    prop = SGP4Propagator.from_omm_records(records)
    res = screen_catalog(
        prop,
        config,
        records=records,
        primary_indices=primary_indices,
        chunk_hours=chunk_hours,
        max_workers=max_workers,
    )
    created = datetime.now(UTC)
    cands = build_conjunction_candidates(
        res.encounters,
        records,
        config,
        catalog_sha256=catalog_sha,
        creation_date=created,
        hbr_km=hbr_km,
        pc_method=pc_method,
    )
    report = build_screening_report(
        cands,
        res.stats,
        config,
        catalog_sha256=catalog_sha,
        creation_date=created,
        chunk_hours=chunk_hours,
        checksum_verified=verify_checksum,
    )
    return ScreeningRun(report=report, result=res, config=config)


def pc(
    rel_pos_km: Sequence[float],
    rel_vel_kms: Sequence[float],
    cov_km2: Sequence[Sequence[float]],
    *,
    hbr_km: float = 0.02,
    method: PcMethod = "foster",
) -> CollisionProbabilityResult:
    """Compute 2D short-term encounter collision probability (Foster/Chan/Elrod/Hall/Serra)."""
    return compute_pc_2d(
        rel_pos_km,
        rel_vel_kms,
        cov_km2,
        hbr_km=hbr_km,
        method=method,
    )


def pc_max(
    miss_distance_km: float,
    hbr_km: float = 0.02,
    *,
    aspect_ratio: float | None = None,
) -> AlfanoMaxResult:
    """Compute Alfano maximum collision probability upper bound when covariance is absent."""
    return compute_alfano_pc_max(miss_distance_km, hbr_km, aspect_ratio=aspect_ratio)
