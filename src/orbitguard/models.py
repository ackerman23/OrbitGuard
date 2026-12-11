"""Pydantic v2 data models for OMM records, screening config, candidates, and manifests."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _normalize_utc(value: datetime) -> datetime:
    """Normalize a datetime to UTC (treating naive OMM timestamps as UTC)."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


class OMMRecord(BaseModel):
    """Validated CCSDS OMM orbital element record (CelesTrak GP JSON/CSV)."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    OBJECT_NAME: str = Field(min_length=1)
    OBJECT_ID: str = ""
    NORAD_CAT_ID: str
    EPOCH: datetime

    MEAN_MOTION: float = Field(gt=0.0)
    ECCENTRICITY: float = Field(ge=0.0, lt=1.0)
    INCLINATION: float = Field(ge=0.0, le=180.0)
    RA_OF_ASC_NODE: float = Field(ge=0.0, lt=360.0)
    ARG_OF_PERICENTER: float = Field(ge=0.0, lt=360.0)
    MEAN_ANOMALY: float = Field(ge=0.0, lt=360.0)

    EPHEMERIS_TYPE: int = 0
    CLASSIFICATION_TYPE: str = "U"
    ELEMENT_SET_NO: int = 999
    REV_AT_EPOCH: int = 0
    BSTAR: float = 0.0
    MEAN_MOTION_DOT: float = 0.0
    MEAN_MOTION_DDOT: float = 0.0

    @field_validator("NORAD_CAT_ID", mode="before")
    @classmethod
    def _coerce_norad_id(cls, value: object) -> str:
        """Accept unbounded integer or string catalog IDs (6+ digit safe)."""
        if isinstance(value, bool):
            msg = "NORAD_CAT_ID cannot be a boolean"
            raise ValueError(msg)
        if isinstance(value, int):
            if value <= 0:
                msg = "NORAD_CAT_ID must be positive"
                raise ValueError(msg)
            return str(value)
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned or not cleaned.isdigit() or int(cleaned) <= 0:
                msg = "NORAD_CAT_ID must be a positive numeric string"
                raise ValueError(msg)
            return cleaned
        msg = "NORAD_CAT_ID must be an integer or numeric string"
        raise ValueError(msg)

    @field_validator("EPOCH", mode="after")
    @classmethod
    def _ensure_epoch_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)

    def element_age_days(self, ref_time: datetime) -> float:
        """Signed age in days of this OMM record relative to ref_time (UTC)."""
        ref_utc = _normalize_utc(ref_time)
        return (ref_utc - self.EPOCH).total_seconds() / 86400.0

    def is_stale(self, ref_time: datetime, max_days: float = 7.0) -> bool:
        """Return True when |ref_time - EPOCH| exceeds max_days."""
        return abs(self.element_age_days(ref_time)) > max_days

    def to_sgp4_dict(self) -> dict[str, object]:
        """Return a plain dict formatted for sgp4.omm.initialize(sat, fields)."""
        return {
            "OBJECT_NAME": self.OBJECT_NAME,
            "OBJECT_ID": self.OBJECT_ID,
            "EPOCH": self.EPOCH.strftime("%Y-%m-%dT%H:%M:%S.%f"),
            "MEAN_MOTION": self.MEAN_MOTION,
            "ECCENTRICITY": self.ECCENTRICITY,
            "INCLINATION": self.INCLINATION,
            "RA_OF_ASC_NODE": self.RA_OF_ASC_NODE,
            "ARG_OF_PERICENTER": self.ARG_OF_PERICENTER,
            "MEAN_ANOMALY": self.MEAN_ANOMALY,
            "EPHEMERIS_TYPE": self.EPHEMERIS_TYPE,
            "CLASSIFICATION_TYPE": self.CLASSIFICATION_TYPE,
            "NORAD_CAT_ID": int(self.NORAD_CAT_ID),
            "ELEMENT_SET_NO": self.ELEMENT_SET_NO,
            "REV_AT_EPOCH": self.REV_AT_EPOCH,
            "BSTAR": self.BSTAR,
            "MEAN_MOTION_DOT": self.MEAN_MOTION_DOT,
            "MEAN_MOTION_DDOT": self.MEAN_MOTION_DDOT,
        }


class ScreeningConfig(BaseSettings):
    """Runtime configuration for a conjunction screening run."""

    model_config = SettingsConfigDict(
        env_prefix="ORBITGUARD_",
        extra="forbid",
        allow_inf_nan=False,
    )

    t_start: datetime
    t_end: datetime
    coarse_step_s: float = Field(default=30.0, gt=0.0)
    threshold_km: float = Field(default=5.0, gt=0.0)
    v_rel_max_kms: float = Field(default=16.0, gt=0.0)
    curv_margin_km: float = Field(default=15.0, ge=0.0)
    shell_margin_km: float = Field(default=50.0, ge=0.0)
    max_element_age_days: float = Field(default=7.0, gt=0.0)

    @field_validator("t_start", "t_end", mode="after")
    @classmethod
    def _ensure_window_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)

    @model_validator(mode="after")
    def _check_time_order(self) -> ScreeningConfig:
        if self.t_end <= self.t_start:
            msg = "t_end must be strictly after t_start"
            raise ValueError(msg)
        return self

    @property
    def coarse_radius_km(self) -> float:
        """Non-skipping coarse spatial query radius R_coarse in km."""
        return (
            self.threshold_km
            + self.v_rel_max_kms * (self.coarse_step_s / 2.0)
            + self.curv_margin_km
        )

    def config_sha256(self) -> str:
        """Deterministic SHA-256 hex digest of this screening configuration."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ObjectSummary(BaseModel):
    """Compact satellite metadata embedded in a ConjunctionCandidate."""

    model_config = ConfigDict(allow_inf_nan=False)

    OBJECT_DESIGNATOR: str = Field(min_length=1)
    OBJECT_NAME: str = Field(min_length=1)
    INTERNATIONAL_DESIGNATOR: str = ""
    EPOCH: datetime
    ELEMENT_AGE_DAYS: float
    STALE_WARNING: bool

    @field_validator("EPOCH", mode="after")
    @classmethod
    def _ensure_epoch_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)


class ConjunctionCandidate(BaseModel):
    """CCSDS 508.0-B-1-inspired non-operational conjunction screening record."""

    model_config = ConfigDict(allow_inf_nan=False)

    SCHEMA_VERSION: Literal["orbitguard-screening-v1"] = "orbitguard-screening-v1"
    OPERATIONAL_STATUS: Literal["NON_OPERATIONAL_SCREENING_CANDIDATE"] = (
        "NON_OPERATIONAL_SCREENING_CANDIDATE"
    )
    ORIGINATOR: str = "ORBITGUARD"
    CREATION_DATE: datetime
    PROPAGATOR: str = "SGP4_WGS72"
    REF_FRAME: Literal["TEME"] = "TEME"
    SCREENING_THRESHOLD_KM: float = Field(gt=0.0)
    INPUT_CATALOG_SHA256: str = Field(min_length=1)
    CONFIG_SHA256: str = Field(min_length=1)

    TCA: datetime
    MISS_DISTANCE_KM: float = Field(ge=0.0)
    RELATIVE_SPEED_KMS: float = Field(ge=0.0)
    RELATIVE_POSITION_TEME_KM: tuple[float, float, float]
    RELATIVE_VELOCITY_TEME_KMS: tuple[float, float, float]
    RELATIVE_POSITION_RIC_KM: tuple[float, float, float]

    OBJECT1: ObjectSummary
    OBJECT2: ObjectSummary

    @field_validator("CREATION_DATE", "TCA", mode="after")
    @classmethod
    def _ensure_timestamps_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)


class SnapshotManifest(BaseModel):
    """Provenance sidecar stored alongside an immutable raw catalog snapshot."""

    source_url: str = Field(min_length=1)
    fetched_utc: datetime
    format: Literal["json", "csv"]
    sha256: str = Field(min_length=64, max_length=64)
    record_count: int = Field(ge=0)
    http_etag: str | None = None
    orbitguard_version: str = Field(min_length=1)

    @field_validator("fetched_utc", mode="after")
    @classmethod
    def _ensure_fetched_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)
