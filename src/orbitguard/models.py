"""Pydantic v2 data models for OMM records, screening config, candidates, and manifests."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

MU_WGS72_KM3_S2: float = 398600.8
FRESHNESS_FRESH_MAX_DAYS: float = 0.5
FRESHNESS_MODERATE_MAX_DAYS: float = 3.0
FRESHNESS_AGING_MAX_DAYS: float = 7.0
DEFAULT_INTRACK_DRIFT_LOW_KM_PER_DAY: float = 1.0
DEFAULT_INTRACK_DRIFT_HIGH_KM_PER_DAY: float = 3.0

FreshnessTier = Literal["FRESH", "MODERATE", "AGING", "STALE"]


def classify_freshness(age_days: float) -> FreshnessTier:
    """Classify GP element age into FRESH (<12h), MODERATE (12h-72h), AGING (3-7d), STALE (>7d)."""
    abs_age = abs(age_days)
    if abs_age < FRESHNESS_FRESH_MAX_DAYS:
        return "FRESH"
    if abs_age <= FRESHNESS_MODERATE_MAX_DAYS:
        return "MODERATE"
    if abs_age <= FRESHNESS_AGING_MAX_DAYS:
        return "AGING"
    return "STALE"


def estimate_intrack_drift_km(
    age_days: float,
    *,
    low_rate_km_per_day: float = DEFAULT_INTRACK_DRIFT_LOW_KM_PER_DAY,
    high_rate_km_per_day: float = DEFAULT_INTRACK_DRIFT_HIGH_KM_PER_DAY,
) -> tuple[float, float]:
    """Estimate empirical SGP4 GP in-track drift band (low_km, high_km) as rate * |age_days|."""
    if low_rate_km_per_day < 0.0 or high_rate_km_per_day < low_rate_km_per_day:
        msg = (
            "Drift rates must satisfy 0 <= low_rate_km_per_day <= high_rate_km_per_day, "
            f"got ({low_rate_km_per_day}, {high_rate_km_per_day})"
        )
        raise ValueError(msg)
    abs_age = abs(age_days)
    return (low_rate_km_per_day * abs_age, high_rate_km_per_day * abs_age)


def combine_intrack_drift_km(
    band1: tuple[float, float],
    band2: tuple[float, float],
) -> tuple[float, float]:
    """Combine two independent empirical in-track drift bands in quadrature (RSS)."""
    return (math.hypot(band1[0], band2[0]), math.hypot(band1[1], band2[1]))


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
    MEAN_ELEMENT_THEORY: str | None = None

    @field_validator("MEAN_ELEMENT_THEORY", mode="before")
    @classmethod
    def _validate_mean_element_theory(cls, value: object) -> str | None:
        """Reject non-SGP4 OMM records (e.g., DSST or SGP4-XP) before SGP4 propagation."""
        if value is None:
            return None
        if not isinstance(value, str):
            msg = f"MEAN_ELEMENT_THEORY must be a string, got {type(value).__name__}"
            raise ValueError(msg)
        cleaned = value.strip().upper()
        if not cleaned:
            return None
        if cleaned not in {"SGP4", "SGP/SGP4"}:
            msg = (
                f"Unsupported MEAN_ELEMENT_THEORY {cleaned!r}; "
                "OrbitGuard SGP4Propagator requires 'SGP4'"
            )
            raise ValueError(msg)
        return "SGP4"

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

    def semi_major_axis_km(self) -> float:
        """Compute Keplerian semi-major axis (km) from WGS-72 mean motion."""
        n_rad_s = self.MEAN_MOTION * (2.0 * math.pi / 86400.0)
        return float((MU_WGS72_KM3_S2 / (n_rad_s * n_rad_s)) ** (1.0 / 3.0))

    def freshness_tier(self, ref_time: datetime) -> FreshnessTier:
        """Return GP element freshness tier relative to ref_time (UTC)."""
        return classify_freshness(self.element_age_days(ref_time))

    def estimated_intrack_drift_km(
        self,
        ref_time: datetime,
        *,
        low_rate_km_per_day: float = DEFAULT_INTRACK_DRIFT_LOW_KM_PER_DAY,
        high_rate_km_per_day: float = DEFAULT_INTRACK_DRIFT_HIGH_KM_PER_DAY,
    ) -> tuple[float, float]:
        """Return empirical SGP4 in-track drift band (low_km, high_km) at ref_time."""
        return estimate_intrack_drift_km(
            self.element_age_days(ref_time),
            low_rate_km_per_day=low_rate_km_per_day,
            high_rate_km_per_day=high_rate_km_per_day,
        )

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
    xtol_s: float = Field(default=1e-4, gt=0.0)
    dedup_tol_s: float = Field(default=10.0, ge=0.0)
    hbr_km: float | None = Field(default=None, gt=0.0)
    primary_ids: tuple[str, ...] | None = None
    maneuver_delta_a_km: float = Field(default=0.5, gt=0.0)
    maneuver_delta_n_rev_day: float = Field(default=0.001, gt=0.0)
    ric_box_km: tuple[float, float, float] | None = None
    ric_ellipsoid_km: tuple[float, float, float] | None = None
    mahalanobis_sigma: float | None = Field(default=None, gt=0.0)

    @field_validator("ric_box_km", "ric_ellipsoid_km", mode="after")
    @classmethod
    def _validate_positive_triple(
        cls, value: tuple[float, float, float] | None
    ) -> tuple[float, float, float] | None:
        if value is not None and any(v <= 0.0 for v in value):
            msg = f"RIC volume half-extents must all be strictly positive, got {value}"
            raise ValueError(msg)
        return value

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
    def effective_threshold_km(self) -> float:
        """Bounding spherical radius (km) that encloses the active screening volume."""
        radius = self.threshold_km
        if self.ric_box_km is not None:
            rx, ix, cx = self.ric_box_km
            radius = max(radius, math.sqrt(rx * rx + ix * ix + cx * cx))
        if self.ric_ellipsoid_km is not None:
            radius = max(radius, max(self.ric_ellipsoid_km))
        return radius

    @property
    def coarse_radius_km(self) -> float:
        """Non-skipping coarse spatial query radius R_coarse in km."""
        return (
            self.effective_threshold_km
            + self.v_rel_max_kms * (self.coarse_step_s / 2.0)
            + self.curv_margin_km
        )

    def config_sha256(self) -> str:
        """Deterministic SHA-256 hex digest of this screening configuration."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ManeuverJump(BaseModel):
    """Detected orbital-element jump between consecutive GP snapshots."""

    model_config = ConfigDict(allow_inf_nan=False)

    NORAD_CAT_ID: str = Field(min_length=1)
    OBJECT_NAME: str = Field(min_length=1)
    PREV_EPOCH: datetime
    CURR_EPOCH: datetime
    EPOCH_GAP_HOURS: float = Field(gt=0.0)
    PREV_SEMI_MAJOR_AXIS_KM: float = Field(gt=0.0)
    CURR_SEMI_MAJOR_AXIS_KM: float = Field(gt=0.0)
    DELTA_A_KM: float
    DELTA_N_REV_DAY: float
    TRIGGERED_BY: tuple[Literal["DELTA_A", "DELTA_N"], ...]

    @field_validator("PREV_EPOCH", "CURR_EPOCH", mode="after")
    @classmethod
    def _ensure_epochs_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)


class ObjectSummary(BaseModel):
    """Compact satellite metadata embedded in a ConjunctionCandidate."""

    model_config = ConfigDict(allow_inf_nan=False)

    OBJECT_DESIGNATOR: str = Field(min_length=1)
    OBJECT_NAME: str = Field(min_length=1)
    INTERNATIONAL_DESIGNATOR: str = ""
    EPOCH: datetime
    ELEMENT_AGE_DAYS: float
    STALE_WARNING: bool
    FRESHNESS_TIER: FreshnessTier | None = None
    ESTIMATED_INTRACK_DRIFT_KM: tuple[float, float] | None = None
    MANEUVER_FLAG: bool = False
    MANEUVER_DELTA_A_KM: float | None = None
    MANEUVER_DELTA_N_REV_DAY: float | None = None

    @field_validator("EPOCH", mode="after")
    @classmethod
    def _ensure_epoch_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)

    @model_validator(mode="after")
    def _populate_freshness_defaults(self) -> ObjectSummary:
        if self.FRESHNESS_TIER is None:
            self.FRESHNESS_TIER = classify_freshness(self.ELEMENT_AGE_DAYS)
        if self.ESTIMATED_INTRACK_DRIFT_KM is None:
            self.ESTIMATED_INTRACK_DRIFT_KM = estimate_intrack_drift_km(self.ELEMENT_AGE_DAYS)
        return self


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
    RELATIVE_VELOCITY_RIC_KMS: tuple[float, float, float] | None = None
    COMBINED_INTRACK_DRIFT_KM: tuple[float, float] | None = None
    MANEUVER_WARNING: bool = False
    HBR_KM: float | None = Field(default=None, gt=0.0)
    COLLISION_PROBABILITY: float | None = Field(default=None, ge=0.0, le=1.0)
    PC_MAX: float | None = Field(default=None, ge=0.0, le=1.0)
    COVARIANCE_SOURCE: str | None = None

    OBJECT1: ObjectSummary
    OBJECT2: ObjectSummary

    @field_validator("CREATION_DATE", "TCA", mode="after")
    @classmethod
    def _ensure_timestamps_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)

    @model_validator(mode="after")
    def _populate_screening_warnings(self) -> ConjunctionCandidate:
        if (
            self.COMBINED_INTRACK_DRIFT_KM is None
            and self.OBJECT1.ESTIMATED_INTRACK_DRIFT_KM is not None
            and self.OBJECT2.ESTIMATED_INTRACK_DRIFT_KM is not None
        ):
            self.COMBINED_INTRACK_DRIFT_KM = combine_intrack_drift_km(
                self.OBJECT1.ESTIMATED_INTRACK_DRIFT_KM,
                self.OBJECT2.ESTIMATED_INTRACK_DRIFT_KM,
            )
        if self.OBJECT1.MANEUVER_FLAG or self.OBJECT2.MANEUVER_FLAG:
            self.MANEUVER_WARNING = True
        return self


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


SUPPORTED_EPHEMERIS_FRAMES: frozenset[str] = frozenset(
    {"TEME", "EME2000", "GCRF", "ICRF", "MOD", "TOD", "ITRF"}
)
_FRAME_ALIASES: dict[str, str] = {
    "J2000": "EME2000",
    "EME2000": "EME2000",
    "GCRF": "GCRF",
    "ICRF": "ICRF",
    "MOD": "MOD",
    "TOD": "TOD",
    "TEME": "TEME",
    "ITRF": "ITRF",
    "ITRF93": "ITRF",
    "ITRF2000": "ITRF",
    "ITRF2014": "ITRF",
    "ITRF2020": "ITRF",
    "ECEF": "ITRF",
}


def normalize_ephemeris_frame(raw: str) -> str:
    """Normalize a CCSDS reference frame name (e.g. J2000 -> EME2000) and validate support."""
    cleaned = raw.strip().upper()
    canonical = _FRAME_ALIASES.get(cleaned)
    if canonical is None:
        supported = ", ".join(sorted(SUPPORTED_EPHEMERIS_FRAMES))
        msg = f"Unsupported ephemeris reference frame {raw!r}; supported: {supported}"
        raise ValueError(msg)
    return canonical


class EphemerisState(BaseModel):
    """Single Cartesian state vector (km, km/s) at a UTC epoch from a CCSDS OEM/OCM table."""

    model_config = ConfigDict(allow_inf_nan=False)

    EPOCH: datetime
    POSITION_KM: tuple[float, float, float]
    VELOCITY_KMS: tuple[float, float, float] | None = None

    @field_validator("EPOCH", mode="after")
    @classmethod
    def _ensure_epoch_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)


class CovarianceMatrix(BaseModel):
    """6x6 symmetric Cartesian state covariance matrix (km^2, km^2/s, km^2/s^2) at an epoch."""

    model_config = ConfigDict(allow_inf_nan=False)

    EPOCH: datetime
    COV_REF_FRAME: str | None = None
    MATRIX_6X6: tuple[
        tuple[float, float, float, float, float, float],
        tuple[float, float, float, float, float, float],
        tuple[float, float, float, float, float, float],
        tuple[float, float, float, float, float, float],
        tuple[float, float, float, float, float, float],
        tuple[float, float, float, float, float, float],
    ]

    @field_validator("EPOCH", mode="after")
    @classmethod
    def _ensure_epoch_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)

    @model_validator(mode="after")
    def _check_symmetry(self) -> CovarianceMatrix:
        for i in range(6):
            for j in range(i + 1, 6):
                if not math.isclose(
                    self.MATRIX_6X6[i][j], self.MATRIX_6X6[j][i], rel_tol=1e-9, abs_tol=1e-12
                ):
                    msg = (
                        f"Covariance matrix is not symmetric at ({i},{j}): "
                        f"{self.MATRIX_6X6[i][j]} vs {self.MATRIX_6X6[j][i]}"
                    )
                    raise ValueError(msg)
        return self


class EphemerisSegment(BaseModel):
    """Validated CCSDS OEM or OCM ephemeris segment with optional covariance blocks."""

    model_config = ConfigDict(allow_inf_nan=False)

    FORMAT: Literal["OEM", "OCM"]
    OBJECT_NAME: str = Field(min_length=1)
    OBJECT_ID: str = ""
    CENTER_NAME: str = "EARTH"
    REF_FRAME: str = "TEME"
    TIME_SYSTEM: str = "UTC"
    START_TIME: datetime
    STOP_TIME: datetime
    USEABLE_START_TIME: datetime | None = None
    USEABLE_STOP_TIME: datetime | None = None
    INTERPOLATION: str = "HERMITE"
    INTERPOLATION_DEGREE: int = Field(default=7, ge=1, le=15)
    STATES: list[EphemerisState] = Field(min_length=2)
    COVARIANCES: list[CovarianceMatrix] = Field(default_factory=list)
    PHYSICAL_PROPERTIES: dict[str, float] = Field(default_factory=dict)
    MANEUVERS: list[dict[str, object]] = Field(default_factory=list)

    @field_validator("REF_FRAME", mode="before")
    @classmethod
    def _validate_frame(cls, value: object) -> str:
        if not isinstance(value, str):
            msg = "REF_FRAME must be a string"
            raise ValueError(msg)
        return normalize_ephemeris_frame(value)

    @field_validator("TIME_SYSTEM", mode="before")
    @classmethod
    def _validate_time_system(cls, value: object) -> str:
        if not isinstance(value, str):
            msg = "TIME_SYSTEM must be a string"
            raise ValueError(msg)
        cleaned = value.strip().upper()
        if cleaned != "UTC":
            msg = f"Unsupported TIME_SYSTEM {value!r}; only 'UTC' is currently supported"
            raise ValueError(msg)
        return cleaned

    @field_validator("INTERPOLATION", mode="before")
    @classmethod
    def _normalize_interpolation(cls, value: object) -> str:
        if not isinstance(value, str):
            msg = "INTERPOLATION must be a string"
            raise ValueError(msg)
        cleaned = value.strip().upper()
        if cleaned not in {"HERMITE", "LAGRANGE", "LINEAR"}:
            msg = (
                f"Unsupported INTERPOLATION {value!r}; expected 'HERMITE', 'LAGRANGE', or 'LINEAR'"
            )
            raise ValueError(msg)
        return cleaned

    @field_validator(
        "START_TIME", "STOP_TIME", "USEABLE_START_TIME", "USEABLE_STOP_TIME", mode="after"
    )
    @classmethod
    def _ensure_times_utc(cls, value: datetime | None) -> datetime | None:
        return _normalize_utc(value) if value is not None else None

    @model_validator(mode="after")
    def _validate_state_order_and_bounds(self) -> EphemerisSegment:
        for idx in range(1, len(self.STATES)):
            if self.STATES[idx].EPOCH <= self.STATES[idx - 1].EPOCH:
                msg = (
                    f"Ephemeris states must have strictly increasing epochs "
                    f"(violation at index {idx}: {self.STATES[idx].EPOCH.isoformat()} <= "
                    f"{self.STATES[idx - 1].EPOCH.isoformat()})"
                )
                raise ValueError(msg)
        if self.STOP_TIME <= self.START_TIME:
            msg = "STOP_TIME must be strictly after START_TIME"
            raise ValueError(msg)
        eff_start = self.effective_start_time
        eff_stop = self.effective_stop_time
        if eff_stop <= eff_start:
            msg = "Effective useable stop time must be strictly after useable start time"
            raise ValueError(msg)
        return self

    @property
    def effective_start_time(self) -> datetime:
        """Start of the valid interpolation span (clamped to first state epoch)."""
        bound = self.USEABLE_START_TIME if self.USEABLE_START_TIME is not None else self.START_TIME
        return max(bound, self.STATES[0].EPOCH)

    @property
    def effective_stop_time(self) -> datetime:
        """End of the valid interpolation span (clamped to last state epoch)."""
        bound = self.USEABLE_STOP_TIME if self.USEABLE_STOP_TIME is not None else self.STOP_TIME
        return min(bound, self.STATES[-1].EPOCH)

    def to_proxy_omm(self, norad_cat_id: str | int) -> OMMRecord:
        """Build an equivalent OMMRecord whose Hoots apsis shell matches this ephemeris span."""
        radii = [
            math.sqrt(s.POSITION_KM[0] ** 2 + s.POSITION_KM[1] ** 2 + s.POSITION_KM[2] ** 2)
            for s in self.STATES
        ]
        r_min = min(radii)
        r_max = max(radii)
        a_km = 0.5 * (r_min + r_max)
        ecc = min(0.999999, max(0.0, (r_max - r_min) / (r_max + r_min)))
        n_rad_s = math.sqrt(MU_WGS72_KM3_S2 / (a_km**3))
        mean_motion = n_rad_s * 86400.0 / (2.0 * math.pi)
        return OMMRecord(
            OBJECT_NAME=self.OBJECT_NAME,
            OBJECT_ID=self.OBJECT_ID,
            NORAD_CAT_ID=str(norad_cat_id),
            EPOCH=self.STATES[0].EPOCH,
            MEAN_MOTION=mean_motion,
            ECCENTRICITY=ecc,
            INCLINATION=0.0,
            RA_OF_ASC_NODE=0.0,
            ARG_OF_PERICENTER=0.0,
            MEAN_ANOMALY=0.0,
        )
