"""Multi-CDM conjunction event lifecycle tracker, trend classifier, and deduplicated alerting.

Solves operator alert fatigue across 7-day conjunction lifetimes (OG-51 / REQ-34):
- Deterministic CONJUNCTION_EVENT_ID linking sequential screening runs and incoming CDMs.
- Time-series evolution of TCA, miss distance, RTN covariance shrinkage, Pc, and
  Mahalanobis distance ("converging threat" vs. "diluting false alarm").
- Pluggable AlertSink notifiers (Webhook, Slack, Discord, PagerDuty, Email/SMTP)
  with Green/Amber/Red risk tiers and hysteresis deduplication across 2-hour refreshes.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import math
import smtplib
import socket
import ssl
import urllib.parse
import urllib.request
from collections.abc import Sequence
from datetime import UTC, datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from orbitguard.ccsds import CDMMessage
from orbitguard.models import ConjunctionCandidate
from orbitguard.risk import compute_pc_2d

RiskTier = Literal["GREEN", "AMBER", "RED"]
TrendClassification = Literal[
    "CONVERGING_THREAT",
    "DILUTING_FALSE_ALARM",
    "STABLE",
    "INSUFFICIENT_DATA",
]

_TIER_RANK: dict[RiskTier, int] = {"GREEN": 0, "AMBER": 1, "RED": 2}
logger = logging.getLogger(__name__)


def _norm_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _canonical_pair(id1: str, id2: str) -> tuple[str, str]:
    a = id1.strip().upper()
    b = id2.strip().upper()
    return (a, b) if a <= b else (b, a)


def conjunction_event_id(
    obj1_designator: str,
    obj2_designator: str,
    tca: datetime,
    *,
    bucket_seconds: float = 600.0,
) -> str:
    """Return a deterministic CONJUNCTION_EVENT_ID for an unordered object pair and TCA."""
    if bucket_seconds <= 0.0:
        msg = "bucket_seconds must be strictly positive"
        raise ValueError(msg)
    lo, hi = _canonical_pair(obj1_designator, obj2_designator)
    tca_utc = _norm_utc(tca)
    bucket_ts = round(tca_utc.timestamp() / bucket_seconds) * bucket_seconds
    bucket_dt = datetime.fromtimestamp(bucket_ts, tz=UTC)
    return f"OG-EVT-{lo}-{hi}-{bucket_dt.strftime('%Y%m%dT%H%MZ')}"


def _mahalanobis_3d(rel_pos_m: Sequence[float], cov_3x3_m2: np.ndarray) -> float | None:
    r = np.asarray(rel_pos_m, dtype=np.float64).reshape(3)
    cov = 0.5 * (cov_3x3_m2 + cov_3x3_m2.T)
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(cov))):
        return None
    if float(np.trace(cov)) <= 0.0:
        return None
    try:
        inv_r = np.linalg.solve(cov, r)
    except np.linalg.LinAlgError:
        inv_r = np.linalg.pinv(cov) @ r
    val = float(r @ inv_r)
    return math.sqrt(max(0.0, val))


def _cdm_combined_pos_cov_m2(cdm: CDMMessage) -> np.ndarray:
    c1 = np.asarray(cdm.OBJECT1.COVARIANCE_RTN_M2, dtype=np.float64)[:3, :3]
    c2 = np.asarray(cdm.OBJECT2.COVARIANCE_RTN_M2, dtype=np.float64)[:3, :3]
    return 0.5 * ((c1 + c2) + (c1 + c2).T)


class AlertPolicy(BaseModel):
    """Risk tier thresholds and hysteresis rules for deduplicated conjunction alerting."""

    model_config = ConfigDict(allow_inf_nan=False)

    red_pc: float = Field(default=1e-4, gt=0.0, le=1.0)
    amber_pc: float = Field(default=1e-5, gt=0.0, le=1.0)
    red_miss_m: float = Field(default=1000.0, gt=0.0)
    amber_miss_m: float = Field(default=5000.0, gt=0.0)
    deescalation_hysteresis: float = Field(default=0.5, gt=0.0, lt=1.0)
    pc_jump_ratio: float = Field(default=3.0, gt=1.0)
    min_alert_tier: RiskTier = "AMBER"
    notify_on_deescalation: bool = False

    def classify_tier(
        self,
        *,
        pc: float | None,
        miss_distance_m: float,
        previous_tier: RiskTier | None = None,
    ) -> RiskTier:
        """Classify Green/Amber/Red risk tier with hysteresis against downward flapping."""
        h = self.deescalation_hysteresis
        if pc is not None:
            raw: RiskTier = (
                "RED" if pc >= self.red_pc else ("AMBER" if pc >= self.amber_pc else "GREEN")
            )
            if previous_tier == "RED" and raw != "RED" and pc >= self.red_pc * h:
                return "RED"
            if previous_tier == "AMBER" and raw == "GREEN" and pc >= self.amber_pc * h:
                return "AMBER"
            return raw

        raw_miss: RiskTier = (
            "RED"
            if miss_distance_m <= self.red_miss_m
            else ("AMBER" if miss_distance_m <= self.amber_miss_m else "GREEN")
        )
        if previous_tier == "RED" and raw_miss != "RED" and miss_distance_m <= self.red_miss_m / h:
            return "RED"
        if (
            previous_tier == "AMBER"
            and raw_miss == "GREEN"
            and miss_distance_m <= self.amber_miss_m / h
        ):
            return "AMBER"
        return raw_miss


class EventSnapshot(BaseModel):
    """Single point in a conjunction event's time-series evolution."""

    model_config = ConfigDict(allow_inf_nan=False)

    CREATION_DATE: datetime
    SOURCE_TYPE: Literal["cdm", "screening"]
    MESSAGE_ID: str = Field(min_length=1)
    TCA: datetime
    TIME_TO_TCA_HOURS: float
    MISS_DISTANCE_M: float = Field(ge=0.0)
    RELATIVE_SPEED_MS: float = Field(ge=0.0)
    COLLISION_PROBABILITY: float | None = Field(default=None, ge=0.0, le=1.0)
    MAHALANOBIS_DISTANCE: float | None = Field(default=None, ge=0.0)
    RTN_SIGMA_M: tuple[float, float, float] | None = None
    COV_TRACE_M2: float | None = Field(default=None, ge=0.0)
    RISK_TIER: RiskTier

    @field_validator("CREATION_DATE", "TCA", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _norm_utc(value)


class EventTrend(BaseModel):
    """Evolution metrics distinguishing converging threats from diluting false alarms."""

    model_config = ConfigDict(allow_inf_nan=False)

    CLASSIFICATION: TrendClassification
    SNAPSHOT_COUNT: int = Field(ge=1)
    MISS_DISTANCE_DELTA_M: float = 0.0
    TCA_SHIFT_S: float = 0.0
    PC_RATIO: float | None = None
    COV_SHRINKAGE_RATIO: float | None = None
    MAHALANOBIS_DELTA: float | None = None
    SUMMARY: str


class ConjunctionEvent(BaseModel):
    """Tracked conjunction event aggregating sequential CDMs and screening snapshots."""

    model_config = ConfigDict(allow_inf_nan=False)

    CONJUNCTION_EVENT_ID: str = Field(min_length=1)
    OBJECT1_DESIGNATOR: str = Field(min_length=1)
    OBJECT1_NAME: str = Field(min_length=1)
    OBJECT2_DESIGNATOR: str = Field(min_length=1)
    OBJECT2_NAME: str = Field(min_length=1)
    LATEST_TCA: datetime
    CURRENT_TIER: RiskTier
    PEAK_PC: float | None = Field(default=None, ge=0.0, le=1.0)
    SNAPSHOTS: list[EventSnapshot] = Field(min_length=1)
    TREND: EventTrend

    @field_validator("LATEST_TCA", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _norm_utc(value)


def _compute_trend(snapshots: Sequence[EventSnapshot]) -> EventTrend:
    n = len(snapshots)
    if n < 2:
        return EventTrend(
            CLASSIFICATION="INSUFFICIENT_DATA",
            SNAPSHOT_COUNT=n,
            SUMMARY="Single observation; awaiting follow-up CDM or screening refresh.",
        )

    first = snapshots[0]
    last = snapshots[-1]
    miss_delta = last.MISS_DISTANCE_M - first.MISS_DISTANCE_M
    tca_shift = (last.TCA - first.TCA).total_seconds()

    pc_ratio: float | None = None
    if first.COLLISION_PROBABILITY is not None and last.COLLISION_PROBABILITY is not None:
        denom = max(first.COLLISION_PROBABILITY, 1e-15)
        pc_ratio = last.COLLISION_PROBABILITY / denom

    cov_ratio: float | None = None
    if (
        first.COV_TRACE_M2 is not None
        and last.COV_TRACE_M2 is not None
        and first.COV_TRACE_M2 > 0.0
    ):
        cov_ratio = last.COV_TRACE_M2 / first.COV_TRACE_M2

    mahal_delta: float | None = None
    if first.MAHALANOBIS_DISTANCE is not None and last.MAHALANOBIS_DISTANCE is not None:
        mahal_delta = last.MAHALANOBIS_DISTANCE - first.MAHALANOBIS_DISTANCE

    # Classification heuristics:
    # - CONVERGING_THREAT: Pc rises materially (>= 1.5x) OR (miss shrinks >= 15% and tier >= AMBER)
    #   especially when covariance is shrinking (cov_ratio < 0.85) or Mahalanobis drops.
    # - DILUTING_FALSE_ALARM: Pc drops sharply (<= 0.5x) OR (covariance shrinks while Mahalanobis
    #   grows materially, showing the miss vector moving outside the shrinking ellipsoid).
    classification: TrendClassification = "STABLE"
    if (
        (pc_ratio is not None and pc_ratio >= 1.5 and (last.COLLISION_PROBABILITY or 0.0) >= 1e-6)
        or (miss_delta < -0.15 * max(first.MISS_DISTANCE_M, 1.0) and last.RISK_TIER != "GREEN")
        or (
            cov_ratio is not None
            and cov_ratio < 0.8
            and mahal_delta is not None
            and mahal_delta <= -0.3
        )
    ):
        classification = "CONVERGING_THREAT"
    elif (
        (pc_ratio is not None and pc_ratio <= 0.5)
        or (
            cov_ratio is not None
            and cov_ratio < 0.85
            and mahal_delta is not None
            and mahal_delta >= 0.5
        )
        or (miss_delta > 0.25 * max(first.MISS_DISTANCE_M, 1.0))
    ):
        classification = "DILUTING_FALSE_ALARM"

    parts = [f"miss {first.MISS_DISTANCE_M:.0f}m -> {last.MISS_DISTANCE_M:.0f}m"]
    if cov_ratio is not None:
        parts.append(f"cov trace {cov_ratio:.2f}x")
    if pc_ratio is not None and last.COLLISION_PROBABILITY is not None:
        parts.append(f"Pc {last.COLLISION_PROBABILITY:.2e} ({pc_ratio:.2f}x)")
    if mahal_delta is not None and last.MAHALANOBIS_DISTANCE is not None:
        parts.append(f"Mahalanobis {last.MAHALANOBIS_DISTANCE:.2f} sigma")
    summary = f"{classification}: " + ", ".join(parts)

    return EventTrend(
        CLASSIFICATION=classification,
        SNAPSHOT_COUNT=n,
        MISS_DISTANCE_DELTA_M=miss_delta,
        TCA_SHIFT_S=tca_shift,
        PC_RATIO=pc_ratio,
        COV_SHRINKAGE_RATIO=cov_ratio,
        MAHALANOBIS_DELTA=mahal_delta,
        SUMMARY=summary,
    )


class EventTracker:
    """In-memory + JSON-serializable tracker for multi-CDM and multi-run conjunction sequences."""

    def __init__(
        self,
        *,
        policy: AlertPolicy | None = None,
        tca_tolerance_s: float = 300.0,
        bucket_seconds: float = 600.0,
    ) -> None:
        if tca_tolerance_s <= 0.0:
            msg = "tca_tolerance_s must be strictly positive"
            raise ValueError(msg)
        self.policy = policy or AlertPolicy()
        self.tca_tolerance_s = float(tca_tolerance_s)
        self.bucket_seconds = float(bucket_seconds)
        self._events: dict[str, ConjunctionEvent] = {}
        self._pair_index: dict[tuple[str, str], list[str]] = {}

    def _index_event(self, event: ConjunctionEvent) -> None:
        pair = _canonical_pair(event.OBJECT1_DESIGNATOR, event.OBJECT2_DESIGNATOR)
        bucket = self._pair_index.setdefault(pair, [])
        if event.CONJUNCTION_EVENT_ID not in bucket:
            bucket.append(event.CONJUNCTION_EVENT_ID)

    def _find_matching_event_id(
        self,
        obj1_id: str,
        obj2_id: str,
        tca: datetime,
    ) -> str | None:
        pair = _canonical_pair(obj1_id, obj2_id)
        candidate_ids = self._pair_index.get(pair)
        if not candidate_ids:
            return None
        tca_utc = _norm_utc(tca)
        best_id: str | None = None
        best_dt = float("inf")
        for event_id in candidate_ids:
            ev = self._events[event_id]
            dt = abs((tca_utc - ev.LATEST_TCA).total_seconds())
            if dt <= self.tca_tolerance_s and dt < best_dt:
                best_dt = dt
                best_id = event_id
        return best_id

    def _upsert_snapshot(
        self,
        *,
        obj1_id: str,
        obj1_name: str,
        obj2_id: str,
        obj2_name: str,
        snapshot: EventSnapshot,
    ) -> ConjunctionEvent:
        existing_id = self._find_matching_event_id(obj1_id, obj2_id, snapshot.TCA)
        if existing_id is None:
            lo, hi = _canonical_pair(obj1_id, obj2_id)
            if obj1_id.strip().upper() == lo:
                n1, n2 = obj1_name, obj2_name
            else:
                n1, n2 = obj2_name, obj1_name
            event_id = conjunction_event_id(
                lo, hi, snapshot.TCA, bucket_seconds=self.bucket_seconds
            )
            while event_id in self._events:
                event_id = f"{event_id}-DUP"
            snapshots = [snapshot]
            obj1_canon, obj2_canon = lo, hi
        else:
            prev = self._events[existing_id]
            event_id = existing_id
            obj1_canon, obj2_canon = prev.OBJECT1_DESIGNATOR, prev.OBJECT2_DESIGNATOR
            n1, n2 = prev.OBJECT1_NAME, prev.OBJECT2_NAME
            # Deduplicate identical MESSAGE_ID + CREATION_DATE re-ingestions
            snapshots = [
                s
                for s in prev.SNAPSHOTS
                if not (
                    s.MESSAGE_ID == snapshot.MESSAGE_ID
                    and s.CREATION_DATE == snapshot.CREATION_DATE
                )
            ]
            snapshots.append(snapshot)
            snapshots.sort(key=lambda s: (s.CREATION_DATE, s.MESSAGE_ID))

        # Recompute tiers sequentially with hysteresis in chronological order
        recomputed: list[EventSnapshot] = []
        prev_tier: RiskTier | None = None
        for snap in snapshots:
            tier = self.policy.classify_tier(
                pc=snap.COLLISION_PROBABILITY,
                miss_distance_m=snap.MISS_DISTANCE_M,
                previous_tier=prev_tier,
            )
            recomputed.append(snap.model_copy(update={"RISK_TIER": tier}))
            prev_tier = tier

        pcs = [s.COLLISION_PROBABILITY for s in recomputed if s.COLLISION_PROBABILITY is not None]
        event = ConjunctionEvent(
            CONJUNCTION_EVENT_ID=event_id,
            OBJECT1_DESIGNATOR=obj1_canon,
            OBJECT1_NAME=n1,
            OBJECT2_DESIGNATOR=obj2_canon,
            OBJECT2_NAME=n2,
            LATEST_TCA=recomputed[-1].TCA,
            CURRENT_TIER=recomputed[-1].RISK_TIER,
            PEAK_PC=max(pcs) if pcs else None,
            SNAPSHOTS=recomputed,
            TREND=_compute_trend(recomputed),
        )
        self._events[event_id] = event
        self._index_event(event)
        return event

    def ingest_cdm(self, cdm: CDMMessage, *, hbr_m: float = 20.0) -> ConjunctionEvent:
        """Ingest a CCSDS 508.0-B-1 CDMMessage into its conjunction event sequence."""
        cov_m2 = _cdm_combined_pos_cov_m2(cdm)
        cov_trace = float(np.trace(cov_m2))
        sigma_rtn = (
            math.sqrt(max(0.0, float(cov_m2[0, 0]))),
            math.sqrt(max(0.0, float(cov_m2[1, 1]))),
            math.sqrt(max(0.0, float(cov_m2[2, 2]))),
        )
        mahal = _mahalanobis_3d(cdm.RELATIVE_POSITION_RTN_M, cov_m2)

        pc_val = cdm.COLLISION_PROBABILITY
        if pc_val is None and cov_trace > 0.0 and cdm.RELATIVE_SPEED_MS > 0.0:
            rel_pos_km = tuple(v * 1e-3 for v in cdm.RELATIVE_POSITION_RTN_M)
            rel_vel_kms = tuple(v * 1e-3 for v in cdm.RELATIVE_VELOCITY_RTN_MS)
            pc_res = compute_pc_2d(
                rel_pos_km,
                rel_vel_kms,
                cov_m2 * 1e-6,
                hbr_km=hbr_m * 1e-3,
                method="serra",
            )
            pc_val = pc_res.pc

        time_to_tca_h = (cdm.TCA - cdm.CREATION_DATE).total_seconds() / 3600.0
        snap = EventSnapshot(
            CREATION_DATE=cdm.CREATION_DATE,
            SOURCE_TYPE="cdm",
            MESSAGE_ID=cdm.MESSAGE_ID,
            TCA=cdm.TCA,
            TIME_TO_TCA_HOURS=time_to_tca_h,
            MISS_DISTANCE_M=cdm.MISS_DISTANCE_M,
            RELATIVE_SPEED_MS=cdm.RELATIVE_SPEED_MS,
            COLLISION_PROBABILITY=pc_val,
            MAHALANOBIS_DISTANCE=mahal,
            RTN_SIGMA_M=sigma_rtn,
            COV_TRACE_M2=cov_trace,
            RISK_TIER="GREEN",
        )
        return self._upsert_snapshot(
            obj1_id=cdm.OBJECT1.OBJECT_DESIGNATOR,
            obj1_name=cdm.OBJECT1.OBJECT_NAME,
            obj2_id=cdm.OBJECT2.OBJECT_DESIGNATOR,
            obj2_name=cdm.OBJECT2.OBJECT_NAME,
            snapshot=snap,
        )

    def ingest_cdms(
        self,
        cdms: Sequence[CDMMessage],
        *,
        hbr_m: float = 20.0,
    ) -> list[ConjunctionEvent]:
        """Ingest a batch of CDMs sorted chronologically by CREATION_DATE."""
        for cdm in sorted(cdms, key=lambda c: (c.CREATION_DATE, c.MESSAGE_ID)):
            self.ingest_cdm(cdm, hbr_m=hbr_m)
        return self.events()

    def ingest_candidate(
        self,
        candidate: ConjunctionCandidate,
        *,
        creation_date: datetime | None = None,
        message_id: str | None = None,
    ) -> ConjunctionEvent:
        """Ingest a screening ConjunctionCandidate into its conjunction event sequence."""
        created = _norm_utc(creation_date) if creation_date is not None else datetime.now(UTC)
        msg_id = (
            message_id
            or f"SCR-{candidate.OBJECT1.OBJECT_DESIGNATOR}-"
            f"{candidate.OBJECT2.OBJECT_DESIGNATOR}-{created.strftime('%Y%m%dT%H%M%SZ')}"
        )
        time_to_tca_h = (candidate.TCA - created).total_seconds() / 3600.0
        snap = EventSnapshot(
            CREATION_DATE=created,
            SOURCE_TYPE="screening",
            MESSAGE_ID=msg_id,
            TCA=candidate.TCA,
            TIME_TO_TCA_HOURS=time_to_tca_h,
            MISS_DISTANCE_M=candidate.MISS_DISTANCE_KM * 1000.0,
            RELATIVE_SPEED_MS=candidate.RELATIVE_SPEED_KMS * 1000.0,
            COLLISION_PROBABILITY=candidate.COLLISION_PROBABILITY,
            MAHALANOBIS_DISTANCE=None,
            RTN_SIGMA_M=None,
            COV_TRACE_M2=None,
            RISK_TIER="GREEN",
        )
        return self._upsert_snapshot(
            obj1_id=candidate.OBJECT1.OBJECT_DESIGNATOR,
            obj1_name=candidate.OBJECT1.OBJECT_NAME,
            obj2_id=candidate.OBJECT2.OBJECT_DESIGNATOR,
            obj2_name=candidate.OBJECT2.OBJECT_NAME,
            snapshot=snap,
        )

    def get(self, event_id: str) -> ConjunctionEvent | None:
        return self._events.get(event_id)

    def events(self) -> list[ConjunctionEvent]:
        """Return all tracked events ordered by risk tier desc, peak Pc desc, miss dist asc."""
        return sorted(
            self._events.values(),
            key=lambda e: (
                -_TIER_RANK[e.CURRENT_TIER],
                -(e.SNAPSHOTS[-1].COLLISION_PROBABILITY or 0.0),
                e.SNAPSHOTS[-1].MISS_DISTANCE_M,
                e.CONJUNCTION_EVENT_ID,
            ),
        )

    def to_json(self, *, indent: int = 2) -> str:
        payload = [e.model_dump(mode="json") for e in self.events()]
        return json.dumps(payload, indent=indent) + "\n"

    @classmethod
    def from_json(
        cls,
        raw_json: str,
        *,
        policy: AlertPolicy | None = None,
        tca_tolerance_s: float = 300.0,
    ) -> EventTracker:
        tracker = cls(policy=policy, tca_tolerance_s=tca_tolerance_s)
        items = json.loads(raw_json)
        for item in items:
            ev = ConjunctionEvent.model_validate(item)
            tracker._events[ev.CONJUNCTION_EVENT_ID] = ev
            tracker._index_event(ev)
        return tracker


# ---------------------------------------------------------------------------
# Deduplicated Alerting & Pluggable AlertSink Notifiers
# ---------------------------------------------------------------------------


class AlertRecord(BaseModel):
    """Persisted per-event alert state used to suppress duplicate 2-hour refresh alerts."""

    model_config = ConfigDict(allow_inf_nan=False)

    CONJUNCTION_EVENT_ID: str
    LAST_TIER: RiskTier
    LAST_PC: float | None = None
    LAST_MISS_M: float
    LAST_ALERTED_UTC: datetime
    ALERT_COUNT: int = Field(default=1, ge=1)

    @field_validator("LAST_ALERTED_UTC", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _norm_utc(value)


class AlertNotification(BaseModel):
    """Structured alert payload delivered to AlertSink implementations."""

    model_config = ConfigDict(allow_inf_nan=False)

    CONJUNCTION_EVENT_ID: str
    PREVIOUS_TIER: RiskTier | None = None
    NEW_TIER: RiskTier
    REASON: str
    OBJECT1_DESIGNATOR: str
    OBJECT1_NAME: str
    OBJECT2_DESIGNATOR: str
    OBJECT2_NAME: str
    TCA: datetime
    MISS_DISTANCE_M: float
    COLLISION_PROBABILITY: float | None = None
    TREND_CLASSIFICATION: TrendClassification
    TREND_SUMMARY: str
    GENERATED_UTC: datetime

    @field_validator("TCA", "GENERATED_UTC", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _norm_utc(value)


class AlertDecision(BaseModel):
    """Result of evaluating one ConjunctionEvent against AlertPolicy and AlertStateStore."""

    model_config = ConfigDict(allow_inf_nan=False)

    CONJUNCTION_EVENT_ID: str
    SHOULD_ALERT: bool
    REASON: str
    PREVIOUS_TIER: RiskTier | None = None
    NEW_TIER: RiskTier
    NOTIFICATION: AlertNotification | None = None
    DELIVERY_ERRORS: list[str] = Field(default_factory=list)


class AlertStateStore:
    """JSON-backed deduplication state store for repeated scheduled screening runs."""

    def __init__(self, records: dict[str, AlertRecord] | None = None) -> None:
        self._records: dict[str, AlertRecord] = dict(records or {})

    def get(self, event_id: str) -> AlertRecord | None:
        return self._records.get(event_id)

    def put(self, record: AlertRecord) -> None:
        self._records[record.CONJUNCTION_EVENT_ID] = record

    def to_json(self, *, indent: int = 2) -> str:
        payload = {k: v.model_dump(mode="json") for k, v in sorted(self._records.items())}
        return json.dumps(payload, indent=indent) + "\n"

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> AlertStateStore:
        p = Path(path)
        if not p.exists():
            return cls()
        raw = json.loads(p.read_text(encoding="utf-8"))
        return cls({k: AlertRecord.model_validate(v) for k, v in raw.items()})


def _evaluate_alert_pending(
    event: ConjunctionEvent,
    *,
    policy: AlertPolicy | None = None,
    state_store: AlertStateStore | None = None,
    now_utc: datetime | None = None,
) -> tuple[AlertDecision, AlertRecord | None]:
    """Compute an AlertDecision and optional pending AlertRecord without mutating state_store."""
    pol = policy or AlertPolicy()
    store = state_store if state_store is not None else AlertStateStore()
    now = _norm_utc(now_utc) if now_utc is not None else datetime.now(UTC)
    latest = event.SNAPSHOTS[-1]
    prev = store.get(event.CONJUNCTION_EVENT_ID)
    prev_tier = prev.LAST_TIER if prev is not None else None

    effective_tier = pol.classify_tier(
        pc=latest.COLLISION_PROBABILITY,
        miss_distance_m=latest.MISS_DISTANCE_M,
        previous_tier=prev_tier,
    )

    should_alert = False
    reason = "SUPPRESSED_NO_ESCALATION"

    if prev is None:
        if _TIER_RANK[effective_tier] >= _TIER_RANK[pol.min_alert_tier]:
            should_alert = True
            reason = f"INITIAL_{effective_tier}"
        else:
            reason = f"BELOW_MIN_TIER_{effective_tier}"
    elif _TIER_RANK[effective_tier] > _TIER_RANK[prev.LAST_TIER]:
        should_alert = True
        reason = f"ESCALATED_{prev.LAST_TIER}_TO_{effective_tier}"
    elif (
        _TIER_RANK[effective_tier] < _TIER_RANK[prev.LAST_TIER]
        and pol.notify_on_deescalation
        and _TIER_RANK[prev.LAST_TIER] >= _TIER_RANK[pol.min_alert_tier]
    ):
        should_alert = True
        reason = f"DEESCALATED_{prev.LAST_TIER}_TO_{effective_tier}"
    elif (
        _TIER_RANK[effective_tier] >= _TIER_RANK[pol.min_alert_tier]
        and prev.LAST_PC is not None
        and prev.LAST_PC > 0.0
        and latest.COLLISION_PROBABILITY is not None
        and prev.LAST_PC * pol.pc_jump_ratio <= latest.COLLISION_PROBABILITY
    ):
        should_alert = True
        reason = f"PC_SURGE_{latest.COLLISION_PROBABILITY / prev.LAST_PC:.1f}X"

    notification: AlertNotification | None = None
    pending_record: AlertRecord | None = None
    if should_alert:
        notification = AlertNotification(
            CONJUNCTION_EVENT_ID=event.CONJUNCTION_EVENT_ID,
            PREVIOUS_TIER=prev_tier,
            NEW_TIER=effective_tier,
            REASON=reason,
            OBJECT1_DESIGNATOR=event.OBJECT1_DESIGNATOR,
            OBJECT1_NAME=event.OBJECT1_NAME,
            OBJECT2_DESIGNATOR=event.OBJECT2_DESIGNATOR,
            OBJECT2_NAME=event.OBJECT2_NAME,
            TCA=event.LATEST_TCA,
            MISS_DISTANCE_M=latest.MISS_DISTANCE_M,
            COLLISION_PROBABILITY=latest.COLLISION_PROBABILITY,
            TREND_CLASSIFICATION=event.TREND.CLASSIFICATION,
            TREND_SUMMARY=event.TREND.SUMMARY,
            GENERATED_UTC=now,
        )
        pending_record = AlertRecord(
            CONJUNCTION_EVENT_ID=event.CONJUNCTION_EVENT_ID,
            LAST_TIER=effective_tier,
            LAST_PC=latest.COLLISION_PROBABILITY,
            LAST_MISS_M=latest.MISS_DISTANCE_M,
            LAST_ALERTED_UTC=now,
            ALERT_COUNT=(prev.ALERT_COUNT + 1) if prev is not None else 1,
        )
    elif prev is not None and effective_tier != prev.LAST_TIER:
        # Track silent de-escalation so a later re-escalation alerts cleanly
        pending_record = AlertRecord(
            CONJUNCTION_EVENT_ID=event.CONJUNCTION_EVENT_ID,
            LAST_TIER=effective_tier,
            LAST_PC=latest.COLLISION_PROBABILITY,
            LAST_MISS_M=latest.MISS_DISTANCE_M,
            LAST_ALERTED_UTC=prev.LAST_ALERTED_UTC,
            ALERT_COUNT=prev.ALERT_COUNT,
        )

    decision = AlertDecision(
        CONJUNCTION_EVENT_ID=event.CONJUNCTION_EVENT_ID,
        SHOULD_ALERT=should_alert,
        REASON=reason,
        PREVIOUS_TIER=prev_tier,
        NEW_TIER=effective_tier,
        NOTIFICATION=notification,
    )
    return decision, pending_record


def evaluate_alert(
    event: ConjunctionEvent,
    *,
    policy: AlertPolicy | None = None,
    state_store: AlertStateStore | None = None,
    now_utc: datetime | None = None,
    commit: bool = True,
) -> AlertDecision:
    """Decide whether an event should trigger an alert without re-alerting on steady refreshes."""
    store = state_store if state_store is not None else AlertStateStore()
    decision, pending_record = _evaluate_alert_pending(
        event,
        policy=policy,
        state_store=store,
        now_utc=now_utc,
    )
    if commit and pending_record is not None:
        store.put(pending_record)
    return decision


class AlertSink(Protocol):
    """Protocol for pluggable alert delivery backends."""

    def send(self, alert: AlertNotification) -> None: ...


class MemoryAlertSink:
    """In-memory AlertSink useful for testing and SDK inspection."""

    def __init__(self) -> None:
        self.sent: list[AlertNotification] = []

    def send(self, alert: AlertNotification) -> None:
        self.sent.append(alert)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP redirects to prevent SSRF bypasses via 3xx responses."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise ValueError(f"HTTP redirects are not allowed for webhook requests (HTTP {code})")


def _is_disallowed_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return _is_disallowed_ip(ip.ipv4_mapped)
    return bool(
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _validate_webhook_url(url: str, *, allow_http: bool = False) -> None:
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme != "https" and not (allow_http and scheme == "http"):
        msg = f"Unsupported webhook URL scheme: {url!r} (https:// required)"
        raise ValueError(msg)
    host = parsed.hostname
    if not host:
        msg = f"Webhook URL must include a hostname: {url!r}"
        raise ValueError(msg)
    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        addr_infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        msg = f"Failed to resolve webhook hostname {host!r}: {exc}"
        raise ValueError(msg) from exc
    if not addr_infos:
        msg = f"Could not resolve webhook hostname: {host!r}"
        raise ValueError(msg)
    for info in addr_infos:
        raw_ip = str(info[4][0]).split("%", 1)[0]
        ip = ipaddress.ip_address(raw_ip)
        if _is_disallowed_ip(ip):
            msg = f"Refusing webhook request to disallowed IP address: {ip}"
            raise ValueError(msg)


def _post_json(
    url: str,
    payload: dict[str, object],
    *,
    timeout_s: float = 10.0,
    allow_http: bool = False,
) -> None:
    _validate_webhook_url(url, allow_http=allow_http)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "OrbitGuard-Alerts/1.1"},
        method="POST",
    )
    opener = urllib.request.build_opener(_NoRedirectHandler())
    with opener.open(req, timeout=timeout_s):
        pass


def _format_alert_headline(alert: AlertNotification) -> str:
    pc_txt = (
        f"Pc={alert.COLLISION_PROBABILITY:.2e}"
        if alert.COLLISION_PROBABILITY is not None
        else "Pc=N/A"
    )
    return (
        f"[{alert.NEW_TIER}] {alert.CONJUNCTION_EVENT_ID} ({alert.REASON}): "
        f"{alert.OBJECT1_NAME} vs {alert.OBJECT2_NAME} | "
        f"TCA {alert.TCA.strftime('%Y-%m-%d %H:%M:%S')} UTC | "
        f"miss {alert.MISS_DISTANCE_M:.1f} m | {pc_txt}"
    )


class WebhookAlertSink:
    """Generic HTTP JSON webhook notifier."""

    def __init__(self, url: str, *, timeout_s: float = 10.0) -> None:
        self.url = url
        self.timeout_s = timeout_s

    def build_payload(self, alert: AlertNotification) -> dict[str, object]:
        return alert.model_dump(mode="json")

    def send(self, alert: AlertNotification) -> None:
        _post_json(self.url, self.build_payload(alert), timeout_s=self.timeout_s)


class SlackAlertSink:
    """Slack Incoming Webhook notifier."""

    def __init__(self, webhook_url: str, *, timeout_s: float = 10.0) -> None:
        self.webhook_url = webhook_url
        self.timeout_s = timeout_s

    def build_payload(self, alert: AlertNotification) -> dict[str, object]:
        return {
            "text": _format_alert_headline(alert),
            "blocks": [
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*{_format_alert_headline(alert)}*\n{alert.TREND_SUMMARY}",
                    },
                }
            ],
        }

    def send(self, alert: AlertNotification) -> None:
        _post_json(self.webhook_url, self.build_payload(alert), timeout_s=self.timeout_s)


class DiscordAlertSink:
    """Discord Webhook notifier."""

    _TIER_COLOR: ClassVar[dict[RiskTier, int]] = {
        "GREEN": 0x22C55E,
        "AMBER": 0xF59E0B,
        "RED": 0xEF4444,
    }

    def __init__(self, webhook_url: str, *, timeout_s: float = 10.0) -> None:
        self.webhook_url = webhook_url
        self.timeout_s = timeout_s

    def build_payload(self, alert: AlertNotification) -> dict[str, object]:
        return {
            "content": _format_alert_headline(alert),
            "embeds": [
                {
                    "title": f"{alert.CONJUNCTION_EVENT_ID} ({alert.NEW_TIER})",
                    "description": alert.TREND_SUMMARY,
                    "color": self._TIER_COLOR[alert.NEW_TIER],
                }
            ],
        }

    def send(self, alert: AlertNotification) -> None:
        _post_json(self.webhook_url, self.build_payload(alert), timeout_s=self.timeout_s)


class PagerDutyAlertSink:
    """PagerDuty Events API v2 notifier deduplicated by CONJUNCTION_EVENT_ID."""

    EVENTS_V2_URL = "https://events.pagerduty.com/v2/enqueue"

    def __init__(
        self,
        routing_key: str,
        *,
        endpoint: str = EVENTS_V2_URL,
        timeout_s: float = 10.0,
    ) -> None:
        self.routing_key = routing_key
        self.endpoint = endpoint
        self.timeout_s = timeout_s

    def build_payload(self, alert: AlertNotification) -> dict[str, object]:
        severity = "critical" if alert.NEW_TIER == "RED" else "warning"
        action = "resolve" if alert.NEW_TIER == "GREEN" else "trigger"
        return {
            "routing_key": self.routing_key,
            "event_action": action,
            "dedup_key": alert.CONJUNCTION_EVENT_ID,
            "payload": {
                "summary": _format_alert_headline(alert),
                "source": "orbitguard",
                "severity": severity,
                "custom_details": alert.model_dump(mode="json"),
            },
        }

    def send(self, alert: AlertNotification) -> None:
        _post_json(self.endpoint, self.build_payload(alert), timeout_s=self.timeout_s)


class EmailSMTPSink:
    """Stdlib SMTP email notifier (supports STARTTLS and optional login)."""

    def __init__(
        self,
        *,
        host: str,
        port: int = 587,
        sender: str,
        recipients: Sequence[str],
        username: str | None = None,
        password: str | None = None,
        use_starttls: bool = True,
        timeout_s: float = 10.0,
    ) -> None:
        self.host = host
        self.port = port
        self.sender = sender
        self.recipients = list(recipients)
        self.username = username
        self.password = password
        self.use_starttls = use_starttls
        self.timeout_s = timeout_s

    def build_message(self, alert: AlertNotification) -> EmailMessage:
        msg = EmailMessage()
        headline = _format_alert_headline(alert)
        msg["Subject"] = headline.replace("\r", " ").replace("\n", " ")
        msg["From"] = self.sender
        msg["To"] = ", ".join(self.recipients)
        msg.set_content(
            f"{headline}\n\n"
            f"Trend: {alert.TREND_SUMMARY}\n"
            f"Payload:\n{alert.model_dump_json(indent=2)}\n"
        )
        return msg

    def send(self, alert: AlertNotification) -> None:
        msg = self.build_message(alert)
        with smtplib.SMTP(self.host, self.port, timeout=self.timeout_s) as smtp:
            if self.use_starttls:
                smtp.starttls(context=ssl.create_default_context())
            if self.username and self.password:
                smtp.login(self.username, self.password)
            smtp.send_message(msg)


def dispatch_alerts(
    events: Sequence[ConjunctionEvent],
    sinks: Sequence[AlertSink],
    *,
    policy: AlertPolicy | None = None,
    state_store: AlertStateStore | None = None,
    now_utc: datetime | None = None,
) -> list[AlertDecision]:
    """Evaluate all events and deliver only deduplicated alerts to every configured sink.

    State is committed only after at least one sink succeeds (or when ``sinks`` is empty
    for dry-run evaluation). Per-sink exceptions are logged and isolated so remaining
    sinks and events continue processing, and failed deliveries remain eligible for retry.
    """
    store = state_store if state_store is not None else AlertStateStore()
    decisions: list[AlertDecision] = []
    for event in events:
        decision, pending_record = _evaluate_alert_pending(
            event,
            policy=policy,
            state_store=store,
            now_utc=now_utc,
        )
        if decision.SHOULD_ALERT and decision.NOTIFICATION is not None:
            if not sinks:
                if pending_record is not None:
                    store.put(pending_record)
            else:
                succeeded = 0
                errors: list[str] = []
                for sink in sinks:
                    try:
                        sink.send(decision.NOTIFICATION)
                        succeeded += 1
                    except Exception as exc:
                        sink_name = type(sink).__name__
                        logger.error(
                            "Alert sink %s failed for event %s: %s",
                            sink_name,
                            decision.CONJUNCTION_EVENT_ID,
                            exc,
                        )
                        errors.append(f"{sink_name}: {exc}")
                if errors:
                    decision = decision.model_copy(update={"DELIVERY_ERRORS": errors})
                if succeeded > 0 and pending_record is not None:
                    store.put(pending_record)
        elif pending_record is not None:
            store.put(pending_record)
        decisions.append(decision)
    return decisions
