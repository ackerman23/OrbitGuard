"""Unit tests for multi-CDM sequence evolution tracker and deduplicated alerting (OG-51 / #91)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from typer.testing import CliRunner

from orbitguard.ccsds import CDMMessage, CDMObject, write_cdm_kvn
from orbitguard.cli import app
from orbitguard.events import (
    AlertPolicy,
    AlertStateStore,
    DiscordAlertSink,
    EmailSMTPSink,
    EventTracker,
    MemoryAlertSink,
    PagerDutyAlertSink,
    SlackAlertSink,
    WebhookAlertSink,
    conjunction_event_id,
    dispatch_alerts,
    evaluate_alert,
)


def _diag_cov6(r_var: float, t_var: float, n_var: float) -> tuple[tuple[float, ...], ...]:
    return (
        (r_var, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, t_var, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, n_var, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.01, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.01, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.01),
    )


def _make_cdm(
    *,
    msg_id: str,
    creation: datetime,
    tca: datetime,
    miss_m: float,
    cov_scale: float = 1.0,
    pc: float | None = None,
    obj1_id: str = "25544",
    obj2_id: str = "49863",
) -> CDMMessage:
    c1 = _diag_cov6(10_000.0 * cov_scale, 90_000.0 * cov_scale, 20_000.0 * cov_scale)
    c2 = _diag_cov6(20_000.0 * cov_scale, 160_000.0 * cov_scale, 30_000.0 * cov_scale)
    return CDMMessage(
        CREATION_DATE=creation,
        ORIGINATOR="TEST",
        MESSAGE_ID=msg_id,
        TCA=tca,
        MISS_DISTANCE_M=miss_m,
        RELATIVE_SPEED_MS=14_000.0,
        RELATIVE_POSITION_RTN_M=(miss_m * 0.3, 0.0, miss_m * (1.0 - 0.09) ** 0.5),
        RELATIVE_VELOCITY_RTN_MS=(0.0, -14_000.0, 0.0),
        COLLISION_PROBABILITY=pc,
        OBJECT1=CDMObject(
            OBJECT="OBJECT1",
            OBJECT_DESIGNATOR=obj1_id,
            OBJECT_NAME="ISS (ZARYA)",
            POSITION_KM=(6800.0, 0.0, 0.0),
            VELOCITY_KMS=(0.0, 7.66, 0.0),
            COVARIANCE_RTN_M2=c1,  # type: ignore[arg-type]
        ),
        OBJECT2=CDMObject(
            OBJECT="OBJECT2",
            OBJECT_DESIGNATOR=obj2_id,
            OBJECT_NAME="COSMOS 1408 DEB",
            POSITION_KM=(6800.0, 0.0, miss_m * 1e-3),
            VELOCITY_KMS=(0.0, -7.66, 0.0),
            COVARIANCE_RTN_M2=c2,  # type: ignore[arg-type]
        ),
    )


def test_conjunction_event_id_is_order_independent_and_deterministic() -> None:
    tca = datetime(2026, 12, 25, 4, 18, 42, tzinfo=UTC)
    id_ab = conjunction_event_id("25544", "49863", tca)
    id_ba = conjunction_event_id("49863", "25544", tca + timedelta(seconds=25))
    assert id_ab == id_ba
    assert id_ab == "OG-EVT-25544-49863-20261225T0420Z"


def test_converging_threat_vs_diluting_false_alarm() -> None:
    tca = datetime(2026, 12, 25, 4, 18, 42, tzinfo=UTC)
    t0 = tca - timedelta(hours=48)

    # Sequence 1: converging threat (miss drops, covariance shrinks, Pc climbs)
    converging = [
        _make_cdm(
            msg_id="CONV-1",
            creation=t0,
            tca=tca + timedelta(seconds=3),
            miss_m=900.0,
            cov_scale=5.0,
            pc=2e-6,
        ),
        _make_cdm(
            msg_id="CONV-2",
            creation=t0 + timedelta(hours=16),
            tca=tca + timedelta(seconds=1.5),
            miss_m=420.0,
            cov_scale=2.0,
            pc=3e-5,
        ),
        _make_cdm(
            msg_id="CONV-3",
            creation=t0 + timedelta(hours=36),
            tca=tca,
            miss_m=120.0,
            cov_scale=0.5,
            pc=4.5e-4,
        ),
    ]

    # Sequence 2: diluting false alarm (covariance shrinks, miss stays wide, Pc drops)
    diluting = [
        _make_cdm(
            msg_id="DIL-1",
            creation=t0,
            tca=tca,
            miss_m=1200.0,
            cov_scale=8.0,
            pc=2e-5,
            obj2_id="55555",
        ),
        _make_cdm(
            msg_id="DIL-2",
            creation=t0 + timedelta(hours=24),
            tca=tca,
            miss_m=1500.0,
            cov_scale=1.0,
            pc=1e-7,
            obj2_id="55555",
        ),
    ]

    tracker = EventTracker()
    events = tracker.ingest_cdms(converging + diluting)
    assert len(events) == 2

    by_obj2 = {e.OBJECT2_DESIGNATOR: e for e in events}
    ev_conv = by_obj2["49863"]
    ev_dil = by_obj2["55555"]

    assert ev_conv.CURRENT_TIER == "RED"
    assert ev_conv.TREND.CLASSIFICATION == "CONVERGING_THREAT"
    assert ev_conv.TREND.COV_SHRINKAGE_RATIO is not None
    assert abs(ev_conv.TREND.COV_SHRINKAGE_RATIO - 0.1) < 1e-3
    assert abs(ev_conv.TREND.TCA_SHIFT_S - (-3.0)) < 1e-9
    assert len(ev_conv.SNAPSHOTS) == 3

    assert ev_dil.CURRENT_TIER == "GREEN"
    assert ev_dil.TREND.CLASSIFICATION == "DILUTING_FALSE_ALARM"

    # JSON round-trip preserves events identically
    restored = EventTracker.from_json(tracker.to_json())
    assert [e.CONJUNCTION_EVENT_ID for e in restored.events()] == [
        e.CONJUNCTION_EVENT_ID for e in events
    ]


def test_deduplicated_alerting_hysteresis_and_sinks(tmp_path: Path) -> None:
    tca = datetime(2026, 12, 25, 4, 18, 42, tzinfo=UTC)
    t0 = tca - timedelta(hours=24)
    policy = AlertPolicy(red_pc=1e-4, amber_pc=1e-5, deescalation_hysteresis=0.5, pc_jump_ratio=3.0)
    store = AlertStateStore()
    sink = MemoryAlertSink()

    # Refresh 1: AMBER -> alerts once
    tracker = EventTracker(policy=policy)
    tracker.ingest_cdm(_make_cdm(msg_id="R1", creation=t0, tca=tca, miss_m=500.0, pc=2.0e-5))
    d1 = dispatch_alerts(tracker.events(), [sink], policy=policy, state_store=store, now_utc=t0)
    assert d1[0].SHOULD_ALERT is True
    assert d1[0].REASON == "INITIAL_AMBER"
    assert len(sink.sent) == 1

    # Refresh 2 (2 hours later): steady AMBER with slight noise -> suppressed!
    t2 = t0 + timedelta(hours=2)
    tracker.ingest_cdm(_make_cdm(msg_id="R2", creation=t2, tca=tca, miss_m=490.0, pc=2.4e-5))
    d2 = dispatch_alerts(tracker.events(), [sink], policy=policy, state_store=store, now_utc=t2)
    assert d2[0].SHOULD_ALERT is False
    assert d2[0].REASON == "SUPPRESSED_NO_ESCALATION"
    assert len(sink.sent) == 1

    # Refresh 3: minor dip below amber_pc (7e-6 >= 5e-6 hysteresis band) stays AMBER, no flapping
    t3 = t0 + timedelta(hours=4)
    tracker.ingest_cdm(_make_cdm(msg_id="R3", creation=t3, tca=tca, miss_m=520.0, pc=7.0e-6))
    d3 = evaluate_alert(tracker.events()[0], policy=policy, state_store=store, now_utc=t3)
    assert d3.NEW_TIER == "AMBER"
    assert d3.SHOULD_ALERT is False

    # Refresh 4: escalates to RED -> alerts!
    t4 = t0 + timedelta(hours=6)
    tracker.ingest_cdm(_make_cdm(msg_id="R4", creation=t4, tca=tca, miss_m=150.0, pc=2.5e-4))
    d4 = dispatch_alerts(tracker.events(), [sink], policy=policy, state_store=store, now_utc=t4)
    assert d4[0].SHOULD_ALERT is True
    assert d4[0].REASON == "ESCALATED_AMBER_TO_RED"
    assert len(sink.sent) == 2

    # State persistence round-trip
    state_path = tmp_path / "alert_state.json"
    store.save(state_path)
    reloaded = AlertStateStore.load(state_path)
    d5 = evaluate_alert(tracker.events()[0], policy=policy, state_store=reloaded, now_utc=t4)
    assert d5.SHOULD_ALERT is False

    # Verify payload builders for all pluggable AlertSink adapters (no network)
    notif = sink.sent[-1]
    assert (
        WebhookAlertSink("https://example.invalid/hook").build_payload(notif)["NEW_TIER"] == "RED"
    )
    assert "blocks" in SlackAlertSink("https://hooks.slack.com/services/T/B/X").build_payload(notif)
    assert "embeds" in DiscordAlertSink("https://discord.com/api/webhooks/1/2").build_payload(notif)
    pd_payload = PagerDutyAlertSink("routing-key").build_payload(notif)
    assert pd_payload["dedup_key"] == notif.CONJUNCTION_EVENT_ID
    assert pd_payload["event_action"] == "trigger"
    email_msg = EmailSMTPSink(
        host="smtp.example.invalid",
        sender="alerts@example.invalid",
        recipients=["ops@example.invalid"],
    ).build_message(notif)
    assert notif.CONJUNCTION_EVENT_ID in str(email_msg["Subject"])


def test_cli_track_cdms_end_to_end(tmp_path: Path) -> None:
    tca = datetime(2026, 12, 25, 4, 18, 42, tzinfo=UTC)
    t0 = tca - timedelta(hours=24)
    cdm_dir = tmp_path / "cdms"
    cdm_dir.mkdir()
    for idx, (hrs, miss, cov_s) in enumerate([(0, 800.0, 4.0), (12, 300.0, 1.0)], start=1):
        cdm = _make_cdm(
            msg_id=f"CLI-{idx}",
            creation=t0 + timedelta(hours=hrs),
            tca=tca,
            miss_m=miss,
            cov_scale=cov_s,
            pc=None,
        )
        (cdm_dir / f"cdm_{idx}.kvn").write_text(write_cdm_kvn(cdm), encoding="utf-8")

    out_json = tmp_path / "events.json"
    state_file = tmp_path / "state.json"
    runner = CliRunner()

    res1 = runner.invoke(
        app,
        ["track-cdms", str(cdm_dir), "--out-json", str(out_json), "--state-file", str(state_file)],
    )
    assert res1.exit_code == 0, res1.output
    assert "OG-EVT-25544-49863-" in res1.output
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data) == 1
    assert len(data[0]["SNAPSHOTS"]) == 2

    # Second run with same CDMs must suppress re-alert
    res2 = runner.invoke(
        app,
        ["track-cdms", str(cdm_dir), "--state-file", str(state_file)],
    )
    assert res2.exit_code == 0, res2.output
    assert "SUPPRESSED_NO_ESCALATION" in res2.output or "BELOW_MIN_TIER" in res2.output
