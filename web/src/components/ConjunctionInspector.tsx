import { useEffect, useMemo, useRef, useState } from "react";
import type { CatalogObject, ConjunctionCandidate } from "../types";
import { useSimClock, type SimClockStore } from "../lib/clockStore";
import { downloadCandidateJson, downloadEncounterCardPng } from "../lib/exportUtils";
import { initSatrec } from "../lib/orbitMath";
import {
  computeAgeDaysAt,
  formatMissContext,
  formatSpeedContext,
  getFreshnessInfo,
  sampleDistanceCurve,
} from "../lib/relatable";
import { DistanceChart } from "./DistanceChart";
import {
  IconChevron,
  IconClose,
  IconCopy,
  IconCrosshair,
  IconDownload,
  IconFocus,
  IconReplay,
} from "./Icons";

interface ConjunctionInspectorProps {
  candidate: ConjunctionCandidate;
  objectsById: Map<string, CatalogObject>;
  clockStore: SimClockStore;
  followFocus: boolean;
  ricViewOpen: boolean;
  onToggleRicView: () => void;
  onToggleFollow: () => void;
  onCopyLink: () => void;
  onReplay: () => void;
  onJumpToTca: () => void;
  onScrubDt: (dtSeconds: number) => void;
  onClose: () => void;
}

export function ConjunctionInspector({
  candidate,
  objectsById,
  clockStore,
  followFocus,
  ricViewOpen,
  onToggleRicView,
  onToggleFollow,
  onCopyLink,
  onReplay,
  onJumpToTca,
  onScrubDt,
  onClose,
}: ConjunctionInspectorProps) {
  const [showWhyOpen, setShowWhyOpen] = useState(false);
  const [copied, setCopied] = useState(false);
  const asideRef = useRef<HTMLElement | null>(null);
  const simTime = useSimClock(clockStore);

  useEffect(() => {
    asideRef.current?.focus();
    setCopied(false);
  }, [candidate.TCA, candidate.OBJECT1.OBJECT_DESIGNATOR, candidate.OBJECT2.OBJECT_DESIGNATOR]);

  const curvePoints = useMemo(() => {
    const objA = objectsById.get(candidate.OBJECT1.OBJECT_DESIGNATOR);
    const objB = objectsById.get(candidate.OBJECT2.OBJECT_DESIGNATOR);
    const satA = objA ? initSatrec(objA) : null;
    const satB = objB ? initSatrec(objB) : null;
    return sampleDistanceCurve(candidate, satA, satB, 90, 91);
  }, [candidate, objectsById]);

  const tcaMs = new Date(candidate.TCA).getTime();
  const currentDtSeconds = (simTime.getTime() - tcaMs) / 1000;

  const speedCtx = formatSpeedContext(candidate.RELATIVE_SPEED_KMS);
  const missCtx = formatMissContext(candidate.MISS_DISTANCE_KM);

  const age1AtTca = computeAgeDaysAt(
    candidate.OBJECT1.EPOCH ?? candidate.OBJECT1.ELEMENT_EPOCH ?? "",
    candidate.TCA,
    candidate.OBJECT1.ELEMENT_AGE_DAYS,
  );
  const age2AtTca = computeAgeDaysAt(
    candidate.OBJECT2.EPOCH ?? candidate.OBJECT2.ELEMENT_EPOCH ?? "",
    candidate.TCA,
    candidate.OBJECT2.ELEMENT_AGE_DAYS,
  );
  const fresh1 = getFreshnessInfo(age1AtTca);
  const fresh2 = getFreshnessInfo(age2AtTca);
  const worstFresh = age2AtTca > age1AtTca ? fresh2 : fresh1;

  const [rKm, iKm, cKm] = candidate.RELATIVE_POSITION_RIC_KM;
  const maxRic = Math.max(0.001, Math.abs(rKm), Math.abs(iKm), Math.abs(cKm));

  const handleCopy = () => {
    onCopyLink();
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  return (
    <aside
      ref={asideRef}
      tabIndex={-1}
      className="dock-right"
      aria-label="Close approach inspector"
    >
      <div className="insp-section insp-head">
        <div className="insp-head-top">
          <h2 className="insp-kicker">Close approach</h2>
          <div className="insp-head-actions">
            <button
              type="button"
              className={followFocus ? "icon-btn active-toggle" : "icon-btn"}
              aria-pressed={followFocus}
              onClick={onToggleFollow}
              aria-label={followFocus ? "Return to Earth view" : "Follow spacecraft"}
              title={followFocus ? "Return to Earth view" : "Follow spacecraft"}
            >
              <IconFocus />
            </button>
            <button
              type="button"
              className="icon-btn"
              onClick={handleCopy}
              aria-label="Copy shareable link"
              title={copied ? "Link copied" : "Copy shareable link"}
            >
              <IconCopy />
            </button>
            <button
              type="button"
              className="icon-btn"
              onClick={onClose}
              aria-label="Close inspector"
              title="Close inspector (Esc)"
            >
              <IconClose />
            </button>
          </div>
        </div>

        <div className="pair-stack">
          <div className="pair-line">
            <span className="dot-primary" aria-hidden="true" />
            <span className="pair-name">{candidate.OBJECT1.OBJECT_NAME}</span>
            <span className="pair-id mono">#{candidate.OBJECT1.OBJECT_DESIGNATOR}</span>
          </div>
          <div className="pair-line">
            <span className="dot-secondary" aria-hidden="true" />
            <span className="pair-name">{candidate.OBJECT2.OBJECT_NAME}</span>
            <span className="pair-id mono">#{candidate.OBJECT2.OBJECT_DESIGNATOR}</span>
          </div>
        </div>

        <div className="action-bar">
          <button type="button" className="btn-primary has-icon-left" onClick={onReplay}>
            <IconReplay />
            <span>Replay pass</span>
          </button>
          <button type="button" className="btn-subtle has-icon-left" onClick={onJumpToTca}>
            <IconCrosshair />
            <span>Jump to TCA</span>
          </button>
        </div>
        <div className="action-bar" style={{ marginTop: 8 }}>
          <button
            type="button"
            className={ricViewOpen ? "btn-primary" : "btn-subtle"}
            style={{ width: "100%", justifyContent: "center" }}
            aria-pressed={ricViewOpen}
            onClick={onToggleRicView}
          >
            {ricViewOpen ? "Return to 3D Earth Globe" : "Open 3D RIC / B-plane view"}
          </button>
        </div>

        {copied ? <div className="copied-hint">Link copied</div> : null}
      </div>

      <div className="insp-section">
        <div className="kpi-two-col">
          <div>
            <div className="field-label">Miss distance</div>
            <div
              className={
                candidate.MISS_DISTANCE_KM < 1.0 ? "kpi-num hot mono" : "kpi-num mono"
              }
            >
              {candidate.MISS_DISTANCE_KM.toFixed(3)} km
            </div>
            <div className="field-sub">{missCtx}</div>
          </div>
          <div>
            <div className="field-label">Relative speed</div>
            <div className="kpi-num mono">{candidate.RELATIVE_SPEED_KMS.toFixed(2)} km/s</div>
            <div className="field-sub">
              {speedCtx.kmh}
              <br />
              {speedCtx.spherePassSec}
            </div>
          </div>
        </div>
        <div className="tca-strip">
          <span className="field-label">Time of closest approach</span>
          <span className="mono tca-time">{candidate.TCA.replace("T", " ").slice(0, 23)} UTC</span>
        </div>
        {candidate.COLLISION_PROBABILITY != null || candidate.PC_MAX != null ? (
          <div className="tca-strip">
            <span className="field-label">
              {candidate.COLLISION_PROBABILITY != null
                ? "Collision probability (Pc)"
                : "Alfano upper bound (Pc,max)"}
            </span>
            <span className="mono tca-time">
              {candidate.COLLISION_PROBABILITY != null
                ? candidate.COLLISION_PROBABILITY.toExponential(2)
                : `≤ ${candidate.PC_MAX!.toExponential(2)}`}
              {candidate.HBR_KM != null
                ? ` · HBR ${(candidate.HBR_KM * 1000).toFixed(0)} m`
                : ""}
            </span>
            {candidate.COLLISION_PROBABILITY == null ? (
              <span className="field-sub">Worst-case bound without covariance</span>
            ) : null}
          </div>
        ) : null}
      </div>

      <div className="insp-section">
        <div className="section-title">Primary-frame RIC offset (km)</div>
        {(
          [
            ["Radial (R)", rKm],
            ["In-track (I)", iKm],
            ["Cross-track (C)", cKm],
          ] as const
        ).map(([label, val]) => (
          <div key={label} className="ric-row">
            <span className="ric-name">{label}</span>
            <div className="ric-bar-track">
              <div
                className="ric-bar-fill"
                style={{ width: `${Math.max(4, (Math.abs(val) / maxRic) * 100)}%` }}
              />
            </div>
            <span className="ric-val mono">
              {val >= 0 ? "+" : ""}
              {val.toFixed(3)}
            </span>
          </div>
        ))}
      </div>

      <div className="insp-section">
        <DistanceChart
          points={curvePoints}
          thresholdKm={candidate.SCREENING_THRESHOLD_KM}
          currentDtSeconds={currentDtSeconds}
          onScrubDt={onScrubDt}
        />
      </div>

      <div className="insp-section">
        <div className="section-title">Orbit data age at TCA</div>
        <div className="fresh-row">
          <span className="fresh-name">{candidate.OBJECT1.OBJECT_NAME}</span>
          <span className={`fresh-badge tone-${fresh1.tone} mono`}>
            {age1AtTca.toFixed(2)}d ({fresh1.label})
          </span>
        </div>
        <div className="fresh-row">
          <span className="fresh-name">{candidate.OBJECT2.OBJECT_NAME}</span>
          <span className={`fresh-badge tone-${fresh2.tone} mono`}>
            {age2AtTca.toFixed(2)}d ({fresh2.label})
          </span>
        </div>

        {candidate.COMBINED_INTRACK_DRIFT_KM ? (
          <div className="fresh-row">
            <span className="fresh-name">Est. pair drift (in-track)</span>
            <span className="mono field-sub">
              {candidate.COMBINED_INTRACK_DRIFT_KM[0].toFixed(1)}–
              {candidate.COMBINED_INTRACK_DRIFT_KM[1].toFixed(1)} km
            </span>
          </div>
        ) : null}
        {candidate.MANEUVER_WARNING ? (
          <div className="fresh-row">
            <span className="fresh-name">Maneuver check</span>
            <span className="fresh-badge tone-stale mono">Orbit jump detected</span>
          </div>
        ) : null}

        <button
          type="button"
          className="disclosure-btn"
          aria-expanded={showWhyOpen}
          onClick={() => setShowWhyOpen((v) => !v)}
        >
          <IconChevron className={showWhyOpen ? "chevron open" : "chevron"} />
          <span>Why this isn&apos;t a collision alert</span>
        </button>
        {showWhyOpen ? (
          <p className="explainer-copy">
            Public GP elements have no covariance and drift ~1–3 km/day in-track from drag and
            unmodeled burns (worst case here: {worstFresh.driftNote}). Real conjunction decisions
            use Special Perturbations ephemerides and covariance CDMs.
          </p>
        ) : null}
      </div>

      <div className="insp-section">
        <div className="section-title">Export encounter</div>
        <div className="action-bar">
          <button
            type="button"
            className="btn-subtle has-icon-left"
            onClick={() => downloadCandidateJson(candidate)}
          >
            <IconDownload />
            <span>JSON</span>
          </button>
          <button
            type="button"
            className="btn-subtle has-icon-left"
            onClick={() => downloadEncounterCardPng(candidate)}
          >
            <IconDownload />
            <span>PNG card</span>
          </button>
        </div>
      </div>
    </aside>
  );
}
