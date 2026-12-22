import { useMemo, useState } from "react";
import type { CatalogObject, ConjunctionCandidate } from "../types";
import { initSatrec } from "../lib/orbitMath";
import {
  formatMissContext,
  formatSpeedContext,
  getFreshnessInfo,
  sampleDistanceCurve,
} from "../lib/relatable";
import { DistanceChart } from "./DistanceChart";

interface ConjunctionInspectorProps {
  candidate: ConjunctionCandidate;
  objectsById: Map<string, CatalogObject>;
  simTime: Date;
  onReplay: () => void;
  onJumpToTca: () => void;
  onScrubDt: (dtSeconds: number) => void;
  onClose: () => void;
}

export function ConjunctionInspector({
  candidate,
  objectsById,
  simTime,
  onReplay,
  onJumpToTca,
  onScrubDt,
  onClose,
}: ConjunctionInspectorProps) {
  const [showWhyOpen, setShowWhyOpen] = useState(false);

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
  const fresh1 = getFreshnessInfo(candidate.OBJECT1.ELEMENT_AGE_DAYS);
  const fresh2 = getFreshnessInfo(candidate.OBJECT2.ELEMENT_AGE_DAYS);

  const [rKm, iKm, cKm] = candidate.RELATIVE_POSITION_RIC_KM;
  const maxRic = Math.max(0.001, Math.abs(rKm), Math.abs(iKm), Math.abs(cKm));

  return (
    <aside className="hud-panel inspector-drawer" aria-label="Conjunction encounter inspector">
      <div className="inspector-header">
        <div>
          <span className="status-pill">Non-operational screening</span>
          <h2 className="inspector-title" style={{ marginTop: "0.45rem" }}>
            <span className="dot-primary" /> {candidate.OBJECT1.OBJECT_NAME}
          </h2>
          <h2 className="inspector-title">
            <span className="dot-secondary" /> {candidate.OBJECT2.OBJECT_NAME}
          </h2>
          <p className="inspector-id mono">
            {candidate.OBJECT1.OBJECT_DESIGNATOR} vs {candidate.OBJECT2.OBJECT_DESIGNATOR}
          </p>
        </div>
        <button type="button" className="ghost-btn compact-btn" onClick={onClose}>
          Close
        </button>
      </div>

      {/* Replay controls */}
      <div className="replay-row">
        <button type="button" className="primary-btn" onClick={onReplay}>
          Replay TCA − 45s
        </button>
        <button type="button" className="ghost-btn" onClick={onJumpToTca}>
          Jump to TCA
        </button>
      </div>

      {/* Relatable metrics */}
      <div className="metric-block">
        <div className="metric-pair">
          <div>
            <div className="metric-label">Miss distance</div>
            <div className="metric-big hot mono">{candidate.MISS_DISTANCE_KM.toFixed(4)} km</div>
            <div className="metric-context">{missCtx}</div>
          </div>
          <div>
            <div className="metric-label">Relative speed</div>
            <div className="metric-big mono">{candidate.RELATIVE_SPEED_KMS.toFixed(2)} km/s</div>
            <div className="metric-context">
              {speedCtx.kmh} &bull; {speedCtx.spherePassSec}
            </div>
          </div>
        </div>
        <div className="tca-line mono">
          TCA: {candidate.TCA.replace("T", " ").slice(0, 23)} UTC
        </div>
      </div>

      {/* Verified Python RIC breakdown */}
      <div className="ric-block">
        <div className="section-label">Primary-frame RIC breakdown (km)</div>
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

      {/* Interactive d(t) chart */}
      <DistanceChart
        points={curvePoints}
        thresholdKm={candidate.SCREENING_THRESHOLD_KM}
        currentDtSeconds={currentDtSeconds}
        onScrubDt={onScrubDt}
      />

      {/* Element freshness & honest SGP4 uncertainty note */}
      <div className="freshness-block">
        <div className="freshness-row">
          <span>{candidate.OBJECT1.OBJECT_NAME}</span>
          <span className={`fresh-pill tone-${fresh1.tone} mono`}>
            {Math.abs(candidate.OBJECT1.ELEMENT_AGE_DAYS).toFixed(2)}d &bull; {fresh1.label}
          </span>
        </div>
        <div className="freshness-row">
          <span>{candidate.OBJECT2.OBJECT_NAME}</span>
          <span className={`fresh-pill tone-${fresh2.tone} mono`}>
            {Math.abs(candidate.OBJECT2.ELEMENT_AGE_DAYS).toFixed(2)}d &bull; {fresh2.label}
          </span>
        </div>

        <button
          type="button"
          className="link-toggle"
          onClick={() => setShowWhyOpen((v) => !v)}
        >
          {showWhyOpen ? "Hide" : "Why SGP4 ≠ collision warning"}
        </button>
        {showWhyOpen ? (
          <p className="explainer-text">
            Public CelesTrak GP elements carry no covariance matrices and drift roughly 1–3 km/day
            in-track due to atmospheric drag and unmodeled maneuvers ({fresh1.driftNote}). Real
            collision avoidance requires Special Perturbations ephemerides and covariance CDMs.
          </p>
        ) : null}
      </div>
    </aside>
  );
}
