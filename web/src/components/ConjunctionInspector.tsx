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
    <aside className="dock-right" aria-label="Conjunction encounter inspector">
      <div className="insp-section insp-head">
        <div className="insp-head-top">
          <span className="non-op-tag">Non-operational candidate</span>
          <button type="button" className="btn-subtle" onClick={onClose}>
            Close
          </button>
        </div>
        <div className="pair-stack">
          <div className="pair-line">
            <span className="dot-primary" />
            <span className="pair-name">{candidate.OBJECT1.OBJECT_NAME}</span>
            <span className="pair-id mono">#{candidate.OBJECT1.OBJECT_DESIGNATOR}</span>
          </div>
          <div className="pair-line">
            <span className="dot-secondary" />
            <span className="pair-name">{candidate.OBJECT2.OBJECT_NAME}</span>
            <span className="pair-id mono">#{candidate.OBJECT2.OBJECT_DESIGNATOR}</span>
          </div>
        </div>
        <div className="action-bar">
          <button type="button" className="btn-accent" onClick={onReplay}>
            Replay TCA &minus; 45s
          </button>
          <button type="button" className="btn-subtle" onClick={onJumpToTca}>
            Jump to TCA
          </button>
        </div>
      </div>

      <div className="insp-section">
        <div className="kpi-two-col">
          <div>
            <div className="field-label">Miss distance</div>
            <div className="kpi-num hot mono">{candidate.MISS_DISTANCE_KM.toFixed(4)} km</div>
            <div className="field-sub">{missCtx}</div>
          </div>
          <div>
            <div className="field-label">Relative speed</div>
            <div className="kpi-num mono">{candidate.RELATIVE_SPEED_KMS.toFixed(2)} km/s</div>
            <div className="field-sub">
              {speedCtx.kmh} &middot; {speedCtx.spherePassSec}
            </div>
          </div>
        </div>
        <div className="tca-strip mono">
          TCA {candidate.TCA.replace("T", " ").slice(0, 23)} UTC
        </div>
      </div>

      <div className="insp-section">
        <div className="field-label">Primary-frame RIC vector (km)</div>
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
        <div className="field-label" style={{ marginBottom: "0.45rem" }}>
          Element freshness
        </div>
        <div className="fresh-row">
          <span className="fresh-name">{candidate.OBJECT1.OBJECT_NAME}</span>
          <span className={`fresh-badge tone-${fresh1.tone} mono`}>
            {Math.abs(candidate.OBJECT1.ELEMENT_AGE_DAYS).toFixed(2)}d &middot; {fresh1.label}
          </span>
        </div>
        <div className="fresh-row">
          <span className="fresh-name">{candidate.OBJECT2.OBJECT_NAME}</span>
          <span className={`fresh-badge tone-${fresh2.tone} mono`}>
            {Math.abs(candidate.OBJECT2.ELEMENT_AGE_DAYS).toFixed(2)}d &middot; {fresh2.label}
          </span>
        </div>

        <button
          type="button"
          className="text-link-btn"
          onClick={() => setShowWhyOpen((v) => !v)}
        >
          {showWhyOpen ? "Hide uncertainty note" : "Why SGP4 is not an operational warning"}
        </button>
        {showWhyOpen ? (
          <p className="explainer-copy">
            Public CelesTrak GP elements carry no covariance matrices and drift roughly 1–3 km/day
            in-track due to drag and unmodeled maneuvers ({fresh1.driftNote}). Real flight-safety
            decisions require Special Perturbations ephemerides and covariance CDMs.
          </p>
        ) : null}
      </div>
    </aside>
  );
}
