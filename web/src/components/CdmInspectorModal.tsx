import { useMemo, useState } from "react";
import {
  buildCovScaleSensitivity,
  buildHbrSensitivity,
  computeCdmPc,
  parseCdm,
  SAMPLE_CCSDS_CDM_KVN,
  type ParsedCdm,
  type PcSensitivityPoint,
} from "../lib/cdmParser";
import { downloadTextFile } from "../lib/passUtils";
import { IconClose, IconDownload } from "./Icons";

interface CdmInspectorModalProps {
  onOpenRicBPlane: (cdm: ParsedCdm) => void;
  onClose: () => void;
}

function formatPc(pc: number): string {
  if (pc <= 0) return "< 1e-12";
  if (pc < 1e-4) return pc.toExponential(2);
  return `${(pc * 100).toFixed(3)}%`;
}

function SensitivitySparkChart({
  title,
  xLabel,
  points,
  formatX,
}: {
  title: string;
  xLabel: string;
  points: PcSensitivityPoint[];
  formatX: (x: number) => string;
}) {
  const w = 280;
  const h = 110;
  const padL = 44;
  const padR = 12;
  const padT = 12;
  const padB = 22;
  const innerW = w - padL - padR;
  const innerH = h - padT - padB;

  const maxPc = Math.max(1e-7, ...points.map((p) => p.pc));
  const minX = points[0]?.x ?? 0;
  const maxX = points[points.length - 1]?.x ?? 1;
  const spanX = Math.max(1e-6, maxX - minX);

  const coords = points.map((p) => {
    const cx = padL + ((p.x - minX) / spanX) * innerW;
    const cy = padT + innerH - (p.pc / maxPc) * innerH;
    return { cx, cy, ...p };
  });
  const pathD = coords.map((c, i) => `${i === 0 ? "M" : "L"}${c.cx.toFixed(1)},${c.cy.toFixed(1)}`).join(" ");

  return (
    <div className="cdm-chart-card">
      <div className="field-label">{title}</div>
      <svg viewBox={`0 0 ${w} ${h}`} className="cdm-svg" role="img" aria-label={title}>
        <line x1={padL} y1={padT} x2={padL} y2={padT + innerH} stroke="rgba(148,163,184,0.25)" />
        <line
          x1={padL}
          y1={padT + innerH}
          x2={w - padR}
          y2={padT + innerH}
          stroke="rgba(148,163,184,0.25)"
        />
        <text x={padL - 5} y={padT + 8} textAnchor="end" className="cdm-axis-txt">
          {maxPc.toExponential(0)}
        </text>
        <text x={padL - 5} y={padT + innerH} textAnchor="end" className="cdm-axis-txt">
          0
        </text>
        <text x={padL} y={h - 5} textAnchor="start" className="cdm-axis-txt">
          {formatX(minX)}
        </text>
        <text x={w - padR} y={h - 5} textAnchor="end" className="cdm-axis-txt">
          {formatX(maxX)} ({xLabel})
        </text>
        <path d={pathD} fill="none" stroke="#38bdf8" strokeWidth="2" />
        {coords.map((c) => (
          <circle key={c.x} cx={c.cx} cy={c.cy} r="2.6" fill="#38bdf8">
            <title>{`${formatX(c.x)}: Pc = ${formatPc(c.pc)}`}</title>
          </circle>
        ))}
      </svg>
    </div>
  );
}

export function CdmInspectorModal({ onOpenRicBPlane, onClose }: CdmInspectorModalProps) {
  const [rawText, setRawText] = useState("");
  const [cdm, setCdm] = useState<ParsedCdm | null>(null);
  const [hbrM, setHbrM] = useState<number>(20);
  const [covScale, setCovScale] = useState<number>(1.0);
  const [error, setError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleParseText = (text: string) => {
    setRawText(text);
    setError(null);
    try {
      setCdm(parseCdm(text));
    } catch (err) {
      setCdm(null);
      setError(err instanceof Error ? err.message : "Failed to parse CCSDS CDM.");
    }
  };

  const handleFile = (file: File | undefined) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => handleParseText(String(reader.result ?? ""));
    reader.readAsText(file);
  };

  const currentPc = useMemo(
    () => (cdm ? computeCdmPc(cdm, hbrM, covScale) : 0),
    [cdm, hbrM, covScale],
  );
  const hbrCurve = useMemo(
    () => (cdm ? buildHbrSensitivity(cdm, covScale) : []),
    [cdm, covScale],
  );
  const scaleCurve = useMemo(
    () => (cdm ? buildCovScaleSensitivity(cdm, hbrM) : []),
    [cdm, hbrM],
  );

  const handleExportBriefing = () => {
    if (!cdm) return;
    const briefing = {
      schema: "orbitguard-cdm-briefing-v1",
      generated_utc: new Date().toISOString(),
      note: "100% client-side CCSDS 508.0-B-1 CDM inspection (Foster/Alfano 2D B-plane Pc).",
      cdm,
      parameters: { hbr_m: hbrM, covariance_scale: covScale },
      collision_probability: currentPc,
      sensitivity_hbr: hbrCurve,
      sensitivity_cov_scale: scaleCurve,
    };
    downloadTextFile(
      `orbitguard-cdm-${cdm.object1.designator}-${cdm.object2.designator}.json`,
      JSON.stringify(briefing, null, 2) + "\n",
      "application/json;charset=utf-8",
    );
  };

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="CCSDS CDM drag-and-drop inspector"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-card modal-wide">
        <div className="modal-head">
          <div>
            <h2>CCSDS CDM Inspector (508.0-B-1)</h2>
            <p className="field-sub">
              100% local in your browser &middot; zero upload &middot; supports KVN and XML CDMs
              with 6&times;6 RTN covariance.
            </p>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label="Close CDM inspector"
          >
            <IconClose />
          </button>
        </div>

        <div className="modal-body">
          <div
            className={isDragging ? "cdm-dropzone dragging" : "cdm-dropzone"}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              handleFile(e.dataTransfer.files?.[0]);
            }}
          >
            <div className="cdm-drop-actions">
              <label className="btn-ghost file-upload-btn">
                <span>Choose CDM file (.cdm / .kvn / .xml)</span>
                <input
                  type="file"
                  accept=".cdm,.kvn,.xml,.txt"
                  style={{ display: "none" }}
                  onChange={(e) => handleFile(e.target.files?.[0])}
                />
              </label>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => handleParseText(SAMPLE_CCSDS_CDM_KVN)}
              >
                Load sample CDM (ISS vs. Cosmos 1408 Deb)
              </button>
            </div>
            <textarea
              className="tle-textarea mono"
              rows={4}
              placeholder="Or drop / paste a CCSDS 508.0-B-1 KVN or XML Conjunction Data Message here…"
              value={rawText}
              onChange={(e) => setRawText(e.target.value)}
            />
            <div className="modal-toolbar" style={{ marginBottom: 0 }}>
              <button
                type="button"
                className="btn-primary"
                onClick={() => handleParseText(rawText)}
                disabled={!rawText.trim()}
              >
                Parse CDM
              </button>
            </div>
          </div>

          {error ? <div className="modal-error">{error}</div> : null}

          {cdm ? (
            <div className="cdm-results">
              <div className="cdm-summary-grid">
                <div className="cdm-stat">
                  <span className="field-label">Conjunction pair</span>
                  <strong>
                    {cdm.object1.name} / {cdm.object2.name}
                  </strong>
                  <span className="field-sub mono">
                    #{cdm.object1.designator} vs #{cdm.object2.designator}
                  </span>
                </div>
                <div className="cdm-stat">
                  <span className="field-label">Miss distance &amp; speed</span>
                  <strong className="mono">{cdm.missDistanceM.toFixed(1)} m</strong>
                  <span className="field-sub mono">
                    {(cdm.relativeSpeedMs / 1000).toFixed(2)} km/s &middot; TCA{" "}
                    {cdm.tca.replace("T", " ").slice(0, 19)} UTC
                  </span>
                </div>
                <div className="cdm-stat">
                  <span className="field-label">2D B-plane Pc (HBR {hbrM} m)</span>
                  <strong className="mono" style={{ color: currentPc >= 1e-4 ? "#fb7185" : "#34d399" }}>
                    {formatPc(currentPc)}
                  </strong>
                  <span className="field-sub mono">
                    1&sigma; RTN: {cdm.combinedSigmaRtnM.map((v) => `${v.toFixed(0)}m`).join(" / ")}
                  </span>
                </div>
              </div>

              <div className="cdm-sliders">
                <label className="modal-field" style={{ marginBottom: 0 }}>
                  <span className="field-label">Hard-body radius: {hbrM} m</span>
                  <input
                    type="range"
                    min={2}
                    max={50}
                    step={1}
                    value={hbrM}
                    className="density-slider"
                    onChange={(e) => setHbrM(Number(e.target.value))}
                  />
                </label>
                <label className="modal-field" style={{ marginBottom: 0 }}>
                  <span className="field-label">Covariance scale: {covScale.toFixed(2)}&times;</span>
                  <input
                    type="range"
                    min={0.25}
                    max={4.0}
                    step={0.05}
                    value={covScale}
                    className="density-slider"
                    onChange={(e) => setCovScale(Number(e.target.value))}
                  />
                </label>
              </div>

              <div className="cdm-charts-grid">
                <SensitivitySparkChart
                  title="Pc vs. Hard-Body Radius"
                  xLabel="m"
                  points={hbrCurve}
                  formatX={(x) => `${x}`}
                />
                <SensitivitySparkChart
                  title="Pc vs. Covariance Scale (Dilution)"
                  xLabel="×"
                  points={scaleCurve}
                  formatX={(x) => `${x.toFixed(2)}`}
                />
              </div>

              <div className="modal-toolbar" style={{ marginBottom: 0 }}>
                <button
                  type="button"
                  className="btn-primary"
                  onClick={() => onOpenRicBPlane(cdm)}
                >
                  Open in 3D RIC B-Plane
                </button>
                <button
                  type="button"
                  className="btn-ghost has-icon-left"
                  onClick={handleExportBriefing}
                >
                  <IconDownload />
                  <span>Export JSON Briefing</span>
                </button>
              </div>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
