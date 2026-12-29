import { useMemo, useState } from "react";
import {
  buildCovScaleSensitivity,
  buildHbrSensitivity,
  computeCdmPc,
  groupCdmSequences,
  parseCdm,
  SAMPLE_CCSDS_CDM_KVN,
  type CdmEventSequence,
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

function formatTrendLabel(trend: CdmEventSequence["trend"]): string {
  switch (trend) {
    case "CONVERGING_THREAT":
      return "Converging threat";
    case "DILUTING_FALSE_ALARM":
      return "Diluting false alarm";
    case "STABLE":
      return "Stable";
    case "INSUFFICIENT_DATA":
      return "Single CDM";
  }
}

function mergeCdms(existing: ParsedCdm[], incoming: ParsedCdm[]): ParsedCdm[] {
  const byKey = new Map<string, ParsedCdm>();
  for (const item of existing) {
    byKey.set(`${item.messageId}::${item.creationDate}`, item);
  }
  for (const item of incoming) {
    byKey.set(`${item.messageId}::${item.creationDate}`, item);
  }
  return Array.from(byKey.values());
}

function buildSampleSequence(): ParsedCdm[] {
  const base = parseCdm(SAMPLE_CCSDS_CDM_KVN);
  const steps = [
    { id: "001", created: "2026-12-23T06:00:00.000Z", missScale: 1.85, covScale: 4.5, tcaSec: 44.1 },
    { id: "002", created: "2026-12-23T18:00:00.000Z", missScale: 1.45, covScale: 2.5, tcaSec: 43.2 },
    { id: "003", created: "2026-12-24T06:00:00.000Z", missScale: 1.12, covScale: 1.4, tcaSec: 42.6 },
    { id: "004", created: "2026-12-24T12:00:00.000Z", missScale: 0.52, covScale: 0.55, tcaSec: 42.3 },
  ];
  return steps.map((s) => {
    const relPos: [number, number, number] = [
      base.relPosRtnM[0] * s.missScale,
      base.relPosRtnM[1] * s.missScale,
      base.relPosRtnM[2] * s.missScale,
    ];
    const scaleCov = (c: [number, number, number, number, number, number]): [number, number, number, number, number, number] => [
      c[0] * s.covScale,
      c[1] * s.covScale,
      c[2] * s.covScale,
      c[3] * s.covScale,
      c[4] * s.covScale,
      c[5] * s.covScale,
    ];
    const obj1Cov = scaleCov(base.object1.covPosM2);
    const obj2Cov = scaleCov(base.object2.covPosM2);
    return {
      ...base,
      messageId: `OG-CDM-SEQ-${s.id}`,
      creationDate: s.created,
      tca: `2026-12-25T04:18:${s.tcaSec.toFixed(3)}Z`,
      missDistanceM: Math.hypot(relPos[0], relPos[1], relPos[2]),
      relPosRtnM: relPos,
      object1: { ...base.object1, covPosM2: obj1Cov },
      object2: { ...base.object2, covPosM2: obj2Cov },
      combinedSigmaRtnM: [
        Math.sqrt(Math.max(1, obj1Cov[0] + obj2Cov[0])),
        Math.sqrt(Math.max(1, obj1Cov[2] + obj2Cov[2])),
        Math.sqrt(Math.max(1, obj1Cov[5] + obj2Cov[5])),
      ],
    };
  });
}

function SensitivitySparkChart({
  title,
  xLabel,
  points,
  formatX,
  formatY,
  stroke = "#38bdf8",
  logY = false,
}: {
  title: string;
  xLabel: string;
  points: PcSensitivityPoint[];
  formatX: (x: number) => string;
  formatY?: (y: number) => string;
  stroke?: string;
  logY?: boolean;
}) {
  const w = 280;
  const h = 110;
  const padL = 48;
  const padR = 12;
  const padT = 12;
  const padB = 22;
  const innerW = w - padL - padR;
  const innerH = h - padT - padB;

  const maxY = Math.max(1e-7, ...points.map((p) => p.pc));
  const minX = points[0]?.x ?? 0;
  const maxX = points[points.length - 1]?.x ?? 1;
  const spanX = Math.max(1e-6, maxX - minX);
  const fmtY = formatY ?? ((v: number) => v.toExponential(0));

  let minLog = -12;
  let maxLog = 0;
  if (logY && points.length > 0) {
    const logVals = points.map((p) => Math.log10(Math.min(1, Math.max(1e-12, p.pc))));
    minLog = Math.max(-12, Math.floor(Math.min(...logVals)));
    maxLog = Math.min(0, Math.ceil(Math.max(...logVals)));
    if (maxLog - minLog < 1) {
      minLog = Math.max(-12, maxLog - 1);
      if (maxLog - minLog < 1) {
        maxLog = Math.min(0, minLog + 1);
      }
    }
  }
  const spanLog = Math.max(1e-6, maxLog - minLog);

  const coords = points.map((p) => {
    const cx = padL + ((p.x - minX) / spanX) * innerW;
    const normY = logY
      ? (Math.log10(Math.min(1, Math.max(1e-12, p.pc))) - minLog) / spanLog
      : p.pc / maxY;
    const cy = padT + innerH - Math.max(0, Math.min(1, normY)) * innerH;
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
          {logY ? `1e${maxLog}` : fmtY(maxY)}
        </text>
        <text x={padL - 5} y={padT + innerH} textAnchor="end" className="cdm-axis-txt">
          {logY ? `1e${minLog}` : "0"}
        </text>
        <text x={padL} y={h - 5} textAnchor="start" className="cdm-axis-txt">
          {formatX(minX)}
        </text>
        <text x={w - padR} y={h - 5} textAnchor="end" className="cdm-axis-txt">
          {formatX(maxX)} ({xLabel})
        </text>
        <path d={pathD} fill="none" stroke={stroke} strokeWidth="2" />
        {coords.map((c, idx) => (
          <circle key={`${c.x}-${idx}`} cx={c.cx} cy={c.cy} r="2.8" fill={stroke}>
            <title>{`${formatX(c.x)}: ${fmtY(c.pc)}`}</title>
          </circle>
        ))}
      </svg>
    </div>
  );
}

export function CdmInspectorModal({ onOpenRicBPlane, onClose }: CdmInspectorModalProps) {
  const [rawText, setRawText] = useState("");
  const [loadedCdms, setLoadedCdms] = useState<ParsedCdm[]>([]);
  const [selectedEventId, setSelectedEventId] = useState<string | null>(null);
  const [hbrM, setHbrM] = useState<number>(20);
  const [covScale, setCovScale] = useState<number>(1.0);
  const [error, setError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleParseText = (text: string) => {
    setRawText(text);
    setError(null);
    try {
      const parsed = parseCdm(text);
      setLoadedCdms([parsed]);
      setSelectedEventId(null);
    } catch (err) {
      setLoadedCdms([]);
      setError(err instanceof Error ? err.message : "Failed to parse CCSDS CDM.");
    }
  };

  const handleFiles = async (files: FileList | File[] | null | undefined) => {
    const fileArray = files ? Array.from(files) : [];
    if (fileArray.length === 0) return;
    setError(null);
    const parsed: ParsedCdm[] = [];
    const errors: string[] = [];
    for (const file of fileArray) {
      try {
        const text = await file.text();
        parsed.push(parseCdm(text));
      } catch (err) {
        errors.push(`${file.name}: ${err instanceof Error ? err.message : "parse error"}`);
      }
    }
    if (parsed.length > 0) {
      setLoadedCdms((prev) => mergeCdms(prev, parsed));
    }
    if (errors.length > 0) {
      setError(errors.join(" | "));
    }
  };

  const sequences: CdmEventSequence[] = useMemo(
    () => groupCdmSequences(loadedCdms, hbrM, covScale),
    [loadedCdms, hbrM, covScale],
  );

  const activeSequence = useMemo(
    () => sequences.find((s) => s.eventId === selectedEventId) ?? sequences[0] ?? null,
    [sequences, selectedEventId],
  );

  const cdm = activeSequence ? activeSequence.points[activeSequence.points.length - 1].cdm : null;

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
    if (!cdm || !activeSequence) return;
    const briefing = {
      schema: "orbitguard-cdm-briefing-v1",
      generated_utc: new Date().toISOString(),
      note: "100% client-side CCSDS 508.0-B-1 CDM inspection (Foster/Alfano 2D B-plane Pc).",
      conjunction_event_id: activeSequence.eventId,
      risk_tier: activeSequence.currentTier,
      trend: activeSequence.trend,
      trend_summary: activeSequence.trendSummary,
      cdm,
      sequence_count: activeSequence.points.length,
      parameters: { hbr_m: hbrM, covariance_scale: covScale },
      collision_probability: currentPc,
      sensitivity_hbr: hbrCurve,
      sensitivity_cov_scale: scaleCurve,
    };
    downloadTextFile(
      `orbitguard-${activeSequence.eventId.toLowerCase()}.json`,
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
              Runs locally in your browser &middot; no files uploaded &middot; supports single or
              multi-CDM sequence KVN/XML files.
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
              void handleFiles(e.dataTransfer.files);
            }}
          >
            <div className="cdm-drop-actions">
              <label className="btn-ghost file-upload-btn">
                <span>Choose CDM file(s) (.cdm / .kvn / .xml)</span>
                <input
                  type="file"
                  multiple
                  accept=".cdm,.kvn,.xml,.txt"
                  style={{ display: "none" }}
                  onChange={(e) => {
                    const selected = Array.from(e.target.files ?? []);
                    e.target.value = "";
                    void handleFiles(selected);
                  }}
                />
              </label>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => handleParseText(SAMPLE_CCSDS_CDM_KVN)}
              >
                Load sample CDM
              </button>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => {
                  setError(null);
                  setLoadedCdms(buildSampleSequence());
                  setSelectedEventId(null);
                }}
              >
                Load 4-CDM sequence
              </button>
              {loadedCdms.length > 0 || rawText.trim() ? (
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => {
                    setLoadedCdms([]);
                    setSelectedEventId(null);
                    setRawText("");
                    setError(null);
                  }}
                >
                  Clear
                </button>
              ) : null}
            </div>
            <textarea
              className="tle-textarea mono"
              rows={4}
              placeholder="Or drop multiple CDM files / paste a CCSDS 508.0-B-1 KVN or XML Conjunction Data Message here…"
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

          {sequences.length > 1 ? (
            <div className="modal-toolbar" style={{ flexWrap: "wrap", gap: 6 }}>
              {sequences.map((seq) => (
                <button
                  key={seq.eventId}
                  type="button"
                  className={
                    activeSequence?.eventId === seq.eventId ? "btn-primary" : "btn-ghost"
                  }
                  onClick={() => setSelectedEventId(seq.eventId)}
                >
                  {seq.eventId} ({seq.points.length})
                </button>
              ))}
            </div>
          ) : null}

          {cdm && activeSequence ? (
            <div className="cdm-results">
              <div className="cdm-summary-grid">
                <div className="cdm-stat">
                  <span className="field-label">Event ID &amp; pair</span>
                  <strong className="mono">{activeSequence.eventId}</strong>
                  <span className="field-sub mono">
                    {cdm.object1.name} (#{cdm.object1.designator}) vs {cdm.object2.name} (#
                    {cdm.object2.designator})
                  </span>
                </div>
                <div className="cdm-stat">
                  <span className="field-label">Latest miss &amp; speed</span>
                  <strong className="mono">{cdm.missDistanceM.toFixed(1)} m</strong>
                  <span className="field-sub mono">
                    {(cdm.relativeSpeedMs / 1000).toFixed(2)} km/s &middot; TCA{" "}
                    {cdm.tca.replace("T", " ").slice(0, 19)} UTC
                  </span>
                </div>
                <div className="cdm-stat">
                  <span className="field-label">
                    2D B-plane Pc (HBR {hbrM} m) &middot; {activeSequence.currentTier}
                  </span>
                  <strong
                    className="mono"
                    style={{
                      color:
                        activeSequence.currentTier === "RED"
                          ? "#fb7185"
                          : activeSequence.currentTier === "AMBER"
                            ? "#fbbf24"
                            : "#34d399",
                    }}
                  >
                    {formatPc(currentPc)}
                  </strong>
                  <span className="field-sub mono">
                    1&sigma; RTN: {cdm.combinedSigmaRtnM.map((v) => `${v.toFixed(0)}m`).join(" / ")}
                    {cdm.cdmPc != null ? ` · CDM Pc ${formatPc(cdm.cdmPc)}` : ""}
                  </span>
                </div>
              </div>

              {activeSequence.points.length >= 2 ? (
                <div className="cdm-results" style={{ gap: 8 }}>
                  <div className="field-sub mono">
                    <strong>{formatTrendLabel(activeSequence.trend)}</strong> ({activeSequence.points.length}{" "}
                    CDMs) &mdash; {activeSequence.trendSummary}
                  </div>
                  <div className="cdm-charts-grid">
                    <SensitivitySparkChart
                      title="Pc Evolution"
                      xLabel="CDM #"
                      points={activeSequence.points.map((p, idx) => ({ x: idx + 1, pc: p.pc }))}
                      formatX={(x) => `#${x}`}
                      formatY={(y) => formatPc(y)}
                      stroke="#fb7185"
                      logY
                    />
                    <SensitivitySparkChart
                      title="Miss Distance Trend (m)"
                      xLabel="CDM #"
                      points={activeSequence.points.map((p, idx) => ({
                        x: idx + 1,
                        pc: p.missDistanceM,
                      }))}
                      formatX={(x) => `#${x}`}
                      formatY={(y) => `${y.toFixed(0)}m`}
                      stroke="#38bdf8"
                    />
                    <SensitivitySparkChart
                      title="Combined RTN 1σ Shrinkage (m)"
                      xLabel="CDM #"
                      points={activeSequence.points.map((p, idx) => ({
                        x: idx + 1,
                        pc: p.sigmaNormM,
                      }))}
                      formatX={(x) => `#${x}`}
                      formatY={(y) => `${y.toFixed(0)}m`}
                      stroke="#a78bfa"
                    />
                  </div>
                </div>
              ) : null}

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
