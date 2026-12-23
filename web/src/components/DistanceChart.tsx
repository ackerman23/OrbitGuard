import { useRef } from "react";
import type { DistancePoint } from "../types";

interface DistanceChartProps {
  points: DistancePoint[];
  thresholdKm: number;
  currentDtSeconds: number;
  onScrubDt: (dtSeconds: number) => void;
}

export function DistanceChart({
  points,
  thresholdKm,
  currentDtSeconds,
  onScrubDt,
}: DistanceChartProps) {
  const isDraggingRef = useRef(false);

  if (points.length < 2) return null;

  const width = 308;
  const height = 116;
  const padL = 34;
  const padR = 10;
  const padT = 10;
  const padB = 22;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const minDt = points[0].dtSeconds;
  const maxDt = points[points.length - 1].dtSeconds;
  const maxDist = Math.max(thresholdKm * 2, ...points.map((p) => p.distanceKm));

  const xOf = (dt: number) => padL + ((dt - minDt) / (maxDt - minDt)) * plotW;
  const yOf = (d: number) => padT + (1 - Math.min(d, maxDist) / maxDist) * plotH;

  const pathD = points
    .map(
      (p, idx) =>
        `${idx === 0 ? "M" : "L"}${xOf(p.dtSeconds).toFixed(1)},${yOf(p.distanceKm).toFixed(1)}`,
    )
    .join(" ");

  const areaD = `${pathD} L${xOf(maxDt).toFixed(1)},${(height - padB).toFixed(1)} L${xOf(minDt).toFixed(1)},${(height - padB).toFixed(1)} Z`;

  const threshY = yOf(thresholdKm);
  const tcaX = xOf(0);
  const clampedDt = Math.max(minDt, Math.min(maxDt, currentDtSeconds));
  const curX = xOf(clampedDt);

  let nearestPt = points[0];
  let bestDiff = Math.abs(points[0].dtSeconds - clampedDt);
  for (const p of points) {
    const diff = Math.abs(p.dtSeconds - clampedDt);
    if (diff < bestDiff) {
      bestDiff = diff;
      nearestPt = p;
    }
  }
  const curY = yOf(nearestPt.distanceKm);

  const scrubFromClientX = (svgEl: SVGSVGElement, clientX: number) => {
    const rect = svgEl.getBoundingClientRect();
    const relX = ((clientX - rect.left) / rect.width) * width;
    const clampedX = Math.max(padL, Math.min(width - padR, relX));
    const dt = minDt + ((clampedX - padL) / plotW) * (maxDt - minDt);
    onScrubDt(dt);
  };

  const handlePointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    isDraggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    scrubFromClientX(e.currentTarget, e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!isDraggingRef.current) return;
    scrubFromClientX(e.currentTarget, e.clientX);
  };

  const handlePointerUp = (e: React.PointerEvent<SVGSVGElement>) => {
    isDraggingRef.current = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<SVGSVGElement>) => {
    const step = e.shiftKey ? 10 : 1;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      onScrubDt(Math.max(minDt, clampedDt - step));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      onScrubDt(Math.min(maxDt, clampedDt + step));
    } else if (e.key === "Home") {
      e.preventDefault();
      onScrubDt(minDt);
    } else if (e.key === "End") {
      e.preventDefault();
      onScrubDt(maxDt);
    } else if (e.key === "0") {
      e.preventDefault();
      onScrubDt(0);
    }
  };

  return (
    <div className="chart-wrap">
      <div className="chart-header">
        <span className="section-title" style={{ marginBottom: 0 }}>
          Separation curve
        </span>
        <span className="chart-hint">Drag or use arrows to scrub</span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="distance-svg"
        tabIndex={0}
        role="slider"
        aria-label="Scrub separation time around TCA"
        aria-valuemin={minDt}
        aria-valuemax={maxDt}
        aria-valuenow={Math.round(clampedDt)}
        aria-valuetext={`${Math.round(clampedDt)} seconds from TCA, ${nearestPt.distanceKm.toFixed(2)} km separation`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onKeyDown={handleKeyDown}
      >
        <defs>
          <linearGradient id="og-dist-fill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.18" />
            <stop offset="100%" stopColor="#38bdf8" stopOpacity="0.01" />
          </linearGradient>
        </defs>

        <line
          x1={padL}
          x2={width - padR}
          y1={height - padB}
          y2={height - padB}
          stroke="#253041"
          strokeWidth="1"
        />

        <line
          x1={padL}
          x2={width - padR}
          y1={threshY}
          y2={threshY}
          stroke="#f59e0b"
          strokeWidth="1"
          strokeDasharray="3 3"
          opacity="0.7"
        />

        <line
          x1={tcaX}
          x2={tcaX}
          y1={padT}
          y2={height - padB}
          stroke="#fb7185"
          strokeWidth="1"
          strokeDasharray="2 2"
          opacity="0.65"
        />

        <path d={areaD} fill="url(#og-dist-fill)" />
        <path d={pathD} fill="none" stroke="#38bdf8" strokeWidth="1.6" />

        <line
          x1={curX}
          x2={curX}
          y1={padT}
          y2={height - padB}
          stroke="#eef2f6"
          strokeWidth="1"
          opacity="0.6"
        />
        <circle cx={curX} cy={curY} r="3" fill="#eef2f6" />

        <text x={padL - 5} y={padT + 7} textAnchor="end" className="svg-label">
          {Math.round(maxDist)}
        </text>
        <text x={padL - 5} y={height - padB} textAnchor="end" className="svg-label">
          0 km
        </text>
        <text x={padL} y={height - 6} textAnchor="start" className="svg-label">
          {minDt}s
        </text>
        <text x={tcaX} y={height - 6} textAnchor="middle" className="svg-label">
          TCA
        </text>
        <text x={width - padR} y={height - 6} textAnchor="end" className="svg-label">
          +{maxDt}s
        </text>
      </svg>
    </div>
  );
}
