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
  if (points.length < 2) return null;

  const width = 300;
  const height = 112;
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
    .map((p, idx) => `${idx === 0 ? "M" : "L"}${xOf(p.dtSeconds).toFixed(1)},${yOf(p.distanceKm).toFixed(1)}`)
    .join(" ");

  const threshY = yOf(thresholdKm);
  const tcaX = xOf(0);
  const clampedDt = Math.max(minDt, Math.min(maxDt, currentDtSeconds));
  const curX = xOf(clampedDt);

  const handleClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const clampedX = Math.max(padL, Math.min(width - padR, relX));
    const dt = minDt + ((clampedX - padL) / plotW) * (maxDt - minDt);
    onScrubDt(dt);
  };

  return (
    <div className="chart-wrap">
      <div className="chart-header">
        <span>Separation d(t)</span>
        <span className="chart-hint">Click chart to scrub time</span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="distance-svg"
        onClick={handleClick}
        role="img"
        aria-label="Miss distance versus time around TCA"
      >
        {/* Threshold reference */}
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
        {/* TCA vertical guide */}
        <line
          x1={tcaX}
          x2={tcaX}
          y1={padT}
          y2={height - padB}
          stroke="#ef4444"
          strokeWidth="1"
          strokeDasharray="2 2"
          opacity="0.65"
        />
        {/* Distance curve */}
        <path d={pathD} fill="none" stroke="#4cc9f0" strokeWidth="1.8" />
        {/* Current simulation clock cursor */}
        <line
          x1={curX}
          x2={curX}
          y1={padT}
          y2={height - padB}
          stroke="#ffffff"
          strokeWidth="1.2"
          opacity="0.85"
        />
        {/* Axes labels */}
        <text x={padL - 4} y={padT + 8} textAnchor="end" className="svg-label">
          {Math.round(maxDist)}
        </text>
        <text x={padL - 4} y={height - padB} textAnchor="end" className="svg-label">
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
