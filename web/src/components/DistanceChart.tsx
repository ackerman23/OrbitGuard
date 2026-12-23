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

  // Nearest point for cursor dot on curve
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
        <span className="section-title" style={{ marginBottom: 0 }}>
          Separation curve
        </span>
        <span className="chart-hint">Click to scrub</span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="distance-svg"
        onClick={handleClick}
        role="img"
        aria-label="Miss distance versus time around TCA"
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
          stroke="#1f2733"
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
          opacity="0.65"
        />

        <line
          x1={tcaX}
          x2={tcaX}
          y1={padT}
          y2={height - padB}
          stroke="#fb7185"
          strokeWidth="1"
          strokeDasharray="2 2"
          opacity="0.6"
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
          opacity="0.55"
        />
        <circle cx={curX} cy={curY} r="2.8" fill="#eef2f6" />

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
