import type * as satellite from "satellite.js";
import * as satjs from "satellite.js";
import type { ConjunctionCandidate, DistancePoint } from "../types";

export interface FreshnessInfo {
  label: string;
  tone: "ok" | "info" | "warn" | "danger";
  driftNote: string;
}

export function formatMissContext(missKm: number): string {
  const meters = missKm * 1000;
  if (meters < 120) {
    return `~${Math.round(meters)} m — about one football field`;
  }
  if (meters < 500) {
    const fields = Math.max(1, Math.round(meters / 100));
    return `~${Math.round(meters)} m — ~${fields} football fields apart`;
  }
  if (missKm < 2.0) {
    const towers = Math.round(meters / 330);
    return `~${towers} Eiffel Towers stacked end-to-end`;
  }
  return `~${Math.round(missKm / 0.1)} football fields across`;
}

export function formatSpeedContext(vRelKms: number): { kmh: string; spherePassSec: string } {
  const kmh = Math.round(vRelKms * 3600).toLocaleString("en-US");
  const spherePass = vRelKms > 0.01 ? (10 / vRelKms).toFixed(2) : "—";
  return {
    kmh: `${kmh} km/h`,
    spherePassSec: `${spherePass} s across a 5 km sphere`,
  };
}

export function getFreshnessInfo(ageDays: number): FreshnessInfo {
  const absAge = Math.abs(ageDays);
  const estLow = Math.max(0.3, absAge * 1.0).toFixed(1);
  const estHigh = Math.max(1.0, absAge * 3.0).toFixed(1);

  if (absAge < 0.5) {
    return {
      label: "Fresh GP (<12 h)",
      tone: "ok",
      driftNote: `Est. SGP4 drift ~0.5–1.5 km in-track`,
    };
  }
  if (absAge < 3.0) {
    return {
      label: "Moderate GP",
      tone: "info",
      driftNote: `Est. SGP4 drift ~${estLow}–${estHigh} km in-track`,
    };
  }
  if (absAge <= 7.0) {
    return {
      label: "Aging GP",
      tone: "warn",
      driftNote: `Est. SGP4 drift ~${estLow}–${estHigh} km in-track`,
    };
  }
  return {
    label: "Stale GP (>7 d)",
    tone: "danger",
    driftNote: `High SGP4 drift (>10 km possible)`,
  };
}

export function sampleDistanceCurve(
  candidate: ConjunctionCandidate,
  satA: satellite.SatRec | null,
  satB: satellite.SatRec | null,
  halfWindowS = 90,
  steps = 91,
): DistancePoint[] {
  const tcaMs = new Date(candidate.TCA).getTime();
  const points: DistancePoint[] = [];

  for (let i = 0; i < steps; i++) {
    const frac = i / (steps - 1);
    const dt = -halfWindowS + frac * (2 * halfWindowS);

    if (satA && satB) {
      const t = new Date(tcaMs + dt * 1000);
      const pvA = satjs.propagate(satA, t);
      const pvB = satjs.propagate(satB, t);
      if (
        pvA &&
        pvB &&
        typeof pvA.position !== "boolean" &&
        typeof pvB.position !== "boolean"
      ) {
        const dx = pvB.position.x - pvA.position.x;
        const dy = pvB.position.y - pvA.position.y;
        const dz = pvB.position.z - pvA.position.z;
        const dist = Math.hypot(dx, dy, dz);
        if (Number.isFinite(dist)) {
          points.push({ dtSeconds: dt, distanceKm: dist });
          continue;
        }
      }
    }

    // Smooth hyperbolic fallback from verified TCA state
    const linearDist = Math.hypot(candidate.MISS_DISTANCE_KM, candidate.RELATIVE_SPEED_KMS * dt);
    points.push({ dtSeconds: dt, distanceKm: linearDist });
  }
  return points;
}
