import { computeAlfanoPcMaxUnbounded } from "./bplanePc";

export type BurnAxis = "prograde" | "retrograde" | "radial" | "crosstrack";

export interface ManeuverTradePoint {
  dvMs: number;
  missKm: number;
  ricKm: [number, number, number];
  pcMaxAfter: number;
}

/**
 * Clohessy-Wiltshire (Hill) velocity-to-position shift (km) of Object 1 at TCA
 * for an impulsive burn `dvMs` applied `leadOrbits` revolutions before TCA.
 */
export function computeCwShiftRicKm(
  axis: BurnAxis,
  dvMs: number,
  leadOrbits: number,
  meanMotionRevPerDay: number,
): [number, number, number] {
  const nRevDay = Math.max(0.2, meanMotionRevPerDay || 15.0);
  const nRadS = (nRevDay * 2 * Math.PI) / 86_400;
  const theta = 2 * Math.PI * leadOrbits;
  const sinT = Math.sin(theta);
  const cosT = Math.cos(theta);
  const invN = 1 / nRadS;

  const dvKms = dvMs / 1000;
  const dvr = axis === "radial" ? dvKms : 0;
  const dvi = axis === "prograde" ? dvKms : axis === "retrograde" ? -dvKms : 0;
  const dvc = axis === "crosstrack" ? dvKms : 0;

  return [
    (sinT * dvr + 2 * (1 - cosT) * dvi) * invN,
    (2 * (cosT - 1) * dvr + (4 * sinT - 3 * theta) * dvi) * invN,
    sinT * dvc * invN,
  ];
}

export function evaluateBurnOutcome(
  baseRicKm: [number, number, number],
  axis: BurnAxis,
  dvMs: number,
  leadOrbits: number,
  meanMotionRevPerDay: number,
  hbrKm = 0.02,
): ManeuverTradePoint {
  const shift = computeCwShiftRicKm(axis, dvMs, leadOrbits, meanMotionRevPerDay);
  const ricKm: [number, number, number] = [
    baseRicKm[0] - shift[0],
    baseRicKm[1] - shift[1],
    baseRicKm[2] - shift[2],
  ];
  const missKm = Math.hypot(ricKm[0], ricKm[1], ricKm[2]);
  return {
    dvMs,
    missKm,
    ricKm,
    pcMaxAfter: computeAlfanoPcMaxUnbounded(missKm, hbrKm),
  };
}

export function buildManeuverTradeCurve(
  baseRicKm: [number, number, number],
  axis: BurnAxis,
  leadOrbits: number,
  meanMotionRevPerDay: number,
  hbrKm = 0.02,
): ManeuverTradePoint[] {
  const steps = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
  return steps.map((dv) =>
    evaluateBurnOutcome(baseRicKm, axis, dv, leadOrbits, meanMotionRevPerDay, hbrKm),
  );
}
