import * as satellite from "satellite.js";
import type { CatalogObject, GroundStation, PassPrediction } from "../types";
import { EARTH_RADIUS_KM, initSatrec } from "../lib/orbitMath";

const C_KMS = 299_792.458;
const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;

export type AnalysisWorkerRequest = {
  type: "predict_passes";
  jobId: number;
  objects: CatalogObject[];
  station: GroundStation;
  startMs: number;
  durationHours: number;
  minElevationDeg: number;
  onlyVisible?: boolean;
  maxPasses?: number;
};

export type AnalysisWorkerResponse =
  | { type: "passes_progress"; jobId: number; done: number; total: number }
  | { type: "passes_result"; jobId: number; passes: PassPrediction[]; elapsedMs: number }
  | { type: "passes_error"; jobId: number; error: string };

/**
 * Low-precision Meeus Solar ECI unit vector (accurate to < 0.01 deg for shadow & twilight checks).
 */
function sunEciUnit(dateMs: number): [number, number, number] {
  const jd = dateMs / 86_400_000 + 2440587.5;
  const n = jd - 2451545.0;
  const L = (280.46 + 0.9856474 * n) * DEG2RAD;
  const g = (357.528 + 0.9856003 * n) * DEG2RAD;
  const lambda = L + (1.915 * Math.sin(g) + 0.02 * Math.sin(2 * g)) * DEG2RAD;
  const eps = (23.439 - 0.0000004 * n) * DEG2RAD;
  return [Math.cos(lambda), Math.cos(eps) * Math.sin(lambda), Math.sin(eps) * Math.sin(lambda)];
}

/**
 * Evaluate satellite ECI position and topocentric look angles at `tMs`.
 */
function evalLookAngles(
  satrec: satellite.SatRec,
  observerGd: satellite.GeodeticLocation,
  tMs: number,
): {
  azimuthDeg: number;
  elevationRad: number;
  elevationDeg: number;
  rangeKm: number;
  posEci: [number, number, number];
  gmst: number;
} | null {
  const date = new Date(tMs);
  const pv = satellite.propagate(satrec, date);
  if (!pv || typeof pv.position === "boolean") return null;
  const p = pv.position;
  if (!Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.z)) return null;
  const gmst = satellite.gstime(date);
  const posEcf = satellite.eciToEcf(p, gmst);
  const look = satellite.ecfToLookAngles(observerGd, posEcf);
  if (!Number.isFinite(look.elevation) || !Number.isFinite(look.rangeSat)) return null;
  return {
    azimuthDeg: ((look.azimuth * RAD2DEG) % 360 + 360) % 360,
    elevationRad: look.elevation,
    elevationDeg: look.elevation * RAD2DEG,
    rangeKm: look.rangeSat,
    posEci: [p.x, p.y, p.z],
    gmst,
  };
}

/**
 * Refine horizon/mask crossing where elevation(t) = targetElRad via 10-step bisection.
 */
function bisectCrossing(
  satrec: satellite.SatRec,
  observerGd: satellite.GeodeticLocation,
  tLowMs: number,
  tHighMs: number,
  targetElRad: number,
  rising: boolean,
): number {
  let lo = tLowMs;
  let hi = tHighMs;
  for (let i = 0; i < 10; i++) {
    const mid = 0.5 * (lo + hi);
    const s = evalLookAngles(satrec, observerGd, mid);
    if (!s) break;
    const above = s.elevationRad >= targetElRad;
    if (rising) {
      if (above) hi = mid;
      else lo = mid;
    } else {
      if (above) lo = mid;
      else hi = mid;
    }
  }
  return 0.5 * (lo + hi);
}

/**
 * Refine maximum elevation inside [tAos, tLos] via 14-step golden-section search.
 */
function refineMaxElevation(
  satrec: satellite.SatRec,
  observerGd: satellite.GeodeticLocation,
  tAosMs: number,
  tLosMs: number,
): number {
  let lo = tAosMs;
  let hi = tLosMs;
  const phi = 0.618033988749895;
  let x1 = hi - phi * (hi - lo);
  let x2 = lo + phi * (hi - lo);
  let f1 = evalLookAngles(satrec, observerGd, x1)?.elevationRad ?? -Math.PI;
  let f2 = evalLookAngles(satrec, observerGd, x2)?.elevationRad ?? -Math.PI;

  for (let i = 0; i < 14; i++) {
    if (f1 > f2) {
      hi = x2;
      x2 = x1;
      f2 = f1;
      x1 = hi - phi * (hi - lo);
      f1 = evalLookAngles(satrec, observerGd, x1)?.elevationRad ?? -Math.PI;
    } else {
      lo = x1;
      x1 = x2;
      f1 = f2;
      x2 = lo + phi * (hi - lo);
      f2 = evalLookAngles(satrec, observerGd, x2)?.elevationRad ?? -Math.PI;
    }
  }
  return 0.5 * (lo + hi);
}

/**
 * Central finite-difference slant range rate (km/s) at `tMs`.
 */
function evalRangeRateKms(
  satrec: satellite.SatRec,
  observerGd: satellite.GeodeticLocation,
  tMs: number,
): number {
  const prev = evalLookAngles(satrec, observerGd, tMs - 1000);
  const next = evalLookAngles(satrec, observerGd, tMs + 1000);
  if (!prev || !next) return 0;
  return (next.rangeKm - prev.rangeKm) / 2.0;
}

/**
 * Evaluate observer solar elevation (deg) and cylindrical Earth-shadow illumination at `tMs`.
 */
function evalLighting(
  latRad: number,
  lonRad: number,
  gmst: number,
  posEci: [number, number, number],
  tMs: number,
): { observerSunElDeg: number; satSunlit: boolean } {
  const sun = sunEciUnit(tMs);
  const cosLat = Math.cos(latRad);
  const lst = lonRad + gmst;
  const obsUx = cosLat * Math.cos(lst);
  const obsUy = cosLat * Math.sin(lst);
  const obsUz = Math.sin(latRad);
  const sinSunEl = Math.max(-1, Math.min(1, obsUx * sun[0] + obsUy * sun[1] + obsUz * sun[2]));
  const observerSunElDeg = Math.asin(sinSunEl) * RAD2DEG;

  const dot = posEci[0] * sun[0] + posEci[1] * sun[1] + posEci[2] * sun[2];
  let satSunlit = true;
  if (dot < 0) {
    const rSq = posEci[0] * posEci[0] + posEci[1] * posEci[1] + posEci[2] * posEci[2];
    const perpSq = Math.max(0, rSq - dot * dot);
    satSunlit = perpSq > EARTH_RADIUS_KM * EARTH_RADIUS_KM;
  }
  return { observerSunElDeg, satSunlit };
}

function predictPassesForCatalog(req: AnalysisWorkerRequest): PassPrediction[] {
  const latRad = req.station.latDeg * DEG2RAD;
  const lonRad = req.station.lonDeg * DEG2RAD;
  const observerGd: satellite.GeodeticLocation = {
    longitude: lonRad,
    latitude: latRad,
    height: req.station.altM / 1000.0,
  };

  const minElRad = Math.max(0, req.minElevationDeg) * DEG2RAD;
  const endMs = req.startMs + req.durationHours * 3_600_000;
  const isLongMulti = req.objects.length > 25 && req.durationHours > 72;
  const baseStepMs = isLongMulti ? 45_000 : 30_000;
  const passes: PassPrediction[] = [];
  const total = req.objects.length;

  for (let idx = 0; idx < total; idx++) {
    const obj = req.objects[idx];
    if (idx > 0 && idx % 15 === 0) {
      self.postMessage({
        type: "passes_progress",
        jobId: req.jobId,
        done: idx,
        total,
      } satisfies AnalysisWorkerResponse);
    }

    const satrec = initSatrec(obj);
    if (!satrec) continue;

    // Skip near-geostationary satellites that stay permanently above or below the mask
    const stepMs = obj.MEAN_MOTION < 2.0 ? 300_000 : baseStepMs;
    const steps = Math.max(2, Math.ceil((endMs - req.startMs) / stepMs));

    let inPass = false;
    let passStartMs = req.startMs;

    for (let k = 0; k <= steps; k++) {
      const tMs = Math.min(endMs, req.startMs + k * stepMs);
      const look = evalLookAngles(satrec, observerGd, tMs);
      const above = look !== null && look.elevationRad >= minElRad;

      if (!inPass && above) {
        inPass = true;
        passStartMs =
          k === 0
            ? req.startMs
            : bisectCrossing(satrec, observerGd, tMs - stepMs, tMs, minElRad, true);
      } else if (inPass && (!above || k === steps)) {
        inPass = false;
        const passEndMs =
          !above && k > 0
            ? bisectCrossing(satrec, observerGd, tMs - stepMs, tMs, minElRad, false)
            : tMs;

        const durationSec = (passEndMs - passStartMs) / 1000;
        if (durationSec < 10) continue;

        const tMaxMs = refineMaxElevation(satrec, observerGd, passStartMs, passEndMs);
        const aosLook = evalLookAngles(satrec, observerGd, passStartMs);
        const maxLook = evalLookAngles(satrec, observerGd, tMaxMs);
        const losLook = evalLookAngles(satrec, observerGd, passEndMs);
        if (!aosLook || !maxLook || !losLook) continue;
        if (maxLook.elevationDeg < req.minElevationDeg - 0.05) continue;

        const lighting = evalLighting(latRad, lonRad, maxLook.gmst, maxLook.posEci, tMaxMs);
        const isVisibleNakedEye = lighting.observerSunElDeg < -6.0 && lighting.satSunlit;
        if (req.onlyVisible && !isVisibleNakedEye) continue;

        const rrAos = evalRangeRateKms(
          satrec,
          observerGd,
          Math.min(passStartMs + 2000, tMaxMs),
        );
        const rrLos = evalRangeRateKms(
          satrec,
          observerGd,
          Math.max(passEndMs - 2000, tMaxMs),
        );
        const maxRangeRateKms = Math.max(Math.abs(rrAos), Math.abs(rrLos));
        const maxDopplerPpm = (maxRangeRateKms / C_KMS) * 1e6;

        passes.push({
          id: `${obj.NORAD_CAT_ID_STR}-${Math.round(passStartMs)}`,
          satId: obj.NORAD_CAT_ID_STR,
          satName: obj.OBJECT_NAME,
          regime: obj.REGIME,
          stationName: req.station.name,
          aosUtc: new Date(passStartMs).toISOString(),
          aosMs: passStartMs,
          maxElUtc: new Date(tMaxMs).toISOString(),
          maxElMs: tMaxMs,
          losUtc: new Date(passEndMs).toISOString(),
          losMs: passEndMs,
          durationSec,
          maxElevationDeg: maxLook.elevationDeg,
          aosAzimuthDeg: aosLook.azimuthDeg,
          maxAzimuthDeg: maxLook.azimuthDeg,
          losAzimuthDeg: losLook.azimuthDeg,
          minRangeKm: maxLook.rangeKm,
          maxRangeRateKms,
          maxDopplerPpm,
          isVisibleNakedEye,
          observerSunElDeg: lighting.observerSunElDeg,
          satSunlitAtMax: lighting.satSunlit,
        });
      }
    }
  }

  passes.sort((a, b) => a.aosMs - b.aosMs);
  const limit = req.maxPasses ?? 400;
  return passes.length > limit ? passes.slice(0, limit) : passes;
}

self.onmessage = (event: MessageEvent<AnalysisWorkerRequest>) => {
  const msg = event.data;
  if (msg.type === "predict_passes") {
    const t0 = performance.now();
    try {
      const passes = predictPassesForCatalog(msg);
      self.postMessage({
        type: "passes_result",
        jobId: msg.jobId,
        passes,
        elapsedMs: Math.round(performance.now() - t0),
      } satisfies AnalysisWorkerResponse);
    } catch (err) {
      self.postMessage({
        type: "passes_error",
        jobId: msg.jobId,
        error: err instanceof Error ? err.message : "Failed to compute satellite passes.",
      } satisfies AnalysisWorkerResponse);
    }
  }
};
