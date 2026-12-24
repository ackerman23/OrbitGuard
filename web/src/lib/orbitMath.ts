import * as satellite from "satellite.js";
import type { CatalogObject, LiveTelemetry, OrbitFrame } from "../types";

export const EARTH_RADIUS_KM = 6378.135;

export function computeGmst(date: Date): number {
  return satellite.gstime(date);
}

/**
 * Initialize a satellite.js SatRec directly from a CelesTrak OMM JSON record.
 */
export function initSatrec(obj: CatalogObject): satellite.SatRec | null {
  try {
    const omm: satellite.OMMJsonObject = {
      OBJECT_NAME: obj.OBJECT_NAME,
      OBJECT_ID: obj.OBJECT_ID,
      EPOCH: obj.EPOCH,
      MEAN_MOTION: obj.MEAN_MOTION,
      ECCENTRICITY: obj.ECCENTRICITY,
      INCLINATION: obj.INCLINATION,
      RA_OF_ASC_NODE: obj.RA_OF_ASC_NODE,
      ARG_OF_PERICENTER: obj.ARG_OF_PERICENTER,
      MEAN_ANOMALY: obj.MEAN_ANOMALY,
      EPHEMERIS_TYPE: 0,
      CLASSIFICATION_TYPE: obj.CLASSIFICATION_TYPE === "C" ? "C" : "U",
      NORAD_CAT_ID: obj.NORAD_CAT_ID,
      ELEMENT_SET_NO: obj.ELEMENT_SET_NO,
      REV_AT_EPOCH: obj.REV_AT_EPOCH,
      BSTAR: obj.BSTAR,
      MEAN_MOTION_DOT: obj.MEAN_MOTION_DOT,
      MEAN_MOTION_DDOT: obj.MEAN_MOTION_DDOT,
    };
    const satrec = satellite.json2satrec(omm);
    if (satrec.error !== 0) {
      return null;
    }
    return satrec;
  } catch {
    return null;
  }
}

/**
 * Propagate a satellite to `date` and return Three.js scene coordinates in either
 * ECEF (Earth-fixed) or ECI (TEME inertial) frame, plus WGS-84 geodetic altitude/lat/lon.
 */
export function propagateScenePosition(
  satrec: satellite.SatRec,
  date: Date,
  precomputedGmst?: number,
  frame: OrbitFrame = "ecef",
): LiveTelemetry | null {
  const pv = satellite.propagate(satrec, date);
  if (!pv || typeof pv.position === "boolean" || typeof pv.velocity === "boolean") {
    return null;
  }
  const posEci = pv.position;
  const velEci = pv.velocity;
  if (
    !Number.isFinite(posEci.x) ||
    !Number.isFinite(posEci.y) ||
    !Number.isFinite(posEci.z)
  ) {
    return null;
  }

  const gmst = precomputedGmst ?? satellite.gstime(date);
  const geodetic = satellite.eciToGeodetic(posEci, gmst);
  const speedKms = Math.hypot(velEci.x, velEci.y, velEci.z);

  const vec = frame === "eci" ? posEci : satellite.eciToEcf(posEci, gmst);

  // Map (X, Y, Z) -> Three.js (X, Z, -Y) so +Y points to the North Pole.
  return {
    x: vec.x / EARTH_RADIUS_KM,
    y: vec.z / EARTH_RADIUS_KM,
    z: -vec.y / EARTH_RADIUS_KM,
    altitudeKm: Math.max(0, geodetic.height),
    speedKms,
    latitudeDeg: satellite.degreesLat(geodetic.latitude),
    longitudeDeg: satellite.degreesLong(geodetic.longitude),
  };
}

/**
 * Sample one full orbital period around `centerDate` in the requested Three.js frame.
 */
export function sampleOrbitTrack(
  satrec: satellite.SatRec,
  meanMotionRevPerDay: number,
  centerDate: Date,
  segments = 160,
  frame: OrbitFrame = "ecef",
): Float32Array {
  const periodMs = (86_400 / Math.max(meanMotionRevPerDay, 0.2)) * 1000;
  const clampedPeriodMs = Math.min(periodMs, 24 * 3600 * 1000);
  const halfMs = clampedPeriodMs / 2;
  const points: number[] = [];

  for (let i = 0; i <= segments; i++) {
    const frac = i / segments;
    const t = new Date(centerDate.getTime() - halfMs + frac * clampedPeriodMs);
    const state = propagateScenePosition(satrec, t, undefined, frame);
    if (state) {
      points.push(state.x, state.y, state.z);
    }
  }
  return new Float32Array(points);
}

/**
 * Geometric Earth-central half-angle (radians) of the 0-degree elevation horizon footprint:
 *   lambda = arccos(R_E / (R_E + h))
 */
export function computeHorizonHalfAngleRad(altitudeKm: number): number {
  const h = Math.max(altitudeKm, 0);
  const ratio = Math.min(1, EARTH_RADIUS_KM / (EARTH_RADIUS_KM + h));
  return Math.acos(ratio);
}

/**
 * Sample one full orbital period projected onto Earth's surface (r = 1.003) in ECEF coordinates.
 */
export function sampleGroundTrack(
  satrec: satellite.SatRec,
  meanMotionRevPerDay: number,
  centerDate: Date,
  segments = 180,
  surfaceRadius = 1.003,
): Float32Array {
  const periodMs = (86_400 / Math.max(meanMotionRevPerDay, 0.2)) * 1000;
  const clampedPeriodMs = Math.min(periodMs, 24 * 3600 * 1000);
  const halfMs = clampedPeriodMs / 2;
  const points: number[] = [];

  for (let i = 0; i <= segments; i++) {
    const frac = i / segments;
    const t = new Date(centerDate.getTime() - halfMs + frac * clampedPeriodMs);
    const state = propagateScenePosition(satrec, t, undefined, "ecef");
    if (state) {
      const len = Math.hypot(state.x, state.y, state.z);
      if (len > 1e-6) {
        const s = surfaceRadius / len;
        points.push(state.x * s, state.y * s, state.z * s);
      }
    }
  }
  return new Float32Array(points);
}
