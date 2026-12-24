import * as satellite from "satellite.js";
import type { CatalogObject, OemDivergenceTelemetry, OrbitFrame, ParsedOem, OemStateRow } from "../types";
import { computeGmst, EARTH_RADIUS_KM, initSatrec } from "./orbitMath";

export const MAX_OEM_BYTES = 25 * 1024 * 1024; // 25 MiB safety cap
export const MAX_OEM_STATES = 200_000;

/**
 * Parse a CCSDS OEM 2.0 KVN text payload into sorted UTC state vectors (km, km/s).
 * Supports standard NASA JSC / SpaceX / NOAA TraCSS OEM files.
 */
export function parseCcsdsOem(
  rawText: string,
  limits: { maxBytes?: number; maxStates?: number } = {},
): ParsedOem {
  const maxBytes = limits.maxBytes ?? MAX_OEM_BYTES;
  const maxStates = limits.maxStates ?? MAX_OEM_STATES;
  if (rawText.length > maxBytes) {
    throw new Error(`OEM input exceeds size limit of ${maxBytes} characters.`);
  }
  const lines = rawText.split(/\r?\n/);
  let objectName = "OEM OBJECT";
  let objectId = "";
  let refFrame = "EME2000";
  let inMeta = false;
  let inCov = false;
  const states: OemStateRow[] = [];

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith("COMMENT")) continue;

    if (line === "META_START") {
      inMeta = true;
      continue;
    }
    if (line === "META_STOP") {
      inMeta = false;
      continue;
    }
    if (line === "COVARIANCE_START") {
      inCov = true;
      continue;
    }
    if (line === "COVARIANCE_STOP") {
      inCov = false;
      continue;
    }
    if (inCov) continue;

    if (inMeta || line.includes("=")) {
      const eqIdx = line.indexOf("=");
      if (eqIdx > 0) {
        const key = line.slice(0, eqIdx).trim().toUpperCase();
        const val = line.slice(eqIdx + 1).trim();
        if (key === "OBJECT_NAME") objectName = val;
        else if (key === "OBJECT_ID") objectId = val;
        else if (key === "REF_FRAME") refFrame = val.toUpperCase();
      }
      continue;
    }

    // Ephemeris data row: ISO_EPOCH X Y Z VX VY VZ [AX AY AZ]
    const parts = line.split(/\s+/);
    if (parts.length < 7) continue;
    const epochStr = parts[0].endsWith("Z") ? parts[0] : `${parts[0]}Z`;
    const tMs = Date.parse(epochStr);
    if (!Number.isFinite(tMs)) continue;

    const x = Number(parts[1]);
    const y = Number(parts[2]);
    const z = Number(parts[3]);
    const vx = Number(parts[4]);
    const vy = Number(parts[5]);
    const vz = Number(parts[6]);
    if (
      !Number.isFinite(x) ||
      !Number.isFinite(y) ||
      !Number.isFinite(z) ||
      !Number.isFinite(vx) ||
      !Number.isFinite(vy) ||
      !Number.isFinite(vz)
    ) {
      continue;
    }
    if (states.length >= maxStates) {
      throw new Error(`OEM input exceeds state vector limit of ${maxStates}.`);
    }
    states.push({ tMs, x, y, z, vx, vy, vz });
  }

  if (states.length < 2) {
    throw new Error("Could not find at least 2 valid CCSDS OEM state vector lines.");
  }

  states.sort((a, b) => a.tMs - b.tMs);

  return {
    objectName,
    objectId,
    refFrame: refFrame === "J2000" ? "EME2000" : refFrame,
    startTimeMs: states[0].tMs,
    stopTimeMs: states[states.length - 1].tMs,
    states,
  };
}

/**
 * Evaluate OEM state at `date` using local cubic Hermite interpolation (km, km/s).
 * Returns null if `date` is outside the ephemeris span.
 */
export function interpolateOemEci(
  oem: ParsedOem,
  date: Date,
): { x: number; y: number; z: number; vx: number; vy: number; vz: number } | null {
  const t = date.getTime();
  const { states, startTimeMs, stopTimeMs } = oem;
  if (t < startTimeMs || t > stopTimeMs) return null;

  // Binary search for bracketing interval [lo, lo + 1]
  let lo = 0;
  let hi = states.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (states[mid].tMs <= t) lo = mid;
    else hi = mid;
  }

  const s0 = states[lo];
  const s1 = states[hi];
  const dtSec = (s1.tMs - s0.tMs) / 1000;
  if (dtSec <= 1e-9) {
    return { x: s0.x, y: s0.y, z: s0.z, vx: s0.vx, vy: s0.vy, vz: s0.vz };
  }

  const u = (t - s0.tMs) / (s1.tMs - s0.tMs);
  const u2 = u * u;
  const u3 = u2 * u;

  // Cubic Hermite basis functions
  const h00 = 2 * u3 - 3 * u2 + 1;
  const h10 = u3 - 2 * u2 + u;
  const h01 = -2 * u3 + 3 * u2;
  const h11 = u3 - u2;

  // Derivatives wrt u (divided by dtSec for velocity)
  const dh00 = 6 * u2 - 6 * u;
  const dh10 = 3 * u2 - 4 * u + 1;
  const dh01 = -6 * u2 + 6 * u;
  const dh11 = 3 * u2 - 2 * u;

  const x = h00 * s0.x + h10 * dtSec * s0.vx + h01 * s1.x + h11 * dtSec * s1.vx;
  const y = h00 * s0.y + h10 * dtSec * s0.vy + h01 * s1.y + h11 * dtSec * s1.vy;
  const z = h00 * s0.z + h10 * dtSec * s0.vz + h01 * s1.z + h11 * dtSec * s1.vz;

  const vx = (dh00 * s0.x + dh01 * s1.x) / dtSec + dh10 * s0.vx + dh11 * s1.vx;
  const vy = (dh00 * s0.y + dh01 * s1.y) / dtSec + dh10 * s0.vy + dh11 * s1.vy;
  const vz = (dh00 * s0.z + dh01 * s1.z) / dtSec + dh10 * s0.vz + dh11 * s1.vz;

  return { x, y, z, vx, vy, vz };
}

/**
 * Per-epoch IAU-76/FK5 rotation from EME2000/J2000/GCRF/ICRF into TEME
 * (matching `src/orbitguard/propagator.py:_eme2000_to_teme_matrix`).
 */
function rotateEme2000ToTeme(
  x: number,
  y: number,
  z: number,
  date: Date,
): { x: number; y: number; z: number } {
  const jdUtc = date.getTime() / 86_400_000 + 2440587.5;
  const tCent = (jdUtc - 2451545.0) / 36525.0;
  const arcsec = Math.PI / (180 * 3600);
  const deg = Math.PI / 180;

  const zeta = (2306.2181 * tCent + 0.30188 * tCent * tCent + 0.017998 * tCent ** 3) * arcsec;
  const theta = (2004.3109 * tCent - 0.42665 * tCent * tCent - 0.041833 * tCent ** 3) * arcsec;
  const zAng = (2306.2181 * tCent + 1.09468 * tCent * tCent + 0.018203 * tCent ** 3) * arcsec;

  const eps0 =
    (84381.448 - 46.815 * tCent - 0.00059 * tCent * tCent + 0.001813 * tCent ** 3) * arcsec;
  const omega = (125.04452 - 1934.136261 * tCent) * deg;
  const lSun = (280.4665 + 36000.7698 * tCent) * deg;
  const lMoon = (218.3165 + 481267.8813 * tCent) * deg;

  const dPsi =
    (-17.2 * Math.sin(omega) -
      1.32 * Math.sin(2 * lSun) -
      0.23 * Math.sin(2 * lMoon) +
      0.21 * Math.sin(2 * omega)) *
    arcsec;
  const dEps =
    (9.2 * Math.cos(omega) +
      0.57 * Math.cos(2 * lSun) +
      0.1 * Math.cos(2 * lMoon) -
      0.09 * Math.cos(2 * omega)) *
    arcsec;
  const epsTrue = eps0 + dEps;
  const eqE = dPsi * Math.cos(eps0);

  // Apply passive rotations in sequence: Rz(+eqE) Rx(-epsTrue) Rz(-dPsi) Rx(eps0) Rz(-zAng) Ry(theta) Rz(-zeta)
  let vx = x;
  let vy = y;
  let vz = z;
  const rotZ = (a: number) => {
    const c = Math.cos(a);
    const s = Math.sin(a);
    const nx = c * vx + s * vy;
    const ny = -s * vx + c * vy;
    vx = nx;
    vy = ny;
  };
  const rotY = (a: number) => {
    const c = Math.cos(a);
    const s = Math.sin(a);
    const nx = c * vx - s * vz;
    const nz = s * vx + c * vz;
    vx = nx;
    vz = nz;
  };
  const rotX = (a: number) => {
    const c = Math.cos(a);
    const s = Math.sin(a);
    const ny = c * vy + s * vz;
    const nz = -s * vy + c * vz;
    vy = ny;
    vz = nz;
  };

  rotZ(-zeta);
  rotY(theta);
  rotZ(-zAng);
  rotX(eps0);
  rotZ(-dPsi);
  rotX(-epsTrue);
  rotZ(eqE);
  return { x: vx, y: vy, z: vz };
}

/**
 * Convert an OEM inertial state into Three.js scene coordinates (Earth radii, +Y = North).
 */
export function oemStateToScene(
  oem: ParsedOem,
  date: Date,
  precomputedGmst?: number,
  frame: OrbitFrame = "ecef",
): { x: number; y: number; z: number; eciKm: [number, number, number] } | null {
  const st = interpolateOemEci(oem, date);
  if (!st) return null;

  const gmst = precomputedGmst ?? computeGmst(date);
  const rf = oem.refFrame.toUpperCase();
  const isFixedFrame = rf.startsWith("ITRF") || rf === "ECEF";
  const needsEme2000ToTeme =
    !isFixedFrame && (rf === "EME2000" || rf === "J2000" || rf === "GCRF" || rf === "ICRF");

  const temePos = needsEme2000ToTeme ? rotateEme2000ToTeme(st.x, st.y, st.z, date) : st;

  let vec: { x: number; y: number; z: number };
  if (frame === "eci") {
    vec = isFixedFrame ? satellite.ecfToEci(st, gmst) : temePos;
  } else {
    vec = isFixedFrame ? st : satellite.eciToEcf(temePos, gmst);
  }

  return {
    x: vec.x / EARTH_RADIUS_KM,
    y: vec.z / EARTH_RADIUS_KM,
    z: -vec.y / EARTH_RADIUS_KM,
    eciKm: [temePos.x, temePos.y, temePos.z],
  };
}

/**
 * Sample the full OEM ephemeris span into a Three.js line buffer.
 */
export function sampleOemTrack(
  oem: ParsedOem,
  frame: OrbitFrame = "ecef",
  maxPoints = 180,
): Float32Array {
  const spanMs = oem.stopTimeMs - oem.startTimeMs;
  if (spanMs <= 0) return new Float32Array(0);
  const count = Math.min(maxPoints, Math.max(32, oem.states.length * 2));
  const out: number[] = [];
  for (let i = 0; i <= count; i++) {
    const t = new Date(oem.startTimeMs + (i / count) * spanMs);
    const pt = oemStateToScene(oem, t, undefined, frame);
    if (pt) {
      out.push(pt.x, pt.y, pt.z);
    }
  }
  return new Float32Array(out);
}

/**
 * Compute live GP (SGP4) vs. OEM position divergence in the GP satellite's RIC frame (km).
 */
export function computeGpOemDivergence(
  satrec: satellite.SatRec,
  oem: ParsedOem,
  date: Date,
): OemDivergenceTelemetry {
  const oemSt = interpolateOemEci(oem, date);
  if (!oemSt) {
    return { inWindow: false, totalKm: 0, radialKm: 0, inTrackKm: 0, crossTrackKm: 0 };
  }
  const pv = satellite.propagate(satrec, date);
  if (!pv || typeof pv.position === "boolean" || typeof pv.velocity === "boolean") {
    return { inWindow: false, totalKm: 0, radialKm: 0, inTrackKm: 0, crossTrackKm: 0 };
  }

  const r1 = pv.position;
  const v1 = pv.velocity;
  const dx = oemSt.x - r1.x;
  const dy = oemSt.y - r1.y;
  const dz = oemSt.z - r1.z;
  const totalKm = Math.hypot(dx, dy, dz);

  // Build primary RIC basis from GP state (r1, v1)
  const rNorm = Math.hypot(r1.x, r1.y, r1.z) || 1;
  const rx = r1.x / rNorm;
  const ry = r1.y / rNorm;
  const rz = r1.z / rNorm;

  const hx = r1.y * v1.z - r1.z * v1.y;
  const hy = r1.z * v1.x - r1.x * v1.z;
  const hz = r1.x * v1.y - r1.y * v1.x;
  const hNorm = Math.hypot(hx, hy, hz) || 1;
  const cx = hx / hNorm;
  const cy = hy / hNorm;
  const cz = hz / hNorm;

  // I = C x R
  const ix = cy * rz - cz * ry;
  const iy = cz * rx - cx * rz;
  const iz = cx * ry - cy * rx;

  const radialKm = dx * rx + dy * ry + dz * rz;
  const inTrackKm = dx * ix + dy * iy + dz * iz;
  const crossTrackKm = dx * cx + dy * cy + dz * cz;

  return {
    inWindow: true,
    totalKm,
    radialKm,
    inTrackKm,
    crossTrackKm,
  };
}

/**
 * Generate a realistic 90-minute synthetic Special Perturbations OEM around `centerDate`
 * for a catalog object, incorporating a realistic atmospheric drag / J2 in-track drift
 * (~1.4 km/day growth + small radial/cross-track oscillation) so users can immediately
 * inspect the GP vs. OEM divergence overlay without hunting for a local .oem file.
 */
export function buildDemoOemForObject(obj: CatalogObject, centerDate: Date): string {
  const satrec = initSatrec(obj);
  if (!satrec) {
    throw new Error(`Could not initialize SGP4 for ${obj.OBJECT_NAME}`);
  }
  const startMs = centerDate.getTime() - 15 * 60_000;
  const durationMin = 90;
  const stepMin = 2;
  const startIso = new Date(startMs).toISOString().replace("Z", "");
  const stopIso = new Date(startMs + durationMin * 60_000).toISOString().replace("Z", "");

  const lines: string[] = [
    "CCSDS_OEM_VERS = 2.0",
    `CREATION_DATE  = ${new Date().toISOString().replace("Z", "")}`,
    "ORIGINATOR     = ORBITGUARD-SP-DEMO",
    "",
    "META_START",
    `OBJECT_NAME          = ${obj.OBJECT_NAME}`,
    `OBJECT_ID            = ${obj.OBJECT_ID}`,
    "CENTER_NAME          = EARTH",
    "REF_FRAME            = EME2000",
    "TIME_SYSTEM          = UTC",
    `START_TIME           = ${startIso}`,
    `STOP_TIME            = ${stopIso}`,
    "INTERPOLATION        = HERMITE",
    "INTERPOLATION_DEGREE = 3",
    "META_STOP",
    "",
  ];

  // Realistic SGP4-vs-SP residual: ~1.8 km in-track bias growing slightly + ~0.25 km radial/cross-track
  for (let m = 0; m <= durationMin; m += stepMin) {
    const t = new Date(startMs + m * 60_000);
    const pv = satellite.propagate(satrec, t);
    if (!pv || typeof pv.position === "boolean" || typeof pv.velocity === "boolean") continue;
    const r = pv.position;
    const v = pv.velocity;
    const rNorm = Math.hypot(r.x, r.y, r.z) || 1;
    const rx = r.x / rNorm;
    const ry = r.y / rNorm;
    const rz = r.z / rNorm;
    const hx = r.y * v.z - r.z * v.y;
    const hy = r.z * v.x - r.x * v.z;
    const hz = r.x * v.y - r.y * v.x;
    const hNorm = Math.hypot(hx, hy, hz) || 1;
    const cx = hx / hNorm;
    const cy = hy / hNorm;
    const cz = hz / hNorm;
    const ix = cy * rz - cz * ry;
    const iy = cz * rx - cx * rz;
    const iz = cx * ry - cy * rx;

    const phase = (m / 92) * Math.PI * 2;
    const dr = 0.22 * Math.sin(phase) + 0.08;
    const di = 1.65 + 0.012 * m + 0.35 * Math.cos(phase);
    const dc = 0.18 * Math.cos(phase * 1.1);

    const ox = r.x + dr * rx + di * ix + dc * cx;
    const oy = r.y + dr * ry + di * iy + dc * cy;
    const oz = r.z + dr * rz + di * iz + dc * cz;

    const iso = t.toISOString().replace("Z", "");
    lines.push(
      `${iso} ${ox.toFixed(6)} ${oy.toFixed(6)} ${oz.toFixed(6)} ${v.x.toFixed(6)} ${v.y.toFixed(6)} ${v.z.toFixed(6)}`,
    );
  }

  return lines.join("\n");
}
