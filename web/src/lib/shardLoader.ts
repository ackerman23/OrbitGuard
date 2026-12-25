import type { CatalogObject, ColumnarShardPayload } from "../types";

export const REGIME_CODES: Record<"LEO" | "MEO" | "GEO" | "HEO", number> = {
  LEO: 0,
  MEO: 1,
  GEO: 2,
  HEO: 3,
};

export const CODE_TO_REGIME: readonly ("LEO" | "MEO" | "GEO" | "HEO")[] = [
  "LEO",
  "MEO",
  "GEO",
  "HEO",
];

/**
 * Packed Struct-of-Arrays (SoA) columnar catalog backed by contiguous TypedArrays.
 * Avoids hydrating 50k+ per-satellite JS objects when transferring orbital elements to Web Workers.
 */
export interface PackedCatalogSoA {
  count: number;
  meanMotion: Float64Array;
  eccentricity: Float64Array;
  inclination: Float64Array;
  raan: Float64Array;
  argp: Float64Array;
  meanAnomaly: Float64Array;
  bstar: Float64Array;
  meanMotionDot: Float64Array;
  meanMotionDdot: Float64Array;
  perigeeKm: Float32Array;
  apogeeKm: Float32Array;
  elementAgeDays: Float32Array;
  noradIds: Uint32Array;
  elementSetNo: Uint16Array;
  revAtEpoch: Uint32Array;
  regimeCodes: Uint8Array;
  staleFlags: Uint8Array;
  names: string[];
  objectIds: string[];
  epochs: string[];
  noradIdStrs: string[];
  groups: string[][];
}

/**
 * Pack CatalogObject[] into contiguous SoA TypedArrays for zero-copy Worker transfer.
 */
export function packObjectsToSoA(objects: readonly CatalogObject[]): PackedCatalogSoA {
  const n = objects.length;
  const meanMotion = new Float64Array(n);
  const eccentricity = new Float64Array(n);
  const inclination = new Float64Array(n);
  const raan = new Float64Array(n);
  const argp = new Float64Array(n);
  const meanAnomaly = new Float64Array(n);
  const bstar = new Float64Array(n);
  const meanMotionDot = new Float64Array(n);
  const meanMotionDdot = new Float64Array(n);
  const perigeeKm = new Float32Array(n);
  const apogeeKm = new Float32Array(n);
  const elementAgeDays = new Float32Array(n);
  const noradIds = new Uint32Array(n);
  const elementSetNo = new Uint16Array(n);
  const revAtEpoch = new Uint32Array(n);
  const regimeCodes = new Uint8Array(n);
  const staleFlags = new Uint8Array(n);
  const names = new Array<string>(n);
  const objectIds = new Array<string>(n);
  const epochs = new Array<string>(n);
  const noradIdStrs = new Array<string>(n);
  const groups = new Array<string[]>(n);

  for (let i = 0; i < n; i++) {
    const o = objects[i];
    meanMotion[i] = o.MEAN_MOTION;
    eccentricity[i] = o.ECCENTRICITY;
    inclination[i] = o.INCLINATION;
    raan[i] = o.RA_OF_ASC_NODE;
    argp[i] = o.ARG_OF_PERICENTER;
    meanAnomaly[i] = o.MEAN_ANOMALY;
    bstar[i] = o.BSTAR;
    meanMotionDot[i] = o.MEAN_MOTION_DOT;
    meanMotionDdot[i] = o.MEAN_MOTION_DDOT;
    perigeeKm[i] = o.PERIGEE_KM;
    apogeeKm[i] = o.APOGEE_KM;
    elementAgeDays[i] = o.ELEMENT_AGE_DAYS;
    noradIds[i] = o.NORAD_CAT_ID;
    elementSetNo[i] = o.ELEMENT_SET_NO;
    revAtEpoch[i] = o.REV_AT_EPOCH;
    regimeCodes[i] = REGIME_CODES[o.REGIME] ?? 0;
    staleFlags[i] = o.STALE_WARNING ? 1 : 0;
    names[i] = o.OBJECT_NAME;
    objectIds[i] = o.OBJECT_ID;
    epochs[i] = o.EPOCH;
    noradIdStrs[i] = o.NORAD_CAT_ID_STR;
    groups[i] = o.GROUPS;
  }

  return {
    count: n,
    meanMotion,
    eccentricity,
    inclination,
    raan,
    argp,
    meanAnomaly,
    bstar,
    meanMotionDot,
    meanMotionDdot,
    perigeeKm,
    apogeeKm,
    elementAgeDays,
    noradIds,
    elementSetNo,
    revAtEpoch,
    regimeCodes,
    staleFlags,
    names,
    objectIds,
    epochs,
    noradIdStrs,
    groups,
  };
}

/**
 * Pack a columnar regime shard directly into TypedArray SoA without hydrating JS objects.
 */
export function packColumnarShardToSoA(shard: ColumnarShardPayload): PackedCatalogSoA {
  const n = shard.count;
  const c = shard.columns;
  const regimeCodes = new Uint8Array(n);
  const staleFlags = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    regimeCodes[i] = REGIME_CODES[c.REGIME[i]] ?? 0;
    staleFlags[i] = c.STALE_WARNING[i] ? 1 : 0;
  }
  return {
    count: n,
    meanMotion: Float64Array.from(c.MEAN_MOTION),
    eccentricity: Float64Array.from(c.ECCENTRICITY),
    inclination: Float64Array.from(c.INCLINATION),
    raan: Float64Array.from(c.RA_OF_ASC_NODE),
    argp: Float64Array.from(c.ARG_OF_PERICENTER),
    meanAnomaly: Float64Array.from(c.MEAN_ANOMALY),
    bstar: Float64Array.from(c.BSTAR),
    meanMotionDot: Float64Array.from(c.MEAN_MOTION_DOT),
    meanMotionDdot: Float64Array.from(c.MEAN_MOTION_DDOT),
    perigeeKm: Float32Array.from(c.PERIGEE_KM),
    apogeeKm: Float32Array.from(c.APOGEE_KM),
    elementAgeDays: Float32Array.from(c.ELEMENT_AGE_DAYS),
    noradIds: Uint32Array.from(c.NORAD_CAT_ID),
    elementSetNo: Uint16Array.from(c.ELEMENT_SET_NO),
    revAtEpoch: Uint32Array.from(c.REV_AT_EPOCH),
    regimeCodes,
    staleFlags,
    names: c.OBJECT_NAME,
    objectIds: c.OBJECT_ID,
    epochs: c.EPOCH,
    noradIdStrs: c.NORAD_CAT_ID_STR,
    groups: c.GROUPS,
  };
}

/**
 * Collect all underlying ArrayBuffers from a PackedCatalogSoA for zero-copy Worker transfer.
 */
export function getSoATransferables(soa: PackedCatalogSoA): ArrayBuffer[] {
  return [
    soa.meanMotion.buffer as ArrayBuffer,
    soa.eccentricity.buffer as ArrayBuffer,
    soa.inclination.buffer as ArrayBuffer,
    soa.raan.buffer as ArrayBuffer,
    soa.argp.buffer as ArrayBuffer,
    soa.meanAnomaly.buffer as ArrayBuffer,
    soa.bstar.buffer as ArrayBuffer,
    soa.meanMotionDot.buffer as ArrayBuffer,
    soa.meanMotionDdot.buffer as ArrayBuffer,
    soa.perigeeKm.buffer as ArrayBuffer,
    soa.apogeeKm.buffer as ArrayBuffer,
    soa.elementAgeDays.buffer as ArrayBuffer,
    soa.noradIds.buffer as ArrayBuffer,
    soa.elementSetNo.buffer as ArrayBuffer,
    soa.revAtEpoch.buffer as ArrayBuffer,
    soa.regimeCodes.buffer as ArrayBuffer,
    soa.staleFlags.buffer as ArrayBuffer,
  ];
}

/**
 * Reconstruct a single CatalogObject on demand from a PackedCatalogSoA at index i.
 */
export function getCatalogObjectFromSoA(soa: PackedCatalogSoA, i: number): CatalogObject {
  return {
    OBJECT_NAME: soa.names[i],
    OBJECT_ID: soa.objectIds[i],
    EPOCH: soa.epochs[i],
    MEAN_MOTION: soa.meanMotion[i],
    ECCENTRICITY: soa.eccentricity[i],
    INCLINATION: soa.inclination[i],
    RA_OF_ASC_NODE: soa.raan[i],
    ARG_OF_PERICENTER: soa.argp[i],
    MEAN_ANOMALY: soa.meanAnomaly[i],
    EPHEMERIS_TYPE: 0,
    CLASSIFICATION_TYPE: "U",
    NORAD_CAT_ID: soa.noradIds[i],
    NORAD_CAT_ID_STR: soa.noradIdStrs[i],
    ELEMENT_SET_NO: soa.elementSetNo[i],
    REV_AT_EPOCH: soa.revAtEpoch[i],
    BSTAR: soa.bstar[i],
    MEAN_MOTION_DOT: soa.meanMotionDot[i],
    MEAN_MOTION_DDOT: soa.meanMotionDdot[i],
    GROUPS: soa.groups[i],
    PERIGEE_KM: soa.perigeeKm[i],
    APOGEE_KM: soa.apogeeKm[i],
    REGIME: CODE_TO_REGIME[soa.regimeCodes[i]] ?? "LEO",
    ELEMENT_AGE_DAYS: soa.elementAgeDays[i],
    STALE_WARNING: soa.staleFlags[i] !== 0,
  };
}

/**
 * Unpack a columnar regime shard (parallel arrays) into CatalogObject[] in a single pass.
 */
export function unpackColumnarShard(shard: ColumnarShardPayload): CatalogObject[] {
  const n = shard.count;
  const c = shard.columns;
  const out = new Array<CatalogObject>(n);
  for (let i = 0; i < n; i++) {
    out[i] = {
      OBJECT_NAME: c.OBJECT_NAME[i],
      OBJECT_ID: c.OBJECT_ID[i],
      EPOCH: c.EPOCH[i],
      MEAN_MOTION: c.MEAN_MOTION[i],
      ECCENTRICITY: c.ECCENTRICITY[i],
      INCLINATION: c.INCLINATION[i],
      RA_OF_ASC_NODE: c.RA_OF_ASC_NODE[i],
      ARG_OF_PERICENTER: c.ARG_OF_PERICENTER[i],
      MEAN_ANOMALY: c.MEAN_ANOMALY[i],
      EPHEMERIS_TYPE: c.EPHEMERIS_TYPE[i],
      CLASSIFICATION_TYPE: c.CLASSIFICATION_TYPE[i],
      NORAD_CAT_ID: c.NORAD_CAT_ID[i],
      NORAD_CAT_ID_STR: c.NORAD_CAT_ID_STR[i],
      ELEMENT_SET_NO: c.ELEMENT_SET_NO[i],
      REV_AT_EPOCH: c.REV_AT_EPOCH[i],
      BSTAR: c.BSTAR[i],
      MEAN_MOTION_DOT: c.MEAN_MOTION_DOT[i],
      MEAN_MOTION_DDOT: c.MEAN_MOTION_DDOT[i],
      GROUPS: c.GROUPS[i],
      PERIGEE_KM: c.PERIGEE_KM[i],
      APOGEE_KM: c.APOGEE_KM[i],
      REGIME: c.REGIME[i],
      ELEMENT_AGE_DAYS: c.ELEMENT_AGE_DAYS[i],
      STALE_WARNING: c.STALE_WARNING[i],
    };
  }
  return out;
}
