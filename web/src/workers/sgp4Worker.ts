import * as satellite from "satellite.js";
import type { CatalogObject, ConjunctionCandidate, OrbitFrame } from "../types";
import { EARTH_RADIUS_KM, initSatrec, sampleOrbitTrack } from "../lib/orbitMath";
import { getCatalogObjectFromSoA, type PackedCatalogSoA } from "../lib/shardLoader";

interface WorkerSat {
  obj: CatalogObject;
  satrec: satellite.SatRec | null;
  id: string;
}

type WorkerRequest =
  | { type: "init"; objects: CatalogObject[] }
  | { type: "init_soa"; soa: PackedCatalogSoA }
  | { type: "set_mask"; mask: Uint8Array }
  | {
      type: "propagate";
      simTimeMs: number;
      frame: OrbitFrame;
      hiddenIds: string[];
      recycleBuffer?: ArrayBuffer;
    }
  | {
      type: "sample_orbit_track";
      requestKey: string;
      slot: "A" | "B";
      noradId: string;
      simTimeMs: number;
      samples: number;
      frame: OrbitFrame;
    }
  | {
      type: "screen_tle";
      name: string;
      line1: string;
      line2: string;
      startMs: number;
      durationHours: number;
      thresholdKm: number;
    }
  | {
      type: "screen_watchlist";
      primaryIds: string[];
      startMs: number;
      durationHours: number;
      thresholdKm: number;
    };

let satList: WorkerSat[] = [];
let activeMask: Uint8Array | null = null;

function vec3Cross(
  a: [number, number, number],
  b: [number, number, number],
): [number, number, number] {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function vec3Dot(a: [number, number, number], b: [number, number, number]): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function vec3Norm(a: [number, number, number]): [number, number, number] {
  const m = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / m, a[1] / m, a[2] / m];
}

function computeRic(
  r1: [number, number, number],
  v1: [number, number, number],
  dr: [number, number, number],
): [number, number, number] {
  const rHat = vec3Norm(r1);
  const cHat = vec3Norm(vec3Cross(r1, v1));
  const iHat = vec3Cross(cHat, rHat);
  return [vec3Dot(dr, rHat), vec3Dot(dr, iHat), vec3Dot(dr, cHat)];
}

function propagateEci(
  satrec: satellite.SatRec,
  date: Date,
): { r: [number, number, number]; v: [number, number, number] } | null {
  const pv = satellite.propagate(satrec, date);
  if (!pv || typeof pv.position === "boolean" || typeof pv.velocity === "boolean") return null;
  const p = pv.position;
  const v = pv.velocity;
  if (!Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.z)) return null;
  return { r: [p.x, p.y, p.z], v: [v.x, v.y, v.z] };
}

function screenCustomTle(
  name: string,
  line1: string,
  line2: string,
  startMs: number,
  durationHours: number,
  thresholdKm: number,
) {
  const customSatrec = satellite.twoline2satrec(line1.trim(), line2.trim());
  if (!customSatrec || customSatrec.error !== 0) {
    throw new Error("Invalid TLE lines — check formatting and checksums.");
  }

  const noradStr = String(customSatrec.satnum).replace(/\D/g, "") || "99999";
  const meanMotionRevDay = (customSatrec.no * 1440) / (2 * Math.PI);
  const mu = 398600.8; // WGS-72 gravitational parameter (matches Python MU_WGS72_KM3_S2)
  const nRadS = customSatrec.no / 60;
  const aKm = Math.cbrt(mu / (nRadS * nRadS));
  const perigeeKm = Math.max(0, aKm * (1 - customSatrec.ecco) - EARTH_RADIUS_KM);
  const apogeeKm = Math.max(0, aKm * (1 + customSatrec.ecco) - EARTH_RADIUS_KM);

  // Coarse pre-filter by altitude band (Hoots-style apsis overlap + margin)
  const marginKm = thresholdKm + 120;
  const eligible = satList.filter(
    (s): s is WorkerSat & { satrec: satellite.SatRec } =>
      s.satrec !== null &&
      s.id !== noradStr &&
      s.obj.APOGEE_KM + marginKm >= perigeeKm &&
      s.obj.PERIGEE_KM - marginKm <= apogeeKm,
  );

  const stepMs = 60_000;
  const steps = Math.max(2, Math.floor((durationHours * 3600_000) / stepMs));
  const customStates: ({ r: [number, number, number]; v: [number, number, number] } | null)[] = [];
  for (let k = 0; k <= steps; k++) {
    customStates.push(propagateEci(customSatrec, new Date(startMs + k * stepMs)));
  }

  const coarseGateKm = thresholdKm + 60 * 16.0; // Non-skipping conservative 1-min gate
  const candidates: ConjunctionCandidate[] = [];
  const nowIso = new Date().toISOString();

  for (const target of eligible) {
    const dists = new Float64Array(steps + 1);
    dists.fill(1e9);

    for (let k = 0; k <= steps; k++) {
      const cState = customStates[k];
      if (!cState) continue;
      const tState = propagateEci(target.satrec, new Date(startMs + k * stepMs));
      if (!tState) continue;
      dists[k] = Math.hypot(
        tState.r[0] - cState.r[0],
        tState.r[1] - cState.r[1],
        tState.r[2] - cState.r[2],
      );
    }

    for (let k = 1; k < steps; k++) {
      if (dists[k] > coarseGateKm) continue;
      if (dists[k] <= dists[k - 1] && dists[k] <= dists[k + 1]) {
        // Refine local minimum with golden-section search in [k-1, k+1]
        let lo = startMs + (k - 1) * stepMs;
        let hi = startMs + (k + 1) * stepMs;
        const phi = 0.618033988749895;

        const evalDist = (tMs: number): number => {
          const a = propagateEci(customSatrec, new Date(tMs));
          const b = propagateEci(target.satrec, new Date(tMs));
          if (!a || !b) return 1e9;
          return Math.hypot(b.r[0] - a.r[0], b.r[1] - a.r[1], b.r[2] - a.r[2]);
        };

        let x1 = hi - phi * (hi - lo);
        let x2 = lo + phi * (hi - lo);
        let f1 = evalDist(x1);
        let f2 = evalDist(x2);

        for (let iter = 0; iter < 22; iter++) {
          if (f1 < f2) {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - phi * (hi - lo);
            f1 = evalDist(x1);
          } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + phi * (hi - lo);
            f2 = evalDist(x2);
          }
        }

        const tcaMs = 0.5 * (lo + hi);
        const s1 = propagateEci(customSatrec, new Date(tcaMs));
        const s2 = propagateEci(target.satrec, new Date(tcaMs));
        if (!s1 || !s2) continue;

        const dr: [number, number, number] = [
          s2.r[0] - s1.r[0],
          s2.r[1] - s1.r[1],
          s2.r[2] - s1.r[2],
        ];
        const dv: [number, number, number] = [
          s2.v[0] - s1.v[0],
          s2.v[1] - s1.v[1],
          s2.v[2] - s1.v[2],
        ];
        const missKm = Math.hypot(dr[0], dr[1], dr[2]);
        if (missKm > thresholdKm) continue;

        const vRel = Math.hypot(dv[0], dv[1], dv[2]);
        const ric = computeRic(s1.r, s1.v, dr);
        const tleEpochMs = (customSatrec.jdsatepoch - 2440587.5) * 86_400_000;
        const tleEpochIso = Number.isFinite(tleEpochMs)
          ? new Date(tleEpochMs).toISOString()
          : nowIso;
        const tleAgeDays = Number.isFinite(tleEpochMs)
          ? Math.abs((tcaMs - tleEpochMs) / 86_400_000)
          : 0;

        candidates.push({
          SCHEMA_VERSION: "1.0-client-worker",
          OPERATIONAL_STATUS: "NON_OPERATIONAL_SCREENING_CANDIDATE",
          CREATION_DATE: nowIso,
          TCA: new Date(tcaMs).toISOString(),
          MISS_DISTANCE_KM: missKm,
          RELATIVE_SPEED_KMS: vRel,
          RELATIVE_POSITION_TEME_KM: dr,
          RELATIVE_VELOCITY_TEME_KMS: dv,
          RELATIVE_POSITION_RIC_KM: ric,
          OBJECT1: {
            OBJECT_DESIGNATOR: noradStr,
            OBJECT_NAME: name.trim() || `CUSTOM #${noradStr}`,
            INTERNATIONAL_DESIGNATOR: "CUSTOM-TLE",
            EPOCH: tleEpochIso,
            ELEMENT_AGE_DAYS: tleAgeDays,
            STALE_WARNING: tleAgeDays > 7,
          },
          OBJECT2: {
            OBJECT_DESIGNATOR: target.obj.NORAD_CAT_ID_STR,
            OBJECT_NAME: target.obj.OBJECT_NAME,
            INTERNATIONAL_DESIGNATOR: target.obj.OBJECT_ID,
            EPOCH: target.obj.EPOCH,
            ELEMENT_AGE_DAYS: target.obj.ELEMENT_AGE_DAYS,
            STALE_WARNING: target.obj.STALE_WARNING,
          },
          PROPAGATOR: "SGP4 (satellite.js Web Worker)",
          SCREENING_THRESHOLD_KM: thresholdKm,
          INPUT_CATALOG_SHA256: "client-browser-screening",
          CONFIG_SHA256: "client-browser-screening",
        });
      }
    }
  }

  candidates.sort((a, b) => a.MISS_DISTANCE_KM - b.MISS_DISTANCE_KM);
  return {
    candidates,
    screenedCount: eligible.length,
    customMeta: {
      noradStr,
      perigeeKm,
      apogeeKm,
      meanMotionRevDay,
    },
  };
}

function screenWatchlist(
  primaryIds: string[],
  startMs: number,
  durationHours: number,
  thresholdKm: number,
) {
  const idSet = new Set(primaryIds);
  const primaries = satList.filter(
    (s): s is WorkerSat & { satrec: satellite.SatRec } => s.satrec !== null && idSet.has(s.id),
  );
  const stepMs = 60_000;
  const steps = Math.max(2, Math.floor((durationHours * 3600_000) / stepMs));
  const marginKm = thresholdKm + 120;
  const coarseGateKm = thresholdKm + 60 * 16.0;
  const nowIso = new Date().toISOString();
  const seenPairs = new Set<string>();
  const candidates: ConjunctionCandidate[] = [];
  let pairsScreened = 0;

  for (const primary of primaries) {
    const pStates: ({ r: [number, number, number]; v: [number, number, number] } | null)[] = [];
    for (let k = 0; k <= steps; k++) {
      pStates.push(propagateEci(primary.satrec, new Date(startMs + k * stepMs)));
    }

    const eligible = satList.filter(
      (s): s is WorkerSat & { satrec: satellite.SatRec } =>
        s.satrec !== null &&
        s.id !== primary.id &&
        s.obj.APOGEE_KM + marginKm >= primary.obj.PERIGEE_KM &&
        s.obj.PERIGEE_KM - marginKm <= primary.obj.APOGEE_KM,
    );

    for (const target of eligible) {
      const pairKey =
        primary.id < target.id ? `${primary.id}:${target.id}` : `${target.id}:${primary.id}`;
      if (seenPairs.has(pairKey)) continue;
      seenPairs.add(pairKey);
      pairsScreened++;

      const dists = new Float64Array(steps + 1);
      dists.fill(1e9);
      for (let k = 0; k <= steps; k++) {
        const a = pStates[k];
        if (!a) continue;
        const b = propagateEci(target.satrec, new Date(startMs + k * stepMs));
        if (!b) continue;
        dists[k] = Math.hypot(b.r[0] - a.r[0], b.r[1] - a.r[1], b.r[2] - a.r[2]);
      }

      for (let k = 1; k < steps; k++) {
        if (dists[k] > coarseGateKm) continue;
        if (dists[k] <= dists[k - 1] && dists[k] <= dists[k + 1]) {
          let lo = startMs + (k - 1) * stepMs;
          let hi = startMs + (k + 1) * stepMs;
          const phi = 0.618033988749895;
          const evalDist = (tMs: number): number => {
            const a = propagateEci(primary.satrec, new Date(tMs));
            const b = propagateEci(target.satrec, new Date(tMs));
            if (!a || !b) return 1e9;
            return Math.hypot(b.r[0] - a.r[0], b.r[1] - a.r[1], b.r[2] - a.r[2]);
          };
          let x1 = hi - phi * (hi - lo);
          let x2 = lo + phi * (hi - lo);
          let f1 = evalDist(x1);
          let f2 = evalDist(x2);
          for (let iter = 0; iter < 20; iter++) {
            if (f1 < f2) {
              hi = x2;
              x2 = x1;
              f2 = f1;
              x1 = hi - phi * (hi - lo);
              f1 = evalDist(x1);
            } else {
              lo = x1;
              x1 = x2;
              f1 = f2;
              x2 = lo + phi * (hi - lo);
              f2 = evalDist(x2);
            }
          }
          const tcaMs = 0.5 * (lo + hi);
          const s1 = propagateEci(primary.satrec, new Date(tcaMs));
          const s2 = propagateEci(target.satrec, new Date(tcaMs));
          if (!s1 || !s2) continue;
          const dr: [number, number, number] = [
            s2.r[0] - s1.r[0],
            s2.r[1] - s1.r[1],
            s2.r[2] - s1.r[2],
          ];
          const dv: [number, number, number] = [
            s2.v[0] - s1.v[0],
            s2.v[1] - s1.v[1],
            s2.v[2] - s1.v[2],
          ];
          const missKm = Math.hypot(dr[0], dr[1], dr[2]);
          if (missKm > thresholdKm) continue;
          candidates.push({
            SCHEMA_VERSION: "1.0-client-watchlist",
            OPERATIONAL_STATUS: "NON_OPERATIONAL_SCREENING_CANDIDATE",
            CREATION_DATE: nowIso,
            TCA: new Date(tcaMs).toISOString(),
            MISS_DISTANCE_KM: missKm,
            RELATIVE_SPEED_KMS: Math.hypot(dv[0], dv[1], dv[2]),
            RELATIVE_POSITION_TEME_KM: dr,
            RELATIVE_VELOCITY_TEME_KMS: dv,
            RELATIVE_POSITION_RIC_KM: computeRic(s1.r, s1.v, dr),
            OBJECT1: {
              OBJECT_DESIGNATOR: primary.obj.NORAD_CAT_ID_STR,
              OBJECT_NAME: primary.obj.OBJECT_NAME,
              INTERNATIONAL_DESIGNATOR: primary.obj.OBJECT_ID,
              EPOCH: primary.obj.EPOCH,
              ELEMENT_AGE_DAYS: primary.obj.ELEMENT_AGE_DAYS,
              STALE_WARNING: primary.obj.STALE_WARNING,
            },
            OBJECT2: {
              OBJECT_DESIGNATOR: target.obj.NORAD_CAT_ID_STR,
              OBJECT_NAME: target.obj.OBJECT_NAME,
              INTERNATIONAL_DESIGNATOR: target.obj.OBJECT_ID,
              EPOCH: target.obj.EPOCH,
              ELEMENT_AGE_DAYS: target.obj.ELEMENT_AGE_DAYS,
              STALE_WARNING: target.obj.STALE_WARNING,
            },
            PROPAGATOR: "SGP4 (1-to-many Watchlist Worker)",
            SCREENING_THRESHOLD_KM: thresholdKm,
            INPUT_CATALOG_SHA256: "client-watchlist-screening",
            CONFIG_SHA256: "client-watchlist-screening",
          });
        }
      }
    }
  }

  candidates.sort((a, b) => a.MISS_DISTANCE_KM - b.MISS_DISTANCE_KM);
  return { candidates, pairsScreened, primaryCount: primaries.length };
}

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;

  if (msg.type === "init") {
    satList = new Array<WorkerSat>(msg.objects.length);
    activeMask = null;
    for (let i = 0; i < msg.objects.length; i++) {
      const obj = msg.objects[i];
      satList[i] = { obj, satrec: initSatrec(obj), id: obj.NORAD_CAT_ID_STR };
    }
    self.postMessage({ type: "ready", count: satList.length });
    return;
  }

  if (msg.type === "init_soa") {
    const soa = msg.soa;
    satList = new Array<WorkerSat>(soa.count);
    activeMask = null;
    for (let i = 0; i < soa.count; i++) {
      const obj = getCatalogObjectFromSoA(soa, i);
      satList[i] = { obj, satrec: initSatrec(obj), id: obj.NORAD_CAT_ID_STR };
    }
    self.postMessage({ type: "ready", count: satList.length });
    return;
  }

  if (msg.type === "sample_orbit_track") {
    const sat = satList.find((s) => s.id === msg.noradId);
    if (!sat || !sat.satrec) {
      self.postMessage({
        type: "orbit_track_result",
        requestKey: msg.requestKey,
        slot: msg.slot,
        buffer: new Float32Array(0).buffer,
      });
      return;
    }
    const pts = sampleOrbitTrack(
      sat.satrec,
      sat.obj.MEAN_MOTION,
      new Date(msg.simTimeMs),
      msg.samples,
      msg.frame,
    );
    (self as unknown as Worker).postMessage(
      {
        type: "orbit_track_result",
        requestKey: msg.requestKey,
        slot: msg.slot,
        buffer: pts.buffer,
      },
      [pts.buffer],
    );
    return;
  }

  if (msg.type === "set_mask") {
    activeMask = msg.mask;
    return;
  }

  if (msg.type === "propagate") {
    const count = satList.length;
    const neededBytes = count * 3 * 4;
    const positions =
      msg.recycleBuffer && msg.recycleBuffer.byteLength === neededBytes
        ? new Float32Array(msg.recycleBuffer)
        : new Float32Array(count * 3);
    const date = new Date(msg.simTimeMs);
    const gmst = satellite.gstime(date);
    const hiddenSet = msg.hiddenIds.length > 0 ? new Set(msg.hiddenIds) : null;
    const isEci = msg.frame === "eci";
    const mask = activeMask && activeMask.length === count ? activeMask : null;

    for (let i = 0; i < count; i++) {
      const sat = satList[i];
      if (!sat.satrec || (mask && mask[i] === 0) || (hiddenSet && hiddenSet.has(sat.id))) {
        positions[i * 3] = 1e6;
        positions[i * 3 + 1] = 1e6;
        positions[i * 3 + 2] = 1e6;
        continue;
      }

      const pv = satellite.propagate(sat.satrec, date);
      if (!pv || typeof pv.position === "boolean") {
        positions[i * 3] = 1e6;
        positions[i * 3 + 1] = 1e6;
        positions[i * 3 + 2] = 1e6;
        continue;
      }
      const p = pv.position;
      if (!Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.z)) {
        positions[i * 3] = 1e6;
        positions[i * 3 + 1] = 1e6;
        positions[i * 3 + 2] = 1e6;
        continue;
      }

      const vec = isEci ? p : satellite.eciToEcf(p, gmst);
      positions[i * 3] = vec.x / EARTH_RADIUS_KM;
      positions[i * 3 + 1] = vec.z / EARTH_RADIUS_KM;
      positions[i * 3 + 2] = -vec.y / EARTH_RADIUS_KM;
    }

    (self as unknown as Worker).postMessage(
      {
        type: "positions",
        simTimeMs: msg.simTimeMs,
        gmst,
        buffer: positions.buffer,
      },
      [positions.buffer],
    );
    return;
  }

  if (msg.type === "screen_tle") {
    try {
      const result = screenCustomTle(
        msg.name,
        msg.line1,
        msg.line2,
        msg.startMs,
        msg.durationHours,
        msg.thresholdKm,
      );
      self.postMessage({ type: "screen_tle_result", ...result });
    } catch (err) {
      self.postMessage({
        type: "screen_tle_error",
        error: err instanceof Error ? err.message : "Failed to screen TLE.",
      });
    }
    return;
  }

  if (msg.type === "screen_watchlist") {
    try {
      const result = screenWatchlist(
        msg.primaryIds,
        msg.startMs,
        msg.durationHours,
        msg.thresholdKm,
      );
      self.postMessage({ type: "screen_watchlist_result", ...result });
    } catch (err) {
      self.postMessage({
        type: "screen_watchlist_error",
        error: err instanceof Error ? err.message : "Failed to screen watchlist.",
      });
    }
  }
};
