import type { CatalogObject } from "../types";

export type AltitudeBandId =
  | "vleo"
  | "iss"
  | "starlink"
  | "sso"
  | "leo-high"
  | "meo-gnss"
  | "geo"
  | "heo-other";

export interface AltitudeBandDef {
  id: AltitudeBandId;
  label: string;
  rangeLabel: string;
  shellHint: string;
  minKm: number;
  maxKm: number;
}

export const ALTITUDE_BANDS: AltitudeBandDef[] = [
  {
    id: "vleo",
    label: "Decay / VLEO",
    rangeLabel: "< 350 km",
    shellHint: "High drag & re-entry zone",
    minKm: 0,
    maxKm: 350,
  },
  {
    id: "iss",
    label: "Stations & Low LEO",
    rangeLabel: "350–480 km",
    shellHint: "ISS ~420 km · Tiangong ~390 km",
    minKm: 350,
    maxKm: 480,
  },
  {
    id: "starlink",
    label: "Mega-Constellation",
    rangeLabel: "480–620 km",
    shellHint: "550 km LEO shell",
    minKm: 480,
    maxKm: 620,
  },
  {
    id: "sso",
    label: "Sun-Synchronous EO",
    rangeLabel: "620–900 km",
    shellHint: "780 km SSO imaging & weather",
    minKm: 620,
    maxKm: 900,
  },
  {
    id: "leo-high",
    label: "Upper LEO",
    rangeLabel: "900–2,000 km",
    shellHint: "OneWeb ~1,200 km & legacy LEO",
    minKm: 900,
    maxKm: 2000,
  },
  {
    id: "meo-gnss",
    label: "MEO & GNSS",
    rangeLabel: "2,000–25,000 km",
    shellHint: "20,200 km GPS · Galileo · GLONASS",
    minKm: 2000,
    maxKm: 25000,
  },
  {
    id: "geo",
    label: "Geostationary Belt",
    rangeLabel: "34,000–37,500 km",
    shellHint: "35,786 km GEO ring",
    minKm: 34000,
    maxKm: 37500,
  },
  {
    id: "heo-other",
    label: "HEO & Transfer",
    rangeLabel: "Elliptical / Deep",
    shellHint: "GTO, Molniya, Tundra & high orbits",
    minKm: 25000,
    maxKm: Infinity,
  },
];

export function classifyAltitudeBand(obj: CatalogObject): AltitudeBandId {
  if (obj.ECCENTRICITY >= 0.25) return "heo-other";
  const meanAlt = 0.5 * (obj.PERIGEE_KM + obj.APOGEE_KM);
  if (meanAlt < 350) return "vleo";
  if (meanAlt < 480) return "iss";
  if (meanAlt < 620) return "starlink";
  if (meanAlt < 900) return "sso";
  if (meanAlt < 2000) return "leo-high";
  if (meanAlt < 25000) return "meo-gnss";
  if (meanAlt >= 34000 && meanAlt <= 37500) return "geo";
  return "heo-other";
}

export interface AltitudeHistogramBin {
  band: AltitudeBandDef;
  count: number;
  percent: number;
}

export function computeAltitudeHistogram(objects: CatalogObject[]): AltitudeHistogramBin[] {
  const counts = new Map<AltitudeBandId, number>();
  for (const band of ALTITUDE_BANDS) {
    counts.set(band.id, 0);
  }
  for (const obj of objects) {
    const id = classifyAltitudeBand(obj);
    counts.set(id, (counts.get(id) ?? 0) + 1);
  }
  const total = Math.max(1, objects.length);
  return ALTITUDE_BANDS.map((band) => {
    const count = counts.get(band.id) ?? 0;
    return {
      band,
      count,
      percent: (count / total) * 100,
    };
  });
}

export interface LaunchCluster {
  launchDesignator: string;
  sampleName: string;
  count: number;
  objects: CatalogObject[];
}

export function computeRecentLaunchClusters(objects: CatalogObject[]): {
  totalRecent: number;
  clusters: LaunchCluster[];
} {
  const recent = objects.filter((o) => o.GROUPS.includes("last-30-days"));
  const byDesignator = new Map<string, CatalogObject[]>();

  for (const obj of recent) {
    const m = /^(\d{4}-\d{3})/.exec(obj.OBJECT_ID.trim());
    const key = m ? m[1] : obj.OBJECT_ID.slice(0, 8) || "RECENT";
    const list = byDesignator.get(key);
    if (list) list.push(obj);
    else byDesignator.set(key, [obj]);
  }

  const clusters: LaunchCluster[] = Array.from(byDesignator.entries())
    .map(([launchDesignator, list]) => ({
      launchDesignator,
      sampleName: list[0].OBJECT_NAME,
      count: list.length,
      objects: list,
    }))
    .sort((a, b) => b.launchDesignator.localeCompare(a.launchDesignator) || b.count - a.count);

  return { totalRecent: recent.length, clusters };
}

export interface ReentryWatchEntry {
  obj: CatalogObject;
  perigeeKm: number;
  apogeeKm: number;
  bstar: number;
  estDropKmPerDay: number | null;
  highDrag: boolean;
}

const EARTH_RADIUS_KM = 6378.135;

export function isReentryWatchObject(obj: CatalogObject): boolean {
  return obj.PERIGEE_KM > 60 && obj.PERIGEE_KM < 350;
}

/**
 * Flag objects with perigee < 350 km and estimate daily semi-major-axis drop from MEAN_MOTION_DOT.
 * In OMM/TLE, MEAN_MOTION_DOT is n_dot / 2 (rev/day^2), so:
 *   da/dt = -(2/3) * a * (2 * MEAN_MOTION_DOT / n)  [km/day]
 */
export function computeReentryWatchlist(
  objects: CatalogObject[],
  limit = 40,
): ReentryWatchEntry[] {
  const list: ReentryWatchEntry[] = [];
  for (const obj of objects) {
    if (!isReentryWatchObject(obj)) continue;
    const meanAlt = 0.5 * (obj.PERIGEE_KM + obj.APOGEE_KM);
    const aKm = EARTH_RADIUS_KM + meanAlt;
    const nDotRevDay2 = 2 * obj.MEAN_MOTION_DOT;
    let estDropKmPerDay: number | null = null;
    if (obj.MEAN_MOTION > 1 && nDotRevDay2 > 1e-6) {
      const daPerDay = (2 / 3) * aKm * (nDotRevDay2 / obj.MEAN_MOTION);
      if (Number.isFinite(daPerDay) && daPerDay > 0.01 && daPerDay < 150) {
        estDropKmPerDay = daPerDay;
      }
    }
    const highDrag = Math.abs(obj.BSTAR) >= 1e-4 || (estDropKmPerDay !== null && estDropKmPerDay >= 0.5);
    list.push({
      obj,
      perigeeKm: obj.PERIGEE_KM,
      apogeeKm: obj.APOGEE_KM,
      bstar: obj.BSTAR,
      estDropKmPerDay,
      highDrag,
    });
  }

  list.sort((a, b) => a.perigeeKm - b.perigeeKm || Math.abs(b.bstar) - Math.abs(a.bstar));
  return list.slice(0, limit);
}
