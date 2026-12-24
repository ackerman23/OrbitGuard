import type { GroundStation, PassPrediction } from "../types";

export const CITY_PRESETS: GroundStation[] = [
  { id: "casablanca", name: "Casablanca, MA", latDeg: 33.5731, lonDeg: -7.5898, altM: 50 },
  { id: "rabat", name: "Rabat, MA", latDeg: 34.0209, lonDeg: -6.8416, altM: 75 },
  { id: "paris", name: "Paris, FR", latDeg: 48.8566, lonDeg: 2.3522, altM: 35 },
  { id: "london", name: "London, UK", latDeg: 51.5074, lonDeg: -0.1278, altM: 15 },
  { id: "new-york", name: "New York, US", latDeg: 40.7128, lonDeg: -74.006, altM: 10 },
  { id: "san-francisco", name: "San Francisco, US", latDeg: 37.7749, lonDeg: -122.4194, altM: 20 },
  { id: "cape-canaveral", name: "Cape Canaveral, US", latDeg: 28.3922, lonDeg: -80.6077, altM: 5 },
  { id: "kourou", name: "Kourou Spaceport, GF", latDeg: 5.236, lonDeg: -52.768, altM: 15 },
  { id: "svalbard", name: "Svalbard (KSAT), NO", latDeg: 78.2298, lonDeg: 15.4078, altM: 460 },
  { id: "tokyo", name: "Tokyo, JP", latDeg: 35.6762, lonDeg: 139.6503, altM: 40 },
  { id: "bengaluru", name: "Bengaluru, IN", latDeg: 12.9716, lonDeg: 77.5946, altM: 920 },
  { id: "cairo", name: "Cairo, EG", latDeg: 30.0444, lonDeg: 31.2357, altM: 23 },
  { id: "sydney", name: "Sydney, AU", latDeg: -33.8688, lonDeg: 151.2093, altM: 20 },
  { id: "sao-paulo", name: "São Paulo, BR", latDeg: -23.5505, lonDeg: -46.6333, altM: 760 },
];

const COMPASS_POINTS = [
  "N",
  "NNE",
  "NE",
  "ENE",
  "E",
  "ESE",
  "SE",
  "SSE",
  "S",
  "SSW",
  "SW",
  "WSW",
  "W",
  "WNW",
  "NW",
  "NNW",
];

export function azimuthToCompass(deg: number): string {
  const norm = ((deg % 360) + 360) % 360;
  const idx = Math.round(norm / 22.5) % 16;
  return COMPASS_POINTS[idx];
}

/**
 * Convert geodetic (latDeg, lonDeg) to Three.js ECEF coordinates on a sphere of radius `radius`.
 * Matches orbitMath.ts mapping: Three.js (x, y, z) = ECEF (X, Z, -Y).
 */
export function latLonToSceneEcef(
  latDeg: number,
  lonDeg: number,
  radius = 1.004,
): [number, number, number] {
  const lat = (latDeg * Math.PI) / 180;
  const lon = (lonDeg * Math.PI) / 180;
  const cosLat = Math.cos(lat);
  return [
    radius * cosLat * Math.cos(lon),
    radius * Math.sin(lat),
    -radius * cosLat * Math.sin(lon),
  ];
}

/**
 * Convert a normalized Three.js ECEF surface vector back to geodetic (latDeg, lonDeg).
 */
export function sceneEcefToLatLon(x: number, y: number, z: number): { latDeg: number; lonDeg: number } {
  const norm = Math.hypot(x, y, z) || 1;
  const nx = x / norm;
  const ny = Math.max(-1, Math.min(1, y / norm));
  const nz = z / norm;
  const latDeg = (Math.asin(ny) * 180) / Math.PI;
  const lonDeg = (Math.atan2(-nz, nx) * 180) / Math.PI;
  return { latDeg, lonDeg };
}

function csvCell(val: string | number | boolean): string {
  const s = String(val);
  if (s.includes(",") || s.includes('"') || s.includes("\n")) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function exportPassesToCsv(passes: PassPrediction[], station: GroundStation): string {
  const header = [
    "STATION",
    "LAT_DEG",
    "LON_DEG",
    "ALT_M",
    "SAT_NAME",
    "NORAD_ID",
    "REGIME",
    "AOS_UTC",
    "MAX_EL_UTC",
    "LOS_UTC",
    "DURATION_S",
    "MAX_ELEVATION_DEG",
    "AOS_AZ_DEG",
    "MAX_AZ_DEG",
    "LOS_AZ_DEG",
    "MIN_RANGE_KM",
    "MAX_RANGE_RATE_KMS",
    "MAX_DOPPLER_PPM",
    "DOPPLER_437MHZ_KHZ",
    "NAKED_EYE_VISIBLE",
    "SAT_SUNLIT",
    "OBSERVER_SUN_EL_DEG",
  ].join(",");

  const rows = passes.map((p) => {
    const doppler437Khz = (p.maxDopplerPpm * 437.0) / 1000.0;
    return [
      station.name,
      station.latDeg.toFixed(4),
      station.lonDeg.toFixed(4),
      Math.round(station.altM),
      p.satName,
      p.satId,
      p.regime,
      p.aosUtc,
      p.maxElUtc,
      p.losUtc,
      Math.round(p.durationSec),
      p.maxElevationDeg.toFixed(1),
      p.aosAzimuthDeg.toFixed(1),
      p.maxAzimuthDeg.toFixed(1),
      p.losAzimuthDeg.toFixed(1),
      p.minRangeKm.toFixed(1),
      p.maxRangeRateKms.toFixed(3),
      p.maxDopplerPpm.toFixed(2),
      doppler437Khz.toFixed(2),
      p.isVisibleNakedEye ? "YES" : "NO",
      p.satSunlitAtMax ? "YES" : "NO",
      p.observerSunElDeg.toFixed(1),
    ]
      .map(csvCell)
      .join(",");
  });

  return [header, ...rows].join("\n") + "\n";
}

function formatIcsUtc(ms: number): string {
  return new Date(ms).toISOString().replace(/[-:]/g, "").slice(0, 15) + "Z";
}

function escapeIcs(text: string): string {
  return text.replace(/\\/g, "\\\\").replace(/;/g, "\\;").replace(/,/g, "\\,").replace(/\n/g, "\\n");
}

export function exportPassesToIcs(passes: PassPrediction[], station: GroundStation): string {
  const stamp = formatIcsUtc(Date.now());
  const lines = [
    "BEGIN:VCALENDAR",
    "VERSION:2.0",
    "PRODID:-//OrbitGuard//Pass Predictor//EN",
    "CALSCALE:GREGORIAN",
    "METHOD:PUBLISH",
  ];

  for (const p of passes) {
    const visTag = p.isVisibleNakedEye ? " [Visible]" : "";
    const summary = `${p.satName} pass (${p.maxElevationDeg.toFixed(0)}° max)${visTag}`;
    const doppler437Khz = ((p.maxDopplerPpm * 437.0) / 1000.0).toFixed(2);
    const desc = [
      `Satellite: ${p.satName} (NORAD #${p.satId}, ${p.regime})`,
      `Station: ${station.name} (${station.latDeg.toFixed(3)}, ${station.lonDeg.toFixed(3)})`,
      `AOS: ${p.aosUtc} (Az ${p.aosAzimuthDeg.toFixed(0)}° ${azimuthToCompass(p.aosAzimuthDeg)})`,
      `MAX: ${p.maxElUtc} (El ${p.maxElevationDeg.toFixed(1)}°, Az ${p.maxAzimuthDeg.toFixed(0)}° ${azimuthToCompass(p.maxAzimuthDeg)}, Range ${p.minRangeKm.toFixed(0)} km)`,
      `LOS: ${p.losUtc} (Az ${p.losAzimuthDeg.toFixed(0)}° ${azimuthToCompass(p.losAzimuthDeg)})`,
      `Max Doppler: ±${Math.abs(p.maxDopplerPpm).toFixed(1)} ppm (±${Math.abs(Number(doppler437Khz)).toFixed(2)} kHz @ 437 MHz)`,
      `Naked-eye visible: ${p.isVisibleNakedEye ? "Yes (sunlit in dark sky)" : "No"}`,
      "Generated by OrbitGuard (non-operational SGP4 prediction).",
    ].join("\n");

    lines.push(
      "BEGIN:VEVENT",
      `UID:${p.satId}-${p.aosMs}@orbitguard`,
      `DTSTAMP:${stamp}`,
      `DTSTART:${formatIcsUtc(p.aosMs)}`,
      `DTEND:${formatIcsUtc(p.losMs)}`,
      `SUMMARY:${escapeIcs(summary)}`,
      `LOCATION:${escapeIcs(station.name)}`,
      `DESCRIPTION:${escapeIcs(desc)}`,
      "END:VEVENT",
    );
  }

  lines.push("END:VCALENDAR");
  return lines.join("\r\n") + "\r\n";
}

export function downloadTextFile(filename: string, content: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
