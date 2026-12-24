import type { CatalogObject, SatcatRecord } from "../types";

interface SatcatMetaBundle {
  schema_version: string;
  generated_utc: string;
  count: number;
  records: Record<string, SatcatRecord>;
}

let cachedPromise: Promise<Record<string, SatcatRecord>> | null = null;
let cachedKey = "";

/**
 * Lazy-load satcat_meta.json once on first satellite click so initial page load stays fast.
 */
export function loadSatcatMeta(sha?: string): Promise<Record<string, SatcatRecord>> {
  const key = sha ?? "default";
  if (cachedPromise && cachedKey === key) {
    return cachedPromise;
  }
  cachedKey = key;
  const query = sha ? `?v=${sha.slice(0, 10)}` : "";
  cachedPromise = fetch(`./data/satcat_meta.json${query}`)
    .then(async (res) => {
      if (!res.ok) return {};
      const payload = (await res.json()) as SatcatMetaBundle;
      return payload.records ?? {};
    })
    .catch(() => ({}));
  return cachedPromise;
}

const OWNER_LABELS: Record<string, string> = {
  US: "United States",
  CIS: "Russia / CIS",
  PRC: "China",
  ESA: "European Space Agency",
  JPN: "Japan",
  IND: "India",
  FR: "France",
  GER: "Germany",
  UK: "United Kingdom",
  IT: "Italy",
  CA: "Canada",
  MA: "Morocco",
  UAE: "United Arab Emirates",
  KOR: "South Korea",
  BRA: "Brazil",
  AUS: "Australia",
  ESP: "Spain",
  SWE: "Sweden",
  NOR: "Norway",
  TUR: "Turkey",
  SAUD: "Saudi Arabia",
  EGYP: "Egypt",
  ISS: "International (ISS Partners)",
  EUMETSAT: "EUMETSAT",
  EUTE: "Eutelsat",
  SES: "SES (Luxembourg)",
  ITSO: "Intelsat",
  IM: "Inmarsat",
  GLOB: "Globalstar",
  ORB: "Orbcomm",
  O3B: "O3b Networks",
  EUME: "EUMETSAT",
  ARAB: "Arabsat",
  NATO: "NATO",
};

const OPS_STATUS_LABELS: Record<string, { label: string; tone: "ok" | "warn" | "muted" }> = {
  "+": { label: "Operational", tone: "ok" },
  P: { label: "Partially operational", tone: "warn" },
  B: { label: "Backup / Standby", tone: "ok" },
  S: { label: "Spare", tone: "muted" },
  X: { label: "Extended mission", tone: "ok" },
  "-": { label: "Non-operational", tone: "muted" },
  D: { label: "Decayed", tone: "warn" },
  "?": { label: "Status unknown", tone: "muted" },
};

const LAUNCH_SITE_LABELS: Record<string, string> = {
  AFETR: "Cape Canaveral, FL (US)",
  AFWTR: "Vandenberg SFB, CA (US)",
  KSC: "Kennedy Space Center, FL (US)",
  WLPIS: "Wallops Island, VA (US)",
  TYMSC: "Baikonur Cosmodrome (KZ)",
  PKMTR: "Plesetsk Cosmodrome (RU)",
  VOSTO: "Vostochny Cosmodrome (RU)",
  FRGUI: "Guiana Space Centre, Kourou (GF)",
  JSC: "Jiuquan Satellite Launch Center (CN)",
  XSC: "Xichang Satellite Launch Center (CN)",
  TSC: "Taiyuan Satellite Launch Center (CN)",
  WSC: "Wenchang Space Launch Site (CN)",
  SRILR: "Satish Dhawan Space Centre (IN)",
  TNSTA: "Tanegashima Space Center (JP)",
  RLLC: "Rocket Lab Launch Complex 1 (NZ)",
  SEAL: "Sea Launch (Odyssey)",
};

const OBJECT_TYPE_LABELS: Record<string, string> = {
  PAY: "Payload",
  "R/B": "Rocket Body",
  DEB: "Debris",
  UNK: "Unknown",
};

export interface MissionDossier {
  statusLabel: string;
  statusTone: "ok" | "warn" | "muted";
  objectTypeLabel: string;
  ownerLabel: string;
  launchDate: string | null;
  ageYears: number | null;
  launchSiteLabel: string | null;
  decayDate: string | null;
  rcsM2: number | null;
  category: string;
  missionSummary: string;
  designLifeLabel: string | null;
  links: {
    celestrak: string;
    n2yo: string;
    wikipedia: string;
  };
}

interface MissionRule {
  match: (upperName: string, obj: CatalogObject) => boolean;
  category: string;
  summary: string;
  designLife: string | null;
  wikiTitle?: string;
}

const MISSION_RULES: MissionRule[] = [
  {
    match: (n) => n.includes("ISS (ZARYA)") || n === "ISS",
    category: "Crewed Space Station",
    summary:
      "International orbital laboratory in LEO supporting microgravity research, Earth observation, and human spaceflight.",
    designLife: "30+ yr (planned deorbit ~2030)",
    wikiTitle: "International_Space_Station",
  },
  {
    match: (n) => n.includes("CSS (TIANHE)") || n.includes("TIANGONG") || n.includes("WENTIAN") || n.includes("MENGTIAN"),
    category: "Crewed Space Station",
    summary:
      "Chinese modular orbital space station operating in LEO for long-duration crewed missions and space science.",
    designLife: "10–15 yr",
    wikiTitle: "Tiangong_space_station",
  },
  {
    match: (n) => n.includes("HST") || n.includes("HUBBLE"),
    category: "Space Telescope",
    summary:
      "NASA/ESA optical, ultraviolet, and near-infrared space telescope observing deep space from LEO.",
    designLife: "15 yr (extended 35+ yr)",
    wikiTitle: "Hubble_Space_Telescope",
  },
  {
    match: (n) => n.includes("STARLINK"),
    category: "LEO Broadband Constellation",
    summary:
      "SpaceX low-Earth-orbit communications satellite delivering global high-throughput internet.",
    designLife: "~5 yr (active deorbit)",
    wikiTitle: "Starlink",
  },
  {
    match: (n) => n.includes("ONEWEB"),
    category: "LEO Broadband Constellation",
    summary:
      "Eutelsat OneWeb Ku-band LEO broadband satellite operating in near-polar orbital planes at ~1,200 km.",
    designLife: "5–7 yr",
    wikiTitle: "OneWeb_satellite_constellation",
  },
  {
    match: (n) => n.includes("IRIDIUM"),
    category: "LEO Mobile Communications",
    summary:
      "Cross-linked L-band LEO constellation providing global voice, IoT, and aviation/maritime telemetry.",
    designLife: "10–15 yr",
    wikiTitle: "Iridium_satellite_constellation",
  },
  {
    match: (n) => n.includes("GPS ") || n.includes("NAVSTAR"),
    category: "GNSS Navigation (GPS)",
    summary:
      "US Medium-Earth-Orbit positioning, navigation, and timing satellite broadcasting atomic clock signals.",
    designLife: "12–15 yr",
    wikiTitle: "Global_Positioning_System",
  },
  {
    match: (n) => n.includes("GALILEO") || n.includes("GSAT0"),
    category: "GNSS Navigation (Galileo)",
    summary:
      "European Union MEO navigation satellite providing high-accuracy civilian positioning and Search & Rescue.",
    designLife: "12 yr",
    wikiTitle: "Galileo_(satellite_navigation)",
  },
  {
    match: (n) => n.includes("GLONASS") || n.includes("COSMOS 2") && n.includes("GLONASS"),
    category: "GNSS Navigation (GLONASS)",
    summary:
      "Russian MEO global navigation satellite operating in three 64.8° inclined orbital planes.",
    designLife: "7–10 yr",
    wikiTitle: "GLONASS",
  },
  {
    match: (n) => n.includes("BEIDOU"),
    category: "GNSS Navigation (BeiDou)",
    summary:
      "Chinese navigation satellite providing regional and global positioning, timing, and short-message relay.",
    designLife: "10–12 yr",
    wikiTitle: "BeiDou",
  },
  {
    match: (n) => n.includes("SENTINEL"),
    category: "Earth Observation (Copernicus)",
    summary:
      "ESA Copernicus environmental monitoring mission carrying SAR radar or multispectral optical sensors.",
    designLife: "7 yr (consumables for 12 yr)",
    wikiTitle: "Copernicus_Programme",
  },
  {
    match: (n) => n.includes("LANDSAT"),
    category: "Earth Observation",
    summary:
      "USGS/NASA sun-synchronous optical and thermal imager continuing the longest spaceborne Earth land record.",
    designLife: "5–10 yr",
    wikiTitle: "Landsat_program",
  },
  {
    match: (n) => n.includes("MOHAMMED VI"),
    category: "Earth Observation",
    summary:
      "Moroccan high-resolution optical Earth-observation satellite in sun-synchronous LEO for mapping and land monitoring.",
    designLife: "5+ yr",
    wikiTitle: "Mohammed_VI-A",
  },
  {
    match: (n) => n.includes("NOAA") || n.includes("METOP") || n.includes("GOES") || n.includes("METEOSAT") || n.includes("HIMAWARI"),
    category: "Weather & Meteorology",
    summary:
      "Operational meteorological spacecraft monitoring cloud cover, atmospheric profiles, and severe weather.",
    designLife: "5–10 yr (LEO) / 10–15 yr (GEO)",
  },
  {
    match: (n) => n.includes("FLOCK") || n.includes("DOVE") || n.includes("SKYSAT") || n.includes("LEMUR"),
    category: "Commercial CubeSat / SmallSat",
    summary:
      "SmallSat constellation payload providing daily Earth imaging, AIS maritime tracking, or RF weather occultation.",
    designLife: "3–5 yr",
  },
  {
    match: (n) => n.includes("R/B") || n.includes("ROCKET") || n.includes("BREEZE") || n.includes("FREGAT") || n.includes("CENTAUR"),
    category: "Spent Rocket Body",
    summary:
      "Uncontrolled upper stage left in orbit after payload deployment; tracked primarily for conjunction screening.",
    designLife: null,
  },
  {
    match: (n) => n.includes("DEB"),
    category: "Orbital Debris",
    summary:
      "Cataloged fragmentation or mission-related debris object tracked by space surveillance sensors.",
    designLife: null,
  },
];

function estimateLaunchYearFromCospar(objectId: string): string | null {
  const m = /^(\d{4})-\d{3}/.exec(objectId.trim());
  return m ? m[1] : null;
}

export function buildSatelliteDossier(
  obj: CatalogObject,
  satcat: SatcatRecord | null,
): MissionDossier {
  const upper = obj.OBJECT_NAME.toUpperCase();
  const matchedRule = MISSION_RULES.find((r) => r.match(upper, obj));

  let category = matchedRule?.category ?? "Active Satellite";
  let missionSummary = matchedRule?.summary ?? "";
  let designLifeLabel = matchedRule?.designLife ?? null;

  if (!matchedRule) {
    if (satcat?.t === "R/B") {
      category = "Spent Rocket Body";
      missionSummary =
        "Uncontrolled launch-vehicle upper stage remaining in orbit after spacecraft separation.";
    } else if (satcat?.t === "DEB") {
      category = "Orbital Debris";
      missionSummary = "Tracked non-functional orbital debris fragment.";
    } else if (obj.REGIME === "GEO") {
      category = "GEO Communications / Relay";
      missionSummary =
        "Geostationary spacecraft matching Earth's rotation (~35,786 km) for continuous regional coverage.";
      designLifeLabel = "12–15 yr (typical GEO)";
    } else if (obj.REGIME === "MEO") {
      category = "MEO Navigation / Comms";
      missionSummary =
        "Medium-Earth-Orbit spacecraft typically used for GNSS navigation or medium-altitude broadband.";
      designLifeLabel = "10–12 yr (typical MEO)";
    } else if (obj.REGIME === "HEO") {
      category = "Highly Elliptical Orbit (HEO)";
      missionSummary =
        "Eccentric orbit (e.g., Molniya, Tundra, or GTO transfer) spending extended dwell time near apogee.";
      designLifeLabel = "7–15 yr (typical)";
    } else {
      category = "LEO Spacecraft";
      missionSummary =
        "Low-Earth-Orbit payload tracked via public CelesTrak General Perturbations (OMM) elements.";
      designLifeLabel = "3–7 yr (typical LEO)";
    }
  }

  const ops = satcat?.st ? OPS_STATUS_LABELS[satcat.st] : undefined;
  const statusLabel = satcat?.dd
    ? "Decayed"
    : ops
      ? ops.label
      : satcat?.t === "DEB" || satcat?.t === "R/B"
        ? "Defunct / Uncontrolled"
        : "In Orbit";
  const statusTone: "ok" | "warn" | "muted" = satcat?.dd
    ? "warn"
    : ops
      ? ops.tone
      : satcat?.t === "DEB" || satcat?.t === "R/B"
        ? "muted"
        : "ok";

  const launchDate = satcat?.ld ?? estimateLaunchYearFromCospar(obj.OBJECT_ID);
  let ageYears: number | null = null;
  if (satcat?.ld) {
    const endRef = satcat.dd ? Date.parse(satcat.dd) : Date.now();
    const startRef = Date.parse(satcat.ld);
    if (Number.isFinite(startRef) && Number.isFinite(endRef) && endRef >= startRef) {
      ageYears = (endRef - startRef) / (365.25 * 86_400_000);
    }
  }

  const ownerCode = satcat?.ow ?? "";
  const ownerLabel = ownerCode
    ? OWNER_LABELS[ownerCode]
      ? `${OWNER_LABELS[ownerCode]} (${ownerCode})`
      : ownerCode
    : "Not in SATCAT";

  const launchSiteLabel = satcat?.ls
    ? LAUNCH_SITE_LABELS[satcat.ls] ?? satcat.ls
    : null;

  const objectTypeLabel = satcat?.t
    ? OBJECT_TYPE_LABELS[satcat.t] ?? satcat.t
    : upper.includes("DEB")
      ? "Debris"
      : upper.includes("R/B")
        ? "Rocket Body"
        : "Payload";

  const cleanWikiQuery = obj.OBJECT_NAME.replace(/\s*\([^)]*\)\s*/g, " ").trim();
  const wikiUrl = matchedRule?.wikiTitle
    ? `https://en.wikipedia.org/wiki/${matchedRule.wikiTitle}`
    : `https://en.wikipedia.org/w/index.php?search=${encodeURIComponent(cleanWikiQuery)}&title=Special%3ASearch&go=Go`;

  return {
    statusLabel,
    statusTone,
    objectTypeLabel,
    ownerLabel,
    launchDate,
    ageYears,
    launchSiteLabel,
    decayDate: satcat?.dd ?? null,
    rcsM2: typeof satcat?.rcs === "number" ? satcat.rcs : null,
    category,
    missionSummary,
    designLifeLabel,
    links: {
      celestrak: `https://celestrak.org/satcat/table-satcat.php?CATNR=${encodeURIComponent(obj.NORAD_CAT_ID_STR)}`,
      n2yo: `https://www.n2yo.com/satellite/?s=${encodeURIComponent(obj.NORAD_CAT_ID_STR)}`,
      wikipedia: wikiUrl,
    },
  };
}
