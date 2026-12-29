import { computePc2d3x3 } from "./bplanePc";

export const MAX_CDM_BYTES = 5 * 1024 * 1024; // 5 MiB safety cap
export const MAX_CDM_LINES = 50_000;

export interface CdmObjectData {
  name: string;
  designator: string;
  intlDesignator: string;
  operator: string;
  /** Position in km (if present) */
  posKm: [number, number, number] | null;
  /** Velocity in km/s (if present) */
  velKms: [number, number, number] | null;
  /** Lower-triangular 3x3 RTN position covariance in m^2: [CR_R, CT_R, CT_T, CN_R, CN_T, CN_N] */
  covPosM2: [number, number, number, number, number, number];
  /** Whether full 6x6 RTN covariance terms were present */
  hasVelocityCov: boolean;
}

export interface ParsedCdm {
  messageId: string;
  originator: string;
  creationDate: string;
  tca: string;
  missDistanceM: number;
  relativeSpeedMs: number;
  /** Optional CDM-provided collision probability (COLLISION_PROBABILITY) */
  cdmPc?: number | null;
  /** Relative position in RTN (RIC) in meters */
  relPosRtnM: [number, number, number];
  /** Relative velocity in RTN (RIC) in m/s */
  relVelRtnMs: [number, number, number];
  object1: CdmObjectData;
  object2: CdmObjectData;
  /** Combined 1-sigma RTN position uncertainties in meters (sqrt of diagonal of C1 + C2) */
  combinedSigmaRtnM: [number, number, number];
}

export interface PcSensitivityPoint {
  x: number;
  pc: number;
}

function parseNumericWithUnit(raw: string): { value: number; unit: string } {
  const m = /^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(?:\[([^\]]+)\])?/.exec(raw.trim());
  if (!m) return { value: NaN, unit: "" };
  return { value: Number(m[1]), unit: (m[2] ?? "").trim().toLowerCase() };
}

function toMeters(raw: string | undefined, defaultUnit: "m" | "km" = "m"): number {
  if (!raw) return NaN;
  const { value, unit } = parseNumericWithUnit(raw);
  if (!Number.isFinite(value)) return NaN;
  const u = unit || defaultUnit;
  return u === "km" ? value * 1000 : value;
}

function toMetersPerSec(raw: string | undefined, defaultUnit: "m/s" | "km/s" = "m/s"): number {
  if (!raw) return NaN;
  const { value, unit } = parseNumericWithUnit(raw);
  if (!Number.isFinite(value)) return NaN;
  const u = unit || defaultUnit;
  return u === "km/s" ? value * 1000 : value;
}

function toMetersSq(raw: string | undefined): number {
  if (!raw) return 0;
  const { value, unit } = parseNumericWithUnit(raw);
  if (!Number.isFinite(value)) return 0;
  return unit.includes("km") ? value * 1e6 : value;
}

function parseOptionalNumber(raw: string | undefined): number | null {
  if (!raw) return null;
  const { value } = parseNumericWithUnit(raw);
  return Number.isFinite(value) ? value : null;
}

interface XmlElementLike {
  textContent: string | null;
  getAttribute(name: string): string | null;
  getElementsByTagName(tag: string): ArrayLike<XmlElementLike>;
}

function makeXmlNodeFallback(xml: string, attrStr = ""): XmlElementLike {
  return {
    textContent: xml,
    getAttribute(name: string): string | null {
      const m = new RegExp(`(?:^|\\s)${name}\\s*=\\s*(?:"([^"]*)"|'([^']*)')`, "i").exec(attrStr);
      return m ? (m[1] ?? m[2] ?? null) : null;
    },
    getElementsByTagName(tag: string): XmlElementLike[] {
      const escaped = tag.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const re = new RegExp(`<${escaped}(?:\\s+([^>]*))?>([\\s\\S]*?)<\\/${escaped}>`, "g");
      const out: XmlElementLike[] = [];
      let match: RegExpExecArray | null;
      while ((match = re.exec(xml)) !== null) {
        out.push(makeXmlNodeFallback(match[2], match[1] ?? ""));
      }
      return out;
    },
  };
}

function parseXmlDocument(text: string): XmlElementLike {
  if (typeof DOMParser !== "undefined") {
    const doc = new DOMParser().parseFromString(text, "application/xml");
    if (doc.getElementsByTagName("parsererror").length > 0) {
      throw new Error("Invalid XML document in CDM file.");
    }
    return doc as unknown as XmlElementLike;
  }
  return makeXmlNodeFallback(text);
}

function extractXmlText(root: XmlElementLike, tag: string): string | undefined {
  const el = root.getElementsByTagName(tag)[0];
  return el?.textContent?.trim() || undefined;
}

function extractXmlWithUnits(root: XmlElementLike, tag: string): string | undefined {
  const el = root.getElementsByTagName(tag)[0];
  const text = el?.textContent?.trim();
  if (!text) return undefined;
  const units = el.getAttribute("units")?.trim();
  return units ? `${text} [${units}]` : text;
}

function parseCdmXml(text: string): ParsedCdm {
  const doc = parseXmlDocument(text);
  const segments = Array.from(doc.getElementsByTagName("segment"));
  if (segments.length < 2) {
    throw new Error("CCSDS XML CDM must contain at least two <segment> blocks (OBJECT1 & OBJECT2).");
  }

  const readObj = (seg: XmlElementLike, fallbackName: string): CdmObjectData => {
    const x = toMeters(extractXmlWithUnits(seg, "X"), "km") / 1000;
    const y = toMeters(extractXmlWithUnits(seg, "Y"), "km") / 1000;
    const z = toMeters(extractXmlWithUnits(seg, "Z"), "km") / 1000;
    const vx = toMetersPerSec(extractXmlWithUnits(seg, "X_DOT"), "km/s") / 1000;
    const vy = toMetersPerSec(extractXmlWithUnits(seg, "Y_DOT"), "km/s") / 1000;
    const vz = toMetersPerSec(extractXmlWithUnits(seg, "Z_DOT"), "km/s") / 1000;
    return {
      name: extractXmlText(seg, "OBJECT_NAME") ?? fallbackName,
      designator: extractXmlText(seg, "OBJECT_DESIGNATOR") ?? "00000",
      intlDesignator: extractXmlText(seg, "INTERNATIONAL_DESIGNATOR") ?? "N/A",
      operator: extractXmlText(seg, "OPERATOR_ORGANIZATION") ?? "Unknown",
      posKm: Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) ? [x, y, z] : null,
      velKms: Number.isFinite(vx) && Number.isFinite(vy) && Number.isFinite(vz) ? [vx, vy, vz] : null,
      covPosM2: [
        toMetersSq(extractXmlWithUnits(seg, "CR_R")),
        toMetersSq(extractXmlWithUnits(seg, "CT_R")),
        toMetersSq(extractXmlWithUnits(seg, "CT_T")),
        toMetersSq(extractXmlWithUnits(seg, "CN_R")),
        toMetersSq(extractXmlWithUnits(seg, "CN_T")),
        toMetersSq(extractXmlWithUnits(seg, "CN_N")),
      ],
      hasVelocityCov: Boolean(extractXmlText(seg, "CRDOT_RDOT")),
    };
  };

  const obj1 = readObj(segments[0], "OBJECT1");
  const obj2 = readObj(segments[1], "OBJECT2");
  const relPosRtnM: [number, number, number] = [
    toMeters(extractXmlWithUnits(doc, "RELATIVE_POSITION_R")) || 0,
    toMeters(extractXmlWithUnits(doc, "RELATIVE_POSITION_T")) || 0,
    toMeters(extractXmlWithUnits(doc, "RELATIVE_POSITION_N")) || 0,
  ];
  const relVelRtnMs: [number, number, number] = [
    toMetersPerSec(extractXmlWithUnits(doc, "RELATIVE_VELOCITY_R")) || 0,
    toMetersPerSec(extractXmlWithUnits(doc, "RELATIVE_VELOCITY_T")) || 0,
    toMetersPerSec(extractXmlWithUnits(doc, "RELATIVE_VELOCITY_N")) || 0,
  ];
  const missRaw = toMeters(extractXmlWithUnits(doc, "MISS_DISTANCE"));
  const missDistanceM = Number.isFinite(missRaw)
    ? missRaw
    : Math.hypot(relPosRtnM[0], relPosRtnM[1], relPosRtnM[2]);
  const speedRaw = toMetersPerSec(extractXmlWithUnits(doc, "RELATIVE_SPEED"));
  const relativeSpeedMs = Number.isFinite(speedRaw)
    ? speedRaw
    : Math.hypot(relVelRtnMs[0], relVelRtnMs[1], relVelRtnMs[2]);
  const cdmPc = parseOptionalNumber(extractXmlText(doc, "COLLISION_PROBABILITY"));

  const combinedSigmaRtnM: [number, number, number] = [
    Math.sqrt(Math.max(1, obj1.covPosM2[0] + obj2.covPosM2[0])),
    Math.sqrt(Math.max(1, obj1.covPosM2[2] + obj2.covPosM2[2])),
    Math.sqrt(Math.max(1, obj1.covPosM2[5] + obj2.covPosM2[5])),
  ];

  const tca = extractXmlText(doc, "TCA") ?? "";
  if (!tca) throw new Error("Missing TCA field in CDM.");

  return {
    messageId: extractXmlText(doc, "MESSAGE_ID") ?? "CDM-XML",
    originator: extractXmlText(doc, "ORIGINATOR") ?? "Unknown",
    creationDate: extractXmlText(doc, "CREATION_DATE") ?? "",
    tca,
    missDistanceM,
    relativeSpeedMs,
    cdmPc,
    relPosRtnM,
    relVelRtnMs,
    object1: obj1,
    object2: obj2,
    combinedSigmaRtnM,
  };
}

function parseCdmKvn(text: string): ParsedCdm {
  const header: Record<string, string> = {};
  const objMaps: [Record<string, string>, Record<string, string>] = [{}, {}];
  let currentObj = -1;

  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("COMMENT")) continue;
    const eq = line.indexOf("=");
    if (eq === -1) continue;
    const key = line.slice(0, eq).trim().toUpperCase();
    const val = line.slice(eq + 1).trim();

    if (key === "OBJECT") {
      if (val.toUpperCase() === "OBJECT1") currentObj = 0;
      else if (val.toUpperCase() === "OBJECT2") currentObj = 1;
      continue;
    }

    if (currentObj === -1) {
      header[key] = val;
    } else {
      objMaps[currentObj][key] = val;
    }
  }

  const readObj = (m: Record<string, string>, fallbackName: string): CdmObjectData => {
    const x = parseNumericWithUnit(m.X ?? "").value;
    const y = parseNumericWithUnit(m.Y ?? "").value;
    const z = parseNumericWithUnit(m.Z ?? "").value;
    const vx = parseNumericWithUnit(m.X_DOT ?? "").value;
    const vy = parseNumericWithUnit(m.Y_DOT ?? "").value;
    const vz = parseNumericWithUnit(m.Z_DOT ?? "").value;
    return {
      name: m.OBJECT_NAME || fallbackName,
      designator: m.OBJECT_DESIGNATOR || "00000",
      intlDesignator: m.INTERNATIONAL_DESIGNATOR || "N/A",
      operator: m.OPERATOR_ORGANIZATION || "Unknown",
      posKm: Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) ? [x, y, z] : null,
      velKms: Number.isFinite(vx) && Number.isFinite(vy) && Number.isFinite(vz) ? [vx, vy, vz] : null,
      covPosM2: [
        toMetersSq(m.CR_R),
        toMetersSq(m.CT_R),
        toMetersSq(m.CT_T),
        toMetersSq(m.CN_R),
        toMetersSq(m.CN_T),
        toMetersSq(m.CN_N),
      ],
      hasVelocityCov: Boolean(m.CRDOT_RDOT),
    };
  };

  const tca = header.TCA ?? "";
  if (!tca) {
    throw new Error("Could not find TCA in CDM KVN file. Check CCSDS 508.0-B-1 formatting.");
  }

  const obj1 = readObj(objMaps[0], "OBJECT1");
  const obj2 = readObj(objMaps[1], "OBJECT2");
  const relPosRtnM: [number, number, number] = [
    toMeters(header.RELATIVE_POSITION_R) || 0,
    toMeters(header.RELATIVE_POSITION_T) || 0,
    toMeters(header.RELATIVE_POSITION_N) || 0,
  ];
  const relVelRtnMs: [number, number, number] = [
    toMetersPerSec(header.RELATIVE_VELOCITY_R) || 0,
    toMetersPerSec(header.RELATIVE_VELOCITY_T) || 0,
    toMetersPerSec(header.RELATIVE_VELOCITY_N) || 0,
  ];
  const missRaw = toMeters(header.MISS_DISTANCE);
  const missDistanceM = Number.isFinite(missRaw)
    ? missRaw
    : Math.hypot(relPosRtnM[0], relPosRtnM[1], relPosRtnM[2]);
  const speedRaw = toMetersPerSec(header.RELATIVE_SPEED);
  const relativeSpeedMs = Number.isFinite(speedRaw)
    ? speedRaw
    : Math.hypot(relVelRtnMs[0], relVelRtnMs[1], relVelRtnMs[2]);
  const cdmPc = parseOptionalNumber(header.COLLISION_PROBABILITY);

  const combinedSigmaRtnM: [number, number, number] = [
    Math.sqrt(Math.max(1, obj1.covPosM2[0] + obj2.covPosM2[0])),
    Math.sqrt(Math.max(1, obj1.covPosM2[2] + obj2.covPosM2[2])),
    Math.sqrt(Math.max(1, obj1.covPosM2[5] + obj2.covPosM2[5])),
  ];

  return {
    messageId: header.MESSAGE_ID || "CDM-KVN",
    originator: header.ORIGINATOR || "Unknown",
    creationDate: header.CREATION_DATE || "",
    tca,
    missDistanceM,
    relativeSpeedMs,
    cdmPc,
    relPosRtnM,
    relVelRtnMs,
    object1: obj1,
    object2: obj2,
    combinedSigmaRtnM,
  };
}

/**
 * Parse a CCSDS 508.0-B-1 CDM in either KVN or XML format (100% client-side).
 */
export function parseCdm(
  rawText: string,
  limits: { maxBytes?: number; maxLines?: number } = {},
): ParsedCdm {
  const maxBytes = limits.maxBytes ?? MAX_CDM_BYTES;
  const maxLines = limits.maxLines ?? MAX_CDM_LINES;
  if (rawText.length > maxBytes) {
    throw new Error(`CDM input exceeds size limit of ${maxBytes} characters.`);
  }
  const trimmed = rawText.trim();
  if (!trimmed) throw new Error("CDM input is empty.");
  if (trimmed.split(/\r?\n/).length > maxLines) {
    throw new Error(`CDM input exceeds line limit of ${maxLines} lines.`);
  }
  if (trimmed.startsWith("<")) {
    return parseCdmXml(trimmed);
  }
  return parseCdmKvn(trimmed);
}

/**
 * Project combined 3x3 RTN covariance onto the 2D encounter B-plane and integrate
 * Foster/Alfano 2D Gaussian collision probability over circular hard-body radius `hbrM`.
 */
export function computeCdmPc(cdm: ParsedCdm, hbrM: number, covScale = 1.0): number {
  const s2 = covScale * covScale;
  const c1 = cdm.object1.covPosM2;
  const c2 = cdm.object2.covPosM2;

  // Symmetric 3x3 combined RTN covariance (m^2)
  const C: [[number, number, number], [number, number, number], [number, number, number]] = [
    [(c1[0] + c2[0]) * s2, (c1[1] + c2[1]) * s2, (c1[3] + c2[3]) * s2],
    [(c1[1] + c2[1]) * s2, (c1[2] + c2[2]) * s2, (c1[4] + c2[4]) * s2],
    [(c1[3] + c2[3]) * s2, (c1[4] + c2[4]) * s2, (c1[5] + c2[5]) * s2],
  ];

  return computePc2d3x3(cdm.relPosRtnM, cdm.relVelRtnMs, C, hbrM);
}

export function buildHbrSensitivity(cdm: ParsedCdm, covScale = 1.0): PcSensitivityPoint[] {
  const hbrs = [2, 5, 10, 15, 20, 30, 40, 50];
  return hbrs.map((hbr) => ({ x: hbr, pc: computeCdmPc(cdm, hbr, covScale) }));
}

export function buildCovScaleSensitivity(cdm: ParsedCdm, hbrM: number): PcSensitivityPoint[] {
  const scales = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0];
  return scales.map((s) => ({ x: s, pc: computeCdmPc(cdm, hbrM, s) }));
}

export type RiskTier = "GREEN" | "AMBER" | "RED";
export type TrendClass =
  | "CONVERGING_THREAT"
  | "DILUTING_FALSE_ALARM"
  | "STABLE"
  | "INSUFFICIENT_DATA";

export interface CdmSequencePoint {
  cdm: ParsedCdm;
  creationEpochMs: number;
  tcaEpochMs: number;
  pc: number;
  missDistanceM: number;
  sigmaNormM: number;
  covTraceM2: number;
  mahalanobis: number | null;
  tier: RiskTier;
}

export interface CdmEventSequence {
  eventId: string;
  object1Name: string;
  object1Designator: string;
  object2Name: string;
  object2Designator: string;
  currentTier: RiskTier;
  trend: TrendClass;
  trendSummary: string;
  points: CdmSequencePoint[];
}

function parseIsoUtcMs(iso: string): number {
  const cleaned = iso.trim();
  const normalized = /([zZ]|[+-]\d{2}:\d{2})$/.test(cleaned) ? cleaned : `${cleaned}Z`;
  const ms = Date.parse(normalized);
  return Number.isFinite(ms) ? ms : 0;
}

/** Deterministic CONJUNCTION_EVENT_ID matching Python's orbitguard.events.conjunction_event_id. */
export function computeEventId(cdm: ParsedCdm, bucketSeconds = 600): string {
  const a = cdm.object1.designator.trim().toUpperCase();
  const b = cdm.object2.designator.trim().toUpperCase();
  const [lo, hi] = a <= b ? [a, b] : [b, a];
  const tcaSec = parseIsoUtcMs(cdm.tca) / 1000;
  const bucketMs = Math.round(tcaSec / bucketSeconds) * bucketSeconds * 1000;
  const d = new Date(bucketMs);
  const pad2 = (n: number) => String(n).padStart(2, "0");
  const stamp =
    `${d.getUTCFullYear()}${pad2(d.getUTCMonth() + 1)}${pad2(d.getUTCDate())}` +
    `T${pad2(d.getUTCHours())}${pad2(d.getUTCMinutes())}Z`;
  return `OG-EVT-${lo}-${hi}-${stamp}`;
}

function classifyPcTier(pc: number, prevTier: RiskTier | null): RiskTier {
  const raw: RiskTier = pc >= 1e-4 ? "RED" : pc >= 1e-5 ? "AMBER" : "GREEN";
  if (prevTier === "RED" && raw !== "RED" && pc >= 5e-5) return "RED";
  if (prevTier === "AMBER" && raw === "GREEN" && pc >= 5e-6) return "AMBER";
  return raw;
}

function approxMahalanobis(cdm: ParsedCdm, covScale: number): number | null {
  const s = cdm.combinedSigmaRtnM;
  const r = cdm.relPosRtnM;
  const scale = Math.max(1e-6, covScale);
  const v =
    (r[0] / (s[0] * scale)) ** 2 +
    (r[1] / (s[1] * scale)) ** 2 +
    (r[2] / (s[2] * scale)) ** 2;
  return Number.isFinite(v) ? Math.sqrt(Math.max(0, v)) : null;
}

/** Group multiple parsed CDMs into per-event evolution sequences. */
export function groupCdmSequences(
  cdms: ParsedCdm[],
  hbrM: number,
  covScale = 1.0,
  tcaToleranceMs = 300_000,
): CdmEventSequence[] {
  const sorted = [...cdms].sort(
    (a, b) => parseIsoUtcMs(a.creationDate) - parseIsoUtcMs(b.creationDate),
  );
  const clusters: { eventId: string; pairKey: string; latestTcaMs: number; items: ParsedCdm[] }[] =
    [];

  for (const cdm of sorted) {
    const a = cdm.object1.designator.trim().toUpperCase();
    const b = cdm.object2.designator.trim().toUpperCase();
    const pairKey = a <= b ? `${a}::${b}` : `${b}::${a}`;
    const tcaMs = parseIsoUtcMs(cdm.tca);
    const match = clusters.find(
      (c) => c.pairKey === pairKey && Math.abs(tcaMs - c.latestTcaMs) <= tcaToleranceMs,
    );
    if (match) {
      match.items.push(cdm);
      match.latestTcaMs = tcaMs;
    } else {
      clusters.push({
        eventId: computeEventId(cdm),
        pairKey,
        latestTcaMs: tcaMs,
        items: [cdm],
      });
    }
  }

  return clusters.map((cluster) => {
    let prevTier: RiskTier | null = null;
    const points: CdmSequencePoint[] = cluster.items.map((cdm) => {
      const pc = computeCdmPc(cdm, hbrM, covScale);
      const tier = classifyPcTier(pc, prevTier);
      prevTier = tier;
      const s = cdm.combinedSigmaRtnM;
      const covTraceM2 = (s[0] ** 2 + s[1] ** 2 + s[2] ** 2) * covScale * covScale;
      return {
        cdm,
        creationEpochMs: parseIsoUtcMs(cdm.creationDate),
        tcaEpochMs: parseIsoUtcMs(cdm.tca),
        pc,
        missDistanceM: cdm.missDistanceM,
        sigmaNormM: Math.sqrt(covTraceM2),
        covTraceM2,
        mahalanobis: approxMahalanobis(cdm, covScale),
        tier,
      };
    });

    let trend: TrendClass = "INSUFFICIENT_DATA";
    let trendSummary = "Single CDM; load 2+ CDMs for the same event to track evolution.";
    if (points.length >= 2) {
      const first = points[0];
      const last = points[points.length - 1];
      const pcRatio = last.pc / Math.max(first.pc, 1e-15);
      const covRatio = last.covTraceM2 / Math.max(first.covTraceM2, 1e-6);
      const missDelta = last.missDistanceM - first.missDistanceM;

      if (
        (pcRatio >= 1.5 && last.pc >= 1e-6) ||
        (missDelta < -0.15 * Math.max(first.missDistanceM, 1) && last.tier !== "GREEN")
      ) {
        trend = "CONVERGING_THREAT";
      } else if (pcRatio <= 0.5 || missDelta > 0.25 * Math.max(first.missDistanceM, 1)) {
        trend = "DILUTING_FALSE_ALARM";
      } else {
        trend = "STABLE";
      }
      trendSummary =
        `Miss ${first.missDistanceM.toFixed(0)} m -> ${last.missDistanceM.toFixed(0)} m | ` +
        `1σ ${first.sigmaNormM.toFixed(0)} m -> ${last.sigmaNormM.toFixed(0)} m ` +
        `(${(covRatio * 100).toFixed(0)}% var) | Pc ${pcRatio.toFixed(2)}x`;
    }

    const latest = points[points.length - 1];
    return {
      eventId: cluster.eventId,
      object1Name: latest.cdm.object1.name,
      object1Designator: latest.cdm.object1.designator,
      object2Name: latest.cdm.object2.name,
      object2Designator: latest.cdm.object2.designator,
      currentTier: latest.tier,
      trend,
      trendSummary,
      points,
    };
  });
}

export const SAMPLE_CCSDS_CDM_KVN = `CCSDS_CDM_VERS = 1.0
CREATION_DATE = 2026-12-24T12:00:00.000
ORIGINATOR = ORBITGUARD-DEMO
MESSAGE_ID = OG-CDM-2026-1224-001
TCA = 2026-12-25T04:18:42.310
MISS_DISTANCE = 412.6 [m]
RELATIVE_SPEED = 14280.4 [m/s]
RELATIVE_POSITION_R = -94.2 [m]
RELATIVE_POSITION_T = 188.5 [m]
RELATIVE_POSITION_N = 354.7 [m]
RELATIVE_VELOCITY_R = 112.4 [m/s]
RELATIVE_VELOCITY_T = -13910.2 [m/s]
RELATIVE_VELOCITY_N = 3228.6 [m/s]

OBJECT = OBJECT1
OBJECT_DESIGNATOR = 25544
CATALOG_NAME = SATCAT
OBJECT_NAME = ISS (ZARYA)
INTERNATIONAL_DESIGNATOR = 1998-067A
OBJECT_TYPE = PAYLOAD
OPERATOR_ORGANIZATION = NASA
EPHEMERIS_NAME = EPHEMERIS_ISS
COVARIANCE_METHOD = CALCULATED
MANEUVERABLE = YES
REF_FRAME = EME2000
X = 4120.145 [km]
Y = -3912.620 [km]
Z = 3741.882 [km]
X_DOT = 4.9124 [km/s]
Y_DOT = 5.4218 [km/s]
Z_DOT = 2.0112 [km/s]
CR_R = 14400.0 [m**2]
CT_R = -3200.0 [m**2]
CT_T = 160000.0 [m**2]
CN_R = 850.0 [m**2]
CN_T = -2100.0 [m**2]
CN_N = 22500.0 [m**2]
CRDOT_RDOT = 0.042 [m**2/s**2]

OBJECT = OBJECT2
OBJECT_DESIGNATOR = 49863
CATALOG_NAME = SATCAT
OBJECT_NAME = COSMOS 1408 DEB
INTERNATIONAL_DESIGNATOR = 1982-092AN
OBJECT_TYPE = DEBRIS
OPERATOR_ORGANIZATION = NONE
EPHEMERIS_NAME = NONE
COVARIANCE_METHOD = CALCULATED
MANEUVERABLE = NO
REF_FRAME = EME2000
X = 4120.239 [km]
Y = -3912.808 [km]
Z = 3742.237 [km]
X_DOT = -5.8104 [km/s]
Y_DOT = -4.2102 [km/s]
Z_DOT = 4.9012 [km/s]
CR_R = 48400.0 [m**2]
CT_R = 9600.0 [m**2]
CT_T = 490000.0 [m**2]
CN_R = -1800.0 [m**2]
CN_T = 6400.0 [m**2]
CN_N = 62500.0 [m**2]
CRDOT_RDOT = 0.185 [m**2/s**2]
`;
