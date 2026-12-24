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

function extractXmlText(root: Element | Document, tag: string): string | undefined {
  const el = root.getElementsByTagName(tag)[0];
  return el?.textContent?.trim() || undefined;
}

function parseCdmXml(text: string): ParsedCdm {
  const doc = new DOMParser().parseFromString(text, "application/xml");
  if (doc.getElementsByTagName("parsererror").length > 0) {
    throw new Error("Invalid XML document in CDM file.");
  }
  const segments = Array.from(doc.getElementsByTagName("segment"));
  if (segments.length < 2) {
    throw new Error("CCSDS XML CDM must contain at least two <segment> blocks (OBJECT1 & OBJECT2).");
  }

  const readObj = (seg: Element, fallbackName: string): CdmObjectData => {
    const x = Number(extractXmlText(seg, "X") ?? NaN);
    const y = Number(extractXmlText(seg, "Y") ?? NaN);
    const z = Number(extractXmlText(seg, "Z") ?? NaN);
    const vx = Number(extractXmlText(seg, "X_DOT") ?? NaN);
    const vy = Number(extractXmlText(seg, "Y_DOT") ?? NaN);
    const vz = Number(extractXmlText(seg, "Z_DOT") ?? NaN);
    return {
      name: extractXmlText(seg, "OBJECT_NAME") ?? fallbackName,
      designator: extractXmlText(seg, "OBJECT_DESIGNATOR") ?? "00000",
      intlDesignator: extractXmlText(seg, "INTERNATIONAL_DESIGNATOR") ?? "N/A",
      operator: extractXmlText(seg, "OPERATOR_ORGANIZATION") ?? "Unknown",
      posKm: Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) ? [x, y, z] : null,
      velKms: Number.isFinite(vx) && Number.isFinite(vy) && Number.isFinite(vz) ? [vx, vy, vz] : null,
      covPosM2: [
        toMetersSq(extractXmlText(seg, "CR_R")),
        toMetersSq(extractXmlText(seg, "CT_R")),
        toMetersSq(extractXmlText(seg, "CT_T")),
        toMetersSq(extractXmlText(seg, "CN_R")),
        toMetersSq(extractXmlText(seg, "CN_T")),
        toMetersSq(extractXmlText(seg, "CN_N")),
      ],
      hasVelocityCov: Boolean(extractXmlText(seg, "CRDOT_RDOT")),
    };
  };

  const obj1 = readObj(segments[0], "OBJECT1");
  const obj2 = readObj(segments[1], "OBJECT2");
  const relPosRtnM: [number, number, number] = [
    toMeters(extractXmlText(doc, "RELATIVE_POSITION_R")) || 0,
    toMeters(extractXmlText(doc, "RELATIVE_POSITION_T")) || 0,
    toMeters(extractXmlText(doc, "RELATIVE_POSITION_N")) || 0,
  ];
  const relVelRtnMs: [number, number, number] = [
    toMetersPerSec(extractXmlText(doc, "RELATIVE_VELOCITY_R")) || 0,
    toMetersPerSec(extractXmlText(doc, "RELATIVE_VELOCITY_T")) || 0,
    toMetersPerSec(extractXmlText(doc, "RELATIVE_VELOCITY_N")) || 0,
  ];
  const missRaw = toMeters(extractXmlText(doc, "MISS_DISTANCE"));
  const missDistanceM = Number.isFinite(missRaw)
    ? missRaw
    : Math.hypot(relPosRtnM[0], relPosRtnM[1], relPosRtnM[2]);
  const speedRaw = toMetersPerSec(extractXmlText(doc, "RELATIVE_SPEED"));
  const relativeSpeedMs = Number.isFinite(speedRaw)
    ? speedRaw
    : Math.hypot(relVelRtnMs[0], relVelRtnMs[1], relVelRtnMs[2]);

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
export function parseCdm(rawText: string): ParsedCdm {
  const trimmed = rawText.trim();
  if (!trimmed) throw new Error("CDM input is empty.");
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
  const C = [
    [(c1[0] + c2[0]) * s2, (c1[1] + c2[1]) * s2, (c1[3] + c2[3]) * s2],
    [(c1[1] + c2[1]) * s2, (c1[2] + c2[2]) * s2, (c1[4] + c2[4]) * s2],
    [(c1[3] + c2[3]) * s2, (c1[4] + c2[4]) * s2, (c1[5] + c2[5]) * s2],
  ];

  // Orthonormal B-plane basis (u1, u2) perpendicular to relative velocity
  const v = cdm.relVelRtnMs;
  const vNorm = Math.hypot(v[0], v[1], v[2]);
  const w: [number, number, number] =
    vNorm > 1e-6 ? [v[0] / vNorm, v[1] / vNorm, v[2] / vNorm] : [0, 1, 0];
  const ref: [number, number, number] = Math.abs(w[0]) < 0.9 ? [1, 0, 0] : [0, 0, 1];
  const cross = (a: [number, number, number], b: [number, number, number]): [number, number, number] => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const norm = (a: [number, number, number]): [number, number, number] => {
    const m = Math.hypot(a[0], a[1], a[2]) || 1;
    return [a[0] / m, a[1] / m, a[2] / m];
  };
  const dot = (a: [number, number, number], b: [number, number, number]) =>
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const matVec = (a: [number, number, number]): [number, number, number] => [
    C[0][0] * a[0] + C[0][1] * a[1] + C[0][2] * a[2],
    C[1][0] * a[0] + C[1][1] * a[1] + C[1][2] * a[2],
    C[2][0] * a[0] + C[2][1] * a[1] + C[2][2] * a[2],
  ];

  const u1 = norm(cross(w, ref));
  const u2 = norm(cross(w, u1));

  // Projected 2D miss vector (m)
  const r = cdm.relPosRtnM;
  const x0 = dot(r, u1);
  const y0 = dot(r, u2);

  // Projected 2x2 B-plane covariance
  const Cu1 = matVec(u1);
  const Cu2 = matVec(u2);
  const a = Math.max(1e-6, dot(u1, Cu1));
  const b = dot(u1, Cu2);
  const d = Math.max(1e-6, dot(u2, Cu2));
  const det = a * d - b * b;
  if (det <= 1e-12) return 0;

  const invA = d / det;
  const invB = -b / det;
  const invD = a / det;
  const normFactor = 1 / (2 * Math.PI * Math.sqrt(det));

  // Polar midpoint quadrature over disk radius hbrM (8 radial x 24 angular cells)
  const nr = 8;
  const nTheta = 24;
  const dr = hbrM / nr;
  const dTheta = (2 * Math.PI) / nTheta;
  let integral = 0;

  for (let ir = 0; ir < nr; ir++) {
    const rad = (ir + 0.5) * dr;
    const weight = rad * dr * dTheta;
    for (let it = 0; it < nTheta; it++) {
      const th = (it + 0.5) * dTheta;
      const dx = x0 + rad * Math.cos(th);
      const dy = y0 + rad * Math.sin(th);
      const q = invA * dx * dx + 2 * invB * dx * dy + invD * dy * dy;
      if (q < 80) {
        integral += Math.exp(-0.5 * q) * weight;
      }
    }
  }

  return Math.min(1, Math.max(0, normFactor * integral));
}

export function buildHbrSensitivity(cdm: ParsedCdm, covScale = 1.0): PcSensitivityPoint[] {
  const hbrs = [2, 5, 10, 15, 20, 30, 40, 50];
  return hbrs.map((hbr) => ({ x: hbr, pc: computeCdmPc(cdm, hbr, covScale) }));
}

export function buildCovScaleSensitivity(cdm: ParsedCdm, hbrM: number): PcSensitivityPoint[] {
  const scales = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0];
  return scales.map((s) => ({ x: s, pc: computeCdmPc(cdm, hbrM, s) }));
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
