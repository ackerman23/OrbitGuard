export interface CatalogObject {
  OBJECT_NAME: string;
  OBJECT_ID: string;
  EPOCH: string;
  MEAN_MOTION: number;
  ECCENTRICITY: number;
  INCLINATION: number;
  RA_OF_ASC_NODE: number;
  ARG_OF_PERICENTER: number;
  MEAN_ANOMALY: number;
  EPHEMERIS_TYPE: number;
  CLASSIFICATION_TYPE: string;
  NORAD_CAT_ID: number;
  NORAD_CAT_ID_STR: string;
  ELEMENT_SET_NO: number;
  REV_AT_EPOCH: number;
  BSTAR: number;
  MEAN_MOTION_DOT: number;
  MEAN_MOTION_DDOT: number;
  GROUPS: string[];
  PERIGEE_KM: number;
  APOGEE_KM: number;
  REGIME: "LEO" | "MEO" | "GEO" | "HEO";
  ELEMENT_AGE_DAYS: number;
  STALE_WARNING: boolean;
}

export interface WebCatalogBundle {
  schema_version: string;
  orbitguard_version: string;
  operational_status: string;
  generated_utc: string;
  source_groups: string[];
  catalog_sha256: string;
  record_count: number;
  stale_count: number;
  objects: CatalogObject[];
}

export interface ShardManifestEntry {
  regime: "LEO" | "MEO" | "GEO" | "HEO";
  path: string;
  count: number;
  bytes: number;
  sha256: string;
}

export interface ColumnarShardPayload {
  schema_version: string;
  regime: "LEO" | "MEO" | "GEO" | "HEO";
  generated_utc: string;
  count: number;
  columns: {
    OBJECT_NAME: string[];
    OBJECT_ID: string[];
    EPOCH: string[];
    MEAN_MOTION: number[];
    ECCENTRICITY: number[];
    INCLINATION: number[];
    RA_OF_ASC_NODE: number[];
    ARG_OF_PERICENTER: number[];
    MEAN_ANOMALY: number[];
    EPHEMERIS_TYPE: number[];
    CLASSIFICATION_TYPE: string[];
    NORAD_CAT_ID: number[];
    NORAD_CAT_ID_STR: string[];
    ELEMENT_SET_NO: number[];
    REV_AT_EPOCH: number[];
    BSTAR: number[];
    MEAN_MOTION_DOT: number[];
    MEAN_MOTION_DDOT: number[];
    GROUPS: string[][];
    PERIGEE_KM: number[];
    APOGEE_KM: number[];
    REGIME: ("LEO" | "MEO" | "GEO" | "HEO")[];
    ELEMENT_AGE_DAYS: number[];
    STALE_WARNING: boolean[];
  };
}

export interface WebBundleMeta {
  schema_version: string;
  orbitguard_version: string;
  operational_status: string;
  last_updated_utc: string;
  window_start_utc: string;
  window_end_utc: string;
  coarse_step_s: number;
  threshold_km: number;
  source_groups: string[];
  object_count: number;
  priority_object_count?: number;
  stale_count: number;
  candidate_count: number;
  catalog_sha256: string;
  config_sha256: string;
  shards?: ShardManifestEntry[];
  satcat_meta?: {
    path: string;
    count: number;
    bytes: number;
    sha256: string;
  };
}

export interface SatcatRecord {
  t?: string;
  st?: string;
  ow?: string;
  ld?: string;
  ls?: string;
  dd?: string;
  rcs?: number;
}

export interface ConjunctionObjectSummary {
  OBJECT_DESIGNATOR: string;
  OBJECT_NAME: string;
  INTERNATIONAL_DESIGNATOR: string;
  EPOCH?: string;
  ELEMENT_EPOCH?: string;
  ELEMENT_AGE_DAYS: number;
  STALE_WARNING: boolean;
  FRESHNESS_TIER?: "FRESH" | "MODERATE" | "AGING" | "STALE" | null;
  ESTIMATED_INTRACK_DRIFT_KM?: [number, number] | null;
  MANEUVER_FLAG?: boolean;
}

export interface ConjunctionCandidate {
  SCHEMA_VERSION: string;
  OPERATIONAL_STATUS: string;
  CREATION_DATE: string;
  TCA: string;
  MISS_DISTANCE_KM: number;
  RELATIVE_SPEED_KMS: number;
  REF_FRAME?: string;
  RELATIVE_POSITION_TEME_KM?: [number, number, number];
  RELATIVE_VELOCITY_TEME_KMS?: [number, number, number];
  RELATIVE_POSITION_RIC_KM: [number, number, number];
  RELATIVE_VELOCITY_RIC_KMS?: [number, number, number];
  COMBINED_INTRACK_DRIFT_KM?: [number, number] | null;
  MANEUVER_WARNING?: boolean;
  OBJECT1: ConjunctionObjectSummary;
  OBJECT2: ConjunctionObjectSummary;
  PROPAGATOR: string;
  SCREENING_THRESHOLD_KM: number;
  INPUT_CATALOG_SHA256: string;
  CONFIG_SHA256: string;
  HBR_KM?: number | null;
  COLLISION_PROBABILITY?: number | null;
  PC_MAX?: number | null;
  COVARIANCE_SOURCE?: string | null;
}

export interface ScreeningSummary {
  ORBITGUARD_VERSION: string;
  OPERATIONAL_STATUS: string;
  CANDIDATES_FOUND: number;
  OBJECTS_SCREENED: number;
  WALL_TIME_S: number;
}

export interface ConjunctionReportBundle {
  SUMMARY: ScreeningSummary;
  CANDIDATES: ConjunctionCandidate[];
}

export type OrbitFrame = "ecef" | "eci";

export interface LiveTelemetry {
  x: number;
  y: number;
  z: number;
  altitudeKm: number;
  speedKms: number;
  latitudeDeg: number;
  longitudeDeg: number;
}

export interface HoveredSatInfo {
  obj: CatalogObject;
  altitudeKm: number;
  screenX: number;
  screenY: number;
}

export interface DistancePoint {
  dtSeconds: number;
  distanceKm: number;
}

export interface OemStateRow {
  tMs: number;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
}

export interface ParsedOem {
  objectName: string;
  objectId: string;
  refFrame: string;
  startTimeMs: number;
  stopTimeMs: number;
  states: OemStateRow[];
}

export interface OemOverlayState {
  oem: ParsedOem;
  matchedSatId: string;
  matchedSatName: string;
}

export interface OemDivergenceTelemetry {
  inWindow: boolean;
  totalKm: number;
  radialKm: number;
  inTrackKm: number;
  crossTrackKm: number;
}

export interface GroundStation {
  id: string;
  name: string;
  latDeg: number;
  lonDeg: number;
  altM: number;
}

export interface PassPrediction {
  id: string;
  satId: string;
  satName: string;
  regime: "LEO" | "MEO" | "GEO" | "HEO";
  stationName: string;
  aosUtc: string;
  aosMs: number;
  maxElUtc: string;
  maxElMs: number;
  losUtc: string;
  losMs: number;
  durationSec: number;
  maxElevationDeg: number;
  aosAzimuthDeg: number;
  maxAzimuthDeg: number;
  losAzimuthDeg: number;
  minRangeKm: number;
  maxRangeRateKms: number;
  maxDopplerPpm: number;
  isVisibleNakedEye: boolean;
  observerSunElDeg: number;
  satSunlitAtMax: boolean;
}
