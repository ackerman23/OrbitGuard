import type { CatalogObject, ColumnarShardPayload } from "../types";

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
