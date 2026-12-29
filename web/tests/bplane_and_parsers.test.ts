import assert from "node:assert/strict";
import test from "node:test";
import { computeAlfanoPcMaxUnbounded, computePc2dPrincipal } from "../src/lib/bplanePc";
import {
  computeCdmPc,
  computeEventId,
  groupCdmSequences,
  parseCdm,
  SAMPLE_CCSDS_CDM_KVN,
} from "../src/lib/cdmParser";
import { interpolateOemEci, parseCcsdsOem } from "../src/lib/oemParser";
import { decodePickIdRgb, encodePickIdRgb, findNearestPickIdInPatch } from "../src/lib/picking";
import {
  getCatalogObjectFromSoA,
  getSoATransferables,
  packObjectsToSoA,
} from "../src/lib/shardLoader";
import {
  computeSpatialCellKey,
  dfAdd,
  dfMul,
  doubleFloatToF64,
  f64ToDoubleFloat,
  WebGpuOrbitEngine,
  WGSL_ORBIT_COMPUTE_SHADER,
} from "../src/lib/webgpuCompute";
import type { CatalogObject } from "../src/types";

interface CaraCase {
  name: string;
  xM: number;
  yM: number;
  sigmaX: number;
  sigmaY: number;
  hbr: number;
  pyPc: number;
  pyPcMax: number;
}

// Reference values computed by src/orbitguard/risk.py (CARA benchmark suite cara_01..cara_08)
const CARA_CASES: CaraCase[] = [
  {
    name: "cara_01_nominal_leo_moderate_ar",
    xM: 0.1,
    yM: 0.05,
    sigmaX: 0.25,
    sigmaY: 0.05,
    hbr: 0.02,
    pyPc: 8.950032334769e-3,
    pyPcMax: 8.65710794774e-2,
  },
  {
    name: "cara_02_high_ar_50to1_intrack",
    xM: 0.5,
    yM: 0.02,
    sigmaX: 1.0,
    sigmaY: 0.02,
    hbr: 0.015,
    pyPc: 3.001737292043e-3,
    pyPcMax: 1.450664292553e-2,
  },
  {
    name: "cara_03_extreme_ar_200to1_leo",
    xM: 1.2,
    yM: 0.005,
    sigmaX: 2.0,
    sigmaY: 0.01,
    hbr: 0.01,
    pyPc: 1.684136812302e-3,
    pyPcMax: 4.032810401986e-3,
  },
  {
    name: "cara_04_headon_zero_miss_anisotropic",
    xM: 0.0,
    yM: 0.0,
    sigmaX: 0.4,
    sigmaY: 0.04,
    hbr: 0.025,
    pyPc: 1.861307717791e-2,
    pyPcMax: 1.0,
  },
  {
    name: "cara_05_grazing_hbr_boundary",
    xM: 0.02,
    yM: 0.0,
    sigmaX: 0.05,
    sigmaY: 0.01,
    hbr: 0.02,
    pyPc: 2.441192382077e-1,
    pyPcMax: 1.0,
  },
  {
    name: "cara_06_large_hbr_iss_station",
    xM: 0.08,
    yM: 0.015,
    sigmaX: 0.3,
    sigmaY: 0.03,
    hbr: 0.06,
    pyPc: 1.232551054057e-1,
    pyPcMax: 3.584037321272e-1,
  },
  {
    name: "cara_07_low_prob_deep_tail",
    xM: 1.5,
    yM: 0.1,
    sigmaX: 0.35,
    sigmaY: 0.025,
    hbr: 0.01,
    pyPc: 2.607207711616e-10,
    pyPcMax: 3.219130634217e-3,
  },
  {
    name: "cara_08_geo_large_cov_dilution",
    xM: 2.0,
    yM: 0.5,
    sigmaX: 10.0,
    sigmaY: 2.0,
    hbr: 0.025,
    pyPc: 1.484410972784e-5,
    pyPcMax: 5.868652092585e-3,
  },
];

test("bplanePc.ts matches Python risk.py across CARA cara_01..cara_08", () => {
  for (const c of CARA_CASES) {
    const tsPc = computePc2dPrincipal(c.xM, c.yM, c.sigmaX, c.sigmaY, c.hbr);
    const relErrPc = Math.abs(tsPc - c.pyPc) / Math.max(c.pyPc, 1e-15);
    assert.ok(
      relErrPc < 1e-4,
      `${c.name}: TS Pc=${tsPc} vs Python Pc=${c.pyPc} (relErr=${relErrPc})`,
    );

    const miss = Math.hypot(c.xM, c.yM);
    const tsPcMax = computeAlfanoPcMaxUnbounded(miss, c.hbr);
    const relErrMax = Math.abs(tsPcMax - c.pyPcMax) / Math.max(c.pyPcMax, 1e-15);
    assert.ok(
      relErrMax < 1e-5,
      `${c.name}: TS Pc_max=${tsPcMax} vs Python Pc_max=${c.pyPcMax} (relErr=${relErrMax})`,
    );
    assert.ok(tsPcMax + 1e-12 >= tsPc, `${c.name}: Pc_max (${tsPcMax}) < Pc (${tsPc})`);
  }
});

test("cdmParser parses sample KVN, computes finite Pc, and enforces size/line caps", () => {
  const cdm = parseCdm(SAMPLE_CCSDS_CDM_KVN);
  assert.equal(cdm.object1.designator, "25544");
  assert.equal(cdm.object2.designator, "49863");
  const pc = computeCdmPc(cdm, 20);
  assert.ok(Number.isFinite(pc) && pc > 0 && pc < 1, `Unexpected CDM Pc=${pc}`);

  assert.throws(() => parseCdm(SAMPLE_CCSDS_CDM_KVN, { maxBytes: 50 }), /size limit/);
  assert.throws(() => parseCdm(SAMPLE_CCSDS_CDM_KVN, { maxLines: 5 }), /line limit/);
});

test("oemParser parses KVN states, interpolates midpoint, and enforces size/state caps", () => {
  const oemText = [
    "CCSDS_OEM_VERS = 2.0",
    "META_START",
    "OBJECT_NAME = TESTSAT",
    "OBJECT_ID = 2026-001A",
    "REF_FRAME = EME2000",
    "META_STOP",
    "2026-03-01T00:00:00.000 7000.0 0.0 0.0 0.0 7.5 0.0",
    "2026-03-01T00:01:00.000 6990.0 450.0 0.0 -0.3 7.49 0.0",
    "2026-03-01T00:02:00.000 6960.0 899.0 0.0 -0.6 7.47 0.0",
  ].join("\n");

  const parsed = parseCcsdsOem(oemText);
  assert.equal(parsed.objectName, "TESTSAT");
  assert.equal(parsed.states.length, 3);
  const mid = interpolateOemEci(parsed, new Date("2026-03-01T00:00:30.000Z"));
  assert.ok(mid !== null && Math.abs(mid.y - 225) < 5);

  assert.throws(() => parseCcsdsOem(oemText, { maxBytes: 64 }), /size limit/);
  assert.throws(() => parseCcsdsOem(oemText, { maxStates: 2 }), /state vector limit/);
});

test("GPU 24-bit color-ID picking round-trips 50k+ indices and picks nearest center pixel", () => {
  for (const idx of [0, 1, 255, 256, 17_000, 50_000, 123_456]) {
    const [r, g, b] = encodePickIdRgb(idx);
    const decoded = decodePickIdRgb(Math.round(r * 255), Math.round(g * 255), Math.round(b * 255));
    assert.equal(decoded, idx);
  }
  assert.equal(decodePickIdRgb(0, 0, 0), -1);

  const patch = new Uint8Array(9 * 9 * 4);
  // Put index 42 at edge (0, 0) and index 49999 near center (4, 5)
  const [r1, g1, b1] = encodePickIdRgb(42);
  patch[0] = Math.round(r1 * 255);
  patch[1] = Math.round(g1 * 255);
  patch[2] = Math.round(b1 * 255);
  const [r2, g2, b2] = encodePickIdRgb(49_999);
  const off2 = (5 * 9 + 4) * 4;
  patch[off2] = Math.round(r2 * 255);
  patch[off2 + 1] = Math.round(g2 * 255);
  patch[off2 + 2] = Math.round(b2 * 255);
  assert.equal(findNearestPickIdInPatch(patch, 9), 49_999);
});

test("PackedCatalogSoA packs and round-trips CatalogObject with transferable ArrayBuffers", () => {
  const sample: CatalogObject = {
    OBJECT_NAME: "ISS (ZARYA)",
    OBJECT_ID: "1998-067A",
    EPOCH: "2026-06-01T00:00:00.000000",
    MEAN_MOTION: 15.5,
    ECCENTRICITY: 0.0005,
    INCLINATION: 51.64,
    RA_OF_ASC_NODE: 120.0,
    ARG_OF_PERICENTER: 40.0,
    MEAN_ANOMALY: 15.0,
    EPHEMERIS_TYPE: 0,
    CLASSIFICATION_TYPE: "U",
    NORAD_CAT_ID: 25544,
    NORAD_CAT_ID_STR: "25544",
    ELEMENT_SET_NO: 999,
    REV_AT_EPOCH: 50000,
    BSTAR: 0.0001,
    MEAN_MOTION_DOT: 0.00001,
    MEAN_MOTION_DDOT: 0,
    GROUPS: ["stations"],
    PERIGEE_KM: 418.5,
    APOGEE_KM: 422.5,
    REGIME: "LEO",
    ELEMENT_AGE_DAYS: 0.25,
    STALE_WARNING: false,
  };
  const soa = packObjectsToSoA([sample]);
  assert.equal(soa.count, 1);
  assert.equal(getSoATransferables(soa).length, 17);
  const roundTripped = getCatalogObjectFromSoA(soa, 0);
  assert.equal(roundTripped.NORAD_CAT_ID_STR, "25544");
  assert.equal(roundTripped.MEAN_MOTION, 15.5);
  assert.equal(roundTripped.REGIME, "LEO");
});

test("groupCdmSequences links sequential CDMs by deterministic CONJUNCTION_EVENT_ID", () => {
  const base = parseCdm(SAMPLE_CCSDS_CDM_KVN);
  const id = computeEventId(base);
  assert.equal(id, "OG-EVT-25544-49863-20261225T0420Z");

  const early = {
    ...base,
    messageId: "SEQ-1",
    creationDate: "2026-12-23T12:00:00.000Z",
    missDistanceM: 900,
    relPosRtnM: [-200, 400, 780] as [number, number, number],
    object1: {
      ...base.object1,
      covPosM2: base.object1.covPosM2.map((v) => v * 4) as typeof base.object1.covPosM2,
    },
    object2: {
      ...base.object2,
      covPosM2: base.object2.covPosM2.map((v) => v * 4) as typeof base.object2.covPosM2,
    },
    combinedSigmaRtnM: base.combinedSigmaRtnM.map((v) => v * 2) as [number, number, number],
  };
  const late = {
    ...base,
    messageId: "SEQ-2",
    creationDate: "2026-12-24T12:00:00.000Z",
    missDistanceM: 120,
    relPosRtnM: [-30, 50, 105] as [number, number, number],
    object1: {
      ...base.object1,
      covPosM2: base.object1.covPosM2.map((v) => v * 0.4) as typeof base.object1.covPosM2,
    },
    object2: {
      ...base.object2,
      covPosM2: base.object2.covPosM2.map((v) => v * 0.4) as typeof base.object2.covPosM2,
    },
    combinedSigmaRtnM: base.combinedSigmaRtnM.map((v) => v * Math.sqrt(0.4)) as [
      number,
      number,
      number,
    ],
  };

  const seqs = groupCdmSequences([late, early], 20, 1.0);
  assert.equal(seqs.length, 1);
  assert.equal(seqs[0].eventId, id);
  assert.equal(seqs[0].points.length, 2);
  assert.equal(seqs[0].points[0].cdm.messageId, "SEQ-1");
  assert.equal(seqs[0].points[1].cdm.messageId, "SEQ-2");
  assert.equal(seqs[0].trend, "CONVERGING_THREAT");
});

test("WebGPU f32x2 double-float emulation, WGSL shader, and CPU fallback propagation", async () => {
  // f32x2 double-float emulation accuracy vs IEEE-754 float64
  const a = 0.001131428917234;
  const b = 86400.123456;
  const prod = doubleFloatToF64(dfMul(f64ToDoubleFloat(a), f64ToDoubleFloat(b)));
  assert.ok(Math.abs(prod - a * b) / Math.abs(a * b) < 1e-12);
  const sum = doubleFloatToF64(dfAdd(f64ToDoubleFloat(1e6), f64ToDoubleFloat(1e-3)));
  assert.ok(Math.abs(sum - 1000000.001) < 1e-6);

  // WGSL compute shader exposes required entry point and f32x2 helpers
  assert.ok(WGSL_ORBIT_COMPUTE_SHADER.includes("@compute @workgroup_size(256)"));
  assert.ok(WGSL_ORBIT_COMPUTE_SHADER.includes("fn propagate_catalog"));
  assert.ok(WGSL_ORBIT_COMPUTE_SHADER.includes("fn df_add"));
  assert.ok(WGSL_ORBIT_COMPUTE_SHADER.includes("fn df_mul"));

  // Engine auto-falls back in Node and propagates + bins 250 objects cleanly
  const engine = await WebGpuOrbitEngine.create();
  assert.equal(engine.backend, "cpu-fallback");
  const sample: CatalogObject = {
    OBJECT_NAME: "ISS",
    OBJECT_ID: "1998-067A",
    EPOCH: "2026-06-01T00:00:00.000000",
    MEAN_MOTION: 15.5,
    ECCENTRICITY: 0.0005,
    INCLINATION: 51.64,
    RA_OF_ASC_NODE: 120.0,
    ARG_OF_PERICENTER: 40.0,
    MEAN_ANOMALY: 15.0,
    EPHEMERIS_TYPE: 0,
    CLASSIFICATION_TYPE: "U",
    NORAD_CAT_ID: 25544,
    NORAD_CAT_ID_STR: "25544",
    ELEMENT_SET_NO: 999,
    REV_AT_EPOCH: 50000,
    BSTAR: 0.0001,
    MEAN_MOTION_DOT: 0.00001,
    MEAN_MOTION_DDOT: 0,
    GROUPS: ["stations"],
    PERIGEE_KM: 418.5,
    APOGEE_KM: 422.5,
    REGIME: "LEO",
    ELEMENT_AGE_DAYS: 0.25,
    STALE_WARNING: false,
  };
  const soa = packObjectsToSoA(Array.from({ length: 250 }, () => sample));
  const out = engine.propagateAndBin(soa, 1800, 250);
  assert.equal(out.count, 250);
  const r0 = Math.hypot(out.positionsKm[0], out.positionsKm[1], out.positionsKm[2]);
  assert.ok(r0 > 6700 && r0 < 6900);
  assert.equal(
    out.cellKeys[0],
    computeSpatialCellKey(out.positionsKm[0], out.positionsKm[1], out.positionsKm[2], 250),
  );
});
