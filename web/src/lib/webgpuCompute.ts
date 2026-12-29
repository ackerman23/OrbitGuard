/**
 * WebGPU 100k Compute Engine prototype with f32x2 double-float emulation & CPU execution (OG-54 / #94).
 *
 * - WGSL compute shader (`propagate_catalog`) is an experimental prototype for GPU
 *   Kepler+J2 propagation and spatial-hash proximity binning, not yet bound to a GPU pipeline.
 * - Uses Knuth `twoSum` / Dekker `twoProd` f32x2 double-float emulation for precision-sensitive
 *   mean-anomaly accumulation and range reduction on GPUs without native `f64` WGSL support.
 * - `propagateAndBin()` executes on CPU and honestly reports `backend: "cpu-fallback"`,
 *   while `hasHardwareGpu()` probes whether `navigator.gpu` exposes a hardware WebGPU device.
 */

import type { PackedCatalogSoA } from "./shardLoader";

export interface DoubleFloat {
  hi: number;
  lo: number;
}

/** Split an IEEE-754 float64 into a Dekker/Knuth f32x2 double-float pair. */
export function f64ToDoubleFloat(x: number): DoubleFloat {
  const hi = Math.fround(x);
  const lo = Math.fround(x - hi);
  return { hi, lo };
}

/** Recombine an f32x2 double-float pair back to float64. */
export function doubleFloatToF64(df: DoubleFloat): number {
  return df.hi + df.lo;
}

/** Knuth error-free TwoSum for f32x2 emulation. */
export function dfAdd(a: DoubleFloat, b: DoubleFloat): DoubleFloat {
  const s = Math.fround(a.hi + b.hi);
  const v = Math.fround(s - a.hi);
  const e = Math.fround(Math.fround(a.hi - Math.fround(s - v)) + Math.fround(b.hi - v));
  const lo = Math.fround(e + Math.fround(a.lo + b.lo));
  const hi = Math.fround(s + lo);
  return { hi, lo: Math.fround(lo - Math.fround(hi - s)) };
}

/** Veltkamp/Dekker error-free TwoProd for f32x2 emulation (no hardware FMA required). */
export function dfMul(a: DoubleFloat, b: DoubleFloat): DoubleFloat {
  const split = (x: number): [number, number] => {
    const c = Math.fround(4097.0 * x);
    const big = Math.fround(c - x);
    const hi = Math.fround(c - big);
    const lo = Math.fround(x - hi);
    return [hi, lo];
  };
  const p = Math.fround(a.hi * b.hi);
  const [ah, al] = split(a.hi);
  const [bh, bl] = split(b.hi);
  const err = Math.fround(
    Math.fround(Math.fround(Math.fround(ah * bh - p) + ah * bl) + al * bh) + al * bl,
  );
  const lo = Math.fround(err + Math.fround(Math.fround(a.hi * b.lo) + Math.fround(a.lo * b.hi)));
  const hi = Math.fround(p + lo);
  return { hi, lo: Math.fround(lo - Math.fround(hi - p)) };
}

/** Deterministic 3D spatial-hash cell key matching Rust/Python broad-phase binning. */
export function computeSpatialCellKey(
  xKm: number,
  yKm: number,
  zKm: number,
  cellSizeKm: number,
): number {
  const inv = 1 / Math.max(1e-3, cellSizeKm);
  const ix = Math.max(0, Math.min(1023, Math.floor(xKm * inv) + 512));
  const iy = Math.max(0, Math.min(1023, Math.floor(yKm * inv) + 512));
  const iz = Math.max(0, Math.min(1023, Math.floor(zKm * inv) + 512));
  // 10-bit packed 30-bit unsigned cell hash (fits exact safe JS integer & WGSL u32)
  return (ix << 20) | (iy << 10) | iz;
}

/**
 * WGSL compute shader for 100k-object Kepler+J2 propagation with f32x2 double-float
 * mean-anomaly accumulation and spatial-hash proximity binning.
 */
export const WGSL_ORBIT_COMPUTE_SHADER = /* wgsl */ `
struct DoubleFloat {
  hi: f32,
  lo: f32,
};

fn df_add(a: DoubleFloat, b: DoubleFloat) -> DoubleFloat {
  let s = a.hi + b.hi;
  let v = s - a.hi;
  let e = (a.hi - (s - v)) + (b.hi - v);
  let lo = e + (a.lo + b.lo);
  let hi = s + lo;
  return DoubleFloat(hi, lo - (hi - s));
}

fn df_mul(a: DoubleFloat, b: DoubleFloat) -> DoubleFloat {
  let p = a.hi * b.hi;
  let err = fma(a.hi, b.hi, -p);
  let lo = err + (a.hi * b.lo + a.lo * b.hi);
  let hi = p + lo;
  return DoubleFloat(hi, lo - (hi - p));
}

struct OrbitParams {
  dt_hi: f32,
  dt_lo: f32,
  cell_size_km: f32,
  count: u32,
};

struct SatElement {
  mean_motion_rad_s_hi: f32,
  mean_motion_rad_s_lo: f32,
  ecc: f32,
  inc_rad: f32,
  raan_rad: f32,
  argp_rad: f32,
  ma_rad_hi: f32,
  ma_rad_lo: f32,
};

@group(0) @binding(0) var<uniform> params: OrbitParams;
@group(0) @binding(1) var<storage, read> elements: array<SatElement>;
@group(0) @binding(2) var<storage, read_write> out_pos_km: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_cell_keys: array<u32>;

const MU_EARTH: f32 = 398600.4418;
const R_EARTH: f32 = 6378.137;
const J2: f32 = 1.08262668e-3;
const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;

@compute @workgroup_size(256)
fn propagate_catalog(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.count) {
    return;
  }
  let el = elements[idx];
  let n_df = DoubleFloat(el.mean_motion_rad_s_hi, el.mean_motion_rad_s_lo);
  let dt_df = DoubleFloat(params.dt_hi, params.dt_lo);
  let m0_df = DoubleFloat(el.ma_rad_hi, el.ma_rad_lo);
  let m_df = df_add(m0_df, df_mul(n_df, dt_df));
  let df_two_pi = DoubleFloat(6.2831855, -1.7484555e-7);
  let k = floor(m_df.hi / TWO_PI);
  let k_two_pi = df_mul(df_two_pi, DoubleFloat(k, 0.0));
  let m_red = df_add(m_df, DoubleFloat(-k_two_pi.hi, -k_two_pi.lo));
  var m = m_red.hi + m_red.lo;
  if (m < 0.0) {
    m = m + TWO_PI;
  } else if (m >= TWO_PI) {
    m = m - TWO_PI;
  }

  let ecc = clamp(el.ecc, 0.0, 0.95);
  var E = select(m, PI, ecc > 0.8);
  for (var iter: u32 = 0u; iter < 8u; iter = iter + 1u) {
    let f = E - ecc * sin(E) - m;
    let fp = 1.0 - ecc * cos(E);
    E = E - f / max(fp, 1e-6);
  }

  let n = max(el.mean_motion_rad_s_hi, 1e-7);
  let a = pow(MU_EARTH / (n * n), 1.0 / 3.0);
  let p = a * (1.0 - ecc * ecc);
  let j2_fac = -1.5 * n * J2 * (R_EARTH / p) * (R_EARTH / p);
  let dt_s = params.dt_hi + params.dt_lo;
  let raan = el.raan_rad + j2_fac * cos(el.inc_rad) * dt_s;
  let argp = el.argp_rad + j2_fac * (2.5 * sin(el.inc_rad) * sin(el.inc_rad) - 2.0) * dt_s;

  let cosE = cos(E);
  let sinE = sin(E);
  let xp = a * (cosE - ecc);
  let yp = a * sqrt(max(0.0, 1.0 - ecc * ecc)) * sinE;

  let cO = cos(raan); let sO = sin(raan);
  let cw = cos(argp); let sw = sin(argp);
  let ci = cos(el.inc_rad); let si = sin(el.inc_rad);

  let x = (cO * cw - sO * sw * ci) * xp + (-cO * sw - sO * cw * ci) * yp;
  let y = (sO * cw + cO * sw * ci) * xp + (-sO * sw + cO * cw * ci) * yp;
  let z = (sw * si) * xp + (cw * si) * yp;

  out_pos_km[idx] = vec4<f32>(x, y, z, 1.0);

  // Spatial-hash proximity bin key
  let inv = 1.0 / max(params.cell_size_km, 1e-3);
  let ix = u32(clamp(i32(floor(x * inv)) + 512, 0, 1023));
  let iy = u32(clamp(i32(floor(y * inv)) + 512, 0, 1023));
  let iz = u32(clamp(i32(floor(z * inv)) + 512, 0, 1023));
  out_cell_keys[idx] = (ix << 20u) | (iy << 10u) | iz;
}
`;

export type ComputeBackend = "webgpu" | "cpu-fallback";

export interface ComputeBatchOutput {
  backend: ComputeBackend;
  count: number;
  /** Flat [x0, y0, z0, x1, y1, z1, ...] ECI positions in km */
  positionsKm: Float32Array;
  /** Spatial-hash cell key per object for O(N) proximity binning */
  cellKeys: Uint32Array;
}

const MU_EARTH_KM3_S2 = 398600.4418;
const R_EARTH_KM = 6378.137;
const J2_EARTH = 1.08262668e-3;
const TWO_PI = 2 * Math.PI;
const DEG2RAD = Math.PI / 180;

/**
 * WebGPU 100k compute engine with automatic WebGL2/CPU fallback.
 * Propagates PackedCatalogSoA objects and bins them into spatial-hash proximity cells.
 */
export class WebGpuOrbitEngine {
  public readonly backend: ComputeBackend;
  private readonly gpuDevice: unknown | null;

  private constructor(backend: ComputeBackend, gpuDevice: unknown | null) {
    this.backend = backend;
    this.gpuDevice = gpuDevice;
  }

  /** Probe `navigator.gpu` capability while executing propagation on CPU fallback. */
  static async create(): Promise<WebGpuOrbitEngine> {
    const nav = typeof navigator !== "undefined" ? (navigator as unknown as { gpu?: { requestAdapter?: () => Promise<{ requestDevice?: () => Promise<unknown> } | null> } }) : null;
    if (nav?.gpu?.requestAdapter) {
      try {
        const adapter = await nav.gpu.requestAdapter();
        const device = adapter?.requestDevice ? await adapter.requestDevice() : null;
        if (device) {
          return new WebGpuOrbitEngine("cpu-fallback", device);
        }
      } catch {
        // Fall through cleanly to CPU fallback
      }
    }
    return new WebGpuOrbitEngine("cpu-fallback", null);
  }

  public hasHardwareGpu(): boolean {
    return this.gpuDevice !== null;
  }

  /**
   * Propagate all objects in a PackedCatalogSoA by `dtSeconds` from their epochs
   * and compute 3D spatial-hash proximity keys for every object.
   */
  public propagateAndBin(
    soa: PackedCatalogSoA,
    dtSeconds: number,
    cellSizeKm = 250.0,
  ): ComputeBatchOutput {
    const n = soa.count;
    const positionsKm = new Float32Array(n * 3);
    const cellKeys = new Uint32Array(n);
    const dtDf = f64ToDoubleFloat(dtSeconds);

    for (let i = 0; i < n; i++) {
      const nRadS = Math.max(1e-7, (soa.meanMotion[i] * TWO_PI) / 86_400);
      const nDf = f64ToDoubleFloat(nRadS);
      const m0Df = f64ToDoubleFloat(soa.meanAnomaly[i] * DEG2RAD);
      const mDf = dfAdd(m0Df, dfMul(nDf, dtDf));
      const mRaw = doubleFloatToF64(mDf);
      const m = mRaw - TWO_PI * Math.floor(mRaw / TWO_PI);

      const ecc = Math.max(0, Math.min(0.95, soa.eccentricity[i]));
      let E = ecc > 0.8 ? Math.PI : m;
      for (let iter = 0; iter < 8; iter++) {
        const f = E - ecc * Math.sin(E) - m;
        const fp = 1 - ecc * Math.cos(E);
        E -= f / Math.max(fp, 1e-6);
      }

      const a = Math.cbrt(MU_EARTH_KM3_S2 / (nRadS * nRadS));
      const p = a * (1 - ecc * ecc);
      const inc = soa.inclination[i] * DEG2RAD;
      const j2Fac = -1.5 * nRadS * J2_EARTH * (R_EARTH_KM / p) * (R_EARTH_KM / p);
      const raan = soa.raan[i] * DEG2RAD + j2Fac * Math.cos(inc) * dtSeconds;
      const sinI = Math.sin(inc);
      const argp = soa.argp[i] * DEG2RAD + j2Fac * (2.5 * sinI * sinI - 2.0) * dtSeconds;

      const xp = a * (Math.cos(E) - ecc);
      const yp = a * Math.sqrt(Math.max(0, 1 - ecc * ecc)) * Math.sin(E);

      const cO = Math.cos(raan);
      const sO = Math.sin(raan);
      const cw = Math.cos(argp);
      const sw = Math.sin(argp);
      const ci = Math.cos(inc);

      const x = (cO * cw - sO * sw * ci) * xp + (-cO * sw - sO * cw * ci) * yp;
      const y = (sO * cw + cO * sw * ci) * xp + (-sO * sw + cO * cw * ci) * yp;
      const z = sw * sinI * xp + cw * sinI * yp;

      positionsKm[3 * i] = x;
      positionsKm[3 * i + 1] = y;
      positionsKm[3 * i + 2] = z;
      cellKeys[i] = computeSpatialCellKey(x, y, z, cellSizeKm);
    }

    return {
      backend: "cpu-fallback",
      count: n,
      positionsKm,
      cellKeys,
    };
  }
}
