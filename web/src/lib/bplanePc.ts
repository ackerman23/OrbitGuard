/**
 * Cancellation-free 2D B-plane Foster/Alfano collision probability (Pc)
 * and unbounded Alfano upper bound (Pc_max).
 *
 * Mirrors `src/orbitguard/risk.py` (`compute_pc_2d_principal`, `compute_pc_2d`,
 * and `compute_alfano_pc_max`): integrates analytically along the wider principal
 * covariance axis using tail-safe `erfc`, and numerically along the narrower axis
 * via 32-point Gauss-Legendre quadrature split at the miss offset.
 */

const SQRT2 = Math.SQRT2;
const INV_SQRT2PI = 1 / Math.sqrt(2 * Math.PI);

// 16 positive nodes & weights of 32-point Gauss-Legendre quadrature on [-1, 1]
const GL32_X = [
  0.048307665687738316, 0.14447196158279649, 0.23928736225213707, 0.33186860228212765,
  0.42135127613063535, 0.50689990893222939, 0.58771575724076233, 0.6630442669302152,
  0.73218211874028968, 0.79448379596794241, 0.84936761373256997, 0.89632115576605212,
  0.93490607593773969, 0.96476225558750643, 0.98561151154526834, 0.99726386184948156,
];
const GL32_W = [
  0.0965400885147278, 0.09563872007927486, 0.09384439908080456, 0.09117387869576388,
  0.08765209300440381, 0.08331192422694676, 0.07819389578707031, 0.07234579410884851,
  0.06582222277636185, 0.05868409347853555, 0.05099805926237618, 0.04283589802222668,
  0.03427386291302143, 0.02539206530926206, 0.01627439473090567, 0.007018610009470097,
];

/**
 * Complementary error function erfc(x) using Press et al. (Numerical Recipes)
 * Chebyshev fit — accurate to < 1.2e-7 across the entire real line with zero
 * tail cancellation for large x.
 */
export function erfc(x: number): number {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const ans =
    t *
    Math.exp(
      -z * z -
        1.26551223 +
        t *
          (1.00002368 +
            t *
              (0.37409196 +
                t *
                  (0.09678418 +
                    t *
                      (-0.18628806 +
                        t *
                          (0.27886807 +
                            t *
                              (-1.13520398 +
                                t *
                                  (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))),
    );
  return x >= 0 ? ans : 2 - ans;
}

function gaussianIntervalProb(low: number, high: number, mean: number, sigma: number): number {
  if (high <= low) return 0;
  if (sigma <= 0) return low <= mean && mean <= high ? 1 : 0;

  const inv = 1 / (SQRT2 * sigma);
  const u1 = (low - mean) * inv;
  const u2 = (high - mean) * inv;

  let prob: number;
  if (u1 >= 0) {
    prob = 0.5 * (erfc(u1) - erfc(u2));
  } else if (u2 <= 0) {
    prob = 0.5 * (erfc(-u2) - erfc(-u1));
  } else {
    prob = 1 - 0.5 * (erfc(-u1) + erfc(u2));
  }
  return Math.min(1, Math.max(0, prob));
}

function integrateGL32(fn: (t: number) => number, a: number, b: number): number {
  if (b <= a) return 0;
  const mid = 0.5 * (a + b);
  const half = 0.5 * (b - a);
  let sum = 0;
  for (let i = 0; i < GL32_X.length; i++) {
    const dx = half * GL32_X[i];
    sum += GL32_W[i] * (fn(mid - dx) + fn(mid + dx));
  }
  return half * sum;
}

/**
 * Exact 2D encounter-plane collision probability in principal covariance coordinates
 * (all units consistent: either all km or all m).
 */
export function computePc2dPrincipal(
  xM: number,
  yM: number,
  sigmaX: number,
  sigmaY: number,
  hbr: number,
): number {
  if (hbr <= 0 || !Number.isFinite(hbr)) return 0;
  if (sigmaX < 0 || sigmaY < 0) return 0;

  if (sigmaX === 0 && sigmaY === 0) {
    return xM * xM + yM * yM <= hbr * hbr ? 1 : 0;
  }
  if (sigmaY === 0) {
    if (Math.abs(yM) > hbr) return 0;
    const chord = Math.sqrt(Math.max(0, hbr * hbr - yM * yM));
    return gaussianIntervalProb(-chord, chord, xM, sigmaX);
  }
  if (sigmaX === 0) {
    if (Math.abs(xM) > hbr) return 0;
    const chord = Math.sqrt(Math.max(0, hbr * hbr - xM * xM));
    return gaussianIntervalProb(-chord, chord, yM, sigmaY);
  }

  // Integrate analytically along the wider axis, numerically along the narrower axis
  let aM: number;
  let bM: number;
  let sigA: number;
  let sigB: number;
  if (sigmaX >= sigmaY) {
    aM = xM;
    bM = yM;
    sigA = sigmaX;
    sigB = sigmaY;
  } else {
    aM = yM;
    bM = xM;
    sigA = sigmaY;
    sigB = sigmaX;
  }

  const r2 = hbr * hbr;
  const invSigB = 1 / sigB;
  const lo = Math.max(-hbr, bM - 10 * sigB);
  const hi = Math.min(hbr, bM + 10 * sigB);
  if (hi <= lo) return 0;

  const integrand = (v: number): number => {
    const chord = Math.sqrt(Math.max(0, r2 - v * v));
    const z = (v - bM) * invSigB;
    const pdfB = INV_SQRT2PI * invSigB * Math.exp(-0.5 * z * z);
    return pdfB * gaussianIntervalProb(-chord, chord, aM, sigA);
  };

  // Split at the Gaussian peak bM (and at +/- 2*sigB around peak) for steep high-AR integrands
  const cuts: number[] = [lo];
  for (const pt of [bM - 2 * sigB, bM, bM + 2 * sigB]) {
    if (pt > lo && pt < hi) cuts.push(pt);
  }
  cuts.push(hi);

  let total = 0;
  for (let i = 0; i < cuts.length - 1; i++) {
    total += integrateGL32(integrand, cuts[i], cuts[i + 1]);
  }
  return Math.min(1, Math.max(0, total));
}

/**
 * Project a 3D relative position, relative velocity, and symmetric 3x3 position
 * covariance onto the 2D B-plane and compute 2D Foster/Alfano collision probability.
 */
export function computePc2d3x3(
  relPos: [number, number, number],
  relVel: [number, number, number],
  cov3x3: [[number, number, number], [number, number, number], [number, number, number]],
  hbr: number,
): number {
  const vNorm = Math.hypot(relVel[0], relVel[1], relVel[2]);
  if (vNorm < 1e-9 || hbr <= 0) return 0;

  const k: [number, number, number] = [relVel[0] / vNorm, relVel[1] / vNorm, relVel[2] / vNorm];
  const ref: [number, number, number] = Math.abs(k[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  const cross = (
    a: [number, number, number],
    b: [number, number, number],
  ): [number, number, number] => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const dot = (a: [number, number, number], b: [number, number, number]) =>
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const unit = (a: [number, number, number]): [number, number, number] => {
    const m = Math.hypot(a[0], a[1], a[2]) || 1;
    return [a[0] / m, a[1] / m, a[2] / m];
  };
  const matVec = (a: [number, number, number]): [number, number, number] => [
    cov3x3[0][0] * a[0] + cov3x3[0][1] * a[1] + cov3x3[0][2] * a[2],
    cov3x3[1][0] * a[0] + cov3x3[1][1] * a[1] + cov3x3[1][2] * a[2],
    cov3x3[2][0] * a[0] + cov3x3[2][1] * a[1] + cov3x3[2][2] * a[2],
  ];

  const u1 = unit(cross(ref, k));
  const u2 = unit(cross(k, u1));

  const mu1 = dot(relPos, u1);
  const mu2 = dot(relPos, u2);

  const Cu1 = matVec(u1);
  const Cu2 = matVec(u2);
  const c11 = dot(u1, Cu1);
  const c22 = dot(u2, Cu2);
  const c12 = 0.5 * (dot(u1, Cu2) + dot(u2, Cu1));

  // Analytical 2x2 symmetric eigendecomposition
  const tr = c11 + c22;
  const diff = c11 - c22;
  const disc = Math.hypot(diff, 2 * c12);
  const lamMajor = Math.max(0, 0.5 * (tr + disc));
  const lamMinor = Math.max(0, 0.5 * (tr - disc));

  // Major eigenvector
  let vx = 1;
  let vy = 0;
  if (Math.abs(c12) > 1e-18 || Math.abs(diff) > 1e-18) {
    const angle = 0.5 * Math.atan2(2 * c12, diff);
    vx = Math.cos(angle);
    vy = Math.sin(angle);
  }
  const xM = mu1 * vx + mu2 * vy;
  const yM = -mu1 * vy + mu2 * vx;

  return computePc2dPrincipal(xM, yM, Math.sqrt(lamMajor), Math.sqrt(lamMinor), hbr);
}

/**
 * Exact unbounded Alfano upper-bound collision probability Pc_max across all 2D PSD
 * covariance ellipses (closed-form 1D maximum along the miss vector).
 */
export function computeAlfanoPcMaxUnbounded(missDistance: number, hbr: number): number {
  if (hbr <= 0 || !Number.isFinite(hbr) || !Number.isFinite(missDistance) || missDistance < 0) {
    return 0;
  }
  if (missDistance <= hbr) return 1;
  const logRatio = Math.log1p((2 * hbr) / (missDistance - hbr));
  const optSigma = Math.sqrt((2 * missDistance * hbr) / logRatio);
  return gaussianIntervalProb(missDistance - hbr, missDistance + hbr, 0, optSigma);
}
