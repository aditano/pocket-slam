import {
  Quat,
  Vec3,
  qConj,
  qMul,
  qNorm,
  qRotate,
  vCross,
  vDot,
  vLen,
  vNorm,
  vScale,
  vec3,
} from './math';
import { CameraIntrinsics } from './triangulator';

export interface FlowSample {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface PixelCorrespondence {
  u0: number;
  v0: number;
  u1: number;
  v1: number;
}

export interface DerotatedFlow {
  /** Mean observed (raw) optical flow in pixels. */
  meanRawFlow: { dx: number; dy: number };
  /** Mean translational flow after subtracting rotational warp. */
  meanTransFlow: { dx: number; dy: number };
  /** Per-sample translational residuals. */
  transFlows: Array<{ dx: number; dy: number }>;
}

export interface TranslationEstimate {
  /** Unit translation direction in the first camera frame. */
  tHat: Vec3;
  inlierMask: boolean[];
  inlierRatio: number;
  inlierCount: number;
}

/**
 * Relative rotation taking camera-frame rays from the previous view into the
 * current view, when `q` maps camera → world:
 *
 *   R_rel = R_curr^{-1} * R_prev   (quat: conj(qCurr) * qPrev)
 *
 * Pure-rotation warp:  p_curr ≈ K * R_rel * K^{-1} * p_prev
 * Essential (known R): x_curr^T [t]_x R_rel x_prev = 0
 * with t expressed in the current camera frame.
 */
export function relativeRotation(qPrev: Quat, qCurr: Quat): Quat {
  return qNorm(qMul(qConj(qCurr), qPrev));
}

/** Invert pinhole projection to a camera-frame direction (looks along -Z). */
export function normalizePixel(u: number, v: number, K: CameraIntrinsics): Vec3 {
  return {
    x: (u - K.cx) / K.fx,
    y: -((v - K.cy) / K.fy),
    z: -1,
  };
}

/** Project a camera-frame direction (z < 0) back to pixels. */
export function denormalizeRay(dir: Vec3, K: CameraIntrinsics): { u: number; v: number } | null {
  if (dir.z >= -1e-9) return null;
  return {
    u: K.fx * (dir.x / -dir.z) + K.cx,
    v: K.fy * (-dir.y / -dir.z) + K.cy,
  };
}

/**
 * Warp a pixel through a pure-rotation homography: K * R_rel * K^{-1}.
 * `R_rel` rotates rays from the previous camera frame into the current one.
 */
export function rotationalWarpPoint(
  u: number,
  v: number,
  Rrel: Quat,
  K: CameraIntrinsics,
): { u: number; v: number } {
  const rayPrev = normalizePixel(u, v, K);
  const rayCurr = qRotate(Rrel, rayPrev);
  const proj = denormalizeRay(rayCurr, K);
  if (!proj) return { u, v };
  return proj;
}

/**
 * Remove rotational optical flow using known IMU/gyro relative rotation.
 * Pure rotation → meanTransFlow ≈ 0 (no fake baseline).
 */
export function derotateOpticalFlow(
  flow: FlowSample[],
  Rrel: Quat,
  K: CameraIntrinsics,
): DerotatedFlow {
  let sumRawDx = 0;
  let sumRawDy = 0;
  let sumTx = 0;
  let sumTy = 0;
  const transFlows: Array<{ dx: number; dy: number }> = [];

  for (const f of flow) {
    const rawDx = f.x1 - f.x0;
    const rawDy = f.y1 - f.y0;
    sumRawDx += rawDx;
    sumRawDy += rawDy;

    const warped = rotationalWarpPoint(f.x0, f.y0, Rrel, K);
    const tx = f.x1 - warped.u;
    const ty = f.y1 - warped.v;
    sumTx += tx;
    sumTy += ty;
    transFlows.push({ dx: tx, dy: ty });
  }

  const n = flow.length || 1;
  return {
    meanRawFlow: { dx: sumRawDx / n, dy: sumRawDy / n },
    meanTransFlow: { dx: sumTx / n, dy: sumTy / n },
    transFlows,
  };
}

/**
 * Convert derotated translational mean flow (pixels) into a camera-local
 * metric delta assuming a nominal scene depth, then rotate into world.
 */
export function translationalFlowToWorldDelta(
  meanTransFlowPx: { dx: number; dy: number },
  orientation: Quat,
  K: CameraIntrinsics,
  depthMeters = 1.5,
): Vec3 {
  // Image +u (right) with positive flow means scene moved right in image →
  // camera translated left (−X). Image +v (down) → camera translated up (+Y
  // in our cam frame where image-down is −Y, so −(−dy) wait):
  //   dx_cam ≈ (dx_px / fx) * Z ; camera moves opposite to image flow
  const dx = (meanTransFlowPx.dx / K.fx) * depthMeters;
  const dy = -((meanTransFlowPx.dy / K.fy) * depthMeters);
  const local = vec3(-dx, -dy, 0);
  return qRotate(orientation, local);
}

/**
 * Linear 2-point essential constraint with known relative rotation.
 * Each correspondence yields (x1 × R x0) · t = 0.
 */
export function translationFromTwoPoints(
  c0: PixelCorrespondence,
  c1: PixelCorrespondence,
  Rrel: Quat,
  K: CameraIntrinsics,
): Vec3 | null {
  const x0a = vNorm(normalizePixel(c0.u0, c0.v0, K));
  const x1a = vNorm(normalizePixel(c0.u1, c0.v1, K));
  const x0b = vNorm(normalizePixel(c1.u0, c1.v0, K));
  const x1b = vNorm(normalizePixel(c1.u1, c1.v1, K));

  const Rx0a = qRotate(Rrel, x0a);
  const Rx0b = qRotate(Rrel, x0b);
  const a = vCross(x1a, Rx0a);
  const b = vCross(x1b, Rx0b);

  const t = vCross(a, b);
  const len = vLen(t);
  if (len < 1e-10) return null;
  return vScale(t, 1 / len);
}

/** Sampson-like epipolar residual in pixels for known R and unit t. */
export function epipolarResidualPx(
  c: PixelCorrespondence,
  Rrel: Quat,
  tHat: Vec3,
  K: CameraIntrinsics,
): number {
  const x0 = vNorm(normalizePixel(c.u0, c.v0, K));
  const x1 = vNorm(normalizePixel(c.u1, c.v1, K));
  const Rx0 = qRotate(Rrel, x0);
  // l = t × R x0  (epipolar line in second view, normalized coords)
  const l = vCross(tHat, Rx0);
  const num = Math.abs(vDot(x1, l));
  // Convert approximate algebraic error to pixel scale via focal length
  const denom = Math.hypot(l.x * K.fx, l.y * K.fy) + 1e-9;
  return (num * K.fx) / denom;
}

/**
 * Estimate unit translation direction with 2-point RANSAC given known R_rel.
 * Only 2 DoF — far more robust than raw meanFlow for handheld VIO.
 */
export function estimateTranslation2PtRansac(
  correspondences: PixelCorrespondence[],
  Rrel: Quat,
  K: CameraIntrinsics,
  options: { iterations?: number; threshPx?: number; seed?: number } = {},
): TranslationEstimate | null {
  const iterations = options.iterations ?? 64;
  const threshPx = options.threshPx ?? 2.5;
  const n = correspondences.length;
  if (n < 2) return null;

  let rng = options.seed ?? 0x1234567;
  const next = () => {
    rng = (rng * 1664525 + 1013904223) >>> 0;
    return rng / 0xffffffff;
  };

  let bestInliers: boolean[] = [];
  let bestCount = 0;
  let bestT: Vec3 | null = null;

  for (let it = 0; it < iterations; it++) {
    const i0 = Math.floor(next() * n);
    let i1 = Math.floor(next() * n);
    if (i1 === i0) i1 = (i1 + 1) % n;
    const tHat = translationFromTwoPoints(correspondences[i0]!, correspondences[i1]!, Rrel, K);
    if (!tHat) continue;

    const mask = new Array<boolean>(n);
    let count = 0;
    for (let i = 0; i < n; i++) {
      const err = epipolarResidualPx(correspondences[i]!, Rrel, tHat, K);
      const ok = err <= threshPx;
      mask[i] = ok;
      if (ok) count += 1;
    }
    if (count > bestCount) {
      bestCount = count;
      bestInliers = mask;
      bestT = tHat;
    }
  }

  if (!bestT || bestCount < 2) return null;

  // Refine t from all inliers via stacked cross-product nullspace (use top two singular rows approx)
  const rows: Vec3[] = [];
  for (let i = 0; i < n; i++) {
    if (!bestInliers[i]) continue;
    const c = correspondences[i]!;
    const x0 = vNorm(normalizePixel(c.u0, c.v0, K));
    const x1 = vNorm(normalizePixel(c.u1, c.v1, K));
    rows.push(vCross(x1, qRotate(Rrel, x0)));
  }
  if (rows.length >= 2) {
    // Accumulated A^T A nullspace via cross of first two principal directions (power-ish)
    let acc = vec3();
    for (let i = 0; i + 1 < rows.length; i += 2) {
      const t = vCross(rows[i]!, rows[i + 1]!);
      if (vDot(t, bestT) < 0) {
        acc = { x: acc.x - t.x, y: acc.y - t.y, z: acc.z - t.z };
      } else {
        acc = { x: acc.x + t.x, y: acc.y + t.y, z: acc.z + t.z };
      }
    }
    if (vLen(acc) > 1e-10) bestT = vNorm(acc);
  }

  return {
    tHat: bestT,
    inlierMask: bestInliers,
    inlierRatio: bestCount / n,
    inlierCount: bestCount,
  };
}
