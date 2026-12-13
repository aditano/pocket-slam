import { Quat, Vec3, qConj, qRotate, vAdd, vDot, vLen, vNorm, vScale, vSub } from './math';

export interface CameraIntrinsics {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
}

export interface CameraPose {
  position: Vec3;
  orientation: Quat;
}

export interface ImagePoint {
  /** Pixel coordinates in the frame used for tracking. */
  u: number;
  v: number;
  /** Optional RGB sampled from the live frame (0–1). */
  color?: { r: number; g: number; b: number };
  /** Feature id for matching across views. */
  id?: number;
}

export interface TriangulatedPoint {
  position: Vec3;
  color: { r: number; g: number; b: number };
  parallaxDeg: number;
  depth: number;
}

export interface TriangulationOptions {
  minParallaxDeg?: number;
  maxDepth?: number;
  minDepth?: number;
  maxReprojErrorPx?: number;
}

const DEFAULTS: Required<TriangulationOptions> = {
  minParallaxDeg: 2.0,
  maxDepth: 14,
  minDepth: 0.25,
  maxReprojErrorPx: 2.5,
};

/**
 * Two-view midpoint triangulation with cheirality, parallax, and depth filters.
 */
export function triangulateMidpoint(
  poseA: CameraPose,
  poseB: CameraPose,
  pointA: ImagePoint,
  pointB: ImagePoint,
  K: CameraIntrinsics,
  options: TriangulationOptions = {},
): TriangulatedPoint | null {
  const opts = { ...DEFAULTS, ...options };

  const rayA = pixelToRay(pointA.u, pointA.v, K);
  const rayB = pixelToRay(pointB.u, pointB.v, K);

  // Rays in world frame: R * ray_cam  (orientation maps device→world)
  const dirA = vNorm(qRotate(poseA.orientation, rayA));
  const dirB = vNorm(qRotate(poseB.orientation, rayB));

  const originA = poseA.position;
  const originB = poseB.position;

  const mid = closestPointsMidpoint(originA, dirA, originB, dirB);
  if (!mid) return null;

  // Cheirality: point in front of both cameras (ray + camera-frame Z)
  const toA = vSub(mid, originA);
  const toB = vSub(mid, originB);
  if (vDot(toA, dirA) <= 0 || vDot(toB, dirB) <= 0) return null;

  const localA = qRotate(qConj(poseA.orientation), toA);
  const localB = qRotate(qConj(poseB.orientation), toB);
  // Looking along −Z → positive depth is −z
  const zA = -localA.z;
  const zB = -localB.z;
  if (zA < opts.minDepth || zB < opts.minDepth) return null;
  if (zA > opts.maxDepth || zB > opts.maxDepth) return null;

  const depthA = vLen(toA);
  const depthB = vLen(toB);
  const depth = 0.5 * (depthA + depthB);
  if (depth < opts.minDepth || depth > opts.maxDepth) return null;

  // Ray-angle parallax between the two viewing rays (primary gate)
  const parallaxDeg = angleDeg(dirA, dirB);
  const losParallax = angleDeg(vNorm(toA), vNorm(toB));
  const parallax = Math.max(parallaxDeg, losParallax);
  if (parallax < opts.minParallaxDeg) return null;

  // Reprojection check into BOTH keyframes
  const reprojA = projectPoint(mid, poseA, K);
  const reprojB = projectPoint(mid, poseB, K);
  if (!reprojA || !reprojB) return null;
  const errA = Math.hypot(reprojA.u - pointA.u, reprojA.v - pointA.v);
  const errB = Math.hypot(reprojB.u - pointB.u, reprojB.v - pointB.v);
  if (errA > opts.maxReprojErrorPx || errB > opts.maxReprojErrorPx) return null;

  const color = pointB.color ?? pointA.color ?? { r: 0.7, g: 0.8, b: 0.85 };

  return {
    position: mid,
    color: { ...color },
    parallaxDeg: parallax,
    depth,
  };
}

/**
 * Triangulate a set of matched feature pairs between two keyframes.
 */
export function triangulateMatches(
  poseA: CameraPose,
  poseB: CameraPose,
  matches: Array<{ a: ImagePoint; b: ImagePoint }>,
  K: CameraIntrinsics,
  options: TriangulationOptions = {},
): TriangulatedPoint[] {
  const out: TriangulatedPoint[] = [];
  for (const m of matches) {
    const p = triangulateMidpoint(poseA, poseB, m.a, m.b, K, options);
    if (p) out.push(p);
  }
  return out;
}

export function pixelToRay(u: number, v: number, K: CameraIntrinsics): Vec3 {
  // Camera looks along +Z in our convention (OpenCV-like), Y down in image → -Y world-cam
  return vNorm({
    x: (u - K.cx) / K.fx,
    y: -((v - K.cy) / K.fy),
    z: -1, // looking along -Z (OpenGL-ish camera forward)
  });
}

export function projectPoint(
  worldPoint: Vec3,
  pose: CameraPose,
  K: CameraIntrinsics,
): { u: number; v: number } | null {
  // Transform world → camera: p_cam = R^{-1} (p_world - t)
  const local = qRotate(qConj(pose.orientation), vSub(worldPoint, pose.position));
  if (local.z >= -1e-6) return null; // behind camera (we look along -Z)
  const u = K.fx * (local.x / -local.z) + K.cx;
  const v = K.fy * (-local.y / -local.z) + K.cy;
  return { u, v };
}

/**
 * Midpoint of the closest points on two skew rays.
 * Ray1: p1 + t * d1, Ray2: p2 + s * d2
 */
export function closestPointsMidpoint(
  p1: Vec3,
  d1: Vec3,
  p2: Vec3,
  d2: Vec3,
): Vec3 | null {
  const n1 = vNorm(d1);
  const n2 = vNorm(d2);
  const w0 = vSub(p1, p2);

  const a = vDot(n1, n1);
  const b = vDot(n1, n2);
  const c = vDot(n2, n2);
  const d = vDot(n1, w0);
  const e = vDot(n2, w0);

  const denom = a * c - b * b;
  if (Math.abs(denom) < 1e-10) {
    // Nearly parallel — fall back to midpoint along baseline projected
    const mid = vScale(vAdd(p1, p2), 0.5);
    return mid;
  }

  const t = (b * e - c * d) / denom;
  const s = (a * e - b * d) / denom;

  const closest1 = vAdd(p1, vScale(n1, t));
  const closest2 = vAdd(p2, vScale(n2, s));
  return vScale(vAdd(closest1, closest2), 0.5);
}

function angleDeg(a: Vec3, b: Vec3): number {
  const c = Math.min(1, Math.max(-1, vDot(vNorm(a), vNorm(b))));
  return (Math.acos(c) * 180) / Math.PI;
}

/** Estimate simple pinhole intrinsics from frame size + horizontal FOV (deg). */
export function estimateIntrinsics(
  width: number,
  height: number,
  hfovDeg = 60,
): CameraIntrinsics {
  const fx = width / (2 * Math.tan(((hfovDeg / 2) * Math.PI) / 180));
  const fy = fx;
  return { fx, fy, cx: width / 2, cy: height / 2 };
}

/**
 * Square-pixel intrinsics after a uniform cover scale of the sensor into the
 * tracker buffer. `hfovDeg` is the sensor's horizontal field of view (across
 * `srcWidth`), not the destination width — a 90° rotation makes dest-x the
 * sensor's vertical axis, and a second scale would assign that FOV to the
 * wrong axis.
 */
export function intrinsicsFromUniformScale(
  srcWidth: number,
  destWidth: number,
  destHeight: number,
  scale: number,
  hfovDeg = 60,
): CameraIntrinsics {
  const fxSrc = srcWidth / (2 * Math.tan(((hfovDeg / 2) * Math.PI) / 180));
  const f = fxSrc * scale;
  return { fx: f, fy: f, cx: destWidth / 2, cy: destHeight / 2 };
}
