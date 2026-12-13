import { Vec3 } from '../slam/math';

/**
 * Normalize iOS Safari vs Chrome/Android DeviceMotion quirks before IMU fusion.
 *
 * Known issues this module addresses:
 * 1. `DeviceMotionEvent.interval` is in **seconds** on some iOS Safari builds
 *    (e.g. 0.016) vs **milliseconds** on Chrome/Android (16.6).
 * 2. `rotationRate` is in deg/s in browsers (convert to rad/s), AND on iOS
 *    Safari WebKit (`WebCoreMotionManager.mm` → `DeviceMotionClientIOS.mm`)
 *    passes CoreMotion `(x, y, z)` directly into `(alpha, beta, gamma)`
 *    instead of W3C `(z, x, y)` (`alpha=z, beta=x, gamma=y`).
 * 3. Both `acceleration` and `accelerationIncludingGravity` are **negated on
 *    iOS Safari** vs the W3C / Android convention because WebKit forwards
 *    CoreMotion `userAcceleration * g` and `(userAcceleration + gravity) * g`
 *    without inverting CoreMotion's `-specific_force/g` sign.
 * 4. `acceleration` can be `null` on some iOS devices/builds — do not invent
 *    zero vectors.
 * 5. Occasional NaN/Infinity from sensor glitches must not poison pose.
 */

export interface RawDeviceMotionLike {
  rotationRate?: {
    alpha: number | null;
    beta: number | null;
    gamma: number | null;
  } | null;
  acceleration?: {
    x: number | null;
    y: number | null;
    z: number | null;
  } | null;
  accelerationIncludingGravity?: {
    x: number | null;
    y: number | null;
    z: number | null;
  } | null;
  interval?: number | null;
}

export interface NormalizedMotionSample {
  gyro?: Vec3;
  accel?: Vec3;
  accelIncludingGravity?: Vec3;
  /** Sensor interval in milliseconds, if known. */
  intervalMs: number | null;
}

export interface NormalizeMotionOptions {
  isIOS: boolean;
}

/**
 * Convert DeviceMotion interval to milliseconds.
 * Heuristic: values in (0, 1] are treated as seconds (iOS); otherwise ms.
 */
export function normalizeDeviceMotionIntervalMs(
  interval: number | null | undefined,
): number | null {
  if (interval == null || !Number.isFinite(interval) || interval <= 0) return null;
  if (interval <= 1) return interval * 1000;
  return interval;
}

export function scrubFiniteVec3(v: Vec3): Vec3 | null {
  if (!Number.isFinite(v.x) || !Number.isFinite(v.y) || !Number.isFinite(v.z)) return null;
  return v;
}

function readVec3(
  src: { x: number | null; y: number | null; z: number | null } | null | undefined,
  negate: boolean,
): Vec3 | undefined {
  if (!src || src.x == null || src.y == null || src.z == null) return undefined;
  const x = src.x;
  const y = src.y;
  const z = src.z;
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return undefined;
  const s = negate ? -1 : 1;
  return { x: s * x, y: s * y, z: s * z };
}

/**
 * Map DeviceMotion axes into the hardware device-frame IMU sample expected by
 * the rest of the pipeline (+X right, +Y top, +Z out of screen):
 * - gyro in rad/s (iOS: alpha→x, beta→y, gamma→z; W3C: beta→x, gamma→y, alpha→z)
 * - optional linear accel with iOS sign correction
 * - gravity-inclusive accel with iOS sign correction
 */
export function normalizeDeviceMotionSample(
  raw: RawDeviceMotionLike,
  options: NormalizeMotionOptions,
): NormalizedMotionSample {
  const rr = raw.rotationRate;
  let gyro: Vec3 | undefined;
  if (rr && rr.alpha != null && rr.beta != null && rr.gamma != null) {
    const deg2rad = Math.PI / 180;
    const candidate = options.isIOS
      ? {
          x: rr.alpha * deg2rad,
          y: rr.beta * deg2rad,
          z: rr.gamma * deg2rad,
        }
      : {
          x: rr.beta * deg2rad,
          y: rr.gamma * deg2rad,
          z: rr.alpha * deg2rad,
        };
    gyro = scrubFiniteVec3(candidate) ?? undefined;
  }

  // On iOS Safari, WebKit forwards CoreMotion userAcceleration and
  // (userAcceleration + gravity) scaled by +9.80665 without inverting
  // CoreMotion's opposite sign convention, so BOTH fields are negated vs W3C.
  const accel = readVec3(raw.acceleration, options.isIOS);
  const accelIncludingGravity = readVec3(
    raw.accelerationIncludingGravity,
    options.isIOS,
  );

  return {
    gyro,
    accel,
    accelIncludingGravity,
    intervalMs: normalizeDeviceMotionIntervalMs(raw.interval),
  };
}

export interface IosDetectHints {
  maxTouchPoints?: number;
  platform?: string;
}

/** Detect iPhone / iPad / iPod, including iPadOS desktop-class UA. */
export function detectIosLikeUserAgent(
  userAgent: string,
  hints: IosDetectHints = {},
): boolean {
  if (/iPhone|iPad|iPod/i.test(userAgent)) return true;
  // iPadOS 13+ may report as Macintosh with touch
  if (
    /Macintosh/i.test(userAgent) &&
    (hints.platform === 'MacIntel' || /MacIntel/i.test(hints.platform ?? '')) &&
    (hints.maxTouchPoints ?? 0) > 1
  ) {
    return true;
  }
  return false;
}

/** Convenience for browser globals. */
export function detectIosRuntime(
  nav: { userAgent?: string; maxTouchPoints?: number; platform?: string } = {},
): boolean {
  return detectIosLikeUserAgent(nav.userAgent ?? '', {
    maxTouchPoints: nav.maxTouchPoints,
    platform: nav.platform,
  });
}
