/** Shared math helpers for SLAM (no Three.js dependency for unit tests). */

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface Quat {
  x: number;
  y: number;
  z: number;
  w: number;
}

export function vec3(x = 0, y = 0, z = 0): Vec3 {
  return { x, y, z };
}

export function quat(x = 0, y = 0, z = 0, w = 1): Quat {
  return { x, y, z, w };
}

export function vAdd(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z };
}

export function vSub(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

export function vScale(a: Vec3, s: number): Vec3 {
  return { x: a.x * s, y: a.y * s, z: a.z * s };
}

export function vDot(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

export function vCross(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

export function vLen(a: Vec3): number {
  return Math.hypot(a.x, a.y, a.z);
}

export function vNorm(a: Vec3): Vec3 {
  const l = vLen(a);
  if (l < 1e-12) return { x: 0, y: 0, z: 0 };
  return vScale(a, 1 / l);
}

export function qMul(a: Quat, b: Quat): Quat {
  return {
    w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
  };
}

export function qConj(q: Quat): Quat {
  return { x: -q.x, y: -q.y, z: -q.z, w: q.w };
}

export function qNorm(q: Quat): Quat {
  const l = Math.hypot(q.x, q.y, q.z, q.w);
  if (l < 1e-12) return { x: 0, y: 0, z: 0, w: 1 };
  return { x: q.x / l, y: q.y / l, z: q.z / l, w: q.w / l };
}

export function qDot(a: Quat, b: Quat): number {
  return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

/**
 * Shortest-path normalized linear interpolation between two unit quaternions.
 * Negates `b` when `dot(a, b) < 0` so blending never takes the long ~360° arc.
 */
export function qNlerp(a: Quat, b: Quat, t: number): Quat {
  const sign = qDot(a, b) < 0 ? -1 : 1;
  return qNorm({
    x: a.x * (1 - t) + sign * b.x * t,
    y: a.y * (1 - t) + sign * b.y * t,
    z: a.z * (1 - t) + sign * b.z * t,
    w: a.w * (1 - t) + sign * b.w * t,
  });
}

/** Rotate vector by quaternion. */
export function qRotate(q: Quat, v: Vec3): Vec3 {
  const qv: Quat = { x: v.x, y: v.y, z: v.z, w: 0 };
  const r = qMul(qMul(q, qv), qConj(q));
  return { x: r.x, y: r.y, z: r.z };
}

/** World-Y yaw of the camera forward axis (body −Z). 0 when forward is world −Z. */
export function yawAboutWorldY(q: Quat): number {
  const fwd = qRotate(q, { x: 0, y: 0, z: -1 });
  return Math.atan2(fwd.x, -fwd.z);
}

/** Pure yaw about world +Y. */
export function qYaw(rad: number): Quat {
  const h = rad / 2;
  return { x: 0, y: Math.sin(h), z: 0, w: Math.cos(h) };
}

/** Integrate angular velocity (rad/s) into quaternion over dt seconds. */
export function integrateGyro(q: Quat, gyro: Vec3, dt: number): Quat {
  const half = 0.5 * dt;
  const dq: Quat = {
    w: -half * (gyro.x * q.x + gyro.y * q.y + gyro.z * q.z),
    x: half * (gyro.x * q.w + gyro.z * q.y - gyro.y * q.z),
    y: half * (gyro.y * q.w - gyro.z * q.x + gyro.x * q.z),
    z: half * (gyro.z * q.w + gyro.y * q.x - gyro.x * q.y),
  };
  return qNorm({
    x: q.x + dq.x,
    y: q.y + dq.y,
    z: q.z + dq.z,
    w: q.w + dq.w,
  });
}

/**
 * Fixed extrinsic: DeviceOrientation reports the *screen* frame (Z out of
 * glass toward the user). Multiply on the right by qX(-90°) — same offset as
 * Three.js DeviceOrientationControls — so the rear-camera optical axis (−Z)
 * is horizontal when the phone is upright (beta ≈ 90°), not pointed at the
 * ceiling.
 */
const CAMERA_FROM_DEVICE: Quat = {
  x: -Math.SQRT1_2,
  y: 0,
  z: 0,
  w: Math.SQRT1_2,
};

/**
 * Screen-rotation quaternion mapping screen/upright-camera axes into the
 * hardware device frame: qZ(−screenAngleDeg).
 */
export function screenRotationQuat(screenAngleDeg: number): Quat {
  const s = (-screenAngleDeg * Math.PI) / 180;
  return { x: 0, y: 0, z: Math.sin(s / 2), w: Math.cos(s / 2) };
}

/**
 * Build world-from-hardware-device quaternion from DeviceOrientation
 * alpha/beta/gamma (deg), WITHOUT screen.orientation compensation.
 *
 * Maps hardware IMU axes (+X right, +Y top, +Z out of screen in natural
 * portrait) into the Y-up Three.js world frame (+X East, +Y Up, −Z North):
 *   R_world_from_dev = RotX(−90°) · RotZ(α) · RotX(β) · RotY(γ)
 *                    = RotY(α) · RotX(β) · RotZ(−γ) · RotX(−90°)
 *
 * Use this for rotating hardware IMU vectors (gyro, accel, gravity).
 */
export function deviceOrientationToQuat(
  alphaDeg: number,
  betaDeg: number,
  gammaDeg: number,
): Quat {
  const a = (alphaDeg * Math.PI) / 180;
  const b = (betaDeg * Math.PI) / 180;
  const g = (-gammaDeg * Math.PI) / 180;

  const cA = Math.cos(a / 2);
  const sA = Math.sin(a / 2);
  const cB = Math.cos(b / 2);
  const sB = Math.sin(b / 2);
  const cG = Math.cos(g / 2);
  const sG = Math.sin(g / 2);

  // YXZ: q = qY(alpha) * qX(beta) * qZ(-gamma)
  const qY: Quat = { x: 0, y: sA, z: 0, w: cA };
  const qX: Quat = { x: sB, y: 0, z: 0, w: cB };
  const qZ: Quat = { x: 0, y: 0, z: sG, w: cG };
  const q = qMul(qMul(qY, qX), qZ);

  // ENU/screen frame → Y-up world-from-hardware-device frame
  return qNorm(qMul(q, CAMERA_FROM_DEVICE));
}

/**
 * Build world-from-camera quaternion from DeviceOrientation alpha/beta/gamma (deg).
 *
 * Matches the Three.js DeviceOrientationControls convention:
 *   euler(beta, alpha, −gamma, 'YXZ') * qX(−90°) * qZ(−screenAngle)
 * so that yawing an upright phone (changing alpha) pans the optical axis in
 * the horizontal plane, pitching (beta) tilts elevation, and screen.orientation
 * aligns camera +X/+Y with the upright viewport.
 */
export function orientationToQuat(
  alphaDeg: number,
  betaDeg: number,
  gammaDeg: number,
  screenAngleDeg = 0,
): Quat {
  const qDev = deviceOrientationToQuat(alphaDeg, betaDeg, gammaDeg);
  if (!screenAngleDeg) return qDev;
  return qNorm(qMul(qDev, screenRotationQuat(screenAngleDeg)));
}

/** First-order high-pass filter for a scalar signal. */
export class HighPassFilter {
  private prevIn = 0;
  private prevOut = 0;
  private initialized = false;

  constructor(private readonly alpha: number) {}

  reset(): void {
    this.prevIn = 0;
    this.prevOut = 0;
    this.initialized = false;
  }

  update(value: number): number {
    if (!this.initialized) {
      this.prevIn = value;
      this.prevOut = 0;
      this.initialized = true;
      return 0;
    }
    const out = this.alpha * (this.prevOut + value - this.prevIn);
    this.prevIn = value;
    this.prevOut = out;
    return out;
  }
}

export class Vec3HighPass {
  private readonly fx: HighPassFilter;
  private readonly fy: HighPassFilter;
  private readonly fz: HighPassFilter;

  constructor(alpha: number) {
    this.fx = new HighPassFilter(alpha);
    this.fy = new HighPassFilter(alpha);
    this.fz = new HighPassFilter(alpha);
  }

  reset(): void {
    this.fx.reset();
    this.fy.reset();
    this.fz.reset();
  }

  update(v: Vec3): Vec3 {
    return {
      x: this.fx.update(v.x),
      y: this.fy.update(v.y),
      z: this.fz.update(v.z),
    };
  }
}
