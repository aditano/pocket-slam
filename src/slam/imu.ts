import {
  Quat,
  Vec3,
  Vec3HighPass,
  integrateGyro,
  orientationToQuat,
  qConj,
  qNorm,
  qRotate,
  quat,
  vAdd,
  vLen,
  vNorm,
  vScale,
  vSub,
  vec3,
} from './math';

export interface ImuSample {
  /** Gyroscope angular velocity in rad/s (device frame). */
  gyro?: Vec3;
  /** Linear acceleration excluding gravity (m/s²), if available. */
  accel?: Vec3;
  /** Acceleration including gravity (m/s²). */
  accelIncludingGravity?: Vec3;
  /** DeviceOrientation angles in degrees. */
  orientation?: { alpha: number; beta: number; gamma: number };
  screenAngleDeg?: number;
  timestampMs: number;
}

export interface ImuPose {
  orientation: Quat;
  position: Vec3;
  velocity: Vec3;
}

export interface ImuFusionOptions {
  /** High-pass alpha for linear accel (closer to 1 = less filtering). */
  highPassAlpha?: number;
  /** Speed (m/s) below which ZUPT engages. */
  zuptSpeedThreshold?: number;
  /** Accel magnitude (m/s²) below which ZUPT engages. */
  zuptAccelThreshold?: number;
  /** Velocity damping factor applied each ZUPT frame (0–1). */
  zuptDamping?: number;
  /** Blend weight for optical-flow translation correction [0,1]. */
  visualBlend?: number;
  /** Complementary filter weight for orientation from DeviceOrientation. */
  orientationBlend?: number;
  /** Gravity magnitude (m/s²). */
  gravity?: number;
}

const DEFAULTS: Required<ImuFusionOptions> = {
  highPassAlpha: 0.98,
  zuptSpeedThreshold: 0.08,
  zuptAccelThreshold: 0.35,
  zuptDamping: 0.85,
  visualBlend: 0.35,
  orientationBlend: 0.12,
  gravity: 9.81,
};

/**
 * Fuses gyroscope, accelerometer, and DeviceOrientation into a smooth
 * 3D quaternion pose plus drift-controlled translation estimate.
 */
export class ImuFusion {
  private readonly opts: Required<ImuFusionOptions>;
  private readonly highPass: Vec3HighPass;
  private orientation: Quat = quat();
  private position: Vec3 = vec3();
  private velocity: Vec3 = vec3();
  private lastTs: number | null = null;
  private hasOrientationSeed = false;
  private stationaryFrames = 0;

  constructor(options: ImuFusionOptions = {}) {
    this.opts = { ...DEFAULTS, ...options };
    this.highPass = new Vec3HighPass(this.opts.highPassAlpha);
  }

  reset(pose?: Partial<ImuPose>): void {
    this.orientation = pose?.orientation ? { ...pose.orientation } : quat();
    this.position = pose?.position ? { ...pose.position } : vec3();
    this.velocity = pose?.velocity ? { ...pose.velocity } : vec3();
    this.lastTs = null;
    this.hasOrientationSeed = Boolean(pose?.orientation);
    this.stationaryFrames = 0;
    this.highPass.reset();
  }

  /** Overwrite pose without clearing filters / timestamps (demo ground-truth). */
  setPoseState(pose: Partial<ImuPose>): void {
    if (pose.orientation) {
      this.orientation = { ...pose.orientation };
      this.hasOrientationSeed = true;
    }
    if (pose.position) this.position = { ...pose.position };
    if (pose.velocity) this.velocity = { ...pose.velocity };
  }

  getPose(): ImuPose {
    return {
      orientation: { ...this.orientation },
      position: { ...this.position },
      velocity: { ...this.velocity },
    };
  }

  /**
   * Ingest one IMU / orientation sample.
   * Optional `visualDelta` is a world-frame translation correction from optical flow (meters).
   */
  update(sample: ImuSample, visualDelta?: Vec3): ImuPose {
    const dt =
      this.lastTs == null ? 0 : Math.min(0.05, Math.max(0, (sample.timestampMs - this.lastTs) / 1000));
    this.lastTs = sample.timestampMs;

    this.updateOrientation(sample, dt);
    this.updateTranslation(sample, dt, visualDelta);

    return this.getPose();
  }

  private updateOrientation(sample: ImuSample, dt: number): void {
    if (sample.orientation && isFiniteOrientation(sample.orientation)) {
      const fromDevice = orientationToQuat(
        sample.orientation.alpha,
        sample.orientation.beta,
        sample.orientation.gamma,
        sample.screenAngleDeg ?? 0,
      );
      if (!this.hasOrientationSeed) {
        this.orientation = fromDevice;
        this.hasOrientationSeed = true;
      } else {
        const a = this.opts.orientationBlend;
        this.orientation = qNorm({
          x: this.orientation.x * (1 - a) + fromDevice.x * a,
          y: this.orientation.y * (1 - a) + fromDevice.y * a,
          z: this.orientation.z * (1 - a) + fromDevice.z * a,
          w: this.orientation.w * (1 - a) + fromDevice.w * a,
        });
      }
    }

    const gyro = finiteVec3OrNull(sample.gyro);
    if (gyro && dt > 0) {
      this.orientation = integrateGyro(this.orientation, gyro, dt);
      this.hasOrientationSeed = true;
    }

    // Soft gravity alignment when accelIncludingGravity is present
    const ag = finiteVec3OrNull(sample.accelIncludingGravity);
    if (ag && dt > 0) {
      const gDevice = vNorm(ag);
      const gWorldEst = qRotate(this.orientation, gDevice);
      const target = vec3(0, 1, 0);
      const err = cross(gWorldEst, target);
      const errMag = vLen(err);
      if (errMag > 1e-5) {
        const corr = vScale(vNorm(err), Math.min(0.05, errMag * 0.5) * dt);
        this.orientation = integrateGyro(this.orientation, corr, 1);
      }
    }
  }

  private updateTranslation(sample: ImuSample, dt: number, visualDelta?: Vec3): void {
    if (dt <= 0) return;

    let linear = finiteVec3OrNull(sample.accel) ?? undefined;
    const ag = finiteVec3OrNull(sample.accelIncludingGravity);
    if (!linear && ag) {
      const gWorld = vec3(0, this.opts.gravity, 0);
      const gInDevice = qRotate(qConj(this.orientation), gWorld);
      linear = vSub(ag, gInDevice);
    }

    const safeVisual = finiteVec3OrNull(visualDelta) ?? undefined;

    if (!linear) {
      this.applyZuptAndVisual(vec3(), dt, safeVisual);
      return;
    }

    const filtered = this.highPass.update(linear);
    const worldAccel = qRotate(this.orientation, filtered);

    this.velocity = vAdd(this.velocity, vScale(worldAccel, dt));
    this.applyZuptAndVisual(filtered, dt, safeVisual);
    this.position = vAdd(this.position, vScale(this.velocity, dt));

    // Keep pose finite even if a bad sample slipped through
    if (!isFiniteVec3(this.position) || !isFiniteVec3(this.velocity)) {
      this.position = vec3();
      this.velocity = vec3();
    }
  }

  private applyZuptAndVisual(deviceAccel: Vec3, dt: number, visualDelta?: Vec3): void {
    const speed = vLen(this.velocity);
    const accelMag = vLen(deviceAccel);

    if (speed < this.opts.zuptSpeedThreshold && accelMag < this.opts.zuptAccelThreshold) {
      this.stationaryFrames += 1;
      const damp = Math.pow(this.opts.zuptDamping, Math.min(this.stationaryFrames, 8));
      this.velocity = vScale(this.velocity, damp);
      if (this.stationaryFrames > 3) {
        this.velocity = vScale(this.velocity, 0.5);
      }
    } else {
      this.stationaryFrames = 0;
    }

    if (visualDelta) {
      const blend = this.opts.visualBlend;
      this.position = vAdd(this.position, vScale(visualDelta, blend));
      if (dt > 1e-4) {
        const visualVel = vScale(visualDelta, 1 / dt);
        this.velocity = vAdd(vScale(this.velocity, 1 - blend * 0.5), vScale(visualVel, blend * 0.5));
      }
    }
  }
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function isFiniteVec3(v: Vec3): boolean {
  return Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z);
}

function finiteVec3OrNull(v: Vec3 | undefined | null): Vec3 | null {
  if (!v) return null;
  return isFiniteVec3(v) ? v : null;
}

function isFiniteOrientation(o: { alpha: number; beta: number; gamma: number }): boolean {
  return Number.isFinite(o.alpha) && Number.isFinite(o.beta) && Number.isFinite(o.gamma);
}

/** Convenience: convert pose orientation to Three-friendly tuples. */
export function poseToArrays(pose: ImuPose): {
  position: [number, number, number];
  quaternion: [number, number, number, number];
} {
  return {
    position: [pose.position.x, pose.position.y, pose.position.z],
    quaternion: [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w],
  };
}
