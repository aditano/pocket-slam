import {
  Quat,
  Vec3,
  deviceOrientationToQuat,
  integrateGyro,
  qConj,
  qMul,
  qNlerp,
  qNorm,
  qRotate,
  quat,
  screenRotationQuat,
  vAdd,
  vCross,
  vLen,
  vNorm,
  vScale,
  vSub,
  vec3,
} from './math';

export interface ImuSample {
  /** Gyroscope angular velocity in rad/s (hardware device frame). */
  gyro?: Vec3;
  /** Linear acceleration excluding gravity (m/s², hardware device frame), if available. */
  accel?: Vec3;
  /** Acceleration including gravity (m/s², hardware device frame, W3C sign). */
  accelIncludingGravity?: Vec3;
  /** DeviceOrientation angles in degrees. */
  orientation?: { alpha: number; beta: number; gamma: number };
  screenAngleDeg?: number;
  timestampMs: number;
}

export interface ImuPose {
  /** Camera-to-world orientation quaternion (includes screen.orientation compensation). */
  orientation: Quat;
  position: Vec3;
  velocity: Vec3;
}

export interface VisualMotionHint {
  /** World-frame translational displacement (meters) over `dtSec`. */
  delta?: Vec3;
  /** Elapsed time (seconds) between the vision frames that produced `delta`. */
  dtSec?: number;
  /** True when tracked features show ~0 derotated translational flow (stationary or pure rotation). */
  stationary?: boolean;
  /** True when recent vision frames confirmed active translational flow (prevents false ZUPT during constant-velocity cruising). */
  moving?: boolean;
}

export interface ImuFusionOptions {
  /** High-pass alpha for moving-state bias tracking (closer to 1 = slower bias tracking). */
  highPassAlpha?: number;
  /** Speed (m/s) below which stationary ZUPT snaps velocity strictly to zero. */
  zuptSpeedThreshold?: number;
  /** Unbiased linear accel magnitude (m/s²) below which IMU is considered still. */
  zuptAccelThreshold?: number;
  /** Angular velocity magnitude (rad/s) below which IMU is considered rotationally still. */
  zuptGyroThreshold?: number;
  /** Accel variation (m/s²) below which a flat offset is recognized as static bias/tilt. */
  zuptAccelVarThreshold?: number;
  /** Velocity damping factor applied each ZUPT frame (0–1). */
  zuptDamping?: number;
  /** Linear accel noise deadband (m/s²) suppressed to zero. */
  accelDeadband?: number;
  /** Continuous exponential velocity decay rate (1/s) while moving to prevent coasting. */
  velocityDecay?: number;
  /** Maximum plausible handheld translation speed (m/s). */
  maxSpeed?: number;
  /** Blend weight for optical-flow translation correction [0,1]. */
  visualBlend?: number;
  /** Complementary filter weight for orientation from DeviceOrientation. */
  orientationBlend?: number;
  /** Gravity magnitude (m/s²). */
  gravity?: number;
}

const DEFAULTS: Required<ImuFusionOptions> = {
  highPassAlpha: 0.985,
  zuptSpeedThreshold: 0.08,
  zuptAccelThreshold: 0.28,
  zuptGyroThreshold: 0.2,
  zuptAccelVarThreshold: 0.12,
  zuptDamping: 0.65,
  accelDeadband: 0.08,
  velocityDecay: 0.7,
  maxSpeed: 2.5,
  visualBlend: 0.35,
  orientationBlend: 0.25,
  gravity: 9.81,
};

const MAX_LINEAR_ACCEL_MPS2 = 15;
const STATIC_CONSTANT_FRAMES_REQUIRED = 10;

/**
 * Fuses gyroscope, accelerometer, DeviceOrientation, and visual motion hints
 * into a 3D camera quaternion pose plus drift-controlled translation estimate.
 *
 * Frame separation:
 * - `deviceOrientation` maps hardware IMU axes (+X right, +Y top, +Z out of screen)
 *   to world (+X East, +Y Up, -Z North). All IMU vectors (gyro, accel, gravity)
 *   are processed in this frame regardless of `screenAngleDeg`.
 * - Exposed camera orientation applies `screenRotationQuat(screenAngleDeg)` on
 *   the right so the upright camera frame aligns with world axes in portrait,
 *   landscape, and foldable orientations.
 */
export class ImuFusion {
  private readonly opts: Required<ImuFusionOptions>;
  private deviceOrientation: Quat = quat();
  private screenAngleDeg = 0;
  private position: Vec3 = vec3();
  private velocity: Vec3 = vec3();
  private accelBias: Vec3 = vec3();
  private linearEma: Vec3 = vec3();
  private hasBiasInit = false;
  private lastTs: number | null = null;
  private hasOrientationSeed = false;
  private stationaryFrames = 0;
  private staticConstantFrames = 0;
  private lastStationary = false;

  constructor(options: ImuFusionOptions = {}) {
    this.opts = { ...DEFAULTS, ...options };
  }

  reset(pose?: Partial<ImuPose>): void {
    this.screenAngleDeg = 0;
    this.deviceOrientation = pose?.orientation ? qNorm({ ...pose.orientation }) : quat();
    this.position = pose?.position ? { ...pose.position } : vec3();
    this.velocity = pose?.velocity ? { ...pose.velocity } : vec3();
    this.accelBias = vec3();
    this.linearEma = vec3();
    this.hasBiasInit = false;
    this.lastTs = null;
    this.hasOrientationSeed = Boolean(pose?.orientation);
    this.stationaryFrames = 0;
    this.staticConstantFrames = 0;
    this.lastStationary = false;
  }

  /** Overwrite pose without clearing filters / timestamps (demo ground-truth). */
  setPoseState(pose: Partial<ImuPose>): void {
    if (pose.orientation) {
      const qCam = qNorm({ ...pose.orientation });
      this.deviceOrientation =
        this.screenAngleDeg === 0
          ? qCam
          : qNorm(qMul(qCam, qConj(screenRotationQuat(this.screenAngleDeg))));
      this.hasOrientationSeed = true;
    }
    if (pose.position) this.position = { ...pose.position };
    if (pose.velocity) this.velocity = { ...pose.velocity };
  }

  getPose(): ImuPose {
    const orientation =
      this.screenAngleDeg === 0
        ? { ...this.deviceOrientation }
        : qNorm(qMul(this.deviceOrientation, screenRotationQuat(this.screenAngleDeg)));
    return {
      orientation,
      position: { ...this.position },
      velocity: { ...this.velocity },
    };
  }

  /** Current estimated hardware device-frame accelerometer bias (m/s²). */
  getAccelBias(): Vec3 {
    return { ...this.accelBias };
  }

  /** True if the most recent update was classified as translationally stationary (ZUPT active). */
  isStationary(): boolean {
    return this.lastStationary;
  }

  /**
   * Ingest one IMU / orientation sample.
   * Optional `visualHint` accepts either a legacy world-frame `Vec3` delta or
   * a `VisualMotionHint` carrying delta, elapsed vision `dtSec`, and `stationary`.
   */
  update(sample: ImuSample, visualHint?: Vec3 | VisualMotionHint): ImuPose {
    const dt =
      this.lastTs == null ? 0 : Math.min(0.05, Math.max(0, (sample.timestampMs - this.lastTs) / 1000));
    this.lastTs = sample.timestampMs;

    this.updateOrientation(sample, dt);
    this.updateTranslation(sample, dt, parseVisualHint(visualHint));

    return this.getPose();
  }

  private updateOrientation(sample: ImuSample, dt: number): void {
    if (sample.screenAngleDeg != null && Number.isFinite(sample.screenAngleDeg)) {
      this.screenAngleDeg = sample.screenAngleDeg;
    }

    const hasOrient = Boolean(sample.orientation && isFiniteOrientation(sample.orientation));
    const gyro = finiteVec3OrNull(sample.gyro);

    if (hasOrient && !this.hasOrientationSeed) {
      this.deviceOrientation = deviceOrientationToQuat(
        sample.orientation!.alpha,
        sample.orientation!.beta,
        sample.orientation!.gamma,
      );
      this.hasOrientationSeed = true;
    } else {
      // Predict step: integrate device-frame gyro before blending toward absolute attitude
      if (gyro && dt > 0) {
        this.deviceOrientation = integrateGyro(this.deviceOrientation, gyro, dt);
        this.hasOrientationSeed = true;
      }

      // Correction step: shortest-path nlerp toward DeviceOrientation (OS AHRS)
      if (hasOrient) {
        const fromDevice = deviceOrientationToQuat(
          sample.orientation!.alpha,
          sample.orientation!.beta,
          sample.orientation!.gamma,
        );
        this.deviceOrientation = qNlerp(
          this.deviceOrientation,
          fromDevice,
          this.opts.orientationBlend,
        );
      }
    }

    // Gravity tilt alignment when DeviceOrientation is absent and |ag| ≈ g (quasi-static)
    const ag = finiteVec3OrNull(sample.accelIncludingGravity);
    if (!hasOrient && ag && dt > 0) {
      const agMag = vLen(ag);
      const g = this.opts.gravity;
      if (agMag > 1e-3 && Math.abs(agMag - g) < 1.2) {
        const gDevice = vScale(ag, 1 / agMag);
        const gWorldEst = qRotate(this.deviceOrientation, gDevice);
        const target = vec3(0, 1, 0);
        const errWorld = vCross(gWorldEst, target);
        const errMag = vLen(errWorld);
        if (errMag > 1e-5) {
          // integrateGyro expects body/device-frame angular correction
          const errDevice = qRotate(qConj(this.deviceOrientation), errWorld);
          const corr = vScale(vNorm(errDevice), Math.min(0.15, errMag * 0.8) * dt);
          this.deviceOrientation = integrateGyro(this.deviceOrientation, corr, 1);
        }
      }
    }
  }

  private updateTranslation(sample: ImuSample, dt: number, visual: ParsedVisualHint): void {
    const rawAccel = finiteVec3OrNull(sample.accel);
    const ag = finiteVec3OrNull(sample.accelIncludingGravity);
    let rawLinear: Vec3 | null = rawAccel;
    if (!rawLinear && ag) {
      const gWorld = vec3(0, this.opts.gravity, 0);
      const gInDevice = qRotate(qConj(this.deviceOrientation), gWorld);
      rawLinear = vSub(ag, gInDevice);
    }

    // Seed bias & EMA on the first linear sample (even at dt === 0) so static
    // startup bias or tilt leakage does not create an initial velocity impulse.
    if (rawLinear && !this.hasBiasInit) {
      this.accelBias = { ...rawLinear };
      this.linearEma = { ...rawLinear };
      this.hasBiasInit = true;
    }

    if (dt <= 0) return;

    const zuptEnabled = this.opts.zuptAccelThreshold > 0 || this.opts.zuptSpeedThreshold > 0;
    const hasVisualTranslation =
      visual.moving || Boolean(visual.delta && vLen(visual.delta) > 1e-4);

    if (!rawLinear) {
      const isStationary = visual.stationary || (zuptEnabled && !hasVisualTranslation);
      this.lastStationary = isStationary;
      this.applyVelocityAndVisual(dt, isStationary, zuptEnabled, visual);
      this.position = vAdd(this.position, vScale(this.velocity, dt));
      this.ensureFinitePose();
      return;
    }

    // Short-window EMA detects flat/constant tilt-leakage offsets regardless of magnitude
    const alphaEma = 1 - Math.exp(-dt / 0.15);
    const devFromEma = vLen(vSub(rawLinear, this.linearEma));
    this.linearEma = vAdd(vScale(this.linearEma, 1 - alphaEma), vScale(rawLinear, alphaEma));

    const gyro = finiteVec3OrNull(sample.gyro);
    const gyroMag = gyro ? vLen(gyro) : 0;
    const preUnbiased = vSub(rawLinear, this.accelBias);
    const preUnbiasedMag = vLen(preUnbiased);

    if (
      devFromEma < this.opts.zuptAccelVarThreshold &&
      gyroMag < this.opts.zuptGyroThreshold &&
      !hasVisualTranslation
    ) {
      this.staticConstantFrames += 1;
    } else {
      this.staticConstantFrames = 0;
    }

    // ZUPT relies on raw sensor stillness (not integrated speed) so velocity
    // drift can never permanently lock ZUPT out.
    const imuStill =
      zuptEnabled &&
      !hasVisualTranslation &&
      gyroMag < this.opts.zuptGyroThreshold &&
      (preUnbiasedMag < this.opts.zuptAccelThreshold ||
        this.staticConstantFrames >= STATIC_CONSTANT_FRAMES_REQUIRED);

    const isStationary = visual.stationary || imuStill;
    this.lastStationary = isStationary;

    // Online bias tracking: fast convergence when IMU is physically still,
    // gentle leak while moving so real 0.5–1.5s acceleration pulses aren't attenuated.
    if (imuStill) {
      const betaStill = 1 - Math.exp(-dt / 0.25);
      this.accelBias = vAdd(vScale(this.accelBias, 1 - betaStill), vScale(rawLinear, betaStill));
    } else {
      const moveAlpha = visual.moving
        ? Math.max(this.opts.highPassAlpha, 0.995)
        : this.opts.highPassAlpha;
      const betaMove = Math.max(0, 1 - Math.pow(moveAlpha, dt * 60));
      this.accelBias = vAdd(vScale(this.accelBias, 1 - betaMove), vScale(rawLinear, betaMove));
    }

    const unbiased = vSub(rawLinear, this.accelBias);

    if (!isStationary) {
      const deadband = zuptEnabled ? this.opts.accelDeadband : 0;
      const mag = vLen(unbiased);
      if (mag > deadband) {
        const effectiveMag = Math.min(mag - deadband, MAX_LINEAR_ACCEL_MPS2);
        const effectiveDev = vScale(unbiased, effectiveMag / mag);
        const worldAccel = qRotate(this.deviceOrientation, effectiveDev);
        this.velocity = vAdd(this.velocity, vScale(worldAccel, dt));
      }
    }

    this.applyVelocityAndVisual(dt, isStationary, zuptEnabled, visual);
    this.position = vAdd(this.position, vScale(this.velocity, dt));
    this.ensureFinitePose();
  }

  private applyVelocityAndVisual(
    dt: number,
    isStationary: boolean,
    zuptEnabled: boolean,
    visual: ParsedVisualHint,
  ): void {
    if (isStationary) {
      this.stationaryFrames += 1;
      const damp = Math.pow(this.opts.zuptDamping, Math.min(this.stationaryFrames, 8));
      this.velocity = vScale(this.velocity, damp);
      if (this.stationaryFrames >= 3) {
        this.velocity = vScale(this.velocity, 0.4);
      }
      if (
        this.stationaryFrames >= 4 &&
        vLen(this.velocity) < Math.max(this.opts.zuptSpeedThreshold, 0.05)
      ) {
        this.velocity = vec3();
      }
    } else {
      this.stationaryFrames = 0;
      if (zuptEnabled && this.opts.velocityDecay > 0) {
        const decay = visual.moving ? this.opts.velocityDecay * 0.45 : this.opts.velocityDecay;
        this.velocity = vScale(this.velocity, Math.exp(-decay * dt));
      }
    }

    if (visual.delta) {
      const blend = this.opts.visualBlend;
      this.position = vAdd(this.position, vScale(visual.delta, blend));
      const vDt = Math.max(visual.dtSec ?? dt, 1e-3);
      const visualVel = vScale(visual.delta, 1 / vDt);
      this.velocity = vAdd(vScale(this.velocity, 1 - blend * 0.5), vScale(visualVel, blend * 0.5));
    }

    const speed = vLen(this.velocity);
    if (speed > this.opts.maxSpeed && this.opts.maxSpeed > 0) {
      this.velocity = vScale(this.velocity, this.opts.maxSpeed / speed);
    }
  }

  private ensureFinitePose(): void {
    if (!isFiniteVec3(this.position) || !isFiniteVec3(this.velocity)) {
      this.position = vec3();
      this.velocity = vec3();
    }
  }
}

interface ParsedVisualHint {
  delta?: Vec3;
  dtSec?: number;
  stationary: boolean;
  moving: boolean;
}

function parseVisualHint(hint?: Vec3 | VisualMotionHint): ParsedVisualHint {
  if (!hint) return { stationary: false, moving: false };
  if ('x' in hint && 'y' in hint && 'z' in hint) {
    return {
      delta: finiteVec3OrNull(hint) ?? undefined,
      stationary: false,
      moving: false,
    };
  }
  const dtSec =
    hint.dtSec != null && Number.isFinite(hint.dtSec) && hint.dtSec > 0 ? hint.dtSec : undefined;
  return {
    delta: finiteVec3OrNull(hint.delta) ?? undefined,
    dtSec,
    stationary: Boolean(hint.stationary),
    moving: Boolean(hint.moving),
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
