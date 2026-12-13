import {
  Quat,
  Vec3,
  deviceOrientationToQuat,
  integrateGyro,
  qConj,
  qMul,
  qNorm,
  qRotate,
  qYaw,
  quat,
  screenRotationQuat,
  vAdd,
  vCross,
  vLen,
  vNorm,
  vScale,
  vSub,
  vec3,
  yawAboutWorldY,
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
  /** Kept for existing callers. Bias is updated only while the IMU is still. */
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
  /** Kept for existing callers. Velocity is not decayed on frames that are not still. */
  velocityDecay?: number;
  /** Maximum plausible handheld translation speed (m/s). */
  maxSpeed?: number;
  /** Blend weight for optical-flow translation correction [0,1]. */
  visualBlend?: number;
  /** Kept for existing callers. Compass yaw is locked once and is not blended per sample. */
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
/** Integrate long samples in pieces no larger than this (seconds). */
const INTEGRATION_SUBSTEP_S = 0.02;
/**
 * A hitch longer than this is a pause, not a motion sample. Shorter gaps
 * (including 10 Hz / 100 ms) are integrated in full instead of clamped to 50 ms.
 */
const MAX_INTEGRATION_GAP_S = 1;
/** Sensor-quiet cruise may coast this long before ZUPT may erase speed. */
const ZUPT_SUSTAINED_STILL_S = 0.5;
const GYRO_BIAS_TAU_S = 2.5;
const GYRO_BIAS_CAP_RAD_S = 0.15;

/**
 * Fuses gyroscope, accelerometer, DeviceOrientation, and visual motion hints
 * into a 3D camera quaternion pose plus drift-controlled translation estimate.
 *
 * Attitude: the first real DeviceOrientation snaps the pose and locks yaw.
 * After that, yaw comes from debiased gyro only — compass alpha is not blended
 * back into the world frame. Gyro before that snap is not a valid attitude.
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
  private roomFrameLocked = false;
  private gyroBias: Vec3 = vec3();
  private skipGyroOnce = false;
  private stationaryFrames = 0;
  private stationaryTime = 0;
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
    this.roomFrameLocked = Boolean(pose?.orientation);
    this.gyroBias = vec3();
    this.skipGyroOnce = false;
    this.stationaryFrames = 0;
    this.stationaryTime = 0;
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
      this.roomFrameLocked = true;
    }
    if (pose.position) this.position = { ...pose.position };
    if (pose.velocity) this.velocity = { ...pose.velocity };
  }

  /** True after the first DeviceOrientation (or an explicit pose) has locked yaw. */
  isRoomFrameLocked(): boolean {
    return this.roomFrameLocked;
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
    // A NaN timestamp used to poison lastTs and zero the live pose forever.
    if (!Number.isFinite(sample.timestampMs)) return this.getPose();

    const dt = this.consumeDt(sample.timestampMs);
    const visual = parseVisualHint(visualHint);
    if (dt <= INTEGRATION_SUBSTEP_S) {
      this.integrateSample(sample, dt, visual, true);
    } else {
      const total = Math.min(dt, MAX_INTEGRATION_GAP_S);
      const steps = Math.max(1, Math.ceil(total / INTEGRATION_SUBSTEP_S));
      const h = total / steps;
      for (let i = 0; i < steps; i++) {
        this.integrateSample(sample, h, visual, i === steps - 1);
      }
    }

    return this.getPose();
  }

  /** Wall-clock gap since the previous finite sample. Non-positive gaps integrate nothing. */
  private consumeDt(timestampMs: number): number {
    const dt =
      this.lastTs == null ? 0 : Math.max(0, (timestampMs - this.lastTs) / 1000);
    this.lastTs = timestampMs;
    if (!Number.isFinite(dt)) return 0;
    return dt;
  }

  private integrateSample(
    sample: ImuSample,
    dt: number,
    visual: ParsedVisualHint,
    applyVisualDelta: boolean,
  ): void {
    this.updateOrientation(sample, dt);
    const stepVisual = applyVisualDelta ? visual : { ...visual, delta: undefined };
    this.updateTranslation(sample, dt, stepVisual);
  }

  private updateOrientation(sample: ImuSample, dt: number): void {
    if (sample.screenAngleDeg != null && Number.isFinite(sample.screenAngleDeg)) {
      this.screenAngleDeg = sample.screenAngleDeg;
    }

    const hasOrient = Boolean(sample.orientation && isFiniteOrientation(sample.orientation));
    const gyro = finiteVec3OrNull(sample.gyro);
    const ag = finiteVec3OrNull(sample.accelIncludingGravity);

    if (!this.roomFrameLocked) {
      if (hasOrient) {
        // Identity-plus-gyro is ~90° off a flat phone. Snap the first real
        // orientation, then drop compass yaw so the room axes stay put.
        this.lockRoomFrame(sample.orientation!.alpha, sample.orientation!.beta, sample.orientation!.gamma);
        this.skipGyroOnce = true;
      } else if (ag && dt > 0) {
        this.correctTiltFromSpecificForce(ag, dt);
        return;
      } else {
        return;
      }
    }

    // After the lock, do not nlerp yaw toward compass alpha. Integrate gyro only.
    if (!this.skipGyroOnce && gyro && dt > 0) {
      const debiased = vSub(gyro, this.gyroBias);
      this.deviceOrientation = integrateGyro(this.deviceOrientation, debiased, dt);
    }
    this.skipGyroOnce = false;

    // Tilt-only assist when the OS attitude is absent (accel-only startup).
    if (!hasOrient && ag && dt > 0) {
      this.correctTiltFromSpecificForce(ag, dt);
    }
  }

  /** Snap to DeviceOrientation once, remove world yaw, and drop any pre-lock bias. */
  private lockRoomFrame(alpha: number, beta: number, gamma: number): void {
    const q = deviceOrientationToQuat(alpha, beta, gamma);
    // yawAboutWorldY(qY(θ)) is −θ, so left-multiplying by qYaw(that) cancels it.
    const align = qYaw(yawAboutWorldY(q));
    this.deviceOrientation = qNorm(qMul(align, q));
    this.roomFrameLocked = true;
    this.accelBias = vec3();
    this.linearEma = vec3();
    this.hasBiasInit = false;
    this.gyroBias = vec3();
    this.velocity = vec3();
    this.position = vec3();
    this.stationaryFrames = 0;
    this.stationaryTime = 0;
    this.staticConstantFrames = 0;
  }

  /** Pull estimated up toward world +Y. The cross product is horizontal, so yaw is unchanged. */
  private correctTiltFromSpecificForce(ag: Vec3, dt: number): void {
    const agMag = vLen(ag);
    const g = this.opts.gravity;
    if (!(agMag > 1e-3 && Math.abs(agMag - g) < 1.2)) return;
    const gDevice = vScale(ag, 1 / agMag);
    const gWorldEst = qRotate(this.deviceOrientation, gDevice);
    const errWorld = vCross(gWorldEst, vec3(0, 1, 0));
    const errMag = vLen(errWorld);
    if (errMag <= 1e-5) return;
    const errDevice = qRotate(qConj(this.deviceOrientation), errWorld);
    const corr = vScale(vNorm(errDevice), Math.min(0.15, errMag * 0.8) * dt);
    this.deviceOrientation = integrateGyro(this.deviceOrientation, corr, 1);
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

    // Gyro-before-orientation leaves an identity attitude ~90° off. Do not seed
    // a bias or integrate until the first real orientation has locked the room.
    if (!this.roomFrameLocked) {
      this.lastStationary = false;
      return;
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

    // Bias tracks only while the sensors are still. A moving-state high-pass
    // (highPassAlpha ~0.985) copies a step into accelBias and plays it backward.
    if (imuStill) {
      const betaStill = 1 - Math.exp(-dt / 0.25);
      this.accelBias = vAdd(vScale(this.accelBias, 1 - betaStill), vScale(rawLinear, betaStill));
      if (gyro) {
        const betaGyro = 1 - Math.exp(-dt / GYRO_BIAS_TAU_S);
        this.gyroBias = vAdd(vScale(this.gyroBias, 1 - betaGyro), vScale(gyro, betaGyro));
        const biasMag = vLen(this.gyroBias);
        if (biasMag > GYRO_BIAS_CAP_RAD_S) {
          this.gyroBias = vScale(this.gyroBias, GYRO_BIAS_CAP_RAD_S / biasMag);
        }
      }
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
    if (isStationary && (zuptEnabled || visual.stationary)) {
      this.stationaryFrames += 1;
      this.stationaryTime += dt;
      const speed = vLen(this.velocity);
      const thresh = Math.max(this.opts.zuptSpeedThreshold, 0.05);
      // A constant-speed walk is sensor-quiet. Do not erase that cruise in the
      // first still frames. Damp when speed is already small, vision says the
      // phone is still, or the quiet interval has lasted ~0.5 s.
      const dampCruise =
        visual.stationary || speed <= thresh || this.stationaryTime >= ZUPT_SUSTAINED_STILL_S;
      if (dampCruise) {
        const damp = Math.pow(this.opts.zuptDamping, Math.min(this.stationaryFrames, 8));
        this.velocity = vScale(this.velocity, damp);
        if (this.stationaryFrames >= 3) {
          this.velocity = vScale(this.velocity, 0.4);
        }
        if (this.stationaryFrames >= 4 && vLen(this.velocity) < thresh) {
          this.velocity = vec3();
        }
      }
    } else {
      this.stationaryFrames = 0;
      this.stationaryTime = 0;
      // velocityDecay used to high-pass a real step and reverse it on the stop.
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
