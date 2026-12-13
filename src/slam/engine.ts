import { ImuFusion, ImuSample, ImuPose } from './imu';
import { Quat, Vec3, qRotate, vAdd, vDot, vLen, vNorm, vScale, vSub } from './math';
import {
  derotateOpticalFlow,
  estimateTranslation2PtRansac,
  relativeRotation,
  translationalFlowToWorldDelta,
} from './motion';
import {
  CameraIntrinsics,
  CameraPose,
  ImagePoint,
  estimateIntrinsics,
  intrinsicsFromUniformScale,
  triangulateMatches,
} from './triangulator';
import { TrackedFeature, VisionFrameResult, VisionTracker } from './vision';
import { MapPoint, VoxelMap } from './voxelMap';

export interface Keyframe {
  id: number;
  pose: CameraPose;
  features: Array<ImagePoint & { id: number }>;
  timestampMs: number;
}

export interface EngineTelemetry {
  points: number;
  keyframes: number;
  fps: number;
  features: number;
  /** Recent IMU sample rate (Hz), 0 when unknown. */
  imuHz: number;
  paused: boolean;
  mode: 'live' | 'demo';
}

export interface SlamEngineOptions {
  visionWidth?: number;
  visionHeight?: number;
  voxelResolution?: number;
  keyframeTranslation?: number;
  keyframeRotationDeg?: number;
  visionHz?: number;
}

export type TrajectoryPoint = { x: number; y: number; z: number; t: number };

/**
 * Orchestrates IMU fusion, visual tracking, keyframing, triangulation, and voxel map.
 *
 * Critical geometric invariants:
 * 1. Optical flow is derotated with IMU R_rel before any translation / VO assist.
 * 2. Pure rotation MUST NOT fabricate baseline or trigger triangulation.
 * 3. Triangulation requires real baseline + parallax / reprojection / cheirality gates.
 */
export class SlamEngine {
  readonly imu: ImuFusion;
  readonly vision: VisionTracker;
  readonly map: VoxelMap;
  intrinsics: CameraIntrinsics;

  private keyframes: Keyframe[] = [];
  private trajectory: TrajectoryPoint[] = [];
  private paused = false;
  private mode: 'live' | 'demo' = 'live';
  private lastVisionMs = 0;
  private frameTimes: number[] = [];
  private nextKfId = 1;
  private lastPose: ImuPose;
  private readonly visionPeriodMs: number;
  private readonly kfTrans: number;
  private readonly kfRotDeg: number;
  private imuTimestamps: number[] = [];
  private colorSampler: ((u: number, v: number) => { r: number; g: number; b: number }) | null =
    null;

  /** Orientation at the previous vision frame (for flow derotation). */
  private prevVisionOrientation: Quat | null = null;
  /** Timestamp of the previous vision frame (for metric VO velocity scaling). */
  private prevVisionTimestampMs: number | null = null;
  /** Derotated world-frame VO delta waiting to be consumed by stepImu. */
  private pendingVisualDelta: { delta: Vec3; dtSec: number } | null = null;
  /** Visual motion state from the latest tracked vision frame (held briefly between vision frames). */
  private lastVisualMotion: 'unknown' | 'stationary' | 'moving' = 'unknown';
  private lastVisualMotionMs = -Infinity;
  private framesSincePrune = 0;

  constructor(options: SlamEngineOptions = {}) {
    const vw = options.visionWidth ?? 160;
    const vh = options.visionHeight ?? 120;
    this.imu = new ImuFusion({
      zuptSpeedThreshold: 0.08,
      zuptAccelThreshold: 0.28,
      // Lower blend — derotated flow is trusted only as a gentle assist
      visualBlend: 0.28,
    });
    this.vision = new VisionTracker({ width: vw, height: vh, searchRadius: 8, fbMaxErrorPx: 1.5 });
    this.map = new VoxelMap({ resolution: options.voxelResolution ?? 0.04 });
    this.intrinsics = estimateIntrinsics(vw, vh, 60);
    this.visionPeriodMs = 1000 / (options.visionHz ?? 18);
    // Require genuine handheld translation before triangulating (~0.12 m
    // yields ≥2° parallax on surfaces within ~3.5 m).
    this.kfTrans = options.keyframeTranslation ?? 0.12;
    this.kfRotDeg = options.keyframeRotationDeg ?? 15;
    this.lastPose = this.imu.getPose();
  }

  setMode(mode: 'live' | 'demo'): void {
    this.mode = mode;
  }

  setPaused(paused: boolean): void {
    this.paused = paused;
  }

  isPaused(): boolean {
    return this.paused;
  }

  setColorSampler(
    sampler: ((u: number, v: number) => { r: number; g: number; b: number }) | null,
  ): void {
    this.colorSampler = sampler;
  }

  reset(): void {
    this.imu.reset();
    this.vision.reset();
    this.map.clear();
    this.keyframes = [];
    this.trajectory = [];
    this.nextKfId = 1;
    this.lastVisionMs = 0;
    this.frameTimes = [];
    this.imuTimestamps = [];
    this.lastPose = this.imu.getPose();
    this.prevVisionOrientation = null;
    this.prevVisionTimestampMs = null;
    this.pendingVisualDelta = null;
    this.lastVisualMotion = 'unknown';
    this.lastVisualMotionMs = -Infinity;
    this.framesSincePrune = 0;
  }

  /** Directly set fused pose (used by demo ground-truth walk). */
  setPose(pose: Partial<ImuPose>, timestampMs?: number): void {
    this.imu.setPoseState(pose);
    this.lastPose = this.imu.getPose();
    if (timestampMs != null) {
      const p = this.lastPose.position;
      this.trajectory.push({ x: p.x, y: p.y, z: p.z, t: timestampMs });
      if (this.trajectory.length > 5000) {
        this.trajectory.splice(0, this.trajectory.length - 4000);
      }
      this.frameTimes.push(performance.now());
    }
  }

  getPose(): ImuPose {
    return this.imu.getPose();
  }

  getTrajectory(): readonly TrajectoryPoint[] {
    return this.trajectory;
  }

  getKeyframes(): readonly Keyframe[] {
    return this.keyframes;
  }

  getMapPoints(): MapPoint[] {
    return this.map.getRenderablePoints(2, 1);
  }

  getTelemetry(): EngineTelemetry {
    const now = performance.now();
    this.frameTimes = this.frameTimes.filter((t) => now - t < 1000);
    this.imuTimestamps = this.imuTimestamps.filter((t) => now - t < 1000);
    return {
      points: this.map.size,
      keyframes: this.keyframes.length,
      fps: this.frameTimes.length,
      features: this.vision.getFeatures().length,
      imuHz: this.imuTimestamps.length,
      paused: this.paused,
      mode: this.mode,
    };
  }

  exportPly(): string {
    return this.map.toPly();
  }

  /**
   * Feed an IMU sample.
   *
   * `meanFlowPx` is accepted for API compatibility but **ignored** when raw:
   * rotational optical flow at the image periphery looks like translation and
   * would fabricate a fake baseline. Translational VO assist comes only from
   * per-feature derotation published by `stepVision` / `injectTrackedFrameForTest`.
   */
  stepImu(sample: ImuSample, _meanFlowPx?: { dx: number; dy: number }): ImuPose {
    if (this.paused) return this.imu.getPose();

    const pending = this.pendingVisualDelta;
    this.pendingVisualDelta = null;
    const visionFresh = sample.timestampMs - this.lastVisualMotionMs <= 200;
    const visualStationary = visionFresh && this.lastVisualMotion === 'stationary';
    const visualMoving = visionFresh && this.lastVisualMotion === 'moving';

    const visualHint =
      pending || visualStationary || visualMoving
        ? {
            delta: pending?.delta,
            dtSec: pending?.dtSec,
            stationary: visualStationary && !pending,
            moving: visualMoving || Boolean(pending),
          }
        : undefined;

    const pose = this.imu.update(sample, visualHint);
    this.lastPose = pose;
    this.trajectory.push({
      x: pose.position.x,
      y: pose.position.y,
      z: pose.position.z,
      t: sample.timestampMs,
    });
    if (this.trajectory.length > 5000) {
      this.trajectory.splice(0, this.trajectory.length - 4000);
    }
    const now = performance.now();
    this.frameTimes.push(now);
    this.imuTimestamps.push(now);
    return pose;
  }

  /**
   * Process a grayscale vision frame (and optionally advance keyframes / triangulation).
   */
  stepVision(gray: Float32Array, timestampMs: number): VisionFrameResult | null {
    if (this.paused) return null;
    if (timestampMs - this.lastVisionMs < this.visionPeriodMs * 0.85) {
      return null;
    }
    this.lastVisionMs = timestampMs;

    const result = this.vision.processGray(gray);
    this.applyVisionGeometry(result, timestampMs);
    return result;
  }

  /**
   * Test helper: inject already-tracked features (skip gray detection) so
   * geometric unit tests can drive keyframing / triangulation deterministically.
   */
  injectTrackedFrameForTest(features: TrackedFeature[], timestampMs: number): void {
    const result: VisionFrameResult = {
      features: features.map((f) => ({ ...f })),
      flow: features.map((f) => ({ x0: f.prevX, y0: f.prevY, x1: f.x, y1: f.y })),
      meanFlow: (() => {
        let dx = 0;
        let dy = 0;
        for (const f of features) {
          dx += f.x - f.prevX;
          dy += f.y - f.prevY;
        }
        const n = features.length || 1;
        return { dx: dx / n, dy: dy / n };
      })(),
      width: this.vision.width,
      height: this.vision.height,
    };
    this.lastVisionMs = timestampMs;
    this.applyVisionGeometry(result, timestampMs);
  }

  /**
   * Intrinsics for the oriented tracker image. `scale` is the single cover
   * scale used to draw the sensor into `destWidth × destHeight`.
   */
  applyOrientedFrame(frame: {
    srcW: number;
    destW: number;
    destH: number;
    scale: number;
  }): void {
    if (!(frame.srcW > 0 && frame.scale > 0)) return;
    this.intrinsics = intrinsicsFromUniformScale(
      frame.srcW,
      frame.destW,
      frame.destH,
      frame.scale,
    );
  }

  /** Force-insert synthetic map points (used by demo seeding). */
  seedPoints(
    points: Array<{ position: Vec3; color: { r: number; g: number; b: number } }>,
    weight = 1,
  ): void {
    this.map.insertMany(points, weight);
  }

  private applyVisionGeometry(result: VisionFrameResult, timestampMs: number): void {
    const ori = this.lastPose.orientation;
    const visualDtSec =
      this.prevVisionTimestampMs != null
        ? Math.max(0.005, Math.min(0.25, (timestampMs - this.prevVisionTimestampMs) / 1000))
        : this.visionPeriodMs / 1000;

    if (this.prevVisionOrientation && result.flow.length > 0) {
      const Rrel = relativeRotation(this.prevVisionOrientation, ori);
      const derot = derotateOpticalFlow(result.flow, Rrel, this.intrinsics);
      const meanMag = Math.hypot(derot.meanTransFlow.dx, derot.meanTransFlow.dy);
      const medianMag = medianFlowMag(derot.transFlows);
      // Walking toward a wall is mostly divergence: mean flow stays near 0.
      const radial = medianRadialFlow(
        result.flow,
        derot.transFlows,
        this.intrinsics.cx,
        this.intrinsics.cy,
      );
      const diverging = Math.abs(radial) > 0.5;

      if (result.flow.length >= 4 && medianMag < 0.45 && meanMag < 0.35 && !diverging) {
        // Tracked features match pure rotation / stillness → lock IMU against drift
        this.lastVisualMotion = 'stationary';
        this.lastVisualMotionMs = timestampMs;
        this.pendingVisualDelta = null;
      } else if (meanMag > 0.4 || medianMag > 0.65 || diverging) {
        // Tracked features show genuine derotated translational parallax
        this.lastVisualMotion = 'moving';
        this.lastVisualMotionMs = timestampMs;
        this.pendingVisualDelta =
          meanMag > 0.4
            ? {
                delta: translationalFlowToWorldDelta(derot.meanTransFlow, ori, this.intrinsics),
                dtSec: visualDtSec,
              }
            : null;
      } else {
        this.lastVisualMotion = 'unknown';
        this.pendingVisualDelta = null;
      }
    } else if (result.flow.length === 0) {
      this.lastVisualMotion = 'unknown';
    }

    this.prevVisionOrientation = { ...ori };
    this.prevVisionTimestampMs = timestampMs;
    this.maybeKeyframe(result, timestampMs);

    this.framesSincePrune += 1;
    if (this.framesSincePrune >= 12) {
      this.framesSincePrune = 0;
      // Keep young maps dense; once enough multi-obs exist, drop floaters
      if (this.map.size > 40) {
        this.map.pruneIsolated(2);
      }
    }
  }

  private maybeKeyframe(result: VisionFrameResult, timestampMs: number): void {
    const pose = this.lastPose;
    const camPose: CameraPose = {
      position: { ...pose.position },
      orientation: { ...pose.orientation },
    };

    if (this.keyframes.length === 0) {
      this.addKeyframe(camPose, result, timestampMs);
      return;
    }

    const prev = this.keyframes[this.keyframes.length - 1]!;
    const trans = vLen(vSub(camPose.position, prev.pose.position));
    const rot = quatAngleDeg(prev.pose.orientation, camPose.orientation);

    // Pure rotation or visually confirmed stillness: optionally refresh features, NEVER triangulate.
    if (
      trans < this.kfTrans ||
      (this.lastVisualMotion === 'stationary' && result.flow.length >= 4)
    ) {
      if (rot >= this.kfRotDeg) {
        this.addKeyframe(camPose, result, timestampMs);
      }
      return;
    }

    const kf = this.addKeyframe(camPose, result, timestampMs);
    this.triangulateAgainst(prev, kf);
  }

  private addKeyframe(
    pose: CameraPose,
    result: VisionFrameResult,
    timestampMs: number,
  ): Keyframe {
    const features = result.features.map((f) => {
      const color = this.colorSampler?.(f.x, f.y) ?? { r: 0.65, g: 0.75, b: 0.8 };
      return { id: f.id, u: f.x, v: f.y, color };
    });
    const kf: Keyframe = {
      id: this.nextKfId++,
      pose: {
        position: { ...pose.position },
        orientation: { ...pose.orientation },
      },
      features,
      timestampMs,
    };
    this.keyframes.push(kf);
    if (this.keyframes.length > 40) {
      this.keyframes.shift();
    }
    return kf;
  }

  private triangulateAgainst(prev: Keyframe, curr: Keyframe): void {
    const baseline = vLen(vSub(curr.pose.position, prev.pose.position));
    if (baseline < this.kfTrans * 0.85) return;

    const prevById = new Map(prev.features.map((f) => [f.id, f]));
    const matches: Array<{ a: ImagePoint; b: ImagePoint }> = [];
    for (const f of curr.features) {
      const a = prevById.get(f.id);
      if (!a) continue;
      matches.push({ a, b: f });
    }
    if (matches.length < 2) return;

    const Rrel = relativeRotation(prev.pose.orientation, curr.pose.orientation);
    // Reject fake drifted baselines that lack real derotated visual disparity
    const kfFlow = matches.map((m) => ({
      x0: m.a.u,
      y0: m.a.v,
      x1: m.b.u,
      y1: m.b.v,
    }));
    const kfDerot = derotateOpticalFlow(kfFlow, Rrel, this.intrinsics);
    if (medianFlowMag(kfDerot.transFlows) < 0.75) return;

    const corr = matches.map((m) => ({
      u0: m.a.u,
      v0: m.a.v,
      u1: m.b.u,
      v1: m.b.v,
    }));
    const est = estimateTranslation2PtRansac(corr, Rrel, this.intrinsics, {
      iterations: 48,
      threshPx: 2.5,
    });
    if (!est || est.inlierCount < 2) return;
    if (matches.length >= 4 && (est.inlierCount < 3 || est.inlierRatio < 0.35)) return;

    const filtered = matches.filter((_, i) => est.inlierMask[i]);
    let poseB = curr.pose;

    // tHat is in the current camera frame: t = R_curr^{-1} (c_prev - c_curr)
    // ⇒ c_curr - c_prev = -R_curr * tHat  (flip to match IMU baseline sign)
    const tWorldImu = vSub(curr.pose.position, prev.pose.position);
    const tWorldFromEpipolar = vScale(qRotate(curr.pose.orientation, est.tHat), -1);
    if (baseline > 1e-4 && vLen(tWorldFromEpipolar) > 1e-9) {
      const dir =
        vDot(tWorldFromEpipolar, tWorldImu) < 0
          ? vScale(tWorldFromEpipolar, -1)
          : tWorldFromEpipolar;
      poseB = {
        position: vAdd(prev.pose.position, vScale(vNorm(dir), baseline)),
        orientation: curr.pose.orientation,
      };
    }

    const points = triangulateMatches(prev.pose, poseB, filtered, this.intrinsics, {
      minParallaxDeg: 2.0,
      maxDepth: 14,
      minDepth: 0.25,
      maxReprojErrorPx: 2.5,
    });

    for (const p of points) {
      this.map.insert(p.position, p.color);
    }
  }
}

function medianFlowMag(flows: Array<{ dx: number; dy: number }>): number {
  if (flows.length === 0) return 0;
  const mags = flows.map((f) => Math.hypot(f.dx, f.dy)).sort((a, b) => a - b);
  return mags[Math.floor(mags.length / 2)]!;
}

/** Median flow along the ray from the principal point. Positive = expansion (camera forward). */
function medianRadialFlow(
  flow: Array<{ x1: number; y1: number }>,
  trans: Array<{ dx: number; dy: number }>,
  cx: number,
  cy: number,
): number {
  const signed: number[] = [];
  const n = Math.min(flow.length, trans.length);
  for (let i = 0; i < n; i++) {
    const f = flow[i]!;
    const t = trans[i]!;
    const rx = f.x1 - cx;
    const ry = f.y1 - cy;
    const r = Math.hypot(rx, ry);
    if (r < 4) continue;
    signed.push((t.dx * rx + t.dy * ry) / r);
  }
  if (signed.length < 4) return 0;
  signed.sort((a, b) => a - b);
  return signed[Math.floor(signed.length / 2)]!;
}

function quatAngleDeg(a: Quat, b: Quat): number {
  const dot = Math.abs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w);
  const c = Math.min(1, Math.max(-1, dot));
  return (2 * Math.acos(c) * 180) / Math.PI;
}
