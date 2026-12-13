import { ImuFusion, ImuSample, ImuPose } from './imu';
import { Quat, Vec3, qRotate, vLen, vSub, vec3 } from './math';
import {
  CameraIntrinsics,
  CameraPose,
  ImagePoint,
  estimateIntrinsics,
  triangulateMatches,
} from './triangulator';
import { VisionFrameResult, VisionTracker } from './vision';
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
 */
export class SlamEngine {
  readonly imu: ImuFusion;
  readonly vision: VisionTracker;
  readonly map: VoxelMap;
  readonly intrinsics: CameraIntrinsics;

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

  constructor(options: SlamEngineOptions = {}) {
    const vw = options.visionWidth ?? 160;
    const vh = options.visionHeight ?? 120;
    this.imu = new ImuFusion({
      // Slightly less aggressive ZUPT so gentle handheld indoor motion accumulates baseline
      zuptSpeedThreshold: 0.06,
      zuptAccelThreshold: 0.28,
      visualBlend: 0.45,
    });
    this.vision = new VisionTracker({ width: vw, height: vh, searchRadius: 8 });
    this.map = new VoxelMap({ resolution: options.voxelResolution ?? 0.045 });
    this.intrinsics = estimateIntrinsics(vw, vh, 60);
    this.visionPeriodMs = 1000 / (options.visionHz ?? 18);
    // Handheld indoor: shorter translation baseline so second KF arrives quickly
    this.kfTrans = options.keyframeTranslation ?? 0.05;
    this.kfRotDeg = options.keyframeRotationDeg ?? 8;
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
    return this.map.getPoints();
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
   * Feed an IMU sample. Optionally pass mean optical-flow (pixels) for visual odometry assist.
   */
  stepImu(sample: ImuSample, meanFlowPx?: { dx: number; dy: number }): ImuPose {
    if (this.paused) return this.imu.getPose();

    let visualDelta: Vec3 | undefined;
    if (meanFlowPx) {
      // Rough scale: convert pixel flow to meters using assumed depth ~1.5m
      const depth = 1.5;
      const dx = (meanFlowPx.dx / this.intrinsics.fx) * depth;
      const dy = -(meanFlowPx.dy / this.intrinsics.fy) * depth;
      const local = vec3(-dx, -dy, 0); // image right/down → camera
      const pose = this.imu.getPose();
      visualDelta = qRotate(pose.orientation, local);
    }

    const pose = this.imu.update(sample, visualDelta);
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
    this.maybeKeyframe(result, timestampMs);
    return result;
  }

  /** Force-insert synthetic map points (used by demo seeding). */
  seedPoints(
    points: Array<{ position: Vec3; color: { r: number; g: number; b: number } }>,
  ): void {
    this.map.insertMany(points);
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

    if (trans < this.kfTrans && rot < this.kfRotDeg) return;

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
    const prevById = new Map(prev.features.map((f) => [f.id, f]));
    const matches: Array<{ a: ImagePoint; b: ImagePoint }> = [];
    for (const f of curr.features) {
      const a = prevById.get(f.id);
      if (!a) continue;
      matches.push({ a, b: f });
    }
    if (matches.length === 0) return;

    // Slightly looser filters for noisy handheld VIO on phones / foldables
    const points = triangulateMatches(prev.pose, curr.pose, matches, this.intrinsics, {
      minParallaxDeg: 0.8,
      maxDepth: 12,
      minDepth: 0.15,
      maxReprojErrorPx: 7,
    });

    for (const p of points) {
      this.map.insert(p.position, p.color);
    }
  }
}

function quatAngleDeg(a: Quat, b: Quat): number {
  // angle = 2 * acos(|qa · qb|)
  const dot = Math.abs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w);
  const c = Math.min(1, Math.max(-1, dot));
  return (2 * Math.acos(c) * 180) / Math.PI;
}
