import { SlamEngine } from './engine';
import { Quat, Vec3, integrateGyro, qNorm, quat, vec3, vAdd, vScale } from './math';
import { VisionTracker } from './vision';

export interface DemoRoomConfig {
  width?: number;
  depth?: number;
  height?: number;
  wallPoints?: number;
}

/**
 * Synthetic rectangular room point cloud + simulated phone walk that feeds
 * the same SlamEngine IMU/vision pipeline used in live mode.
 */
export class DemoRoomWalk {
  private t = 0;
  private readonly roomW: number;
  private readonly roomD: number;
  private readonly roomH: number;
  private readonly wallPoints: number;
  private orientation: Quat = quat();
  private position: Vec3 = vec3(0, 1.4, 0);
  private seeded = false;
  private lastVisionGray: Float32Array | null = null;
  private featurePhase = 0;

  constructor(config: DemoRoomConfig = {}) {
    this.roomW = config.width ?? 4.5;
    this.roomD = config.depth ?? 5.5;
    this.roomH = config.height ?? 2.6;
    this.wallPoints = config.wallPoints ?? 1800;
  }

  reset(): void {
    this.t = 0;
    this.orientation = quat();
    this.position = vec3(0, 1.4, 0);
    this.seeded = false;
    this.lastVisionGray = null;
    this.featurePhase = 0;
  }

  /** Seed static room geometry into the voxel map once. */
  ensureSeeded(engine: SlamEngine): void {
    if (this.seeded) return;
    engine.seedPoints(this.buildRoomPoints());
    this.seeded = true;
  }

  /**
   * Advance simulation by dt seconds and push IMU + vision into the engine.
   * Returns the latest vision frame result when one was produced.
   */
  step(engine: SlamEngine, dt: number, nowMs: number): ReturnType<SlamEngine['stepVision']> {
    this.ensureSeeded(engine);
    this.t += dt;

    const ax = this.roomW * 0.28;
    const az = this.roomD * 0.28;
    const omega = 0.35;
    const nextPos = vec3(
      ax * Math.sin(omega * this.t),
      1.4 + 0.05 * Math.sin(omega * this.t * 2.1),
      az * Math.sin(omega * this.t) * Math.cos(omega * this.t),
    );

    const delta = {
      x: nextPos.x - this.position.x,
      y: nextPos.y - this.position.y,
      z: nextPos.z - this.position.z,
    };
    this.position = nextPos;

    const yawRate = 0.25 * Math.cos(omega * this.t * 0.5);
    const pitchRate = 0.08 * Math.sin(omega * this.t * 1.3);
    this.orientation = integrateGyro(this.orientation, vec3(pitchRate, yawRate, 0.02), dt);
    this.orientation = qNorm(this.orientation);

    // Feed the same IMU sample path as live mode
    engine.stepImu({
      timestampMs: nowMs,
      gyro: { x: pitchRate, y: yawRate, z: 0.02 },
      accel: {
        x: (delta.x / Math.max(dt, 1e-4)) * 0.15,
        y: (delta.y / Math.max(dt, 1e-4)) * 0.15 + 0.02 * Math.sin(this.t * 8),
        z: (delta.z / Math.max(dt, 1e-4)) * 0.15,
      },
      orientation: {
        alpha: (this.t * 12) % 360,
        beta: 8 * Math.sin(this.t * 0.7),
        gamma: 5 * Math.cos(this.t * 0.5),
      },
    });

    // Pin ground-truth demo pose so triangulation / frustum stay coherent
    // (trajectory already recorded by stepImu above)
    engine.setPose({
      orientation: this.orientation,
      position: this.position,
      velocity: vScale(delta, 1 / Math.max(dt, 1e-4)),
    });

    const gray = this.synthesizeVisionFrame(engine.vision);
    const vision = engine.stepVision(gray, nowMs);

    if (Math.random() < 0.4) {
      const local = vec3(
        (Math.random() - 0.5) * 0.8,
        (Math.random() - 0.5) * 0.5,
        -0.8 - Math.random() * 1.5,
      );
      const world = rotateApprox(this.orientation, local);
      engine.seedPoints([
        {
          position: vAdd(this.position, world),
          color: {
            r: 0.35 + Math.random() * 0.5,
            g: 0.45 + Math.random() * 0.4,
            b: 0.4 + Math.random() * 0.4,
          },
        },
      ]);
    }

    return vision;
  }

  getPose(): { position: Vec3; orientation: Quat } {
    return { position: { ...this.position }, orientation: { ...this.orientation } };
  }

  buildRoomPoints(): Array<{ position: Vec3; color: { r: number; g: number; b: number } }> {
    const pts: Array<{ position: Vec3; color: { r: number; g: number; b: number } }> = [];
    const hw = this.roomW / 2;
    const hd = this.roomD / 2;
    const h = this.roomH;
    const n = this.wallPoints;

    const pushWall = (
      count: number,
      sample: () => Vec3,
      color: { r: number; g: number; b: number },
    ) => {
      for (let i = 0; i < count; i++) {
        const p = sample();
        const jitter = 0.04;
        pts.push({
          position: {
            x: p.x + (Math.random() - 0.5) * jitter,
            y: p.y + (Math.random() - 0.5) * jitter,
            z: p.z + (Math.random() - 0.5) * jitter,
          },
          color: {
            r: color.r * (0.85 + Math.random() * 0.2),
            g: color.g * (0.85 + Math.random() * 0.2),
            b: color.b * (0.85 + Math.random() * 0.2),
          },
        });
      }
    };

    pushWall(Math.floor(n * 0.25), () => vec3((Math.random() * 2 - 1) * hw, 0, (Math.random() * 2 - 1) * hd), {
      r: 0.45,
      g: 0.4,
      b: 0.35,
    });
    pushWall(Math.floor(n * 0.12), () => vec3((Math.random() * 2 - 1) * hw, h, (Math.random() * 2 - 1) * hd), {
      r: 0.75,
      g: 0.78,
      b: 0.8,
    });
    pushWall(Math.floor(n * 0.16), () => vec3(-hw, Math.random() * h, (Math.random() * 2 - 1) * hd), {
      r: 0.55,
      g: 0.65,
      b: 0.7,
    });
    pushWall(Math.floor(n * 0.16), () => vec3(hw, Math.random() * h, (Math.random() * 2 - 1) * hd), {
      r: 0.5,
      g: 0.6,
      b: 0.68,
    });
    pushWall(Math.floor(n * 0.16), () => vec3((Math.random() * 2 - 1) * hw, Math.random() * h, -hd), {
      r: 0.6,
      g: 0.55,
      b: 0.5,
    });
    pushWall(Math.floor(n * 0.15), () => vec3((Math.random() * 2 - 1) * hw, Math.random() * h, hd), {
      r: 0.4,
      g: 0.55,
      b: 0.6,
    });

    return pts;
  }

  private synthesizeVisionFrame(vision: VisionTracker): Float32Array {
    const w = vision.width;
    const h = vision.height;
    const gray = new Float32Array(w * h);
    this.featurePhase += 1.7;

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        gray[y * w + x] = 40 + 30 * (x / w) + 20 * (y / h);
      }
    }

    const blobs = 18;
    for (let i = 0; i < blobs; i++) {
      const cx = ((i * 37 + this.featurePhase * (0.6 + (i % 5) * 0.15)) % (w - 20)) + 10;
      const cy = ((i * 53 + this.featurePhase * (0.4 + (i % 3) * 0.1)) % (h - 16)) + 8;
      const bright = 160 + (i % 4) * 20;
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const x = Math.round(cx + dx);
          const y = Math.round(cy + dy);
          if (x < 1 || y < 1 || x >= w - 1 || y >= h - 1) continue;
          const idx = y * w + x;
          gray[idx] = Math.min(255, (gray[idx] ?? 0) + bright / (1 + dx * dx + dy * dy));
        }
      }
    }

    if (this.lastVisionGray && this.lastVisionGray.length === gray.length) {
      for (let i = 0; i < gray.length; i++) {
        gray[i] = 0.7 * gray[i]! + 0.3 * this.lastVisionGray[i]!;
      }
    }
    this.lastVisionGray = gray.slice();
    return gray;
  }
}

function rotateApprox(q: Quat, v: Vec3): Vec3 {
  const ix = q.w * v.x + q.y * v.z - q.z * v.y;
  const iy = q.w * v.y + q.z * v.x - q.x * v.z;
  const iz = q.w * v.z + q.x * v.y - q.y * v.x;
  const iw = -q.x * v.x - q.y * v.y - q.z * v.z;
  return {
    x: ix * q.w + iw * -q.x + iy * -q.z - iz * -q.y,
    y: iy * q.w + iw * -q.y + iz * -q.x - ix * -q.z,
    z: iz * q.w + iw * -q.z + ix * -q.y - iy * -q.x,
  };
}
