import { describe, expect, it } from 'vitest';
import { SlamEngine } from '../slam/engine';
import { quat, vec3 } from '../slam/math';
import { estimateIntrinsics, projectPoint } from '../slam/triangulator';
import { TrackedFeature } from '../slam/vision';

/** Known wall points for synthetic handheld translation. */
const WALL = [
  vec3(-0.8, 1.0, -2.4),
  vec3(-0.2, 1.6, -2.4),
  vec3(0.4, 1.1, -2.4),
  vec3(0.9, 1.7, -2.4),
  vec3(-0.5, 0.8, -2.4),
  vec3(0.2, 1.4, -2.4),
  vec3(0.7, 0.9, -2.4),
  vec3(-0.9, 1.5, -2.4),
  vec3(0.0, 1.2, -2.4),
  vec3(0.5, 1.8, -2.4),
  vec3(2.0, 1.0, -1.5),
  vec3(2.0, 1.5, -2.0),
  vec3(2.0, 1.2, -2.5),
];

function featuresAt(
  position: { x: number; y: number; z: number },
  prevPosition: { x: number; y: number; z: number } | null,
  K: ReturnType<typeof estimateIntrinsics>,
): TrackedFeature[] {
  const pose = { position, orientation: quat() };
  const prevPose = prevPosition
    ? { position: prevPosition, orientation: quat() }
    : pose;
  const out: TrackedFeature[] = [];
  for (let i = 0; i < WALL.length; i++) {
    const curr = projectPoint(WALL[i]!, pose, K);
    const prev = projectPoint(WALL[i]!, prevPose, K);
    if (!curr || !prev) continue;
    if (curr.u < 2 || curr.v < 2 || curr.u > 158 || curr.v > 118) continue;
    out.push({
      id: i + 1,
      x: curr.u,
      y: curr.v,
      prevX: prev.u,
      prevY: prev.v,
      score: 100,
      age: 1,
      residual: 1,
    });
  }
  return out;
}

describe('SLAM live bootstrap → keyframes + 3D points', () => {
  it('creates keyframes and triangulated points within ~2s of gentle handheld motion', () => {
    const engine = new SlamEngine({
      visionWidth: 160,
      visionHeight: 120,
      visionHz: 30,
      keyframeTranslation: 0.12,
      keyframeRotationDeg: 15,
    });
    engine.setMode('live');
    engine.setColorSampler((u, v) => ({
      r: (u % 50) / 50,
      g: (v % 40) / 40,
      b: 0.55,
    }));

    let prevPos = vec3(0, 1.5, 0);
    for (let i = 0; i < 60; i++) {
      const t = i * 33;
      const x = i * 0.01; // ~0.6 m over 2s — enough baseline for ≥2° parallax at 2.4 m
      const pos = vec3(x, 1.5, 0);

      engine.stepImu({
        timestampMs: t,
        orientation: { alpha: 0, beta: 0, gamma: 0 },
        gyro: { x: 0, y: 0, z: 0 },
        accel: { x: 0.05, y: 0, z: 0 },
        screenAngleDeg: 0,
      });
      engine.setPose(
        {
          position: pos,
          orientation: quat(0, 0, 0, 1),
          velocity: vec3(0.24, 0, 0),
        },
        t,
      );

      const feats = featuresAt(pos, i === 0 ? null : prevPos, engine.intrinsics);
      engine.injectTrackedFrameForTest(feats, t);
      prevPos = pos;
    }

    const tel = engine.getTelemetry();
    expect(tel.keyframes).toBeGreaterThan(1);
    expect(tel.points).toBeGreaterThan(0);
    expect(engine.getMapPoints().every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(
      true,
    );

    // Reconstructed points should land near the z=-2.4 wall (not explode)
    const pts = engine.getMapPoints();
    const nearWall = pts.filter((p) => Math.abs(p.z - -2.4) < 0.35 || Math.abs(p.x - 2.0) < 0.35);
    expect(nearWall.length / Math.max(1, pts.length)).toBeGreaterThan(0.5);
  });

  it('still triangulates when acceleration is null (translation from pose / VO path)', () => {
    const engine = new SlamEngine({
      visionWidth: 160,
      visionHeight: 120,
      visionHz: 30,
      keyframeTranslation: 0.12,
      keyframeRotationDeg: 15,
    });
    engine.setMode('live');

    let prevPos = vec3(0, 1.5, 0);
    for (let i = 0; i < 50; i++) {
      const t = i * 33;
      const pos = vec3(i * 0.012, 1.5, 0);

      engine.stepImu({
        timestampMs: t,
        orientation: { alpha: 0, beta: 5, gamma: 0 },
        gyro: { x: 0.02, y: 0, z: 0 },
        accelIncludingGravity: { x: 0, y: 9.81, z: 0 },
        screenAngleDeg: 0,
      });
      engine.setPose(
        {
          position: pos,
          orientation: quat(0, 0, 0, 1),
        },
        t,
      );
      engine.injectTrackedFrameForTest(featuresAt(pos, i === 0 ? null : prevPos, engine.intrinsics), t);
      prevPos = pos;
    }

    expect(engine.getTelemetry().keyframes).toBeGreaterThan(1);
    expect(engine.getTelemetry().points).toBeGreaterThan(0);
  });
});
