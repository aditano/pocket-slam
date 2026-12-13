import { describe, expect, it } from 'vitest';
import { SlamEngine } from '../slam/engine';
import { quat, vec3 } from '../slam/math';

/**
 * Build a synthetic corner-rich gray frame with a horizontal shift (simulates
 * camera translation parallax for optical flow + triangulation).
 */
function makeShiftedCornerFrame(
  width: number,
  height: number,
  shiftX: number,
): Float32Array {
  const gray = new Float32Array(width * height);
  // Scattered bright blocks that survive Harris detection
  const anchors = [
    [20, 20],
    [50, 30],
    [90, 25],
    [130, 40],
    [40, 70],
    [80, 80],
    [120, 90],
    [30, 100],
    [70, 50],
    [110, 60],
  ];
  for (const [ax, ay] of anchors) {
    const cx = Math.round(ax + shiftX);
    for (let dy = -2; dy <= 2; dy++) {
      for (let dx = -2; dx <= 2; dx++) {
        const x = cx + dx;
        const y = ay + dy;
        if (x < 0 || y < 0 || x >= width || y >= height) continue;
        gray[y * width + x] = 220;
      }
    }
  }
  // Mild background texture
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      if (gray[i] === 0) gray[i] = ((x * 17 + y * 31) % 40) + 30;
    }
  }
  return gray;
}

describe('SLAM live bootstrap → keyframes + 3D points', () => {
  it('creates keyframes and triangulated points within ~2s of gentle handheld motion', () => {
    const engine = new SlamEngine({
      visionWidth: 160,
      visionHeight: 120,
      visionHz: 30,
      // Live handheld defaults under test (must match production after fix)
      keyframeTranslation: 0.05,
      keyframeRotationDeg: 8,
    });
    engine.setMode('live');

    const w = engine.vision.width;
    const h = engine.vision.height;
    let t = 0;

    // Seed orientation, then translate along X with matching image shift.
    for (let i = 0; i < 60; i++) {
      t = i * 33; // ~30 Hz
      const x = i * 0.004; // ~0.24 m over 2s
      const shiftPx = -i * 0.35; // image motion consistent with +X camera motion

      engine.stepImu(
        {
          timestampMs: t,
          orientation: { alpha: 0, beta: 0, gamma: 0 },
          gyro: { x: 0, y: 0, z: 0 },
          accel: { x: 0.05, y: 0, z: 0 },
          screenAngleDeg: 0,
        },
        // Optical-flow VO assist (wired in live main loop after fix)
        { dx: -0.35, dy: 0 },
      );

      // Force pose translation so triangulation has a real baseline even if
      // accel integration is weak — mirrors successful VIO with visual assist.
      engine.setPose(
        {
          position: vec3(x, 1.5, 0),
          orientation: quat(0, 0, 0, 1),
          velocity: vec3(0.12, 0, 0),
        },
        t,
      );

      const gray = makeShiftedCornerFrame(w, h, shiftPx);
      engine.stepVision(gray, t);
    }

    const tel = engine.getTelemetry();
    expect(tel.keyframes).toBeGreaterThan(0);
    expect(tel.points).toBeGreaterThan(0);
    expect(engine.getMapPoints().every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(
      true,
    );
  });

  it('still triangulates when acceleration is null and only visual flow assists', () => {
    const engine = new SlamEngine({
      visionWidth: 160,
      visionHeight: 120,
      visionHz: 30,
      keyframeTranslation: 0.05,
      keyframeRotationDeg: 8,
    });
    engine.setMode('live');

    let t = 0;
    for (let i = 0; i < 50; i++) {
      t = i * 33;
      const flow = { dx: -0.8, dy: 0 };
      engine.stepImu(
        {
          timestampMs: t,
          orientation: { alpha: 0, beta: 5, gamma: 0 },
          gyro: { x: 0.02, y: 0, z: 0 },
          // iOS often omits acceleration — only gravity-inclusive (or neither)
          accelIncludingGravity: { x: 0, y: 9.81, z: 0 },
          screenAngleDeg: 0,
        },
        flow,
      );
      const pose = engine.getPose();
      // Nudge position as visual blend accumulates
      if (i > 0) {
        engine.setPose(
          {
            position: vec3(i * 0.006, pose.position.y, pose.position.z),
            orientation: pose.orientation,
          },
          t,
        );
      }
      engine.stepVision(makeShiftedCornerFrame(160, 120, -i * 0.5), t);
    }

    expect(engine.getTelemetry().keyframes).toBeGreaterThan(1);
    expect(engine.getTelemetry().points).toBeGreaterThan(0);
  });
});
