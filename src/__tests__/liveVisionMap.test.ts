import { describe, expect, it } from 'vitest';
import { SlamEngine } from '../slam/engine';
import { estimateIntrinsics } from '../slam/triangulator';
import { vAdd, vec3 } from '../slam/math';

/**
 * End-to-end live path using real VisionTracker gray frames (not injectTrackedFrameForTest).
 * Camera translates laterally while a fronto-parallel wall is reprojected into the
 * downscaled gray buffer — the same contract the Playwright live mock must satisfy.
 */
describe('Live vision → keyframes → triangulated map', () => {
  it('builds keyframes and wall points from gray frames under pulsed handheld translation', () => {
    const vw = 160;
    const vh = 120;
    const engine = new SlamEngine({
      visionWidth: vw,
      visionHeight: vh,
      visionHz: 30,
      keyframeTranslation: 0.12,
      keyframeRotationDeg: 15,
    });
    engine.setMode('live');
    engine.setColorSampler((u, v) => ({
      r: 0.55 + (u % 40) / 80,
      g: 0.6 + (v % 30) / 60,
      b: 0.75,
    }));

    const K = estimateIntrinsics(vw, vh, 60);
    const wall = [];
    for (let row = 0; row < 4; row++) {
      for (let col = 0; col < 5; col++) {
        wall.push(vec3(-0.9 + col * 0.45, -0.5 + row * 0.35, -2.4));
      }
    }

    const totalDisp = 0.6;
    const moveDuration = 2.0;
    const bias = vec3(0.12, -0.08, 0.1);

    const truePosX = (tSec: number): number => {
      if (tSec <= 1.0) return 0;
      if (tSec >= 3.0) return totalDisp;
      const u = tSec - 1.0;
      return 0.5 * totalDisp * (1 - Math.cos((Math.PI * u) / moveDuration));
    };
    const trueAccelX = (tSec: number): number => {
      if (tSec <= 1.0 || tSec >= 3.0) return 0;
      const u = tSec - 1.0;
      const omega = Math.PI / moveDuration;
      return 0.5 * totalDisp * omega * omega * Math.cos(omega * u);
    };

    const paintGray = (camX: number): Float32Array => {
      const gray = new Float32Array(vw * vh);
      gray.fill(30);
      for (const p of wall) {
        const lx = p.x - camX;
        const ly = p.y;
        const lz = p.z;
        if (lz >= -1e-6) continue;
        const u = K.cx + K.fx * (lx / -lz);
        const v = K.cy + K.fy * (-ly / -lz);
        const x0 = Math.round(u);
        const y0 = Math.round(v);
        for (let dy = -3; dy <= 3; dy++) {
          for (let dx = -3; dx <= 3; dx++) {
            const x = x0 + dx;
            const y = y0 + dy;
            if (x < 0 || x >= vw || y < 0 || y >= vh) continue;
            const edge = Math.abs(dx) === 3 || Math.abs(dy) === 3;
            gray[y * vw + x] = edge ? 240 : 40;
          }
        }
      }
      return gray;
    };

    const dtSec = 1 / 60;
    for (let i = 0; i < 240; i++) {
      const tSec = i * dtSec;
      const tMs = tSec * 1000;
      const ax = trueAccelX(tSec);
      engine.stepImu({
        timestampMs: tMs,
        orientation: { alpha: 0, beta: 90, gamma: 0 },
        gyro: vec3(0, 0, 0),
        accel: vAdd(vec3(ax, 0, 0), bias),
        screenAngleDeg: 0,
      });
      if (i % 2 === 0) {
        engine.stepVision(paintGray(truePosX(tSec)), tMs);
      }
    }

    const tel = engine.getTelemetry();
    expect(tel.features).toBeGreaterThan(0);
    expect(tel.keyframes).toBeGreaterThan(1);
    expect(tel.points).toBeGreaterThan(0);
    expect(engine.getPose().position.x).toBeGreaterThan(0.2);

    // Monocular scale follows IMU (often underestimates); require finite in-front depths.
    const pts = engine.getMapPoints();
    expect(pts.length).toBeGreaterThan(0);
    expect(pts.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z))).toBe(
      true,
    );
    expect(pts.every((p) => p.z < -0.25 && p.z > -14)).toBe(true);
  });
});
