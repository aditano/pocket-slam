import { describe, expect, it } from 'vitest';
import { SlamEngine } from '../slam/engine';
import { ImuFusion } from '../slam/imu';
import { DemoRoomWalk } from '../slam/demo';
import {
  HighPassFilter,
  integrateGyro,
  orientationToQuat,
  qNorm,
  quat,
  vLen,
  yawAboutWorldY,
} from '../slam/math';

describe('IMU orientation fusion', () => {
  it('integrates gyroscope into a changing quaternion', () => {
    let q = quat();
    const gyro = { x: 0, y: Math.PI / 2, z: 0 }; // 90 deg/s about Y
    // Step with small dt so first-order integration stays accurate
    for (let i = 0; i < 20; i++) {
      q = integrateGyro(q, gyro, 0.05); // total 1.0s → ~90°
    }
    q = qNorm(q);
    expect(Math.abs(q.w)).toBeCloseTo(Math.SQRT1_2, 1);
    expect(Math.abs(q.y)).toBeCloseTo(Math.SQRT1_2, 1);
  });

  it('builds a unit quaternion from DeviceOrientation angles', () => {
    const q = orientationToQuat(90, 0, 0, 0);
    expect(vLen({ x: q.x, y: q.y, z: q.z }) ** 2 + q.w * q.w).toBeCloseTo(1, 5);
  });

  it('fuses orientation samples into a smooth pose', () => {
    const imu = new ImuFusion({ orientationBlend: 0.5 });
    imu.update({
      timestampMs: 0,
      orientation: { alpha: 0, beta: 0, gamma: 0 },
    });
    const a = imu.getPose().orientation;
    imu.update({
      timestampMs: 16,
      orientation: { alpha: 40, beta: 10, gamma: 0 },
      gyro: { x: 0.1, y: 0.2, z: 0 },
    });
    const b = imu.getPose().orientation;
    expect(a.w).not.toBeCloseTo(b.w, 5);
    const norm = Math.hypot(b.x, b.y, b.z, b.w);
    expect(norm).toBeCloseTo(1, 5);
  });
});

describe('ZUPT translation damping', () => {
  it('damps velocity when nearly stationary (ZUPT)', () => {
    const imu = new ImuFusion({
      zuptSpeedThreshold: 2,
      zuptAccelThreshold: 10,
      zuptDamping: 0.5,
      highPassAlpha: 0.99,
    });

    imu.update({
      timestampMs: 0,
      orientation: { alpha: 0, beta: 0, gamma: 0 },
      accel: { x: 0, y: 0, z: 0 },
    });

    // Inject a non-zero velocity, then hold still so ZUPT engages
    imu.setPoseState({ velocity: { x: 1.2, y: 0, z: 0.4 } });
    const speedBefore = vLen(imu.getPose().velocity);
    expect(speedBefore).toBeGreaterThan(1);

    for (let i = 0; i < 10; i++) {
      imu.update({
        timestampMs: 20 + i * 20,
        accel: { x: 0.01, y: 0, z: 0 },
      });
    }

    const speedAfter = vLen(imu.getPose().velocity);
    expect(speedAfter).toBeLessThan(speedBefore);
    expect(speedAfter).toBeLessThan(0.3);
  });

  it('high-pass filter rejects constant bias', () => {
    const hp = new HighPassFilter(0.95);
    let out = 0;
    for (let i = 0; i < 80; i++) {
      out = hp.update(1);
    }
    expect(Math.abs(out)).toBeLessThan(0.2);
  });

  it('ignores non-finite gyro / accel so pose stays finite', () => {
    const imu = new ImuFusion();
    imu.update({
      timestampMs: 0,
      orientation: { alpha: 0, beta: 0, gamma: 0 },
    });
    imu.update({
      timestampMs: 16,
      gyro: { x: NaN, y: 0, z: 0 },
      accel: { x: 0, y: Infinity, z: 0 },
      accelIncludingGravity: { x: 0, y: 9.81, z: 0 },
    });
    const pose = imu.getPose();
    expect(Number.isFinite(pose.orientation.w)).toBe(true);
    expect(Number.isFinite(pose.position.x)).toBe(true);
    expect(Number.isFinite(pose.velocity.y)).toBe(true);
  });

  it('builds translation from gravity-removed accelIncludingGravity when accel is null', () => {
    const imu = new ImuFusion({
      highPassAlpha: 0.999,
      // Disable ZUPT for this unit — we only care that the null-accel path integrates
      zuptSpeedThreshold: 0,
      zuptAccelThreshold: 0,
      visualBlend: 0,
    });
    imu.update({
      timestampMs: 0,
      orientation: { alpha: 0, beta: 0, gamma: 0 },
      accelIncludingGravity: { x: 0, y: 9.81, z: 0 },
    });
    // Oscillating forward accel so high-pass does not fully reject the signal
    for (let i = 0; i < 30; i++) {
      const pulse = i % 2 === 0 ? 3.0 : 0.5;
      imu.update({
        timestampMs: 16 * (i + 1),
        orientation: { alpha: 0, beta: 0, gamma: 0 },
        accelIncludingGravity: { x: pulse, y: 9.81, z: 0 },
      });
    }
    const pose = imu.getPose();
    expect(Number.isFinite(pose.position.x)).toBe(true);
    expect(Math.abs(pose.position.x) + Math.abs(pose.velocity.x)).toBeGreaterThan(0.01);
  });

  it('does not integrate a constant-speed walk backward', () => {
    const imu = new ImuFusion({ visualBlend: 0 });
    const dt = 1 / 60;
    const pulse = 0.4;
    const cruise = 3;
    const total = pulse + cruise + pulse;
    imu.update({
      timestampMs: 0,
      orientation: { alpha: 0, beta: 90, gamma: 0 },
      accel: { x: 0, y: 0, z: 0 },
      gyro: { x: 0, y: 0, z: 0 },
    });
    const steps = Math.round(total / dt);
    for (let i = 1; i <= steps; i++) {
      const t = i * dt;
      let ax = 0;
      if (t <= pulse) ax = 1.5;
      else if (t > pulse + cruise) ax = -1.5;
      imu.update(
        {
          timestampMs: t * 1000,
          orientation: { alpha: 0, beta: 90, gamma: 0 },
          accel: { x: ax, y: 0, z: 0 },
          gyro: { x: 0, y: 0, z: 0 },
        },
        { moving: true },
      );
    }
    // 0.4 s at 1.5 m/s², 3 s cruise, 0.4 s stop → about +2.04 m, not back to the origin.
    expect(imu.getPose().position.x).toBeGreaterThan(1.5);
  });

  it('locks yaw once and does not follow later compass alpha', () => {
    const imu = new ImuFusion();
    imu.update({
      timestampMs: 0,
      orientation: { alpha: 40, beta: 90, gamma: 0 },
      gyro: { x: 0, y: 0, z: 0 },
    });
    expect(Math.abs(yawAboutWorldY(imu.getPose().orientation))).toBeLessThan(0.02);
    for (let i = 1; i <= 40; i++) {
      imu.update({
        timestampMs: i * 16.67,
        orientation: { alpha: 40 + i * 4, beta: 90, gamma: 0 },
        gyro: { x: 0, y: 0, z: 0 },
      });
    }
    expect(Math.abs(yawAboutWorldY(imu.getPose().orientation))).toBeLessThan(0.05);
    expect(imu.isRoomFrameLocked()).toBe(true);
  });

  it('ignores a NaN timestamp instead of zeroing a live pose', () => {
    const imu = new ImuFusion({
      zuptSpeedThreshold: 0,
      zuptAccelThreshold: 0,
      visualBlend: 0,
    });
    imu.update({
      timestampMs: 0,
      orientation: { alpha: 0, beta: 90, gamma: 0 },
      accel: { x: 0, y: 0, z: 0 },
    });
    for (let i = 1; i <= 40; i++) {
      imu.update({
        timestampMs: i * 16.67,
        orientation: { alpha: 0, beta: 90, gamma: 0 },
        accel: { x: 1.5, y: 0, z: 0 },
        gyro: { x: 0, y: 0, z: 0 },
      });
    }
    const before = imu.getPose();
    expect(before.position.x).toBeGreaterThan(0.2);
    imu.update({
      timestampMs: Number.NaN,
      accel: { x: 5, y: 0, z: 0 },
      gyro: { x: 1, y: 0, z: 0 },
      orientation: { alpha: 90, beta: 90, gamma: 0 },
    });
    const mid = imu.getPose();
    expect(mid.position.x).toBeCloseTo(before.position.x, 5);
    expect(mid.velocity.x).toBeCloseTo(before.velocity.x, 5);
    imu.update({
      timestampMs: 41 * 16.67,
      orientation: { alpha: 0, beta: 90, gamma: 0 },
      accel: { x: 1.5, y: 0, z: 0 },
      gyro: { x: 0, y: 0, z: 0 },
    });
    expect(imu.getPose().position.x).toBeGreaterThan(mid.position.x);
  });

  it('integrates a dt longer than 50ms instead of dropping the rest of the gap', () => {
    const imu = new ImuFusion({
      zuptSpeedThreshold: 0,
      zuptAccelThreshold: 0,
      visualBlend: 0,
    });
    imu.update({
      timestampMs: 0,
      orientation: { alpha: 0, beta: 90, gamma: 0 },
      accel: { x: 0, y: 0, z: 0 },
      gyro: { x: 0, y: 0, z: 0 },
    });
    for (let i = 1; i <= 20; i++) {
      imu.update({
        timestampMs: i * 100,
        orientation: { alpha: 0, beta: 90, gamma: 0 },
        accel: { x: 1, y: 0, z: 0 },
        gyro: { x: 0, y: 0, z: 0 },
      });
    }
    const pose = imu.getPose();
    // 2 s at 1 m/s² and 10 Hz. A 50 ms clamp leaves about half of this.
    expect(pose.velocity.x).toBeGreaterThan(1.5);
    expect(pose.position.x).toBeGreaterThan(1.5);
  });

  it('does not treat gyro-before-orientation as a valid attitude', () => {
    const imu = new ImuFusion();
    for (let i = 0; i < 30; i++) {
      imu.update({
        timestampMs: i * 16.67,
        gyro: { x: 0.4, y: 0, z: 0 },
        accelIncludingGravity: { x: 0, y: 0, z: 9.81 },
      });
    }
    expect(imu.isRoomFrameLocked()).toBe(false);
    expect(vLen(imu.getPose().position)).toBeLessThan(0.02);
    for (let i = 30; i < 90; i++) {
      imu.update({
        timestampMs: i * 16.67,
        orientation: { alpha: 0, beta: 0, gamma: 0 },
        gyro: { x: 0, y: 0, z: 0 },
        accelIncludingGravity: { x: 0, y: 0, z: 9.81 },
      });
    }
    expect(imu.isRoomFrameLocked()).toBe(true);
    expect(vLen(imu.getPose().velocity)).toBeLessThan(0.15);
    expect(vLen(imu.getPose().position)).toBeLessThan(0.15);
  });
});

describe('forward cruise and demo room', () => {
  it('treats expansion flow as motion so a cruise is not zeroed', () => {
    const engine = new SlamEngine();
    const cx = engine.intrinsics.cx;
    const cy = engine.intrinsics.cy;
    const base = [
      { x: cx - 40, y: cy },
      { x: cx + 40, y: cy },
      { x: cx, y: cy - 30 },
      { x: cx, y: cy + 30 },
      { x: cx - 28, y: cy - 22 },
      { x: cx + 28, y: cy + 22 },
    ];
    const feats = (prevScale: number, scale: number, age: number) =>
      base.map((p, i) => ({
        id: i + 1,
        prevX: cx + (p.x - cx) * prevScale,
        prevY: cy + (p.y - cy) * prevScale,
        x: cx + (p.x - cx) * scale,
        y: cy + (p.y - cy) * scale,
        score: 20,
        age,
        residual: 0.2,
      }));

    engine.stepImu({
      timestampMs: 0,
      orientation: { alpha: 0, beta: 90, gamma: 0 },
      accel: { x: 0, y: 0, z: 0 },
      gyro: { x: 0, y: 0, z: 0 },
    });
    engine.injectTrackedFrameForTest(feats(1, 1, 1), 0);
    engine.injectTrackedFrameForTest(feats(1, 1.12, 2), 40);
    engine.imu.setPoseState({ velocity: { x: 0, y: 0, z: -0.6 } });

    for (let i = 1; i <= 8; i++) {
      engine.stepImu({
        timestampMs: 40 + i * 16.67,
        orientation: { alpha: 0, beta: 90, gamma: 0 },
        accel: { x: 0, y: 0, z: 0 },
        gyro: { x: 0, y: 0, z: 0 },
      });
    }
    expect(vLen(engine.getPose().velocity)).toBeGreaterThan(0.4);
  });

  it('keeps the demo trajectory on the frustum pose and does not prune the room', () => {
    const engine = new SlamEngine();
    engine.setMode('demo');
    const demo = new DemoRoomWalk();
    let now = 0;
    for (let i = 0; i < 30; i++) {
      demo.step(engine, 1 / 60, now);
      now += 1000 / 60;
    }
    const pose = engine.getPose();
    const scripted = demo.getPose();
    expect(pose.position.x).toBeCloseTo(scripted.position.x, 5);
    expect(pose.position.y).toBeCloseTo(scripted.position.y, 5);
    expect(pose.position.z).toBeCloseTo(scripted.position.z, 5);
    const trail = engine.getTrajectory();
    const last = trail[trail.length - 1]!;
    expect(last.x).toBeCloseTo(pose.position.x, 5);
    expect(last.y).toBeCloseTo(pose.position.y, 5);
    expect(last.z).toBeCloseTo(pose.position.z, 5);
    engine.map.pruneIsolated(2);
    expect(engine.map.size).toBeGreaterThan(500);
    const drawn = engine.map.toBufferAttributes({ preferMultiObs: true, minHits: 2 });
    expect(drawn.count).toBeGreaterThan(500);
  });
});
