import { describe, expect, it } from 'vitest';
import { ImuFusion } from '../slam/imu';
import { HighPassFilter, integrateGyro, orientationToQuat, qNorm, quat, vLen } from '../slam/math';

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
});
