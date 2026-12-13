import { describe, expect, it } from 'vitest';
import {
  detectIosLikeUserAgent,
  normalizeDeviceMotionIntervalMs,
  normalizeDeviceMotionSample,
  scrubFiniteVec3,
} from '../ui/deviceMotion';

describe('iOS DeviceMotion interval units', () => {
  it('treats sub-1 values as seconds (iOS Safari) and converts to ms', () => {
    expect(normalizeDeviceMotionIntervalMs(0.016)).toBeCloseTo(16, 0);
    expect(normalizeDeviceMotionIntervalMs(0.02)).toBeCloseTo(20, 0);
  });

  it('leaves millisecond-scale intervals alone (Chrome/Android)', () => {
    expect(normalizeDeviceMotionIntervalMs(16.6)).toBeCloseTo(16.6, 1);
    expect(normalizeDeviceMotionIntervalMs(16)).toBe(16);
  });

  it('returns null for missing / invalid intervals', () => {
    expect(normalizeDeviceMotionIntervalMs(null)).toBeNull();
    expect(normalizeDeviceMotionIntervalMs(undefined)).toBeNull();
    expect(normalizeDeviceMotionIntervalMs(0)).toBeNull();
    expect(normalizeDeviceMotionIntervalMs(NaN)).toBeNull();
  });
});

describe('iOS acceleration sign / null handling', () => {
  it('converts rotationRate from deg/s to rad/s with beta→x, gamma→y, alpha→z on non-iOS (W3C)', () => {
    const sample = normalizeDeviceMotionSample(
      {
        rotationRate: { alpha: 180, beta: 90, gamma: 0 },
        acceleration: { x: 0.1, y: 0, z: 0 },
        accelerationIncludingGravity: null,
        interval: 16,
      },
      { isIOS: false },
    );
    expect(sample.gyro!.x).toBeCloseTo(Math.PI / 2, 5);
    expect(sample.gyro!.y).toBeCloseTo(0, 5);
    expect(sample.gyro!.z).toBeCloseTo(Math.PI, 5);
    expect(sample.accel).toEqual({ x: 0.1, y: 0, z: 0 });
  });

  it('maps iOS Safari rotationRate alpha→x, beta→y, gamma→z and negates linear acceleration', () => {
    // WebKit WebCoreMotionManager.mm passes CoreMotion (x, y, z) into (alpha, beta, gamma)
    // and forwards CoreMotion userAcceleration * g with inverted sign vs W3C.
    const sample = normalizeDeviceMotionSample(
      {
        rotationRate: { alpha: 90, beta: 180, gamma: -45 },
        acceleration: { x: -0.5, y: 0.25, z: 9.81 },
        accelerationIncludingGravity: { x: 0, y: 0, z: 0 }, // free fall on iOS: userAccel=+g, grav=-g
        interval: 0.016,
      },
      { isIOS: true },
    );
    expect(sample.gyro!.x).toBeCloseTo(Math.PI / 2, 5);
    expect(sample.gyro!.y).toBeCloseTo(Math.PI, 5);
    expect(sample.gyro!.z).toBeCloseTo(-Math.PI / 4, 5);
    expect(sample.accel!.x).toBeCloseTo(0.5, 5);
    expect(sample.accel!.y).toBeCloseTo(-0.25, 5);
    expect(sample.accel!.z).toBeCloseTo(-9.81, 5);
    expect(sample.accelIncludingGravity!.z).toBeCloseTo(0, 5);
  });

  it('negates accelerationIncludingGravity on iOS (W3C vs Safari sign flip)', () => {
    const raw = {
      rotationRate: null,
      acceleration: null,
      accelerationIncludingGravity: { x: 0, y: 0, z: -9.81 },
      interval: 0.016,
    };
    const ios = normalizeDeviceMotionSample(raw, { isIOS: true });
    const android = normalizeDeviceMotionSample(raw, { isIOS: false });
    expect(ios.accelIncludingGravity!.z).toBeCloseTo(9.81, 5);
    expect(android.accelIncludingGravity!.z).toBeCloseTo(-9.81, 5);
  });

  it('allows null acceleration without inventing zeros that poison ZUPT', () => {
    const sample = normalizeDeviceMotionSample(
      {
        rotationRate: { alpha: 0, beta: 0, gamma: 0 },
        acceleration: null,
        accelerationIncludingGravity: { x: 0, y: 9.81, z: 0 },
        interval: 16,
      },
      { isIOS: false },
    );
    expect(sample.accel).toBeUndefined();
    expect(sample.accelIncludingGravity).toEqual({ x: 0, y: 9.81, z: 0 });
  });

  it('scrubs NaN / Infinity from vectors so pose stays finite', () => {
    expect(scrubFiniteVec3({ x: NaN, y: 1, z: 2 })).toBeNull();
    expect(scrubFiniteVec3({ x: 1, y: Infinity, z: 0 })).toBeNull();
    expect(scrubFiniteVec3({ x: 1, y: 2, z: 3 })).toEqual({ x: 1, y: 2, z: 3 });
  });

  it('drops non-finite gyro/accel components from normalized samples', () => {
    const sample = normalizeDeviceMotionSample(
      {
        rotationRate: { alpha: NaN, beta: 10, gamma: 0 },
        acceleration: { x: Infinity, y: 0, z: 0 },
        accelerationIncludingGravity: { x: 0, y: 0, z: 9.8 },
        interval: 16,
      },
      { isIOS: false },
    );
    expect(sample.gyro).toBeUndefined();
    expect(sample.accel).toBeUndefined();
    expect(sample.accelIncludingGravity).toEqual({ x: 0, y: 0, z: 9.8 });
  });
});

describe('iOS user-agent detection', () => {
  it('detects iPhone / iPad / iPod and iPadOS desktop UA', () => {
    expect(detectIosLikeUserAgent('Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)')).toBe(
      true,
    );
    expect(detectIosLikeUserAgent('Mozilla/5.0 (iPad; CPU OS 16_0 like Mac OS X)')).toBe(true);
    expect(
      detectIosLikeUserAgent('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)', {
        maxTouchPoints: 5,
        platform: 'MacIntel',
      }),
    ).toBe(true);
    expect(detectIosLikeUserAgent('Mozilla/5.0 (Linux; Android 14)')).toBe(false);
  });
});
