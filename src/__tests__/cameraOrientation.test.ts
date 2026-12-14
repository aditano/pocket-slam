import { describe, expect, it } from 'vitest';
import { intrinsicsFromUniformScale } from '../slam/triangulator';
import {
  applyManualRotationSteps,
  computeAutoRotationQuarters,
  drawVideoFrameOriented,
  rotationCssTransform,
  rotationQuartersToDegrees,
  uniformCoverScale,
} from '../ui/cameraOrientation';

describe('camera orientation auto-correction', () => {
  it('rotates landscape sensor frames upright on portrait screen (angle 0)', () => {
    // Typical rear-camera buffer is landscape; portrait UI needs +90° CW.
    expect(
      computeAutoRotationQuarters({
        videoWidth: 640,
        videoHeight: 480,
        screenAngleDeg: 0,
      }),
    ).toBe(1);
  });

  it('keeps landscape buffer unrotated on landscape screen (angle 90)', () => {
    expect(
      computeAutoRotationQuarters({
        videoWidth: 640,
        videoHeight: 480,
        screenAngleDeg: 90,
      }),
    ).toBe(0);
  });

  it('handles iPhone Duo inner near-square portrait (840×951) with landscape video', () => {
    expect(
      computeAutoRotationQuarters({
        videoWidth: 640,
        videoHeight: 480,
        screenAngleDeg: 0,
        viewportWidth: 840,
        viewportHeight: 951,
      }),
    ).toBe(1);
  });

  it('handles iPhone Duo inner near-square landscape (951×840)', () => {
    expect(
      computeAutoRotationQuarters({
        videoWidth: 640,
        videoHeight: 480,
        screenAngleDeg: 90,
        viewportWidth: 951,
        viewportHeight: 840,
      }),
    ).toBe(0);
  });

  it('handles cover display portrait (368×800)', () => {
    expect(
      computeAutoRotationQuarters({
        videoWidth: 640,
        videoHeight: 480,
        screenAngleDeg: 0,
        viewportWidth: 368,
        viewportHeight: 800,
      }),
    ).toBe(1);
  });

  it('handles upside-down portrait (angle 180) with 270° correction', () => {
    expect(
      computeAutoRotationQuarters({
        videoWidth: 640,
        videoHeight: 480,
        screenAngleDeg: 180,
      }),
    ).toBe(3);
  });

  it('converts quarters to degrees and CSS transform', () => {
    expect(rotationQuartersToDegrees(0)).toBe(0);
    expect(rotationQuartersToDegrees(1)).toBe(90);
    expect(rotationQuartersToDegrees(2)).toBe(180);
    expect(rotationQuartersToDegrees(3)).toBe(270);
    expect(rotationCssTransform(0)).toBe('none');
    expect(rotationCssTransform(2)).toBe('rotate(180deg)');
    expect(rotationCssTransform(1)).toMatch(/^rotate\(90deg\) scale\(/);
    expect(rotationCssTransform(3)).toMatch(/^rotate\(270deg\) scale\(/);
  });

  it('manual steps override auto with absolute quarters (null = auto)', () => {
    expect(applyManualRotationSteps(1, null)).toBe(1); // auto
    expect(applyManualRotationSteps(1, 0)).toBe(0);
    expect(applyManualRotationSteps(1, 1)).toBe(1);
    expect(applyManualRotationSteps(1, 2)).toBe(2);
    expect(applyManualRotationSteps(1, 3)).toBe(3);
    expect(applyManualRotationSteps(1, 4)).toBe(0);
  });
});

describe('oriented frame capture for SLAM (matches preview)', () => {
  it('drawVideoFrameOriented swaps canvas axes when rotation is 90°', () => {
    // Use a minimal canvas stub: track transform + drawImage destination size.
    const calls: Array<{ w: number; h: number }> = [];
    const transforms: Array<{ a: number; b: number; c: number; d: number; e: number; f: number }> =
      [];

    const ctx = {
      save() {},
      restore() {},
      setTransform(a: number, b: number, c: number, d: number, e: number, f: number) {
        transforms.push({ a, b, c, d, e, f });
      },
      drawImage(
        _src: unknown,
        _sx: number,
        _sy: number,
        _sw: number,
        _sh: number,
        _dx: number,
        _dy: number,
        dw: number,
        dh: number,
      ) {
        calls.push({ w: dw, h: dh });
      },
    };

    const video = { videoWidth: 640, videoHeight: 480 } as HTMLVideoElement;
    drawVideoFrameOriented(
      ctx as unknown as CanvasRenderingContext2D,
      video,
      160,
      120,
      1, // 90° CW → processed frame still 160×120 upright
    );

    expect(transforms.length).toBeGreaterThan(0);
    expect(calls.length).toBe(1);
    // 90° CW: a≈0, d≈0, and b / -c encode the swapped axes (scale may be ≠ 1).
    const t = transforms[transforms.length - 1]!;
    expect(Math.abs(t.a)).toBeCloseTo(0, 5);
    expect(Math.abs(t.d)).toBeCloseTo(0, 5);
    expect(Math.abs(t.b)).toBeGreaterThan(0);
    expect(Math.abs(t.c)).toBeGreaterThan(0);
    // Standard 90° CW canvas matrix: b > 0, c < 0 (with positive scales).
    expect(t.b).toBeGreaterThan(0);
    expect(t.c).toBeLessThan(0);
    // One uniform scale: the two axis scales are no longer 120/640 vs 160/480.
    expect(t.b).toBeCloseTo(-t.c, 6);
    const scale = uniformCoverScale(640, 480, 160, 120, 1);
    expect(t.b).toBeCloseTo(scale, 6);
    expect(scale).toBeCloseTo(160 / 480, 6);
  });

  it('derives square-pixel intrinsics from the portrait cover scale', () => {
    const scale = uniformCoverScale(640, 480, 160, 120, 1);
    const K = intrinsicsFromUniformScale(640, 160, 120, scale, 60);
    expect(K.fx).toBeCloseTo(K.fy, 6);
    expect(K.cx).toBeCloseTo(80, 6);
    expect(K.cy).toBeCloseTo(60, 6);
    // Sensor 60° across 640px, times cover scale 1/3. Not the dest-width 60° guess (~138.6).
    const fxSrc = 640 / (2 * Math.tan((30 * Math.PI) / 180));
    expect(K.fx).toBeCloseTo(fxSrc * scale, 4);
    expect(K.fx).toBeGreaterThan(170);
  });
});
