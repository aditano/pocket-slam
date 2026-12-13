import { describe, expect, it } from 'vitest';
import { VisionTracker } from '../slam/vision';

function makeBlank(w: number, h: number, value = 40): Float32Array {
  return new Float32Array(w * h).fill(value);
}

/** Paint a bright corner-like cross at (cx, cy). */
function paintCorner(gray: Float32Array, w: number, h: number, cx: number, cy: number): void {
  for (let dy = -2; dy <= 2; dy++) {
    for (let dx = -2; dx <= 2; dx++) {
      const x = cx + dx;
      const y = cy + dy;
      if (x < 1 || y < 1 || x >= w - 1 || y >= h - 1) continue;
      const edge = Math.abs(dx) === 2 || Math.abs(dy) === 2;
      gray[y * w + x] = edge ? 220 : 40;
    }
  }
  // Strong gradients on axes
  for (let i = -4; i <= 4; i++) {
    if (cx + i > 0 && cx + i < w) gray[cy * w + (cx + i)] = 240;
    if (cy + i > 0 && cy + i < h) gray[(cy + i) * w + cx] = 240;
  }
}

describe('Vision feature detection', () => {
  it('detects corners on a synthetic grayscale frame', () => {
    const tracker = new VisionTracker({
      width: 80,
      height: 60,
      maxFeatures: 20,
      minScore: 5,
      gridCols: 4,
      gridRows: 3,
    });
    const gray = makeBlank(80, 60, 30);
    paintCorner(gray, 80, 60, 20, 15);
    paintCorner(gray, 80, 60, 55, 40);

    const corners = tracker.detectCorners(gray);
    expect(corners.length).toBeGreaterThan(0);
    expect(corners[0]!.score).toBeGreaterThan(0);
  });

  it('tracks features across a translated frame via SAD optical flow', () => {
    const w = 80;
    const h = 60;
    const tracker = new VisionTracker({
      width: w,
      height: h,
      maxFeatures: 16,
      minScore: 5,
      detectInterval: 1,
      searchRadius: 5,
      patchRadius: 2,
    });

    const frame0 = makeBlank(w, h, 35);
    paintCorner(frame0, w, h, 30, 25);
    paintCorner(frame0, w, h, 50, 40);
    tracker.processGray(frame0);

    const shift = 3;
    const frame1 = makeBlank(w, h, 35);
    paintCorner(frame1, w, h, 30 + shift, 25);
    paintCorner(frame1, w, h, 50 + shift, 40);

    const result = tracker.processGray(frame1);
    expect(result.features.length).toBeGreaterThan(0);
    expect(result.flow.length).toBeGreaterThan(0);
    // Mean flow should lean toward +x
    expect(result.meanFlow.dx).toBeGreaterThan(0.5);
  });

  it('converts RGBA buffers to grayscale', () => {
    const rgba = new Uint8ClampedArray([255, 0, 0, 255, 0, 255, 0, 255]);
    const gray = VisionTracker.rgbaToGray(rgba, 2, 1);
    expect(gray.length).toBe(2);
    expect(gray[0]).toBeCloseTo(0.299 * 255, 0);
    expect(gray[1]).toBeCloseTo(0.587 * 255, 0);
  });

  it('rejects tracks that fail forward-backward consistency', () => {
    const w = 80;
    const h = 60;
    const tracker = new VisionTracker({
      width: w,
      height: h,
      maxFeatures: 8,
      minScore: 5,
      detectInterval: 99,
      searchRadius: 4,
      patchRadius: 2,
      fbMaxErrorPx: 1.5,
    });

    const frame0 = makeBlank(w, h, 35);
    paintCorner(frame0, w, h, 30, 25);
    tracker.processGray(frame0);

    // Second frame: corner vanishes (occlusion) — FB check should drop the track
    const frame1 = makeBlank(w, h, 35);
    paintCorner(frame1, w, h, 55, 40); // unrelated corner elsewhere
    const result = tracker.processGray(frame1);
    // Original feature at (30,25) should not survive as a confident track to a wrong match
    const survivors = result.features.filter((f) => f.age > 0 && f.prevX === 30 && f.prevY === 25);
    expect(survivors.length).toBe(0);
  });
});
