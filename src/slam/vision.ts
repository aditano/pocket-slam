export interface FeaturePoint {
  id: number;
  x: number;
  y: number;
  score: number;
}

export interface TrackedFeature extends FeaturePoint {
  prevX: number;
  prevY: number;
  age: number;
  /** SAD residual from last track step (lower = better). */
  residual: number;
}

export interface FlowVector {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface VisionFrameResult {
  features: TrackedFeature[];
  flow: FlowVector[];
  /** Mean optical-flow displacement in pixels (image frame). */
  meanFlow: { dx: number; dy: number };
  width: number;
  height: number;
}

export interface VisionTrackerOptions {
  width?: number;
  height?: number;
  maxFeatures?: number;
  gridCols?: number;
  gridRows?: number;
  patchRadius?: number;
  searchRadius?: number;
  detectInterval?: number;
  minScore?: number;
  /** Forward-backward KLT threshold in pixels (reject if exceeded). */
  fbMaxErrorPx?: number;
}

const DEFAULTS: Required<VisionTrackerOptions> = {
  width: 160,
  height: 120,
  maxFeatures: 80,
  gridCols: 8,
  gridRows: 6,
  patchRadius: 3,
  searchRadius: 6,
  detectInterval: 3,
  minScore: 20,
  fbMaxErrorPx: 1.5,
};

/**
 * Grid-bucketed Harris-style corner detector + SAD patch optical-flow tracker
 * for downscaled grayscale camera frames.
 */
export class VisionTracker {
  readonly width: number;
  readonly height: number;
  private readonly opts: Required<VisionTrackerOptions>;
  private prevGray: Float32Array | null = null;
  private features: TrackedFeature[] = [];
  private nextId = 1;
  private frameIndex = 0;

  constructor(options: VisionTrackerOptions = {}) {
    this.opts = { ...DEFAULTS, ...options };
    this.width = this.opts.width;
    this.height = this.opts.height;
  }

  reset(): void {
    this.prevGray = null;
    this.features = [];
    this.nextId = 1;
    this.frameIndex = 0;
  }

  getFeatures(): readonly TrackedFeature[] {
    return this.features;
  }

  /**
   * Process a grayscale Float32Array of length width*height (values 0–255).
   */
  processGray(gray: Float32Array): VisionFrameResult {
    if (gray.length !== this.width * this.height) {
      throw new Error(`Expected ${this.width * this.height} pixels, got ${gray.length}`);
    }

    this.frameIndex += 1;
    let flow: FlowVector[] = [];
    let meanDx = 0;
    let meanDy = 0;

    if (this.prevGray && this.features.length > 0) {
      const tracked = this.trackFeatures(this.prevGray, gray, this.features);
      this.features = tracked.features;
      flow = tracked.flow;
      meanDx = tracked.meanDx;
      meanDy = tracked.meanDy;
    }

    const needDetect =
      this.features.length < this.opts.maxFeatures * 0.6 ||
      this.frameIndex % this.opts.detectInterval === 0;

    if (needDetect) {
      this.detectAndFill(gray);
    }

    this.prevGray = gray.slice();

    return {
      features: this.features.map((f) => ({ ...f })),
      flow,
      meanFlow: { dx: meanDx, dy: meanDy },
      width: this.width,
      height: this.height,
    };
  }

  /**
   * Convert RGBA ImageData-like buffer to grayscale Float32Array.
   */
  static rgbaToGray(rgba: ArrayLike<number>, width: number, height: number): Float32Array {
    const out = new Float32Array(width * height);
    for (let i = 0, p = 0; i < out.length; i++, p += 4) {
      out[i] = 0.299 * rgba[p]! + 0.587 * rgba[p + 1]! + 0.114 * rgba[p + 2]!;
    }
    return out;
  }

  /** Harris-style corner score at (x,y). */
  cornerScore(gray: Float32Array, x: number, y: number): number {
    const w = this.width;
    const h = this.height;
    if (x < 1 || y < 1 || x >= w - 1 || y >= h - 1) return 0;

    let ix2 = 0;
    let iy2 = 0;
    let ixy = 0;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const cx = x + dx;
        const cy = y + dy;
        const ix = gray[cy * w + cx + 1]! - gray[cy * w + cx - 1]!;
        const iy = gray[(cy + 1) * w + cx]! - gray[(cy - 1) * w + cx]!;
        ix2 += ix * ix;
        iy2 += iy * iy;
        ixy += ix * iy;
      }
    }
    // Harris: det(M) - k * trace(M)^2
    const det = ix2 * iy2 - ixy * ixy;
    const trace = ix2 + iy2;
    return det - 0.04 * trace * trace;
  }

  /**
   * Detect corners with one-feature-per-grid-bucket selection.
   */
  detectCorners(gray: Float32Array): FeaturePoint[] {
    const { gridCols, gridRows, maxFeatures, minScore } = this.opts;
    const cellW = this.width / gridCols;
    const cellH = this.height / gridRows;
    const buckets: FeaturePoint[] = [];

    for (let gy = 0; gy < gridRows; gy++) {
      for (let gx = 0; gx < gridCols; gx++) {
        const x0 = Math.floor(gx * cellW) + 2;
        const y0 = Math.floor(gy * cellH) + 2;
        const x1 = Math.min(this.width - 2, Math.floor((gx + 1) * cellW) - 1);
        const y1 = Math.min(this.height - 2, Math.floor((gy + 1) * cellH) - 1);

        let best: FeaturePoint | null = null;
        // Subsample within cell for mobile perf
        for (let y = y0; y < y1; y += 2) {
          for (let x = x0; x < x1; x += 2) {
            const score = this.cornerScore(gray, x, y);
            if (score < minScore) continue;
            if (!best || score > best.score) {
              best = { id: 0, x, y, score };
            }
          }
        }
        if (best) buckets.push(best);
      }
    }

    buckets.sort((a, b) => b.score - a.score);
    return buckets.slice(0, maxFeatures);
  }

  private detectAndFill(gray: Float32Array): void {
    const detected = this.detectCorners(gray);
    const existing = this.features;
    const minDist2 = 6 * 6;
    const filled: TrackedFeature[] = [...existing];

    for (const d of detected) {
      if (filled.length >= this.opts.maxFeatures) break;
      let tooClose = false;
      for (const e of filled) {
        const dx = e.x - d.x;
        const dy = e.y - d.y;
        if (dx * dx + dy * dy < minDist2) {
          tooClose = true;
          break;
        }
      }
      if (tooClose) continue;
      filled.push({
        id: this.nextId++,
        x: d.x,
        y: d.y,
        score: d.score,
        prevX: d.x,
        prevY: d.y,
        age: 0,
        residual: 0,
      });
    }
    this.features = filled;
  }

  private trackFeatures(
    prev: Float32Array,
    next: Float32Array,
    feats: TrackedFeature[],
  ): { features: TrackedFeature[]; flow: FlowVector[]; meanDx: number; meanDy: number } {
    const { patchRadius: r, searchRadius: s, fbMaxErrorPx } = this.opts;
    const tracked: TrackedFeature[] = [];
    const flow: FlowVector[] = [];
    let sumDx = 0;
    let sumDy = 0;

    for (const f of feats) {
      const result = this.trackOne(prev, next, f.x, f.y, r, s);
      if (!result) continue;
      const { x, y, residual } = result;
      if (residual > 40 * (2 * r + 1) * (2 * r + 1)) continue;

      // Bidirectional (forward-backward) check — reject inconsistent tracks.
      const back = this.trackOne(next, prev, x, y, r, s);
      if (!back) continue;
      const fbErr = Math.hypot(back.x - f.x, back.y - f.y);
      if (fbErr > fbMaxErrorPx) continue;

      const dx = x - f.x;
      const dy = y - f.y;
      sumDx += dx;
      sumDy += dy;
      flow.push({ x0: f.x, y0: f.y, x1: x, y1: y });
      tracked.push({
        id: f.id,
        x,
        y,
        score: f.score,
        prevX: f.x,
        prevY: f.y,
        age: f.age + 1,
        residual,
      });
    }

    const n = tracked.length || 1;
    return {
      features: tracked,
      flow,
      meanDx: sumDx / n,
      meanDy: sumDy / n,
    };
  }

  /** SAD patch search (Lucas-Kanade-style translational match). */
  trackOne(
    prev: Float32Array,
    next: Float32Array,
    x: number,
    y: number,
    patchRadius: number,
    searchRadius: number,
  ): { x: number; y: number; residual: number } | null {
    const w = this.width;
    const h = this.height;
    const ix = Math.round(x);
    const iy = Math.round(y);
    if (ix < patchRadius + searchRadius || iy < patchRadius + searchRadius) return null;
    if (ix >= w - patchRadius - searchRadius || iy >= h - patchRadius - searchRadius) return null;

    let bestSad = Infinity;
    let bestX = ix;
    let bestY = iy;

    for (let dy = -searchRadius; dy <= searchRadius; dy++) {
      for (let dx = -searchRadius; dx <= searchRadius; dx++) {
        let sad = 0;
        for (let py = -patchRadius; py <= patchRadius; py++) {
          for (let px = -patchRadius; px <= patchRadius; px++) {
            const a = prev[(iy + py) * w + (ix + px)]!;
            const b = next[(iy + dy + py) * w + (ix + dx + px)]!;
            sad += Math.abs(a - b);
          }
        }
        if (sad < bestSad) {
          bestSad = sad;
          bestX = ix + dx;
          bestY = iy + dy;
        }
      }
    }

    return { x: bestX, y: bestY, residual: bestSad };
  }
}
