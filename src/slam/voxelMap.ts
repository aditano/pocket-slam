import { Vec3 } from './math';

export interface MapPoint {
  x: number;
  y: number;
  z: number;
  r: number;
  g: number;
  b: number;
  hits: number;
  confidence: number;
}

export interface VoxelMapOptions {
  /** Voxel edge length in meters. */
  resolution?: number;
  maxPoints?: number;
}

const DEFAULTS: Required<VoxelMapOptions> = {
  resolution: 0.045,
  maxPoints: 50_000,
};

/**
 * Spatial hash grid that merges/averages repeated 3D observations.
 */
export class VoxelMap {
  readonly resolution: number;
  readonly maxPoints: number;
  private readonly voxels = new Map<string, MapPoint>();

  constructor(options: VoxelMapOptions = {}) {
    const opts = { ...DEFAULTS, ...options };
    this.resolution = opts.resolution;
    this.maxPoints = opts.maxPoints;
  }

  clear(): void {
    this.voxels.clear();
  }

  get size(): number {
    return this.voxels.size;
  }

  voxelKey(x: number, y: number, z: number): string {
    const r = this.resolution;
    const ix = Math.floor(x / r);
    const iy = Math.floor(y / r);
    const iz = Math.floor(z / r);
    return `${ix},${iy},${iz}`;
  }

  /**
   * Insert or merge a colored 3D observation. Returns true if accepted.
   */
  insert(
    position: Vec3,
    color: { r: number; g: number; b: number },
    weight = 1,
  ): boolean {
    if (!Number.isFinite(position.x) || !Number.isFinite(position.y) || !Number.isFinite(position.z)) {
      return false;
    }

    const key = this.voxelKey(position.x, position.y, position.z);
    const existing = this.voxels.get(key);

    if (existing) {
      const w = existing.hits;
      const nw = w + weight;
      existing.x = (existing.x * w + position.x * weight) / nw;
      existing.y = (existing.y * w + position.y * weight) / nw;
      existing.z = (existing.z * w + position.z * weight) / nw;
      existing.r = (existing.r * w + color.r * weight) / nw;
      existing.g = (existing.g * w + color.g * weight) / nw;
      existing.b = (existing.b * w + color.b * weight) / nw;
      existing.hits = nw;
      existing.confidence = Math.min(1, existing.hits / 5);
      return true;
    }

    if (this.voxels.size >= this.maxPoints) {
      this.evictLowestConfidence(Math.ceil(this.maxPoints * 0.02));
    }

    this.voxels.set(key, {
      x: position.x,
      y: position.y,
      z: position.z,
      r: color.r,
      g: color.g,
      b: color.b,
      hits: weight,
      confidence: Math.min(1, weight / 5),
    });
    return true;
  }

  insertMany(
    points: Array<{ position: Vec3; color: { r: number; g: number; b: number } }>,
  ): number {
    let n = 0;
    for (const p of points) {
      if (this.insert(p.position, p.color)) n += 1;
    }
    return n;
  }

  getPoints(): MapPoint[] {
    return Array.from(this.voxels.values());
  }

  /**
   * Pack positions + colors into typed arrays for THREE.BufferGeometry.
   */
  toBufferAttributes(): {
    positions: Float32Array;
    colors: Float32Array;
    count: number;
  } {
    const count = this.voxels.size;
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    let i = 0;
    for (const p of this.voxels.values()) {
      positions[i * 3] = p.x;
      positions[i * 3 + 1] = p.y;
      positions[i * 3 + 2] = p.z;
      colors[i * 3] = p.r;
      colors[i * 3 + 1] = p.g;
      colors[i * 3 + 2] = p.b;
      i += 1;
    }
    return { positions, colors, count };
  }

  /**
   * Export ASCII PLY point cloud.
   */
  toPly(): string {
    const points = this.getPoints();
    const lines: string[] = [
      'ply',
      'format ascii 1.0',
      `element vertex ${points.length}`,
      'property float x',
      'property float y',
      'property float z',
      'property uchar red',
      'property uchar green',
      'property uchar blue',
      'end_header',
    ];
    for (const p of points) {
      const r = Math.max(0, Math.min(255, Math.round(p.r * 255)));
      const g = Math.max(0, Math.min(255, Math.round(p.g * 255)));
      const b = Math.max(0, Math.min(255, Math.round(p.b * 255)));
      lines.push(
        `${p.x.toFixed(5)} ${p.y.toFixed(5)} ${p.z.toFixed(5)} ${r} ${g} ${b}`,
      );
    }
    return lines.join('\n') + '\n';
  }

  private evictLowestConfidence(count: number): void {
    const ranked = Array.from(this.voxels.entries()).sort(
      (a, b) => a[1].confidence - b[1].confidence || a[1].hits - b[1].hits,
    );
    for (let i = 0; i < count && i < ranked.length; i++) {
      this.voxels.delete(ranked[i]![0]);
    }
  }
}
