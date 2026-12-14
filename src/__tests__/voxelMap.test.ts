import { describe, expect, it } from 'vitest';
import { VoxelMap } from '../slam/voxelMap';

describe('Spatial voxel hash map', () => {
  it('deduplicates points that fall in the same voxel', () => {
    const map = new VoxelMap({ resolution: 0.05 });
    map.insert({ x: 1.01, y: 0.5, z: -2.02 }, { r: 1, g: 0, b: 0 });
    map.insert({ x: 1.02, y: 0.51, z: -2.01 }, { r: 0, g: 1, b: 0 });
    expect(map.size).toBe(1);
  });

  it('averages position and color across repeated observations', () => {
    const map = new VoxelMap({ resolution: 0.1 });
    map.insert({ x: 0.01, y: 0, z: 0 }, { r: 1, g: 0, b: 0 });
    map.insert({ x: 0.03, y: 0, z: 0 }, { r: 0, g: 0, b: 1 });
    const [p] = map.getPoints();
    expect(p).toBeDefined();
    expect(p!.x).toBeCloseTo(0.02, 5);
    expect(p!.r).toBeCloseTo(0.5, 5);
    expect(p!.b).toBeCloseTo(0.5, 5);
    expect(p!.hits).toBe(2);
    expect(p!.confidence).toBeGreaterThan(0);
  });

  it('keeps distinct voxels separate', () => {
    const map = new VoxelMap({ resolution: 0.05 });
    map.insert({ x: 0, y: 0, z: 0 }, { r: 1, g: 1, b: 1 });
    map.insert({ x: 1, y: 0, z: 0 }, { r: 1, g: 1, b: 1 });
    map.insert({ x: 0, y: 1, z: 0 }, { r: 1, g: 1, b: 1 });
    expect(map.size).toBe(3);
  });

  it('exports a valid ASCII PLY with RGB', () => {
    const map = new VoxelMap({ resolution: 0.05 });
    map.insert({ x: 1.25, y: 2.5, z: -3.75 }, { r: 1, g: 0.5, b: 0 });
    map.insert({ x: 0, y: 0, z: 0 }, { r: 0, g: 0, b: 1 });

    const ply = map.toPly();
    expect(ply.startsWith('ply\n')).toBe(true);
    expect(ply).toContain('format ascii 1.0');
    expect(ply).toContain('element vertex 2');
    expect(ply).toContain('property uchar red');
    expect(ply).toContain('property uchar green');
    expect(ply).toContain('property uchar blue');
    expect(ply).toContain('end_header');

    const lines = ply.trim().split('\n');
    const headerEnd = lines.indexOf('end_header');
    expect(headerEnd).toBeGreaterThan(0);
    expect(lines.length - headerEnd - 1).toBe(2);

    const vertex = lines[headerEnd + 1]!.split(/\s+/);
    expect(vertex.length).toBe(6);
    // RGB bytes
    expect(Number(vertex[3])).toBeGreaterThanOrEqual(0);
    expect(Number(vertex[3])).toBeLessThanOrEqual(255);
  });

  it('packs buffer attributes for Three.js', () => {
    const map = new VoxelMap();
    map.insert({ x: 1, y: 2, z: 3 }, { r: 0.2, g: 0.4, b: 0.6 });
    const buf = map.toBufferAttributes();
    expect(buf.count).toBe(1);
    expect(buf.positions[0]).toBe(1);
    expect(buf.positions[1]).toBe(2);
    expect(buf.positions[2]).toBe(3);
    expect(buf.colors[1]).toBeCloseTo(0.4);
  });

  it('does not hide a single-hit cloud behind a few double-hit specks', () => {
    const map = new VoxelMap({ resolution: 0.04 });
    for (let i = 0; i < 100; i++) {
      map.insert({ x: i * 0.1, y: 0, z: -1 }, { r: 0.4, g: 0.5, b: 0.6 }, 1);
    }
    for (let i = 0; i < 10; i++) {
      map.insert({ x: i * 0.1, y: 0, z: -1 }, { r: 1, g: 0, b: 0 }, 1);
    }
    const buf = map.toBufferAttributes({ preferMultiObs: true, minHits: 2 });
    expect(buf.count).toBe(100);
  });

  it('keeps a weight-2 room through pruneIsolated and the multi-obs draw path', () => {
    const map = new VoxelMap({ resolution: 0.04 });
    const pts = [];
    for (let i = 0; i < 400; i++) {
      const col = i % 20;
      const row = Math.floor(i / 20);
      pts.push({
        position: { x: -2.25 + col * 0.22, y: (row % 8) * 0.32, z: i < 200 ? -2.75 : 2.75 },
        color: { r: 0.5, g: 0.55, b: 0.6 },
      });
    }
    expect(map.insertMany(pts, 2)).toBe(pts.length);
    map.insert({ x: 0, y: 1.4, z: 0 }, { r: 1, g: 0, b: 0 }, 1);
    const removed = map.pruneIsolated(2);
    expect(removed).toBe(1);
    const buf = map.toBufferAttributes({ preferMultiObs: true, minHits: 2 });
    expect(buf.count).toBeGreaterThan(300);
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    let minZ = Infinity;
    let maxZ = -Infinity;
    for (let i = 0; i < buf.count; i++) {
      const x = buf.positions[i * 3]!;
      const y = buf.positions[i * 3 + 1]!;
      const z = buf.positions[i * 3 + 2]!;
      minX = Math.min(minX, x);
      maxX = Math.max(maxX, x);
      minY = Math.min(minY, y);
      maxY = Math.max(maxY, y);
      minZ = Math.min(minZ, z);
      maxZ = Math.max(maxZ, z);
    }
    expect(minX).toBeLessThan(0);
    expect(maxX).toBeGreaterThan(0);
    expect(minY).toBeLessThan(1.4);
    expect(maxY).toBeGreaterThan(1.4);
    expect(minZ).toBeLessThan(0);
    expect(maxZ).toBeGreaterThan(0);
  });

  it('prunes isolated single-observation floaters', () => {
    const map = new VoxelMap({ resolution: 0.05 });
    map.insert({ x: 0, y: 0, z: 0 }, { r: 1, g: 0, b: 0 });
    map.insert({ x: 1, y: 0, z: 0 }, { r: 0, g: 1, b: 0 });
    map.insert({ x: 1.01, y: 0, z: 0 }, { r: 0, g: 0, b: 1 }); // merges with previous → 2 hits
    expect(map.size).toBe(2);
    const removed = map.pruneIsolated(2);
    expect(removed).toBe(1);
    expect(map.size).toBe(1);
    expect(map.getPoints()[0]!.hits).toBeGreaterThanOrEqual(2);
  });
});
