import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  DYNAMIC_MAP_FRUSTUM_CULLED,
  syncPointCloudBuffers,
  syncTrajectoryBuffers,
} from '../ui/pointCloudSync';

const root = resolve(import.meta.dirname, '../..');

describe('Scene3D dynamic point cloud visibility', () => {
  it('disables frustum culling for dynamic map Points / Lines', () => {
    expect(DYNAMIC_MAP_FRUSTUM_CULLED).toBe(false);
    const src = readFileSync(resolve(root, 'src/ui/scene3d.ts'), 'utf8');
    expect(src).toMatch(/frustumCulled\s*=\s*DYNAMIC_MAP_FRUSTUM_CULLED/);
    expect(src).toMatch(/computeBoundingSphere|syncPointCloudBuffers/);
  });

  it('marks buffer attributes needsUpdate and refreshes bounding sphere after sync', () => {
    const positions = new Float32Array(12);
    const colors = new Float32Array(12);
    const positionsAttr = { array: positions, needsUpdate: false };
    const colorsAttr = { array: colors, needsUpdate: false };
    let drawCount = -1;
    let computed = false;
    const geometry = {
      setDrawRange: (_s: number, c: number) => {
        drawCount = c;
      },
      computeBoundingSphere: () => {
        computed = true;
        geometry.boundingSphere = {
          radius: 3.2,
          center: { x: 2, y: 0, z: -3 },
        };
      },
      boundingSphere: null as { radius: number; center: { x: number; y: number; z: number } } | null,
    };

    const count = syncPointCloudBuffers(
      positionsAttr,
      colorsAttr,
      geometry,
      {
        positions: new Float32Array([2, 0, -3, -1, 1, -2]),
        colors: new Float32Array([1, 1, 1, 0.2, 0.8, 1]),
        count: 2,
      },
      4,
    );

    expect(count).toBe(2);
    expect(drawCount).toBe(2);
    expect(positionsAttr.needsUpdate).toBe(true);
    expect(colorsAttr.needsUpdate).toBe(true);
    expect(computed).toBe(true);
    expect(geometry.boundingSphere).not.toBeNull();
    expect(geometry.boundingSphere!.radius).toBeGreaterThan(0);
    expect(positions[0]).toBe(2);
    expect(positions[3]).toBe(-1);
  });

  it('updates trajectory draw range and bounds', () => {
    const buf = new Float32Array(30);
    const attr = { array: buf, needsUpdate: false };
    let drawCount = 0;
    const geometry = {
      setDrawRange: (_s: number, c: number) => {
        drawCount = c;
      },
      computeBoundingSphere: () => {
        geometry.boundingSphere = { radius: 1, center: { x: 0, y: 0, z: 0 } };
      },
      boundingSphere: null as { radius: number; center: { x: number; y: number; z: number } } | null,
    };

    const n = syncTrajectoryBuffers(
      buf,
      attr,
      geometry,
      [
        { x: 0, y: 1, z: 0 },
        { x: 0.1, y: 1, z: -0.2 },
      ],
      10,
    );
    expect(n).toBe(2);
    expect(drawCount).toBe(2);
    expect(attr.needsUpdate).toBe(true);
    expect(geometry.boundingSphere?.radius).toBeGreaterThan(0);
  });
});
