/**
 * Pure helpers for dynamic Three.js point-cloud / trajectory buffer updates.
 * Kept free of WebGL so unit tests can cover draw-range + bounds contracts
 * without constructing a real renderer (flaky under node).
 */

export interface BufferAttrLike {
  array: ArrayLike<number> & { [index: number]: number };
  needsUpdate: boolean;
}

export interface GeometryLike {
  setDrawRange: (start: number, count: number) => void;
  computeBoundingSphere: () => void;
  boundingSphere: { radius: number; center: { x: number; y: number; z: number } } | null;
}

export interface PointCloudAttrs {
  positions: Float32Array;
  colors: Float32Array;
  count: number;
}

/** Copy map buffers into dynamic attributes and refresh draw range / bounds. */
export function syncPointCloudBuffers(
  positionsAttr: BufferAttrLike,
  colorsAttr: BufferAttrLike,
  geometry: GeometryLike,
  attrs: PointCloudAttrs,
  capacity: number,
): number {
  const count = Math.min(attrs.count, capacity);
  for (let i = 0; i < count * 3; i++) {
    positionsAttr.array[i] = attrs.positions[i]!;
    colorsAttr.array[i] = attrs.colors[i]!;
  }
  positionsAttr.needsUpdate = true;
  colorsAttr.needsUpdate = true;
  geometry.setDrawRange(0, count);
  if (count > 0) {
    geometry.computeBoundingSphere();
  }
  return count;
}

/** Copy trajectory samples into a dynamic line buffer. */
export function syncTrajectoryBuffers(
  positions: Float32Array,
  positionAttr: BufferAttrLike,
  geometry: GeometryLike,
  traj: ReadonlyArray<{ x: number; y: number; z: number }>,
  capacity: number,
): number {
  const n = Math.min(traj.length, capacity);
  for (let i = 0; i < n; i++) {
    const p = traj[i]!;
    positions[i * 3] = p.x;
    positions[i * 3 + 1] = p.y;
    positions[i * 3 + 2] = p.z;
  }
  positionAttr.needsUpdate = true;
  geometry.setDrawRange(0, n);
  if (n > 0) {
    geometry.computeBoundingSphere();
  }
  return n;
}

/** Whether dynamic Points/Line should disable frustum culling (empty initial bounds). */
export const DYNAMIC_MAP_FRUSTUM_CULLED = false;
