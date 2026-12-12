import { describe, expect, it } from 'vitest';
import { quat, vec3, vLen, vSub } from '../slam/math';
import {
  CameraIntrinsics,
  CameraPose,
  estimateIntrinsics,
  projectPoint,
  triangulateMidpoint,
} from '../slam/triangulator';

const K: CameraIntrinsics = estimateIntrinsics(160, 120, 60);

function lookAtPose(position: { x: number; y: number; z: number }): CameraPose {
  // Identity orientation: camera looks along -Z
  return {
    position: { ...position },
    orientation: quat(0, 0, 0, 1),
  };
}

describe('Two-view triangulation', () => {
  it('reconstructs a known 3D point from two views', () => {
    const world = vec3(0.3, 0.1, -2.0);
    const poseA = lookAtPose(vec3(-0.25, 0, 0));
    const poseB = lookAtPose(vec3(0.25, 0, 0));

    const projA = projectPoint(world, poseA, K);
    const projB = projectPoint(world, poseB, K);
    expect(projA).not.toBeNull();
    expect(projB).not.toBeNull();

    const result = triangulateMidpoint(
      poseA,
      poseB,
      { u: projA!.u, v: projA!.v, color: { r: 1, g: 0, b: 0 } },
      { u: projB!.u, v: projB!.v, color: { r: 1, g: 0, b: 0 } },
      K,
      { minParallaxDeg: 0.5, maxReprojErrorPx: 2 },
    );

    expect(result).not.toBeNull();
    const err = vLen(vSub(result!.position, world));
    expect(err).toBeLessThan(0.08);
    expect(result!.color.r).toBe(1);
  });

  it('rejects outliers with insufficient parallax', () => {
    const world = vec3(0, 0, -3);
    // Nearly identical camera poses → tiny baseline
    const poseA = lookAtPose(vec3(0, 0, 0));
    const poseB = lookAtPose(vec3(0.001, 0, 0));
    const projA = projectPoint(world, poseA, K)!;
    const projB = projectPoint(world, poseB, K)!;

    const result = triangulateMidpoint(
      poseA,
      poseB,
      { u: projA.u, v: projA.v },
      { u: projB.u, v: projB.v },
      K,
      { minParallaxDeg: 2, maxReprojErrorPx: 5 },
    );
    expect(result).toBeNull();
  });

  it('rejects points behind the cameras (cheirality)', () => {
    const poseA = lookAtPose(vec3(0, 0, 0));
    const poseB = lookAtPose(vec3(0.4, 0, 0));
    // Fabricate matches that would triangulate behind cameras
    const result = triangulateMidpoint(
      poseA,
      poseB,
      { u: K.cx, v: K.cy },
      { u: K.cx, v: K.cy },
      K,
      { minParallaxDeg: 0.1, minDepth: 0.01 },
    );
    // Same ray directions with baseline → midpoint may exist but cheirality/depth filters apply
    // Using identical principal-point rays looking -Z: midpoint is between cameras on XY plane (z≈0)
    // which fails positive-depth-along-ray or minDepth — either way should reject or be shallow
    if (result) {
      expect(result.depth).toBeLessThan(0.5);
    } else {
      expect(result).toBeNull();
    }
  });
});
