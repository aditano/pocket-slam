import { describe, expect, it } from 'vitest';
import { SlamEngine } from '../slam/engine';
import {
  derotateOpticalFlow,
  estimateTranslation2PtRansac,
  relativeRotation,
  rotationalWarpPoint,
} from '../slam/motion';
import {
  Quat,
  integrateGyro,
  orientationToQuat,
  qMul,
  qNorm,
  qRotate,
  quat,
  vLen,
  vec3,
} from '../slam/math';
import {
  CameraIntrinsics,
  CameraPose,
  estimateIntrinsics,
  pixelToRay,
  projectPoint,
  triangulateMatches,
  triangulateMidpoint,
} from '../slam/triangulator';
import { TrackedFeature } from '../slam/vision';

const K: CameraIntrinsics = estimateIntrinsics(160, 120, 60);

function yawQuat(deg: number): Quat {
  const r = (deg * Math.PI) / 180;
  return qNorm(quat(0, Math.sin(r / 2), 0, Math.cos(r / 2)));
}

function pitchQuat(deg: number): Quat {
  const r = (deg * Math.PI) / 180;
  return qNorm(quat(Math.sin(r / 2), 0, 0, Math.cos(r / 2)));
}

function poseAt(position: { x: number; y: number; z: number }, orientation: Quat): CameraPose {
  return { position: { ...position }, orientation: { ...orientation } };
}

/** Project known world points through two poses to build exact correspondences. */
function projectScene(
  worldPts: Array<{ x: number; y: number; z: number; color?: { r: number; g: number; b: number } }>,
  poseA: CameraPose,
  poseB: CameraPose,
): Array<{
  a: { u: number; v: number; color?: { r: number; g: number; b: number } };
  b: { u: number; v: number; color?: { r: number; g: number; b: number } };
  world: { x: number; y: number; z: number };
}> {
  const out = [];
  for (const w of worldPts) {
    const a = projectPoint(w, poseA, K);
    const b = projectPoint(w, poseB, K);
    if (!a || !b) continue;
    if (a.u < 2 || a.v < 2 || a.u > 158 || a.v > 118) continue;
    if (b.u < 2 || b.v < 2 || b.u > 158 || b.v > 118) continue;
    out.push({
      a: { u: a.u, v: a.v, color: w.color },
      b: { u: b.u, v: b.v, color: w.color },
      world: w,
    });
  }
  return out;
}

describe('Optical-flow derotation (pure rotation must not fake translation)', () => {
  it('subtracts rotational flow so pure yaw yields ~0 translational mean flow', () => {
    const qPrev = quat();
    const qCurr = yawQuat(12);
    const Rrel = relativeRotation(qPrev, qCurr);

    const wall = [
      vec3(-0.8, 0.4, -2.5),
      vec3(0.2, -0.3, -2.5),
      vec3(0.9, 0.1, -2.5),
      vec3(-0.4, -0.5, -2.5),
      vec3(0.0, 0.6, -2.5),
    ];
    const poseA = poseAt(vec3(0, 0, 0), qPrev);
    const poseB = poseAt(vec3(0, 0, 0), qCurr);
    const matches = projectScene(wall, poseA, poseB);
    expect(matches.length).toBeGreaterThan(3);

    const flow = matches.map((m) => ({
      x0: m.a.u,
      y0: m.a.v,
      x1: m.b.u,
      y1: m.b.v,
    }));

    const rawMean = {
      dx: flow.reduce((s, f) => s + (f.x1 - f.x0), 0) / flow.length,
      dy: flow.reduce((s, f) => s + (f.y1 - f.y0), 0) / flow.length,
    };
    expect(Math.hypot(rawMean.dx, rawMean.dy)).toBeGreaterThan(1.5);

    const derot = derotateOpticalFlow(flow, Rrel, K);
    expect(Math.hypot(derot.meanTransFlow.dx, derot.meanTransFlow.dy)).toBeLessThan(0.35);
  });

  it('2-point RANSAC recovers translation direction under known IMU rotation', () => {
    const qPrev = quat();
    const qCurr = yawQuat(5);
    const poseA = poseAt(vec3(0, 0, 0), qPrev);
    const poseB = poseAt(vec3(0.35, 0, 0), qCurr);
    const Rrel = relativeRotation(qPrev, qCurr);

    const wall = [];
    for (let i = 0; i < 20; i++) {
      wall.push(vec3(-1 + (i % 5) * 0.45, -0.6 + Math.floor(i / 5) * 0.4, -2.5));
    }
    const matches = projectScene(wall, poseA, poseB);
    expect(matches.length).toBeGreaterThan(8);

    const corr = matches.map((m) => ({ u0: m.a.u, v0: m.a.v, u1: m.b.u, v1: m.b.v }));
    const est = estimateTranslation2PtRansac(corr, Rrel, K, { iterations: 40, threshPx: 2.5 });
    expect(est).not.toBeNull();
    expect(Math.abs(est!.tHat.x)).toBeGreaterThan(0.85);
    expect(est!.inlierRatio).toBeGreaterThan(0.7);
  });
});

describe('Pure-rotation rejection through SlamEngine', () => {
  it('keeps translation near zero and triangulates 0 junk points while yawing in place', () => {
    const engine = new SlamEngine({
      keyframeTranslation: 0.1,
      keyframeRotationDeg: 8,
      visionHz: 30,
    });

    const worldPts = [
      vec3(-0.6, 0.3, -2.2),
      vec3(0.5, -0.2, -2.4),
      vec3(0.0, 0.5, -2.0),
      vec3(-0.3, -0.4, -2.6),
      vec3(0.7, 0.2, -2.3),
      vec3(-0.9, 0.0, -2.5),
    ];

    let q = quat();
    const pos = vec3(0, 1.4, 0);
    engine.setPose({ orientation: q, position: pos, velocity: vec3() });

    let prevFeatUv = worldPts.map((w, i) => {
      const p = projectPoint(w, poseAt(pos, q), K)!;
      return { id: i + 1, u: p.u, v: p.v };
    });

    // Establish vision orientation before the rotation loop
    engine.injectTrackedFrameForTest(
      prevFeatUv.map(
        (f): TrackedFeature => ({
          id: f.id,
          x: f.u,
          y: f.v,
          prevX: f.u,
          prevY: f.v,
          score: 100,
          age: 0,
          residual: 1,
        }),
      ),
      0,
    );

    for (let step = 1; step <= 40; step++) {
      const yawRate = 0.6;
      const dtMs = 33;
      const qPrev = q;
      q = qNorm(integrateGyro(q, vec3(0, yawRate, 0), dtMs / 1000));
      engine.setPose({ orientation: q, position: pos, velocity: vec3() });

      // Raw rotational meanFlow (the old bug feed) — engine must ignore / derotate
      const poseA = poseAt(pos, qPrev);
      const poseB = poseAt(pos, q);
      const matches = projectScene(worldPts, poseA, poseB);
      const meanFlow = {
        dx: matches.reduce((s, m) => s + (m.b.u - m.a.u), 0) / Math.max(1, matches.length),
        dy: matches.reduce((s, m) => s + (m.b.v - m.a.v), 0) / Math.max(1, matches.length),
      };

      engine.stepImu(
        {
          timestampMs: step * dtMs,
          gyro: { x: 0, y: yawRate, z: 0 },
          accel: { x: 0, y: 0, z: 0 },
        },
        meanFlow,
      );
      // Pin translation after IMU (ZUPT / residual) — orientation free to change
      engine.setPose({ orientation: q, position: pos, velocity: vec3() });

      const nextFeatUv = worldPts.map((w, i) => {
        const p = projectPoint(w, poseB, K);
        return p
          ? { id: i + 1, u: p.u, v: p.v }
          : { id: i + 1, u: prevFeatUv[i]!.u, v: prevFeatUv[i]!.v };
      });

      engine.injectTrackedFrameForTest(
        nextFeatUv.map((f, i): TrackedFeature => {
          const prev = prevFeatUv[i]!;
          // Also verify rotational warp helper matches projections
          const warped = rotationalWarpPoint(
            prev.u,
            prev.v,
            relativeRotation(qPrev, q),
            K,
          );
          expect(Math.hypot(warped.u - f.u, warped.v - f.v)).toBeLessThan(1.25);
          return {
            id: f.id,
            x: f.u,
            y: f.v,
            prevX: prev.u,
            prevY: prev.v,
            score: 100,
            age: step,
            residual: 1,
          };
        }),
        step * dtMs,
      );
      prevFeatUv = nextFeatUv;
    }

    const pose = engine.getPose();
    expect(vLen(vSubPos(pose.position, pos))).toBeLessThan(0.08);
    expect(engine.getMapPoints().length).toBe(0);
  });
});

function vSubPos(
  a: { x: number; y: number; z: number },
  b: { x: number; y: number; z: number },
): { x: number; y: number; z: number } {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

describe('3D box room / planar wall reconstruction', () => {
  it('reconstructs wall planes with low median error and rejects outlier matches', () => {
    const qA = quat();
    const qB = qMul(yawQuat(3), pitchQuat(1));
    const poseA = poseAt(vec3(0, 1.4, 0), qA);
    const poseB = poseAt(vec3(0.4, 1.4, 0.05), qB);

    const wallZ: Array<{ x: number; y: number; z: number; color: { r: number; g: number; b: number } }> =
      [];
    const wallX: typeof wallZ = [];
    for (let i = 0; i < 24; i++) {
      wallZ.push({
        x: -1.2 + (i % 6) * 0.4,
        y: 0.4 + Math.floor(i / 6) * 0.45,
        z: -2.5,
        color: { r: 0.9, g: 0.5, b: 0.4 },
      });
    }
    for (let i = 0; i < 16; i++) {
      wallX.push({
        x: 2.0,
        y: 0.5 + (i % 4) * 0.4,
        z: -2.8 + Math.floor(i / 4) * 0.5,
        color: { r: 0.4, g: 0.7, b: 0.9 },
      });
    }

    const good = [...projectScene(wallZ, poseA, poseB), ...projectScene(wallX, poseA, poseB)];
    expect(good.length).toBeGreaterThan(20);

    const outliers = [];
    const nOut = Math.floor(good.length * 0.2);
    for (let i = 0; i < nOut; i++) {
      outliers.push({
        a: { u: 10 + Math.random() * 140, v: 10 + Math.random() * 100 },
        b: { u: 10 + Math.random() * 140, v: 10 + Math.random() * 100 },
        world: vec3(0, 0, 0),
      });
    }
    const all = [...good, ...outliers];
    const matches = all.map((m) => ({ a: m.a, b: m.b }));

    const Rrel = relativeRotation(poseA.orientation, poseB.orientation);
    const corr = matches.map((m) => ({ u0: m.a.u, v0: m.a.v, u1: m.b.u, v1: m.b.v }));
    const est = estimateTranslation2PtRansac(corr, Rrel, K, { iterations: 80, threshPx: 2.5 });
    expect(est).not.toBeNull();
    expect(est!.inlierRatio).toBeGreaterThan(0.55);

    const inlierMatches = matches.filter((_, i) => est!.inlierMask[i]);
    const points = triangulateMatches(poseA, poseB, inlierMatches, K, {
      minParallaxDeg: 2.0,
      minDepth: 0.25,
      maxDepth: 15,
      maxReprojErrorPx: 2.5,
    });

    expect(points.length).toBeGreaterThan(12);

    const dists = points.map((p) => {
      const dZ = Math.abs(p.position.z - -2.5);
      const dX = Math.abs(p.position.x - 2.0);
      return Math.min(dZ, dX);
    });
    dists.sort((a, b) => a - b);
    const median = dists[Math.floor(dists.length / 2)]!;
    expect(median).toBeLessThan(0.12);

    const inlierPlane = dists.filter((d) => d < 0.25).length / dists.length;
    expect(inlierPlane).toBeGreaterThan(0.75);

    for (const p of points) {
      expect(p.depth).toBeLessThan(15);
      expect(p.depth).toBeGreaterThan(0.25);
      expect(vLen(p.position)).toBeLessThan(20);
    }
  });

  it('rejects insufficient parallax and bad reprojection before accepting points', () => {
    const poseA = poseAt(vec3(0, 0, 0), quat());
    const poseB = poseAt(vec3(0.002, 0, 0), quat());
    const world = vec3(0.1, 0, -3);
    const a = projectPoint(world, poseA, K)!;
    const b = projectPoint(world, poseB, K)!;
    const result = triangulateMidpoint(poseA, poseB, a, b, K, {
      minParallaxDeg: 2.5,
      minDepth: 0.25,
      maxReprojErrorPx: 2.5,
    });
    expect(result).toBeNull();
  });
});

describe('Coordinate frame / orientation consistency', () => {
  it('maps DeviceOrientation yaw so rear-camera forward (-Z) turns with alpha', () => {
    // Upright phone: beta≈90. With rear-camera extrinsic, optical axis is horizontal.
    const q0 = orientationToQuat(0, 90, 0, 0);
    const q90 = orientationToQuat(90, 90, 0, 0);

    const forward0 = qRotate(q0, vec3(0, 0, -1));
    const forward90 = qRotate(q90, vec3(0, 0, -1));

    expect(Math.abs(forward0.y)).toBeLessThan(0.35);
    expect(Math.abs(forward90.y)).toBeLessThan(0.35);

    const dot =
      forward0.x * forward90.x + forward0.y * forward90.y + forward0.z * forward90.z;
    expect(dot).toBeLessThan(0.35);
  });

  it('pixel rays look along -Z and +X image right / +Y image down maps correctly', () => {
    const center = pixelToRay(K.cx, K.cy, K);
    expect(center.z).toBeLessThan(0);
    expect(Math.abs(center.x)).toBeLessThan(1e-6);
    expect(Math.abs(center.y)).toBeLessThan(1e-6);

    const right = pixelToRay(K.cx + 40, K.cy, K);
    expect(right.x).toBeGreaterThan(0);

    const down = pixelToRay(K.cx, K.cy + 40, K);
    expect(down.y).toBeLessThan(0);
  });

  it('pitching phone changes the camera forward elevation', () => {
    const level = orientationToQuat(0, 90, 0, 0);
    const pitched = orientationToQuat(0, 60, 0, 0);
    const f0 = qRotate(level, vec3(0, 0, -1));
    const f1 = qRotate(pitched, vec3(0, 0, -1));
    expect(Math.abs(f1.y - f0.y)).toBeGreaterThan(0.15);
  });
});
