import { describe, expect, it } from 'vitest';
import { SlamEngine } from '../slam/engine';
import { ImuFusion } from '../slam/imu';
import {
  Quat,
  Vec3,
  deviceOrientationToQuat,
  orientationToQuat,
  qConj,
  qNlerp,
  qNorm,
  qRotate,
  quat,
  vAdd,
  vLen,
  vSub,
  vec3,
} from '../slam/math';
import { CameraPose, projectPoint } from '../slam/triangulator';
import { TrackedFeature } from '../slam/vision';
import { normalizeDeviceMotionSample } from '../ui/deviceMotion';

/** Deterministic pseudo-random noise in [-1, 1] so tests never flake. */
function makePrng(seed = 0x5eed1234): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return (s / 0xffffffff) * 2 - 1;
  };
}

function buildWall(): Vec3[] {
  const pts: Vec3[] = [];
  for (let row = 0; row < 4; row++) {
    for (let col = 0; col < 5; col++) {
      pts.push(vec3(-0.9 + col * 0.45, -0.5 + row * 0.35, -2.4));
    }
  }
  return pts;
}

function projectTracked(
  worldPts: Vec3[],
  prevPose: CameraPose,
  currPose: CameraPose,
  engine: SlamEngine,
  age: number,
): TrackedFeature[] {
  const K = engine.intrinsics;
  const out: TrackedFeature[] = [];
  for (let i = 0; i < worldPts.length; i++) {
    const a = projectPoint(worldPts[i]!, prevPose, K);
    const b = projectPoint(worldPts[i]!, currPose, K);
    if (!a || !b) continue;
    if (a.u < 2 || a.v < 2 || a.u > 158 || a.v > 118) continue;
    if (b.u < 2 || b.v < 2 || b.u > 158 || b.v > 118) continue;
    out.push({
      id: i + 1,
      x: b.u,
      y: b.v,
      prevX: a.u,
      prevY: a.v,
      score: 100,
      age,
      residual: 0.5,
    });
  }
  return out;
}

describe('IMU coordinate frames & screen orientation consistency', () => {
  it('maps hardware device gravity to world +Y across flat, portrait, yawed, and landscape orientations', () => {
    const g = 9.81;
    const cases: Array<{
      name: string;
      alpha: number;
      beta: number;
      gamma: number;
      screenAngleDeg: number;
      expectedGravityInDevice: Vec3;
    }> = [
      {
        name: 'flat screen-up',
        alpha: 0,
        beta: 0,
        gamma: 0,
        screenAngleDeg: 0,
        expectedGravityInDevice: vec3(0, 0, g),
      },
      {
        name: 'upright portrait',
        alpha: 0,
        beta: 90,
        gamma: 0,
        screenAngleDeg: 0,
        expectedGravityInDevice: vec3(0, g, 0),
      },
      {
        name: 'upright portrait yawed 90°',
        alpha: 90,
        beta: 90,
        gamma: 0,
        screenAngleDeg: 0,
        expectedGravityInDevice: vec3(0, g, 0),
      },
      {
        name: 'upright portrait yawed 180°',
        alpha: 180,
        beta: 90,
        gamma: 0,
        screenAngleDeg: 0,
        expectedGravityInDevice: vec3(0, g, 0),
      },
      {
        name: 'landscape-left (screenAngle=90, +X_dev up)',
        alpha: 90,
        beta: 0,
        gamma: -90,
        screenAngleDeg: 90,
        expectedGravityInDevice: vec3(g, 0, 0),
      },
      {
        name: 'landscape-right (screenAngle=270, -X_dev up)',
        alpha: 270,
        beta: 0,
        gamma: 90,
        screenAngleDeg: 270,
        expectedGravityInDevice: vec3(-g, 0, 0),
      },
    ];

    for (const c of cases) {
      const qDev = deviceOrientationToQuat(c.alpha, c.beta, c.gamma);
      const gWorld = qRotate(qDev, c.expectedGravityInDevice);
      expect(gWorld.x, `${c.name} gx`).toBeCloseTo(0, 4);
      expect(gWorld.y, `${c.name} gy`).toBeCloseTo(g, 4);
      expect(gWorld.z, `${c.name} gz`).toBeCloseTo(0, 4);

      // Verify landscape camera orientation aligns upright +Y_cam with world +Y
      if (c.screenAngleDeg === 90 || c.screenAngleDeg === 270) {
        const qCam = orientationToQuat(c.alpha, c.beta, c.gamma, c.screenAngleDeg);
        const camUp = qRotate(qCam, vec3(0, 1, 0));
        expect(camUp.y, `${c.name} camUp.y`).toBeCloseTo(1, 4);
      }
    }
  });

  it('does not leak √2·g fake acceleration when held stationary in landscape (screenAngle=90/270)', () => {
    for (const cfg of [
      { alpha: 90, beta: 0, gamma: -90, screenAngleDeg: 90, ag: vec3(9.81, 0, 0) },
      { alpha: 270, beta: 0, gamma: 90, screenAngleDeg: 270, ag: vec3(-9.81, 0, 0) },
    ]) {
      const imu = new ImuFusion();
      for (let i = 0; i < 600; i++) {
        imu.update({
          timestampMs: i * 16.67,
          orientation: { alpha: cfg.alpha, beta: cfg.beta, gamma: cfg.gamma },
          screenAngleDeg: cfg.screenAngleDeg,
          gyro: vec3(0, 0, 0),
          accelIncludingGravity: cfg.ag,
        });
      }
      const pose = imu.getPose();
      expect(vLen(pose.position)).toBeLessThan(0.01);
      expect(vLen(pose.velocity)).toBeLessThan(0.005);
    }
  });

  it('blends quaternions across the antipodal sign boundary (359° → 1° wrap) without flipping', () => {
    const qA = orientationToQuat(359, 90, 0, 0);
    const qB = orientationToQuat(1, 90, 0, 0);
    const blended = qNlerp(qA, qB, 0.5);
    const fwdA = qRotate(qA, vec3(0, 0, -1));
    const fwdMid = qRotate(blended, vec3(0, 0, -1));
    // Midpoint forward must stay within ~2° of qA (dot > 0.999), never flipping 180°
    expect(fwdA.x * fwdMid.x + fwdA.y * fwdMid.y + fwdA.z * fwdMid.z).toBeGreaterThan(0.999);

    // Also test direct antipodal negation q vs -q
    const negA: Quat = { x: -qA.x, y: -qA.y, z: -qA.z, w: -qA.w };
    const same = qNlerp(qA, negA, 0.5);
    const fwdSame = qRotate(same, vec3(0, 0, -1));
    expect(fwdA.x * fwdSame.x + fwdA.y * fwdSame.y + fwdA.z * fwdSame.z).toBeGreaterThan(0.9999);
  });

  it('aligns gravity toward vertical even when yawed 180° (body-frame correction check)', () => {
    const imu = new ImuFusion();
    // Seed with phone yawed 180° around Y and pitched 15° off-vertical (no DeviceOrientation updates)
    const startQ = orientationToQuat(180, 105, 0, 0);
    imu.reset({ orientation: startQ });

    // True phone is upright (yaw=180°, beta=90°), so hardware +Y_dev points straight UP: ag = (0, 9.81, 0)
    const gStart = qRotate(imu.getPose().orientation, vec3(0, 1, 0));
    const initialErr = Math.acos(Math.min(1, Math.max(-1, gStart.y)));
    expect(initialErr).toBeGreaterThan(0.2);

    for (let i = 0; i < 300; i++) {
      imu.update({
        timestampMs: i * 16.67,
        gyro: vec3(0, 0, 0),
        accelIncludingGravity: vec3(0, 9.81, 0),
      });
    }

    const gEnd = qRotate(imu.getPose().orientation, vec3(0, 1, 0));
    const finalErr = Math.acos(Math.min(1, Math.max(-1, gEnd.y)));
    expect(finalErr).toBeLessThan(initialErr * 0.5);
  });
});

describe('IMU bias removal, ZUPT, and drift rejection', () => {
  it('holds near-zero drift over 15s when stationary with 3° tilt error, MEMS bias, and noise', () => {
    const imu = new ImuFusion();
    const rand = makePrng(42);
    const bias = vec3(0.18, -0.12, 0.15);
    // True gravity corresponds to upright portrait (beta=90°), but reported orientation has a 3° tilt error (beta=93°)
    const trueQDev = deviceOrientationToQuat(0, 90, 0);
    const trueGInDev = qRotate(qConj(trueQDev), vec3(0, 9.81, 0));

    for (let i = 0; i < 900; i++) {
      const noise = vec3(rand() * 0.04, rand() * 0.04, rand() * 0.04);
      const ag = vAdd(vAdd(trueGInDev, bias), noise);
      imu.update({
        timestampMs: i * 16.67,
        orientation: { alpha: 0, beta: 93, gamma: 1.5 }, // 3° pitch + 1.5° roll tilt error!
        gyro: vec3(rand() * 0.02, rand() * 0.02, rand() * 0.02),
        accelIncludingGravity: ag,
      });
    }

    const pose = imu.getPose();
    expect(vLen(pose.position)).toBeLessThan(0.03);
    expect(vLen(pose.velocity)).toBeLessThan(0.005);
    expect(imu.isStationary()).toBe(true);
  });

  it('recovers via ZUPT even when velocity already exceeded zuptSpeedThreshold (no ZUPT deadlock)', () => {
    const imu = new ImuFusion();
    imu.update({
      timestampMs: 0,
      orientation: { alpha: 0, beta: 90, gamma: 0 },
      accel: vec3(0, 0, 0),
      gyro: vec3(0, 0, 0),
    });

    // Inject speed 0.67 m/s (>> 0.08 m/s). A short quiet interval must not kill a cruise.
    imu.setPoseState({ velocity: vec3(0.6, 0, 0.3) });
    const cruise = vLen(imu.getPose().velocity);

    for (let i = 1; i <= 8; i++) {
      imu.update({
        timestampMs: i * 16.67,
        orientation: { alpha: 0, beta: 90, gamma: 0 },
        accel: vec3(0.01, -0.01, 0.01),
        gyro: vec3(0, 0, 0),
      });
    }
    expect(vLen(imu.getPose().velocity)).toBeGreaterThan(cruise * 0.85);

    // A sustained quiet interval still snaps the drift so speed cannot lock ZUPT out.
    for (let i = 9; i <= 60; i++) {
      imu.update({
        timestampMs: i * 16.67,
        orientation: { alpha: 0, beta: 90, gamma: 0 },
        accel: vec3(0.01, -0.01, 0.01),
        gyro: vec3(0, 0, 0),
      });
    }

    const pose = imu.getPose();
    expect(vLen(pose.velocity)).toBe(0);
    expect(imu.isStationary()).toBe(true);
  });

  it('absorbs a sudden mid-run 3° tilt step while stationary without runaway drift', () => {
    const imu = new ImuFusion();
    const rand = makePrng(99);
    const trueGInDev = vec3(0, 9.81, 0);

    // 1 second level, then orientation suddenly shifts by 3° while phone stays motionless for 12s
    for (let i = 0; i < 780; i++) {
      const beta = i < 60 ? 90 : 93;
      const noise = vec3(rand() * 0.03, rand() * 0.03, rand() * 0.03);
      imu.update({
        timestampMs: i * 16.67,
        orientation: { alpha: 0, beta, gamma: 0 },
        gyro: vec3(rand() * 0.01, rand() * 0.01, rand() * 0.01),
        accelIncludingGravity: vAdd(trueGInDev, noise),
      });
    }

    const poseAfterStep = imu.getPose();
    expect(vLen(poseAfterStep.velocity)).toBe(0);
    expect(vLen(poseAfterStep.position)).toBeLessThan(0.1);

    // Stay still for 5 more seconds — drift must remain essentially zero
    const posBefore = { ...poseAfterStep.position };
    for (let i = 780; i < 1080; i++) {
      const noise = vec3(rand() * 0.03, rand() * 0.03, rand() * 0.03);
      imu.update({
        timestampMs: i * 16.67,
        orientation: { alpha: 0, beta: 93, gamma: 0 },
        gyro: vec3(rand() * 0.01, rand() * 0.01, rand() * 0.01),
        accelIncludingGravity: vAdd(trueGInDev, noise),
      });
    }
    expect(vLen(vSub(imu.getPose().position, posBefore))).toBeLessThan(0.01);
  });
});

describe('End-to-end SlamEngine VIO (no setPose cheating)', () => {
  it('stays near zero drift and creates no fake keyframes or points when stationary for 12s with tilt + bias', () => {
    const engine = new SlamEngine({
      keyframeTranslation: 0.12,
      keyframeRotationDeg: 15,
      visionHz: 18,
    });
    const wall = buildWall();
    const rand = makePrng(7);
    const truePose: CameraPose = { position: vec3(0, 0, 0), orientation: quat() };
    const bias = vec3(0.22, -0.15, 0.25);

    for (let i = 0; i < 720; i++) {
      const t = i * 16.67;
      const noise = vec3(rand() * 0.04, rand() * 0.04, rand() * 0.04);
      engine.stepImu({
        timestampMs: t,
        orientation: { alpha: 0, beta: 92.5, gamma: -1.5 }, // 2.5° pitch + 1.5° roll error
        gyro: vec3(rand() * 0.02, rand() * 0.02, rand() * 0.02),
        accelIncludingGravity: vAdd(vAdd(vec3(0, 9.81, 0), bias), noise),
      });

      if (i % 3 === 0) {
        const feats = projectTracked(wall, truePose, truePose, engine, i);
        engine.injectTrackedFrameForTest(feats, t);
      }
    }

    expect(vLen(engine.getPose().position)).toBeLessThan(0.03);
    expect(engine.getKeyframes().length).toBe(1);
    expect(engine.getMapPoints().length).toBe(0);
  });

  it('produces near-zero translation and 0 points during pure rotation with lever-arm accel (unpinned pose)', () => {
    const engine = new SlamEngine({
      keyframeTranslation: 0.12,
      keyframeRotationDeg: 15,
      visionHz: 18,
    });
    const wall = buildWall();
    const rand = makePrng(13);

    const yawSpeedDegPerSec = 25;
    let prevVisionPose: CameraPose = {
      position: vec3(0, 0, 0),
      orientation: orientationToQuat(0, 90, 0, 0),
    };

    // Rotate 100° smoothly over 4 seconds with realistic wrist lever-arm accel (0.45 m/s²) + tilt bias
    for (let i = 0; i < 240; i++) {
      const t = i * 16.67;
      const alpha = (t / 1000) * yawSpeedDegPerSec;
      const yawRadSec = (yawSpeedDegPerSec * Math.PI) / 180;

      // Lever-arm centripetal + tangential accel + noise while holding phone in hand and turning
      const leverAccel = vec3(
        0.35 * Math.sin(t / 300) + rand() * 0.05,
        0.15 + rand() * 0.04,
        -0.4 + rand() * 0.05,
      );

      engine.stepImu({
        timestampMs: t,
        orientation: { alpha, beta: 90, gamma: 0 },
        gyro: vec3(0, yawRadSec, 0),
        accel: leverAccel,
      });

      if (i % 3 === 0) {
        const trueOrient = orientationToQuat(alpha, 90, 0, 0);
        const currTruePose: CameraPose = { position: vec3(0, 0, 0), orientation: trueOrient };
        const feats = projectTracked(wall, prevVisionPose, currTruePose, engine, i);
        engine.injectTrackedFrameForTest(feats, t);
        prevVisionPose = currTruePose;
      }

      // While the wall is still in frame, vision confirms pure rotation and holds pose.
      if (i === 90) {
        expect(vLen(engine.getPose().position)).toBeLessThan(0.06);
        expect(engine.getMapPoints().length).toBe(0);
      }
    }

    // After the wall leaves the frame, vision can no longer veto the lever-arm
    // integral. It must not triangulate a cloud, and it must not run away.
    expect(vLen(engine.getPose().position)).toBeLessThan(0.4);
    expect(engine.getMapPoints().length).toBe(0);
  });

  it('integrates real lateral motion cleanly, triggers keyframes, triangulates wall points, and stops cleanly', () => {
    const engine = new SlamEngine({
      keyframeTranslation: 0.12,
      keyframeRotationDeg: 15,
      visionHz: 18,
    });
    const wall = buildWall();
    const dtSec = 1 / 60;
    const bias = vec3(0.15, -0.1, 0.12);

    // Phase 1 (0..1s): stationary calibration with bias
    // Phase 2 (1..3s): smooth lateral translation along +X by +0.60 m (1 - cos profile)
    // Phase 3 (3..6s): stationary again for 3 seconds
    const totalDisp = 0.6;
    const moveDuration = 2.0;

    const truePosAt = (tSec: number): Vec3 => {
      if (tSec <= 1.0) return vec3(0, 0, 0);
      if (tSec >= 3.0) return vec3(totalDisp, 0, 0);
      const u = tSec - 1.0;
      const x = 0.5 * totalDisp * (1 - Math.cos((Math.PI * u) / moveDuration));
      return vec3(x, 0, 0);
    };

    const trueAccelAt = (tSec: number): Vec3 => {
      if (tSec <= 1.0 || tSec >= 3.0) return vec3(0, 0, 0);
      const u = tSec - 1.0;
      const omega = Math.PI / moveDuration;
      const ax = 0.5 * totalDisp * omega * omega * Math.cos(omega * u);
      return vec3(ax, 0, 0);
    };

    let prevVisionPose: CameraPose = { position: vec3(0, 0, 0), orientation: quat() };
    let posAtStop = vec3();

    for (let i = 0; i < 360; i++) {
      const tSec = i * dtSec;
      const tMs = tSec * 1000;
      const aTrue = trueAccelAt(tSec);

      engine.stepImu({
        timestampMs: tMs,
        orientation: { alpha: 0, beta: 90, gamma: 0 },
        gyro: vec3(0, 0, 0),
        accel: vAdd(aTrue, bias),
      });

      if (i % 3 === 0) {
        const currTruePose: CameraPose = { position: truePosAt(tSec), orientation: quat() };
        const feats = projectTracked(wall, prevVisionPose, currTruePose, engine, i);
        engine.injectTrackedFrameForTest(feats, tMs);
        prevVisionPose = currTruePose;
      }

      if (i === 210) {
        // Shortly after stopping at t = 3.5s
        posAtStop = { ...engine.getPose().position };
      }
    }

    const finalPose = engine.getPose();
    // Genuine lateral motion moved clearly in +X and built keyframes + wall points
    expect(finalPose.position.x).toBeGreaterThan(0.25);
    expect(Math.abs(finalPose.position.y)).toBeLessThan(0.08);
    expect(Math.abs(finalPose.position.z)).toBeLessThan(0.08);
    expect(engine.getKeyframes().length).toBeGreaterThanOrEqual(2);

    const pts = engine.getMapPoints();
    expect(pts.length).toBeGreaterThan(0);
    // Reconstructed points should stay in front of camera near wall depth (no explosions)
    const saneWallPts = pts.filter((p) => p.z < -0.5 && p.z > -8.0 && Math.abs(p.z - -2.4) < 1.2);
    expect(saneWallPts.length / pts.length).toBeGreaterThan(0.6);

    // After stopping (t = 3.5s → 6.0s), ZUPT holds position steady with no coasting drift
    expect(vLen(vSub(finalPose.position, posAtStop))).toBeLessThan(0.03);
    expect(vLen(finalPose.velocity)).toBeLessThan(0.005);
  });

  it('rejects triangulation when IMU baseline is faked but features have zero derotated disparity', () => {
    const engine = new SlamEngine({ keyframeTranslation: 0.12 });
    const wall = buildWall();
    const staticPose: CameraPose = { position: vec3(0, 0, 0), orientation: quat() };
    const feats = projectTracked(wall, staticPose, staticPose, engine, 1);

    // Initial keyframe at origin
    engine.setPose({ position: vec3(0, 0, 0), orientation: quat() }, 0);
    engine.injectTrackedFrameForTest(feats, 0);
    expect(engine.getKeyframes().length).toBe(1);

    // Simulate a 30 cm fake drift jump while the image features did NOT move
    engine.setPose({ position: vec3(0.3, 0, 0), orientation: quat() }, 100);
    engine.injectTrackedFrameForTest(
      feats.map((f) => ({ ...f, prevX: f.x, prevY: f.y })),
      100,
    );

    expect(engine.getMapPoints().length).toBe(0);
  });

  it('integrates iOS Safari raw DeviceMotion samples in the correct +X direction when translating right', () => {
    const engine = new SlamEngine({ keyframeTranslation: 0.12 });
    const wall = buildWall();
    const dtSec = 1 / 60;
    const totalDisp = 0.5;
    const moveDuration = 1.6;

    const truePosAt = (tSec: number): Vec3 => {
      if (tSec <= 0.5) return vec3(0, 0, 0);
      if (tSec >= 2.1) return vec3(totalDisp, 0, 0);
      const u = tSec - 0.5;
      return vec3(0.5 * totalDisp * (1 - Math.cos((Math.PI * u) / moveDuration)), 0, 0);
    };

    const trueAccelAt = (tSec: number): number => {
      if (tSec <= 0.5 || tSec >= 2.1) return 0;
      const u = tSec - 0.5;
      const omega = Math.PI / moveDuration;
      return 0.5 * totalDisp * omega * omega * Math.cos(omega * u);
    };

    let prevVisionPose: CameraPose = { position: vec3(0, 0, 0), orientation: quat() };

    for (let i = 0; i < 180; i++) {
      const tSec = i * dtSec;
      const tMs = tSec * 1000;
      const ax = trueAccelAt(tSec);

      // Simulate iOS Safari CoreMotion conventions: negated accel & negated accelIncludingGravity
      const sample = normalizeDeviceMotionSample(
        {
          rotationRate: { alpha: 0, beta: 0, gamma: 0 },
          acceleration: { x: -ax, y: 0, z: 0 },
          accelerationIncludingGravity: { x: -ax, y: -9.81, z: 0 },
          interval: dtSec,
        },
        { isIOS: true },
      );

      engine.stepImu({
        timestampMs: tMs,
        orientation: { alpha: 0, beta: 90, gamma: 0 },
        gyro: sample.gyro,
        accel: sample.accel,
        accelIncludingGravity: sample.accelIncludingGravity,
        screenAngleDeg: 0,
      });

      if (i % 3 === 0) {
        const currTruePose: CameraPose = { position: truePosAt(tSec), orientation: quat() };
        const feats = projectTracked(wall, prevVisionPose, currTruePose, engine, i);
        engine.injectTrackedFrameForTest(feats, tMs);
        prevVisionPose = currTruePose;
      }
    }

    const pose = engine.getPose();
    // Must move in POSITIVE +X (not negated -X as the old iOS bug caused)
    expect(pose.position.x).toBeGreaterThan(0.2);
    expect(engine.getKeyframes().length).toBeGreaterThanOrEqual(2);
    expect(engine.getMapPoints().length).toBeGreaterThan(0);
  });
});
