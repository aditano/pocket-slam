import './style.css';
import { DemoRoomWalk } from './slam/demo';
import { SlamEngine } from './slam/engine';
import { VisionTracker } from './slam/vision';
import { CameraPip } from './ui/cameraPip';
import { Hud } from './ui/hud';
import { MiniMap } from './ui/minimap';
import { Scene3D } from './ui/scene3d';
import {
  SensorStatus,
  attachSensorListeners,
  getScreenAngleDeg,
  requestAllPermissions,
} from './ui/sensors';
import { StartScreen } from './ui/startScreen';
import {
  bindViewportResize,
  isCompactCoverDisplay,
  readStageSize,
} from './ui/viewport';

const app = document.querySelector<HTMLDivElement>('#app');
if (!app) throw new Error('#app missing');

const stage = document.createElement('div');
stage.className = 'slam-stage';
app.appendChild(stage);

const engine = new SlamEngine();
const demo = new DemoRoomWalk();
const scene = new Scene3D(stage);
const minimap = new MiniMap(app);
const pip = new CameraPip(app);

let sensorStatus: SensorStatus = {
  camera: 'pending',
  gyro: 'pending',
  accel: 'pending',
};
let disposeSensors: (() => void) | null = null;
let running = false;
let lastFrameMs = performance.now();
let lastVisionResult = null as ReturnType<VisionTracker['processGray']> | null;
let latestOrientation: { alpha: number; beta: number; gamma: number } | null = null;
let latestMotion: {
  gyro?: { x: number; y: number; z: number };
  accel?: { x: number; y: number; z: number };
  accelIncludingGravity?: { x: number; y: number; z: number };
} | null = null;

const processCanvas = document.createElement('canvas');
processCanvas.width = engine.vision.width;
processCanvas.height = engine.vision.height;
const processCtx = processCanvas.getContext('2d', { willReadFrequently: true });

const hud = new Hud(app, {
  onTogglePause: () => {
    engine.setPaused(!engine.isPaused());
  },
  onToggleFollow: () => {
    scene.toggleMode();
  },
  onReset: () => {
    engine.reset();
    demo.reset();
    if (engine.getTelemetry().mode === 'demo') {
      demo.ensureSeeded(engine);
    }
  },
  onExport: () => {
    const ply = engine.exportPly();
    const blob = new Blob([ply], { type: 'application/octet-stream' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `pocket-slam-${Date.now()}.ply`;
    a.click();
    URL.revokeObjectURL(url);
  },
});

const startScreen = new StartScreen(app, async ({ mode }) => {
  if (mode === 'live') {
    const result = await requestAllPermissions();
    sensorStatus = result.status;
    startScreen.setPills(sensorStatus);
    hud.updateSensors(sensorStatus);

    if (!result.stream) {
      throw new Error(result.message ?? 'Camera permission denied — try Demo Room Walk instead.');
    }
    if (!result.sensorsAllowed) {
      // Release camera — motion is required for live VIO; keep start screen for retry.
      for (const track of result.stream.getTracks()) track.stop();
      throw new Error(
        result.message ??
          'Motion & Orientation Access is required. Allow it in Safari settings, then retry.',
      );
    }
    await pip.attachStream(result.stream);
    pip.setDemoMode(false);
    engine.setMode('live');
    wireLiveSensors(true);
    wireColorSamplerFromVideo();
  } else {
    sensorStatus = { camera: 'unavailable', gyro: 'ok', accel: 'ok' };
    startScreen.setPills(sensorStatus);
    hud.updateSensors(sensorStatus);
    pip.setDemoMode(true);
    engine.setMode('demo');
    engine.reset();
    demo.reset();
    demo.ensureSeeded(engine);
  }

  startScreen.hide();
  running = true;
});

function wireLiveSensors(allowed: boolean): void {
  disposeSensors?.();
  // Only attach after permission granted (or non-iOS where requestPermission is absent).
  disposeSensors = attachSensorListeners(
    {
      onMotion: (e) => {
        const rr = e.rotationRate;
        const accel = e.acceleration;
        const ag = e.accelerationIncludingGravity;
        latestMotion = {
          gyro:
            rr && rr.alpha != null && rr.beta != null && rr.gamma != null
              ? {
                  // DeviceMotion rotationRate is deg/s; map iOS body axes → local IMU frame.
                  // beta→x (pitch rate), gamma→y (roll rate), alpha→z (yaw rate).
                  x: ((rr.beta ?? 0) * Math.PI) / 180,
                  y: ((rr.gamma ?? 0) * Math.PI) / 180,
                  z: ((rr.alpha ?? 0) * Math.PI) / 180,
                }
              : undefined,
          accel:
            accel && accel.x != null
              ? { x: accel.x ?? 0, y: accel.y ?? 0, z: accel.z ?? 0 }
              : undefined,
          accelIncludingGravity:
            ag && ag.x != null ? { x: ag.x ?? 0, y: ag.y ?? 0, z: ag.z ?? 0 } : undefined,
        };
        if (latestMotion.gyro || latestMotion.accel || latestMotion.accelIncludingGravity) {
          if (sensorStatus.gyro === 'pending' && latestMotion.gyro) sensorStatus.gyro = 'ok';
          if (
            sensorStatus.accel === 'pending' &&
            (latestMotion.accel || latestMotion.accelIncludingGravity)
          ) {
            sensorStatus.accel = 'ok';
          }
        }
      },
      onOrientation: (e) => {
        if (e.alpha == null || e.beta == null || e.gamma == null) return;
        // DeviceOrientation alpha/beta/gamma (degrees) → VIO via ImuFusion / orientationToQuat.
        latestOrientation = { alpha: e.alpha, beta: e.beta, gamma: e.gamma };
        if (sensorStatus.gyro === 'pending') sensorStatus.gyro = 'ok';
      },
    },
    { allowed },
  );
}

function wireColorSamplerFromVideo(): void {
  engine.setColorSampler((u, v) => {
    if (!processCtx) return { r: 0.6, g: 0.7, b: 0.75 };
    try {
      const x = Math.max(0, Math.min(processCanvas.width - 1, Math.round(u)));
      const y = Math.max(0, Math.min(processCanvas.height - 1, Math.round(v)));
      const pix = processCtx.getImageData(x, y, 1, 1).data;
      return { r: pix[0]! / 255, g: pix[1]! / 255, b: pix[2]! / 255 };
    } catch {
      return { r: 0.6, g: 0.7, b: 0.75 };
    }
  });
}

function captureVisionFromVideo(): Float32Array | null {
  const video = pip.getVideo();
  if (!processCtx || video.readyState < 2) return null;
  processCtx.drawImage(video, 0, 0, processCanvas.width, processCanvas.height);
  const rgba = processCtx.getImageData(0, 0, processCanvas.width, processCanvas.height).data;
  return VisionTracker.rgbaToGray(rgba, processCanvas.width, processCanvas.height);
}

function tick(now: number): void {
  requestAnimationFrame(tick);
  const dt = Math.min(0.05, (now - lastFrameMs) / 1000);
  lastFrameMs = now;

  if (!running) {
    scene.render();
    return;
  }

  if (engine.getTelemetry().mode === 'demo') {
    if (!engine.isPaused()) {
      const vision = demo.step(engine, dt, now);
      if (vision) lastVisionResult = vision;
    }
  } else if (!engine.isPaused()) {
    engine.stepImu({
      timestampMs: now,
      gyro: latestMotion?.gyro,
      accel: latestMotion?.accel,
      accelIncludingGravity: latestMotion?.accelIncludingGravity,
      orientation: latestOrientation ?? undefined,
      screenAngleDeg: getScreenAngleDeg(),
    });

    const gray = captureVisionFromVideo();
    if (gray) {
      const result = engine.stepVision(gray, now);
      if (result) lastVisionResult = result;
    }
  }

  scene.syncFromEngine(engine);
  scene.render();
  minimap.draw(engine);
  pip.drawOverlay(lastVisionResult);
  hud.updateTelemetry(engine.getTelemetry(), scene.getMode() === 'follow');
  hud.updateSensors(sensorStatus);
}

function applyViewportLayout(): void {
  const size = readStageSize(stage, window.visualViewport);
  scene.onResize(size.width, size.height);
  document.querySelector('#app')?.classList.toggle(
    'cover-compact',
    isCompactCoverDisplay(size.width, size.height),
  );
}

bindViewportResize({
  onResize: () => applyViewportLayout(),
  getSize: () => readStageSize(stage, window.visualViewport),
  syncCssVar: true,
});

requestAnimationFrame(tick);
