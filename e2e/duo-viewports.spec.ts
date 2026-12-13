import { expect, test, Page } from '@playwright/test';

const VIEWPORTS = [
  { name: 'duo-inner-portrait', width: 840, height: 951 },
  { name: 'duo-inner-landscape', width: 951, height: 840 },
  { name: 'cover-portrait', width: 368, height: 800 },
  { name: 'cover-landscape', width: 800, height: 368 },
] as const;

async function collectConsoleErrors(page: Page): Promise<string[]> {
  const errors: string[] = [];
  page.on('pageerror', (err) => errors.push(String(err)));
  page.on('console', (msg) => {
    if (msg.type() === 'error') errors.push(msg.text());
  });
  return errors;
}

function parseTelemetry(text: string): { points: number; keyframes: number } {
  const pts = Number(/(\d+)\s*pts/.exec(text)?.[1] ?? NaN);
  const kf = Number(/(\d+)\s*kf/.exec(text)?.[1] ?? NaN);
  return { points: pts, keyframes: kf };
}

test.describe('iPhone Duo viewports — Demo Room Walk map', () => {
  for (const vp of VIEWPORTS) {
    test(`demo accumulates points at ${vp.name} (${vp.width}×${vp.height})`, async ({
      page,
    }) => {
      const errors = await collectConsoleErrors(page);
      await page.setViewportSize({ width: vp.width, height: vp.height });
      await page.goto('./');

      await expect(page.getByRole('button', { name: /Demo Room Walk/i })).toBeVisible();
      await page.getByRole('button', { name: /Demo Room Walk/i }).click();

      const telemetry = page.locator('.hud-telemetry');
      await expect(telemetry).toBeVisible({ timeout: 10_000 });

      // Demo seeds the voxel map immediately and keeps walking.
      await expect
        .poll(async () => parseTelemetry(await telemetry.innerText()).points, {
          timeout: 8_000,
        })
        .toBeGreaterThan(0);

      await expect
        .poll(async () => parseTelemetry(await telemetry.innerText()).keyframes, {
          timeout: 8_000,
        })
        .toBeGreaterThan(0);

      await expect(page.locator('canvas.slam-canvas')).toBeVisible();
      await expect(page.locator('.camera-pip')).toBeVisible();

      // Filter known benign noise; fail on real runtime errors.
      const serious = errors.filter(
        (e) =>
          !/favicon/i.test(e) &&
          !/DevTools/i.test(e) &&
          !/Download the React DevTools/i.test(e),
      );
      expect(serious).toEqual([]);
    });
  }
});

test.describe('Live mode with mocked camera + IMU', () => {
  test('maps keyframes and 3D points from synthetic stream + motion', async ({ page }) => {
    const errors = await collectConsoleErrors(page);
    await page.setViewportSize({ width: 840, height: 951 });

    await page.addInitScript(() => {
      // Mock iOS-style permission APIs (granted).
      const grant = async () => 'granted' as const;
      (
        window as unknown as {
          DeviceMotionEvent: { requestPermission?: () => Promise<'granted' | 'denied'> };
        }
      ).DeviceMotionEvent.requestPermission = grant;
      (
        window as unknown as {
          DeviceOrientationEvent: { requestPermission?: () => Promise<'granted' | 'denied'> };
        }
      ).DeviceOrientationEvent.requestPermission = grant;

      /**
       * Physically consistent handheld sim (matches unit-test motion profile):
       * 0–1s stationary bias calibration, 1–3s lateral +0.6 m cosine pulse,
       * then hold. Camera canvas projects a fronto-parallel wall so vision
       * parallax agrees with IMU translation (required after ZUPT tightening).
       */
      type Sim = {
        t0: number | null;
        truePosX: (tSec: number) => number;
        trueAccelX: (tSec: number) => number;
      };
      const totalDisp = 0.6;
      const moveDuration = 2.0;
      const sim: Sim = {
        t0: null,
        truePosX: (tSec: number) => {
          if (tSec <= 1.0) return 0;
          if (tSec >= 3.0) return totalDisp;
          const u = tSec - 1.0;
          return 0.5 * totalDisp * (1 - Math.cos((Math.PI * u) / moveDuration));
        },
        trueAccelX: (tSec: number) => {
          if (tSec <= 1.0 || tSec >= 3.0) return 0;
          const u = tSec - 1.0;
          const omega = Math.PI / moveDuration;
          return 0.5 * totalDisp * omega * omega * Math.cos(omega * u);
        },
      };
      (
        window as unknown as { __pocketSlamLiveSim?: Sim }
      ).__pocketSlamLiveSim = sim;

      const wall: Array<{ x: number; y: number; z: number }> = [];
      for (let row = 0; row < 4; row++) {
        for (let col = 0; col < 5; col++) {
          wall.push({ x: -0.9 + col * 0.45, y: -0.5 + row * 0.35, z: -2.4 });
        }
      }
      // Same ~60° HFOV convention as SlamEngine intrinsics, at 640×480.
      const fx = 640 / (2 * Math.tan(((60 / 2) * Math.PI) / 180));
      const fy = fx;
      const cx = 320;
      const cy = 240;

      const canvas = document.createElement('canvas');
      canvas.width = 640;
      canvas.height = 480;
      const ctx = canvas.getContext('2d')!;

      const paint = (camX: number) => {
        ctx.fillStyle = '#1a3038';
        ctx.fillRect(0, 0, 640, 480);
        for (const p of wall) {
          const lx = p.x - camX;
          const ly = p.y;
          const lz = p.z;
          if (lz >= -1e-6) continue;
          const u = cx + fx * (lx / -lz);
          const v = cy + fy * (-ly / -lz);
          if (u < 8 || u > 632 || v < 8 || v > 472) continue;
          ctx.fillStyle = '#e8f0ff';
          ctx.fillRect(u - 11, v - 11, 22, 22);
          ctx.fillStyle = '#1a3038';
          ctx.fillRect(u - 4, v - 4, 8, 8);
        }
      };

      paint(0);

      const mediaDevices = navigator.mediaDevices;
      mediaDevices.getUserMedia = async () => {
        sim.t0 = performance.now();
        const tick = () => {
          const t0 = sim.t0;
          if (t0 != null) {
            const tSec = (performance.now() - t0) / 1000;
            paint(sim.truePosX(tSec));
          }
          requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
        return canvas.captureStream(30);
      };
    });

    await page.goto('./');
    await page.getByRole('button', { name: /Start Scanning/i }).click();

    // Desktop Chromium reports portrait screen angle 0 with a landscape
    // getUserMedia buffer, so auto upright correction applies +90° CW. Our
    // wall projection is already upright in the buffer (sensor-sim style), so
    // lock Rot to 0° and reset before driving the timed motion profile.
    await expect(page.getByRole('button', { name: /Rot auto/i })).toBeVisible();
    await page.getByRole('button', { name: /Rot auto/i }).click();
    await expect(page.getByRole('button', { name: /Rot 0°/i })).toBeVisible();
    await page.getByRole('button', { name: /^Reset$/i }).click();

    // Drive DeviceMotion / DeviceOrientation in lockstep with the shared sim clock.
    await page.evaluate(async () => {
      const sim = (
        window as unknown as {
          __pocketSlamLiveSim?: {
            t0: number | null;
            trueAccelX: (tSec: number) => number;
          };
        }
      ).__pocketSlamLiveSim;
      if (!sim) throw new Error('live sim missing');

      for (let i = 0; i < 200 && sim.t0 == null; i++) {
        await new Promise((r) => setTimeout(r, 10));
      }
      if (sim.t0 == null) throw new Error('live sim never started');

      // Restart the motion/paint clock after Rot lock + Reset.
      sim.t0 = performance.now();
      const endMs = sim.t0 + 5000;
      while (performance.now() < endMs) {
        const tSec = (performance.now() - sim.t0) / 1000;
        const ax = sim.trueAccelX(tSec);
        const motion = new DeviceMotionEvent('devicemotion', {
          acceleration: { x: ax, y: 0, z: 0 },
          accelerationIncludingGravity: { x: ax, y: 9.81, z: 0 },
          rotationRate: { alpha: 0, beta: 0, gamma: 0 },
          interval: 16,
        } as DeviceMotionEventInit);
        // Upright portrait phone looking forward (matches VIO unit tests).
        const orient = new DeviceOrientationEvent('deviceorientation', {
          alpha: 0,
          beta: 90,
          gamma: 0,
          absolute: false,
        } as DeviceOrientationEventInit);
        window.dispatchEvent(motion);
        window.dispatchEvent(orient);
        await new Promise((r) => setTimeout(r, 16));
      }
    });

    const telemetry = page.locator('.hud-telemetry');
    await expect(telemetry).toBeVisible({ timeout: 10_000 });
    await expect(telemetry).toContainText(/live/);

    // Features should be tracking from the mocked camera.
    await expect
      .poll(async () => {
        const t = await telemetry.innerText();
        return Number(/(\d+)\s*feat/.exec(t)?.[1] ?? 0);
      }, { timeout: 12_000 })
      .toBeGreaterThan(0);

    // Optical-flow VO + lowered KF thresholds should produce a real map.
    await expect
      .poll(async () => parseTelemetry(await telemetry.innerText()).keyframes, {
        timeout: 15_000,
      })
      .toBeGreaterThan(0);
    await expect
      .poll(async () => parseTelemetry(await telemetry.innerText()).points, {
        timeout: 20_000,
      })
      .toBeGreaterThan(0);

    const serious = errors.filter((e) => !/favicon/i.test(e));
    expect(serious).toEqual([]);
  });
});
