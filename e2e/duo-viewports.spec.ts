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

      // Animated canvas → MediaStream for getUserMedia.
      const canvas = document.createElement('canvas');
      canvas.width = 640;
      canvas.height = 480;
      const ctx = canvas.getContext('2d')!;
      let frame = 0;
      const paint = () => {
        frame += 1;
        ctx.fillStyle = '#1a3038';
        ctx.fillRect(0, 0, 640, 480);
        // Moving bright blocks so Harris + optical flow have signal
        for (let i = 0; i < 12; i++) {
          const x = (40 + i * 45 + frame * 1.2) % 600;
          const y = 40 + (i % 4) * 90;
          ctx.fillStyle = '#e8f0ff';
          ctx.fillRect(x, y, 18, 18);
        }
        requestAnimationFrame(paint);
      };
      paint();

      const stream = canvas.captureStream(30);
      const mediaDevices = navigator.mediaDevices;
      mediaDevices.getUserMedia = async () => stream;
    });

    await page.goto('./');
    await page.getByRole('button', { name: /Start Scanning/i }).click();

    // Drive DeviceMotion / DeviceOrientation while the live loop runs.
    await page.evaluate(async () => {
      const fire = (i: number) => {
        const motion = new DeviceMotionEvent('devicemotion', {
          acceleration: { x: 0.15, y: 0, z: 0 },
          accelerationIncludingGravity: { x: 0.15, y: 9.81, z: 0 },
          rotationRate: { alpha: 0, beta: 2, gamma: 0 },
          interval: 16,
        } as DeviceMotionEventInit);
        const orient = new DeviceOrientationEvent('deviceorientation', {
          alpha: i * 0.2,
          beta: 5,
          gamma: 0,
          absolute: false,
        } as DeviceOrientationEventInit);
        window.dispatchEvent(motion);
        window.dispatchEvent(orient);
      };
      for (let i = 0; i < 90; i++) {
        fire(i);
        await new Promise((r) => setTimeout(r, 33));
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
        timeout: 15_000,
      })
      .toBeGreaterThan(0);

    const serious = errors.filter((e) => !/favicon/i.test(e));
    expect(serious).toEqual([]);
  });
});
