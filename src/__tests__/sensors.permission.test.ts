import { describe, expect, it, vi, beforeEach, afterEach } from 'vitest';
import {
  attachSensorListeners,
  buildSensorPermissionMessage,
  requestAllPermissions,
  type PermissionDeps,
} from '../ui/sensors';

function deferred<T>(): {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (reason?: unknown) => void;
} {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function mockStream(): MediaStream {
  return { id: 'mock-stream' } as unknown as MediaStream;
}

describe('iOS sensor permission flow', () => {
  beforeEach(() => {
    vi.stubGlobal('isSecureContext', true);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('invokes motion + orientation requestPermission synchronously before getUserMedia', async () => {
    const order: string[] = [];
    const motion = deferred<'granted' | 'denied'>();
    const orient = deferred<'granted' | 'denied'>();

    const deps: PermissionDeps = {
      isSecureContext: true,
      hasDeviceMotion: true,
      hasDeviceOrientation: true,
      requestMotionPermission: () => {
        order.push('motion-start');
        return motion.promise;
      },
      requestOrientationPermission: () => {
        order.push('orient-start');
        return orient.promise;
      },
      getUserMedia: async () => {
        order.push('getUserMedia');
        return mockStream();
      },
    };

    const pending = requestAllPermissions(deps);

    // Before any permission promise resolves, both requestPermission calls must
    // already have started — and getUserMedia must not have run yet.
    expect(order).toEqual(['motion-start', 'orient-start']);
    expect(order).not.toContain('getUserMedia');

    motion.resolve('granted');
    orient.resolve('granted');
    const result = await pending;

    expect(order).toEqual(['motion-start', 'orient-start', 'getUserMedia']);
    expect(result.status.camera).toBe('ok');
    expect(result.status.gyro).toBe('ok');
    expect(result.status.accel).toBe('ok');
    expect(result.stream).toBeTruthy();
    expect(result.sensorsAllowed).toBe(true);
  });

  it('awaits motion/orientation concurrently via Promise.all semantics', async () => {
    const order: string[] = [];
    const motion = deferred<'granted' | 'denied'>();
    const orient = deferred<'granted' | 'denied'>();

    const pending = requestAllPermissions({
      isSecureContext: true,
      hasDeviceMotion: true,
      hasDeviceOrientation: true,
      requestMotionPermission: () => {
        order.push('motion-start');
        return motion.promise.then((v) => {
          order.push('motion-done');
          return v;
        });
      },
      requestOrientationPermission: () => {
        order.push('orient-start');
        return orient.promise.then((v) => {
          order.push('orient-done');
          return v;
        });
      },
      getUserMedia: async () => {
        order.push('getUserMedia');
        return mockStream();
      },
    });

    // Resolve orientation first — motion still pending. getUserMedia must wait
    // for BOTH (Promise.all), not race/sequence one-then-the-other after media.
    orient.resolve('granted');
    await Promise.resolve();
    expect(order).toContain('orient-done');
    expect(order).not.toContain('getUserMedia');

    motion.resolve('granted');
    await pending;
    expect(order.indexOf('getUserMedia')).toBeGreaterThan(order.indexOf('motion-done'));
    expect(order.indexOf('getUserMedia')).toBeGreaterThan(order.indexOf('orient-done'));
  });

  it('marks gyro/accel denied and surfaces actionable message when permission denied', async () => {
    const result = await requestAllPermissions({
      isSecureContext: true,
      hasDeviceMotion: true,
      hasDeviceOrientation: true,
      requestMotionPermission: async () => 'denied',
      requestOrientationPermission: async () => 'denied',
      getUserMedia: async () => mockStream(),
    });

    expect(result.status.gyro).toBe('denied');
    expect(result.status.accel).toBe('denied');
    expect(result.sensorsAllowed).toBe(false);
    expect(result.message).toMatch(/Motion & Orientation/i);
    expect(result.message).toMatch(/Safari|Settings|reload|HTTPS/i);
  });

  it('explains non-HTTPS / insecure context without calling getUserMedia', async () => {
    const getUserMedia = vi.fn(async () => mockStream());
    const result = await requestAllPermissions({
      isSecureContext: false,
      hasDeviceMotion: true,
      hasDeviceOrientation: true,
      requestMotionPermission: async () => 'unsupported',
      requestOrientationPermission: async () => 'unsupported',
      getUserMedia,
    });

    expect(getUserMedia).not.toHaveBeenCalled();
    expect(result.stream).toBeNull();
    expect(result.sensorsAllowed).toBe(false);
    expect(result.message).toMatch(/HTTPS|secure/i);
  });

  it('falls back on non-iOS when requestPermission is unsupported', async () => {
    const result = await requestAllPermissions({
      isSecureContext: true,
      hasDeviceMotion: true,
      hasDeviceOrientation: true,
      requestMotionPermission: async () => 'unsupported',
      requestOrientationPermission: async () => 'unsupported',
      getUserMedia: async () => mockStream(),
    });

    expect(result.status.camera).toBe('ok');
    expect(result.status.gyro).toBe('pending');
    expect(result.status.accel).toBe('pending');
    expect(result.sensorsAllowed).toBe(true);
    expect(result.stream).toBeTruthy();
  });

  it('only attaches motion listeners when sensors are allowed', () => {
    const add = vi.fn();
    const remove = vi.fn();
    const target = {
      addEventListener: add,
      removeEventListener: remove,
    } as unknown as Window;

    const deniedDispose = attachSensorListeners(
      { onMotion: () => undefined, onOrientation: () => undefined },
      { allowed: false, target },
    );
    expect(add).not.toHaveBeenCalled();
    deniedDispose();
    expect(remove).not.toHaveBeenCalled();

    const okDispose = attachSensorListeners(
      { onMotion: () => undefined, onOrientation: () => undefined },
      { allowed: true, target },
    );
    expect(add).toHaveBeenCalledWith('devicemotion', expect.any(Function));
    expect(add).toHaveBeenCalledWith('deviceorientation', expect.any(Function));
    okDispose();
    expect(remove).toHaveBeenCalledTimes(2);
  });

  it('buildSensorPermissionMessage covers denied and insecure cases', () => {
    expect(buildSensorPermissionMessage({ kind: 'denied' })).toMatch(/Motion & Orientation/i);
    expect(buildSensorPermissionMessage({ kind: 'insecure' })).toMatch(/HTTPS/i);
    expect(buildSensorPermissionMessage({ kind: 'camera-denied' })).toMatch(/Camera/i);
  });
});
