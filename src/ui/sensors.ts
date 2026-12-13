export type SensorState = 'ok' | 'pending' | 'unavailable' | 'denied';

export interface SensorStatus {
  camera: SensorState;
  gyro: SensorState;
  accel: SensorState;
}

export interface PermissionResult {
  stream: MediaStream | null;
  status: SensorStatus;
  /** True when motion listeners may be attached (granted or non-iOS fallback). */
  sensorsAllowed: boolean;
  /** Actionable user-facing message when something blocked startup. */
  message: string | null;
}

type PermissionOutcome = 'granted' | 'denied' | 'unsupported';

type PermissionRequestFn = () => Promise<'granted' | 'denied'>;

interface DeviceMotionEventWithPermission {
  requestPermission?: PermissionRequestFn;
}

interface DeviceOrientationEventWithPermission {
  requestPermission?: PermissionRequestFn;
}

/** Injectable deps so unit tests can assert call ordering without a real browser. */
export interface PermissionDeps {
  isSecureContext: boolean;
  hasDeviceMotion: boolean;
  hasDeviceOrientation: boolean;
  requestMotionPermission: () => Promise<PermissionOutcome>;
  requestOrientationPermission: () => Promise<PermissionOutcome>;
  getUserMedia: (constraints: MediaStreamConstraints) => Promise<MediaStream>;
}

export type PermissionMessageKind = 'denied' | 'insecure' | 'camera-denied' | 'unsupported';

export function buildSensorPermissionMessage(opts: { kind: PermissionMessageKind }): string {
  switch (opts.kind) {
    case 'insecure':
      return 'Sensors require a secure (HTTPS) connection. Reload this page over HTTPS and try again.';
    case 'denied':
      return 'Motion & Orientation Access is blocked. In Safari: Settings → Safari → Motion & Orientation Access (or Site Settings for this page), allow it, then tap Start Scanning again.';
    case 'camera-denied':
      return 'Camera permission denied — allow camera access and retry, or try Demo Room Walk instead.';
    case 'unsupported':
      return 'This browser does not expose motion sensors. Try Safari on iPhone, or use Demo Room Walk.';
    default: {
      const _exhaustive: never = opts.kind;
      return _exhaustive;
    }
  }
}

function defaultDeps(): PermissionDeps {
  return {
    isSecureContext: typeof window !== 'undefined' ? window.isSecureContext : true,
    hasDeviceMotion: typeof window !== 'undefined' && typeof window.DeviceMotionEvent !== 'undefined',
    hasDeviceOrientation:
      typeof window !== 'undefined' && typeof window.DeviceOrientationEvent !== 'undefined',
    requestMotionPermission: requestMotionPermissionNative,
    requestOrientationPermission: requestOrientationPermissionNative,
    getUserMedia: (constraints) => navigator.mediaDevices.getUserMedia(constraints),
  };
}

/**
 * Request iOS motion/orientation FIRST (synchronously starting both prompts
 * inside the user-gesture stack), then camera. Safari expires transient
 * activation if getUserMedia (or any other await) runs before requestPermission.
 */
export async function requestAllPermissions(deps?: PermissionDeps): Promise<PermissionResult> {
  const d = deps ?? defaultDeps();
  const status: SensorStatus = {
    camera: 'pending',
    gyro: 'pending',
    accel: 'pending',
  };

  if (!d.isSecureContext) {
    status.camera = 'denied';
    status.gyro = 'denied';
    status.accel = 'denied';
    return {
      stream: null,
      status,
      sensorsAllowed: false,
      message: buildSensorPermissionMessage({ kind: 'insecure' }),
    };
  }

  // CRITICAL: kick off both requestPermission calls synchronously — no awaits
  // above this line other than the secure-context sync check.
  const motionPromise = d.requestMotionPermission();
  const orientPromise = d.requestOrientationPermission();

  const [motionOk, orientOk] = await Promise.all([
    motionPromise.catch((): PermissionOutcome => 'denied'),
    orientPromise.catch((): PermissionOutcome => 'denied'),
  ]);

  applyMotionOrientationStatus(status, motionOk, orientOk, d);

  const sensorsAllowed = computeSensorsAllowed(motionOk, orientOk, status);

  let stream: MediaStream | null = null;
  try {
    stream = await d.getUserMedia({
      video: {
        facingMode: { ideal: 'environment' },
        width: { ideal: 640 },
        height: { ideal: 480 },
      },
      audio: false,
    });
    status.camera = 'ok';
  } catch {
    status.camera = 'denied';
  }

  let message: string | null = null;
  if (status.camera === 'denied') {
    message = buildSensorPermissionMessage({ kind: 'camera-denied' });
  } else if (!sensorsAllowed && (motionOk === 'denied' || orientOk === 'denied')) {
    message = buildSensorPermissionMessage({ kind: 'denied' });
  } else if (
    !d.hasDeviceMotion &&
    !d.hasDeviceOrientation &&
    motionOk === 'unsupported' &&
    orientOk === 'unsupported'
  ) {
    message = buildSensorPermissionMessage({ kind: 'unsupported' });
  }

  return { stream, status, sensorsAllowed, message };
}

function applyMotionOrientationStatus(
  status: SensorStatus,
  motionOk: PermissionOutcome,
  orientOk: PermissionOutcome,
  d: PermissionDeps,
): void {
  if (motionOk === 'granted') {
    status.accel = 'ok';
    status.gyro = 'ok';
  } else if (motionOk === 'denied') {
    status.accel = 'denied';
    status.gyro = 'denied';
  } else {
    // No requestPermission API — assume available if events fire later
    status.accel = 'pending';
    status.gyro = 'pending';
  }

  if (orientOk === 'denied' && status.gyro === 'pending') {
    status.gyro = 'denied';
  } else if (orientOk === 'granted' && status.gyro === 'pending') {
    status.gyro = 'ok';
  } else if (orientOk === 'denied' && motionOk === 'granted') {
    // Orientation denied but motion granted — keep accel ok, gyro still usable via rotationRate
    status.gyro = 'ok';
  }

  if (!d.hasDeviceMotion) {
    status.accel = 'unavailable';
    status.gyro = status.gyro === 'ok' ? 'ok' : 'unavailable';
  }
  if (!d.hasDeviceOrientation && status.gyro === 'pending') {
    status.gyro = 'unavailable';
  }
}

function computeSensorsAllowed(
  motionOk: PermissionOutcome,
  orientOk: PermissionOutcome,
  status: SensorStatus,
): boolean {
  // iOS path: at least one requestPermission existed and was granted
  if (motionOk === 'granted' || orientOk === 'granted') return true;
  // Explicit denial on iOS
  if (motionOk === 'denied' || orientOk === 'denied') return false;
  // Non-iOS: requestPermission unsupported — attach listeners immediately
  if (motionOk === 'unsupported' && orientOk === 'unsupported') {
    return status.accel !== 'unavailable' || status.gyro !== 'unavailable';
  }
  return false;
}

async function requestMotionPermissionNative(): Promise<PermissionOutcome> {
  const Ctor = DeviceMotionEvent as unknown as DeviceMotionEventWithPermission;
  if (typeof Ctor.requestPermission !== 'function') return 'unsupported';
  try {
    return await Ctor.requestPermission();
  } catch {
    return 'denied';
  }
}

async function requestOrientationPermissionNative(): Promise<PermissionOutcome> {
  const Ctor = DeviceOrientationEvent as unknown as DeviceOrientationEventWithPermission;
  if (typeof Ctor.requestPermission !== 'function') return 'unsupported';
  try {
    return await Ctor.requestPermission();
  } catch {
    return 'denied';
  }
}

export function getScreenAngleDeg(): number {
  const so = screen.orientation?.angle;
  if (typeof so === 'number') return so;
  return (window.orientation as number | undefined) ?? 0;
}

export interface AttachSensorListenersOptions {
  /** Only attach after permission granted (or non-iOS fallback). */
  allowed?: boolean;
  target?: Window;
}

/**
 * Attach live DeviceMotion / DeviceOrientation listeners.
 * No-ops (and returns a no-op dispose) when `allowed` is false.
 */
export function attachSensorListeners(
  handlers: {
    onMotion?: (e: DeviceMotionEvent) => void;
    onOrientation?: (e: DeviceOrientationEvent) => void;
  },
  options: AttachSensorListenersOptions = {},
): () => void {
  const allowed = options.allowed !== false;
  if (!allowed) return () => undefined;

  const target = options.target ?? window;
  const motion = (e: DeviceMotionEvent) => handlers.onMotion?.(e);
  const orient = (e: DeviceOrientationEvent) => handlers.onOrientation?.(e);
  target.addEventListener('devicemotion', motion as EventListener);
  target.addEventListener('deviceorientation', orient as EventListener);
  return () => {
    target.removeEventListener('devicemotion', motion as EventListener);
    target.removeEventListener('deviceorientation', orient as EventListener);
  };
}
