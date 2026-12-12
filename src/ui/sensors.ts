export type SensorState = 'ok' | 'pending' | 'unavailable' | 'denied';

export interface SensorStatus {
  camera: SensorState;
  gyro: SensorState;
  accel: SensorState;
}

export interface PermissionResult {
  stream: MediaStream | null;
  status: SensorStatus;
}

type PermissionRequestFn = () => Promise<'granted' | 'denied'>;

interface DeviceMotionEventWithPermission {
  requestPermission?: PermissionRequestFn;
}

interface DeviceOrientationEventWithPermission {
  requestPermission?: PermissionRequestFn;
}

/**
 * Request camera + motion/orientation permissions inside a single user gesture.
 */
export async function requestAllPermissions(): Promise<PermissionResult> {
  const status: SensorStatus = {
    camera: 'pending',
    gyro: 'pending',
    accel: 'pending',
  };

  let stream: MediaStream | null = null;

  try {
    stream = await navigator.mediaDevices.getUserMedia({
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

  // iOS 13+ permission prompts must run in the same gesture stack
  const motionOk = await requestMotionPermission();
  const orientOk = await requestOrientationPermission();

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
  }

  // Graceful desktop / unavailable fallback
  if (!window.DeviceMotionEvent) {
    status.accel = 'unavailable';
    status.gyro = status.gyro === 'ok' ? 'ok' : 'unavailable';
  }
  if (!window.DeviceOrientationEvent && status.gyro === 'pending') {
    status.gyro = 'unavailable';
  }

  return { stream, status };
}

async function requestMotionPermission(): Promise<'granted' | 'denied' | 'unsupported'> {
  const Ctor = DeviceMotionEvent as unknown as DeviceMotionEventWithPermission;
  if (typeof Ctor.requestPermission !== 'function') return 'unsupported';
  try {
    return await Ctor.requestPermission();
  } catch {
    return 'denied';
  }
}

async function requestOrientationPermission(): Promise<'granted' | 'denied' | 'unsupported'> {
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

/**
 * Attach live DeviceMotion / DeviceOrientation listeners.
 * Returns a dispose function.
 */
export function attachSensorListeners(handlers: {
  onMotion?: (e: DeviceMotionEvent) => void;
  onOrientation?: (e: DeviceOrientationEvent) => void;
}): () => void {
  const motion = (e: DeviceMotionEvent) => handlers.onMotion?.(e);
  const orient = (e: DeviceOrientationEvent) => handlers.onOrientation?.(e);
  window.addEventListener('devicemotion', motion);
  window.addEventListener('deviceorientation', orient);
  return () => {
    window.removeEventListener('devicemotion', motion);
    window.removeEventListener('deviceorientation', orient);
  };
}
