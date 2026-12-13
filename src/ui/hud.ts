import { EngineTelemetry } from '../slam/engine';
import { SensorStatus } from './sensors';

export interface HudActions {
  onTogglePause: () => void;
  onToggleFollow: () => void;
  onReset: () => void;
  onExport: () => void;
  /** Optional escape hatch for foldable Safari camera orientation quirks. */
  onRotateCamera?: () => void;
}

/**
 * Compact spatial-HUD controls + telemetry strip.
 */
export class Hud {
  readonly root: HTMLElement;
  private readonly telemetryEl: HTMLElement;
  private readonly sensorsEl: HTMLElement;
  private readonly pauseBtn: HTMLButtonElement;
  private readonly followBtn: HTMLButtonElement;
  private readonly rotateBtn: HTMLButtonElement | null;

  constructor(parent: HTMLElement, actions: HudActions) {
    this.root = document.createElement('div');
    this.root.className = 'hud';

    this.telemetryEl = document.createElement('div');
    this.telemetryEl.className = 'hud-telemetry';
    this.telemetryEl.textContent = '—';

    this.sensorsEl = document.createElement('div');
    this.sensorsEl.className = 'hud-sensors';

    const controls = document.createElement('div');
    controls.className = 'hud-controls';

    this.pauseBtn = button('Pause', () => actions.onTogglePause());
    this.followBtn = button('Follow', () => actions.onToggleFollow());
    controls.append(
      this.pauseBtn,
      this.followBtn,
      button('Reset', () => actions.onReset()),
      button('Export PLY', () => actions.onExport()),
    );

    if (actions.onRotateCamera) {
      this.rotateBtn = button('Rot auto', () => actions.onRotateCamera?.());
      this.rotateBtn.title = 'Cycle camera rotation (auto → 0° → 90° → 180° → 270°)';
      this.rotateBtn.classList.add('hud-btn-rotate');
      controls.append(this.rotateBtn);
    } else {
      this.rotateBtn = null;
    }

    this.root.append(this.telemetryEl, this.sensorsEl, controls);
    parent.appendChild(this.root);
  }

  updateTelemetry(t: EngineTelemetry, followMode: boolean): void {
    const imu = typeof t.imuHz === 'number' ? ` · ${t.imuHz} imu` : '';
    this.telemetryEl.textContent = `${t.points} pts · ${t.keyframes} kf · ${t.fps} fps · ${t.features} feat${imu} · ${t.mode}`;
    this.pauseBtn.textContent = t.paused ? 'Resume' : 'Pause';
    this.followBtn.textContent = followMode ? 'Follow' : 'Orbit';
    this.followBtn.classList.toggle('active', followMode);
  }

  updateRotateLabel(mode: 'auto' | 'manual', steps: number | null): void {
    if (!this.rotateBtn) return;
    if (mode === 'auto' || steps == null) {
      this.rotateBtn.textContent = 'Rot auto';
      this.rotateBtn.classList.remove('active');
    } else {
      this.rotateBtn.textContent = `Rot ${steps * 90}°`;
      this.rotateBtn.classList.add('active');
    }
  }

  updateSensors(status: SensorStatus): void {
    this.sensorsEl.innerHTML = '';
    this.sensorsEl.append(
      pill('Cam', status.camera),
      pill('Gyro', status.gyro),
      pill('Accel', status.accel),
    );
  }
}

function button(label: string, onClick: () => void): HTMLButtonElement {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'hud-btn';
  b.textContent = label;
  b.addEventListener('click', onClick);
  return b;
}

function pill(label: string, state: 'ok' | 'pending' | 'unavailable' | 'denied'): HTMLElement {
  const el = document.createElement('span');
  el.className = `status-pill ${state}`;
  el.textContent = `${label}: ${state}`;
  return el;
}
