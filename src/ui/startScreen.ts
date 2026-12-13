export interface StartScreenResult {
  mode: 'live' | 'demo';
}

/**
 * Full-viewport entry screen with Start Scanning + Demo Room Walk.
 */
export class StartScreen {
  readonly root: HTMLElement;

  constructor(
    parent: HTMLElement,
    onStart: (result: StartScreenResult) => void | Promise<void>,
  ) {
    this.root = document.createElement('div');
    this.root.className = 'start-screen';
    this.root.innerHTML = `
      <div class="start-glow"></div>
      <div class="start-content">
        <p class="start-eyebrow">On-device visual-inertial mapping</p>
        <h1 class="start-brand">Pocket SLAM</h1>
        <p class="start-copy">
          Map a room in 3D using only your rear camera, gyroscope, and accelerometer —
          everything runs locally in the browser.
        </p>
        <div class="start-actions">
          <button type="button" class="start-btn primary" data-action="live">Start Scanning</button>
          <button type="button" class="start-btn secondary" data-action="demo">Demo Room Walk</button>
        </div>
        <div class="start-status" aria-live="polite"></div>
        <div class="start-pills">
          <span class="status-pill pending" data-pill="camera">Camera: pending</span>
          <span class="status-pill pending" data-pill="gyro">Gyro: pending</span>
          <span class="status-pill pending" data-pill="accel">Accel: pending</span>
        </div>
      </div>
    `;
    parent.appendChild(this.root);

    const status = this.root.querySelector('.start-status') as HTMLElement;

    this.root.querySelectorAll<HTMLButtonElement>('[data-action]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const mode = btn.dataset.action === 'demo' ? 'demo' : 'live';
        btn.disabled = true;
        status.classList.remove('error');
        status.textContent =
          mode === 'live'
            ? 'Requesting Motion & Orientation, then camera…'
            : 'Loading demo room…';
        try {
          await onStart({ mode });
        } catch (err) {
          status.textContent = err instanceof Error ? err.message : 'Failed to start — tap to retry';
          status.classList.add('error');
          // Re-enable actions so user can retry or fall back to Demo Room Walk
          this.root.querySelectorAll<HTMLButtonElement>('[data-action]').forEach((b) => {
            b.disabled = false;
          });
        }
      });
    });
  }

  setPills(status: { camera: string; gyro: string; accel: string }): void {
    for (const key of ['camera', 'gyro', 'accel'] as const) {
      const el = this.root.querySelector(`[data-pill="${key}"]`);
      if (!el) continue;
      const state = status[key];
      el.className = `status-pill ${state}`;
      el.textContent = `${key[0]!.toUpperCase()}${key.slice(1)}: ${state}`;
    }
  }

  hide(): void {
    this.root.classList.add('hidden');
  }

  show(): void {
    this.root.classList.remove('hidden');
  }
}
