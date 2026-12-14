import { VisionFrameResult } from '../slam/vision';
import {
  RotationQuarter,
  drawVideoFrameOriented,
  resolveCameraRotationQuarters,
  rotationCssTransform,
} from './cameraOrientation';

/**
 * Picture-in-picture camera preview with feature dots and optical-flow vectors.
 * Applies upright orientation correction so foldable / Duo inner displays match
 * the SLAM frame pipeline (same quarters used by drawVideoFrameOriented).
 */
export class CameraPip {
  readonly root: HTMLButtonElement;
  private readonly video: HTMLVideoElement;
  private readonly overlay: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private visible = true;
  private usingDemo = false;
  private rotationQuarters: RotationQuarter = 0;
  /** null = auto; 0–3 = extra CW quarters on top of auto. */
  private manualSteps: number | null = null;

  constructor(parent: HTMLElement) {
    this.root = document.createElement('button');
    this.root.type = 'button';
    this.root.className = 'camera-pip';
    this.root.setAttribute('aria-label', 'Toggle camera preview');

    this.video = document.createElement('video');
    this.video.playsInline = true;
    this.video.muted = true;
    this.video.autoplay = true;
    // Older iOS Safari requires the webkit attribute for inline playback.
    this.video.setAttribute('playsinline', 'true');
    this.video.setAttribute('webkit-playsinline', 'true');
    this.video.setAttribute('muted', 'true');
    this.video.className = 'camera-pip-video';

    this.overlay = document.createElement('canvas');
    this.overlay.className = 'camera-pip-overlay';
    this.overlay.width = 320;
    this.overlay.height = 240;

    const ctx = this.overlay.getContext('2d');
    if (!ctx) throw new Error('2D context unavailable');
    this.ctx = ctx;

    this.root.appendChild(this.video);
    this.root.appendChild(this.overlay);
    parent.appendChild(this.root);

    this.root.addEventListener('click', () => {
      this.visible = !this.visible;
      this.root.classList.toggle('hidden-pip', !this.visible);
    });
  }

  async attachStream(stream: MediaStream): Promise<void> {
    this.usingDemo = false;
    this.video.srcObject = stream;
    try {
      await this.video.play();
    } catch {
      // Autoplay may be blocked briefly; user gesture already happened.
    }
  }

  setDemoMode(active: boolean): void {
    this.usingDemo = active;
    if (active) {
      this.video.srcObject = null;
      this.setRotationQuarters(0);
    }
  }

  getVideo(): HTMLVideoElement {
    return this.video;
  }

  getRotationQuarters(): RotationQuarter {
    return this.rotationQuarters;
  }

  getManualSteps(): number | null {
    return this.manualSteps;
  }

  /** Cycle manual override: auto → +0 → +1 → +2 → +3 → auto. */
  cycleManualRotation(): { mode: 'auto' | 'manual'; steps: number | null; quarters: RotationQuarter } {
    if (this.manualSteps == null) {
      this.manualSteps = 0;
    } else if (this.manualSteps >= 3) {
      this.manualSteps = null;
    } else {
      this.manualSteps += 1;
    }
    this.refreshOrientation();
    return {
      mode: this.manualSteps == null ? 'auto' : 'manual',
      steps: this.manualSteps,
      quarters: this.rotationQuarters,
    };
  }

  /**
   * Recompute upright rotation from video intrinsics + screen angle.
   * Call on orientationchange / resize / after stream metadata loads.
   */
  refreshOrientation(opts?: {
    screenAngleDeg?: number;
    viewportWidth?: number;
    viewportHeight?: number;
  }): RotationQuarter {
    const screenAngleDeg =
      opts?.screenAngleDeg ??
      (typeof screen !== 'undefined' && typeof screen.orientation?.angle === 'number'
        ? screen.orientation.angle
        : ((typeof window !== 'undefined' ? (window.orientation as number | undefined) : 0) ?? 0));

    const quarters = resolveCameraRotationQuarters({
      videoWidth: this.video.videoWidth || 640,
      videoHeight: this.video.videoHeight || 480,
      screenAngleDeg,
      viewportWidth: opts?.viewportWidth,
      viewportHeight: opts?.viewportHeight,
      manualSteps: this.manualSteps,
    });
    this.setRotationQuarters(quarters);
    return quarters;
  }

  setRotationQuarters(quarters: RotationQuarter): void {
    this.rotationQuarters = quarters;
    // Only the video buffer needs CSS rotation. Overlay draws upright vision
    // coords (same space as drawVideoFrameOriented), so it must stay unrotated.
    this.video.style.transformOrigin = 'center center';
    this.video.style.transform = rotationCssTransform(quarters);
    this.overlay.style.transform = 'none';
  }

  /**
   * Draw feature / flow overlay. `vision` coords are in tracker resolution
   * (already upright — same orientation as the rotated preview).
   */
  drawOverlay(vision: VisionFrameResult | null): void {
    const { ctx, overlay } = this;
    const w = overlay.width;
    const h = overlay.height;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, w, h);

    if (this.usingDemo) {
      // Synthetic preview backdrop
      const g = ctx.createLinearGradient(0, 0, w, h);
      g.addColorStop(0, '#132028');
      g.addColorStop(1, '#1a3038');
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h);
      ctx.fillStyle = 'rgba(124, 240, 224, 0.7)';
      ctx.font = '12px ui-monospace, monospace';
      ctx.fillText('DEMO FEED', 10, 18);
    } else if (this.video.readyState >= 2 && this.video.videoWidth > 0) {
      // Same uniform cover as the tracker, so dots sit on this bitmap
      // rather than on a CSS-rotated crop of the raw video.
      drawVideoFrameOriented(ctx, this.video, w, h, this.rotationQuarters);
    }

    if (!vision) return;

    const sx = w / vision.width;
    const sy = h / vision.height;

    // Flow vectors
    ctx.strokeStyle = 'rgba(61, 214, 198, 0.75)';
    ctx.lineWidth = 1;
    for (const f of vision.flow) {
      ctx.beginPath();
      ctx.moveTo(f.x0 * sx, f.y0 * sy);
      ctx.lineTo(f.x1 * sx, f.y1 * sy);
      ctx.stroke();
    }

    // Feature dots
    for (const feat of vision.features) {
      ctx.beginPath();
      ctx.fillStyle = feat.age > 3 ? '#7cf0e0' : '#f0c27c';
      ctx.arc(feat.x * sx, feat.y * sy, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}
