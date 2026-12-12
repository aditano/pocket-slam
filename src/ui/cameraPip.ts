import { VisionFrameResult } from '../slam/vision';

/**
 * Picture-in-picture camera preview with feature dots and optical-flow vectors.
 */
export class CameraPip {
  readonly root: HTMLButtonElement;
  private readonly video: HTMLVideoElement;
  private readonly overlay: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private visible = true;
  private usingDemo = false;

  constructor(parent: HTMLElement) {
    this.root = document.createElement('button');
    this.root.type = 'button';
    this.root.className = 'camera-pip';
    this.root.setAttribute('aria-label', 'Toggle camera preview');

    this.video = document.createElement('video');
    this.video.playsInline = true;
    this.video.muted = true;
    this.video.autoplay = true;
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
    }
  }

  getVideo(): HTMLVideoElement {
    return this.video;
  }

  /**
   * Draw feature / flow overlay. `vision` coords are in tracker resolution.
   */
  drawOverlay(vision: VisionFrameResult | null): void {
    const { ctx, overlay } = this;
    const w = overlay.width;
    const h = overlay.height;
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
