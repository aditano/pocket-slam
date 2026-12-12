import { SlamEngine } from '../slam/engine';
import { Quat, Vec3 } from '../slam/math';

/**
 * Live top-down XZ floorplan overlay with trajectory, points, and heading cone.
 */
export class MiniMap {
  readonly root: HTMLButtonElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private expanded = false;

  constructor(parent: HTMLElement) {
    this.root = document.createElement('button');
    this.root.type = 'button';
    this.root.className = 'minimap';
    this.root.setAttribute('aria-label', 'Toggle mini-map size');

    this.canvas = document.createElement('canvas');
    this.canvas.width = 280;
    this.canvas.height = 280;
    this.root.appendChild(this.canvas);
    parent.appendChild(this.root);

    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('2D context unavailable');
    this.ctx = ctx;

    this.root.addEventListener('click', () => {
      this.expanded = !this.expanded;
      this.root.classList.toggle('expanded', this.expanded);
    });
  }

  draw(engine: SlamEngine): void {
    const { ctx, canvas } = this;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Background
    ctx.fillStyle = 'rgba(8, 14, 20, 0.82)';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = 'rgba(61, 214, 198, 0.35)';
    ctx.lineWidth = 2;
    ctx.strokeRect(1, 1, w - 2, h - 2);

    const pose = engine.getPose();
    const scale = this.expanded ? 28 : 22;
    const cx = w / 2;
    const cy = h / 2;

    const toScreen = (x: number, z: number) => ({
      x: cx + (x - pose.position.x) * scale,
      y: cy + (z - pose.position.z) * scale,
    });

    // Points
    const points = engine.getMapPoints();
    const step = Math.max(1, Math.floor(points.length / 2500));
    for (let i = 0; i < points.length; i += step) {
      const p = points[i]!;
      const s = toScreen(p.x, p.z);
      if (s.x < 0 || s.y < 0 || s.x > w || s.y > h) continue;
      ctx.fillStyle = `rgb(${Math.round(p.r * 255)},${Math.round(p.g * 255)},${Math.round(p.b * 255)})`;
      ctx.fillRect(s.x, s.y, 2, 2);
    }

    // Trajectory
    const traj = engine.getTrajectory();
    if (traj.length > 1) {
      ctx.beginPath();
      ctx.strokeStyle = 'rgba(61, 214, 198, 0.85)';
      ctx.lineWidth = 1.5;
      for (let i = 0; i < traj.length; i++) {
        const p = traj[i]!;
        const s = toScreen(p.x, p.z);
        if (i === 0) ctx.moveTo(s.x, s.y);
        else ctx.lineTo(s.x, s.y);
      }
      ctx.stroke();
    }

    // Heading cone
    this.drawHeading(cx, cy, pose.orientation);

    // Crosshair
    ctx.strokeStyle = 'rgba(124, 240, 224, 0.25)';
    ctx.beginPath();
    ctx.moveTo(cx - 8, cy);
    ctx.lineTo(cx + 8, cy);
    ctx.moveTo(cx, cy - 8);
    ctx.lineTo(cx, cy + 8);
    ctx.stroke();
  }

  private drawHeading(cx: number, cy: number, orientation: Quat): void {
    const forward = rotateYaw(orientation);
    const angle = Math.atan2(forward.x, forward.z);
    const len = 22;
    const spread = 0.45;

    const { ctx } = this;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + Math.sin(angle - spread) * len, cy + Math.cos(angle - spread) * len);
    ctx.lineTo(cx + Math.sin(angle + spread) * len, cy + Math.cos(angle + spread) * len);
    ctx.closePath();
    ctx.fillStyle = 'rgba(124, 240, 224, 0.55)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(124, 240, 224, 0.95)';
    ctx.stroke();
  }
}

function rotateYaw(q: Quat): Vec3 {
  // Forward (-Z) rotated by quaternion, projected to XZ
  const v = { x: 0, y: 0, z: -1 };
  const ix = q.w * v.x + q.y * v.z - q.z * v.y;
  const iy = q.w * v.y + q.z * v.x - q.x * v.z;
  const iz = q.w * v.z + q.x * v.y - q.y * v.x;
  const iw = -q.x * v.x - q.y * v.y - q.z * v.z;
  return {
    x: ix * q.w + iw * -q.x + iy * -q.z - iz * -q.y,
    y: iy * q.w + iw * -q.y + iz * -q.x - ix * -q.z,
    z: iz * q.w + iw * -q.z + ix * -q.y - iy * -q.x,
  };
}
