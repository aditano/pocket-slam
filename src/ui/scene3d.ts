import * as THREE from 'three';
import { SlamEngine } from '../slam/engine';
import { Quat, Vec3 } from '../slam/math';
import {
  DYNAMIC_MAP_FRUSTUM_CULLED,
  syncPointCloudBuffers,
  syncTrajectoryBuffers,
} from './pointCloudSync';

export type CameraMode = 'follow' | 'orbit';

/**
 * Interactive Three.js room map: point cloud, frustum, trajectory, floor grid.
 * Touch: 1-finger orbit, 2-finger pinch zoom & pan (orbit mode).
 */
export class Scene3D {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene: THREE.Scene;
  readonly camera: THREE.PerspectiveCamera;
  readonly canvas: HTMLCanvasElement;

  private points: THREE.Points;
  private positionsAttr: THREE.BufferAttribute;
  private colorsAttr: THREE.BufferAttribute;
  private trajectoryLine: THREE.Line;
  private trajectoryPositions: Float32Array;
  private frustum: THREE.LineSegments;
  private mode: CameraMode = 'follow';
  private orbitTheta = 0.6;
  private orbitPhi = 0.8;
  private orbitRadius = 4.5;
  private orbitTarget = new THREE.Vector3(0, 1.2, 0);
  private panOffset = new THREE.Vector3();
  private capacity = 50_000;

  private pointers = new Map<number, { x: number; y: number }>();
  private lastPinchDist = 0;

  constructor(container: HTMLElement) {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0a0e14);
    this.scene.fog = new THREE.FogExp2(0x0a0e14, 0.045);

    this.camera = new THREE.PerspectiveCamera(60, 1, 0.05, 80);
    this.camera.position.set(0, 2.2, 4);

    this.renderer = new THREE.WebGLRenderer({
      antialias: false,
      powerPreference: 'high-performance',
      alpha: false,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(container.clientWidth, container.clientHeight, false);
    this.canvas = this.renderer.domElement;
    this.canvas.className = 'slam-canvas';
    this.canvas.style.touchAction = 'none';
    container.appendChild(this.canvas);

    // Floor grid
    const grid = new THREE.GridHelper(12, 24, 0x1c3a3a, 0x132028);
    grid.position.y = 0;
    this.scene.add(grid);

    // Ambient + soft key light for points readability
    this.scene.add(new THREE.AmbientLight(0x8899aa, 0.6));

    // Point cloud geometry
    const pos = new Float32Array(this.capacity * 3);
    const col = new Float32Array(this.capacity * 3);
    const geo = new THREE.BufferGeometry();
    this.positionsAttr = new THREE.BufferAttribute(pos, 3);
    this.colorsAttr = new THREE.BufferAttribute(col, 3);
    this.positionsAttr.setUsage(THREE.DynamicDrawUsage);
    this.colorsAttr.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('position', this.positionsAttr);
    geo.setAttribute('color', this.colorsAttr);
    geo.setDrawRange(0, 0);

    // Retina iPhones clamp tiny gl_PointSize — use a larger world size.
    const dpr = typeof window !== 'undefined' ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    const mat = new THREE.PointsMaterial({
      size: 0.055 * Math.max(1, dpr * 0.65),
      vertexColors: true,
      sizeAttenuation: true,
      transparent: true,
      opacity: 0.95,
    });
    this.points = new THREE.Points(geo, mat);
    // Dynamic buffers start with an empty bounding sphere at the origin; keep
    // points/lines visible until we recompute bounds after each sync.
    this.points.frustumCulled = DYNAMIC_MAP_FRUSTUM_CULLED;
    this.scene.add(this.points);

    // Trajectory ribbon
    this.trajectoryPositions = new Float32Array(5000 * 3);
    const tGeo = new THREE.BufferGeometry();
    tGeo.setAttribute('position', new THREE.BufferAttribute(this.trajectoryPositions, 3));
    tGeo.setDrawRange(0, 0);
    this.trajectoryLine = new THREE.Line(
      tGeo,
      new THREE.LineBasicMaterial({ color: 0x3dd6c6, transparent: true, opacity: 0.85 }),
    );
    this.trajectoryLine.frustumCulled = DYNAMIC_MAP_FRUSTUM_CULLED;
    this.scene.add(this.trajectoryLine);

    // Camera frustum wireframe
    this.frustum = this.createFrustum();
    this.scene.add(this.frustum);

    this.bindTouch();
    this.onResize(container.clientWidth, container.clientHeight);
  }

  setMode(mode: CameraMode): void {
    this.mode = mode;
  }

  getMode(): CameraMode {
    return this.mode;
  }

  toggleMode(): CameraMode {
    this.mode = this.mode === 'follow' ? 'orbit' : 'follow';
    return this.mode;
  }

  onResize(width: number, height: number): void {
    if (width < 1 || height < 1) return;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height, false);
  }

  syncFromEngine(engine: SlamEngine): void {
    // Prefer multi-observation voxels so isolated floaters don't clutter the map
    const attrs = engine.map.toBufferAttributes({ preferMultiObs: true, minHits: 2 });
    const count = syncPointCloudBuffers(
      this.positionsAttr,
      this.colorsAttr,
      this.points.geometry,
      attrs,
      this.capacity,
    );

    const traj = engine.getTrajectory();
    const tAttr = this.trajectoryLine.geometry.getAttribute('position') as THREE.BufferAttribute;
    syncTrajectoryBuffers(
      this.trajectoryPositions,
      tAttr,
      this.trajectoryLine.geometry,
      traj,
      5000,
    );

    const pose = engine.getPose();
    this.updateFrustum(pose.position, pose.orientation);
    this.updateCamera(pose.position, pose.orientation);

    // Auto-frame orbit target toward newly mapped content so points are visible
    // immediately after the first triangulations (not stuck looking at origin).
    if (count > 0 && this.mode === 'orbit') {
      const sphere = this.points.geometry.boundingSphere;
      if (sphere && Number.isFinite(sphere.center.x)) {
        this.orbitTarget.lerp(sphere.center, 0.08);
      }
    }
  }

  render(): void {
    this.renderer.render(this.scene, this.camera);
  }

  dispose(): void {
    this.canvas.remove();
    this.renderer.dispose();
  }

  private updateCamera(position: Vec3, orientation: Quat): void {
    if (this.mode === 'follow') {
      const back = rotateVec(orientation, { x: 0, y: 0.35, z: 1.8 });
      this.camera.position.set(position.x + back.x, position.y + back.y + 0.4, position.z + back.z);
      const forward = rotateVec(orientation, { x: 0, y: 0, z: -2 });
      this.camera.lookAt(position.x + forward.x, position.y + forward.y, position.z + forward.z);
    } else {
      const target = this.orbitTarget.clone().add(this.panOffset);
      const x = target.x + this.orbitRadius * Math.sin(this.orbitPhi) * Math.cos(this.orbitTheta);
      const y = target.y + this.orbitRadius * Math.cos(this.orbitPhi);
      const z = target.z + this.orbitRadius * Math.sin(this.orbitPhi) * Math.sin(this.orbitTheta);
      this.camera.position.set(x, y, z);
      this.camera.lookAt(target);
    }
  }

  private updateFrustum(position: Vec3, orientation: Quat): void {
    this.frustum.position.set(position.x, position.y, position.z);
    this.frustum.quaternion.set(orientation.x, orientation.y, orientation.z, orientation.w);
  }

  private createFrustum(): THREE.LineSegments {
    const len = 0.55;
    const hw = 0.28;
    const hh = 0.2;
    const verts = new Float32Array([
      0, 0, 0, -hw, hh, -len,
      0, 0, 0, hw, hh, -len,
      0, 0, 0, hw, -hh, -len,
      0, 0, 0, -hw, -hh, -len,
      -hw, hh, -len, hw, hh, -len,
      hw, hh, -len, hw, -hh, -len,
      hw, -hh, -len, -hw, -hh, -len,
      -hw, -hh, -len, -hw, hh, -len,
    ]);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
    return new THREE.LineSegments(
      geo,
      new THREE.LineBasicMaterial({ color: 0x7cf0e0, transparent: true, opacity: 0.9 }),
    );
  }

  private bindTouch(): void {
    const el = this.canvas;

    el.addEventListener('pointerdown', (e) => {
      el.setPointerCapture(e.pointerId);
      this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (this.pointers.size === 2) {
        const pts = [...this.pointers.values()];
        this.lastPinchDist = dist(pts[0]!, pts[1]!);
      }
    });

    el.addEventListener('pointermove', (e) => {
      if (this.mode !== 'orbit') return;
      const prev = this.pointers.get(e.pointerId);
      if (!prev) return;
      const curr = { x: e.clientX, y: e.clientY };

      if (this.pointers.size === 1) {
        const dx = curr.x - prev.x;
        const dy = curr.y - prev.y;
        this.orbitTheta -= dx * 0.005;
        this.orbitPhi = clamp(this.orbitPhi - dy * 0.005, 0.15, Math.PI - 0.15);
      } else if (this.pointers.size === 2) {
        this.pointers.set(e.pointerId, curr);
        const pts = [...this.pointers.values()];
        const d = dist(pts[0]!, pts[1]!);
        if (this.lastPinchDist > 0) {
          const scale = this.lastPinchDist / d;
          this.orbitRadius = clamp(this.orbitRadius * scale, 1.2, 20);
        }
        this.lastPinchDist = d;
        this.panOffset.x += (curr.x - prev.x) * 0.002 * this.orbitRadius;
        this.panOffset.z += (curr.y - prev.y) * 0.002 * this.orbitRadius;
      }

      this.pointers.set(e.pointerId, curr);
    });

    const end = (e: PointerEvent) => {
      this.pointers.delete(e.pointerId);
      if (this.pointers.size < 2) this.lastPinchDist = 0;
    };
    el.addEventListener('pointerup', end);
    el.addEventListener('pointercancel', end);
    el.addEventListener(
      'wheel',
      (e) => {
        if (this.mode !== 'orbit') return;
        e.preventDefault();
        this.orbitRadius = clamp(this.orbitRadius * (1 + e.deltaY * 0.001), 1.2, 20);
      },
      { passive: false },
    );
  }
}

function rotateVec(q: Quat, v: Vec3): Vec3 {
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

function dist(a: { x: number; y: number }, b: { x: number; y: number }): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}
