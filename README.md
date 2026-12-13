# Pocket SLAM

Mobile-first real-time visual-inertial **3D room mapping** in the browser. Uses only the rear camera, accelerometer, and gyroscope — **100% on-device**, zero backend, zero external APIs.

**Live (GitHub Pages):** https://aditano.github.io/pocket-slam/

## Features

- **Start Scanning** — single-tap permission flow for camera + iOS motion/orientation
- **Demo Room Walk** — synthetic room + simulated walk feeding the same SLAM pipeline (great for desktop)
- **IMU fusion** — gyro + accel + DeviceOrientation (YXZ + rear-camera extrinsic) → smooth quaternion pose, ZUPT-damped translation
- **Visual tracking** — grid-bucketed Harris corners + bidirectional SAD optical flow on a 160×120 downscale
- **Derotated VO** — IMU `R_rel` removes rotational optical flow before translation assist; pure rotation does not fake a baseline
- **2-point RANSAC** — known-rotation translation direction + epipolar inliers before triangulation
- **Triangulation** — spatial keyframes (≥~12 cm baseline), midpoint rays, ≥2° parallax, cheirality, 0.25–14 m depth, ≤2.5 px reprojection
- **Voxel map** — ~4 cm spatial hash, RGB averaging, floater prune (`hits < 2`), up to 50k points
- **HUD** — 3D point cloud + frustum + trajectory, live mini-map, camera PiP with feature overlays, PLY export

## Stack

- Vite + TypeScript + Three.js
- Vitest unit tests
- GitHub Actions → GitHub Pages (`base: '/pocket-slam/'`)

## Develop

```bash
npm install
npm run dev
```

```bash
npm test
npm run build
npm run test:e2e   # Playwright: Duo/cover viewports + mocked live camera/IMU
```

Open the dev URL on a phone (same LAN) for live scanning, or use **Demo Room Walk** on desktop.

On foldables (e.g. iPhone Duo), camera uprightness is auto-corrected from `screen.orientation` + video dimensions; use the HUD **Rot** control if Safari still reports a quirky angle.

## Project layout

```
src/slam/     IMU, vision, triangulator, voxel map, engine, demo
src/ui/       3D scene, mini-map, camera PiP, HUD, start screen, sensors
src/__tests__ Vitest coverage for fusion, tracking, triangulation, voxels/PLY
```

## Controls

| Action | Behavior |
|--------|----------|
| Pause / Resume | Freeze mapping |
| Follow / Orbit | Follow-cam vs free orbit (1-finger orbit, pinch zoom/pan) |
| Reset | Clear map & trajectory |
| Export PLY | Download ASCII point cloud |
| Mini-map tap | Compact ↔ expanded |
| Camera PiP tap | Dim / restore preview |

## License

MIT
