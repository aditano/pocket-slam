/**
 * Camera preview + SLAM frame orientation for phones and foldables.
 *
 * Root cause on iPhone Duo inner display: getUserMedia typically delivers a
 * landscape sensor buffer (videoWidth > videoHeight) while the unfolded UI is
 * portrait or near-square. Without an explicit rotate, the <video> PiP and the
 * drawImage→vision path both stay sideways relative to how the user holds the
 * device (and relative to screen-compensated IMU axes).
 */

export type RotationQuarter = 0 | 1 | 2 | 3;

export interface AutoRotationInput {
  videoWidth: number;
  videoHeight: number;
  /** screen.orientation.angle or window.orientation (degrees). */
  screenAngleDeg: number;
  viewportWidth?: number;
  viewportHeight?: number;
}

/** Normalize any angle to {0,90,180,270}. */
export function normalizeScreenAngleDeg(angleDeg: number): 0 | 90 | 180 | 270 {
  const n = ((Math.round(angleDeg / 90) * 90) % 360 + 360) % 360;
  if (n === 90 || n === 180 || n === 270) return n;
  return 0;
}

/**
 * Auto upright correction: rotate the landscape sensor buffer so image +Y
 * matches screen-up when the UI is portrait (angle 0 / 180).
 *
 * Quarters are clockwise degrees/90 applied to the *buffer* to make it upright
 * on screen (same transform for CSS preview and canvas capture).
 */
export function computeAutoRotationQuarters(input: AutoRotationInput): RotationQuarter {
  const { videoWidth, videoHeight } = input;
  if (!(videoWidth > 0 && videoHeight > 0)) return 0;

  const angle = normalizeScreenAngleDeg(input.screenAngleDeg);
  const videoLandscape = videoWidth >= videoHeight;

  // Portrait UI (0) with landscape buffer → +90° CW.
  // Upside-down portrait (180) → +270° CW.
  // Landscape UI (90/270) with landscape buffer → 0 (or 180 if inverted).
  if (videoLandscape) {
    switch (angle) {
      case 0:
        return 1;
      case 90:
        return 0;
      case 180:
        return 3;
      case 270:
        return 2;
      default: {
        const _exhaustive: never = angle;
        return _exhaustive;
      }
    }
  }

  // Portrait sensor buffer (uncommon for rear cameras) — inverse mapping.
  switch (angle) {
    case 0:
      return 0;
    case 90:
      return 3;
    case 180:
      return 2;
    case 270:
      return 1;
    default: {
      const _exhaustive: never = angle;
      return _exhaustive;
    }
  }
}

/**
 * Combine auto quarters with an optional manual override.
 * `manualSteps === null` means "use auto"; otherwise absolute 0–3 CW quarters.
 */
export function applyManualRotationSteps(
  autoQuarters: RotationQuarter,
  manualSteps: number | null,
): RotationQuarter {
  if (manualSteps == null) return autoQuarters;
  return (((Math.trunc(manualSteps) % 4) + 4) % 4) as RotationQuarter;
}

export function rotationQuartersToDegrees(q: RotationQuarter): number {
  return q * 90;
}

/**
 * CSS transform for the <video> element inside a landscape PiP box.
 * 90°/270° also scale so the rotated buffer still cover-fills the box.
 */
export function rotationCssTransform(q: RotationQuarter, boxAspect = 4 / 3): string {
  if (q === 0) return 'none';
  const deg = rotationQuartersToDegrees(q);
  if (q === 1 || q === 3) {
    // After a quarter-turn, axes swap — scale by box aspect so cover still fills.
    const scale = Math.max(boxAspect, 1 / boxAspect);
    return `rotate(${deg}deg) scale(${scale})`;
  }
  return `rotate(${deg}deg)`;
}

/** Uniform cover of a rotated sensor buffer into the tracker / overlay bitmap. */
export interface OrientedFrameDraw {
  /** One scale for both axes (cover). Portrait must not use a second scale. */
  scale: number;
  quarters: RotationQuarter;
  srcW: number;
  srcH: number;
  destW: number;
  destH: number;
}

/**
 * Uniform cover scale after `quarters` clockwise turns.
 * Odd quarters swap the sensor axes, so the scale is `max(dest / rotatedSize)`.
 */
export function uniformCoverScale(
  srcW: number,
  srcH: number,
  destW: number,
  destH: number,
  quarters: RotationQuarter,
): number {
  const odd = quarters === 1 || quarters === 3;
  const rotW = odd ? srcH : srcW;
  const rotH = odd ? srcW : srcH;
  if (!(rotW > 0 && rotH > 0 && destW > 0 && destH > 0)) return 1;
  return Math.max(destW / rotW, destH / rotH);
}

/**
 * Draw a video frame into a destination canvas with the same upright rotation
 * as the preview, so feature extraction / SLAM sees IMU-aligned pixels.
 *
 * One uniform cover scale (centered crop). Independent X/Y scales stretch a
 * portrait phone's landscape sensor into the 4:3 tracker and disagree with K.
 * Destination size stays `destWidth × destHeight` (vision resolution).
 */
export function drawVideoFrameOriented(
  ctx: CanvasRenderingContext2D,
  video: CanvasImageSource & { videoWidth?: number; videoHeight?: number },
  destWidth: number,
  destHeight: number,
  quarters: RotationQuarter,
): OrientedFrameDraw {
  const srcW =
    'videoWidth' in video && typeof video.videoWidth === 'number' && video.videoWidth > 0
      ? video.videoWidth
      : destWidth;
  const srcH =
    'videoHeight' in video && typeof video.videoHeight === 'number' && video.videoHeight > 0
      ? video.videoHeight
      : destHeight;
  const scale = uniformCoverScale(srcW, srcH, destWidth, destHeight, quarters);

  ctx.save();
  switch (quarters) {
    case 0:
      ctx.setTransform(
        scale,
        0,
        0,
        scale,
        (destWidth - scale * srcW) / 2,
        (destHeight - scale * srcH) / 2,
      );
      break;
    case 1:
      // 90° CW about the dest center, one scale. b = s, c = -s.
      ctx.setTransform(
        0,
        scale,
        -scale,
        0,
        destWidth / 2 + (scale * srcH) / 2,
        destHeight / 2 - (scale * srcW) / 2,
      );
      break;
    case 2:
      ctx.setTransform(
        -scale,
        0,
        0,
        -scale,
        destWidth / 2 + (scale * srcW) / 2,
        destHeight / 2 + (scale * srcH) / 2,
      );
      break;
    case 3:
      // 270° CW. b = -s, c = s.
      ctx.setTransform(
        0,
        -scale,
        scale,
        0,
        destWidth / 2 - (scale * srcH) / 2,
        destHeight / 2 + (scale * srcW) / 2,
      );
      break;
    default: {
      const _exhaustive: never = quarters;
      void _exhaustive;
      ctx.setTransform(scale, 0, 0, scale, 0, 0);
    }
  }
  ctx.drawImage(video, 0, 0, srcW, srcH, 0, 0, srcW, srcH);
  ctx.restore();

  return { scale, quarters, srcW, srcH, destW: destWidth, destH: destHeight };
}

/**
 * Resolve effective rotation from live video + screen + optional manual override.
 */
export function resolveCameraRotationQuarters(opts: {
  videoWidth: number;
  videoHeight: number;
  screenAngleDeg: number;
  viewportWidth?: number;
  viewportHeight?: number;
  /** null = auto; 0–3 = extra CW quarters on top of auto. */
  manualSteps: number | null;
}): RotationQuarter {
  const auto = computeAutoRotationQuarters(opts);
  return applyManualRotationSteps(auto, opts.manualSteps);
}
