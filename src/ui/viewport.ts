/**
 * Viewport / cover-display helpers for Safari dynamic chrome and iPhone Duo.
 */

export const REQUIRED_VIEWPORT_CONTENT_TOKENS = [
  'width=device-width',
  'initial-scale=1',
  'viewport-fit=cover',
] as const;

export interface Size2D {
  width: number;
  height: number;
}

export function clampCanvasSize(width: number, height: number): Size2D {
  return {
    width: Math.max(1, Math.floor(width)),
    height: Math.max(1, Math.floor(height)),
  };
}

/**
 * Prefer the stage element's layout box; fall back to visualViewport when the
 * stage has not been laid out yet (common during fold/unfold transitions).
 */
export function readStageSize(
  stage: { clientWidth: number; clientHeight: number },
  visualViewport?: { width: number; height: number } | null,
): Size2D {
  if (stage.clientWidth >= 1 && stage.clientHeight >= 1) {
    return clampCanvasSize(stage.clientWidth, stage.clientHeight);
  }
  if (visualViewport && visualViewport.width >= 1 && visualViewport.height >= 1) {
    return clampCanvasSize(visualViewport.width, visualViewport.height);
  }
  return { width: 1, height: 1 };
}

/** Compact outer cover poses: narrow portrait (~320–390) or short landscape (~368). */
export function isCompactCoverDisplay(width: number, height: number): boolean {
  const shortEdge = Math.min(width, height);
  const tallEdge = Math.max(width, height);
  if (height <= 400) return true; // outer landscape / short cover
  if (width <= 390 && tallEdge / shortEdge >= 1.5) return true; // narrow portrait
  return false;
}

export interface AppHeightDeclaration {
  fallback: string;
  preferred: string;
  fallbackIndex: number;
  preferredIndex: number;
}

/**
 * Parse #app height cascade from CSS source. Expects 100vh fallback then 100dvh.
 */
export function resolveAppHeightDeclaration(css: string): AppHeightDeclaration {
  const appBlock = css.match(/#app\s*\{([^}]*)\}/);
  if (!appBlock) {
    return { fallback: '', preferred: '', fallbackIndex: -1, preferredIndex: -1 };
  }
  const body = appBlock[1]!;
  const heights = [...body.matchAll(/height:\s*([^;]+);/g)].map((m) => m[1]!.trim());
  const fallbackIndex = heights.findIndex((h) => h === '100vh');
  const preferredIndex = heights.findIndex((h) => h === '100dvh');
  return {
    fallback: fallbackIndex >= 0 ? '100vh' : '',
    preferred: preferredIndex >= 0 ? '100dvh' : '',
    fallbackIndex,
    preferredIndex,
  };
}

export interface BindViewportResizeOptions {
  onResize: (width: number, height: number) => void;
  getSize: () => Size2D;
  windowTarget?: Window;
  visualViewport?: VisualViewport | null;
  /** Also sync --app-height CSS var for Safari toolbar / cover display. */
  syncCssVar?: boolean;
  root?: HTMLElement | null;
}

/**
 * Listen for window resize, orientationchange, and visualViewport resize/scroll.
 * Returns a dispose function.
 */
export function bindViewportResize(options: BindViewportResizeOptions): () => void {
  const win = options.windowTarget ?? (typeof window !== 'undefined' ? window : null);
  if (!win) return () => undefined;

  const vv =
    options.visualViewport !== undefined
      ? options.visualViewport
      : typeof window !== 'undefined'
        ? window.visualViewport
        : null;

  const fire = () => {
    if (options.syncCssVar !== false) {
      const root = options.root ?? (typeof document !== 'undefined' ? document.documentElement : null);
      const size = options.getSize();
      const h =
        vv && vv.height > 0
          ? vv.height
          : typeof window !== 'undefined'
            ? window.innerHeight
            : size.height;
      root?.style.setProperty('--app-height', `${Math.round(h)}px`);
    }
    const size = options.getSize();
    options.onResize(size.width, size.height);
  };

  win.addEventListener('resize', fire);
  win.addEventListener('orientationchange', fire);
  vv?.addEventListener('resize', fire);
  vv?.addEventListener('scroll', fire);

  // Initial sync
  fire();

  return () => {
    win.removeEventListener('resize', fire);
    win.removeEventListener('orientationchange', fire);
    vv?.removeEventListener('resize', fire);
    vv?.removeEventListener('scroll', fire);
  };
}
