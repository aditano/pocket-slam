import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it, vi, afterEach } from 'vitest';
import {
  REQUIRED_VIEWPORT_CONTENT_TOKENS,
  bindViewportResize,
  clampCanvasSize,
  isCompactCoverDisplay,
  readStageSize,
  resolveAppHeightDeclaration,
} from '../ui/viewport';

const root = resolve(import.meta.dirname, '../..');

describe('viewport meta & CSS sizing', () => {
  it('index.html includes viewport-fit=cover and device-width initial-scale', () => {
    const html = readFileSync(resolve(root, 'index.html'), 'utf8');
    const match = html.match(/<meta\s+name="viewport"\s+content="([^"]+)"/i);
    expect(match).toBeTruthy();
    const content = match![1]!;
    for (const token of REQUIRED_VIEWPORT_CONTENT_TOKENS) {
      expect(content).toContain(token);
    }
  });

  it('CSS uses 100vh fallback then 100dvh so dynamic viewport wins', () => {
    const css = readFileSync(resolve(root, 'src/style.css'), 'utf8');
    const decl = resolveAppHeightDeclaration(css);
    expect(decl.fallback).toBe('100vh');
    expect(decl.preferred).toBe('100dvh');
    // Preferred must appear after fallback in the cascade for #app
    expect(decl.preferredIndex).toBeGreaterThan(decl.fallbackIndex);
  });

  it('CSS applies safe-area insets to overlaid HUD / PiP / minimap', () => {
    const css = readFileSync(resolve(root, 'src/style.css'), 'utf8');
    expect(css).toMatch(/--safe-top:\s*env\(safe-area-inset-top/);
    expect(css).toMatch(/--safe-right:\s*env\(safe-area-inset-right/);
    expect(css).toMatch(/--safe-bottom:\s*env\(safe-area-inset-bottom/);
    expect(css).toMatch(/--safe-left:\s*env\(safe-area-inset-left/);
    expect(css).toMatch(/\.hud[\s\S]*var\(--safe-bottom\)/);
    expect(css).toMatch(/\.camera-pip[\s\S]*var\(--safe-top\)/);
    expect(css).toMatch(/\.minimap[\s\S]*var\(--safe-top\)/);
  });

  it('CSS includes compact cover-display layout rules', () => {
    const css = readFileSync(resolve(root, 'src/style.css'), 'utf8');
    // Outer landscape ~368px tall and narrow portrait widths
    expect(css).toMatch(/max-height:\s*400px|max-height:\s*420px/);
    expect(css).toMatch(/cover-compact|max-width:\s*390px/);
  });
});

describe('canvas / stage resize helpers', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('clamps canvas size to at least 1×1', () => {
    expect(clampCanvasSize(0, 0)).toEqual({ width: 1, height: 1 });
    expect(clampCanvasSize(800, 368)).toEqual({ width: 800, height: 368 });
  });

  it('reads stage size preferring element box, falling back to visualViewport', () => {
    expect(readStageSize({ clientWidth: 375, clientHeight: 812 })).toEqual({
      width: 375,
      height: 812,
    });
    expect(
      readStageSize(
        { clientWidth: 0, clientHeight: 0 },
        { width: 800, height: 368 },
      ),
    ).toEqual({ width: 800, height: 368 });
  });

  it('detects iPhone Duo cover-display compact poses', () => {
    expect(isCompactCoverDisplay(368, 800)).toBe(true); // outer portrait-ish
    expect(isCompactCoverDisplay(375, 812)).toBe(true);
    expect(isCompactCoverDisplay(800, 368)).toBe(true); // outer landscape
    expect(isCompactCoverDisplay(1024, 768)).toBe(false);
  });

  it('bindViewportResize listens to resize, orientationchange, and visualViewport', () => {
    const listeners = new Map<string, Set<(...args: unknown[]) => void>>();
    const add = (type: string, fn: (...args: unknown[]) => void) => {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type)!.add(fn);
    };
    const remove = (type: string, fn: (...args: unknown[]) => void) => {
      listeners.get(type)?.delete(fn);
    };

    const vvListeners = new Map<string, Set<(...args: unknown[]) => void>>();
    const visualViewport = {
      width: 375,
      height: 700,
      addEventListener: (type: string, fn: (...args: unknown[]) => void) => {
        if (!vvListeners.has(type)) vvListeners.set(type, new Set());
        vvListeners.get(type)!.add(fn);
      },
      removeEventListener: (type: string, fn: (...args: unknown[]) => void) => {
        vvListeners.get(type)?.delete(fn);
      },
    };

    const onResize = vi.fn();
    const dispose = bindViewportResize({
      onResize,
      getSize: () => ({ width: 375, height: 700 }),
      windowTarget: {
        addEventListener: add,
        removeEventListener: remove,
      } as unknown as Window,
      visualViewport: visualViewport as unknown as VisualViewport,
    });

    expect(listeners.has('resize')).toBe(true);
    expect(listeners.has('orientationchange')).toBe(true);
    expect(vvListeners.has('resize')).toBe(true);
    expect(vvListeners.has('scroll')).toBe(true);

    // Fire a window resize
    for (const fn of listeners.get('resize')!) fn();
    expect(onResize).toHaveBeenCalledWith(375, 700);

    dispose();
    expect(listeners.get('resize')!.size).toBe(0);
    expect(vvListeners.get('resize')!.size).toBe(0);
  });
});
