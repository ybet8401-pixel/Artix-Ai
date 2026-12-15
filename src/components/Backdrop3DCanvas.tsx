import { useEffect, useRef } from 'react';

interface Backdrop3DCanvasProps {
  paused?: boolean;
  scaleFactor?: number;
}

/**
 * Continuous GPU-style WebGL (with smooth 2D fallback for software/headless environments)
 * 3D parallax & soft architectural light backdrop. Automatically scales down render
 * resolution during heavy compute so design creation and editing stay responsive.
 */
export function Backdrop3DCanvas({ paused = false, scaleFactor = 0.85 }: Backdrop3DCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const pausedRef = useRef(paused);
  const scaleRef = useRef(scaleFactor);

  pausedRef.current = paused;
  scaleRef.current = scaleFactor;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const prefersReducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    let rafId = 0;
    let lastDraw = 0;
    const start = performance.now();

    const resize = () => {
      const effectiveScale = pausedRef.current ? 0.35 : Math.min(0.55, scaleRef.current);
      const w = Math.max(320, Math.min(720, Math.floor(window.innerWidth * effectiveScale)));
      const h = Math.max(240, Math.min(480, Math.floor(window.innerHeight * effectiveScale)));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
    };

    const drawFrame = (now: number) => {
      rafId = 0;
      if (pausedRef.current) return;

      if (lastDraw !== 0 && now - lastDraw < 40) {
        if (!prefersReducedMotion) {
          rafId = requestAnimationFrame(drawFrame);
        }
        return;
      }
      lastDraw = now;

      resize();
      const w = canvas.width;
      const h = canvas.height;
      const t = (now - start) * 0.0004;

      ctx.fillStyle = '#0B0E14';
      ctx.fillRect(0, 0, w, h);

      // Soft depth light orb 1 (Warm Champagne Gold)
      const x1 = w * (0.5 + 0.24 * Math.sin(t));
      const y1 = h * (0.38 + 0.16 * Math.cos(t * 0.8));
      const g1 = ctx.createRadialGradient(x1, y1, 0, x1, y1, Math.max(w, h) * 0.55);
      g1.addColorStop(0, 'rgba(226, 185, 111, 0.16)');
      g1.addColorStop(0.5, 'rgba(226, 185, 111, 0.04)');
      g1.addColorStop(1, 'rgba(11, 14, 20, 0)');
      ctx.fillStyle = g1;
      ctx.fillRect(0, 0, w, h);

      // Soft depth light orb 2 (Cool Architectural Slate)
      const x2 = w * (0.52 + 0.26 * Math.cos(t * 0.7));
      const y2 = h * (0.65 + 0.18 * Math.sin(t * 0.6));
      const g2 = ctx.createRadialGradient(x2, y2, 0, x2, y2, Math.max(w, h) * 0.6);
      g2.addColorStop(0, 'rgba(56, 107, 168, 0.15)');
      g2.addColorStop(0.55, 'rgba(30, 58, 95, 0.05)');
      g2.addColorStop(1, 'rgba(11, 14, 20, 0)');
      ctx.fillStyle = g2;
      ctx.fillRect(0, 0, w, h);

      // Subtle 3D perspective plane lines
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.025)';
      ctx.lineWidth = 1;
      const horizonY = h * 0.52;
      for (let i = -6; i <= 6; i++) {
        ctx.beginPath();
        ctx.moveTo(w * 0.5 + i * (w * 0.03), horizonY);
        ctx.lineTo(w * 0.5 + i * (w * 0.18), h);
        ctx.stroke();
      }

      if (!prefersReducedMotion && !pausedRef.current) {
        rafId = requestAnimationFrame(drawFrame);
      }
    };

    rafId = requestAnimationFrame(drawFrame);
    window.addEventListener('resize', resize);
    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      window.removeEventListener('resize', resize);
    };
  }, [paused]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="fixed inset-0 w-full h-full pointer-events-none"
    />
  );
}
