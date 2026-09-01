import { useMemo } from 'react';
import { useAppState } from '../store';
import type { Windowing } from '../windowStore';
import { histogram } from '../viewport/render';
import type { Histogram as HistogramData } from '../viewport/render';
import './rail.css';

const BINS = 256;
const VIEW_H = 110;

/**
 * Histogram of the current frame, recomputed only when the frame changes.
 * Shared with the windowing panel so the array is scanned once per frame.
 */
export function useFrameHistogram(): HistogramData | null {
  const { frame } = useAppState();
  const frameId = frame ? frame.meta.frameId : null;
  const data = frame ? frame.data : null;
  return useMemo(() => {
    if (!data) return null;
    return histogram(data, BINS);
  }, [frameId, data]);
}

/** Value -> horizontal position in the 0..BINS histogram space. */
function toBinSpace(value: number, min: number, max: number): number {
  if (max <= min) return 0;
  const x = ((value - min) / (max - min)) * BINS;
  return Math.min(BINS, Math.max(0, x));
}

function formatValue(value: number): string {
  const abs = Math.abs(value);
  if (abs !== 0 && (abs < 0.01 || abs >= 1e6)) return value.toExponential(2);
  if (Number.isInteger(value)) return String(value);
  return value.toFixed(2);
}

export interface HistogramProps {
  hist: HistogramData | null;
  win: Windowing;
}

export default function Histogram({ hist, win }: HistogramProps) {
  const bars = useMemo(() => {
    if (!hist) return null;
    let peak = 0;
    for (let i = 0; i < hist.counts.length; i++) {
      if (hist.counts[i] > peak) peak = hist.counts[i];
    }
    if (peak === 0) return null;
    // Log scaling: HAADF frames are dominated by one background peak, and a
    // linear histogram hides everything else.
    const norm = Math.log1p(peak);
    return Array.from(hist.counts, (c) => (Math.log1p(c) / norm) * VIEW_H);
  }, [hist]);

  if (!hist || !bars) {
    return (
      <div className="hist">
        <div className="hist-empty">no frame</div>
      </div>
    );
  }

  const blackX = toBinSpace(win.black, hist.min, hist.max);
  const whiteX = toBinSpace(win.white, hist.min, hist.max);
  const lo = Math.min(blackX, whiteX);
  const hi = Math.max(blackX, whiteX);
  // 2px lines in a viewBox that is stretched horizontally to the panel width;
  // width is set in bin units so it stays visually thin at typical rail widths.
  const lineW = BINS / 180;
  // Markers stay whole inside the viewBox: an endpoint outside the frame's own
  // range would otherwise draw a half-width sliver at the edge.
  const markerX = (x: number) => Math.min(BINS - lineW, Math.max(0, x - lineW / 2));

  return (
    <div className="hist">
      <svg
        className="hist-svg"
        viewBox={`0 0 ${BINS} ${VIEW_H}`}
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        <g fill="var(--text-4)" opacity="0.55">
          {bars.map((h, i) =>
            h > 0 ? <rect key={i} x={i} y={VIEW_H - h} width={1} height={h} /> : null,
          )}
        </g>
        {/* Clipped regions are dimmed so a wrong auto-contrast is visibly wrong. */}
        <rect x={0} y={0} width={lo} height={VIEW_H} fill="var(--well)" opacity="0.6" />
        <rect x={hi} y={0} width={BINS - hi} height={VIEW_H} fill="var(--well)" opacity="0.6" />
        <rect x={markerX(blackX)} y={0} width={lineW} height={VIEW_H} fill="var(--accent)" />
        <rect x={markerX(whiteX)} y={0} width={lineW} height={VIEW_H} fill="var(--accent)" />
      </svg>
      <span className="hist-label is-min mono">{formatValue(hist.min)}</span>
      <span className="hist-label is-max mono">{formatValue(hist.max)}</span>
    </div>
  );
}
