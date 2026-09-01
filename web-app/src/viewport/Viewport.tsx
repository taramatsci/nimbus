import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { CSSProperties, PointerEvent as ReactPointerEvent } from 'react';
import { useAppState } from '../store';
import type { AppState, Frame } from '../store';
import { acquireGateTooltip, requestLive, useLivePending } from '../drive';
import { frameKey, maybeAutoWindow, useWindowing, windowStore } from '../windowStore';
import type { Windowing } from '../windowStore';
import {
  MAX_POINTS,
  addPoint,
  clearSegment,
  probeSidecar,
  runSegment,
  toggleSegment,
  undoPoint,
  useSegment,
  type Mask,
  type PromptPoint,
} from '../segment';
import {
  beginRoi,
  canMapNow,
  canPointNow,
  clickPoints,
  edsState,
  endRoi,
  requestPointEds,
  roiMarkersOf,
  updateRoi,
  useEds,
  type BlobPoint,
  type EdsRoi,
  type PendingPoint,
  type RoiMarker,
} from '../eds';
import { renderFrame } from './render';
import { scaleBar } from './scalebar';
import { formatAge, useFrameAge } from './staleness';
import SpectrumSurface from './SpectrumSurface';
import './Viewport.css';

const ZOOM_MIN = 0.25;
const ZOOM_MAX = 16;
const PIXELATED_ABOVE = 4;
const MINUS = '−';

/**
 * Overlay colours.
 *
 * These are the design tokens resolved to sRGB: canvas colour parsing is not
 * the place to discover that a browser lacks `oklch()`, and an unparseable
 * fillStyle fails *silently* — it keeps the previous colour, which would paint
 * a mask outline in whatever was drawn before it. Keep them in step with
 * `tokens.css` by hand.
 *
 * `SAM2_HUE` is the fourth provenance hue, oklch(0.72 0.12 200). It is
 * PROVISIONAL: the design system has no token for segmentation yet, so it lives
 * here and in `roi.css` and nowhere else until one is minted.
 */
const SAM2_HUE = '#14bbc2'; // oklch(0.72 0.12 200)
const POSITIVE_POINT = '#9792ec'; // --accent
const NEGATIVE_POINT = '#f47b74'; // --stale
const PLATE_INK = '#f4f2fb';
// Alias, not a copy: canvas cannot parse oklch(), so the accent token lives
// here once as sRGB — if the token moves, both uses move together.
const EDS_ACCENT = POSITIVE_POINT;
const MARKER = '#efcc36'; // --marker
const MARKER_INK = '#fbdd67'; // --marker-text
const CHIP_PLATE = 'rgba(10, 14, 18, 0.84)'; // --scrim-strong

type Surface = 'haadf' | 'eds';

const SURFACES: { id: Surface; label: string }[] = [
  { id: 'haadf', label: 'A · HAADF' },
  { id: 'eds', label: 'B · EDS live' },
];

function surfaceTabId(surface: Surface): string {
  return `viewport-tab-${surface}`;
}

function surfacePanelId(surface: Surface): string {
  return `viewport-panel-${surface}`;
}

interface View {
  zoom: number;
  panX: number;
  panY: number;
}

const FIT: View = { zoom: 1, panX: 0, panY: 0 };

function fixed(value: number, digits: number): string {
  return value.toFixed(digits).replace('-', MINUS);
}

function signed(value: number, digits: number): string {
  const text = Math.abs(value).toFixed(digits);
  return `${value < 0 ? MINUS : '+'}${text}`;
}

function wallClock(ts: number): string {
  if (!Number.isFinite(ts)) return '--:--:--';
  const d = new Date(ts * 1000);
  const pad = (n: number) => n.toString().padStart(2, '0');
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

/** "live polling · dwell 4 µs" — what produced this frame, in the operator's words. */
function acquisitionContext(frame: Frame): string {
  const { title, source, dwellUs } = frame.meta;
  let base = title;
  if (!base) base = source === 'live_view' ? 'live polling' : `${source} frames`;
  if (dwellUs != null) {
    const dwell = dwellUs >= 10 ? dwellUs.toFixed(0) : dwellUs.toFixed(1).replace(/\.0$/, '');
    return `${base} · dwell ${dwell} µs`;
  }
  return base;
}

/**
 * Paint the segmentation layer.
 *
 * This canvas is a *sibling* of the image canvas inside the panned element, at
 * the detector's own resolution, so masks and prompts are drawn in source pixel
 * coordinates and follow the image through every zoom and pan for free. The
 * image canvas is never touched: overlay work must never cost a re-render of
 * the frame itself.
 *
 * `unit` is one CSS pixel expressed in source pixels. Every stroke width and
 * font size is multiplied by it, so the outlines stay 1.5 screen pixels thick
 * whether the operator is at 0.25× or 16×.
 */
function drawOverlay(
  canvas: HTMLCanvasElement,
  srcW: number,
  srcH: number,
  masks: Mask[],
  points: PromptPoint[],
  unit: number,
  masksCurrent: boolean,
): void {
  if (canvas.width !== srcW) canvas.width = srcW;
  if (canvas.height !== srcH) canvas.height = srcH;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, srcW, srcH);

  // Masks describe the frame they were computed from. Once a newer frame has
  // arrived they are a reading of something that is no longer on screen, so
  // they fade rather than pretending to still fit.
  ctx.globalAlpha = masksCurrent ? 1 : 0.4;

  for (const mask of masks) {
    ctx.beginPath();
    ctx.moveTo(mask.polygon[0][0], mask.polygon[0][1]);
    for (let i = 1; i < mask.polygon.length; i += 1) {
      ctx.lineTo(mask.polygon[i][0], mask.polygon[i][1]);
    }
    ctx.closePath();
    // A whisper of fill so overlapping masks read as regions, not wireframes.
    ctx.fillStyle = `${SAM2_HUE}1f`;
    ctx.fill();
    ctx.strokeStyle = SAM2_HUE;
    ctx.lineWidth = 1.5 * unit;
    ctx.lineJoin = 'round';
    ctx.stroke();
  }

  // Score chips last, so no outline crosses one.
  const fontPx = 10 * unit;
  ctx.font = `600 ${fontPx}px ui-monospace, monospace`;
  ctx.textBaseline = 'middle';
  for (const mask of masks) {
    const label = mask.score.toFixed(2);
    const padX = 4 * unit;
    const w = ctx.measureText(label).width + padX * 2;
    const h = fontPx + 5 * unit;
    const x = Math.min(Math.max(mask.centroid[0] - w / 2, 0), Math.max(0, srcW - w));
    const y = Math.min(Math.max(mask.centroid[1] - h / 2, 0), Math.max(0, srcH - h));
    const r = 3 * unit;

    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
    ctx.fillStyle = 'rgba(18, 16, 26, 0.72)';
    ctx.fill();
    ctx.strokeStyle = `${SAM2_HUE}66`;
    ctx.lineWidth = 1 * unit;
    ctx.stroke();

    ctx.fillStyle = PLATE_INK;
    ctx.fillText(label, x + padX, y + h / 2);
  }

  // Prompts are the operator's own clicks on the frame in front of them: always
  // at full strength, whatever the masks are doing.
  ctx.globalAlpha = 1;
  for (const point of points) {
    ctx.beginPath();
    ctx.arc(point.x, point.y, 3.5 * unit, 0, Math.PI * 2);
    ctx.fillStyle = point.label === 1 ? POSITIVE_POINT : NEGATIVE_POINT;
    ctx.fill();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.85)';
    ctx.lineWidth = 1.25 * unit;
    ctx.stroke();
  }
}

function roundedPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

function drawBlobs(
  ctx: CanvasRenderingContext2D,
  blobs: BlobPoint[],
  unit: number,
): void {
  for (const blob of blobs) {
    const r = Math.max(blob.r, 4 * unit);
    const cx = blob.x + 0.5;
    const cy = blob.y + 0.5;

    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    if (blob.done) {
      ctx.fillStyle = `${SAM2_HUE}55`;
      ctx.fill();
      ctx.strokeStyle = SAM2_HUE;
      ctx.lineWidth = 1.5 * unit;
    } else if (blob.selected) {
      ctx.strokeStyle = EDS_ACCENT;
      ctx.lineWidth = 1.5 * unit;
    } else {
      ctx.setLineDash([3 * unit, 3 * unit]);
      ctx.strokeStyle = 'rgba(244, 242, 251, 0.45)';
      ctx.lineWidth = 1 * unit;
    }
    ctx.stroke();

    if (blob.manual && !blob.done) {
      ctx.beginPath();
      ctx.arc(cx, cy, 1.25 * unit, 0, Math.PI * 2);
      ctx.fillStyle = blob.selected ? EDS_ACCENT : 'rgba(244, 242, 251, 0.45)';
      ctx.fill();
    }
    ctx.restore();
  }
}

const ROI_MAPPED = SAM2_HUE;
const ROI_CONFIRMED = `${SAM2_HUE}aa`;
const ROI_SKIPPED = 'rgba(244, 242, 251, 0.4)';

function roiInk(status: RoiMarker['status']): string {
  if (status === 'mapped') return ROI_MAPPED;
  if (status === 'confirmed') return ROI_CONFIRMED;
  if (status === 'skipped') return ROI_SKIPPED;
  return EDS_ACCENT;
}

function drawRoiMarkers(
  ctx: CanvasRenderingContext2D,
  markers: RoiMarker[],
  unit: number,
  activeIndex: number | null,
): void {
  const fontPx = 10 * unit;
  markers.forEach((marker, index) => {
    if (marker.x === null || marker.y === null) return;
    const cx = marker.x + 0.5;
    const cy = marker.y + 0.5;
    const active = marker.status === 'active' || index + 1 === activeIndex;
    const ink = roiInk(marker.status);
    const r = (active ? 11 : 8) * unit;

    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    if (marker.status === 'skipped') ctx.setLineDash([3 * unit, 3 * unit]);
    if (marker.status === 'confirmed') ctx.setLineDash([5 * unit, 2.5 * unit]);
    ctx.strokeStyle = ink;
    ctx.lineWidth = (active ? 2.25 : 1.25) * unit;
    ctx.stroke();

    if (active) {
      ctx.beginPath();
      ctx.arc(cx, cy, r + 4 * unit, 0, Math.PI * 2);
      ctx.strokeStyle = ink;
      ctx.globalAlpha = 0.45;
      ctx.lineWidth = 1 * unit;
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    ctx.font = `700 ${fontPx}px ui-monospace, monospace`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillStyle = ink;
    ctx.shadowColor = 'rgba(0, 0, 0, 0.85)';
    ctx.shadowBlur = 4 * unit;
    ctx.fillText(String(index + 1), cx + r + 3 * unit, cy);
    ctx.shadowBlur = 0;

    if (marker.status === 'mapped') {
      ctx.beginPath();
      ctx.arc(cx, cy, r * 0.45, 0, Math.PI * 2);
      ctx.fillStyle = ink;
      ctx.fill();
    }
    ctx.restore();
  });
}

function drawMapArea(
  ctx: CanvasRenderingContext2D,
  roi: EdsRoi,
  label: string,
  srcW: number,
  srcH: number,
  unit: number,
): void {
  const x = Math.min(roi.x0, roi.x1);
  const y = Math.min(roi.y0, roi.y1);
  const w = Math.abs(roi.x1 - roi.x0);
  const h = Math.abs(roi.y1 - roi.y0);

  ctx.save();
  ctx.lineWidth = 1.5 * unit;
  ctx.strokeStyle = MARKER;
  ctx.strokeRect(x, y, w, h);

  const handle = 7 * unit;
  ctx.fillStyle = MARKER;
  const corners: [number, number][] = [
    [x, y],
    [x + w, y],
    [x, y + h],
    [x + w, y + h],
  ];
  for (const [hx, hy] of corners) {
    ctx.fillRect(hx - handle / 2, hy - handle / 2, handle, handle);
  }

  const fontPx = 12 * unit;
  ctx.font = `500 ${fontPx}px ui-monospace, monospace`;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  const padX = 9 * unit;
  const chipW = ctx.measureText(label).width + padX * 2;
  const chipH = 23 * unit;
  const chipX = Math.min(Math.max(x, 0), Math.max(0, srcW - chipW));
  // Above the rectangle unless that would leave the frame, then below it —
  // and clamped so a rect drawn against the bottom edge still shows its label.
  const chipY = y - chipH - 5 * unit >= 0 ? y - chipH - 5 * unit : Math.min(y + h + 5 * unit, Math.max(0, srcH - chipH));

  roundedPath(ctx, chipX, chipY, chipW, chipH, 4 * unit);
  ctx.fillStyle = CHIP_PLATE;
  ctx.fill();
  ctx.lineWidth = 1 * unit;
  ctx.strokeStyle = MARKER;
  ctx.stroke();
  ctx.fillStyle = MARKER_INK;
  ctx.fillText(label, chipX + padX, chipY + chipH / 2);
  ctx.restore();
}

function drawEdsOverlay(
  canvas: HTMLCanvasElement,
  srcW: number,
  srcH: number,
  roi: EdsRoi | null,
  areaLabel: string,
  point: PendingPoint | null,
  blobs: BlobPoint[],
  markers: RoiMarker[],
  activeIndex: number | null,
  unit: number,
): void {
  if (canvas.width !== srcW) canvas.width = srcW;
  if (canvas.height !== srcH) canvas.height = srcH;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, srcW, srcH);

  drawBlobs(ctx, blobs, unit);
  drawRoiMarkers(ctx, markers, unit, activeIndex);

  if (roi) drawMapArea(ctx, roi, areaLabel, srcW, srcH, unit);

  if (point) {
    const r = 6 * unit;
    ctx.lineWidth = 1.5 * unit;
    ctx.strokeStyle = EDS_ACCENT;
    ctx.beginPath();
    ctx.arc(point.x + 0.5, point.y + 0.5, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(point.x + 0.5 - r * 2, point.y + 0.5);
    ctx.lineTo(point.x + 0.5 - r * 0.55, point.y + 0.5);
    ctx.moveTo(point.x + 0.5 + r * 0.55, point.y + 0.5);
    ctx.lineTo(point.x + 0.5 + r * 2, point.y + 0.5);
    ctx.moveTo(point.x + 0.5, point.y + 0.5 - r * 2);
    ctx.lineTo(point.x + 0.5, point.y + 0.5 - r * 0.55);
    ctx.moveTo(point.x + 0.5, point.y + 0.5 + r * 0.55);
    ctx.lineTo(point.x + 0.5, point.y + 0.5 + r * 2);
    ctx.stroke();
  }
}

// e.g. "192 × 128 px · 240 × 160 nm"; just the px half when the frame has no
// calibrated pixel size.
function areaLabelFor(roi: EdsRoi, pixelSizeM: number | null): string {
  const w = Math.round(Math.abs(roi.x1 - roi.x0));
  const h = Math.round(Math.abs(roi.y1 - roi.y0));
  const px = `${w} × ${h} px`;
  if (pixelSizeM === null || !Number.isFinite(pixelSizeM) || pixelSizeM <= 0) return px;
  const nmW = Math.round(w * pixelSizeM * 1e9);
  const nmH = Math.round(h * pixelSizeM * 1e9);
  return `${px} · ${nmW} × ${nmH} nm`;
}

/**
 * LIVE / PAUSED — the only control in the header, and the one place the app says
 * out loud whether the beam is on the sample.
 *
 * Hidden entirely while `live` is null: before the companion's first burst we do
 * not know, and a chip that guessed would be making a claim about dose. Gated
 * with the *acquire* gate, because resuming is stale-exempt by contract — it is
 * how you escape a paused, ageing view, not another way to drive one.
 */
function LiveChip({ state }: { state: AppState }) {
  const pending = useLivePending();
  const live = state.live;
  if (live === null) return null;

  const gate = acquireGateTooltip(state);
  const blankCapable = state.capabilities.beam_blank === true;
  const disabled = gate !== undefined || pending;

  // Only claim the beam is blanked where the scope can actually blank it.
  // Elsewhere "PAUSED" is the whole of what we know.
  const label = live ? 'live' : blankCapable ? 'beam blanked' : 'not scanning';

  const action = live
    ? 'pauses scanning — takes the beam off the sample'
    : 'resumes scanning — beam on the sample, costs dose';
  const title = gate ?? (pending ? 'waiting for the companion…' : action);

  return (
    <button
      type="button"
      className={`pill ${live ? 'pill--green' : 'pill--amber'} vp-livechip`}
      data-state={live ? 'live' : 'paused'}
      data-pending={pending ? 'true' : 'false'}
      disabled={disabled}
      aria-pressed={live}
      aria-label={live ? 'Live scanning — click to pause' : 'Paused — click to resume scanning'}
      title={title}
      onClick={() => requestLive(!live)}
    >
      <span className={`pill__dot${live ? ' pill__dot--live' : ''}`} />
      {label}
    </button>
  );
}

function SegmentControls({ frame }: { frame: Frame }) {
  const seg = useSegment();

  // The segmentation tool only exists when its sidecar answered. There is
  // no disabled-and-explained state here: unlike a missing microscope
  // capability, a missing local helper is not something the operator can
  // act on from this screen, and it commands nothing.
  if (seg.available !== true) return null;

  return (
    <div className="vp-seg" role="group" aria-label="Segmentation">
      {seg.error && <span className="vp-seg-note">{seg.error}</span>}
      {seg.enabled && (
        <>
          <span className="vp-seg-count mono">
            {seg.points.length}/{MAX_POINTS} pts
          </span>
          <button
            type="button"
            className="vp-seg-btn"
            disabled={seg.points.length === 0 || seg.running}
            title="Remove the last prompt point"
            onClick={undoPoint}
          >
            Undo
          </button>
          <button
            type="button"
            className="vp-seg-btn"
            disabled={seg.running}
            title="Clear prompt points and masks"
            onClick={clearSegment}
          >
            Clear
          </button>
          <button
            type="button"
            className="vp-seg-btn vp-seg-run"
            disabled={seg.points.length === 0 || seg.running}
            data-running={seg.running ? 'true' : 'false'}
            title="Segment this frame from the prompt points"
            onClick={() => void runSegment(frame)}
          >
            {seg.running ? 'Segmenting…' : 'Run'}
          </button>
        </>
      )}
      <button
        type="button"
        className="vp-seg-btn"
        aria-pressed={seg.enabled}
        title={
          seg.enabled
            ? 'Leave segment mode — panning comes back'
            : 'Click points on the image to segment. Shift-click marks background. Panning is off while this is on.'
        }
        onClick={toggleSegment}
      >
        Segment
      </button>
    </div>
  );
}

interface TabStripProps {
  surface: Surface;
  onSurface: (surface: Surface) => void;
  state: AppState;
  frame: Frame | null;
  paused: boolean;
  ageSec: number | null;
  level: 'fresh' | 'aging' | 'stale' | null;
}

function TabStrip({ surface, onSurface, state, frame, paused, ageSec, level }: TabStripProps) {
  const list = useRef<HTMLDivElement | null>(null);

  function focusSurface(next: Surface): void {
    onSurface(next);
    list.current?.querySelector<HTMLElement>(`#${surfaceTabId(next)}`)?.focus();
  }

  function onKeyDown(ev: React.KeyboardEvent): void {
    if (ev.key === 'Home' || ev.key === 'End') {
      ev.preventDefault();
      focusSurface(ev.key === 'Home' ? SURFACES[0].id : SURFACES[SURFACES.length - 1].id);
      return;
    }
    const step = ev.key === 'ArrowRight' ? 1 : ev.key === 'ArrowLeft' ? -1 : 0;
    if (step === 0) return;
    ev.preventDefault();
    const at = SURFACES.findIndex((s) => s.id === surface);
    focusSurface(SURFACES[(at + step + SURFACES.length) % SURFACES.length].id);
  }

  return (
    <div className="vp-tabs">
      <div
        className="vp-tabs__group"
        role="tablist"
        aria-label="Viewport surface"
        ref={list}
        onKeyDown={onKeyDown}
      >
        {SURFACES.map((s) => (
          <button
            key={s.id}
            id={surfaceTabId(s.id)}
            type="button"
            role="tab"
            className="vp-tab"
            aria-selected={surface === s.id}
            aria-controls={surfacePanelId(s.id)}
            tabIndex={surface === s.id ? 0 : -1}
            onClick={() => onSurface(s.id)}
          >
            {s.label}
          </button>
        ))}
      </div>

      <span className="vp-spacer" />

      {frame && surface === 'haadf' && <SegmentControls frame={frame} />}

      <LiveChip state={state} />

      {/* While paused the chip states the fact instead of counting up at the
          operator: the age of a frame nobody is replacing is not news, and a
          creeping amber number would train them to ignore the one that is. */}
      {frame &&
        (paused ? (
          <span className="vp-agechip mono" data-level="paused">
            <span className="vp-dot" />
            paused
          </span>
        ) : (
          ageSec != null &&
          level != null && (
            <span className="vp-agechip mono" data-level={level}>
              <span className="vp-dot" />
              {formatAge(ageSec)}
            </span>
          )
        ))}

      <span
        className="vp-frameid mono"
        title={frame ? `acquired at ${wallClock(frame.meta.ts)} on the kernel's clock` : undefined}
      >
        {frame ? `frame #${frame.meta.frameId.toLocaleString('en-US')}` : 'no frames yet'}
      </span>
    </div>
  );
}

export default function Viewport() {
  const state = useAppState();
  const { frame, stage } = state;
  /**
   * A paused view is *expected* to age, so the staleness treatments stand down:
   * the operator asked for this frame to be the last one. Nothing about the
   * movement gate changes — `canMove` still refuses a stale frame, and that, not
   * a red banner, is what keeps a paused view from being driven against.
   */
  const paused = state.live === false;
  const blanked = state.live === false && state.capabilities.beam_blank === true;
  const windowing = useWindowing();
  const { ageSec, level } = useFrameAge();

  const seg = useSegment();
  const eds = useEds();

  const [surface, setSurface] = useState<Surface>('haadf');

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const edsRef = useRef<HTMLCanvasElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const squareRef = useRef<HTMLDivElement | null>(null);

  const [view, setView] = useState<View>(FIT);
  const [dragging, setDragging] = useState(false);
  const [boxWidth, setBoxWidth] = useState(0);
  const dragRef = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null);
  const viewRef = useRef(view);
  viewRef.current = view;
  // The pointer handlers are stable callbacks, so anything they need that
  // changes every render is read through a ref rather than a dependency.
  const segRef = useRef(seg);
  segRef.current = seg;
  const roiDragRef = useRef(false);
  const shapeRef = useRef<[number, number] | null>(null);
  shapeRef.current = frame ? frame.meta.shape : null;

  // Painted signature, so a windowing change that produced no actual change
  // (auto-window landing on the same values) does not repaint.
  const paintedRef = useRef<{ frame: Frame; win: Windowing } | null>(null);

  const showImage = surface === 'haadf';

  useEffect(() => {
    if (!frame || !showImage) {
      paintedRef.current = null;
      return;
    }
    maybeAutoWindow(frame.data, frameKey(frame.meta));
    const canvas = canvasRef.current;
    if (!canvas) return;
    const win = windowStore.get();
    const painted = paintedRef.current;
    if (painted && painted.frame === frame && painted.win === win) return;
    const [h, w] = frame.meta.shape;
    renderFrame(canvas, frame.data, w, h, win);
    paintedRef.current = { frame, win };
  }, [frame, windowing, showImage]);

  // Is there a SAM2 sidecar on this machine at all? Asked once per page.
  useEffect(() => {
    probeSidecar();
  }, []);

  // The overlay is its own canvas at the detector's resolution. It is repainted
  // for masks, prompts and zoom changes only — the image canvas above never
  // re-renders for any of it.
  useEffect(() => {
    const canvas = overlayRef.current;
    if (!canvas || !frame) return;
    const [h, w] = frame.meta.shape;
    const unit = boxWidth > 0 ? w / (boxWidth * view.zoom) : 1;
    drawOverlay(
      canvas,
      w,
      h,
      seg.masks,
      seg.points,
      unit,
      seg.frameId === null || seg.frameId === frame.meta.frameId,
    );
  }, [frame, seg.masks, seg.points, seg.frameId, boxWidth, view.zoom, showImage]);

  useEffect(() => {
    const canvas = edsRef.current;
    if (!canvas || !frame) return;
    const [h, w] = frame.meta.shape;
    const unit = boxWidth > 0 ? w / (boxWidth * view.zoom) : 1;
    const area = eds.drawing ?? eds.roi;
    drawEdsOverlay(
      canvas,
      w,
      h,
      area,
      area ? areaLabelFor(area, frame.meta.pixelSizeM) : '',
      eds.pending,
      eds.blobs,
      roiMarkersOf(edsState()),
      eds.roiRun?.i ?? null,
      unit,
    );
  }, [
    frame,
    eds.drawing,
    eds.roi,
    eds.pending,
    eds.blobs,
    eds.roiMarkers,
    eds.roiRun,
    eds.mode,
    boxWidth,
    view.zoom,
    showImage,
  ]);

  // Track the on-screen size of the image box so the scale bar is honest.
  useLayoutEffect(() => {
    const el = squareRef.current;
    if (!el) {
      setBoxWidth(0);
      return;
    }
    const measure = () => setBoxWidth(el.getBoundingClientRect().width);
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [frame != null, showImage]);

  // Wheel zoom needs a non-passive listener to suppress page scroll.
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const square = squareRef.current;
      if (!square) return;
      const rect = square.getBoundingClientRect();
      const mx = e.clientX - (rect.left + rect.width / 2);
      const my = e.clientY - (rect.top + rect.height / 2);
      const current = viewRef.current;
      const factor = Math.exp(-e.deltaY * 0.0015);
      const zoom = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, current.zoom * factor));
      if (zoom === current.zoom) return;
      const ratio = zoom / current.zoom;
      setView({
        zoom,
        panX: mx - (mx - current.panX) * ratio,
        panY: my - (my - current.panY) * ratio,
      });
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [frame != null, showImage]);

  /**
   * Screen -> source pixels.
   *
   * `.vp-pan` is transformed `translate(pan) scale(zoom)` about the centre of
   * `.vp-square`, and the image canvas fills it, so undoing that transform in
   * centred coordinates and rescaling by the source size is the whole mapping.
   * It is the exact inverse of what the wheel handler above composes — a prompt
   * point must land on the same feature at 16× as it does at 1×.
   */
  const toSourcePixel = useCallback((clientX: number, clientY: number): [number, number] | null => {
    const square = squareRef.current;
    const shape = shapeRef.current;
    if (!square || !shape) return null;
    const rect = square.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const [srcH, srcW] = shape;
    const v = viewRef.current;

    const mx = clientX - (rect.left + rect.width / 2);
    const my = clientY - (rect.top + rect.height / 2);
    const ux = (mx - v.panX) / v.zoom + rect.width / 2;
    const uy = (my - v.panY) / v.zoom + rect.height / 2;

    const x = (ux / rect.width) * srcW;
    const y = (uy / rect.height) * srcH;
    // A click just outside the letterboxed image is a miss, not an edge pixel.
    if (x < 0 || y < 0 || x >= srcW || y >= srcH) return null;
    return [Math.floor(x), Math.floor(y)];
  }, []);

  const toSourcePixelClamped = useCallback(
    (clientX: number, clientY: number): [number, number] | null => {
      const square = squareRef.current;
      const shape = shapeRef.current;
      if (!square || !shape) return null;
      const rect = square.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      const [srcH, srcW] = shape;
      const v = viewRef.current;

      const mx = clientX - (rect.left + rect.width / 2);
      const my = clientY - (rect.top + rect.height / 2);
      const ux = (mx - v.panX) / v.zoom + rect.width / 2;
      const uy = (my - v.panY) / v.zoom + rect.height / 2;

      const x = (ux / rect.width) * srcW;
      const y = (uy / rect.height) * srcH;
      return [
        Math.min(srcW, Math.max(0, Math.round(x))),
        Math.min(srcH, Math.max(0, Math.round(y))),
      ];
    },
    [],
  );

  const onPointerDown = useCallback((e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;

    const mode = edsState().mode;

    if (mode === 'point') {
      const at = toSourcePixel(e.clientX, e.clientY);
      if (at && canPointNow()) requestPointEds(at[0], at[1]);
      return;
    }

    if (mode === 'points' || mode === 'roi') {
      const at = toSourcePixel(e.clientX, e.clientY);
      if (at) clickPoints(at[0], at[1]);
      return;
    }

    if (mode === 'map') {
      if (!canMapNow()) return;
      const at = toSourcePixelClamped(e.clientX, e.clientY);
      if (!at) return;
      beginRoi(at[0], at[1]);
      roiDragRef.current = true;
      e.currentTarget.setPointerCapture(e.pointerId);
      return;
    }

    // Segment mode owns the left button: a click places a prompt, and panning
    // is off for as long as it is on, so a click can never be half a drag.
    // Wheel zoom is untouched — you still need to zoom in to click precisely.
    if (segRef.current.enabled) {
      const at = toSourcePixel(e.clientX, e.clientY);
      if (at) addPoint(at[0], at[1], e.shiftKey ? 0 : 1);
      return;
    }

    const current = viewRef.current;
    dragRef.current = { x: e.clientX, y: e.clientY, panX: current.panX, panY: current.panY };
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragging(true);
  }, [toSourcePixel, toSourcePixelClamped]);

  const onPointerMove = useCallback((e: ReactPointerEvent<HTMLDivElement>) => {
    if (roiDragRef.current) {
      const at = toSourcePixelClamped(e.clientX, e.clientY);
      if (at) updateRoi(at[0], at[1]);
      return;
    }
    const start = dragRef.current;
    if (!start) return;
    setView((v) => ({
      ...v,
      panX: start.panX + (e.clientX - start.x),
      panY: start.panY + (e.clientY - start.y),
    }));
  }, [toSourcePixelClamped]);

  const endDrag = useCallback((e: ReactPointerEvent<HTMLDivElement>) => {
    if (roiDragRef.current) {
      roiDragRef.current = false;
      endRoi();
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
      return;
    }
    if (!dragRef.current) return;
    dragRef.current = null;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    setDragging(false);
  }, []);

  // Losing the capture (browser gesture, device removal) never fires pointerup,
  // so without this the stage would stay stuck in grabbing mode.
  const onLostCapture = useCallback(() => {
    if (roiDragRef.current) {
      roiDragRef.current = false;
      endRoi();
      return;
    }
    if (!dragRef.current) return;
    dragRef.current = null;
    setDragging(false);
  }, []);

  // Double-click refits the view — except in segment mode, where the second
  // click is just another prompt point and yanking the view out from under the
  // operator mid-prompt would be the opposite of helpful.
  const onDoubleClick = useCallback(() => {
    if (segRef.current.enabled || edsState().mode !== 'off') return;
    setView(FIT);
  }, []);

  const bar = useMemo(() => {
    if (!frame || boxWidth <= 0) return null;
    const { pixelSizeM, shape } = frame.meta;
    if (!pixelSizeM || !isFinite(pixelSizeM) || pixelSizeM <= 0) return null;
    const result = scaleBar(pixelSizeM, boxWidth, view.zoom, shape[1]);
    return result.lengthPx > 0 ? result : null;
  }, [frame, boxWidth, view.zoom]);

  const strip = (
    <TabStrip
      surface={surface}
      onSurface={setSurface}
      state={state}
      frame={frame}
      paused={paused}
      ageSec={ageSec}
      level={level}
    />
  );

  if (surface === 'eds') {
    return (
      <section className="vp">
        {strip}
        <SpectrumSurface
          panelId={surfacePanelId('eds')}
          labelledBy={surfaceTabId('eds')}
        />
      </section>
    );
  }

  if (!frame) {
    return (
      <section className="vp">
        {strip}
        <div
          className="vp-stage"
          role="tabpanel"
          id={surfacePanelId('haadf')}
          aria-labelledby={surfaceTabId('haadf')}
        >
          <p className="vp-empty">
            waiting for the first frame — start a publisher in the kernel
          </p>
        </div>
      </section>
    );
  }

  const meta = frame.meta;
  const [height, width] = meta.shape;
  const pixelated = view.zoom > PIXELATED_ABOVE;
  // The letterbox follows the detector, not the panel: a 1024x512 scan is wide,
  // and squaring it would stretch every feature two-to-one vertically.
  const aspect = height > 0 && width > 0 ? width / height : 1;

  // One level drives the filter, the ring and the badges. Paused is its own
  // value rather than a masquerade as "fresh": the image is not current, it is
  // simply not *unexpectedly* old, and the ring says so in a neutral hue.
  const viewLevel = paused ? 'paused' : (level ?? 'fresh');

  const zoomText =
    view.zoom === 1
      ? '1.0× · scroll to zoom'
      : `${view.zoom.toFixed(1)}× · ${width === height ? `${width}²` : `${width}×${height}`} source`;

  const alphaText = stage ? `${signed((stage.alpha * 180) / Math.PI, 1)}°` : 'unknown';

  return (
    <section className="vp">
      {strip}

      <div
        ref={stageRef}
        className="vp-stage vp-grab"
        role="tabpanel"
        id={surfacePanelId('haadf')}
        aria-labelledby={surfaceTabId('haadf')}
        data-dragging={dragging ? 'true' : 'false'}
        data-segment={seg.enabled ? 'true' : 'false'}
        data-eds={eds.mode}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onLostPointerCapture={onLostCapture}
        onDoubleClick={onDoubleClick}
      >
        <div
          ref={squareRef}
          className="vp-square"
          style={{ '--vp-aspect': String(aspect) } as CSSProperties}
        >
          <div
            className="vp-pan"
            data-level={viewLevel}
            style={{
              transform: `translate(${view.panX}px, ${view.panY}px) scale(${view.zoom})`,
            }}
          >
            <canvas ref={canvasRef} className="vp-canvas" data-pixelated={String(pixelated)} />
            {/* Overlay layer: same panned box, same source grid, never part of
                the image repaint. */}
            <canvas ref={overlayRef} className="vp-overlay-canvas" />
            <canvas ref={edsRef} className="vp-overlay-canvas vp-eds-canvas" />
          </div>

          <div className="vp-ring" data-level={viewLevel} />

          <div className="vp-overlay vp-tl">
            <div className="vp-watermark">HAADF</div>
            <div className="vp-sub">{acquisitionContext(frame)}</div>
            <div className="vp-sub">
              {width} × {height}
            </div>
            {stage && (
              <div className="vp-stageline mono">
                {`x ${fixed(stage.x * 1e6, 3)}  y ${fixed(stage.y * 1e6, 3)}  ` +
                  `z ${fixed(stage.z * 1e6, 3)}`}
              </div>
            )}
          </div>

          {bar && (
            <div className="vp-overlay vp-bl">
              <div className="vp-bar" style={{ width: `${Math.round(bar.lengthPx)}px` }} />
              <div className="vp-barlabel mono">{bar.label}</div>
            </div>
          )}

          <div className="vp-overlay vp-br">
            <div className="vp-zoom">{zoomText}</div>
            <div className="vp-readout">
              <div className="vp-readout__cell">
                <div className="vp-readout__label">MAG</div>
                <div className="vp-readout__value mono">
                  {meta.magKx != null ? `${meta.magKx.toFixed(0)} kx` : 'unknown'}
                </div>
                {meta.magKx != null && <div className="vp-unconf">unconfirmed</div>}
              </div>
              <div className="vp-readout__cell">
                <div className="vp-readout__label">DWELL</div>
                <div className="vp-readout__value mono">
                  {meta.dwellUs != null ? `${meta.dwellUs} µs` : 'unknown'}
                </div>
              </div>
              <div className="vp-readout__cell">
                <div className="vp-readout__label">STAGE α</div>
                <div className="vp-readout__value mono">{alphaText}</div>
              </div>
            </div>
          </div>

          {!paused && level === 'aging' && (
            <div className="vp-aging-badge">AGING — LOOK BEFORE YOU CLICK</div>
          )}

        </div>

        {eds.mode === 'map' && !eds.roi && !eds.drawing && (
          <div className="pill pill--overlay vp-hint">Drag on the image to set the EDS map area</div>
        )}

        {blanked && (
          <div className="vp-blank">
            <div className="vp-blank__card">Beam blanked</div>
          </div>
        )}

        {!paused && level === 'stale' && ageSec != null && (
          <div className="vp-stale-banner">
            <span className="vp-stale-word">STALE</span>
            <span className="vp-stale-text">
              no frame for <code>{Number.isFinite(ageSec) ? `${Math.round(ageSec)} s` : 'an unknown time'}</code> —
              this is not what the microscope is looking at now
            </span>
            <span className="vp-stale-id mono">frame #{meta.frameId.toLocaleString('en-US')}</span>
          </div>
        )}
      </div>
    </section>
  );
}
