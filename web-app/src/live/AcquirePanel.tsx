import { useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  DWELL_MAX_US,
  DWELL_MIN_US,
  atDwellLimit,
  formatDwell,
  scanSeconds,
  stepDwell,
  useAcquisition,
} from '../acquisition';
import { STALE_VIEW_REASON, acquireFrame, acquireGateReason } from '../drive';
import {
  DRIFT_BAND_TARGET_S,
  DRIFT_UNVALIDATED_NOTE,
  MAP_AIMING_NOTE,
  MAP_DWELL_MAX_S,
  MAP_DWELL_MIN_S,
  SCAN_MAX,
  SCAN_MIN,
  canMapNow,
  driftBands,
  driftGateReason,
  driftOverheadSeconds,
  edsState,
  energyKeV,
  formatMapBand,
  formatSeconds,
  mapGateReason,
  mapSecondsCorrected,
  roiSize,
  setDriftCorrect,
  setMapDwellS,
  setMode,
  setScanH,
  setScanW,
  startMap,
  useEds,
  type EdsMode,
  type EdsRoi,
  type EdsSpectrum,
} from '../eds';
import { PlayIcon } from '../icons';
import { store, useAppState } from '../store';
import { STALE_AFTER_S, useFrameAge } from '../viewport/staleness';
import './acquire.css';

const MAP_SIDES = [4, 8, 16, 32, 64, 128, 256];
const MAP_DWELLS_S = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60];

const FRAMES = 1;

const FRAMES_FIXED =
  'the companion takes one frame per command — a repeat count is not on the wire yet';

const PEN_FLASH = 'You need the pen first — ask for it in the title bar.';

const ARMED_NOTE: Record<Exclude<EdsMode, 'off' | 'map'>, string> = {
  point: 'Point EDS is armed — clicking the image takes a spectrum. Choose Image to go back to plain imaging.',
  points: 'Point study is armed — clicking the image picks particles. Choose Image to go back to plain imaging.',
  roi: 'Multi-ROI mapping is armed — clicking the image places map areas. Choose Image to go back to plain imaging.',
};

const FLASH_MS = 4000;

const SPECTRUM_W = 640;
const SPECTRUM_H = 96;
const SPECTRUM_POINTS = 320;

function neighbour(ladder: number[], value: number, direction: 1 | -1): number {
  const next =
    direction > 0
      ? ladder.find((v) => v > value + 1e-9)
      : [...ladder].reverse().find((v) => v < value - 1e-9);
  return next ?? value;
}

function atLadderEnd(ladder: number[], value: number, direction: 1 | -1): boolean {
  return direction > 0
    ? value >= ladder[ladder.length - 1]
    : value <= ladder[0];
}

function decimate(counts: number[], target: number): number[] {
  if (counts.length <= target) return counts;
  const out: number[] = new Array(target);
  const stride = counts.length / target;
  for (let i = 0; i < target; i += 1) {
    const from = Math.floor(i * stride);
    const to = Math.min(counts.length, Math.floor((i + 1) * stride));
    let peak = 0;
    for (let j = from; j < to; j += 1) {
      if (counts[j] > peak) peak = counts[j];
    }
    out[i] = peak;
  }
  return out;
}

function areaText(roi: EdsRoi, pixelSizeM: number | null): string {
  const { w, h } = roiSize(roi);
  const px = `${w} × ${h} px`;
  if (pixelSizeM === null || !Number.isFinite(pixelSizeM) || pixelSizeM <= 0) return px;
  const nmW = Math.round(w * pixelSizeM * 1e9);
  const nmH = Math.round(h * pixelSizeM * 1e9);
  return `${px} · ${nmW} × ${nmH} nm`;
}

interface RowProps {
  id: string;
  label: string;
  value: string;
  title: string;
  disabled?: boolean;
  decLabel?: string;
  incLabel?: string;
  decDisabled?: boolean;
  incDisabled?: boolean;
  onDec?: () => void;
  onInc?: () => void;
}

function Row({
  id,
  label,
  value,
  title,
  disabled,
  decLabel,
  incLabel,
  decDisabled,
  incDisabled,
  onDec,
  onInc,
}: RowProps) {
  return (
    <div className="acq-row">
      <span className="acq-row__label" id={id}>
        {label}
      </span>
      <div
        className={disabled ? 'stepper stepper--sm stepper--disabled' : 'stepper stepper--sm'}
        title={title}
      >
        <button
          type="button"
          className="stepper__btn"
          disabled={disabled || decDisabled}
          aria-label={decLabel ?? `Decrease ${label}`}
          onClick={onDec}
        >
          −
        </button>
        <span className="stepper__value" aria-labelledby={id}>
          {value}
        </span>
        <button
          type="button"
          className="stepper__btn"
          disabled={disabled || incDisabled}
          aria-label={incLabel ?? `Increase ${label}`}
          onClick={onInc}
        >
          +
        </button>
      </div>
    </div>
  );
}

interface SwitchRowProps {
  id: string;
  label: string;
  checked: boolean;
  disabled: boolean;
  title: string;
  onChange: (next: boolean) => void;
}

function SwitchRow({ id, label, checked, disabled, title, onChange }: SwitchRowProps) {
  return (
    <div className="acq-row">
      <span className="acq-row__label" id={id}>
        {label}
      </span>
      <button
        type="button"
        className="acq-toggle"
        role="switch"
        aria-checked={checked}
        aria-labelledby={id}
        disabled={disabled}
        title={title}
        onClick={() => onChange(!checked)}
      >
        <span className="acq-toggle__knob" />
      </button>
    </div>
  );
}

function SpectrumStrip({ spectrum }: { spectrum: EdsSpectrum | null }) {
  const shape = useMemo(() => {
    if (!spectrum) return null;
    const counts = decimate(spectrum.counts, SPECTRUM_POINTS);
    let peak = 0;
    for (const c of counts) if (c > peak) peak = c;
    const norm = Math.log1p(peak);
    const scale = (c: number) => {
      if (norm <= 0) return 0;
      return Math.min(1, Math.max(0, Math.log1p(Math.max(0, c)) / norm));
    };
    const step = counts.length > 1 ? SPECTRUM_W / (counts.length - 1) : SPECTRUM_W;
    const points = counts.map(
      (c, i) => `${(i * step).toFixed(2)},${(SPECTRUM_H - scale(c) * SPECTRUM_H).toFixed(2)}`,
    );
    return {
      line: points.join(' '),
      area: `0,${SPECTRUM_H} ${points.join(' ')} ${SPECTRUM_W},${SPECTRUM_H}`,
    };
  }, [spectrum]);

  const last = spectrum ? spectrum.counts.length - 1 : 0;
  const endKeV = spectrum ? energyKeV(spectrum, last) : null;

  return (
    <div className="acq-spectrum">
      <div className="acq-spectrum__head">
        <span className="section-label section-label--tight">EDS SPECTRUM</span>
        <span className="acq-spectrum__meta mono">
          {spectrum === null
            ? 'nothing yet'
            : endKeV !== null
              ? `${spectrum.counts.length} ch · 0–${endKeV.toFixed(1)} keV`
              : `${spectrum.counts.length} ch · uncalibrated`}
        </span>
      </div>
      {shape === null ? (
        <p className="acq-spectrum__empty">
          fills while an EDS map or point spectrum runs — the last one acquired stays here
        </p>
      ) : (
        <svg
          className="acq-spectrum__svg"
          viewBox={`0 0 ${SPECTRUM_W} ${SPECTRUM_H}`}
          preserveAspectRatio="none"
          aria-hidden="true"
        >
          <polygon points={shape.area} fill="var(--accent)" opacity="0.16" />
          <polyline
            points={shape.line}
            fill="none"
            stroke="var(--accent)"
            strokeWidth="1.25"
            vectorEffect="non-scaling-stroke"
          />
        </svg>
      )}
    </div>
  );
}

export default function AcquirePanel() {
  const state = useAppState();
  const eds = useEds();
  const acquisition = useAcquisition();
  const [flash, setFlash] = useState<string | null>(null);
  const flashTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(
    () => () => {
      if (flashTimer.current !== null) clearTimeout(flashTimer.current);
    },
    [],
  );

  const say = (message: string) => {
    if (flashTimer.current !== null) clearTimeout(flashTimer.current);
    setFlash(message);
    flashTimer.current = setTimeout(() => setFlash(null), FLASH_MS);
  };

  const isMap = eds.mode === 'map';
  const isImage = eds.mode === 'off';
  const armed = isMap || isImage ? null : (eds.mode as Exclude<EdsMode, 'off' | 'map'>);
  const scanW = eds.scanW;
  const scanH = eds.scanH;
  const roi = eds.drawing ?? eds.roi;
  const running = eds.mapPending || eds.mapRun !== null;

  // The 10 Hz age clock, not state.staleness: the store's sampled ladder is
  // for display, and a gate that only re-evaluates when something else
  // happens to render would let a quietly aging view stay armable.
  const { ageSec } = useFrameAge();
  const staleNow = ageSec !== null && !(ageSec < STALE_AFTER_S);

  const gate = isMap
    ? (mapGateReason(state) ?? (staleNow ? STALE_VIEW_REASON : null))
    : acquireGateReason(state);
  const missingRoi = isMap && eds.roi === null;
  const blocked = gate !== null || missingRoi || (isMap && running);

  const setSide = (next: number) => {
    setScanW(next);
    setScanH(next);
  };

  const driftGate = driftGateReason(state);
  const driftOn = eds.driftCorrect && driftGate === null;
  const mapRun = eds.mapRun;
  const publishedBands =
    mapRun !== null && mapRun.driftCorrect && mapRun.scanW === scanW && mapRun.scanH === scanH
      ? mapRun.bands
      : null;
  const bands = publishedBands ?? driftBands(scanW, scanH, eds.mapDwellS);
  const bandLine = mapRun !== null ? formatMapBand(mapRun) : null;

  const estimateS = isMap
    ? mapSecondsCorrected(scanW, scanH, eds.mapDwellS, driftOn, bands) * FRAMES
    : scanSeconds(acquisition) * FRAMES;

  const cta = isMap ? 'Start EDS map' : 'Acquire image';

  const penBlocked =
    !state.penMine &&
    state.connection === 'open' &&
    state.synced &&
    !state.penSyncPending &&
    state.kernelAttached;

  const reason =
    gate ??
    (missingRoi
      ? 'Drag a rectangle on the image to set the map area first.'
      : running
        ? 'A map is already running.'
        : null);

  const ctaWhyId = useId();
  const ctaWhy =
    reason ?? (isMap ? 'Run an EDS map aimed at the drawn area' : 'Take one frame');

  const act = () => {
    if (reason !== null) {
      say(penBlocked ? PEN_FLASH : reason);
      return;
    }
    if (isMap) {
      // Re-checked at dispatch, not just at render: the render-time gate can
      // be seconds old by the time the click lands.
      if (!canMapNow()) {
        say(mapGateReason(store.get()) ?? STALE_VIEW_REASON);
        return;
      }
      startMap();
      return;
    }
    acquireFrame();
  };

  return (
    <>
      <div className="acq-seg">
        <div className="seg" role="group" aria-label="What to acquire">
          <button
            type="button"
            className="seg__item"
            aria-pressed={isImage}
            title="Take a single image with the dwell and scan size below"
            onClick={() => {
              if (eds.mode === 'off') return;
              const refused = setMode('off');
              if (refused !== null) say(refused);
            }}
          >
            Image
          </button>
          <button
            type="button"
            className="seg__item"
            aria-pressed={isMap}
            title="Drag a rectangle on the image, then map it with the EDS detector"
            onClick={() => {
              if (isMap) return;
              const refused = setMode('map');
              if (refused !== null) say(refused);
            }}
          >
            EDS map
          </button>
        </div>
        {armed !== null && <p className="acq-note acq-seg__armed">{ARMED_NOTE[armed]}</p>}
      </div>

      <div className="acq-rows">
        {isMap && (
          <Row
            id="acq-map-size"
            label="Map size"
            value={`${scanW} × ${scanH}`}
            title={`${SCAN_MIN}–${SCAN_MAX} px a side. Every pixel is one spectrum.`}
            decLabel="Smaller map"
            incLabel="Larger map"
            decDisabled={atLadderEnd(MAP_SIDES, scanW, -1)}
            incDisabled={atLadderEnd(MAP_SIDES, scanW, 1)}
            onDec={() => setSide(neighbour(MAP_SIDES, scanW, -1))}
            onInc={() => setSide(neighbour(MAP_SIDES, scanW, 1))}
          />
        )}
        <Row
          id="acq-dwell"
          label="Dwell"
          value={isMap ? `${eds.mapDwellS} s / px` : `${formatDwell(acquisition.dwellUs)} µs`}
          title={
            isMap
              ? `${MAP_DWELL_MIN_S}–${MAP_DWELL_MAX_S} s on every map pixel`
              : `${DWELL_MIN_US}–${DWELL_MAX_US} µs on every image pixel`
          }
          decLabel="Shorter dwell"
          incLabel="Longer dwell"
          decDisabled={
            isMap ? atLadderEnd(MAP_DWELLS_S, eds.mapDwellS, -1) : atDwellLimit(-1)
          }
          incDisabled={isMap ? atLadderEnd(MAP_DWELLS_S, eds.mapDwellS, 1) : atDwellLimit(1)}
          onDec={() => {
            if (isMap) {
              setMapDwellS(neighbour(MAP_DWELLS_S, edsState().mapDwellS, -1));
              return;
            }
            stepDwell(-1);
          }}
          onInc={() => {
            if (isMap) {
              setMapDwellS(neighbour(MAP_DWELLS_S, edsState().mapDwellS, 1));
              return;
            }
            stepDwell(1);
          }}
        />
        {isMap && (
          <>
            <SwitchRow
              id="acq-drift"
              label="Drift correction"
              checked={driftOn}
              disabled={driftGate !== null}
              title={
                driftGate ??
                `The map is acquired in row bands of about ${DRIFT_BAND_TARGET_S} s; between bands the companion measures the drift and nulls it with the beam shift. ${DRIFT_UNVALIDATED_NOTE}.`
              }
              onChange={setDriftCorrect}
            />
            <p className="acq-note">
              {driftGate !== null
                ? driftGate
                : driftOn
                  ? `About ${bands} band${bands === 1 ? '' : 's'} at the ${DRIFT_BAND_TARGET_S} s default, realigned between each — ${DRIFT_UNVALIDATED_NOTE}.`
                  : `Off: the map runs as one set and nothing corrects the specimen moving under it. ${DRIFT_UNVALIDATED_NOTE}.`}
            </p>
          </>
        )}
        <Row
          id="acq-frames"
          label="Frames"
          value={String(FRAMES)}
          title={FRAMES_FIXED}
          disabled
        />
        <p className="acq-note">
          {isMap
            ? 'Scan size on the left is the image the area is drawn on; the map has its own grid.'
            : 'Scan size comes from Instrument on the left — it isn’t repeated here.'}
        </p>
      </div>

      <div className="card--inset acq-estimate">
        <div className="acq-estimate__line">
          <span className="acq-estimate__label">
            {isMap ? 'Area on the image' : 'Frame'}
          </span>
          <span className="mono">
            {isMap
              ? roi
                ? areaText(roi, state.frame?.meta.pixelSizeM ?? null)
                : 'no area drawn'
              : `${acquisition.size} × ${acquisition.size} px`}
          </span>
        </div>
        <div className="acq-estimate__line">
          <span className="acq-estimate__label">Estimated</span>
          <span className="mono acq-estimate__time">{formatSeconds(estimateS)}</span>
        </div>
        {isMap && bandLine !== null && (
          <div className="acq-estimate__line">
            <span className="acq-estimate__label">Drift</span>
            <span className="mono">{bandLine}</span>
          </div>
        )}
        <p className="acq-estimate__note">
          {isMap
            ? `${scanW * scanH} spectra at ${eds.mapDwellS} s each, plus setup and per-pixel overhead${
                driftOn
                  ? `, plus an estimated ${formatSeconds(driftOverheadSeconds(bands))} of realigning between ${bands} band${bands === 1 ? '' : 's'}`
                  : ''
              }.`
            : `${acquisition.size * acquisition.size} pixels at ${formatDwell(acquisition.dwellUs)} µs each, flyback not counted.`}
        </p>
      </div>

      <div className="acq-cta">
        <button
          type="button"
          className="btn btn--primary btn--block btn--lg acq-cta__btn"
          aria-disabled={blocked}
          aria-describedby={ctaWhyId}
          title={ctaWhy}
          onClick={act}
        >
          <PlayIcon size={15} />
          {isMap && running ? 'Mapping…' : cta}
        </button>
        <p className="acq-cta__why" id={ctaWhyId} data-blocked={blocked ? 'true' : 'false'}>
          {ctaWhy}
        </p>
        {flash !== null && (
          <p className="acq-flash" role="status" aria-live="polite">
            {flash}
          </p>
        )}
        {isMap && eds.mapError !== null && (
          <p className="acq-note acq-note--warn" role="status">
            {eds.mapError}
          </p>
        )}
        {isMap && (
          <p className="acq-note">
            {MAP_AIMING_NOTE}
          </p>
        )}
      </div>

      <div className="acq-spacer" />

      <SpectrumStrip spectrum={eds.spectra[eds.selected] ?? eds.spectra[0] ?? null} />
    </>
  );
}
