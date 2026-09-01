import { useEffect, useMemo, useRef } from 'react';
import { useAppState } from '../store';
import {
  energyKeV,
  formatMag,
  formatSeconds,
  mapCapable,
  pointCapable,
  roiBusy,
  roiLabel,
  selectSpectrum,
  selectedBlobs,
  studyBusy,
  setExpanded,
  setMode,
  setYLog,
  useEds,
  type EdsMapResult,
  type EdsSpectrum,
} from '../eds';
import { getLut } from '../viewport/colormaps';
import { ChevronDownIcon, ChevronRightIcon } from '../icons';
import './panels.css';
import './eds.css';

const SPECTRUM_W = 520;
const SPECTRUM_H = 132;
const SPECTRUM_POINTS = 512;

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

function formatCounts(value: number): string {
  if (value >= 1e6) return `${(value / 1e6).toFixed(1)}M`;
  if (value >= 1e3) return `${(value / 1e3).toFixed(1)}k`;
  return String(Math.round(value));
}

function SpectrumChart({ spectrum, yLog }: { spectrum: EdsSpectrum; yLog: boolean }) {
  const shape = useMemo(() => {
    const counts = decimate(spectrum.counts, SPECTRUM_POINTS);
    let peak = 0;
    for (const c of counts) if (c > peak) peak = c;
    const norm = yLog ? Math.log1p(peak) : peak;
    const scale = (c: number) => {
      if (norm <= 0) return 0;
      const v = yLog ? Math.log1p(Math.max(0, c)) / norm : Math.max(0, c) / norm;
      return Math.min(1, Math.max(0, v));
    };
    const step = counts.length > 1 ? SPECTRUM_W / (counts.length - 1) : SPECTRUM_W;
    const points = counts.map(
      (c, i) => `${(i * step).toFixed(2)},${(SPECTRUM_H - scale(c) * SPECTRUM_H).toFixed(2)}`,
    );
    return {
      peak,
      line: points.join(' '),
      area: `0,${SPECTRUM_H} ${points.join(' ')} ${SPECTRUM_W},${SPECTRUM_H}`,
    };
  }, [spectrum, yLog]);

  const last = spectrum.counts.length - 1;
  const startKeV = energyKeV(spectrum, 0);
  const endKeV = energyKeV(spectrum, last);
  const midKeV = energyKeV(spectrum, Math.round(last / 2));
  const calibrated = startKeV !== null && endKeV !== null && midKeV !== null;

  return (
    <div className="eds-chart">
      <svg
        className="eds-chart-svg"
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
      <span className="eds-axis is-peak">{formatCounts(shape.peak)}</span>
      <span className="eds-axis is-start">{calibrated ? `${startKeV.toFixed(1)} keV` : 'ch 0'}</span>
      <span className="eds-axis is-mid">
        {calibrated ? midKeV.toFixed(1) : `ch ${Math.round(last / 2)}`}
      </span>
      <span className="eds-axis is-end">
        {calibrated ? `${endKeV.toFixed(1)} keV` : `ch ${last}`}
      </span>
    </div>
  );
}

function MapImage({ result }: { result: EdsMapResult }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const { scanW, scanH, totalCounts } = result;
    canvas.width = scanW;
    canvas.height = scanH;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < scanW * scanH; i += 1) {
      const v = totalCounts[i];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return;
    const span = hi > lo ? hi - lo : 1;

    const lut = getLut('grayscale');
    const image = ctx.createImageData(scanW, scanH);
    for (let i = 0; i < scanW * scanH; i += 1) {
      const t = Math.min(255, Math.max(0, Math.round(((totalCounts[i] - lo) / span) * 255)));
      image.data[i * 4] = lut[t * 3];
      image.data[i * 4 + 1] = lut[t * 3 + 1];
      image.data[i * 4 + 2] = lut[t * 3 + 2];
      image.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
  }, [result]);

  return <canvas ref={canvasRef} className="eds-map-canvas" />;
}

export default function EdsPanel() {
  const state = useAppState();
  const eds = useEds();

  const spectrum = eds.spectra[eds.selected] ?? null;
  const hasPoint = pointCapable(state);
  const hasMap = mapCapable(state);

  const selectedPoints = selectedBlobs(eds).length;

  const roiRun = eds.roiRun;
  const roiStatus = roiRun
    ? roiRun.phase === 'centering'
      ? `setup — centering on ${roiLabel(roiRun.i)}, ${roiRun.i} of ${roiRun.n}`
      : roiRun.phase === 'awaiting'
        ? `setup — ROI ${roiRun.i} of ${roiRun.n}, position & magnify, then Confirm`
        : roiRun.phase === 'confirmed'
          ? `setup — ${roiLabel(roiRun.i)} confirmed at ${formatMag(eds.roiMarkers[roiRun.i - 1]?.mag ?? null)}`
          : roiRun.phase === 'restoring'
            ? `auto-acquiring — restoring ${roiLabel(roiRun.i)}, ${roiRun.i} of ${roiRun.n}`
            : roiRun.phase === 'mapping'
              ? `auto-acquiring — mapping ${roiLabel(roiRun.i)}, ${roiRun.i} of ${roiRun.n}`
              : `auto-acquiring — mapped ${roiLabel(roiRun.i)}, ${roiRun.i} of ${roiRun.n}`
    : eds.roiPending
      ? 'map study queued'
      : null;

  const status = roiStatus
    ? roiStatus
    : eds.studyRun
    ? `point study ${eds.studyRun.i}/${eds.studyRun.n}`
    : eds.studyPending
      ? 'point study queued'
      : eds.detectPending
        ? 'detecting particles'
        : eds.mapRun
          ? `mapping ${eds.mapRun.scanW} × ${eds.mapRun.scanH}`
          : eds.mapPending
            ? 'map queued'
            : eds.pending
              ? `acquiring spectrum at (${eds.pending.x}, ${eds.pending.y})`
              : eds.mode === 'point'
                ? 'point mode — click a feature on the image'
                : eds.mode === 'map'
                  ? 'map mode — drag a region on the image'
                  : eds.mode === 'points'
                    ? `${selectedPoints} of ${eds.blobs.length} candidates selected`
                    : 'idle';

  const busy =
    eds.mapRun !== null ||
    eds.mapPending ||
    eds.pending !== null ||
    eds.detectPending ||
    studyBusy(eds) ||
    roiBusy(eds);

  return (
    <section className="panel eds" data-expanded={eds.expanded ? 'true' : 'false'}>
      <header className="panel-head">
        <span className="panel-eyebrow">EDS</span>
        <span className="eds-status" data-busy={busy ? 'true' : 'false'}>
          {status}
        </span>
        {eds.mode !== 'off' && (
          <button
            type="button"
            className="eds-mode"
            disabled={roiBusy(eds)}
            title={
              roiBusy(eds)
                ? 'A map study is running — abort it in Workflows to leave this mode'
                : 'Leave EDS mode — panning comes back'
            }
            onClick={() => setMode('off')}
          >
            Disarm
          </button>
        )}
        <span className="eds-head-spacer" />
        <button
          type="button"
          className="eds-mode"
          aria-pressed={eds.yLog}
          title="Logarithmic count axis"
          onClick={() => setYLog(!eds.yLog)}
        >
          log y
        </button>
        <button
          type="button"
          className="eds-collapse"
          aria-expanded={eds.expanded}
          title={eds.expanded ? 'Collapse the EDS results' : 'Expand the EDS results'}
          onClick={() => setExpanded(!eds.expanded)}
        >
          {eds.expanded ? <ChevronDownIcon size={14} /> : <ChevronRightIcon size={14} />}
        </button>
      </header>

      {eds.expanded && (
        <div className="eds-body">
          <div className="eds-col eds-col--spectrum">
            <div className="eds-spectrum-head">
              <span className="panel-eyebrow">Spectrum</span>
              <div className="eds-chips" role="group" aria-label="Recent spectra">
                {eds.spectra.map((s, i) => (
                  <button
                    key={`${s.runId ?? 'run'}-${s.at}-${i}`}
                    type="button"
                    className="eds-chip"
                    aria-pressed={i === eds.selected}
                    title={s.runId ?? 'run id unknown'}
                    onClick={() => selectSpectrum(i)}
                  >
                    ({s.x}, {s.y})
                  </button>
                ))}
              </div>
            </div>

            {spectrum ? (
              <>
                <SpectrumChart spectrum={spectrum} yLog={eds.yLog} />
                <div className="eds-meta">
                  <span className="eds-meta-value">
                    ({spectrum.x}, {spectrum.y})
                    {spectrum.dwellS !== null ? ` · ${formatSeconds(spectrum.dwellS)}` : ''}
                  </span>
                  <span className="eds-meta-caption">
                    {spectrum.energyPerChannelEv !== null
                      ? `${spectrum.counts.length} channels · ${spectrum.energyPerChannelEv} eV / channel`
                      : `${spectrum.counts.length} channels · uncalibrated`}
                  </span>
                  <span className="eds-meta-run">{spectrum.runId ?? 'run id unknown'}</span>
                  <span className="eds-meta-caption">archived run</span>
                </div>
              </>
            ) : (
              <p className="eds-empty">
                {hasPoint
                  ? 'No spectra yet — arm EDS point spectra in Workflows and click the feature you want.'
                  : 'This companion reports no EDS point capability.'}
              </p>
            )}
          </div>

          <div className="eds-col eds-col--map">
            <span className="panel-eyebrow">Map</span>

            {eds.mapRun && (
              <div className="eds-run" role="status">
                <span className="eds-run-word">MAPPING</span>
                <span className="eds-run-text">
                  {eds.mapRun.scanW} × {eds.mapRun.scanH}
                  {eds.mapRun.etaS !== null ? ` · ${formatSeconds(eds.mapRun.etaS)} left` : ''}
                </span>
                <span className="eds-run-note">
                  Live frames pause while the map scans — the ageing viewport is the map, not a
                  fault.
                </span>
              </div>
            )}

            {(eds.roiResult || eds.roiError !== null) && (
              <div className="eds-study" data-status={eds.roiResult?.status ?? 'error'}>
                <span className="panel-eyebrow">Map study</span>
                {eds.roiResult && (
                  <ol className="eds-study-list">
                    {eds.roiResult.runIds.map((runId, i) => (
                      <li key={`${roiLabel(i + 1)}-${runId ?? 'skipped'}`} className="eds-study-row">
                        <span className="eds-study-roi">{roiLabel(i + 1)}</span>
                        <span className="eds-study-arrow">→</span>
                        <span className="eds-study-run" data-skipped={runId ? 'false' : 'true'}>
                          {runId ? `run ${runId}` : 'skipped'}
                        </span>
                        {eds.roiMarkers[i]?.mag != null && (
                          <span className="eds-study-mag">
                            {formatMag(eds.roiMarkers[i]?.mag ?? null)}
                          </span>
                        )}
                      </li>
                    ))}
                  </ol>
                )}
                {eds.roiResult && eds.roiResult.status === 'aborted' && (
                  <p className="drive-status" role="status">
                    Study aborted at {roiLabel(eds.roiResult.i ?? 1)} of {eds.roiResult.n} — the
                    stage stayed where it was.
                  </p>
                )}
                {eds.roiError !== null && (
                  <p className="drive-status" role="status">
                    {eds.roiError}
                  </p>
                )}
              </div>
            )}

            {eds.map ? (
              <div className="eds-map">
                <MapImage result={eds.map} />
                <div className="eds-meta">
                  <span className="eds-meta-value">
                    {eds.map.scanW} × {eds.map.scanH}
                  </span>
                  <span className="eds-meta-caption">
                    total counts · full FOV · {eds.map.scanW} × {eds.map.scanH}
                  </span>
                  {eds.map.roi && (
                    <span className="eds-meta-caption">
                      ROI recorded ({Math.round(eds.map.roi.x0)}, {Math.round(eds.map.roi.y0)}) →
                      ({Math.round(eds.map.roi.x1)}, {Math.round(eds.map.roi.y1)}) px — not cropped
                      yet
                    </span>
                  )}
                  <span className="eds-meta-run">{eds.map.runId ?? 'run id unknown'}</span>
                  <span className="eds-meta-caption">archived run</span>
                </div>
              </div>
            ) : (
              !eds.mapRun && (
                <p className="eds-empty">
                  {hasMap
                    ? 'No map yet — arm EDS map in Workflows and drag a region on the image.'
                    : 'This companion reports no EDS map capability.'}
                </p>
              )
            )}
          </div>
        </div>
      )}
    </section>
  );
}
