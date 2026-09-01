import { useMemo } from 'react';
import { energyKeV, formatSeconds, useEds, type EdsSpectrum } from '../eds';

const CHART_W = 640;
const CHART_H = 320;
const CHART_POINTS = 640;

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

function Chart({ spectrum, yLog }: { spectrum: EdsSpectrum; yLog: boolean }) {
  const shape = useMemo(() => {
    const counts = decimate(spectrum.counts, CHART_POINTS);
    let peak = 0;
    for (const c of counts) if (c > peak) peak = c;
    const norm = yLog ? Math.log1p(peak) : peak;
    const scale = (c: number) => {
      if (norm <= 0) return 0;
      const v = yLog ? Math.log1p(Math.max(0, c)) / norm : Math.max(0, c) / norm;
      return Math.min(1, Math.max(0, v));
    };
    const step = counts.length > 1 ? CHART_W / (counts.length - 1) : CHART_W;
    const points = counts.map(
      (c, i) => `${(i * step).toFixed(2)},${(CHART_H - scale(c) * CHART_H).toFixed(2)}`,
    );
    return {
      peak,
      line: points.join(' '),
      area: `0,${CHART_H} ${points.join(' ')} ${CHART_W},${CHART_H}`,
    };
  }, [spectrum, yLog]);

  const last = spectrum.counts.length - 1;
  const startKeV = energyKeV(spectrum, 0);
  const endKeV = energyKeV(spectrum, last);
  const midKeV = energyKeV(spectrum, Math.round(last / 2));
  const calibrated = startKeV !== null && endKeV !== null && midKeV !== null;

  return (
    <div className="vp-chart">
      <svg
        className="vp-chart__svg"
        viewBox={`0 0 ${CHART_W} ${CHART_H}`}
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
      <span className="vp-chart__axis is-peak mono">{formatCounts(shape.peak)}</span>
      <span className="vp-chart__axis is-start mono">
        {calibrated ? `${startKeV.toFixed(1)} keV` : 'ch 0'}
      </span>
      <span className="vp-chart__axis is-mid mono">
        {calibrated ? midKeV.toFixed(1) : `ch ${Math.round(last / 2)}`}
      </span>
      <span className="vp-chart__axis is-end mono">
        {calibrated ? `${endKeV.toFixed(1)} keV` : `ch ${last}`}
      </span>
    </div>
  );
}

export interface SpectrumSurfaceProps {
  panelId: string;
  labelledBy: string;
}

export default function SpectrumSurface({ panelId, labelledBy }: SpectrumSurfaceProps) {
  const eds = useEds();
  const spectrum = eds.spectra[eds.selected] ?? eds.spectra[0] ?? null;

  if (!spectrum) {
    return (
      <div
        className="vp-stage vp-stage--flat"
        role="tabpanel"
        id={panelId}
        aria-labelledby={labelledBy}
      >
        <p className="vp-empty">
          no spectrum yet — run a point spectrum or an EDS map and the last one lands here
        </p>
      </div>
    );
  }

  return (
    <div
      className="vp-stage vp-stage--flat"
      role="tabpanel"
      id={panelId}
      aria-labelledby={labelledBy}
    >
      <div className="vp-spectrum">
        <div className="vp-spectrum__head">
          <span className="vp-spectrum__title">EDS live</span>
          <span className="vp-spectrum__meta mono">
            ({spectrum.x}, {spectrum.y})
            {spectrum.dwellS !== null ? ` · ${formatSeconds(spectrum.dwellS)}` : ''}
          </span>
          <span className="vp-spectrum__spacer" />
          <span className="vp-spectrum__meta mono">
            {spectrum.energyPerChannelEv !== null
              ? `${spectrum.counts.length} channels · ${spectrum.energyPerChannelEv} eV / channel`
              : `${spectrum.counts.length} channels · uncalibrated`}
          </span>
        </div>
        <Chart spectrum={spectrum} yLog={eds.yLog} />
        <div className="vp-spectrum__foot mono">{spectrum.runId ?? 'run id unknown'}</div>
      </div>
    </div>
  );
}
