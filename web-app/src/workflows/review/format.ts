import type { RunEntry } from './types';

const RUN_ID_STAMP = /(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})/;

export interface RunWhen {
  date: Date | null;
  fromRunId: boolean;
}

export function runWhen(run: RunEntry): RunWhen {
  if (run.started_utc) {
    const parsed = new Date(run.started_utc);
    if (!Number.isNaN(parsed.getTime())) return { date: parsed, fromRunId: false };
  }
  const match = RUN_ID_STAMP.exec(run.run_id);
  if (match) {
    const [, y, mo, d, h, mi, s] = match;
    const ms = Date.UTC(Number(y), Number(mo) - 1, Number(d), Number(h), Number(mi), Number(s));
    if (!Number.isNaN(ms)) return { date: new Date(ms), fromRunId: true };
  }
  return { date: null, fromRunId: false };
}

export function dayKey(date: Date | null): string {
  if (date === null) return 'undated';
  return `${date.getFullYear()}-${date.getMonth() + 1}-${date.getDate()}`;
}

export function dayLabel(date: Date | null): string {
  if (date === null) return 'NO DATE ON THE RUN';
  const today = new Date();
  const key = dayKey(date);
  if (key === dayKey(today)) return 'TODAY';
  const yesterday = new Date(today.getFullYear(), today.getMonth(), today.getDate() - 1);
  if (key === dayKey(yesterday)) return 'YESTERDAY';
  return date
    .toLocaleDateString([], { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric' })
    .toUpperCase();
}

export function clockLabel(date: Date | null): string {
  if (date === null) return '—';
  return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

export function stampLabel(date: Date | null): string {
  if (date === null) return '—';
  return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

const EXPERIMENT_NAMES: Record<string, string> = {
  roi_study: 'Multi-ROI 2D EDS maps',
  point_study: 'Point EDS spectra',
  eds_map: 'EDS map',
  point_eds: 'Point EDS',
  single_frame: 'Single frame',
  tilt_series: 'Tilt series',
  tracked_tilt_series: 'Tilt series · teach and track',
  particle_loop: 'Particle loop',
};

export function experimentName(experiment: string | null): string {
  if (experiment === null || experiment === '') return 'unnamed experiment';
  return EXPERIMENT_NAMES[experiment] ?? experiment;
}

export function formatCount(value: number): string {
  if (!Number.isFinite(value)) return '—';
  const abs = Math.abs(value);
  if (abs >= 1e9) return `${(value / 1e9).toFixed(1)} G`;
  if (abs >= 1e6) return `${(value / 1e6).toFixed(1)} M`;
  if (abs >= 1e3) return `${(value / 1e3).toFixed(1)} k`;
  return `${Math.round(value)}`;
}

export function formatKeV(ev: number): string {
  return `${(ev / 1000).toFixed(2)} keV`;
}

export function formatLength(metres: number | null): string {
  if (metres === null || !Number.isFinite(metres) || metres <= 0) return '—';
  if (metres < 1e-9) return `${(metres * 1e12).toFixed(1)} pm`;
  if (metres < 1e-6) return `${(metres * 1e9).toFixed(1)} nm`;
  if (metres < 1e-3) return `${(metres * 1e6).toFixed(2)} µm`;
  return `${(metres * 1e3).toFixed(2)} mm`;
}

export function formatMag(mag: number | null): string {
  if (mag === null || !Number.isFinite(mag) || mag <= 0) return '—';
  if (mag >= 1000) return `${Math.round(mag / 100) / 10} k×`;
  return `${Math.round(mag)}×`;
}

export function shapeLabel(shape: number[] | undefined): string {
  if (!shape || shape.length === 0) return '—';
  return shape.join(' × ');
}
