import { getLut } from '../../viewport/colormaps';
import type { Rgb } from './hues';
import type { FlatArray } from './types';

export interface MixLayer {
  element: string;
  rgb: Rgb;
  data: number[];
  max: number;
}

const GROUND: Rgb = [10, 16, 22];

function dims(shape: number[]): [number, number] {
  const rows = shape[0] ?? 0;
  const cols = shape[1] ?? 0;
  return [rows, cols];
}

export function paintTotal(canvas: HTMLCanvasElement, flat: FlatArray): boolean {
  const [rows, cols] = dims(flat.shape);
  if (rows <= 0 || cols <= 0) return false;
  const ctx = canvas.getContext('2d');
  if (ctx === null) return false;
  canvas.width = cols;
  canvas.height = rows;
  const lut = getLut('grayscale');
  const lo = flat.min ?? 0;
  const hi = flat.max ?? 1;
  const span = hi > lo ? hi - lo : 1;
  const img = ctx.createImageData(cols, rows);
  for (let i = 0; i < rows * cols; i++) {
    const value = flat.data[i];
    const t = Number.isFinite(value) ? (value - lo) / span : 0;
    const idx = Math.max(0, Math.min(255, Math.round(t * 255))) * 3;
    img.data[i * 4] = lut[idx];
    img.data[i * 4 + 1] = lut[idx + 1];
    img.data[i * 4 + 2] = lut[idx + 2];
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return true;
}

export function paintMix(
  canvas: HTMLCanvasElement,
  shape: number[],
  layers: MixLayer[],
  base: FlatArray | null,
  baseWeight: number,
): boolean {
  const [rows, cols] = dims(shape);
  if (rows <= 0 || cols <= 0) return false;
  const ctx = canvas.getContext('2d');
  if (ctx === null) return false;
  canvas.width = cols;
  canvas.height = rows;
  const n = rows * cols;
  const img = ctx.createImageData(cols, rows);

  const baseLo = base?.min ?? 0;
  const baseHi = base?.max ?? 1;
  const baseSpan = baseHi > baseLo ? baseHi - baseLo : 1;

  for (let i = 0; i < n; i++) {
    let r = GROUND[0];
    let g = GROUND[1];
    let b = GROUND[2];
    if (base !== null && baseWeight > 0) {
      const value = base.data[i];
      const t = Number.isFinite(value) ? (value - baseLo) / baseSpan : 0;
      const grey = Math.max(0, Math.min(1, t)) * 255 * baseWeight;
      r += grey;
      g += grey;
      b += grey;
    }
    for (const layer of layers) {
      if (layer.data.length !== n) continue;
      const value = layer.data[i];
      if (!Number.isFinite(value) || value <= 0) continue;
      const t = Math.max(0, Math.min(1, value / (layer.max > 0 ? layer.max : 1)));
      r += layer.rgb[0] * t;
      g += layer.rgb[1] * t;
      b += layer.rgb[2] * t;
    }
    img.data[i * 4] = r > 255 ? 255 : r;
    img.data[i * 4 + 1] = g > 255 ? 255 : g;
    img.data[i * 4 + 2] = b > 255 ? 255 : b;
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return true;
}

export function paintThumb(canvas: HTMLCanvasElement, flat: FlatArray, rgb: Rgb): boolean {
  const [rows, cols] = dims(flat.shape);
  if (rows <= 0 || cols <= 0) return false;
  const ctx = canvas.getContext('2d');
  if (ctx === null) return false;
  canvas.width = cols;
  canvas.height = rows;
  const hi = flat.max ?? 1;
  const span = hi > 0 ? hi : 1;
  const img = ctx.createImageData(cols, rows);
  for (let i = 0; i < rows * cols; i++) {
    const value = flat.data[i];
    const t = Number.isFinite(value) && value > 0 ? Math.min(1, value / span) : 0;
    img.data[i * 4] = GROUND[0] + rgb[0] * t;
    img.data[i * 4 + 1] = GROUND[1] + rgb[1] * t;
    img.data[i * 4 + 2] = GROUND[2] + rgb[2] * t;
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return true;
}

export interface SpectrumBand {
  element: string;
  rgb: Rgb;
  lo: number;
  hi: number;
}

export function paintSpectrum(
  canvas: HTMLCanvasElement,
  energies: number[] | null,
  counts: number[],
  bands: SpectrumBand[],
): boolean {
  const ctx = canvas.getContext('2d');
  if (ctx === null || counts.length === 0) return false;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
  const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (w <= 1 || h <= 1) return false;
  canvas.width = w;
  canvas.height = h;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#0a1016';
  ctx.fillRect(0, 0, w, h);

  const eLo = energies !== null && energies.length > 0 ? energies[0] : 0;
  const eHi =
    energies !== null && energies.length > 0 ? energies[energies.length - 1] : counts.length - 1;
  const eSpan = eHi > eLo ? eHi - eLo : 1;

  let peak = 0;
  for (const value of counts) if (Number.isFinite(value) && value > peak) peak = value;
  if (peak <= 0) peak = 1;

  const xOf = (i: number): number => {
    const energy = energies !== null && i < energies.length ? energies[i] : eLo + (i / counts.length) * eSpan;
    return ((energy - eLo) / eSpan) * w;
  };

  for (const band of bands) {
    const x0 = ((band.lo - eLo) / eSpan) * w;
    const x1 = ((band.hi - eLo) / eSpan) * w;
    if (!Number.isFinite(x0) || !Number.isFinite(x1)) continue;
    ctx.fillStyle = `rgba(${band.rgb[0]}, ${band.rgb[1]}, ${band.rgb[2]}, 0.22)`;
    ctx.fillRect(Math.min(x0, x1), 0, Math.max(1, Math.abs(x1 - x0)), h);
    ctx.fillStyle = `rgba(${band.rgb[0]}, ${band.rgb[1]}, ${band.rgb[2]}, 0.7)`;
    ctx.fillRect(Math.min(x0, x1), 0, 1, h);
    ctx.fillRect(Math.max(x0, x1) - 1, 0, 1, h);
  }

  ctx.beginPath();
  for (let i = 0; i < counts.length; i++) {
    const value = counts[i];
    const y = h - (Number.isFinite(value) ? Math.max(0, value) / peak : 0) * (h - 2) - 1;
    const x = xOf(i);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = 'rgba(220, 232, 244, 0.9)';
  ctx.lineWidth = Math.max(1, dpr);
  ctx.stroke();
  return true;
}
