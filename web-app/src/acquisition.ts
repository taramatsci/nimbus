/**
 * Acquisition settings: how the next frame gets taken.
 *
 * Dwell and scan size are the two numbers an operator changes constantly in
 * Velox, so they live here rather than being fixed on the server side. They are
 * pure UI state until an acquire is issued — changing them costs no dose and
 * sends nothing — which is why they stay editable whoever holds the pen. Only
 * the acquire itself is gated.
 *
 * They persist to localStorage because they are a working preference, not a
 * fact about the microscope: coming back to a reloaded tab and finding your
 * 4 µs / 1k setup replaced by the defaults is how a frame gets taken at the
 * wrong dose by accident.
 *
 * Everything here is validated on the way in *and* on the way out of storage.
 * These two numbers end up in a command that puts a beam on a sample, so a
 * corrupted or hand-edited localStorage entry must not be able to ask for a
 * 6000 µs dwell.
 */

import { useSyncExternalStore } from 'react';

/** The backend validates the same bounds; keep them in step. */
export const DWELL_MIN_US = 0.1;
export const DWELL_MAX_US = 64;

export const SCAN_SIZES = [256, 512, 1024, 2048] as const;
export type ScanSize = (typeof SCAN_SIZES)[number];

export const SCAN_SIZE_LABELS: Record<ScanSize, string> = {
  256: '256',
  512: '512',
  1024: '1K',
  2048: '2K',
};

/**
 * The stepper walks this ladder rather than adding a fixed increment: dwell is
 * perceptually logarithmic, and +0.5 µs means something completely different at
 * 0.5 µs than it does at 32 µs. 0.5–16 is the working range from the design;
 * the ends exist so the stepper can still reach the whole allowed range.
 */
const LADDER = [0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64];

export interface Acquisition {
  /** microseconds per pixel */
  dwellUs: number;
  size: ScanSize;
}

const DEFAULTS: Acquisition = { dwellUs: 1, size: 512 };

const STORAGE_KEY = 'nimbus.acquisition';

function isScanSize(value: unknown): value is ScanSize {
  return SCAN_SIZES.includes(value as ScanSize);
}

/** Clamp into range and drop float noise from repeated laddering. */
function cleanDwell(value: unknown): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  const clamped = Math.min(DWELL_MAX_US, Math.max(DWELL_MIN_US, value));
  return Math.round(clamped * 1000) / 1000;
}

/**
 * localStorage throws rather than returning null in a few real situations
 * (Safari private browsing, a locked-down kiosk profile). Losing the preference
 * is a shrug; taking the whole console down with it is not.
 */
function load(): Acquisition {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULTS;
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') return DEFAULTS;
    const saved = parsed as Record<string, unknown>;
    // Note the asymmetry with `setDwellUs`, which clamps: a value the operator
    // is pushing toward a limit should stop at the limit, but a stored value
    // that is out of range is corrupt, and clamping corruption upwards would
    // silently restore the *longest* dwell we allow. Unreadable means default.
    const dwellUs = saved.dwellUs;
    const usable =
      typeof dwellUs === 'number' &&
      Number.isFinite(dwellUs) &&
      dwellUs >= DWELL_MIN_US &&
      dwellUs <= DWELL_MAX_US;
    return {
      dwellUs: usable ? (cleanDwell(dwellUs) ?? DEFAULTS.dwellUs) : DEFAULTS.dwellUs,
      size: isScanSize(saved.size) ? saved.size : DEFAULTS.size,
    };
  } catch {
    return DEFAULTS;
  }
}

function save(value: Acquisition): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(value));
  } catch {
    // Preference not kept. Nothing else changes.
  }
}

let state: Acquisition = load();
const listeners = new Set<() => void>();

const acquisitionStore = {
  get(): Acquisition {
    return state;
  },
  subscribe(cb: () => void): () => void {
    listeners.add(cb);
    return () => {
      listeners.delete(cb);
    };
  },
};

function set(next: Acquisition): void {
  if (next.dwellUs === state.dwellUs && next.size === state.size) return;
  state = next;
  save(state);
  for (const cb of listeners) cb();
}

export function useAcquisition(): Acquisition {
  return useSyncExternalStore(acquisitionStore.subscribe, acquisitionStore.get, acquisitionStore.get);
}

export function currentAcquisition(): Acquisition {
  return state;
}

export function setDwellUs(dwellUs: number): void {
  const clean = cleanDwell(dwellUs);
  if (clean === null) return;
  set({ ...state, dwellUs: clean });
}

/** One rung up or down the ladder from wherever the value currently sits. */
export function stepDwell(direction: 1 | -1): void {
  const current = state.dwellUs;
  const next =
    direction > 0
      ? LADDER.find((v) => v > current + 1e-9)
      : [...LADDER].reverse().find((v) => v < current - 1e-9);
  setDwellUs(next ?? (direction > 0 ? DWELL_MAX_US : DWELL_MIN_US));
}

export function atDwellLimit(direction: 1 | -1): boolean {
  return direction > 0 ? state.dwellUs >= DWELL_MAX_US : state.dwellUs <= DWELL_MIN_US;
}

export function setScanSize(size: ScanSize): void {
  set({ ...state, size });
}

export function applyScanFromKernel(dwellUs: number | null, size: number | null): void {
  const next = { ...state };
  const clean = cleanDwell(dwellUs);
  if (dwellUs !== null && clean !== null && dwellUs >= DWELL_MIN_US && dwellUs <= DWELL_MAX_US) {
    next.dwellUs = clean;
  }
  if (isScanSize(size)) next.size = size;
  set(next);
}

/**
 * The parameters an acquire carries. Snake_case because this is wire shape, and
 * read at dispatch rather than captured in a closure so the frame is taken with
 * what the panel shows *now*.
 */
export function acquisitionParams(): { dwell_us: number; size: number } {
  return { dwell_us: state.dwellUs, size: state.size };
}

/* --------------------------------------------------------------- derived --- */

/** Pixel dwell × pixel count. Ignores flyback, so it is a floor, not a promise. */
export function scanSeconds(acquisition: Acquisition = state): number {
  return acquisition.dwellUs * 1e-6 * acquisition.size * acquisition.size;
}

/**
 * "1.05 s / frame". Minutes once seconds stop being readable — a 2k frame at
 * 64 µs is four and a half minutes of beam on one spot, and "268.44 s" hides
 * that in a way "4:28 min" does not.
 */
export function formatScanTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '—';
  if (seconds >= 60) {
    const minutes = Math.floor(seconds / 60);
    const rest = Math.round(seconds - minutes * 60);
    // 59.6 s must not print as "0:60".
    const carry = rest === 60;
    return `${minutes + (carry ? 1 : 0)}:${String(carry ? 0 : rest).padStart(2, '0')} min / frame`;
  }
  return `${seconds < 10 ? seconds.toFixed(2) : seconds.toFixed(1)} s / frame`;
}

/** "1 µs" / "0.5 µs" — no trailing zeros on a value the operator typed as 2. */
export function formatDwell(dwellUs: number): string {
  const rounded = Math.round(dwellUs * 1000) / 1000;
  return `${rounded}`;
}
