import { store } from '../../store';
import type { RoiSettings } from '../roi/estimate';

export interface RoiPresetHandoff {
  settings: RoiSettings;
  runId: string;
  token: number;
}

let pending: RoiPresetHandoff | null = null;
let liveToken = 0;
let unwatch: (() => void) | null = null;

function stopWatching(): void {
  if (unwatch === null) return;
  unwatch();
  unwatch = null;
}

export function setRoiPreset(settings: RoiSettings, runId: string): void {
  liveToken += 1;
  pending = { settings, runId, token: liveToken };
  stopWatching();
  unwatch = store.subscribe(() => {
    if (pending === null) {
      stopWatching();
      return;
    }
    if (store.get().wf !== 'roi') clearRoiPreset();
  });
}

export function takeRoiPreset(): RoiPresetHandoff | null {
  const held = pending;
  pending = null;
  stopWatching();
  if (held === null) return null;
  if (held.token !== liveToken) return null;
  return held;
}

export function clearRoiPreset(): void {
  pending = null;
  liveToken += 1;
  stopWatching();
}
