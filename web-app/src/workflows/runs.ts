import { useSyncExternalStore } from 'react';
import { edsStore } from '../eds';
import type { EdsMapResult, PointStudyResult, RoiStudyResult } from '../eds';
import { tomoStore } from '../tomo';
import type { TeachResult, TiltResult } from '../tomo';
import { randomId, type WorkflowKey } from '../store';

export type RunStatus = 'complete' | 'aborted' | 'error';

export interface SessionRun {
  id: string;
  wf: WorkflowKey | null;
  name: string;
  runId: string | null;
  at: number;
  detail: string;
  status: RunStatus;
}

export const SESSION_RUNS_CAP = 24;

let runs: SessionRun[] = [];
const listeners = new Set<() => void>();

function alreadyListed(run: Omit<SessionRun, 'id'>): boolean {
  return runs.some((r) => {
    if (r.name !== run.name) return false;
    // (runId, name) alone is unsafe when runId is null — every null-id EDS map
    // would collapse into one row — so null-vs-null falls back to comparing
    // the visible fields instead.
    if (run.runId !== null || r.runId !== null) return r.runId === run.runId;
    return r.at === run.at && r.detail === run.detail && r.status === run.status;
  });
}

function record(run: Omit<SessionRun, 'id'>): void {
  if (alreadyListed(run)) return;
  runs = [{ id: randomId(), ...run }, ...runs].slice(0, SESSION_RUNS_CAP);
  for (const cb of listeners) cb();
}

const runsStore = {
  get(): SessionRun[] {
    return runs;
  },
  subscribe(cb: () => void): () => void {
    listeners.add(cb);
    return () => {
      listeners.delete(cb);
    };
  },
};

export function useSessionRuns(): SessionRun[] {
  return useSyncExternalStore(runsStore.subscribe, runsStore.get, runsStore.get);
}

export function lastRunFor(key: WorkflowKey, list: SessionRun[]): SessionRun | null {
  return list.find((r) => r.wf === key) ?? null;
}

function tiltStatus(status: 'done' | 'aborted' | 'error'): RunStatus {
  if (status === 'done') return 'complete';
  return status;
}

function pointDetail(study: PointStudyResult): string {
  if (study.status === 'error') {
    return study.reason ?? `${study.i}/${study.n} points — the companion did not say what went wrong`;
  }
  if (study.status === 'aborted') return `${study.i}/${study.n} points`;
  return `${study.n} points`;
}

// The watchers compare result-object identity: each source store keeps a
// single latest-result slot and emits no events, so a new object reference is
// the only edge there is. A cleared slot (null) re-arms the watcher, which is
// why back-to-back runs both record. The seen slots start empty so a result
// that landed before this module was imported is still picked up by the first
// scan; `record` drops a row the list already holds, so an identity edge on a
// result that is logically the same run does not duplicate it.
let seenTilt: TiltResult | null = null;
let seenTeach: TeachResult | null = null;

function scanTomo(): void {
  const s = tomoStore.get();
  if (s.result !== seenTilt) {
    seenTilt = s.result;
    if (s.result !== null) {
      record({
        wf: 'tilt',
        name: 'Tilt series',
        runId: s.result.runId,
        at: s.result.at,
        detail: `${s.result.i}/${s.result.n} tilts`,
        status: tiltStatus(s.result.status),
      });
    }
  }
  if (s.teachResult !== seenTeach) {
    seenTeach = s.teachResult;
    if (s.teachResult !== null) {
      record({
        wf: 'tilt',
        name: 'Tilt series · teach pass',
        runId: s.teachResult.runId,
        at: s.teachResult.at,
        detail: `${s.teachResult.i}/${s.teachResult.n} anchors`,
        status: tiltStatus(s.teachResult.status),
      });
    }
  }
}

let seenMap: EdsMapResult | null = null;
let seenStudy: PointStudyResult | null = null;
let seenRoi: RoiStudyResult | null = null;

function scanEds(): void {
  const s = edsStore.get();
  if (s.map !== seenMap) {
    seenMap = s.map;
    if (s.map !== null) {
      record({
        wf: null,
        name: 'EDS map',
        runId: s.map.runId,
        at: s.map.at,
        detail: `${s.map.scanW} × ${s.map.scanH} map`,
        status: 'complete',
      });
    }
  }
  if (s.study !== seenStudy) {
    seenStudy = s.study;
    if (s.study !== null) {
      record({
        wf: 'point',
        name: 'Point EDS spectra',
        runId: s.study.runId,
        at: s.study.at,
        detail: pointDetail(s.study),
        status: tiltStatus(s.study.status),
      });
    }
  }
  if (s.roiResult !== seenRoi) {
    seenRoi = s.roiResult;
    if (s.roiResult !== null) {
      const done = s.roiResult.i ?? s.roiResult.n;
      const skipped = s.roiResult.skipped > 0 ? ` · ${s.roiResult.skipped} skipped` : '';
      record({
        wf: 'roi',
        name: 'Multi-ROI 2D EDS maps',
        runId: s.roiResult.runIds.filter((r): r is string => r !== null).slice(-1)[0] ?? null,
        at: s.roiResult.at,
        detail: `${done}/${s.roiResult.n} points${skipped}`,
        status: s.roiResult.status === 'done' ? 'complete' : 'aborted',
      });
    }
  }
}

let watching = false;
let unwatch: Array<() => void> = [];

export function watchSessionRuns(): void {
  if (watching) return;
  watching = true;
  unwatch = [tomoStore.subscribe(scanTomo), edsStore.subscribe(scanEds)];
  scanTomo();
  scanEds();
}

export function unwatchSessionRuns(): void {
  for (const off of unwatch) off();
  unwatch = [];
  watching = false;
}

if (import.meta.hot) {
  import.meta.hot.dispose(() => {
    unwatchSessionRuns();
  });
}

export function formatRunTime(at: number): string {
  return new Date(at * 1000).toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
  });
}
