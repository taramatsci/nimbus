import { useSyncExternalStore } from 'react';
import {
  edsStore,
  formatMag,
  type RoiPhase,
  type RoiStudyResult,
  type RoiSurveyOutcome,
} from '../../eds';
import { randomId } from '../../store';
import { formatDeg, tomoStore } from '../../tomo';
import { subscribeTeachReview, teachReviewState, teachWaitKey } from './review';

export type JournalTone = 'machine' | 'human' | 'good' | 'bad';

export interface JournalEntry {
  id: string;
  t: number;
  text: string;
  tone: JournalTone;
}

export const JOURNAL_CAP = 60;

let entries: JournalEntry[] = [];
const listeners = new Set<() => void>();

const journalStore = {
  get(): JournalEntry[] {
    return entries;
  },
  subscribe(cb: () => void): () => void {
    listeners.add(cb);
    return () => {
      listeners.delete(cb);
    };
  },
};

export function useJournal(): JournalEntry[] {
  return useSyncExternalStore(journalStore.subscribe, journalStore.get, journalStore.get);
}

function push(text: string, tone: JournalTone): void {
  entries = [{ id: randomId(), t: Date.now() / 1000, text, tone }, ...entries].slice(
    0,
    JOURNAL_CAP,
  );
  for (const cb of listeners) cb();
}

function angle(deg: number | null): string {
  return deg === null ? 'an unreported angle' : formatDeg(deg);
}

let seenTeachPending = false;
let seenTiltPending = false;
let seenTeachStep = '';
let seenTiltStep = '';
let seenTeachResult: unknown = null;
let seenTiltResult: unknown = null;
let seenWait = '';

function scan(): void {
  const tomo = tomoStore.get();

  if (tomo.teachPending && !seenTeachPending) push('teach pass requested', 'machine');
  seenTeachPending = tomo.teachPending;
  if (tomo.pending && !seenTiltPending) push('tilt series requested', 'machine');
  seenTiltPending = tomo.pending;

  const teachRun = tomo.teachRun;
  const teachStep = teachRun === null ? '' : `${teachRun.runId ?? ''}:${teachRun.i}`;
  if (teachStep !== '' && teachStep !== seenTeachStep) {
    push(
      `anchor ${teachRun!.i} of ${teachRun!.n} · tilted to ${angle(teachRun!.alphaDeg)} and settled`,
      'machine',
    );
  }
  seenTeachStep = teachStep;

  const run = tomo.run;
  const tiltStep = run === null ? '' : `${run.runId ?? ''}:${run.i}`;
  if (tiltStep !== '' && tiltStep !== seenTiltStep) {
    push(`tilt ${run!.i} of ${run!.n} · acquiring at ${angle(run!.alphaDeg)}`, 'machine');
  }
  seenTiltStep = tiltStep;

  if (tomo.teachResult !== seenTeachResult) {
    seenTeachResult = tomo.teachResult;
    const result = tomo.teachResult;
    if (result !== null) {
      push(
        `teach pass ${result.status} at anchor ${result.i} of ${result.n}`,
        result.status === 'done' ? 'good' : 'bad',
      );
    }
  }

  if (tomo.result !== seenTiltResult) {
    seenTiltResult = tomo.result;
    const result = tomo.result;
    if (result !== null) {
      push(
        `tilt series ${result.status} at tilt ${result.i} of ${result.n}`,
        result.status === 'done' ? 'good' : 'bad',
      );
    }
  }

  const awaiting = teachReviewState().awaiting;
  const key = awaiting === null ? '' : teachWaitKey(awaiting);
  if (key !== '' && key !== seenWait) {
    push(
      `anchor ${awaiting!.i} of ${awaiting!.n} at ${angle(awaiting!.alphaDeg)} — waiting for you` +
        (awaiting!.attempt > 1 ? ` (attempt ${awaiting!.attempt})` : ''),
      'human',
    );
  }
  seenWait = key;
}

let seenRoiPending = false;
let seenRoiStep = '';
let seenRoiError = '';
let seenRoiResult: RoiStudyResult | null = null;
let seenSurveyStep = '';
let seenSurveyResult: RoiSurveyOutcome | null = null;

function roiText(phase: RoiPhase, i: number, n: number, mag: number | null): string {
  const at = `R${i} of ${n}`;
  if (phase === 'centering') return `${at} · centring at the survey magnification`;
  if (phase === 'awaiting') return `${at} — waiting for you to magnify in`;
  if (phase === 'confirming') return `${at} · confirming at ${formatMag(mag)} automatically`;
  if (phase === 'confirmed') return `${at} · pose recorded at ${formatMag(mag)}`;
  if (phase === 'restoring') return `${at} · restoring the recorded pose`;
  if (phase === 'mapping') return `${at} · mapping`;
  return `${at} · map written`;
}

function scanRoi(): void {
  const eds = edsStore.get();

  const survey = eds.roiSurvey;
  const surveyKey =
    survey === null ? '' : `${eds.roiStudyId ?? ''}:${survey.phase}:${survey.passes}:${survey.gen}`;
  if (surveyKey !== '' && surveyKey !== seenSurveyStep) {
    push(
      survey!.phase === 'surveying'
        ? `dwell survey · pass ${survey!.passes + 1} on R${survey!.i} at ${survey!.surveyDwellS} s/px`
        : `dwell survey · ${survey!.passes} pass${survey!.passes === 1 ? '' : 'es'} on R${survey!.i} — ${survey!.effectiveDwellS ?? survey!.passes * survey!.surveyDwellS} s/px accumulated, waiting for you`,
      survey!.phase === 'surveying' ? 'machine' : 'human',
    );
  }
  seenSurveyStep = surveyKey;

  if (eds.roiSurveyResult !== seenSurveyResult) {
    seenSurveyResult = eds.roiSurveyResult;
    const result = eds.roiSurveyResult;
    if (result !== null) {
      push(
        result.locked
          ? `dwell survey accepted · the batch maps at ${result.edsDwellS} s/px (${result.passes} pass${result.passes === 1 ? '' : 'es'})`
          : `dwell survey skipped after ${result.passes} pass${result.passes === 1 ? '' : 'es'} · the batch maps at ${result.edsDwellS} s/px`,
        'good',
      );
    }
  }

  if (eds.roiPending && !seenRoiPending) push('ROI study requested', 'machine');
  seenRoiPending = eds.roiPending;

  const run = eds.roiRun;
  const key = run === null ? '' : `${eds.roiStudyId ?? ''}:${run.phase}:${run.i}`;
  if (key !== '' && key !== seenRoiStep) {
    const marker = eds.roiMarkers[run!.i - 1] ?? null;
    const mag =
      run!.phase === 'confirming' ? (eds.roiAsk?.mag ?? null) : (marker?.mag ?? null);
    push(
      roiText(run!.phase, run!.i, run!.n, mag),
      run!.phase === 'awaiting' ? 'human' : 'machine',
    );
  }
  seenRoiStep = key;

  const error = eds.roiError ?? '';
  if (error !== '' && error !== seenRoiError) push(`ROI study: ${error}`, 'bad');
  seenRoiError = error;

  if (eds.roiResult !== seenRoiResult) {
    seenRoiResult = eds.roiResult;
    const result = eds.roiResult;
    if (result !== null) {
      const skipped = result.skipped > 0 ? `, ${result.skipped} skipped` : '';
      push(
        `ROI study ${result.status} · ${result.i ?? result.n} of ${result.n} points${skipped}`,
        result.status === 'done' ? 'good' : 'bad',
      );
    }
  }
}

let watching = false;
let unwatch: Array<() => void> = [];

export function watchJournal(): void {
  if (watching) return;
  watching = true;
  scan();
  scanRoi();
  unwatch = [tomoStore.subscribe(scan), subscribeTeachReview(scan), edsStore.subscribe(scanRoi)];
}

export function unwatchJournal(): void {
  for (const off of unwatch) off();
  unwatch = [];
  watching = false;
}

if (import.meta.hot) {
  import.meta.hot.dispose(() => {
    unwatchJournal();
  });
}
