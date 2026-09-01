import { useSyncExternalStore } from 'react';
import { dispatchCommand } from '../../api';
import { acquireGateReason } from '../../drive';
import { store, type AppState } from '../../store';
import { tiltCapable } from '../../tomo';

export type TeachVerdict = 'accept' | 'nudge' | 'refocus' | 'retake' | 'abort';

const VERDICTS: TeachVerdict[] = ['accept', 'nudge', 'refocus', 'retake', 'abort'];

export interface TeachAwaiting {
  i: number;
  n: number;
  alphaDeg: number | null;
  runId: string | null;
  attempt: number;
  focusScore: number | null;
  defocusM: number | null;
  verdicts: TeachVerdict[];
  at: number;
}

interface ReviewState {
  awaiting: TeachAwaiting | null;
  sending: TeachVerdict | null;
  refused: string | null;
}

let state: ReviewState = { awaiting: null, sending: null, refused: null };

// `sending` alone cannot identify a completion: an accept for anchor 2 can
// resolve after the pass has moved to anchor 3 and a second accept is in
// flight, and clearing on verdict name alone would wipe the newer request.
// The wait identity (run:i:attempt) plus the verdict is the join key.
let inFlight: { key: string; verdict: TeachVerdict } | null = null;

const listeners = new Set<() => void>();

const reviewStore = {
  get(): ReviewState {
    return state;
  },
  subscribe(cb: () => void): () => void {
    listeners.add(cb);
    return () => {
      listeners.delete(cb);
    };
  },
};

function set(next: ReviewState): void {
  state = next;
  for (const cb of listeners) cb();
}

export function useTeachReview(): ReviewState {
  return useSyncExternalStore(reviewStore.subscribe, reviewStore.get, reviewStore.get);
}

export function teachReviewState(): ReviewState {
  return state;
}

export function subscribeTeachReview(cb: () => void): () => void {
  return reviewStore.subscribe(cb);
}

export function cleanVerdicts(value: unknown): TeachVerdict[] {
  if (!Array.isArray(value)) return [];
  const out: TeachVerdict[] = [];
  for (const item of value) {
    if (typeof item !== 'string') continue;
    const verdict = item as TeachVerdict;
    if (VERDICTS.includes(verdict) && !out.includes(verdict)) out.push(verdict);
  }
  return out;
}

function sameWait(a: TeachAwaiting, b: TeachAwaiting): boolean {
  return a.runId === b.runId && a.i === b.i && a.attempt === b.attempt;
}

export function teachWaitKey(a: TeachAwaiting): string {
  return `${a.runId ?? ''}:${a.i}:${a.attempt}`;
}

export function setTeachAwaiting(awaiting: TeachAwaiting): void {
  const prev = state.awaiting;
  const repeat = prev !== null && sameWait(prev, awaiting);
  if (!repeat) inFlight = null;
  set({
    awaiting,
    sending: repeat ? state.sending : null,
    refused: repeat ? state.refused : null,
  });
}

export function clearTeachAwaiting(): void {
  inFlight = null;
  if (state.awaiting === null && state.sending === null && state.refused === null) return;
  set({ awaiting: null, sending: null, refused: null });
}

// A lost kernel can never answer the wait, so the card must not outlive it.
// The watch lives here rather than in store.ts because store.ts importing
// this module would be an import cycle; the ws close path clears separately.
let kernelWasAttached = store.get().kernelAttached;
const unwatchKernel = store.subscribe(() => {
  const attached = store.get().kernelAttached;
  if (kernelWasAttached && !attached) clearTeachAwaiting();
  kernelWasAttached = attached;
});

if (import.meta.hot) {
  import.meta.hot.dispose(() => {
    unwatchKernel();
  });
}

// No staleness gate on purpose: teach_review is stale-exempt server-side —
// the live view is off for the whole pass, so the view is stale exactly when
// a verdict matters. Only capability and the basic acquire gates apply.
export function reviewGateReason(s: AppState): string | null {
  if (!tiltCapable(s)) return 'this companion does not report a tilt series capability';
  return acquireGateReason(s);
}

// The audit row's wording is the companion's own refusal sentence — reusing
// it beats paraphrasing a message the operator can also see in the log.
function refusalReason(clientRef: string): string {
  const row = store.get().commands.find((r) => r.clientRef === clientRef);
  return row?.reason ?? 'the companion refused this verdict';
}

function settle(key: string, verdict: TeachVerdict, refused: string | null): void {
  if (inFlight === null || inFlight.key !== key || inFlight.verdict !== verdict) return;
  inFlight = null;
  set({ awaiting: state.awaiting, sending: null, refused });
}

export function sendTeachVerdict(verdict: TeachVerdict, deltaM?: number): void {
  const awaiting = state.awaiting;
  if (awaiting === null) return;
  if (!awaiting.verdicts.includes(verdict)) return;
  if (state.sending !== null) return;
  if (reviewGateReason(store.get()) !== null) return;
  if (verdict === 'nudge' && (typeof deltaM !== 'number' || !Number.isFinite(deltaM))) return;

  const key = teachWaitKey(awaiting);
  inFlight = { key, verdict };
  set({ awaiting, sending: verdict, refused: null });
  void dispatchCommand('teach_review', {
    verdict,
    i: awaiting.i,
    ...(awaiting.runId !== null && awaiting.runId !== '' ? { run_id: awaiting.runId } : {}),
    ...(verdict === 'nudge' ? { delta_m: deltaM } : {}),
  }).then(
    (out) => {
      settle(key, verdict, out.ok ? null : refusalReason(out.clientRef));
    },
    () => {
      settle(key, verdict, 'could not send this verdict — check the audit trail');
    },
  );
}
