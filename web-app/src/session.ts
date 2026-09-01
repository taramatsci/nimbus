import {
  HOLDER,
  HOLDER_KIND,
  SESSION_TOKEN,
  nextClientRef,
  post,
  resyncState,
  type PostOutcome,
} from './api';
import { applyPenFromRest, pushLocalCommand, setSampleId, store } from './store';
import { penRevOf, toPen } from './ws';

export interface SessionStep {
  kind: string;
  ok: boolean;
  reason?: string;
}

export interface SessionResult {
  ok: boolean;
  reason?: string;
  steps?: SessionStep[];
  sampleId?: string | null;
}

// The end route composes an abort the companion waits on for up to 15 s
// before answering; aborting the request at api.ts's usual 4 s would report
// "outcome unknown" for an end that is about to succeed. 15 s plus margin.
const END_TIMEOUT_MS = 20000;

const STEP_WORDS: Record<string, { done: string; failed: string }> = {
  set_live: { done: 'scanning stopped', failed: 'scanning not stopped' },
  set_blank: { done: 'beam blanked', failed: 'beam not blanked' },
  abort_workflow: { done: 'running workflow aborted', failed: 'workflow not aborted' },
};

function stepWords(step: SessionStep): string {
  const words = STEP_WORDS[step.kind];
  const done = words ? words.done : `${step.kind} done`;
  const failed = words ? words.failed : `${step.kind} refused`;
  if (step.ok) return done;
  return step.reason ? `${failed} — ${step.reason}` : failed;
}

function toSteps(body: Record<string, unknown> | undefined): SessionStep[] {
  const raw = body?.steps;
  if (!Array.isArray(raw)) return [];
  const steps: SessionStep[] = [];
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue;
    const s = item as Record<string, unknown>;
    const kind = typeof s.kind === 'string' ? s.kind : 'unknown';
    const code = typeof s.code === 'number' ? s.code : 0;
    const reason = typeof s.reason === 'string' && s.reason ? s.reason : undefined;
    steps.push({ kind, ok: code === 200, ...(reason ? { reason } : {}) });
  }
  return steps;
}

// A 200 can be partial: on Themis there is no remote blank route, so Pause
// returns success with the scan stopped and the beam NOT blanked. Reporting
// only the HTTP code would tell the operator the beam is off the sample when
// it is not — the sentence built here is what keeps that honest.
function summarise(what: string, steps: SessionStep[]): string | undefined {
  if (steps.length === 0 || steps.every((s) => s.ok)) return undefined;
  return `${what}: ${steps.map(stepWords).join('; ')}.`;
}

// Deliberately mirrors the /api/command body conventions — the session
// endpoints run each composed step through the same submit path server-side.
function sessionBody(clientRef: string): Record<string, unknown> {
  return {
    holder: HOLDER,
    holder_kind: HOLDER_KIND,
    session: SESSION_TOKEN,
    client_ref: clientRef,
    frame_id: store.get().frame?.meta.frameId ?? null,
  };
}

// Only a no-answer writes a local audit row: a clean 409 already produced a
// server-side rejected row, and a second local one would double the trail.
function noteUnknown(kind: string, out: PostOutcome, clientRef: string): void {
  if (!out.noAnswer) return;
  pushLocalCommand(
    kind,
    {},
    store.get().frame?.meta.frameId ?? null,
    'error',
    out.reason ?? 'outcome unknown',
    clientRef,
  );
}

export async function pauseScope(): Promise<SessionResult> {
  const clientRef = nextClientRef();
  const out = await post('/api/session/pause', sessionBody(clientRef));
  const steps = toSteps(out.body);
  if (!out.ok) {
    noteUnknown('pause', out, clientRef);
    const detail = summarise('Pause', steps);
    return {
      ok: false,
      reason: detail ?? out.reason ?? 'pause refused',
      ...(steps.length > 0 ? { steps } : {}),
    };
  }
  const reason = summarise('Pause', steps);
  return { ok: true, steps, ...(reason ? { reason } : {}) };
}

export async function endSession(): Promise<SessionResult> {
  const clientRef = nextClientRef();
  const out = await post('/api/session/end', sessionBody(clientRef), END_TIMEOUT_MS);
  if (!out.ok) {
    noteUnknown('end_session', out, clientRef);
    if (out.noAnswer) void resyncState();
    return { ok: false, reason: out.reason ?? 'session not ended' };
  }

  const body = out.body;
  const pen = toPen(body?.pen);
  // Through applyPenFromRest, not applied directly: if the release broadcast
  // beat this reply, the rev ordering must win over a late REST body.
  applyPenFromRest(pen, penRevOf(body ?? {}, pen));

  const steps = toSteps(body);
  const reason = summarise('End session', steps);
  return { ok: true, steps, sampleId: null, ...(reason ? { reason } : {}) };
}

export async function publishSampleId(sampleId: string | null): Promise<SessionResult> {
  const out = await post('/api/session/sample_id', {
    sample_id: sampleId,
    session: SESSION_TOKEN,
    holder: HOLDER,
    holder_kind: HOLDER_KIND,
  });
  const raw = out.body?.sample_id;
  const current = typeof raw === 'string' ? raw : raw === null ? null : undefined;
  if (!out.ok) {
    return {
      ok: false,
      reason: out.reason ?? 'the companion would not take that sample id',
      ...(current !== undefined ? { sampleId: current } : {}),
    };
  }
  if (current !== undefined) setSampleId(current);
  return { ok: true, ...(current !== undefined ? { sampleId: current } : {}) };
}
