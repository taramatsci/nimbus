/**
 * The REST half of the protocol: everything that *changes* the world goes out
 * over POST, everything that reports it comes back over the WebSocket.
 *
 * Three rules shape this module:
 *
 * - **No optimistic UI.** A successful POST only means the companion queued the
 *   command. The audit row, the status transitions and the stage readout all
 *   arrive over the socket, from the machine that actually did the work.
 * - **A refusal is information, not an exception.** When the companion says no
 *   (pen held elsewhere, stale view, missing capability, no kernel) nothing
 *   throws: the reason is written into the audit strip as a rejected row, in
 *   the same place the operator reads every other outcome.
 * - **Silence is not refusal.** A timeout or a dropped connection tells us
 *   nothing about whether the microscope moved. That case gets its own status
 *   and its own words, and is never dressed up as a clean rejection.
 */

import {
  applyPenFromRest,
  markPenSyncPending,
  markRestore,
  pushLocalCommand,
  randomId,
  setBookmarks,
  setBookmarksSupported,
  setCapabilities,
  setDisk,
  setDose,
  setKernelAttached,
  setLive,
  setSampleId,
  store,
  type BookmarkProvenance,
  type Pen,
  type PenKind,
} from './store';
// `drive.ts` imports the command path from here; taking its gate back is a
// cycle in the module graph but never at evaluation time — both sides are
// function declarations, called only from event handlers. The alternative,
// a second copy of the movement gate, is the thing actually worth avoiding.
import { canMoveNow } from './drive';
import { toBookmarks, toDisk, toPen, toSampleId } from './ws';

/** Single-operator app: identity is fixed and the server does not authenticate. */
export const HOLDER = 'Cedric';
export const HOLDER_KIND: PenKind = 'web';

/**
 * This tab, for as long as this page lives.
 *
 * `holder` is a name, not an identity. Two tabs open on the same console both
 * call themselves Cedric/web, so without this token the second tab would show
 * live controls for a pen the first one holds — and the operator would drive
 * from a window whose gate is lying. The companion echoes it back on the pen it
 * grants; `derive` compares it before believing the pen is ours.
 */
export const SESSION_TOKEN: string = randomId();

/** Enough to notice a wedged companion, short enough not to hide a click. */
const TIMEOUT_MS = 4000;

export interface PostOutcome {
  ok: boolean;
  /** Present when ok is false: a sentence fit to show the operator. */
  reason?: string;
  body?: Record<string, unknown>;
  /**
   * The HTTP status, when there was one. Callers that must tell "this
   * companion has no such route" (404) from "it refused this request" (409)
   * read it; nobody should use it to re-derive a reason — `reason` is already
   * the sentence the operator sees.
   */
  status?: number;
  /**
   * True when we never got an answer at all — timeout, abort, network error.
   *
   * The distinction matters more than anything else in this file: an HTTP
   * refusal means the command definitively did not run, while no answer means
   * it may have run, may be running, or may never have arrived. The two must
   * never be shown to the operator in the same words.
   */
  noAnswer?: boolean;
}

const MAX_RAW_REASON = 200;

/**
 * A refusal body is JSON by contract, but a proxy, a crash page or a truncated
 * response will hand us something else. Read the body exactly once, prefer the
 * structured reason, and otherwise show the operator the raw text rather than a
 * bare status code — a stack trace they can read beats "HTTP 409".
 */
function reasonFrom(body: Record<string, unknown> | null, text: string, status: number): string {
  if (body) {
    if (typeof body.reason === 'string' && body.reason) return body.reason;
    if (typeof body.error === 'string' && body.error) return body.error;
    const heldBy = body.heldBy as Record<string, unknown> | undefined;
    if (heldBy && typeof heldBy.holder === 'string') return `pen held by ${heldBy.holder}`;
  }
  const raw = text.trim();
  if (raw) {
    const clipped = raw.length > MAX_RAW_REASON ? `${raw.slice(0, MAX_RAW_REASON)}…` : raw;
    return `companion refused the request (HTTP ${status}): ${clipped}`;
  }
  return `companion refused the request (HTTP ${status})`;
}

/**
 * One request, one set of rules: bounded by a timeout, body read exactly once,
 * a refusal turned into a sentence rather than an exception, and no answer kept
 * distinct from a "no".
 */
async function request(
  method: string,
  path: string,
  payload?: Record<string, unknown>,
  timeoutMs: number = TIMEOUT_MS,
): Promise<PostOutcome> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(path, {
      method,
      ...(payload !== undefined
        ? { headers: { 'content-type': 'application/json' }, body: JSON.stringify(payload) }
        : {}),
      signal: controller.signal,
    });

    // The body can only be consumed once, so take the text and parse from it.
    let text = '';
    try {
      text = await res.text();
    } catch {
      text = '';
    }
    let body: Record<string, unknown> | null = null;
    try {
      const parsed: unknown = text ? JSON.parse(text) : null;
      if (parsed && typeof parsed === 'object') body = parsed as Record<string, unknown>;
    } catch {
      body = null;
    }

    if (!res.ok) {
      return {
        ok: false,
        status: res.status,
        reason: reasonFrom(body, text, res.status),
        ...(body ? { body } : {}),
      };
    }
    return { ok: true, status: res.status, body: body ?? {} };
  } catch {
    // Whether it aborted on our timeout or the socket died, the honest answer
    // is the same: we do not know what happened at the other end.
    return {
      ok: false,
      noAnswer: true,
      reason: 'no response from companion — outcome unknown, check the audit trail',
    };
  } finally {
    clearTimeout(timer);
  }
}

export function post(
  path: string,
  payload: Record<string, unknown>,
  timeoutMs: number = TIMEOUT_MS,
): Promise<PostOutcome> {
  return request('POST', path, payload, timeoutMs);
}

/* ------------------------------------------------------------------ get --- */

export interface GetOutcome<T> {
  ok: boolean;
  value?: T;
  reason?: string;
  status?: number;
  noAnswer?: boolean;
  aborted?: boolean;
}

export const GET_TIMEOUT_MS = 30000;

export async function getJson<T>(
  path: string,
  signal?: AbortSignal,
  timeoutMs: number = GET_TIMEOUT_MS,
): Promise<GetOutcome<T>> {
  if (signal?.aborted) return { ok: false, aborted: true };
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  const relay = () => controller.abort();
  signal?.addEventListener('abort', relay);
  try {
    const res = await fetch(path, { signal: controller.signal });
    if (signal?.aborted) return { ok: false, aborted: true };
    let text = '';
    try {
      text = await res.text();
    } catch {
      if (signal?.aborted) return { ok: false, aborted: true };
      text = '';
    }
    if (signal?.aborted) return { ok: false, aborted: true };
    let body: Record<string, unknown> | null = null;
    try {
      const parsed: unknown = text ? JSON.parse(text) : null;
      if (parsed && typeof parsed === 'object') body = parsed as Record<string, unknown>;
    } catch {
      body = null;
    }
    if (signal?.aborted) return { ok: false, aborted: true };
    if (!res.ok) {
      return { ok: false, status: res.status, reason: reasonFrom(body, text, res.status) };
    }
    if (body === null) {
      return {
        ok: false,
        status: res.status,
        reason: 'the companion answered, but not with the JSON object this route promises',
      };
    }
    return { ok: true, status: res.status, value: body as T };
  } catch {
    if (signal?.aborted) return { ok: false, aborted: true };
    return {
      ok: false,
      noAnswer: true,
      reason: 'no response from companion — the read did not complete',
    };
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', relay);
  }
}

/* ------------------------------------------------------------- commands --- */

let commandSeq = 0;

/** `${session}:${n}` — unique per tab, per command, and echoed by the server. */
export function nextClientRef(): string {
  commandSeq += 1;
  return `${SESSION_TOKEN}:${commandSeq}`;
}

/**
 * Issue a command against the frame the operator is currently looking at.
 *
 * The frame id is attached here rather than by each caller so that no control
 * can accidentally omit it: it is what lets the companion reject a click made
 * against a view that had already gone stale.
 *
 * `client_ref` is our handle on the command before the server has given it an
 * id. If the POST times out we write a synthetic row under that ref, and when
 * the server's row for the same ref eventually arrives — over the socket, or in
 * the reconnect burst — the store merges the two instead of showing the
 * operator the same command twice with two different outcomes.
 */
export interface CommandDispatch {
  ok: boolean;
  /**
   * The ref this command was posted under, whatever the outcome.
   *
   * Returned so a caller that wants to show progress can join to the audit row
   * the companion will broadcast — the ref is the only identity the command has
   * until the server has given it an id, and it is the same ref the synthetic
   * "outcome unknown" row carries.
   */
  clientRef: string;
}

export async function postCommand(
  kind: string,
  params: Record<string, unknown> = {},
): Promise<boolean> {
  return (await dispatchCommand(kind, params)).ok;
}

/**
 * `postCommand`, for callers that also need the ref. Same path, same rules.
 *
 * A caller that wants to show progress from the click rather than from the
 * response mints the ref first (`nextClientRef`) and passes it in: the POST can
 * take seconds, and the companion's first broadcast for the command can easily
 * beat its own HTTP reply.
 */
export async function dispatchCommand(
  kind: string,
  params: Record<string, unknown> = {},
  ref?: string,
): Promise<CommandDispatch> {
  const frameId = store.get().frame?.meta.frameId ?? null;
  const clientRef = ref ?? nextClientRef();
  const out = await post('/api/command', {
    kind,
    params,
    frame_id: frameId,
    client_ref: clientRef,
    // The pen is session-bound — `claimPen` binds it to this tab — and the
    // companion refuses any command that does not prove it comes from the
    // session holding it. Omitting this made every command 409 with "pen held
    // from another session" against our own pen. It belongs on the body of
    // *every* command, which is why it is set here, in the one place all
    // commands go through, rather than by each caller.
    session: SESSION_TOKEN,
  });
  if (!out.ok) {
    // A refusal is settled and final; no answer is not. `error` rather than
    // `rejected` is what stops the operator concluding "it didn't happen" and
    // pressing again — which, for a stage move, would double the motion.
    pushLocalCommand(
      kind,
      params,
      frameId,
      out.noAnswer ? 'error' : 'rejected',
      out.reason ?? 'rejected',
      clientRef,
    );
    return { ok: false, clientRef };
  }
  return { ok: true, clientRef };
}

/* ------------------------------------------------------------------ pen --- */

function penFrom(body: Record<string, unknown> | undefined): Pen | null {
  if (!body) return null;
  return toPen(body.pen ?? body);
}

function revFrom(body: Record<string, unknown> | undefined, pen: Pen | null): number | undefined {
  if (pen && typeof pen.rev === 'number') return pen.rev;
  const rev = body?.rev;
  return typeof rev === 'number' ? rev : undefined;
}

/**
 * Pen transitions are applied from the response only when the socket has not
 * already spoken (or when the response is demonstrably newer, by `rev`).
 *
 * The operator pressed a button and deserves an answer even if the broadcast is
 * momentarily behind — but a slow REST reply must never reinstate a pen state
 * the socket has already moved past. `applyPenFromRest` owns that rule.
 */
export async function claimPen(reason: string): Promise<boolean> {
  const params = { holder: HOLDER, kind: HOLDER_KIND, reason, session: SESSION_TOKEN };
  const out = await post('/api/pen/claim', params);
  if (!out.ok) {
    pushLocalCommand('claim_pen', { reason }, null, out.noAnswer ? 'error' : 'rejected', out.reason ?? 'claim refused');
    if (out.noAnswer) void resyncState();
    return false;
  }
  const pen = penFrom(out.body);
  if (pen) applyPenFromRest(pen, revFrom(out.body, pen));
  else void resyncState();
  return true;
}

export async function releasePen(): Promise<boolean> {
  const out = await post('/api/pen/release', {
    holder: HOLDER,
    kind: HOLDER_KIND,
    session: SESSION_TOKEN,
  });
  if (!out.ok) {
    pushLocalCommand('release_pen', {}, null, out.noAnswer ? 'error' : 'rejected', out.reason ?? 'release refused');
    if (out.noAnswer) void resyncState();
    return false;
  }
  // Releasing is only ever a transition to "free", and only from our own pen.
  const current = store.get().pen;
  const body = out.body;
  const pen = penFrom(body);
  if (pen) applyPenFromRest(pen, revFrom(body, pen));
  else if (current && current.holder === HOLDER && current.kind === HOLDER_KIND) {
    applyPenFromRest(null, revFrom(body, null));
  }
  return true;
}

/**
 * Force-release plus immediate claim. The companion logs it as a command row.
 *
 * `expected_holder` is the holder the operator was shown in the confirmation
 * modal. It lets a companion that supports it refuse a break-glass whose
 * premise has expired — the pen having moved on between reading the dialog and
 * confirming it — instead of interrupting whoever happens to hold it now. A
 * companion that does not support it ignores the field, which is why the modal
 * also closes itself when the pen changes underneath it.
 */
export async function breakGlass(reason: string, expectedHolder?: string): Promise<boolean> {
  const out = await post('/api/pen/break_glass', {
    holder: HOLDER,
    kind: HOLDER_KIND,
    reason,
    session: SESSION_TOKEN,
    ...(expectedHolder ? { expected_holder: expectedHolder } : {}),
  });
  if (!out.ok) {
    pushLocalCommand('break_glass', { reason }, null, out.noAnswer ? 'error' : 'rejected', out.reason ?? 'break glass failed');
    // We may have taken the pen and not been told. Never assume either way.
    if (out.noAnswer) {
      markPenSyncPending();
      void resyncState();
    }
    return false;
  }

  const pen = penFrom(out.body);
  if (pen) {
    applyPenFromRest(pen, revFrom(out.body, pen));
    return true;
  }

  // Accepted, but the body does not describe the resulting pen. Fabricating the
  // pen we hoped for is the one thing we must not do: it would show a live gate
  // on a scope we may not control. Say we do not know and go and find out.
  markPenSyncPending();
  void resyncState();
  return true;
}

/* ----------------------------------------------------------- bookmarks --- */

/**
 * The ROI library is companion-persisted, so the browser never holds an opinion
 * about it: every mutation is a POST/PATCH/DELETE followed by the companion's
 * own broadcast of the whole list. The re-read after a successful mutation is
 * belt and braces for a companion that answers but does not broadcast — both
 * paths deliver a full snapshot, so they cannot disagree, only repeat.
 */
export interface BookmarkOutcome {
  ok: boolean;
  reason?: string;
  /** The companion has no such route: it predates the bookmark work. */
  unsupported?: boolean;
}

function outcome(out: PostOutcome): BookmarkOutcome {
  if (out.ok) return { ok: true };
  if (out.status === 404) {
    setBookmarksSupported(false);
    return { ok: false, unsupported: true, reason: BOOKMARKS_ABSENT };
  }
  return { ok: false, reason: out.reason ?? 'the companion refused the request' };
}

export const BOOKMARKS_ABSENT = 'bookmarks need the next companion restart';

/**
 * Read the library, and find out whether this companion has one at all.
 *
 * A 404 is a fact about the deployment, not a failure: the panel says the
 * routes are missing and stops offering to save. No answer at all leaves the
 * question open — a timeout must not be read as "the feature does not exist".
 */
export async function fetchBookmarks(): Promise<void> {
  const out = await request('GET', '/api/bookmarks');
  if (!out.ok) {
    if (out.status === 404) setBookmarksSupported(false);
    return;
  }
  const list = toBookmarks(out.body?.bookmarks);
  if (list) setBookmarks(list);
  else setBookmarksSupported(true);
}

export async function saveBookmark(
  name?: string,
  provenance: BookmarkProvenance = 'human',
): Promise<BookmarkOutcome> {
  const out = await post('/api/bookmarks', {
    ...(name ? { name } : {}),
    provenance,
  });
  if (out.ok) void fetchBookmarks();
  return outcome(out);
}

export async function renameBookmark(id: string, name: string): Promise<BookmarkOutcome> {
  const out = await request('PATCH', `/api/bookmarks/${encodeURIComponent(id)}`, { name });
  if (out.ok) void fetchBookmarks();
  return outcome(out);
}

export async function deleteBookmark(id: string): Promise<BookmarkOutcome> {
  const out = await request('DELETE', `/api/bookmarks/${encodeURIComponent(id)}`);
  if (out.ok) void fetchBookmarks();
  return outcome(out);
}

/**
 * Drive to a saved pose.
 *
 * This is a stage move and nothing less, so it goes down the same road as every
 * other move: the movement gate re-checked at dispatch, the ordinary command
 * POST with the frame the operator was looking at, and the outcome read off the
 * audit trail. The companion resolves the id into the full pose before queuing,
 * so the log shows where the scope was actually sent.
 */
export async function restoreBookmark(bookmarkId: string): Promise<boolean> {
  // Last line of defence, exactly as in `drive.ts`: the card is disabled while
  // the gate is shut, but a click already in flight must not outlive the pen.
  if (!canMoveNow()) return false;
  const clientRef = nextClientRef();
  // Marked before the POST so the card shows progress from the click, and so a
  // broadcast that overtakes the HTTP reply still finds a ticket to clear.
  markRestore(bookmarkId, clientRef);
  const { ok } = await dispatchCommand('restore_bookmark', { bookmark_id: bookmarkId }, clientRef);
  return ok;
}

/* -------------------------------------------------------------- resync --- */

/**
 * Whole-world snapshot, used when a response leaves the pen ambiguous.
 *
 * The socket remains the authority: this is applied through the same ordering
 * rules as any other REST answer, so a broadcast that arrives first wins.
 */
export async function resyncState(): Promise<void> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const res = await fetch('/api/state', { signal: controller.signal });
    if (!res.ok) return;
    const parsed: unknown = await res.json();
    if (!parsed || typeof parsed !== 'object') return;
    const body = parsed as Record<string, unknown>;

    const pen = toPen(body.pen);
    applyPenFromRest(pen, revFrom(body, pen));

    const caps = body.capabilities;
    if (caps && typeof caps === 'object') {
      const out: Record<string, boolean> = {};
      for (const [k, v] of Object.entries(caps as Record<string, unknown>)) out[k] = v === true;
      setCapabilities(out);
    }

    const dose = body.dose as Record<string, unknown> | undefined;
    if (dose && typeof dose === 'object') {
      const secs = dose.autoStopInSec ?? dose.auto_stop_in_sec;
      const beamOn = dose.beamOn ?? dose.beam_on;
      setDose({
        autoStopInSec: typeof secs === 'number' ? secs : null,
        beamOn: beamOn === true,
      });
    }

    // Accepted as a bare boolean or as `{on:…}`, and *only* as a boolean: a
    // companion that predates live reporting omits the field entirely, and the
    // unknown state must survive that rather than collapsing to "paused".
    const live = body.live;
    if (typeof live === 'boolean') setLive(live);
    else if (live && typeof live === 'object') {
      const on = (live as Record<string, unknown>).on;
      if (typeof on === 'boolean') setLive(on);
    }

    const kernel = body.kernel as Record<string, unknown> | undefined;
    if (kernel && typeof kernel === 'object') setKernelAttached(kernel.attached === true);

    if ('sample_id' in body || 'sampleId' in body) {
      setSampleId(toSampleId(body.sample_id ?? body.sampleId));
    }
    if ('disk' in body) setDisk(toDisk(body.disk));
  } catch {
    // A failed resync leaves `penSyncPending` set, which is the correct state:
    // still unknown, still not commandable. The socket will settle it.
  } finally {
    clearTimeout(timer);
  }
}
