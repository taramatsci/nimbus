import { useCallback, useRef, useSyncExternalStore } from 'react';
import { HOLDER, SESSION_TOKEN } from './api';
import { levelForAge, type StalenessLevel } from './viewport/staleness';

/**
 * The single client-side store. Every panel is a pure consumer of the event
 * stream: `ws.ts` is the only writer, components only read through
 * `useAppState()`. No per-panel fetching, no state library.
 *
 * `staleness.ts` reads this module back for the 10 Hz age hook, and `api.ts`
 * gives us the tab identity. Both cycles are safe because no side touches the
 * other at module-evaluation time — the threshold lives in one place on
 * purpose: it is a safety constant and the command gate below must never drift
 * from what the viewport shows.
 */

export type TypedArray = Uint8Array | Uint16Array | Int32Array | Float32Array | Float64Array;

export interface FrameMeta {
  frameId: number;
  ts: number;
  dtype: string;
  shape: [number, number];
  pixelSizeM: number | null;
  unit: string;
  dwellUs: number | null;
  magKx: number | null;
  title: string | null;
  info: string | null;
  source: string;
  origin: string | null;
  clientRef: string | null;
  /** Companion arrival time, epoch seconds — companion clock, display only. */
  receivedAt: number;
  /**
   * Browser arrival time, epoch seconds, stamped by `setFrame`.
   *
   * Every age we show the operator is measured from this, never from `ts` or
   * `receivedAt`: those come from other machines, and a kernel clock running a
   * few minutes ahead would otherwise keep a frozen frame looking fresh for
   * exactly as long as the skew. One clock, ours, for anything safety-bearing.
   */
  localArrivedAt: number;
}

export interface Frame {
  meta: FrameMeta;
  data: TypedArray;
}

/** A frame as decoded off the wire: everything but the local arrival stamp. */
export interface IncomingFrame {
  meta: Omit<FrameMeta, 'localArrivedAt'>;
  data: TypedArray;
}

export interface Stage {
  x: number;
  y: number;
  z: number;
  alpha: number;
  beta: number;
}

/** Who can hold the pen. One colour, one meaning, everywhere in the UI. */
export type PenKind = 'web' | 'notebook' | 'claude';

export interface Pen {
  holder: string;
  kind: PenKind;
  reason: string;
  /** epoch seconds */
  since: number;
  /**
   * The claiming tab's session token, echoed back by the companion.
   *
   * `holder` is a human name, not an identity: two browser tabs both call
   * themselves Cedric/web, and without this field each would believe it holds
   * a pen the other actually took. Optional because a companion that predates
   * sessions omits it — see `penMine` in `derive` for the fallback.
   */
  session?: string;
  /**
   * Monotonically increasing per pen transition. Lets a late REST response be
   * recognised as older than the broadcast that already overtook it. Optional
   * for the same reason as `session`.
   */
  rev?: number;
}

export type CommandStatus = 'queued' | 'executing' | 'done' | 'rejected' | 'error';

export interface CommandActor {
  holder: string;
  kind: PenKind;
}

export interface CommandRow {
  id: string;
  /** epoch seconds */
  t: number;
  actor: CommandActor;
  kind: string;
  params: Record<string, unknown>;
  /** the frame the operator was looking at when they issued it */
  frameId: number | null;
  status: CommandStatus;
  ms?: number;
  reason?: string;
  /**
   * `${session}:${n}` — set by this tab when it posts, echoed back on the
   * server's row. It is how a synthetic "outcome unknown" row is recognised as
   * the same command once the server's version of it finally arrives, and how
   * backpressure counts only *our* in-flight commands.
   */
  clientRef?: string;
}

export interface Dose {
  autoStopInSec: number | null;
  beamOn: boolean;
}

export interface Busy {
  command: string;
  cmdId: string | null;
  expectedS: number | null;
  since: number | null;
}

/**
 * Who put a region in the library. One hue each, and never inferred from
 * anything but what the companion recorded at save time.
 */
export type BookmarkProvenance = 'human' | 'llm' | 'sam2';

/** A saved stage pose plus the frame the operator was looking at when they saved it. */
export interface Bookmark {
  id: string;
  name: string;
  /** epoch seconds */
  created: number;
  /** metres */
  x: number;
  y: number;
  z: number;
  /** radians */
  alpha: number;
  beta: number;
  provenance: BookmarkProvenance;
  /** 128px PNG data-uri, or null when the companion had no frame to crop. */
  thumbnail: string | null;
}

/**
 * A restore we have posted and not yet seen an outcome for.
 *
 * Keyed by bookmark so the card the operator clicked is the one that shows the
 * waiting ring. `clientRef` is the join to the audit trail: the row the
 * companion broadcasts carries the same ref, and when it goes terminal the
 * ticket is dropped. `startedAt` bounds the wait — see `RESTORE_MAX_WAIT_S`.
 */
export interface RestoreTicket {
  clientRef: string;
  /** epoch seconds */
  startedAt: number;
}

/** Newest last. The companion keeps the same number and replays it on connect. */
export const COMMAND_RING_CAP = 200;

export type ConsoleTab = 'live' | 'workflows' | 'review';

export type WorkflowKey = 'tilt' | 'point' | 'roi';

export interface DiskStatus {
  path: string;
  freeBytes: number;
  totalBytes: number;
}

export interface AppState {
  /** browser <-> companion WebSocket */
  connection: 'connecting' | 'open' | 'closed';
  /** kernel publisher, as reported by the companion */
  publisher: 'unknown' | 'connected' | 'disconnected';
  /** rolling estimate from frame arrivals, null until 2 frames */
  fps: number | null;
  frame: Frame | null;
  stage: Stage | null;
  stageTs: number | null;

  /** Control arbitration. Exactly one holder or nobody. */
  pen: Pen | null;
  /** derived: this browser holds the pen */
  penMine: boolean;
  /** probed by the kernel; drives greying, never hiding */
  capabilities: Record<string, boolean>;
  dose: Dose;
  busy: Busy | null;
  /** a kernel relay is polling for commands */
  kernelAttached: boolean;
  /** ring, newest last, capped at COMMAND_RING_CAP */
  commands: CommandRow[];
  /** the ROI library, as last broadcast by the companion; newest-first is the server's order */
  bookmarks: Bookmark[];
  /**
   * Whether this companion serves the bookmark routes at all.
   *
   * `null` until we have asked. A companion built before NIMB-23 answers 404,
   * and the panel says so rather than showing an empty library that silently
   * swallows every save.
   */
  bookmarksSupported: boolean | null;
  /** bookmark id -> the restore we are still waiting on for it */
  restoring: Record<string, RestoreTicket>;
  /** derived from the frame age, kept in step with the viewport ladder */
  staleness: StalenessLevel | null;
  /**
   * Is the scope scanning continuously right now?
   *
   * `null` means we have not been told — before the first burst, and after a
   * disconnect. It is deliberately not defaulted to `false`: "paused, beam
   * blanked" is a claim about dose on the sample, and we only make it when the
   * companion has said so. Every consumer treats `null` as "say nothing".
   *
   * When it is `false` the frame is *expected* to age — the viewport reads this
   * to stop shouting about staleness at an operator who paused on purpose. The
   * movement gate below is untouched by it: a paused view is still not a view
   * you may drive against.
   */
  live: boolean | null;
  /**
   * The initial burst after a socket opens has delivered the control state.
   *
   * Between `open` and that burst we know nothing about the pen, the kernel or
   * the capabilities, and the stale values from the previous connection are
   * worse than no values: they would let a tab that no longer holds the pen
   * keep its controls live across a reconnect. Commands stay shut until the
   * companion has told us where we stand.
   */
  synced: boolean;
  /**
   * A pen transition we believe happened but cannot describe.
   *
   * Set when the companion accepts a break-glass but answers with a body we
   * cannot parse. Rather than invent the state we hoped for, we say so and
   * block commanding until a broadcast or a `/api/state` resync replaces the
   * guess with a fact.
   */
  penSyncPending: boolean;
  /**
   * derived: socket open and synced, a kernel is listening, and the pen is ours
   * (this *tab's*, not merely this holder name). Enough to acquire a frame or
   * blank the beam — neither depends on the view being current.
   */
  canAcquire: boolean;
  /**
   * derived: `canAcquire`, plus a frame that exists and is not stale.
   *
   * Anything that moves the microscope needs this. Driving blind — with no
   * frame at all, or against a view older than the stale threshold — is the
   * failure mode this whole console exists to prevent, so "no frame yet" is a
   * blocker in its own right and not a benign initial condition.
   */
  canMove: boolean;

  tab: ConsoleTab;
  /**
   * One fact on purpose: which workflow is selected AND whether its wizard is
   * open (null = the hub). Add a second "wizard open" flag and the two will
   * eventually disagree about what the operator is looking at.
   */
  wf: WorkflowKey | null;
  sampleId: string | null;
  disk: DiskStatus | null;
}

const INITIAL: AppState = {
  connection: 'connecting',
  publisher: 'unknown',
  fps: null,
  frame: null,
  stage: null,
  stageTs: null,
  pen: null,
  penMine: false,
  capabilities: {},
  dose: { autoStopInSec: null, beamOn: false },
  busy: null,
  kernelAttached: false,
  commands: [],
  bookmarks: [],
  bookmarksSupported: null,
  restoring: {},
  staleness: null,
  live: null,
  synced: false,
  penSyncPending: false,
  canAcquire: false,
  canMove: false,
  tab: 'live',
  wf: null,
  sampleId: null,
  disk: null,
};

let state: AppState = INITIAL;
const listeners = new Set<() => void>();

function emit(): void {
  for (const cb of listeners) cb();
}

/**
 * The derived fields are recomputed here rather than in components so every
 * consumer sees the same answer to "may I command the scope right now?".
 *
 * The gate splits in two. Acquiring a frame and blanking the beam do not need a
 * current view — acquiring is precisely how you *escape* a stale view, and
 * blanking is stale-exempt by contract because it only ever removes dose.
 * Everything that moves the microscope needs a frame that exists and is fresh.
 */
function derive(next: AppState): AppState {
  const pen = next.pen;
  next.penMine =
    pen !== null &&
    pen.kind === 'web' &&
    pen.holder === HOLDER &&
    // A companion that knows about sessions tells us which tab holds the pen;
    // one that does not omits the field, and we fall back to trusting the
    // holder name as before. The fallback is the old, weaker guarantee — it is
    // not a licence to skip the check when the field is present.
    (pen.session === SESSION_TOKEN || pen.session == null);

  next.canAcquire =
    next.connection === 'open' &&
    next.synced &&
    !next.penSyncPending &&
    next.kernelAttached &&
    next.penMine;

  next.canMove = next.canAcquire && next.frame !== null && next.staleness !== 'stale';
  return next;
}

function set(patch: Partial<AppState>): void {
  state = derive({ ...state, ...patch });
  emit();
}

export const store = {
  get(): AppState {
    return state;
  },
  subscribe(cb: () => void): () => void {
    listeners.add(cb);
    return () => {
      listeners.delete(cb);
    };
  },
};

export function useAppState(): AppState {
  return useSyncExternalStore(store.subscribe, store.get, store.get);
}

/**
 * Subscribe to a slice instead of the whole store, so frame ticks only
 * re-render components that read frames.
 *
 * The contract is load-bearing and invisible from the signature: a selector
 * must return a primitive or a store-stable reference, never a freshly built
 * object or array — `Object.is` is the only equality used, so a new `{}` per
 * call re-renders on every store write and quietly undoes the optimisation.
 * The cache also keys on state identity, so a selector whose behaviour
 * changes between renders would read a stale value; keep selectors pure.
 */
export function useAppSelector<T>(selector: (state: AppState) => T): T {
  const selectorRef = useRef(selector);
  selectorRef.current = selector;
  const cache = useRef<{ state: AppState; value: T } | null>(null);

  const getSnapshot = useCallback((): T => {
    const current = store.get();
    const cached = cache.current;
    if (cached !== null && cached.state === current) return cached.value;
    const next = selectorRef.current(current);
    if (cached !== null && Object.is(cached.value, next)) {
      cache.current = { state: current, value: cached.value };
      return cached.value;
    }
    cache.current = { state: current, value: next };
    return next;
  }, []);

  return useSyncExternalStore(store.subscribe, getSnapshot, getSnapshot);
}

/* --------------------------------------------------------------- writers --- */

/** Local arrival times (epoch seconds) of the most recent frames, oldest first. */
const FPS_WINDOW = 5;
let arrivals: number[] = [];

function estimateFps(arrivedAt: number): number | null {
  arrivals.push(arrivedAt);
  // Keep at most FPS_WINDOW intervals, i.e. FPS_WINDOW + 1 samples.
  if (arrivals.length > FPS_WINDOW + 1) arrivals = arrivals.slice(-(FPS_WINDOW + 1));
  if (arrivals.length < 2) return null;
  const span = arrivals[arrivals.length - 1] - arrivals[0];
  const intervals = arrivals.length - 1;
  if (!(span > 0)) return null;
  return intervals / span;
}

/**
 * The socket's state — and, for anything but `open`, the invalidation that
 * travels with it.
 *
 * Every fact the companion was maintaining for us — who holds the pen, what the
 * scope can do, whether a kernel is listening, whether the publisher is up — is
 * unverifiable the moment the socket is not open, and a remembered `true` is far
 * more dangerous than an admitted unknown: it would leave the controls live for
 * a tab that may have lost the pen while it was away. So the drop is part of the
 * transition rather than a second call the caller has to remember: there is no
 * reachable state in which the connection is not open and the control facts
 * survive it. `synced` is cleared with them, and the reconnect burst rebuilds
 * the lot. The last *frame* stays on screen: it is labelled with its own age and
 * ages into staleness on its own.
 */
export function setConnection(connection: AppState['connection']): void {
  if (connection === 'open') {
    set({ connection });
    return;
  }
  penRev = null;
  penWsSeen = false;
  // A dropped socket invalidates the rate estimate; the last frame stays
  // visible and ages normally, but we must not claim a live frame rate.
  arrivals = [];
  set({
    connection,
    fps: null,
    publisher: 'unknown',
    pen: null,
    penSyncPending: false,
    synced: false,
    capabilities: {},
    dose: { autoStopInSec: null, beamOn: false },
    busy: null,
    kernelAttached: false,
    // Whether the scope is scanning is a fact only the companion can vouch for,
    // and a remembered `false` would keep telling the operator the beam is
    // blanked while nothing is watching it.
    live: null,
    // We can no longer be told how a restore ended, so stop implying we are
    // watching one. The bookmark *list* survives — it is persisted data the
    // companion owns, not control state, and blanking it would only flash an
    // empty library at the operator on every blip. Whether this companion
    // *serves* the library does not survive: the answer belongs to the
    // connection that gave it, the next sync re-probes, and until it answers
    // "we have not asked" is the honest value.
    restoring: {},
    bookmarksSupported: null,
    // Disk space is the companion's fact; a remembered value would count down
    // confidence we no longer have.
    disk: null,
  });
}

export function setPublisher(publisher: AppState['publisher']): void {
  if (publisher !== 'connected') {
    arrivals = [];
    set({ publisher, fps: null });
    return;
  }
  set({ publisher });
}

export function setFrame(frame: IncomingFrame): void {
  const localArrivedAt = Date.now() / 1000;
  const stamped: Frame = { data: frame.data, meta: { ...frame.meta, localArrivedAt } };
  set({ frame: stamped, fps: estimateFps(localArrivedAt), staleness: 'fresh' });
  startStalenessTicker();
}

export function setStage(stage: Stage, ts: number): void {
  set({ stage, stageTs: ts });
}

/* ------------------------------------------------------------- staleness --- */

/**
 * The viewport ticks the age at 10 Hz for display; the store only needs to know
 * when the *level* changes, so it samples slower and emits nothing while the
 * level holds. Otherwise every panel in the app would re-render four times a
 * second for a value that changes twice a minute.
 *
 * It runs whenever there is a frame to age, and stops when there is not —
 * rather than for the lifetime of the module, which in tests and hot reloads is
 * a timer outliving the page it was started for. Deliberately *not* also gated
 * on having subscribers: a consumer reads its snapshot before it subscribes, so
 * a ticker that waited for the first listener would hand that first render the
 * level it had frozen at. The level this samples gates movement, and 4 Hz on an
 * open console is not a price worth paying to be briefly wrong about it.
 */
const STALENESS_TICK_MS = 250;
let stalenessTimer: ReturnType<typeof setInterval> | null = null;

function stalenessTickerWanted(): boolean {
  return state.frame !== null;
}

function tickStaleness(): void {
  const frame = state.frame;
  if (!frame) return;
  const age = Math.max(0, Date.now() / 1000 - frame.meta.localArrivedAt);
  const level = levelForAge(age);
  if (level !== state.staleness) set({ staleness: level });
}

function stopStalenessTicker(): void {
  if (stalenessTimer === null) return;
  clearInterval(stalenessTimer);
  stalenessTimer = null;
}

function startStalenessTicker(): void {
  if (stalenessTimer !== null || !stalenessTickerWanted()) return;
  tickStaleness();
  stalenessTimer = setInterval(() => {
    if (!stalenessTickerWanted()) {
      stopStalenessTicker();
      return;
    }
    tickStaleness();
  }, STALENESS_TICK_MS);
}

if (import.meta.hot) {
  import.meta.hot.dispose(() => {
    stopStalenessTicker();
  });
}

/* ------------------------------------------------------- command relay --- */

/**
 * Pen ordering.
 *
 * Two channels describe the same pen — the broadcast and the reply to our own
 * POST — and they can arrive in either order. Applying whichever landed last
 * would let a stale REST body reinstate a pen the broadcast had already moved
 * on from, which is the difference between "I hold the pen" and "I am about to
 * drive someone else's experiment".
 *
 * With `rev` present the rule is simply monotonic. Without it we fall back to
 * trusting the socket: once a broadcast has spoken on this connection, REST
 * bodies are only ever confirmation and are never applied.
 */
let penRev: number | null = null;
let penWsSeen = false;

function applyPen(pen: Pen | null, rev: number | undefined): void {
  if (rev !== undefined) penRev = rev;
  // The rev can arrive on the envelope while the pen dict itself omits it
  // (older companions, and some release paths). The break-glass dialog pins
  // `pen.rev` as its consent premise, so the stored pen must carry whichever
  // rev was actually applied — otherwise a release/reclaim by the same holder
  // would leave a stale premise open.
  const stamped = pen !== null && rev !== undefined && pen.rev !== rev ? { ...pen, rev } : pen;
  set({ pen: stamped, penSyncPending: false });
}

/** A broadcast. Authoritative unless a newer rev has already been applied. */
export function applyPenFromWs(pen: Pen | null, rev?: number): void {
  penWsSeen = true;
  if (rev !== undefined && penRev !== null && rev <= penRev) return;
  applyPen(pen, rev);
}

/** A reply to our own POST. Only ever fills the gap before the broadcast. */
export function applyPenFromRest(pen: Pen | null, rev?: number): void {
  if (rev === undefined) {
    if (penWsSeen) return;
  } else if (penRev !== null && rev <= penRev) {
    return;
  }
  applyPen(pen, rev);
}

/** We know a transition happened; we cannot say what it produced. */
export function markPenSyncPending(): void {
  set({ penSyncPending: true });
}

export function setSynced(synced: boolean): void {
  set({ synced });
}

export function setCapabilities(capabilities: Record<string, boolean>): void {
  set({ capabilities });
}

export function setDose(dose: Dose): void {
  set({ dose });
}

export function setBusy(busy: Busy | null): void {
  set({ busy });
}

export function setKernelAttached(attached: boolean): void {
  set({ kernelAttached: attached });
}

export function setTab(tab: ConsoleTab): void {
  if (tab === state.tab) return;
  set({ tab });
}

export function setWorkflow(wf: WorkflowKey | null): void {
  if (wf === state.wf) return;
  set({ wf });
}

export function openWorkflow(wf: WorkflowKey): void {
  set({ wf, tab: 'workflows' });
}

export function setSampleId(sampleId: string | null): void {
  const next = sampleId === null ? null : sampleId.trim() || null;
  if (next === state.sampleId) return;
  set({ sampleId: next });
}

export function setDisk(disk: DiskStatus | null): void {
  const prev = state.disk;
  if (
    disk === prev ||
    (disk !== null &&
      prev !== null &&
      disk.path === prev.path &&
      disk.freeBytes === prev.freeBytes &&
      disk.totalBytes === prev.totalBytes)
  ) {
    return;
  }
  set({ disk });
}

/**
 * Whether the scope is scanning. `null` is the honest answer whenever the
 * companion has not told us — never inferred from frame arrivals, which would
 * make a slow live loop look paused and a just-acquired single frame look live.
 */
export function setLive(live: boolean | null): void {
  if (live === state.live) return;
  set({ live });
}

/* ------------------------------------------------------------ bookmarks --- */

/**
 * The library is a whole-list snapshot on every mutation, exactly like the pen
 * is a whole-pen snapshot: there is no incremental bookmark protocol, so a
 * message that arrives out of order can only ever cost us one refresh, never
 * leave the panel showing a half-applied edit.
 */
export function setBookmarks(bookmarks: Bookmark[]): void {
  set({ bookmarks, bookmarksSupported: true });
}

export function setBookmarksSupported(supported: boolean): void {
  set({ bookmarksSupported: supported });
}

/**
 * How long a card may show the waiting ring with no word from the companion.
 *
 * A restore is a stage move; if the outcome never arrives the honest end state
 * is "we don't know", which is what the audit strip says. The ring is only a
 * progress hint, so it times out rather than spinning forever.
 */
export const RESTORE_MAX_WAIT_S = 60;

export function markRestore(bookmarkId: string, clientRef: string): void {
  // The outcome can beat the mark: the companion may broadcast `done` before
  // our own POST has returned. If the log already has a terminal row for this
  // ref there is nothing left to wait for, and marking would strand the ring.
  const settled = state.commands.some(
    (r) => r.clientRef === clientRef && isTerminal(r.status),
  );
  if (settled) return;

  const restoring = { ...state.restoring, [bookmarkId]: { clientRef, startedAt: Date.now() / 1000 } };
  set({ restoring });
  setTimeout(() => clearRestore(bookmarkId, clientRef), RESTORE_MAX_WAIT_S * 1000);
}

/**
 * Drop a ticket. `clientRef` guards against a late timer clearing the ring of a
 * *newer* restore of the same bookmark.
 */
export function clearRestore(bookmarkId: string, clientRef?: string): void {
  const ticket = state.restoring[bookmarkId];
  if (!ticket) return;
  if (clientRef !== undefined && ticket.clientRef !== clientRef) return;
  const restoring = { ...state.restoring };
  delete restoring[bookmarkId];
  set({ restoring });
}

/** Terminal outcome for `clientRef` — whichever card is waiting on it stops waiting. */
function clearRestoreByRef(clientRef: string): void {
  for (const [id, ticket] of Object.entries(state.restoring)) {
    if (ticket.clientRef === clientRef) {
      clearRestore(id, clientRef);
      return;
    }
  }
}

/**
 * Status only ever moves forward: queued -> executing -> a terminal answer.
 *
 * The companion broadcasts the whole row on every transition, and those
 * broadcasts can be reordered by the network or replayed by the reconnect
 * burst. A `queued` arriving after `done` must not un-finish a command in the
 * audit trail — a log that walks backwards is worse than no log, because the
 * operator reads it to find out what actually happened.
 *
 * The three terminal answers share a rank because none of them precedes
 * another: ordering *between* them is not a rank question at all, it is a
 * first-one-wins question, and `upsertCommand` settles it there. Ranking them
 * against each other would only pick a different arbitrary winner; refusing to
 * rewrite an outcome we have already shown the operator is the honest rule, and
 * it is stable however the network reorders the rows.
 *
 * First-one-wins is a rule about *reported* outcomes, so it binds only rows the
 * companion sent. A synthetic row is this tab's own guess at an outcome it was
 * never told — "outcome unknown" written when a POST came back empty — and the
 * server's answer is the fact that guess was standing in for. It always wins.
 */
const RANK: Record<CommandStatus, number> = {
  queued: 0,
  executing: 1,
  done: 2,
  rejected: 2,
  error: 2,
};

const TERMINAL_RANK = 2;

function isTerminal(status: CommandStatus): boolean {
  return RANK[status] === TERMINAL_RANK;
}

/**
 * Ids evicted from the ring, so a late transition for one of them is dropped
 * instead of resurrecting the row out of chronological order at the bottom of
 * the log. Bounded and FIFO: forgetting the oldest is harmless, they are long
 * gone from the operator's screen.
 */
const EVICTED_CAP = 500;
const evicted = new Set<string>();

function noteEvicted(id: string): void {
  evicted.add(id);
  if (evicted.size > EVICTED_CAP) {
    // Set iteration is insertion-ordered, so this drops the oldest.
    const oldest = evicted.values().next();
    if (!oldest.done) evicted.delete(oldest.value);
  }
}

function isLocal(row: CommandRow): boolean {
  return row.id.startsWith('local_');
}

/**
 * Insert or merge a command row.
 *
 * Identity is the id, except that a server row carrying a `clientRef` we minted
 * supersedes the synthetic row we wrote when the POST gave us no answer: the
 * command turns out to have landed after all, and it must appear once, in its
 * original place in the log, with the outcome the server reports.
 */
export function upsertCommand(row: CommandRow): void {
  if (evicted.has(row.id)) return;

  const commands = state.commands.slice();

  // A server row reclaiming its synthetic placeholder.
  if (row.clientRef && !isLocal(row)) {
    const ghost = commands.findIndex((r) => isLocal(r) && r.clientRef === row.clientRef);
    if (ghost >= 0) {
      const already = commands.findIndex((r) => r.id === row.id);
      commands.splice(ghost, 1);
      // Keep the command where the operator first saw it, unless a row with
      // this id is already filed elsewhere in the log.
      if (already < 0) commands.splice(ghost > commands.length ? commands.length : ghost, 0, row);
    }
  }

  const at = commands.findIndex((r) => r.id === row.id);
  if (at >= 0) {
    const prev = commands[at];
    if (RANK[row.status] < RANK[prev.status]) return; // never regress
    // First reported outcome wins; a synthetic one is not a reported outcome.
    if (row.status !== prev.status && isTerminal(prev.status) && !isLocal(prev)) return;
    // Merge rather than replace: a transition that omits `ms` or `reason` must
    // not erase what an earlier one told us.
    commands[at] = { ...prev, ...row };
  } else {
    commands.push(row);
  }

  if (commands.length > COMMAND_RING_CAP) {
    const dropped = commands.splice(0, commands.length - COMMAND_RING_CAP);
    for (const r of dropped) noteEvicted(r.id);
  }
  set({ commands });

  // A restore stops being "in progress" the moment the log has an outcome for
  // it — done, rejected or the local "outcome unknown" row alike. The audit
  // trail, not the card, is where the operator reads *which* of those it was.
  if (row.clientRef && isTerminal(row.status)) clearRestoreByRef(row.clientRef);
}

/**
 * Has the command posted under this ref reached a terminal outcome?
 *
 * The audit ring is already the one place an outcome lands — over the socket,
 * from the reconnect burst, or as the local row a refused POST writes — so a
 * control that wants to show "still going" asks it rather than keeping a second
 * copy of the truth that could disagree with the log the operator is reading.
 */
export function commandSettled(clientRef: string): boolean {
  return state.commands.some((r) => r.clientRef === clientRef && isTerminal(r.status));
}

/** Never collides, even across tabs sharing nothing but a clock. */
export function localRowId(): string {
  return `local_${randomId()}`;
}

/**
 * A command the companion refused at the door, or whose outcome we never
 * learned. The server may have no row for it, so the audit strip would
 * otherwise stay silent about the click that just did nothing — or, worse,
 * about the click that may well have moved the microscope.
 */
export function pushLocalCommand(
  kind: string,
  params: Record<string, unknown>,
  frameId: number | null,
  status: Extract<CommandStatus, 'rejected' | 'error'>,
  reason: string,
  clientRef?: string,
): void {
  upsertCommand({
    id: localRowId(),
    t: Date.now() / 1000,
    actor: { holder: HOLDER, kind: 'web' },
    kind,
    params,
    frameId,
    status,
    reason,
    ...(clientRef ? { clientRef } : {}),
  });
}

/**
 * How many commands *this tab* has outstanding — the backpressure signal the
 * keyboard throttle reads before dispatching another repeat.
 *
 * With `client_ref` echoed we can count exactly ours. Without it we cannot
 * distinguish our queue from the notebook's, and the safe reading of an
 * ambiguous queue is to count all of it: over-counting pauses a key repeat,
 * under-counting keeps stuffing a queue that is already backed up.
 */
export function pendingFromThisTab(): number {
  const rows = state.commands;
  const pending = (r: CommandRow) => r.status === 'queued' || r.status === 'executing';
  const echoed = rows.some((r) => !isLocal(r) && r.clientRef !== undefined);
  if (!echoed) return rows.filter(pending).length;
  const prefix = `${SESSION_TOKEN}:`;
  return rows.filter((r) => pending(r) && r.clientRef?.startsWith(prefix)).length;
}

/**
 * `crypto.randomUUID` needs a secure context, and the companion is routinely
 * reached over plain http on a lab LAN. Falling back keeps the app from dying
 * at module load on exactly the deployment it was built for.
 */
export function randomId(): string {
  const c = globalThis.crypto as Crypto | undefined;
  if (c && typeof c.randomUUID === 'function') return c.randomUUID();
  if (c && typeof c.getRandomValues === 'function') {
    const bytes = c.getRandomValues(new Uint8Array(16));
    return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
  }
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
}
