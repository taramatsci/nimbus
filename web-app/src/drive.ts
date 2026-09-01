/**
 * Drive state and the command verbs that act on it.
 *
 * The step preset is UI state — it never leaves the browser — so it lives in
 * its own tiny store next to `windowStore`, and both the drive pad and the
 * keyboard read it from here. Every verb below funnels through `postCommand`,
 * so the pad and the keyboard cannot drift apart in what they actually send.
 *
 * Distances are metres on the wire, without exception. The UI thinks in
 * nanometres and micrometres; the conversion happens once, here.
 */

import { useSyncExternalStore } from 'react';
import { acquisitionParams } from './acquisition';
import { dispatchCommand, nextClientRef, postCommand } from './api';
import { commandSettled, store, type AppState } from './store';
import { STALE_AFTER_S } from './viewport/staleness';

export type StepPreset = 'coarse' | 'medium' | 'fine' | 'custom';

/** The three fixed rungs. `custom` is the fourth stop and carries its own value. */
export type FixedPreset = 'coarse' | 'medium' | 'fine';

export const PRESETS: StepPreset[] = ['coarse', 'medium', 'fine', 'custom'];

interface StepSet {
  /** lateral stage nudge, metres */
  stage: number;
  /** Z nudge, metres */
  z: number;
  /** defocus nudge, metres */
  defocus: number;
}

/**
 * Coarse/medium/fine for the stage are the numbers from the design; Z and
 * defocus scale down from them because a micrometre of Z is a much bigger
 * event than a micrometre of X at these magnifications.
 */
export const STEPS: Record<FixedPreset, StepSet> = {
  coarse: { stage: 2e-6, z: 500e-9, defocus: 200e-9 },
  medium: { stage: 500e-9, z: 100e-9, defocus: 50e-9 },
  fine: { stage: 50e-9, z: 20e-9, defocus: 10e-9 },
};

export const PRESET_LABELS: Record<StepPreset, string> = {
  coarse: 'COARSE',
  medium: 'MEDIUM',
  fine: 'FINE',
  custom: 'CUSTOM',
};

/** The fine corrector has no backlash, so one step suits every preset. */
export const BEAM_STEP_M = 40e-9;

/**
 * The custom step is a *lateral stage* step and nothing else.
 *
 * Nanometres, integer, and bounded: 1 nm is below anything the stage can
 * reliably deliver, and 10 µm is already five coarse steps — a hand-typed
 * 100000 in a field that drives a stage is exactly the accident these bounds
 * exist to stop. Values out of range are clamped on commit rather than
 * rejected, so the operator lands on the limit instead of on nothing.
 */
export const CUSTOM_MIN_NM = 1;
export const CUSTOM_MAX_NM = 10000;
const CUSTOM_DEFAULT_NM = 750;

interface DriveState {
  preset: StepPreset;
  /** lateral stage step used while `preset` is `custom`, nanometres */
  customNm: number;
}

const STORAGE_KEY = 'nimbus.drive';

function isPreset(value: unknown): value is StepPreset {
  return PRESETS.includes(value as StepPreset);
}

/** Clamp into range and drop the fractional part. Null when unusable. */
function cleanCustomNm(value: unknown): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  return Math.round(Math.min(CUSTOM_MAX_NM, Math.max(CUSTOM_MIN_NM, value)));
}

/**
 * Both fields persist, for the same reason the acquisition settings do: they are
 * a working preference, and a reload that silently returns a 50 nm custom step
 * to a 500 nm default is how a stage gets moved ten times too far by someone who
 * did not think to re-read the pad.
 *
 * A *stored* value outside the range is corrupt rather than enthusiastic, so it
 * falls back to the default instead of being clamped — clamping corruption
 * upwards would quietly install the largest step we allow. Note the asymmetry
 * with `setCustomNm`, which clamps what the operator is actively typing.
 */
function load(): DriveState {
  const defaults: DriveState = { preset: 'medium', customNm: CUSTOM_DEFAULT_NM };
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return defaults;
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') return defaults;
    const saved = parsed as Record<string, unknown>;
    const nm = saved.customNm;
    const usable =
      typeof nm === 'number' &&
      Number.isFinite(nm) &&
      nm >= CUSTOM_MIN_NM &&
      nm <= CUSTOM_MAX_NM;
    return {
      preset: isPreset(saved.preset) ? saved.preset : defaults.preset,
      customNm: usable ? (cleanCustomNm(nm) ?? defaults.customNm) : defaults.customNm,
    };
  } catch {
    return defaults;
  }
}

function save(value: DriveState): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(value));
  } catch {
    // Preference not kept. Nothing else changes.
  }
}

let state: DriveState = load();
const listeners = new Set<() => void>();

const driveStore = {
  get(): DriveState {
    return state;
  },
  subscribe(cb: () => void): () => void {
    listeners.add(cb);
    return () => {
      listeners.delete(cb);
    };
  },
};

function set(next: DriveState): void {
  if (next.preset === state.preset && next.customNm === state.customNm) return;
  state = next;
  save(state);
  for (const cb of listeners) cb();
}

export function useDrive(): DriveState {
  return useSyncExternalStore(driveStore.subscribe, driveStore.get, driveStore.get);
}

/**
 * The steps a given preset means right now.
 *
 * `custom` overrides the *lateral stage* step only. Z and defocus keep the
 * medium rung, because a number the operator typed to mean "move the stage this
 * far" says nothing about how far to move Z — and inventing a proportional
 * height change from it would be a physics claim the pad has no business
 * making. Both are labelled with their own values on their own buttons, so
 * nothing here is hidden.
 */
export function stepsFor(preset: StepPreset, customNm: number = state.customNm): StepSet {
  if (preset !== 'custom') return STEPS[preset];
  return { ...STEPS.medium, stage: customNm * 1e-9 };
}

export function currentSteps(): StepSet {
  return stepsFor(state.preset);
}

export function setPreset(preset: StepPreset): void {
  set({ ...state, preset });
}

/**
 * Commit a custom step. Clamps rather than refuses — see `CUSTOM_MIN_NM`.
 * An unusable value leaves the last good one standing, which is what the input
 * reverts its draft to.
 */
export function setCustomNm(nm: number): void {
  const clean = cleanCustomNm(nm);
  if (clean === null) return;
  set({ ...state, customNm: clean });
}

export function currentCustomNm(): number {
  return state.customNm;
}

/** `[` and `]` walk the presets without wrapping past the ends. */
export function cyclePreset(direction: -1 | 1): void {
  const at = PRESETS.indexOf(state.preset);
  const next = PRESETS[Math.min(PRESETS.length - 1, Math.max(0, at + direction))];
  setPreset(next);
}

/* ------------------------------------------------------------ formatting --- */

const MINUS = '−';

/** "2 µm" / "500 nm" / "40 nm" — whichever unit keeps the number readable. */
export function formatStep(metres: number): string {
  const nm = metres * 1e9;
  if (Math.abs(nm) >= 1000) {
    const um = nm / 1000;
    return `${trim(um)} µm`;
  }
  return `${trim(nm)} nm`;
}

/** Split into value and unit for the pad centre, which stacks them. */
export function splitStep(metres: number): { value: string; unit: string } {
  const [value, unit] = formatStep(metres).split(' ');
  return { value, unit };
}

/** "+ 50 nm" / "− 50 nm", with a typographic minus. */
export function signedStep(metres: number, sign: 1 | -1): string {
  return `${sign > 0 ? '+' : MINUS} ${formatStep(metres)}`;
}

function trim(value: number): string {
  const rounded = Math.round(value * 100) / 100;
  return String(rounded);
}

/* ----------------------------------------------------------------- gate --- */

/**
 * Why the *acquire* half of the console is locked — the conditions that have
 * nothing to do with the view: connection, sync, kernel, pen. Null means the
 * operator may acquire a frame or blank the beam.
 *
 * The order is deliberate: the most fundamental reason wins, so fixing it is
 * always the next useful thing to do.
 */
export function acquireGateReason(s: AppState): string | null {
  if (s.canAcquire) return null;
  if (s.connection !== 'open') return 'Disconnected from the companion — reconnecting.';
  if (!s.synced) return 'Syncing with the companion — one moment.';
  if (s.penSyncPending) {
    return 'Pen state unknown — the companion accepted the change but did not describe it. Re-syncing.';
  }
  if (!s.kernelAttached) return 'No kernel attached — run attend() in the notebook.';
  if (!s.penMine) {
    if (!s.pen) return 'Nobody holds the pen — claim it to drive.';
    // A pen in our own name that is not ours means another tab holds it. Say
    // so plainly: "held by Cedric" while you are Cedric reads as a bug.
    if (s.pen.holder === 'Cedric' && s.pen.kind === 'web') {
      return 'The pen is held by another browser tab — release it there, or break glass.';
    }
    return `Pen held by ${s.pen.holder} — ${s.pen.reason || 'no reason given'}.`;
  }
  return 'Controls are unavailable.';
}

/**
 * Why the controls that *move* the microscope are locked. Everything the
 * acquire gate blocks, plus the two view conditions.
 */
// Exported: the Acquire panel's map gate blocks on the same condition and
// must say it in the same words.
export const STALE_VIEW_REASON =
  'View is stale — this is not what the microscope is looking at now. Commands stay blocked until a fresh frame arrives.';

export function gateReason(s: AppState): string | null {
  const base = acquireGateReason(s);
  if (base !== null) return base;
  if (s.frame === null) {
    // Never driven blind. Until a frame has arrived there is nothing to judge a
    // move against, and the way out is the one control that stays live.
    return 'No frame yet — acquire one first.';
  }
  if (s.staleness === 'stale') {
    // The companion applies the same threshold, so a command issued now would
    // be refused anyway. The way out is a fresh frame, which the kernel's live
    // loop produces on its own once it is running again.
    return STALE_VIEW_REASON;
  }
  return null;
}

/** The same fact, short enough for a tooltip on a disabled control. */
export function gateTooltip(s: AppState): string | undefined {
  return gateReason(s) ?? undefined;
}

export function acquireGateTooltip(s: AppState): string | undefined {
  return acquireGateReason(s) ?? undefined;
}

/* ---------------------------------------------------------------- verbs --- */

/**
 * Last line of defence for the gate. The pad makes its buttons unclickable and
 * the keyboard checks before dispatching, but an in-flight repeat or a stale
 * closure must never be able to move the microscope after the pen is gone.
 */
function allowAcquire(): boolean {
  return store.get().canAcquire;
}

/**
 * The moving gate, with the frame age computed *now* rather than read from the
 * store's cached level.
 *
 * `staleness` is sampled on a 250 ms ticker, so between ticks it can still say
 * `aging` for a frame that has just crossed the threshold. That window is small
 * but it sits exactly where it does the most damage: on the last auto-repeat of
 * a held key, dispatching a stage move against a view the operator can no
 * longer vouch for. Age is cheap to compute, so compute it.
 */
function allowMove(): boolean {
  const s = store.get();
  if (!s.canAcquire) return false;
  const frame = s.frame;
  if (!frame) return false;
  const age = Date.now() / 1000 - frame.meta.localArrivedAt;
  if (!Number.isFinite(age)) return false;
  return Math.max(0, age) < STALE_AFTER_S;
}

/** Read by the keyboard so its throttle does not queue work the gate will drop. */
export function canMoveNow(): boolean {
  return allowMove();
}

export function canAcquireNow(): boolean {
  return allowAcquire();
}

/**
 * W/S move +Y/−Y and A/D move −X/+X in *stage* coordinates. The image may be
 * rotated relative to them; the pad says so rather than pretending otherwise.
 */
export function nudgeStage(dxSteps: number, dySteps: number): void {
  if (!allowMove()) return;
  const step = currentSteps().stage;
  void postCommand('move_stage_by', { dx_m: dxSteps * step, dy_m: dySteps * step });
}

export function nudgeZ(sign: 1 | -1): void {
  if (!allowMove()) return;
  void postCommand('move_stage_z', { dz_m: sign * currentSteps().z });
}

export function nudgeDefocus(sign: 1 | -1): void {
  if (!allowMove()) return;
  void postCommand('change_defocus', { delta_m: sign * currentSteps().defocus });
}

export function nudgeBeamShift(dxSteps: number, dySteps: number): void {
  if (!allowMove()) return;
  void postCommand('add_beam_shift', {
    dx_m: dxSteps * BEAM_STEP_M,
    dy_m: dySteps * BEAM_STEP_M,
  });
}

/**
 * The way out of both "no frame yet" and "view is stale", so it is never gated
 * on either.
 *
 * The dwell and scan size ride along on the command. Reading them here rather
 * than taking them from the caller is what keeps the button and the `F` key
 * honest with each other: there is one place the settings are read, and it is
 * the same place the gate is checked. A companion that predates the parameters
 * ignores them and acquires at its own settings, which is safe — the operator
 * gets a frame either way, and the audit row records what was asked for.
 */
export function acquireFrame(): void {
  if (!allowAcquire()) return;
  void postCommand('acquire_frame', acquisitionParams());
}

export function applyScanToLiveView(): void {
  if (!allowAcquire()) return;
  void postCommand('set_scan', acquisitionParams());
}

/**
 * Blanking only ever removes dose from the sample, so the companion exempts it
 * from the staleness veto and so do we: an operator who wants the beam off a
 * stale view must not be told to go and refresh the view first.
 */
export function setBlank(on: boolean): void {
  if (!allowAcquire()) return;
  if (!store.get().capabilities.beam_blank) return;
  void postCommand('set_blank', { on });
}

/* ----------------------------------------------------------- live scan --- */

/**
 * The live toggle we are waiting on, if any.
 *
 * Pausing and resuming are the two slowest-feeling commands in the app: the
 * companion has to stop or start a scan loop before anything on screen changes,
 * and a chip that just sat there would read as a dead click on the one control
 * whose whole job is to say what the beam is doing. The ref is the join to the
 * audit trail — the moment a terminal row for it lands, whatever the outcome,
 * the wait is over.
 *
 * Gated with `allowAcquire`, not `allowMove`: like blanking, this is
 * stale-exempt by contract. Pausing only ever removes dose, and resuming is how
 * an operator gets *out* of a stale view — telling them to go and refresh the
 * view first would be a loop with no exit.
 */
let livePendingRef: string | null = null;
const liveListeners = new Set<() => void>();

const livePendingStore = {
  get(): string | null {
    return livePendingRef;
  },
  subscribe(cb: () => void): () => void {
    liveListeners.add(cb);
    return () => {
      liveListeners.delete(cb);
    };
  },
};

function setLivePending(ref: string | null): void {
  if (ref === livePendingRef) return;
  livePendingRef = ref;
  for (const cb of liveListeners) cb();
}

/**
 * How long the chip may show a pending toggle with no word from the companion.
 * Past that we stop implying we are still waiting; the audit strip is where the
 * operator reads what actually became of it.
 */
const LIVE_MAX_WAIT_S = 30;

/** True when a toggle *this tab* issued has not yet reached an outcome. */
export function useLivePending(): boolean {
  const ref = useSyncExternalStore(
    livePendingStore.subscribe,
    livePendingStore.get,
    livePendingStore.get,
  );
  // Components that read this also read the app store, so the terminal row that
  // settles the ref re-renders them and the pending state clears with it.
  return ref !== null && !commandSettled(ref);
}

/** Ask the companion to start or stop live scanning. */
export function requestLive(on: boolean): void {
  if (!allowAcquire()) return;
  const ref = nextClientRef();
  setLivePending(ref);
  setTimeout(() => {
    if (livePendingRef === ref) setLivePending(null);
  }, LIVE_MAX_WAIT_S * 1000);
  void dispatchCommand('set_live', { on }, ref);
}

/**
 * Flip it. Does nothing while the state is unknown: with no idea whether the
 * beam is on the sample, guessing which way to toggle is guessing about dose.
 */
export function toggleLive(): void {
  const live = store.get().live;
  if (live === null) return;
  requestLive(!live);
}

/** Read by the keyboard, so `Space` is dead rather than silently ignored. */
export function canToggleLiveNow(): boolean {
  return allowAcquire() && store.get().live !== null;
}
