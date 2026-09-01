import {
  applyPenFromWs,
  setBookmarks,
  setBusy,
  setCapabilities,
  setConnection,
  setDisk,
  setDose,
  setFrame,
  setKernelAttached,
  setLive,
  setPublisher,
  setSampleId,
  setStage,
  setSynced,
  store,
  upsertCommand,
  type Bookmark,
  type BookmarkProvenance,
  type Busy,
  type CommandRow,
  type DiskStatus,
  type IncomingFrame,
  type Pen,
  type PenKind,
  type TypedArray,
} from './store';
import {
  applyRoiStudy,
  clearRoiWait,
  clearStudyAbort,
  markPointDone,
  pushSpectrum,
  setBlobs,
  setMapDone,
  setMapRunning,
  setStudyDone,
  setStudyFailed,
  setStudyRunning,
  type EdsMapBand,
  type EdsRoi,
  type EdsSpectrum,
  type MapBandStatus,
  type RoiMagMode,
  type RoiPass,
} from './eds';
import {
  setTeachModel,
  setTeachRunning,
  setTeachTerminal,
  setTiltRunning,
  setTiltTerminal,
  type TiltStatus,
} from './tomo';
import { applyScanFromKernel } from './acquisition';
import {
  cleanVerdicts,
  clearTeachAwaiting,
  setTeachAwaiting,
} from './workflows/run/review';

/**
 * The single WebSocket to the companion process.
 *
 * The companion outlives the Jupyter kernel, so publisher loss is routine and is
 * never treated as an error: we keep the last frame, surface the state in the top
 * bar, and re-subscribe automatically. Losing the socket itself is handled the
 * same way, with a capped exponential backoff.
 */

const RECONNECT_MIN_MS = 500;
const RECONNECT_MAX_MS = 5000;

let socket: WebSocket | null = null;
let backoffMs = RECONNECT_MIN_MS;
let retryTimer: ReturnType<typeof setTimeout> | null = null;

type Ctor = new (buffer: ArrayBuffer) => TypedArray;

const DTYPES: Record<string, { ctor: Ctor; bytes: number }> = {
  uint8: { ctor: Uint8Array, bytes: 1 },
  uint16: { ctor: Uint16Array, bytes: 2 },
  int32: { ctor: Int32Array, bytes: 4 },
  float32: { ctor: Float32Array, bytes: 4 },
  float64: { ctor: Float64Array, bytes: 8 },
};

interface RawFrameHeader {
  frame_id: number;
  ts: number;
  dtype: string;
  shape: [number, number];
  pixel_size_m: number | null;
  unit: string;
  dwell_us: number | null;
  mag_kx: number | null;
  title: string | null;
  info: string | null;
  source: string;
  origin?: string | null;
  client_ref?: string | null;
  received_at: number;
}

function toMeta(h: RawFrameHeader): IncomingFrame['meta'] {
  return {
    frameId: h.frame_id,
    ts: h.ts,
    dtype: h.dtype,
    shape: h.shape,
    pixelSizeM: h.pixel_size_m ?? null,
    unit: h.unit,
    dwellUs: h.dwell_us ?? null,
    magKx: h.mag_kx ?? null,
    title: h.title ?? null,
    info: h.info ?? null,
    source: h.source,
    origin: h.origin ?? null,
    clientRef: h.client_ref ?? null,
    receivedAt: h.received_at,
  };
}

/**
 * Binary frame layout: 4-byte little-endian header length, UTF-8 JSON header,
 * then the array's raw C-contiguous bytes.
 */
function decodeFrame(buf: ArrayBuffer): IncomingFrame | null {
  if (buf.byteLength < 4) return null;
  const headerLen = new DataView(buf).getUint32(0, true);
  const bodyStart = 4 + headerLen;
  if (bodyStart > buf.byteLength) return null;

  const headerText = new TextDecoder().decode(new Uint8Array(buf, 4, headerLen));
  const header = JSON.parse(headerText) as RawFrameHeader;

  const spec = DTYPES[header.dtype];
  if (!spec) {
    console.warn('[nimbus] unsupported frame dtype', header.dtype);
    return null;
  }

  const h = Array.isArray(header.shape) ? Number(header.shape[0]) : NaN;
  const w = Array.isArray(header.shape) ? Number(header.shape[1]) : NaN;
  if (!Number.isSafeInteger(h) || !Number.isSafeInteger(w) || h <= 0 || w <= 0) {
    console.warn('[nimbus] invalid frame shape', header.shape);
    return null;
  }

  // The header is variable length, so the array bytes are almost never aligned
  // to the element size. Copy the tail into its own buffer rather than gamble.
  const body = buf.slice(bodyStart);
  const expected = h * w * spec.bytes;
  if (body.byteLength !== expected) {
    console.warn('[nimbus] frame body length mismatch', body.byteLength, 'expected', expected);
    return null;
  }

  const data = new spec.ctor(body);
  return { meta: toMeta(header), data };
}

interface TextMessage {
  type: string;
  [key: string]: unknown;
}

const PEN_KINDS: PenKind[] = ['web', 'notebook', 'claude'];

function asPenKind(value: unknown): PenKind {
  return PEN_KINDS.includes(value as PenKind) ? (value as PenKind) : 'notebook';
}

/**
 * The wire spells the command row's frame reference `frameId`, but the rest of
 * the protocol is snake_case; accept either rather than lose the one field that
 * explains a stale-view rejection.
 */
function pick(o: Record<string, unknown>, camel: string, snake: string): unknown {
  return o[camel] !== undefined ? o[camel] : o[snake];
}

/**
 * `session` and `rev` are optional on the wire: a companion that predates them
 * simply omits them, and the store's fallbacks cover that case. When they are
 * present they are load-bearing — see `derive` and `applyPenFromWs`.
 */
export function toPen(value: unknown): Pen | null {
  if (!value || typeof value !== 'object') return null;
  const p = value as Record<string, unknown>;
  if (typeof p.holder !== 'string') return null;
  const session = p.session;
  const rev = p.rev;
  return {
    holder: p.holder,
    kind: asPenKind(p.kind),
    reason: typeof p.reason === 'string' ? p.reason : '',
    since: typeof p.since === 'number' ? p.since : Date.now() / 1000,
    ...(typeof session === 'string' ? { session } : {}),
    ...(typeof rev === 'number' ? { rev } : {}),
  };
}

/**
 * The rev of a pen *message*, which is carried on the pen itself when present.
 * A release has no pen object, so the companion puts the rev on the envelope;
 * accept it from either place.
 */
export function penRevOf(envelope: Record<string, unknown>, pen: Pen | null): number | undefined {
  if (pen && typeof pen.rev === 'number') return pen.rev;
  const rev = envelope.rev;
  return typeof rev === 'number' ? rev : undefined;
}

function toCommandRow(value: unknown): CommandRow | null {
  if (!value || typeof value !== 'object') return null;
  const r = value as Record<string, unknown>;
  if (typeof r.id !== 'string' || typeof r.kind !== 'string') return null;

  const actorRaw = (r.actor ?? {}) as Record<string, unknown>;
  const frameId = pick(r, 'frameId', 'frame_id');
  const status = r.status;
  const ms = r.ms;
  const reason = r.reason;
  const clientRef = pick(r, 'clientRef', 'client_ref');

  return {
    id: r.id,
    t: typeof r.t === 'number' ? r.t : Date.now() / 1000,
    actor: {
      holder: typeof actorRaw.holder === 'string' ? actorRaw.holder : 'unknown',
      kind: asPenKind(actorRaw.kind),
    },
    kind: r.kind,
    params: r.params && typeof r.params === 'object' ? (r.params as Record<string, unknown>) : {},
    frameId: typeof frameId === 'number' ? frameId : null,
    status:
      status === 'executing' || status === 'done' || status === 'rejected' || status === 'error'
        ? status
        : 'queued',
    ...(typeof ms === 'number' ? { ms } : {}),
    ...(typeof reason === 'string' ? { reason } : {}),
    ...(typeof clientRef === 'string' ? { clientRef } : {}),
  };
}

const PROVENANCES: BookmarkProvenance[] = ['human', 'llm', 'sam2'];

/**
 * A bookmark off the wire.
 *
 * The pose fields are the whole point of the record — a bookmark missing a
 * coordinate is not a bookmark you can restore, so it is dropped rather than
 * defaulted to zero, which would be an instruction to drive to the origin.
 */
export function toBookmark(value: unknown): Bookmark | null {
  if (!value || typeof value !== 'object') return null;
  const b = value as Record<string, unknown>;
  if (typeof b.id !== 'string') return null;

  const pose: Record<string, number> = {};
  for (const axis of ['x', 'y', 'z', 'alpha', 'beta'] as const) {
    const v = b[axis];
    if (typeof v !== 'number' || !Number.isFinite(v)) return null;
    pose[axis] = v;
  }

  const provenance = b.provenance;
  const thumbnail = b.thumbnail;
  return {
    id: b.id,
    name: typeof b.name === 'string' && b.name ? b.name : 'untitled',
    created: typeof b.created === 'number' ? b.created : 0,
    x: pose.x,
    y: pose.y,
    z: pose.z,
    alpha: pose.alpha,
    beta: pose.beta,
    provenance: PROVENANCES.includes(provenance as BookmarkProvenance)
      ? (provenance as BookmarkProvenance)
      : 'human',
    // Only ever a data-uri: a remote URL here would be an unreviewed fetch from
    // whatever the companion was told to store.
    thumbnail: typeof thumbnail === 'string' && thumbnail.startsWith('data:image/') ? thumbnail : null,
  };
}

/** `{type:'bookmarks', bookmarks:[…]}` — always the whole list. */
export function toBookmarks(value: unknown): Bookmark[] | null {
  if (!Array.isArray(value)) return null;
  const out: Bookmark[] = [];
  for (const raw of value) {
    const bookmark = toBookmark(raw);
    if (bookmark) out.push(bookmark);
  }
  return out;
}

function numberOr(value: unknown, fallback: number | null): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function toCounts(value: unknown): number[] | null {
  if (!Array.isArray(value)) return null;
  const out: number[] = [];
  for (const raw of value) {
    const n = Number(raw);
    out.push(Number.isFinite(n) ? n : 0);
  }
  return out;
}

function toRoi(m: Record<string, unknown>): EdsRoi | null {
  const x0 = numberOr(pick(m, 'x0Px', 'x0_px'), null);
  const y0 = numberOr(pick(m, 'y0Px', 'y0_px'), null);
  const x1 = numberOr(pick(m, 'x1Px', 'x1_px'), null);
  const y1 = numberOr(pick(m, 'y1Px', 'y1_px'), null);
  if (x0 === null || y0 === null || x1 === null || y1 === null) return null;
  return { x0, y0, x1, y1 };
}

function toSpectrum(m: Record<string, unknown>): EdsSpectrum | null {
  const counts = toCounts(m.counts);
  if (!counts || counts.length === 0) return null;
  const runId = pick(m, 'runId', 'run_id');
  return {
    runId: typeof runId === 'string' ? runId : null,
    x: numberOr(pick(m, 'xPx', 'x_px'), 0) ?? 0,
    y: numberOr(pick(m, 'yPx', 'y_px'), 0) ?? 0,
    dwellS: numberOr(pick(m, 'edsDwellS', 'eds_dwell_s'), null),
    counts,
    energyStartEv: numberOr(pick(m, 'energyStartEv', 'energy_start_ev'), null),
    energyPerChannelEv: numberOr(pick(m, 'energyPerChannelEv', 'energy_per_channel_ev'), null),
    at: Date.now() / 1000,
  };
}

function toDriftCorrect(m: Record<string, unknown>): boolean | null {
  const raw = pick(m, 'driftCorrect', 'drift_correct');
  return typeof raw === 'boolean' ? raw : null;
}

function toBandStatus(value: unknown): MapBandStatus | null {
  return value === 'corrected' || value === 'settled' || value === 'refused' ? value : null;
}

function toMapBand(m: Record<string, unknown>): EdsMapBand | null {
  const index = numberOr(m.band, null);
  if (index === null || index < 1) return null;
  const note = pick(m, 'driftNote', 'drift_note');
  return {
    index: Math.round(index),
    status: toBandStatus(pick(m, 'bandStatus', 'band_status')),
    dxNm: numberOr(pick(m, 'driftDxNm', 'drift_dx_nm'), null),
    dyNm: numberOr(pick(m, 'driftDyNm', 'drift_dy_nm'), null),
    appliedTotalNm: numberOr(pick(m, 'appliedTotalNm', 'applied_total_nm'), null),
    note: typeof note === 'string' ? note : null,
  };
}

function handleEdsMap(m: Record<string, unknown>): void {
  const scanW = numberOr(pick(m, 'scanW', 'scan_w'), null);
  const scanH = numberOr(pick(m, 'scanH', 'scan_h'), null);
  if (scanW === null || scanH === null || scanW <= 0 || scanH <= 0) return;

  if (m.status === 'running') {
    setMapRunning({
      scanW: Math.round(scanW),
      scanH: Math.round(scanH),
      etaS: numberOr(pick(m, 'etaS', 'eta_s'), null),
      driftCorrect: toDriftCorrect(m),
      band: toMapBand(m),
    });
    return;
  }
  if (m.status !== 'done') return;

  const counts = toCounts(pick(m, 'totalCounts', 'total_counts'));
  if (!counts || counts.length < scanW * scanH) return;
  const runId = pick(m, 'runId', 'run_id');
  setMapDone({
    runId: typeof runId === 'string' ? runId : null,
    scanW: Math.round(scanW),
    scanH: Math.round(scanH),
    totalCounts: counts,
    roi: toRoi(m),
    driftCorrect: toDriftCorrect(m) === true,
    bands: numberOr(m.bands, null),
    corrections: numberOr(m.corrections, null),
    at: Date.now() / 1000,
  });
}

function handleBlobs(m: Record<string, unknown>): void {
  if (m.status !== 'done') return;
  const xs = toCounts(pick(m, 'xPx', 'x_px'));
  const ys = toCounts(pick(m, 'yPx', 'y_px'));
  const rs = toCounts(pick(m, 'rPx', 'r_px'));
  if (!xs || !ys || !rs) return;
  if (xs.length !== ys.length || xs.length !== rs.length) return;
  setBlobs(xs.map((x, i) => ({ x, y: ys[i], r: rs[i] })));
}

function handlePointStudy(m: Record<string, unknown>): void {
  const n = numberOr(m.n, null);
  const i = numberOr(m.i, null);
  if (n === null || i === null || n <= 0 || i < 0) return;
  const runIdRaw = pick(m, 'runId', 'run_id');
  const runId = typeof runIdRaw === 'string' ? runIdRaw : null;

  if (m.status === 'running') {
    setStudyRunning({
      i: Math.round(i),
      n: Math.round(n),
      etaS: numberOr(pick(m, 'etaS', 'eta_s'), null),
      runId,
      startedAt: Date.now() / 1000,
    });
    const x = numberOr(pick(m, 'xPx', 'x_px'), null);
    const y = numberOr(pick(m, 'yPx', 'y_px'), null);
    if (x !== null && y !== null) markPointDone(x, y);
    return;
  }
  if (m.status === 'error') {
    setStudyFailed();
    return;
  }
  // `aborted` is terminal exactly like `done`: the study stopped between
  // points, the partial run is archived, and i/x_px/y_px/total_counts arrive
  // trimmed to the spectra that were actually collected.
  if (m.status !== 'done' && m.status !== 'aborted') return;
  const total = Math.round(n);
  const collected = Math.round(i);
  const counts = toCounts(pick(m, 'totalCounts', 'total_counts'));
  // The terminal is what the run row and the point flags are built from, so an
  // incoherent one is a failure to report rather than a result to display.
  // `?? []` would have made a missing array look exactly like the empty one a
  // genuine i=0 abort sends, which is the difference between "nothing was
  // collected" and "we were not told what was".
  if (collected > total) {
    setStudyFailed({
      runId,
      reason: `the companion reported ${collected} spectra collected out of ${total} points`,
      i: total,
      n: total,
    });
    return;
  }
  if (collected > 0 && (counts === null || counts.length !== collected)) {
    setStudyFailed({
      runId,
      reason:
        counts === null
          ? `${collected}/${total} points collected, but the companion sent no spectrum totals`
          : `${collected}/${total} points collected, but the companion sent ${counts.length} spectrum total${counts.length === 1 ? '' : 's'}`,
      i: collected,
      n: total,
    });
    return;
  }
  setStudyDone({
    runId,
    status: m.status === 'aborted' ? 'aborted' : 'done',
    reason: null,
    i: collected,
    n: total,
    totalCounts: counts ?? [],
    at: Date.now() / 1000,
  });
}

function toRunIds(value: unknown): (string | null)[] {
  if (!Array.isArray(value)) return [];
  return value.map((raw) => (typeof raw === 'string' && raw ? raw : null));
}

/* A roi_study message without a valid pass is a protocol violation, not a
   legacy backend — the backend always sends it; drop, as for a missing
   study id. */
function toSurveyRunIds(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.filter((raw): raw is string => typeof raw === 'string' && raw !== '');
}

function toRoiPass(value: unknown): RoiPass | null {
  return value === 'setup' || value === 'acquire' ? value : null;
}

function toRoiMagMode(value: unknown): RoiMagMode | null {
  return value === 'ask_every' || value === 'ask_once' ? value : null;
}

function toRoiMagRestores(value: unknown): boolean | null {
  return typeof value === 'boolean' ? value : null;
}

function toRoiMagModes(value: unknown): RoiMagMode[] {
  if (!Array.isArray(value)) return [];
  const out: RoiMagMode[] = [];
  for (const item of value) {
    const mode = toRoiMagMode(item);
    if (mode !== null && !out.includes(mode)) out.push(mode);
  }
  return out;
}

/**
 * May a workflow put a wait on screen right now?
 *
 * Kernel liveness and workflow states reach us on different paths — the relay's
 * polls, watched by the companion's own timeout, versus the publisher stream —
 * so nothing orders them against each other. A wait that arrives after the
 * kernel is gone is therefore not evidence the kernel is back; it is a message
 * that outlived its sender, and adopting it would put Continue and Skip in front
 * of the operator for a run with nothing left to answer them. A wait may only be
 * established while somebody is attached to answer it. The reconnect burst is
 * safe by construction: the companion queues its `kernel` message ahead of the
 * cached workflow state.
 */
function kernelCanAnswer(): boolean {
  return store.get().kernelAttached;
}

function handleRoiStudy(m: Record<string, unknown>): void {
  const status = m.status;
  const studyRaw = m.study;
  const study = typeof studyRaw === 'string' && studyRaw ? studyRaw : null;
  if (study === null) return;
  const pass = toRoiPass(m.pass);
  if (pass === null) return;
  const n = numberOr(m.n, null);
  if (n === null || n <= 0) return;
  const total = Math.round(n);
  const runIdRaw = pick(m, 'runId', 'run_id');
  const runId = typeof runIdRaw === 'string' ? runIdRaw : null;

  if (status === 'done') {
    const skipped = numberOr(m.skipped, 0) ?? 0;
    applyRoiStudy({
      kind: 'done',
      study,
      pass,
      n: total,
      runIds: toRunIds(pick(m, 'runIds', 'run_ids')),
      skipped: Math.round(skipped),
      surveyRunIds: toSurveyRunIds(pick(m, 'surveyRunIds', 'survey_run_ids')),
      surveyDwellS: numberOr(pick(m, 'surveyDwellS', 'survey_dwell_s'), null),
      edsDwellS: numberOr(pick(m, 'edsDwellS', 'eds_dwell_s'), null),
      lockedDwellS: numberOr(pick(m, 'lockedDwellS', 'locked_dwell_s'), null),
    });
    return;
  }

  const i = numberOr(m.i, null);
  if (i === null || i < 1) return;
  const index = Math.round(i);

  if (status === 'centering') {
    applyRoiStudy({ kind: 'centering', study, pass, i: index, n: total });
    return;
  }
  if (status === 'awaiting') {
    if (!kernelCanAnswer()) return;
    applyRoiStudy({
      kind: 'awaiting',
      study,
      pass,
      i: index,
      n: total,
      scanW: numberOr(pick(m, 'scanW', 'scan_w'), null),
      scanH: numberOr(pick(m, 'scanH', 'scan_h'), null),
      dwellS: numberOr(pick(m, 'edsDwellS', 'eds_dwell_s'), null),
      x: numberOr(pick(m, 'xPx', 'x_px'), null),
      y: numberOr(pick(m, 'yPx', 'y_px'), null),
      mag: numberOr(m.mag, null),
      referenceMag: numberOr(pick(m, 'referenceMag', 'reference_mag'), null),
      magMode: toRoiMagMode(pick(m, 'magMode', 'mag_mode')),
      magModes: toRoiMagModes(pick(m, 'magModes', 'mag_modes')),
      magRestores: toRoiMagRestores(pick(m, 'magRestores', 'mag_restores')),
    });
    return;
  }
  if (status === 'confirming') {
    if (!kernelCanAnswer()) return;
    applyRoiStudy({
      kind: 'confirming',
      study,
      pass,
      i: index,
      n: total,
      mag: numberOr(m.mag, null),
      magMode: toRoiMagMode(pick(m, 'magMode', 'mag_mode')),
    });
    return;
  }
  if (status === 'confirmed') {
    applyRoiStudy({
      kind: 'confirmed',
      study,
      pass,
      i: index,
      n: total,
      mag: numberOr(m.mag, null),
    });
    return;
  }
  if (status === 'surveying') {
    applyRoiStudy({
      kind: 'surveying',
      study,
      pass,
      i: index,
      n: total,
      runId,
      passes: Math.max(0, Math.round(numberOr(m.passes, 0) ?? 0)),
      surveyDwellS: numberOr(pick(m, 'surveyDwellS', 'survey_dwell_s'), null),
    });
    return;
  }
  if (status === 'dwell_survey') {
    if (!kernelCanAnswer()) return;
    applyRoiStudy({
      kind: 'dwell_survey',
      study,
      pass,
      i: index,
      n: total,
      passes: Math.max(0, Math.round(numberOr(m.passes, 0) ?? 0)),
      surveyDwellS: numberOr(pick(m, 'surveyDwellS', 'survey_dwell_s'), null),
      effectiveDwellS: numberOr(pick(m, 'effectiveDwellS', 'effective_dwell_s'), null),
      nextDwellS: numberOr(pick(m, 'nextDwellS', 'next_dwell_s'), null),
      maxPasses: numberOr(pick(m, 'maxPasses', 'max_passes'), null),
      runIds: toSurveyRunIds(pick(m, 'runIds', 'run_ids')),
    });
    return;
  }
  if (status === 'surveyed') {
    applyRoiStudy({
      kind: 'surveyed',
      study,
      pass,
      i: index,
      n: total,
      passes: Math.max(0, Math.round(numberOr(m.passes, 0) ?? 0)),
      runIds: toSurveyRunIds(pick(m, 'runIds', 'run_ids')),
      surveyDwellS: numberOr(pick(m, 'surveyDwellS', 'survey_dwell_s'), null),
      edsDwellS: numberOr(pick(m, 'edsDwellS', 'eds_dwell_s'), null),
      locked: m.locked === true,
    });
    return;
  }
  if (status === 'restoring') {
    applyRoiStudy({ kind: 'restoring', study, pass, i: index, n: total });
    return;
  }
  if (status === 'mapping') {
    applyRoiStudy({ kind: 'mapping', study, pass, i: index, n: total, runId });
    return;
  }
  if (status === 'mapped') {
    applyRoiStudy({ kind: 'mapped', study, pass, i: index, n: total, runId });
    return;
  }
  if (status === 'aborted') {
    applyRoiStudy({ kind: 'aborted', study, pass, i: index, n: total });
    return;
  }
  if (status === 'error') {
    const reason = m.reason;
    applyRoiStudy({
      kind: 'error',
      study,
      pass,
      i: index,
      n: total,
      reason: typeof reason === 'string' && reason ? reason : 'the companion reported an error',
    });
  }
}

const TILT_TERMINALS: TiltStatus[] = ['done', 'aborted', 'error'];

function handleTiltSeries(m: Record<string, unknown>): void {
  const n = numberOr(m.n, null);
  const i = numberOr(m.i, null);
  if (n === null || i === null || n <= 0 || i < 0) return;
  const runIdRaw = pick(m, 'runId', 'run_id');
  const runId = typeof runIdRaw === 'string' ? runIdRaw : null;
  const status = m.status;

  if (status === 'running') {
    setTiltRunning({
      i: Math.round(i),
      n: Math.round(n),
      alphaDeg: numberOr(pick(m, 'alphaDeg', 'alpha_deg'), null),
      runId,
      startedAt: Date.now() / 1000,
    });
    return;
  }
  if (!TILT_TERMINALS.includes(status as TiltStatus)) return;
  setTiltTerminal({
    status: status as TiltStatus,
    i: Math.round(i),
    n: Math.round(n),
    runId,
    at: Date.now() / 1000,
  });
}

function handleTeach(m: Record<string, unknown>): void {
  const status = m.status;
  const runIdRaw = pick(m, 'runId', 'run_id');
  const runId = typeof runIdRaw === 'string' ? runIdRaw : null;

  if (status === 'awaiting') {
    const n = numberOr(m.n, null);
    const i = numberOr(m.i, null);
    const verdicts = cleanVerdicts(m.verdicts);
    // An unparseable awaiting — or one no kernel is left to answer, see
    // `kernelCanAnswer` — clears rather than returns: leaving the previous
    // wait's card up would offer actionable controls for an anchor the pass
    // may no longer be on.
    if (
      !kernelCanAnswer() ||
      n === null ||
      i === null ||
      n <= 0 ||
      i < 0 ||
      verdicts.length === 0
    ) {
      clearTeachAwaiting();
      return;
    }
    setTeachAwaiting({
      i: Math.round(i),
      n: Math.round(n),
      alphaDeg: numberOr(pick(m, 'alphaDeg', 'alpha_deg'), null),
      runId,
      attempt: Math.round(numberOr(m.attempt, 1) ?? 1),
      focusScore: numberOr(pick(m, 'focusScore', 'focus_score'), null),
      defocusM: numberOr(pick(m, 'defocusM', 'defocus_m'), null),
      verdicts,
      at: Date.now() / 1000,
    });
    return;
  }

  clearTeachAwaiting();

  const n = numberOr(m.n, null);
  const i = numberOr(m.i, null);
  if (n === null || i === null || n <= 0 || i < 0) return;

  if (status === 'running') {
    setTeachRunning({
      i: Math.round(i),
      n: Math.round(n),
      alphaDeg: numberOr(pick(m, 'alphaDeg', 'alpha_deg'), null),
      runId,
      startedAt: Date.now() / 1000,
    });
    return;
  }
  if (!TILT_TERMINALS.includes(status as TiltStatus)) return;
  setTeachTerminal({
    status: status as TiltStatus,
    i: Math.round(i),
    n: Math.round(n),
    runId,
    at: Date.now() / 1000,
  });
}

function handleTeachModel(m: Record<string, unknown>): void {
  const nAnchors = numberOr(pick(m, 'nAnchors', 'n_anchors'), null);
  const alphaMinDeg = numberOr(pick(m, 'alphaMinDeg', 'alpha_min_deg'), null);
  const alphaMaxDeg = numberOr(pick(m, 'alphaMaxDeg', 'alpha_max_deg'), null);
  const taughtAt = numberOr(pick(m, 'taughtAt', 'taught_at'), null);
  if (nAnchors === null || alphaMinDeg === null || alphaMaxDeg === null) return;
  if (taughtAt === null) return;
  const runIdRaw = pick(m, 'runId', 'run_id');
  setTeachModel({
    runId: typeof runIdRaw === 'string' ? runIdRaw : null,
    nAnchors: Math.round(nAnchors),
    alphaMinDeg,
    alphaMaxDeg,
    direction: m.direction === 'down' ? 'down' : 'up',
    taughtAt,
    magKx: numberOr(pick(m, 'magKx', 'mag_kx'), null),
  });
}

function handleScan(m: Record<string, unknown>): void {
  applyScanFromKernel(
    numberOr(pick(m, 'dwellUs', 'dwell_us'), null),
    numberOr(m.size, null),
  );
}

function toBusy(value: unknown): Busy | null {
  if (!value || typeof value !== 'object') return null;
  const m = value as Record<string, unknown>;
  const command = m.command;
  if (typeof command !== 'string' || !command) return null;
  const cmdId = pick(m, 'cmdId', 'cmd_id');
  return {
    command,
    cmdId: typeof cmdId === 'string' ? cmdId : null,
    expectedS: numberOr(pick(m, 'expectedS', 'expected_s'), null),
    since: numberOr(m.since, null),
  };
}

// A non-string reads as "not set", not "leave it alone": the sample message is
// authoritative companion truth, and null is a real state (cleared) the UI
// must follow.
export function toSampleId(value: unknown): string | null {
  return typeof value === 'string' ? value : null;
}

// A disk object missing any field collapses to null rather than a guess: the
// status bar's "—" is honest, a fabricated zero would read as a full disk.
export function toDisk(value: unknown): DiskStatus | null {
  if (!value || typeof value !== 'object') return null;
  const d = value as Record<string, unknown>;
  const path = d.path;
  const free = numberOr(pick(d, 'freeBytes', 'free_bytes'), null);
  const total = numberOr(pick(d, 'totalBytes', 'total_bytes'), null);
  if (typeof path !== 'string' || free === null || total === null) return null;
  return { path, freeBytes: free, totalBytes: total };
}

function handleWorkflowState(tag: string, m: Record<string, unknown>): boolean {
  if (tag === 'eds_spectrum') {
    const spectrum = toSpectrum(m);
    if (spectrum) pushSpectrum(spectrum);
    return true;
  }
  if (tag === 'eds_map') {
    handleEdsMap(m);
    return true;
  }
  if (tag === 'blobs') {
    handleBlobs(m);
    return true;
  }
  if (tag === 'point_study') {
    handlePointStudy(m);
    return true;
  }
  if (tag === 'roi_study') {
    handleRoiStudy(m);
    return true;
  }
  if (tag === 'tilt_series') {
    handleTiltSeries(m);
    return true;
  }
  if (tag === 'teach') {
    handleTeach(m);
    return true;
  }
  if (tag === 'teach_model') {
    handleTeachModel(m);
    return true;
  }
  if (tag === 'scan') {
    handleScan(m);
    return true;
  }
  return false;
}

function handleText(raw: string): void {
  let msg: TextMessage;
  try {
    msg = JSON.parse(raw) as TextMessage;
  } catch {
    console.warn('[nimbus] unparseable text message');
    return;
  }

  // EDS and workflow messages ride the state topic ({type:'state',
  // kind:'eds_spectrum'}), but the wire contract was speced as a bare kind —
  // accept both until the backend settles on one, then drop the fallback.
  const tag = typeof msg.type === 'string' && msg.type ? msg.type : (msg.kind as string) ?? '';
  if (handleWorkflowState(tag, msg)) return;

  switch (tag) {
    case 'hello':
      // { type: 'hello', mode: 'mirror' } — only mirror mode exists in v1.
      break;
    case 'publisher': {
      const status = msg.status as string | undefined;
      setPublisher(status === 'connected' ? 'connected' : 'disconnected');
      break;
    }
    case 'state': {
      const kind = msg.kind as string | undefined;
      if (kind && handleWorkflowState(kind, msg)) break;
      if (kind === 'stage' && msg.stage) {
        const s = msg.stage as Record<string, number>;
        setStage(
          { x: s.x, y: s.y, z: s.z, alpha: s.alpha, beta: s.beta },
          typeof msg.ts === 'number' ? msg.ts : Date.now() / 1000,
        );
      }
      break;
    }
    case 'pen': {
      const pen = toPen(msg.pen);
      applyPenFromWs(pen, penRevOf(msg, pen));
      break;
    }
    case 'command': {
      const row = toCommandRow(msg.row);
      if (row) upsertCommand(row);
      break;
    }
    case 'bookmarks': {
      const list = toBookmarks(msg.bookmarks);
      if (list) setBookmarks(list);
      break;
    }
    case 'capabilities': {
      const caps = msg.capabilities;
      if (caps && typeof caps === 'object') {
        const out: Record<string, boolean> = {};
        for (const [k, v] of Object.entries(caps as Record<string, unknown>)) out[k] = v === true;
        setCapabilities(out);
      }
      break;
    }
    case 'dose': {
      const secs = pick(msg, 'autoStopInSec', 'auto_stop_in_sec');
      const beamOn = pick(msg, 'beamOn', 'beam_on');
      setDose({
        autoStopInSec: typeof secs === 'number' ? secs : null,
        beamOn: beamOn === true,
      });
      break;
    }
    case 'busy': {
      setBusy(toBusy(msg.busy));
      break;
    }
    case 'sample': {
      setSampleId(toSampleId(pick(msg, 'sampleId', 'sample_id')));
      break;
    }
    case 'disk': {
      setDisk(toDisk(msg.disk));
      break;
    }
    case 'live':
      // `{type:'live', on:bool}` — in the initial burst, on every transition and
      // on resync. A message whose `on` is not a boolean tells us nothing, and
      // "we do not know" is a state the UI can render honestly.
      setLive(typeof msg.on === 'boolean' ? msg.on : null);
      break;
    case 'kernel':
      setKernelAttached(msg.attached === true);
      // The burst that follows every connect carries pen, capabilities, dose
      // and kernel; the kernel message is the one that is always present, so
      // receiving it is our evidence that the control state has landed and the
      // gate may open. Anything earlier would be gating on the previous
      // connection's leftovers.
      setSynced(true);
      break;
    default:
      break;
  }
}

function scheduleReconnect(): void {
  if (retryTimer !== null) return;
  const delay = backoffMs;
  backoffMs = Math.min(backoffMs * 2, RECONNECT_MAX_MS);
  retryTimer = setTimeout(() => {
    retryTimer = null;
    open();
  }, delay);
}

function open(): void {
  if (retryTimer !== null) {
    clearTimeout(retryTimer);
    retryTimer = null;
  }

  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const url = `${proto}//${location.host}/ws`;

  setConnection('connecting');
  let ws: WebSocket;
  try {
    ws = new WebSocket(url);
  } catch {
    setConnection('closed');
    scheduleReconnect();
    return;
  }
  ws.binaryType = 'arraybuffer';
  socket = ws;

  // Only treat the connection as healthy (and reset the backoff) once it has
  // stayed open for a moment — an accept-then-drop server otherwise gets
  // hammered at the minimum interval forever.
  let stableTimer: ReturnType<typeof setTimeout> | null = null;

  ws.onopen = () => {
    // Open is not synced: the burst has not arrived yet, and until it does we
    // know nothing about who holds the pen on *this* connection.
    setSynced(false);
    setConnection('open');
    stableTimer = setTimeout(() => {
      backoffMs = RECONNECT_MIN_MS;
    }, 3000);
  };

  ws.onmessage = (ev: MessageEvent) => {
    if (typeof ev.data === 'string') {
      handleText(ev.data);
      return;
    }
    if (ev.data instanceof ArrayBuffer) {
      try {
        const frame = decodeFrame(ev.data);
        if (frame) setFrame(frame);
      } catch (err) {
        console.warn('[nimbus] failed to decode frame', err);
      }
    }
  };

  ws.onerror = () => {
    // `close` always follows; reconnect is handled there.
  };

  ws.onclose = () => {
    if (stableTimer !== null) clearTimeout(stableTimer);
    if (socket !== ws) return; // a replacement socket already took over
    socket = null;
    // We can no longer be told whether the relay is alive, who holds the pen or
    // what the scope can do, so stop claiming any of it: the reconnect burst
    // re-establishes the lot. `setConnection` drops it as part of the
    // transition, so there is nothing to forget here.
    setConnection('closed');
    clearTeachAwaiting();
    clearStudyAbort();
    clearRoiWait();
    scheduleReconnect();
  };
}

/** Idempotent: opens the socket once and keeps it open for the page's lifetime. */
export function connect(): void {
  if (socket && (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING)) {
    return;
  }
  open();
}
