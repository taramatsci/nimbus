import { useSyncExternalStore } from 'react';
import { dispatchCommand, nextClientRef } from './api';
import { acquireGateReason, canAcquireNow, canMoveNow, gateReason } from './drive';
import { store, type AppState } from './store';

export type EdsMode = 'off' | 'point' | 'map' | 'points' | 'roi';

export interface EdsRoi {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface EdsSpectrum {
  runId: string | null;
  x: number;
  y: number;
  dwellS: number | null;
  counts: number[];
  energyStartEv: number | null;
  energyPerChannelEv: number | null;
  at: number;
}

export type MapBandStatus = 'corrected' | 'settled' | 'refused';

export interface EdsMapBand {
  index: number;
  status: MapBandStatus | null;
  dxNm: number | null;
  dyNm: number | null;
  appliedTotalNm: number | null;
  note: string | null;
}

export interface EdsMapRun {
  scanW: number;
  scanH: number;
  etaS: number | null;
  startedAt: number;
  driftCorrect: boolean;
  bands: number | null;
  band: EdsMapBand | null;
}

export interface EdsMapResult {
  runId: string | null;
  scanW: number;
  scanH: number;
  totalCounts: number[];
  roi: EdsRoi | null;
  driftCorrect: boolean;
  bands: number | null;
  corrections: number | null;
  at: number;
}

export interface PendingPoint {
  x: number;
  y: number;
  clientRef: string;
  startedAt: number;
}

export interface BlobPoint {
  id: number;
  x: number;
  y: number;
  r: number;
  selected: boolean;
  done: boolean;
  manual: boolean;
}

export interface PointStudyRun {
  i: number;
  n: number;
  etaS: number | null;
  runId: string | null;
  startedAt: number;
}

export type PointTerminal = 'done' | 'aborted' | 'error';

export interface PointStudyResult {
  runId: string | null;
  status: PointTerminal;
  reason: string | null;
  i: number;
  n: number;
  totalCounts: number[];
  at: number;
}

export type RoiPhase =
  | 'centering'
  | 'awaiting'
  | 'confirming'
  | 'confirmed'
  | 'restoring'
  | 'mapping'
  | 'mapped';

export type RoiPass = 'setup' | 'acquire';

export type RoiMagMode = 'ask_every' | 'ask_once';

export type RoiTerminal = 'done' | 'aborted';

export type RoiMarkerStatus = 'pending' | 'active' | 'confirmed' | 'mapped' | 'skipped';

export interface RoiMarker {
  x: number | null;
  y: number | null;
  status: RoiMarkerStatus;
  runId: string | null;
  mag: number | null;
  scanW: number | null;
  scanH: number | null;
  dwellS: number | null;
}

export interface RoiStudyRun {
  phase: RoiPhase;
  i: number;
  n: number;
  runId: string | null;
  startedAt: number;
}

export interface RoiMagContext {
  referenceMag: number | null;
  magModes: RoiMagMode[];
  magRestores: boolean | null;
}

export interface RoiAsk {
  i: number;
  n: number;
  gen: number;
  auto: boolean;
  mag: number | null;
  referenceMag: number | null;
  magMode: RoiMagMode | null;
  magModes: RoiMagMode[];
  magRestores: boolean | null;
  x: number | null;
  y: number | null;
  at: number;
}

export interface RoiStudyResult {
  status: RoiTerminal;
  i: number | null;
  n: number;
  runIds: (string | null)[];
  skipped: number;
  surveyRunIds: string[];
  surveyDwellS: number | null;
  surveyEdsDwellS: number | null;
  lockedDwellS: number | null;
  at: number;
}

export type RoiSurveyPhase = 'surveying' | 'parked';

export interface RoiSurvey {
  phase: RoiSurveyPhase;
  i: number;
  n: number;
  gen: number;
  passes: number;
  surveyDwellS: number;
  effectiveDwellS: number | null;
  nextDwellS: number | null;
  maxPasses: number | null;
  runIds: string[];
  runId: string | null;
  at: number;
}

export interface RoiSurveyOutcome {
  i: number;
  n: number;
  passes: number;
  runIds: string[];
  surveyDwellS: number | null;
  edsDwellS: number | null;
  locked: boolean;
  at: number;
}

export const POINT_DWELL_MIN_S = 0.1;
export const POINT_DWELL_MAX_S = 300;
export const POINT_DWELL_DEFAULT_S = 50;

export const MAP_DWELL_MIN_S = 0.01;
export const MAP_DWELL_MAX_S = 60;
export const MAP_DWELL_DEFAULT_S = 1;

export const SURVEY_DWELL_MIN_S = 0.0001;
export const SURVEY_DWELL_MAX_S = 60;
export const SURVEY_DWELL_DEFAULT_S = 0.05;

export function surveyMaxPasses(surveyDwellS: number): number {
  if (!Number.isFinite(surveyDwellS) || surveyDwellS <= 0) return 0;
  return Math.floor(MAP_DWELL_MAX_S / surveyDwellS);
}

export const MAP_SETUP_S = 60;
export const MAP_OVERHEAD_S_PER_PX = 0.05;

export const DRIFT_BAND_TARGET_S = 45;
export const DRIFT_REALIGN_S = 2;

export const DRIFT_UNVALIDATED_NOTE = 'first hardware validation pending';

/**
 * What the drawn box actually does, which is not the same on both columns.
 *
 * Lives here rather than in a panel because two panels say it and they must
 * not drift apart — one of them telling an operator the map was aimed while
 * the other says it covers the field is worse than either being wrong.
 *
 * It used to read "maps the full field of view for now, cropping lands with
 * the next server patch". On a column whose EDS runs on its own scan
 * controller the box is now sent and honoured. But "the box is the map" would
 * be the opposite overclaim: that controller collects one spectrum per survey
 * pixel, so the map's extent is the scan size and the box only says where to
 * centre it. The run reports the region it actually mapped; a caption is not
 * the place to be believed over that.
 */
export const MAP_AIMING_NOTE =
  'Where the box goes depends on your column. On one whose EDS runs on its own scan controller, the box aims the map: a grid of the scan size above is placed at the centre of what you drew, so the box moves the map rather than resizing it — the extent is the scan size in the controller’s own survey pixels. The run reports back the region it actually mapped; that is the one to believe, not the rectangle. On a column whose EDS is on the TEM raster, the box does not aim anything yet: the map covers the full field of view, and the drawn area is only recorded with the run.';

export const DRIFT_NEEDS_BANDS =
  "drift correction needs a microscope that can acquire an EDS map one row band at a time; this session's cannot, so there is no moment inside a map at which to correct anything";
export const DRIFT_NEEDS_CALIBRATION =
  'drift correction needs a beam-shift calibration and this session holds none — the drift could be measured but not corrected. Pass a calibration to attend(), or leave drift correction off';

export const SCAN_MIN = 4;
export const SCAN_MAX = 256;
export const SCAN_DEFAULT = 32;

export const SPECTRA_CAP = 5;
export const NOTE_MAX = 200;
export const MIN_ROI_PX = 4;

export const MIN_SIGMA_MIN = 0.5;
export const MIN_SIGMA_MAX = 100;
export const MIN_SIGMA_DEFAULT = 1;

export const MAX_SIGMA_MIN = 1;
export const MAX_SIGMA_MAX = 200;
export const MAX_SIGMA_DEFAULT = 50;

export const THRESHOLD_MIN = 0.001;
export const THRESHOLD_MAX = 1;
export const THRESHOLD_DEFAULT = 0.2;

export const MAX_STUDY_POINTS = 200;

export const ROI_MAG_MODE_DEFAULT: RoiMagMode = 'ask_every';
export const ROI_MAG_MIN = 1;
export const ROI_MAG_MAX = 1e7;

export const BLOB_HIT_SLOP_PX = 5;

const DETECT_GRACE_S = 90;
const STUDY_GRACE_S = 300;

const ROI_START_GRACE_S = 180;
const ROI_ACT_GRACE_S = 180;
const ROI_ABORT_GRACE_S = 60;

// Added on top of the commanded dwell/eta, not absolute: a 300 s point
// spectrum legitimately answers nothing for five minutes, and the pending
// marker must not clear while the study is still honestly running.
const POINT_GRACE_S = 90;

/* The abort is only read between points, so its grace must span the point
   still collecting — a flat constant would clear studyAborting mid-point and
   re-offer the button while the command is still pending. */
const STUDY_ABORT_GRACE_S = 90;

/* The ceiling on how long one point can hold an abort: the longest live time
   the wire accepts. Used when nothing better is known — a study this tab did
   not start, reconnected into, whose dwell it was never told. */
const STUDY_ABORT_GRACE_MAX_S = POINT_DWELL_MAX_S + STUDY_ABORT_GRACE_S;
const MAP_GRACE_S = 300;

interface EdsSettings {
  pointDwellS: number;
  mapDwellS: number;
  dwellSurvey: boolean;
  surveyDwellS: number;
  scanW: number;
  scanH: number;
  minSigma: number;
  maxSigma: number;
  threshold: number;
  runImmediately: boolean;
  driftCorrect: boolean;
}

interface EdsState extends EdsSettings {
  mode: EdsMode;
  note: string;
  expanded: boolean;
  pending: PendingPoint | null;
  roi: EdsRoi | null;
  drawing: EdsRoi | null;
  mapPending: boolean;
  mapRun: EdsMapRun | null;
  mapError: string | null;
  map: EdsMapResult | null;
  spectra: EdsSpectrum[];
  selected: number;
  yLog: boolean;
  blobs: BlobPoint[];
  addPoints: boolean;
  detectPending: boolean;
  detectedAt: number | null;
  studyPending: boolean;
  studyAborting: boolean;
  studyAbortRef: string | null;
  studyDwellS: number | null;
  studyRun: PointStudyRun | null;
  study: PointStudyResult | null;
  roiPending: boolean;
  roiActing: boolean;
  roiAborting: boolean;
  roiStartRef: string | null;
  roiActRef: string | null;
  roiAbortRef: string | null;
  roiSkipping: number | null;
  roiStudyId: string | null;
  roiRun: RoiStudyRun | null;
  roiResult: RoiStudyResult | null;
  roiError: string | null;
  roiRefused: string | null;
  roiAsk: RoiAsk | null;
  roiAskGen: number;
  roiMagContext: RoiMagContext | null;
  roiMapTarget: number | null;
  roiMarkers: RoiMarker[];
  roiScanW: number;
  roiScanH: number;
  roiDwellS: number;
  roiDriftCorrect: boolean;
  roiSurvey: RoiSurvey | null;
  roiSurveyGen: number;
  roiSurveyResult: RoiSurveyOutcome | null;
  roiSurveyDwellS: number | null;
  roiLockedDwellS: number | null;
}

const STORAGE_KEY = 'nimbus.eds';

const DEFAULTS: EdsSettings = {
  pointDwellS: POINT_DWELL_DEFAULT_S,
  mapDwellS: MAP_DWELL_DEFAULT_S,
  dwellSurvey: false,
  surveyDwellS: SURVEY_DWELL_DEFAULT_S,
  scanW: SCAN_DEFAULT,
  scanH: SCAN_DEFAULT,
  minSigma: MIN_SIGMA_DEFAULT,
  maxSigma: MAX_SIGMA_DEFAULT,
  threshold: THRESHOLD_DEFAULT,
  runImmediately: false,
  driftCorrect: false,
};

function inRange(value: unknown, min: number, max: number): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= min && value <= max;
}

function cleanDwell(value: unknown, min: number, max: number): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  const clamped = Math.min(max, Math.max(min, value));
  return Math.round(clamped * 1000) / 1000;
}

function cleanSurveyDwell(value: unknown): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  const clamped = Math.min(SURVEY_DWELL_MAX_S, Math.max(SURVEY_DWELL_MIN_S, value));
  return Math.round(clamped * 10000) / 10000;
}

function cleanScan(value: unknown): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  return Math.round(Math.min(SCAN_MAX, Math.max(SCAN_MIN, value)));
}

function cleanSigma(value: unknown, min: number, max: number): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  return Math.round(Math.min(max, Math.max(min, value)) * 10) / 10;
}

function cleanThreshold(value: unknown): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  const clamped = Math.min(THRESHOLD_MAX, Math.max(THRESHOLD_MIN, value));
  return Math.round(clamped * 1000) / 1000;
}

function load(): EdsSettings {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULTS;
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') return DEFAULTS;
    const saved = parsed as Record<string, unknown>;
    return {
      pointDwellS: inRange(saved.pointDwellS, POINT_DWELL_MIN_S, POINT_DWELL_MAX_S)
        ? (cleanDwell(saved.pointDwellS, POINT_DWELL_MIN_S, POINT_DWELL_MAX_S) ??
          DEFAULTS.pointDwellS)
        : DEFAULTS.pointDwellS,
      mapDwellS: inRange(saved.mapDwellS, MAP_DWELL_MIN_S, MAP_DWELL_MAX_S)
        ? (cleanDwell(saved.mapDwellS, MAP_DWELL_MIN_S, MAP_DWELL_MAX_S) ?? DEFAULTS.mapDwellS)
        : DEFAULTS.mapDwellS,
      dwellSurvey: saved.dwellSurvey === true,
      surveyDwellS: cleanSurveyDwell(saved.surveyDwellS) ?? DEFAULTS.surveyDwellS,
      scanW: inRange(saved.scanW, SCAN_MIN, SCAN_MAX)
        ? (cleanScan(saved.scanW) ?? DEFAULTS.scanW)
        : DEFAULTS.scanW,
      scanH: inRange(saved.scanH, SCAN_MIN, SCAN_MAX)
        ? (cleanScan(saved.scanH) ?? DEFAULTS.scanH)
        : DEFAULTS.scanH,
      minSigma: cleanSigma(saved.minSigma, MIN_SIGMA_MIN, MIN_SIGMA_MAX) ?? DEFAULTS.minSigma,
      maxSigma: cleanSigma(saved.maxSigma, MAX_SIGMA_MIN, MAX_SIGMA_MAX) ?? DEFAULTS.maxSigma,
      threshold: cleanThreshold(saved.threshold) ?? DEFAULTS.threshold,
      runImmediately: saved.runImmediately === true,
      driftCorrect: saved.driftCorrect === true,
    };
  } catch {
    return DEFAULTS;
  }
}

function save(value: EdsState): void {
  try {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        pointDwellS: value.pointDwellS,
        mapDwellS: value.mapDwellS,
        dwellSurvey: value.dwellSurvey,
        surveyDwellS: value.surveyDwellS,
        scanW: value.scanW,
        scanH: value.scanH,
        minSigma: value.minSigma,
        maxSigma: value.maxSigma,
        threshold: value.threshold,
        runImmediately: value.runImmediately,
        driftCorrect: value.driftCorrect,
      }),
    );
  } catch {
    return;
  }
}

const initialSettings: EdsSettings = load();

let state: EdsState = {
  ...initialSettings,
  mode: 'off',
  note: '',
  expanded: false,
  pending: null,
  roi: null,
  drawing: null,
  mapPending: false,
  mapRun: null,
  mapError: null,
  map: null,
  spectra: [],
  selected: 0,
  yLog: true,
  blobs: [],
  addPoints: false,
  detectPending: false,
  detectedAt: null,
  studyPending: false,
  studyAborting: false,
  studyAbortRef: null,
  studyDwellS: null,
  studyRun: null,
  study: null,
  roiPending: false,
  roiActing: false,
  roiAborting: false,
  roiStartRef: null,
  roiActRef: null,
  roiAbortRef: null,
  roiSkipping: null,
  roiStudyId: null,
  roiRun: null,
  roiResult: null,
  roiError: null,
  roiRefused: null,
  roiAsk: null,
  roiAskGen: 0,
  roiMagContext: null,
  roiMapTarget: null,
  roiMarkers: [],
  roiScanW: initialSettings.scanW,
  roiScanH: initialSettings.scanH,
  roiDwellS: initialSettings.mapDwellS,
  roiDriftCorrect: false,
  roiSurvey: null,
  roiSurveyGen: 0,
  roiSurveyResult: null,
  roiSurveyDwellS: null,
  roiLockedDwellS: null,
};

let blobSeq = 0;

const listeners = new Set<() => void>();

// Exported solely for non-React observers (the session run log); components
// keep going through useEds().
export const edsStore = {
  get(): EdsState {
    return state;
  },
  subscribe(cb: () => void): () => void {
    listeners.add(cb);
    return () => {
      listeners.delete(cb);
    };
  },
};

function set(patch: Partial<EdsState>): void {
  const next = { ...state, ...patch };
  const settingsChanged =
    next.pointDwellS !== state.pointDwellS ||
    next.mapDwellS !== state.mapDwellS ||
    next.scanW !== state.scanW ||
    next.scanH !== state.scanH ||
    next.minSigma !== state.minSigma ||
    next.maxSigma !== state.maxSigma ||
    next.threshold !== state.threshold ||
    next.runImmediately !== state.runImmediately ||
    next.driftCorrect !== state.driftCorrect;
  state = next;
  if (settingsChanged) save(state);
  for (const cb of listeners) cb();
}

export function useEds(): EdsState {
  return useSyncExternalStore(edsStore.subscribe, edsStore.get, edsStore.get);
}

export function edsState(): EdsState {
  return state;
}

/* ----------------------------------------------------------------- gate --- */

export function pointCapable(s: AppState): boolean {
  return s.capabilities.eds_point === true;
}

export function mapCapable(s: AppState): boolean {
  return s.capabilities.eds_map === true;
}

export const EDS_ABSENT_POINT =
  'this companion does not report an EDS point capability — check the detector is inserted and the notebook attended with an EDS-capable microscope';
export const EDS_ABSENT_MAP =
  'this companion does not report an EDS map capability — check the detector is inserted and the notebook attended with an EDS-capable microscope';

export function blobsCapable(s: AppState): boolean {
  return s.capabilities.detect_blobs === true;
}

export function studyCapable(s: AppState): boolean {
  return s.capabilities.point_study === true;
}

export const BLOBS_ABSENT =
  'this companion reports no blob-detection capability — the kernel needs the optional analysis extra (pip install \'nimbus[analysis]\') and an imaging microscope';
export const ROI_ABSENT =
  'this companion reports no multi-ROI map capability — it needs an EDS-capable microscope whose stage this companion can drive';
export const ROI_MAG_AUTO_ABSENT =
  'mag_mode target_auto is not implemented — no target magnification reaches the loop, and nothing has checked that an unattended magnify-in lands on the region, so every reference image would be framed blind; use ask_every or ask_once';
export const STUDY_ABSENT =
  'this companion reports no point-study capability — check the detector is inserted and the notebook attended with an EDS-capable microscope';

export function blobsGateReason(s: AppState): string | null {
  if (!blobsCapable(s)) return BLOBS_ABSENT;
  return acquireGateReason(s);
}

export function studyGateReason(s: AppState): string | null {
  if (!studyCapable(s)) return STUDY_ABSENT;
  return gateReason(s);
}

export function pointsGateReason(s: AppState): string | null {
  return blobsCapable(s) ? studyGateReason(s) : BLOBS_ABSENT;
}

export function pointGateReason(s: AppState): string | null {
  if (!pointCapable(s)) return EDS_ABSENT_POINT;
  return gateReason(s);
}

export function driftCapable(s: AppState): boolean {
  return s.capabilities.eds_map_bands === true && s.capabilities.beam_calibrated === true;
}

export function driftGateReason(s: AppState): string | null {
  if (s.capabilities.eds_map_bands !== true) return DRIFT_NEEDS_BANDS;
  if (s.capabilities.beam_calibrated !== true) return DRIFT_NEEDS_CALIBRATION;
  return null;
}

export function mapGateReason(s: AppState): string | null {
  if (!mapCapable(s)) return EDS_ABSENT_MAP;
  return gateReason(s);
}

export function pointGateTooltip(s: AppState): string | undefined {
  return pointGateReason(s) ?? undefined;
}

export function mapGateTooltip(s: AppState): string | undefined {
  return mapGateReason(s) ?? undefined;
}

function allowPoint(): boolean {
  return canMoveNow() && pointCapable(store.get());
}

function allowMap(): boolean {
  return canMoveNow() && mapCapable(store.get());
}

function allowDetect(): boolean {
  return canAcquireNow() && blobsCapable(store.get());
}

function allowStudy(): boolean {
  return canMoveNow() && studyCapable(store.get());
}

export function canPointNow(): boolean {
  return allowPoint();
}

export function canDetectNow(): boolean {
  return allowDetect();
}

export function canStudyNow(): boolean {
  return allowStudy();
}

export function canMapNow(): boolean {
  return allowMap();
}

export function roiCapable(s: AppState): boolean {
  return s.capabilities.roi_study === true;
}

export function roiGateReason(s: AppState): string | null {
  if (!roiCapable(s)) return ROI_ABSENT;
  return gateReason(s);
}

export function roiStepGateReason(s: AppState): string | null {
  return acquireGateReason(s);
}

function allowRoi(): boolean {
  return canMoveNow() && roiCapable(store.get());
}

function allowRoiStep(): boolean {
  return canAcquireNow() && roiCapable(store.get());
}

export function canRoiNow(): boolean {
  return allowRoi();
}

/* ----------------------------------------------------------- mode & prefs --- */

export const ROI_MODE_BUSY =
  'A map study is running — abort it in Workflows to change what Acquire does.';

/** Null when the mode changed; the refusal to show the operator when it did not. */
export function setMode(mode: EdsMode): string | null {
  const next: EdsMode = mode === state.mode ? 'off' : mode;
  if (next !== 'roi' && roiBusy()) return ROI_MODE_BUSY;
  if (next === 'off') {
    set({ mode: 'off', drawing: null });
    return null;
  }
  set({ mode: next, expanded: true, drawing: null });
  return null;
}

export function setExpanded(expanded: boolean): void {
  set({ expanded });
}

export function setPointDwellS(value: number): void {
  const clean = cleanDwell(value, POINT_DWELL_MIN_S, POINT_DWELL_MAX_S);
  if (clean === null) return;
  set({ pointDwellS: clean });
}

export function setMapDwellS(value: number): void {
  const clean = cleanDwell(value, MAP_DWELL_MIN_S, MAP_DWELL_MAX_S);
  if (clean === null) return;
  set({ mapDwellS: clean });
}

export function setScanW(value: number): void {
  const clean = cleanScan(value);
  if (clean === null) return;
  set({ scanW: clean });
}

export function setScanH(value: number): void {
  const clean = cleanScan(value);
  if (clean === null) return;
  set({ scanH: clean });
}

export function setMinSigma(value: number): void {
  const clean = cleanSigma(value, MIN_SIGMA_MIN, MIN_SIGMA_MAX);
  if (clean === null) return;
  set({ minSigma: clean });
}

export function setMaxSigma(value: number): void {
  const clean = cleanSigma(value, MAX_SIGMA_MIN, MAX_SIGMA_MAX);
  if (clean === null) return;
  set({ maxSigma: clean });
}

export function setThreshold(value: number): void {
  const clean = cleanThreshold(value);
  if (clean === null) return;
  set({ threshold: clean });
}

export function setDwellSurvey(dwellSurvey: boolean): void {
  set({ dwellSurvey });
}

export function setSurveyDwellS(value: number): void {
  const clean = cleanSurveyDwell(value);
  if (clean === null) return;
  set({ surveyDwellS: clean });
}

export function setRunImmediately(runImmediately: boolean): void {
  set({ runImmediately });
}

export function setDriftCorrect(driftCorrect: boolean): void {
  set({ driftCorrect });
}

export function setRoiScanW(value: number): void {
  const clean = cleanScan(value);
  if (clean === null) return;
  set({ roiScanW: clean });
}

export function setRoiScanH(value: number): void {
  const clean = cleanScan(value);
  if (clean === null) return;
  set({ roiScanH: clean });
}

export function setRoiDwellS(value: number): void {
  const clean = cleanDwell(value, MAP_DWELL_MIN_S, MAP_DWELL_MAX_S);
  if (clean === null) return;
  set({ roiDwellS: clean });
}

export function setAddPoints(addPoints: boolean): void {
  set({ addPoints });
}

export function setNote(note: string): void {
  set({ note: note.slice(0, NOTE_MAX) });
}

export function setYLog(yLog: boolean): void {
  set({ yLog });
}

export function selectSpectrum(index: number): void {
  if (index < 0 || index >= state.spectra.length) return;
  set({ selected: index });
}

/* ------------------------------------------------------------------ roi --- */

function normalise(roi: EdsRoi): EdsRoi {
  return {
    x0: Math.min(roi.x0, roi.x1),
    y0: Math.min(roi.y0, roi.y1),
    x1: Math.max(roi.x0, roi.x1),
    y1: Math.max(roi.y0, roi.y1),
  };
}

export function roiSize(roi: EdsRoi): { w: number; h: number } {
  const n = normalise(roi);
  return { w: Math.round(n.x1 - n.x0), h: Math.round(n.y1 - n.y0) };
}

export function beginRoi(x: number, y: number): void {
  set({ drawing: { x0: x, y0: y, x1: x, y1: y } });
}

export function updateRoi(x: number, y: number): void {
  if (!state.drawing) return;
  set({ drawing: { ...state.drawing, x1: x, y1: y } });
}

export function endRoi(): void {
  const drawing = state.drawing;
  if (!drawing) return;
  const roi = normalise(drawing);
  const { w, h } = roiSize(roi);
  if (w < MIN_ROI_PX || h < MIN_ROI_PX) {
    set({ drawing: null });
    return;
  }
  set({ drawing: null, roi, expanded: true });
}

export function clearRoi(): void {
  if (state.mapPending || state.mapRun) return;
  set({ roi: null, drawing: null });
}

/* --------------------------------------------------------------- derived --- */

export function mapSeconds(scanW: number, scanH: number, dwellS: number): number {
  return MAP_SETUP_S + scanW * scanH * (dwellS + MAP_OVERHEAD_S_PER_PX);
}

// Mirrors band_bounds in nimbus/workflows/drift.py — the kernel computes the
// real bands from the same arithmetic, and this drifts out of sync silently
// if that file changes. One function, used by every estimate and grace window.
export function driftBands(scanW: number, scanH: number, dwellS: number): number {
  if (!(scanW > 0) || !(scanH > 0)) return 1;
  const rowS = scanW * dwellS;
  const height = rowS > 0 ? Math.floor(DRIFT_BAND_TARGET_S / rowS) : scanH;
  const clamped = Math.max(1, Math.min(height, scanH));
  return Math.ceil(scanH / clamped);
}

export function driftOverheadSeconds(bands: number): number {
  return Math.max(0, bands - 1) * DRIFT_REALIGN_S;
}

export function mapSecondsCorrected(
  scanW: number,
  scanH: number,
  dwellS: number,
  driftCorrect: boolean,
  bands: number | null = null,
): number {
  const base = mapSeconds(scanW, scanH, dwellS);
  if (!driftCorrect) return base;
  return base + driftOverheadSeconds(bands ?? driftBands(scanW, scanH, dwellS));
}

export function formatMapBand(run: EdsMapRun): string | null {
  const band = run.band;
  if (!run.driftCorrect || band === null) return null;
  const parts = [run.bands === null ? `band ${band.index}` : `band ${band.index}/${run.bands}`];
  if (band.status !== null) parts.push(band.status);
  const moved =
    band.dxNm === null || band.dyNm === null ? null : Math.hypot(band.dxNm, band.dyNm);
  if (moved !== null && band.appliedTotalNm !== null) {
    parts.push(`${Math.round(moved)} nm this band, ${Math.round(band.appliedTotalNm)} nm total`);
  } else if (moved !== null) {
    parts.push(`${Math.round(moved)} nm this band`);
  } else if (band.appliedTotalNm !== null) {
    parts.push(`${Math.round(band.appliedTotalNm)} nm total`);
  }
  return parts.join(' · ');
}

export function formatSeconds(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '—';
  if (seconds < 60) return `${seconds < 10 ? seconds.toFixed(1) : seconds.toFixed(0)} s`;
  const total = Math.round(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) return `${h} h ${String(m).padStart(2, '0')} m`;
  return `${m} m ${String(s).padStart(2, '0')} s`;
}

export function formatMag(mag: number | null): string {
  if (mag === null || !Number.isFinite(mag)) return 'mag unknown';
  if (mag >= 1000) return `${Math.round(mag / 100) / 10} k×`;
  return `${Math.round(mag)}×`;
}

export function energyKeV(spectrum: EdsSpectrum, channel: number): number | null {
  const { energyStartEv, energyPerChannelEv } = spectrum;
  if (energyStartEv === null || energyPerChannelEv === null) return null;
  return (energyStartEv + channel * energyPerChannelEv) / 1000;
}

/* -------------------------------------------------------------- commands --- */

// Mirrors useLivePending in drive.ts: the pending marker clears on a
// terminal audit row under our own clientRef, and the grace timeout is the
// backstop so a marker never spins forever when no outcome ever arrives.
function watchOutcome(
  clientRef: string,
  graceS: number,
  onSettled: (rejected: boolean) => void,
): () => void {
  let timer: ReturnType<typeof setTimeout> | null = null;
  const unsub = store.subscribe(() => {
    const row = store.get().commands.find((r) => r.clientRef === clientRef);
    if (!row) return;
    if (row.status !== 'rejected' && row.status !== 'error') return;
    if (timer !== null) clearTimeout(timer);
    unsub();
    onSettled(true);
  });
  timer = setTimeout(() => {
    unsub();
    onSettled(false);
  }, graceS * 1000);
  return () => {
    if (timer !== null) clearTimeout(timer);
    timer = null;
    unsub();
  };
}

export function requestPointEds(x: number, y: number): void {
  if (!allowPoint()) return;
  if (state.pending || roiBusy() || studyBusy()) return;
  const clientRef = nextClientRef();
  const note = state.note.trim();
  set({
    pending: { x, y, clientRef, startedAt: Date.now() / 1000 },
    expanded: true,
  });
  watchOutcome(clientRef, state.pointDwellS + POINT_GRACE_S, () => {
    if (state.pending && state.pending.clientRef === clientRef) set({ pending: null });
  });
  void dispatchCommand(
    'point_eds',
    {
      x_px: x,
      y_px: y,
      eds_dwell_s: state.pointDwellS,
      ...(note ? { note } : {}),
    },
    clientRef,
  );
}

export function startMap(): void {
  if (!allowMap()) return;
  const roi = state.roi;
  if (!roi || state.mapPending || state.mapRun) return;
  if (roiBusy() || studyBusy()) return;
  const clientRef = nextClientRef();
  const note = state.note.trim();
  const { scanW, scanH, mapDwellS } = state;
  const driftCorrect = state.driftCorrect && driftCapable(store.get());
  set({ mapPending: true, mapError: null, expanded: true });
  watchOutcome(
    clientRef,
    mapSecondsCorrected(scanW, scanH, mapDwellS, driftCorrect) + MAP_GRACE_S,
    (rejected) => {
      if (!rejected) {
        if (state.mapPending) set({ mapPending: false });
        return;
      }
      set({
        mapPending: false,
        mapRun: null,
        mapError: failureReason(clientRef, 'the companion refused this map'),
      });
    },
  );
  void dispatchCommand(
    'eds_map',
    {
      x0_px: Math.round(roi.x0),
      y0_px: Math.round(roi.y0),
      x1_px: Math.round(roi.x1),
      y1_px: Math.round(roi.y1),
      scan_w: scanW,
      scan_h: scanH,
      eds_dwell_s: mapDwellS,
      ...(driftCorrect ? { drift_correct: true } : {}),
      ...(note ? { note } : {}),
    },
    clientRef,
  );
}

/* ---------------------------------------------------------------- blobs --- */

export function selectedBlobs(s: EdsState = state): BlobPoint[] {
  return s.blobs.filter((b) => b.selected);
}

export function studyBusy(s: EdsState = state): boolean {
  return s.studyPending || s.studyRun !== null;
}

export function toggleBlob(id: number): void {
  if (studyBusy() || roiBusy()) return;
  set({
    blobs: state.blobs.map((b) => (b.id === id ? { ...b, selected: !b.selected } : b)),
  });
}

export function selectAllBlobs(selected: boolean): void {
  if (studyBusy() || roiBusy()) return;
  set({ blobs: state.blobs.map((b) => ({ ...b, selected })) });
}

export function clearBlobs(): void {
  if (studyBusy() || roiBusy()) return;
  set({ blobs: [], study: null, roiMarkers: [], roiResult: null, roiError: null });
}

export function removeBlob(id: number): void {
  if (studyBusy() || roiBusy()) return;
  set({ blobs: state.blobs.filter((b) => b.id !== id) });
}

/**
 * Rewrite the visit order of the selected points.
 *
 * `point_study` visits `x_px`/`y_px` in the order they are sent, and that array
 * is built by `selectedBlobs`, so list order *is* beam order. `ids` must be a
 * permutation of the currently selected ids — anything else is refused rather
 * than half-applied, because a partial reorder silently sends the beam
 * somewhere nobody asked for. Unselected blobs keep the slots they hold.
 */
export function reorderSelectedBlobs(ids: number[]): void {
  if (studyBusy() || roiBusy()) return;
  const selected = selectedBlobs();
  if (ids.length !== selected.length) return;
  const byId = new Map(selected.map((b) => [b.id, b]));
  const next: BlobPoint[] = [];
  for (const id of ids) {
    const blob = byId.get(id);
    if (blob === undefined) return;
    byId.delete(id);
    next.push(blob);
  }
  let at = 0;
  set({
    blobs: state.blobs.map((b) => (b.selected ? next[at++] : b)),
  });
}

export function moveSelectedBlob(id: number, dir: 1 | -1): void {
  const ids = selectedBlobs().map((b) => b.id);
  const from = ids.indexOf(id);
  const to = from + dir;
  if (from < 0 || to < 0 || to >= ids.length) return;
  ids[from] = ids[to];
  ids[to] = id;
  reorderSelectedBlobs(ids);
}

/**
 * Is this pixel inside the frame the companion is showing?
 *
 * A point is dispatched as a pixel index into the study's frame, so one pixel
 * past the edge is not a rounding detail — the kernel indexes an array with it.
 * The check lives here, next to the dispatch, rather than only in whichever
 * surface took the click: every caller reaches the wire through this function.
 */
function insideFrame(x: number, y: number): boolean {
  const shape = store.get().frame?.meta.shape;
  if (!shape) return false;
  const [rows, cols] = shape;
  return (
    Number.isInteger(x) && Number.isInteger(y) && x >= 0 && x < cols && y >= 0 && y < rows
  );
}

export function addManualPoint(x: number, y: number): void {
  if (studyBusy() || roiBusy()) return;
  if (state.blobs.length >= MAX_STUDY_POINTS) return;
  if (!insideFrame(x, y)) return;
  blobSeq += 1;
  set({
    blobs: [
      ...state.blobs,
      { id: blobSeq, x, y, r: 0, selected: true, done: false, manual: true },
    ],
    expanded: true,
  });
}

export function blobAt(x: number, y: number): BlobPoint | null {
  let best: BlobPoint | null = null;
  let bestD = Infinity;
  for (const blob of state.blobs) {
    const d = Math.hypot(blob.x - x, blob.y - y);
    if (d > Math.max(blob.r, 0) + BLOB_HIT_SLOP_PX) continue;
    if (d < bestD) {
      best = blob;
      bestD = d;
    }
  }
  return best;
}

export function clickPoints(x: number, y: number): void {
  const hit = blobAt(x, y);
  if (hit) {
    toggleBlob(hit.id);
    return;
  }
  if (state.addPoints) addManualPoint(x, y);
}

/* -------------------------------------------------------------- studies --- */

export interface DetectBlobsOptions {
  /**
   * Detect on the frame the kernel already holds instead of acquiring one.
   *
   * The kernel's held frame is the last one it published, so this is literally
   * the image on screen: the candidates it returns describe that frame, no dose
   * is spent, and a σ/threshold tweak costs nothing. The kernel refuses it when
   * it holds no frame. The panel leaves it off — its Detect is also how an
   * operator gets a first frame — and the ROI wizard turns it on, because there
   * the frame is already the survey and re-acquiring would replace it.
   */
  reuseFrame?: boolean;
}

export function requestDetectBlobs(options?: DetectBlobsOptions): void {
  if (!allowDetect()) return;
  if (state.detectPending || studyBusy() || roiBusy()) return;
  const clientRef = nextClientRef();
  const { minSigma, maxSigma, threshold } = state;
  const reuseFrame = options?.reuseFrame === true;
  set({ detectPending: true, expanded: true, mode: 'points' });
  watchOutcome(clientRef, DETECT_GRACE_S, () => {
    if (state.detectPending) set({ detectPending: false });
  });
  void dispatchCommand(
    'detect_blobs',
    {
      min_sigma: minSigma,
      max_sigma: maxSigma,
      threshold,
      ...(reuseFrame ? { reuse_frame: true } : {}),
    },
    clientRef,
  );
}

export function startPointStudy(): void {
  if (!allowStudy()) return;
  if (studyBusy() || roiBusy()) return;
  const points = selectedBlobs();
  if (points.length === 0 || points.length > MAX_STUDY_POINTS) return;
  const clientRef = nextClientRef();
  const note = state.note.trim();
  const dwellS = state.pointDwellS;
  set({
    studyPending: true,
    studyAborting: false,
    studyAbortRef: null,
    studyDwellS: dwellS,
    study: null,
    expanded: true,
    blobs: state.blobs.map((b) => ({ ...b, done: false })),
  });
  watchOutcome(clientRef, points.length * dwellS + STUDY_GRACE_S, () => {
    if (state.studyPending) set({ studyPending: false });
  });
  void dispatchCommand(
    'point_study',
    {
      x_px: points.map((b) => b.x),
      y_px: points.map((b) => b.y),
      eds_dwell_s: dwellS,
      ...(note ? { note } : {}),
    },
    clientRef,
  );
}

export function roiLabel(index: number): string {
  return `roi_${String(index).padStart(2, '0')}`;
}

export function studySeconds(points: number, dwellS: number): number {
  return points * dwellS;
}

export function studyAbortable(s: EdsState = state): boolean {
  return s.studyRun !== null;
}

/**
 * How long an abort may stay pending before the button is offered again.
 *
 * The abort is read between points, so it waits on the spectrum in progress.
 * `studyDwellS` is only known for a study this tab started; after a reload or
 * a reconnect into a running study it is null, and the previous run's value
 * would be a guess wearing the clothes of a measurement. The run's own eta is
 * the next best thing — it covers the whole remaining queue, so it is long in
 * the safe direction — and failing that the wire's own ceiling.
 */
export function studyAbortGraceS(s: EdsState = state): number {
  if (s.studyDwellS !== null) return s.studyDwellS + STUDY_ABORT_GRACE_S;
  const eta = s.studyRun?.etaS ?? null;
  if (eta !== null && Number.isFinite(eta) && eta > 0) {
    return Math.min(eta, POINT_DWELL_MAX_S * MAX_STUDY_POINTS) + STUDY_ABORT_GRACE_S;
  }
  return STUDY_ABORT_GRACE_MAX_S;
}

/**
 * Abort is not gated on the point-study capability.
 *
 * A capability describes what this companion can be asked to *start*; the
 * kernel applies no capability check to `abort_workflow`, and refusing to send
 * one because the companion no longer advertises `point_study` would strand a
 * study that is demonstrably running. Only the gates the backend actually
 * applies to an abort — connection, sync, kernel, pen — are checked here.
 */
export function abortPointStudy(): void {
  if (!canAcquireNow()) return;
  if (!studyAbortable() || state.studyAborting) return;
  const clientRef = nextClientRef();
  set({ studyAborting: true, studyAbortRef: clientRef });
  watchOutcome(clientRef, studyAbortGraceS(), () => {
    if (state.studyAbortRef !== clientRef) return;
    set({ studyAborting: false, studyAbortRef: null });
  });
  void dispatchCommand('abort_workflow', {}, clientRef);
}

/**
 * A lost kernel can never answer a pending abort, and never will.
 *
 * Without this the button reads "Aborting…" until the grace expires over a
 * command nothing is left to consume, and `studyDwellS` keeps describing a run
 * this tab can no longer vouch for.
 */
export function clearStudyAbort(): void {
  if (!state.studyAborting && state.studyAbortRef === null && state.studyDwellS === null) return;
  set({ studyAborting: false, studyAbortRef: null, studyDwellS: null });
}

// Mirrors the teach card's kernel watch in workflows/run/review.ts: the ws
// close path clears separately, and this catches the kernel detaching under a
// socket that stays open.
let edsKernelWasAttached = store.get().kernelAttached;
const unwatchEdsKernel = store.subscribe(() => {
  const attached = store.get().kernelAttached;
  if (edsKernelWasAttached && !attached) {
    clearStudyAbort();
    clearRoiWait();
  }
  edsKernelWasAttached = attached;
});

if (import.meta.hot) {
  import.meta.hot.dispose(() => {
    unwatchEdsKernel();
  });
}

/* ------------------------------------------------------------ roi study --- */

export type RoiEvent =
  | { kind: 'centering'; study: string; pass: RoiPass; i: number; n: number }
  | {
      kind: 'awaiting';
      study: string;
      pass: RoiPass;
      i: number;
      n: number;
      scanW: number | null;
      scanH: number | null;
      dwellS: number | null;
      x: number | null;
      y: number | null;
      mag: number | null;
      referenceMag: number | null;
      magMode: RoiMagMode | null;
      magModes: RoiMagMode[];
      magRestores: boolean | null;
    }
  | {
      kind: 'confirming';
      study: string;
      pass: RoiPass;
      i: number;
      n: number;
      mag: number | null;
      magMode: RoiMagMode | null;
    }
  | { kind: 'confirmed'; study: string; pass: RoiPass; i: number; n: number; mag: number | null }
  | { kind: 'restoring'; study: string; pass: RoiPass; i: number; n: number }
  | { kind: 'mapping'; study: string; pass: RoiPass; i: number; n: number; runId: string | null }
  | { kind: 'mapped'; study: string; pass: RoiPass; i: number; n: number; runId: string | null }
  | {
      kind: 'surveying';
      study: string;
      pass: RoiPass;
      i: number;
      n: number;
      runId: string | null;
      passes: number;
      surveyDwellS: number | null;
    }
  | {
      kind: 'dwell_survey';
      study: string;
      pass: RoiPass;
      i: number;
      n: number;
      passes: number;
      surveyDwellS: number | null;
      effectiveDwellS: number | null;
      nextDwellS: number | null;
      maxPasses: number | null;
      runIds: string[];
    }
  | {
      kind: 'surveyed';
      study: string;
      pass: RoiPass;
      i: number;
      n: number;
      passes: number;
      runIds: string[];
      surveyDwellS: number | null;
      edsDwellS: number | null;
      locked: boolean;
    }
  | {
      kind: 'done';
      study: string;
      pass: RoiPass;
      n: number;
      runIds: (string | null)[];
      skipped: number;
      surveyRunIds: string[];
      surveyDwellS: number | null;
      edsDwellS: number | null;
      lockedDwellS: number | null;
    }
  | { kind: 'aborted'; study: string; pass: RoiPass; i: number; n: number }
  | { kind: 'error'; study: string; pass: RoiPass; i: number; n: number; reason: string };

const PHASE_RANK: Record<RoiPhase, number> = {
  centering: 0,
  awaiting: 1,
  confirming: 1,
  confirmed: 2,
  restoring: 3,
  mapping: 4,
  mapped: 5,
};

const PHASE_PASS: Record<RoiPhase, RoiPass> = {
  centering: 'setup',
  awaiting: 'setup',
  confirming: 'setup',
  confirmed: 'setup',
  restoring: 'acquire',
  mapping: 'acquire',
  mapped: 'acquire',
};

const PASS_RANK: Record<RoiPass, number> = { setup: 0, acquire: 1 };

interface RoiStep {
  phase: RoiPhase;
  i: number;
}

function stepDelta(a: RoiStep, b: RoiStep): number {
  const pa = PASS_RANK[PHASE_PASS[a.phase]];
  const pb = PASS_RANK[PHASE_PASS[b.phase]];
  if (pa !== pb) return pa - pb;
  if (a.i !== b.i) return a.i - b.i;
  return PHASE_RANK[a.phase] - PHASE_RANK[b.phase];
}

const supersededStudies = new Set<string>();

let roiStartWatch: (() => void) | null = null;
let roiActWatch: (() => void) | null = null;
let roiAbortWatch: (() => void) | null = null;

function cancelRoiStartWatch(): void {
  if (roiStartWatch === null) return;
  roiStartWatch();
  roiStartWatch = null;
}

function cancelRoiActWatch(): void {
  if (roiActWatch === null) return;
  roiActWatch();
  roiActWatch = null;
}

function cancelRoiAbortWatch(): void {
  if (roiAbortWatch === null) return;
  roiAbortWatch();
  roiAbortWatch = null;
}

export function roiBusy(s: EdsState = state): boolean {
  return s.roiPending || s.roiRun !== null;
}

export function roiAwaiting(s: EdsState = state): boolean {
  return s.roiRun !== null && s.roiRun.phase === 'awaiting';
}

export function roiConfirming(s: EdsState = state): boolean {
  return s.roiRun !== null && s.roiRun.phase === 'confirming';
}

export function roiWaitKey(s: EdsState = state): string {
  const gen = s.roiAsk?.gen ?? s.roiAskGen;
  return `${s.roiStudyId ?? ''}:${s.roiRun === null ? '' : s.roiRun.i}:${gen}`;
}

export function roiSurveyWaitKey(s: EdsState = state): string {
  const gen = s.roiSurvey?.gen ?? s.roiSurveyGen;
  return `${s.roiStudyId ?? ''}:survey:${gen}`;
}

export function roiSurveying(s: EdsState = state): boolean {
  return s.roiSurvey !== null && s.roiSurvey.phase === 'surveying';
}

export function roiSurveyParked(s: EdsState = state): boolean {
  return s.roiSurvey !== null && s.roiSurvey.phase === 'parked';
}

export const SURVEY_NEEDS_A_PASS =
  'no survey pass has finished yet — accepting now would lock a dwell of zero. Add a pass, or skip the survey';

export function surveyAcceptReason(s: EdsState = state): string | null {
  const survey = s.roiSurvey;
  if (survey === null || survey.phase !== 'parked') return null;
  if (survey.passes === 0) return SURVEY_NEEDS_A_PASS;
  const ceiling = survey.maxPasses ?? surveyMaxPasses(survey.surveyDwellS);
  if (survey.passes > ceiling) {
    const locked = survey.effectiveDwellS ?? survey.passes * survey.surveyDwellS;
    return `accepting ${survey.passes} passes would lock a map dwell of ${locked} s/px, past the ${MAP_DWELL_MAX_S} s/px a map may be asked for — at ${survey.surveyDwellS} s/px the survey can lock at most ${ceiling} passes`;
  }
  return null;
}

export function roiPass(s: EdsState = state): RoiPass | null {
  return s.roiRun === null ? null : PHASE_PASS[s.roiRun.phase];
}

export function roiStalledAcquire(s: EdsState = state): boolean {
  return s.roiError !== null && roiPass(s) === 'acquire';
}

export function roiSkippable(s: EdsState = state): boolean {
  return roiAwaiting(s) || roiStalledAcquire(s);
}

/* Deliberately permissive during mapping: the backend consumes a queued
   abort between pump steps, right after the blocking map returns. */
export function roiAbortable(s: EdsState = state): boolean {
  return s.roiRun !== null;
}

export function roiAbortQueues(s: EdsState = state): boolean {
  return s.roiRun !== null && s.roiRun.phase === 'mapping' && !roiStalledAcquire(s);
}

export function roiConfirmedCount(s: EdsState = state): number {
  return s.roiMarkers.filter((m) => m.status === 'confirmed').length;
}

export function roiRemainingSeconds(s: EdsState = state): number {
  const run = s.roiRun;
  const from = run !== null && PHASE_PASS[run.phase] === 'acquire' ? run.i - 1 : 0;
  let total = 0;
  s.roiMarkers.forEach((m, idx) => {
    if (idx < from || m.status !== 'confirmed') return;
    total += mapSecondsCorrected(
      m.scanW ?? s.roiScanW,
      m.scanH ?? s.roiScanH,
      m.dwellS ?? s.roiDwellS,
      s.roiDriftCorrect,
    );
  });
  return total;
}

export function roiMarkersOf(s: EdsState = state): RoiMarker[] {
  if (s.roiMarkers.length > 0) return s.roiMarkers;
  if (s.mode !== 'roi') return [];
  return selectedBlobs(s).map((b) => ({
    x: b.x,
    y: b.y,
    status: 'pending' as RoiMarkerStatus,
    runId: null,
    mag: null,
    scanW: null,
    scanH: null,
    dwellS: null,
  }));
}

function blankMarker(): RoiMarker {
  return {
    x: null,
    y: null,
    status: 'pending',
    runId: null,
    mag: null,
    scanW: null,
    scanH: null,
    dwellS: null,
  };
}

function planMarkers(n: number): RoiMarker[] {
  if (state.roiMarkers.length === n) return state.roiMarkers;
  return Array.from({ length: n }, blankMarker);
}

function focusMarkers(
  markers: RoiMarker[],
  i: number,
  x: number | null,
  y: number | null,
): RoiMarker[] {
  return markers.map((m, idx) => {
    if (idx !== i - 1) {
      return m.status === 'active' ? { ...m, status: 'pending' as RoiMarkerStatus } : m;
    }
    const at = x !== null && y !== null ? { x, y } : {};
    if (m.status === 'mapped' || m.status === 'skipped' || m.status === 'confirmed') {
      return { ...m, ...at };
    }
    return { ...m, ...at, status: 'active' as RoiMarkerStatus };
  });
}

function markRoi(markers: RoiMarker[], index: number, patch: Partial<RoiMarker>): RoiMarker[] {
  return markers.map((m, i) => (i === index ? { ...m, ...patch } : m));
}

export interface RoiStudyOptions {
  magMode?: RoiMagMode;
  pointMag?: (number | null)[];
  driftCorrect?: boolean;
  dwellSurvey?: boolean;
  surveyDwellS?: number;
}

/**
 * The one rule for what counts as a remembered magnification.
 *
 * Exported because the wizard has to apply it when it *loads* a saved set, not
 * only when it dispatches: a value this rejects is not remembered, and a screen
 * that counted it as remembered would tell the operator the loop will not stop
 * where it is about to.
 */
export function cleanRoiMag(value: number | null): number | null {
  if (value === null || !Number.isFinite(value)) return null;
  if (value < ROI_MAG_MIN || value > ROI_MAG_MAX) return null;
  return value;
}

export function startRoiStudy(options?: RoiStudyOptions): void {
  if (!allowRoi()) return;
  if (roiBusy() || studyBusy()) return;
  const points = selectedBlobs();
  if (points.length === 0 || points.length > MAX_STUDY_POINTS) return;
  const magMode = options?.magMode ?? null;
  const asked = options?.pointMag ?? null;
  const pointMag =
    asked !== null && asked.length === points.length ? asked.map(cleanRoiMag) : null;
  const clientRef = nextClientRef();
  const note = state.note.trim();
  const { scanW, scanH, mapDwellS } = state;
  const driftCorrect =
    (options?.driftCorrect ?? state.driftCorrect) && driftCapable(store.get());
  const askedSurveyDwell = cleanSurveyDwell(options?.surveyDwellS ?? state.surveyDwellS);
  const surveyDwellS = askedSurveyDwell ?? SURVEY_DWELL_DEFAULT_S;
  const dwellSurvey = options?.dwellSurvey ?? state.dwellSurvey;
  cancelRoiStartWatch();
  cancelRoiActWatch();
  cancelRoiAbortWatch();
  if (state.roiStudyId !== null) supersededStudies.add(state.roiStudyId);
  set({
    roiPending: true,
    roiActing: false,
    roiAborting: false,
    roiStartRef: clientRef,
    roiActRef: null,
    roiAbortRef: null,
    roiSkipping: null,
    roiStudyId: null,
    roiRun: null,
    roiResult: null,
    roiError: null,
    roiRefused: null,
    roiAsk: null,
    roiAskGen: 0,
    roiMagContext: null,
    roiMapTarget: null,
    roiScanW: scanW,
    roiScanH: scanH,
    roiDwellS: mapDwellS,
    roiDriftCorrect: driftCorrect,
    roiSurvey: null,
    roiSurveyGen: 0,
    roiSurveyResult: null,
    roiSurveyDwellS: dwellSurvey ? surveyDwellS : null,
    roiLockedDwellS: null,
    roiMarkers: points.map((b) => ({
      x: b.x,
      y: b.y,
      status: 'pending' as RoiMarkerStatus,
      runId: null,
      mag: null,
      scanW: null,
      scanH: null,
      dwellS: null,
    })),
    mode: 'roi',
    expanded: true,
  });
  roiStartWatch = watchOutcome(clientRef, ROI_START_GRACE_S, () => {
    roiStartWatch = null;
    if (state.roiStartRef !== clientRef) return;
    set({ roiPending: false, roiStartRef: null, roiMarkers: [] });
  });
  void dispatchCommand(
    'roi_study',
    {
      x_px: points.map((b) => b.x),
      y_px: points.map((b) => b.y),
      scan_w: scanW,
      scan_h: scanH,
      eds_dwell_s: mapDwellS,
      ...(dwellSurvey ? { dwell_survey: true, survey_dwell_s: surveyDwellS } : {}),
      ...(driftCorrect ? { drift_correct: true } : {}),
      ...(magMode !== null ? { mag_mode: magMode } : {}),
      ...(pointMag !== null ? { point_mag: pointMag } : {}),
      ...(note ? { note } : {}),
    },
    clientRef,
  );
}

function failureReason(clientRef: string, fallback: string): string {
  const row = store.get().commands.find((r) => r.clientRef === clientRef);
  return row?.reason ?? fallback;
}

function roiRefusalReason(clientRef: string): string {
  return failureReason(clientRef, 'the companion refused this step');
}

export function confirmRoiStudy(): void {
  if (!allowRoiStep()) return;
  if (!roiAwaiting() || state.roiActing || state.roiAborting) return;
  const run = state.roiRun;
  if (!run) return;
  const clientRef = nextClientRef();
  const { roiScanW, roiScanH, roiDwellS } = state;
  cancelRoiActWatch();
  set({
    roiActing: true,
    roiActRef: clientRef,
    roiError: null,
    roiRefused: null,
    roiMarkers: markRoi(planMarkers(run.n), run.i - 1, {
      scanW: roiScanW,
      scanH: roiScanH,
      dwellS: roiDwellS,
    }),
  });
  roiActWatch = watchOutcome(clientRef, ROI_ACT_GRACE_S, (rejected) => {
    roiActWatch = null;
    if (state.roiActRef !== clientRef) return;
    set({
      roiActing: false,
      roiActRef: null,
      roiRefused: rejected ? roiRefusalReason(clientRef) : state.roiRefused,
    });
  });
  void dispatchCommand(
    'roi_study_continue',
    { i: run.i, pass: 'setup', scan_w: roiScanW, scan_h: roiScanH, eds_dwell_s: roiDwellS },
    clientRef,
  );
}

function sendSurveyVerdict(verdict: 'pass' | 'accept'): void {
  if (!allowRoiStep()) return;
  const survey = state.roiSurvey;
  if (survey === null || survey.phase !== 'parked') return;
  if (state.roiActing || state.roiAborting) return;
  if (verdict === 'accept' && surveyAcceptReason() !== null) return;
  const clientRef = nextClientRef();
  cancelRoiActWatch();
  set({ roiActing: true, roiActRef: clientRef, roiRefused: null });
  roiActWatch = watchOutcome(clientRef, ROI_ACT_GRACE_S, (rejected) => {
    roiActWatch = null;
    if (state.roiActRef !== clientRef) return;
    set({
      roiActing: false,
      roiActRef: null,
      roiRefused: rejected ? roiRefusalReason(clientRef) : state.roiRefused,
    });
  });
  void dispatchCommand(
    'roi_study_continue',
    { i: survey.i, pass: 'setup', survey_verdict: verdict, passes: survey.passes },
    clientRef,
  );
}

export function addRoiSurveyPass(): void {
  sendSurveyVerdict('pass');
}

export function acceptRoiSurvey(): void {
  sendSurveyVerdict('accept');
}

export function skipRoiSurvey(): void {
  if (!allowRoiStep()) return;
  const survey = state.roiSurvey;
  if (survey === null || survey.phase !== 'parked') return;
  if (state.roiActing || state.roiAborting) return;
  const clientRef = nextClientRef();
  cancelRoiActWatch();
  set({ roiActing: true, roiActRef: clientRef, roiRefused: null });
  roiActWatch = watchOutcome(clientRef, ROI_ACT_GRACE_S, (rejected) => {
    roiActWatch = null;
    if (state.roiActRef !== clientRef) return;
    set({
      roiActing: false,
      roiActRef: null,
      roiRefused: rejected ? roiRefusalReason(clientRef) : state.roiRefused,
    });
  });
  void dispatchCommand('roi_study_skip', { i: survey.i, pass: 'setup' }, clientRef);
}

export function skipRoiStudy(): void {
  if (!allowRoiStep()) return;
  if (!roiSkippable() || state.roiActing || state.roiAborting) return;
  const run = state.roiRun;
  if (!run) return;
  const clientRef = nextClientRef();
  const pass = PHASE_PASS[run.phase];
  const stalled = roiStalledAcquire();
  cancelRoiActWatch();
  set({
    roiActing: true,
    roiActRef: clientRef,
    roiError: stalled ? state.roiError : null,
    roiRefused: null,
    roiSkipping: run.i,
  });
  roiActWatch = watchOutcome(clientRef, ROI_ACT_GRACE_S, (rejected) => {
    roiActWatch = null;
    if (state.roiActRef !== clientRef) return;
    set({
      roiActing: false,
      roiActRef: null,
      roiSkipping: null,
      roiRefused: rejected ? roiRefusalReason(clientRef) : state.roiRefused,
    });
  });
  void dispatchCommand('roi_study_skip', { i: run.i, pass }, clientRef);
}

/* Abort is not gated on `roi_study`, for the reason given on
   `abortPointStudy`: the capability describes starting a study, and the kernel
   applies no capability check to `abort_workflow`. */
export function abortRoiStudy(): void {
  if (!canAcquireNow()) return;
  if (!roiAbortable() || state.roiAborting) return;
  const clientRef = nextClientRef();
  const run = state.roiRun;
  const marker = run === null ? undefined : state.roiMarkers[run.i - 1];
  /* A queued abort is only consumed after the running map returns, so its
     grace must span that map — a flat constant would clear roiAborting
     mid-map and re-offer the button while the command is still pending. */
  const grace = roiAbortQueues()
    ? mapSecondsCorrected(
        marker?.scanW ?? state.roiScanW,
        marker?.scanH ?? state.roiScanH,
        marker?.dwellS ?? state.roiDwellS,
        state.roiDriftCorrect,
      ) + ROI_ABORT_GRACE_S
    : ROI_ABORT_GRACE_S;
  cancelRoiAbortWatch();
  set({ roiAborting: true, roiAbortRef: clientRef, roiRefused: null });
  roiAbortWatch = watchOutcome(clientRef, grace, (rejected) => {
    roiAbortWatch = null;
    if (state.roiAbortRef !== clientRef) return;
    set({
      roiAborting: false,
      roiAbortRef: null,
      roiRefused: rejected ? roiRefusalReason(clientRef) : state.roiRefused,
    });
  });
  void dispatchCommand('abort_workflow', {}, clientRef);
}

/**
 * A lost kernel can never answer the point handoff, and never will.
 *
 * The card offers Continue and Skip against a step nothing is left to run, so it
 * comes down rather than sitting there gated. The wait parks back at
 * `centering` — the phase the loop passes through on its way to the ask — so a
 * kernel that reattaches and republishes the same `awaiting` is adopted as an
 * advance rather than dropped as a replay. The study itself is the companion's
 * to end: the run, its markers and the start handshake are left alone.
 */
export function clearRoiWait(): void {
  const run = state.roiRun;
  const waiting = run !== null && (run.phase === 'awaiting' || run.phase === 'confirming');
  const parked = state.roiSurvey !== null && state.roiSurvey.phase === 'parked';
  if (
    !waiting &&
    !parked &&
    state.roiAsk === null &&
    !state.roiActing &&
    !state.roiAborting &&
    state.roiSkipping === null
  ) {
    return;
  }
  cancelRoiActWatch();
  cancelRoiAbortWatch();
  set({
    roiActing: false,
    roiAborting: false,
    roiActRef: null,
    roiAbortRef: null,
    roiSkipping: null,
    roiAsk: null,
    ...(parked ? { roiSurvey: null } : {}),
    ...(run !== null && waiting ? { roiRun: { ...run, phase: 'centering' as RoiPhase } } : {}),
  });
}

function adoptStudy(study: string): boolean {
  if (state.roiStudyId === study) return true;
  if (supersededStudies.has(study)) return false;
  if (state.roiStudyId === null) {
    set({ roiStudyId: study });
    return true;
  }
  supersededStudies.add(state.roiStudyId);
  cancelRoiStartWatch();
  cancelRoiActWatch();
  cancelRoiAbortWatch();
  set({
    roiStudyId: study,
    roiPending: false,
    roiActing: false,
    roiAborting: false,
    roiStartRef: null,
    roiActRef: null,
    roiAbortRef: null,
    roiSkipping: null,
    roiRun: null,
    roiResult: null,
    roiError: null,
    roiRefused: null,
    roiAsk: null,
    roiAskGen: 0,
    roiMagContext: null,
    roiMapTarget: null,
    roiMarkers: [],
    roiSurvey: null,
    roiSurveyGen: 0,
    roiSurveyResult: null,
    roiSurveyDwellS: null,
    roiLockedDwellS: null,
  });
  return true;
}

function roiSettled(): boolean {
  return state.roiRun === null && state.roiResult !== null;
}

function phaseOf(ev: RoiEvent): RoiPhase | null {
  if (ev.kind === 'done' || ev.kind === 'aborted') return null;
  if (ev.kind === 'surveying' || ev.kind === 'dwell_survey' || ev.kind === 'surveyed') return null;
  if (ev.kind !== 'error') return ev.kind;
  /* An error parks by ITS OWN pass, never the run's: an acquire error
     always lands at restoring (a within-step regression the stall
     carve-out permits), a setup error back at awaiting. */
  return ev.pass === 'acquire' ? 'restoring' : 'awaiting';
}

function finishRoiStudy(ev: Extract<RoiEvent, { kind: 'done' }>): void {
  cancelRoiStartWatch();
  cancelRoiActWatch();
  cancelRoiAbortWatch();
  const markers = planMarkers(ev.n).map((m, idx) => {
    const runId = idx < ev.runIds.length ? ev.runIds[idx] : null;
    return runId
      ? { ...m, status: 'mapped' as RoiMarkerStatus, runId }
      : { ...m, status: 'skipped' as RoiMarkerStatus, runId: null };
  });
  set({
    roiPending: false,
    roiActing: false,
    roiAborting: false,
    roiStartRef: null,
    roiActRef: null,
    roiAbortRef: null,
    roiSkipping: null,
    roiRun: null,
    roiError: null,
    roiRefused: null,
    roiAsk: null,
    roiMagContext: null,
    roiMapTarget: null,
    roiSurvey: null,
    roiResult: {
      status: 'done',
      i: null,
      n: ev.n,
      runIds: ev.runIds,
      skipped: ev.skipped,
      surveyRunIds: ev.surveyRunIds,
      surveyDwellS: ev.surveyDwellS,
      surveyEdsDwellS: ev.edsDwellS,
      lockedDwellS: ev.lockedDwellS,
      at: Date.now() / 1000,
    },
    roiMarkers: markers,
    expanded: true,
  });
}

function endRoiStudy(ev: Extract<RoiEvent, { kind: 'aborted' }>): void {
  cancelRoiStartWatch();
  cancelRoiActWatch();
  cancelRoiAbortWatch();
  const markers = planMarkers(ev.n).map((m) =>
    m.status === 'active' ? { ...m, status: 'pending' as RoiMarkerStatus } : m,
  );
  set({
    roiPending: false,
    roiActing: false,
    roiAborting: false,
    roiStartRef: null,
    roiActRef: null,
    roiAbortRef: null,
    roiSkipping: null,
    roiRun: null,
    roiError: null,
    roiRefused: null,
    roiAsk: null,
    roiMagContext: null,
    roiMapTarget: null,
    roiSurvey: null,
    roiResult: {
      status: 'aborted',
      i: ev.i,
      n: ev.n,
      runIds: markers.map((m) => m.runId),
      skipped: markers.filter((m) => m.status === 'skipped').length,
      surveyRunIds: state.roiSurvey?.runIds ?? state.roiSurveyResult?.runIds ?? [],
      surveyDwellS: state.roiSurveyDwellS,
      surveyEdsDwellS: state.roiLockedDwellS ?? state.roiDwellS,
      lockedDwellS: state.roiLockedDwellS,
      at: Date.now() / 1000,
    },
    roiMarkers: markers,
    expanded: true,
  });
}

function surveyDwellOf(asked: number | null): number {
  return asked ?? state.roiSurvey?.surveyDwellS ?? state.roiSurveyDwellS ?? state.roiDwellS;
}

function applySurveying(ev: Extract<RoiEvent, { kind: 'surveying' }>): void {
  cancelRoiStartWatch();
  cancelRoiActWatch();
  const dwell = surveyDwellOf(ev.surveyDwellS);
  const done = Math.max(0, ev.passes - 1);
  set({
    mode: 'roi',
    expanded: true,
    roiPending: false,
    roiStartRef: null,
    roiActing: false,
    roiActRef: null,
    roiRefused: null,
    roiError: null,
    roiAsk: null,
    roiSurveyDwellS: dwell,
    roiSurvey: {
      phase: 'surveying',
      i: ev.i,
      n: ev.n,
      gen: state.roiSurveyGen,
      passes: done,
      surveyDwellS: dwell,
      effectiveDwellS: done * dwell,
      nextDwellS: (done + 1) * dwell,
      maxPasses: surveyMaxPasses(dwell),
      runIds: state.roiSurvey?.runIds ?? [],
      runId: ev.runId,
      at: Date.now() / 1000,
    },
  });
}

// The gen rule: a park that follows a non-parked phase (a pass just ran, or
// an error handed the survey back) is a NEW wait — the card remounts, resets
// its local state and takes focus. A repeat publication of the same park is
// a heartbeat and keeps the mount. Mirrors the teach/roi wait-generation
// convention.
// A repeat park (same region, same pass count) is a heartbeat: it must keep
// the in-flight verdict and its watchdog, or the 5 s republish would re-arm
// the buttons under a click that has not resolved. Anything else is a new
// wait — gen bumps, the card remounts. Same convention as review.ts sameWait.
function sameSurveyWait(
  prev: RoiSurvey | null,
  ev: Extract<RoiEvent, { kind: 'dwell_survey' }>,
): boolean {
  return (
    prev !== null && prev.phase === 'parked' && prev.i === ev.i && prev.passes === ev.passes
  );
}

function applySurveyPark(ev: Extract<RoiEvent, { kind: 'dwell_survey' }>): void {
  cancelRoiStartWatch();
  const repeat = sameSurveyWait(state.roiSurvey, ev);
  if (!repeat) cancelRoiActWatch();
  const dwell = surveyDwellOf(ev.surveyDwellS);
  const gen = repeat ? state.roiSurveyGen : state.roiSurveyGen + 1;
  set({
    mode: 'roi',
    expanded: true,
    roiPending: false,
    roiStartRef: null,
    roiActing: repeat ? state.roiActing : false,
    roiActRef: repeat ? state.roiActRef : null,
    roiRefused: repeat ? state.roiRefused : null,
    roiAsk: null,
    roiSurveyGen: gen,
    roiSurveyDwellS: dwell,
    roiSurvey: {
      phase: 'parked',
      i: ev.i,
      n: ev.n,
      gen,
      passes: ev.passes,
      surveyDwellS: dwell,
      effectiveDwellS: ev.effectiveDwellS ?? ev.passes * dwell,
      nextDwellS: ev.nextDwellS ?? (ev.passes + 1) * dwell,
      maxPasses: ev.maxPasses ?? surveyMaxPasses(dwell),
      runIds: ev.runIds,
      runId: null,
      at: Date.now() / 1000,
    },
  });
}

function applySurveyed(ev: Extract<RoiEvent, { kind: 'surveyed' }>): void {
  cancelRoiStartWatch();
  cancelRoiActWatch();
  const dwell = ev.edsDwellS ?? state.roiDwellS;
  set({
    mode: 'roi',
    expanded: true,
    roiPending: false,
    roiStartRef: null,
    roiActing: false,
    roiActRef: null,
    roiRefused: null,
    roiError: null,
    roiSurvey: null,
    roiSurveyDwellS: ev.surveyDwellS ?? state.roiSurveyDwellS,
    roiLockedDwellS: ev.locked ? dwell : null,
    roiDwellS: dwell,
    roiMarkers: state.roiMarkers.map((m) => ({ ...m, dwellS: dwell })),
    roiSurveyResult: {
      i: ev.i,
      n: ev.n,
      passes: ev.passes,
      runIds: ev.runIds,
      surveyDwellS: ev.surveyDwellS ?? state.roiSurveyDwellS,
      edsDwellS: dwell,
      locked: ev.locked,
      at: Date.now() / 1000,
    },
  });
}

export function applyRoiStudy(ev: RoiEvent): void {
  if (!adoptStudy(ev.study)) return;
  if (roiSettled()) return;
  if (ev.kind === 'surveying') {
    applySurveying(ev);
    return;
  }
  if (ev.kind === 'dwell_survey') {
    applySurveyPark(ev);
    return;
  }
  if (ev.kind === 'surveyed') {
    applySurveyed(ev);
    return;
  }
  // An error while a survey is live belongs to the survey, not the region:
  // letting the generic stall path run would flip the run to awaiting and
  // show the region handoff card mid-survey. The gen bump makes the re-park
  // that follows a fresh wait, so the card remounts with the error visible.
  if (ev.kind === 'error' && state.roiSurvey !== null) {
    cancelRoiActWatch();
    const gen = state.roiSurveyGen + 1;
    set({
      roiError: ev.reason,
      roiActing: false,
      roiActRef: null,
      roiSurveyGen: gen,
      roiSurvey: { ...state.roiSurvey, gen },
    });
    return;
  }
  if (ev.kind === 'done') {
    finishRoiStudy(ev);
    return;
  }
  if (ev.kind === 'aborted') {
    endRoiStudy(ev);
    return;
  }

  const run = state.roiRun;
  const phase = phaseOf(ev);
  if (phase === null) return;
  const step: RoiStep = { phase, i: ev.i };
  const delta = run === null ? 1 : stepDelta(step, run);
  /* The only permitted phase regression: an error at the CURRENT (pass, i)
     is the legitimate stall. Any lower (pass, i) — errors included — is a
     stale replay and is dropped. */
  const stall =
    ev.kind === 'error' && run !== null && ev.pass === PHASE_PASS[run.phase] && ev.i === run.i;
  if (delta < 0 && !stall) return;

  /* An accepted stall has delta <= 0 but must still count as advancement:
     it has to release roiActing (and its watcher) or Skip stays disabled
     on the very stall it exists for. */
  const advanced = run === null || delta > 0 || ev.kind === 'error';

  cancelRoiStartWatch();
  if (advanced) cancelRoiActWatch();

  const skipping = state.roiSkipping;
  const skipDone = skipping !== null && ev.i !== skipping;
  const skipLost = skipping !== null && ev.kind === 'error' && ev.i === skipping;

  let markers = planMarkers(ev.n);
  if (skipDone) markers = markRoi(markers, skipping - 1, { status: 'skipped', runId: null });

  const patch: Partial<EdsState> = {
    mode: 'roi',
    roiPending: false,
    roiStartRef: null,
    expanded: true,
  };
  if (advanced) {
    patch.roiActing = false;
    patch.roiActRef = null;
    patch.roiRefused = null;
  }
  if (skipDone || skipLost) patch.roiSkipping = null;
  if (state.roiMapTarget === null && PHASE_PASS[phase] === 'acquire') {
    patch.roiMapTarget = markers.filter(
      (m) => m.status === 'confirmed' || m.status === 'mapped',
    ).length;
  }

  if (ev.kind === 'centering') {
    patch.roiRun = {
      phase: 'centering',
      i: ev.i,
      n: ev.n,
      runId: run?.runId ?? null,
      startedAt: Date.now() / 1000,
    };
    patch.roiError = null;
    patch.roiAsk = null;
    patch.roiMarkers = focusMarkers(markers, ev.i, null, null);
  } else if (ev.kind === 'awaiting') {
    patch.roiRun = {
      phase: 'awaiting',
      i: ev.i,
      n: ev.n,
      runId: null,
      startedAt: Date.now() / 1000,
    };
    patch.roiError = run !== null && run.i === ev.i ? state.roiError : null;
    const ask = state.roiAsk;
    const repeat =
      ask !== null && !ask.auto && ask.i === ev.i && ask.gen === state.roiAskGen;
    const gen = repeat ? ask.gen : state.roiAskGen + 1;
    patch.roiAskGen = gen;
    patch.roiMagContext = {
      referenceMag: ev.referenceMag,
      magModes: ev.magModes,
      magRestores: ev.magRestores,
    };
    patch.roiAsk = {
      i: ev.i,
      n: ev.n,
      gen,
      auto: false,
      mag: ev.mag,
      referenceMag: ev.referenceMag,
      magMode: ev.magMode,
      magModes: ev.magModes,
      magRestores: ev.magRestores,
      x: ev.x,
      y: ev.y,
      at: Date.now() / 1000,
    };
    patch.roiMarkers = focusMarkers(markers, ev.i, ev.x, ev.y);
    if (ev.scanW !== null) patch.roiScanW = ev.scanW;
    if (ev.scanH !== null) patch.roiScanH = ev.scanH;
    if (ev.dwellS !== null) patch.roiDwellS = ev.dwellS;
  } else if (ev.kind === 'confirming') {
    patch.roiRun = {
      phase: 'confirming',
      i: ev.i,
      n: ev.n,
      runId: null,
      startedAt: Date.now() / 1000,
    };
    patch.roiError = null;
    const context = state.roiMagContext;
    patch.roiAsk = {
      i: ev.i,
      n: ev.n,
      gen: state.roiAskGen,
      auto: true,
      mag: ev.mag,
      referenceMag: context?.referenceMag ?? null,
      magMode: ev.magMode,
      magModes: context?.magModes ?? [],
      magRestores: context?.magRestores ?? null,
      x: null,
      y: null,
      at: Date.now() / 1000,
    };
    patch.roiMarkers = focusMarkers(markers, ev.i, null, null);
  } else if (ev.kind === 'confirmed') {
    patch.roiRun = {
      phase: 'confirmed',
      i: ev.i,
      n: ev.n,
      runId: null,
      startedAt: Date.now() / 1000,
    };
    patch.roiError = null;
    patch.roiAsk = null;
    patch.roiMarkers = markRoi(markers, ev.i - 1, {
      status: 'confirmed',
      mag: ev.mag,
      scanW: markers[ev.i - 1]?.scanW ?? state.roiScanW,
      scanH: markers[ev.i - 1]?.scanH ?? state.roiScanH,
      dwellS: markers[ev.i - 1]?.dwellS ?? state.roiDwellS,
    });
  } else if (ev.kind === 'restoring') {
    patch.roiRun = {
      phase: 'restoring',
      i: ev.i,
      n: ev.n,
      runId: null,
      startedAt: Date.now() / 1000,
    };
    patch.roiError = null;
    patch.roiAsk = null;
    patch.roiMarkers = focusMarkers(markers, ev.i, null, null);
  } else if (ev.kind === 'mapping') {
    patch.roiRun = {
      phase: 'mapping',
      i: ev.i,
      n: ev.n,
      runId: ev.runId,
      startedAt: Date.now() / 1000,
    };
    patch.roiError = null;
    patch.roiAsk = null;
    patch.roiMarkers = focusMarkers(markers, ev.i, null, null);
  } else if (ev.kind === 'mapped') {
    patch.roiRun = {
      phase: 'mapped',
      i: ev.i,
      n: ev.n,
      runId: ev.runId,
      startedAt: Date.now() / 1000,
    };
    patch.roiError = null;
    patch.roiAsk = null;
    patch.roiMarkers = markRoi(focusMarkers(markers, ev.i, null, null), ev.i - 1, {
      status: 'mapped',
      runId: ev.runId,
    });
  } else {
    patch.roiRun = {
      phase,
      i: ev.i,
      n: ev.n,
      runId: run?.runId ?? null,
      startedAt: Date.now() / 1000,
    };
    patch.roiError = ev.reason;
    patch.roiAskGen = state.roiAskGen + 1;
    patch.roiMarkers = focusMarkers(markers, ev.i, null, null);
  }

  set(patch);
}

/* --------------------------------------------------------------- writers --- */

export function pushSpectrum(spectrum: EdsSpectrum): void {
  const spectra = [spectrum, ...state.spectra].slice(0, SPECTRA_CAP);
  set({ spectra, selected: 0, pending: null, expanded: true });
}

export interface MapProgress {
  scanW: number;
  scanH: number;
  etaS: number | null;
  /**
   * null means "this publication didn't say" — the per-pixel progress rows
   * omit drift_correct, and treating that as false would blank the band line
   * every second between bands. Carried forward from the last row that spoke.
   */
  driftCorrect: boolean | null;
  band: EdsMapBand | null;
}

// The dwell is recovered as etaS / pixels from the START publication only —
// valid because band publications carry no eta, so a non-null etaS here is
// always the whole map's, never one band's.
function plannedBands(
  progress: MapProgress,
  previous: EdsMapRun | null,
  driftCorrect: boolean,
): number | null {
  if (!driftCorrect) return null;
  if (previous !== null && previous.bands !== null) return previous.bands;
  const pixels = progress.scanW * progress.scanH;
  if (progress.etaS === null || pixels <= 0) return null;
  const dwellS = progress.etaS / pixels;
  if (!(dwellS > 0)) return null;
  return driftBands(progress.scanW, progress.scanH, dwellS);
}

export function setMapRunning(progress: MapProgress): void {
  const held = state.mapRun;
  const previous =
    held !== null && held.scanW === progress.scanW && held.scanH === progress.scanH
      ? held
      : null;
  const driftCorrect = progress.driftCorrect ?? previous?.driftCorrect ?? false;
  set({
    mapPending: false,
    mapError: null,
    mapRun: {
      scanW: progress.scanW,
      scanH: progress.scanH,
      etaS: progress.etaS ?? previous?.etaS ?? null,
      startedAt: previous?.startedAt ?? Date.now() / 1000,
      driftCorrect,
      bands: plannedBands(progress, previous, driftCorrect),
      band: progress.band ?? previous?.band ?? null,
    },
    expanded: true,
  });
}

export function setBlobs(found: { x: number; y: number; r: number }[]): void {
  const blobs = found.map((b) => {
    blobSeq += 1;
    return {
      id: blobSeq,
      x: b.x,
      y: b.y,
      r: b.r,
      selected: true,
      done: false,
      manual: false,
    };
  });
  set({
    blobs,
    detectPending: false,
    detectedAt: Date.now() / 1000,
    study: null,
    expanded: true,
    mode: state.mode === 'off' ? 'points' : state.mode,
  });
  if (state.runImmediately && blobs.length > 0) startPointStudy();
}

export function setStudyRunning(run: PointStudyRun): void {
  set({ studyPending: false, studyRun: run, expanded: true });
}

export function markPointDone(x: number, y: number): void {
  set({
    blobs: state.blobs.map((b) =>
      !b.done && Math.abs(b.x - x) < 0.5 && Math.abs(b.y - y) < 0.5
        ? { ...b, done: true }
        : b,
    ),
  });
}

/**
 * Reconcile the point flags against the count the terminal reports.
 *
 * The per-point publications mark each point as it lands, but the terminal is
 * the authority: an abort taken right after a spectrum finished can arrive
 * before — or instead of — that point's own publication, leaving a spectrum
 * that was archived looking uncollected and inviting a second dose on it.
 * Points past `collected` are forced back to false for the same reason in
 * reverse: nothing should look collected that the run did not reach.
 */
function markCollected(blobs: BlobPoint[], collected: number): BlobPoint[] {
  let at = 0;
  return blobs.map((b) => {
    if (!b.selected) return b;
    const done = at < collected;
    at += 1;
    return b.done === done ? b : { ...b, done };
  });
}

export function setStudyDone(result: PointStudyResult): void {
  set({
    studyPending: false,
    studyAborting: false,
    studyAbortRef: null,
    studyDwellS: null,
    studyRun: null,
    study: result,
    expanded: true,
    blobs:
      result.status === 'done'
        ? state.blobs.map((b) => (b.selected ? { ...b, done: true } : b))
        : markCollected(state.blobs, result.i),
  });
}

export interface StudyFailure {
  runId: string | null;
  reason: string;
  i: number;
  n: number;
}

export function setStudyFailed(failure?: StudyFailure): void {
  set({
    studyPending: false,
    studyAborting: false,
    studyAbortRef: null,
    studyDwellS: null,
    studyRun: null,
    ...(failure === undefined
      ? {}
      : {
          study: {
            runId: failure.runId,
            status: 'error' as PointTerminal,
            reason: failure.reason,
            i: failure.i,
            n: failure.n,
            totalCounts: [],
            at: Date.now() / 1000,
          },
          blobs: markCollected(state.blobs, failure.i),
        }),
  });
}

export function setMapDone(result: EdsMapResult): void {
  set({
    mapPending: false,
    mapRun: null,
    mapError: null,
    map: result,
    roi: result.roi ?? state.roi,
    expanded: true,
  });
}
