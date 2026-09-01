export type AfMethod = 'variance' | 'bayes' | 'off';

export const TILT_SETTLE_S = 8;
export const FEED_FORWARD_S = 2;
// The one figure in this model with no line of code behind it: the residual
// loop itself has no sleeps (each iteration is one acquire + one beam-shift
// write), so this stands in for phase-correlation compute and shift settle.
// Everything else here is priced off run_tracked_tilt_series' actual path.
export const RESIDUAL_OVERHEAD_S = 3;
export const DEFAULT_FRAME_SIDE = 1024;

export const AF_DEFAULTS = {
  coarseHalfRangeNm: 200,
  coarseStepNm: 25,
  fineStepNm: 5,
  maxHalfRangeNm: 300,
  restoreIfWorse: true,
  bayesIterations: 10,
  ucbFactor: 2,
  earlyStopFactor: 0.9,
} as const;

export const CENTRING_DEFAULTS = {
  feedforwardMaxUm: 2,
  residualIters: 2,
  residualTolNm: 2,
  beamShiftWarnNm: 500,
} as const;

export const COARSE_MIN_NM = 50;
export const COARSE_MAX_NM = AF_DEFAULTS.maxHalfRangeNm;
export const COARSE_INCREMENT_NM = 25;
export const FINE_MIN_NM = 1;
export const FINE_MAX_NM = 20;
export const BAYES_MIN_ITERATIONS = 2;
export const BAYES_MAX_ITERATIONS = 40;

export interface TiltEstimateInput {
  angleCount: number;
  frameRows: number;
  frameCols: number;
  dwellUs: number;
  afDwellUs: number;
  alignDwellUs: number;
  predict: boolean;
  correct: boolean;
  afMethod: AfMethod;
  coarseHalfRangeNm: number;
  coarseStepNm: number;
  fineStepNm: number;
  fineHalfRangeNm: number;
  restoreIfWorse: boolean;
  bayesIterations: number;
  residualIters: number;
}

export interface TiltEstimate {
  angleCount: number;
  framePixels: number;
  probesPerStep: number;
  probeSeconds: number;
  alignSeconds: number;
  savedSeconds: number;
  tiltSeconds: number;
  feedForwardSeconds: number;
  autofocusSeconds: number;
  correctSeconds: number;
  firstStepSeconds: number;
  perStepSeconds: number;
  correctedSteps: number;
  seriesSeconds: number;
  probeFrames: number;
  alignFrames: number;
}

export type AfProbeInput = Pick<
  TiltEstimateInput,
  | 'afMethod'
  | 'coarseHalfRangeNm'
  | 'coarseStepNm'
  | 'fineStepNm'
  | 'fineHalfRangeNm'
  | 'restoreIfWorse'
  | 'bayesIterations'
>;

export function afProbeCount(input: AfProbeInput): number {
  if (input.afMethod === 'off') return 0;
  if (input.afMethod === 'bayes') {
    const iterations = Math.max(0, Math.round(input.bayesIterations));
    return iterations + 1;
  }
  const coarse =
    input.coarseStepNm > 0
      ? 2 * Math.floor(input.coarseHalfRangeNm / input.coarseStepNm) + 1
      : 1;
  const fine =
    input.fineStepNm > 0
      ? 2 * Math.floor(input.fineHalfRangeNm / input.fineStepNm) + 1
      : 0;
  return coarse + fine + (input.restoreIfWorse ? 1 : 0);
}

export function estimateTilt(input: TiltEstimateInput): TiltEstimate {
  const rows = Math.max(1, Math.round(input.frameRows));
  const cols = Math.max(1, Math.round(input.frameCols));
  const framePixels = rows * cols;
  const angleCount = Math.max(0, Math.round(input.angleCount));
  const probeSeconds = framePixels * Math.max(0, input.afDwellUs) * 1e-6;
  const alignSeconds = framePixels * Math.max(0, input.alignDwellUs) * 1e-6;
  const savedSeconds = framePixels * Math.max(0, input.dwellUs) * 1e-6;
  const probesPerStep = afProbeCount(input);
  const autofocusSeconds = probesPerStep * probeSeconds;
  const feedForwardSeconds = input.predict ? FEED_FORWARD_S : 0;
  const residualIters = Math.max(1, Math.round(input.residualIters));
  const correctSeconds = input.correct
    ? residualIters * alignSeconds + RESIDUAL_OVERHEAD_S
    : 0;
  const firstStepSeconds =
    TILT_SETTLE_S + feedForwardSeconds + autofocusSeconds + savedSeconds;
  const correctedSteps = input.correct ? Math.max(0, angleCount - 1) : 0;
  return {
    angleCount,
    framePixels,
    probesPerStep,
    probeSeconds,
    alignSeconds,
    savedSeconds,
    tiltSeconds: TILT_SETTLE_S,
    feedForwardSeconds,
    autofocusSeconds,
    correctSeconds,
    firstStepSeconds,
    perStepSeconds: firstStepSeconds + correctSeconds,
    correctedSteps,
    seriesSeconds: angleCount * firstStepSeconds + correctedSteps * correctSeconds,
    probeFrames: angleCount * probesPerStep,
    alignFrames: correctedSteps * (input.correct ? residualIters : 0),
  };
}
