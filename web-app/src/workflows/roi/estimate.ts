import { driftBands, mapSecondsCorrected, type RoiMagMode } from '../../eds';

export type RoiMagChoice = RoiMagMode | 'target_auto';

export const DWELL_LADDER_S = [0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60];
export const SCAN_LADDER = [4, 8, 16, 32, 64, 128, 256];

export interface RoiSettings {
  magMode: RoiMagMode;
  pointMag: (number | null)[];
}

export interface RoiEstimateInput {
  points: number;
  remembered: number;
  magMode: RoiMagChoice;
  scanW: number;
  scanH: number;
  dwellS: number;
  driftCorrect: boolean;
  surveyDwellS?: number | null;
}

export interface RoiEstimate {
  perMapSeconds: number;
  mapsSeconds: number;
  stops: number;
  spectraPerMap: number;
  bandsPerMap: number;
  surveyPassSeconds: number | null;
}

export function roiStops(points: number, remembered: number, magMode: RoiMagChoice): number {
  if (points <= 0) return 0;
  if (magMode === 'ask_once') return remembered >= points ? 0 : 1;
  return points;
}

export function estimateRoi(input: RoiEstimateInput): RoiEstimate {
  const bandsPerMap = driftBands(input.scanW, input.scanH, input.dwellS);
  const perMapSeconds = mapSecondsCorrected(
    input.scanW,
    input.scanH,
    input.dwellS,
    input.driftCorrect,
    bandsPerMap,
  );
  const surveyDwellS = input.surveyDwellS ?? null;
  return {
    perMapSeconds,
    mapsSeconds: perMapSeconds * input.points,
    stops: roiStops(input.points, input.remembered, input.magMode),
    spectraPerMap: input.scanW * input.scanH,
    bandsPerMap,
    surveyPassSeconds:
      surveyDwellS === null
        ? null
        : mapSecondsCorrected(input.scanW, input.scanH, surveyDwellS, false),
  };
}

export function ladderMove(ladder: number[], value: number, dir: 1 | -1): number {
  const low = ladder[0];
  const high = ladder[ladder.length - 1];
  if (dir === 1) return ladder.find((v) => v > value + 1e-9) ?? high;
  return [...ladder].reverse().find((v) => v < value - 1e-9) ?? low;
}

export function formatPointMag(mag: number | null): string {
  if (mag === null || !Number.isFinite(mag)) return 'none remembered';
  if (mag >= 1000) return `${Math.round(mag / 100) / 10} k×`;
  return `${Math.round(mag)}×`;
}
