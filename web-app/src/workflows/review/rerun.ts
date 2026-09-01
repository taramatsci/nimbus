import type { RoiMagMode } from '../../eds';
import type { RoiSettings } from '../roi/estimate';
import type { PointRecord, RunContents, RunDetail } from './types';

export interface RerunRegion {
  index: number;
  xPx: number | null;
  yPx: number | null;
  mag: number | null;
  asked: boolean;
  skipped: boolean;
}

export interface RoiRerun {
  kind: 'roi';
  magMode: RoiMagMode;
  magModeRaw: string;
  regions: RerunRegion[];
  settings: RoiSettings;
  scanW: number | null;
  scanH: number | null;
  dwellS: number | null;
  referenceMag: number | null;
}

export interface NoRerun {
  kind: 'none';
  reason: string;
}

export type Rerun = RoiRerun | NoRerun;

function num(record: PointRecord, key: string): number | null {
  const value = record[key];
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string') {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return null;
}

function flag(record: PointRecord, key: string): boolean {
  const value = num(record, key);
  return value !== null && value !== 0;
}

function text(record: PointRecord, key: string): string | null {
  const value = record[key];
  return typeof value === 'string' ? value : null;
}

function studyRecord(contents: RunContents): PointRecord | null {
  for (const event of contents.events) {
    if (event.point && 'n_rois' in event.point) return event.point;
  }
  return null;
}

function regionRecords(contents: RunContents): PointRecord[] {
  return contents.events
    .map((event) => event.point)
    .filter((point): point is PointRecord => point !== undefined && 'roi_index' in point)
    .sort((a, b) => (num(a, 'roi_index') ?? 0) - (num(b, 'roi_index') ?? 0));
}

function magOf(record: PointRecord): number | null {
  if (flag(record, 'remembered_mag_read')) {
    const remembered = num(record, 'remembered_mag');
    if (remembered !== null && remembered > 0) return remembered;
  }
  if (flag(record, 'confirmed')) {
    const confirmed = num(record, 'confirmed_mag');
    if (confirmed !== null && confirmed > 0) return confirmed;
  }
  return null;
}

export const NO_CONTENTS =
  'this run cannot be read back, so there are no settings to load into a wizard';

export const NO_REGIONS =
  'no region records were written before this run ended, so there is nothing to carry into the wizard';

export function rerunFor(detail: RunDetail): Rerun {
  const experiment = detail.run.experiment;
  if (experiment !== 'roi_study') {
    return {
      kind: 'none',
      reason:
        experiment === 'point_study'
          ? 'the Point EDS wizard does not yet take a preset, and this run records no magnification to carry anyway — open the wizard from Workflows and pick the points again'
          : `there is no wizard that runs ${experiment ?? 'this experiment'}, so nothing here can be loaded back — it was started from the notebook and goes back the same way`,
    };
  }
  const contents = detail.contents;
  if (contents === null) return { kind: 'none', reason: NO_CONTENTS };

  const study = studyRecord(contents);
  const records = regionRecords(contents);
  if (records.length === 0) return { kind: 'none', reason: NO_REGIONS };

  const magModeRaw = (study === null ? null : text(study, 'mag_mode')) ?? 'ask_every';
  const magMode: RoiMagMode = magModeRaw === 'ask_once' ? 'ask_once' : 'ask_every';

  const regions: RerunRegion[] = records.map((record, i) => ({
    index: num(record, 'roi_index') ?? i,
    xPx: num(record, 'x_px'),
    yPx: num(record, 'y_px'),
    mag: magOf(record),
    asked: flag(record, 'mag_asked'),
    skipped: flag(record, 'skipped'),
  }));

  const referenceMag =
    study !== null && flag(study, 'reference_mag_read') ? num(study, 'reference_mag') : null;

  return {
    kind: 'roi',
    magMode,
    magModeRaw,
    regions,
    settings: { magMode, pointMag: regions.map((r) => r.mag) },
    scanW: study === null ? null : num(study, 'default_scan_w'),
    scanH: study === null ? null : num(study, 'default_scan_h'),
    dwellS: study === null ? null : num(study, 'default_eds_dwell_s'),
    referenceMag,
  };
}
