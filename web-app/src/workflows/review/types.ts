export interface RunFiles {
  store: boolean;
  archive: boolean;
  preview: string | null;
}

export interface RunEntry {
  run_id: string;
  sample_id: string;
  experiment: string | null;
  started_utc: string | null;
  complete: boolean;
  note: string | null;
  vendor: string | null;
  instrument_model: string | null;
  files: RunFiles;
  path: string;
}

export interface SkippedRun {
  run_id: string;
  sample_id: string;
  path: string;
  reason: string;
}

export interface RunListing {
  root: string;
  total: number;
  runs: RunEntry[];
  skipped: SkippedRun[];
}

export interface AxisSummary {
  units?: string | null;
  length?: number;
  start?: number;
  step?: number | null;
}

export interface ModalitySummary {
  shape: number[];
  axis_j?: AxisSummary;
  axis_i?: AxisSummary;
  axis_energy?: AxisSummary;
}

export type PointRecord = Record<string, number | string>;

export interface EventRecord {
  index: number;
  name: string;
  image?: ModalitySummary;
  spectrum?: ModalitySummary;
  spectrum_image?: ModalitySummary;
  diffraction?: ModalitySummary;
  point?: PointRecord;
  start_time?: number | string;
}

export interface RunTotals {
  frames: number;
  spectra: number;
  maps: number;
  diffraction: number;
  points: number;
}

export interface RunContents {
  steps: number;
  complete: boolean;
  store_run_id: string | null;
  elements: string[];
  totals: RunTotals;
  events: EventRecord[];
}

export interface RunDetail {
  run: RunEntry;
  contents: RunContents | null;
  unreadable: string | null;
  manifest: Record<string, unknown> | null;
}

export interface FlatArray {
  shape: number[];
  data: number[];
  min: number | null;
  max: number | null;
}

export interface MapEnergy {
  units: string | null;
  offset: number | null;
  step: number | null;
}

export interface MapSpectrum {
  energies: number[] | null;
  units: string | null;
  counts: number[];
}

export interface MapPayload {
  run_id: string;
  sample_id: string;
  event: number;
  event_name: string;
  shape: number[];
  channels: number;
  pixel_size_m: number | null;
  energy: MapEnergy;
  elements: string[];
  total_counts: FlatArray;
  spectrum: MapSpectrum;
}

export interface NetModel {
  quantity: string;
  window: string;
  background: string;
  resolution: string;
  not: string;
}

export interface NetElement {
  element: string;
  line: string;
  line_ev: number;
  fwhm_ev: number;
  window_ev: number[];
  background_ev: number[][];
  peak_channels: number;
  background_channels: number;
  net: FlatArray;
  gross_total: number;
  net_total: number;
}

export interface NetSkip {
  element: string;
  reason: string;
}

export interface NetPayload {
  run_id: string;
  sample_id: string;
  event: number;
  event_name: string;
  shape: number[];
  model: NetModel;
  elements: NetElement[];
  skipped: NetSkip[];
}
