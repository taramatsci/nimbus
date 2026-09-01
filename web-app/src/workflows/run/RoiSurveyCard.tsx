import { useEffect, useRef, useState } from 'react';
import { CheckIcon } from '../../icons';
import { useAppState } from '../../store';
import {
  MAP_DWELL_MAX_S,
  acceptRoiSurvey,
  addRoiSurveyPass,
  formatSeconds,
  mapSecondsCorrected,
  roiStepGateReason,
  skipRoiSurvey,
  surveyAcceptReason,
  useEds,
  type RoiSurvey,
} from '../../eds';
import { getLut } from '../../viewport/colormaps';
import { fetchMap, outcomeReason } from '../review/client';
import type { FlatArray } from '../review/types';

interface PassMap {
  rows: number;
  cols: number;
  data: number[];
}

interface PassCache {
  studyId: string;
  gen: number;
  maps: Map<string, PassMap>;
  failures: Map<string, string>;
}

const NOT_A_GRID = 'the run does not report a 2-D map grid';

let cache: PassCache = { studyId: '', gen: -1, maps: new Map(), failures: new Map() };

// Cache lifecycle: dies with the study, failures die with the wait (a gen
// change retries transient read errors on the next park), entries die when
// their run id leaves the park's list, and the map count is capped at the
// pass ceiling — so the cache can never outgrow one survey's worth of maps.
function prune(studyId: string, gen: number, runIds: string[], ceiling: number | null): PassCache {
  if (cache.studyId !== studyId) {
    cache = { studyId, gen, maps: new Map(), failures: new Map() };
  }
  if (cache.gen !== gen) {
    cache.gen = gen;
    cache.failures.clear();
  }
  const keep = new Set(runIds);
  for (const runId of [...cache.maps.keys()]) if (!keep.has(runId)) cache.maps.delete(runId);
  for (const runId of [...cache.failures.keys()]) {
    if (!keep.has(runId)) cache.failures.delete(runId);
  }
  const cap = ceiling !== null && ceiling > 0 ? ceiling : runIds.length;
  while (cache.maps.size > cap) {
    const oldest = cache.maps.keys().next();
    if (oldest.done === true) break;
    cache.maps.delete(oldest.value);
  }
  return cache;
}

function toPassMap(counts: FlatArray): PassMap | null {
  if (!Array.isArray(counts.shape) || counts.shape.length !== 2) return null;
  const rows = counts.shape[0];
  const cols = counts.shape[1];
  if (!Number.isInteger(rows) || !Number.isInteger(cols) || rows <= 0 || cols <= 0) return null;
  if (!Array.isArray(counts.data) || counts.data.length !== rows * cols) return null;
  return { rows, cols, data: counts.data };
}

interface Stack {
  rows: number;
  cols: number;
  data: number[];
  stacked: number;
  mismatched: number[];
}

function stack(runIds: string[]): Stack | null {
  let out: Stack | null = null;
  runIds.forEach((runId, index) => {
    const map = cache.maps.get(runId);
    if (map === undefined) return;
    if (out === null) {
      out = {
        rows: map.rows,
        cols: map.cols,
        data: map.data.slice(),
        stacked: 1,
        mismatched: [],
      };
      return;
    }
    const sum: Stack = out;
    if (map.rows !== sum.rows || map.cols !== sum.cols) {
      sum.mismatched.push(index + 1);
      return;
    }
    for (let i = 0; i < sum.data.length; i++) {
      const value = map.data[i];
      if (Number.isFinite(value)) sum.data[i] += value;
    }
    sum.stacked += 1;
  });
  return out;
}

function paintCounts(canvas: HTMLCanvasElement, rows: number, cols: number, data: number[]): boolean {
  if (rows <= 0 || cols <= 0) return false;
  const ctx = canvas.getContext('2d');
  if (ctx === null) return false;
  canvas.width = cols;
  canvas.height = rows;
  const lut = getLut('grayscale');
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < rows * cols; i++) {
    const value = data[i];
    if (!Number.isFinite(value)) continue;
    if (value < lo) lo = value;
    if (value > hi) hi = value;
  }
  if (!Number.isFinite(lo)) lo = 0;
  if (!Number.isFinite(hi)) hi = 1;
  const span = hi > lo ? hi - lo : 1;
  const img = ctx.createImageData(cols, rows);
  for (let i = 0; i < rows * cols; i++) {
    const value = data[i];
    const t = Number.isFinite(value) ? (value - lo) / span : 0;
    const idx = Math.max(0, Math.min(255, Math.round(t * 255))) * 3;
    img.data[i * 4] = lut[idx];
    img.data[i * 4 + 1] = lut[idx + 1];
    img.data[i * 4 + 2] = lut[idx + 2];
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return true;
}

function totalCounts(data: number[]): number {
  let total = 0;
  for (const value of data) if (Number.isFinite(value)) total += value;
  return total;
}

export interface RoiSurveyCardProps {
  survey: RoiSurvey;
}

export default function RoiSurveyCard({ survey }: RoiSurveyCardProps) {
  const app = useAppState();
  const eds = useEds();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const primaryRef = useRef<HTMLButtonElement | null>(null);
  const [reads, setReads] = useState(0);

  const key = survey.runIds.join(',');
  const studyId = eds.roiStudyId ?? '';
  const ceiling = survey.maxPasses;

  useEffect(() => {
    let live = true;
    const controller = new AbortController();
    const ids = key === '' ? [] : key.split(',');
    const held = prune(studyId, survey.gen, ids, ceiling);
    const pending = ids.filter((runId) => !held.maps.has(runId) && !held.failures.has(runId));
    if (pending.length === 0) return () => controller.abort();
    void (async () => {
      for (const runId of pending) {
        const out = await fetchMap(runId, null, controller.signal);
        if (!live) return;
        if (cache.studyId !== studyId) return;
        if (out.ok && out.value !== undefined) {
          const map = toPassMap(out.value.total_counts);
          if (map === null) cache.failures.set(runId, NOT_A_GRID);
          else cache.maps.set(runId, map);
        } else if (!out.aborted) {
          cache.failures.set(runId, outcomeReason(out));
        }
      }
      if (live) setReads((n) => n + 1);
    })();
    return () => {
      live = false;
      controller.abort();
    };
  }, [key, studyId, survey.gen, ceiling]);

  const stacked = stack(survey.runIds);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas === null || stacked === null) return;
    paintCounts(canvas, stacked.rows, stacked.cols, stacked.data);
  }, [stacked, reads]);

  useEffect(() => {
    primaryRef.current?.focus();
  }, []);

  const gate = roiStepGateReason(app);
  const busy = eds.roiActing || eds.roiAborting;
  const locked = gate !== null || busy;
  const acceptReason = surveyAcceptReason(eds);
  const acceptLocked = locked || acceptReason !== null;
  const notice = gate ?? eds.roiRefused ?? eds.roiError;

  const effective = survey.effectiveDwellS ?? survey.passes * survey.surveyDwellS;
  const next = survey.nextDwellS ?? (survey.passes + 1) * survey.surveyDwellS;
  const nearCeiling = ceiling !== null && survey.passes + 1 >= ceiling;
  const ceilingDwell = ceiling === null ? null : ceiling * survey.surveyDwellS;
  const unread = survey.runIds.filter((runId) => !cache.maps.has(runId));
  const firstFailure = unread.map((runId) => cache.failures.get(runId)).find((r) => r !== undefined);
  const mismatched = stacked?.mismatched ?? [];

  return (
    <section className="handoff" aria-label="Dwell survey">
      <div className="handoff__alert" role="alert">
        <div className="handoff__head">
          <span className="pill pill--amber">
            <span className="pill__dot pill__dot--live" />
            needs you
          </span>
          <span className="handoff__count mono">
            R{survey.i} / {survey.n} · dwell survey
          </span>
        </div>
        <h2 className="handoff__title">
          {survey.passes === 0
            ? 'No survey pass has finished yet'
            : `${survey.passes} pass${survey.passes === 1 ? '' : 'es'} accumulated on R${survey.i}`}
        </h2>
      </div>

      {stacked !== null ? (
        <figure className="run__survey-figure">
          <canvas
            className="run__survey-canvas"
            ref={canvasRef}
            role="img"
            aria-label={`Accumulated counts over ${stacked.stacked} survey pass${stacked.stacked === 1 ? '' : 'es'} on R${survey.i}`}
          />
          <figcaption className="run__survey-caption mono">
            {`${stacked.stacked} of ${survey.passes} pass${survey.passes === 1 ? '' : 'es'} summed · ${Math.round(totalCounts(stacked.data)).toLocaleString()} counts`}
          </figcaption>
        </figure>
      ) : (
        <p className="handoff__body">
          {survey.passes === 0
            ? 'Nothing has been mapped yet — add a pass to see what this region gives at the survey dwell.'
            : `${survey.passes} pass${survey.passes === 1 ? '' : 'es'} taken, and none of their runs can be read back yet${
                firstFailure === undefined ? '' : ` (${firstFailure})`
              }. The pass count and the dwell below are still exact — only the picture is missing.`}
        </p>
      )}

      {stacked !== null && unread.length > 0 && (
        <p className="handoff__body">
          {`${unread.length} of the ${survey.passes} pass runs could not be read back${
            firstFailure === undefined ? '' : ` (${firstFailure})`
          }, so the image sums the ones that could.`}
        </p>
      )}

      {mismatched.length > 0 && (
        <p className="handoff__body">
          {mismatched
            .map((pass) => `pass ${pass} has a different shape — not summed`)
            .join('; ')}
          .
        </p>
      )}

      <p className="handoff__body">
        The passes are separate archived runs at {survey.surveyDwellS} s / px; the picture above is
        their sum, taken in this browser. Drift between passes blurs it a little, so read it for
        signal, not for detail.
      </p>

      <div className="handoff__stats">
        <div className="handoff__stat">
          <span className="handoff__stat-label">PASSES</span>
          <span className="handoff__stat-value mono">
            {ceiling === null ? `${survey.passes}` : `${survey.passes} of ${ceiling} max`}
          </span>
        </div>
        <div className="handoff__stat">
          <span className="handoff__stat-label">EFFECTIVE DWELL</span>
          <span className="handoff__stat-value mono">{effective} s / px</span>
        </div>
        <div className="handoff__stat">
          <span className="handoff__stat-label">ONE MORE PASS</span>
          <span className="handoff__stat-value mono">≈ {next} s / px</span>
        </div>
      </div>

      {nearCeiling && ceiling !== null && ceilingDwell !== null && (
        <p className="handoff__body">
          {survey.passes >= ceiling
            ? `That is as far as this survey can be locked: up to ${ceiling} pass${ceiling === 1 ? '' : 'es'} fit under the ${MAP_DWELL_MAX_S} s / px a map may be asked for, which is ${ceilingDwell} s / px.`
            : `One pass short of the ceiling: up to ${ceiling} pass${ceiling === 1 ? '' : 'es'} fit under the ${MAP_DWELL_MAX_S} s / px a map may be asked for, which is ${ceilingDwell} s / px.`}
        </p>
      )}

      <div className="handoff__acts">
        <button
          type="button"
          ref={primaryRef}
          className="btn btn--primary btn--lg btn--block"
          aria-disabled={acceptLocked}
          title={acceptReason ?? notice ?? undefined}
          onClick={() => {
            if (acceptLocked) return;
            acceptRoiSurvey();
          }}
        >
          <CheckIcon size={15} />
          {eds.roiActing ? 'Working…' : `Accept — map everything at ${effective} s / px`}
        </button>

        <div className="handoff__secondary">
          <button
            type="button"
            className="btn btn--ghost btn--md"
            aria-disabled={locked}
            title={
              notice ??
              `Map R${survey.i} once more at ${survey.surveyDwellS} s / px — about ${formatSeconds(
                mapSecondsCorrected(eds.roiScanW, eds.roiScanH, survey.surveyDwellS, false),
              )}, and the counts add to what is above`
            }
            onClick={() => {
              if (locked) return;
              addRoiSurveyPass();
            }}
          >
            Add a pass
          </button>
          <button
            type="button"
            className="btn btn--ghost btn--md"
            aria-disabled={locked}
            title={notice ?? `Leave the survey — the batch maps at ${eds.roiDwellS} s / px`}
            onClick={() => {
              if (locked) return;
              skipRoiSurvey();
            }}
          >
            Skip the survey
          </button>
        </div>
      </div>

      {acceptReason !== null && <p className="handoff__body">{acceptReason}</p>}

      <p className="handoff__body">
        Skipping locks nothing: every region, R1 included, is mapped at the{' '}
        {eds.roiDwellS} s / px the wizard was run with, and the passes taken so far stay archived.
      </p>
    </section>
  );
}
