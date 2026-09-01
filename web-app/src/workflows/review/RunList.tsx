import { useMemo, useState } from 'react';
import { AlertIcon, CheckIcon } from '../../icons';
import { previewUrl } from './client';
import { clockLabel, dayKey, dayLabel, experimentName, runWhen } from './format';
import type { RunEntry, SkippedRun } from './types';

export interface RunListProps {
  runs: RunEntry[];
  skipped: SkippedRun[];
  total: number;
  root: string | null;
  selectedId: string | null;
  onSelect: (runId: string) => void;
  sampleFilter: string;
  onSampleFilter: (value: string) => void;
  sessionSampleId: string | null;
  onRefresh: () => void;
  busy: boolean;
}

interface DayGroup {
  key: string;
  label: string;
  runs: RunEntry[];
}

function group(runs: RunEntry[]): DayGroup[] {
  const out: DayGroup[] = [];
  for (const run of runs) {
    const { date } = runWhen(run);
    const key = dayKey(date);
    const last = out[out.length - 1];
    if (last !== undefined && last.key === key) last.runs.push(run);
    else out.push({ key, label: dayLabel(date), runs: [run] });
  }
  return out;
}

function Thumb({ run }: { run: RunEntry }) {
  const [failed, setFailed] = useState(false);
  if (run.files.preview === null || failed) {
    return (
      <div className="rv-thumb rv-thumb--none" aria-hidden="true">
        <span>{run.files.store ? 'no preview' : 'no data'}</span>
      </div>
    );
  }
  return (
    <div className="rv-thumb">
      <img
        src={previewUrl(run.run_id)}
        alt=""
        loading="lazy"
        onError={() => setFailed(true)}
      />
    </div>
  );
}

export default function RunList(props: RunListProps) {
  const {
    runs,
    skipped,
    total,
    root,
    selectedId,
    onSelect,
    sampleFilter,
    onSampleFilter,
    sessionSampleId,
    onRefresh,
    busy,
  } = props;
  const [showSkipped, setShowSkipped] = useState(false);
  const groups = useMemo(() => group(runs), [runs]);

  return (
    <aside className="rv-list" aria-label="Runs">
      <div className="rv-list__head">
        <label className="rv-list__filter" htmlFor="rv-sample">
          <span className="rv-list__filter-label">Sample</span>
          <input
            id="rv-sample"
            className="rv-list__input mono"
            type="text"
            value={sampleFilter}
            placeholder={sessionSampleId ?? 'every sample'}
            onChange={(e) => onSampleFilter(e.target.value)}
          />
        </label>
        <div className="rv-list__acts">
          {sampleFilter !== '' && (
            <button
              type="button"
              className="btn btn--quiet btn--xs"
              onClick={() => onSampleFilter('')}
            >
              Clear
            </button>
          )}
          {sessionSampleId !== null && sampleFilter !== sessionSampleId && (
            <button
              type="button"
              className="btn btn--quiet btn--xs"
              onClick={() => onSampleFilter(sessionSampleId)}
            >
              This session
            </button>
          )}
          <button
            type="button"
            className="btn btn--quiet btn--xs"
            disabled={busy}
            onClick={onRefresh}
            title="Walk the data root again — a run written since this listing was read will not be in it otherwise"
          >
            {busy ? 'Reading…' : 'Refresh'}
          </button>
        </div>
      </div>

      <div className="rv-list__scroll">
        {runs.length === 0 ? (
          <p className="rv-list__empty">
            {sampleFilter === ''
              ? 'No runs under the data root yet. A run appears here once its manifest is written, which happens when the run ends — including when it ends early.'
              : `No runs for sample ${sampleFilter}. Clear the filter to see every sample.`}
          </p>
        ) : (
          groups.map((day) => (
            <div className="rv-day" key={day.key}>
              <div className="rv-day__label">{day.label}</div>
              {day.runs.map((run) => {
                const { date, fromRunId } = runWhen(run);
                const on = run.run_id === selectedId;
                return (
                  <button
                    type="button"
                    key={run.run_id}
                    className="rv-row"
                    data-on={on}
                    data-aborted={!run.complete}
                    aria-current={on ? 'true' : undefined}
                    onClick={() => onSelect(run.run_id)}
                  >
                    <Thumb run={run} />
                    <span className="rv-row__body">
                      <span className="rv-row__top">
                        <span className="rv-row__id mono">{run.run_id}</span>
                        <span className="rv-row__wf">{experimentName(run.experiment)}</span>
                      </span>
                      <span className="rv-row__detail">
                        {`${clockLabel(date)}${fromRunId ? ' (from the run id)' : ''} · ${run.sample_id}${run.complete ? '' : ' · incomplete'}`}
                      </span>
                    </span>
                    {run.complete ? (
                      <CheckIcon size={14} className="rv-row__mark rv-row__mark--done" />
                    ) : (
                      <AlertIcon size={14} className="rv-row__mark rv-row__mark--aborted" />
                    )}
                  </button>
                );
              })}
            </div>
          ))
        )}
      </div>

      <div className="rv-list__foot">
        <span className="rv-list__count mono">
          {`${runs.length} of ${total} run${total === 1 ? '' : 's'}`}
        </span>
        {root !== null && (
          <span className="rv-list__root mono" title={root}>
            {root}
          </span>
        )}
        {skipped.length > 0 && (
          <div className="rv-skipped">
            <button
              type="button"
              className="rv-skipped__toggle"
              aria-expanded={showSkipped}
              onClick={() => setShowSkipped(!showSkipped)}
            >
              {`${skipped.length} unreadable run${skipped.length === 1 ? '' : 's'}`}
            </button>
            {showSkipped && (
              <ul className="rv-skipped__list">
                {skipped.map((s) => (
                  <li className="rv-skipped__row" key={`${s.sample_id}/${s.run_id}`}>
                    <span className="mono rv-skipped__id">{s.run_id}</span>
                    <span className="rv-skipped__why">{s.reason}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
