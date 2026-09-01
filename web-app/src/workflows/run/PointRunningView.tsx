import { formatSeconds, selectedBlobs, useEds } from '../../eds';
import type { RunningWorkflow } from '../running';
import RunFrame, { type Chip, type Item, type ItemState } from './RunFrame';
import './run.css';

export interface PointRunningViewProps {
  running: RunningWorkflow;
}

export default function PointRunningView({ running }: PointRunningViewProps) {
  const eds = useEds();

  const run = eds.studyRun;
  const points = selectedBlobs(eds);
  const n = run?.n ?? running.n ?? points.length;
  // `i` is the count the study has finished, not the one it is on: the kernel
  // publishes i=0 at the start and i=completed after each point.
  const done = run?.i ?? running.i ?? 0;
  const starting = run === null;

  const chips: Chip[] = [
    {
      key: 'collect',
      label: `Collect · ${n} point${n === 1 ? '' : 's'}`,
      state: starting ? 'queued' : 'active',
    },
  ];

  const labels =
    points.length === n ? points : Array.from({ length: n }, () => null);
  const items: Item[] = labels.map((point, index) => {
    const finished = point !== null ? point.done : index < done;
    const state: ItemState = finished ? 'done' : index === done && !starting ? 'active' : 'queued';
    return {
      key: `${index + 1}`,
      label: `P${index + 1}`,
      state,
      word:
        state === 'done'
          ? 'collected'
          : state === 'active'
            ? 'collecting'
            : 'queued',
    };
  });

  const fraction = n > 0 ? Math.min(1, Math.max(0, done / n)) : 0;
  // The kernel's own eta, because it is the one computed from the dwell the
  // study is actually running with — the wizard's copy can have moved since.
  const etaS = run?.etaS ?? null;

  const right = (
    <section className="run__progress" aria-label="Progress">
      <div className="run__progress-head">
        <span className="pill pill--accent">
          <span className="pill__dot pill__dot--live" />
          unattended
        </span>
        <span className="run__progress-phase">{running.phase}</span>
      </div>
      <h2 className="run__progress-title">
        {starting ? 'Starting the point study' : 'Parking the beam on each point'}
      </h2>
      <div
        className="run__bar"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={n}
        aria-valuenow={done}
      >
        <div className="run__bar-fill" style={{ width: `${(fraction * 100).toFixed(1)}%` }} />
      </div>
      <div className="run__progress-foot">
        <span className="mono">
          {done} of {n} spectra
        </span>
        <span className="mono">
          {etaS === null
            ? '—'
            : etaS > 0
              ? `${formatSeconds(etaS)} left`
              : 'last spectrum running'}
        </span>
      </div>
      <p className="run__progress-note">
        A planned figure, not a measured one: it counts the collection budget only, and that budget
        buys whole sweeps, so each point lands near it rather than on it. The detector session around
        each point is real time nobody has measured, so this runs long.
      </p>
      <p className="run__progress-note">
        Nothing in this run stops for you. Abort is read between points, so the spectrum in
        progress finishes before the queue stops.
      </p>
    </section>
  );

  return (
    <RunFrame
      running={running}
      needsYou={false}
      chips={chips}
      items={items}
      itemsLabel="POINT PROGRESS"
      itemsAria="Points"
      stageNote="The live image stays on the LIVE tab. The stage does not move and the magnification does not change for the whole run — every point is a position inside the survey the study started from."
      count={`${done} / ${n}`}
      right={right}
      abortLabel={starting ? undefined : 'Abort after this point'}
      abortTitle="Abort the point study?"
      abortCopy="The spectrum being collected cannot be cut short — the study stops once it finishes. Everything collected so far is kept and archived as a run marked incomplete, and the points left are not visited."
    />
  );
}
