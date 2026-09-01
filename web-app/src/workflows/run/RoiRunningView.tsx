import { AlertIcon } from '../../icons';
import { useAppState } from '../../store';
import {
  DRIFT_UNVALIDATED_NOTE,
  formatMag,
  formatMapBand,
  formatSeconds,
  roiAbortQueues,
  roiAwaiting,
  roiConfirming,
  roiMarkersOf,
  roiPass,
  roiRemainingSeconds,
  roiStalledAcquire,
  roiStepGateReason,
  roiSurveyWaitKey,
  roiWaitKey,
  skipRoiStudy,
  useEds,
  type RoiMarker,
  type RoiPhase,
} from '../../eds';
import type { RunningWorkflow } from '../running';
import RoiHandoffCard from './RoiHandoffCard';
import RoiSurveyCard from './RoiSurveyCard';
import RunFrame, { type Chip, type Item, type ItemState } from './RunFrame';
import './run.css';

const ACTIVE_WORD: Record<RoiPhase, string> = {
  centering: 'centring',
  awaiting: 'your turn',
  confirming: 'confirming',
  confirmed: 'confirmed',
  restoring: 'restoring',
  mapping: 'mapping',
  mapped: 'mapped',
};

function itemState(
  marker: RoiMarker,
  acquiring: boolean,
  needsYou: boolean,
  current: boolean,
): ItemState {
  if (marker.status === 'mapped') return 'done';
  if (marker.status === 'skipped') return 'skipped';
  if (marker.status === 'confirmed') {
    if (!acquiring) return 'done';
    return current ? 'active' : 'queued';
  }
  if (marker.status === 'active') return needsYou ? 'needs-you' : 'active';
  return 'queued';
}

function itemWord(marker: RoiMarker, state: ItemState, phase: RoiPhase | null): string {
  if (marker.status === 'mapped') return 'mapped';
  if (marker.status === 'skipped') return 'skipped';
  if (state === 'active') return phase === null ? 'running' : ACTIVE_WORD[phase];
  if (marker.status === 'confirmed') {
    return marker.mag === null ? 'reference saved' : `saved at ${formatMag(marker.mag)}`;
  }
  if (state === 'needs-you') return 'your turn';
  return 'queued';
}

export interface RoiRunningViewProps {
  running: RunningWorkflow;
}

export default function RoiRunningView({ running }: RoiRunningViewProps) {
  const app = useAppState();
  const eds = useEds();

  const run = eds.roiRun;
  const markers = roiMarkersOf(eds);
  const pass = roiPass(eds);
  const acquiring = pass === 'acquire';
  const awaiting = roiAwaiting(eds);
  const confirming = roiConfirming(eds);
  const stalled = roiStalledAcquire(eds);
  const survey = eds.roiSurvey;
  const surveyParked = survey !== null && survey.phase === 'parked';
  const surveying = survey !== null && survey.phase === 'surveying';
  const needsYou = awaiting || stalled || surveyParked;

  const n = run?.n ?? running.n ?? markers.length;
  const i = run?.i ?? running.i;
  const phase = run?.phase ?? null;
  const ask = eds.roiAsk;

  const confirmedSoFar = markers.filter(
    (m) => m.status === 'confirmed' || m.status === 'mapped',
  ).length;
  const target = eds.roiMapTarget ?? confirmedSoFar;
  const mapped = markers.filter((m) => m.status === 'mapped').length;

  const surveyResult = eds.roiSurveyResult;
  const surveyChips: Chip[] =
    survey === null && surveyResult === null
      ? []
      : [
          {
            key: 'survey',
            label:
              surveyResult === null
                ? `Dwell survey · R${survey?.i ?? 1}`
                : surveyResult.locked
                  ? `Dwell survey · locked ${surveyResult.edsDwellS} s/px`
                  : 'Dwell survey · skipped',
            state: surveyParked ? 'needs-you' : surveying ? 'active' : 'done',
          },
        ];

  const chips: Chip[] = [
    {
      key: 'loop',
      label: `Reference loop · ${n} points`,
      state: acquiring ? 'done' : awaiting ? 'needs-you' : 'active',
    },
    ...surveyChips,
    {
      key: 'maps',
      label: `Maps · ${target} points`,
      state: acquiring ? (stalled ? 'needs-you' : 'active') : 'queued',
    },
  ];

  const items: Item[] = markers.map((marker, index) => {
    const state = itemState(marker, acquiring, needsYou, i !== null && index + 1 === i);
    return {
      key: `${index + 1}`,
      label: `R${index + 1}`,
      state,
      word: itemWord(marker, state, phase),
    };
  });

  const remainingS = roiRemainingSeconds(eds);
  const fraction = acquiring
    ? target > 0
      ? Math.min(1, mapped / target)
      : 0
    : i !== null && n > 0
      ? Math.min(1, Math.max(0, i / n))
      : 0;

  const bandLine = eds.mapRun === null ? null : formatMapBand(eds.mapRun);

  const gate = roiStepGateReason(app);
  const skipLocked = gate !== null || eds.roiActing || eds.roiAborting;
  const notice = gate ?? eds.roiRefused ?? (stalled ? null : eds.roiError);

  const card = surveyParked ? (
    <RoiSurveyCard key={roiSurveyWaitKey(eds)} survey={survey} />
  ) : surveying ? (
    <section className="run__progress" aria-label="Survey pass running">
      <div className="run__progress-head">
        <span className="pill pill--neutral">
          <span className="pill__dot pill__dot--live" />
          no input needed
        </span>
        <span className="run__progress-phase">{running.phase}</span>
      </div>
      <h2 className="run__progress-title">
        {`Survey pass ${survey.passes + 1} on R${survey.i} at ${survey.surveyDwellS} s / px`}
      </h2>
      <p className="run__progress-note">
        {`One cheap map of this region, archived as its own run. The verdict is asked for when it lands — ${
          survey.passes === 0
            ? 'nothing has accumulated yet'
            : `it adds to the ${survey.passes} pass${survey.passes === 1 ? '' : 'es'} already taken`
        }.`}
      </p>
      <p className="run__progress-note">
        Adding a pass, accepting and skipping are all refused while it runs — abort is the only
        thing that acts here.
      </p>
    </section>
  ) : awaiting ? (
    <RoiHandoffCard key={roiWaitKey(eds)} i={i ?? 1} n={n} ask={ask} />
  ) : stalled ? (
    <section className="run__progress run__progress--stalled" aria-label="Stalled map">
      <div className="run__progress-head">
        <span className="pill pill--amber">
          <span className="pill__dot pill__dot--live" />
          stalled
        </span>
        <span className="run__progress-phase">{running.phase}</span>
      </div>
      <h2 className="run__progress-title">The acquire pass stopped on R{i}</h2>
      <p className="run__progress-note">{eds.roiError ?? 'the companion reported an error'}</p>
      <p className="run__progress-note">
        Skip this point&rsquo;s map to let the rest of the queue run, or abort the study below.
      </p>
      <button
        type="button"
        className="btn btn--ghost btn--md btn--block"
        aria-disabled={skipLocked}
        title={notice ?? undefined}
        onClick={() => {
          if (skipLocked) return;
          skipRoiStudy();
        }}
      >
        {eds.roiSkipping !== null ? 'Skipping…' : 'Skip this map'}
      </button>
    </section>
  ) : confirming ? (
    <section className="run__progress" aria-label="Confirming automatically">
      <div className="run__progress-head">
        <span className="pill pill--neutral">
          <span className="pill__dot pill__dot--live" />
          no input needed
        </span>
        <span className="run__progress-phase">{running.phase}</span>
      </div>
      <h2 className="run__progress-title">
        {ask?.mag == null
          ? `Confirming R${i} automatically`
          : `Confirming R${i} at ${formatMag(ask.mag)} automatically`}
      </h2>
      <p className="run__progress-note">
        You answered the magnification once, so the loop dials it in and records this point
        without stopping. Continue and skip are refused while it does — abort is the only thing
        that acts here.
      </p>
    </section>
  ) : (
    <section className="run__progress" aria-label="Progress">
      <div className="run__progress-head">
        <span className="pill pill--accent">
          <span className="pill__dot pill__dot--live" />
          {acquiring ? 'unattended' : 'between points'}
        </span>
        <span className="run__progress-phase">{running.phase}</span>
      </div>
      <h2 className="run__progress-title">
        {acquiring ? 'Collecting the EDS maps' : 'Walking the reference loop'}
      </h2>
      <div
        className="run__bar"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={acquiring ? target : n}
        aria-valuenow={acquiring ? mapped : (i ?? 0)}
      >
        <div className="run__bar-fill" style={{ width: `${(fraction * 100).toFixed(1)}%` }} />
      </div>
      <div className="run__progress-foot">
        <span className="mono">
          {acquiring ? `${mapped} of ${target} maps` : `${i ?? 0} of ${n} points`}
        </span>
        <span className="mono">
          {acquiring
            ? remainingS > 0
              ? `${formatSeconds(remainingS)} left`
              : 'last map running'
            : remainingS > 0
              ? `${formatSeconds(remainingS)} of maps queued so far`
              : 'the maps run once every point is confirmed'}
        </span>
      </div>
      {bandLine !== null && (
        <p className="run__progress-note">
          {`Drift correction · ${bandLine}. ${DRIFT_UNVALIDATED_NOTE}.`}
        </p>
      )}
    </section>
  );

  const right = (
    <>
      {card}
      {notice !== null && (
        <p className="handoff__gate" role="status">
          <AlertIcon size={14} />
          {notice}
        </p>
      )}
    </>
  );

  const queued = roiAbortQueues(eds);

  return (
    <RunFrame
      running={running}
      needsYou={needsYou}
      chips={chips}
      items={items}
      itemsLabel="POINT PROGRESS"
      itemsAria="Points"
      stageNote="The live image stays on the LIVE tab — this run holds the pen, and the viewport there shows the point it has centred. Magnification is set at the microscope; the drive pad in the rail is for the fine positioning while a point waits."
      count={i !== null ? `${i} / ${n}` : '—'}
      right={right}
      abortLabel={queued ? 'Abort after this map' : undefined}
      abortTitle="Abort the ROI study?"
      abortCopy={
        queued
          ? 'The running map cannot be cut short — the study stops once it finishes. Everything written so far is kept and archived, and the points left are not visited.'
          : 'The points already confirmed and the maps already written are kept and archived. The stage stays where it is, and the points left are not visited.'
      }
    />
  );
}
