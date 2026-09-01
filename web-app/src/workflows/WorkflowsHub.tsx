import { useEffect, useId, useRef } from 'react';
import { ArrowLeftIcon, StopIcon } from '../icons';
import { setWorkflow, useAppSelector, type WorkflowKey } from '../store';
import { WORKFLOWS, workflowDef } from './catalog';
import { formatRunTime, lastRunFor, useSessionRuns, watchSessionRuns } from './runs';
import type { SessionRun } from './runs';
import { useRunningWorkflow, type RunningWorkflow } from './running';
import RunningView from './run/RunningView';
import PointWizard from './point/PointWizard';
import RoiWizard from './roi/RoiWizard';
import { clearRoiPreset, takeRoiPreset, type RoiPresetHandoff } from './review/preset';
import TiltWizard from './tilt/TiltWizard';
import './workflows.css';

watchSessionRuns();

export default function WorkflowsHub() {
  const wf = useAppSelector((s) => s.wf);
  if (wf === 'tilt' || wf === 'roi' || wf === 'point') return <WizardMount wf={wf} />;
  return <Hub selected={wf} />;
}

function WizardMount({ wf }: { wf: WorkflowKey }) {
  const def = workflowDef(wf);
  const running = useRunningWorkflow();
  const isRunning = running !== null;
  const wasRunning = useRef(false);
  const handoff = useRef<RoiPresetHandoff | null | undefined>(undefined);
  if (handoff.current === undefined) handoff.current = wf === 'roi' ? takeRoiPreset() : null;

  useEffect(() => {
    if (isRunning) {
      wasRunning.current = true;
      return;
    }
    if (wasRunning.current) {
      wasRunning.current = false;
      setWorkflow(null);
    }
  }, [isRunning]);

  if (running === null) {
    if (wf === 'roi') {
      const preset = handoff.current?.settings;
      return (
        <RoiWizard
          {...(preset === undefined ? {} : { preset })}
          onExit={() => {
            clearRoiPreset();
            setWorkflow(null);
          }}
        />
      );
    }
    if (wf === 'point') return <PointWizard onExit={() => setWorkflow(null)} />;
    return <TiltWizard onExit={() => setWorkflow(null)} />;
  }

  return (
    <div className="hub hub--wizard">
      <div className="hub__crumbs">
        <button type="button" className="btn btn--quiet btn--sm" onClick={() => setWorkflow(null)}>
          <ArrowLeftIcon size={14} />
          Workflows
        </button>
        <span className="hub__crumb-sep">/</span>
        <span className="hub__crumb">{def.name}</span>
      </div>
      <RunningView running={running} />
    </div>
  );
}

function Hub({ selected }: { selected: WorkflowKey | null }) {
  const runs = useSessionRuns();
  const running = useRunningWorkflow();

  return (
    <div className="hub">
      <div className="hub__head">
        <h1 className="page__title">Workflows</h1>
        <p className="page__lede">
          Multi-step routines that drive the scope for you. Each one takes the pen, logs every
          step, and writes a run you can open in Review.
        </p>
      </div>
      {running !== null && <RunningBanner running={running} />}
      <div className="hub__cards">
        {WORKFLOWS.map((def) => (
          <WorkflowCard
            key={def.key}
            def={def}
            selected={selected === def.key}
            last={lastRunFor(def.key, runs)}
          />
        ))}
      </div>
      <section className="hub__runs" aria-label="Recent runs">
        <span className="section-label">RECENT RUNS</span>
        {runs.length === 0 ? (
          <p className="hub__empty">
            Runs started in this session appear here. The list of runs already on disk arrives
            with REVIEW.
          </p>
        ) : (
          <div className="hub__table" role="table">
            <div className="hub__row hub__row--head" role="row">
              <span className="hub__cell hub__cell--wf" role="columnheader">
                Workflow
              </span>
              <span className="hub__cell hub__cell--id" role="columnheader">
                Run id
              </span>
              <span className="hub__cell hub__cell--when" role="columnheader">
                When
              </span>
              <span className="hub__cell hub__cell--detail" role="columnheader">
                Detail
              </span>
              <span className="hub__cell hub__cell--status" role="columnheader">
                Status
              </span>
            </div>
            {runs.map((run) => (
              <div className="hub__row" role="row" key={run.id}>
                <span className="hub__cell hub__cell--wf" role="cell">
                  {run.name}
                </span>
                <span className="hub__cell hub__cell--id mono" role="cell">
                  {run.runId ?? '—'}
                </span>
                <span className="hub__cell hub__cell--when" role="cell">
                  {formatRunTime(run.at)}
                </span>
                <span className="hub__cell hub__cell--detail" role="cell">
                  {run.detail}
                </span>
                <span
                  className={`hub__cell hub__cell--status hub__status hub__status--${run.status}`}
                  role="cell"
                >
                  {run.status}
                </span>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}

interface CardProps {
  def: (typeof WORKFLOWS)[number];
  selected: boolean;
  last: SessionRun | null;
}

function WorkflowCard({ def, selected, last }: CardProps) {
  const ref = useRef<HTMLDivElement | null>(null);
  const { Icon } = def;

  useEffect(() => {
    if (selected) ref.current?.scrollIntoView({ block: 'nearest' });
  }, [selected]);

  const lastLabel =
    last === null ? '—' : `${formatRunTime(last.at)} · ${last.detail}`;

  return (
    <div
      ref={ref}
      className={`card hub__card${selected ? ' hub__card--on' : ''}`}
      aria-current={selected ? 'true' : undefined}
    >
      <div className="hub__card-head">
        <Icon size={20} className="hub__card-icon" />
        <span className="hub__card-name">{def.name}</span>
      </div>
      <p className="hub__card-desc">{def.desc}</p>
      <span className="hub__card-last">Last run {lastLabel}</span>
      {def.milestone === null ? (
        <button
          type="button"
          className="btn btn--primary btn--md btn--block"
          onClick={() => setWorkflow(def.key)}
        >
          Set up &amp; run
        </button>
      ) : (
        <>
          <button type="button" className="btn btn--primary btn--md btn--block" disabled>
            Coming in {def.milestone}
          </button>
          <span className="hub__card-note">
            Run it from the notebook for now — the wizard lands in {def.milestone}.
          </span>
        </>
      )}
    </div>
  );
}

function RunningBanner({ running }: { running: RunningWorkflow }) {
  const { i, n } = running;
  const whyId = useId();
  const fraction = i !== null && n !== null && n > 0 ? Math.min(1, Math.max(0, i / n)) : null;
  const blocked = running.abort === null || running.abortReason !== null || running.aborting;
  const why = running.aborting
    ? 'the abort has been sent — waiting for the workflow to stop'
    : (running.abortReason ??
      (running.abort === null ? 'this companion cannot abort this workflow' : ''));

  return (
    <div className="hub__banner">
      <div className="hub__banner-main">
        <span className="pill pill--accent">
          <span className="pill__dot pill__dot--live" />
          running
        </span>
        <span className="hub__banner-name">{running.name}</span>
        <span className="hub__banner-phase">{running.phase}</span>
        {i !== null && n !== null && (
          <span className="hub__banner-count mono">
            {i} / {n}
          </span>
        )}
      </div>
      {fraction !== null && (
        <div className="hub__bar">
          <div className="hub__bar-fill" style={{ width: `${(fraction * 100).toFixed(1)}%` }} />
        </div>
      )}
      <div className="hub__banner-acts">
        {running.wf !== null && (
          <button
            type="button"
            className="btn btn--ghost btn--sm"
            onClick={() => setWorkflow(running.wf as WorkflowKey)}
          >
            Open
          </button>
        )}
        <button
          type="button"
          className="btn btn--danger btn--sm"
          aria-disabled={blocked}
          aria-describedby={blocked && why !== '' ? whyId : undefined}
          title={blocked && why !== '' ? why : undefined}
          onClick={() => {
            if (blocked) return;
            running.abort?.();
          }}
        >
          <StopIcon size={13} />
          {running.aborting ? 'Aborting…' : 'Abort'}
        </button>
      </div>
      {blocked && why !== '' && (
        <p className="hub__banner-why" id={whyId}>
          {why}
        </p>
      )}
    </div>
  );
}
