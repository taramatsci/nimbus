import type { ReactNode } from 'react';
import {
  ArrowLeftIcon,
  ArrowRightIcon,
  CheckIcon,
  ChevronRightIcon,
  CloseIcon,
  PlayIcon,
} from '../icons';
import type { WizardNav } from './types';
import './wizard.css';

export function scopeNotice(lastStepNumber: number) {
  return `Nothing is sent to the scope until step ${lastStepNumber}.`;
}

export interface WizardShellProps {
  nav: WizardNav;
  workflowName: string;
  hubLabel?: string;
  exitLabel?: string;
  runLabel?: string;
  onExit: () => void;
  onRun: () => void;
  note: string;
  onNoteChange: (note: string) => void;
  notePlaceholder?: string;
  noteMaxLength?: number;
  evidence?: ReactNode;
  estimate?: ReactNode;
  busy?: boolean;
}

export function WizardShell({
  nav,
  workflowName,
  hubLabel = 'Workflows',
  exitLabel = 'All workflows',
  runLabel = 'Run workflow',
  onExit,
  onRun,
  note,
  onNoteChange,
  notePlaceholder = 'Note for this run (optional)',
  noteMaxLength = 200,
  evidence,
  estimate,
  busy,
}: WizardShellProps) {
  const { steps, step, index, count, isFirst, isLast, gateReason } = nav;
  const previous = index > 0 ? steps[index - 1] : undefined;
  const upcoming = index >= 0 && index < count - 1 ? steps[index + 1] : undefined;
  const blocked = gateReason !== null && gateReason !== undefined;
  const nextLabel = step?.nextLabel ?? (isLast ? runLabel : upcoming ? `Next · ${upcoming.title}` : runLabel);
  const showScopeNotice = !!step && !isLast && !step.hideScopeNotice;
  const footerMessage = blocked ? gateReason : (step?.footerNote ?? '');

  return (
    <div className="wiz">
      <header className="wiz__crumbs">
        <button type="button" className="wiz__crumb" onClick={onExit}>
          {hubLabel}
        </button>
        <ChevronRightIcon size={12} className="wiz__crumb-sep" />
        <button
          type="button"
          className="wiz__crumb"
          onClick={() => steps[0] && nav.goTo(steps[0].id)}
          disabled={isFirst}
        >
          {workflowName}
        </button>
        <ChevronRightIcon size={12} className="wiz__crumb-sep" />
        <h1 className="wiz__title">{step?.title ?? ''}</h1>
        <div className="wiz__crumb-spacer" />
        <div className="wiz__counter">
          Step {index + 1} of {count}
        </div>
        <button type="button" className="wiz__close" onClick={onExit} aria-label="Close the wizard">
          <CloseIcon size={15} />
        </button>
      </header>

      <nav className="wiz-chips" aria-label="Wizard steps">
        {steps.map((s, i) => {
          const state = i === index ? 'current' : i < index ? 'done' : 'upcoming';
          const why = nav.reachReason(s.id);
          const whyId = `wiz-chip-why-${s.id}`;
          return (
            <button
              key={s.id}
              type="button"
              className="wiz-chip"
              data-state={state}
              aria-current={state === 'current' ? 'step' : undefined}
              aria-disabled={why !== null}
              aria-describedby={why !== null ? whyId : undefined}
              title={why ?? undefined}
              onClick={() => nav.goTo(s.id)}
            >
              <span className="wiz-chip__badge">
                {state === 'done' ? <CheckIcon size={12} /> : i + 1}
              </span>
              <span className="wiz-chip__label">{s.title}</span>
              {why !== null && (
                <span className="wiz-chip__why" id={whyId}>
                  {why}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      <div className="wiz__body">
        <div className="wiz__settings">
          {step?.render()}
          {showScopeNotice ? <p className="wiz-scope-notice">{scopeNotice(count)}</p> : null}
        </div>
        <div className="wiz__evidence">
          <div className="wiz__evidence-main">{step?.evidence ? step.evidence() : evidence}</div>
          {estimate ? <div className="wiz__evidence-estimate">{estimate}</div> : null}
        </div>
      </div>

      <footer className="wiz__footer">
        <button
          type="button"
          className="btn btn--ghost btn--md"
          onClick={() => (isFirst ? onExit() : nav.back())}
        >
          <ArrowLeftIcon size={14} />
          {isFirst ? exitLabel : `Back · ${previous?.title ?? ''}`}
        </button>
        <input
          className="wiz-note"
          type="text"
          value={note}
          maxLength={noteMaxLength}
          placeholder={notePlaceholder}
          aria-label="Note for this run"
          onChange={(e) => onNoteChange(e.target.value)}
        />
        <div className="wiz__footer-message" data-blocked={blocked} role={blocked ? 'status' : undefined}>
          {footerMessage}
        </div>
        <button
          type="button"
          className="btn btn--primary btn--lg"
          disabled={blocked || !!busy || !step}
          title={blocked ? gateReason ?? undefined : undefined}
          onClick={() => {
            if (isLast) {
              const proceed = step?.onNext ? step.onNext() : undefined;
              if (proceed === false) return;
              onRun();
              return;
            }
            nav.next();
          }}
        >
          {nextLabel}
          {isLast ? <PlayIcon size={14} /> : <ArrowRightIcon size={14} />}
        </button>
      </footer>
    </div>
  );
}
