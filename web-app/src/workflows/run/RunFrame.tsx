import { useRef, useState, type ReactNode } from 'react';
import { AlertIcon, StopIcon } from '../../icons';
import ConfirmModal from '../../shell/ConfirmModal';
import { useAppState, type CommandRow } from '../../store';
import type { RunningWorkflow } from '../running';
import { useJournal, watchJournal } from './journal';
import './run.css';

watchJournal();

export type ChipState = 'done' | 'active' | 'needs-you' | 'queued';
export type ItemState = 'done' | 'active' | 'needs-you' | 'queued' | 'skipped';

export interface Chip {
  key: string;
  label: string;
  state: ChipState;
}

export interface Item {
  key: string;
  label: string;
  state: ItemState;
  word: string;
}

const RUN_START_KINDS = ['teach_pass', 'tilt_series', 'roi_study', 'point_study'];

function clock(t: number): string {
  const d = new Date(t * 1000);
  const pad = (n: number) => n.toString().padStart(2, '0');
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function paramText(params: Record<string, unknown>): string {
  const parts = Object.entries(params).map(([k, v]) => {
    if (typeof v === 'number' && k.endsWith('_m')) {
      return `${k.replace(/_m$/, '')}=${Math.round(v * 1e9)} nm`;
    }
    if (typeof v === 'number') return `${k}=${Math.round(v * 1000) / 1000}`;
    return `${k}=${String(v)}`;
  });
  return parts.join(', ');
}

function commandText(row: CommandRow): string {
  const outcome =
    row.status === 'rejected' || row.status === 'error'
      ? ` — refused: ${row.reason ?? 'no reason given'}`
      : row.status === 'done'
        ? ''
        : ` · ${row.status}`;
  return `${row.actor.holder}: ${row.kind}(${paramText(row.params)})${outcome}`;
}

function runOrigin(commands: CommandRow[]): number | null {
  for (let idx = commands.length - 1; idx >= 0; idx -= 1) {
    if (RUN_START_KINDS.includes(commands[idx].kind)) return commands[idx].t;
  }
  return null;
}

export interface RunFrameProps {
  running: RunningWorkflow;
  needsYou: boolean;
  chips: Chip[];
  items: Item[];
  itemsLabel: string;
  itemsAria: string;
  stageNote: string;
  count: string;
  right: ReactNode;
  abortTitle: string;
  abortCopy: string;
  abortLabel?: string;
}

export default function RunFrame({
  running,
  needsYou,
  chips,
  items,
  itemsLabel,
  itemsAria,
  stageNote,
  count,
  right,
  abortTitle,
  abortCopy,
  abortLabel,
}: RunFrameProps) {
  const app = useAppState();
  const journal = useJournal();
  const [confirmingAbort, setConfirmingAbort] = useState(false);
  const abortRef = useRef<HTMLButtonElement | null>(null);

  const origin = runOrigin(app.commands);
  const log = app.commands.filter((row) => origin === null || row.t >= origin);
  const feed = [
    ...journal
      .filter((entry) => origin === null || entry.t >= origin)
      .map((entry) => ({
        id: entry.id,
        t: entry.t,
        text: entry.text,
        tone: entry.tone as string,
      })),
    ...log.map((row) => ({
      id: row.id,
      t: row.t,
      text: commandText(row),
      tone:
        row.status === 'rejected' || row.status === 'error'
          ? 'bad'
          : row.actor.kind === 'web'
            ? 'human'
            : 'machine',
    })),
  ]
    .sort((a, b) => b.t - a.t)
    .slice(0, 40);

  const abortBlocked =
    running.abort === null || running.abortReason !== null || running.aborting;

  return (
    <div className="run" data-needs-you={needsYou ? 'true' : 'false'}>
      <div className="run__chips" role="list" aria-label="Phases">
        {chips.map((chip) => (
          <div className="run__chip" role="listitem" key={chip.key} data-state={chip.state}>
            <span className="run__chip-dot" />
            <span className="run__chip-label">{chip.label}</span>
          </div>
        ))}
      </div>

      <div className="run__cols">
        <div className="run__left">
          <div className="run__stage">
            <div className="run__stage-head">
              <span className="pill pill--neutral">
                <span className="pill__dot pill__dot--live" />
                {running.name}
              </span>
              <span className="run__stage-phase">
                {needsYou ? 'waiting for you' : running.phase}
              </span>
            </div>
            <p className="run__stage-note">{stageNote}</p>
            <div className="run__stage-count mono">{count}</div>
          </div>

          <section className="run__log" aria-label="Workflow log">
            <span className="section-label">WORKFLOW LOG</span>
            {feed.length === 0 ? (
              <p className="run__log-empty">Nothing logged for this run yet.</p>
            ) : (
              <ul className="run__log-list">
                {feed.map((entry) => (
                  <li className="run__log-row" key={entry.id} data-tone={entry.tone}>
                    <span className="run__log-time mono">{clock(entry.t)}</span>
                    <span className="run__log-text">{entry.text}</span>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </div>

        <div className="run__right">
          {right}

          <section className="run__items" aria-label={itemsAria}>
            <span className="section-label">{itemsLabel}</span>
            <ul className="run__item-list">
              {items.map((item) => (
                <li className="run__item" key={item.key} data-state={item.state}>
                  <span className="run__item-dot" />
                  <span className="run__item-label mono">{item.label}</span>
                  <span className="run__item-state">{item.word}</span>
                </li>
              ))}
            </ul>
          </section>

          <button
            type="button"
            ref={abortRef}
            className="btn btn--danger btn--md btn--block"
            aria-disabled={abortBlocked}
            title={running.abortReason ?? undefined}
            onClick={() => {
              if (abortBlocked) return;
              setConfirmingAbort(true);
            }}
          >
            <StopIcon size={13} />
            {running.aborting ? 'Aborting…' : (abortLabel ?? 'Abort this run')}
          </button>
          {abortBlocked && running.abortReason !== null && (
            <p className="run__gate" role="status">
              <AlertIcon size={14} />
              {running.abortReason}
            </p>
          )}
        </div>
      </div>

      {confirmingAbort && (
        <ConfirmModal
          title={abortTitle}
          cancelLabel="Keep running"
          confirmLabel="Abort"
          fallbackFocus={abortRef}
          onCancel={() => setConfirmingAbort(false)}
          onConfirm={() => {
            setConfirmingAbort(false);
            running.abort?.();
          }}
        >
          <p className="modal__copy">{abortCopy}</p>
        </ConfirmModal>
      )}
    </div>
  );
}
