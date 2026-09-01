import { useEffect, useRef, useState } from 'react';
import PenCluster from './Pen';
import ConfirmModal from './ConfirmModal';
import { AlertIcon } from '../icons';
import { endSession, pauseScope, publishSampleId, type SessionResult } from '../session';
import { setSampleId, setTab, store, useAppSelector, type ConsoleTab } from '../store';

const TABS: { id: ConsoleTab; label: string }[] = [
  { id: 'live', label: 'LIVE' },
  { id: 'workflows', label: 'WORKFLOWS' },
  { id: 'review', label: 'REVIEW' },
];

export function tabId(tab: ConsoleTab): string {
  return `console-tab-${tab}`;
}

export function tabPanelId(tab: ConsoleTab): string {
  return `console-panel-${tab}`;
}

const NOTICE_MS = 6000;

function useNotice(): [string | null, (result: SessionResult) => void] {
  const [notice, setNotice] = useState<string | null>(null);
  const timer = useRef<number | null>(null);
  const live = useRef(true);

  useEffect(() => {
    live.current = true;
    return () => {
      live.current = false;
      if (timer.current !== null) window.clearTimeout(timer.current);
    };
  }, []);

  function show(result: SessionResult): void {
    if (!live.current) return;
    if (!result.reason) return;
    setNotice(result.reason);
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      if (live.current) setNotice(null);
    }, NOTICE_MS);
  }

  return [notice, show];
}

function SampleField({ onResult }: { onResult: (result: SessionResult) => void }) {
  const sampleId = useAppSelector((s) => s.sampleId);
  const [draft, setDraft] = useState(sampleId ?? '');
  // Escape blurs the field, and the blur handler runs with this render's
  // stale draft — without the ref, cancelling would commit the very text the
  // operator meant to discard.
  const cancelling = useRef(false);

  useEffect(() => {
    setDraft(sampleId ?? '');
  }, [sampleId]);

  function commit(): void {
    if (cancelling.current) {
      cancelling.current = false;
      setDraft(sampleId ?? '');
      return;
    }
    const value = draft.trim() || null;
    if (value === sampleId) {
      setDraft(sampleId ?? '');
      return;
    }
    void publishSampleId(value).then((result) => {
      if (result.sampleId !== undefined) {
        setSampleId(result.sampleId);
        setDraft(result.sampleId ?? '');
      } else if (!result.ok) {
        setDraft(store.get().sampleId ?? '');
      }
      onResult(result);
    });
  }

  return (
    <label className="sample" title="Every acquisition and run this session inherits this sample id">
      <span className="sample__label">SAMPLE</span>
      <input
        className="sample__input mono"
        value={draft}
        placeholder="not set"
        spellCheck={false}
        onChange={(ev) => setDraft(ev.target.value)}
        onBlur={commit}
        onKeyDown={(ev) => {
          if (ev.key === 'Enter') ev.currentTarget.blur();
          if (ev.key === 'Escape') {
            cancelling.current = true;
            setDraft(sampleId ?? '');
            ev.currentTarget.blur();
          }
        }}
      />
    </label>
  );
}

function KernelChip() {
  const kernelAttached = useAppSelector((s) => s.kernelAttached);

  if (!kernelAttached) {
    return (
      <span
        className="kernel kernel--absent"
        title="The companion has no command relay to talk to."
      >
        <AlertIcon size={14} />
        no kernel attached — run attend() in the notebook
      </span>
    );
  }

  return (
    <span className="kernel" title="A kernel relay is polling the companion for commands.">
      <span className="kernel__dot" />
      <span className="kernel__name mono">kernel attached</span>
    </span>
  );
}

function ConsoleTabs() {
  const tab = useAppSelector((s) => s.tab);
  const list = useRef<HTMLDivElement | null>(null);

  function focusTab(next: ConsoleTab): void {
    setTab(next);
    list.current?.querySelector<HTMLElement>(`#${tabId(next)}`)?.focus();
  }

  function onKeyDown(ev: React.KeyboardEvent): void {
    if (ev.key === 'Home' || ev.key === 'End') {
      ev.preventDefault();
      focusTab(ev.key === 'Home' ? TABS[0].id : TABS[TABS.length - 1].id);
      return;
    }
    const step = ev.key === 'ArrowRight' ? 1 : ev.key === 'ArrowLeft' ? -1 : 0;
    if (step === 0) return;
    ev.preventDefault();
    const at = TABS.findIndex((t) => t.id === tab);
    focusTab(TABS[(at + step + TABS.length) % TABS.length].id);
  }

  return (
    <div
      className="seg seg--sm seg--tabs"
      role="tablist"
      aria-label="Console"
      ref={list}
      onKeyDown={onKeyDown}
    >
      {TABS.map((t) => (
        <button
          key={t.id}
          id={tabId(t.id)}
          type="button"
          role="tab"
          aria-selected={tab === t.id}
          aria-controls={tabPanelId(t.id)}
          tabIndex={tab === t.id ? 0 : -1}
          className={`seg__item${tab === t.id ? ' seg__item--on' : ''}`}
          onClick={() => setTab(t.id)}
        >
          {t.label}
        </button>
      ))}
    </div>
  );
}

export default function TitleBar() {
  const [notice, show] = useNotice();
  const [confirmEnd, setConfirmEnd] = useState(false);
  const [ending, setEnding] = useState(false);

  return (
    <>
      <header className="titlebar">
        <div className="brand">
          <span className="brand__mark" />
          <span className="brand__name">NIMBUS</span>
        </div>

        <ConsoleTabs />

        <span className="mirror mono" title="The kernel owns the scope; this console mirrors it.">
          MIRROR
        </span>

        <div className="titlebar__centre">
          <PenCluster />
        </div>

        <div className="titlebar__right">
          <SampleField onResult={show} />
          <button
            type="button"
            className="btn btn--quiet btn--sm"
            title="Stop scanning and blank the beam"
            onClick={() => void pauseScope().then(show)}
          >
            Pause
          </button>
          <button
            type="button"
            className="btn btn--danger btn--sm"
            title="Release the pen, stop any running workflow and clear the sample id"
            onClick={() => setConfirmEnd(true)}
          >
            End session
          </button>
          <KernelChip />
        </div>
      </header>

      {confirmEnd && (
        <ConfirmModal
          title="End this session?"
          cancelLabel="Keep working"
          confirmLabel="End the session"
          busy={ending}
          onCancel={() => setConfirmEnd(false)}
          onConfirm={() => {
            setEnding(true);
            void endSession().then((result) => {
              setEnding(false);
              setConfirmEnd(false);
              show(result);
            });
          }}
        >
          <p className="modal__copy">
            The pen goes back, any workflow the kernel is running is told to abort, and the sample
            id is cleared. Anything half-finished stays half-finished.
          </p>
          <p className="modal__copy">
            Do this when you are done at the scope. To stop the beam without giving up control, use
            Pause instead.
          </p>
        </ConfirmModal>
      )}

      {notice && (
        <div className="toast toast--amber" role="status" aria-live="polite">
          <AlertIcon size={17} />
          <span>{notice}</span>
        </div>
      )}
    </>
  );
}
