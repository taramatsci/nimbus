import { useCallback, useEffect, useRef, useState } from 'react';
import { breakGlass, claimPen, releasePen } from '../api';
import ConfirmModal from './ConfirmModal';
import { LockIcon, PenIcon } from '../icons';
import { useAppSelector, type Pen } from '../store';

function mmss(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${s.toString().padStart(2, '0')}`;
}

function useHeldFor(since: number | null): string | null {
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (since == null) return;
    setNow(Date.now() / 1000);
    const id = window.setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => window.clearInterval(id);
  }, [since]);
  if (since == null) return null;
  return mmss(now - since);
}

// What the operator consented to interrupt, captured at click time. Consent is
// bound to this holder at this rev — not to whoever happens to hold the pen by
// the time the confirm button lands.
interface GlassTarget {
  holder: string;
  reason: string;
  rev: number | undefined;
}

function penClass(pen: Pen | null, mine: boolean): string {
  if (!pen) return 'pen pen--free';
  if (mine) return 'pen pen--mine';
  return `pen pen--${pen.kind}`;
}

export default function PenCluster() {
  const pen = useAppSelector((s) => s.pen);
  const penMine = useAppSelector((s) => s.penMine);
  const held = useHeldFor(pen ? pen.since : null);
  const [target, setTarget] = useState<GlassTarget | null>(null);
  const [busy, setBusy] = useState(false);
  const chip = useRef<HTMLDivElement | null>(null);

  const heldElsewhere = pen !== null && !penMine;

  // The pen moved (released, taken, or re-claimed) under an open dialog: the
  // premise the operator was consenting to no longer exists, so the dialog
  // closes rather than let them confirm against stale facts.
  useEffect(() => {
    if (target === null) return;
    if (pen === null || pen.holder !== target.holder || pen.rev !== target.rev) setTarget(null);
  }, [pen, target]);

  const run = useCallback(async (action: () => Promise<unknown>) => {
    setBusy(true);
    try {
      await action();
    } finally {
      setBusy(false);
    }
  }, []);

  return (
    <>
      <div className={penClass(pen, penMine)} ref={chip} tabIndex={-1}>
        <span className="pen__status" role="status" aria-live="polite">
          {pen ? <PenIcon size={16} /> : <LockIcon size={16} />}
          <span className="pen__label">PEN</span>
          <span className="pen__holder">{pen ? pen.holder : 'free'}</span>
          <span className="pen__divider" />
          <span className="pen__reason">
            {pen ? pen.reason || 'no reason given' : 'nobody is driving'}
          </span>
          {pen !== null && held !== null && <span className="pen__time">{held}</span>}
        </span>
        {!heldElsewhere &&
          (penMine ? (
            <button
              type="button"
              className="btn btn--overlay btn--xs"
              disabled={busy}
              onClick={() => void run(releasePen)}
              title="Give the pen back (Esc)"
            >
              Release
            </button>
          ) : (
            <button
              type="button"
              className="btn btn--overlay btn--xs"
              disabled={busy}
              onClick={() => void run(() => claimPen('manual drive'))}
              title="Take control of the microscope from this browser"
            >
              Claim pen
            </button>
          ))}
      </div>

      <button
        type="button"
        className="btn btn--glass btn--sm"
        disabled={busy || !heldElsewhere}
        title={
          heldElsewhere
            ? `Interrupt ${pen?.holder} and take the pen`
            : penMine
              ? 'You already hold the pen'
              : 'Nobody is driving — nothing to interrupt'
        }
        onClick={() => pen && setTarget({ holder: pen.holder, reason: pen.reason, rev: pen.rev })}
      >
        Break glass
      </button>

      {/* The global shortcut layer stands down while the dialog is up, and focus
          starts on the safe button — a stray Enter must mean "leave it alone",
          never "take the pen". */}
      {target && (
        <ConfirmModal
          title={`Interrupt ${target.holder}?`}
          cancelLabel="Leave it alone"
          confirmLabel="Break glass and take the pen"
          busy={busy}
          fallbackFocus={chip}
          onCancel={() => setTarget(null)}
          onConfirm={() => {
            setTarget(null);
            // target.holder travels as expected_holder so the companion can
            // refuse a break-glass whose premise expired after the click.
            void run(() => breakGlass('break glass — manual drive', target.holder));
          }}
        >
          <p className="modal__copy">
            {target.holder} has held the pen for {held ?? '0:00'} to run{' '}
            <span className="modal__mono">{target.reason || 'an unnamed task'}</span>. Breaking the
            glass takes control away mid-task: whatever it was doing stops getting its commands
            through, and anything half-finished stays half-finished.
          </p>
          <p className="modal__copy">
            Do this when the scope is doing something you need to stop. Otherwise wait for it to
            finish and the pen comes back on its own.
          </p>
        </ConfirmModal>
      )}
    </>
  );
}
