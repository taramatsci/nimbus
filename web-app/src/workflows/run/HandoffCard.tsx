import { useEffect, useRef, useState } from 'react';
import {
  AlertIcon,
  CenterIcon,
  CheckIcon,
  ChevronDownIcon,
  ChevronUpIcon,
  StopIcon,
} from '../../icons';
import ConfirmModal from '../../shell/ConfirmModal';
import { useAppState } from '../../store';
import { formatDeg } from '../../tomo';
import {
  reviewGateReason,
  sendTeachVerdict,
  type TeachAwaiting,
  type TeachVerdict,
} from './review';

const NUDGE_LADDER_NM = [5, 10, 25, 50, 100, 200, 500];
const NUDGE_DEFAULT_NM = 50;
const NUDGE_MAX_NM = 2000;
const MINUS = '−';

function signedNm(nm: number): string {
  if (nm === 0) return '0 nm';
  return `${nm < 0 ? MINUS : '+'}${Math.abs(nm)} nm`;
}

function defocusNm(metres: number | null): string {
  if (metres === null) return '—';
  const nm = metres * 1e9;
  const sign = nm < 0 ? MINUS : '+';
  return `${sign}${Math.abs(nm) >= 100 ? Math.round(Math.abs(nm)) : Math.round(Math.abs(nm) * 10) / 10} nm`;
}

function score(value: number | null): string {
  if (value === null) return '—';
  if (value === 0) return '0';
  const abs = Math.abs(value);
  if (abs >= 1000 || abs < 0.001) return value.toExponential(2);
  return String(Math.round(value * 10000) / 10000);
}

export interface HandoffCardProps {
  awaiting: TeachAwaiting;
  sending: TeachVerdict | null;
  refused: string | null;
}

// Mounted once per wait: the parent keys this component by run:i:attempt, and
// the per-wait reset of the nudge accumulator and abort confirm, plus the
// mount-time focus/announce, all depend on that contract. Heartbeats re-render
// the same mount; a new anchor or attempt is a new mount.
export default function HandoffCard({ awaiting, sending, refused }: HandoffCardProps) {
  const app = useAppState();
  const [stepNm, setStepNm] = useState(NUDGE_DEFAULT_NM);
  const [deltaNm, setDeltaNm] = useState(0);
  const [confirmingAbort, setConfirmingAbort] = useState(false);
  const abortRef = useRef<HTMLButtonElement | null>(null);
  const primaryRef = useRef<HTMLButtonElement | null>(null);

  const gate = reviewGateReason(app);
  const busy = sending !== null;
  const locked = gate !== null || busy;
  const offers = (verdict: TeachVerdict) => awaiting.verdicts.includes(verdict);
  const notice = gate ?? refused;

  useEffect(() => {
    primaryRef.current?.focus();
  }, []);

  const stepIndex = NUDGE_LADDER_NM.indexOf(stepNm);
  const atMin = stepIndex <= 0;
  const atMax = stepIndex >= NUDGE_LADDER_NM.length - 1;
  const moveStep = (dir: 1 | -1) => {
    if (locked) return;
    const next = Math.min(NUDGE_LADDER_NM.length - 1, Math.max(0, stepIndex + dir));
    setStepNm(NUDGE_LADDER_NM[next]);
  };
  const moveDelta = (dir: 1 | -1) => {
    if (locked) return;
    setDeltaNm((v) => Math.max(-NUDGE_MAX_NM, Math.min(NUDGE_MAX_NM, v + dir * stepNm)));
  };

  const send = (verdict: TeachVerdict, deltaM?: number) => {
    if (locked) return;
    sendTeachVerdict(verdict, deltaM);
    if (verdict === 'nudge') setDeltaNm(0);
  };

  const primary: TeachVerdict | null =
    (['accept', 'nudge', 'refocus', 'retake', 'abort'] as TeachVerdict[]).find(offers) ?? null;

  return (
    <section className="handoff" aria-label="Anchor review">
      <div className="handoff__alert" role="alert">
        <div className="handoff__head">
          <span className="pill pill--amber">
            <span className="pill__dot pill__dot--live" />
            needs you
          </span>
          <span className="handoff__count mono">
            anchor {awaiting.i} / {awaiting.n}
          </span>
        </div>

        <h2 className="handoff__title">
          Recentre the feature at{' '}
          {awaiting.alphaDeg === null ? 'this anchor' : formatDeg(awaiting.alphaDeg)}
          {awaiting.attempt > 1 ? ` — attempt ${awaiting.attempt}` : ''}
        </h2>
      </div>

      <p className="handoff__body">
        Move the <strong>stage</strong> — not beam shift — until the feature sits where it was, and
        focus it. Accepting records this anchor&rsquo;s stage pose and defocus as a teach sample. The
        pass waits here for as long as it takes.
      </p>

      <div className="handoff__stats">
        <div className="handoff__stat">
          <span className="handoff__stat-label">ATTEMPT</span>
          <span className="handoff__stat-value mono">{awaiting.attempt}</span>
        </div>
        <div className="handoff__stat">
          <span className="handoff__stat-label">FOCUS SCORE</span>
          <span className="handoff__stat-value mono">{score(awaiting.focusScore)}</span>
        </div>
        {awaiting.defocusM !== null && (
          <div className="handoff__stat">
            <span className="handoff__stat-label">DEFOCUS</span>
            <span className="handoff__stat-value mono">{defocusNm(awaiting.defocusM)}</span>
          </div>
        )}
      </div>

      <div className="handoff__acts">
        {offers('accept') && (
          <button
            type="button"
            ref={primary === 'accept' ? primaryRef : undefined}
            className="btn btn--primary btn--lg btn--block"
            aria-disabled={locked}
            title={notice ?? undefined}
            onClick={() => send('accept')}
          >
            <CheckIcon size={15} />
            {sending === 'accept' ? 'Recording…' : 'Accept — record this anchor'}
          </button>
        )}

        {offers('nudge') && (
          <div className="handoff__nudge">
            <div className="handoff__nudge-head">
              <span className="section-sublabel">DEFOCUS NUDGE</span>
              <span className="handoff__nudge-step mono">step {stepNm} nm</span>
            </div>
            <div className="handoff__nudge-row">
              <button
                type="button"
                className="btn btn--ghost btn--sm"
                aria-label="Smaller nudge step"
                aria-disabled={locked || atMin}
                onClick={() => {
                  if (atMin) return;
                  moveStep(-1);
                }}
              >
                <ChevronDownIcon size={13} />
              </button>
              <button
                type="button"
                className="btn btn--ghost btn--sm"
                aria-label={`Nudge defocus down ${stepNm} nm`}
                aria-disabled={locked}
                onClick={() => moveDelta(-1)}
              >
                {MINUS}
              </button>
              <span className="handoff__nudge-value mono">{signedNm(deltaNm)}</span>
              <button
                type="button"
                className="btn btn--ghost btn--sm"
                aria-label={`Nudge defocus up ${stepNm} nm`}
                aria-disabled={locked}
                onClick={() => moveDelta(1)}
              >
                +
              </button>
              <button
                type="button"
                className="btn btn--ghost btn--sm"
                aria-label="Larger nudge step"
                aria-disabled={locked || atMax}
                onClick={() => {
                  if (atMax) return;
                  moveStep(1);
                }}
              >
                <ChevronUpIcon size={13} />
              </button>
            </div>
            <button
              type="button"
              ref={primary === 'nudge' ? primaryRef : undefined}
              className="btn btn--ghost btn--md btn--block"
              aria-disabled={locked || deltaNm === 0}
              title={notice ?? undefined}
              onClick={() => {
                if (locked || deltaNm === 0) return;
                send('nudge', deltaNm * 1e-9);
              }}
            >
              {sending === 'nudge' ? 'Nudging…' : `Apply ${signedNm(deltaNm)} and re-score`}
            </button>
          </div>
        )}

        <div className="handoff__secondary">
          {offers('refocus') && (
            <button
              type="button"
              ref={primary === 'refocus' ? primaryRef : undefined}
              className="btn btn--ghost btn--md"
              aria-disabled={locked}
              title={notice ?? undefined}
              onClick={() => send('refocus')}
            >
              <CenterIcon size={14} />
              {sending === 'refocus' ? 'Refocusing…' : 'Refocus here'}
            </button>
          )}
          {offers('retake') && (
            <button
              type="button"
              ref={primary === 'retake' ? primaryRef : undefined}
              className="btn btn--ghost btn--md"
              aria-disabled={locked}
              title={notice ?? undefined}
              onClick={() => send('retake')}
            >
              {sending === 'retake' ? 'Retaking…' : 'Retake the frame'}
            </button>
          )}
        </div>

        {offers('abort') && (
          <button
            type="button"
            ref={(el) => {
              abortRef.current = el;
              if (primary === 'abort') primaryRef.current = el;
            }}
            className="btn btn--danger btn--md btn--block"
            aria-disabled={locked}
            title={notice ?? undefined}
            onClick={() => {
              if (locked) return;
              setConfirmingAbort(true);
            }}
          >
            <StopIcon size={13} />
            Abort the pass
          </button>
        )}
      </div>

      {notice !== null && (
        <p className="handoff__gate" role="status">
          <AlertIcon size={14} />
          {notice}
        </p>
      )}

      {confirmingAbort && (
        <ConfirmModal
          title="Abort the teach pass?"
          cancelLabel="Keep waiting"
          confirmLabel="Abort the pass"
          fallbackFocus={abortRef}
          onCancel={() => setConfirmingAbort(false)}
          onConfirm={() => {
            setConfirmingAbort(false);
            send('abort');
          }}
        >
          <p className="modal__copy">
            The anchors already accepted are kept and archived; the model is not taught over the
            rest of the range. The stage stays exactly where it is.
          </p>
        </ConfirmModal>
      )}
    </section>
  );
}
