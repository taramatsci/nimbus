import { useEffect, useRef } from 'react';
import { CheckIcon } from '../../icons';
import { useAppState } from '../../store';
import {
  confirmRoiStudy,
  formatMag,
  roiStepGateReason,
  skipRoiStudy,
  useEds,
  type RoiAsk,
  type RoiMagMode,
} from '../../eds';

const MODE_WORD: Record<RoiMagMode, string> = {
  ask_every: 'stopping at every point',
  ask_once: 'asking once, then reusing this magnification',
};

export interface RoiHandoffCardProps {
  i: number;
  n: number;
  ask: RoiAsk | null;
}

export default function RoiHandoffCard({ i, n, ask }: RoiHandoffCardProps) {
  const app = useAppState();
  const eds = useEds();
  const primaryRef = useRef<HTMLButtonElement | null>(null);

  const gate = roiStepGateReason(app);
  const busy = eds.roiActing || eds.roiAborting;
  const locked = gate !== null || busy;
  const notice = gate ?? eds.roiRefused ?? eds.roiError;
  const mode = ask?.magMode ?? null;
  const preDialled = ask?.mag ?? null;
  const referenceMag = ask?.referenceMag ?? null;

  useEffect(() => {
    primaryRef.current?.focus();
  }, []);

  return (
    <section className="handoff" aria-label="Point handoff">
      <div className="handoff__alert" role="alert">
        <div className="handoff__head">
          <span className="pill pill--amber">
            <span className="pill__dot pill__dot--live" />
            needs you
          </span>
          <span className="handoff__count mono">
            point {i} / {n}
          </span>
        </div>

        <h2 className="handoff__title">Magnify in on point R{i}</h2>
      </div>

      <p className="handoff__body">
        The stage is centred on this point at the survey magnification
        {referenceMag === null ? '' : ` (${formatMag(referenceMag)})`}. Dial the magnification up
        at the microscope, check the point sits where you want it, then continue — the pose and a
        reference image are recorded at whatever magnification you set. The map itself runs later,
        unattended.
      </p>
      {preDialled !== null && (
        <p className="handoff__body">
          The loop has set <strong>{formatMag(preDialled)}</strong> from last time — adjust it if
          it looks wrong.
        </p>
      )}
      {ask?.magRestores === true && (
        <p className="handoff__body">
          The loop returns to the survey magnification itself before the next point — do not zoom
          back out by hand.
        </p>
      )}

      <div className="handoff__stats">
        {referenceMag !== null && (
          <div className="handoff__stat">
            <span className="handoff__stat-label">SURVEY MAG</span>
            <span className="handoff__stat-value mono">{formatMag(referenceMag)}</span>
          </div>
        )}
        <div className="handoff__stat">
          <span className="handoff__stat-label">THIS POINT</span>
          <span className="handoff__stat-value mono">
            {preDialled === null ? 'not set yet' : formatMag(preDialled)}
          </span>
        </div>
        {mode !== null && (
          <div className="handoff__stat">
            <span className="handoff__stat-label">ASKING</span>
            <span className="handoff__stat-value">{MODE_WORD[mode]}</span>
          </div>
        )}
      </div>

      <div className="handoff__acts">
        <button
          type="button"
          ref={primaryRef}
          className="btn btn--primary btn--lg btn--block"
          aria-disabled={locked}
          title={notice ?? undefined}
          onClick={() => {
            if (locked) return;
            confirmRoiStudy();
          }}
        >
          <CheckIcon size={15} />
          {eds.roiActing && eds.roiSkipping === null ? 'Recording…' : 'Continue — record this point'}
        </button>

        <div className="handoff__secondary">
          <button
            type="button"
            className="btn btn--ghost btn--md"
            aria-disabled={locked}
            title={notice ?? 'Skip this point — no reference image, no map, no dose'}
            onClick={() => {
              if (locked) return;
              skipRoiStudy();
            }}
          >
            {eds.roiSkipping !== null ? 'Skipping…' : 'Skip this point'}
          </button>
        </div>
      </div>
    </section>
  );
}
