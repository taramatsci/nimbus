import {
  SCAN_SIZES,
  SCAN_SIZE_LABELS,
  setScanSize,
  useAcquisition,
  type ScanSize,
} from '../acquisition';
import {
  acquireGateReason,
  acquireGateTooltip,
  applyScanToLiveView,
  setBlank,
  toggleLive,
  useLivePending,
} from '../drive';
import { useAppState } from '../store';
import { BlankIcon, PlayIcon, StopIcon } from '../icons';
import './rail.css';

// The design draws mode and magnification as controls, but the protocol has
// no set_mode or set_magnification and no message reports the mode — so both
// render as readouts that say exactly where their truth comes from.
const MODE_UNREPORTED =
  'the companion neither reports nor sets the imaging mode — change it at the microscope';

const MAG_UNREPORTED =
  'magnification is set at the microscope; the console reads it off the frame it is shown';

function magText(magKx: number | null): string {
  if (magKx === null || !Number.isFinite(magKx)) return '—';
  const rounded = Math.round(magKx * 10) / 10;
  return `${rounded} kx`;
}

function neighbourSize(size: ScanSize, direction: 1 | -1): ScanSize {
  const at = SCAN_SIZES.indexOf(size);
  const next = Math.min(SCAN_SIZES.length - 1, Math.max(0, at + direction));
  return SCAN_SIZES[next];
}

// A detector dot reports what the console can actually vouch for — HAADF: a
// frame has arrived; EDS: the kernel probed the capability. Physical
// insertion state is not on the wire and must never be inferred from these.
interface DetectorProps {
  name: string;
  on: boolean;
  title: string;
}

function Detector({ name, on, title }: DetectorProps) {
  return (
    <span className={on ? 'det det--on' : 'det'} title={title}>
      <span className="det__dot" aria-hidden="true" />
      {name}
      <span className="visually-hidden">{on ? ' reported' : ' not reported'}</span>
    </span>
  );
}

export default function Instrument() {
  const state = useAppState();
  const acquisition = useAcquisition();
  const livePending = useLivePending();

  // Two gates, because two of these controls are the way *out* of a blocked
  // state rather than more driving: acquiring a frame answers "no frame yet"
  // and "view is stale", and blanking removes dose regardless of the view.
  const acquireGate = acquireGateReason(state);
  const canAcquire = acquireGate === null;
  const acquireTooltip = acquireGateTooltip(state);

  const blankCapable = state.capabilities.beam_blank === true;
  const scanning = state.live;
  const edsCapable =
    state.capabilities.eds_map === true || state.capabilities.eds_point === true;

  // null means the companion has not said — the toggle disables rather than
  // defaulting to "paused", which would be a claim about dose nobody made.
  const scanLabel = scanning === null ? 'Scanning unknown' : scanning ? 'Stop scanning' : 'Start scanning';
  const scanTitle =
    scanning === null
      ? 'the companion has not said whether the scope is scanning'
      : acquireTooltip ?? (scanning ? 'Stop the continuous scan' : 'Start scanning continuously');

  return (
    <>
      <div className="rail-field" title={MODE_UNREPORTED}>
        <span className="section-sublabel">MODE</span>
        <div className="seg seg--sm" role="group" aria-label="Imaging mode">
          <button type="button" className="seg__item" disabled>
            TEM
          </button>
          <button type="button" className="seg__item" disabled>
            STEM
          </button>
        </div>
      </div>

      <div className="rail-field">
        <span className="section-sublabel">DETECTORS</span>
        <div className="det-grid">
          <Detector
            name="HAADF"
            on={state.frame !== null}
            title={
              state.frame
                ? 'the live image feed is arriving from this detector'
                : 'no frame has arrived yet'
            }
          />
          <Detector
            name="EDS"
            on={edsCapable}
            title={
              edsCapable
                ? 'the kernel reports an EDS capability'
                : 'this companion reports no EDS capability'
            }
          />
        </div>
        <span className="rail-note">insertion state is not reported</span>
      </div>

      <div className={'stepper stepper--disabled'} title={MAG_UNREPORTED}>
        <span className="stepper__label">Magnification</span>
        <span className="stepper__value">{magText(state.frame?.meta.magKx ?? null)}</span>
      </div>

      {/* Acquisition settings are deliberately OUTSIDE both gates. Choosing a
          dwell costs nothing and sends nothing; it is the acquire below that
          commands the scope. Locking these with the pen would leave an
          operator unable to even read what the next frame would cost. */}
      <div className="stepper">
        <span className="stepper__label" id="scan-size-label">
          Scan size
        </span>
        <button
          type="button"
          className="stepper__btn"
          onClick={() => setScanSize(neighbourSize(acquisition.size, -1))}
          disabled={acquisition.size === SCAN_SIZES[0]}
          aria-label="Smaller scan size"
          title="Smaller scan size"
        >
          −
        </button>
        <button
          type="button"
          className="stepper__btn"
          onClick={() => setScanSize(neighbourSize(acquisition.size, 1))}
          disabled={acquisition.size === SCAN_SIZES[SCAN_SIZES.length - 1]}
          aria-label="Larger scan size"
          title="Larger scan size"
        >
          +
        </button>
        <span className="stepper__value" aria-labelledby="scan-size-label">
          {SCAN_SIZE_LABELS[acquisition.size]}²
        </span>
      </div>

      <button
        type="button"
        className="btn btn--quiet btn--sm btn--block"
        disabled={!canAcquire}
        title={
          acquireGate ??
          'Retune the live view to this dwell and scan size — the settings above otherwise apply only to the next frame you take'
        }
        onClick={applyScanToLiveView}
      >
        Apply to live view
      </button>

      {/* Blank and acquire sit behind the *acquire* gate, not the movement
          one. Acquiring is how the operator escapes "no frame yet" and "view
          is stale"; blanking only ever takes dose off the sample, and the
          companion exempts it from the staleness veto for that reason. */}
      <div
        className={canAcquire ? 'gated' : 'gated is-locked'}
        title={acquireTooltip}
        aria-disabled={!canAcquire}
      >
        <fieldset className="gate-set" disabled={!canAcquire}>
          <button
            type="button"
            className={scanning ? 'btn btn--lg btn--block btn--scan-on' : 'btn btn--lg btn--block btn--scan-off'}
            disabled={scanning === null || livePending}
            title={scanTitle}
            onClick={toggleLive}
          >
            {scanning ? <StopIcon size={12} /> : <PlayIcon size={12} />}
            {livePending ? 'Waiting…' : scanLabel}
          </button>

          {/* Two explicit buttons, not the design's single toggle: no blank
              state is broadcast, and a toggle would have to guess whether the
              beam is on the sample. */}
          <div className="blank-row" role="group" aria-label="Beam blank">
            <button
              type="button"
              className={blankCapable ? 'btn btn--md btn--blank' : 'btn btn--md btn--blank is-uncapable'}
              disabled={!blankCapable}
              title={
                blankCapable
                  ? 'Blank the beam between acquisitions'
                  : 'requires server patch NIMB-10 — redeploy on-site'
              }
              onClick={() => setBlank(true)}
            >
              <BlankIcon size={14} />
              Blank beam
            </button>
            <button
              type="button"
              className={blankCapable ? 'btn btn--md btn--blank' : 'btn btn--md btn--blank is-uncapable'}
              disabled={!blankCapable}
              title={
                blankCapable
                  ? 'Unblank the beam'
                  : 'requires server patch NIMB-10 — redeploy on-site'
              }
              onClick={() => setBlank(false)}
            >
              Unblank
            </button>
          </div>
          {!blankCapable && <span className="cap-marker">NIMB-10</span>}
        </fieldset>
      </div>
    </>
  );
}
