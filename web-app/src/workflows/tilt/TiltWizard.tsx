import { useMemo, useState } from 'react';
import { formatSeconds } from '../../eds';
import { useAppState } from '../../store';
import {
  ALPHA_MAX_DEG,
  ALPHA_MIN_DEG,
  ANCHOR_STEP_MAX_DEG,
  ANCHOR_STEP_MIN_DEG,
  MAX_TILTS,
  NOTE_MAX,
  STEP_MAX_DEG,
  STEP_MIN_DEG,
  anchorCount,
  anchorOverlapWarning,
  formError,
  formatDeg,
  formatStepDeg,
  setAfDwellUs,
  setAlphaEndDeg,
  setAlphaStartDeg,
  setAlphaStepDeg,
  setAnchorStepDeg,
  setAutofocus,
  setDwellUs,
  setMode,
  setNote,
  setTeachAutofocus,
  setTeachDwellUs,
  startTeachPass,
  startTiltSeries,
  taughtGateReason,
  teachFormError,
  tiltCount,
  tiltGateReason,
  useTomo,
} from '../../tomo';
import {
  EstimateCard,
  RadioCardGroup,
  SettingsGroup,
  SettingsNote,
  StepperRow,
  ToggleRow,
  WizardShell,
  useWizard,
  type WizardStep,
} from '../../wizard';
import { TiltLadder, formatAngle } from './TiltLadder';
import {
  AF_DEFAULTS,
  BAYES_MAX_ITERATIONS,
  BAYES_MIN_ITERATIONS,
  CENTRING_DEFAULTS,
  COARSE_INCREMENT_NM,
  COARSE_MAX_NM,
  COARSE_MIN_NM,
  DEFAULT_FRAME_SIDE,
  FINE_MAX_NM,
  FINE_MIN_NM,
  RESIDUAL_OVERHEAD_S,
  afProbeCount,
  estimateTilt,
  type AfMethod,
} from './estimate';
import './tilt.css';

const ANGLE_INCREMENT_DEG = 5;
const STEP_INCREMENT_DEG = 0.5;
const DWELL_LADDER = [0.1, 0.25, 0.5, 1, 2, 3, 4, 8, 16, 32, 64];
const AF_DWELL_LADDER = [0.1, 0.25, 0.5, 1, 1.25, 2, 4, 8, 16, 32, 64];

function round3(value: number): number {
  return Math.round(value * 1000) / 1000;
}

function ladderMove(ladder: number[], value: number, dir: 1 | -1): number {
  const low = ladder[0];
  const high = ladder[ladder.length - 1];
  if (dir === 1) {
    const up = ladder.find((v) => v > value + 1e-9);
    return up ?? high;
  }
  const down = [...ladder].reverse().find((v) => v < value - 1e-9);
  return down ?? low;
}

function seriesAngles(startDeg: number, endDeg: number, stepDeg: number): number[] {
  const n = tiltCount(startDeg, endDeg, stepDeg);
  if (n < 1 || n > MAX_TILTS) return [];
  const dir = endDeg >= startDeg ? 1 : -1;
  const step = Math.abs(stepDeg);
  return Array.from({ length: n }, (_, i) => round3(startDeg + dir * step * i));
}

function formatShape(rows: number, cols: number): string {
  return rows === cols ? `${rows}²` : `${rows}×${cols}`;
}

export interface TiltWizardProps {
  onExit: () => void;
}

export default function TiltWizard({ onExit }: TiltWizardProps) {
  const tomo = useTomo();
  const app = useAppState();
  const [afMethod, setAfMethod] = useState<AfMethod>(tomo.autofocus ? 'variance' : 'off');
  const [correct, setCorrect] = useState(true);
  const [coarseHalfRangeNm, setCoarseHalfRangeNm] = useState<number>(
    AF_DEFAULTS.coarseHalfRangeNm,
  );
  const [fineStepNm, setFineStepNm] = useState<number>(AF_DEFAULTS.fineStepNm);
  const [restoreIfWorse, setRestoreIfWorse] = useState<boolean>(AF_DEFAULTS.restoreIfWorse);
  const [bayesIterations, setBayesIterations] = useState<number>(AF_DEFAULTS.bayesIterations);

  const predict = tomo.mode === 'taught';
  const angles = seriesAngles(tomo.alphaStartDeg, tomo.alphaEndDeg, tomo.alphaStepDeg);
  const n = tiltCount(tomo.alphaStartDeg, tomo.alphaEndDeg, tomo.alphaStepDeg);
  const lastAngle = angles.length > 0 ? angles[angles.length - 1] : tomo.alphaStartDeg;
  const shortOfEnd = Math.abs(lastAngle - tomo.alphaEndDeg) > 1e-6;
  const anchors = anchorCount(tomo);
  const anchorAngles = seriesAngles(tomo.alphaStartDeg, tomo.alphaEndDeg, tomo.anchorStepDeg);
  const frameShape = app.frame?.meta.shape ?? null;
  const frameRows = frameShape === null ? DEFAULT_FRAME_SIDE : Math.max(1, frameShape[0]);
  const frameCols = frameShape === null ? DEFAULT_FRAME_SIDE : Math.max(1, frameShape[1]);
  const shapeLabel = formatShape(frameRows, frameCols);
  const calibrated = app.capabilities.beam_calibrated === true;
  const modelStale = taughtGateReason(tomo);
  const needsTeach = predict && modelStale !== null;
  const rangeInvalid = formError(tomo);
  const teachInvalid = teachFormError(tomo);
  const overlap = anchorOverlapWarning(tomo, app.frame);
  const scopeGate = tiltGateReason(app);

  const dwellConsumers = [
    ...(afMethod !== 'off' ? ['autofocus probes'] : []),
    ...(calibrated ? ['the alignment frames that null the residual'] : []),
    ...(predict ? ['the teach pass’s recentring frames'] : []),
  ];
  const dwellConsumerList =
    dwellConsumers.length < 2
      ? (dwellConsumers[0] ?? '')
      : `${dwellConsumers.slice(0, -1).join(', ')} and ` +
        `${dwellConsumers[dwellConsumers.length - 1]}`;

  const asked = {
    afMethod,
    coarseHalfRangeNm,
    coarseStepNm: AF_DEFAULTS.coarseStepNm,
    fineStepNm,
    fineHalfRangeNm: AF_DEFAULTS.coarseStepNm,
    restoreIfWorse,
    bayesIterations,
  };
  const askedProbes = afProbeCount(asked);
  const coarseProbes = afProbeCount({ ...asked, afMethod: 'variance', fineStepNm: 0, restoreIfWorse: false });
  const fineProbes =
    afProbeCount({
      ...asked,
      afMethod: 'variance',
      coarseStepNm: 0,
      coarseHalfRangeNm: 0,
      restoreIfWorse: false,
    }) - 1;
  const afDefaulted =
    afMethod === 'bayes' ||
    coarseHalfRangeNm !== AF_DEFAULTS.coarseHalfRangeNm ||
    fineStepNm !== AF_DEFAULTS.fineStepNm ||
    restoreIfWorse !== AF_DEFAULTS.restoreIfWorse;

  const estimate = estimateTilt({
    angleCount: n,
    frameRows,
    frameCols,
    dwellUs: tomo.dwellUs,
    afDwellUs: tomo.afDwellUs,
    alignDwellUs: tomo.afDwellUs,
    predict,
    correct: calibrated,
    afMethod: afMethod === 'off' ? 'off' : 'variance',
    coarseHalfRangeNm: AF_DEFAULTS.coarseHalfRangeNm,
    coarseStepNm: AF_DEFAULTS.coarseStepNm,
    fineStepNm: AF_DEFAULTS.fineStepNm,
    fineHalfRangeNm: AF_DEFAULTS.coarseStepNm,
    restoreIfWorse: AF_DEFAULTS.restoreIfWorse,
    bayesIterations: AF_DEFAULTS.bayesIterations,
    residualIters: CENTRING_DEFAULTS.residualIters,
  });

  const perStep = Math.round(estimate.perStepSeconds);
  const rangeGate = () => rangeInvalid;
  const teachGate = () => (needsTeach ? teachInvalid : null);

  const steps = useMemo<WizardStep[]>(() => {
    const range: WizardStep = {
      id: 'range',
      title: 'Range & frame',
      gate: rangeGate,
      render: () => (
        <SettingsGroup title="Range">
          <StepperRow
            label="From"
            value={formatDeg(tomo.alphaStartDeg)}
            onDecrement={() => setAlphaStartDeg(tomo.alphaStartDeg - ANGLE_INCREMENT_DEG)}
            onIncrement={() => setAlphaStartDeg(tomo.alphaStartDeg + ANGLE_INCREMENT_DEG)}
            decrementDisabled={tomo.alphaStartDeg <= ALPHA_MIN_DEG}
            incrementDisabled={tomo.alphaStartDeg >= ALPHA_MAX_DEG}
          />
          <StepperRow
            label="To"
            value={formatDeg(tomo.alphaEndDeg)}
            onDecrement={() => setAlphaEndDeg(tomo.alphaEndDeg - ANGLE_INCREMENT_DEG)}
            onIncrement={() => setAlphaEndDeg(tomo.alphaEndDeg + ANGLE_INCREMENT_DEG)}
            decrementDisabled={tomo.alphaEndDeg <= ALPHA_MIN_DEG}
            incrementDisabled={tomo.alphaEndDeg >= ALPHA_MAX_DEG}
          />
          <StepperRow
            label="Step"
            value={formatStepDeg(tomo.alphaStepDeg)}
            onDecrement={() => setAlphaStepDeg(tomo.alphaStepDeg - STEP_INCREMENT_DEG)}
            onIncrement={() => setAlphaStepDeg(tomo.alphaStepDeg + STEP_INCREMENT_DEG)}
            decrementDisabled={tomo.alphaStepDeg <= STEP_MIN_DEG}
            incrementDisabled={tomo.alphaStepDeg >= STEP_MAX_DEG}
          />
          <StepperRow
            label="Frame dwell"
            value={`${tomo.dwellUs} µs`}
            onDecrement={() => setDwellUs(ladderMove(DWELL_LADDER, tomo.dwellUs, -1))}
            onIncrement={() => setDwellUs(ladderMove(DWELL_LADDER, tomo.dwellUs, 1))}
            decrementDisabled={tomo.dwellUs <= DWELL_LADDER[0]}
            incrementDisabled={tomo.dwellUs >= DWELL_LADDER[DWELL_LADDER.length - 1]}
          />
          <SettingsNote>
            {`${n} angle${n === 1 ? '' : 's'} · one saved frame at each, ${shapeLabel} at ${tomo.dwellUs} µs.`}
          </SettingsNote>
          <SettingsNote>
            {shortOfEnd
              ? `${formatStepDeg(tomo.alphaStepDeg)} does not divide this span, so the last angle is ` +
                `${formatAngle(lastAngle)}, short of the ${formatDeg(tomo.alphaEndDeg)} you asked for — the ` +
                'companion counts the same way and stops there.'
              : `The series runs ${formatAngle(angles[0] ?? tomo.alphaStartDeg)} → ${formatAngle(lastAngle)}.`}
          </SettingsNote>
          {n === 1 && (
            <SettingsNote tone="warn">
              One angle is a single frame, not a series — widen the range or narrow the step if you meant to tilt.
            </SettingsNote>
          )}
          <SettingsNote>
            {frameShape === null
              ? `No frame has arrived yet, so the estimate assumes ${DEFAULT_FRAME_SIDE}² — the shape the series ` +
                'takes unless the companion was attended with another.'
              : `Frame shape is the companion's, not this tab's: the last frame came in at ${frameRows}×${frameCols}.`}
          </SettingsNote>
        </SettingsGroup>
      ),
    };

    const centred: WizardStep = {
      id: 'centred',
      title: 'Keep centred',
      render: () => (
        <SettingsGroup title="Keep the feature centred">
          <ToggleRow
            label="Predict — move the stage to taught positions"
            checked={predict}
            onChange={(on) => setMode(on ? 'taught' : 'direct')}
          />
          <SettingsNote>
            {!predict
              ? 'Without prediction there is no teach pass, and correction has to do all the work.'
              : needsTeach
                ? `A teach pass has been added to the steps: you walk ${anchors} tilts once and centre the feature ` +
                  `by hand at each. A predicted move larger than ${CENTRING_DEFAULTS.feedforwardMaxUm} µm is skipped ` +
                  'and logged — it usually means a bad model or a wrong eucentric height.'
                : 'The kernel already holds a model that covers this range, so the series can feed it forward ' +
                  'straight away. The teach step is still there if you want to re-teach.'}
          </SettingsNote>
          <ToggleRow
            label="Correct — null the residual with beam shift"
            checked={correct}
            onChange={setCorrect}
          />
          <SettingsNote>
            {correct
              ? `Up to ${CENTRING_DEFAULTS.residualIters} alignment frames per step, or until the residual is under ` +
                `${CENTRING_DEFAULTS.residualTolNm} nm. Warns past ${CENTRING_DEFAULTS.beamShiftWarnNm} nm, where ` +
                'you should recentre the stage by hand. The first step has nothing to correct against, so it is skipped there.'
              : 'Nothing corrects the drift between steps.'}
          </SettingsNote>
          <SettingsNote tone={calibrated ? 'default' : 'warn'}>
            {calibrated
              ? 'Beam shift is calibrated for this session, so the residual can be nulled with the ' +
                'backlash-free corrector.'
              : 'Beam shift is not calibrated for this session: the series tilts, predicts and focuses, but no ' +
                'residual is nulled whatever this toggle says. Calibrate in the notebook and pass it to attend().'}
          </SettingsNote>
          {calibrated && !correct && (
            <SettingsNote tone="warn">
              The companion carries no parameter for this yet — with beam shift calibrated the series nulls the
              residual anyway, so the estimate keeps its cost.
            </SettingsNote>
          )}
        </SettingsGroup>
      ),
    };

    const autofocus: WizardStep = {
      id: 'autofocus',
      title: 'Autofocus',
      render: () => (
        <>
          <SettingsGroup title="Autofocus method">
            <RadioCardGroup<AfMethod>
              name="tilt-af-method"
              legend="Autofocus method"
              value={afMethod}
              onChange={(next) => {
                setAfMethod(next);
                setAutofocus(next !== 'off');
              }}
              options={[
                {
                  value: 'variance',
                  label: 'Two-stage variance',
                  description:
                    `Coarse comb over ±${coarseHalfRangeNm} nm in ${AF_DEFAULTS.coarseStepNm} nm, then a fine comb ` +
                    `at ${fineStepNm} nm around the best score. ${askedProbes} probe frames per step.`,
                },
                {
                  value: 'bayes',
                  label: 'Bayesian optimisation',
                  description:
                    'Model-guided search with UCB acquisition and early stop. Fewer frames when it converges, ' +
                    'variable when it does not.',
                },
                {
                  value: 'off',
                  label: 'Off',
                  description: predict
                    ? 'Nothing searches for focus. The taught defocus is set at every tilt on its own.'
                    : 'Focus is left alone — with no teach pass, nothing sets it between tilts.',
                },
              ]}
            />
          </SettingsGroup>
          {afMethod === 'variance' && (
            <SettingsGroup title="Search">
              <StepperRow
                label="Coarse half-range"
                value={`${coarseHalfRangeNm} nm`}
                onDecrement={() =>
                  setCoarseHalfRangeNm(Math.max(COARSE_MIN_NM, coarseHalfRangeNm - COARSE_INCREMENT_NM))
                }
                onIncrement={() =>
                  setCoarseHalfRangeNm(Math.min(COARSE_MAX_NM, coarseHalfRangeNm + COARSE_INCREMENT_NM))
                }
                decrementDisabled={coarseHalfRangeNm <= COARSE_MIN_NM}
                incrementDisabled={coarseHalfRangeNm >= COARSE_MAX_NM}
              />
              <StepperRow
                label="Fine step"
                value={`${fineStepNm} nm`}
                onDecrement={() => setFineStepNm(Math.max(FINE_MIN_NM, fineStepNm - 1))}
                onIncrement={() => setFineStepNm(Math.min(FINE_MAX_NM, fineStepNm + 1))}
                decrementDisabled={fineStepNm <= FINE_MIN_NM}
                incrementDisabled={fineStepNm >= FINE_MAX_NM}
              />
              <ToggleRow
                label="Restore focus if the search made it worse"
                checked={restoreIfWorse}
                onChange={setRestoreIfWorse}
              />
              <SettingsNote>
                {`${coarseProbes} coarse + ${fineProbes} fine` +
                  `${restoreIfWorse ? ' + 1 to re-score the focus you started from' : ''} = ${askedProbes} probe ` +
                  `frames per step, each ${shapeLabel} at the ${tomo.afDwellUs} µs probe dwell.`}
              </SettingsNote>
              <SettingsNote>
                {`The fine comb spans ±${AF_DEFAULTS.coarseStepNm} nm around the best coarse score and is swept from ` +
                  `scratch — its centre is measured again, not reused. The half-range is capped at ` +
                  `${AF_DEFAULTS.maxHalfRangeNm} nm, past which the C1 lens loop is stressed.`}
              </SettingsNote>
            </SettingsGroup>
          )}
          {afMethod === 'bayes' && (
            <SettingsGroup title="Search">
              <StepperRow
                label="Iterations"
                value={`${bayesIterations}`}
                onDecrement={() => setBayesIterations(Math.max(BAYES_MIN_ITERATIONS, bayesIterations - 1))}
                onIncrement={() => setBayesIterations(Math.min(BAYES_MAX_ITERATIONS, bayesIterations + 1))}
                decrementDisabled={bayesIterations <= BAYES_MIN_ITERATIONS}
                incrementDisabled={bayesIterations >= BAYES_MAX_ITERATIONS}
              />
              <SettingsNote>
                {`UCB factor ${AF_DEFAULTS.ucbFactor.toFixed(1)}, early stop at ` +
                  `${AF_DEFAULTS.earlyStopFactor.toFixed(1)} of the best acquisition value. One seed probe plus up ` +
                  `to ${bayesIterations} more — at most ${askedProbes} frames a step, fewer when it converges early.`}
              </SettingsNote>
            </SettingsGroup>
          )}
          {afMethod === 'off' && (
            <SettingsGroup title="Search">
              <SettingsNote>
                {predict
                  ? 'Nothing refocuses between tilts. The taught defocus is applied at every tilt instead, ' +
                    'linearly interpolated between the anchors, so the series holds the focus the teach pass ' +
                    'recorded.'
                  : 'Nothing refocuses between tilts, and with no teach pass there is no taught defocus to ' +
                    'apply either: the series runs at whatever focus it starts from.'}
              </SettingsNote>
            </SettingsGroup>
          )}
          {afMethod !== 'off' && predict && (
            <SettingsGroup title="Taught focus">
              <SettingsNote>
                The interpolated taught defocus is applied first and is where the search starts, so a drifted lens
                never becomes the centre of the sweep.
              </SettingsNote>
            </SettingsGroup>
          )}
          {afDefaulted && (
            <SettingsGroup title="What the scope will run">
              <SettingsNote tone="warn">
                {'The companion carries autofocus as on or off only, so the method and its search parameters go no ' +
                  `further than this card: the scope runs the two-stage variance search at ` +
                  `±${AF_DEFAULTS.coarseHalfRangeNm} nm / ${AF_DEFAULTS.fineStepNm} nm with restore-if-worse on — ` +
                  `${estimate.probesPerStep} probe frames a step, which is what the estimate prices.`}
              </SettingsNote>
            </SettingsGroup>
          )}
          {(afMethod !== 'off' || calibrated || predict) && (
            <SettingsGroup title="Probe frames">
              <StepperRow
                label="Probe dwell"
                value={`${tomo.afDwellUs} µs`}
                onDecrement={() => setAfDwellUs(ladderMove(AF_DWELL_LADDER, tomo.afDwellUs, -1))}
                onIncrement={() => setAfDwellUs(ladderMove(AF_DWELL_LADDER, tomo.afDwellUs, 1))}
                decrementDisabled={tomo.afDwellUs <= AF_DWELL_LADDER[0]}
                incrementDisabled={tomo.afDwellUs >= AF_DWELL_LADDER[AF_DWELL_LADDER.length - 1]}
              />
              <SettingsNote>
                {`Every service frame runs at this dwell — ${dwellConsumerList} — ` +
                  `${formatSeconds(estimate.probeSeconds)} each against ` +
                  `${formatSeconds(estimate.savedSeconds)} for the frame you keep.`}
              </SettingsNote>
              {(afMethod !== 'off' || calibrated) && (
                <SettingsNote>
                  {`${afMethod === 'off' ? '' : `${estimate.probesPerStep} probes × ${n} ` +
                    `step${n === 1 ? '' : 's'} = ${estimate.probeFrames} extra frames of dose, ` +
                    `${formatSeconds(estimate.autofocusSeconds)} a step`}` +
                    `${afMethod !== 'off' && calibrated ? ', plus ' : ''}` +
                    `${calibrated ? `${estimate.alignFrames} alignment frames` : ''}` +
                    `${afMethod === 'off' && calibrated ? ' across the series' : ''}.`}
                </SettingsNote>
              )}
            </SettingsGroup>
          )}
        </>
      ),
    };

    const teach: WizardStep = {
      id: 'teach',
      title: 'Teach pass',
      gate: teachGate,
      render: () => (
        <SettingsGroup title="Teach pass">
          <StepperRow
            label="Anchor step"
            value={formatStepDeg(tomo.anchorStepDeg)}
            onDecrement={() => setAnchorStepDeg(tomo.anchorStepDeg - 1)}
            onIncrement={() => setAnchorStepDeg(tomo.anchorStepDeg + 1)}
            decrementDisabled={tomo.anchorStepDeg <= ANCHOR_STEP_MIN_DEG}
            incrementDisabled={tomo.anchorStepDeg >= ANCHOR_STEP_MAX_DEG}
          />
          <StepperRow
            label="Anchor dwell"
            value={`${tomo.teachDwellUs} µs`}
            onDecrement={() => setTeachDwellUs(ladderMove(DWELL_LADDER, tomo.teachDwellUs, -1))}
            onIncrement={() => setTeachDwellUs(ladderMove(DWELL_LADDER, tomo.teachDwellUs, 1))}
            decrementDisabled={tomo.teachDwellUs <= DWELL_LADDER[0]}
            incrementDisabled={tomo.teachDwellUs >= DWELL_LADDER[DWELL_LADDER.length - 1]}
          />
          <ToggleRow
            label="Focus at each anchor, and record it in the model"
            checked={tomo.teachAutofocus}
            onChange={setTeachAutofocus}
          />
          <SettingsNote>
            {`${anchors} anchors — ${anchorAngles.map((a) => formatAngle(a)).join(' · ')} — visited in acquisition ` +
              'order. At each one the stage tilts, settles and waits while you recentre the feature and focus it.'}
          </SettingsNote>
          <SettingsNote>
            Recentre by moving the <strong>stage</strong>, never beam shift: the pass records where the stage has to
            sit, and a beam-shifted view teaches the wrong position.
          </SettingsNote>
          <SettingsNote>
            {`When the last anchor is recorded the stage returns to ${formatDeg(tomo.alphaStartDeg)} and re-matches ` +
              'the reference image, so the series starts from the view you taught.'}
          </SettingsNote>
          <SettingsNote tone={needsTeach ? 'warn' : 'good'}>
            {needsTeach
              ? `${modelStale ?? 'No model yet.'} Running from here does the teach pass and nothing else — come ` +
                'back and Run a second time for the series.'
              : `✓ Model held over ${formatDeg(tomo.teachModel?.alphaMinDeg ?? 0)} → ` +
                `${formatDeg(tomo.teachModel?.alphaMaxDeg ?? 0)} · ${tomo.teachModel?.nAnchors ?? 0} anchors. Run ` +
                'goes straight to the series; change anything here and it becomes a re-teach.'}
          </SettingsNote>
          {overlap !== null && <SettingsNote tone="warn">{overlap}</SettingsNote>}
        </SettingsGroup>
      ),
    };

    const review: WizardStep = {
      id: 'review',
      title: 'Review & run',
      gate: () => scopeGate ?? rangeGate() ?? teachGate(),
      nextLabel: needsTeach ? `Run teach pass · ${anchors} anchors` : `Run workflow · ${n} tilts`,
      footerNote: needsTeach
        ? 'this Run does the teach pass only — the series is a second Run once the model is taught'
        : 'the workflow takes the pen when you run it and releases it when it ends',
      render: () => (
        <SettingsGroup title="What will happen">
          {needsTeach ? (
            <>
              <SettingsNote tone="warn">
                {`1 · This Run starts the teach pass and stops there: ${anchors} anchors from ` +
                  `${formatDeg(tomo.alphaStartDeg)}, you recentre the stage and focus at each, then the stage ` +
                  `returns to ${formatDeg(tomo.alphaStartDeg)}. No series frames are taken.`}
              </SettingsNote>
              <SettingsNote>
                2 · When the pass ends the kernel holds the model. Come back to this wizard and Run a second time —
                that Run is the series, and it will say so.
              </SettingsNote>
            </>
          ) : (
            <SettingsNote>
              {`1 · ${n} angle${n === 1 ? '' : 's'} from ${formatAngle(angles[0] ?? tomo.alphaStartDeg)} to ` +
                `${formatAngle(lastAngle)} in ${formatStepDeg(tomo.alphaStepDeg)} steps, one saved frame each at ` +
                `${shapeLabel} / ${tomo.dwellUs} µs.` +
                (shortOfEnd ? ` The span does not divide evenly, so it stops short of ${formatDeg(tomo.alphaEndDeg)}.` : '')}
            </SettingsNote>
          )}
          {!needsTeach && (
            <SettingsNote>
              {predict
                ? '2 · The taught model the kernel holds is fed forward at every tilt; a predicted move past ' +
                  `${CENTRING_DEFAULTS.feedforwardMaxUm} µm is skipped and logged.`
                : '2 · Nothing is predicted — no teach pass, and the stage gets no help beyond the correction.'}
            </SettingsNote>
          )}
          {!needsTeach && (
            <SettingsNote>
              {`3 · Per tilt: tilt and settle · ${predict ? 'feed the taught position forward · ' : ''}` +
                `${afMethod === 'off' ? 'no refocus' : 'two-stage variance autofocus'}` +
                `${calibrated ? ' · null the residual with beam shift, from the second tilt on' : ''} · acquire and ` +
                'save the frame.'}
            </SettingsNote>
          )}
          {!needsTeach && (
            <SettingsNote>
              {`4 · ${formatSeconds(estimate.perStepSeconds)} a step — tilt and settle ` +
                `${formatSeconds(estimate.tiltSeconds)}` +
                `${predict ? `, feed-forward ${formatSeconds(estimate.feedForwardSeconds)}` : ''}` +
                `${afMethod === 'off' ? '' : `, ${estimate.probesPerStep} probes at ${tomo.afDwellUs} µs ` +
                  `${formatSeconds(estimate.autofocusSeconds)}`}` +
                `${calibrated ? `, ${CENTRING_DEFAULTS.residualIters} alignment frames at the ${tomo.afDwellUs} µs ` +
                  `probe dwell plus ${RESIDUAL_OVERHEAD_S} s of correlation and settle ` +
                  `${formatSeconds(estimate.correctSeconds)}` : ''}` +
                `, saved frame ${formatSeconds(estimate.savedSeconds)}.`}
            </SettingsNote>
          )}
          {!needsTeach && calibrated && !correct && (
            <SettingsNote tone="warn">
              Correction is switched off in this wizard, but the companion has no parameter for it: with beam shift
              calibrated the series nulls the residual regardless, so the estimate above counts it.
            </SettingsNote>
          )}
          {!needsTeach && afDefaulted && (
            <SettingsNote tone="warn">
              {'Autofocus reaches the scope as on or off only, so the scope runs the two-stage variance search at ' +
                'its defaults until method selection reaches the wire. The estimate prices that, not the card.'}
            </SettingsNote>
          )}
          <SettingsNote>
            {needsTeach
              ? '3 · The pass is archived as its own run — the anchor frames, the stage pose at each anchor and the ' +
                'model it learned.'
              : '5 · Everything is archived as one run — a frame per angle, the per-step residual, defocus and stage ' +
                'pose, and the parameters used.'}
          </SettingsNote>
          {scopeGate !== null && <SettingsNote tone="warn">{scopeGate}</SettingsNote>}
        </SettingsGroup>
      ),
    };

    return [range, centred, autofocus, ...(predict ? [teach] : []), review];
  }, [
    tomo,
    app,
    predict,
    correct,
    afMethod,
    coarseHalfRangeNm,
    fineStepNm,
    restoreIfWorse,
    bayesIterations,
    askedProbes,
    coarseProbes,
    fineProbes,
    afDefaulted,
    dwellConsumerList,
    n,
    anchors,
    lastAngle,
    shortOfEnd,
    shapeLabel,
    calibrated,
    needsTeach,
    perStep,
  ]);

  const nav = useWizard(steps);

  const estimateCard = (
    <EstimateCard
      rows={[
        { label: `${n} angle${n === 1 ? '' : 's'}`, value: `${perStep} s each` },
        {
          label: 'Autofocus',
          value:
            afMethod === 'off'
              ? 'off'
              : `${estimate.probesPerStep} probes per step · ${estimate.probeFrames} frames`,
        },
        { label: 'Frame', value: `${shapeLabel} at ${tomo.dwellUs} µs` },
      ]}
      attended={{
        label: needsTeach ? `Your time · teach pass, ${anchors} anchors` : 'Your time',
        unpredictable: needsTeach,
        value: needsTeach ? undefined : predict ? 'none — reusing the taught model' : 'none',
      }}
      unattended={{
        label: 'Unattended · tilt series',
        value: needsTeach ? 'a second Run' : formatSeconds(estimate.seriesSeconds),
      }}
      total={{
        label: 'Total',
        value: needsTeach ? undefined : formatSeconds(estimate.seriesSeconds),
        unpredictable: needsTeach,
      }}
      note={
        needsTeach
          ? 'This Run is the teach pass alone — it waits on you at every anchor and never times out. The series ' +
            'is a second Run once the model is taught.'
          : undefined
      }
    />
  );

  return (
    <div className="tilt-wiz" data-current-step={nav.step?.id ?? ''}>
      <WizardShell
        nav={nav}
        workflowName="Tilt series"
        note={tomo.note}
        noteMaxLength={NOTE_MAX}
        onNoteChange={setNote}
        onExit={onExit}
        onRun={() => {
          if (needsTeach) startTeachPass();
          else startTiltSeries();
          onExit();
        }}
        estimate={estimateCard}
        evidence={
          <TiltLadder
            angles={angles}
            anchors={predict ? anchorAngles : []}
            label={
              n < 1
                ? 'no angles in this range'
                : `${n} angle${n === 1 ? '' : 's'} · ${formatStepDeg(tomo.alphaStepDeg)} apart` +
                  (predict ? ` · ${anchors} anchors` : '')
            }
          />
        }
      />
    </div>
  );
}
