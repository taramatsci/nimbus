import { useMemo, useState } from 'react';
import {
  MAX_SIGMA_MAX,
  MAX_SIGMA_MIN,
  MAX_STUDY_POINTS,
  MIN_SIGMA_MAX,
  MIN_SIGMA_MIN,
  NOTE_MAX,
  POINT_DWELL_MAX_S,
  POINT_DWELL_MIN_S,
  THRESHOLD_MAX,
  THRESHOLD_MIN,
  addManualPoint,
  blobsGateReason,
  clearBlobs,
  edsState,
  formatSeconds,
  moveSelectedBlob,
  removeBlob,
  reorderSelectedBlobs,
  requestDetectBlobs,
  selectedBlobs,
  setMaxSigma,
  setMinSigma,
  setNote,
  setPointDwellS,
  setThreshold,
  startPointStudy,
  studyGateReason,
  useEds,
} from '../../eds';
import { NumberField } from '../../panels/EdsControls';
import { useAppState } from '../../store';
import {
  EstimateCard,
  RadioCardGroup,
  SettingsGroup,
  SettingsNote,
  SettingsRow,
  ToggleRow,
  WizardShell,
  useWizard,
  type WizardStep,
} from '../../wizard';
import { AbsentRow } from '../shared/AbsentRow';
import { PeriodicTable } from '../shared/PeriodicTable';
import { SurveyPicker } from '../shared/SurveyPicker';
import { formatShiftUm, useSurveyCapture } from '../shared/useSurveyCapture';
import { estimatePoint, nearestNeighbourOrder, pathLengthPx } from './estimate';
import './point.css';

const LIVE_TIME_BUDGET =
  'This is the wall-clock budget the study spends on each point, not a counted live time. The spectrometer divides it by what a sweep costs and collects that many sweeps, and it only learns what a sweep costs after it has timed one — so the same number can buy a different number of sweeps on a cold column than on a warm one. Read it as “about this long per point”, and read the counts, not the clock, when you compare spectra.';

const ENDLESS_ABSENT =
  'point_study carries no collection mode and no sweep count — control.py accepts eds_dwell_s and the point list, nothing else — so Sweep is not a choice here, it is simply what happens. Endless would be wrong for this workflow anyway: it collects until somebody stops it, and a queue of points has nobody watching each one — the abort this run does have stops the whole queue, not one endless spectrum.';

const HAADF_ABSENT =
  'point_study has no HAADF-alongside switch and no HAADF dwell of its own. The survey from step 1 is handed to the experiment as the run’s one image, and it is the only image archived. On a column whose scan controller images the field before each spectrum, those frames are rastered at the companion’s live dwell and thrown away — they cost time and dose, and none of them reaches the archive, because the point list describes the step 1 survey and swapping in a different image per point would leave every point describing a different frame.';

const ELEMENTS_CLIENT_ONLY =
  'point_study takes no element list — the companion passes none to the experiment, and a list of symbols would be emptied by the parameter clip before the command was even queued. Nothing here reaches the scope; the selection is kept in this browser for when REVIEW can quantify the spectra.';

const DISPERSION_ABSENT =
  'On a column whose EDS is on the TEM raster, dispersion index 13 and spot size 3 are sent explicitly on every point, exactly as they always have been — measured on real sessions and written down in WORKFLOWS.md, so they override whatever the microscope class declares. On a column whose EDS runs on its own scan controller the experiment defers to the instrument instead: that client refuses a dispersion index it cannot apply, rather than letting the archive claim a setting the acquisition never used. point_study carries no parameter for either, so neither can be changed from here.';

const ED_OFF =
  'Electron diffraction stays off, and this is not a default you can flip: run_point_study has no diffraction pass at all — the parameter exists only on the single-point experiment. It stays off deliberately, because the testing log requires a scientist present, and it is never quietly turned on.';

const POSITION_REPR =
  'Each point is sent as a pixel in the survey, and the companion converts it twice: to beam_position_m — metres from the survey centre, using the survey’s own pixel size — and to a fraction of the field, (x, y) in [−1, 1]. The experiment uses whichever one its instrument can act on and records which did the aiming. A column whose EDS runs on its own scan controller takes the fraction, which needs no pixel calibration; a column whose EDS is on the TEM raster takes the metres. Neither is guessed here and neither is substituted for the other: an instrument offered only metres it cannot use still refuses the run outright, before any dose. What both rest on is that the survey you picked on and the field the spectrometer addresses cover the same area — the companion cannot check that. Run `nimbus verify-targeting` on this column before you trust a point list.';

const ABORT_BETWEEN_POINTS =
  'You can stop it while it runs. The abort is read between points, so the spectrum being collected finishes first and the queue stops there; the points already collected are kept and archived as a run marked incomplete.';

const DETECT_REUSES =
  'Detect runs on the survey itself — no frame is acquired, no dose is spent, and the survey does not change, so σ and threshold can be tried as often as you like';

const ORDER_MATTERS =
  'The beam visits these in the order they are listed: the list is sent as two arrays and walked from the top. Reordering here reorders the run.';

type CollectionMode = 'sweep' | 'endless';

export interface PointWizardProps {
  onExit: () => void;
}

export default function PointWizard({ onExit }: PointWizardProps) {
  const eds = useEds();
  const app = useAppState();

  const [elements, setElements] = useState<string[]>([]);
  const [haadf, setHaadf] = useState(false);
  const [announcement, setAnnouncement] = useState('');

  /**
   * Say what the list became, not just that something moved.
   *
   * `P3` names a slot, not a particle: every move renumbers the labels under
   * the reader, so a control that only announced its own name would report a
   * change to a point that is no longer the one it was on. The order is read
   * back by position — the pixel, which is the only identity the wire carries.
   * `edsState()` is read after the store call because `set` is synchronous, so
   * this is the order the run would now walk.
   */
  const announceOrder = (what: string) => {
    const now = selectedBlobs(edsState());
    const shown = now.slice(0, 6);
    const head = shown
      .map((p, i) => `P${i + 1} at ${Math.round(p.x)}, ${Math.round(p.y)}`)
      .join('; ');
    const rest = now.length > shown.length ? `; and ${now.length - shown.length} more` : '';
    setAnnouncement(`${what}. Visit order now ${head}${rest}.`);
  };

  const {
    survey,
    liveFrame,
    capturing,
    captureError,
    acquireGate,
    captureSurvey,
    surveyMoved,
    stageMoved,
    shiftM,
    supersededReason,
  } = useSurveyCapture({ onAdopt: clearBlobs });

  const points = selectedBlobs(eds);
  const n = points.length;
  const manual = points.filter((p) => p.manual).length;
  const tooMany = n > MAX_STUDY_POINTS;

  const scopeGate = studyGateReason(app);
  const estimate = estimatePoint({ points: n, dwellS: eds.pointDwellS });

  const orderable = points.map((p) => ({ id: p.id, x: p.x, y: p.y }));
  const pathNow = pathLengthPx(orderable);
  const shortestOrder = nearestNeighbourOrder(orderable);
  const byId = new Map(orderable.map((p) => [p.id, p]));
  const pathShortest = pathLengthPx(
    shortestOrder.map((id) => byId.get(id)).filter((p) => p !== undefined),
  );
  const currentOrder = orderable.map((p) => p.id);
  // Equal *route*, not equal length: two different routes can measure the same,
  // and the greedy one can measure worse. Only an identical permutation is
  // grounds for saying the list is already in this order.
  const sameOrder =
    shortestOrder.length === currentOrder.length &&
    shortestOrder.every((id, i) => id === currentOrder[i]);
  const noGain = pathShortest >= pathNow - 1e-6;

  const surveyGate = () => (survey === null ? 'acquire a survey image before picking points' : null);
  const pointsGate = () =>
    n === 0
      ? 'place at least one point on the survey'
      : tooMany
        ? `at most ${MAX_STUDY_POINTS} points in one study`
        : null;
  /**
   * The survey is only usable while it is still the frame the companion holds.
   *
   * `point_study` takes pixel positions and applies them to whatever frame is
   * current when it starts — it is never told which image they were picked in.
   */
  const currentGate = () => supersededReason;

  const detectGate = blobsGateReason(app) ?? currentGate();

  const steps = useMemo<WizardStep[]>(() => {
    const surveyStep: WizardStep = {
      id: 'survey',
      title: 'Survey',
      gate: surveyGate,
      render: () => (
        <SettingsGroup title="Survey">
          <SettingsNote>
            {survey === null
              ? 'Start scanning in the Instrument rail, frame the area you care about, then acquire it. Every point you pick is a location inside this image, and the study parks the beam on each one in turn without moving the stage.'
              : '✓ Survey acquired. Re-acquire if you have moved the stage since.'}
          </SettingsNote>
          <SettingsRow>
            <button
              type="button"
              className="btn btn--primary btn--md btn--block"
              disabled={acquireGate !== null || capturing}
              title={acquireGate ?? 'Acquire a frame and keep it as the survey image'}
              onClick={captureSurvey}
            >
              {capturing
                ? 'Acquiring…'
                : survey === null
                  ? 'Acquire as survey image'
                  : 'Re-acquire survey'}
            </button>
          </SettingsRow>
          <SettingsNote>
            The frame is acquired at the dwell and scan size set in the Instrument rail, not here —
            this step keeps the frame it produced, it does not choose one. That frame is also the
            study&rsquo;s only image: it is handed to the experiment and archived as part of the run.
          </SettingsNote>
          {captureError !== null && (
            <SettingsNote tone="warn">
              {`The acquire did not produce a survey: ${captureError}`}
            </SettingsNote>
          )}
          {survey !== null && (
            <SettingsNote>
              {`Survey frame #${survey.meta.frameId} · ${survey.meta.shape[1]} × ${survey.meta.shape[0]}` +
                (survey.meta.magKx === null ? '' : ` · ${survey.meta.magKx} k×`) +
                (survey.meta.dwellUs === null ? '' : ` · ${survey.meta.dwellUs} µs`)}
            </SettingsNote>
          )}
          {survey !== null && (surveyMoved || stageMoved) && (
            <SettingsNote tone={stageMoved ? 'warn' : 'default'}>
              {stageMoved && shiftM !== null
                ? `The stage has moved ${formatShiftUm(shiftM)} since the survey was captured, so the points you pick will not sit where you picked them. Re-acquire.`
                : 'The companion has taken newer frames since this one. The study aims at the frame that is current when it starts, so re-acquire if you have moved the stage since.'}
            </SettingsNote>
          )}
          {acquireGate !== null && <SettingsNote tone="warn">{acquireGate}</SettingsNote>}
        </SettingsGroup>
      ),
    };

    const pickStep: WizardStep = {
      id: 'points',
      title: 'Pick points',
      gate: pointsGate,
      render: () => (
        <>
          <SettingsGroup title="Visit order">
            <SettingsNote>
              Click the survey to drop a point, click a point to remove it. {ORDER_MATTERS}
            </SettingsNote>
            <SettingsRow label="Placed">
              <span className="mono wf-value">
                {`${n} point${n === 1 ? '' : 's'}${manual > 0 ? ` · ${manual} by hand` : ''}`}
              </span>
            </SettingsRow>
            {n > 0 && (
              <ol className="wf-list">
                {points.map((p, i) => (
                  <li className="wf-list__row" key={p.id}>
                    <span className="wf-list__name">P{i + 1}</span>
                    <span className="mono wf-list__at">
                      {Math.round(p.x)}, {Math.round(p.y)}
                    </span>
                    <span className="wf-list__rest">
                      {i === 0 ? 'first' : `after P${i}`}
                    </span>
                    <span className="wf-list__moves">
                      <button
                        type="button"
                        className="btn btn--quiet btn--xs"
                        disabled={i === 0}
                        title={`Move P${i + 1} earlier in the visit order`}
                        aria-label={`Move point ${i + 1} of ${n} at ${Math.round(p.x)}, ${Math.round(p.y)} earlier in the visit order`}
                        onClick={() => {
                          moveSelectedBlob(p.id, -1);
                          announceOrder(
                            `Point at ${Math.round(p.x)}, ${Math.round(p.y)} moved to position ${i} of ${n}`,
                          );
                        }}
                      >
                        ↑
                      </button>
                      <button
                        type="button"
                        className="btn btn--quiet btn--xs"
                        disabled={i === n - 1}
                        title={`Move P${i + 1} later in the visit order`}
                        aria-label={`Move point ${i + 1} of ${n} at ${Math.round(p.x)}, ${Math.round(p.y)} later in the visit order`}
                        onClick={() => {
                          moveSelectedBlob(p.id, 1);
                          announceOrder(
                            `Point at ${Math.round(p.x)}, ${Math.round(p.y)} moved to position ${i + 2} of ${n}`,
                          );
                        }}
                      >
                        ↓
                      </button>
                      <button
                        type="button"
                        className="btn btn--quiet btn--xs"
                        title={`Drop P${i + 1} from the list`}
                        aria-label={`Drop point ${i + 1} of ${n} at ${Math.round(p.x)}, ${Math.round(p.y)}`}
                        onClick={() => {
                          removeBlob(p.id);
                          announceOrder(
                            `Point at ${Math.round(p.x)}, ${Math.round(p.y)} dropped`,
                          );
                        }}
                      >
                        Drop
                      </button>
                    </span>
                  </li>
                ))}
              </ol>
            )}
            {tooMany && (
              <SettingsNote tone="warn">
                {`${n} points is past the ${MAX_STUDY_POINTS} the companion accepts in one study — drop some.`}
              </SettingsNote>
            )}
            <SettingsRow>
              <button
                type="button"
                className="btn btn--md btn--block"
                disabled={n < 3 || sameOrder}
                title={
                  n < 3
                    ? 'a shorter path needs at least three points'
                    : sameOrder
                      ? 'the list is already in this order'
                      : noGain
                        ? 'Reorder by nearest neighbour, keeping the first point first — on this list it does not come out shorter than the order you have'
                        : 'Reorder by nearest neighbour, keeping the first point first'
                }
                onClick={() => {
                  reorderSelectedBlobs(shortestOrder);
                  announceOrder('Reordered by nearest neighbour');
                }}
              >
                Reorder for a shorter path
              </button>
            </SettingsRow>
            <SettingsNote>
              {n < 2
                ? 'What this optimises: the total pixel distance the beam travels through the list, by nearest neighbour from whichever point is first. It is a greedy heuristic, not the shortest possible route, and it shortens the path in survey pixels — the stage does not move during the run, so this is the beam’s path across one field, not a stage tour.'
                : `What this optimises: the total pixel distance the beam travels through the list, by nearest neighbour from whichever point is first. This list walks ${Math.round(pathNow)} px; nearest neighbour walks ${Math.round(pathShortest)} px${sameOrder ? ', because it is the order you already have' : noGain ? ' — no shorter than what you have, so applying it buys nothing here' : ''}. It is a greedy heuristic, not the shortest possible route, and it shortens the path in survey pixels — the stage does not move during the run, so this is the beam’s path across one field, not a stage tour.`}
            </SettingsNote>
            <SettingsRow>
              <button
                type="button"
                className="btn btn--md"
                disabled={eds.blobs.length === 0}
                title="Discard every placed and detected point"
                onClick={() => {
                  clearBlobs();
                  setAnnouncement('All points cleared. The visit order is empty.');
                }}
              >
                Clear all points
              </button>
            </SettingsRow>
            <p className="visually-hidden" role="status" aria-live="polite">
              {announcement}
            </p>
          </SettingsGroup>
          <SettingsGroup title="Detection">
            <div className="wf-fields">
              <NumberField
                id="point-wiz-min-sigma"
                label="Min σ"
                unit="px"
                value={eds.minSigma}
                min={MIN_SIGMA_MIN}
                max={MIN_SIGMA_MAX}
                commit={setMinSigma}
                read={() => edsState().minSigma}
              />
              <NumberField
                id="point-wiz-max-sigma"
                label="Max σ"
                unit="px"
                value={eds.maxSigma}
                min={MAX_SIGMA_MIN}
                max={MAX_SIGMA_MAX}
                commit={setMaxSigma}
                read={() => edsState().maxSigma}
              />
            </div>
            <NumberField
              id="point-wiz-threshold"
              label="Threshold"
              unit=""
              value={eds.threshold}
              min={THRESHOLD_MIN}
              max={THRESHOLD_MAX}
              commit={setThreshold}
              read={() => edsState().threshold}
            />
            <SettingsRow>
              <button
                type="button"
                className="btn btn--md btn--block"
                disabled={detectGate !== null || eds.detectPending}
                title={detectGate ?? DETECT_REUSES}
                onClick={() => requestDetectBlobs({ reuseFrame: true })}
              >
                {eds.detectPending
                  ? 'Detecting…'
                  : eds.blobs.length > 0
                    ? 'Re-detect particles'
                    : 'Detect particles'}
              </button>
            </SettingsRow>
            <SettingsNote>{DETECT_REUSES}</SettingsNote>
            {eds.blobs.length > 0 && (
              <SettingsNote tone="warn">
                {`A detection replaces the whole list — the ${eds.blobs.length} point${eds.blobs.length === 1 ? '' : 's'} on the survey now${manual > 0 ? `, including the ${manual} you placed by hand,` : ''} would go with it, and so would the order you put them in. The detector returns them in its own order; reorder afterwards.`}
              </SettingsNote>
            )}
            {detectGate !== null && <SettingsNote tone="warn">{detectGate}</SettingsNote>}
          </SettingsGroup>
        </>
      ),
    };

    const spectrumStep: WizardStep = {
      id: 'spectrum',
      title: 'Spectrum settings',
      render: () => (
        <>
          <SettingsGroup title="Per point">
            <NumberField
              id="point-wiz-dwell"
              label="Collection budget"
              unit="s"
              value={eds.pointDwellS}
              min={POINT_DWELL_MIN_S}
              max={POINT_DWELL_MAX_S}
              commit={setPointDwellS}
              read={() => edsState().pointDwellS}
            />
            <SettingsNote tone="warn">{LIVE_TIME_BUDGET}</SettingsNote>
            <SettingsNote>
              {`Sent as eds_dwell_s = ${eds.pointDwellS}. It is the one acquisition parameter this wire carries; the companion also uses it to price the run and to set how long it will wait before calling the study lost.`}
            </SettingsNote>
          </SettingsGroup>
          <SettingsGroup title="Collection mode">
            <RadioCardGroup<CollectionMode>
              name="point-collection-mode"
              legend="Collection mode"
              value="sweep"
              onChange={() => undefined}
              options={[
                {
                  value: 'sweep',
                  label: 'Sweep',
                  badge: 'what happens',
                  disabled: true,
                  description:
                    'The spectrometer sweeps until the live time above is spent. Fixed: not a choice this wire offers.',
                },
                {
                  value: 'endless',
                  label: 'Endless',
                  badge: 'not on the wire',
                  disabled: true,
                  description: ENDLESS_ABSENT,
                },
              ]}
            />
            <SettingsNote tone="warn">{ENDLESS_ABSENT}</SettingsNote>
            <AbsentRow label="Repeat sweeps" value="1" why={ENDLESS_ABSENT} />
          </SettingsGroup>
          <SettingsGroup title="HAADF alongside">
            <ToggleRow
              label="Take a HAADF image at each point"
              checked={haadf}
              onChange={setHaadf}
              disabled
            />
            <AbsentRow label="HAADF dwell" value="none" why={HAADF_ABSENT} />
            <SettingsNote tone="warn">{HAADF_ABSENT}</SettingsNote>
          </SettingsGroup>
          <SettingsGroup title="Detector settings">
            <AbsentRow label="Dispersion index" value="13" why={DISPERSION_ABSENT} />
            <AbsentRow label="Spot size" value="3" why={DISPERSION_ABSENT} />
            <SettingsNote tone="warn">{DISPERSION_ABSENT}</SettingsNote>
          </SettingsGroup>
          <SettingsGroup title="Electron diffraction">
            <AbsentRow label="Diffraction pass" value="off" why={ED_OFF} />
            <SettingsNote tone="warn">{ED_OFF}</SettingsNote>
          </SettingsGroup>
          <SettingsGroup title="Where the beam is told to go">
            <AbsentRow label="Representation" value="beam_position_m" why={POSITION_REPR} />
            <SettingsNote tone="warn">{POSITION_REPR}</SettingsNote>
          </SettingsGroup>
          <SettingsGroup title="Expected elements">
            <PeriodicTable
              selected={elements}
              onToggle={(symbol) =>
                setElements(
                  elements.includes(symbol)
                    ? elements.filter((e) => e !== symbol)
                    : [...elements, symbol],
                )
              }
              whyId="point-ptable-undetectable"
            />
            <SettingsRow label="Included">
              <span className="mono wf-value">
                {elements.length === 0 ? 'none' : elements.join(' ')}
              </span>
            </SettingsRow>
            <SettingsNote tone="warn">{ELEMENTS_CLIENT_ONLY}</SettingsNote>
          </SettingsGroup>
        </>
      ),
    };

    const reviewStep: WizardStep = {
      id: 'review',
      title: 'Review & run',
      gate: () => scopeGate ?? surveyGate() ?? pointsGate() ?? currentGate(),
      nextLabel: `Run workflow · ${n} point${n === 1 ? '' : 's'}`,
      footerNote: 'the workflow takes the pen when you run it and releases it when it ends',
      render: () => (
        <>
          <SettingsGroup title="What will happen">
            <SettingsNote>
              {`1 · The study aims at the frame the companion holds when it starts. ${n} point${n === 1 ? '' : 's'} ${n === 1 ? 'is' : 'are'} sent as pixel positions in it, as two arrays walked from the top — so the beam visits them in exactly the order listed below.`}
            </SettingsNote>
            <SettingsNote>
              {`2 · Unattended, one point at a time: the beam is parked and a spectrum is collected for about ${eds.pointDwellS} s — the budget above, spent in whole sweeps, so the real figure lands near it rather than on it. The stage never moves, the magnification never changes, and nothing stops for you.`}
            </SettingsNote>
            <SettingsNote>
              {`3 · ${eds.pointDwellS} s × ${n} ≈ ${formatSeconds(estimate.collectSeconds)} of planned collection. The detector session the spectrometer opens and closes around each point is not priced — nothing here has measured it — so the run goes long. On a column whose EDS runs on its own scan controller it goes long by a lot: that controller will not collect without first rastering a survey, so every point pays for one, and ${n} point${n === 1 ? '' : 's'} means ${n} survey${n === 1 ? '' : 's'} rather than the one taken in step 1. The overhead per point is a whole frame, not a settling time.`}
            </SettingsNote>
            <SettingsNote>
              {`4 · One run is written: the survey, one spectrum per point collected, and the point list${elements.length > 0 ? `. The ${elements.length} element${elements.length === 1 ? '' : 's'} you picked are not among them — they stay in this browser` : ''}.`}
            </SettingsNote>
            <SettingsNote>
              {`Sent as x_px / y_px (${n} pixel position${n === 1 ? '' : 's'}) and eds_dwell_s ${eds.pointDwellS}${eds.note.trim() ? ', with your note' : ''}. Nothing else on this wire — no sweeps, no HAADF, no elements, no dispersion, no diffraction.`}
            </SettingsNote>
            <SettingsNote tone="warn">{POSITION_REPR}</SettingsNote>
            <SettingsNote>{ABORT_BETWEEN_POINTS}</SettingsNote>
            {scopeGate !== null && <SettingsNote tone="warn">{scopeGate}</SettingsNote>}
            {currentGate() !== null && (
              <SettingsNote tone="warn">
                {`${currentGate()}. The points below are positions in an image the study would not be looking at.`}
              </SettingsNote>
            )}
          </SettingsGroup>
          <SettingsGroup title="Visit order">
            <ol className="wf-list">
              {points.map((p, i) => (
                <li className="wf-list__row" key={p.id}>
                  <span className="wf-list__name">P{i + 1}</span>
                  <span className="mono wf-list__at">
                    {Math.round(p.x)}, {Math.round(p.y)}
                  </span>
                  <span className="wf-list__rest">{`≈ ${eds.pointDwellS} s`}</span>
                </li>
              ))}
            </ol>
          </SettingsGroup>
        </>
      ),
    };

    return [surveyStep, pickStep, spectrumStep, reviewStep];
  }, [
    eds,
    app,
    survey,
    surveyMoved,
    stageMoved,
    shiftM,
    capturing,
    captureError,
    captureSurvey,
    liveFrame,
    supersededReason,
    elements,
    haadf,
    points,
    n,
    manual,
    tooMany,
    announcement,
    estimate,
    acquireGate,
    detectGate,
    scopeGate,
    pathNow,
    pathShortest,
    sameOrder,
    noGain,
    shortestOrder,
  ]);

  const nav = useWizard(steps);
  const picking = nav.step?.id === 'points';

  const estimateCard = (
    <EstimateCard
      rows={[
        { label: `${n} point${n === 1 ? '' : 's'}`, value: `≈ ${eds.pointDwellS} s each` },
        { label: 'Collection mode', value: 'Sweep · fixed' },
        { label: 'Stops for you', value: 'none' },
      ]}
      attended={{ label: 'Your time', value: 'none — nothing stops for you' }}
      unattended={{
        label: 'Unattended · planned collection',
        value: `≈ ${formatSeconds(estimate.collectSeconds)}`,
      }}
      total={{ label: 'Total', value: `≈ ${formatSeconds(estimate.collectSeconds)}` }}
      note="A planned figure, not a measured one: it counts the collection budget only, which is what the companion itself prices and leashes the run on, and the budget buys whole sweeps so each point lands near it rather than on it. The detector session around each point is real time nobody has measured, so the run will go long."
    />
  );

  const evidenceFrame = survey ?? (nav.step?.id === 'survey' ? liveFrame : null);

  return (
    <div className="point-wiz" data-current-step={nav.step?.id ?? ''}>
      <WizardShell
        nav={nav}
        workflowName="Point EDS spectra"
        note={eds.note}
        noteMaxLength={NOTE_MAX}
        onNoteChange={setNote}
        onExit={onExit}
        onRun={() => {
          // The footer already refuses a blocked step; this is the same check
          // at the point of dispatch, where a stale closure cannot get past it.
          if (scopeGate ?? surveyGate() ?? pointsGate() ?? currentGate()) return;
          startPointStudy();
          onExit();
        }}
        estimate={estimateCard}
        evidence={
          <SurveyPicker
            frame={evidenceFrame}
            labelPrefix="P"
            showPath={survey !== null}
            points={
              survey === null
                ? []
                : points.map((p) => ({ id: p.id, x: p.x, y: p.y, manual: p.manual }))
            }
            picking={picking && survey !== null}
            onAdd={picking ? (x, y) => addManualPoint(x, y) : undefined}
            onRemove={picking ? removeBlob : undefined}
            caption={
              survey === null
                ? liveFrame === null
                  ? 'no frame'
                  : `live · frame #${liveFrame.meta.frameId}`
                : `survey · frame #${survey.meta.frameId} · ${n} point${n === 1 ? '' : 's'}`
            }
            hint={
              survey === null
                ? 'Start scanning in the Instrument rail, frame the area, then acquire it as the survey.'
                : picking
                  ? 'Click the image to add a point, click a marker to drop it. The dashed line is the order the beam walks them.'
                  : 'The dashed line is the order the beam walks these points, from P1.'
            }
            empty="No frame has arrived yet. Start scanning in the Instrument rail, then acquire the survey."
          />
        }
      />
    </div>
  );
}
