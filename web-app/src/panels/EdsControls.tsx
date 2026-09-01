import { useEffect, useRef, useState } from 'react';
import {
  MAP_AIMING_NOTE,
  MAP_DWELL_MAX_S,
  MAP_DWELL_MIN_S,
  MAX_SIGMA_MAX,
  MAX_SIGMA_MIN,
  MAX_STUDY_POINTS,
  abortRoiStudy,
  MIN_SIGMA_MAX,
  MIN_SIGMA_MIN,
  POINT_DWELL_MAX_S,
  POINT_DWELL_MIN_S,
  SCAN_MAX,
  SCAN_MIN,
  THRESHOLD_MAX,
  THRESHOLD_MIN,
  clearBlobs,
  clearRoi,
  confirmRoiStudy,
  edsState,
  formatMag,
  formatSeconds,
  mapSeconds,
  requestDetectBlobs,
  roiAbortable,
  roiAbortQueues,
  roiAwaiting,
  roiBusy,
  roiConfirmedCount,
  roiLabel,
  roiPass,
  roiRemainingSeconds,
  roiSize,
  roiStalledAcquire,
  selectAllBlobs,
  selectedBlobs,
  setAddPoints,
  setMapDwellS,
  setMaxSigma,
  setMinSigma,
  setNote,
  setPointDwellS,
  setRoiDwellS,
  setRoiScanH,
  setRoiScanW,
  setRunImmediately,
  setScanH,
  setScanW,
  setThreshold,
  skipRoiStudy,
  startMap,
  startPointStudy,
  startRoiStudy,
  studyBusy,
  studySeconds,
  useEds,
} from '../eds';
import './eds.css';

interface NumberFieldProps {
  id: string;
  label: string;
  unit: string;
  value: number;
  min: number;
  max: number;
  disabled?: boolean;
  commit: (value: number) => void;
  read: () => number;
}

export function NumberField({
  id,
  label,
  unit,
  value,
  min,
  max,
  disabled,
  commit,
  read,
}: NumberFieldProps) {
  const [draft, setDraft] = useState(() => String(value));
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (document.activeElement !== inputRef.current) setDraft(String(value));
  }, [value]);

  const revert = () => setDraft(String(value));

  const apply = () => {
    const text = draft.trim();
    const parsed = Number(text);
    if (text === '' || !Number.isFinite(parsed)) {
      revert();
      return;
    }
    commit(parsed);
    setDraft(String(read()));
  };

  return (
    <div className="eds-field">
      <label className="eds-field-label" htmlFor={id}>
        {label}
      </label>
      <span className="eds-field-box">
        <input
          id={id}
          ref={inputRef}
          className="eds-field-input"
          type="text"
          inputMode="decimal"
          autoComplete="off"
          spellCheck={false}
          disabled={disabled}
          value={draft}
          aria-label={`${label}, ${min} to ${max} ${unit}`}
          title={`${min}–${max} ${unit}. Enter commits, Esc reverts.`}
          onChange={(ev) => setDraft(ev.target.value)}
          onFocus={(ev) => ev.target.select()}
          onBlur={apply}
          onKeyDown={(ev) => {
            if (ev.key === 'Enter') {
              ev.preventDefault();
              apply();
              inputRef.current?.blur();
              return;
            }
            if (ev.key === 'Escape') {
              ev.preventDefault();
              ev.stopPropagation();
              revert();
              inputRef.current?.blur();
            }
          }}
        />
        <span className="eds-field-unit">{unit}</span>
      </span>
    </div>
  );
}

export function NoteField({ id }: { id: string }) {
  const eds = useEds();
  return (
    <div className="eds-field">
      <label className="eds-field-label" htmlFor={id}>
        Note
      </label>
      <input
        id={id}
        className="eds-note"
        type="text"
        autoComplete="off"
        spellCheck={false}
        placeholder="run note — saved with the run"
        value={eds.note}
        onChange={(ev) => setNote(ev.target.value)}
        onKeyDown={(ev) => {
          if (ev.key === 'Escape') {
            ev.preventDefault();
            ev.stopPropagation();
            (ev.target as HTMLInputElement).blur();
          }
        }}
      />
    </div>
  );
}

export function PointControls({ gate }: { gate: string | null }) {
  const eds = useEds();
  return (
    <div className="eds-controls">
      <NumberField
        id="eds-point-dwell"
        label="Dwell"
        unit="s"
        value={eds.pointDwellS}
        min={POINT_DWELL_MIN_S}
        max={POINT_DWELL_MAX_S}
        commit={setPointDwellS}
        read={() => edsState().pointDwellS}
      />
      <NoteField id="eds-point-note" />
      <p className="panel-caption">
        {eds.pending
          ? `Acquiring at (${eds.pending.x}, ${eds.pending.y}) — ${formatSeconds(eds.pointDwellS)} of beam on one spot.`
          : `Click a feature on the image. Costs dose — ${formatSeconds(eds.pointDwellS)} of beam on one spot.`}
      </p>
      {gate !== null && (
        <p className="drive-status" role="status">
          {gate}
        </p>
      )}
    </div>
  );
}

export function PointsControls({
  detectGate,
  studyGate,
}: {
  detectGate: string | null;
  studyGate: string | null;
}) {
  const eds = useEds();
  const selected = selectedBlobs(eds).length;
  const busy = studyBusy(eds);
  const estimate = studySeconds(selected, eds.pointDwellS);
  const tooMany = selected > MAX_STUDY_POINTS;

  return (
    <div className="eds-controls">
      <div className="eds-field-row">
        <NumberField
          id="eds-blob-min-sigma"
          label="Min σ"
          unit="px"
          value={eds.minSigma}
          min={MIN_SIGMA_MIN}
          max={MIN_SIGMA_MAX}
          disabled={busy}
          commit={setMinSigma}
          read={() => edsState().minSigma}
        />
        <NumberField
          id="eds-blob-max-sigma"
          label="Max σ"
          unit="px"
          value={eds.maxSigma}
          min={MAX_SIGMA_MIN}
          max={MAX_SIGMA_MAX}
          disabled={busy}
          commit={setMaxSigma}
          read={() => edsState().maxSigma}
        />
      </div>
      <NumberField
        id="eds-blob-threshold"
        label="Threshold"
        unit=""
        value={eds.threshold}
        min={THRESHOLD_MIN}
        max={THRESHOLD_MAX}
        disabled={busy}
        commit={setThreshold}
        read={() => edsState().threshold}
      />
      <NumberField
        id="eds-study-dwell"
        label="Dwell"
        unit="s"
        value={eds.pointDwellS}
        min={POINT_DWELL_MIN_S}
        max={POINT_DWELL_MAX_S}
        disabled={busy}
        commit={setPointDwellS}
        read={() => edsState().pointDwellS}
      />
      <NoteField id="eds-study-note" />

      <div className="eds-roi-actions">
        <button
          type="button"
          className="btn"
          disabled={detectGate !== null || eds.detectPending || busy}
          title={detectGate ?? 'Acquire a frame and find particles in it'}
          onClick={() => requestDetectBlobs()}
        >
          {eds.detectPending ? 'Detecting…' : 'Detect particles'}
        </button>
        <button
          type="button"
          className="eds-mode"
          aria-pressed={eds.runImmediately}
          disabled={busy}
          title={
            eds.runImmediately
              ? 'Detection fires the study straight away — no confirm step'
              : 'Skip the confirm pause: fire the study straight from the detection result'
          }
          onClick={() => setRunImmediately(!eds.runImmediately)}
        >
          Run immediately
        </button>
      </div>

      <div className="eds-roi">
        <div className="eds-roi-line">
          <span className="eds-roi-label">Points</span>
          <span className="eds-roi-value">
            {selected} selected of {eds.blobs.length}
          </span>
        </div>
        <div className="eds-roi-line">
          <span className="eds-roi-label">Time</span>
          <span className="eds-roi-value">
            {selected > 0 ? formatSeconds(estimate) : '—'}
          </span>
        </div>
        {eds.studyRun && (
          <div className="eds-roi-line">
            <span className="eds-roi-label">Visited</span>
            <span className="eds-roi-value">
              {eds.studyRun.i}/{eds.studyRun.n}
              {eds.studyRun.etaS !== null ? ` · ${formatSeconds(eds.studyRun.etaS)} left` : ''}
            </span>
          </div>
        )}
        {eds.study && (
          <div className="eds-roi-line">
            <span className="eds-roi-label">Run</span>
            <span className="eds-roi-value">{eds.study.runId ?? 'run id unknown'}</span>
          </div>
        )}

        <div className="eds-roi-actions">
          <button
            type="button"
            className="btn btn--primary"
            disabled={studyGate !== null || busy || selected === 0 || tooMany}
            title={
              studyGate ??
              (selected === 0
                ? 'Select at least one candidate first'
                : tooMany
                  ? `At most ${MAX_STUDY_POINTS} points in one study`
                  : 'Visit every selected point and archive them as one run')
            }
            onClick={startPointStudy}
          >
            {busy ? 'Running study…' : `Run point study, ${selected} points`}
          </button>
          <button
            type="button"
            className="eds-mode"
            aria-pressed={eds.addPoints}
            disabled={busy}
            title="Click empty image to add a point of your own"
            onClick={() => setAddPoints(!eds.addPoints)}
          >
            Add point
          </button>
          <button
            type="button"
            className="btn"
            disabled={busy || eds.blobs.length === 0}
            title="Select every candidate"
            onClick={() => selectAllBlobs(true)}
          >
            All
          </button>
          <button
            type="button"
            className="btn"
            disabled={busy || eds.blobs.length === 0}
            title="Discard the candidate list"
            onClick={clearBlobs}
          >
            Clear
          </button>
        </div>

        <p className="panel-caption">
          {eds.blobs.length === 0
            ? 'Detect first — candidates appear on the image, selected by default.'
            : `Costs dose — ${selected} spectra at ${eds.pointDwellS} s each. Click a circle to deselect it.`}
        </p>
      </div>

      {detectGate !== null && (
        <p className="drive-status" role="status">
          {detectGate}
        </p>
      )}
      {studyGate !== null && studyGate !== detectGate && (
        <p className="drive-status" role="status">
          {studyGate}
        </p>
      )}
    </div>
  );
}

export function MapControls({ gate }: { gate: string | null }) {
  const eds = useEds();
  const roi = eds.drawing ?? eds.roi;
  const size = roi ? roiSize(roi) : null;
  const estimate = mapSeconds(eds.scanW, eds.scanH, eds.mapDwellS);
  const running = eds.mapPending || eds.mapRun !== null;

  return (
    <div className="eds-controls">
      <div className="eds-field-row">
        <NumberField
          id="eds-scan-w"
          label="Scan W"
          unit="px"
          value={eds.scanW}
          min={SCAN_MIN}
          max={SCAN_MAX}
          commit={setScanW}
          read={() => edsState().scanW}
        />
        <NumberField
          id="eds-scan-h"
          label="Scan H"
          unit="px"
          value={eds.scanH}
          min={SCAN_MIN}
          max={SCAN_MAX}
          commit={setScanH}
          read={() => edsState().scanH}
        />
      </div>
      <NumberField
        id="eds-map-dwell"
        label="Dwell"
        unit="s"
        value={eds.mapDwellS}
        min={MAP_DWELL_MIN_S}
        max={MAP_DWELL_MAX_S}
        commit={setMapDwellS}
        read={() => edsState().mapDwellS}
      />
      <NoteField id="eds-map-note" />

      {roi && size ? (
        <div className="eds-roi">
          <div className="eds-roi-line">
            <span className="eds-roi-label">ROI</span>
            <span className="eds-roi-value">
              {size.w} × {size.h} px @ ({Math.round(roi.x0)}, {Math.round(roi.y0)})
            </span>
          </div>
          <div className="eds-roi-line">
            <span className="eds-roi-label">Grid</span>
            <span className="eds-roi-value">
              {eds.scanW} × {eds.scanH} · {eds.mapDwellS} s / px
            </span>
          </div>
          <div className="eds-roi-line">
            <span className="eds-roi-label">Time</span>
            <span className="eds-roi-value">{formatSeconds(estimate)}</span>
          </div>
          <div className="eds-roi-actions">
            <button
              type="button"
              className="btn btn--primary"
              disabled={gate !== null || running}
              title={gate ?? 'Start the map — the beam scans this region'}
              onClick={startMap}
            >
              {running ? 'Mapping…' : 'Start map'}
            </button>
            <button
              type="button"
              className="btn"
              disabled={running}
              title="Discard this region"
              onClick={clearRoi}
            >
              Clear
            </button>
          </div>
          <p className="panel-caption">
            Costs dose — {eds.scanW * eds.scanH} spectra at {eds.mapDwellS} s each.
          </p>
      {/* Same weight as a gate explanation on purpose: an operator who skips
          this line would run a map believing the rectangle bounded it. It no
          longer reads "not cropped yet" because on one of the two columns it
          now is aimed — but aimed is not cropped, and saying so plainly is
          worth more than either half of the truth on its own. */}
          <p className="drive-status">
            {MAP_AIMING_NOTE}
          </p>
        </div>
      ) : (
        <p className="panel-caption">Drag a rectangle on the image to set the region.</p>
      )}

      {gate !== null && (
        <p className="drive-status" role="status">
          {gate}
        </p>
      )}
    </div>
  );
}

const ROI_PHASE_WORD: Record<string, string> = {
  centering: 'CENTERING',
  awaiting: 'YOUR TURN',
  confirming: 'CONFIRMING',
  confirmed: 'CONFIRMED',
  restoring: 'RESTORING',
  mapping: 'MAPPING',
  mapped: 'MAPPED',
};

function RoiSetupStepper({
  stepGate,
  abortable,
}: {
  stepGate: string | null;
  abortable: boolean;
}) {
  const eds = useEds();
  const run = eds.roiRun;
  if (!run) return null;

  const awaiting = roiAwaiting(eds);
  const estimate = mapSeconds(eds.roiScanW, eds.roiScanH, eds.roiDwellS);
  const acting = eds.roiActing;
  const busyReason = acting ? 'Waiting for the companion…' : null;
  const confirmed = roiConfirmedCount(eds);
  const justConfirmed = run.phase === 'confirmed' ? (eds.roiMarkers[run.i - 1] ?? null) : null;

  const phase =
    run.phase === 'centering'
      ? 'Centering the stage on this point at the reference magnification.'
      : run.phase === 'awaiting'
        ? 'Magnify on the scope and fine-position with the drive pad, then Confirm — this records the pose, it does not map.'
        : 'Pose recorded. Moving on to the next region.';

  return (
    <div className="eds-roi eds-step" data-pass="setup">
      <div className="eds-roi-line">
        <span className="eds-roi-label">Setup</span>
        <span className="eds-roi-value">
          ROI {run.i} of {run.n} — position &amp; magnify, then Confirm
        </span>
        <span className="eds-step-word" data-phase={run.phase}>
          {ROI_PHASE_WORD[run.phase]}
        </span>
      </div>
      <p className="panel-caption">{phase}</p>

      <div className="eds-roi-line">
        <span className="eds-roi-label">Done</span>
        <span className="eds-roi-value">
          {confirmed} of {run.n} confirmed
          {justConfirmed ? ` · ${roiLabel(run.i)} at ${formatMag(justConfirmed.mag)}` : ''}
        </span>
      </div>

      {awaiting && (
        <>
          <span className="panel-eyebrow">This ROI’s map settings</span>
          <div className="eds-field-row">
            <NumberField
              id="eds-roi-step-w"
              label="Scan W"
              unit="px"
              value={eds.roiScanW}
              min={SCAN_MIN}
              max={SCAN_MAX}
              disabled={acting}
              commit={setRoiScanW}
              read={() => edsState().roiScanW}
            />
            <NumberField
              id="eds-roi-step-h"
              label="Scan H"
              unit="px"
              value={eds.roiScanH}
              min={SCAN_MIN}
              max={SCAN_MAX}
              disabled={acting}
              commit={setRoiScanH}
              read={() => edsState().roiScanH}
            />
          </div>
          <NumberField
            id="eds-roi-step-dwell"
            label="Dwell"
            unit="s"
            value={eds.roiDwellS}
            min={MAP_DWELL_MIN_S}
            max={MAP_DWELL_MAX_S}
            disabled={acting}
            commit={setRoiDwellS}
            read={() => edsState().roiDwellS}
          />
          <div className="eds-roi-line">
            <span className="eds-roi-label">Time</span>
            <span className="eds-roi-value">
              {formatSeconds(estimate)} · {eds.roiScanW * eds.roiScanH} spectra, later
            </span>
          </div>
        </>
      )}

      <div className="eds-roi-actions">
        <button
          type="button"
          className="btn btn--primary"
          disabled={!awaiting || stepGate !== null || acting || eds.roiAborting}
          title={
            stepGate ??
            busyReason ??
            (awaiting
              ? 'Record this ROI’s pose and map settings — the map runs later, unattended'
              : 'Available once the study is waiting on you')
          }
          onClick={confirmRoiStudy}
        >
          Confirm
        </button>
        <button
          type="button"
          className="btn"
          disabled={!awaiting || stepGate !== null || acting || eds.roiAborting}
          title={
            stepGate ??
            busyReason ??
            (awaiting ? 'Skip this ROI — no map, no dose' : 'Available once the study is waiting on you')
          }
          onClick={skipRoiStudy}
        >
          Skip
        </button>
        <button
          type="button"
          className="wf-abort"
          disabled={!abortable || stepGate !== null || eds.roiAborting}
          title={stepGate ?? 'Stop the study — the stage stays where it is'}
          onClick={abortRoiStudy}
        >
          {eds.roiAborting ? 'Aborting…' : 'Abort'}
        </button>
      </div>
    </div>
  );
}

function RoiAcquireStepper({
  stepGate,
  abortable,
}: {
  stepGate: string | null;
  abortable: boolean;
}) {
  const eds = useEds();
  const run = eds.roiRun;
  if (!run) return null;

  const stalled = roiStalledAcquire(eds);
  const queued = roiAbortQueues(eds);
  const remaining = roiRemainingSeconds(eds);
  const acting = eds.roiActing;
  const step = run.phase === 'mapping' ? 'mapping' : run.phase === 'mapped' ? 'mapped' : 'restoring';

  const phase = stalled
    ? 'The automatic pass has stalled on this ROI. Skip its map to let the rest of the queue run, or abort the study.'
    : run.phase === 'restoring'
      ? 'Magnifying out, driving to the recorded position, magnifying back in — no input needed.'
      : run.phase === 'mapping'
        ? 'Mapping this ROI — progress is in the Map panel. Leave the scope alone.'
        : 'Map finished — moving to the next confirmed ROI.';

  return (
    <div className="eds-roi eds-step" data-pass="acquire" data-stalled={stalled ? 'true' : 'false'}>
      <div className="eds-roi-line">
        <span className="eds-roi-label">Auto</span>
        <span className="eds-roi-value">
          auto-acquiring — ROI {run.i} of {run.n} · {step}
          {run.runId ? ` · run ${run.runId}` : ''}
        </span>
        <span className="eds-step-word" data-phase={run.phase}>
          {stalled ? 'STALLED' : ROI_PHASE_WORD[run.phase]}
        </span>
      </div>
      <div className="eds-auto-bar" data-stalled={stalled ? 'true' : 'false'} aria-hidden="true">
        <span />
      </div>
      <div className="eds-roi-line">
        <span className="eds-roi-label">Left</span>
        <span className="eds-roi-value">
          {remaining > 0 ? `${formatSeconds(remaining)} of maps remaining` : 'last map running'}
        </span>
      </div>
      <p className="panel-caption">{phase}</p>

      <div className="eds-roi-actions">
        {stalled && (
          <button
            type="button"
            className="btn"
            disabled={stepGate !== null || acting || eds.roiAborting}
            title={stepGate ?? 'Skip this ROI’s map — the automatic pass carries on with the rest'}
            onClick={skipRoiStudy}
          >
            Skip this map
          </button>
        )}
        <button
          type="button"
          className="wf-abort"
          disabled={!abortable || stepGate !== null || eds.roiAborting}
          title={
            stepGate ??
            (queued
              ? 'Stop the study once this map finishes — the map itself cannot be cut short'
              : 'Stop the study — the stage stays where it is')
          }
          onClick={abortRoiStudy}
        >
          {eds.roiAborting
            ? queued
              ? 'Aborting after map…'
              : 'Aborting…'
            : queued
              ? 'Abort after map'
              : 'Abort'}
        </button>
      </div>
    </div>
  );
}

function RoiStepper({ stepGate }: { stepGate: string | null }) {
  const eds = useEds();
  const run = eds.roiRun;
  if (!run) return null;

  const abortable = roiAbortable(eds);
  const acquire = roiPass(eds) === 'acquire';

  return (
    <>
      {acquire ? (
        <RoiAcquireStepper stepGate={stepGate} abortable={abortable} />
      ) : (
        <RoiSetupStepper stepGate={stepGate} abortable={abortable} />
      )}
      {eds.roiError !== null && (
        <p className="drive-status" role="status">
          {eds.roiError}
        </p>
      )}
      {stepGate !== null && (
        <p className="drive-status" role="status">
          {stepGate}
        </p>
      )}
    </>
  );
}

export function RoiStudyControls({
  gate,
  stepGate,
}: {
  gate: string | null;
  stepGate: string | null;
}) {
  const eds = useEds();
  const points = selectedBlobs(eds).length;
  const busy = roiBusy(eds);
  const perRoi = mapSeconds(eds.scanW, eds.scanH, eds.mapDwellS);
  const tooMany = points > MAX_STUDY_POINTS;
  const startReason =
    gate ??
    (points === 0
      ? 'Place at least one point on the image first'
      : tooMany
        ? `At most ${MAX_STUDY_POINTS} regions in one study`
        : null);

  return (
    <div className="eds-controls">
      {busy ? (
        <RoiStepper stepGate={stepGate} />
      ) : (
        <>
          <div className="eds-field-row">
            <NumberField
              id="eds-roi-scan-w"
              label="Scan W"
              unit="px"
              value={eds.scanW}
              min={SCAN_MIN}
              max={SCAN_MAX}
              commit={setScanW}
              read={() => edsState().scanW}
            />
            <NumberField
              id="eds-roi-scan-h"
              label="Scan H"
              unit="px"
              value={eds.scanH}
              min={SCAN_MIN}
              max={SCAN_MAX}
              commit={setScanH}
              read={() => edsState().scanH}
            />
          </div>
          <NumberField
            id="eds-roi-dwell"
            label="Dwell"
            unit="s"
            value={eds.mapDwellS}
            min={MAP_DWELL_MIN_S}
            max={MAP_DWELL_MAX_S}
            commit={setMapDwellS}
            read={() => edsState().mapDwellS}
          />
          <NoteField id="eds-roi-note" />

          <div className="eds-roi">
            <div className="eds-roi-line">
              <span className="eds-roi-label">Points</span>
              <span className="eds-roi-value">
                {points} region{points === 1 ? '' : 's'} of {eds.blobs.length} placed
              </span>
            </div>
            <div className="eds-roi-line">
              <span className="eds-roi-label">Grid</span>
              <span className="eds-roi-value">
                {eds.scanW} × {eds.scanH} · {eds.mapDwellS} s / px
              </span>
            </div>
            <div className="eds-roi-line">
              <span className="eds-roi-label">Time</span>
              <span className="eds-roi-value">
                {points > 0
                  ? `${formatSeconds(perRoi * points)} unattended · ${formatSeconds(perRoi)} per ROI`
                  : '—'}
              </span>
            </div>

            <div className="eds-roi-actions">
              <button
                type="button"
                className="btn btn--primary"
                disabled={startReason !== null}
                title={
                  startReason ??
                  'Setup pass first — centre, you magnify and Confirm each ROI; the maps then run unattended'
                }
                onClick={() => startRoiStudy()}
              >
                {`Start map study, ${points} ROI${points === 1 ? '' : 's'}`}
              </button>
              <button
                type="button"
                className="eds-mode"
                aria-pressed={eds.addPoints}
                title="Click the image to place a region of interest"
                onClick={() => setAddPoints(!eds.addPoints)}
              >
                Add point
              </button>
              <button
                type="button"
                className="btn"
                disabled={eds.blobs.length === 0}
                title="Discard the placed points"
                onClick={clearBlobs}
              >
                Clear
              </button>
            </div>

            <p className="panel-caption">
              {points === 0
                ? 'Turn on Add point, then click each region you want mapped. Click a marker to drop it.'
                : `Two passes. Setup: the stage centres on each of the ${points} regions in turn, you magnify and fine-position, then Confirm. Acquire: the scope replays every confirmed pose and maps it unattended — ${points} maps at ${eds.scanW * eds.scanH} spectra each.`}
            </p>
          </div>
        </>
      )}

      {eds.roiResult && !busy && (
        <div className="eds-roi" data-status={eds.roiResult.status}>
          <div className="eds-roi-line">
            <span className="eds-roi-label">Study</span>
            <span className="eds-roi-value">
              {eds.roiResult.status === 'aborted'
                ? `aborted at ROI ${eds.roiResult.i ?? '?'} of ${eds.roiResult.n}`
                : `${eds.roiResult.n - eds.roiResult.skipped} mapped · ${eds.roiResult.skipped} skipped`}
            </span>
          </div>
        </div>
      )}

      {gate !== null && !busy && (
        <p className="drive-status" role="status">
          {gate}
        </p>
      )}
    </div>
  );
}
