import { useEffect, useMemo, useRef, useState } from 'react';
import { openWorkflow } from '../../store';
import { AlertIcon, CheckIcon, PlayIcon } from '../../icons';
import { previewUrl } from './client';
import {
  clockLabel,
  experimentName,
  formatLength,
  formatMag,
  runWhen,
  shapeLabel,
  stampLabel,
} from './format';
import { manifestParameters } from './manifest';
import { setRoiPreset } from './preset';
import { rerunFor, type RoiRerun } from './rerun';
import type { EventRecord, RunDetail } from './types';

export interface ContactSheetProps {
  detail: RunDetail;
  onOpenMap: (eventIndex: number) => void;
  restoreFocusTo: number | null;
  onFocusRestored: () => void;
}

interface Tile {
  label: string;
  value: string;
}

function eventKinds(event: EventRecord): string[] {
  const out: string[] = [];
  if (event.image) out.push(`image ${shapeLabel(event.image.shape)}`);
  if (event.spectrum_image) out.push(`map ${shapeLabel(event.spectrum_image.shape)}`);
  if (event.spectrum) out.push(`spectrum ${shapeLabel(event.spectrum.shape)}`);
  if (event.diffraction) out.push(`diffraction ${shapeLabel(event.diffraction.shape)}`);
  if (out.length === 0 && event.point) out.push('point record only');
  return out;
}

function eventTitle(event: EventRecord): string {
  const point = event.point;
  if (point && 'roi_index' in point) {
    const index = Number(point.roi_index);
    return Number.isFinite(index) ? `R${index + 1}` : event.name;
  }
  if (point && 'n_rois' in point) return 'survey';
  if (point && 'point_index' in point) {
    const index = Number(point.point_index);
    return Number.isFinite(index) ? `P${index + 1}` : event.name;
  }
  return event.name.replace('event_', 'event ');
}

function eventStamp(event: EventRecord): string | null {
  const started = event.start_time;
  if (started === undefined) return null;
  if (typeof started === 'string') {
    const parsed = new Date(started);
    return Number.isNaN(parsed.getTime()) ? started : stampLabel(parsed);
  }
  return stampLabel(new Date(started * 1000));
}

export default function ContactSheet({
  detail,
  onOpenMap,
  restoreFocusTo,
  onFocusRestored,
}: ContactSheetProps) {
  const { run, contents, unreadable } = detail;
  const { date, fromRunId } = runWhen(run);
  const rerun = useMemo(() => rerunFor(detail), [detail]);
  const [previewFailed, setPreviewFailed] = useState(false);
  const cells = useRef(new Map<number, HTMLButtonElement>());

  useEffect(() => {
    if (restoreFocusTo === null) return;
    cells.current.get(restoreFocusTo)?.focus();
    onFocusRestored();
  }, [restoreFocusTo, onFocusRestored]);

  const tiles: Tile[] = [];
  if (contents !== null) {
    const t = contents.totals;
    tiles.push({ label: 'EDS MAPS', value: `${t.maps}` });
    tiles.push({ label: 'SPECTRA', value: `${t.spectra}` });
    tiles.push({ label: 'IMAGES', value: `${t.frames}` });
    tiles.push({ label: 'POINTS', value: `${t.points}` });
    tiles.push({
      label: 'ELEMENTS RECORDED',
      value: contents.elements.length === 0 ? 'none' : contents.elements.join(' '),
    });
    tiles.push({ label: 'STEPS', value: `${contents.steps}` });
  }

  const mapEvents = (contents?.events ?? []).filter((e) => e.spectrum_image !== undefined);

  return (
    <section className="rv-sheet" aria-label={`Run ${run.run_id}`}>
      <header className="rv-sheet__head">
        <div className="rv-sheet__title-row">
          <h1 className="rv-sheet__title">{experimentName(run.experiment)}</h1>
          <span className={`rv-badge rv-badge--${run.complete ? 'done' : 'aborted'}`}>
            {run.complete ? <CheckIcon size={11} /> : <AlertIcon size={11} />}
            {run.complete ? 'complete' : 'incomplete'}
          </span>
        </div>
        <div className="rv-sheet__facts">
          <span className="mono">{run.run_id}</span>
          <span>
            sample <span className="mono">{run.sample_id}</span>
          </span>
          <span>
            {`${clockLabel(date)}${fromRunId ? ' · time taken from the run id, the manifest carries none' : ''}`}
          </span>
          {run.instrument_model !== null && (
            <span>
              {run.vendor === null ? run.instrument_model : `${run.vendor} · ${run.instrument_model}`}
            </span>
          )}
        </div>
      </header>

      <div className="rv-sheet__scroll">
        {unreadable !== null && (
          <p className="rv-honest rv-honest--warn">
            {`This run's store could not be read: ${unreadable}. What follows is only what the manifest says — the counts, the contents and the maps all need the store.`}
          </p>
        )}
        {!run.complete && (
          <p className="rv-honest rv-honest--warn">
            {unreadable === null
              ? 'The run did not finish — it was stopped early or interrupted. Whatever was written is here; the manifest does not record why it ended.'
              : 'The run did not finish, and its store cannot be read. What was written may be more than is listed here — nothing below should be read as the full extent of the run.'}
          </p>
        )}
        {run.complete && contents !== null && !contents.complete && (
          <p className="rv-honest rv-honest--warn">
            The manifest calls this run complete but the store does not. Trust the store: the run
            ended before it closed itself cleanly.
          </p>
        )}

        <div className="rv-sheet__cols">
          <div className="rv-sheet__main">
            {tiles.length > 0 && (
              <div className="rv-tiles">
                {tiles.map((tile) => (
                  <div className="rv-tile" key={tile.label}>
                    <div className="rv-tile__label">{tile.label}</div>
                    <div className="rv-tile__value mono">{tile.value}</div>
                  </div>
                ))}
              </div>
            )}

            <div className="rv-section">
              <div className="rv-section__head">
                <span className="rv-section__label">CONTENTS</span>
                <span className="rv-section__note">
                  {mapEvents.length === 0
                    ? 'this run holds no spectrum image, so there is nothing to open as a map'
                    : 'open any map tile to browse its elements'}
                </span>
              </div>
              {contents === null ? (
                <p className="rv-empty">
                  The contents come from the run store, which this companion could not open.
                </p>
              ) : contents.events.length === 0 ? (
                <p className="rv-empty">The store holds no events at all.</p>
              ) : (
                <div className="rv-grid">
                  {contents.events.map((event) => {
                    const kinds = eventKinds(event);
                    const openable = event.spectrum_image !== undefined;
                    return (
                      <button
                        type="button"
                        key={event.name}
                        ref={(el) => {
                          if (el === null) cells.current.delete(event.index);
                          else cells.current.set(event.index, el);
                        }}
                        className="rv-cell"
                        data-openable={openable}
                        disabled={!openable}
                        title={
                          openable
                            ? 'Open this map'
                            : 'only a spectrum image can be opened as a map — this event holds none'
                        }
                        onClick={() => openable && onOpenMap(event.index)}
                      >
                        <span className="rv-cell__title">{eventTitle(event)}</span>
                        <span className="rv-cell__chips">
                          {kinds.map((kind) => (
                            <span className="rv-chip" key={kind}>
                              {kind}
                            </span>
                          ))}
                        </span>
                        {eventStamp(event) !== null && (
                          <span className="rv-cell__stamp mono">{eventStamp(event)}</span>
                        )}
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            <div className="rv-section">
              <div className="rv-section__head">
                <span className="rv-section__label">WHAT HAPPENED</span>
                <span className="rv-section__note">
                  reconstructed from the manifest and the store — no per-step log is written yet
                </span>
              </div>
              <div className="rv-log">
                <div className="rv-log__row">
                  <span className="rv-log__at mono">{stampLabel(date)}</span>
                  <span className="rv-log__what">
                    {`run opened · ${experimentName(run.experiment)} on sample ${run.sample_id}`}
                  </span>
                </div>
                {contents !== null && (
                  <div className="rv-log__row">
                    <span className="rv-log__at mono">—</span>
                    <span className="rv-log__what">
                      {`${contents.events.length} event${contents.events.length === 1 ? '' : 's'} written · ${contents.totals.maps} map${contents.totals.maps === 1 ? '' : 's'}, ${contents.totals.spectra} spectra, ${contents.totals.frames} image${contents.totals.frames === 1 ? '' : 's'}`}
                    </span>
                  </div>
                )}
                {unreadable !== null && (
                  <div className="rv-log__row" data-tone="warn">
                    <span className="rv-log__at mono">—</span>
                    <span className="rv-log__what">{`store unreadable · ${unreadable}`}</span>
                  </div>
                )}
                <div className="rv-log__row" data-tone={run.complete ? undefined : 'warn'}>
                  <span className="rv-log__at mono">—</span>
                  <span className="rv-log__what">
                    {run.complete
                      ? 'run closed · manifest written'
                      : 'run ended without closing · the manifest records it incomplete and keeps what was written'}
                  </span>
                </div>
              </div>
            </div>
          </div>

          <aside className="rv-side" aria-label="Run settings">
            <div className="rv-side__block">
              <span className="rv-section__label">PREVIEW</span>
              {run.files.preview === null || previewFailed ? (
                <p className="rv-empty">
                  {run.files.preview === null
                    ? 'This run wrote no preview image. Nothing is missing — not every experiment makes one.'
                    : 'The preview file is on disk but the companion could not serve it as an image.'}
                </p>
              ) : (
                <img
                  className="rv-preview"
                  src={previewUrl(run.run_id)}
                  alt={`Preview of run ${run.run_id}`}
                  onError={() => setPreviewFailed(true)}
                />
              )}
            </div>

            <RanWith detail={detail} rerun={rerun.kind === 'roi' ? rerun : null} />

            <div className="rv-side__block">
              <span className="rv-section__label">RUN THIS AGAIN</span>
              {rerun.kind === 'roi' ? (
                <>
                  <button
                    type="button"
                    className="btn btn--primary btn--md btn--block"
                    onClick={() => {
                      setRoiPreset(rerun.settings, run.run_id);
                      openWorkflow('roi');
                    }}
                  >
                    <PlayIcon size={14} />
                    Run this again
                  </button>
                  <p className="rv-note">
                    {`Opens the Multi-ROI wizard with mag_mode ${rerun.magMode} and the ${rerun.settings.pointMag.filter((m) => m !== null).length} of ${rerun.regions.length} remembered magnification${rerun.regions.length === 1 ? '' : 's'} this run ended with.`}
                  </p>
                  <p className="rv-note rv-note--warn">
                    The point positions do not carry. They are pixels in that run's survey image, and
                    the wizard aims at a survey you acquire now — so pick the points again on the new
                    survey. The magnifications reattach in list order to the points you pick.
                  </p>
                </>
              ) : (
                <>
                  <button type="button" className="btn btn--primary btn--md btn--block" disabled>
                    Run this again
                  </button>
                  <p className="rv-note rv-note--warn">{rerun.reason}</p>
                </>
              )}
            </div>

            <div className="rv-side__block">
              <span className="rv-section__label">NOTE</span>
              <p className="rv-note">
                {run.note === null || run.note === '' ? 'No note was written for this run.' : run.note}
              </p>
            </div>

            <div className="rv-side__block">
              <span className="rv-section__label">FILES</span>
              <ul className="rv-files mono">
                <li data-on={run.files.store}>store.zarr{run.files.store ? '' : ' · absent'}</li>
                <li data-on={run.files.archive}>
                  acquisition.nxs{run.files.archive ? '' : ' · absent'}
                </li>
                <li data-on={run.files.preview !== null}>
                  {run.files.preview ?? 'preview · absent'}
                </li>
              </ul>
              <p className="rv-path mono" title={run.path}>
                {run.path}
              </p>
            </div>
          </aside>
        </div>
      </div>
    </section>
  );
}

function RanWith({ detail, rerun }: { detail: RunDetail; rerun: RoiRerun | null }) {
  const declared = manifestParameters(detail.manifest);
  const rows: Array<[string, string]> = [];
  if (rerun !== null) {
    rows.push(['Magnification mode', rerun.magModeRaw]);
    rows.push(['Regions', `${rerun.regions.length}`]);
    if (rerun.scanW !== null && rerun.scanH !== null) {
      rows.push(['Map grid', `${rerun.scanW} × ${rerun.scanH}`]);
    }
    if (rerun.dwellS !== null) rows.push(['Map dwell', `${rerun.dwellS} s / px`]);
    if (rerun.referenceMag !== null) {
      rows.push(['Survey magnification', formatMag(rerun.referenceMag)]);
    }
  }

  const firstMap = detail.contents?.events.find((e) => e.spectrum_image !== undefined);
  const pixel = firstMap?.spectrum_image?.axis_j?.step ?? null;
  if (firstMap?.spectrum_image !== undefined) {
    rows.push(['Map shape', shapeLabel(firstMap.spectrum_image.shape)]);
    if (pixel !== null) rows.push(['Pixel size', formatLength(pixel)]);
  }

  const all: Array<[string, string]> =
    declared === null ? rows : [...declared.rows, ...rows.filter(([k]) => !declared.rows.some(([d]) => d === k))];

  return (
    <div className="rv-side__block">
      <span className="rv-section__label">RAN WITH</span>
      {all.length === 0 ? (
        <p className="rv-note rv-note--warn">
          How this run was set up is not recorded in its manifest, and its store holds no settings
          either — so there is nothing here to show.
        </p>
      ) : (
        <>
          <dl className="rv-kv">
            {all.map(([label, value]) => (
              <div className="rv-kv__row" key={label}>
                <dt>{label}</dt>
                <dd className="mono">{value}</dd>
              </div>
            ))}
          </dl>
          <p className="rv-note">
            {declared === null
              ? 'Read back from the run’s own records in the store. A settings block is not recorded in this run’s manifest, so these are the values the data itself carries.'
              : `From the manifest’s ${declared.path} block${rows.length > 0 ? ', with the rest read back from the run’s own records in the store' : ''}.`}
          </p>
        </>
      )}
    </div>
  );
}
