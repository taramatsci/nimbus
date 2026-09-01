import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useAppSelector } from '../../store';
import { useSessionRuns, watchSessionRuns } from '../runs';
import ContactSheet from './ContactSheet';
import MapView from './MapView';
import RunList from './RunList';
import {
  DATA_ROOT_UNSET,
  fetchRunDetail,
  isDataRootAbsent,
  listRuns,
  outcomeReason,
} from './client';
import type { RunDetail, RunListing } from './types';
import './review.css';

watchSessionRuns();

export default function ReviewPage() {
  const sessionSampleId = useAppSelector((s) => s.sampleId);
  const sessionRuns = useSessionRuns();

  const [sampleFilter, setSampleFilter] = useState<string>(sessionSampleId ?? '');
  const [listing, setListing] = useState<RunListing | null>(null);
  const [listError, setListError] = useState<string | null>(null);
  const [rootAbsent, setRootAbsent] = useState(false);
  const [busy, setBusy] = useState(false);
  const [nonce, setNonce] = useState(0);
  const refreshNext = useRef(false);

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [openEvent, setOpenEvent] = useState<number | null>(null);
  const [restoreFocusTo, setRestoreFocusTo] = useState<number | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const refresh = refreshNext.current;
    refreshNext.current = false;
    setBusy(true);
    void (async () => {
      const out = await listRuns(
        { sampleId: sampleFilter === '' ? null : sampleFilter, refresh },
        controller.signal,
      );
      if (out.aborted) return;
      setBusy(false);
      if (!out.ok || out.value === undefined) {
        setRootAbsent(isDataRootAbsent(out));
        setListError(outcomeReason(out));
        setListing(null);
        return;
      }
      setRootAbsent(false);
      setListError(null);
      setListing(out.value);
    })();
    return () => controller.abort();
  }, [sampleFilter, nonce]);

  useEffect(() => {
    if (selectedId === null) {
      setDetail(null);
      setDetailError(null);
      return;
    }
    const controller = new AbortController();
    setDetail(null);
    setDetailError(null);
    void (async () => {
      const out = await fetchRunDetail(selectedId, controller.signal);
      if (out.aborted) return;
      if (!out.ok || out.value === undefined) {
        setDetailError(outcomeReason(out));
        return;
      }
      setDetail(out.value);
    })();
    return () => controller.abort();
  }, [selectedId]);

  const runs = listing?.runs ?? [];

  useEffect(() => {
    if (selectedId !== null && runs.some((r) => r.run_id === selectedId)) return;
    if (runs.length === 0) {
      if (selectedId !== null) setSelectedId(null);
      return;
    }
    setSelectedId(runs[0].run_id);
    setOpenEvent(null);
  }, [runs, selectedId]);

  const knownIds = useMemo(() => new Set(runs.map((r) => r.run_id)), [runs]);
  const findable = useMemo(
    () =>
      sessionRuns.filter(
        (r) => r.runId !== null && knownIds.has(r.runId) && r.runId !== selectedId,
      ),
    [sessionRuns, knownIds, selectedId],
  );

  const select = useCallback((runId: string) => {
    setSelectedId(runId);
    setOpenEvent(null);
    setRestoreFocusTo(null);
  }, []);

  const clearRestoreFocus = useCallback(() => setRestoreFocusTo(null), []);

  if (rootAbsent) {
    return (
      <div className="rv rv--fact">
        <div className="card page__card">
          <span className="section-label">NO DATA ROOT</span>
          <p className="page__note">{listError}</p>
          <p className="page__note">{DATA_ROOT_UNSET}</p>
        </div>
      </div>
    );
  }

  if (detail !== null && openEvent !== null) {
    return (
      <div className="rv rv--map">
        <MapView
          runId={detail.run.run_id}
          runLabel={detail.run.run_id}
          event={openEvent}
          events={detail.contents?.events ?? []}
          onBack={() => {
            setRestoreFocusTo(openEvent);
            setOpenEvent(null);
          }}
          onOpenEvent={setOpenEvent}
        />
      </div>
    );
  }

  return (
    <div className="rv">
      <RunList
        runs={runs}
        skipped={listing?.skipped ?? []}
        total={listing?.total ?? 0}
        root={listing?.root ?? null}
        selectedId={selectedId}
        onSelect={select}
        sampleFilter={sampleFilter}
        onSampleFilter={setSampleFilter}
        sessionSampleId={sessionSampleId}
        onRefresh={() => {
          refreshNext.current = true;
          setNonce(nonce + 1);
        }}
        busy={busy}
      />
      <div className="rv__body">
        {findable.length > 0 && (
          <div className="rv-found">
            <span className="rv-found__label">THIS SESSION</span>
            {findable.map((run) => (
              <button
                type="button"
                key={run.id}
                className="btn btn--quiet btn--xs"
                onClick={() => select(run.runId as string)}
              >
                {`Find ${run.name} · ${run.runId}`}
              </button>
            ))}
          </div>
        )}
        {listError !== null && (
          <p className="rv-honest rv-honest--warn">{`The run listing could not be read: ${listError}`}</p>
        )}
        {selectedId === null ? (
          <div className="rv-blank">
            <p className="rv-empty">
              Pick a run on the left. Every run that reached the point of writing a manifest is
              listed, finished or aborted.
            </p>
          </div>
        ) : detailError !== null ? (
          <div className="rv-blank">
            <p className="rv-honest rv-honest--warn">
              {`${selectedId} could not be opened: ${detailError}`}
            </p>
          </div>
        ) : detail === null ? (
          <div className="rv-blank">
            <p className="rv-empty">Reading {selectedId}…</p>
          </div>
        ) : (
          <ContactSheet
            detail={detail}
            onOpenMap={setOpenEvent}
            restoreFocusTo={restoreFocusTo}
            onFocusRestored={clearRestoreFocus}
          />
        )}
      </div>
    </div>
  );
}
