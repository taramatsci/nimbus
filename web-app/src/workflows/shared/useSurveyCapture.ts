import { useEffect, useState } from 'react';
import { acquisitionParams, scanSeconds } from '../../acquisition';
import { dispatchCommand, nextClientRef } from '../../api';
import { acquireGateReason } from '../../drive';
import { useAppState, type Frame, type Stage } from '../../store';

/**
 * The title the kernel puts on the frame `acquire_frame` produced.
 *
 * Frames arrive on one stream from one publisher, so "a frame whose id is not
 * the one I saw before I asked" is not an answer to "did *my* acquire land?" —
 * while the live loop is running, one of its own frames wins that race every
 * time, and the survey becomes an image nobody chose. A kernel new enough to
 * stamp provenance answers it outright by echoing the command's `client_ref`
 * on the frame it produced. Older kernels send no provenance at all, and there
 * the title is all there is to tell them apart: the live loop's frames are
 * titled `attend · frame N` and the commanded one exactly this. See
 * `_acquire_on_request` in attend.py.
 */
const ACQUIRED_TITLE = 'attend · acquired on request';

/**
 * Backstop for a request that never comes back at all.
 *
 * The audit row clears the wait on a refusal, but an outcome that never
 * arrives — kernel gone mid-scan, socket dropped past the reconnect burst —
 * would otherwise leave the button reading "Acquiring…" forever. The frame's
 * own scan time plus a wide margin: too short and a legitimate long acquire is
 * declared lost, which is worse than waiting.
 */
const ACQUIRE_GRACE_S = 60;

export const SURVEY_SUPERSEDED =
  'the survey is no longer what the companion is aiming at — re-acquire it';

export function surveyDriftReason(metres: number): string {
  return `the stage has moved ${formatShiftUm(metres)} since the survey — the points no longer mean what you picked; re-acquire`;
}

const STAGE_MOVED_M = 5e-8;

export function formatShiftUm(metres: number): string {
  return `${(metres * 1e6).toFixed(2)} µm`;
}

function stageShiftM(a: Stage | null, b: Stage | null): number | null {
  if (a === null || b === null) return null;
  return Math.hypot(b.x - a.x, b.y - a.y);
}

export interface SurveyCapture {
  survey: Frame | null;
  liveFrame: Frame | null;
  capturing: boolean;
  captureError: string | null;
  acquireGate: string | null;
  captureSurvey: () => void;
  surveyMoved: boolean;
  stageMoved: boolean;
  shiftM: number | null;
  supersededReason: string | null;
}

export interface SurveyCaptureOptions {
  onAdopt?: () => void;
}

export function useSurveyCapture(options?: SurveyCaptureOptions): SurveyCapture {
  const app = useAppState();
  const onAdopt = options?.onAdopt;

  const [survey, setSurvey] = useState<Frame | null>(null);
  const [surveyStage, setSurveyStage] = useState<Stage | null>(null);
  const [capture, setCapture] = useState<{ ref: string; at: number; from: number | null } | null>(
    null,
  );
  const [captureError, setCaptureError] = useState<string | null>(null);

  // Adopt the frame our own acquire produced, and nothing else. A frame that
  // carries a client ref names the command it came from, so matching ours
  // settles it on its own; without provenance we fall back to the older test —
  // arrived after we asked, carrying the commanded-frame title, and not the
  // frame we were already looking at.
  useEffect(() => {
    if (capture === null) return;
    const frame = app.frame;
    if (frame === null) return;
    if (frame.meta.clientRef !== null) {
      if (frame.meta.clientRef !== capture.ref) return;
    } else {
      if (frame.meta.frameId === capture.from) return;
      if (frame.meta.localArrivedAt < capture.at) return;
      if (frame.meta.title !== ACQUIRED_TITLE) return;
    }
    setCapture(null);
    setCaptureError(null);
    setSurvey(frame);
    setSurveyStage(app.stage);
    onAdopt?.();
  }, [capture, app.frame, app.stage]);

  // A refused acquire is an outcome too. Without this the button says
  // "Acquiring…" for the rest of the session over a command the companion
  // never ran, and the reason it gave sits unread in the audit strip.
  useEffect(() => {
    if (capture === null) return;
    const row = app.commands.find((r) => r.clientRef === capture.ref);
    if (row === undefined) return;
    if (row.status !== 'rejected' && row.status !== 'error') return;
    setCapture(null);
    setCaptureError(row.reason ?? 'the companion refused it without saying why');
  }, [capture, app.commands]);

  useEffect(() => {
    if (capture === null) return;
    const timer = setTimeout(
      () => {
        setCapture(null);
        setCaptureError('no answer from the companion — the frame never arrived. Try again.');
      },
      (scanSeconds() + ACQUIRE_GRACE_S) * 1000,
    );
    return () => clearTimeout(timer);
  }, [capture]);

  const acquireGate = acquireGateReason(app);
  const liveFrame = app.frame;
  const surveyMoved =
    survey !== null && liveFrame !== null && liveFrame.meta.frameId !== survey.meta.frameId;
  const shiftM = stageShiftM(surveyStage, app.stage);
  const stageMoved = shiftM !== null && shiftM > STAGE_MOVED_M;

  const captureSurvey = () => {
    if (acquireGate !== null || capture !== null) return;
    const ref = nextClientRef();
    setCaptureError(null);
    setCapture({ ref, at: Date.now() / 1000, from: app.frame?.meta.frameId ?? null });
    void dispatchCommand('acquire_frame', acquisitionParams(), ref);
  };

  return {
    survey,
    liveFrame,
    capturing: capture !== null,
    captureError,
    acquireGate,
    captureSurvey,
    surveyMoved,
    stageMoved,
    shiftM,
    supersededReason:
      survey === null
        ? null
        : // A moved stage is the harder of the two: the frame id can sit still
          // while the field under it changes, and the study aims its pixels at
          // whatever the column is looking at when it starts — so every point
          // silently re-targets. Reported ahead of the frame reason because it
          // is the one that says what actually went wrong.
          stageMoved && shiftM !== null
          ? surveyDriftReason(shiftM)
          : liveFrame === null || liveFrame.meta.frameId !== survey.meta.frameId
            ? SURVEY_SUPERSEDED
            : null,
  };
}
