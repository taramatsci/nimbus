"""Teach-and-track HAADF tilt series.

The stage has bad hysteresis at high/negative tilt that eucentric height alone
doesn't fix, and it delivers only a fraction of small XY corrections. So this
experiment splits the labour the way the SSTEM-tomography field converged on:

  * **Teach pass** (:func:`teach_recenter`) — before the real run, walk a sparse
    set of tilts *in the acquisition direction* and let the operator recenter the
    feature by eye at each. We record the operator's settled **stage position**
    (and, optionally, focus) vs tilt → a per-axis interpolated model.
  * **Tracked run** (:func:`run_tracked_tilt_series`) — at each tilt: tilt, then
    **coarse feed-forward** the stage toward the taught position (best-effort;
    the stage is unreliable but this gets us close), then set the **taught
    defocus** (linearly interpolated between anchors — applied as-is with
    autofocus off, and as the search centre with it on), then measure the
    residual by adjacent-frame cross-correlation and null it with **beam
    shift** — the backlash-free fine corrector (calibrated 2x2, see
    :mod:`nimbus.workflows.beam_shift`). A two-stage variance **autofocus**
    runs every tilt when enabled.

Beam shift is logged per frame so reconstruction can account for it. When the
accumulated beam shift approaches the operator-set range limit the loop warns
(and optionally pauses) for a manual stage re-center — the stage is the only
coarse actuator, and dumping beam shift back to it needs a human or a stage
calibration we don't have.

Requires a microscope satisfying ``STEMImager & Tiltable & FocusControl &
BeamShiftable`` (and ``LiveScannable`` if ``use_live_scan``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from ...metadata.conventions import validate_sample_id
from ...metadata.sample import SampleSource
from ...metadata.snapshot import acquisition_metadata
from ...microscopes.capabilities import (
    BeamBlanker,
    BeamShiftable,
    FocusControl,
    LiveScannable,
    STEMImager,
    Tiltable,
)
from ...microscopes.types import HAADFFrame, StagePosition
from ...runs import Sink, run_context, with_retries
from ...runs.storage import archived_run
from ...workflows.autofocus import AutofocusResult, autofocus_variance
from ...workflows.beam_shift import BeamShiftCalibration, null_residual
from ...workflows.live_view import LiveView
from ...workflows.stage_alignment import measure_actual_displacement


@dataclass(slots=True)
class RecenterSample:
    alpha_rad: float
    x_m: float
    y_m: float
    defocus_m: Optional[float] = None


@dataclass(slots=True)
class RecenterModel:
    """Operator-taught feature-centering stage position vs tilt.

    Prediction is piecewise-linear per axis (``np.interp``), clamped to the
    taught endpoints outside the taught range — deliberately conservative;
    extrapolation of the shift-vs-tilt trajectory is unreliable (see the
    recentering diagnosis).
    """

    samples: list[RecenterSample] = field(default_factory=list)

    def _sorted(self) -> list[RecenterSample]:
        return sorted(self.samples, key=lambda s: s.alpha_rad)

    def predict_xy(self, alpha_rad: float) -> tuple[float, float]:
        s = self._sorted()
        a = np.array([p.alpha_rad for p in s])
        x = np.interp(alpha_rad, a, np.array([p.x_m for p in s]))
        y = np.interp(alpha_rad, a, np.array([p.y_m for p in s]))
        return float(x), float(y)

    def predict_defocus(self, alpha_rad: float) -> Optional[float]:
        s = [p for p in self._sorted() if p.defocus_m is not None]
        if not s:
            return None
        a = np.array([p.alpha_rad for p in s])
        d = np.interp(alpha_rad, a, np.array([p.defocus_m for p in s]))
        return float(d)


@dataclass(slots=True)
class TrackedAcquisition:
    tilt_index: int
    alpha_rad: float
    stage_position: StagePosition
    haadf: HAADFFrame
    beam_shift: dict[str, float]
    defocus_m: Optional[float]
    residual_m: Optional[tuple[float, float]]
    autofocus: Optional[AutofocusResult]


@dataclass(slots=True)
class TrackedSeriesResult:
    tilt_steps_rad: tuple[float, ...]
    acquisitions: list[TrackedAcquisition] = field(default_factory=list)
    # True = the operator stopped it between tilts: the archive is
    # deliberately partial, not failed.
    aborted: bool = False


def _require(microscope, use_live_scan: bool, autofocus: bool = False) -> None:
    for cap, name in ((Tiltable, "Tiltable"), (STEMImager, "STEMImager")):
        if not isinstance(microscope, cap):
            raise TypeError(f"tracked tilt series requires a {name} microscope.")
    if use_live_scan and not isinstance(microscope, LiveScannable):
        raise TypeError("use_live_scan=True requires a LiveScannable microscope.")
    if autofocus and not isinstance(microscope, FocusControl):
        raise TypeError("autofocus=True requires a FocusControl microscope.")


def teach_recenter(
    microscope,
    *,
    teach_alphas_rad: Sequence[float],
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float] = (0.0, 0.0),
    live_dwell: float = 1.25e-7,
    tilt_speed: Optional[float] = 0.05,
    settle_seconds: float = 2.0,
    use_live_scan: bool = True,
    record_focus: bool = True,
    prompt=input,
) -> RecenterModel:
    """Teach the feature-centering stage position at a sparse set of tilts.

    Assumes the microscope is currently parked at the series **start** tilt with
    the feature centered. ``teach_alphas_rad`` are *absolute* target tilt angles
    (radians), visited in the given order — pass them in acquisition order
    (monotonic, same direction as the real run) so the hysteresis state matches.

    At each tilt the loop tilts there, settles, shows a live scan, and calls
    ``prompt(...)`` (``input`` by default) so the operator recenters by eye
    (translate the **stage**) and, if ``record_focus``, focuses. On Enter it
    records ``get_stage_position()`` and the current defocus. Returns a
    :class:`RecenterModel`. Does not return to the start — the caller drives the
    real series from wherever teaching ends (typically re-run from start).
    """
    _require(microscope, use_live_scan)
    model = RecenterModel()

    for k, target in enumerate(teach_alphas_rad):
        cur = microscope.get_stage_position()
        da = float(target) - float(cur.alpha)
        if use_live_scan:
            microscope.start_live_scan(live_dwell, shape, offset)
        if abs(da) > 0:
            microscope.move_stage_by(da=da, speed=tilt_speed)
        if settle_seconds > 0:
            time.sleep(float(settle_seconds))

        pos = microscope.get_stage_position()
        prompt(
            f"[teach {k + 1}/{len(teach_alphas_rad)}] alpha={np.rad2deg(pos.alpha):+.2f} deg "
            f"-> recenter{' + focus' if record_focus else ''} the feature by eye, "
            f"then press Enter..."
        )
        if use_live_scan:
            microscope.stop_live_scan()

        pos = microscope.get_stage_position()
        df = None
        if record_focus and isinstance(microscope, FocusControl):
            try:
                df = float(microscope.change_defocus(0.0))  # no-op read
            except Exception:  # noqa: BLE001 — focus read optional
                df = None
        model.samples.append(
            RecenterSample(alpha_rad=float(pos.alpha), x_m=float(pos.x),
                           y_m=float(pos.y), defocus_m=df)
        )
        print(f"  taught alpha={np.rad2deg(pos.alpha):+.2f} deg  "
              f"x={pos.x * 1e9:+.0f} nm  y={pos.y * 1e9:+.0f} nm  "
              f"df={'' if df is None else f'{df * 1e9:+.0f} nm'}")

    return model


def _operator_hold(microscope, on_ready: Callable[[], None]) -> None:
    """Block on the operator with the beam blanked, restoring what was found."""
    blanker = microscope if isinstance(microscope, BeamBlanker) else None
    found_blanked: Optional[bool] = None
    try:
        if blanker is not None:
            found_blanked = bool(blanker.get_beam_blanked())
            blanker.set_beam_blanked(True)
        on_ready()
    finally:
        if blanker is not None and found_blanked is not None:
            blanker.set_beam_blanked(found_blanked)


def run_tracked_tilt_series(
    microscope,
    *,
    sample_id: str,
    note: str | None = None,
    sample_source: SampleSource | None = None,
    tilt_steps_rad: Optional[Sequence[float]] = None,
    tilt_targets_rad: Optional[Sequence[float]] = None,
    calibration: Optional[BeamShiftCalibration] = None,
    model: Optional[RecenterModel] = None,
    start_at_taught: bool = True,
    dwell: float = 3e-6,
    shape: tuple[int, int] = (1024, 1024),
    offset: tuple[float, float] = (0.0, 0.0),
    tilt_speed: Optional[float] = 0.05,
    settle_seconds: float = 2.0,
    use_live_scan: bool = True,
    live_dwell: float = 1.25e-7,
    stage_feedforward: bool = True,
    feedforward_max_m: float = 2e-6,
    align_dwell: Optional[float] = None,
    residual_iters: int = 2,
    residual_tol_m: float = 2e-9,
    autofocus: bool = True,
    af_dwell: Optional[float] = None,
    af_kwargs: Optional[dict] = None,
    beam_shift_warn_m: float = 500e-9,
    data_root: Optional[str] = None,
    save_basename: str = "track",
    sink: Optional[Sink] = None,
    run_id: Optional[str] = None,
    live: Optional[LiveView] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    on_tilt: Optional[Callable[[int, float], None]] = None,
    on_ready: Optional[Callable[[], None]] = None,
) -> TrackedSeriesResult:
    """Tracked tilt series: stage feed-forward + beam-shift residual + autofocus.

    Per tilt: tilt the stage; optionally feed-forward the stage toward the
    taught position (``model``); set the defocus the model interpolates for
    this tilt; run two-stage variance autofocus (``autofocus``) centered on
    that taught defocus; measure the residual vs the previous frame and null it
    with beam shift (``calibration``), up to ``residual_iters`` times or until
    below ``residual_tol_m``; acquire + save the final frame with full
    bookkeeping.

    Degrades gracefully: without ``calibration`` no beam-shift correction is
    applied; without ``model`` no feed-forward and no taught defocus (autofocus
    then centres on the current defocus, as before); ``autofocus=True``
    requires a ``FocusControl`` microscope (refused up front in ``_require``,
    like ``use_live_scan``); with neither ``autofocus`` nor a model carrying
    focus, focus is left alone. ``align_dwell`` (default = ``dwell``) sets the
    dwell for the residual-measurement frames — lower it to save dose. Warns
    when the beam shift magnitude (in image metres, via the calibration) exceeds
    ``beam_shift_warn_m`` — time for a manual stage re-center.

    ``should_stop`` is consulted before each tilt — never mid-correction —
    and a ``True`` breaks cleanly: the run archives what it has and the
    result carries ``aborted=True``. ``on_tilt(completed, alpha_rad)`` fires
    after each archived tilt; both default to absent with today's behaviour.

    The schedule is given exactly one way: ``tilt_steps_rad`` (relative
    increments, each a da) or ``tilt_targets_rad`` (absolute stage alphas,
    the first reached from wherever the stage sits). The two coexist because
    feeding absolute angles as deltas once marched a live series 13 degrees
    past its range — refuse both-or-neither by name rather than guess.

    The first tilt is where a taught series inherits its accuracy:
    ``start_at_taught`` (default, needs ``model``) drives the stage to the
    model's predicted pose before the first frame, so the feed-forward origin
    is the taught position rather than wherever the drive-back landed —
    capped like every feed-forward move. ``on_ready`` then holds once, beam
    blanked, for a manual recenter; the stage is re-read after it, because
    the operator's hands are the point of the hold.
    """
    if (tilt_steps_rad is None) == (tilt_targets_rad is None):
        raise ValueError(
            "run_tracked_tilt_series needs exactly one of tilt_steps_rad "
            "(deltas between tilts) or tilt_targets_rad (absolute stage "
            "alphas), not both and not neither."
        )

    # Fail before the instrument is touched: a malformed join key found
    # after an hour-long acquisition is an hour wasted.
    validate_sample_id(sample_id)

    _require(microscope, use_live_scan, autofocus)

    if tilt_targets_rad is not None:
        targets = [float(t) for t in tilt_targets_rad]
        previous = float(microscope.get_stage_position().alpha)
        deltas: list[float] = []
        for target in targets:
            deltas.append(target - previous)
            previous = target
        tilt_steps_rad = deltas

    align_dwell = float(align_dwell) if align_dwell is not None else float(dwell)
    af_dwell = float(af_dwell) if af_dwell is not None else align_dwell
    af_kwargs = dict(af_kwargs or {})

    result = TrackedSeriesResult(tilt_steps_rad=tuple(float(s) for s in tilt_steps_rad))

    prev_frame: Optional[HAADFFrame] = None
    running_df: Optional[float] = None
    ff_origin: Optional[tuple[float, float]] = None       # stage (x,y) centered at the start tilt
    ff_taught_start: Optional[tuple[float, float]] = None  # taught (x,y) at the start tilt

    # Snapshot once up front for the store's static half. Per-step snapshots
    # still happen in the loop; this is the session-invariant part the sink
    # writes at open(), and without it the store's entry is a shell.
    opening_snapshot = acquisition_metadata(
        microscope,
        sample_id=sample_id,
        note=note,
        sample_source=sample_source,
        parameters={"tilt_steps": len(tuple(tilt_steps_rad))},
    )

    with archived_run(
        "tracked_tilt_series",
        sample_id=sample_id,
        run_id=run_id,
        data_root=data_root,
        sink=sink,
    ) as run_files:
        sink = run_files.sink

        with run_context(
            "tracked_tilt_series",
            sink=sink,
            snapshot=opening_snapshot,
            run_id=run_files.run_id or run_id,
            sample_id=sample_id,
            steps=len(tuple(tilt_steps_rad)),
        ) as run:
            if use_live_scan:
                run.on_teardown(
                    "stop_live_scan",
                    lambda: microscope.stop_live_scan(),
                )

            for i, delta in enumerate(tilt_steps_rad):
                # Checked before the tilt, never mid-correction, so an abort
                # lands at a step boundary. The break exits through the
                # success path — the partial run packages fully — but the
                # archive is marked incomplete on the way out, because a
                # series stopped at tilt 12 of 60 is not a finished series and
                # nothing downstream should count it as one.
                if should_stop is not None and should_stop():
                    result.aborted = True
                    run_files.mark_incomplete()
                    break
                if use_live_scan:
                    microscope.start_live_scan(live_dwell, shape, offset)
                if float(delta) != 0.0:
                    microscope.move_stage_by(da=float(delta), speed=tilt_speed)
                if settle_seconds > 0:
                    time.sleep(float(settle_seconds))

                pos = microscope.get_stage_position()
                cum_alpha = float(pos.alpha)

                # --- taught start: land the first tilt on the taught pose ------------
                if i == 0 and start_at_taught and model is not None and model.samples:
                    tx0, ty0 = model.predict_xy(cum_alpha)
                    dx0, dy0 = tx0 - float(pos.x), ty0 - float(pos.y)
                    start_mag = float(np.hypot(dx0, dy0))
                    if start_mag > feedforward_max_m:
                        print(f"  [warn] taught start {start_mag * 1e9:.0f} nm exceeds cap "
                              f"{feedforward_max_m * 1e9:.0f} nm — skipping (check teach model / eucentric).")
                    elif start_mag > 1e-12:
                        microscope.move_stage_by(dx=dx0, dy=dy0)
                        pos = microscope.get_stage_position()
                    if isinstance(microscope, FocusControl):
                        taught_df = model.predict_defocus(cum_alpha)
                        if taught_df is not None:
                            microscope.set_defocus(float(taught_df))
                            running_df = float(taught_df)

                # --- operator hold before the first frame ----------------------------
                if i == 0 and on_ready is not None:
                    _operator_hold(microscope, on_ready)
                    pos = microscope.get_stage_position()
                    cum_alpha = float(pos.alpha)

                # --- coarse feed-forward: command stage toward taught position -------
                # Feed-forward is RELATIVE to the start: the taught samples are absolute
                # stage positions from the teach pass, but the reseat + manual recenter
                # shift the absolute baseline, so we anchor to the operator-centered
                # position at the first tilt and apply the taught *offset* from there.
                # A plain GoTo (no speed) avoids the flaky GotoWithSpeed on small XY.
                if stage_feedforward and model is not None and model.samples:
                    if ff_origin is None:
                        ff_origin = (float(pos.x), float(pos.y))
                        ff_taught_start = model.predict_xy(cum_alpha)
                    tx, ty = model.predict_xy(cum_alpha)
                    target_x = ff_origin[0] + (tx - ff_taught_start[0])
                    target_y = ff_origin[1] + (ty - ff_taught_start[1])
                    dx_ff, dy_ff = target_x - float(pos.x), target_y - float(pos.y)
                    move_mag = float(np.hypot(dx_ff, dy_ff))
                    if move_mag > feedforward_max_m:
                        print(f"  [warn] feed-forward {move_mag * 1e9:.0f} nm exceeds cap "
                              f"{feedforward_max_m * 1e9:.0f} nm — skipping (check teach model / eucentric).")
                    elif move_mag > 1e-12:
                        microscope.move_stage_by(dx=dx_ff, dy=dy_ff)  # plain GoTo
                        pos = microscope.get_stage_position()

                if use_live_scan:
                    microscope.stop_live_scan()

                # --- taught defocus feed-forward -------------------------------------
                taught_df: Optional[float] = None
                if model is not None and isinstance(microscope, FocusControl):
                    taught_df = model.predict_defocus(cum_alpha)
                    if taught_df is not None:
                        microscope.set_defocus(float(taught_df))
                        running_df = float(taught_df)

                # --- autofocus every tilt (searching from the taught focus) ----------
                af_result: Optional[AutofocusResult] = None
                if autofocus:
                    center_df = taught_df
                    if center_df is None:
                        center_df = running_df
                    af_result = autofocus_variance(
                        microscope, dwell=af_dwell, shape=shape, offset=offset,
                        center_defocus=center_df, **af_kwargs
                    )
                    running_df = af_result.best_defocus

                # --- fine residual correction via beam shift -------------------------
                residual: Optional[tuple[float, float]] = None
                if prev_frame is not None and calibration is not None:
                    for _ in range(max(1, residual_iters)):
                        dx, dy, _ = measure_actual_displacement(
                            microscope, reference=prev_frame, dwell=align_dwell, shape=shape,
                            offset=offset,
                        )
                        residual = (float(dx), float(dy))
                        if float(np.hypot(dx, dy)) < residual_tol_m:
                            break
                        null_residual(microscope, calibration, dx, dy)

                # --- final saved frame (reflects all corrections) --------------------
                # Retried on a transient failure: losing one tilt of a long tracked
                # series costs the tracking state that got us there — the sliding
                # reference and the running focus both come from the last frame.
                # ``classify`` decides what counts as transient — a stage limiter
                # is not retried, because retrying drives further into the limit.
                frame = with_retries(
                    lambda: microscope.acquire_haadf(dwell, shape, offset),
                    on_retry=lambda attempt, exc: run.log.retry(i, attempt, exc),
                )
                pos = microscope.get_stage_position()
                run.log.step(i, alpha_rad=float(pos.alpha))
                if live is not None:
                    rtxt = "" if residual is None else f"  resid {np.hypot(*residual) * 1e9:.0f} nm"
                    live.update(
                        frame.image,
                        title=f"track {i + 1}/{len(tilt_steps_rad)}",
                        info=f"α={np.rad2deg(float(pos.alpha)):+.1f}°"
                        f"{'' if running_df is None else f'  df={running_df * 1e9:+.0f} nm'}{rtxt}",
                    )
                bs = microscope.get_beam_shift() if isinstance(microscope, BeamShiftable) else {"X": 0.0, "Y": 0.0}

                # range guard: beam shift magnitude in image metres via calibration
                if calibration is not None:
                    bs_vec = np.array([bs["X"] - calibration.origin[0],
                                       bs["Y"] - calibration.origin[1]])
                    bs_image_m = float(np.hypot(*(calibration.matrix_m_per_unit @ bs_vec)))
                    if bs_image_m > beam_shift_warn_m:
                        print(f"  [warn] beam shift ~{bs_image_m * 1e9:.0f} nm exceeds "
                              f"{beam_shift_warn_m * 1e9:.0f} nm — consider a manual stage re-center.")

                # Snapshot here, immediately after the frame is acquired — not inside
                # the save block below. Saving happens after the acquisition, so a
                # snapshot taken there describes the instrument slightly *after* the
                # measurement it claims to document. Per step, because the stage,
                # focus and thermal state all differ at every tilt.
                step_metadata = acquisition_metadata(
                    microscope,
                    sample_id=sample_id,
                    note=note,
                    sample_source=sample_source,
                    parameters={
                        "tilt_index": int(i),
                        "alpha_radians": float(pos.alpha),
                        "alpha_degrees": float(np.rad2deg(pos.alpha)),
                        "stage_x_m": float(pos.x),
                        "stage_y_m": float(pos.y),
                        "stage_z_m": float(pos.z),
                        "haadf_dwell_s": float(dwell),
                        "beam_shift_x": float(bs["X"]),
                        "beam_shift_y": float(bs["Y"]),
                        "defocus_m": None if running_df is None else float(running_df),
                        "residual_m": (
                            None if residual is None
                            else [float(residual[0]), float(residual[1])]
                        ),
                        "mode": "teach_and_track",
                    },
                )

                acq = TrackedAcquisition(
                    tilt_index=i, alpha_rad=float(pos.alpha), stage_position=pos,
                    haadf=frame, beam_shift=bs, defocus_m=running_df,
                    residual_m=residual, autofocus=af_result,
                )
                result.acquisitions.append(acq)
                prev_frame = frame

                rtxt = "" if residual is None else f"  resid={np.hypot(*residual) * 1e9:.1f} nm"
                print(f"[{i + 1}/{len(tilt_steps_rad)}] alpha={np.rad2deg(pos.alpha):+.2f} deg"
                      f"  bs=({bs['X']:.2e},{bs['Y']:.2e})"
                      f"{'' if running_df is None else f'  df={running_df * 1e9:+.0f} nm'}{rtxt}")

                # First tilt only: offer_preview keeps the first, so an
                # interrupted series still leaves a picture.
                run_files.offer_preview(frame.image, frame.pixel_size_m)

                if sink is not None:
                    sink.append(
                        i,
                        {
                            "haadf": frame,
                            "metadata": step_metadata,
                            "_filename": (
                                f"{save_basename}_{i:03d}"
                                f"_alpha{np.rad2deg(pos.alpha):+06.2f}deg"
                            ),
                        },
                    )

                run.step_done()
                if on_tilt is not None:
                    on_tilt(len(result.acquisitions), float(pos.alpha))

    return result


@dataclass(slots=True)
class TeachResult:
    """What a teach pass did: one record per landed anchor, and whether it
    ran to the end. An aborted pass still returns its model; whether a
    partial model is safe to track against is the caller's decision, not
    this layer's."""

    aborted: bool = False
    anchors: list[dict] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class AnchorReview:
    """What the operator sees at a per-anchor confirm: the frame just taken,
    its normalized-variance focus score (the metric autofocus optimises, so
    the number and the eye judge the same thing), the current defocus when
    readable, and which attempt this is. The review callback answers with a
    decision tuple — ("accept",), ("nudge", delta_m), ("refocus",),
    ("retake",) or ("abort",) — and the beam stays blanked while it thinks."""

    anchor_index: int
    n_anchors: int
    alpha_rad: float
    frame: HAADFFrame
    focus_score: float
    defocus_m: Optional[float]
    attempt: int


def _focus_score(frame: HAADFFrame) -> float:
    image = np.asarray(frame.image, dtype=float)
    return float(np.var(image) / np.mean(image) ** 2)


@dataclass(slots=True)
class _ReviewOutcome:
    frame: HAADFFrame
    attempts: int
    defocus_delta_m: float
    refocused_defocus_m: Optional[float]
    aborted: bool


def _review_anchor(
    microscope,
    *,
    review: Callable[[AnchorReview], tuple],
    frame: HAADFFrame,
    anchor_index: int,
    n_anchors: int,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float],
    af_dwell: float,
    autofocus_kwargs: dict,
    center_defocus: Optional[float],
    on_retry,
) -> _ReviewOutcome:
    blanker = microscope if isinstance(microscope, BeamBlanker) else None
    found_blanked: Optional[bool] = None
    attempts = 0
    delta_total = 0.0
    refocused: Optional[float] = None

    try:
        if blanker is not None:
            found_blanked = bool(blanker.get_beam_blanked())
            blanker.set_beam_blanked(True)

        while True:
            attempts += 1
            decision = review(
                AnchorReview(
                    anchor_index=int(anchor_index),
                    n_anchors=int(n_anchors),
                    alpha_rad=float(microscope.get_stage_position().alpha),
                    frame=frame,
                    focus_score=_focus_score(frame),
                    defocus_m=(
                        float(microscope.get_defocus())
                        if hasattr(microscope, "get_defocus")
                        else None
                    ),
                    attempt=attempts,
                )
            )

            if not isinstance(decision, tuple) or not decision:
                raise ValueError(
                    f"anchor review returned {decision!r}; expected a decision "
                    f"tuple such as ('accept',) or ('nudge', delta_m)."
                )
            action = decision[0]
            if action == "accept":
                return _ReviewOutcome(frame, attempts, delta_total, refocused, False)
            if action == "abort":
                return _ReviewOutcome(frame, attempts, delta_total, refocused, True)
            if action not in ("nudge", "refocus", "retake"):
                raise ValueError(
                    f"anchor review returned an unknown decision {decision!r}; "
                    f"expected accept, nudge, refocus, retake or abort."
                )
            if action in ("nudge", "refocus") and not isinstance(
                microscope, FocusControl
            ):
                raise ValueError(
                    f"anchor review decision {action!r} needs to change focus, "
                    f"which requires a FocusControl microscope."
                )

            if blanker is not None:
                blanker.set_beam_blanked(False)

            if action == "nudge":
                delta = float(decision[1])
                microscope.change_defocus(delta)
                delta_total += delta
            elif action == "refocus":
                af = autofocus_variance(
                    microscope,
                    dwell=af_dwell,
                    shape=shape,
                    offset=offset,
                    center_defocus=center_defocus if refocused is None else refocused,
                    **autofocus_kwargs,
                )
                refocused = float(af.best_defocus)

            frame = with_retries(
                lambda: microscope.acquire_haadf(dwell, shape, offset),
                on_retry=on_retry,
            )

            if blanker is not None:
                blanker.set_beam_blanked(True)
    finally:
        if blanker is not None and found_blanked is not None:
            blanker.set_beam_blanked(found_blanked)


def _correlation_gate(frame: HAADFFrame, correlation_max_m: Optional[float]) -> float:
    if correlation_max_m is not None:
        return float(correlation_max_m)
    return 0.25 * float(min(frame.image.shape)) * float(frame.pixel_size_m)


def run_teach_pass(
    microscope,
    *,
    sample_id: str,
    teach_alphas_rad: Sequence[float],
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float] = (0.0, 0.0),
    align_dwell: Optional[float] = None,
    af_dwell: Optional[float] = None,
    settle_seconds: float = 2.0,
    tilt_speed: Optional[float] = 0.05,
    autofocus: bool = False,
    autofocus_kwargs: Optional[dict] = None,
    correlation_max_m: Optional[float] = None,
    recenter_iters: int = 2,
    return_to_start: bool = True,
    data_root: Optional[str] = None,
    run_id: Optional[str] = None,
    note: Optional[str] = None,
    live: Optional[LiveView] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    on_settled: Optional[Callable[[int, int, float], None]] = None,
    on_anchor: Optional[Callable[[int, int, float, StagePosition], None]] = None,
    review: Optional[Callable[[AnchorReview], tuple]] = None,
) -> tuple[RecenterModel, TeachResult]:
    """Sweep the tilt range once, recording where the feature actually is.

    The automated teach pass: at each anchor tilt, settle, optionally focus
    (at ``af_dwell`` — the focusing dwell is the operator's own number,
    separate from the acquisition ``dwell``; recentring frames run at
    ``align_dwell``, defaulting to ``dwell``, same chain as the series).
    Whatever set the focus — teach-time autofocus, a review nudge or
    refocus, or the operator's own hand — the anchor records the lens's
    ACTUAL defocus at accept time, so the model replays what was seen, not
    an estimate. Then recenter the stage against the
    previous anchor frame, and only then acquire the anchor frame — so every
    anchor is taught in its recentered state and error does not compound. A
    measured shift past ``correlation_max_m`` (default: a quarter of the
    frame's field of view) is a failed correlation: the stage is left alone,
    the anchor records ``correlated: False``, and the pass continues — a bad
    correlation must degrade the model, never drive the stage.

    Anchors archive as a ``teach_pass`` run; an abort via ``should_stop``
    marks it ``complete: false``. Returns the RecenterModel built from the
    landed anchors (the same structure ``teach_recenter`` builds, so
    ``run_tracked_tilt_series`` can feed-forward from it) and a TeachResult.
    Adjacent anchors must overlap within the correlation gate — space them
    finely enough that the feature moves less than the gate between anchors.

    ``review`` opts the anchor frame into operator confirmation before it is
    recorded. It is handed an :class:`AnchorReview` and returns a tuple:
    ``("accept",)``, ``("nudge", delta_m)``, ``("refocus",)``, ``("retake",)``
    or ``("abort",)`` — the last taking the same exit as ``should_stop``.
    Everything but accept re-acquires and asks again, so the loop is where an
    operator converges on best focus without the pass moving on. The beam is
    blanked for the duration of each review and unblanked only to re-acquire;
    whatever blanker state the loop found is put back however it ends. The
    accepted frame is what gets recorded and what the next anchor correlates
    against; ``measured_shift_m``/``correlated`` still describe the correlation
    step, which happened before any of this.
    """
    validate_sample_id(sample_id)
    _require(microscope, False, autofocus)

    alphas = [float(a) for a in teach_alphas_rad]
    n = len(alphas)
    align_dwell = float(align_dwell) if align_dwell is not None else float(dwell)
    af_dwell = float(af_dwell) if af_dwell is not None else align_dwell
    autofocus_kwargs = dict(autofocus_kwargs or {})

    model = RecenterModel()
    result = TeachResult()

    prev_frame: Optional[HAADFFrame] = None
    running_df: Optional[float] = None

    opening_snapshot = acquisition_metadata(
        microscope,
        sample_id=sample_id,
        note=note,
        parameters={"teach_anchors": n},
    )

    with archived_run(
        "teach_pass",
        sample_id=sample_id,
        run_id=run_id,
        data_root=data_root,
    ) as run_files:
        sink = run_files.sink

        with run_context(
            "teach_pass",
            sink=sink,
            snapshot=opening_snapshot,
            run_id=run_files.run_id or run_id,
            sample_id=sample_id,
            steps=n,
        ) as run:
            for i, target in enumerate(alphas):
                if should_stop is not None and should_stop():
                    result.aborted = True
                    if sink is not None and hasattr(sink, "mark_incomplete"):
                        sink.mark_incomplete()
                    break

                cur = microscope.get_stage_position()
                da = target - float(cur.alpha)
                if da != 0.0:
                    microscope.move_stage_by(da=da, speed=tilt_speed)
                if settle_seconds > 0:
                    time.sleep(float(settle_seconds))
                if on_settled is not None:
                    on_settled(i, n, target)

                af_result: Optional[AutofocusResult] = None
                if autofocus:
                    af_result = autofocus_variance(
                        microscope,
                        dwell=af_dwell,
                        shape=shape,
                        offset=offset,
                        center_defocus=running_df,
                        **autofocus_kwargs,
                    )
                    running_df = float(af_result.best_defocus)

                measured: Optional[tuple[float, float]] = None
                correlated: Optional[bool] = None
                if prev_frame is not None:
                    for it in range(max(1, int(recenter_iters))):
                        dx, dy, probe = measure_actual_displacement(
                            microscope,
                            reference=prev_frame,
                            dwell=align_dwell,
                            shape=shape,
                            offset=offset,
                        )
                        magnitude = float(np.hypot(dx, dy))
                        gate = _correlation_gate(probe, correlation_max_m)
                        if it == 0:
                            measured = (float(dx), float(dy))
                            correlated = True
                        if magnitude > gate:
                            correlated = False
                            print(
                                f"  [warn] anchor {i + 1}/{n} correlates at "
                                f"{magnitude * 1e9:.0f} nm, beyond the "
                                f"{gate * 1e9:.0f} nm gate — leaving the stage alone."
                            )
                            break
                        microscope.move_stage_by(dx=-float(dx), dy=-float(dy))

                frame = with_retries(
                    lambda: microscope.acquire_haadf(dwell, shape, offset),
                    on_retry=lambda attempt, exc: run.log.retry(i, attempt, exc),
                )

                review_attempts = 0
                review_delta_m = 0.0
                if review is not None:
                    reviewed = _review_anchor(
                        microscope,
                        review=review,
                        frame=frame,
                        anchor_index=i,
                        n_anchors=n,
                        dwell=dwell,
                        shape=shape,
                        offset=offset,
                        af_dwell=af_dwell,
                        autofocus_kwargs=autofocus_kwargs,
                        center_defocus=running_df,
                        on_retry=lambda attempt, exc: run.log.retry(i, attempt, exc),
                    )
                    frame = reviewed.frame
                    review_attempts = reviewed.attempts
                    review_delta_m = reviewed.defocus_delta_m
                    if reviewed.refocused_defocus_m is not None:
                        running_df = reviewed.refocused_defocus_m
                    if running_df is not None and review_delta_m:
                        running_df = float(running_df) + review_delta_m
                    if reviewed.aborted:
                        result.aborted = True
                        if sink is not None and hasattr(sink, "mark_incomplete"):
                            sink.mark_incomplete()
                        break

                if isinstance(microscope, FocusControl):
                    try:
                        running_df = float(microscope.get_defocus())
                    except Exception:  # noqa: BLE001 — focus read optional
                        pass

                pos = microscope.get_stage_position()
                run.log.step(i, alpha_rad=float(pos.alpha))

                model.samples.append(
                    RecenterSample(
                        alpha_rad=float(pos.alpha),
                        x_m=float(pos.x),
                        y_m=float(pos.y),
                        defocus_m=running_df,
                    )
                )
                anchor = {
                    "anchor_index": int(i),
                    "alpha_rad": float(pos.alpha),
                    "stage_x_m": float(pos.x),
                    "stage_y_m": float(pos.y),
                    "stage_z_m": float(pos.z),
                    "defocus_m": None if running_df is None else float(running_df),
                    "measured_shift_m": (
                        None if measured is None
                        else [float(measured[0]), float(measured[1])]
                    ),
                    "correlated": correlated,
                    "review_attempts": int(review_attempts),
                    "review_defocus_delta_m": float(review_delta_m),
                }
                result.anchors.append(anchor)

                if live is not None:
                    live.update(
                        frame.image,
                        title=f"teach {i + 1}/{n}",
                        info=f"α={np.rad2deg(float(pos.alpha)):+.1f}°",
                    )

                step_metadata = acquisition_metadata(
                    microscope,
                    sample_id=sample_id,
                    note=note,
                    parameters={
                        "anchor_index": int(i),
                        "alpha_radians": float(pos.alpha),
                        "alpha_degrees": float(np.rad2deg(pos.alpha)),
                        "stage_x_m": float(pos.x),
                        "stage_y_m": float(pos.y),
                        "stage_z_m": float(pos.z),
                        "haadf_dwell_s": float(dwell),
                        "autofocus_dwell_s": float(af_dwell) if autofocus else None,
                        "defocus_m": None if running_df is None else float(running_df),
                        "measured_shift_m": anchor["measured_shift_m"],
                        "correlated": correlated,
                        "review_attempts": int(review_attempts),
                        "review_defocus_delta_m": float(review_delta_m),
                        "mode": "teach_pass",
                    },
                )

                print(
                    f"[teach {i + 1}/{n}] alpha={np.rad2deg(pos.alpha):+.2f} deg"
                    f"  x={pos.x * 1e9:+.0f} nm  y={pos.y * 1e9:+.0f} nm"
                    f"{'' if running_df is None else f'  df={running_df * 1e9:+.0f} nm'}"
                    f"{'' if correlated is not False else '  [uncorrelated]'}"
                )

                run_files.offer_preview(frame.image, frame.pixel_size_m)

                if sink is not None:
                    sink.append(
                        i,
                        {
                            "haadf": frame,
                            "metadata": step_metadata,
                            "_filename": (
                                f"teach_{i:03d}"
                                f"_alpha{np.rad2deg(pos.alpha):+06.2f}deg"
                            ),
                        },
                    )

                prev_frame = frame
                run.step_done()
                if on_anchor is not None:
                    on_anchor(i, n, float(pos.alpha), pos)

    if return_to_start and not result.aborted and result.anchors:
        home = float(result.anchors[0]["alpha_rad"])
        back = home - float(microscope.get_stage_position().alpha)
        if back != 0.0:
            microscope.move_stage_by(da=back, speed=tilt_speed)

    return model, result
