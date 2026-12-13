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
    the stage is unreliable but this gets us close), then measure the residual by
    adjacent-frame cross-correlation and null it with **beam shift** — the
    backlash-free fine corrector (calibrated 2x2, see :mod:`nimbus.procedures.beam_shift`).
    A two-stage variance **autofocus** runs every tilt.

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

from ...metadata.conventions import canonical_sample_id
from ...metadata.sample import SampleSource
from ...metadata.snapshot import acquisition_metadata
from ...microscopes.capabilities import (
    BeamShiftable,
    FocusControl,
    LiveScannable,
    STEMImager,
    Tiltable,
)
from ...microscopes.types import HAADFFrame, StagePosition
from ...runs import Sink, run_context, with_retries
from ...runs.storage import archived_run
from ...procedures.autofocus import AutofocusResult, autofocus_variance
from ...procedures.beam_shift import BeamShiftCalibration, null_residual
from ...procedures.live_view import LiveView
from ...procedures.stage_alignment import measure_actual_displacement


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
    #: Why the series stopped between steps, or None when it ran to the end.
    stopped: Optional[str] = None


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


def run_tracked_tilt_series(
    microscope,
    *,
    sample_id: str,
    note: str | None = None,
    sample_source: SampleSource | None = None,
    tilt_steps_rad: Sequence[float],
    calibration: Optional[BeamShiftCalibration] = None,
    model: Optional[RecenterModel] = None,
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
    #: Asked between steps; truthy ends the run after the step in hand, the
    #: ordinary way, marked incomplete (2026-12-01). The watchdog's stop file
    #: is honoured too, whether or not this is given.
    stop_requested: Optional[Callable[[], bool]] = None,
) -> TrackedSeriesResult:
    """Tracked tilt series: stage feed-forward + beam-shift residual + autofocus.

    Per tilt: tilt the stage; optionally feed-forward the stage toward the
    taught position (``model``); run two-stage variance autofocus
    (``autofocus``); measure the residual vs the previous frame and null it with
    beam shift (``calibration``), up to ``residual_iters`` times or until below
    ``residual_tol_m``; acquire + save the final frame with full bookkeeping.

    Degrades gracefully: without ``calibration`` no beam-shift correction is
    applied; without ``model`` no feed-forward; ``autofocus=True`` requires a
    ``FocusControl`` microscope (refused up front in ``_require``, like
    ``use_live_scan``); without ``autofocus`` focus is
    left alone. ``align_dwell`` (default = ``dwell``) sets the dwell for the
    residual-measurement frames — lower it to save dose. Warns when the beam
    shift magnitude (in image metres, via the calibration) exceeds
    ``beam_shift_warn_m`` — time for a manual stage re-center.
    """
    # Fail before the instrument is touched: a malformed join key found
    # after an hour-long acquisition is an hour wasted.
    # Normalised here, at the boundary, so everything downstream -- the run
    # directory, the catalog identifier, the archive -- sees one identity.
    # `AuTeTorpedos` and `autetorpedos` would otherwise be two specimens.
    sample_id = canonical_sample_id(sample_id)

    _require(microscope, use_live_scan, autofocus)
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
            microscope=microscope,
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

            run.add_stop(stop_requested)
            for i, delta in enumerate(tilt_steps_rad):
                if run.should_stop():
                    result.stopped = run.stop_reason
                    break
                if use_live_scan:
                    microscope.start_live_scan(live_dwell, shape, offset)
                if float(delta) != 0.0:
                    microscope.move_stage_by(da=float(delta), speed=tilt_speed)
                if settle_seconds > 0:
                    time.sleep(float(settle_seconds))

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

                # --- autofocus every tilt (centered on taught / running focus) -------
                af_result: Optional[AutofocusResult] = None
                if autofocus:
                    center_df = None
                    if model is not None:
                        center_df = model.predict_defocus(cum_alpha)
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

    return result
