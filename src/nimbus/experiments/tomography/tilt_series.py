"""HAADF tilt-series acquisition for tomography.

Ported from ``action/tomography_v1.ipynb`` with the manual ``input()``
checkpoint replaced by automated cross-correlation alignment via the
``stage_alignment`` workflow.

Flow per tilt step:
  1. Start live scan so the operator can watch the column.
  2. Tilt alpha by ``delta_alpha``, optionally with explicit ``speed``.
  3. Optionally wait ``settle_seconds`` for stage relaxation.
  4. Stop live scan.
  5. Acquire a HAADF frame.
  6. If ``align``: cross-correlate against a reference frame, issue
     corrective XY moves until residual < ``alignment_tolerance_m``.
  7. Save (HAADF only — EDS / ED are not part of standard tilt series).

Reference selection for alignment:

  - **Sliding reference (default)**: each step aligns against the
    *previous step's* frame. Drift accumulates across the series, which
    is what you want for tilt-by-tilt continuity.
  - **Zero-anchor (default on for the moment we return to α≈0)**: the
    very first frame whose cumulative α is within
    ``zero_anchor_tolerance_rad`` of zero is cached as an "anchor"
    frame. Whenever a later step's cumulative α returns to zero, it
    aligns against the anchor instead of the sliding reference. This
    keeps a tilt-series-and-back schedule (e.g. ``[0, 5, 5, ..., 5, -70]``)
    from accumulating drift on the return-to-zero step.

Set ``anchor_to_initial_zero=False`` to disable the zero-anchor and
always use the sliding reference.

⚠ Safety: the loop tilts the alpha axis cumulatively. If you give a
``tilt_steps`` list whose cumulative sum exceeds your holder's safe tilt
range, this will collide with the pole pieces. Validate ``np.cumsum(tilt_steps)``
before running and pick conservative ``speed`` values.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
from tqdm.auto import tqdm

from ...metadata.conventions import canonical_sample_id
from ...metadata.sample import SampleSource
from ...metadata.snapshot import acquisition_metadata
from ...microscopes.capabilities import (
    FocusControl,
    LiveScannable,
    STEMImager,
    Tiltable,
)
from ...microscopes.types import HAADFFrame, StagePosition
from ...runs import Sink, run_context, with_retries
from ...runs.storage import archived_run, warn_save_dir_deprecated
from ...runs.resume import discontinuity_record, read_resume_state
from ...procedures.stage_alignment import AlignmentResult, align_to_reference


@dataclass(slots=True)
class TiltAcquisition:
    tilt_index: int
    alpha_radians: float
    stage_position: StagePosition
    haadf: HAADFFrame
    alignment: Optional[AlignmentResult]


@dataclass(slots=True)
class TiltSeriesResult:
    tilt_steps_radians: tuple[float, ...]
    cumulative_alpha_radians: tuple[float, ...]
    acquisitions: list[TiltAcquisition] = field(default_factory=list)
    #: Why the series stopped between steps, or None when it ran to the end.
    stopped: Optional[str] = None


def _restore_for_resume(microscope, state, run, sink) -> None:
    """Put the instrument back where the interrupted run left it.

    Order matters. Position first, because alignment and focus are both
    meaningless at the wrong coordinate; then focus, because alignment
    cross-correlates images and a badly defocused one aligns poorly; then the
    discontinuity record, which states what actually happened rather than what
    was attempted.
    """
    restored_position = False
    restored_focus = False

    if state.stage_position:
        # Absolute, never by replaying the tilt schedule: the deltas are
        # relative, so replaying them from wherever the stage now sits
        # compounds exactly the error that caused the crash.
        current = microscope.get_stage_position()
        target = state.stage_position
        microscope.move_stage_by(
            dx=target.get("x", current.x) - current.x,
            dy=target.get("y", current.y) - current.y,
            dz=target.get("z", current.z) - current.z,
            da=target.get("alpha", current.alpha) - current.alpha,
            db=target.get("beta", current.beta) - current.beta,
        )
        restored_position = True
        run.log.resumed(state.completed_steps, restored_position=target)

    if state.defocus is not None and isinstance(microscope, FocusControl):
        try:
            microscope.set_defocus(state.defocus)
            restored_focus = True
        except NotImplementedError:
            # A vendor with only relative focus cannot be restored to an
            # absolute defocus. Expected rather than exceptional — JEOL's
            # GetDefocus returns an uncalibrated integer — so it is recorded
            # as a fact about the run instead of failing it.
            state.unrecoverable.append(
                "instrument has no absolute defocus; focus not restored"
            )

    record = discontinuity_record(
        state,
        restored_position=restored_position,
        restored_focus=restored_focus,
        # Alignment happens per step in the loop below, against the sliding
        # reference; the first resumed step realigns like any other.
        realigned=True,
    )
    if sink is not None and hasattr(sink, "record_discontinuity"):
        sink.record_discontinuity(record)


def run_tilt_series(
    microscope: STEMImager,  # also Tiltable; also LiveScannable if use_live_scan=True
    *,
    sample_id: str,
    note: str | None = None,
    sample_source: SampleSource | None = None,
    tilt_steps_radians: Sequence[float],
    haadf_dwell: float = 3e-6,
    shape: tuple[int, int] = (512, 512),
    offset: tuple[float, float] = (0.0, 0.0),
    use_live_scan: bool = True,
    live_dwell: float = 1.25e-7,
    settle_seconds: float = 0.0,
    tilt_speed: Optional[float] = None,
    align: bool = True,
    alignment_tolerance_m: float = 1e-8,
    alignment_max_corrections: int = 3,
    anchor_to_initial_zero: bool = True,
    zero_anchor_tolerance_rad: float = 5e-3,   # ~0.3 degrees
    save_dir: Optional[str] = None,
    data_root: Optional[str] = None,
    save_basename: str = "tilt",
    sink: Optional[Sink] = None,
    run_id: Optional[str] = None,
    resume_from: Optional[str] = None,
    #: Asked between steps; truthy ends the run after the step in hand, the
    #: ordinary way, marked incomplete (2026-12-01). The watchdog's stop file
    #: is honoured too, whether or not this is given.
    stop_requested: Optional[Callable[[], bool]] = None,
) -> TiltSeriesResult:
    """Walk a tilt schedule with optional live-scan + automated alignment.

    Parameters
    ----------
    tilt_steps_radians
        Deltas to apply to alpha at each step. Typically the first is 0
        (no tilt — capture reference) and subsequent steps are e.g.
        ``np.deg2rad(5)`` for a 5-degree-per-step series.
    use_live_scan
        Engages ``start_live_scan`` before each move so the operator sees
        what's happening, ``stop_live_scan`` before the still acquisition.
        Requires a ``LiveScannable`` microscope.
    align
        If True, run cross-correlation alignment after each tilt step.
        Reference: sliding (previous step), unless ``anchor_to_initial_zero``
        is True and the cumulative α has returned to ≈0. The first step
        has nothing to align against and is skipped.
    anchor_to_initial_zero
        If True (default), the first frame whose cumulative α is within
        ``zero_anchor_tolerance_rad`` of zero is cached as an "anchor".
        Subsequent steps whose cumulative α returns to ≈0 align against
        the anchor instead of the sliding reference. Disables: always
        use sliding reference.
    zero_anchor_tolerance_rad
        Angular tolerance for treating cumulative α as ≈0. ~0.3° default.
    """
    # Fail before the instrument is touched: a malformed join key found
    # after an hour-long acquisition is an hour wasted.
    # Normalised here, at the boundary, so everything downstream -- the run
    # directory, the catalog identifier, the archive -- sees one identity.
    # `AuTeTorpedos` and `autetorpedos` would otherwise be two specimens.
    sample_id = canonical_sample_id(sample_id)

    if save_dir is not None:
        warn_save_dir_deprecated("tilt_series")

    if not isinstance(microscope, Tiltable):
        raise TypeError("run_tilt_series requires a Tiltable microscope.")
    if use_live_scan and not isinstance(microscope, LiveScannable):
        raise TypeError("use_live_scan=True requires a LiveScannable microscope.")

    cumulative = tuple(float(x) for x in np.cumsum(tilt_steps_radians))
    result = TiltSeriesResult(
        tilt_steps_radians=tuple(float(s) for s in tilt_steps_radians),
        cumulative_alpha_radians=cumulative,
    )

    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)

    prev_frame: Optional[HAADFFrame] = None
    anchor_zero_frame: Optional[HAADFFrame] = None

    # --- resume -----------------------------------------------------------
    resume_state = None
    start_step = 0
    if resume_from is not None:
        resume_state = read_resume_state(resume_from)
        if not resume_state.resumable:
            raise ValueError(
                f"cannot resume from {resume_from}: "
                + (
                    "the run completed normally"
                    if resume_state.complete
                    else "no completed steps were found"
                )
                + ". Start a fresh run rather than resuming a store with "
                "nothing to continue."
            )
        start_step = resume_state.completed_steps
        run_id = run_id or resume_state.run_id

    # Snapshot once up front for the store's static half. Per-step snapshots
    # still happen in the loop; this is the session-invariant part the sink
    # writes at open(), and without it the store's entry is a shell.
    opening_snapshot = acquisition_metadata(
        microscope,
        sample_id=sample_id,
        note=note,
        sample_source=sample_source,
        parameters={"tilt_steps": len(tuple(tilt_steps_radians))},
    )

    with archived_run(
        "tilt_series",
        sample_id=sample_id,
        run_id=run_id,
        data_root=data_root,
        sink=sink,
        # A resumed run continues the directory it was interrupted in. Opening
        # a second one beside it would leave two half-archives of a single
        # acquisition, and the run id has to stay the same or the resumed steps
        # are attributed to a run that never happened.
        resume_from=resume_from,
    ) as run_files:
        sink = run_files.sink

        with run_context(
            "tilt_series",
            microscope=microscope,
            sink=sink,
            snapshot=opening_snapshot,
            run_id=run_files.run_id or run_id,
            sample_id=sample_id,
            steps=len(tuple(tilt_steps_radians)),
        ) as run:
            if use_live_scan:
                run.on_teardown(
                    "stop_live_scan",
                    lambda: microscope.stop_live_scan(),  # type: ignore[union-attr]
                )

            if resume_state is not None:
                _restore_for_resume(microscope, resume_state, run, sink)
            run.add_stop(stop_requested)

            for i, delta_alpha in enumerate(tqdm(tilt_steps_radians, desc="tilt steps")):
                # Steps already in the store are not re-acquired: the specimen has
                # had that dose once already, and on a beam-sensitive sample doing
                # it twice is a different experiment, not a slower one.
                if i < start_step:
                    continue
                if run.should_stop():
                    result.stopped = run.stop_reason
                    break
                if use_live_scan:
                    microscope.start_live_scan(live_dwell, shape, offset)  # type: ignore[union-attr]

                if delta_alpha != 0.0:
                    microscope.move_stage_by(da=float(delta_alpha), speed=tilt_speed)

                if settle_seconds > 0:
                    time.sleep(settle_seconds)

                if use_live_scan:
                    microscope.stop_live_scan()  # type: ignore[union-attr]

                # Retried on a transient failure: losing step 40 of a 60-step
                # series to a momentary detector dropout costs the whole series,
                # since the tilt schedule cannot be resumed mid-flight yet.
                # ``classify`` decides what counts as transient — a stage limiter
                # is not retried, because retrying drives further into the limit.
                frame = with_retries(
                    lambda: microscope.acquire_haadf(haadf_dwell, shape, offset),
                    on_retry=lambda attempt, exc: run.log.retry(i, attempt, exc),
                )
                cum_alpha = cumulative[i]
                run.log.step(i, alpha_rad=float(cum_alpha))

                alignment: Optional[AlignmentResult] = None
                if align and prev_frame is not None:
                    # Pick reference: anchor-to-zero when cumulative α is back
                    # at zero and an anchor frame is available; sliding otherwise.
                    use_anchor = (
                        anchor_to_initial_zero
                        and anchor_zero_frame is not None
                        and abs(cum_alpha) < zero_anchor_tolerance_rad
                    )
                    reference = anchor_zero_frame if use_anchor else prev_frame
                    alignment = align_to_reference(
                        microscope,
                        reference=reference,  # type: ignore[arg-type]
                        dwell=haadf_dwell,
                        shape=shape,
                        offset=offset,
                        tolerance_m=alignment_tolerance_m,
                        max_corrections=alignment_max_corrections,
                        speed=tilt_speed,
                    )
                    frame = alignment.final_frame

                # Cache the first frame at α≈0 as the anchor for later returns.
                if (
                    anchor_to_initial_zero
                    and anchor_zero_frame is None
                    and abs(cum_alpha) < zero_anchor_tolerance_rad
                ):
                    anchor_zero_frame = frame

                position = microscope.get_stage_position()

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
                        "tilt_index": i,
                        "alpha_radians": float(position.alpha),
                        "alpha_degrees": float(np.rad2deg(position.alpha)),
                        "stage_x_m": float(position.x),
                        "stage_y_m": float(position.y),
                        "stage_z_m": float(position.z),
                        "stage_beta_radians": float(position.beta),
                        "haadf_dwell_s": haadf_dwell,
                        "alignment_corrective_moves": (
                            alignment.corrective_moves if alignment is not None else None
                        ),
                        "alignment_residual_m": (
                            list(alignment.residual_shift_m) if alignment is not None else None
                        ),
                    },
                )

                acq = TiltAcquisition(
                    tilt_index=i,
                    alpha_radians=float(position.alpha),
                    stage_position=position,
                    haadf=frame,
                    alignment=alignment,
                )
                result.acquisitions.append(acq)
                prev_frame = frame

                # The sink is offered every step. Callers who pass none get the
                # inline save below exactly as before — the seam changes where
                # data *can* go, not where it currently does.
                # First tilt only: offer_preview keeps the first, so an
                # interrupted series still leaves a picture, and a resumed run
                # does not overwrite it with a later angle.
                run_files.offer_preview(frame.image, frame.pixel_size_m)

                if sink is not None:
                    sink.append(
                        i,
                        {
                            "haadf": frame,
                            "metadata": step_metadata,
                            "_filename": (
                                f"{save_basename}_{i:03d}"
                                f"_alpha{np.rad2deg(position.alpha):+06.2f}deg"
                            ),
                        },
                    )

                if save_dir is not None:
                    from ...datasave.save import save_quantem

                    save_quantem(
                        str(Path(save_dir) / f"{save_basename}_{i:03d}_alpha{np.rad2deg(position.alpha):+06.2f}deg.zip"),
                        haadf_image=frame.image,
                        pixel_to_m=frame.pixel_size_m,
                        metadata=step_metadata,
                        mode="o",
                    )

                run.step_done()

    return result
