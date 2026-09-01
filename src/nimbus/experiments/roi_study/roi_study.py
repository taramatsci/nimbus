from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ...metadata.conventions import validate_sample_id
from ...metadata.sample import SampleSource
from ...metadata.snapshot import acquisition_metadata
from ...microscopes.types import HAADFFrame
from ...runs import Sink, run_context
from ...runs.storage import archived_run


@dataclass(slots=True)
class RoiRecord:
    roi_index: int
    pixel_position: tuple[float, float]
    stage_target_m: tuple[float, float]
    run_id: Optional[str] = None
    skipped: bool = False
    scan_shape: Optional[tuple[int, int]] = None
    eds_dwell_s: Optional[float] = None
    frame_shape: Optional[tuple[int, int]] = None
    frame_pixel_size_m: Optional[float] = None
    stage_confirmed_m: Optional[tuple[float, float]] = None
    confirmed_mag: Optional[float] = None
    requested_mag: Optional[float] = None
    remembered_mag: Optional[float] = None
    mag_asked: bool = False
    confirmed_defocus_m: Optional[float] = None
    confirmed_beam_shift: Optional[tuple[float, float]] = None
    restored_mag: Optional[float] = None
    residual_before_m: Optional[tuple[float, float]] = None
    residual_after_m: Optional[tuple[float, float]] = None
    aligned: bool = False
    align_iters: int = 0
    align_frames: int = 0
    align_status: str = "skipped"


@dataclass(slots=True)
class RoiStudyManifest:
    run_id: str
    survey: HAADFFrame
    rois: list[RoiRecord] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def archive_roi_study(
    microscope: Any,
    *,
    sample_id: str,
    survey: HAADFFrame,
    rois: list[RoiRecord],
    note: str | None = None,
    sample_source: SampleSource | None = None,
    scan_shape: tuple[int, int] = (32, 32),
    eds_dwell: float = 1.0,
    reference_mag: Optional[float] = None,
    mag_mode: str = "ask_every",
    beam_calibrated: bool = False,
    beam_calibration: Optional[dict[str, float]] = None,
    survey_dwell_s: Optional[float] = None,
    survey_run_ids: Optional[list[str]] = None,
    locked_dwell_s: Optional[float] = None,
    aborted: bool = False,
    data_root: Optional[str] = None,
    save_basename: str = "roi_study",
    sink: Optional[Sink] = None,
    run_id: Optional[str] = None,
    elements: Optional[list[str]] = None,
) -> RoiStudyManifest:
    validate_sample_id(sample_id)

    with archived_run(
        "roi_study",
        sample_id=sample_id,
        run_id=run_id,
        data_root=data_root,
        sink=sink,
    ) as run_files:
        sink = run_files.sink

        with run_context(
            "roi_study",
            sink=sink,
            run_id=run_files.run_id,
            sample_id=sample_id,
            rois=len(rois),
        ) as run:
            run_files.offer_preview(survey.image, survey.pixel_size_m)

            study_metadata = acquisition_metadata(
                microscope,
                sample_id=sample_id,
                note=note,
                sample_source=sample_source,
                elements=elements,
                parameters={
                    "rois": len(rois),
                    "default_scan_shape": (
                        int(scan_shape[0]), int(scan_shape[1])
                    ),
                    "default_eds_dwell_s": float(eds_dwell),
                    **(
                        {}
                        if reference_mag is None
                        else {"reference_mag": float(reference_mag)}
                    ),
                    "aborted": bool(aborted),
                    "x_px": [float(roi.pixel_position[0]) for roi in rois],
                    "y_px": [float(roi.pixel_position[1]) for roi in rois],
                    "stage_target_x_m": [
                        float(roi.stage_target_m[0]) for roi in rois
                    ],
                    "stage_target_y_m": [
                        float(roi.stage_target_m[1]) for roi in rois
                    ],
                    "roi_run_ids": [roi.run_id for roi in rois],
                    "roi_skipped": [bool(roi.skipped) for roi in rois],
                    "mag_mode": str(mag_mode),
                    # What the batch dwell above actually is: a locked dwell is
                    # the survey's passes multiplied out, and the pass runs are
                    # named so the accumulated signal it was read off can be
                    # opened again.
                    "dwell_survey": survey_dwell_s is not None,
                    **(
                        {}
                        if survey_dwell_s is None
                        else {"survey_dwell_s": float(survey_dwell_s)}
                    ),
                    "survey_run_ids": list(survey_run_ids or ()),
                    **(
                        {}
                        if locked_dwell_s is None
                        else {"locked_eds_dwell_s": float(locked_dwell_s)}
                    ),
                    # The value Run-this-again feeds straight back as
                    # ``point_mag``: what the operator confirmed where a
                    # region was confirmed, else the value this run was
                    # handed, else null. A region skipped, stalled or never
                    # reached before an abort keeps the magnification it came
                    # in with rather than losing it.
                    "roi_mag": [
                        roi.confirmed_mag if roi.remembered_mag is None
                        else roi.remembered_mag
                        for roi in rois
                    ],
                    "roi_mag_asked": [bool(roi.mag_asked) for roi in rois],
                },
            )

            # The study-wide settings ride the survey record's point
            # collection because ``point`` is the only payload key that
            # reaches the store — the ``parameters=`` snapshot block is
            # never serialised by the NXem builder.
            study_record = {
                "n_rois": int(len(rois)),
                "default_scan_h": int(scan_shape[0]),
                "default_scan_w": int(scan_shape[1]),
                "default_eds_dwell_s": float(eds_dwell),
                "reference_mag_read": int(reference_mag is not None),
                "reference_mag": float(
                    0.0 if reference_mag is None else reference_mag
                ),
                "mag_mode": str(mag_mode),
                "beam_calibrated": int(bool(beam_calibrated)),
                "dwell_survey": int(survey_dwell_s is not None),
                "survey_dwell_s": float(survey_dwell_s or 0.0),
                "survey_passes": int(len(survey_run_ids or ())),
                # Space-joined, because the store takes scalars and a run id
                # never holds a space: the passes the locked dwell was read off
                # have to be openable from the study's own record.
                "survey_run_ids": " ".join(survey_run_ids or ()),
                "dwell_locked": int(locked_dwell_s is not None),
                "locked_eds_dwell_s": float(locked_dwell_s or 0.0),
                **{
                    str(key): float(value)
                    for key, value in (beam_calibration or {}).items()
                },
                "aborted": int(bool(aborted)),
            }
            if sink is not None:
                sink.append(
                    0,
                    {
                        "haadf": survey,
                        "point": study_record,
                        "metadata": study_metadata,
                        "_filename": f"{save_basename}_survey",
                    },
                )
            run.step_done()

            survey_shape = tuple(int(n) for n in survey.image.shape[:2])
            survey_pixel_size = float(getattr(survey, "pixel_size_m", 0.0) or 0.0)
            for i, roi in enumerate(rois):
                roi_shape = roi.scan_shape or scan_shape
                roi_frame = roi.frame_shape or survey_shape
                roi_record = {
                    "roi_index": int(roi.roi_index),
                    "x_px": float(roi.pixel_position[0]),
                    "y_px": float(roi.pixel_position[1]),
                    "stage_target_x_m": float(roi.stage_target_m[0]),
                    "stage_target_y_m": float(roi.stage_target_m[1]),
                    "run_id": roi.run_id or "",
                    # Flags plus 0.0 placeholders rather than None: the zarr
                    # field writer sends non-scalars through np.asarray and
                    # cannot store a null, so absence is encoded as a 0/1
                    # flag beside a zeroed value.
                    "skipped": int(bool(roi.skipped)),
                    "confirmed": int(roi.stage_confirmed_m is not None),
                    "stage_confirmed_x_m": float(
                        0.0 if roi.stage_confirmed_m is None
                        else roi.stage_confirmed_m[0]
                    ),
                    "stage_confirmed_y_m": float(
                        0.0 if roi.stage_confirmed_m is None
                        else roi.stage_confirmed_m[1]
                    ),
                    "confirmed_mag": float(roi.confirmed_mag or 0.0),
                    "requested_mag_read": int(roi.requested_mag is not None),
                    "requested_mag": float(roi.requested_mag or 0.0),
                    "remembered_mag_read": int(
                        roi.remembered_mag is not None
                        or roi.confirmed_mag is not None
                    ),
                    "remembered_mag": float(
                        (
                            roi.confirmed_mag if roi.remembered_mag is None
                            else roi.remembered_mag
                        ) or 0.0
                    ),
                    "mag_asked": int(bool(roi.mag_asked)),
                    "beam_shift_read": int(
                        roi.confirmed_beam_shift is not None
                    ),
                    "beam_shift_x": float(
                        0.0 if roi.confirmed_beam_shift is None
                        else roi.confirmed_beam_shift[0]
                    ),
                    "beam_shift_y": float(
                        0.0 if roi.confirmed_beam_shift is None
                        else roi.confirmed_beam_shift[1]
                    ),
                    "aligned": int(bool(roi.aligned)),
                    "align_iters": int(roi.align_iters),
                    "align_frames": int(roi.align_frames),
                    "align_status": roi.align_status or "skipped",
                    "residual_before_x_m": float(
                        0.0 if roi.residual_before_m is None
                        else roi.residual_before_m[0]
                    ),
                    "residual_before_y_m": float(
                        0.0 if roi.residual_before_m is None
                        else roi.residual_before_m[1]
                    ),
                    "residual_after_x_m": float(
                        0.0 if roi.residual_after_m is None
                        else roi.residual_after_m[0]
                    ),
                    "residual_after_y_m": float(
                        0.0 if roi.residual_after_m is None
                        else roi.residual_after_m[1]
                    ),
                    "restored": int(roi.restored_mag is not None),
                    "restored_mag": float(roi.restored_mag or 0.0),
                    "defocus_read": int(roi.confirmed_defocus_m is not None),
                    "confirmed_defocus_m": float(
                        roi.confirmed_defocus_m or 0.0
                    ),
                    "scan_h": int(roi_shape[0]),
                    "scan_w": int(roi_shape[1]),
                    "eds_dwell_s": float(
                        eds_dwell if roi.eds_dwell_s is None else roi.eds_dwell_s
                    ),
                    "frame_rows": int(roi_frame[0]),
                    "frame_cols": int(roi_frame[1]),
                    "frame_pixel_size_m": float(
                        survey_pixel_size
                        if roi.frame_pixel_size_m is None
                        else roi.frame_pixel_size_m
                    ),
                }
                if sink is not None:
                    sink.append(
                        i + 1,
                        {
                            "point": roi_record,
                            "metadata": study_metadata,
                            "_filename": f"{save_basename}_{i + 1:04d}",
                        },
                    )
                run.step_done()

    return RoiStudyManifest(
        run_id=run_files.run_id,
        survey=survey,
        rois=list(rois),
        metadata=study_metadata,
    )
