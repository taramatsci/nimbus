"""Point-by-point 4D-STEM: one survey, then a parked beam and a pattern per point.

The capture that follows the nanobeam alignment: the quasi-parallel probe is
parked on a grid over the survey field and the bottom camera (TVCAM_B on the
F200) records one diffraction pattern at each point. The result is a datacube
``(scan_rows, scan_cols, det_rows, det_cols)`` in the run's store, written
pattern by pattern so a run that stops keeps everything it took.

What keeps it honest:

- **One survey, then ``park_beam`` per point** -- no raster per point.
- **Size checked before the scan.** The first pattern sets the frame shape;
  the full cube's size is computed from it and refused above ``max_bytes``
  before any other point is taken. Bin or crop instead.
- **Camera protection.** Every pattern is checked for saturated pixels (the
  transmitted beam lands on the camera); above ``max_saturated_fraction`` the
  scan stops, keeping what it has.
- **Drift.** Every ``drift_every`` points the field is surveyed again and
  correlated with the first survey (``processing.drift``); positions are
  corrected only from a confident measurement, and every measurement is
  recorded, used or not.
- **A live check.** A virtual bright-field and dark-field image are built as
  patterns arrive (inside / outside the transmitted disc found on the first
  pattern), stored with the cube, and returned.
- **The HAADF is moved by nimbus** (user decision 2026-11-11): on the F200 the
  camera cannot see past an inserted HAADF, and a survey needs it in. So on an
  instrument with ``DetectorMechanics`` the HAADF goes in for every survey and
  out for the patterns, each move checked by read-back, logged with its reason
  and time in the archive, and the starting position restored at the end --
  on a stop too. ``move_haadf=False`` leaves it to the operator (and the
  camera then refuses while it is in).
- **Resume.** ``resume_from=<store>`` continues an interrupted scan in the same
  run directory: the done map says which points remain. Between the crash and
  the restart the specimen has moved, so a resumed scan surveys again and
  registers that survey against the ORIGINAL one before taking any pattern; if
  it cannot register confidently it refuses (``allow_unregistered_resume``
  overrides, and the archive says so). The seam is recorded in the archive.

Not done here: the dose per point (the probe current is not readable on the
F200) and the time per point on the real column (measure it on the first
run; it is recorded per point).

**On JEOL this hands over to ``lut_4dstem.run_lut_4dstem``** (user decision
2026-11-19): the beam is placed by the MDP lookup table, never through TEM
Center, because a parked beam there cannot be moved with the HAADF out. The
park_beam path below is for the other vendors.

Safety: this fires the bottom camera at every point. Run it with a scientist
present, as for every diffraction acquisition (SAFETY.md).
"""

from __future__ import annotations

import json

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ...metadata.sample import SampleSource
from ...metadata.snapshot import acquisition_metadata
from ...microscopes.capabilities import (
    BeamParker,
    DetectorMechanics,
    Diffractor,
    STEMImager,
)
from ...microscopes.geometry import pixel_to_beam_position_m
from ...microscopes.types import HAADFFrame
from ...nxem.datacube import DatacubeWriter
from ...processing.drift import ambiguity_warning, drift_record, measure_drift
from ...processing.probe_metrics import measure_disc
from ...runs import Sink, run_context
from ...runs.storage import archived_run
from ...runs.teardown import not_masking


class CameraProtectionStop(RuntimeError):
    """A pattern saturated the camera; the scan stopped, keeping what it had."""


class ResumeError(RuntimeError):
    """An interrupted scan cannot be continued safely as asked."""


@dataclass
class Pointwise4DResult:
    survey: HAADFFrame
    #: (scan_rows, scan_cols, det_rows, det_cols), as stored.
    cube_shape: tuple[int, ...]
    #: Which points hold a pattern.
    done: np.ndarray
    #: Planned positions plus drift correction, metres, (rows, cols, 2).
    positions_m: np.ndarray
    virtual_bf: np.ndarray
    virtual_df: np.ndarray
    #: One row per drift measurement: point index, d_row, d_col, confidence, used.
    drift_log: list[tuple[int, float, float, float, bool]] = field(default_factory=list)
    seconds_per_point: np.ndarray | None = None
    run_id: str | None = None
    #: Points taken by THIS call (a resumed call skips the done ones).
    points_taken: int = 0
    resumed: bool = False
    #: The run directory, when the run was archived (None with a caller's sink).
    directory: Path | None = None
    #: Why the scan stopped between points, or None when it ran to the end.
    stopped: str | None = None


def scan_grid_m(scan_shape: tuple[int, int], step_m: float,
                centre_m: tuple[float, float] = (0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """Beam positions along rows (x) and columns (y), centred on ``centre_m``."""
    rows, cols = (int(v) for v in scan_shape)
    xs = centre_m[0] + (np.arange(rows) - (rows - 1) / 2.0) * step_m
    ys = centre_m[1] + (np.arange(cols) - (cols - 1) / 2.0) * step_m
    return xs, ys


def scan_order(scan_shape: tuple[int, int], order: str = "serpentine") -> list[tuple[int, int]]:
    """Visiting order. Serpentine avoids a long flyback at the end of each row."""
    rows, cols = (int(v) for v in scan_shape)
    if order == "raster":
        return [(r, c) for r in range(rows) for c in range(cols)]
    if order == "serpentine":
        return [(r, c if r % 2 == 0 else cols - 1 - c) for r in range(rows) for c in range(cols)]
    raise ValueError(f"order must be 'serpentine' or 'raster', not {order!r}")


def _drift_m(drift, pixel_size_m: float, shape: tuple[int, int], rot90_k: int = 0
             ) -> tuple[float, float]:
    """A drift in displayed pixels -> beam metres, through the survey's rotation."""
    centre = (shape[0] // 2, shape[1] // 2)
    moved = (int(round(centre[0] + drift.d_row)), int(round(centre[1] + drift.d_col)))
    a = pixel_to_beam_position_m(centre, shape, pixel_size_m, rot90_k)
    b = pixel_to_beam_position_m(moved, shape, pixel_size_m, rot90_k)
    frac = (drift.d_row - round(drift.d_row), drift.d_col - round(drift.d_col))
    keep = 1 if rot90_k % 2 == 0 else 0
    return (b[0] - a[0] + frac[0] * pixel_size_m * keep,
            b[1] - a[1] + frac[1] * pixel_size_m * keep)


def _check_saturation(frame: np.ndarray, limit: float, index: int) -> None:
    if frame.dtype.kind not in "ui":
        return
    full = np.iinfo(frame.dtype).max
    fraction = float(np.mean(frame >= full))
    if fraction > limit:
        raise CameraProtectionStop(
            f"pattern {index}: {fraction:.2%} of the camera is saturated (limit "
            f"{limit:.2%}). Stopped to protect the camera; the points taken so far "
            "are kept. Shorten the exposure or reduce the beam current."
        )



#: Margin after each HAADF insert/retract, seconds. On the F200 (2026-11-16)
#: both calls block until the motion is done (~5 s each, read-back already
#: correct on return; operator's settle ~= call time), so this is a margin,
#: not the motion time.
HAADF_SETTLE_S = 0.5

class _HaadfPath:
    """Puts the HAADF where the next acquisition needs it, and back at the end."""

    def __init__(self, microscope: Any, *, enabled: bool, settle_s: float):
        self.microscope = microscope
        self.enabled = bool(enabled) and isinstance(microscope, DetectorMechanics)
        self.settle_s = float(settle_s)
        self.moves: list[tuple[str, str, float]] = []
        self.restore_tried = False
        self.left_out = False
        self.initially_inserted: bool | None = (
            bool(microscope.get_detector_inserted()) if self.enabled else None)

    def put(self, inserted: bool, why: str) -> None:
        if not self.enabled:
            return
        if bool(self.microscope.get_detector_inserted()) == inserted:
            return
        state = self.microscope.insert_detector() if inserted else self.microscope.retract_detector()
        if bool(state) != inserted:
            raise RuntimeError(
                f"asked the HAADF to go {'in' if inserted else 'out'} for {why}; it reports "
                f"{'in' if state else 'out'}. Stopped rather than acquire through it."
            )
        if self.settle_s:
            time.sleep(self.settle_s)
        self.moves.append((why, "in" if inserted else "out", time.time()))

    def restore(self) -> None:
        """Back to where it was found. Never raises: it runs on the failure path.

        Tried once: the scan and its caller both call this on the way out, and
        a failed attempt (a stopped server refuses the move) warned twice on
        2026-12-18. ``left_out`` says the HAADF was not put back.
        """
        if not self.enabled or self.initially_inserted is None or self.restore_tried:
            return
        self.restore_tried = True
        try:
            self.put(self.initially_inserted, "restore the starting position")
        except Exception as exc:  # noqa: BLE001
            import warnings

            from ...runs.errors import ServerStopped

            self.left_out = bool(self.initially_inserted)
            if isinstance(exc, ServerStopped):
                warnings.warn("the HAADF was not put back: the server is stopped and refuses "
                              "detector moves. Insert it by hand if you need it.",
                              RuntimeWarning, stacklevel=2)
            else:
                warnings.warn(f"could not put the HAADF back: {type(exc).__name__}: {exc}. "
                              "Check it at the console.", RuntimeWarning, stacklevel=2)


@dataclass
class _Scan:
    """Everything the point loop reads and writes; shared by fresh and resumed scans."""

    writer: DatacubeWriter
    xs: np.ndarray
    ys: np.ndarray
    reference: np.ndarray
    pixel_size_m: float
    rot90_k: int
    bf_disc: tuple[float, float, float]
    positions: np.ndarray
    seconds: np.ndarray
    vbf: np.ndarray
    vdf: np.ndarray
    drift_log: list[tuple[int, float, float, float, bool]]
    correction: tuple[float, float] = (0.0, 0.0)

    def bf_mask(self, shape: tuple[int, int]) -> np.ndarray:
        x, y, diameter = self.bf_disc
        yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
        return np.hypot(xx - x, yy - y) <= max(diameter / 2, 1.0) * 1.2

    def store(self, r: int, c: int, frame: np.ndarray, pos: tuple[float, float],
              dt: float, mask: np.ndarray) -> None:
        self.writer.write(r, c, frame)
        self.positions[r, c] = pos
        self.seconds[r, c] = dt
        total = float(frame.sum())
        self.vbf[r, c] = float(frame[mask].sum())
        self.vdf[r, c] = total - self.vbf[r, c]

    def save(self, haadf: _HaadfPath | None = None, **extra: Any) -> None:
        if haadf is not None and haadf.enabled:
            extra["haadf_moves"] = (np.array([[m[2], 1.0 if m[1] == "in" else 0.0]
                                              for m in haadf.moves]) if haadf.moves
                                    else np.zeros((0, 2)))
            extra["haadf_moves_columns"] = "unix_time, inserted (1) / retracted (0)"
            extra["haadf_move_reasons"] = [m[0] for m in haadf.moves] or ["none"]
            extra["haadf_initially_inserted"] = bool(haadf.initially_inserted)
        self.writer.add_metadata(
            positions_m=self.positions, seconds_per_point=self.seconds,
            virtual_bright_field=self.vbf, virtual_dark_field=self.vdf,
            drift_log=(np.array(self.drift_log, dtype=float) if self.drift_log
                       else np.zeros((0, 5))),
            drift_log_columns="point_index, d_row_px, d_col_px, confidence, used",
            bright_field_disc_px=list(self.bf_disc),
            reference_survey=self.reference,
            reference_survey_pixel_size_m=self.pixel_size_m,
            reference_survey_rot90_k=self.rot90_k,
            positions_note="planned grid plus the drift correction in force",
            **extra,
        )


def run_pointwise_4dstem(
    microscope: Any,
    *,
    sample_id: str,
    scan_shape: tuple[int, int],
    step_m: float,
    ed_exposure: float,
    survey_dwell: float,
    survey_shape: tuple[int, int] = (512, 512),
    centre_m: tuple[float, float] = (0.0, 0.0),
    ed_image_size: int | None = None,
    ed_binning: int | None = None,
    order: str = "serpentine",
    drift_every: int | None = None,
    drift_min_confidence: float = 0.5,
    max_saturated_fraction: float = 1e-4,
    max_bytes: float = 4e9,
    run_id: str | None = None,
    data_root: Any = None,
    sink: Sink | None = None,
    sample_source: SampleSource | None = None,
    elements: list[str] | str | None = None,
    note: str | None = None,
    resume_from: str | Path | None = None,
    allow_unregistered_resume: bool = False,
    move_haadf: bool = True,
    detector_settle_s: float = HAADF_SETTLE_S,
) -> Pointwise4DResult:
    if getattr(microscope, "VENDOR", None) == "jeol":
        # On JEOL the beam is placed by the MDP lookup table, always (user
        # decision 2026-11-19). Through TEM Center a parked beam cannot be
        # moved once the HAADF is out -- every scan setter is refused (F200,
        # 2026-11-16) -- so this path cannot run there. Same grid, same
        # archive layout, the LUT route's own checks; see ``lut_4dstem``.
        from ..lut_4dstem import run_lut_4dstem

        return run_lut_4dstem(
            microscope, sample_id=sample_id, scan_shape=scan_shape, step_m=step_m,
            centre_m=centre_m, ed_exposure=ed_exposure, survey_dwell=survey_dwell,
            survey_shape=survey_shape, ed_image_size=ed_image_size, ed_binning=ed_binning,
            order=order, drift_every=drift_every, drift_min_confidence=drift_min_confidence,
            max_saturated_fraction=max_saturated_fraction, max_bytes=max_bytes,
            run_id=run_id, data_root=data_root, sink=sink, sample_source=sample_source,
            elements=elements, note=note, resume_from=resume_from,
            allow_unregistered_resume=allow_unregistered_resume, move_haadf=move_haadf,
            detector_settle_s=detector_settle_s, routed_from="run_pointwise_4dstem",
        )
    for protocol, name in ((STEMImager, "STEMImager"), (BeamParker, "BeamParker"),
                           (Diffractor, "Diffractor")):
        if not isinstance(microscope, protocol):
            raise TypeError(f"point-by-point 4D-STEM needs a {name} microscope.")
    if drift_every is not None and drift_every < 1:
        raise ValueError("drift_every must be a positive number of points, or None")

    xs, ys = scan_grid_m(scan_shape, step_m, centre_m)
    points = scan_order(scan_shape, order)
    ed_kwargs: dict[str, Any] = {"exposure": ed_exposure}
    if ed_image_size is not None:
        ed_kwargs["image_size"] = ed_image_size
    if ed_binning is not None:
        ed_kwargs["binning"] = ed_binning

    stored_run_id = None
    if resume_from is not None:
        stored_run_id = _stored_run_id(resume_from)

    with archived_run("pointwise_4dstem", sample_id=sample_id,
                      run_id=stored_run_id or run_id, data_root=data_root, sink=sink,
                      resume_from=resume_from) as run_files:
        with run_context("pointwise_4dstem", sink=run_files.sink, run_id=run_files.run_id,
                         sample_id=sample_id, microscope=microscope) as run:
            haadf = _HaadfPath(microscope, enabled=move_haadf, settle_s=detector_settle_s)
            try:
                return _scan(microscope, run_files, run, haadf, xs, ys, points, ed_kwargs,
                             survey_dwell, survey_shape, max_bytes, max_saturated_fraction,
                             drift_every, drift_min_confidence, resume_from,
                             allow_unregistered_resume, sample_id, note, sample_source,
                             elements, {
                                 "scan_shape": list(scan_shape), "step_m": step_m,
                                 "centre_m": list(centre_m), "order": order,
                                 "ed_exposure_s": ed_exposure, "ed_image_size": ed_image_size,
                                 "ed_binning": ed_binning, "survey_dwell_s": survey_dwell,
                                 "survey_shape": list(survey_shape),
                                 "drift_every": drift_every,
                                 "drift_min_confidence": drift_min_confidence,
                                 "max_saturated_fraction": max_saturated_fraction,
                                 "move_haadf": bool(haadf.enabled),
                                 "detector_settle_s": detector_settle_s,
                             })
            finally:
                haadf.restore()


def _scan(microscope, run_files, run, haadf, xs, ys, points, ed_kwargs, survey_dwell,
          survey_shape, max_bytes, max_saturated_fraction, drift_every, drift_min_confidence,
          resume_from, allow_unregistered_resume, sample_id, note, sample_source, elements,
          parameters) -> Pointwise4DResult:
    haadf.put(True, "survey")
    survey = microscope.acquire_haadf(dwell=survey_dwell, shape=survey_shape)
    run_files.offer_preview(survey.image, survey.pixel_size_m)

    # The grid must lie inside the surveyed field: park_beam addresses it.
    half_x = survey_shape[0] * survey.pixel_size_m / 2
    half_y = survey_shape[1] * survey.pixel_size_m / 2
    if np.max(np.abs(xs)) > half_x or np.max(np.abs(ys)) > half_y:
        raise ValueError(
            f"the scan grid reaches {np.max(np.abs(xs)):.3g} x {np.max(np.abs(ys)):.3g} m "
            f"from the centre; the survey field is ±{half_x:.3g} x ±{half_y:.3g} m"
        )

    if resume_from is not None:
        scan, todo = _reopen(run_files.sink, xs, ys, points, survey,
                             drift_min_confidence, allow_unregistered_resume)
        haadf.put(False, "patterns")
        taken = 0
    else:
        haadf.put(False, "patterns")
        scan, todo = _start(microscope, run_files, xs, ys, points, survey, ed_kwargs,
                            max_bytes, max_saturated_fraction, sample_id, note,
                            sample_source, elements, run, parameters)
        taken = 1

    mask = scan.bf_mask(scan.writer.shape[2:])
    failure: BaseException | None = None
    try:
        for index, (r, c) in todo:
            # The watchdog's stop file (2026-12-01): end after the point in hand.
            if run.should_stop():
                break
            if drift_every and index % drift_every == 0:
                haadf.put(True, f"drift re-survey at point {index}")
                again = microscope.acquire_haadf(dwell=survey_dwell, shape=survey_shape)
                haadf.put(False, "patterns")
                drift = measure_drift(scan.reference, again.image)
                used = drift.confidence >= drift_min_confidence
                if used:
                    scan.correction = _drift_m(drift, scan.pixel_size_m,
                                               scan.reference.shape, scan.rot90_k)
                scan.drift_log.append((index, drift.d_row, drift.d_col,
                                       drift.confidence, used))
            target = (float(xs[r]) + scan.correction[0], float(ys[c]) + scan.correction[1])
            t0 = time.monotonic()
            microscope.park_beam(target)
            frame = np.asarray(microscope.acquire_ed(**ed_kwargs).image)
            _check_saturation(frame, max_saturated_fraction, index)
            scan.store(r, c, frame, target, time.monotonic() - t0, mask)
            taken += 1
            run.step_done()
    except BaseException as exc:
        failure = exc
        raise
    finally:
        # Whatever was taken is described, including on a stop, and the
        # HAADF is back where it was before the description is written.
        haadf.restore()
        with not_masking(failure, "describing the cube"):
            scan.save(haadf)

    return Pointwise4DResult(
        survey=survey, cube_shape=scan.writer.shape, done=scan.writer.done_mask(),
        positions_m=scan.positions, virtual_bf=scan.vbf, virtual_df=scan.vdf,
        drift_log=scan.drift_log, seconds_per_point=scan.seconds,
        run_id=run_files.run_id, points_taken=taken,
        resumed=resume_from is not None, stopped=run.stop_reason,
        directory=getattr(run_files, "directory", None),
    )


def _start(microscope, run_files, xs, ys, points, survey, ed_kwargs, max_bytes,
           max_saturated_fraction, sample_id, note, sample_source, elements, run,
           parameters) -> tuple[_Scan, list[tuple[int, tuple[int, int]]]]:
    """A fresh scan: first pattern, size check, cube, and that pattern stored."""
    r0, c0 = points[0]
    microscope.park_beam((float(xs[r0]), float(ys[c0])))
    t0 = time.monotonic()
    first = microscope.acquire_ed(**ed_kwargs)
    frame0 = np.asarray(first.image)
    cube_bytes = len(xs) * len(ys) * frame0.nbytes
    if cube_bytes > max_bytes:
        raise ValueError(
            f"this scan would store {cube_bytes / 1e9:.2f} GB "
            f"({len(xs)}x{len(ys)} patterns of {frame0.shape} {frame0.dtype}); "
            f"the limit is {max_bytes / 1e9:.2f} GB. Bin or crop the camera, or scan "
            "fewer points."
        )
    _check_saturation(frame0, max_saturated_fraction, 0)
    disc = measure_disc(frame0)

    metadata = acquisition_metadata(microscope, sample_id=sample_id, note=note,
                                    sample_source=sample_source, elements=elements,
                                    parameters=parameters)
    dtype = str(frame0.dtype) if frame0.dtype.kind in "ui" else "float32"
    writer = DatacubeWriter.create(run_files.sink, 0, metadata, scan_axes_m=(xs, ys),
                                   frame_shape=frame0.shape, dtype=dtype, survey=survey,
                                   detector_scale_inv_nm=getattr(first, "pixel_to_inv_nm", None))
    n_rows, n_cols = len(xs), len(ys)
    scan = _Scan(
        writer=writer, xs=xs, ys=ys, reference=np.asarray(survey.image, dtype=np.float32),
        pixel_size_m=float(survey.pixel_size_m), rot90_k=int(getattr(survey, "rot90_k", 0)),
        bf_disc=(float(disc.x), float(disc.y), float(disc.diameter_px)),
        positions=np.full((n_rows, n_cols, 2), np.nan), seconds=np.full((n_rows, n_cols), np.nan),
        vbf=np.zeros((n_rows, n_cols)), vdf=np.zeros((n_rows, n_cols)), drift_log=[],
    )
    scan.store(r0, c0, frame0, (float(xs[r0]), float(ys[c0])), time.monotonic() - t0,
               scan.bf_mask(frame0.shape))
    run.step_done()
    return scan, list(enumerate(points))[1:]


def _stored_run_id(store: str | Path) -> str:
    import zarr

    root = zarr.open_group(str(store), mode="r")
    run_id = root.attrs.get("run_id")
    if not run_id:
        raise ResumeError(f"{store} carries no run id; it is not a nimbus working store")
    return str(run_id)


def _reopen(sink, xs, ys, points, survey, drift_min_confidence, allow_unregistered
            ) -> tuple[_Scan, list[tuple[int, tuple[int, int]]]]:
    """An interrupted scan: the same grid, re-registered to the original survey."""
    try:
        writer = DatacubeWriter.reopen(sink, 0)
    except KeyError as exc:
        raise ResumeError("the store holds no 4D-STEM datacube to resume") from exc
    stored_xs, stored_ys = writer.read_axis("axis_m"), writer.read_axis("axis_k")
    if (stored_xs.shape != xs.shape or stored_ys.shape != ys.shape
            # Picometres, not np.allclose's default atol of 1e-8 -- that is
            # 10 nm here, and passed a 9 nm grid as the 10 nm one.
            or not np.allclose(stored_xs, xs, rtol=0, atol=1e-12)
            or not np.allclose(stored_ys, ys, rtol=0, atol=1e-12)):
        raise ResumeError(
            "the requested grid differs from the interrupted scan's; resume with the "
            "same scan_shape, step_m and centre_m"
        )
    done = writer.done_mask()
    if done.all():
        raise ResumeError("every point of this scan is already done; nothing to resume")

    meta = writer.read_metadata
    reference = meta("reference_survey")
    if reference is None:
        raise ResumeError("the interrupted scan stored no reference survey to register against")
    pixel = float(meta("reference_survey_pixel_size_m"))
    rot = int(meta("reference_survey_rot90_k") or 0)

    # Between the crash and now the specimen moved: register before any pattern.
    drift = measure_drift(reference, survey.image)
    registered = drift.confidence >= drift_min_confidence
    if not registered and not allow_unregistered:
        raise ResumeError(
            f"cannot register the new survey to the interrupted scan's (confidence "
            f"{drift.confidence:.2f} < {drift_min_confidence}): the remaining points would "
            "land somewhere unrecorded. Check the field, or pass "
            "allow_unregistered_resume=True to continue without a correction."
        )
    correction = _drift_m(drift, pixel, reference.shape, rot) if registered else (0.0, 0.0)
    warning = ambiguity_warning(drift, "resume")
    if warning:
        print(f"[WARN] {warning}", flush=True)

    log_rows = meta("drift_log")
    drift_log = [tuple(row) for row in np.asarray(log_rows).tolist()] if log_rows is not None \
        and np.size(log_rows) else []
    resume_index = next(i for i, p in enumerate(points) if not done[p])
    drift_log.append((resume_index, drift.d_row, drift.d_col, drift.confidence, registered))

    scan = _Scan(
        writer=writer, xs=xs, ys=ys, reference=np.asarray(reference, dtype=np.float32),
        pixel_size_m=pixel, rot90_k=rot,
        bf_disc=tuple(float(v) for v in meta("bright_field_disc_px")),
        positions=np.asarray(meta("positions_m"), dtype=float),
        seconds=np.asarray(meta("seconds_per_point"), dtype=float),
        vbf=np.asarray(meta("virtual_bright_field"), dtype=float),
        vdf=np.asarray(meta("virtual_dark_field"), dtype=float),
        drift_log=drift_log, correction=correction,
    )
    sink.record_discontinuity({
        "resumed": True,
        "resumed_at_point": int(resume_index),
        "points_done_before": int(done.sum()),
        "registered_to_original_survey": bool(registered),
        "registration_confidence": float(drift.confidence),
        "registration_json": json.dumps(drift_record(drift)),
        "registration_shift_px": [float(drift.d_row), float(drift.d_col)],
        "note": ("This scan was interrupted and resumed. Patterns before and after the "
                 "seam were taken in separate sessions; positions after it carry the "
                 "registration shift shown here."),
    })
    todo = [(i, p) for i, p in enumerate(points) if not done[p]]
    return scan, todo
