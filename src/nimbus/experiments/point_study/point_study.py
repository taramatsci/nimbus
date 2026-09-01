from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ...metadata.conventions import validate_sample_id
from ...metadata.sample import SampleSource
from ...metadata.snapshot import acquisition_metadata
from ...microscopes.capabilities import EDSSpectrometer, STEMImager
from ...microscopes.geometry import pixel_to_beam_position_m
from ...microscopes.types import EDSSpectrum, HAADFFrame
from ...runs import Sink, run_context
from ...runs.storage import archived_run


#: What a Themis point study has always sent, and still sends.
#:
#: Named rather than left as bare literals in the signature so that the next
#: reader finds out these are *measured* — they come from real sessions and are
#: written down in WORKFLOWS.md, which is why they survive a change that gave
#: every other path the instrument's own declared defaults. Whether Themis
#: should move to its declared dispersion index 14 is a question for the
#: instrument, answered on it.
THEMIS_MEASURED_DISPERSION_INDEX = 13
THEMIS_MEASURED_SPOT_SIZE = 3


@dataclass(slots=True)
class PointSpectrum:
    point_index: int
    pixel_position: tuple[int, int]
    beam_position_m: tuple[float, float]
    eds: EDSSpectrum
    #: The position as a fraction of the scan field, ``(x, y)`` in ``[-1, 1]``,
    #: when that is what the instrument was given. ``None`` on the metres path.
    beam_fraction: Optional[tuple[float, float]] = None


@dataclass(slots=True)
class PointStudyResult:
    survey: HAADFFrame
    points: list[PointSpectrum] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    aborted: bool = False


def run_point_study(
    microscope: STEMImager,
    *,
    sample_id: str,
    points_pixel: list[tuple[int, int]],
    #: One ``(x, y)`` in ``[-1, 1]`` per entry of ``points_pixel``, in the same
    #: order. Required on instruments whose EDS runs on a separate scan
    #: controller, which addresses the field as a fraction rather than in
    #: metres.
    #:
    #: **Ignored entirely elsewhere** — not recorded, not returned. A caller
    #: that computes fractions for every instrument it drives (the companion
    #: does; the click is the same click either way) leaves a metres run's
    #: result and archive exactly as they were before this parameter existed.
    #: Length is still checked against ``points_pixel`` on both paths, because
    #: a mismatch is a caller bug worth naming rather than a value to ignore.
    points_fraction: Optional[list[tuple[float, float]]] = None,
    note: str | None = None,
    sample_source: SampleSource | None = None,
    survey: Optional[HAADFFrame] = None,
    haadf_dwell: float = 3e-5,
    shape: tuple[int, int] = (512, 512),
    offset: tuple[float, float] = (0.0, 0.0),
    eds_dwell: float = 50.0,
    #: ``None`` resolves **differently on the two aiming paths**, deliberately.
    #:
    #: On the metres path it stays 13 / 3. Those are not arbitrary: they are
    #: the settings measured on Themis sessions and written down in
    #: WORKFLOWS.md, and moving that instrument to its declared 14 is a change
    #: to a working acquisition that belongs on the on-scope checklist, not in
    #: a targeting fix.
    #:
    #: On the external-scan path they are resolved from the instrument, because
    #: 13 is not a value a JEOL client will accept at all — it refuses a
    #: dispersion index it cannot apply rather than let the archive claim a
    #: setting the acquisition never used. There is no measured JEOL number to
    #: preserve here; that path had never run.
    dispersion_index: Optional[int] = None,
    spot_size: Optional[int] = None,
    data_root: Optional[str] = None,
    save_basename: str = "point_study",
    sink: Optional[Sink] = None,
    run_id: Optional[str] = None,
    elements: Optional[list[str]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    on_point: Optional[Callable[[int, int, tuple[int, int]], None]] = None,
) -> PointStudyResult:
    """One survey, one spectrum per point, one archived run.

    ``points_pixel`` are (y, x) pixel coordinates on the survey frame; each
    spectrum is archived with its point index, pixel and beam position so the
    study reads back as "these spectra, at these places on this image". Pass
    ``survey=`` to study points picked on an already-acquired frame (the
    companion does this — no second exposure); omit it to acquire one here.
    ``on_point(i, total, (y, x))`` fires as the beam reaches each point —
    the companion's audibility hook, same idea as the map's ``on_progress``.

    **On an external scan controller the beam is aimed by fraction, and each
    point pays for its own survey.** Pass ``points_fraction`` alongside
    ``points_pixel``; every point is then one ``acquire_eds_with_survey`` call,
    which rasters an MDP survey before it collects. That per-point survey is
    the mechanism's price, not an oversight — the controller will not collect
    without one — so a study of N points on such an instrument costs N surveys
    where the metres path costs one.

    **Both paths assume the survey the points were picked on and the field the
    spectrometer addresses cover the same area.** ``points_fraction`` is a
    fraction of the *picking* frame's field, sent to the controller as a
    fraction of *its* field; nothing here can check that those coincide.
    ``nimbus verify-targeting`` is the on-scope proof.
    """
    validate_sample_id(sample_id)

    points = [(int(y), int(x)) for y, x in points_pixel]
    if not points:
        raise ValueError(
            "a point study needs at least one point — an empty list would "
            "archive a run with a survey and no spectra."
        )
    if not isinstance(microscope, EDSSpectrometer):
        raise TypeError("a point study requires an EDSSpectrometer microscope.")

    external_scan = hasattr(microscope, "acquire_eds_with_survey")
    fractions: Optional[list[tuple[float, float]]] = None
    if points_fraction is not None:
        fractions = [(float(x), float(y)) for x, y in points_fraction]
        if len(fractions) != len(points):
            raise ValueError(
                f"points_fraction has {len(fractions)} entries and "
                f"points_pixel has {len(points)}. They are the same points in "
                "two representations, so a length mismatch means one point "
                "would be archived with another's pixel."
            )
    if external_scan and fractions is None:
        raise ValueError(
            "this instrument positions EDS through an external scan "
            "controller, which addresses the field as a fraction in "
            "[-1, 1] rather than in metres. Pass points_fraction=, one "
            "(x, y) per point. Metres cannot be converted here: the "
            "controller's pixel calibration is a separate, unmeasured "
            "quantity, and silently reusing the survey's metres would "
            "put every spectrum near the field centre."
        )

    # SCOPED TO THE PATH THAT NEEDED IT.
    #
    # The external-scan client refuses a dispersion index it cannot apply, so
    # 13 would stop a JEOL study before its first spectrum; there it asks the
    # instrument and the archive records what was used. The metres path keeps
    # 13 / 3 byte for byte — measured on Themis, recorded in WORKFLOWS.md, and
    # not something to change on the way past.
    if dispersion_index is None:
        dispersion_index = (
            getattr(microscope, "DEFAULT_DISPERSION_INDEX", None)
            if external_scan
            else THEMIS_MEASURED_DISPERSION_INDEX
        )
    if spot_size is None:
        spot_size = (
            getattr(microscope, "DEFAULT_STEM_SPOT_SIZE", None)
            if external_scan
            else THEMIS_MEASURED_SPOT_SIZE
        )

    total = len(points)
    acquire_survey = survey is None

    with archived_run(
        "point_study",
        sample_id=sample_id,
        run_id=run_id,
        data_root=data_root,
        sink=sink,
    ) as run_files:
        sink = run_files.sink

        with run_context(
            "point_study",
            sink=sink,
            run_id=run_files.run_id,
            sample_id=sample_id,
            points=total,
        ) as run:
            if survey is None:
                survey = microscope.acquire_haadf(haadf_dwell, shape, offset)
            run_files.offer_preview(survey.image, survey.pixel_size_m)

            survey_shape = tuple(int(n) for n in survey.image.shape[:2])
            # An MDP survey has no calibration yet, and the fraction path does
            # not need one. Metres are recorded as NaN there rather than
            # invented, so nothing reads a position that was never computed.
            pixel_size_m = (
                float(survey.pixel_size_m)
                if survey.pixel_size_m is not None
                else float("nan")
            )
            rot90_k = int(getattr(survey, "rot90_k", 0) or 0)

            survey_metadata = acquisition_metadata(
                microscope,
                sample_id=sample_id,
                note=note,
                sample_source=sample_source,
                elements=elements,
                parameters={
                    "haadf_dwell_s": haadf_dwell if acquire_survey else None,
                    "points": total,
                    "eds_dwell_s": eds_dwell,
                    "dispersion_index": dispersion_index,
                    "spot_size": spot_size,
                },
            )

            if sink is not None:
                sink.append(
                    0,
                    {
                        "haadf": survey,
                        "metadata": survey_metadata,
                        "_filename": f"{save_basename}_survey",
                    },
                )
            run.step_done()

            result = PointStudyResult(survey=survey, metadata=survey_metadata)

            for i, (y, x) in enumerate(points):
                if should_stop is not None and should_stop():
                    result.aborted = True
                    run_files.mark_incomplete()
                    break
                beam_x_m, beam_y_m = pixel_to_beam_position_m(
                    (y, x), survey_shape, pixel_size_m, rot90_k=rot90_k
                )
                # GATED ON THE PATH, NOT ON WHAT WAS SUPPLIED. The parameter
                # is documented as ignored where the instrument aims in
                # metres, and a fraction that leaked into the result or the
                # archive there would not be ignored — it would be an extra
                # column appearing in Themis runs on the strength of a caller
                # that passes fractions to every instrument it drives.
                fraction = fractions[i] if external_scan else None
                run.log.step(i, pixel=(y, x))

                if external_scan:
                    # One call per point, and it rasters its own survey first:
                    # the controller refuses to collect without one. The survey
                    # is discarded here — the study's survey is the frame the
                    # points were picked on, and swapping in a per-point image
                    # would leave the point list describing a different frame
                    # for every point.
                    eds, _point_survey = microscope.acquire_eds_with_survey(
                        fraction,
                        eds_dwell,
                        dispersion_index=dispersion_index,
                        spot_size=spot_size,
                        survey_shape=shape,
                        survey_dwell=haadf_dwell,
                    )
                else:
                    eds = microscope.acquire_eds(
                        beam_position=(beam_x_m, beam_y_m),
                        dwell=eds_dwell,
                        dispersion_index=dispersion_index,
                        spot_size=spot_size,
                    )

                point_metadata = acquisition_metadata(
                    microscope,
                    sample_id=sample_id,
                    note=note,
                    sample_source=sample_source,
                    elements=elements,
                    parameters={
                        "point_index": i,
                        "pixel_position": (y, x),
                        "beam_position_m": (beam_x_m, beam_y_m),
                        # Which one actually aimed the beam. Recording both
                        # without saying which was acted on leaves a reader to
                        # guess, and on the external-scan path beam_position_m
                        # is not what the instrument was given.
                        "beam_fraction": fraction,
                        "beam_positioned_by": (
                            "external_scan_controller" if external_scan
                            else "tem_raster"
                        ),
                        "eds_dwell_s": eds_dwell,
                        "dispersion_index": dispersion_index,
                        "spot_size": spot_size,
                    },
                )

                point: dict[str, Any] = {
                    "point_index": i,
                    "x_px": float(x),
                    "y_px": float(y),
                    "beam_x_m": beam_x_m,
                    "beam_y_m": beam_y_m,
                }
                if fraction is not None:
                    # Flat scalars, because the store takes scalars — and only
                    # on the path that used them, so a metres run's record is
                    # unchanged rather than carrying two empty columns.
                    point["beam_fraction_x"] = float(fraction[0])
                    point["beam_fraction_y"] = float(fraction[1])
                    point["positioned_by_external_scan"] = int(external_scan)

                if sink is not None:
                    sink.append(
                        i + 1,
                        {
                            "eds": eds,
                            "point": point,
                            "metadata": point_metadata,
                            "_filename": f"{save_basename}_{i:04d}",
                        },
                    )

                result.points.append(
                    PointSpectrum(
                        point_index=i,
                        pixel_position=(y, x),
                        beam_position_m=(beam_x_m, beam_y_m),
                        eds=eds,
                        beam_fraction=fraction,
                    )
                )
                run.step_done()

                if on_point is not None:
                    on_point(i + 1, total, (y, x))

    return result
