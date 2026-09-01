"""EDS-map experiment: acquire a hyperspectral spectrum image + companion HAADF.

Thin orchestrator over the two acquisition mechanisms (parallel to
``experiments/point_eds``):

  - ``method="rastered"`` → the client-side ``eds_map_scan`` workflow
    (mechanism A); works on any ``STEMImager + EDSSpectrometer``.
  - ``method="native"``   → the server-driven ``acquire_eds_map`` capability
    (mechanism B); requires an ``EDSMapper`` microscope.

Both produce the same :class:`EDSMap`. This wrapper picks the mechanism,
optionally persists the result, and is the recommended entry point.
"""

from __future__ import annotations

from typing import Callable, Optional

from ...metadata.conventions import validate_sample_id
from ...metadata.sample import SampleSource
from ...metadata.snapshot import acquisition_metadata
from ...microscopes.capabilities import BandedEDSMapper, EDSMapper, STEMImager
from ...microscopes.types import EDSMap
from ...runs import Sink, run_context
from ...runs.storage import archived_run, warn_save_dir_deprecated
from ...workflows.drift import DRIFT_BAND_TARGET_S, band_bounds
from ...workflows.eds_map_scan import eds_map_scan

#: Said wherever a drift-corrected map is described, until a scope session has
#: run one. Band cycling (an ``AcquireSet`` per band with ``ClearSeries``
#: between) and the beam shift's effect on subsequent TIA beam positions are
#: both argued for rather than measured.
DRIFT_UNVALIDATED_NOTE = "first hardware validation pending"

DRIFT_NEEDS_BANDS_REASON = (
    "drift correction needs a microscope that can acquire one row band at a "
    "time (acquire_eds_map_band, method='native'); this one acquires the whole "
    "grid in a single call, and there is no moment in it to correct anything"
)

#: Refused, not resolved in favour of one of them.
#:
#: A caller holding both an aim and a correction has asked for two things that
#: cannot both happen, and either silent answer is a lie: dropping the region
#: maps the middle of the field while the operator watches a box they drew,
#: and dropping the correction runs an uncorrected map labelled as corrected.
#: Named so the kernel can refuse with the experiment's own words instead of
#: quietly nulling one of them before the experiment ever sees the conflict.
REGION_WITH_DRIFT_REASON = (
    "a drawn map region and drift correction cannot be combined: a "
    "drift-corrected map is acquired band by band, and each band is a grid of "
    "its own rows — so the region a band needs is not the region the whole "
    "map was asked for. Banded regions are unimplemented rather than "
    "approximated. Turn off drift correction to map the drawn area, or accept "
    "a centred map by clearing the region."
)


def run_eds_map(
    microscope: STEMImager,  # also EDSSpectrometer (rastered) or EDSMapper (native)
    *,
    sample_id: str,
    note: str | None = None,
    sample_source: SampleSource | None = None,
    method: str = "rastered",
    scan_shape: tuple[int, int] = (32, 32),
    #: ``"rastered"`` only: seconds of EDS at each point of the client-side
    #: loop. **Rejected for ``"native"``** — see ``eds_dwell_per_pixel``.
    eds_dwell: Optional[float] = None,
    #: ``"native"`` only: seconds the beam rests on each pixel of the grid,
    #: once per sweep. This is the knob that sets count rate and beam damage,
    #: and it is the one every EDS mapping package asks the operator for.
    #:
    #: **MEASURED on the F200, 2026-08-25.** A map pixel costs its dwell plus
    #: about 0.35 s of beam placement, and FEMTUS counts a map's DwellTime in
    #: milliseconds — so 0.5 s here is what reached 13 of 64 pixels in 11 s,
    #: while 5 s reached none at all.
    #:
    #: **No default.** The useful range is a property of the spectrometer,
    #: and a value measured on one instrument is not a sensible default for
    #: another — this briefly defaulted to an F200 number, which the shared
    #: layer would have handed to a Thermo instrument as an override of TIA's
    #: own dwell.
    #:
    #: **No limit is imposed here.** Whether there is a ceiling, and where, is
    #: the instrument's own business and is enforced by its server — the
    #: JEM-F200 refuses above 0.09 s because FEMTUS accepts over-range values
    #: and then collects nothing, while TIA has no such restriction. Putting
    #: one vendor's limit in this shared layer would cap the other's hardware
    #: at a number that has nothing to do with it.
    #:
    #: For a native map this and ``eds_dwell`` mean the same thing, so either
    #: may be passed.
    eds_dwell_per_pixel: Optional[float] = None,
    #: ``"native"`` only: passes over the whole grid. Total collection is
    #: ``sweeps x pixels x eds_dwell_per_pixel``. More sweeps of a short dwell
    #: beat one long dwell — they spread drift across passes so a moving
    #: specimen blurs rather than smears, and the dwell has a hardware ceiling
    #: that a single long dwell runs into.
    #:
    #: **Defaults to one pass** because that is the only value every mapper
    #: supports: TIA's ``AcquireSet`` makes a single pass over its position
    #: collection and refuses more. A JEOL map usually wants tens — a 16x16 at
    #: 5 ms is 1.3 s of collection in one pass, which is not a spectrum.
    sweeps: int = 1,
    #: ``"native"`` only. ``"Sweep"`` repeats the grid ``sweeps`` times;
    #: ``"LiveTime"`` collects to a live-time target instead, in which case
    #: ``sweeps`` is that target and not a pass count.
    eds_collection_mode: str = "Sweep",
    #: JEOL ``"native"`` only. The EDS subsystem's own collection mode, which
    #: is a **different setting** from ``eds_collection_mode`` above. The
    #: vendor documents two members, both per scan point:
    #:
    #:   ``"LiveTime"`` — effective measurement time per scan point, corrected
    #:     for dead time. How long it takes to reach is set by the specimen
    #:     and the count rate, so a map's duration cannot be predicted.
    #:   ``"RealTime"`` — a fixed duration per point, and therefore the only
    #:     one whose cost is knowable in advance.
    #:
    #: ``None`` leaves the server's default (``"LiveTime"``, the only value
    #: yet observed to work). Untested on the F200 — a map that dwells far
    #: longer per pixel than requested is the reason this is exposed.
    eds_settings_mode: Optional[str] = None,
    #: JEOL ``"native"`` only. Seconds to wait before calling the acquisition
    #: stalled, **overriding the estimate derived from sweeps and dwell**.
    #:
    #: Exists because that estimate is a hypothesis about what a map costs,
    #: and a run bounded by it cannot be used to check it: two probe maps were
    #: cut off after ~12 s by the very per-point model they were meant to
    #: measure, and both returned an empty cube. Set this when the point of
    #: the run is to find out how long something takes.
    eds_timeout_s: Optional[float] = None,
    #: JEOL ``"native"`` only. ``(left, top, width, height)`` in the *raw* MDP
    #: survey's pixels — the part of the field the map covers.
    #:
    #: On that controller the region **is** the grid: FEMTUS collects one
    #: spectrum per region pixel, so ``(width, height)`` must equal
    #: ``(cols, rows)`` of ``scan_shape`` or the server refuses rather than
    #: reshaping a cube into a grid the data does not have. The region
    #: therefore chooses *where* the map sits in the field; ``scan_shape``
    #: chooses how much of the field it covers, at the survey's pixel pitch.
    #:
    #: ``None`` leaves the server to centre the grid in the survey.
    #:
    #: **Assumes the frame the region was drawn on and the controller's field
    #: cover the same area.** The region is computed from a picking frame and
    #: applied to the MDP's own survey; nothing here can check that the two
    #: coincide. ``nimbus verify-targeting`` is the on-scope proof.
    eds_map_region: Optional[tuple[int, int, int, int]] = None,
    haadf_dwell: float = 3e-5,
    haadf_shape: tuple[int, int] = (512, 512),
    offset: tuple[float, float] = (0.0, 0.0),
    dispersion_index: Optional[int] = None,
    spot_size: Optional[int] = None,
    save_dir: Optional[str] = None,
    data_root: Optional[str] = None,
    save_basename: str = "eds_map",
    sink: Optional[Sink] = None,
    run_id: Optional[str] = None,
    elements: Optional[list[str]] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
    drift_correct: bool = False,
    band_rows: Optional[int] = None,
    band_target_s: float = DRIFT_BAND_TARGET_S,
    on_band: Optional[Callable[[int, int, int], Optional[dict]]] = None,
    drift_summary: Optional[dict] = None,
) -> EDSMap:
    """Acquire an EDS map and optionally save it.

    Parameters
    ----------
    method
        ``"rastered"`` (mechanism A, client-side loop) or ``"native"``
        (mechanism B, one server-side ``AcquireSet``).
    scan_shape
        ``(rows, cols)`` of the spectrum image.
    eds_dwell
        ``"rastered"`` only. Seconds of EDS per point of the client-side loop.
    eds_dwell_per_pixel, sweeps, eds_collection_mode
        ``"native"`` only. The two numbers that determine a map, given
        explicitly rather than derived from a time budget. Predicted duration
        is ``sweeps x (sweep overhead + rows x cols x eds_dwell_per_pixel)``,
        which the server prints before it blocks.
    haadf_dwell, haadf_shape, offset, dispersion_index, spot_size
        Acquisition parameters forwarded to the chosen mechanism.
    save_dir
        If given, the map is written as a quantem Zarr archive at
        ``<save_dir>/<save_basename>.zip``.
    drift_correct
        Acquire the grid as a sequence of row bands (mechanism B only) and
        call ``on_band`` between them, so the caller can measure and correct
        the field's drift part-way through a map. Off by default, and untested
        on hardware — see :data:`DRIFT_UNVALIDATED_NOTE`.
    band_rows, band_target_s
        Band height, explicitly or as the duration one band should take.
    on_band
        ``on_band(index, row_start, row_end)`` after each band **except the
        last** — there is nothing after the final band to correct for. Whatever
        it returns is recorded in the run metadata; raising aborts the map with
        the bands so far still archived.
    drift_summary
        A dict the caller keeps filling in while the map runs — whatever it
        holds when the last band ends is recorded beside the per-band records.
        This is where the corrections' running total belongs: the beam shift a
        drift-corrected map ends at is not the one it started at, and nothing
        else in the archive would say so.

    Returns
    -------
    EDSMap with ``cube`` shaped ``(rows, cols, channels)`` and a companion
    HAADF.

    Notes
    -----
    **A time budget is the wrong abstraction for a map.** It was the only knob
    here, and the package chose both numbers that actually matter — a hardcoded
    5 ms per pixel and a sweep count obtained by dividing the budget by an
    estimated sweep cost. Neither was the operator's, and the estimate was
    wrong in a way that stopped maps part-way through. A point spectrum is
    genuinely a duration, so ``run_point_eds`` keeps ``eds_dwell``; a map is a
    dwell and a number of passes.
    """
    # Fail before the instrument is touched: a malformed join key found
    # after an hour-long acquisition is an hour wasted.
    validate_sample_id(sample_id)

    # Resolved FROM THE INSTRUMENT, not from a constant here. Passing None
    # down would let each client apply its own default, but then the archive
    # would record None where a number was used — and what was actually
    # applied is the thing a reader needs. Asking the microscope keeps the
    # vendor as the source and the record honest.
    if dispersion_index is None:
        dispersion_index = getattr(microscope, "DEFAULT_DISPERSION_INDEX", None)
    if spot_size is None:
        spot_size = getattr(microscope, "DEFAULT_STEM_SPOT_SIZE", None)

    # The mechanism is checked FIRST. Otherwise a bad method reports a missing
    # dwell, which sends the caller to fix the wrong argument.
    if method not in ("rastered", "native"):
        raise ValueError(
            f"method must be 'rastered' or 'native', got {method!r}"
        )

    # NO DEFAULT DWELL EXISTS ACROSS VENDORS, so there is not one here.
    #
    # This briefly defaulted to 0.05 s, which is an F200 number — the ceiling
    # on that spectrometer is 90 ms — and the shared experiment layer handed
    # it to every instrument. On TFS it would have overridden TIA's own dwell,
    # so a Thermo map would have acquired at a JEOL constant without saying
    # so. A dwell is a property of the spectrometer in front of you.
    #
    # ``eds_dwell`` is accepted for a native map because on TIA it already
    # means seconds per position: refusing it there would reject the vendor's
    # own correct usage. It is only on JEOL that the name used to mean a
    # budget, and that meaning is gone rather than reinterpreted.
    if method == "native":
        if eds_dwell_per_pixel is None:
            eds_dwell_per_pixel = eds_dwell
        elif eds_dwell is not None and eds_dwell != eds_dwell_per_pixel:
            raise TypeError(
                f"eds_dwell={eds_dwell!r} and eds_dwell_per_pixel="
                f"{eds_dwell_per_pixel!r} disagree, and for a native map they "
                "mean the same thing: seconds at each pixel. Pass one."
            )
        if eds_dwell_per_pixel is None:
            raise TypeError(
                "method='native' needs eds_dwell_per_pixel — seconds the beam "
                "rests on each pixel. There is no default: the useful range "
                "is set by the spectrometer, and a value measured on one "
                "instrument is not a sensible default for another. Any limit "
                "is the instrument's own and is enforced by its server, not "
                "here (for reference, the JEM-F200 refuses above 0.09 s)."
            )
        if eds_dwell_per_pixel <= 0:
            raise ValueError(
                f"eds_dwell_per_pixel must be positive, got {eds_dwell_per_pixel!r}"
            )
    elif eds_dwell is None:
        raise TypeError(
            "method='rastered' needs eds_dwell — seconds of EDS at each point "
            "of the loop. This silently defaulted to 1.0 s, which is a number "
            "with no instrument behind it."
        )
    if sweeps < 1:
        raise ValueError(f"sweeps must be at least 1, got {sweeps!r}")

    if eds_map_region is not None:
        if method != "native":
            raise ValueError(
                "eds_map_region is a native-mechanism parameter: the rastered "
                "loop places each point itself and has no region to send, so "
                "passing one would silently map the whole field anyway."
            )
        left, top, width, height = (int(v) for v in eds_map_region)
        if width <= 0 or height <= 0:
            raise ValueError(
                f"eds_map_region must have a positive size, got {eds_map_region!r}"
            )
        if (height, width) != (int(scan_shape[0]), int(scan_shape[1])):
            raise ValueError(
                f"eds_map_region is {width}x{height} pixels and scan_shape is "
                f"{int(scan_shape[1])}x{int(scan_shape[0])}. On a controller "
                "that collects one spectrum per region pixel these are the "
                "same number, and a disagreement means the cube would not "
                "have the shape it is about to be reshaped into."
            )
        if left < 0 or top < 0:
            raise ValueError(
                f"eds_map_region starts at ({left}, {top}), outside the survey"
            )
        if drift_correct:
            raise ValueError(REGION_WITH_DRIFT_REASON)
        eds_map_region = (left, top, width, height)

    # Checked after the mechanism and the dwell, so a caller who asked for
    # drift correction on the wrong mechanism is told about the mechanism
    # rather than about an argument they did get right.
    if drift_correct:
        if method != "native":
            raise ValueError(DRIFT_NEEDS_BANDS_REASON)
        if not isinstance(microscope, BandedEDSMapper):
            raise TypeError(DRIFT_NEEDS_BANDS_REASON)

    if save_dir is not None:
        warn_save_dir_deprecated("eds_map")

    bands: list[dict] = []
    failure: Optional[BaseException] = None

    with archived_run(
        "eds_map",
        sample_id=sample_id,
        run_id=run_id,
        data_root=data_root,
        sink=sink,
    ) as run_files:
        sink = run_files.sink

        with run_context(
            "eds_map",
            sink=sink,
            run_id=run_files.run_id,
            sample_id=sample_id,
        ) as run:
            if method == "rastered":
                eds_map = eds_map_scan(
                    microscope,
                    scan_shape=scan_shape,
                    eds_dwell=eds_dwell,
                    haadf_dwell=haadf_dwell,
                    haadf_shape=haadf_shape,
                    offset=offset,
                    dispersion_index=dispersion_index,
                    spot_size=spot_size,
                    on_progress=on_progress,
                )
            elif method == "native":
                if not isinstance(microscope, EDSMapper):
                    raise TypeError(
                        "method='native' requires an EDSMapper microscope "
                        "(acquire_eds_map)."
                    )
                # Forward EDS settings only when set; let the microscope apply its own
                # defaults otherwise (the protocol declares them with ``...`` stubs).
                eds_kwargs: dict = {}
                if dispersion_index is not None:
                    eds_kwargs["dispersion_index"] = dispersion_index
                if spot_size is not None:
                    eds_kwargs["spot_size"] = spot_size
                # ``collection_mode`` is FEMTUS's own vocabulary and is not in
                # the EDSMapper protocol, so it is forwarded only when the
                # caller asked for something other than the default. An
                # instrument that has never heard of it then raises TypeError
                # on an argument it does not take, which is the right outcome:
                # loud, at the point of asking, and naming the parameter.
                if eds_collection_mode != "Sweep":
                    eds_kwargs["collection_mode"] = eds_collection_mode
                # Also JEOL-only, and also absent from the protocol: it names
                # an enum in FEMTUS's EDS library. Forwarded only when asked
                # for, so a non-JEOL mapper raises on an argument it does not
                # take rather than being handed a vendor's vocabulary.
                if eds_settings_mode is not None:
                    eds_kwargs["settings_mode"] = eds_settings_mode
                if eds_timeout_s is not None:
                    eds_kwargs["timeout_s"] = eds_timeout_s
                # Also JEOL-only and also absent from the protocol. Forwarded
                # only when given, so a mapper that centres its own grid — TIA
                # does, and ignores any region — raises on an argument it does
                # not take rather than being told where to put a map it will
                # put in the middle regardless.
                if eds_map_region is not None:
                    eds_kwargs["region"] = eds_map_region
                # Seconds go down the wire and the server converts, because
                # what FEMTUS counts DwellTime in is contested (vendor says
                # microseconds, operator says milliseconds) and the constant
                # that decides it lives there. Converting here would put the
                # open question in two places.
                #
                # ``eds_dwell`` carries the resulting total so the archive
                # records a duration; it sizes nothing — the dwell and the
                # sweep count do.
                if drift_correct:
                    # Band by band, and the per-pixel dwell is what sizes a
                    # band: ``band_bounds`` costs a row at ``cols x dwell``.
                    # Sweeps are not forwarded — a band is one pass over its
                    # own rows, and the mapper is asked for it directly.
                    eds_map, failure = _banded_map(
                        microscope,
                        scan_shape=scan_shape,
                        eds_dwell=eds_dwell_per_pixel,
                        haadf_dwell=haadf_dwell,
                        haadf_shape=haadf_shape,
                        offset=offset,
                        band_rows=band_rows,
                        band_target_s=band_target_s,
                        on_band=on_band,
                        on_progress=on_progress,
                        bands=bands,
                        **eds_kwargs,
                    )
                else:
                    eds_map = microscope.acquire_eds_map(
                        scan_shape=scan_shape,
                        eds_dwell=(
                            sweeps
                            * scan_shape[0]
                            * scan_shape[1]
                            * eds_dwell_per_pixel
                        ),
                        haadf_dwell=haadf_dwell,
                        haadf_shape=haadf_shape,
                        offset=offset,
                        sweep_count=sweeps,
                        dwell_per_pixel=eds_dwell_per_pixel,
                        **eds_kwargs,
                    )
            else:
                raise ValueError(
                    f"method must be 'rastered' or 'native', got {method!r}"
                )

            # A MAP GETS A PREVIEW, WITH ITS REGION DRAWN ON IT.
            #
            # This experiment wrote no preview at all while every other one
            # did, so the only quick-look for a spectrum image was nothing —
            # and the question an operator has a month later is not what the
            # cube contains but which part of the specimen it came from. The
            # map preview puts the elemental picture beside the survey; the
            # plain survey, with the box on it, is offered as the fallback for
            # when a figure of the cube cannot be drawn.
            run_files.offer_map_preview(
                eds_map.haadf.image if eds_map.haadf is not None else None,
                eds_map.cube,
                eds_map.haadf.pixel_size_m if eds_map.haadf is not None else None,
            )
            survey = getattr(eds_map, "haadf", None)
            if survey is not None and getattr(survey, "image", None) is not None:
                run_files.offer_preview(
                    survey.image,
                    getattr(survey, "pixel_size_m", None),
                    region_px=getattr(eds_map, "region_px", None),
                )

            map_metadata = acquisition_metadata(
                microscope,
                sample_id=sample_id,
                note=note,
                sample_source=sample_source,
                elements=elements,
                parameters={
                    "method": method,
                    "scan_shape": eds_map.scan_shape,
                    # Asked for and read back. They differ when the server
                    # predates the region or clamped it, and the difference is
                    # the only sign that the map is not where it was sent.
                    "eds_map_region_requested": eds_map_region,
                    "eds_map_region_px": getattr(eds_map, "region_px", None),
                    "eds_dwell_s": eds_dwell,
                    "haadf_dwell_s": haadf_dwell,
                    "dispersion_index": dispersion_index,
                    "spot_size": spot_size,
                    "drift_correct": bool(drift_correct),
                    **(
                        {}
                        if not drift_correct
                        else {
                            # The reconstruction needs these: a corrected map's
                            # rows were taken at beam shifts that differ band by
                            # band, and nothing else in the archive says so.
                            "drift_bands": bands,
                            "drift_summary": dict(drift_summary or {}),
                            "drift_bands_planned": len(bands),
                            "drift_bands_acquired": sum(
                                1 for band in bands if band.get("acquired")
                            ),
                            "drift_validation": DRIFT_UNVALIDATED_NOTE,
                        }
                    ),
                },
            )

            if sink is not None:
                # One append, not one per scan position: the native mechanism is a
                # single server-side call that cannot be observed part-way, and the
                # rastered one is a whole cube by the time it returns. Phase 4's
                # streaming limitation starts here.
                sink.append(
                    0,
                    {
                        # The map carries its own survey frame and calibration, so
                        # the cube and its scale cannot be paired up wrongly here.
                        "eds_map": eds_map,
                        # Sent explicitly as well: build_nxem_tree writes the cube
                        # from ``eds_cube`` and the image from ``haadf``, and takes
                        # only calibration from the map's frame. Without this the
                        # survey image is used to scale the cube and then dropped,
                        # so the archive has a spectrum image and no picture of
                        # where it came from.
                        "haadf": eds_map.haadf,
                        "metadata": map_metadata,
                        "_filename": save_basename,
                    },
                )

            if save_dir is not None and eds_map.haadf is not None:
                from pathlib import Path

                from ...datasave.save import save_quantem

                Path(save_dir).mkdir(parents=True, exist_ok=True)
                save_quantem(
                    str(Path(save_dir) / f"{save_basename}.zip"),
                    haadf_image=eds_map.haadf.image,
                    pixel_to_m=eds_map.haadf.pixel_size_m,
                    eds_cube=eds_map.cube,
                    eds_cube_pixel_to_m=eds_map.haadf.pixel_size_m,
                    eds_cube_dispersion_ev=eds_map.dispersion_ev,
                    metadata=map_metadata,
                    mode="o",
                )

            run.step_done()

            if failure is not None:
                # Raised here rather than where the band failed so the bands
                # that did complete are in the archive first: a map that stops
                # half way is still half a map, and re-raising immediately
                # would have thrown it away. The run is marked incomplete on
                # the way out, which is what says the rest is missing.
                raise failure

    return eds_map


def _band_mismatch(band, start: int, end: int, cols: int, cube) -> Optional[str]:
    """Why this band cannot go into the cube, or ``None``.

    Everything the stitch would otherwise discover as a broadcast error: the
    band's own idea of which rows it holds, the shape of both of its arrays,
    and — once the first band has fixed them — the channel count and dtype the
    rest of the map is being built from.
    """
    import numpy as np

    height = end - start
    if (int(band.row_start), int(band.row_end)) != (start, end):
        return (
            f"came back labelled rows {int(band.row_start)}-"
            f"{int(band.row_end)}"
        )
    shape = tuple(int(n) for n in np.shape(band.cube))
    if len(shape) != 3 or shape[:2] != (height, cols):
        return f"is shaped {shape}, not ({height}, {cols}, channels)"
    positions = tuple(int(n) for n in np.shape(band.beam_positions_m))
    if positions != (height, cols, 2):
        return (
            f"carries beam positions shaped {positions}, not "
            f"({height}, {cols}, 2)"
        )
    if cube is not None:
        if shape[2] != int(cube.shape[2]):
            return (
                f"has {shape[2]} channels where the map's first band had "
                f"{int(cube.shape[2])}"
            )
        if np.asarray(band.cube).dtype != cube.dtype:
            return (
                f"is {np.asarray(band.cube).dtype} where the map's first band "
                f"was {cube.dtype}"
            )
    return None


def _banded_map(
    microscope,
    *,
    scan_shape: tuple[int, int],
    eds_dwell: float,
    haadf_dwell: float,
    haadf_shape: tuple[int, int],
    offset: tuple[float, float],
    band_rows: Optional[int],
    band_target_s: float,
    on_band: Optional[Callable[[int, int, int], Optional[dict]]],
    on_progress: Optional[Callable[[int, int], None]],
    bands: list[dict],
    **eds_kwargs,
) -> tuple[EDSMap, Optional[BaseException]]:
    """Acquire the grid band by band, stopping between bands for ``on_band``.

    Returns the map and the exception that stopped it, if one did — the rows
    of the bands that completed are kept and the rest stay zero, so an
    interrupted map archives what it acquired instead of nothing.
    """
    import numpy as np

    rows, cols = int(scan_shape[0]), int(scan_shape[1])
    plan = band_bounds(
        rows, cols, eds_dwell, band_rows=band_rows, target_s=band_target_s
    )
    bands.extend(
        {"index": i, "row_start": start, "row_end": end, "acquired": False}
        for i, (start, end) in enumerate(plan)
    )
    cube = None
    beam_positions = np.zeros((rows, cols, 2), dtype=float)
    haadf = None
    dispersion_ev, offset_ev = 0.0, 0.0
    failure: Optional[BaseException] = None

    for i, (start, end) in enumerate(plan):
        try:
            band = microscope.acquire_eds_map_band(
                scan_shape=scan_shape,
                eds_dwell=eds_dwell,
                haadf_dwell=haadf_dwell,
                haadf_shape=haadf_shape,
                row_start=start,
                row_end=end,
                offset=offset,
                with_haadf=haadf is None,
                **eds_kwargs,
            )
        except Exception as exc:  # noqa: BLE001 — re-raised after archiving
            failure = exc
            bands[i]["error"] = f"{type(exc).__name__}: {exc}"
            break
        # Checked here rather than at the assignment below: a band of the wrong
        # width or channel count raises inside the stitch, outside this loop's
        # deferred-failure path, and the bands already acquired go with it.
        wrong = _band_mismatch(band, start, end, cols, cube)
        if wrong is not None:
            failure = ValueError(
                f"band {i + 1} of {len(plan)} (rows {start}-{end}) {wrong} — "
                "the bands of one map cannot be stitched into one cube"
            )
            bands[i]["error"] = str(failure)
            break
        if cube is None:
            cube = np.zeros(
                (rows, cols, band.cube.shape[2]), dtype=band.cube.dtype
            )
            dispersion_ev = float(band.dispersion_ev)
            offset_ev = float(band.offset_ev)
        cube[start:end] = band.cube
        beam_positions[start:end] = band.beam_positions_m
        if haadf is None:
            haadf = band.haadf
        bands[i]["acquired"] = True
        if on_progress is not None:
            on_progress(end * cols, rows * cols)
        if i + 1 == len(plan) or on_band is None:
            continue
        try:
            record = on_band(i, start, end)
        except Exception as exc:  # noqa: BLE001 — re-raised after archiving
            failure = exc
            bands[i]["correction"] = {"status": "failed", "reason": str(exc)}
            break
        if record is not None:
            bands[i]["correction"] = record

    if cube is None:
        # Not one band came back, so there is no channel axis to size a cube
        # from — an empty map is the honest shape rather than a guessed one.
        cube = np.zeros((rows, cols, 0), dtype=float)

    return (
        EDSMap(
            cube=cube,
            dispersion_ev=dispersion_ev,
            offset_ev=offset_ev,
            haadf=haadf,
            beam_positions_m=beam_positions,
            scan_shape=(rows, cols),
        ),
        failure,
    )
