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

from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from ...metadata.conventions import canonical_sample_id
from ...metadata.sample import SampleSource
from ...metadata.snapshot import acquisition_metadata
from ...microscopes.capabilities import EDSMapper, STEMImager
from ...microscopes.types import EDSMap
from ...runs import Sink, run_context
from ...runs.storage import archived_run, warn_save_dir_deprecated
from ...procedures.eds_map_scan import eds_map_scan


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
    decisions: Sequence[Mapping[str, Any]] = (),
    #: Asked between pixels of a rastered map (a native map is one call and
    #: cannot be stopped part-way); truthy ends it after the pixel in hand,
    #: keeping the spectra taken, marked incomplete (2026-12-01). The
    #: watchdog's stop file is honoured too.
    stop_requested: Optional[Callable[[], bool]] = None,
) -> Optional[EDSMap]:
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
    # Normalised here, at the boundary, so everything downstream -- the run
    # directory, the catalog identifier, the archive -- sees one identity.
    # `AuTeTorpedos` and `autetorpedos` would otherwise be two specimens.
    sample_id = canonical_sample_id(sample_id)

    # **dispersion_index stays None unless the caller chose one.** This used to
    # resolve it from the client's DEFAULT_DISPERSION_INDEX so the archive would
    # record a number rather than None -- but the number recorded was one nobody
    # asked for, and applying it replaced the operator's detector setting. On
    # 2026-09-02, 2 eV/ch selected in TIA became index 14 ("5 eV/ch, 10.0 us")
    # and every peak landed at 2.5x its energy.
    #
    # The archive is no worse for it: dispersion_ev is READ BACK from the
    # detector after the acquisition, so it records what was actually used
    # whether or not anything was set. That is a better record than echoing a
    # requested index, which is the distinction the exposure ladder taught.
    #
    # **spot_size stays None too, and this one had teeth.**
    #
    # It resolved DEFAULT_STEM_SPOT_SIZE and handed the result to BOTH
    # modalities. TFS declares two: DEFAULT_STEM_SPOT_SIZE = 3 for imaging and
    # spectroscopy, DEFAULT_ED_SPOT_SIZE = 9 for diffraction. So every
    # diffraction acquisition ran at the STEM value and the ED one was
    # unreachable through this path.
    #
    # On FEI a LOWER spot number is MORE probe current, so 3 puts considerably
    # more beam on the camera than 9 -- and the ED default exists precisely to
    # keep it off. A shared-layer default was removing a vendor's safety margin
    # on the modality documented as needing a scientist beside the column.
    #
    # None now reaches each client method, which resolves the default for its
    # own modality: acquire_eds -> STEM, acquire_ed -> ED.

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

    if save_dir is not None:
        warn_save_dir_deprecated("eds_map")

    with archived_run(
        "eds_map",
        sample_id=sample_id,
        run_id=run_id,
        data_root=data_root,
        sink=sink,
        decisions=decisions,
    ) as run_files:
        sink = run_files.sink

        with run_context(
            "eds_map",
            microscope=microscope,
            sink=sink,
            run_id=run_files.run_id,
            sample_id=sample_id,
        ) as run:
            run.add_stop(stop_requested)

            def _archive_map(eds_map, partial: bool = False) -> None:
                """Preview, metadata and the one append; for a partial map too."""
                # A MAP GETS A PREVIEW, WITH ITS REGION DRAWN ON IT.
                #
                # This experiment wrote no preview at all while every other one
                # did, so the only quick-look for a spectrum image was nothing —
                # and the question an operator has a month later is not what the
                # cube contains but which part of the specimen it came from. The
                # survey answers that only once the box is on it.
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
                        "eds_dwell_s": eds_dwell,
                        "haadf_dwell_s": haadf_dwell,
                        "dispersion_index": dispersion_index,
                        "spot_size": spot_size,
                        # A partial map: how many pixels hold a spectrum (the
                        # rest are NaN). Absent from a finished map.
                        **({"pixels_acquired": int(
                            (~np.isnan(eds_map.cube)).all(axis=2).sum())}
                           if partial else {}),
                    },
                )

                if sink is not None:
                    # One append, not one per scan position: the native mechanism is a
                    # single server-side call that cannot be observed part-way, and the
                    # rastered one is a whole cube by the time it returns (or the
                    # part taken before a fault, unacquired pixels NaN). Phase 4's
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

                if save_dir is not None:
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

            if method == "rastered":
                try:
                    eds_map = eds_map_scan(
                        microscope,
                        scan_shape=scan_shape,
                        eds_dwell=eds_dwell,
                        haadf_dwell=haadf_dwell,
                        haadf_shape=haadf_shape,
                        offset=offset,
                        dispersion_index=dispersion_index,
                        spot_size=spot_size,
                        should_stop=run.should_stop,
                    )
                except BaseException as exc:
                    # The spectra taken before the fault are archived, unacquired
                    # pixels NaN, and the run is marked incomplete by run_context
                    # (H-5, 2026-11-30). A failure to archive them warns: the
                    # fault that stopped the map is what is raised.
                    partial = getattr(exc, "partial_eds_map", None)
                    if partial is not None:
                        try:
                            _archive_map(partial, partial=True)
                        except Exception as archive_exc:  # noqa: BLE001
                            import warnings

                            warnings.warn(
                                f"the map failed ({type(exc).__name__}: {exc}) and "
                                "archiving its partial spectra failed too: "
                                f"{type(archive_exc).__name__}: {archive_exc}",
                                RuntimeWarning, stacklevel=2)
                    raise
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
                # Seconds go down the wire and the server converts, because
                # what FEMTUS counts DwellTime in is contested (vendor says
                # microseconds, operator says milliseconds) and the constant
                # that decides it lives there. Converting here would put the
                # open question in two places.
                #
                # ``eds_dwell`` carries the resulting total so the archive
                # records a duration; it sizes nothing — the dwell and the
                # sweep count do.
                eds_map = microscope.acquire_eds_map(
                    scan_shape=scan_shape,
                    eds_dwell=(
                        sweeps * scan_shape[0] * scan_shape[1] * eds_dwell_per_pixel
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

            if eds_map is None:
                # Stopped before the first spectrum: nothing to archive.
                return None
            _archive_map(eds_map, partial=run.stop_reason is not None)
            run.step_done()

    return eds_map
