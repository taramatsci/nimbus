"""Single-position acquisition: HAADF, EDS and diffraction at one beam position.

Three entry points over one implementation:

    run_point_eds         HAADF + EDS          no camera
    run_point_ed          HAADF + diffraction  ⚠ fires the camera
    run_point_multimodal  all three            ⚠ fires the camera

**Named separately because the names have to mean what they say.**
``run_point_eds`` used to carry a ``run_ed`` flag, and a function named for
X-ray spectroscopy that can fire the diffraction camera is a surprise in the
one place surprises are expensive.

The combined form keeps a name of its own rather than being dropped: the beam
is parked once, so a spectrum and a pattern from ``run_point_multimodal``
describe the same spot. Two separate calls park twice, and specimen drift
decides how far apart they land.

Capability-bound; works on any instrument satisfying ``STEMImager`` plus
``EDSSpectrometer`` or ``Diffractor`` as the modality requires.

⚠ Safety: diffraction involves a camera. Per the user testing log, do not run
it unsupervised — operate with a scientist nearby for holder / camera-protector
safety.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from ...metadata.conventions import canonical_sample_id
from ...metadata.sample import SampleSource
from ...metadata.snapshot import acquisition_metadata
from ...microscopes.capabilities import (
    Diffractor,
    EDSSpectrometer,
    STEMImager,
)
from ...microscopes.types import (
    DiffractionFrame,
    EDSSpectrum,
    HAADFFrame,
)
from ...runs import Sink, run_context
from ...runs.storage import archived_run, warn_save_dir_deprecated


@dataclass(slots=True)
class PointEDSResult:
    haadf: HAADFFrame
    eds: Optional[EDSSpectrum]
    ed: Optional[DiffractionFrame]
    beam_position_m: tuple[float, float]
    metadata: dict


def _run_point(
    microscope: STEMImager,  # also requires EDSSpectrometer for run_eds, Diffractor for run_ed
    *,
    sample_id: str,
    note: str | None = None,
    sample_source: SampleSource | None = None,
    beam_position_m: tuple[float, float],
    #: Position as a fraction of the scan field, (x, y) in [-1, 1]. Required on
    #: instruments whose EDS runs on a separate scan controller, which addresses
    #: the field as a fraction rather than in metres.
    beam_fraction: tuple[float, float] | None = None,
    haadf_dwell: float = 3e-5,
    shape: tuple[int, int] = (512, 512),
    offset: tuple[float, float] = (0.0, 0.0),
    run_eds: bool = True,
    #: **No default.** How long an EDS spectrum needs is set by the count
    #: rate, which is a property of this spectrometer, this beam current and
    #: this specimen — not something that can be written down here for every
    #: instrument. Required whenever ``run_eds`` is on.
    eds_dwell: Optional[float] = None,
    #: FEMTUS collection mode: "Sweep" repeats the region ``eds_sweep_count``
    #: times, "Endless" runs until stopped. The right choice differs between a
    #: point and a map, so it is the caller's.
    eds_collection_mode: str = "Sweep",
    eds_sweep_count: int = 1,
    #: FEMTUS DwellTime sent verbatim, bypassing the conversion from seconds.
    #: For settling the contested unit on the instrument.
    eds_dwell_time_raw: Optional[int] = None,
    #: **Defer to the instrument.** ``None`` lets each client resolve its own
    #: ``DEFAULT_DISPERSION_INDEX`` — 0 on JEOL, 14 on TFS. This was hardcoded
    #: to 13, which is neither: a shared-layer constant was overriding both
    #: vendors' declared defaults with a number belonging to no instrument.
    dispersion_index: Optional[int] = None,
    #: ``None`` defers to the instrument's ``DEFAULT_STEM_SPOT_SIZE``. Both
    #: vendors currently declare 3, which is exactly why hardcoding it here
    #: was easy to miss — it would have silently diverged the moment one
    #: changed.
    spot_size: Optional[int] = None,
    run_ed: bool = False,
    ed_exposure: float = 0.5,
    ed_image_size: int = 2,
    ed_binning: int = 2,
    save_dir: Optional[str] = None,
    data_root: Optional[str] = None,
    save_basename: str = "point_eds",
    sink: Optional[Sink] = None,
    run_id: Optional[str] = None,
    elements: Optional[list[str]] = None,
    decisions: Sequence[Mapping[str, Any]] = (),
    settle_s: float = 0.0,
    extra_parameters: Optional[dict] = None,
) -> PointEDSResult:
    """The shared core. Callers use the three named entry points below.

    Kept as one implementation because **the beam is parked once**: HAADF,
    EDS and ED all come from that parking, so a caller wanting two of them at
    the same place gets the same place. Two separate calls would park twice,
    and specimen drift between them is exactly what makes a spectrum and a
    pattern stop describing one spot.

    Workflow:
      1. Acquire a HAADF survey, parking the beam at ``beam_position_m``.
      2. If ``run_eds``: wait ``settle_s`` after the parking, then acquire
         EDS at that beam position.
      3. If ``run_ed``: acquire an electron diffraction pattern.

    Returns a ``PointEDSResult`` with whichever modalities were acquired.

    If ``save_dir`` is given, the result is written as a quantem Zarr
    archive at ``<save_dir>/<save_basename>.zip``.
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
    # Resolved PER MODALITY here rather than passed down as None, so the
    # archive still records the number that was applied. A parameters block
    # saying None where 9 was used is honest about the request and useless
    # about the experiment.
    eds_spot_size = spot_size
    if eds_spot_size is None:
        eds_spot_size = getattr(microscope, "DEFAULT_STEM_SPOT_SIZE", None)
    ed_spot_size = spot_size
    if ed_spot_size is None:
        ed_spot_size = getattr(microscope, "DEFAULT_ED_SPOT_SIZE", None)

    if run_eds and eds_dwell is None:
        if eds_dwell_time_raw is None:
            raise TypeError(
                "point EDS needs eds_dwell — seconds of EDS collection. "
                "There is no default: how long a spectrum needs is set by the "
                "count rate, which belongs to the spectrometer, the beam "
                "current and the specimen, and a duration that suits one "
                "instrument is not a sensible default for another. Pass "
                "eds_dwell_time_raw with eds_sweep_count instead to specify "
                "the acquisition exactly rather than as a duration."
            )
        # A verbatim dwell and an explicit sweep count already determine the
        # acquisition, so there is no budget to divide up. Zero rather than
        # None: it is passed on as a duration and means "not sized by time".
        eds_dwell = 0.0

    if save_dir is not None:
        warn_save_dir_deprecated("point_eds")
    if settle_s < 0:
        raise ValueError(f"settle_s must be >= 0, got {settle_s}")
    # The caller's decisions (a workflow's choice of this point), archived as
    # given so the session can be replayed from the archive. Checked here,
    # before the column is touched.
    caller = None
    if extra_parameters is not None:
        import json
        caller = json.loads(json.dumps(extra_parameters))

    with archived_run(
        "point_eds",
        sample_id=sample_id,
        run_id=run_id,
        data_root=data_root,
        sink=sink,
        decisions=decisions,
    ) as run_files:
        sink = run_files.sink

        with run_context(
            "point_eds",
            microscope=microscope,
            sink=sink,
            run_id=run_files.run_id,
            sample_id=sample_id,
        ) as run:
            eds: Optional[EDSSpectrum] = None
            haadf = None

            # An instrument whose EDS runs on a separate scan controller
            # acquires its own survey and positions within it, so the image and
            # the spectrum come from one call. On JEOL the MDP owns the beam for
            # the whole sequence, and taking a TEM-side HAADF alongside is two
            # controllers driving one beam — the state that hung an acquisition
            # on 2026-08-19.
            external_scan = run_eds and hasattr(microscope, "acquire_eds_with_survey")

            if external_scan:
                # The external controller parks and collects in one call, so
                # there is no gap to settle in; settle_s is not applied here.
                if beam_fraction is None:
                    raise ValueError(
                        "this instrument positions EDS through an external scan "
                        "controller, which addresses the field as a fraction in "
                        "[-1, 1] rather than in metres. Pass beam_fraction=. "
                        "Metres cannot be converted here: the controller's pixel "
                        "calibration is a separate, unmeasured quantity, and "
                        "silently reusing beam_position_m would put every "
                        "spectrum near the field centre."
                    )
                eds, haadf = microscope.acquire_eds_with_survey(
                    beam_fraction,
                    eds_dwell,
                    dispersion_index=dispersion_index,
                    spot_size=eds_spot_size,
                    survey_shape=shape,
                    survey_dwell=haadf_dwell,
                    collection_mode=eds_collection_mode,
                    sweep_count=eds_sweep_count,
                    dwell_time_raw=eds_dwell_time_raw,
                )
            else:
                haadf = microscope.acquire_haadf(
                    dwell=haadf_dwell,
                    shape=shape,
                    offset=offset,
                    park_beam_at=beam_position_m,
                )
                if run_eds:
                    if not isinstance(microscope, EDSSpectrometer):
                        raise TypeError(
                            "run_eds=True requires an EDSSpectrometer microscope."
                        )
                    if settle_s > 0:
                        import time
                        time.sleep(float(settle_s))
                    eds = microscope.acquire_eds(
                        beam_position=beam_position_m,
                        dwell=eds_dwell,
                        dispersion_index=dispersion_index,
                        spot_size=eds_spot_size,
                    )

            # The survey, as a quick-look image. Without one, "is the frame
            # black?" can only be answered by opening HDF5 — which is how a
            # black survey went unnoticed through several on-scope attempts.
            if haadf is not None:
                # Mark where the beam actually went. The survey alone says
                # which area was looked at; the crosshair says which point the
                # spectrum belongs to, and only one of those is recoverable
                # afterwards.
                #
                # ``beam_fraction`` is the position as sent, so the marker
                # follows the same number the instrument was given rather than
                # a second calculation that could drift from it.
                point_px = None
                if beam_fraction is not None:
                    from ...microscopes.geometry import normalised_to_pixel

                    point_px = normalised_to_pixel(
                        beam_fraction,
                        haadf.image.shape,
                        getattr(haadf, "rot90_k", 0),
                    )
                run_files.offer_preview(
                    haadf.image, haadf.pixel_size_m, point_px=point_px
                )

            ed: Optional[DiffractionFrame] = None
            if run_ed:
                if not isinstance(microscope, Diffractor):
                    raise TypeError("run_ed=True requires a Diffractor microscope.")
                ed = microscope.acquire_ed(
                    exposure=ed_exposure,
                    image_size=ed_image_size,
                    binning=ed_binning,
                    spot_size=ed_spot_size,
                )

            metadata = acquisition_metadata(
                microscope,
                sample_id=sample_id,
                note=note,
                sample_source=sample_source,
                elements=elements,
                parameters={
                    "haadf_dwell_s": haadf_dwell,
                    "beam_position_m": beam_position_m,
                    # Which one actually positioned the beam. Recording both
                    # without saying which was used would leave a reader to
                    # guess, and on the external-scan path beam_position_m is
                    # not what the instrument acted on.
                    "beam_fraction": beam_fraction,
                    "beam_positioned_by": (
                        "external_scan_controller" if external_scan else "tem_raster"
                    ),
                    "eds_dwell_s": eds_dwell if run_eds else None,
                    "eds_collection_mode": eds_collection_mode if run_eds else None,
                    "eds_sweep_count": eds_sweep_count if run_eds else None,
                    "eds_dwell_time_raw": eds_dwell_time_raw if run_eds else None,
                    "dispersion_index": dispersion_index if run_eds else None,
                    "ed_exposure_s": ed_exposure if run_ed else None,
                    "ed_binning": ed_binning if run_ed else None,
                    "ed_image_size": ed_image_size if run_ed else None,
                    # Per modality, because they differ: 3 for STEM/EDS and 9
                    # for diffraction on TFS. One "spot_size" here recorded the
                    # STEM value for a diffraction acquisition that did not use
                    # it.
                    "spot_size": eds_spot_size if run_eds else ed_spot_size,
                    "eds_spot_size": eds_spot_size if run_eds else None,
                    "ed_spot_size": ed_spot_size if run_ed else None,
                    "settle_s": (float(settle_s)
                                 if run_eds and not external_scan else None),
                    "caller": caller,
                },
            )

            if sink is not None:
                sink.append(
                    0,
                    {
                        "haadf": haadf,
                        "eds": eds,
                        "diffraction": ed,
                        "metadata": metadata,
                        "_filename": save_basename,
                    },
                )

            if save_dir is not None:
                from pathlib import Path
                from ...datasave.save import save_quantem

                Path(save_dir).mkdir(parents=True, exist_ok=True)
                save_quantem(
                    str(Path(save_dir) / f"{save_basename}.zip"),
                    haadf_image=haadf.image,
                    pixel_to_m=haadf.pixel_size_m,
                    eds_spectrum=eds.counts if eds is not None else None,
                    dispersion_ev=eds.dispersion_ev if eds is not None else None,
                    ed_image=ed.image if ed is not None else None,
                    pixel_to_inv_nm=ed.pixel_to_inv_nm if ed is not None else None,
                    metadata=metadata,
                    mode="o",
                )

            run.step_done()

    return PointEDSResult(
        haadf=haadf,
        eds=eds,
        ed=ed,
        beam_position_m=beam_position_m,
        metadata=metadata,
    )


# --- the named entry points ----------------------------------------------
#
# One implementation, three names, because the names have to mean what they
# say. `run_point_eds` used to take a `run_ed` flag, and a function named for
# X-ray spectroscopy that can fire the diffraction camera is a surprise in the
# one place surprises are expensive: ED is the modality that needs a scientist
# beside the column for camera-protector safety.
#
# The combined case keeps a name of its own rather than being deleted. The beam
# is parked once, so a spectrum and a pattern from `run_point_multimodal` come
# from the same spot; two separate calls park twice and specimen drift decides
# how far apart they land.


def run_point_eds(
    microscope: STEMImager,
    *,
    sample_id: str,
    beam_position_m: tuple[float, float],
    eds_dwell: Optional[float] = None,
    note: str | None = None,
    sample_source: SampleSource | None = None,
    beam_fraction: tuple[float, float] | None = None,
    haadf_dwell: float = 3e-5,
    shape: tuple[int, int] = (512, 512),
    offset: tuple[float, float] = (0.0, 0.0),
    eds_collection_mode: str = "Sweep",
    eds_sweep_count: int = 1,
    eds_dwell_time_raw: Optional[int] = None,
    dispersion_index: Optional[int] = None,
    spot_size: Optional[int] = None,
    save_dir: Optional[str] = None,
    data_root: Optional[str] = None,
    save_basename: str = "point_eds",
    sink: Optional[Sink] = None,
    run_id: Optional[str] = None,
    elements: Optional[list[str]] = None,
    decisions: Sequence[Mapping[str, Any]] = (),
    settle_s: float = 0.0,
    extra_parameters: Optional[dict] = None,
) -> PointEDSResult:
    """HAADF survey, beam parked, then **one EDS spectrum**. No diffraction.

    ``beam_fraction`` is required on an instrument whose EDS runs on a separate
    scan controller — JEOL addresses that field as a fraction in ``[-1, 1]``
    rather than in metres, and metres cannot be converted for it.

    ``settle_s``: seconds between parking the beam and the spectrum (TEM-raster
    route only; the external controller parks and collects in one call).
    ``extra_parameters``: the caller's decisions, archived under
    ``run_parameters.caller`` (e.g. which particle, found how, confirmed by whom).
    """
    return _run_point(
        microscope, sample_id=sample_id, note=note, sample_source=sample_source,
        beam_position_m=beam_position_m, beam_fraction=beam_fraction,
        haadf_dwell=haadf_dwell, shape=shape, offset=offset,
        run_eds=True, eds_dwell=eds_dwell,
        eds_collection_mode=eds_collection_mode, eds_sweep_count=eds_sweep_count,
        eds_dwell_time_raw=eds_dwell_time_raw, dispersion_index=dispersion_index,
        spot_size=spot_size, run_ed=False, save_dir=save_dir,
        data_root=data_root, save_basename=save_basename, sink=sink,
        run_id=run_id, elements=elements, decisions=decisions, settle_s=settle_s,
        extra_parameters=extra_parameters,
    )


def run_point_ed(
    microscope: STEMImager,
    *,
    sample_id: str,
    beam_position_m: tuple[float, float],
    note: str | None = None,
    sample_source: SampleSource | None = None,
    haadf_dwell: float = 3e-5,
    shape: tuple[int, int] = (512, 512),
    offset: tuple[float, float] = (0.0, 0.0),
    ed_exposure: float = 0.5,
    ed_image_size: int = 2,
    ed_binning: int = 2,
    spot_size: Optional[int] = None,
    save_dir: Optional[str] = None,
    data_root: Optional[str] = None,
    save_basename: str = "point_ed",
    sink: Optional[Sink] = None,
    run_id: Optional[str] = None,
) -> PointEDSResult:
    """HAADF survey, beam parked, then **one diffraction pattern**. No EDS.

    ⚠ **Not unattended.** A focused diffraction spot on a bottom-mounted camera
    is a hardware risk, so operate with a scientist beside the column. nimbus
    will not move the screen or retract the HAADF for you: on JEOL it refuses
    if the HAADF is inserted rather than driving it, because a physical motion
    buried inside an acquire call stops being visible.

    No ``beam_fraction``: that exists for the external scan controller EDS runs
    on, and diffraction is read from wherever the beam was parked.
    """
    return _run_point(
        microscope, sample_id=sample_id, note=note, sample_source=sample_source,
        beam_position_m=beam_position_m, haadf_dwell=haadf_dwell, shape=shape,
        offset=offset, run_eds=False, run_ed=True, ed_exposure=ed_exposure,
        ed_image_size=ed_image_size, ed_binning=ed_binning, spot_size=spot_size,
        save_dir=save_dir, data_root=data_root, save_basename=save_basename,
        sink=sink, run_id=run_id,
    )


def run_point_multimodal(
    microscope: STEMImager,
    *,
    sample_id: str,
    beam_position_m: tuple[float, float],
    eds_dwell: Optional[float] = None,
    **kwargs,
) -> PointEDSResult:
    """HAADF, EDS **and** diffraction, from a single beam parking.

    The reason to prefer this over two calls: the beam is parked once, so the
    spectrum and the pattern describe the same spot. Two calls park twice and
    specimen drift decides how far apart they land — measured at 67.6 s per
    particle on the F200, drift is not hypothetical.

    The three arguments that have no sensible default are named; the rest are
    forwarded to the core and documented there. Unlike its two siblings this
    one spans both modalities, so spelling out thirty parameters would restate
    their signatures rather than clarify this one.

    Carries the same ⚠ as :func:`run_point_ed`: this fires the camera.
    """
    kwargs.pop("run_eds", None)
    kwargs.pop("run_ed", None)
    return _run_point(
        microscope,
        sample_id=sample_id,
        beam_position_m=beam_position_m,
        eds_dwell=eds_dwell,
        run_eds=True,
        run_ed=True,
        **kwargs,
    )
