"""Single-position multi-modal acquisition: HAADF + ED + EDS at one beam position.

Ported from ``action/haadf_ed_eds.py``. Capability-bound; works on any TFS
instrument satisfying ``STEMImager + EDSSpectrometer + Diffractor``.

⚠ Safety: ED acquisition involves a CCD camera. Per the user testing log,
do not run real ED unsupervised — operate with a scientist nearby for
holder / camera-protector safety. The ``run_ed`` flag below defaults to
False for this reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ...metadata.conventions import validate_sample_id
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


def run_point_eds(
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
) -> PointEDSResult:
    """Single-position multi-modal acquisition.

    Workflow:
      1. Acquire a HAADF survey, parking the beam at ``beam_position_m``.
      2. If ``run_eds``: acquire EDS at that beam position.
      3. If ``run_ed``: acquire an electron diffraction pattern.

    Returns a ``PointEDSResult`` with whichever modalities were acquired.

    If ``save_dir`` is given, the result is written as a quantem Zarr
    archive at ``<save_dir>/<save_basename>.zip``.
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

    if run_eds and eds_dwell is None:
        if eds_dwell_time_raw is None:
            raise TypeError(
                "run_point_eds needs eds_dwell — seconds of EDS collection. "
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

    with archived_run(
        "point_eds",
        sample_id=sample_id,
        run_id=run_id,
        data_root=data_root,
        sink=sink,
    ) as run_files:
        sink = run_files.sink

        with run_context(
            "point_eds",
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
                    spot_size=spot_size,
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
                    eds = microscope.acquire_eds(
                        beam_position=beam_position_m,
                        dwell=eds_dwell,
                        dispersion_index=dispersion_index,
                        spot_size=spot_size,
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
                    spot_size=spot_size,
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
                    "spot_size": spot_size,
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
