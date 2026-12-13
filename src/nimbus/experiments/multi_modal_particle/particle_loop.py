"""Particle-loop experiment: find particles in a survey HAADF, then
revisit each one for HAADF + EDS (+ optional ED).

Ported from ``action/haadf_eds_ed.ipynb``. Combines:
  - HAADF survey
  - ParticleFinding (LoG blob detection)
  - per-particle: park beam, acquire HAADF + EDS (+ optional ED)
  - saving (one quantem archive per particle)

⚠ Safety: ED defaults to off in this loop. Enable only with a scientist
present (per the testing-log constraint).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from tqdm.auto import tqdm

from ...metadata.conventions import canonical_sample_id
from ...metadata.sample import SampleSource
from ...metadata.snapshot import acquisition_metadata
from ...microscopes.capabilities import (
    Diffractor,
    EDSSpectrometer,
    STEMImager,
)
from ...microscopes.geometry import (
    pixel_to_beam_position_m,
    pixel_to_normalised,
)
from ...microscopes.types import (
    DiffractionFrame,
    EDSSpectrum,
    HAADFFrame,
)
from ...processing.particle_finding import ParticleFinding
from ...runs import Sink, run_context, with_retries
from ...runs.storage import archived_run, warn_save_dir_deprecated


@dataclass(slots=True)
class ParticleAcquisition:
    """Per-particle data + metadata from one loop iteration."""

    particle_index: int
    beam_position_m: tuple[float, float]
    pixel_position: tuple[int, int]
    haadf: HAADFFrame
    eds: Optional[EDSSpectrum]
    ed: Optional[DiffractionFrame]


@dataclass(slots=True)
class ParticleSurvey:
    """Survey image + detected particles, before any per-particle acquisition.

    Mutable on purpose: the operator can edit ``particles_pixel`` between
    ``survey_for_particles`` and ``run_particle_loop`` — e.g. to subset
    the list, or to re-run particle detection at a different threshold
    and overwrite the field.
    """

    survey: HAADFFrame
    particles_pixel: list[tuple[int, int, int]]  # (y, x, radius)
    survey_dwell_s: float
    shape: tuple[int, int]
    offset: tuple[float, float]
    detection_params: dict


@dataclass(slots=True)
class ParticleLoopResult:
    survey: HAADFFrame
    particles_pixel: list[tuple[int, int, int]]  # (y, x, radius)
    acquisitions: list[ParticleAcquisition] = field(default_factory=list)
    #: Why the loop stopped between particles, or None when it visited them all.
    stopped: Optional[str] = None


def survey_for_particles(
    microscope: STEMImager,
    *,
    survey_dwell: float = 3e-6,
    shape: tuple[int, int] = (512, 512),
    offset: tuple[float, float] = (0.0, 0.0),
    log_min_sigma: float = 1.0,
    log_max_sigma: float = 50.0,
    log_num_sigma: int = 10,
    log_threshold: float = 0.2,
    log_overlap: float = 0.5,
) -> ParticleSurvey:
    """Acquire a survey HAADF and detect particles. Returns a
    ``ParticleSurvey`` for inspection. Does not move the beam or acquire
    anything per-particle — that's the job of ``run_particle_loop``.

    Use this when you want to review (and possibly subset / re-detect)
    the particle list before committing to a per-particle acquisition
    loop. The returned object is mutable: edit ``particles_pixel`` in
    place to subset.
    """
    survey = microscope.acquire_haadf(survey_dwell, shape, offset)
    finder = ParticleFinding(survey.image)
    blobs = finder.log_blob_detection(
        min_sigma=log_min_sigma,
        max_sigma=log_max_sigma,
        num_sigma=log_num_sigma,
        threshold=log_threshold,
        overlap=log_overlap,
    )
    return ParticleSurvey(
        survey=survey,
        particles_pixel=blobs,
        survey_dwell_s=survey_dwell,
        shape=shape,
        offset=offset,
        detection_params={
            "method": "log_blob_detection",
            "log_min_sigma": log_min_sigma,
            "log_max_sigma": log_max_sigma,
            "log_num_sigma": log_num_sigma,
            "log_threshold": log_threshold,
            "log_overlap": log_overlap,
        },
    )


def redetect_particles(
    survey: ParticleSurvey,
    *,
    log_min_sigma: float = 1.0,
    log_max_sigma: float = 50.0,
    log_num_sigma: int = 10,
    log_threshold: float = 0.2,
    log_overlap: float = 0.5,
) -> ParticleSurvey:
    """Re-run particle detection on an existing survey image at different
    parameters, without re-acquiring. Returns a new ``ParticleSurvey``
    with the same image but updated blob list and detection_params."""
    finder = ParticleFinding(survey.survey.image)
    blobs = finder.log_blob_detection(
        min_sigma=log_min_sigma,
        max_sigma=log_max_sigma,
        num_sigma=log_num_sigma,
        threshold=log_threshold,
        overlap=log_overlap,
    )
    return ParticleSurvey(
        survey=survey.survey,
        particles_pixel=blobs,
        survey_dwell_s=survey.survey_dwell_s,
        shape=survey.shape,
        offset=survey.offset,
        detection_params={
            "method": "log_blob_detection",
            "log_min_sigma": log_min_sigma,
            "log_max_sigma": log_max_sigma,
            "log_num_sigma": log_num_sigma,
            "log_threshold": log_threshold,
            "log_overlap": log_overlap,
        },
    )


def plot_survey(
    survey: ParticleSurvey,
    *,
    ax=None,
    show_indices: bool = True,
    color: str = "cyan",
    circle_lw: float = 1.0,
):
    """Display the survey HAADF with detected particles circled and
    optionally numbered. ``ax`` is a matplotlib Axes; one is created if
    not provided. Returns the Axes."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(survey.survey.image, cmap="gray")
    for i, (y, x, r) in enumerate(survey.particles_pixel):
        ax.add_patch(plt.Circle((x, y), r, color=color, fill=False, lw=circle_lw))
        if show_indices:
            ax.text(
                x + r + 2,
                y,
                str(i),
                color=color,
                fontsize=8,
                va="center",
            )
    ax.set_title(
        f"Survey HAADF — {len(survey.particles_pixel)} particles "
        f"(threshold={survey.detection_params.get('log_threshold')})"
    )
    return ax


# Shared pixel→beam mapping lives in ``microscopes.geometry`` (pure-numpy, no
# skimage). Re-exported here under its historical name for backwards
# compatibility with callers/tests that import it from this module.
_pixel_to_beam_position_m = pixel_to_beam_position_m


def run_particle_loop(
    microscope: STEMImager,  # also EDSSpectrometer; Diffractor required only when run_ed=True
    *,
    sample_id: str,
    note: str | None = None,
    sample_source: SampleSource | None = None,
    survey: Optional[ParticleSurvey] = None,
    particle_indices: Optional[list[int]] = None,
    # Survey + detection params — used only when ``survey`` is None.
    survey_dwell: float = 3e-6,
    shape: tuple[int, int] = (512, 512),
    offset: tuple[float, float] = (0.0, 0.0),
    log_min_sigma: float = 1.0,
    log_max_sigma: float = 50.0,
    log_threshold: float = 0.2,
    # Per-particle acquisition params.
    per_particle_haadf_dwell: float = 3e-5,
    #: Seconds to wait after the beam is parked at a particle and before any
    #: spectrum or pattern is collected from it. The beam is parked *by*
    #: ``acquire_haadf(park_beam_at=...)``, so this lands between the HAADF and
    #: the spectroscopy rather than before both.
    #:
    #: Default matches ``tracked_tilt_series``, which is the only other place
    #: in the package that waits for the instrument to stop moving. Set 0.0 to
    #: disable; it is recorded in every archive either way, because a settle is
    #: an acquisition condition and not a detail of the script that ran.
    settle_seconds: float = 2.0,
    run_eds: bool = True,
    #: **No default.** How long an EDS spectrum needs is set by the count
    #: rate, which is a property of this spectrometer, this beam current and
    #: this specimen — not something that can be written down here for every
    #: instrument. Required whenever ``run_eds`` is on.
    eds_dwell: Optional[float] = None,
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
    save_basename: str = "particle",
    sink: Optional[Sink] = None,
    run_id: Optional[str] = None,
    #: Asked between steps; truthy ends the run after the step in hand, the
    #: ordinary way, marked incomplete (2026-12-01). The watchdog's stop file
    #: is honoured too, whether or not this is given.
    stop_requested: Optional[Callable[[], bool]] = None,
) -> ParticleLoopResult:
    """Survey HAADF → particle finding → per-particle multi-modal acquisition.

    Two modes:

    - **One-shot** (default): pass the microscope and detection params;
      this function acquires a survey, runs detection, and loops over
      every detected particle.
    - **Two-step / reviewed**: pre-compute a ``ParticleSurvey`` with
      ``survey_for_particles``, inspect / subset / re-detect, then pass
      it back here via ``survey=...``. Optionally pass
      ``particle_indices=[i, j, k]`` to acquire only on selected blobs.

    Returns a ``ParticleLoopResult`` listing the survey, the particles
    actually visited, and one ``ParticleAcquisition`` per visited particle.

    If ``save_dir`` is provided, one quantem archive per particle is
    written as ``<save_dir>/<save_basename>_{i}.zip``.
    """
    # Fail before the instrument is touched: a malformed join key found
    # after an hour-long acquisition is an hour wasted.
    # Normalised here, at the boundary, so everything downstream -- the run
    # directory, the catalog identifier, the archive -- sees one identity.
    # `AuTeTorpedos` and `autetorpedos` would otherwise be two specimens.
    sample_id = canonical_sample_id(sample_id)

    if save_dir is not None:
        warn_save_dir_deprecated("particle_loop")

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

    if run_eds and not isinstance(microscope, EDSSpectrometer):
        raise TypeError("run_eds=True requires an EDSSpectrometer microscope.")

    # Whether this instrument's EDS runs on its own scan controller. The same
    # probe run_point_eds uses: an instrument offering acquire_eds_with_survey
    # positions EDS in a normalised field rather than in metres.
    #
    # **This relies on the two rasters covering the same field of view**, which
    # is confirmed on the F200 — the TEM raster and the MDP show the same area
    # at the same magnification. pixel_to_normalised is purely positional and
    # uses no pixel size, so a particle 25% across the survey is 25% across the
    # MDP's field whatever either calibration says. If a future instrument
    # rasters a different area with each controller, this breaks and the
    # survey has to come from the controller that positions the beam, the way
    # verify-targeting does it.
    external_scan = run_eds and hasattr(microscope, "acquire_eds_with_survey")
    if run_eds and eds_dwell is None:
        raise TypeError(
            "particle_loop needs eds_dwell — seconds of EDS at each particle. "
            "There is no default: the count rate that decides it belongs to "
            "the spectrometer, the beam current and the specimen."
        )
    if run_ed and not isinstance(microscope, Diffractor):
        raise TypeError("run_ed=True requires a Diffractor microscope.")

    if survey is None:
        survey = survey_for_particles(
            microscope,
            survey_dwell=survey_dwell,
            shape=shape,
            offset=offset,
            log_min_sigma=log_min_sigma,
            log_max_sigma=log_max_sigma,
            log_threshold=log_threshold,
        )
        print(f"Detected {len(survey.particles_pixel)} particles.")

    blobs = survey.particles_pixel
    if particle_indices is not None:
        blobs = [blobs[i] for i in particle_indices]
        print(
            f"Acquiring on {len(blobs)} selected particles "
            f"(out of {len(survey.particles_pixel)})."
        )
    # Per-particle shape / offset come from the survey for consistency.
    shape = survey.shape
    offset = survey.offset

    result = ParticleLoopResult(
        survey=survey.survey,
        particles_pixel=blobs,
    )

    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)

    # From the survey frame itself, not the instrument: the rotation was
    # applied to that array at acquire time, so the array is what knows.
    rot90_k = survey.survey.rot90_k

    with archived_run(
        "particle_loop",
        sample_id=sample_id,
        run_id=run_id,
        data_root=data_root,
        sink=sink,
    ) as run_files:
        sink = run_files.sink
        # The survey, not a particle: it is the frame showing where the run
        # went, and offer_preview keeps the first, so an interrupted loop still
        # leaves a picture of what it was working on.
        #
        # Marked with the particles this run will actually visit -- ``blobs``
        # is already the selected subset, so a run that took 3 of 8 shows 3
        # markers, not 8. Numbered in loop order, which is the order the
        # acquisitions land in the archive. The survey's own pixel frame is
        # the preview's frame (the rotation was applied at acquire time), so
        # these go on unrotated; ``rot90_k`` is for the beam, not the picture.
        run_files.offer_preview(
            survey.survey.image,
            survey.survey.pixel_size_m,
            points_px=[(int(y), int(x)) for y, x, _r in blobs],
        )

        with run_context(
            "particle_loop",
            microscope=microscope,
            sink=sink,
            run_id=run_files.run_id,
            sample_id=sample_id,
            particles=len(blobs),
        ) as run:
            run.add_stop(stop_requested)
            for i, (y, x, _r) in enumerate(tqdm(blobs, desc="particles")):
                if run.should_stop():
                    result.stopped = run.stop_reason
                    break
                beam_x_m, beam_y_m = _pixel_to_beam_position_m(
                    (y, x), shape, survey.survey.pixel_size_m, rot90_k=rot90_k
                )

                run.log.step(i, pixel=(int(y), int(x)))

                # HAADF re-acquire with beam parked at the particle, retried on a
                # transient failure. A detector dropout on particle 12 of 200
                # should not discard the other 188, and ``classify`` decides what
                # counts as transient rather than this loop guessing.
                haadf = with_retries(
                    lambda: microscope.acquire_haadf(
                        dwell=per_particle_haadf_dwell,
                        shape=shape,
                        offset=offset,
                        park_beam_at=(beam_x_m, beam_y_m),
                    ),
                    on_retry=lambda attempt, exc: run.log.retry(i, attempt, exc),
                )

                # The beam is now parked at the particle — ``acquire_haadf``
                # did that, not a separate call — so this is the point at
                # which the instrument is asked to hold still. Everything
                # below collects from a stationary probe.
                if settle_seconds > 0:
                    time.sleep(float(settle_seconds))

                eds: Optional[EDSSpectrum] = None
                if run_eds:
                    # SAME SIGNATURE, DIFFERENT UNITS. ``acquire_eds`` takes
                    # metres on TFS and a **fraction of the scan field** on
                    # JEOL, whose EDS is driven by a separate controller with
                    # no pixel calibration of its own.
                    #
                    # This loop sent metres to both. A particle at 1.6e-7 m
                    # read as a fraction of [-1, 1] is indistinguishable from
                    # zero, so every spectrum came from the centre of the
                    # field — ten particles, ten identical positions, and
                    # nothing to report a problem. run_point_eds already
                    # refuses that mistake; this had no such guard.
                    eds = microscope.acquire_eds(  # type: ignore[union-attr]
                        beam_position=(
                            pixel_to_normalised((y, x), shape, rot90_k)
                            if external_scan
                            else (beam_x_m, beam_y_m)
                        ),
                        dwell=eds_dwell,
                        dispersion_index=dispersion_index,
                        spot_size=spot_size,
                    )

                ed: Optional[DiffractionFrame] = None
                if run_ed:
                    ed = microscope.acquire_ed(  # type: ignore[union-attr]
                        exposure=ed_exposure,
                        image_size=ed_image_size,
                        binning=ed_binning,
                        spot_size=spot_size,
                    )

                acq = ParticleAcquisition(
                    particle_index=i,
                    beam_position_m=(beam_x_m, beam_y_m),
                    pixel_position=(y, x),
                    haadf=haadf,
                    eds=eds,
                    ed=ed,
                )
                result.acquisitions.append(acq)

                # Snapshot immediately after this particle's acquisition, before the
                # beam moves to the next one — not inside the save block, which runs
                # later and would describe a slightly different instant.
                particle_metadata = acquisition_metadata(
                    microscope,
                    sample_id=sample_id,
                    note=note,
                    sample_source=sample_source,
                    parameters={
                        "particle_index": i,
                        "beam_position_m": (beam_x_m, beam_y_m),
                        # What the EDS was actually given, when that is not
                        # metres. Recorded rather than left implicit: the same
                        # physical point has two representations here, and a
                        # reader should not have to know which vendor this was
                        # to work out what was sent.
                        "beam_fraction": (
                            pixel_to_normalised((y, x), shape, rot90_k)
                            if external_scan
                            else None
                        ),
                        "pixel_position": (int(y), int(x)),
                        "survey_dwell_s": survey_dwell,
                        "haadf_dwell_s": per_particle_haadf_dwell,
                        "settle_s": settle_seconds,
                        "eds_dwell_s": eds_dwell if run_eds else None,
                        "dispersion_index": dispersion_index if run_eds else None,
                        "ed_exposure_s": ed_exposure if run_ed else None,
                        "spot_size": spot_size,
                    },
                )

                if sink is not None:
                    sink.append(
                        i,
                        {
                            "haadf": haadf,
                            "eds": eds,
                            "diffraction": ed,
                            "metadata": particle_metadata,
                            "_filename": f"{save_basename}_{i:04d}",
                        },
                    )

                if save_dir is not None:
                    from ...datasave.save import save_quantem

                    save_quantem(
                        str(Path(save_dir) / f"{save_basename}_{i:04d}.zip"),
                        haadf_image=haadf.image,
                        pixel_to_m=haadf.pixel_size_m,
                        eds_spectrum=eds.counts if eds is not None else None,
                        dispersion_ev=eds.dispersion_ev if eds is not None else None,
                        ed_image=ed.image if ed is not None else None,
                        pixel_to_inv_nm=ed.pixel_to_inv_nm if ed is not None else None,
                        metadata=particle_metadata,
                        mode="o",
                    )

                run.step_done()

    return result
