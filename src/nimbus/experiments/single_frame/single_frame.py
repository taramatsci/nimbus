"""One HAADF frame, archived. The smallest complete acquisition.

Every other experiment here sequences several acquisitions; this one does not,
and that makes it the thing to reach for when the question is "does the whole
path work" rather than "what is on this specimen". It is what a bring-up
session should run first, and what a regression should be reproduced with.

It is also the only experiment that **inserts the detector itself**. Elsewhere
that is deliberately left to the workflow, because sequencing modalities is a
workflow concern and burying a physical motion inside an acquire call is how it
stops being visible — a diffraction pattern taken through an inserted HAADF is
the failure that reasoning protects against. Here there is exactly one
modality and no sequence, so the ambiguity does not arise: a HAADF acquisition
needs the HAADF in the beam, and nothing follows it. The archive records
whether the insertion happened, so it is visible after the fact rather than
implicit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from ...metadata.conventions import canonical_sample_id
from ...metadata.sample import SampleSource
from ...metadata.snapshot import acquisition_metadata, add_fluence
from ...microscopes.capabilities import DetectorMechanics, STEMImager
from ...microscopes.types import HAADFFrame
from ...runs import Sink, run_context
from ...runs.storage import archived_run


@dataclass(slots=True)
class SingleFrameResult:
    haadf: HAADFFrame
    metadata: dict
    #: Quick-look image, or ``None`` if not requested or Pillow was missing.
    preview: Optional[Path] = None
    #: Directory holding the store, the archive and the manifest. ``None`` when
    #: the caller supplied its own sink and no run directory was created.
    directory: Optional[Path] = None
    archive: Optional[Path] = None
    run_id: str = ""


def run_single_frame(
    microscope: STEMImager,
    *,
    sample_id: str,
    note: str | None = None,
    sample_source: SampleSource | None = None,
    dwell: float = 7e-6,
    shape: tuple[int, int] = (512, 512),
    #: Which scan generator rasters the frame. "tem" is the microscope's own;
    #: "mdp" is the external controller, where the instrument has one. They are
    #: different acquisitions — own detector, gain, imaging area and pixel
    #: calibration — so the archive records which produced the frame.
    controller: str = "tem",
    offset: tuple[float, float] = (0.0, 0.0),
    insert_detector: bool = True,
    preview: str | None = "png",
    sink: Optional[Sink] = None,
    data_root: str | Path | None = None,
    run_id: Optional[str] = None,
    decisions: Sequence[Mapping[str, Any]] = (),
) -> SingleFrameResult:
    """Acquire one HAADF frame and archive it as NXem.

    With no ``sink``, a run directory is created under the data root and both
    artifacts are written into it — a Zarr working store and a packaged
    ``.nxs``. Pass a ``sink`` to take over archiving entirely, in which case
    nothing is written to the data root and ``directory`` comes back ``None``.

    ``preview`` writes a stretched 8-bit image with a scale bar beside the
    archive, for looking at rather than analysing. Pass ``None`` to skip it.
    It is best-effort: if Pillow is absent the acquisition still succeeds and
    the preview is simply reported as not written.

    ``insert_detector`` is honoured only when the microscope actually declares
    ``DetectorMechanics``; on an instrument that cannot report or move its
    detector it is silently inapplicable rather than an error, because the
    acquisition may well still work.

    ``decisions`` are records of why this run exists (an agent request and its
    approval; see ``nimbus.agent.decision``). They are written into the
    archive when the run opens, before the frame is acquired, so a failed run
    still carries them. They need the default sink, not a caller-supplied one.
    """
    # Before the instrument is touched: a malformed identifier found after an
    # acquisition is an acquisition wasted, and this one also has to be usable
    # as a directory name.
    # Normalised here, at the boundary, so everything downstream -- the run
    # directory, the catalog identifier, the archive -- sees one identity.
    # `AuTeTorpedos` and `autetorpedos` would otherwise be two specimens.
    sample_id = canonical_sample_id(sample_id)
    decisions = tuple(decisions)
    if decisions and sink is not None:
        # Checked before the detector moves, not left to archived_run.
        raise TypeError(
            "decision records were passed with a caller-supplied sink, which "
            "cannot store them; an agent-requested run must not archive "
            "without its decision"
        )

    rows, cols = int(shape[0]), int(shape[1])
    if rows != cols:
        raise ValueError(
            "non-square shapes are not supported on JEOL and are refused here "
            "for every vendor, so a script written against one instrument does "
            "not fail only on the other. Asked for %dx%d." % (rows, cols)
        )

    # Detector first, so the frame is acquired through it rather than around it.
    inserted_here = False
    detector_known: bool | None = None
    if isinstance(microscope, DetectorMechanics):
        detector_known = bool(microscope.get_detector_inserted())
        if insert_detector and not detector_known:
            microscope.insert_detector()
            inserted_here = True
            detector_known = True

    parameters = {
        "dwell_s": dwell,
        "shape": [rows, cols],
        "offset": list(offset),
        # Which scan generator produced the frame. Two controllers on one
        # instrument have different detectors, gain and pixel calibration, so
        # an archive that does not say which one acquired it cannot be
        # compared with another.
        "scan_controller": controller,
        # Recorded so the archive says whether this run moved the detector.
        # An insertion that leaves no trace is the thing the exclusion list
        # existed to prevent.
        "detector_inserted_by_run": inserted_here,
        "detector_inserted": detector_known,
    }

    metadata = acquisition_metadata(
        microscope,
        sample_id=sample_id,
        note=note,
        sample_source=sample_source,
        parameters=parameters,
    )

    with archived_run(
        "single_frame",
        sample_id=sample_id,
        run_id=run_id,
        data_root=data_root,
        sink=sink,
        preview=preview,
        decisions=decisions,
    ) as run_files:
        run_files.snapshot = metadata

        with run_context(
            "single_frame",
            microscope=microscope,
            sink=run_files.sink,
            snapshot=metadata,
            run_id=run_files.run_id,
            sample_id=sample_id,
        ):
            if controller == "mdp":
                if not hasattr(microscope, "acquire_haadf_mdp"):
                    raise TypeError(
                        "controller='mdp' needs an instrument with an external "
                        "scan controller; this one exposes no acquire_haadf_mdp"
                    )
                frame = microscope.acquire_haadf_mdp(dwell=dwell, shape=(rows, cols))
            elif controller == "tem":
                frame = microscope.acquire_haadf(
                    dwell=dwell, shape=(rows, cols), offset=offset
                )
            else:
                raise ValueError(
                    f"unknown controller {controller!r}; expected 'tem' or 'mdp'"
                )

            # Dose needs an area, and the area only exists once the frame
            # reports its own pixel size. Filled in place before the payload is
            # written, so the archive carries it rather than a null the reader
            # has to complete.
            add_fluence(metadata, frame.pixel_size_m)

            # The payload keys are the sink's contract; an unknown one is
            # refused rather than silently dropped, which is what once made
            # real runs archive metadata and no data at all.
            run_files.sink.append(0, {"metadata": metadata, "haadf": frame})
            run_files.offer_preview(frame.image, frame.pixel_size_m)

    return SingleFrameResult(
        haadf=frame,
        metadata=metadata,
        preview=run_files.preview,
        directory=run_files.directory,
        archive=run_files.archive,
        run_id=run_files.run_id,
    )
