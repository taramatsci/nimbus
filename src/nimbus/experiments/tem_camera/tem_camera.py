"""One real-space image from the JEOL TEM camera.

The camera hardware is also used for diffraction, but the resulting arrays are
not interchangeable: TEM imaging produces a real-space image and DIFF produces
a reciprocal-space pattern. This workflow requires the column already in TEM,
selects and verifies its MAG function mode, and never crosses TEM/STEM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...metadata.conventions import canonical_sample_id
from ...metadata.sample import SampleSource
from ...metadata.snapshot import acquisition_metadata
from ...microscopes.capabilities import (
    CapabilityUnavailableError,
    DetectorMechanics,
    TEMCameraImager,
    has_capability,
    require_capability,
)
from ...microscopes.types import TEMCameraFrame
from ...runs import Sink, run_context
from ...runs.storage import archived_run


@dataclass(slots=True)
class TEMCameraImageResult:
    """One TEM camera image and the record written for it."""

    image: TEMCameraFrame
    metadata: dict[str, Any]
    directory: Path | None
    archive: Path | None
    run_id: str


def run_tem_camera_image(
    microscope: TEMCameraImager,
    *,
    sample_id: str,
    exposure: float,
    note: str | None = None,
    sample_source: SampleSource | None = None,
    image_size: int | None = None,
    binning: int | None = None,
    settle_s: float = 0.0,
    preview: str | None = "png",
    data_root: str | Path | None = None,
    sink: Sink | None = None,
    run_id: str | None = None,
) -> TEMCameraImageResult:
    """Acquire and archive one real-space TEM camera image.

    The column must already be in TEM mode. This switches its TEM function
    mode to ``MAG`` when needed, and verifies that selection before opening
    the run and leaves the column in ``MAG``; it never crosses between TEM
    and STEM. ``settle_s`` is the caller-supplied wait after the lens
    transition. The JEOL server checks the mode again immediately before
    camera activation.

    The JEOL camera reports sensor pitch, not specimen-space calibration.
    Therefore the archive uses uncalibrated pixel-index axes instead of
    deriving a plausible but unsupported scale.
    """
    if not isinstance(microscope, TEMCameraImager):
        raise TypeError(
            f"{type(microscope).__name__} has no TEM camera imaging capability."
        )

    sample_id = canonical_sample_id(sample_id)
    settle_requested = float(settle_s)
    if not math.isfinite(settle_requested) or settle_requested < 0:
        raise ValueError("settle_s must be a finite, non-negative number.")
    require_capability(microscope, "ed_camera", "TEM camera imaging")
    mode = microscope.get_function_mode()
    if mode.get("imaging_mode") != "TEM":
        raise RuntimeError(
            "TEM camera imaging cannot switch between TEM and STEM; the "
            "column reports %s." % (mode.get("imaging_mode") or "unknown mode")
        )

    if isinstance(microscope, DetectorMechanics) and has_capability(
        microscope, "detector_mechanics"
    ):
        try:
            inserted = microscope.get_detector_inserted()
        except CapabilityUnavailableError:
            inserted = None
        if inserted:
            raise RuntimeError(
                "the HAADF is inserted and the camera cannot see past it. "
                "Retract it before switching to TEM MAG and acquiring."
            )

    function_mode = mode.get("name")
    normalised_mode = "".join(
        ch for ch in str(function_mode or "").upper() if ch not in " -_"
    )
    settle_applied = 0.0
    if normalised_mode != "MAG":
        microscope.select_function_mode("MAG", settle_s=settle_requested)
        settle_applied = settle_requested
        mode = microscope.get_function_mode()
        if (
            mode.get("imaging_mode") != "TEM"
            or "".join(
                ch
                for ch in str(mode.get("name") or "").upper()
                if ch not in " -_"
            )
            != "MAG"
        ):
            raise RuntimeError(
                "the TEM camera workflow requested MAG, but mode read-back "
                "reports %s %r."
                % (
                    mode.get("imaging_mode") or "unknown imaging mode",
                    mode.get("name"),
                )
            )

    parameters: dict[str, Any] = {
        "modality": "tem_camera_image",
        "exposure_s": float(exposure),
        "function_mode": "MAG",
        "function_mode_settle_s": settle_applied,
    }
    if image_size is not None:
        parameters["image_size"] = int(image_size)
    if binning is not None:
        parameters["binning"] = int(binning)

    metadata = acquisition_metadata(
        microscope,
        sample_id=sample_id,
        note=note,
        sample_source=sample_source,
        parameters=parameters,
    )

    with archived_run(
        "tem_camera_image",
        sample_id=sample_id,
        run_id=run_id,
        data_root=data_root,
        sink=sink,
        preview=preview,
    ) as run_files:
        run_files.snapshot = metadata
        with run_context(
            "tem_camera_image",
            microscope=microscope,
            sink=run_files.sink,
            snapshot=metadata,
            run_id=run_files.run_id,
            sample_id=sample_id,
        ):
            image = microscope.acquire_tem_image(
                exposure=exposure,
                image_size=image_size,
                binning=binning,
            )
            run_files.sink.append(
                0, {"metadata": metadata, "tem_image": image}
            )
            run_files.offer_preview(image.image)

    return TEMCameraImageResult(
        image=image,
        metadata=metadata,
        directory=run_files.directory,
        archive=run_files.archive,
        run_id=run_files.run_id,
    )
